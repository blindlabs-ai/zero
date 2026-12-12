//! Live top-down SCC cross-function argument domain and buffer min-length
//! propagation with fail-closed conservative boundaries for external/ambiguous callers
//! and strict CT Non-Interference isolation.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use crate::ir::host_effect::{EffectClass, MIR_DROP, classify_host_effect_tag, fnv1a_u16};
use crate::ir::{
    BufAccess, DANGER_CALLER_LOOP, DeterministicCounterProfile, ElemTy, Function,
    MODULE_MULTI_VERSION_L1I_CAP_BYTES, NodeId, Op, RegionId, RegionKind, RvsdgModule,
    SccCallContext, SccGroup, ValueDomain, extract_module_call_edges,
};
use crate::opt::fixpoint::{self, FunctionFixpoint};

use super::budget::{contracted_base, is_crypto_or_ct_candidate, select_fn_trip_context};
use super::pool::{ScopedPool, parallel_steal_lpt};

type CallSite = (usize, RegionId, Vec<NodeId>);

/// Applies `verified_buf_min_lens` conservatively to a working copy of `func`.
///
/// When `func` has no `Op::SliceLen(b)` queries on buffer `b`, sets `static_len`
/// to `>= min_len`. When `Op::SliceLen(b)` exists, tightens only the lower bound
/// (`[min_len, i64::MAX]`) via `domain_hint` so variable-length callers never
/// falsely clamp upper bounds.
pub(super) fn apply_buf_min_lens_to_fn<'a>(
    func: &'a Function,
    buf_min_lens: &[Option<usize>],
) -> Cow<'a, Function> {
    if buf_min_lens.is_empty()
        || !buf_min_lens
            .iter()
            .enumerate()
            .any(|(i, len)| len.is_some_and(|v| v > 0) && i < func.bufs.len())
    {
        return Cow::Borrowed(func);
    }
    let mut out = func.clone();
    let mut has_slice_len = vec![false; out.bufs.len()];
    for node in &out.nodes {
        if let Op::SliceLen(bid) = node.op
            && let Some(slot) = has_slice_len.get_mut(usize::from(bid))
        {
            *slot = true;
        }
    }
    for (b_idx, min_len_opt) in buf_min_lens.iter().enumerate() {
        let Some(min_len) = *min_len_opt else {
            continue;
        };
        if min_len == 0 || b_idx >= out.bufs.len() {
            continue;
        }
        let decl = &mut out.bufs[b_idx];
        if !has_slice_len[b_idx] && !matches!(decl.access, BufAccess::LookupTable(_)) {
            decl.static_len = Some(decl.static_len.map_or(min_len, |cur| cur.max(min_len)));
        }
    }
    for node in &mut out.nodes {
        if let Op::SliceLen(bid) = node.op
            && let Some(Some(min_len)) = buf_min_lens.get(usize::from(bid))
            && *min_len > 0
        {
            let lb = i128::try_from(*min_len).unwrap_or(i128::from(i64::MAX));
            let lower_bound =
                ValueDomain::range(lb.min(i128::from(i64::MAX)), i128::from(i64::MAX));
            node.domain_hint = Some(
                node.domain_hint
                    .map_or(lower_bound, |h| h.meet(lower_bound)),
            );
        }
    }
    Cow::Owned(out)
}

fn resolve_caller_buf_id(func: &Function, arg_nid: NodeId) -> Option<u8> {
    let node = func.nodes.get(arg_nid)?;
    match node.op {
        Op::BufPtr(bid) => Some(bid),
        Op::RegionArg { region, index } if region == func.root_region => {
            func.params.get(index).and_then(|p| p.buf)
        }
        _ => None,
    }
}

fn proven_buf_min_len(
    caller: &Function,
    fp: &FunctionFixpoint,
    call_region: RegionId,
    cbid: u8,
) -> Option<usize> {
    let mut best = caller
        .bufs
        .get(usize::from(cbid))
        .and_then(|b| b.known_len());
    if let Some(root) = caller.regions.get(caller.root_region) {
        for &nid in &root.nodes {
            if let Some(node) = caller.nodes.get(nid)
                && matches!(node.op, Op::SliceLen(b) if b == cbid)
                && let Some(dom) = fp.node_domains.get(&nid)
                && dom.lo > 0
                && let Ok(lo_u) = usize::try_from(dom.lo)
            {
                best = Some(best.map_or(lo_u, |cur| cur.max(lo_u)));
            }
        }
    }
    if call_region != caller.root_region
        && let Some(reg) = caller.regions.get(call_region)
        && let RegionKind::GammaBranch { gamma_node, .. } = reg.kind
        && let Some(gnode) = caller.nodes.get(gamma_node)
        && let Op::Gamma { inputs, .. } = &gnode.op
    {
        for (idx, &in_nid) in inputs.iter().enumerate() {
            if caller
                .nodes
                .get(in_nid)
                .is_some_and(|n| matches!(n.op, Op::SliceLen(b) if b == cbid))
                && let Some(&arg_nid) = reg.arguments.get(idx)
                && let Some(dom) = fp.node_domains.get(&arg_nid)
                && dom.lo > 0
                && let Ok(lo_u) = usize::try_from(dom.lo)
            {
                best = Some(best.map_or(lo_u, |cur| cur.max(lo_u)));
            }
        }
    }
    best
}

fn extract_call_site_arg_info(
    caller: &Function,
    callee: &Function,
    fp: &FunctionFixpoint,
    call_region: RegionId,
    args: &[NodeId],
) -> (Vec<ValueDomain>, Vec<Option<usize>>) {
    let mut site_doms = Vec::with_capacity(callee.params.len());
    let mut site_lens = vec![None; callee.bufs.len()];
    for (i, &arg_nid) in args.iter().enumerate() {
        let param = &callee.params[i];
        if let Some(callee_buf) = param.buf {
            site_doms.push(ValueDomain::top());
            if let Some(cbid) = resolve_caller_buf_id(caller, arg_nid)
                && let Some(min_len) = proven_buf_min_len(caller, fp, call_region, cbid)
                && let Some(slot) = site_lens.get_mut(usize::from(callee_buf))
            {
                *slot = Some(slot.map_or(min_len, |cur: usize| cur.max(min_len)));
            }
        } else {
            let raw_dom = fp.node_domains.get(&arg_nid).copied().unwrap_or_else(|| {
                match caller.nodes.get(arg_nid).map(|n| &n.op) {
                    Some(Op::ConstInt(c)) => ValueDomain::exact(param.ty.cast_i128(i128::from(*c))),
                    _ => ValueDomain::top(),
                }
            });
            site_doms.push(raw_dom.meet(param.ty.natural_domain()));
        }
    }
    (site_doms, site_lens)
}

fn merge_callee_site(
    acc_doms: &mut Option<Vec<ValueDomain>>,
    acc_lens: &mut Option<Vec<Option<usize>>>,
    site_doms: Vec<ValueDomain>,
    site_lens: Vec<Option<usize>>,
) {
    match acc_doms {
        None => *acc_doms = Some(site_doms),
        Some(cur) => {
            for (c, s) in cur.iter_mut().zip(site_doms) {
                *c = c.join(s);
            }
        }
    }
    match acc_lens {
        None => *acc_lens = Some(site_lens),
        Some(cur) => {
            for (c, s) in cur.iter_mut().zip(site_lens) {
                *c = match (*c, s) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    _ => None,
                };
            }
        }
    }
}

fn analyze_caller_sites(
    m: &RvsdgModule,
    fid: usize,
    ctx: &SccCallContext,
    sites: &[CallSite],
    has_unknown_caller: &[bool],
) -> Result<Vec<(usize, Vec<ValueDomain>, Vec<Option<usize>>)>, ()> {
    let func = &m.functions[fid];
    let eff_buf = apply_buf_min_lens_to_fn(func, &ctx.verified_buf_min_lens);
    let eff_caller = contracted_base(eff_buf.as_ref(), ctx);
    let fp = fixpoint::analyze_function(&eff_caller).map_err(|_| ())?;
    let mut out = Vec::new();
    for (callee_fid, call_region, args) in sites {
        if has_unknown_caller[*callee_fid] {
            continue;
        }
        let callee = &m.functions[*callee_fid];
        let (site_doms, site_lens) =
            extract_call_site_arg_info(&eff_caller, callee, &fp, *call_region, args);
        out.push((*callee_fid, site_doms, site_lens));
    }
    Ok(out)
}

/// Computes per-function `SccCallContext`s via top-down non-recursive SCC domain and
/// buffer min-length propagation, failing closed to empty/top for `m.entry`, recursive
/// SCCs, uncalled/external functions, ambiguous tags, or Regime-2 callers.
///
/// Returns `(ctxs, is_rec, ct_pgo_blocked_count)`.
pub(super) fn propagate_module_scc_contexts(
    m: &Arc<RvsdgModule>,
    sccs: &[SccGroup],
    depths: &[u8],
    prof: Option<&DeterministicCounterProfile>,
    worker_cap: usize,
    pool: Option<&ScopedPool>,
) -> (Vec<SccCallContext>, Vec<bool>, usize) {
    let n = m.functions.len();
    let mut is_rec = vec![false; n];
    for scc in sccs {
        if scc.is_recursive {
            for &fid in &scc.func_ids {
                is_rec[fid] = true;
            }
        }
    }

    let mut exact_tags: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    let mut short_tags: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    for (idx, func) in m.functions.iter().enumerate() {
        exact_tags
            .entry(fnv1a_u16(&func.name))
            .or_default()
            .push(idx);
        if let Some(short) = func.name.rsplit("::").next()
            && short != func.name
        {
            short_tags.entry(fnv1a_u16(short)).or_default().push(idx);
        }
    }

    let mut in_deg = vec![0u32; n];
    for targets in extract_module_call_edges(m) {
        for c in targets {
            in_deg[c] = in_deg[c].saturating_add(1);
        }
    }

    let mut has_unknown_caller: Vec<bool> = (0..n)
        .map(|fid| fid == m.entry || is_rec[fid] || in_deg[fid] == 0)
        .collect();
    let mut call_sites: Vec<Vec<CallSite>> = vec![Vec::new(); n];

    for (caller_fid, caller) in m.functions.iter().enumerate() {
        for (rid, reg) in caller.regions.iter().enumerate() {
            for &nid in &reg.nodes {
                let Some(node) = caller.nodes.get(nid) else {
                    continue;
                };
                let Op::HostEffect { op_tag, args, .. } = &node.op else {
                    continue;
                };
                if *op_tag == MIR_DROP
                    || classify_host_effect_tag(*op_tag) != EffectClass::CapabilityCall
                {
                    continue;
                }
                let Some(targets) = exact_tags.get(op_tag).or_else(|| short_tags.get(op_tag))
                else {
                    continue;
                };
                if targets.len() != 1 {
                    for &t in targets {
                        has_unknown_caller[t] = true;
                    }
                    continue;
                }
                let callee_fid = targets[0];
                if callee_fid == caller_fid || is_rec[callee_fid] || is_rec[caller_fid] {
                    has_unknown_caller[callee_fid] = true;
                    continue;
                }
                let callee = &m.functions[callee_fid];
                let expects_ret =
                    !callee.return_tys.is_empty() && callee.return_tys[0] != ElemTy::MemToken;
                if expects_ret && node.ty.is_mem_token() {
                    continue;
                }
                let ty_ok = if expects_ret {
                    node.ty == callee.return_tys[0]
                } else {
                    node.ty.is_mem_token()
                };
                let sig_ok = ty_ok
                    && args.len() == callee.params.len()
                    && args.iter().enumerate().all(|(i, &aid)| {
                        caller
                            .nodes
                            .get(aid)
                            .is_some_and(|an| an.ty == callee.params[i].ty)
                    });
                if !sig_ok {
                    has_unknown_caller[callee_fid] = true;
                } else {
                    call_sites[caller_fid].push((callee_fid, rid, args.clone()));
                }
            }
        }
    }

    let call_sites: Arc<Vec<Vec<CallSite>>> = Arc::new(call_sites);
    let mut acc_arg_doms: Vec<Option<Vec<ValueDomain>>> = vec![None; n];
    let mut acc_buf_lens: Vec<Option<Vec<Option<usize>>>> = vec![None; n];
    let mut ctxs = vec![SccCallContext::default_zipf(); n];
    let mut ct_pgo_blocked_count = 0usize;

    let rev_sccs: Vec<&SccGroup> = sccs.iter().rev().collect();
    let mut scc_pos_of_fn = vec![0usize; n];
    for (pos, scc) in rev_sccs.iter().enumerate() {
        for &fid in &scc.func_ids {
            scc_pos_of_fn[fid] = pos;
        }
    }
    let mut wave_of_scc = vec![0usize; rev_sccs.len()];
    let mut max_wave = 0usize;
    for (pos, scc) in rev_sccs.iter().enumerate() {
        if scc.is_recursive {
            continue;
        }
        let next_w = wave_of_scc[pos] + 1;
        for &fid in &scc.func_ids {
            for (callee_fid, _, _) in &call_sites[fid] {
                if !has_unknown_caller[*callee_fid] {
                    let cp = scc_pos_of_fn[*callee_fid];
                    if cp > pos && wave_of_scc[cp] < next_w {
                        wave_of_scc[cp] = next_w;
                        max_wave = max_wave.max(next_w);
                    }
                }
            }
        }
    }
    let mut waves: Vec<Vec<usize>> = vec![Vec::new(); max_wave + 1];
    for (pos, scc) in rev_sccs.iter().enumerate() {
        if !scc.is_recursive {
            waves[wave_of_scc[pos]].push(pos);
        }
    }

    for wave_positions in waves {
        let mut wave_callers: Vec<(usize, usize)> = Vec::new();
        for pos in wave_positions {
            for &fid in &rev_sccs[pos].func_ids {
                let func = &m.functions[fid];
                let d = depths[fid];
                let base_ctx = SccCallContext {
                    caller_loop_depth: d,
                    verified_arg_domains: Vec::new(),
                    verified_buf_min_lens: Vec::new(),
                    secret_param_mask: 0,
                    danger_flags: if d > 0 { DANGER_CALLER_LOOP } else { 0 },
                    remaining_l1i_mv_bytes: MODULE_MULTI_VERSION_L1I_CAP_BYTES,
                    ..SccCallContext::default_zipf()
                };
                let (mut fn_ctx, blocked) = select_fn_trip_context(func, &base_ctx, prof);
                if blocked {
                    ct_pgo_blocked_count += 1;
                }
                let is_auto_ct = fn_ctx.secret_param_mask == 0 && is_crypto_or_ct_candidate(func);
                if !has_unknown_caller[fid] {
                    if fn_ctx.secret_param_mask == 0
                        && !is_auto_ct
                        && let Some(doms) = acc_arg_doms[fid].take()
                        && doms.iter().any(|&dom| dom != ValueDomain::top())
                    {
                        fn_ctx.verified_arg_domains = doms;
                    }
                    if let Some(lens) = acc_buf_lens[fid].take()
                        && lens.iter().any(|l| l.is_some_and(|v| v > 0))
                    {
                        fn_ctx.verified_buf_min_lens = lens;
                    }
                }
                ctxs[fid] = fn_ctx;

                if call_sites[fid]
                    .iter()
                    .any(|(callee_fid, _, _)| !has_unknown_caller[*callee_fid])
                {
                    wave_callers.push((fid, func.nodes.len()));
                }
            }
        }

        if wave_callers.is_empty() {
            continue;
        }

        let use_parallel = worker_cap > 1
            && wave_callers.len() >= 2
            && wave_callers.iter().map(|&(_, sz)| sz).sum::<usize>() >= 1500;
        let analyzed: Vec<Result<Vec<(usize, Vec<ValueDomain>, Vec<Option<usize>>)>, ()>> =
            if use_parallel {
                let mut order: Vec<usize> = (0..wave_callers.len()).collect();
                order.sort_by(|&a, &b| wave_callers[b].1.cmp(&wave_callers[a].1));
                if let Some(p) = pool {
                    let mod_ref = Arc::clone(m);
                    let sites_ref = Arc::clone(&call_sites);
                    let unknown_ref = Arc::new(has_unknown_caller.clone());
                    let wave_items: Arc<Vec<(usize, SccCallContext)>> = Arc::new(
                        wave_callers
                            .iter()
                            .map(|&(fid, _)| (fid, ctxs[fid].clone()))
                            .collect(),
                    );
                    p.steal_lpt_capped(wave_items.len(), order, worker_cap, move |idx| {
                        let (fid, ref ctx) = wave_items[idx];
                        analyze_caller_sites(&mod_ref, fid, ctx, &sites_ref[fid], &unknown_ref)
                    })
                    .into_iter()
                    .map(|slot| slot.unwrap_or(Err(())))
                    .collect()
                } else {
                    parallel_steal_lpt(&wave_callers, &order, |_, &(fid, _)| {
                        analyze_caller_sites(
                            m,
                            fid,
                            &ctxs[fid],
                            &call_sites[fid],
                            &has_unknown_caller,
                        )
                    })
                    .into_iter()
                    .map(|slot| slot.unwrap_or(Err(())))
                    .collect()
                }
            } else {
                wave_callers
                    .iter()
                    .map(|&(fid, _)| {
                        analyze_caller_sites(
                            m,
                            fid,
                            &ctxs[fid],
                            &call_sites[fid],
                            &has_unknown_caller,
                        )
                    })
                    .collect()
            };

        for ((fid, _), res) in wave_callers.into_iter().zip(analyzed) {
            match res {
                Err(()) => {
                    for (callee_fid, _, _) in &call_sites[fid] {
                        has_unknown_caller[*callee_fid] = true;
                    }
                }
                Ok(updates) => {
                    for (callee_fid, site_doms, site_lens) in updates {
                        if has_unknown_caller[callee_fid] {
                            continue;
                        }
                        merge_callee_site(
                            &mut acc_arg_doms[callee_fid],
                            &mut acc_buf_lens[callee_fid],
                            site_doms,
                            site_lens,
                        );
                    }
                }
            }
        }
    }

    (ctxs, is_rec, ct_pgo_blocked_count)
}
