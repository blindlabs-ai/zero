use std::collections::BTreeMap;

use crate::ir::host_effect::{EffectClass, MIR_DROP, classify_host_effect_tag, fnv1a_u16};
use crate::ir::{
    BufAccess, ElemTy, Function, MemSliceToken, NodeId, Op, RegionId, RegionKind, RvsdgModule,
    effects_commute,
};

use super::super::types::{CalleeEligibility, InlineBudget, ResolvedCallSite};

/// Ambiguity-safe `op_tag -> fid` resolver for module functions.
pub(crate) struct TagIndex {
    exact: BTreeMap<u16, Option<usize>>,
    short: BTreeMap<u16, Option<usize>>,
}

impl TagIndex {
    pub fn build(m: &RvsdgModule) -> Self {
        let mut exact = BTreeMap::new();
        let mut short = BTreeMap::new();
        for (fid, f) in m.functions.iter().enumerate() {
            Self::insert(&mut exact, fnv1a_u16(&f.name), fid);
            if let Some(sh) = f.name.rsplit("::").next()
                && sh != f.name
            {
                Self::insert(&mut short, fnv1a_u16(sh), fid);
            }
        }
        Self { exact, short }
    }

    fn insert(map: &mut BTreeMap<u16, Option<usize>>, tag: u16, fid: usize) {
        match map.get_mut(&tag) {
            None => {
                map.insert(tag, Some(fid));
            }
            Some(slot) if *slot != Some(fid) => {
                *slot = None;
            }
            Some(_) => {}
        }
    }

    pub fn resolve(&self, op_tag: u16) -> Option<usize> {
        if op_tag == MIR_DROP || classify_host_effect_tag(op_tag) != EffectClass::CapabilityCall {
            return None;
        }
        if let Some(entry) = self.exact.get(&op_tag) {
            return *entry;
        }
        self.short.get(&op_tag).copied().flatten()
    }
}

/// Evaluates whether `func` qualifies as an acyclic pure-DAG inline callee.
pub fn check_callee_eligibility(
    func: &Function,
    is_recursive: bool,
    depth: usize,
    budget: &InlineBudget,
) -> CalleeEligibility {
    let mut out = CalleeEligibility {
        is_eligible: false,
        has_theta: false,
        has_mem_writes: false,
        node_count: func.nodes.len(),
        buf_count: func.bufs.len(),
        depth,
    };
    if is_recursive
        || func.name.is_empty()
        || func.nodes.len() > budget.max_callee_nodes
        || func.validate().is_err()
    {
        return out;
    }
    let root = &func.regions[func.root_region];
    if func.params.len() != root.arguments.len()
        || func.return_tys.len() > 2
        || root.results.len() != func.return_tys.len()
        || func.return_tys.contains(&ElemTy::Ptr)
    {
        return out;
    }
    if !budget.allow_ro_and_mut_bufs && !func.bufs.is_empty() {
        return out;
    }
    if !func
        .bufs
        .iter()
        .all(|b| matches!(b.access, BufAccess::ReadOnly | BufAccess::MutNoAlias))
    {
        return out;
    }
    let mut bound_bufs = vec![false; func.bufs.len()];
    for p in &func.params {
        if let Some(b) = p.buf {
            let bi = usize::from(b);
            if bi >= bound_bufs.len() || bound_bufs[bi] || p.ty != ElemTy::Ptr {
                return out;
            }
            bound_bufs[bi] = true;
        } else if p.ty.is_mem_token() || p.ty == ElemTy::Ptr {
            return out;
        }
    }
    if bound_bufs.iter().any(|&ok| !ok) {
        return out;
    }
    let mut reg_work = vec![func.root_region];
    while let Some(rid) = reg_work.pop() {
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Alloc { .. }
                | Op::Free { .. }
                | Op::CheckGen { .. }
                | Op::HostEffect { .. } => {
                    return out;
                }
                Op::Gamma { branches, .. } => reg_work.extend_from_slice(branches),
                Op::Theta { body, .. } => {
                    if !budget.allow_pure_theta {
                        return out;
                    }
                    out.has_theta = true;
                    reg_work.push(*body);
                }
                Op::Store { .. } | Op::Init { .. } => out.has_mem_writes = true,
                _ => {}
            }
        }
    }
    out.is_eligible = true;
    out
}

pub(crate) fn resolve_caller_buf_id(caller: &Function, nid: NodeId, depth: usize) -> Option<u8> {
    if depth > 16 {
        return None;
    }
    match caller.nodes.get(nid)?.op {
        Op::BufPtr(b) => Some(b),
        Op::RegionArg { region, index } => {
            if region == caller.root_region {
                return caller.params.get(index).and_then(|p| p.buf);
            }
            match caller.regions.get(region)?.kind {
                RegionKind::GammaBranch { gamma_node, .. } => {
                    if let Op::Gamma { inputs, .. } = &caller.nodes.get(gamma_node)?.op {
                        resolve_caller_buf_id(caller, *inputs.get(index)?, depth + 1)
                    } else {
                        None
                    }
                }
                RegionKind::ThetaBody { theta_node } => {
                    if let Op::Theta { inputs, body, .. } = &caller.nodes.get(theta_node)?.op {
                        let next_id = *caller.regions.get(*body)?.results.get(index + 1)?;
                        if next_id == nid {
                            resolve_caller_buf_id(caller, *inputs.get(index)?, depth + 1)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                RegionKind::Root => None,
            }
        }
        _ => None,
    }
}

pub(crate) fn check_buf_map_disjoint(
    caller: &Function,
    callee: &Function,
    buf_map: &[(u8, u8)],
) -> bool {
    if buf_map.len() != callee.bufs.len() {
        return false;
    }
    for i in 0..buf_map.len() {
        for j in (i + 1)..buf_map.len() {
            let (gi, fi) = (usize::from(buf_map[i].0), usize::from(buf_map[i].1));
            let (gj, fj) = (usize::from(buf_map[j].0), usize::from(buf_map[j].1));
            if gi == gj {
                return false;
            }
            let mi = callee.bufs[gi].access == BufAccess::MutNoAlias
                || caller.bufs[fi].access == BufAccess::MutNoAlias;
            let mj = callee.bufs[gj].access == BufAccess::MutNoAlias
                || caller.bufs[fj].access == BufAccess::MutNoAlias;
            let ti = MemSliceToken::from_buf_decl(&caller.bufs[fi], mi);
            let tj = MemSliceToken::from_buf_decl(&caller.bufs[fj], mj);
            if !effects_commute(ti, tj) {
                return false;
            }
            if (mi || mj)
                && (fi == fj || caller.bufs[fi].alias_group == caller.bufs[fj].alias_group)
            {
                return false;
            }
        }
    }
    true
}

fn match_call_site(
    caller: &Function,
    callee: &Function,
    callee_fid: usize,
    callee_writes_mem: bool,
    call_node: NodeId,
    companion_mem_node: Option<NodeId>,
    region: RegionId,
) -> Option<ResolvedCallSite> {
    let call = caller.nodes.get(call_node)?;
    let Op::HostEffect { mem, args, .. } = &call.op else {
        return None;
    };
    if args.len() != callee.params.len() {
        return None;
    }
    let ret_ok = if callee.return_tys.is_empty() {
        call.ty == ElemTy::MemToken
    } else {
        call.ty == callee.return_tys[0]
    };
    if !ret_ok {
        return None;
    }
    if callee_writes_mem && call.ty != ElemTy::MemToken && companion_mem_node.is_none() {
        return None;
    }

    let mut buf_map = Vec::with_capacity(callee.bufs.len());
    for (p, &arg_nid) in callee.params.iter().zip(args) {
        if let Some(gb) = p.buf {
            let fb = resolve_caller_buf_id(caller, arg_nid, 0)?;
            let g_decl = callee.bufs.get(usize::from(gb))?;
            let f_decl = caller.bufs.get(usize::from(fb))?;
            if g_decl.elem_ty != f_decl.elem_ty {
                return None;
            }
            if g_decl.access == BufAccess::MutNoAlias && f_decl.access != BufAccess::MutNoAlias {
                return None;
            }
            buf_map.push((gb, fb));
        } else if caller.nodes.get(arg_nid)?.ty != p.ty {
            return None;
        }
    }
    buf_map.sort_unstable_by_key(|&(gb, _)| gb);
    if !check_buf_map_disjoint(caller, callee, &buf_map) {
        return None;
    }

    Some(ResolvedCallSite {
        call_node,
        companion_mem_node,
        region,
        callee_fid,
        param_map: args.clone(),
        buf_map,
        mem_in: *mem,
    })
}

struct CollectCtx<'a> {
    caller_fid: usize,
    funcs: &'a [Function],
    eligs: &'a [CalleeEligibility],
    tags: &'a TagIndex,
    budget: &'a InlineBudget,
    out: Vec<ResolvedCallSite>,
}

/// Collects eligible pure-DAG call sites in `caller` in deterministic preorder.
pub(crate) fn collect_eligible_sites(
    caller_fid: usize,
    caller: &Function,
    funcs: &[Function],
    eligs: &[CalleeEligibility],
    tags: &TagIndex,
    budget: &InlineBudget,
) -> Vec<ResolvedCallSite> {
    let mut ctx = CollectCtx {
        caller_fid,
        funcs,
        eligs,
        tags,
        budget,
        out: Vec::new(),
    };
    collect_region(caller, caller.root_region, &mut ctx);
    ctx.out
}

fn collect_region(caller: &Function, rid: RegionId, ctx: &mut CollectCtx<'_>) {
    let nodes = &caller.regions[rid].nodes;
    let mut i = 0usize;
    while i < nodes.len() {
        let nid = nodes[i];
        let node = &caller.nodes[nid];
        match &node.op {
            Op::HostEffect { mem, op_tag, .. } => {
                if let Some(callee_fid) = ctx.tags.resolve(*op_tag)
                    && callee_fid != ctx.caller_fid
                    && ctx.eligs[callee_fid].is_eligible
                    && ctx.eligs[callee_fid].depth < ctx.budget.max_depth
                {
                    let companion = nodes.get(i + 1).copied().filter(|&next_id| {
                        let next_n = &caller.nodes[next_id];
                        next_n.ty.is_mem_token()
                            && matches!(
                                &next_n.op,
                                Op::HostEffect { mem: m2, op_tag: t2, args: a2 }
                                    if *m2 == *mem && *t2 == *op_tag && a2.as_slice() == [nid]
                            )
                    });
                    if let Some(site) = match_call_site(
                        caller,
                        &ctx.funcs[callee_fid],
                        callee_fid,
                        ctx.eligs[callee_fid].has_mem_writes,
                        nid,
                        companion,
                        rid,
                    ) {
                        ctx.out.push(site);
                        if companion.is_some() {
                            i += 2;
                            continue;
                        }
                    }
                }
            }
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_region(caller, br, ctx);
                }
            }
            Op::Theta { body, .. } => {
                collect_region(caller, *body, ctx);
            }
            _ => {}
        }
        i += 1;
    }
}
