//! Proven Step-1/Step-2 inductive cutpoint domain helpers for `Op::Theta` (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, ValueDomain};
use crate::opt::fixpoint::analyze_function_prevalidated;
use crate::tv::rvsdg_bv::EncodedFunctionBv;
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_i128, bv_u128, bveq, bvsge, bvsle, bvuge, bvule,
    smt_and, smt_ite, smt_not,
};

use super::ir_slice::{ThetaContext, collect_outer_refs, collect_outer_refs_in_nodes};
use super::schema::{UntrustedWitness, WitnessLoc, WitnessLoopCutpoint};
use super::step_mem::LocalState;
use super::verify::{run_negated_check, val_eq_for_ty};

pub(super) struct OuterRefsPlan {
    pub inv_outer_locs: Vec<(NodeId, ElemTy, ValueDomain, WitnessLoc)>,
    pub skip_outer_indices: Vec<usize>,
}

pub(super) fn collect_outer_refs_plan(
    ir: &Function,
    cp: &WitnessLoopCutpoint,
    ctx: &ThetaContext,
    w: &UntrustedWitness,
) -> Result<OuterRefsPlan, TvError> {
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let mut outer_refs = BTreeSet::new();
    collect_outer_refs(ir, cp.body_region, ir.root_region, &mut outer_refs);
    if let Some(gw) = &ctx.gamma_wrap {
        collect_outer_refs(ir, cp.body_region, gw.br_run, &mut outer_refs);
    }
    let post_non_proj: Vec<NodeId> = root_nodes[ctx.anchor_pos + 1..]
        .iter()
        .copied()
        .filter(|&nid| {
            !matches!(ir.nodes[nid].op, Op::Project { owner, .. } if owner == ctx.owner_node)
        })
        .collect();
    let mut post_outer = BTreeSet::new();
    collect_outer_refs_in_nodes(ir, &post_non_proj, ir.root_region, &mut post_outer);
    for &rid in &ir.regions[ir.root_region].results {
        if ir.nodes[rid].region == ir.root_region
            && !matches!(ir.nodes[rid].op, Op::Project { owner, .. } if owner == ctx.owner_node)
            && !post_non_proj.contains(&rid)
        {
            post_outer.insert(rid);
        }
    }
    outer_refs.extend(post_outer.iter().copied());
    let pre_loop_outer = collect_pre_loop_outer(ir, cp, ctx);
    outer_refs.retain(|nid| pre_loop_outer.contains(nid));
    let mut inv_outer_locs = Vec::new();
    let mut skip_outer_indices = Vec::new();
    for nid in outer_refs {
        let n = &ir.nodes[nid];
        if matches!(
            n.op,
            Op::ConstInt(_) | Op::ConstF32(_) | Op::MemInit | Op::BufPtr(_) | Op::SliceLen(_)
        ) || matches!(n.op, Op::Project { owner, .. } if owner == ctx.owner_node)
        {
            continue;
        }
        let root_buf = ir.params.iter().any(|p| {
            p.buf.is_some()
                && ir.regions[ir.root_region]
                    .arguments
                    .iter()
                    .position(|&a| a == nid)
                    == ir.params.iter().position(|q| std::ptr::eq(q, p))
        });
        if !n.ty.is_mem_token() && !root_buf {
            let loc = w.node_locs.get(&nid).copied().or_else(|| {
                ctx.gamma_wrap.as_ref().and_then(|gw| {
                    ir.regions[gw.br_run]
                        .arguments
                        .iter()
                        .position(|&a| a == nid)
                        .and_then(|k| w.node_locs.get(&gw.g_inputs[k]).copied())
                })
            });
            let Some(l) = loc else {
                return Err(TvError::LoweringStructure(format!(
                    "outer ref {nid} missing loc"
                )));
            };
            if post_outer.contains(&nid) && n.region == ir.root_region {
                skip_outer_indices.push(inv_outer_locs.len());
            }
            inv_outer_locs.push((nid, n.ty, n.ty.natural_domain(), l));
        }
    }
    Ok(OuterRefsPlan {
        inv_outer_locs,
        skip_outer_indices,
    })
}

pub(super) fn append_base_outer_checks(
    ctx: &ThetaContext,
    cp: &WitnessLoopCutpoint,
    plan: &OuterRefsPlan,
    base_ir: &EncodedFunctionBv,
    pre_st: &LocalState,
    hdr_cond: Option<&String>,
    skip_st_opt: Option<&(String, LocalState)>,
    const_regs: &[(u8, u64)],
    base_checks: &mut Vec<String>,
) -> Result<(), TvError> {
    let base_outer_off = usize::from(ctx.gamma_wrap.is_some()) + cp.carry_slots.len();
    let mut pre_eqs = Vec::with_capacity(plan.inv_outer_locs.len() + const_regs.len());
    for (k, &(_, ty, _, loc)) in plan.inv_outer_locs.iter().enumerate() {
        let hw = pre_st.read_loc(loc)?;
        let ir_v = &base_ir.returns[base_outer_off + k];
        if hw != *ir_v {
            pre_eqs.push(val_eq_for_ty(&hw, ir_v, ty));
        }
    }
    for &(r, c) in const_regs {
        pre_eqs.push(bveq(
            &pre_st.regs[usize::from(r)].bv,
            &crate::tv::smt2::bv_u64(c, 64),
        ));
    }
    if !pre_eqs.is_empty() {
        let conj = smt_and(&pre_eqs);
        base_checks.push(match hdr_cond {
            Some(hc) => smt_ite(hc, &conj, "true"),
            None => conj,
        });
    }
    if let Some((skip_cond, skip_st)) = skip_st_opt {
        let mut sk_eqs = Vec::with_capacity(plan.skip_outer_indices.len() + const_regs.len());
        for &k in &plan.skip_outer_indices {
            let (_, ty, _, loc) = plan.inv_outer_locs[k];
            let hw = skip_st.read_loc(loc)?;
            let ir_v = &base_ir.returns[base_outer_off + k];
            if hw != *ir_v {
                sk_eqs.push(val_eq_for_ty(&hw, ir_v, ty));
            }
        }
        for &(r, c) in const_regs {
            if skip_st.regs[usize::from(r)].concrete == Some(c) {
                sk_eqs.push(bveq(
                    &skip_st.regs[usize::from(r)].bv,
                    &crate::tv::smt2::bv_u64(c, 64),
                ));
            }
        }
        if !sk_eqs.is_empty() {
            base_checks.push(smt_ite(skip_cond, &smt_and(&sk_eqs), "true"));
        }
    }
    Ok(())
}

pub(super) struct DomainCand {
    pub is_outer: bool,
    pub idx: usize,
    pub nat: ValueDomain,
    pub pred: String,
}

pub(super) struct BaseInvProbe<'a> {
    pub b_base: &'a SmtBuilder,
    pub base_checks: &'a [String],
    pub timeout_ms: u32,
    pub uses_fp: bool,
    pub total_ms: &'a mut u64,
    pub max_ms: &'a mut u64,
}

pub(super) fn collect_pre_loop_outer(
    ir: &Function,
    cp: &WitnessLoopCutpoint,
    ctx: &ThetaContext,
) -> BTreeSet<NodeId> {
    let root_nodes = &ir.regions[ir.root_region].nodes;
    let mut out: BTreeSet<NodeId> = ir.regions[ir.root_region]
        .arguments
        .iter()
        .copied()
        .chain(root_nodes[..ctx.anchor_pos].iter().copied())
        .collect();
    if let Some(gw) = &ctx.gamma_wrap {
        let br_nodes = &ir.regions[gw.br_run].nodes;
        let t_pos = br_nodes
            .iter()
            .position(|&id| id == cp.theta_node)
            .unwrap_or(br_nodes.len());
        out.extend(ir.regions[gw.br_run].arguments.iter().copied());
        out.extend(br_nodes[..t_pos].iter().copied());
    }
    out
}

pub(super) fn analyze_hint_domains(ir: &Function) -> Option<BTreeMap<NodeId, ValueDomain>> {
    analyze_function_prevalidated(ir)
        .ok()
        .map(|f| f.node_domains)
}

pub(super) fn cand_interval_domain(
    ir: &Function,
    fix_doms: Option<&BTreeMap<NodeId, ValueDomain>>,
    nid: NodeId,
    ty: ElemTy,
) -> ValueDomain {
    let nat = ty.natural_domain();
    if ty.is_mem_token() || ty == ElemTy::F32 {
        return nat;
    }
    let mut dom = nat;
    if let Some(h) = ir.nodes.get(nid).and_then(|n| n.domain_hint) {
        dom = dom.meet(h);
    }
    if let Some(&fd) = fix_doms.and_then(|m| m.get(&nid)) {
        dom = dom.meet(fd);
    }
    if dom.is_empty() {
        nat
    } else {
        ValueDomain::range(dom.lo, dom.hi).meet(nat)
    }
}

pub(super) fn domain_pred(expr: &str, ty: ElemTy, dom: ValueDomain) -> String {
    if dom.is_empty() {
        return "false".to_owned();
    }
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);
    let u64_max = i128::from(u64::MAX);
    let mut clauses = Vec::new();
    if dom.lo >= 0 && dom.hi <= i64_max {
        clauses.push(bvsge(expr, &bv_i128(dom.lo, 64)));
        if dom.hi < i64_max {
            clauses.push(bvsle(expr, &bv_i128(dom.hi, 64)));
        }
    } else if ty.is_unsigned() || (!ty.is_signed() && dom.lo >= 0) {
        if dom.lo > 0 {
            clauses.push(bvuge(expr, &bv_u128(dom.lo as u128, 64)));
        }
        if dom.hi < u64_max {
            clauses.push(bvule(expr, &bv_u128(dom.hi as u128, 64)));
        }
    } else if ty.is_signed() || dom.hi <= i64_max {
        if dom.lo > i64_min {
            clauses.push(bvsge(expr, &bv_i128(dom.lo, 64)));
        }
        if dom.hi < i64_max {
            clauses.push(bvsle(expr, &bv_i128(dom.hi, 64)));
        }
    }
    smt_and(&clauses)
}

pub(super) fn build_entry_domain_cands(
    cp: &WitnessLoopCutpoint,
    carry_doms: &[ValueDomain],
    inv_outer_locs: &[(NodeId, ElemTy, ValueDomain, WitnessLoc)],
    pre_st: &LocalState,
    hdr_cond: Option<&String>,
) -> Result<Vec<DomainCand>, TvError> {
    let wrap = |p: String| hdr_cond.map_or_else(|| p.clone(), |hc| smt_ite(hc, &p, "true"));
    let mut cands = Vec::new();
    for (j, (slot, &dom)) in cp.carry_slots.iter().zip(carry_doms).enumerate() {
        let nat = slot.elem_ty.natural_domain();
        if !slot.elem_ty.is_mem_token() && dom != nat {
            cands.push(DomainCand {
                is_outer: false,
                idx: j,
                nat,
                pred: wrap(domain_pred(&pre_st.read_loc(slot.loc)?, slot.elem_ty, dom)),
            });
        }
    }
    for (k, &(_, ty, dom, loc)) in inv_outer_locs.iter().enumerate() {
        let nat = ty.natural_domain();
        if dom != nat {
            cands.push(DomainCand {
                is_outer: true,
                idx: k,
                nat,
                pred: wrap(domain_pred(&pre_st.read_loc(loc)?, ty, dom)),
            });
        }
    }
    Ok(cands)
}

pub(super) fn refine_proven_domains(
    sess: &mut Z3Session,
    probe: &mut BaseInvProbe<'_>,
    ir: &Function,
    cp: &WitnessLoopCutpoint,
    pre_st: &LocalState,
    hdr_cond: Option<&String>,
    skip_st_opt: Option<&(String, LocalState)>,
    inv_outer_locs: &mut [(NodeId, ElemTy, ValueDomain, WitnessLoc)],
) -> Result<
    (
        Vec<ValueDomain>,
        Vec<(NodeId, ElemTy, ValueDomain, WitnessLoc)>,
    ),
    TvError,
> {
    let fix_doms = analyze_hint_domains(ir);
    let mut carry_doms: Vec<ValueDomain> = cp
        .carry_slots
        .iter()
        .map(|s| cand_interval_domain(ir, fix_doms.as_ref(), s.arg_node, s.elem_ty))
        .collect();
    for (nid, ty, dom, _) in inv_outer_locs.iter_mut() {
        *dom = cand_interval_domain(ir, fix_doms.as_ref(), *nid, *ty);
    }
    let cands = build_entry_domain_cands(cp, &carry_doms, inv_outer_locs, pre_st, hdr_cond)?;
    let _ = prove_base_and_filter_cands(sess, probe, &cands, &mut carry_doms, inv_outer_locs)?;
    let exit_outer = filter_exit_outer_locs(sess, probe, inv_outer_locs, skip_st_opt)?;
    Ok((carry_doms, exit_outer))
}

pub(super) fn prove_base_and_filter_cands(
    sess: &mut Z3Session,
    probe: &mut BaseInvProbe<'_>,
    cands: &[DomainCand],
    carry_doms: &mut [ValueDomain],
    inv_outer_locs: &mut [(NodeId, ElemTy, ValueDomain, WitnessLoc)],
) -> Result<TvVerdict, TvError> {
    if cands.is_empty() {
        return Ok(TvVerdict::ProvenEquivalent);
    }
    let mut check_batch = |extra: &[String]| -> Result<TvVerdict, TvError> {
        let mut all = probe.base_checks.to_vec();
        all.extend(extra.iter().cloned());
        run_negated_check(
            sess,
            &mut probe.b_base.clone(),
            &smt_not(&smt_and(&all)),
            probe.timeout_ms,
            probe.uses_fp,
            probe.total_ms,
            probe.max_ms,
        )
    };
    let preds: Vec<String> = cands.iter().map(|c| c.pred.clone()).collect();
    if check_batch(&preds)? == TvVerdict::ProvenEquivalent {
        return Ok(TvVerdict::ProvenEquivalent);
    }
    for c in cands {
        if check_batch(std::slice::from_ref(&c.pred))? != TvVerdict::ProvenEquivalent {
            if c.is_outer {
                inv_outer_locs[c.idx].2 = c.nat;
            } else {
                carry_doms[c.idx] = c.nat;
            }
        }
    }
    Ok(TvVerdict::ProvenEquivalent)
}

pub(super) fn filter_exit_outer_locs(
    sess: &mut Z3Session,
    probe: &mut BaseInvProbe<'_>,
    inv_outer_locs: &[(NodeId, ElemTy, ValueDomain, WitnessLoc)],
    skip_st_opt: Option<&(String, LocalState)>,
) -> Result<Vec<(NodeId, ElemTy, ValueDomain, WitnessLoc)>, TvError> {
    let mut out = inv_outer_locs.to_vec();
    let Some((skip_cond, skip_st)) = skip_st_opt else {
        return Ok(out);
    };
    let mut checks = Vec::new();
    for (k, &(_, ty, dom, loc)) in inv_outer_locs.iter().enumerate() {
        if dom != ty.natural_domain() {
            let p = smt_ite(
                skip_cond,
                &domain_pred(&skip_st.read_loc(loc)?, ty, dom),
                "true",
            );
            checks.push((k, p));
        }
    }
    if checks.is_empty() {
        return Ok(out);
    }
    let mut run_one = |extra: &[String]| -> Result<bool, TvError> {
        let mut all = probe.base_checks.to_vec();
        all.extend(extra.iter().cloned());
        Ok(run_negated_check(
            sess,
            &mut probe.b_base.clone(),
            &smt_not(&smt_and(&all)),
            probe.timeout_ms,
            probe.uses_fp,
            probe.total_ms,
            probe.max_ms,
        )? == TvVerdict::ProvenEquivalent)
    };
    let batch: Vec<String> = checks.iter().map(|(_, p)| p.clone()).collect();
    if run_one(&batch)? {
        return Ok(out);
    }
    for (k, p) in checks {
        if !run_one(std::slice::from_ref(&p))? {
            out[k].2 = out[k].1.natural_domain();
        }
    }
    Ok(out)
}
