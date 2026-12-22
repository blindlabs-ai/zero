//! In-place post-`HostEffect` region-local `GuardedBailout` `Gamma` splitting
//! for root-level non-entry-computable `Op::SafetyAssert` and `Op::Mul` overflow.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ir::{
    CmpKind, ElemTy, Function, NodeId, Op, ReducedState, RegionId, RegionKind, ValueDomain,
    eval_op_domain_with_nodes,
};
use crate::opt::fixpoint::audit_fast::{FastLiveness, PredCone};
use crate::opt::fixpoint::init_root_state;
use crate::opt::ir_util::remap_op_ids;

use super::build::isqrt_u128;
use super::collect::check_entry_computable;
use super::split::{compose_node_map, mk_gamma_br};
use super::{and_fold_balanced, clone_region_into, push_bailout_body};

const MAX_LOCAL_SPLITS: usize = 4;
const MAX_POST_SPLIT_NODES: usize = 4096;

#[derive(Clone, Copy)]
enum SplitKind {
    SafetyAssert {
        mem: NodeId,
        cond: NodeId,
    },
    Mul {
        a: NodeId,
        b: NodeId,
        ty: ElemTy,
        da: ValueDomain,
        db: ValueDomain,
        bail_mem: Option<NodeId>,
    },
}

#[derive(Clone, Copy)]
struct SplitSite {
    pos: usize,
    kind: SplitKind,
}

#[derive(Clone, Copy)]
struct LocalMulSplit {
    a_dst: NodeId,
    b_dst: NodeId,
    ty: ElemTy,
    bound: i64,
}

/// Splits non-entry-computable `Op::SafetyAssert` and checked `Op::Mul` nodes
/// in `R0` (and its local bailout continuations) in-place into
/// `Gamma(pred, 0xBA11, continuation)` up to `MAX_LOCAL_SPLITS` times.
pub(super) fn try_local_post_host_bailout_split(
    func: &Function,
    prevalidated: bool,
) -> Option<(Function, usize, Rc<FastLiveness>)> {
    let has_candidate = func.regions[func.root_region].nodes.iter().any(|&nid| {
        let n = &func.nodes[nid];
        matches!(n.op, Op::SafetyAssert { .. })
            || (matches!(n.op, Op::Mul(..)) && n.checked_overflow && n.ty.is_int())
    });
    if !has_candidate
        || (!prevalidated && func.validate().is_err())
        || func.nodes.len() > MAX_POST_SPLIT_NODES
    {
        return None;
    }
    let mut cur = func.clone();
    let mut target_reg = cur.root_region;
    let mut splits = 0usize;
    let mut last_lv: Option<Rc<FastLiveness>> = None;

    while splits < MAX_LOCAL_SPLITS {
        let lv = Rc::new(FastLiveness::compute(&cur));
        let mut st = compute_state_at_region_entry(&cur, target_reg, &lv);
        last_lv = Some(Rc::clone(&lv));
        let Some(site) = find_split_site(&cur, target_reg, &mut st, &lv) else {
            break;
        };
        let Ok((next_fn, next_ok_reg)) = apply_local_split(&cur, target_reg, site) else {
            break;
        };
        if next_fn.nodes.len() > MAX_POST_SPLIT_NODES || next_fn.validate().is_err() {
            break;
        }
        cur = next_fn;
        target_reg = next_ok_reg;
        last_lv = None;
        splits += 1;
    }

    if splits == 0 {
        return None;
    }
    let final_lv = last_lv.unwrap_or_else(|| Rc::new(FastLiveness::compute(&cur)));
    Some((cur, splits, final_lv))
}

fn compute_state_at_region_entry(
    func: &Function,
    target_reg: RegionId,
    lv: &FastLiveness,
) -> ReducedState {
    let mut st = init_root_state(func);
    if target_reg == func.root_region {
        return st;
    }
    let mut chain = Vec::new();
    let mut cur = target_reg;
    while cur != func.root_region {
        let RegionKind::GammaBranch {
            gamma_node,
            branch_idx,
        } = func.regions[cur].kind
        else {
            return st;
        };
        let parent = func.nodes[gamma_node].region;
        chain.push((parent, gamma_node, branch_idx, cur));
        cur = parent;
    }
    chain.reverse();
    for (reg_id, gamma_node, branch_idx, br_reg) in chain {
        advance_region_state_until(func, reg_id, gamma_node, &mut st, lv);
        let Op::Gamma {
            pred,
            inputs,
            branches,
            ..
        } = &func.nodes[gamma_node].op
        else {
            break;
        };
        let pred_cone = if branches.len() == 2 {
            lv.gamma_pred_cone(func, *pred)
        } else {
            PredCone::Empty
        };
        let mut tracked = None;
        st = lv.project_region_state(
            func,
            &st,
            &mut tracked,
            br_reg,
            (branches.len() == 2).then_some((*pred, &pred_cone)),
            inputs,
            &[],
        );
        if branches.len() == 2 {
            func.refine_pred_state(&mut st, *pred, branch_idx == 1);
        }
        let br_args = &func.regions[br_reg].arguments;
        for (&inp, &arg) in inputs.iter().zip(br_args) {
            if lv.is_live_arg(arg) {
                st.values.insert(arg, st.domain(inp));
                let an = &func.nodes[arg];
                if an.ty.is_int() && !an.ty.is_mem_token() && arg != inp && lv.is_dbm_relevant(arg)
                {
                    let _ = st.dbm.assign_offset(arg, inp, 0);
                }
            }
        }
        if st.dbm.pack_count() > 0 {
            let _ = st.dbm.close();
        }
    }
    st
}

fn advance_region_state_until(
    func: &Function,
    reg_id: RegionId,
    stop_nid: NodeId,
    st: &mut ReducedState,
    lv: &FastLiveness,
) {
    for (pos, &nid) in func.regions[reg_id].nodes.iter().enumerate() {
        if nid == stop_nid {
            break;
        }
        step_local_node_state(func, nid, st, lv);
        lv.prune_dead_after_step(reg_id, pos, st);
    }
}

fn step_local_node_state(func: &Function, nid: NodeId, st: &mut ReducedState, lv: &FastLiveness) {
    let node = &func.nodes[nid];
    if let Op::SafetyAssert { cond, .. } = &node.op {
        func.refine_pred_state(st, *cond, true);
        return;
    }
    let d = match &node.op {
        Op::HostEffect { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } => {
            node.ty.natural_domain()
        }
        Op::SliceLen(buf) => {
            let _ = st.dbm.track(nid);
            if let Some(len) = func.bufs.get(usize::from(*buf)).and_then(|b| b.known_len()) {
                let lv = len as i128;
                let _ = st.dbm.add_lower(nid, lv);
                let _ = st.dbm.add_upper(nid, lv);
                ValueDomain::exact(lv)
            } else {
                let _ = st.dbm.add_lower(nid, 0);
                let _ = st.dbm.add_upper(nid, i128::from(i64::MAX));
                ValueDomain::range(0, i128::from(i64::MAX))
            }
        }
        _ => eval_op_domain_with_nodes(&node.op, node.ty, st, &func.bufs, Some(&func.nodes)),
    };
    let d = node
        .domain_hint
        .filter(|_| !matches!(node.op, Op::HostEffect { .. }))
        .map_or(d, |h| d.meet(h));
    st.values.insert(nid, d);
    if node.ty.is_int()
        && !node.ty.is_mem_token()
        && lv.is_dbm_relevant(nid)
        && d.lo >= i128::from(i64::MIN)
        && d.hi <= i128::from(i64::MAX)
    {
        let _ = st.dbm.track(nid);
        let _ = st.dbm.add_lower(nid, d.lo);
        let _ = st.dbm.add_upper(nid, d.hi);
    }
}

fn find_split_site(
    func: &Function,
    reg_id: RegionId,
    st: &mut ReducedState,
    lv: &FastLiveness,
) -> Option<SplitSite> {
    let mut latest_mem = func.regions[reg_id]
        .arguments
        .iter()
        .copied()
        .rfind(|&id| func.nodes[id].ty == ElemTy::MemToken);

    for (pos, &nid) in func.regions[reg_id].nodes.iter().enumerate() {
        let node = &func.nodes[nid];
        match &node.op {
            Op::SafetyAssert { mem, cond, .. } => {
                if st.domain(*cond).contains(0)
                    && func.eval_rel_bool(st, *cond) != Some(true)
                    && !check_entry_computable(func, *cond)
                {
                    return Some(SplitSite {
                        pos,
                        kind: SplitKind::SafetyAssert {
                            mem: *mem,
                            cond: *cond,
                        },
                    });
                }
            }
            Op::Mul(a, b) if node.checked_overflow && node.ty.is_int() => {
                let (da, db, nat) = (st.domain(*a), st.domain(*b), node.ty.natural_domain());
                let safe = [
                    da.lo.checked_mul(db.lo),
                    da.lo.checked_mul(db.hi),
                    da.hi.checked_mul(db.lo),
                    da.hi.checked_mul(db.hi),
                ]
                .into_iter()
                .all(|o| o.is_some_and(|v| v >= nat.lo && v <= nat.hi));
                if !safe && (!check_entry_computable(func, *a) || !check_entry_computable(func, *b))
                {
                    return Some(SplitSite {
                        pos,
                        kind: SplitKind::Mul {
                            a: *a,
                            b: *b,
                            ty: node.ty,
                            da,
                            db,
                            bail_mem: latest_mem,
                        },
                    });
                }
            }
            _ => {}
        }
        step_local_node_state(func, nid, st, lv);
        lv.prune_dead_after_step(reg_id, pos, st);
        if node.ty == ElemTy::MemToken {
            latest_mem = Some(nid);
        }
    }
    None
}

struct SplitPlan {
    target_reg: RegionId,
    site: SplitSite,
    new_ok_reg: Option<RegionId>,
}

fn apply_local_split(
    src: &Function,
    target_reg: RegionId,
    site: SplitSite,
) -> Result<(Function, RegionId), ()> {
    let mut dst = Function::new(src.name.clone());
    (dst.params, dst.bufs, dst.return_tys) =
        (src.params.clone(), src.bufs.clone(), src.return_tys.clone());
    let mut root_map = BTreeMap::new();
    for &old_arg in &src.regions[src.root_region].arguments {
        let an = &src.nodes[old_arg];
        let new_arg = dst.add_region_arg(dst.root_region, an.ty, an.domain_hint);
        root_map.insert(old_arg, new_arg);
    }
    let mut plan = SplitPlan {
        target_reg,
        site,
        new_ok_reg: None,
    };
    let dst_root = dst.root_region;
    clone_region_with_split(
        src,
        src.root_region,
        &mut dst,
        dst_root,
        &root_map,
        &mut plan,
    )?;
    let ok_reg = plan.new_ok_reg.ok_or(())?;
    Ok((dst, ok_reg))
}

fn clone_region_with_split(
    src: &Function,
    src_reg: RegionId,
    dst: &mut Function,
    dst_reg: RegionId,
    outer_map: &BTreeMap<NodeId, NodeId>,
    plan: &mut SplitPlan,
) -> Result<(), ()> {
    if src_reg != plan.target_reg {
        let mut map = outer_map.clone();
        for &nid in &src.regions[src_reg].nodes {
            if map.contains_key(&nid) {
                continue;
            }
            let node = &src.nodes[nid];
            let new_id = match &node.op {
                Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    output_tys,
                } => {
                    let new_inputs = inputs.iter().map(|id| map[id]).collect();
                    let mut new_branches = Vec::with_capacity(branches.len());
                    for (branch_idx, &br) in branches.iter().enumerate() {
                        let dst_sub = dst.new_region(
                            dst_reg,
                            RegionKind::GammaBranch {
                                gamma_node: 0,
                                branch_idx,
                            },
                        );
                        let mut sub_map = map.clone();
                        for &src_arg in &src.regions[br].arguments {
                            let an = &src.nodes[src_arg];
                            sub_map.insert(
                                src_arg,
                                dst.add_region_arg(dst_sub, an.ty, an.domain_hint),
                            );
                        }
                        if plan.new_ok_reg.is_none()
                            && region_is_ancestor_or_eq(src, br, plan.target_reg)
                        {
                            clone_region_with_split(src, br, dst, dst_sub, &sub_map, plan)?;
                        } else {
                            clone_region_into(src, br, dst, dst_sub, &sub_map);
                        }
                        new_branches.push(dst_sub);
                    }
                    dst.push_node(
                        dst_reg,
                        node.ty,
                        Op::Gamma {
                            pred: map[pred],
                            inputs: new_inputs,
                            branches: new_branches,
                            output_tys: output_tys.clone(),
                        },
                    )
                }
                Op::Theta {
                    inputs,
                    body,
                    output_tys,
                } => {
                    let new_inputs = inputs.iter().map(|id| map[id]).collect();
                    let dst_body = dst.new_region(dst_reg, RegionKind::ThetaBody { theta_node: 0 });
                    let mut sub_map = map.clone();
                    for &src_arg in &src.regions[*body].arguments {
                        let an = &src.nodes[src_arg];
                        sub_map
                            .insert(src_arg, dst.add_region_arg(dst_body, an.ty, an.domain_hint));
                    }
                    clone_region_into(src, *body, dst, dst_body, &sub_map);
                    dst.push_node(
                        dst_reg,
                        node.ty,
                        Op::Theta {
                            inputs: new_inputs,
                            body: dst_body,
                            output_tys: output_tys.clone(),
                        },
                    )
                }
                _ => clone_simple_node(node, dst, dst_reg, &map),
            };
            map.insert(nid, new_id);
        }
        copy_proof_guards(src, src_reg, dst, dst_reg, &map);
        dst.set_results(
            dst_reg,
            src.regions[src_reg]
                .results
                .iter()
                .map(|r| map[r])
                .collect(),
        );
        return Ok(());
    }

    let site = plan.site;
    let mut map = outer_map.clone();
    let reg_nodes = &src.regions[src_reg].nodes;
    for &nid in &reg_nodes[..site.pos] {
        if !map.contains_key(&nid) {
            let new_id = clone_region_node(src, &src.nodes[nid], dst, dst_reg, &map);
            map.insert(nid, new_id);
        }
    }
    copy_proof_guards(src, src_reg, dst, dst_reg, &map);

    let (pred_dst, bail_mem_dst, mul_split) = match site.kind {
        SplitKind::SafetyAssert { mem, cond } => (map[&cond], map[&mem], None),
        SplitKind::Mul {
            a,
            b,
            ty,
            da,
            db,
            bail_mem,
        } => {
            let b_mem = bail_mem
                .and_then(|m| map.get(&m).copied())
                .unwrap_or_else(|| dst.push_node(dst_reg, ElemTy::MemToken, Op::MemInit));
            let (pred, m_split) =
                emit_local_mul_guard(dst, dst_reg, (map[&a], map[&b]), (da, db), ty)?;
            (pred, b_mem, m_split)
        }
    };

    let mut used_src = BTreeSet::new();
    collect_tail_refs(src, src_reg, site.pos, &mut used_src);
    if let SplitKind::SafetyAssert { cond, .. } = site.kind {
        used_src.insert(cond);
    }
    let mut gamma_inputs = vec![bail_mem_dst];
    for src_id in used_src {
        if let Some(&dst_id) = map.get(&src_id)
            && !gamma_inputs.contains(&dst_id)
        {
            gamma_inputs.push(dst_id);
        }
    }
    if let Some(ms) = mul_split {
        if !gamma_inputs.contains(&ms.a_dst) {
            gamma_inputs.push(ms.a_dst);
        }
        if !gamma_inputs.contains(&ms.b_dst) {
            gamma_inputs.push(ms.b_dst);
        }
    }

    let ret_tys: Vec<ElemTy> = src.regions[src_reg]
        .results
        .iter()
        .map(|&r| src.nodes[r].ty)
        .collect();

    let bail_br = dst.new_region(
        dst_reg,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let bail_args: Vec<NodeId> = gamma_inputs
        .iter()
        .map(|&i| dst.add_region_arg(bail_br, dst.nodes[i].ty, None))
        .collect();
    push_bailout_body(dst, bail_br, bail_args[0], &ret_tys);

    let ok_br = dst.new_region(
        dst_reg,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let ok_args: Vec<NodeId> = gamma_inputs
        .iter()
        .map(|&i| dst.add_region_arg(ok_br, dst.nodes[i].ty, None))
        .collect();
    let dst_to_ok: BTreeMap<NodeId, NodeId> = gamma_inputs
        .iter()
        .copied()
        .zip(ok_args.iter().copied())
        .collect();
    let mut ok_map = map.clone();
    for (&orig_id, &dst_id) in &map {
        if let Some(&ok_arg) = dst_to_ok.get(&dst_id) {
            ok_map.insert(orig_id, ok_arg);
        }
    }
    if let Some(ms) = mul_split {
        let leaf_ms = LocalMulSplit {
            a_dst: dst_to_ok[&ms.a_dst],
            b_dst: dst_to_ok[&ms.b_dst],
            ty: ms.ty,
            bound: ms.bound,
        };
        let tail_ctx = MulTailCtx {
            src,
            src_reg,
            start_pos: site.pos,
            ret_tys: &ret_tys,
        };
        emit_mul_tail_split(
            &tail_ctx, dst, ok_br, ok_args[0], &ok_map, &dst_to_ok, leaf_ms,
        );
    } else {
        clone_region_tail(src, src_reg, site.pos, dst, ok_br, &ok_map);
    }
    plan.new_ok_reg = Some(ok_br);

    finish_gamma_region(
        dst,
        dst_reg,
        pred_dst,
        gamma_inputs,
        bail_br,
        ok_br,
        &ret_tys,
    );
    Ok(())
}

fn region_is_ancestor_or_eq(func: &Function, reg: RegionId, target: RegionId) -> bool {
    let mut cur = Some(target);
    while let Some(r) = cur {
        if r == reg {
            return true;
        }
        cur = func.regions[r].parent;
    }
    false
}

fn clone_simple_node(
    node: &crate::ir::Node,
    dst: &mut Function,
    dst_reg: RegionId,
    map: &BTreeMap<NodeId, NodeId>,
) -> NodeId {
    let mut new_op = node.op.clone();
    let _ = remap_op_ids(&mut new_op, |id| map[&id]);
    let id = dst.push_node_checked(dst_reg, node.ty, new_op, node.checked_overflow);
    dst.nodes[id].domain_hint = node.domain_hint;
    id
}

fn clone_region_node(
    src: &Function,
    node: &crate::ir::Node,
    dst: &mut Function,
    dst_reg: RegionId,
    map: &BTreeMap<NodeId, NodeId>,
) -> NodeId {
    match &node.op {
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } => {
            let new_inputs = inputs.iter().map(|id| map[id]).collect();
            let new_branches = branches
                .iter()
                .enumerate()
                .map(|(branch_idx, &br)| {
                    let dst_sub = dst.new_region(
                        dst_reg,
                        RegionKind::GammaBranch {
                            gamma_node: 0,
                            branch_idx,
                        },
                    );
                    let mut sub_map = map.clone();
                    for &src_arg in &src.regions[br].arguments {
                        let an = &src.nodes[src_arg];
                        sub_map.insert(src_arg, dst.add_region_arg(dst_sub, an.ty, an.domain_hint));
                    }
                    clone_region_into(src, br, dst, dst_sub, &sub_map);
                    dst_sub
                })
                .collect();
            dst.push_node(
                dst_reg,
                node.ty,
                Op::Gamma {
                    pred: map[pred],
                    inputs: new_inputs,
                    branches: new_branches,
                    output_tys: output_tys.clone(),
                },
            )
        }
        Op::Theta {
            inputs,
            body,
            output_tys,
        } => {
            let new_inputs = inputs.iter().map(|id| map[id]).collect();
            let dst_body = dst.new_region(dst_reg, RegionKind::ThetaBody { theta_node: 0 });
            let mut sub_map = map.clone();
            for &src_arg in &src.regions[*body].arguments {
                let an = &src.nodes[src_arg];
                sub_map.insert(src_arg, dst.add_region_arg(dst_body, an.ty, an.domain_hint));
            }
            clone_region_into(src, *body, dst, dst_body, &sub_map);
            dst.push_node(
                dst_reg,
                node.ty,
                Op::Theta {
                    inputs: new_inputs,
                    body: dst_body,
                    output_tys: output_tys.clone(),
                },
            )
        }
        _ => clone_simple_node(node, dst, dst_reg, map),
    }
}

fn clone_region_tail(
    src: &Function,
    src_reg: RegionId,
    start_pos: usize,
    dst: &mut Function,
    dst_reg: RegionId,
    outer_map: &BTreeMap<NodeId, NodeId>,
) {
    let mut map = outer_map.clone();
    for &nid in &src.regions[src_reg].nodes[start_pos..] {
        if !map.contains_key(&nid) {
            let new_id = clone_region_node(src, &src.nodes[nid], dst, dst_reg, &map);
            map.insert(nid, new_id);
        }
    }
    copy_proof_guards(src, src_reg, dst, dst_reg, &map);
    dst.set_results(
        dst_reg,
        src.regions[src_reg]
            .results
            .iter()
            .map(|r| map[r])
            .collect(),
    );
}

fn copy_proof_guards(
    src: &Function,
    src_reg: RegionId,
    dst: &mut Function,
    dst_reg: RegionId,
    map: &BTreeMap<NodeId, NodeId>,
) {
    for (&op_id, &g_id) in &src.regions[src_reg].proof_guards {
        if let (Some(&no), Some(&ng)) = (map.get(&op_id), map.get(&g_id)) {
            dst.bind_proof_guard(dst_reg, no, ng);
        }
    }
}

fn collect_tail_refs(
    src: &Function,
    reg_id: RegionId,
    start_pos: usize,
    out: &mut BTreeSet<NodeId>,
) {
    let mut ops = Vec::new();
    for &nid in &src.regions[reg_id].nodes[start_pos..] {
        collect_node_refs(src, nid, &mut ops, out);
    }
    out.extend(src.regions[reg_id].results.iter().copied());
}

fn collect_node_refs(
    src: &Function,
    nid: NodeId,
    ops: &mut Vec<NodeId>,
    out: &mut BTreeSet<NodeId>,
) {
    ops.clear();
    let op = &src.nodes[nid].op;
    op.operands(ops);
    out.extend(ops.iter().copied());
    match op {
        Op::Gamma { branches, .. } => {
            for &br in branches {
                collect_tail_refs(src, br, 0, out);
            }
        }
        Op::Theta { body, .. } => {
            collect_tail_refs(src, *body, 0, out);
        }
        _ => {}
    }
}

fn emit_local_const_factor_mul_guard(
    dst: &mut Function,
    reg: RegionId,
    rx: NodeId,
    dx: ValueDomain,
    c: i128,
    ty: ElemTy,
) -> NodeId {
    if c == 0 {
        return dst.push_node(reg, ElemTy::Bool, Op::ConstInt(1));
    }
    let nat = ty.natural_domain();
    let mut cs = Vec::new();
    if ty.is_unsigned() {
        let hi = nat.hi / c;
        let ch = dst.push_node(reg, ty, Op::ConstInt((hi as u64) as i64));
        cs.push(dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ule, rx, ch)));
    } else {
        let (lo, hi) = if c > 0 {
            ((nat.lo / c).max(nat.lo), (nat.hi / c).min(nat.hi))
        } else {
            ((nat.hi / c).max(nat.lo), (nat.lo / c).min(nat.hi))
        };
        if dx.lo < lo {
            let cl = dst.push_node(reg, ty, Op::ConstInt(lo as i64));
            cs.push(dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ge, rx, cl)));
        }
        if dx.hi > hi {
            let ch = dst.push_node(reg, ty, Op::ConstInt(hi as i64));
            cs.push(dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Le, rx, ch)));
        }
    }
    if cs.is_empty() {
        dst.push_node(reg, ElemTy::Bool, Op::ConstInt(1))
    } else {
        and_fold_balanced(dst, reg, &cs)
    }
}

fn try_emit_local_bounded_mul_guard(
    dst: &mut Function,
    reg: RegionId,
    rx: NodeId,
    dx: ValueDomain,
    d_self: ValueDomain,
    s: i128,
    nat_hi: i128,
    ty: ElemTy,
) -> Option<NodeId> {
    let max_abs = d_self.lo.abs().max(d_self.hi.abs());
    if max_abs <= 0 || max_abs > s {
        return None;
    }
    let lim = nat_hi / max_abs;
    let mut cs = Vec::new();
    if ty.is_unsigned() {
        let ch = dst.push_node(reg, ty, Op::ConstInt((lim as u64) as i64));
        cs.push(dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ule, rx, ch)));
    } else {
        if dx.lo < -lim {
            let cl = dst.push_node(reg, ty, Op::ConstInt((-lim) as i64));
            cs.push(dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ge, rx, cl)));
        }
        if dx.hi > lim {
            let ch = dst.push_node(reg, ty, Op::ConstInt(lim as i64));
            cs.push(dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Le, rx, ch)));
        }
    }
    let pred = if cs.is_empty() {
        dst.push_node(reg, ElemTy::Bool, Op::ConstInt(1))
    } else {
        and_fold_balanced(dst, reg, &cs)
    };
    Some(pred)
}

fn emit_local_mul_guard(
    dst: &mut Function,
    reg: RegionId,
    (ra, rb): (NodeId, NodeId),
    (da, db): (ValueDomain, ValueDomain),
    ty: ElemTy,
) -> Result<(NodeId, Option<LocalMulSplit>), ()> {
    let nat = ty.natural_domain();
    if let Some(c) = db.is_const() {
        return Ok((emit_local_const_factor_mul_guard(dst, reg, ra, da, c, ty), None));
    }
    if let Some(c) = da.is_const() {
        return Ok((emit_local_const_factor_mul_guard(dst, reg, rb, db, c, ty), None));
    }
    let s = isqrt_u128(nat.hi as u128) as i128;
    let bound = i64::try_from(s).map_err(|_| ())?;
    if let Some(pred) = try_emit_local_bounded_mul_guard(dst, reg, rb, db, da, s, nat.hi, ty) {
        return Ok((pred, None));
    }
    if let Some(pred) = try_emit_local_bounded_mul_guard(dst, reg, ra, da, db, s, nat.hi, ty) {
        return Ok((pred, None));
    }
    let z = dst.push_node(reg, ty, Op::ConstInt(0));
    let a0 = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, ra, z));
    let b0 = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, rb, z));
    let ch = dst.push_node(reg, ty, Op::ConstInt(bound));
    let box_c = if ty.is_unsigned() {
        let al = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ule, ra, ch));
        let bl = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ule, rb, ch));
        dst.push_node(reg, ElemTy::Bool, Op::BitAnd(al, bl))
    } else {
        let cl = dst.push_node(reg, ty, Op::ConstInt(-bound));
        let ag = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ge, ra, cl));
        let al = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Le, ra, ch));
        let bg = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ge, rb, cl));
        let bl = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Le, rb, ch));
        let aa = dst.push_node(reg, ElemTy::Bool, Op::BitAnd(ag, al));
        let bb = dst.push_node(reg, ElemTy::Bool, Op::BitAnd(bg, bl));
        dst.push_node(reg, ElemTy::Bool, Op::BitAnd(aa, bb))
    };
    let zor = dst.push_node(reg, ElemTy::Bool, Op::BitOr(a0, b0));
    let pred = dst.push_node(reg, ElemTy::Bool, Op::BitOr(zor, box_c));
    Ok((
        pred,
        Some(LocalMulSplit {
            a_dst: ra,
            b_dst: rb,
            ty,
            bound,
        }),
    ))
}

struct MulTailCtx<'a> {
    src: &'a Function,
    src_reg: RegionId,
    start_pos: usize,
    ret_tys: &'a [ElemTy],
}

fn emit_mul_tail_split(
    ctx: &MulTailCtx<'_>,
    dst: &mut Function,
    reg: RegionId,
    mem_id: NodeId,
    ok_map: &BTreeMap<NodeId, NodeId>,
    dst_to_ok: &BTreeMap<NodeId, NodeId>,
    ms: LocalMulSplit,
) {
    let inputs: Vec<NodeId> = dst_to_ok.values().copied().collect();
    let z = dst.push_node(reg, ms.ty, Op::ConstInt(0));
    let a0 = dst.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, ms.a_dst, z));
    let (br_f, f_map) = mk_gamma_br(dst, reg, 0, &inputs);
    let (br_t, t_map) = mk_gamma_br(dst, reg, 1, &inputs);
    let t_ok = compose_node_map(ok_map, &t_map);
    clone_region_tail(ctx.src, ctx.src_reg, ctx.start_pos, dst, br_t, &t_ok);

    let f_a = f_map[&ms.a_dst];
    let f_b = f_map[&ms.b_dst];
    let f_mem = f_map[&mem_id];
    let z1 = dst.push_node(br_f, ms.ty, Op::ConstInt(0));
    let b0 = dst.push_node(br_f, ElemTy::Bool, Op::Cmp(CmpKind::Eq, f_b, z1));
    let f_inputs: Vec<NodeId> = f_map.values().copied().collect();
    let (br2_f, f2_map) = mk_gamma_br(dst, br_f, 0, &f_inputs);
    let (br2_t, t2_map) = mk_gamma_br(dst, br_f, 1, &f_inputs);
    let f_ok = compose_node_map(ok_map, &f_map);
    let t2_ok = compose_node_map(&f_ok, &t2_map);
    clone_region_tail(ctx.src, ctx.src_reg, ctx.start_pos, dst, br2_t, &t2_ok);

    let f2_a = f2_map[&f_a];
    let f2_b = f2_map[&f_b];
    let f2_mem = f2_map[&f_mem];
    let f2_inputs: Vec<NodeId> = f2_map.values().copied().collect();
    let ch = dst.push_node(br2_f, ms.ty, Op::ConstInt(ms.bound));
    let cond = if ms.ty.is_unsigned() {
        let al = dst.push_node(br2_f, ElemTy::Bool, Op::Cmp(CmpKind::Ule, f2_a, ch));
        let bl = dst.push_node(br2_f, ElemTy::Bool, Op::Cmp(CmpKind::Ule, f2_b, ch));
        dst.push_node(br2_f, ElemTy::Bool, Op::BitAnd(al, bl))
    } else {
        let cl = dst.push_node(br2_f, ms.ty, Op::ConstInt(-ms.bound));
        let ag = dst.push_node(br2_f, ElemTy::Bool, Op::Cmp(CmpKind::Ge, f2_a, cl));
        let al = dst.push_node(br2_f, ElemTy::Bool, Op::Cmp(CmpKind::Le, f2_a, ch));
        let bg = dst.push_node(br2_f, ElemTy::Bool, Op::Cmp(CmpKind::Ge, f2_b, cl));
        let bl = dst.push_node(br2_f, ElemTy::Bool, Op::Cmp(CmpKind::Le, f2_b, ch));
        let aa = dst.push_node(br2_f, ElemTy::Bool, Op::BitAnd(ag, al));
        let bb = dst.push_node(br2_f, ElemTy::Bool, Op::BitAnd(bg, bl));
        dst.push_node(br2_f, ElemTy::Bool, Op::BitAnd(aa, bb))
    };
    let (br3_f, f3_map) = mk_gamma_br(dst, br2_f, 0, &f2_inputs);
    let (br3_t, t3_map) = mk_gamma_br(dst, br2_f, 1, &f2_inputs);
    push_bailout_body(dst, br3_f, f3_map[&f2_mem], ctx.ret_tys);
    let f2_ok = compose_node_map(&f_ok, &f2_map);
    let t3_ok = compose_node_map(&f2_ok, &t3_map);
    clone_region_tail(ctx.src, ctx.src_reg, ctx.start_pos, dst, br3_t, &t3_ok);
    finish_gamma_region(dst, br2_f, cond, f2_inputs, br3_f, br3_t, ctx.ret_tys);

    finish_gamma_region(dst, br_f, b0, f_inputs, br2_f, br2_t, ctx.ret_tys);
    finish_gamma_region(dst, reg, a0, inputs, br_f, br_t, ctx.ret_tys);
}

fn finish_gamma_region(
    dst: &mut Function,
    parent: RegionId,
    pred: NodeId,
    inputs: Vec<NodeId>,
    br_f: RegionId,
    br_t: RegionId,
    ret_tys: &[ElemTy],
) {
    let gamma = dst.push_node(
        parent,
        ret_tys.first().copied().unwrap_or(ElemTy::I64),
        Op::Gamma {
            pred,
            inputs,
            branches: vec![br_f, br_t],
            output_tys: ret_tys.to_vec(),
        },
    );
    let results = ret_tys
        .iter()
        .enumerate()
        .map(|(index, &ty)| {
            dst.push_node(
                parent,
                ty,
                Op::Project {
                    owner: gamma,
                    index,
                },
            )
        })
        .collect();
    dst.set_results(parent, results);
}
