//! Epilogue constant-bool propagation and fail-use tracking for `monoid_avx2`.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};
use crate::monoid::const_i64;

use super::super::types::ThetaLoc;
use super::expr::{ExprUseTracker, const_bool_val};
use super::guard_epilogue::{EvalEnv, for_each_owner_project, visit_fail_uses};

pub(super) fn build_fail_use_tracker(
    func: &Function,
    loc: &ThetaLoc,
    start_depth: usize,
    initial_owner: NodeId,
    early_reg_id: RegionId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<ExprUseTracker> {
    let mut project_map = BTreeMap::new();
    let mut record = |owner: NodeId, results: &[NodeId]| {
        for_each_owner_project(func, owner, |nid, idx| {
            if let Some(&res_id) = results.get(idx)
                && !func.nodes[res_id].ty.is_mem_token()
            {
                project_map.insert(nid, res_id);
            }
        });
    };
    record(initial_owner, &func.regions[early_reg_id].results);
    for &(gamma_id, cont_br) in loc.outer_gamma_chain[..start_depth].iter().rev() {
        let Op::Gamma { branches, .. } = &func.nodes[gamma_id].op else {
            return None;
        };
        let cont_reg = &func.regions[*branches.get(cont_br)?];
        record(gamma_id, &cont_reg.results);
    }
    let mut uses = BTreeMap::new();
    for &res_id in &func.regions[func.root_region].results {
        if !func.nodes[res_id].ty.is_mem_token() {
            visit_fail_uses(func, res_id, aliases, &project_map, &mut uses);
        }
    }
    Some(ExprUseTracker { project_map, uses })
}

pub(super) fn bind_owner_const_bools(
    func: &Function,
    owner_id: NodeId,
    results: &[NodeId],
    slot_offset: usize,
    ev: &mut EvalEnv<'_>,
) {
    for_each_owner_project(func, owner_id, |nid, index| {
        if let Some(&res_id) = results.get(index + slot_offset)
            && let Some(b) = const_bool_val(func, res_id, &ev.const_bools, &ev.aliases)
        {
            ev.const_bools.insert(nid, b);
        }
    });
}

/// Propagates statically known `Bool` constants across `Cast(Bool -> int)`,
/// integer `Cmp`, `BitAnd`, `BitOr`, and `Select` in `reg_id[start_pos..]`.
pub(super) fn propagate_const_bools_in_region(
    func: &Function,
    reg_id: RegionId,
    start_pos: usize,
    const_bools: &mut BTreeMap<NodeId, bool>,
    aliases: &BTreeMap<NodeId, NodeId>,
) {
    let mut const_vals: BTreeMap<NodeId, i64> = BTreeMap::new();
    let eval_val = |nid: NodeId, cb: &BTreeMap<NodeId, bool>, cv: &BTreeMap<NodeId, i64>| {
        if let Some(b) = const_bool_val(func, nid, cb, aliases) {
            return Some(i64::from(b));
        }
        cv.get(&nid).copied().or_else(|| const_i64(func, nid))
    };
    for &nid in func.regions[reg_id].nodes.get(start_pos..).unwrap_or(&[]) {
        let node = &func.nodes[nid];
        match node.op {
            Op::Cast { val, to, .. }
                if func.nodes[val].ty == ElemTy::Bool && (to.is_int() || to == ElemTy::Bool) =>
            {
                if let Some(b) = const_bool_val(func, val, const_bools, aliases) {
                    let cast_v = to.cast_i64(i64::from(b));
                    if node.ty == ElemTy::Bool {
                        const_bools.insert(nid, cast_v != 0);
                    } else {
                        const_vals.insert(nid, cast_v);
                    }
                }
            }
            Op::Cmp(ck, l, r)
                if node.ty == ElemTy::Bool
                    && (func.nodes[l].ty.is_int() || func.nodes[l].ty == ElemTy::Bool)
                    && (func.nodes[r].ty.is_int() || func.nodes[r].ty == ElemTy::Bool) =>
            {
                if let (Some(vl), Some(vr)) = (
                    eval_val(l, const_bools, &const_vals),
                    eval_val(r, const_bools, &const_vals),
                ) {
                    let b = match ck {
                        CmpKind::Eq => vl == vr,
                        CmpKind::Ne => vl != vr,
                        CmpKind::Lt => vl < vr,
                        CmpKind::Le => vl <= vr,
                        CmpKind::Gt => vl > vr,
                        CmpKind::Ge => vl >= vr,
                        CmpKind::Ult => (vl as u64) < (vr as u64),
                        CmpKind::Ule => (vl as u64) <= (vr as u64),
                        CmpKind::Ugt => (vl as u64) > (vr as u64),
                        CmpKind::Uge => (vl as u64) >= (vr as u64),
                    };
                    const_bools.insert(nid, b);
                }
            }
            Op::BitAnd(a, b) if node.ty == ElemTy::Bool => {
                if let (Some(va), Some(vb)) = (
                    const_bool_val(func, a, const_bools, aliases),
                    const_bool_val(func, b, const_bools, aliases),
                ) {
                    const_bools.insert(nid, va && vb);
                }
            }
            Op::BitOr(a, b) if node.ty == ElemTy::Bool => {
                if let (Some(va), Some(vb)) = (
                    const_bool_val(func, a, const_bools, aliases),
                    const_bool_val(func, b, const_bools, aliases),
                ) {
                    const_bools.insert(nid, va || vb);
                }
            }
            Op::Select { cond, t_val, f_val } if node.ty == ElemTy::Bool => {
                if let Some(c) = const_bool_val(func, cond, const_bools, aliases)
                    && let Some(chosen) =
                        const_bool_val(func, if c { t_val } else { f_val }, const_bools, aliases)
                {
                    const_bools.insert(nid, chosen);
                }
            }
            _ => {}
        }
    }
}
