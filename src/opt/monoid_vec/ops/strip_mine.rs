//! `PackedDbm` bounds-safety certification and strip-mining bridge for
//! certified `MonoidLoopPlan` loops.

use crate::ir::{DangerSignal, Function, NodeId, ValueDomain};
use crate::monoid::{BoundsOracle, certify_bounds_with_dbm};
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::monoid_vec::types::{MonoidLoopPlan, MonoidVecKind, StripMineMonoidResult};
use crate::opt::unroll::strip_mine::strip_mine_function_with_map;

use super::classify::classify_monoid_theta_with_fixpoint;

impl BoundsOracle for FunctionFixpoint {
    fn node_domain(&self, nid: NodeId) -> Option<&ValueDomain> {
        self.node_domains.get(&nid)
    }

    fn any_entry_dbm_le(&self, a: NodeId, b: NodeId) -> bool {
        self.witness.regions.values().any(|reg_inv| {
            reg_inv
                .entry_state
                .dbm
                .diff_bound(a, b)
                .is_some_and(|d| d <= 0)
        })
    }
}

/// Verifies `PackedDbm` strip-mine safety (`i + vec_lanes <= min_bound <= slice.len()`)
/// for an already-classified `MonoidLoopPlan`.
#[must_use]
pub fn verify_strip_mine_safety_dbm(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    plan: &MonoidLoopPlan,
) -> bool {
    if !plan.dbm_bound_certified || !plan.iv_init_zero || plan.bound_nodes.is_empty() {
        return false;
    }
    let Some(breg) = func.regions.get(plan.theta_body) else {
        return false;
    };
    let Some(&tb_i) = breg.arguments.get(plan.iv_slot) else {
        return false;
    };
    let linear_bufs: Vec<u8> = match plan.kind {
        MonoidVecKind::MaskedRingStride { .. } => return true,
        _ => plan.slice_args.iter().map(|s| s.buf).collect(),
    };
    let oracle: Option<&dyn BoundsOracle> = fix.map(|f| f as &dyn BoundsOracle);
    certify_bounds_with_dbm(
        func,
        oracle,
        tb_i,
        &plan.bound_nodes,
        &linear_bufs,
        plan.iv_stride,
    )
}

/// Applies certified RVSDG strip-mining for a `MonoidLoopPlan` when `func` has a
/// single-`Cmp` loop bound eligible for `AxiomId::StripMineLoop`.
pub fn strip_mine_monoid_theta(
    func: &Function,
    fix: &FunctionFixpoint,
    plan: &MonoidLoopPlan,
) -> Result<StripMineMonoidResult, DangerSignal> {
    if !verify_strip_mine_safety_dbm(func, Some(fix), plan) {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("monoid plan bounds not DBM-certified for '{}'", func.name),
        });
    }
    let elem_bytes = match plan.kind {
        MonoidVecKind::AssocFold { elem_bits, .. }
        | MonoidVecKind::MaskedRingStride { elem_bits, .. } => (elem_bits / 8).max(1) as usize,
        MonoidVecKind::BytePredScan { elem_bits } => (elem_bits / 8).max(1) as usize,
        MonoidVecKind::Lut16Map { in_elem_bits, .. } => (in_elem_bits / 8).max(1) as usize,
    };
    let raw_lanes = usize::from(plan.vec_width_bytes) / elem_bytes;
    let vec_lanes = if raw_lanes < 2 {
        2
    } else if raw_lanes > 32 {
        32
    } else {
        raw_lanes
    };
    let mapped = strip_mine_function_with_map(func, fix, vec_lanes)?;
    Ok(StripMineMonoidResult {
        func: mapped.func,
        trace: mapped.trace,
        plan: plan.clone(),
        changed: mapped.changed,
    })
}

/// Classifies `func` in `O(V)` and, if eligible, verifies `PackedDbm` bounds and
/// strip-mines when single-`Cmp` eligible.
pub fn strip_mine_monoid_function(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<Option<StripMineMonoidResult>, DangerSignal> {
    let Some(plan) = classify_monoid_theta_with_fixpoint(func, fix) else {
        return Ok(None);
    };
    strip_mine_monoid_theta(func, fix, &plan).map(Some)
}

#[cfg(test)]
mod tests {
    use crate::ir::{BufAccess, BufDecl, CmpKind, ElemTy, Op, RegionKind, ValueDomain};
    use crate::monoid::collect_min_bound_leaves;

    use super::*;

    #[test]
    fn collect_min_bound_leaves_unwraps_u64_to_i64_cast() {
        let mut f = Function::new("u64_to_i64_bound");
        f.add_buf(BufDecl {
            id: 0,
            name: "xs".to_owned(),
            access: BufAccess::ReadOnly,
            elem_ty: ElemTy::U16,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: 0,
        });
        let _ = f.add_param("xs", ElemTy::Ptr, ValueDomain::top());
        f.params[0].buf = Some(0);
        let n = f.add_param("n", ElemTy::I64, ValueDomain::range(1, 4096));
        let r = f.root_region;
        let len_u = f.push_node(r, ElemTy::U64, Op::SliceLen(0));
        let len_i = f.push_node(
            r,
            ElemTy::I64,
            Op::Cast {
                val: len_u,
                to: ElemTy::I64,
                signed: true,
            },
        );
        let min_b = f.push_node(r, ElemTy::I64, Op::Min(n, len_i));
        let mut leaves = Vec::new();
        collect_min_bound_leaves(&f, min_b, &mut leaves);
        assert_eq!(leaves, vec![n, len_u]);

        let tb = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
        let tb_i = f.add_region_arg(tb, ElemTy::I64, None);
        let c1 = f.push_node(tb, ElemTy::I64, Op::ConstInt(1));
        let next_i = f.push_node(tb, ElemTy::I64, Op::Add(tb_i, c1));
        let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, min_b));
        f.set_results(tb, vec![cond, next_i]);
        assert!(certify_bounds_with_dbm(&f, None, tb_i, &[min_b], &[0], 1));
    }
}
