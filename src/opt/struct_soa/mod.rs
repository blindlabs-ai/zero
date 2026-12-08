//! Titzer RVSDG AoS-to-SoA layout scalarization and unit-stride field splitting.

mod detect;
mod f32_gamma_hoist;
mod f32_gamma_hoist_safety;
mod rewrite;
mod types;

use std::collections::BTreeMap;

use crate::ir::{DangerSignal, Function, NodeId};
use crate::opt::fixpoint::FunctionFixpoint;

pub use detect::detect_strided_aos;
pub(crate) use detect::eval_const_i64;
pub use f32_gamma_hoist::collapse_pure_gammas_and_hoist_bounds;
pub use rewrite::rewrite_aos_to_soa;
pub use types::{
    AffineFieldAccess, AoSBufPlan, SUPPORTED_SOA_STRIDES, SoaBufferSplit, SoaDetectionReport,
    SoaLayoutPlan, SoaRejectReason, SoaRewriteResult, SoaThetaPlan, StructSoaReport,
};

pub(crate) fn apply_pipeline(
    base_func: &Function,
    base_fix: &FunctionFixpoint,
    split_func: &mut Option<Function>,
    split_fix: &mut Option<FunctionFixpoint>,
    split_to_in: &mut Option<BTreeMap<NodeId, NodeId>>,
) -> Result<(), DangerSignal> {
    let wf = split_func.as_ref().unwrap_or(base_func);
    let wfix = split_fix.as_ref().unwrap_or(base_fix);
    if let Some((s_fn, s_fix, s_map)) = rewrite::scalarize_in_place_for_pipeline(wf, wfix)? {
        *split_to_in = Some(compose_out_to_in(split_to_in.as_ref(), &s_map));
        *split_func = Some(s_fn);
        *split_fix = Some(s_fix);
    }
    Ok(())
}

pub(crate) fn compose_out_to_in(
    prev: Option<&BTreeMap<NodeId, NodeId>>,
    next: &BTreeMap<NodeId, NodeId>,
) -> BTreeMap<NodeId, NodeId> {
    match prev {
        None => next.clone(),
        Some(p) => next
            .iter()
            .filter_map(|(&k, &mid)| p.get(&mid).map(|&orig| (k, orig)))
            .collect(),
    }
}
