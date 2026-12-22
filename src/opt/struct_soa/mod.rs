//! Titzer RVSDG AoS-to-SoA layout scalarization and unit-stride field splitting.

mod byte_scan_norm;
mod detect;
mod f32_gamma_hoist;
mod f32_gamma_hoist_safety;
mod len_guard_flatten;
mod rewrite;
mod types;

use std::collections::BTreeMap;

use crate::ir::{DangerSignal, Function, NodeId, RewriteTrace};
use crate::opt::aegraph::dce_compact;
use crate::opt::fixpoint::{self, FunctionFixpoint};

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
    if let Some((f_fn, f_fix, f_map)) = len_guard_flatten::flatten_in_place_for_pipeline(wf, wfix)?
    {
        *split_to_in = Some(compose_out_to_in(split_to_in.as_ref(), &f_map));
        *split_func = Some(f_fn);
        *split_fix = Some(f_fix);
    }
    let wf = split_func.as_ref().unwrap_or(base_func);
    let wfix = split_fix.as_ref().unwrap_or(base_fix);
    if let Some((b_fn, b_fix, b_map)) = byte_scan_norm::normalize_byte_scans_for_pipeline(wf, wfix)?
    {
        *split_to_in = Some(compose_out_to_in(split_to_in.as_ref(), &b_map));
        *split_func = Some(b_fn);
        *split_fix = Some(b_fix);
    }
    let wf = split_func.as_ref().unwrap_or(base_func);
    let wfix = split_fix.as_ref().unwrap_or(base_fix);
    if let Some((s_fn, s_fix, s_map)) = rewrite::scalarize_in_place_for_pipeline(wf, wfix)? {
        *split_to_in = Some(compose_out_to_in(split_to_in.as_ref(), &s_map));
        *split_func = Some(s_fn);
        *split_fix = Some(s_fix);
    }
    Ok(())
}

pub(crate) fn run_pipeline_transform<F>(
    func: &Function,
    transform: F,
) -> Result<Option<(Function, FunctionFixpoint, BTreeMap<NodeId, NodeId>)>, DangerSignal>
where
    F: FnOnce(&mut Function, &mut Vec<bool>) -> bool,
{
    let orig_len = func.nodes.len();
    let mut out = func.clone();
    let mut dirty = vec![false; orig_len];
    if !transform(&mut out, &mut dirty) {
        return Ok(None);
    }
    let mut dummy_trace = RewriteTrace::default();
    let remap = dce_compact(&mut out, &mut dummy_trace);
    if out == *func {
        return Ok(None);
    }
    out.validate()?;
    let Ok(out_fix) = fixpoint::analyze_function_prevalidated(&out) else {
        return Ok(None);
    };
    let mut out_to_in = BTreeMap::new();
    for (orig_id, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty
            && let Some(new_id) = remap.get(orig_id).and_then(|x| *x)
            && out.nodes.get(new_id).map(|n| n.region) == func.nodes.get(orig_id).map(|n| n.region)
        {
            out_to_in.insert(new_id, orig_id);
        }
    }
    Ok(Some((out, out_fix, out_to_in)))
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
