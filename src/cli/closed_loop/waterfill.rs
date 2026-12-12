//! Shared `arXiv:2609.40127` marginal-utility L1i water-filling driver and
//! IIA candidate selection for both `compile_module_scc_closed_loop` and
//! `--closed-loop-audit`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use crate::asm::isle::select_iia_compiled_path;
use crate::asm::target::TargetCpu;
use crate::ir::{
    CalleeSummary, CompiledPathReceipt, DangerSignal, DeterministicCounterProfile, Function,
    LoopSelectorId, MODULE_MULTI_VERSION_L1I_CAP_BYTES, MarginalUtilityPoint, MarginalUtilityReq,
    Op, RvsdgModule, SccCallContext, allocate_l1i_marginal_utility_budgets,
    extract_module_call_edges, function_structural_hash,
};

use super::budget::{EvalBundle, EvalCand, mal, select_fn_trip_context};

/// Computes deterministic per-function execution-frequency weights (`w_freq >= 1`)
/// from caller loop depth, inner `Op::Theta` presence, call-graph in-degree, and PGO profile.
pub(super) fn compute_fn_mv_weights(
    m: &RvsdgModule,
    depths: &[u8],
    prof: Option<&DeterministicCounterProfile>,
) -> Vec<u32> {
    let n = m.functions.len();
    let mut in_deg = vec![0u32; n];
    for targets in extract_module_call_edges(m) {
        for c in targets {
            in_deg[c] = in_deg[c].saturating_add(1);
        }
    }
    let base_w = prof
        .filter(|p| p.validate().is_ok())
        .map_or(1u32, |p| p.hot_call_weight.max(1));

    m.functions
        .iter()
        .enumerate()
        .map(|(fid, func)| {
            let d = depths[fid];
            let has_th = func
                .nodes
                .iter()
                .any(|nd| matches!(nd.op, Op::Theta { .. }));
            base_w
                .saturating_mul(1 + u32::from(d) * 4 + u32::from(has_th) * 2 + in_deg[fid].min(16))
        })
        .collect()
}

/// Builds a [`MarginalUtilityReq`] over all IIA-compatible candidates in `bundle`.
pub(super) fn build_marginal_utility_req(
    key: usize,
    weight: u32,
    bundle: &EvalBundle,
) -> MarginalUtilityReq {
    let tier0_spills = bundle
        .cands
        .iter()
        .filter(|c| c.mv_delta == 0)
        .map(|c| c.path.rank.spills)
        .min()
        .unwrap_or(usize::MAX);
    let points = bundle
        .cands
        .iter()
        .filter(|c| c.mv_delta == 0 || c.path.rank.spills <= tier0_spills)
        .map(|c| MarginalUtilityPoint {
            mv_delta: c.mv_delta,
            expected_mc: c.path.rank.expected_mc_zipf,
        })
        .collect();
    MarginalUtilityReq {
        key,
        weight,
        points,
    }
}

/// Allocates per-function `.text.hot` L1i multi-versioning grants up to
/// [`MODULE_MULTI_VERSION_L1I_CAP_BYTES`] via global marginal-utility water-filling.
pub(super) fn allocate_module_grants<'a, I>(n_slots: usize, items: I) -> Vec<usize>
where
    I: IntoIterator<Item = (usize, u32, &'a EvalBundle)>,
{
    let frontiers: Vec<MarginalUtilityReq> = items
        .into_iter()
        .map(|(key, weight, bundle)| build_marginal_utility_req(key, weight, bundle))
        .collect();
    let mut grants = vec![0usize; n_slots];
    for (cid, g) in
        allocate_l1i_marginal_utility_budgets(&frontiers, MODULE_MULTI_VERSION_L1I_CAP_BYTES)
    {
        if cid < n_slots {
            grants[cid] = g;
        }
    }
    grants
}

pub(super) fn select_best<'a>(
    b: &'a EvalBundle,
    func: &Function,
    ctx: &SccCallContext,
    cpu: TargetCpu,
    budget: usize,
) -> Result<
    (
        &'a EvalCand,
        CompiledPathReceipt,
        CalleeSummary,
        bool,
        Vec<LoopSelectorId>,
    ),
    DangerSignal,
> {
    let (mut allowed, mut idxs) = (Vec::new(), Vec::new());
    for (i, it) in b.cands.iter().enumerate() {
        if it.mv_delta <= budget {
            allowed.push(it.path.clone());
            idxs.push(i);
        }
    }
    if allowed.is_empty() {
        return Err(mal(format!(
            "budget {budget} B too small for '{}'",
            func.name
        )));
    }
    // Candidates already passed per-variant CT check (incl. BatchLifted mask remap);
    // preserve CT-locked `trip_dist` if caller had CT or AutoAuditCrypto active.
    let (locked_ctx, _) = select_fn_trip_context(func, ctx, None);
    let sctx = SccCallContext {
        secret_param_mask: 0,
        remaining_l1i_mv_bytes: budget,
        ..locked_ctx
    };
    let win = select_iia_compiled_path(&allowed, &sctx, cpu)
        .ok_or_else(|| mal(format!("IIA returned None for '{}'", func.name)))?;
    let pos = allowed
        .iter()
        .position(|p| {
            p.ir_variant == win.ir_variant
                && p.selector == win.selector
                && p.code_bytes == win.code_bytes
        })
        .ok_or_else(|| mal("IIA winner missing".to_owned()))?;
    let item = &b.cands[idxs[pos]];
    let distinct: BTreeSet<LoopSelectorId> = allowed.iter().filter_map(|p| p.selector).collect();
    let ov = if distinct.len() >= 2 {
        distinct.into_iter().collect()
    } else {
        Vec::new()
    };
    let uniq = win.selector.is_some_and(|ws| {
        !allowed
            .iter()
            .any(|p| p.selector.is_some_and(|o| o != ws) && p.rank <= win.rank)
    });
    let rec = CompiledPathReceipt {
        func_hash: function_structural_hash(func),
        ctx_hash: ctx.deterministic_hash(),
        winning_ir_variant: win.ir_variant,
        winning_selector: win.selector,
        candidates_evaluated: u8::try_from(allowed.len()).unwrap_or(u8::MAX),
        tcb_ok: win.tcb_ok,
        hot_spills: win.lowered.reg_map.hot_spills,
        b_inner: win.b_inner,
        encoded_bytes: win.encoded_bytes,
        est_mc: win.rank.expected_mc_zipf,
    };
    let rm = &item.path.lowered.reg_map;
    let sum = CalleeSummary {
        clobbered_gprs: rm.peak_gprs.min(usize::from(u16::MAX)) as u16,
        clobbered_vecs: rm.peak_vecs.min(usize::from(u16::MAX)) as u16,
        encoded_bytes: win.encoded_bytes,
        leaf_pure: !func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        verified_preconds: ctx.verified_arg_domains.clone(),
    };
    Ok((item, rec, sum, uniq, ov))
}
