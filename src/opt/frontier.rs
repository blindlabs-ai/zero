//! Danger-gated bounded IR frontier generation and static danger classification.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use crate::ir::{
    ArchProfile, AxiomId, DANGER_CALLER_LOOP, DANGER_OVERLAP, DANGER_REGIME1_FAIL, DANGER_SPILL,
    DangerSignal, Function, IrVariantId, NodeId, Op, RegClass, RegionId, RvsdgModule,
    SccCallContext, ValueDomain, function_structural_hash,
};

use super::batch_lift::batch_lift_0d_to_1d;
use super::chordal_ra::node_reg_class;
use super::fixpoint::{self, FunctionFixpoint};
use super::guarded_bailout::{VerificationRegime, synthesize_guarded_bailout_after_fail};
use super::hot_path_split::{ThetaHotPathClass, classify_theta_hot_path};
use super::ir_util::collect_region_outer_used;
use super::{
    VerifiedOptResult, optimize_large_direct_with_pre, optimize_verified_pipeline_with_pre,
    prove_and_optimize_strip_mined_with_pre,
};

const MAX_FRONTIER_CANDIDATES: usize = 4;
const STRIP_MINE_MIN_LARGE_MASS_PERMILLE: u32 = 100;
const STRIP_MINE_TRIP_THRESHOLD: u32 = 64;
const SPILL_HEADROOM_REGS: usize = 2;
const COMPACT_SPECULATIVE_MAX_NODES: usize = 512;
const COMPACT_SPECULATIVE_MAX_REGIONS: usize = 32;

#[inline]
fn is_large_non_compact(func: &Function) -> bool {
    func.nodes.len() > COMPACT_SPECULATIVE_MAX_NODES
        || func.regions.len() > COMPACT_SPECULATIVE_MAX_REGIONS
}

fn optimize_direct_with_pre(
    contracted: &Function,
    profile: ArchProfile,
    is_compact: bool,
    pf: Option<FunctionFixpoint>,
) -> Result<VerifiedOptResult, DangerSignal> {
    if is_compact {
        return optimize_verified_pipeline_with_pre(contracted, profile, false, pf);
    }
    if contracted.regions.len() > COMPACT_SPECULATIVE_MAX_REGIONS {
        return optimize_large_direct_with_pre(contracted, profile, pf);
    }
    let pf_retry = pf.clone();
    match optimize_large_direct_with_pre(contracted, profile, pf) {
        Ok(res) => Ok(res),
        Err(DangerSignal::RegisterSpill { .. }) => {
            optimize_verified_pipeline_with_pre(contracted, profile, false, pf_retry)
        }
        Err(err) => Err(err),
    }
}

/// One TCB-verified RVSDG optimization candidate inside a bounded frontier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrCandidate {
    pub variant: IrVariantId,
    pub result: VerifiedOptResult,
    pub structural_hash: u64,
    pub multi_version_delta_bytes_est: usize,
    pub danger_flags: u8,
    pub base_fn: Option<Function>,
}

/// Computes static danger bitflags (`DANGER_*`) for `func` under `ctx` without panicking.
#[must_use]
pub fn compute_static_danger_flags(func: &Function, ctx: &SccCallContext) -> u8 {
    compute_static_danger_flags_core(func, ctx, None)
}

fn has_estimated_spill(func: &Function) -> bool {
    let (peak_gprs, peak_vecs) = estimate_peak_live_regs(func);
    let budget = ArchProfile::X86_64Avx2.budget();
    let max_gpr_budget = budget.max_gprs.saturating_sub(SPILL_HEADROOM_REGS);
    let max_vec_budget = budget.max_vecs.saturating_sub(SPILL_HEADROOM_REGS);
    peak_gprs.saturating_add(func.bufs.len()) > max_gpr_budget || peak_vecs > max_vec_budget
}

fn compute_static_danger_flags_core(
    func: &Function,
    ctx: &SccCallContext,
    pre_fix: Option<&Result<FunctionFixpoint, DangerSignal>>,
) -> u8 {
    if func.validate().is_err() {
        return DANGER_REGIME1_FAIL;
    }

    let mut flags = 0u8;
    let has_theta = has_theta_op(func);
    if ctx.caller_loop_depth > 0 {
        flags |= DANGER_CALLER_LOOP;
    }
    if has_theta || (ctx.caller_loop_depth > 0 && is_0d_batch_eligible(func)) {
        flags |= DANGER_OVERLAP;
    }

    if has_estimated_spill(func) {
        flags |= DANGER_SPILL;
    }

    if has_obligation_site(func) {
        let regime1_failed = if let Some(res) = pre_fix {
            res.is_err()
        } else if ctx.verified_arg_domains.is_empty() {
            fixpoint::analyze_function(func).is_err()
        } else {
            apply_call_context(func, ctx)
                .and_then(|contracted| fixpoint::analyze_function(&contracted))
                .is_err()
        };
        if regime1_failed {
            flags |= DANGER_REGIME1_FAIL;
        }
    }

    flags
}

/// Generates a bounded (`<= 4`), deduplicated, TCB-verified RVSDG candidate frontier
/// for `func` under `ctx` and `profile`.
pub fn generate_ir_frontier(
    func: &Function,
    ctx: &SccCallContext,
    profile: ArchProfile,
) -> Result<Vec<IrCandidate>, DangerSignal> {
    func.validate()?;
    ctx.validate()?;
    let contracted = if ctx.verified_arg_domains.is_empty() {
        std::borrow::Cow::Borrowed(func)
    } else {
        std::borrow::Cow::Owned(apply_call_context(func, ctx)?)
    };

    let has_theta = has_theta_op(&contracted);
    let is_compact = !is_large_non_compact(&contracted);

    // For large multi-region (>32) functions above MAX_POST_SPLIT_NODES (4096),
    // GuardedBailout is unreachable and only the trimmed direct path can succeed;
    // check trim + chordal_ra before running full fixpoint so RegisterSpill fails fast.
    if !is_compact
        && contracted.nodes.len() > super::guarded_bailout::MAX_POST_SPLIT_NODES
        && contracted.regions.len() > COMPACT_SPECULATIVE_MAX_REGIONS
        && has_estimated_spill(&contracted)
    {
        let mut opt_func = contracted.as_ref().clone();
        let mut trace = crate::ir::RewriteTrace::default();
        let (_, changed) = super::aegraph::trim_and_compact_status(&mut opt_func, &mut trace);
        let reg_map = super::chordal_ra::allocate_registers_prevalidated(&opt_func, profile)?;
        let mut pre_fixpoint = if ctx.verified_arg_domains.is_empty() {
            fixpoint::analyze_function_prevalidated(&contracted)?
        } else {
            fixpoint::analyze_function(&contracted)?
        };
        let pre_res = Ok(pre_fixpoint.clone());
        let static_flags = compute_static_danger_flags_core(&contracted, ctx, Some(&pre_res));
        let all_danger = ctx.danger_flags | static_flags;
        super::rebase_local_dbm_hints(&contracted, &mut pre_fixpoint.witness);
        let post_fixpoint = if changed {
            fixpoint::analyze_function_prevalidated(&opt_func)?
        } else {
            pre_fixpoint.clone()
        };
        let witness = post_fixpoint.witness.clone();
        let res = VerifiedOptResult {
            pre_fixpoint,
            optimized: super::OptimizedFunction {
                func: opt_func,
                trace: trace.clone(),
            },
            post_fixpoint,
            reg_map,
            witness,
            trace,
        };
        return Ok(vec![verify_and_wrap_candidate(
            IrVariantId::Direct,
            res,
            None,
            all_danger,
            None,
        )?]);
    }

    let pre_fix_res = if ctx.verified_arg_domains.is_empty() {
        fixpoint::analyze_function_prevalidated(&contracted)
    } else {
        fixpoint::analyze_function(&contracted)
    };
    let static_flags = compute_static_danger_flags_core(&contracted, ctx, Some(&pre_fix_res));
    let all_danger = ctx.danger_flags | static_flags;

    // Landauer cold gate: straight-line cold functions emit only Direct.
    if !has_theta && ctx.caller_loop_depth == 0 && all_danger == 0 {
        return match pre_fix_res {
            Ok(pf) => optimize_direct_with_pre(&contracted, profile, is_compact, Some(pf))
                .and_then(|res| {
                    Ok(vec![verify_and_wrap_candidate(
                        IrVariantId::Direct,
                        res,
                        None,
                        all_danger,
                        None,
                    )?])
                }),
            Err(sig) => {
                try_guarded_fallback(&contracted, profile, all_danger, sig).map(|cand| vec![cand])
            }
        };
    }

    let mut candidates: Vec<IrCandidate> = Vec::with_capacity(MAX_FRONTIER_CANDIDATES);
    let mut seen_hashes: BTreeSet<u64> = BTreeSet::new();
    let mut direct_nodes: Option<usize> = None;
    let mut direct_err: Option<DangerSignal> = None;
    let needs_hot = is_compact && has_theta && has_pure_hot_cold_theta(&contracted);
    let may_strip = is_compact && has_theta && has_large_trip_mass(&ctx.trip_dist);
    let mut pre_fix_val: Option<FunctionFixpoint> = None;
    let pre_fix_err: Option<DangerSignal> = match pre_fix_res {
        Ok(pf) => {
            pre_fix_val = Some(pf);
            None
        }
        Err(sig) => Some(sig),
    };

    match pre_fix_val
        .as_ref()
        .map_or_else(
            || Err(pre_fix_err.clone().unwrap()),
            |pf| {
                let arg = if !needs_hot && !may_strip {
                    None
                } else {
                    Some(pf.clone())
                };
                Ok(arg)
            },
        )
        .and_then(|arg| {
            let pf = arg.or_else(|| pre_fix_val.take());
            optimize_direct_with_pre(&contracted, profile, is_compact, pf)
        })
        .and_then(|res| verify_and_wrap_candidate(IrVariantId::Direct, res, None, all_danger, None))
    {
        Ok(cand) => {
            direct_nodes = Some(cand.result.optimized.func.nodes.len());
            push_unique_candidate(&mut candidates, &mut seen_hashes, cand);
        }
        Err(sig) => {
            direct_err = Some(sig);
        }
    }

    let can_try_speculative = is_compact && direct_err.is_none();
    if needs_hot
        && let Some(pf) = if can_try_speculative && may_strip {
            pre_fix_val.clone()
        } else {
            pre_fix_val.take()
        }
        .map(Some)
        && let Ok(res) = optimize_verified_pipeline_with_pre(&contracted, profile, true, pf)
        && let Ok(cand) = verify_and_wrap_candidate(
            IrVariantId::HotPathSplit,
            res,
            direct_nodes,
            all_danger,
            None,
        )
    {
        push_unique_candidate(&mut candidates, &mut seen_hashes, cand);
    }

    if can_try_speculative && may_strip {
        let vec_lanes = (profile.budget().lanes_i64 * 2).min(32).max(2);
        if let Ok(res) = prove_and_optimize_strip_mined_with_pre(
            &contracted,
            profile,
            vec_lanes,
            pre_fix_val.take(),
            true,
        ) && res
            .trace
            .steps
            .iter()
            .any(|step| step.axiom == AxiomId::StripMineLoop)
            && let Ok(cand) = verify_and_wrap_candidate(
                IrVariantId::StripMined,
                res,
                direct_nodes,
                all_danger,
                None,
            )
        {
            push_unique_candidate(&mut candidates, &mut seen_hashes, cand);
        }
    }

    if can_try_speculative
        && ctx.caller_loop_depth > 0
        && is_0d_batch_eligible(&contracted)
        && let Ok(lifted) = batch_lift_0d_to_1d(&contracted)
        && let Ok(res) = optimize_verified_pipeline_with_pre(&lifted, profile, false, None)
        && let Ok(cand) = verify_and_wrap_candidate(
            IrVariantId::BatchLifted,
            res,
            direct_nodes,
            all_danger,
            Some(lifted),
        )
    {
        push_unique_candidate(&mut candidates, &mut seen_hashes, cand);
    }

    if candidates.is_empty() {
        let primary_err = direct_err.unwrap_or_else(|| DangerSignal::MalformedBinary {
            detail: "no IR candidate verified".to_owned(),
        });
        let cand = try_guarded_fallback(&contracted, profile, all_danger, primary_err)?;
        push_unique_candidate(&mut candidates, &mut seen_hashes, cand);
    }

    candidates.sort_by_key(|cand| cand.variant);
    candidates.truncate(MAX_FRONTIER_CANDIDATES);
    Ok(candidates)
}

fn try_guarded_fallback(
    contracted: &Function,
    profile: ArchProfile,
    all_danger: u8,
    primary_err: DangerSignal,
) -> Result<IrCandidate, DangerSignal> {
    if matches!(
        primary_err,
        DangerSignal::RegisterSpill { .. }
            | DangerSignal::MalformedBinary { .. }
            | DangerSignal::FaultUaf { .. }
            | DangerSignal::FaultDoubleFree { .. }
            | DangerSignal::FaultAlias { .. }
            | DangerSignal::FaultUninit { .. }
            | DangerSignal::HoistedPastGuard { .. }
    ) {
        return Err(primary_err);
    }
    let (report, guarded_fix) = synthesize_guarded_bailout_after_fail(contracted);
    if report.regime == VerificationRegime::GuardedSafeBailout
        && let Some(guarded_fn) = report.guarded_fn
    {
        let res = optimize_verified_pipeline_with_pre(&guarded_fn, profile, false, guarded_fix)?;
        return verify_and_wrap_candidate(
            IrVariantId::GuardedBailout,
            res,
            None,
            all_danger | DANGER_REGIME1_FAIL,
            Some(guarded_fn),
        );
    }
    Err(primary_err)
}

fn verify_and_wrap_candidate(
    variant: IrVariantId,
    result: VerifiedOptResult,
    direct_nodes: Option<usize>,
    danger_flags: u8,
    base_fn: Option<Function>,
) -> Result<IrCandidate, DangerSignal> {
    result.optimized.func.validate()?;
    let module = RvsdgModule::single(result.optimized.func.clone());
    let _ = crate::tcb::check_safety(&module, &result.witness)?;
    let structural_hash = function_structural_hash(&result.optimized.func);
    let opt_nodes = result.optimized.func.nodes.len();
    let multi_version_delta_bytes_est = match variant {
        IrVariantId::Direct => 0,
        IrVariantId::HotPathSplit
        | IrVariantId::StripMined
        | IrVariantId::BatchLifted
        | IrVariantId::GuardedBailout => {
            let base = direct_nodes.unwrap_or(opt_nodes);
            opt_nodes.saturating_sub(base).max(8) * 8
        }
    };
    Ok(IrCandidate {
        variant,
        result,
        structural_hash,
        multi_version_delta_bytes_est,
        danger_flags,
        base_fn,
    })
}

fn push_unique_candidate(
    out: &mut Vec<IrCandidate>,
    seen_hashes: &mut BTreeSet<u64>,
    cand: IrCandidate,
) {
    if seen_hashes.insert(cand.structural_hash) {
        out.push(cand);
    }
}

fn apply_call_context(func: &Function, ctx: &SccCallContext) -> Result<Function, DangerSignal> {
    let mut work = func.clone();
    let root_args = work
        .regions
        .get(work.root_region)
        .map(|r| r.arguments.clone())
        .unwrap_or_default();
    for (idx, &ctx_dom) in ctx.verified_arg_domains.iter().enumerate() {
        let Some(param) = work.params.get_mut(idx) else {
            break;
        };
        let Some(&arg_id) = root_args.get(idx) else {
            return Err(DangerSignal::TcbRefinementFailure {
                node: idx,
                detail: format!("missing root argument for parameter index {idx}"),
            });
        };
        let narrowed = param.domain.meet(ctx_dom);
        let nat = param.ty.natural_domain();
        if narrowed.is_empty() || narrowed.meet(nat).is_empty() {
            return Err(DangerSignal::TcbRefinementFailure {
                node: arg_id,
                detail: format!(
                    "empty domain after caller refinement on param '{}' (idx {idx})",
                    param.name
                ),
            });
        }
        param.domain = narrowed;
        if let Some(node) = work.nodes.get_mut(arg_id)
            && (ctx_dom != ValueDomain::top() || node.domain_hint.is_some())
        {
            let hint = node
                .domain_hint
                .map_or(narrowed, |existing| existing.meet(narrowed));
            if hint.is_empty() || hint.meet(nat).is_empty() {
                return Err(DangerSignal::TcbRefinementFailure {
                    node: arg_id,
                    detail: format!(
                        "empty region arg domain_hint after refinement on param '{}' (idx {idx})",
                        param.name
                    ),
                });
            }
            node.domain_hint = Some(hint);
        }
    }
    Ok(work)
}

fn has_theta_op(func: &Function) -> bool {
    func.nodes
        .iter()
        .any(|node| matches!(node.op, Op::Theta { .. }))
}

fn has_pure_hot_cold_theta(func: &Function) -> bool {
    func.nodes.iter().any(|node| {
        matches!(node.op, Op::Theta { .. })
            && matches!(
                classify_theta_hot_path(func, node.id),
                ThetaHotPathClass::PureHotPathColdExit { .. }
            )
    })
}

fn has_large_trip_mass(trip_dist: &[(u32, u16); 5]) -> bool {
    let large_weight: u32 = trip_dist
        .iter()
        .filter(|&&(trip, weight)| weight > 0 && trip >= STRIP_MINE_TRIP_THRESHOLD)
        .map(|&(_, weight)| u32::from(weight))
        .sum();
    large_weight >= STRIP_MINE_MIN_LARGE_MASS_PERMILLE
}

fn is_0d_batch_eligible(func: &Function) -> bool {
    if has_theta_op(func) || func.bufs.len().saturating_add(func.return_tys.len()) >= 255 {
        return false;
    }
    let has_forbidden = func.nodes.iter().any(|node| {
        matches!(
            node.op,
            Op::Alloc { .. } | Op::Free { .. } | Op::HostEffect { .. } | Op::CheckGen { .. }
        )
    });
    if has_forbidden {
        return false;
    }
    if func.bufs.is_empty() {
        !func.return_tys.is_empty()
    } else {
        func.bufs.iter().all(|buf| {
            buf.known_len()
                .or_else(|| (buf.lanes > 0).then_some(usize::from(buf.lanes)))
                .is_some_and(|stride| stride >= 1)
        })
    }
}

fn has_obligation_site(func: &Function) -> bool {
    if func.bufs.len() > 1
        || func
            .regions
            .iter()
            .any(|region| !region.proof_guards.is_empty())
    {
        return true;
    }
    func.nodes.iter().any(|node| {
        node.checked_overflow
            || matches!(
                node.op,
                Op::Load { .. }
                    | Op::Store { .. }
                    | Op::BoundsCheck { .. }
                    | Op::SafetyAssert { .. }
                    | Op::Div(..)
                    | Op::Rem(..)
                    | Op::Shl(..)
                    | Op::Shr(..)
                    | Op::Ushr(..)
                    | Op::Alloc { .. }
                    | Op::Free { .. }
                    | Op::Init { .. }
                    | Op::CheckGen { .. }
                    | Op::HostEffect { .. }
            )
    })
}

fn node_pressure_class(func: &Function, nid: NodeId, has_use: &[bool]) -> Option<RegClass> {
    let node = &func.nodes[nid];
    match &node.op {
        Op::RegionArg { index, .. }
            if node.region == func.root_region
                && func.params.get(*index).and_then(|p| p.buf).is_some() =>
        {
            None
        }
        Op::Project { .. } if !has_use[nid] => None,
        Op::ConstInt(_)
        | Op::ConstF32(_)
        | Op::MemInit
        | Op::BufPtr(_)
        | Op::Alloc { .. }
        | Op::Free { .. }
        | Op::Init { .. }
        | Op::Store { .. }
        | Op::SafetyAssert { .. }
        | Op::CheckGen { .. }
        | Op::Gamma { .. }
        | Op::Theta { .. } => None,
        _ => node_reg_class(func, nid),
    }
}

struct PressureTracker<'a> {
    func: &'a Function,
    classes: Vec<Option<RegClass>>,
    outer_used: Vec<Vec<NodeId>>,
    visited: Vec<bool>,
    live_pos: Vec<usize>,
    enclosing_mask: Vec<bool>,
    stamp_arr: Vec<u32>,
    stamp: u32,
    peak_gprs: usize,
    peak_vecs: usize,
}

impl<'a> PressureTracker<'a> {
    fn new(func: &'a Function) -> Self {
        let n = func.nodes.len();
        let mut has_use = vec![false; n];
        let mut ops = Vec::new();
        for node in &func.nodes {
            ops.clear();
            node.op.operands(&mut ops);
            for &op_id in &ops {
                if let Some(slot) = has_use.get_mut(op_id) {
                    *slot = true;
                }
            }
        }
        for reg in &func.regions {
            for &res_id in &reg.results {
                if let Some(slot) = has_use.get_mut(res_id) {
                    *slot = true;
                }
            }
        }
        let classes: Vec<Option<RegClass>> = (0..n)
            .map(|id| node_pressure_class(func, id, &has_use))
            .collect();
        let outer_used = if func.regions.len() > 1 {
            collect_region_outer_used(func, false)
                .into_iter()
                .map(|bits| bits.to_vec())
                .collect()
        } else {
            vec![Vec::new(); func.regions.len()]
        };
        Self {
            func,
            classes,
            outer_used,
            visited: vec![false; func.regions.len()],
            live_pos: vec![usize::MAX; n],
            enclosing_mask: vec![false; n],
            stamp_arr: vec![0; n],
            stamp: 0,
            peak_gprs: 0,
            peak_vecs: 0,
        }
    }

    fn set_live(
        &mut self,
        id: NodeId,
        add: bool,
        live_list: &mut Vec<NodeId>,
        live_gprs: &mut usize,
        live_vecs: &mut usize,
    ) {
        if id >= self.classes.len() {
            return;
        }
        let Some(cls) = self.classes[id] else {
            return;
        };
        if add {
            if self.live_pos[id] != usize::MAX {
                return;
            }
            self.live_pos[id] = live_list.len();
            live_list.push(id);
            if !self.enclosing_mask[id] {
                match cls {
                    RegClass::Gpr => *live_gprs += 1,
                    RegClass::Vec => *live_vecs += 1,
                }
            }
        } else {
            let pos = self.live_pos[id];
            if pos != usize::MAX {
                self.live_pos[id] = usize::MAX;
                live_list.swap_remove(pos);
                if pos < live_list.len() {
                    let moved = live_list[pos];
                    self.live_pos[moved] = pos;
                }
                if !self.enclosing_mask[id] {
                    match cls {
                        RegClass::Gpr => *live_gprs -= 1,
                        RegClass::Vec => *live_vecs -= 1,
                    }
                }
            }
        }
    }

    fn build_across(
        &mut self,
        nid: NodeId,
        live_list: &[NodeId],
        enclosing: &[NodeId],
    ) -> (Vec<NodeId>, usize, usize) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamp_arr.fill(0);
            self.stamp = 1;
        }
        let s = self.stamp;
        let mut across = Vec::with_capacity(live_list.len() + enclosing.len());
        let (mut cg, mut cv) = (0usize, 0usize);
        for &id in live_list {
            let is_own_proj = matches!(
                self.func.nodes[id].op,
                Op::Project { owner, .. } if owner == nid
            );
            if id != nid && !is_own_proj && self.stamp_arr[id] != s {
                self.stamp_arr[id] = s;
                across.push(id);
                match self.classes[id] {
                    Some(RegClass::Gpr) => cg += 1,
                    Some(RegClass::Vec) => cv += 1,
                    None => {}
                }
            }
        }
        for &id in enclosing {
            if self.stamp_arr[id] != s {
                self.stamp_arr[id] = s;
                across.push(id);
                match self.classes[id] {
                    Some(RegClass::Gpr) => cg += 1,
                    Some(RegClass::Vec) => cv += 1,
                    None => {}
                }
            }
        }
        (across, cg, cv)
    }

    fn sweep(&mut self, rid: RegionId, enclosing: &[NodeId], eg: usize, ev: usize) {
        if rid >= self.visited.len() || self.visited[rid] {
            return;
        }
        self.visited[rid] = true;
        for &id in enclosing {
            if id < self.enclosing_mask.len() {
                self.enclosing_mask[id] = true;
            }
        }

        let reg = &self.func.regions[rid];
        let mut live_list = Vec::new();
        let (mut live_gprs, mut live_vecs) = (0usize, 0usize);

        for &res in &reg.results {
            self.set_live(res, true, &mut live_list, &mut live_gprs, &mut live_vecs);
        }
        if matches!(reg.kind, crate::ir::RegionKind::ThetaBody { .. }) {
            let used_outer = std::mem::take(&mut self.outer_used[rid]);
            for &u in &used_outer {
                self.set_live(u, true, &mut live_list, &mut live_gprs, &mut live_vecs);
            }
            self.outer_used[rid] = used_outer;
        }
        self.peak_gprs = self.peak_gprs.max(eg + live_gprs);
        self.peak_vecs = self.peak_vecs.max(ev + live_vecs);

        let mut ops = Vec::new();
        let mut children: Vec<(RegionId, Vec<NodeId>, usize, usize)> = Vec::new();
        for &nid in reg.nodes.iter().rev() {
            self.set_live(nid, false, &mut live_list, &mut live_gprs, &mut live_vecs);
            let sub: &[RegionId] = match &self.func.nodes[nid].op {
                Op::Gamma { branches, .. } => branches,
                Op::Theta { body, .. } => std::slice::from_ref(body),
                _ => &[],
            };
            if !sub.is_empty() {
                let (across, cg, cv) = self.build_across(nid, &live_list, enclosing);
                let mut rem = Some(across);
                for (idx, &ch) in sub.iter().enumerate() {
                    let v = if idx + 1 == sub.len() {
                        rem.take().unwrap_or_default()
                    } else {
                        rem.as_ref().cloned().unwrap_or_default()
                    };
                    children.push((ch, v, cg, cv));
                }
            }
            ops.clear();
            self.func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                self.set_live(op_id, true, &mut live_list, &mut live_gprs, &mut live_vecs);
            }
            for &ch in sub {
                let outer = std::mem::take(&mut self.outer_used[ch]);
                for &u in &outer {
                    self.set_live(u, true, &mut live_list, &mut live_gprs, &mut live_vecs);
                }
                self.outer_used[ch] = outer;
            }
            self.peak_gprs = self.peak_gprs.max(eg + live_gprs);
            self.peak_vecs = self.peak_vecs.max(ev + live_vecs);
        }

        for &arg_id in &reg.arguments {
            self.set_live(arg_id, true, &mut live_list, &mut live_gprs, &mut live_vecs);
        }
        self.peak_gprs = self.peak_gprs.max(eg + live_gprs);
        self.peak_vecs = self.peak_vecs.max(ev + live_vecs);

        for id in live_list {
            self.live_pos[id] = usize::MAX;
        }
        for &id in enclosing {
            if id < self.enclosing_mask.len() {
                self.enclosing_mask[id] = false;
            }
        }
        for (ch, across, cg, cv) in children {
            self.sweep(ch, &across, cg, cv);
        }
    }
}

fn estimate_peak_live_regs(func: &Function) -> (usize, usize) {
    let mut tracker = PressureTracker::new(func);
    tracker.sweep(func.root_region, &[], 0, 0);
    for rid in 0..func.regions.len() {
        if !tracker.visited[rid] {
            tracker.sweep(rid, &[], 0, 0);
        }
    }
    (tracker.peak_gprs, tracker.peak_vecs)
}
