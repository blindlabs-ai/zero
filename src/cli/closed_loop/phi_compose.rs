//! `Phi[X(sigma)]` Global + Local Sub-Space Composition Selector (`v0.4.9.1` Cone `O_3`).
//!
//! Models any kernel sub-space `S <= K` over `PhiPlan` (`GlobalFused`, `LocalSeq`,
//! `HostFallback`) and enforces deterministic cost dominance:
//! `Cost(Phi(S)) <= min(Cost_global_fused(S), sum_{k in S} Cost_local(k) + CallBoundaryCost(S))`
//! under all 4 admissibility guards `(G1)..(G4)` with `+0` TCB and zero hidden fallback masking.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::ir::closed_loop::{
    CalleeSummary, CompiledPathReceipt, MODULE_MULTI_VERSION_L1I_CAP_BYTES,
};
use crate::ir::rvsdg::effect_slice::{EffectAccess, MemSliceToken, effects_commute};
use crate::ir::{ElemTy, Function, Op, RegionId};
use crate::opt::struct_soa::detect_strided_aos;
use crate::tv::fuzz_rvsdg::SplitMix64;

/// Hard GPR register-pressure ceiling for `GlobalFused` sub-spaces (`G2`).
pub const PHI_MAX_FUSED_GPRS: usize = 14;

/// Hard vector register-pressure ceiling for `GlobalFused` sub-spaces (`G2`).
pub const PHI_MAX_FUSED_VECS: usize = 16;

/// Default ABI call-boundary cost (in micro-cycles) saved when fusing a call site.
pub const DEFAULT_CALL_BOUNDARY_MC: u64 = 12;

/// Memory/register layout classification for `G3` layout impedance checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemLayout {
    Scalar,
    SoA { width: u8 },
    AoS { stride: u8 },
}

/// Discriminant for [`PhiPlan`] variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhiPlanKind {
    GlobalFused,
    LocalSeq,
    HostFallback,
}

/// Fail-closed reason explaining why `GlobalFused` was rejected (or fallback chosen).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhiRejectReason {
    EffectConflictOrHostIo,
    SuperadditiveRegSpill,
    LayoutMismatch,
    L1iBudgetExceeded,
    GlobalNotCheaperThanLocal,
    EmptySubspace,
    LocalFallbackToHost,
}

/// Cost and resource descriptor for one kernel `k` inside sub-space `S`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhiKernelSpec {
    pub fid: usize,
    pub est_mc: u64,
    pub peak_gprs: usize,
    pub peak_vecs: usize,
    pub hot_spills: usize,
    pub cold_spills: usize,
    pub l1i_bytes: usize,
    pub layout: ElemLayout,
    pub touches_host_io: bool,
    pub tokens: Vec<MemSliceToken>,
}

/// Candidate kernel sub-space `S <= K` evaluated by `select_phi_subspace`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhiSubspace {
    pub kernels: Vec<PhiKernelSpec>,
    pub boundary_mc: u64,
    pub fused_est_mc: u64,
    pub fused_peak_gprs: usize,
    pub fused_peak_vecs: usize,
    pub fused_hot_spills: usize,
    pub fused_cold_spills: usize,
    pub fused_l1i_bytes: usize,
    pub fused_layout: ElemLayout,
    pub shuffle_mc: u64,
    pub l1_store_fwd_stall_mc: u64,
    pub touches_host_io: bool,
    pub host_fallback_mc: Option<u64>,
}

/// Admissibility and fallback policy for [`select_phi_subspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiPolicy {
    pub max_gprs: usize,
    pub max_vecs: usize,
    pub allow_host_fallback: bool,
}

impl Default for PhiPolicy {
    fn default() -> Self {
        Self {
            max_gprs: PHI_MAX_FUSED_GPRS,
            max_vecs: PHI_MAX_FUSED_VECS,
            allow_host_fallback: false,
        }
    }
}

/// L1i multi-versioning code-size budget for guard `(G4)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiBudget {
    pub remaining_l1i_bytes: usize,
    pub l1i_cap_bytes: usize,
}

impl Default for PhiBudget {
    fn default() -> Self {
        Self {
            remaining_l1i_bytes: MODULE_MULTI_VERSION_L1I_CAP_BYTES,
            l1i_cap_bytes: MODULE_MULTI_VERSION_L1I_CAP_BYTES,
        }
    }
}

/// Explicit compositional execution plan emitted by `Phi[X(sigma)]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhiPlan {
    GlobalFused {
        kernels: Vec<usize>,
        est_mc: u64,
        peak_gprs: usize,
        layout: ElemLayout,
    },
    LocalSeq {
        parts: Vec<PhiKernelSpec>,
        boundary_mc: u64,
        est_mc: u64,
        max_gprs: usize,
    },
    HostFallback {
        est_mc: u64,
    },
}

impl PhiPlan {
    /// Returns `(kind, est_mc)` for this plan.
    #[must_use]
    pub const fn kind_and_mc(&self) -> (PhiPlanKind, u64) {
        match self {
            Self::GlobalFused { est_mc, .. } => (PhiPlanKind::GlobalFused, *est_mc),
            Self::LocalSeq { est_mc, .. } => (PhiPlanKind::LocalSeq, *est_mc),
            Self::HostFallback { est_mc } => (PhiPlanKind::HostFallback, *est_mc),
        }
    }

    /// Returns the plan discriminant [`PhiPlanKind`].
    #[must_use]
    pub const fn kind(&self) -> PhiPlanKind {
        self.kind_and_mc().0
    }

    /// Returns the estimated micro-cycle cost of this plan.
    #[must_use]
    pub const fn est_mc(&self) -> u64 {
        self.kind_and_mc().1
    }
}

/// Full deterministic decision record returned by [`select_phi_subspace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhiDecision {
    pub plan: PhiPlan,
    pub kind: PhiPlanKind,
    pub est_mc: u64,
    pub local_bound_mc: u64,
    pub global_candidate_mc: u64,
    pub reject_reason: Option<PhiRejectReason>,
    pub guard_g1_disjoint_ok: bool,
    pub guard_g2_reg_spill_ok: bool,
    pub guard_g3_layout_ok: bool,
    pub guard_g4_l1i_budget_ok: bool,
}

/// Associative cost-and-pressure summary for sequential sub-space composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhiCostSummary {
    pub est_mc: u64,
    pub max_gprs: usize,
}

impl PhiCostSummary {
    /// Projects a [`PhiPlan`] onto its `(est_mc, max_gprs)` summary.
    #[must_use]
    pub const fn from_plan(plan: &PhiPlan) -> Self {
        match plan {
            PhiPlan::GlobalFused {
                est_mc, peak_gprs, ..
            } => Self {
                est_mc: *est_mc,
                max_gprs: *peak_gprs,
            },
            PhiPlan::LocalSeq {
                est_mc, max_gprs, ..
            } => Self {
                est_mc: *est_mc,
                max_gprs: *max_gprs,
            },
            PhiPlan::HostFallback { est_mc } => Self {
                est_mc: *est_mc,
                max_gprs: 0,
            },
        }
    }
}

/// Associatively composes two local sub-space summaries across `boundary_mc`.
#[must_use]
pub const fn compose_local(
    a: PhiCostSummary,
    b: PhiCostSummary,
    boundary_mc: u64,
) -> PhiCostSummary {
    PhiCostSummary {
        est_mc: a
            .est_mc
            .saturating_add(b.est_mc)
            .saturating_add(boundary_mc),
        max_gprs: if a.max_gprs >= b.max_gprs {
            a.max_gprs
        } else {
            b.max_gprs
        },
    }
}

/// Associatively composes two [`PhiPlan`] values sequentially across `boundary_mc`.
#[must_use]
pub fn compose_local_plans(a: &PhiPlan, b: &PhiPlan, boundary_mc: u64) -> PhiPlan {
    let mut parts = Vec::new();
    let mut base_b = boundary_mc;
    for plan in [a, b] {
        match plan {
            PhiPlan::LocalSeq {
                parts: p,
                boundary_mc: bm,
                ..
            } => {
                parts.extend(p.iter().cloned());
                base_b = base_b.saturating_add(*bm);
            }
            PhiPlan::GlobalFused {
                kernels,
                est_mc,
                peak_gprs,
                layout,
            } => {
                for &fid in kernels {
                    parts.push(PhiKernelSpec {
                        fid,
                        est_mc: *est_mc,
                        peak_gprs: *peak_gprs,
                        peak_vecs: 0,
                        hot_spills: 0,
                        cold_spills: 0,
                        l1i_bytes: 0,
                        layout: *layout,
                        touches_host_io: false,
                        tokens: Vec::new(),
                    });
                }
            }
            PhiPlan::HostFallback { est_mc } => {
                parts.push(PhiKernelSpec {
                    fid: usize::MAX,
                    est_mc: *est_mc,
                    peak_gprs: 0,
                    peak_vecs: 0,
                    hot_spills: 0,
                    cold_spills: 0,
                    l1i_bytes: 0,
                    layout: ElemLayout::Scalar,
                    touches_host_io: true,
                    tokens: Vec::new(),
                });
            }
        }
    }
    let sum = compose_local(
        PhiCostSummary::from_plan(a),
        PhiCostSummary::from_plan(b),
        boundary_mc,
    );
    PhiPlan::LocalSeq {
        parts,
        boundary_mc: base_b,
        est_mc: sum.est_mc,
        max_gprs: sum.max_gprs,
    }
}

/// Checks guard `(G1)`: disjoint `MemSliceToken` effect algebra and `touches_host_io == false`.
#[must_use]
pub fn check_phi_g1_disjoint(subspace: &PhiSubspace) -> bool {
    if subspace.touches_host_io {
        return false;
    }
    for k in &subspace.kernels {
        if k.touches_host_io
            || k.tokens
                .iter()
                .any(|t| matches!(t.access, EffectAccess::HostIo))
        {
            return false;
        }
    }
    for i in 0..subspace.kernels.len() {
        for j in (i + 1)..subspace.kernels.len() {
            for &ta in &subspace.kernels[i].tokens {
                for &tb in &subspace.kernels[j].tokens {
                    if !effects_commute(ta, tb) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Checks guard `(G2)`: zero superadditive register-spill guard (`<= 14` GPR, `<= 16` VEC, `0` hot spills).
#[must_use]
pub const fn check_phi_g2_reg_spill(subspace: &PhiSubspace, policy: &PhiPolicy) -> bool {
    subspace.fused_peak_gprs <= policy.max_gprs
        && subspace.fused_peak_vecs <= policy.max_vecs
        && subspace.fused_hot_spills == 0
}

/// Checks guard `(G3)`: `AoS <-> SoA` layout impedance check and returns `(ok, effective_fused_mc)`.
#[must_use]
pub fn check_phi_g3_layout(subspace: &PhiSubspace) -> (bool, u64) {
    if subspace.kernels.is_empty() {
        return (false, u64::MAX);
    }
    let layouts_match = subspace
        .kernels
        .iter()
        .all(|k| k.layout == subspace.fused_layout);
    if layouts_match {
        return (true, subspace.fused_est_mc);
    }
    let max_allow = subspace
        .boundary_mc
        .saturating_add(subspace.l1_store_fwd_stall_mc);
    if subspace.shuffle_mc < max_allow {
        (
            true,
            subspace.fused_est_mc.saturating_add(subspace.shuffle_mc),
        )
    } else {
        (false, u64::MAX)
    }
}

/// Checks guard `(G4)`: `MODULE_MULTI_VERSION_L1I_CAP_BYTES` waterfilling budget guard.
#[must_use]
pub fn check_phi_g4_l1i_budget(subspace: &PhiSubspace, budget: &PhiBudget) -> bool {
    subspace.fused_l1i_bytes <= budget.remaining_l1i_bytes.min(budget.l1i_cap_bytes)
}

/// Deterministic `Phi[X(sigma)]` global-vs-local sub-space composition selector.
///
/// Enforces:
/// `Cost(Phi(S)) <= min(Cost_global_fused(S), sum_{k in S} Cost_local(k) + CallBoundaryCost(S))`
/// under admissibility guards `(G1)..(G4)` with zero hidden fallback masking.
#[must_use]
pub fn select_phi_subspace(
    subspace: &PhiSubspace,
    policy: &PhiPolicy,
    budget: &PhiBudget,
) -> PhiDecision {
    let local_sum_mc = subspace
        .kernels
        .iter()
        .fold(0u64, |acc, k| acc.saturating_add(k.est_mc));
    let local_bound_mc = local_sum_mc.saturating_add(subspace.boundary_mc);
    let max_local_gprs = subspace
        .kernels
        .iter()
        .map(|k| k.peak_gprs)
        .max()
        .unwrap_or(0);
    let local_valid = !subspace.kernels.is_empty()
        && subspace.kernels.iter().all(|k| {
            k.hot_spills == 0 && k.peak_gprs <= policy.max_gprs && k.peak_vecs <= policy.max_vecs
        });

    let g1_ok = check_phi_g1_disjoint(subspace);
    let g2_ok = check_phi_g2_reg_spill(subspace, policy);
    let (g3_ok, effective_fused_mc) = check_phi_g3_layout(subspace);
    let g4_ok = check_phi_g4_l1i_budget(subspace, budget);
    let all_guards_ok = g1_ok && g2_ok && g3_ok && g4_ok;
    let global_candidate_mc = if all_guards_ok {
        effective_fused_mc
    } else {
        u64::MAX
    };

    if subspace.kernels.is_empty() {
        let plan = if policy.allow_host_fallback
            && let Some(hmc) = subspace.host_fallback_mc
        {
            PhiPlan::HostFallback { est_mc: hmc }
        } else {
            PhiPlan::LocalSeq {
                parts: Vec::new(),
                boundary_mc: subspace.boundary_mc,
                est_mc: local_bound_mc,
                max_gprs: 0,
            }
        };
        let kind = plan.kind();
        let est_mc = plan.est_mc();
        return PhiDecision {
            plan,
            kind,
            est_mc,
            local_bound_mc,
            global_candidate_mc,
            reject_reason: Some(PhiRejectReason::EmptySubspace),
            guard_g1_disjoint_ok: g1_ok,
            guard_g2_reg_spill_ok: g2_ok,
            guard_g3_layout_ok: g3_ok,
            guard_g4_l1i_budget_ok: g4_ok,
        };
    }

    if !local_valid
        && !all_guards_ok
        && policy.allow_host_fallback
        && let Some(hmc) = subspace.host_fallback_mc
    {
        let plan = PhiPlan::HostFallback { est_mc: hmc };
        return PhiDecision {
            plan,
            kind: PhiPlanKind::HostFallback,
            est_mc: hmc,
            local_bound_mc,
            global_candidate_mc,
            reject_reason: Some(PhiRejectReason::LocalFallbackToHost),
            guard_g1_disjoint_ok: g1_ok,
            guard_g2_reg_spill_ok: g2_ok,
            guard_g3_layout_ok: g3_ok,
            guard_g4_l1i_budget_ok: g4_ok,
        };
    }

    if all_guards_ok && effective_fused_mc <= local_bound_mc {
        let plan = PhiPlan::GlobalFused {
            kernels: subspace.kernels.iter().map(|k| k.fid).collect(),
            est_mc: effective_fused_mc,
            peak_gprs: subspace.fused_peak_gprs,
            layout: subspace.fused_layout,
        };
        return PhiDecision {
            plan,
            kind: PhiPlanKind::GlobalFused,
            est_mc: effective_fused_mc,
            local_bound_mc,
            global_candidate_mc,
            reject_reason: None,
            guard_g1_disjoint_ok: g1_ok,
            guard_g2_reg_spill_ok: g2_ok,
            guard_g3_layout_ok: g3_ok,
            guard_g4_l1i_budget_ok: g4_ok,
        };
    }

    let reject_reason = if !g1_ok {
        PhiRejectReason::EffectConflictOrHostIo
    } else if !g2_ok {
        PhiRejectReason::SuperadditiveRegSpill
    } else if !g3_ok {
        PhiRejectReason::LayoutMismatch
    } else if !g4_ok {
        PhiRejectReason::L1iBudgetExceeded
    } else {
        PhiRejectReason::GlobalNotCheaperThanLocal
    };
    let plan = PhiPlan::LocalSeq {
        parts: subspace.kernels.clone(),
        boundary_mc: subspace.boundary_mc,
        est_mc: local_bound_mc,
        max_gprs: max_local_gprs,
    };
    PhiDecision {
        plan,
        kind: PhiPlanKind::LocalSeq,
        est_mc: local_bound_mc,
        local_bound_mc,
        global_candidate_mc,
        reject_reason: Some(reject_reason),
        guard_g1_disjoint_ok: g1_ok,
        guard_g2_reg_spill_ok: g2_ok,
        guard_g3_layout_ok: g3_ok,
        guard_g4_l1i_budget_ok: g4_ok,
    }
}

fn collect_region_pressure(
    func: &Function,
    rid: RegionId,
    max_gpr: &mut usize,
    max_vec: &mut usize,
    est_mc: &mut u64,
    mult: u64,
) {
    let nodes = &func.regions[rid].nodes;
    let n = func.nodes.len();
    let mut last_use = vec![0usize; n];
    let mut ops_buf = Vec::new();
    for (pos, &nid) in nodes.iter().enumerate() {
        ops_buf.clear();
        func.nodes[nid].op.operands(&mut ops_buf);
        for &inp in &ops_buf {
            if inp < n {
                last_use[inp] = last_use[inp].max(pos);
            }
        }
    }
    for &res in &func.regions[rid].results {
        if res < n {
            last_use[res] = nodes.len();
        }
    }

    let mut live_gpr: usize = func.bufs.len().min(6);
    let mut live_vec: usize = 0;
    let mut active: BTreeSet<usize> = BTreeSet::new();
    for (pos, &nid) in nodes.iter().enumerate() {
        let node = &func.nodes[nid];
        let ty = node.ty;
        if !matches!(node.op, Op::ConstInt(_) | Op::ConstF32(_) | Op::MemInit)
            && !ty.is_mem_token()
            && ty != ElemTy::Bool
            && active.insert(nid)
        {
            if ty.is_float() {
                live_vec += 1;
            } else {
                live_gpr += 1;
            }
        }
        *max_gpr = (*max_gpr).max(live_gpr);
        *max_vec = (*max_vec).max(live_vec);

        let op_mc = match &func.nodes[nid].op {
            Op::Mul(..) => 3,
            Op::Load { .. } | Op::Store { .. } => 4,
            Op::HostEffect { .. } => DEFAULT_CALL_BOUNDARY_MC,
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_region_pressure(func, br, max_gpr, max_vec, est_mc, mult);
                }
                2
            }
            Op::Theta { body, .. } => {
                collect_region_pressure(
                    func,
                    *body,
                    max_gpr,
                    max_vec,
                    est_mc,
                    mult.saturating_mul(4),
                );
                4
            }
            Op::ConstInt(_) | Op::ConstF32(_) | Op::MemInit => 0,
            _ => 1,
        };
        *est_mc = est_mc.saturating_add(op_mc.saturating_mul(mult));

        ops_buf.clear();
        func.nodes[nid].op.operands(&mut ops_buf);
        for &inp in &ops_buf {
            if inp < n && last_use[inp] <= pos && active.remove(&inp) {
                if func.nodes[inp].ty.is_float() {
                    live_vec = live_vec.saturating_sub(1);
                } else {
                    live_gpr = live_gpr.saturating_sub(1);
                }
            }
        }
    }
}

/// Detects the primary [`ElemLayout`] of a `Function` via strided AoS analysis.
#[must_use]
pub fn detect_function_elem_layout(func: &Function) -> ElemLayout {
    let det = detect_strided_aos(func, None);
    for theta in &det.thetas {
        if let Some(cand) = theta.candidates.first() {
            return ElemLayout::AoS {
                stride: cand.stride,
            };
        }
    }
    ElemLayout::Scalar
}

/// Estimates a [`PhiKernelSpec`] from an RVSDG `Function` and optional lowered receipt/summary.
#[must_use]
pub fn estimate_function_phi_kernel(
    fid: usize,
    func: &Function,
    opt_receipt: Option<&CompiledPathReceipt>,
    opt_summary: Option<&CalleeSummary>,
    override_layout: Option<ElemLayout>,
) -> PhiKernelSpec {
    let mut max_gpr = func
        .params
        .iter()
        .filter(|p| !p.ty.is_float() && !p.ty.is_mem_token() && p.ty != ElemTy::Bool)
        .count()
        .min(6);
    let mut max_vec = func
        .params
        .iter()
        .filter(|p| p.ty.is_float())
        .count()
        .min(8);
    let mut est_mc = 0u64;
    collect_region_pressure(
        func,
        func.root_region,
        &mut max_gpr,
        &mut max_vec,
        &mut est_mc,
        1,
    );

    let touches_host_io = func
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::HostEffect { .. }));
    let tokens = func
        .bufs
        .iter()
        .map(|b| MemSliceToken::from_buf_decl(b, b.access == crate::ir::BufAccess::MutNoAlias))
        .collect();

    let (est_mc, hot_spills, l1i_bytes) = if let Some(rec) = opt_receipt {
        (rec.est_mc.max(1), rec.hot_spills, rec.encoded_bytes)
    } else {
        (est_mc.max(1), 0, func.nodes.len().saturating_mul(16))
    };
    let (peak_gprs, peak_vecs) = if let Some(sum) = opt_summary {
        (
            usize::from(sum.clobbered_gprs),
            usize::from(sum.clobbered_vecs),
        )
    } else {
        (max_gpr, max_vec)
    };

    PhiKernelSpec {
        fid,
        est_mc,
        peak_gprs,
        peak_vecs,
        hot_spills,
        cold_spills: 0,
        l1i_bytes,
        layout: override_layout.unwrap_or_else(|| detect_function_elem_layout(func)),
        touches_host_io,
        tokens,
    }
}

/// Stable kernel index inside a benchmark/module catalog `K`.
pub type KernelId = usize;

/// Real linked-ELF execution and resource measurement for one sub-space `S <= K`.
#[derive(Clone, Debug, PartialEq)]
pub struct SubspaceExecMeasurement {
    pub kernel_ids: Vec<KernelId>,
    pub pure_native_ns: Vec<(KernelId, f64)>,
    pub rustc_native_ns: Vec<(KernelId, f64)>,
    pub local_seq_ns: u64,
    pub measured_boundary_ns: u64,
    pub global_fused_ns: Option<u64>,
    pub rustc_subspace_ns: u64,
    pub fused_gprs: usize,
    pub fused_vecs: usize,
    pub fused_hot_spills: usize,
    pub fused_l1i_bytes: usize,
}

/// Verified dominance and dual-honest reporting receipt for one linked-ELF sub-space `S`.
#[derive(Clone, Debug, PartialEq)]
pub struct SubspaceReceipt {
    pub subset: Vec<KernelId>,
    pub selected_kind: PhiPlanKind,
    pub phi_ns: u64,
    pub global_ns: u64,
    pub local_seq_ns: u64,
    pub local_sum_ns: u64,
    pub boundary_ns: u64,
    pub rustc_subspace_ns: u64,
    pub dominates: bool,
    pub pure_native_ratios: Vec<(KernelId, f64)>,
    pub phi_subspace_ratio: f64,
    pub min_pure_native_ratio: f64,
}

impl SubspaceReceipt {
    /// Formats all raw measured timings and independent standalone vs. sub-space ratios side-by-side.
    #[must_use]
    pub fn format_side_by_side(&self) -> String {
        let mut out = String::new();
        let gf = if self.global_ns == u64::MAX {
            "none".to_owned()
        } else {
            format!("{}ns", self.global_ns)
        };
        let _ = write!(
            out,
            "S={:?} kind={:?} local_seq_ns={} global_fused_ns={} phi_ns={} rustc_subspace_ns={} local_sum_ns={} boundary_ns={} min_pure_native_ratio={:.4} phi_subspace_ratio={:.4} dominates={}",
            self.subset,
            self.selected_kind,
            self.local_seq_ns,
            gf,
            self.phi_ns,
            self.rustc_subspace_ns,
            self.local_sum_ns,
            self.boundary_ns,
            self.min_pure_native_ratio,
            self.phi_subspace_ratio,
            self.dominates
        );
        out
    }
}

/// Verifies `Cost(Phi(S)) <= min(Cost_global(S), sum_{k in S} Cost_local(k) + Cost_boundary(S))`
/// from real linked-ELF execution measurements with zero synthetic ratio blending.
#[must_use]
pub fn verify_subspace_linked_dominance(
    subset: &[KernelId],
    plan: &PhiPlan,
    meas: &SubspaceExecMeasurement,
) -> SubspaceReceipt {
    let selected_kind = plan.kind();
    let global_ns = meas.global_fused_ns.unwrap_or(u64::MAX);
    let phi_ns = match selected_kind {
        PhiPlanKind::GlobalFused => meas.global_fused_ns.unwrap_or(meas.local_seq_ns),
        PhiPlanKind::LocalSeq | PhiPlanKind::HostFallback => meas.local_seq_ns,
    };

    let active_ids: Vec<KernelId> = if subset.is_empty() {
        meas.kernel_ids.clone()
    } else {
        subset.to_vec()
    };
    let mut sum_f64 = 0.0f64;
    let mut pure_native_ratios = Vec::with_capacity(active_ids.len());
    for &kid in &active_ids {
        let z_ns = meas
            .pure_native_ns
            .iter()
            .find(|&&(id, _)| id == kid)
            .map_or(0.0, |&(_, ns)| ns);
        let r_ns = meas
            .rustc_native_ns
            .iter()
            .find(|&&(id, _)| id == kid)
            .map_or(0.0, |&(_, ns)| ns);
        if z_ns.is_finite() && z_ns > 0.0 {
            sum_f64 += z_ns;
        }
        let ratio = if z_ns.is_finite() && z_ns > 0.0 && r_ns.is_finite() && r_ns > 0.0 {
            r_ns * z_ns.recip()
        } else {
            0.0
        };
        pure_native_ratios.push((kid, ratio));
    }

    let local_sum_ns = sum_f64.round().max(0.0) as u64;
    let boundary_ns = meas.measured_boundary_ns;
    let upper_bound = global_ns.min(local_sum_ns.saturating_add(boundary_ns));
    let fused_missing = selected_kind == PhiPlanKind::GlobalFused && meas.global_fused_ns.is_none();
    let dominates = !active_ids.is_empty() && !fused_missing && phi_ns <= upper_bound;

    let min_pure_native_ratio = pure_native_ratios
        .iter()
        .map(|&(_, r)| r)
        .reduce(f64::min)
        .unwrap_or(0.0);
    let phi_subspace_ratio = if meas.rustc_subspace_ns > 0 && phi_ns > 0 {
        (meas.rustc_subspace_ns as f64) / (phi_ns as f64)
    } else {
        0.0
    };

    SubspaceReceipt {
        subset: active_ids,
        selected_kind,
        phi_ns,
        global_ns,
        local_seq_ns: meas.local_seq_ns,
        local_sum_ns,
        boundary_ns,
        rustc_subspace_ns: meas.rustc_subspace_ns,
        dominates,
        pure_native_ratios,
        phi_subspace_ratio,
        min_pure_native_ratio,
    }
}

/// Generates all exhaustive pairs `C(num_kernels, 2)` plus up to `count` deterministic
/// SplitMix64-sampled subsets of cardinality `|S| in {2, 3, 4}`.
#[must_use]
pub fn sample_splitmix64_subspaces(
    num_kernels: usize,
    seed: u64,
    count: usize,
) -> Vec<Vec<KernelId>> {
    if num_kernels < 2 {
        return Vec::new();
    }
    let mut seen: BTreeSet<Vec<KernelId>> = BTreeSet::new();
    let mut out = Vec::new();
    for i in 0..num_kernels {
        for j in (i + 1)..num_kernels {
            let pair = vec![i, j];
            if seen.insert(pair.clone()) {
                out.push(pair);
            }
        }
    }
    if count == 0 {
        return out;
    }
    let mut rng = SplitMix64::new(seed);
    let mut pool: Vec<KernelId> = (0..num_kernels).collect();
    let k_choices = if num_kernels >= 4 {
        3
    } else if num_kernels == 3 {
        2
    } else {
        1
    };
    let mut added = 0usize;
    let max_attempts = count.saturating_mul(12).max(32);
    for _ in 0..max_attempts {
        if added >= count {
            break;
        }
        let card = 2 + rng.gen_range(k_choices);
        for step in 0..card {
            let pick = step + rng.gen_range(num_kernels - step);
            pool.swap(step, pick);
        }
        let mut sub = pool[..card].to_vec();
        sub.sort_unstable();
        if seen.insert(sub.clone()) {
            out.push(sub);
            added += 1;
        }
    }
    out
}
