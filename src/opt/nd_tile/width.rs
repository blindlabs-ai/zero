// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Pressure-optimal branchless N-way Nd width selector (`W* in {1, 2, 4, 8, 16}`).
//!
//! Computes exact integer register pressure `(g(W), v(W))` across all five
//! candidate unroll/vector widths and picks the maximal `W*` satisfying:
//! `g(W*) <= gpr_budget && v(W*) <= vec_budget && rsp_mem == 0` (fail-closed).

use crate::ir::ArchProfile;
use crate::tv::formal_isa::FormalTargetIsa;
use crate::tv::is_compiled_from::IcfTarget;

/// Exact candidate Nd widths evaluated by [`select_nd_width`].
pub const CANDIDATE_ND_WIDTHS: [usize; 5] = [1, 2, 4, 8, 16];

/// Exact integer register-pressure model for an Nd kernel body.
///
/// For candidate width `W in {1, 2, 4, 8, 16}`:
/// - `g(W) = base_gprs + shared_gprs + reserved_scratch_gprs + W * gprs_per_lane`
/// - `v(W) = base_vecs + shared_vecs + reserved_scratch_vecs + W * vecs_per_lane`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegPressure {
    pub base_gprs: usize,
    pub base_vecs: usize,
    pub gprs_per_lane: usize,
    pub vecs_per_lane: usize,
    pub shared_gprs: usize,
    pub shared_vecs: usize,
    pub reserved_scratch_gprs: usize,
    pub reserved_scratch_vecs: usize,
    pub gpr_budget_override: Option<usize>,
    pub vec_budget_override: Option<usize>,
}

impl RegPressure {
    /// Construct a general register-pressure specification with explicit per-lane slopes.
    #[must_use]
    pub const fn new(
        base_gprs: usize,
        base_vecs: usize,
        gprs_per_lane: usize,
        vecs_per_lane: usize,
        shared_gprs: usize,
        shared_vecs: usize,
        reserved_scratch_gprs: usize,
        reserved_scratch_vecs: usize,
    ) -> Self {
        Self {
            base_gprs,
            base_vecs,
            gprs_per_lane,
            vecs_per_lane,
            shared_gprs,
            shared_vecs,
            reserved_scratch_gprs,
            reserved_scratch_vecs,
            gpr_budget_override: None,
            vec_budget_override: None,
        }
    }

    /// Construct from measured live GPR/Vec counts and per-lane expansion cost.
    #[must_use]
    pub const fn from_live_counts(
        live_gprs: usize,
        live_vecs: usize,
        gprs_per_lane: usize,
        vecs_per_lane: usize,
    ) -> Self {
        Self::new(live_gprs, live_vecs, gprs_per_lane, vecs_per_lane, 0, 0, 0, 0)
    }

    /// Override architectural budgets (e.g. when ABI pins extra callee-saved regs).
    #[must_use]
    pub const fn with_budget_override(mut self, max_gprs: usize, max_vecs: usize) -> Self {
        self.gpr_budget_override = Some(max_gprs);
        self.vec_budget_override = Some(max_vecs);
        self
    }

    /// Ryzen 9 3900X SHA-256 profile: `W = 4` fits `(11, 8) <= (14, 16)`,
    /// whereas `W = 8` overflows GPRs `(15, 12) > (14, 16)` and must be capped to `4`.
    #[must_use]
    pub const fn sha256_profile() -> Self {
        Self::new(2, 2, 1, 1, 4, 2, 1, 0)
    }

    /// Ryzen 9 3900X Shoup-NTT CT/GS butterfly profile: `W = 8` fits `(9, 12) <= (14, 16)`,
    /// whereas `W = 16` overflows vectors `(9, 20) > (14, 16)`.
    #[must_use]
    pub const fn shoup_ntt_profile() -> Self {
        Self::new(6, 4, 0, 1, 2, 2, 1, 0)
    }

    /// Exact `(g(W), v(W))` estimate for width `W` with saturating integer arithmetic.
    #[must_use]
    pub const fn eval_width(&self, width: usize) -> (usize, usize) {
        let g = self
            .base_gprs
            .saturating_add(self.shared_gprs)
            .saturating_add(self.reserved_scratch_gprs)
            .saturating_add(width.saturating_mul(self.gprs_per_lane));
        let v = self
            .base_vecs
            .saturating_add(self.shared_vecs)
            .saturating_add(self.reserved_scratch_vecs)
            .saturating_add(width.saturating_mul(self.vecs_per_lane));
        (g, v)
    }
}

/// Fail-closed error returned when even `W = 1` exceeds the target register budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NdWidthError {
    pub est_gprs: usize,
    pub gpr_budget: usize,
    pub est_vecs: usize,
    pub vec_budget: usize,
    pub rsp_mem: usize,
}

/// Pressure evaluation table and selected maximal spill-free Nd width `W*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NdWidthPlan {
    pub target: IcfTarget,
    pub feasible: bool,
    pub width: usize,
    pub est_gprs: usize,
    pub est_vecs: usize,
    pub gpr_budget: usize,
    pub vec_budget: usize,
    pub rsp_mem: usize,
    /// Per-candidate `(width, est_gprs, est_vecs, fits)` for `[1, 2, 4, 8, 16]`.
    pub candidates: [(usize, usize, usize, bool); 5],
}

impl NdWidthPlan {
    /// Fail-closed invariant check: `feasible && width in {1,2,4,8,16} && fits && rsp_mem == 0`.
    pub fn validate(&self) -> Result<(), NdWidthError> {
        let valid_w = CANDIDATE_ND_WIDTHS.contains(&self.width);
        if self.feasible
            && valid_w
            && self.est_gprs <= self.gpr_budget
            && self.est_vecs <= self.vec_budget
            && self.rsp_mem == 0
        {
            Ok(())
        } else {
            Err(NdWidthError {
                est_gprs: self.est_gprs,
                gpr_budget: self.gpr_budget,
                est_vecs: self.est_vecs,
                vec_budget: self.vec_budget,
                rsp_mem: self.rsp_mem,
            })
        }
    }

    /// Look up the `(est_gprs, est_vecs, fits)` entry for candidate width `w`.
    #[must_use]
    pub fn candidate(&self, w: usize) -> Option<(usize, usize, bool)> {
        self.candidates
            .iter()
            .find(|&&(cw, _, _, _)| cw == w)
            .map(|&(_, g, v, fits)| (g, v, fits))
    }
}

/// Physical `(max_gprs, max_vecs)` budget for each `IcfTarget`.
#[must_use]
pub const fn isa_register_budget(target: IcfTarget) -> (usize, usize) {
    match target {
        IcfTarget::X86_64Avx2 => {
            let b = ArchProfile::X86_64Avx2.budget();
            (b.max_gprs, b.max_vecs)
        }
        IcfTarget::Aarch64Neon | IcfTarget::MachoArm64 => {
            let b = ArchProfile::Aarch64Neon.budget();
            (b.max_gprs, b.max_vecs)
        }
        IcfTarget::Wasm32Simd128 => {
            let b = ArchProfile::Wasm32Simd128.budget();
            (b.max_gprs, b.max_vecs)
        }
        // Apple Metal 4 SIMDgroup reserves high scalar regs (24..31 for constants/masks/scratch).
        IcfTarget::MetalAir => (24, 32),
        IcfTarget::SbpfV2 | IcfTarget::BareMetalNone => (10, 0),
    }
}

/// Physical `(max_gprs, max_vecs)` budget for an `ArchProfile`.
#[must_use]
pub const fn profile_register_budget(profile: ArchProfile) -> (usize, usize) {
    let b = profile.budget();
    (b.max_gprs, b.max_vecs)
}

/// Select the maximal `W* in {1, 2, 4, 8, 16}` with `g(W*) <= gpr_budget`,
/// `v(W*) <= vec_budget`, and `rsp_mem == 0` for any `FormalTargetIsa`.
#[must_use]
pub fn select_nd_width<T: FormalTargetIsa>(live: &RegPressure, isa: &T) -> NdWidthPlan {
    select_nd_width_for_target(live, isa.icf_target())
}

/// Checked variant of [`select_nd_width`] that fails closed with [`NdWidthError`]
/// if even `W = 1` spills.
pub fn select_nd_width_checked<T: FormalTargetIsa>(
    live: &RegPressure,
    isa: &T,
) -> Result<NdWidthPlan, NdWidthError> {
    let plan = select_nd_width(live, isa);
    plan.validate()?;
    Ok(plan)
}

/// Target-enum entry point for [`select_nd_width`].
#[must_use]
pub fn select_nd_width_for_target(live: &RegPressure, target: IcfTarget) -> NdWidthPlan {
    let (base_gpr_b, base_vec_b) = isa_register_budget(target);
    let gpr_budget = live.gpr_budget_override.unwrap_or(base_gpr_b);
    let vec_budget = live.vec_budget_override.unwrap_or(base_vec_b);

    let mut candidates = [(0usize, 0usize, 0usize, false); 5];
    let mut best: Option<(usize, usize, usize)> = None;
    for (idx, &w) in CANDIDATE_ND_WIDTHS.iter().enumerate() {
        let (g, v) = live.eval_width(w);
        let fits = g <= gpr_budget && v <= vec_budget;
        candidates[idx] = (w, g, v, fits);
        if fits {
            best = Some((w, g, v));
        }
    }

    match best {
        Some((width, est_gprs, est_vecs)) => NdWidthPlan {
            target,
            feasible: true,
            width,
            est_gprs,
            est_vecs,
            gpr_budget,
            vec_budget,
            rsp_mem: 0,
            candidates,
        },
        None => {
            let (g1, v1) = live.eval_width(1);
            let spill_g = g1.saturating_sub(gpr_budget);
            let spill_v = v1.saturating_sub(vec_budget);
            NdWidthPlan {
                target,
                feasible: false,
                width: 0,
                est_gprs: g1,
                est_vecs: v1,
                gpr_budget,
                vec_budget,
                rsp_mem: spill_g.saturating_add(spill_v),
                candidates,
            }
        }
    }
}

/// `ArchProfile` entry point sharing the exact same SSOT selector logic.
#[must_use]
pub fn select_nd_width_for_profile(live: &RegPressure, profile: ArchProfile) -> NdWidthPlan {
    let (max_gprs, max_vecs) = profile_register_budget(profile);
    let target = match profile {
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512 => IcfTarget::X86_64Avx2,
        ArchProfile::Aarch64Neon => IcfTarget::MachoArm64,
        ArchProfile::Wasm32Simd128 => IcfTarget::Wasm32Simd128,
    };
    let adjusted = live.with_budget_override(
        live.gpr_budget_override.unwrap_or(max_gprs),
        live.vec_budget_override.unwrap_or(max_vecs),
    );
    select_nd_width_for_target(&adjusted, target)
}
