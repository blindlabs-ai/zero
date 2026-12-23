// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Branchless N-way rank-d RVSDG tiling, pressure-optimal width selection,
//! width-polymorphic equality-scan lifting (`u16x16`, `u32x8`, `u64x4`), and
//! 4-ISA lowering descriptors (`x86_64-avx2`, `arm64-neon`, `wasm32-simd128`,
//! `apple-metal-4`).

pub mod lower;
pub mod recognize;
pub mod width;

pub use lower::{
    EqScanLoweredOp, NdLoweredOp, NdLoweredPlan, emit_eq_scan_lowered_ops, emit_nd_lowered_ops,
    emit_with_nd_lift,
};
pub use recognize::{
    EqScanMatch, EqScanWidth, NdKernelKind, NdKernelMatch, NdLiftReport, detect_eq_scan,
    detect_nd_kernels, lift_nd_kernels_and_eq_scan,
};
pub use width::{
    CANDIDATE_ND_WIDTHS, NdWidthError, NdWidthPlan, RegPressure, isa_register_budget,
    profile_register_budget, select_nd_width, select_nd_width_checked,
    select_nd_width_for_profile, select_nd_width_for_target,
};
