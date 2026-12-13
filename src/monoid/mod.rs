//! Canonical Single Source of Truth (SSOT) for RVSDG monoid loop, induction
//! variable, guard-chain, epilogue, LUT, `VecAlgebra`, and `PackedDbm` bounds
//! classification.
//!
//! Zero-dep narrow waist: depends ONLY on `std` and `crate::ir`.

pub mod algebra;
pub mod byte_class;
pub mod classes;
pub mod classify;
pub mod const_eval;
pub mod consts;
pub mod diagnose;
pub mod epilogue;
pub mod helpers;
pub mod lut;
pub mod nibble_lut;
pub mod twobuf_fp_decode;
pub mod twobuf_reduce;
pub mod types;

pub use algebra::classify_vec_algebra_raw;
pub use byte_class::{
    ByteScanEnv, SymByteVal, byte_class_hit_mask, classify_byte_hit_mask, eval_byte_scan_node,
    eval_byte_scan_node_with_bounds, extract_byte_class_pred_for_scan,
    extract_byte_class_pred_from_expr,
};
pub use classes::{
    classify_byte_pred_scan, classify_early_exit_byte_pred_scan,
    classify_early_exit_byte_pred_scan_ext, classify_monoid_theta_raw,
};
pub use classify::{
    active_non_iv_mut_slots, active_non_iv_mut_slots_with_select, extract_iv_and_bounds,
    locate_theta_site, scan_theta_body, scan_theta_body_with_opts,
};
pub use const_eval::{
    const_eval_i64, const_i64, is_cold_fail_branch, is_post_exit_cold_gamma, is_pure_passthrough,
    is_safe_gamma, is_safe_post_exit_gamma, resolve_to_root, unwrap_cast_only,
    unwrap_gamma_branch_arg, unwrap_guarded_load, unwrap_idx_and_cast, unwrap_ring_idx,
};
pub use consts::{
    MAX_BOUND_CONJUNCTS, MAX_OUTER_GAMMA_DEPTH, MAX_SLICE_ARGS, MAX_UNWRAP_DEPTH,
    MONOID_VEC_WIDTH_16, MONOID_VEC_WIDTH_32,
};
pub use diagnose::{
    algebra_fold_op_tag, build_plan_sig, diagnose_failure_reason, epilogue_op_tag,
    expr_has_non_assoc_acc_use, monoid_kind_tag,
};
pub use epilogue::{detect_fold_epilogue, find_root_acc_node};
pub use helpers::{
    build_slice_args, certify_bounds_with_dbm, collect_min_bound_leaves, contains_nested_theta,
    dag_references_node,
};
pub use lut::{classify_lut16_map, detect_0d_lut8};
pub use nibble_lut::{
    build_byte_class_pred_node, collect_inductive_lt_bounds, direct_iv_only_used_on_hit,
    factor_nibble_lut, nibble_lut_words, outer_guard_guarantees_lt, region_uses_val,
    resolve_theta_input_const, scan_regions_pure_gammas,
};
pub use twobuf_reduce::{
    allow_fp_assoc_env, classify_twobuf_reduce_raw, classify_twobuf_reduce_with_fp_flag,
    validate_twobuf_reduce_spec,
};
pub use types::{
    AdlerSpec, AlgebraFoldOp, BodyInventory, BoundsOracle, ByteClassPred, CanonMonoidPlan,
    CanonVecAlgebraKind, CanonVecAlgebraPlan, EarlyFlagSpec, IvSpec, MonoidEpilogueOp,
    MonoidFoldOp, MonoidPlanSig, MonoidSliceArg, MonoidVecKind, ThetaLoc, TwoBufPostEpilogue,
    TwoBufReduceOp, TwoBufReduceSpec, WhyNotMonoid, ZeroDLut8Plan,
};
