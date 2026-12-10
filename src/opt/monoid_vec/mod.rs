//! Linear-time (`O(V)`) RVSDG `Theta` classifier and `PackedDbm`-certified
//! strip-mining planner for branchless associative-monoid, byte-predicate,
//! 16-entry LUT, and masked-ring-stride vectorization.

mod consts;
mod ops;
mod types;

pub use crate::monoid::{TwoBufPostEpilogue, TwoBufReduceOp, TwoBufReduceSpec};
pub use consts::{MONOID_VEC_WIDTH_16, MONOID_VEC_WIDTH_32};
pub use ops::algebra::classify_vec_algebra;
pub use ops::classify::{classify_monoid_theta, classify_monoid_theta_with_fixpoint};
pub use ops::diagnose::{
    diagnose_monoid_eligibility, epilogue_op_tag, is_monoid_eligible, monoid_kind_tag,
    monoid_plan_signature, vec_algebra_kind_tag, vec_algebra_plan_signature,
};
pub use ops::normalize::normalize_monoid_theta_ir;
pub use ops::strip_mine::{
    strip_mine_monoid_function, strip_mine_monoid_theta, verify_strip_mine_safety_dbm,
};
pub(crate) use ops::twobuf_compound::flatten_scan_theta_inner_gammas;
pub use ops::twobuf_reduce::{
    classify_twobuf_reduce, classify_twobuf_reduce_with_fixpoint,
    classify_twobuf_reduce_with_oracle,
};
pub use ops::twobuf_scan::{
    classify_twobuf_byte_scan, classify_twobuf_byte_scan_raw,
    classify_twobuf_byte_scan_with_fixpoint,
};
pub use ops::write_once_latch::classify_write_once_latch_raw;
pub use types::{
    AlgebraFoldOp, BytePredKind, MonoidEpilogueOp, MonoidFoldOp, MonoidLoopPlan, MonoidPlanSig,
    MonoidSliceArg, MonoidVecKind, StripMineMonoidResult, TwoBufByteScanPlan, TwoBufByteTransform,
    VecAlgebraKind, VecAlgebraPlan, WhyNotMonoid, WriteOnceLatchPlan,
};
