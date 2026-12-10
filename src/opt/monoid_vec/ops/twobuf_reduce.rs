//! Thin `Phi0D` adapter linking `crate::monoid::TwoBufReduceSpec` into `opt::monoid_vec`.

use crate::ir::Function;
use crate::monoid::{
    BoundsOracle, TwoBufReduceSpec, allow_fp_assoc_env, classify_twobuf_reduce_raw,
    classify_twobuf_reduce_with_fp_flag,
};
use crate::opt::fixpoint::FunctionFixpoint;

/// Classifies an un-normalized RVSDG `Function` into a [`TwoBufReduceSpec`]
/// without mutating IR.
#[must_use]
pub fn classify_twobuf_reduce(func: &Function) -> Option<TwoBufReduceSpec> {
    classify_twobuf_reduce_raw(func)
}

/// Classifies an RVSDG `Function` into a [`TwoBufReduceSpec`] using an explicit
/// `BoundsOracle`.
#[must_use]
pub fn classify_twobuf_reduce_with_oracle(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    allow_fp_assoc: bool,
) -> Option<TwoBufReduceSpec> {
    classify_twobuf_reduce_with_fp_flag(func, oracle, allow_fp_assoc)
}

/// Classifies an RVSDG `Function` into a [`TwoBufReduceSpec`] backed by a
/// fixpoint-derived [`FunctionFixpoint`] bounds oracle.
#[must_use]
pub fn classify_twobuf_reduce_with_fixpoint(
    func: &Function,
    fp: &FunctionFixpoint,
) -> Option<TwoBufReduceSpec> {
    classify_twobuf_reduce_with_fp_flag(func, Some(fp), allow_fp_assoc_env())
}
