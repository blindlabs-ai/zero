//! Thin adapter delegating OOS compositional `VecAlgebra` classification to
//! [`crate::monoid::classify_vec_algebra_raw`] (`allow_tzcnt_lzcnt = false`).

use crate::ir::Function;
use crate::monoid::classify_vec_algebra_raw;
pub(in super::super) use crate::monoid::{
    AdlerSpec, AlgebraFoldOp, CanonVecAlgebraKind as VecAlgebraKind,
    CanonVecAlgebraPlan as VecAlgebraPlan,
};

/// Classifies `func` into one of the OOS `VecAlgebraPlan` monoids or promoted scans.
pub(in super::super) fn classify_vec_algebra_avx2(func: &Function) -> Option<VecAlgebraPlan> {
    classify_vec_algebra_raw(func, None, false).ok()
}
