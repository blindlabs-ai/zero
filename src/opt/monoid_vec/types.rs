//! Canonical typed plan and classification algebraic types for branchless
//! RVSDG `Theta` monoid/predicate/LUT/masked-ring vectorization and
//! compositional `VecAlgebra` combinators.

use crate::ir::{ElemTy, Function, NodeId, RegionId, RewriteTrace};
pub use crate::monoid::types::TwoBufByteTransform;
pub use crate::monoid::{
    AlgebraFoldOp, MonoidEpilogueOp, MonoidFoldOp, MonoidPlanSig, MonoidSliceArg, MonoidVecKind,
    WhyNotMonoid,
};
use crate::monoid::{CanonMonoidPlan, EarlyFlagSpec, ThetaLoc};

/// Complete certified vectorization plan for a single 1D counted `Op::Theta` loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonoidLoopPlan {
    pub kind: MonoidVecKind,
    pub theta_node: NodeId,
    pub theta_body: RegionId,
    pub outer_gamma: Option<NodeId>,
    pub vec_width_bytes: u8,
    pub branchless_inner: bool,
    pub iv_slot: usize,
    pub iv_init_zero: bool,
    pub iv_stride: u8,
    pub bound_nodes: Vec<NodeId>,
    pub dbm_bound_certified: bool,
    pub slice_args: Vec<MonoidSliceArg>,
    pub acc_slot: Option<usize>,
    pub init_acc: Option<i64>,
    pub target_node: Option<NodeId>,
    pub mask_node: Option<NodeId>,
    pub epilogue_op: MonoidEpilogueOp,
}

/// Projects a canonical SSOT [`CanonMonoidPlan`] onto [`MonoidLoopPlan`].
pub(crate) fn plan_from_canon(p: CanonMonoidPlan) -> MonoidLoopPlan {
    MonoidLoopPlan {
        kind: p.kind,
        theta_node: p.loc.theta_node,
        theta_body: p.theta_body,
        outer_gamma: p.loc.outer_gamma,
        vec_width_bytes: p.vec_width_bytes,
        branchless_inner: p.branchless_inner,
        iv_slot: p.iv_slot,
        iv_init_zero: p.init_iv == 0,
        iv_stride: p.iv_stride,
        bound_nodes: p.bound_nodes,
        dbm_bound_certified: p.dbm_bound_certified,
        slice_args: p.slice_args,
        acc_slot: p.acc_slot,
        init_acc: p.init_acc_const,
        target_node: p.target_node,
        mask_node: p.mask_node,
        epilogue_op: p.epilogue_op,
    }
}

/// Result of certifying and optionally strip-mining an eligible monoid `Theta` loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StripMineMonoidResult {
    pub func: Function,
    pub trace: RewriteTrace,
    pub plan: MonoidLoopPlan,
    pub changed: bool,
}

/// Compositional algebraic combinator classification generalizing beyond the
/// 4 static AVX2 drawers (`ArgMax`, `PrefixScan`, `TwoAccFold`, `PopcountBitmap`,
/// `FusedMapFold`, plus lifted `LegacyMonoid`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum VecAlgebraKind {
    LegacyMonoid(MonoidVecKind),
    FusedMapFold {
        op: AlgebraFoldOp,
        elem_bits: u8,
        acc_bits: u8,
        map_ops: u8,
    },
    PopcountBitmap {
        elem_bits: u8,
        acc_bits: u8,
        slice_count: usize,
    },
    ArgMax {
        elem_bits: u8,
        idx_bits: u8,
        is_min: bool,
        signed: bool,
    },
    PrefixScan {
        op: AlgebraFoldOp,
        elem_bits: u8,
        acc_bits: u8,
        inclusive: bool,
    },
    TwoAccFold {
        op1: AlgebraFoldOp,
        op2: AlgebraFoldOp,
        elem_bits: u8,
        acc1_bits: u8,
        acc2_bits: u8,
        coupled_adler: bool,
    },
}

/// Unified algebraic combinator plan cleanly separating currently lowerable
/// AVX2 4-drawer plans (`legacy_plan: Some(..)`) from extended OOS monoids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VecAlgebraPlan {
    pub kind: VecAlgebraKind,
    pub theta_node: NodeId,
    pub theta_body: RegionId,
    pub outer_gamma: Option<NodeId>,
    pub iv_slot: usize,
    pub iv_stride: u8,
    pub slice_args: Vec<MonoidSliceArg>,
    pub acc_slots: Vec<usize>,
    pub branchless_inner: bool,
    pub dbm_bound_certified: bool,
    pub epilogue_op: MonoidEpilogueOp,
    pub legacy_plan: Option<MonoidLoopPlan>,
}

impl VecAlgebraPlan {
    /// Returns `true` iff this loop also lowers via the current 4-drawer AVX2 backend.
    #[must_use]
    pub const fn is_avx2_lowerable(&self) -> bool {
        self.legacy_plan.is_some()
    }
}

/// Structural predicate kind for 1-buffer and 2-buffer byte-scan loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BytePredKind {
    EqConst(u8),
    NeConst(u8),
    TwoBufMismatch {
        exit_on_eq: bool,
        buf_a: u8,
        buf_b: u8,
        off_a: Option<NodeId>,
        off_b: Option<NodeId>,
        xform_a: TwoBufByteTransform,
        xform_b: TwoBufByteTransform,
    },
}

/// Certified plan for a 2-buffer (or 1-slice two-offset) byte mismatch/equality scan loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoBufByteScanPlan {
    pub pred: BytePredKind,
    pub loc: ThetaLoc,
    pub theta_body: RegionId,
    pub elem_ty: ElemTy,
    pub iv_slot: usize,
    pub tb_i: NodeId,
    pub init_iv: i64,
    pub signed_cmp: bool,
    pub bound_nodes: Vec<NodeId>,
    pub slice_args: Vec<MonoidSliceArg>,
    pub acc_slot: Option<usize>,
    pub init_acc: Option<NodeId>,
    pub early_flag: Option<EarlyFlagSpec>,
    pub iv_step_on_early: bool,
    pub exit_on_eq: bool,
}

/// Certified plan for a pure read-only single-live-output write-once
/// sentinel-latch `Theta` scan loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteOnceLatchPlan {
    pub loc: ThetaLoc,
    pub theta_body: RegionId,
    pub iv_slot: usize,
    pub tb_i: NodeId,
    pub init_iv: i64,
    pub signed_cmp: bool,
    pub bound_nodes: Vec<NodeId>,
    pub slice_args: Vec<MonoidSliceArg>,
    pub latch_slot: usize,
    pub init_latch: NodeId,
    pub mut_slots: Vec<usize>,
}
