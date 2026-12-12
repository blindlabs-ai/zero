//! Shared algebraic plan and context types for `monoid_avx2`.

use crate::ir::PhysReg;
pub(super) use crate::monoid::{
    CanonMonoidPlan as MonoidLoopPlan, EarlyFlagSpec, MonoidEpilogueOp, MonoidFoldOp,
    MonoidVecKind, ThetaLoc, ZeroDLut8Plan,
};

use super::consts::MAX_SAFE_GPR;
use crate::asm::isle::LoweredBlock;

/// Canonical 1D `Theta` monoid classification summary exported to `zero-opt`
/// and `zero-tv` for `[opt, asm] == 0` cross-crate commutator verification.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MonoidAsmSummary {
    pub kind_tag: String,
    pub epilogue_tag: String,
    pub iv_stride: u8,
    pub slice_count: usize,
    pub branchless_inner: bool,
}

/// Unified lowering context managing blocks and collision-free GPR/VEC allocation.
pub(super) struct LowerCtx {
    pub(super) blocks: Vec<LoweredBlock>,
    pub(super) used_gprs: [bool; MAX_SAFE_GPR as usize],
    pub(super) pinned_gprs: [bool; MAX_SAFE_GPR as usize],
    pub(super) param_gprs: Vec<PhysReg>,
    pub(super) fail_param_gprs: Vec<PhysReg>,
    pub(super) buf_known_lens: Vec<Option<u32>>,
    pub(super) next_v: u8,
    pub(super) peak_g: usize,
    pub(super) peak_v: usize,
}
