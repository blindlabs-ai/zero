//! Core 2-axis `0D` vector algebra types (`VecPlan = TripMode x DataFlow`).

use crate::ir::LoopSelectorId;

use super::const_unroll::ConstUnrollPlan;

/// Trip-count and control-flow classification along axis 1 (`TripMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CountedBoundKind {
    StaticConst,
    Symbolic,
    DualOrCompound,
    GuardedBailout,
    StripMined,
    MatrixTile,
}

/// Early-exit predicate classification along axis 1 (`TripMode::EarlyExit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EarlyExitPredKind {
    SingleBufBytePred,
    TwoBufMismatch,
    OneSliceTwoOffset,
}

/// Axis 1 of the unified `0D` vector algebra: trip-count / exit structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TripMode {
    ConstSmall { bytes: u16, unroll_width: u8 },
    Counted { bound_kind: CountedBoundKind },
    EarlyExit { pred_kind: EarlyExitPredKind },
}

/// Axis 2 of the unified `0D` vector algebra: kernel dataflow shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DataFlow {
    LaneMap,
    MonoidFold,
    GemmTile,
    ByteScan2Buf,
}

/// One eligible selector cell discovered during `O(N)` classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VecRoute {
    pub selector: LoopSelectorId,
    pub trip_mode: TripMode,
    pub data_flow: DataFlow,
}

/// Single-pass `O(N)` structural summary of an RVSDG `Function`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FnShapeSummary {
    pub theta_count: usize,
    pub gamma_count: usize,
    pub f32_buf_count: usize,
    pub has_f32_mul_add: bool,
    pub has_loads: bool,
    pub has_stores: bool,
    pub has_u8_or_i8_buf: bool,
    pub has_non_mem_ret: bool,
}

/// Unified `0D` vector classification plan unifying all packed-SIMD selectors.
#[derive(Clone, Debug)]
pub struct VecPlan {
    pub trip_mode: TripMode,
    pub data_flow: DataFlow,
    pub primary_selector: LoopSelectorId,
    pub routes: Vec<VecRoute>,
    pub(super) const_unroll: Option<ConstUnrollPlan>,
    pub(super) delegate_const_copy: bool,
}

impl VecPlan {
    /// Returns `true` iff `id` is an eligible selector cell in this `VecPlan`.
    #[must_use]
    pub fn supports_selector(&self, id: LoopSelectorId) -> bool {
        self.routes.iter().any(|r| r.selector == id)
    }

    /// Returns the classified `(TripMode, DataFlow)` route for `id`, if eligible.
    #[must_use]
    pub fn route_for(&self, id: LoopSelectorId) -> Option<&VecRoute> {
        self.routes.iter().find(|r| r.selector == id)
    }
}
