//! Unified Layer 2 `0D` vector algebra (`VecPlan = TripMode x DataFlow`)
//! collapsing the 6 competing selectors with single-pass `O(N)` classification
//! and straight-line `16..=128 B` constant-trip unrolling.

mod classify;
mod const_unroll;
mod emit;
mod post_copy_opt;
mod pre_store_mask;
mod types;

pub use classify::classify_theta_0d;
pub use emit::{emit_vec_plan_candidates, emit_vec_plan_for_selector};
pub use types::{CountedBoundKind, DataFlow, EarlyExitPredKind, TripMode, VecPlan, VecRoute};
