//! Cohesive leaf operations for chordal register allocation.

pub(crate) mod abi;
pub(crate) mod alloc;
pub(crate) mod coalesce;
pub mod ershov;
pub(crate) mod liveness;
pub(crate) mod region_liveness;
pub mod simd_lane_pack;
pub(crate) mod spill_bridge;
pub(crate) mod spill_sets;
pub(crate) mod sym_check;
pub(crate) mod theta_moves;
pub mod theta_pack;
pub(crate) mod theta_split;
