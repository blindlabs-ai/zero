//! Platonic Unified Storage-Lattice Quotient (`Imm(0) < Gpr(1) < Xmm(2) < Stack(10)`).
//!
//! Composes directly on `chordal_ra` and `cold_spill` liveness/PEO structures
//! with +0 TCB (`src/tcb/**` and `src/ir/**` untouched) and Lean 4.36.0 proofs.

pub mod color;
pub mod lattice;
pub mod verify;

pub use color::color_storage_lattice;
pub use lattice::{
    LatticeErr, NodeEligibility, StorageCaps, StorageLoc, StoragePlan, StorageTier,
    clique_floor_for_nodes, pigeonhole_lattice_floor, tier_cost,
};
pub use verify::{
    LEAN_STORAGE_LATTICE_SPEC_SHA256, strip_lean_comments, verify_lean_spec_integrity,
    verify_storage_plan,
};
