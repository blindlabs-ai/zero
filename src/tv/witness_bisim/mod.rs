//! Platonic Untrusted-Witness Local Bisimulation (`+0` TCB).

pub mod emit;
mod ir_slice;
mod multi_phase;
mod multi_phase_bitslice;
mod multi_phase_bitslice_sexpr;
mod multi_phase_cfg;
mod multi_phase_delta;
mod multi_phase_inv;
mod multi_phase_probe;
pub mod schema;
pub mod step;
mod step_alu;
pub mod step_mem;
mod step_vex;
mod step_vex_int;
mod theta;
mod theta_exit;
mod theta_gamma;
mod theta_inv;
mod validate;
pub mod verify;

pub use emit::{emit_untrusted_witness, emit_untrusted_witness_from_equiv};
pub use schema::{
    UntrustedWitness, WitnessAbiEntry, WitnessBisimReceipt, WitnessBlockSpan, WitnessCarrySlot,
    WitnessLoc, WitnessLoopCutpoint, WitnessNodeStep, WitnessStepKind,
};
pub use verify::verify_with_witness;
