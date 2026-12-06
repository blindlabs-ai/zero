//! Shared constants for pure-`QF_BV` 1-vector-step vs. W-scalar-step bisimulation.

/// Default per-query Z3 timeout (ms) for symbolic step-bisimulation proofs.
pub const DEFAULT_BISIM_Z3_TIMEOUT_MS: u32 = 5_000;

/// Maximum decoded instructions allowed in a single loop-step body.
pub const MAX_STEP_INSNS: usize = 256;

/// Maximum input chunk width in bytes for a single symbolic loop step.
pub const MAX_CHUNK_BYTES: usize = 64;
