//! Pure-`QF_BV` symbolic 1-vector-step == W-scalar-step bisimulation verifier.
//!
//! Eliminates `BoundedQFBV` `max_unroll = 32` blind spots by proving in live Z3
//! `QF_BV` (zero arrays, zero loop unrolling) that one decoded x86-64/AVX2
//! `W`-element loop body step is bit-for-bit identical to `W` sequential scalar
//! steps over unconstrained symbolic accumulator and element bytes.

pub mod consts;
pub mod ops;
pub mod types;

pub use consts::{DEFAULT_BISIM_Z3_TIMEOUT_MS, MAX_CHUNK_BYTES, MAX_STEP_INSNS};
pub use ops::{
    OnlineElfBisimReport, VecMutationSite, find_live_vec_mutation_site, patch_elf64_exec_text_byte,
    patch_elf64_rel_text_byte, vec_algebra_kind_tag, verify_compiled_monoid_online_elf,
    verify_step_bisim,
};
pub use types::{
    AccInMode, BisimReport, BisimTarget, ScalarFoldOp, ScalarStepSpec, StepInputLayout,
};
