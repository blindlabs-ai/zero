//! `zero-tv`: Z3 `QF_BV` Bitvector Translation Validation Oracle for `zero-ir`
//! RVSDG functions and lowered x86-64/AVX2 `EquivWitness` blocks.

#![forbid(unsafe_code)]

pub mod aarch64_tv;
pub mod alive_slice;
pub mod arm64_machine;
pub mod bisim;
pub mod formal_isa;
pub mod fuzz_rvsdg;
pub mod icf_pipeline;
pub mod inductive_loop;
pub mod is_compiled_from;
pub mod metal_machine;
pub mod monoid_fuzz;
pub mod rvsdg_bv;
pub mod sbpf_tv;
pub(crate) mod sexpr;
pub mod smt2;
pub(crate) mod smt2_bv_norm;
pub mod smt2_fp;
pub mod smt2_fp_mem;
pub(crate) mod smt2_prune;
pub(crate) mod smt2_tactics;
pub mod universal_compiler;
pub mod wasm32_machine;
pub mod wasm32_tv;
pub mod witness_bisim;
pub mod x86_bv;
pub mod x86_decode;
pub use x86_decode as x86_decode_bv;

pub use bisim::ops::online_algebra::vec_algebra_kind_tag;
pub use bisim::ops::online_elf::{OnlineElfBisimReport, verify_compiled_monoid_online_elf};
pub use fuzz_rvsdg::{FuzzTvReport, run_fuzz_tv_campaign, run_fuzz_tv_campaign_with_timeout};
pub use monoid_fuzz::{MonoidClassCounts, MonoidFuzzReport, run_monoid_fuzz_tv};

pub use rvsdg_bv::{
    DEFAULT_MAX_THETA_UNROLL, EncodedFunctionBv, SharedBvInputs, allocate_shared_inputs,
    encode_function_bv, encode_function_bv_bounded, return_values_equal, validate_ir_refinement,
};
pub use smt2::{
    DEFAULT_Z3_PATH, DEFAULT_Z3_TIMEOUT_MS, SmtBuilder, TvError, TvVerdict, resolve_z3_executable,
    run_z3_query, run_z3_query_with,
};
pub use smt2_fp_mem::{
    DecodedX86Func, Smt2Query, emit_qf_abvfp_equivalence, verify_qf_abvfp_equivalence,
};
pub use x86_bv::{encode_lowering_bv, validate_lowering_refinement};
pub use x86_decode::{
    ByteTvReport, DEFAULT_BYTE_MAX_UNROLL, Z3ProofScope, verify_emitted_kernel_bytes,
};
