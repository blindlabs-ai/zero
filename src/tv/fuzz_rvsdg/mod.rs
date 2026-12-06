//! Deterministic blind random RVSDG fuzzer driving the full
//! `zero-opt -> zero-asm -> zero-tcb -> zero-tv` pipeline with real-byte Z3
//! `QF_BV` translation validation plus live `ET_EXEC` execution parity.

pub mod r#gen {
    include!(concat!(env!("OUT_DIR"), "/tv_fuzz_gen.rs"));
    use crate::ir as zero_ir;
}
pub mod runner {
    include!(concat!(env!("OUT_DIR"), "/tv_fuzz_runner.rs"));
    use crate::asm as zero_asm;
    use crate::ir as zero_ir;
    use crate::opt as zero_opt;
    use crate::tcb as zero_tcb;
}

pub use r#gen::{FuzzFamily, GeneratedCase, SplitMix64, generate_fuzz_case, generate_fuzz_cases};
pub use runner::{
    DEFAULT_FUZZ_Z3_TIMEOUT_MS, FuzzTvReport, LiveExecPath, run_fuzz_tv_campaign,
    run_fuzz_tv_campaign_with_timeout,
};
