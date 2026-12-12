//! Randomized SplitMix64 RVSDG monoid fuzzing, cross-crate `[opt, asm]`
//! quotient verification, live `ET_EXEC` parity, online ELF `QF_BV`
//! bisimulation, and Lock #1 1-byte mutation kills.

pub mod r#gen;
pub mod gen_lut_ring;
pub mod runner;
pub mod types;

pub use runner::run_monoid_fuzz_tv;
pub use types::{MonoidClassCounts, MonoidFuzzReport, compute_unverified_zero_support};
