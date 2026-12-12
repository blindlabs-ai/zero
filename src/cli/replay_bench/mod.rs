//! Side-by-side `J_legacy` vs `J_cal` Replay Benchmark (`zero --replay-bench`).

#![forbid(unsafe_code)]

pub mod cli;
pub mod runner;
pub mod types;

pub use cli::{ReplayCliAction, run_replay_cli_action, try_parse_replay_cli};
pub use runner::{
    calibrate_legacy_vs_cal, execute_replay_bench, format_replay_report, measure_call_reg_floor_ns,
    run_replay_self_check,
};
pub use types::{ReplayBenchConfig, ReplayBenchReport, ReplayKernelPair};
