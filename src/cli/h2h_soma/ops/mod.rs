//! Operations submodules for `--h2h-soma-replay` and `B_inner` branch scanning.

#![forbid(unsafe_code)]

pub mod branch_scan;
pub mod discover;
pub mod replay;
pub mod report;

pub use branch_scan::count_inner_loop_cond_branches;
pub use discover::{discover_native_elf_candidates, resolve_replay_dir};
pub use replay::{execute_soma_replay, replay_one_candidate};
pub use report::{format_soma_replay_report, run_soma_replay_cli};
