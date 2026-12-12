//! Direct whole-crate unmodified SOMA `native_elf` replay harness (`--h2h-soma-replay`).

#![forbid(unsafe_code)]

pub mod consts;
pub mod ops;
pub mod types;

pub use consts::{
    DEFAULT_MAX_REPLAY_FNS, DEFAULT_SOMA_DIR, FALLBACK_HERMETIC_DIR, SOMA_REPLAY_SEED,
};
pub use ops::{
    count_inner_loop_cond_branches, discover_native_elf_candidates, execute_soma_replay,
    format_soma_replay_report, replay_one_candidate, resolve_replay_dir, run_soma_replay_cli,
};
pub use types::{SomaReplayCandidate, SomaReplayReport, SomaReplayRow};
