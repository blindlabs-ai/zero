//! Constants for `--h2h-soma-replay` whole-crate unmodified `native_elf` discovery and replay.

#![forbid(unsafe_code)]

/// Default external SOMA workspace crates directory.
pub const DEFAULT_SOMA_DIR: &str = "/tmp/soma-audit/crates";

/// Hermetic in-repo fallback crate source directory for CI environments without `/tmp/soma-audit`.
pub const FALLBACK_HERMETIC_DIR: &str = "src/ir";

/// Default maximum number of verified unmodified `native_elf` functions to replay per run.
pub const DEFAULT_MAX_REPLAY_FNS: usize = 8;

/// Deterministic SplitMix64 seed for replay input generation and counterfactual checks.
pub const SOMA_REPLAY_SEED: u64 = 0x50A4_0200_1234_5678;
