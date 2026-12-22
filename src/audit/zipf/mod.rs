//! Ben Titzer Zipfian narrow-body profiler (`zero-cli --zipf-profile`).
//!
//! 3-tier star-topology module:
//! - `types.rs`: configuration, bucket, tail-latency, and report schemas.
//! - `consts.rs`: default top-K bounds and canonicalization rules.
//! - `ops/{collect,report}.rs`: multi-corpus collection and ASCII renderers.

pub mod consts;
mod ops;
pub mod types;

use std::path::PathBuf;

pub use consts::{DEFAULT_TOP_K, TAIL_TOP_K};
pub use types::{FileTailEntry, ZipfBucket, ZipfConfig, ZipfProfileReport};

/// Narrow-waist entrypoint: profiles one or more paths and returns exact 7-way
/// conservation totals, ranked Zipfian blocker buckets, and spectral-edge tail files.
pub fn run_zipf_profile(paths: &[PathBuf], cfg: &ZipfConfig) -> Result<ZipfProfileReport, String> {
    ops::collect::collect_zipf_profile(paths, cfg)
}
