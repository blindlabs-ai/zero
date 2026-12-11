//! Benchmark isolation, interleaved paired A/B scheduling, and Allan Variance stability helpers.
//!
//! Grounds timing hygiene in exact signal-processing stability (`allan_variance_f64`) and
//! topology-aware non-Core-0 physical core selection (`pick_isolated_bench_core`) with zero
//! changes to the TCB (`+0` TCB LOC).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Default relative Allan deviation ceiling (`2.5%`) for a `Stable` epoch series.
pub const DEFAULT_ALLAN_REL_MAX: f64 = 0.025;

/// Default relative IQR ceiling (`5.0%`) for a `Stable` epoch series.
pub const DEFAULT_IQR_REL_MAX: f64 = 0.05;

/// Selected isolated physical CPU core and its idle SMT sibling (if present).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsolatedCoreChoice {
    pub core: usize,
    pub smt_sibling: Option<usize>,
    pub physical_core_count: usize,
}

/// Fail-closed stability classification of an epoch timing series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpochStability {
    Stable,
    NoisyTurboDrift,
    InsufficientSamples,
}

impl EpochStability {
    /// Stable lowercase tag for JSON and Markdown reports.
    #[must_use]
    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::NoisyTurboDrift => "noisy_drift",
            Self::InsufficientSamples => "insufficient_samples",
        }
    }
}

/// Full stability summary over a sequence of epoch means.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpochStabilityReport {
    pub sample_count: usize,
    pub median: f64,
    pub iqr: f64,
    pub iqr_rel: f64,
    pub allan_variance: f64,
    pub allan_rel_dev: f64,
    pub stability: EpochStability,
}

/// Balanced paired-comparison slot in an interleaved A/B round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerSlot {
    A,
    B,
}

/// Parses a Linux sysfs CPU list (`"11,23"`, `"0-3,8"`, `"16"`) into sorted unique CPU IDs.
fn parse_cpu_list(text: &str) -> Result<Vec<usize>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty cpu sibling list".to_string());
    }
    let mut cpus = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err(format!("malformed cpu list token in '{trimmed}'"));
        }
        if let Some((lo_s, hi_s)) = tok.split_once('-') {
            let lo: usize = lo_s
                .trim()
                .parse()
                .map_err(|_| format!("invalid cpu range start '{lo_s}'"))?;
            let hi: usize = hi_s
                .trim()
                .parse()
                .map_err(|_| format!("invalid cpu range end '{hi_s}'"))?;
            if lo > hi {
                return Err(format!("inverted cpu range '{tok}'"));
            }
            for cpu in lo..=hi {
                cpus.push(cpu);
            }
        } else {
            let cpu: usize = tok.parse().map_err(|_| format!("invalid cpu id '{tok}'"))?;
            cpus.push(cpu);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus)
}

/// Selects the highest-numbered physical core `!= 0` from sysfs `thread_siblings_list` lines.
///
/// Each entry describes one logical CPU's sibling group (e.g. `"0,12"`, `"11,23"`).
/// Returns the primary (lowest-ID) thread of the highest non-Core-0 physical group together
/// with its first SMT sibling so callers can pin benchmarks to `core` while keeping
/// `smt_sibling` idle.
pub fn parse_highest_physical_core(
    siblings_entries: &[&str],
) -> Result<IsolatedCoreChoice, String> {
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for entry in siblings_entries {
        if entry.trim().is_empty() {
            continue;
        }
        let cpus = parse_cpu_list(entry)?;
        let primary = cpus[0];
        groups.entry(primary).or_insert(cpus);
    }
    if groups.is_empty() {
        return Err("no cpu topology entries found".to_string());
    }
    let physical_core_count = groups.len();
    let (&core, threads) = groups
        .iter()
        .rfind(|&(&primary, _)| primary != 0)
        .ok_or_else(|| "no non-Core-0 physical core available in topology".to_string())?;
    let smt_sibling = threads.iter().copied().find(|&id| id != core);
    Ok(IsolatedCoreChoice {
        core,
        smt_sibling,
        physical_core_count,
    })
}

/// Reads Linux `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` and selects
/// the highest-numbered online non-Core-0 physical core.
pub fn pick_isolated_bench_core() -> Result<IsolatedCoreChoice, String> {
    pick_isolated_bench_core_from_sysfs(Path::new("/sys/devices/system/cpu"))
}

/// Sysfs-parameterized helper for `pick_isolated_bench_core`.
pub fn pick_isolated_bench_core_from_sysfs(cpu_root: &Path) -> Result<IsolatedCoreChoice, String> {
    let dir = fs::read_dir(cpu_root)
        .map_err(|e| format!("failed to read {}: {e}", cpu_root.display()))?;
    let mut entries = Vec::new();
    for item in dir {
        let Ok(entry) = item else { continue };
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(suffix) = name_str.strip_prefix("cpu") else {
            continue;
        };
        if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let cpu_dir = entry.path();
        let online_path = cpu_dir.join("online");
        if online_path.exists()
            && let Ok(online_txt) = fs::read_to_string(&online_path)
            && online_txt.trim() == "0"
        {
            continue;
        }
        let sib_path = cpu_dir.join("topology").join("thread_siblings_list");
        if let Ok(sib_txt) = fs::read_to_string(&sib_path) {
            entries.push(sib_txt);
        }
    }
    let refs: Vec<&str> = entries.iter().map(String::as_str).collect();
    parse_highest_physical_core(&refs)
}

fn validate_positive_samples(epoch_means: &[f64]) -> Result<(), String> {
    for (idx, &val) in epoch_means.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            return Err(format!(
                "invalid epoch mean at index {idx}: {val} (must be finite and > 0)"
            ));
        }
    }
    Ok(())
}

fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = if lo + 1 < n { lo + 1 } else { n - 1 };
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Computes median and interquartile range `(median, iqr)` over finite positive `epoch_means`.
pub fn median_and_iqr_f64(epoch_means: &[f64]) -> Result<(f64, f64), String> {
    if epoch_means.is_empty() {
        return Err("empty epoch_means slice".to_string());
    }
    validate_positive_samples(epoch_means)?;
    let mut sorted = epoch_means.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = linear_quantile(&sorted, 0.5);
    let q1 = linear_quantile(&sorted, 0.25);
    let q3 = linear_quantile(&sorted, 0.75);
    Ok((med, q3 - q1))
}

/// Computes exact overlapping-step Allan variance over epoch means:
/// `sigma_A^2 = (1 / (2 * (M - 1))) * sum_{k=0}^{M-2} (y_{k+1} - y_k)^2`.
///
/// Rejects fewer than 2 samples and any NaN, Inf, or non-positive (`<= 0.0`) entry.
pub fn allan_variance_f64(epoch_means: &[f64]) -> Result<f64, String> {
    validate_positive_samples(epoch_means)?;
    let m = epoch_means.len();
    if m < 2 {
        return Err(format!("insufficient samples for Allan variance: {m} < 2"));
    }
    let mut sum_sq = 0.0_f64;
    for k in 0..(m - 1) {
        let diff = epoch_means[k + 1] - epoch_means[k];
        sum_sq += diff * diff;
    }
    Ok(sum_sq / (2.0 * ((m - 1) as f64)))
}

/// Computes relative Allan deviation `sqrt(allan_variance_f64) / median(epoch_means)`.
pub fn allan_deviation_rel(epoch_means: &[f64]) -> Result<f64, String> {
    let var = allan_variance_f64(epoch_means)?;
    let (med, _) = median_and_iqr_f64(epoch_means)?;
    Ok(var.sqrt() / med)
}

/// Classifies an epoch timing series fail-closed as `Stable`, `NoisyTurboDrift`,
/// or `InsufficientSamples`.
///
/// Explicitly rejects NaN, Inf, non-positive epoch means, and invalid thresholds.
pub fn classify_epoch_stability(
    epoch_means: &[f64],
    max_allan_rel: f64,
    max_iqr_rel: f64,
) -> Result<EpochStabilityReport, String> {
    if !max_allan_rel.is_finite() || max_allan_rel <= 0.0 {
        return Err(format!("invalid max_allan_rel threshold: {max_allan_rel}"));
    }
    if !max_iqr_rel.is_finite() || max_iqr_rel <= 0.0 {
        return Err(format!("invalid max_iqr_rel threshold: {max_iqr_rel}"));
    }
    validate_positive_samples(epoch_means)?;
    let m = epoch_means.len();
    if m < 2 {
        let med = if m == 1 { epoch_means[0] } else { 0.0 };
        return Ok(EpochStabilityReport {
            sample_count: m,
            median: med,
            iqr: 0.0,
            iqr_rel: 0.0,
            allan_variance: 0.0,
            allan_rel_dev: 0.0,
            stability: EpochStability::InsufficientSamples,
        });
    }
    let allan_var = allan_variance_f64(epoch_means)?;
    let (med, iqr) = median_and_iqr_f64(epoch_means)?;
    let allan_rel_dev = allan_var.sqrt() / med;
    let iqr_rel = iqr / med;
    let stability = if allan_rel_dev <= max_allan_rel && iqr_rel <= max_iqr_rel {
        EpochStability::Stable
    } else {
        EpochStability::NoisyTurboDrift
    };
    Ok(EpochStabilityReport {
        sample_count: m,
        median: med,
        iqr,
        iqr_rel,
        allan_variance: allan_var,
        allan_rel_dev,
        stability,
    })
}

/// Generates an alternating ABBA / BAAB balanced paired-trial schedule across `rounds`.
///
/// Guarantees exact positional balance (`sum_pos(A) == sum_pos(B)`) and exact precedence
/// balance (`count(A before B) == count(B before A)`), canceling linear thermal/turbo drift.
#[must_use]
pub fn interleaved_ab_order(rounds: usize) -> Vec<PeerSlot> {
    let mut out = Vec::with_capacity(rounds * 4);
    for r in 0..rounds {
        if r % 2 == 0 {
            out.extend_from_slice(&[PeerSlot::A, PeerSlot::B, PeerSlot::B, PeerSlot::A]);
        } else {
            out.extend_from_slice(&[PeerSlot::B, PeerSlot::A, PeerSlot::A, PeerSlot::B]);
        }
    }
    out
}

/// Generates a mirror-balanced K-peer interleaved schedule (`0..K-1, K-1..0` alternating
/// with `K-1..0, 0..K-1` on odd rounds) so linear thermal drift cancels across all K peers.
#[must_use]
pub fn interleaved_k_way_order(peers: usize, rounds: usize) -> Vec<usize> {
    if peers == 0 || rounds == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(rounds * peers * 2);
    for r in 0..rounds {
        if r % 2 == 0 {
            for p in 0..peers {
                out.push(p);
            }
            for p in (0..peers).rev() {
                out.push(p);
            }
        } else {
            for p in (0..peers).rev() {
                out.push(p);
            }
            for p in 0..peers {
                out.push(p);
            }
        }
    }
    out
}
