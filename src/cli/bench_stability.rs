//! Benchmark isolation, interleaved paired A/B scheduling, and Allan/Hadamard stability helpers.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::{fmt, fs};
type Se = StabilityError;

pub const DEFAULT_ALLAN_REL_MAX: f64 = 0.025;
pub const DEFAULT_IQR_REL_MAX: f64 = 0.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsolatedCoreChoice {
    pub core: usize,
    pub smt_sibling: Option<usize>,
    pub physical_core_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpochStability {
    Stable,
    NoisyTurboDrift,
    InsufficientSamples,
}

impl EpochStability {
    #[must_use]
    pub const fn as_tag(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::NoisyTurboDrift => "noisy_drift",
            Self::InsufficientSamples => "insufficient_samples",
        }
    }
}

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

/// Fail-closed error for paired stability and static uOps checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StabilityError {
    EmptyInput,
    InsufficientSamples(usize),
    LengthMismatch(usize, usize),
    InvalidSample(usize),
    InvalidThreshold,
    EmptyDisassembly,
    SymbolNotFound(String),
    DisasmExec(String),
}
impl fmt::Display for StabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for StabilityError {}

/// Dual-ruler paired stability summary keeping raw Allan alongside ratio metrics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedStabilityReport {
    pub sample_count: usize,
    pub allan_rel_dev: f64,
    pub raw_stability: EpochStability,
    pub ratio_median: f64,
    pub ratio_iqr_rel: f64,
    pub ratio_allan_rel_dev: f64,
    pub ratio_robust_rel_dev: f64,
    pub stability: EpochStability,
}

/// Deterministic 0.0000-variance static x86-64 disassembly summary for one symbol.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StaticUopsSummary {
    pub symbol: String,
    pub insn_count: usize,
    pub push_count: usize,
    pub pop_count: usize,
    pub vzeroupper_count: usize,
    pub got_indirect_count: usize,
    pub byte_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeerSlot {
    A,
    B,
}

fn parse_cpu_list(text: &str) -> Result<Vec<usize>, String> {
    let t = text.trim();
    if t.is_empty() {
        return Err("empty cpu list".into());
    }
    let p = |s: &str| s.trim().parse::<usize>().map_err(|_| "bad cpu".to_string());
    let mut cpus = Vec::new();
    for tok in t.split(',').map(str::trim) {
        if tok.is_empty() {
            return Err("empty cpu token".into());
        }
        if let Some((a, b)) = tok.split_once('-') {
            let (lo, hi) = (p(a)?, p(b)?);
            if lo > hi {
                return Err("inverted cpu range".into());
            }
            cpus.extend(lo..=hi);
        } else {
            cpus.push(p(tok)?);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    Ok(cpus)
}

/// Selects the highest-numbered physical core `!= 0` from sysfs `thread_siblings_list` lines.
pub fn parse_highest_physical_core(siblings: &[&str]) -> Result<IsolatedCoreChoice, String> {
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for entry in siblings.iter().filter(|e| !e.trim().is_empty()) {
        let cpus = parse_cpu_list(entry)?;
        groups.entry(cpus[0]).or_insert(cpus);
    }
    let (&core, threads) = groups
        .iter()
        .rfind(|&(&p, _)| p != 0)
        .ok_or_else(|| "no non-Core-0 physical core".to_string())?;
    Ok(IsolatedCoreChoice {
        core,
        smt_sibling: threads.iter().copied().find(|&id| id != core),
        physical_core_count: groups.len(),
    })
}

/// Reads Linux sysfs and selects the highest-numbered online non-Core-0 physical core.
pub fn pick_isolated_bench_core() -> Result<IsolatedCoreChoice, String> {
    pick_isolated_bench_core_from_sysfs(Path::new("/sys/devices/system/cpu"))
}

/// Sysfs-parameterized helper for `pick_isolated_bench_core`.
pub fn pick_isolated_bench_core_from_sysfs(cpu_root: &Path) -> Result<IsolatedCoreChoice, String> {
    let mut entries = Vec::new();
    for e in fs::read_dir(cpu_root)
        .map_err(|err| err.to_string())?
        .flatten()
    {
        let n = e.file_name();
        let Some(suf) = n.to_str().and_then(|s| s.strip_prefix("cpu")) else {
            continue;
        };
        if suf.is_empty() || !suf.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let d = e.path();
        if fs::read_to_string(d.join("online")).is_ok_and(|s| s.trim() == "0") {
            continue;
        }
        if let Ok(sib) = fs::read_to_string(d.join("topology/thread_siblings_list")) {
            entries.push(sib);
        }
    }
    let refs: Vec<&str> = entries.iter().map(String::as_str).collect();
    parse_highest_physical_core(&refs)
}

fn bad_thr(t: f64) -> bool {
    !t.is_finite() || t <= 0.0
}

fn validate_samples(xs: &[f64]) -> Result<(), StabilityError> {
    for (i, &v) in xs.iter().enumerate() {
        if bad_thr(v) {
            return Err(Se::InvalidSample(i));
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
    let hi = (lo + 1).min(n - 1);
    sorted[lo] + (pos - (lo as f64)) * (sorted[hi] - sorted[lo])
}

fn median_sorted(xs: &mut [f64]) -> f64 {
    xs.sort_by(f64::total_cmp);
    linear_quantile(xs, 0.5)
}

/// Computes `(median, iqr)` over finite positive `epoch_means`.
pub fn median_and_iqr_f64(xs: &[f64]) -> Result<(f64, f64), String> {
    if xs.is_empty() {
        return Err("empty slice".into());
    }
    validate_samples(xs).map_err(|e| e.to_string())?;
    let mut s = xs.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |p| linear_quantile(&s, p);
    Ok((q(0.5), q(0.75) - q(0.25)))
}

/// Computes exact overlapping-step Allan variance over epoch means.
pub fn allan_variance_f64(xs: &[f64]) -> Result<f64, String> {
    validate_samples(xs).map_err(|e| e.to_string())?;
    let m = xs.len();
    if m < 2 {
        return Err("samples < 2".into());
    }
    let ss: f64 = xs.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    Ok(ss / (2.0 * ((m - 1) as f64)))
}

/// Computes relative Allan deviation `sqrt(allan_variance_f64) / median(epoch_means)`.
pub fn allan_deviation_rel(xs: &[f64]) -> Result<f64, String> {
    Ok(allan_variance_f64(xs)?.sqrt() / median_and_iqr_f64(xs)?.0)
}

/// Classifies an epoch timing series fail-closed.
pub fn classify_epoch_stability(
    xs: &[f64],
    max_allan_rel: f64,
    max_iqr_rel: f64,
) -> Result<EpochStabilityReport, String> {
    use EpochStability::{InsufficientSamples, NoisyTurboDrift, Stable};
    if bad_thr(max_allan_rel) || bad_thr(max_iqr_rel) {
        return Err("invalid threshold".into());
    }
    validate_samples(xs).map_err(|e| e.to_string())?;
    let m = xs.len();
    if m < 2 {
        return Ok(EpochStabilityReport {
            sample_count: m,
            median: if m == 1 { xs[0] } else { 0.0 },
            iqr: 0.0,
            iqr_rel: 0.0,
            allan_variance: 0.0,
            allan_rel_dev: 0.0,
            stability: InsufficientSamples,
        });
    }
    let allan_variance = allan_variance_f64(xs)?;
    let (median, iqr) = median_and_iqr_f64(xs)?;
    let (allan_rel_dev, iqr_rel) = (allan_variance.sqrt() / median, iqr / median);
    let stability = if allan_rel_dev <= max_allan_rel && iqr_rel <= max_iqr_rel {
        Stable
    } else {
        NoisyTurboDrift
    };
    Ok(EpochStabilityReport {
        sample_count: m,
        median,
        iqr,
        iqr_rel,
        allan_variance,
        allan_rel_dev,
        stability,
    })
}

/// Generates an alternating ABBA / BAAB balanced paired-trial schedule across `rounds`.
#[must_use]
pub fn interleaved_ab_order(rounds: usize) -> Vec<PeerSlot> {
    (0..rounds)
        .flat_map(|r| {
            if r % 2 == 0 {
                [PeerSlot::A, PeerSlot::B, PeerSlot::B, PeerSlot::A]
            } else {
                [PeerSlot::B, PeerSlot::A, PeerSlot::A, PeerSlot::B]
            }
        })
        .collect()
}

/// Generates a mirror-balanced K-peer interleaved schedule across `rounds`.
#[must_use]
pub fn interleaved_k_way_order(peers: usize, rounds: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(rounds.saturating_mul(peers).saturating_mul(2));
    for r in 0..rounds {
        if r % 2 == 0 {
            out.extend((0..peers).chain((0..peers).rev()));
        } else {
            out.extend((0..peers).rev().chain(0..peers));
        }
    }
    out
}

/// Computes element-wise paired speedup ratios `r_k = base_k / candidate_k`.
pub fn paired_ratios_f64(base: &[f64], candidate: &[f64]) -> Result<Vec<f64>, StabilityError> {
    use StabilityError::{EmptyInput, InvalidSample, LengthMismatch};
    if base.len() != candidate.len() {
        return Err(LengthMismatch(base.len(), candidate.len()));
    }
    if base.is_empty() {
        return Err(EmptyInput);
    }
    validate_samples(base)?;
    validate_samples(candidate)?;
    base.iter()
        .zip(candidate)
        .enumerate()
        .map(|(i, (&b, &c))| {
            let r = b / c;
            (r.is_finite() && r > 0.0)
                .then_some(r)
                .ok_or(InvalidSample(i))
        })
        .collect()
}

/// Robust Hadamard second-difference estimator `median(|y_{k+2}-2*y_{k+1}+y_k|) / (sqrt(6)*median(y))`.
pub fn hadamard_median_rel_dev_f64(samples: &[f64]) -> Result<f64, StabilityError> {
    if samples.is_empty() {
        return Err(Se::EmptyInput);
    }
    validate_samples(samples)?;
    if samples.len() < 3 {
        return Err(Se::InsufficientSamples(samples.len()));
    }
    let mut diffs: Vec<f64> = samples
        .windows(3)
        .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
        .collect();
    let mut vals = samples.to_vec();
    Ok(median_sorted(&mut diffs) / (6.0_f64.sqrt() * median_sorted(&mut vals)))
}

/// Classifies paired A/B epoch stability while preserving raw single-stream `allan_rel_dev`.
pub fn classify_paired_ratio_stability(
    base: &[f64],
    cand: &[f64],
    max_rel: f64,
) -> Result<PairedStabilityReport, StabilityError> {
    use EpochStability::{InsufficientSamples, NoisyTurboDrift, Stable};
    if bad_thr(max_rel) {
        return Err(Se::InvalidThreshold);
    }
    let ratios = paired_ratios_f64(base, cand)?;
    let max_iqr = max_rel * 2.0;
    let cls = |xs| classify_epoch_stability(xs, max_rel, max_iqr).map_err(|_| Se::InvalidThreshold);
    let (raw_b, raw_c, r_rep) = (cls(base)?, cls(cand)?, cls(&ratios)?);
    let raw_stability = if raw_b.stability == NoisyTurboDrift || raw_c.stability == NoisyTurboDrift
    {
        NoisyTurboDrift
    } else {
        raw_b.stability
    };
    let (ratio_robust_rel_dev, stability) = if ratios.len() < 3 {
        (0.0, InsufficientSamples)
    } else {
        let rob = hadamard_median_rel_dev_f64(&ratios)?;
        let st = if rob <= max_rel && r_rep.iqr_rel <= max_iqr {
            Stable
        } else {
            NoisyTurboDrift
        };
        (rob, st)
    };
    Ok(PairedStabilityReport {
        sample_count: base.len(),
        allan_rel_dev: raw_b.allan_rel_dev.max(raw_c.allan_rel_dev),
        raw_stability,
        ratio_median: r_rep.median,
        ratio_iqr_rel: r_rep.iqr_rel,
        ratio_allan_rel_dev: r_rep.allan_rel_dev,
        ratio_robust_rel_dev,
        stability,
    })
}

fn is_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_sym_hdr(line: &str) -> Option<&str> {
    let t = line.trim();
    let lt = t.strip_suffix(">:")?.rfind('<')?;
    is_hex(t[..lt].trim()).then_some(&t[lt + 1..t.len() - 2])
}

fn parse_insn_line(line: &str, cur: &mut StaticUopsSummary) {
    let Some((addr, after)) = line.trim().split_once(':') else {
        return;
    };
    let a = addr.trim();
    if !is_hex(a.strip_prefix("0x").unwrap_or(a)) {
        return;
    }
    let (body, cmt) = after.split_once('#').unwrap_or((after, ""));
    let toks: Vec<&str> = body.split_whitespace().collect();
    let nh = toks
        .iter()
        .take_while(|w| w.len() == 2 && is_hex(w))
        .count();
    let (raw, insn) = if nh > 0 && nh < toks.len() {
        (&toks[..nh], &toks[nh..])
    } else {
        (&[][..], &toks[..])
    };
    let Some(mnem) = insn.first().map(|m| m.to_ascii_lowercase()) else {
        return;
    };
    if mnem == "int3" {
        return;
    }
    cur.byte_len += raw.len();
    cur.insn_count += 1;
    match mnem.as_str() {
        "push" | "pushq" => cur.push_count += 1,
        "pop" | "popq" => cur.pop_count += 1,
        "vzeroupper" => cur.vzeroupper_count += 1,
        _ => {}
    }
    let got_op =
        raw.len() >= 2 && raw[0].eq_ignore_ascii_case("ff") && matches!(raw[1], "25" | "15");
    let br = matches!(mnem.as_str(), "jmp" | "jmpq" | "call" | "callq");
    let rest_l = insn.join(" ").to_ascii_lowercase();
    let rip = rest_l.contains("qword ptr [rip")
        || rest_l.contains("*(%rip)")
        || rest_l.contains("@got")
        || cmt.to_ascii_lowercase().contains("_global_offset_table_");
    if got_op || (br && rip) {
        cur.got_indirect_count += 1;
    }
}

fn new_uops(sym: &str) -> StaticUopsSummary {
    StaticUopsSummary {
        symbol: sym.into(),
        ..Default::default()
    }
}

/// Parses `objdump -d` output for all symbol headers matching `symbol_substr`.
pub fn parse_objdump_symbol_uops(
    disasm: &str,
    symbol_substr: &str,
) -> Result<Vec<StaticUopsSummary>, StabilityError> {
    if disasm.trim().is_empty() {
        return Err(Se::EmptyDisassembly);
    }
    let (mut out, mut cur) = (Vec::new(), None::<StaticUopsSummary>);
    for line in disasm.lines() {
        if let Some(sym) = parse_sym_hdr(line) {
            out.extend(cur.take());
            if symbol_substr.is_empty() || sym.contains(symbol_substr) {
                cur = Some(new_uops(sym));
            }
        } else if let Some(ref mut c) = cur {
            parse_insn_line(line, c);
        }
    }
    out.extend(cur);
    if out.is_empty() {
        Err(Se::SymbolNotFound(symbol_substr.into()))
    } else {
        Ok(out)
    }
}

/// Summarizes a single `objdump -d` symbol or bare instruction snippet deterministically.
pub fn summarize_objdump_uops(disasm: &str) -> Result<StaticUopsSummary, StabilityError> {
    if let Ok(mut syms) = parse_objdump_symbol_uops(disasm, "") {
        return Ok(syms.swap_remove(0));
    }
    if disasm.trim().is_empty() {
        return Err(Se::EmptyDisassembly);
    }
    let mut cur = new_uops("<snippet>");
    disasm.lines().for_each(|l| parse_insn_line(l, &mut cur));
    (cur.insn_count > 0)
        .then_some(cur)
        .ok_or(Se::EmptyDisassembly)
}

/// Disassembles `bin_path` with `objdump -d -M intel` and counts static uOps per matching symbol.
pub fn measure_binary_static_uops(
    bin_path: &Path,
    symbol_substr: &str,
) -> Result<Vec<StaticUopsSummary>, StabilityError> {
    let out = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(bin_path)
        .output()
        .map_err(|e| Se::DisasmExec(e.to_string()))?;
    if !out.status.success() {
        return Err(Se::DisasmExec(
            String::from_utf8_lossy(&out.stderr).trim().into(),
        ));
    }
    parse_objdump_symbol_uops(&String::from_utf8_lossy(&out.stdout), symbol_substr)
}
