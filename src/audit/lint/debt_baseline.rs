//! Unified `debt_baseline.tsv` ratchet for `zero audit` (`PanicCall` + `UnsafeBlock`).
//!
//! Mirrors `zero-check`'s exact SSOT TSV schema (`rel_path\tkind\tmax_count`,
//! `kind in {"PanicCall", "UnsafeBlock", "SilentExceptPass"}`) so `zero audit`,
//! `zero-check`, and `paas_gate.sh` enforce one identical zero-regression law.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use super::{LintKind, LintReport, Severity};

pub const DEBT_BASELINE_FILENAME: &str = "debt_baseline.tsv";

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DebtBaseline {
    pub panic_budgets: BTreeMap<String, usize>,
    pub unsafe_budgets: BTreeMap<String, usize>,
    pub silent_except_budgets: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DebtRatchetReport {
    pub grandfathered_panic_calls: usize,
    pub regression_panic_calls: usize,
    pub grandfathered_unsafe_blocks: usize,
    pub regression_unsafe_blocks: usize,
    pub ratchet_improvement: usize,
}

fn normalize_rel_path(root: &Path, file: &str) -> String {
    let p = Path::new(file);
    let rel = p.strip_prefix(root).unwrap_or(p);
    let mut s = rel.to_string_lossy().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_string();
    }
    s
}

pub fn parse_debt_baseline(text: &str) -> Result<DebtBaseline, String> {
    if !text.is_ascii() {
        return Err("debt_baseline.tsv must be 7-bit ASCII".to_string());
    }
    let mut panic_budgets = BTreeMap::new();
    let mut unsafe_budgets = BTreeMap::new();
    let mut silent_except_budgets = BTreeMap::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line == "rel_path\tkind\tmax_count" {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 3 {
            return Err(format!(
                "debt_baseline.tsv line {}: expected 3 TSV columns",
                idx + 1
            ));
        }
        let rel = cols[0].trim().replace('\\', "/");
        let kind = cols[1].trim();
        let max_count = cols[2].trim().parse::<usize>().map_err(|_| {
            format!(
                "debt_baseline.tsv line {}: invalid max_count '{}'",
                idx + 1,
                cols[2]
            )
        })?;
        if rel.is_empty() || rel.starts_with('/') || rel.contains("..") {
            return Err(format!(
                "debt_baseline.tsv line {}: invalid rel_path '{}'",
                idx + 1,
                rel
            ));
        }
        match kind {
            "PanicCall" => {
                panic_budgets.insert(rel, max_count);
            }
            "UnsafeBlock" => {
                unsafe_budgets.insert(rel, max_count);
            }
            "SilentExceptPass" => {
                silent_except_budgets.insert(rel, max_count);
            }
            _ => {
                return Err(format!(
                    "debt_baseline.tsv line {}: unsupported debt kind '{}'",
                    idx + 1,
                    kind
                ));
            }
        }
    }
    Ok(DebtBaseline {
        panic_budgets,
        unsafe_budgets,
        silent_except_budgets,
    })
}

pub fn load_debt_baseline(path: &Path) -> Result<DebtBaseline, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_debt_baseline(&text)
}

/// Format observed `PanicCall` and `UnsafeBlock` counts in `report` as canonical 7-bit ASCII
/// `debt_baseline.tsv` rows (`rel_path\tkind\tmax_count`), sorted deterministically.
#[must_use]
pub fn format_debt_baseline_tsv(report: &LintReport, root: &Path) -> String {
    let mut counts: BTreeMap<(String, &'static str), usize> = BTreeMap::new();
    for f in &report.findings {
        let kind = match f.kind {
            LintKind::PanicCall => "PanicCall",
            LintKind::UnsafeBlock => "UnsafeBlock",
            _ => continue,
        };
        let rel = normalize_rel_path(root, &f.file);
        *counts.entry((rel, kind)).or_insert(0) += 1;
    }
    let mut out = String::from("rel_path\tkind\tmax_count\n");
    for ((rel, kind), cnt) in counts {
        out.push_str(&rel);
        out.push('\t');
        out.push_str(kind);
        out.push('\t');
        out.push_str(&cnt.to_string());
        out.push('\n');
    }
    out
}

/// Emit canonical 7-bit ASCII `debt_baseline.tsv` rows to `out_path`, returning the row count.
pub fn emit_debt_baseline_tsv(
    report: &LintReport,
    root: &Path,
    out_path: &Path,
) -> Result<usize, String> {
    let tsv = format_debt_baseline_tsv(report, root);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    fs::write(out_path, tsv.as_bytes())
        .map_err(|e| format!("write {}: {e}", out_path.display()))?;
    Ok(tsv.lines().count().saturating_sub(1))
}

pub fn apply_debt_baseline(
    report: &mut LintReport,
    root: &Path,
    baseline: &DebtBaseline,
) -> DebtRatchetReport {
    let mut seen_panic: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen_unsafe: BTreeMap<String, usize> = BTreeMap::new();
    let mut ratchet = DebtRatchetReport::default();
    for f in &mut report.findings {
        match f.kind {
            LintKind::PanicCall => {
                let rel = normalize_rel_path(root, &f.file);
                let budget = baseline.panic_budgets.get(&rel).copied().unwrap_or(0);
                let c = seen_panic.entry(rel).or_insert(0);
                if *c < budget {
                    f.severity = Severity::Warning;
                    ratchet.grandfathered_panic_calls += 1;
                } else {
                    f.severity = Severity::Error;
                    ratchet.regression_panic_calls += 1;
                }
                *c += 1;
            }
            LintKind::UnsafeBlock => {
                let rel = normalize_rel_path(root, &f.file);
                let budget = baseline.unsafe_budgets.get(&rel).copied().unwrap_or(0);
                let c = seen_unsafe.entry(rel).or_insert(0);
                if *c < budget {
                    f.severity = Severity::Warning;
                    ratchet.grandfathered_unsafe_blocks += 1;
                } else {
                    f.severity = Severity::Error;
                    ratchet.regression_unsafe_blocks += 1;
                }
                *c += 1;
            }
            _ => {}
        }
    }
    for (rel, &budget) in &baseline.panic_budgets {
        let obs = seen_panic.get(rel).copied().unwrap_or(0);
        if obs < budget {
            ratchet.ratchet_improvement += budget - obs;
        }
    }
    for (rel, &budget) in &baseline.unsafe_budgets {
        let obs = seen_unsafe.get(rel).copied().unwrap_or(0);
        if obs < budget {
            ratchet.ratchet_improvement += budget - obs;
        }
    }
    ratchet
}

pub fn apply_auto_debt_baseline(
    report: &mut LintReport,
    dir: &Path,
) -> Result<Option<DebtRatchetReport>, String> {
    if !dir.is_dir() {
        return Ok(None);
    }
    let found = if dir.join(DEBT_BASELINE_FILENAME).is_file() {
        Some((dir.to_path_buf(), dir.join(DEBT_BASELINE_FILENAME)))
    } else if dir.file_name().and_then(|n| n.to_str()) == Some("src") {
        dir.parent()
            .map(|p| (p.to_path_buf(), p.join(DEBT_BASELINE_FILENAME)))
            .filter(|(_, bl)| bl.is_file())
    } else {
        None
    };
    if let Some((bl_root, bl_path)) = found {
        let baseline = load_debt_baseline(&bl_path)?;
        return Ok(Some(apply_debt_baseline(report, &bl_root, &baseline)));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::lint::{scan_rust_source_with_opts, LintOptions};

    #[test]
    fn zero_audit_panic_and_unsafe_ratchet_counterfactual() {
        let src_ok = "pub fn f(x: Option<i64>) -> i64 { unsafe { x.unwrap() } }\n";
        let src_reg = "pub fn f(x: Option<i64>) -> i64 { unsafe { x.unwrap() + x.expect(\"r\") } }\n";
        let unbaselined = scan_rust_source_with_opts("root/src/lib.rs", src_ok, LintOptions::default());
        assert_eq!(unbaselined.error_count(), 2);

        let bl = parse_debt_baseline(
            "rel_path\tkind\tmax_count\n\
             app.py\tSilentExceptPass\t3\n\
             src/lib.rs\tPanicCall\t1\n\
             src/lib.rs\tUnsafeBlock\t1\n",
        )
        .expect("parse valid debt baseline");
        let mut r_ok = scan_rust_source_with_opts("root/src/lib.rs", src_ok, LintOptions::default());
        let rep_ok = apply_debt_baseline(&mut r_ok, Path::new("root"), &bl);
        assert_eq!(rep_ok.grandfathered_panic_calls, 1);
        assert_eq!(rep_ok.grandfathered_unsafe_blocks, 1);
        assert_eq!(r_ok.error_count(), 0);

        let mut r_reg = scan_rust_source_with_opts("root/src/lib.rs", src_reg, LintOptions::default());
        let rep_reg = apply_debt_baseline(&mut r_reg, Path::new("root"), &bl);
        assert_eq!(rep_reg.regression_panic_calls, 1);
        assert_eq!(r_reg.error_count(), 1);
        assert_ne!(r_ok.error_count(), r_reg.error_count());

        // Roundtrip emission & counterfactual distinctness for --emit-debt-baseline.
        let tsv_ok = format_debt_baseline_tsv(&r_ok, Path::new("root"));
        let tsv_reg = format_debt_baseline_tsv(&r_reg, Path::new("root"));
        assert!(tsv_ok.is_ascii());
        assert_ne!(tsv_ok, tsv_reg);
        let parsed_ok = parse_debt_baseline(&tsv_ok).expect("parse emitted baseline");
        assert_eq!(parsed_ok.panic_budgets.get("src/lib.rs"), Some(&1));
        assert_eq!(parsed_ok.unsafe_budgets.get("src/lib.rs"), Some(&1));
    }
}
