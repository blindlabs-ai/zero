// Copyright 2026 BlindLabs
//! Deterministic SOC 2 CC6/CC7/CC8 static & ratchet controls for `zero audit`
//! with canonical `soc2_evidence` SQL emission and loopback SQL endpoint publishing.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::ir::util::sha256_hex;

use super::debt_baseline::{
    DEBT_BASELINE_FILENAME, DebtBaseline, apply_debt_baseline, load_debt_baseline,
};
use super::{LintKind, LintReport, Severity};

pub const MAAT_LINT_MAX_BYTES: usize = 8192;

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    "_archive",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Soc2Status {
    Pass,
    Partial,
    Fail,
}

impl Soc2Status {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Partial => "PARTIAL",
            Self::Fail => "FAIL",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Soc2ControlRow {
    pub control: &'static str,
    pub status: Soc2Status,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Soc2AuditReport {
    pub target: String,
    pub controls: Vec<Soc2ControlRow>,
    pub evidence_sha256: String,
    pub published_rows: usize,
}

impl Soc2AuditReport {
    #[must_use]
    pub fn fail_count(&self) -> usize {
        self.controls
            .iter()
            .filter(|c| c.status == Soc2Status::Fail)
            .count()
    }
}

fn sql_escape_ascii(val: &str) -> String {
    let mut out = String::with_capacity(val.len().min(240));
    for ch in val.chars() {
        if out.len() >= 240 {
            break;
        }
        let c = if (32..=126).contains(&(ch as u32)) {
            ch
        } else {
            ' '
        };
        if c == '\\' {
            out.push(' ');
        } else if c == '\'' {
            if out.len() + 2 > 240 {
                break;
            }
            out.push('\'');
            out.push('\'');
        } else {
            out.push(c);
        }
    }
    out
}

fn json_escape_ascii(val: &str) -> String {
    let mut out = String::with_capacity(val.len());
    for ch in val.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (32..=126).contains(&(c as u32)) => out.push(c),
            _ => out.push(' '),
        }
    }
    out
}

fn walk_source_files(root: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 10 || out.len() >= 4096 {
        return;
    }
    if root.is_file() {
        out.push(root.to_path_buf());
        return;
    }
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    for p in entries {
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if SKIP_DIRS.contains(&name) || name == "tests" || name.starts_with("bazel-") {
                continue;
            }
            walk_source_files(&p, out, depth + 1);
        } else if meta.is_file()
            && let Some(ext) = p.extension().and_then(|s| s.to_str())
            && matches!(ext, "rs" | "rt" | "py" | "js" | "mjs" | "toml" | "json")
        {
            out.push(p);
        }
    }
}

fn scan_hygiene_signals(
    root: &Path,
) -> (usize, usize, usize, BTreeMap<String, usize>) {
    let secret_markers: [&str; 6] = [
        concat!("-----BEGIN ", "PRIVATE KEY-----"),
        concat!("-----BEGIN RSA ", "PRIVATE KEY-----"),
        concat!("-----BEGIN OPENSSH ", "PRIVATE KEY-----"),
        concat!("sk_", "live_"),
        concat!("wh", "sec_"),
        concat!("AIza", "Sy"),
    ];
    let io_uring_markers: [&str; 3] = ["io_uring::", "IoUring::", "io_uring_setup("];

    let mut files = Vec::new();
    walk_source_files(root, &mut files, 0);

    let (mut secret_hits, mut io_uring_hits, mut scanned) = (0, 0, 0);
    let mut py_pass_by_file: BTreeMap<String, usize> = BTreeMap::new();
    for p in &files {
        let Ok(meta) = fs::metadata(p) else {
            continue;
        };
        if meta.len() > 2 * 1024 * 1024 {
            continue;
        }
        let Ok(text) = fs::read_to_string(p) else {
            continue;
        };
        scanned += 1;
        let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
        let is_soc2_self = p
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n == "soc2_gate.rs" || n == "soc2_collector.py");
        if !is_soc2_self {
            for m in secret_markers {
                if text.contains(m) {
                    secret_hits += 1;
                }
            }
            if matches!(ext, "rs" | "rt") {
                for line in text.lines() {
                    let tr = line.trim();
                    if tr.starts_with("//") {
                        continue;
                    }
                    if io_uring_markers.iter().any(|m| tr.contains(m)) {
                        io_uring_hits += 1;
                    }
                }
            }
        }
        if ext == "py" {
            let mut file_pass = 0usize;
            let lines: Vec<&str> = text.lines().collect();
            for (idx, line) in lines.iter().enumerate() {
                let tr = line.trim();
                if tr.starts_with("except") && tr.contains(':') {
                    if tr.ends_with(": pass") || tr.ends_with(":pass") {
                        file_pass += 1;
                    } else if let Some(next) = lines.get(idx + 1)
                        && next.trim() == "pass"
                    {
                        file_pass += 1;
                    }
                }
            }
            if file_pass > 0 {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(p)
                    .to_string_lossy()
                    .replace('\\', "/");
                py_pass_by_file.insert(rel, file_pass);
            }
        }
    }
    (scanned, secret_hits, io_uring_hits, py_pass_by_file)
}

fn check_maat_bundle(bundle: &Path) -> Soc2ControlRow {
    let Ok(bytes) = fs::read(bundle) else {
        return Soc2ControlRow {
            control: "CC8.1_MAAT_LAYOUT_LINT",
            status: Soc2Status::Fail,
            source: format!("missing maat bundle {}", bundle.display()),
        };
    };
    let size_ok = bytes.len() <= MAAT_LINT_MAX_BYTES;
    let ascii_ok = bytes.iter().all(|&b| b <= 127);
    let text = String::from_utf8_lossy(&bytes);
    let forbidden: [&str; 7] = [
        concat!(".", "cl", "amp("),
        concat!("inner", "HTML"),
        concat!("outer", "HTML"),
        concat!("insertAdjacent", "HTML"),
        concat!("document.", "write"),
        concat!("ev", "al("),
        concat!("new ", "Function"),
    ];
    let bad_sinks = forbidden.iter().filter(|tok| text.contains(**tok)).count();
    let digest = sha256_hex(&bytes);
    let ok = size_ok && ascii_ok && bad_sinks == 0;
    Soc2ControlRow {
        control: "CC8.1_MAAT_LAYOUT_LINT",
        status: if ok { Soc2Status::Pass } else { Soc2Status::Fail },
        source: format!(
            "bytes={} max={} ascii={} bad_sinks={} sha256={}",
            bytes.len(),
            MAAT_LINT_MAX_BYTES,
            ascii_ok,
            bad_sinks,
            &digest[..12]
        ),
    }
}

/// Evaluates deterministic SOC 2 CC6/CC7/CC8 controls from `LintReport` and `target_root`.
#[must_use]
pub fn evaluate_soc2_controls(
    report: &LintReport,
    target_root: &Path,
    maat_lint_js: Option<&Path>,
) -> Soc2AuditReport {
    let mut gated = report.clone();
    let baseline_path = target_root.join(DEBT_BASELINE_FILENAME);
    let (baseline_present, baseline_obj, ratchet) = if baseline_path.is_file() {
        match load_debt_baseline(&baseline_path) {
            Ok(b) => {
                let r = apply_debt_baseline(&mut gated, target_root, &b);
                (true, b, r)
            }
            Err(_) => (false, DebtBaseline::default(), Default::default()),
        }
    } else {
        (false, DebtBaseline::default(), Default::default())
    };

    let (scanned, secret_hits, io_uring_hits, py_pass_by_file) = scan_hygiene_signals(target_root);
    let silent_py_obs: usize = py_pass_by_file.values().sum();
    let silent_py_reg: usize = py_pass_by_file
        .iter()
        .map(|(rel, &cnt)| {
            let budget = baseline_obj
                .silent_except_budgets
                .get(rel)
                .copied()
                .unwrap_or(0);
            cnt.saturating_sub(budget)
        })
        .sum();
    let unsafe_errs = gated
        .findings
        .iter()
        .filter(|f| {
            f.severity == Severity::Error
                && matches!(
                    f.kind,
                    LintKind::UnsafeBlock | LintKind::Transmute | LintKind::RawPtrProvenance
                )
        })
        .count();
    let total_errs = gated.error_count();
    let regressions =
        ratchet.regression_panic_calls + ratchet.regression_unsafe_blocks + silent_py_reg;
    let legacy_zero_check = std::env::var_os("HOME")
        .map(PathBuf::from)
        .is_some_and(|h| h.join(".local/bin/zero-check").exists());

    let target_name = target_root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("target")
        .to_string();

    let mut controls = vec![
        Soc2ControlRow {
            control: "CC6.1_ZERO_SECRET_HYGIENE",
            status: if secret_hits == 0 {
                Soc2Status::Pass
            } else {
                Soc2Status::Fail
            },
            source: format!(
                "target={target_name} scanned_files={scanned} secret_hits={secret_hits}"
            ),
        },
        Soc2ControlRow {
            control: "CC6.6_SYSCALL_MEMORY_FENCE",
            status: if io_uring_hits == 0 && unsafe_errs == 0 {
                Soc2Status::Pass
            } else {
                Soc2Status::Fail
            },
            source: format!(
                "target={target_name} io_uring_hits={io_uring_hits} unsafe_errs={unsafe_errs}"
            ),
        },
        Soc2ControlRow {
            control: "CC7.1_AUDIT_ERROR_INTEGRITY",
            status: if total_errs == 0 && silent_py_reg == 0 {
                Soc2Status::Pass
            } else {
                Soc2Status::Fail
            },
            source: format!(
                "target={target_name} audit_errors={total_errs} silent_py_reg={silent_py_reg} silent_py_obs={silent_py_obs}"
            ),
        },
        Soc2ControlRow {
            control: "CC8.1_DEBT_RATCHET_GATE",
            status: if regressions > 0 {
                Soc2Status::Fail
            } else if baseline_present && !legacy_zero_check {
                Soc2Status::Pass
            } else {
                Soc2Status::Partial
            },
            source: format!(
                "target={target_name} baseline={baseline_present} regressions={regressions} legacy_zero_check={legacy_zero_check}"
            ),
        },
    ];

    let auto_maat = if let Some(p) = maat_lint_js {
        Some(p.to_path_buf())
    } else if target_root.join("maat-layout-lint.min.js").is_file() {
        Some(target_root.join("maat-layout-lint.min.js"))
    } else if target_root.join("web/maat-layout-lint.min.js").is_file() {
        Some(target_root.join("web/maat-layout-lint.min.js"))
    } else {
        None
    };
    if let Some(bundle) = auto_maat {
        controls.push(check_maat_bundle(&bundle));
    }

    let mut canon = String::new();
    for c in &controls {
        let _ = writeln!(canon, "{}\t{}\t{}", c.control, c.status.as_str(), c.source);
    }
    let evidence_sha256 = sha256_hex(canon.as_bytes());
    Soc2AuditReport {
        target: target_name,
        controls,
        evidence_sha256,
        published_rows: 0,
    }
}

#[must_use]
pub fn format_soc2_sql(report: &Soc2AuditReport) -> String {
    let mut out = String::new();
    for c in &report.controls {
        let _ = writeln!(
            out,
            "INSERT INTO soc2_evidence (control, status, source) VALUES ('{}', '{}', '{}');",
            sql_escape_ascii(c.control),
            sql_escape_ascii(c.status.as_str()),
            sql_escape_ascii(&c.source)
        );
    }
    out
}

#[must_use]
pub fn format_soc2_json(report: &Soc2AuditReport) -> String {
    let mut out = format!(
        "{{\"schema\":\"blindlabs.zero_soc2.v1\",\"target\":\"{}\",\"evidence_sha256\":\"{}\",\"fail_count\":{},\"published_rows\":{},\"controls\":[",
        json_escape_ascii(&report.target),
        report.evidence_sha256,
        report.fail_count(),
        report.published_rows
    );
    for (idx, c) in report.controls.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"control\":\"{}\",\"status\":\"{}\",\"source\":\"{}\"}}",
            json_escape_ascii(c.control),
            c.status.as_str(),
            json_escape_ascii(&c.source)
        );
    }
    out.push_str("]}");
    out
}

#[must_use]
pub fn format_soc2_text(report: &Soc2AuditReport) -> String {
    let mut out = format!(
        "[ZERO-SOC2] target={} controls={} fail={} published={} sha256={}\n",
        report.target,
        report.controls.len(),
        report.fail_count(),
        report.published_rows,
        &report.evidence_sha256[..16]
    );
    for c in &report.controls {
        let _ = writeln!(out, "  {} {} {}", c.control, c.status.as_str(), c.source);
    }
    out
}

fn parse_loopback_http_addr(base_url: &str) -> Result<String, String> {
    let rest = base_url
        .trim()
        .trim_end_matches('/')
        .strip_prefix("http://")
        .ok_or("publish-soc2 requires http://127.0.0.1:<port> or http://localhost:<port>")?;
    let host_port = rest.split('/').next().unwrap_or("");
    let (host, port_str) = host_port
        .rsplit_once(':')
        .ok_or("publish-soc2 URL missing :<port>")?;
    if host != "127.0.0.1" && host != "localhost" {
        return Err(format!(
            "publish-soc2 refuses non-loopback host `{host}` (use loopback SQL endpoint)"
        ));
    }
    let port: u16 = port_str
        .parse()
        .map_err(|_| format!("invalid port `{port_str}`"))?;
    Ok(format!("127.0.0.1:{port}"))
}

fn resolve_soc2_endpoint_token(explicit: Option<&str>) -> Option<String> {
    if let Some(t) = explicit.filter(|s| !s.trim().is_empty()) {
        return Some(t.trim().to_string());
    }
    if let Ok(t) = std::env::var("ZERO_SOC2_TOKEN")
        && !t.trim().is_empty()
    {
        return Some(t.trim().to_string());
    }
    let home = std::env::var_os("HOME")?;
    let p = PathBuf::from(home).join(".local/share/zero/soc2.token");
    fs::read_to_string(p)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Publishes each `soc2_evidence` row to a loopback SQL endpoint (`POST /api/v1/query`).
pub fn publish_soc2_to_endpoint(
    report: &Soc2AuditReport,
    base_url: &str,
    token: Option<&str>,
) -> Result<usize, String> {
    let addr = parse_loopback_http_addr(base_url)?;
    let tok = resolve_soc2_endpoint_token(token);
    let mut inserted = 0usize;
    for c in &report.controls {
        let sql = format!(
            "INSERT INTO soc2_evidence (control, status, source) VALUES ('{}', '{}', '{}')",
            sql_escape_ascii(c.control),
            sql_escape_ascii(c.status.as_str()),
            sql_escape_ascii(&c.source)
        );
        let mut req = format!(
            "POST /api/v1/query HTTP/1.1\r\nHost: {addr}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n",
            sql.len()
        );
        if let Some(ref t) = tok {
            let _ = write!(req, "Authorization: Bearer {t}\r\n");
        }
        req.push_str("\r\n");
        req.push_str(&sql);

        let mut stream = TcpStream::connect(&addr)
            .map_err(|e| format!("connect {addr}: {e}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("write {addr}: {e}"))?;
        let mut resp = String::new();
        let _ = stream.read_to_string(&mut resp);
        let first_line = resp.lines().next().unwrap_or("");
        if first_line.contains(" 200 ") || first_line.ends_with(" 200") {
            inserted += 1;
        } else {
            return Err(format!("soc2 endpoint query failed ({first_line})"));
        }
    }
    Ok(inserted)
}
