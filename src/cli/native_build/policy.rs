// Copyright 2026 BlindLabs
//! Unified `NativePolicy` quotient and universal CLI flag helpers across all `zero` commands.

#![forbid(unsafe_code)]

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use super::plan::ProfileSettings;
use super::trim_meta::Rustc1101Caps;
use crate::cli::audit_fmt::OutputFormat;
use crate::cli::bench_h2h::H2hFormat;
use crate::cli::parse_u64_seed_str;
use crate::cli::spill_audit::{audit_crate_binary, enforce_zero_spills};

/// Unified execution policy shared across `build`, `run`, `test`, `compile`, `verify`,
/// `audit`, `--catalyze`, `--perf`, and `cargo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativePolicy {
    pub release: bool,
    pub portable: bool,
    pub native_cpu: bool,
    pub native_nd: bool,
    pub trim_paths: bool,
    pub embed_metadata_no: bool,
    pub audit_spills: bool,
    pub strict_spills: bool,
    pub lto_thin: bool,
    pub codegen_units: Option<u32>,
}

impl Default for NativePolicy {
    fn default() -> Self {
        Self::for_release(true)
    }
}

impl NativePolicy {
    /// Constructs the canonical policy for a release or dev invocation.
    #[must_use]
    pub const fn for_release(release: bool) -> Self {
        Self {
            release,
            portable: false,
            native_cpu: release,
            native_nd: true,
            trim_paths: true,
            embed_metadata_no: false,
            audit_spills: false,
            strict_spills: false,
            lto_thin: release,
            codegen_units: if release { Some(1) } else { None },
        }
    }

    /// Recomputes derived codegen flags from `(release, portable)`.
    #[must_use]
    pub const fn finalize(mut self) -> Self {
        let opt_native = self.release && !self.portable;
        self.native_cpu = opt_native;
        self.lto_thin = opt_native;
        self.codegen_units = if opt_native { Some(1) } else { None };
        self
    }

    /// Applies probed Rust 1.101.0+ capabilities onto this policy.
    #[must_use]
    pub const fn with_rustc_caps(mut self, caps: &Rustc1101Caps) -> Self {
        self.embed_metadata_no = caps.embed_metadata_no;
        self
    }

    /// Parses universal native flags from `args` (stopping at `--`), commuting cleanly
    /// with every `zero` subcommand regardless of flag order.
    ///
    /// Recognized universal flags:
    /// - `--native-nd`: explicit idempotent confirmation alias (default `true` everywhere).
    /// - `--trim-paths` / `--no-trim-paths`: enables (default `true`) or disables canonical path remapping.
    /// - `--portable`: disables host-specific `native_cpu`, `lto=thin`, and `codegen-units=1`.
    /// - `--audit-spills`: fails closed when hot-loop `rsp_mem > 0`.
    /// - `--strict-spills`: implies `--audit-spills` and audits all user functions when unannotated.
    /// - `--release` / `-r` / `--dev` / `--debug`: selects release vs dev profile.
    pub fn parse_universal_flags(args: &[String]) -> Result<(Vec<String>, Self), String> {
        let sub = args.get(1).map(String::as_str);
        let keep_profile_flags = matches!(sub, Some("cargo" | "build" | "run" | "test"));
        let mut policy = Self::for_release(true);
        let mut cleaned = Vec::with_capacity(args.len());
        if let Some(prog) = args.first() {
            cleaned.push(prog.clone());
        }
        let mut i = 1usize;
        while i < args.len() {
            let a = args[i].as_str();
            if a == "--" {
                cleaned.extend(args[i..].iter().cloned());
                break;
            }
            match a {
                "--native-nd" => policy.native_nd = true,
                "--trim-paths" => policy.trim_paths = true,
                "--no-trim-paths" => policy.trim_paths = false,
                "--portable" => policy.portable = true,
                "--audit-spills" => policy.audit_spills = true,
                "--strict-spills" => {
                    policy.audit_spills = true;
                    policy.strict_spills = true;
                }
                "--release" | "-r" => {
                    policy.release = true;
                    if keep_profile_flags {
                        cleaned.push(args[i].clone());
                    }
                }
                "--dev" | "--debug" => {
                    policy.release = false;
                    if keep_profile_flags {
                        cleaned.push(args[i].clone());
                    }
                }
                _ => cleaned.push(args[i].clone()),
            }
            i += 1;
        }
        Ok((cleaned, policy.finalize()))
    }

    /// Resolves `-C target-cpu=...` honoring `--portable` and `ZERO_TARGET_CPU`.
    #[must_use]
    pub fn resolve_target_cpu(&self) -> Option<String> {
        if !self.native_cpu {
            return None;
        }
        if let Ok(raw) = env::var("ZERO_TARGET_CPU") {
            let t = raw.trim();
            if t.is_empty()
                || t.eq_ignore_ascii_case("portable")
                || t.eq_ignore_ascii_case("generic")
            {
                return None;
            }
            return Some(t.to_owned());
        }
        Some("native".to_owned())
    }

    /// Returns the effective native codegen flags emitted for `crate_type` under `prof`.
    #[must_use]
    pub fn effective_rustc_flags(&self, crate_type: &str, prof: &ProfileSettings) -> Vec<String> {
        let mut out = Vec::new();
        if !self.native_cpu {
            return out;
        }
        let explicit_lto_off = matches!(prof.lto.as_deref(), Some("false" | "off" | "none"));
        if let Some(cgu) = prof.codegen_units.or(self.codegen_units) {
            out.push("-C".to_owned());
            out.push(format!("codegen-units={cgu}"));
        }
        if crate_type == "bin" && !explicit_lto_off && self.lto_thin && prof.lto.is_none() {
            out.push("-C".to_owned());
            out.push("lto=thin".to_owned());
        }
        if let Some(cpu) = self.resolve_target_cpu() {
            out.push("-C".to_owned());
            out.push(format!("target-cpu={cpu}"));
        }
        out
    }

    /// Formats a deterministic one-line policy tag for build cache isolation.
    #[must_use]
    pub fn cache_tag(&self, target_cpu: Option<&str>, prof: &ProfileSettings) -> String {
        let cpu = target_cpu.unwrap_or("portable");
        let explicit_lto_off = matches!(prof.lto.as_deref(), Some("false" | "off" | "none"));
        let lto = if self.native_cpu && !explicit_lto_off {
            prof.lto.as_deref().unwrap_or("thin")
        } else {
            prof.lto.as_deref().unwrap_or("off")
        };
        let cgu = if self.native_cpu {
            prof.codegen_units.or(self.codegen_units).unwrap_or(1)
        } else {
            prof.codegen_units.unwrap_or(0)
        };
        let trim = u8::from(self.trim_paths);
        let emeta = u8::from(self.embed_metadata_no);
        format!("cpu={cpu}:lto={lto}:cgu={cgu}:trim={trim}:emeta={emeta}")
    }

    /// Audits compiled ELF binaries according to this policy and prints telemetry to `stderr`.
    pub fn audit_built_binaries(
        &self,
        binaries: &[PathBuf],
        crate_dirs: &[PathBuf],
    ) -> Result<(), String> {
        let emit_default = self.release;
        if !self.audit_spills && !emit_default {
            return Ok(());
        }
        for bin in binaries {
            if !bin.is_file() {
                continue;
            }
            let report = audit_crate_binary(bin, crate_dirs, self.strict_spills);
            match report {
                Ok(rep) => {
                    if self.audit_spills || rep.total_insns > 0 {
                        eprintln!("{}", rep.format_summary());
                    }
                    if self.audit_spills {
                        enforce_zero_spills(&rep)?;
                    }
                }
                Err(e) if self.audit_spills => return Err(e),
                Err(_) => {}
            }
        }
        Ok(())
    }
}

/// Shared cursor for legacy CLI argument parsing.
pub(crate) struct ArgCur<'a>(pub &'a [String], pub usize);

impl<'a> ArgCur<'a> {
    pub(crate) fn cur(&self) -> Option<&'a str> {
        self.0.get(self.1).map(String::as_str)
    }
    pub(crate) fn val(&mut self, k: &str, m: &str) -> Result<&'a str, String> {
        let v = self
            .0
            .get(self.1 + 1)
            .ok_or_else(|| format!("{k} requires {m}"))?;
        self.1 += 2;
        Ok(v.as_str())
    }
    pub(crate) fn pos(&mut self, k: &str, m: &str) -> Result<PathBuf, String> {
        let p = self.0.get(self.1 + 1).filter(|s| !s.starts_with('-'));
        let v = p.ok_or_else(|| format!("{k} requires {m}"))?;
        self.1 += 2;
        Ok(PathBuf::from(v))
    }
    pub(crate) fn fmt(&mut self) -> Result<OutputFormat, String> {
        let v = self.val("--format", "md|json|text")?;
        Ok(match H2hFormat::parse(v)? {
            H2hFormat::Text => OutputFormat::Text,
            H2hFormat::Md => OutputFormat::Md,
            H2hFormat::Json => OutputFormat::Json,
        })
    }
    pub(crate) fn nz_u64(&mut self, k: &str, m: &str, lbl: &str) -> Result<u64, String> {
        let v = self.val(k, m)?;
        let n: u64 = v
            .parse()
            .map_err(|e| format!("invalid {lbl} `{v}`: {e}"))?;
        if n == 0 {
            return Err(format!("{k} must be >= 1"));
        }
        Ok(n)
    }
}

/// Parses `--fuzz-tv` arguments into `(seed, count, z3_timeout_ms, format)`.
pub(crate) fn parse_fuzz_tv_args(args: &[String]) -> Result<(u64, usize, u64, OutputFormat), String> {
    let (mut c, mut seed, mut count, mut fmt) =
        (ArgCur(args, 2), None, 32usize, OutputFormat::Text);
    let mut tmo = crate::tv::fuzz_rvsdg::DEFAULT_FUZZ_Z3_TIMEOUT_MS;
    while let Some(a) = c.cur() {
        match a {
            "--seed" => seed = Some(parse_u64_seed_str(c.val("--seed", "<u64|0xhex>")?)?),
            "--count" => count = c.nz_u64("--count", "<N>", "count")? as usize,
            "--z3-timeout-ms" => tmo = c.nz_u64("--z3-timeout-ms", "<ms>", "--z3-timeout-ms")?,
            "--format" => fmt = c.fmt()?,
            o => return Err(format!("unknown flag `{o}` for --fuzz-tv")),
        }
    }
    let s = seed.ok_or("--fuzz-tv requires --seed <u64|0xhex>")?;
    Ok((s, count, tmo, fmt))
}

/// Parses an optional directory positional argument and `--format`.
pub(crate) fn parse_dir_fmt_args(
    args: &[String],
    def: OutputFormat,
    cmd: &str,
) -> Result<(Option<PathBuf>, OutputFormat), String> {
    let (mut c, mut dir, mut fmt) = (ArgCur(args, 2), None, def);
    while let Some(a) = c.cur() {
        if a == "--format" {
            fmt = c.fmt()?;
        } else if !a.starts_with('-') && dir.is_none() {
            dir = Some(PathBuf::from(a));
            c.1 += 1;
        } else {
            return Err(format!("unknown flag `{a}` for {cmd}"));
        }
    }
    Ok((dir, fmt))
}

/// Audit mode shared between `bin_main` and `policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PolicyAuditMode {
    Catalyze,
    Deps,
    Perf,
}

/// Parses `--catalyze` / `--deps` / `--perf` / `--audit-external` arguments.
pub(crate) fn parse_audit_args(
    args: &[String],
) -> Result<(PolicyAuditMode, PathBuf, bool, OutputFormat), String> {
    let (mut c, mut mode, mut tgt, mut ext) = (ArgCur(args, 1), None, None, false);
    let mut fmt = OutputFormat::Text;
    while let Some(a) = c.cur() {
        match a {
            "--catalyze" | "catalyze" => {
                tgt = Some(c.pos("--catalyze", "<dir>")?);
                mode = Some(PolicyAuditMode::Catalyze);
            }
            "--deps" | "deps" => {
                tgt = Some(c.pos("--deps", "<crate_dir>")?);
                mode = Some(PolicyAuditMode::Deps);
            }
            "--perf" | "perf" => {
                tgt = Some(c.pos("--perf", "<dir>")?);
                mode = Some(PolicyAuditMode::Perf);
            }
            "--audit-external" | "audit-external" => {
                ext = true;
                let nxt = args.get(c.1 + 1).filter(|s| !s.starts_with('-'));
                if tgt.is_none() && nxt.is_some() {
                    mode = Some(PolicyAuditMode::Catalyze);
                    tgt = nxt.map(PathBuf::from);
                    c.1 += 2;
                    continue;
                }
                c.1 += 1;
            }
            "--format" => fmt = c.fmt()?,
            o => return Err(format!("unknown subcommand or flag `{o}`")),
        }
    }
    let dir = tgt.ok_or("missing audit target directory")?;
    Ok((mode.unwrap_or(PolicyAuditMode::Catalyze), dir, ext, fmt))
}

/// Forwards `zero sentinel ...` to the sibling `zero-sentinel` binary when present.
pub(crate) fn try_handle_sentinel(args: &[String]) -> Option<ExitCode> {
    if args.get(1).map(String::as_str) != Some("sentinel") {
        return None;
    }
    let sibling = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("zero-sentinel")))
        .filter(|p| p.is_file());
    let bin = sibling.unwrap_or_else(|| PathBuf::from("zero-sentinel"));
    let mut fwd: Vec<String> = Vec::new();
    let mut no_fail = false;
    let mut has_target = false;
    let mut expect_val = false;
    for a in args.iter().skip(2) {
        if a == "--no-fail" {
            no_fail = true;
            continue;
        }
        if expect_val {
            expect_val = false;
            fwd.push(a.clone());
            continue;
        }
        if matches!(a.as_str(), "--out" | "--mir" | "--max-findings" | "--e2e-url") {
            expect_val = true;
            fwd.push(a.clone());
            continue;
        }
        if !a.starts_with('-') {
            has_target = true;
        }
        fwd.push(a.clone());
    }
    if !no_fail && !fwd.iter().any(|a| a == "--fail-on-high" || a == "--help" || a == "-h") {
        fwd.insert(0, "--fail-on-high".to_string());
    }
    if !has_target && !fwd.iter().any(|a| a == "--help" || a == "-h" || a == "--mir") {
        fwd.push(".".to_string());
    }
    let st = match std::process::Command::new(&bin).args(&fwd).status() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("zero sentinel failed spawning {}: {e}", bin.display());
            return Some(ExitCode::from(1));
        }
    };
    Some(ExitCode::from(st.code().unwrap_or(1) as u8))
}

/// Checks that an optional workspace root exists (used for clean error messages).
#[must_use]
pub fn crate_dirs_from_manifest(manifest_path: &Path) -> Vec<PathBuf> {
    manifest_path
        .parent()
        .map(|d| vec![d.to_path_buf()])
        .unwrap_or_default()
}
