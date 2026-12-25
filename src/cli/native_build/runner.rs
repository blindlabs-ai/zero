//! CLI parsing and execution for `zero build`, `zero run`, and `zero test`.

use std::env;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::time::Instant;

use crate::cli::fp_contract::{
    ENV_ALLOW_FP_ASSOC, ENV_FP_CONTRACT, FpContractMode, resolve_env_mode, set_scoped_fp_contract,
};

use super::build_script::resolve_rustc_toolchain;
use super::cache::cache_root_dir;
use super::compile_waves::execute_build_plan_with_trim;
use super::plan::plan_workspace_for_host;
use super::policy::{NativePolicy, crate_dirs_from_manifest};
use super::{NativeBuildCmd, NativeBuildKind, NativeBuildReport};

/// Dispatches `zero build ...`, `zero run ...`, `zero test ...`, or bare `zero` in a Cargo project.
#[must_use]
pub fn try_handle_native_build(args: &[String]) -> Option<Result<ExitCode, String>> {
    let (cleaned, policy) = match NativePolicy::parse_universal_flags(args) {
        Ok(res) => res,
        Err(e) => return Some(Err(e)),
    };
    try_handle_native_build_with_policy(&cleaned, &policy)
}

/// Dispatches native build commands with a pre-parsed universal [`NativePolicy`].
#[must_use]
pub fn try_handle_native_build_with_policy(
    args: &[String],
    policy: &NativePolicy,
) -> Option<Result<ExitCode, String>> {
    match args.get(1).map(String::as_str) {
        Some("build") => Some(parse_and_run(NativeBuildKind::Build, &args[2..], policy)),
        Some("run") => Some(parse_and_run(NativeBuildKind::Run, &args[2..], policy)),
        Some("test") => Some(parse_and_run(NativeBuildKind::Test, &args[2..], policy)),
        None if Path::new("Cargo.toml").is_file() => {
            Some(parse_and_run(NativeBuildKind::Build, &[], policy))
        }
        _ => None,
    }
}

fn parse_and_run(
    kind: NativeBuildKind,
    tail: &[String],
    policy: &NativePolicy,
) -> Result<ExitCode, String> {
    let mut cmd = parse_native_build_args(kind, tail)?;
    cmd.release = policy.release;
    cmd.portable = cmd.portable || policy.portable;
    cmd.native_nd = cmd.native_nd || policy.native_nd;
    cmd.trim_paths = cmd.trim_paths && policy.trim_paths;
    cmd.audit_spills = cmd.audit_spills || policy.audit_spills;
    cmd.strict_spills = cmd.strict_spills || policy.strict_spills;
    let report = run_native_build(&cmd)?;
    if !report.stdout_captured.is_empty() {
        print!("{}", report.stdout_captured);
    }
    let label = match cmd.kind {
        NativeBuildKind::Build => "NATIVE_BUILD",
        NativeBuildKind::Run => "NATIVE_RUN",
        NativeBuildKind::Test => "NATIVE_TEST",
    };
    println!(
        "{label} profile={} crates={} compiled={} cached={} early_cutoff={} zero_wrapped={} bins={} tests_passed={} elapsed_ms={} fp_contract={} target_cpu={} native_nd={} audit_spills={}",
        report.profile,
        report.total_crates,
        report.compiled_crates,
        report.skipped_cached,
        report.early_cutoff_crates,
        report.zero_wrapped_crates,
        report.built_binaries.len(),
        report.tests_passed,
        report.elapsed_ms,
        report.fp_contract.as_cli_str(),
        resolve_target_cpu(&cmd).unwrap_or_else(|| "portable".to_owned()),
        cmd.native_nd,
        cmd.audit_spills,
    );
    Ok(ExitCode::SUCCESS)
}

/// Parses CLI arguments for `zero build`, `zero run`, and `zero test`.
pub fn parse_native_build_args(
    kind: NativeBuildKind,
    tail: &[String],
) -> Result<NativeBuildCmd, String> {
    let mut cmd = NativeBuildCmd {
        kind,
        ..NativeBuildCmd::default()
    };
    let mut i = 0usize;
    while i < tail.len() {
        let a = tail[i].as_str();
        if a == "--" {
            cmd.passthrough_args.extend(tail[i + 1..].iter().cloned());
            break;
        }
        if let Some(v) = a.strip_prefix("--manifest-path=") {
            cmd.manifest_path = Some(v.into());
        } else if a == "--manifest-path" {
            let v = tail.get(i + 1).ok_or("--manifest-path requires <path>")?;
            cmd.manifest_path = Some(v.into());
            i += 1;
        } else if let Some(v) = a.strip_prefix("--target-dir=") {
            cmd.target_dir = Some(v.into());
        } else if a == "--target-dir" {
            let v = tail.get(i + 1).ok_or("--target-dir requires <dir>")?;
            cmd.target_dir = Some(v.into());
            i += 1;
        } else if let Some(v) = a.strip_prefix("--bin=") {
            cmd.bin_name = Some(v.to_owned());
        } else if a == "--bin" {
            let v = tail.get(i + 1).ok_or("--bin requires <name>")?;
            cmd.bin_name = Some(v.to_owned());
            i += 1;
        } else if let Some(v) = a.strip_prefix("--features=") {
            push_features(&mut cmd.features, v);
        } else if a == "--features" {
            let v = tail.get(i + 1).ok_or("--features requires <f1,f2>")?;
            push_features(&mut cmd.features, v);
            i += 1;
        } else if let Some(v) = a.strip_prefix("--fp-contract=") {
            cmd.fp_contract = Some(FpContractMode::parse(v)?);
        } else if a == "--fp-contract" {
            let v = tail
                .get(i + 1)
                .ok_or("--fp-contract requires strict|tree-fma-bound")?;
            cmd.fp_contract = Some(FpContractMode::parse(v)?);
            i += 1;
        } else if let Some(v) = a.strip_prefix("--package=") {
            cmd.packages.push(v.to_owned());
        } else if a == "-p" || a == "--package" {
            let v = tail.get(i + 1).ok_or("-p/--package requires <name>")?;
            cmd.packages.push(v.to_owned());
            i += 1;
        } else if a == "--lib" {
            cmd.lib_only = true;
        } else if a == "--locked" || a == "--frozen" {
            cmd.locked = true;
        } else if a == "--offline" {
            // Native build is always hermetic/offline against the local Cargo cache.
        } else if a == "--release" || a == "-r" {
            cmd.release = true;
        } else if a == "--dev" || a == "--debug" {
            cmd.release = false;
        } else if a == "--portable" {
            cmd.portable = true;
        } else if a == "--native-nd" {
            cmd.native_nd = true;
        } else if a == "--trim-paths" {
            cmd.trim_paths = true;
        } else if a == "--no-trim-paths" {
            cmd.trim_paths = false;
        } else if a == "--audit-spills" {
            cmd.audit_spills = true;
        } else if a == "--strict-spills" {
            cmd.audit_spills = true;
            cmd.strict_spills = true;
        } else if a == "--no-default-features" {
            cmd.no_default_features = true;
        } else if !a.starts_with('-')
            && kind == NativeBuildKind::Test
            && cmd.test_filter.is_none()
        {
            cmd.test_filter = Some(a.to_owned());
        } else {
            return Err(format!("unknown flag `{a}` for native build"));
        }
        i += 1;
    }
    Ok(cmd)
}

fn push_features(dst: &mut Vec<String>, csv: &str) {
    for part in csv.split([',', ' ']).map(str::trim) {
        if !part.is_empty() {
            dst.push(part.to_owned());
        }
    }
}

fn resolve_native_fp_contract(cmd: &NativeBuildCmd) -> Result<FpContractMode, String> {
    if let Some(m) = cmd.fp_contract {
        return Ok(m);
    }
    let env_explicit = env::var(ENV_FP_CONTRACT)
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
        || env::var(ENV_ALLOW_FP_ASSOC)
            .ok()
            .is_some_and(|v| !v.trim().is_empty());
    if env_explicit {
        resolve_env_mode()
    } else {
        Ok(FpContractMode::TreeFmaBound)
    }
}

fn effective_policy(cmd: &NativeBuildCmd) -> NativePolicy {
    NativePolicy {
        release: cmd.release,
        portable: cmd.portable,
        native_cpu: cmd.release && !cmd.portable,
        native_nd: cmd.native_nd,
        trim_paths: cmd.trim_paths,
        embed_metadata_no: false,
        audit_spills: cmd.audit_spills,
        strict_spills: cmd.strict_spills,
        lto_thin: cmd.release && !cmd.portable,
        codegen_units: (cmd.release && !cmd.portable).then_some(1),
    }
    .finalize()
}

fn resolve_target_cpu(cmd: &NativeBuildCmd) -> Option<String> {
    effective_policy(cmd).resolve_target_cpu()
}

/// Executes a Cargo-free native build, run, or test command.
pub fn run_native_build(cmd: &NativeBuildCmd) -> Result<NativeBuildReport, String> {
    let t0 = Instant::now();
    let policy = effective_policy(cmd);
    let fp_contract = resolve_native_fp_contract(cmd)?;
    let target_cpu = policy.resolve_target_cpu();
    let include_dev = cmd.kind == NativeBuildKind::Test;
    let tc = resolve_rustc_toolchain(None)?;
    let plan = plan_workspace_for_host(
        cmd.manifest_path.as_deref(),
        cmd.target_dir.as_deref(),
        &cmd.packages,
        &cmd.features,
        cmd.no_default_features,
        include_dev,
        &tc.host_cfg,
    )?;
    verify_workspace_agda_lock_if_present(&plan.manifest_path)?;
    let cache_dir = cache_root_dir(&plan.target_dir, cmd.release);
    let _fp_guard = set_scoped_fp_contract(fp_contract);
    let summary = execute_build_plan_with_trim(
        &plan,
        &tc,
        cmd.release,
        target_cpu.as_deref(),
        fp_contract,
        cmd.bin_name.as_deref(),
        cmd.kind == NativeBuildKind::Test,
        cmd.lib_only,
        &cache_dir,
        cmd.trim_paths,
    )?;

    let mut crate_dirs = crate_dirs_from_manifest(&plan.manifest_path);
    for id in &plan.root_ids {
        if let Some(node) = plan.nodes.get(id)
            && !crate_dirs.contains(&node.crate_dir)
        {
            crate_dirs.push(node.crate_dir.clone());
        }
    }
    policy.audit_built_binaries(&summary.built_binaries, &crate_dirs)?;
    if cmd.audit_spills && cmd.kind == NativeBuildKind::Test {
        policy.audit_built_binaries(&summary.test_binaries, &crate_dirs)?;
    }

    let mut stdout_captured = String::new();
    let mut tests_passed = 0usize;

    match cmd.kind {
        NativeBuildKind::Build => {}
        NativeBuildKind::Run => {
            if summary.built_binaries.is_empty() {
                return Err("no matching binary target found to run".to_owned());
            }
            if summary.built_binaries.len() > 1 && cmd.bin_name.is_none() {
                return Err(format!(
                    "multiple binary targets found ({}); pass --bin <name>",
                    summary.built_binaries.len()
                ));
            }
            let bin = &summary.built_binaries[0];
            let out = Command::new(bin)
                .args(&cmd.passthrough_args)
                .output()
                .map_err(|e| format!("run '{}': {e}", bin.display()))?;
            stdout_captured.push_str(&String::from_utf8_lossy(&out.stdout));
            if !out.status.success() {
                return Err(format!(
                    "binary '{}' exited with {}:\n{}",
                    bin.display(),
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        NativeBuildKind::Test => {
            for tbin in &summary.test_binaries {
                let mut tcmd = Command::new(tbin);
                if let Some(flt) = &cmd.test_filter {
                    tcmd.arg(flt);
                }
                tcmd.args(&cmd.passthrough_args);
                let out = tcmd
                    .output()
                    .map_err(|e| format!("run test '{}': {e}", tbin.display()))?;
                let txt = String::from_utf8_lossy(&out.stdout);
                stdout_captured.push_str(&txt);
                if !out.status.success() {
                    return Err(format!(
                        "test binary '{}' failed ({}):\n{}\n{}",
                        tbin.display(),
                        out.status,
                        txt,
                        String::from_utf8_lossy(&out.stderr)
                    ));
                }
                tests_passed += count_passed_tests(&txt);
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let profile = if cmd.release { "release" } else { "debug" }.to_owned();
    Ok(NativeBuildReport {
        kind: cmd.kind,
        manifest_path: plan.manifest_path,
        target_dir: plan.target_dir,
        profile,
        total_crates: summary.total_crates,
        compiled_crates: summary.compiled_crates,
        skipped_cached: summary.skipped_cached,
        early_cutoff_crates: summary.early_cutoff_crates,
        zero_wrapped_crates: summary.zero_wrapped_crates,
        built_binaries: summary.built_binaries,
        test_binaries: summary.test_binaries,
        tests_passed,
        elapsed_ms,
        rustc_version: summary.rustc_version,
        fp_contract,
        stdout_captured,
    })
}

fn verify_workspace_agda_lock_if_present(manifest_path: &Path) -> Result<(), String> {
    let Some(ws_dir) = manifest_path.parent() else {
        return Ok(());
    };
    let lock_path = ws_dir.join("agda.lock");
    let agda_dir = ws_dir.join("agda");
    let opts = crate::fe::agda::AgdaCheckOptions::default();
    let _ = crate::fe::agda::verify_agda_lock_if_present(&agda_dir, &lock_path, &opts)?;
    Ok(())
}

fn count_passed_tests(stdout: &str) -> usize {
    let mut total = 0usize;
    for line in stdout.lines() {
        if line.starts_with("test result:")
            && let Some(idx) = line.find("passed;")
            && let Some(tok) = line[..idx].split_whitespace().last()
            && let Ok(n) = tok.parse::<usize>()
        {
            total += n;
        }
    }
    total
}
