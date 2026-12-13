//! Host Cargo/rustc argument emission and subcommand execution for `zero cargo`.

use std::env;
use std::path::Path;
use std::process::{Command, ExitCode};

use super::args::{RustcInvocation, needs_next_val, split_eq_flag};

fn parse_c_bool(val: &str) -> Option<bool> {
    match val {
        "y" | "yes" | "on" | "true" | "1" => Some(true),
        "n" | "no" | "off" | "false" | "0" => Some(false),
        _ => None,
    }
}

fn apply_c_overflow_flag(
    v: &str,
    opt_enabled: &mut bool,
    debug_assertions: &mut bool,
    overflow_checks: &mut Option<bool>,
) {
    if let Some(level) = v.strip_prefix("opt-level=") {
        *opt_enabled = matches!(level, "1" | "2" | "3" | "s" | "z");
    } else if v == "debug-assertions" {
        *debug_assertions = true;
    } else if let Some(b) = v.strip_prefix("debug-assertions=").and_then(parse_c_bool) {
        *debug_assertions = b;
    } else if v == "overflow-checks" {
        *overflow_checks = Some(true);
    } else if let Some(b) = v.strip_prefix("overflow-checks=").and_then(parse_c_bool) {
        *overflow_checks = Some(b);
    }
}

/// Returns `true` when `raw_args` selects an optimized release build without debug
/// assertions or explicit `overflow-checks=on`.
#[must_use]
pub fn should_emit_overflow_checks_off(raw_args: &[String]) -> bool {
    let mut opt_enabled = false;
    let mut debug_assertions = false;
    let mut overflow_checks = None;
    let mut i = 0usize;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        if a == "-O" {
            opt_enabled = true;
        } else if a == "-C" {
            if let Some(v) = raw_args.get(i + 1) {
                apply_c_overflow_flag(
                    v,
                    &mut opt_enabled,
                    &mut debug_assertions,
                    &mut overflow_checks,
                );
                i += 1;
            }
        } else if let Some(v) = a.strip_prefix("-C") {
            apply_c_overflow_flag(
                v,
                &mut opt_enabled,
                &mut debug_assertions,
                &mut overflow_checks,
            );
        } else if needs_next_val(a) {
            i += 1;
        }
        i += 1;
    }
    opt_enabled && !debug_assertions && overflow_checks != Some(true)
}

/// Builds `rustc --emit=mir` arguments piggybacking Cargo's exact `--extern`/`-L`/`--cfg`/`--edition`.
#[must_use]
pub fn build_mir_emit_args(inv: &RustcInvocation, mir_out: &Path) -> Vec<String> {
    let mut out = Vec::with_capacity(inv.raw_args.len() + 8);
    let mut i = 0usize;
    while i < inv.raw_args.len() {
        let a = inv.raw_args[i].as_str();
        if let Some((k, _)) = split_eq_flag(a)
            && matches!(k, "--emit" | "--out-dir" | "--error-format" | "--json")
        {
            i += 1;
            continue;
        }
        if matches!(
            a,
            "--emit" | "--out-dir" | "-o" | "--error-format" | "--json"
        ) {
            i += 2;
            continue;
        }
        if a.starts_with("-o") && a.len() > 2 {
            i += 1;
            continue;
        }
        if a == "-C"
            && let Some(v) = inv.raw_args.get(i + 1)
            && (v.starts_with("opt-level")
                || v.starts_with("lto")
                || v.starts_with("embed-bitcode")
                || v.starts_with("strip"))
        {
            i += 2;
            continue;
        }
        if let Some(v) = a.strip_prefix("-C")
            && (v.starts_with("opt-level")
                || v.starts_with("lto")
                || v.starts_with("embed-bitcode")
                || v.starts_with("strip"))
        {
            i += 1;
            continue;
        }
        if (a == "-D" || a == "-F" || a == "--deny" || a == "--forbid")
            && inv.raw_args.get(i + 1).is_some_and(|v| v == "warnings")
        {
            i += 2;
            continue;
        }
        if matches!(
            a,
            "-Dwarnings" | "-Fwarnings" | "--deny=warnings" | "--forbid=warnings"
        ) {
            i += 1;
            continue;
        }
        if inv.input_rs.as_ref().is_some_and(|p| p.as_os_str() == a) {
            i += 1;
            continue;
        }
        out.push(inv.raw_args[i].clone());
        i += 1;
    }
    out.extend([
        "--emit=mir".to_owned(),
        "-C".to_owned(),
        "opt-level=0".to_owned(),
    ]);
    if should_emit_overflow_checks_off(&inv.raw_args) {
        out.extend(["-C".to_owned(), "overflow-checks=off".to_owned()]);
    }
    out.extend([
        "-A".to_owned(),
        "warnings".to_owned(),
        "-o".to_owned(),
        mir_out.to_string_lossy().into_owned(),
    ]);
    if let Some(ref inp) = inv.input_rs {
        out.push(inp.to_string_lossy().into_owned());
    }
    if !has_c_flag(&inv.raw_args, |v| v.starts_with("relro-level=")) {
        out.extend(["-C".to_owned(), "relro-level=partial".to_owned()]);
    }
    if !inv.is_rlib_bundle() {
        for (flag, needle) in [
            ("-Wl,-z,relro", "-z,relro"),
            ("-Wl,-z,now", "-z,now"),
            ("-Wl,--relax", "--relax"),
            ("-Wl,-Bsymbolic-functions", "-Bsymbolic-functions"),
        ] {
            if !has_c_flag(&inv.raw_args, |v| {
                v.strip_prefix("link-arg=")
                    .is_some_and(|la| la.contains(needle))
            }) {
                out.extend(["-C".to_owned(), format!("link-arg={flag}")]);
            }
        }
    }
    out
}

fn has_c_flag(raw_args: &[String], pred: impl Fn(&str) -> bool) -> bool {
    let mut i = 0;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        if a == "-C" {
            if raw_args.get(i + 1).is_some_and(|v| pred(v)) {
                return true;
            }
            i += 2;
        } else if a.strip_prefix("-C").is_some_and(&pred) {
            return true;
        } else {
            i += 1 + usize::from(needs_next_val(a));
        }
    }
    false
}

/// Builds final shadowed `rustc` arguments replacing input `.rs` and attaching native/bridge links.
#[must_use]
pub fn build_shadow_rustc_args(
    inv: &RustcInvocation,
    shadow_input: &Path,
    shadow_src_root: &Path,
    native_lib_dir: &Path,
    orig_root_dir: &Path,
    lib_hash16: &str,
    bridge_rlib: Option<&Path>,
    link_native: bool,
) -> Vec<String> {
    let mut out = Vec::with_capacity(inv.raw_args.len() + 10);
    let orig_str = inv
        .input_rs
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut replaced = false;
    for a in &inv.raw_args {
        if !replaced && a == &orig_str {
            out.push(shadow_input.to_string_lossy().into_owned());
            replaced = true;
        } else {
            out.push(a.clone());
        }
    }
    if !replaced {
        out.push(shadow_input.to_string_lossy().into_owned());
    }
    out.push("--remap-path-prefix".to_owned());
    out.push(format!(
        "{}={}",
        shadow_src_root.display(),
        orig_root_dir.display()
    ));
    out.push("-A".to_owned());
    out.push("dead_code".to_owned());
    out.push("-A".to_owned());
    out.push("unused_variables".to_owned());
    if let Some(rlib) = bridge_rlib {
        out.push("--extern".to_owned());
        out.push(format!(
            "__zero_wrap_bridge_{lib_hash16}={}",
            rlib.display()
        ));
        if let Some(deps_dir) = rlib.parent() {
            out.push("-L".to_owned());
            out.push(format!("dependency={}", deps_dir.display()));
        }
    }
    if link_native {
        out.push("-L".to_owned());
        out.push(format!("native={}", native_lib_dir.display()));
        out.push("-l".to_owned());
        if inv.is_rlib_bundle() {
            out.push(format!("static:+bundle=zero_wrap_{lib_hash16}"));
        } else {
            out.push(format!("static=zero_wrap_{lib_hash16}"));
        }
    }
    if !has_c_flag(&inv.raw_args, |v| v.starts_with("relro-level=")) {
        out.extend(["-C".to_owned(), "relro-level=partial".to_owned()]);
    }
    if !inv.is_rlib_bundle() {
        for (flag, needle) in [
            ("-Wl,-z,relro", "-z,relro"),
            ("-Wl,-z,now", "-z,now"),
            ("-Wl,--relax", "--relax"),
            ("-Wl,-Bsymbolic-functions", "-Bsymbolic-functions"),
        ] {
            if !has_c_flag(&inv.raw_args, |v| {
                v.strip_prefix("link-arg=")
                    .is_some_and(|la| la.contains(needle))
            }) {
                out.extend(["-C".to_owned(), format!("link-arg={flag}")]);
            }
        }
    }
    out
}

fn rustup_query(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("rustup")
        .current_dir(dir)
        .env_remove("RUSTUP_TOOLCHAIN")
        .env("RUSTUP_AUTO_INSTALL", "0")
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Executes `zero cargo <args...>` by setting `RUSTC_WRAPPER` to the current `zero` binary.
pub fn run_cargo_subcommand(cargo_args: &[String]) -> Result<ExitCode, String> {
    if cargo_args.is_empty() {
        return Err(
            "missing cargo subcommand: `zero cargo <build|run|test|bench> [args...]`".into(),
        );
    }
    let self_exe = env::current_exe().map_err(|e| format!("resolve current zero exe: {e}"))?;
    let cwd = env::current_dir().map_err(|e| format!("resolve cwd: {e}"))?;
    let needs_fallback = rustup_query(&cwd, &["which", "rustc"]).is_none();

    let (cargo_bin, active_tc, rustc_bin) = if needs_fallback {
        let tmp = env::temp_dir();
        let tc = rustup_query(&tmp, &["show", "active-toolchain"])
            .and_then(|s| s.split_whitespace().next().map(str::to_owned));
        let cb = rustup_query(&tmp, &["which", "cargo"]).unwrap_or_else(|| "cargo".to_owned());
        let rb = rustup_query(&tmp, &["which", "rustc"]);
        (cb, tc, rb)
    } else {
        ("cargo".to_owned(), None, None)
    };

    let mut cmd = Command::new(&cargo_bin);
    cmd.args(cargo_args);
    cmd.env("RUSTUP_AUTO_INSTALL", "0");
    cmd.env("RUSTC_WRAPPER", &self_exe);
    if env::var_os("ZERO_WRAP").is_none() {
        cmd.env("ZERO_WRAP", "1");
    }
    if let Some(tc) = active_tc {
        cmd.env("RUSTUP_TOOLCHAIN", tc);
    }
    if let Some(rb) = rustc_bin {
        cmd.env("RUSTC", rb);
    }
    let status = cmd
        .status()
        .map_err(|e| format!("spawn cargo `{cargo_bin}`: {e}"))?;
    let code = status.code().unwrap_or(1);
    Ok(ExitCode::from(u8::try_from(code).unwrap_or(1)))
}
