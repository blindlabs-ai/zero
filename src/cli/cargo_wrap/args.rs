//! Argument parsing and host Cargo/rustc toolchain resolution for `zero cargo`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

/// Parsed `RUSTC_WRAPPER` invocation passed by Cargo to `zero`.
#[derive(Clone, Debug)]
pub struct RustcInvocation {
    pub rustc_bin: PathBuf,
    pub raw_args: Vec<String>,
    pub crate_name: Option<String>,
    pub crate_types: Vec<String>,
    pub emit_kinds: Vec<String>,
    pub out_dir: Option<PathBuf>,
    pub out_file: Option<PathBuf>,
    pub extra_filename: String,
    pub edition: String,
    pub input_rs: Option<PathBuf>,
    pub is_test: bool,
    pub is_probe: bool,
    pub has_unsafe_forbid_flag: bool,
}

impl RustcInvocation {
    /// Parses `args` (`[zero_exe, rustc_bin, rustc_args...]`).
    #[must_use]
    pub fn parse(args: &[String]) -> Option<Self> {
        let rustc_bin = PathBuf::from(args.get(1)?);
        let raw_args = args[2..].to_vec();
        let mut inv = Self {
            rustc_bin,
            raw_args: raw_args.clone(),
            crate_name: None,
            crate_types: Vec::new(),
            emit_kinds: Vec::new(),
            out_dir: None,
            out_file: None,
            extra_filename: String::new(),
            edition: "2021".to_owned(),
            input_rs: None,
            is_test: false,
            is_probe: false,
            has_unsafe_forbid_flag: false,
        };
        let mut i = 0usize;
        while i < raw_args.len() {
            let a = raw_args[i].as_str();
            if a == "-vV"
                || a == "-V"
                || a == "--version"
                || a == "--print"
                || a.starts_with("--print=")
            {
                inv.is_probe = true;
            }
            if a == "--test" {
                inv.is_test = true;
            } else if let Some((flag, val)) = split_eq_flag(a) {
                inv.apply_kv(flag, val);
            } else if needs_next_val(a) {
                if let Some(val) = raw_args.get(i + 1) {
                    inv.apply_kv(a, val);
                    i += 1;
                }
            } else if let Some(rest) = a.strip_prefix("-C") {
                inv.apply_kv("-C", rest);
            } else if a == "-" {
                inv.is_probe = true;
            } else if !a.starts_with('-') && a.ends_with(".rs") && inv.input_rs.is_none() {
                inv.input_rs = Some(PathBuf::from(a));
            }
            i += 1;
        }
        if inv.input_rs.is_none() {
            inv.is_probe = true;
        }
        Some(inv)
    }

    fn apply_kv(&mut self, flag: &str, val: &str) {
        match flag {
            "--crate-name" => self.crate_name = Some(val.to_owned()),
            "--crate-type" => {
                for t in val.split(',').filter(|s| !s.is_empty()) {
                    self.crate_types.push(t.to_owned());
                }
            }
            "--emit" => {
                for e in val.split(',').filter(|s| !s.is_empty()) {
                    self.emit_kinds.push(e.to_owned());
                }
            }
            "--out-dir" => self.out_dir = Some(PathBuf::from(val)),
            "-o" => self.out_file = Some(PathBuf::from(val)),
            "--edition" => self.edition = val.to_owned(),
            "-C" => {
                if let Some(ef) = val.strip_prefix("extra-filename=") {
                    self.extra_filename = ef.to_owned();
                }
            }
            "-F" | "--forbid" | "-D" | "--deny" => {
                if val.contains("unsafe_code") || val.contains("unsafe-code") {
                    self.has_unsafe_forbid_flag = true;
                }
            }
            _ => {}
        }
    }

    /// Returns `true` when this `rustc` call is an eligible primary target compilation.
    #[must_use]
    pub fn should_intercept(&self) -> bool {
        if self.is_probe || env::var("ZERO_WRAP").as_deref() == Ok("0") {
            return false;
        }
        let primary = env::var("CARGO_PRIMARY_PACKAGE").as_deref() == Ok("1")
            || env::var("ZERO_WRAP_ALL").as_deref() == Ok("1");
        if !primary {
            return false;
        }
        let Some(ref cname) = self.crate_name else {
            return false;
        };
        if cname.starts_with("build_script_") {
            return false;
        }
        let Some(ref inp) = self.input_rs else {
            return false;
        };
        if !inp.exists() {
            return false;
        }
        let wants_link = self.emit_kinds.is_empty() || self.emit_kinds.iter().any(|k| k == "link");
        if !wants_link {
            return false;
        }
        self.crate_types
            .iter()
            .all(|t| matches!(t.as_str(), "bin" | "lib" | "rlib" | "cdylib" | "dylib"))
    }

    /// Returns `true` when static archives must be bundled into an `.rlib` (`-l static:+bundle=`).
    #[must_use]
    pub fn is_rlib_bundle(&self) -> bool {
        !self.is_test
            && !self.crate_types.is_empty()
            && self
                .crate_types
                .iter()
                .all(|t| matches!(t.as_str(), "lib" | "rlib"))
    }

    /// Locates the Cargo dep-info `.d` output path for this compilation, if any.
    #[must_use]
    pub fn dep_info_path(&self) -> Option<PathBuf> {
        let wants_dep = self.emit_kinds.iter().any(|k| k == "dep-info");
        if !wants_dep {
            return None;
        }
        if let Some(ref of) = self.out_file {
            return Some(of.with_extension("d"));
        }
        let dir = self.out_dir.as_ref()?;
        let cn = self.crate_name.as_ref()?;
        Some(dir.join(format!("{cn}{}.d", self.extra_filename)))
    }
}

fn split_eq_flag(a: &str) -> Option<(&str, &str)> {
    let (k, v) = a.split_once('=')?;
    match k {
        "--crate-name" | "--crate-type" | "--emit" | "--out-dir" | "--edition" | "--forbid"
        | "--deny" => Some((k, v)),
        _ => None,
    }
}

const NEXT_VAL_FLAGS: &[&str] = &[
    "--crate-name",
    "--crate-type",
    "--emit",
    "--out-dir",
    "-o",
    "--edition",
    "-C",
    "-L",
    "-l",
    "--extern",
    "--cfg",
    "--check-cfg",
    "--error-format",
    "--json",
    "--diagnostic-width",
    "--target",
    "-A",
    "-W",
    "-D",
    "-F",
    "--allow",
    "--warn",
    "--deny",
    "--forbid",
    "--cap-lints",
    "--sysroot",
    "--remap-path-prefix",
    "-Z",
    "--print",
];

fn needs_next_val(a: &str) -> bool {
    NEXT_VAL_FLAGS.contains(&a)
}

/// Returns `true` if `args` represents a Cargo `RUSTC_WRAPPER` invocation.
#[must_use]
pub fn is_rustc_wrapper_call(args: &[String]) -> bool {
    let Some(a1) = args.get(1) else {
        return false;
    };
    let fname = Path::new(a1)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if fname == "rustc" || fname == "rustc.exe" {
        return true;
    }
    env::var_os("ZERO_WRAP").is_some_and(|v| v == "1")
        && args
            .iter()
            .skip(2)
            .any(|a| a == "--crate-name" || a == "-vV" || a == "--emit")
}

/// Returns `true` when `ZERO_ALLOW_FP_ASSOC=1` or `ZERO_FP_CONTRACT=tree-fma-bound`
/// opts into bounded tree-FMA float vectorization.
#[must_use]
pub fn allow_fp_assoc_enabled() -> bool {
    env::var("ZERO_ALLOW_FP_ASSOC").ok().as_deref() == Some("1")
        || env::var("ZERO_FP_CONTRACT").ok().as_deref() == Some("tree-fma-bound")
}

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
            && matches!(k, "--emit" | "--out-dir")
        {
            i += 1;
            continue;
        }
        if matches!(a, "--emit" | "--out-dir" | "-o") {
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
