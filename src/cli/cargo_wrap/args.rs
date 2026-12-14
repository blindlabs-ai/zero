//! Argument parsing and toolchain interception checks for `zero cargo`.

use std::env;
use std::path::{Path, PathBuf};

pub use super::args_emit::{
    build_mir_emit_args, build_shadow_rustc_args, run_cargo_subcommand,
    should_emit_overflow_checks_off,
};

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
        let primary = env::var("CARGO_PRIMARY_PACKAGE").as_deref() == Ok("1")
            || env::var("ZERO_WRAP_ALL").as_deref() == Ok("1");
        if !primary && !super::transport_wrap::crate_root_has_fast_transport_hint(inp) {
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

pub(super) fn split_eq_flag(a: &str) -> Option<(&str, &str)> {
    let (k, v) = a.split_once('=')?;
    match k {
        "--crate-name" | "--crate-type" | "--emit" | "--out-dir" | "--edition" | "--forbid"
        | "--deny" | "--error-format" | "--json" => Some((k, v)),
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

pub(super) fn needs_next_val(a: &str) -> bool {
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

/// Returns `true` when scoped contract, `ZERO_ALLOW_FP_ASSOC=1`, or `ZERO_FP_CONTRACT=tree-fma-bound`
/// opts into bounded tree-FMA float vectorization.
#[must_use]
pub fn allow_fp_assoc_enabled() -> bool {
    if let Some(m) = crate::cli::fp_contract::active_scoped_fp_contract() {
        return m.allows_tree_fma();
    }
    env::var("ZERO_ALLOW_FP_ASSOC").ok().as_deref() == Some("1")
        || env::var("ZERO_FP_CONTRACT").ok().as_deref() == Some("tree-fma-bound")
}
