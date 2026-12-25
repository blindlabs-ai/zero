//! Platonic zero-`build.rs` drop-in `RUSTC_WRAPPER` + `zero cargo` engine.

#![forbid(unsafe_code)]

pub mod args;
pub mod args_emit;
pub mod bridge;
pub mod bridge_emit;
pub mod bridge_epilogue;
pub mod bridge_spec_ret;
pub mod bridge_tokens;
pub mod delta_wrap;
pub mod depinfo;
pub mod discover;
pub mod discover_scan;
pub mod epilogue;
pub mod impl_match;
pub mod impl_scan;
pub mod lex;
pub mod nibble_lut_wrap;
pub mod profit;
pub mod receiver;
mod rmeta_stream;
pub mod splice;
pub mod struct_receiver;
mod stub_mir;
mod transport_wrap;
pub mod tv_cache;
pub mod tv_seam;
pub mod type_alias;
pub mod wrap_compile;
pub mod wrap_driver;

use std::env;
use std::path::Path;
use std::process::{Command, ExitCode};

use args::{RustcInvocation, is_rustc_wrapper_call};
use wrap_driver::wrap_and_compile;

/// Dispatches `zero cargo ...` or `RUSTC_WRAPPER` invocations before standard CLI parsing.
#[must_use]
pub fn try_handle_cargo_wrap(args: &[String]) -> Option<Result<ExitCode, String>> {
    if args.get(1).map(String::as_str) == Some("cargo") {
        return Some(args::run_cargo_subcommand(&args[2..]));
    }
    if is_rustc_wrapper_call(args) {
        return Some(run_rustc_wrapper(args));
    }
    None
}

fn stage_rattle_arg_if_needed(arg: &str) -> Result<String, String> {
    let p = Path::new(arg);
    if !arg.starts_with('-') && crate::fe::is_rattle_file(p) && p.is_file() {
        let staged = if let (Some(parent), Some(stem)) = (p.parent(), p.file_stem()) {
            let staged_dir = crate::fe::stage_rattle_tree(parent)
                .map_err(|e| format!("stage rattle tree '{}': {e}", parent.display()))?;
            staged_dir.join(format!("{}.rs", stem.to_string_lossy()))
        } else {
            crate::fe::stage_path_if_rattle(p)
                .map_err(|e| format!("stage rattle source '{}': {e}", p.display()))?
        };
        return Ok(staged.to_string_lossy().into_owned());
    }
    Ok(arg.to_owned())
}

fn exec_raw_rustc(rustc_bin: &Path, raw_args: &[String]) -> Result<ExitCode, String> {
    let mut staged_args = Vec::with_capacity(raw_args.len());
    for arg in raw_args {
        staged_args.push(stage_rattle_arg_if_needed(arg)?);
    }
    let st = Command::new(rustc_bin)
        .args(&staged_args)
        .status()
        .map_err(|e| format!("spawn rustc: {e}"))?;
    Ok(ExitCode::from(
        u8::try_from(st.code().unwrap_or(1)).unwrap_or(1),
    ))
}

fn run_rustc_wrapper(args: &[String]) -> Result<ExitCode, String> {
    let Some(inv) = RustcInvocation::parse(args) else {
        return Ok(ExitCode::from(2));
    };
    if !inv.should_intercept() {
        return exec_raw_rustc(&inv.rustc_bin, &inv.raw_args);
    }
    let strict = env::var("ZERO_WRAP_STRICT").as_deref() == Ok("1");
    match wrap_and_compile(&inv) {
        Ok(Some(code)) => Ok(code),
        Ok(None) => exec_raw_rustc(&inv.rustc_bin, &inv.raw_args),
        Err(err) if strict => Err(err),
        Err(_) => exec_raw_rustc(&inv.rustc_bin, &inv.raw_args),
    }
}
