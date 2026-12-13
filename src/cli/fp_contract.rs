//! Contract-grounded floating-point associativity policy (`--fp-contract=tree-fma-bound`
//! and `ZERO_FP_CONTRACT=tree-fma-bound`), matching `lean/ZeroQdrantFpSpec.lean`.

#![forbid(unsafe_code)]

use std::env;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU8, Ordering};

static SCOPED_FP_CONTRACT: AtomicU8 = AtomicU8::new(0);

/// RAII guard restoring the process-local scoped FP contract mode on drop.
pub struct FpContractGuard {
    prev: u8,
}

impl Drop for FpContractGuard {
    fn drop(&mut self) {
        SCOPED_FP_CONTRACT.store(self.prev, Ordering::Release);
    }
}

/// Installs an in-process scoped FP contract mode without mutating process env vars.
#[must_use]
pub fn set_scoped_fp_contract(mode: FpContractMode) -> FpContractGuard {
    let enc = match mode {
        FpContractMode::StrictIeee => 1,
        FpContractMode::TreeFmaBound => 2,
    };
    let prev = SCOPED_FP_CONTRACT.swap(enc, Ordering::AcqRel);
    FpContractGuard { prev }
}

/// Returns the active in-process scoped FP contract override, if installed.
#[must_use]
pub fn active_scoped_fp_contract() -> Option<FpContractMode> {
    match SCOPED_FP_CONTRACT.load(Ordering::Acquire) {
        1 => Some(FpContractMode::StrictIeee),
        2 => Some(FpContractMode::TreeFmaBound),
        _ => None,
    }
}

/// Default AVX2 tree-FMA width (`4x` unrolled `ymm` `f32x8` lanes).
pub const TREE_FMA_WIDTH: usize = 32;
/// Tree-FMA rounding-error depth formula verified in `lean/ZeroQdrantFpSpec.lean`.
pub const TREE_FMA_DEPTH_FORMULA: &str = "ceil(d/32)+5";
/// CLI flag name for floating-point contraction policy.
pub const FP_CONTRACT_FLAG: &str = "--fp-contract";
/// Environment variable controlling the floating-point contraction contract.
pub const ENV_FP_CONTRACT: &str = "ZERO_FP_CONTRACT";
/// Legacy/internal opt-in env var aliased cleanly by `tree-fma-bound`.
pub const ENV_ALLOW_FP_ASSOC: &str = "ZERO_ALLOW_FP_ASSOC";
const ENV_RECEIPT_EMITTED: &str = "ZERO_FP_CONTRACT_RECEIPT_EMITTED";

/// Floating-point contraction mode for `zero`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpContractMode {
    /// Strict left-to-right IEEE-754 order (rejects `FloatApproxSafety` reassociation).
    StrictIeee,
    /// Proof-carrying Higham tree-FMA depth (`ceil(d/32)+5`) preserving `NaN`/`Inf`/`-0.0`/`d=0`.
    TreeFmaBound,
}

impl FpContractMode {
    /// Parses a CLI or environment `--fp-contract` value fail-closed.
    pub fn parse(raw: &str) -> Result<Self, String> {
        const TABLE: &[(&str, FpContractMode)] = &[
            ("tree-fma-bound", FpContractMode::TreeFmaBound),
            ("tree_fma_bound", FpContractMode::TreeFmaBound),
            ("strict", FpContractMode::StrictIeee),
            ("strict-ieee", FpContractMode::StrictIeee),
            ("ieee", FpContractMode::StrictIeee),
        ];
        let trimmed = raw.trim();
        TABLE
            .iter()
            .find_map(|&(key, mode)| (key == trimmed).then_some(mode))
            .ok_or_else(|| {
                format!(
                    "unknown --fp-contract mode `{trimmed}` (expected `strict` or `tree-fma-bound`)"
                )
            })
    }

    /// Canonical CLI/env spelling.
    #[must_use]
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::StrictIeee => "strict",
            Self::TreeFmaBound => "tree-fma-bound",
        }
    }

    /// Canonical receipt spelling (`tree_fma_bound` or `strict`).
    #[must_use]
    pub const fn as_receipt_str(self) -> &'static str {
        match self {
            Self::StrictIeee => "strict",
            Self::TreeFmaBound => "tree_fma_bound",
        }
    }

    /// Symbolic Higham rounding-error dependency depth expression.
    #[must_use]
    pub const fn tree_depth_fn(self) -> &'static str {
        match self {
            Self::StrictIeee => "d",
            Self::TreeFmaBound => TREE_FMA_DEPTH_FORMULA,
        }
    }

    /// Returns `true` iff bounded tree-FMA associativity is permitted.
    #[must_use]
    pub const fn allows_tree_fma(self) -> bool {
        matches!(self, Self::TreeFmaBound)
    }
}

/// Exact Higham tree-FMA rounding-error depth `ceil(d / 32) + 5`,
/// matching `ZeroQdrantFpSpec.treeFmaDepth d 32` bit-for-bit.
#[must_use]
pub const fn tree_fma_depth(d: usize) -> usize {
    if d == 0 { 5 } else { (d + 31) / 32 + 5 }
}

/// Resolves the active contract mode from an active scoped override, `ZERO_FP_CONTRACT`, or `ZERO_ALLOW_FP_ASSOC`.
pub fn resolve_env_mode() -> Result<FpContractMode, String> {
    if let Some(m) = active_scoped_fp_contract() {
        return Ok(m);
    }
    if let Ok(val) = env::var(ENV_FP_CONTRACT)
        && !val.trim().is_empty()
    {
        return FpContractMode::parse(&val);
    }
    if env::var(ENV_ALLOW_FP_ASSOC).ok().as_deref() == Some("1") {
        return Ok(FpContractMode::TreeFmaBound);
    }
    Ok(FpContractMode::StrictIeee)
}

/// Returns `true` when `ZERO_FP_CONTRACT=tree-fma-bound` or `ZERO_ALLOW_FP_ASSOC=1` is active.
#[must_use]
pub fn fp_contract_allows_tree_fma() -> bool {
    resolve_env_mode().is_ok_and(FpContractMode::allows_tree_fma)
}

/// Formats the explicit proof-carrying FP contract receipt line.
#[must_use]
pub fn format_fp_contract_receipt(mode: FpContractMode, tcb_loc: usize) -> String {
    format!(
        "FP_CONTRACT fp_contract={} tree_depth_fn={} nan_inf_d0_preserved=true tcb_loc={tcb_loc}",
        mode.as_receipt_str(),
        mode.tree_depth_fn()
    )
}

/// Strips `--fp-contract=<mode>` / `--fp-contract <mode>` from `args` (stopping at `--`).
pub fn strip_fp_contract_flags(
    args: &[String],
) -> Result<(Vec<String>, Option<FpContractMode>), String> {
    let mut cleaned = Vec::with_capacity(args.len());
    if let Some(prog) = args.first() {
        cleaned.push(prog.clone());
    }
    let mut explicit = None;
    let mut idx = 1usize;
    while idx < args.len() {
        let cur = &args[idx];
        if cur == "--" {
            cleaned.extend(args[idx..].iter().cloned());
            break;
        }
        if let Some(val) = cur.strip_prefix("--fp-contract=") {
            explicit = Some(FpContractMode::parse(val)?);
            idx += 1;
        } else if cur == FP_CONTRACT_FLAG {
            let val = args
                .get(idx + 1)
                .ok_or_else(|| "--fp-contract requires `strict` or `tree-fma-bound`".to_owned())?;
            explicit = Some(FpContractMode::parse(val)?);
            idx += 2;
        } else {
            cleaned.push(cur.clone());
            idx += 1;
        }
    }
    Ok((cleaned, explicit))
}

fn spawn_with_fp_contract_env(
    args_tail: &[String],
    mode: FpContractMode,
) -> Result<ExitCode, String> {
    let exe = env::current_exe().map_err(|e| format!("resolve current zero exe: {e}"))?;
    let mut cmd = Command::new(exe);
    cmd.args(args_tail);
    cmd.env(ENV_FP_CONTRACT, mode.as_cli_str());
    cmd.env(
        ENV_ALLOW_FP_ASSOC,
        if mode.allows_tree_fma() { "1" } else { "0" },
    );
    cmd.env(ENV_RECEIPT_EMITTED, "1");
    let st = cmd
        .status()
        .map_err(|e| format!("spawn zero with fp-contract env: {e}"))?;
    Ok(ExitCode::from(
        u8::try_from(st.code().unwrap_or(1)).unwrap_or(1),
    ))
}

/// Handles `--fp-contract=...` and `ZERO_FP_CONTRACT=...` before `cargo_wrap` / `parse_args`,
/// emitting the contract receipt and aliasing `ZERO_ALLOW_FP_ASSOC` cleanly in `#![forbid(unsafe_code)]`.
pub(super) fn handle_fp_contract_entry(
    raw_args: &[String],
    tcb_loc_fn: impl FnOnce() -> usize,
) -> Result<(Vec<String>, Option<ExitCode>), String> {
    if super::cargo_wrap::args::is_rustc_wrapper_call(raw_args) {
        return Ok((raw_args.to_vec(), None));
    }
    let (cleaned, explicit) = strip_fp_contract_flags(raw_args)?;
    let already_emitted = env::var(ENV_RECEIPT_EMITTED).ok().as_deref() == Some("1");
    let is_cargo = cleaned.get(1).map(String::as_str) == Some("cargo");
    let bare_cargo_project =
        cleaned.len() == 1 && explicit.is_none() && Path::new("Cargo.toml").is_file();
    let is_native_subcmd = matches!(
        cleaned.get(1).map(String::as_str),
        Some("build" | "run" | "test")
    ) || bare_cargo_project;
    let env_explicit = env::var(ENV_FP_CONTRACT)
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
        || env::var(ENV_ALLOW_FP_ASSOC)
            .ok()
            .is_some_and(|v| !v.trim().is_empty());
    let mode = match explicit {
        Some(m) => m,
        None if env_explicit => resolve_env_mode()?,
        None if is_native_subcmd => FpContractMode::TreeFmaBound,
        None => FpContractMode::StrictIeee,
    };

    if cleaned.len() == 1 && explicit.is_some() {
        println!("{}", format_fp_contract_receipt(mode, tcb_loc_fn()));
        return Ok((cleaned, Some(ExitCode::SUCCESS)));
    }

    let wants_receipt = !already_emitted
        && (explicit.is_some()
            || (is_native_subcmd && mode == FpContractMode::TreeFmaBound)
            || (mode == FpContractMode::TreeFmaBound
                && env::var(ENV_FP_CONTRACT)
                    .ok()
                    .is_some_and(|v| !v.trim().is_empty())));

    if wants_receipt {
        let receipt = format_fp_contract_receipt(mode, tcb_loc_fn());
        if is_cargo || is_native_subcmd {
            eprintln!("{receipt}");
        } else {
            println!("{receipt}");
        }
    }

    let allow_val = env::var(ENV_ALLOW_FP_ASSOC).ok();
    let needs_env_sync = explicit.is_some()
        || (mode.allows_tree_fma() && allow_val.as_deref() != Some("1"))
        || (!mode.allows_tree_fma() && allow_val.as_deref() == Some("1"));

    if needs_env_sync && !already_emitted {
        let build_default = ["build".to_owned()];
        let tail: &[String] = if bare_cargo_project {
            &build_default
        } else {
            &cleaned[1..]
        };
        let code = spawn_with_fp_contract_env(tail, mode)?;
        return Ok((cleaned, Some(code)));
    }

    Ok((cleaned, None))
}
