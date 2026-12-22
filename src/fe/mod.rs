//! Unified dual-mode frontend for `zero`:
//! - `mir_bridge`: ingests real `rustc --emit=mir` basic-block CFGs into `zero_ir::RvsdgModule`
//! - `kernel_fe`: lean standalone Pratt parser + RVSDG lowerer for pure Rust kernels

#![forbid(unsafe_code)]

pub mod agda;
pub(crate) mod builder;
pub mod flat_abi;
pub mod kernel_fe;
pub mod loop_norm;
pub mod mir_bridge;
pub mod rattle;

use std::collections::BTreeMap;
use std::fmt;

use crate::ir::ValueDomain;

/// Error returned by either frontend when parsing or lowering Rust/MIR source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontendError {
    pub message: String,
}

impl FrontendError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for FrontendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for FrontendError {}

/// Parses `/// @domain` doc comments keyed by function name -> variable/buffer name.
#[must_use]
pub fn parse_domain_annotations(src: &str) -> BTreeMap<String, BTreeMap<String, ValueDomain>> {
    let mut out = BTreeMap::new();
    let mut pending = BTreeMap::new();
    for line in src.lines().map(str::trim) {
        if let Some(rest) = line
            .strip_prefix("///")
            .and_then(|d| d.trim().strip_prefix("@domain"))
        {
            for spec in rest.split(',') {
                if let Some((k, v)) = spec.split_once(':') {
                    if let Some(dom) = parse_domain_spec(v.trim()) {
                        pending.insert(k.trim().to_owned(), dom);
                    }
                }
            }
        } else if let Some(after) = line.find("fn ").map(|p| line[p + 3..].trim()) {
            let fname = after[..after.find('(').unwrap_or(after.len())].trim();
            if !fname.is_empty() && !pending.is_empty() {
                out.insert(fname.to_owned(), std::mem::take(&mut pending));
            } else {
                pending.clear();
            }
        } else if !line.is_empty()
            && !line.starts_with("//")
            && !line.starts_with('#')
            && !line.starts_with("pub")
            && !line.starts_with("const")
        {
            pending.clear();
        }
    }
    out
}

fn parse_domain_spec(s: &str) -> Option<ValueDomain> {
    let (rp, cp) = s
        .split_once('%')
        .map_or((s.trim(), None), |(r, c)| (r.trim(), Some(c.trim())));
    let (lo, hi) = if let Some((a, b)) = rp.split_once("..=") {
        (parse_i128_lit(a)?, parse_i128_lit(b)?)
    } else if let Some((a, b)) = rp.split_once("..") {
        (parse_i128_lit(a)?, parse_i128_lit(b)?.saturating_sub(1))
    } else {
        let v = parse_i128_lit(rp)?;
        (v, v)
    };
    if let Some((m, r)) = cp.and_then(|c| c.split_once("==")) {
        Some(ValueDomain::congruent(
            lo,
            hi,
            parse_i128_lit(m)?,
            parse_i128_lit(r)?,
        ))
    } else {
        Some(ValueDomain::range(lo, hi))
    }
}

pub(crate) fn parse_i128_lit(s: &str) -> Option<i128> {
    let clean = s.trim().replace('_', "");
    if let Some(neg) = clean.strip_prefix('-') {
        let u = parse_u128_lit(neg)?;
        return i128::try_from(u).ok().and_then(i128::checked_neg);
    }
    parse_u128_lit(&clean).and_then(|u| i128::try_from(u).ok())
}

pub(crate) fn parse_u128_lit(s: &str) -> Option<u128> {
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u128::from_str_radix(h, 16).ok()
    } else if let Some(b) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u128::from_str_radix(b, 2).ok()
    } else if let Some(o) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        u128::from_str_radix(o, 8).ok()
    } else {
        s.parse::<u128>().ok()
    }
}

pub(crate) fn parse_i64_lit(s: &str) -> Option<i64> {
    let clean = s.trim().replace('_', "");
    if let Some(neg) = clean.strip_prefix('-') {
        return parse_u64_lit(neg).map(|u| (u as i64).wrapping_neg());
    }
    parse_u64_lit(&clean).map(|u| u as i64)
}

pub(crate) fn parse_u64_lit(s: &str) -> Option<u64> {
    parse_u128_lit(s).and_then(|v| u64::try_from(v).ok())
}

pub(crate) use builder::buf_len_node;

/// Returns `true` iff `guard_id` is a valid proof-token guard node accepted by `zero-tcb`.
pub(crate) use crate::ir::util::is_valid_guard_node as is_guard_candidate;

pub use kernel_fe::{parse_rust_fn_permissive, parse_rust_kernel, parse_rust_module};
pub use loop_norm::{
    FeFuncDiagnostic, FeRejectionReason, diagnose_fe_function, diagnose_fe_source,
    normalize_counted_loops,
};
pub use mir_bridge::{
    compile_crate_via_rustc_mir, compile_source_via_rustc_mir,
    compile_source_via_rustc_mir_permissive, compile_standalone_pure_mir, compile_via_rustc_mir,
    parse_mir_crate_text, parse_mir_module, parse_mir_module_permissive,
};
pub use rattle::{
    RATTLE_COMMENTED_ATTR, RATTLE_DIALECT_ATTR, RATTLE_SUPPORTED_TARGETS, RattleTargetArtifact,
    StagedRattle, compile_rattle_for_target, default_rattle_stage_dir, is_rattle_file,
    is_rust_or_rattle_file, is_supported_rattle_target, resolve_crate_entry_with_rattle,
    rewrite_rattle_source, stage_path_if_rattle, stage_rattle_source, stage_rattle_source_in,
    stage_rattle_tree, stage_rattle_tree_in,
};
