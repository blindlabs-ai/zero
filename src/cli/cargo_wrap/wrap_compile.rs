//! Per-kernel MIR preparation, TV locking, and rollback compilation for `zero cargo`.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::audit::catalyze::json_escape;
use crate::cli::CertifiedArtifact;
use crate::cli::archive::EmitArchiveConfig;
use crate::cli::archive::whole_module::{
    WholeModuleArchiveConfig, is_spill_err, prepare_whole_module_fn,
};
use crate::cli::offload_tier::compile_and_classify_native_elf;
use crate::ir::util::sha256_hex;
use crate::ir::{Function, ProofTier, RvsdgModule};

use super::bridge::BridgeFnSpec;
use super::discover::{CrateTree, DiscoveredFn};
use super::epilogue::{build_bridge_spec_with_epilogue, factor_post_epilogue};
use super::tv_cache::{CachedTvReceipt, TvReceiptCache};
use super::tv_seam::verify_tv_bounded;
use super::{args, bridge_emit, impl_scan, profit};

pub(super) struct CompiledKernel {
    pub(super) df_idx: usize,
    pub(super) symbol_name: String,
    pub(super) elf_bytes: Vec<u8>,
    pub(super) code_len: usize,
    pub(super) tcb_check_ns: u64,
    pub(super) byte_tv_domain: String,
    pub(super) witness_z3_ms: Option<u64>,
    pub(super) allow_inline_wrap: bool,
    pub(super) mask_cutoff: bool,
    pub(super) spec: BridgeFnSpec,
}

fn sanitize_sym_fragment(s: &str) -> String {
    let tail = s.rsplit("::").next().unwrap_or(s);
    let mut out: String = tail
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        out.push_str("fn");
    }
    if out.len() > 48 {
        out.truncate(48);
    }
    out
}

pub(super) fn match_discovered_fn(
    tree: &CrateTree,
    mir_name: &str,
    ir_fn: &Function,
) -> Option<usize> {
    if mir_name.contains("<impl at ") {
        return impl_scan::match_impl_mir_fn(tree, mir_name, ir_fn);
    }
    if let Some(idx) = tree.fns.iter().position(|d| {
        d.impl_line_range.is_none()
            && d.qualified_mir_name == mir_name
            && impl_scan::params_abi_compatible(tree, d, ir_fn)
    }) {
        return Some(idx);
    }
    let matches: Vec<usize> = tree
        .fns
        .iter()
        .enumerate()
        .filter(|(_, d)| {
            d.impl_line_range.is_none()
                && d.fn_name == mir_name
                && impl_scan::params_abi_compatible(tree, d, ir_fn)
        })
        .map(|(i, _)| i)
        .collect();
    if matches.len() == 1 {
        Some(matches[0])
    } else {
        None
    }
}

/// Runs the SSOT whole-module pre-RA stage (`prepare_whole_module_fn`) on one MIR function.
fn prepare_candidate_fn(
    cfg: &WholeModuleArchiveConfig,
    orig_mod: &RvsdgModule,
    fid: usize,
    depth: usize,
) -> Result<Option<Function>, String> {
    Ok(prepare_whole_module_fn(cfg, orig_mod, fid, depth, false)?.map(|p| p.func))
}

/// Compiles `fid` at the deepest inline depth, rolling back on register spills.
pub(super) fn compile_with_spill_rollback(
    tree: &CrateTree,
    orig_mod: &RvsdgModule,
    fid: usize,
    df_idx: usize,
    df: &DiscoveredFn,
    crate_hash16: &str,
    tv_cache: &TvReceiptCache,
) -> Result<Option<CompiledKernel>, String> {
    let tv_on = !matches!(env::var("ZERO_WRAP_TV").as_deref(), Ok("0" | "off"));
    let cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: PathBuf::new(),
        out_dir: PathBuf::new(),
        lib_name: String::new(),
        verify_tv: tv_on,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let has_call = orig_mod.functions[fid]
        .nodes
        .iter()
        .any(|n| matches!(n.op, crate::ir::Op::HostEffect { .. }));
    let max_depth = if has_call { cfg.max_inline_depth } else { 0 };
    let mut last_err = None;
    for depth in (0..=max_depth).rev() {
        let cur_fn = match prepare_candidate_fn(&cfg, orig_mod, fid, depth) {
            Ok(Some(f)) => f,
            Ok(None) => {
                if profit::trace_enabled() {
                    eprintln!("zero-wrap: skip {} (prepare_none)", df.qualified_mir_name);
                }
                return Ok(None);
            }
            Err(e) if depth > 0 => {
                last_err = Some(e);
                continue;
            }
            Err(e) => return Err(e),
        };
        match compile_one_kernel(tree, df_idx, df, cur_fn, crate_hash16, tv_cache) {
            Err(e) if depth > 0 && is_spill_err(&e) => {
                last_err = Some(e);
            }
            other => return other,
        }
    }
    Err(last_err.unwrap_or_else(|| "spill rollback exhausted".to_owned()))
}

fn compile_one_kernel(
    tree: &CrateTree,
    df_idx: usize,
    df: &DiscoveredFn,
    mut cur_fn: Function,
    crate_hash16: &str,
    tv_cache: &TvReceiptCache,
) -> Result<Option<CompiledKernel>, String> {
    let key = format!("{crate_hash16}:{}", df.qualified_mir_name);
    let fn_hash8 = &sha256_hex(key.as_bytes())[..8];
    let sym_name = format!(
        "__zero_kernel_{fn_hash8}_{}",
        sanitize_sym_fragment(&df.fn_name)
    );
    cur_fn.name = sym_name.clone();
    let factored = factor_post_epilogue(&cur_fn);
    let work_fn = factored.as_ref().map_or(&cur_fn, |f| &f.f_int);

    let (mut bundle, elf, assess) = compile_and_classify_native_elf(work_fn)?;
    if bundle.proof.trust_boundary.proof_tier == ProofTier::FloatApproxSafety
        && !args::allow_fp_assoc_enabled()
    {
        if profit::trace_enabled() {
            eprintln!("zero-wrap: skip {} (fp_assoc_off)", df.qualified_mir_name);
        }
        return Ok(None);
    }
    let wrap_all = profit::wrap_all_enabled();
    let decision = profit::should_splice(&assess, wrap_all);
    if !decision.splice {
        if profit::trace_enabled() {
            eprintln!(
                "zero-wrap: profit_skip {} ({}) [tier={}, reason={}, has_theta={}, spills={}, packed={}, code_len={}]",
                df.qualified_mir_name,
                decision.reason,
                assess.tier.as_str(),
                assess.reason,
                bundle.lowered.has_theta,
                bundle.lowered.reg_map.spills,
                bundle.lowered.packed_info.is_some(),
                assess.code_len,
            );
        }
        return Ok(None);
    }
    if !wrap_all && !bridge_emit::is_fn_0d_vacuum_admissible(df, work_fn, &bundle.lowered) {
        if profit::trace_enabled() {
            eprintln!("zero-wrap: vacuum_skip {}", df.qualified_mir_name);
        }
        return Ok(None);
    }
    let tv_disabled = matches!(env::var("ZERO_WRAP_TV").as_deref(), Ok("0" | "off"));
    let witness_z3_ms =
        if !tv_disabled && let Some(cache_key) = TvReceiptCache::canonical_key(&bundle) {
            let key_mu = tv_cache.key_lock(&cache_key);
            let _key_guard = key_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(hit) = tv_cache.get(&cache_key) {
                bundle.proof.trust_boundary.byte_tv_domain = hit.byte_tv_domain;
                hit.witness_z3_ms
            } else {
                let ms = verify_tv_bounded(&mut bundle)?;
                tv_cache.put(
                    &cache_key,
                    &CachedTvReceipt {
                        byte_tv_domain: bundle.proof.trust_boundary.byte_tv_domain.clone(),
                        witness_z3_ms: ms,
                    },
                );
                ms
            }
        } else {
            verify_tv_bounded(&mut bundle)?
        };
    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        return Ok(None);
    };
    let actual_sym = elf
        .symbols
        .first()
        .map(|s| s.name.clone())
        .unwrap_or(sym_name);
    let spec = build_bridge_spec_with_epilogue(
        tree,
        df,
        work_fn,
        &bundle.opt.optimized.func,
        &bundle.lowered,
        &actual_sym,
        factored.as_ref().map(|f| f.epilogue),
    )?;
    let allow_inline_wrap = bridge_emit::ir_allows_inline_wrap(work_fn, &bundle.lowered);
    let mask_cutoff = bridge_emit::ir_is_byte_hw_popcnt(work_fn, &bundle.lowered);
    Ok(Some(CompiledKernel {
        df_idx,
        symbol_name: actual_sym,
        elf_bytes: obj.elf_bytes.clone(),
        code_len: obj.witness.layout.code_len,
        tcb_check_ns: bundle.tcb_check_ns,
        byte_tv_domain: bundle.proof.trust_boundary.byte_tv_domain.clone(),
        witness_z3_ms,
        allow_inline_wrap,
        mask_cutoff,
        spec,
    }))
}

pub(super) fn write_manifest(
    shadow_dir: &Path,
    archive_path: &Path,
    archive_sha256: &str,
    kernels: &[CompiledKernel],
) -> Result<PathBuf, String> {
    let j = json_escape;
    let mpath = shadow_dir.join("zero_wrap_manifest.json");
    let mut out = format!(
        "{{\"receipt\":\"ZERO_WRAP_RECEIPT\",\"archive_path\":{},\"archive_sha256\":{},\"kernels\":[",
        j(&archive_path.to_string_lossy()),
        j(archive_sha256),
    );
    for (idx, k) in kernels.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"fn_name\":{},\"symbol_name\":{},\"code_len\":{},\"tcb_check_ns\":{},\"byte_tv_domain\":{},\"witness_z3_ms\":{}}}",
            j(&k.spec.fn_name),
            j(&k.symbol_name),
            k.code_len,
            k.tcb_check_ns,
            j(&k.byte_tv_domain),
            k.witness_z3_ms
                .map_or_else(|| "null".to_owned(), |ms| ms.to_string()),
        );
    }
    out.push_str("]}");
    fs::write(&mpath, out).map_err(|e| format!("write manifest: {e}"))?;
    Ok(mpath)
}
