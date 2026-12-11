//! Platonic zero-`build.rs` drop-in `RUSTC_WRAPPER` + `zero cargo` engine.

#![forbid(unsafe_code)]

pub mod args;
pub mod bridge;
pub mod bridge_emit;
pub mod bridge_epilogue;
pub mod bridge_tokens;
pub mod depinfo;
pub mod discover;
pub mod epilogue;
pub mod impl_scan;
pub mod lex;
pub mod profit;
pub mod receiver;
pub mod splice;
pub mod struct_receiver;
pub mod tv_seam;
pub mod type_alias;

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use crate::audit::catalyze::json_escape;
use crate::cli::CertifiedArtifact;
use crate::cli::archive::whole_module::{
    WholeModuleArchiveConfig, is_spill_err, prepare_whole_module_fn,
};
use crate::cli::archive::{EmitArchiveConfig, emit_unix_ar_archive, verify_unix_ar_archive};
use crate::cli::offload_tier::compile_and_classify_native_elf;
use crate::fe::mir_bridge::parse_mir_crate_text;
use crate::ir::util::sha256_hex;
use crate::ir::{Function, ProofTier, RvsdgModule};

use args::{RustcInvocation, build_mir_emit_args, build_shadow_rustc_args, is_rustc_wrapper_call};
use bridge::BridgeFnSpec;
use bridge_emit::{
    compile_bridge_rlib, emit_hybrid_body, emit_inline_unsafe_body, emit_safe_bridge_body,
};
use depinfo::rewrite_dep_info;
use discover::{CrateTree, DiscoveredFn, discover_crate_tree};
use epilogue::{build_bridge_spec_with_epilogue, factor_post_epilogue};
use splice::{BodySplice, write_shadow_tree};
use tv_seam::verify_tv_bounded;

struct CompiledKernel {
    df_idx: usize,
    symbol_name: String,
    elf_bytes: Vec<u8>,
    code_len: usize,
    tcb_check_ns: u64,
    byte_tv_domain: String,
    witness_z3_ms: Option<u64>,
    allow_inline_wrap: bool,
    mask_cutoff: bool,
    spec: BridgeFnSpec,
}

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

fn exec_raw_rustc(rustc_bin: &Path, raw_args: &[String]) -> Result<ExitCode, String> {
    let st = Command::new(rustc_bin)
        .args(raw_args)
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

fn match_discovered_fn(tree: &CrateTree, mir_name: &str, ir_fn: &Function) -> Option<usize> {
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

/// Serializes bounded Z3 translation validation across concurrent `rustc`
/// wrapper processes sharing the same Cargo profile directory so sibling
/// builds do not oversubscribe CPU cores and trigger spurious TV timeouts.
fn acquire_tv_lock(out_dir: &Path) -> Option<fs::File> {
    let lock_dir = out_dir.parent().unwrap_or(out_dir);
    let lock_path = lock_dir.join(".zero_wrap_tv.lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .ok()?;
    file.lock().ok()?;
    Some(file)
}

/// Compiles `fid` at the deepest inline depth, rolling back on register spills.
fn compile_with_spill_rollback(
    tree: &CrateTree,
    orig_mod: &RvsdgModule,
    fid: usize,
    df_idx: usize,
    df: &DiscoveredFn,
    crate_hash16: &str,
    out_dir: &Path,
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
    let mut last_err = None;
    for depth in (0..=cfg.max_inline_depth).rev() {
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
        match compile_one_kernel(tree, df_idx, df, cur_fn, crate_hash16, out_dir) {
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
    out_dir: &Path,
) -> Result<Option<CompiledKernel>, String> {
    let key = format!("{crate_hash16}:{}", df.qualified_mir_name);
    let fn_hash8 = &sha256_hex(key.as_bytes())[..8];
    let sym_name = format!(
        "__zero_wrap_{fn_hash8}_{}",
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
    let witness_z3_ms = {
        let _tv_guard = acquire_tv_lock(out_dir);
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

fn write_manifest(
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

fn wrap_and_compile(inv: &RustcInvocation) -> Result<Option<ExitCode>, String> {
    let cname = inv.crate_name.as_deref().ok_or("missing crate-name")?;
    let input_rs = inv.input_rs.as_deref().ok_or("missing input rs")?;
    let out_dir = inv
        .out_dir
        .clone()
        .or_else(|| {
            inv.out_file
                .as_ref()
                .and_then(|p| p.parent().map(Path::to_path_buf))
        })
        .ok_or("missing out-dir")?;
    let key_str = format!(
        "{cname}:{}:{}:{}",
        input_rs.display(),
        inv.extra_filename,
        inv.crate_types.join(",")
    );
    let crate_hash16 = sha256_hex(key_str.as_bytes())[..16].to_owned();
    let shadow_dir = out_dir.join(format!("zero_wrap_{cname}_{crate_hash16}"));
    fs::create_dir_all(&shadow_dir).map_err(|e| format!("mkdir shadow_dir: {e}"))?;

    let tree = discover_crate_tree(input_rs)?;
    if tree.fns.iter().all(|f| !f.eligible) {
        return Ok(None);
    }

    let mir_path = shadow_dir.join(format!("{cname}.mir"));
    let mir_args = build_mir_emit_args(inv, &mir_path);
    let mir_out = Command::new(&inv.rustc_bin)
        .args(&mir_args)
        .output()
        .map_err(|e| format!("spawn rustc --emit=mir: {e}"))?;
    if !mir_out.status.success() {
        return Err(format!(
            "rustc --emit=mir failed: {}",
            String::from_utf8_lossy(&mir_out.stderr)
        ));
    }
    let mir_text = fs::read_to_string(&mir_path)
        .map_err(|e| format!("read MIR {}: {e}", mir_path.display()))?;
    let lowered_pairs = parse_mir_crate_text(&mir_text).map_err(|e| format!("MIR parse: {e}"))?;
    let mut rvsdg_fns = Vec::with_capacity(lowered_pairs.len());
    let mut mir_names = Vec::with_capacity(lowered_pairs.len());
    for (mn, f) in lowered_pairs {
        mir_names.push(mn);
        rvsdg_fns.push(f);
    }
    let orig_mod = RvsdgModule {
        name: cname.to_owned(),
        functions: rvsdg_fns,
        entry: 0,
    };

    let mut kernels = Vec::new();
    let mut seen_df = BTreeMap::new();
    let trace = profit::trace_enabled();
    for (fid, mname) in mir_names.iter().enumerate() {
        let Some(df_idx) = match_discovered_fn(&tree, mname, &orig_mod.functions[fid]) else {
            if trace {
                eprintln!("zero-wrap: skip {mname} (unmatched_fn)");
            }
            continue;
        };
        if !tree.fns[df_idx].eligible || seen_df.contains_key(&df_idx) {
            if trace {
                let why = if !tree.fns[df_idx].eligible {
                    "ineligible_sig"
                } else {
                    "duplicate_df"
                };
                eprintln!("zero-wrap: skip {mname} ({why})");
            }
            continue;
        }
        match compile_with_spill_rollback(
            &tree,
            &orig_mod,
            fid,
            df_idx,
            &tree.fns[df_idx],
            &crate_hash16,
            &out_dir,
        ) {
            Ok(Some(compiled)) => {
                seen_df.insert(df_idx, ());
                kernels.push(compiled);
            }
            Ok(None) => {}
            Err(e) if trace => {
                eprintln!("zero-wrap: skipped {mname}: {e}");
            }
            Err(_) => {}
        }
    }

    if kernels.is_empty() {
        return Ok(None);
    }

    let ar_members: Vec<(String, &[u8])> = kernels
        .iter()
        .map(|k| (format!("{}.o", k.symbol_name), k.elf_bytes.as_slice()))
        .collect();
    let ar_refs: Vec<(&str, &[u8])> = ar_members.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    let ar_bytes = emit_unix_ar_archive(&ar_refs)?;
    let ar_sha = verify_unix_ar_archive(&ar_bytes)?.archive_sha256;
    let ar_path = shadow_dir.join(format!("libzero_wrap_{crate_hash16}.a"));
    fs::write(&ar_path, &ar_bytes).map_err(|e| format!("write archive: {e}"))?;
    let _ = write_manifest(&shadow_dir, &ar_path, &ar_sha, &kernels)?;

    let forbid_unsafe = tree.forbid_unsafe || inv.has_unsafe_forbid_flag;
    let bridge_crate = format!("__zero_wrap_bridge_{crate_hash16}");
    let bridge_rlib = if forbid_unsafe {
        let specs: Vec<&BridgeFnSpec> = kernels.iter().map(|k| &k.spec).collect();
        Some(compile_bridge_rlib(
            &inv.rustc_bin,
            &inv.edition,
            &shadow_dir,
            &out_dir,
            &crate_hash16,
            &specs,
        )?)
    } else {
        None
    };

    let splices: Vec<BodySplice> = kernels
        .iter()
        .enumerate()
        .map(|(idx, k)| {
            let df = &tree.fns[k.df_idx];
            let file_src = &tree.files[df.file_idx].source;
            let orig_body = &file_src[df.body_start..df.body_end];
            let orig_nl = orig_body.bytes().filter(|&b| b == b'\n').count();
            let bridge_opt = forbid_unsafe.then_some(bridge_crate.as_str());
            let inline_ok =
                bridge_emit::should_inject_inline(df, file_src, orig_body, k.allow_inline_wrap);
            let mask_cutoff = !inline_ok && k.mask_cutoff;
            let (body, preserve_param_mut, inject_inline) = if let Some(hybrid) =
                emit_hybrid_body(bridge_opt, idx, &k.spec, orig_body, mask_cutoff)
            {
                (hybrid, true, inline_ok)
            } else if forbid_unsafe {
                (
                    emit_safe_bridge_body(&bridge_crate, idx, &k.spec, orig_nl),
                    false,
                    false,
                )
            } else {
                (emit_inline_unsafe_body(&k.spec, orig_nl), false, false)
            };
            BodySplice {
                fn_idx: k.df_idx,
                replacement_body: body,
                preserve_param_mut,
                inject_inline,
            }
        })
        .collect();

    let shadow_plan = write_shadow_tree(&tree, &shadow_dir, &splices)?;
    let shadow_args = build_shadow_rustc_args(
        inv,
        &shadow_plan.shadow_root_input,
        &shadow_plan.shadow_src_root,
        &shadow_dir,
        &tree.orig_root_dir,
        &crate_hash16,
        bridge_rlib.as_deref(),
        !forbid_unsafe,
    );
    let status = Command::new(&inv.rustc_bin)
        .args(&shadow_args)
        .status()
        .map_err(|e| format!("spawn shadow rustc: {e}"))?;
    if !status.success() {
        return Err(format!("shadow rustc exited with {}", status));
    }

    if let Some(dep_path) = inv.dep_info_path()
        && let Ok(zero_exe) = env::current_exe()
    {
        rewrite_dep_info(
            &dep_path,
            &shadow_plan.path_pairs,
            &shadow_plan.shadow_src_root,
            &tree.orig_root_dir,
            &zero_exe,
        )?;
    }

    Ok(Some(ExitCode::SUCCESS))
}
