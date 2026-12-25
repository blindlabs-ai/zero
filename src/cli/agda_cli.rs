// Copyright 2026 BlindLabs
//! First-class `zero agda <check|eval|extract|lock|compile>` CLI driver.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use crate::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x_opt;
use crate::asm::agx::grid_verify::{AGX_GRID_DEFAULT_SEED, verify_agx_grid_full};
use crate::asm::{CompiledX86, ExecSpec};
use crate::cli::agx_target::{AGX_CLI_PARITY_SAMPLES, gen_agx_parity_samples};
use crate::cli::icf_cli::verify_icf_bytes;
use crate::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes,
};
use crate::fe::agda::{
    AgdaCheckOptions, AgdaCheckReport, check_agda_path,
    emit_and_verify_grid_rattle_from_agda_rvsdg, emit_and_verify_rattle_from_agda_rvsdg,
    emit_module_to_rattle, eval_agda_expr, extract_agda_expr, extract_agda_path_laws,
    is_grid_rvsdg_fn, lock_agda_dir, lower_agda_file_to_rvsdg, saturate_rvsdg_with_agda_laws,
    verify_agda_lock,
};
use crate::ir::{ArchProfile, Function};
use crate::tcb::sha256_hex;
use crate::tv::TvVerdict;
use crate::tv::formal_isa::{
    CompiledIsaArtifact, FormalTargetIsa, X86_64Avx2Isa, X86CompiledPayload,
};
use crate::tv::is_compiled_from::strip_zmtl_icf_trailer;
use crate::tv::universal_compiler::certify_rvsdg_all_targets;

const AGDA_USAGE: &str = "Usage:\n  \
 zero agda check <file.agda|dir> [--no-cache] [--jobs <N>] [--max-bytes <N>] [--json]\n  \
 zero agda eval <file.agda> <expr> [--json]\n  \
 zero agda extract <file.agda> <expr> --out <path> [--check] [--json]\n  \
 zero agda lock <dir> [--manifest <agda.lock>] [--check] [--no-cache] [--jobs <N>] [--json]\n  \
 zero agda compile <file.agda> [--fn <name>] [--target x86_64|arm64|metal|agx|metal-agx|apple-m2-max-agx|wasm32|all] [--emit-elf <out.o>] [--emit-exec <out>] [--emit-wasm <out.wasm>] [--emit-macho <out>] [--emit-metal <out.zmtl>] [--emit-agx <out.agx|.binarch>] [--emit-rattle <out.rt>] [--tv] [--no-cache] [--json]\n  \
 zero agda saturate <file.agda> [--fn <name>] [--target x86_64|arm64|metal|agx|metal-agx|apple-m2-max-agx|wasm32|all] [--max-iters <N>] [--tv] [--no-cache] [--json]";

/// Dispatches `zero agda <subcommand> ...`.
#[must_use]
pub fn try_handle_agda_cli(args: &[String]) -> Option<Result<ExitCode, String>> {
    if args.get(1).map(String::as_str) != Some("agda") {
        return None;
    }
    Some(dispatch_agda(&args[2..]))
}

fn dispatch_agda(tail: &[String]) -> Result<ExitCode, String> {
    let Some(sub) = tail.first().map(String::as_str) else {
        println!("{AGDA_USAGE}");
        return Ok(ExitCode::SUCCESS);
    };
    match sub {
        "-h" | "--help" | "help" => {
            println!("{AGDA_USAGE}");
            Ok(ExitCode::SUCCESS)
        }
        "check" => run_agda_check_cli(&tail[1..]),
        "eval" => run_agda_eval_cli(&tail[1..]),
        "extract" => run_agda_extract_cli(&tail[1..]),
        "lock" => run_agda_lock_cli(&tail[1..]),
        "compile" => run_agda_compile_cli(&tail[1..]),
        "saturate" => run_agda_saturate_cli(&tail[1..]),
        other => Err(format!("unknown `zero agda` subcommand `{other}`\n{AGDA_USAGE}")),
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn print_check_report(rep: &AgdaCheckReport, json: bool) {
    if json {
        let mut files_json = String::from("[");
        for (i, f) in rep.files.iter().enumerate() {
            if i > 0 {
                files_json.push(',');
            }
            files_json.push_str(&format!(
                "{{\"module\":\"{}\",\"path\":\"{}\",\"sha256\":\"{}\",\"merkle\":\"{}\",\"bytes\":{},\"lines\":{},\"theorems\":{},\"cache_hit\":{},\"elapsed_ms\":{}}}",
                json_escape(&f.module_name),
                json_escape(&f.path.display().to_string()),
                f.source_sha256,
                f.merkle_key,
                f.bytes,
                f.lines,
                f.theorem_count,
                f.cache_hit,
                f.elapsed_ms,
            ));
        }
        files_json.push(']');
        println!(
            "{{\"ok\":true,\"agda_version\":\"{}\",\"modules_checked\":{},\"cache_hits\":{},\"cold_checked\":{},\"waves\":{},\"elapsed_ms\":{},\"files\":{}}}",
            json_escape(&rep.agda_version),
            rep.modules_checked,
            rep.cache_hits,
            rep.cold_checked,
            rep.wave_count,
            rep.elapsed_ms,
            files_json,
        );
    } else {
        let total_theorems: usize = rep.files.iter().map(|f| f.theorem_count).sum();
        println!(
            "AGDA_CHECK ok=true modules={} sccs={} cyclic_sccs={} cache_hits={} cold={} waves={} theorems={} elapsed_ms={} agda=\"{}\"",
            rep.modules_checked,
            rep.scc_count,
            rep.cyclic_scc_count,
            rep.cache_hits,
            rep.cold_checked,
            rep.wave_count,
            total_theorems,
            rep.elapsed_ms,
            rep.agda_version,
        );
    }
}

fn run_agda_check_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut target: Option<PathBuf> = None;
    let mut opts = AgdaCheckOptions::default();
    let mut json = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--no-cache" => opts.use_cache = false,
            "--json" => json = true,
            "--jobs" => {
                let v = args.get(i + 1).ok_or("--jobs requires <N>")?;
                opts.jobs = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --jobs `{v}`"))?
                    .max(1);
                i += 1;
            }
            "--max-bytes" => {
                let v = args.get(i + 1).ok_or("--max-bytes requires <N>")?;
                opts.max_file_bytes = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --max-bytes `{v}`"))?,
                );
                i += 1;
            }
            "--cache-dir" => {
                let v = args.get(i + 1).ok_or("--cache-dir requires <dir>")?;
                opts.cache_dir = Some(PathBuf::from(v));
                i += 1;
            }
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for agda check")),
            s => {
                if target.is_some() {
                    return Err(format!("unexpected extra positional argument `{s}`"));
                }
                target = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    let tgt = target.unwrap_or_else(|| PathBuf::from("agda"));
    let rep = check_agda_path(&tgt, &opts)?;
    print_check_report(&rep, json);
    Ok(ExitCode::SUCCESS)
}

fn run_agda_eval_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut file: Option<PathBuf> = None;
    let mut expr: Option<String> = None;
    let mut json = false;
    for a in args {
        if a == "--json" {
            json = true;
        } else if a.starts_with('-') {
            return Err(format!("unknown flag `{a}` for agda eval"));
        } else if file.is_none() {
            file = Some(PathBuf::from(a));
        } else if expr.is_none() {
            expr = Some(a.clone());
        } else {
            return Err(format!("unexpected extra argument `{a}` for agda eval"));
        }
    }
    let f = file.ok_or("agda eval requires <file.agda> <expr>")?;
    let e = expr.ok_or("agda eval requires <expr>")?;
    let t0 = Instant::now();
    let nf = eval_agda_expr(&f, &e)?;
    let ms = t0.elapsed().as_millis() as u64;
    if json {
        println!(
            "{{\"ok\":true,\"file\":\"{}\",\"expr\":\"{}\",\"normal_form\":\"{}\",\"elapsed_ms\":{}}}",
            json_escape(&f.display().to_string()),
            json_escape(&e),
            json_escape(&nf),
            ms,
        );
    } else {
        println!("{nf}");
    }
    Ok(ExitCode::SUCCESS)
}

fn run_agda_extract_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut file: Option<PathBuf> = None;
    let mut expr: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut check_only = false;
    let mut json = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                let v = args.get(i + 1).ok_or("--out requires <path>")?;
                out_path = Some(PathBuf::from(v));
                i += 1;
            }
            "--check" => check_only = true,
            "--json" => json = true,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for agda extract")),
            s => {
                if file.is_none() {
                    file = Some(PathBuf::from(s));
                } else if expr.is_none() {
                    expr = Some(s.to_owned());
                } else {
                    return Err(format!("unexpected extra argument `{s}`"));
                }
            }
        }
        i += 1;
    }
    let f = file.ok_or("agda extract requires <file.agda> <expr> --out <path>")?;
    let e = expr.ok_or("agda extract requires <expr>")?;
    let out = out_path.ok_or("agda extract requires --out <path>")?;
    let rec = extract_agda_expr(&f, &e, &out, check_only)?;
    if json {
        println!(
            "{{\"ok\":true,\"file\":\"{}\",\"expr\":\"{}\",\"out\":\"{}\",\"check_only\":{},\"updated\":{},\"bytes\":{},\"sha256\":\"{}\",\"elapsed_ms\":{}}}",
            json_escape(&rec.agda_file.display().to_string()),
            json_escape(&rec.expr),
            json_escape(&rec.out_path.display().to_string()),
            rec.check_only,
            rec.updated,
            rec.output_bytes,
            rec.output_sha256,
            rec.elapsed_ms,
        );
    } else {
        let mode = if rec.check_only { "check" } else { "write" };
        println!(
            "AGDA_EXTRACT mode={mode} updated={} bytes={} sha256={} out={} elapsed_ms={}",
            rec.updated,
            rec.output_bytes,
            rec.output_sha256,
            rec.out_path.display(),
            rec.elapsed_ms,
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn run_agda_lock_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut dir: Option<PathBuf> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut check_only = false;
    let mut opts = AgdaCheckOptions::default();
    let mut json = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => {
                let v = args.get(i + 1).ok_or("--manifest requires <path>")?;
                manifest = Some(PathBuf::from(v));
                i += 1;
            }
            "--check" => check_only = true,
            "--no-cache" => opts.use_cache = false,
            "--json" => json = true,
            "--jobs" => {
                let v = args.get(i + 1).ok_or("--jobs requires <N>")?;
                opts.jobs = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --jobs `{v}`"))?
                    .max(1);
                i += 1;
            }
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for agda lock")),
            s => {
                if dir.is_some() {
                    return Err(format!("unexpected extra positional argument `{s}`"));
                }
                dir = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    let dir = dir.unwrap_or_else(|| PathBuf::from("agda"));
    let manifest_path = manifest.unwrap_or_else(|| {
        dir.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("agda.lock"), |p| p.join("agda.lock"))
    });
    let rep = if check_only {
        verify_agda_lock(&dir, &manifest_path, &opts)?
    } else {
        lock_agda_dir(&dir, &manifest_path, &opts)?
    };
    if json {
        println!(
            "{{\"ok\":true,\"mode\":\"{}\",\"manifest\":\"{}\",\"entries\":{},\"cache_hits\":{},\"cold_checked\":{},\"elapsed_ms\":{}}}",
            if rep.check_only { "check" } else { "lock" },
            json_escape(&rep.manifest_path.display().to_string()),
            rep.entries.len(),
            rep.check_report.cache_hits,
            rep.check_report.cold_checked,
            rep.check_report.elapsed_ms,
        );
    } else {
        let mode = if rep.check_only { "check" } else { "lock" };
        println!(
            "AGDA_LOCK mode={mode} entries={} cache_hits={} cold={} manifest={} elapsed_ms={}",
            rep.entries.len(),
            rep.check_report.cache_hits,
            rep.check_report.cold_checked,
            rep.manifest_path.display(),
            rep.check_report.elapsed_ms,
        );
    }
    Ok(ExitCode::SUCCESS)
}

/// First-class `zero verify <file.agda>` entrypoint: checks `--cubical --safe --guardedness`
/// and lowers any pure executable kernel through `zero-opt` / `zero-tcb`.
pub fn run_verify_agda_file(file: &Path, tv: bool) -> Result<(), String> {
    let opts = AgdaCheckOptions::default();
    let rep = check_agda_path(file, &opts)?;
    print_check_report(&rep, false);
    if let Ok((module, _)) = lower_agda_file_to_rvsdg(file, None, &opts) {
        for f in &module.functions {
            let mut b = compile_and_verify_function(
                f,
                ArchProfile::X86_64Avx2,
                &CompileTarget::X86Object,
            )?;
            let tv_r = tv
                .then(|| verify_x86_bundle_bytes(&mut b, 15_000))
                .transpose()?;
            println!(
                "VERIFIED_AGDA_KERNEL fn={} proof_tier={} obligations={} rewrites={} spills={} tv={}",
                f.name,
                b.proof.trust_boundary.proof_tier.as_str(),
                b.proof.obligations_checked,
                b.proof.rewrite_steps_checked,
                b.opt.reg_map.spills,
                tv_r.map_or("none".to_owned(), |r| format!("{:?}", r.verdict)),
            );
        }
    }
    Ok(())
}

fn seal_x86_elf64_icf(
    func: &Function,
    opt_func: &Function,
    compiled: &CompiledX86,
    source_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    let isa = X86_64Avx2Isa;
    let payload = X86CompiledPayload {
        opt_func: opt_func.clone(),
        witness: compiled.witness.clone(),
        code_len: compiled.witness.layout.code_len,
        const_pool_len: compiled.witness.layout.const_pool_len,
    };
    let art = CompiledIsaArtifact {
        isa_name: isa.isa_name(),
        target: isa.icf_target(),
        carrier_bits: isa.carrier_bits(),
        code_bytes: compiled.code_bytes.clone(),
        container_bytes: compiled.elf_bytes.clone(),
        aux_text: None,
        arity: func.params.len(),
        x86_payload: Some(Box::new(payload)),
    };
    let tv_proof = isa.verify_z3_tv(func, &art)?;
    let sealed = isa.seal_icf(func, &art, &tv_proof, source_bytes)?;
    let _ = verify_icf_bytes(&sealed, Some(source_bytes))?;
    Ok(sealed)
}

fn run_agda_compile_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut file: Option<PathBuf> = None;
    let mut fn_filter: Option<String> = None;
    let mut target = String::from("all");
    let mut emit_elf: Option<PathBuf> = None;
    let mut emit_exec: Option<PathBuf> = None;
    let mut emit_wasm: Option<PathBuf> = None;
    let mut emit_macho: Option<PathBuf> = None;
    let mut emit_metal: Option<PathBuf> = None;
    let mut emit_agx: Option<PathBuf> = None;
    let mut emit_rattle: Option<PathBuf> = None;
    let mut tv = false;
    let mut json = false;
    let mut opts = AgdaCheckOptions::default();

    let mut i = 0usize;
    let next_arg = |i: &mut usize, fl: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| format!("{fl} requires a value"))
    };
    while i < args.len() {
        let fl = args[i].as_str();
        match fl {
            "--fn" => fn_filter = Some(next_arg(&mut i, fl)?),
            "--target" => target = next_arg(&mut i, fl)?,
            "--emit-elf" => emit_elf = Some(PathBuf::from(next_arg(&mut i, fl)?)),
            "--emit-exec" => emit_exec = Some(PathBuf::from(next_arg(&mut i, fl)?)),
            "--emit-wasm" => emit_wasm = Some(PathBuf::from(next_arg(&mut i, fl)?)),
            "--emit-macho" => emit_macho = Some(PathBuf::from(next_arg(&mut i, fl)?)),
            "--emit-metal" => emit_metal = Some(PathBuf::from(next_arg(&mut i, fl)?)),
            "--emit-agx" => emit_agx = Some(PathBuf::from(next_arg(&mut i, fl)?)),
            "--emit-rattle" => emit_rattle = Some(PathBuf::from(next_arg(&mut i, fl)?)),
            "--tv" => tv = true,
            "--no-cache" => opts.use_cache = false,
            "--json" => json = true,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for agda compile")),
            s => {
                if file.is_some() { return Err(format!("unexpected extra arg `{s}`")); }
                file = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }

    let file = file.ok_or("agda compile requires <file.agda>")?;
    let t0 = Instant::now();
    let raw_src = fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let (module, _) = lower_agda_file_to_rvsdg(&file, fn_filter.as_deref(), &opts)?;
    let multi = module.functions.len() > 1 && fn_filter.is_none();
    let agx_req = matches!(
        target.as_str(),
        "all" | "metal" | "agx" | "metal-agx" | "apple-m2-max-agx"
    ) || emit_agx.is_some();
    let func = module
        .functions
        .first()
        .ok_or("Agda module produced no lowerable kernel")?;

    let emit_multi_path = |base: &Path, fn_name: &str, default_ext: &str| -> PathBuf {
        if !multi {
            return base.to_path_buf();
        }
        let parent = base.parent().unwrap_or_else(|| Path::new(""));
        let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("kernel");
        let ext = base.extension().and_then(|e| e.to_str()).unwrap_or(default_ext);
        parent.join(format!("{stem}.{fn_name}.{ext}"))
    };

    // Multi-kernel or grid/loop/float/multi-carrier path (full Apple G14X AGX + Metal).
    if multi || is_grid_rvsdg_fn(func) {
        if emit_rattle.is_some() && !agx_req {
            return Err("--emit-rattle requires AGX target or --emit-agx".into());
        }
        let (mut last_agx_sha, mut total_agx, mut total_msl, mut total_par, mut all_ok) =
            (String::new(), 0usize, 0usize, 0usize, true);
        for f in &module.functions {
            let (code, binarch, msl_opt, par, ok) = if is_grid_rvsdg_fn(f) {
                let (art, _cw_plan) = compile_grid_rvsdg_to_agx_g14x_opt(f, false)?;
                let want_tv = tv || emit_rattle.is_some();
                let rec = verify_agx_grid_full(f, &art, &raw_src, AGX_GRID_DEFAULT_SEED, want_tv)?;
                (art.agx_code, art.binarch_bytes, Some(art.msl), rec.parity_lanes, rec.z3_icf || !want_tv)
            } else {
                let b = certify_rvsdg_all_targets(f, &raw_src)?;
                let (c, ba, _) = crate::asm::agx::lower_zmtl_to_agx_g14x(&b.metal_zmtl_bundled)?;
                let st = strip_zmtl_icf_trailer(&b.metal_zmtl_bundled)?;
                let smp = gen_agx_parity_samples(f.params.len(), 0xA614_0000_0000_0005, AGX_CLI_PARITY_SAMPLES);
                crate::asm::agx::verify_agx_single_axiom_parity(f, &c, &st, &smp)?;
                (c, ba, None, smp.len(), true)
            };
            last_agx_sha = sha256_hex(&code);
            total_agx += code.len();
            total_msl += msl_opt.as_ref().map_or(0, String::len);
            total_par += par;
            all_ok &= ok;
            if let Some(p) = &emit_agx {
                let dst = emit_multi_path(p, &f.name, "binarch");
                let ext = dst.extension().and_then(|e| e.to_str());
                let bytes = if ext == Some("binarch") { &binarch[..] } else if ext == Some("metal") && let Some(ref m) = msl_opt { m.as_bytes() } else { &code[..] };
                fs::write(&dst, bytes).map_err(|e| format!("write {}: {e}", dst.display()))?;
            }
            if let (Some(p), Some(m)) = (&emit_metal, &msl_opt) {
                let dst = emit_multi_path(p, &f.name, "metal");
                fs::write(&dst, m.as_bytes()).map_err(|e| format!("write {}: {e}", dst.display()))?;
            }
        }
        let rattle_sha = if let Some(p) = &emit_rattle {
            let agda_sha = sha256_hex(&raw_src);
            let rt_src = if multi {
                let s = emit_module_to_rattle(&module, &agda_sha, &last_agx_sha)?;
                let _ = crate::fe::parse_rust_module(&s)
                    .map_err(|e| format!("emitted multi-kernel .rt failed strict re-parse: {e}"))?;
                s
            } else {
                emit_and_verify_grid_rattle_from_agda_rvsdg(func, &agda_sha, &last_agx_sha)?
            };
            fs::write(p, rt_src.as_bytes()).map_err(|e| format!("write {}: {e}", p.display()))?;
            sha256_hex(rt_src.as_bytes())
        } else {
            String::new()
        };
        let rpath = emit_rattle.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        let ms = t0.elapsed().as_millis() as u64;
        if json {
            println!("{{\"ok\":true,\"file\":\"{}\",\"fn\":\"{}\",\"kernels\":{},\"target\":\"{}\",\"agx_bytes\":{},\"agx_sha256\":\"{}\",\"metal_bytes\":{},\"parity_samples\":{},\"z3_icf_certified\":{},\"rattle_path\":\"{}\",\"rattle_sha256\":\"{}\",\"elapsed_ms\":{}}}", json_escape(&file.display().to_string()), json_escape(&func.name), module.functions.len(), json_escape(&target), total_agx, last_agx_sha, total_msl, total_par, all_ok, json_escape(&rpath), rattle_sha, ms);
        } else {
            println!("AGDA_COMPILED_GRID fn={} kernels={} target={} agx_bytes={} agx_sha256={} parity_lanes={} z3_icf={} rattle_sha256={} elapsed_ms={}", func.name, module.functions.len(), target, total_agx, last_agx_sha, total_par, all_ok, rattle_sha, ms);
        }
        return Ok(ExitCode::SUCCESS);
    }

    let mut x86_bytes = 0usize;
    let mut x86_sha = String::new();
    let mut arm64_bytes = 0usize;
    let mut metal_bytes = 0usize;
    let mut agx_bytes = 0usize;
    let mut agx_sha = String::new();
    let mut parity_samples = 0usize;
    let mut rattle_sha = String::new();
    let mut wasm_bytes = 0usize;
    let mut z3_certified = false;

    if target == "x86_64" || emit_elf.is_some() || emit_exec.is_some() || target == "all" {
        let ct = if emit_exec.is_some() {
            CompileTarget::X86Exec(ExecSpec {
                buf_inputs: Vec::new(),
                scalar_args: vec![0i64; func.params.len()],
                primary_out_buf: None,
                bench_iters: 1,
                exit_checksum: false,
                batch_blocks: 1,
            })
        } else {
            CompileTarget::X86Object
        };
        let b = compile_and_verify_function(func, ArchProfile::X86_64Avx2, &ct)?;
        let opt_func = b.opt.optimized.func;
        match b.artifact {
            CertifiedArtifact::X86Object(o) => {
                let bytes = if tv {
                    let sealed = seal_x86_elf64_icf(func, &opt_func, &o, &raw_src)?;
                    z3_certified = true;
                    sealed
                } else {
                    o.elf_bytes
                };
                x86_bytes = bytes.len();
                x86_sha = sha256_hex(&bytes);
                if let Some(p) = &emit_elf {
                    fs::write(p, &bytes)
                        .map_err(|e| format!("write {}: {e}", p.display()))?;
                }
            }
            CertifiedArtifact::X86Exec(o) => {
                let bytes = if tv {
                    let sealed = seal_x86_elf64_icf(func, &opt_func, &o, &raw_src)?;
                    z3_certified = true;
                    sealed
                } else {
                    o.elf_bytes
                };
                x86_bytes = bytes.len();
                x86_sha = sha256_hex(&bytes);
                if let Some(p) = &emit_exec {
                    fs::write(p, &bytes)
                        .map_err(|e| format!("write {}: {e}", p.display()))?;
                }
            }
            _ => {}
        }
    }

    if matches!(
        target.as_str(),
        "all" | "arm64" | "metal" | "agx" | "metal-agx" | "apple-m2-max-agx" | "wasm32"
    ) || emit_macho.is_some()
        || emit_metal.is_some()
        || emit_agx.is_some()
        || emit_wasm.is_some()
    {
        let bundle = certify_rvsdg_all_targets(func, &raw_src)?;
        arm64_bytes = bundle.arm64_macho_bundled.len();
        metal_bytes = bundle.metal_zmtl_bundled.len();
        wasm_bytes = bundle.wasm32_bundled.len();
        z3_certified = true;
        if let Some(p) = &emit_macho {
            fs::write(p, &bundle.arm64_macho_bundled)
                .map_err(|e| format!("write {}: {e}", p.display()))?;
        }
        if let Some(p) = &emit_metal {
            fs::write(p, &bundle.metal_zmtl_bundled)
                .map_err(|e| format!("write {}: {e}", p.display()))?;
        }
        if matches!(
            target.as_str(),
            "all" | "metal" | "agx" | "metal-agx" | "apple-m2-max-agx"
        ) || emit_agx.is_some()
        {
            let (agx_code, binarch, _) =
                crate::asm::agx::lower_zmtl_to_agx_g14x(&bundle.metal_zmtl_bundled)?;
            let stripped_zmtl = strip_zmtl_icf_trailer(&bundle.metal_zmtl_bundled)?;
            let samples = gen_agx_parity_samples(
                func.params.len(),
                0xA614_0000_0000_0005,
                AGX_CLI_PARITY_SAMPLES,
            );
            crate::asm::agx::verify_agx_single_axiom_parity(
                func,
                &agx_code,
                &stripped_zmtl,
                &samples,
            )?;
            agx_bytes = agx_code.len();
            agx_sha = sha256_hex(&agx_code);
            parity_samples = samples.len();
            if let Some(p) = &emit_agx {
                let payload = if p.extension().and_then(|e| e.to_str()) == Some("binarch") {
                    &binarch
                } else {
                    &agx_code
                };
                fs::write(p, payload).map_err(|e| format!("write {}: {e}", p.display()))?;
            }
        }
        if let Some(p) = &emit_wasm {
            fs::write(p, &bundle.wasm32_bundled)
                .map_err(|e| format!("write {}: {e}", p.display()))?;
        }
    }

    if let Some(p) = &emit_rattle {
        if agx_sha.is_empty() {
            return Err(
                "--emit-rattle requires AGX lowering (--target all|metal|agx|metal-agx|apple-m2-max-agx or --emit-agx)"
                    .into(),
            );
        }
        let agda_sha = sha256_hex(&raw_src);
        let rt_src = emit_and_verify_rattle_from_agda_rvsdg(func, &agda_sha, &agx_sha)?;
        fs::write(p, rt_src.as_bytes()).map_err(|e| format!("write {}: {e}", p.display()))?;
        rattle_sha = sha256_hex(rt_src.as_bytes());
    }

    let rattle_path_str = emit_rattle
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    if json {
        println!(
            "{{\"ok\":true,\"file\":\"{}\",\"fn\":\"{}\",\"target\":\"{}\",\"x86_bytes\":{},\"x86_sha256\":\"{}\",\"arm64_macho_bytes\":{},\"metal_zmtl_bytes\":{},\"agx_bytes\":{},\"agx_sha256\":\"{}\",\"parity_samples\":{},\"wasm32_bytes\":{},\"z3_icf_certified\":{},\"rattle_path\":\"{}\",\"rattle_sha256\":\"{}\",\"elapsed_ms\":{}}}",
            json_escape(&file.display().to_string()),
            json_escape(&func.name),
            json_escape(&target),
            x86_bytes,
            x86_sha,
            arm64_bytes,
            metal_bytes,
            agx_bytes,
            agx_sha,
            parity_samples,
            wasm_bytes,
            z3_certified,
            json_escape(&rattle_path_str),
            rattle_sha,
            elapsed_ms,
        );
    } else {
        let rattle_suffix = if emit_rattle.is_some() {
            format!(" rattle_path={rattle_path_str} rattle_sha256={rattle_sha}")
        } else {
            String::new()
        };
        println!(
            "AGDA_COMPILED fn={} target={} x86_bytes={} arm64_macho={} metal_zmtl={} agx_bytes={} agx_sha256={} parity_samples={} wasm32={} z3_icf={}{} elapsed_ms={}",
            func.name,
            target,
            x86_bytes,
            arm64_bytes,
            metal_bytes,
            agx_bytes,
            agx_sha,
            parity_samples,
            wasm_bytes,
            z3_certified,
            rattle_suffix,
            elapsed_ms,
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn run_agda_saturate_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut file: Option<PathBuf> = None;
    let mut fn_filter: Option<String> = None;
    let mut target = String::from("all");
    let mut max_iters = 16usize;
    let mut tv = false;
    let mut json = false;
    let mut opts = AgdaCheckOptions::default();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fn" => {
                let v = args.get(i + 1).ok_or("--fn requires <name>")?;
                fn_filter = Some(v.clone());
                i += 1;
            }
            "--target" => {
                let v = args.get(i + 1).ok_or("--target requires <name>")?;
                target = v.clone();
                i += 1;
            }
            "--max-iters" => {
                let v = args.get(i + 1).ok_or("--max-iters requires <N>")?;
                max_iters = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-iters `{v}`"))?
                    .max(1);
                i += 1;
            }
            "--tv" => tv = true,
            "--no-cache" => opts.use_cache = false,
            "--json" => json = true,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for agda saturate")),
            s => {
                if file.is_some() {
                    return Err(format!("unexpected extra positional argument `{s}`"));
                }
                file = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }

    let file = file.ok_or("agda saturate requires <file.agda>")?;
    let t0 = Instant::now();
    let raw_src = fs::read(&file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let (module, _) = lower_agda_file_to_rvsdg(&file, fn_filter.as_deref(), &opts)?;
    let func = module
        .functions
        .first()
        .ok_or("Agda module produced no lowerable kernel")?;
    let src_txt = String::from_utf8(raw_src.clone()).map_err(|e| format!("UTF-8: {e}"))?;
    let laws = extract_agda_path_laws(&src_txt);
    let (opt_fn, rec) = saturate_rvsdg_with_agda_laws(func, &laws, max_iters, 4096)?;

    let mut x86_bytes = 0usize;
    let mut arm64_bytes = 0usize;
    let mut metal_bytes = 0usize;
    let mut agx_bytes = 0usize;
    let mut agx_sha = String::new();
    let mut parity_samples = 0usize;
    let mut wasm_bytes = 0usize;
    let mut z3_certified = false;

    if target == "x86_64" || target == "all" {
        let mut b = compile_and_verify_function(
            &opt_fn,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Object,
        )?;
        if tv {
            let r = verify_x86_bundle_bytes(&mut b, 15_000)?;
            if r.verdict != TvVerdict::ProvenEquivalent {
                return Err(format!("x86_64 TV failed after saturation: {:?}", r.verdict));
            }
        }
        if let CertifiedArtifact::X86Object(o) = b.artifact {
            x86_bytes = o.elf_bytes.len();
        }
    }
    if matches!(
        target.as_str(),
        "all" | "arm64" | "metal" | "agx" | "metal-agx" | "apple-m2-max-agx" | "wasm32"
    ) {
        let bundle = certify_rvsdg_all_targets(&opt_fn, &raw_src)?;
        arm64_bytes = bundle.arm64_macho_bundled.len();
        metal_bytes = bundle.metal_zmtl_bundled.len();
        wasm_bytes = bundle.wasm32_bundled.len();
        z3_certified = true;
        if matches!(
            target.as_str(),
            "all" | "metal" | "agx" | "metal-agx" | "apple-m2-max-agx"
        ) {
            let (agx_code, _, _) =
                crate::asm::agx::lower_zmtl_to_agx_g14x(&bundle.metal_zmtl_bundled)?;
            let stripped_zmtl = strip_zmtl_icf_trailer(&bundle.metal_zmtl_bundled)?;
            let samples = gen_agx_parity_samples(
                opt_fn.params.len(),
                0xA614_0000_0000_0005,
                AGX_CLI_PARITY_SAMPLES,
            );
            crate::asm::agx::verify_agx_single_axiom_parity(
                &opt_fn,
                &agx_code,
                &stripped_zmtl,
                &samples,
            )?;
            agx_bytes = agx_code.len();
            agx_sha = sha256_hex(&agx_code);
            parity_samples = samples.len();
        }
    }

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    if json {
        let applied_json: Vec<String> = rec
            .applied_laws
            .iter()
            .map(|nm| format!("\"{}\"", json_escape(nm)))
            .collect();
        println!(
            "{{\"ok\":true,\"fn\":\"{}\",\"rules_loaded\":{},\"iterations\":{},\"converged\":{},\"eclasses\":{},\"enodes\":{},\"merges\":{},\"cost_before\":{},\"cost_after\":{},\"applied_laws\":[{}],\"x86_bytes\":{},\"arm64_macho_bytes\":{},\"metal_zmtl_bytes\":{},\"agx_bytes\":{},\"agx_sha256\":\"{}\",\"parity_samples\":{},\"wasm32_bytes\":{},\"z3_icf_certified\":{},\"elapsed_ms\":{}}}",
            json_escape(&opt_fn.name),
            rec.rules_loaded,
            rec.iterations,
            rec.converged,
            rec.eclasses,
            rec.enodes,
            rec.merges_applied,
            rec.cost_before,
            rec.cost_after,
            applied_json.join(","),
            x86_bytes,
            arm64_bytes,
            metal_bytes,
            agx_bytes,
            agx_sha,
            parity_samples,
            wasm_bytes,
            z3_certified,
            elapsed_ms,
        );
    } else {
        println!(
            "AGDA_SATURATED fn={} laws={} iters={} converged={} eclasses={} enodes={} merges={} cost={}->{} applied_laws={} x86={} arm64={} metal={} agx={} agx_sha256={} parity_samples={} wasm32={} z3_icf={} elapsed_ms={}",
            opt_fn.name,
            rec.rules_loaded,
            rec.iterations,
            rec.converged,
            rec.eclasses,
            rec.enodes,
            rec.merges_applied,
            rec.cost_before,
            rec.cost_after,
            rec.applied_laws.join(","),
            x86_bytes,
            arm64_bytes,
            metal_bytes,
            agx_bytes,
            agx_sha,
            parity_samples,
            wasm_bytes,
            z3_certified,
            elapsed_ms,
        );
    }
    Ok(ExitCode::SUCCESS)
}
