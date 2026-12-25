// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Native Apple M2 Max G14X AGX CLI target handler and shared CLI usage text.
//!
//! Routes `--target agx|metal-agx|apple-m2-max-agx` and `--emit-agx <path>` seamlessly
//! through `zero compile` and `zero verify` for `.rs`, `.rt`, and `.agda` sources.

use std::fs;
use std::path::Path;

use crate::asm::agx::{
    AGX_GRID_DEFAULT_SEED, AgxGridVerifyReceipt, CompiledAgxArtifact, CompiledAgxGridArtifact,
    compile_grid_rvsdg_to_agx_g14x_opt, compile_rvsdg_to_agx_g14x, splitmix64_next,
    verify_agx_grid_full, verify_agx_single_axiom_parity,
};
use crate::asm::agx::grid_verify::gpu_sr_for_param_name;
use crate::ir::host_effect::is_gpu_intrinsic_tag;
use crate::ir::{ElemTy, Function, Op, RvsdgModule};
use crate::opt::try_auto_lift_plain_loop_to_gpu;

pub const ZERO_USAGE: &str = "Usage:\n  \
 zero [build] [--dev|--release] [--portable] [--locked] [-p <pkg>] [--manifest-path <path>] [--target-dir <dir>] [--fp-contract=tree-fma-bound|strict] [--bin <name>] [--features <f1,f2>] [--no-default-features]\n  \
 zero run [--dev|--release] [--portable] [--locked] [-p <pkg>] [--manifest-path <path>] [--target-dir <dir>] [--fp-contract=tree-fma-bound|strict] [--bin <name>] [-- <args...>]\n  \
 zero test [--dev|--release] [--portable] [--locked] [--lib] [-p <pkg>] [--manifest-path <path>] [--target-dir <dir>] [--fp-contract=tree-fma-bound|strict] [<filter>] [-- <test_args...>]\n  \
 zero verify <file.rs|file.rt|file.agda> [--frontend fast|mir] [--target agx|metal|metal-agx|apple-m2-max-agx] [--tv] [--fp-contract=strict|tree-fma-bound]\n  \
 zero verify-icf <binary> [--source <file>] [--json | --format json|text]\n  \
 zero compile <file.rs|file.rt|file.agda> [--frontend fast|mir] [--emit-elf <out.o>] [--emit-exec <out>] [--emit-wasm <out.wasm>] [--emit-sbpf <out.so>] [--emit-agx <out.agx|.binarch|.metal>] [--target agx|metal|metal-agx|apple-m2-max-agx|sbpf|sbf-solana-solana|x86_64-unknown-linux-musl|aarch64-unknown-linux-musl|aarch64-apple-darwin|wasm32-unknown-unknown] [--sbpf-em sbpf|bpf] [--bench] [--tv] [--fp-contract=strict|tree-fma-bound]\n  \
 zero agda <check|eval|extract|lock|compile|saturate> [args...] (first-class Cubical Agda toolchain)\n  \
 zero rattle simd-opt <file.rt|file.rs|dir> [--isa <all|x86_64|avx512|arm64|agx|wasm32|sbpf>] [--no-tv] [--emit-basin-agda <out.agda>] [--emit-basin-rattle <out.rt>] [--json]\n  \
 zero rattle compile <file.rs|file.rt|crate_dir> [--target auto|x86_64|metal|agx] [--emit-elf <out.o>] [--emit-agx <out.metal|.agx|.binarch>] [--emit-rattle <out.rt>] [--fp-contract=tree-fma-bound|strict] [--no-tv] [--json]\n  \
 zero rattle run <file.rt|file.rs> [--target auto|metal|agx|x86_64] [--fp-contract=strict|fast-fma|fast-approx] [--uniforms <k=v,...>] [--inputs <csv>] [--emit-agx <out.binarch>] [--grid <u32>] [--tg <u32>] [--live-metal --dispatch-bin <abs>] [--json]\n  \
 zero rattle build <crate_dir> [--dev|--release] [--portable]\n  \
 zero rattle [prove|audit|verify] <file.rt|file.agda|dir> [--no-tv] [--emit-rattle <out.rt>] [--emit-agx <out.agx|.binarch|.metal>] [--json]\n  \
 zero mir <file.rs|file.rt>\n  \
 zero audit <path>... [--json] [--no-ledger] [--quiet] [--exclude-cfg-test] [--audit-external] [--emit-debt-baseline <out.tsv>] [--soc2] [--maat-lint-js <path>] [--emit-soc2-sql <out.sql>] [--publish-soc2 <url>]\n  \
 zero emit-archive --src <path> --out <dir> [--lib-name <name>] [--tv] [--cargo-directives] [--whole-module] [--fn <name>]\n  \
 zero cargo [--fp-contract=strict|tree-fma-bound] <build|run|test|bench> [args...] (legacy Cargo wrapper)\n  \
 zero agda-sync [--check] [--root <dir>]\n  \
 zero check-tcb [--full-chain] [--format md|json|text]\n  \
 zero --catalyze <dir|file.rt> [--audit-external] [--format md|json|text]\n  \
 zero --deps <crate_dir> [--audit-external] [--format md|json|text]\n  \
 zero --audit-external <dir> [--format md|json|text]\n  \
 zero --perf <dir> [--audit-external] [--format md|json|text]\n  \
 zero --zipf-profile <path1> [path2...] [--audit-external] [--format md|text|json]\n  \
 zero --fuzz-tv --seed <u64|0xhex> --count <N> [--z3-timeout-ms <ms>] [--format md|json|text]\n  \
 zero --h2h-bench [--zero-cc-bin <path>] [--format md|json|text]\n  \
 zero --h2h-zipf [--strict-simd] [--zero-cc-bin <path>] [--format md|json|text]\n  \
 zero --h2h-soma-replay [<dir>] [--format md|json|text]\n  \
 zero --soma-exec <dir> [--closed-loop-audit] [--format md|json|text]\n  \
 zero --closed-loop-audit [<dir>] [--format md|json|text]\n  \
 zero --scorecard [--corpus <dir>] [--zero-cc-bin <path>] [--seed <u64|0xhex>] [--count <N>] [--format md|json|text]\n  \
 zero --corpus-funnel <dir> [--format md|json|text]\n  \
 zero --fuzz-monoid-tv --seed <u64|0xhex> [--count <N>] [--format md|json|text]\n  \
 zero --commutator-audit [--seed <u64|0xhex>] [--format md|json|text]\n  \
 zero --harvest-bench <dir> [--seed <u64>] [--self-check] [--format md|json|text]\n  \
 zero --replay-bench [--corpus <dir>] [--seed <u64>] [--self-check] [--format md|json|text]\n  \
 zero --version";

/// Number of deterministic SplitMix64 vectors checked by `zero compile/verify --target agx`.
pub const AGX_CLI_PARITY_SAMPLES: usize = 32;

/// Generate deterministic SplitMix64 `u32` input vectors for Single Axiom Law parity checks.
pub fn gen_agx_parity_samples(arity: usize, seed: u64, count: usize) -> Vec<Vec<u32>> {
    let mut rng = seed;
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let mut row = Vec::with_capacity(arity);
        for _ in 0..arity {
            let v = match idx {
                0 => 0u32,
                1 => 1u32,
                2 => u32::MAX,
                _ => splitmix64_next(&mut rng) as u32,
            };
            row.push(v);
        }
        out.push(row);
    }
    out
}

/// Compile and verify the primary function of `module` for Apple M2 Max G14X AGX.
pub fn compile_module_agx(
    module: &RvsdgModule,
    source_bytes: &[u8],
    certify_z3: bool,
) -> Result<(CompiledAgxArtifact, usize), String> {
    let func = module
        .functions
        .first()
        .ok_or("module contains no functions for AGX target")?;
    let art = compile_rvsdg_to_agx_g14x(func, source_bytes, certify_z3)?;
    let samples = gen_agx_parity_samples(func.params.len(), 0xA614_0000_0000_0005, AGX_CLI_PARITY_SAMPLES);
    verify_agx_single_axiom_parity(func, &art.agx_code, &art.zmtl_bytes, &samples)?;
    Ok((art, samples.len()))
}

fn is_grid_or_loop_kernel(func: &Function) -> bool {
    if !func.bufs.is_empty() || func.regions.len() > 1 {
        return true;
    }
    if func.params.iter().any(|p| gpu_sr_for_param_name(&p.name).is_some()) {
        return true;
    }
    if func.nodes.iter().any(|n| match n.op {
        Op::HostEffect { op_tag, .. } => is_gpu_intrinsic_tag(op_tag),
        _ => false,
    }) {
        return true;
    }
    let ret_bv64 = func.return_tys.len() == 1
        && matches!(func.return_tys[0], ElemTy::I64 | ElemTy::U64);
    let params_bv64 = func
        .params
        .iter()
        .all(|p| p.buf.is_none() && matches!(p.ty, ElemTy::I64 | ElemTy::U64));
    !(ret_bv64 && params_bv64)
}

fn emit_path_for_fn(base: &Path, fn_name: &str, multi: bool, default_ext: &str) -> std::path::PathBuf {
    if !multi {
        return base.to_path_buf();
    }
    if base.is_dir() {
        return base.join(format!("{fn_name}.{default_ext}"));
    }
    let parent = base.parent().unwrap_or_else(|| Path::new(""));
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("kernel");
    let ext = base
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or(default_ext);
    parent.join(format!("{stem}.{fn_name}.{ext}"))
}

fn write_agx_grid_output(
    art: &CompiledAgxGridArtifact,
    receipt: &AgxGridVerifyReceipt,
    target: &str,
    emit_agx: Option<&Path>,
) -> Result<(), String> {
    let zicf_hex = receipt.zicf_sha256_hex();
    if let Some(p) = emit_agx {
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        let (fmt, payload): (&str, &[u8]) = match ext {
            "binarch" => ("binarch", &art.binarch_bytes),
            "metal" | "msl" => ("msl", art.msl.as_bytes()),
            _ => ("raw-g14x", &art.agx_code),
        };
        fs::write(p, payload).map_err(|e| format!("write {}: {e}", p.display()))?;
        println!(
            "COMPILED_AGX_GRID fn={} target={} path={} format={} agx_bytes={} binarch_bytes={} msl_bytes={} insns={} bufs={} uniforms={} loops={} branches={} gid_x={} gid_y={} z3_icf={} proof_tier={} complete={} parity_lanes={} zicf_sha256={}",
            art.fn_name,
            target,
            p.display(),
            fmt,
            art.agx_code.len(),
            art.binarch_bytes.len(),
            art.msl.len(),
            art.agx_insn_count,
            art.buffer_count,
            art.uniform_params.len(),
            art.loop_count,
            art.branch_count,
            art.uses_gid_x,
            art.uses_gid_y,
            receipt.z3_icf,
            receipt.proof_tier(),
            receipt.complete_for_all_inputs,
            receipt.parity_lanes,
            zicf_hex
        );
    } else {
        println!(
            "COMPILED_AGX_GRID fn={} target={} agx_bytes={} binarch_bytes={} msl_bytes={} insns={} bufs={} uniforms={} loops={} branches={} gid_x={} gid_y={} z3_icf={} proof_tier={} complete={} parity_lanes={} zicf_sha256={}",
            art.fn_name,
            target,
            art.agx_code.len(),
            art.binarch_bytes.len(),
            art.msl.len(),
            art.agx_insn_count,
            art.buffer_count,
            art.uniform_params.len(),
            art.loop_count,
            art.branch_count,
            art.uses_gid_x,
            art.uses_gid_y,
            receipt.z3_icf,
            receipt.proof_tier(),
            receipt.complete_for_all_inputs,
            receipt.parity_lanes,
            zicf_hex
        );
    }
    Ok(())
}

/// Handle `zero compile <file.rs|file.rt|file.agda> --target agx|metal-agx|apple-m2-max-agx [--emit-agx <path>] [--tv]`.
pub fn run_compile_agx(
    module: &RvsdgModule,
    file: &Path,
    target: &str,
    emit_agx: Option<&Path>,
    tv: bool,
) -> Result<(), String> {
    if module.functions.is_empty() {
        return Err("module contains no functions for AGX target".into());
    }
    let raw_src = fs::read(file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let multi = module.functions.len() > 1;
    for func in &module.functions {
        let auto_lift = try_auto_lift_plain_loop_to_gpu(func);
        if auto_lift.is_some() || is_grid_or_loop_kernel(func) {
            let target_f = auto_lift.as_ref().map_or(func, |lift| &lift.lifted);
            let (art, _cw_plan) = compile_grid_rvsdg_to_agx_g14x_opt(target_f, false)?;
            let receipt = verify_agx_grid_full(target_f, &art, &raw_src, AGX_GRID_DEFAULT_SEED, tv)?;
            let out_p = emit_agx.map(|p| emit_path_for_fn(p, &func.name, multi, "agx"));
            write_agx_grid_output(&art, &receipt, target, out_p.as_deref())?;
            continue;
        }
        let art = compile_rvsdg_to_agx_g14x(func, &raw_src, tv)?;
        let samples = gen_agx_parity_samples(
            func.params.len(),
            0xA614_0000_0000_0005,
            AGX_CLI_PARITY_SAMPLES,
        );
        verify_agx_single_axiom_parity(func, &art.agx_code, &art.zmtl_bytes, &samples)?;
        if let Some(base) = emit_agx {
            let p = emit_path_for_fn(base, &func.name, multi, "agx");
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            let is_binarch = p.extension().and_then(|e| e.to_str()) == Some("binarch");
            let payload = if is_binarch {
                &art.binarch_bytes
            } else {
                &art.agx_code
            };
            fs::write(&p, payload).map_err(|e| format!("write {}: {e}", p.display()))?;
            println!(
                "COMPILED_AGX fn={} target={} path={} format={} agx_bytes={} binarch_bytes={} zmtl_bytes={} insns={} z3_icf={} parity_samples={}",
                art.fn_name,
                target,
                p.display(),
                if is_binarch { "binarch" } else { "raw-g14x" },
                art.agx_code.len(),
                art.binarch_bytes.len(),
                art.zmtl_bundled.len(),
                art.agx_insn_count,
                art.z3_certified,
                samples.len()
            );
        } else {
            println!(
                "COMPILED_AGX fn={} target={} agx_bytes={} binarch_bytes={} zmtl_bytes={} insns={} z3_icf={} parity_samples={}",
                art.fn_name,
                target,
                art.agx_code.len(),
                art.binarch_bytes.len(),
                art.zmtl_bundled.len(),
                art.agx_insn_count,
                art.z3_certified,
                samples.len()
            );
        }
    }
    Ok(())
}

/// Handle `zero verify <file.rs|file.rt|file.agda> --target agx|metal-agx|apple-m2-max-agx [--tv]`.
pub fn run_verify_agx(
    module: &RvsdgModule,
    file: &Path,
    target: &str,
    tv: bool,
) -> Result<(), String> {
    if module.functions.is_empty() {
        return Err("module contains no functions for AGX target".into());
    }
    let raw_src = fs::read(file).map_err(|e| format!("read {}: {e}", file.display()))?;
    for func in &module.functions {
        let auto_lift = try_auto_lift_plain_loop_to_gpu(func);
        if auto_lift.is_some() || is_grid_or_loop_kernel(func) {
            let target_f = auto_lift.as_ref().map_or(func, |lift| &lift.lifted);
            let (art, _cw_plan) = compile_grid_rvsdg_to_agx_g14x_opt(target_f, false)?;
            let receipt = verify_agx_grid_full(target_f, &art, &raw_src, AGX_GRID_DEFAULT_SEED, tv)?;
            println!(
                "VERIFIED_AGX_GRID fn={} target={} agx_bytes={} binarch_bytes={} msl_bytes={} insns={} bufs={} uniforms={} loops={} branches={} gid_x={} gid_y={} z3_icf={} proof_tier={} complete={} parity_lanes={} zicf_sha256={}",
                art.fn_name,
                target,
                art.agx_code.len(),
                art.binarch_bytes.len(),
                art.msl.len(),
                art.agx_insn_count,
                art.buffer_count,
                art.uniform_params.len(),
                art.loop_count,
                art.branch_count,
                art.uses_gid_x,
                art.uses_gid_y,
                receipt.z3_icf,
                receipt.proof_tier(),
                receipt.complete_for_all_inputs,
                receipt.parity_lanes,
                receipt.zicf_sha256_hex()
            );
            continue;
        }
        let art = compile_rvsdg_to_agx_g14x(func, &raw_src, tv)?;
        let samples = gen_agx_parity_samples(
            func.params.len(),
            0xA614_0000_0000_0005,
            AGX_CLI_PARITY_SAMPLES,
        );
        verify_agx_single_axiom_parity(func, &art.agx_code, &art.zmtl_bytes, &samples)?;
        println!(
            "VERIFIED_AGX fn={} target={} agx_bytes={} binarch_bytes={} zmtl_bytes={} insns={} z3_icf={} parity_samples={}",
            art.fn_name,
            target,
            art.agx_code.len(),
            art.binarch_bytes.len(),
            art.zmtl_bundled.len(),
            art.agx_insn_count,
            art.z3_certified,
            samples.len()
        );
    }
    Ok(())
}
