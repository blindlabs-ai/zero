// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Native Apple M2 Max G14X AGX CLI target handler and shared CLI usage text.
//!
//! Routes `--target agx|metal-agx|apple-m2-max-agx` and `--emit-agx <path>` seamlessly
//! through `zero compile` and `zero verify` for `.rs`, `.rt`, and `.agda` sources.

use std::fs;
use std::path::Path;

use crate::asm::agx::{
    CompiledAgxArtifact, compile_rvsdg_to_agx_g14x, splitmix64_next,
    verify_agx_single_axiom_parity,
};
use crate::ir::RvsdgModule;

pub const ZERO_USAGE: &str = "Usage:\n  \
 zero [build] [--dev|--release] [--portable] [--locked] [-p <pkg>] [--manifest-path <path>] [--target-dir <dir>] [--fp-contract=tree-fma-bound|strict] [--bin <name>] [--features <f1,f2>] [--no-default-features]\n  \
 zero run [--dev|--release] [--portable] [--locked] [-p <pkg>] [--manifest-path <path>] [--target-dir <dir>] [--fp-contract=tree-fma-bound|strict] [--bin <name>] [-- <args...>]\n  \
 zero test [--dev|--release] [--portable] [--locked] [--lib] [-p <pkg>] [--manifest-path <path>] [--target-dir <dir>] [--fp-contract=tree-fma-bound|strict] [<filter>] [-- <test_args...>]\n  \
 zero verify <file.rs|file.rt|file.agda> [--frontend fast|mir] [--target agx|metal-agx|apple-m2-max-agx] [--tv] [--fp-contract=strict|tree-fma-bound]\n  \
 zero verify-icf <binary> [--source <file>] [--json | --format json|text]\n  \
 zero compile <file.rs|file.rt|file.agda> [--frontend fast|mir] [--emit-elf <out.o>] [--emit-exec <out>] [--emit-wasm <out.wasm>] [--emit-sbpf <out.so>] [--emit-agx <out.agx|.binarch>] [--target agx|metal-agx|apple-m2-max-agx|sbpf|sbf-solana-solana|x86_64-unknown-linux-musl|aarch64-unknown-linux-musl|aarch64-apple-darwin|wasm32-unknown-unknown] [--sbpf-em sbpf|bpf] [--bench] [--tv] [--fp-contract=strict|tree-fma-bound]\n  \
 zero agda <check|eval|extract|lock|compile|saturate> [args...] (first-class Cubical Agda toolchain)\n  \
 zero mir <file.rs|file.rt>\n  \
 zero audit <path> [--json]\n  \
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

/// Handle `zero compile <file.rs|file.rt|file.agda> --target agx|metal-agx|apple-m2-max-agx [--emit-agx <path>] [--tv]`.
pub fn run_compile_agx(
    module: &RvsdgModule,
    file: &Path,
    target: &str,
    emit_agx: Option<&Path>,
    tv: bool,
) -> Result<(), String> {
    let raw_src = fs::read(file).map_err(|e| format!("read {}: {e}", file.display()))?;
    let (art, parity_n) = compile_module_agx(module, &raw_src, tv)?;
    if let Some(p) = emit_agx {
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
        fs::write(p, payload).map_err(|e| format!("write {}: {e}", p.display()))?;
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
            parity_n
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
            parity_n
        );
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
    let raw_src = fs::read(file).map_err(|e| format!("read {}: {e}", file.display()))?;
    for func in &module.functions {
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
