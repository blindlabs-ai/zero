//! Live `zero-opt -> zero-asm -> zero-tcb::verify_all` + `X86Exec` vs `Function::eval`
//! replay engine with SplitMix64 counterfactual sensitivity assertions.

#![forbid(unsafe_code)]

use std::path::Path;
use std::time::{Duration, Instant};

use crate::asm::ExecSpec;
use crate::ir::{ArchProfile, AxiomId, ElemTy, Function, RegionKind};

use crate::cli::h2h_zipf::splitmix64;
use crate::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};

use super::super::consts::{DEFAULT_MAX_REPLAY_FNS, SOMA_REPLAY_SEED};
use super::super::types::{SomaReplayCandidate, SomaReplayReport, SomaReplayRow};
use super::branch_scan::count_inner_loop_cond_branches;
use super::discover::{
    discover_native_elf_candidates, resolve_replay_dir, scan_soma_denominator_stats,
};
use super::energy::{
    ENERGY_SOURCE_RAPL_HW, ENERGY_SOURCE_ZEN2_MODEL, compute_x86_energy_telemetry, rapl_delta_pj,
    read_rapl_energy_uj, select_energy_telemetry,
};

const BENCH_ITERS_SCALAR: u64 = 65_536;
const BENCH_ITERS_LOOP: u64 = 4_096;

#[derive(Clone)]
struct ReplayTrace {
    scalars: Vec<i64>,
    bufs_i64: Vec<Vec<i64>>,
    bufs_u8: Vec<Vec<u8>>,
    expected: u64,
}

pub(crate) fn gen_elem_val(ty: ElemTy, rng: &mut u64, attempt: usize) -> i64 {
    let r = splitmix64(rng);
    let v = match attempt {
        0..=15 => attempt as u64,
        16..=31 => r & 0x0F,
        32..=47 => r & 0xFFFF,
        _ => r,
    };
    match ty {
        ElemTy::Bool => i64::from((v & 1) != 0),
        ElemTy::U8 => (v & 0xFF) as i64,
        ElemTy::I8 => i64::from(v as i8),
        ElemTy::U16 => (v & 0xFFFF) as i64,
        ElemTy::I16 => i64::from(v as i16),
        ElemTy::U32 => (v & 0xFFFF_FFFF) as i64,
        ElemTy::I32 => i64::from(v as i32),
        ElemTy::U64 | ElemTy::I64 | ElemTy::Ptr => v as i64,
        _ => 0,
    }
}

pub(crate) fn ret_mask(ret_ty: ElemTy) -> u64 {
    let bits = usize::from(ret_ty.bits().max(1));
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

pub(crate) fn build_inputs_for_attempt(
    func: &Function,
    rng: &mut u64,
    attempt: usize,
) -> Option<(Vec<i64>, Vec<Vec<i64>>, Vec<Vec<u8>>)> {
    let mut scalars = Vec::new();
    let mut bufs_i64 = Vec::new();
    let mut bufs_u8 = Vec::new();
    for p in &func.params {
        if let Some(bid) = p.buf {
            let b = func.bufs.get(usize::from(bid))?;
            let len = b.known_len().unwrap_or(16).max(1);
            let eb = usize::from(b.elem_ty.bytes().max(1));
            let mut vi64 = Vec::with_capacity(len);
            let mut vu8 = Vec::with_capacity(len * eb);
            for _ in 0..len {
                let val = gen_elem_val(b.elem_ty, rng, attempt);
                vi64.push(val);
                let bytes = (val as u64).to_le_bytes();
                vu8.extend_from_slice(&bytes[..eb]);
            }
            bufs_i64.push(vi64);
            bufs_u8.push(vu8);
        } else if !p.ty.is_mem_token() {
            scalars.push(gen_elem_val(p.ty, rng, attempt));
        }
    }
    Some((scalars, bufs_i64, bufs_u8))
}

fn build_trace_for_attempt(
    func: &Function,
    ret_ty: ElemTy,
    rng: &mut u64,
    attempt: usize,
) -> Option<ReplayTrace> {
    let (scalars, bufs_i64, bufs_u8) = build_inputs_for_attempt(func, rng, attempt)?;
    let mut eval_bufs = bufs_i64.clone();
    let eval_out = func.eval(&scalars, &mut eval_bufs).ok()?;
    let raw = *eval_out.first()?;
    let expected = (raw as u64) & ret_mask(ret_ty);
    Some(ReplayTrace {
        scalars,
        bufs_i64,
        bufs_u8,
        expected,
    })
}

fn find_counterfactual_traces(
    func: &Function,
    idx_seed: u64,
) -> Option<(ReplayTrace, ReplayTrace)> {
    let root = &func.regions[func.root_region];
    let ret_ty = func.nodes[*root.results.first()?].ty;
    let mut rng = SOMA_REPLAY_SEED ^ idx_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut first: Option<ReplayTrace> = None;
    for attempt in 0..64 {
        let Some(tr) = build_trace_for_attempt(func, ret_ty, &mut rng, attempt) else {
            continue;
        };
        match &first {
            None => first = Some(tr),
            Some(f0) if tr.expected != f0.expected => {
                return Some((f0.clone(), tr));
            }
            Some(_) => {}
        }
    }
    None
}

/// Checks during discovery whether `func` compiles cleanly with 0 spills and supports
/// distinct counterfactual SplitMix64 traces (`f(S1) != f(S2)`).
pub(crate) fn has_counterfactual_and_compiles(func: &Function, idx_seed: u64) -> bool {
    let Ok(obj_bundle) =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
    else {
        return false;
    };
    if obj_bundle.opt.reg_map.spills != 0 || obj_bundle.opt.reg_map.hot_spills != 0 {
        return false;
    }
    let code_bytes = match &obj_bundle.artifact {
        CertifiedArtifact::X86Object(c) => c.code_bytes.len(),
        _ => 0,
    };
    if code_bytes < 8 {
        return false;
    }
    find_counterfactual_traces(func, idx_seed).is_some()
}

fn exec_trace_live(
    tag: &str,
    func: &Function,
    ret_ty: ElemTy,
    trace: &ReplayTrace,
) -> Result<(u64, Duration), String> {
    let spec = ExecSpec {
        buf_inputs: trace.bufs_u8.clone(),
        scalar_args: trace.scalars.clone(),
        bench_iters: 1,
        batch_blocks: 1,
        ..ExecSpec::default()
    };
    let bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Exec(spec))?;
    if bundle.opt.reg_map.spills != 0 || bundle.opt.reg_map.hot_spills != 0 {
        return Err(format!("non-zero spills during X86Exec for {}", func.name));
    }
    let elf = match &bundle.artifact {
        CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
        _ => return Err(format!("expected X86Exec artifact for {}", func.name)),
    };
    let (stdout, elapsed) = run_elf_exec_atomic(tag, elf)?;
    if stdout.len() < 8 {
        return Err(format!(
            "X86Exec stdout too short ({} bytes) for {}",
            stdout.len(),
            func.name
        ));
    }
    let raw = u64::from_le_bytes(stdout[..8].try_into().map_err(|_| "slice len".to_owned())?);
    Ok((raw & ret_mask(ret_ty), elapsed))
}

fn exec_trace_bench(
    tag: &str,
    func: &Function,
    trace: &ReplayTrace,
    bench_iters: u64,
    dur_single: Duration,
) -> (f64, Option<u64>) {
    let spec = ExecSpec {
        buf_inputs: trace.bufs_u8.clone(),
        scalar_args: trace.scalars.clone(),
        bench_iters,
        batch_blocks: 1,
        ..ExecSpec::default()
    };
    let Ok(bundle) =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Exec(spec))
    else {
        return (dur_single.as_nanos() as f64, None);
    };
    let CertifiedArtifact::X86Exec(c) = &bundle.artifact else {
        return (dur_single.as_nanos() as f64, None);
    };
    let rapl_before = read_rapl_energy_uj();
    let Ok((_, dur_batch)) = run_elf_exec_atomic(tag, &c.elf_bytes) else {
        return (dur_single.as_nanos() as f64, None);
    };
    let rapl_after = read_rapl_energy_uj();
    let per_call_rapl_pj = rapl_delta_pj(rapl_before, rapl_after)
        .map(|pj| pj / bench_iters.max(1))
        .filter(|&pj| pj > 0);
    let exec_ns = if bench_iters > 1 && dur_batch > dur_single {
        dur_batch.saturating_sub(dur_single).as_nanos() as f64 / (bench_iters - 1) as f64
    } else {
        dur_batch.as_nanos() as f64 / bench_iters.max(1) as f64
    };
    (exec_ns, per_call_rapl_pj)
}

/// Compiles, TCB-verifies, and live-replays one unmodified `SomaReplayCandidate`.
pub fn replay_one_candidate(
    cand: &SomaReplayCandidate,
    idx: usize,
) -> Result<SomaReplayRow, String> {
    let t0 = Instant::now();
    let obj_bundle = compile_and_verify_function(
        &cand.func,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )?;
    let s_zero_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
    let tcb_us = obj_bundle.tcb_check_ns as f64 / 1_000.0;

    if obj_bundle.opt.reg_map.spills != 0 || obj_bundle.opt.reg_map.hot_spills != 0 {
        return Err(format!(
            "register spill detected on {} (spills={}, hot={})",
            cand.fn_name, obj_bundle.opt.reg_map.spills, obj_bundle.opt.reg_map.hot_spills
        ));
    }
    let obj = match &obj_bundle.artifact {
        CertifiedArtifact::X86Object(c) => c,
        _ => return Err(format!("expected X86Object for {}", cand.fn_name)),
    };
    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let code = &obj.code_bytes[..klen];
    let b_inner = count_inner_loop_cond_branches(code);
    let h_spill = obj_bundle.opt.reg_map.hot_spills;
    let insns: usize = obj.witness.blocks.iter().map(|b| b.instrs.len()).sum();
    let ir_nodes_before = cand.func.nodes.len();
    let ir_nodes_after = obj_bundle.opt.optimized.func.nodes.len();
    let cubical_steps = obj_bundle
        .opt
        .trace
        .steps
        .iter()
        .filter(|s| s.axiom == AxiomId::IsleBasisRule)
        .count();
    let model_energy = compute_x86_energy_telemetry(&obj_bundle.lowered.blocks, klen, h_spill);

    let (t1, t2) = find_counterfactual_traces(&cand.func, idx as u64)
        .ok_or_else(|| format!("no counterfactual traces for {}", cand.fn_name))?;
    let root = &cand.func.regions[cand.func.root_region];
    let ret_ty = cand.func.nodes[root.results[0]].ty;

    let mut check_bufs1 = t1.bufs_i64.clone();
    let ev1 = cand
        .func
        .eval(&t1.scalars, &mut check_bufs1)
        .map_err(|e| format!("Function::eval S1 {}: {e}", cand.fn_name))?;
    let mut check_bufs2 = t2.bufs_i64.clone();
    let ev2 = cand
        .func
        .eval(&t2.scalars, &mut check_bufs2)
        .map_err(|e| format!("Function::eval S2 {}: {e}", cand.fn_name))?;
    let exp1 = (ev1[0] as u64) & ret_mask(ret_ty);
    let exp2 = (ev2[0] as u64) & ret_mask(ret_ty);
    if exp1 != t1.expected || exp2 != t2.expected || exp1 == exp2 {
        return Err(format!(
            "counterfactual Function::eval invariant failed on {}",
            cand.fn_name
        ));
    }

    let (s1_out, dur_s1) = exec_trace_live(&format!("soma_s1_{idx}"), &cand.func, ret_ty, &t1)?;
    let (s2_out, _) = exec_trace_live(&format!("soma_s2_{idx}"), &cand.func, ret_ty, &t2)?;
    if s1_out != exp1 {
        return Err(format!(
            "X86Exec S1 parity mismatch on {}: got {s1_out:#x}, eval={exp1:#x}",
            cand.fn_name
        ));
    }
    if s2_out != exp2 {
        return Err(format!(
            "X86Exec S2 parity mismatch on {}: got {s2_out:#x}, eval={exp2:#x}",
            cand.fn_name
        ));
    }
    if s1_out == s2_out {
        return Err(format!(
            "counterfactual X86Exec S1==S2 ({s1_out:#x}) on {}",
            cand.fn_name
        ));
    }

    let has_theta = cand
        .func
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::ThetaBody { .. }));
    let bench_iters = if has_theta {
        BENCH_ITERS_LOOP
    } else {
        BENCH_ITERS_SCALAR
    };
    let (exec_ns_per_call, hw_rapl_pj) = exec_trace_bench(
        &format!("soma_bench_{idx}"),
        &cand.func,
        &t1,
        bench_iters,
        dur_s1,
    );
    let energy = select_energy_telemetry(hw_rapl_pj, model_energy);

    Ok(SomaReplayRow {
        fn_name: cand.fn_name.clone(),
        source_file: cand.source_file.clone(),
        line: cand.line,
        frontend: cand.frontend.to_owned(),
        s_zero_us,
        tcb_us,
        b_inner,
        h_spill,
        insns,
        code_bytes: klen,
        proof_tier: obj_bundle.proof.trust_boundary.proof_tier,
        s1_out,
        s2_out,
        ir_nodes_before,
        ir_nodes_after,
        cubical_steps,
        exec_ns_per_call,
        energy_pj: energy.energy_pj,
        energy_source: energy.energy_source.to_owned(),
    })
}

/// Discovers, compiles, verifies, and live-replays unmodified `native_elf` functions under `dir`.
pub fn execute_soma_replay(
    dir: Option<&Path>,
    max_fns: Option<usize>,
) -> Result<SomaReplayReport, String> {
    let (resolved, used_fallback) = resolve_replay_dir(dir)?;
    let limit = max_fns.unwrap_or(DEFAULT_MAX_REPLAY_FNS);
    let candidates = discover_native_elf_candidates(&resolved, limit)?;
    let mut rows = Vec::with_capacity(candidates.len());
    for (idx, cand) in candidates.iter().enumerate() {
        rows.push(replay_one_candidate(cand, idx)?);
    }
    let total_s_zero_us: f64 = rows.iter().map(|r| r.s_zero_us).sum();
    let total_tcb_us: f64 = rows.iter().map(|r| r.tcb_us).sum();
    let total_code_bytes: usize = rows.iter().map(|r| r.code_bytes).sum();
    let total_insns: usize = rows.iter().map(|r| r.insns).sum();
    let total_energy_pj: u64 = rows.iter().fold(0u64, |acc, r| acc.saturating_add(r.energy_pj));
    let mean_ir_compression_ratio = if rows.is_empty() {
        0.0
    } else {
        let sum_ratio: f64 = rows
            .iter()
            .map(|r| {
                if r.ir_nodes_before > 0 {
                    r.ir_nodes_after as f64 / r.ir_nodes_before as f64
                } else {
                    1.0
                }
            })
            .sum();
        sum_ratio / rows.len() as f64
    };
    let energy_source = if !rows.is_empty()
        && rows.iter().all(|r| r.energy_source == ENERGY_SOURCE_RAPL_HW)
    {
        ENERGY_SOURCE_RAPL_HW.to_owned()
    } else {
        ENERGY_SOURCE_ZEN2_MODEL.to_owned()
    };
    let (total_fns_scanned, total_loop_fns, monoid_hits) = scan_soma_denominator_stats(&resolved);
    let monoid_hit_rate = if total_loop_fns > 0 {
        (monoid_hits as f64) / (total_loop_fns as f64)
    } else {
        0.0
    };
    Ok(SomaReplayReport {
        source_dir: resolved.display().to_string(),
        used_fallback,
        candidates_discovered: candidates.len(),
        replayed_count: rows.len(),
        total_fns_scanned,
        total_loop_fns,
        monoid_hits,
        monoid_hit_rate,
        total_s_zero_us,
        total_tcb_us,
        total_code_bytes,
        total_insns,
        total_energy_pj,
        mean_ir_compression_ratio,
        energy_source,
        rows,
    })
}
