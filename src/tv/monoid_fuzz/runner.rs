//! Parallel campaign runner for `monoid_fuzz`: checks `[opt, asm] == 0`,
//! `zero-tcb::verify_all`, live `ET_EXEC == Function::eval` parity, online ELF
//! `QF_BV` 1-to-W bisimulation, and Lock #1 executable 1-byte mutation kills.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::asm::isle::monoid_avx2::{MonoidAsmSummary, classify_monoid_avx2_summary};
use crate::asm::{
    CompiledX86, ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use crate::ir::{ArchProfile, ElemTy, Function, RvsdgModule};
use crate::opt::monoid_vec::{
    MonoidPlanSig, MonoidVecKind, classify_monoid_theta, diagnose_monoid_eligibility,
};

use crate::tv::bisim::ops::{
    find_live_vec_mutation_site, patch_elf64_exec_text_byte, patch_elf64_rel_text_byte,
    verify_compiled_monoid_online_elf,
};
use crate::tv::fuzz_rvsdg::LiveExecPath;
use crate::tv::smt2::TvVerdict;

use super::r#gen::{MonoidFuzzCase, generate_monoid_fuzz_cases};
use super::types::{MonoidFuzzReport, compute_unverified_zero_support};

#[derive(Default)]
struct CaseOutcome {
    index: usize,
    monoid_generated: bool,
    monoid_compiled: bool,
    compiled_ok: bool,
    class_kind: Option<u8>,
    tcb_verified: bool,
    online_elf_bisim_unsat: bool,
    mutation_attempts: usize,
    mutation_kills: usize,
    opt_asm_defects: usize,
    sound_outliers: usize,
    exec_parity_ok: bool,
    rejected_fail_closed: bool,
}

fn sigs_equal(opt: &Option<MonoidPlanSig>, asm: &Option<MonoidAsmSummary>) -> bool {
    match (opt, asm) {
        (None, None) => true,
        (Some(o), Some(a)) => {
            o.kind_tag == a.kind_tag
                && o.epilogue_tag == a.epilogue_tag
                && o.iv_stride == a.iv_stride
                && o.slice_count == a.slice_count
                && o.branchless_inner == a.branchless_inner
        }
        _ => false,
    }
}

fn pack_le_elems(vals: &[i64], elem_ty: ElemTy) -> Vec<u8> {
    let width = usize::from(elem_ty.bytes()).max(1);
    vals.iter()
        .flat_map(|v| v.to_le_bytes()[..width].to_vec())
        .collect()
}

fn prepare_exec_inputs(
    func: &Function,
    buf_inputs: &[Vec<i64>],
    scalar_args: &[i64],
) -> Result<(Vec<Vec<i64>>, Vec<i64>, ExecSpec), String> {
    let mut ref_bufs: Vec<Vec<i64>> = Vec::with_capacity(func.bufs.len());
    let mut buf_bytes: Vec<Vec<u8>> = Vec::with_capacity(func.bufs.len());
    for (idx, decl) in func.bufs.iter().enumerate() {
        let len = decl.known_len().unwrap_or(usize::from(decl.lanes)).max(1);
        let mut vals: Vec<i64> = buf_inputs
            .get(idx)
            .map(|raw| raw.iter().map(|&x| decl.elem_ty.cast_i64(x)).collect())
            .unwrap_or_default();
        vals.resize(len, 0);
        buf_bytes.push(pack_le_elems(&vals, decl.elem_ty));
        ref_bufs.push(vals);
    }
    let expected = func
        .eval(scalar_args, &mut ref_bufs)
        .map_err(|sig| format!("Function::eval faulted: {sig}"))?;
    let spec = ExecSpec {
        buf_inputs: buf_bytes,
        scalar_args: scalar_args.to_vec(),
        ..ExecSpec::default()
    };
    Ok((ref_bufs, expected, spec))
}

fn verify_exec_stdout(
    func: &Function,
    ref_bufs: &[Vec<i64>],
    expected: &[i64],
    stdout: &[u8],
) -> Result<bool, String> {
    let rets: Vec<ElemTy> = func
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    if rets.is_empty() {
        let last = func.bufs.len().saturating_sub(1);
        let exp_bytes = pack_le_elems(&ref_bufs[last], func.bufs[last].elem_ty);
        return Ok(stdout == exp_bytes);
    }
    if rets.len() > 2 {
        return Err(format!("unsupported return arity {}", rets.len()));
    }
    for (k, ty) in rets.iter().enumerate() {
        let Some(chunk) = stdout.get(k * 8..k * 8 + 8) else {
            return Err(format!("stdout truncated ({} B)", stdout.len()));
        };
        let word = chunk
            .try_into()
            .map_err(|_| format!("stdout chunk len {}", chunk.len()))?;
        let got = ty.cast_i64(i64::from_le_bytes(word));
        let want = ty.cast_i64(expected.get(k).copied().unwrap_or(0));
        if got != want {
            return Ok(false);
        }
    }
    Ok(true)
}

fn run_exec_parity(
    func: &Function,
    buf_inputs: &[Vec<i64>],
    scalar_args: &[i64],
    lowered: &LoweredFunction,
    exe: &LiveExecPath,
) -> Result<bool, String> {
    let (ref_bufs, expected, spec) = prepare_exec_inputs(func, buf_inputs, scalar_args)?;
    let exec = compile_x86_64_exec(lowered, &spec).map_err(|e| format!("ET_EXEC: {e}"))?;
    let stdout = exe.run(&exec.elf_bytes)?;
    verify_exec_stdout(func, &ref_bufs, &expected, &stdout)
}

fn build_mutation_exec_spec(func: &Function, kind: MonoidVecKind, iv_stride: u8) -> ExecSpec {
    match kind {
        MonoidVecKind::AssocFold {
            elem_bits: 8,
            high_bit_only,
            ..
        } => {
            // Execute 256B fast_vec_blk (320 = 256 + 64) so round 1 slot 3
            // (bytes[96..128] OP bytes[224..256]) separates BitOr/BitXor via
            // bit 7 and BitAnd via bit 0.
            let mut bytes = vec![0x41u8; 320];
            for (k, b) in bytes.iter_mut().enumerate() {
                *b = if high_bit_only {
                    if k == 96 || k == 224 { 0x80 } else { 0x41 }
                } else {
                    let base = (((k as u8).wrapping_mul(19)).wrapping_add(3) & 0x7E) | 0x01;
                    if k == 96 || k == 224 {
                        base | 0x80
                    } else {
                        base
                    }
                };
            }
            ExecSpec {
                buf_inputs: vec![bytes],
                scalar_args: vec![320],
                ..ExecSpec::default()
            }
        }
        MonoidVecKind::AssocFold { elem_bits: 16, .. } => {
            let mut bytes = Vec::with_capacity(256);
            for k in 0..128u16 {
                bytes.extend_from_slice(&(k + 7).to_le_bytes());
            }
            ExecSpec {
                buf_inputs: vec![bytes],
                scalar_args: vec![128],
                ..ExecSpec::default()
            }
        }
        MonoidVecKind::AssocFold { elem_bits: 64, .. } => {
            let mut bytes = Vec::with_capacity(128 * 8);
            for k in 0..128u64 {
                bytes.extend_from_slice(&(k * 0x0103_070F_u64 + 0x55AA).to_le_bytes());
            }
            ExecSpec {
                buf_inputs: vec![bytes],
                scalar_args: vec![128],
                ..ExecSpec::default()
            }
        }
        MonoidVecKind::BytePredScan { .. } => {
            let mut bytes = vec![0x10u8; 128];
            bytes[13] = 0x41;
            ExecSpec {
                buf_inputs: vec![bytes],
                scalar_args: vec![128, 0x41],
                ..ExecSpec::default()
            }
        }
        MonoidVecKind::Lut16Map { .. } => {
            let in_bytes: Vec<u8> = (0..128u8)
                .map(|k| k.wrapping_mul(17).wrapping_add(5))
                .collect();
            let out_bytes = vec![0u8; 256];
            let scalar = if iv_stride == 8 { 16 } else { 128 };
            ExecSpec {
                buf_inputs: vec![in_bytes, out_bytes],
                scalar_args: vec![scalar],
                ..ExecSpec::default()
            }
        }
        MonoidVecKind::MaskedRingStride { .. } => {
            let mut ar = Vec::with_capacity(256);
            let mut df = Vec::with_capacity(256);
            for k in 0..128u16 {
                ar.extend_from_slice(&(k.wrapping_mul(13).wrapping_add(5)).to_le_bytes());
                df.extend_from_slice(&(k.wrapping_mul(7).wrapping_add(9)).to_le_bytes());
            }
            ExecSpec {
                buf_inputs: vec![ar, df],
                scalar_args: vec![128, 0, 63],
                ..ExecSpec::default()
            }
        }
        _ => ExecSpec {
            buf_inputs: vec![vec![1u8; func.bufs.len().max(1) * 128]],
            scalar_args: vec![128],
            ..ExecSpec::default()
        },
    }
}

fn check_mutation_kill(
    func: &Function,
    lowered: &LoweredFunction,
    compiled: &CompiledX86,
    kind: MonoidVecKind,
    iv_stride: u8,
    z3_timeout_ms: u32,
    exe: &LiveExecPath,
) -> (usize, usize) {
    let Ok(Some(site)) = find_live_vec_mutation_site(compiled) else {
        return (0, 0);
    };
    let mut_spec = build_mutation_exec_spec(func, kind, iv_stride);
    let Ok(exec_orig) = compile_x86_64_exec(lowered, &mut_spec) else {
        return (1, 0);
    };
    let Ok(exec_patched) = patch_elf64_exec_text_byte(
        &exec_orig.elf_bytes,
        site.text_offset,
        site.orig_opcode,
        site.mutated_opcode,
    ) else {
        return (1, 0);
    };
    let (Ok(orig_out), Ok(patched_out)) = (exe.run(&exec_orig.elf_bytes), exe.run(&exec_patched))
    else {
        return (1, 0);
    };
    if orig_out == patched_out {
        return (1, 0);
    }
    let Ok(rel_patched) = patch_elf64_rel_text_byte(
        &compiled.elf_bytes,
        site.text_offset,
        site.orig_opcode,
        site.mutated_opcode,
    ) else {
        return (1, 0);
    };
    let mut code_patched = compiled.code_bytes.clone();
    if let Some(b) = code_patched.get_mut(site.text_offset) {
        *b = site.mutated_opcode;
    } else {
        return (1, 0);
    }
    let patched_compiled = CompiledX86 {
        kernel_sym: compiled.kernel_sym.clone(),
        code_bytes: code_patched,
        elf_bytes: rel_patched,
        witness: compiled.witness.clone(),
        direct_insns: compiled.direct_insns,
        uses_avx512: compiled.uses_avx512,
    };
    match verify_compiled_monoid_online_elf(func, &patched_compiled, None, z3_timeout_ms) {
        Ok(rep) if matches!(rep.verdict, TvVerdict::Counterexample(_)) => (1, 1),
        _ => (1, 0),
    }
}

fn run_case(case: &MonoidFuzzCase, z3_timeout_ms: u32, exe: &LiveExecPath) -> CaseOutcome {
    let mut out = CaseOutcome {
        index: case.index,
        ..CaseOutcome::default()
    };
    let profile = ArchProfile::X86_64Avx2;
    if case.func.validate().is_err() {
        out.rejected_fail_closed = true;
        return out;
    }

    let opt_sig_in = diagnose_monoid_eligibility(&case.func).ok();
    let asm_sig_in = classify_monoid_avx2_summary(&case.func);
    if !sigs_equal(&opt_sig_in, &asm_sig_in) {
        out.opt_asm_defects += 1;
    }
    let plan_in = classify_monoid_theta(&case.func);
    if plan_in.is_some() {
        out.monoid_generated = true;
    }

    let Ok(opt) = crate::opt::prove_and_optimize(&case.func, profile) else {
        out.rejected_fail_closed = true;
        return out;
    };
    let opt_func = &opt.optimized.func;
    let opt_sig_post = diagnose_monoid_eligibility(opt_func).ok();
    let asm_sig_post = classify_monoid_avx2_summary(opt_func);
    if !sigs_equal(&opt_sig_post, &asm_sig_post) {
        out.opt_asm_defects += 1;
    }

    let Ok(lowered) = select_function(opt_func, Some(&opt.witness), Some(&opt.reg_map), profile)
    else {
        out.rejected_fail_closed = true;
        return out;
    };
    let Ok(compiled) = compile_x86_64_object(&lowered) else {
        out.rejected_fail_closed = true;
        return out;
    };
    out.compiled_ok = true;

    let in_mod = RvsdgModule::single(case.func.clone());
    let opt_mod = RvsdgModule::single(opt_func.clone());
    if crate::tcb::verify_all(
        &in_mod,
        &opt_mod,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &compiled.witness,
    )
    .is_err()
    {
        out.sound_outliers += 1;
        return out;
    }
    out.tcb_verified = true;

    match run_exec_parity(
        &case.func,
        &case.buf_inputs,
        &case.scalar_args,
        &lowered,
        exe,
    ) {
        Ok(true) => out.exec_parity_ok = true,
        Ok(false) => {
            out.sound_outliers += 1;
            eprintln!(
                "[monoid-fuzz] SOUND OUTLIER #{}: ET_EXEC != Function::eval",
                case.index
            );
        }
        Err(msg) => {
            out.sound_outliers += 1;
            eprintln!("[monoid-fuzz] SOUND OUTLIER #{}: {msg}", case.index);
        }
    }

    if let Some(plan) = plan_in {
        out.monoid_compiled = true;
        out.class_kind = Some(match plan.kind {
            MonoidVecKind::AssocFold { .. } => 0,
            MonoidVecKind::BytePredScan { .. } => 1,
            MonoidVecKind::Lut16Map { .. } => 2,
            MonoidVecKind::MaskedRingStride { .. } => 3,
        });
        match verify_compiled_monoid_online_elf(&case.func, &compiled, None, z3_timeout_ms) {
            Ok(rep) => match rep.verdict {
                TvVerdict::ProvenEquivalent => out.online_elf_bisim_unsat = true,
                TvVerdict::Counterexample(m) => {
                    out.sound_outliers += 1;
                    eprintln!(
                        "[monoid-fuzz] ONLINE ELF SAT #{}: {} B",
                        case.index,
                        m.len()
                    );
                }
                TvVerdict::Unknown(r) => {
                    eprintln!("[monoid-fuzz] ONLINE ELF UNKNOWN #{}: {r}", case.index);
                }
            },
            Err(e) => {
                out.sound_outliers += 1;
                eprintln!("[monoid-fuzz] ONLINE ELF ERR #{}: {e}", case.index);
            }
        }
        let (attempts, kills) = check_mutation_kill(
            &case.func,
            &lowered,
            &compiled,
            plan.kind,
            plan.iv_stride,
            z3_timeout_ms,
            exe,
        );
        out.mutation_attempts += attempts;
        out.mutation_kills += kills;
    }

    out
}

/// Runs a deterministic monoid fuzz campaign over `count` generated RVSDG
/// functions, returning support metrics, `[opt, asm] == 0` defect counts,
/// online ELF `QF_BV` proofs, and Lock #1 executable 1-byte mutation kills.
#[must_use]
pub fn run_monoid_fuzz_tv(seed: u64, count: usize, z3_timeout_ms: u64) -> MonoidFuzzReport {
    let t0 = Instant::now();
    let cases = generate_monoid_fuzz_cases(seed, count);
    let generated = cases.len();
    let timeout_u32 = u32::try_from(z3_timeout_ms).unwrap_or(u32::MAX);

    let threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(generated.max(1));
    let next_idx = AtomicUsize::new(0);
    let mut outcomes: Vec<CaseOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let exe = LiveExecPath::new();
                    let mut local = Vec::new();
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= cases.len() {
                            break;
                        }
                        local.push(run_case(&cases[idx], timeout_u32, &exe));
                    }
                    local
                })
            })
            .collect();
        let mut all = Vec::with_capacity(generated);
        for h in handles {
            let mut batch = h.join().expect("monoid-fuzz worker panicked");
            all.append(&mut batch);
        }
        all
    });
    outcomes.sort_unstable_by_key(|o| o.index);

    let mut report = MonoidFuzzReport {
        seed,
        generated,
        ..MonoidFuzzReport::default()
    };
    for o in outcomes {
        report.monoid_generated += usize::from(o.monoid_generated);
        report.monoid_compiled += usize::from(o.monoid_compiled);
        report.compiled_ok += usize::from(o.compiled_ok);
        match o.class_kind {
            Some(0) => report.class_counts.assoc_fold += 1,
            Some(1) => report.class_counts.byte_pred_scan += 1,
            Some(2) => report.class_counts.lut16_map += 1,
            Some(3) => report.class_counts.masked_ring_stride += 1,
            _ => {}
        }
        report.tcb_verified += usize::from(o.tcb_verified);
        report.online_elf_bisim_unsat += usize::from(o.online_elf_bisim_unsat);
        report.mutation_attempts += o.mutation_attempts;
        report.mutation_kill_count += o.mutation_kills;
        report.opt_asm_commutator_defects += o.opt_asm_defects;
        report.sound_outliers += o.sound_outliers;
        report.exec_parity_ok += usize::from(o.exec_parity_ok);
        report.rejected_fail_closed += usize::from(o.rejected_fail_closed);
    }
    report.p_sup_monoid_avx2 = report.monoid_compiled as f64 / report.generated.max(1) as f64;
    report.unverified_zero_support = compute_unverified_zero_support(
        report.p_sup_monoid_avx2,
        report.monoid_compiled,
        report.online_elf_bisim_unsat,
        report.mutation_kill_count,
    );
    report.elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    report
}
