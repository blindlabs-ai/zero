#![forbid(unsafe_code)]

//! Law 1 & Law 2 Verification Suite for `theta` Dominance / Step-1 Outer Check & `aegraph` Saturation.

use zero::asm::ExecSpec;
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
    verify_x86_bundle_bytes,
};
use zero::fe::parse_rust_module;
use zero::ir::{ArchProfile, ElemTy, Function, Op, ValueDomain};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra::apply_pre_ra_collapse;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;
use zero::tv::TvVerdict;
use zero::tv::bisim::ops::patch_elf64_rel_text_byte;
use zero::tv::witness_bisim::{WitnessBisimReceipt, emit_untrusted_witness, verify_with_witness};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 15_000;

fn lower_module_entry(src: &str, entry_name: &str) -> Function {
    let mut work_mod = parse_rust_module(src).expect("parse module");
    let fid = work_mod
        .functions
        .iter()
        .position(|f| f.name == entry_name)
        .unwrap_or_else(|| panic!("missing function {entry_name}"));
    work_mod.entry = fid;
    let _ = inline_pure_dag(&mut work_mod, fid, InlineBudget::default()).expect("inline");
    apply_pre_ra_collapse(&mut work_mod.functions[fid], None, None);
    let mut cur_fn = work_mod.functions[fid].clone();
    collapse_pure_gammas_and_hoist_bounds(&mut cur_fn);
    let elab = elaborate_function_with_config(&cur_fn, ElabConfig::default()).expect("elab");
    if elab.func != cur_fn {
        cur_fn = elab.func;
    }
    apply_pre_ra_collapse(&mut cur_fn, None, None);
    cur_fn
}

fn compile_witness(
    src: &str,
    entry_name: &str,
) -> (
    Function,
    Vec<u8>,
    Vec<u8>,
    zero::tv::witness_bisim::UntrustedWitness,
) {
    let cur_fn = lower_module_entry(src, entry_name);
    let (bundle, _elf, _assess) = compile_and_classify_native_elf(&cur_fn).expect("compile");
    let ir = bundle.opt.optimized.func.clone();
    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("expected X86Object for {entry_name}");
    };
    let w = emit_untrusted_witness(&ir, &bundle.lowered, &obj.witness).expect("emit witness");
    (ir, obj.elf_bytes.clone(), obj.code_bytes.clone(), w)
}

const LOOP_THETA_14: &str = r#"
pub fn fuzz_loop_theta_14(x: u64, y: u64, n: u32, ctrl: u64) -> u64 {
    let lim = n & 63u32;
    let mut a = x;
    let mut b = y;
    let mut c = ctrl;
    let mut i = 0u32;
    while i < lim {
        let t = a.wrapping_add(b ^ (i as u64));
        a = b ^ (t >> 12u32);
        b = c.wrapping_mul(52451u64).wrapping_add(t);
        c = c ^ (a << 3u32);
        i += 1u32;
    }
    a ^ b ^ c
}
"#;

const LOOP_THETA_17: &str = r#"
pub fn fuzz_loop_theta_17(x: u64, y: u64, n: u32, ctrl: u64) -> u64 {
    let lim = n & 63u32;
    let mut a = x;
    let mut b = y;
    let mut c = ctrl;
    let mut i = 0u32;
    while i < lim {
        let t = a.wrapping_add(b ^ (i as u64));
        a = b ^ (t >> 9u32);
        b = c.wrapping_mul(26607u64).wrapping_add(t);
        c = c ^ (a << 3u32);
        i += 1u32;
    }
    a ^ b ^ c
}
"#;

#[test]
fn law1_fuzz_loop_theta_14_and_17_proven_equivalent() {
    for (src, name) in [
        (LOOP_THETA_14, "fuzz_loop_theta_14"),
        (LOOP_THETA_17, "fuzz_loop_theta_17"),
    ] {
        let (ir, elf, _code, w) = compile_witness(src, name);
        let res = verify_with_witness(&ir, &elf, &w, Z3_TIMEOUT_MS).expect("verify");
        assert_eq!(
            res.verdict,
            TvVerdict::ProvenEquivalent,
            "{name} must prove ProvenEquivalent, got {:?}",
            res.verdict
        );
    }
}

#[test]
fn law1_one_byte_text_mutation_on_theta_14_returns_counterexample() {
    let (ir, elf, code, w) = compile_witness(LOOP_THETA_14, "fuzz_loop_theta_14");
    let header_pc = w.loop_cutpoints[0].header_pc;
    // Target the loop-step immediate byte (`add r12d, 1` at header_pc + 6) for a
    // deterministic semantic mutation, plus verify scan finds a Counterexample.
    let step_imm_pos = header_pc + 6;
    let step_orig = code[step_imm_pos];
    let step_mut = patch_elf64_rel_text_byte(&elf, step_imm_pos, step_orig, step_orig ^ 0x01)
        .expect("patch loop step imm byte");
    let step_res = verify_with_witness(&ir, &step_mut, &w, Z3_TIMEOUT_MS).expect("verify step mut");
    assert!(
        matches!(step_res.verdict, TvVerdict::Counterexample(_)),
        "loop step 1-byte .text mutation at +{step_imm_pos} must return Counterexample, got {:?}",
        step_res.verdict
    );

    let mut killed = false;
    for pos in header_pc..w.code_len {
        let orig = code[pos];
        if (0x40..=0x4f).contains(&orig) {
            continue;
        }
        if let Ok(mutated_elf) = patch_elf64_rel_text_byte(&elf, pos, orig, orig ^ 0x01) {
            let res = verify_with_witness(&ir, &mutated_elf, &w, Z3_TIMEOUT_MS);
            if matches!(
                res,
                Ok(WitnessBisimReceipt {
                    verdict: TvVerdict::Counterexample(_),
                    ..
                })
            ) {
                killed = true;
                break;
            }
        }
    }
    assert!(
        killed,
        "expected at least one 1-byte ELF .text mutation on fuzz_loop_theta_14 to return Counterexample"
    );
}

const FAKE_HINT_GOOD: &str = r#"
pub fn hint_probe(x: u64, n: u32) -> u64 {
    let lim = n & 63u32;
    let mut a = x;
    let mut i = 0u32;
    while i < lim {
        let step = if i < 8u32 { 1u64 } else { 3u64 };
        a = a.wrapping_add(step);
        i += 1u32;
    }
    a
}
"#;

const FAKE_HINT_BAD: &str = r#"
pub fn hint_probe(x: u64, n: u32) -> u64 {
    let lim = n & 63u32;
    let mut a = x;
    let mut i = 0u32;
    while i < lim {
        let step = if i < 8u32 { 1u64 } else { 5u64 };
        a = a.wrapping_add(step);
        i += 1u32;
    }
    a
}
"#;

#[test]
fn law1_counterfactual_fake_domain_hint_non_root_arg_returns_counterexample() {
    let (ir_good, elf_good, _code, w_good) = compile_witness(FAKE_HINT_GOOD, "hint_probe");
    let ok = verify_with_witness(&ir_good, &elf_good, &w_good, Z3_TIMEOUT_MS).expect("verify good");
    assert_eq!(ok.verdict, TvVerdict::ProvenEquivalent);

    let (mut bad_ir, _elf_bad, _code_bad, _w_bad) = compile_witness(FAKE_HINT_BAD, "hint_probe");
    let root = bad_ir.root_region;
    let fake = ValueDomain::range(0, 7);
    let mut marked_lim = false;
    for &nid in &bad_ir.regions[root].nodes {
        if matches!(bad_ir.nodes[nid].op, Op::BitAnd(..)) {
            bad_ir.nodes[nid].domain_hint = Some(fake);
            marked_lim = true;
        }
    }
    assert!(marked_lim, "expected BitAnd lim node in root region");

    let mut marked_carry = false;
    for slot in &w_good.loop_cutpoints[0].carry_slots {
        if slot.elem_ty == ElemTy::U32 {
            bad_ir.nodes[slot.arg_node].domain_hint = Some(fake);
            marked_carry = true;
        }
    }
    assert!(marked_carry, "expected U32 carry arg_node");

    let res = verify_with_witness(&bad_ir, &elf_good, &w_good, Z3_TIMEOUT_MS).expect("verify bad");
    assert!(
        matches!(res.verdict, TvVerdict::Counterexample(_)),
        "fake domain_hint on non-root-arg lim/carry must never be assumed; got {:?}",
        res.verdict
    );
}

const OUTER_CORR_BOTH_SRC: &str = r#"
pub fn outer_corr_both(x: u64, n: u32) -> u64 {
    let k = (x ^ 0x1234u64) & 0xffu64;
    let lim = n & 15u32;
    let mut a = x;
    let mut i = 0u32;
    while i < lim {
        a = a.wrapping_add(k ^ (i as u64));
        i += 1u32;
    }
    a ^ k
}
"#;

const OUTER_CORR_BODY_ONLY_SRC: &str = r#"
pub fn outer_corr_body_only(x: u64, n: u32) -> u64 {
    let k = (x ^ 0x1234u64) & 0xffu64;
    let lim = n & 15u32;
    let mut a = x;
    let mut i = 0u32;
    while i < lim {
        a = a.wrapping_add(k ^ (i as u64));
        i += 1u32;
    }
    a
}
"#;

#[test]
fn law1_counterfactual_step1_outer_ref_corruption_returns_counterexample() {
    for (src, name) in [
        (OUTER_CORR_BOTH_SRC, "outer_corr_both"),
        (OUTER_CORR_BODY_ONLY_SRC, "outer_corr_body_only"),
    ] {
        let (ir, elf, _code, w) = compile_witness(src, name);
        let ok = verify_with_witness(&ir, &elf, &w, Z3_TIMEOUT_MS).expect("verify ok");
        assert_eq!(ok.verdict, TvVerdict::ProvenEquivalent, "{name} baseline");

        let mut bad_ir = ir.clone();
        let mut flipped = false;
        let root = bad_ir.root_region;
        for &nid in &bad_ir.regions[root].nodes {
            if matches!(bad_ir.nodes[nid].op, Op::ConstInt(0x1234)) {
                bad_ir.nodes[nid].op = Op::ConstInt(0x1235);
                flipped = true;
            }
        }
        assert!(flipped, "expected pre-loop ConstInt(0x1234) in {name}");
        let res = verify_with_witness(&bad_ir, &elf, &w, Z3_TIMEOUT_MS).expect("verify bad");
        assert!(
            matches!(res.verdict, TvVerdict::Counterexample(_)),
            "Step-1 val_eq_for_ty must catch corrupted pre-loop outer k in {name}; got {:?}",
            res.verdict
        );
    }
}

const SCC_DAG_24: &str = r#"
fn fuzz_helper_a_24(x: u32, y: u32) -> u32 {
    let t = (x ^ 0x00008535u32).wrapping_add(y.wrapping_mul(3u32));
    (t << 7u32) | (t >> 25u32)
}
fn fuzz_helper_b_24(x: u32, y: u32, z: u32) -> u32 {
    let u = fuzz_helper_a_24(x, y);
    let v = fuzz_helper_a_24(y ^ z, x);
    (u ^ v).wrapping_add(0x0000FEEFu32)
}
pub fn fuzz_scc_dag_24(a: u32, b: u32, c: u32, n: u32) -> u32 {
    let mut acc = fuzz_helper_b_24(a, b, c);
    let lim = n & 15u32;
    let mut i = 0u32;
    while i < lim {
        acc = fuzz_helper_b_24(acc, a ^ i, b.wrapping_add(i));
        i += 1u32;
    }
    acc
}
"#;

const SCC_DAG_26: &str = r#"
fn fuzz_helper_a_26(x: u32, y: u32) -> u32 {
    let t = (x ^ 0x00000A1Fu32).wrapping_add(y.wrapping_mul(3u32));
    (t << 7u32) | (t >> 25u32)
}
fn fuzz_helper_b_26(x: u32, y: u32, z: u32) -> u32 {
    let u = fuzz_helper_a_26(x, y);
    let v = fuzz_helper_a_26(y ^ z, x);
    (u ^ v).wrapping_add(0x0000791Fu32)
}
pub fn fuzz_scc_dag_26(a: u32, b: u32, c: u32, n: u32) -> u32 {
    let mut acc = fuzz_helper_b_26(a, b, c);
    let lim = n & 15u32;
    let mut i = 0u32;
    while i < lim {
        acc = fuzz_helper_b_26(acc, a ^ i, b.wrapping_add(i));
        i += 1u32;
    }
    acc
}
"#;

const SCC_DAG_28: &str = r#"
fn fuzz_helper_a_28(x: u32, y: u32) -> u32 {
    let t = (x ^ 0x00000847u32).wrapping_add(y.wrapping_mul(3u32));
    (t << 7u32) | (t >> 25u32)
}
fn fuzz_helper_b_28(x: u32, y: u32, z: u32) -> u32 {
    let u = fuzz_helper_a_28(x, y);
    let v = fuzz_helper_a_28(y ^ z, x);
    (u ^ v).wrapping_add(0x000078CFu32)
}
pub fn fuzz_scc_dag_28(a: u32, b: u32, c: u32, n: u32) -> u32 {
    let mut acc = fuzz_helper_b_28(a, b, c);
    let lim = n & 15u32;
    let mut i = 0u32;
    while i < lim {
        acc = fuzz_helper_b_28(acc, a ^ i, b.wrapping_add(i));
        i += 1u32;
    }
    acc
}
"#;

const SIBLING_FACTORS_SRC: &str = r#"
fn mix_factors(x: u32, y: u32, z: u32, w: u32) -> u32 {
    let m3 = (y.wrapping_mul(3u32)) << 2u32;
    let m5 = 5u32.wrapping_mul(x);
    let m7 = z.wrapping_mul(7u32);
    let m9 = 9u32.wrapping_mul(w);
    let k = 11u32;
    let cfold = k.wrapping_mul(3u32)
        .wrapping_add(k.wrapping_mul(5u32))
        .wrapping_add(k.wrapping_mul(7u32))
        .wrapping_add(k.wrapping_mul(9u32));
    ((m3 ^ m5).wrapping_add(m7 ^ m9).wrapping_add(cfold) << 1u32)
}

pub fn sibling_mul_loop(a: u32, b: u32, c: u32, n: u32) -> u32 {
    let mut acc = mix_factors(a, b, c, n);
    let lim = n & 7u32;
    let mut i = 0u32;
    while i < lim {
        acc = mix_factors(acc, a ^ i, b.wrapping_add(i), c ^ acc);
        i += 1u32;
    }
    acc
}
"#;

const SIBLING_U64_EDGE_SRC: &str = r#"
pub fn sibling_mul_u64_edge(x: u64, y: u64, n: u32) -> u64 {
    let c = 17u64;
    let cfold = c.wrapping_mul(3u64) ^ c.wrapping_mul(7u64) ^ c.wrapping_mul(9u64);
    let mut acc = (x.wrapping_mul(3u64) << 1u32)
        .wrapping_add(y.wrapping_mul(5u64))
        .wrapping_add(x.wrapping_mul(7u64))
        .wrapping_add(y.wrapping_mul(9u64))
        ^ cfold;
    let lim = n & 7u32;
    let mut i = 0u32;
    while i < lim {
        acc = acc.wrapping_mul(7u64).wrapping_add((i as u64).wrapping_mul(9u64));
        i += 1u32;
    }
    acc
}
"#;

fn verify_law2_kernel_u32(
    src: &str,
    name: &str,
    test_inputs: &[[i64; 4]],
    require_bounded_byte_tv: bool,
) {
    let cur_fn = lower_module_entry(src, name);
    let mut obj_bundle = compile_and_verify_function(&cur_fn, PROF, &CompileTarget::X86Object)
        .unwrap_or_else(|e| panic!("{name} TCB verify_all failed: {e}"));
    if require_bounded_byte_tv {
        verify_x86_bundle_bytes(&mut obj_bundle, Z3_TIMEOUT_MS)
            .unwrap_or_else(|e| panic!("{name} Z3 byte TV failed: {e}"));
    }
    let CertifiedArtifact::X86Object(obj) = &obj_bundle.artifact else {
        panic!("expected X86Object for {name}");
    };
    let w = emit_untrusted_witness(
        &obj_bundle.opt.optimized.func,
        &obj_bundle.lowered,
        &obj.witness,
    )
    .expect("emit witness");
    let wb = verify_with_witness(
        &obj_bundle.opt.optimized.func,
        &obj.elf_bytes,
        &w,
        Z3_TIMEOUT_MS,
    )
    .expect("witness_bisim");
    assert_eq!(
        wb.verdict,
        TvVerdict::ProvenEquivalent,
        "{name} witness_bisim failed: {:?}",
        wb.verdict
    );

    for args in test_inputs {
        let mut bufs = Vec::new();
        let expected = cur_fn.eval(args, &mut bufs).expect("eval")[0] as u32;
        let spec = ExecSpec {
            scalar_args: args.to_vec(),
            bench_iters: 1,
            ..ExecSpec::default()
        };
        let exec_bundle = compile_and_verify_function(&cur_fn, PROF, &CompileTarget::X86Exec(spec))
            .unwrap_or_else(|e| panic!("{name} X86Exec verify_all failed: {e}"));
        let CertifiedArtifact::X86Exec(c) = &exec_bundle.artifact else {
            panic!("expected X86Exec for {name}");
        };
        let (stdout, _) = run_elf_exec_atomic(name, &c.elf_bytes).expect("run ET_EXEC");
        let got = u32::from_le_bytes(stdout[..4].try_into().expect("4 bytes"));
        assert_eq!(
            got, expected,
            "{name} 0-ULP parity mismatch for args={args:?}"
        );
    }
}

const SCC_HELPER_B_WRAP_SRC: &str = r#"
fn fuzz_helper_a_24(x: u32, y: u32) -> u32 {
    let t = (x ^ 0x00008535u32).wrapping_add(y.wrapping_mul(3u32));
    (t << 7u32) | (t >> 25u32)
}
pub fn fuzz_helper_b_24_pub(x: u32, y: u32, z: u32, _w: u32) -> u32 {
    let u = fuzz_helper_a_24(x, y);
    let v = fuzz_helper_a_24(y ^ z, x);
    (u ^ v).wrapping_add(0x0000FEEFu32)
}
"#;

#[test]
fn law2_fuzz_scc_dag_24_26_28_tcb_byte_tv_and_et_exec_parity() {
    let inputs = [
        [0x1122_3344, 0x5566_7788, 0x19aa_bbcc, 0],
        [0x2ead_beef, 0x4afe_babe, 0x1357_2468, 7],
        [0x0000_0001, 0x7fff_ffff, 0x0102_0304, 15],
    ];
    for (src, name) in [
        (SCC_DAG_24, "fuzz_scc_dag_24"),
        (SCC_DAG_26, "fuzz_scc_dag_26"),
        (SCC_DAG_28, "fuzz_scc_dag_28"),
    ] {
        verify_law2_kernel_u32(src, name, &inputs, false);
    }
    for (src, name) in [
        (SCC_HELPER_B_WRAP_SRC, "fuzz_helper_b_24_pub"),
        (SIBLING_FACTORS_SRC, "sibling_mul_loop"),
    ] {
        verify_law2_kernel_u32(src, name, &inputs, true);
    }
}

#[test]
fn law2_sibling_u64_const_fold_and_nested_shl_parity() {
    let cur_fn = lower_module_entry(SIBLING_U64_EDGE_SRC, "sibling_mul_u64_edge");
    let mut obj_bundle = compile_and_verify_function(&cur_fn, PROF, &CompileTarget::X86Object)
        .expect("sibling_mul_u64_edge TCB verify_all");
    verify_x86_bundle_bytes(&mut obj_bundle, Z3_TIMEOUT_MS)
        .expect("sibling_mul_u64_edge Z3 byte TV");

    for args in [
        [0x1234_5678_9abc_def0i64, 0x0fed_cba9_8765_4321i64, 0i64],
        [0x0000_0001_0000_0003i64, 0x0000_0005_0000_0007i64, 5i64],
    ] {
        let mut bufs = Vec::new();
        let expected = cur_fn.eval(&args, &mut bufs).expect("eval")[0] as u64;
        let spec = ExecSpec {
            scalar_args: args.to_vec(),
            bench_iters: 1,
            ..ExecSpec::default()
        };
        let exec_bundle = compile_and_verify_function(&cur_fn, PROF, &CompileTarget::X86Exec(spec))
            .expect("sibling_mul_u64_edge X86Exec");
        let CertifiedArtifact::X86Exec(c) = &exec_bundle.artifact else {
            panic!("expected X86Exec");
        };
        let (stdout, _) =
            run_elf_exec_atomic("sibling_mul_u64_edge", &c.elf_bytes).expect("run ET_EXEC");
        let got = u64::from_le_bytes(stdout[..8].try_into().expect("8 bytes"));
        assert_eq!(got, expected, "u64 0-ULP parity mismatch for args={args:?}");
    }
}
