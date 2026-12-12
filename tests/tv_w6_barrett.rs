#![forbid(unsafe_code)]

//! Wave 6 translation-validation falsifiers:
//! (1) Signed Barrett division `Div(-1i32, 7i32) -> BarrettSigned` proves
//!     `ProvenEquivalent` against original IR while an injected floor-shift
//!     `imul + sar` sequence is caught as a Z3 `Counterexample`;
//! (2) Blind OOS fuzz seed `0xCF90B967C1A55C33` (`N = 1000`) proves
//!     `sound_outliers == 0`, `z3_decode_errors == 0`, `elapsed_ms < 180_000`;
//! (3) Functions with `> 6` System V ABI scalar arguments (`StackArgLoad`)
//!     prove `ProvenEquivalent` in real-byte Z3 `QF_BV`.

use zero::asm::{CompiledX86, compile_x86_64_object, select_function};
use zero::ir::{ArchProfile, ElemTy, Function, Op, RvsdgModule, ValueDomain};
use zero::opt::VerifiedOptResult;
use zero::tv::{TvVerdict, run_fuzz_tv_campaign, verify_emitted_kernel_bytes};

const PROFILE: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_MS: u64 = 15_000;
const BLIND_W6_SEED: u64 = 0xCF90_B967_C1A5_5C33;

fn compile_and_tcb_verify(func: &Function) -> (VerifiedOptResult, CompiledX86) {
    func.validate().expect("validate IR");
    let opt = zero::opt::prove_and_optimize(func, PROFILE)
        .unwrap_or_else(|e| panic!("{}: prove_and_optimize: {e}", func.name));
    let lowered = select_function(
        &opt.optimized.func,
        Some(&opt.witness),
        Some(&opt.reg_map),
        PROFILE,
    )
    .unwrap_or_else(|e| panic!("{}: select_function: {e}", func.name));
    let compiled = compile_x86_64_object(&lowered)
        .unwrap_or_else(|e| panic!("{}: compile_x86_64_object: {e}", func.name));
    zero::tcb::verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &compiled.witness,
    )
    .unwrap_or_else(|e| panic!("{}: zero_tcb::verify_all: {e}", func.name));
    (opt, compiled)
}

fn find_signed_barrett_params(func: &Function) -> Option<(i64, u8)> {
    func.nodes.iter().find_map(|n| match n.op {
        Op::BarrettDiv {
            divisor: 7,
            mul_const,
            shift,
            signed: true,
            ..
        } => Some((mul_const, shift)),
        _ => None,
    })
}

/// Builds raw x86-64 bytes implementing buggy floor-shift `(x * m) >>_arith sh`
/// via `movsxd rax, edi; mov rcx, m; imul rax, rcx; sar rax, sh; ret`
/// (or `imul rcx; mov rax, rdx; sar rax, sh-64; ret` if `sh >= 64`).
fn encode_floor_shift_imul_sar(mul_const: i64, shift: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    // movsxd rax, edi
    bytes.extend_from_slice(&[0x48, 0x63, 0xC7]);
    // mov rcx, imm64(mul_const)
    bytes.extend_from_slice(&[0x48, 0xB9]);
    bytes.extend_from_slice(&(mul_const as u64).to_le_bytes());
    if shift < 64 {
        // imul rax, rcx
        bytes.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]);
        if shift > 0 {
            // sar rax, shift
            bytes.extend_from_slice(&[0x48, 0xC1, 0xF8, shift]);
        }
    } else {
        // imul rcx (RDX:RAX = RAX * RCX)
        bytes.extend_from_slice(&[0x48, 0xF7, 0xE9]);
        // mov rax, rdx
        bytes.extend_from_slice(&[0x48, 0x89, 0xD0]);
        if shift > 64 {
            // sar rax, (shift - 64)
            bytes.extend_from_slice(&[0x48, 0xC1, 0xF8, shift - 64]);
        }
    }
    // ret
    bytes.push(0xC3);
    bytes
}

#[test]
fn signed_barrett_div_neg1_by_7_proves_equivalent_and_catches_floor_shift() {
    let mut orig_func = Function::new("barrett_signed_neg1_div_7");
    let x = orig_func.add_param("x", ElemTy::I32, ValueDomain::range(-1000, 1000));
    orig_func.return_tys = vec![ElemTy::I32];
    let root = orig_func.root_region;
    let c7 = orig_func.push_node(root, ElemTy::I32, Op::ConstInt(7));
    let div = orig_func.push_node(root, ElemTy::I32, Op::Div(x, c7));
    orig_func.set_results(root, vec![div]);

    let (opt, compiled) = compile_and_tcb_verify(&orig_func);
    let (mul_const, shift) = find_signed_barrett_params(&opt.optimized.func)
        .expect("zero-opt must rewrite signed Div(x, 7) on -1000..=1000 to BarrettSigned");

    let good = verify_emitted_kernel_bytes(
        &orig_func,
        &compiled.witness,
        &compiled.code_bytes,
        None,
        Z3_MS,
    )
    .expect("Z3 real-byte verification of signed Barrett kernel");
    assert_eq!(
        good.verdict,
        TvVerdict::ProvenEquivalent,
        "branchless signed Barrett (-1 / 7 == 0) must prove equivalent to orig_func"
    );

    let bad_floor_bytes = encode_floor_shift_imul_sar(mul_const, shift);
    let bad =
        verify_emitted_kernel_bytes(&orig_func, &compiled.witness, &bad_floor_bytes, None, Z3_MS)
            .expect("Z3 real-byte verification of injected floor-shift imul+sar");
    match bad.verdict {
        TvVerdict::Counterexample(model) => {
            assert!(!model.is_empty(), "counterexample model must be non-empty");
        }
        other => panic!(
            "injected floor-shift imul + sar must produce Counterexample (e.g. x=-1), got {other:?}"
        ),
    }
}

#[test]
fn blind_w6_seed_1000_has_zero_outliers_and_zero_z3_decode_errors() {
    let report = run_fuzz_tv_campaign(BLIND_W6_SEED, 1_000, PROFILE);
    eprintln!("fuzz-tv W6 blind seed 0x{BLIND_W6_SEED:016X} N=1000: {report:?}");
    assert_eq!(report.seed, BLIND_W6_SEED);
    assert_eq!(report.generated, 1_000);
    assert_eq!(report.sound_outliers, 0, "{report:?}");
    assert_eq!(report.z3_decode_errors, 0, "{report:?}");
    assert!(report.tcb_verified > 0, "{report:?}");
    assert!(report.z3_unsat > 0, "{report:?}");
    assert!(report.exec_parity_ok > 0, "{report:?}");
    assert!(
        report.elapsed_ms < 180_000,
        "N=1000 campaign exceeded 180_000 ms budget: {} ms",
        report.elapsed_ms
    );
    assert_eq!(
        report.tcb_verified + report.rejected_fail_closed,
        report.generated,
        "conservation: every case is either TCB-verified or rejected fail-closed"
    );

    let leaked = std::fs::read_dir(std::env::temp_dir())
        .map(|rd| {
            rd.filter_map(Result::ok)
                .filter(|e| {
                    e.file_name()
                        .to_string_lossy()
                        .starts_with(&format!("zero_tv_fuzz_{}_", std::process::id()))
                })
                .count()
        })
        .unwrap_or(0);
    assert_eq!(
        leaked, 0,
        "campaign must unlink all temp executables on drop"
    );
}

#[test]
fn stack_arg_load_more_than_six_params_proves_equivalent() {
    let mut orig_func = Function::new("sum_eight_i64_stack_args");
    let dom = ValueDomain::range(-100_000, 100_000);
    let mut params = Vec::with_capacity(8);
    for idx in 0..8 {
        params.push(orig_func.add_param(format!("p{idx}"), ElemTy::I64, dom));
    }
    orig_func.return_tys = vec![ElemTy::I64];
    let root = orig_func.root_region;
    let mut acc = params[0];
    for &p in &params[1..] {
        acc = orig_func.push_node(root, ElemTy::I64, Op::Add(acc, p));
    }
    orig_func.set_results(root, vec![acc]);

    let (_opt, compiled) = compile_and_tcb_verify(&orig_func);
    let report = verify_emitted_kernel_bytes(
        &orig_func,
        &compiled.witness,
        &compiled.code_bytes,
        None,
        Z3_MS,
    )
    .expect("Z3 real-byte verification of >6 StackArgLoad function");
    assert_eq!(
        report.verdict,
        TvVerdict::ProvenEquivalent,
        "8-arg StackArgLoad function must prove ProvenEquivalent"
    );
}
