//! End-to-end verification, TCB integrity, and counterfactual knockout laws
//! for the unified `zero` architecture.

#![forbid(unsafe_code)]

#[path = "common/workspace.rs"]
mod workspace;

use std::path::Path;

use workspace::workspace_root;
use zero::cli::bench_kernels::{
    BENCH_KERNELS, CYCLIC_SLICE_ACC_SRC, FOUR_DEFECT_UNSAFE_SRC, RANS_REFILL_BRANCHLESS_SRC,
    ZCC_PAETH_PRED8_SRC, ZCC_ZIGZAG_U8_8_SRC, build_cyclic_slice_acc_ir, fnv1a64,
    ref_backward_deque_idx, ref_byte_cmp_ct, ref_cyclic_slice_acc, ref_idct8_1d_combine,
    ref_rans_refill_branchless, ref_wtx_mask_xor8_u32, ref_zcc_paeth_pred8, ref_zcc_zigzag_u8_8,
};
use zero::cli::{
    CertifiedArtifact, CompileTarget, audit_tcb, compile_and_verify_function, run_elf_exec_atomic,
    verify_x86_bundle_bytes,
};
use zero::ir::{
    ArchProfile, CmpKind, DangerSignal, Op, PhysReg, ReducedState, RvsdgModule, ValueDomain,
};

fn run_zero_cli(args: &[&str]) -> String {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_zero-cli"))
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("run zero-cli {:?}: {e}", args));
    assert!(
        out.status.success(),
        "zero-cli {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn tcb_lean_hygiene_and_digest_law() {
    let report = audit_tcb(workspace_root()).expect("audit_tcb");
    assert!(report.pass, "live audit_tcb must pass: {report:?}");
    assert!(
        report.forbidden_lean_tokens.is_empty(),
        "forbidden Lean escapes found: {:?}",
        report.forbidden_lean_tokens
    );
    assert!(
        report.tcb_forbidden_imports.is_empty(),
        "forbidden TCB imports found: {:?}",
        report.tcb_forbidden_imports
    );
    assert_eq!(report.lean_sha256_hex, zero::tcb::ZERO_AXIOMS_SHA256);

    let lean_bytes = std::fs::read(&report.lean_path).expect("read ZeroAxioms.lean");
    let ok = zero::tcb::verify_zero_axioms_digest(&lean_bytes);
    let mut tampered = lean_bytes.clone();
    tampered.push(b' ');
    let bad = zero::tcb::verify_zero_axioms_digest(&tampered);
    assert_ne!(
        ok.is_ok(),
        bad.is_ok(),
        "Lean digest tamper must fail closed"
    );
}

fn copy_dir_recursive(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).expect("create temp dir");
    for entry in std::fs::read_dir(src).expect("read dir") {
        let entry = entry.expect("dir entry");
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target);
        } else {
            std::fs::copy(&p, &target).expect("copy file");
        }
    }
}

#[test]
fn tcb_static_import_firewall_and_counterfactual_knockout() {
    let root = workspace_root();
    let clean_report = audit_tcb(root).expect("live audit_tcb");
    assert!(
        clean_report.pass,
        "live audit_tcb must pass: {clean_report:?}"
    );
    assert!(
        clean_report.tcb_forbidden_imports.is_empty(),
        "live src/tcb must have zero forbidden imports: {:?}",
        clean_report.tcb_forbidden_imports
    );

    let pid = std::process::id();
    let tmp_root = std::env::temp_dir().join(format!("zero_tcb_firewall_ko_{pid}"));
    let _ = std::fs::remove_dir_all(&tmp_root);
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = Cleanup(tmp_root.clone());

    std::fs::create_dir_all(tmp_root.join("lean")).expect("mkdir lean");
    std::fs::copy(
        root.join("lean").join("ZeroAxioms.lean"),
        tmp_root.join("lean").join("ZeroAxioms.lean"),
    )
    .expect("copy ZeroAxioms.lean");
    copy_dir_recursive(
        &root.join("src").join("tcb"),
        &tmp_root.join("src").join("tcb"),
    );

    // Comment-only mention must NOT trip the firewall.
    let mod_rs = tmp_root.join("src").join("tcb").join("mod.rs");
    let orig = std::fs::read_to_string(&mod_rs).expect("read copied tcb/mod.rs");
    std::fs::write(&mod_rs, format!("// use crate::opt::foo;\n{orig}")).expect("write comment");
    let comment_report = audit_tcb(&tmp_root).expect("audit_tcb with comment");
    assert!(
        comment_report.pass,
        "pure comment must not trigger TCB firewall: {:?}",
        comment_report.tcb_forbidden_imports
    );

    // Poisoned `use crate::opt::foo;` MUST fail closed (`!report.pass` and `forbidden_imports > 0`).
    std::fs::write(&mod_rs, format!("use crate::opt::foo;\n{orig}")).expect("write poison");
    let poisoned_report = audit_tcb(&tmp_root).expect("audit_tcb on poisoned tcb");
    assert!(!poisoned_report.pass, "poisoned src/tcb must fail closed");
    assert!(
        !poisoned_report.tcb_forbidden_imports.is_empty(),
        "poisoned src/tcb must report forbidden_imports > 0"
    );
    assert_ne!(
        clean_report.pass, poisoned_report.pass,
        "counterfactual clean_pass != poisoned_pass must hold"
    );
}

#[test]
fn cyclic_theta_slice_kernel_rvsdg_eval_and_counterfactual_knockout() {
    let func = build_cyclic_slice_acc_ir();
    func.validate().expect("cyclic RVSDG must validate");

    let mut bufs_a = vec![vec![1i64, 2, 3, 4, 5]];
    let out_a = func
        .eval(&[4], &mut bufs_a)
        .expect("eval cyclic_slice_acc(n=4)");
    let expected_a = ref_cyclic_slice_acc(&bufs_a[0], 4);
    assert_eq!(out_a, vec![expected_a]);

    let mut bufs_b = vec![vec![1i64, 2, 3, 4, 5]];
    let out_b = func
        .eval(&[0], &mut bufs_b)
        .expect("eval cyclic_slice_acc(n=0)");
    assert_eq!(out_b, vec![0]);
    assert_ne!(
        out_a, out_b,
        "counterfactual loop bound n=4 vs n=0 must differ"
    );

    let mut bufs_clamp = vec![vec![10i64, 20]];
    let out_clamp = func
        .eval(&[99], &mut bufs_clamp)
        .expect("eval cyclic_slice_acc(n=99, len=2)");
    assert_eq!(out_clamp, vec![ref_cyclic_slice_acc(&bufs_clamp[0], 99)]);
}

#[test]
fn reduced_state_dbm_discharges_guarded_index_and_rejects_unguarded() {
    let mut unguarded = ReducedState::top();
    unguarded.meet_domain(1, ValueDomain::range(0, 16));
    unguarded.meet_domain(2, ValueDomain::exact(16));
    let safe_unguarded = unguarded.dbm.discharge_oob(1, 1, 2);
    assert!(!safe_unguarded);

    let mut guarded = unguarded.clone();
    guarded.refine_cmp(CmpKind::Lt, 1, 2, true);
    let safe_guarded = guarded.dbm.discharge_oob(1, 1, 2);
    assert!(safe_guarded);
    assert_ne!(
        safe_unguarded, safe_guarded,
        "guarded vs unguarded OOB knockout"
    );
}

#[test]
fn bench_kernel_reference_determinism_and_perturbation_knockout() {
    assert_eq!(BENCH_KERNELS.len(), 8);

    let mut out64 = [0u64; 8];
    ref_backward_deque_idx(&[10; 8], &[25; 8], &mut out64);
    assert_eq!(out64, [15; 8]);
    let mut out64_alt = [0u64; 8];
    ref_backward_deque_idx(&[11; 8], &[25; 8], &mut out64_alt);
    assert_ne!(out64, out64_alt);

    let mut cmp_out = [0u8; 8];
    ref_byte_cmp_ct(
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[1, 9, 3, 4, 5, 6, 7, 8],
        &mut cmp_out,
    );
    assert_eq!(cmp_out, [1, 0, 1, 1, 1, 1, 1, 1]);

    let mut idct_out = [0i32; 8];
    ref_idct8_1d_combine(&[100; 4], &[30; 4], &mut idct_out);
    assert_eq!(&idct_out[..4], &[130; 4]);
    assert_eq!(&idct_out[4..], &[70; 4]);

    let (st_lo, adv_lo) = ref_rans_refill_branchless(1000, 0x1234);
    let (st_hi, adv_hi) = ref_rans_refill_branchless(40_000, 0x1234);
    assert_ne!((st_lo, adv_lo), (st_hi, adv_hi));
    assert_eq!(adv_lo, 2);
    assert_eq!(adv_hi, 0);

    let mut paeth_out = [0i32; 8];
    ref_zcc_paeth_pred8(&[100; 8], &[110; 8], &[95; 8], &mut paeth_out);
    let mut paeth_alt = [0i32; 8];
    ref_zcc_paeth_pred8(&[180; 8], &[110; 8], &[95; 8], &mut paeth_alt);
    assert_ne!(paeth_out, paeth_alt);

    let mut zz_out = [0i32; 8];
    ref_zcc_zigzag_u8_8(&[-1, 0, 1, -128, 127, 2, -2, 3], &mut zz_out);
    assert_eq!(zz_out, [1, 0, 2, 255, 254, 4, 3, 6]);

    let mut wtx_out_a = [0u32; 8];
    let mut wtx_out_b = [0u32; 8];
    ref_wtx_mask_xor8_u32(&[1, 2, 3, 4, 5, 6, 7, 8], &mut wtx_out_a, 0xA5A5_5A5A);
    ref_wtx_mask_xor8_u32(&[1, 2, 3, 4, 5, 6, 7, 8], &mut wtx_out_b, 0x1357_9BDF);
    assert_ne!(wtx_out_a, wtx_out_b);
    assert_ne!(fnv1a64(&cmp_out), fnv1a64(&[0u8; 8]));
}

#[test]
fn real_rustc_mir_and_fast_fe_theta_lowering_parity() {
    let mir_mod = zero::fe::compile_source_via_rustc_mir("cyclic_slice_acc", CYCLIC_SLICE_ACC_SRC)
        .expect("rustc mir cyclic");
    let fast_mod = zero::fe::parse_rust_module(CYCLIC_SLICE_ACC_SRC).expect("fast fe cyclic");
    mir_mod.validate().expect("mir validate");
    fast_mod.validate().expect("fast validate");

    let mir_fn = &mir_mod.functions[0];
    let fast_fn = &fast_mod.functions[0];
    let mir_thetas = mir_fn
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Theta { .. }))
        .count();
    let fast_thetas = fast_fn
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Theta { .. }))
        .count();
    assert!(mir_thetas > 0 && fast_thetas > 0);

    let mut bufs_m = vec![vec![3i64, -2, 9, 11, 5]];
    let mut bufs_f = bufs_m.clone();
    let out_m = mir_fn.eval(&[4], &mut bufs_m).expect("eval mir");
    let out_f = fast_fn.eval(&[4], &mut bufs_f).expect("eval fast");
    assert_eq!(out_m, out_f);
    assert_eq!(out_m, vec![ref_cyclic_slice_acc(&bufs_m[0], 4)]);

    for (name, src) in [
        ("zcc_paeth_pred8", ZCC_PAETH_PRED8_SRC),
        ("zcc_zigzag_u8_8", ZCC_ZIGZAG_U8_8_SRC),
    ] {
        let m = zero::fe::compile_source_via_rustc_mir(name, src).expect("mir kernel");
        let f = zero::fe::parse_rust_module(src).expect("fast kernel");
        m.validate().expect("mir kernel validate");
        f.validate().expect("fast kernel validate");
    }

    let straight_line = zero::fe::compile_source_via_rustc_mir(
        "rans_refill_branchless",
        RANS_REFILL_BRANCHLESS_SRC,
    )
    .expect("mir straight-line");
    let straight_thetas = straight_line.functions[0]
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Theta { .. }))
        .count();
    assert_eq!(straight_thetas, 0);
    assert_ne!(
        mir_thetas, straight_thetas,
        "cyclic loop vs straight-line Theta count"
    );
}

#[test]
fn all_seven_kernels_fast_and_mir_verify_and_optimize_through_tcb() {
    let mut failures = Vec::new();
    for spec in BENCH_KERNELS {
        let fast_mod = zero::fe::parse_rust_module(spec.source)
            .unwrap_or_else(|e| panic!("fast parse {}: {e}", spec.name));
        let mir_mod = zero::fe::compile_source_via_rustc_mir(spec.name, spec.source)
            .unwrap_or_else(|e| panic!("mir lower {}: {e}", spec.name));

        for (fe_tag, module) in [("fast", fast_mod), ("mir", mir_mod)] {
            if let Err(e) = module.validate() {
                failures.push(format!("{fe_tag} validate {}: {e}", spec.name));
                continue;
            }
            for func in &module.functions {
                match zero::opt::prove_and_optimize(func, ArchProfile::X86_64Avx2) {
                    Err(e) => {
                        failures.push(format!(
                            "{fe_tag} prove_and_optimize {} ({}): {e}",
                            spec.name, func.name
                        ));
                    }
                    Ok(bundle) => {
                        let in_single = RvsdgModule::single(func.clone());
                        let opt_single = RvsdgModule::single(bundle.optimized.func.clone());
                        if let Err(e) =
                            zero::tcb::check_safety(&in_single, &bundle.pre_fixpoint.witness)
                        {
                            failures.push(format!(
                                "{fe_tag} check_safety {} ({}): {e}",
                                spec.name, func.name
                            ));
                        }
                        if let Err(e) = zero::tcb::check_rewrites(
                            &in_single,
                            &opt_single,
                            &bundle.pre_fixpoint.witness,
                            &bundle.trace,
                        ) {
                            failures.push(format!(
                                "{fe_tag} check_rewrites {} ({}): {e}",
                                spec.name, func.name
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "pipeline failures across 7 kernels:\n{}",
        failures.join("\n")
    );
}

#[test]
fn four_defect_unsafe_vs_guarded_and_poc_synthesis_knockout() {
    let module = zero::fe::parse_rust_module(FOUR_DEFECT_UNSAFE_SRC).expect("parse 4-defect src");
    module.validate().expect("4-defect validate");
    assert_eq!(module.functions.len(), 4);

    let oob_fn = module
        .functions
        .iter()
        .find(|f| f.name == "defect_oob")
        .expect("defect_oob");
    let div0_fn = module
        .functions
        .iter()
        .find(|f| f.name == "defect_div0")
        .expect("defect_div0");
    let shift_fn = module
        .functions
        .iter()
        .find(|f| f.name == "defect_shift")
        .expect("defect_shift");
    let guarded_fn = module
        .functions
        .iter()
        .find(|f| f.name == "defect_uninit_or_guard")
        .expect("defect_uninit_or_guard");

    let sig_oob = zero::opt::verify_function(oob_fn).expect_err("defect_oob must fail");
    assert!(
        matches!(sig_oob, DangerSignal::FaultOob { .. }),
        "{sig_oob:?}"
    );

    let sig_div0 = zero::opt::verify_function(div0_fn).expect_err("defect_div0 must fail");
    assert!(
        matches!(sig_div0, DangerSignal::FaultDiv0 { .. }),
        "{sig_div0:?}"
    );

    let sig_shift = zero::opt::verify_function(shift_fn).expect_err("defect_shift must fail");
    assert!(
        matches!(sig_shift, DangerSignal::FaultShift { .. }),
        "{sig_shift:?}"
    );

    let ok_guard = zero::opt::verify_function(guarded_fn);
    assert!(ok_guard.is_ok(), "guarded fn must pass: {ok_guard:?}");
    assert_ne!(
        zero::opt::verify_function(oob_fn).is_ok(),
        ok_guard.is_ok(),
        "unguarded vs guarded OOB knockout"
    );

    for (def_fn, sig) in [
        (oob_fn, &sig_oob),
        (div0_fn, &sig_div0),
        (shift_fn, &sig_shift),
    ] {
        let poc = zero::opt::synthesize_poc(def_fn, sig)
            .unwrap_or_else(|e| panic!("poc_synth {}: {e}", def_fn.name));
        assert!(poc.rust_test_source.contains("#![forbid(unsafe_code)]"));
        assert!(poc.rust_test_source.contains("#[test]"));
        let mut def_bufs = poc.bufs.clone();
        assert!(
            def_fn.eval(&poc.scalar_args, &mut def_bufs).is_err(),
            "synthesized PoC must trigger runtime fault on {}",
            def_fn.name
        );
    }

    let poc_oob = zero::opt::synthesize_poc(oob_fn, &sig_oob).expect("poc oob");
    let mut g_bufs = poc_oob.bufs.clone();
    assert!(
        guarded_fn.eval(&poc_oob.scalar_args, &mut g_bufs).is_ok(),
        "same PoC input must pass safely on guarded function"
    );
}

#[test]
fn live_e2e_multi_target_and_five_tcb_tamper_knockouts() {
    let src = r#"
/// @domain x: 0..=65535
pub fn barrett_mersenne_live(x: u64) -> u64 {
    (x / 10) + (x % 1023)
}
"#;
    let module = zero::fe::parse_rust_module(src).expect("parse barrett_mersenne_live");
    module.validate().expect("validate");
    let func = &module.functions[0];
    let in_mod = RvsdgModule::single(func.clone());

    let x_val = 42_123i64;
    let spec = zero::asm::ExecSpec {
        scalar_args: vec![x_val],
        bench_iters: 1,
        ..zero::asm::ExecSpec::default()
    };
    let exec_bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Exec(spec))
            .expect("x86_64 exec E2E");
    assert!(exec_bundle.proof.rewrite_steps_checked >= 2);
    assert_eq!(exec_bundle.opt.reg_map.spills, 0);

    let (exec_bytes, mut equiv_ok) = match &exec_bundle.artifact {
        CertifiedArtifact::X86Exec(c) => (c.elf_bytes.clone(), c.witness.clone()),
        _ => panic!("expected X86Exec"),
    };
    let (stdout, _dur) = run_elf_exec_atomic("barrett_mersenne_live", &exec_bytes).expect("exec");
    let got = u64::from_le_bytes(stdout[..8].try_into().expect("8 bytes"));
    let expected = (x_val as u64 / 10) + (x_val as u64 % 1023);
    assert_eq!(got, expected);

    // Multi-target certified parity: AArch64 + WASM32 through zero-tcb::verify_all
    let arm_bundle = compile_and_verify_function(
        func,
        ArchProfile::Aarch64Neon,
        &CompileTarget::Aarch64Object,
    )
    .expect("aarch64 object E2E");
    if let CertifiedArtifact::Aarch64Object(arm) = &arm_bundle.artifact {
        let sum = zero::asm::verify_elf64_object(&arm.elf_bytes).expect("arm elf64");
        assert_eq!(sum.machine, zero::asm::EM_AARCH64);
    }

    let wasm_bundle =
        compile_and_verify_function(func, ArchProfile::Wasm32Simd128, &CompileTarget::Wasm32)
            .expect("wasm32 E2E");
    if let CertifiedArtifact::Wasm32(wasm) = &wasm_bundle.artifact {
        let sum = zero::asm::verify_wasm_module(&wasm.wasm_bytes).expect("wasm verify");
        assert_eq!(sum.function_count, 1);
    }

    let opt_mod = RvsdgModule::single(exec_bundle.opt.optimized.func.clone());
    let witness_ok = exec_bundle.opt.pre_fixpoint.witness.clone();
    let trace_ok = exec_bundle.opt.trace.clone();
    let base_ok = zero::tcb::verify_all(&in_mod, &opt_mod, &witness_ok, &trace_ok, &equiv_ok);
    assert!(
        base_ok.is_ok(),
        "baseline verify_all must pass: {base_ok:?}"
    );

    // Tamper 1: ZeroAxioms.lean digest tamper
    let mut bad_lean =
        std::fs::read(workspace_root().join("lean").join("ZeroAxioms.lean")).expect("lean");
    bad_lean[0] ^= 0x01;
    assert_ne!(
        base_ok.is_ok(),
        zero::tcb::verify_zero_axioms_digest(&bad_lean).is_ok(),
        "ZeroAxioms.lean digest tamper must fail closed"
    );

    // Tampers 2..5b: SafetyWitness, RewriteTrace, RegMap budget/collision, ELF W^X / .text
    let check_tamper = |label: &str,
                        sw: &zero::ir::SafetyWitness,
                        tr: &zero::ir::RewriteTrace,
                        eq: &zero::ir::EquivWitness| {
        let res = zero::tcb::verify_all(&in_mod, &opt_mod, sw, tr, eq);
        assert_ne!(
            base_ok.is_ok(),
            res.is_ok(),
            "{label} tamper must fail closed"
        );
    };

    let mut bad_safety = witness_ok.clone();
    bad_safety.regions.clear();
    check_tamper("SafetyWitness", &bad_safety, &trace_ok, &equiv_ok);

    let mut bad_trace = trace_ok.clone();
    bad_trace.steps[0].side_conditions.clear();
    check_tamper(
        "RewriteTrace side-condition",
        &witness_ok,
        &bad_trace,
        &equiv_ok,
    );

    let mut bad_reg_equiv = equiv_ok.clone();
    if let Some(&key) = bad_reg_equiv.reg_map.assignments.keys().next() {
        bad_reg_equiv
            .reg_map
            .assignments
            .insert(key, PhysReg::gpr(99));
    }
    check_tamper("RegMap budget", &witness_ok, &trace_ok, &bad_reg_equiv);

    if equiv_ok.reg_map.assignments.len() >= 2 {
        let mut bad_col_equiv = equiv_ok.clone();
        let keys: Vec<_> = bad_col_equiv
            .reg_map
            .assignments
            .keys()
            .copied()
            .take(2)
            .collect();
        let r0 = bad_col_equiv.reg_map.assignments[&keys[0]];
        bad_col_equiv.reg_map.assignments.insert(keys[1], r0);
        check_tamper("RegMap collision", &witness_ok, &trace_ok, &bad_col_equiv);
    }

    let mut bad_wx_equiv = equiv_ok.clone();
    bad_wx_equiv.bytes[64 + 4] = 7;
    check_tamper("ELF64 W^X PT_LOAD", &witness_ok, &trace_ok, &bad_wx_equiv);

    let text_off =
        zero::asm::elf64::find_text_offset_in_elf(&equiv_ok.bytes).expect("find .text offset");
    equiv_ok.bytes[text_off] ^= 0xFF;
    check_tamper("ELF64 .text 1-byte flip", &witness_ok, &trace_ok, &equiv_ok);
}

#[test]
fn e2e_cyclic_mir_no_domain_hints_zen2_parity() {
    assert!(!CYCLIC_SLICE_ACC_SRC.contains("@domain"));
    let module = zero::fe::compile_source_via_rustc_mir("cyclic_slice_acc", CYCLIC_SLICE_ACC_SRC)
        .expect("mir cyclic_slice_acc");
    module.validate().expect("validate mir cyclic");
    let func = &module.functions[0];

    let xs = [10i64, -4, 7, 100, -25];
    let xs_bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut live_outs = Vec::new();
    for n in [0i64, 3, 5, 10] {
        let spec = zero::asm::ExecSpec {
            buf_inputs: vec![xs_bytes.clone()],
            scalar_args: vec![n],
            bench_iters: 1,
            ..zero::asm::ExecSpec::default()
        };
        let bundle = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec),
        )
        .unwrap_or_else(|e| panic!("cyclic E2E n={n}: {e}"));
        assert_eq!(bundle.opt.reg_map.spills, 0);
        let elf_bytes = match &bundle.artifact {
            CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
            _ => unreachable!(),
        };
        let (stdout, _) = run_elf_exec_atomic("cyclic_mir_e2e", elf_bytes).expect("run cyclic");
        let got = i64::from_le_bytes(stdout[..8].try_into().expect("8 bytes"));
        let expected = ref_cyclic_slice_acc(&xs, n as usize);
        assert_eq!(got, expected, "cyclic parity mismatch at n={n}");
        live_outs.push(got);
    }
    assert_ne!(live_outs[0], live_outs[1]);
    assert_ne!(live_outs[1], live_outs[2]);
    assert_eq!(live_outs[2], live_outs[3]);

    compile_and_verify_function(
        func,
        ArchProfile::Aarch64Neon,
        &CompileTarget::Aarch64Object,
    )
    .expect("cyclic aarch64");
    compile_and_verify_function(func, ArchProfile::Wasm32Simd128, &CompileTarget::Wasm32)
        .expect("cyclic wasm32");
}

#[test]
fn knockout_6_leszek_hoisted_load_past_guard_e2e() {
    let module = zero::fe::parse_rust_module(FOUR_DEFECT_UNSAFE_SRC).expect("parse 4-defect");
    let func = module
        .functions
        .iter()
        .find(|f| f.name == "defect_uninit_or_guard")
        .expect("defect_uninit_or_guard");
    let in_mod = RvsdgModule::single(func.clone());

    let mut arr = [0u64; 16];
    for (idx, slot) in arr.iter_mut().enumerate() {
        *slot = (idx as u64 + 1) * 100;
    }
    let arr_bytes: Vec<u8> = arr.iter().flat_map(|x| x.to_le_bytes()).collect();
    let spec = zero::asm::ExecSpec {
        buf_inputs: vec![arr_bytes],
        scalar_args: vec![5],
        bench_iters: 1,
        ..zero::asm::ExecSpec::default()
    };
    let bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Exec(spec))
            .expect("defect_uninit_or_guard E2E");
    let (elf_bytes, equiv_ok) = match &bundle.artifact {
        CertifiedArtifact::X86Exec(c) => (c.elf_bytes.clone(), c.witness.clone()),
        _ => unreachable!(),
    };
    let (stdout, _) = run_elf_exec_atomic("guarded_e2e", &elf_bytes).expect("run guarded");
    let got = u64::from_le_bytes(stdout[..8].try_into().expect("8 bytes"));
    assert_eq!(got, 600);

    let opt_func = &bundle.opt.optimized.func;
    let opt_mod = RvsdgModule::single(opt_func.clone());
    let base_ok = zero::tcb::verify_all(
        &in_mod,
        &opt_mod,
        &bundle.opt.pre_fixpoint.witness,
        &bundle.opt.trace,
        &equiv_ok,
    );
    assert!(
        base_ok.is_ok(),
        "baseline verify_all must pass: {base_ok:?}"
    );
    let post_ok = zero::tcb::check_safety(&opt_mod, &bundle.opt.post_fixpoint.witness);
    assert!(
        post_ok.is_ok(),
        "post_fixpoint safety must pass: {post_ok:?}"
    );

    // Locate a live Region::proof_guards binding in the certified optimized RVSDG where
    // both guard and guarded memory op reside in the same region and can be swapped.
    let (guard_rid, op_id, guard_id) = opt_func
        .regions
        .iter()
        .find_map(|reg| {
            reg.proof_guards.iter().find_map(|(&op_id, &guard_id)| {
                let gpos = reg.nodes.iter().position(|&id| id == guard_id)?;
                let opos = reg.nodes.iter().position(|&id| id == op_id)?;
                if gpos < opos {
                    Some((reg.id, op_id, guard_id))
                } else {
                    None
                }
            })
        })
        .expect("certified guarded kernel must retain an intra-region proof_guards binding");

    // Hoist the guarded memory op above its bound guard in the certified function.
    let mut hoisted_opt_func = opt_func.clone();
    let gpos = hoisted_opt_func.regions[guard_rid]
        .nodes
        .iter()
        .position(|&id| id == guard_id)
        .expect("guard_pos");
    let opos = hoisted_opt_func.regions[guard_rid]
        .nodes
        .iter()
        .position(|&id| id == op_id)
        .expect("op_pos");
    hoisted_opt_func.regions[guard_rid].nodes.remove(opos);
    hoisted_opt_func.regions[guard_rid]
        .nodes
        .insert(gpos, op_id);
    let hoisted_opt_mod = RvsdgModule::single(hoisted_opt_func);

    let hoisted_post = zero::tcb::check_safety(&hoisted_opt_mod, &bundle.opt.post_fixpoint.witness);
    assert_ne!(
        post_ok.is_ok(),
        hoisted_post.is_ok(),
        "hoisting guarded op above bound guard must fail closed"
    );
    assert_eq!(
        hoisted_post,
        Err(DangerSignal::HoistedPastGuard {
            node: op_id,
            guard: guard_id,
            region: guard_rid,
        })
    );

    // Also prove full zero_tcb::verify_all fails closed with HoistedPastGuard when an input
    // artifact has a guarded op hoisted above its Region::proof_guards anchor.
    let (in_rid, in_op, in_guard) = func
        .regions
        .iter()
        .find_map(|reg| {
            reg.proof_guards.iter().find_map(|(&op_id, &guard_id)| {
                let gpos = reg.nodes.iter().position(|&id| id == guard_id)?;
                let opos = reg.nodes.iter().position(|&id| id == op_id)?;
                if gpos < opos {
                    Some((reg.id, op_id, guard_id))
                } else {
                    None
                }
            })
        })
        .expect("input guarded kernel must emit intra-region proof_guards binding");
    let mut hoisted_in_func = func.clone();
    if let Op::Load { mem, buf, idx } = hoisted_in_func.nodes[in_op].op {
        if idx == in_guard {
            if let Op::BoundsCheck { idx: inner, .. } = hoisted_in_func.nodes[in_guard].op {
                hoisted_in_func.nodes[in_op].op = Op::Load {
                    mem,
                    buf,
                    idx: inner,
                };
            }
        }
    }
    let in_gpos = hoisted_in_func.regions[in_rid]
        .nodes
        .iter()
        .position(|&id| id == in_guard)
        .expect("in_gpos");
    let in_opos = hoisted_in_func.regions[in_rid]
        .nodes
        .iter()
        .position(|&id| id == in_op)
        .expect("in_opos");
    hoisted_in_func.regions[in_rid].nodes.remove(in_opos);
    hoisted_in_func.regions[in_rid].nodes.insert(in_gpos, in_op);
    let hoisted_in_mod = RvsdgModule::single(hoisted_in_func);

    let hoisted_verify_all = zero::tcb::verify_all(
        &hoisted_in_mod,
        &opt_mod,
        &bundle.opt.pre_fixpoint.witness,
        &bundle.opt.trace,
        &equiv_ok,
    );
    assert_ne!(
        base_ok.is_ok(),
        hoisted_verify_all.is_ok(),
        "verify_all must fail closed when guarded op is hoisted past its bound guard"
    );
    assert_eq!(
        hoisted_verify_all,
        Err(DangerSignal::HoistedPastGuard {
            node: in_op,
            guard: in_guard,
            region: in_rid,
        })
    );
}

#[test]
fn e2e_cli_tv_emitted_paeth_bytes_unsat_and_rex_r_bit_flip_sat_knockout() {
    let module = zero::fe::parse_rust_module(ZCC_PAETH_PRED8_SRC).expect("parse zcc_paeth_pred8");
    module.validate().expect("validate zcc_paeth_pred8");
    let func = &module.functions[0];

    let mut bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function zcc_paeth_pred8");

    let tb_pre = &bundle.proof.trust_boundary;
    assert!(tb_pre.tcb_def_init_checked);
    assert!(tb_pre.no_opcode_punning);
    assert!(tb_pre.packed_dbm_active);
    assert!(tb_pre.requires_caller_noalias);
    assert_eq!(tb_pre.axioms_sha256, zero::tcb::ZERO_AXIOMS_SHA256);
    assert_eq!(tb_pre.tcb_spec_sha256, zero::tcb::ZERO_TCB_SPEC_SHA256);
    assert_eq!(
        tb_pre.byte_tv_domain,
        "tcb_opcode_class_plus_optional_z3_qf_bv_bytes"
    );

    let clean_report =
        verify_x86_bundle_bytes(&mut bundle, 15_000).expect("clean zcc_paeth_pred8 --tv");
    assert_eq!(clean_report.verdict, zero::tv::TvVerdict::ProvenEquivalent);
    assert_eq!(
        bundle.proof.trust_boundary.byte_tv_domain,
        "z3_qf_bv_emitted_bytes_unsat"
    );

    let compiled = match &bundle.artifact {
        CertifiedArtifact::X86Object(c) => c,
        other => panic!("expected X86Object, got {other:?}"),
    };
    let kernel_len = compiled
        .witness
        .layout
        .code_len
        .min(compiled.code_bytes.len());
    let mut mutated_bytes = compiled.code_bytes[..kernel_len].to_vec();
    let vex_pos = mutated_bytes
        .iter()
        .position(|&b| b == 0xC4)
        .expect("expected 0xC4 VEX AVX2 prefix in emitted zcc_paeth_pred8 bytes");
    assert!(vex_pos + 2 < mutated_bytes.len());
    mutated_bytes[vex_pos + 1] ^= 0x80;

    let mutated_report = zero::tv::verify_emitted_kernel_bytes(
        &bundle.opt.optimized.func,
        &compiled.witness,
        &mutated_bytes,
        None,
        15_000,
    )
    .expect("mutated zcc_paeth_pred8 VEX byte TV");
    assert_ne!(clean_report.verdict, mutated_report.verdict);
    match mutated_report.verdict {
        zero::tv::TvVerdict::Counterexample(model) => assert!(!model.is_empty()),
        other => panic!("expected Counterexample for 1-bit VEX.R mutation, got {other:?}"),
    }

    // Scalar REX.R 1-bit flip knockout on branchless `rans_refill_branchless`.
    let rans_mod =
        zero::fe::parse_rust_module(RANS_REFILL_BRANCHLESS_SRC).expect("parse rans_refill");
    let rans_fn = &rans_mod.functions[0];
    let mut rans_bundle =
        compile_and_verify_function(rans_fn, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function rans_refill_branchless");
    let rans_clean = verify_x86_bundle_bytes(&mut rans_bundle, 15_000)
        .expect("clean rans_refill_branchless --tv");
    assert_eq!(rans_clean.verdict, zero::tv::TvVerdict::ProvenEquivalent);
    let rans_compiled = match &rans_bundle.artifact {
        CertifiedArtifact::X86Object(c) => c,
        other => panic!("expected X86Object, got {other:?}"),
    };
    let rans_klen = rans_compiled
        .witness
        .layout
        .code_len
        .min(rans_compiled.code_bytes.len());
    let mut rans_mutated = rans_compiled.code_bytes[..rans_klen].to_vec();
    let rex_pos = rans_mutated
        .windows(3)
        .position(|w| {
            (0x40..=0x4F).contains(&w[0])
                && matches!(
                    w[1],
                    0x01 | 0x03
                        | 0x09
                        | 0x0B
                        | 0x21
                        | 0x23
                        | 0x29
                        | 0x2B
                        | 0x31
                        | 0x33
                        | 0x39
                        | 0x3B
                        | 0x85
                        | 0x89
                        | 0x8B
                )
                && w[2] >= 0xC0
        })
        .expect("expected REX-prefixed reg-reg op in rans_refill_branchless");
    rans_mutated[rex_pos] ^= 0x04;
    let rans_bad = zero::tv::verify_emitted_kernel_bytes(
        &rans_bundle.opt.optimized.func,
        &rans_compiled.witness,
        &rans_mutated,
        None,
        15_000,
    )
    .expect("mutated rans REX.R byte TV");
    assert_ne!(rans_clean.verdict, rans_bad.verdict);
    match rans_bad.verdict {
        zero::tv::TvVerdict::Counterexample(model) => assert!(!model.is_empty()),
        other => panic!("expected Counterexample for REX.R mutation, got {other:?}"),
    }

    // Exercise the live `zero-cli compile ... --emit-elf ... --tv` CLI binary end-to-end.
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let src_path = tmp_dir.join(format!("zero_cli_paeth_tv_{pid}.rs"));
    let obj_path = tmp_dir.join(format!("zero_cli_paeth_tv_{pid}.o"));
    std::fs::write(&src_path, ZCC_PAETH_PRED8_SRC).expect("write temp paeth source");

    let stdout = run_zero_cli(&[
        "compile",
        src_path.to_str().expect("utf8 src path"),
        "--emit-elf",
        obj_path.to_str().expect("utf8 obj path"),
        "--tv",
    ]);
    let obj_bytes = std::fs::read(&obj_path).unwrap_or_default();
    let _ = std::fs::remove_file(&src_path);
    let _ = std::fs::remove_file(&obj_path);

    assert!(stdout.contains("COMPILED_ELF fn=zcc_paeth_pred8"));
    assert!(stdout.contains("TV_BYTES fn=zcc_paeth_pred8 verdict=ProvenEquivalent"));
    assert!(stdout.contains("scope=UniversalQFBV"));
    assert!(stdout.contains("byte_tv_domain=z3_qf_bv_emitted_bytes_unsat"));
    assert!(stdout.contains(zero::tcb::ZERO_TCB_SPEC_SHA256));
    zero::asm::verify_elf64_object(&obj_bytes).expect("valid ELF64 object");
}

fn parse_kv_usize(line: &str, key: &str) -> usize {
    let prefix = format!("{key}=");
    line.split_whitespace()
        .find_map(|tok| {
            tok.trim_matches(|c| c == '(' || c == ')')
                .strip_prefix(&prefix)
        })
        .unwrap_or_else(|| panic!("missing {key}= in `{line}`"))
        .parse::<usize>()
        .unwrap_or_else(|e| panic!("bad {key}= in `{line}`: {e}"))
}

#[test]
fn e2e_cli_catalyze_workspace_self_audit_and_seven_way_conservation() {
    let crates_dir = workspace_root().join("src");
    let crates_str = crates_dir.to_str().expect("utf8 crates dir");

    // 1. Text format: assert Wave 5 7-way orthogonal conservation, hot_spills == 0, safety_errors == 0.
    let stdout_text = run_zero_cli(&["--catalyze", crates_str, "--format", "text"]);
    let cat_line = stdout_text
        .lines()
        .find(|l| l.starts_with("[ZERO-CATALYZE]"))
        .expect("missing [ZERO-CATALYZE] line");
    let tiers_line = stdout_text
        .lines()
        .find(|l| l.starts_with("[ZERO-TIERS]"))
        .expect("missing [ZERO-TIERS] line");

    let fns = parse_kv_usize(cat_line, "fns");
    let proven = parse_kv_usize(cat_line, "proven");
    let censored = parse_kv_usize(cat_line, "censored");
    let tcb_mir_ratio = parse_kv_usize(cat_line, "tcb_mir_ratio_permille");
    let hot_spills = parse_kv_usize(cat_line, "hot_spills");
    let safety_errors = parse_kv_usize(cat_line, "safety_errors");

    let tcb_compiled = parse_kv_usize(tiers_line, "tcb_compiled");
    let native_elf = parse_kv_usize(tiers_line, "native_elf");
    let mir_barrier_tcb = parse_kv_usize(tiers_line, "mir_barrier_tcb");
    let fe_fallback_tcb = parse_kv_usize(tiers_line, "fe_fallback_tcb");
    let mir_fns_indexed = parse_kv_usize(tiers_line, "mir_fns_indexed");
    let static_prover = parse_kv_usize(tiers_line, "static_prover");
    let async_mealy = parse_kv_usize(tiers_line, "async_mealy");
    let host_shell = parse_kv_usize(tiers_line, "host_shell");
    let tier_censored = parse_kv_usize(tiers_line, "censored");

    assert_eq!(
        native_elf + mir_barrier_tcb + fe_fallback_tcb,
        tcb_compiled,
        "orthogonal 3-way TCB sub-counters must sum to tcb_compiled"
    );
    assert!(
        tcb_compiled >= 400,
        "expected tcb_compiled >= 400, got {tcb_compiled}"
    );
    assert!(
        mir_fns_indexed > 0,
        "expected mir_fns_indexed > 0, got {mir_fns_indexed}"
    );
    assert!(
        tcb_mir_ratio >= 400,
        "expected tcb_mir_ratio_permille >= 400, got {tcb_mir_ratio}"
    );
    assert_eq!(hot_spills, 0, "expected 0 hot_spills, got {hot_spills}");
    assert_eq!(safety_errors, 0, "expected 0 safety errors");
    assert!(tiers_line.contains("conserved=true"));
    assert_eq!(tier_censored, censored);
    assert_eq!(
        native_elf
            + mir_barrier_tcb
            + fe_fallback_tcb
            + static_prover
            + async_mealy
            + host_shell
            + tier_censored,
        fns
    );
    assert_eq!(
        tcb_compiled + static_prover + async_mealy + host_shell,
        proven
    );
    assert_eq!(proven + censored, fns);

    // 2. Markdown format: assert zero blank table cells.
    let out_md = std::process::Command::new(env!("CARGO_BIN_EXE_zero-cli"))
        .args(["--catalyze", crates_str, "--format", "md"])
        .output()
        .expect("run zero-cli --catalyze --format md");
    assert!(out_md.status.success());
    let md = String::from_utf8_lossy(&out_md.stdout);
    assert!(md.contains("| M_obs (permille) |"));
    for (idx, line) in md.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('|') && trimmed.ends_with('|') {
            for cell in trimmed.trim_matches('|').split('|').map(str::trim) {
                assert!(
                    !cell.is_empty(),
                    "blank markdown table cell on line {}: {line}",
                    idx + 1
                );
            }
        }
    }

    // 3. JSON format + --perf smoke.
    let out_json = std::process::Command::new(env!("CARGO_BIN_EXE_zero-cli"))
        .args(["--catalyze", crates_str, "--format", "json"])
        .output()
        .expect("run zero-cli --catalyze --format json");
    assert!(out_json.status.success());
    let json = String::from_utf8_lossy(&out_json.stdout);
    assert!(json.contains("\"mir_fns_indexed\":"));
    assert!(json.contains("\"m_obs_permille\":"));
    assert!(json.contains("\"native_elf_fns\":"));
    assert!(json.contains("\"mir_barrier_tcb_fns\":"));
    assert!(json.contains("\"fe_fallback_tcb_fns\":"));
    assert!(json.contains("\"hot_spills\":0"));
    assert!(json.contains("\"safety_errors\":0"));

    let out_perf = std::process::Command::new(env!("CARGO_BIN_EXE_zero-cli"))
        .args(["--perf", crates_str, "--format", "md"])
        .output()
        .expect("run zero-cli --perf --format md");
    assert!(out_perf.status.success());
    let perf_md = String::from_utf8_lossy(&out_perf.stdout);
    assert!(perf_md.contains("# Zero Audit Performance Report"));
}

#[test]
fn e2e_cli_fuzz_tv_train_seed_zero_sound_outliers() {
    let stdout = run_zero_cli(&[
        "--fuzz-tv",
        "--seed",
        "0x5452_4149_4E5F_3035",
        "--count",
        "8",
        "--z3-timeout-ms",
        "4000",
        "--format",
        "json",
    ]);
    for pat in [
        "\"seed_hex\":\"0x545241494e5f3035\"",
        "\"generated\":8",
        "\"sound_outliers\":0",
        "\"z3_decode_errors\":0",
        "\"z3_unknown\":",
    ] {
        assert!(stdout.contains(pat), "missing {pat}: stdout={stdout}");
    }
}
