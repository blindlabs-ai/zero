#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::asm::ExecSpec;
use zero::asm::TargetCpu;
use zero::asm::isle::{DEFAULT_LOOP_SELECTOR_ORDER, select_packed_simd_with_selector};
use zero::cli::bench_multiblock::ref_sgemm_ikj;
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};
use zero::fe::parse_rust_module;
use zero::ir::{
    ArchProfile, DangerSignal, LoopSelectorId, Op, ProofTier, RvsdgModule, SccCallContext, TOP_HI,
};
use zero::opt::fixpoint::analyze_function;
use zero::tcb::check_safety;

fn sgemm_rs_src(n: usize) -> String {
    let nn = n * n;
    format!(
        r#"
pub fn sgemm_f32_{n}(a: &[f32; {nn}], b: &[f32; {nn}], c: &mut [f32; {nn}]) {{
    for i in 0usize..{n}usize {{
        for j in 0usize..{n}usize {{
            let mut acc = 0.0f32;
            for kk in 0usize..{n}usize {{
                acc = a[i * {n}usize + kk].mul_add(b[kk * {n}usize + j], acc);
            }}
            c[i * {n}usize + j] = acc;
        }}
    }}
}}
"#
    )
}

fn gen_f32_matrix(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            let v = (splitmix64(&mut s) % 31) as i64 - 15;
            (v as f32) * 0.0625
        })
        .collect()
}

fn f32s_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn run_sgemm_parity_case(n: usize, seed1: u64, seed2: u64) {
    assert_ne!(seed1, seed2);
    let src = sgemm_rs_src(n);
    let module = parse_rust_module(&src).expect("parse raw .rs SGEMM");
    let func = &module.functions[module.entry];

    let fix = analyze_function(func).expect("fixpoint analyze raw .rs SGEMM");
    let tcb_obs = check_safety(&RvsdgModule::single(func.clone()), &fix.witness)
        .expect("TCB check_safety on converged SGEMM witness");
    assert!(tcb_obs > 0);

    let max_idx = i128::from((n * n - 1) as u64);
    let mut checked_bc = 0usize;
    for node in &func.nodes {
        if let Op::BoundsCheck { idx, .. } = node.op {
            let dom = fix
                .node_domains
                .get(&idx)
                .copied()
                .unwrap_or_else(|| func.nodes[idx].ty.natural_domain());
            assert!(
                dom.lo >= 0 && dom.hi <= max_idx && dom.hi < TOP_HI,
                "N={n} node {idx} BoundsCheck idx domain poisoned: {dom:?}"
            );
            checked_bc += 1;
        }
    }
    assert!(
        checked_bc >= 3,
        "expected >= 3 BoundsCheck nodes, got {checked_bc}"
    );

    let a1 = gen_f32_matrix(n * n, seed1);
    let b1 = gen_f32_matrix(n * n, seed1 ^ 0xA5A5_5A5A_1234_5678);
    let mut ref1 = vec![0.0f32; n * n];
    ref_sgemm_ikj(&a1, &b1, &mut ref1, n, n, n);

    let spec1 = ExecSpec {
        buf_inputs: vec![
            f32s_to_le_bytes(&a1),
            f32s_to_le_bytes(&b1),
            vec![0u8; n * n * 4],
        ],
        primary_out_buf: Some(2),
        ..ExecSpec::default()
    };
    let bundle = compile_and_verify_function(
        func,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Exec(spec1),
    )
    .unwrap_or_else(|e| panic!("compile_and_verify_function N={n}: {e}"));

    for node in &bundle.opt.optimized.func.nodes {
        if let Op::Load { idx, .. } | Op::Store { idx, .. } = node.op {
            assert!(
                !matches!(
                    bundle.opt.optimized.func.nodes[idx].op,
                    Op::BoundsCheck { .. }
                ),
                "N={n} must unwrap Op::BoundsCheck from Load/Store idx before lowering"
            );
        }
    }
    assert_eq!(bundle.opt.reg_map.spills, 0, "N={n} must have 0 spills");
    assert_eq!(
        bundle.opt.reg_map.hot_spills, 0,
        "N={n} must have 0 hot spills"
    );
    assert_eq!(
        bundle.proof.trust_boundary.proof_tier,
        ProofTier::FloatApproxSafety
    );

    let sel = select_packed_simd_with_selector(
        &bundle.opt.optimized.func,
        Some(&bundle.opt.post_fixpoint.witness),
        &bundle.opt.reg_map,
        ArchProfile::X86_64Avx2,
        TargetCpu::Zen2,
        &SccCallContext::default_zipf(),
        &DEFAULT_LOOP_SELECTOR_ORDER,
    );
    assert_eq!(
        sel.as_ref().map(|(id, _)| *id),
        Some(LoopSelectorId::SgemmAvx2),
        "N={n} must select SgemmAvx2"
    );

    let compiled1 = match &bundle.artifact {
        CertifiedArtifact::X86Exec(c) => c,
        _ => unreachable!(),
    };
    let klen = compiled1
        .witness
        .layout
        .code_len
        .min(compiled1.code_bytes.len());
    let code = &compiled1.code_bytes[..klen];
    assert!(code.contains(&0xC4), "N={n} must emit 0xC4 VEX");
    assert!(
        code.windows(4).any(|w| w[0] == 0xC4 && w[3] == 0xB8),
        "N={n} must emit VEX FMA3"
    );

    let (out1, _) = run_elf_exec_atomic(&format!("t1_sgemm_{n}_s1"), &compiled1.elf_bytes)
        .expect("run ET_EXEC s1");
    assert_eq!(out1.len(), n * n * 4);
    let max_err1 = out1
        .chunks_exact(4)
        .enumerate()
        .fold(0.0f32, |mx, (i, ch)| {
            let got = f32::from_le_bytes(ch.try_into().unwrap());
            mx.max((got - ref1[i]).abs())
        });
    assert!(max_err1 <= 1e-4, "N={n} s1 max_err={max_err1} > 1e-4");

    let a2 = gen_f32_matrix(n * n, seed2);
    let b2 = gen_f32_matrix(n * n, seed2 ^ 0x55AA_AA55_8765_4321);
    let mut ref2 = vec![0.0f32; n * n];
    ref_sgemm_ikj(&a2, &b2, &mut ref2, n, n, n);
    let spec2 = ExecSpec {
        buf_inputs: vec![
            f32s_to_le_bytes(&a2),
            f32s_to_le_bytes(&b2),
            vec![0u8; n * n * 4],
        ],
        primary_out_buf: Some(2),
        ..ExecSpec::default()
    };
    let bundle2 = compile_and_verify_function(
        func,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Exec(spec2),
    )
    .expect("compile_and_verify s2");
    let elf2 = match &bundle2.artifact {
        CertifiedArtifact::X86Exec(c) => &c.elf_bytes,
        _ => unreachable!(),
    };
    let (out2, _) = run_elf_exec_atomic(&format!("t1_sgemm_{n}_s2"), elf2).expect("run ET_EXEC s2");
    let max_err2 = out2
        .chunks_exact(4)
        .enumerate()
        .fold(0.0f32, |mx, (i, ch)| {
            let got = f32::from_le_bytes(ch.try_into().unwrap());
            mx.max((got - ref2[i]).abs())
        });
    assert!(max_err2 <= 1e-4, "N={n} s2 max_err={max_err2} > 1e-4");
    assert_ne!(
        out1, out2,
        "N={n} counterfactual s1 != s2 must produce distinct outputs"
    );
}

#[test]
fn law_t1_raw_rs_sgemm_64_and_128_narrow_discharge_and_exec_parity() {
    run_sgemm_parity_case(64, 0x1111_2222_3333_4444, 0x9999_8888_7777_6666);
    run_sgemm_parity_case(128, 0xCAFE_BABE_DEAD_BEEF, 0x0123_4567_89AB_CDEF);
}

#[test]
fn law_t1_raw_rs_sgemm_n3_and_n256_goto_narrow_discharge() {
    run_sgemm_parity_case(3, 0x1020_3040_5060_7080, 0x8070_6050_4030_2010);

    let src256 = sgemm_rs_src(256);
    let mod256 = parse_rust_module(&src256).expect("parse N=256 SGEMM");
    let fn256 = &mod256.functions[mod256.entry];
    let b256 =
        compile_and_verify_function(fn256, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function N=256");
    for node in &b256.opt.optimized.func.nodes {
        if let Op::Load { idx, .. } | Op::Store { idx, .. } = node.op {
            assert!(!matches!(
                b256.opt.optimized.func.nodes[idx].op,
                Op::BoundsCheck { .. }
            ));
        }
    }
    assert_eq!(b256.opt.reg_map.spills, 0);
    let sel256 = select_packed_simd_with_selector(
        &b256.opt.optimized.func,
        Some(&b256.opt.post_fixpoint.witness),
        &b256.opt.reg_map,
        ArchProfile::X86_64Avx2,
        TargetCpu::Zen2,
        &SccCallContext::default_zipf(),
        &DEFAULT_LOOP_SELECTOR_ORDER,
    );
    assert_eq!(
        sel256.as_ref().map(|(id, _)| *id),
        Some(LoopSelectorId::SgemmAvx2)
    );
    let obj256 = match &b256.artifact {
        CertifiedArtifact::X86Object(c) => c,
        _ => unreachable!(),
    };
    assert!(obj256.code_bytes.contains(&0xC4));
    assert!(
        obj256
            .code_bytes
            .windows(4)
            .any(|w| w[0] == 0xC4 && w[3] == 0xB8)
    );
}

#[test]
fn law_t1_oob_3deep_inclusive_k_le_n_fails_closed() {
    let oob_src = r#"
pub fn sgemm_oob_64(a: &[f32; 4096], b: &[f32; 4096], c: &mut [f32; 4096]) {
    for i in 0usize..64usize {
        for j in 0usize..64usize {
            let mut acc = 0.0f32;
            for kk in 0usize..=64usize {
                acc = a[i * 64usize + kk].mul_add(b[kk * 64usize + j], acc);
            }
            c[i * 64usize + j] = acc;
        }
    }
}
"#;
    let module = parse_rust_module(oob_src).expect("parse OOB 3-deep loop");
    let func = &module.functions[module.entry];

    let fix_err = analyze_function(func).expect_err("OOB kk <= N must fail closed in fixpoint");
    assert!(
        matches!(fix_err, DangerSignal::FaultOob { .. }),
        "expected FaultOob for kk <= N, got {fix_err:?}"
    );

    let compile_err =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect_err("OOB kk <= N must fail closed in compile_and_verify_function");
    assert!(
        compile_err.contains("oob")
            || compile_err.contains("bounds")
            || compile_err.contains("FaultOob")
            || compile_err.contains("out-of-bounds"),
        "unexpected OOB error detail: {compile_err}"
    );

    // Counterfactual: a forged witness from the valid 0..64 function must also be rejected by TCB on 0..=64.
    let safe_mod = parse_rust_module(&sgemm_rs_src(64)).expect("parse safe SGEMM 64");
    let safe_fn = &safe_mod.functions[safe_mod.entry];
    let safe_fix = analyze_function(safe_fn).expect("safe SGEMM 64 fixpoint");
    let mut forged = safe_fix.witness.clone();
    forged.function_name = func.name.clone();
    assert!(
        check_safety(&RvsdgModule::single(func.clone()), &forged).is_err(),
        "TCB check_safety must reject forged/in-bounds witness on kk <= N IR"
    );
}
