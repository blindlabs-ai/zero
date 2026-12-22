// Copyright 2026 BlindLabs
//! `[ADM]` Rust Laws for the unified `FormalTargetIsa` narrow-waist trait:
//! - Runs the exact same generic `certify_function_on_isa` driver across ALL 4
//!   silicon targets (`X86_64Avx2Isa`, `Arm64NeonIsa`, `AppleMetal4Isa`, `Wasm32SimdIsa`).
//! - Verifies Single-Axiom cross-ISA convergence (`x86 == arm64 == wasm32` exact 64-bit
//!   and `metal == (arm64 & 0xFFFF_FFFF)` exact `Z/2^64 -> Z/2^32` ring homomorphism).
//! - Verifies counterfactual knockouts: 1-byte `ZICF0001` tamper, 1-instruction-byte
//!   mutation failing live Z3 `QF_BV` TV on all 4 ISAs, and `Ushr(1<<32, 1)` rejected
//!   fail-closed by `AppleMetal4Isa::verify_z3_tv`.

use zero::cli::icf_cli::{IcfContainer, verify_icf_bytes};
use zero::ir::{CmpKind, ElemTy, Function, Op, ValueDomain};
use zero::tv::arm64_machine::{Arm64Op, encode_arm64_op};
use zero::tv::formal_isa::{
    AppleMetal4Isa, Arm64NeonIsa, FormalTargetIsa, Wasm32SimdIsa, X86_64Avx2Isa,
    certify_function_on_isa,
};
use zero::tv::is_compiled_from::IcfTarget;
use zero::tv::metal_machine::{MetalOp, ZMTL_HEADER_LEN, build_zmtl_container, decode_zmtl_container};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn build_pure_ring_rvsdg() -> Function {
    let mut f = Function::new("formal_isa_pure_ring");
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let c = f.push_node(root, ElemTy::I64, Op::ConstInt(0x5A3C));
    let s = f.push_node(root, ElemTy::I64, Op::Add(p0, p1));
    let x = f.push_node(root, ElemTy::I64, Op::BitXor(p0, c));
    let m = f.push_node(root, ElemTy::I64, Op::Mul(s, x));
    let d = f.push_node(root, ElemTy::I64, Op::Sub(m, p1));
    let a = f.push_node(root, ElemTy::I64, Op::BitAnd(p0, p1));
    let res = f.push_node(root, ElemTy::I64, Op::BitOr(d, a));
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

fn build_ushr_high_bit_rvsdg() -> Function {
    let mut f = Function::new("formal_isa_ushr_non_hom");
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let c_one = f.push_node(root, ElemTy::I64, Op::ConstInt(1));
    let c_32 = f.push_node(root, ElemTy::I64, Op::ConstInt(1i64 << 32));
    let mixed = f.push_node(root, ElemTy::I64, Op::BitOr(p0, c_32));
    let shifted = f.push_node(root, ElemTy::I64, Op::Ushr(mixed, c_one));
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![shifted]);
    f
}

fn build_cmp_select_eq_rvsdg() -> Function {
    let mut f = Function::new("formal_isa_cmp_select_eq");
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let p2 = f.add_param("p2", ElemTy::I64, ValueDomain::top());
    let sum = f.push_node(root, ElemTy::I64, Op::Add(p0, p2));
    let diff = f.push_node(root, ElemTy::I64, Op::Sub(p1, p2));
    let eq = f.push_node(root, ElemTy::I64, Op::Cmp(CmpKind::Eq, p0, p1));
    let sel = f.push_node(
        root,
        ElemTy::I64,
        Op::Select {
            cond: eq,
            t_val: sum,
            f_val: diff,
        },
    );
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![sel]);
    f
}

fn make_probes() -> Vec<Vec<u64>> {
    let mut rng = 0x2026_1222_CAFE_BABEu64;
    let mut probes = vec![
        vec![0u64, 0u64],
        vec![1u64, 2u64],
        vec![u64::MAX, 1u64],
        vec![0xFFFF_FFFF_0000_0001u64, 0x0000_0001_FFFF_FFFFu64],
    ];
    for _ in 0..20 {
        probes.push(vec![splitmix64(&mut rng), splitmix64(&mut rng)]);
    }
    probes
}

fn assert_icf_tamper_knockout(sealed: &[u8], source: &[u8], label: &str) {
    assert!(
        verify_icf_bytes(sealed, Some(source)).is_ok(),
        "{label}: untampered sealed container must pass"
    );
    let mid = sealed.len() >> 1;
    let tail = sealed.len().saturating_sub(16);
    for (tag, off) in [("body", 0usize), ("mid", mid), ("tail", tail)] {
        let mut tampered = sealed.to_vec();
        tampered[off] ^= 0x01;
        assert!(
            verify_icf_bytes(&tampered, Some(source)).is_err(),
            "{label}: 1-byte flip at {tag} ({off}) must fail verify_icf_bytes"
        );
    }
}

#[test]
fn law_formal_target_isa_four_way_convergence_and_knockouts() {
    let func = build_pure_ring_rvsdg();
    let source = b"fn formal_isa_pure_ring(p0: i64, p1: i64) -> i64 { ((p0+p1)*(p0^0x5a3c)-p1)|(p0&p1) }";
    let probes = make_probes();

    let x86 = X86_64Avx2Isa;
    let arm64 = Arm64NeonIsa;
    let metal = AppleMetal4Isa;
    let wasm32 = Wasm32SimdIsa;

    let r_x86 = certify_function_on_isa(&x86, &func, source, &probes)
        .expect("X86_64Avx2Isa certify_function_on_isa must pass");
    let r_arm = certify_function_on_isa(&arm64, &func, source, &probes)
        .expect("Arm64NeonIsa certify_function_on_isa must pass");
    let r_mtl = certify_function_on_isa(&metal, &func, source, &probes)
        .expect("AppleMetal4Isa certify_function_on_isa must pass");
    let r_wasm = certify_function_on_isa(&wasm32, &func, source, &probes)
        .expect("Wasm32SimdIsa certify_function_on_isa must pass");

    assert_eq!(r_x86.icf_summary.container, IcfContainer::Elf64);
    assert_eq!(r_x86.target, IcfTarget::X86_64Avx2);
    assert_eq!(r_x86.carrier_bits, 64);

    assert_eq!(r_arm.icf_summary.container, IcfContainer::MachoArm64);
    assert_eq!(r_arm.target, IcfTarget::MachoArm64);
    assert_eq!(r_arm.carrier_bits, 64);

    assert_eq!(r_mtl.icf_summary.container, IcfContainer::MetalZmtl);
    assert_eq!(r_mtl.target, IcfTarget::MetalAir);
    assert_eq!(r_mtl.carrier_bits, 32);
    assert!(
        r_mtl
            .artifact
            .aux_text
            .as_deref()
            .is_some_and(|s| s.contains("kernel void")),
        "Metal 4 adapter must emit MSL kernel source"
    );

    assert_eq!(r_wasm.icf_summary.container, IcfContainer::Wasm32);
    assert_eq!(r_wasm.target, IcfTarget::Wasm32Simd128);
    assert_eq!(r_wasm.carrier_bits, 64);

    assert!(r_x86.smt2_bytes_len > 0 && r_x86.icf_summary.z3_unsat);
    assert!(r_arm.smt2_bytes_len > 0 && r_arm.icf_summary.z3_unsat);
    assert!(r_mtl.smt2_bytes_len > 0 && r_mtl.icf_summary.z3_unsat);
    assert!(r_wasm.smt2_bytes_len > 0 && r_wasm.icf_summary.z3_unsat);

    // Cross-ISA bundle rejection: Arm64NeonIsa artifact passed to other ISAs MUST fail closed.
    let arm_tv = arm64
        .verify_z3_tv(&func, &r_arm.artifact)
        .expect("arm64 valid tv proof");
    assert!(wasm32.eval_artifact(&r_arm.artifact, &probes[0]).is_err());
    assert!(wasm32.verify_z3_tv(&func, &r_arm.artifact).is_err());
    assert!(wasm32.seal_icf(&func, &r_arm.artifact, &arm_tv, source).is_err());
    assert!(x86.eval_artifact(&r_arm.artifact, &probes[0]).is_err());
    assert!(x86.verify_z3_tv(&func, &r_arm.artifact).is_err());
    assert!(x86.seal_icf(&func, &r_arm.artifact, &arm_tv, source).is_err());
    assert!(metal.eval_artifact(&r_arm.artifact, &probes[0]).is_err());
    assert!(metal.verify_z3_tv(&func, &r_arm.artifact).is_err());
    assert!(metal.seal_icf(&func, &r_arm.artifact, &arm_tv, source).is_err());

    // Cross-ISA Single-Axiom convergence + counterfactual non-degeneracy.
    let mut prev_out: Option<u64> = None;
    let mut saw_distinct = false;
    for args in &probes {
        let x86_out = x86.eval_artifact(&r_x86.artifact, args).expect("x86 eval");
        let arm_out = arm64.eval_artifact(&r_arm.artifact, args).expect("arm64 eval");
        let wasm_out = wasm32.eval_artifact(&r_wasm.artifact, args).expect("wasm32 eval");
        let metal_out = metal.eval_artifact(&r_mtl.artifact, args).expect("metal eval");

        assert_eq!(x86_out, arm_out, "x86_64 and arm64 must match bit-for-bit on {args:?}");
        assert_eq!(arm_out, wasm_out, "arm64 and wasm32 must match bit-for-bit on {args:?}");
        assert_eq!(
            metal_out,
            arm_out & 0xFFFF_FFFF,
            "Metal 4 must equal exact Z/2^64 -> Z/2^32 ring quotient on {args:?}"
        );
        if let Some(p) = prev_out
            && p != arm_out
        {
            saw_distinct = true;
        }
        prev_out = Some(arm_out);
    }
    assert!(saw_distinct, "output must vary counterfactually across SplitMix64 probes");

    // Knockout 1: 1-byte tamper inside ANY of the 4 sealed ZICF0001 containers fails.
    assert_icf_tamper_knockout(&r_x86.sealed_bytes, source, "x86_64");
    assert_icf_tamper_knockout(&r_arm.sealed_bytes, source, "arm64");
    assert_icf_tamper_knockout(&r_mtl.sealed_bytes, source, "metal4");
    assert_icf_tamper_knockout(&r_wasm.sealed_bytes, source, "wasm32");

    // Knockout 2: Mutating a compiled instruction byte fails verify_z3_tv on ALL 4 ISAs.
    // (a) x86-64: flip a byte inside the emitted kernel code stream.
    let mut bad_x86 = r_x86.artifact.clone();
    bad_x86.code_bytes[0] ^= 0x08;
    assert!(
        x86.verify_z3_tv(&func, &bad_x86).is_err(),
        "x86_64 mutated instruction byte must fail verify_z3_tv"
    );

    // (b) ARM64: replace the trailing return register copy/op with a wrong Add(X0=X0+X0) or Xor.
    let mut bad_arm = r_arm.artifact.clone();
    let bogus_add = encode_arm64_op(Arm64Op::Add {
        rd: 0,
        rn: 0,
        rm: 1,
        set_flags: false,
    })
    .expect("encode bogus arm64 op");
    let ret_pos = bad_arm.code_bytes.len().saturating_sub(8);
    bad_arm.code_bytes[ret_pos..ret_pos + 4].copy_from_slice(&bogus_add);
    assert!(
        arm64.verify_z3_tv(&func, &bad_arm).is_err(),
        "ARM64 mutated instruction word must fail verify_z3_tv"
    );

    // (c) Metal 4: mutate an instruction word inside ZMTL0001 bytecode (keep Ret valid).
    let (tg_budget, mut mtl_ops) =
        decode_zmtl_container(&r_mtl.artifact.code_bytes).expect("decode zmtl");
    let last_alu = mtl_ops
        .iter()
        .rposition(|op| matches!(op, MetalOp::OrI32 { .. } | MetalOp::AddI32 { .. }))
        .expect("metal alu op");
    mtl_ops[last_alu] = MetalOp::XorI32 { rd: 0, ra: 0, rb: 1 };
    let mut bad_mtl = r_mtl.artifact.clone();
    bad_mtl.code_bytes = build_zmtl_container(tg_budget, &mtl_ops).expect("rebuild zmtl");
    assert!(bad_mtl.code_bytes.len() > ZMTL_HEADER_LEN);
    assert!(
        metal.verify_z3_tv(&func, &bad_mtl).is_err(),
        "Metal 4 mutated ZMTL instruction must fail verify_z3_tv"
    );

    // (d) Wasm32: mutate the final i64.or opcode (0x84) into i64.xor (0x85) inside body bytes.
    let mut bad_wasm = r_wasm.artifact.clone();
    let or_pos = bad_wasm
        .code_bytes
        .iter()
        .position(|&b| b == 0x84)
        .expect("wasm i64.or opcode byte");
    bad_wasm.code_bytes[or_pos] = 0x85;
    assert!(
        wasm32.verify_z3_tv(&func, &bad_wasm).is_err(),
        "Wasm32 mutated opcode byte must fail verify_z3_tv"
    );

    // Knockout 3: Non-ring-homomorphic Ushr(p0 | (1<<32), 1) fails closed on Metal 4 Z3 TV.
    let non_hom = build_ushr_high_bit_rvsdg();
    let mtl_non_hom_art = metal
        .compile_scalar(&non_hom)
        .expect("Metal 4 compiles Ushr syntax before Z3 ring-quotient gate");
    assert!(
        metal.verify_z3_tv(&non_hom, &mtl_non_hom_art).is_err(),
        "Metal 4 must reject non-ring-homomorphic Ushr(1<<32, 1) with sat knockout"
    );
    assert!(
        certify_function_on_isa(&metal, &non_hom, b"ushr_high_bit", &[vec![0u64]]).is_err(),
        "certify_function_on_isa must fail closed for Ushr(1<<32, 1) on Metal 4"
    );
}

#[test]
fn law_formal_target_isa_cmp_select_eq_and_metal_high_bits_knockout() {
    let func = build_cmp_select_eq_rvsdg();
    let source = b"fn cmp_sel(p0: i64, p1: i64, p2: i64) -> i64 { if p0 == p1 { p0 + p2 } else { p1 - p2 } }";
    let mut rng = 0x51A7_9E37_79B9_7F4Au64;
    let mut probes = vec![
        vec![7u64, 7u64, 100u64],
        vec![7u64, 8u64, 100u64],
        vec![1u64 << 32, 0u64, 99u64],
    ];
    for _ in 0..8 {
        let a = splitmix64(&mut rng);
        let b = splitmix64(&mut rng);
        let c = splitmix64(&mut rng);
        probes.push(vec![a, b, c]);
    }

    let x86 = X86_64Avx2Isa;
    let arm64 = Arm64NeonIsa;
    let metal = AppleMetal4Isa;
    let wasm32 = Wasm32SimdIsa;

    let r_x86 = certify_function_on_isa(&x86, &func, source, &probes)
        .expect("x86_64 cmp/select eq must certify");
    let r_arm = certify_function_on_isa(&arm64, &func, source, &probes)
        .expect("arm64 cmp/select eq must certify");
    let r_wasm = certify_function_on_isa(&wasm32, &func, source, &probes)
        .expect("wasm32 cmp/select eq must certify");

    for args in &probes {
        let ox = x86.eval_artifact(&r_x86.artifact, args).expect("x86 eval");
        let oa = arm64.eval_artifact(&r_arm.artifact, args).expect("arm64 eval");
        let ow = wasm32.eval_artifact(&r_wasm.artifact, args).expect("wasm32 eval");
        assert_eq!(ox, oa, "x86_64 == arm64 on cmp/select {args:?}");
        assert_eq!(oa, ow, "arm64 == wasm32 on cmp/select {args:?}");
    }

    // Unrestricted 64-bit equality does NOT commute with mod 2^32 (1<<32 != 0 in Z/2^64, == in Z/2^32).
    let mtl_art = metal.compile_scalar(&func).expect("metal compiles cmp/select syntax");
    assert!(
        metal.verify_z3_tv(&func, &mtl_art).is_err(),
        "Metal 4 must reject unrestricted 64-bit Cmp(Eq) with sat knockout"
    );
    assert!(
        certify_function_on_isa(&metal, &func, source, &probes).is_err(),
        "certify_function_on_isa must fail closed for unrestricted 64-bit Cmp(Eq) on Metal 4"
    );
}
