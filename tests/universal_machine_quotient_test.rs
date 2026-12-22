// Copyright 2026 BlindLabs
//! `[ADM]` Rust Laws for `ZeroUniversalMachineQuotient`:
//! - Straight-line pure scalar `i64` + `Op::Cmp`/`Op::Select` across ARM64 Mach-O,
//!   Apple Metal 4 `ZMTL0001` (+ MSL 4.0), and W3C Wasm32 `.wasm`.
//! - K1: `Author != Judge` Metal 4 ring-quotient Z3 TV against `((_ extract 31 0) spec64)`
//!   with adversarial `Ushr(1<<32, 1)`, `Shl(1, 32)`, `Select(1<<32, ...)`, and raw `cond=2`.
//! - K2: Bounded `Theta` (+ `Gamma` guard, `trip=0,1,N`), 128-bit `8x i16` SIMD MAC with
//!   `0x7FFF` poison on Metal lanes `8..31`, live Z3 `unsat -> sat` mutation knockouts,
//!   1-bit `ZICF0001` tamper rejection, and live Node V8 `WebAssembly.Instance` parity.

use zero::cli::icf_cli::{IcfContainer, verify_icf_bytes};
use zero::ir::{CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};
use zero::tv::arm64_machine::Arm64Machine;
use zero::tv::is_compiled_from::IcfTarget;
use zero::tv::metal_machine::{MetalGpuMachine, TG_SRAM_BYTES, decode_zmtl_container};
use zero::tv::universal_compiler::{
    certify_rvsdg_all_targets, certify_simd_mac8h_all_targets, certify_theta_loop_targets,
    compile_rvsdg_to_metal_zmtl, eval_rvsdg_scalar_i64, eval_rvsdg_theta_i64, eval_simd_mac8h_ref,
    is_metal_exact_ring_homomorphic, verify_metal_ring_quotient_z3, verify_simd_mac8h_all_z3,
    verify_theta_step_arm64_z3, verify_theta_step_wasm32_z3,
};
use zero::tv::wasm32_machine::{Wasm32Machine, WasmVal, decode_wasm_ops};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn flip_one_byte_and_assert_icf_err(bytes: &[u8], off: usize, source: &[u8], label: &str) {
    let mut tampered = bytes.to_vec();
    tampered[off] ^= 0x01;
    assert!(verify_icf_bytes(&tampered, Some(source)).is_err(), "{label}: 1-bit tamper must fail");
}

fn build_rich_mix_rvsdg() -> Function {
    let mut f = Function::new("universal_rich_mix");
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let c_mask = f.push_node(root, ElemTy::I64, Op::ConstInt(0x5A3C));
    let c3 = f.push_node(root, ElemTy::I64, Op::ConstInt(3));
    let c2 = f.push_node(root, ElemTy::I64, Op::ConstInt(2));
    let sum = f.push_node(root, ElemTy::I64, Op::Add(p0, p1));
    let x0 = f.push_node(root, ElemTy::I64, Op::BitXor(p0, c_mask));
    let prod = f.push_node(root, ElemTy::I64, Op::Mul(sum, x0));
    let shl = f.push_node(root, ElemTy::I64, Op::Shl(p1, c3));
    let shr = f.push_node(root, ElemTy::I64, Op::Ushr(p0, c2));
    let diff = f.push_node(root, ElemTy::I64, Op::Sub(shl, shr));
    let mix = f.push_node(root, ElemTy::I64, Op::BitXor(prod, diff));
    let and_p = f.push_node(root, ElemTy::I64, Op::BitAnd(p0, p1));
    let res = f.push_node(root, ElemTy::I64, Op::BitOr(mix, and_p));
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

fn build_pure_ring_rvsdg() -> Function {
    let mut f = Function::new("universal_pure_ring");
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

fn build_cmp_select_rvsdg() -> Function {
    let mut f = Function::new("universal_cmp_select");
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let p2 = f.add_param("p2", ElemTy::I64, ValueDomain::top());
    let c_x = f.push_node(root, ElemTy::I64, Op::ConstInt(0x1234));
    let c_3 = f.push_node(root, ElemTy::I64, Op::ConstInt(3));
    let c_77 = f.push_node(root, ElemTy::I64, Op::ConstInt(0x77));
    let sum = f.push_node(root, ElemTy::I64, Op::Add(p0, p2));
    let t0 = f.push_node(root, ElemTy::I64, Op::BitXor(sum, c_x));
    let diff = f.push_node(root, ElemTy::I64, Op::Sub(p1, p2));
    let f0 = f.push_node(root, ElemTy::I64, Op::Mul(diff, c_3));
    let eq = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Eq, p0, p1));
    let s0 = f.push_node(root, ElemTy::I64, Op::Select { cond: eq, t_val: t0, f_val: f0 });
    // Second compare on input pair (p0, p2) keeps exact u32-domain homomorphism with Metal 4.
    let ne = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ne, p0, p2));
    let t1 = f.push_node(root, ElemTy::I64, Op::BitOr(s0, p2));
    let f1 = f.push_node(root, ElemTy::I64, Op::BitXor(s0, c_77));
    let res = f.push_node(root, ElemTy::I64, Op::Select { cond: ne, t_val: t1, f_val: f1 });
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

fn build_raw_select_rvsdg() -> Function {
    let mut f = Function::new("universal_raw_select");
    let root = f.root_region;
    let cond = f.add_param("cond", ElemTy::I64, ValueDomain::top());
    let t_val = f.add_param("t_val", ElemTy::I64, ValueDomain::top());
    let f_val = f.add_param("f_val", ElemTy::I64, ValueDomain::top());
    let res = f.push_node(root, ElemTy::I64, Op::Select { cond, t_val, f_val });
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

fn build_binop_rvsdg(name: &str, make: impl FnOnce(usize, usize) -> Op) -> Function {
    let mut f = Function::new(name);
    let root = f.root_region;
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let res = f.push_node(root, ElemTy::I64, make(p0, p1));
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

fn build_theta_accum_rvsdg() -> Function {
    let mut f = Function::new("universal_theta_accum");
    let root = f.root_region;
    let p_n = f.add_param("n", ElemTy::I64, ValueDomain::top());
    let p_seed = f.add_param("seed", ElemTy::I64, ValueDomain::top());
    let zero = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let b_i = f.add_region_arg(body, ElemTy::I64, None);
    let b_acc = f.add_region_arg(body, ElemTy::I64, None);
    let b_n = f.add_region_arg(body, ElemTy::I64, None);
    let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let c3 = f.push_node(body, ElemTy::I64, Op::ConstInt(3));
    let cx = f.push_node(body, ElemTy::I64, Op::ConstInt(0xA5));
    let a1 = f.push_node(body, ElemTy::I64, Op::Add(b_acc, b_i));
    let a2 = f.push_node(body, ElemTy::I64, Op::Mul(a1, c3));
    let next_acc = f.push_node(body, ElemTy::I64, Op::BitXor(a2, cx));
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(b_i, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ne, next_i, b_n));
    f.set_results(body, vec![cont, next_i, next_acc, b_n]);
    let theta = f.push_node(root, ElemTy::I64, Op::Theta { inputs: vec![zero, p_seed, p_n], body, output_tys: vec![ElemTy::I64; 3] });
    let res = f.push_node(root, ElemTy::I64, Op::Project { owner: theta, index: 1 });
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

fn build_gamma_theta_rvsdg() -> Function {
    let mut f = Function::new("universal_gamma_theta");
    let root = f.root_region;
    let p_n = f.add_param("n", ElemTy::I64, ValueDomain::top());
    let p_seed = f.add_param("seed", ElemTy::I64, ValueDomain::top());
    let zero = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let has_iters = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ne, p_n, zero));
    let empty_br = f.new_region(root, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
    f.add_region_arg(empty_br, ElemTy::I64, None);
    let e_seed = f.add_region_arg(empty_br, ElemTy::I64, None);
    f.add_region_arg(empty_br, ElemTy::I64, None);
    f.set_results(empty_br, vec![e_seed]);
    let loop_br = f.new_region(root, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
    let l_zero = f.add_region_arg(loop_br, ElemTy::I64, None);
    let l_seed = f.add_region_arg(loop_br, ElemTy::I64, None);
    let l_n = f.add_region_arg(loop_br, ElemTy::I64, None);
    let body = f.new_region(loop_br, RegionKind::ThetaBody { theta_node: 0 });
    let b_i = f.add_region_arg(body, ElemTy::I64, None);
    let b_acc = f.add_region_arg(body, ElemTy::I64, None);
    let b_n = f.add_region_arg(body, ElemTy::I64, None);
    let c1 = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let doubled = f.push_node(body, ElemTy::I64, Op::Add(b_i, b_i));
    let step = f.push_node(body, ElemTy::I64, Op::Add(doubled, c1));
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(b_acc, step));
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(b_i, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ne, next_i, b_n));
    f.set_results(body, vec![cont, next_i, next_acc, b_n]);
    let theta = f.push_node(loop_br, ElemTy::I64, Op::Theta { inputs: vec![l_zero, l_seed, l_n], body, output_tys: vec![ElemTy::I64; 3] });
    let acc_out = f.push_node(loop_br, ElemTy::I64, Op::Project { owner: theta, index: 1 });
    f.set_results(loop_br, vec![acc_out]);
    let gamma = f.push_node(root, ElemTy::I64, Op::Gamma { pred: has_iters, inputs: vec![zero, p_seed, p_n], branches: vec![empty_br, loop_br], output_tys: vec![ElemTy::I64] });
    let res = f.push_node(root, ElemTy::I64, Op::Project { owner: gamma, index: 0 });
    f.return_tys = vec![ElemTy::I64];
    f.set_results(root, vec![res]);
    f
}

#[test]
fn law_universal_rvsdg_4way_compile_z3_icf_and_splitmix_parity() {
    let func = build_rich_mix_rvsdg();
    let source = b"fn universal_rich_mix(p0: i64, p1: i64) -> i64";
    let bundle = certify_rvsdg_all_targets(&func, source).expect("universal 3-target certification");
    assert!(bundle.metal_msl.contains("kernel void zero_universal_kernel"));

    let s_arm = verify_icf_bytes(&bundle.arm64_macho_bundled, Some(source)).expect("verify macho-arm64");
    assert_eq!((s_arm.container, s_arm.target), (IcfContainer::MachoArm64, IcfTarget::MachoArm64));
    assert!(s_arm.z3_unsat && s_arm.source_checked);
    let s_mtl = verify_icf_bytes(&bundle.metal_zmtl_bundled, Some(source)).expect("verify metal-zmtl");
    assert_eq!((s_mtl.container, s_mtl.target), (IcfContainer::MetalZmtl, IcfTarget::MetalAir));
    assert!(s_mtl.z3_unsat && s_mtl.source_checked);
    let s_wasm = verify_icf_bytes(&bundle.wasm32_bundled, Some(source)).expect("verify wasm32");
    assert_eq!((s_wasm.container, s_wasm.target), (IcfContainer::Wasm32, IcfTarget::Wasm32Simd128));
    assert!(s_wasm.z3_unsat && s_wasm.source_checked);

    let wasm_ops = decode_wasm_ops(&bundle.wasm32_ops_raw).expect("decode wasm ops");
    let zmtl_len = bundle.metal_zmtl_bundled.len() - 146 - 8;
    let (_, mtl_ops) = decode_zmtl_container(&bundle.metal_zmtl_bundled[..zmtl_len]).expect("decode ZMTL");
    let mut seed = 0x2026_1222_CAFE_BABEu64;
    let mut distinct_outputs = std::collections::BTreeSet::new();
    for _ in 0..16 {
        let a = splitmix64(&mut seed);
        let b = splitmix64(&mut seed);
        let ref64 = eval_rvsdg_scalar_i64(&func, &[a, b]).expect("eval RVSDG");
        let mut arm = Arm64Machine::new(0x1000, 0x0010_0000);
        arm.load_code(0x1000, &bundle.arm64_code);
        arm.x[0] = a; arm.x[1] = b; arm.run(128).expect("ARM64 run");
        assert_eq!(arm.x[0], ref64);
        let mut locals = vec![WasmVal::I64(a as i64), WasmVal::I64(b as i64)];
        locals.resize(32, WasmVal::I64(0));
        let mut wm = Wasm32Machine::new(1, 16, locals).expect("Wasm32 init");
        assert_eq!(wm.run(&wasm_ops, 256).expect("Wasm32 run").1, Some(WasmVal::I64(ref64 as i64)));
        let (a32, b32) = (a & 0xFFFF_FFFF, b & 0xFFFF_FFFF);
        let ref32 = (eval_rvsdg_scalar_i64(&func, &[a32, b32]).expect("u32 ref") & 0xFFFF_FFFF) as u32;
        let mut gpu = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("Metal init");
        for lane in 0..32 { gpu.r_i32[lane][0] = a32 as i32; gpu.r_i32[lane][1] = b32 as i32; }
        gpu.run(&mtl_ops, 128).expect("Metal run");
        assert_eq!(gpu.r_i32[0][0] as u32, ref32);
        assert_eq!(gpu.r_i32[31][0] as u32, ref32);
        distinct_outputs.insert(ref64);
    }
    assert!(distinct_outputs.len() >= 14);
}

#[test]
fn law_k1_metal_ring_homomorphism_and_adversarial_counterexamples() {
    // 1. Pure ring subalgebra is unconditionally exact for ALL unrestricted 64-bit inputs!
    let ring = build_pure_ring_rvsdg();
    assert!(is_metal_exact_ring_homomorphic(&ring));
    let (ring_zmtl, _, _) = compile_rvsdg_to_metal_zmtl(&ring).expect("compile ring");
    let (ring_ok, _) = verify_metal_ring_quotient_z3(&ring, &ring_zmtl, false).expect("z3 ring");
    assert!(ring_ok, "pure ring subalgebra must be exact for ALL unrestricted BV64 inputs");
    let ring_bundle = certify_rvsdg_all_targets(&ring, b"fn pure_ring").expect("certify pure ring");
    assert!(verify_icf_bytes(&ring_bundle.metal_zmtl_bundled, Some(b"fn pure_ring")).is_ok());

    // 2. Adversarial Ushr(1u64 << 32, 1): 64-bit gives 0x8000_0000, Metal32 gives 0!
    let ushr_f = build_binop_rvsdg("adv_ushr", Op::Ushr);
    assert!(!is_metal_exact_ring_homomorphic(&ushr_f));
    let (ushr_zmtl, _, _) = compile_rvsdg_to_metal_zmtl(&ushr_f).expect("compile ushr");
    let (ushr_unrest, _) = verify_metal_ring_quotient_z3(&ushr_f, &ushr_zmtl, false).expect("z3 ushr");
    assert!(!ushr_unrest, "K1: Z3 must catch Ushr(1<<32, 1) non-homomorphism as SAT");
    let (_, ushr_ops) = decode_zmtl_container(&ushr_zmtl).expect("decode ushr");
    let mut gpu = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("init gpu");
    gpu.r_i32[0][0] = ((1u64 << 32) & 0xFFFF_FFFF) as i32;
    gpu.r_i32[0][1] = 1;
    gpu.run(&ushr_ops, 32).expect("run ushr");
    assert_ne!(gpu.r_i32[0][0] as u32, eval_rvsdg_scalar_i64(&ushr_f, &[1u64 << 32, 1]).unwrap() as u32);

    // 3. Adversarial Shl(1, 32): 64-bit low 32 is 0, Metal32 (sh & 31 == 0) is 1!
    let shl_f = build_binop_rvsdg("adv_shl", Op::Shl);
    let (shl_zmtl, _, _) = compile_rvsdg_to_metal_zmtl(&shl_f).expect("compile shl");
    let (shl_unrest, _) = verify_metal_ring_quotient_z3(&shl_f, &shl_zmtl, false).expect("z3 shl unrest");
    let (shl_u32, _) = verify_metal_ring_quotient_z3(&shl_f, &shl_zmtl, true).expect("z3 shl u32");
    assert!(!shl_unrest && !shl_u32, "K1: Z3 must reject Shl(1, 32) even under u32 inputs!");
    let (_, shl_ops) = decode_zmtl_container(&shl_zmtl).expect("decode shl");
    let mut gpu2 = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("init gpu2");
    gpu2.r_i32[0][0] = 1;
    gpu2.r_i32[0][1] = 32;
    gpu2.run(&shl_ops, 32).expect("run shl");
    assert_ne!(gpu2.r_i32[0][0] as u32, eval_rvsdg_scalar_i64(&shl_f, &[1, 32]).unwrap() as u32);

    // 4. Adversarial Select(1u64 << 32, 11, 22): 64-bit truthy (11) vs Metal32 falsy (22)!
    let sel_f = build_raw_select_rvsdg();
    let (sel_zmtl, _, _) = compile_rvsdg_to_metal_zmtl(&sel_f).expect("compile raw sel");
    let (sel_unrest, _) = verify_metal_ring_quotient_z3(&sel_f, &sel_zmtl, false).expect("z3 sel unrest");
    let (sel_u32, _) = verify_metal_ring_quotient_z3(&sel_f, &sel_zmtl, true).expect("z3 sel u32");
    assert!(!sel_unrest && sel_u32, "K1: Select must fail unrestricted BV64 and pass u32-bounded");
    let (_, sel_ops) = decode_zmtl_container(&sel_zmtl).expect("decode raw sel");
    let mut gpu3 = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("init gpu3");
    gpu3.r_i32[0][0] = ((1u64 << 32) & 0xFFFF_FFFF) as i32;
    gpu3.r_i32[0][1] = 11;
    gpu3.r_i32[0][2] = 22;
    gpu3.run(&sel_ops, 32).expect("run raw sel");
    assert_ne!(gpu3.r_i32[0][0] as u32, eval_rvsdg_scalar_i64(&sel_f, &[1u64 << 32, 11, 22]).unwrap() as u32);
    // K2: Raw non-boolean truthy cond = 2 (2 != 0 && 2 != 1) must select t_val = 11 on ALL targets!
    let sel_bundle = certify_rvsdg_all_targets(&sel_f, b"fn raw_select").expect("certify raw sel");
    let sel_w_ops = decode_wasm_ops(&sel_bundle.wasm32_ops_raw).expect("decode raw sel wasm");
    for (c, exp) in [(2u64, 11u64), (0u64, 22u64)] {
        assert_eq!(eval_rvsdg_scalar_i64(&sel_f, &[c, 11, 22]).unwrap(), exp);
        let mut arm = Arm64Machine::new(0x1000, 0x0010_0000);
        arm.load_code(0x1000, &sel_bundle.arm64_code);
        arm.x[0] = c; arm.x[1] = 11; arm.x[2] = 22; arm.run(64).expect("arm raw sel");
        assert_eq!(arm.x[0], exp);
        let mut locals = vec![WasmVal::I64(c as i64), WasmVal::I64(11), WasmVal::I64(22)];
        locals.resize(32, WasmVal::I64(0));
        let mut wm = Wasm32Machine::new(1, 16, locals).expect("wasm raw sel");
        assert_eq!(wm.run(&sel_w_ops, 64).unwrap().1, Some(WasmVal::I64(exp as i64)));
        let mut g = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("gpu raw sel");
        g.r_i32[0][0] = c as i32; g.r_i32[0][1] = 11; g.r_i32[0][2] = 22;
        g.run(&sel_ops, 32).expect("gpu raw sel run");
        assert_eq!(g.r_i32[0][0] as u64, exp);
    }
}

#[test]
fn law_universal_cmp_select_3target_z3_knockout_and_divergence() {
    let func = build_cmp_select_rvsdg();
    let source = b"fn universal_cmp_select(p0: i64, p1: i64, p2: i64) -> i64";
    let bundle = certify_rvsdg_all_targets(&func, source).expect("certify cmp/select 3-target");
    assert!(bundle.metal_msl.contains("if (r["));

    let s_arm = verify_icf_bytes(&bundle.arm64_macho_bundled, Some(source)).expect("verify arm64");
    let s_mtl = verify_icf_bytes(&bundle.metal_zmtl_bundled, Some(source)).expect("verify metal");
    let s_wasm = verify_icf_bytes(&bundle.wasm32_bundled, Some(source)).expect("verify wasm32");
    assert!(s_arm.z3_unsat && s_mtl.z3_unsat && s_wasm.z3_unsat);
    flip_one_byte_and_assert_icf_err(&bundle.arm64_macho_bundled, 32, source, "select-arm64");
    flip_one_byte_and_assert_icf_err(&bundle.metal_zmtl_bundled, 16, source, "select-metal");
    flip_one_byte_and_assert_icf_err(&bundle.wasm32_bundled, 12, source, "select-wasm32");

    // Z3 knockout: flip Metal PredMaskEqZero opcode -> assert verify_metal_ring_quotient_z3 rejects!
    let zmtl_len = bundle.metal_zmtl_bundled.len() - 146 - 8;
    let mut bad_mtl = bundle.metal_zmtl_bundled[..zmtl_len].to_vec();
    let pred_pos = (16..bad_mtl.len()).step_by(8).find(|&o| bad_mtl[o] == 0x11).unwrap();
    bad_mtl[pred_pos] = 0x10; // flip SubI32 -> AddI32
    let (bad_mtl_ok, _) = verify_metal_ring_quotient_z3(&func, &bad_mtl, true).expect("bad mtl z3");
    assert_ne!(bad_mtl_ok, s_mtl.z3_unsat, "mutated Metal select must flip unsat -> sat");

    let wasm_ops = decode_wasm_ops(&bundle.wasm32_ops_raw).expect("decode wasm");
    let (_, mtl_ops) = decode_zmtl_container(&bundle.metal_zmtl_bundled[..zmtl_len]).expect("decode zmtl");
    let mut seed = 0x5E1E_C700_2026_0123u64;
    let mut gpu = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("init gpu");
    let mut distinct = std::collections::BTreeSet::new();
    for lane in 0..32 {
        let a = splitmix64(&mut seed);
        let b = if (lane & 1) == 0 { a } else { splitmix64(&mut seed) };
        let c = if (lane & 3) == 0 { a } else { splitmix64(&mut seed) };
        let ref64 = eval_rvsdg_scalar_i64(&func, &[a, b, c]).expect("ref eval");
        let mut arm = Arm64Machine::new(0x1000, 0x0010_0000);
        arm.load_code(0x1000, &bundle.arm64_code);
        arm.x[0] = a; arm.x[1] = b; arm.x[2] = c; arm.run(128).expect("arm64 select run");
        assert_eq!(arm.x[0], ref64);
        let mut locals = vec![WasmVal::I64(a as i64), WasmVal::I64(b as i64), WasmVal::I64(c as i64)];
        locals.resize(32, WasmVal::I64(0));
        let mut wm = Wasm32Machine::new(1, 16, locals).expect("wasm init");
        assert_eq!(wm.run(&wasm_ops, 256).unwrap().1, Some(WasmVal::I64(ref64 as i64)));
        gpu.r_i32[lane][0] = (a & 0xFFFF_FFFF) as i32;
        gpu.r_i32[lane][1] = (b & 0xFFFF_FFFF) as i32;
        gpu.r_i32[lane][2] = (c & 0xFFFF_FFFF) as i32;
        distinct.insert(ref64);
    }
    assert!(distinct.len() >= 28);
    gpu.run(&mtl_ops, 128).expect("metal divergent select run");
    seed = 0x5E1E_C700_2026_0123u64;
    for lane in 0..32 {
        let a = splitmix64(&mut seed) & 0xFFFF_FFFF;
        let b = if (lane & 1) == 0 { a } else { splitmix64(&mut seed) & 0xFFFF_FFFF };
        let c = if (lane & 3) == 0 { a } else { splitmix64(&mut seed) & 0xFFFF_FFFF };
        let exp32 = (eval_rvsdg_scalar_i64(&func, &[a, b, c]).unwrap() & 0xFFFF_FFFF) as u32;
        assert_eq!(gpu.r_i32[lane][0] as u32, exp32, "Metal divergent lane {lane}");
    }

    let hex_wasm: String = bundle.wasm32_bundled.iter().map(|b| format!("{b:02x}")).collect();
    for (a, b, c) in [(42u64, 42u64, 99u64), (42u64, 17u64, 42u64), (42u64, 17u64, 99u64)] {
        let exp = eval_rvsdg_scalar_i64(&func, &[a, b, c]).unwrap() as i64;
        let out = std::process::Command::new("node")
            .args(["-e", &format!("const m=new WebAssembly.Instance(new WebAssembly.Module(Buffer.from('{hex_wasm}','hex')));console.log(m.exports.run({}n,{}n,{}n).toString());", a as i64, b as i64, c as i64)])
            .output().expect("node v8 select");
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), exp.to_string());
    }
}

#[test]
fn law_universal_theta_loop_arm64_wasm32_z3_step_and_node_v8() {
    for (name, func, test_trips) in [
        ("theta_accum", build_theta_accum_rvsdg(), vec![1u64, 2, 7, 15, 32]),
        ("gamma_theta", build_gamma_theta_rvsdg(), vec![0u64, 1, 2, 10, 25]),
    ] {
        let source = format!("fn {name}(n: i64, seed: i64) -> i64");
        let bundle = certify_theta_loop_targets(&func, source.as_bytes()).expect("certify theta loop");
        assert_eq!(bundle.state_count, 3);
        let s_arm = verify_icf_bytes(&bundle.arm64_macho_bundled, Some(source.as_bytes())).expect("verify loop arm64");
        let s_wasm = verify_icf_bytes(&bundle.wasm32_bundled, Some(source.as_bytes())).expect("verify loop wasm32");
        assert!(s_arm.z3_unsat && s_wasm.z3_unsat);
        flip_one_byte_and_assert_icf_err(&bundle.arm64_macho_bundled, 32, source.as_bytes(), "loop-arm64");
        flip_one_byte_and_assert_icf_err(&bundle.wasm32_bundled, 12, source.as_bytes(), "loop-wasm32");

        let mut bad_arm = bundle.arm64_code.clone();
        for chunk in bad_arm[bundle.arm64_loop_start_word * 4..].chunks_exact_mut(4) {
            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if (w & 0xFFE0_FC00) == 0x8B00_0000 {
                chunk.copy_from_slice(&((w & !0xFFE0_FC00) | 0xCB00_0000).to_le_bytes());
                break;
            }
        }
        assert!(!verify_theta_step_arm64_z3(&func, &bad_arm, bundle.arm64_loop_start_word).unwrap().0);
        let mut bad_wasm = bundle.wasm32_ops_raw.clone();
        let pos_add = bad_wasm.iter().position(|&b| b == 0x7C).unwrap();
        bad_wasm[pos_add] = 0x7D;
        assert!(!verify_theta_step_wasm32_z3(&func, &bad_wasm).unwrap().0);

        let wasm_ops = decode_wasm_ops(&bundle.wasm32_ops_raw).expect("decode wasm loop");
        let hex_wasm: String = bundle.wasm32_bundled.iter().map(|b| format!("{b:02x}")).collect();
        let mut rng = 0x1009_1009_CAFE_F00Du64;
        let mut distinct = std::collections::BTreeSet::new();
        for n in test_trips {
            let s = splitmix64(&mut rng);
            let ref64 = eval_rvsdg_theta_i64(&func, &[n, s], 1024).expect("eval theta ref");
            let mut arm = Arm64Machine::new(0x1000, 0x0010_0000);
            arm.load_code(0x1000, &bundle.arm64_code);
            arm.x[0] = n; arm.x[1] = s; arm.run(4096).expect("ARM64 loop run");
            assert_eq!(arm.x[0], ref64, "{name}: ARM64 loop mismatch n={n}");
            let mut locals = vec![WasmVal::I64(n as i64), WasmVal::I64(s as i64)];
            locals.resize(32, WasmVal::I64(0));
            let mut wm = Wasm32Machine::new(1, 16, locals).expect("Wasm32 loop init");
            assert_eq!(wm.run(&wasm_ops, 4096).unwrap().1, Some(WasmVal::I64(ref64 as i64)));
            let out = std::process::Command::new("node")
                .args(["-e", &format!("const m=new WebAssembly.Instance(new WebAssembly.Module(Buffer.from('{hex_wasm}','hex')));console.log(m.exports.run({}n,{}n).toString());", n as i64, s as i64)])
                .output().expect("node v8 loop");
            assert!(out.status.success(), "{name}: {}", String::from_utf8_lossy(&out.stderr));
            assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), (ref64 as i64).to_string());
            distinct.insert(ref64);
        }
        assert!(distinct.len() >= 4);
    }
}

#[test]
fn law_universal_simd_mac8h_neon_metal_poison_wasm_z3_and_node_v8() {
    let stages = 4usize;
    let source = b"fn simd_mac8h_4stage(acc: i16x8, pairs: [(i16x8, i16x8); 4]) -> (i16x8, i16)";
    let bundle = certify_simd_mac8h_all_targets(stages, source).expect("certify simd mac8h");
    assert!(bundle.metal_msl.contains("simd_sum("));
    assert_eq!(
        bundle.metal_msl.matches('{').count(),
        bundle.metal_msl.matches('}').count(),
        "Metal 4 MSL braces must be strictly balanced"
    );
    let s_arm = verify_icf_bytes(&bundle.arm64_macho_bundled, Some(source)).expect("verify simd arm64");
    let s_mtl = verify_icf_bytes(&bundle.metal_zmtl_bundled, Some(source)).expect("verify simd metal");
    let s_wasm = verify_icf_bytes(&bundle.wasm32_bundled, Some(source)).expect("verify simd wasm32");
    assert!(s_arm.z3_unsat && s_mtl.z3_unsat && s_wasm.z3_unsat);
    flip_one_byte_and_assert_icf_err(&bundle.arm64_macho_bundled, 32, source, "simd-arm64");
    flip_one_byte_and_assert_icf_err(&bundle.metal_zmtl_bundled, 16, source, "simd-metal");
    flip_one_byte_and_assert_icf_err(&bundle.wasm32_bundled, 12, source, "simd-wasm32");

    let zmtl_len = bundle.metal_zmtl_bundled.len() - 146 - 8;
    let zmtl_orig = &bundle.metal_zmtl_bundled[..zmtl_len];
    let mut bad_arm = bundle.arm64_code.clone();
    let mla_pos = bad_arm.chunks_exact(4).position(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 0xFFE0_FC00) == 0x4E60_9400).unwrap();
    let old_mla = u32::from_le_bytes(bad_arm[mla_pos * 4..mla_pos * 4 + 4].try_into().unwrap());
    bad_arm[mla_pos * 4..mla_pos * 4 + 4].copy_from_slice(&((old_mla & !0xFFE0_FC00) | 0x4E60_8400).to_le_bytes());
    assert!(verify_simd_mac8h_all_z3(stages, &bad_arm, zmtl_orig, &bundle.wasm32_ops_raw).is_err());

    let mut bad_mtl = zmtl_orig.to_vec();
    let mac_pos = (16..bad_mtl.len()).step_by(8).find(|&o| bad_mtl[o] == 0x22).unwrap();
    bad_mtl[mac_pos] = 0x20;
    assert!(verify_simd_mac8h_all_z3(stages, &bundle.arm64_code, &bad_mtl, &bundle.wasm32_ops_raw).is_err());

    let mut bad_mtl_sum = zmtl_orig.to_vec();
    let sum_pos = (16..bad_mtl_sum.len()).step_by(8).find(|&o| bad_mtl_sum[o] == 0x31).unwrap();
    bad_mtl_sum[sum_pos + 2] = 1; // mutate SimdSumI16 { rd: 3, rs: 0 } -> rs: 1
    assert!(
        verify_simd_mac8h_all_z3(stages, &bundle.arm64_code, &bad_mtl_sum, &bundle.wasm32_ops_raw).is_err(),
        "mutated SimdSumI16 source register must flip Z3 unsat -> sat"
    );

    let mut bad_wasm = bundle.wasm32_ops_raw.clone();
    let add_pos = bad_wasm.windows(2).position(|w| w == [0xFD, 0x8E]).unwrap();
    bad_wasm[add_pos + 1] = 0x91;
    assert!(verify_simd_mac8h_all_z3(stages, &bundle.arm64_code, zmtl_orig, &bad_wasm).is_err());

    let (_, mtl_ops) = decode_zmtl_container(zmtl_orig).expect("decode simd zmtl");
    let wasm_ops = decode_wasm_ops(&bundle.wasm32_ops_raw).expect("decode simd wasm");
    let hex_wasm: String = bundle.wasm32_bundled.iter().map(|b| format!("{b:02x}")).collect();
    let pack = |arr: [i16; 8]| -> [u8; 16] {
        let mut raw = [0u8; 16];
        for i in 0..8 { raw[i * 2..i * 2 + 2].copy_from_slice(&arr[i].to_le_bytes()); }
        raw
    };
    let mut rng = 0x8816_51AD_2026_FACEu64;
    let mut prev_hsum = None;
    for trial in 0..8 {
        let acc: [i16; 8] = std::array::from_fn(|_| splitmix64(&mut rng) as i16);
        let pairs: Vec<([i16; 8], [i16; 8])> = (0..stages)
            .map(|_| (std::array::from_fn(|_| splitmix64(&mut rng) as i16), std::array::from_fn(|_| splitmix64(&mut rng) as i16)))
            .collect();
        let (exp_vec, exp_hsum) = eval_simd_mac8h_ref(acc, &pairs);
        if let Some(p) = prev_hsum { assert_ne!(p, exp_hsum); }
        prev_hsum = Some(exp_hsum);

        let mut arm = Arm64Machine::new(0x2000, 0x0010_0000);
        arm.load_code(0x2000, &bundle.arm64_code);
        let base = 0x8000u64;
        arm.x[0] = base;
        arm.write_bytes(base, &pack(acc));
        for (s, &(a, b)) in pairs.iter().enumerate() {
            arm.write_bytes(base + ((1 + 2 * s) * 16) as u64, &pack(a));
            arm.write_bytes(base + ((2 + 2 * s) * 16) as u64, &pack(b));
        }
        arm.run(128).expect("ARM64 NEON run");
        let got_q = arm.read_q128(base + ((1 + 2 * stages) * 16) as u64);
        let arm_vec: [i16; 8] = std::array::from_fn(|i| {
            let w = if i < 4 { got_q[0] >> (i * 16) } else { got_q[1] >> ((i - 4) * 16) };
            (w & 0xFFFF) as u16 as i16
        });
        assert_eq!(arm_vec, exp_vec);

        // K2: POISON Metal lanes 8..31 with 0x7FFF across buf0, buf1, buf2!
        let mut gpu = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("init metal");
        let mut b0 = [0x7FFFi16; 32];
        b0[..8].copy_from_slice(&acc);
        let mut b1 = vec![0x7FFFi16; 32 + stages * 8];
        let mut b2 = vec![0x7FFFi16; 32 + stages * 8];
        for (s, &(a, b)) in pairs.iter().enumerate() {
            b1[s * 8..s * 8 + 8].copy_from_slice(&a);
            b2[s * 8..s * 8 + 8].copy_from_slice(&b);
        }
        gpu.bind_device_i16(0, &b0);
        gpu.bind_device_i16(1, &b1);
        gpu.bind_device_i16(2, &b2);
        gpu.bind_device_i16(3, &[0x7FFFi16; 32]);
        gpu.bind_device_i32(4, &[0i32; 4]);
        gpu.run(&mtl_ops, 256).expect("Metal 4 SIMD MAC run");
        let out_b3 = gpu.device_bufs.get(&3).expect("buf3");
        let mtl_vec: [i16; 8] = std::array::from_fn(|i| i16::from_le_bytes([out_b3[i * 2], out_b3[i * 2 + 1]]));
        assert_eq!(mtl_vec, exp_vec, "Metal poisoned run lane mismatch trial {trial}");
        let mtl_hsum = gpu.read_device_i32(4).expect("read hsum")[0] as i16;
        assert_eq!(mtl_hsum, exp_hsum, "Metal poisoned SimdSumI16 mismatch trial {trial}");

        let out_off = 16 + 32 * stages;
        let mut wm = Wasm32Machine::new(1, 16, vec![]).expect("init wasm simd");
        wm.memory[0..16].copy_from_slice(&pack(acc));
        for (s, &(a, b)) in pairs.iter().enumerate() {
            let off = 16 + 32 * s;
            wm.memory[off..off + 16].copy_from_slice(&pack(a));
            wm.memory[off + 16..off + 32].copy_from_slice(&pack(b));
        }
        let (_, wr) = wm.run(&wasm_ops, 256).expect("Wasm32 SIMD run");
        let w_vec: [i16; 8] = std::array::from_fn(|i| i16::from_le_bytes([wm.memory[out_off + i * 2], wm.memory[out_off + i * 2 + 1]]));
        assert_eq!(w_vec, exp_vec);
        let exp_lo64 = i64::from_le_bytes(pack(exp_vec)[0..8].try_into().unwrap());
        assert_eq!(wr, Some(WasmVal::I64(exp_lo64)));

        if trial == 0 {
            let init_hex: String = wm.memory[0..16 + 32 * stages].iter().map(|b| format!("{b:02x}")).collect();
            let out = std::process::Command::new("node")
                .args(["-e", &format!("const m=new WebAssembly.Instance(new WebAssembly.Module(Buffer.from('{hex_wasm}','hex')));const mem=new Uint8Array(m.exports.memory.buffer);mem.set(Buffer.from('{init_hex}','hex'),0);const lo=m.exports.run();console.log(lo.toString()+'|'+Buffer.from(mem.slice({out_off},{out_off}+16)).toString('hex'));")])
                .output().expect("node v8 simd128");
            assert!(out.status.success(), "Node V8 SIMD128 failed: {}", String::from_utf8_lossy(&out.stderr));
            let s_out = String::from_utf8_lossy(&out.stdout);
            let mut parts = s_out.trim().split('|');
            assert_eq!(parts.next().unwrap(), exp_lo64.to_string());
            let exp_hex: String = pack(exp_vec).iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(parts.next().unwrap(), exp_hex);
        }
    }
}
