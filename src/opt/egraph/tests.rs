// Copyright 2026 BlindLabs
//! Multi-width carrier soundness, shift-width guards, narrow signed `Ushr` opacity,
//! Zen 2 energy-weighted descent, TCB verification, and SplitMix64 differential tests.

use std::collections::HashSet;

use crate::asm::{compile_x86_64_object, select_function};
use crate::ir::{ArchProfile, CmpKind, ElemTy, Function, Op, RegionKind, RvsdgModule, ValueDomain};
use crate::opt::fixpoint::analyze_function;
use crate::tcb::verify_all;

use super::extract::{enode_zen2_energy_pj, extract_min_cost_with};
use super::region_cost::is_interior_data_op;
use super::region_pass::optimize_regions_with_cubical_egraph;
use super::rules::builtin_cubical_laws;
use super::{CubicalEGraphConfig, EGraph, ENode, eval_cmp_for_ty};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn find_const_in_class(eg: &mut EGraph, cid: usize) -> Option<u64> {
    let root = eg.find(cid);
    eg.classes.get(&root)?.iter().find_map(|nd| match *nd {
        ENode::Const(k) => Some(k),
        _ => None,
    })
}

#[test]
fn fold_constants_for_ty_wraps_u32_i32_u8_accurately() {
    // U32: 0xFFFF_FFFF + 1 == 0 (NOT 0x1_0000_0000)
    let mut eg_u32 = EGraph::new();
    let a = eg_u32.add(ENode::Const(0xFFFF_FFFF));
    let b = eg_u32.add(ENode::Const(1));
    let sum = eg_u32.add(ENode::Add(a, b));
    let folded = eg_u32.fold_constants_for_ty(ElemTy::U32, 64);
    assert!(folded > 0);
    assert_eq!(find_const_in_class(&mut eg_u32, sum), Some(0));

    // I32: i32::MAX + 1 == i32::MIN (sign-extended), i32::MIN - 1 == i32::MAX
    let mut eg_i32 = EGraph::new();
    let imax = eg_i32.add(ENode::Const(i32::MAX as i64 as u64));
    let one = eg_i32.add(ENode::Const(1));
    let wrap_hi = eg_i32.add(ENode::Add(imax, one));
    let imin = eg_i32.add(ENode::Const(i32::MIN as i64 as u64));
    let wrap_lo = eg_i32.add(ENode::Sub(imin, one));
    let _ = eg_i32.fold_constants_for_ty(ElemTy::I32, 64);
    assert_eq!(
        find_const_in_class(&mut eg_i32, wrap_hi),
        Some(i32::MIN as i64 as u64)
    );
    assert_eq!(
        find_const_in_class(&mut eg_i32, wrap_lo),
        Some(i32::MAX as i64 as u64)
    );

    // U8: 0xFF + 1 == 0
    let mut eg_u8 = EGraph::new();
    let ff = eg_u8.add(ENode::Const(0xFF));
    let u8_one = eg_u8.add(ENode::Const(1));
    let u8_wrap = eg_u8.add(ENode::Add(ff, u8_one));
    let _ = eg_u8.fold_constants_for_ty(ElemTy::U8, 64);
    assert_eq!(find_const_in_class(&mut eg_u8, u8_wrap), Some(0));

    // Comparisons must canonicalize via ty.cast_i64 before ordering.
    assert!(eval_cmp_for_ty(ElemTy::I32, CmpKind::Lt, 0xFFFF_FFFF, 0));
    assert!(!eval_cmp_for_ty(ElemTy::U32, CmpKind::Lt, 0xFFFF_FFFF, 0));
    assert!(eval_cmp_for_ty(ElemTy::U8, CmpKind::Eq, 0x100, 0));
    assert!(!eval_cmp_for_ty(ElemTy::U64, CmpKind::Eq, 0x100, 0));
}

#[test]
fn i32_ushr_and_out_of_width_shifts_stay_opaque_and_unfolded() {
    // Direct fold_constants_for_ty guards.
    let mut eg_i32 = EGraph::new();
    let neg1 = eg_i32.add(ENode::Const((-1_i32) as i64 as u64));
    let sh1 = eg_i32.add(ENode::Const(1));
    let i32_ushr = eg_i32.add(ENode::Ushr(neg1, sh1));
    assert_eq!(eg_i32.fold_constants_for_ty(ElemTy::I32, 64), 0);
    assert_eq!(find_const_in_class(&mut eg_i32, i32_ushr), None);

    let mut eg_u32 = EGraph::new();
    let x32 = eg_u32.add(ENode::Const(7));
    let sh32 = eg_u32.add(ENode::Const(32));
    let bad_shl32 = eg_u32.add(ENode::Shl(x32, sh32));
    assert_eq!(eg_u32.fold_constants_for_ty(ElemTy::U32, 64), 0);
    assert_eq!(find_const_in_class(&mut eg_u32, bad_shl32), None);

    let mut eg_u8 = EGraph::new();
    let x8 = eg_u8.add(ENode::Const(3));
    let sh8 = eg_u8.add(ENode::Const(8));
    let bad_shl8 = eg_u8.add(ENode::Shl(x8, sh8));
    assert_eq!(eg_u8.fold_constants_for_ty(ElemTy::U8, 64), 0);
    assert_eq!(find_const_in_class(&mut eg_u8, bad_shl8), None);

    // Region-level is_interior_data_op guards + end-to-end eval parity.
    let empty_guard = HashSet::new();

    let mut fn_i32 = Function::new("i32_ushr_opaque");
    let r = fn_i32.root_region;
    let c_neg1 = fn_i32.push_node(r, ElemTy::I32, Op::ConstInt(-1));
    let c_1 = fn_i32.push_node(r, ElemTy::I32, Op::ConstInt(1));
    let ushr_nd = fn_i32.push_node(r, ElemTy::I32, Op::Ushr(c_neg1, c_1));
    fn_i32.return_tys = vec![ElemTy::I32];
    fn_i32.set_results(r, vec![ushr_nd]);
    assert!(!is_interior_data_op(&fn_i32, r, ElemTy::I32, &empty_guard, ushr_nd));
    let laws = builtin_cubical_laws();
    let cfg = CubicalEGraphConfig::default();
    let res_i32 = optimize_regions_with_cubical_egraph(&fn_i32, &laws, &cfg).expect("i32 opt");
    assert!(!res_i32.changed);
    assert_eq!(
        res_i32.func.eval(&[], &mut []).expect("opt eval"),
        fn_i32.eval(&[], &mut []).expect("orig eval")
    );

    let mut fn_u32 = Function::new("u32_shl32_opaque");
    let r32 = fn_u32.root_region;
    let p32 = fn_u32.add_param("x", ElemTy::U32, ValueDomain::top());
    let c32 = fn_u32.push_node(r32, ElemTy::U32, Op::ConstInt(32));
    let shl32 = fn_u32.push_node(r32, ElemTy::U32, Op::Shl(p32, c32));
    fn_u32.return_tys = vec![ElemTy::U32];
    fn_u32.set_results(r32, vec![shl32]);
    assert!(!is_interior_data_op(&fn_u32, r32, ElemTy::U32, &empty_guard, shl32));
    let res_u32 = optimize_regions_with_cubical_egraph(&fn_u32, &laws, &cfg).expect("u32 opt");
    assert!(!res_u32.changed);

    let mut fn_u8 = Function::new("u8_shl8_opaque");
    let r8 = fn_u8.root_region;
    let p8 = fn_u8.add_param("x", ElemTy::U8, ValueDomain::top());
    let c8 = fn_u8.push_node(r8, ElemTy::U8, Op::ConstInt(8));
    let shl8 = fn_u8.push_node(r8, ElemTy::U8, Op::Shl(p8, c8));
    fn_u8.return_tys = vec![ElemTy::U8];
    fn_u8.set_results(r8, vec![shl8]);
    assert!(!is_interior_data_op(&fn_u8, r8, ElemTy::U8, &empty_guard, shl8));
    let res_u8 = optimize_regions_with_cubical_egraph(&fn_u8, &laws, &cfg).expect("u8 opt");
    assert!(!res_u8.changed);
}

#[test]
fn zen2_energy_model_prefers_shift_add_and_distributive_factor() {
    assert_eq!(enode_zen2_energy_pj(&ENode::Const(3)), 0);
    assert_eq!(enode_zen2_energy_pj(&ENode::Param(0)), 0);
    assert_eq!(enode_zen2_energy_pj(&ENode::Opaque(0)), 0);
    assert_eq!(enode_zen2_energy_pj(&ENode::Add(0, 1)), 8);
    assert_eq!(enode_zen2_energy_pj(&ENode::Shl(0, 1)), 8);
    assert_eq!(enode_zen2_energy_pj(&ENode::Select(0, 1, 2)), 16);
    assert_eq!(enode_zen2_energy_pj(&ENode::Mul(0, 1)), 28);

    // Build E-Graph containing both a*3 (28 pJ) and (a<<1)+a (16 pJ).
    let mut eg = EGraph::new();
    let a = eg.add(ENode::Param(0));
    let c3 = eg.add(ENode::Const(3));
    let c1 = eg.add(ENode::Const(1));
    let mul3 = eg.add(ENode::Mul(a, c3));
    let shl1 = eg.add(ENode::Shl(a, c1));
    let shl_add = eg.add(ENode::Add(shl1, a));
    eg.union(mul3, shl_add);
    let _ = eg.rebuild();
    let root = eg.find(mul3);
    let (energy, _) = extract_min_cost_with(&eg, root, enode_zen2_energy_pj);
    assert_eq!(energy, 16);
}

fn build_multiwidth_kernel(ty: ElemTy) -> Function {
    let mut f = Function::new("mw_distrib_mul3_absorb");
    let r = f.root_region;
    let a = f.add_param("a", ty, ValueDomain::top());
    let b = f.add_param("b", ty, ValueDomain::top());
    let c = f.add_param("c", ty, ValueDomain::top());
    let ac = f.push_node(r, ty, Op::Mul(a, c));
    let bc = f.push_node(r, ty, Op::Mul(b, c));
    let dist_sub = f.push_node(r, ty, Op::Sub(ac, bc));
    let c3 = f.push_node(r, ty, Op::ConstInt(3));
    let scaled = f.push_node(r, ty, Op::Mul(dist_sub, c3));
    let xor_tmp = f.push_node(r, ty, Op::BitXor(scaled, b));
    let xor_back = f.push_node(r, ty, Op::BitXor(xor_tmp, b));
    let ab = f.push_node(r, ty, Op::BitAnd(xor_back, c));
    let absorb = f.push_node(r, ty, Op::BitOr(xor_back, ab));
    let or_ac = f.push_node(r, ty, Op::BitOr(absorb, a));
    let and_absorb = f.push_node(r, ty, Op::BitAnd(absorb, or_ac));
    f.return_tys = vec![ty];
    f.set_results(r, vec![and_absorb]);
    f
}

fn build_multiwidth_theta_kernel(ty: ElemTy) -> Function {
    let mut f = Function::new("mw_theta_kernel");
    let r = f.root_region;
    let n = f.add_param("n", ElemTy::U64, ValueDomain::top());
    let a = f.add_param("a", ty, ValueDomain::top());
    let b = f.add_param("b", ty, ValueDomain::top());
    let init_i = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let init_acc = f.push_node(r, ty, Op::ConstInt(0));
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ty, None);
    let ba = f.add_region_arg(body, ty, None);
    let bb = f.add_region_arg(body, ty, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let m1 = f.push_node(body, ty, Op::Mul(bacc, bb));
    let m2 = f.push_node(body, ty, Op::Mul(ba, bb));
    let diff = f.push_node(body, ty, Op::Sub(m1, m2));
    let c3 = f.push_node(body, ty, Op::ConstInt(3));
    let next_acc = f.push_node(body, ty, Op::Mul(diff, c3));
    let one64 = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, one64));
    let cond = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    f.set_results(body, vec![cond, next_i, next_acc, ba, bb, bn]);
    let th = f.push_node(
        r,
        ty,
        Op::Theta {
            inputs: vec![init_i, init_acc, a, b, n],
            body,
            output_tys: vec![ElemTy::U64, ty, ty, ty, ElemTy::U64],
        },
    );
    let out_acc = f.push_node(
        r,
        ty,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    f.return_tys = vec![ty];
    f.set_results(r, vec![out_acc]);
    f
}

#[test]
fn multiwidth_kernels_lower_zen2_energy_pass_tcb_and_match_splitmix64() {
    let laws = builtin_cubical_laws();
    let cfg = CubicalEGraphConfig::default();

    for ty in [ElemTy::U32, ElemTy::I32, ElemTy::U8] {
        let orig = build_multiwidth_kernel(ty);
        let opt = optimize_regions_with_cubical_egraph(&orig, &laws, &cfg).expect("opt");
        assert!(opt.changed, "expected {ty:?} kernel to optimize");
        assert!(
            opt.cost_after < opt.cost_before,
            "{ty:?}: expected {} < {}",
            opt.cost_after,
            opt.cost_before
        );
        assert_ne!(opt.func.nodes, orig.nodes);

        // Idempotence check.
        let opt2 = optimize_regions_with_cubical_egraph(&opt.func, &laws, &cfg).expect("opt2");
        assert!(!opt2.changed, "{ty:?} pass must be idempotent");

        // Frozen TCB verification (carrier preservation + purity + lowering).
        let pre = analyze_function(&orig).expect("pre fixpoint");
        let post = analyze_function(&opt.func).expect("post fixpoint");
        let arch = ArchProfile::X86_64Avx2;
        let lowered = select_function(&opt.func, Some(&post.witness), None, arch)
            .expect("select_function");
        let obj = compile_x86_64_object(&lowered).expect("compile_x86_64_object");
        let proof = verify_all(
            &RvsdgModule::single(orig.clone()),
            &RvsdgModule::single(opt.func.clone()),
            &pre.witness,
            &opt.trace,
            &obj.witness,
        )
        .expect("tcb verify_all");
        assert!(proof.rewrite_steps_checked > 0);

        // SplitMix64 differential equivalence across 64 inputs + boundary values.
        let mut rng = SplitMix64::new(0xA2E6_2026_0000_0000 ^ (ty as u64));
        for idx in 0..64usize {
            let (ra, rb, rc) = match idx {
                0 => (0, 0, 0),
                1 => (u64::MAX, 1, 3),
                2 => (0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF),
                3 => (0xFF, 1, 0x80),
                _ => (rng.next_u64(), rng.next_u64(), rng.next_u64()),
            };
            let args = [
                ty.cast_i64(ra as i64),
                ty.cast_i64(rb as i64),
                ty.cast_i64(rc as i64),
            ];
            let v_orig = orig.eval(&args, &mut []).expect("eval orig");
            let v_opt = opt.func.eval(&args, &mut []).expect("eval opt");
            assert_eq!(v_orig, v_opt, "{ty:?} mismatch at idx={idx} args={args:?}");
        }

        // Theta-loop multi-width kernel verification.
        let th_orig = build_multiwidth_theta_kernel(ty);
        let th_opt = optimize_regions_with_cubical_egraph(&th_orig, &laws, &cfg).expect("th opt");
        assert!(th_opt.changed, "expected {ty:?} theta kernel to optimize");
        assert!(th_opt.cost_after < th_opt.cost_before);
        let th_pre = analyze_function(&th_orig).expect("th pre fixpoint");
        let th_post = analyze_function(&th_opt.func).expect("th post fixpoint");
        let th_low = select_function(&th_opt.func, Some(&th_post.witness), None, arch)
            .expect("th select_function");
        let th_obj = compile_x86_64_object(&th_low).expect("th compile_x86_64_object");
        let th_proof = verify_all(
            &RvsdgModule::single(th_orig.clone()),
            &RvsdgModule::single(th_opt.func.clone()),
            &th_pre.witness,
            &th_opt.trace,
            &th_obj.witness,
        )
        .expect("theta tcb verify_all");
        assert!(th_proof.rewrite_steps_checked > 0);
        for step_idx in 0..8usize {
            let args = [
                4i64,
                ty.cast_i64(rng.next_u64() as i64),
                ty.cast_i64(rng.next_u64() as i64),
            ];
            let v0 = th_orig.eval(&args, &mut []).expect("th orig eval");
            let v1 = th_opt.func.eval(&args, &mut []).expect("th opt eval");
            assert_eq!(v0, v1, "{ty:?} theta mismatch at {step_idx}");
        }
    }
}
