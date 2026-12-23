// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Lane 2 (`nd-tile-isa-ra`) verification suite for `zero v0.4.41`:
//! 1. Pressure-optimal `select_nd_width` (`W* = 4` SHA-256, `W* = 8` Shoup-NTT, fail-closed).
//! 2. Branchless Nd kernel + `u16x16`/`u32x8`/`u64x4` equality-scan lift counterfactuals.
//! 3. Live Z3 `QF_BV` `ZICF0001` translation validation across all 4 `FormalTargetIsa` backends.
//! 4. Negative mutant rejection (`SAT` counterexample / malformed sequence).
//! 5. `15/14` GPR spill rescue via idle XMM/YMM registers with symbolic RA verification.

use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain,
};
use zero::opt::chordal_ra::{
    allocate_registers, allocate_registers_with_idle_vec_rescue,
    verify_reg_map_symbolic_with_plans,
};
use zero::opt::nd_tile::{
    EqScanLoweredOp, EqScanWidth, NdKernelKind, NdLoweredOp, RegPressure, detect_eq_scan,
    emit_eq_scan_lowered_ops, emit_nd_lowered_ops, emit_with_nd_lift, select_nd_width,
    select_nd_width_checked,
};
use zero::tv::formal_isa::{
    AppleMetal4Isa, Arm64NeonIsa, Wasm32SimdIsa, X86_64Avx2Isa,
};
use zero::tv::is_compiled_from::IcfTarget;
use zero::tv::universal_compiler::{
    certify_eq_scan_on_isa, certify_nd_kernel_on_isa, verify_eq_scan_z3_tv,
};

fn build_branchless_select_ir() -> Function {
    let mut f = Function::new("nd_select");
    f.return_tys = vec![ElemTy::U64];
    let c = f.add_param("c", ElemTy::U64, ValueDomain::top());
    let a = f.add_param("a", ElemTy::U64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let z = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let cond = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ne, c, z));
    let s = f.push_node(
        r,
        ElemTy::U64,
        Op::Select {
            cond,
            t_val: a,
            f_val: b,
        },
    );
    f.set_results(r, vec![s]);
    f
}

fn build_add_mod_q0_ir() -> Function {
    let mut f = Function::new("nd_add_mod_q0");
    f.return_tys = vec![ElemTy::U64];
    let a = f.add_param("a", ElemTy::U64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::U64, ValueDomain::top());
    let q0 = f.add_param("q0", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let sum = f.push_node(r, ElemTy::U64, Op::Add(a, b));
    let ge = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Uge, sum, q0));
    let diff = f.push_node(r, ElemTy::U64, Op::Sub(sum, q0));
    let res = f.push_node(
        r,
        ElemTy::U64,
        Op::Select {
            cond: ge,
            t_val: diff,
            f_val: sum,
        },
    );
    f.set_results(r, vec![res]);
    f
}

fn build_shoup_mul_mod_ir() -> Function {
    let mut f = Function::new("nd_shoup_mul_mod");
    f.return_tys = vec![ElemTy::U64];
    let a = f.add_param("a", ElemTy::U64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::U64, ValueDomain::top());
    let b_sh = f.add_param("b_sh", ElemTy::U64, ValueDomain::top());
    let q0 = f.add_param("q0", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let sh = f.push_node(r, ElemTy::U64, Op::ConstInt(32));
    let ab = f.push_node(r, ElemTy::U64, Op::Mul(a, b));
    let abs = f.push_node(r, ElemTy::U64, Op::Mul(a, b_sh));
    let t = f.push_node(r, ElemTy::U64, Op::Ushr(abs, sh));
    let tq = f.push_node(r, ElemTy::U64, Op::Mul(t, q0));
    let raw = f.push_node(r, ElemTy::U64, Op::Sub(ab, tq));
    let ge = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Uge, raw, q0));
    let sub = f.push_node(r, ElemTy::U64, Op::Sub(raw, q0));
    let res = f.push_node(
        r,
        ElemTy::U64,
        Op::Select {
            cond: ge,
            t_val: sub,
            f_val: raw,
        },
    );
    f.set_results(r, vec![res]);
    f
}

fn build_ntt_butterfly_ir(ct_mode: bool) -> Function {
    let mut f = Function::new(if ct_mode { "ntt_ct" } else { "ntt_gs" });
    f.return_tys = vec![ElemTy::U64];
    let u = f.add_param("u", ElemTy::U64, ValueDomain::top());
    let v = f.add_param("v", ElemTy::U64, ValueDomain::top());
    let w = f.add_param("w", ElemTy::U64, ValueDomain::top());
    let w_sh = f.add_param("w_sh", ElemTy::U64, ValueDomain::top());
    let q0 = f.add_param("q0", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let sh = f.push_node(r, ElemTy::U64, Op::ConstInt(32));
    if ct_mode {
        let vw = f.push_node(r, ElemTy::U64, Op::Mul(v, w));
        let vws = f.push_node(r, ElemTy::U64, Op::Mul(v, w_sh));
        let t = f.push_node(r, ElemTy::U64, Op::Ushr(vws, sh));
        let tq = f.push_node(r, ElemTy::U64, Op::Mul(t, q0));
        let vm = f.push_node(r, ElemTy::U64, Op::Sub(vw, tq));
        let sum = f.push_node(r, ElemTy::U64, Op::Add(u, vm));
        let ge = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Uge, sum, q0));
        let sum_q = f.push_node(r, ElemTy::U64, Op::Sub(sum, q0));
        let out_hi = f.push_node(
            r,
            ElemTy::U64,
            Op::Select {
                cond: ge,
                t_val: sum_q,
                f_val: sum,
            },
        );
        let diff = f.push_node(r, ElemTy::U64, Op::Sub(u, vm));
        let lt = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, u, vm));
        let diff_q = f.push_node(r, ElemTy::U64, Op::Add(diff, q0));
        let out_lo = f.push_node(
            r,
            ElemTy::U64,
            Op::Select {
                cond: lt,
                t_val: diff_q,
                f_val: diff,
            },
        );
        let combined = f.push_node(r, ElemTy::U64, Op::BitXor(out_hi, out_lo));
        f.set_results(r, vec![combined]);
    } else {
        let sum = f.push_node(r, ElemTy::U64, Op::Add(u, v));
        let ge = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Uge, sum, q0));
        let sum_q = f.push_node(r, ElemTy::U64, Op::Sub(sum, q0));
        let out_hi = f.push_node(
            r,
            ElemTy::U64,
            Op::Select {
                cond: ge,
                t_val: sum_q,
                f_val: sum,
            },
        );
        let diff = f.push_node(r, ElemTy::U64, Op::Sub(u, v));
        let lt = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, u, v));
        let diff_q = f.push_node(r, ElemTy::U64, Op::Add(diff, q0));
        let d_mod = f.push_node(
            r,
            ElemTy::U64,
            Op::Select {
                cond: lt,
                t_val: diff_q,
                f_val: diff,
            },
        );
        let dw = f.push_node(r, ElemTy::U64, Op::Mul(d_mod, w));
        let dws = f.push_node(r, ElemTy::U64, Op::Mul(d_mod, w_sh));
        let t = f.push_node(r, ElemTy::U64, Op::Ushr(dws, sh));
        let tq = f.push_node(r, ElemTy::U64, Op::Mul(t, q0));
        let out_lo = f.push_node(r, ElemTy::U64, Op::Sub(dw, tq));
        let combined = f.push_node(r, ElemTy::U64, Op::BitXor(out_hi, out_lo));
        f.set_results(r, vec![combined]);
    }
    f
}

fn build_direct_flat_group_ir() -> Function {
    let mut f = Function::new("nd_direct_flat_group");
    f.return_tys = vec![ElemTy::U64];
    let acc = f.add_param("acc", ElemTy::U64, ValueDomain::top());
    let pred = f.add_param("pred", ElemTy::Bool, ValueDomain::top());
    let val = f.add_param("val", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let zero = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let masked = f.push_node(
        r,
        ElemTy::U64,
        Op::Select {
            cond: pred,
            t_val: val,
            f_val: zero,
        },
    );
    let next = f.push_node(r, ElemTy::U64, Op::Add(acc, masked));
    f.set_results(r, vec![next]);
    f
}

fn build_vacuum_mode2_fractal_ir() -> Function {
    let mut f = Function::new("nd_vacuum_mode2");
    f.return_tys = vec![ElemTy::U64];
    let a = f.add_param("a", ElemTy::U64, ValueDomain::top());
    let b = f.add_param("b", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let one = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let x = f.push_node(r, ElemTy::U64, Op::BitXor(a, b));
    let an = f.push_node(r, ElemTy::U64, Op::BitAnd(a, b));
    let sh = f.push_node(r, ElemTy::U64, Op::Shl(an, one));
    let out = f.push_node(r, ElemTy::U64, Op::Add(x, sh));
    f.set_results(r, vec![out]);
    f
}

fn build_unrolled_eq_scan_ir(elem_ty: ElemTy, lanes: usize) -> Function {
    let mut f = Function::new("eq_scan_unrolled");
    f.return_tys = vec![ElemTy::U32];
    let target = f.add_param("target", elem_ty, ValueDomain::top());
    let mut keys = Vec::with_capacity(lanes);
    for i in 0..lanes {
        keys.push(f.add_param(&format!("k{i}"), elem_ty, ValueDomain::top()));
    }
    let r = f.root_region;
    let mut mask = f.push_node(r, ElemTy::U32, Op::ConstInt(0));
    for (i, &k) in keys.iter().enumerate() {
        let eq = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Eq, k, target));
        let bit = f.push_node(
            r,
            ElemTy::U32,
            Op::Cast {
                val: eq,
                to: ElemTy::U32,
                signed: false,
            },
        );
        let shift = f.push_node(r, ElemTy::U32, Op::ConstInt(i as i64));
        let term = f.push_node(r, ElemTy::U32, Op::Shl(bit, shift));
        mask = f.push_node(r, ElemTy::U32, Op::BitOr(mask, term));
    }
    f.set_results(r, vec![mask]);
    f
}

fn build_theta_eq_scan_ir(elem_ty: ElemTy, lanes: usize) -> Function {
    let mut f = Function::new("eq_scan_theta");
    f.return_tys = vec![ElemTy::U32];
    f.add_buf(BufDecl {
        id: 0,
        name: "keys".into(),
        elem_ty,
        access: BufAccess::ReadOnly,
        alias_group: 0,
        static_len: Some(lanes),
        lanes: 0,
        domain: ValueDomain::top(),
        pre_init: true,
    });
    let target = f.add_param("target", elem_ty, ValueDomain::top());
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let zero_u32 = f.push_node(r, ElemTy::U32, Op::ConstInt(0));
    let zero_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let t_mask = f.add_region_arg(body, ElemTy::U32, None);
    let t_idx = f.add_region_arg(body, ElemTy::U64, None);
    let t_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let len_c = f.push_node(body, ElemTy::U64, Op::ConstInt(lanes as i64));
    let bidx = f.push_node(
        body,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: t_idx,
            len: len_c,
        },
    );
    let key = f.push_node(
        body,
        elem_ty,
        Op::Load {
            mem: t_mem,
            buf: 0,
            idx: bidx,
        },
    );
    let eq = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, key, target));
    let bit = f.push_node(
        body,
        ElemTy::U32,
        Op::Cast {
            val: eq,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let sh = f.push_node(body, ElemTy::U32, Op::Shl(bit, t_idx));
    let next_mask = f.push_node(body, ElemTy::U32, Op::BitOr(t_mask, sh));
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_idx = f.push_node(body, ElemTy::U64, Op::Add(t_idx, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_idx, len_c));
    f.set_results(body, vec![cont, next_mask, next_idx, t_mem]);
    let theta = f.push_node(
        r,
        ElemTy::U32,
        Op::Theta {
            inputs: vec![zero_u32, zero_u64, mem0],
            body,
            output_tys: vec![ElemTy::U32, ElemTy::U64, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let out_mask = f.push_node(
        r,
        ElemTy::U32,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    f.set_results(r, vec![out_mask]);
    f
}

fn build_theta_15_gpr_spill_function() -> Function {
    // 4 root scalar parameters expanded into 15 simultaneously live non-constant
    // U64 GPRs inside a ThetaBody loop (mirroring rlwe_decrypt_u64: gprs 15/14,
    // idle XMMs available, without exceeding the root ABI parameter limit).
    let mut f = Function::new("rlwe_decrypt_u64_pressure15");
    f.return_tys = vec![ElemTy::U64];
    let p0 = f.add_param("p0", ElemTy::U64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::U64, ValueDomain::top());
    let p2 = f.add_param("p2", ElemTy::U64, ValueDomain::top());
    let p3 = f.add_param("p3", ElemTy::U64, ValueDomain::top());
    let r = f.root_region;
    let base_params = [p0, p1, p2, p3];
    let mut inputs = Vec::with_capacity(15);
    for i in 0..15usize {
        if i < 4 {
            inputs.push(base_params[i]);
        } else {
            let k = f.push_node(r, ElemTy::U64, Op::ConstInt((i as i64) * 31 + 7));
            let v = f.push_node(r, ElemTy::U64, Op::Add(base_params[i % 4], k));
            inputs.push(v);
        }
    }
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let mut t_args = Vec::with_capacity(15);
    for _ in 0..15 {
        t_args.push(f.add_region_arg(body, ElemTy::U64, None));
    }
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let lim = f.push_node(body, ElemTy::U64, Op::ConstInt(64));
    let next_idx = f.push_node(body, ElemTy::U64, Op::Add(t_args[0], one));
    let mut next_state = vec![next_idx];
    for i in 1..15 {
        let prev = t_args[(i + 1) % 15];
        next_state.push(f.push_node(body, ElemTy::U64, Op::Add(t_args[i], prev)));
    }
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_idx, lim));
    let mut results = vec![cont];
    results.extend(next_state);
    f.set_results(body, results);
    let theta = f.push_node(
        r,
        ElemTy::U64,
        Op::Theta {
            inputs,
            body,
            output_tys: vec![ElemTy::U64; 15],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let mut acc = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    for i in 1..15 {
        let proj = f.push_node(
            r,
            ElemTy::U64,
            Op::Project {
                owner: theta,
                index: i,
            },
        );
        acc = f.push_node(r, ElemTy::U64, Op::BitXor(acc, proj));
    }
    f.set_results(r, vec![acc]);
    f
}

#[test]
fn select_nd_width_pressure_cliffs_and_fail_closed() {
    let x86 = X86_64Avx2Isa;
    let arm = Arm64NeonIsa;
    let wasm = Wasm32SimdIsa;
    let metal = AppleMetal4Isa;

    // SHA-256 profile: W=4 fits (11, 8) <= (14, 16), W=8 exceeds 14 GPRs (15 > 14).
    let sha_p = RegPressure::sha256_profile();
    let sha_plan = select_nd_width(&sha_p, &x86);
    assert!(sha_plan.validate().is_ok());
    assert_eq!(sha_plan.width, 4);
    assert_eq!(sha_plan.rsp_mem, 0);
    let (g8, v8, fits8) = sha_plan.candidate(8).expect("W=8 entry");
    assert!(g8 > 14 && v8 <= 16 && !fits8, "W=8 must be rejected on 14 GPR budget");

    // Shoup-NTT CT/GS profile: W=8 fits (9, 12) <= (14, 16), W=16 exceeds 16 vecs (20 > 16).
    let ntt_p = RegPressure::shoup_ntt_profile();
    let ntt_plan = select_nd_width(&ntt_p, &x86);
    assert!(ntt_plan.validate().is_ok());
    assert_eq!(ntt_plan.width, 8);
    assert_eq!(ntt_plan.rsp_mem, 0);
    assert!(ntt_plan.est_gprs <= 14 && ntt_plan.est_vecs <= 16);
    let (g16, v16, fits16) = ntt_plan.candidate(16).expect("W=16 entry");
    assert!(g16 <= 14 && v16 > 16 && !fits16, "W=16 must be rejected on 16 YMM budget");

    // Wider GPR/Vec targets allow strictly >= width under the same SHA-256 profile.
    assert!(select_nd_width(&sha_p, &arm).width >= 8);
    assert!(select_nd_width(&sha_p, &wasm).width >= 8);
    assert!(select_nd_width(&sha_p, &metal).width >= 8);

    // Impossible pressure (even W=1 spills) fails closed.
    let overflow = RegPressure::from_live_counts(16, 18, 1, 1);
    let bad_plan = select_nd_width(&overflow, &x86);
    assert!(!bad_plan.feasible && bad_plan.width == 0 && bad_plan.rsp_mem > 0);
    assert!(select_nd_width_checked(&overflow, &x86).is_err());
}

#[test]
fn nd_kernels_and_eq_scan_counterfactual_activation() {
    let kernels = [
        ("select", build_branchless_select_ir()),
        ("add_mod_q0", build_add_mod_q0_ir()),
        ("shoup_mul_mod", build_shoup_mul_mod_ir()),
        ("ntt_ct", build_ntt_butterfly_ir(true)),
        ("ntt_gs", build_ntt_butterfly_ir(false)),
        ("direct_flat_group", build_direct_flat_group_ir()),
        ("vacuum_mode2_fractal", build_vacuum_mode2_fractal_ir()),
        ("eq_u16x16", build_unrolled_eq_scan_ir(ElemTy::U16, 16)),
        ("eq_u32x8", build_unrolled_eq_scan_ir(ElemTy::U32, 8)),
        ("eq_u64x4", build_unrolled_eq_scan_ir(ElemTy::U64, 4)),
        ("eq_theta_u32x8", build_theta_eq_scan_ir(ElemTy::U32, 8)),
    ];
    for (name, ir) in kernels {
        assert!(ir.validate().is_ok(), "invalid RVSDG for {name}");
        let on = emit_with_nd_lift(&ir, true);
        let off = emit_with_nd_lift(&ir, false);
        assert_ne!(on, off, "ND lift did not activate for kernel {name}");
    }

    // Verify exact Zen 2 pext-free AVX2 equality-scan sequences with rsp_mem == 0.
    let plan = select_nd_width(&RegPressure::shoup_ntt_profile(), &X86_64Avx2Isa);
    let cases = [
        (
            ElemTy::U16,
            16usize,
            EqScanWidth::U16x16,
            vec![
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vpcmpeq { elem_bits: 16 }),
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vpacksswb),
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vpermq { imm8: 0xD8 }),
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vpmovmskb),
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2AndMask { mask: 0x0000_FFFF }),
            ],
        ),
        (
            ElemTy::U32,
            8usize,
            EqScanWidth::U32x8,
            vec![
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vpcmpeq { elem_bits: 32 }),
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vmovmskps),
            ],
        ),
        (
            ElemTy::U64,
            4usize,
            EqScanWidth::U64x4,
            vec![
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vpcmpeq { elem_bits: 64 }),
                NdLoweredOp::EqScan(EqScanLoweredOp::Avx2Vmovmskpd),
            ],
        ),
    ];
    for (ty, lanes, expected_w, expected_ops) in cases {
        let ir = build_unrolled_eq_scan_ir(ty, lanes);
        let hits = detect_eq_scan(&ir);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].width, expected_w);
        let lowered = emit_nd_lowered_ops(&ir, true, IcfTarget::X86_64Avx2, &plan);
        assert_eq!(lowered.rsp_mem, 0);
        assert_eq!(lowered.ops, expected_ops);
    }
}

#[test]
fn eq_scan_and_nd_kernels_z3_qf_bv_zicf0001_all_4_isas() {
    let x86 = X86_64Avx2Isa;
    let arm = Arm64NeonIsa;
    let wasm = Wasm32SimdIsa;
    let metal = AppleMetal4Isa;
    let src = b"nd_tile_v0441_source";

    // Equality-scan (u16x16, u32x8, u64x4) across all 4 ISAs.
    for width in [EqScanWidth::U16x16, EqScanWidth::U32x8, EqScanWidth::U64x4] {
        let r_x = certify_eq_scan_on_isa(width, &x86, src).expect("x86 eq_scan");
        let r_a = certify_eq_scan_on_isa(width, &arm, src).expect("arm64 eq_scan");
        let r_w = certify_eq_scan_on_isa(width, &wasm, src).expect("wasm32 eq_scan");
        let r_m = certify_eq_scan_on_isa(width, &metal, src).expect("metal4 eq_scan");
        for r in [&r_x, &r_a, &r_w, &r_m] {
            assert!(r.icf_summary.z3_unsat && r.icf_summary.source_checked);
        }
    }

    // All 7 branchless Nd kernel families across all 4 ISAs.
    let nd_cases = [
        (NdKernelKind::BranchlessSelect, NdLoweredOp::VectorSelect { width: 8 }),
        (NdKernelKind::AddModQ0, NdLoweredOp::VectorAddModQ0 { width: 8 }),
        (NdKernelKind::ShoupMulMod, NdLoweredOp::VectorShoupMulMod { width: 8 }),
        (NdKernelKind::NttButterflyCt, NdLoweredOp::VectorNttCt { width: 8 }),
        (NdKernelKind::NttButterflyGs, NdLoweredOp::VectorNttGs { width: 8 }),
        (
            NdKernelKind::DirectFlatGroup,
            NdLoweredOp::VectorDirectFlatGroup { width: 8 },
        ),
        (
            NdKernelKind::VacuumMode2Fractal,
            NdLoweredOp::VectorVacuumMode2Fractal { width: 8 },
        ),
    ];
    for (kind, op) in nd_cases {
        let r_x = certify_nd_kernel_on_isa(kind, &op, &x86, src).expect("x86 nd");
        let r_a = certify_nd_kernel_on_isa(kind, &op, &arm, src).expect("arm64 nd");
        let r_w = certify_nd_kernel_on_isa(kind, &op, &wasm, src).expect("wasm32 nd");
        let r_m = certify_nd_kernel_on_isa(kind, &op, &metal, src).expect("metal4 nd");
        for r in [&r_x, &r_a, &r_w, &r_m] {
            assert!(r.icf_summary.z3_unsat && r.icf_summary.source_checked);
        }
    }
}

#[test]
fn z3_qf_bv_tv_rejects_1bit_mutants() {
    // 1. Corrupt Zen 2 AVX2 sequences: wrong vpermq imm8 (0xDA swaps q0->q2, unlike equiv 0xD9 since q0==q1),
    // missing 16-bit mask, wrong movmsk width.
    let mut bad_perm = emit_eq_scan_lowered_ops(EqScanWidth::U16x16, IcfTarget::X86_64Avx2);
    bad_perm[2] = EqScanLoweredOp::Avx2Vpermq { imm8: 0xDA };
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U16x16, &bad_perm).is_err());

    let mut bad_mask = emit_eq_scan_lowered_ops(EqScanWidth::U16x16, IcfTarget::X86_64Avx2);
    bad_mask[4] = EqScanLoweredOp::Avx2AndMask { mask: 0x0001_FFFF };
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U16x16, &bad_mask).is_err());

    let mut bad_ps = emit_eq_scan_lowered_ops(EqScanWidth::U32x8, IcfTarget::X86_64Avx2);
    bad_ps[1] = EqScanLoweredOp::Avx2Vmovmskpd;
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U32x8, &bad_ps).is_err());

    let mut bad_pd = emit_eq_scan_lowered_ops(EqScanWidth::U64x4, IcfTarget::X86_64Avx2);
    bad_pd[1] = EqScanLoweredOp::Avx2Vmovmskps;
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U64x4, &bad_pd).is_err());

    // 2. Corrupt AVX2 vpcmpeq lane width.
    let mut bad_w = emit_eq_scan_lowered_ops(EqScanWidth::U16x16, IcfTarget::X86_64Avx2);
    bad_w[0] = EqScanLoweredOp::Avx2Vpcmpeq { elem_bits: 32 };
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U16x16, &bad_w).is_err());

    // 3. Corrupt NEON and Wasm32 chunk-combine shift by 1 bit.
    let mut bad_neon = emit_eq_scan_lowered_ops(EqScanWidth::U32x8, IcfTarget::MachoArm64);
    bad_neon[4] = EqScanLoweredOp::CombineChunks { half_lanes: 3 };
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U32x8, &bad_neon).is_err());

    let mut bad_wasm = emit_eq_scan_lowered_ops(EqScanWidth::U64x4, IcfTarget::Wasm32Simd128);
    bad_wasm[4] = EqScanLoweredOp::CombineChunks { half_lanes: 1 };
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U64x4, &bad_wasm).is_err());

    // 4. Corrupt Metal 4 lane guard by 1 lane (drops lane 15).
    let mut bad_mtl = emit_eq_scan_lowered_ops(EqScanWidth::U16x16, IcfTarget::MetalAir);
    bad_mtl[0] = EqScanLoweredOp::MetalGuardLanes { lanes: 15 };
    assert!(verify_eq_scan_z3_tv(EqScanWidth::U16x16, &bad_mtl).is_err());

    // 5. Wrong Nd kernel op pairing fails closed.
    assert!(
        certify_nd_kernel_on_isa(
            NdKernelKind::ShoupMulMod,
            &NdLoweredOp::VectorAddModQ0 { width: 8 },
            &X86_64Avx2Isa,
            b"mutant"
        )
        .is_err()
    );
}

#[test]
fn idle_xmm_rescue_fixes_15_of_14_gpr_spill() {
    let mut func = build_theta_15_gpr_spill_function();
    assert!(func.validate().is_ok());

    // Raw allocation without idle-XMM rescue MUST fail with RegisterSpill (15/14).
    let raw_before = allocate_registers(&func, ArchProfile::X86_64Avx2);
    assert!(raw_before.is_err(), "raw 15-GPR ThetaBody must spill on 14 GPR budget");

    let (rm, plans, offloaded) =
        allocate_registers_with_idle_vec_rescue(&mut func, ArchProfile::X86_64Avx2)
            .expect("idle-XMM rescue must succeed on 15-GPR ThetaBody");
    assert!(offloaded > 0, "rescue must offload excess GPRs to idle XMM regs");
    assert_eq!(rm.spills, 0, "must stay spill-free");
    assert_eq!(rm.hot_spills, 0, "must have zero hot spills");
    assert!(rm.peak_gprs <= 14, "peak_gprs {} > 14", rm.peak_gprs);
    assert!(rm.peak_vecs <= 16, "peak_vecs {} > 16", rm.peak_vecs);
    assert!(
        verify_reg_map_symbolic_with_plans(&func, &rm, &plans).is_ok(),
        "rescued RegMap must pass Fallin symbolic verification"
    );
}
