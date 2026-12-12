#![forbid(unsafe_code)]

use zero::cli::bench_kernels::{
    BYTE_CMP_CT_SRC, RANS_REFILL_BRANCHLESS_SRC, ZCC_PAETH_PRED8_SRC, ZCC_ZIGZAG_U8_8_SRC,
};
use zero::ir::{
    AluKind, BinaryFormat, CmpKind, ElemTy, Function, MachineInstr, MachineOp, MachineOperand,
    NodeId, Op, PhysReg, RegionKind, RvsdgModule, ValueDomain, barrett_params,
};
use zero::tcb::check_lowering;
use zero::tv::fuzz_rvsdg::{LiveExecPath, generate_fuzz_cases};
use zero::tv::smt2::{arr_select, arr_store, bv_u64, bvne};
use zero::tv::smt2_fp::{
    FpExpr, check_fp_expr_equiv, verify_fp_lanes_against_bytes, verify_ir_fp_against_bytes,
};
use zero::tv::{SmtBuilder, TvError, TvVerdict, run_fuzz_tv_campaign, validate_ir_refinement};

use super::buf::static_buf;
use super::helpers::{
    BOOL, F32, I8, I16, I32, I64, IrB, MEM, PROF, RDI, RO, RSI, RW, U8, U16, U32, U64,
    assert_pool_flips_sat, avx512_wit, blk_w, btv, chk_ir, chk_low, chk_v, evex4, live_i64, mi,
    mi_alu, mk_eq, mk_fn, mk_pool_eq, mk_rm, one_blk, opt_sel, patch_rip_disp32, push_v3,
    push_vex_rip, verify_tcb,
};
use zero::tv::fuzz_rvsdg::SplitMix64;
use zero::tv::verify_emitted_kernel_bytes;
use zero::tv::x86_decode::decode_x86_stream;

const SEED_W6: u64 = 0xCF90_B967_C1A5_5C33;
const SEED_BLIND: u64 = 0x87E7_A42F_8BC3_5FC9;

fn mi_ret(g: u8) -> MachineInstr {
    mi(
        MachineOp::Ret {
            vals: vec![PhysReg::gpr(g)],
        },
        None,
        1,
    )
}
fn mi_cmpi(k: CmpKind, d: u8, l: u8, im: i64, src: Option<NodeId>, len: u8) -> MachineInstr {
    let op = MachineOp::Cmp {
        kind: k,
        dst: PhysReg::gpr(d),
        lhs: PhysReg::gpr(l),
        rhs: MachineOperand::Imm(im),
    };
    mi(op, src, len)
}

#[test]
fn knockout_a_symbolic_aliasing_store_is_not_unsafely_forwarded() {
    let mut cb = SmtBuilder::new();
    let m0 = cb.declare_array("m");
    let v0 = cb.declare_bv("v", 64);
    let w0 = cb.declare_bv("w", 64);
    let s1 = cb.define_array("s1", &arr_store(&m0, &bv_u64(0, 64), &v0));
    let s2 = cb.define_array("s2", &arr_store(&s1, &bv_u64(1, 64), &w0));
    let e = arr_select(&s2, &bv_u64(0, 64));
    assert_eq!(cb.normalize_term(&e, Some(64)), v0);
    let sc = cb.define_bv("sc", 64, &e);
    cb.assert(&bvne(&sc, &v0));
    let cv = cb.check_sat().unwrap();
    assert_eq!(cv, TvVerdict::ProvenEquivalent);
    for mid in [false, true] {
        let mut sb = SmtBuilder::new();
        let m = sb.declare_array("m");
        let sa = sb.declare_bv("sa", 64);
        let v = sb.declare_bv("v", 64);
        let st = if mid {
            let w = sb.declare_bv("w", 64);
            let a1 = sb.define_array("a1", &arr_store(&m, &bv_u64(0, 64), &v));
            sb.define_array("a2", &arr_store(&a1, &sa, &w))
        } else {
            sb.define_array("sd", &arr_store(&m, &sa, &v))
        };
        let se = arr_select(&st, &bv_u64(0, 64));
        assert_ne!(sb.normalize_term(&se, Some(64)), v);
        let sv = sb.define_bv("sv", 64, &se);
        sb.assert(&bvne(&sv, &v));
        let vr = sb.check_sat().unwrap();
        assert_ne!(cv, vr);
        chk_v(&vr, true, "alias");
    }
}

#[test]
fn knockout_b_evex_512bit_int_kernel_proves_unsat_and_1bit_flip_catches_sat() {
    let (mut f, d32) = (Function::new("evex512_u32x16"), U32.natural_domain());
    let src = f.add_buf(static_buf(0, "src", RO, U32, 16, d32));
    let dst = f.add_buf(static_buf(1, "dst", RW, U32, 16, d32));
    let ps = f.add_param("scale", U32, d32);
    let pm = f.add_param("mask", U32, d32);
    let r = f.root_region;
    let mut ib = IrB(&mut f, r);
    let mut mem = ib.op(MEM, Op::MemInit);
    for lane in 0..16 {
        let idx = ib.ci(I64, lane);
        let x = ib.ld(U32, mem, src, idx);
        let pr = ib.op(U32, Op::Mul(x, ps));
        let sm = ib.op(U32, Op::Add(pr, x));
        let xr = ib.op(U32, Op::BitXor(sm, pm));
        mem = ib.st(mem, dst, idx, xr);
    }
    f.set_results(r, Vec::new());
    f.validate().unwrap();
    let eq = avx512_wit(&[(0, 7), (1, 6)]);
    let mut b = Vec::new();
    let mut p0 = 0usize;
    let ops = [
        (16, 7, 0, false, 1, &[0x6F, 0x07][..]),
        (17, 2, 0, true, 2, &[0x7C, 0xCA]),
        (18, 1, 0, true, 2, &[0x7C, 0xD1]),
        (19, 17, 16, true, 2, &[0x40, 0xD9]),
        (19, 16, 19, true, 1, &[0xFE, 0xD8]),
        (19, 18, 19, true, 1, &[0xEF, 0xDA]),
        (19, 6, 0, false, 1, &[0x7F, 0x1E, 0xC3]),
    ];
    for (idx, (reg, base, v, rr, map, tail)) in ops.into_iter().enumerate() {
        if idx == 4 {
            p0 = b.len() + 1;
        }
        b.extend_from_slice(&evex4(reg, 0, base, v, rr, map, 0, 1, 2));
        b.extend_from_slice(tail);
    }
    assert_eq!(btv(&f, &eq, &b, false).decoded_insns, 8);
    b[p0] ^= 0x80;
    btv(&f, &eq, &b, true);
}

#[test]
fn knockout_c_qf_fp_single_rounding_fma_and_double_rounding_sat() {
    let mk = |n, ty: ElemTy| {
        let d = ty.natural_domain();
        mk_fn(
            n,
            &[("a", ty, d), ("b", ty, d), ("c", ty, d)],
            ty,
            |b, p| b.op(ty, Op::Fma(p[0], p[1], p[2])),
        )
    };
    let (fp, fi) = (mk("f32_fma", F32), mk("i64_fma", I64));
    assert_eq!(
        validate_ir_refinement(&fp, &fp).expect("ElemTy::F32 IR refinement must succeed"),
        TvVerdict::ProvenEquivalent
    );
    let fp_double_round = mk_fn(
        "f32_mul_add",
        &[
            ("a", F32, F32.natural_domain()),
            ("b", F32, F32.natural_domain()),
            ("c", F32, F32.natural_domain()),
        ],
        F32,
        |b, p| {
            let ab = b.op(F32, Op::Mul(p[0], p[1]));
            b.op(F32, Op::Add(ab, p[2]))
        },
    );
    chk_ir(&fp, &fp_double_round, true);
    chk_ir(&fi, &fi, false);
    let mut sb = Vec::new();
    push_v3(&mut sb, 1, 0, 0, 0, 0, 0x10, 3, 0, None);
    push_v3(&mut sb, 1, 0, 0, 0, 0, 0x10, 0, 2, None);
    push_v3(&mut sb, 2, 1, 0, 0, 3, 0xB8, 0, 1, None);
    sb.push(0xC3);
    assert_eq!(
        verify_ir_fp_against_bytes(&fp, &sb, 15_000).unwrap(),
        TvVerdict::ProvenEquivalent
    );
    let inp = FpExpr::input;
    let pk: Vec<_> = (0u8..8)
        .map(|k| FpExpr::fma(inp(1, k), inp(2, k), inp(3, k)))
        .collect();
    let mut ok = Vec::new();
    push_v3(&mut ok, 1, 0, 1, 0, 0, 0x10, 0, 3, None);
    let off = ok.len() + 3;
    push_v3(&mut ok, 2, 1, 1, 0, 1, 0xB8, 0, 2, None);
    ok.push(0xC3);
    assert_eq!(
        verify_fp_lanes_against_bytes(&pk, 0, &ok, 15_000).unwrap(),
        TvVerdict::ProvenEquivalent
    );
    let mut bad = ok.clone();
    bad[off] = 0xBC;
    assert!(matches!(
        verify_fp_lanes_against_bytes(&pk, 0, &bad, 15_000).unwrap(),
        TvVerdict::Counterexample(_)
    ));
    let dbl: Vec<_> = (0u8..8)
        .map(|k| FpExpr::add(FpExpr::mul(inp(1, k), inp(2, k)), inp(3, k)))
        .collect();
    assert!(matches!(
        verify_fp_lanes_against_bytes(&dbl, 0, &ok, 15_000).unwrap(),
        TvVerdict::Counterexample(_)
    ));
    let la = FpExpr::add(FpExpr::add(inp(0, 0), inp(1, 0)), inp(2, 0));
    let ra = FpExpr::add(inp(0, 0), FpExpr::add(inp(1, 0), inp(2, 0)));
    assert!(matches!(
        check_fp_expr_equiv(&la, &ra, 15_000).unwrap(),
        TvVerdict::Counterexample(_)
    ));
}

#[test]
fn knockout_d_unmasked_n1000_both_seeds_clear_80pct_zero_outliers() {
    for seed in [SEED_W6, SEED_BLIND] {
        let r = run_fuzz_tv_campaign(seed, 1_000, PROF);
        assert_eq!(
            (r.generated, r.sound_outliers, r.z3_decode_errors),
            (1_000, 0, 0)
        );
        assert_eq!(
            (r.tcb_verified + r.rejected_fail_closed, r.exec_parity_ok),
            (1_000, r.tcb_verified)
        );
        assert!(r.z3_unsat * 100 >= r.tcb_verified * 80);
    }
}

#[test]
fn knockout_e_outlier_965_unsigned_min_max_exact_parity_and_cmov_counterfactual() {
    let case = &generate_fuzz_cases(0x8AB9_75DE_65AF_1A41, 966)[965];
    assert_eq!(case.func.name, "fuzz_gamma_965");
    let (opt, low, comp) = opt_sel(&case.func);
    verify_tcb(&case.func, &opt, &comp);
    let args = [
        0xb904_5415_5055_1141u64 as i64,
        0x1400_2a15_4011_1110u64 as i64,
        0xc0i64,
    ];
    let want = 0xb904_5415_5055_1143u64 as i64;
    let (mut b0, mut b1) = (Vec::new(), Vec::new());
    assert_eq!(case.func.eval(&args, &mut b0).unwrap()[0], want);
    assert_eq!(opt.optimized.func.eval(&args, &mut b1).unwrap()[0], want);
    assert_eq!(live_i64(&low, &args, case.func.return_tys[0]).0, want);
    chk_ir(&case.func, &opt.optimized.func, false);
    btv(&case.func, &comp.witness, &comp.code_bytes, false);
    let d64 = U64.natural_domain();
    let fm = mk_fn(
        "u64_min_cf",
        &[("a", U64, d64), ("b", U64, d64)],
        U64,
        |b, p| b.op(U64, Op::Min(p[0], p[1])),
    );
    let (_, mlow, mobj) = opt_sel(&fm);
    btv(&fm, &mobj.witness, &mobj.code_bytes, false);
    let (gl, mut bad_elf) = live_i64(&mlow, &[args[0], args[1]], U64);
    assert_eq!(gl, args[1]);
    let cm = mobj
        .code_bytes
        .windows(2)
        .position(|w| w == [0x0F, 0x47])
        .unwrap();
    let eo = bad_elf
        .windows(mobj.code_bytes.len())
        .position(|w| w == mobj.code_bytes.as_slice())
        .unwrap();
    bad_elf[eo + cm + 1] = 0x4F;
    let out = LiveExecPath::new().run(&bad_elf).unwrap();
    let bl = i64::from_le_bytes(out[..8].try_into().unwrap());
    assert_eq!((bl != args[1], bl), (true, args[0]));
    let mut bc = mobj.code_bytes.clone();
    bc[cm + 1] = 0x4F;
    btv(&fm, &mobj.witness, &bc, true);
}

#[test]
fn knockout_f_min_max_width_sweep_u8_to_i64_eval_live_and_z3_parity() {
    for ty in [U8, U16, U32, U64, I8, I16, I32, I64] {
        for max in [false, true] {
            let d = ty.natural_domain();
            let nm = format!("sw_{ty:?}_{}", usize::from(max));
            let f = mk_fn(&nm, &[("a", ty, d), ("b", ty, d)], ty, |b, p| {
                b.op(
                    ty,
                    if max {
                        Op::Max(p[0], p[1])
                    } else {
                        Op::Min(p[0], p[1])
                    },
                )
            });
            let (opt, low, comp) = opt_sel(&f);
            verify_tcb(&f, &opt, &comp);
            chk_ir(&f, &opt.optimized.func, false);
            chk_low(&opt.optimized.func, &comp.witness, false);
            btv(&f, &comp.witness, &comp.code_bytes, false);
            let (av, bv) = (ty.cast_i64(-1), ty.cast_i64(1));
            let (mut b0, mut b1) = (Vec::new(), Vec::new());
            let ov = f.eval(&[av, bv], &mut b0).unwrap()[0];
            let pv = opt.optimized.func.eval(&[av, bv], &mut b1).unwrap()[0];
            let lv = live_i64(&low, &[av, bv], ty).0;
            let exp = if ty.is_unsigned() ^ max { bv } else { av };
            assert_eq!((ov, pv, lv), (exp, exp, exp));
        }
    }
}

#[test]
fn z3_proves_unsigned_barrett_div_10_and_catches_off_by_one_multiplier() {
    let dom = ValueDomain::range(0, 65_535);
    let (mc, sh) = barrett_params(10, 65_535).unwrap();
    let src = mk_fn("d10_s", &[("x", U64, dom)], U64, |b, p| {
        let c = b.ci(U64, 10);
        b.op(U64, Op::Div(p[0], c))
    });
    let mk = |n, m: i64| {
        mk_fn(n, &[("x", U64, dom)], U64, |b, p| {
            let op = Op::BarrettDiv {
                val: p[0],
                divisor: 10,
                mul_const: m,
                shift: sh,
                signed: false,
            };
            b.op(U64, op)
        })
    };
    chk_ir(&src, &mk("ok", mc), false);
    let bm = MachineOp::BarrettMulShift {
        dst: PhysReg::gpr(1),
        src: PhysReg::gpr(0),
        mul_const: mc,
        shift: sh,
        signed: false,
    };
    chk_low(
        &src,
        &one_blk(&[(0, 0)], 0, 16, vec![mi(bm, Some(1), 12), mi_ret(1)]),
        false,
    );
    chk_ir(&src, &mk("bad", mc - 1), true);
}

#[test]
fn z3_proves_compare_free_mersenne_rem_and_catches_missing_final_mask() {
    let (dom, k) = (ValueDomain::range(0, 65_535), 10u8);
    let m = (1i64 << k) - 1;
    let src = mk_fn("m_s", &[("x", U64, dom)], U64, |b, p| {
        let c = b.ci(U64, m);
        b.op(U64, Op::Rem(p[0], c))
    });
    let tgt = mk_fn("m_t", &[("x", U64, dom)], U64, |b, p| {
        b.op(U64, Op::MersenneRem { val: p[0], k })
    });
    chk_ir(&src, &tgt, false);
    let mf = MachineOp::MersenneFold {
        dst: PhysReg::gpr(1),
        src: PhysReg::gpr(0),
        k,
    };
    chk_low(
        &src,
        &one_blk(&[(0, 0)], 0, 20, vec![mi(mf, Some(2), 16), mi_ret(1)]),
        false,
    );
    let (im, rg) = (MachineOperand::Imm, |g| {
        MachineOperand::Reg(PhysReg::gpr(g))
    });
    let bad = one_blk(
        &[(0, 0)],
        0,
        24,
        vec![
            mi_alu(AluKind::And, 1, 0, im(m), 64, None),
            mi_alu(AluKind::Ushr, 2, 0, im(i64::from(k)), 64, None),
            mi_alu(AluKind::Add, 1, 1, rg(2), 64, None),
            mi_alu(AluKind::Add, 2, 1, im(1), 64, None),
            mi_alu(AluKind::Ushr, 2, 2, im(i64::from(k)), 64, None),
            mi_alu(AluKind::Add, 1, 1, rg(2), 64, None),
            mi_ret(1),
        ],
    );
    chk_low(&src, &bad, true);
}

#[test]
fn z3_proves_vpackusdw_vpackuswb_and_catches_dropped_guard_and_signed_pack() {
    let mk = |n, pt, dom, dt, st: Option<ElemTy>| {
        mk_fn(n, &[("x", pt, dom)], dt, |b, p| {
            let op = match st {
                Some(src_ty) => Op::NarrowPack {
                    lhs: p[0],
                    rhs: p[0],
                    src_ty,
                    dst_ty: dt,
                    saturating: true,
                },
                None => Op::Cast {
                    val: p[0],
                    to: dt,
                    signed: false,
                },
            };
            b.op(dt, op)
        })
    };
    let (d16, d8) = (ValueDomain::range(0, 65_535), ValueDomain::range(0, 255));
    chk_ir(
        &mk("dw_s", U16, d16, U16, None),
        &mk("dw_t", U16, d16, U16, Some(I32)),
        false,
    );
    let swb = mk("wb_s", I16, d8, U8, None);
    let twb = mk("wb_t", I16, d8, U8, Some(I16));
    chk_ir(&swb, &twb, false);
    let di16 = ValueDomain::range(i128::from(i16::MIN), i128::from(i16::MAX));
    chk_ir(&mk("wb_u", I16, di16, U8, None), &twb, true);
    let sp = MachineOp::SimdPack {
        dst: PhysReg::vec(0),
        lhs: PhysReg::gpr(0),
        rhs: PhysReg::gpr(0),
        src_ty: I16,
        dst_ty: I8,
        saturating: true,
    };
    let vr = MachineOp::Ret {
        vals: vec![PhysReg::vec(0)],
    };
    chk_low(
        &swb,
        &one_blk(&[(0, 0)], 0, 8, vec![mi(sp, Some(1), 5), mi(vr, None, 1)]),
        true,
    );
}

#[test]
fn z3_proves_bv64_zigzag_roundtrip_and_catches_bvashr_for_ushr() {
    let top = ValueDomain::top();
    let src = mk_fn("zz_id", &[("x", I64, top)], I64, |_, p| p[0]);
    let mk = |n, bad: bool| {
        mk_fn(n, &[("x", I64, top)], I64, |b, p| {
            let (c1, c63) = (b.ci(I64, 1), b.ci(I64, 63));
            let (s1, s63) = (b.op(I64, Op::Shl(p[0], c1)), b.op(I64, Op::Shr(p[0], c63)));
            let enc = b.op(I64, Op::BitXor(s1, s63));
            let h = b.op(
                I64,
                if bad {
                    Op::Shr(enc, c1)
                } else {
                    Op::Ushr(enc, c1)
                },
            );
            let lo1 = b.op(I64, Op::BitAnd(enc, c1));
            let nl = b.op(I64, Op::Neg(lo1));
            b.op(I64, Op::BitXor(h, nl))
        })
    };
    chk_ir(&src, &mk("zz_ok", false), false);
    chk_ir(&src, &mk("zz_bad", true), true);
}

#[test]
fn z3_proves_paeth_i16_packed_formula_equals_i64_reference_over_u8_inputs() {
    let dom = ValueDomain::range(0, 255);
    let rf = mk_fn(
        "paeth_i64",
        &[("w", I64, dom), ("n", I64, dom), ("nw", I64, dom)],
        I64,
        |b, p| {
            let ab = b.op(I64, Op::Add(p[0], p[1]));
            let pr = b.op(I64, Op::Sub(ab, p[2]));
            let da = b.op(I64, Op::Sub(pr, p[0]));
            let db = b.op(I64, Op::Sub(pr, p[1]));
            let dc = b.op(I64, Op::Sub(pr, p[2]));
            let pa = b.op(I64, Op::Abs(da));
            let pb = b.op(I64, Op::Abs(db));
            let pc = b.op(I64, Op::Abs(dc));
            let cab = b.cmp(CmpKind::Le, pa, pb);
            let cac = b.cmp(CmpKind::Le, pa, pc);
            let cbc = b.cmp(CmpKind::Le, pb, pc);
            let both = b.op(BOOL, Op::BitAnd(cab, cac));
            let bc = b.sel(I64, cbc, p[1], p[2]);
            b.sel(I64, both, p[0], bc)
        },
    );
    let pf = mk_fn(
        "paeth_i16",
        &[("w", I16, dom), ("n", I16, dom), ("nw", I16, dom)],
        I64,
        |b, p| {
            let (c1, c15) = (b.ci(I16, 1), b.ci(I16, 15));
            let dn = b.op(I16, Op::Sub(p[1], p[2]));
            let dw = b.op(I16, Op::Sub(p[0], p[2]));
            let dwn = b.op(I16, Op::Add(dw, dn));
            let mut vs = [0usize; 3];
            for (i, v) in [dn, dw, dwn].into_iter().enumerate() {
                let neg = b.op(I16, Op::Neg(v));
                vs[i] = b.op(I16, Op::Max(v, neg));
            }
            let mut ms = [0usize; 3];
            for (i, (u, v)) in [(vs[0], vs[1]), (vs[0], vs[2]), (vs[1], vs[2])]
                .into_iter()
                .enumerate()
            {
                let d = b.op(I16, Op::Sub(u, v));
                let dm1 = b.op(I16, Op::Sub(d, c1));
                ms[i] = b.op(I16, Op::Shr(dm1, c15));
            }
            let sw = b.op(I16, Op::BitAnd(ms[0], ms[1]));
            let xbc = b.op(I16, Op::BitXor(p[1], p[2]));
            let abc = b.op(I16, Op::BitAnd(xbc, ms[2]));
            let nnw = b.op(I16, Op::BitXor(p[2], abc));
            let xwa = b.op(I16, Op::BitXor(p[0], nnw));
            let awa = b.op(I16, Op::BitAnd(xwa, sw));
            let o16 = b.op(I16, Op::BitXor(nnw, awa));
            b.cast(o16, I64, true)
        },
    );
    chk_ir(&rf, &pf, false);
}

#[test]
fn z3_proves_lowered_gamma_and_catches_corrupted_add_to_sub_opcode() {
    let mut f = Function::new("gamma_add");
    let x = f.add_param("x", I64, ValueDomain::range(-1000, 1000));
    let root = f.root_region;
    f.return_tys = vec![I64];
    let c10 = IrB(&mut f, root).ci(I64, 10);
    let pred = IrB(&mut f, root).cmp(CmpKind::Gt, x, c10);
    let mk_br = |f: &mut Function, idx, k| {
        let br = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 3,
                branch_idx: idx,
            },
        );
        let a = f.add_region_arg(br, I64, None);
        let ck = IrB(f, br).ci(I64, k);
        let res = IrB(f, br).op(I64, Op::Add(a, ck));
        f.set_results(br, vec![res]);
        (br, res)
    };
    let ((be, er), (bt, tr)) = (mk_br(&mut f, 0, 1), mk_br(&mut f, 1, 5));
    let gop = Op::Gamma {
        pred,
        inputs: vec![x],
        branches: vec![be, bt],
        output_tys: vec![I64],
    };
    let g = IrB(&mut f, root).op(I64, gop);
    let o = IrB(&mut f, root).proj(I64, g, 0);
    f.set_results(root, vec![o]);
    let jmp = |t| mi(MachineOp::Jump { target_block: t }, None, 2);
    let mk_eq_g = |tk| {
        let bi = mi(
            MachineOp::BranchIf {
                cond: PhysReg::gpr(1),
                target_block: 2,
            },
            Some(g),
            2,
        );
        let b0 = blk_w(
            0,
            root,
            0,
            12,
            vec![
                mi_cmpi(CmpKind::Gt, 1, 0, 10, Some(pred), 7),
                bi,
                mi(MachineOp::Jump { target_block: 1 }, Some(g), 2),
            ],
        );
        let b1 = blk_w(
            1,
            bt,
            12,
            6,
            vec![
                mi_alu(tk, 2, 0, MachineOperand::Imm(5), 64, Some(tr)),
                jmp(3),
            ],
        );
        let b2 = blk_w(
            2,
            be,
            18,
            6,
            vec![
                mi_alu(AluKind::Add, 2, 0, MachineOperand::Imm(1), 64, Some(er)),
                jmp(3),
            ],
        );
        let b3 = blk_w(3, root, 24, 4, vec![mi_ret(2)]);
        mk_eq(
            PROF,
            mk_rm(PROF, &[(x, 0)], &[]),
            vec![b0, b1, b2, b3],
            BinaryFormat::Elf64Exec,
            Vec::new(),
        )
    };
    chk_low(&f, &mk_eq_g(AluKind::Add), false);
    chk_low(&f, &mk_eq_g(AluKind::Sub), true);
}

#[test]
fn z3_proves_rans_refill_branchless_and_catches_one_bit_mask_bug() {
    let d32 = ValueDomain::range(0, i128::from(u32::MAX));
    let d16 = ValueDomain::range(0, 65_535);
    let mut ids = [0usize; 8];
    let f = mk_fn(
        "rans_refill",
        &[("next", U32, d32), ("word", U16, d16)],
        U32,
        |b, p| {
            let (c32, c0, c1, c16) = (b.ci(U32, 32_768), b.ci(U32, 0), b.ci(U32, 1), b.ci(U32, 16));
            let nb = b.cmp(CmpKind::Ult, p[0], c32);
            let nd = b.sel(U32, nb, c1, c0);
            let mk = b.op(U32, Op::Sub(c0, nd));
            let sh = b.op(U32, Op::Shl(p[0], c16));
            let w32 = b.cast(p[1], U32, false);
            let rf = b.op(U32, Op::BitOr(sh, w32));
            let df = b.op(U32, Op::BitXor(rf, p[0]));
            let ms = b.op(U32, Op::BitAnd(df, mk));
            let st = b.op(U32, Op::BitXor(p[0], ms));
            ids = [p[0], p[1], nb, mk, sh, rf, df, ms];
            st
        },
    );
    let st_id = f.regions[f.root_region].results[0];
    let rg = |g| MachineOperand::Reg(PhysReg::gpr(g));
    let im = MachineOperand::Imm;
    let build = |bug: bool| {
        let mv = mi(
            MachineOp::Mov {
                dst: PhysReg::gpr(3),
                src: im(0),
            },
            None,
            4,
        );
        let mut ins = vec![
            mi_cmpi(CmpKind::Ult, 2, 0, 32_768, Some(ids[2]), 4),
            mv,
            mi_alu(AluKind::Sub, 3, 3, rg(2), 32, Some(ids[3])),
        ];
        if bug {
            ins.push(mi_alu(AluKind::Xor, 3, 3, im(1), 32, None));
        }
        ins.extend([
            mi_alu(AluKind::Shl, 4, 0, im(16), 32, Some(ids[4])),
            mi_alu(AluKind::Or, 4, 4, rg(1), 32, Some(ids[5])),
            mi_alu(AluKind::Xor, 4, 4, rg(0), 32, Some(ids[6])),
            mi_alu(AluKind::And, 4, 4, rg(3), 32, Some(ids[7])),
            mi_alu(AluKind::Xor, 4, 0, rg(4), 32, Some(st_id)),
            mi_ret(4),
        ]);
        one_blk(&[(ids[0], 0), (ids[1], 1)], f.root_region, 32, ins)
    };
    chk_low(&f, &build(false), false);
    chk_low(&f, &build(true), true);
}

#[test]
fn z3_proves_avx2_256bit_simd_pack_lane_semantics_and_ct_kernels() {
    let mut q = SmtBuilder::new();
    let (v0, v1) = (q.declare_bv("ymm0", 256), q.declare_bv("ymm1", 256));
    for lane in 0u16..16 {
        let lo = lane * 16;
        for v in [&v0, &v1] {
            let l = format!("((_ extract {} {}) {v})", lo + 15, lo);
            q.assert(&format!("(bvsge {l} #x0000)"));
            q.assert(&format!("(bvsle {l} #x00ff)"));
        }
    }
    let l0 = format!("((_ extract 15 0) {v0})");
    let cl = format!(
        "(ite (bvslt {l0} #x0000) #x00 (ite (bvsgt {l0} #x00ff) #xff ((_ extract 7 0) {l0})))"
    );
    q.assert(&format!("(distinct {cl} ((_ extract 7 0) {l0}))"));
    assert_eq!(q.check_sat(), Ok(TvVerdict::ProvenEquivalent));
    let dom = ValueDomain::range(0, 255);
    let cs = mk_fn(
        "byte_cmp_ct",
        &[("l", U8, dom), ("r", U8, dom)],
        U8,
        |b, p| {
            let (c1, c0) = (b.ci(U8, 1), b.ci(U8, 0));
            let xr = b.op(U8, Op::BitXor(p[0], p[1]));
            let iz = b.cmp(CmpKind::Ult, xr, c1);
            b.sel(U8, iz, c1, c0)
        },
    );
    let ct = mk_fn(
        "byte_cmp_eq",
        &[("l", U8, dom), ("r", U8, dom)],
        U8,
        |b, p| {
            let eq = b.cmp(CmpKind::Eq, p[0], p[1]);
            b.cast(eq, U8, false)
        },
    );
    chk_ir(&cs, &ct, false);
}

#[test]
fn z3_verifies_real_emitted_x86_avx2_bytes_and_catches_rex_r_and_vex_bit_flips() {
    let comp = |src| {
        let m = zero::fe::parse_rust_module(src).unwrap();
        m.validate().unwrap();
        let (o, _, c) = opt_sel(&m.functions[0]);
        (o, c)
    };
    for (_n, src, avx2) in [
        ("rans", RANS_REFILL_BRANCHLESS_SRC, false),
        ("cmp", BYTE_CMP_CT_SRC, true),
        ("zz", ZCC_ZIGZAG_U8_8_SRC, true),
        ("paeth", ZCC_PAETH_PRED8_SRC, true),
    ] {
        let (o, c) = comp(src);
        assert!(!avx2 || c.code_bytes.contains(&0xC4));
        btv(&o.optimized.func, &c.witness, &c.code_bytes, false);
    }
    let (ro, rc) = comp(RANS_REFILL_BRANCHLESS_SRC);
    let mut rm = rc.code_bytes.clone();
    let alu = [
        0x01, 0x03, 0x09, 0x0B, 0x21, 0x23, 0x29, 0x2B, 0x31, 0x33, 0x39, 0x3B, 0x85, 0x89, 0x8B,
    ];
    let rp = rm
        .windows(3)
        .position(|w| (0x40..=0x4F).contains(&w[0]) && alu.contains(&w[1]) && w[2] >= 0xC0)
        .unwrap();
    rm[rp] ^= 0x04;
    btv(&ro.optimized.func, &rc.witness, &rc.code_bytes, false);
    btv(&ro.optimized.func, &rc.witness, &rm, true);
    let (po, pc) = comp(ZCC_PAETH_PRED8_SRC);
    let mut pm = pc.code_bytes.clone();
    let vp = pm.iter().position(|&b| b == 0xC4).unwrap();
    pm[vp + 1] ^= 0x80;
    btv(&po.optimized.func, &pc.witness, &pc.code_bytes, false);
    btv(&po.optimized.func, &pc.witness, &pm, true);
}

fn build_byte_mask_ir(
    name: &str,
    len: usize,
    and_mask: &[u8],
    or_mask: Option<&[u8]>,
    ret_shr0: Option<u8>,
) -> Function {
    let (mut f, d8) = (Function::new(name), U8.natural_domain());
    let src = f.add_buf(static_buf(0, "src", RO, U8, len, d8));
    let dst = f.add_buf(static_buf(1, "dst", RW, U8, len, d8));
    if ret_shr0.is_some() {
        f.return_tys = vec![U8];
    }
    let r = f.root_region;
    let mut ib = IrB(&mut f, r);
    let mut mem = ib.op(MEM, Op::MemInit);
    for i in 0..len {
        let idx = ib.ci(I64, i as i64);
        let mut v = ib.ld(U8, mem, src, idx);
        if i < and_mask.len() {
            let cm = ib.ci(U8, i64::from(and_mask[i]));
            v = ib.op(U8, Op::BitAnd(v, cm));
        }
        if let Some(om) = or_mask
            && i < om.len()
        {
            let co = ib.ci(U8, i64::from(om[i]));
            v = ib.op(U8, Op::BitOr(v, co));
        }
        mem = ib.st(mem, dst, idx, v);
    }
    let res = if let Some(sh) = ret_shr0 {
        let idx0 = ib.ci(I64, 0);
        let b0 = ib.ld(U8, mem, src, idx0);
        let cs = ib.ci(U8, i64::from(sh));
        vec![ib.op(U8, Op::Ushr(b0, cs))]
    } else {
        Vec::new()
    };
    f.set_results(r, res);
    f.validate().unwrap();
    f
}

#[test]
fn z3_verifies_bls12_381_const_mask32_vpand_9insn_and_1bit_pool_flips_sat() {
    let mut mask = [0xFFu8; 32];
    mask[0] = 0x1F;
    let f = build_byte_mask_ir("bls12_381_cmask32", 48, &mask, None, Some(5));

    let mut code = Vec::new();
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]); // vmovdqu ymm0, [rdi]
    code.extend_from_slice(&[0xC5, 0xFA, 0x6F, 0x4F, 0x20]); // vmovdqu xmm1, [rdi+32]
    code.extend_from_slice(&[0x0F, 0xB6, 0x07]); // movzx eax, byte ptr [rdi]
    let (_, vpand_end) = push_vex_rip(&mut code, 1, 1, 1, 0, 0xDB, 0, 0); // vpand ymm0, ymm0, [rip+mask]
    code.extend_from_slice(&[0xC1, 0xE8, 0x05]); // shr eax, 5
    code.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x06]); // vmovdqu [rsi], ymm0
    code.extend_from_slice(&[0xC5, 0xFA, 0x7F, 0x4E, 0x20]); // vmovdqu [rsi+32], xmm1
    code.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
    code.push(0xC3); // ret
    let code_len = code.len();
    while code.len() % 32 != 0 {
        code.push(0xCC);
    }
    let mask_off = code.len();
    code.extend_from_slice(&mask);
    patch_rip_disp32(&mut code, vpand_end, mask_off);

    let eq = mk_pool_eq(&[(0, RDI), (1, RSI)], code_len, code.len() - code_len);
    assert_eq!(btv(&f, &eq, &code, false).decoded_insns, 9);
    // 1-bit flips inside 32B pool: 0x1F -> 0x3F, middle 0xFF -> 0xFE, high 0xFF -> 0x7F
    assert_pool_flips_sat(
        &f,
        &eq,
        &code,
        mask_off,
        &[(0, 0x20), (15, 0x01), (31, 0x80)],
    );
}

#[test]
fn z3_verifies_dryoc_const_mask_vpand_vpor_16b_32b_and_1bit_pool_flips_sat() {
    let mut m_and32 = [0xFFu8; 32];
    m_and32[0] = 0xF8;
    m_and32[31] = 0x7F;
    let mut m_or32 = [0x00u8; 32];
    m_or32[31] = 0x40;
    let f32 = build_byte_mask_ir("dryoc_cmask32", 32, &m_and32, Some(&m_or32), None);

    let mut code32 = Vec::new();
    code32.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]); // vmovdqu ymm0, [rdi]
    let (_, and_end) = push_vex_rip(&mut code32, 1, 1, 1, 0, 0xDB, 0, 0);
    let (_, or_end) = push_vex_rip(&mut code32, 1, 1, 1, 0, 0xEB, 0, 0);
    code32.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x06]); // vmovdqu [rsi], ymm0
    code32.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
    code32.push(0xC3); // ret
    let clen32 = code32.len();
    while code32.len() % 32 != 0 {
        code32.push(0xCC);
    }
    let and_off = code32.len();
    code32.extend_from_slice(&m_and32);
    let or_off = code32.len();
    code32.extend_from_slice(&m_or32);
    patch_rip_disp32(&mut code32, and_end, and_off);
    patch_rip_disp32(&mut code32, or_end, or_off);

    let eq32 = mk_pool_eq(&[(0, RDI), (1, RSI)], clen32, code32.len() - clen32);
    assert_eq!(btv(&f32, &eq32, &code32, false).decoded_insns, 6);
    assert_pool_flips_sat(
        &f32,
        &eq32,
        &code32,
        and_off,
        &[(0, 0x01), (15, 0x01), (31, 0x80)],
    );
    assert_pool_flips_sat(
        &f32,
        &eq32,
        &code32,
        or_off,
        &[(0, 0x01), (16, 0x04), (31, 0x01)],
    );

    // Arbitrary non-uniform 16B (L=0) vpand + vpor masks via SplitMix64
    let mut rng = SplitMix64::new(0xD470_C16B_CAFE_BEEFu64);
    let mut m_and16 = [0u8; 16];
    let mut m_or16 = [0u8; 16];
    for i in 0..16 {
        m_and16[i] = (rng.next_u64() as u8) | 0x02;
        m_or16[i] = (rng.next_u64() as u8) & !0x02;
    }
    let f16 = build_byte_mask_ir("nonunif_cmask16", 16, &m_and16, Some(&m_or16), None);
    let mut code16 = Vec::new();
    code16.extend_from_slice(&[0xC5, 0xFA, 0x6F, 0x07]); // vmovdqu xmm0, [rdi]
    let (_, a16_end) = push_vex_rip(&mut code16, 1, 1, 0, 0, 0xDB, 0, 0);
    let (_, o16_end) = push_vex_rip(&mut code16, 1, 1, 0, 0, 0xEB, 0, 0);
    code16.extend_from_slice(&[0xC5, 0xFA, 0x7F, 0x06]); // vmovdqu [rsi], xmm0
    code16.push(0xC3);
    let clen16 = code16.len();
    while code16.len() % 16 != 0 {
        code16.push(0xCC);
    }
    let a16_off = code16.len();
    code16.extend_from_slice(&m_and16);
    let o16_off = code16.len();
    code16.extend_from_slice(&m_or16);
    patch_rip_disp32(&mut code16, a16_end, a16_off);
    patch_rip_disp32(&mut code16, o16_end, o16_off);

    let eq16 = mk_pool_eq(&[(0, RDI), (1, RSI)], clen16, code16.len() - clen16);
    btv(&f16, &eq16, &code16, false);
    assert_pool_flips_sat(&f16, &eq16, &code16, a16_off, &[(0, 0x02), (9, 0x02)]);
    assert_pool_flips_sat(&f16, &eq16, &code16, o16_off, &[(0, 0x01), (11, 0x80)]);
}

#[test]
fn z3_rejects_disallowed_rip_const_vex_opcodes_fail_closed() {
    let mask = [0u8; 32];
    let f = build_byte_mask_ir("rip_reject", 32, &mask, None, None);
    for (map, pp, l, w, opc, vvvv) in [
        (1u8, 1u8, 1u8, 0u8, 0xEFu8, 0u8), // vpxor [rip+disp32]
        (1, 1, 1, 0, 0xDF, 0),             // vpandn [rip+disp32]
        (1, 1, 1, 1, 0xEB, 0),             // vpor with VEX.W=1
        (1, 1, 1, 1, 0xDB, 0),             // vpand with VEX.W=1
        (2, 1, 1, 0, 0x58, 1),             // vpbroadcastd with vvvv != 0
    ] {
        let mut bad = Vec::new();
        bad.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]);
        let (_, end) = push_vex_rip(&mut bad, map, pp, l, w, opc, 0, vvvv);
        bad.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x06, 0xC3]);
        let clen = bad.len();
        while bad.len() % 32 != 0 {
            bad.push(0xCC);
        }
        let poff = bad.len();
        bad.extend_from_slice(&mask);
        patch_rip_disp32(&mut bad, end, poff);
        let eq = mk_pool_eq(&[(0, RDI), (1, RSI)], clen, bad.len() - clen);
        let err = verify_emitted_kernel_bytes(&f, &eq, &bad, None, 15_000).unwrap_err();
        assert!(
            matches!(err, TvError::UnsupportedIr(_)),
            "expected UnsupportedIr for map={map} pp={pp} w={w} opc={opc:#x} vvvv={vvvv}, got {err:?}"
        );
    }
}

#[test]
fn z3_qf_bv_rejects_scalar_f32_vex_and_tcb_check_lowering_rejects_forged_encodings() {
    // 1. QF_BV must reject pp=2 scalar f32 VEX instructions and scalar f32 FMA with "requires QF_FP".
    let d_f32 = F32.natural_domain();
    let f_add = mk_fn(
        "f32_add",
        &[("a", F32, d_f32), ("b", F32, d_f32)],
        F32,
        |b, p| b.op(F32, Op::Add(p[0], p[1])),
    );
    let (_, _, add_obj) = opt_sel(&f_add);
    let rep_add =
        verify_emitted_kernel_bytes(&f_add, &add_obj.witness, &add_obj.code_bytes, None, 15_000)
            .expect("scalar f32 add TV must succeed under ElemTy::F32");
    assert_eq!(rep_add.verdict, TvVerdict::ProvenEquivalent);
    let mut bad_add = add_obj.code_bytes.clone();
    let add_opc_pos = bad_add
        .iter()
        .position(|&b| b == 0x58)
        .expect("vaddss opcode 0x58");
    bad_add[add_opc_pos] = 0x5C;
    let bad_rep = verify_emitted_kernel_bytes(&f_add, &add_obj.witness, &bad_add, None, 15_000)
        .expect("mutated scalar f32 add TV must succeed");
    assert!(
        matches!(bad_rep.verdict, TvVerdict::Counterexample(_)),
        "expected SAT Counterexample on 1-byte vaddss->vsubss mutation, got {:?}",
        bad_rep.verdict
    );
    let decoded_add = decode_x86_stream(&add_obj.code_bytes)
        .expect("decode_x86_stream must decode scalar f32 add VEX bytes");
    assert!(!decoded_add.is_empty());

    // 2. Baseline valid scalar f32 add and fma pass TCB check_lowering, and decode_x86_stream decodes scalar FMA bytes.
    let add_mod = RvsdgModule::single(opt_sel(&f_add).0.optimized.func);
    let (_, _, add_comp) = opt_sel(&f_add);
    assert!(check_lowering(&add_mod, &add_comp.witness).is_ok());

    let f_fma = mk_fn(
        "f32_fma",
        &[("a", F32, d_f32), ("b", F32, d_f32), ("c", F32, d_f32)],
        F32,
        |b, p| b.op(F32, Op::Fma(p[0], p[1], p[2])),
    );
    let (fma_opt, _, fma_comp) = opt_sel(&f_fma);
    let decoded_fma = decode_x86_stream(&fma_comp.code_bytes)
        .expect("decode_x86_stream must decode scalar f32 FMA VEX bytes");
    assert!(!decoded_fma.is_empty());
    let fma_mod = RvsdgModule::single(fma_opt.optimized.func);
    assert!(check_lowering(&fma_mod, &fma_comp.witness).is_ok());

    // 3. TCB negative knockouts on forged Scalar32 ALU encodings:
    //    0xFE (vpaddd alias), map=2 broadcast alias, pp in {0, 1, 3}, l=1, w=1.
    let replace_alu_vex = |wit: &zero::ir::EquivWitness, map: u8, pp: u8, l: u8, w: u8, opc: u8| {
        let mut w_bad = wit.clone();
        let blk = &mut w_bad.blocks[0];
        let mut off = 0usize;
        let mut target_idx = None;
        let mut target_span = (0usize, 0usize);
        let mut reg = 0u8;
        let mut vvvv = 0u8;
        let mut rm = 0u8;
        for (i, ins) in blk.instrs.iter().enumerate() {
            let len = usize::from(ins.byte_len);
            if let MachineOp::Alu { dst, lhs, rhs, .. } = ins.op {
                target_idx = Some(i);
                target_span = (off, off + len);
                reg = dst.index;
                vvvv = lhs.index;
                rm = match rhs {
                    MachineOperand::Reg(r) => r.index,
                    _ => 0,
                };
                break;
            }
            off += len;
        }
        let idx = target_idx.expect("Alu instr in witness");
        let (s, e) = target_span;
        let mut repl = Vec::new();
        push_v3(&mut repl, map, pp, l, w, vvvv, opc, reg, rm, None);
        let delta = repl.len() as isize - (e - s) as isize;
        let mut new_bytes = Vec::new();
        new_bytes.extend_from_slice(&w_bad.bytes[..w_bad.layout.code_offset + s]);
        new_bytes.extend_from_slice(&repl);
        new_bytes.extend_from_slice(&w_bad.bytes[w_bad.layout.code_offset + e..]);
        blk.instrs[idx].byte_len = repl.len() as u8;
        blk.byte_len = (blk.byte_len as isize + delta) as usize;
        w_bad.layout.code_len = (w_bad.layout.code_len as isize + delta) as usize;
        w_bad.bytes = new_bytes;
        w_bad
    };

    for (tag, map, pp, l, w, opc) in [
        ("vex_0xfe", 1u8, 1u8, 0u8, 0u8, 0xFEu8),
        ("map2_bcast", 2, 1, 0, 0, 0x58),
        ("pp0", 1, 0, 0, 0, 0x58),
        ("pp1", 1, 1, 0, 0, 0x58),
        ("pp3", 1, 3, 0, 0, 0x58),
        ("l1", 1, 2, 1, 0, 0x58),
        ("w1", 1, 2, 0, 1, 0x58),
    ] {
        let forged = replace_alu_vex(&add_comp.witness, map, pp, l, w, opc);
        assert!(
            check_lowering(&add_mod, &forged).is_err(),
            "{tag}: check_lowering must reject forged Scalar32 VEX encoding"
        );
    }

    // 4. TCB negative knockout: VEX 0xB8 (vfmadd231ps) on Scalar32 SimdFma must be rejected.
    let mut fma_forged = fma_comp.witness.clone();
    let fma_blk = &fma_forged.blocks[0];
    let mut off = fma_forged.layout.code_offset;
    let mut patched = false;
    for ins in &fma_blk.instrs {
        let len = usize::from(ins.byte_len);
        if matches!(ins.op, MachineOp::SimdFma { .. }) {
            let slice = &mut fma_forged.bytes[off..off + len];
            for b in slice.iter_mut() {
                if matches!(*b, 0x99 | 0xA9 | 0xB9) {
                    *b = 0xB8;
                    patched = true;
                    break;
                }
            }
            break;
        }
        off += len;
    }
    assert!(patched, "expected scalar f32 FMA opcode byte in witness");
    assert!(
        check_lowering(&fma_mod, &fma_forged).is_err(),
        "check_lowering must reject packed VEX 0xB8 on Scalar32 SimdFma"
    );
}
