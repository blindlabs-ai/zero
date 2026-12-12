#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use zero::asm::isle::monoid_avx2::classify_monoid_avx2_summary;
use zero::asm::{
    CompiledX86, EM_X86_64, ElfSymbol, emit_elf64_object, emit_vex_alu_mem, verify_elf64_object,
};
use zero::fe::parse_rust_module;
use zero::ir::{BinaryFormat, CmpKind, Function, MachineOp, Op, PhysReg, RegMap, ValueDomain};
use zero::opt::monoid_vec::{
    VecAlgebraKind, classify_monoid_theta, classify_vec_algebra, diagnose_monoid_eligibility,
};
use zero::tv::bisim::ops::mem_buf::{BisimState, PtrRegion};
use zero::tv::bisim::ops::step_smt::exec_step_bytes;
use zero::tv::fuzz_rvsdg::LiveExecPath;
use zero::tv::monoid_fuzz::compute_unverified_zero_support;
use zero::tv::monoid_fuzz::r#gen::{build_assoc_fold, build_byte_pred_scan};
use zero::tv::monoid_fuzz::gen_lut_ring::{build_lut16_stride1, build_masked_ring};
use zero::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_u64, bveq, bvlshr, bvne, bvshl, bvsub, bvule, bvult,
    extract, smt_ite, smt_or,
};
use zero::tv::x86_decode::{DecodedMem, VecAluKind, decode_vex_alu_insn, decode_x86_stream};
use zero::tv::{run_monoid_fuzz_tv, vec_algebra_kind_tag, verify_compiled_monoid_online_elf};

use super::helpers::{
    IrB, PROF, RO, RW, U8, U16, U32, U64, blk_w, btv_ms, exec_spec, hex, mi, mk_eq, mk_fn, mk_rm,
    mut_sat, online_kill, opt_sel, theta_loop,
};
use super::rng::splitmix64;

const UTF8_SRC: &str = "/// @domain n: 0..=4096\npub fn nostd_utf8_ascii_scan(bytes: &[u8], n: usize) -> u8 { let mut i = 0usize; let mut or_acc = 0u8; while i < n && i < bytes.len() { or_acc |= bytes[i]; i += 1usize; } if (or_acc & 128u8) == 0u8 { 1u8 } else { 0u8 } }";
const HRED: &str = "C5F970D14EC5F1FED2C5F970DA01C5E9FED3C5F97ED001C2";

#[test]
fn law1_monoid_fuzz_campaign_and_support_locks() {
    for seed in [0xA11C_E5EE_D000_0001_u64, 0x5EED_0030_5AFE_0001_u64] {
        let r = run_monoid_fuzz_tv(seed, 40, 4000);
        assert_eq!(r.generated, 40);
        assert!((0.25..=1.0).contains(&r.p_sup_monoid_avx2) && !r.unverified_zero_support);
        assert!(r.class_counts.all_nonzero() && r.monoid_compiled > 0);
        assert_eq!(r.online_elf_bisim_unsat, r.monoid_compiled);
        assert!(r.mutation_attempts >= 20 && r.mutation_kill_count == r.mutation_attempts);
        assert_eq!((r.opt_asm_commutator_defects, r.sound_outliers), (0, 0));
        assert_eq!(
            (r.exec_parity_ok, r.tcb_verified),
            (r.compiled_ok, r.compiled_ok)
        );
    }
}

#[test]
fn law2_negative_knockouts_symbolic_sib_and_zero_support_banner() {
    let mut b = SmtBuilder::new();
    let in_b: Vec<_> = (0..32)
        .map(|i| b.declare_bv(&format!("b_{i}"), 8))
        .collect();
    let mut st = BisimState::new(&mut b, in_b, 0, Vec::new());
    st.ptrs[7] = Some(PtrRegion::InBuf(0));
    assert_eq!(st.conc_regs[6], None);
    let res = exec_step_bytes(&mut b, &mut st, &hex("C5FE6F0477"));
    assert!(matches!(res, Err(TvError::UnsupportedIr(ref m)) if m.contains("symbolic SIB")));
    for (p, a, c, d, exp) in [
        (0.04, 1, 1, 1, true),
        (0.50, 0, 1, 1, true),
        (0.50, 1, 0, 1, true),
        (0.50, 1, 1, 0, true),
        (0.05, 1, 1, 1, false),
    ] {
        assert_eq!(compute_unverified_zero_support(p, a, c, d), exp);
    }
}

#[test]
fn law3_bidirectional_opt_asm_commutator_some_and_none() {
    for f in [
        build_assoc_fold("af_or", U8, U8, 0, false, 0, 0),
        build_assoc_fold("af_u16", U16, U32, 0, false, 3, 0),
        build_byte_pred_scan("bps", false, false),
        build_lut16_stride1("lut16"),
        build_masked_ring("ring", false),
    ] {
        let o = diagnose_monoid_eligibility(&f).unwrap();
        let a = classify_monoid_avx2_summary(&f).unwrap();
        let ot = (
            o.kind_tag,
            o.epilogue_tag,
            o.iv_stride,
            o.slice_count,
            o.branchless_inner,
        );
        let at = (
            a.kind_tag,
            a.epilogue_tag,
            a.iv_stride,
            a.slice_count,
            a.branchless_inner,
        );
        assert_eq!(ot, at);
    }
    for f in [
        build_assoc_fold("bad_sub", U8, U64, 0, false, 5, 0),
        build_assoc_fold("bad_sub_u16", U16, U64, 0, false, 5, 0),
    ] {
        assert!(
            diagnose_monoid_eligibility(&f).is_err() && classify_monoid_avx2_summary(&f).is_none()
        );
        let (_, _, comp) = opt_sel(&f);
        assert!(matches!(
            verify_compiled_monoid_online_elf(&f, &comp, None, 2000),
            Err(TvError::UnsupportedIr(_))
        ));
    }
    let u32_f = build_assoc_fold("u32_fused_add", U32, U32, 0, false, 3, 0);
    assert!(
        diagnose_monoid_eligibility(&u32_f).is_err()
            && classify_monoid_avx2_summary(&u32_f).is_none()
    );
    let (_, _, comp) = opt_sel(&u32_f);
    let rep = verify_compiled_monoid_online_elf(&u32_f, &comp, None, 2000).unwrap();
    assert_eq!(
        (rep.verdict, rep.kind_tag.as_str()),
        (TvVerdict::ProvenEquivalent, "FusedMapFold(Add,e32->a32,m0)")
    );
}

#[test]
fn law4_all_four_drawers_live_online_bisim_and_1byte_vex_mutation_kills() {
    let exe = LiveExecPath::new();
    let u16_b = |m: u16, a: u16| -> Vec<u8> {
        (0..128u16)
            .flat_map(|k| (k * m + a).to_le_bytes())
            .collect()
    };
    let mut bps = vec![0x10u8; 128];
    bps[13] = 0x41;
    let lut_in: Vec<u8> = (0..128u8)
        .map(|k| k.wrapping_mul(17).wrapping_add(5))
        .collect();
    for (f, bufs, args) in [
        (
            build_assoc_fold("d0_af", U16, U32, 0, false, 3, 0),
            vec![u16_b(1, 7)],
            vec![128i64],
        ),
        (
            build_byte_pred_scan("d1_bps", false, false),
            vec![bps],
            vec![128, 0x41],
        ),
        (
            build_lut16_stride1("d2_lut"),
            vec![lut_in, vec![0u8; 256]],
            vec![128],
        ),
        (
            build_masked_ring("d3_ring", false),
            vec![u16_b(13, 5), u16_b(7, 9)],
            vec![128, 0, 63],
        ),
    ] {
        let (_, low, comp) = opt_sel(&f);
        online_kill(&f, &low, &comp, &exe, &exec_spec(bufs, args), None, 4000);
    }
}

#[test]
fn law1_decode_insn_roundtrip_emit_vex_alu_mem_r12_r13() {
    use VecAluKind::*;
    let ops = [
        (0xEB, Or, 64),
        (0xEF, Xor, 64),
        (0xDB, And, 64),
        (0xFE, Add, 32),
        (0x74, CmpEq, 8),
    ];
    let addrs = [
        (7, None, 0, true),
        (7, Some(0), 64, true),
        (4, None, 32, true),
        (5, None, 0, true),
        (12, None, 0, false),
        (7, Some(12), 64, false),
        (13, None, 0, false),
        (13, Some(12), 0, false),
        (8, Some(9), 256, false),
        (6, Some(10), -32, false),
    ];
    for (opc, kind, lb) in ops {
        for l256 in [false, true] {
            for (base, idx, disp, v2) in addrs {
                let (dst, vvvv) = if v2 { (2, 3) } else { (10, 11) };
                let mut bs = Vec::new();
                emit_vex_alu_mem(&mut bs, opc, dst, vvvv, base, idx, disp, l256);
                let d = decode_vex_alu_insn(&bs).unwrap();
                let got = (d.len, d.kind, d.dst, d.lhs, d.lane_bits, d.l, d.rm_reg);
                assert_eq!(got, (bs.len(), kind, dst, vvvv, lb, u8::from(l256), None));
                let em = Some(DecodedMem {
                    base: Some(base),
                    index: idx.map(|i| (i, 1)),
                    disp,
                });
                assert_eq!(d.rm_mem, em);
                let st = decode_x86_stream(&bs).unwrap();
                assert_eq!((st.len(), st[0].len, st[0].evex), (1, bs.len(), None));
                assert!(decode_vex_alu_insn(&bs[..bs.len() - 1]).is_err());
            }
        }
    }
}

#[test]
fn law2_online_elf_qf_bv_bisim_unsat_and_100pct_vex_mutation_kills_u8_bit_ops() {
    let exe = LiveExecPath::new();
    let utf8_fe = parse_rust_module(UTF8_SRC).unwrap().functions[0].clone();
    let (mut ob, mut ab, mut xb) = (vec![0x01u8; 288], vec![0xFFu8; 288], vec![0u8; 288]);
    (ob[96], ob[224], ob[97], ob[225]) = (0x81, 0x81, 0x24, 0x24);
    (ab[96], ab[224], xb[96], xb[224]) = (0x5A, 0x5A, 0x33, 0x33);
    let xdp: Vec<u8> = (0..128u16).flat_map(|k| (k + 7).to_le_bytes()).collect();
    let bufs = [&ob, &ab, &xb, &xdp];
    let chk1 = |f: Function, bi: usize, n: i64, opc: (u8, u8)| {
        let (opt, low, comp) = opt_sel(&f);
        let bfn = if classify_monoid_theta(&opt.optimized.func).is_some() {
            &opt.optimized.func
        } else {
            &f
        };
        online_kill(
            bfn,
            &low,
            &comp,
            &exe,
            &exec_spec(vec![bufs[bi].clone()], vec![n]),
            Some(opc),
            8000,
        );
    };
    chk1(utf8_fe, 0, 288, (0xEB, 0xEF));
    let rows = [
        ("u8_or_hbf", U8, U8, 0, false, 0, 1, 0, 288, (0xEB, 0xEF)),
        ("u8_or_hbt", U8, U8, 0, true, 0, 1, 0, 288, (0xEB, 0xEF)),
        ("u8_or_f", U8, U8, 0, false, 0, 0, 0, 288, (0xEB, 0xEF)),
        ("u8_or_t", U8, U8, 0, true, 0, 0, 0, 288, (0xEB, 0xEF)),
        ("u8_and_f", U8, U8, 0xFF, false, 1, 0, 1, 288, (0xDB, 0xEF)),
        ("u8_and_t", U8, U8, 0xFF, true, 1, 0, 1, 288, (0xDB, 0xEF)),
        ("u8_xor_f", U8, U8, 0, false, 2, 0, 2, 288, (0xEF, 0xEB)),
        ("u8_xor_t", U8, U8, 0, true, 2, 0, 2, 288, (0xEF, 0xEB)),
        ("xdp_zr", U16, U32, 0, false, 3, 0, 3, 128, (0xFE, 0xFA)),
    ];
    for (nm, et, at, init, rev, op, hb, bi, n, opc) in rows {
        chk1(build_assoc_fold(nm, et, at, init, rev, op, hb), bi, n, opc);
    }
}

fn et_rel(
    f: &Function,
    setup: &[u8],
    vc: &[u8],
    hred: &[u8],
    bufs: &[(u8, u8)],
    accs: &[(usize, u8)],
) -> CompiledX86 {
    let plan = classify_vec_algebra(f).unwrap();
    let tba = &f.regions[plan.theta_body].arguments;
    let asg: Vec<_> = accs.iter().map(|&(s, r)| (tba[s], r)).collect();
    let rm = mk_rm(PROF, &asg, bufs);
    let mut code = setup.to_vec();
    let vo = code.len();
    code.extend_from_slice(vc);
    let ho = code.len();
    code.extend_from_slice(hred);
    let bc = MachineOp::SimdBroadcastConst {
        dst: PhysReg::vec(0),
        lanes: 4,
    };
    let nm = MachineOp::NopMarker;
    let mut bs = vec![
        blk_w(
            0,
            f.root_region,
            0,
            setup.len(),
            vec![mi(bc, None, setup.len() as u8)],
        ),
        blk_w(
            1,
            plan.theta_body,
            vo,
            vc.len(),
            vec![mi(nm.clone(), None, vc.len() as u8)],
        ),
    ];
    if !hred.is_empty() {
        bs.push(blk_w(
            2,
            f.root_region,
            ho,
            hred.len(),
            vec![mi(nm, None, hred.len() as u8)],
        ));
    }
    let syms = vec![ElfSymbol {
        name: f.name.clone(),
        offset: 0,
        size: code.len() as u64,
    }];
    let elf_bytes = emit_elf64_object(EM_X86_64, &code, &syms, &[]).unwrap();
    verify_elf64_object(&elf_bytes).unwrap();
    let witness = mk_eq(PROF, rm, bs, BinaryFormat::Elf64Rel, code.clone());
    CompiledX86 {
        kernel_sym: f.name.clone(),
        code_bytes: code,
        elf_bytes,
        witness,
        direct_insns: 1,
        uses_avx512: false,
    }
}

fn push_ext1(out: &mut Vec<u8>, lane: u8) {
    if lane == 0 {
        out.extend_from_slice(&[0xC5, 0xF9, 0x7E, 0xC8]);
    } else {
        out.extend_from_slice(&[0xC5, 0xF9, 0x70, 0xD1, lane, 0xC5, 0xF9, 0x7E, 0xD0]);
    }
}

fn fused_xor(name: &str, imm: u32) -> (Function, CompiledX86) {
    let f = theta_loop(name, &[("in", RO, U32)], &[(U32, 0)], U32, 2, |c| {
        let (ld, a0) = (c.ld_u(0, U32), c.accs[0]);
        let mut b = IrB(&mut c.f, c.body);
        let cx = b.ci(U32, i64::from(imm));
        let mp = b.op(U32, Op::BitXor(ld, cx));
        (c.mem, vec![b.op(U32, Op::Add(a0, mp))])
    });
    let mut su = vec![0xB8];
    su.extend_from_slice(&imm.to_le_bytes());
    su.extend_from_slice(&hex("C5F96EC0C5F970C000"));
    let c = et_rel(
        &f,
        &su,
        &hex("C5FA6F0C0FC5F1EFC8"),
        &hex(HRED),
        &[(0, 4)],
        &[(2, 2)],
    );
    (f, c)
}

#[test]
fn law1_and_law2_online_elf_bisim_all_vec_algebra_kinds_and_100pct_vex_kills() {
    let mut vars = BTreeSet::new();
    let (mut att, mut kil) = (0usize, 0usize);
    let mut chk = |tag: &'static str, f: &Function, c: &CompiledX86| {
        let r = verify_compiled_monoid_online_elf(f, c, None, 8000).expect(tag);
        assert_eq!(r.verdict, TvVerdict::ProvenEquivalent);
        vars.insert(tag);
        att += 1;
        mut_sat(f, c, None, 8000);
        kil += 1;
    };
    let (z0, la, hr) = (hex("C5F9EFC0"), hex("C5FA6F0C0FC5F9FEC9"), hex(HRED));
    let f_leg = build_assoc_fold("v032_leg_u16", U16, U32, 0, false, 3, 0);
    chk("LegacyMonoid", &f_leg, &opt_sel(&f_leg).2);
    let f_pop = theta_loop(
        "v032_pop",
        &[("a", RO, U64), ("b", RO, U64)],
        &[(U64, 0)],
        U64,
        2,
        |c| {
            let (l0, l1, a0) = (c.ld_u(0, U64), c.ld_u(1, U64), c.accs[0]);
            let mut b = IrB(&mut c.f, c.body);
            let x = b.op(U64, Op::BitXor(l0, l1));
            let p = b.op(U64, Op::Popcnt(x));
            (c.mem, vec![b.op(U64, Op::Add(a0, p))])
        },
    );
    let pp = classify_vec_algebra(&f_pop).unwrap();
    assert!(matches!(
        pp.kind,
        VecAlgebraKind::PopcountBitmap {
            elem_bits: 64,
            acc_bits: 64,
            slice_count: 2
        }
    ));
    assert!(!vec_algebra_kind_tag(&pp.kind).is_empty());
    let pv = hex("C5FA6F0C0FC5F1EF0C0E");
    let ph = hex("C4E1F97EC8F3480FB8C04801C2C5F970D14EC4E1F97ED0F3480FB8C04801C2");
    chk(
        "PopcountBitmap",
        &f_pop,
        &et_rel(&f_pop, &z0, &pv, &ph, &[(0, 4), (1, 3)], &[(2, 2)]),
    );
    let (f_fmf, c_fmf) = fused_xor("v032_fmf_xor", 0x5A5A_1234);
    assert!(matches!(
        classify_vec_algebra(&f_fmf).unwrap().kind,
        VecAlgebraKind::FusedMapFold { .. }
    ));
    chk("FusedMapFold", &f_fmf, &c_fmf);
    let f_amx = theta_loop(
        "v032_amx",
        &[("in", RO, U32)],
        &[(U32, 0), (U64, 0)],
        U64,
        3,
        |c| {
            let (cd, a0, a1, i) = (c.ld_u(0, U32), c.accs[0], c.accs[1], c.i);
            let mut b = IrB(&mut c.f, c.body);
            let gt = b.cmp(CmpKind::Ugt, cd, a0);
            let (nv, ni) = (b.sel(U32, gt, cd, a0), b.sel(U64, gt, i, a1));
            (c.mem, vec![nv, ni])
        },
    );
    assert!(matches!(
        classify_vec_algebra(&f_amx).unwrap().kind,
        VecAlgebraKind::ArgMax {
            elem_bits: 32,
            idx_bits: 64,
            is_min: false,
            signed: false
        }
    ));
    let mut amx_h = Vec::new();
    for k in 0u8..4 {
        push_ext1(&mut amx_h, k);
        amx_h.extend_from_slice(&[
            0x39, 0xC2, 0x0F, 0x42, 0xD0, 0x41, 0xB9, k, 0, 0, 0, 0x4D, 0x0F, 0x42, 0xC1,
        ]);
    }
    chk(
        "ArgMax",
        &f_amx,
        &et_rel(&f_amx, &z0, &la, &amx_h, &[(0, 4)], &[(2, 2), (3, 5)]),
    );
    let f_ps = theta_loop(
        "v032_ps",
        &[("in", RO, U32), ("out", RW, U32)],
        &[(U32, 0)],
        U32,
        2,
        |c| {
            let (ld, a0, m, i) = (c.ld_u(0, U32), c.accs[0], c.mem, c.i);
            let mut b = IrB(&mut c.f, c.body);
            let na = b.op(U32, Op::Add(a0, ld));
            (b.st(m, 1, i, na), vec![na])
        },
    );
    assert!(matches!(
        classify_vec_algebra(&f_ps).unwrap().kind,
        VecAlgebraKind::PrefixScan {
            elem_bits: 32,
            acc_bits: 32,
            inclusive: true,
            ..
        }
    ));
    let mut ps_h = Vec::new();
    for k in 0u8..4 {
        push_ext1(&mut ps_h, k);
        ps_h.extend_from_slice(&[0x01, 0xC2, 0x89, 0x54, 0x0E, k * 4]);
    }
    chk(
        "PrefixScan",
        &f_ps,
        &et_rel(&f_ps, &z0, &la, &ps_h, &[(0, 4), (1, 3)], &[(2, 2)]),
    );
    let f_two = theta_loop(
        "v032_two",
        &[("in", RO, U32)],
        &[(U32, 0), (U32, 0)],
        U32,
        2,
        |c| {
            let (ld, a0, a1) = (c.ld_u(0, U32), c.accs[0], c.accs[1]);
            let mut b = IrB(&mut c.f, c.body);
            (
                c.mem,
                vec![b.op(U32, Op::Add(a0, ld)), b.op(U32, Op::BitXor(a1, ld))],
            )
        },
    );
    assert!(matches!(
        classify_vec_algebra(&f_two).unwrap().kind,
        VecAlgebraKind::TwoAccFold { .. }
    ));
    let mut two_h = Vec::new();
    for k in 0u8..4 {
        push_ext1(&mut two_h, k);
        two_h.extend_from_slice(&[0x01, 0xC2, 0x41, 0x31, 0xC0]);
    }
    chk(
        "TwoAccFold",
        &f_two,
        &et_rel(&f_two, &z0, &la, &two_h, &[(0, 4)], &[(2, 2), (3, 5)]),
    );
    let f_cs = theta_loop("v032_cs", &[("in", RO, U32)], &[(U32, 0)], U32, 2, |c| {
        let (ld, a0) = (c.ld_u(0, U32), c.accs[0]);
        let mut b = IrB(&mut c.f, c.body);
        let (csh, cz, cm) = (b.ci(U32, 3), b.ci(U32, 0), b.ci(U32, 0x7FFF_FFFF));
        let shr = b.op(U32, Op::Ushr(ld, csh));
        let sl = b.op(U32, Op::Shl(shr, csh));
        let eq0 = b.cmp(CmpKind::Eq, ld, cz);
        let sel = b.sel(U32, eq0, cm, sl);
        (c.mem, vec![b.op(U32, Op::Add(a0, sel))])
    });
    let cs_s = hex("C5F9EFC0B8FFFFFF7FC5F96ED8C5F970DB00");
    let cs_v = hex("C5FA6F0C0FC5F176D0C5F172D103C5F172F103C4E3714CCB20");
    chk(
        "FusedMapFold",
        &f_cs,
        &et_rel(&f_cs, &cs_s, &cs_v, &hr, &[(0, 4)], &[(2, 2)]),
    );
    assert_eq!((vars.len(), kil), (6, att));
}

#[test]
fn law3_shr_sbb_cmovc_and_vex_cmp_shift_qfbv_roundtrips() {
    let top = ValueDomain::top();
    let mk_shr = |name, is_sbb: bool| {
        mk_fn(name, &[("x", U64, top), ("y", U64, top)], U64, |b, p| {
            let c1 = b.ci(U64, 1);
            let sh = b.op(U64, Op::Ushr(p[0], c1));
            let b0 = b.op(U64, Op::BitAnd(p[0], c1));
            if is_sbb {
                let d1 = b.op(U64, Op::Sub(sh, p[1]));
                b.op(U64, Op::Sub(d1, b0))
            } else {
                let cf = b.cmp(CmpKind::Eq, b0, c1);
                b.sel(U64, cf, p[1], sh)
            }
        })
    };
    let cmov = hex("4889F848D1E8480F42C6C3");
    let eq = mk_eq(
        PROF,
        RegMap::default(),
        Vec::new(),
        BinaryFormat::Elf64Rel,
        cmov.clone(),
    );
    let fc = mk_shr("shr_cmovc", false);
    btv_ms(&fc, &eq, &cmov, 4000, false);
    let mut bc = cmov;
    bc[8] = 0x43;
    btv_ms(&fc, &eq, &bc, 4000, true);
    let sbb = hex("4889F848D1E84819F0C3");
    let fs = mk_shr("shr_sbb", true);
    btv_ms(&fs, &eq, &sbb, 4000, false);
    let mut bs = sbb;
    bs[7] = 0x29;
    btv_ms(&fs, &eq, &bs, 4000, true);
    let mut b1 = SmtBuilder::new();
    let ib: Vec<_> = (0..32)
        .map(|i| b1.declare_bv(&format!("ib_{i}"), 8))
        .collect();
    let mut st = BisimState::new(&mut b1, ib, 0, Vec::new());
    let xs = b1.declare_bv("x", 64);
    let ys = b1.declare_bv("y", 64);
    let alts = b1.declare_bv("alt", 64);
    (st.regs[0], st.regs[1], st.regs[2]) = (xs.clone(), ys.clone(), alts.clone());
    exec_step_bytes(&mut b1, &mut st, &hex("48D1E84819C8480F42C2")).unwrap();
    let xsh = bvlshr(&xs, &bv_u64(1, 64));
    let bin = bveq(&extract(0, 0, &xs), "#b1");
    let cf = smt_ite(&bin, &bvule(&xsh, &ys), &bvult(&xsh, &ys));
    let sv = bvsub(
        &bvsub(&xsh, &ys),
        &smt_ite(&bin, &bv_u64(1, 64), &bv_u64(0, 64)),
    );
    b1.assert(&bvne(&st.regs[0], &smt_ite(&cf, &alts, &sv)));
    assert_eq!(
        b1.check_sat_with_z3(None, 4000).unwrap(),
        TvVerdict::ProvenEquivalent
    );
    let mut b2 = SmtBuilder::new();
    let vb: Vec<_> = (0..32)
        .map(|i| b2.declare_bv(&format!("vb_{i}"), 8))
        .collect();
    let mut vst = BisimState::new(&mut b2, vb, 0, Vec::new());
    let (y0, y1) = (b2.declare_bv("y0", 256), b2.declare_bv("y1", 256));
    (vst.ymms[0], vst.ymms[1]) = (y0.clone(), y1.clone());
    exec_step_bytes(&mut b2, &mut vst, &hex("C5F576D0C5ED72D205C5ED72F205")).unwrap();
    let diffs: Vec<_> = (0..8u16)
        .map(|l| {
            let (lo, hi) = (l * 32, l * 32 + 31);
            let eq = bveq(&extract(hi, lo, &y1), &extract(hi, lo, &y0));
            let cmp = smt_ite(&eq, &bv_u64(0xFFFF_FFFF, 32), &bv_u64(0, 32));
            let exp = bvshl(&bvlshr(&cmp, &bv_u64(5, 32)), &bv_u64(5, 32));
            bvne(&extract(hi, lo, &vst.ymms[2]), &exp)
        })
        .collect();
    b2.assert(&smt_or(&diffs));
    assert_eq!(
        b2.check_sat_with_z3(None, 4000).unwrap(),
        TvVerdict::ProvenEquivalent
    );
}

#[test]
fn law4_splitmix64_counterfactual_sensitivity_s1_ne_s2() {
    let (mut s1, mut s2) = (0x1234_5678_9ABC_DEF0_u64, 0x0FED_CBA9_8765_4321_u64);
    let c1 = (splitmix64(&mut s1) as u32) | 1;
    let mut c2 = (splitmix64(&mut s2) as u32) | 1;
    if c1 == c2 {
        c2 ^= 0x00FF_00FF;
    }
    let ((f1, comp1), (f2, comp2)) = (fused_xor("v032_s1", c1), fused_xor("v032_s2", c2));
    assert_eq!(
        verify_compiled_monoid_online_elf(&f1, &comp1, None, 8000)
            .unwrap()
            .verdict,
        TvVerdict::ProvenEquivalent
    );
    assert_eq!(
        verify_compiled_monoid_online_elf(&f2, &comp2, None, 8000)
            .unwrap()
            .verdict,
        TvVerdict::ProvenEquivalent
    );
    assert!(matches!(
        verify_compiled_monoid_online_elf(&f1, &comp2, None, 8000)
            .unwrap()
            .verdict,
        TvVerdict::Counterexample(_)
    ));
}
