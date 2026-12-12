#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::buf::dyn_buf;
use crate::exec::run_live_elf_exec;
use crate::helpers::{
    build_0d_lanes, bytes_u64, check_tcb, chk_l, cmp_x, empty_witness, exec_spec, ir, new_br,
    new_theta, read_i64, sel_x, wire_gamma, wire_theta,
};
use crate::rng::splitmix64;
use zero::asm::{SelectedClass, compile_aarch64_object, compile_x86_64_exec, select_function};
use zero::ir::{
    ArchProfile, BufAccess, CmpKind, DangerSignal, ElemTy, Function, Op, PhysReg, ReducedState,
    RegMap, RegionInvariant, RegionKind, SafetyWitness, ValueDomain,
};
use zero::opt::{analyze_function, batch_lift_0d_to_1d, optimize_function, prove_and_optimize};

#[derive(Clone, Copy)]
pub(crate) enum Kernel0d {
    SynthAffine,
    RansRefill,
    DayOfYear,
    Idct8,
    WtxMask(bool),
    BackwardDeque(bool),
    ByteCmp,
    Paeth,
    Zigzag,
}

pub(crate) fn build_0d(k: Kernel0d) -> Function {
    use ElemTy::{I32, I64, U8, U16, U32, U64};
    match k {
        Kernel0d::SynthAffine => {
            let d = ValueDomain::range(0, 65_535);
            let bs = [
                ("a", false, U32, 8, d),
                ("b", false, U32, 8, d),
                ("c", false, U32, 8, d),
                ("out", true, U32, 8, d),
            ];
            build_0d_lanes(
                "synth_affine_xor_shift_8",
                &bs,
                8,
                false,
                &[],
                |b, _| b.c(U32, 3),
                |b, &s3, m, _, i| {
                    let (a, bv, c) = (b.ld(U32, m, 0, i), b.ld(U32, m, 1, i), b.ld(U32, m, 2, i));
                    let sm = b.add(U32, b.xor(U32, a, bv), c);
                    b.st(m, 3, i, b.ushr(U32, sm, s3))
                },
            )
        }
        Kernel0d::RansRefill => {
            let mut f = Function::new("rans_refill_branchless");
            let nx = f.add_param("next", U32, ValueDomain::range(0, i128::from(u32::MAX)));
            let wd = f.add_param("word", U16, ValueDomain::range(0, 65_535));
            f.return_tys = vec![U32, U64];
            let r = f.root_region;
            let b = ir(&mut f, r);
            let (th, c16, c2, c0) = (b.c(U32, 32_768), b.c(U32, 16), b.c(U64, 2), b.c(U64, 0));
            let nd = b.cmp(CmpKind::Ult, nx, th);
            let rf = b.or(U32, b.shl(U32, nx, c16), b.cast(wd, U32, false));
            let (os, adv) = (b.sel(U32, nd, rf, nx), b.sel(U64, nd, c2, c0));
            b.res(vec![os, adv]);
            f
        }
        Kernel0d::DayOfYear => {
            let d = ValueDomain::range(0, i128::from(u64::MAX));
            let bs = [
                ("rest_num", false, U64, 8, d),
                ("out", true, U16, 8, ValueDomain::range(0, 511)),
            ];
            build_0d_lanes(
                "day_of_year_bits",
                &bs,
                8,
                false,
                &[],
                |b, _| (b.c(U64, 47), b.c(U64, 511)),
                |b, &(s47, m511), m, _, i| {
                    let mk = b.and(U64, b.ushr(U64, b.ld(U64, m, 0, i), s47), m511);
                    b.st(m, 1, i, b.cast(mk, U16, false))
                },
            )
        }
        Kernel0d::Idct8 => {
            let w = ValueDomain::range(-10_000_000_000_000, 10_000_000_000_000);
            let bs = [
                ("even", false, I64, 4, w),
                ("odd", false, I64, 4, w),
                ("out", true, I32, 8, I32.natural_domain()),
            ];
            build_0d_lanes(
                "idct8_1d_combine",
                &bs,
                4,
                false,
                &[],
                |b, _| (b.c(I64, i64::from(i32::MAX)), b.c(I64, i64::from(i32::MIN))),
                |b, &(hi, lo), mut m, lane, is| {
                    let id2 = b.c(U64, 7 - lane);
                    let (ev, od) = (b.ld(I64, m, 0, is), b.ld(I64, m, 1, is));
                    for (val, dst) in [(b.add(I64, ev, od), is), (b.sub(I64, ev, od), id2)] {
                        let s2 = b.p(I64, Op::Max(b.min(I64, val, hi), lo));
                        m = b.st(m, 2, dst, b.cast(s2, I32, true));
                    }
                    m
                },
            )
        }
        Kernel0d::WtxMask(fe) => {
            let nm = if fe {
                "wtx_mask_xor8_u32_fe"
            } else {
                "wtx_mask_xor8_u32"
            };
            let d = ValueDomain::range(0, i128::from(u32::MAX));
            let bs = [("src", false, U32, 8, d), ("out", true, U32, 8, d)];
            build_0d_lanes(
                nm,
                &bs,
                8,
                fe,
                &[("mask", U32, d)],
                |_, p| p[0],
                |b, &mk, m, _, i| b.st(m, 1, i, b.xor(U32, b.ld(U32, m, 0, i), mk)),
            )
        }
        Kernel0d::BackwardDeque(fe) => {
            let nm = if fe {
                "backward_deque_idx_fe"
            } else {
                "backward_deque_idx"
            };
            let d = ValueDomain::range(0, 1_000_000);
            let do_ = ValueDomain::range(0, i128::from(i64::MAX));
            let bs = [
                ("elem_idx", false, U64, 8, d),
                ("elem_idx_last", false, U64, 8, d),
                ("out", true, U64, 8, do_),
            ];
            build_0d_lanes(
                nm,
                &bs,
                8,
                fe,
                &[],
                |_, _| (),
                |b, (), m, _, i| {
                    let sub = b.sub(U64, b.ld(U64, m, 1, i), b.ld(U64, m, 0, i));
                    b.st(m, 2, i, b.p(U64, Op::MersenneRem { val: sub, k: 63 }))
                },
            )
        }
        Kernel0d::ByteCmp => {
            let d = ValueDomain::range(0, 255);
            let bs = [
                ("lhs", false, U8, 8, d),
                ("rhs", false, U8, 8, d),
                ("out", true, U8, 8, d),
            ];
            build_0d_lanes(
                "byte_cmp_ct",
                &bs,
                8,
                false,
                &[],
                |b, _| (b.c(U8, 1), b.c(U8, 0)),
                |b, &(c1, c0), m, _, i| {
                    let xr = b.xor(U8, b.ld(U8, m, 0, i), b.ld(U8, m, 1, i));
                    b.st(m, 2, i, b.sel(U8, b.cmp(CmpKind::Ult, xr, c1), c1, c0))
                },
            )
        }
        Kernel0d::Paeth => {
            let d = ValueDomain::range(0, 255);
            let bs = [
                ("w", false, I32, 8, d),
                ("n", false, I32, 8, d),
                ("nw", false, I32, 8, d),
                ("out", true, I32, 8, d),
            ];
            build_0d_lanes(
                "zcc_paeth_pred8",
                &bs,
                8,
                false,
                &[],
                |b, _| (b.c(I32, 1), b.c(I32, 31)),
                |b, &(c1, c31), m, _, i| {
                    let (w, n, nw) = (b.ld(I32, m, 0, i), b.ld(I32, m, 1, i), b.ld(I32, m, 2, i));
                    let (dn, dw) = (b.sub(I32, n, nw), b.sub(I32, w, nw));
                    let dc = b.add(I32, dw, dn);
                    let (pa, pb, pc) = (
                        b.p(I32, Op::Abs(dn)),
                        b.p(I32, Op::Abs(dw)),
                        b.p(I32, Op::Abs(dc)),
                    );
                    let lt = |x, y| b.shr(I32, b.sub(I32, b.sub(I32, x, y), c1), c31);
                    let (mab, mac, mbc) = (lt(pa, pb), lt(pa, pc), lt(pb, pc));
                    let nonw = b.xor(I32, nw, b.and(I32, b.xor(I32, n, nw), mbc));
                    let pred = b.xor(
                        I32,
                        nonw,
                        b.and(I32, b.xor(I32, w, nonw), b.and(I32, mab, mac)),
                    );
                    b.st(m, 3, i, pred)
                },
            )
        }
        Kernel0d::Zigzag => {
            let bs = [
                ("err", false, I32, 8, ValueDomain::range(-128, 127)),
                ("out", true, I32, 8, ValueDomain::range(0, 255)),
            ];
            build_0d_lanes(
                "zcc_zigzag_u8_8",
                &bs,
                8,
                false,
                &[],
                |b, _| (b.c(I32, 1), b.c(I32, 7), b.c(I32, 255)),
                |b, &(c1, c7, c255), m, _, i| {
                    let e = b.ld(I32, m, 0, i);
                    let xr = b.xor(I32, b.shl(I32, e, c1), b.shr(I32, e, c7));
                    b.st(m, 1, i, b.and(I32, xr, c255))
                },
            )
        }
    }
}

pub(crate) fn build_cyclic_slice_acc(unsigned_n: bool, use_rem: bool) -> (Function, SafetyWitness) {
    use ElemTy::{Bool, I64, MemToken as M, U64};
    let (nt, ck) = if unsigned_n {
        (U64, CmpKind::Ult)
    } else {
        (I64, CmpKind::Lt)
    };
    let mut f = Function::new("cyclic_slice_acc");
    let b0 = f.add_buf(dyn_buf(
        0,
        "xs",
        BufAccess::ReadOnly,
        I64,
        ValueDomain::range(-100_000, 100_000),
    ));
    let nmax = if unsigned_n {
        i128::from(u64::MAX)
    } else {
        i128::from(i64::MAX)
    };
    let np = f.add_param("n", nt, ValueDomain::range(0, nmax));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let (mem0, len, has_it) = {
        let b = ir(&mut f, r);
        let (m0, l, z) = (b.p(M, Op::MemInit), b.p(nt, Op::SliceLen(b0)), b.c(nt, 0));
        (m0, l, b.and(Bool, b.cmp(ck, z, np), b.cmp(ck, z, l)))
    };
    let (ebr, _) = new_br(&mut f, r, 0, &[M, nt, nt]);
    let ez = ir(&mut f, ebr).c(I64, 0);
    f.set_results(ebr, vec![ez]);
    let (lbr, la) = new_br(&mut f, r, 1, &[M, nt, nt]);
    let (lz, lnz, l1, l3) = {
        let b = ir(&mut f, lbr);
        (b.c(I64, 0), b.c(nt, 0), b.c(I64, 1), b.c(I64, 3))
    };
    let ttys = [nt, I64, M, nt, nt, I64, I64];
    let (body, ta) = new_theta(&mut f, lbr, &ttys);
    {
        let b = ir(&mut f, body);
        let idx = if use_rem {
            b.p(nt, Op::Rem(ta[0], ta[3]))
        } else {
            ta[0]
        };
        let xv = b.ld(I64, ta[2], b0, idx);
        let na = b.add(I64, ta[1], b.add(I64, b.mul(I64, xv, ta[6]), ta[5]));
        let ni = b.add(nt, ta[0], ta[5]);
        let cont = if use_rem {
            b.cmp(ck, ni, ta[4])
        } else {
            b.and(Bool, b.cmp(ck, ni, ta[4]), b.cmp(ck, ni, ta[3]))
        };
        b.res(vec![cont, ni, na, ta[2], ta[3], ta[4], ta[5], ta[6]]);
    }
    let th = wire_theta(
        &mut f,
        lbr,
        vec![lnz, lz, la[0], la[2], la[1], l1, l3],
        body,
        &ttys,
    );
    f.set_results(lbr, vec![th[1]]);
    let g = wire_gamma(
        &mut f,
        r,
        has_it,
        vec![mem0, np, len],
        vec![ebr, lbr],
        &[I64],
    );
    f.set_results(r, vec![g[0]]);
    let mk = |node, bi: Option<_>| {
        let mut s = ReducedState::top();
        if let Some(i) = bi {
            let _ = s.dbm.add_lower(i, 0);
            let _ = s.dbm.add_constraint(i, node, -1);
        }
        let _ = s.dbm.add_lower(node, 1);
        let _ = s.dbm.add_upper(node, i128::from(i64::MAX));
        let _ = s.dbm.add_constraint(node, len, 0);
        let _ = s.dbm.add_constraint(len, node, 0);
        assert!(s.dbm.close());
        for v in s.dbm.tracked_vars().to_vec() {
            s.reduce_node(v);
        }
        s
    };
    let (lbe, linv) = (mk(la[2], None), mk(ta[3], Some(ta[0])));
    let regions: BTreeMap<_, _> = f
        .regions
        .iter()
        .map(|rg| {
            let (e, li) = if rg.id == lbr {
                (lbe.clone(), None)
            } else if rg.id == body {
                (linv.clone(), Some(linv.clone()))
            } else {
                (ReducedState::top(), None)
            };
            let inv = RegionInvariant {
                region: rg.id,
                entry_state: e,
                exit_state: ReducedState::top(),
                loop_invariant: li,
            };
            (rg.id, inv)
        })
        .collect();
    let sw = SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: vec![],
    };
    (f, sw)
}

#[test]
fn law_w8_batch_lift_shapes_reject_1d_and_frontend_buf_params() {
    use Kernel0d as K;
    let ks = [
        K::SynthAffine,
        K::RansRefill,
        K::DayOfYear,
        K::Idct8,
        K::WtxMask(false),
        K::BackwardDeque(false),
        K::ByteCmp,
        K::Paeth,
        K::Zigzag,
    ];
    for k in ks {
        let f = build_0d(k);
        let lifted = batch_lift_0d_to_1d(&f).expect(&f.name);
        assert!(
            lifted
                .bufs
                .iter()
                .all(|b| b.lanes == 0 && b.static_len.is_none())
        );
        assert!(lifted.return_tys.is_empty());
        let fix = analyze_function(&lifted).expect("analyze");
        let _ = optimize_function(&lifted, &fix).expect("opt");
        let opt = prove_and_optimize(&lifted, ArchProfile::X86_64Avx2).expect("pao");
        assert_eq!(opt.reg_map.spills, 0, "{}", lifted.name);
        let has_mul = lifted.nodes.iter().any(|n| {
            matches!(n.op, Op::Mul(..))
                && matches!(lifted.regions[n.region].kind, RegionKind::ThetaBody { .. })
        });
        assert!(!has_mul, "{} has Mul in ThetaBody", lifted.name);
    }
    let mut f1d = Function::new("already_1d");
    f1d.add_buf(dyn_buf(
        0,
        "xs",
        BufAccess::ReadOnly,
        ElemTy::U64,
        ValueDomain::top(),
    ));
    assert!(batch_lift_0d_to_1d(&f1d).is_err());
    let nb = 3usize;
    let check_fe =
        |f0: Function, exp_p: &[&str], args: &[i64], bufs: Vec<Vec<i64>>, out_i: usize| {
            let lf = batch_lift_0d_to_1d(&f0).expect("lift fe");
            let names: Vec<_> = lf.params.iter().map(|p| p.name.as_str()).collect();
            assert_eq!(names, exp_p);
            assert!(lf.params.iter().all(|p| p.buf.is_none()));
            let opt = prove_and_optimize(&lf, ArchProfile::X86_64Avx2).expect("opt fe");
            assert_eq!(opt.reg_map.spills, 0);
            let mut l_args = args.to_vec();
            l_args.push(nb as i64);
            let (mut bl, mut bo) = (bufs.clone(), bufs.clone());
            lf.eval(&l_args, &mut bl).expect("eval lf");
            opt.optimized.func.eval(&l_args, &mut bo).expect("eval opt");
            assert_eq!(bl[out_i], bo[out_i]);
            for b in 0..nb {
                let mut s: Vec<Vec<i64>> =
                    bufs.iter().map(|v| v[b * 8..b * 8 + 8].to_vec()).collect();
                f0.eval(args, &mut s).expect("eval 0d");
                assert_eq!(&bl[out_i][b * 8..b * 8 + 8], &s[out_i][..]);
            }
        };
    let ei: Vec<i64> = (0..(nb * 8) as i64).map(|i| 10 + i * 3).collect();
    let el: Vec<i64> = (0..(nb * 8) as i64).map(|i| 100 + i * 7).collect();
    check_fe(
        build_0d(K::BackwardDeque(true)),
        &["n_batches"],
        &[],
        vec![ei, el, vec![0; nb * 8]],
        2,
    );
    let src: Vec<i64> = (0..(nb * 8) as i64).map(|i| i * 17 + 5).collect();
    check_fe(
        build_0d(K::WtxMask(true)),
        &["mask", "n_batches"],
        &[0x5A5A_1234],
        vec![src, vec![0; nb * 8]],
        1,
    );
}

#[test]
fn law_v043b_parmove_align_doy_paeth_and_cyclic_rem() {
    use ElemTy::{I64, U64};
    let arch = ArchProfile::X86_64Avx2;
    let mk_pm = |imm_c: bool, idem: bool| -> (Function, RegMap) {
        let mut f = Function::new("parallel_move_conflict_theta");
        let d = ValueDomain::range(-100, 100);
        let _ = (f.add_param("x0", I64, d), f.add_param("x1", I64, d));
        f.return_tys = vec![I64];
        let r = f.root_region;
        let (a0, a1) = (f.regions[r].arguments[0], f.regions[r].arguments[1]);
        let c7 = ir(&mut f, r).c(I64, 7);
        let (body, ba) = new_theta(&mut f, r, &[I64, I64]);
        let (cond, sum) = {
            let b = ir(&mut f, body);
            let (c, s) = (
                b.cmp(CmpKind::Lt, ba[0], b.c(I64, 0)),
                b.add(I64, ba[0], ba[1]),
            );
            b.res(vec![c, s, ba[1]]);
            (c, s)
        };
        let ins = if idem {
            vec![a0, a0]
        } else if imm_c {
            vec![a0, c7]
        } else {
            vec![a0, a1]
        };
        let th = wire_theta(&mut f, r, ins, body, &[I64, I64]);
        let out = ir(&mut f, r).add(I64, th[0], th[1]);
        f.set_results(r, vec![out]);
        let th_n = f
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Theta { .. }))
            .unwrap()
            .id;
        let mut map = RegMap {
            profile: arch,
            scratch_gpr: Some(PhysReg::gpr(7)),
            scratch_vec: Some(PhysReg::vec(15)),
            peak_gprs: 4,
            ..RegMap::default()
        };
        for (n, g) in [
            (a0, 0),
            (a1, 1),
            (ba[0], 0),
            (ba[1], 0),
            (cond, 2),
            (sum, 3),
            (th_n, 0),
            (th[0], 0),
            (th[1], 3),
            (out, 0),
        ] {
            map.assignments.insert(n, PhysReg::gpr(g));
        }
        (f, map)
    };
    for (imm_c, idem, ok) in [
        (false, false, false),
        (true, false, false),
        (false, true, true),
    ] {
        let (f, m) = mk_pm(imm_c, idem);
        let res = select_function(&f, None, Some(&m), arch);
        if ok {
            assert!(res.is_ok(), "{res:?}");
        } else {
            assert!(matches!(res, Err(DangerSignal::MalformedBinary { .. })));
        }
    }
    for cf in [false, true] {
        let lim = 1_099_511_627_776i128;
        let bs = [
            ("req_bytes", false, U64, 8, ValueDomain::range(0, lim)),
            (
                "out_span",
                true,
                U64,
                8,
                ValueDomain::range(0, lim + 0x4000_0000),
            ),
        ];
        let f = build_0d_lanes(
            "soma_memory_layout_align",
            &bs,
            8,
            false,
            &[],
            |b, _| {
                (
                    b.c(U64, 4095),
                    b.c(U64, !4095i64),
                    b.c(U64, 0xC000_0000),
                    b.c(U64, 0x4000_0000),
                    b.c(U64, 0),
                )
            },
            |b, &(c4, cm, ch, cho, c0), m, _, i| {
                let req = b.ld(U64, m, 0, i);
                let pl = if cf {
                    b.add(U64, c4, req)
                } else {
                    b.add(U64, req, c4)
                };
                let al = b.and(U64, pl, cm);
                let hl = b.sel(U64, b.cmp(CmpKind::Ugt, al, ch), cho, c0);
                b.st(m, 1, i, b.add(U64, al, hl))
            },
        );
        let lf = sel_x(&f, None);
        assert_eq!(
            (lf.primary_class, lf.reg_map.spills),
            (SelectedClass::VecI64x4, 0)
        );
        let obj = cmp_x(&f, None);
        assert!(obj.code_bytes.contains(&0xC4));
        check_tcb(&f, &empty_witness(&f), &obj.witness);
        let run_s = |mut rng: u64| -> Vec<u64> {
            let (mut ib, mut exp) = (vec![], vec![]);
            for _ in 0..8 {
                let v = splitmix64(&mut rng) % 1_099_511_627_777;
                ib.extend_from_slice(&v.to_le_bytes());
                let al = (v + 4095) & !4095;
                exp.push(al + if al > 0xC000_0000 { 0x4000_0000 } else { 0 });
            }
            let ex = compile_x86_64_exec(&lf, &exec_spec(vec![ib, vec![0; 64]], vec![], Some(1)))
                .expect("exec");
            chk_l(&f, &ex.witness);
            let got = bytes_u64(&run_live_elf_exec("soma_align", &ex.elf_bytes));
            assert_eq!(got, exp);
            got
        };
        assert_ne!(run_s(0xA11A_0001), run_s(0xBEEF_0002));
    }
    let f_doy = build_0d(Kernel0d::DayOfYear);
    let lf_doy = sel_x(&f_doy, None);
    assert_eq!(lf_doy.primary_class, SelectedClass::VecI64x4);
    assert_eq!(
        (
            lf_doy.reg_map.buf_regs.get(&0),
            lf_doy.reg_map.buf_regs.get(&1)
        ),
        (Some(&PhysReg::gpr(4)), Some(&PhysReg::gpr(3)))
    );
    let obj_doy = cmp_x(&f_doy, None);
    assert!(obj_doy.code_bytes.contains(&0xC4));
    check_tcb(&f_doy, &empty_witness(&f_doy), &obj_doy.witness);
    let run_doy = |mut rng: u64| -> Vec<u16> {
        let (mut ib, mut exp) = (vec![], vec![]);
        for _ in 0..8 {
            let v = splitmix64(&mut rng);
            ib.extend_from_slice(&v.to_le_bytes());
            exp.push(((v >> 47) & 511) as u16);
        }
        let ex = compile_x86_64_exec(&lf_doy, &exec_spec(vec![ib, vec![0; 16]], vec![], Some(1)))
            .expect("exec");
        chk_l(&f_doy, &ex.witness);
        let got: Vec<u16> = run_live_elf_exec("doy8", &ex.elf_bytes)
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, exp);
        got
    };
    assert_ne!(run_doy(0x1111_2222), run_doy(0x3333_4444));
    let f_p = build_0d(Kernel0d::Paeth);
    let lf_px = sel_x(&f_p, None);
    for (bid, g) in [(0, 4), (1, 3), (2, 2), (3, 1)] {
        assert_eq!(lf_px.reg_map.buf_regs.get(&bid), Some(&PhysReg::gpr(g)));
    }
    let obj_p = cmp_x(&f_p, None);
    check_tcb(&f_p, &empty_witness(&f_p), &obj_p.witness);
    let lf_pa = select_function(&f_p, None, None, ArchProfile::Aarch64Neon).expect("paeth arm");
    assert_eq!(
        (
            lf_pa.reg_map.buf_regs.get(&0),
            lf_pa.reg_map.buf_regs.get(&1)
        ),
        (Some(&PhysReg::gpr(0)), Some(&PhysReg::gpr(1)))
    );
    assert!(
        !compile_aarch64_object(&lf_pa)
            .expect("arm obj")
            .code_bytes
            .is_empty()
    );
    for un in [true, false] {
        let (f, sw) = build_cyclic_slice_acc(un, true);
        let lf = sel_x(&f, Some(&sw));
        assert_eq!(
            (lf.primary_class, lf.reg_map.spills),
            (SelectedClass::VecI64x4, 0)
        );
        assert_eq!(lf.reg_map.buf_regs.get(&0), Some(&PhysReg::gpr(4)));
        assert!(
            lf.reg_map
                .callee_saved
                .iter()
                .all(|r| arch.is_callee_saved(*r))
        );
        let obj = cmp_x(&f, Some(&sw));
        chk_l(&f, &obj.witness);
        let mut rng = if un { 0xCAFE_1111 } else { 0xCAFE_2222 };
        let xs: Vec<i64> = (0..17)
            .map(|_| (splitmix64(&mut rng) as i64) % 100_000)
            .collect();
        let xsb: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut prev = None;
        for n in 0..=32 {
            let ex = compile_x86_64_exec(&lf, &exec_spec(vec![xsb.clone()], vec![n as i64], None))
                .expect("exec");
            chk_l(&f, &ex.witness);
            let got = read_i64(&run_live_elf_exec("cyclic", &ex.elf_bytes));
            let exp = (0..n).fold(0i64, |a, i| {
                a.wrapping_add(xs[i % 17].wrapping_mul(3).wrapping_add(1))
            });
            assert_eq!(got, exp, "cyclic un={un} n={n}");
            if n == 8 || n == 20 {
                if let Some(p) = prev {
                    assert_ne!(got, p);
                }
                prev = Some(got);
            }
        }
    }
}
