#![forbid(unsafe_code)]

use crate::batch_lift_0d::{Kernel0d, build_0d};
use crate::buf::dyn_buf;
use crate::exec::run_live_elf_exec;
use crate::helpers::{
    build_0d_lanes, bytes_i32, bytes_i64, check_tcb, chk_l, cmp_x, empty_witness, exec_spec,
    i64_bytes, ir, k0d, new_br, new_theta, read_i64, read_u32, sel_x, wire_gamma, wire_theta,
};
use zero::asm::{
    EM_AARCH64, EM_X86_64, ExecSpec, LoweredFunction, LoweredOp, UnaryKind, compile_aarch64_object,
    compile_function_x86_64, compile_wasm32, compile_x86_64_exec, default_reg_map, select_function,
    verify_elf64_executable, verify_elf64_object, verify_wasm_module,
};
use zero::ir::{
    ArchProfile, BufAccess, CmpKind, ElemTy, Function, MachineOp, NodeId, ObligationKind, Op,
    PhysReg, ProofHint, RegMap, RegionId, RvsdgModule, SafetyObligation, SafetyWitness,
    ValueDomain, barrett_params,
};
use zero::tcb::check_lowering;

fn u32_i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|&x| (x as u32).to_le_bytes()).collect()
}

fn build_cyclic_min_acc() -> Function {
    use ElemTy::{I64, MemToken as M, U64};
    let mut f = Function::new("cyclic_slice_acc");
    let b0 = f.add_buf(dyn_buf(
        0,
        "xs",
        BufAccess::ReadOnly,
        I64,
        ValueDomain::range(-100_000, 100_000),
    ));
    let np = f.add_param("n", U64, ValueDomain::range(0, 1_000_000));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let (m0, lim, c0, c1, c3, guard) = {
        let b = ir(&mut f, r);
        let (m0, lx) = (b.p(M, Op::MemInit), b.p(U64, Op::SliceLen(b0)));
        let lim = b.min(U64, np, lx);
        let (c0, c1, c3) = (b.c(I64, 0), b.c(U64, 1), b.c(I64, 3));
        (m0, lim, c0, c1, c3, b.cmp(CmpKind::Ugt, lim, c0))
    };
    let (br0, a0) = new_br(&mut f, r, 0, &[M, U64]);
    let bz = ir(&mut f, br0).c(I64, 0);
    f.set_results(br0, vec![a0[0], bz]);
    let (br1, a1) = new_br(&mut f, r, 1, &[M, U64]);
    let (i0, acc0) = {
        let b = ir(&mut f, br1);
        (b.c(U64, 0), b.c(I64, 0))
    };
    let tt = [M, U64, I64, U64];
    let (body, ta) = new_theta(&mut f, br1, &tt);
    {
        let b = ir(&mut f, body);
        let xv = b.ld(I64, ta[0], b0, ta[1]);
        let na = b.add(I64, ta[2], b.add(I64, b.mul(I64, xv, c3), c1));
        let ni = b.add(U64, ta[1], c1);
        b.res(vec![b.cmp(CmpKind::Ult, ni, ta[3]), ta[0], ni, na, ta[3]]);
    }
    let th = wire_theta(&mut f, br1, vec![a1[0], i0, acc0, a1[1]], body, &tt);
    f.set_results(br1, vec![th[0], th[2]]);
    let g = wire_gamma(&mut f, r, guard, vec![m0, lim], vec![br0, br1], &[M, I64]);
    f.set_results(r, vec![g[1]]);
    let _ = c0;
    f
}

fn build_idct8_shift11() -> (Function, SafetyWitness) {
    use ElemTy::{I32, I64, U64};
    let wide = ValueDomain::range(-10_000_000_000_000, 10_000_000_000_000);
    let bs = [
        ("even", false, I64, 4, wide),
        ("odd", false, I64, 4, wide),
        ("out", true, I32, 8, I32.natural_domain()),
    ];
    let f = build_0d_lanes(
        "idct8_1d_combine",
        &bs,
        8,
        false,
        &[],
        |b, _| {
            (
                b.c(I64, 1024),
                b.c(I64, 11),
                b.c(I64, i64::from(i32::MAX)),
                b.c(I64, i64::from(i32::MIN)),
            )
        },
        |b, &(cb, cs, cmax, cmin), m, lane, idst| {
            let isrc = b.c(U64, if lane < 4 { lane } else { 7 - lane });
            let (ev, od) = (b.ld(I64, m, 0, isrc), b.ld(I64, m, 1, isrc));
            let comb = if lane < 4 {
                b.add(I64, ev, od)
            } else {
                b.sub(I64, ev, od)
            };
            let sh = b.shr(I64, b.add(I64, comb, cb), cs);
            let lo = b.sel(I64, b.cmp(CmpKind::Lt, sh, cmin), cmin, sh);
            let cl = b.sel(I64, b.cmp(CmpKind::Gt, lo, cmax), cmax, lo);
            b.st(m, 2, idst, b.cast(cl, I32, true))
        },
    );
    let sw = empty_witness(&f);
    (f, sw)
}

fn build_theta_sa(const_cond: Option<i64>) -> (Function, RegionId, NodeId) {
    use ElemTy::{I64, MemToken as M, U64};
    let mut f = Function::new("theta_safety_assert_const");
    let b0 = f.add_buf(dyn_buf(
        0,
        "xs",
        BufAccess::ReadOnly,
        I64,
        ValueDomain::range(-1_000, 1_000),
    ));
    let np = f.add_param("n", U64, ValueDomain::range(1, 1_000));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let (m0, i0, a0, c1, c3) = {
        let b = ir(&mut f, r);
        (
            b.p(M, Op::MemInit),
            b.c(U64, 0),
            b.c(I64, 0),
            b.c(U64, 1),
            b.c(I64, 3),
        )
    };
    let tt = [M, U64, I64, U64];
    let (body, ta) = new_theta(&mut f, r, &tt);
    let sa = {
        let b = ir(&mut f, body);
        let cond = match const_cond {
            Some(v) => b.c(ElemTy::Bool, v),
            None => b.cmp(CmpKind::Ult, ta[1], ta[3]),
        };
        let sa = b.p(
            M,
            Op::SafetyAssert {
                mem: ta[0],
                cond,
                kind: ObligationKind::BufferBounds { buf: b0, k: 0 },
            },
        );
        let xv = b.ld(I64, sa, b0, ta[1]);
        let na = b.add(I64, ta[2], b.add(I64, b.mul(I64, xv, c3), c1));
        let ni = b.add(U64, ta[1], c1);
        b.res(vec![b.cmp(CmpKind::Ult, ni, ta[3]), sa, ni, na, ta[3]]);
        sa
    };
    let th = wire_theta(&mut f, r, vec![m0, i0, a0, np], body, &tt);
    f.set_results(r, vec![th[2]]);
    (f, body, sa)
}

#[test]
fn law_live_barrett_rans_0d_narrow_simd_and_targets() {
    use ElemTy::{F32, I8, I32, I64, U8, U64};
    // 1. Scalar unsigned BarrettDiv x/7 + bench_iters=10
    let mut fb = Function::new("barrett_div7");
    let x = fb.add_param("x", U64, ValueDomain::range(0, 1_000_000));
    fb.return_tys = vec![U64];
    let (mc, sh) = barrett_params(7, 1_000_000).unwrap();
    let r = fb.root_region;
    let bd = ir(&mut fb, r).p(
        U64,
        Op::BarrettDiv {
            val: x,
            divisor: 7,
            mul_const: mc,
            shift: sh,
            signed: false,
        },
    );
    fb.set_results(fb.root_region, vec![bd]);
    let lb = sel_x(&fb, None);
    let mb = RvsdgModule::single(fb.clone());
    for val in [0i64, 7, 13, 42, 999_999] {
        let exp = fb.eval(&[val], &mut vec![]).unwrap()[0];
        let ex = compile_x86_64_exec(
            &lb,
            &ExecSpec {
                scalar_args: vec![val],
                bench_iters: 10,
                ..ExecSpec::default()
            },
        )
        .unwrap();
        check_lowering(&mb, &ex.witness).unwrap();
        assert_eq!(
            read_i64(&run_live_elf_exec("barrett_div7", &ex.elf_bytes)),
            exp
        );
    }
    // 2. rans_refill_branchless: 0 branch opcodes + bench_iters=50 + counterfactual
    let fr = build_0d(Kernel0d::RansRefill);
    let or = cmp_x(&fr, None);
    chk_l(&fr, &or.witness);
    let mut off = 0usize;
    for blk in &or.witness.blocks {
        for ins in &blk.instrs {
            let sl = &or.code_bytes[off..off + usize::from(ins.byte_len)];
            off += usize::from(ins.byte_len);
            let is_br = matches!(
                ins.op,
                MachineOp::BranchIf { .. } | MachineOp::CmpBranch { .. } | MachineOp::Jump { .. }
            ) || (!sl.is_empty()
                && (matches!(sl[0], 0xE9 | 0xEB)
                    || (0x70..=0x7F).contains(&sl[0])
                    || (sl.len() >= 2 && sl[0] == 0x0F && (0x80..=0x8F).contains(&sl[1]))));
            assert!(!is_br, "rans_refill emitted branch");
        }
    }
    let lr = sel_x(&fr, None);
    let mr = RvsdgModule::single(fr.clone());
    let mut prev = Vec::new();
    for (nx, wd) in [(10_000i64, 0xABCDi64), (40_000, 0x1234)] {
        let exp = fr.eval(&[nx, wd], &mut vec![]).unwrap();
        let ex = compile_x86_64_exec(
            &lr,
            &ExecSpec {
                scalar_args: vec![nx, wd],
                bench_iters: 50,
                ..ExecSpec::default()
            },
        )
        .unwrap();
        check_lowering(&mr, &ex.witness).unwrap();
        let out = run_live_elf_exec("rans_refill", &ex.elf_bytes);
        assert_eq!(
            (i64::from(read_u32(&out[..4])), read_i64(&out[8..16])),
            (exp[0], exp[1])
        );
        if !prev.is_empty() {
            assert_ne!(out, prev);
        }
        prev = out;
    }
    // 3. backward_deque_idx + byte_cmp_ct (with counterfactual)
    let fd = build_0d(Kernel0d::BackwardDeque(false));
    let swd = empty_witness(&fd);
    assert!(cmp_x(&fd, Some(&swd)).code_bytes.contains(&0xC4));
    let ld = sel_x(&fd, Some(&swd));
    let (idx_in, last_in) = (
        vec![10i64, 500, 1, 999_999, 42, 777, 100, 0],
        vec![100i64, 200, 1, 0, 40, 800, 100, 5],
    );
    let mut rbd = vec![idx_in.clone(), last_in.clone(), vec![0; 8]];
    fd.eval(&[], &mut rbd).unwrap();
    let exd = compile_x86_64_exec(
        &ld,
        &ExecSpec {
            buf_inputs: vec![i64_bytes(&idx_in), i64_bytes(&last_in), vec![0; 64]],
            primary_out_buf: Some(2),
            bench_iters: 16,
            ..ExecSpec::default()
        },
    )
    .unwrap();
    chk_l(&fd, &exd.witness);
    assert_eq!(
        bytes_i64(&run_live_elf_exec("deque", &exd.elf_bytes)),
        rbd[2]
    );
    let fc = build_0d(Kernel0d::ByteCmp);
    let swc = empty_witness(&fc);
    assert!(cmp_x(&fc, Some(&swc)).code_bytes.contains(&0xC4));
    let lc = sel_x(&fc, Some(&swc));
    let (lhs, rhs) = (
        vec![0u8, 127, 255, 42, 10, 200, 1, 99],
        vec![0u8, 128, 255, 42, 11, 199, 1, 0],
    );
    let mut rbc = vec![
        lhs.iter().map(|&b| i64::from(b)).collect(),
        rhs.iter().map(|&b| i64::from(b)).collect(),
        vec![0; 8],
    ];
    fc.eval(&[], &mut rbc).unwrap();
    let exc = compile_x86_64_exec(
        &lc,
        &ExecSpec {
            buf_inputs: vec![lhs.clone(), rhs.clone(), vec![0; 8]],
            primary_out_buf: Some(2),
            bench_iters: 16,
            ..ExecSpec::default()
        },
    )
    .unwrap();
    chk_l(&fc, &exc.witness);
    let outc = run_live_elf_exec("byte_cmp", &exc.elf_bytes);
    assert_eq!(outc, rbc[2].iter().map(|&x| x as u8).collect::<Vec<_>>());
    let mut rhs2 = rhs;
    rhs2[0] = 1;
    let exc2 = compile_x86_64_exec(
        &lc,
        &exec_spec(vec![lhs, rhs2, vec![0; 8]], vec![], Some(2)),
    )
    .unwrap();
    assert_ne!(run_live_elf_exec("byte_cmp2", &exc2.elf_bytes), outc);
    // 4. vec i64x4 mul+shr
    let d1 = ValueDomain::range(-1_000_000_000, 1_000_000_000);
    let bs_ms = [
        ("even", false, I64, 4, d1),
        ("odd", false, I64, 4, d1),
        (
            "out",
            true,
            I64,
            4,
            ValueDomain::range(i128::from(i64::MIN / 2), i128::from(i64::MAX / 2)),
        ),
    ];
    let fms = build_0d_lanes(
        "idct8_1d_combine_i64",
        &bs_ms,
        4,
        false,
        &[],
        |b, _| b.c(I64, 13),
        |b, &s13, m, _, i| {
            b.st(
                m,
                2,
                i,
                b.shr(I64, b.mul(I64, b.ld(I64, m, 0, i), b.ld(I64, m, 1, i)), s13),
            )
        },
    );
    let lms = sel_x(&fms, Some(&empty_witness(&fms)));
    let (ev, od) = (
        vec![100_000_000i64, -250_000_000, 0, 987_654_321],
        vec![300_000_000i64, 400_000_000, -55, -123_456_789],
    );
    let mut rbms = vec![ev.clone(), od.clone(), vec![0; 4]];
    fms.eval(&[], &mut rbms).unwrap();
    let exms = compile_x86_64_exec(
        &lms,
        &ExecSpec {
            buf_inputs: vec![i64_bytes(&ev), i64_bytes(&od), vec![0; 32]],
            primary_out_buf: Some(2),
            bench_iters: 8,
            ..ExecSpec::default()
        },
    )
    .unwrap();
    check_lowering(&RvsdgModule::single(fms), &exms.witness).unwrap();
    assert_eq!(
        bytes_i64(&run_live_elf_exec("mul_shr", &exms.elf_bytes)),
        rbms[2]
    );
    // 5. Paeth (I32, U8) & Zigzag (I32, I8) < 80 insns + VEX 0xC4 + parity
    let w_v = [10i64, 200, 50, 128, 0, 255, 77, 19];
    let n_v = [15i64, 190, 60, 128, 255, 0, 80, 21];
    let nw_v = [12i64, 210, 40, 128, 128, 128, 70, 20];
    for et in [I32, U8] {
        let dp = ValueDomain::range(0, 255);
        let bsp = [
            ("w", false, et, 8, dp),
            ("n", false, et, 8, dp),
            ("nw", false, et, 8, dp),
            ("out", true, et, 8, dp),
        ];
        let fp = build_0d_lanes(
            "zcc_paeth_pred8",
            &bsp,
            8,
            false,
            &[],
            |b, _| (b.c(I32, 1), b.c(I32, 31)),
            |b, &(c1, c31), m, _, i| {
                let (mut w, mut n, mut nw) =
                    (b.ld(et, m, 0, i), b.ld(et, m, 1, i), b.ld(et, m, 2, i));
                if et == U8 {
                    (w, n, nw) = (
                        b.cast(w, I32, false),
                        b.cast(n, I32, false),
                        b.cast(nw, I32, false),
                    );
                }
                let (dn, dw) = (b.sub(I32, n, nw), b.sub(I32, w, nw));
                let (pa, pb, pc) = (
                    b.p(I32, Op::Abs(dn)),
                    b.p(I32, Op::Abs(dw)),
                    b.p(I32, Op::Abs(b.add(I32, dw, dn))),
                );
                let lt = |x, y| b.shr(I32, b.sub(I32, b.sub(I32, x, y), c1), c31);
                let nonw = b.xor(I32, nw, b.and(I32, b.xor(I32, n, nw), lt(pb, pc)));
                let mut pr = b.xor(
                    I32,
                    nonw,
                    b.and(I32, b.xor(I32, w, nonw), b.and(I32, lt(pa, pb), lt(pa, pc))),
                );
                if et == U8 {
                    pr = b.cast(pr, U8, false);
                }
                b.st(m, 3, i, pr)
            },
        );
        let swp = empty_witness(&fp);
        let lp = sel_x(&fp, Some(&swp));
        let op = cmp_x(&fp, Some(&swp));
        assert_eq!(lp.reg_map.spills, 0);
        assert!(op.code_bytes.contains(&0xC4) && op.direct_insns < 80);
        chk_l(&fp, &op.witness);
        let mut rbp = vec![w_v.to_vec(), n_v.to_vec(), nw_v.to_vec(), vec![0; 8]];
        fp.eval(&[], &mut rbp).unwrap();
        let enc = |v: &[i64]| {
            if et == U8 {
                v.iter().map(|&x| x as u8).collect()
            } else {
                u32_i64_bytes(v)
            }
        };
        let exp_len = if et == U8 { 8 } else { 32 };
        let ex = compile_x86_64_exec(
            &lp,
            &exec_spec(
                vec![enc(&w_v), enc(&n_v), enc(&nw_v), vec![0; exp_len]],
                vec![],
                Some(3),
            ),
        )
        .unwrap();
        check_lowering(&RvsdgModule::single(fp), &ex.witness).unwrap();
        let out = run_live_elf_exec("paeth8", &ex.elf_bytes);
        let got: Vec<i64> = if et == U8 {
            out.iter().map(|&b| i64::from(b)).collect()
        } else {
            bytes_i32(&out).into_iter().map(i64::from).collect()
        };
        assert_eq!(got, rbp[3]);
    }
    let err_v = [0i64, -1, 1, -2, 2, -128, 127, -42];
    for et in [I32, I8] {
        let bsz = [
            ("err", false, et, 8, ValueDomain::range(-128, 127)),
            ("out", true, et, 8, ValueDomain::range(0, 255)),
        ];
        let fz = build_0d_lanes(
            "zcc_zigzag_u8_8",
            &bsz,
            8,
            false,
            &[],
            |b, _| (b.c(I32, 1), b.c(I32, 7), b.c(I32, 255)),
            |b, &(c1, c7, c255), m, k, i| {
                let e = b.ld(et, m, 0, i);
                let (sl, sr) = (b.shl(I32, e, c1), b.shr(I32, e, c7));
                let xr = if k % 2 == 0 {
                    b.xor(I32, sl, sr)
                } else {
                    b.xor(I32, sr, sl)
                };
                let r = if k == 0 {
                    b.and(et, xr, c255)
                } else {
                    b.and(et, c255, xr)
                };
                b.st(m, 1, i, r)
            },
        );
        let mut swz = empty_witness(&fz);
        let vals = &mut swz
            .regions
            .get_mut(&fz.root_region)
            .unwrap()
            .entry_state
            .values;
        for n in &fz.nodes {
            let d = match n.op {
                Op::Load { .. } => ValueDomain::range(-128, 127),
                Op::Shl(..) => ValueDomain::range(-256, 254),
                Op::Shr(..) => ValueDomain::range(-1, 0),
                Op::BitXor(..) => ValueDomain::range(-256, 255),
                Op::BitAnd(..) => ValueDomain::range(0, 255),
                _ => continue,
            };
            vals.insert(n.id, d);
        }
        let lz = sel_x(&fz, Some(&swz));
        let oz = cmp_x(&fz, Some(&swz));
        assert_eq!(lz.reg_map.spills, 0);
        assert!(oz.code_bytes.contains(&0xC4) && oz.direct_insns < 80);
        chk_l(&fz, &oz.witness);
        let mut rbz = vec![err_v.to_vec(), vec![0; 8]];
        fz.eval(&[], &mut rbz).unwrap();
        let enc = |v: &[i64]| {
            if et == I8 {
                v.iter().map(|&x| (x as i8) as u8).collect()
            } else {
                u32_i64_bytes(v)
            }
        };
        let ex = compile_x86_64_exec(
            &lz,
            &exec_spec(
                vec![enc(&err_v), vec![0; if et == I8 { 8 } else { 32 }]],
                vec![],
                Some(1),
            ),
        )
        .unwrap();
        check_lowering(&RvsdgModule::single(fz), &ex.witness).unwrap();
        let out = run_live_elf_exec("zigzag8", &ex.elf_bytes);
        let got: Vec<i64> = if et == I8 {
            out.iter().map(|&b| i64::from(b as i8)).collect()
        } else {
            bytes_i32(&out).into_iter().map(i64::from).collect()
        };
        assert_eq!(got, rbz[1]);
    }
    // 6. AVX-512 EVEX encode-only (NEVER execute on Zen 2!) + AArch64 + WASM32 + tamper knockouts
    let top = ValueDomain::top();
    let bs5 = [
        ("a", false, F32, 16, top),
        ("b", false, F32, 16, top),
        ("c", false, F32, 16, top),
        ("out", true, F32, 16, top),
    ];
    let f5 = k0d("fma16_f32", &bs5, 16, |b, m, i| {
        b.st(
            m,
            3,
            i,
            b.p(
                F32,
                Op::Fma(b.ld(F32, m, 0, i), b.ld(F32, m, 1, i), b.ld(F32, m, 2, i)),
            ),
        )
    });
    let c5 = compile_function_x86_64(
        &f5,
        Some(&SafetyWitness::default()),
        None,
        ArchProfile::X86_64Avx512,
    )
    .unwrap();
    assert!(
        c5.uses_avx512
            && c5.code_bytes.contains(&0x62)
            && verify_elf64_object(&c5.elf_bytes).unwrap().machine == EM_X86_64
    );
    check_lowering(&RvsdgModule::single(f5), &c5.witness).unwrap();
    let arm_d = compile_aarch64_object(
        &select_function(&fd, Some(&swd), None, ArchProfile::Aarch64Neon).unwrap(),
    )
    .unwrap();
    assert!(
        arm_d.code_bytes.len() % 4 == 0
            && arm_d
                .witness
                .blocks
                .iter()
                .flat_map(|b| &b.instrs)
                .all(|i| i.byte_len == 4)
    );
    let oa = verify_elf64_object(&arm_d.elf_bytes).unwrap();
    assert!(oa.machine == EM_AARCH64 && oa.has_nonexec_gnu_stack);
    check_lowering(&RvsdgModule::single(fd), &arm_d.witness).unwrap();
    let fcyc = build_cyclic_min_acc();
    let arm_c = compile_aarch64_object(
        &select_function(&fcyc, None, None, ArchProfile::Aarch64Neon).unwrap(),
    )
    .unwrap();
    chk_l(&fcyc, &arm_c.witness);
    let wc = compile_wasm32(
        &select_function(&fc, Some(&swc), None, ArchProfile::Wasm32Simd128).unwrap(),
    )
    .unwrap();
    let sc = verify_wasm_module(&wc.wasm_bytes).unwrap();
    assert!(sc.function_count == 1 && sc.has_memory && sc.has_simd128);
    check_lowering(&RvsdgModule::single(fc), &wc.witness).unwrap();
    let wcyc =
        compile_wasm32(&select_function(&fcyc, None, None, ArchProfile::Wasm32Simd128).unwrap())
            .unwrap();
    assert_eq!(
        verify_wasm_module(&wcyc.wasm_bytes).unwrap().function_count,
        1
    );
    check_lowering(&RvsdgModule::single(fcyc), &wcyc.witness).unwrap();
    let mut bad_w = wc.wasm_bytes;
    bad_w[0] = 0xFF;
    assert!(verify_wasm_module(&bad_w).is_err());
    let mut bad_e = compile_x86_64_exec(&lr, &ExecSpec::default())
        .unwrap()
        .elf_bytes;
    bad_e[68] = 7;
    assert!(verify_elf64_executable(&bad_e).is_err());
}

#[test]
fn law_live_cyclic_abs_r8_sa_idct_wtx_spill_and_strip_mined() {
    use ElemTy::{I64, MemToken as M};
    let arch = ArchProfile::X86_64Avx2;
    // 1. cyclic_slice_acc CmpBranch fusion + no fallthrough jmp +0 + parity + strip-mined lengths
    let fcyc = build_cyclic_min_acc();
    let lcyc = sel_x(&fcyc, None);
    assert_eq!(lcyc.reg_map.spills, 0);
    assert!(
        lcyc.blocks
            .iter()
            .flat_map(|b| &b.instrs)
            .filter(|i| matches!(i.op, LoweredOp::CmpBranch { .. }))
            .count()
            >= 2
    );
    let ocyc = cmp_x(&fcyc, None);
    assert!(ocyc.code_bytes.contains(&0xC4));
    let mut off = 0usize;
    for blk in &ocyc.witness.blocks {
        for ins in &blk.instrs {
            assert_ne!(
                &ocyc.code_bytes[off..off + usize::from(ins.byte_len)],
                [0xE9, 0, 0, 0, 0]
            );
            off += usize::from(ins.byte_len);
        }
    }
    let mcyc = RvsdgModule::single(fcyc.clone());
    check_lowering(&mcyc, &ocyc.witness).unwrap();
    let xs5 = vec![10i64, -4, 7, 100, -25];
    let mut outs = Vec::new();
    for n in [0i64, 3, 5, 10] {
        let exp = fcyc.eval(&[n], &mut vec![xs5.clone()]).unwrap()[0];
        let ex = compile_x86_64_exec(
            &lcyc,
            &ExecSpec {
                buf_inputs: vec![i64_bytes(&xs5)],
                scalar_args: vec![n],
                bench_iters: 12,
                ..ExecSpec::default()
            },
        )
        .unwrap();
        check_lowering(&mcyc, &ex.witness).unwrap();
        let got = read_i64(&run_live_elf_exec("cyc5", &ex.elf_bytes));
        assert_eq!(got, exp);
        outs.push(got);
    }
    assert!(outs[0] != outs[1] && outs[1] != outs[2] && outs[2] == outs[3]);
    for n in [0usize, 1, 7, 8, 9, 63, 64, 65, 255, 256, 4096] {
        let xs: Vec<i64> = (0..n)
            .map(|k| ((k as i64).wrapping_mul(17) ^ 0x55) - 19)
            .collect();
        let exp = fcyc.eval(&[n as i64], &mut vec![xs.clone()]).unwrap()[0];
        let ex = compile_x86_64_exec(
            &lcyc,
            &exec_spec(vec![i64_bytes(&xs)], vec![n as i64], None),
        )
        .unwrap();
        check_lowering(&mcyc, &ex.witness).unwrap();
        assert_eq!(read_i64(&run_live_elf_exec("strip", &ex.elf_bytes)), exp);
    }
    // 2. scalar Abs on extended reg r8 (REX.W|R|B = 4D 85 C0)
    let mut fabs = Function::new("abs_extended_r8");
    let dom = ValueDomain::range(-1_000, 1_000);
    for nm in ["a0", "a1", "a2", "a3"] {
        fabs.add_param(nm, I64, dom);
    }
    let a4 = fabs.add_param("a4", I64, dom);
    fabs.return_tys = vec![I64];
    let r = fabs.root_region;
    let av = ir(&mut fabs, r).p(I64, Op::Abs(a4));
    fabs.set_results(fabs.root_region, vec![av]);
    let labs = sel_x(&fabs, None);
    assert!(labs.blocks.iter().flat_map(|b| &b.instrs).any(|i| matches!(i.op, LoweredOp::Unary { op: UnaryKind::Abs, dst, .. } if dst == PhysReg::gpr(5))));
    let mabs = RvsdgModule::single(fabs);
    for rax in [0i64, 1] {
        let ex =
            compile_x86_64_exec(&labs, &exec_spec(vec![], vec![rax, 2, 3, 4, -42], None)).unwrap();
        check_lowering(&mabs, &ex.witness).unwrap();
        assert!(ex.code_bytes.windows(3).any(|w| w == [0x4D, 0x85, 0xC0]));
        assert!(!ex.code_bytes.windows(3).any(|w| w == [0x49, 0x85, 0xC0]));
        assert_eq!(read_i64(&run_live_elf_exec("abs_r8", &ex.elf_bytes)), 42);
    }
    // 3. SafetyAssert ConstInt(1)/(0) & discharged BufferBounds in Theta
    let traps = |lf: &LoweredFunction| {
        lf.blocks
            .iter()
            .flat_map(|b| &b.instrs)
            .filter(|i| matches!(i.op, LoweredOp::TrapIf { .. }))
            .count()
    };
    let (fc1, _, _) = build_theta_sa(Some(1));
    let mut rmap = default_reg_map(&fc1, arch).unwrap();
    for n in &fc1.nodes {
        if matches!(n.op, Op::Mul(..)) || (n.ty == ElemTy::Bool && matches!(n.op, Op::ConstInt(1)))
        {
            rmap.assignments.insert(n.id, PhysReg::gpr(5));
        }
    }
    let lc1 = select_function(&fc1, None, Some(&rmap), arch).unwrap();
    assert_eq!(traps(&lc1), 0);
    let xs8 = vec![10i64, -4, 7, 100, -25, 13, 0, -9];
    let exp8 = fc1.eval(&[8], &mut vec![xs8.clone()]).unwrap()[0];
    let ex1 = compile_x86_64_exec(&lc1, &exec_spec(vec![i64_bytes(&xs8)], vec![8], None)).unwrap();
    check_lowering(&RvsdgModule::single(fc1), &ex1.witness).unwrap();
    let got1 = read_i64(&run_live_elf_exec("sa_c1", &ex1.elf_bytes));
    assert!(got1 != 0 && got1 == exp8);
    let (fc0, _, _) = build_theta_sa(Some(0));
    assert_ne!(traps(&sel_x(&fc0, None)), 0);
    let (fdyn, breg, san) = build_theta_sa(None);
    let tu = traps(&sel_x(&fdyn, None));
    let mut swd = empty_witness(&fdyn);
    swd.obligations.push(SafetyObligation {
        region: breg,
        node: san,
        kind: ObligationKind::BufferBounds { buf: 0, k: 0 },
        proof_hint: ProofHint::IntervalBounds,
    });
    let td = traps(&sel_x(&fdyn, Some(&swd)));
    assert!(tu != td && td == 0);
    // 4. idct8_1d_combine + wtx_mask_xor8_u32 with batch_blocks=64
    let (fi, swi) = build_idct8_shift11();
    let li = sel_x(&fi, Some(&swi));
    let oi = cmp_x(&fi, Some(&swi));
    assert!(li.reg_map.spills == 0 && oi.code_bytes.contains(&0xC4));
    chk_l(&fi, &oi.witness);
    let ev = vec![
        3_000_000_000i64 << 11,
        (-3_000_000_000i64) << 11,
        42i64 << 11,
        -17i64 << 11,
    ];
    let od = vec![0i64, 0, 8i64 << 11, -3i64 << 11];
    let mut rbi = vec![ev.clone(), od.clone(), vec![0; 8]];
    fi.eval(&[], &mut rbi).unwrap();
    assert_eq!(
        (rbi[2][0], rbi[2][1]),
        (i64::from(i32::MAX), i64::from(i32::MIN))
    );
    let exi = compile_x86_64_exec(
        &li,
        &ExecSpec {
            buf_inputs: vec![i64_bytes(&ev), i64_bytes(&od), vec![0; 32]],
            primary_out_buf: Some(2),
            bench_iters: 10,
            batch_blocks: 64,
            ..ExecSpec::default()
        },
    )
    .unwrap();
    check_lowering(&RvsdgModule::single(fi), &exi.witness).unwrap();
    assert_eq!(
        bytes_i32(&run_live_elf_exec("idct64", &exi.elf_bytes))
            .into_iter()
            .map(i64::from)
            .collect::<Vec<_>>(),
        rbi[2]
    );
    let fw = build_0d(Kernel0d::WtxMask(false));
    let sww = empty_witness(&fw);
    let lw = sel_x(&fw, Some(&sww));
    let ow = cmp_x(&fw, Some(&sww));
    assert!(lw.reg_map.spills == 0 && ow.code_bytes.contains(&0xC4));
    chk_l(&fw, &ow.witness);
    let src = vec![
        0x1122_3344i64,
        0xDEAD_BEEF,
        1,
        0x8000_0000,
        0xCAFE_BABE,
        0x1234_5678,
        0xFFFF_FFFF,
        0,
    ];
    let (ma, mb) = (0xA5A5_5A5Ai64, 0x1357_9BDFi64);
    let mut rbw = vec![src.clone(), vec![0; 8]];
    fw.eval(&[ma], &mut rbw).unwrap();
    let exwa = compile_x86_64_exec(
        &lw,
        &ExecSpec {
            buf_inputs: vec![u32_i64_bytes(&src), vec![0; 32]],
            scalar_args: vec![ma],
            primary_out_buf: Some(1),
            bench_iters: 10,
            batch_blocks: 64,
            ..ExecSpec::default()
        },
    )
    .unwrap();
    check_lowering(&RvsdgModule::single(fw), &exwa.witness).unwrap();
    let owa = run_live_elf_exec("wtx_a", &exwa.elf_bytes);
    let gwa: Vec<i64> = owa
        .chunks_exact(4)
        .map(|c| i64::from(u32::from_le_bytes(c.try_into().unwrap())))
        .collect();
    assert_eq!(gwa, rbw[1]);
    let exwb = compile_x86_64_exec(
        &lw,
        &ExecSpec {
            buf_inputs: vec![u32_i64_bytes(&src), vec![0; 32]],
            scalar_args: vec![mb],
            primary_out_buf: Some(1),
            bench_iters: 10,
            batch_blocks: 64,
            ..ExecSpec::default()
        },
    )
    .unwrap();
    assert_ne!(owa, run_live_elf_exec("wtx_b", &exwb.elf_bytes));
    // 5. 20-var cold add both operands spilled
    let mut fsp = Function::new("live_20_cold_add_both_spilled");
    let mut decl = dyn_buf(0, "xs", BufAccess::ReadOnly, I64, ValueDomain::top());
    decl.static_len = Some(20);
    let b0 = fsp.add_buf(decl);
    fsp.return_tys = vec![I64];
    let (loads, cold_add, total) = {
        let r = fsp.root_region;
        let b = ir(&mut fsp, r);
        let m0 = b.p(M, Op::MemInit);
        let lds: Vec<_> = (0..20i64).map(|i| b.ld(I64, m0, b0, b.c(I64, i))).collect();
        let acc = lds[3..].iter().fold(lds[2], |a, &l| b.add(I64, a, l));
        let ca = b.add(I64, lds[0], lds[1]);
        let tot = b.add(I64, acc, ca);
        b.res(vec![tot]);
        (lds, ca, tot)
    };
    let mut rm = RegMap {
        profile: arch,
        scratch_gpr: Some(PhysReg::gpr(7)),
        scratch_vec: Some(PhysReg::vec(15)),
        spills: 16,
        hot_spills: 0,
        frame_bytes: 128,
        peak_gprs: 6,
        ..RegMap::default()
    };
    rm.buf_regs.insert(b0, PhysReg::gpr(4));
    for (s, &l) in loads[..16].iter().enumerate() {
        rm.stack_slots.insert(l, s as u16);
    }
    for (i, &l) in loads[16..].iter().enumerate() {
        rm.assignments.insert(l, PhysReg::gpr([1, 2, 3, 5][i]));
    }
    let mut cur = loads[2];
    for &l in &loads[3..] {
        let aid = fsp
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::Add(a, b) if a == cur && b == l))
            .unwrap()
            .id;
        rm.assignments.insert(aid, PhysReg::gpr(0));
        cur = aid;
    }
    rm.assignments.insert(cold_add, PhysReg::gpr(1));
    rm.assignments.insert(total, PhysReg::gpr(0));
    let swsp = empty_witness(&fsp);
    let lsp = select_function(&fsp, Some(&swsp), Some(&rm), arch).unwrap();
    assert!(
        lsp.blocks
            .iter()
            .flat_map(|b| &b.instrs)
            .filter(|i| matches!(i.op, LoweredOp::SpillLoad { .. }))
            .count()
            >= 2
    );
    assert!(
        lsp.blocks
            .iter()
            .flat_map(|b| &b.instrs)
            .filter(|i| matches!(i.op, LoweredOp::SpillStore { .. }))
            .count()
            >= 2
    );
    let osp = compile_function_x86_64(&fsp, Some(&swsp), Some(&rm), arch).unwrap();
    check_tcb(&fsp, &swsp, &osp.witness);
    let x20: Vec<i64> = (1..=20).map(|k| k * 11 - 5).collect();
    let exp20 = fsp.eval(&[], &mut vec![x20.clone()]).unwrap()[0];
    let exsp = compile_x86_64_exec(
        &lsp,
        &ExecSpec {
            buf_inputs: vec![i64_bytes(&x20)],
            bench_iters: 4,
            ..ExecSpec::default()
        },
    )
    .unwrap();
    check_lowering(&RvsdgModule::single(fsp), &exsp.witness).unwrap();
    assert_eq!(
        read_i64(&run_live_elf_exec("spill20", &exsp.elf_bytes)),
        exp20
    );
    // 6. All 6 VEX array kernels spills==0 + 0xC4 + TCB
    for k in [
        Kernel0d::BackwardDeque(false),
        Kernel0d::ByteCmp,
        Kernel0d::Paeth,
        Kernel0d::Zigzag,
        Kernel0d::Idct8,
        Kernel0d::WtxMask(false),
    ] {
        let kf = build_0d(k);
        let sw = empty_witness(&kf);
        assert_eq!(sel_x(&kf, Some(&sw)).reg_map.spills, 0);
        let o = cmp_x(&kf, Some(&sw));
        assert!(o.code_bytes.contains(&0xC4));
        check_lowering(&RvsdgModule::single(kf), &o.witness).unwrap();
    }
}
