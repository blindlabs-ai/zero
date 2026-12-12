#![forbid(unsafe_code)]

use crate::buf::dyn_buf;
use crate::exec::run_live_elf_exec;
use crate::helpers::{
    build_0d_lanes, bytes_i64, check_tcb, cmp_x, empty_witness, exec_spec, f32_bytes, i64_bytes,
    ir, k0d, new_br, new_theta, read_i64, sel_x, wire_gamma, wire_theta,
};
use crate::perf_reloc_sgemm::build_param_sgemm_ir;
use zero::asm::{
    ExecSpec, LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass,
    compile_x86_64_exec, compile_x86_64_object, select_function,
};
use zero::ir::{
    ArchProfile, BufAccess, CmpKind, DangerSignal, ElemTy, Function, MachineOp, Op, PhysReg,
    RegMap, RvsdgModule, ValueDomain, barrett_params,
};
use zero::tcb::check_lowering;

fn u32_i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|&x| (x as u32).to_le_bytes()).collect()
}

fn build_u8_theta_map() -> Function {
    use ElemTy::{MemToken as M, U8, U64};
    let d8 = ValueDomain::range(0, 255);
    let mut f = Function::new("u8_theta_map_xor");
    let b0 = f.add_buf(dyn_buf(0, "lhs", BufAccess::ReadOnly, U8, d8));
    let b1 = f.add_buf(dyn_buf(1, "rhs", BufAccess::ReadOnly, U8, d8));
    let b2 = f.add_buf(dyn_buf(2, "out", BufAccess::MutNoAlias, U8, d8));
    let np = f.add_param("n", U64, ValueDomain::range(0, 1_000_000));
    let r = f.root_region;
    let (m0, guard) = {
        let b = ir(&mut f, r);
        let (m0, c0) = (b.p(M, Op::MemInit), b.c(U64, 0));
        (m0, b.cmp(CmpKind::Ugt, np, c0))
    };
    let (br0, a0) = new_br(&mut f, r, 0, &[M, U64]);
    f.set_results(br0, vec![a0[0]]);
    let (br1, a1) = new_br(&mut f, r, 1, &[M, U64]);
    let i0 = ir(&mut f, br1).c(U64, 0);
    let tt = [M, U64, U64];
    let (body, ta) = new_theta(&mut f, br1, &tt);
    {
        let b = ir(&mut f, body);
        let (c1, k7) = (b.c(U64, 1), b.c(U8, 7));
        let (va, vb) = (b.ld(U8, ta[0], b0, ta[1]), b.ld(U8, ta[0], b1, ta[1]));
        let nm = b.st(ta[0], b2, ta[1], b.add(U8, b.xor(U8, va, vb), k7));
        let ni = b.add(U64, ta[1], c1);
        b.res(vec![b.cmp(CmpKind::Ult, ni, ta[2]), nm, ni, ta[2]]);
    }
    let th = wire_theta(&mut f, br1, vec![a1[0], i0, a1[1]], body, &tt);
    f.set_results(br1, vec![th[0]]);
    let _ = wire_gamma(&mut f, r, guard, vec![m0, np], vec![br0, br1], &[M]);
    f.set_results(r, vec![]);
    f
}

#[test]
fn law_live_signed_barrett_4block_batches_u8_theta_and_gamma_cycles() {
    use ElemTy::{I32, I64, U8, U32, U64};
    let arch = ArchProfile::X86_64Avx2;
    // 1. Signed BarrettDiv(-1i32, 7) == 0 != -1
    let mut fsb = Function::new("barrett_signed_div7_i32");
    let x = fsb.add_param("x", I32, ValueDomain::range(-1_000, 1_000));
    fsb.return_tys = vec![I32];
    let (mc, sh) = barrett_params(7, 1_000).unwrap();
    let r = fsb.root_region;
    let bd = ir(&mut fsb, r).p(
        I32,
        Op::BarrettDiv {
            val: x,
            divisor: 7,
            mul_const: mc,
            shift: sh,
            signed: true,
        },
    );
    fsb.set_results(fsb.root_region, vec![bd]);
    let lsb = sel_x(&fsb, None);
    assert_eq!(lsb.reg_map.spills, 0);
    let swsb = empty_witness(&fsb);
    for v in [-1i64, -7, -8, -13, -14, 0, 1, 7, 13, 14] {
        let exp = fsb.eval(&[v], &mut vec![]).unwrap()[0];
        let ex = compile_x86_64_exec(&lsb, &exec_spec(vec![], vec![v], None)).unwrap();
        check_tcb(&fsb, &swsb, &ex.witness);
        let got = read_i64(&run_live_elf_exec("sbarrett", &ex.elf_bytes));
        assert_eq!(got, exp);
        if v == -1 {
            assert!(got == 0 && got != -1);
        }
    }
    // 2. Vec signed BarrettDiv fails closed
    let mut rm = RegMap {
        profile: arch,
        peak_vecs: 2,
        ..RegMap::default()
    };
    let lf = LoweredFunction {
        name: "vec_signed_barrett_fail".into(),
        profile: arch,
        primary_class: SelectedClass::VecI32x8,
        reg_map: std::mem::take(&mut rm),
        packed_info: None,
        buf_count: 0,
        buf_elems: vec![],
        buf_lanes: vec![],
        buf_block_bytes: vec![],
        buf_readonly: vec![],
        buf_dyn_len: vec![],
        scalar_param_regs: vec![],
        scalar_param_tys: vec![],
        return_tys: vec![],
        has_theta: false,
        blocks: vec![LoweredBlock {
            id: 0,
            region: 0,
            align16: false,
            is_loop_header: false,
            instrs: vec![
                LoweredInstr {
                    op: LoweredOp::BarrettDiv {
                        dst: PhysReg::vec(0),
                        src: PhysReg::vec(1),
                        divisor: 7,
                        mul_const: 149_797,
                        shift: 20,
                        signed: true,
                    },
                    class: SelectedClass::VecI32x8,
                    source_node: None,
                    witness_op: MachineOp::BarrettMulShift {
                        dst: PhysReg::vec(0),
                        src: PhysReg::vec(1),
                        mul_const: 149_797,
                        shift: 20,
                        signed: true,
                    },
                },
                LoweredInstr {
                    op: LoweredOp::Ret { vals: vec![] },
                    class: SelectedClass::Scalar64,
                    source_node: None,
                    witness_op: MachineOp::Ret { vals: vec![] },
                },
            ],
        }],
    };
    assert!(matches!(
        compile_x86_64_object(&lf),
        Err(DangerSignal::MalformedBinary { .. })
    ));
    assert!(matches!(
        compile_x86_64_exec(&lf, &ExecSpec::default()),
        Err(DangerSignal::MalformedBinary { .. })
    ));
    // 3. 4-block u8x32 (128), u8 Theta map, 4-block i64x4 (16), 4-block u32x8 (32)
    let d8 = ValueDomain::range(0, 255);
    let bs128 = [
        ("lhs", false, U8, 128, d8),
        ("rhs", false, U8, 128, d8),
        ("out", true, U8, 128, d8),
    ];
    let fu8 = build_0d_lanes(
        "byte_cmp_ct_128",
        &bs128,
        128,
        false,
        &[],
        |b, _| (b.c(U8, 1), b.c(U8, 0)),
        |b, &(c1, c0), m, _, i| {
            let xr = b.xor(U8, b.ld(U8, m, 0, i), b.ld(U8, m, 1, i));
            b.st(m, 2, i, b.sel(U8, b.cmp(CmpKind::Ult, xr, c1), c1, c0))
        },
    );
    let swu8 = empty_witness(&fu8);
    let lu8 = sel_x(&fu8, Some(&swu8));
    let ou8 = cmp_x(&fu8, Some(&swu8));
    assert!(lu8.reg_map.spills == 0 && ou8.code_bytes.contains(&0xC4));
    check_tcb(&fu8, &swu8, &ou8.witness);
    let l128: Vec<u8> = (0..128usize).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
    let r128: Vec<u8> = (0..128usize)
        .map(|i| {
            if i % 3 == 0 {
                l128[i]
            } else {
                (i * 7 + 1) as u8
            }
        })
        .collect();
    let exp128: Vec<u8> = l128
        .iter()
        .zip(&r128)
        .map(|(&a, &b)| u8::from(a == b))
        .collect();
    let ex128 = compile_x86_64_exec(
        &lu8,
        &exec_spec(vec![l128, r128, vec![0; 128]], vec![], Some(2)),
    )
    .unwrap();
    check_tcb(&fu8, &swu8, &ex128.witness);
    assert_eq!(run_live_elf_exec("u8_128", &ex128.elf_bytes), exp128);
    let fth = build_u8_theta_map();
    let lth = sel_x(&fth, None);
    assert_eq!(lth.reg_map.spills, 0);
    assert_eq!(
        lth.packed_info
            .as_ref()
            .map(|p| (p.class, p.lanes, p.is_counted_loop)),
        Some((SelectedClass::VecU8x32, 32, true))
    );
    let oth = cmp_x(&fth, None);
    assert!(oth.code_bytes.contains(&0xC4));
    let mth = RvsdgModule::single(fth);
    check_lowering(&mth, &oth.witness).unwrap();
    for n in [0usize, 1, 31, 32, 64, 127, 128, 129, 255, 256, 300] {
        let a: Vec<u8> = (0..n).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();
        let b: Vec<u8> = (0..n).map(|i| ((i * 17 + 11) & 0xFF) as u8).collect();
        let exp: Vec<u8> = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| (x ^ y).wrapping_add(7))
            .collect();
        let out_in = if n == 0 { vec![0xAAu8; 8] } else { vec![0; n] };
        let ex = compile_x86_64_exec(
            &lth,
            &exec_spec(vec![a, b, out_in], vec![n as i64], Some(2)),
        )
        .unwrap();
        check_lowering(&mth, &ex.witness).unwrap();
        let got = run_live_elf_exec("u8_th", &ex.elf_bytes);
        assert_eq!(got, if n == 0 { vec![0xAA; 8] } else { exp });
    }
    let d16 = ValueDomain::range(0, 1_000_000);
    let bs16 = [
        ("elem_idx", false, U64, 16, d16),
        ("elem_idx_last", false, U64, 16, d16),
        (
            "out",
            true,
            U64,
            16,
            ValueDomain::range(0, i128::from(i64::MAX)),
        ),
    ];
    let f16 = k0d("backward_deque_idx_16", &bs16, 16, |b, m, i| {
        b.st(
            m,
            2,
            i,
            b.p(
                U64,
                Op::MersenneRem {
                    val: b.sub(U64, b.ld(U64, m, 1, i), b.ld(U64, m, 0, i)),
                    k: 63,
                },
            ),
        )
    });
    let sw16 = empty_witness(&f16);
    let l16 = sel_x(&f16, Some(&sw16));
    let o16 = cmp_x(&f16, Some(&sw16));
    assert!(l16.reg_map.spills == 0 && o16.code_bytes.contains(&0xC4));
    check_tcb(&f16, &sw16, &o16.witness);
    let ei16: Vec<i64> = (0..16).map(|i| 100 + i * 37).collect();
    let el16: Vec<i64> = (0..16).map(|i| 500 + (i % 5) * 19).collect();
    let mut rb16 = vec![ei16.clone(), el16.clone(), vec![0; 16]];
    f16.eval(&[], &mut rb16).unwrap();
    let ex16 = compile_x86_64_exec(
        &l16,
        &exec_spec(
            vec![i64_bytes(&ei16), i64_bytes(&el16), vec![0; 128]],
            vec![],
            Some(2),
        ),
    )
    .unwrap();
    check_tcb(&f16, &sw16, &ex16.witness);
    assert_eq!(
        bytes_i64(&run_live_elf_exec("deq16", &ex16.elf_bytes)),
        rb16[2]
    );
    let d32 = ValueDomain::range(0, i128::from(u32::MAX));
    let bs32 = [("src", false, U32, 32, d32), ("out", true, U32, 32, d32)];
    let f32 = build_0d_lanes(
        "wtx_mask_xor8_u32_32",
        &bs32,
        32,
        false,
        &[("mask", U32, d32)],
        |_, p| p[0],
        |b, &mk, m, _, i| b.st(m, 1, i, b.xor(U32, b.ld(U32, m, 0, i), mk)),
    );
    let sw32 = empty_witness(&f32);
    let l32 = sel_x(&f32, Some(&sw32));
    let o32 = cmp_x(&f32, Some(&sw32));
    assert!(l32.reg_map.spills == 0 && o32.code_bytes.contains(&0xC4));
    check_tcb(&f32, &sw32, &o32.witness);
    let src32: Vec<i64> = (0..32).map(|i| 0x1020_3040 + i * 0x0101_0007).collect();
    let mut rb32 = vec![src32.clone(), vec![0; 32]];
    f32.eval(&[0xA5A5_5A5A], &mut rb32).unwrap();
    let ex32 = compile_x86_64_exec(
        &l32,
        &exec_spec(
            vec![u32_i64_bytes(&src32), vec![0; 128]],
            vec![0xA5A5_5A5A],
            Some(1),
        ),
    )
    .unwrap();
    check_tcb(&f32, &sw32, &ex32.witness);
    let g32: Vec<i64> = run_live_elf_exec("wtx32", &ex32.elf_bytes)
        .chunks_exact(4)
        .map(|c| i64::from(u32::from_le_bytes(c.try_into().unwrap())))
        .collect();
    assert_eq!(g32, rb32[1]);
    // 4. Gamma-only cyclic parallel moves (13-cycle ok, 14-cycle RegisterSpill, dup dst MalformedBinary)
    let mut fg = Function::new("gamma_only_cyclic_moves");
    fg.return_tys = vec![I64];
    let ps: Vec<_> = (0..14)
        .map(|i| fg.add_param(format!("p{i}"), I64, ValueDomain::top()))
        .collect();
    let r = fg.root_region;
    let (z, pr) = {
        let b = ir(&mut fg, r);
        let z = b.c(I64, 0);
        (z, b.cmp(CmpKind::Lt, z, ps[0]))
    };
    let tys14 = [I64; 14];
    let (br0, b0a) = new_br(&mut fg, r, 0, &tys14);
    fg.set_results(br0, vec![b0a[0]]);
    let (br1, b1a) = new_br(&mut fg, r, 1, &tys14);
    fg.set_results(br1, vec![b1a[0]]);
    let g = wire_gamma(&mut fg, r, pr, ps.clone(), vec![br0, br1], &[I64]);
    fg.set_results(r, vec![g[0]]);
    let mut rm_ok = RegMap {
        profile: arch,
        scratch_gpr: Some(PhysReg::gpr(13)),
        peak_gprs: 13,
        ..RegMap::default()
    };
    for i in 0..13 {
        rm_ok.assignments.insert(ps[i], PhysReg::gpr(i as u8));
        rm_ok
            .assignments
            .insert(b0a[i], PhysReg::gpr(((i + 1) % 13) as u8));
        rm_ok
            .assignments
            .insert(b1a[i], PhysReg::gpr(((i + 1) % 13) as u8));
    }
    for (n, gr) in [
        (ps[13], 1),
        (b0a[13], 2),
        (b1a[13], 2),
        (z, 11),
        (pr, 12),
        (g[0], 0),
    ] {
        rm_ok.assignments.insert(n, PhysReg::gpr(gr));
    }
    assert!(
        !select_function(&fg, None, Some(&rm_ok), arch)
            .unwrap()
            .blocks
            .is_empty()
    );
    let mut rm_all = rm_ok.clone();
    rm_all.scratch_gpr = None;
    for i in 0..14 {
        rm_all.assignments.insert(ps[i], PhysReg::gpr(i as u8));
        rm_all
            .assignments
            .insert(b0a[i], PhysReg::gpr(((i + 1) % 14) as u8));
        rm_all
            .assignments
            .insert(b1a[i], PhysReg::gpr(((i + 1) % 14) as u8));
    }
    let with_scratch = select_function(&fg, None, Some(&rm_all), arch);
    let without_scratch =
        zero::asm::isle::select_scalar_without_stack_scratch(&fg, None, Some(&rm_all), arch);
    assert!(
        matches!(&with_scratch, Ok(lf) if !lf.blocks.is_empty()),
        "StackScratch must lower 14-GPR gamma cycle without spill: {with_scratch:?}"
    );
    assert!(
        matches!(without_scratch, Err(DangerSignal::RegisterSpill { .. })),
        "without StackScratch must still fail with RegisterSpill: {without_scratch:?}"
    );
    assert_ne!(with_scratch.is_ok(), without_scratch.is_ok());
    let mut rm_dup = rm_ok;
    rm_dup.assignments.insert(b0a[1], PhysReg::gpr(1));
    rm_dup.assignments.insert(b0a[2], PhysReg::gpr(1));
    assert!(matches!(
        select_function(&fg, None, Some(&rm_dup), arch),
        Err(DangerSignal::MalformedBinary { .. })
    ));
}

#[test]
fn law_live_sgemm_avx2_tails_witness_gates_and_post_aegraph_shl6() {
    use ElemTy::{F32, I64, MemToken as M, U64};
    let arch = ArchProfile::X86_64Avx2;
    // 1. Parameterized SGEMM across 0, 1, 5x7x3, 13x19x11, 64, 128, 256
    let f = build_param_sgemm_ir(256).0;
    let sw = empty_witness(&f);
    let lf = sel_x(&f, Some(&sw));
    assert_eq!(lf.reg_map.spills, 0);
    assert_eq!(
        lf.packed_info
            .as_ref()
            .map(|p| (p.class, p.lanes, p.is_counted_loop)),
        Some((SelectedClass::VecI32x8, 8, true))
    );
    assert!(lf.blocks.iter().any(|b| {
        b.instrs
            .iter()
            .any(|i| matches!(i.op, LoweredOp::Fma { .. }) && i.source_node.is_some())
    }));
    let obj = cmp_x(&f, Some(&sw));
    assert!(obj.code_bytes.contains(&0xC4));
    let m = RvsdgModule::single(f);
    check_lowering(&m, &obj.witness).unwrap();
    for (mm, nn, kk) in [
        (0usize, 8usize, 8usize),
        (1, 1, 1),
        (5, 7, 3),
        (13, 19, 11),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
    ] {
        let a: Vec<f32> = (0..mm * kk)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.0625)
            .collect();
        let b: Vec<f32> = (0..kk * nn)
            .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.0625)
            .collect();
        let mut rc = vec![0.0f32; mm * nn];
        for i in 0..mm {
            for p in 0..kk {
                for j in 0..nn {
                    rc[i * nn + j] = a[i * kk + p].mul_add(b[p * nn + j], rc[i * nn + j]);
                }
            }
        }
        let oi = if mm * nn == 0 {
            vec![0xAAu8; 16]
        } else {
            vec![0; mm * nn * 4]
        };
        let ex = compile_x86_64_exec(
            &lf,
            &exec_spec(
                vec![f32_bytes(&a), f32_bytes(&b), oi],
                vec![mm as i64, nn as i64, kk as i64],
                Some(2),
            ),
        )
        .unwrap();
        check_lowering(&m, &ex.witness).unwrap();
        let out = run_live_elf_exec("sgemm_p", &ex.elf_bytes);
        if mm * nn == 0 {
            assert_eq!(out, vec![0xAA; 16]);
            continue;
        }
        assert_eq!(out.len(), mm * nn * 4);
        let err = out
            .chunks_exact(4)
            .enumerate()
            .map(|(i, c)| (f32::from_le_bytes(c.try_into().unwrap()) - rc[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(err <= 1e-4, "{mm}x{nn}x{kk} err={err}");
    }
    // 2. KS3 fail-closed without valid SafetyWitness / alias / ReadOnly / undersized static_len
    let is_sgemm = |r: &Result<LoweredFunction, DangerSignal>| {
        r.as_ref().is_ok_and(|l| {
            l.packed_info.as_ref().is_some_and(|p| {
                p.class == SelectedClass::VecI32x8 && p.lanes == 8 && p.is_counted_loop
            })
        })
    };
    let fb = build_param_sgemm_ir(256).0;
    assert!(!is_sgemm(&select_function(&fb, None, None, arch)));
    let mut sw_mk = empty_witness(&fb);
    sw_mk.regions.remove(&fb.regions.last().unwrap().id);
    assert!(!is_sgemm(&select_function(&fb, Some(&sw_mk), None, arch)));
    let mut fa = build_param_sgemm_ir(256).0;
    fa.bufs[2].alias_group = fa.bufs[0].alias_group;
    assert!(!is_sgemm(&select_function(
        &fa,
        Some(&empty_witness(&fa)),
        None,
        arch
    )));
    let mut fro = build_param_sgemm_ir(256).0;
    fro.bufs[2].access = BufAccess::ReadOnly;
    assert!(!is_sgemm(&select_function(
        &fro,
        Some(&empty_witness(&fro)),
        None,
        arch
    )));
    let mut fsm = build_param_sgemm_ir(256).0;
    fsm.bufs[0].static_len = Some(1024);
    assert!(!is_sgemm(&select_function(
        &fsm,
        Some(&empty_witness(&fsm)),
        None,
        arch
    )));
    // 3. Post-aegraph Shl6 Const64 SGEMM detected + live ELF64 parity
    let mut f6 = Function::new("sgemm_post_aegraph_64");
    for (id, nm, acc) in [
        (0, "a", BufAccess::ReadOnly),
        (1, "b", BufAccess::ReadOnly),
        (2, "c", BufAccess::MutNoAlias),
    ] {
        let mut d = dyn_buf(id, nm, acc, F32, ValueDomain::top());
        d.static_len = Some(4096);
        f6.add_buf(d);
    }
    let r = f6.root_region;
    let (m0, i0, c64) = {
        let b = ir(&mut f6, r);
        (b.p(M, Op::MemInit), b.c(U64, 0), b.c(U64, 64))
    };
    let (ib, iba) = new_theta(&mut f6, r, &[M, U64]);
    let (j0, ic1) = {
        let b = ir(&mut f6, ib);
        (b.c(U64, 0), b.c(U64, 1))
    };
    let (jb, jba) = new_theta(&mut f6, ib, &[M, U64]);
    let (k0, acc0, jc1) = {
        let b = ir(&mut f6, jb);
        (b.c(U64, 0), b.p(F32, Op::ConstF32(0)), b.c(U64, 1))
    };
    let (kb, kba) = new_theta(&mut f6, jb, &[M, U64, F32]);
    {
        let b = ir(&mut f6, kb);
        let (kc1, sh6) = (b.c(U64, 1), b.c(I64, 6));
        let ai = b.add(U64, b.shl(U64, iba[1], sh6), kba[1]);
        let bi = b.add(U64, b.shl(U64, kba[1], sh6), jba[1]);
        let na = b.p(
            F32,
            Op::Fma(b.ld(F32, kba[0], 0, ai), b.ld(F32, kba[0], 1, bi), kba[2]),
        );
        let nk = b.add(U64, kba[1], kc1);
        b.res(vec![b.cmp(CmpKind::Ult, nk, c64), kba[0], nk, na]);
    }
    let kth = wire_theta(&mut f6, jb, vec![jba[0], k0, acc0], kb, &[M, U64, F32]);
    {
        let b = ir(&mut f6, jb);
        let ci = b.add(U64, b.shl(U64, iba[1], b.c(I64, 6)), jba[1]);
        let (cs, nj) = (b.st(kth[0], 2, ci, kth[2]), b.add(U64, jba[1], jc1));
        b.res(vec![b.cmp(CmpKind::Ult, nj, c64), cs, nj]);
    }
    let jth = wire_theta(&mut f6, ib, vec![iba[0], j0], jb, &[M, U64]);
    {
        let b = ir(&mut f6, ib);
        let ni = b.add(U64, iba[1], ic1);
        b.res(vec![b.cmp(CmpKind::Ult, ni, c64), jth[0], ni]);
    }
    let _ = wire_theta(&mut f6, r, vec![m0, i0], ib, &[M, U64]);
    f6.set_results(r, vec![]);
    let l6 = sel_x(&f6, Some(&empty_witness(&f6)));
    assert_eq!(l6.reg_map.spills, 0);
    assert_eq!(
        l6.packed_info
            .as_ref()
            .map(|p| (p.class, p.lanes, p.is_counted_loop)),
        Some((SelectedClass::VecI32x8, 8, true))
    );
    let a6: Vec<f32> = (0..4096)
        .map(|i| (((i * 11 + 5) % 19) as f32 - 9.0) * 0.0625)
        .collect();
    let b6: Vec<f32> = (0..4096)
        .map(|i| (((i * 7 + 3) % 17) as f32 - 8.0) * 0.0625)
        .collect();
    let mut r6 = vec![0.0f32; 4096];
    for i in 0..64 {
        for p in 0..64 {
            for j in 0..64 {
                r6[i * 64 + j] = a6[i * 64 + p].mul_add(b6[p * 64 + j], r6[i * 64 + j]);
            }
        }
    }
    let ex6 = compile_x86_64_exec(
        &l6,
        &exec_spec(
            vec![f32_bytes(&a6), f32_bytes(&b6), vec![0; 4096 * 4]],
            vec![],
            Some(2),
        ),
    )
    .unwrap();
    check_lowering(&RvsdgModule::single(f6), &ex6.witness).unwrap();
    let out6 = run_live_elf_exec("sgemm_shl6", &ex6.elf_bytes);
    let err6 = out6
        .chunks_exact(4)
        .enumerate()
        .map(|(i, c)| (f32::from_le_bytes(c.try_into().unwrap()) - r6[i]).abs())
        .fold(0.0f32, f32::max);
    assert!(err6 <= 1e-4, "shl6 err={err6}");
}
