#![forbid(unsafe_code)]

use crate::batch_0d1d::{
    BatchK, IdctMode, batch_g1, bg8, db, mk_batch, mk_byte_cmp_128, mk_idct_variant, off_k,
};
use crate::batch_lift_0d::build_cyclic_slice_acc;
use crate::exec::run_live_elf_exec;
use crate::helpers::{
    bytes_i32, bytes_i64, bytes_u16, bytes_u32, bytes_u64, check_tcb, chk_l, cmp_x, exec_spec,
    i32_bytes, i64_bytes, read_i64, sel_x, u16_bytes, u32_bytes, u64_bytes, verify_void,
};
use zero::asm::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass,
    compile_x86_64_exec, compile_x86_64_object, select_function,
};
use zero::ir::CmpKind::*;
use zero::ir::ElemTy::{I32, I64, U16, U32, U64};
use zero::ir::{
    AluKind, ArchProfile, DangerSignal, MachineOp, MachineOperand, PhysReg, RegMap, ValueDomain,
};

fn vv(t: &str, f: &zero::ir::Function, bs: Vec<Vec<u8>>, ar: Vec<i64>, o: u8, v: bool) -> Vec<u8> {
    verify_void(t, f, None, bs, ar, o, v)
}

#[test]
fn law_w8_unseen_synth_and_adversarial_a_b_c() {
    // 1. unseen_synth_narrow_16 and unseen_synth_widen_select_32
    let (fnar, fwid) = (mk_batch(BatchK::Narrow16), mk_batch(BatchK::Widen32));
    let (lfn, lfw) = (sel_x(&fnar, None), sel_x(&fwid, None));
    assert_eq!(
        (lfn.primary_class, lfn.reg_map.spills),
        (SelectedClass::VecI64x4, 0)
    );
    assert_eq!(
        (lfw.primary_class, lfw.reg_map.spills),
        (SelectedClass::VecI32x8, 0)
    );
    let ow = cmp_x(&fwid, None);
    assert!(ow.code_bytes.contains(&0x33) && ow.code_bytes.contains(&0x35));
    for &nb in &[0usize, 1, 3, 4, 7, 17] {
        let n = nb * 8;
        let ai: Vec<u64> = (0..n)
            .map(|i| (i as u64).wrapping_mul(0x0123_4567_89AB_CDEF) ^ (1u64 << 63))
            .collect();
        let on = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 2];
        let bs = vec![u64_bytes(&ai), on.clone()];
        let gn = vv(&format!("sn_{nb}"), &fnar, bs, vec![nb as i64], 1, false);
        if n == 0 {
            assert_eq!(gn, on);
        } else {
            let en: Vec<u16> = ai.iter().map(|&x| ((x >> 39) & 1023) as u16).collect();
            assert_eq!(bytes_u16(&gn), en);
        }
        let wd: Vec<u16> = (0..n)
            .map(|i| match i % 4 {
                0 => 0xFFFF,
                1 => 0x8000,
                _ => (i * 257 + 19) as u16,
            })
            .collect();
        let fl: Vec<u32> = (0..n)
            .map(|i| match i % 3 {
                0 => 100,
                1 => 0x8000_0000,
                _ => 40_000 + i as u32,
            })
            .collect();
        let ow2 = vec![if n == 0 { 0xAA } else { 0 }; (n.max(1)) * 8];
        let bs = vec![u16_bytes(&wd), u32_bytes(&fl), ow2.clone()];
        let gw = vv(&format!("sw_{nb}"), &fwid, bs, vec![nb as i64], 2, true);
        if n == 0 {
            assert_eq!(gw, ow2);
        } else {
            let ew: Vec<u64> = (0..n)
                .map(|i| {
                    let w32 = u32::from(wd[i]);
                    u64::from(if fl[i] < 32_768 {
                        w32 | 0x8000_0001
                    } else {
                        w32
                    })
                })
                .collect();
            assert_eq!(bytes_u64(&gw), ew);
        }
    }
    // 2. adversarial_a: non-DOY narrowing wrap parity (u64->u16 and u32->u16)
    let f64 = batch_g1(
        "non_doy_narrow_u64_u16",
        vec![
            db(0, "a", false, U64, U64.natural_domain()),
            db(1, "out", true, U16, U16.natural_domain()),
        ],
        vec![],
        8,
        |b, mut m, o, _| {
            let c = b.c(U64, 0x1_0005);
            for k in 0..8i64 {
                let i = off_k(b, o, k);
                let v = b.add(U64, b.ld(U64, m, 0, i), c);
                m = b.st(m, 1, i, b.cast(v, U16, false));
            }
            m
        },
    );
    let lf64 = sel_x(&f64, None);
    assert_eq!(lf64.primary_class, SelectedClass::VecI64x4);
    assert!(lf64.blocks.iter().any(|b| b.instrs.iter().any(|i| matches!(
        i.op,
        LoweredOp::Alu {
            kind: AluKind::And,
            ..
        }
    ))));
    assert!(lf64.blocks.iter().any(|b| b.instrs.iter().any(|i| matches!(
        i.op,
        LoweredOp::StorePack {
            dst_ty: U16,
            saturating: false,
            ..
        }
    ))));
    let o64 = cmp_x(&f64, None);
    assert!(o64.code_bytes.contains(&0xDB) && o64.code_bytes.contains(&0x2B));
    let in64: Vec<u64> = vec![
        0x1_0000,
        0x8000_0005,
        u64::MAX,
        0x1234_5678_9ABC_DEF0,
        65_535,
        65_536,
        0x0002_0000_0003_0007,
        0,
        0x1_0001,
        0x7FFF_FFFF,
        0x8000_0000,
        0xFFFF_0001,
        1,
        2,
        3,
        4,
    ];
    let g64 = vv(
        "an64",
        &f64,
        vec![u64_bytes(&in64), vec![0; 32]],
        vec![2],
        1,
        true,
    );
    assert_eq!(
        bytes_u16(&g64),
        in64.iter()
            .map(|&x| x.wrapping_add(0x1_0005) as u16)
            .collect::<Vec<_>>()
    );
    let f32 = batch_g1(
        "non_doy_narrow_u32_u16",
        vec![
            db(0, "a", false, U32, U32.natural_domain()),
            db(1, "out", true, U16, U16.natural_domain()),
        ],
        vec![],
        8,
        |b, mut m, o, _| {
            let s3 = b.c(U32, 3);
            for k in 0..8i64 {
                let i = off_k(b, o, k);
                let v = b.ushr(U32, b.ld(U32, m, 0, i), s3);
                m = b.st(m, 1, i, b.cast(v, U16, false));
            }
            m
        },
    );
    assert_eq!(sel_x(&f32, None).primary_class, SelectedClass::VecI32x8);
    let o32 = cmp_x(&f32, None);
    assert!(o32.code_bytes.contains(&0xDB) && o32.code_bytes.contains(&0x2B));
    let in32: Vec<u32> = vec![
        0x0008_0000,
        0x8000_1234,
        u32::MAX,
        0x000F_FFF8,
        0x1234_5678,
        0x7FFF_FFFF,
        0x0010_0007,
        0xDEAD_BEEF,
        0,
        1 << 20,
        (1 << 20) + 8,
        0x8000_0000,
        0xABCD_EF01,
        65_536 << 3,
        (65_535 << 3) | 7,
        0x0007_0007,
    ];
    let g32 = vv(
        "an32",
        &f32,
        vec![u32_bytes(&in32), vec![0; 32]],
        vec![2],
        1,
        true,
    );
    assert_eq!(
        bytes_u16(&g32),
        in32.iter().map(|&x| (x >> 3) as u16).collect::<Vec<_>>()
    );
    // 3. adversarial_b: widening u32 -> u64 unsigned zero-ext
    let fw = batch_g1(
        "adv_widen_u32_u64",
        vec![
            db(0, "a", false, U32, U32.natural_domain()),
            db(
                1,
                "out",
                true,
                U64,
                ValueDomain::range(0, i128::from(u32::MAX)),
            ),
        ],
        vec![],
        8,
        |b, mut m, o, _| {
            let mk = b.c(U32, 0x8000_0001);
            for k in 0..8i64 {
                let i = off_k(b, o, k);
                let x = b.xor(U32, b.ld(U32, m, 0, i), mk);
                m = b.st(m, 1, i, b.cast(x, U64, false));
            }
            m
        },
    );
    let lfw2 = sel_x(&fw, None);
    assert_eq!(lfw2.primary_class, SelectedClass::VecI32x8);
    assert!(lfw2.blocks.iter().any(|b| b.instrs.iter().any(|i| matches!(
        i.op,
        LoweredOp::StorePack {
            src_ty: U32,
            dst_ty: U64,
            saturating: false,
            ..
        }
    ))));
    assert!(cmp_x(&fw, None).code_bytes.contains(&0x35));
    let w32: Vec<u32> = vec![
        0,
        0x8000_0000,
        u32::MAX,
        0x7FFF_FFFF,
        0xDEAD_BEEF,
        0xFFFF,
        0x1_0000,
        0x8000_0001,
        0x1234_5678,
        0x9ABC_DEF0,
        0xFFFF_0000,
        0x8000,
        0x8000_8000,
        0x4000_0000,
        0xC000_0000,
        0xFFFF_FFFE,
    ];
    let gw2 = vv(
        "aw32",
        &fw,
        vec![u32_bytes(&w32), vec![0; 128]],
        vec![2],
        1,
        true,
    );
    assert_eq!(
        bytes_u64(&gw2),
        w32.iter()
            .map(|&x| u64::from(x ^ 0x8000_0001))
            .collect::<Vec<_>>()
    );
    // 4. adversarial_c: signed i32 -> i64 rejects StorePack 0x35
    let bad = LoweredFunction {
        name: "bad_signed_i32_to_i64_pack".into(),
        profile: ArchProfile::X86_64Avx2,
        primary_class: SelectedClass::VecI32x8,
        reg_map: {
            let mut rm = RegMap::default();
            rm.buf_regs.insert(0, PhysReg::gpr(4));
            rm
        },
        blocks: vec![LoweredBlock {
            id: 0,
            region: 0,
            align16: false,
            is_loop_header: false,
            instrs: vec![
                LoweredInstr {
                    op: LoweredOp::Broadcast {
                        dst: PhysReg::vec(0),
                        src: MachineOperand::Imm(-1),
                        elem_ty: I32,
                        lanes: 8,
                    },
                    class: SelectedClass::VecI32x8,
                    source_node: None,
                    witness_op: MachineOp::SimdBroadcastConst {
                        dst: PhysReg::vec(0),
                        lanes: 8,
                    },
                },
                LoweredInstr {
                    op: LoweredOp::StorePack {
                        buf: 0,
                        idx: None,
                        disp: 0,
                        lhs: PhysReg::vec(0),
                        rhs: None,
                        src_ty: I32,
                        dst_ty: I64,
                        saturating: false,
                        lanes: 8,
                    },
                    class: SelectedClass::VecI32x8,
                    source_node: None,
                    witness_op: MachineOp::SimdPack {
                        dst: PhysReg::vec(0),
                        lhs: PhysReg::vec(0),
                        rhs: PhysReg::vec(0),
                        src_ty: I32,
                        dst_ty: I64,
                        saturating: false,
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
        scalar_param_regs: vec![],
        scalar_param_tys: vec![],
        buf_count: 1,
        buf_elems: vec![I64],
        buf_lanes: vec![8],
        buf_block_bytes: vec![64],
        buf_readonly: vec![false],
        buf_dyn_len: vec![false],
        return_tys: vec![],
        packed_info: Some(PackedSimdInfo {
            class: SelectedClass::VecI32x8,
            lanes: 8,
            block_bytes: 64,
            is_counted_loop: false,
        }),
        has_theta: false,
    };
    assert!(matches!(
        compile_x86_64_object(&bad).unwrap_err(),
        DangerSignal::MalformedBinary { .. }
    ));
    let fs = batch_g1(
        "signed_i32_to_i64_widen",
        vec![
            db(0, "a", false, I32, I32.natural_domain()),
            db(1, "out", true, I64, I64.natural_domain()),
        ],
        vec![],
        8,
        |b, mut m, o, _| {
            for k in 0..8i64 {
                let i = off_k(b, o, k);
                let v = b.ld(I32, m, 0, i);
                m = b.st(m, 1, i, b.cast(v, I64, true));
            }
            m
        },
    );
    let lfs = sel_x(&fs, None);
    assert_ne!(lfs.primary_class, SelectedClass::VecI32x8);
    assert!(!lfs.blocks.iter().any(|b| b.instrs.iter().any(|i| matches!(
        i.op,
        LoweredOp::StorePack {
            dst_ty: I64 | U64,
            ..
        }
    ))));
    let si = [-1, i32::MIN, -123_456, 0, 1, i32::MAX, -42, 77];
    let gs = vv(
        "as32",
        &fs,
        vec![i32_bytes(&si), vec![0; 64]],
        vec![1],
        1,
        false,
    );
    assert_eq!(
        bytes_i64(&gs),
        si.iter().map(|&x| i64::from(x)).collect::<Vec<_>>()
    );
}

#[test]
fn law_w8_unsigned_cmp_hoist_idct8_fe_and_cyclic_u64_z3() {
    // 1. unsigned_cmp_preheader_hoist_and_u8_zero_idiom
    let f128 = mk_byte_cmp_128();
    let (lf128, o128) = (sel_x(&f128, None), cmp_x(&f128, None));
    assert!(o128.code_bytes.len() <= 122);
    let bc: Vec<i64> = lf128.blocks[0]
        .instrs
        .iter()
        .filter_map(|i| match i.op {
            LoweredOp::Broadcast {
                src: MachineOperand::Imm(c),
                ..
            } => Some(c),
            _ => None,
        })
        .collect();
    assert_eq!(bc, vec![0]);
    let fv: Vec<u32> = vec![
        0,
        1,
        32_767,
        32_768,
        32_769,
        0x7FFF_FFFF,
        0x8000_0000,
        u32::MAX,
    ];
    let xv: Vec<u32> = vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let (fb, xb) = (u32_bytes(&fv), u32_bytes(&xv));
    for (tag, knd, th, ux) in [
        ("u32_ult", Ult, 32_768i64, false),
        ("u32_ule", Ule, 32_768i64, true),
        ("u32_ugt", Ugt, 0x8000_0000u32 as i64, false),
        ("u32_uge", Uge, 0x8000_0000u32 as i64, true),
    ] {
        let bs = vec![
            db(0, "x", false, U32, U32.natural_domain()),
            db(1, "flags", false, U32, U32.natural_domain()),
            db(2, "out", true, U32, U32.natural_domain()),
        ];
        let f = bg8(tag, bs, |b, mut m, o| {
            let (ct, ck) = (b.c(U32, th), b.c(U32, 0x8000_0001u32 as i64));
            for k in 0..8i64 {
                let i = off_k(b, o, k);
                let (vx, vf) = (b.ld(U32, m, 0, i), b.ld(U32, m, 1, i));
                let alt = if ux {
                    b.xor(U32, vx, ck)
                } else {
                    b.or(U32, vx, ck)
                };
                m = b.st(m, 2, i, b.sel(U32, b.cmp(knd, vf, ct), alt, vx));
            }
            m
        });
        let g = vv(
            tag,
            &f,
            vec![xb.clone(), fb.clone(), vec![0; 32]],
            vec![1],
            2,
            true,
        );
        let exp: Vec<u32> = (0..8)
            .map(|i| {
                let t = th as u32;
                let tk = match knd {
                    Ult => fv[i] < t,
                    Ule => fv[i] <= t,
                    Ugt => fv[i] > t,
                    Uge => fv[i] >= t,
                    _ => unreachable!(),
                };
                if tk {
                    if ux {
                        xv[i] ^ 0x8000_0001
                    } else {
                        xv[i] | 0x8000_0001
                    }
                } else {
                    xv[i]
                }
            })
            .collect();
        assert_eq!(bytes_u32(&g), exp, "{tag}");
    }
    // 2. idct8_fe_select_clamp_cast_i32_and_unguarded_counterfactual
    let ffe = mk_idct_variant(IdctMode::FrontendSelectClamp);
    let lfe = sel_x(&ffe, None);
    assert_eq!(
        (lfe.primary_class, lfe.reg_map.spills),
        (SelectedClass::VecI64x4, 0)
    );
    assert!(lfe.reg_map.stack_slots.is_empty());
    let ofe = cmp_x(&ffe, None);
    assert!(ofe.direct_insns <= 165 && ofe.code_bytes.contains(&0xC4));
    chk_l(&ffe, &ofe.witness);
    assert!(
        ofe.witness
            .blocks
            .iter()
            .any(|b| b.instrs.iter().any(|i| matches!(
                i.op,
                MachineOp::SimdPack {
                    src_ty: I64,
                    dst_ty: I32,
                    saturating: false,
                    ..
                }
            )))
    );
    let even = [
        i64::from(i32::MAX),
        i64::from(i32::MIN),
        70_000_000_000,
        100,
        -70_000_000_000,
        i64::from(i32::MAX),
        i64::from(i32::MIN),
        42,
        1_000_000_000,
        -1_000_000_000,
        70_000_000_000,
        -17,
    ];
    let odd = [
        1,
        -1,
        70_000_000_000,
        -25,
        -70_000_000_000,
        0,
        0,
        -100,
        1_500_000_000,
        -1_500_000_000,
        -70_000_000_000,
        33,
    ];
    let (eb, ob) = (i64_bytes(&even), i64_bytes(&odd));
    for nb in [0usize, 1, 2, 3] {
        let ol = if nb == 0 { 4 } else { nb * 32 };
        let g = vv(
            &format!("ife_{nb}"),
            &ffe,
            vec![eb.clone(), ob.clone(), vec![0; ol]],
            vec![nb as i64],
            2,
            true,
        );
        if nb == 0 {
            assert_eq!(g, vec![0; 4]);
            continue;
        }
        let got = bytes_i32(&g);
        let mut exp = vec![0i32; nb * 8];
        for b in 0..nb {
            for l in 0..4 {
                let (a, d) = (even[b * 4 + l], odd[b * 4 + l]);
                exp[b * 8 + l] = (a + d).min(i64::from(i32::MAX)).max(i64::from(i32::MIN)) as i32;
                exp[b * 8 + 7 - l] =
                    (a - d).min(i64::from(i32::MAX)).max(i64::from(i32::MIN)) as i32;
            }
        }
        assert_eq!(got, exp);
        assert_eq!((got[0], got[1], got[2]), (i32::MAX, i32::MIN, i32::MAX));
        assert_ne!(got[0], (even[0] + odd[0]) as i32);
        if nb >= 2 {
            assert_eq!(got[8], i32::MIN);
        }
    }
    let fwr = mk_idct_variant(IdctMode::UnguardedRootCast);
    let owr = cmp_x(&fwr, None);
    chk_l(&fwr, &owr.witness);
    assert!(
        !owr.witness
            .blocks
            .iter()
            .any(|b| b.instrs.iter().any(|i| matches!(
                i.op,
                MachineOp::SimdPack {
                    saturating: true,
                    ..
                }
            )))
    );
    let gwr = bytes_i32(&vv(
        "iwr",
        &fwr,
        vec![eb.clone(), ob.clone(), vec![0; 64]],
        vec![2],
        2,
        true,
    ));
    let mut ewr = vec![0i32; 16];
    for b in 0..2 {
        for l in 0..4 {
            let (a, d) = (even[b * 4 + l], odd[b * 4 + l]);
            ewr[b * 8 + l] = (a + d) as i32;
            ewr[b * 8 + 7 - l] = (a - d) as i32;
        }
    }
    assert_eq!(gwr, ewr);
    assert_eq!((gwr[0], gwr[1]), (i32::MIN, i32::MAX));
    let fint = mk_idct_variant(IdctMode::UnguardedInteriorCast);
    assert!(
        !matches!(select_function(&fint, None, None, ArchProfile::X86_64Avx2), Ok(ref lf) if lf.primary_class == SelectedClass::VecI64x4)
    );
    let d70 = ValueDomain::range(-70_000_000_000, 70_000_000_000);
    let fig1 = batch_g1(
        "unguarded_interior_cast_scalar_wrap",
        vec![
            db(0, "even", false, I64, d70),
            db(1, "odd", false, I64, d70),
            db(2, "out", true, I64, I64.natural_domain()),
        ],
        vec![],
        4,
        |b, mut m, o, _| {
            let c1 = b.c(I64, 1);
            for l in 0..4i64 {
                let i = off_k(b, o, l);
                let s = b.add(I64, b.ld(I64, m, 0, i), b.ld(I64, m, 1, i));
                let r = b.add(I64, b.cast(b.cast(s, I32, true), I64, true), c1);
                m = b.st(m, 2, i, r);
            }
            m
        },
    );
    assert_eq!(sel_x(&fig1, None).primary_class, SelectedClass::Scalar64);
    let gint = bytes_i64(&vv(
        "iint",
        &fig1,
        vec![eb, ob, vec![0; 64]],
        vec![2],
        2,
        false,
    ));
    assert_eq!(
        gint,
        (0..8)
            .map(|i| i64::from((even[i] + odd[i]) as i32) + 1)
            .collect::<Vec<_>>()
    );
    assert_eq!(gint[0], i64::from(i32::MIN) + 1);
    // 3. cyclic_slice_acc unsigned u64 Z3 counterexample parity
    let (fc, swc) = build_cyclic_slice_acc(true, false);
    let lfc = sel_x(&fc, Some(&swc));
    assert_eq!(lfc.reg_map.spills, 0);
    let oc = cmp_x(&fc, Some(&swc));
    assert!(oc.code_bytes.contains(&0xC4));
    check_tcb(&fc, &swc, &oc.witness);
    let (z3_n, z3_xs) = (
        0x8000_0000_0000_0001_u64,
        [0xc145_052c_0000_0001_u64 as i64],
    );
    let exz = compile_x86_64_exec(
        &lfc,
        &exec_spec(vec![i64_bytes(&z3_xs)], vec![z3_n as i64], None),
    )
    .unwrap();
    check_tcb(&fc, &swc, &exz.witness);
    let gz = read_i64(&run_live_elf_exec("cyc_u64_z3", &exz.elf_bytes));
    let ez = z3_xs[0].wrapping_mul(3).wrapping_add(1);
    assert_eq!(ez, 0x43cf_0f84_0000_0004_u64 as i64);
    assert_ne!(gz, 0);
    assert_eq!(gz, ez);
    let xl: Vec<i64> = (1..=19).map(|k| k * 13 - 7).collect();
    let xlb = i64_bytes(&xl);
    let eall: i64 = xl.iter().map(|&x| x.wrapping_mul(3).wrapping_add(1)).sum();
    for (tag, nv, ev) in [
        ("n0", 0u64, 0),
        ("n_msb", 1u64 << 63, eall),
        ("n_max", u64::MAX, eall),
    ] {
        let ex = compile_x86_64_exec(&lfc, &exec_spec(vec![xlb.clone()], vec![nv as i64], None))
            .unwrap();
        check_tcb(&fc, &swc, &ex.witness);
        assert_eq!(
            read_i64(&run_live_elf_exec(&format!("cyc_u64_{tag}"), &ex.elf_bytes)),
            ev
        );
    }
}
