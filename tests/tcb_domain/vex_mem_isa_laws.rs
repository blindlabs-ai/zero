#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use zero::ir::AluKind::{Add, And, Or, Sub, Xor};
use zero::ir::ElemTy::{F32, I32, I64, MemToken, U8, U32};
use zero::ir::{
    AluKind, BufAccess, CmpKind, ElemTy, Function, MachineOperand, Op, PhysReg, ProofTier,
    ReducedState, RvsdgModule, ValueDomain,
};
use zero::tcb::{ZERO_TCB_SPEC_SHA256, verify_all};

use super::helpers::{
    Inst, LowRes, alu, bc, buf_decl, chk, dom, eq_x86, fn1, g, imm, ld, m_cmp, m_fma, m_hb, mi,
    mi_n, mov, nd, nop, p_add, p_c, p_he, p_ld, reg, ret, rm_avx2, ro_buf, rw_trace, single_safety,
    v, vreg,
};

fn vex_case(
    slen: Option<usize>,
    ty: ElemTy,
    br: PhysReg,
    cs: Vec<PhysReg>,
    ops: Vec<Inst>,
) -> LowRes {
    let mut f = Function::new("v0301_vex_mem_kernel");
    f.bufs.push(ro_buf(0, "src", ty, slen));
    let root = f.root_region;
    f.set_results(root, vec![]);
    let mut rm = rm_avx2(&[], 14, 16);
    (
        rm.buf_regs = BTreeMap::from([(0u8, br)]),
        rm.callee_saved = cs,
    );
    chk(&RvsdgModule::single(f), root, rm, ops)
}

fn enc_vex(
    vex3: bool,
    pp: u8,
    map: u8,
    w: u8,
    l: u8,
    opc: u8,
    r: u8,
    vvvv: u8,
    base: u8,
    idx: Option<(u8, u8)>,
    disp: i32,
) -> Vec<u8> {
    let mut out = Vec::new();
    let (rh, xh, bh) = (
        (r >> 3) & 1,
        idx.map_or(0, |(i, _)| (i >> 3) & 1),
        (base >> 3) & 1,
    );
    let b2 = ((w & 1) << 7) | ((!vvvv & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3);
    if !vex3 && xh == 0 && bh == 0 && map == 1 && w == 0 {
        out.extend_from_slice(&[0xC5, ((!rh & 1) << 7) | (b2 & 0x7F), opc]);
    } else {
        let b1 = ((!rh & 1) << 7) | ((!xh & 1) << 6) | ((!bh & 1) << 5) | (map & 0x1F);
        out.extend_from_slice(&[0xC4, b1, b2, opc]);
    }
    let (md, dlen) = if disp == 0 && (base & 7) != 5 {
        (0u8, 0)
    } else if i8::try_from(disp).is_ok() {
        (1, 1)
    } else {
        (2, 4)
    };
    if idx.is_some() || (base & 7) == 4 {
        let (si, sc) = idx.unwrap_or((4, 0));
        out.extend_from_slice(&[
            (md << 6) | ((r & 7) << 3) | 4,
            ((sc & 3) << 6) | ((si & 7) << 3) | (base & 7),
        ]);
    } else {
        out.push((md << 6) | ((r & 7) << 3) | (base & 7));
    }
    if dlen == 1 {
        out.push((disp as i8) as u8);
    } else if dlen == 4 {
        out.extend_from_slice(&disp.to_le_bytes());
    }
    out
}

fn zero_ymm(vr: u8) -> Inst {
    let (hi, m) = ((vr >> 3) & 1, 0xC0 | ((vr & 7) << 3) | (vr & 7));
    let b = if hi == 0 {
        vec![0xC5, ((!hi & 1) << 7) | ((!vr & 0x0F) << 3) | 5, 0xEF, m]
    } else {
        vec![
            0xC4,
            ((!hi & 1) << 7) | 64 | ((!hi & 1) << 5) | 1,
            ((!vr & 0x0F) << 3) | 5,
            0xEF,
            m,
        ]
    };
    bc(v(vr), 32, &b)
}

fn vex_end() -> [Inst; 2] {
    [nop("C5F877"), ret(&[])]
}
fn mem_op(buf: u8, index: Option<PhysReg>, disp: i32, elem_bytes: u8) -> MachineOperand {
    MachineOperand::Mem {
        buf,
        index,
        disp,
        elem_bytes,
    }
}

#[test]
fn positive_all_five_vex_mem_opcodes_and_sib_r12_r13_scaled() {
    for (name, kind, opc, elem_bytes, width_bits, buf_ty) in [
        ("vpor", Or, 0xEBu8, 1u8, 8, U8),
        ("vpxor", Xor, 0xEF, 1, 8, U8),
        ("vpand", And, 0xDB, 1, 8, U8),
        ("vpaddd", Add, 0xFE, 4, 32, I32),
    ] {
        for v3 in [false, true] {
            for l in [0u8, 1] {
                let b = enc_vex(v3, 1, 1, 0, l, opc, 0, 0, 7, None, 32);
                let mut ops = vec![
                    zero_ymm(0),
                    alu(
                        kind,
                        v(0),
                        v(0),
                        mem_op(0, None, 32, elem_bytes),
                        width_bits,
                        &b,
                    ),
                ];
                ops.extend(vex_end());
                let res = vex_case(Some(64), buf_ty, g(4), vec![], ops);
                assert!(res.is_ok(), "{name} v3={v3} l={l}: {res:?}");
            }
        }
    }
    for v3 in [false, true] {
        for l in [0u8, 1] {
            let b = enc_vex(v3, 1, 1, 0, l, 0x74, 1, 0, 7, None, 0);
            let mut ops = vec![
                zero_ymm(0),
                mi(m_cmp(CmpKind::Eq, v(1), v(0), mem_op(0, None, 0, 1)), &b),
            ];
            ops.extend(vex_end());
            assert!(vex_case(Some(32), U8, g(4), vec![], ops).is_ok());
        }
    }

    let chk_sib = |name: &str, slen, ty, br, cs, mut ops: Vec<Inst>| {
        ops.extend(vex_end());
        let res = vex_case(slen, ty, br, cs, ops);
        assert!(res.is_ok(), "{name}: {res:?}");
    };
    let b1 = enc_vex(true, 1, 1, 0, 1, 0xEB, 0, 0, 12, None, 0);
    let b2 = enc_vex(true, 1, 1, 0, 1, 0xEB, 0, 0, 7, Some((12, 0)), 0);
    let b3 = enc_vex(true, 1, 1, 0, 1, 0xFE, 9, 8, 13, None, 0);
    let b4 = enc_vex(false, 1, 1, 0, 1, 0xFE, 0, 0, 7, Some((1, 2)), 256);
    let b5 = enc_vex(false, 1, 1, 0, 1, 0xEB, 0, 0, 7, Some((2, 0)), 0);
    chk_sib(
        "r12_base",
        Some(64),
        U8,
        g(10),
        vec![g(10)],
        vec![
            zero_ymm(0),
            alu(Or, v(0), v(0), mem_op(0, None, 0, 1), 8, &b1),
        ],
    );
    chk_sib(
        "r12_idx",
        Some(64),
        U8,
        g(4),
        vec![g(10)],
        vec![
            zero_ymm(0),
            mov(g(10), imm(32), "41BC20000000"),
            alu(Or, v(0), v(0), mem_op(0, Some(g(10)), 0, 1), 8, &b2),
        ],
    );
    chk_sib(
        "r13_base",
        Some(16),
        U32,
        g(11),
        vec![g(11)],
        vec![
            zero_ymm(8),
            alu(Add, v(9), v(8), mem_op(0, None, 0, 4), 32, &b3),
        ],
    );
    chk_sib(
        "scaled_u32",
        None,
        U32,
        g(4),
        vec![],
        vec![
            zero_ymm(0),
            mov(g(1), imm(8), "B908000000"),
            alu(Add, v(0), v(0), mem_op(0, Some(g(1)), 256, 4), 32, &b4),
        ],
    );
    chk_sib(
        "dyn_u8",
        None,
        U8,
        g(4),
        vec![],
        vec![
            zero_ymm(0),
            mov(g(2), imm(0), "BA00000000"),
            alu(Or, v(0), v(0), mem_op(0, Some(g(2)), 0, 1), 8, &b5),
        ],
    );
}

#[test]
fn vex_mem_negative_knockouts_header_modrm_sib_and_bounds() {
    let run = |slen, idx_s: Option<(PhysReg, &str)>, m, k, h: &str| {
        let mut ops = vec![zero_ymm(0)];
        if let Some((r, ib)) = idx_s {
            ops.push(mov(r, imm(33), ib));
        }
        ops.push(alu(k, v(0), v(0), m, 8, h));
        ops.extend(vex_end());
        vex_case(slen, U8, g(4), vec![], ops)
    };
    let (vm, neg, scr) = (
        mem_op(0, None, 0, 1),
        mem_op(0, None, -1, 1),
        mem_op(u8::MAX, None, 0, 1),
    );
    let ok = run(Some(64), None, vm, Or, "C5FDEB07");
    assert!(ok.is_ok());

    let bads: [(&str, AluKind, MachineOperand, &str); 19] = [
        ("md=3 on Mem", Or, vm, "C5FDEBC0"),
        ("md!=3 on Reg", Or, vreg(0), "C5FDEB07"),
        ("EVEX", Or, vm, "62F17D28EB07"),
        ("pp=0", Or, vm, "C5FCEB07"),
        ("map=2", Or, vm, "C4E27DEB07"),
        ("W=1", Or, vm, "C4E1FDEB07"),
        ("0xFA Mem", Sub, vm, "C5FDFA07"),
        ("Xor/0xEB", Xor, vm, "C5FDEB07"),
        ("reg!=dst", Or, vm, "C5FDEB0F"),
        ("vvvv!=lhs", Or, vm, "C5F5EB07"),
        ("RIP-rel", Or, vm, "C5FDEB0500000000"),
        ("SIB no-base", Or, vm, "C5FDEB042500000000"),
        ("SIB scale!=0", Or, vm, "C5FDEB0467"),
        ("RSP base", Or, vm, "C5FDEB0424"),
        ("RSI base", Or, vm, "C5FDEB06"),
        ("scratch buf", Or, scr, "C5FDEB07"),
        ("neg disp", Or, neg, "C5FDEB47FF"),
        ("0x90 NOP", Or, vm, "90"),
        ("trailing", Or, vm, "C5FDEB0790"),
    ];
    bads.into_iter().for_each(|(l, k, m, h)| {
        let r = run(Some(64), None, m, k, h);
        assert!(r.is_err() && r.is_ok() != ok.is_ok(), "{l}");
    });

    let (m32, m33) = (mem_op(0, None, 32, 1), mem_op(0, None, 33, 1));
    assert!(
        run(Some(64), None, m32, Or, "C5FDEB4720").is_ok()
            && run(Some(64), None, m33, Or, "C5FDEB4721").is_err()
    );
    assert!(
        run(Some(48), None, m32, Or, "C5F9EB4720").is_ok()
            && run(Some(48), None, m32, Or, "C5FDEB4720").is_err()
    );

    let idx_m = mem_op(0, Some(g(1)), 0, 1);
    assert!(
        run(
            Some(64),
            Some((g(1), "B921000000")),
            idx_m,
            Or,
            "C5FDEB040F"
        )
        .is_err()
    );
    let mut cne = vec![
        zero_ymm(0),
        mi(m_cmp(CmpKind::Ne, v(1), v(0), vm), "C5FD740F"),
    ];
    cne.extend(vex_end());
    assert!(
        vex_case(Some(64), U8, g(4), vec![], cne).is_err()
            && run(None, None, neg, Or, "C5FDEB47FF").is_err()
    );
}

#[test]
fn ks3_vex_constant_length_mutations_evex_and_proof_tier() {
    let mut f = Function::new("ks3_avx2_fma_kernel");
    f.bufs.push(ro_buf(0, "src", F32, Some(16)));
    let x = f.add_param("x", I64, dom(0, 8));
    f.return_tys = vec![F32];
    let r = f.root_region;
    let (mem, c0) = (f.push_node(r, MemToken, Op::MemInit), p_c(&mut f, r, 0));
    let (ldn, bcn) = (
        p_ld(&mut f, r, F32, mem, 0, c0),
        f.push_node(r, F32, Op::ConstF32(1.0f32.to_bits())),
    );
    let add = f.push_node(r, I32, Op::Add(x, c0));
    let fma = f.push_node(r, F32, Op::Fma(ldn, bcn, add));
    f.set_results(r, vec![fma]);

    let mut rm = rm_avx2(
        &[
            (x, g(0)),
            (ldn, v(0)),
            (bcn, v(1)),
            (add, v(2)),
            (fma, v(0)),
        ],
        2,
        3,
    );
    rm.buf_regs.insert(0, g(7));
    let m = RvsdgModule::single(f);
    let mk = |ab: &str, fb: &str| {
        vec![
            nd(ld(v(0), 0, imm(0), F32, "C4E27D1807"), ldn),
            nd(bc(v(1), 8, "C4E27D180F"), bcn),
            nd(alu(Add, v(2), v(0), vreg(1), 32, ab), add),
            mi_n(m_fma(v(0), v(1), v(2), v(0)), fma, fb),
            ret(&[v(0)]),
        ]
    };

    let ((vp, vf), (ea, ef)) = (("C5FDFED1", "C4E275B8C2"), ("62F17C4858D1", "62F27548B8C2"));
    assert!(
        chk(&m, r, rm.clone(), mk(vp, vf)).is_ok() && chk(&m, r, rm.clone(), mk(ea, ef)).is_ok()
    );

    let muts = [
        ("ks3_a_vpsubd", "C5FDFAD1", vf),
        ("ks3_b_vfnmadd", vp, "C4E275BCC2"),
        ("ks3_c_0x18_fma", vp, "C4E27D18C2"),
        ("ks3_d1_vvvv", vp, "C4E27DB8C2"),
        ("ks3_d2_rm", vp, "C4E275B8C3"),
        ("evex_vsubps", "62F17C485CD1", ef),
        ("evex_vfnmadd", ea, "62F27548BCC2"),
    ];
    muts.into_iter()
        .for_each(|(n, ab, fb)| assert!(chk(&m, r, rm.clone(), mk(ab, fb)).is_err(), "{n}"));

    let tier = |mode: u8| -> ProofTier {
        let (mut kf, kr, px) = fn1(
            "tier_probe",
            if mode == 1 { F32 } else { I64 },
            ValueDomain::top(),
        );
        let out = match mode {
            0 => p_add(&mut kf, kr, px, px),
            1 => {
                let kc = kf.push_node(kr, F32, Op::ConstF32(1.0f32.to_bits()));
                kf.push_node(kr, F32, Op::Fma(px, kc, px))
            }
            _ => {
                let km = kf.push_node(kr, MemToken, Op::MemInit);
                let _ = p_he(&mut kf, kr, 1, km, vec![px]);
                px
            }
        };
        kf.set_results(kr, vec![out]);
        let mut st = ReducedState::top();
        kf.nodes
            .iter()
            .for_each(|n| st.meet_domain(n.id, ValueDomain::top()));
        let safety = single_safety(&kf.name, kr, st.clone(), st);
        let krm = rm_avx2(
            &[(px, g(0)), (out, if mode == 1 { v(0) } else { g(0) })],
            1,
            usize::from(mode == 1),
        );
        let ops = match mode {
            0 => vec![
                nd(alu(Add, g(0), g(0), reg(0), 64, "4801C0"), out),
                ret(&[g(0)]),
            ],
            1 => vec![
                bc(v(0), 8, "C5FC57C0"),
                mi_n(m_fma(v(0), v(0), v(0), v(0)), out, "C4E27DB8C0"),
                ret(&[v(0)]),
            ],
            _ => vec![mi(m_hb(1, vec![g(0)]), "90"), ret(&[g(0)])],
        };
        let (km, eq) = (RvsdgModule::single(kf), eq_x86(kr, krm, ops));
        let ver = verify_all(&km, &km, &safety, &rw_trace(Vec::new()), &eq).expect("tier");
        assert!(
            ver.trust_boundary.vex_opcode_checked
                && ver.trust_boundary.tcb_spec_sha256 == ZERO_TCB_SPEC_SHA256
        );
        ver.proof_tier
    };
    assert_eq!(
        (tier(0), tier(1), tier(2)),
        (
            ProofTier::BitExactQFBV,
            ProofTier::FloatApproxSafety,
            ProofTier::MirBarrierSafety
        )
    );
}

#[test]
fn ks3_sub_imm0_lone_vpxor_rejected() {
    let mut f = Function::new("ks3_sub_imm0_neg");
    f.bufs.push(buf_decl(
        0,
        "src",
        BufAccess::ReadOnly,
        I32,
        8,
        Some(8),
        true,
        0,
    ));
    f.return_tys = vec![I32];
    let r = f.root_region;
    let (mem, c0) = (f.push_node(r, MemToken, Op::MemInit), p_c(&mut f, r, 0));
    let ldn = p_ld(&mut f, r, I32, mem, 0, c0);
    let neg = f.push_node(r, I32, Op::Neg(ldn));
    f.set_results(r, vec![neg]);

    let mut rm = rm_avx2(&[(ldn, v(0)), (neg, v(2))], 1, 4);
    rm.buf_regs.insert(0, g(7));
    let m = RvsdgModule::single(f);
    let (sub, load) = (
        |h: &str| nd(alu(Sub, v(2), v(0), imm(0), 32, h), neg),
        || nd(ld(v(0), 0, imm(0), I32, "C5FE6F07"), ldn),
    );
    let ok = chk(
        &m,
        r,
        rm.clone(),
        vec![load(), sub("C5E5EFDB"), sub("C5E5FAD0"), ret(&[v(2)])],
    );
    let bad = chk(&m, r, rm, vec![load(), sub("C5EDEFD2"), ret(&[v(2)])]);
    assert!(ok.is_ok() && bad.is_err() && ok.is_ok() != bad.is_ok());
}
