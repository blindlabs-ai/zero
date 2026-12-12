#![forbid(unsafe_code)]

//! V0.5.0 Path A Lane PA2a Z3 Translation-Validation Laws:
//! - `vblendvps (0x4A)`: 32-bit sign-bit lane select (`imm8[3:0] == 0`), matching `vpcmpgtd`
//!   mask (`UNSAT`), catching wrong mask reg / swapped operands (`SAT`), and rejecting
//!   non-zero `imm8[3:0]`.
//! - `vpblendw (0x0E)`: 16-bit word select (`imm8 = 0x55` repeated per 128-bit lane for `L=1`),
//!   matching `(x << 16) | (buf[k] & 0xFFFF)` on BOTH `Reg` and `[rdx]` `Mem` operands (`UNSAT`),
//!   and catching any flipped `imm8` bit (`SAT`).
//! - `[rip+disp32]` trailing const-pool loads (`vpbroadcastd 0x58` 4B, `vpand 0xDB` 16B/32B):
//!   concrete Z3 bitvector from `code_bytes[target_pc..target_pc + total_bytes]` with
//!   `target_pc >= code_len`, SplitMix64 counterfactual `const_a != const_b`, 1-bit flip
//!   inside trailing constant pool -> `SAT`, and hostile rejections (`target_pc < code_len`,
//!   out-of-bounds end, `VEX.B != 0`, and non-allowlisted `[rip+disp32]` opcodes).

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::ir::{
    ArchProfile, BinaryFormat, BinaryLayout, BufAccess, BufDecl, CmpKind, ElemTy, EquivWitness,
    Function, Op, PhysReg, RegMap,
};
use zero::tv::{TvError, TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_MS: u64 = 20_000;
const RDI: u8 = 7;
const RSI: u8 = 6;
const RDX: u8 = 2;
const RCX: u8 = 1;
const R8: u8 = 8;

fn static_buf(id: u8, name: &str, access: BufAccess, elem_ty: ElemTy, len: usize) -> BufDecl {
    BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 1,
        static_len: Some(len),
        domain: elem_ty.natural_domain(),
        pre_init: access == BufAccess::ReadOnly,
        alias_group: 0,
    }
}

fn make_witness(bufs: &[(u8, u8)], code_len: usize, const_pool_len: usize) -> EquivWitness {
    let buf_regs = bufs
        .iter()
        .map(|&(id, gpr)| (id, PhysReg::gpr(gpr)))
        .collect();
    EquivWitness {
        profile: PROF,
        reg_map: RegMap {
            profile: PROF,
            buf_regs,
            ..RegMap::default()
        },
        blocks: Vec::new(),
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Exec,
            entry_offset: 0,
            code_offset: 0,
            code_len,
            const_pool_len,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: Vec::new(),
    }
}

fn assert_z3_unsat(tag: &str, func: &Function, eq: &EquivWitness, bytes: &[u8]) {
    let rep = verify_emitted_kernel_bytes(func, eq, bytes, None, Z3_MS)
        .unwrap_or_else(|e| panic!("{tag}: unexpected TV error: {e:?}"));
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected UNSAT"
    );
}

fn assert_z3_sat(tag: &str, func: &Function, eq: &EquivWitness, bytes: &[u8]) {
    let rep = verify_emitted_kernel_bytes(func, eq, bytes, None, Z3_MS)
        .unwrap_or_else(|e| panic!("{tag}: unexpected TV error: {e:?}"));
    match rep.verdict {
        TvVerdict::Counterexample(m) => assert!(!m.is_empty(), "{tag}: empty SAT model"),
        other => panic!("{tag}: expected Counterexample (SAT), got {other:?}"),
    }
}

fn push_vex3(
    out: &mut Vec<u8>,
    map: u8,
    pp: u8,
    l: u8,
    w: u8,
    vvvv: u8,
    opc: u8,
    r: u8,
    b: u8,
    modrm: u8,
) {
    let b1 = ((!((r >> 3) & 1) & 1) << 7) | 0x40 | ((!((b >> 3) & 1) & 1) << 5) | (map & 0x1F);
    let b2 = ((w & 1) << 7) | ((!vvvv & 0xF) << 3) | ((l & 1) << 2) | (pp & 3);
    out.extend_from_slice(&[0xC4, b1, b2, opc, modrm]);
}

fn emit_rip_const_insn(
    out: &mut Vec<u8>,
    map: u8,
    pp: u8,
    l: u8,
    vvvv: u8,
    opc: u8,
    dst: u8,
    target_pc: usize,
) {
    let modrm = ((dst & 7) << 3) | 5;
    push_vex3(out, map, pp, l, 0, vvvv, opc, dst, 0, modrm);
    let insn_end = out.len() + 4;
    let disp = i32::try_from(target_pc as isize - insn_end as isize).expect("disp32 fits");
    out.extend_from_slice(&disp.to_le_bytes());
}

fn build_vblendvps_ir(lanes: usize) -> Function {
    let mut f = Function::new("vblendvps_sign_select");
    let a = f.add_buf(static_buf(0, "a", BufAccess::ReadOnly, ElemTy::I32, lanes));
    let b = f.add_buf(static_buf(1, "b", BufAccess::ReadOnly, ElemTy::I32, lanes));
    let t = f.add_buf(static_buf(2, "t", BufAccess::ReadOnly, ElemTy::I32, lanes));
    let fv = f.add_buf(static_buf(3, "f", BufAccess::ReadOnly, ElemTy::I32, lanes));
    let out = f.add_buf(static_buf(
        4,
        "out",
        BufAccess::MutNoAlias,
        ElemTy::I32,
        lanes,
    ));
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    for k in 0..lanes {
        let idx = f.push_node(r, ElemTy::I64, Op::ConstInt(k as i64));
        let va = f.push_node(r, ElemTy::I32, Op::Load { mem, buf: a, idx });
        let vb = f.push_node(r, ElemTy::I32, Op::Load { mem, buf: b, idx });
        let vt = f.push_node(r, ElemTy::I32, Op::Load { mem, buf: t, idx });
        let vf = f.push_node(r, ElemTy::I32, Op::Load { mem, buf: fv, idx });
        let cond = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Gt, va, vb));
        let sel = f.push_node(
            r,
            ElemTy::I32,
            Op::Select {
                cond,
                t_val: vt,
                f_val: vf,
            },
        );
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: out,
                idx,
                val: sel,
            },
        );
    }
    f.set_results(r, Vec::new());
    f.validate().expect("valid vblendvps IR");
    f
}

fn build_vpblendw_ir(lanes: usize) -> Function {
    let mut f = Function::new("vpblendw_pack_u16");
    let x = f.add_buf(static_buf(0, "x", BufAccess::ReadOnly, ElemTy::U32, lanes));
    let _unused = f.add_buf(static_buf(
        1,
        "pad",
        BufAccess::ReadOnly,
        ElemTy::U32,
        lanes,
    ));
    let buf = f.add_buf(static_buf(
        2,
        "buf",
        BufAccess::ReadOnly,
        ElemTy::U32,
        lanes,
    ));
    let out = f.add_buf(static_buf(
        3,
        "out",
        BufAccess::MutNoAlias,
        ElemTy::U32,
        lanes,
    ));
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c16 = f.push_node(r, ElemTy::U32, Op::ConstInt(16));
    let c_mask = f.push_node(r, ElemTy::U32, Op::ConstInt(0xFFFF));
    for k in 0..lanes {
        let idx = f.push_node(r, ElemTy::I64, Op::ConstInt(k as i64));
        let vx = f.push_node(r, ElemTy::U32, Op::Load { mem, buf: x, idx });
        let vb = f.push_node(r, ElemTy::U32, Op::Load { mem, buf, idx });
        let hi = f.push_node(r, ElemTy::U32, Op::Shl(vx, c16));
        let lo = f.push_node(r, ElemTy::U32, Op::BitAnd(vb, c_mask));
        let combined = f.push_node(r, ElemTy::U32, Op::BitOr(hi, lo));
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: out,
                idx,
                val: combined,
            },
        );
    }
    f.set_results(r, Vec::new());
    f.validate().expect("valid vpblendw IR");
    f
}

fn build_rip_const_ir(lanes: usize, add_const: u32, and_masks: &[u32]) -> Function {
    assert_eq!(and_masks.len(), lanes);
    let mut f = Function::new("rip_const_pool_kernel");
    let src = f.add_buf(static_buf(
        0,
        "src",
        BufAccess::ReadOnly,
        ElemTy::U32,
        lanes,
    ));
    let out = f.add_buf(static_buf(
        1,
        "out",
        BufAccess::MutNoAlias,
        ElemTy::U32,
        lanes,
    ));
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c_add = f.push_node(r, ElemTy::U32, Op::ConstInt(i64::from(add_const)));
    for (k, &m) in and_masks.iter().enumerate() {
        let idx = f.push_node(r, ElemTy::I64, Op::ConstInt(k as i64));
        let vx = f.push_node(r, ElemTy::U32, Op::Load { mem, buf: src, idx });
        let added = f.push_node(r, ElemTy::U32, Op::Add(vx, c_add));
        let c_and = f.push_node(r, ElemTy::U32, Op::ConstInt(i64::from(m)));
        let masked = f.push_node(r, ElemTy::U32, Op::BitAnd(added, c_and));
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: out,
                idx,
                val: masked,
            },
        );
    }
    f.set_results(r, Vec::new());
    f.validate().expect("valid rip_const IR");
    f
}

#[test]
fn law1_vblendvps_0x4a_sign_select_unsat_and_knockouts() {
    let f = build_vblendvps_ir(8);
    let eq = make_witness(&[(0, RDI), (1, RSI), (2, RDX), (3, RCX), (4, R8)], 0, 0);

    // Reg form: vblendvps ymm5, ymm3 (f), ymm2 (t), ymm4 (mask)
    let mut code = Vec::new();
    // vmovdqu ymm0..3 from [rdi], [rsi], [rdx], [rcx]
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]); // ymm0 <- [rdi]
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x0E]); // ymm1 <- [rsi]
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x12]); // ymm2 <- [rdx]
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x19]); // ymm3 <- [rcx]
    // vpcmpgtd ymm4, ymm0, ymm1 (map=1, pp=1, l=1, vvvv=0, opc=0x66, reg=4, rm=1)
    code.extend_from_slice(&[0xC5, 0xFD, 0x66, 0xE1]);
    let vblend_off = code.len();
    // vblendvps ymm5, ymm3, ymm2, ymm4 (map=3, pp=1, w=0, l=1, vvvv=3, opc=0x4A, reg=5, rm=2, imm=0x40)
    push_vex3(&mut code, 3, 1, 1, 0, 3, 0x4A, 5, 0, 0xC0 | (5 << 3) | 2);
    code.push(0x40);
    // vmovdqu [r8], ymm5
    push_vex3(&mut code, 1, 2, 1, 0, 0, 0x7F, 5, R8, 5 << 3);
    code.push(0xC3);

    assert_z3_unsat("vblendvps_reg", &f, &eq, &code);

    // Negative 1: wrong mask reg in imm8[7:4] (ymm5 instead of ymm4 -> flip bit 4) -> SAT
    let mut bad_mask = code.clone();
    bad_mask[vblend_off + 5] ^= 0x10;
    assert_z3_sat("vblendvps_wrong_mask_reg", &f, &eq, &bad_mask);

    // Negative 2: swapped operand bit in modrm.rm (flip bit 0 -> ymm3 instead of ymm2) -> SAT
    let mut bad_rm = code.clone();
    bad_rm[vblend_off + 4] ^= 0x01;
    assert_z3_sat("vblendvps_wrong_rm", &f, &eq, &bad_rm);

    // Negative 3: non-zero imm8[3:0] MUST be rejected at decode time
    let mut bad_imm_lo = code.clone();
    bad_imm_lo[vblend_off + 5] |= 0x01;
    let err = verify_emitted_kernel_bytes(&f, &eq, &bad_imm_lo, None, Z3_MS).unwrap_err();
    assert!(
        matches!(err, TvError::UnsupportedIr(_)),
        "expected UnsupportedIr for vblendvps imm8[3:0] != 0, got {err:?}"
    );

    // Mem form: vblendvps ymm5, ymm3, [rdx], ymm4
    let mut mem_code = Vec::new();
    mem_code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]); // ymm0 <- [rdi]
    mem_code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x0E]); // ymm1 <- [rsi]
    mem_code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x19]); // ymm3 <- [rcx]
    mem_code.extend_from_slice(&[0xC5, 0xFD, 0x66, 0xE1]); // vpcmpgtd ymm4, ymm0, ymm1
    let mem_blend_off = mem_code.len();
    push_vex3(&mut mem_code, 3, 1, 1, 0, 3, 0x4A, 5, 0, (5 << 3) | RDX);
    mem_code.push(0x40);
    push_vex3(&mut mem_code, 1, 2, 1, 0, 0, 0x7F, 5, R8, 5 << 3);
    mem_code.push(0xC3);

    assert_z3_unsat("vblendvps_mem", &f, &eq, &mem_code);
    let mut bad_mem_mask = mem_code;
    bad_mem_mask[mem_blend_off + 5] ^= 0x20;
    assert_z3_sat("vblendvps_mem_wrong_mask", &f, &eq, &bad_mem_mask);
}

#[test]
fn law2_vpblendw_0x0e_reg_and_mem_unsat_and_knockouts() {
    let f256 = build_vpblendw_ir(8);
    let eq = make_witness(&[(0, RDI), (1, RSI), (2, RDX), (3, RCX)], 0, 0);

    // Mem form (L=1): vpblendw ymm1, ymm0, [rdx], 0x55
    let mut mem_code = Vec::new();
    mem_code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]); // vmovdqu ymm0, [rdi]
    mem_code.extend_from_slice(&[0xC5, 0xFD, 0x72, 0xF0, 16]); // vpslld ymm0, ymm0, 16
    let mem_imm_off = mem_code.len() + 5;
    push_vex3(&mut mem_code, 3, 1, 1, 0, 0, 0x0E, 1, 0, (1 << 3) | RDX);
    mem_code.push(0x55);
    mem_code.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x09]); // vmovdqu [rcx], ymm1
    mem_code.push(0xC3);

    assert_z3_unsat("vpblendw_mem_256", &f256, &eq, &mem_code);
    for bit in [0x01u8, 0x02, 0x40] {
        let mut flipped = mem_code.clone();
        flipped[mem_imm_off] ^= bit;
        assert_z3_sat(
            &format!("vpblendw_mem_256_flip_{bit:#04x}"),
            &f256,
            &eq,
            &flipped,
        );
    }

    // Reg form (L=1): vpblendw ymm1, ymm0, ymm2, 0x55
    let mut reg_code = Vec::new();
    reg_code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]); // vmovdqu ymm0, [rdi]
    reg_code.extend_from_slice(&[0xC5, 0xFD, 0x72, 0xF0, 16]); // vpslld ymm0, ymm0, 16
    reg_code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x12]); // vmovdqu ymm2, [rdx]
    let reg_imm_off = reg_code.len() + 5;
    push_vex3(
        &mut reg_code,
        3,
        1,
        1,
        0,
        0,
        0x0E,
        1,
        0,
        0xC0 | (1 << 3) | 2,
    );
    reg_code.push(0x55);
    reg_code.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x09]); // vmovdqu [rcx], ymm1
    reg_code.push(0xC3);

    assert_z3_unsat("vpblendw_reg_256", &f256, &eq, &reg_code);
    let mut flipped_reg = reg_code;
    flipped_reg[reg_imm_off] ^= 0x04;
    assert_z3_sat("vpblendw_reg_256_flip_0x04", &f256, &eq, &flipped_reg);

    // L=0 (128-bit XMM) form: vpblendw xmm1, xmm0, [rdx], 0x55
    let f128 = build_vpblendw_ir(4);
    let mut xmm_code = Vec::new();
    xmm_code.extend_from_slice(&[0xC5, 0xFA, 0x6F, 0x07]); // vmovdqu xmm0, [rdi]
    xmm_code.extend_from_slice(&[0xC5, 0xF9, 0x72, 0xF0, 16]); // vpslld xmm0, xmm0, 16
    let xmm_imm_off = xmm_code.len() + 5;
    push_vex3(&mut xmm_code, 3, 1, 0, 0, 0, 0x0E, 1, 0, (1 << 3) | RDX);
    xmm_code.push(0x55);
    xmm_code.extend_from_slice(&[0xC5, 0xFA, 0x7F, 0x09]); // vmovdqu [rcx], xmm1
    xmm_code.push(0xC3);

    assert_z3_unsat("vpblendw_mem_128", &f128, &eq, &xmm_code);
    let mut flipped_xmm = xmm_code;
    flipped_xmm[xmm_imm_off] ^= 0x80;
    assert_z3_sat("vpblendw_mem_128_flip_0x80", &f128, &eq, &flipped_xmm);
}

#[test]
fn law3_rip_const_pool_vpbroadcastd_and_vpand_unsat_and_knockouts() {
    let mut seed = 0x5A17_C0DE_900D_BEEFu64;
    let const_a = (splitmix64(&mut seed) as u32) | 1;
    let mut const_b = splitmix64(&mut seed) as u32;
    if const_b == const_a {
        const_b ^= 1;
    }
    assert_ne!(
        const_a, const_b,
        "SplitMix64 counterfactual constants must differ"
    );

    let mut masks_256 = [0u32; 8];
    for slot in &mut masks_256 {
        *slot = splitmix64(&mut seed) as u32;
    }
    let f256 = build_rip_const_ir(8, const_a, &masks_256);

    // Emit instructions with placeholder disp32, then append 32B-aligned const pool.
    let mut code = Vec::new();
    code.extend_from_slice(&[0xC5, 0xFE, 0x6F, 0x07]); // vmovdqu ymm0, [rdi]
    let bcast_off = code.len();
    emit_rip_const_insn(&mut code, 2, 1, 1, 0, 0x58, 1, 0); // vpbroadcastd ymm1, [rip+disp32]
    code.extend_from_slice(&[0xC5, 0xFD, 0xFE, 0xC1]); // vpaddd ymm0, ymm0, ymm1
    let vpand_off = code.len();
    emit_rip_const_insn(&mut code, 1, 1, 1, 0, 0xDB, 0, 0); // vpand ymm0, ymm0, [rip+disp32]
    code.extend_from_slice(&[0xC5, 0xFE, 0x7F, 0x06]); // vmovdqu [rsi], ymm0
    code.push(0xC3); // ret
    let code_len = code.len();

    while code.len() % 32 != 0 {
        code.push(0xCC);
    }
    let mask_pool_off = code.len();
    for m in masks_256 {
        code.extend_from_slice(&m.to_le_bytes());
    }
    let bcast_pool_off = code.len();
    code.extend_from_slice(&const_a.to_le_bytes());

    let patch_disp32 = |buf: &mut [u8], insn_off: usize, target_pc: usize| {
        let disp_off = insn_off + 5;
        let insn_end = insn_off + 9;
        let disp = i32::try_from(target_pc as isize - insn_end as isize).unwrap();
        buf[disp_off..disp_off + 4].copy_from_slice(&disp.to_le_bytes());
    };
    patch_disp32(&mut code, bcast_off, bcast_pool_off);
    patch_disp32(&mut code, vpand_off, mask_pool_off);

    let eq = make_witness(&[(0, RDI), (1, RSI)], code_len, code.len() - code_len);
    assert_z3_unsat("rip_const_256", &f256, &eq, &code);

    // SplitMix64 counterfactual: IR built with const_b != const_a MUST fail (SAT)
    let f_counterfactual = build_rip_const_ir(8, const_b, &masks_256);
    assert_z3_sat(
        "rip_const_splitmix64_counterfactual",
        &f_counterfactual,
        &eq,
        &code,
    );

    // 1-bit flip INSIDE 4B vpbroadcastd pool entry -> SAT
    let mut flip_bcast = code.clone();
    flip_bcast[bcast_pool_off + 2] ^= 0x08;
    assert_z3_sat("rip_const_flip_vpbroadcastd_pool", &f256, &eq, &flip_bcast);

    // 1-bit flip INSIDE 32B vpand pool entry (low byte and high byte) -> SAT
    for delta in [0usize, 31] {
        let mut flip_vpand = code.clone();
        flip_vpand[mask_pool_off + delta] ^= 0x01;
        assert_z3_sat(
            &format!("rip_const_flip_vpand_pool_{delta}"),
            &f256,
            &eq,
            &flip_vpand,
        );
    }

    // L=0 (128-bit, 16B) vpand [rip+disp32] + 1-bit pool flip -> UNSAT then SAT
    let masks_128 = &masks_256[..4];
    let f128 = build_rip_const_ir(4, const_a, masks_128);
    let mut code128 = Vec::new();
    code128.extend_from_slice(&[0xC5, 0xFA, 0x6F, 0x07]); // vmovdqu xmm0, [rdi]
    let b128_off = code128.len();
    emit_rip_const_insn(&mut code128, 2, 1, 0, 0, 0x58, 1, 0);
    code128.extend_from_slice(&[0xC5, 0xF9, 0xFE, 0xC1]); // vpaddd xmm0, xmm0, xmm1
    let a128_off = code128.len();
    emit_rip_const_insn(&mut code128, 1, 1, 0, 0, 0xDB, 0, 0);
    code128.extend_from_slice(&[0xC5, 0xFA, 0x7F, 0x06]); // vmovdqu [rsi], xmm0
    code128.push(0xC3);
    let code_len128 = code128.len();
    while code128.len() % 16 != 0 {
        code128.push(0xCC);
    }
    let mask128_off = code128.len();
    for &m in masks_128 {
        code128.extend_from_slice(&m.to_le_bytes());
    }
    let bcast128_off = code128.len();
    code128.extend_from_slice(&const_a.to_le_bytes());
    patch_disp32(&mut code128, b128_off, bcast128_off);
    patch_disp32(&mut code128, a128_off, mask128_off);
    let eq128 = make_witness(
        &[(0, RDI), (1, RSI)],
        code_len128,
        code128.len() - code_len128,
    );
    assert_z3_unsat("rip_const_128", &f128, &eq128, &code128);
    let mut flip_128 = code128.clone();
    flip_128[mask128_off + 15] ^= 0x80;
    assert_z3_sat("rip_const_128_flip", &f128, &eq128, &flip_128);

    // Hostile 1: target_pc < code_len (reading code bytes as constants!) -> LoweringStructure Err
    let mut before_code_len = code.clone();
    patch_disp32(&mut before_code_len, bcast_off, code_len - 4);
    let err_before =
        verify_emitted_kernel_bytes(&f256, &eq, &before_code_len, None, Z3_MS).unwrap_err();
    assert!(
        matches!(err_before, TvError::LoweringStructure(_)),
        "expected LoweringStructure for target_pc < code_len, got {err_before:?}"
    );

    // Hostile 2: target_pc + total_bytes > code_bytes.len() -> LoweringStructure Err
    let mut oob = code.clone();
    patch_disp32(&mut oob, vpand_off, code.len() - 16);
    let err_oob = verify_emitted_kernel_bytes(&f256, &eq, &oob, None, Z3_MS).unwrap_err();
    assert!(
        matches!(err_oob, TvError::LoweringStructure(_)),
        "expected LoweringStructure for OOB RipConst, got {err_oob:?}"
    );

    // Hostile 3: VEX.B != 0 on [rip+disp32] -> UnsupportedIr Err
    let mut bad_vex_b = code.clone();
    bad_vex_b[vpand_off + 1] ^= 0x20;
    let err_b = verify_emitted_kernel_bytes(&f256, &eq, &bad_vex_b, None, Z3_MS).unwrap_err();
    assert!(
        matches!(err_b, TvError::UnsupportedIr(_)),
        "expected UnsupportedIr for VEX.B != 0 RipConst, got {err_b:?}"
    );

    // Hostile 4: [rip+disp32] on disallowed opcode (vmovdqu 0x6F) -> UnsupportedIr Err
    let mut bad_opc = Vec::new();
    emit_rip_const_insn(&mut bad_opc, 1, 2, 1, 0, 0x6F, 0, 32);
    bad_opc.push(0xC3);
    while bad_opc.len() < 64 {
        bad_opc.push(0xCC);
    }
    let eq_bad_opc = make_witness(&[(0, RDI), (1, RSI)], 10, 54);
    let err_opc =
        verify_emitted_kernel_bytes(&f256, &eq_bad_opc, &bad_opc, None, Z3_MS).unwrap_err();
    assert!(
        matches!(err_opc, TvError::UnsupportedIr(_)),
        "expected UnsupportedIr for vmovdqu [rip+disp32], got {err_opc:?}"
    );
}
