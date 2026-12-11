//! 256-bit AVX2 `vpshufb` 2-nibble LUT vector probe and 256-bit `u64` bitmask tail.

use crate::ir::{AluKind, CmpKind, ElemTy, MachineOperand, PhysReg, RegionId};
use crate::monoid::nibble_lut_words;

use super::super::consts::{MASK_0F_I64, OPC_VPUNPCKLQDQ};
use super::ctx::CtxStep::{Load, Pack, Pshufb};
use super::tail::EarlyScanScaffold;
use crate::asm::isle::SelectedClass;

use AluKind as A;
use CmpKind as C;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

fn insert_tail_branch_blocks(
    sc: &mut EarlyScanScaffold,
    root: RegionId,
    theta_body: RegionId,
) -> (usize, usize) {
    let hi_blk = sc.clean_exit;
    let step_blk = hi_blk + 1;
    sc.ctx.new_block(theta_body, false, false);
    sc.ctx.new_block(theta_body, false, false);
    sc.tail_step = step_blk;
    sc.clean_exit += 2;
    sc.found_vec += 2;
    sc.hit_exit += 2;
    for (idx, reg) in [
        (hi_blk, theta_body),
        (step_blk, theta_body),
        (sc.clean_exit, root),
        (sc.found_vec, root),
        (sc.hit_exit, root),
    ] {
        let blk = &mut sc.ctx.blocks[idx];
        debug_assert!(blk.instrs.is_empty());
        blk.region = reg;
        blk.align16 = false;
        blk.is_loop_header = false;
    }
    (hi_blk, step_blk)
}

fn compile_nibble_lut_bitmask(
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
    hit_on_nonzero: bool,
) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for b in 0u16..256 {
        let lo = lo_lut[usize::from(b & 0x0F)];
        let hi = hi_lut[usize::from(b >> 4)];
        if ((lo & hi) != 0) == hit_on_nonzero {
            mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
    }
    mask
}

fn emit_bitmask_test_in_pair(
    sc: &mut EarlyScanScaffold,
    blk: usize,
    r_w0: PhysReg,
    r_w1: PhysReg,
    r_w: PhysReg,
    w0: u64,
    w1: u64,
    zero_on_ge_128: bool,
) {
    sc.ctx.mov_imm(blk, r_w0, w0 as i64);
    if w0 == w1 && !zero_on_ge_128 {
        sc.ctx.mov_rr(blk, r_w, r_w0);
    } else if w0 == w1 {
        sc.ctx.mov_imm(blk, r_w1, 0);
        sc.ctx.cmp(
            blk,
            S::Scalar64,
            C::Uge,
            r_w,
            sc.r_b,
            Imm(128),
            E::U64,
            false,
        );
        sc.ctx.select(blk, r_w, r_w, r_w1, r_w0, E::U64);
    } else {
        sc.ctx.mov_imm(blk, r_w1, w1 as i64);
        sc.ctx
            .alu_i(blk, S::Scalar64, A::And, [r_w, sc.r_b], 64, E::U64);
        sc.ctx.select(
            blk,
            r_t0_or_w(r_w0, r_w, zero_on_ge_128),
            r_w,
            r_w1,
            r_w0,
            E::U64,
        );
        if zero_on_ge_128 {
            sc.ctx.mov_imm(blk, r_w1, 0);
            sc.ctx.cmp(
                blk,
                S::Scalar64,
                C::Uge,
                r_w,
                sc.r_b,
                Imm(128),
                E::U64,
                false,
            );
            sc.ctx.select(blk, r_w, r_w, r_w1, r_w0, E::U64);
        }
    }
    sc.ctx
        .alu_r(blk, S::Scalar64, A::Ushr, [r_w, r_w, sc.r_b], E::U64);
    sc.ctx
        .alu_i(blk, S::Scalar64, A::And, [r_w, r_w], 1, E::U64);
    sc.ctx.cbr_i(blk, C::Ne, r_w, 0, sc.hit_exit);
}

const fn r_t0_or_w(r_w0: PhysReg, r_w: PhysReg, zero_on_ge_128: bool) -> PhysReg {
    if zero_on_ge_128 { r_w0 } else { r_w }
}

fn emit_nibble_lut_probe(
    sc: &mut EarlyScanScaffold,
    setup_blk: usize,
    body_blk: usize,
    buf: u8,
    ety: ElemTy,
    vc: PhysReg,
    regs: [PhysReg; 6],
    luts: ([u64; 2], [u64; 2]),
    hit_on_nonzero: bool,
    l: u8,
    lanes: u8,
) {
    let [v0f, vlo_lut, vhi_lut, vtmp, vlo, vhi] = regs;
    let ([lo0, lo1], [hi0, hi1]) = luts;
    let i64_lanes = if l == 0 { 2 } else { 4 };
    sc.ctx.bcast_seq(
        setup_blk,
        S::VecI64x4,
        E::I64,
        i64_lanes,
        &[
            (v0f, Imm(MASK_0F_I64)),
            (vlo_lut, Imm(lo0 as i64)),
            (vtmp, Imm(lo1 as i64)),
        ],
    );
    sc.ctx.emit_steps(
        setup_blk,
        &[Pack(
            S::VecI64x4,
            OPC_VPUNPCKLQDQ,
            l,
            vlo_lut,
            vlo_lut,
            vtmp,
            E::U64,
            E::U64,
        )],
    );
    sc.ctx.bcast_seq(
        setup_blk,
        S::VecI64x4,
        E::I64,
        i64_lanes,
        &[(vhi_lut, Imm(hi0 as i64)), (vtmp, Imm(hi1 as i64))],
    );
    sc.ctx.emit_steps(
        setup_blk,
        &[Pack(
            S::VecI64x4,
            OPC_VPUNPCKLQDQ,
            l,
            vhi_lut,
            vhi_lut,
            vtmp,
            E::U64,
            E::U64,
        )],
    );
    sc.ctx
        .bcast(setup_blk, S::VecU8x32, vtmp, Imm(0), E::U8, lanes);

    sc.ctx.emit_steps(
        body_blk,
        &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, lanes)],
    );
    sc.ctx
        .alu_r(body_blk, S::VecU8x32, A::And, [vlo, vc, v0f], E::U8);
    sc.ctx
        .alu_i(body_blk, S::VecI16x16, A::Ushr, [vhi, vc], 4, E::U16);
    sc.ctx
        .alu_r(body_blk, S::VecU8x32, A::And, [vhi, vhi, v0f], E::U8);
    sc.ctx.emit_steps(
        body_blk,
        &[
            Pshufb(S::VecU8x32, l, vlo, vlo_lut, vlo),
            Pshufb(S::VecU8x32, l, vhi, vhi_lut, vhi),
        ],
    );
    sc.ctx
        .alu_r(body_blk, S::VecU8x32, A::And, [vlo, vlo, vhi], E::U8);
    sc.ctx.cmp(
        body_blk,
        S::VecU8x32,
        C::Eq,
        vlo,
        vlo,
        Reg(vtmp),
        E::U8,
        true,
    );
    sc.ctx.vpmovmskb(body_blk, sc.r_mask, vlo);
    if hit_on_nonzero {
        super::scan_lut::invert_scan_mask(&mut sc.ctx, body_blk, sc.r_mask, lanes);
    }
}

/// Emits the 32B `vpshufb` vector probe, 16B XMM pre-tail probe, and 256-bit `u64` bitmask tail.
pub(super) fn emit_nibble_lut_scan(
    sc: &mut EarlyScanScaffold,
    root: RegionId,
    theta_body: RegionId,
    buf: u8,
    ety: ElemTy,
    vc: PhysReg,
    lo_lut: [u8; 16],
    hi_lut: [u8; 16],
    hit_on_nonzero: bool,
) -> Option<(usize, usize, usize)> {
    let vec_entry = sc.insert_vec_entry_block(root, theta_body);
    let xmm_blks = super::scan_lut::insert_xmm_probe_blocks(sc, root, theta_body);
    let (v0f, vlo_lut, vhi_lut, vtmp, vlo, vhi) = (
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    );
    let (lo0, lo1) = nibble_lut_words(&lo_lut);
    let (hi0, hi1) = nibble_lut_words(&hi_lut);
    let regs = [v0f, vlo_lut, vhi_lut, vtmp, vlo, vhi];
    let luts = ([lo0, lo1], [hi0, hi1]);
    let vec_blk = sc.vec_blk;
    emit_nibble_lut_probe(
        sc,
        vec_entry,
        vec_blk,
        buf,
        ety,
        vc,
        regs,
        luts,
        hit_on_nonzero,
        1,
        32,
    );
    emit_nibble_lut_probe(
        sc,
        xmm_blks.1,
        xmm_blks.1,
        buf,
        ety,
        vc,
        regs,
        luts,
        hit_on_nonzero,
        0,
        16,
    );

    sc.ctx.emit_steps(
        sc.tail_blk,
        &[Load(S::Scalar64, sc.r_b, buf, Some(sc.r_i), 0, ety, 1)],
    );
    if ety == E::I8 {
        sc.ctx.alu_i(
            sc.tail_blk,
            S::Scalar64,
            A::And,
            [sc.r_b, sc.r_b],
            0xFF,
            E::U64,
        );
    }

    // Reuse dead r_vend/r_mask inside tail_blk plus one scratch GPR => peak_g <= 8 (0 pushes).
    let (r_w0, r_w1) = (sc.r_vend, sc.r_mask);
    let r_w = sc.ctx.alloc_gpr()?;
    let [w0, w1, w2, w3] = compile_nibble_lut_bitmask(&lo_lut, &hi_lut, hit_on_nonzero);
    let hi_all_hit = w2 == u64::MAX && w3 == u64::MAX;
    let hi_all_miss = w2 == 0 && w3 == 0;
    if hi_all_hit {
        sc.ctx.cbr_i(sc.tail_blk, C::Uge, sc.r_b, 128, sc.hit_exit);
        emit_bitmask_test_in_pair(sc, sc.tail_blk, r_w0, r_w1, r_w, w0, w1, false);
    } else if hi_all_miss {
        emit_bitmask_test_in_pair(sc, sc.tail_blk, r_w0, r_w1, r_w, w0, w1, true);
    } else {
        let (hi_blk, step_blk) = insert_tail_branch_blocks(sc, root, theta_body);
        sc.ctx.cbr_i(sc.tail_blk, C::Uge, sc.r_b, 128, hi_blk);
        sc.ctx.mov_imm(sc.tail_blk, r_w0, w0 as i64);
        sc.ctx.mov_imm(sc.tail_blk, r_w1, w1 as i64);
        sc.ctx.jmp(sc.tail_blk, step_blk);
        sc.ctx.mov_imm(hi_blk, r_w0, w2 as i64);
        sc.ctx.mov_imm(hi_blk, r_w1, w3 as i64);
        sc.ctx
            .alu_i(step_blk, S::Scalar64, A::And, [r_w, sc.r_b], 64, E::U64);
        sc.ctx.select(step_blk, r_w, r_w, r_w1, r_w0, E::U64);
        sc.ctx
            .alu_r(step_blk, S::Scalar64, A::Ushr, [r_w, r_w, sc.r_b], E::U64);
        sc.ctx
            .alu_i(step_blk, S::Scalar64, A::And, [r_w, r_w], 1, E::U64);
        sc.ctx.cbr_i(step_blk, C::Ne, r_w, 0, sc.hit_exit);
    }
    sc.ctx.free_gpr(r_w);
    Some(xmm_blks)
}
