//! AVX2 lowering for `BytePredScan` and `Lut16Map`
//! (both 1D `nostd_hex_encode_batch` and 0D `[u8; 8] -> [u16; 8]`).

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, Op, PhysReg, RegMap,
};

use super::super::consts::{
    HEX_LUT_HI, HEX_LUT_LO, MASK_0F_I64, OPC_VPUNPCKHBW, OPC_VPUNPCKLBW, OPC_VPUNPCKLQDQ,
};
use super::super::types::{LowerCtx, MonoidLoopPlan, ZeroDLut8Plan};
use super::ctx::CtxStep::{Insert128, Load, Pack, Pshufb, Store, Unary};
use super::guard_epilogue::{early_exit_needs_iv, eval_early_exit_and_root_results};
use super::tail::{EarlyScanPre, StripScaffold, finalize_lowered_function};
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};
use crate::monoid::{ByteClassPred, extract_byte_class_pred_for_scan};

use AluKind as A;
use CmpKind as C;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

/// Lowers `BytePredScan` via 32B vector compare + `vpmovmskb`
/// + `tzcnt`, strict `i + 32 <= lim` (zero over-reads), and branchless scalar tail.
pub(super) fn lower_byte_pred_scan(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
) -> Option<LoweredFunction> {
    if plan.early_flag.is_some() {
        return lower_early_exit_byte_pred_scan(func, map, profile, plan);
    }
    let (buf, ety) = (
        plan.slice_args.first()?.buf,
        plan.slice_args.first()?.elem_ty,
    );
    let _ = plan.target_node?;
    let mut sc = StripScaffold::new(func, map, plan, 1, true, false)?;
    let found = sc.mid_blks[0];
    let (r_i, r_init, r_nraw) = (sc.r_i, sc.r_acc?, sc.r_target?);
    let (r_needle, r_ret, r_mask, r_b, r_c0, r_c1) = (
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
    );
    let (vn, vc, vcmp) = (
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    );

    sc.ctx.alu_i(
        sc.pre_blk,
        S::Scalar64,
        A::And,
        [r_needle, r_nraw],
        0xFF,
        E::U64,
    );
    sc.ctx.mov_rr(sc.pre_blk, r_ret, r_init);
    sc.ctx
        .bcast(sc.pre_blk, S::VecU8x32, vn, Reg(r_needle), E::U8, 32);

    sc.ctx.emit_steps(
        sc.vec_blk,
        &[Load(S::VecU8x32, vc, buf, Some(r_i), 0, ety, 32)],
    );
    sc.ctx.cmp(
        sc.vec_blk,
        S::VecU8x32,
        C::Eq,
        vcmp,
        vc,
        Reg(vn),
        E::U8,
        true,
    );
    sc.ctx.vpmovmskb(sc.vec_blk, r_mask, vcmp);
    sc.ctx.cbr_i(sc.vec_blk, C::Ne, r_mask, 0, found);

    sc.ctx
        .emit_steps(found, &[Unary(UnaryKind::Tzcnt, r_b, r_mask, E::U32)]);
    sc.ctx
        .alu_r(found, S::Scalar64, A::Add, [r_ret, r_i, r_b], E::U64);
    sc.ctx.jmp(found, sc.exit_blk);

    sc.ctx.emit_steps(
        sc.tail_blk,
        &[Load(S::Scalar64, r_b, buf, Some(r_i), 0, ety, 1)],
    );
    sc.ctx.cmp(
        sc.tail_blk,
        S::Scalar64,
        C::Eq,
        r_c0,
        r_b,
        Reg(r_needle),
        E::U64,
        false,
    );
    sc.ctx.cmp(
        sc.tail_blk,
        S::Scalar64,
        C::Eq,
        r_c1,
        r_ret,
        Reg(r_init),
        E::U64,
        false,
    );
    sc.ctx
        .alu_r(sc.tail_blk, S::Scalar64, A::And, [r_c0, r_c0, r_c1], E::U64);
    sc.ctx.select(sc.tail_blk, r_ret, r_c0, r_i, r_ret, E::U64);

    let th = sc.tail_hdr_blk;
    sc.finish(func, map, profile, plan, S::VecU8x32, th, 32, vec![r_ret])
}

fn lower_early_exit_byte_pred_scan(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
) -> Option<LoweredFunction> {
    let ef = plan.early_flag?;
    let (buf, ety) = (
        plan.slice_args.first()?.buf,
        plan.slice_args.first()?.elem_ty,
    );
    let mut pre = EarlyScanPre::new(
        func,
        map,
        &plan.loc,
        plan.theta_body,
        &plan.bound_nodes,
        plan.signed_cmp,
    )?;

    let mut sc = if let Some(target_node) = plan.target_node {
        let exit_on_eq = match ef.direct_cmp {
            Some(cn) => match func.nodes.get(cn)?.op {
                Op::Cmp(C::Eq, _, _) => false,
                Op::Cmp(C::Ne, _, _) => true,
                _ => return None,
            },
            None => true,
        };
        let r_nraw = pre.ctx.eval_expr_in_env(
            func,
            target_node,
            pre.pre_blk,
            map,
            &mut pre.gs.cache,
            &pre.gs.aliases,
            None,
        )?;
        let r_needle = pre.ctx.alloc_gpr()?;
        pre.ctx.alu_i(
            pre.pre_blk,
            S::Scalar64,
            A::And,
            [r_needle, r_nraw],
            0xFF,
            E::U64,
        );
        let r_lim = pre.r_lim;
        let mut sc =
            pre.release_and_alloc(func, &plan.loc, map, &[r_lim, r_needle], plan.init_iv)?;
        let (vn, vc, vcmp) = (
            sc.ctx.alloc_vec()?,
            sc.ctx.alloc_vec()?,
            sc.ctx.alloc_vec()?,
        );
        let vec_entry = sc.insert_vec_entry_block(func.root_region, plan.theta_body);
        sc.ctx
            .bcast(vec_entry, S::VecU8x32, vn, Reg(r_needle), E::U8, 32);
        sc.ctx.emit_steps(
            sc.vec_blk,
            &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, 32)],
        );
        sc.ctx.cmp(
            sc.vec_blk,
            S::VecU8x32,
            C::Eq,
            vcmp,
            vc,
            Reg(vn),
            E::U8,
            true,
        );
        sc.ctx.vpmovmskb(sc.vec_blk, sc.r_mask, vcmp);
        if !exit_on_eq {
            sc.ctx.emit_steps(
                sc.vec_blk,
                &[Unary(UnaryKind::BitNot, sc.r_mask, sc.r_mask, E::U32)],
            );
        }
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
        sc.ctx.cbr_r(
            sc.tail_blk,
            if exit_on_eq { C::Eq } else { C::Ne },
            sc.r_b,
            r_needle,
            sc.hit_exit,
        );
        sc.ctx.free_gpr(r_needle);
        sc
    } else {
        let pred = extract_byte_class_pred_for_scan(func, plan.theta_body, ef, plan.tb_i)?;
        let r_lim = pre.r_lim;
        let mut sc = pre.release_and_alloc(func, &plan.loc, map, &[r_lim], plan.init_iv)?;
        let vc = sc.ctx.alloc_vec()?;
        match pred {
            ByteClassPred::DynamicEq { .. } => return None,
            ByteClassPred::ConstSet {
                bytes,
                len,
                hit_on_member,
            } => {
                let n = usize::from(len);
                if !(1..=4).contains(&n) {
                    return None;
                }
                let vcmp = sc.ctx.alloc_vec()?;
                let mut vb = [vc; 4];
                for slot in vb.iter_mut().take(n) {
                    let v = sc.ctx.alloc_vec()?;
                    *slot = v;
                }
                let vacc = if n > 1 { sc.ctx.alloc_vec()? } else { vcmp };
                let vec_entry = sc.insert_vec_entry_block(func.root_region, plan.theta_body);
                for (j, &b) in bytes.iter().take(n).enumerate() {
                    sc.ctx
                        .bcast(vec_entry, S::VecU8x32, vb[j], Imm(i64::from(b)), E::U8, 32);
                }
                sc.ctx.emit_steps(
                    sc.vec_blk,
                    &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, 32)],
                );
                sc.ctx.cmp(
                    sc.vec_blk,
                    S::VecU8x32,
                    C::Eq,
                    vacc,
                    vc,
                    Reg(vb[0]),
                    E::U8,
                    true,
                );
                for &vj in vb.iter().take(n).skip(1) {
                    sc.ctx.cmp(
                        sc.vec_blk,
                        S::VecU8x32,
                        C::Eq,
                        vcmp,
                        vc,
                        Reg(vj),
                        E::U8,
                        true,
                    );
                    sc.ctx
                        .alu_r(sc.vec_blk, S::VecU8x32, A::Or, [vacc, vacc, vcmp], E::U8);
                }
                sc.ctx.vpmovmskb(sc.vec_blk, sc.r_mask, vacc);
                if !hit_on_member {
                    sc.ctx.emit_steps(
                        sc.vec_blk,
                        &[Unary(UnaryKind::BitNot, sc.r_mask, sc.r_mask, E::U32)],
                    );
                }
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
                if hit_on_member {
                    for &b in bytes.iter().take(n) {
                        sc.ctx
                            .cbr_i(sc.tail_blk, C::Eq, sc.r_b, i64::from(b), sc.hit_exit);
                    }
                } else if n == 1 {
                    sc.ctx
                        .cbr_i(sc.tail_blk, C::Ne, sc.r_b, i64::from(bytes[0]), sc.hit_exit);
                } else {
                    let (r_c, r_t) = (sc.ctx.alloc_gpr()?, sc.ctx.alloc_gpr()?);
                    sc.ctx.cmp(
                        sc.tail_blk,
                        S::Scalar64,
                        C::Eq,
                        r_c,
                        sc.r_b,
                        Imm(i64::from(bytes[0])),
                        E::U64,
                        false,
                    );
                    for &b in bytes.iter().take(n).skip(1) {
                        sc.ctx.cmp(
                            sc.tail_blk,
                            S::Scalar64,
                            C::Eq,
                            r_t,
                            sc.r_b,
                            Imm(i64::from(b)),
                            E::U64,
                            false,
                        );
                        sc.ctx
                            .alu_r(sc.tail_blk, S::Scalar64, A::Or, [r_c, r_c, r_t], E::U64);
                    }
                    sc.ctx.cbr_i(sc.tail_blk, C::Eq, r_c, 0, sc.hit_exit);
                    sc.ctx.free_gpr(r_c);
                    sc.ctx.free_gpr(r_t);
                }
            }
            ByteClassPred::Range {
                lo,
                hi,
                hit_on_in_range,
            } => {
                let width = hi.checked_sub(lo)?;
                if width == 255 {
                    return None;
                }
                let fast_msb = (lo == 0 && hi == 127) || (lo == 128 && hi == 255);
                if fast_msb {
                    let bit7_is_hit = (lo == 0 && hi == 127 && !hit_on_in_range)
                        || (lo == 128 && hi == 255 && hit_on_in_range);
                    sc.ctx.emit_steps(
                        sc.vec_blk,
                        &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, 32)],
                    );
                    sc.ctx.vpmovmskb(sc.vec_blk, sc.r_mask, vc);
                    if !bit7_is_hit {
                        sc.ctx.emit_steps(
                            sc.vec_blk,
                            &[Unary(UnaryKind::BitNot, sc.r_mask, sc.r_mask, E::U32)],
                        );
                    }
                } else {
                    let bias = width.wrapping_add(1) ^ 0x80;
                    let v_80 = sc.ctx.alloc_vec()?;
                    let v_bias = sc.ctx.alloc_vec()?;
                    let vcmp = sc.ctx.alloc_vec()?;
                    let v_lo = if lo != 0 {
                        Some(sc.ctx.alloc_vec()?)
                    } else {
                        None
                    };
                    let vec_entry = sc.insert_vec_entry_block(func.root_region, plan.theta_body);
                    if let Some(vl) = v_lo {
                        sc.ctx
                            .bcast(vec_entry, S::VecU8x32, vl, Imm(i64::from(lo)), E::U8, 32);
                    }
                    sc.ctx
                        .bcast(vec_entry, S::VecU8x32, v_80, Imm(0x80), E::U8, 32);
                    sc.ctx.bcast(
                        vec_entry,
                        S::VecU8x32,
                        v_bias,
                        Imm(i64::from(bias)),
                        E::U8,
                        32,
                    );
                    sc.ctx.emit_steps(
                        sc.vec_blk,
                        &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, 32)],
                    );
                    let vd = if let Some(vl) = v_lo {
                        sc.ctx
                            .alu_r(sc.vec_blk, S::VecU8x32, A::Sub, [vcmp, vc, vl], E::U8);
                        vcmp
                    } else {
                        vc
                    };
                    sc.ctx
                        .alu_r(sc.vec_blk, S::VecU8x32, A::Xor, [vcmp, vd, v_80], E::U8);
                    sc.ctx.cmp(
                        sc.vec_blk,
                        S::VecU8x32,
                        C::Gt,
                        vcmp,
                        v_bias,
                        Reg(vcmp),
                        E::U8,
                        true,
                    );
                    sc.ctx.vpmovmskb(sc.vec_blk, sc.r_mask, vcmp);
                    if !hit_on_in_range {
                        sc.ctx.emit_steps(
                            sc.vec_blk,
                            &[Unary(UnaryKind::BitNot, sc.r_mask, sc.r_mask, E::U32)],
                        );
                    }
                }
                sc.ctx.emit_steps(
                    sc.tail_blk,
                    &[Load(S::Scalar64, sc.r_b, buf, Some(sc.r_i), 0, ety, 1)],
                );
                if lo != 0 {
                    sc.ctx.alu_i(
                        sc.tail_blk,
                        S::Scalar64,
                        A::Sub,
                        [sc.r_b, sc.r_b],
                        i64::from(lo),
                        E::U64,
                    );
                    sc.ctx.alu_i(
                        sc.tail_blk,
                        S::Scalar64,
                        A::And,
                        [sc.r_b, sc.r_b],
                        0xFF,
                        E::U64,
                    );
                } else if ety == E::I8 {
                    sc.ctx.alu_i(
                        sc.tail_blk,
                        S::Scalar64,
                        A::And,
                        [sc.r_b, sc.r_b],
                        0xFF,
                        E::U64,
                    );
                }
                sc.ctx.cbr_i(
                    sc.tail_blk,
                    if hit_on_in_range { C::Ule } else { C::Ugt },
                    sc.r_b,
                    i64::from(width),
                    sc.hit_exit,
                );
            }
            ByteClassPred::NibbleLut {
                lo_lut,
                hi_lut,
                hit_on_nonzero,
            } => {
                super::nibble_lut_scan::emit_nibble_lut_scan(
                    &mut sc,
                    func.root_region,
                    plan.theta_body,
                    buf,
                    ety,
                    vc,
                    lo_lut,
                    hi_lut,
                    hit_on_nonzero,
                )?;
            }
        }
        sc
    };
    sc.emit_scan_cfg_edges(plan.init_iv, &[]);

    let need_iv = early_exit_needs_iv(func, &plan.loc, plan.iv_slot, plan.tb_i, ef);
    if !need_iv {
        sc.ctx.free_gpr(sc.r_i);
        sc.ctx.free_gpr(sc.r_lim);
    }
    let (hit_end, hit_rets) = eval_early_exit_and_root_results(
        &mut sc.ctx,
        func,
        &plan.loc,
        plan.iv_slot,
        plan.tb_i,
        ef,
        ef.early_br,
        sc.r_i,
        sc.r_lim,
        sc.hit_exit,
        map,
        &sc.gs.aliases,
    )?;
    if need_iv {
        sc.ctx.free_gpr(sc.r_i);
    }
    let (clean_end, clean_rets) = eval_early_exit_and_root_results(
        &mut sc.ctx,
        func,
        &plan.loc,
        plan.iv_slot,
        plan.tb_i,
        ef,
        ef.cont_br,
        sc.r_lim,
        sc.r_lim,
        sc.clean_exit,
        map,
        &sc.gs.aliases,
    )?;
    if need_iv {
        sc.ctx.free_gpr(sc.r_lim);
    }
    sc.finalize_dual_exit(
        func, &plan.loc, map, profile, clean_end, clean_rets, hit_end, hit_rets,
    )
}

fn emit_hex_lut_setup(ctx: &mut LowerCtx, blk: usize) -> Option<(PhysReg, PhysReg, PhysReg)> {
    let (v0f, vlut, vtmp) = (ctx.alloc_vec()?, ctx.alloc_vec()?, ctx.alloc_vec()?);
    ctx.bcast_seq(
        blk,
        S::VecI64x4,
        E::I64,
        4,
        &[
            (v0f, Imm(MASK_0F_I64)),
            (vlut, Imm(HEX_LUT_LO)),
            (vtmp, Imm(HEX_LUT_HI)),
        ],
    );
    ctx.emit_steps(
        blk,
        &[Pack(
            S::VecI64x4,
            OPC_VPUNPCKLQDQ,
            1,
            vlut,
            vlut,
            vtmp,
            E::U64,
            E::U64,
        )],
    );
    Some((v0f, vlut, vtmp))
}

fn emit_hex_8bytes(
    ctx: &mut LowerCtx,
    blk: usize,
    bufs: [u8; 2],
    idx: Option<PhysReg>,
    v: [PhysReg; 5],
) {
    let [v0f, vlut, vsrc, vhi, vlo] = v;
    ctx.emit_steps(blk, &[Load(S::VecU8x32, vsrc, bufs[0], idx, 0, E::U8, 8)]);
    ctx.alu_i(blk, S::VecI16x16, A::Ushr, [vhi, vsrc], 4, E::U16);
    ctx.alu_r(blk, S::VecU8x32, A::And, [vlo, vsrc, v0f], E::U8);
    ctx.alu_r(blk, S::VecU8x32, A::And, [vhi, vhi, v0f], E::U8);
    ctx.emit_steps(
        blk,
        &[
            Pack(S::VecU8x32, OPC_VPUNPCKLBW, 0, vlo, vhi, vlo, E::U8, E::U8),
            Pshufb(S::VecU8x32, 0, vlo, vlut, vlo),
            Store(S::VecI16x16, bufs[1], idx, 0, vlo, E::U16, 8),
        ],
    );
}

fn emit_hex_nibble(
    ctx: &mut LowerCtx,
    blk: usize,
    r_nib: PhysReg,
    r_c: PhysReg,
    r_a1: PhysReg,
    r_a2: PhysReg,
) {
    ctx.cmp(blk, S::Scalar64, C::Ult, r_c, r_nib, Imm(10), E::U64, false);
    ctx.alu_i(blk, S::Scalar64, A::Add, [r_a1, r_nib], 48, E::U64);
    ctx.alu_i(blk, S::Scalar64, A::Add, [r_a2, r_nib], 87, E::U64);
    ctx.select(blk, r_nib, r_c, r_a1, r_a2, E::U64);
}

/// Lowers 1D `Lut16Map` (`nostd_hex_encode_batch`) with 16B->32B AVX2 loop +
/// 8B->16B step + optional 1B nibble tail.
pub(super) fn lower_lut16_map_1d(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
) -> Option<LoweredFunction> {
    if plan.slice_args.len() != 2 {
        return None;
    }
    let (in_b, out_b) = (plan.slice_args[0].buf, plan.slice_args[1].buf);
    let mut sc = StripScaffold::new(func, map, plan, 1, false, plan.iv_stride == 8)?;
    let step8 = sc.mid_blks[0];
    let (r_i, r_lim) = (sc.r_i, sc.r_lim);
    let (r_rem, r_b, r_hi, r_lo, r_c, r_a1, r_a2) = (
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
        sc.ctx.alloc_gpr()?,
    );
    let (v0f, vlut, vsrc) = emit_hex_lut_setup(&mut sc.ctx, sc.pre_blk)?;
    let (vlo, vhi, vp0, vp1) = (
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    );

    sc.ctx.emit_steps(
        sc.vec_blk,
        &[Load(S::VecU8x32, vsrc, in_b, Some(r_i), 0, E::U8, 16)],
    );
    sc.ctx
        .alu_i(sc.vec_blk, S::VecI16x16, A::Ushr, [vhi, vsrc], 4, E::U16);
    sc.ctx
        .alu_r(sc.vec_blk, S::VecU8x32, A::And, [vlo, vsrc, v0f], E::U8);
    sc.ctx
        .alu_r(sc.vec_blk, S::VecU8x32, A::And, [vhi, vhi, v0f], E::U8);
    sc.ctx.emit_steps(
        sc.vec_blk,
        &[
            Pack(S::VecU8x32, OPC_VPUNPCKLBW, 0, vp0, vhi, vlo, E::U8, E::U8),
            Pack(S::VecU8x32, OPC_VPUNPCKHBW, 0, vp1, vhi, vlo, E::U8, E::U8),
            Insert128(vp0, vp0, vp1, 1),
            Pshufb(S::VecU8x32, 1, vp0, vlut, vp0),
            Store(S::VecI16x16, out_b, Some(r_i), 0, vp0, E::U16, 16),
        ],
    );

    sc.ctx
        .alu_r(step8, S::Scalar64, A::Sub, [r_rem, r_lim, r_i], E::U64);
    sc.ctx.cbr_i(step8, C::Ult, r_rem, 8, sc.tail_hdr_blk);
    emit_hex_8bytes(
        &mut sc.ctx,
        step8,
        [in_b, out_b],
        Some(r_i),
        [v0f, vlut, vsrc, vhi, vlo],
    );
    sc.ctx
        .alu_i(step8, S::Scalar64, A::Add, [r_i, r_i], 8, E::U64);

    sc.ctx.emit_steps(
        sc.tail_blk,
        &[Load(S::Scalar64, r_b, in_b, Some(r_i), 0, E::U8, 1)],
    );
    sc.ctx
        .alu_i(sc.tail_blk, S::Scalar64, A::Ushr, [r_hi, r_b], 4, E::U64);
    sc.ctx
        .alu_i(sc.tail_blk, S::Scalar64, A::And, [r_lo, r_b], 15, E::U64);
    emit_hex_nibble(&mut sc.ctx, sc.tail_blk, r_hi, r_c, r_a1, r_a2);
    emit_hex_nibble(&mut sc.ctx, sc.tail_blk, r_lo, r_c, r_a1, r_a2);
    sc.ctx
        .alu_i(sc.tail_blk, S::Scalar64, A::Shl, [r_lo, r_lo], 8, E::U64);
    sc.ctx
        .alu_r(sc.tail_blk, S::Scalar64, A::Or, [r_hi, r_hi, r_lo], E::U64);
    sc.ctx.emit_steps(
        sc.tail_blk,
        &[Store(S::Scalar64, out_b, Some(r_i), 0, r_hi, E::U16, 1)],
    );

    sc.finish(func, map, profile, plan, S::VecU8x32, step8, 16, Vec::new())
}

/// Lowers 0D `nostd_hex_encode` (`[u8; 8] -> [u16; 8]`) onto `vmovq` + `vpunpcklbw` + `vpshufb`.
pub(super) fn lower_lut16_map_0d(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: ZeroDLut8Plan,
) -> Option<LoweredFunction> {
    let mut ctx = LowerCtx::new(func, map);
    let blk = ctx.new_block(func.root_region, false, false);
    let (v0f, vlut, vsrc) = emit_hex_lut_setup(&mut ctx, blk)?;
    let (vlo, vhi) = (ctx.alloc_vec()?, ctx.alloc_vec()?);
    emit_hex_8bytes(
        &mut ctx,
        blk,
        [plan.in_buf, plan.out_buf],
        None,
        [v0f, vlut, vsrc, vhi, vlo],
    );
    finalize_lowered_function(ctx, func, map, profile, S::VecU8x32, blk, Vec::new(), false)
}
