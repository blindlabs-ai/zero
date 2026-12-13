//! AVX2 lowering for `BytePredScan` and `Lut16Map`
//! (both 1D `nostd_hex_encode_batch` and 0D `[u8; 8] -> [u16; 8]`).

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, Op, PhysReg,
    RegMap, RegionId,
};

use super::super::consts::{
    HEX_LUT_HI, HEX_LUT_LO, MASK_0F_I64, OPC_VPUNPCKHBW, OPC_VPUNPCKLBW, OPC_VPUNPCKLQDQ,
};
use super::super::types::{LowerCtx, MonoidLoopPlan, ZeroDLut8Plan};
use super::ctx::CtxStep::{Insert128, Load, Pack, Pshufb, Store, Unary};
use super::guard_epilogue::{early_exit_needs_iv, eval_early_exit_and_root_results};
use super::tail::{EarlyScanPre, EarlyScanScaffold, StripScaffold, finalize_lowered_function};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};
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

pub(super) fn insert_xmm_probe_blocks(
    sc: &mut EarlyScanScaffold,
    root: RegionId,
    theta_body: RegionId,
) -> (usize, usize, usize) {
    let short_chk = sc.tail_hdr;
    let (xmm_blk, found_xmm) = (short_chk + 1, short_chk + 2);
    for _ in 0..3 {
        sc.ctx.new_block(root, false, false);
    }
    for f in [
        &mut sc.tail_hdr,
        &mut sc.tail_blk,
        &mut sc.tail_step,
        &mut sc.clean_exit,
        &mut sc.found_vec,
        &mut sc.hit_exit,
    ] {
        *f += 3;
    }
    for (idx, reg, a16, hdr) in [
        (short_chk, root, false, false),
        (xmm_blk, root, false, false),
        (found_xmm, root, false, false),
        (sc.tail_hdr, root, false, false),
        (sc.tail_blk, theta_body, true, true),
        (sc.clean_exit, root, false, false),
        (sc.found_vec, root, false, false),
        (sc.hit_exit, root, false, false),
    ] {
        let blk = &mut sc.ctx.blocks[idx];
        debug_assert!(blk.instrs.is_empty());
        blk.region = reg;
        blk.align16 = a16;
        blk.is_loop_header = hdr;
    }
    (short_chk, xmm_blk, found_xmm)
}

pub(super) fn invert_scan_mask(ctx: &mut LowerCtx, blk: usize, r_mask: PhysReg, lanes: u8) {
    if lanes == 16 {
        ctx.alu_i(blk, S::Scalar32, A::Xor, [r_mask, r_mask], 0xFFFF, E::U32);
    } else {
        ctx.emit_steps(blk, &[Unary(UnaryKind::BitNot, r_mask, r_mask, E::U32)]);
    }
}

fn emit_target_probe(
    sc: &mut EarlyScanScaffold,
    setup_blk: usize,
    body_blk: usize,
    buf: u8,
    ety: ElemTy,
    r_needle: PhysReg,
    vecs: [PhysReg; 3],
    exit_on_eq: bool,
    lanes: u8,
) {
    let [vn, vc, vcmp] = vecs;
    sc.ctx
        .bcast(setup_blk, S::VecU8x32, vn, Reg(r_needle), E::U8, lanes);
    sc.ctx.emit_steps(
        body_blk,
        &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, lanes)],
    );
    sc.ctx
        .cmp(body_blk, S::VecU8x32, C::Eq, vcmp, vc, Reg(vn), E::U8, true);
    sc.ctx.vpmovmskb(body_blk, sc.r_mask, vcmp);
    if !exit_on_eq {
        invert_scan_mask(&mut sc.ctx, body_blk, sc.r_mask, lanes);
    }
}

fn emit_const_set_probe(
    sc: &mut EarlyScanScaffold,
    setup_blk: usize,
    body_blk: usize,
    buf: u8,
    ety: ElemTy,
    vc: PhysReg,
    vb: &[PhysReg],
    bytes: &[u8],
    vcmp: PhysReg,
    vacc: PhysReg,
    hit_on_member: bool,
    lanes: u8,
) {
    for (&vj, &b) in vb.iter().zip(bytes.iter()) {
        sc.ctx
            .bcast(setup_blk, S::VecU8x32, vj, Imm(i64::from(b)), E::U8, lanes);
    }
    sc.ctx.emit_steps(
        body_blk,
        &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, lanes)],
    );
    sc.ctx.cmp(
        body_blk,
        S::VecU8x32,
        C::Eq,
        vacc,
        vc,
        Reg(vb[0]),
        E::U8,
        true,
    );
    for &vj in &vb[1..] {
        sc.ctx
            .cmp(body_blk, S::VecU8x32, C::Eq, vcmp, vc, Reg(vj), E::U8, true);
        sc.ctx
            .alu_r(body_blk, S::VecU8x32, A::Or, [vacc, vacc, vcmp], E::U8);
    }
    sc.ctx.vpmovmskb(body_blk, sc.r_mask, vacc);
    if !hit_on_member {
        invert_scan_mask(&mut sc.ctx, body_blk, sc.r_mask, lanes);
    }
}

fn emit_range_probe(
    sc: &mut EarlyScanScaffold,
    setup_blk: usize,
    body_blk: usize,
    buf: u8,
    ety: ElemTy,
    vc: PhysReg,
    lo: u8,
    width: u8,
    hit_on_in_range: bool,
    v_setup: Option<[PhysReg; 3]>,
    v_lo: Option<PhysReg>,
    lanes: u8,
) {
    if let Some([v_80, v_bias, vcmp]) = v_setup {
        let bias = width.wrapping_add(1) ^ 0x80;
        if let Some(vl) = v_lo {
            sc.ctx
                .bcast(setup_blk, S::VecU8x32, vl, Imm(i64::from(lo)), E::U8, lanes);
        }
        sc.ctx
            .bcast(setup_blk, S::VecU8x32, v_80, Imm(0x80), E::U8, lanes);
        sc.ctx.bcast(
            setup_blk,
            S::VecU8x32,
            v_bias,
            Imm(i64::from(bias)),
            E::U8,
            lanes,
        );
        sc.ctx.emit_steps(
            body_blk,
            &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, lanes)],
        );
        let vd = if let Some(vl) = v_lo {
            sc.ctx
                .alu_r(body_blk, S::VecU8x32, A::Sub, [vcmp, vc, vl], E::U8);
            vcmp
        } else {
            vc
        };
        sc.ctx
            .alu_r(body_blk, S::VecU8x32, A::Xor, [vcmp, vd, v_80], E::U8);
        sc.ctx.cmp(
            body_blk,
            S::VecU8x32,
            C::Gt,
            vcmp,
            v_bias,
            Reg(vcmp),
            E::U8,
            true,
        );
        sc.ctx.vpmovmskb(body_blk, sc.r_mask, vcmp);
        if !hit_on_in_range {
            invert_scan_mask(&mut sc.ctx, body_blk, sc.r_mask, lanes);
        }
    } else {
        let bit7_is_hit = (lo == 0 && !hit_on_in_range) || (lo == 128 && hit_on_in_range);
        sc.ctx.emit_steps(
            body_blk,
            &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, lanes)],
        );
        sc.ctx.vpmovmskb(body_blk, sc.r_mask, vc);
        if !bit7_is_hit {
            invert_scan_mask(&mut sc.ctx, body_blk, sc.r_mask, lanes);
        }
    }
}

fn finish_xmm_probe(
    sc: &mut EarlyScanScaffold,
    blks: (usize, usize, usize),
    init_iv: i64,
    vec_step: i64,
) {
    let (short_chk, xmm_blk, found_xmm) = blks;
    if init_iv == 0 {
        sc.ctx.cbr_i(short_chk, C::Ult, sc.r_lim, 16, sc.tail_hdr);
    } else {
        sc.ctx
            .cbr_r(short_chk, C::Ule, sc.r_lim, sc.r_i, sc.tail_hdr);
        sc.ctx.alu_r(
            short_chk,
            S::Scalar64,
            A::Sub,
            [sc.r_vend, sc.r_lim, sc.r_i],
            E::U64,
        );
        sc.ctx.cbr_i(short_chk, C::Ult, sc.r_vend, 16, sc.tail_hdr);
    }
    sc.ctx.cbr_i(xmm_blk, C::Ne, sc.r_mask, 0, found_xmm);
    sc.ctx
        .alu_i(xmm_blk, S::Scalar64, A::Add, [sc.r_i, sc.r_i], 16, E::U64);
    sc.ctx.jmp(xmm_blk, sc.tail_hdr);
    sc.ctx.emit_steps(
        found_xmm,
        &[Unary(UnaryKind::Tzcnt, sc.r_b, sc.r_mask, E::U32)],
    );
    sc.ctx.alu_r(
        found_xmm,
        S::Scalar64,
        A::Add,
        [sc.r_i, sc.r_i, sc.r_b],
        E::U64,
    );
    sc.ctx.jmp(found_xmm, sc.hit_exit);

    let pre_len = sc.ctx.blocks[sc.pre_blk].instrs.len();
    sc.emit_scan_cfg_edges_with_step(init_iv, &[], vec_step);
    for ins in &mut sc.ctx.blocks[sc.pre_blk].instrs[pre_len..] {
        if let LoweredOp::CmpBranch { target_block, .. } = &mut ins.op
            && *target_block == sc.tail_hdr
        {
            *target_block = short_chk;
        }
        if let MachineOp::CmpBranch { target_block, .. } = &mut ins.witness_op
            && *target_block == sc.tail_hdr
        {
            *target_block = short_chk;
        }
    }
    sc.ctx.jmp(sc.vec_post, sc.tail_hdr);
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

    let (mut sc, xmm_blks, vec_step) = if let Some(target_node) = plan.target_node {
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
        let need_iv_early = early_exit_needs_iv(func, &plan.loc, plan.iv_slot, plan.tb_i, ef);
        let is_zero_bool_scan = !need_iv_early
            && !exit_on_eq
            && plan.init_iv == 0
            && matches!(
                func.nodes.get(target_node).map(|n| &n.op),
                Some(Op::ConstInt(0))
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
        let vec64_extra = if is_zero_bool_scan {
            let vc1 = sc.ctx.alloc_vec()?;
            let probe32_chk = sc.vec_post;
            let probe32_blk = probe32_chk + 1;
            for _ in 0..2 {
                sc.ctx.new_block(func.root_region, false, false);
            }
            for f in [
                &mut sc.vec_post,
                &mut sc.tail_hdr,
                &mut sc.tail_blk,
                &mut sc.tail_step,
                &mut sc.clean_exit,
                &mut sc.found_vec,
                &mut sc.hit_exit,
            ] {
                *f += 2;
            }
            for (idx, reg, a16, hdr) in [
                (probe32_chk, func.root_region, false, false),
                (probe32_blk, func.root_region, false, false),
                (sc.vec_post, func.root_region, false, false),
                (sc.tail_hdr, func.root_region, false, false),
                (sc.tail_blk, plan.theta_body, true, true),
                (sc.clean_exit, func.root_region, false, false),
                (sc.found_vec, func.root_region, false, false),
                (sc.hit_exit, func.root_region, false, false),
            ] {
                let blk = &mut sc.ctx.blocks[idx];
                debug_assert!(blk.instrs.is_empty());
                blk.region = reg;
                blk.align16 = a16;
                blk.is_loop_header = hdr;
            }
            Some((vc1, probe32_chk, probe32_blk))
        } else {
            None
        };
        let xmm_blks = insert_xmm_probe_blocks(&mut sc, func.root_region, plan.theta_body);
        let vec_blk = sc.vec_blk;
        if let Some((vc1, probe32_chk, probe32_blk)) = vec64_extra {
            sc.ctx
                .bcast(vec_entry, S::VecU8x32, vn, Reg(r_needle), E::U8, 32);
            sc.ctx.cbr_i(vec_entry, C::Ult, sc.r_lim, 64, probe32_chk);
            sc.ctx
                .alu_i(vec_entry, S::Scalar64, A::Sub, [sc.r_vend, sc.r_lim], 64, E::U64);
            sc.ctx.emit_steps(
                vec_blk,
                &[
                    Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, 32),
                    Load(S::VecU8x32, vc1, buf, Some(sc.r_i), 32, ety, 32),
                ],
            );
            sc.ctx
                .alu_r(vec_blk, S::VecU8x32, A::Or, [vc, vc, vc1], E::U8);
            sc.ctx
                .cmp(vec_blk, S::VecU8x32, C::Eq, vcmp, vc, Reg(vn), E::U8, true);
            sc.ctx.vpmovmskb(vec_blk, sc.r_mask, vcmp);
            invert_scan_mask(&mut sc.ctx, vec_blk, sc.r_mask, 32);
            sc.ctx.alu_r(
                probe32_chk,
                S::Scalar64,
                A::Sub,
                [sc.r_vend, sc.r_lim, sc.r_i],
                E::U64,
            );
            sc.ctx
                .cbr_i(probe32_chk, C::Ult, sc.r_vend, 32, sc.vec_post);
            sc.ctx.emit_steps(
                probe32_blk,
                &[Load(S::VecU8x32, vc, buf, Some(sc.r_i), 0, ety, 32)],
            );
            sc.ctx
                .cmp(probe32_blk, S::VecU8x32, C::Eq, vcmp, vc, Reg(vn), E::U8, true);
            sc.ctx.vpmovmskb(probe32_blk, sc.r_mask, vcmp);
            invert_scan_mask(&mut sc.ctx, probe32_blk, sc.r_mask, 32);
            sc.ctx
                .cbr_i(probe32_blk, C::Ne, sc.r_mask, 0, sc.found_vec);
            sc.ctx
                .alu_i(probe32_blk, S::Scalar64, A::Add, [sc.r_i, sc.r_i], 32, E::U64);
        } else {
            emit_target_probe(
                &mut sc,
                vec_entry,
                vec_blk,
                buf,
                ety,
                r_needle,
                [vn, vc, vcmp],
                exit_on_eq,
                32,
            );
        }
        emit_target_probe(
            &mut sc,
            xmm_blks.1,
            xmm_blks.1,
            buf,
            ety,
            r_needle,
            [vn, vc, vcmp],
            exit_on_eq,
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
        sc.ctx.cbr_r(
            sc.tail_blk,
            if exit_on_eq { C::Eq } else { C::Ne },
            sc.r_b,
            r_needle,
            sc.hit_exit,
        );
        sc.ctx.free_gpr(r_needle);
        (sc, xmm_blks, if vec64_extra.is_some() { 64 } else { 32 })
    } else {
        let pred = extract_byte_class_pred_for_scan(func, plan.theta_body, ef, plan.tb_i)?;
        let r_lim = pre.r_lim;
        let mut sc = pre.release_and_alloc(func, &plan.loc, map, &[r_lim], plan.init_iv)?;
        let vc = sc.ctx.alloc_vec()?;
        let xmm_blks = match pred {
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
                    *slot = sc.ctx.alloc_vec()?;
                }
                let vacc = if n > 1 { sc.ctx.alloc_vec()? } else { vcmp };
                let vec_entry = sc.insert_vec_entry_block(func.root_region, plan.theta_body);
                let xmm_blks = insert_xmm_probe_blocks(&mut sc, func.root_region, plan.theta_body);
                let vec_blk = sc.vec_blk;
                emit_const_set_probe(
                    &mut sc,
                    vec_entry,
                    vec_blk,
                    buf,
                    ety,
                    vc,
                    &vb[..n],
                    &bytes[..n],
                    vcmp,
                    vacc,
                    hit_on_member,
                    32,
                );
                emit_const_set_probe(
                    &mut sc,
                    xmm_blks.1,
                    xmm_blks.1,
                    buf,
                    ety,
                    vc,
                    &vb[..n],
                    &bytes[..n],
                    vcmp,
                    vacc,
                    hit_on_member,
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
                xmm_blks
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
                let (vec_entry, v_setup, v_lo) = if fast_msb {
                    (sc.vec_blk, None, None)
                } else {
                    let v_80 = sc.ctx.alloc_vec()?;
                    let v_bias = sc.ctx.alloc_vec()?;
                    let vcmp = sc.ctx.alloc_vec()?;
                    let v_lo = if lo != 0 {
                        Some(sc.ctx.alloc_vec()?)
                    } else {
                        None
                    };
                    let ve = sc.insert_vec_entry_block(func.root_region, plan.theta_body);
                    (ve, Some([v_80, v_bias, vcmp]), v_lo)
                };
                let xmm_blks = insert_xmm_probe_blocks(&mut sc, func.root_region, plan.theta_body);
                let vec_blk = sc.vec_blk;
                emit_range_probe(
                    &mut sc,
                    vec_entry,
                    vec_blk,
                    buf,
                    ety,
                    vc,
                    lo,
                    width,
                    hit_on_in_range,
                    v_setup,
                    v_lo,
                    32,
                );
                emit_range_probe(
                    &mut sc,
                    xmm_blks.1,
                    xmm_blks.1,
                    buf,
                    ety,
                    vc,
                    lo,
                    width,
                    hit_on_in_range,
                    v_setup,
                    v_lo,
                    16,
                );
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
                xmm_blks
            }
            ByteClassPred::NibbleLut {
                lo_lut,
                hi_lut,
                hit_on_nonzero,
            } => super::nibble_lut_scan::emit_nibble_lut_scan(
                &mut sc,
                func.root_region,
                plan.theta_body,
                buf,
                ety,
                vc,
                lo_lut,
                hi_lut,
                hit_on_nonzero,
            )?,
        };
        (sc, xmm_blks, 32)
    };

    finish_xmm_probe(&mut sc, xmm_blks, plan.init_iv, vec_step);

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
