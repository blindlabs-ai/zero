//! Branchless AVX2 lowering for `MaskedRingStride` (`soma_virtio_queue_avail`).

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, PhysReg, RegMap,
};

use super::super::consts::{
    OPC_VPUNPCKHWD, OPC_VPUNPCKLQDQ, OPC_VPUNPCKLWD, RAMP_U16_0_3, RAMP_U16_4_7, RAMP_U16_8_11,
    RAMP_U16_12_15,
};
use super::super::types::{LowerCtx, MonoidLoopPlan};
use super::ctx::CtxStep::{Alu, HReduce, Insert128, Load, Pack};
use super::guard_epilogue::{
    OuterGuardState, eval_outer_and_root_results, exit_scalar_param_gprs, finalize_with_guards,
};
use super::tail::{materialize_init_acc, materialize_loop_bound};
use crate::asm::isle::{LoweredFunction, SelectedClass};

use AluKind as A;
use CmpKind as C;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

fn emit_slot_index(ctx: &mut LowerCtx, blk: usize, [r_slot, r_am, r_i, r_tmp_mask]: [PhysReg; 4]) {
    ctx.emit_steps(
        blk,
        &[
            Alu(S::Scalar64, A::Ushr, r_tmp_mask, r_am, Imm(16), E::U64),
            Alu(S::Scalar64, A::Add, r_slot, r_am, Reg(r_i), E::U64),
            Alu(S::Scalar64, A::And, r_slot, r_slot, Imm(0xFFFF), E::U64),
            Alu(S::Scalar64, A::And, r_slot, r_slot, Reg(r_tmp_mask), E::U64),
        ],
    );
}

fn emit_fast_scalar_step(ctx: &mut LowerCtx, blk: usize, bufs: [u8; 2], r: [PhysReg; 6]) {
    let [r_am, r_i, r_slot, r_t0, r_acc, r_lim] = r;
    emit_slot_index(ctx, blk, [r_slot, r_am, r_i, r_t0]);
    ctx.emit_steps(
        blk,
        &[Load(S::Scalar64, r_t0, bufs[0], Some(r_slot), 0, E::U16, 1)],
    );
    ctx.alu_r(blk, S::Scalar64, A::Xor, [r_t0, r_t0, r_slot], E::U64);
    ctx.emit_steps(
        blk,
        &[Load(
            S::Scalar64,
            r_slot,
            bufs[1],
            Some(r_slot),
            0,
            E::U16,
            1,
        )],
    );
    ctx.alu_r(blk, S::Scalar64, A::Xor, [r_t0, r_t0, r_slot], E::U64);
    ctx.alu_r(blk, S::Scalar64, A::Add, [r_acc, r_acc, r_t0], E::U64);
    ctx.alu_i(blk, S::Scalar64, A::Add, [r_i, r_i], 1, E::U64);
    ctx.cbr_r(blk, C::Ult, r_i, r_lim, blk);
}

fn eval_masked_u16(
    ctx: &mut LowerCtx,
    func: &Function,
    gs: &mut OuterGuardState,
    nid: NodeId,
    map: &RegMap,
    keep: &[PhysReg],
) -> Option<PhysReg> {
    let blk = gs.loop_pre_blk;
    let raw = ctx.eval_expr_in_env(func, nid, blk, map, &mut gs.cache, &gs.aliases, None)?;
    let dst = if !ctx.is_reg_pinned_or_param(raw)
        && !gs.fail_cache_gprs.contains(&raw)
        && !keep.contains(&raw)
    {
        raw
    } else {
        ctx.alloc_gpr()?
    };
    ctx.alu_i(blk, S::Scalar64, A::And, [dst, raw], 0xFFFF, E::U64);
    Some(dst)
}

fn buf_len_op(func: &Function, map: &RegMap, buf: u8) -> Option<MachineOperand> {
    let b = func.bufs.get(usize::from(buf))?;
    if let Some(len) = b.known_len() {
        Some(Imm(len as i64))
    } else if b.lanes > 0 {
        Some(Imm(i64::from(b.lanes)))
    } else {
        map.buf_len_regs.get(&buf).copied().map(Reg)
    }
}

/// Lowers `MaskedRingStride` (`soma_virtio_queue_avail`) with fast AVX2 + slow cmov paths.
pub(super) fn lower_masked_ring_stride(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &MonoidLoopPlan,
) -> Option<LoweredFunction> {
    if plan.slice_args.len() != 2 {
        return None;
    }
    let (ar_buf, df_buf) = (plan.slice_args[0].buf, plan.slice_args[1].buf);
    let (ar_len, df_len) = (
        buf_len_op(func, map, ar_buf)?,
        buf_len_op(func, map, df_buf)?,
    );
    let (base_node, mask_node) = (plan.target_node?, plan.mask_node?);
    let (root_id, body_id) = (func.root_region, plan.theta_body);

    let mut ctx = LowerCtx::new(func, map);
    let mut gs = OuterGuardState::emit_entry_guards(&mut ctx, func, &plan.loc, map)?;
    let pre = gs.loop_pre_blk;
    let fast_chk = ctx.new_block(root_id, false, false);
    let fast_out = ctx.new_block(root_id, false, false);
    let fast_vec = ctx.new_block(body_id, true, true);
    let wrap_prep = ctx.new_block(root_id, false, false);
    let wrap_blk = ctx.new_block(body_id, true, true);
    let hred_blk = ctx.new_block(root_id, false, false);
    let sc_hdr = ctx.new_block(root_id, false, false);
    let sc_blk = ctx.new_block(body_id, true, true);
    let slow_blk = ctx.new_block(body_id, true, true);
    let exit_blk = ctx.new_block(root_id, false, false);

    let exit_keep = exit_scalar_param_gprs(func, &plan.loc, map);
    gs.release_pre_cache(&mut ctx, &[]);
    let r_lim = if !plan.signed_cmp && plan.bound_nodes.len() == 1 {
        let r_b = ctx.eval_expr_in_env(
            func,
            plan.bound_nodes[0],
            pre,
            map,
            &mut gs.cache,
            &gs.aliases,
            None,
        )?;
        if exit_keep.contains(&r_b)
            || (!ctx.is_reg_pinned_or_param(r_b) && !gs.fail_cache_gprs.contains(&r_b))
        {
            r_b
        } else {
            let acc = ctx.alloc_gpr()?;
            ctx.mov_rr(pre, acc, r_b);
            acc
        }
    } else {
        materialize_loop_bound(&mut ctx, func, plan, pre, map, &mut gs.cache)?
    };
    gs.release_pre_cache(&mut ctx, &[r_lim]);
    let r_acc = materialize_init_acc(&mut ctx, func, plan.init_acc, pre, map, &mut gs.cache)?;
    gs.release_pre_cache(&mut ctx, &[r_lim, r_acc]);

    let r_am = eval_masked_u16(&mut ctx, func, &mut gs, base_node, map, &[r_lim, r_acc])?;
    gs.release_pre_cache(&mut ctx, &[r_lim, r_acc, r_am]);

    let r_mask = eval_masked_u16(
        &mut ctx,
        func,
        &mut gs,
        mask_node,
        map,
        &[r_lim, r_acc, r_am],
    )?;
    gs.release_pre_cache(&mut ctx, &[r_lim, r_acc, r_am, r_mask]);
    ctx.release_scalar_params_except(&exit_keep);
    let r_t0 = ctx.alloc_gpr()?;
    ctx.alu_i(pre, S::Scalar64, A::Shl, [r_t0, r_mask], 16, E::U64);
    ctx.alu_r(pre, S::Scalar64, A::Or, [r_am, r_am, r_t0], E::U64);
    ctx.free_gpr(r_mask);
    let (r_i, r_slot, r_t1) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);

    ctx.mov_imm(pre, r_i, 0);
    ctx.cbr_i(pre, C::Eq, r_lim, 0, exit_blk);
    for len_op in [ar_len, df_len] {
        match len_op {
            Reg(r) => ctx.cbr_i(pre, C::Eq, r, 0, exit_blk),
            Imm(k) => {
                ctx.mov_imm(pre, r_t0, k);
                ctx.cbr_i(pre, C::Eq, r_t0, 0, exit_blk);
            }
            _ => return None,
        }
    }
    ctx.alu_i(pre, S::Scalar64, A::Ushr, [r_t1, r_am], 16, E::U64);
    ctx.cmp(pre, S::Scalar64, C::Ult, r_t0, r_t1, ar_len, E::U64, false);
    ctx.cbr_i(pre, C::Eq, r_t0, 0, slow_blk);
    ctx.cmp(pre, S::Scalar64, C::Ult, r_t0, r_t1, df_len, E::U64, false);
    ctx.cbr_i(pre, C::Eq, r_t0, 0, slow_blk);

    let (vz, vacc, vramp, vt0, vt1, vt2, vt3) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    ctx.cbr_i(fast_chk, C::Ult, r_lim, 16, sc_hdr);
    ctx.cbr_i(fast_chk, C::Ugt, r_lim, 65_536, sc_hdr);
    ctx.alu_i(fast_chk, S::Scalar64, A::Ushr, [r_t1, r_am], 16, E::U64);
    ctx.cbr_i(fast_chk, C::Ult, r_t1, 15, sc_hdr);
    ctx.alu_i(fast_chk, S::Scalar64, A::Add, [r_t0, r_t1], 1, E::U64);
    ctx.alu_r(fast_chk, S::Scalar64, A::And, [r_t0, r_t1, r_t0], E::U64);
    ctx.cbr_i(fast_chk, C::Ne, r_t0, 0, sc_hdr);

    ctx.bcast_seq(
        fast_chk,
        S::VecI32x8,
        E::I32,
        8,
        &[(vz, Imm(0)), (vacc, Imm(0))],
    );
    ctx.bcast_seq(
        fast_chk,
        S::VecI64x4,
        E::I64,
        4,
        &[(vt0, Imm(RAMP_U16_0_3)), (vt1, Imm(RAMP_U16_4_7))],
    );
    ctx.emit_steps(
        fast_chk,
        &[Pack(
            S::VecI64x4,
            OPC_VPUNPCKLQDQ,
            0,
            vramp,
            vt0,
            vt1,
            E::U64,
            E::U64,
        )],
    );
    ctx.bcast_seq(
        fast_chk,
        S::VecI64x4,
        E::I64,
        4,
        &[(vt0, Imm(RAMP_U16_8_11)), (vt1, Imm(RAMP_U16_12_15))],
    );
    ctx.emit_steps(
        fast_chk,
        &[
            Pack(
                S::VecI64x4,
                OPC_VPUNPCKLQDQ,
                0,
                vt2,
                vt0,
                vt1,
                E::U64,
                E::U64,
            ),
            Insert128(vramp, vramp, vt2, 1),
        ],
    );

    ctx.alu_i(fast_out, S::Scalar64, A::Sub, [r_t0, r_lim], 16, E::U64);
    ctx.cbr_r(fast_out, C::Ugt, r_i, r_t0, hred_blk);
    ctx.alu_r(fast_out, S::Scalar64, A::Sub, [r_t0, r_t0, r_i], E::U64);
    emit_slot_index(&mut ctx, fast_out, [r_slot, r_am, r_i, r_t1]);
    ctx.alu_i(fast_out, S::Scalar64, A::Sub, [r_t1, r_t1], 15, E::U64);
    ctx.cbr_r(fast_out, C::Ugt, r_slot, r_t1, wrap_prep);
    ctx.alu_r(fast_out, S::Scalar64, A::Sub, [r_t1, r_t1, r_slot], E::U64);
    ctx.alu_r(fast_out, S::Scalar64, A::Min, [r_t0, r_t0, r_t1], E::U64);
    ctx.alu_r(fast_out, S::Scalar64, A::Add, [r_t1, r_i, r_t0], E::U64);

    ctx.bcast(fast_vec, S::VecI16x16, vt0, Reg(r_slot), E::U16, 16);
    ctx.emit_steps(
        fast_vec,
        &[
            Load(S::VecI16x16, vt1, ar_buf, Some(r_slot), 0, E::U16, 16),
            Load(S::VecI16x16, vt2, df_buf, Some(r_slot), 0, E::U16, 16),
        ],
    );
    ctx.alu_r(fast_vec, S::VecI16x16, A::Add, [vt0, vt0, vramp], E::U16);
    ctx.alu_r(fast_vec, S::VecI16x16, A::Xor, [vt1, vt1, vt2], E::U16);
    ctx.alu_r(fast_vec, S::VecI16x16, A::Xor, [vt1, vt1, vt0], E::U16);
    ctx.emit_steps(
        fast_vec,
        &[
            Pack(S::VecI32x8, OPC_VPUNPCKLWD, 1, vt2, vt1, vz, E::U16, E::U32),
            Pack(S::VecI32x8, OPC_VPUNPCKHWD, 1, vt3, vt1, vz, E::U16, E::U32),
        ],
    );
    ctx.alu_r(fast_vec, S::VecI32x8, A::Add, [vt2, vt2, vt3], E::U32);
    ctx.alu_r(fast_vec, S::VecI32x8, A::Add, [vacc, vacc, vt2], E::U32);
    ctx.alu_i(fast_vec, S::Scalar64, A::Add, [r_i, r_i], 16, E::U64);
    ctx.alu_i(fast_vec, S::Scalar64, A::Add, [r_slot, r_slot], 16, E::U64);
    ctx.cbr_r(fast_vec, C::Ule, r_i, r_t1, fast_vec);
    ctx.jmp(fast_vec, fast_out);

    ctx.alu_i(wrap_prep, S::Scalar64, A::Ushr, [r_t0, r_am], 16, E::U64);
    ctx.alu_i(wrap_prep, S::Scalar64, A::Add, [r_t0, r_t0], 1, E::U64);
    ctx.alu_r(wrap_prep, S::Scalar64, A::Sub, [r_t0, r_t0, r_slot], E::U64);
    ctx.alu_r(wrap_prep, S::Scalar64, A::Add, [r_t1, r_i, r_t0], E::U64);
    ctx.alu_r(wrap_prep, S::Scalar64, A::Min, [r_t1, r_t1, r_lim], E::U64);

    emit_fast_scalar_step(
        &mut ctx,
        wrap_blk,
        [ar_buf, df_buf],
        [r_am, r_i, r_slot, r_t0, r_acc, r_t1],
    );
    ctx.jmp(wrap_blk, fast_out);

    ctx.emit_steps(
        hred_blk,
        &[HReduce(S::VecI32x8, r_t0, vacc, vt0, vt1, E::U32)],
    );
    ctx.alu_r(hred_blk, S::Scalar64, A::Add, [r_acc, r_acc, r_t0], E::U64);
    ctx.cbr_r(hred_blk, C::Uge, r_i, r_lim, exit_blk);

    emit_fast_scalar_step(
        &mut ctx,
        sc_blk,
        [ar_buf, df_buf],
        [r_am, r_i, r_slot, r_t0, r_acc, r_lim],
    );
    ctx.jmp(sc_blk, exit_blk);

    emit_slot_index(&mut ctx, slow_blk, [r_slot, r_am, r_i, r_t0]);
    ctx.cmp(
        slow_blk,
        S::Scalar64,
        C::Ult,
        r_t0,
        r_slot,
        ar_len,
        E::U64,
        false,
    );
    ctx.cmp(
        slow_blk,
        S::Scalar64,
        C::Ult,
        r_t1,
        r_slot,
        df_len,
        E::U64,
        false,
    );
    ctx.alu_r(slow_blk, S::Scalar64, A::And, [r_t1, r_t0, r_t1], E::U64);
    ctx.mov_imm(slow_blk, r_t0, 0);
    ctx.select(slow_blk, r_t0, r_t1, r_slot, r_t0, E::U64);
    ctx.emit_steps(
        slow_blk,
        &[Load(S::Scalar64, r_slot, df_buf, Some(r_t0), 0, E::U16, 1)],
    );
    ctx.alu_r(
        slow_blk,
        S::Scalar64,
        A::Xor,
        [r_slot, r_slot, r_t0],
        E::U64,
    );
    ctx.emit_steps(
        slow_blk,
        &[Load(S::Scalar64, r_t0, ar_buf, Some(r_t0), 0, E::U16, 1)],
    );
    ctx.alu_r(slow_blk, S::Scalar64, A::Xor, [r_t0, r_t0, r_slot], E::U64);
    ctx.mov_imm(slow_blk, r_slot, 0);
    ctx.select(slow_blk, r_t0, r_t1, r_t0, r_slot, E::U64);
    ctx.alu_r(slow_blk, S::Scalar64, A::Add, [r_acc, r_acc, r_t0], E::U64);
    ctx.alu_i(slow_blk, S::Scalar64, A::Add, [r_i, r_i], 1, E::U64);
    ctx.cbr_r(slow_blk, C::Ult, r_i, r_lim, slow_blk);

    for r in [r_lim, r_am, r_i, r_slot, r_t0, r_t1] {
        ctx.free_gpr(r);
    }
    let (end_blk, ret_regs) = if !plan.loc.outer_gamma_chain.is_empty()
        || !plan.loc.post_exit_gammas.is_empty()
        || func.return_tys.len() != 1
    {
        let slots: Vec<_> = plan.acc_slot.map(|s| vec![(s, r_acc)]).unwrap_or_default();
        eval_outer_and_root_results(
            &mut ctx,
            func,
            &plan.loc,
            exit_blk,
            map,
            &slots,
            &gs.aliases,
        )?
    } else {
        (exit_blk, vec![r_acc])
    };
    finalize_with_guards(
        ctx,
        func,
        &plan.loc,
        map,
        profile,
        S::VecI32x8,
        end_blk,
        ret_regs,
        Some(&gs),
    )
}
