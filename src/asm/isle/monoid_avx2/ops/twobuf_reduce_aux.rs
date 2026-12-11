//! Auxiliary two-buffer reduction lowering: scalar 4x64 `XorPopcnt` and
//! opt-in AVX2 `F32FmaDot` / `F32L2Sq` reductions.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
};
use crate::monoid::{TwoBufPostEpilogue, TwoBufReduceOp, TwoBufReduceSpec};

use super::super::types::LowerCtx;
use super::ctx::CtxStep::{Alu, CmpBr, Load, Unary};
use super::guard_epilogue::{
    eval_outer_and_root_results, finalize_with_guards_opt, live_scalar_param_gprs,
};
use super::tail::{emit_vec_precheck, materialize_bound_nodes, materialize_init_acc};
use super::twobuf_reduce::{
    emit_twobuf_entry_guards, eval_init_acc_opt, init_twobuf_vec_scaffold_with_post,
};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

pub(super) fn lower_xor_popcnt(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    let acc_slot = *spec.acc_slots.first()?;
    let (root_id, body_id) = (func.root_region, spec.loc.theta_body);
    let is_u8 = spec.op == TwoBufReduceOp::XorPopcntU8;
    let mut ctx = LowerCtx::new(func, map);
    let mut guard_state = emit_twobuf_entry_guards(&mut ctx, func, spec, map)?;
    let pre_blk = guard_state.loop_pre_blk;
    let vec_blk = ctx.new_block(body_id, true, true);
    let post_vec_blk = ctx.new_block(root_id, false, false);
    let tail_hdr_blk = ctx.new_block(root_id, false, false);
    let tail_blk = ctx.new_block(body_id, true, true);
    let exit_blk = ctx.new_block(root_id, false, false);

    let r_lim = materialize_bound_nodes(
        &mut ctx,
        func,
        &spec.iv.bound_nodes,
        spec.iv.signed_cmp,
        pre_blk,
        map,
        &mut guard_state.cache,
        &guard_state.aliases,
    )?;
    let r_acc = materialize_init_acc(
        &mut ctx,
        func,
        eval_init_acc_opt(func, spec, acc_slot),
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    guard_state.release_pre_cache(&mut ctx, &[r_lim, r_acc]);
    ctx.release_scalar_params_except(&live_scalar_param_gprs(func, &spec.loc, map));

    let (r_i, r_vec_end) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    if spec.iv.signed_cmp {
        ctx.emit_steps(pre_blk, &[CmpBr(CmpKind::Lt, r_lim, Imm(0), exit_blk)]);
    }
    ctx.mov_imm(pre_blk, r_i, spec.iv.init_val);
    let use_4x = !is_u8 || spec.iv.init_val == 0;
    if is_u8 {
        if use_4x {
            ctx.emit_steps(
                pre_blk,
                &[
                    CmpBr(CmpKind::Ult, r_lim, Imm(32), tail_hdr_blk),
                    Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(32), E::U64),
                    Alu(S::Scalar64, A::Ushr, r_vec_end, r_vec_end, Imm(3), E::U64),
                ],
            );
        } else {
            ctx.jmp(pre_blk, tail_hdr_blk);
        }
    } else {
        emit_vec_precheck(
            &mut ctx,
            pre_blk,
            r_i,
            r_lim,
            r_vec_end,
            spec.iv.init_val,
            4,
            tail_hdr_blk,
        );
    }

    let (r_t0, r_t1) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    let pop_step = |ctx: &mut LowerCtx, blk: usize, disp: i32, ty: ElemTy| {
        ctx.emit_steps(
            blk,
            &[
                Load(S::Scalar64, r_t0, spec.buf_a, Some(r_i), disp, ty, 1),
                Load(S::Scalar64, r_t1, spec.buf_b, Some(r_i), disp, ty, 1),
                Alu(S::Scalar64, A::Xor, r_t0, r_t0, Reg(r_t1), E::U64),
                Unary(UnaryKind::Popcnt, r_t0, r_t0, E::U64),
                Alu(S::Scalar64, A::Add, r_acc, r_acc, Reg(r_t0), E::U64),
            ],
        );
    };
    for disp in [0, 8, 16, 24] {
        pop_step(&mut ctx, vec_blk, disp, E::U64);
    }
    ctx.emit_steps(
        vec_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(4), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), vec_blk),
        ],
    );
    ctx.free_gpr(r_vec_end);

    if is_u8 && use_4x {
        ctx.emit_steps(
            post_vec_blk,
            &[Alu(S::Scalar64, A::Shl, r_i, r_i, Imm(3), E::U64)],
        );
    }

    ctx.emit_steps(
        tail_hdr_blk,
        &[CmpBr(CmpKind::Uge, r_i, Reg(r_lim), exit_blk)],
    );
    let tail_ty = if is_u8 { E::U8 } else { E::U64 };
    pop_step(&mut ctx, tail_blk, 0, tail_ty);
    ctx.emit_steps(
        tail_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
            CmpBr(CmpKind::Ult, r_i, Reg(r_lim), tail_blk),
        ],
    );
    ctx.free_gpr(r_t0);
    ctx.free_gpr(r_t1);
    ctx.free_gpr(r_i);
    ctx.free_gpr(r_lim);

    let mut end_blk = exit_blk;
    let mut final_rets = vec![r_acc];
    let non_mem_rets = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    if !spec.loc.outer_gamma_chain.is_empty()
        || !spec.loc.post_exit_gammas.is_empty()
        || non_mem_rets != final_rets.len()
    {
        let slot_regs = vec![(acc_slot, r_acc)];
        (end_blk, final_rets) = eval_outer_and_root_results(
            &mut ctx,
            func,
            &spec.loc,
            exit_blk,
            map,
            &slot_regs,
            &guard_state.aliases,
        )?;
        if final_rets.len() == 1 && func.return_tys == [E::I32] {
            let r_ret = final_rets[0];
            let sx = LoweredOp::Cast {
                dst: r_ret,
                src: r_ret,
                from: E::I32,
                to: E::I32,
                signed: true,
            };
            ctx.emit(end_blk, sx, S::Scalar64);
        }
    }

    finalize_with_guards_opt(
        ctx,
        func,
        &spec.loc,
        map,
        profile,
        S::Scalar64,
        end_blk,
        final_rets,
        Some(&guard_state),
        false,
    )
}

fn emit_f32_chunk(
    ctx: &mut LowerCtx,
    blk: usize,
    spec: &TwoBufReduceSpec,
    r_i: PhysReg,
    disp: i32,
    v_acc: PhysReg,
    v_a: PhysReg,
    v_b: PhysReg,
) {
    ctx.emit_steps(
        blk,
        &[
            Load(S::VecF32x8, v_a, spec.buf_a, Some(r_i), disp, E::F32, 8),
            Load(S::VecF32x8, v_b, spec.buf_b, Some(r_i), disp, E::F32, 8),
        ],
    );
    let rhs = if spec.op == TwoBufReduceOp::F32L2Sq {
        ctx.emit_steps(
            blk,
            &[Alu(S::VecF32x8, A::FSub, v_a, v_a, Reg(v_b), E::F32)],
        );
        v_a
    } else {
        v_b
    };
    ctx.emit(
        blk,
        LoweredOp::Fma {
            dst: v_acc,
            a: v_a,
            b: rhs,
            c: v_acc,
        },
        S::VecF32x8,
    );
}

fn emit_f32_shuf(
    ctx: &mut LowerCtx,
    blk: usize,
    tag: u8,
    imm8: u8,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
) {
    let mut mask = [0u8; 32];
    (mask[0], mask[1]) = (imm8, tag);
    ctx.emit(
        blk,
        LoweredOp::Shuffle {
            dst,
            lhs,
            rhs,
            mask,
            lanes: 8,
        },
        S::VecF32x8,
    );
}

fn emit_f32_hreduce(
    ctx: &mut LowerCtx,
    blk: usize,
    x_acc: PhysReg,
    v_area: PhysReg,
    t0: PhysReg,
    t1: PhysReg,
) {
    ctx.alu(blk, S::Scalar32, A::FAdd, x_acc, x_acc, Reg(v_area), E::F32);
    for imm in [0x39u8, 0x4E, 0x03] {
        emit_f32_shuf(ctx, blk, 0xE0, imm, t0, v_area, v_area);
        ctx.alu(blk, S::Scalar32, A::FAdd, x_acc, x_acc, Reg(t0), E::F32);
    }
    emit_f32_shuf(ctx, blk, 0xF0, 1, t1, v_area, v_area);
    ctx.alu(blk, S::Scalar32, A::FAdd, x_acc, x_acc, Reg(t1), E::F32);
    for imm in [0x39u8, 0x4E, 0x03] {
        emit_f32_shuf(ctx, blk, 0xE0, imm, t0, t1, t1);
        ctx.alu(blk, S::Scalar32, A::FAdd, x_acc, x_acc, Reg(t0), E::F32);
    }
}

fn materialize_init_f32(
    ctx: &mut LowerCtx,
    func: &Function,
    init_opt: Option<NodeId>,
    pre_blk: usize,
    x_acc: PhysReg,
) -> Option<()> {
    let bits = match init_opt {
        Some(nid) => match func.nodes[nid].op {
            Op::ConstF32(b) => i64::from(b),
            _ => return None,
        },
        None => 0,
    };
    ctx.bcast(pre_blk, S::Scalar32, x_acc, Imm(bits), E::F32, 1);
    Some(())
}

pub(super) fn lower_f32_reduce(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    let acc_slot = *spec.acc_slots.first()?;
    let (mut sc, _) = init_twobuf_vec_scaffold_with_post(func, map, spec, 8, None, true)?;
    let x_acc = sc.ctx.alloc_vec()?;
    materialize_init_f32(
        &mut sc.ctx,
        func,
        eval_init_acc_opt(func, spec, acc_slot),
        sc.pre_blk,
        x_acc,
    )?;

    let (v_acc0, v_acc1, v_acc2, v_acc3) = (
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    );
    let (v_a, v_b) = (sc.ctx.alloc_vec()?, sc.ctx.alloc_vec()?);
    sc.ctx
        .bcast_seq(sc.vec_pre_blk, S::VecF32x8, E::F32, 8, &[(v_acc0, Imm(0))]);
    let vec_main_post = sc.vec_main_post;
    let (r_i, r_lim, r_vec_end) = (sc.r_i, sc.r_lim, sc.r_vec_end);
    sc.ctx.emit_steps(
        sc.vec_pre_blk,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Ult, r_vec_end, Imm(32), sc.v1_hdr),
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(32), E::U64),
        ],
    );
    sc.ctx.bcast_seq(
        sc.vec_pre_blk,
        S::VecF32x8,
        E::F32,
        8,
        &[(v_acc1, Imm(0)), (v_acc2, Imm(0)), (v_acc3, Imm(0))],
    );
    for (k, v_acc) in [v_acc0, v_acc1, v_acc2, v_acc3].into_iter().enumerate() {
        emit_f32_chunk(
            &mut sc.ctx,
            sc.vec_main_blk,
            spec,
            r_i,
            (k as i32) * 32,
            v_acc,
            v_a,
            v_b,
        );
    }
    sc.ctx.emit_steps(
        sc.vec_main_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(32), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.vec_main_blk),
            super::ctx::CtxStep::Jmp(vec_main_post),
        ],
    );
    sc.ctx.emit_steps(
        vec_main_post,
        &[
            Alu(S::VecF32x8, A::FAdd, v_acc0, v_acc0, Reg(v_acc1), E::F32),
            Alu(S::VecF32x8, A::FAdd, v_acc2, v_acc2, Reg(v_acc3), E::F32),
            Alu(S::VecF32x8, A::FAdd, v_acc0, v_acc0, Reg(v_acc2), E::F32),
            super::ctx::CtxStep::Jmp(sc.v1_hdr),
        ],
    );
    sc.ctx.emit_steps(
        sc.v1_hdr,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Ult, r_vec_end, Imm(8), sc.hred_blk),
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(8), E::U64),
        ],
    );
    emit_f32_chunk(&mut sc.ctx, sc.v1_blk, spec, r_i, 0, v_acc0, v_a, v_b);
    sc.ctx.emit_steps(
        sc.v1_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(8), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.v1_blk),
        ],
    );
    sc.ctx.free_gpr(r_vec_end);
    sc.ctx.emit_steps(
        sc.tail_hdr_blk,
        &[CmpBr(CmpKind::Uge, r_i, Reg(r_lim), sc.exit_blk)],
    );

    emit_f32_hreduce(&mut sc.ctx, sc.hred_blk, x_acc, v_acc0, v_a, v_b);
    sc.ctx.vzeroupper(sc.hred_blk);

    let (r_i, r_lim, tail_blk, exit_blk) = (sc.r_i, sc.r_lim, sc.tail_blk, sc.exit_blk);
    sc.ctx.emit_steps(
        tail_blk,
        &[
            Load(S::Scalar32, v_a, spec.buf_a, Some(r_i), 0, E::F32, 1),
            Load(S::Scalar32, v_b, spec.buf_b, Some(r_i), 0, E::F32, 1),
        ],
    );
    let rhs = if spec.op == TwoBufReduceOp::F32L2Sq {
        sc.ctx.emit_steps(
            tail_blk,
            &[Alu(S::Scalar32, A::FSub, v_a, v_a, Reg(v_b), E::F32)],
        );
        v_a
    } else {
        v_b
    };
    sc.ctx.emit(
        tail_blk,
        LoweredOp::Fma {
            dst: x_acc,
            a: v_a,
            b: rhs,
            c: x_acc,
        },
        S::Scalar32,
    );
    sc.ctx.emit_steps(
        tail_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
            CmpBr(CmpKind::Ult, r_i, Reg(r_lim), tail_blk),
        ],
    );
    sc.ctx.free_gpr(r_i);
    sc.ctx.free_gpr(r_lim);

    if spec.epilogue == TwoBufPostEpilogue::NegF32 {
        sc.ctx
            .emit_steps(exit_blk, &[Unary(UnaryKind::Neg, x_acc, x_acc, E::F32)]);
    }

    finalize_with_guards_opt(
        sc.ctx,
        func,
        &spec.loc,
        map,
        profile,
        S::VecF32x8,
        exit_blk,
        vec![x_acc],
        Some(&sc.guard_state),
        false,
    )
}
