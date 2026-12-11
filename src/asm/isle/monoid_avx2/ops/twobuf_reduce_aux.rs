//! Auxiliary two-buffer reduction lowering: opt-in AVX2 `F32FmaDot` / `F32L2Sq` reductions.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
};
use crate::monoid::{TwoBufPostEpilogue, TwoBufReduceOp, TwoBufReduceSpec};

use super::super::types::LowerCtx;
use super::ctx::CtxStep::{Alu, CmpBr, Load, Unary};
use super::guard_epilogue::finalize_with_guards_opt;
use super::twobuf_reduce::{eval_init_acc_opt, init_twobuf_vec_scaffold_with_post};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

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
        &[Load(
            S::VecF32x8,
            v_a,
            spec.buf_a,
            Some(r_i),
            disp,
            E::F32,
            8,
        )],
    );
    let rhs = if spec.op == TwoBufReduceOp::F32L2Sq {
        ctx.emit_steps(
            blk,
            &[Alu(
                S::VecF32x8,
                A::FSub,
                v_a,
                v_a,
                MachineOperand::Mem {
                    buf: spec.buf_b,
                    index: Some(r_i),
                    disp,
                    elem_bytes: 4,
                },
                E::F32,
            )],
        );
        v_a
    } else {
        ctx.emit_steps(
            blk,
            &[Load(
                S::VecF32x8,
                v_b,
                spec.buf_b,
                Some(r_i),
                disp,
                E::F32,
                8,
            )],
        );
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

fn emit_f32_unrolled_chunks(
    ctx: &mut LowerCtx,
    blk: usize,
    spec: &TwoBufReduceSpec,
    r_i: PhysReg,
    v_accs: &[PhysReg],
    v_scratch: &[PhysReg; 4],
) {
    for (k, &v_acc) in v_accs.iter().enumerate() {
        let (v_a, v_b) = if spec.op == TwoBufReduceOp::F32L2Sq {
            let vs = v_scratch[k % 4];
            (vs, vs)
        } else {
            let pair = (k % 2) * 2;
            (v_scratch[pair], v_scratch[pair + 1])
        };
        emit_f32_chunk(ctx, blk, spec, r_i, (k as i32) * 32, v_acc, v_a, v_b);
    }
}

fn move_tail_blocks_before(ctx: &mut LowerCtx, insert_at: usize, tail_count: usize) {
    let n = ctx.blocks.len();
    if tail_count == 0 || insert_at + tail_count >= n {
        return;
    }
    let tail_start = n - tail_count;
    let mut remap = vec![0usize; n];
    for (old, slot) in remap.iter_mut().enumerate() {
        *slot = if old < insert_at {
            old
        } else if old >= tail_start {
            insert_at + (old - tail_start)
        } else {
            old + tail_count
        };
    }
    let mut moved = ctx.blocks.split_off(tail_start);
    let mut rest = ctx.blocks.split_off(insert_at);
    ctx.blocks.append(&mut moved);
    ctx.blocks.append(&mut rest);
    for (idx, blk) in ctx.blocks.iter_mut().enumerate() {
        blk.id = idx;
        for ins in &mut blk.instrs {
            match &mut ins.op {
                LoweredOp::Jump { target_block }
                | LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. } => {
                    if *target_block < n {
                        *target_block = remap[*target_block];
                    }
                }
                _ => {}
            }
            match &mut ins.witness_op {
                crate::ir::MachineOp::Jump { target_block }
                | crate::ir::MachineOp::BranchIf { target_block, .. }
                | crate::ir::MachineOp::CmpBranch { target_block, .. } => {
                    if *target_block < n {
                        *target_block = remap[*target_block];
                    }
                }
                _ => {}
            }
        }
    }
}

fn emit_f32_hreduce(
    ctx: &mut LowerCtx,
    blk: usize,
    x_acc: PhysReg,
    v_area: PhysReg,
    t0: PhysReg,
    t1: PhysReg,
    add_init: bool,
) {
    super::twobuf_reduce::emit_vec_shuf(ctx, blk, S::VecF32x8, 0xF0, 1, t1, v_area);
    ctx.alu(blk, S::VecF32x8, A::FAdd, t0, v_area, Reg(t1), E::F32);
    super::twobuf_reduce::emit_vec_shuf(ctx, blk, S::VecF32x8, 0xE0, 0x4E, t1, t0);
    ctx.alu(blk, S::VecF32x8, A::FAdd, t0, t0, Reg(t1), E::F32);
    super::twobuf_reduce::emit_vec_shuf(ctx, blk, S::VecF32x8, 0xE0, 0xB1, t1, t0);
    if add_init {
        ctx.alu(blk, S::Scalar32, A::FAdd, t0, t0, Reg(t1), E::F32);
        ctx.alu(blk, S::Scalar32, A::FAdd, x_acc, x_acc, Reg(t0), E::F32);
    } else {
        ctx.alu(blk, S::Scalar32, A::FAdd, x_acc, t0, Reg(t1), E::F32);
    }
}

fn materialize_init_f32(
    ctx: &mut LowerCtx,
    func: &Function,
    init_opt: Option<NodeId>,
    pre_blk: usize,
    x_acc: PhysReg,
) -> Option<u32> {
    let bits = match init_opt {
        Some(nid) => match func.nodes[nid].op {
            Op::ConstF32(b) => b,
            _ => return None,
        },
        None => 0,
    };
    let br_pos = ctx.blocks[pre_blk]
        .instrs
        .iter()
        .position(|ins| matches!(ins.op, LoweredOp::CmpBranch { .. }));
    ctx.bcast(pre_blk, S::Scalar32, x_acc, Imm(i64::from(bits)), E::F32, 1);
    if let Some(pos) = br_pos
        && let Some(ins) = ctx.blocks[pre_blk].instrs.pop()
    {
        ctx.blocks[pre_blk].instrs.insert(pos, ins);
    }
    Some(bits)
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
    let init_bits = materialize_init_f32(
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
    let (v_acc4, v_acc5, v_acc6, v_acc7) = (
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    );
    let v_scratch = [
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    ];
    let (v_a0, v_a1) = (v_scratch[0], v_scratch[1]);
    let (root_id, body_id) = (func.root_region, spec.loc.theta_body);
    let vec8_tail4_blk = sc.ctx.new_block(root_id, false, false);
    let vec8_pre_blk = sc.ctx.new_block(root_id, false, false);
    let vec8_main_blk = sc.ctx.new_block(body_id, true, true);
    let vec8_post_blk = sc.ctx.new_block(root_id, false, false);

    sc.ctx
        .bcast_seq(sc.vec_pre_blk, S::VecF32x8, E::F32, 8, &[(v_acc0, Imm(0))]);
    let vec_main_post = sc.vec_main_post;
    let (r_i, r_lim, r_vec_end) = (sc.r_i, sc.r_lim, sc.r_vec_end);
    sc.ctx.emit_steps(
        sc.vec_pre_blk,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Ult, r_vec_end, Imm(32), sc.v1_hdr),
        ],
    );
    sc.ctx.bcast_seq(
        sc.vec_pre_blk,
        S::VecF32x8,
        E::F32,
        8,
        &[(v_acc1, Imm(0)), (v_acc2, Imm(0)), (v_acc3, Imm(0))],
    );
    sc.ctx.emit_steps(
        sc.vec_pre_blk,
        &[
            CmpBr(CmpKind::Uge, r_vec_end, Imm(256), vec8_pre_blk),
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(32), E::U64),
        ],
    );
    let v_accs4 = [v_acc0, v_acc1, v_acc2, v_acc3];
    emit_f32_unrolled_chunks(
        &mut sc.ctx,
        sc.vec_main_blk,
        spec,
        r_i,
        &v_accs4,
        &v_scratch,
    );
    sc.ctx.emit_steps(
        sc.vec_main_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(32), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.vec_main_blk),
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
        vec8_tail4_blk,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(32), E::U64),
            super::ctx::CtxStep::Jmp(sc.vec_main_blk),
        ],
    );
    sc.ctx.emit_steps(
        vec8_pre_blk,
        &[Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(64), E::U64)],
    );
    sc.ctx.bcast_seq(
        vec8_pre_blk,
        S::VecF32x8,
        E::F32,
        8,
        &[
            (v_acc4, Imm(0)),
            (v_acc5, Imm(0)),
            (v_acc6, Imm(0)),
            (v_acc7, Imm(0)),
        ],
    );
    let v_accs8 = [
        v_acc0, v_acc1, v_acc2, v_acc3, v_acc4, v_acc5, v_acc6, v_acc7,
    ];
    emit_f32_unrolled_chunks(
        &mut sc.ctx,
        vec8_main_blk,
        spec,
        r_i,
        &v_accs8[..4],
        &v_scratch,
    );
    sc.ctx.emit_steps(
        vec8_main_blk,
        &[Alu(S::Scalar64, A::Add, r_i, r_i, Imm(32), E::U64)],
    );
    emit_f32_unrolled_chunks(
        &mut sc.ctx,
        vec8_main_blk,
        spec,
        r_i,
        &v_accs8[4..],
        &v_scratch,
    );
    sc.ctx.emit_steps(
        vec8_main_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(32), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), vec8_main_blk),
        ],
    );
    sc.ctx.emit_steps(
        vec8_post_blk,
        &[
            Alu(S::VecF32x8, A::FAdd, v_acc0, v_acc0, Reg(v_acc4), E::F32),
            Alu(S::VecF32x8, A::FAdd, v_acc1, v_acc1, Reg(v_acc5), E::F32),
            Alu(S::VecF32x8, A::FAdd, v_acc2, v_acc2, Reg(v_acc6), E::F32),
            Alu(S::VecF32x8, A::FAdd, v_acc3, v_acc3, Reg(v_acc7), E::F32),
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Uge, r_vec_end, Imm(32), vec8_tail4_blk),
            Alu(S::VecF32x8, A::FAdd, v_acc0, v_acc0, Reg(v_acc1), E::F32),
            Alu(S::VecF32x8, A::FAdd, v_acc2, v_acc2, Reg(v_acc3), E::F32),
            Alu(S::VecF32x8, A::FAdd, v_acc0, v_acc0, Reg(v_acc2), E::F32),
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
    emit_f32_chunk(&mut sc.ctx, sc.v1_blk, spec, r_i, 0, v_acc0, v_a0, v_a1);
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

    emit_f32_hreduce(
        &mut sc.ctx,
        sc.hred_blk,
        x_acc,
        v_acc0,
        v_a0,
        v_a1,
        init_bits != 0,
    );
    sc.ctx.vzeroupper(sc.hred_blk);

    let (r_i, r_lim, tail_blk, exit_blk) = (sc.r_i, sc.r_lim, sc.tail_blk, sc.exit_blk);
    sc.ctx.emit_steps(
        tail_blk,
        &[
            Load(S::Scalar32, v_a0, spec.buf_a, Some(r_i), 0, E::F32, 1),
            Load(S::Scalar32, v_a1, spec.buf_b, Some(r_i), 0, E::F32, 1),
        ],
    );
    let rhs = if spec.op == TwoBufReduceOp::F32L2Sq {
        sc.ctx.emit_steps(
            tail_blk,
            &[Alu(S::Scalar32, A::FSub, v_a0, v_a0, Reg(v_a1), E::F32)],
        );
        v_a0
    } else {
        v_a1
    };
    sc.ctx.emit(
        tail_blk,
        LoweredOp::Fma {
            dst: x_acc,
            a: v_a0,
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

    let final_exit_blk = if sc.v1_hdr <= exit_blk {
        exit_blk + 4
    } else {
        exit_blk
    };
    move_tail_blocks_before(&mut sc.ctx, sc.v1_hdr, 4);

    finalize_with_guards_opt(
        sc.ctx,
        func,
        &spec.loc,
        map,
        profile,
        S::VecF32x8,
        final_exit_blk,
        vec![x_acc],
        Some(&sc.guard_state),
        false,
    )
}
