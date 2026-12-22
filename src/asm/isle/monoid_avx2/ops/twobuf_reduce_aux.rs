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
    if spec.op == TwoBufReduceOp::F32L2Sq {
        for (half_idx, half) in v_accs.chunks(4).enumerate() {
            let base = half_idx * 4;
            for (k, _) in half.iter().enumerate() {
                let disp = ((base + k) as i32) * 32;
                ctx.emit_steps(
                    blk,
                    &[Load(
                        S::VecF32x8,
                        v_scratch[k],
                        spec.buf_a,
                        Some(r_i),
                        disp,
                        E::F32,
                        8,
                    )],
                );
            }
            for (k, _) in half.iter().enumerate() {
                let disp = ((base + k) as i32) * 32;
                ctx.emit_steps(
                    blk,
                    &[Alu(
                        S::VecF32x8,
                        A::FSub,
                        v_scratch[k],
                        v_scratch[k],
                        MachineOperand::Mem {
                            buf: spec.buf_b,
                            index: Some(r_i),
                            disp,
                            elem_bytes: 4,
                        },
                        E::F32,
                    )],
                );
            }
            for (k, &v_acc) in half.iter().enumerate() {
                ctx.emit(
                    blk,
                    LoweredOp::Fma {
                        dst: v_acc,
                        a: v_scratch[k],
                        b: v_scratch[k],
                        c: v_acc,
                    },
                    S::VecF32x8,
                );
            }
        }
    } else {
        for (pair_idx, pair) in v_accs.chunks(2).enumerate() {
            let base = pair_idx * 2;
            for (j, _) in pair.iter().enumerate() {
                let disp = ((base + j) as i32) * 32;
                let (v_a, v_b) = (v_scratch[j * 2], v_scratch[j * 2 + 1]);
                ctx.emit_steps(
                    blk,
                    &[
                        Load(S::VecF32x8, v_a, spec.buf_a, Some(r_i), disp, E::F32, 8),
                        Load(S::VecF32x8, v_b, spec.buf_b, Some(r_i), disp, E::F32, 8),
                    ],
                );
            }
            for (j, &v_acc) in pair.iter().enumerate() {
                let (v_a, v_b) = (v_scratch[j * 2], v_scratch[j * 2 + 1]);
                ctx.emit(
                    blk,
                    LoweredOp::Fma {
                        dst: v_acc,
                        a: v_a,
                        b: v_b,
                        c: v_acc,
                    },
                    S::VecF32x8,
                );
            }
        }
    }
}

pub(super) fn reorder_blocks(ctx: &mut LowerCtx, order: &[usize]) {
    let n = ctx.blocks.len();
    debug_assert_eq!(order.len(), n);
    let mut remap = vec![0usize; n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        remap[old_idx] = new_idx;
    }
    let mut old_blocks: Vec<Option<_>> = ctx.blocks.drain(..).map(Some).collect();
    for &old_idx in order {
        if let Some(blk) = old_blocks[old_idx].take() {
            ctx.blocks.push(blk);
        }
    }
    for (idx, blk) in ctx.blocks.iter_mut().enumerate() {
        blk.id = idx;
        for ins in &mut blk.instrs {
            match &mut ins.op {
                LoweredOp::Jump { target_block }
                | LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. } => {
                    let old_idx = *target_block;
                    if let Some(&new_idx) = remap.get(old_idx) {
                        *target_block = new_idx;
                    }
                }
                _ => {}
            }
            match &mut ins.witness_op {
                crate::ir::MachineOp::Jump { target_block }
                | crate::ir::MachineOp::BranchIf { target_block, .. }
                | crate::ir::MachineOp::CmpBranch { target_block, .. } => {
                    let old_idx = *target_block;
                    if let Some(&new_idx) = remap.get(old_idx) {
                        *target_block = new_idx;
                    }
                }
                _ => {}
            }
        }
    }
}

pub(super) fn emit_f32_hreduce(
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
    if bits != 0 {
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

    let v_scratch = [
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    ];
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
    let (v_a0, v_a1) = (v_scratch[0], v_scratch[1]);
    let (root_id, body_id) = (func.root_region, spec.loc.theta_body);
    let vec8_tail4_blk = sc.ctx.new_block(root_id, false, false);
    let vec8_pre_blk = sc.ctx.new_block(root_id, false, false);
    let vec8_main_blk = sc.ctx.new_block(body_id, true, true);
    let vec8_post_blk = sc.ctx.new_block(root_id, false, false);
    let v1_pre_blk = sc.ctx.new_block(root_id, false, false);

    let mut extra_tail_zero = Vec::new();
    if init_bits == 0 {
        for idx in 0..sc.ctx.blocks[sc.pre_blk].instrs.len() {
            if let LoweredOp::CmpBranch { target_block, .. } =
                sc.ctx.blocks[sc.pre_blk].instrs[idx].op
                && (target_block == sc.tail_hdr_blk || target_block == sc.exit_blk)
            {
                let z_blk = sc.ctx.new_block(root_id, false, false);
                let _ = sc.ctx.patch_branch_target(sc.pre_blk, idx, z_blk);
                sc.ctx.bcast(z_blk, S::Scalar32, x_acc, Imm(0), E::F32, 1);
                sc.ctx
                    .emit_steps(z_blk, &[super::ctx::CtxStep::Jmp(target_block)]);
                extra_tail_zero.push(z_blk);
            }
        }
    }

    sc.ctx
        .bcast_seq(sc.vec_pre_blk, S::VecF32x8, E::F32, 8, &[(v_acc0, Imm(0))]);
    let vec_main_post = sc.vec_main_post;
    let (r_i, r_lim, r_vec_end) = (sc.r_i, sc.r_lim, sc.r_vec_end);
    if spec.iv.init_val == 0 {
        sc.ctx.emit_steps(
            sc.vec_pre_blk,
            &[CmpBr(CmpKind::Ult, r_lim, Imm(32), sc.v1_blk)],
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
                CmpBr(CmpKind::Uge, r_lim, Imm(256), vec8_pre_blk),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(32), E::U64),
            ],
        );
    } else {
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
    }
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
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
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
        &[CmpBr(CmpKind::Uge, r_vec_end, Imm(8), v1_pre_blk)],
    );
    sc.ctx.emit_steps(
        v1_pre_blk,
        &[Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(8), E::U64)],
    );
    emit_f32_chunk(&mut sc.ctx, sc.v1_blk, spec, r_i, 0, v_acc0, v_a0, v_a1);
    sc.ctx.emit_steps(
        sc.v1_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(8), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.v1_blk),
            super::ctx::CtxStep::Jmp(sc.hred_blk),
        ],
    );
    sc.ctx.free_gpr(r_vec_end);
    sc.ctx.emit_steps(
        sc.tail_hdr_blk,
        &[CmpBr(CmpKind::Ult, r_i, Reg(r_lim), sc.tail_blk)],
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
            super::ctx::CtxStep::Jmp(exit_blk),
        ],
    );
    sc.ctx.free_gpr(r_i);
    sc.ctx.free_gpr(r_lim);

    if spec.epilogue == TwoBufPostEpilogue::NegF32 {
        sc.ctx
            .emit_steps(exit_blk, &[Unary(UnaryKind::Neg, x_acc, x_acc, E::F32)]);
    }

    let mut order = Vec::with_capacity(sc.ctx.blocks.len());
    for b in 0..sc.pre_blk {
        order.push(b);
    }
    order.extend_from_slice(&[
        sc.pre_blk,
        sc.vec_pre_blk,
        sc.vec_main_blk,
        vec_main_post,
        vec8_tail4_blk,
        vec8_pre_blk,
        vec8_main_blk,
        vec8_post_blk,
        sc.v1_hdr,
        sc.hred_blk,
        sc.tail_hdr_blk,
        exit_blk,
        v1_pre_blk,
        sc.v1_blk,
        tail_blk,
    ]);
    order.extend(extra_tail_zero);
    let final_exit_blk = order
        .iter()
        .position(|&id| id == exit_blk)
        .unwrap_or(exit_blk);
    reorder_blocks(&mut sc.ctx, &order);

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
