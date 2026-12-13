//! Two-buffer FP reduction lowering for `f64`, `bf16`, and `f16` (`F16C`) kernels.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
};
use crate::monoid::{TwoBufPostEpilogue, TwoBufReduceOp, TwoBufReduceSpec};

use super::super::types::LowerCtx;
use super::ctx::CtxStep::{Alu, CmpBr, HReduce, Jmp, Load, LoadExtend, Unary};
use super::guard_epilogue::finalize_with_guards_opt;
use super::twobuf_reduce::{eval_init_acc_opt, init_twobuf_vec_scaffold_with_post};
use super::twobuf_reduce_aux::{emit_f32_hreduce, reorder_blocks};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};

use AluKind as A;
use ElemTy as E;
use MachineOperand::{Imm, Reg};
use SelectedClass as S;

/// Lowers `F64*`, `Bf16*`, and `F16*` two-buffer reductions to AVX2+FMA3/F16C.
pub(super) fn lower_fp_twobuf_reduce(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    match spec.op {
        TwoBufReduceOp::F64FmaDot | TwoBufReduceOp::F64L2Sq => {
            lower_f64_reduce(func, map, profile, spec)
        }
        TwoBufReduceOp::Bf16FmaDot
        | TwoBufReduceOp::Bf16L2Sq
        | TwoBufReduceOp::F16FmaDot
        | TwoBufReduceOp::F16L2Sq => lower_u16_fp_reduce(func, map, profile, spec),
        _ => None,
    }
}

fn materialize_init_fp(
    ctx: &mut LowerCtx,
    func: &Function,
    init_opt: Option<NodeId>,
    pre_blk: usize,
    x_acc: PhysReg,
    is_f64: bool,
) -> Option<u64> {
    let bits = match init_opt {
        Some(nid) => match func.nodes[nid].op {
            Op::ConstF64(b) if is_f64 => b,
            Op::ConstF32(b) if !is_f64 => u64::from(b),
            _ => return None,
        },
        None => 0,
    };
    if bits != 0 {
        let br_pos = ctx.blocks[pre_blk]
            .instrs
            .iter()
            .position(|ins| matches!(ins.op, LoweredOp::CmpBranch { .. }));
        let (cls, ty) = if is_f64 {
            (S::Scalar64, E::F64)
        } else {
            (S::Scalar32, E::F32)
        };
        ctx.bcast(pre_blk, cls, x_acc, Imm(bits as i64), ty, 1);
        if let Some(pos) = br_pos
            && let Some(ins) = ctx.blocks[pre_blk].instrs.pop()
        {
            ctx.blocks[pre_blk].instrs.insert(pos, ins);
        }
    }
    Some(bits)
}

fn patch_zero_init_branches(
    ctx: &mut LowerCtx,
    root_id: usize,
    pre_blk: usize,
    tail_hdr_blk: usize,
    exit_blk: usize,
    x_acc: PhysReg,
    is_f64: bool,
) -> Vec<usize> {
    let mut extra = Vec::new();
    let (cls, ty) = if is_f64 {
        (S::Scalar64, E::F64)
    } else {
        (S::Scalar32, E::F32)
    };
    for idx in 0..ctx.blocks[pre_blk].instrs.len() {
        if let LoweredOp::CmpBranch { target_block, .. } = ctx.blocks[pre_blk].instrs[idx].op
            && (target_block == tail_hdr_blk || target_block == exit_blk)
        {
            let z_blk = ctx.new_block(root_id, false, false);
            let _ = ctx.patch_branch_target(pre_blk, idx, z_blk);
            ctx.bcast(z_blk, cls, x_acc, Imm(0), ty, 1);
            ctx.emit_steps(z_blk, &[Jmp(target_block)]);
            extra.push(z_blk);
        }
    }
    extra
}

fn emit_f64_chunk(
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
            S::VecF64x4,
            v_a,
            spec.buf_a,
            Some(r_i),
            disp,
            E::F64,
            4,
        )],
    );
    let rhs = if spec.op == TwoBufReduceOp::F64L2Sq {
        ctx.emit_steps(
            blk,
            &[Alu(
                S::VecF64x4,
                A::FSub,
                v_a,
                v_a,
                MachineOperand::Mem {
                    buf: spec.buf_b,
                    index: Some(r_i),
                    disp,
                    elem_bytes: 8,
                },
                E::F64,
            )],
        );
        v_a
    } else {
        ctx.emit_steps(
            blk,
            &[Load(
                S::VecF64x4,
                v_b,
                spec.buf_b,
                Some(r_i),
                disp,
                E::F64,
                4,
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
        S::VecF64x4,
    );
}

fn emit_f64_unrolled_chunks(
    ctx: &mut LowerCtx,
    blk: usize,
    spec: &TwoBufReduceSpec,
    r_i: PhysReg,
    v_accs: &[PhysReg],
    v_scratch: &[PhysReg; 4],
) {
    if spec.op == TwoBufReduceOp::F64L2Sq {
        for (half_idx, half) in v_accs.chunks(4).enumerate() {
            let base = half_idx * 4;
            for (k, _) in half.iter().enumerate() {
                let disp = ((base + k) as i32) * 32;
                ctx.emit_steps(
                    blk,
                    &[Load(
                        S::VecF64x4,
                        v_scratch[k],
                        spec.buf_a,
                        Some(r_i),
                        disp,
                        E::F64,
                        4,
                    )],
                );
            }
            for (k, _) in half.iter().enumerate() {
                let disp = ((base + k) as i32) * 32;
                ctx.emit_steps(
                    blk,
                    &[Alu(
                        S::VecF64x4,
                        A::FSub,
                        v_scratch[k],
                        v_scratch[k],
                        MachineOperand::Mem {
                            buf: spec.buf_b,
                            index: Some(r_i),
                            disp,
                            elem_bytes: 8,
                        },
                        E::F64,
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
                    S::VecF64x4,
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
                        Load(S::VecF64x4, v_a, spec.buf_a, Some(r_i), disp, E::F64, 4),
                        Load(S::VecF64x4, v_b, spec.buf_b, Some(r_i), disp, E::F64, 4),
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
                    S::VecF64x4,
                );
            }
        }
    }
}

fn lower_f64_reduce(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    if !matches!(
        spec.epilogue,
        TwoBufPostEpilogue::IdentityF64 | TwoBufPostEpilogue::NegF64
    ) {
        return None;
    }
    let acc_slot = *spec.acc_slots.first()?;
    let (mut sc, _) = init_twobuf_vec_scaffold_with_post(func, map, spec, 4, None, true)?;
    let x_acc = sc.ctx.alloc_vec()?;
    let init_bits = materialize_init_fp(
        &mut sc.ctx,
        func,
        eval_init_acc_opt(func, spec, acc_slot),
        sc.pre_blk,
        x_acc,
        true,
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

    let extra_tail_zero = if init_bits == 0 {
        patch_zero_init_branches(
            &mut sc.ctx,
            root_id,
            sc.pre_blk,
            sc.tail_hdr_blk,
            sc.exit_blk,
            x_acc,
            true,
        )
    } else {
        Vec::new()
    };

    sc.ctx
        .bcast_seq(sc.vec_pre_blk, S::VecF64x4, E::F64, 4, &[(v_acc0, Imm(0))]);
    let vec_main_post = sc.vec_main_post;
    let (r_i, r_lim, r_vec_end) = (sc.r_i, sc.r_lim, sc.r_vec_end);
    if spec.iv.init_val == 0 {
        sc.ctx.emit_steps(
            sc.vec_pre_blk,
            &[CmpBr(CmpKind::Ult, r_lim, Imm(16), sc.v1_blk)],
        );
        sc.ctx.bcast_seq(
            sc.vec_pre_blk,
            S::VecF64x4,
            E::F64,
            4,
            &[(v_acc1, Imm(0)), (v_acc2, Imm(0)), (v_acc3, Imm(0))],
        );
        sc.ctx.emit_steps(
            sc.vec_pre_blk,
            &[
                CmpBr(CmpKind::Uge, r_lim, Imm(128), vec8_pre_blk),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(16), E::U64),
            ],
        );
    } else {
        sc.ctx.emit_steps(
            sc.vec_pre_blk,
            &[
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
                CmpBr(CmpKind::Ult, r_vec_end, Imm(16), sc.v1_hdr),
            ],
        );
        sc.ctx.bcast_seq(
            sc.vec_pre_blk,
            S::VecF64x4,
            E::F64,
            4,
            &[(v_acc1, Imm(0)), (v_acc2, Imm(0)), (v_acc3, Imm(0))],
        );
        sc.ctx.emit_steps(
            sc.vec_pre_blk,
            &[
                CmpBr(CmpKind::Uge, r_vec_end, Imm(128), vec8_pre_blk),
                Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(16), E::U64),
            ],
        );
    }
    let v_accs4 = [v_acc0, v_acc1, v_acc2, v_acc3];
    emit_f64_unrolled_chunks(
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
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(16), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.vec_main_blk),
        ],
    );
    sc.ctx.emit_steps(
        vec_main_post,
        &[
            Alu(S::VecF64x4, A::FAdd, v_acc0, v_acc0, Reg(v_acc1), E::F64),
            Alu(S::VecF64x4, A::FAdd, v_acc2, v_acc2, Reg(v_acc3), E::F64),
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            Alu(S::VecF64x4, A::FAdd, v_acc0, v_acc0, Reg(v_acc2), E::F64),
            Jmp(sc.v1_hdr),
        ],
    );
    sc.ctx.emit_steps(
        vec8_tail4_blk,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(16), E::U64),
            Jmp(sc.vec_main_blk),
        ],
    );
    sc.ctx.emit_steps(
        vec8_pre_blk,
        &[Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(32), E::U64)],
    );
    sc.ctx.bcast_seq(
        vec8_pre_blk,
        S::VecF64x4,
        E::F64,
        4,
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
    emit_f64_unrolled_chunks(
        &mut sc.ctx,
        vec8_main_blk,
        spec,
        r_i,
        &v_accs8[..4],
        &v_scratch,
    );
    sc.ctx.emit_steps(
        vec8_main_blk,
        &[Alu(S::Scalar64, A::Add, r_i, r_i, Imm(16), E::U64)],
    );
    emit_f64_unrolled_chunks(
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
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(16), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), vec8_main_blk),
        ],
    );
    sc.ctx.emit_steps(
        vec8_post_blk,
        &[
            Alu(S::VecF64x4, A::FAdd, v_acc0, v_acc0, Reg(v_acc4), E::F64),
            Alu(S::VecF64x4, A::FAdd, v_acc1, v_acc1, Reg(v_acc5), E::F64),
            Alu(S::VecF64x4, A::FAdd, v_acc2, v_acc2, Reg(v_acc6), E::F64),
            Alu(S::VecF64x4, A::FAdd, v_acc3, v_acc3, Reg(v_acc7), E::F64),
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Reg(r_i), E::U64),
            CmpBr(CmpKind::Uge, r_vec_end, Imm(16), vec8_tail4_blk),
            Alu(S::VecF64x4, A::FAdd, v_acc0, v_acc0, Reg(v_acc1), E::F64),
            Alu(S::VecF64x4, A::FAdd, v_acc2, v_acc2, Reg(v_acc3), E::F64),
            Alu(S::VecF64x4, A::FAdd, v_acc0, v_acc0, Reg(v_acc2), E::F64),
        ],
    );
    sc.ctx.emit_steps(
        sc.v1_hdr,
        &[CmpBr(CmpKind::Uge, r_vec_end, Imm(4), v1_pre_blk)],
    );
    sc.ctx.emit_steps(
        v1_pre_blk,
        &[Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(4), E::U64)],
    );
    emit_f64_chunk(&mut sc.ctx, sc.v1_blk, spec, r_i, 0, v_acc0, v_a0, v_a1);
    sc.ctx.emit_steps(
        sc.v1_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(4), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.v1_blk),
            Jmp(sc.hred_blk),
        ],
    );
    sc.ctx.free_gpr(r_vec_end);
    sc.ctx.emit_steps(
        sc.tail_hdr_blk,
        &[CmpBr(CmpKind::Ult, r_i, Reg(r_lim), sc.tail_blk)],
    );

    if init_bits != 0 {
        sc.ctx.emit_steps(
            sc.hred_blk,
            &[
                HReduce(S::VecF64x4, v_a0, v_acc0, v_a0, v_a1, E::F64),
                Alu(S::Scalar64, A::FAdd, x_acc, x_acc, Reg(v_a0), E::F64),
            ],
        );
    } else {
        sc.ctx.emit_steps(
            sc.hred_blk,
            &[HReduce(S::VecF64x4, x_acc, v_acc0, v_a0, v_a1, E::F64)],
        );
    }
    sc.ctx.vzeroupper(sc.hred_blk);

    let (r_i, r_lim, tail_blk, exit_blk) = (sc.r_i, sc.r_lim, sc.tail_blk, sc.exit_blk);
    sc.ctx.emit_steps(
        tail_blk,
        &[
            Load(S::Scalar64, v_a0, spec.buf_a, Some(r_i), 0, E::F64, 1),
            Load(S::Scalar64, v_a1, spec.buf_b, Some(r_i), 0, E::F64, 1),
        ],
    );
    let rhs = if spec.op == TwoBufReduceOp::F64L2Sq {
        sc.ctx.emit_steps(
            tail_blk,
            &[Alu(S::Scalar64, A::FSub, v_a0, v_a0, Reg(v_a1), E::F64)],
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
        S::Scalar64,
    );
    sc.ctx.emit_steps(
        tail_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(1), E::U64),
            CmpBr(CmpKind::Ult, r_i, Reg(r_lim), tail_blk),
            Jmp(exit_blk),
        ],
    );
    sc.ctx.free_gpr(r_i);
    sc.ctx.free_gpr(r_lim);

    if spec.epilogue == TwoBufPostEpilogue::NegF64 {
        sc.ctx
            .emit_steps(exit_blk, &[Unary(UnaryKind::Neg, x_acc, x_acc, E::F64)]);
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
        S::VecF64x4,
        final_exit_blk,
        vec![x_acc],
        Some(&sc.guard_state),
        false,
    )
}

fn emit_u16_fp_vec_load(
    ctx: &mut LowerCtx,
    blk: usize,
    is_f16: bool,
    dst: PhysReg,
    buf: u8,
    r_i: PhysReg,
    disp: i32,
) {
    if is_f16 {
        ctx.emit_steps(
            blk,
            &[LoadExtend(
                S::VecF32x8,
                dst,
                buf,
                Some(r_i),
                disp,
                E::U16,
                E::F32,
                8,
            )],
        );
    } else {
        ctx.emit_steps(
            blk,
            &[
                LoadExtend(S::VecI32x8, dst, buf, Some(r_i), disp, E::U16, E::U32, 8),
                Alu(S::VecI32x8, A::Shl, dst, dst, Imm(16), E::U32),
            ],
        );
    }
}

fn emit_u16_fp_chunk(
    ctx: &mut LowerCtx,
    blk: usize,
    spec: &TwoBufReduceSpec,
    is_f16: bool,
    is_l2: bool,
    r_i: PhysReg,
    disp: i32,
    v_acc: PhysReg,
    v_a: PhysReg,
    v_b: PhysReg,
) {
    emit_u16_fp_vec_load(ctx, blk, is_f16, v_a, spec.buf_a, r_i, disp);
    emit_u16_fp_vec_load(ctx, blk, is_f16, v_b, spec.buf_b, r_i, disp);
    let rhs = if is_l2 {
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

fn emit_u16_fp_unrolled_chunks(
    ctx: &mut LowerCtx,
    blk: usize,
    spec: &TwoBufReduceSpec,
    is_f16: bool,
    is_l2: bool,
    r_i: PhysReg,
    v_accs: &[PhysReg],
    v_scratch: &[PhysReg; 4],
) {
    for (pair_idx, pair) in v_accs.chunks(2).enumerate() {
        let base = pair_idx * 2;
        for (j, _) in pair.iter().enumerate() {
            let disp = ((base + j) as i32) * 16;
            let (v_a, v_b) = (v_scratch[j * 2], v_scratch[j * 2 + 1]);
            emit_u16_fp_vec_load(ctx, blk, is_f16, v_a, spec.buf_a, r_i, disp);
            emit_u16_fp_vec_load(ctx, blk, is_f16, v_b, spec.buf_b, r_i, disp);
        }
        if is_l2 {
            for (j, _) in pair.iter().enumerate() {
                let (v_a, v_b) = (v_scratch[j * 2], v_scratch[j * 2 + 1]);
                ctx.emit_steps(
                    blk,
                    &[Alu(S::VecF32x8, A::FSub, v_a, v_a, Reg(v_b), E::F32)],
                );
            }
        }
        for (j, &v_acc) in pair.iter().enumerate() {
            let (v_a, v_b) = (v_scratch[j * 2], v_scratch[j * 2 + 1]);
            let rhs = if is_l2 { v_a } else { v_b };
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
    }
}

fn lower_u16_fp_reduce(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    spec: &TwoBufReduceSpec,
) -> Option<LoweredFunction> {
    if !matches!(
        spec.epilogue,
        TwoBufPostEpilogue::IdentityF32 | TwoBufPostEpilogue::NegF32
    ) {
        return None;
    }
    let is_f16 = matches!(spec.op, TwoBufReduceOp::F16FmaDot | TwoBufReduceOp::F16L2Sq);
    let is_l2 = matches!(spec.op, TwoBufReduceOp::Bf16L2Sq | TwoBufReduceOp::F16L2Sq);
    let acc_slot = *spec.acc_slots.first()?;
    let (mut sc, _) = init_twobuf_vec_scaffold_with_post(func, map, spec, 8, None, true)?;
    let x_acc = sc.ctx.alloc_vec()?;
    let init_bits = materialize_init_fp(
        &mut sc.ctx,
        func,
        eval_init_acc_opt(func, spec, acc_slot),
        sc.pre_blk,
        x_acc,
        false,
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

    let extra_tail_zero = if init_bits == 0 {
        patch_zero_init_branches(
            &mut sc.ctx,
            root_id,
            sc.pre_blk,
            sc.tail_hdr_blk,
            sc.exit_blk,
            x_acc,
            false,
        )
    } else {
        Vec::new()
    };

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
    emit_u16_fp_unrolled_chunks(
        &mut sc.ctx,
        sc.vec_main_blk,
        spec,
        is_f16,
        is_l2,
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
            Jmp(sc.v1_hdr),
        ],
    );
    sc.ctx.emit_steps(
        vec8_tail4_blk,
        &[
            Alu(S::Scalar64, A::Sub, r_vec_end, r_lim, Imm(32), E::U64),
            Jmp(sc.vec_main_blk),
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
    emit_u16_fp_unrolled_chunks(
        &mut sc.ctx,
        vec8_main_blk,
        spec,
        is_f16,
        is_l2,
        r_i,
        &v_accs8[..4],
        &v_scratch,
    );
    sc.ctx.emit_steps(
        vec8_main_blk,
        &[Alu(S::Scalar64, A::Add, r_i, r_i, Imm(32), E::U64)],
    );
    emit_u16_fp_unrolled_chunks(
        &mut sc.ctx,
        vec8_main_blk,
        spec,
        is_f16,
        is_l2,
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
    emit_u16_fp_chunk(
        &mut sc.ctx,
        sc.v1_blk,
        spec,
        is_f16,
        is_l2,
        r_i,
        0,
        v_acc0,
        v_a0,
        v_a1,
    );
    sc.ctx.emit_steps(
        sc.v1_blk,
        &[
            Alu(S::Scalar64, A::Add, r_i, r_i, Imm(8), E::U64),
            CmpBr(CmpKind::Ule, r_i, Reg(r_vec_end), sc.v1_blk),
            Jmp(sc.hred_blk),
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
    if is_f16 {
        sc.ctx.emit_steps(
            tail_blk,
            &[
                LoadExtend(
                    S::Scalar32,
                    v_a0,
                    spec.buf_a,
                    Some(r_i),
                    0,
                    E::U16,
                    E::F32,
                    1,
                ),
                LoadExtend(
                    S::Scalar32,
                    v_a1,
                    spec.buf_b,
                    Some(r_i),
                    0,
                    E::U16,
                    E::F32,
                    1,
                ),
            ],
        );
    } else {
        let g_a = sc.ctx.alloc_gpr()?;
        let g_b = sc.ctx.alloc_gpr()?;
        sc.ctx.emit_steps(
            tail_blk,
            &[
                Load(S::Scalar32, g_a, spec.buf_a, Some(r_i), 0, E::U16, 1),
                Alu(S::Scalar32, A::Shl, g_a, g_a, Imm(16), E::U32),
            ],
        );
        sc.ctx.mov_op(tail_blk, S::Scalar32, v_a0, Reg(g_a));
        sc.ctx.emit_steps(
            tail_blk,
            &[
                Load(S::Scalar32, g_b, spec.buf_b, Some(r_i), 0, E::U16, 1),
                Alu(S::Scalar32, A::Shl, g_b, g_b, Imm(16), E::U32),
            ],
        );
        sc.ctx.mov_op(tail_blk, S::Scalar32, v_a1, Reg(g_b));
        sc.ctx.free_gpr(g_a);
        sc.ctx.free_gpr(g_b);
    }
    let rhs = if is_l2 {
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
            Jmp(exit_blk),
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
