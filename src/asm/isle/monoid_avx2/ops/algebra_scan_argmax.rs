//! Branchless AVX2 lowering for `PrefixScan` (inclusive/exclusive) and `ArgMax`
//! (signed/unsigned min/max, strict/non-strict).

use std::collections::BTreeMap;

use crate::ir::{AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, RegMap};

use super::super::types::{LowerCtx, MonoidFoldOp};
use super::algebra_classify::{AlgebraFoldOp, VecAlgebraPlan};
use super::algebra_dag::{
    assoc_identity, can_vec_dag, emit_pack_128_consts, emit_pre_invariants, emit_scalar_map_dag,
    emit_vec_assoc_op, emit_vec_map_dag, emit_vec_pshufb, emit_vec_select, emit_vec_shuffle_tag,
    fold_op_to_alu, maybe_release_scalar_params, work_class_for,
};
use super::algebra_fold::{
    build_loop_blocks, emit_counted_loop_edges, finish_plan, make_mono_view, materialize_slot_acc,
};
use super::ctx::CtxStep::*;
use super::tail::materialize_loop_bound;
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};

pub(super) fn lower_prefix_scan(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &VecAlgebraPlan,
    op: AlgebraFoldOp,
    elem_ty: ElemTy,
    acc_ty: ElemTy,
    acc_slot: usize,
    out_buf: u8,
    inclusive: bool,
    rhs: crate::ir::NodeId,
) -> Option<LoweredFunction> {
    let out_ty = func.bufs.get(usize::from(out_buf))?.elem_ty;
    if out_ty.bytes() != acc_ty.bytes() || !matches!(acc_ty.bits(), 32 | 64) {
        return None;
    }
    let work_ty = if elem_ty.bytes() == acc_ty.bytes() {
        elem_ty
    } else {
        acc_ty
    };
    let (vclass, width) = work_class_for(work_ty)?;
    let tb_acc = func.regions[plan.loc.theta_body].arguments[acc_slot];
    let empty_delayed = BTreeMap::new();
    if !can_vec_dag(
        func,
        plan.loc.theta_body,
        rhs,
        work_ty,
        &[tb_acc],
        &empty_delayed,
    ) {
        return None;
    }

    let mut ctx = LowerCtx::new(func, map);
    let body_id = plan.loc.theta_body;
    let (mut guard_state, pre_blk, vec_blk, hred_blk, tail_hdr_blk, tail_blk, exit_blk) =
        build_loop_blocks(&mut ctx, func, &plan.loc, map)?;

    let mono_view = make_mono_view(plan, MonoidFoldOp::Add, elem_ty.bits(), acc_ty.bits());
    let r_lim = materialize_loop_bound(
        &mut ctx,
        func,
        &mono_view,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    let r_acc = materialize_slot_acc(
        &mut ctx,
        func,
        &plan.loc,
        acc_slot,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    guard_state.release_pre_cache(&mut ctx, &[r_lim, r_acc]);
    let inv_vecs = emit_pre_invariants(
        &mut ctx,
        func,
        &plan.loc,
        pre_blk,
        map,
        &[rhs],
        vclass,
        work_ty,
        &empty_delayed,
    )?;
    maybe_release_scalar_params(
        &mut ctx,
        func,
        &plan.loc,
        map,
        &[rhs],
        &[acc_slot],
        &empty_delayed,
    );

    let (r_i, r_vec_end) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    ctx.mov_imm(pre_blk, r_i, 0);
    let (v_carry, v_id, v_sh4, v_sh8) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    let (v_t0, v_t1, v_t2) = (ctx.alloc_vec()?, ctx.alloc_vec()?, ctx.alloc_vec()?);
    let id_val = assoc_identity(op, work_ty);
    ctx.bcast(
        pre_blk,
        vclass,
        v_carry,
        MachineOperand::Reg(r_acc),
        work_ty,
        vclass.lanes(),
    );
    ctx.bcast(
        pre_blk,
        vclass,
        v_id,
        MachineOperand::Imm(id_val),
        work_ty,
        vclass.lanes(),
    );
    emit_pack_128_consts(
        &mut ctx,
        pre_blk,
        v_sh4,
        v_t0,
        0x0302_0100_8080_8080_u64 as i64,
        0x0B0A_0908_0706_0504_i64,
    );
    emit_pack_128_consts(
        &mut ctx,
        pre_blk,
        v_sh8,
        v_t0,
        0x8080_8080_8080_8080_u64 as i64,
        0x0706_0504_0302_0100_i64,
    );

    let mut memo = BTreeMap::new();
    let v_x = emit_vec_map_dag(
        &mut ctx,
        func,
        body_id,
        vec_blk,
        rhs,
        r_i,
        vclass,
        work_ty,
        &inv_vecs,
        &mut memo,
        v_t2,
        &empty_delayed,
    )?;
    ctx.mov_op(vec_blk, vclass, v_t0, MachineOperand::Reg(v_x));
    if vclass == SelectedClass::VecI32x8 {
        emit_vec_pshufb(
            &mut ctx,
            vec_blk,
            SelectedClass::VecU8x32,
            v_t1,
            v_t0,
            v_sh4,
        );
        if id_val != 0 {
            emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xF1, 0x11, v_t1, v_t1, v_id);
        }
        emit_vec_assoc_op(
            &mut ctx, vec_blk, vclass, work_ty, op, v_t0, v_t0, v_t1, v_t2,
        );
        emit_vec_pshufb(
            &mut ctx,
            vec_blk,
            SelectedClass::VecU8x32,
            v_t1,
            v_t0,
            v_sh8,
        );
        if id_val != 0 {
            emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xF1, 0x33, v_t1, v_t1, v_id);
        }
        emit_vec_assoc_op(
            &mut ctx, vec_blk, vclass, work_ty, op, v_t0, v_t0, v_t1, v_t2,
        );
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xE0, 0xFF, v_t1, v_t0, v_t0);
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xC0, 1, v_t1, v_id, v_t1);
        emit_vec_assoc_op(
            &mut ctx, vec_blk, vclass, work_ty, op, v_t0, v_t0, v_t1, v_t2,
        );
    } else {
        emit_vec_pshufb(
            &mut ctx,
            vec_blk,
            SelectedClass::VecU8x32,
            v_t1,
            v_t0,
            v_sh8,
        );
        if id_val != 0 {
            emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xF1, 0x33, v_t1, v_t1, v_id);
        }
        emit_vec_assoc_op(
            &mut ctx, vec_blk, vclass, work_ty, op, v_t0, v_t0, v_t1, v_t2,
        );
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xD0, 0x55, v_t1, v_t0, v_t0);
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xC0, 1, v_t1, v_id, v_t1);
        emit_vec_assoc_op(
            &mut ctx, vec_blk, vclass, work_ty, op, v_t0, v_t0, v_t1, v_t2,
        );
    }
    emit_vec_assoc_op(
        &mut ctx, vec_blk, vclass, work_ty, op, v_t0, v_t0, v_carry, v_t2,
    );
    if inclusive {
        ctx.emit_steps(
            vec_blk,
            &[Store(
                vclass,
                out_buf,
                Some(r_i),
                0,
                v_t0,
                out_ty,
                width as u8,
            )],
        );
    } else if vclass == SelectedClass::VecI32x8 {
        emit_vec_pshufb(
            &mut ctx,
            vec_blk,
            SelectedClass::VecU8x32,
            v_t1,
            v_t0,
            v_sh4,
        );
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xE0, 0xFF, v_t2, v_t0, v_t0);
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xC0, 1, v_t2, v_carry, v_t2);
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xF1, 0x11, v_t1, v_t1, v_t2);
        ctx.emit_steps(
            vec_blk,
            &[Store(
                vclass,
                out_buf,
                Some(r_i),
                0,
                v_t1,
                out_ty,
                width as u8,
            )],
        );
    } else {
        emit_vec_pshufb(
            &mut ctx,
            vec_blk,
            SelectedClass::VecU8x32,
            v_t1,
            v_t0,
            v_sh8,
        );
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xD0, 0x55, v_t2, v_t0, v_t0);
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xC0, 1, v_t2, v_carry, v_t2);
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xF1, 0x33, v_t1, v_t1, v_t2);
        ctx.emit_steps(
            vec_blk,
            &[Store(
                vclass,
                out_buf,
                Some(r_i),
                0,
                v_t1,
                out_ty,
                width as u8,
            )],
        );
    }
    if vclass == SelectedClass::VecI32x8 {
        emit_vec_shuffle_tag(&mut ctx, vec_blk, vclass, 0xE0, 0xFF, v_carry, v_t0, v_t0);
    } else {
        ctx.mov_op(vec_blk, vclass, v_carry, MachineOperand::Reg(v_t0));
    }
    emit_vec_shuffle_tag(
        &mut ctx, vec_blk, vclass, 0xD0, 0xFF, v_carry, v_carry, v_carry,
    );

    ctx.mov_op(hred_blk, vclass, r_acc, MachineOperand::Reg(v_carry));
    if acc_ty == ElemTy::I32 {
        ctx.push(
            hred_blk,
            LoweredOp::Cast {
                dst: r_acc,
                src: r_acc,
                from: ElemTy::U64,
                to: ElemTy::I32,
                signed: true,
            },
            SelectedClass::Scalar64,
            crate::ir::MachineOp::Mov {
                dst: r_acc,
                src: MachineOperand::Reg(r_acc),
            },
        );
    }

    let mut sc_inv = BTreeMap::new();
    let mut sc_memo = BTreeMap::new();
    let r_val = emit_scalar_map_dag(
        &mut ctx,
        func,
        &plan.loc,
        tail_blk,
        rhs,
        r_i,
        map,
        &mut sc_inv,
        &mut sc_memo,
        &empty_delayed,
    )?;
    let ak = fold_op_to_alu(op)?;
    if !inclusive {
        ctx.emit_steps(
            tail_blk,
            &[Store(
                SelectedClass::Scalar64,
                out_buf,
                Some(r_i),
                0,
                r_acc,
                out_ty,
                1,
            )],
        );
    }
    ctx.alu(
        tail_blk,
        SelectedClass::Scalar64,
        ak,
        r_acc,
        r_acc,
        MachineOperand::Reg(r_val),
        acc_ty,
    );
    if inclusive {
        ctx.emit_steps(
            tail_blk,
            &[Store(
                SelectedClass::Scalar64,
                out_buf,
                Some(r_i),
                0,
                r_acc,
                out_ty,
                1,
            )],
        );
    }
    for r in sc_inv.into_values().chain(sc_memo.into_values()) {
        ctx.free_gpr(r);
    }

    emit_counted_loop_edges(
        &mut ctx,
        pre_blk,
        vec_blk,
        tail_hdr_blk,
        tail_blk,
        exit_blk,
        r_i,
        r_lim,
        r_vec_end,
        0,
        width,
    );
    ctx.free_gpr(r_i);
    ctx.free_gpr(r_lim);
    ctx.free_gpr(r_vec_end);

    finish_plan(
        ctx,
        func,
        &plan.loc,
        map,
        profile,
        vclass,
        exit_blk,
        &[(acc_slot, r_acc)],
        &guard_state,
    )
}

pub(super) fn lower_argmax(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &VecAlgebraPlan,
    elem_ty: ElemTy,
    idx_ty: ElemTy,
    val_slot: usize,
    idx_slot: usize,
    is_min: bool,
    signed: bool,
    strict: bool,
    cand_val: crate::ir::NodeId,
) -> Option<LoweredFunction> {
    let breg = &func.regions[plan.loc.theta_body];
    let forbidden = [breg.arguments[val_slot], breg.arguments[idx_slot]];
    let work_ty = match (elem_ty, signed) {
        (ElemTy::U16, false) => ElemTy::U32,
        (ElemTy::U32 | ElemTy::I32, _) => {
            if signed {
                ElemTy::I32
            } else {
                ElemTy::U32
            }
        }
        (ElemTy::U64 | ElemTy::I64, _) => {
            if signed {
                ElemTy::I64
            } else {
                ElemTy::U64
            }
        }
        _ => return None,
    };
    let (vclass, width) = work_class_for(work_ty)?;
    let empty_delayed = BTreeMap::new();
    if !can_vec_dag(
        func,
        plan.loc.theta_body,
        cand_val,
        work_ty,
        &forbidden,
        &empty_delayed,
    ) {
        return None;
    }

    let mut ctx = LowerCtx::new(func, map);
    let body_id = plan.loc.theta_body;
    let (mut guard_state, pre_blk, vec_blk, hred_blk, tail_hdr_blk, tail_blk, exit_blk) =
        build_loop_blocks(&mut ctx, func, &plan.loc, map)?;

    let mono_view = make_mono_view(plan, MonoidFoldOp::Add, elem_ty.bits(), work_ty.bits());
    let r_lim = materialize_loop_bound(
        &mut ctx,
        func,
        &mono_view,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    let r_bval = materialize_slot_acc(
        &mut ctx,
        func,
        &plan.loc,
        val_slot,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    let r_bidx = materialize_slot_acc(
        &mut ctx,
        func,
        &plan.loc,
        idx_slot,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    guard_state.release_pre_cache(&mut ctx, &[r_lim, r_bval, r_bidx]);
    let inv_vecs = emit_pre_invariants(
        &mut ctx,
        func,
        &plan.loc,
        pre_blk,
        map,
        &[cand_val],
        vclass,
        work_ty,
        &empty_delayed,
    )?;
    maybe_release_scalar_params(
        &mut ctx,
        func,
        &plan.loc,
        map,
        &[cand_val],
        &[val_slot, idx_slot],
        &empty_delayed,
    );

    let (r_i, r_vec_end) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    ctx.mov_imm(pre_blk, r_i, 0);
    let (v_bval, v_bidx, v_cidx, v_step, v_upd) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    let (v_t0, v_t1, v_t2, v_t3) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    let idx_wty = if work_ty.bits() == 64 {
        ElemTy::U64
    } else {
        ElemTy::U32
    };
    ctx.bcast(
        pre_blk,
        vclass,
        v_bval,
        MachineOperand::Reg(r_bval),
        work_ty,
        vclass.lanes(),
    );
    ctx.bcast(
        pre_blk,
        vclass,
        v_bidx,
        MachineOperand::Reg(r_bidx),
        idx_wty,
        vclass.lanes(),
    );
    ctx.bcast(
        pre_blk,
        vclass,
        v_step,
        MachineOperand::Imm(width),
        idx_wty,
        vclass.lanes(),
    );
    ctx.bcast(
        pre_blk,
        vclass,
        v_upd,
        MachineOperand::Imm(0),
        idx_wty,
        vclass.lanes(),
    );
    if vclass == SelectedClass::VecI32x8 {
        emit_pack_128_consts(
            &mut ctx,
            pre_blk,
            v_cidx,
            v_t0,
            0x0000_0001_0000_0000,
            0x0000_0003_0000_0002,
        );
        ctx.bcast(pre_blk, vclass, v_t1, MachineOperand::Imm(4), idx_wty, 8);
        ctx.bcast(pre_blk, vclass, v_t2, MachineOperand::Imm(0), idx_wty, 8);
        emit_vec_shuffle_tag(&mut ctx, pre_blk, vclass, 0xC0, 1, v_t1, v_t2, v_t1);
        ctx.alu(
            pre_blk,
            vclass,
            AluKind::Add,
            v_cidx,
            v_cidx,
            MachineOperand::Reg(v_t1),
            idx_wty,
        );
    } else {
        emit_pack_128_consts(&mut ctx, pre_blk, v_cidx, v_t0, 0, 1);
        emit_pack_128_consts(&mut ctx, pre_blk, v_t1, v_t0, 2, 3);
        emit_vec_shuffle_tag(&mut ctx, pre_blk, vclass, 0xC0, 1, v_cidx, v_cidx, v_t1);
    }

    let cmp_kind = match (is_min, signed, strict) {
        (true, true, true) => CmpKind::Lt,
        (true, true, false) => CmpKind::Le,
        (true, false, true) => CmpKind::Ult,
        (true, false, false) => CmpKind::Ule,
        (false, true, true) => CmpKind::Gt,
        (false, true, false) => CmpKind::Ge,
        (false, false, true) => CmpKind::Ugt,
        (false, false, false) => CmpKind::Uge,
    };
    let cmp_strict = match (is_min, signed) {
        (true, true) => CmpKind::Lt,
        (true, false) => CmpKind::Ult,
        (false, true) => CmpKind::Gt,
        (false, false) => CmpKind::Ugt,
    };

    let mut memo = BTreeMap::new();
    let v_cand = emit_vec_map_dag(
        &mut ctx,
        func,
        body_id,
        vec_blk,
        cand_val,
        r_i,
        vclass,
        work_ty,
        &inv_vecs,
        &mut memo,
        v_t3,
        &empty_delayed,
    )?;
    ctx.cmp(
        vec_blk,
        vclass,
        cmp_kind,
        v_t0,
        v_cand,
        MachineOperand::Reg(v_bval),
        work_ty,
        true,
    );
    emit_vec_select(
        &mut ctx, vec_blk, vclass, v_bval, v_t0, v_cand, v_bval, work_ty,
    );
    emit_vec_select(
        &mut ctx, vec_blk, vclass, v_bidx, v_t0, v_cidx, v_bidx, idx_wty,
    );
    ctx.alu(
        vec_blk,
        vclass,
        AluKind::Or,
        v_upd,
        v_upd,
        MachineOperand::Reg(v_t0),
        idx_wty,
    );
    ctx.alu(
        vec_blk,
        vclass,
        AluKind::Add,
        v_cidx,
        v_cidx,
        MachineOperand::Reg(v_step),
        idx_wty,
    );

    let fold_steps: &[(u8, u8)] = if vclass == SelectedClass::VecI32x8 {
        &[(0xD0, 0x4E), (0xE0, 0x4E), (0xE0, 0xB1)]
    } else {
        &[(0xD0, 0x4E), (0xE0, 0x4E)]
    };
    let tie_cmp = if strict { CmpKind::Ult } else { CmpKind::Ugt };
    for &(tag, imm8) in fold_steps {
        emit_vec_shuffle_tag(&mut ctx, hred_blk, vclass, tag, imm8, v_t0, v_bval, v_bval);
        emit_vec_shuffle_tag(&mut ctx, hred_blk, vclass, tag, imm8, v_t1, v_bidx, v_bidx);
        emit_vec_shuffle_tag(&mut ctx, hred_blk, vclass, tag, imm8, v_t2, v_upd, v_upd);
        ctx.cmp(
            hred_blk,
            vclass,
            cmp_strict,
            v_t3,
            v_t0,
            MachineOperand::Reg(v_bval),
            work_ty,
            true,
        );
        ctx.cmp(
            hred_blk,
            vclass,
            CmpKind::Eq,
            v_cidx,
            v_t0,
            MachineOperand::Reg(v_bval),
            work_ty,
            true,
        );
        ctx.cmp(
            hred_blk,
            vclass,
            tie_cmp,
            v_step,
            v_t1,
            MachineOperand::Reg(v_bidx),
            idx_wty,
            true,
        );
        ctx.alu(
            hred_blk,
            vclass,
            AluKind::And,
            v_cidx,
            v_cidx,
            MachineOperand::Reg(v_step),
            idx_wty,
        );
        ctx.alu(
            hred_blk,
            vclass,
            AluKind::Or,
            v_t3,
            v_t3,
            MachineOperand::Reg(v_cidx),
            idx_wty,
        );
        ctx.push(
            hred_blk,
            LoweredOp::Unary {
                op: UnaryKind::BitNot,
                dst: v_step,
                src: v_upd,
                elem_ty: idx_wty,
            },
            vclass,
            crate::ir::MachineOp::Alu {
                kind: AluKind::Xor,
                dst: v_step,
                lhs: v_upd,
                rhs: MachineOperand::Reg(v_upd),
                width_bits: idx_wty.bits(),
            },
        );
        ctx.alu(
            hred_blk,
            vclass,
            AluKind::Or,
            v_t3,
            v_t3,
            MachineOperand::Reg(v_step),
            idx_wty,
        );
        ctx.alu(
            hred_blk,
            vclass,
            AluKind::And,
            v_t3,
            v_t2,
            MachineOperand::Reg(v_t3),
            idx_wty,
        );
        emit_vec_select(
            &mut ctx, hred_blk, vclass, v_bval, v_t3, v_t0, v_bval, work_ty,
        );
        emit_vec_select(
            &mut ctx, hred_blk, vclass, v_bidx, v_t3, v_t1, v_bidx, idx_wty,
        );
        ctx.alu(
            hred_blk,
            vclass,
            AluKind::Or,
            v_upd,
            v_upd,
            MachineOperand::Reg(v_t2),
            idx_wty,
        );
    }
    ctx.mov_op(hred_blk, vclass, r_bval, MachineOperand::Reg(v_bval));
    if work_ty == ElemTy::I32 {
        ctx.push(
            hred_blk,
            LoweredOp::Cast {
                dst: r_bval,
                src: r_bval,
                from: ElemTy::U64,
                to: ElemTy::I32,
                signed: true,
            },
            SelectedClass::Scalar64,
            crate::ir::MachineOp::Mov {
                dst: r_bval,
                src: MachineOperand::Reg(r_bval),
            },
        );
    }
    let r_new_idx = ctx.alloc_gpr()?;
    ctx.mov_op(hred_blk, vclass, r_new_idx, MachineOperand::Reg(v_bidx));
    if work_ty.bits() == 32 && idx_ty.bits() == 64 {
        let r_upd = ctx.alloc_gpr()?;
        let r_cond = ctx.alloc_gpr()?;
        ctx.mov_op(hred_blk, vclass, r_upd, MachineOperand::Reg(v_upd));
        ctx.cmp(
            hred_blk,
            SelectedClass::Scalar32,
            CmpKind::Ne,
            r_cond,
            r_upd,
            MachineOperand::Imm(0),
            ElemTy::U32,
            false,
        );
        ctx.select(hred_blk, r_bidx, r_cond, r_new_idx, r_bidx, idx_ty);
        ctx.free_gpr(r_upd);
        ctx.free_gpr(r_cond);
    } else {
        ctx.mov_rr(hred_blk, r_bidx, r_new_idx);
        if idx_ty == ElemTy::I32 {
            ctx.push(
                hred_blk,
                LoweredOp::Cast {
                    dst: r_bidx,
                    src: r_bidx,
                    from: ElemTy::U64,
                    to: ElemTy::I32,
                    signed: true,
                },
                SelectedClass::Scalar64,
                crate::ir::MachineOp::Mov {
                    dst: r_bidx,
                    src: MachineOperand::Reg(r_bidx),
                },
            );
        }
    }
    ctx.free_gpr(r_new_idx);

    let mut sc_inv = BTreeMap::new();
    let mut sc_memo = BTreeMap::new();
    let r_cand = emit_scalar_map_dag(
        &mut ctx,
        func,
        &plan.loc,
        tail_blk,
        cand_val,
        r_i,
        map,
        &mut sc_inv,
        &mut sc_memo,
        &empty_delayed,
    )?;
    let r_cond = ctx.alloc_gpr()?;
    ctx.cmp(
        tail_blk,
        SelectedClass::Scalar64,
        cmp_kind,
        r_cond,
        r_cand,
        MachineOperand::Reg(r_bval),
        work_ty,
        false,
    );
    ctx.select(tail_blk, r_bval, r_cond, r_cand, r_bval, work_ty);
    ctx.select(tail_blk, r_bidx, r_cond, r_i, r_bidx, idx_ty);
    ctx.free_gpr(r_cond);
    for r in sc_inv.into_values().chain(sc_memo.into_values()) {
        ctx.free_gpr(r);
    }

    if work_ty.bits() == 32 && idx_ty.bits() == 64 {
        ctx.emit_steps(
            pre_blk,
            &[CmpBr(
                CmpKind::Ugt,
                r_lim,
                MachineOperand::Imm(0xFFFF_FFFF),
                tail_hdr_blk,
            )],
        );
    }
    emit_counted_loop_edges(
        &mut ctx,
        pre_blk,
        vec_blk,
        tail_hdr_blk,
        tail_blk,
        exit_blk,
        r_i,
        r_lim,
        r_vec_end,
        0,
        width,
    );
    ctx.free_gpr(r_i);
    ctx.free_gpr(r_lim);
    ctx.free_gpr(r_vec_end);

    finish_plan(
        ctx,
        func,
        &plan.loc,
        map,
        profile,
        vclass,
        exit_blk,
        &[(val_slot, r_bval), (idx_slot, r_bidx)],
        &guard_state,
    )
}
