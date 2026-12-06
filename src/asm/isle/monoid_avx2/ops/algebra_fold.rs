//! Branchless AVX2 lowering for `FusedMapFold`, `PopcountBitmap`, and `TwoAccFold`
//! (including coupled Adler-32).

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, PhysReg, RegMap,
};

use crate::monoid::{MONOID_VEC_WIDTH_32, resolve_to_root};

use super::super::consts::{MASK_0F_I64, OPC_VPSADBW, POPCNT_LUT_HI, POPCNT_LUT_LO};
use super::super::types::{LowerCtx, ThetaLoc};
use super::algebra_classify::{AdlerSpec, AlgebraFoldOp, VecAlgebraPlan};
use super::algebra_dag::{
    assoc_identity, can_vec_dag, emit_pack_128_consts, emit_pre_invariants, emit_scalar_map_dag,
    emit_vec_assoc_op, emit_vec_hreduce_assoc, emit_vec_map_dag, emit_vec_pshufb,
    emit_vec_vpunpck_or_psadbw, eval_root_results, fold_op_to_alu, maybe_release_scalar_params,
    work_class_for,
};
use super::ctx::CtxStep::*;
use super::guard_epilogue::{OuterGuardState, finalize_with_guards};
use super::tail::{materialize_init_acc, materialize_loop_bound};
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};

fn choose_fold_work_ty(
    func: &Function,
    loc: &ThetaLoc,
    roots: &[crate::ir::NodeId],
    elem_ty: ElemTy,
    acc_ty: ElemTy,
    allow_narrow_ops: bool,
    forbidden: &[crate::ir::NodeId],
    delayed: &BTreeMap<crate::ir::NodeId, (u8, ElemTy)>,
) -> Option<(ElemTy, SelectedClass, i64)> {
    let candidates: &[ElemTy] = if !allow_narrow_ops && acc_ty.bytes() > elem_ty.bytes() {
        &[acc_ty]
    } else if elem_ty.bytes() == 1 {
        &[elem_ty, ElemTy::U16, ElemTy::I16]
    } else {
        &[elem_ty, acc_ty]
    };
    for &wt in candidates {
        if let Some((vc, w)) = work_class_for(wt)
            && roots
                .iter()
                .all(|&r| can_vec_dag(func, loc.theta_body, r, wt, forbidden, delayed))
        {
            return Some((wt, vc, w));
        }
    }
    None
}

fn init_vec_acc(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    work_ty: ElemTy,
    op: AlgebraFoldOp,
    v_acc: PhysReg,
) {
    let lanes = vclass.lanes();
    ctx.bcast(
        blk,
        vclass,
        v_acc,
        MachineOperand::Imm(assoc_identity(op, work_ty)),
        work_ty,
        lanes,
    );
}

pub(super) fn make_mono_view(
    plan: &VecAlgebraPlan,
    op: super::super::types::MonoidFoldOp,
    elem_bits: u8,
    acc_bits: u8,
) -> super::super::types::MonoidLoopPlan {
    super::super::types::MonoidLoopPlan {
        kind: super::super::types::MonoidVecKind::AssocFold {
            op,
            elem_bits,
            acc_bits,
            high_bit_only: false,
        },
        loc: plan.loc.clone(),
        theta_body: plan.loc.theta_body,
        vec_width_bytes: MONOID_VEC_WIDTH_32,
        branchless_inner: true,
        iv_slot: plan.iv.iv_slot,
        tb_i: plan.iv.tb_i,
        init_iv: plan.iv.init_val,
        iv_stride: 1,
        signed_cmp: plan.iv.signed_cmp,
        bound_nodes: plan.iv.bound_nodes.clone(),
        dbm_bound_certified: true,
        slice_args: plan.slice_args.clone(),
        acc_slot: None,
        init_acc: None,
        init_acc_const: None,
        target_node: None,
        mask_node: None,
        early_flag: None,
        epilogue_op: super::super::types::MonoidEpilogueOp::Identity,
    }
}
pub(super) fn build_loop_blocks(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
) -> Option<(OuterGuardState, usize, usize, usize, usize, usize, usize)> {
    let (root_id, body_id) = (func.root_region, loc.theta_body);
    let guard_state = OuterGuardState::emit_entry_guards(ctx, func, loc, map)?;
    let pre_blk = guard_state.loop_pre_blk;
    let vec_blk = ctx.new_block(body_id, true, true);
    let hred_blk = ctx.new_block(root_id, false, false);
    let tail_hdr_blk = ctx.new_block(root_id, false, false);
    let tail_blk = ctx.new_block(body_id, true, true);
    let exit_blk = ctx.new_block(root_id, false, false);
    Some((
        guard_state,
        pre_blk,
        vec_blk,
        hred_blk,
        tail_hdr_blk,
        tail_blk,
        exit_blk,
    ))
}

pub(super) fn emit_counted_loop_edges(
    ctx: &mut LowerCtx,
    pre_blk: usize,
    vec_blk: usize,
    tail_hdr_blk: usize,
    tail_blk: usize,
    exit_blk: usize,
    r_i: PhysReg,
    r_lim: PhysReg,
    r_vec_end: PhysReg,
    init_iv: i64,
    width: i64,
) {
    let sc = SelectedClass::Scalar64;
    super::tail::emit_vec_precheck(
        ctx,
        pre_blk,
        r_i,
        r_lim,
        r_vec_end,
        init_iv,
        width,
        tail_hdr_blk,
    );
    ctx.emit_steps(
        vec_blk,
        &[
            Alu(
                sc,
                AluKind::Add,
                r_i,
                r_i,
                MachineOperand::Imm(width),
                ElemTy::U64,
            ),
            CmpBr(CmpKind::Ule, r_i, MachineOperand::Reg(r_vec_end), vec_blk),
        ],
    );
    ctx.emit_steps(
        tail_hdr_blk,
        &[CmpBr(
            CmpKind::Uge,
            r_i,
            MachineOperand::Reg(r_lim),
            exit_blk,
        )],
    );
    ctx.emit_steps(
        tail_blk,
        &[
            Alu(
                sc,
                AluKind::Add,
                r_i,
                r_i,
                MachineOperand::Imm(1),
                ElemTy::U64,
            ),
            CmpBr(CmpKind::Ult, r_i, MachineOperand::Reg(r_lim), tail_blk),
        ],
    );
}

pub(super) fn materialize_slot_acc(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    slot: usize,
    pre_blk: usize,
    map: &RegMap,
    cache: &mut BTreeMap<crate::ir::NodeId, PhysReg>,
) -> Option<PhysReg> {
    let init_nid = resolve_to_root(func, loc, loc.theta_inputs[slot])?;
    materialize_init_acc(ctx, func, Some(init_nid), pre_blk, map, cache)
}

pub(super) fn finish_plan(
    mut ctx: LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
    profile: ArchProfile,
    vclass: SelectedClass,
    exit_blk: usize,
    slot_regs: &[(usize, PhysReg)],
    guard_state: &OuterGuardState,
) -> Option<LoweredFunction> {
    let (end_blk, ret_regs) = eval_root_results(
        &mut ctx,
        func,
        loc,
        exit_blk,
        map,
        slot_regs,
        &guard_state.aliases,
    )?;
    finalize_with_guards(
        ctx,
        func,
        loc,
        map,
        profile,
        vclass,
        end_blk,
        ret_regs,
        Some(guard_state),
    )
}

pub(super) fn lower_fused_map_fold(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &VecAlgebraPlan,
    op: AlgebraFoldOp,
    elem_ty: ElemTy,
    acc_ty: ElemTy,
    acc_slot: usize,
    rhs: crate::ir::NodeId,
) -> Option<LoweredFunction> {
    if op == AlgebraFoldOp::Add
        && elem_ty == ElemTy::U8
        && acc_ty.is_int()
        && acc_ty.bytes() >= 2
        && let Some(lowered) = super::u8_lane_sum::lower_u8_lane_sum_psadbw(
            func, map, profile, plan, acc_ty, acc_slot, rhs,
        )
    {
        return Some(lowered);
    }
    let tb_acc = func.regions[plan.loc.theta_body].arguments[acc_slot];
    let allow_narrow = !matches!(op, AlgebraFoldOp::Add | AlgebraFoldOp::Mul);
    let (work_ty, vclass, width) = choose_fold_work_ty(
        func,
        &plan.loc,
        &[rhs],
        elem_ty,
        acc_ty,
        allow_narrow,
        &[tb_acc],
        &plan.delayed_arg_bufs,
    )?;

    let mut ctx = LowerCtx::new(func, map);
    let (mut guard_state, pre_blk, vec_blk, hred_blk, tail_hdr_blk, tail_blk, exit_blk) =
        build_loop_blocks(&mut ctx, func, &plan.loc, map)?;

    let mono_view = make_mono_view(
        plan,
        super::super::types::MonoidFoldOp::Add,
        elem_ty.bits(),
        acc_ty.bits(),
    );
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
        &plan.delayed_arg_bufs,
    )?;
    maybe_release_scalar_params(
        &mut ctx,
        func,
        &plan.loc,
        map,
        &[rhs],
        &[acc_slot],
        &plan.delayed_arg_bufs,
    );

    let start_iv = if !plan.delayed_arg_bufs.is_empty() {
        plan.iv.init_val - 1
    } else {
        plan.iv.init_val
    };
    let (r_i, r_vec_end, r_tmp) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    ctx.mov_imm(pre_blk, r_i, start_iv);
    let (v_acc, v_t0, v_t1, v_t2) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    init_vec_acc(&mut ctx, pre_blk, vclass, work_ty, op, v_acc);

    let mut memo = BTreeMap::new();
    let v_rhs = emit_vec_map_dag(
        &mut ctx,
        func,
        plan.loc.theta_body,
        vec_blk,
        rhs,
        r_i,
        vclass,
        work_ty,
        &inv_vecs,
        &mut memo,
        v_t2,
        &plan.delayed_arg_bufs,
    )?;
    emit_vec_assoc_op(
        &mut ctx, vec_blk, vclass, work_ty, op, v_acc, v_acc, v_rhs, v_t2,
    );

    emit_vec_hreduce_assoc(
        &mut ctx, hred_blk, vclass, work_ty, acc_ty, op, r_acc, v_acc, v_t0, v_t1, v_t2, r_tmp,
    )?;
    ctx.free_gpr(r_tmp);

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
        &plan.delayed_arg_bufs,
    )?;
    let fold_ak = fold_op_to_alu(op)?;
    ctx.alu(
        tail_blk,
        SelectedClass::Scalar64,
        fold_ak,
        r_acc,
        r_acc,
        MachineOperand::Reg(r_val),
        acc_ty,
    );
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
        start_iv,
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

pub(super) fn lower_popcount_bitmap(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &VecAlgebraPlan,
    elem_ty: ElemTy,
    acc_ty: ElemTy,
    acc_slot: usize,
    inner: crate::ir::NodeId,
) -> Option<LoweredFunction> {
    let tb_acc = func.regions[plan.loc.theta_body].arguments[acc_slot];
    let (vclass, width) = work_class_for(elem_ty)?;
    let empty_delayed = BTreeMap::new();
    if !can_vec_dag(
        func,
        plan.loc.theta_body,
        inner,
        elem_ty,
        &[tb_acc],
        &empty_delayed,
    ) {
        return None;
    }
    let mut ctx = LowerCtx::new(func, map);
    let (mut guard_state, pre_blk, vec_blk, hred_blk, tail_hdr_blk, tail_blk, exit_blk) =
        build_loop_blocks(&mut ctx, func, &plan.loc, map)?;

    let mono_view = make_mono_view(
        plan,
        super::super::types::MonoidFoldOp::Popcnt,
        elem_ty.bits(),
        acc_ty.bits(),
    );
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
        &[inner],
        vclass,
        elem_ty,
        &empty_delayed,
    )?;
    maybe_release_scalar_params(
        &mut ctx,
        func,
        &plan.loc,
        map,
        &[inner],
        &[acc_slot],
        &empty_delayed,
    );

    let (r_i, r_vec_end, r_tmp) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    ctx.mov_imm(pre_blk, r_i, 0);
    let (v_0f, v_zero, v_lut, v_acc) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    let (v_t0, v_t1, v_t2) = (ctx.alloc_vec()?, ctx.alloc_vec()?, ctx.alloc_vec()?);
    let (vi64, vu8, vi16) = (
        SelectedClass::VecI64x4,
        SelectedClass::VecU8x32,
        SelectedClass::VecI16x16,
    );
    ctx.bcast_seq(
        pre_blk,
        vi64,
        ElemTy::I64,
        4,
        &[
            (v_0f, MachineOperand::Imm(MASK_0F_I64)),
            (v_zero, MachineOperand::Imm(0)),
            (v_acc, MachineOperand::Imm(0)),
        ],
    );
    emit_pack_128_consts(&mut ctx, pre_blk, v_lut, v_t0, POPCNT_LUT_LO, POPCNT_LUT_HI);

    let mut memo = BTreeMap::new();
    let v_in = emit_vec_map_dag(
        &mut ctx,
        func,
        plan.loc.theta_body,
        vec_blk,
        inner,
        r_i,
        vclass,
        elem_ty,
        &inv_vecs,
        &mut memo,
        v_t2,
        &empty_delayed,
    )?;
    ctx.alu(
        vec_blk,
        vi16,
        AluKind::Ushr,
        v_t2,
        v_in,
        MachineOperand::Imm(4),
        ElemTy::U16,
    );
    ctx.alu(
        vec_blk,
        vu8,
        AluKind::And,
        v_t1,
        v_in,
        MachineOperand::Reg(v_0f),
        ElemTy::U8,
    );
    ctx.alu(
        vec_blk,
        vu8,
        AluKind::And,
        v_t2,
        v_t2,
        MachineOperand::Reg(v_0f),
        ElemTy::U8,
    );
    emit_vec_pshufb(&mut ctx, vec_blk, vu8, v_t1, v_lut, v_t1);
    emit_vec_pshufb(&mut ctx, vec_blk, vu8, v_t2, v_lut, v_t2);
    ctx.alu(
        vec_blk,
        vu8,
        AluKind::Add,
        v_t1,
        v_t1,
        MachineOperand::Reg(v_t2),
        ElemTy::U8,
    );
    emit_vec_vpunpck_or_psadbw(
        &mut ctx,
        vec_blk,
        vi64,
        OPC_VPSADBW,
        v_t1,
        v_t1,
        v_zero,
        ElemTy::U8,
        ElemTy::U64,
    );
    ctx.alu(
        vec_blk,
        vi64,
        AluKind::Add,
        v_acc,
        v_acc,
        MachineOperand::Reg(v_t1),
        ElemTy::U64,
    );

    ctx.emit_steps(
        hred_blk,
        &[HReduce(vi64, r_tmp, v_acc, v_t0, v_t1, ElemTy::U64)],
    );
    ctx.alu(
        hred_blk,
        SelectedClass::Scalar64,
        AluKind::Add,
        r_acc,
        r_acc,
        MachineOperand::Reg(r_tmp),
        acc_ty,
    );

    let mut sc_inv = BTreeMap::new();
    let mut sc_memo = BTreeMap::new();
    let r_in = emit_scalar_map_dag(
        &mut ctx,
        func,
        &plan.loc,
        tail_blk,
        inner,
        r_i,
        map,
        &mut sc_inv,
        &mut sc_memo,
        &empty_delayed,
    )?;
    let r_pc = ctx.alloc_gpr()?;
    ctx.emit_steps(tail_blk, &[Unary(UnaryKind::Popcnt, r_pc, r_in, elem_ty)]);
    ctx.alu(
        tail_blk,
        SelectedClass::Scalar64,
        AluKind::Add,
        r_acc,
        r_acc,
        MachineOperand::Reg(r_pc),
        acc_ty,
    );
    ctx.free_gpr(r_pc);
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
    ctx.free_gpr(r_tmp);
    finish_plan(
        ctx,
        func,
        &plan.loc,
        map,
        profile,
        vi64,
        exit_blk,
        &[(acc_slot, r_acc)],
        &guard_state,
    )
}

pub(super) fn lower_two_acc_fold(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &VecAlgebraPlan,
    op1: AlgebraFoldOp,
    op2: AlgebraFoldOp,
    elem_ty: ElemTy,
    acc1_ty: ElemTy,
    acc2_ty: ElemTy,
    slot1: usize,
    slot2: usize,
    rhs1: crate::ir::NodeId,
    rhs2: crate::ir::NodeId,
    adler: Option<AdlerSpec>,
) -> Option<LoweredFunction> {
    let breg = &func.regions[plan.loc.theta_body];
    let forbidden = [breg.arguments[slot1], breg.arguments[slot2]];
    let is_adler = adler.is_some();
    if is_adler && acc1_ty.bytes() != acc2_ty.bytes() {
        return None;
    }
    let work_acc_ty = if acc1_ty.bytes() >= acc2_ty.bytes() {
        acc1_ty
    } else {
        acc2_ty
    };
    let allow_narrow = !is_adler
        && !matches!(op1, AlgebraFoldOp::Add | AlgebraFoldOp::Mul)
        && !matches!(op2, AlgebraFoldOp::Add | AlgebraFoldOp::Mul);
    let roots: Vec<_> = if is_adler {
        vec![rhs1]
    } else {
        vec![rhs1, rhs2]
    };
    let empty_delayed = BTreeMap::new();
    let (work_ty, vclass, width) = choose_fold_work_ty(
        func,
        &plan.loc,
        &roots,
        elem_ty,
        work_acc_ty,
        allow_narrow,
        &forbidden,
        &empty_delayed,
    )?;

    let mut ctx = LowerCtx::new(func, map);
    let (mut guard_state, pre_blk, vec_blk, hred_blk, tail_hdr_blk, tail_blk, exit_blk) =
        build_loop_blocks(&mut ctx, func, &plan.loc, map)?;

    let mono_view = make_mono_view(
        plan,
        super::super::types::MonoidFoldOp::Add,
        elem_ty.bits(),
        acc1_ty.bits(),
    );
    let r_lim = materialize_loop_bound(
        &mut ctx,
        func,
        &mono_view,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    let r_acc1 = materialize_slot_acc(
        &mut ctx,
        func,
        &plan.loc,
        slot1,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    let r_acc2 = materialize_slot_acc(
        &mut ctx,
        func,
        &plan.loc,
        slot2,
        pre_blk,
        map,
        &mut guard_state.cache,
    )?;
    guard_state.release_pre_cache(&mut ctx, &[r_lim, r_acc1, r_acc2]);
    let inv_vecs = emit_pre_invariants(
        &mut ctx,
        func,
        &plan.loc,
        pre_blk,
        map,
        &roots,
        vclass,
        work_ty,
        &empty_delayed,
    )?;
    maybe_release_scalar_params(
        &mut ctx,
        func,
        &plan.loc,
        map,
        &roots,
        &[slot1, slot2],
        &empty_delayed,
    );

    let (r_i, r_vec_end, r_tmp) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    ctx.mov_imm(pre_blk, r_i, 0);
    let (v_acc1, v_acc2, v_t0, v_t1, v_t2) = (
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
        ctx.alloc_vec()?,
    );
    init_vec_acc(&mut ctx, pre_blk, vclass, work_ty, op1, v_acc1);
    init_vec_acc(&mut ctx, pre_blk, vclass, work_ty, op2, v_acc2);

    let mut memo = BTreeMap::new();
    let v_r1 = emit_vec_map_dag(
        &mut ctx,
        func,
        plan.loc.theta_body,
        vec_blk,
        rhs1,
        r_i,
        vclass,
        work_ty,
        &inv_vecs,
        &mut memo,
        v_t2,
        &empty_delayed,
    )?;
    if let Some(ad) = adler {
        ctx.alu(
            vec_blk,
            vclass,
            AluKind::Add,
            v_acc2,
            v_acc2,
            MachineOperand::Reg(v_acc1),
            work_ty,
        );
        ctx.alu(
            vec_blk,
            vclass,
            AluKind::Add,
            v_acc1,
            v_acc1,
            MachineOperand::Reg(v_r1),
            work_ty,
        );
        emit_adler_hreduce(
            &mut ctx, hred_blk, vclass, work_ty, acc1_ty, acc2_ty, r_i, r_acc1, r_acc2, v_acc1,
            v_acc2, v_t0, v_t1, v_t2, width, ad,
        )?;
    } else {
        let v_r2 = emit_vec_map_dag(
            &mut ctx,
            func,
            plan.loc.theta_body,
            vec_blk,
            rhs2,
            r_i,
            vclass,
            work_ty,
            &inv_vecs,
            &mut memo,
            v_t2,
            &empty_delayed,
        )?;
        emit_vec_assoc_op(
            &mut ctx, vec_blk, vclass, work_ty, op1, v_acc1, v_acc1, v_r1, v_t2,
        );
        emit_vec_assoc_op(
            &mut ctx, vec_blk, vclass, work_ty, op2, v_acc2, v_acc2, v_r2, v_t2,
        );
        emit_vec_hreduce_assoc(
            &mut ctx, hred_blk, vclass, work_ty, acc1_ty, op1, r_acc1, v_acc1, v_t0, v_t1, v_t2,
            r_tmp,
        )?;
        emit_vec_hreduce_assoc(
            &mut ctx, hred_blk, vclass, work_ty, acc2_ty, op2, r_acc2, v_acc2, v_t0, v_t1, v_t2,
            r_tmp,
        )?;
    }

    let mut sc_inv = BTreeMap::new();
    let mut sc_memo = BTreeMap::new();
    let r_v1 = emit_scalar_map_dag(
        &mut ctx,
        func,
        &plan.loc,
        tail_blk,
        rhs1,
        r_i,
        map,
        &mut sc_inv,
        &mut sc_memo,
        &empty_delayed,
    )?;
    if let Some(ad) = adler {
        let sc = SelectedClass::Scalar64;
        let r_prev = ctx.alloc_gpr()?;
        ctx.mov_rr(tail_blk, r_prev, r_acc1);
        ctx.alu(
            tail_blk,
            sc,
            AluKind::Add,
            r_acc1,
            r_acc1,
            MachineOperand::Reg(r_v1),
            acc1_ty,
        );
        if ad.k_next1 != 0 {
            let r_term = ctx.alloc_gpr()?;
            ctx.alu(
                tail_blk,
                sc,
                AluKind::Mul,
                r_term,
                r_acc1,
                MachineOperand::Imm(ad.k_next1),
                acc2_ty,
            );
            ctx.alu(
                tail_blk,
                sc,
                AluKind::Add,
                r_acc2,
                r_acc2,
                MachineOperand::Reg(r_term),
                acc2_ty,
            );
            ctx.free_gpr(r_term);
        }
        if ad.k_tb1 != 0 {
            let r_term = ctx.alloc_gpr()?;
            ctx.alu(
                tail_blk,
                sc,
                AluKind::Mul,
                r_term,
                r_prev,
                MachineOperand::Imm(ad.k_tb1),
                acc2_ty,
            );
            ctx.alu(
                tail_blk,
                sc,
                AluKind::Add,
                r_acc2,
                r_acc2,
                MachineOperand::Reg(r_term),
                acc2_ty,
            );
            ctx.free_gpr(r_term);
        }
        if ad.c_off != 0 {
            ctx.alu(
                tail_blk,
                sc,
                AluKind::Add,
                r_acc2,
                r_acc2,
                MachineOperand::Imm(ad.c_off),
                acc2_ty,
            );
        }
        ctx.free_gpr(r_prev);
    } else {
        let r_v2 = emit_scalar_map_dag(
            &mut ctx,
            func,
            &plan.loc,
            tail_blk,
            rhs2,
            r_i,
            map,
            &mut sc_inv,
            &mut sc_memo,
            &empty_delayed,
        )?;
        let ak1 = fold_op_to_alu(op1)?;
        let ak2 = fold_op_to_alu(op2)?;
        ctx.alu(
            tail_blk,
            SelectedClass::Scalar64,
            ak1,
            r_acc1,
            r_acc1,
            MachineOperand::Reg(r_v1),
            acc1_ty,
        );
        ctx.alu(
            tail_blk,
            SelectedClass::Scalar64,
            ak2,
            r_acc2,
            r_acc2,
            MachineOperand::Reg(r_v2),
            acc2_ty,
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
    ctx.free_gpr(r_tmp);
    finish_plan(
        ctx,
        func,
        &plan.loc,
        map,
        profile,
        vclass,
        exit_blk,
        &[(slot1, r_acc1), (slot2, r_acc2)],
        &guard_state,
    )
}

fn emit_adler_hreduce(
    ctx: &mut LowerCtx,
    blk: usize,
    vclass: SelectedClass,
    work_ty: ElemTy,
    acc1_ty: ElemTy,
    acc2_ty: ElemTy,
    r_i: PhysReg,
    r_acc1: PhysReg,
    r_acc2: PhysReg,
    v_s1: PhysReg,
    v_s2: PhysReg,
    v_t0: PhysReg,
    v_t1: PhysReg,
    v_w: PhysReg,
    width: i64,
    ad: AdlerSpec,
) -> Option<()> {
    let sc = SelectedClass::Scalar64;
    let (r_sum1, r_sum2, r_sumw) = (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);
    let k = ad.k_next1 + ad.k_tb1;
    let w_fn = |j: i64| k * (width - 1 - j) + ad.k_next1;
    if vclass == SelectedClass::VecI32x8 {
        let lo0 = (w_fn(0) & 0xFFFF_FFFF) | ((w_fn(1) & 0xFFFF_FFFF) << 32);
        let hi0 = (w_fn(2) & 0xFFFF_FFFF) | ((w_fn(3) & 0xFFFF_FFFF) << 32);
        let lo1 = (w_fn(4) & 0xFFFF_FFFF) | ((w_fn(5) & 0xFFFF_FFFF) << 32);
        let hi1 = (w_fn(6) & 0xFFFF_FFFF) | ((w_fn(7) & 0xFFFF_FFFF) << 32);
        emit_pack_128_consts(ctx, blk, v_w, v_t0, lo0, hi0);
        emit_pack_128_consts(ctx, blk, v_t1, v_t0, lo1, hi1);
        super::algebra_dag::emit_vec_shuffle_tag(ctx, blk, vclass, 0xC0, 1, v_w, v_w, v_t1);
    } else if vclass == SelectedClass::VecI64x4 {
        emit_pack_128_consts(ctx, blk, v_w, v_t0, w_fn(0), w_fn(1));
        emit_pack_128_consts(ctx, blk, v_t1, v_t0, w_fn(2), w_fn(3));
        super::algebra_dag::emit_vec_shuffle_tag(ctx, blk, vclass, 0xC0, 1, v_w, v_w, v_t1);
    } else {
        return None;
    }
    ctx.alu(
        blk,
        vclass,
        AluKind::Mul,
        v_w,
        v_w,
        MachineOperand::Reg(v_s1),
        work_ty,
    );
    ctx.emit_steps(
        blk,
        &[
            HReduce(vclass, r_sum1, v_s1, v_t0, v_t1, work_ty),
            HReduce(vclass, r_sum2, v_s2, v_t0, v_t1, work_ty),
            HReduce(vclass, r_sumw, v_w, v_t0, v_t1, work_ty),
        ],
    );
    let r_base = ctx.alloc_gpr()?;
    ctx.mov_rr(blk, r_base, r_acc1);
    ctx.alu_seq(
        blk,
        sc,
        acc2_ty,
        &[
            (AluKind::Mul, r_base, r_base, MachineOperand::Imm(k)),
            (AluKind::Add, r_base, r_base, MachineOperand::Imm(ad.c_off)),
            (AluKind::Mul, r_base, r_base, MachineOperand::Reg(r_i)),
            (AluKind::Mul, r_sum2, r_sum2, MachineOperand::Imm(k * width)),
            (AluKind::Add, r_acc2, r_acc2, MachineOperand::Reg(r_base)),
            (AluKind::Add, r_acc2, r_acc2, MachineOperand::Reg(r_sum2)),
            (AluKind::Add, r_acc2, r_acc2, MachineOperand::Reg(r_sumw)),
        ],
    );
    ctx.alu(
        blk,
        sc,
        AluKind::Add,
        r_acc1,
        r_acc1,
        MachineOperand::Reg(r_sum1),
        acc1_ty,
    );
    ctx.free_gpr(r_base);
    ctx.free_gpr(r_sum1);
    ctx.free_gpr(r_sum2);
    ctx.free_gpr(r_sumw);
    Some(())
}

pub(super) fn has_zero_ext_bitand_zero(
    func: &Function,
    nz: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
    zero_ext_nodes: &std::collections::BTreeSet<NodeId>,
) -> Option<(NodeId, NodeId)> {
    use super::write_once_latch_expr::resolve_alias_node;
    let nz_cur = resolve_alias_node(nz, aliases);
    let crate::ir::Op::BitAnd(ba, bb) = func.nodes[nz_cur].op else {
        return None;
    };
    let bits = func.nodes[nz_cur].ty.bits();
    if bits > 64 {
        return None;
    }
    let ok = bits == 64
        || super::tail::is_zero_ext_u64_in(func, ba, aliases, bits as u8, 4, zero_ext_nodes)
        || super::tail::is_zero_ext_u64_in(func, bb, aliases, bits as u8, 4, zero_ext_nodes);
    ok.then_some((ba, bb))
}

pub(super) fn eval_static_bool(
    func: &Function,
    plan: &crate::opt::monoid_vec::WriteOnceLatchPlan,
    tb_latch: NodeId,
    peel_i_mode: u8,
    nid: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<bool> {
    use super::write_once_latch_expr::resolve_alias_node;
    use crate::ir::Op;
    let cur = resolve_alias_node(nid, aliases);
    let node = func.nodes.get(cur)?;
    match node.op {
        Op::ConstInt(c) if node.ty == ElemTy::Bool => Some(c != 0),
        Op::BitNot(inner) if node.ty == ElemTy::Bool => {
            eval_static_bool(func, plan, tb_latch, peel_i_mode, inner, aliases).map(|b| !b)
        }
        Op::BitAnd(a, b) if node.ty == ElemTy::Bool => match (
            eval_static_bool(func, plan, tb_latch, peel_i_mode, a, aliases),
            eval_static_bool(func, plan, tb_latch, peel_i_mode, b, aliases),
        ) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        },
        Op::BitOr(a, b) if node.ty == ElemTy::Bool => match (
            eval_static_bool(func, plan, tb_latch, peel_i_mode, a, aliases),
            eval_static_bool(func, plan, tb_latch, peel_i_mode, b, aliases),
        ) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
        Op::Cmp(ck @ (CmpKind::Eq | CmpKind::Ne), l, r) => {
            let rl = resolve_alias_node(l, aliases);
            let rr = resolve_alias_node(r, aliases);
            if (rl == tb_latch && is_sentinel_ref(func, plan, rr, aliases))
                || (rr == tb_latch && is_sentinel_ref(func, plan, rl, aliases))
            {
                return Some(ck == CmpKind::Eq);
            }
            eval_peel_cmp(func, plan, peel_i_mode, ck, rl, rr, aliases)
        }
        Op::Cmp(ck, l, r) if peel_i_mode != 0 => {
            let rl = resolve_alias_node(l, aliases);
            let rr = resolve_alias_node(r, aliases);
            eval_peel_cmp(func, plan, peel_i_mode, ck, rl, rr, aliases)
        }
        _ => None,
    }
}
fn is_sentinel_ref(
    func: &Function,
    plan: &crate::opt::monoid_vec::WriteOnceLatchPlan,
    nid: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> bool {
    use super::write_once_latch_expr::resolve_alias_node;
    use crate::ir::Op;
    use crate::monoid::const_i64;
    let cur = resolve_alias_node(nid, aliases);
    if cur == plan.init_latch {
        return true;
    }
    if let (Some(a), Some(b)) = (const_i64(func, cur), const_i64(func, plan.init_latch))
        && a == b
    {
        return true;
    }
    let breg = &func.regions[plan.theta_body];
    if let Op::RegionArg { region, index } = func.nodes[cur].op
        && region == plan.theta_body
        && breg.results.get(index + 1).copied() == Some(cur)
        && let Some(&inp) = plan.loc.theta_inputs.get(index)
        && let Some(root_inp) = resolve_to_root(func, &plan.loc, inp)
    {
        return root_inp == plan.init_latch;
    }
    false
}

pub(super) fn eval_peel_cmp(
    func: &Function,
    plan: &crate::opt::monoid_vec::WriteOnceLatchPlan,
    peel_i_mode: u8,
    ck: crate::ir::CmpKind,
    rl: NodeId,
    rr: NodeId,
    aliases: &std::collections::BTreeMap<NodeId, NodeId>,
) -> Option<bool> {
    use super::write_once_latch_expr::resolve_const;
    use crate::ir::CmpKind;
    if peel_i_mode == 0 {
        return None;
    }
    let eff_ck = if rl == plan.tb_i && resolve_const(func, rr, aliases) == Some(0) {
        ck
    } else if rr == plan.tb_i && resolve_const(func, rl, aliases) == Some(0) {
        match ck {
            CmpKind::Lt => CmpKind::Gt,
            CmpKind::Le => CmpKind::Ge,
            CmpKind::Gt => CmpKind::Lt,
            CmpKind::Ge => CmpKind::Le,
            CmpKind::Ult => CmpKind::Ugt,
            CmpKind::Ule => CmpKind::Uge,
            CmpKind::Ugt => CmpKind::Ult,
            CmpKind::Uge => CmpKind::Ule,
            other => other,
        }
    } else {
        return None;
    };
    if peel_i_mode == 1 {
        Some(matches!(
            eff_ck,
            CmpKind::Eq | CmpKind::Le | CmpKind::Ule | CmpKind::Ge | CmpKind::Uge
        ))
    } else {
        match eff_ck {
            CmpKind::Ugt | CmpKind::Ne | CmpKind::Uge => Some(true),
            CmpKind::Eq | CmpKind::Ult | CmpKind::Ule => Some(false),
            _ => None,
        }
    }
}
pub(super) fn should_peel_i0(
    func: &Function,
    plan: &crate::opt::monoid_vec::WriteOnceLatchPlan,
    aliases: &std::collections::BTreeMap<NodeId, NodeId>,
) -> bool {
    use super::write_once_latch_expr::{resolve_alias_node, resolve_const};
    use crate::ir::{CmpKind, Op};
    if plan.init_iv != 0 || plan.signed_cmp {
        return false;
    }
    func.regions[plan.theta_body].nodes.iter().any(|&nid| {
        if let Op::Gamma { pred, .. } = func.nodes[nid].op
            && let Op::Cmp(ck, l, r) = func.nodes[resolve_alias_node(pred, aliases)].op
        {
            let rl = resolve_alias_node(l, aliases);
            let rr = resolve_alias_node(r, aliases);
            matches!(
                ck,
                CmpKind::Ugt
                    | CmpKind::Ult
                    | CmpKind::Ule
                    | CmpKind::Uge
                    | CmpKind::Eq
                    | CmpKind::Ne
            ) && ((rl == plan.tb_i && resolve_const(func, rr, aliases) == Some(0))
                || (rr == plan.tb_i && resolve_const(func, rl, aliases) == Some(0)))
        } else {
            false
        }
    })
}

pub(super) fn collect_theta_live_param_gprs(
    func: &Function,
    plan: &crate::opt::monoid_vec::WriteOnceLatchPlan,
    map: &RegMap,
    aliases: &std::collections::BTreeMap<NodeId, NodeId>,
    keep: &mut Vec<PhysReg>,
) {
    let mut stack: Vec<NodeId> = plan.loc.theta_inputs.clone();
    let mut ops = Vec::new();
    for reg in &func.regions {
        if reg.id == plan.theta_body
            || matches!(reg.kind, crate::ir::RegionKind::GammaBranch { .. })
        {
            for &nid in &reg.nodes {
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                stack.extend(ops.iter().copied());
            }
            stack.extend(reg.results.iter().copied());
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    while let Some(nid) = stack.pop() {
        let cur = super::write_once_latch_expr::resolve_alias_node(nid, aliases);
        if !seen.insert(cur) {
            continue;
        }
        if let Some(node) = func.nodes.get(cur) {
            if let crate::ir::Op::RegionArg { region, .. } = node.op
                && region == func.root_region
                && let Some(&r) = map.assignments.get(&cur)
                && !keep.contains(&r)
            {
                keep.push(r);
            } else if let crate::ir::Op::SliceLen(b) = node.op
                && let Some(&r) = map.buf_len_regs.get(&b)
                && !keep.contains(&r)
            {
                keep.push(r);
            }
            ops.clear();
            node.op.operands(&mut ops);
            stack.extend(ops.iter().copied());
        }
    }
}
