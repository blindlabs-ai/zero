//! AVX2 lowering for 2-buffer and 1-slice two-offset byte mismatch/equality
//! scans (`vpcmpeqb + vpmovmskb + not + tzcnt`) with zero-overread bounds.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, PhysReg, RegMap,
};
use crate::monoid::const_eval_i64;
use crate::opt::monoid_vec::{BytePredKind, TwoBufByteScanPlan};

use super::ctx::CtxStep::{Load, Unary};
use super::guard_epilogue::{
    collect_used_theta_slots, eval_outer_and_root_results, live_scalar_param_gprs,
};
use super::tail::{EarlyScanPre, EarlyScanScaffold, materialize_init_acc};
use crate::asm::isle::{LoweredFunction, SelectedClass, UnaryKind};

use AluKind as A;
use CmpKind as C;
use ElemTy as E;
use MachineOperand::Reg;
use SelectedClass as S;

#[derive(Clone, Copy)]
enum ScanOffset {
    Direct(i32),
    Dynamic(PhysReg),
}

/// Evaluates an optional slice offset into a constant displacement or pre-release GPR.
fn eval_scan_offset(
    pre: &mut EarlyScanPre,
    func: &Function,
    buf: u8,
    off_opt: Option<NodeId>,
    map: &RegMap,
) -> Option<ScanOffset> {
    let Some(off_node) = off_opt else {
        return Some(ScanOffset::Direct(0));
    };
    if let Some(c) = const_eval_i64(func, off_node)
        && c >= 0
        && c <= i64::from(i32::MAX)
        && func
            .bufs
            .get(usize::from(buf))
            .is_some_and(|d| d.static_len.is_none_or(|sl| (c as usize) + 32 <= sl))
    {
        return Some(ScanOffset::Direct(c as i32));
    }

    let r_off = pre.ctx.eval_expr_in_env(
        func,
        off_node,
        pre.pre_blk,
        map,
        &mut pre.gs.cache,
        &pre.gs.aliases,
        None,
    )?;
    Some(ScanOffset::Dynamic(r_off))
}

/// Resolves `(idx_reg, disp, dyn_step_reg)` after `r_i` is allocated without mutating `buf_regs`.
fn materialize_load_addr(
    sc: &mut EarlyScanScaffold,
    off: ScanOffset,
) -> Option<(PhysReg, i32, Option<PhysReg>)> {
    match off {
        ScanOffset::Direct(disp) => Some((sc.r_i, disp, None)),
        ScanOffset::Dynamic(r_off) => {
            let r_idx = sc.ctx.alloc_gpr()?;
            sc.ctx.alu_r(
                sc.pre_blk,
                S::Scalar64,
                A::Add,
                [r_idx, r_off, sc.r_i],
                E::U64,
            );
            Some((r_idx, 0, Some(r_idx)))
        }
    }
}

/// Lowers a certified [`TwoBufByteScanPlan`] to `vpcmpeqb + vpmovmskb + [not] + tzcnt`.
pub(super) fn lower_twobuf_byte_scan(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &TwoBufByteScanPlan,
) -> Option<LoweredFunction> {
    let BytePredKind::TwoBufMismatch {
        exit_on_eq,
        buf_a,
        buf_b,
        off_a,
        off_b,
    } = plan.pred
    else {
        return None;
    };
    let ety = plan.elem_ty;

    let mut pre = EarlyScanPre::new(
        func,
        map,
        &plan.loc,
        plan.theta_body,
        &plan.bound_nodes,
        plan.signed_cmp,
    )?;

    let r_init_acc = if plan.acc_slot.is_some() {
        Some(materialize_init_acc(
            &mut pre.ctx,
            func,
            plan.init_acc,
            pre.pre_blk,
            map,
            &mut pre.gs.cache,
        )?)
    } else {
        None
    };

    let off_res_a = eval_scan_offset(&mut pre, func, buf_a, off_a, map)?;
    let off_res_b = eval_scan_offset(&mut pre, func, buf_b, off_b, map)?;

    let mut keep = Vec::with_capacity(4);
    keep.push(pre.r_lim);
    if let Some(ra) = r_init_acc {
        keep.push(ra);
    }
    if let ScanOffset::Dynamic(r_off) = off_res_a {
        keep.push(r_off);
    }
    if let ScanOffset::Dynamic(r_off) = off_res_b {
        keep.push(r_off);
    }
    let mut sc = pre.release_and_alloc(func, &plan.loc, map, &keep, plan.init_iv)?;

    let (idx_a, disp_a, dyn_a) = materialize_load_addr(&mut sc, off_res_a)?;
    let (idx_b, disp_b, dyn_b) = materialize_load_addr(&mut sc, off_res_b)?;
    if matches!(off_res_a, ScanOffset::Dynamic(_)) || matches!(off_res_b, ScanOffset::Dynamic(_)) {
        sc.ctx
            .release_scalar_params_except(&live_scalar_param_gprs(func, &plan.loc, map));
        for off in [off_res_a, off_res_b] {
            if let ScanOffset::Dynamic(r_off) = off
                && r_off != sc.r_lim
                && Some(r_off) != r_init_acc
                && !sc.gs.fail_cache_gprs.contains(&r_off)
            {
                sc.ctx.free_gpr(r_off);
            }
        }
    }

    let (va, vb, vcmp) = (
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
        sc.ctx.alloc_vec()?,
    );
    sc.ctx.emit_steps(
        sc.vec_blk,
        &[
            Load(S::VecU8x32, va, buf_a, Some(idx_a), disp_a, ety, 32),
            Load(S::VecU8x32, vb, buf_b, Some(idx_b), disp_b, ety, 32),
        ],
    );
    sc.ctx.cmp(
        sc.vec_blk,
        S::VecU8x32,
        C::Eq,
        vcmp,
        va,
        Reg(vb),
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
        &[
            Load(S::Scalar64, sc.r_mask, buf_a, Some(idx_a), disp_a, ety, 1),
            Load(S::Scalar64, sc.r_b, buf_b, Some(idx_b), disp_b, ety, 1),
        ],
    );
    sc.ctx.cbr_r(
        sc.tail_blk,
        if exit_on_eq { C::Eq } else { C::Ne },
        sc.r_mask,
        sc.r_b,
        sc.hit_exit,
    );

    let mut extra_step_regs = Vec::with_capacity(2);
    if let Some(da) = dyn_a {
        extra_step_regs.push(da);
    }
    if let Some(db) = dyn_b {
        extra_step_regs.push(db);
    }
    sc.emit_scan_cfg_edges(plan.init_iv, &extra_step_regs);
    for r_dyn in extra_step_regs {
        sc.ctx.free_gpr(r_dyn);
    }
    sc.ctx.free_gpr(sc.r_lim);

    let used_slots = collect_used_theta_slots(func, &plan.loc);
    let flag_slot = plan.early_flag.and_then(|ef| ef.flag_slot);

    let mut hit_slots = Vec::new();
    if let Some(acc) = plan.acc_slot
        && used_slots.contains(&acc)
    {
        hit_slots.push((acc, sc.r_i));
    }
    if used_slots.contains(&plan.iv_slot) {
        if plan.iv_step_on_early {
            let r_hit_iv = sc.ctx.alloc_gpr()?;
            sc.ctx.alu_i(
                sc.hit_exit,
                S::Scalar64,
                A::Add,
                [r_hit_iv, sc.r_i],
                1,
                E::U64,
            );
            hit_slots.push((plan.iv_slot, r_hit_iv));
        } else {
            hit_slots.push((plan.iv_slot, sc.r_i));
        }
    }
    if let Some(fs) = flag_slot
        && used_slots.contains(&fs)
    {
        let r_flag = sc.ctx.alloc_gpr()?;
        sc.ctx.mov_imm(sc.hit_exit, r_flag, 0);
        hit_slots.push((fs, r_flag));
    }
    let (hit_end, hit_rets) = eval_outer_and_root_results(
        &mut sc.ctx,
        func,
        &plan.loc,
        sc.hit_exit,
        map,
        &hit_slots,
        &sc.gs.aliases,
    )?;

    let mut clean_slots = Vec::new();
    if let Some(acc) = plan.acc_slot
        && used_slots.contains(&acc)
    {
        clean_slots.push((acc, r_init_acc?));
    }
    if used_slots.contains(&plan.iv_slot) {
        clean_slots.push((plan.iv_slot, sc.r_i));
    }
    if let Some(fs) = flag_slot
        && used_slots.contains(&fs)
    {
        let r_flag = sc.ctx.alloc_gpr()?;
        sc.ctx.mov_imm(sc.clean_exit, r_flag, 1);
        clean_slots.push((fs, r_flag));
    }
    let (clean_end, clean_rets) = eval_outer_and_root_results(
        &mut sc.ctx,
        func,
        &plan.loc,
        sc.clean_exit,
        map,
        &clean_slots,
        &sc.gs.aliases,
    )?;

    sc.ctx.free_gpr(sc.r_i);
    if let Some(ra) = r_init_acc {
        sc.ctx.free_gpr(ra);
    }

    sc.finalize_dual_exit(
        func, &plan.loc, map, profile, clean_end, clean_rets, hit_end, hit_rets,
    )
}
