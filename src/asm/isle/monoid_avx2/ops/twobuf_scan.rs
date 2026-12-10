//! AVX2 lowering for 2-buffer and 1-slice two-offset byte mismatch/equality
//! scans (`vpcmpeqb + vpmovmskb + not + tzcnt`) with zero-overread bounds.

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, PhysReg, RegMap,
};
use crate::monoid::const_eval_i64;
use crate::monoid::types::TwoBufByteTransform;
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

#[derive(Clone, Copy)]
enum XformTarget {
    Vec {
        vt: PhysReg,
        v_9a: PhysReg,
        v_20: PhysReg,
        v_3f: Option<PhysReg>,
        v_1f: Option<PhysReg>,
    },
    Scalar {
        r_sub: PhysReg,
        r_cond: PhysReg,
    },
}

fn emit_byte_xform(
    ctx: &mut super::super::types::LowerCtx,
    blk: usize,
    reg: PhysReg,
    xform: TwoBufByteTransform,
    target: XformTarget,
) {
    let (lo, fold_op, use_v3f) = match xform {
        TwoBufByteTransform::Identity => return,
        TwoBufByteTransform::AsciiLower => (i64::from(b'A'), A::Or, true),
        TwoBufByteTransform::AsciiUpper => (i64::from(b'a'), A::Xor, false),
    };
    match target {
        XformTarget::Vec {
            vt,
            v_9a,
            v_20,
            v_3f,
            v_1f,
        } => {
            let v_off = if use_v3f {
                v_3f.expect("v_3f")
            } else {
                v_1f.expect("v_1f")
            };
            ctx.alu_r(blk, S::VecU8x32, A::Add, [vt, reg, v_off], E::U8);
            ctx.cmp(blk, S::VecU8x32, C::Gt, vt, v_9a, Reg(vt), E::U8, true);
            ctx.alu_r(blk, S::VecU8x32, A::And, [vt, vt, v_20], E::U8);
            ctx.alu_r(blk, S::VecU8x32, fold_op, [reg, reg, vt], E::U8);
        }
        XformTarget::Scalar { r_sub, r_cond } => {
            ctx.alu_i(blk, S::Scalar64, A::Sub, [r_sub, reg], lo, E::U64);
            ctx.cmp(
                blk,
                S::Scalar64,
                C::Ule,
                r_cond,
                r_sub,
                MachineOperand::Imm(25),
                E::U64,
                false,
            );
            ctx.alu_i(blk, S::Scalar64, fold_op, [r_sub, reg], 0x20, E::U64);
            ctx.select(blk, reg, r_cond, r_sub, reg, E::U64);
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
        xform_a,
        xform_b,
    } = plan.pred
    else {
        return None;
    };
    let has_xform =
        xform_a != TwoBufByteTransform::Identity || xform_b != TwoBufByteTransform::Identity;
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
    if has_xform {
        let vec_entry = sc.insert_vec_entry_block(func.root_region, plan.theta_body);
        let v_9a = sc.ctx.alloc_vec()?;
        let v_20 = sc.ctx.alloc_vec()?;
        sc.ctx.bcast_seq(
            vec_entry,
            S::VecU8x32,
            E::U8,
            32,
            &[
                (v_9a, MachineOperand::Imm(0x9A)),
                (v_20, MachineOperand::Imm(0x20)),
            ],
        );
        let v_3f = if xform_a == TwoBufByteTransform::AsciiLower
            || xform_b == TwoBufByteTransform::AsciiLower
        {
            let v = sc.ctx.alloc_vec()?;
            sc.ctx.bcast(
                vec_entry,
                S::VecU8x32,
                v,
                MachineOperand::Imm(0x3F),
                E::U8,
                32,
            );
            Some(v)
        } else {
            None
        };
        let v_1f = if xform_a == TwoBufByteTransform::AsciiUpper
            || xform_b == TwoBufByteTransform::AsciiUpper
        {
            let v = sc.ctx.alloc_vec()?;
            sc.ctx.bcast(
                vec_entry,
                S::VecU8x32,
                v,
                MachineOperand::Imm(0x1F),
                E::U8,
                32,
            );
            Some(v)
        } else {
            None
        };
        sc.ctx.emit_steps(
            sc.vec_blk,
            &[
                Load(S::VecU8x32, va, buf_a, Some(idx_a), disp_a, ety, 32),
                Load(S::VecU8x32, vb, buf_b, Some(idx_b), disp_b, ety, 32),
            ],
        );
        let vec_target = XformTarget::Vec {
            vt: vcmp,
            v_9a,
            v_20,
            v_3f,
            v_1f,
        };
        emit_byte_xform(&mut sc.ctx, sc.vec_blk, va, xform_a, vec_target);
        emit_byte_xform(&mut sc.ctx, sc.vec_blk, vb, xform_b, vec_target);
    } else {
        sc.ctx.emit_steps(
            sc.vec_blk,
            &[
                Load(S::VecU8x32, va, buf_a, Some(idx_a), disp_a, ety, 32),
                Load(S::VecU8x32, vb, buf_b, Some(idx_b), disp_b, ety, 32),
            ],
        );
    }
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
    let tail_scratch = if has_xform {
        if ety == E::I8 {
            sc.ctx.alu_i(
                sc.tail_blk,
                S::Scalar64,
                A::And,
                [sc.r_mask, sc.r_mask],
                0xFF,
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
        }
        let r_sub = sc.ctx.alloc_gpr()?;
        let r_cond = sc.ctx.alloc_gpr()?;
        let scalar_target = XformTarget::Scalar { r_sub, r_cond };
        emit_byte_xform(&mut sc.ctx, sc.tail_blk, sc.r_mask, xform_a, scalar_target);
        emit_byte_xform(&mut sc.ctx, sc.tail_blk, sc.r_b, xform_b, scalar_target);
        Some((r_sub, r_cond))
    } else {
        None
    };
    sc.ctx.cbr_r(
        sc.tail_blk,
        if exit_on_eq { C::Eq } else { C::Ne },
        sc.r_mask,
        sc.r_b,
        sc.hit_exit,
    );
    if let Some((r_sub, r_cond)) = tail_scratch {
        sc.ctx.free_gpr(r_sub);
        sc.ctx.free_gpr(r_cond);
    }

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
