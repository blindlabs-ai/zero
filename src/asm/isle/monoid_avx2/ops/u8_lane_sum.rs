//! `vpsadbw + vpaddq` AVX2 lowering for pure `U8 -> 0..=255` fused map-add folds.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op,
    PhysReg, RegMap, RegionId,
};

use crate::monoid::{const_i64, resolve_to_root};

use super::super::consts::OPC_VPSADBW;
use super::super::types::{LowerCtx, ThetaLoc};
use super::algebra_classify::VecAlgebraPlan;
use super::algebra_dag::{
    emit_scalar_map_dag, emit_vec_select, emit_vec_vpunpck_or_psadbw, maybe_release_scalar_params,
};
use super::algebra_fold::{
    emit_counted_loop_edges, finish_plan, make_mono_view, materialize_slot_acc,
};
use super::ctx::CtxStep::*;
use super::guard_epilogue::OuterGuardState;
use super::tail::{emit_vec_precheck, materialize_loop_bound};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass, UnaryKind};

#[derive(Clone, Copy)]
enum U8LaneInfo {
    Byte { lo: u8, hi: u8 },
    Mask,
}

fn analyze_u8_lane_dag(
    func: &Function,
    loc: &ThetaLoc,
    nid: NodeId,
    forbidden: &[NodeId],
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
    info: &mut BTreeMap<NodeId, U8LaneInfo>,
    byte_consts: &mut BTreeSet<u8>,
    scalar_invs: &mut BTreeSet<NodeId>,
) -> Option<U8LaneInfo> {
    if let Some(&cached) = info.get(&nid) {
        return Some(cached);
    }
    if forbidden.contains(&nid) {
        return None;
    }
    let node = func.nodes.get(nid)?;
    let body = loc.theta_body;
    let res = if node.region != body {
        if let Op::ConstInt(c) = node.op
            && (0..=255).contains(&c)
            && node.ty.is_int()
            && node.ty != ElemTy::Bool
        {
            byte_consts.insert(c as u8);
            U8LaneInfo::Byte {
                lo: c as u8,
                hi: c as u8,
            }
        } else if node.ty == ElemTy::U8 && resolve_to_root(func, loc, nid).is_some() {
            scalar_invs.insert(nid);
            U8LaneInfo::Byte { lo: 0, hi: 255 }
        } else {
            return None;
        }
    } else {
        match &node.op {
            Op::RegionArg { index, .. } => {
                if let Some(&(_buf, buf_ty)) = delayed.get(&nid) {
                    if buf_ty != ElemTy::U8 {
                        return None;
                    }
                    U8LaneInfo::Byte { lo: 0, hi: 255 }
                } else if func.regions[body].results[*index + 1] == nid
                    && node.ty == ElemTy::U8
                    && resolve_to_root(func, loc, nid).is_some()
                {
                    scalar_invs.insert(nid);
                    U8LaneInfo::Byte { lo: 0, hi: 255 }
                } else {
                    return None;
                }
            }
            Op::ConstInt(c)
                if (0..=255).contains(c) && node.ty.is_int() && node.ty != ElemTy::Bool =>
            {
                byte_consts.insert(*c as u8);
                U8LaneInfo::Byte {
                    lo: *c as u8,
                    hi: *c as u8,
                }
            }
            Op::Load { buf, .. } => {
                if func.bufs.get(usize::from(*buf))?.elem_ty != ElemTy::U8 {
                    return None;
                }
                U8LaneInfo::Byte { lo: 0, hi: 255 }
            }
            Op::Cast { val, to, .. } if to.is_int() => {
                match analyze_u8_lane_dag(
                    func,
                    loc,
                    *val,
                    forbidden,
                    delayed,
                    info,
                    byte_consts,
                    scalar_invs,
                )? {
                    U8LaneInfo::Mask => {
                        if *to == ElemTy::Bool {
                            U8LaneInfo::Mask
                        } else {
                            byte_consts.insert(1);
                            U8LaneInfo::Byte { lo: 0, hi: 1 }
                        }
                    }
                    U8LaneInfo::Byte { lo, hi } => {
                        if *to == ElemTy::Bool
                            || (*to == ElemTy::I8 && hi > 127)
                            || func.nodes[*val].ty == ElemTy::I8
                        {
                            return None;
                        }
                        U8LaneInfo::Byte { lo, hi }
                    }
                }
            }
            Op::Ushr(a, b) | Op::Shl(a, b) => {
                let sh = const_i64(func, *b)?;
                if !(0..8).contains(&sh) {
                    return None;
                }
                let U8LaneInfo::Byte { lo, hi } = analyze_u8_lane_dag(
                    func,
                    loc,
                    *a,
                    forbidden,
                    delayed,
                    info,
                    byte_consts,
                    scalar_invs,
                )?
                else {
                    return None;
                };
                if matches!(node.op, Op::Ushr(..)) {
                    if sh > 0 {
                        byte_consts.insert(0xFFu8 >> sh);
                    }
                    U8LaneInfo::Byte {
                        lo: lo >> sh,
                        hi: hi >> sh,
                    }
                } else {
                    if (u16::from(hi) << sh) > 255 {
                        return None;
                    }
                    if sh > 0 {
                        byte_consts.insert(0xFFu8 << sh);
                    }
                    U8LaneInfo::Byte {
                        lo: lo << sh,
                        hi: hi << sh,
                    }
                }
            }
            Op::BitAnd(a, b) => {
                let c_side = const_i64(func, *b)
                    .filter(|&c| c >= 0)
                    .map(|c| (*a, c))
                    .or_else(|| const_i64(func, *a).filter(|&c| c >= 0).map(|c| (*b, c)));
                if let Some((other, c)) = c_side {
                    let U8LaneInfo::Byte { hi, .. } = analyze_u8_lane_dag(
                        func,
                        loc,
                        other,
                        forbidden,
                        delayed,
                        info,
                        byte_consts,
                        scalar_invs,
                    )?
                    else {
                        return None;
                    };
                    let mask = (c & 0xFF) as u8;
                    byte_consts.insert(mask);
                    U8LaneInfo::Byte {
                        lo: 0,
                        hi: hi.min(mask),
                    }
                } else {
                    let (U8LaneInfo::Byte { hi: ha, .. }, U8LaneInfo::Byte { hi: hb, .. }) = (
                        analyze_u8_lane_dag(
                            func,
                            loc,
                            *a,
                            forbidden,
                            delayed,
                            info,
                            byte_consts,
                            scalar_invs,
                        )?,
                        analyze_u8_lane_dag(
                            func,
                            loc,
                            *b,
                            forbidden,
                            delayed,
                            info,
                            byte_consts,
                            scalar_invs,
                        )?,
                    ) else {
                        return None;
                    };
                    U8LaneInfo::Byte {
                        lo: 0,
                        hi: ha.min(hb),
                    }
                }
            }
            Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b) => {
                let (U8LaneInfo::Byte { lo: la, hi: ha }, U8LaneInfo::Byte { lo: lb, hi: hb }) = (
                    analyze_u8_lane_dag(
                        func,
                        loc,
                        *a,
                        forbidden,
                        delayed,
                        info,
                        byte_consts,
                        scalar_invs,
                    )?,
                    analyze_u8_lane_dag(
                        func,
                        loc,
                        *b,
                        forbidden,
                        delayed,
                        info,
                        byte_consts,
                        scalar_invs,
                    )?,
                ) else {
                    return None;
                };
                match &node.op {
                    Op::Add(..) => {
                        if u16::from(ha) + u16::from(hb) > 255 {
                            return None;
                        }
                        U8LaneInfo::Byte {
                            lo: la + lb,
                            hi: ha + hb,
                        }
                    }
                    Op::Sub(..) => {
                        if la < hb {
                            return None;
                        }
                        U8LaneInfo::Byte {
                            lo: la - hb,
                            hi: ha - lb,
                        }
                    }
                    Op::Min(..) => U8LaneInfo::Byte {
                        lo: la.min(lb),
                        hi: ha.min(hb),
                    },
                    Op::Max(..) => U8LaneInfo::Byte {
                        lo: la.max(lb),
                        hi: ha.max(hb),
                    },
                    _ => {
                        let m = ha | hb;
                        let hi = if m == 0 {
                            0
                        } else {
                            u8::MAX >> m.leading_zeros()
                        };
                        U8LaneInfo::Byte { lo: 0, hi }
                    }
                }
            }
            Op::Cmp(_, a, b) => {
                let (U8LaneInfo::Byte { .. }, U8LaneInfo::Byte { .. }) = (
                    analyze_u8_lane_dag(
                        func,
                        loc,
                        *a,
                        forbidden,
                        delayed,
                        info,
                        byte_consts,
                        scalar_invs,
                    )?,
                    analyze_u8_lane_dag(
                        func,
                        loc,
                        *b,
                        forbidden,
                        delayed,
                        info,
                        byte_consts,
                        scalar_invs,
                    )?,
                ) else {
                    return None;
                };
                U8LaneInfo::Mask
            }
            Op::Select { cond, t_val, f_val } => {
                let U8LaneInfo::Mask = analyze_u8_lane_dag(
                    func,
                    loc,
                    *cond,
                    forbidden,
                    delayed,
                    info,
                    byte_consts,
                    scalar_invs,
                )?
                else {
                    return None;
                };
                let (U8LaneInfo::Byte { lo: lt, hi: ht }, U8LaneInfo::Byte { lo: lf, hi: hf }) = (
                    analyze_u8_lane_dag(
                        func,
                        loc,
                        *t_val,
                        forbidden,
                        delayed,
                        info,
                        byte_consts,
                        scalar_invs,
                    )?,
                    analyze_u8_lane_dag(
                        func,
                        loc,
                        *f_val,
                        forbidden,
                        delayed,
                        info,
                        byte_consts,
                        scalar_invs,
                    )?,
                ) else {
                    return None;
                };
                U8LaneInfo::Byte {
                    lo: lt.min(lf),
                    hi: ht.max(hf),
                }
            }
            Op::BitNot(a) if node.ty == ElemTy::U8 => {
                let U8LaneInfo::Byte { lo, hi } = analyze_u8_lane_dag(
                    func,
                    loc,
                    *a,
                    forbidden,
                    delayed,
                    info,
                    byte_consts,
                    scalar_invs,
                )?
                else {
                    return None;
                };
                U8LaneInfo::Byte { lo: !hi, hi: !lo }
            }
            _ => return None,
        }
    };
    info.insert(nid, res);
    Some(res)
}

fn emit_u8_lane_dag(
    ctx: &mut LowerCtx,
    func: &Function,
    body: RegionId,
    blk: usize,
    nid: NodeId,
    r_i: PhysReg,
    disp_bytes: i32,
    byte_consts: &BTreeMap<u8, PhysReg>,
    inv_vecs: &BTreeMap<NodeId, PhysReg>,
    memo: &mut BTreeMap<NodeId, PhysReg>,
    delayed: &BTreeMap<NodeId, (u8, ElemTy)>,
) -> Option<PhysReg> {
    if let Some(&v) = memo.get(&nid) {
        return Some(v);
    }
    if let Some(&v) = inv_vecs.get(&nid) {
        return Some(v);
    }
    let vu8 = SelectedClass::VecU8x32;
    let node = func.nodes.get(nid)?;
    if let Some(c) = const_i64(func, nid)
        && (0..=255).contains(&c)
    {
        return byte_consts.get(&(c as u8)).copied();
    }
    if node.region != body {
        return None;
    }
    let res = match &node.op {
        Op::RegionArg { .. } => {
            let &(buf, _) = delayed.get(&nid)?;
            let dst = ctx.alloc_vec()?;
            ctx.emit_steps(
                blk,
                &[Load(vu8, dst, buf, Some(r_i), disp_bytes, ElemTy::U8, 32)],
            );
            dst
        }
        Op::Load { buf, .. } => {
            let dst = ctx.alloc_vec()?;
            ctx.emit_steps(
                blk,
                &[Load(vu8, dst, *buf, Some(r_i), disp_bytes, ElemTy::U8, 32)],
            );
            dst
        }
        Op::Cast { val, to, .. } => {
            let vs = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *val,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            if func.nodes[*val].ty == ElemTy::Bool && *to != ElemTy::Bool {
                let mask1 = *byte_consts.get(&1)?;
                let dst = ctx.alloc_vec()?;
                ctx.alu(
                    blk,
                    vu8,
                    AluKind::And,
                    dst,
                    vs,
                    MachineOperand::Reg(mask1),
                    ElemTy::U8,
                );
                dst
            } else {
                return Some(vs);
            }
        }
        Op::Ushr(a, b) | Op::Shl(a, b) => {
            let va = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *a,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let sh = const_i64(func, *b)?;
            if sh == 0 {
                return Some(va);
            }
            let (ak, mask_b) = if matches!(node.op, Op::Ushr(..)) {
                (AluKind::Ushr, 0xFFu8 >> sh)
            } else {
                (AluKind::Shl, 0xFFu8 << sh)
            };
            let v_mask = *byte_consts.get(&mask_b)?;
            let dst = ctx.alloc_vec()?;
            ctx.alu(
                blk,
                SelectedClass::VecI16x16,
                ak,
                dst,
                va,
                MachineOperand::Imm(sh),
                ElemTy::U16,
            );
            ctx.alu(
                blk,
                vu8,
                AluKind::And,
                dst,
                dst,
                MachineOperand::Reg(v_mask),
                ElemTy::U8,
            );
            dst
        }
        Op::BitAnd(a, b) => {
            let c_side = const_i64(func, *b)
                .filter(|&c| c >= 0)
                .map(|c| (*a, c))
                .or_else(|| const_i64(func, *a).filter(|&c| c >= 0).map(|c| (*b, c)));
            let (va, vb) = if let Some((other, c)) = c_side {
                let va = emit_u8_lane_dag(
                    ctx,
                    func,
                    body,
                    blk,
                    other,
                    r_i,
                    disp_bytes,
                    byte_consts,
                    inv_vecs,
                    memo,
                    delayed,
                )?;
                let vb = *byte_consts.get(&((c & 0xFF) as u8))?;
                (va, vb)
            } else {
                (
                    emit_u8_lane_dag(
                        ctx,
                        func,
                        body,
                        blk,
                        *a,
                        r_i,
                        disp_bytes,
                        byte_consts,
                        inv_vecs,
                        memo,
                        delayed,
                    )?,
                    emit_u8_lane_dag(
                        ctx,
                        func,
                        body,
                        blk,
                        *b,
                        r_i,
                        disp_bytes,
                        byte_consts,
                        inv_vecs,
                        memo,
                        delayed,
                    )?,
                )
            };
            let dst = ctx.alloc_vec()?;
            ctx.alu(
                blk,
                vu8,
                AluKind::And,
                dst,
                va,
                MachineOperand::Reg(vb),
                ElemTy::U8,
            );
            dst
        }
        Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Min(a, b)
        | Op::Max(a, b) => {
            let va = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *a,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let vb = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *b,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            let ak = match node.op {
                Op::BitOr(..) => AluKind::Or,
                Op::BitXor(..) => AluKind::Xor,
                Op::Add(..) => AluKind::Add,
                Op::Sub(..) => AluKind::Sub,
                Op::Min(..) => AluKind::Min,
                _ => AluKind::Max,
            };
            ctx.alu(blk, vu8, ak, dst, va, MachineOperand::Reg(vb), ElemTy::U8);
            dst
        }
        Op::BitNot(a) => {
            let va = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *a,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            let wop = MachineOp::Alu {
                kind: AluKind::Xor,
                dst,
                lhs: va,
                rhs: MachineOperand::Reg(va),
                width_bits: 8,
            };
            ctx.push(
                blk,
                LoweredOp::Unary {
                    op: UnaryKind::BitNot,
                    dst,
                    src: va,
                    elem_ty: ElemTy::U8,
                },
                vu8,
                wop,
            );
            dst
        }
        Op::Cmp(ck, a, b) => {
            let va = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *a,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let vb = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *b,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let eff_ck = match ck {
                CmpKind::Gt => CmpKind::Ugt,
                CmpKind::Lt => CmpKind::Ult,
                CmpKind::Le => CmpKind::Ule,
                CmpKind::Ge => CmpKind::Uge,
                other => *other,
            };
            let dst = ctx.alloc_vec()?;
            ctx.cmp(
                blk,
                vu8,
                eff_ck,
                dst,
                va,
                MachineOperand::Reg(vb),
                ElemTy::U8,
                true,
            );
            dst
        }
        Op::Select { cond, t_val, f_val } => {
            let vc = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *cond,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let vt = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *t_val,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let vf = emit_u8_lane_dag(
                ctx,
                func,
                body,
                blk,
                *f_val,
                r_i,
                disp_bytes,
                byte_consts,
                inv_vecs,
                memo,
                delayed,
            )?;
            let dst = ctx.alloc_vec()?;
            emit_vec_select(ctx, blk, vu8, dst, vc, vt, vf, ElemTy::U8);
            dst
        }
        _ => return None,
    };
    memo.insert(nid, res);
    Some(res)
}

pub(super) fn lower_u8_lane_sum_psadbw(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &VecAlgebraPlan,
    acc_ty: ElemTy,
    acc_slot: usize,
    rhs: NodeId,
) -> Option<LoweredFunction> {
    let tb_acc = func.regions[plan.loc.theta_body].arguments[acc_slot];
    let mut info = BTreeMap::new();
    let mut byte_const_vals = BTreeSet::new();
    let mut scalar_invs = BTreeSet::new();
    let U8LaneInfo::Byte { hi, .. } = analyze_u8_lane_dag(
        func,
        &plan.loc,
        rhs,
        &[tb_acc],
        &plan.delayed_arg_bufs,
        &mut info,
        &mut byte_const_vals,
        &mut scalar_invs,
    )?
    else {
        return None;
    };
    byte_const_vals.insert(0);
    let unroll_2x = hi <= 127;

    let mut ctx = LowerCtx::new(func, map);
    let (root_id, body_id) = (func.root_region, plan.loc.theta_body);
    let mut guard_state = OuterGuardState::emit_entry_guards(&mut ctx, func, &plan.loc, map)?;
    let pre_blk = guard_state.loop_pre_blk;
    let vec_blk = ctx.new_block(body_id, true, true);
    let vec32_hdr_blk = unroll_2x.then(|| ctx.new_block(root_id, false, false));
    let vec32_blk = unroll_2x.then(|| ctx.new_block(body_id, false, false));
    let hred_blk = ctx.new_block(root_id, false, false);
    let tail_hdr_blk = ctx.new_block(root_id, false, false);
    let tail_blk = ctx.new_block(body_id, true, true);
    let exit_blk = ctx.new_block(root_id, false, false);

    let mono_view = make_mono_view(
        plan,
        super::super::types::MonoidFoldOp::Add,
        ElemTy::U8.bits(),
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

    let (vi64, vu8, sc) = (
        SelectedClass::VecI64x4,
        SelectedClass::VecU8x32,
        SelectedClass::Scalar64,
    );
    let mut byte_consts = BTreeMap::new();
    let mut bcast_pairs = Vec::with_capacity(byte_const_vals.len() + 1);
    for b in byte_const_vals {
        let vr = ctx.alloc_vec()?;
        byte_consts.insert(b, vr);
        bcast_pairs.push((vr, MachineOperand::Imm(i64::from_le_bytes([b; 8]) as i64)));
    }
    let v_acc = ctx.alloc_vec()?;
    bcast_pairs.push((v_acc, MachineOperand::Imm(0)));
    ctx.bcast_seq(pre_blk, vi64, ElemTy::I64, 4, &bcast_pairs);

    let mut inv_vecs = BTreeMap::new();
    let mut root_cache = BTreeMap::new();
    for nid in scalar_invs {
        let root_nid = resolve_to_root(func, &plan.loc, nid)?;
        let r_gpr = ctx.eval_root_expr(func, root_nid, pre_blk, map, &mut root_cache)?;
        let vr = ctx.alloc_vec()?;
        ctx.bcast(pre_blk, vu8, vr, MachineOperand::Reg(r_gpr), ElemTy::U8, 32);
        inv_vecs.insert(nid, vr);
    }
    for r in root_cache.into_values() {
        ctx.free_gpr(r);
    }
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
    let v_zero = *byte_consts.get(&0)?;
    let saved_v = ctx.next_v;

    let emit_psadbw_acc = |ctx: &mut LowerCtx, blk: usize, v_val: PhysReg, dst_sad: PhysReg| {
        emit_vec_vpunpck_or_psadbw(
            ctx,
            blk,
            vi64,
            OPC_VPSADBW,
            dst_sad,
            v_val,
            v_zero,
            ElemTy::U8,
            ElemTy::U64,
        );
        ctx.alu(
            blk,
            vi64,
            AluKind::Add,
            v_acc,
            v_acc,
            MachineOperand::Reg(dst_sad),
            ElemTy::U64,
        );
    };

    if unroll_2x {
        let (v32_hdr, v32_b) = (vec32_hdr_blk?, vec32_blk?);
        emit_vec_precheck(
            &mut ctx, pre_blk, r_i, r_lim, r_vec_end, start_iv, 64, v32_hdr,
        );
        let mut memo0 = BTreeMap::new();
        let v_0 = emit_u8_lane_dag(
            &mut ctx,
            func,
            body_id,
            vec_blk,
            rhs,
            r_i,
            0,
            &byte_consts,
            &inv_vecs,
            &mut memo0,
            &plan.delayed_arg_bufs,
        )?;
        let mut memo1 = BTreeMap::new();
        let v_1 = emit_u8_lane_dag(
            &mut ctx,
            func,
            body_id,
            vec_blk,
            rhs,
            r_i,
            32,
            &byte_consts,
            &inv_vecs,
            &mut memo1,
            &plan.delayed_arg_bufs,
        )?;
        let v_sum = ctx.alloc_vec()?;
        ctx.alu(
            vec_blk,
            vu8,
            AluKind::Add,
            v_sum,
            v_0,
            MachineOperand::Reg(v_1),
            ElemTy::U8,
        );
        emit_psadbw_acc(&mut ctx, vec_blk, v_sum, v_sum);
        ctx.emit_steps(
            vec_blk,
            &[
                Alu(
                    sc,
                    AluKind::Add,
                    r_i,
                    r_i,
                    MachineOperand::Imm(64),
                    ElemTy::U64,
                ),
                CmpBr(CmpKind::Ule, r_i, MachineOperand::Reg(r_vec_end), vec_blk),
            ],
        );

        if start_iv != 0 {
            ctx.emit_steps(
                v32_hdr,
                &[CmpBr(
                    CmpKind::Ule,
                    r_lim,
                    MachineOperand::Reg(r_i),
                    hred_blk,
                )],
            );
        }
        ctx.emit_steps(
            v32_hdr,
            &[
                Alu(
                    sc,
                    AluKind::Sub,
                    r_tmp,
                    r_lim,
                    MachineOperand::Reg(r_i),
                    ElemTy::U64,
                ),
                CmpBr(CmpKind::Ult, r_tmp, MachineOperand::Imm(32), hred_blk),
            ],
        );
        ctx.next_v = saved_v;
        let mut memo32 = BTreeMap::new();
        let v_s = emit_u8_lane_dag(
            &mut ctx,
            func,
            body_id,
            v32_b,
            rhs,
            r_i,
            0,
            &byte_consts,
            &inv_vecs,
            &mut memo32,
            &plan.delayed_arg_bufs,
        )?;
        let v_sad = ctx.alloc_vec()?;
        emit_psadbw_acc(&mut ctx, v32_b, v_s, v_sad);
        ctx.alu(
            v32_b,
            sc,
            AluKind::Add,
            r_i,
            r_i,
            MachineOperand::Imm(32),
            ElemTy::U64,
        );
    } else {
        let mut memo = BTreeMap::new();
        let v_s = emit_u8_lane_dag(
            &mut ctx,
            func,
            body_id,
            vec_blk,
            rhs,
            r_i,
            0,
            &byte_consts,
            &inv_vecs,
            &mut memo,
            &plan.delayed_arg_bufs,
        )?;
        let v_sad = ctx.alloc_vec()?;
        emit_psadbw_acc(&mut ctx, vec_blk, v_s, v_sad);
    }

    ctx.next_v = saved_v;
    let (v_t0, v_t1) = (ctx.alloc_vec()?, ctx.alloc_vec()?);
    ctx.emit_steps(
        hred_blk,
        &[HReduce(vi64, r_tmp, v_acc, v_t0, v_t1, ElemTy::U64)],
    );
    ctx.alu(
        hred_blk,
        sc,
        AluKind::Add,
        r_acc,
        r_acc,
        MachineOperand::Reg(r_tmp),
        acc_ty,
    );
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
    ctx.alu(
        tail_blk,
        sc,
        AluKind::Add,
        r_acc,
        r_acc,
        MachineOperand::Reg(r_val),
        acc_ty,
    );
    for r in sc_inv.into_values().chain(sc_memo.into_values()) {
        ctx.free_gpr(r);
    }
    if unroll_2x {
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
    } else {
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
            32,
        );
    }
    ctx.free_gpr(r_i);
    ctx.free_gpr(r_lim);
    ctx.free_gpr(r_vec_end);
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
