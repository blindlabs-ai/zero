//! Declarative ISLE vector lane-group matcher (`match_vec_group`) driven by `isle::basis`.

use crate::ir::{AluKind, BufAccess, ElemTy, MachineOperand, NodeId, Op, PhysReg};

use super::basis::{
    clamp_shift_u8, collect_same_binary, collect_same_select, collect_same_unary,
    is_bool_zero_one_node, is_neg_pair, is_synth_vec_imm, try_extract_sub_sign_cmp, uniform_const,
};
use super::patterns::{LoweredInstr, LoweredOp, SelectedClass, UnaryKind, node_domain};
use super::simd::{SimdLowerEnv, VecBuildCtx, infer_expr_domain};
use super::simd_match_cmp::{match_vec_cmp, push_vec_cmp_mask, try_match_xor_blend};

const CLASS_ELEM_TYS: [(SelectedClass, ElemTy); 6] = [
    (SelectedClass::VecU8x32, ElemTy::U8),
    (SelectedClass::VecI16x16, ElemTy::I16),
    (SelectedClass::VecI32x8, ElemTy::I32),
    (SelectedClass::VecI64x4, ElemTy::I64),
    (SelectedClass::VecF32x16, ElemTy::F32),
    (SelectedClass::VecF64x4, ElemTy::F64),
];

pub(super) fn class_elem_ty(class: SelectedClass) -> Option<ElemTy> {
    CLASS_ELEM_TYS
        .iter()
        .find(|&&(c, _)| c == class)
        .map(|&(_, t)| t)
}

pub(super) fn push_vec_op(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    source_node: Option<NodeId>,
    build: impl FnOnce(PhysReg) -> LoweredOp,
) -> Option<PhysReg> {
    let dst = ctx.alloc_vec()?;
    ctx.emit(build(dst), class, source_node);
    Some(dst)
}

pub(super) fn push_broadcast_imm(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    vec_elem: ElemTy,
    lanes: u8,
    imm: i64,
    source_node: Option<NodeId>,
) -> Option<PhysReg> {
    if class != SelectedClass::VecF32x16
        && let Some(&cached) = ctx.hoisted_consts.get(&imm)
    {
        return Some(cached);
    }
    let dst = ctx.alloc_vec()?;
    let sn = if class != SelectedClass::VecF32x16 {
        None
    } else {
        source_node
    };
    let op = LoweredOp::Broadcast {
        dst,
        src: MachineOperand::Imm(imm),
        elem_ty: vec_elem,
        lanes,
    };
    ctx.emit(op, class, sn);
    if class != SelectedClass::VecF32x16 {
        ctx.hoisted_consts.insert(imm, dst);
    }
    Some(dst)
}

fn get_or_synth_ones(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    vec_elem: ElemTy,
    seed: PhysReg,
) -> Option<PhysReg> {
    if let Some(&cached) = ctx.hoisted_consts.get(&-1) {
        return Some(cached);
    }
    let r_ones = ctx.alloc_vec()?;
    let op = LoweredOp::Cmp {
        kind: crate::ir::CmpKind::Eq,
        dst: r_ones,
        lhs: seed,
        rhs: MachineOperand::Reg(seed),
        elem_ty: vec_elem,
        mask_only: true,
    };
    ctx.emit(op, class, None);
    ctx.hoisted_consts.insert(-1, r_ones);
    Some(r_ones)
}

fn get_or_synth_vec_imm(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    vec_elem: ElemTy,
    lanes: u8,
    seed: PhysReg,
    imm: i64,
) -> Option<PhysReg> {
    if let Some(&cached) = ctx.hoisted_consts.get(&imm) {
        return Some(cached);
    }
    let bits = class.lane_bits();
    let lane_mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let uval = (imm as u64) & lane_mask;
    if uval == 0 {
        return push_broadcast_imm(ctx, class, vec_elem, lanes, 0, None);
    }
    if uval == lane_mask {
        return get_or_synth_ones(ctx, class, vec_elem, seed);
    }
    if class == SelectedClass::VecU8x32 {
        return None;
    }
    let inv = (!uval) & lane_mask;
    let reg = if (uval & uval.wrapping_add(1)) == 0 {
        let w = uval.trailing_ones() as u8;
        let r_ones = get_or_synth_ones(ctx, class, vec_elem, seed)?;
        push_vec_alu(
            ctx,
            class,
            vec_elem,
            AluKind::Ushr,
            r_ones,
            MachineOperand::Imm(i64::from(bits - w)),
            None,
        )?
    } else if inv != 0 && (inv & inv.wrapping_add(1)) == 0 {
        let k = inv.trailing_ones() as u8;
        let r_ones = get_or_synth_ones(ctx, class, vec_elem, seed)?;
        push_vec_alu(
            ctx,
            class,
            vec_elem,
            AluKind::Shl,
            r_ones,
            MachineOperand::Imm(i64::from(k)),
            None,
        )?
    } else if uval.is_power_of_two() {
        let k = uval.trailing_zeros() as u8;
        if k == 0 {
            let r_ones = get_or_synth_ones(ctx, class, vec_elem, seed)?;
            push_vec_alu(
                ctx,
                class,
                vec_elem,
                AluKind::Ushr,
                r_ones,
                MachineOperand::Imm(i64::from(bits - 1)),
                None,
            )?
        } else {
            let r_mask =
                get_or_synth_vec_imm(ctx, class, vec_elem, lanes, seed, (uval - 1) as i64)?;
            let r_ones = get_or_synth_ones(ctx, class, vec_elem, seed)?;
            push_vec_alu(
                ctx,
                class,
                vec_elem,
                AluKind::Sub,
                r_mask,
                MachineOperand::Reg(r_ones),
                None,
            )?
        }
    } else {
        return None;
    };
    ctx.hoisted_consts.insert(imm, reg);
    Some(reg)
}

pub(super) fn push_vec_alu(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    vec_elem: ElemTy,
    kind: AluKind,
    lhs: PhysReg,
    rhs: MachineOperand,
    source_node: Option<NodeId>,
) -> Option<PhysReg> {
    let dst = ctx.alloc_vec()?;
    ctx.instrs.push(LoweredInstr::alu(
        class,
        kind,
        dst,
        lhs,
        rhs,
        vec_elem,
        class.lane_bits(),
        source_node,
    ));
    Some(dst)
}

/// Lowers a homogeneous SIMD lane group using the declarative `VEC_BASIS_RULES` primitives.
pub(super) fn match_vec_group(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    ids: &[NodeId],
    class: SelectedClass,
    lane_base: usize,
    want_mask: bool,
) -> Option<PhysReg> {
    let (func, safety, map) = (env.func, env.safety, env.map);
    if let Some((_, _, r)) = ctx
        .memo
        .iter()
        .find(|(m, wm, _)| m.as_slice() == ids && *wm == want_mask)
    {
        return Some(*r);
    }
    let vec_elem = class_elem_ty(class)?;
    let lanes = ids.len() as u8;
    let first = &func.nodes[ids[0]];

    let reg = match &first.op {
        Op::RegionArg { .. } if ids.iter().all(|&id| id == ids[0]) => {
            let sr = *map.assignments.get(&ids[0])?;
            let dst = ctx.alloc_vec()?;
            let op = LoweredOp::Broadcast {
                dst,
                src: MachineOperand::Reg(sr),
                elem_ty: vec_elem,
                lanes,
            };
            ctx.emit(op, class, None);
            dst
        }
        Op::ConstInt(c) if ids.iter().all(|&id| func.nodes[id].op == Op::ConstInt(*c)) => {
            push_broadcast_imm(ctx, class, vec_elem, lanes, *c, Some(ids[0]))?
        }
        Op::Load { buf, idx, mem } => {
            let target = VecTarget {
                class,
                vec_elem,
                lane_base,
                want_mask,
            };
            match_vec_load(env, ctx, ids, target, *buf, *idx, *mem)?
        }
        Op::Add(..)
        | Op::Sub(..)
        | Op::Mul(..)
        | Op::BitAnd(..)
        | Op::BitOr(..)
        | Op::BitXor(..)
        | Op::Shl(..)
        | Op::Shr(..)
        | Op::Ushr(..)
        | Op::Min(..)
        | Op::Max(..) => {
            if matches!(first.op, Op::Sub(..))
                && !matches!(class, SelectedClass::VecF32x16)
                && let Some(bool_ids) = super::simd_ntt::match_bool_sub_zero(func, safety, ids)
            {
                let r = match_vec_group(env, ctx, &bool_ids, class, lane_base, true)?;
                ctx.memo.push((ids.to_vec(), want_mask, r));
                return Some(r);
            }
            if matches!(first.op, Op::Shl(..))
                && !matches!(class, SelectedClass::VecF32x16)
                && let Some((AluKind::Shl, lhs_ids, rhs_ids)) = collect_same_binary(func, ids)
                && let Some(sh) = uniform_const(func, &rhs_ids)
                && lhs_ids
                    .iter()
                    .all(|&id| is_bool_zero_one_node(func, safety, id))
            {
                let bits = class.lane_bits();
                let k = clamp_shift_u8(sh, bits);
                if k > 0 && k < bits {
                    let cm = match_vec_group(env, ctx, &lhs_ids, class, lane_base, true)?;
                    let pow_val = (1u64 << k) as i64;
                    let is_x86 = matches!(
                        env.map.profile,
                        crate::ir::ArchProfile::X86_64Avx2 | crate::ir::ArchProfile::X86_64Avx512
                    );
                    let r = if let Some(&pow_reg) = ctx.hoisted_consts.get(&pow_val) {
                        push_vec_alu(
                            ctx,
                            class,
                            vec_elem,
                            AluKind::And,
                            cm,
                            MachineOperand::Reg(pow_reg),
                            Some(ids[0]),
                        )?
                    } else if is_x86
                        && bits >= 16
                        && let Some(pow_reg) =
                            get_or_synth_vec_imm(ctx, class, vec_elem, lanes, cm, pow_val)
                    {
                        push_vec_alu(
                            ctx,
                            class,
                            vec_elem,
                            AluKind::And,
                            cm,
                            MachineOperand::Reg(pow_reg),
                            Some(ids[0]),
                        )?
                    } else if bits >= 16 {
                        let one = if is_x86 {
                            let zero = push_broadcast_imm(ctx, class, vec_elem, lanes, 0, None)?;
                            push_vec_alu(
                                ctx,
                                class,
                                vec_elem,
                                AluKind::Sub,
                                zero,
                                MachineOperand::Reg(cm),
                                None,
                            )?
                        } else {
                            push_vec_alu(
                                ctx,
                                class,
                                vec_elem,
                                AluKind::Ushr,
                                cm,
                                MachineOperand::Imm(i64::from(bits - 1)),
                                None,
                            )?
                        };
                        push_vec_alu(
                            ctx,
                            class,
                            vec_elem,
                            AluKind::Shl,
                            one,
                            MachineOperand::Imm(i64::from(k)),
                            Some(ids[0]),
                        )?
                    } else {
                        let mask_val = 1i64 << k;
                        let rhs_op = if is_x86 && is_synth_vec_imm(class, mask_val) {
                            MachineOperand::Imm(mask_val)
                        } else {
                            MachineOperand::Reg(push_broadcast_imm(
                                ctx, class, vec_elem, lanes, mask_val, None,
                            )?)
                        };
                        push_vec_alu(ctx, class, vec_elem, AluKind::And, cm, rhs_op, Some(ids[0]))?
                    };
                    ctx.memo.push((ids.to_vec(), want_mask, r));
                    return Some(r);
                }
            }
            let r = match_vec_binary(env, ctx, ids, class, vec_elem, lane_base)?;
            ctx.memo.push((ids.to_vec(), want_mask, r));
            return Some(r);
        }
        Op::Abs(..) => {
            let srcs = collect_same_unary(func, ids)?;
            let va = match_vec_group(env, ctx, &srcs, class, lane_base, false)?;
            let dst = ctx.alloc_vec()?;
            let op = LoweredOp::Unary {
                op: UnaryKind::Abs,
                dst,
                src: va,
                elem_ty: vec_elem,
            };
            ctx.emit(op, class, Some(ids[0]));
            dst
        }
        Op::Neg(..) => {
            if !matches!(class, SelectedClass::VecF32x16)
                && let Some(bool_ids) = super::simd_ntt::match_bool_sub_zero(func, safety, ids)
            {
                let r = match_vec_group(env, ctx, &bool_ids, class, lane_base, true)?;
                ctx.memo.push((ids.to_vec(), want_mask, r));
                return Some(r);
            }
            let srcs = collect_same_unary(func, ids)?;
            let va = match_vec_group(env, ctx, &srcs, class, lane_base, false)?;
            let dst = ctx.alloc_vec()?;
            let op = LoweredOp::Unary {
                op: UnaryKind::Neg,
                dst,
                src: va,
                elem_ty: vec_elem,
            };
            ctx.emit(op, class, Some(ids[0]));
            dst
        }
        Op::Cmp(ck, ..) => {
            let target = VecTarget {
                class,
                vec_elem,
                lane_base,
                want_mask,
            };
            match_vec_cmp(env, ctx, ids, target, *ck)?
        }
        Op::Select { .. } => {
            if let Some(r) =
                super::simd_ntt::try_match_i64_mod_select(env, ctx, ids, class, lane_base)
            {
                ctx.memo.push((ids.to_vec(), want_mask, r));
                return Some(r);
            }
            let (conds, ts, fs) = collect_same_select(func, ids)?;
            let cond_is_mask = conds.iter().all(|&c| {
                let d = node_domain(func, safety, func.root_region, c);
                matches!(func.nodes[c].op, Op::Cmp(..))
                    || (!d.is_empty() && d.lo >= -1 && d.hi <= 0)
            });
            let vc = match_vec_group(env, ctx, &conds, class, lane_base, cond_is_mask)?;
            if cond_is_mask && !matches!(class, SelectedClass::VecF32x16) {
                if uniform_const(func, &fs) == Some(0) {
                    if want_mask && uniform_const(func, &ts) == Some(1) {
                        ctx.memo.push((ids.to_vec(), want_mask, vc));
                        return Some(vc);
                    }
                    if !(matches!(vec_elem, ElemTy::U8 | ElemTy::I8)
                        && uniform_const(func, &ts) == Some(1))
                    {
                        let vt = match_vec_group(env, ctx, &ts, class, lane_base, false)?;
                        let res = push_vec_alu(
                            ctx,
                            class,
                            vec_elem,
                            AluKind::And,
                            vc,
                            MachineOperand::Reg(vt),
                            Some(ids[0]),
                        )?;
                        ctx.memo.push((ids.to_vec(), want_mask, res));
                        return Some(res);
                    }
                }
                if let Some((ak @ (AluKind::Or | AluKind::Xor), a_ids, b_ids)) =
                    collect_same_binary(func, &ts)
                {
                    let k_ids = if a_ids == fs {
                        Some(b_ids)
                    } else if b_ids == fs {
                        Some(a_ids)
                    } else {
                        None
                    };
                    if let Some(k_ids) = k_ids {
                        let vx = match_vec_group(env, ctx, &fs, class, lane_base, false)?;
                        let vk = match_vec_group(env, ctx, &k_ids, class, lane_base, false)?;
                        let masked = push_vec_alu(
                            ctx,
                            class,
                            vec_elem,
                            AluKind::And,
                            vc,
                            MachineOperand::Reg(vk),
                            None,
                        )?;
                        let res = push_vec_alu(
                            ctx,
                            class,
                            vec_elem,
                            ak,
                            vx,
                            MachineOperand::Reg(masked),
                            Some(ids[0]),
                        )?;
                        ctx.memo.push((ids.to_vec(), want_mask, res));
                        return Some(res);
                    }
                }
            }
            let vt = match_vec_group(env, ctx, &ts, class, lane_base, false)?;
            let vf = match_vec_group(env, ctx, &fs, class, lane_base, false)?;
            let dst = ctx.alloc_vec()?;
            let op = LoweredOp::Select {
                dst,
                cond: vc,
                t_val: vt,
                f_val: vf,
                elem_ty: vec_elem,
                cond_is_mask,
            };
            ctx.emit(op, class, Some(ids[0]));
            dst
        }
        Op::Cast { to, .. } => {
            let mut srcs = Vec::with_capacity(ids.len());
            for &id in ids {
                let Op::Cast { val, to: oto, .. } = func.nodes[id].op else {
                    return None;
                };
                if oto != *to {
                    return None;
                }
                srcs.push(val);
            }
            let pass_mask =
                want_mask && srcs.iter().all(|&s| is_bool_zero_one_node(func, safety, s));
            let r = match_vec_group(env, ctx, &srcs, class, lane_base, pass_mask)?;
            ctx.memo.push((ids.to_vec(), want_mask, r));
            return Some(r);
        }
        Op::MersenneRem { k, .. } => {
            let kv = *k;
            let mut srcs = Vec::with_capacity(ids.len());
            for &id in ids {
                let Op::MersenneRem { val, k: ok } = func.nodes[id].op else {
                    return None;
                };
                if ok != kv {
                    return None;
                }
                srcs.push(val);
            }
            let vs = match_vec_group(env, ctx, &srcs, class, lane_base, false)?;
            let dst = ctx.alloc_vec()?;
            let op = LoweredOp::MersenneRem {
                dst,
                src: vs,
                k: kv,
            };
            ctx.emit(op, class, Some(ids[0]));
            dst
        }
        Op::BarrettDiv {
            divisor,
            mul_const,
            shift,
            signed,
            ..
        } => {
            let (d, mc, sh, sg) = (*divisor, *mul_const, *shift, *signed);
            if class == SelectedClass::VecI64x4 && (sh >= 64 || sg || u32::try_from(mc).is_err()) {
                return None;
            }
            let mut srcs = Vec::with_capacity(ids.len());
            for &id in ids {
                let Op::BarrettDiv {
                    val,
                    divisor: od,
                    mul_const: om,
                    shift: osh,
                    signed: osg,
                } = func.nodes[id].op
                else {
                    return None;
                };
                if (od, om, osh, osg) != (d, mc, sh, sg) {
                    return None;
                }
                srcs.push(val);
            }
            let vs = match_vec_group(env, ctx, &srcs, class, lane_base, false)?;
            let dst = ctx.alloc_vec()?;
            let op = LoweredOp::BarrettDiv {
                dst,
                src: vs,
                divisor: d,
                mul_const: mc,
                shift: sh,
                signed: sg,
            };
            ctx.emit(op, class, Some(ids[0]));
            dst
        }
        _ => return None,
    };
    ctx.memo.push((ids.to_vec(), want_mask, reg));
    Some(reg)
}

#[derive(Clone, Copy)]
pub(super) struct VecTarget {
    pub(super) class: SelectedClass,
    pub(super) vec_elem: ElemTy,
    pub(super) lane_base: usize,
    pub(super) want_mask: bool,
}

fn match_vec_load(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    ids: &[NodeId],
    target: VecTarget,
    buf: u8,
    idx: NodeId,
    mem: NodeId,
) -> Option<PhysReg> {
    let VecTarget {
        class,
        vec_elem,
        lane_base,
        want_mask,
    } = target;
    let func = env.func;
    let ty = func.bufs[usize::from(buf)].elem_ty;
    let is_readonly = func.bufs[usize::from(buf)].access == BufAccess::ReadOnly;
    let common_mem = if is_readonly {
        None
    } else if ids
        .iter()
        .all(|&id| matches!(func.nodes[id].op, Op::Load { mem: om, .. } if om == mem))
    {
        Some(mem)
    } else {
        return None;
    };

    let all_same_idx = ids.iter().all(|&id| {
        matches!(func.nodes[id].op, Op::Load { buf: ob, idx: oi, .. } if ob == buf && oi == idx)
    });
    if all_same_idx {
        if class != SelectedClass::VecF32x16 && ty.bytes() != vec_elem.bytes() {
            return None;
        }
        let Op::ConstInt(lane0) = func.nodes[idx].op else {
            return None;
        };
        let disp = (lane0 as usize * usize::from(ty.bytes())) as i32;
        let cache_key = (buf, common_mem, true, disp, ids.len() as u8, false, class);
        if let Some(&cached) = ctx.load_cache.get(&cache_key) {
            ctx.memo.push((ids.to_vec(), want_mask, cached));
            return Some(cached);
        }
        let dst = ctx.alloc_vec()?;
        let op = LoweredOp::Broadcast {
            dst,
            src: MachineOperand::Mem {
                buf,
                index: None,
                disp,
                elem_bytes: ty.bytes(),
            },
            elem_ty: vec_elem,
            lanes: ids.len() as u8,
        };
        ctx.emit(op, class, Some(ids[0]));
        ctx.load_cache.insert(cache_key, dst);
        return Some(dst);
    }

    let mut forward = true;
    let mut reverse = true;
    for (offset, &id) in ids.iter().enumerate() {
        let Op::Load {
            buf: ob, idx: oi, ..
        } = func.nodes[id].op
        else {
            return None;
        };
        let Op::ConstInt(lane) = func.nodes[oi].op else {
            return None;
        };
        if ob != buf {
            return None;
        }
        if lane != (lane_base + offset) as i64 {
            forward = false;
        }
        if lane != (ids.len() - 1 - offset) as i64 {
            reverse = false;
        }
    }
    if !forward && !reverse {
        return None;
    }
    let load_base = if forward { lane_base } else { 0 };
    let disp = (load_base * usize::from(ty.bytes())) as i32;
    let is_rev = !forward && reverse;
    let cache_key = (buf, common_mem, false, disp, ids.len() as u8, is_rev, class);
    if let Some(&cached) = ctx.load_cache.get(&cache_key) {
        ctx.memo.push((ids.to_vec(), want_mask, cached));
        return Some(cached);
    }

    let dst = ctx.alloc_vec()?;
    let extend_dst = if class == SelectedClass::VecI16x16 && matches!(ty, ElemTy::U8 | ElemTy::I8) {
        Some(ElemTy::I16)
    } else if class == SelectedClass::VecI32x8 && ty == ElemTy::U16 {
        Some(ElemTy::U32)
    } else {
        None
    };
    if let Some(dst_ty) = extend_dst {
        let op = LoweredOp::LoadExtend {
            dst,
            buf,
            idx: None,
            disp,
            src_ty: ty,
            dst_ty,
            lanes: ids.len() as u8,
        };
        ctx.emit(op, class, Some(ids[0]));
    } else {
        if class != SelectedClass::VecF32x16 && ty.bytes() != vec_elem.bytes() {
            return None;
        }
        let op = LoweredOp::Load {
            dst,
            buf,
            idx: None,
            disp,
            elem_ty: ty,
            vec_lanes: ids.len() as u8,
        };
        ctx.emit(op, class, Some(ids[0]));
    }

    let out_reg = if is_rev {
        let rev = ctx.alloc_vec()?;
        let mut mask = [0u8; 32];
        for (i, slot) in mask.iter_mut().take(ids.len()).enumerate() {
            *slot = (ids.len() - 1 - i) as u8;
        }
        if let Some(last) = ctx.instrs.last_mut() {
            last.source_node = None;
        }
        let op = LoweredOp::Shuffle {
            dst: rev,
            lhs: dst,
            rhs: dst,
            mask,
            lanes: ids.len() as u8,
        };
        ctx.emit(op, class, Some(ids[0]));
        rev
    } else {
        dst
    };
    ctx.load_cache.insert(cache_key, out_reg);
    Some(out_reg)
}

fn try_match_vec_mem_load(
    func: &crate::ir::Function,
    ids: &[NodeId],
    class: SelectedClass,
    lane_base: usize,
    ctx: &VecBuildCtx,
) -> Option<MachineOperand> {
    if !matches!(
        class,
        SelectedClass::VecU8x32
            | SelectedClass::VecI16x16
            | SelectedClass::VecI32x8
            | SelectedClass::VecI64x4
    ) {
        return None;
    }
    let want_lanes = usize::from(class.lanes());
    let want_bytes = (class.lane_bits() / 8) as u8;
    if ids.len() != want_lanes || ctx.memo.iter().any(|(m, wm, _)| !*wm && m == ids) {
        return None;
    }
    let Op::Load { buf, idx, .. } = func.nodes[*ids.first()?].op else {
        return None;
    };
    let bdecl = func.bufs.get(usize::from(buf))?;
    if buf == u8::MAX || bdecl.access != BufAccess::ReadOnly || bdecl.elem_ty.bytes() != want_bytes
    {
        return None;
    }
    let Op::ConstInt(first_lane) = func.nodes[idx].op else {
        return None;
    };
    if first_lane != lane_base as i64 {
        return None;
    }
    for (offset, &id) in ids.iter().enumerate() {
        let Op::Load {
            buf: ob, idx: oi, ..
        } = func.nodes[id].op
        else {
            return None;
        };
        let Op::ConstInt(lane) = func.nodes[oi].op else {
            return None;
        };
        if ob != buf || lane != (lane_base + offset) as i64 {
            return None;
        }
    }
    if !load_group_single_use(func, ids) {
        return None;
    }
    let disp = (lane_base * usize::from(bdecl.elem_ty.bytes())) as i32;
    Some(MachineOperand::Mem {
        buf,
        index: None,
        disp,
        elem_bytes: bdecl.elem_ty.bytes(),
    })
}

fn load_group_single_use(func: &crate::ir::Function, ids: &[NodeId]) -> bool {
    let mut ops = Vec::with_capacity(4);
    let mut counts = vec![0u8; ids.len()];
    let mut bump = |op_id: NodeId| -> bool {
        if let Some(pos) = ids.iter().position(|&id| id == op_id) {
            counts[pos] = counts[pos].saturating_add(1);
            if counts[pos] > 1 {
                return false;
            }
        }
        true
    };
    for reg in &func.regions {
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if !bump(op_id) {
                    return false;
                }
            }
        }
        for &res_id in &reg.results {
            if !bump(res_id) {
                return false;
            }
        }
    }
    true
}

fn match_vec_binary(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    ids: &[NodeId],
    class: SelectedClass,
    vec_elem: ElemTy,
    lane_base: usize,
) -> Option<PhysReg> {
    let (func, safety) = (env.func, env.safety);
    let (ak, lhs_ids, rhs_ids) = collect_same_binary(func, ids)?;
    if ak == AluKind::And
        && rhs_ids
            .iter()
            .all(|&r| func.nodes[r].op == Op::ConstInt(255))
        && (class == SelectedClass::VecU8x32
            || lhs_ids.iter().all(|&l| {
                let d = node_domain(func, safety, func.root_region, l);
                !d.is_empty() && d.lo >= 0 && d.hi <= 255
            }))
    {
        return match_vec_group(env, ctx, &lhs_ids, class, lane_base, false);
    }
    if matches!(ak, AluKind::Min | AluKind::Max) && vec_elem != ElemTy::F32 {
        let want_unsigned = class == SelectedClass::VecU8x32;
        if ids
            .iter()
            .any(|&id| func.nodes[id].ty.is_unsigned() != want_unsigned)
        {
            return None;
        }
    }
    if ak == AluKind::Max
        && vec_elem.is_signed()
        && ids.iter().all(|&id| func.nodes[id].ty.is_signed())
        && is_neg_pair(func, &lhs_ids, &rhs_ids)
    {
        let va = match_vec_group(env, ctx, &lhs_ids, class, lane_base, false)?;
        let dst = ctx.alloc_vec()?;
        let op = LoweredOp::Unary {
            op: UnaryKind::Abs,
            dst,
            src: va,
            elem_ty: vec_elem,
        };
        ctx.emit(op, class, Some(ids[0]));
        return Some(dst);
    }
    if ak == AluKind::Shr
        && let Some((ck, a_ids, b_ids)) = try_extract_sub_sign_cmp(func, safety, ids, class)
    {
        let va = match_vec_group(env, ctx, &a_ids, class, lane_base, false)?;
        let vb = match_vec_group(env, ctx, &b_ids, class, lane_base, false)?;
        return push_vec_cmp_mask(ctx, class, vec_elem, ck, va, vb, Some(ids[0]));
    }
    if ak == AluKind::Xor
        && let Some(sel) =
            try_match_xor_blend(env, ctx, ids[0], &lhs_ids, &rhs_ids, class, lane_base)
    {
        return Some(sel);
    }

    let is_x86 = matches!(
        env.map.profile,
        crate::ir::ArchProfile::X86_64Avx2 | crate::ir::ArchProfile::X86_64Avx512
    );
    let mem_fold_ok = is_x86
        && (class != SelectedClass::VecI64x4 || crate::asm::x86_64::ENABLE_VEC_I64X4_MEM_FOLD)
        && match ak {
            AluKind::Xor | AluKind::Or | AluKind::And => matches!(
                class,
                SelectedClass::VecU8x32
                    | SelectedClass::VecI16x16
                    | SelectedClass::VecI32x8
                    | SelectedClass::VecI64x4
            ),
            AluKind::Add | AluKind::Sub => {
                matches!(class, SelectedClass::VecI32x8 | SelectedClass::VecI64x4)
            }
            _ => false,
        };
    if mem_fold_ok {
        if let Some(mem_op) = try_match_vec_mem_load(func, &rhs_ids, class, lane_base, ctx) {
            let vl = match_vec_group(env, ctx, &lhs_ids, class, lane_base, false)?;
            return push_vec_alu(ctx, class, vec_elem, ak, vl, mem_op, Some(ids[0]));
        }
        let is_comm = matches!(ak, AluKind::Add | AluKind::And | AluKind::Or | AluKind::Xor);
        let rhs_unhoisted_const = uniform_const(func, &rhs_ids).is_some_and(|c| {
            !ctx.hoisted_consts.contains_key(&c)
                && !ctx.memo.iter().any(|(m, wm, _)| !*wm && m == &rhs_ids)
        });
        if is_comm
            && !rhs_unhoisted_const
            && let Some(mem_op) = try_match_vec_mem_load(func, &lhs_ids, class, lane_base, ctx)
        {
            let vr = match_vec_group(env, ctx, &rhs_ids, class, lane_base, false)?;
            return push_vec_alu(ctx, class, vec_elem, ak, vr, mem_op, Some(ids[0]));
        }
    }
    if ak == AluKind::And
        && is_x86
        && matches!(
            class,
            SelectedClass::VecI16x16 | SelectedClass::VecI32x8 | SelectedClass::VecI64x4
        )
        && let Some((var_ids, mask_c)) = uniform_const(func, &rhs_ids)
            .map(|c| (lhs_ids.as_slice(), c))
            .or_else(|| uniform_const(func, &lhs_ids).map(|c| (rhs_ids.as_slice(), c)))
        && !ctx.hoisted_consts.contains_key(&mask_c)
    {
        let bits = class.lane_bits();
        let lane_mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let u = (mask_c as u64) & lane_mask;
        if u > 0 && u < lane_mask && (u & u.wrapping_add(1)) == 0 {
            let w = u.trailing_ones() as u8;
            if let Some((AluKind::Ushr, inner_ids, sh_ids)) = collect_same_binary(func, var_ids)
                && let Some(s_raw) = uniform_const(func, &sh_ids)
                && let s = clamp_shift_u8(s_raw, bits)
                && u16::from(s) + u16::from(w) <= u16::from(bits)
            {
                let vx = match_vec_group(env, ctx, &inner_ids, class, lane_base, false)?;
                let shl_amt = bits - s - w;
                let ushr_amt = bits - w;
                let src_reg = if shl_amt == 0 {
                    vx
                } else {
                    push_vec_alu(
                        ctx,
                        class,
                        vec_elem,
                        AluKind::Shl,
                        vx,
                        MachineOperand::Imm(i64::from(shl_amt)),
                        None,
                    )?
                };
                return push_vec_alu(
                    ctx,
                    class,
                    vec_elem,
                    AluKind::Ushr,
                    src_reg,
                    MachineOperand::Imm(i64::from(ushr_amt)),
                    Some(ids[0]),
                );
            }
            let vx = match_vec_group(env, ctx, var_ids, class, lane_base, false)?;
            let rhs_op = if let Some(mask_reg) =
                get_or_synth_vec_imm(ctx, class, vec_elem, ids.len() as u8, vx, mask_c)
            {
                MachineOperand::Reg(mask_reg)
            } else {
                MachineOperand::Imm(mask_c)
            };
            return push_vec_alu(ctx, class, vec_elem, AluKind::And, vx, rhs_op, Some(ids[0]));
        }
    }

    let vl = match_vec_group(env, ctx, &lhs_ids, class, lane_base, false)?;
    if matches!(ak, AluKind::Shl | AluKind::Shr | AluKind::Ushr)
        && let Some(sh) = uniform_const(func, &rhs_ids)
    {
        let sh = clamp_shift_u8(sh, class.lane_bits());
        if sh == 0 {
            return Some(vl);
        }
        return push_vec_alu(
            ctx,
            class,
            vec_elem,
            ak,
            vl,
            MachineOperand::Imm(i64::from(sh)),
            Some(ids[0]),
        );
    }

    if is_x86
        && matches!(
            ak,
            AluKind::Add | AluKind::Sub | AluKind::And | AluKind::Or | AluKind::Xor
        )
        && let Some(c) = uniform_const(func, &rhs_ids)
        && !ctx.hoisted_consts.contains_key(&c)
        && is_synth_vec_imm(class, c)
    {
        let (eff_ak, eff_imm) = match (ak, c) {
            (AluKind::Add, 1) => (AluKind::Sub, -1),
            (AluKind::Sub, 1) => (AluKind::Add, -1),
            _ => (ak, c),
        };
        let rhs_op = if let Some(imm_reg) =
            get_or_synth_vec_imm(ctx, class, vec_elem, ids.len() as u8, vl, eff_imm)
        {
            MachineOperand::Reg(imm_reg)
        } else {
            MachineOperand::Imm(eff_imm)
        };
        return push_vec_alu(ctx, class, vec_elem, eff_ak, vl, rhs_op, Some(ids[0]));
    }

    let vr = match_vec_group(env, ctx, &rhs_ids, class, lane_base, false)?;
    if ak == AluKind::Mul && class == SelectedClass::VecI64x4 {
        let fits_u32 = |group: &[NodeId]| -> bool {
            group.iter().all(|&id| {
                let d = infer_expr_domain(func, safety, id);
                !d.is_empty() && d.lo >= 0 && d.hi <= i128::from(u32::MAX)
            })
        };
        let a_u32 = fits_u32(&lhs_ids);
        let b_u32 = fits_u32(&rhs_ids);
        if a_u32 || b_u32 {
            let (ml, mr) = if b_u32 { (vl, vr) } else { (vr, vl) };
            let dst = ctx.alloc_vec()?;
            let op = LoweredOp::SimdMulI64Lo32 {
                dst,
                lhs: ml,
                rhs: MachineOperand::Reg(mr),
                both_u32: a_u32 && b_u32,
            };
            ctx.emit(op, class, Some(ids[0]));
            return Some(dst);
        }
    }
    push_vec_alu(
        ctx,
        class,
        vec_elem,
        ak,
        vl,
        MachineOperand::Reg(vr),
        Some(ids[0]),
    )
}
