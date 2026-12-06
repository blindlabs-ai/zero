//! SIMD comparison, unsigned-bias hoisting, and XOR-blend pattern matching.

use crate::ir::{AluKind, CmpKind, ElemTy, Function, MachineOperand, NodeId, PhysReg};

use super::basis::{
    collect_same_binary, collect_same_cmp, is_sign_mask_node, try_extract_le_pair, uniform_const,
};
use super::patterns::SelectedClass;
use super::simd::{SimdLowerEnv, VecBuildCtx, infer_expr_domain};
use super::simd_match::{
    VecTarget, class_elem_ty, match_vec_group, push_broadcast_imm, push_vec_alu, push_vec_op,
};

pub(super) fn push_vec_cmp_mask(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    vec_elem: ElemTy,
    kind: CmpKind,
    lhs: PhysReg,
    rhs: PhysReg,
    source_node: Option<NodeId>,
) -> Option<PhysReg> {
    push_vec_op(ctx, class, source_node, |dst| {
        super::patterns::LoweredOp::Cmp {
            kind,
            dst,
            lhs,
            rhs: MachineOperand::Reg(rhs),
            elem_ty: vec_elem,
            mask_only: true,
        }
    })
}

/// Converts an unsigned compare against a lane-width constant into a signed
/// compare `(x ^ sign_bit) <signed_kind> (c' ^ sign_bit)`.
pub(super) fn unsigned_cmp_bias(
    kind: CmpKind,
    const_val: i64,
    const_is_rhs: bool,
    lane_bits: u8,
    operand_unsigned: bool,
) -> Option<(CmpKind, i64, i64)> {
    let eff = if operand_unsigned || lane_bits == 8 {
        match kind {
            CmpKind::Lt => CmpKind::Ult,
            CmpKind::Le => CmpKind::Ule,
            CmpKind::Gt => CmpKind::Ugt,
            CmpKind::Ge => CmpKind::Uge,
            other => other,
        }
    } else {
        kind
    };
    let norm = match (eff, const_is_rhs) {
        (CmpKind::Ult | CmpKind::Ule | CmpKind::Ugt | CmpKind::Uge, true) => eff,
        (CmpKind::Ult, false) => CmpKind::Ugt,
        (CmpKind::Ule, false) => CmpKind::Uge,
        (CmpKind::Ugt, false) => CmpKind::Ult,
        (CmpKind::Uge, false) => CmpKind::Ule,
        _ => return None,
    };
    if norm == CmpKind::Ult && const_val == 1 {
        return None;
    }
    let (sign_bit, u_val, u_max, bias): (i64, u64, u64, fn(u64) -> i64) = match lane_bits {
        8 => (
            i64::from(i8::MIN),
            u64::from(const_val as u8),
            u64::from(u8::MAX),
            |v| i64::from(((v as u8) ^ 0x80) as i8),
        ),
        16 => (
            i64::from(i16::MIN),
            u64::from(const_val as u16),
            u64::from(u16::MAX),
            |v| i64::from(((v as u16) ^ 0x8000) as i16),
        ),
        32 => (
            i64::from(i32::MIN),
            u64::from(const_val as u32),
            u64::from(u32::MAX),
            |v| i64::from(((v as u32) ^ 0x8000_0000) as i32),
        ),
        64 => (i64::MIN, const_val as u64, u64::MAX, |v| {
            (v ^ (i64::MIN as u64)) as i64
        }),
        _ => return None,
    };
    let (signed_kind, adj) = match norm {
        CmpKind::Ult => (CmpKind::Lt, u_val),
        CmpKind::Ugt => (CmpKind::Gt, u_val),
        CmpKind::Ule if u_val < u_max => (CmpKind::Lt, u_val + 1),
        CmpKind::Ule => (CmpKind::Le, u_val),
        CmpKind::Uge if u_val > 0 => (CmpKind::Gt, u_val - 1),
        CmpKind::Uge => (CmpKind::Ge, u_val),
        _ => return None,
    };
    Some((signed_kind, sign_bit, bias(adj)))
}

fn try_pow2_unsigned_cmp<'a>(
    func: &Function,
    class: SelectedClass,
    kind: CmpKind,
    lhs_ids: &'a [NodeId],
    rhs_ids: &'a [NodeId],
) -> Option<(&'a [NodeId], u8, CmpKind)> {
    if !matches!(
        class,
        SelectedClass::VecI16x16 | SelectedClass::VecI32x8 | SelectedClass::VecI64x4
    ) {
        return None;
    }
    let (var_ids, norm_kind, c) = if let Some(c) = uniform_const(func, rhs_ids) {
        (lhs_ids, kind, c)
    } else if let Some(c) = uniform_const(func, lhs_ids) {
        let flipped = match kind {
            CmpKind::Ult => CmpKind::Ugt,
            CmpKind::Ule => CmpKind::Uge,
            CmpKind::Ugt => CmpKind::Ult,
            CmpKind::Uge => CmpKind::Ule,
            other => other,
        };
        (rhs_ids, flipped, c)
    } else {
        return None;
    };
    let bits = class.lane_bits();
    let u = match bits {
        16 => u64::from(c as u16),
        32 => u64::from(c as u32),
        64 => c as u64,
        _ => return None,
    };
    let (p2, eq_zero) = match norm_kind {
        CmpKind::Ult => (u, true),
        CmpKind::Uge => (u, false),
        CmpKind::Ule => (u.checked_add(1)?, true),
        CmpKind::Ugt => (u.checked_add(1)?, false),
        _ => return None,
    };
    if p2 <= 1 || !p2.is_power_of_two() {
        return None;
    }
    let k = p2.trailing_zeros() as u8;
    if k == 0 || k >= bits {
        return None;
    }
    Some((var_ids, k, if eq_zero { CmpKind::Eq } else { CmpKind::Ne }))
}

fn try_hoisted_unsigned_cmp<'a>(
    func: &Function,
    ctx: &VecBuildCtx,
    class: SelectedClass,
    kind: CmpKind,
    lhs_ids: &'a [NodeId],
    rhs_ids: &'a [NodeId],
) -> Option<(CmpKind, &'a [NodeId], PhysReg, PhysReg)> {
    if matches!(class, SelectedClass::VecF32x16) {
        return None;
    }
    let (var_ids, c, const_is_rhs) = if let Some(c) = uniform_const(func, rhs_ids) {
        (lhs_ids, c, true)
    } else if let Some(c) = uniform_const(func, lhs_ids) {
        (rhs_ids, c, false)
    } else {
        return None;
    };
    let (signed_kind, sign_bit, biased_const) = unsigned_cmp_bias(
        kind,
        c,
        const_is_rhs,
        class.lane_bits(),
        func.nodes[var_ids[0]].ty.is_unsigned(),
    )?;
    let &sign_reg = ctx.hoisted_consts.get(&sign_bit)?;
    let &bias_reg = ctx.hoisted_consts.get(&biased_const)?;
    Some((signed_kind, var_ids, sign_reg, bias_reg))
}

pub(super) fn match_vec_cmp(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    ids: &[NodeId],
    target: VecTarget,
    ck: CmpKind,
) -> Option<PhysReg> {
    let VecTarget {
        class,
        vec_elem,
        lane_base,
        want_mask,
    } = target;
    let (func, safety) = (env.func, env.safety);
    let lanes = ids.len() as u8;
    let mut kind = ck;
    let (lhs_ids, rhs_ids) = collect_same_cmp(func, ids, kind)?;
    if matches!(class, SelectedClass::VecU8x32) || func.nodes[lhs_ids[0]].ty.is_unsigned() {
        kind = match kind {
            CmpKind::Lt => CmpKind::Ult,
            CmpKind::Le => CmpKind::Ule,
            CmpKind::Gt => CmpKind::Ugt,
            CmpKind::Ge => CmpKind::Uge,
            other => other,
        };
    }
    if matches!(
        kind,
        CmpKind::Ult | CmpKind::Ule | CmpKind::Ugt | CmpKind::Uge
    ) && matches!(
        class,
        SelectedClass::VecI16x16 | SelectedClass::VecI32x8 | SelectedClass::VecI64x4
    ) {
        let smax = match class {
            SelectedClass::VecI16x16 => i128::from(i16::MAX),
            SelectedClass::VecI32x8 => i128::from(i32::MAX),
            _ => i128::from(i64::MAX),
        };
        let non_neg = |group: &[NodeId]| -> bool {
            group.iter().all(|&id| {
                let d = infer_expr_domain(func, safety, id);
                !d.is_empty() && d.lo >= 0 && d.hi <= smax
            })
        };
        if non_neg(&lhs_ids) && non_neg(&rhs_ids) {
            kind = match kind {
                CmpKind::Ult => CmpKind::Lt,
                CmpKind::Ule => CmpKind::Le,
                CmpKind::Ugt => CmpKind::Gt,
                CmpKind::Uge => CmpKind::Ge,
                other => other,
            };
        }
    }
    let xor_pair = if !matches!(class, SelectedClass::VecF32x16) {
        let xor_side = if (kind == CmpKind::Eq && uniform_const(func, &rhs_ids) == Some(0))
            || (kind == CmpKind::Ult && uniform_const(func, &rhs_ids) == Some(1))
        {
            Some(lhs_ids.as_slice())
        } else if (kind == CmpKind::Eq && uniform_const(func, &lhs_ids) == Some(0))
            || (kind == CmpKind::Ugt && uniform_const(func, &lhs_ids) == Some(1))
        {
            Some(rhs_ids.as_slice())
        } else {
            None
        };
        xor_side.and_then(|side| match collect_same_binary(func, side) {
            Some((AluKind::Xor, a_ids, b_ids)) => Some((a_ids, b_ids)),
            _ => None,
        })
    } else {
        None
    };

    let (eff_kind, vl, vr) = if let Some((a_ids, b_ids)) = xor_pair {
        let va = match_vec_group(env, ctx, &a_ids, class, lane_base, false)?;
        let vb = match_vec_group(env, ctx, &b_ids, class, lane_base, false)?;
        (CmpKind::Eq, va, vb)
    } else if kind == CmpKind::Ult && uniform_const(func, &rhs_ids) == Some(1) {
        let vl = match_vec_group(env, ctx, &lhs_ids, class, lane_base, false)?;
        let zero_reg = push_broadcast_imm(ctx, class, vec_elem, lanes, 0, None)?;
        (CmpKind::Eq, vl, zero_reg)
    } else if let Some((var_ids, sh_k, cmp_k)) =
        try_pow2_unsigned_cmp(func, class, kind, &lhs_ids, &rhs_ids)
    {
        let vx = match_vec_group(env, ctx, var_ids, class, lane_base, false)?;
        let shifted = push_vec_alu(
            ctx,
            class,
            vec_elem,
            AluKind::Ushr,
            vx,
            MachineOperand::Imm(i64::from(sh_k)),
            None,
        )?;
        let zero_reg = push_broadcast_imm(ctx, class, vec_elem, lanes, 0, None)?;
        (cmp_k, shifted, zero_reg)
    } else if let Some((signed_kind, var_ids, sign_reg, bias_reg)) =
        try_hoisted_unsigned_cmp(func, ctx, class, kind, &lhs_ids, &rhs_ids)
    {
        let vx = match_vec_group(env, ctx, var_ids, class, lane_base, false)?;
        let xored = push_vec_alu(
            ctx,
            class,
            vec_elem,
            AluKind::Xor,
            vx,
            MachineOperand::Reg(sign_reg),
            None,
        )?;
        (signed_kind, xored, bias_reg)
    } else {
        let vl = match_vec_group(env, ctx, &lhs_ids, class, lane_base, false)?;
        let vr = match_vec_group(env, ctx, &rhs_ids, class, lane_base, false)?;
        (kind, vl, vr)
    };

    if want_mask {
        return push_vec_cmp_mask(ctx, class, vec_elem, eff_kind, vl, vr, Some(ids[0]));
    }
    let mask_reg = push_vec_cmp_mask(ctx, class, vec_elem, eff_kind, vl, vr, None)?;
    if matches!(vec_elem, ElemTy::U8 | ElemTy::I8) {
        let zero_reg = push_broadcast_imm(ctx, class, vec_elem, lanes, 0, None)?;
        push_vec_alu(
            ctx,
            class,
            vec_elem,
            AluKind::Sub,
            zero_reg,
            MachineOperand::Reg(mask_reg),
            Some(ids[0]),
        )
    } else {
        let one_reg = push_broadcast_imm(ctx, class, vec_elem, lanes, 1, None)?;
        push_vec_alu(
            ctx,
            class,
            vec_elem,
            AluKind::And,
            mask_reg,
            MachineOperand::Reg(one_reg),
            Some(ids[0]),
        )
    }
}

fn try_emit_inverted_mask(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    mask: &[NodeId],
    class: SelectedClass,
    elem_ty: ElemTy,
    lane_base: usize,
) -> Option<PhysReg> {
    let (func, safety) = (env.func, env.safety);
    if let Some((a_ids, b_ids)) = try_extract_le_pair(func, safety, mask, class) {
        let va = match_vec_group(env, ctx, &a_ids, class, lane_base, false)?;
        let vb = match_vec_group(env, ctx, &b_ids, class, lane_base, false)?;
        return push_vec_cmp_mask(ctx, class, elem_ty, CmpKind::Gt, va, vb, None);
    }
    if let Some((AluKind::And, m1, m2)) = collect_same_binary(func, mask)
        && let Some((a1, b1)) = try_extract_le_pair(func, safety, &m1, class)
        && let Some((a2, b2)) = try_extract_le_pair(func, safety, &m2, class)
    {
        let va1 = match_vec_group(env, ctx, &a1, class, lane_base, false)?;
        let vb1 = match_vec_group(env, ctx, &b1, class, lane_base, false)?;
        let gt1 = push_vec_cmp_mask(ctx, class, elem_ty, CmpKind::Gt, va1, vb1, None)?;
        let va2 = match_vec_group(env, ctx, &a2, class, lane_base, false)?;
        let vb2 = match_vec_group(env, ctx, &b2, class, lane_base, false)?;
        let gt2 = push_vec_cmp_mask(ctx, class, elem_ty, CmpKind::Gt, va2, vb2, None)?;
        return push_vec_alu(
            ctx,
            class,
            elem_ty,
            AluKind::Or,
            gt1,
            MachineOperand::Reg(gt2),
            None,
        );
    }
    None
}

pub(super) fn try_match_xor_blend(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    root_nid: NodeId,
    lhs: &[NodeId],
    rhs: &[NodeId],
    class: SelectedClass,
    lane_base: usize,
) -> Option<PhysReg> {
    let (func, safety) = (env.func, env.safety);
    let elem_ty = class_elem_ty(class).filter(|&t| t != ElemTy::F32)?;
    for (base, masked) in [(lhs, rhs), (rhs, lhs)] {
        let Some((AluKind::And, aa, ab)) = collect_same_binary(func, masked) else {
            continue;
        };
        for (xpair, mask) in [
            (aa.as_slice(), ab.as_slice()),
            (ab.as_slice(), aa.as_slice()),
        ] {
            if !mask.iter().all(|&m| is_sign_mask_node(func, safety, m, 3)) {
                continue;
            }
            let Some((AluKind::Xor, xa, xb)) = collect_same_binary(func, xpair) else {
                continue;
            };
            let alt = if xa.as_slice() == base {
                xb
            } else if xb.as_slice() == base {
                xa
            } else {
                continue;
            };
            let vb = match_vec_group(env, ctx, base, class, lane_base, false)?;
            let va = match_vec_group(env, ctx, &alt, class, lane_base, false)?;
            let (vm, t_val, f_val) = if let Some(inv_m) =
                try_emit_inverted_mask(env, ctx, mask, class, elem_ty, lane_base)
            {
                (inv_m, vb, va)
            } else {
                let vm = match_vec_group(env, ctx, mask, class, lane_base, true)?;
                (vm, va, vb)
            };
            return push_vec_op(ctx, class, Some(root_nid), |dst| {
                super::patterns::LoweredOp::Select {
                    dst,
                    cond: vm,
                    t_val,
                    f_val,
                    elem_ty,
                    cond_is_mask: true,
                }
            });
        }
    }
    None
}
