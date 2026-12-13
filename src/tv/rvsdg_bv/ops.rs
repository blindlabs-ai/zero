//! Scalar/memory RVSDG node encoding and concrete folding for `rvsdg_bv`.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Node, NodeId, Op};

use crate::tv::smt2::{
    TvError, arr_select, arr_store, bv_abs, bv_cmp_u64, bv_i64, bv_lzcnt64, bv_popcnt64, bv_smax,
    bv_smin, bv_tzcnt64, bv_u64, bv_umax, bv_umin, bvadd, bvand, bvashr, bveq, bvlshr, bvmul,
    bvneg, bvnot, bvor, bvsdiv, bvshl, bvsrem, bvsub, bvudiv, bvurem, bvxor, cast_bv64_to_elem_ty,
    encode_barrett_64, extract, saturating_pack_bv, smt_and, smt_ite,
};

use super::EncodeCtx;
use crate::tv::smt2_fp_mem::{encode_ir_f32_cmp, encode_ir_f32_op};

impl<'a> EncodeCtx<'a> {
    pub(super) fn encode_scalar_op(&mut self, node: &Node) -> Result<String, TvError> {
        let nid = node.id;
        let get = |id: NodeId| lookup_env(&self.env, id, nid);
        if node.ty == ElemTy::F32
            && matches!(
                node.op,
                Op::Add(..)
                    | Op::Sub(..)
                    | Op::Mul(..)
                    | Op::Div(..)
                    | Op::Fma(..)
                    | Op::FSqrt(_)
                    | Op::Neg(_)
                    | Op::Abs(_)
                    | Op::Min(..)
                    | Op::Max(..)
            )
        {
            let (a, b, c) = match &node.op {
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::Div(a, b)
                | Op::Min(a, b)
                | Op::Max(a, b) => (get(*a)?, Some(get(*b)?), None),
                Op::Fma(a, b, c) => (get(*a)?, Some(get(*b)?), Some(get(*c)?)),
                Op::FSqrt(a) | Op::Neg(a) | Op::Abs(a) => (get(*a)?, None, None),
                _ => unreachable!(),
            };
            return encode_ir_f32_op(
                self.builder,
                &self.prefix,
                nid,
                &node.op,
                &a,
                b.as_deref(),
                c.as_deref(),
            );
        }
        match &node.op {
            Op::ConstInt(c) => Ok(bv_i64(*c, 64)),
            Op::ConstF32(bits) => Ok(bv_u64(u64::from(*bits), 64)),
            Op::ConstF64(bits) => Ok(bv_u64(*bits, 64)),
            Op::FSqrt(_) => Err(TvError::UnsupportedIr(format!(
                "floating-point op at node {nid} is outside QF_BV"
            ))),
            Op::MemInit
            | Op::BufPtr(_)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. } => Ok(bv_u64(0, 64)),
            Op::HostEffect { .. } => {
                if node.ty.is_mem_token() {
                    Ok(bv_u64(0, 64))
                } else if let Some(sym) = self.inputs.host_effects.get(&nid) {
                    Ok(sym.clone())
                } else {
                    let sym = self
                        .builder
                        .declare_bv(&format!("{}_heff{nid}", self.prefix), 64);
                    self.builder
                        .assert_value_domain(&sym, node.ty, node.ty.natural_domain());
                    Ok(sym)
                }
            }
            Op::SliceLen(buf) => self
                .inputs
                .buf_lens
                .get(usize::from(*buf))
                .cloned()
                .ok_or_else(|| TvError::InvalidIr(format!("missing SliceLen buffer {buf}"))),
            Op::Load { buf, idx, .. } => {
                let b_idx = usize::from(*buf);
                let decl = self
                    .func
                    .bufs
                    .get(b_idx)
                    .ok_or_else(|| TvError::InvalidIr(format!("missing Load buffer {buf}")))?;
                let mem = self
                    .mems
                    .get(b_idx)
                    .ok_or_else(|| TvError::InvalidIr(format!("missing mem array {buf}")))?;
                let idx_bv = match self.concrete.get(idx).copied().filter(|&v| v >= 0) {
                    Some(k) => bv_u64(k as u64, 64),
                    None => get(*idx)?,
                };
                let raw = arr_select(mem, &idx_bv);
                let elem_bv = cast_bv64_to_elem_ty(&raw, decl.elem_ty);
                let loaded_sym =
                    self.builder
                        .define_bv(&format!("{}_ld{nid}", self.prefix), 64, &elem_bv);
                let dom = decl.domain.meet(decl.elem_ty.natural_domain());
                self.builder
                    .assert_value_domain(&loaded_sym, decl.elem_ty, dom);
                Ok(loaded_sym)
            }
            Op::Store { buf, idx, val, .. } => {
                let b_idx = usize::from(*buf);
                let decl = self
                    .func
                    .bufs
                    .get(b_idx)
                    .ok_or_else(|| TvError::InvalidIr(format!("missing Store buffer {buf}")))?;
                let conc_slot = self
                    .concrete
                    .get(idx)
                    .copied()
                    .filter(|&v| v >= 0)
                    .map(|v| v as u64);
                self.store_slots.record(b_idx, conc_slot);
                let idx_bv = match conc_slot {
                    Some(k) => bv_u64(k, 64),
                    None => get(*idx)?,
                };
                let val_bv = get(*val)?;
                let stored = cast_bv64_to_elem_ty(&val_bv, decl.elem_ty);
                let next_mem = arr_store(&self.mems[b_idx], &idx_bv, &stored);
                self.mems[b_idx] = self
                    .builder
                    .define_array(&format!("{}_st{nid}_b{b_idx}", self.prefix), &next_mem);
                Ok(bv_u64(0, 64))
            }
            Op::BoundsCheck { idx, .. } => get(*idx),
            Op::Add(a, b) => Ok(bvadd(&get(*a)?, &get(*b)?)),
            Op::Sub(a, b) => Ok(bvsub(&get(*a)?, &get(*b)?)),
            Op::Mul(a, b) => Ok(bvmul(&get(*a)?, &get(*b)?)),
            Op::Div(a, b) | Op::Rem(a, b) => {
                let x = get(*a)?;
                let y = get(*b)?;
                let is_rem = matches!(node.op, Op::Rem(..));
                if node.ty.is_unsigned() {
                    let bits = node.ty.bits();
                    let mask = if bits == 0 || bits >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << u32::from(bits)) - 1
                    };
                    let ux = if mask == u64::MAX {
                        x
                    } else {
                        bvand(&x, &bv_u64(mask, 64))
                    };
                    let uy = if mask == u64::MAX {
                        y
                    } else {
                        bvand(&y, &bv_u64(mask, 64))
                    };
                    Ok(if is_rem {
                        bvurem(&ux, &uy)
                    } else {
                        bvudiv(&ux, &uy)
                    })
                } else {
                    Ok(if is_rem {
                        bvsrem(&x, &y)
                    } else {
                        bvsdiv(&x, &y)
                    })
                }
            }
            Op::Shl(a, b) => {
                let w = u64::from(node.ty.bits().max(1));
                let s = bvand(&get(*b)?, &bv_u64(w - 1, 64));
                Ok(bvshl(&get(*a)?, &s))
            }
            Op::Shr(a, b) => {
                let w = u64::from(node.ty.bits().max(1));
                let s = bvand(&get(*b)?, &bv_u64(w - 1, 64));
                Ok(bvashr(&get(*a)?, &s))
            }
            Op::Ushr(a, b) => {
                let w = u64::from(node.ty.bits().max(1));
                let s = bvand(&get(*b)?, &bv_u64(w - 1, 64));
                Ok(bvlshr(&get(*a)?, &s))
            }
            Op::BitAnd(a, b) => Ok(bvand(&get(*a)?, &get(*b)?)),
            Op::BitOr(a, b) => Ok(bvor(&get(*a)?, &get(*b)?)),
            Op::BitXor(a, b) => Ok(bvxor(&get(*a)?, &get(*b)?)),
            Op::BitNot(a) => Ok(bvnot(&get(*a)?)),
            Op::Neg(a) => Ok(bvneg(&get(*a)?)),
            Op::Popcnt(a) => Ok(bv_popcnt64(self.builder, &get(*a)?)),
            Op::Tzcnt(a) => Ok(bv_tzcnt64(self.builder, &get(*a)?)),
            Op::Lzcnt(a) => Ok(bv_lzcnt64(self.builder, &get(*a)?)),
            Op::Cmp(k, a, b) => {
                if self.func.nodes[*a].ty == ElemTy::F32 {
                    Ok(encode_ir_f32_cmp(self.builder, *k, &get(*a)?, &get(*b)?))
                } else {
                    Ok(bv_cmp_u64(*k, &get(*a)?, &get(*b)?))
                }
            }
            Op::Select { cond, t_val, f_val } => Ok(smt_ite(
                &crate::tv::smt2::bvne(&get(*cond)?, &bv_u64(0, 64)),
                &get(*t_val)?,
                &get(*f_val)?,
            )),
            Op::Cast { val, to, .. } => Ok(cast_bv64_to_elem_ty(&get(*val)?, *to)),
            Op::Fma(a, b, c) => {
                if node.ty.is_float() {
                    Err(TvError::UnsupportedIr(format!(
                        "floating-point Op::Fma at node {nid} is outside QF_BV"
                    )))
                } else {
                    Ok(bvadd(&bvmul(&get(*a)?, &get(*b)?), &get(*c)?))
                }
            }
            Op::Abs(a) => Ok(bv_abs(&get(*a)?, 64)),
            Op::Min(a, b) | Op::Max(a, b) => {
                if node.ty.is_float() {
                    return Err(TvError::UnsupportedIr(format!(
                        "floating-point {:?} at node {nid} is outside QF_BV",
                        node.op
                    )));
                }
                let va = cast_bv64_to_elem_ty(&get(*a)?, node.ty);
                let vb = cast_bv64_to_elem_ty(&get(*b)?, node.ty);
                Ok(
                    match (matches!(node.op, Op::Min(..)), node.ty.is_unsigned()) {
                        (true, true) => bv_umin(&va, &vb),
                        (true, false) => bv_smin(&va, &vb),
                        (false, true) => bv_umax(&va, &vb),
                        (false, false) => bv_smax(&va, &vb),
                    },
                )
            }
            Op::Broadcast { val, .. } | Op::Shuffle { lhs: val, .. } => get(*val),
            Op::BarrettDiv {
                val,
                mul_const,
                shift,
                signed,
                ..
            } => {
                let v64 = get(*val)?;
                Ok(encode_barrett_64(&v64, *mul_const, *shift, *signed))
            }
            Op::MersenneRem { val, k } => {
                if *k == 0 || *k > 64 {
                    return Err(TvError::InvalidIr(format!(
                        "MersenneRem k={k} out of range 1..=64"
                    )));
                }
                let m = if *k == 64 {
                    u64::MAX
                } else {
                    (1u64 << u32::from(*k)) - 1
                };
                Ok(bvurem(&get(*val)?, &bv_u64(m, 64)))
            }
            Op::NarrowPack {
                lhs,
                src_ty,
                dst_ty,
                saturating,
                ..
            } => {
                let v64 = get(*lhs)?;
                if *saturating {
                    let bits = u16::from(src_ty.bits().max(1));
                    Ok(saturating_pack_bv(&v64, bits, *dst_ty))
                } else {
                    Ok(cast_bv64_to_elem_ty(&v64, *dst_ty))
                }
            }
            Op::RegionArg { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } => {
                unreachable!("handled by encode_region")
            }
        }
    }

    pub(super) fn eval_concrete_op(&self, node: &Node) -> Option<i64> {
        let c = |id: NodeId| self.concrete.get(&id).copied();
        if node.ty.is_float() {
            return match &node.op {
                Op::ConstF32(bits) => Some(i64::from(*bits)),
                _ => None,
            };
        }
        match &node.op {
            Op::ConstInt(v) => Some(*v),
            Op::SliceLen(buf) => self
                .func
                .bufs
                .get(usize::from(*buf))
                .and_then(|b| b.known_len())
                .and_then(|n| i64::try_from(n).ok()),
            Op::BoundsCheck { idx, .. } => c(*idx),
            Op::Add(a, b) => Some(c(*a)?.wrapping_add(c(*b)?)),
            Op::Sub(a, b) => Some(c(*a)?.wrapping_sub(c(*b)?)),
            Op::Mul(a, b) => Some(c(*a)?.wrapping_mul(c(*b)?)),
            Op::Div(a, b) => {
                let (x, y) = (c(*a)?, c(*b)?);
                if y == 0 {
                    None
                } else if node.ty.is_unsigned() {
                    Some(((x as u64) / (y as u64)) as i64)
                } else {
                    x.checked_div(y)
                }
            }
            Op::Rem(a, b) => {
                let (x, y) = (c(*a)?, c(*b)?);
                if y == 0 {
                    None
                } else if node.ty.is_unsigned() {
                    Some(((x as u64) % (y as u64)) as i64)
                } else {
                    x.checked_rem(y)
                }
            }
            Op::Shl(a, b) => {
                let w = u32::from(node.ty.bits().max(1));
                let s = (c(*b)? as u32) & (w - 1);
                Some(c(*a)?.wrapping_shl(s))
            }
            Op::Shr(a, b) => {
                let w = u32::from(node.ty.bits().max(1));
                let s = (c(*b)? as u32) & (w - 1);
                Some(c(*a)?.wrapping_shr(s))
            }
            Op::Ushr(a, b) => {
                let w = u32::from(node.ty.bits().max(1));
                let s = (c(*b)? as u32) & (w - 1);
                Some(((c(*a)? as u64).wrapping_shr(s)) as i64)
            }
            Op::BitAnd(a, b) => Some(c(*a)? & c(*b)?),
            Op::BitOr(a, b) => Some(c(*a)? | c(*b)?),
            Op::BitXor(a, b) => Some(c(*a)? ^ c(*b)?),
            Op::BitNot(a) => Some(!c(*a)?),
            Op::Neg(a) => Some(c(*a)?.wrapping_neg()),
            Op::Abs(a) => Some(c(*a)?.wrapping_abs()),
            Op::Min(a, b) => {
                if node.ty.is_float() {
                    return None;
                }
                let va = node.ty.cast_i128(i128::from(c(*a)?));
                let vb = node.ty.cast_i128(i128::from(c(*b)?));
                Some(va.min(vb) as i64)
            }
            Op::Max(a, b) => {
                if node.ty.is_float() {
                    return None;
                }
                let va = node.ty.cast_i128(i128::from(c(*a)?));
                let vb = node.ty.cast_i128(i128::from(c(*b)?));
                Some(va.max(vb) as i64)
            }
            Op::Cmp(k, a, b) => {
                if self.func.nodes[*a].ty.is_float() {
                    return None;
                }
                let (x, y) = (c(*a)?, c(*b)?);
                let hit = match k {
                    CmpKind::Eq => x == y,
                    CmpKind::Ne => x != y,
                    CmpKind::Lt => x < y,
                    CmpKind::Le => x <= y,
                    CmpKind::Gt => x > y,
                    CmpKind::Ge => x >= y,
                    CmpKind::Ult => (x as u64) < (y as u64),
                    CmpKind::Ule => (x as u64) <= (y as u64),
                    CmpKind::Ugt => (x as u64) > (y as u64),
                    CmpKind::Uge => (x as u64) >= (y as u64),
                };
                Some(i64::from(hit))
            }
            Op::Select { cond, t_val, f_val } => {
                if c(*cond)? != 0 {
                    c(*t_val)
                } else {
                    c(*f_val)
                }
            }
            Op::Cast { val, to, .. } => Some(to.cast_i64(c(*val)?)),
            Op::Fma(a, b, c_id) => {
                if node.ty.is_float() {
                    None
                } else {
                    Some(c(*a)?.wrapping_mul(c(*b)?).wrapping_add(c(*c_id)?))
                }
            }
            _ => None,
        }
    }
}

pub(super) fn lookup_env(
    env: &BTreeMap<NodeId, String>,
    id: NodeId,
    user: NodeId,
) -> Result<String, TvError> {
    env.get(&id).cloned().ok_or_else(|| {
        TvError::InvalidIr(format!(
            "node {user} references undefined operand node {id}"
        ))
    })
}

/// Compares two outputs at their canonical return type bit width.
#[must_use]
pub fn return_values_equal(src_expr: &str, tgt_expr: &str, ty: ElemTy) -> String {
    let bits = ty.bits();
    if ty == ElemTy::Bool {
        smt_and(&[
            bveq(&extract(0, 0, src_expr), &extract(0, 0, tgt_expr)),
            bveq(&extract(7, 1, tgt_expr), "#b0000000"),
        ])
    } else if bits == 0 || bits >= 64 {
        bveq(src_expr, tgt_expr)
    } else {
        let hi = u16::from(bits - 1);
        bveq(&extract(hi, 0, src_expr), &extract(hi, 0, tgt_expr))
    }
}
