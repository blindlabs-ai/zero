//! Pure IEEE-754 floating-point constants, predicates, bitcasts, and pure integer
//! rotations/unsigned_abs lowering for Tier-C (`zero-opt` / `zero-tcb` safe, zero `HostEffect`).

use crate::ir::{CmpKind, ElemTy, NodeId, Op, RegionId};

use super::super::shared::RvsdgEmit;
use super::{PVal, PermLowerer};

impl<'a> PermLowerer<'a> {
    /// Lowers associated IEEE-754 constants (`f32::NAN`, `f64::INFINITY`, etc.)
    /// directly to `Op::ConstF32` / `Op::ConstF64` without emitting `Op::HostEffect`.
    pub(super) fn try_lower_float_const(&mut self, reg: RegionId, path: &[String]) -> Option<PVal> {
        if path.len() != 2 {
            return None;
        }
        let ty = ElemTy::from_rust_name(&path[0])?;
        let name = path[1].as_str();
        match ty {
            ElemTy::F32 => {
                let val = match name {
                    "NAN" => f32::NAN,
                    "INFINITY" => f32::INFINITY,
                    "NEG_INFINITY" => f32::NEG_INFINITY,
                    "MAX" => f32::MAX,
                    "MIN" => f32::MIN,
                    "MIN_POSITIVE" => f32::MIN_POSITIVE,
                    "EPSILON" => f32::EPSILON,
                    _ => return None,
                };
                Some(PVal::Scalar(
                    self.push(reg, ElemTy::F32, Op::ConstF32(val.to_bits())),
                    ElemTy::F32,
                ))
            }
            ElemTy::F64 => {
                let val = match name {
                    "NAN" => f64::NAN,
                    "INFINITY" => f64::INFINITY,
                    "NEG_INFINITY" => f64::NEG_INFINITY,
                    "MAX" => f64::MAX,
                    "MIN" => f64::MIN,
                    "MIN_POSITIVE" => f64::MIN_POSITIVE,
                    "EPSILON" => f64::EPSILON,
                    _ => return None,
                };
                Some(PVal::Scalar(
                    self.push(reg, ElemTy::F64, Op::ConstF64(val.to_bits())),
                    ElemTy::F64,
                ))
            }
            _ => None,
        }
    }

    /// Lowers `f32::from_bits(u32)` and `f64::from_bits(u64)` to pure IEEE-754 bitcast `Op::Cast`.
    pub(super) fn try_lower_float_path_call(
        &mut self,
        reg: RegionId,
        path: &[String],
        arg_nodes: &[NodeId],
    ) -> Option<PVal> {
        if path.len() != 2 || path[1] != "from_bits" || arg_nodes.len() != 1 {
            return None;
        }
        let to = ElemTy::from_rust_name(&path[0])?;
        let (bits_ty, fty) = match to {
            ElemTy::F32 => (ElemTy::U32, ElemTy::F32),
            ElemTy::F64 => (ElemTy::U64, ElemTy::F64),
            _ => return None,
        };
        let u = self.coerce(reg, arg_nodes[0], bits_ty);
        let id = self.push(
            reg,
            fty,
            Op::Cast {
                val: u,
                to: fty,
                signed: false,
            },
        );
        Some(PVal::Scalar(id, fty))
    }

    /// Lowers pure IEEE-754 predicates/ops (`is_nan`, `is_finite`, `is_infinite`,
    /// `is_normal`, `is_sign_positive`, `is_sign_negative`, `to_bits`, `sqrt`,
    /// `mul_add`, `abs`) and pure integer `rotate_left` / `rotate_right` / `unsigned_abs`.
    pub(super) fn try_lower_pure_float_or_int_method(
        &mut self,
        reg: RegionId,
        name: &str,
        rn: NodeId,
        rty: ElemTy,
        arg_nodes: &[NodeId],
    ) -> Option<PVal> {
        if rty.is_float() {
            return self.try_lower_float_method(reg, name, rn, rty, arg_nodes);
        }
        match name {
            "rotate_left" | "rotate_right" if arg_nodes.len() == 1 && rty.is_int() => {
                let uty = unsigned_int_ty_for(rty)?;
                let w = i64::from(rty.bits().max(1));
                let ux = self.coerce(reg, rn, uty);
                let n32 = self.coerce(reg, arg_nodes[0], ElemTy::U32);
                let mask = self.push(reg, ElemTy::U32, Op::ConstInt(w - 1));
                let s = self.push(reg, ElemTy::U32, Op::BitAnd(n32, mask));
                let w_c = self.push(reg, ElemTy::U32, Op::ConstInt(w));
                let diff = self.push(reg, ElemTy::U32, Op::Sub(w_c, s));
                let inv = self.push(reg, ElemTy::U32, Op::BitAnd(diff, mask));
                let p1 = self.push_masked_shift(reg, uty, ux, s, name == "rotate_left");
                let p2 = self.push_masked_shift(reg, uty, ux, inv, name != "rotate_left");
                let res = self.push(reg, uty, Op::BitOr(p1, p2));
                let out = self.coerce(reg, res, rty);
                Some(PVal::Scalar(out, rty))
            }
            "unsigned_abs" if arg_nodes.is_empty() && rty.is_int() && rty != ElemTy::Bool => {
                let uty = unsigned_int_ty_for(rty)?;
                if rty.is_unsigned() {
                    return Some(PVal::Scalar(rn, uty));
                }
                let z = self.push(reg, rty, Op::ConstInt(0));
                let is_neg = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Lt, rn, z));
                let neg = self.push(reg, rty, Op::Neg(rn));
                let mag = self.push(
                    reg,
                    rty,
                    Op::Select {
                        cond: is_neg,
                        t_val: neg,
                        f_val: rn,
                    },
                );
                let out = self.push(
                    reg,
                    uty,
                    Op::Cast {
                        val: mag,
                        to: uty,
                        signed: false,
                    },
                );
                Some(PVal::Scalar(out, uty))
            }
            _ => None,
        }
    }

    fn push_masked_shift(
        &mut self,
        reg: RegionId,
        ty: ElemTy,
        lhs: NodeId,
        cnt: NodeId,
        is_shl: bool,
    ) -> NodeId {
        let sa = self.func.sassert_shift_bounds(reg, &mut self.mem, cnt, ty.bits());
        let op = if is_shl {
            Op::Shl(lhs, cnt)
        } else {
            Op::Ushr(lhs, cnt)
        };
        let id = self.push(reg, ty, op);
        self.func.bind_proof_guard(reg, id, sa);
        id
    }

    fn try_lower_float_method(
        &mut self,
        reg: RegionId,
        name: &str,
        rn: NodeId,
        rty: ElemTy,
        arg_nodes: &[NodeId],
    ) -> Option<PVal> {
        let (bits_ty, abs_mask, exp_mask, min_pos_bits) = if rty == ElemTy::F64 {
            (
                ElemTy::U64,
                0x7fff_ffff_ffff_ffff_u64 as i64,
                0x7ff0_0000_0000_0000_u64 as i64,
                f64::MIN_POSITIVE.to_bits() as i64,
            )
        } else {
            (
                ElemTy::U32,
                0x7fff_ffff_i64,
                0x7f80_0000_i64,
                i64::from(f32::MIN_POSITIVE.to_bits()),
            )
        };
        let to_bits = |me: &mut Self| -> NodeId {
            me.push(
                reg,
                bits_ty,
                Op::Cast {
                    val: rn,
                    to: bits_ty,
                    signed: false,
                },
            )
        };
        match name {
            // Exact IEEE-754 bitmask predicates: bit-exact for qNaN, sNaN, +-Inf, +-0, subnormals
            // across eval.rs, PackedDbm, zero-tcb, and all backends (zero PF-flag dependency).
            "is_nan" if arg_nodes.is_empty() => {
                let bits = to_bits(self);
                let am = self.push(reg, bits_ty, Op::ConstInt(abs_mask));
                let abs_b = self.push(reg, bits_ty, Op::BitAnd(bits, am));
                let em = self.push(reg, bits_ty, Op::ConstInt(exp_mask));
                Some(PVal::Scalar(
                    self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, abs_b, em)),
                    ElemTy::Bool,
                ))
            }
            "is_infinite" if arg_nodes.is_empty() => {
                let bits = to_bits(self);
                let am = self.push(reg, bits_ty, Op::ConstInt(abs_mask));
                let abs_b = self.push(reg, bits_ty, Op::BitAnd(bits, am));
                let em = self.push(reg, bits_ty, Op::ConstInt(exp_mask));
                Some(PVal::Scalar(
                    self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, abs_b, em)),
                    ElemTy::Bool,
                ))
            }
            "is_finite" if arg_nodes.is_empty() => {
                let bits = to_bits(self);
                let em = self.push(reg, bits_ty, Op::ConstInt(exp_mask));
                let exp_b = self.push(reg, bits_ty, Op::BitAnd(bits, em));
                Some(PVal::Scalar(
                    self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ne, exp_b, em)),
                    ElemTy::Bool,
                ))
            }
            "is_normal" if arg_nodes.is_empty() => {
                let bits = to_bits(self);
                let am = self.push(reg, bits_ty, Op::ConstInt(abs_mask));
                let abs_b = self.push(reg, bits_ty, Op::BitAnd(bits, am));
                let min_b = self.push(reg, bits_ty, Op::ConstInt(min_pos_bits));
                let em = self.push(reg, bits_ty, Op::ConstInt(exp_mask));
                let lo_ok = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Uge, abs_b, min_b));
                let hi_ok = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, abs_b, em));
                Some(PVal::Scalar(
                    self.push(reg, ElemTy::Bool, Op::BitAnd(lo_ok, hi_ok)),
                    ElemTy::Bool,
                ))
            }
            "is_sign_positive" | "is_sign_negative" if arg_nodes.is_empty() => {
                let bits = to_bits(self);
                let sh_val = i64::from(bits_ty.bits() - 1);
                let sh = self.push(reg, ElemTy::U32, Op::ConstInt(sh_val));
                let sign = self.push(reg, bits_ty, Op::Ushr(bits, sh));
                let z = self.push(reg, bits_ty, Op::ConstInt(0));
                let cmp = if name == "is_sign_negative" {
                    CmpKind::Ne
                } else {
                    CmpKind::Eq
                };
                Some(PVal::Scalar(
                    self.push(reg, ElemTy::Bool, Op::Cmp(cmp, sign, z)),
                    ElemTy::Bool,
                ))
            }
            "to_bits" if arg_nodes.is_empty() => Some(PVal::Scalar(to_bits(self), bits_ty)),
            "recip" if arg_nodes.is_empty() => {
                let one = if rty == ElemTy::F64 {
                    self.push(reg, ElemTy::F64, Op::ConstF64(1.0_f64.to_bits()))
                } else {
                    self.push(reg, ElemTy::F32, Op::ConstF32(1.0_f32.to_bits()))
                };
                Some(PVal::Scalar(self.push(reg, rty, Op::Div(one, rn)), rty))
            }
            "abs" if arg_nodes.is_empty() => {
                Some(PVal::Scalar(self.push(reg, rty, Op::Abs(rn)), rty))
            }
            "sqrt" if arg_nodes.is_empty() => {
                Some(PVal::Scalar(self.push(reg, rty, Op::FSqrt(rn)), rty))
            }
            "mul_add" if arg_nodes.len() >= 2 => {
                let b = self.coerce(reg, arg_nodes[0], rty);
                let c = self.coerce(reg, arg_nodes[1], rty);
                Some(PVal::Scalar(self.push(reg, rty, Op::Fma(rn, b, c)), rty))
            }
            _ => None,
        }
    }
}

/// Promotes an untyped float literal constant `n` (`Op::ConstF32` / `Op::ConstF64`) to `to`.
pub(super) fn promote_float_const_if_needed(
    func: &mut crate::ir::Function,
    reg: RegionId,
    n: NodeId,
    to: ElemTy,
) -> Option<NodeId> {
    match (&func.nodes[n].op, to) {
        (Op::ConstF32(bits), ElemTy::F64) => {
            let v = f32::from_bits(*bits) as f64;
            Some(func.push_node(reg, ElemTy::F64, Op::ConstF64(v.to_bits())))
        }
        (Op::ConstF64(bits), ElemTy::F32) => {
            let v = f64::from_bits(*bits) as f32;
            Some(func.push_node(reg, ElemTy::F32, Op::ConstF32(v.to_bits())))
        }
        _ => None,
    }
}

/// Parses a `move? |params| body` closure token slice into `(params, body)`.
pub(super) fn parse_closure_tokens(
    toks: &[super::super::lexer::Tok],
) -> Option<(Vec<super::super::lexer::Tok>, Vec<super::super::lexer::Tok>)> {
    let mut i = usize::from(toks.first().is_some_and(|t| t.is_kw("move")));
    if toks.get(i).is_some_and(|t| t.is_sym("||")) {
        return Some((Vec::new(), toks[i + 1..].to_vec()));
    }
    if !toks.get(i).is_some_and(|t| t.is_sym("|")) {
        return None;
    }
    i += 1;
    let pstart = i;
    let mut depth = 0usize;
    while i < toks.len() {
        if toks[i].is_sym("(") || toks[i].is_sym("[") || toks[i].is_sym("{") {
            depth += 1;
        } else if toks[i].is_sym(")") || toks[i].is_sym("]") || toks[i].is_sym("}") {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && toks[i].is_sym("|") {
            return Some((toks[pstart..i].to_vec(), toks[i + 1..].to_vec()));
        }
        i += 1;
    }
    None
}

/// Extracts `d` when `en` is structurally `st + d` (peeling widening integer casts).
pub(super) fn match_add_offset(
    func: &crate::ir::Function,
    en: NodeId,
    st: NodeId,
) -> Option<NodeId> {
    let peel = |mut id: NodeId| {
        while let Op::Cast { val, to, .. } = func.nodes[id].op
            && matches!(to, ElemTy::U64 | ElemTy::I64)
            && matches!(func.nodes[val].ty, ElemTy::U64 | ElemTy::I64)
        {
            id = val;
        }
        id
    };
    let st_raw = peel(st);
    for cand in [en, peel(en)] {
        if let Op::Add(a, b) = func.nodes[cand].op {
            if a == st || a == st_raw {
                return Some(b);
            }
            if b == st || b == st_raw {
                return Some(a);
            }
        }
    }
    None
}

/// Emits a DBM-transparent boolean negation for early-return `if cond { return; } rest`.
/// Uses `CmpKind::negate` ONLY on integer/bool operands (preserving IEEE-754 NaN semantics
/// on floats) and applies De Morgan's laws to `BitOr`/`BitAnd` so `eval_pred` refines
/// every conjunct directly without an opaque `Cmp(Eq, BitOr(...), 0)` barrier.
pub(super) fn emit_neg_bool_guard(
    func: &mut crate::ir::Function,
    reg: RegionId,
    cond: NodeId,
    depth: u8,
) -> NodeId {
    if depth >= 6 {
        let z = func.push_node(reg, ElemTy::Bool, Op::ConstInt(0));
        return func.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, cond, z));
    }
    let op = func.nodes[cond].op.clone();
    match op {
        Op::Cmp(k, a, b)
            if func.nodes[a].ty.is_int() && func.nodes[b].ty.is_int() =>
        {
            func.push_node(reg, ElemTy::Bool, Op::Cmp(k.negate(), a, b))
        }
        Op::BitOr(a, b) if func.nodes[cond].ty == ElemTy::Bool => {
            let na = emit_neg_bool_guard(func, reg, a, depth + 1);
            let nb = emit_neg_bool_guard(func, reg, b, depth + 1);
            func.push_node(reg, ElemTy::Bool, Op::BitAnd(na, nb))
        }
        Op::BitAnd(a, b) if func.nodes[cond].ty == ElemTy::Bool => {
            let na = emit_neg_bool_guard(func, reg, a, depth + 1);
            let nb = emit_neg_bool_guard(func, reg, b, depth + 1);
            func.push_node(reg, ElemTy::Bool, Op::BitOr(na, nb))
        }
        Op::BitNot(x) if func.nodes[cond].ty == ElemTy::Bool => x,
        Op::ConstInt(0) => func.push_node(reg, ElemTy::Bool, Op::ConstInt(1)),
        Op::ConstInt(_) => func.push_node(reg, ElemTy::Bool, Op::ConstInt(0)),
        _ => {
            let z = func.push_node(reg, ElemTy::Bool, Op::ConstInt(0));
            func.push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, cond, z))
        }
    }
}

fn unsigned_int_ty_for(ty: ElemTy) -> Option<ElemTy> {
    match ty {
        ElemTy::U8 | ElemTy::I8 => Some(ElemTy::U8),
        ElemTy::U16 | ElemTy::I16 => Some(ElemTy::U16),
        ElemTy::U32 | ElemTy::I32 => Some(ElemTy::U32),
        ElemTy::U64 | ElemTy::I64 => Some(ElemTy::U64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::parse_rust_fn_permissive;

    #[test]
    fn permissive_float_recip_f32_and_f64() {
        let f32_fn = parse_rust_fn_permissive("pub fn k(x: f32) -> f32 { x.recip() }").unwrap();
        let r1 = f32_fn
            .eval(&[i64::from(3.0_f32.to_bits())], &mut [])
            .unwrap()[0] as u32;
        let r2 = f32_fn
            .eval(&[i64::from(5.0_f32.to_bits())], &mut [])
            .unwrap()[0] as u32;
        assert_eq!(r1, 3.0_f32.recip().to_bits());
        assert_ne!(r1, r2);

        let f64_fn = parse_rust_fn_permissive("pub fn k(x: f64) -> f64 { x.recip() }").unwrap();
        let d1 = f64_fn.eval(&[3.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        let d2 = f64_fn.eval(&[7.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        assert_eq!(d1, 3.0_f64.recip().to_bits());
        assert_ne!(d1, d2);
        assert_ne!(d1, (3.0_f32.recip() as f64).to_bits());
    }
}
