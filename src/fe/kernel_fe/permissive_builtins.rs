//! Builtin Rust method, `NonZero*`, saturating/checked/wrapping, and bitmask shift lowering.

use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, NodeId, Op, RegionId};

use super::super::lexer::{Cur, Tok, parse_nonzero_name};
use super::super::shared::{
    PartialOp, RvsdgEmit, const_int_through_cast, emit_euclid_div_rem, emit_guarded_partial_gamma,
    emit_saturating_op, new_gamma_pair,
};
use super::{PBind, PVal, PermLowerer};

impl<'a> PermLowerer<'a> {
    pub(super) fn try_lower_permissive_method(
        &mut self,
        reg: RegionId,
        name: &str,
        rn: NodeId,
        rty: ElemTy,
        arg_nodes: &[NodeId],
    ) -> Result<Option<PVal>, FrontendError> {
        if name == "get" && arg_nodes.is_empty() && self.lookup_nonzero_guard(rn).is_some() {
            return Ok(Some(PVal::Scalar(rn, rty)));
        }
        if arg_nodes.is_empty()
            && let Some(res) = self.try_lower_endian_to_bytes(reg, name, rn, rty)
        {
            return Ok(Some(res));
        }
        if rty.is_float() || matches!(name, "rotate_left" | "rotate_right" | "unsigned_abs") {
            if let Some(res) =
                self.try_lower_pure_float_or_int_method(reg, name, rn, rty, arg_nodes)
            {
                return Ok(Some(res));
            }
        }
        match super::super::gpu_builtins::try_lower_gpu_method(
            self.func,
            reg,
            &mut self.mem,
            name,
            rn,
            rty,
            arg_nodes,
        ) {
            Ok(Some(super::super::shared::ExprVal::Scalar(n, t))) => {
                return Ok(Some(PVal::Scalar(n, t)));
            }
            Ok(Some(_)) | Ok(None) => {}
            Err(e) => return Err(e),
        }
        let a0 = |i: usize| arg_nodes.get(i).copied().unwrap_or(rn);
        let pure = match name {
            "wrapping_add" | "checked_add" if !arg_nodes.is_empty() => {
                Some((Op::Add(rn, self.coerce(reg, a0(0), rty)), rty))
            }
            "wrapping_sub" | "checked_sub" if !arg_nodes.is_empty() => {
                Some((Op::Sub(rn, self.coerce(reg, a0(0), rty)), rty))
            }
            "wrapping_mul" | "checked_mul" if !arg_nodes.is_empty() => {
                Some((Op::Mul(rn, self.coerce(reg, a0(0), rty)), rty))
            }
            "wrapping_neg" => Some((Op::Neg(rn), rty)),
            "wrapping_shl" | "wrapping_shr" if !arg_nodes.is_empty() => {
                let sh = self.func.emit_masked_shift(
                    reg,
                    &mut self.mem,
                    rty,
                    rn,
                    a0(0),
                    name == "wrapping_shl",
                );
                return Ok(Some(PVal::Scalar(sh, rty)));
            }
            "saturating_add" | "saturating_sub" | "saturating_mul" if !arg_nodes.is_empty() => {
                let b = self.coerce(reg, a0(0), rty);
                return Ok(Some(PVal::Scalar(
                    emit_saturating_op(self.func, reg, name, rty, rn, b),
                    rty,
                )));
            }
            "checked_div" | "checked_rem" if !arg_nodes.is_empty() => {
                let d = self.coerce(reg, a0(0), rty);
                let z = self.push(reg, rty, Op::ConstInt(0));
                let cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ne, d, z));
                let id = emit_guarded_partial_gamma(
                    self.func,
                    reg,
                    cond,
                    rn,
                    d,
                    rty,
                    PartialOp::from_checked_method(name),
                    &mut self.mem,
                );
                return Ok(Some(PVal::Scalar(id, rty)));
            }
            "checked_shl" | "checked_shr" if !arg_nodes.is_empty() => {
                let s32 = self.coerce(reg, a0(0), ElemTy::U32);
                let w = self.push(reg, ElemTy::U32, Op::ConstInt(i64::from(rty.bits())));
                let cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, s32, w));
                let id = emit_guarded_partial_gamma(
                    self.func,
                    reg,
                    cond,
                    rn,
                    s32,
                    rty,
                    PartialOp::from_checked_method(name),
                    &mut self.mem,
                );
                return Ok(Some(PVal::Scalar(id, rty)));
            }
            "abs" => Some((Op::Abs(rn), rty)),
            "min" if !arg_nodes.is_empty() => {
                let b = self.coerce(reg, a0(0), rty);
                if rty.is_float() {
                    return Ok(Some(PVal::Scalar(
                        crate::fe::kernel_fe::shared::emit_float_minmax(
                            self.func, reg, rn, b, rty, true,
                        ),
                        rty,
                    )));
                }
                Some((Op::Min(rn, b), rty))
            }
            "max" if !arg_nodes.is_empty() => {
                let b = self.coerce(reg, a0(0), rty);
                if rty.is_float() {
                    return Ok(Some(PVal::Scalar(
                        crate::fe::kernel_fe::shared::emit_float_minmax(
                            self.func, reg, rn, b, rty, false,
                        ),
                        rty,
                    )));
                }
                Some((Op::Max(rn, b), rty))
            }
            "clamp" if arg_nodes.len() >= 2 => {
                let (lo, hi) = (self.coerce(reg, a0(0), rty), self.coerce(reg, a0(1), rty));
                if rty.is_float() {
                    return Ok(Some(PVal::Scalar(
                        crate::fe::kernel_fe::shared::emit_float_clamp(
                            self.func, reg, rn, lo, hi, rty,
                        ),
                        rty,
                    )));
                }
                let lo_c = self.push(reg, rty, Op::Max(rn, lo));
                Some((Op::Min(lo_c, hi), rty))
            }
            "count_ones" => Some((Op::Popcnt(rn), ElemTy::U32)),
            "trailing_zeros" => Some((Op::Tzcnt(rn), ElemTy::U32)),
            "leading_zeros" => Some((Op::Lzcnt(rn), ElemTy::U32)),
            "sqrt" => Some((Op::FSqrt(rn), rty)),
            "mul_add" if arg_nodes.len() >= 2 => {
                let (b, c) = (self.coerce(reg, a0(0), rty), self.coerce(reg, a0(1), rty));
                Some((Op::Fma(rn, b, c), rty))
            }
            "wrapping_div" | "wrapping_rem" if !arg_nodes.is_empty() => {
                let d = self.coerce(reg, a0(0), rty);
                let g = self.resolve_partial_guard(reg, true, d, rty);
                let is_div = name == "wrapping_div";
                let id = self.push(
                    reg,
                    rty,
                    if is_div {
                        Op::Div(rn, d)
                    } else {
                        Op::Rem(rn, d)
                    },
                );
                if let Some(g) = g {
                    self.bind_guard_if_valid(reg, id, g);
                }
                return Ok(Some(PVal::Scalar(id, rty)));
            }
            "div_euclid" | "rem_euclid" if !arg_nodes.is_empty() => {
                let d = self.coerce(reg, a0(0), rty);
                let g = self.resolve_partial_guard(reg, true, d, rty);
                let id = emit_euclid_div_rem(self.func, reg, rty, rn, d, name == "div_euclid", g);
                return Ok(Some(PVal::Scalar(id, rty)));
            }
            _ => None,
        };
        Ok(pure.map(|(op, ot)| PVal::Scalar(self.push(reg, ot, op), ot)))
    }

    pub(super) fn try_lower_nonzero_path_call(
        &mut self,
        reg: RegionId,
        path: &[String],
        args: &[PVal],
    ) -> Option<PVal> {
        if !path.iter().any(|s| s.starts_with("NonZero")) || args.len() != 1 {
            return None;
        }
        let last = path.last().map_or("", String::as_str);
        let (raw_v, raw_ty) = args[0].as_scalar_or_push(self.func, reg);
        let ty = path
            .iter()
            .find_map(|s| parse_nonzero_name(s))
            .unwrap_or(raw_ty);
        let v = self.coerce(reg, raw_v, ty);
        if last == "new_unchecked" {
            let sa = self.func.sassert_div_zero(reg, &mut self.mem, v);
            self.nonzero_guards.insert(v, sa);
            return Some(PVal::Scalar(v, ty));
        }
        (last == "new").then_some(PVal::Scalar(v, ty))
    }

    pub(super) fn resolve_partial_guard(
        &mut self,
        reg: RegionId,
        is_div: bool,
        rhs: NodeId,
        lhs_ty: ElemTy,
    ) -> Option<NodeId> {
        if is_div {
            self.lookup_nonzero_guard(rhs).or(self.guard)
        } else {
            self.guard.or_else(|| {
                self.func
                    .bitmask_shift_guard(reg, &mut self.mem, rhs, lhs_ty)
            })
        }
    }

    pub(super) fn record_nonzero_from_cond(&mut self, cond: NodeId, guard: NodeId) {
        match self.func.nodes[cond].op {
            Op::Cmp(CmpKind::Ne, a, b) => {
                if const_int_through_cast(self.func, b) == Some(0) {
                    self.nonzero_guards.insert(a, guard);
                } else if const_int_through_cast(self.func, a) == Some(0) {
                    self.nonzero_guards.insert(b, guard);
                }
            }
            Op::Cmp(CmpKind::Gt | CmpKind::Ugt, a, b)
                if const_int_through_cast(self.func, b) == Some(0) =>
            {
                self.nonzero_guards.insert(a, guard);
            }
            Op::Cmp(CmpKind::Ge | CmpKind::Uge, a, b)
                if const_int_through_cast(self.func, b).is_some_and(|k| k >= 1) =>
            {
                self.nonzero_guards.insert(a, guard);
            }
            Op::BitAnd(l, r) => {
                self.record_nonzero_from_cond(l, guard);
                self.record_nonzero_from_cond(r, guard);
            }
            _ => {}
        }
    }

    pub(super) fn lookup_nonzero_guard(&self, mut n: NodeId) -> Option<NodeId> {
        for _ in 0..3 {
            if let Some(&g) = self.nonzero_guards.get(&n) {
                return Some(g);
            }
            match self.func.nodes[n].op {
                Op::Cast { val, to, .. } if to.bits() >= self.func.nodes[val].ty.bits() => n = val,
                _ => return None,
            }
        }
        None
    }

    pub(super) fn dynamic_not_exited(&mut self, reg: RegionId) -> Option<NodeId> {
        if let Some(raw_cond) = self.pending_neg_cond.take() {
            return Some(super::float::emit_neg_bool_guard(
                self.func, reg, raw_cond, 0,
            ));
        }
        let mut active = Vec::new();
        for key in ["__broke", "__ret_flag"] {
            if let Some(PBind::Scalar(n, _)) = self.vars.get(key)
                && !matches!(self.func.nodes[*n].op, Op::ConstInt(0))
            {
                active.push(*n);
            }
        }
        let mut flag = *active.first()?;
        for &other in &active[1..] {
            flag = self.push(reg, ElemTy::Bool, Op::BitOr(flag, other));
        }
        let z = self.push(reg, ElemTy::Bool, Op::ConstInt(0));
        Some(self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, flag, z)))
    }

    pub(super) fn guard_remaining_block(
        &mut self,
        reg: RegionId,
        not_exited: NodeId,
        c: &mut Cur<'_>,
        require_braces: bool,
    ) -> Result<PVal, FrontendError> {
        let snap = self.snap();
        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (_, _, mut outs0) = self.seed(br0, &snap);
        let mut sub1 = self.spawn_gamma(br1, &snap);
        let tail = sub1.lower_block_inner(br1, c, false, require_braces)?;
        let mut outs1 = sub1.snap_out(&snap, &sub1.vars, sub1.mem);
        let mut tys: Vec<ElemTy> = snap.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        let val_ty = if let PVal::Scalar(n, t) = tail
            && t != ElemTy::Ptr
        {
            let z_op = if t.is_float() {
                Op::ConstF32(0)
            } else {
                Op::ConstInt(0)
            };
            outs0.push(self.push(br0, t, z_op));
            outs1.push(n);
            tys.push(t);
            Some(t)
        } else {
            None
        };
        self.func.set_results(br0, outs0);
        self.func.set_results(br1, outs1);
        let projs = self.emit_gamma(reg, not_exited, &snap, [br0, br1], tys);
        Ok(val_ty.map_or(PVal::Unit, |vt| PVal::Scalar(projs[snap.len() + 1], vt)))
    }
}

pub(super) fn has_nested_return_tok(toks: &[Tok]) -> bool {
    let mut depth = 0usize;
    for t in toks {
        if t.is_sym("{") {
            depth += 1;
        } else if t.is_sym("}") {
            depth = depth.saturating_sub(1);
        } else if t.is_kw("return") && depth > 1 {
            return true;
        }
    }
    false
}

pub(super) fn should_guard_remaining_block(
    c: &Cur<'_>,
    require_braces: bool,
    in_loop: bool,
) -> bool {
    let mut pos = c.pos;
    while pos < c.toks.len() {
        if c.toks[pos].is_sym(";") {
            pos += 1;
        } else if require_braces && c.toks[pos].is_sym("}") {
            return false;
        } else {
            break;
        }
    }
    if pos >= c.toks.len() {
        return false;
    }
    if in_loop {
        return true;
    }
    for t in &c.toks[pos..] {
        if require_braces && t.is_sym("}") {
            break;
        }
        match t {
            Tok::Sym(s)
                if matches!(
                    s.as_str(),
                    ";" | "="
                        | "+="
                        | "-="
                        | "*="
                        | "/="
                        | "%="
                        | "|="
                        | "&="
                        | "^="
                        | "!"
                        | "("
                        | "["
                ) =>
            {
                return true;
            }
            Tok::Id(k)
                if matches!(
                    k.as_str(),
                    "if" | "match" | "for" | "while" | "loop" | "return" | "let"
                ) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}
