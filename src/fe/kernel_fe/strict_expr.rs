//! Pratt expression and method lowering for the strict Rust kernel frontend.

use std::collections::BTreeMap;

use crate::fe::FrontendError;
use crate::fe::builder::RvsdgEmit;
use crate::fe::flat_abi::SsaNormalizer;
use crate::ir::{ElemTy, NodeId, Op, RegionId};

use super::lexer::{Cur, MAX_FE_NESTING_DEPTH, Tok, TyAst, check_fe_depth, is_pure_bool_rhs};
use super::shared::{
    Binding, ExprVal, Snap, binop_guarded, emit_bounds_check, new_gamma_pair, push_cast,
    push_load_guarded,
};
use super::{Lowerer, flat_schema};

impl<'a> Lowerer<'a> {
    pub(super) fn expr_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        min_bp: u8,
        allow_struct: bool,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        let next = check_fe_depth(depth)?;
        let mut lhs = self.prefix_at(reg, p, allow_struct, next)?;
        while p.eat_k("as") {
            let n = lhs.scalar()?.0;
            let to = p.scalar_ty().ok_or_else(|| p.err("expected cast type"))?;
            lhs = ExprVal::Scalar(push_cast(self.func, reg, n, to), to);
        }
        loop {
            let Some((op, l_bp, r_bp)) = p.peek_binop() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            p.pos += 1;
            if op == "&&" || op == "||" {
                let ln = lhs.scalar()?.0;
                if is_pure_bool_rhs(p.toks, p.pos, r_bp, false) {
                    let rn = self.expr_at(reg, p, r_bp, false, next)?.scalar()?.0;
                    let comb = if op == "&&" {
                        Op::BitAnd(ln, rn)
                    } else {
                        Op::BitOr(ln, rn)
                    };
                    lhs = ExprVal::Scalar(self.push(reg, ElemTy::Bool, comb), ElemTy::Bool);
                    continue;
                }
                let snap = self.snap();
                let [br0, br1] = new_gamma_pair(self.func, reg);
                let (r0, r1) = if op == "&&" {
                    let (_, _, mut o0) = self.seed(br0, &snap);
                    o0.push(self.push(br0, ElemTy::Bool, Op::ConstInt(0)));
                    let gh = crate::fe::is_guard_candidate(self.func, ln).then_some(ln);
                    (
                        o0,
                        self.short_circuit_rhs_at(br1, &snap, p, r_bp, gh, next)?,
                    )
                } else {
                    let r_f = self.short_circuit_rhs_at(br0, &snap, p, r_bp, None, next)?;
                    let (_, _, mut o1) = self.seed(br1, &snap);
                    o1.push(self.push(br1, ElemTy::Bool, Op::ConstInt(1)));
                    (r_f, o1)
                };
                self.func.set_results(br0, r0);
                self.func.set_results(br1, r1);
                let mut tys: Vec<ElemTy> = snap.iter().map(|v| v.3).collect();
                tys.extend([ElemTy::MemToken, ElemTy::Bool]);
                let projs = self.emit_gamma(reg, ln, &snap, [br0, br1], tys);
                lhs = ExprVal::Scalar(projs[snap.len() + 1], ElemTy::Bool);
                continue;
            }
            let (ln, lty) = lhs.scalar()?;
            let rn = self.expr_at(reg, p, r_bp, false, next)?.scalar()?.0;
            let ot = if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
                ElemTy::Bool
            } else {
                lty
            };
            lhs = ExprVal::Scalar(self.binop(reg, &op, ln, rn, lty)?, ot);
        }
        Ok(lhs)
    }

    fn lower_struct_lit_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        name: &str,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        p.req_s("{")?;
        let mut raw = Vec::new();
        while !p.at_s("}") && p.pos < p.toks.len() {
            let fname = p.id()?;
            let (vn, vt) = if p.eat_s(":") {
                self.expr_at(reg, p, 0, false, depth)?.scalar()?
            } else if let Some(Binding::Scalar(n, t)) = self.vars.get(&fname) {
                (*n, *t)
            } else {
                return Err(FrontendError::new(format!("unknown field init `{fname}`")));
            };
            raw.push((fname, (vn, vt)));
            if !p.eat_s(",") {
                break;
            }
        }
        p.req_s("}")?;
        let fields =
            SsaNormalizer::build_struct_fields(self.func, reg, self.env.flat_env, name, raw)?;
        Ok(ExprVal::Struct(name.to_owned(), fields))
    }

    fn prefix_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        allow_struct: bool,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        let mut ops = Vec::new();
        loop {
            let op = if p.eat_s("-") {
                true
            } else if p.eat_s("!") {
                false
            } else {
                break;
            };
            if depth.saturating_add(ops.len() as u16 + 1) > MAX_FE_NESTING_DEPTH {
                return Err(FrontendError::new(format!(
                    "frontend nesting depth exceeded (limit {MAX_FE_NESTING_DEPTH})"
                )));
            }
            ops.push(op);
        }
        let inner_allow = allow_struct && ops.is_empty();
        let mut val = self.postfix_at(reg, p, inner_allow, depth)?;
        for is_neg in ops.into_iter().rev() {
            let (n, ty) = val.scalar()?;
            let id = if is_neg {
                let op = match self.func.nodes[n].op {
                    Op::ConstInt(c) => Op::ConstInt(c.wrapping_neg()),
                    _ => Op::Neg(n),
                };
                self.push(reg, ty, op)
            } else if ty == ElemTy::Bool {
                self.not_bool(reg, n)
            } else {
                self.push(reg, ty, Op::BitNot(n))
            };
            val = ExprVal::Scalar(id, ty);
        }
        Ok(val)
    }

    fn postfix_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        allow_struct: bool,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        let mut lhs = self.primary_at(reg, p, allow_struct, depth)?;
        loop {
            if p.eat_s(".") {
                lhs = if let ExprVal::Struct(_, ref fields) = lhs {
                    let fname = p.id()?;
                    let (nid, ty) = SsaNormalizer::normalize_field_proj(fields, &fname)?;
                    ExprVal::Scalar(nid, ty)
                } else {
                    self.method_at(reg, p, lhs, depth)?
                };
            } else if p.eat_s("[") {
                let idx = self.expr_at(reg, p, 0, false, depth)?.scalar()?.0;
                p.req_s("]")?;
                let Op::BufPtr(buf) = self.func.nodes[lhs.scalar()?.0].op else {
                    return Err(FrontendError::new("indexing non-buffer"));
                };
                let bdecl = &self.func.bufs[usize::from(buf)];
                let (len, elem) = (bdecl.known_len(), bdecl.elem_ty);
                let chk = emit_bounds_check(self.func, reg, buf, len, idx, false);
                lhs = ExprVal::Scalar(
                    push_load_guarded(self.func, reg, self.mem, buf, elem, chk),
                    elem,
                );
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn primary_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        allow_struct: bool,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        if p.at_k("if") {
            return self.lower_if_at(reg, p, false, false, depth);
        }
        if p.eat_s("(") {
            if p.eat_s(")") {
                return Ok(ExprVal::Unit);
            }
            let first = self.expr_at(reg, p, 0, allow_struct, depth)?;
            if p.eat_s(",") {
                let mut items = vec![first.scalar()?];
                while !p.at_s(")") {
                    items.push(self.expr_at(reg, p, 0, false, depth)?.scalar()?);
                    if !p.eat_s(",") {
                        break;
                    }
                }
                p.req_s(")")?;
                return Ok(ExprVal::Tuple(items));
            }
            p.req_s(")")?;
            return Ok(first);
        }
        match p.peek().cloned() {
            Some(Tok::Int(v, opt)) => {
                p.pos += 1;
                let ty = opt.unwrap_or(ElemTy::I64);
                Ok(ExprVal::Scalar(self.push(reg, ty, Op::ConstInt(v)), ty))
            }
            Some(Tok::F32(b)) => {
                p.pos += 1;
                Ok(ExprVal::Scalar(self.cf32(reg, b), ElemTy::F32))
            }
            Some(Tok::Id(name)) => {
                p.pos += 1;
                if name == "true" || name == "false" {
                    return Ok(ExprVal::Scalar(
                        self.c_bool(reg, name == "true"),
                        ElemTy::Bool,
                    ));
                }
                if allow_struct && p.at_s("{") {
                    return self.lower_struct_lit_at(reg, p, &name, depth);
                }
                if p.eat_s("::") {
                    let assoc = p.id()?;
                    let ty = ElemTy::from_rust_name(&name).unwrap_or(ElemTy::I64);
                    let dom = ty.natural_domain();
                    let v = if assoc == "MIN" {
                        dom.lo as i64
                    } else if ty == ElemTy::U64 {
                        u64::MAX as i64
                    } else {
                        dom.hi as i64
                    };
                    return Ok(ExprVal::Scalar(self.push(reg, ty, Op::ConstInt(v)), ty));
                }
                if p.eat_s("(") {
                    let args = p.parse_arg_list(|c| self.expr_at(reg, c, 0, true, depth))?;
                    if !self.env.helpers.contains_key(&name)
                        && args.iter().all(|a| matches!(a, ExprVal::Scalar(..)))
                    {
                        let arg_nodes: Vec<NodeId> = args
                            .iter()
                            .filter_map(|a| match a {
                                ExprVal::Scalar(n, _) => Some(*n),
                                _ => None,
                            })
                            .collect();
                        if let Some(res) = super::gpu_builtins::try_lower_gpu_free_call(
                            self.func,
                            reg,
                            &mut self.mem,
                            &name,
                            &arg_nodes,
                        )? {
                            return Ok(res);
                        }
                    }
                    let (pns, hret, hbody) = self
                        .env
                        .helpers
                        .get(&name)
                        .cloned()
                        .ok_or_else(|| FrontendError::new(format!("unknown fn `{name}`")))?;
                    if pns.len() != args.len() {
                        return Err(FrontendError::new(format!("arity mismatch in `{name}`")));
                    }
                    let mut hvars = BTreeMap::new();
                    for ((pn, pty), arg) in pns.iter().zip(args) {
                        match (pty, arg) {
                            (TyAst::Struct(exp), ExprVal::Struct(got, fields)) if exp == &got => {
                                hvars.insert(pn.clone(), Binding::Struct(got, fields));
                            }
                            (TyAst::Scalar(exp), ExprVal::Scalar(an, _)) => {
                                let node = self.func.coerce(reg, an, *exp);
                                hvars.insert(pn.clone(), Binding::Scalar(node, *exp));
                            }
                            (_, ExprVal::Scalar(an, at)) => {
                                hvars.insert(pn.clone(), Binding::Scalar(an, at));
                            }
                            _ => {
                                return Err(FrontendError::new(format!(
                                    "arg type mismatch calling `{name}`"
                                )));
                            }
                        }
                    }
                    let mut sub = self.spawn(hvars, self.mem);
                    let tail = sub.lower_block_at(reg, &mut Cur::new(&hbody), true, depth)?;
                    let (rv, new_mem) = (sub.ret_vals.take(), sub.mem);
                    self.mem = new_mem;
                    return Ok(match rv {
                        Some(rv) => match hret {
                            TyAst::Struct(sname) => {
                                let schema = flat_schema(self.env.flat_env, &sname)?;
                                let fields = schema
                                    .fields
                                    .iter()
                                    .zip(rv)
                                    .map(|(f, (n, t))| (f.name.clone(), n, t))
                                    .collect();
                                ExprVal::Struct(sname, fields)
                            }
                            _ if rv.len() == 1 => ExprVal::Scalar(rv[0].0, rv[0].1),
                            _ => ExprVal::Tuple(rv),
                        },
                        None => tail,
                    });
                }
                if let Some(&(cv, ct)) = self.env.consts.get(&name) {
                    return Ok(ExprVal::Scalar(self.push(reg, ct, Op::ConstInt(cv)), ct));
                }
                match self.vars.get(&name).cloned() {
                    Some(Binding::Scalar(n, t)) => Ok(ExprVal::Scalar(n, t)),
                    Some(Binding::Buf(id, ..)) => Ok(ExprVal::Scalar(
                        self.push(reg, ElemTy::Ptr, Op::BufPtr(id)),
                        ElemTy::Ptr,
                    )),
                    Some(Binding::Struct(sname, fields)) => Ok(ExprVal::Struct(sname, fields)),
                    None => Err(FrontendError::new(format!("unknown id `{name}`"))),
                }
            }
            other => Err(FrontendError::new(format!("unexpected {other:?}"))),
        }
    }

    fn method_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        recv: ExprVal,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        let m = p.id()?;
        p.req_s("(")?;
        let args = p.parse_arg_list(|c| Ok(self.expr_at(reg, c, 0, false, depth)?.scalar()?.0))?;
        let (rn, rty) = recv.scalar()?;
        if let Some(res) = super::strict_helpers::try_lower_strict_method(
            self.func,
            reg,
            &mut self.mem,
            &m,
            rn,
            rty,
            &args,
        )? {
            return Ok(res);
        }
        if let Some(res) = super::gpu_builtins::try_lower_gpu_method(
            self.func,
            reg,
            &mut self.mem,
            &m,
            rn,
            rty,
            &args,
        )? {
            return Ok(res);
        }
        if m == "len"
            && let Op::BufPtr(buf) = self.func.nodes[rn].op
        {
            super::strict_helpers::req_arity(&m, &args, 0)?;
            return Ok(ExprVal::Scalar(self.buf_len(reg, buf), ElemTy::U64));
        }
        if m == "clamp" {
            super::strict_helpers::req_arity(&m, &args, 2)?;
            let (lo, hi) = (
                self.func.coerce(reg, args[0], rty),
                self.func.coerce(reg, args[1], rty),
            );
            if rty.is_float() {
                return Ok(ExprVal::Scalar(
                    super::shared::emit_float_clamp(self.func, reg, rn, lo, hi, rty),
                    rty,
                ));
            }
            let clamped = self.min_or_max(reg, rn, lo, rty, false);
            return Ok(ExprVal::Scalar(
                self.min_or_max(reg, clamped, hi, rty, true),
                rty,
            ));
        }
        if m == "min" || m == "max" {
            super::strict_helpers::req_arity(&m, &args, 1)?;
            let rhs = self.func.coerce(reg, args[0], rty);
            return Ok(ExprVal::Scalar(
                self.min_or_max(reg, rn, rhs, rty, m == "min"),
                rty,
            ));
        }
        if matches!(
            m.as_str(),
            "count_ones" | "trailing_zeros" | "leading_zeros"
        ) {
            super::strict_helpers::req_arity(&m, &args, 0)?;
            let op = match m.as_str() {
                "count_ones" => Op::Popcnt(rn),
                "trailing_zeros" => Op::Tzcnt(rn),
                _ => Op::Lzcnt(rn),
            };
            let raw = self.push(reg, rty, op);
            let res = if rty == ElemTy::U32 {
                raw
            } else {
                push_cast(self.func, reg, raw, ElemTy::U32)
            };
            return Ok(ExprVal::Scalar(res, ElemTy::U32));
        }
        let mut wrap_narrow = false;
        let (op, ot) = match m.as_str() {
            "wrapping_add" | "wrapping_sub" | "wrapping_mul" => {
                super::strict_helpers::req_arity(&m, &args, 1)?;
                wrap_narrow = rty.bits() < 64;
                let rhs = self.func.coerce(reg, args[0], rty);
                let op = match m.as_str() {
                    "wrapping_add" => Op::Add(rn, rhs),
                    "wrapping_sub" => Op::Sub(rn, rhs),
                    _ => Op::Mul(rn, rhs),
                };
                (op, rty)
            }
            "wrapping_neg" => {
                super::strict_helpers::req_arity(&m, &args, 0)?;
                wrap_narrow = rty.bits() < 64;
                (Op::Neg(rn), rty)
            }
            "abs" => {
                super::strict_helpers::req_arity(&m, &args, 0)?;
                wrap_narrow = rty.bits() < 64;
                (Op::Abs(rn), rty)
            }
            "sqrt" => {
                super::strict_helpers::req_arity(&m, &args, 0)?;
                (Op::FSqrt(rn), ElemTy::F32)
            }
            "mul_add" => {
                super::strict_helpers::req_arity(&m, &args, 2)?;
                (Op::Fma(rn, args[0], args[1]), ElemTy::F32)
            }
            _ => return Err(FrontendError::new(format!("unsupported `.{m}()`"))),
        };
        let raw = self.push(reg, ot, op);
        let res = if wrap_narrow {
            push_cast(self.func, reg, raw, ot)
        } else {
            raw
        };
        Ok(ExprVal::Scalar(res, ot))
    }

    fn min_or_max(
        &mut self,
        reg: RegionId,
        a: NodeId,
        b: NodeId,
        ty: ElemTy,
        is_min: bool,
    ) -> NodeId {
        if ty.is_float() {
            return super::shared::emit_float_minmax(self.func, reg, a, b, ty, is_min);
        }
        self.push(reg, ty, if is_min { Op::Min(a, b) } else { Op::Max(a, b) })
    }

    fn short_circuit_rhs_at(
        &mut self,
        br: RegionId,
        snap: &Snap,
        p: &mut Cur<'_>,
        r_bp: u8,
        guard_hint: Option<NodeId>,
        depth: u16,
    ) -> Result<Vec<NodeId>, FrontendError> {
        let (bv, bm, _) = self.seed(br, snap);
        let mut sub = self.spawn(bv, bm);
        if let Some(g) = guard_hint {
            sub.guard = Some(g);
        }
        let rn = sub.expr_at(br, p, r_bp, false, depth)?.scalar()?.0;
        let mut out = sub.snap_out(snap, &sub.vars, sub.mem);
        out.push(rn);
        Ok(out)
    }

    pub(super) fn binop(
        &mut self,
        reg: RegionId,
        op: &str,
        a: NodeId,
        b: NodeId,
        ty: ElemTy,
    ) -> Result<NodeId, FrontendError> {
        binop_guarded(self.func, reg, &mut self.mem, self.guard, op, a, b, ty)
    }
}
