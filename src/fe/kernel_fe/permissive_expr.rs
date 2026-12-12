//! Expression, indexing, method/macro/call, and HostEffect lowering for Tier-C.

use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, NodeId, ObligationKind, Op, RegionId};

use super::super::lexer::{
    Cur, MAX_FE_NESTING_DEPTH, PTy, Tok, analyze_type_tokens, is_pure_bool_rhs,
    split_top_level_limit, split_top_level_range,
};
use super::super::shared::{
    RvsdgEmit, coerce_node, emit_bounds_check, emit_subslice_bound_assert, ensure_bool,
    new_gamma_pair, push_cast, push_load_guarded, try_binop_ir,
};
use super::ctrl::IterReduceKind;
use super::{PBind, PVal, PermLowerer, SliceIterChain, SliceLegSpec};

impl<'a> PermLowerer<'a> {
    pub(super) fn expr(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        min_bp: u8,
        allow_struct: bool,
    ) -> Result<PVal, FrontendError> {
        self.expr_tagged(reg, c, min_bp, allow_struct)
            .map(|(v, _)| v)
    }

    fn expr_tagged(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        min_bp: u8,
        allow_struct: bool,
    ) -> Result<(PVal, bool), FrontendError> {
        self.with_depth(|me| me.expr_impl(reg, c, min_bp, allow_struct))
    }

    fn expr_impl(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        min_bp: u8,
        allow_struct: bool,
    ) -> Result<(PVal, bool), FrontendError> {
        let (mut lhs, mut lhs_untyped) = self.prefix(reg, c, allow_struct)?;
        while c.eat_k("as") {
            lhs_untyped = false;
            let (n, _) = lhs.as_scalar_or_push(self.func, reg);
            let to = match analyze_type_tokens(&c.read_cast_type()) {
                PTy::Scalar(e) => e,
                _ => ElemTy::U64,
            };
            lhs = PVal::Scalar(push_cast(self.func, reg, n, to), to);
        }
        loop {
            let Some((op, l_bp, r_bp)) = c.peek_binop() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            c.pos += 1;
            if op == "&&" || op == "||" {
                lhs_untyped = false;
                if is_pure_bool_rhs(c.toks, c.pos, r_bp, true) {
                    let (ln_raw, lt) = lhs.as_scalar_or_push(self.func, reg);
                    let ln = self.to_bool(reg, ln_raw, lt);
                    let (rn_raw, rt) = self
                        .expr(reg, c, r_bp, allow_struct)?
                        .as_scalar_or_push(self.func, reg);
                    let rn = self.to_bool(reg, rn_raw, rt);
                    let comb = if op == "&&" {
                        Op::BitAnd(ln, rn)
                    } else {
                        Op::BitOr(ln, rn)
                    };
                    lhs = PVal::Scalar(self.push(reg, ElemTy::Bool, comb), ElemTy::Bool);
                } else {
                    lhs = self.lower_short_circuit(reg, c, lhs, &op, r_bp, allow_struct)?;
                }
                continue;
            }
            let (mut ln, lty) = lhs.as_scalar_or_push(self.func, reg);
            let (rn, rty) = self
                .expr_tagged(reg, c, r_bp, allow_struct)?
                .0
                .as_scalar_or_push(self.func, reg);
            let eff_ty = if lhs_untyped
                && !matches!(op.as_str(), "<<" | ">>")
                && rty.is_int()
                && rty != ElemTy::I64
                && rty != ElemTy::Bool
            {
                ln = match self.func.nodes[ln].op {
                    Op::ConstInt(v) => self.push(reg, rty, Op::ConstInt(v)),
                    _ => self.coerce(reg, ln, rty),
                };
                rty
            } else {
                lty
            };
            let ot = if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
                ElemTy::Bool
            } else {
                eff_ty
            };
            lhs = PVal::Scalar(self.binop(reg, &op, ln, rn, eff_ty), ot);
            lhs_untyped = false;
        }
        Ok((lhs, lhs_untyped))
    }

    fn lower_short_circuit(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        lhs: PVal,
        op: &str,
        r_bp: u8,
        allow_struct: bool,
    ) -> Result<PVal, FrontendError> {
        let (ln_raw, lt) = lhs.as_scalar_or_push(self.func, reg);
        let ln = self.to_bool(reg, ln_raw, lt);
        let snap = self.snap();
        let [br0, br1] = new_gamma_pair(self.func, reg);
        let eval_br = |me: &mut Self,
                       br: RegionId,
                       c: &mut Cur<'_>,
                       g: Option<NodeId>|
         -> Result<Vec<NodeId>, FrontendError> {
            let (bv, bm, _) = me.seed(br, &snap);
            let mut sub = me.spawn(bv, bm);
            if let Some(gv) = g {
                sub.guard = Some(gv);
            }
            let (rn, rt) = sub
                .expr(br, c, r_bp, allow_struct)?
                .as_scalar_or_push(sub.func, br);
            let rb = sub.to_bool(br, rn, rt);
            let mut out = sub.snap_out(&snap, &sub.vars, sub.mem);
            out.push(rb);
            Ok(out)
        };
        let (r0, r1) = if op == "&&" {
            let (_, _, mut o0) = self.seed(br0, &snap);
            o0.push(self.push(br0, ElemTy::Bool, Op::ConstInt(0)));
            let gh = crate::fe::is_guard_candidate(self.func, ln).then_some(ln);
            (o0, eval_br(self, br1, c, gh)?)
        } else {
            let o0 = eval_br(self, br0, c, None)?;
            let (_, _, mut o1) = self.seed(br1, &snap);
            o1.push(self.push(br1, ElemTy::Bool, Op::ConstInt(1)));
            (o0, o1)
        };
        self.func.set_results(br0, r0);
        self.func.set_results(br1, r1);
        let mut tys: Vec<ElemTy> = snap.iter().map(|v| v.3).collect();
        tys.extend([ElemTy::MemToken, ElemTy::Bool]);
        let projs = self.emit_gamma(reg, ln, &snap, [br0, br1], tys);
        Ok(PVal::Scalar(projs[snap.len() + 1], ElemTy::Bool))
    }

    fn postfix_index(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        lhs: PVal,
    ) -> Result<PVal, FrontendError> {
        let idx_toks = c.read_until_top(&["]"], &[]);
        c.req_s("]")?;
        if let Some((a, b_t, incl)) = split_top_level_range(&idx_toks) {
            let desc = match &lhs {
                PVal::Buf(b, e, _) => Some((*b, *e, None, self.buf_len(reg, *b))),
                PVal::Subslice {
                    buf,
                    elem,
                    start,
                    len,
                } => Some((*buf, *elem, *start, *len)),
                _ => None,
            };
            if let Some(desc) = desc {
                return self.lower_subslice_range(reg, desc, &a, &b_t, incl);
            }
        }
        let idx = if idx_toks.is_empty() {
            self.push(reg, ElemTy::U64, Op::ConstInt(0))
        } else {
            self.expr(reg, &mut Cur::new(&idx_toks), 0, true)?
                .as_scalar_or_push(self.func, reg)
                .0
        };
        if let PVal::Tuple(items) = &lhs
            && let Some(res) = self.index_tuple_val(reg, items, idx)
        {
            return Ok(res);
        }
        if let PVal::Subslice {
            buf,
            elem,
            start,
            len,
        } = lhs
        {
            let load_idx =
                super::slices::checked_subslice_index(self.func, reg, buf, start, len, idx);
            return Ok(PVal::Scalar(
                push_load_guarded(self.func, reg, self.mem, buf, elem, load_idx),
                elem,
            ));
        }
        let (buf, elem, len) = match lhs {
            PVal::Buf(b, e, l) => (b, e, l),
            other => {
                let n = other.as_scalar_or_push(self.func, reg).0;
                self.ensure_dynamic_buf(&format!("dyn_buf_{n}"), ElemTy::I64)
            }
        };
        let chk = self.bounds_check(reg, buf, len, idx);
        Ok(PVal::Scalar(
            push_load_guarded(self.func, reg, self.mem, buf, elem, chk),
            elem,
        ))
    }

    fn lower_subslice_range(
        &mut self,
        reg: RegionId,
        (buf, elem, base_start, outer_len): (u8, ElemTy, Option<NodeId>, NodeId),
        start_toks: &[Tok],
        end_toks: &[Tok],
        incl: bool,
    ) -> Result<PVal, FrontendError> {
        let st_node = if start_toks.is_empty() {
            None
        } else {
            let raw = self
                .expr(reg, &mut Cur::new(start_toks), 0, true)?
                .as_scalar_or_push(self.func, reg)
                .0;
            Some(self.coerce(reg, raw, ElemTy::U64))
        };
        let end_node = if end_toks.is_empty() {
            None
        } else {
            let raw = self
                .expr(reg, &mut Cur::new(end_toks), 0, true)?
                .as_scalar_or_push(self.func, reg)
                .0;
            let mut en = self.coerce(reg, raw, ElemTy::U64);
            if incl {
                let one = self.push(reg, ElemTy::U64, Op::ConstInt(1));
                en = self.push(reg, ElemTy::U64, Op::Add(en, one));
            }
            Some(en)
        };
        match (st_node, end_node) {
            (None, None) => Ok(PVal::Subslice {
                buf,
                elem,
                start: base_start,
                len: outer_len,
            }),
            (None, Some(en)) => {
                emit_subslice_bound_assert(self.func, reg, buf, en, outer_len, &mut self.mem);
                Ok(PVal::Subslice {
                    buf,
                    elem,
                    start: base_start,
                    len: en,
                })
            }
            (Some(st), None) => {
                emit_subslice_bound_assert(self.func, reg, buf, st, outer_len, &mut self.mem);
                let len = self.push(reg, ElemTy::U64, Op::Sub(outer_len, st));
                let start =
                    Some(base_start.map_or(st, |b| self.push(reg, ElemTy::U64, Op::Add(b, st))));
                Ok(PVal::Subslice {
                    buf,
                    elem,
                    start,
                    len,
                })
            }
            (Some(st), Some(en)) => {
                let is_zero = crate::ir::util::const_i64(self.func, st) == Some(0);
                if !is_zero {
                    emit_subslice_bound_assert(self.func, reg, buf, st, en, &mut self.mem);
                }
                emit_subslice_bound_assert(self.func, reg, buf, en, outer_len, &mut self.mem);
                let len = if is_zero {
                    en
                } else if let Some(d) = match_add_offset(self.func, en, st) {
                    self.coerce(reg, d, ElemTy::U64)
                } else {
                    self.push(reg, ElemTy::U64, Op::Sub(en, st))
                };
                let start = match (base_start, is_zero) {
                    (None, true) => None,
                    (None, false) => Some(st),
                    (Some(b), true) => Some(b),
                    (Some(b), false) => Some(self.push(reg, ElemTy::U64, Op::Add(b, st))),
                };
                Ok(PVal::Subslice {
                    buf,
                    elem,
                    start,
                    len,
                })
            }
        }
    }

    fn postfix_dot(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        recv: PVal,
    ) -> Result<PVal, FrontendError> {
        if let Some(Tok::Int(idx, _)) = c.peek().cloned() {
            c.pos += 1;
            let u = usize::try_from(idx).unwrap_or(0);
            return Ok(match recv {
                PVal::Tuple(v) => v.get(u).cloned().unwrap_or(PVal::Unit),
                other => {
                    let (n, t) = other.as_scalar_or_push(self.func, reg);
                    PVal::Scalar(self.emit_host_effect(reg, "tuple_field", vec![n], t), t)
                }
            });
        }
        let name = c.id()?;
        let mut turbo_ty: Option<ElemTy> = None;
        if c.eat_s("::") && c.eat_s("<") {
            let ts = c.pos;
            c.skip_angles();
            let end = c.pos.saturating_sub(1).max(ts);
            if let PTy::Scalar(ty) = analyze_type_tokens(&c.toks[ts..end]) {
                turbo_ty = Some(ty);
            }
        }
        if !c.eat_s("(") {
            if let PVal::Buf(b, e, l) = recv {
                return Ok(PVal::Buf(b, e, l));
            }
            let (rn, _) = recv.as_scalar_or_push(self.func, reg);
            if c.at_s("[") {
                let (b, e, l) = self.ensure_dynamic_buf(&format!("field_{name}"), ElemTy::I64);
                return Ok(PVal::Buf(b, e, l));
            }
            return Ok(PVal::Scalar(
                self.emit_host_effect(reg, &format!("field_{name}"), vec![rn], ElemTy::I64),
                ElemTy::I64,
            ));
        }
        if matches!(name.as_str(), "fold" | "any" | "all")
            && let Some(chain) = self.pval_to_iter_chain(reg, &recv, false)
        {
            let call_toks = c.collect_balanced("(", ")");
            if name == "fold" {
                let raw_args = split_top_level_limit(&call_toks, ",", 1);
                if raw_args.len() == 2
                    && let Some((pt, bt)) = parse_closure_tokens(&raw_args[1])
                {
                    return self.lower_iter_reduction(
                        reg,
                        chain,
                        IterReduceKind::Fold(raw_args[0].clone(), pt, bt),
                    );
                }
            }
            if matches!(name.as_str(), "any" | "all")
                && let Some((pt, bt)) = parse_closure_tokens(&call_toks)
            {
                let kind = if name == "any" {
                    IterReduceKind::Any(pt, bt)
                } else {
                    IterReduceKind::All(pt, bt)
                };
                return self.lower_iter_reduction(reg, chain, kind);
            }
            let rn = recv.as_scalar_or_push(self.func, reg).0;
            return Ok(PVal::Scalar(
                self.emit_host_effect(reg, &format!("method_{name}"), vec![rn], ElemTy::I64),
                ElemTy::I64,
            ));
        }
        let args = self.parse_call_args(reg, c)?;
        if args.is_empty()
            && matches!(
                name.as_str(),
                "as_ref" | "as_mut" | "as_slice" | "as_mut_slice"
            )
            && matches!(recv, PVal::Buf(..) | PVal::Subslice { .. })
        {
            return Ok(recv);
        }
        if args.len() == 1 && matches!(name.as_str(), "split_at" | "split_at_mut") {
            let mid = args[0].as_scalar_or_push(self.func, reg).0;
            if let Some(res) = self.lower_split_at(reg, &recv, mid) {
                return Ok(res);
            }
        }
        if args.len() == 1
            && name == "copy_from_slice"
            && let Some(res) = self.lower_copy_from_slice(reg, &recv, &args[0])
        {
            return Ok(res);
        }
        if args.is_empty() {
            if matches!(name.as_str(), "iter" | "iter_mut")
                && let Some(chain) = self.pval_to_iter_chain(reg, &recv, name == "iter_mut")
            {
                return Ok(PVal::Iter(chain));
            }
            if matches!(name.as_str(), "copied" | "cloned")
                && let PVal::Iter(mut chain) = recv
            {
                for leg in &mut chain.legs {
                    leg.is_mut = false;
                }
                return Ok(PVal::Iter(chain));
            }
            if name == "enumerate"
                && let PVal::Iter(mut chain) = recv
            {
                chain.is_enum = true;
                return Ok(PVal::Iter(chain));
            }
            if name == "sum"
                && let Some(chain) = self.pval_to_iter_chain(reg, &recv, false)
            {
                return self.lower_iter_reduction(reg, chain, IterReduceKind::Sum(turbo_ty));
            }
        }
        if name == "zip"
            && args.len() == 1
            && let Some(mut chain) = self.pval_to_iter_chain(reg, &recv, false)
            && let Some(other) = self.pval_to_iter_chain(reg, &args[0], false)
        {
            chain.legs.extend(other.legs);
            return Ok(PVal::Iter(chain));
        }
        let slice_len = match &recv {
            PVal::Buf(buf, ..) if args.is_empty() => Some(self.buf_len(reg, *buf)),
            PVal::Subslice { len, .. } if args.is_empty() => Some(*len),
            PVal::Tuple(items) if args.is_empty() => {
                Some(self.push(reg, ElemTy::U64, Op::ConstInt(items.len() as i64)))
            }
            _ => None,
        };
        if let Some(l) = slice_len {
            if name == "len" {
                return Ok(PVal::Scalar(l, ElemTy::U64));
            }
            if name == "is_empty" {
                let z = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                return Ok(PVal::Scalar(
                    self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, l, z)),
                    ElemTy::Bool,
                ));
            }
        }
        let (rn, rty) = recv.as_scalar_or_push(self.func, reg);
        let arg_nodes: Vec<NodeId> = args
            .iter()
            .map(|a| a.as_scalar_or_push(self.func, reg).0)
            .collect();
        if let Some(res) = self.try_lower_permissive_method(reg, &name, rn, rty, &arg_nodes) {
            return Ok(res);
        }
        let mut all_args = vec![rn];
        all_args.extend(arg_nodes);
        Ok(PVal::Scalar(
            self.emit_host_effect(reg, &format!("method_{name}"), all_args, ElemTy::I64),
            ElemTy::I64,
        ))
    }

    fn prefix(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        allow_struct: bool,
    ) -> Result<(PVal, bool), FrontendError> {
        enum PrefixOp {
            Neg,
            Not,
        }
        let mut ops = Vec::new();
        let mut count = 0u16;
        loop {
            let op = if c.eat_s("-") {
                Some(Some(PrefixOp::Neg))
            } else if c.eat_s("!") {
                Some(Some(PrefixOp::Not))
            } else if c.eat_s("&") {
                let _ = c.eat_k("mut");
                Some(None)
            } else if c.eat_s("*") {
                Some(None)
            } else {
                None
            };
            let Some(kind) = op else { break };
            count += 1;
            if self.depth.saturating_add(count) > MAX_FE_NESTING_DEPTH {
                return Err(FrontendError::new(format!(
                    "frontend nesting depth exceeded (limit {MAX_FE_NESTING_DEPTH})"
                )));
            }
            if let Some(k) = kind {
                ops.push(k);
            }
        }
        let (mut val, mut untyped) = self.postfix(reg, c, allow_struct)?;
        for op in ops.into_iter().rev() {
            let (n, ty) = val.as_scalar_or_push(self.func, reg);
            let id = match op {
                PrefixOp::Neg => {
                    let node_op = match self.func.nodes[n].op {
                        Op::ConstInt(v) => Op::ConstInt(v.wrapping_neg()),
                        _ => {
                            untyped = false;
                            Op::Neg(n)
                        }
                    };
                    self.push(reg, ty, node_op)
                }
                PrefixOp::Not => {
                    untyped = false;
                    if ty == ElemTy::Bool {
                        let z = self.push(reg, ElemTy::Bool, Op::ConstInt(0));
                        self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, n, z))
                    } else {
                        self.push(reg, ty, Op::BitNot(n))
                    }
                }
            };
            val = PVal::Scalar(id, ty);
        }
        Ok((val, untyped))
    }

    fn postfix(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        allow_struct: bool,
    ) -> Result<(PVal, bool), FrontendError> {
        let (mut lhs, mut untyped) = self.primary(reg, c, allow_struct)?;
        loop {
            if c.eat_s(".") {
                untyped = false;
                lhs = self.postfix_dot(reg, c, lhs)?;
            } else if c.eat_s("[") {
                untyped = false;
                lhs = self.postfix_index(reg, c, lhs)?;
            } else if c.eat_s("?") {
                untyped = false;
                let (n, t) = lhs.as_scalar_or_push(self.func, reg);
                lhs = PVal::Scalar(self.emit_host_effect(reg, "try_op", vec![n], t), t);
            } else {
                break;
            }
        }
        Ok((lhs, untyped))
    }

    fn primary(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        allow_struct: bool,
    ) -> Result<(PVal, bool), FrontendError> {
        if c.at_k("if") {
            return self.lower_if(reg, c).map(|v| (v, false));
        }
        if c.at_k("match") {
            return self.lower_match(reg, c).map(|v| (v, false));
        }
        if (c.eat_k("unsafe") && c.at_s("{")) || c.at_s("{") {
            let b = c.block()?;
            return self
                .lower_block(reg, &mut Cur::new(&b), true)
                .map(|v| (v, false));
        }
        if c.eat_k("move") || c.at_s("|") || c.at_s("||") {
            return self.lower_closure(reg, c).map(|v| (v, false));
        }
        if c.eat_s("(") {
            if c.eat_s(")") {
                return Ok((PVal::Unit, false));
            }
            let (first, first_untyped) = self.expr_tagged(reg, c, 0, true)?;
            if c.eat_s(",") {
                let mut items = vec![first];
                while !c.at_s(")") && c.pos < c.toks.len() {
                    items.push(self.expr(reg, c, 0, true)?);
                    if !c.eat_s(",") {
                        break;
                    }
                }
                c.req_s(")")?;
                return Ok((PVal::Tuple(items), false));
            }
            c.req_s(")")?;
            return Ok((first, first_untyped));
        }
        if c.eat_s("[") {
            let (mut elems, mut repeat_len, mut is_repeat) = (Vec::new(), None, false);
            while !c.at_s("]") && c.pos < c.toks.len() {
                elems.push(
                    self.expr(reg, c, 0, true)?
                        .as_scalar_or_push(self.func, reg),
                );
                if c.eat_s(";") {
                    is_repeat = true;
                    let cnt = self
                        .expr(reg, c, 0, true)?
                        .as_scalar_or_push(self.func, reg)
                        .0;
                    if let Op::ConstInt(k) = self.func.nodes[cnt].op
                        && k >= 0
                    {
                        repeat_len = usize::try_from(k).ok();
                    }
                    break;
                }
                if !c.eat_s(",") {
                    break;
                }
            }
            c.req_s("]")?;
            if let Some(inline) = self.try_inline_indexed_array(c, &elems, is_repeat) {
                return Ok((inline, false));
            }
            let ty = elems.first().map_or(ElemTy::I64, |x| x.1);
            let slen = if is_repeat {
                repeat_len
            } else {
                Some(elems.len())
            };
            let (b, e, l) =
                self.ensure_buf_with_len(&format!("arr_{}", self.func.bufs.len()), ty, slen);
            self.init_local_array_buf(reg, b, e, l, &elems, is_repeat);
            return Ok((PVal::Buf(b, e, l), false));
        }
        match c.peek().cloned() {
            Some(Tok::Int(v, opt)) => {
                c.pos += 1;
                let ty = opt.unwrap_or(ElemTy::I64);
                Ok((
                    PVal::Scalar(self.push(reg, ty, Op::ConstInt(v)), ty),
                    opt.is_none(),
                ))
            }
            Some(Tok::F32(b)) => {
                c.pos += 1;
                Ok((PVal::Scalar(self.cf32(reg, b), ElemTy::F32), false))
            }
            Some(Tok::Str) => {
                c.pos += 1;
                Ok((
                    PVal::Scalar(
                        self.emit_host_effect(reg, "str_lit", Vec::new(), ElemTy::I64),
                        ElemTy::I64,
                    ),
                    false,
                ))
            }
            Some(Tok::Id(name)) => {
                c.pos += 1;
                self.lower_ident_prefix(reg, c, name, allow_struct)
                    .map(|v| (v, false))
            }
            _ => {
                c.pos += 1;
                Ok((
                    PVal::Scalar(
                        self.emit_host_effect(reg, "opaque_expr", Vec::new(), ElemTy::I64),
                        ElemTy::I64,
                    ),
                    false,
                ))
            }
        }
    }

    fn lower_ident_prefix(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        name: String,
        allow_struct: bool,
    ) -> Result<PVal, FrontendError> {
        if name == "true" || name == "false" {
            return Ok(PVal::Scalar(self.c_bool(reg, name == "true"), ElemTy::Bool));
        }
        let mut path = vec![name];
        while c.eat_s("::") {
            if c.eat_s("<") {
                c.skip_angles();
            } else if let Ok(seg) = c.id() {
                path.push(seg);
            } else {
                break;
            }
        }
        if c.eat_s("!") {
            return self.lower_macro_call(reg, &path.join("::"), c);
        }
        if c.eat_s("(") {
            return self.lower_path_call(reg, &path, c);
        }
        if allow_struct && c.at_s("{") {
            return self.lower_struct_lit(reg, &path.join("::"), c);
        }
        if path.len() >= 2 {
            if let Some(ty) = ElemTy::from_rust_name(&path[0]) {
                let last = path.last().map_or("", String::as_str);
                if last == "MIN" || last == "MAX" {
                    let dom = ty.natural_domain();
                    let v = if last == "MIN" {
                        dom.lo as i64
                    } else if ty == ElemTy::U64 {
                        u64::MAX as i64
                    } else {
                        dom.hi as i64
                    };
                    return Ok(PVal::Scalar(self.push(reg, ty, Op::ConstInt(v)), ty));
                }
            }
            return Ok(PVal::Scalar(
                self.emit_host_effect(reg, &path.join("::"), Vec::new(), ElemTy::I64),
                ElemTy::I64,
            ));
        }
        let ident = &path[0];
        if let Some(&(cv, ct)) = self.consts.get(ident) {
            return Ok(PVal::Scalar(self.push(reg, ct, Op::ConstInt(cv)), ct));
        }
        match self.vars.get(ident).cloned() {
            Some(b) => Ok(b.to_val()),
            None => Ok(PVal::Scalar(
                self.emit_host_effect(reg, ident, Vec::new(), ElemTy::I64),
                ElemTy::I64,
            )),
        }
    }

    fn lower_closure(&mut self, reg: RegionId, c: &mut Cur<'_>) -> Result<PVal, FrontendError> {
        if !c.eat_s("||") && c.eat_s("|") {
            while c.pos < c.toks.len() && !c.at_s("|") {
                c.pos += 1;
            }
            let _ = c.eat_s("|");
        }
        if c.at_s("{") {
            let _ = c.block()?;
        } else {
            let _ = c.read_until_top(&[",", ")", ";", "]"], &[]);
        }
        Ok(PVal::Scalar(
            self.emit_host_effect(reg, "closure", Vec::new(), ElemTy::I64),
            ElemTy::I64,
        ))
    }

    fn lower_macro_call(
        &mut self,
        reg: RegionId,
        name: &str,
        c: &mut Cur<'_>,
    ) -> Result<PVal, FrontendError> {
        let (open, close) = if c.eat_s("(") {
            ("(", ")")
        } else if c.eat_s("[") {
            ("[", "]")
        } else if c.eat_s("{") {
            ("{", "}")
        } else {
            return Ok(PVal::Scalar(
                self.emit_host_effect(reg, name, Vec::new(), ElemTy::I64),
                ElemTy::I64,
            ));
        };
        let inner = c.collect_balanced(open, close);
        if name == "assert" || name == "debug_assert" {
            if let Ok(v) = self.expr(reg, &mut Cur::new(&inner), 0, true) {
                let (cn, ct) = v.as_scalar_or_push(self.func, reg);
                let b = self.to_bool(reg, cn, ct);
                let sa = self
                    .func
                    .sassert(reg, &mut self.mem, b, ObligationKind::ExplicitAssert);
                self.guard = Some(sa);
                self.record_nonzero_from_cond(b, sa);
                return Ok(PVal::Unit);
            }
        }
        if name == "assert_ne" || name == "debug_assert_ne" {
            let mut sc = Cur::new(&inner);
            if let Ok(lhs) = self.expr(reg, &mut sc, 0, true)
                && sc.eat_s(",")
                && let Ok(rhs) = self.expr(reg, &mut sc, 0, true)
            {
                let (ln, lt) = lhs.as_scalar_or_push(self.func, reg);
                let rn_raw = rhs.as_scalar_or_push(self.func, reg).0;
                let rn = self.coerce(reg, rn_raw, lt);
                let cmp = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ne, ln, rn));
                let sa = self
                    .func
                    .sassert(reg, &mut self.mem, cmp, ObligationKind::ExplicitAssert);
                self.guard = Some(sa);
                self.record_nonzero_from_cond(cmp, sa);
                return Ok(PVal::Unit);
            }
        }
        if name == "vec" {
            let elem = self
                .expr(reg, &mut Cur::new(&inner), 0, true)
                .map_or(ElemTy::I64, |v| v.as_scalar_or_push(self.func, reg).1);
            let (b, e, l) = self.ensure_dynamic_buf(&format!("vec_{}", self.func.bufs.len()), elem);
            return Ok(PVal::Buf(b, e, l));
        }
        let mut arg_nodes = Vec::new();
        for tok in &inner {
            if let Tok::Id(id) = tok
                && let Some(PBind::Scalar(n, _)) = self.vars.get(id)
                && !arg_nodes.contains(n)
                && arg_nodes.len() < 4
            {
                arg_nodes.push(*n);
            }
        }
        Ok(PVal::Scalar(
            self.emit_host_effect(reg, &format!("macro_{name}"), arg_nodes, ElemTy::I64),
            ElemTy::I64,
        ))
    }

    fn lower_path_call(
        &mut self,
        reg: RegionId,
        path: &[String],
        c: &mut Cur<'_>,
    ) -> Result<PVal, FrontendError> {
        if let Some(res) = self.try_lower_endian_from_bytes(reg, path, c)? {
            return Ok(res);
        }
        let args = self.parse_call_args(reg, c)?;
        let arg_nodes: Vec<NodeId> = args
            .iter()
            .map(|a| a.as_scalar_or_push(self.func, reg).0)
            .collect();
        if let Some(res) = self.try_lower_nonzero_path_call(reg, path, &args) {
            return Ok(res);
        }
        if args.len() == 2
            && let Some(last) = path.last().map(String::as_str)
            && matches!(last, "min" | "max")
            && (path.len() == 1 || path.iter().any(|s| matches!(s.as_str(), "cmp" | "Ord")))
        {
            let (an_raw, at) = args[0].as_scalar_or_push(self.func, reg);
            let (bn_raw, bt) = args[1].as_scalar_or_push(self.func, reg);
            let ty = if at == bt {
                at
            } else if matches!(
                (at, bt),
                (ElemTy::U64, ElemTy::I64) | (ElemTy::I64, ElemTy::U64)
            ) {
                ElemTy::U64
            } else {
                at
            };
            let an = self.coerce(reg, an_raw, ty);
            let bn = self.coerce(reg, bn_raw, ty);
            let op = if last == "min" {
                Op::Min(an, bn)
            } else {
                Op::Max(an, bn)
            };
            return Ok(PVal::Scalar(self.push(reg, ty, op), ty));
        }
        if path.len() == 2
            && path[1] == "from"
            && arg_nodes.len() == 1
            && let Some(to) = ElemTy::from_rust_name(&path[0])
        {
            return Ok(PVal::Scalar(
                push_cast(self.func, reg, arg_nodes[0], to),
                to,
            ));
        }
        Ok(PVal::Scalar(
            self.emit_host_effect(reg, &path.join("::"), arg_nodes, ElemTy::I64),
            ElemTy::I64,
        ))
    }

    fn lower_struct_lit(
        &mut self,
        reg: RegionId,
        name: &str,
        c: &mut Cur<'_>,
    ) -> Result<PVal, FrontendError> {
        c.req_s("{")?;
        let mut args = Vec::new();
        while !c.at_s("}") && c.pos < c.toks.len() {
            if c.eat_s("..") {
                args.push(
                    self.expr(reg, c, 0, true)?
                        .as_scalar_or_push(self.func, reg)
                        .0,
                );
                let _ = c.eat_s(",");
                break;
            }
            if matches!(c.peek(), Some(Tok::Id(_))) && c.peek_at(1).is_some_and(|t| t.is_sym(":")) {
                c.pos += 2;
            }
            args.push(
                self.expr(reg, c, 0, true)?
                    .as_scalar_or_push(self.func, reg)
                    .0,
            );
            if !c.eat_s(",") {
                break;
            }
        }
        c.req_s("}")?;
        Ok(PVal::Scalar(
            self.emit_host_effect(reg, &format!("struct_{name}"), args, ElemTy::I64),
            ElemTy::I64,
        ))
    }

    fn parse_call_args(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
    ) -> Result<Vec<PVal>, FrontendError> {
        let mut args = Vec::new();
        while !c.at_s(")") && c.pos < c.toks.len() {
            args.push(self.expr(reg, c, 0, true)?);
            if !c.eat_s(",") {
                break;
            }
        }
        c.req_s(")")?;
        Ok(args)
    }

    pub(super) fn bounds_check(
        &mut self,
        reg: RegionId,
        buf: u8,
        slen: Option<usize>,
        idx: NodeId,
    ) -> NodeId {
        emit_bounds_check(self.func, reg, buf, slen, idx, true)
    }
    pub(super) fn coerce(&mut self, reg: RegionId, n: NodeId, to: ElemTy) -> NodeId {
        coerce_node(self.func, reg, n, to)
    }
    pub(super) fn to_bool(&mut self, reg: RegionId, n: NodeId, ty: ElemTy) -> NodeId {
        ensure_bool(self.func, reg, n, ty, false)
    }
    pub(super) fn binop(
        &mut self,
        reg: RegionId,
        op: &str,
        a: NodeId,
        b_raw: NodeId,
        ty: ElemTy,
    ) -> NodeId {
        let is_partial = matches!(op, "/" | "%" | "<<" | ">>");
        let b = if matches!(op, "<<" | ">>") {
            b_raw
        } else {
            self.coerce(reg, b_raw, ty)
        };
        let guard = is_partial
            .then(|| self.resolve_partial_guard(reg, matches!(op, "/" | "%"), b, ty))
            .flatten();
        let (ir, ot) = try_binop_ir(op, a, b, ty).unwrap_or((Op::Add(a, b), ty));
        let id = self.push(reg, ot, ir);
        if let Some(g) = guard {
            self.bind_guard_if_valid(reg, id, g);
        }
        id
    }

    fn pval_to_iter_chain(
        &mut self,
        reg: RegionId,
        val: &PVal,
        is_mut_call: bool,
    ) -> Option<SliceIterChain> {
        match val {
            PVal::Iter(ch) => Some(ch.clone()),
            PVal::Buf(buf, elem, _) => {
                let len = self.buf_len(reg, *buf);
                let writable = self
                    .func
                    .bufs
                    .get(usize::from(*buf))
                    .is_some_and(|d| d.access != crate::ir::BufAccess::ReadOnly);
                Some(SliceIterChain {
                    legs: vec![SliceLegSpec {
                        buf: *buf,
                        elem: *elem,
                        start: None,
                        len,
                        is_mut: is_mut_call && writable,
                    }],
                    is_enum: false,
                })
            }
            PVal::Subslice {
                buf,
                elem,
                start,
                len,
            } => {
                let writable = self
                    .func
                    .bufs
                    .get(usize::from(*buf))
                    .is_some_and(|d| d.access != crate::ir::BufAccess::ReadOnly);
                Some(SliceIterChain {
                    legs: vec![SliceLegSpec {
                        buf: *buf,
                        elem: *elem,
                        start: *start,
                        len: *len,
                        is_mut: is_mut_call && writable,
                    }],
                    is_enum: false,
                })
            }
            _ => None,
        }
    }
}

fn parse_closure_tokens(toks: &[Tok]) -> Option<(Vec<Tok>, Vec<Tok>)> {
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

fn match_add_offset(func: &crate::ir::Function, en: NodeId, st: NodeId) -> Option<NodeId> {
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
