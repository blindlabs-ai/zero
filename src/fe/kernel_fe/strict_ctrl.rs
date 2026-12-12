//! Control-flow and block lowering for the strict Rust kernel frontend.

use std::collections::BTreeMap;

use crate::fe::FrontendError;
use crate::fe::builder::RvsdgEmit;
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use super::lexer::{Cur, Tok, TyAst, check_fe_depth, parse_strict_ty};
use super::shared::{
    Binding, ExprVal, Snap, emit_bounds_check, emit_gamma_snap, emit_theta_projs, new_gamma_pair,
    push_cast, push_load_guarded, push_store_guarded, range_cmp, seed_snap, snap_out_vars,
    snap_vars,
};
use super::{Lowerer, expr_ret_vals};

impl RvsdgEmit for Lowerer<'_> {
    fn rvsdg_fn(&self) -> &Function {
        self.func
    }
    fn rvsdg_fn_mut(&mut self) -> &mut Function {
        self.func
    }
}

impl<'a> Lowerer<'a> {
    pub(super) fn push(&mut self, r: RegionId, ty: ElemTy, op: Op) -> NodeId {
        self.func.push_node(r, ty, op)
    }
    pub(super) fn snap(&self) -> Snap {
        snap_vars(&self.vars)
    }
    pub(super) fn seed(
        &mut self,
        r: RegionId,
        snap: &Snap,
    ) -> (BTreeMap<String, Binding>, NodeId, Vec<NodeId>) {
        seed_snap(&mut self.func, r, &self.vars, snap)
    }
    pub(super) fn snap_out(
        &self,
        snap: &Snap,
        vars: &BTreeMap<String, Binding>,
        mem: NodeId,
    ) -> Vec<NodeId> {
        snap_out_vars(snap, vars, mem)
    }
    pub(super) fn spawn(&mut self, vars: BTreeMap<String, Binding>, mem: NodeId) -> Lowerer<'_> {
        Lowerer {
            func: self.func,
            env: self.env,
            vars,
            mem,
            ret_vals: None,
            guard: self.guard,
        }
    }
    pub(super) fn emit_gamma(
        &mut self,
        reg: RegionId,
        pred: NodeId,
        snap: &Snap,
        brs: [RegionId; 2],
        tys: Vec<ElemTy>,
    ) -> Vec<NodeId> {
        emit_gamma_snap(
            self.func,
            reg,
            pred,
            snap,
            brs,
            tys,
            &mut self.vars,
            &mut self.mem,
        )
    }

    pub(super) fn lower_block(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        is_fn_body: bool,
    ) -> Result<ExprVal, FrontendError> {
        self.lower_block_at(reg, p, is_fn_body, 0)
    }

    pub(super) fn lower_block_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        is_fn_body: bool,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        let next = check_fe_depth(depth)?;
        p.req_s("{")?;
        let mut last = ExprVal::Unit;
        while !p.at_s("}") && p.pos < p.toks.len() {
            if p.eat_s(";") {
                last = ExprVal::Unit;
            } else if p.eat_k("let") {
                self.lower_let_stmt(reg, p, next)?;
                last = ExprVal::Unit;
            } else if p.eat_k("return") {
                let v = if p.at_s(";") {
                    ExprVal::Unit
                } else {
                    self.expr_at(reg, p, 0, true, next)?
                };
                let _ = p.eat_s(";");
                self.ret_vals = Some(expr_ret_vals(v));
                return Ok(ExprVal::Unit);
            } else if p.at_k("for") || p.at_k("while") {
                self.lower_loop_at(reg, p, next)?;
                last = ExprVal::Unit;
            } else if p.at_k("if") {
                let v = self.lower_if_at(reg, p, true, is_fn_body, next)?;
                if self.ret_vals.is_some() {
                    return Ok(ExprVal::Unit);
                }
                last = if p.eat_s(";") { ExprVal::Unit } else { v };
            } else if let Some(v) = self.try_assign_at(reg, p, next)? {
                last = v;
            } else {
                let e = self.expr_at(reg, p, 0, true, next)?;
                last = if p.eat_s(";") { ExprVal::Unit } else { e };
            }
        }
        p.req_s("}")?;
        Ok(last)
    }

    fn bind_scalar_let(
        &mut self,
        reg: RegionId,
        name: String,
        ann: Option<ElemTy>,
        mut n: NodeId,
        mut ty: ElemTy,
    ) {
        if name == "_" {
            return;
        }
        if let Some(to) = ann
            && to != ty
            && matches!(self.func.nodes[n].op, Op::ConstInt(_))
        {
            n = push_cast(self.func, reg, n, to);
            ty = to;
        }
        self.vars.insert(name, Binding::Scalar(n, ty));
    }

    fn lower_let_stmt(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        depth: u16,
    ) -> Result<(), FrontendError> {
        if p.eat_s("(") {
            let mut names = Vec::new();
            while !p.at_s(")") && p.pos < p.toks.len() {
                let _ = p.eat_k("mut");
                names.push(p.id()?);
                if !p.eat_s(",") {
                    break;
                }
            }
            p.req_s(")")?;
            let ann = if p.eat_s(":") {
                Some(parse_strict_ty(p, self.env.flat_env)?)
            } else {
                None
            };
            p.req_s("=")?;
            let val = self.expr_at(reg, p, 0, true, depth)?;
            p.req_s(";")?;
            if names.is_empty() && matches!(val, ExprVal::Unit) {
                return Ok(());
            }
            let ExprVal::Tuple(items) = val else {
                return Err(FrontendError::new("expected tuple in `let (...)`"));
            };
            if items.len() != names.len() {
                return Err(FrontendError::new("tuple destructuring arity mismatch"));
            }
            let ann_tys = match ann {
                Some(TyAst::Tuple(v)) if v.len() == names.len() => Some(v),
                Some(_) => return Err(FrontendError::new("tuple type annotation mismatch")),
                None => None,
            };
            for (idx, (name, (n, ty))) in names.into_iter().zip(items).enumerate() {
                let item_ann = ann_tys.as_ref().map(|v| v[idx]);
                self.bind_scalar_let(reg, name, item_ann, n, ty);
            }
            return Ok(());
        }
        let _ = p.eat_k("mut");
        let name = p.id()?;
        let ann = if p.eat_s(":") {
            Some(parse_strict_ty(p, self.env.flat_env)?)
        } else {
            None
        };
        p.req_s("=")?;
        let val = self.expr_at(reg, p, 0, true, depth)?;
        p.req_s(";")?;
        if name == "_" {
            return Ok(());
        }
        match val {
            ExprVal::Scalar(n, ty) => {
                let scalar_ann = match ann {
                    Some(TyAst::Scalar(to)) => Some(to),
                    None => None,
                    Some(_) => return Err(FrontendError::new("type mismatch in `let`")),
                };
                self.bind_scalar_let(reg, name, scalar_ann, n, ty);
            }
            ExprVal::Struct(sname, fields) => {
                if let Some(TyAst::Struct(ref exp)) = ann
                    && exp != &sname
                {
                    return Err(FrontendError::new(format!(
                        "struct type mismatch: expected `{exp}`, got `{sname}`"
                    )));
                }
                self.vars.insert(name, Binding::Struct(sname, fields));
            }
            _ => return Err(FrontendError::new("unsupported `let` binding value")),
        }
        Ok(())
    }

    fn try_assign_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        depth: u16,
    ) -> Result<Option<ExprVal>, FrontendError> {
        let save = p.pos;
        if let Some(Tok::Id(name)) = p.peek().cloned() {
            p.pos += 1;
            if p.eat_s("[") {
                let idx = self.expr_at(reg, p, 0, true, depth)?.scalar()?.0;
                if p.eat_s("]")
                    && let Some(op) = p.eat_assign()
                {
                    let rhs = self.expr_at(reg, p, 0, true, depth)?.scalar()?.0;
                    p.req_s(";")?;
                    let Some(Binding::Buf(buf, elem, len)) = self.vars.get(&name).cloned() else {
                        return Err(FrontendError::new(format!("unknown buf `{name}`")));
                    };
                    let chk = emit_bounds_check(self.func, reg, buf, len, idx, false);
                    let val = if let Some(b) = op {
                        let cur = push_load_guarded(self.func, reg, self.mem, buf, elem, chk);
                        self.binop(reg, &b, cur, rhs, elem)?
                    } else {
                        rhs
                    };
                    push_store_guarded(self.func, reg, &mut self.mem, buf, chk, val);
                    return Ok(Some(ExprVal::Unit));
                }
            } else if p.eat_s(".") {
                if let Ok(field) = p.id()
                    && let Some(op) = p.eat_assign()
                {
                    let rhs = self.expr_at(reg, p, 0, true, depth)?.scalar()?.0;
                    p.req_s(";")?;
                    let Some(Binding::Struct(sname, mut fields)) = self.vars.get(&name).cloned()
                    else {
                        return Err(FrontendError::new(format!(
                            "field assign on non-struct `{name}`"
                        )));
                    };
                    let Some((_, cur, fty)) = fields.iter_mut().find(|(f, ..)| f == &field) else {
                        return Err(FrontendError::new(format!(
                            "unknown field `{field}` on `{sname}`"
                        )));
                    };
                    *cur = self.apply_assign(reg, op, *cur, rhs, *fty)?;
                    self.vars.insert(name, Binding::Struct(sname, fields));
                    return Ok(Some(ExprVal::Unit));
                }
            } else if let Some(op) = p.eat_assign() {
                let rhs = self.expr_at(reg, p, 0, true, depth)?;
                p.req_s(";")?;
                match (op, self.vars.get(&name).cloned(), rhs) {
                    (None, Some(Binding::Struct(sname, _)), ExprVal::Struct(rname, rfields))
                        if sname == rname =>
                    {
                        self.vars.insert(name, Binding::Struct(rname, rfields));
                        return Ok(Some(ExprVal::Unit));
                    }
                    (op, Some(Binding::Scalar(cur, ty)), rhs_val) => {
                        let rn = rhs_val.scalar()?.0;
                        let next = self.apply_assign(reg, op, cur, rn, ty)?;
                        self.vars.insert(name, Binding::Scalar(next, ty));
                        return Ok(Some(ExprVal::Unit));
                    }
                    _ => return Err(FrontendError::new(format!("unknown var `{name}`"))),
                }
            }
        }
        p.pos = save;
        Ok(None)
    }

    fn apply_assign(
        &mut self,
        reg: RegionId,
        op: Option<String>,
        cur: NodeId,
        rhs: NodeId,
        ty: ElemTy,
    ) -> Result<NodeId, FrontendError> {
        match op {
            Some(b) => self.binop(reg, &b, cur, rhs, ty),
            None => Ok(rhs),
        }
    }

    pub(super) fn lower_if_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        in_stmt: bool,
        is_fn_body: bool,
        depth: u16,
    ) -> Result<ExprVal, FrontendError> {
        let next = check_fe_depth(depth)?;
        if !p.eat_k("if") {
            return Err(p.err("expected `if`"));
        }
        let cond = self.expr_at(reg, p, 0, false, next)?.scalar()?.0;
        let then_t = p.block()?;
        let (is_else_if, else_t) = p.else_branch()?;
        let snap = self.snap();
        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (bv1, bm1, _) = self.seed(br1, &snap);
        let mut sub1 = self.spawn(bv1, bm1);
        if crate::fe::is_guard_candidate(sub1.func, cond) {
            sub1.guard = Some(cond);
        }
        let tail1 = sub1.lower_block_at(br1, &mut Cur::new(&then_t), false, next)?;
        let Lowerer {
            vars: mut v1,
            mem: mut m1,
            ret_vals: mut r1,
            ..
        } = sub1;

        let (bv0, bm0, _) = self.seed(br0, &snap);
        let mut sub0 = self.spawn(bv0, bm0);
        let merged_rest =
            (is_else_if && in_stmt && (r1.is_some() || else_t.iter().any(|t| t.is_kw("return"))))
                .then(|| p.take_rest());
        let (else_src, else_fn) = match merged_rest {
            Some(ref rest) => (Cur::merge_else_if(&else_t, rest), is_fn_body),
            None => (else_t, false),
        };
        let tail0 = sub0.lower_block_at(br0, &mut Cur::new(&else_src), else_fn, next)?;
        let Lowerer {
            vars: mut v0,
            mem: mut m0,
            ret_vals: mut r0,
            ..
        } = sub0;

        if r0.is_some() || r1.is_some() {
            if !in_stmt {
                return Err(FrontendError::new(
                    "early return not allowed in expression `if`",
                ));
            }
            if r0.is_none() {
                r0 = Some(if merged_rest.is_some() {
                    if is_fn_body {
                        expr_ret_vals(tail0)
                    } else {
                        return Err(FrontendError::new(
                            "unsupported partial early return in nested branch",
                        ));
                    }
                } else {
                    let rest = p.take_rest();
                    let mut sub = self.spawn(v0, m0);
                    let rv = sub.finish_non_ret_at(br0, &rest, is_fn_body, next)?;
                    v0 = sub.vars;
                    m0 = sub.mem;
                    rv
                });
            }
            if r1.is_none() {
                let rest = merged_rest.unwrap_or_else(|| p.take_rest());
                let mut sub = self.spawn(v1, m1);
                let rv = sub.finish_non_ret_at(br1, &rest, is_fn_body, next)?;
                v1 = sub.vars;
                m1 = sub.mem;
                r1 = Some(rv);
            }
            let (rv0, rv1) = (r0.expect("rv0"), r1.expect("rv1"));
            if rv0.len() != rv1.len() || rv0.iter().zip(&rv1).any(|(a, b)| a.1 != b.1) {
                return Err(FrontendError::new("mismatched early return types"));
            }
            let mut outs0 = snap_out_vars(&snap, &v0, m0);
            outs0.extend(rv0.iter().map(|&(n, _)| n));
            let mut outs1 = snap_out_vars(&snap, &v1, m1);
            outs1.extend(rv1.iter().map(|&(n, _)| n));
            let etys: Vec<_> = rv0.iter().map(|&(_, t)| t).collect();
            let projs = self.finish_if_gamma(reg, cond, &snap, [br0, br1], [outs0, outs1], &etys);
            self.ret_vals = Some(
                rv0.iter()
                    .enumerate()
                    .map(|(i, &(_, t))| (projs[snap.len() + 1 + i], t))
                    .collect(),
            );
            return Ok(ExprVal::Unit);
        }

        let mut outs0 = snap_out_vars(&snap, &v0, m0);
        let mut outs1 = snap_out_vars(&snap, &v1, m1);
        let val_ty = match (&tail0, &tail1) {
            (&ExprVal::Scalar(_, t), _) | (_, &ExprVal::Scalar(_, t)) => Some(t),
            _ => None,
        };
        let extra_tys: Vec<_> = val_ty.into_iter().collect();
        if let Some(vt) = val_ty {
            outs0.push(match tail0 {
                ExprVal::Scalar(n, _) => n,
                _ => self.push(br0, vt, Op::ConstInt(0)),
            });
            outs1.push(match tail1 {
                ExprVal::Scalar(n, _) => n,
                _ => self.push(br1, vt, Op::ConstInt(0)),
            });
        }
        let projs = self.finish_if_gamma(reg, cond, &snap, [br0, br1], [outs0, outs1], &extra_tys);
        Ok(val_ty.map_or(ExprVal::Unit, |vt| {
            ExprVal::Scalar(projs[snap.len() + 1], vt)
        }))
    }

    fn finish_non_ret_at(
        &mut self,
        br: RegionId,
        rest: &[Tok],
        is_fn_body: bool,
        depth: u16,
    ) -> Result<Vec<(NodeId, ElemTy)>, FrontendError> {
        let t = self.lower_block_at(br, &mut Cur::new(rest), is_fn_body, depth)?;
        match self.ret_vals.take() {
            Some(v) => Ok(v),
            None if is_fn_body => Ok(expr_ret_vals(t)),
            None => Err(FrontendError::new(
                "unsupported partial early return in nested branch",
            )),
        }
    }

    fn finish_if_gamma(
        &mut self,
        reg: RegionId,
        cond: NodeId,
        snap: &Snap,
        brs: [RegionId; 2],
        outs: [Vec<NodeId>; 2],
        extra_tys: &[ElemTy],
    ) -> Vec<NodeId> {
        for (br, out) in brs.into_iter().zip(outs) {
            self.func.set_results(br, out);
        }
        let mut tys: Vec<ElemTy> = snap.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        tys.extend_from_slice(extra_tys);
        self.emit_gamma(reg, cond, snap, brs, tys)
    }

    fn lower_loop_at(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        depth: u16,
    ) -> Result<(), FrontendError> {
        let next = check_fe_depth(depth)?;
        let (for_spec, init_cond, while_cond, body) = if p.eat_k("for") {
            let iv = p.id()?;
            if !p.eat_k("in") {
                return Err(p.err("expected `in`"));
            }
            let (st, sty, end, incl) = match p.toks.get(p.pos).cloned() {
                Some(Tok::Int(k, None))
                    if k >= 0
                        && p.toks
                            .get(p.pos + 1)
                            .is_some_and(|t| t.is_sym("..") || t.is_sym("..=")) =>
                {
                    p.pos += 1;
                    let incl = p.eat_range_op()?;
                    let (en_raw, en_ty) = self.expr_at(reg, p, 0, false, next)?.scalar()?;
                    let sty = if en_ty.is_int()
                        && en_ty != ElemTy::Bool
                        && en_ty.natural_domain().contains(i128::from(k))
                    {
                        en_ty
                    } else {
                        ElemTy::I64
                    };
                    let st = self.push(reg, sty, Op::ConstInt(k));
                    let end = if en_ty == sty {
                        en_raw
                    } else {
                        push_cast(self.func, reg, en_raw, sty)
                    };
                    (st, sty, end, incl)
                }
                _ => {
                    let (st, sty) = self.expr_at(reg, p, 0, false, next)?.scalar()?;
                    let incl = p.eat_range_op()?;
                    (
                        st,
                        sty,
                        self.expr_at(reg, p, 0, false, next)?.scalar()?.0,
                        incl,
                    )
                }
            };
            let body = p.block()?;
            let cmp = range_cmp(sty.is_unsigned(), incl);
            let cond = self.push(reg, ElemTy::Bool, Op::Cmp(cmp, st, end));
            (Some((iv, st, sty, end, cmp)), cond, Vec::new(), body)
        } else {
            let _ = p.eat_k("while");
            let ctoks = p.until_brace();
            let body = p.block()?;
            let cond = self
                .expr_at(reg, &mut Cur::new(&ctoks), 0, false, next)?
                .scalar()?
                .0;
            (None, cond, ctoks, body)
        };
        let mut lvars = self.snap();
        let drop_iv = for_spec
            .as_ref()
            .is_some_and(|s| !lvars.iter().any(|v| v.0 == s.0));
        if let Some((ref iv, st, ty, _, _)) = for_spec
            && drop_iv
        {
            lvars.push((iv.clone(), None, st, ty));
        }
        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (_, _, s_args) = self.seed(br0, &lvars);
        self.func.set_results(br0, s_args);
        let (_, _, r_in) = self.seed(br1, &lvars);
        let tb = self.new_theta_body(br1);
        let (tvars, tmem, _) = self.seed(tb, &lvars);
        let mut sub = self.spawn(tvars, tmem);
        if crate::fe::is_guard_candidate(sub.func, init_cond) {
            sub.guard = Some(init_cond);
        }
        let _ = sub.lower_block_at(tb, &mut Cur::new(&body), false, next)?;
        if sub.ret_vals.is_some() {
            return Err(FrontendError::new("unsupported early return in loop"));
        }
        let next_cond = if let Some((iv, _, ty, end, cmp)) = &for_spec {
            let Some(Binding::Scalar(cur, _)) = sub.vars.get(iv).cloned() else {
                unreachable!()
            };
            let one = sub.push(tb, *ty, Op::ConstInt(1));
            let ni = sub.push(tb, *ty, Op::Add(cur, one));
            sub.vars.insert(iv.clone(), Binding::Scalar(ni, *ty));
            sub.push(tb, ElemTy::Bool, Op::Cmp(*cmp, ni, *end))
        } else {
            sub.expr_at(tb, &mut Cur::new(&while_cond), 0, false, next)?
                .scalar()?
                .0
        };
        let mut tres = vec![next_cond];
        tres.extend(sub.snap_out(&lvars, &sub.vars, sub.mem));
        self.func.set_results(tb, tres);
        let mut tys: Vec<ElemTy> = lvars.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        let r_outs = emit_theta_projs(self.func, br1, r_in, tb, &tys);
        self.func.set_results(br1, r_outs);
        let _ = self.emit_gamma(reg, init_cond, &lvars, [br0, br1], tys);
        if drop_iv && let Some((iv, ..)) = for_spec {
            self.vars.remove(&iv);
        }
        Ok(())
    }
}
