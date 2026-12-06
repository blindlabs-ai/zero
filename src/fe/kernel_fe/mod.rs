//! Lean standalone Pratt parser and RVSDG lowerer for pure Rust kernels.

mod lexer;
mod permissive;
pub(crate) mod shared;

use std::collections::BTreeMap;

use crate::fe::builder::RvsdgEmit;
use crate::fe::flat_abi::{FlatStructEnv, FlatStructSchema, SsaNormalizer};
use crate::fe::{FrontendError, parse_domain_annotations};
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, RvsdgModule, ValueDomain};
use lexer::{
    Cur, Tok, TyAst, check_flat_sysv_caps, is_pure_bool_rhs, lex_source, parse_const_decl,
    parse_fn_decl, parse_strict_ty, parse_struct_decl, peek_repr_c, skip_attrs_and_vis,
};
pub use permissive::parse_rust_fn_permissive;
use shared::{
    Binding, ExprVal, Snap, add_buf_param, binop_guarded, emit_bounds_check, emit_gamma_snap,
    emit_theta_projs, new_gamma_pair, push_cast, push_load_guarded, push_store_guarded, range_cmp,
    seed_snap, snap_out_vars, snap_vars,
};

/// Parses a Rust module containing pure kernel functions into `RvsdgModule`.
pub fn parse_rust_module(src: &str) -> Result<RvsdgModule, FrontendError> {
    let domains = parse_domain_annotations(src);
    let toks = lex_source(src, true)?;
    let mut p = Cur::new(&toks);
    let mut consts = BTreeMap::new();
    let mut flat_env = FlatStructEnv::new();
    let mut helpers: BTreeMap<String, (Vec<(String, TyAst)>, TyAst, Vec<Tok>)> = BTreeMap::new();
    let mut functions = Vec::new();
    while p.pos < p.toks.len() {
        let is_repr_c = peek_repr_c(&p);
        skip_attrs_and_vis(&mut p);
        if p.at_k("struct") {
            parse_struct_decl(&mut p, is_repr_c, &mut flat_env)?;
            continue;
        }
        if p.eat_k("const") && !p.at_k("fn") {
            parse_const_decl(&mut p, &mut consts)?;
            continue;
        }
        let _ = p.eat_k("const");
        if !p.eat_k("fn") {
            return Err(p.err("expected `fn`"));
        }
        let (fname, params, ret, body) = parse_fn_decl(&mut p, &flat_env)?;
        let env = LowerEnv {
            consts: &consts,
            flat_env: &flat_env,
            helpers: &helpers,
        };
        let func = lower_fn(&fname, &params, &ret, &body, domains.get(&fname), &env)?;
        helpers.insert(fname, (params, ret, body));
        functions.push(func);
    }
    if functions.is_empty() {
        return Err(FrontendError::new("no functions found"));
    }
    let entry = functions.len() - 1;
    let m = RvsdgModule {
        name: functions[entry].name.clone(),
        functions,
        entry,
    };
    m.validate()
        .map_err(|e| FrontendError::new(format!("RVSDG validation: {e}")))?;
    Ok(m)
}

/// Parses a single Rust kernel function (the entry function of `src`) into `Function`.
pub fn parse_rust_kernel(src: &str) -> Result<Function, FrontendError> {
    let mut m = parse_rust_module(src)?;
    let idx = m.entry;
    Ok(m.functions.swap_remove(idx))
}

type HelperMap = BTreeMap<String, (Vec<(String, TyAst)>, TyAst, Vec<Tok>)>;

struct LowerEnv<'a> {
    consts: &'a BTreeMap<String, (i64, ElemTy)>,
    flat_env: &'a FlatStructEnv,
    helpers: &'a HelperMap,
}

struct Lowerer<'a> {
    func: &'a mut Function,
    env: &'a LowerEnv<'a>,
    vars: BTreeMap<String, Binding>,
    mem: NodeId,
    ret_vals: Option<Vec<(NodeId, ElemTy)>>,
    guard: Option<NodeId>,
}

fn flat_schema<'a>(
    env: &'a FlatStructEnv,
    sname: &str,
) -> Result<&'a FlatStructSchema, FrontendError> {
    env.get(sname)
        .ok_or_else(|| FrontendError::new(format!("non-flat or unknown struct `{sname}`")))
}

fn lower_fn(
    name: &str,
    params: &[(String, TyAst)],
    ret: &TyAst,
    body: &[Tok],
    domains: Option<&BTreeMap<String, ValueDomain>>,
    env: &LowerEnv<'_>,
) -> Result<Function, FrontendError> {
    check_flat_sysv_caps(env.flat_env, params, ret)?;
    let mut func = Function::new(name);
    let root = func.root_region;
    let mut vars = BTreeMap::new();
    for (pn, pt) in params {
        let ov = domains.and_then(|d| d.get(pn)).copied();
        match pt {
            TyAst::Scalar(ty) => {
                let n = func.add_param(pn, *ty, ov.unwrap_or_else(|| ty.natural_domain()));
                vars.insert(pn.clone(), Binding::Scalar(n, *ty));
            }
            TyAst::RefBuf(m, elem, len) => {
                let bid = add_buf_param(&mut func, pn, *m, *elem, *len, ov);
                vars.insert(pn.clone(), Binding::Buf(bid, *elem, *len));
            }
            TyAst::Struct(sname) => {
                let schema = flat_schema(env.flat_env, sname)?;
                let fields = SsaNormalizer::normalize_struct_param(&mut func, schema, pn, ov);
                vars.insert(pn.clone(), Binding::Struct(sname.clone(), fields));
            }
            _ => return Err(FrontendError::new("unsupported param type")),
        }
    }
    func.return_tys = match ret {
        TyAst::Unit => Vec::new(),
        TyAst::Scalar(e) => vec![*e],
        TyAst::Tuple(v) => v.clone(),
        TyAst::Struct(sname) => {
            SsaNormalizer::normalize_struct_return_tys(flat_schema(env.flat_env, sname)?)
        }
        TyAst::RefBuf(..) => return Err(FrontendError::new("cannot return buffer ref")),
    };
    let mem = func.push_node(root, ElemTy::MemToken, Op::MemInit);
    let mut lw = Lowerer {
        func: &mut func,
        env,
        vars,
        mem,
        ret_vals: None,
        guard: None,
    };
    let tail = lw.lower_block(root, &mut Cur::new(body), true)?;
    let results = lw
        .ret_vals
        .take()
        .unwrap_or_else(|| expr_ret_vals(tail))
        .into_iter()
        .map(|x| x.0)
        .collect();
    lw.func.set_results(root, results);
    let _ = crate::fe::normalize_counted_loops(&mut func);
    Ok(func)
}

fn expr_ret_vals(v: ExprVal) -> Vec<(NodeId, ElemTy)> {
    match v {
        ExprVal::Unit => Vec::new(),
        ExprVal::Scalar(n, t) => vec![(n, t)],
        ExprVal::Tuple(t) => t,
        ExprVal::Struct(_, fields) => fields.into_iter().map(|(_, n, t)| (n, t)).collect(),
    }
}

impl RvsdgEmit for Lowerer<'_> {
    fn rvsdg_fn(&self) -> &Function {
        self.func
    }
    fn rvsdg_fn_mut(&mut self) -> &mut Function {
        self.func
    }
}

impl<'a> Lowerer<'a> {
    fn push(&mut self, r: RegionId, ty: ElemTy, op: Op) -> NodeId {
        self.func.push_node(r, ty, op)
    }
    fn snap(&self) -> Snap {
        snap_vars(&self.vars)
    }
    fn seed(
        &mut self,
        r: RegionId,
        snap: &Snap,
    ) -> (BTreeMap<String, Binding>, NodeId, Vec<NodeId>) {
        seed_snap(&mut self.func, r, &self.vars, snap)
    }
    fn snap_out(&self, snap: &Snap, vars: &BTreeMap<String, Binding>, mem: NodeId) -> Vec<NodeId> {
        snap_out_vars(snap, vars, mem)
    }
    fn spawn(&mut self, vars: BTreeMap<String, Binding>, mem: NodeId) -> Lowerer<'_> {
        Lowerer {
            func: self.func,
            env: self.env,
            vars,
            mem,
            ret_vals: None,
            guard: self.guard,
        }
    }
    fn emit_gamma(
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

    fn lower_block(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        is_fn_body: bool,
    ) -> Result<ExprVal, FrontendError> {
        p.req_s("{")?;
        let mut last = ExprVal::Unit;
        while !p.at_s("}") && p.pos < p.toks.len() {
            if p.eat_s(";") {
                last = ExprVal::Unit;
            } else if p.eat_k("let") {
                let _ = p.eat_k("mut");
                let name = p.id()?;
                let ann = if p.eat_s(":") {
                    Some(parse_strict_ty(p, self.env.flat_env)?)
                } else {
                    None
                };
                p.req_s("=")?;
                let val = self.expr(reg, p, 0, true)?;
                p.req_s(";")?;
                match val {
                    ExprVal::Scalar(mut n, mut ty) => {
                        if let Some(TyAst::Scalar(to)) = ann
                            && to != ty
                            && matches!(self.func.nodes[n].op, Op::ConstInt(_))
                        {
                            n = push_cast(self.func, reg, n, to);
                            ty = to;
                        }
                        self.vars.insert(name, Binding::Scalar(n, ty));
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
                last = ExprVal::Unit;
            } else if p.eat_k("return") {
                let v = if p.at_s(";") {
                    ExprVal::Unit
                } else {
                    self.expr(reg, p, 0, true)?
                };
                let _ = p.eat_s(";");
                self.ret_vals = Some(expr_ret_vals(v));
                return Ok(ExprVal::Unit);
            } else if p.at_k("for") || p.at_k("while") {
                self.lower_loop(reg, p)?;
                last = ExprVal::Unit;
            } else if p.at_k("if") {
                let v = self.lower_if(reg, p, true, is_fn_body)?;
                if self.ret_vals.is_some() {
                    return Ok(ExprVal::Unit);
                }
                last = if p.eat_s(";") { ExprVal::Unit } else { v };
            } else if let Some(v) = self.try_assign(reg, p)? {
                last = v;
            } else {
                let e = self.expr(reg, p, 0, true)?;
                last = if p.eat_s(";") { ExprVal::Unit } else { e };
            }
        }
        p.req_s("}")?;
        Ok(last)
    }

    fn try_assign(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
    ) -> Result<Option<ExprVal>, FrontendError> {
        let save = p.pos;
        if let Some(Tok::Id(name)) = p.peek().cloned() {
            p.pos += 1;
            if p.eat_s("[") {
                let idx = self.expr(reg, p, 0, true)?.scalar()?.0;
                if p.eat_s("]")
                    && let Some(op) = p.eat_assign()
                {
                    let rhs = self.expr(reg, p, 0, true)?.scalar()?.0;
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
                    let rhs = self.expr(reg, p, 0, true)?.scalar()?.0;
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
                let rhs = self.expr(reg, p, 0, true)?;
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

    fn lower_if(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        in_stmt: bool,
        is_fn_body: bool,
    ) -> Result<ExprVal, FrontendError> {
        if !p.eat_k("if") {
            return Err(p.err("expected `if`"));
        }
        let cond = self.expr(reg, p, 0, false)?.scalar()?.0;
        let then_t = p.block()?;
        let (is_else_if, else_t) = p.else_branch()?;
        let snap = self.snap();
        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (bv1, bm1, _) = self.seed(br1, &snap);
        let mut sub1 = self.spawn(bv1, bm1);
        if crate::fe::is_guard_candidate(sub1.func, cond) {
            sub1.guard = Some(cond);
        }
        let tail1 = sub1.lower_block(br1, &mut Cur::new(&then_t), false)?;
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
        let tail0 = sub0.lower_block(br0, &mut Cur::new(&else_src), else_fn)?;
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
                    let rv = sub.finish_non_ret(br0, &rest, is_fn_body)?;
                    v0 = sub.vars;
                    m0 = sub.mem;
                    rv
                });
            }
            if r1.is_none() {
                let rest = merged_rest.unwrap_or_else(|| p.take_rest());
                let mut sub = self.spawn(v1, m1);
                let rv = sub.finish_non_ret(br1, &rest, is_fn_body)?;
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

    fn finish_non_ret(
        &mut self,
        br: RegionId,
        rest: &[Tok],
        is_fn_body: bool,
    ) -> Result<Vec<(NodeId, ElemTy)>, FrontendError> {
        let t = self.lower_block(br, &mut Cur::new(rest), is_fn_body)?;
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

    fn lower_loop(&mut self, reg: RegionId, p: &mut Cur<'_>) -> Result<(), FrontendError> {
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
                    let (en_raw, en_ty) = self.expr(reg, p, 0, false)?.scalar()?;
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
                    let (st, sty) = self.expr(reg, p, 0, false)?.scalar()?;
                    let incl = p.eat_range_op()?;
                    (st, sty, self.expr(reg, p, 0, false)?.scalar()?.0, incl)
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
            let cond = self.expr(reg, &mut Cur::new(&ctoks), 0, false)?.scalar()?.0;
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
        let _ = sub.lower_block(tb, &mut Cur::new(&body), false)?;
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
            sub.expr(tb, &mut Cur::new(&while_cond), 0, false)?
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

    fn expr(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        min_bp: u8,
        allow_struct: bool,
    ) -> Result<ExprVal, FrontendError> {
        let mut lhs = self.prefix(reg, p, allow_struct)?;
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
                    let rn = self.expr(reg, p, r_bp, false)?.scalar()?.0;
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
                    (o0, self.short_circuit_rhs(br1, &snap, p, r_bp, gh)?)
                } else {
                    let r_f = self.short_circuit_rhs(br0, &snap, p, r_bp, None)?;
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
            let rn = self.expr(reg, p, r_bp, false)?.scalar()?.0;
            let ot = if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
                ElemTy::Bool
            } else {
                lty
            };
            lhs = ExprVal::Scalar(self.binop(reg, &op, ln, rn, lty)?, ot);
        }
        Ok(lhs)
    }

    fn lower_struct_lit(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        name: &str,
    ) -> Result<ExprVal, FrontendError> {
        p.req_s("{")?;
        let mut raw = Vec::new();
        while !p.at_s("}") && p.pos < p.toks.len() {
            let fname = p.id()?;
            let (vn, vt) = if p.eat_s(":") {
                self.expr(reg, p, 0, false)?.scalar()?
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

    fn prefix(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        allow_struct: bool,
    ) -> Result<ExprVal, FrontendError> {
        if p.eat_s("-") {
            let (n, ty) = self.prefix(reg, p, false)?.scalar()?;
            let op = match self.func.nodes[n].op {
                Op::ConstInt(c) => Op::ConstInt(c.wrapping_neg()),
                _ => Op::Neg(n),
            };
            return Ok(ExprVal::Scalar(self.push(reg, ty, op), ty));
        }
        if p.eat_s("!") {
            let (n, ty) = self.prefix(reg, p, false)?.scalar()?;
            let id = if ty == ElemTy::Bool {
                self.not_bool(reg, n)
            } else {
                self.push(reg, ty, Op::BitNot(n))
            };
            return Ok(ExprVal::Scalar(id, ty));
        }
        self.postfix(reg, p, allow_struct)
    }

    fn postfix(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        allow_struct: bool,
    ) -> Result<ExprVal, FrontendError> {
        let mut lhs = self.primary(reg, p, allow_struct)?;
        loop {
            if p.eat_s(".") {
                lhs = if let ExprVal::Struct(_, ref fields) = lhs {
                    let fname = p.id()?;
                    let (nid, ty) = SsaNormalizer::normalize_field_proj(fields, &fname)?;
                    ExprVal::Scalar(nid, ty)
                } else {
                    self.method(reg, p, lhs)?
                };
            } else if p.eat_s("[") {
                let idx = self.expr(reg, p, 0, false)?.scalar()?.0;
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

    fn primary(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        allow_struct: bool,
    ) -> Result<ExprVal, FrontendError> {
        if p.at_k("if") {
            return self.lower_if(reg, p, false, false);
        }
        if p.eat_s("(") {
            if p.eat_s(")") {
                return Ok(ExprVal::Unit);
            }
            let first = self.expr(reg, p, 0, allow_struct)?;
            if p.eat_s(",") {
                let mut items = vec![first.scalar()?];
                while !p.at_s(")") {
                    items.push(self.expr(reg, p, 0, false)?.scalar()?);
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
                    return self.lower_struct_lit(reg, p, &name);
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
                    let args = p.parse_arg_list(|c| self.expr(reg, c, 0, true))?;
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
                    let tail = sub.lower_block(reg, &mut Cur::new(&hbody), true)?;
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

    fn method(
        &mut self,
        reg: RegionId,
        p: &mut Cur<'_>,
        recv: ExprVal,
    ) -> Result<ExprVal, FrontendError> {
        let m = p.id()?;
        p.req_s("(")?;
        let args = p.parse_arg_list(|c| Ok(self.expr(reg, c, 0, false)?.scalar()?.0))?;
        let (rn, rty) = recv.scalar()?;
        if m == "len"
            && let Op::BufPtr(buf) = self.func.nodes[rn].op
        {
            return Ok(ExprVal::Scalar(self.buf_len(reg, buf), ElemTy::U64));
        }
        if m == "clamp" {
            let (lo, hi) = (
                self.func.coerce(reg, args[0], rty),
                self.func.coerce(reg, args[1], rty),
            );
            let clamped = self.min_or_max(reg, rn, lo, rty, false);
            return Ok(ExprVal::Scalar(
                self.min_or_max(reg, clamped, hi, rty, true),
                rty,
            ));
        }
        if m == "min" || m == "max" {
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
        let (op, ot) = match m.as_str() {
            "wrapping_add" => (Op::Add(rn, args[0]), rty),
            "wrapping_sub" => (Op::Sub(rn, args[0]), rty),
            "wrapping_mul" => (Op::Mul(rn, args[0]), rty),
            "wrapping_neg" => (Op::Neg(rn), rty),
            "abs" => (Op::Abs(rn), rty),
            "sqrt" => (Op::FSqrt(rn), ElemTy::F32),
            "mul_add" => (Op::Fma(rn, args[0], args[1]), ElemTy::F32),
            _ => return Err(FrontendError::new(format!("unsupported `.{m}()`"))),
        };
        Ok(ExprVal::Scalar(self.push(reg, ot, op), ot))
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
            let ck = if is_min {
                crate::ir::CmpKind::Lt
            } else {
                crate::ir::CmpKind::Gt
            };
            let cond = self.push(reg, ElemTy::Bool, Op::Cmp(ck, a, b));
            return self.push(
                reg,
                ty,
                Op::Select {
                    cond,
                    t_val: a,
                    f_val: b,
                },
            );
        }
        self.push(reg, ty, if is_min { Op::Min(a, b) } else { Op::Max(a, b) })
    }

    fn short_circuit_rhs(
        &mut self,
        br: RegionId,
        snap: &Snap,
        p: &mut Cur<'_>,
        r_bp: u8,
        guard_hint: Option<NodeId>,
    ) -> Result<Vec<NodeId>, FrontendError> {
        let (bv, bm, _) = self.seed(br, snap);
        let mut sub = self.spawn(bv, bm);
        if let Some(g) = guard_hint {
            sub.guard = Some(g);
        }
        let rn = sub.expr(br, p, r_bp, false)?.scalar()?.0;
        let mut out = sub.snap_out(snap, &sub.vars, sub.mem);
        out.push(rn);
        Ok(out)
    }

    fn binop(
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
