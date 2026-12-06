//! Permissive Tier-C Rust source parser and RVSDG lowerer (`parse_rust_fn_permissive`).

#[path = "permissive_builtins.rs"]
mod builtins;
#[path = "permissive_ctrl.rs"]
mod ctrl;
#[path = "permissive_expr.rs"]
mod expr;
#[path = "permissive_slices.rs"]
mod slices;

use std::collections::BTreeMap;

use crate::fe::FrontendError;
use crate::fe::builder::RvsdgEmit;
use crate::fe::parse_domain_annotations;
use crate::ir::host_effect::fnv1a_u16;
use crate::ir::{BufAccess, BufDecl, ElemTy, Function, NodeId, Op, RegionId, ValueDomain};

use super::lexer::{
    Cur, PTy, Tok, analyze_type_tokens, extract_pattern_names, find_stmt_assign, lex_source,
    parse_param_list, skip_attrs_and_vis, split_top_level,
};
use super::shared::{
    SnapEntry, add_buf_param, emit_gamma_snap, new_gamma_pair, next_unique_alias_group, push_cast,
    push_load_guarded, push_store_guarded, seed_snap,
};

#[derive(Clone, Debug)]
pub(super) enum PBind {
    Scalar(NodeId, ElemTy),
    Buf(u8, ElemTy, Option<usize>),
    Subslice {
        buf: u8,
        elem: ElemTy,
        start: Option<NodeId>,
        len: NodeId,
    },
    MutSliceElem {
        buf: u8,
        elem: ElemTy,
        chk: NodeId,
        val: NodeId,
    },
    Tuple(Vec<PBind>),
}

impl PBind {
    pub(super) fn to_val(&self) -> PVal {
        match self {
            Self::Scalar(n, t) => PVal::Scalar(*n, *t),
            Self::Buf(b, e, l) => PVal::Buf(*b, *e, *l),
            Self::Subslice {
                buf,
                elem,
                start,
                len,
            } => PVal::Subslice {
                buf: *buf,
                elem: *elem,
                start: *start,
                len: *len,
            },
            Self::MutSliceElem { val, elem, .. } => PVal::Scalar(*val, *elem),
            Self::Tuple(items) => PVal::Tuple(items.iter().map(Self::to_val).collect()),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct SliceLegSpec {
    pub(super) buf: u8,
    pub(super) elem: ElemTy,
    pub(super) start: Option<NodeId>,
    pub(super) len: NodeId,
    pub(super) is_mut: bool,
}

#[derive(Clone, Debug)]
pub(super) struct SliceIterChain {
    pub(super) legs: Vec<SliceLegSpec>,
    pub(super) is_enum: bool,
}

#[derive(Clone, Debug)]
pub(super) enum PVal {
    Scalar(NodeId, ElemTy),
    Buf(u8, ElemTy, Option<usize>),
    Subslice {
        buf: u8,
        elem: ElemTy,
        start: Option<NodeId>,
        len: NodeId,
    },
    Iter(SliceIterChain),
    Tuple(Vec<PVal>),
    Unit,
}

impl PVal {
    pub(super) fn as_scalar_or_push(&self, func: &mut Function, reg: RegionId) -> (NodeId, ElemTy) {
        match self {
            Self::Scalar(n, t) => (*n, *t),
            Self::Tuple(v) if !v.is_empty() => v[0].as_scalar_or_push(func, reg),
            Self::Buf(id, ..) | Self::Subslice { buf: id, .. } => (
                func.push_node(reg, ElemTy::Ptr, Op::BufPtr(*id)),
                ElemTy::Ptr,
            ),
            Self::Iter(ch) => {
                if let Some(leg) = ch.legs.first() {
                    (
                        func.push_node(reg, ElemTy::Ptr, Op::BufPtr(leg.buf)),
                        ElemTy::Ptr,
                    )
                } else {
                    (
                        func.push_node(reg, ElemTy::I64, Op::ConstInt(0)),
                        ElemTy::I64,
                    )
                }
            }
            Self::Tuple(_) | Self::Unit => (
                func.push_node(reg, ElemTy::I64, Op::ConstInt(0)),
                ElemTy::I64,
            ),
        }
    }
}

impl SnapEntry<PBind> for (String, Option<usize>, NodeId, ElemTy) {
    fn keep_var(b: &PBind) -> bool {
        !matches!(b, PBind::Scalar(..))
    }
    fn val_node(&self) -> NodeId {
        self.2
    }
    fn elem_ty(&self) -> ElemTy {
        self.3
    }
    fn bind_var(&self, vars: &mut BTreeMap<String, PBind>, node: NodeId) {
        set_psnap_var(vars, &self.0, self.1, node, self.3);
    }
}

fn set_psnap_var(
    vars: &mut BTreeMap<String, PBind>,
    k: &str,
    sub_idx: Option<usize>,
    n: NodeId,
    ty: ElemTy,
) {
    match sub_idx {
        None => {
            vars.insert(k.to_owned(), PBind::Scalar(n, ty));
        }
        Some(idx) => match vars.get_mut(k) {
            Some(PBind::Tuple(items)) => {
                if let Some(s) = items.get_mut(idx) {
                    *s = PBind::Scalar(n, ty);
                }
            }
            Some(PBind::MutSliceElem { chk, val, .. }) => {
                if idx == 0 {
                    *val = n;
                } else if idx == 1 {
                    *chk = n;
                }
            }
            _ => {}
        },
    }
}

fn pval_to_bind(val: PVal, func: &mut Function, reg: RegionId) -> PBind {
    match val {
        PVal::Buf(b, e, l) => PBind::Buf(b, e, l),
        PVal::Subslice {
            buf,
            elem,
            start,
            len,
        } => PBind::Subslice {
            buf,
            elem,
            start,
            len,
        },
        PVal::Tuple(items) => PBind::Tuple(
            items
                .into_iter()
                .map(|it| pval_to_bind(it, func, reg))
                .collect(),
        ),
        other => {
            let (n, t) = other.as_scalar_or_push(func, reg);
            PBind::Scalar(n, t)
        }
    }
}

/// Parses a single real-world Rust function permissively into a validated RVSDG `Function`.
pub fn parse_rust_fn_permissive(fn_src: &str) -> Result<Function, FrontendError> {
    let domains = parse_domain_annotations(fn_src);
    let toks = lex_source(fn_src, false)?;
    let mut c = Cur::new(&toks);
    let mut consts = BTreeMap::new();
    let mut last_fn: Option<Function> = None;

    while c.pos < c.toks.len() {
        skip_attrs_and_vis(&mut c);
        if c.eat_k("const") && !c.at_k("fn") {
            if !slices::try_parse_const_into(&mut c, &mut consts) {
                c.skip_to_semi();
            }
            continue;
        }
        if c.at_k("use") || c.at_k("type") || c.at_k("static") || c.at_k("mod") {
            c.skip_to_semi();
            continue;
        }
        if c.at_k("struct") || c.at_k("enum") || c.at_k("trait") || c.at_k("impl") {
            c.skip_type_or_impl();
            continue;
        }
        let _ = (c.eat_k("default"), c.eat_k("async"), c.eat_k("unsafe"));
        if c.eat_k("extern") {
            if matches!(c.peek(), Some(Tok::Str)) {
                c.pos += 1;
            }
            if c.at_s("{") {
                c.skip_type_or_impl();
                continue;
            }
        }
        let _ = c.eat_k("const");
        if c.eat_k("fn") {
            last_fn = Some(parse_and_lower_fn(&mut c, &domains, &consts)?);
        } else {
            c.pos += 1;
        }
    }
    last_fn.ok_or_else(|| FrontendError::new("no `fn` found in source"))
}

fn default_ret_val(lw: &mut PermLowerer<'_>, reg: RegionId, ty: ElemTy) -> NodeId {
    if ty == ElemTy::Ptr {
        let bid = if lw.func.bufs.is_empty() {
            lw.ensure_dynamic_buf("__ret_ptr", ElemTy::I64).0
        } else {
            0
        };
        return lw.push(reg, ElemTy::Ptr, Op::BufPtr(bid));
    }
    let op = if ty.is_float() {
        Op::ConstF32(0)
    } else {
        Op::ConstInt(0)
    };
    lw.push(reg, ty, op)
}

fn parse_and_lower_fn(
    c: &mut Cur<'_>,
    domains: &BTreeMap<String, BTreeMap<String, ValueDomain>>,
    consts: &BTreeMap<String, (i64, ElemTy)>,
) -> Result<Function, FrontendError> {
    let fname = c.id()?;
    if c.eat_s("<") {
        c.skip_angles();
    }
    c.req_s("(")?;
    let param_start = c.pos.saturating_sub(1);
    let mut raw_params = parse_param_list(c)?;
    slices::resolve_param_const_lens(&mut raw_params, &c.toks[param_start..c.pos], consts);
    let ret_ty = if c.eat_s("->") {
        let (mut rtoks, mut ang, mut par, mut brk) = (Vec::new(), 0usize, 0usize, 0usize);
        while c.pos < c.toks.len() {
            if ang == 0 && par == 0 && brk == 0 && (c.at_k("where") || c.at_s("{")) {
                break;
            }
            if let Some(Tok::Sym(s)) = c.peek() {
                match s.as_str() {
                    "<" => ang += 1,
                    ">" => ang = ang.saturating_sub(1),
                    ">>" => ang = ang.saturating_sub(2),
                    "(" => par += 1,
                    ")" => par = par.saturating_sub(1),
                    "[" => brk += 1,
                    "]" => brk = brk.saturating_sub(1),
                    _ => {}
                }
            }
            rtoks.push(c.toks[c.pos].clone());
            c.pos += 1;
        }
        analyze_type_tokens(&rtoks)
    } else {
        PTy::Unit
    };
    if c.eat_k("where") {
        c.skip_until_top(false, false);
    }
    if !c.at_s("{") {
        return Err(c.err("expected function body `{`"));
    }
    let body = c.block()?;

    let mut func = Function::new(&fname);
    let root = func.root_region;
    let fn_domains = domains.get(&fname);
    let (mut vars, mut nonzero_params) = (BTreeMap::new(), Vec::new());
    for (pnames, pty) in &raw_params {
        let primary = pnames.first().map_or("_", String::as_str);
        let ov = fn_domains.and_then(|d| d.get(primary)).copied();
        match pty {
            PTy::Buf(m, elem, len) => {
                let bid = add_buf_param(&mut func, primary, *m, *elem, *len, ov);
                for pn in pnames {
                    vars.insert(pn.clone(), PBind::Buf(bid, *elem, *len));
                }
            }
            PTy::Scalar(ty) => {
                let n = func.add_param(primary, *ty, ov.unwrap_or_else(|| ty.natural_domain()));
                for pn in pnames {
                    vars.insert(pn.clone(), PBind::Scalar(n, *ty));
                }
            }
            PTy::NonZero(ty) => {
                let mut dom = ov.unwrap_or_else(|| ty.natural_domain());
                if ty.is_unsigned() {
                    dom = dom.meet(ValueDomain::range(1, ty.natural_domain().hi));
                }
                let n = func.add_param(primary, *ty, dom);
                for pn in pnames {
                    vars.insert(pn.clone(), PBind::Scalar(n, *ty));
                }
                nonzero_params.push((n, *ty));
            }
            PTy::Tuple(elems) if pnames.len() > 1 => {
                for (i, pn) in pnames.iter().enumerate() {
                    let ety = elems.get(i).copied().unwrap_or(ElemTy::I64);
                    let n = func.add_param(pn, ety, ety.natural_domain());
                    vars.insert(pn.clone(), PBind::Scalar(n, ety));
                }
            }
            PTy::Tuple(elems) => {
                let slots = elems
                    .iter()
                    .enumerate()
                    .map(|(i, &ety)| {
                        let n =
                            func.add_param(&format!("{primary}_{i}"), ety, ety.natural_domain());
                        PBind::Scalar(n, ety)
                    })
                    .collect();
                if let Some(pn) = pnames.first() {
                    vars.insert(pn.clone(), PBind::Tuple(slots));
                }
            }
            PTy::Unit | PTy::Opaque => {
                for pn in pnames {
                    let n = func.add_param(pn, ElemTy::I64, ValueDomain::top());
                    vars.insert(pn.clone(), PBind::Scalar(n, ElemTy::I64));
                }
            }
        }
    }

    func.return_tys = match &ret_ty {
        PTy::Unit => Vec::new(),
        PTy::Scalar(e) | PTy::NonZero(e) => vec![*e],
        PTy::Tuple(v) => v.clone(),
        PTy::Buf(..) => vec![ElemTy::Ptr],
        PTy::Opaque => vec![ElemTy::I64],
    };

    let mut mem = func.op(root, ElemTy::MemToken, Op::MemInit);
    let nonzero_guards = func.sassert_nonzero_params(root, &mut mem, &nonzero_params);
    let has_nested_return = builtins::has_nested_return_tok(&body);
    let mut lw = PermLowerer {
        func: &mut func,
        consts: consts.clone(),
        vars,
        field_bufs: BTreeMap::new(),
        nonzero_guards,
        mem,
        ret_vals: None,
        guard: None,
        broke: false,
    };
    if has_nested_return {
        let zf = lw.push(root, ElemTy::Bool, Op::ConstInt(0));
        lw.vars
            .insert("__ret_flag".to_owned(), PBind::Scalar(zf, ElemTy::Bool));
        for (k, &rty) in lw.func.return_tys.clone().iter().enumerate() {
            let zv = default_ret_val(&mut lw, root, rty);
            lw.vars.insert(format!("__ret_{k}"), PBind::Scalar(zv, rty));
        }
    }
    let tail = lw.lower_block(root, &mut Cur::new(&body), true)?;
    let mut ret_tys = lw.func.return_tys.clone();
    let mut results = match lw.ret_vals.take() {
        Some(rv) => rv.into_iter().map(|x| x.0).collect(),
        None => match tail {
            PVal::Unit => Vec::new(),
            PVal::Scalar(id, _) => vec![id],
            PVal::Tuple(v) => v
                .into_iter()
                .map(|x| x.as_scalar_or_push(lw.func, root).0)
                .collect(),
            PVal::Buf(b, ..) | PVal::Subslice { buf: b, .. } => {
                vec![lw.push(root, ElemTy::Ptr, Op::BufPtr(b))]
            }
            PVal::Iter(_) => vec![tail.as_scalar_or_push(lw.func, root).0],
        },
    };
    while results.len() < ret_tys.len() {
        let ty = ret_tys[results.len()];
        results.push(default_ret_val(&mut lw, root, ty));
    }
    results.truncate(ret_tys.len());
    for (idx, &nid) in results.iter().enumerate() {
        let actual_ty = lw.func.nodes[nid].ty;
        if actual_ty == ElemTy::Ptr {
            ret_tys[idx] = ElemTy::Ptr;
            lw.func.return_tys[idx] = ElemTy::Ptr;
        } else if ret_tys[idx] == ElemTy::Ptr {
            ret_tys[idx] = actual_ty;
            lw.func.return_tys[idx] = actual_ty;
        }
    }
    for (idx, &exp_ty) in ret_tys.iter().enumerate() {
        results[idx] = lw.coerce(root, results[idx], exp_ty);
    }
    if has_nested_return
        && let Some(PBind::Scalar(rf, _)) = lw.vars.get("__ret_flag").cloned()
        && !matches!(lw.func.nodes[rf].op, Op::ConstInt(0))
    {
        for (idx, &exp_ty) in ret_tys.iter().enumerate() {
            if let Some(PBind::Scalar(rv, _)) = lw.vars.get(&format!("__ret_{idx}")).cloned() {
                let rv_ty = lw.func.nodes[rv].ty;
                let final_ty = if rv_ty == ElemTy::Ptr || exp_ty == ElemTy::Ptr {
                    lw.func.return_tys[idx] = ElemTy::Ptr;
                    ElemTy::Ptr
                } else {
                    exp_ty
                };
                let rvc = lw.coerce(root, rv, final_ty);
                let res_c = if lw.func.nodes[results[idx]].ty == final_ty {
                    results[idx]
                } else if final_ty == ElemTy::Ptr {
                    default_ret_val(&mut lw, root, ElemTy::Ptr)
                } else {
                    lw.coerce(root, results[idx], final_ty)
                };
                results[idx] = lw.push(
                    root,
                    final_ty,
                    Op::Select {
                        cond: rf,
                        t_val: rvc,
                        f_val: res_c,
                    },
                );
            }
        }
    }
    lw.func.set_results(root, results);
    let _ = crate::fe::normalize_counted_loops(&mut func);
    func.validate()
        .map_err(|e| FrontendError::new(format!("permissive RVSDG validation: {e}")))?;
    Ok(func)
}

pub(super) type PSnap = Vec<(String, Option<usize>, NodeId, ElemTy)>;

pub(super) struct PermLowerer<'a> {
    pub(super) func: &'a mut Function,
    pub(super) consts: BTreeMap<String, (i64, ElemTy)>,
    pub(super) vars: BTreeMap<String, PBind>,
    pub(super) field_bufs: BTreeMap<String, (u8, ElemTy)>,
    pub(super) nonzero_guards: BTreeMap<NodeId, NodeId>,
    pub(super) mem: NodeId,
    pub(super) ret_vals: Option<Vec<(NodeId, ElemTy)>>,
    pub(super) guard: Option<NodeId>,
    pub(super) broke: bool,
}

impl RvsdgEmit for PermLowerer<'_> {
    fn rvsdg_fn(&self) -> &Function {
        self.func
    }
    fn rvsdg_fn_mut(&mut self) -> &mut Function {
        self.func
    }
}

impl<'a> PermLowerer<'a> {
    pub(super) fn push(&mut self, reg: RegionId, ty: ElemTy, op: Op) -> NodeId {
        self.func.push_node(reg, ty, op)
    }
    pub(super) fn spawn(&mut self, vars: BTreeMap<String, PBind>, mem: NodeId) -> PermLowerer<'_> {
        PermLowerer {
            func: self.func,
            consts: self.consts.clone(),
            vars,
            field_bufs: self.field_bufs.clone(),
            nonzero_guards: self.nonzero_guards.clone(),
            mem,
            ret_vals: None,
            guard: self.guard,
            broke: false,
        }
    }
    pub(super) fn spawn_gamma(&mut self, reg: RegionId, snap: &PSnap) -> PermLowerer<'_> {
        let (bv, bm, _) = self.seed(reg, snap);
        let mut nz = self.nonzero_guards.clone();
        for (k, sub_idx, orig, _) in snap {
            if sub_idx.is_none()
                && let (Some(&g), Some(PBind::Scalar(arg, _))) =
                    (self.nonzero_guards.get(orig), bv.get(k))
            {
                nz.insert(*arg, g);
            }
        }
        let mut sub = self.spawn(bv, bm);
        sub.nonzero_guards = nz;
        sub
    }
    pub(super) fn snap(&self) -> PSnap {
        let mut out = Vec::new();
        for (k, b) in &self.vars {
            match b {
                PBind::Scalar(n, t) => out.push((k.clone(), None, *n, *t)),
                PBind::Tuple(items) => {
                    for (idx, item) in items.iter().enumerate() {
                        if let PBind::Scalar(n, t) = item {
                            out.push((k.clone(), Some(idx), *n, *t));
                        }
                    }
                }
                PBind::MutSliceElem { elem, chk, val, .. } => {
                    out.push((k.clone(), Some(0), *val, *elem));
                    out.push((k.clone(), Some(1), *chk, ElemTy::U64));
                }
                PBind::Buf(..) | PBind::Subslice { .. } => {}
            }
        }
        out
    }
    pub(super) fn seed(
        &mut self,
        reg: RegionId,
        snap: &PSnap,
    ) -> (BTreeMap<String, PBind>, NodeId, Vec<NodeId>) {
        seed_snap(&mut self.func, reg, &self.vars, snap)
    }
    pub(super) fn snap_out(
        &self,
        snap: &PSnap,
        vars: &BTreeMap<String, PBind>,
        mem: NodeId,
    ) -> Vec<NodeId> {
        let mut out: Vec<NodeId> = snap
            .iter()
            .map(|(k, sub_idx, orig, _)| match (sub_idx, vars.get(k)) {
                (None, Some(PBind::Scalar(n, _))) => *n,
                (Some(i), Some(PBind::Tuple(items))) => match items.get(*i) {
                    Some(PBind::Scalar(n, _)) => *n,
                    _ => *orig,
                },
                (Some(0), Some(PBind::MutSliceElem { val, .. })) => *val,
                (Some(1), Some(PBind::MutSliceElem { chk, .. })) => *chk,
                _ => *orig,
            })
            .collect();
        out.push(mem);
        out
    }
    pub(super) fn emit_gamma(
        &mut self,
        reg: RegionId,
        pred: NodeId,
        snap: &PSnap,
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
    pub(super) fn emit_host_effect(
        &mut self,
        reg: RegionId,
        tag_name: &str,
        args: Vec<NodeId>,
        ret_ty: ElemTy,
    ) -> NodeId {
        self.guard = None;
        self.func
            .hfx_val(reg, &mut self.mem, ret_ty, fnv1a_u16(tag_name), args)
    }
    pub(super) fn ensure_dynamic_buf(
        &mut self,
        key: &str,
        elem: ElemTy,
    ) -> (u8, ElemTy, Option<usize>) {
        self.ensure_buf_with_len(key, elem, None)
    }
    pub(super) fn ensure_buf_with_len(
        &mut self,
        key: &str,
        elem: ElemTy,
        static_len: Option<usize>,
    ) -> (u8, ElemTy, Option<usize>) {
        if let Some(&(id, e)) = self.field_bufs.get(key) {
            return (id, e, self.func.bufs[usize::from(id)].static_len);
        }
        let alias_group = next_unique_alias_group(&self.func.bufs);
        let id = self.func.add_buf(BufDecl {
            id: 0,
            name: key.to_owned(),
            elem_ty: elem,
            lanes: static_len.unwrap_or(0).min(usize::from(u16::MAX)) as u16,
            access: BufAccess::MutNoAlias,
            static_len,
            domain: elem.natural_domain(),
            pre_init: true,
            alias_group,
        });
        self.field_bufs.insert(key.to_owned(), (id, elem));
        (id, elem, static_len)
    }

    pub(super) fn lower_block(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        require_braces: bool,
    ) -> Result<PVal, FrontendError> {
        self.lower_block_inner(reg, c, require_braces, require_braces)
    }

    pub(super) fn lower_block_inner(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
        eat_open: bool,
        require_braces: bool,
    ) -> Result<PVal, FrontendError> {
        if eat_open {
            c.req_s("{")?;
        }
        let mut last = PVal::Unit;
        while c.pos < c.toks.len() && (!require_braces || !c.at_s("}")) {
            if c.eat_s(";") {
                last = PVal::Unit;
            } else if c.at_s("#") {
                c.skip_attr();
            } else if c.eat_k("const") {
                if c.at_k("fn") {
                    c.skip_type_or_impl();
                } else if !slices::try_parse_const_into(c, &mut self.consts) {
                    c.skip_to_semi();
                }
                last = PVal::Unit;
            } else if c.at_k("use") || c.at_k("type") || c.at_k("static") {
                c.skip_to_semi();
                last = PVal::Unit;
            } else if c.at_k("struct")
                || c.at_k("enum")
                || c.at_k("trait")
                || c.at_k("impl")
                || c.at_k("fn")
            {
                c.skip_type_or_impl();
                last = PVal::Unit;
            } else if (c.eat_k("unsafe") && c.at_s("{")) || c.at_s("{") {
                let inner = c.block()?;
                last = self.lower_block(reg, &mut Cur::new(&inner), true)?;
            } else if c.eat_k("let") {
                self.lower_let(reg, c)?;
                last = PVal::Unit;
            } else if c.eat_k("return") {
                let v = if c.at_s(";") || c.at_s("}") || c.at_s(",") {
                    PVal::Unit
                } else {
                    self.expr(reg, c, 0, true)?
                };
                let _ = c.eat_s(";");
                let vals: Vec<(NodeId, ElemTy)> = match v {
                    PVal::Unit => Vec::new(),
                    PVal::Scalar(n, t) => vec![(n, t)],
                    PVal::Tuple(t) => t
                        .into_iter()
                        .map(|x| x.as_scalar_or_push(self.func, reg))
                        .collect(),
                    PVal::Buf(b, ..) | PVal::Subslice { buf: b, .. } => {
                        vec![(self.push(reg, ElemTy::Ptr, Op::BufPtr(b)), ElemTy::Ptr)]
                    }
                    PVal::Iter(_) => vec![v.as_scalar_or_push(self.func, reg)],
                };
                if self.vars.contains_key("__ret_flag") {
                    let one = self.push(reg, ElemTy::Bool, Op::ConstInt(1));
                    self.vars
                        .insert("__ret_flag".to_owned(), PBind::Scalar(one, ElemTy::Bool));
                    for (k, &(vn, _)) in vals.iter().enumerate() {
                        let key = format!("__ret_{k}");
                        if let Some(PBind::Scalar(_, ety)) = self.vars.get(&key).cloned() {
                            let vn_ty = self.func.nodes[vn].ty;
                            let (cv, cty) = if vn_ty == ElemTy::Ptr {
                                (vn, ElemTy::Ptr)
                            } else if ety == ElemTy::Ptr {
                                (vn, vn_ty)
                            } else {
                                (self.coerce(reg, vn, ety), ety)
                            };
                            self.vars.insert(key, PBind::Scalar(cv, cty));
                        }
                    }
                    if self.vars.contains_key("__broke") {
                        self.vars
                            .insert("__broke".to_owned(), PBind::Scalar(one, ElemTy::Bool));
                        self.broke = true;
                    }
                }
                self.ret_vals = Some(vals);
                return finish_early_exit(c, require_braces);
            } else if c.eat_k("break") {
                if !c.at_s(";") && !c.at_s("}") && !c.at_s(",") {
                    let _ = self.expr(reg, c, 0, true)?;
                }
                let _ = c.eat_s(";");
                self.broke = true;
                if self.vars.contains_key("__broke") {
                    let one = self.push(reg, ElemTy::Bool, Op::ConstInt(1));
                    self.vars
                        .insert("__broke".to_owned(), PBind::Scalar(one, ElemTy::Bool));
                }
                return finish_early_exit(c, require_braces);
            } else if c.eat_k("continue") {
                let _ = c.eat_s(";");
                last = PVal::Unit;
            } else if c.at_k("for") || c.at_k("while") || c.at_k("loop") {
                self.lower_loop(reg, c)?;
                last = PVal::Unit;
            } else if c.at_k("if") {
                let v = self.lower_if(reg, c)?;
                last = if c.eat_s(";") { PVal::Unit } else { v };
            } else if c.at_k("match") {
                let v = self.lower_match(reg, c)?;
                last = if c.eat_s(";") { PVal::Unit } else { v };
            } else if let Some(v) = self.try_assign(reg, c)? {
                last = v;
            } else {
                let e = self.expr(reg, c, 0, true)?;
                last = if c.eat_s(";") { PVal::Unit } else { e };
            }
            if let Some(not_exited) = self.dynamic_not_exited(reg)
                && builtins::should_guard_remaining_block(
                    c,
                    require_braces,
                    self.vars.contains_key("__broke"),
                )
            {
                return self.guard_remaining_block(reg, not_exited, c, require_braces);
            }
        }
        if require_braces {
            c.req_s("}")?;
        }
        Ok(last)
    }

    fn lower_let(&mut self, reg: RegionId, c: &mut Cur<'_>) -> Result<(), FrontendError> {
        let pat_toks = c.read_until_top(&[":", "=", ";"], &[]);
        let ann = if c.eat_s(":") {
            Some(c.read_type_until_eq_semi())
        } else {
            None
        };
        if !c.eat_s("=") {
            let _ = c.eat_s(";");
            let z = self.push(reg, ElemTy::I64, Op::ConstInt(0));
            self.bind_pattern(&pat_toks, PVal::Scalar(z, ElemTy::I64), reg);
            return Ok(());
        }
        let slice = c.read_until_top(&[";"], &["else"]);
        let mut val = self.expr(reg, &mut Cur::new(&slice), 0, true)?;
        if c.eat_k("else") {
            let else_toks = c.block()?;
            let cond = self.emit_host_effect(reg, "let_else", Vec::new(), ElemTy::Bool);
            let snap = self.snap();
            let [br0, br1] = new_gamma_pair(self.func, reg);
            let (bv0, bm0, _) = self.seed(br0, &snap);
            let mut sub0 = self.spawn(bv0, bm0);
            let _ = sub0.lower_block(br0, &mut Cur::new(&else_toks), true)?;
            let out0 = sub0.snap_out(&snap, &sub0.vars, sub0.mem);
            self.func.set_results(br0, out0);
            let (_, _, out1) = self.seed(br1, &snap);
            self.func.set_results(br1, out1);
            let _ = self.emit_gamma(reg, cond, &snap, [br0, br1], Vec::new());
        }
        let _ = c.eat_s(";");
        if let Some(ann_toks) = ann {
            if matches!(val, PVal::Buf(..)) {
                val = self.apply_buf_let_annotation(&ann_toks, val);
            } else if let (PVal::Scalar(n, ty), PTy::Scalar(to)) =
                (&val, analyze_type_tokens(&ann_toks))
                && *ty != to
                && matches!(self.func.nodes[*n].op, Op::ConstInt(_))
            {
                val = PVal::Scalar(push_cast(self.func, reg, *n, to), to);
            }
        }
        self.bind_pattern(&pat_toks, val, reg);
        Ok(())
    }

    pub(super) fn bind_pattern(&mut self, pat: &[Tok], val: PVal, reg: RegionId) {
        if let PVal::Tuple(items) = &val
            && is_outer_paren_group(pat)
        {
            let slots = split_top_level(&pat[1..pat.len() - 1], ",");
            if slots.len() > 1 {
                for (slot, item) in slots.iter().zip(items.iter()) {
                    self.bind_pattern(slot, item.clone(), reg);
                }
                return;
            }
        }
        let names = extract_pattern_names(pat);
        if names.is_empty() {
            return;
        }
        match val {
            PVal::Buf(b, e, l) if names.len() == 1 => {
                self.vars.insert(names[0].clone(), PBind::Buf(b, e, l));
            }
            PVal::Subslice {
                buf,
                elem,
                start,
                len,
            } if names.len() == 1 => {
                self.vars.insert(
                    names[0].clone(),
                    PBind::Subslice {
                        buf,
                        elem,
                        start,
                        len,
                    },
                );
            }
            PVal::Tuple(items) if names.len() > 1 => {
                for (idx, name) in names.iter().enumerate() {
                    let item = items.get(idx).cloned().unwrap_or(PVal::Unit);
                    let b = pval_to_bind(item, self.func, reg);
                    self.vars.insert(name.clone(), b);
                }
            }
            PVal::Tuple(items) if names.len() == 1 => {
                let b = pval_to_bind(PVal::Tuple(items), self.func, reg);
                self.vars.insert(names[0].clone(), b);
            }
            other => {
                let (nid, ty) = other.as_scalar_or_push(self.func, reg);
                for (idx, name) in names.iter().enumerate() {
                    let (sn, st) = if idx == 0 {
                        (nid, ty)
                    } else {
                        (
                            self.emit_host_effect(reg, "pat_extract", vec![nid], ElemTy::I64),
                            ElemTy::I64,
                        )
                    };
                    self.vars.insert(name.clone(), PBind::Scalar(sn, st));
                }
            }
        }
    }

    fn try_assign(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
    ) -> Result<Option<PVal>, FrontendError> {
        let save = c.pos;
        if let Some(Tok::Id(name)) = c.peek().cloned() {
            c.pos += 1;
            if c.eat_s("[") {
                let idx_val = self.expr(reg, c, 0, true)?;
                if c.eat_s("]")
                    && let Some(op) = c.eat_assign()
                {
                    let rhs = self
                        .expr(reg, c, 0, true)?
                        .as_scalar_or_push(self.func, reg)
                        .0;
                    let _ = c.eat_s(";");
                    let idx = idx_val.as_scalar_or_push(self.func, reg).0;
                    let (buf, elem, chk) = match self.vars.get(&name).cloned() {
                        Some(PBind::Buf(b, e, l)) => (b, e, self.bounds_check(reg, b, l, idx)),
                        Some(PBind::Subslice {
                            buf,
                            elem,
                            start,
                            len,
                        }) => (
                            buf,
                            elem,
                            slices::checked_subslice_index(self.func, reg, buf, start, len, idx),
                        ),
                        _ => {
                            let (b, e, l) = self.ensure_dynamic_buf(&name, ElemTy::I64);
                            (b, e, self.bounds_check(reg, b, l, idx))
                        }
                    };
                    let raw = match op {
                        Some(b) => {
                            let cur = push_load_guarded(self.func, reg, self.mem, buf, elem, chk);
                            self.binop(reg, &b, cur, rhs, elem)
                        }
                        None => rhs,
                    };
                    let val = self.coerce(reg, raw, elem);
                    push_store_guarded(self.func, reg, &mut self.mem, buf, chk, val);
                    return Ok(Some(PVal::Unit));
                }
            } else if let Some(op) = c.eat_assign() {
                let rhs = self.expr(reg, c, 0, true)?;
                let _ = c.eat_s(";");
                if op.is_none() && matches!(rhs, PVal::Buf(..) | PVal::Subslice { .. }) {
                    let b = pval_to_bind(rhs, self.func, reg);
                    self.vars.insert(name, b);
                } else if let Some(PBind::Scalar(cur, ty)) = self.vars.get(&name).cloned() {
                    let rn = rhs.as_scalar_or_push(self.func, reg).0;
                    let next = match op {
                        Some(b) => self.binop(reg, &b, cur, rn, ty),
                        None => self.coerce(reg, rn, ty),
                    };
                    self.vars.insert(name, PBind::Scalar(next, ty));
                } else {
                    let (rn, rt) = rhs.as_scalar_or_push(self.func, reg);
                    self.vars.insert(name, PBind::Scalar(rn, rt));
                }
                return Ok(Some(PVal::Unit));
            }
        }
        c.pos = save;
        if let Some(assign_idx) = find_stmt_assign(c.toks, c.pos) {
            let lhs_toks = &c.toks[c.pos..assign_idx];
            c.pos = assign_idx;
            if let Some(op) = c.eat_assign() {
                let rhs = self.expr(reg, c, 0, true)?;
                let _ = c.eat_s(";");
                if let Some(mname) = deref_ident_name(lhs_toks)
                    && let Some(PBind::MutSliceElem {
                        buf,
                        elem,
                        chk,
                        val,
                    }) = self.vars.get(mname).cloned()
                {
                    let rn = rhs.as_scalar_or_push(self.func, reg).0;
                    let raw = match op {
                        Some(b) => self.binop(reg, &b, val, rn, elem),
                        None => rn,
                    };
                    let coerced = self.coerce(reg, raw, elem);
                    push_store_guarded(self.func, reg, &mut self.mem, buf, chk, coerced);
                    self.vars.insert(
                        mname.to_owned(),
                        PBind::MutSliceElem {
                            buf,
                            elem,
                            chk,
                            val: coerced,
                        },
                    );
                    return Ok(Some(PVal::Unit));
                }
                let lval = self.expr(reg, &mut Cur::new(lhs_toks), 0, true)?;
                let (ln, lt) = lval.as_scalar_or_push(self.func, reg);
                let rn = rhs.as_scalar_or_push(self.func, reg).0;
                let fv = match op {
                    Some(b) => self.binop(reg, &b, ln, rn, lt),
                    None => rn,
                };
                let _ = self.emit_host_effect(reg, "lhs_assign", vec![ln, fv], ElemTy::MemToken);
                return Ok(Some(PVal::Unit));
            }
        }
        c.pos = save;
        Ok(None)
    }
}

fn deref_ident_name(mut toks: &[Tok]) -> Option<&str> {
    while toks.len() >= 2 && toks[0].is_sym("(") && toks[toks.len() - 1].is_sym(")") {
        toks = &toks[1..toks.len() - 1];
    }
    match toks {
        [Tok::Sym(s), Tok::Id(name)] if s == "*" => Some(name.as_str()),
        [Tok::Sym(s), Tok::Sym(l), Tok::Id(name), Tok::Sym(r)]
            if s == "*" && l == "(" && r == ")" =>
        {
            Some(name.as_str())
        }
        _ => None,
    }
}

fn finish_early_exit(c: &mut Cur<'_>, require_braces: bool) -> Result<PVal, FrontendError> {
    while c.pos < c.toks.len() && (!require_braces || !c.at_s("}")) {
        c.pos += 1;
    }
    if require_braces {
        c.req_s("}")?;
    }
    Ok(PVal::Unit)
}

fn is_outer_paren_group(pat: &[Tok]) -> bool {
    if !(pat.first().is_some_and(|t| t.is_sym("(")) && pat.last().is_some_and(|t| t.is_sym(")"))) {
        return false;
    }
    let mut depth = 0usize;
    for (idx, tok) in pat.iter().enumerate() {
        if tok.is_sym("(") {
            depth += 1;
        } else if tok.is_sym(")") {
            depth = depth.saturating_sub(1);
            if depth == 0 && idx + 1 < pat.len() {
                return false;
            }
        }
    }
    depth == 0
}
