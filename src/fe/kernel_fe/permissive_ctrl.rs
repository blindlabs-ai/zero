//! Control-flow (`if`, `if let`, `match`, `for`, `while`, `while let`, `loop`) lowering for Tier-C.

use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, NodeId, Op, RegionId, RegionKind};

use super::super::lexer::{
    Cur, MAX_FE_NESTING_DEPTH, MAX_MATCH_ARMS, Tok, extract_pattern_names, is_pure_bool_rhs,
    split_top_level, split_top_level_range, try_parse_int_pat,
};
use super::super::shared::{emit_theta_projs, new_gamma_pair, range_cmp};
use super::iter::{
    bind_chain_pat, bind_pval_pat, bind_slice_legs, chain_min_len, eval_map_stages,
    split_tuple_pat_pair,
};
use super::{PBind, PVal, PermLowerer, SliceLegSpec, pval_to_bind};

pub(super) enum IterReduceKind {
    Sum(Option<ElemTy>),
    Fold(Vec<Tok>, Vec<Tok>, Vec<Tok>),
    Any(Vec<Tok>, Vec<Tok>),
    All(Vec<Tok>, Vec<Tok>),
}

impl<'a> PermLowerer<'a> {
    pub(super) fn lower_if(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
    ) -> Result<PVal, FrontendError> {
        self.with_depth(|me| me.lower_if_impl(reg, c))
    }

    fn lower_if_impl(&mut self, reg: RegionId, c: &mut Cur<'_>) -> Result<PVal, FrontendError> {
        c.eat_k("if");
        let (cond, let_pat) = if c.eat_k("let") {
            let pat = c.read_until_top(&["="], &[]);
            c.req_s("=")?;
            let cond_toks = c.until_top_brace();
            let scr = self.expr(reg, &mut Cur::new(&cond_toks), 0, false)?;
            let sn = scr.as_scalar_or_push(self.func, reg).0;
            (
                self.emit_host_effect(reg, "if_let", vec![sn], ElemTy::Bool),
                Some((pat, scr)),
            )
        } else {
            let cond_toks = c.until_top_brace();
            let (cn, ct) = self
                .expr(reg, &mut Cur::new(&cond_toks), 0, false)?
                .as_scalar_or_push(self.func, reg);
            (self.to_bool(reg, cn, ct), None)
        };
        let then_t = c.block()?;
        let else_t = if c.eat_k("else") {
            if c.at_k("if") {
                let mut w = vec![Tok::sym("{")];
                w.extend(c.else_if(true)?);
                w.push(Tok::sym("}"));
                w
            } else {
                c.block()?
            }
        } else {
            vec![Tok::sym("{"), Tok::sym("}")]
        };

        let snap = self.snap();
        let has_empty_else = else_t.len() == 2 && else_t[0].is_sym("{") && else_t[1].is_sym("}");
        let mut then_always_exited = false;
        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (mut val_ty, mut br_outs) = (None, Vec::new());
        for (br, toks, is_then) in [(br0, &else_t, false), (br1, &then_t, true)] {
            let mut sub = self.spawn_gamma(br, &snap);
            if is_then {
                if let Some((ref pat, ref scr)) = let_pat {
                    let (sn, st) = scr.as_scalar_or_push(sub.func, br);
                    sub.bind_pattern(pat, PVal::Scalar(sn, st), br);
                } else if crate::fe::is_guard_candidate(sub.func, cond) {
                    sub.guard = Some(cond);
                    sub.record_nonzero_from_cond(cond, cond);
                }
            }
            let tail = sub.lower_block(br, &mut Cur::new(toks), true)?;
            if is_then && let_pat.is_none() && (sub.ret_vals.is_some() || sub.broke) {
                then_always_exited = true;
            }
            let outs = sub.snap_out(&snap, &sub.vars, sub.mem);
            let tn = match tail {
                PVal::Scalar(n, t) => {
                    val_ty = Some(t);
                    Some(n)
                }
                PVal::Tuple(v) if !v.is_empty() => {
                    let (n, t) = v[0].as_scalar_or_push(sub.func, br);
                    val_ty = Some(t);
                    Some(n)
                }
                _ => None,
            };
            br_outs.push((br, outs, tn));
        }
        let mut tys: Vec<ElemTy> = snap.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        if let Some(vt) = val_ty {
            tys.push(vt);
        }
        for (br, mut outs, tn) in br_outs {
            if let Some(vt) = val_ty {
                let n = tn.unwrap_or_else(|| self.push(br, vt, Op::ConstInt(0)));
                outs.push(self.coerce(br, n, vt));
            }
            self.func.set_results(br, outs);
        }
        let projs = self.emit_gamma(reg, cond, &snap, [br0, br1], tys);
        if has_empty_else
            && then_always_exited
            && let_pat.is_none()
            && self.func.nodes[cond].ty == ElemTy::Bool
        {
            self.pending_neg_cond = Some(cond);
        }
        Ok(val_ty.map_or(PVal::Unit, |vt| PVal::Scalar(projs[snap.len() + 1], vt)))
    }

    pub(super) fn lower_match(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
    ) -> Result<PVal, FrontendError> {
        c.eat_k("match");
        let scr_toks = c.until_top_brace();
        let (scr_node, scr_ty) = self
            .expr(reg, &mut Cur::new(&scr_toks), 0, false)?
            .as_scalar_or_push(self.func, reg);
        c.req_s("{")?;
        let mut arms = Vec::new();
        while !c.at_s("}") && c.pos < c.toks.len() {
            if arms.len() >= MAX_MATCH_ARMS {
                return Err(FrontendError::new(format!(
                    "match_arms_exceeded: exceeds limit {MAX_MATCH_ARMS}"
                )));
            }
            let pat = c.read_until_top(&["=>"], &["if"]);
            let guard = if c.eat_k("if") {
                Some(c.read_until_top(&["=>"], &[]))
            } else {
                None
            };
            c.req_s("=>")?;
            let body = if c.at_s("{") {
                c.block()?
            } else {
                c.read_until_top(&[",", "}"], &[])
            };
            let _ = c.eat_s(",");
            arms.push((pat, guard, body));
        }
        c.req_s("}")?;
        if arms.is_empty() {
            return Ok(PVal::Unit);
        }
        self.lower_match_arms(reg, scr_node, scr_ty, &arms)
    }

    fn lower_match_arms(
        &mut self,
        reg: RegionId,
        scr_node: NodeId,
        scr_ty: ElemTy,
        arms: &[(Vec<Tok>, Option<Vec<Tok>>, Vec<Tok>)],
    ) -> Result<PVal, FrontendError> {
        if arms.len() > MAX_MATCH_ARMS {
            return Err(FrontendError::new(format!(
                "match_arms_exceeded: {} arms exceeds limit {MAX_MATCH_ARMS}",
                arms.len()
            )));
        }
        self.with_depth(|me| me.lower_match_arms_impl(reg, scr_node, scr_ty, arms))
    }

    fn lower_match_arms_impl(
        &mut self,
        reg: RegionId,
        scr_node: NodeId,
        scr_ty: ElemTy,
        arms: &[(Vec<Tok>, Option<Vec<Tok>>, Vec<Tok>)],
    ) -> Result<PVal, FrontendError> {
        let (pat, guard_toks, body) = &arms[0];
        let is_braced = body.first().is_some_and(|t| t.is_sym("{"));
        if arms.len() == 1 {
            let snap = self.snap();
            let mut sub = self.spawn(self.vars.clone(), self.mem);
            sub.bind_pattern(pat, PVal::Scalar(scr_node, scr_ty), reg);
            let res = sub.lower_block(reg, &mut Cur::new(body), is_braced)?;
            let (new_mem, out_vars) = (sub.mem, sub.vars);
            self.mem = new_mem;
            for (k, ..) in &snap {
                if let Some(v) = out_vars.get(k) {
                    self.vars.insert(k.clone(), v.clone());
                }
            }
            return Ok(res);
        }

        let mut pred = self.match_pat_pred(reg, scr_node, scr_ty, pat);
        if let Some(gt) = guard_toks {
            let (gn, gt_ty) = self
                .expr(reg, &mut Cur::new(gt), 0, true)?
                .as_scalar_or_push(self.func, reg);
            let gb = self.to_bool(reg, gn, gt_ty);
            pred = self.push(reg, ElemTy::Bool, Op::BitAnd(pred, gb));
        }

        let snap = self.snap();
        let [br0, br1] = new_gamma_pair(self.func, reg);
        let mut sub0 = self.spawn_gamma(br0, &snap);
        let res0 = sub0.lower_match_arms(br0, scr_node, scr_ty, &arms[1..])?;
        let mut outs0 = sub0.snap_out(&snap, &sub0.vars, sub0.mem);

        let mut sub1 = self.spawn_gamma(br1, &snap);
        if crate::fe::is_guard_candidate(sub1.func, pred) {
            sub1.guard = Some(pred);
            sub1.record_nonzero_from_cond(pred, pred);
        }
        sub1.bind_pattern(pat, PVal::Scalar(scr_node, scr_ty), br1);
        let res1 = sub1.lower_block(br1, &mut Cur::new(body), is_braced)?;
        let mut outs1 = sub1.snap_out(&snap, &sub1.vars, sub1.mem);

        let val_ty = match (&res0, &res1) {
            (PVal::Scalar(_, t), _) | (_, PVal::Scalar(_, t)) => Some(*t),
            _ => None,
        };
        let mut tys: Vec<ElemTy> = snap.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        if let Some(vt) = val_ty {
            tys.push(vt);
            let n0 = res0.as_scalar_or_push(self.func, br0).0;
            outs0.push(self.coerce(br0, n0, vt));
            let n1 = res1.as_scalar_or_push(self.func, br1).0;
            outs1.push(self.coerce(br1, n1, vt));
        }
        self.func.set_results(br0, outs0);
        self.func.set_results(br1, outs1);
        let projs = self.emit_gamma(reg, pred, &snap, [br0, br1], tys);
        Ok(val_ty.map_or(PVal::Unit, |vt| PVal::Scalar(projs[snap.len() + 1], vt)))
    }

    fn match_pat_pred(
        &mut self,
        reg: RegionId,
        scr: NodeId,
        scr_ty: ElemTy,
        pat: &[Tok],
    ) -> NodeId {
        let mut preds = Vec::new();
        for arm in split_top_level(pat, "|") {
            if arm.is_empty() {
                continue;
            }
            let Some((lo, hi, incl)) = try_parse_int_pat(&mut Cur::new(&arm)) else {
                return self.emit_host_effect(reg, "match_arm", vec![scr], ElemTy::Bool);
            };
            let lo_c = self.push(reg, scr_ty, Op::ConstInt(lo));
            let pred = if let Some(hi_v) = hi {
                let hi_c = self.push(reg, scr_ty, Op::ConstInt(hi_v));
                let ge_k = if scr_ty.is_unsigned() {
                    CmpKind::Uge
                } else {
                    CmpKind::Ge
                };
                let ge = self.push(reg, ElemTy::Bool, Op::Cmp(ge_k, scr, lo_c));
                let le = self.push(
                    reg,
                    ElemTy::Bool,
                    Op::Cmp(range_cmp(scr_ty.is_unsigned(), incl), scr, hi_c),
                );
                self.push(reg, ElemTy::Bool, Op::BitAnd(ge, le))
            } else {
                self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Eq, scr, lo_c))
            };
            preds.push(pred);
        }
        let Some(mut acc) = preds.first().copied() else {
            return self.emit_host_effect(reg, "match_arm", vec![scr], ElemTy::Bool);
        };
        for &p in &preds[1..] {
            acc = self.push(reg, ElemTy::Bool, Op::BitOr(acc, p));
        }
        acc
    }

    pub(super) fn lower_loop(
        &mut self,
        reg: RegionId,
        c: &mut Cur<'_>,
    ) -> Result<(), FrontendError> {
        self.with_depth(|me| me.lower_loop_impl(reg, c))
    }

    fn lower_loop_impl(&mut self, reg: RegionId, c: &mut Cur<'_>) -> Result<(), FrontendError> {
        enum LoopKind {
            ForRange(String, NodeId, ElemTy, NodeId, CmpKind),
            ForSlices {
                idx_key: String,
                idx_var: Option<String>,
                legs: Vec<(String, bool, SliceLegSpec)>,
                map_stages: Vec<(Vec<Tok>, Vec<Tok>)>,
                out_pat: Vec<Tok>,
                start_node: NodeId,
                len: NodeId,
            },
            ForChunks {
                idx_key: String,
                legs: Vec<(String, ElemTy, Option<usize>)>,
                chunk_sz: NodeId,
                end_len: NodeId,
            },
            While(Vec<Tok>),
            WhileLet(Vec<Tok>, Vec<Tok>),
            Infinite,
        }

        let (kind, init_cond, body) = if c.eat_k("for") {
            let pat = c.read_until_top(&[], &["in"]);
            let iv = extract_pattern_names(&pat)
                .into_iter()
                .next()
                .unwrap_or_else(|| "_for_iv".to_owned());
            let _ = c.eat_k("in");
            let iter_toks = c.until_top_brace();
            let body = c.block()?;
            if let Some((st_t, en_t, incl)) = split_top_level_range(&iter_toks) {
                let (en_raw, en_ty) = self
                    .expr(reg, &mut Cur::new(&en_t), 0, false)?
                    .as_scalar_or_push(self.func, reg);
                let (st, sty) = match st_t.as_slice() {
                    [Tok::Int(k, None)]
                        if *k >= 0
                            && en_ty.is_int()
                            && en_ty != ElemTy::Bool
                            && en_ty.natural_domain().contains(i128::from(*k)) =>
                    {
                        (self.push(reg, en_ty, Op::ConstInt(*k)), en_ty)
                    }
                    _ => self
                        .expr(reg, &mut Cur::new(&st_t), 0, false)?
                        .as_scalar_or_push(self.func, reg),
                };
                let en = self.coerce(reg, en_raw, sty);
                let cmp = range_cmp(sty.is_unsigned(), incl);
                let cond = self.push(reg, ElemTy::Bool, Op::Cmp(cmp, st, en));
                (LoopKind::ForRange(iv, st, sty, en, cmp), cond, body)
            } else if let Some(chunk_legs) = self.try_iter_chunks(reg, &iter_toks) {
                let first = &chunk_legs[0];
                let chunk_sz = first.3;
                let st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                let mut en = crate::fe::buf_len_node(self.func, reg, first.1);
                for cl in &chunk_legs[1..] {
                    let other_len = crate::fe::buf_len_node(self.func, reg, cl.1);
                    en = self.push(reg, ElemTy::U64, Op::Min(en, other_len));
                }
                let init_end = self.push(reg, ElemTy::U64, Op::Add(st, chunk_sz));
                let cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ule, init_end, en));
                let idx_key = format!("__idx_chunk_{}", self.func.regions.len());
                let pat_names: Vec<String> = if chunk_legs.len() >= 2 {
                    let (p0, p1) = split_tuple_pat_pair(&pat);
                    vec![
                        extract_pattern_names(p0)
                            .into_iter()
                            .next()
                            .unwrap_or_else(|| iv.clone()),
                        extract_pattern_names(p1)
                            .into_iter()
                            .next()
                            .unwrap_or_else(|| "_for_iv_1".to_owned()),
                    ]
                } else {
                    vec![iv.clone()]
                };
                let legs = chunk_legs
                    .into_iter()
                    .enumerate()
                    .map(|(k, (_, _, elem, _, static_chunk))| {
                        let nm = pat_names.get(k).cloned().unwrap_or_else(|| iv.clone());
                        (nm, elem, static_chunk)
                    })
                    .collect();
                (
                    LoopKind::ForChunks {
                        idx_key,
                        legs,
                        chunk_sz,
                        end_len: en,
                    },
                    cond,
                    body,
                )
            } else if let Some(chain) = self.try_iter_slice_chain(reg, &iter_toks)? {
                let mut len = chain_min_len(self.func, reg, &chain.legs);
                let has_maps = !chain.map_stages.is_empty();
                let bind_pat = if has_maps { &chain.map_stages[0].0 } else { &pat };
                let (idx_var, mut legs) = bind_chain_pat(bind_pat, &chain);
                let mut st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                if !has_maps
                    && legs.len() == 1
                    && idx_var.is_none()
                    && let Some((lo, hi)) =
                        super::slices::unwrap_subslice_iter_bounds(self.func, &mut legs[0].2)
                {
                    (st, len) = (lo, hi);
                }
                let cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, st, len));
                let idx_key = format!("__idx_slice_{}", self.func.regions.len());
                (
                    LoopKind::ForSlices {
                        idx_key,
                        idx_var,
                        legs,
                        map_stages: chain.map_stages,
                        out_pat: pat,
                        start_node: st,
                        len,
                    },
                    cond,
                    body,
                )
            } else {
                let it_n = self
                    .expr(reg, &mut Cur::new(&iter_toks), 0, false)?
                    .as_scalar_or_push(self.func, reg)
                    .0;
                let cond = self.emit_host_effect(reg, "iter_has_next", vec![it_n], ElemTy::Bool);
                (LoopKind::WhileLet(pat, iter_toks), cond, body)
            }
        } else if c.eat_k("while") {
            if c.eat_k("let") {
                let pat = c.read_until_top(&["="], &[]);
                c.req_s("=")?;
                let expr_t = c.until_top_brace();
                let body = c.block()?;
                let ev = self
                    .expr(reg, &mut Cur::new(&expr_t), 0, false)?
                    .as_scalar_or_push(self.func, reg)
                    .0;
                let cond = self.emit_host_effect(reg, "while_let", vec![ev], ElemTy::Bool);
                (LoopKind::WhileLet(pat, expr_t), cond, body)
            } else {
                let ctoks = c.until_top_brace();
                let body = c.block()?;
                let (cn, ct) = self
                    .expr(reg, &mut Cur::new(&ctoks), 0, false)?
                    .as_scalar_or_push(self.func, reg);
                (LoopKind::While(ctoks), self.to_bool(reg, cn, ct), body)
            }
        } else {
            let _ = c.eat_k("loop");
            let body = c.block()?;
            (
                LoopKind::Infinite,
                self.push(reg, ElemTy::Bool, Op::ConstInt(1)),
                body,
            )
        };

        let has_break_or_ret = body.iter().any(|t| t.is_kw("break") || t.is_kw("return"));
        let prev_broke = has_break_or_ret.then(|| {
            let z = self.push(reg, ElemTy::Bool, Op::ConstInt(0));
            self.vars
                .insert("__broke".to_owned(), PBind::Scalar(z, ElemTy::Bool))
        });

        let (mut lvars, mut extra_iv, mut prev_chunk_bind) = (self.snap(), None, None);
        match &kind {
            LoopKind::ForRange(iv, st, ty, ..) => {
                if !lvars.iter().any(|v| v.0 == *iv && v.1.is_none()) {
                    lvars.push((iv.clone(), None, *st, *ty));
                    extra_iv = Some(iv.clone());
                }
            }
            LoopKind::ForSlices {
                idx_key,
                start_node,
                ..
            } => {
                lvars.push((idx_key.clone(), None, *start_node, ElemTy::U64));
                extra_iv = Some(idx_key.clone());
            }
            LoopKind::ForChunks { idx_key, legs, .. } => {
                let st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                lvars.push((idx_key.clone(), None, st, ElemTy::U64));
                extra_iv = Some(idx_key.clone());
                let prevs: Vec<(String, Option<PBind>)> = legs
                    .iter()
                    .map(|(nm, _, _)| (nm.clone(), self.vars.get(nm).cloned()))
                    .collect();
                prev_chunk_bind = Some(prevs);
            }
            _ => {}
        }

        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (_, _, s_args) = self.seed(br0, &lvars);
        self.func.set_results(br0, s_args);
        let (_, _, r_in) = self.seed(br1, &lvars);
        let tb = self
            .func
            .new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
        let (tvars, tmem, _) = self.seed(tb, &lvars);
        let mut sub = self.spawn(tvars, tmem);

        match &kind {
            LoopKind::ForRange(iv, _, _, end, cmp) => {
                let g = if let Some(&PBind::Scalar(cur_iv, _)) = sub.vars.get(iv) {
                    sub.push(tb, ElemTy::Bool, Op::Cmp(*cmp, cur_iv, *end))
                } else {
                    init_cond
                };
                if crate::fe::is_guard_candidate(sub.func, g) {
                    sub.guard = Some(g);
                }
            }
            LoopKind::ForSlices {
                idx_key,
                idx_var,
                legs,
                map_stages,
                out_pat,
                len,
                ..
            } => {
                let idx_n = sub.scalar_var(idx_key);
                let g = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx_n, *len));
                if crate::fe::is_guard_candidate(sub.func, g) {
                    sub.guard = Some(g);
                }
                if map_stages.is_empty() {
                    bind_slice_legs(&mut sub, tb, idx_n, idx_var.as_deref(), legs);
                } else {
                    let mapped =
                        eval_map_stages(&mut sub, tb, idx_n, idx_var.as_deref(), legs, map_stages)?;
                    bind_pval_pat(&mut sub, tb, out_pat, &mapped);
                }
            }
            LoopKind::ForChunks {
                idx_key,
                legs,
                chunk_sz,
                end_len,
            } => {
                let idx_n = sub.scalar_var(idx_key);
                let cur_end = sub.push(tb, ElemTy::U64, Op::Add(idx_n, *chunk_sz));
                let g = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ule, cur_end, *end_len));
                if crate::fe::is_guard_candidate(sub.func, g) {
                    sub.guard = Some(g);
                }
                for (iv, elem, static_chunk) in legs {
                    let cname = format!("chunk_{}", sub.func.bufs.len());
                    let (cbuf, celem, clen) =
                        sub.ensure_buf_with_len(&cname, *elem, *static_chunk);
                    sub.vars.insert(iv.clone(), PBind::Buf(cbuf, celem, clen));
                }
            }
            LoopKind::While(ctoks) => {
                if is_pure_bool_rhs(ctoks, 0, 0, true) {
                    let (cn, ct) = sub
                        .expr(tb, &mut Cur::new(ctoks), 0, false)?
                        .as_scalar_or_push(sub.func, tb);
                    let g = sub.to_bool(tb, cn, ct);
                    if crate::fe::is_guard_candidate(sub.func, g) {
                        sub.guard = Some(g);
                        sub.record_nonzero_from_cond(g, g);
                    }
                } else if crate::fe::is_guard_candidate(sub.func, init_cond) {
                    sub.guard = Some(init_cond);
                }
            }
            LoopKind::WhileLet(pat, expr_t) => {
                let ev = sub.expr(tb, &mut Cur::new(expr_t), 0, true)?;
                sub.bind_pattern(pat, ev, tb);
            }
            LoopKind::Infinite => {}
        }

        let _ = sub.lower_block(tb, &mut Cur::new(&body), true)?;
        let brk_node = match sub.vars.get("__broke") {
            Some(PBind::Scalar(n, _)) => Some(*n),
            _ => None,
        };
        let next_cond = if sub.broke
            || brk_node.is_some_and(|n| matches!(sub.func.nodes[n].op, Op::ConstInt(1)))
        {
            sub.push(tb, ElemTy::Bool, Op::ConstInt(0))
        } else {
            let raw_cond = match &kind {
                LoopKind::ForRange(iv, _, ty, end, cmp) => {
                    let cur = match sub.vars.get(iv) {
                        Some(PBind::Scalar(n, _)) => *n,
                        _ => sub.push(tb, *ty, Op::ConstInt(0)),
                    };
                    let one = sub.push(tb, *ty, Op::ConstInt(1));
                    let ni = sub.push(tb, *ty, Op::Add(cur, one));
                    sub.vars.insert(iv.clone(), PBind::Scalar(ni, *ty));
                    sub.push(tb, ElemTy::Bool, Op::Cmp(*cmp, ni, *end))
                }
                LoopKind::ForSlices { idx_key, len, .. } => {
                    let cur = sub.scalar_var(idx_key);
                    let one = sub.push(tb, ElemTy::U64, Op::ConstInt(1));
                    let ni = sub.push(tb, ElemTy::U64, Op::Add(cur, one));
                    sub.vars
                        .insert(idx_key.clone(), PBind::Scalar(ni, ElemTy::U64));
                    sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, *len))
                }
                LoopKind::ForChunks {
                    idx_key,
                    chunk_sz,
                    end_len,
                    ..
                } => {
                    let cur = sub.scalar_var(idx_key);
                    let ni = sub.push(tb, ElemTy::U64, Op::Add(cur, *chunk_sz));
                    sub.vars
                        .insert(idx_key.clone(), PBind::Scalar(ni, ElemTy::U64));
                    let next_end = sub.push(tb, ElemTy::U64, Op::Add(ni, *chunk_sz));
                    sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ule, next_end, *end_len))
                }
                LoopKind::While(ctoks) => {
                    let (cn, ct) = sub
                        .expr(tb, &mut Cur::new(ctoks), 0, false)?
                        .as_scalar_or_push(sub.func, tb);
                    sub.to_bool(tb, cn, ct)
                }
                LoopKind::WhileLet(_, expr_t) => {
                    let ev = sub
                        .expr(tb, &mut Cur::new(expr_t), 0, true)?
                        .as_scalar_or_push(sub.func, tb)
                        .0;
                    sub.emit_host_effect(tb, "while_let_next", vec![ev], ElemTy::Bool)
                }
                LoopKind::Infinite => {
                    sub.emit_host_effect(tb, "loop_next", Vec::new(), ElemTy::Bool)
                }
            };
            if let Some(bn) = brk_node
                && !matches!(sub.func.nodes[bn].op, Op::ConstInt(0))
            {
                let z = sub.push(tb, ElemTy::Bool, Op::ConstInt(0));
                let not_brk = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Eq, bn, z));
                sub.push(tb, ElemTy::Bool, Op::BitAnd(not_brk, raw_cond))
            } else {
                raw_cond
            }
        };

        let mut tres = vec![next_cond];
        tres.extend(sub.snap_out(&lvars, &sub.vars, sub.mem));
        self.func.set_results(tb, tres);
        let mut tys: Vec<ElemTy> = lvars.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        let r_outs = emit_theta_projs(self.func, br1, r_in, tb, &tys);
        self.func.set_results(br1, r_outs);
        let _ = self.emit_gamma(reg, init_cond, &lvars, [br0, br1], tys);
        if let Some(iv) = extra_iv {
            self.vars.remove(&iv);
        }
        if let Some(prev) = prev_broke {
            match prev {
                Some(b) => {
                    self.vars.insert("__broke".to_owned(), b);
                }
                None => {
                    self.vars.remove("__broke");
                }
            }
        }
        if let Some(prevs) = prev_chunk_bind {
            for (cname, prev) in prevs {
                match prev {
                    Some(b) => {
                        self.vars.insert(cname, b);
                    }
                    None => {
                        self.vars.remove(&cname);
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn bind_pattern(&mut self, pat: &[Tok], val: PVal, reg: RegionId) {
        self.bind_pattern_at(pat, val, reg, 0);
    }

    fn bind_pattern_at(&mut self, pat: &[Tok], val: PVal, reg: RegionId, depth: u16) {
        if depth >= MAX_FE_NESTING_DEPTH {
            return;
        }
        if let PVal::Tuple(items) = &val
            && is_outer_paren_group(pat)
        {
            let slots = split_top_level(&pat[1..pat.len() - 1], ",");
            if slots.len() > 1 {
                for (slot, item) in slots.iter().zip(items.iter()) {
                    self.bind_pattern_at(slot, item.clone(), reg, depth + 1);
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
