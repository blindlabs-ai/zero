//! Control-flow (`if`, `if let`, `match`, `for`, `while`, `while let`, `loop`) lowering for Tier-C.

use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, NodeId, Op, RegionId, RegionKind};

use super::super::lexer::{
    Cur, Tok, extract_pattern_names, is_pure_bool_rhs, split_top_level, split_top_level_range,
    try_parse_int_pat,
};
use super::super::shared::{
    RvsdgEmit, emit_theta_projs, new_gamma_pair, push_load_guarded, range_cmp,
};
use super::{PBind, PVal, PermLowerer, SliceIterChain, SliceLegSpec};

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
        enum LoopKind {
            ForRange(String, NodeId, ElemTy, NodeId, CmpKind),
            ForSlices {
                idx_key: String,
                idx_var: Option<String>,
                legs: Vec<(String, bool, SliceLegSpec)>,
                start_node: NodeId,
                len: NodeId,
            },
            ForChunks {
                idx_key: String,
                iv: String,
                elem: ElemTy,
                chunk_sz: NodeId,
                static_chunk: Option<usize>,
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
            } else if let Some((buf, elem, arg_toks)) = self.try_iter_chunks(&iter_toks) {
                let sz_raw = self
                    .expr(reg, &mut Cur::new(&arg_toks), 0, false)?
                    .as_scalar_or_push(self.func, reg)
                    .0;
                let chunk_sz = self.coerce(reg, sz_raw, ElemTy::U64);
                let static_chunk = crate::ir::util::const_i64(self.func, sz_raw)
                    .filter(|&k| k > 0)
                    .and_then(|k| usize::try_from(k).ok());
                let st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                let en = crate::fe::buf_len_node(self.func, reg, buf);
                let init_end = self.push(reg, ElemTy::U64, Op::Add(st, chunk_sz));
                let cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ule, init_end, en));
                let idx_key = format!("__idx_chunk_{}", self.func.regions.len());
                (
                    LoopKind::ForChunks {
                        idx_key,
                        iv,
                        elem,
                        chunk_sz,
                        static_chunk,
                        end_len: en,
                    },
                    cond,
                    body,
                )
            } else if let Some(chain) = self.try_iter_slice_chain(reg, &iter_toks)? {
                let mut len = chain_min_len(self.func, reg, &chain.legs);
                let (idx_var, mut legs) = bind_chain_pat(&pat, &chain);
                let mut st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                if legs.len() == 1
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
            LoopKind::ForChunks { idx_key, iv, .. } => {
                let st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
                lvars.push((idx_key.clone(), None, st, ElemTy::U64));
                extra_iv = Some(idx_key.clone());
                prev_chunk_bind = Some((iv.clone(), self.vars.get(iv).cloned()));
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
                len,
                ..
            } => {
                let idx_n = sub.scalar_var(idx_key);
                let g = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx_n, *len));
                if crate::fe::is_guard_candidate(sub.func, g) {
                    sub.guard = Some(g);
                }
                bind_slice_legs(&mut sub, tb, idx_n, idx_var.as_deref(), legs);
            }
            LoopKind::ForChunks {
                idx_key,
                iv,
                elem,
                chunk_sz,
                static_chunk,
                end_len,
            } => {
                let idx_n = sub.scalar_var(idx_key);
                let cur_end = sub.push(tb, ElemTy::U64, Op::Add(idx_n, *chunk_sz));
                let g = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ule, cur_end, *end_len));
                if crate::fe::is_guard_candidate(sub.func, g) {
                    sub.guard = Some(g);
                }
                let cname = format!("chunk_{}", sub.func.bufs.len());
                let (cbuf, celem, clen) = sub.ensure_buf_with_len(&cname, *elem, *static_chunk);
                sub.vars.insert(iv.clone(), PBind::Buf(cbuf, celem, clen));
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
        if let Some((cname, prev)) = prev_chunk_bind {
            match prev {
                Some(b) => {
                    self.vars.insert(cname, b);
                }
                None => {
                    self.vars.remove(&cname);
                }
            }
        }
        Ok(())
    }

    fn scalar_var(&self, name: &str) -> NodeId {
        match self.vars.get(name) {
            Some(PBind::Scalar(n, _)) => *n,
            _ => unreachable!(),
        }
    }

    fn try_iter_chunks(&self, toks: &[Tok]) -> Option<(u8, ElemTy, Vec<Tok>)> {
        let mut i = usize::from(toks.first().is_some_and(|t| t.is_sym("&")));
        i += usize::from(toks.get(i).is_some_and(|t| t.is_kw("mut")));
        let Tok::Id(name) = toks.get(i)? else {
            return None;
        };
        let PBind::Buf(b, e, _) = self.vars.get(name).cloned()? else {
            return None;
        };
        let rest = &toks[i + 1..];
        let ok = matches!(
            rest.get(..3),
            Some([Tok::Sym(d), Tok::Id(m), Tok::Sym(l)])
                if d == "." && (m == "chunks_exact" || m == "chunks_exact_mut") && l == "("
        );
        (ok && rest.len() >= 5 && rest.last().is_some_and(|t| t.is_sym(")")))
            .then(|| (b, e, rest[3..rest.len() - 1].to_vec()))
    }

    fn try_iter_slice_chain(
        &mut self,
        reg: RegionId,
        toks: &[Tok],
    ) -> Result<Option<SliceIterChain>, FrontendError> {
        let (mut slice_toks, mut is_enum, mut force_imm) = (toks, false, false);
        if let Some(head) = strip_trailing_zero_arg_method(slice_toks, &["enumerate"]) {
            is_enum = true;
            slice_toks = head;
        }
        if let Some(head) = strip_trailing_zero_arg_method(slice_toks, &["copied", "cloned"]) {
            force_imm = true;
            slice_toks = head;
        }
        let mut legs = if let Some((lhs_t, rhs_t)) = split_trailing_zip(slice_toks) {
            let Some(leg_a) = self.try_iter_slice_leg(reg, lhs_t)? else {
                return Ok(None);
            };
            let Some(leg_b) = self.try_iter_slice_leg(reg, rhs_t)? else {
                return Ok(None);
            };
            vec![leg_a, leg_b]
        } else {
            let Some(leg) = self.try_iter_slice_leg(reg, slice_toks)? else {
                return Ok(None);
            };
            vec![leg]
        };
        if force_imm {
            for leg in &mut legs {
                leg.is_mut = false;
            }
        }
        Ok(Some(SliceIterChain { legs, is_enum }))
    }

    fn try_iter_slice_leg(
        &mut self,
        reg: RegionId,
        toks: &[Tok],
    ) -> Result<Option<SliceLegSpec>, FrontendError> {
        let (mut slice_toks, mut force_imm) = (toks, false);
        if let Some(head) = strip_trailing_zero_arg_method(slice_toks, &["copied", "cloned"]) {
            force_imm = true;
            slice_toks = head;
        }
        let (mut explicit_iter, mut explicit_mut) = (false, false);
        if let Some(head) = strip_trailing_zero_arg_method(slice_toks, &["iter"]) {
            explicit_iter = true;
            slice_toks = head;
        } else if let Some(head) = strip_trailing_zero_arg_method(slice_toks, &["iter_mut"]) {
            explicit_mut = true;
            slice_toks = head;
        }
        slice_toks = super::slices::strip_slice_view_toks(slice_toks);
        let mut i = usize::from(slice_toks.first().is_some_and(|t| t.is_sym("&")));
        i += usize::from(slice_toks.get(i).is_some_and(|t| t.is_kw("mut")));
        let Some(Tok::Id(name)) = slice_toks.get(i) else {
            return Ok(None);
        };
        if !matches!(
            self.vars.get(name),
            Some(PBind::Buf(..) | PBind::Subslice { .. })
        ) {
            return Ok(None);
        }
        let rest = &slice_toks[i + 1..];
        let is_sub = !rest.is_empty()
            && rest.first().is_some_and(|t| t.is_sym("["))
            && rest.last().is_some_and(|t| t.is_sym("]"))
            && rest.iter().any(|t| t.is_sym("..") || t.is_sym("..="));
        if !rest.is_empty() && !is_sub {
            return Ok(None);
        }
        let (buf, elem, start, len) = match self.expr(reg, &mut Cur::new(slice_toks), 0, false)? {
            PVal::Buf(b, e, _) => (b, e, None, crate::fe::buf_len_node(self.func, reg, b)),
            PVal::Subslice {
                buf,
                elem,
                start,
                len,
            } => (buf, elem, start, len),
            _ => return Ok(None),
        };
        let buf_writable = self
            .func
            .bufs
            .get(usize::from(buf))
            .is_some_and(|d| d.access != crate::ir::BufAccess::ReadOnly);
        let is_mut = !force_imm && !explicit_iter && buf_writable && (explicit_mut || true);
        Ok(Some(SliceLegSpec {
            buf,
            elem,
            start,
            len,
            is_mut,
        }))
    }

    pub(super) fn lower_iter_reduction(
        &mut self,
        reg: RegionId,
        chain: SliceIterChain,
        kind: IterReduceKind,
    ) -> Result<PVal, FrontendError> {
        let len = chain_min_len(self.func, reg, &chain.legs);
        let (acc_name, acc_init, acc_ty, elem_pat, body_opt, mode) = match kind {
            IterReduceKind::Sum(opt_ty) => {
                let ty = opt_ty.unwrap_or(chain.legs[0].elem);
                let z = if ty.is_float() {
                    self.push(reg, ty, Op::ConstF32(0))
                } else {
                    self.push(reg, ty, Op::ConstInt(0))
                };
                (None, z, ty, Vec::new(), None, 0u8)
            }
            IterReduceKind::Fold(init_t, params_t, body_t) => {
                let (init_n, ty) = self
                    .expr(reg, &mut Cur::new(&init_t), 0, true)?
                    .as_scalar_or_push(self.func, reg);
                let parts = split_top_level(&params_t, ",");
                let acc_n = parts
                    .first()
                    .and_then(|p| extract_pattern_names(p).into_iter().next());
                let ep = parts.get(1).cloned().unwrap_or_default();
                (acc_n, init_n, ty, ep, Some(body_t), 1u8)
            }
            IterReduceKind::Any(params_t, body_t) => (
                None,
                self.c_bool(reg, false),
                ElemTy::Bool,
                params_t,
                Some(body_t),
                2u8,
            ),
            IterReduceKind::All(params_t, body_t) => (
                None,
                self.c_bool(reg, true),
                ElemTy::Bool,
                params_t,
                Some(body_t),
                3u8,
            ),
        };
        let (idx_var, legs) = bind_chain_pat(&elem_pat, &chain);
        let st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
        let init_cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, st, len));

        let mut lvars = self.snap();
        let idx_key = format!("__red_idx_{}", self.func.nodes.len());
        let acc_key = format!("__red_acc_{}", self.func.nodes.len());
        lvars.push((idx_key.clone(), None, st, ElemTy::U64));
        lvars.push((acc_key.clone(), None, acc_init, acc_ty));

        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (_, _, s_args) = self.seed(br0, &lvars);
        self.func.set_results(br0, s_args);
        let (_, _, r_in) = self.seed(br1, &lvars);
        let tb = self
            .func
            .new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
        let (tvars, tmem, _) = self.seed(tb, &lvars);
        let mut sub = self.spawn(tvars, tmem);

        let idx_n = sub.scalar_var(&idx_key);
        let acc_n = sub.scalar_var(&acc_key);
        let g = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx_n, len));
        if crate::fe::is_guard_candidate(sub.func, g) {
            sub.guard = Some(g);
        }
        let first_ld = bind_slice_legs(&mut sub, tb, idx_n, idx_var.as_deref(), &legs);
        if let Some(an) = acc_name {
            sub.vars.insert(an, PBind::Scalar(acc_n, acc_ty));
        }
        let (next_acc, stop_early) = match (mode, body_opt) {
            (0, _) => {
                let c_ld = first_ld
                    .map(|n| sub.coerce(tb, n, acc_ty))
                    .unwrap_or_else(|| sub.push(tb, acc_ty, Op::ConstInt(0)));
                (sub.binop(tb, "+", acc_n, c_ld, acc_ty), None)
            }
            (1, Some(bt)) => {
                let braced = bt.first().is_some_and(|t| t.is_sym("{"));
                let res_n = sub
                    .lower_block(tb, &mut Cur::new(&bt), braced)?
                    .as_scalar_or_push(sub.func, tb)
                    .0;
                (sub.coerce(tb, res_n, acc_ty), None)
            }
            (2 | 3, Some(bt)) => {
                let braced = bt.first().is_some_and(|t| t.is_sym("{"));
                let (pn, pt) = sub
                    .lower_block(tb, &mut Cur::new(&bt), braced)?
                    .as_scalar_or_push(sub.func, tb);
                let pb = sub.to_bool(tb, pn, pt);
                if mode == 2 {
                    let na = sub.push(tb, ElemTy::Bool, Op::BitOr(acc_n, pb));
                    let f = sub.c_bool(tb, false);
                    let keep_going = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Eq, na, f));
                    (na, Some(keep_going))
                } else {
                    let na = sub.push(tb, ElemTy::Bool, Op::BitAnd(acc_n, pb));
                    (na, Some(na))
                }
            }
            _ => (acc_n, None),
        };
        sub.vars
            .insert(acc_key.clone(), PBind::Scalar(next_acc, acc_ty));
        let one = sub.push(tb, ElemTy::U64, Op::ConstInt(1));
        let ni = sub.push(tb, ElemTy::U64, Op::Add(idx_n, one));
        sub.vars
            .insert(idx_key.clone(), PBind::Scalar(ni, ElemTy::U64));
        let in_bounds = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, len));
        let next_cond = match stop_early {
            Some(kg) => sub.push(tb, ElemTy::Bool, Op::BitAnd(kg, in_bounds)),
            None => in_bounds,
        };

        let mut tres = vec![next_cond];
        tres.extend(sub.snap_out(&lvars, &sub.vars, sub.mem));
        self.func.set_results(tb, tres);
        let mut tys: Vec<ElemTy> = lvars.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        let r_outs = emit_theta_projs(self.func, br1, r_in, tb, &tys);
        self.func.set_results(br1, r_outs);
        let projs = self.emit_gamma(reg, init_cond, &lvars, [br0, br1], tys);
        self.vars.remove(&idx_key);
        self.vars.remove(&acc_key);
        Ok(PVal::Scalar(projs[lvars.len() - 1], acc_ty))
    }
}

fn chain_min_len(func: &mut crate::ir::Function, reg: RegionId, legs: &[SliceLegSpec]) -> NodeId {
    let mut acc = legs[0].len;
    for leg in &legs[1..] {
        acc = func.push_node(reg, ElemTy::U64, Op::Min(acc, leg.len));
    }
    acc
}

fn bind_slice_legs(
    sub: &mut PermLowerer<'_>,
    tb: RegionId,
    idx_n: NodeId,
    idx_var: Option<&str>,
    legs: &[(String, bool, SliceLegSpec)],
) -> Option<NodeId> {
    let mut first_ld = None;
    for (elem_var, pat_is_ref, leg) in legs {
        let buf_len = crate::fe::buf_len_node(sub.func, tb, leg.buf);
        let raw_idx = leg
            .start
            .map_or(idx_n, |off| sub.push(tb, ElemTy::U64, Op::Add(off, idx_n)));
        let chk = sub.push(
            tb,
            ElemTy::U64,
            Op::BoundsCheck {
                idx: raw_idx,
                len: buf_len,
            },
        );
        let ld = push_load_guarded(sub.func, tb, sub.mem, leg.buf, leg.elem, chk);
        if first_ld.is_none() {
            first_ld = Some(ld);
        }
        let bind = if leg.is_mut && !*pat_is_ref {
            PBind::MutSliceElem {
                buf: leg.buf,
                elem: leg.elem,
                chk,
                val: ld,
            }
        } else {
            PBind::Scalar(ld, leg.elem)
        };
        if elem_var != "_" {
            sub.vars.insert(elem_var.clone(), bind);
        }
    }
    if let Some(iv_name) = idx_var
        && iv_name != "_"
    {
        sub.vars
            .insert(iv_name.to_owned(), PBind::Scalar(idx_n, ElemTy::U64));
    }
    first_ld
}

fn split_trailing_zip(toks: &[Tok]) -> Option<(&[Tok], &[Tok])> {
    if !toks.last().is_some_and(|t| t.is_sym(")")) {
        return None;
    }
    let mut depth = 0usize;
    let mut open_pos = None;
    for i in (0..toks.len()).rev() {
        if toks[i].is_sym(")") {
            depth += 1;
        } else if toks[i].is_sym("(") {
            depth -= 1;
            if depth == 0 {
                open_pos = Some(i);
                break;
            }
        }
    }
    let op = open_pos?;
    if op >= 2 && toks[op - 2].is_sym(".") && matches!(&toks[op - 1], Tok::Id(m) if m == "zip") {
        Some((&toks[..op - 2], &toks[op + 1..toks.len() - 1]))
    } else {
        None
    }
}

fn strip_trailing_zero_arg_method<'a>(toks: &'a [Tok], names: &[&str]) -> Option<&'a [Tok]> {
    let n = toks.len();
    match toks.get(n.checked_sub(4)?..) {
        Some([Tok::Sym(d), Tok::Id(m), Tok::Sym(l), Tok::Sym(r)])
            if d == "." && names.contains(&m.as_str()) && l == "(" && r == ")" =>
        {
            Some(&toks[..n - 4])
        }
        _ => None,
    }
}

fn split_tuple_pat_pair(pat: &[Tok]) -> (&[Tok], &[Tok]) {
    let inner = if pat.len() >= 2 && pat[0].is_sym("(") && pat[pat.len() - 1].is_sym(")") {
        &pat[1..pat.len() - 1]
    } else {
        pat
    };
    let (mut depth, mut comma) = (0usize, None);
    for (i, tok) in inner.iter().enumerate() {
        if tok.is_sym("(") || tok.is_sym("[") {
            depth += 1;
        } else if tok.is_sym(")") || tok.is_sym("]") {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && tok.is_sym(",") {
            comma = Some(i);
            break;
        }
    }
    match comma {
        Some(c) => (&inner[..c], &inner[c + 1..]),
        None => (inner, &[]),
    }
}

fn parse_pat_ref_and_name(pat: &[Tok]) -> (String, bool) {
    let is_ref =
        pat.first().is_some_and(|t| t.is_sym("&")) && !pat.get(1).is_some_and(|t| t.is_kw("mut"));
    let name = extract_pattern_names(pat)
        .into_iter()
        .next()
        .unwrap_or_else(|| "_".to_owned());
    (name, is_ref)
}

fn bind_chain_pat(
    pat: &[Tok],
    chain: &SliceIterChain,
) -> (Option<String>, Vec<(String, bool, SliceLegSpec)>) {
    let (idx_var, elem_pat) = if chain.is_enum {
        let (ip, ep) = split_tuple_pat_pair(pat);
        (extract_pattern_names(ip).into_iter().next(), ep)
    } else {
        (None, pat)
    };
    let legs = if chain.legs.len() >= 2 {
        let (p0, p1) = split_tuple_pat_pair(elem_pat);
        let (n0, r0) = parse_pat_ref_and_name(p0);
        let (n1, r1) = parse_pat_ref_and_name(p1);
        vec![
            (n0, r0, chain.legs[0].clone()),
            (n1, r1, chain.legs[1].clone()),
        ]
    } else {
        let (n0, r0) = parse_pat_ref_and_name(elem_pat);
        vec![(n0, r0, chain.legs[0].clone())]
    };
    (idx_var, legs)
}
