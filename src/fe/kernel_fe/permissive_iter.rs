//! Iterator, slice-chain, and reduction lowering for Tier-C.

use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, NodeId, Op, RegionId, RegionKind};

use super::super::lexer::{Cur, Tok, extract_pattern_names, split_top_level};
use super::super::shared::{RvsdgEmit, emit_theta_projs, new_gamma_pair, push_load_guarded};
use super::ctrl::IterReduceKind;
use super::{PBind, PVal, PermLowerer, SliceIterChain, SliceLegSpec};

impl<'a> PermLowerer<'a> {
    pub(super) fn scalar_var(&self, name: &str) -> NodeId {
        match self.vars.get(name) {
            Some(PBind::Scalar(n, _)) => *n,
            _ => unreachable!(),
        }
    }

    pub(super) fn try_iter_chunks(
        &mut self,
        reg: RegionId,
        toks: &[Tok],
    ) -> Option<Vec<(String, u8, ElemTy, NodeId, Option<usize>)>> {
        if let Some((lhs_t, rhs_t)) = split_trailing_zip(toks) {
            let mut legs = self.try_iter_chunk_leg(reg, lhs_t)?;
            if let Some(rlegs) = self.try_iter_chunk_leg(reg, rhs_t) {
                legs.extend(rlegs);
            } else {
                // Keep zipped single-chunk + slice-iter loops sound (second leg has Elem len 1).
                let r_head = strip_trailing_zero_arg_method(rhs_t, &["rev"]).unwrap_or(rhs_t);
                if let Ok(Some(leg)) = self.try_iter_slice_leg(reg, r_head) {
                    legs.push((String::new(), leg.buf, leg.elem, leg.len, None));
                } else {
                    return None;
                }
            }
            return Some(legs);
        }
        self.try_iter_chunk_leg(reg, toks)
    }

    fn try_iter_chunk_leg(
        &mut self,
        reg: RegionId,
        toks: &[Tok],
    ) -> Option<Vec<(String, u8, ElemTy, NodeId, Option<usize>)>> {
        let toks = super::slices::strip_slice_view_toks(toks);
        let mut i = usize::from(toks.first().is_some_and(|t| t.is_sym("&")));
        i += usize::from(toks.get(i).is_some_and(|t| t.is_kw("mut")));
        let Tok::Id(name) = toks.get(i)? else {
            return None;
        };
        let (buf, elem) = match self.vars.get(name).cloned()? {
            PBind::Buf(b, e, _) => (b, e),
            PBind::Subslice { buf, elem, .. } => (buf, elem),
            _ => return None,
        };
        let rest = &toks[i + 1..];
        let ok = matches!(
            rest.get(..3),
            Some([Tok::Sym(d), Tok::Id(m), Tok::Sym(l)])
                if d == "."
                    && matches!(
                        m.as_str(),
                        "chunks_exact"
                            | "chunks_exact_mut"
                            | "rchunks_exact"
                            | "rchunks_exact_mut"
                    )
                    && l == "("
        );
        if !(ok && rest.len() >= 5 && rest.last().is_some_and(|t| t.is_sym(")"))) {
            return None;
        }
        let arg_toks = &rest[3..rest.len() - 1];
        let sz_raw = self
            .expr(reg, &mut Cur::new(arg_toks), 0, false)
            .ok()?
            .as_scalar_or_push(self.func, reg)
            .0;
        let chunk_sz = self.coerce(reg, sz_raw, ElemTy::U64);
        let static_chunk = crate::ir::util::const_i64(self.func, sz_raw)
            .filter(|&k| k > 0)
            .and_then(|k| usize::try_from(k).ok());
        Some(vec![(name.clone(), buf, elem, chunk_sz, static_chunk)])
    }

    pub(super) fn try_iter_slice_chain(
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
        let mut slice_toks = strip_trailing_zero_arg_method(toks, &["rev"]).unwrap_or(toks);
        let mut force_imm = false;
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

pub(super) fn chain_min_len(
    func: &mut crate::ir::Function,
    reg: RegionId,
    legs: &[SliceLegSpec],
) -> NodeId {
    let mut acc = legs[0].len;
    for leg in &legs[1..] {
        acc = func.push_node(reg, ElemTy::U64, Op::Min(acc, leg.len));
    }
    acc
}

pub(super) fn bind_slice_legs(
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

pub(super) fn split_tuple_pat_pair(pat: &[Tok]) -> (&[Tok], &[Tok]) {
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

pub(super) fn bind_chain_pat(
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
