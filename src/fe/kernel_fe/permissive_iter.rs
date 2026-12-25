//! Iterator, slice-chain, and reduction lowering for Tier-C.

use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, NodeId, Op, RegionId, RegionKind};

use super::super::lexer::{
    Cur, Tok, extract_pattern_names, split_top_level, split_top_level_limit,
};
use super::super::shared::{
    RvsdgEmit, SnapEntry, emit_theta_projs, new_gamma_pair, push_load_guarded,
};
use super::ctrl::IterReduceKind;
use super::float::parse_closure_tokens;
use super::{PBind, PVal, PermLowerer, SliceIterChain, SliceLegSpec, pval_to_bind};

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
        let (mut slice_toks, map_stages) = strip_trailing_maps(toks);
        let (mut is_enum, mut force_imm) = (false, false);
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
        Ok(Some(SliceIterChain {
            legs,
            is_enum,
            map_stages,
        }))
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

    pub(super) fn try_lower_iter_closure_method(
        &mut self,
        reg: RegionId,
        name: &str,
        mut chain: SliceIterChain,
        is_iter: bool,
        call_toks: &[Tok],
    ) -> Result<Option<PVal>, FrontendError> {
        match name {
            "map" if is_iter => {
                if let Some((pt, bt)) = parse_closure_tokens(call_toks) {
                    chain.map_stages.push((pt, bt));
                    return Ok(Some(PVal::Iter(chain)));
                }
            }
            "fold" => {
                let raw_args = split_top_level_limit(call_toks, ",", 1);
                if raw_args.len() == 2
                    && let Some((pt, bt)) = parse_closure_tokens(&raw_args[1])
                {
                    return self
                        .lower_iter_reduction(
                            reg,
                            chain,
                            IterReduceKind::Fold(raw_args[0].clone(), pt, bt),
                        )
                        .map(Some);
                }
            }
            "any" | "all" => {
                if let Some((pt, bt)) = parse_closure_tokens(call_toks) {
                    let kind = if name == "any" {
                        IterReduceKind::Any(pt, bt)
                    } else {
                        IterReduceKind::All(pt, bt)
                    };
                    return self.lower_iter_reduction(reg, chain, kind).map(Some);
                }
            }
            _ => {}
        }
        Ok(None)
    }

    pub(super) fn lower_iter_reduction(
        &mut self,
        reg: RegionId,
        chain: SliceIterChain,
        kind: IterReduceKind,
    ) -> Result<PVal, FrontendError> {
        let len = chain_min_len(self.func, reg, &chain.legs);
        let (acc_name, acc_init_opt, elem_pat, body_opt, mode) = match kind {
            IterReduceKind::Sum(opt_ty) => {
                let init = opt_ty.map(|ty| (push_typed_zero(self.func, reg, ty), ty));
                (None, init, Vec::new(), None, 0u8)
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
                (acc_n, Some((init_n, ty)), ep, Some(body_t), 1u8)
            }
            IterReduceKind::Any(params_t, body_t) => (
                None,
                Some((self.c_bool(reg, false), ElemTy::Bool)),
                params_t,
                Some(body_t),
                2u8,
            ),
            IterReduceKind::All(params_t, body_t) => (
                None,
                Some((self.c_bool(reg, true), ElemTy::Bool)),
                params_t,
                Some(body_t),
                3u8,
            ),
        };
        let has_maps = !chain.map_stages.is_empty();
        let bind_pat = if has_maps {
            &chain.map_stages[0].0
        } else {
            &elem_pat
        };
        let (idx_var, legs) = bind_chain_pat(bind_pat, &chain);
        let st = self.push(reg, ElemTy::U64, Op::ConstInt(0));
        let init_cond = self.push(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, st, len));

        let mut lvars = self.snap();
        let idx_key = format!("__red_idx_{}", self.func.nodes.len());
        lvars.push((idx_key.clone(), None, st, ElemTy::U64));

        let [br0, br1] = new_gamma_pair(self.func, reg);
        let (_, _, mut s_args) = self.seed(br0, &lvars);
        let (_, _, mut r_in) = self.seed(br1, &lvars);
        let tb = self
            .func
            .new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
        let (tvars, tmem, _) = self.seed(tb, &lvars);
        let mut sub = self.spawn(tvars, tmem);

        let idx_n = sub.scalar_var(&idx_key);
        let g = sub.push(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx_n, len));
        if crate::fe::is_guard_candidate(sub.func, g) {
            sub.guard = Some(g);
        }
        let (mapped_opt, first_ld, saved_raw) = if has_maps {
            let mv = eval_map_stages(
                &mut sub,
                tb,
                idx_n,
                idx_var.as_deref(),
                &legs,
                &chain.map_stages,
            )?;
            (Some(mv), None, Vec::new())
        } else {
            let saved = save_leg_bindings(&sub, idx_var.as_deref(), &legs);
            let ld = bind_slice_legs(&mut sub, tb, idx_n, idx_var.as_deref(), &legs);
            (None, ld, saved)
        };
        let (acc_init, acc_ty) = match acc_init_opt {
            Some(pair) => pair,
            None => {
                let ty = match &mapped_opt {
                    Some(mv) => mv.as_scalar_or_push(sub.func, tb).1,
                    None => chain.legs[0].elem,
                };
                (push_typed_zero(sub.func, reg, ty), ty)
            }
        };
        let b0_acc = sub.func.add_region_arg(br0, acc_ty, None);
        s_args.push(b0_acc);
        sub.func.set_results(br0, s_args);
        let b1_acc = sub.func.add_region_arg(br1, acc_ty, None);
        r_in.push(b1_acc);
        let acc_n = sub.func.add_region_arg(tb, acc_ty, None);

        let mut saved_red = save_pat_bindings(&sub, &elem_pat);
        if let Some(ref an) = acc_name {
            saved_red.push((an.clone(), sub.vars.get(an).cloned()));
            sub.vars.insert(an.clone(), PBind::Scalar(acc_n, acc_ty));
        }
        if let Some(ref mv) = mapped_opt
            && mode != 0
        {
            bind_pval_pat(&mut sub, tb, &elem_pat, mv);
        }
        let (next_acc, stop_early) = match (mode, body_opt) {
            (0, _) => {
                let c_ld = if let Some(mv) = mapped_opt {
                    let mn = mv.as_scalar_or_push(sub.func, tb).0;
                    sub.coerce(tb, mn, acc_ty)
                } else {
                    first_ld
                        .map(|n| sub.coerce(tb, n, acc_ty))
                        .unwrap_or_else(|| push_typed_zero(sub.func, tb, acc_ty))
                };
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
        restore_bindings(&mut sub, saved_red);
        restore_bindings(&mut sub, saved_raw);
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
        tres.push(next_acc);
        self.func.set_results(tb, tres);
        let mut tys: Vec<ElemTy> = lvars.iter().map(|v| v.3).collect();
        tys.push(ElemTy::MemToken);
        tys.push(acc_ty);
        let r_outs = emit_theta_projs(self.func, br1, r_in, tb, &tys);
        self.func.set_results(br1, r_outs);
        let mut inputs: Vec<NodeId> = lvars.iter().map(|v| v.2).collect();
        inputs.push(self.mem);
        inputs.push(acc_init);
        let op = Op::Gamma {
            pred: init_cond,
            inputs,
            branches: vec![br0, br1],
            output_tys: tys.clone(),
        };
        let projs = crate::fe::builder::push_projs(self.func, reg, op, &tys);
        for (item, &proj) in lvars.iter().zip(&projs) {
            if item.0 != idx_key {
                item.bind_var(&mut self.vars, proj);
            }
        }
        self.mem = projs[lvars.len()];
        Ok(PVal::Scalar(projs[lvars.len() + 1], acc_ty))
    }
}

pub(super) fn push_typed_zero(
    func: &mut crate::ir::Function,
    reg: RegionId,
    ty: ElemTy,
) -> NodeId {
    let op = if ty == ElemTy::F64 {
        Op::ConstF64(0)
    } else if ty == ElemTy::F32 {
        Op::ConstF32(0)
    } else {
        Op::ConstInt(0)
    };
    func.push_node(reg, ty, op)
}

fn save_leg_bindings(
    sub: &PermLowerer<'_>,
    idx_var: Option<&str>,
    legs: &[(String, bool, SliceLegSpec)],
) -> Vec<(String, Option<PBind>)> {
    let mut saved = Vec::new();
    for (name, _, _) in legs {
        if name != "_" {
            saved.push((name.clone(), sub.vars.get(name).cloned()));
        }
    }
    if let Some(iv) = idx_var
        && iv != "_"
    {
        saved.push((iv.to_owned(), sub.vars.get(iv).cloned()));
    }
    saved
}

fn save_pat_bindings(sub: &PermLowerer<'_>, pat: &[Tok]) -> Vec<(String, Option<PBind>)> {
    extract_pattern_names(pat)
        .into_iter()
        .map(|name| {
            let prev = sub.vars.get(&name).cloned();
            (name, prev)
        })
        .collect()
}

fn restore_bindings(sub: &mut PermLowerer<'_>, saved: Vec<(String, Option<PBind>)>) {
    for (name, prev) in saved.into_iter().rev() {
        match prev {
            Some(b) => {
                sub.vars.insert(name, b);
            }
            None => {
                sub.vars.remove(&name);
            }
        }
    }
}

pub(super) fn bind_pval_pat(
    sub: &mut PermLowerer<'_>,
    reg: RegionId,
    pat: &[Tok],
    val: &PVal,
) {
    if let PVal::Tuple(items) = val
        && items.len() >= 2
    {
        let (p0, p1) = split_tuple_pat_pair(pat);
        if !p1.is_empty() {
            bind_pval_pat(sub, reg, p0, &items[0]);
            if items.len() == 2 {
                bind_pval_pat(sub, reg, p1, &items[1]);
            } else {
                bind_pval_pat(sub, reg, p1, &PVal::Tuple(items[1..].to_vec()));
            }
            return;
        }
    }
    let name = extract_pattern_names(pat)
        .into_iter()
        .next()
        .unwrap_or_else(|| "_".to_owned());
    if name != "_" {
        sub.vars.insert(name, pval_to_bind(val.clone(), sub.func, reg));
    }
}

pub(super) fn eval_map_stages(
    sub: &mut PermLowerer<'_>,
    tb: RegionId,
    idx_n: NodeId,
    idx_var: Option<&str>,
    legs: &[(String, bool, SliceLegSpec)],
    map_stages: &[(Vec<Tok>, Vec<Tok>)],
) -> Result<PVal, FrontendError> {
    let saved0 = save_leg_bindings(sub, idx_var, legs);
    bind_slice_legs(sub, tb, idx_n, idx_var, legs);
    let bt0 = &map_stages[0].1;
    let braced0 = bt0.first().is_some_and(|t| t.is_sym("{"));
    let mut cur = sub.lower_block(tb, &mut Cur::new(bt0), braced0)?;
    restore_bindings(sub, saved0);
    for (pt, bt) in &map_stages[1..] {
        let saved = save_pat_bindings(sub, pt);
        bind_pval_pat(sub, tb, pt, &cur);
        let braced = bt.first().is_some_and(|t| t.is_sym("{"));
        cur = sub.lower_block(tb, &mut Cur::new(bt), braced)?;
        restore_bindings(sub, saved);
    }
    Ok(cur)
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

fn split_trailing_call<'a>(toks: &'a [Tok], method: &str) -> Option<(&'a [Tok], &'a [Tok])> {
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
    if op >= 2 && toks[op - 2].is_sym(".") && matches!(&toks[op - 1], Tok::Id(m) if m == method) {
        Some((&toks[..op - 2], &toks[op + 1..toks.len() - 1]))
    } else {
        None
    }
}

fn split_trailing_zip(toks: &[Tok]) -> Option<(&[Tok], &[Tok])> {
    split_trailing_call(toks, "zip")
}

fn strip_trailing_maps(mut toks: &[Tok]) -> (&[Tok], Vec<(Vec<Tok>, Vec<Tok>)>) {
    let mut stages = Vec::new();
    while let Some((head, arg)) = split_trailing_call(toks, "map") {
        let Some(stage) = parse_closure_tokens(arg) else {
            break;
        };
        stages.push(stage);
        toks = head;
    }
    stages.reverse();
    (toks, stages)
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

#[cfg(test)]
mod tests {
    use super::super::super::parse_rust_fn_permissive;
    use crate::ir::{Function, Op};

    fn host_effect_count(func: &Function) -> usize {
        func.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count()
    }

    fn eval_zip_map_sum_f32(src: &str) {
        let f = parse_rust_fn_permissive(src).unwrap();
        assert_eq!(host_effect_count(&f), 0, "expected zero HostEffect for {src}");
        f.validate().unwrap();
        let a_vals: Vec<f32> = vec![1.5, -2.0, 3.25, 4.0];
        let b_vals: Vec<f32> = vec![2.0, 5.0, -4.0, 0.5, 99.0];
        let a_i64: Vec<i64> = a_vals.iter().map(|v| i64::from(v.to_bits())).collect();
        let b_i64: Vec<i64> = b_vals.iter().map(|v| i64::from(v.to_bits())).collect();

        let ref_eval = |a: &[f32], b: &[f32], alpha: f32| -> f32 {
            a.iter().zip(b.iter()).map(|(&x, &y)| x * y + alpha).sum()
        };
        let r0 = f
            .eval(
                &[i64::from(0.0_f32.to_bits())],
                &mut [a_i64.clone(), b_i64.clone()],
            )
            .unwrap()[0] as u32;
        let r1 = f
            .eval(
                &[i64::from(2.5_f32.to_bits())],
                &mut [a_i64.clone(), b_i64.clone()],
            )
            .unwrap()[0] as u32;
        assert_eq!(r0, ref_eval(&a_vals, &b_vals, 0.0).to_bits());
        assert_eq!(r1, ref_eval(&a_vals, &b_vals, 2.5).to_bits());
        assert_ne!(r0, r1, "alpha capture must affect Theta body result");

        let empty = f
            .eval(
                &[i64::from(2.5_f32.to_bits())],
                &mut [Vec::new(), b_i64],
            )
            .unwrap()[0] as u32;
        assert_eq!(empty, 0.0_f32.to_bits());
    }

    #[test]
    fn zip_map_sum_f32_with_and_without_turbofish() {
        eval_zip_map_sum_f32(
            "pub fn k(a: &[f32], b: &[f32], alpha: f32) -> f32 { a.iter().zip(b.iter()).map(|(&x, &y)| x * y + alpha).sum::<f32>() }",
        );
        eval_zip_map_sum_f32(
            "pub fn k(a: &[f32], b: &[f32], alpha: f32) -> f32 { a.iter().zip(b.iter()).map(|(&x, &y)| x * y + alpha).sum() }",
        );
    }

    #[test]
    fn zip_map_sum_f64_zero_and_capture() {
        for src in [
            "pub fn k(a: &[f64], b: &[f64], alpha: f64) -> f64 { a.iter().zip(b.iter()).map(|(&x, &y)| x * y + alpha).sum::<f64>() }",
            "pub fn k(a: &[f64], b: &[f64], alpha: f64) -> f64 { a.iter().zip(b.iter()).map(|(&x, &y)| x * y + alpha).sum() }",
        ] {
            let f = parse_rust_fn_permissive(src).unwrap();
            assert_eq!(host_effect_count(&f), 0);
            f.validate().unwrap();
            assert!(
                f.nodes.iter().any(|n| matches!(n.op, Op::ConstF64(0))),
                "f64 sum must emit Op::ConstF64(0), not Op::ConstF32(0)"
            );
            let a_vals: Vec<f64> = vec![1.25, -2.5, 3.0];
            let b_vals: Vec<f64> = vec![4.0, 2.0, -0.5];
            let a_i64: Vec<i64> = a_vals.iter().map(|v| v.to_bits() as i64).collect();
            let b_i64: Vec<i64> = b_vals.iter().map(|v| v.to_bits() as i64).collect();
            let r0 = f
                .eval(
                    &[0.0_f64.to_bits() as i64],
                    &mut [a_i64.clone(), b_i64.clone()],
                )
                .unwrap()[0] as u64;
            let r1 = f
                .eval(
                    &[1.75_f64.to_bits() as i64],
                    &mut [a_i64, b_i64.clone()],
                )
                .unwrap()[0] as u64;
            let ref0: f64 = a_vals.iter().zip(&b_vals).map(|(&x, &y)| x * y).sum();
            let ref1: f64 = a_vals
                .iter()
                .zip(&b_vals)
                .map(|(&x, &y)| x * y + 1.75)
                .sum();
            assert_eq!(r0, ref0.to_bits());
            assert_eq!(r1, ref1.to_bits());
            assert_ne!(r0, r1);
            let empty = f
                .eval(&[1.75_f64.to_bits() as i64], &mut [Vec::new(), b_i64])
                .unwrap()[0] as u64;
            assert_eq!(empty, 0.0_f64.to_bits());
        }
    }

    #[test]
    fn map_type_change_u8_to_u64_sum() {
        for src in [
            "pub fn k(a: &[u8]) -> u64 { a.iter().map(|&x| (x as u64) * 3).sum::<u64>() }",
            "pub fn k(a: &[u8]) -> u64 { a.iter().map(|&x| (x as u64) * 3).sum() }",
        ] {
            let f = parse_rust_fn_permissive(src).unwrap();
            assert_eq!(host_effect_count(&f), 0);
            f.validate().unwrap();
            let a = vec![100i64, 120, 200];
            let got = f.eval(&[], &mut [a.clone()]).unwrap()[0] as u64;
            assert_eq!(got, 1260u64);
            let zero = f.eval(&[], &mut [Vec::new()]).unwrap()[0] as u64;
            assert_eq!(zero, 0u64);
            assert_ne!(got, zero);
        }
    }

    #[test]
    fn copied_map_fold_f32_and_f64() {
        let f32_fn = parse_rust_fn_permissive(
            "pub fn k(a: &[f32]) -> f32 { a.iter().copied().map(|x| x * x).fold(0.0f32, |acc, v| acc + v) }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&f32_fn), 0);
        f32_fn.validate().unwrap();
        let a32: Vec<i64> = [2.0_f32, -3.0, 4.0]
            .iter()
            .map(|v| i64::from(v.to_bits()))
            .collect();
        let got32 = f32_fn.eval(&[], &mut [a32]).unwrap()[0] as u32;
        assert_eq!(got32, 29.0_f32.to_bits());
        let empty32 = f32_fn.eval(&[], &mut [Vec::new()]).unwrap()[0] as u32;
        assert_eq!(empty32, 0.0_f32.to_bits());
        assert_ne!(got32, empty32);

        let f64_fn = parse_rust_fn_permissive(
            "pub fn k(a: &[f64]) -> f64 { a.iter().copied().map(|x| x * x).fold(0.0f64, |acc, v| acc + v) }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&f64_fn), 0);
        f64_fn.validate().unwrap();
        let a64: Vec<i64> = [1.5_f64, -2.5]
            .iter()
            .map(|v| v.to_bits() as i64)
            .collect();
        let got64 = f64_fn.eval(&[], &mut [a64]).unwrap()[0] as u64;
        assert_eq!(got64, 8.5_f64.to_bits());
        assert_ne!(got64, 0.0_f64.to_bits());
    }

    #[test]
    fn chained_map_shadow_any_all_and_for_loop() {
        let chain_fn = parse_rust_fn_permissive(
            "pub fn k(a: &[i64], x: i64) -> i64 { a.iter().map(|&x| x * 2).map(|y| y + x).sum() }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&chain_fn), 0);
        chain_fn.validate().unwrap();
        let c0 = chain_fn.eval(&[10], &mut [vec![1, 2, 3]]).unwrap()[0];
        let c1 = chain_fn.eval(&[0], &mut [vec![1, 2, 3]]).unwrap()[0];
        assert_eq!(c0, (2 + 10) + (4 + 10) + (6 + 10));
        assert_eq!(c1, 2 + 4 + 6);
        assert_ne!(c0, c1);

        let fold_sh = parse_rust_fn_permissive(
            "pub fn k(a: &[i64]) -> i64 { let acc = 100i64; let s = a.iter().fold(0i64, |acc, &x| acc + x); acc + s }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&fold_sh), 0);
        assert_eq!(fold_sh.eval(&[], &mut [vec![1, 2, 3]]).unwrap()[0], 106);

        let any_fn = parse_rust_fn_permissive(
            "pub fn k(a: &[i64], t: i64) -> bool { a.iter().map(|&x| x * 2).any(|v| v > t) }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&any_fn), 0);
        assert_eq!(any_fn.eval(&[9], &mut [vec![1, 3, 5]]).unwrap()[0], 1);
        assert_eq!(any_fn.eval(&[10], &mut [vec![1, 3, 5]]).unwrap()[0], 0);

        let all_fn = parse_rust_fn_permissive(
            "pub fn k(a: &[i64], t: i64) -> bool { a.iter().map(|&x| x * 2).all(|v| v > t) }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&all_fn), 0);
        assert_eq!(all_fn.eval(&[1], &mut [vec![1, 3, 5]]).unwrap()[0], 1);
        assert_eq!(all_fn.eval(&[2], &mut [vec![1, 3, 5]]).unwrap()[0], 0);

        let for_fn = parse_rust_fn_permissive(
            "pub fn k(a: &[i64], alpha: i64) -> i64 { let mut acc = 0i64; for v in a.iter().map(|&x| x * alpha) { acc = acc + v; } acc }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&for_fn), 0);
        for_fn.validate().unwrap();
        let f1 = for_fn.eval(&[3], &mut [vec![2, 4, 6]]).unwrap()[0];
        let f0 = for_fn.eval(&[0], &mut [vec![2, 4, 6]]).unwrap()[0];
        assert_eq!(f1, 36);
        assert_eq!(f0, 0);
        assert_ne!(f1, f0);

        let enum_fn = parse_rust_fn_permissive(
            "pub fn k(a: &[i64]) -> i64 { a.iter().enumerate().map(|(i, &x)| x + (i as i64)).sum() }",
        )
        .unwrap();
        assert_eq!(host_effect_count(&enum_fn), 0);
        assert_eq!(enum_fn.eval(&[], &mut [vec![10, 20, 30]]).unwrap()[0], 63);
    }
}
