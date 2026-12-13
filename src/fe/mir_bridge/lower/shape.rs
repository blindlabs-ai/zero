//! RVSDG region-state shape unification, pending iterator commits, and switch liveness.

use super::FnEmit;
use std::collections::BTreeSet;

use crate::ir::host_effect::MIR_SHAPE_FOLD;
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use super::super::cfg::{
    collect_assigned_locals_in_subcfg, collect_reachable_stops, collect_upward_exposed_reads,
};
use super::super::{MirFn, MirTy};
use super::place_host::{emit_host_val_and_barrier, opaque_top_val_for_ty};
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;
use crate::fe::kernel_fe::shared::coerce_node;

impl MirVal {
    pub(super) fn is_region_state_val(&self) -> bool {
        matches!(
            self,
            Self::Scalar(..)
                | Self::BorrowedScalar(..)
                | Self::MutSliceElem { .. }
                | Self::Tuple(..)
                | Self::Range(_, _, _, _)
                | Self::RangeTo(_, _)
                | Self::RangeFrom(_, _)
                | Self::Subslice(_, _, _, _)
                | Self::Option(_, _)
                | Self::Either(_, _, _)
                | Self::Enum(_, _)
                | Self::SliceIter(_, _, _, _, _, _, _)
                | Self::ConstSliceIter(_, _, _, _, _)
                | Self::SliceChunks(_, _, _, _, _, _, _)
                | Self::EnumerateIter(_, _, _)
                | Self::OpaqueSliceLen(_)
        ) || matches!(
            self,
            Self::PtrBox(inner)
                | Self::CharsIter(inner)
                | Self::CopiedIter(inner)
                if inner.is_region_state_val()
        ) || matches!(
            self,
            Self::ZipIter(a, b) if a.is_region_state_val() && b.is_region_state_val()
        ) || matches!(
            self,
            Self::FilterIter(inner, _, env, _)
                if inner.is_region_state_val() && env.is_region_state_val()
        )
    }

    pub(super) fn collect_nodes(&self, out: &mut Vec<(NodeId, ElemTy)>) {
        let u = ElemTy::U64;
        match self {
            Self::Scalar(id, ty) | Self::BorrowedScalar(id, ty) => out.push((*id, *ty)),
            Self::MutSliceElem {
                idx,
                len,
                elem,
                val,
                ..
            } => out.extend([(*idx, u), (*len, u), (*val, *elem)]),
            Self::Tuple(items) => items.iter().for_each(|x| x.collect_nodes(out)),
            Self::Range(c, e, t, p) => out.extend([(*c, *t), (*e, *t), (*p, *t)]),
            Self::RangeTo(e, t) | Self::RangeFrom(e, t) => out.push((*e, *t)),
            Self::Subslice(_, st, len, _) => {
                if let Some(s) = st {
                    out.push((*s, u));
                }
                out.push((*len, u));
            }
            Self::Option(f, p) => {
                out.push((*f, ElemTy::Bool));
                p.collect_nodes(out);
            }
            Self::Either(d, v0, v1) => {
                out.push((*d, ElemTy::I64));
                v0.collect_nodes(out);
                v1.collect_nodes(out);
            }
            Self::Enum(d, p) => {
                out.push((*d, ElemTy::I64));
                p.collect_nodes(out);
            }
            Self::SliceIter(_, i, l, _, p, off, _) => {
                out.extend([(*i, u), (*l, u), (*p, u)]);
                if let Some(o) = off {
                    out.push((*o, u));
                }
            }
            Self::ConstSliceIter(_, _, _, i, p) => out.extend([(*i, u), (*p, u)]),
            Self::SliceChunks(_, i, l, c, _, _, p) => {
                out.extend([(*i, u), (*l, u), (*c, u), (*p, u)])
            }
            Self::EnumerateIter(c, p, inner) => {
                out.extend([(*c, u), (*p, u)]);
                inner.collect_nodes(out);
            }
            Self::CharsIter(x) | Self::CopiedIter(x) | Self::PtrBox(x) => x.collect_nodes(out),
            Self::ZipIter(a, b) => {
                a.collect_nodes(out);
                b.collect_nodes(out);
            }
            Self::FilterIter(inner, _, env, _) => {
                inner.collect_nodes(out);
                env.collect_nodes(out);
            }
            Self::OpaqueSliceLen(id) => out.push((*id, u)),
            Self::Buf(_)
            | Self::ConstTable(..)
            | Self::SliceMetaLen(_)
            | Self::Ref(..)
            | Self::PlaceRef(_)
            | Self::Unit => {}
        }
    }

    pub(super) fn rebuild_with_args(&self, args: &[NodeId], cur: &mut usize) -> Self {
        let take = |c: &mut usize| {
            let id = args[*c];
            *c += 1;
            id
        };
        let rec = |v: &Self, c: &mut usize| Box::new(v.rebuild_with_args(args, c));
        match self {
            Self::Scalar(_, t) => Self::Scalar(take(cur), *t),
            Self::BorrowedScalar(_, t) => Self::BorrowedScalar(take(cur), *t),
            Self::MutSliceElem { buf, elem, .. } => Self::MutSliceElem {
                buf: *buf,
                idx: take(cur),
                len: take(cur),
                elem: *elem,
                val: take(cur),
            },
            Self::Tuple(xs) => {
                Self::Tuple(xs.iter().map(|x| x.rebuild_with_args(args, cur)).collect())
            }
            Self::Range(_, _, t, _) => Self::Range(take(cur), take(cur), *t, take(cur)),
            Self::RangeTo(_, t) => Self::RangeTo(take(cur), *t),
            Self::RangeFrom(_, t) => Self::RangeFrom(take(cur), *t),
            Self::Subslice(b, st, _, e) => Self::Subslice(*b, st.map(|_| take(cur)), take(cur), *e),
            Self::Option(_, p) => Self::Option(take(cur), rec(p, cur)),
            Self::Either(_, v0, v1) => Self::Either(take(cur), rec(v0, cur), rec(v1, cur)),
            Self::Enum(_, p) => Self::Enum(take(cur), rec(p, cur)),
            Self::SliceIter(b, _, _, e, _, off, is_mut) => {
                let (i, l, p) = (take(cur), take(cur), take(cur));
                Self::SliceIter(*b, i, l, *e, p, off.map(|_| take(cur)), *is_mut)
            }
            Self::ConstSliceIter(e, l, bs, _, _) => {
                Self::ConstSliceIter(*e, *l, bs.clone(), take(cur), take(cur))
            }
            Self::CharsIter(x) => Self::CharsIter(rec(x, cur)),
            Self::SliceChunks(b, _, _, _, sc, e, _) => {
                Self::SliceChunks(*b, take(cur), take(cur), take(cur), *sc, *e, take(cur))
            }
            Self::EnumerateIter(_, _, x) => Self::EnumerateIter(take(cur), take(cur), rec(x, cur)),
            Self::CopiedIter(x) => Self::CopiedIter(rec(x, cur)),
            Self::ZipIter(a, b) => Self::ZipIter(rec(a, cur), rec(b, cur)),
            Self::FilterIter(inner, tag, env, char_byte_mode) => {
                Self::FilterIter(rec(inner, cur), tag.clone(), rec(env, cur), *char_byte_mode)
            }
            Self::PtrBox(x) => Self::PtrBox(rec(x, cur)),
            Self::OpaqueSliceLen(_) => Self::OpaqueSliceLen(take(cur)),
            Self::Buf(_)
            | Self::ConstTable(..)
            | Self::SliceMetaLen(_)
            | Self::Ref(..)
            | Self::PlaceRef(_)
            | Self::Unit => self.clone(),
        }
    }

    fn commit_pending_steps(&mut self) {
        match self {
            Self::Range(c, _, _, p) => *c = *p,
            Self::SliceIter(_, i, _, _, p, _, _)
            | Self::ConstSliceIter(_, _, _, i, p)
            | Self::SliceChunks(_, i, _, _, _, _, p) => *i = *p,
            Self::CharsIter(x) | Self::CopiedIter(x) => x.commit_pending_steps(),
            Self::ZipIter(a, b) => {
                a.commit_pending_steps();
                b.commit_pending_steps();
            }
            Self::FilterIter(inner, _, _, _) => inner.commit_pending_steps(),
            Self::EnumerateIter(c, p, x) => {
                *c = *p;
                x.commit_pending_steps();
            }
            _ => {}
        }
    }
}

impl LowerState {
    pub(super) fn snapshot_slots(
        &self,
        used_locals: &[usize],
    ) -> (Vec<(NodeId, ElemTy)>, Vec<(usize, MirVal)>) {
        let mut nodes = Vec::new();
        let mut shape = Vec::new();
        for &l in used_locals {
            if let Some(Some(val)) = self.locals.get(l) {
                val.collect_nodes(&mut nodes);
                shape.push((l, val.clone()));
            }
        }
        nodes.push((self.mem, ElemTy::MemToken));
        (nodes, shape)
    }

    pub(super) fn apply_region_args(&mut self, shape: &[(usize, MirVal)], args: &[NodeId]) {
        let mut cursor = 0usize;
        for (l, template) in shape {
            self.locals[*l] = Some(template.rebuild_with_args(args, &mut cursor));
        }
        self.mem = args[cursor];
    }

    pub(super) fn collect_outputs(&self, shape: &[(usize, MirVal)]) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut tmp = Vec::new();
        for (l, _) in shape {
            tmp.clear();
            if let Some(Some(val)) = self.locals.get(*l) {
                val.collect_nodes(&mut tmp);
            }
            for (id, _) in &tmp {
                out.push(*id);
            }
        }
        out.push(self.mem);
        out
    }

    pub(super) fn commit_pending_iter_steps(&mut self) {
        for val in self.locals.iter_mut().flatten() {
            val.commit_pending_steps();
        }
    }
}

pub(super) fn default_val_for_ty(
    func: &mut Function,
    region: RegionId,
    ty: Option<&MirTy>,
) -> Result<MirVal, FrontendError> {
    match ty {
        Some(MirTy::Unit) => Ok(MirVal::Unit),
        Some(MirTy::Scalar(e) | MirTy::NonZero(e)) => {
            Ok(MirVal::Scalar(push_zero_node(func, region, *e), *e))
        }
        Some(MirTy::PtrTo(false, inner)) if matches!(**inner, MirTy::Scalar(_)) => {
            let MirTy::Scalar(e) = **inner else {
                unreachable!()
            };
            Ok(MirVal::BorrowedScalar(push_zero_node(func, region, e), e))
        }
        Some(MirTy::PtrTo(_, inner)) if matches!(**inner, MirTy::Tuple(_)) => Ok(MirVal::PtrBox(
            Box::new(default_val_for_ty(func, region, Some(inner))?),
        )),
        Some(MirTy::Tuple(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(default_val_for_ty(func, region, Some(it))?);
            }
            Ok(MirVal::Tuple(out))
        }
        Some(MirTy::OptionTy(inner)) => {
            let is_some = func.ci(region, ElemTy::Bool, 0);
            let pl = default_val_for_ty(func, region, Some(inner))?;
            Ok(MirVal::Option(is_some, Box::new(pl)))
        }
        Some(MirTy::Either(v0, v1)) => {
            let disc = func.ci(region, ElemTy::I64, 0);
            let val0 = default_val_for_ty(func, region, Some(v0))?;
            let val1 = default_val_for_ty(func, region, Some(v1))?;
            Ok(MirVal::Either(disc, Box::new(val0), Box::new(val1)))
        }
        Some(MirTy::Range(e)) => {
            let z = push_zero_node(func, region, *e);
            Ok(MirVal::Range(z, z, *e, z))
        }
        other => Err(FrontendError::new(format!(
            "cannot synthesize strict default for {other:?}"
        ))),
    }
}

fn push_zero_node(func: &mut Function, region: RegionId, ty: ElemTy) -> NodeId {
    if ty == ElemTy::F64 {
        func.op(region, ty, Op::ConstF64(0))
    } else if ty == ElemTy::F32 {
        func.op(region, ty, Op::ConstF32(0))
    } else {
        func.ci(region, ty, 0)
    }
}

fn close_ref_targets(set: &mut BTreeSet<usize>, state: &LowerState) {
    let mut work: Vec<usize> = set.iter().copied().collect();
    while let Some(idx) = work.pop() {
        if let Some(Some(val)) = state.locals.get(idx) {
            let target = match val {
                MirVal::Ref(target) => Some(*target),
                MirVal::PlaceRef(p) => Some(p.local),
                _ => None,
            };
            if let Some(t) = target
                && set.insert(t)
            {
                work.push(t);
            }
        }
    }
}

pub(super) fn collect_switch_live_locals(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    bb: usize,
    merge_info: Option<(usize, bool)>,
    stop_bbs: &BTreeSet<usize>,
    active_loop: Option<usize>,
    state: &mut LowerState,
) -> Result<Vec<usize>, FrontendError> {
    let mut branch_stop = stop_bbs.clone();
    if let Some((m, _)) = merge_info {
        branch_stop.insert(m);
    }
    let mut assigned = collect_assigned_locals_in_subcfg(mir_fn, bb, &branch_stop);
    close_ref_targets(&mut assigned, state);

    let empty = BTreeSet::new();
    let mut live_out = BTreeSet::new();
    if let Some((m, _)) = merge_info {
        live_out.extend(collect_upward_exposed_reads(mir_fn, m, &empty));
    }
    if !matches!(merge_info, Some((_, true))) {
        for s in collect_reachable_stops(mir_fn, bb, stop_bbs) {
            live_out.extend(collect_upward_exposed_reads(mir_fn, s, &empty));
        }
        if active_loop.is_none()
            || (assigned.contains(&0) && state.locals.first().is_some_and(Option::is_some))
        {
            let keep_ret = !mir_fn.locals.is_empty() && !matches!(mir_fn.locals[0].ty, MirTy::Unit);
            if keep_ret {
                live_out.insert(0);
            }
        }
    }
    close_ref_targets(&mut live_out, state);

    let n_locals = mir_fn.locals.len();
    let mut live_locals = Vec::new();
    for &idx in &assigned {
        if idx < n_locals && live_out.contains(&idx) {
            live_locals.push(idx);
        }
    }
    live_locals.sort_unstable();
    live_locals.dedup();
    for &idx in &live_locals {
        if state.locals.get(idx).is_some_and(Option::is_none) {
            let ty = mir_fn.locals.get(idx).map(|d| &d.ty);
            let init = match default_val_for_ty(ctx.func, region, ty) {
                Ok(v) => v,
                Err(_) if ctx.permissive => opaque_top_val_for_ty(ctx, region, ty, state),
                Err(e) => return Err(e),
            };
            state.locals[idx] = Some(init);
        }
    }
    Ok(live_locals)
}

pub(super) fn unify_state_outputs(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    shape: &[(usize, MirVal)],
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    let mut exp_nodes = Vec::new();
    let mut got_nodes = Vec::new();
    for (l, template) in shape {
        exp_nodes.clear();
        got_nodes.clear();
        template.collect_nodes(&mut exp_nodes);
        let cur = state.locals.get(*l).and_then(|v| v.as_ref()).cloned();
        if let Some(ref val) = cur {
            val.collect_nodes(&mut got_nodes);
        }
        let tys_match = exp_nodes.len() == got_nodes.len()
            && exp_nodes
                .iter()
                .zip(got_nodes.iter())
                .all(|((_, a), (_, b))| a == b);
        if tys_match {
            continue;
        }
        if !ctx.permissive {
            let exp_tys: Vec<ElemTy> = exp_nodes.iter().map(|(_, t)| *t).collect();
            let got_tys: Vec<ElemTy> = got_nodes.iter().map(|(_, t)| *t).collect();
            return Err(FrontendError::new(format!(
                "MIR shape mismatch on _{l} in {}: expected {exp_tys:?}, got {got_tys:?}",
                mir_fn.name
            )));
        }
        state.locals[*l] = Some(unify_val_permissive(
            ctx,
            region,
            template,
            cur.as_ref(),
            state,
        ));
    }
    Ok(())
}

fn collect_dep_args(cur: Option<&MirVal>, state: &LowerState) -> Vec<NodeId> {
    let mut args = Vec::new();
    if let Some(val) = cur {
        let mut nodes = Vec::new();
        val.collect_nodes(&mut nodes);
        for (nid, _ty) in nodes.into_iter().filter(|(_, ty)| !ty.is_float()).take(4) {
            args.push(nid);
        }
        if args.is_empty() {
            if let MirVal::Ref(target) = val
                && let Some(Some(tval)) = state.locals.get(*target)
            {
                let mut tnodes = Vec::new();
                tval.collect_nodes(&mut tnodes);
                for (nid, _ty) in tnodes.into_iter().filter(|(_, ty)| !ty.is_float()).take(4) {
                    args.push(nid);
                }
            }
        }
    }
    args
}

fn fold_to_template(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    template: &MirVal,
    cur: Option<&MirVal>,
    state: &mut LowerState,
) -> MirVal {
    let deps = collect_dep_args(cur, state);
    let mut exp = Vec::new();
    template.collect_nodes(&mut exp);
    let mut fresh = Vec::with_capacity(exp.len());
    for (_, ty) in exp {
        fresh.push(emit_host_val_and_barrier(
            ctx,
            region,
            ty,
            MIR_SHAPE_FOLD,
            deps.clone(),
            state,
        ));
    }
    let mut cursor = 0usize;
    template.rebuild_with_args(&fresh, &mut cursor)
}

fn is_castable_scalar(from: ElemTy, to: ElemTy) -> bool {
    !from.is_float()
        && !to.is_float()
        && from != ElemTy::Ptr
        && from != ElemTy::MemToken
        && to != ElemTy::Ptr
        && to != ElemTy::MemToken
}

fn unify_val_permissive(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    template: &MirVal,
    cur: Option<&MirVal>,
    state: &mut LowerState,
) -> MirVal {
    match (template, cur) {
        (MirVal::Scalar(_, tty), Some(MirVal::Scalar(id, gty)))
        | (MirVal::Scalar(_, tty), Some(MirVal::BorrowedScalar(id, gty))) => {
            if tty == gty {
                MirVal::Scalar(*id, *tty)
            } else if is_castable_scalar(*gty, *tty) {
                MirVal::Scalar(coerce_node(ctx.func, region, *id, *tty), *tty)
            } else {
                fold_to_template(ctx, region, template, cur, state)
            }
        }
        (MirVal::BorrowedScalar(_, tty), Some(MirVal::BorrowedScalar(id, gty)))
        | (MirVal::BorrowedScalar(_, tty), Some(MirVal::Scalar(id, gty))) => {
            if tty == gty {
                MirVal::BorrowedScalar(*id, *tty)
            } else if is_castable_scalar(*gty, *tty) {
                MirVal::BorrowedScalar(coerce_node(ctx.func, region, *id, *tty), *tty)
            } else {
                fold_to_template(ctx, region, template, cur, state)
            }
        }
        (MirVal::Tuple(t_items), Some(MirVal::Tuple(c_items)))
            if t_items.len() == c_items.len() =>
        {
            MirVal::Tuple(
                t_items
                    .iter()
                    .zip(c_items.iter())
                    .map(|(t, c)| unify_val_permissive(ctx, region, t, Some(c), state))
                    .collect(),
            )
        }
        (MirVal::Option(_, t_pl), Some(MirVal::Option(is_some, c_pl))) => MirVal::Option(
            *is_some,
            Box::new(unify_val_permissive(ctx, region, t_pl, Some(c_pl), state)),
        ),
        (MirVal::Option(_, t_pl), Some(MirVal::Enum(disc, c_pl))) => {
            let z = ctx
                .func
                .push_node(region, ctx.func.nodes[*disc].ty, Op::ConstInt(0));
            let is_some = ctx.cmp(region, crate::ir::CmpKind::Ne, *disc, z);
            MirVal::Option(
                is_some,
                Box::new(unify_val_permissive(ctx, region, t_pl, Some(c_pl), state)),
            )
        }
        (MirVal::Enum(_, t_pl), Some(MirVal::Enum(disc, c_pl))) => MirVal::Enum(
            *disc,
            Box::new(unify_val_permissive(ctx, region, t_pl, Some(c_pl), state)),
        ),
        (MirVal::Either(_, t_v0, t_v1), Some(MirVal::Either(disc, v0, v1))) => MirVal::Either(
            *disc,
            Box::new(unify_val_permissive(ctx, region, t_v0, Some(v0), state)),
            Box::new(unify_val_permissive(ctx, region, t_v1, Some(v1), state)),
        ),
        (MirVal::PtrBox(t_in), Some(MirVal::PtrBox(c_in))) => MirVal::PtrBox(Box::new(
            unify_val_permissive(ctx, region, t_in, Some(c_in), state),
        )),
        (MirVal::PtrBox(t_in), other) => MirVal::PtrBox(Box::new(unify_val_permissive(
            ctx, region, t_in, other, state,
        ))),
        (MirVal::Buf(b), Some(MirVal::Buf(_))) => MirVal::Buf(*b),
        (MirVal::SliceMetaLen(a), Some(MirVal::SliceMetaLen(b))) if a == b => {
            MirVal::SliceMetaLen(*a)
        }
        (MirVal::OpaqueSliceLen(_), Some(MirVal::OpaqueSliceLen(id))) => {
            MirVal::OpaqueSliceLen(*id)
        }
        (MirVal::ConstTable(elem, len, bytes), Some(MirVal::ConstTable(ce, cl, cb)))
            if elem == ce && len == cl && bytes == cb =>
        {
            MirVal::ConstTable(*elem, *len, bytes.clone())
        }
        (
            MirVal::ConstSliceIter(elem, len, bytes, _, _),
            Some(MirVal::ConstSliceIter(ce, cl, cb, idx, pending_step)),
        ) if elem == ce && len == cl && bytes == cb => {
            MirVal::ConstSliceIter(*elem, *len, bytes.clone(), *idx, *pending_step)
        }
        (
            MirVal::MutSliceElem {
                buf: tb, elem: te, ..
            },
            Some(MirVal::MutSliceElem {
                buf: cb,
                idx,
                len,
                elem: ce,
                val,
            }),
        ) if tb == cb && te == ce => MirVal::MutSliceElem {
            buf: *tb,
            idx: *idx,
            len: *len,
            elem: *te,
            val: *val,
        },
        (MirVal::CharsIter(t_in), Some(MirVal::CharsIter(c_in))) => MirVal::CharsIter(Box::new(
            unify_val_permissive(ctx, region, t_in, Some(c_in), state),
        )),
        (MirVal::Unit, Some(_)) => MirVal::Unit,
        _ => fold_to_template(ctx, region, template, cur, state),
    }
}
