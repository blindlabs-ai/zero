//! Lowers parsed `MirFn` CFGs into `zero_ir::Function` RVSDG regions (`Gamma`/`Theta`/mem).

mod adt;
mod bit_bytes;
mod builtins;
pub(super) mod const_table;
mod eval;
mod iter;
mod iter_comb;
mod loops;
mod overflow;
mod place;
mod place_call;
mod place_host;
mod shape;
pub(super) mod struct_scalar;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::host_effect::MIR_OPAQUE_MISSING_RET;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionId, ValueDomain};

use super::cfg::{NaturalLoop, analyze_cfg, collect_read_locals_in_subcfg, find_switch_merge};
use super::{MirFn, MirPlace, MirTerm, MirTy};
use crate::fe::FrontendError;
use eval::{apply_stmt, emit_mir_assert, eval_operand_node};
use loops::{bool_switch_arms, is_pure_conjunction_block, lower_natural_loop};
use place_call::lower_call;
use place_host::{
    emit_host_effect_call, emit_host_effect_drop, emit_host_val_and_barrier_raw,
    is_elidable_non_drop,
};
use shape::{collect_switch_live_locals, unify_state_outputs};

const MAX_MIR_SWITCH_ARMS: usize = 64;
const MAX_MIR_SWITCH_DEPTH: u16 = 64;

#[derive(Clone, Debug)]
pub(super) enum MirVal {
    Scalar(NodeId, ElemTy),
    BorrowedScalar(NodeId, ElemTy),
    MutSliceElem {
        buf: u8,
        idx: NodeId,
        len: NodeId,
        elem: ElemTy,
        val: NodeId,
    },
    Tuple(Vec<MirVal>),
    Range(NodeId, NodeId, ElemTy, NodeId),
    RangeTo(NodeId, ElemTy),
    RangeFrom(NodeId, ElemTy),
    Subslice(u8, Option<NodeId>, NodeId, ElemTy),
    Option(NodeId, Box<MirVal>),
    Either(NodeId, Box<MirVal>, Box<MirVal>),
    Enum(NodeId, Box<MirVal>),
    SliceIter(u8, NodeId, NodeId, ElemTy, NodeId, Option<NodeId>, bool),
    ConstSliceIter(ElemTy, usize, Vec<u8>, NodeId, NodeId),
    CharsIter(Box<MirVal>),
    SliceChunks(u8, NodeId, NodeId, NodeId, Option<usize>, ElemTy, NodeId),
    EnumerateIter(NodeId, NodeId, Box<MirVal>),
    CopiedIter(Box<MirVal>),
    ZipIter(Box<MirVal>, Box<MirVal>),
    Buf(u8),
    PtrBox(Box<MirVal>),
    ConstTable(ElemTy, usize, Vec<u8>),
    SliceMetaLen(usize),
    OpaqueSliceLen(NodeId),
    Ref(usize),
    PlaceRef(MirPlace),
    Unit,
}

#[derive(Clone, Debug)]
pub(super) struct LowerState {
    pub(super) locals: Vec<Option<MirVal>>,
    pub(super) mem: NodeId,
    pub(super) local_bufs: BTreeMap<usize, u8>,
    pub(super) storage_live: BTreeSet<usize>,
    pub(super) div_assert: Option<NodeId>,
    pub(super) shift_assert: Option<NodeId>,
    pub(super) branch_guard: Option<NodeId>,
    pub(super) nonzero_guards: BTreeMap<NodeId, NodeId>,
}

pub(super) struct MirCtx<'a> {
    pub(super) mir_fns: &'a [MirFn],
    pub(super) fn_index: &'a BTreeMap<String, usize>,
    pub(super) func: &'a mut Function,
    pub(super) loops: BTreeMap<usize, NaturalLoop>,
    pub(super) ipdom: Vec<Option<usize>>,
    pub(super) preds_count: Vec<usize>,
    pub(super) permissive: bool,
    pub(super) call_depth: u8,
    pub(super) cfg_depth: usize,
    pub(super) cfg_steps: usize,
    pub(super) in_loop_body: bool,
    pub(super) active_fns: BTreeSet<String>,
}

pub(super) use crate::fe::builder::RvsdgEmit as FnEmit;
use crate::fe::builder::RvsdgEmit;

impl RvsdgEmit for MirCtx<'_> {
    fn rvsdg_fn(&self) -> &Function {
        self.func
    }

    fn rvsdg_fn_mut(&mut self) -> &mut Function {
        self.func
    }
}

pub(super) fn lower_mir_function(
    mir_fn: &MirFn,
    mir_fns: &[MirFn],
    fn_index: &BTreeMap<String, usize>,
    domains: Option<&BTreeMap<String, ValueDomain>>,
    permissive: bool,
) -> Result<Function, FrontendError> {
    let mut func = Function::new(&mir_fn.name);
    let root = func.root_region;
    let mut local_bufs = BTreeMap::new();
    let mut locals: Vec<Option<MirVal>> = vec![None; mir_fn.locals.len()];

    let mut nonzero_params = Vec::new();
    for idx in 1..=mir_fn.arg_count {
        let decl = &mir_fn.locals[idx];
        let pname = decl
            .debug_name
            .clone()
            .unwrap_or_else(|| format!("arg_{idx}"));
        let dom_override = domains.and_then(|d| d.get(&pname)).copied();
        let val = lower_param_val(
            &mut func,
            &pname,
            &decl.ty,
            dom_override,
            Some(idx),
            &mut local_bufs,
            &mut nonzero_params,
        );
        locals[idx] = Some(val);
    }

    let mut mem_init = func.op(root, ElemTy::MemToken, Op::MemInit);
    let nonzero_guards = func.sassert_nonzero_params(root, &mut mem_init, &nonzero_params);
    let mut state = LowerState {
        locals,
        mem: mem_init,
        local_bufs,
        storage_live: BTreeSet::new(),
        div_assert: None,
        shift_assert: None,
        branch_guard: None,
        nonzero_guards,
    };

    let mut return_tys = Vec::new();
    collect_mir_return_tys(&mir_fn.locals[0].ty, &mut return_tys);
    func.return_tys = return_tys;

    let (loops, ipdom, preds_count) = analyze_cfg(&mir_fn.blocks);
    let mut active_fns = BTreeSet::new();
    active_fns.insert(mir_fn.name.clone());
    let mut ctx = MirCtx {
        mir_fns,
        fn_index,
        func: &mut func,
        loops,
        ipdom,
        preds_count,
        permissive,
        call_depth: 0,
        cfg_depth: 0,
        cfg_steps: 0,
        in_loop_body: false,
        active_fns,
    };
    let stop_bbs = BTreeSet::new();
    lower_cfg_segment(&mut ctx, mir_fn, root, 0, &stop_bbs, None, &mut state)?;

    let mut root_results = Vec::new();
    if !mir_fn.blocks.is_empty() && !func.return_tys.is_empty() {
        if let Some(Some(ret_val)) = state.locals.first() {
            let mut nodes = Vec::new();
            ret_val.collect_nodes(&mut nodes);
            if matches!(
                mir_fn.locals[0].ty,
                MirTy::Either(_, _) | MirTy::OptionTy(_) | MirTy::Tuple(_) | MirTy::PtrTo(_, _)
            ) && matches!(
                ret_val,
                MirVal::Either(_, _, _)
                    | MirVal::Option(_, _)
                    | MirVal::Tuple(..)
                    | MirVal::PtrBox(..)
            ) {
                func.return_tys = nodes.iter().map(|(_, t)| *t).collect();
            }
            for (nid, _) in nodes {
                if root_results.len() < func.return_tys.len() {
                    root_results.push(nid);
                }
            }
        }
    }
    while root_results.len() < func.return_tys.len() {
        if !permissive {
            return Err(FrontendError::new(format!(
                "MIR function `{}` missing return value",
                mir_fn.name
            )));
        }
        let ty = func.return_tys[root_results.len()];
        let top = emit_host_val_and_barrier_raw(
            &mut func,
            root,
            ty,
            MIR_OPAQUE_MISSING_RET,
            Vec::new(),
            &mut state.mem,
        );
        root_results.push(top);
    }
    for idx in 0..func.return_tys.len() {
        let exp_ty = func.return_tys[idx];
        let got_id = root_results[idx];
        let got_ty = func.nodes[got_id].ty;
        if got_ty != exp_ty {
            if got_ty.is_float()
                || exp_ty.is_float()
                || got_ty == ElemTy::Ptr
                || exp_ty == ElemTy::Ptr
                || got_ty.is_mem_token()
                || exp_ty.is_mem_token()
            {
                return Err(FrontendError::new(format!(
                    "unsupported return cast `{got_ty:?} -> {exp_ty:?}`"
                )));
            }
            let cast_id = func.op(
                root,
                exp_ty,
                Op::Cast {
                    val: got_id,
                    to: exp_ty,
                    signed: got_ty.is_signed(),
                },
            );
            root_results[idx] = cast_id;
        }
    }
    func.set_results(root, root_results);
    let mut norm = func.clone();
    if crate::fe::normalize_counted_loops(&mut norm) > 0 && norm.validate().is_ok() {
        func = norm;
    }
    Ok(func)
}

fn lower_ref_buf_param(
    func: &mut Function,
    pname: &str,
    mutable: bool,
    elem: ElemTy,
    len: Option<usize>,
    dom_override: Option<ValueDomain>,
    top_local: Option<usize>,
    local_bufs: &mut BTreeMap<usize, u8>,
) -> MirVal {
    let buf_id = func.add_buf_param(pname, mutable, elem, len, dom_override);
    if let Some(idx) = top_local {
        local_bufs.insert(idx, buf_id);
        MirVal::Ref(idx)
    } else {
        MirVal::Buf(buf_id)
    }
}

fn lower_param_val(
    func: &mut Function,
    pname: &str,
    ty: &MirTy,
    dom_override: Option<ValueDomain>,
    top_local: Option<usize>,
    local_bufs: &mut BTreeMap<usize, u8>,
    nonzero_params: &mut Vec<(NodeId, ElemTy)>,
) -> MirVal {
    match ty {
        MirTy::Unit => MirVal::Unit,
        MirTy::Ref(mutable, elem, len, _) => lower_ref_buf_param(
            func,
            pname,
            *mutable,
            *elem,
            *len,
            dom_override,
            top_local,
            local_bufs,
        ),
        MirTy::NonScalarRef(mutable, len, _) => lower_ref_buf_param(
            func,
            pname,
            *mutable,
            ElemTy::U8,
            *len,
            dom_override,
            top_local,
            local_bufs,
        ),
        MirTy::Scalar(e) => {
            let dom = dom_override.unwrap_or_else(|| e.natural_domain());
            let pnode = func.add_param(pname.to_owned(), *e, dom);
            MirVal::Scalar(pnode, *e)
        }
        MirTy::NonZero(e) => {
            let mut dom = dom_override.unwrap_or_else(|| e.natural_domain());
            if e.is_unsigned() {
                dom = dom.meet(ValueDomain::range(1, e.natural_domain().hi));
            }
            let pnode = func.add_param(pname.to_owned(), *e, dom);
            nonzero_params.push((pnode, *e));
            MirVal::Scalar(pnode, *e)
        }
        MirTy::PtrTo(false, inner) if matches!(**inner, MirTy::Scalar(_)) => {
            let MirTy::Scalar(e) = **inner else {
                unreachable!()
            };
            let dom = dom_override.unwrap_or_else(|| e.natural_domain());
            let pnode = func.add_param(pname.to_owned(), e, dom);
            MirVal::BorrowedScalar(pnode, e)
        }
        MirTy::Tuple(items) => {
            let mut vals = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let f_name = format!("{pname}.{i}");
                vals.push(lower_param_val(
                    func,
                    &f_name,
                    item,
                    None,
                    None,
                    local_bufs,
                    nonzero_params,
                ));
            }
            MirVal::Tuple(vals)
        }
        MirTy::PtrTo(true, inner)
            if top_local.is_some()
                && matches!(
                    **inner,
                    MirTy::Tuple(ref f) if f.len() == 1 && matches!(f[0], MirTy::Scalar(_))
                ) =>
        {
            let MirTy::Tuple(ref f) = **inner else {
                unreachable!()
            };
            let MirTy::Scalar(elem) = f[0] else {
                unreachable!()
            };
            lower_ref_buf_param(
                func,
                pname,
                true,
                elem,
                Some(1),
                dom_override,
                top_local,
                local_bufs,
            )
        }
        MirTy::PtrTo(mutable, inner)
            if top_local.is_some()
                && matches!(
                    **inner,
                    MirTy::Tuple(ref f)
                        if f.len() == 1 && matches!(f[0], MirTy::Ref(_, _, Some(_), false))
                ) =>
        {
            let MirTy::Tuple(ref f) = **inner else {
                unreachable!()
            };
            let MirTy::Ref(_, elem, Some(len), false) = f[0] else {
                unreachable!()
            };
            lower_ref_buf_param(
                func,
                pname,
                *mutable,
                elem,
                Some(len),
                dom_override,
                top_local,
                local_bufs,
            )
        }
        MirTy::PtrTo(_, inner) if matches!(**inner, MirTy::Tuple(_)) => {
            let inner_val = lower_param_val(
                func,
                pname,
                inner,
                dom_override,
                None,
                local_bufs,
                nonzero_params,
            );
            MirVal::PtrBox(Box::new(inner_val))
        }
        _ => {
            let dom = dom_override.unwrap_or(ValueDomain::top());
            let pnode = func.add_param(pname.to_owned(), ElemTy::I64, dom);
            MirVal::Scalar(pnode, ElemTy::I64)
        }
    }
}

fn collect_mir_return_tys(ty: &MirTy, out: &mut Vec<ElemTy>) {
    match ty {
        MirTy::Unit => {}
        MirTy::Scalar(e) | MirTy::NonZero(e) => out.push(*e),
        MirTy::Tuple(items) => {
            for it in items {
                collect_mir_return_tys(it, out);
            }
        }
        MirTy::PtrTo(_, inner) if matches!(**inner, MirTy::Tuple(_)) => {
            collect_mir_return_tys(inner, out);
        }
        MirTy::PtrTo(false, inner) if matches!(**inner, MirTy::Scalar(_)) => {
            let MirTy::Scalar(e) = **inner else {
                unreachable!()
            };
            out.push(e);
        }
        MirTy::Either(v0, v1) => {
            out.push(ElemTy::I64);
            collect_mir_return_tys(v0, out);
            collect_mir_return_tys(v1, out);
        }
        _ => out.push(ElemTy::I64),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SegmentExit {
    StopReached(usize),
    LoopBranch { stayed: NodeId },
    Returned,
}

pub(super) fn lower_cfg_segment(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    bb: usize,
    stop_bbs: &BTreeSet<usize>,
    active_loop: Option<usize>,
    state: &mut LowerState,
) -> Result<SegmentExit, FrontendError> {
    ctx.cfg_depth += 1;
    if ctx.cfg_depth > 24 {
        ctx.cfg_depth -= 1;
        return Err(FrontendError::new(
            "MIR CFG lowering exceeded max recursion depth (24)",
        ));
    }
    let res = lower_cfg_segment_inner(ctx, mir_fn, region, bb, stop_bbs, active_loop, state);
    ctx.cfg_depth -= 1;
    res
}

fn lower_cfg_segment_inner(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    mut bb: usize,
    stop_bbs: &BTreeSet<usize>,
    active_loop: Option<usize>,
    state: &mut LowerState,
) -> Result<SegmentExit, FrontendError> {
    loop {
        ctx.cfg_steps += 1;
        if ctx.cfg_steps > 2048 {
            return Err(FrontendError::new(
                "MIR CFG lowering exceeded max step budget (2048)",
            ));
        }
        if stop_bbs.contains(&bb) {
            return Ok(SegmentExit::StopReached(bb));
        }
        if active_loop != Some(bb) {
            if let Some(lp) = ctx.loops.get(&bb).cloned() {
                let next_bb = lower_natural_loop(ctx, mir_fn, region, &lp, state)?;
                if let Some(nb) = next_bb {
                    bb = nb;
                    continue;
                }
                return Ok(SegmentExit::Returned);
            }
        }

        let Some(block) = mir_fn.blocks.get(bb) else {
            return Ok(SegmentExit::Returned);
        };
        if block.is_cleanup {
            return Ok(SegmentExit::Returned);
        }
        for stmt in &block.stmts {
            apply_stmt(ctx, mir_fn, region, stmt, state)?;
        }

        match &block.term {
            MirTerm::Goto(next) => {
                bb = *next;
            }
            MirTerm::Return | MirTerm::Unreachable => {
                return Ok(SegmentExit::Returned);
            }
            MirTerm::Assert(cond, expected, msg, target) => {
                emit_mir_assert(ctx, mir_fn, region, cond, *expected, msg, state)?;
                bb = *target;
            }
            MirTerm::Call(callee, args, dest, target) => {
                let prev_in_loop = ctx.in_loop_body;
                if active_loop.is_some() {
                    ctx.in_loop_body = true;
                }
                let call_res = lower_call(ctx, mir_fn, region, callee, args, dest, state);
                ctx.in_loop_body = prev_in_loop;
                call_res?;
                bb = *target;
            }
            MirTerm::CallDiverge(callee, args, dest) => {
                if ctx.permissive {
                    emit_host_effect_call(ctx, mir_fn, region, callee, args, dest, state)?;
                    return Ok(SegmentExit::Returned);
                }
                return Err(FrontendError::new(format!("diverging MIR call `{callee}`")));
            }
            MirTerm::Drop(place, target) => {
                if ctx.permissive
                    && !is_elidable_non_drop(
                        mir_fn,
                        place,
                        state,
                        active_loop.is_some() || ctx.in_loop_body,
                    )
                {
                    emit_host_effect_drop(ctx, region, place, state);
                }
                bb = *target;
            }
            MirTerm::SwitchInt(disc, targets, otherwise) => {
                let disc_val = eval_operand_node(ctx, mir_fn, region, disc, state)?;
                if let Some((surviving_bb, keep_true)) =
                    detect_assert_panic_switch(mir_fn, targets, *otherwise)
                {
                    let dty = ctx.func.nodes[disc_val].ty;
                    let assert_cond = ctx.ensure_bool(region, disc_val, dty, !keep_true);
                    let sa = ctx.sassert(
                        region,
                        &mut state.mem,
                        assert_cond,
                        ObligationKind::ExplicitAssert,
                    );
                    state.branch_guard = Some(sa);
                    bb = surviving_bb;
                    continue;
                }
                let is_live_bb = |t: usize| {
                    mir_fn
                        .blocks
                        .get(t)
                        .is_some_and(|b| !b.is_cleanup && !matches!(b.term, MirTerm::Unreachable))
                };
                let live_arms: Vec<(i64, usize)> = targets
                    .iter()
                    .copied()
                    .filter(|&(_, tgt)| is_live_bb(tgt))
                    .collect();
                let otherwise_live = is_live_bb(*otherwise);
                if live_arms.len() == 1 && !otherwise_live {
                    bb = live_arms[0].1;
                    continue;
                }
                if live_arms.is_empty() {
                    bb = *otherwise;
                    continue;
                }
                if live_arms.len() > MAX_MIR_SWITCH_ARMS {
                    return Err(FrontendError::new(format!(
                        "mir_switch_arms_exceeded: {} arms exceeds limit {MAX_MIR_SWITCH_ARMS}",
                        live_arms.len()
                    )));
                }

                let merge_bb = find_switch_merge(mir_fn, ctx, bb, stop_bbs);
                let live_locals = collect_switch_live_locals(
                    ctx,
                    mir_fn,
                    region,
                    bb,
                    merge_bb,
                    stop_bbs,
                    active_loop,
                    state,
                )?;

                let mut branch_stop = stop_bbs.clone();
                if let Some(m) = merge_bb {
                    branch_stop.insert(m);
                }

                let sg = SwitchGammaCtx {
                    mir_fn,
                    region,
                    branch_stop: &branch_stop,
                    active_loop,
                    live_locals: &live_locals,
                };
                let exit = if let Some((mut pred_node, false_bb, mut true_bb)) =
                    bool_switch_arms(mir_fn, disc_val, targets, *otherwise)
                {
                    if ctx.func.nodes[pred_node].ty == ElemTy::Bool {
                        let false_reads =
                            collect_read_locals_in_subcfg(mir_fn, false_bb, &branch_stop);
                        while true_bb != bb
                            && !branch_stop.contains(&true_bb)
                            && !ctx.loops.contains_key(&true_bb)
                            && ctx.preds_count.get(true_bb).copied().unwrap_or(0) == 1
                            && is_pure_conjunction_block(&mir_fn.blocks[true_bb], &false_reads)
                        {
                            let MirTerm::SwitchInt(next_disc, next_targets, next_otherwise) =
                                &mir_fn.blocks[true_bb].term
                            else {
                                break;
                            };
                            let Some((_, nf, nt)) =
                                bool_switch_arms(mir_fn, 0, next_targets, *next_otherwise)
                            else {
                                break;
                            };
                            if nf != false_bb || nt == true_bb {
                                break;
                            }
                            let next_stmts = mir_fn.blocks[true_bb].stmts.clone();
                            for stmt in &next_stmts {
                                apply_stmt(ctx, mir_fn, region, stmt, state)?;
                            }
                            let next_pred =
                                eval_operand_node(ctx, mir_fn, region, next_disc, state)?;
                            pred_node = and_bool_pred(ctx.func, region, pred_node, next_pred);
                            true_bb = nt;
                        }
                    }
                    lower_binary_gamma(ctx, &sg, pred_node, false_bb, true_bb, state)?
                } else {
                    let (arms, default_bb) = if otherwise_live {
                        (live_arms.as_slice(), *otherwise)
                    } else {
                        let last = live_arms[live_arms.len() - 1].1;
                        (&live_arms[..live_arms.len() - 1], last)
                    };
                    lower_switch_cascade(ctx, &sg, disc_val, arms, default_bb, state, 0)?
                };

                if let Some(m) = merge_bb {
                    if !stop_bbs.contains(&m) {
                        bb = m;
                        continue;
                    }
                    return Ok(SegmentExit::StopReached(m));
                }
                return Ok(exit);
            }
        }
    }
}

fn is_panic_diverge_bb(mir_fn: &MirFn, mut bb: usize) -> bool {
    for _ in 0..4 {
        let Some(blk) = mir_fn.blocks.get(bb) else {
            return false;
        };
        if blk.is_cleanup {
            return false;
        }
        match &blk.term {
            MirTerm::Goto(next) => bb = *next,
            MirTerm::Unreachable => return true,
            MirTerm::CallDiverge(func, _, _) => {
                return func.contains("panic") || func.contains("unreachable");
            }
            _ => return false,
        }
    }
    false
}

fn detect_assert_panic_switch(
    mir_fn: &MirFn,
    targets: &[(i64, usize)],
    otherwise: usize,
) -> Option<(usize, bool)> {
    if targets.len() != 1 {
        return None;
    }
    let (val, tgt) = targets[0];
    let tgt_panics = is_panic_diverge_bb(mir_fn, tgt);
    let oth_panics = is_panic_diverge_bb(mir_fn, otherwise);
    if tgt_panics && !oth_panics && val == 0 {
        Some((otherwise, true))
    } else if tgt_panics && !oth_panics && val == 1 {
        Some((otherwise, false))
    } else if oth_panics && !tgt_panics && val == 1 {
        Some((tgt, true))
    } else if oth_panics && !tgt_panics && val == 0 {
        Some((tgt, false))
    } else {
        None
    }
}

pub(super) fn ensure_bool_node(func: &mut Function, region: RegionId, id: NodeId) -> NodeId {
    if func.nodes[id].ty == ElemTy::Bool {
        id
    } else {
        let z = func.ci(region, func.nodes[id].ty, 0);
        func.cmp(region, CmpKind::Ne, id, z)
    }
}

fn and_bool_pred(func: &mut Function, region: RegionId, a: NodeId, b: NodeId) -> NodeId {
    let b_bool = ensure_bool_node(func, region, b);
    func.op(region, ElemTy::Bool, Op::BitAnd(a, b_bool))
}

struct SwitchGammaCtx<'a> {
    mir_fn: &'a MirFn,
    region: RegionId,
    branch_stop: &'a BTreeSet<usize>,
    active_loop: Option<usize>,
    live_locals: &'a [usize],
}

struct GammaFinalizeArgs<'a> {
    region: RegionId,
    pred_node: NodeId,
    inputs: Vec<NodeId>,
    br0: RegionId,
    br1: RegionId,
    extra_out_tys: &'a [ElemTy],
    state_out_len: usize,
    shape: &'a [(usize, MirVal)],
    active_loop: Option<usize>,
    exit_tag_needed: bool,
    res0: Option<SegmentExit>,
    res1: Option<SegmentExit>,
}

enum SwitchBranchTarget<'a> {
    Block(usize),
    Cascade {
        disc_val: NodeId,
        arms: &'a [(i64, usize)],
        default_bb: usize,
    },
}

fn lower_switch_cascade(
    ctx: &mut MirCtx<'_>,
    sg: &SwitchGammaCtx<'_>,
    disc_val: NodeId,
    arms: &[(i64, usize)],
    default_bb: usize,
    state: &mut LowerState,
    depth: u16,
) -> Result<SegmentExit, FrontendError> {
    if arms.is_empty() {
        return lower_cfg_segment(
            ctx,
            sg.mir_fn,
            sg.region,
            default_bb,
            sg.branch_stop,
            sg.active_loop,
            state,
        );
    }
    if arms.len() > MAX_MIR_SWITCH_ARMS {
        return Err(FrontendError::new(format!(
            "mir_switch_arms_exceeded: {} arms exceeds limit {MAX_MIR_SWITCH_ARMS}",
            arms.len()
        )));
    }
    if depth >= MAX_MIR_SWITCH_DEPTH {
        return Err(FrontendError::new(format!(
            "MIR switch cascade exceeded max depth ({MAX_MIR_SWITCH_DEPTH})"
        )));
    }
    let (val, arm_bb) = arms[0];
    let disc_ty = ctx.func.nodes[disc_val].ty;
    let arm_val = disc_ty.cast_i64(val);
    let c = ctx
        .func
        .push_node(sg.region, disc_ty, Op::ConstInt(arm_val));
    let pred_node = ctx
        .func
        .push_node(sg.region, ElemTy::Bool, Op::Cmp(CmpKind::Eq, disc_val, c));
    lower_switch_gamma_pair(
        ctx,
        sg,
        pred_node,
        SwitchBranchTarget::Cascade {
            disc_val,
            arms: &arms[1..],
            default_bb,
        },
        SwitchBranchTarget::Block(arm_bb),
        state,
        depth,
    )
}

fn lower_binary_gamma(
    ctx: &mut MirCtx<'_>,
    sg: &SwitchGammaCtx<'_>,
    pred_node: NodeId,
    false_bb: usize,
    true_bb: usize,
    state: &mut LowerState,
) -> Result<SegmentExit, FrontendError> {
    lower_switch_gamma_pair(
        ctx,
        sg,
        pred_node,
        SwitchBranchTarget::Block(false_bb),
        SwitchBranchTarget::Block(true_bb),
        state,
        0,
    )
}

fn lower_switch_gamma_pair(
    ctx: &mut MirCtx<'_>,
    sg: &SwitchGammaCtx<'_>,
    pred_node: NodeId,
    br0_target: SwitchBranchTarget<'_>,
    br1_target: SwitchBranchTarget<'_>,
    state: &mut LowerState,
    depth: u16,
) -> Result<SegmentExit, FrontendError> {
    let (in_nodes_tys, shape) = state.snapshot_slots(sg.live_locals);
    let inputs: Vec<NodeId> = in_nodes_tys.iter().map(|&(id, _)| id).collect();
    let output_tys: Vec<ElemTy> = in_nodes_tys.iter().map(|&(_, ty)| ty).collect();
    let exit_tag_needed = sg.active_loop.is_some();
    let extra_out_tys = if exit_tag_needed {
        let mut v = output_tys.clone();
        v.push(ElemTy::Bool);
        v
    } else {
        output_tys.clone()
    };

    let br0 = ctx.func.new_region(
        sg.region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br1 = ctx.func.new_region(
        sg.region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );

    let mut res0 = None;
    let mut res1 = None;
    for (br_reg, tgt, is_true_br, slot) in [
        (br0, br0_target, false, &mut res0),
        (br1, br1_target, true, &mut res1),
    ] {
        let mut br_args = Vec::with_capacity(in_nodes_tys.len());
        for &(_, ty) in &in_nodes_tys {
            br_args.push(ctx.func.add_region_arg(br_reg, ty, None));
        }
        let mut br_state = state.clone();
        br_state.apply_region_args(&shape, &br_args);
        if is_true_br && crate::fe::is_guard_candidate(ctx.func, pred_node) {
            br_state.branch_guard = Some(pred_node);
        }
        let exit = match tgt {
            SwitchBranchTarget::Block(bb) => lower_cfg_segment(
                ctx,
                sg.mir_fn,
                br_reg,
                bb,
                sg.branch_stop,
                sg.active_loop,
                &mut br_state,
            )?,
            SwitchBranchTarget::Cascade {
                disc_val,
                arms,
                default_bb,
            } => {
                let nested_sg = SwitchGammaCtx {
                    region: br_reg,
                    ..*sg
                };
                lower_switch_cascade(
                    ctx,
                    &nested_sg,
                    disc_val,
                    arms,
                    default_bb,
                    &mut br_state,
                    depth + 1,
                )?
            }
        };
        finish_gamma_branch(
            ctx,
            sg.mir_fn,
            br_reg,
            sg.active_loop,
            exit_tag_needed,
            &shape,
            &mut br_state,
            exit,
        )?;
        *slot = Some(exit);
    }

    finalize_gamma_node(
        ctx.func,
        GammaFinalizeArgs {
            region: sg.region,
            pred_node,
            inputs,
            br0,
            br1,
            extra_out_tys: &extra_out_tys,
            state_out_len: in_nodes_tys.len(),
            shape: &shape,
            active_loop: sg.active_loop,
            exit_tag_needed,
            res0,
            res1,
        },
        state,
    )
}

fn finish_gamma_branch(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    br_reg: RegionId,
    active_loop: Option<usize>,
    exit_tag_needed: bool,
    shape: &[(usize, MirVal)],
    br_state: &mut LowerState,
    exit: SegmentExit,
) -> Result<(), FrontendError> {
    if matches!(exit, SegmentExit::StopReached(s) if Some(s) == active_loop)
        || matches!(exit, SegmentExit::LoopBranch { .. })
    {
        br_state.commit_pending_iter_steps();
    }
    unify_state_outputs(ctx, mir_fn, br_reg, shape, br_state)?;
    let mut outs = br_state.collect_outputs(shape);
    if exit_tag_needed {
        let cnode = match exit {
            SegmentExit::StopReached(s) if Some(s) == active_loop => {
                ctx.ci(br_reg, ElemTy::Bool, 1)
            }
            SegmentExit::LoopBranch { stayed } => stayed,
            _ => ctx.ci(br_reg, ElemTy::Bool, 0),
        };
        outs.push(cnode);
    }
    ctx.func.set_results(br_reg, outs);
    Ok(())
}

fn finalize_gamma_node(
    func: &mut Function,
    args: GammaFinalizeArgs<'_>,
    state: &mut LowerState,
) -> Result<SegmentExit, FrontendError> {
    let GammaFinalizeArgs {
        region,
        pred_node,
        inputs,
        br0,
        br1,
        extra_out_tys,
        state_out_len,
        shape,
        active_loop,
        exit_tag_needed,
        res0,
        res1,
    } = args;
    let gamma = func.op(
        region,
        extra_out_tys.first().copied().unwrap_or(ElemTy::MemToken),
        Op::Gamma {
            pred: pred_node,
            inputs,
            branches: vec![br0, br1],
            output_tys: extra_out_tys.to_vec(),
        },
    );
    let mut proj_nodes = Vec::with_capacity(extra_out_tys.len());
    for (i, &ty) in extra_out_tys.iter().enumerate() {
        proj_nodes.push(func.op(
            region,
            ty,
            Op::Project {
                owner: gamma,
                index: i,
            },
        ));
    }
    state.apply_region_args(shape, &proj_nodes[..state_out_len]);

    let stays_loop = |res: Option<SegmentExit>| {
        matches!(res, Some(SegmentExit::StopReached(s)) if Some(s) == active_loop)
            || matches!(res, Some(SegmentExit::LoopBranch { .. }))
    };
    if exit_tag_needed && (stays_loop(res0) || stays_loop(res1)) {
        let both_direct = matches!(
            (res0, res1),
            (
                Some(SegmentExit::StopReached(s0)),
                Some(SegmentExit::StopReached(s1)),
            ) if s0 == s1 && Some(s0) == active_loop
        );
        if both_direct {
            return Ok(SegmentExit::StopReached(active_loop.unwrap_or(0)));
        }
        return Ok(SegmentExit::LoopBranch {
            stayed: proj_nodes[state_out_len],
        });
    }
    if let (Some(SegmentExit::StopReached(s0)), Some(SegmentExit::StopReached(_))) = (res0, res1) {
        return Ok(SegmentExit::StopReached(s0));
    }
    Ok(SegmentExit::Returned)
}
