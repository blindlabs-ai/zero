//! Lowers parsed `MirFn` CFGs into `zero_ir::Function` RVSDG regions (`Gamma`/`Theta`/mem).

mod adt;
mod as_chunks_zero;
mod bit_bytes;
mod builtins;
mod char_closed;
pub(super) mod const_table;
mod eval;
mod iter;
mod iter_comb;
mod iter_fold;
mod loops;
mod overflow;
mod place;
mod place_call;
mod place_host;
mod shape;
mod slice_ops;
mod str_iter;
pub(super) mod struct_scalar;
mod switch_cfg;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::host_effect::MIR_OPAQUE_MISSING_RET;
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, ValueDomain};

use super::cfg::{NaturalLoop, analyze_cfg};
use super::{MirFn, MirPlace, MirTerm, MirTy};
use crate::fe::FrontendError;
use eval::{apply_stmt, emit_mir_assert};
use loops::lower_natural_loop;
use place_call::lower_call;
use place_host::{
    emit_host_effect_call, emit_host_effect_drop, emit_host_val_and_barrier_raw,
    is_elidable_non_drop,
};
use switch_cfg::ensure_bool_node;
use switch_cfg::{SwitchLowerArgs, SwitchOutcome, lower_switch_and_merge};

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
    FilterIter(Box<MirVal>, String, Box<MirVal>, bool),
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

pub(super) struct MirFnIndex<'a> {
    pub(super) by_name: BTreeMap<&'a str, usize>,
    pub(super) methods: BTreeSet<&'a str>,
    pub(super) by_suffix: BTreeMap<&'a str, Vec<usize>>,
}

impl<'a> MirFnIndex<'a> {
    pub(super) fn new(mir_fns: &'a [MirFn]) -> Self {
        let mut by_name = BTreeMap::new();
        let mut methods = BTreeSet::new();
        let mut by_suffix: BTreeMap<&'a str, Vec<usize>> = BTreeMap::new();
        for (i, f) in mir_fns.iter().enumerate() {
            let name = f.name.as_str();
            by_name.insert(name, i);
            methods.insert(iter::mir_callee_method(name));
            let suffix = name.rsplit("::").next().unwrap_or(name);
            by_suffix.entry(suffix).or_default().push(i);
        }
        Self {
            by_name,
            methods,
            by_suffix,
        }
    }
}

pub(super) struct MirCtx<'a> {
    pub(super) mir_fns: &'a [MirFn],
    pub(super) fn_index: &'a MirFnIndex<'a>,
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
    pub(super) tracked_merges: Vec<usize>,
    pub(super) pending_region_inputs: BTreeMap<RegionId, Vec<NodeId>>,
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

pub(super) fn lower_mir_function<'a>(
    mir_fn: &'a MirFn,
    mir_fns: &'a [MirFn],
    fn_index: &'a MirFnIndex<'a>,
    domains: Option<&BTreeMap<String, ValueDomain>>,
    permissive: bool,
) -> Result<Function, FrontendError> {
    if mir_fn.locals.iter().any(|l| {
        l.raw_ty
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|tok| tok == "f128")
    }) {
        return Err(FrontendError::new("unsupported f128: fail-closed"));
    }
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
        tracked_merges: Vec::new(),
        pending_region_inputs: BTreeMap::new(),
    };
    let stop_bbs = BTreeSet::new();
    if !as_chunks_zero::try_lower_as_chunks_zero_scan(&mut ctx, mir_fn, root, &mut state) {
        lower_cfg_segment(&mut ctx, mir_fn, root, 0, &stop_bbs, None, &mut state)?;
    }

    let mut root_results = Vec::new();
    if !mir_fn.blocks.is_empty() && !func.return_tys.is_empty() {
        if let Some(ret_val) = state.locals.first().and_then(|v| v.clone()) {
            let mut handled_concrete = false;
            if matches!(
                mir_fn.locals[0].ty,
                MirTy::Opaque | MirTy::Ref(_, _, Some(_), false)
            ) {
                let mut concrete_nodes = Vec::new();
                let mut saw_buf = false;
                if collect_concrete_ret_nodes(
                    &mut func,
                    root,
                    &ret_val,
                    &state,
                    &mut concrete_nodes,
                    &mut saw_buf,
                ) && saw_buf
                    && !concrete_nodes.is_empty()
                    && concrete_nodes
                        .iter()
                        .all(|(_, t)| *t != ElemTy::Ptr && !t.is_mem_token())
                {
                    func.return_tys = concrete_nodes.iter().map(|(_, t)| *t).collect();
                    root_results = concrete_nodes.into_iter().map(|(nid, _)| nid).collect();
                    handled_concrete = true;
                }
            }
            if !handled_concrete {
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
        MirTy::PtrTo(mutable, inner)
            if matches!(**inner, MirTy::Tuple(_))
                || (!*mutable && is_ptr_to_scalar_or_tuple(inner)) =>
        {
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

fn is_ptr_to_scalar_or_tuple(ty: &MirTy) -> bool {
    match ty {
        MirTy::Scalar(_) | MirTy::Tuple(_) => true,
        MirTy::PtrTo(false, inner) => is_ptr_to_scalar_or_tuple(inner),
        _ => false,
    }
}

fn resolve_ret_buf_id(val: &MirVal, state: &LowerState) -> Option<u8> {
    match val {
        MirVal::Buf(b) => Some(*b),
        MirVal::Ref(target) => state.local_bufs.get(target).copied().or_else(|| {
            state
                .locals
                .get(*target)
                .and_then(|v| v.as_ref())
                .and_then(|inner| match inner {
                    MirVal::Buf(b) => Some(*b),
                    _ => None,
                })
        }),
        _ => None,
    }
}

fn collect_concrete_ret_nodes(
    func: &mut Function,
    region: RegionId,
    val: &MirVal,
    state: &LowerState,
    out: &mut Vec<(NodeId, ElemTy)>,
    saw_buf: &mut bool,
) -> bool {
    if let Some(b) = resolve_ret_buf_id(val, state) {
        *saw_buf = true;
        let Some(decl) = func.bufs.get(usize::from(b)) else {
            return false;
        };
        let Some(len) = decl.static_len else {
            return false;
        };
        let elem = decl.elem_ty;
        if len == 0
            || len > 32
            || elem.is_float()
            || elem == ElemTy::Ptr
            || elem.is_mem_token()
            || out.len() + len > 32
        {
            return false;
        }
        let len_node = crate::fe::buf_len_node(func, region, b);
        for i in 0..len {
            let idx_c = func.ci(region, ElemTy::U64, i as i64);
            let chk = func.op(
                region,
                ElemTy::U64,
                Op::BoundsCheck {
                    idx: idx_c,
                    len: len_node,
                },
            );
            let ld = func.op(
                region,
                elem,
                Op::Load {
                    mem: state.mem,
                    buf: b,
                    idx: chk,
                },
            );
            func.bind_proof_guard(region, ld, chk);
            out.push((ld, elem));
        }
        return true;
    }
    match val {
        MirVal::Scalar(nid, ty) => {
            if *ty == ElemTy::Ptr || ty.is_mem_token() || out.len() >= 32 {
                return false;
            }
            out.push((*nid, *ty));
            true
        }
        MirVal::Tuple(items) => {
            !items.is_empty()
                && items
                    .iter()
                    .all(|it| collect_concrete_ret_nodes(func, region, it, state, out, saw_buf))
        }
        MirVal::PtrBox(inner) => {
            collect_concrete_ret_nodes(func, region, inner, state, out, saw_buf)
        }
        _ => false,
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

const MAX_MIR_RVSDG_NODES: usize = 16_384;
const MAX_MIR_RVSDG_REGIONS: usize = 512;

pub(super) fn check_ir_budget(func: &Function) -> Result<(), FrontendError> {
    if func.nodes.len() > MAX_MIR_RVSDG_NODES || func.regions.len() > MAX_MIR_RVSDG_REGIONS {
        return Err(FrontendError::new("MIR lowering exceeded RVSDG IR budget"));
    }
    Ok(())
}

#[derive(Clone, PartialEq, Eq)]
pub(super) enum SegmentExit {
    StopReached(usize),
    LoopBranch { stayed: NodeId },
    MultiExit { flags: Vec<(usize, NodeId)> },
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
    if ctx.cfg_depth > 64 {
        ctx.cfg_depth -= 1;
        return Err(FrontendError::new(
            "MIR CFG lowering exceeded max recursion depth (64)",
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
        if ctx.cfg_steps > 8192 {
            return Err(FrontendError::new(
                "MIR CFG lowering exceeded max step budget (8192)",
            ));
        }
        check_ir_budget(ctx.func)?;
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
                match lower_switch_and_merge(
                    ctx,
                    SwitchLowerArgs {
                        mir_fn,
                        region,
                        bb,
                        disc,
                        targets,
                        otherwise: *otherwise,
                        stop_bbs,
                        active_loop,
                    },
                    state,
                )? {
                    SwitchOutcome::ContinueAt(next_bb) => {
                        bb = next_bb;
                        continue;
                    }
                    SwitchOutcome::Exit(exit) => return Ok(exit),
                }
            }
        }
    }
}
