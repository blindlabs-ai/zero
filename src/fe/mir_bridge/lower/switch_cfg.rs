//! Balanced switch-tree compression and earliest-join Gamma lowering for MIR CFGs.

use std::collections::{BTreeMap, BTreeSet};

use super::super::cfg::{collect_read_locals_in_subcfg, find_switch_merge};
use super::super::{MirFn, MirOperand, MirTerm};
use super::eval::{apply_stmt, eval_operand_node};
use super::loops::{bool_switch_arms, is_pure_conjunction_block};
use super::shape::{collect_switch_live_locals, unify_state_outputs};
use super::{FnEmit, LowerState, MirCtx, MirVal, SegmentExit, check_ir_budget, lower_cfg_segment};
use crate::fe::FrontendError;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionId};

pub(super) const MAX_MIR_SWITCH_ARMS: usize = 256;
pub(super) const MAX_MIR_SWITCH_DEPTH: u16 = 64;

pub(super) enum SwitchOutcome {
    ContinueAt(usize),
    Exit(SegmentExit),
}

#[derive(Clone, Copy)]
struct SwitchRun {
    lo: i64,
    hi: i64,
    bb: usize,
}

#[derive(Clone)]
struct TargetGroup {
    bb: usize,
    runs: Vec<SwitchRun>,
}

struct SwitchGammaCtx<'a> {
    mir_fn: &'a MirFn,
    region: RegionId,
    branch_stop: &'a BTreeSet<usize>,
    active_loop: Option<usize>,
    tracked_stops: &'a [usize],
    live_locals: &'a [usize],
}

#[derive(Clone, Copy)]
enum SwitchSlice<'a> {
    Runs(&'a [SwitchRun]),
    Groups(&'a [TargetGroup]),
}

impl<'a> SwitchSlice<'a> {
    fn len(self) -> usize {
        match self {
            Self::Runs(r) => r.len(),
            Self::Groups(g) => g.len(),
        }
    }

    fn single_bb(self) -> usize {
        match self {
            Self::Runs(r) => r[0].bb,
            Self::Groups(g) => g[0].bb,
        }
    }

    fn split_mid(self) -> (Self, Self) {
        match self {
            Self::Runs(r) => {
                let (l, rt) = r.split_at(r.len() / 2);
                (Self::Runs(l), Self::Runs(rt))
            }
            Self::Groups(g) => {
                let (l, rt) = g.split_at(g.len() / 2);
                (Self::Groups(l), Self::Groups(rt))
            }
        }
    }
}

enum SwitchBranchTarget<'a> {
    Block(usize),
    Slice {
        disc_val: NodeId,
        slice: SwitchSlice<'a>,
        default_bb: usize,
    },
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
    tracked_stops: &'a [usize],
    res0: SegmentExit,
    res1: SegmentExit,
}

fn collect_tracked_stops(active_loop: Option<usize>, tracked_merges: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(tracked_merges.len() + usize::from(active_loop.is_some()));
    if let Some(hdr) = active_loop {
        out.push(hdr);
    }
    for &m in tracked_merges {
        if !out.contains(&m) {
            out.push(m);
        }
    }
    out
}

pub(super) struct SwitchLowerArgs<'a> {
    pub(super) mir_fn: &'a MirFn,
    pub(super) region: RegionId,
    pub(super) bb: usize,
    pub(super) disc: &'a MirOperand,
    pub(super) targets: &'a [(i64, usize)],
    pub(super) otherwise: usize,
    pub(super) stop_bbs: &'a BTreeSet<usize>,
    pub(super) active_loop: Option<usize>,
}

pub(super) fn lower_switch_and_merge(
    ctx: &mut MirCtx<'_>,
    args: SwitchLowerArgs<'_>,
    state: &mut LowerState,
) -> Result<SwitchOutcome, FrontendError> {
    let SwitchLowerArgs {
        mir_fn,
        region,
        bb,
        disc,
        targets,
        otherwise,
        stop_bbs,
        active_loop,
    } = args;
    let disc_val = eval_operand_node(ctx, mir_fn, region, disc, state)?;
    if let Some((surviving_bb, keep_true)) = detect_assert_panic_switch(mir_fn, targets, otherwise)
    {
        let dty = ctx.func.nodes[disc_val].ty;
        let assert_cond = ensure_bool_cmp(ctx, region, disc_val, dty, !keep_true);
        let sa = ctx.sassert(
            region,
            &mut state.mem,
            assert_cond,
            ObligationKind::ExplicitAssert,
        );
        state.branch_guard = Some(sa);
        return Ok(SwitchOutcome::ContinueAt(surviving_bb));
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
    let otherwise_live = is_live_bb(otherwise);
    if live_arms.len() == 1 && !otherwise_live {
        return Ok(SwitchOutcome::ContinueAt(live_arms[0].1));
    }
    if live_arms.is_empty() {
        return Ok(SwitchOutcome::ContinueAt(otherwise));
    }
    if live_arms.len() > MAX_MIR_SWITCH_ARMS {
        return Err(FrontendError::new(format!(
            "mir_switch_arms_exceeded: {} arms exceeds limit {MAX_MIR_SWITCH_ARMS}",
            live_arms.len()
        )));
    }

    let merge_info = find_switch_merge(mir_fn, ctx, bb, stop_bbs);
    let merge_bb = merge_info.map(|(m, _)| m);
    let live_locals = collect_switch_live_locals(
        ctx,
        mir_fn,
        region,
        bb,
        merge_info,
        stop_bbs,
        active_loop,
        state,
    )?;

    let mut branch_stop = stop_bbs.clone();
    if let Some(m) = merge_bb {
        branch_stop.insert(m);
    }
    let pushed_merge = if let Some((m, false)) = merge_info {
        if !ctx.tracked_merges.contains(&m) {
            ctx.tracked_merges.push(m);
            true
        } else {
            false
        }
    } else {
        false
    };

    let tracked_stops = collect_tracked_stops(active_loop, &ctx.tracked_merges);
    let sg = SwitchGammaCtx {
        mir_fn,
        region,
        branch_stop: &branch_stop,
        active_loop,
        tracked_stops: &tracked_stops,
        live_locals: &live_locals,
    };

    let exit = if let Some((mut pred_node, false_bb, mut true_bb)) =
        bool_switch_arms(mir_fn, disc_val, targets, otherwise)
    {
        if ctx.func.nodes[pred_node].ty == ElemTy::Bool {
            let false_reads = collect_read_locals_in_subcfg(mir_fn, false_bb, &branch_stop);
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
                let Some((_, nf, nt)) = bool_switch_arms(mir_fn, 0, next_targets, *next_otherwise)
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
                let next_pred = eval_operand_node(ctx, mir_fn, region, next_disc, state)?;
                pred_node = and_bool_pred(ctx.func, region, pred_node, next_pred);
                true_bb = nt;
            }
        }
        lower_binary_gamma(ctx, &sg, pred_node, false_bb, true_bb, state)?
    } else {
        let (arms, default_bb) = if otherwise_live {
            (live_arms.as_slice(), otherwise)
        } else {
            let last = live_arms[live_arms.len() - 1].1;
            (&live_arms[..live_arms.len() - 1], last)
        };
        lower_balanced_switch(ctx, &sg, disc_val, arms, default_bb, state)?
    };

    if pushed_merge {
        ctx.tracked_merges.pop();
    }

    if let Some(m) = merge_bb {
        match exit {
            SegmentExit::StopReached(s) if s == m => {
                if !stop_bbs.contains(&m) {
                    return Ok(SwitchOutcome::ContinueAt(m));
                }
                return Ok(SwitchOutcome::Exit(SegmentExit::StopReached(m)));
            }
            SegmentExit::MultiExit { mut flags } => {
                if let Some(pos) = flags.iter().position(|&(s, _)| s == m) {
                    let (_, reached_m) = flags.remove(pos);
                    let outer_tracked = collect_tracked_stops(active_loop, &ctx.tracked_merges);
                    let next_exit = lower_merge_continuation_gamma(
                        ctx,
                        MergeContArgs {
                            mir_fn,
                            region,
                            merge_bb: m,
                            reached_m,
                            rem_flags: flags,
                            stop_bbs,
                            active_loop,
                            outer_tracked: &outer_tracked,
                        },
                        state,
                    )?;
                    return Ok(SwitchOutcome::Exit(next_exit));
                }
                return Ok(SwitchOutcome::Exit(collapse_multi_exit(active_loop, flags)));
            }
            other => return Ok(SwitchOutcome::Exit(other)),
        }
    }
    Ok(SwitchOutcome::Exit(exit))
}

struct MergeContArgs<'a> {
    mir_fn: &'a MirFn,
    region: RegionId,
    merge_bb: usize,
    reached_m: NodeId,
    rem_flags: Vec<(usize, NodeId)>,
    stop_bbs: &'a BTreeSet<usize>,
    active_loop: Option<usize>,
    outer_tracked: &'a [usize],
}

fn lower_merge_continuation_gamma(
    ctx: &mut MirCtx<'_>,
    args: MergeContArgs<'_>,
    state: &mut LowerState,
) -> Result<SegmentExit, FrontendError> {
    check_ir_budget(ctx.func)?;
    let MergeContArgs {
        mir_fn,
        region,
        merge_bb,
        reached_m,
        rem_flags,
        stop_bbs,
        active_loop,
        outer_tracked,
    } = args;
    let merge_live = collect_switch_live_locals(
        ctx,
        mir_fn,
        region,
        merge_bb,
        None,
        stop_bbs,
        active_loop,
        state,
    )?;
    let (in_nodes_tys, shape) = state.snapshot_slots(&merge_live);
    let mut inputs: Vec<NodeId> = in_nodes_tys.iter().map(|&(id, _)| id).collect();
    inputs.extend(rem_flags.iter().map(|&(_, id)| id));

    let mut extra_out_tys: Vec<ElemTy> = in_nodes_tys.iter().map(|&(_, ty)| ty).collect();
    extra_out_tys.resize(extra_out_tys.len() + outer_tracked.len(), ElemTy::Bool);

    let br0 = ctx.func.new_region(
        region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br1 = ctx.func.new_region(
        region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );

    let mut br0_state_args = Vec::with_capacity(in_nodes_tys.len());
    for &(_, ty) in &in_nodes_tys {
        br0_state_args.push(ctx.func.add_region_arg(br0, ty, None));
    }
    let mut br0_flag_args = Vec::with_capacity(rem_flags.len());
    for _ in &rem_flags {
        br0_flag_args.push(ctx.func.add_region_arg(br0, ElemTy::Bool, None));
    }
    let mut br0_state = state.clone();
    br0_state.apply_region_args(&shape, &br0_state_args);
    let mut br0_outs = br0_state.collect_outputs(&shape);
    let mut res0_flags = Vec::with_capacity(rem_flags.len());
    for (i, &(s, _)) in rem_flags.iter().enumerate() {
        res0_flags.push((s, br0_flag_args[i]));
    }
    for &stop_id in outer_tracked {
        let f = res0_flags
            .iter()
            .find(|&&(s, _)| s == stop_id)
            .map_or_else(|| ctx.ci(br0, ElemTy::Bool, 0), |&(_, n)| n);
        br0_outs.push(f);
    }
    ctx.func.set_results(br0, br0_outs);
    let res0 = collapse_multi_exit(active_loop, res0_flags);

    let mut br1_state_args = Vec::with_capacity(in_nodes_tys.len());
    for &(_, ty) in &in_nodes_tys {
        br1_state_args.push(ctx.func.add_region_arg(br1, ty, None));
    }
    for _ in &rem_flags {
        let _ = ctx.func.add_region_arg(br1, ElemTy::Bool, None);
    }
    let mut br1_state = state.clone();
    br1_state.apply_region_args(&shape, &br1_state_args);
    let res1 = lower_cfg_segment(
        ctx,
        mir_fn,
        br1,
        merge_bb,
        stop_bbs,
        active_loop,
        &mut br1_state,
    )?;
    finish_gamma_branch(
        ctx,
        BranchFinishArgs {
            mir_fn,
            br_reg: br1,
            active_loop,
            tracked_stops: outer_tracked,
            shape: &shape,
        },
        &mut br1_state,
        &res1,
    )?;

    finalize_gamma_node(
        ctx.func,
        GammaFinalizeArgs {
            region,
            pred_node: reached_m,
            inputs,
            br0,
            br1,
            extra_out_tys: &extra_out_tys,
            state_out_len: in_nodes_tys.len(),
            shape: &shape,
            active_loop,
            tracked_stops: outer_tracked,
            res0,
            res1,
        },
        state,
    )
}

fn ensure_bool_cmp(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    val: NodeId,
    dty: ElemTy,
    negate: bool,
) -> NodeId {
    if dty == ElemTy::Bool && !negate {
        return val;
    }
    let z = ctx.func.push_node(region, dty, Op::ConstInt(0));
    let kind = if negate { CmpKind::Eq } else { CmpKind::Ne };
    ctx.func
        .push_node(region, ElemTy::Bool, Op::Cmp(kind, val, z))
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

fn normalize_and_coalesce_runs(
    disc_ty: ElemTy,
    arms: &[(i64, usize)],
    default_bb: usize,
) -> Vec<SwitchRun> {
    let mut seen_keys: Vec<(i64, usize)> = Vec::with_capacity(arms.len());
    if disc_ty.is_signed() {
        let mut by_key: BTreeMap<i64, usize> = BTreeMap::new();
        for &(k, bb) in arms {
            by_key.entry(disc_ty.cast_i64(k)).or_insert(bb);
        }
        for (k, bb) in by_key {
            if bb != default_bb {
                seen_keys.push((k, bb));
            }
        }
    } else {
        let mut by_key: BTreeMap<u64, usize> = BTreeMap::new();
        for &(k, bb) in arms {
            by_key.entry(disc_ty.cast_i64(k) as u64).or_insert(bb);
        }
        for (k, bb) in by_key {
            if bb != default_bb {
                seen_keys.push((k as i64, bb));
            }
        }
    }

    let mut runs: Vec<SwitchRun> = Vec::with_capacity(seen_keys.len());
    for (k, bb) in seen_keys {
        if let Some(last) = runs.last_mut()
            && last.bb == bb
        {
            let contiguous = if disc_ty.is_signed() {
                last.hi.checked_add(1) == Some(k)
            } else {
                (last.hi as u64).checked_add(1) == Some(k as u64)
            };
            if contiguous {
                last.hi = k;
                continue;
            }
        }
        runs.push(SwitchRun { lo: k, hi: k, bb });
    }
    runs
}

fn emit_range_pred(
    func: &mut Function,
    region: RegionId,
    disc_val: NodeId,
    disc_ty: ElemTy,
    lo: i64,
    hi: i64,
) -> NodeId {
    if lo == hi {
        let c = func.push_node(region, disc_ty, Op::ConstInt(lo));
        return func.push_node(region, ElemTy::Bool, Op::Cmp(CmpKind::Eq, disc_val, c));
    }
    let (ge_kind, le_kind) = if disc_ty.is_signed() {
        (CmpKind::Ge, CmpKind::Le)
    } else {
        (CmpKind::Uge, CmpKind::Ule)
    };
    let lo_c = func.push_node(region, disc_ty, Op::ConstInt(lo));
    let hi_c = func.push_node(region, disc_ty, Op::ConstInt(hi));
    let ge = func.push_node(region, ElemTy::Bool, Op::Cmp(ge_kind, disc_val, lo_c));
    let le = func.push_node(region, ElemTy::Bool, Op::Cmp(le_kind, disc_val, hi_c));
    func.push_node(region, ElemTy::Bool, Op::BitAnd(ge, le))
}

fn emit_groups_pred(
    func: &mut Function,
    region: RegionId,
    disc_val: NodeId,
    disc_ty: ElemTy,
    groups: &[TargetGroup],
) -> NodeId {
    let mut acc: Option<NodeId> = None;
    for g in groups {
        for r in &g.runs {
            let p = emit_range_pred(func, region, disc_val, disc_ty, r.lo, r.hi);
            acc = Some(match acc {
                None => p,
                Some(prev) => func.push_node(region, ElemTy::Bool, Op::BitOr(prev, p)),
            });
        }
    }
    acc.unwrap_or_else(|| func.ci(region, ElemTy::Bool, 0))
}

fn lower_balanced_switch(
    ctx: &mut MirCtx<'_>,
    sg: &SwitchGammaCtx<'_>,
    disc_val: NodeId,
    arms: &[(i64, usize)],
    default_bb: usize,
    state: &mut LowerState,
) -> Result<SegmentExit, FrontendError> {
    if arms.len() > MAX_MIR_SWITCH_ARMS {
        return Err(FrontendError::new(format!(
            "mir_switch_arms_exceeded: {} arms exceeds limit {MAX_MIR_SWITCH_ARMS}",
            arms.len()
        )));
    }
    let disc_ty = ctx.func.nodes[disc_val].ty;
    let runs = normalize_and_coalesce_runs(disc_ty, arms, default_bb);
    if runs.is_empty() {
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

    let mut groups: Vec<TargetGroup> = Vec::new();
    for &r in &runs {
        if let Some(g) = groups.iter_mut().find(|g| g.bb == r.bb) {
            g.runs.push(r);
        } else {
            groups.push(TargetGroup {
                bb: r.bb,
                runs: vec![r],
            });
        }
    }

    let slice = if groups.len() <= 8 && runs.len() <= 32 {
        SwitchSlice::Groups(&groups)
    } else {
        SwitchSlice::Runs(&runs)
    };
    lower_balanced_slice(ctx, sg, disc_val, slice, default_bb, state, 0)
}

fn lower_balanced_slice(
    ctx: &mut MirCtx<'_>,
    sg: &SwitchGammaCtx<'_>,
    disc_val: NodeId,
    slice: SwitchSlice<'_>,
    default_bb: usize,
    state: &mut LowerState,
    depth: u16,
) -> Result<SegmentExit, FrontendError> {
    if depth >= MAX_MIR_SWITCH_DEPTH {
        return Err(FrontendError::new(format!(
            "MIR switch cascade exceeded max depth ({MAX_MIR_SWITCH_DEPTH})"
        )));
    }
    let disc_ty = ctx.func.nodes[disc_val].ty;
    if slice.len() == 1 {
        let pred_node = match slice {
            SwitchSlice::Groups(g) => emit_groups_pred(ctx.func, sg.region, disc_val, disc_ty, g),
            SwitchSlice::Runs(r) => {
                emit_range_pred(ctx.func, sg.region, disc_val, disc_ty, r[0].lo, r[0].hi)
            }
        };
        return lower_switch_gamma_pair(
            ctx,
            sg,
            pred_node,
            SwitchBranchTarget::Block(default_bb),
            SwitchBranchTarget::Block(slice.single_bb()),
            state,
            depth,
        );
    }
    let (left, right) = slice.split_mid();
    let pred_node = match left {
        SwitchSlice::Groups(g) => emit_groups_pred(ctx.func, sg.region, disc_val, disc_ty, g),
        SwitchSlice::Runs(_) => {
            let SwitchSlice::Runs(r_right) = right else {
                unreachable!()
            };
            let lt_kind = if disc_ty.is_signed() {
                CmpKind::Lt
            } else {
                CmpKind::Ult
            };
            let pivot_node = ctx
                .func
                .push_node(sg.region, disc_ty, Op::ConstInt(r_right[0].lo));
            ctx.func.push_node(
                sg.region,
                ElemTy::Bool,
                Op::Cmp(lt_kind, disc_val, pivot_node),
            )
        }
    };
    lower_switch_gamma_pair(
        ctx,
        sg,
        pred_node,
        SwitchBranchTarget::Slice {
            disc_val,
            slice: right,
            default_bb,
        },
        SwitchBranchTarget::Slice {
            disc_val,
            slice: left,
            default_bb,
        },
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
    check_ir_budget(ctx.func)?;
    let (in_nodes_tys, shape) = state.snapshot_slots(sg.live_locals);
    let inputs: Vec<NodeId> = in_nodes_tys.iter().map(|&(id, _)| id).collect();
    let mut extra_out_tys: Vec<ElemTy> = in_nodes_tys.iter().map(|&(_, ty)| ty).collect();
    extra_out_tys.resize(extra_out_tys.len() + sg.tracked_stops.len(), ElemTy::Bool);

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
            SwitchBranchTarget::Slice {
                disc_val,
                slice,
                default_bb,
            } => {
                let nested_sg = SwitchGammaCtx {
                    region: br_reg,
                    ..*sg
                };
                lower_balanced_slice(
                    ctx,
                    &nested_sg,
                    disc_val,
                    slice,
                    default_bb,
                    &mut br_state,
                    depth + 1,
                )?
            }
        };
        finish_gamma_branch(
            ctx,
            BranchFinishArgs {
                mir_fn: sg.mir_fn,
                br_reg,
                active_loop: sg.active_loop,
                tracked_stops: sg.tracked_stops,
                shape: &shape,
            },
            &mut br_state,
            &exit,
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
            tracked_stops: sg.tracked_stops,
            res0: res0.unwrap_or(SegmentExit::Returned),
            res1: res1.unwrap_or(SegmentExit::Returned),
        },
        state,
    )
}

struct BranchFinishArgs<'a> {
    mir_fn: &'a MirFn,
    br_reg: RegionId,
    active_loop: Option<usize>,
    tracked_stops: &'a [usize],
    shape: &'a [(usize, MirVal)],
}

fn finish_gamma_branch(
    ctx: &mut MirCtx<'_>,
    args: BranchFinishArgs<'_>,
    br_state: &mut LowerState,
    exit: &SegmentExit,
) -> Result<(), FrontendError> {
    let BranchFinishArgs {
        mir_fn,
        br_reg,
        active_loop,
        tracked_stops,
        shape,
    } = args;
    let stays_loop = match exit {
        SegmentExit::StopReached(s) => Some(*s) == active_loop,
        SegmentExit::LoopBranch { .. } => true,
        SegmentExit::MultiExit { flags } => {
            active_loop.is_some_and(|h| flags.iter().any(|&(s, _)| s == h))
        }
        SegmentExit::Returned => false,
    };
    if stays_loop {
        br_state.commit_pending_iter_steps();
    }
    unify_state_outputs(ctx, mir_fn, br_reg, shape, br_state)?;
    let mut outs = br_state.collect_outputs(shape);
    for &stop_id in tracked_stops {
        let cnode = match exit {
            SegmentExit::StopReached(s) if *s == stop_id => ctx.ci(br_reg, ElemTy::Bool, 1),
            SegmentExit::LoopBranch { stayed } if active_loop == Some(stop_id) => *stayed,
            SegmentExit::MultiExit { flags } => flags
                .iter()
                .find(|&&(s, _)| s == stop_id)
                .map_or_else(|| ctx.ci(br_reg, ElemTy::Bool, 0), |&(_, n)| n),
            _ => ctx.ci(br_reg, ElemTy::Bool, 0),
        };
        outs.push(cnode);
    }
    ctx.func.set_results(br_reg, outs);
    Ok(())
}

fn exit_can_reach(exit: &SegmentExit, stop_id: usize, active_loop: Option<usize>) -> bool {
    match exit {
        SegmentExit::StopReached(s) => *s == stop_id,
        SegmentExit::LoopBranch { .. } => active_loop == Some(stop_id),
        SegmentExit::MultiExit { flags } => flags.iter().any(|&(s, _)| s == stop_id),
        SegmentExit::Returned => false,
    }
}

fn collapse_multi_exit(active_loop: Option<usize>, flags: Vec<(usize, NodeId)>) -> SegmentExit {
    if flags.is_empty() {
        SegmentExit::Returned
    } else if flags.len() == 1 && active_loop == Some(flags[0].0) {
        SegmentExit::LoopBranch { stayed: flags[0].1 }
    } else {
        SegmentExit::MultiExit { flags }
    }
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
        tracked_stops,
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

    if let (SegmentExit::StopReached(s0), SegmentExit::StopReached(s1)) = (&res0, &res1)
        && s0 == s1
    {
        return Ok(SegmentExit::StopReached(*s0));
    }
    let mut flags = Vec::new();
    for (i, &stop_id) in tracked_stops.iter().enumerate() {
        if exit_can_reach(&res0, stop_id, active_loop)
            || exit_can_reach(&res1, stop_id, active_loop)
        {
            flags.push((stop_id, proj_nodes[state_out_len + i]));
        }
    }
    Ok(collapse_multi_exit(active_loop, flags))
}
