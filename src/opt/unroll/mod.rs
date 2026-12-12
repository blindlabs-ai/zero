//! Certified RVSDG branch flattening, boolean `Select` simplification, and
//! constant-trip `Theta` loop unrolling (`DeadBranch`, `PureGammaToSelect`,
//! `SelectBoolIdentity`, `ConstTripThetaUnroll`).

pub(crate) mod clone;
pub mod strip_mine;

pub use strip_mine::strip_mine_function;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AxiomId, CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RewriteStep,
    RewriteTrace, SideCondition,
};

use crate::opt::aegraph::{OptimizedFunction, dce_compact};
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::ir_util::{region_node_domain, remap_op_ids};

use self::clone::{
    clear_region_subtree, clone_op_folded, clone_region_into_parent, eval_const_pure,
    push_inline_node, record_project_substs, resolve_const_bool_or_int, resolve_const_int,
    resolve_len_upper, resolve_subst, resolve_theta_const,
};
/// Internal unroll result carrying `NodeId` provenance maps for trace composition.
pub(crate) struct MappedUnrollResult {
    pub(crate) func: Function,
    pub(crate) trace: RewriteTrace,
    pub(crate) in_to_out_node: BTreeMap<NodeId, NodeId>,
    pub(crate) out_to_in_node: BTreeMap<NodeId, NodeId>,
    pub(crate) changed: bool,
}

/// Flattens constant-predicate `Gamma`s, converts pure two-branch `Gamma`s into
/// `Op::Select`, simplifies boolean `Select` identities, and unrolls certified
/// constant-trip (`4 | 8 | 16 | 32`) `Theta` loops into straight-line IR.
pub fn unroll_function(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<OptimizedFunction, DangerSignal> {
    let mapped = unroll_function_with_map(func, fix)?;
    Ok(OptimizedFunction {
        func: mapped.func,
        trace: mapped.trace,
    })
}

pub(super) fn run_loop_transform_with_map(
    func: &Function,
    prevalidated: bool,
    run_pass: impl FnOnce(
        &mut Function,
        usize,
        &mut RewriteTrace,
        &mut BTreeMap<NodeId, NodeId>,
        &mut BTreeMap<NodeId, NodeId>,
        &mut bool,
    ) -> Result<(), DangerSignal>,
) -> Result<MappedUnrollResult, DangerSignal> {
    if !prevalidated {
        func.validate()?;
    }
    let orig_len = func.nodes.len();
    let mut out = func.clone();
    let mut trace = RewriteTrace::default();
    let mut subst: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let mut replaced_owners: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    let mut changed = false;

    run_pass(
        &mut out,
        orig_len,
        &mut trace,
        &mut subst,
        &mut replaced_owners,
        &mut changed,
    )?;

    if !changed {
        return Ok(MappedUnrollResult {
            func: out,
            trace,
            in_to_out_node: BTreeMap::new(),
            out_to_in_node: BTreeMap::new(),
            changed: false,
        });
    }

    // Apply any top-level substitutions across remaining region results and guards.
    for rid in 0..out.regions.len() {
        for r in &mut out.regions[rid].results {
            *r = resolve_subst(&subst, *r);
        }
        let old_guards = std::mem::take(&mut out.regions[rid].proof_guards);
        for (op_id, guard_id) in old_guards {
            out.regions[rid].proof_guards.insert(
                resolve_subst(&subst, op_id),
                resolve_subst(&subst, guard_id),
            );
        }
    }

    let remap = dce_compact(&mut out, &mut trace);
    let mut in_to_out_node = BTreeMap::new();
    for old_id in 0..orig_len {
        let target = replaced_owners
            .get(&old_id)
            .copied()
            .unwrap_or_else(|| resolve_subst(&subst, old_id));
        if let Some(post_id) = remap.get(target).and_then(|x| *x) {
            in_to_out_node.insert(old_id, post_id);
        }
    }
    let mut out_to_in_node = BTreeMap::new();
    for old_id in 0..orig_len {
        if !subst.contains_key(&old_id)
            && !replaced_owners.contains_key(&old_id)
            && let Some(post_id) = remap.get(old_id).and_then(|x| *x)
        {
            out_to_in_node.insert(post_id, old_id);
        }
    }

    out.validate()?;
    let actually_changed = !trace.steps.is_empty() || out != *func;
    Ok(MappedUnrollResult {
        func: out,
        trace,
        in_to_out_node,
        out_to_in_node,
        changed: actually_changed,
    })
}

pub(crate) fn unroll_function_with_map(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<MappedUnrollResult, DangerSignal> {
    unroll_function_with_map_inner(func, fix, false)
}

pub(crate) fn unroll_function_with_map_prevalidated(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<MappedUnrollResult, DangerSignal> {
    unroll_function_with_map_inner(func, fix, true)
}

fn unroll_function_with_map_inner(
    func: &Function,
    fix: &FunctionFixpoint,
    prevalidated: bool,
) -> Result<MappedUnrollResult, DangerSignal> {
    run_loop_transform_with_map(
        func,
        prevalidated,
        |out, orig_len, trace, subst, replaced_owners, changed| {
            let root = out.root_region;
            let mut ctx = UnrollCtx {
                orig_len,
                fix,
                out,
                trace,
                subst,
                replaced_owners,
                changed,
            };
            unroll_region(&mut ctx, root)
        },
    )
}

struct UnrollCtx<'a> {
    orig_len: usize,
    fix: &'a FunctionFixpoint,
    out: &'a mut Function,
    trace: &'a mut RewriteTrace,
    subst: &'a mut BTreeMap<NodeId, NodeId>,
    replaced_owners: &'a mut BTreeMap<NodeId, NodeId>,
    changed: &'a mut bool,
}

fn unroll_region(ctx: &mut UnrollCtx<'_>, region_id: RegionId) -> Result<(), DangerSignal> {
    let old_nodes = ctx.out.regions[region_id].nodes.clone();
    let mut new_nodes: Vec<NodeId> = Vec::with_capacity(old_nodes.len());

    for &nid in &old_nodes {
        // Apply accumulated outer/earlier substitutions to this node first.
        if !ctx.subst.is_empty() {
            let mut op_copy = ctx.out.nodes[nid].op.clone();
            remap_op_ids(&mut op_copy, &|id| resolve_subst(ctx.subst, id));
            ctx.out.nodes[nid].op = op_copy;
        }

        if let Op::Project { owner, .. } = ctx.out.nodes[nid].op
            && ctx.replaced_owners.contains_key(&owner)
        {
            // Owner was eliminated; `subst` already holds `nid -> output_node`.
            continue;
        }

        // Bottom-up: recursively simplify nested subregions before attempting
        // Gamma/Theta rewrites on the enclosing node.
        enum CfKind {
            Gamma,
            Select,
            Theta,
            Other,
        }
        let kind = match &ctx.out.nodes[nid].op {
            Op::Gamma { .. } => CfKind::Gamma,
            Op::Select { .. } => CfKind::Select,
            Op::Theta { .. } => CfKind::Theta,
            _ => CfKind::Other,
        };
        match kind {
            CfKind::Gamma => {
                let branches = match &ctx.out.nodes[nid].op {
                    Op::Gamma { branches, .. } => branches.clone(),
                    _ => unreachable!(),
                };
                for br in branches {
                    unroll_region(ctx, br)?;
                }
            }
            CfKind::Theta => {
                let body = match ctx.out.nodes[nid].op {
                    Op::Theta { body, .. } => body,
                    _ => unreachable!(),
                };
                unroll_region(ctx, body)?;
            }
            CfKind::Select | CfKind::Other => {}
        }

        if matches!(kind, CfKind::Other) {
            new_nodes.push(nid);
            continue;
        }

        let is_guarded_or_anchor = is_guard_involved(ctx.out, region_id, nid);
        match ctx.out.nodes[nid].op.clone() {
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                if !is_guarded_or_anchor
                    && let Some(const_pred) =
                        resolve_const_bool_or_int(ctx.out, ctx.orig_len, ctx.fix, region_id, pred)
                {
                    let folded = fold_dead_branch_gamma(
                        ctx,
                        region_id,
                        nid,
                        pred,
                        const_pred,
                        &inputs,
                        &branches,
                        &mut new_nodes,
                    )?;
                    if folded {
                        *ctx.changed = true;
                        continue;
                    }
                }

                if !is_guarded_or_anchor
                    && try_fold_pure_gamma_to_select(
                        ctx,
                        region_id,
                        nid,
                        pred,
                        &inputs,
                        &branches,
                        &output_tys,
                        &mut new_nodes,
                    )?
                {
                    *ctx.changed = true;
                    continue;
                }

                new_nodes.push(nid);
            }
            Op::Select { cond, t_val, f_val } => {
                if !is_guarded_or_anchor
                    && let Some(rep) = try_select_bool_identity(
                        ctx.out,
                        ctx.orig_len,
                        ctx.fix,
                        region_id,
                        ctx.out.nodes[nid].ty,
                        cond,
                        t_val,
                        f_val,
                        &mut new_nodes,
                    )
                {
                    ctx.subst.insert(nid, rep);
                    ctx.replaced_owners.insert(nid, rep);
                    ctx.trace.steps.push(RewriteStep {
                        region: region_id,
                        before_node: nid,
                        after_node: rep,
                        axiom: AxiomId::SelectBoolIdentity,
                        side_conditions: Vec::new(),
                    });
                    *ctx.changed = true;
                    continue;
                }
                new_nodes.push(nid);
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                if !is_guarded_or_anchor
                    && try_unroll_const_trip_theta(
                        ctx,
                        region_id,
                        nid,
                        &inputs,
                        body,
                        &output_tys,
                        &mut new_nodes,
                    )?
                {
                    *ctx.changed = true;
                    continue;
                }
                new_nodes.push(nid);
            }
            _ => {
                new_nodes.push(nid);
            }
        }
    }

    if new_nodes.len() != old_nodes.len() || new_nodes != old_nodes {
        ctx.out.regions[region_id].nodes = new_nodes;
    }
    if !ctx.subst.is_empty() {
        for r in &mut ctx.out.regions[region_id].results {
            *r = resolve_subst(ctx.subst, *r);
        }
        if !ctx.out.regions[region_id].proof_guards.is_empty() {
            let old_guards = std::mem::take(&mut ctx.out.regions[region_id].proof_guards);
            for (op_id, guard_id) in old_guards {
                ctx.out.regions[region_id].proof_guards.insert(
                    resolve_subst(ctx.subst, op_id),
                    resolve_subst(ctx.subst, guard_id),
                );
            }
        }
    }
    Ok(())
}

fn is_guard_involved(func: &Function, region_id: RegionId, nid: NodeId) -> bool {
    let reg = &func.regions[region_id];
    if reg.proof_guards.contains_key(&nid) || reg.proof_guards.values().any(|&g| g == nid) {
        return true;
    }
    false
}

fn fold_dead_branch_gamma(
    ctx: &mut UnrollCtx<'_>,
    region_id: RegionId,
    gamma_id: NodeId,
    pred: NodeId,
    const_pred: i128,
    inputs: &[NodeId],
    branches: &[RegionId],
    new_nodes: &mut Vec<NodeId>,
) -> Result<bool, DangerSignal> {
    if branches.is_empty() {
        return Ok(false);
    }
    let b_idx = if branches.len() == 2 {
        usize::from(const_pred != 0)
    } else if const_pred <= 0 {
        0
    } else {
        usize::try_from(const_pred)
            .unwrap_or(branches.len() - 1)
            .min(branches.len() - 1)
    };
    let target_br = branches[b_idx];
    let outputs = clone_region_into_parent(ctx.out, target_br, region_id, inputs, new_nodes)?;

    let mut proj_map = BTreeMap::new();
    for (idx, &out_id) in outputs.iter().enumerate() {
        proj_map.insert(idx, out_id);
    }
    record_project_substs(ctx.out, region_id, gamma_id, &proj_map, ctx.subst);

    if let Some(&first_out) = outputs.first() {
        ctx.replaced_owners.insert(gamma_id, first_out);
        ctx.trace.steps.push(RewriteStep {
            region: region_id,
            before_node: gamma_id,
            after_node: first_out,
            axiom: AxiomId::DeadBranch,
            side_conditions: vec![SideCondition::BranchPredConst {
                pred,
                val: const_pred != 0,
            }],
        });
    } else {
        ctx.replaced_owners.insert(gamma_id, gamma_id);
    }

    for &br in branches {
        clear_region_subtree(ctx.out, br);
    }
    Ok(true)
}

fn try_fold_pure_gamma_to_select(
    ctx: &mut UnrollCtx<'_>,
    region_id: RegionId,
    gamma_id: NodeId,
    pred: NodeId,
    inputs: &[NodeId],
    branches: &[RegionId],
    output_tys: &[ElemTy],
    new_nodes: &mut Vec<NodeId>,
) -> Result<bool, DangerSignal> {
    if branches.len() != 2 || output_tys.is_empty() {
        return Ok(false);
    }
    let pred_node = &ctx.out.nodes[pred];
    let pred_dom = region_node_domain(
        ctx.out,
        ctx.orig_len,
        ctx.fix,
        region_id,
        pred,
        pred_node.ty,
    );
    if pred_node.ty != ElemTy::Bool && !pred_dom.is_nonneg() {
        return Ok(false);
    }
    if !is_pure_region_recursive(ctx.out, branches[0], 0)
        || !is_pure_region_recursive(ctx.out, branches[1], 0)
    {
        return Ok(false);
    }

    // Check `MemToken` pass-through compatibility before cloning either branch.
    for (out_idx, ty) in output_tys.iter().enumerate() {
        if !ty.is_mem_token() {
            continue;
        }
        let mut resolved_mems = [None, None];
        for (b_slot, &br) in branches.iter().enumerate() {
            let Some(&res_id) = ctx.out.regions[br].results.get(out_idx) else {
                return Ok(false);
            };
            match ctx.out.nodes[res_id].op {
                Op::RegionArg { region, index } if region == br => {
                    resolved_mems[b_slot] = inputs.get(index).copied();
                }
                Op::MemInit => {
                    resolved_mems[b_slot] = Some(res_id);
                }
                _ => return Ok(false),
            }
        }
        if resolved_mems[0].is_none() || resolved_mems[0] != resolved_mems[1] {
            // Different MemInit tokens across branches still pass through if both are MemInit,
            // otherwise cannot be merged into Select.
            let both_mem_init = branches.iter().all(|&br| {
                let r = ctx.out.regions[br].results[out_idx];
                matches!(ctx.out.nodes[r].op, Op::MemInit)
            });
            if !both_mem_init {
                return Ok(false);
            }
        }
    }

    let br0_outs = clone_region_into_parent(ctx.out, branches[0], region_id, inputs, new_nodes)?;
    let br1_outs = clone_region_into_parent(ctx.out, branches[1], region_id, inputs, new_nodes)?;

    let cond_node = if ctx.out.nodes[pred].ty == ElemTy::Bool {
        pred
    } else {
        let zero = push_inline_node(
            ctx.out,
            region_id,
            ctx.out.nodes[pred].ty,
            Op::ConstInt(0),
            new_nodes,
        );
        push_inline_node(
            ctx.out,
            region_id,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Ne, pred, zero),
            new_nodes,
        )
    };

    let mut proj_map = BTreeMap::new();
    let mut after_rep: Option<NodeId> = None;
    for (idx, &ty) in output_tys.iter().enumerate() {
        let f_val = br0_outs[idx];
        let t_val = br1_outs[idx];
        let out_node = if ty.is_mem_token() || f_val == t_val {
            f_val
        } else {
            // Apply SelectBoolIdentity eagerly when both arms are constant {0, 1}.
            if let Some(folded) = try_select_bool_identity(
                ctx.out,
                ctx.orig_len,
                ctx.fix,
                region_id,
                ty,
                cond_node,
                t_val,
                f_val,
                new_nodes,
            ) {
                folded
            } else {
                push_inline_node(
                    ctx.out,
                    region_id,
                    ty,
                    Op::Select {
                        cond: cond_node,
                        t_val,
                        f_val,
                    },
                    new_nodes,
                )
            }
        };
        proj_map.insert(idx, out_node);
        if after_rep.is_none() && is_pure_non_cf(&ctx.out.nodes[out_node].op) {
            after_rep = Some(out_node);
        } else if is_pure_non_cf(&ctx.out.nodes[out_node].op)
            && matches!(ctx.out.nodes[out_node].op, Op::Select { .. } | Op::Cmp(..))
        {
            after_rep = Some(out_node);
        }
    }

    let Some(rep) = after_rep else {
        return Ok(false);
    };

    record_project_substs(ctx.out, region_id, gamma_id, &proj_map, ctx.subst);
    ctx.replaced_owners.insert(gamma_id, rep);
    ctx.trace.steps.push(RewriteStep {
        region: region_id,
        before_node: gamma_id,
        after_node: rep,
        axiom: AxiomId::PureGammaToSelect,
        side_conditions: Vec::new(),
    });

    for &br in branches {
        clear_region_subtree(ctx.out, br);
    }
    Ok(true)
}

fn is_pure_non_cf(op: &Op) -> bool {
    op.is_pure()
        && !matches!(
            op,
            Op::Gamma { .. }
                | Op::Theta { .. }
                | Op::BoundsCheck { .. }
                | Op::Div(..)
                | Op::Rem(..)
        )
}

fn is_pure_region_recursive(func: &Function, region_id: RegionId, depth: usize) -> bool {
    if depth >= 32 {
        return false;
    }
    let reg = &func.regions[region_id];
    if !reg.proof_guards.is_empty() {
        return false;
    }
    for &nid in &reg.nodes {
        let node = &func.nodes[nid];
        match &node.op {
            Op::Gamma { branches, .. } => {
                if branches.len() != 2 {
                    return false;
                }
                if !branches
                    .iter()
                    .all(|&br| is_pure_region_recursive(func, br, depth + 1))
                {
                    return false;
                }
            }
            Op::Theta { .. }
            | Op::Store { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::Load { .. }
            | Op::BoundsCheck { .. }
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. }
            | Op::Div(..)
            | Op::Rem(..) => return false,
            _ => {
                if !node.op.is_pure() {
                    return false;
                }
            }
        }
    }
    true
}

fn try_select_bool_identity(
    out: &mut Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    region_id: RegionId,
    ty: ElemTy,
    cond: NodeId,
    t_val: NodeId,
    f_val: NodeId,
    new_nodes: &mut Vec<NodeId>,
) -> Option<NodeId> {
    if !is_bool_expr(out, orig_len, fix, region_id, cond) {
        return None;
    }
    let t_const = resolve_const_int(out, orig_len, fix, region_id, t_val)?;
    let f_const = resolve_const_int(out, orig_len, fix, region_id, f_val)?;
    let negated = match (t_const, f_const) {
        (1, 0) => false,
        (0, 1) => true,
        _ => return None,
    };

    let bool_node = if let Some((k, a, b)) = unwrap_cmp_operands(out, cond) {
        let new_k = if negated { k.negate() } else { k };
        if !negated
            && matches!(out.nodes[cond].op, Op::Cmp(..))
            && out.nodes[cond].ty == ElemTy::Bool
        {
            cond
        } else {
            push_inline_node(
                out,
                region_id,
                ElemTy::Bool,
                Op::Cmp(new_k, a, b),
                new_nodes,
            )
        }
    } else if !negated {
        cond
    } else {
        let cond_ty = out.nodes[cond].ty;
        let zero = push_inline_node(out, region_id, cond_ty, Op::ConstInt(0), new_nodes);
        push_inline_node(
            out,
            region_id,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Eq, cond, zero),
            new_nodes,
        )
    };

    let from_ty = out.nodes[bool_node].ty;
    if from_ty == ty {
        Some(bool_node)
    } else {
        Some(push_inline_node(
            out,
            region_id,
            ty,
            Op::Cast {
                val: bool_node,
                to: ty,
                signed: !ty.is_unsigned(),
            },
            new_nodes,
        ))
    }
}

fn unwrap_cmp_operands(func: &Function, mut nid: NodeId) -> Option<(CmpKind, NodeId, NodeId)> {
    let mut hops = 0usize;
    while let Op::Cast { val, .. } = func.nodes.get(nid)?.op {
        if hops >= 16 {
            return None;
        }
        nid = val;
        hops += 1;
    }
    match func.nodes.get(nid)?.op {
        Op::Cmp(k, a, b) => Some((k, a, b)),
        _ => None,
    }
}

fn is_bool_expr(
    func: &Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    region_id: RegionId,
    nid: NodeId,
) -> bool {
    crate::ir::util::is_bool_expr_with_domain(func, nid, |ty| {
        region_node_domain(func, orig_len, fix, region_id, nid, ty)
    })
}

const MAX_CONST_UNROLL_EXPANDED_NODES: usize = 512;
const SIMD_YIELD_MIN_TRIP_COUNT: i128 = 16;

/// Returns `true` when `next_acc` updates `tb_acc` via a pure algebraic fold step.
fn is_pure_fold_update(func: &Function, body: RegionId, tb_acc: NodeId, next_acc: NodeId) -> bool {
    let mut stack = vec![next_acc];
    let mut visited = BTreeSet::new();
    let mut saw_acc_op = false;
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let Some(node) = func.nodes.get(nid) else {
            return false;
        };
        if node.region != body || nid == tb_acc {
            continue;
        }
        match &node.op {
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b) => {
                if *a == tb_acc || *b == tb_acc {
                    saw_acc_op = true;
                }
                stack.push(*a);
                stack.push(*b);
            }
            Op::Select { cond, t_val, f_val } => {
                if *t_val == tb_acc || *f_val == tb_acc {
                    saw_acc_op = true;
                }
                stack.push(*cond);
                stack.push(*t_val);
                stack.push(*f_val);
            }
            Op::Cast { val, to, .. } if to.is_int() => stack.push(*val),
            Op::Cmp(_, a, b) | Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            Op::Neg(a)
            | Op::BitNot(a)
            | Op::Abs(a)
            | Op::Popcnt(a)
            | Op::Tzcnt(a)
            | Op::Lzcnt(a) => {
                stack.push(*a);
            }
            Op::Load { .. } | Op::ConstInt(_) | Op::RegionArg { .. } | Op::BoundsCheck { .. } => {}
            _ => return false,
        }
    }
    saw_acc_op
}

/// Returns `true` if `body` is a pure unit-stride Map or Fold loop eligible for SIMD lowering.
fn is_pure_unit_stride_map_or_fold(
    func: &Function,
    body: RegionId,
    inputs: &[NodeId],
    iv_slot: usize,
) -> bool {
    let breg = &func.regions[body];
    let tb_i = breg.arguments[iv_slot];
    let mut has_mem_access = false;
    let mut read_bufs = BTreeSet::new();
    let mut write_bufs = BTreeSet::new();

    for &nid in &breg.nodes {
        match &func.nodes[nid].op {
            Op::HostEffect { .. }
            | Op::Gamma { .. }
            | Op::Theta { .. }
            | Op::Div(..)
            | Op::Rem(..)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::CheckGen { .. }
            | Op::SafetyAssert { .. } => return false,
            Op::Load { buf, idx, .. } => {
                if crate::monoid::unwrap_idx_and_cast(func, *idx) != tb_i {
                    return false;
                }
                let Some(decl) = func.bufs.get(usize::from(*buf)) else {
                    return false;
                };
                if !decl.elem_ty.is_int() {
                    return false;
                }
                has_mem_access = true;
                read_bufs.insert(*buf);
            }
            Op::Store { buf, idx, .. } => {
                if crate::monoid::unwrap_idx_and_cast(func, *idx) != tb_i {
                    return false;
                }
                let Some(decl) = func.bufs.get(usize::from(*buf)) else {
                    return false;
                };
                if !decl.elem_ty.is_int() || decl.access != crate::ir::BufAccess::MutNoAlias {
                    return false;
                }
                has_mem_access = true;
                write_bufs.insert(*buf);
            }
            _ => {}
        }
    }
    if !has_mem_access {
        return false;
    }
    if !write_bufs.is_empty() {
        let write_groups: BTreeSet<u16> = write_bufs
            .iter()
            .map(|&wb| func.bufs[usize::from(wb)].alias_group)
            .collect();
        for &rb in &read_bufs {
            let decl = &func.bufs[usize::from(rb)];
            let ro = matches!(
                decl.access,
                crate::ir::BufAccess::ReadOnly | crate::ir::BufAccess::LookupTable(_)
            );
            let ok_mut = decl.access == crate::ir::BufAccess::MutNoAlias
                && (write_bufs.contains(&rb) || !write_groups.contains(&decl.alias_group));
            if !ro && !ok_mut {
                return false;
            }
        }
    }

    let mut non_iv_mut_slots = 0usize;
    for slot in 0..inputs.len() {
        if slot == iv_slot {
            continue;
        }
        let arg = breg.arguments[slot];
        if func.nodes[arg].ty.is_mem_token() {
            continue;
        }
        if breg.results[slot + 1] != arg {
            non_iv_mut_slots += 1;
            let next_acc = breg.results[slot + 1];
            if !is_pure_fold_update(func, body, arg, next_acc) {
                return false;
            }
        }
    }
    if !write_bufs.is_empty() {
        non_iv_mut_slots <= 1
    } else {
        matches!(non_iv_mut_slots, 1 | 2)
    }
}

/// Structural Class I vs Class II partition: yields `K >= 16` vectorizable
/// `Op::Theta` loops to `VecAlgebra` / `MonoidAvx2` / `ThetaSimdLoop` while
/// allowing `K <= 8` straight-line SIMD-lane kernels (`zcc_paeth_pred8`, etc.)
/// to unroll cleanly into `T = 0` DAGs.
fn should_yield_to_simd_vectorizer(
    func: &Function,
    theta_id: NodeId,
    body: RegionId,
    inputs: &[NodeId],
    iv_slot: usize,
    trip_count: i128,
) -> bool {
    if trip_count < SIMD_YIELD_MIN_TRIP_COUNT {
        return false;
    }
    crate::monoid::classify_vec_algebra_raw(func, None, false)
        .is_ok_and(|p| p.loc.theta_node == theta_id)
        || crate::monoid::classify_monoid_theta_raw(func, None)
            .is_some_and(|p| p.loc.theta_node == theta_id)
        || is_pure_unit_stride_map_or_fold(func, body, inputs, iv_slot)
}

fn try_unroll_const_trip_theta(
    ctx: &mut UnrollCtx<'_>,
    region_id: RegionId,
    theta_id: NodeId,
    inputs: &[NodeId],
    body: RegionId,
    _output_tys: &[ElemTy],
    new_nodes: &mut Vec<NodeId>,
) -> Result<bool, DangerSignal> {
    if contains_nested_theta(ctx.out, body, 0) {
        return Ok(false);
    }
    let body_reg = &ctx.out.regions[body];
    if inputs.len() != body_reg.arguments.len() || body_reg.results.len() != 1 + inputs.len() {
        return Ok(false);
    }
    let cont_pred = body_reg.results[0];
    let back_results = &body_reg.results[1..];
    let Op::Cmp(cmp_kind, next_iv, limit_node) = ctx.out.nodes[cont_pred].op else {
        return Ok(false);
    };
    if !matches!(cmp_kind, CmpKind::Lt | CmpKind::Ult) {
        return Ok(false);
    }
    let Some(trip_count) =
        resolve_theta_const(ctx.out, ctx.orig_len, ctx.fix, body, inputs, limit_node)
    else {
        return Ok(false);
    };
    if !matches!(trip_count, 4 | 8 | 16 | 32) {
        return Ok(false);
    }

    let Op::Add(lhs, rhs) = ctx.out.nodes[next_iv].op else {
        return Ok(false);
    };
    let iv_slot = match (&ctx.out.nodes[lhs].op, &ctx.out.nodes[rhs].op) {
        (Op::RegionArg { region, index }, _)
            if *region == body
                && resolve_theta_const(ctx.out, ctx.orig_len, ctx.fix, body, inputs, rhs)
                    == Some(1) =>
        {
            *index
        }
        (_, Op::RegionArg { region, index })
            if *region == body
                && resolve_theta_const(ctx.out, ctx.orig_len, ctx.fix, body, inputs, lhs)
                    == Some(1) =>
        {
            *index
        }
        _ => return Ok(false),
    };
    if back_results.get(iv_slot) != Some(&next_iv) {
        return Ok(false);
    }
    if resolve_const_int(ctx.out, ctx.orig_len, ctx.fix, region_id, inputs[iv_slot]) != Some(0) {
        return Ok(false);
    }
    if should_yield_to_simd_vectorizer(ctx.out, theta_id, body, inputs, iv_slot, trip_count) {
        return Ok(false);
    }
    if ctx.out.regions[body]
        .nodes
        .len()
        .saturating_mul(trip_count as usize)
        > MAX_CONST_UNROLL_EXPANDED_NODES
    {
        return Ok(false);
    }

    // Clone loop body `trip_count` times into `region_id`.
    let body_nodes = body_reg.nodes.clone();
    let body_args = body_reg.arguments.clone();
    let body_results = body_reg.results.clone();
    let body_guards = body_reg.proof_guards.clone();

    let mut state: Vec<NodeId> = inputs.to_vec();
    let mut last_store: Option<NodeId> = None;
    let mut last_emitted: Option<NodeId> = None;

    for _iter in 0..trip_count {
        let mut iter_map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        let mut unwrapped_guards: BTreeSet<NodeId> = BTreeSet::new();
        for (slot, &arg_id) in body_args.iter().enumerate() {
            iter_map.insert(arg_id, state[slot]);
        }

        for &bnid in &body_nodes {
            let bnode = ctx.out.nodes[bnid].clone();
            let map_op = |id: NodeId| {
                iter_map
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| resolve_subst(ctx.subst, id))
            };

            match &bnode.op {
                Op::BoundsCheck { idx, len } => {
                    let m_idx = map_op(*idx);
                    let m_len = map_op(*len);
                    if let (Some(c), Some(l)) = (
                        eval_const_pure(ctx.out, m_idx),
                        resolve_len_upper(ctx.out, m_len),
                    ) && c >= 0
                        && c < l
                    {
                        iter_map.insert(bnid, m_idx);
                        unwrapped_guards.insert(bnid);
                        continue;
                    }
                    let new_id = push_inline_node(
                        ctx.out,
                        region_id,
                        bnode.ty,
                        Op::BoundsCheck {
                            idx: m_idx,
                            len: m_len,
                        },
                        new_nodes,
                    );
                    iter_map.insert(bnid, new_id);
                    last_emitted = Some(new_id);
                }
                Op::SafetyAssert { mem, cond, kind } => {
                    let m_mem = map_op(*mem);
                    let m_cond = map_op(*cond);
                    if let Some(v) = eval_const_pure(ctx.out, m_cond)
                        && v != 0
                    {
                        iter_map.insert(bnid, m_mem);
                        unwrapped_guards.insert(bnid);
                        continue;
                    }
                    let new_id = push_inline_node(
                        ctx.out,
                        region_id,
                        bnode.ty,
                        Op::SafetyAssert {
                            mem: m_mem,
                            cond: m_cond,
                            kind: *kind,
                        },
                        new_nodes,
                    );
                    iter_map.insert(bnid, new_id);
                    last_emitted = Some(new_id);
                }
                _ => {
                    let new_id = clone_op_folded(ctx.out, region_id, &bnode, &map_op, new_nodes)?;
                    if matches!(ctx.out.nodes[new_id].op, Op::Store { .. }) {
                        last_store = Some(new_id);
                    }
                    iter_map.insert(bnid, new_id);
                    last_emitted = Some(new_id);
                }
            }
        }

        for (&op_id, &guard_id) in &body_guards {
            if unwrapped_guards.contains(&guard_id) || unwrapped_guards.contains(&op_id) {
                continue;
            }
            let new_op = iter_map
                .get(&op_id)
                .copied()
                .unwrap_or_else(|| resolve_subst(ctx.subst, op_id));
            let new_guard = iter_map
                .get(&guard_id)
                .copied()
                .unwrap_or_else(|| resolve_subst(ctx.subst, guard_id));
            if ctx.out.guard_dominates(region_id, new_guard, new_op) {
                ctx.out.bind_proof_guard(region_id, new_op, new_guard);
            }
        }

        for slot in 0..state.len() {
            let back_id = body_results[1 + slot];
            state[slot] = iter_map
                .get(&back_id)
                .copied()
                .unwrap_or_else(|| resolve_subst(ctx.subst, back_id));
        }
    }

    let mut proj_map = BTreeMap::new();
    for (slot, &out_id) in state.iter().enumerate() {
        proj_map.insert(slot, out_id);
    }
    record_project_substs(ctx.out, region_id, theta_id, &proj_map, ctx.subst);

    let after_node = last_store
        .or(last_emitted)
        .or_else(|| {
            state
                .iter()
                .copied()
                .find(|&id| !matches!(ctx.out.nodes[id].op, Op::Theta { .. }))
        })
        .unwrap_or(theta_id);
    ctx.replaced_owners.insert(theta_id, after_node);
    ctx.trace.steps.push(RewriteStep {
        region: region_id,
        before_node: theta_id,
        after_node,
        axiom: AxiomId::ConstTripThetaUnroll,
        side_conditions: vec![SideCondition::ConstTripCount {
            trip_count: trip_count as u16,
        }],
    });

    clear_region_subtree(ctx.out, body);
    Ok(true)
}

pub(crate) fn contains_nested_theta(func: &Function, region_id: RegionId, depth: usize) -> bool {
    depth >= 32
        || func.regions[region_id]
            .nodes
            .iter()
            .any(|&nid| match &func.nodes[nid].op {
                Op::Theta { .. } => true,
                Op::Gamma { branches, .. } => branches
                    .iter()
                    .any(|&br| contains_nested_theta(func, br, depth + 1)),
                _ => false,
            })
}
