//! Counted-loop `Theta` / strip-mined `Gamma` structural detection and body DAG collector.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::super::monoid_avx2::cold_host::region_has_host_effect;
use super::super::patterns::SelectedClass;
use super::cold_prefix::is_outer_non_loop_gamma;
use super::offset_plan::{
    ShiftedBufSpec, SimdOuterCtx, check_shifted_alias_safety, cold_chain_mem_ok,
    extract_shifted_map_stores, is_pred_dag_allowed, match_iv_and_locksteps, peel_bailout_chain,
};
pub(super) use super::plan::empty_guard_matches_fn;
use super::plan::{
    ShiftedDagCtx, collect_load_byte_offsets, collect_theta_body_dag_ext, const_int_val,
    is_empty_guard_candidate, map_load_access_ok, match_empty_skip_gamma,
};
use super::{
    BailoutSpec, CountedLoopChain, CountedLoopSpec, InvariantRef, LoopKind, OuterContext,
    ThetaDagCollectCtx,
};

struct RootRange {
    root_owner: NodeId,
    pre_end: usize,
    post_start: usize,
}

pub(in crate::asm::isle) struct OuterGammaMatch {
    pub(in crate::asm::isle) outer_gamma: NodeId,
    pub(in crate::asm::isle) loop_br: RegionId,
    pub(in crate::asm::isle) empty_val: Option<i64>,
    pub(in crate::asm::isle) expect_pos_on_true: bool,
    pub(in crate::asm::isle) pred: NodeId,
    pub(in crate::asm::isle) bailout: Option<BailoutSpec>,
}

pub(in crate::asm::isle) fn node_range_in_region(
    func: &Function,
    reg_id: RegionId,
    first: NodeId,
    last: NodeId,
) -> Option<(usize, usize)> {
    let nodes = &func.regions[reg_id].nodes;
    let p0 = nodes.iter().position(|&n| n == first)?;
    let p1 = nodes.iter().position(|&n| n == last)?;
    Some((p0, p1 + 1))
}

fn root_range_in_region(
    func: &Function,
    reg_id: RegionId,
    first: NodeId,
    last: NodeId,
) -> Option<RootRange> {
    let (pre_end, post_start) = node_range_in_region(func, reg_id, first, last)?;
    Some(RootRange {
        root_owner: last,
        pre_end,
        post_start,
    })
}

pub(in crate::asm::isle) fn is_discharged_safety_assert(func: &Function, op: &Op) -> bool {
    matches!(op, Op::SafetyAssert { cond, .. } if const_int_val(func, *cond) == Some(1))
}

fn make_root_ctx(loop_region: RegionId) -> SimdOuterCtx {
    SimdOuterCtx::from_base(OuterContext {
        loop_region,
        gamma_inputs: Vec::new(),
        gamma_args: Vec::new(),
        bail_gamma_inputs: None,
        bail_gamma_args: None,
        vec_gamma_inputs: None,
        vec_gamma_args: None,
    })
}

pub(in crate::asm::isle) fn detect_counted_loop_chain(func: &Function) -> Option<CountedLoopChain> {
    let root = &func.regions[func.root_region];
    let non_mem_rets = root
        .results
        .iter()
        .filter(|&&r| !func.nodes[r].ty.is_mem_token())
        .count();
    if non_mem_rets > 1 {
        return None;
    }

    if let Some((bailouts, inner_reg)) = peel_bailout_chain(func, &is_outer_non_loop_gamma) {
        let mut ctx = SimdOuterCtx::from_bailouts(func, inner_reg, &bailouts);
        let specs = match_loop_chain_in_region(func, inner_reg, &mut ctx, None, None, true)?;
        if !cold_chain_mem_ok(func, inner_reg, &bailouts, &specs) {
            return None;
        }
        return Some(CountedLoopChain {
            loop_region: inner_reg,
            bailouts,
            specs,
        });
    }

    if let Some(outer) = find_outer_loop_gamma(func, root) {
        let Op::Gamma { inputs, .. } = &func.nodes[outer.outer_gamma].op else {
            return None;
        };
        if !root_only_allowed_ops(func, root.id, &[outer.outer_gamma]) {
            return None;
        }
        let br_reg = &func.regions[outer.loop_br];
        let mut ctx = SimdOuterCtx::from_base(OuterContext {
            loop_region: br_reg.id,
            gamma_inputs: inputs.clone(),
            gamma_args: br_reg.arguments.clone(),
            bail_gamma_inputs: None,
            bail_gamma_args: None,
            vec_gamma_inputs: None,
            vec_gamma_args: None,
        });
        let pred_ctx = make_root_ctx(func.root_region);
        let range = root_range_in_region(func, root.id, outer.outer_gamma, outer.outer_gamma)?;
        let specs = match_loop_chain_in_region(
            func,
            br_reg.id,
            &mut ctx,
            outer.empty_val,
            Some(range),
            false,
        )?;
        if specs.len() != 1
            || !super::empty_guard_matches_compound(
                func,
                outer.pred,
                outer.expect_pos_on_true,
                &specs[0],
                &pred_ctx,
            )
            || !cold_chain_mem_ok(func, func.root_region, &[], &specs)
        {
            return None;
        }
        return Some(CountedLoopChain {
            loop_region: func.root_region,
            bailouts: Vec::new(),
            specs,
        });
    }

    if !root_only_allowed_ops(func, root.id, &[]) {
        return None;
    }
    let mut ctx = make_root_ctx(root.id);
    let specs = match_loop_chain_in_region(func, root.id, &mut ctx, None, None, false)?;
    if !cold_chain_mem_ok(func, root.id, &[], &specs) {
        return None;
    }
    Some(CountedLoopChain {
        loop_region: root.id,
        bailouts: Vec::new(),
        specs,
    })
}

pub(super) fn root_only_allowed_ops(
    func: &Function,
    root_id: RegionId,
    allowed_gammas: &[NodeId],
) -> bool {
    let root = &func.regions[root_id];
    for &nid in &root.nodes {
        match func.nodes[nid].op {
            Op::SafetyAssert { .. } => {
                if !is_discharged_safety_assert(func, &func.nodes[nid].op) {
                    return false;
                }
            }
            Op::Div(..) | Op::Rem(..) => {
                return false;
            }
            Op::Gamma { .. } if !allowed_gammas.contains(&nid) => {
                if !allowed_gammas.is_empty() && !is_outer_non_loop_gamma(func, nid) {
                    return false;
                }
            }
            Op::Theta { .. } if !allowed_gammas.is_empty() => return false,
            _ => {}
        }
    }
    true
}

pub(super) fn empty_branch_const_val(
    func: &Function,
    empty_br: RegionId,
) -> Option<(Option<i64>, bool)> {
    let empty_reg = &func.regions[empty_br];
    if empty_reg.nodes.iter().any(|&n| {
        matches!(
            func.nodes[n].op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Store { .. } | Op::Div(..) | Op::Rem(..)
        ) || (matches!(func.nodes[n].op, Op::SafetyAssert { .. })
            && !is_discharged_safety_assert(func, &func.nodes[n].op))
    }) {
        return None;
    }
    if is_passthrough_branch(func, empty_br)
        || empty_reg
            .results
            .iter()
            .all(|&r| func.nodes[r].ty.is_mem_token() && empty_reg.arguments.contains(&r))
    {
        return Some((None, true));
    }
    let mut empty_val = None;
    for &er in &empty_reg.results {
        if func.nodes[er].ty.is_mem_token() {
            continue;
        }
        let c = match func.nodes[er].op {
            Op::ConstInt(c) => c,
            Op::ConstF32(b) => i64::from(b),
            Op::ConstF64(b) => b as i64,
            _ => return None,
        };
        if empty_val.is_some() {
            return None;
        }
        empty_val = Some(c);
    }
    Some((empty_val, false))
}

pub(in crate::asm::isle) fn find_outer_loop_gamma(
    func: &Function,
    root: &crate::ir::Region,
) -> Option<OuterGammaMatch> {
    let mut loop_gammas = Vec::new();
    for &nid in &root.nodes {
        if let Op::Gamma { branches, .. } = &func.nodes[nid].op {
            if branches.len() == 2
                && (region_contains_theta(func, branches[0])
                    ^ region_contains_theta(func, branches[1]))
            {
                loop_gammas.push(nid);
            } else if !is_outer_non_loop_gamma(func, nid) {
                return None;
            }
        }
    }
    if loop_gammas.len() != 1 {
        return None;
    }
    let gamma_node = loop_gammas[0];
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes[gamma_node].op
    else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }
    let br0 = branches[0];
    let br1 = branches[1];
    let br0_has_theta = region_contains_theta(func, br0);
    let br1_has_theta = region_contains_theta(func, br1);
    let (empty_br, loop_br, expect_pos_on_true) = match (br0_has_theta, br1_has_theta) {
        (false, true) => (br0, br1, true),
        (true, false) => (br1, br0, false),
        _ => return None,
    };

    let is_bailout = region_any_op(
        func,
        empty_br,
        &|op| matches!(op, Op::HostEffect { op_tag, .. } if *op_tag == crate::opt::GUARDED_BAILOUT_HOST_TAG),
    );
    if is_bailout {
        let empty_reg = &func.regions[empty_br];
        if empty_reg.nodes.iter().any(|&n| {
            matches!(
                func.nodes[n].op,
                Op::Gamma { .. } | Op::Theta { .. } | Op::Store { .. } | Op::Div(..) | Op::Rem(..)
            ) || (matches!(func.nodes[n].op, Op::SafetyAssert { .. })
                && !is_discharged_safety_assert(func, &func.nodes[n].op))
        }) || func.nodes[*pred].region != func.root_region
            || !is_pred_dag_allowed(func, *pred, &[func.root_region], func.root_region, 0)
        {
            return None;
        }
        let (root_pre_end, root_post_start) =
            node_range_in_region(func, func.root_region, gamma_node, gamma_node)?;
        return Some(OuterGammaMatch {
            outer_gamma: gamma_node,
            loop_br,
            empty_val: None,
            expect_pos_on_true,
            pred: *pred,
            bailout: Some(BailoutSpec {
                outer_gamma: gamma_node,
                pred: *pred,
                br_fail: empty_br,
                br_ok: loop_br,
                gamma_inputs: inputs.clone(),
                bail_on_false: expect_pos_on_true,
                root_pre_end,
                root_post_start,
            }),
        });
    }

    if region_has_host_effect(func, empty_br)
        || !is_empty_guard_candidate(func, *pred, expect_pos_on_true)
    {
        return None;
    }
    let (empty_val, _) = empty_branch_const_val(func, empty_br)?;
    Some(OuterGammaMatch {
        outer_gamma: gamma_node,
        loop_br,
        empty_val,
        expect_pos_on_true,
        pred: *pred,
        bailout: None,
    })
}

pub(crate) fn region_any_op(func: &Function, rid: RegionId, pred: &impl Fn(&Op) -> bool) -> bool {
    region_any_op_rec(func, rid, pred, 0)
}

fn region_any_op_rec(
    func: &Function,
    rid: RegionId,
    pred: &impl Fn(&Op) -> bool,
    depth: usize,
) -> bool {
    if depth >= 32 {
        return false;
    }
    for &nid in &func.regions[rid].nodes {
        let op = &func.nodes[nid].op;
        if pred(op) {
            return true;
        }
        if let Op::Gamma { branches, .. } = op
            && branches
                .iter()
                .any(|&b| region_any_op_rec(func, b, pred, depth + 1))
        {
            return true;
        }
    }
    false
}

pub(crate) fn region_contains_theta(func: &Function, rid: RegionId) -> bool {
    region_any_op(func, rid, &|op| matches!(op, Op::Theta { .. }))
}

fn match_loop_chain_in_region(
    func: &Function,
    region_id: RegionId,
    ctx: &mut SimdOuterCtx,
    outer_empty_val: Option<i64>,
    outer_range: Option<RootRange>,
    is_bailout: bool,
) -> Option<Vec<CountedLoopSpec>> {
    let region = &func.regions[region_id];
    if !is_bailout
        && region_id != func.root_region
        && region.nodes.iter().any(|&nid| {
            matches!(
                func.nodes[nid].op,
                Op::HostEffect { .. }
                    | Op::Store { .. }
                    | Op::Alloc { .. }
                    | Op::Free { .. }
                    | Op::Init { .. }
            )
        })
    {
        return None;
    }
    if region.nodes.iter().any(|&nid| {
        matches!(func.nodes[nid].op, Op::Div(..) | Op::Rem(..))
            || (matches!(func.nodes[nid].op, Op::SafetyAssert { .. })
                && !is_discharged_safety_assert(func, &func.nodes[nid].op))
    }) {
        return None;
    }

    // Path A: strip-mined `Gamma_vec + Gamma_epi` pair.
    if let Some((vec_gamma, epi_gamma, theta_node, theta_inputs)) =
        match_strip_mined_gammas(func, region, ctx, is_bailout)
    {
        let range = match outer_range {
            Some(r) => r,
            None => root_range_in_region(func, region_id, vec_gamma, epi_gamma)?,
        };
        return analyze_theta(
            func,
            region_id,
            theta_node,
            &theta_inputs,
            ctx,
            outer_empty_val,
            range,
            is_bailout,
        )
        .map(|s| vec![s]);
    }

    let thetas: Vec<NodeId> = region
        .nodes
        .iter()
        .copied()
        .filter(|&n| matches!(func.nodes[n].op, Op::Theta { .. }))
        .collect();
    let non_cold_gammas: Vec<NodeId> = region
        .nodes
        .iter()
        .copied()
        .filter(|&n| {
            matches!(func.nodes[n].op, Op::Gamma { .. }) && !is_outer_non_loop_gamma(func, n)
        })
        .collect();

    // Path B: inner empty-skip `Gamma` inside `GuardedBailout` `br_ok`.
    if is_bailout && thetas.is_empty() && non_cold_gammas.len() == 1 {
        let inner_g = non_cold_gammas[0];
        let (inner_loop_br, theta_node, inner_empty_val, expect_pos_on_true, pred) =
            match_empty_skip_gamma(func, inner_g, false)?;
        let Op::Gamma { inputs: g_in, .. } = &func.nodes[inner_g].op else {
            return None;
        };
        let Op::Theta { inputs: t_in, .. } = &func.nodes[theta_node].op else {
            return None;
        };
        let pred_ctx = SimdOuterCtx {
            base: OuterContext {
                loop_region: ctx.base.loop_region,
                gamma_inputs: ctx.base.gamma_inputs.clone(),
                gamma_args: ctx.base.gamma_args.clone(),
                bail_gamma_inputs: ctx.base.bail_gamma_inputs.clone(),
                bail_gamma_args: ctx.base.bail_gamma_args.clone(),
                vec_gamma_inputs: None,
                vec_gamma_args: None,
            },
            bail_chains: ctx.bail_chains.clone(),
            bail_regions: ctx.bail_regions.clone(),
        };
        ctx.base.gamma_inputs = g_in.clone();
        ctx.base.gamma_args = func.regions[inner_loop_br].arguments.clone();
        let range = root_range_in_region(func, region_id, inner_g, inner_g)?;
        let spec = analyze_theta(
            func,
            region_id,
            theta_node,
            t_in,
            ctx,
            inner_empty_val,
            range,
            is_bailout,
        )?;
        if !super::empty_guard_matches_compound(func, pred, expect_pos_on_true, &spec, &pred_ctx) {
            return None;
        }
        return Some(vec![spec]);
    }

    if !non_cold_gammas.is_empty() || thetas.is_empty() {
        return None;
    }

    // Path C: single `Op::Theta` or sequential `LoopKind::Map` `Op::Theta` chain.
    if thetas.len() == 1 {
        let theta_node = thetas[0];
        let Op::Theta { inputs, .. } = &func.nodes[theta_node].op else {
            return None;
        };
        let range = match outer_range {
            Some(r) => r,
            None => root_range_in_region(func, region_id, theta_node, theta_node)?,
        };
        return analyze_theta(
            func,
            region_id,
            theta_node,
            inputs,
            ctx,
            outer_empty_val,
            range,
            is_bailout,
        )
        .map(|s| vec![s]);
    }

    if !is_bailout && region_id != func.root_region {
        return None;
    }
    let mut specs = Vec::with_capacity(thetas.len());
    for theta_node in thetas {
        let Op::Theta { inputs, .. } = &func.nodes[theta_node].op else {
            return None;
        };
        let range = root_range_in_region(func, region_id, theta_node, theta_node)?;
        if let Some(spec) = analyze_theta(
            func,
            region_id,
            theta_node,
            inputs,
            ctx,
            outer_empty_val,
            range,
            is_bailout,
        ) {
            specs.push(spec);
        }
    }
    if specs.is_empty()
        || (specs.len() > 1
            && !specs.iter().all(|s| {
                matches!(s.kind, LoopKind::Map { .. })
                    && s.f32_reduce.is_none()
                    && s.aos4_loads.is_empty()
            }))
    {
        return None;
    }
    Some(specs)
}

fn match_strip_mined_gammas(
    func: &Function,
    region: &crate::ir::Region,
    ctx: &mut SimdOuterCtx,
    is_bailout: bool,
) -> Option<(NodeId, NodeId, NodeId, Vec<NodeId>)> {
    let mut gammas = Vec::new();
    for &nid in &region.nodes {
        if matches!(func.nodes[nid].op, Op::Gamma { .. }) {
            if (is_bailout || region.id == func.root_region) && is_outer_non_loop_gamma(func, nid) {
                continue;
            }
            gammas.push(nid);
        }
    }
    if gammas.len() != 2 {
        return None;
    }
    if region
        .nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::Theta { .. }))
    {
        return None;
    }
    let vec_gamma = gammas[0];
    let epi_gamma = gammas[1];

    let Op::Gamma {
        inputs: vec_inputs,
        branches: vec_branches,
        ..
    } = &func.nodes[vec_gamma].op
    else {
        return None;
    };
    let Op::Gamma {
        pred: epi_pred,
        inputs: epi_inputs,
        branches: epi_branches,
        ..
    } = &func.nodes[epi_gamma].op
    else {
        return None;
    };
    if vec_branches.len() != 2 || epi_branches.len() != 2 {
        return None;
    }

    // `vec_gamma` branch 0 must pass through without a Theta, branch 1 runs `vec_theta`.
    if !is_passthrough_branch(func, vec_branches[0]) {
        return None;
    }
    let vec_thetas = collect_single_theta(func, vec_branches[1], false)?;
    let _ = vec_thetas;

    // `epi_gamma` branch 0 must pass through without a Theta, branch 1 runs `epi_theta`.
    if !is_passthrough_branch(func, epi_branches[0]) {
        return None;
    }
    let epi_theta = collect_single_theta(func, epi_branches[1], false)?;

    let Op::Cmp(ck, lhs, _bound) = func.nodes[*epi_pred].op else {
        return None;
    };
    if !matches!(ck, CmpKind::Ult | CmpKind::Lt) {
        return None;
    }
    if !matches!(
        func.nodes[lhs].op,
        Op::Project { owner, .. } if owner == vec_gamma
    ) {
        return None;
    }
    for &inp in epi_inputs {
        if !matches!(
            func.nodes[inp].op,
            Op::Project { owner, .. } if owner == vec_gamma
        ) {
            return None;
        }
    }

    let Op::Theta {
        inputs: epi_theta_inputs,
        ..
    } = &func.nodes[epi_theta].op
    else {
        return None;
    };
    let br_epi = &func.regions[epi_branches[1]];
    let mut mapped_inputs = Vec::with_capacity(epi_theta_inputs.len());
    for &ti in epi_theta_inputs {
        let arg_pos = br_epi.arguments.iter().position(|&a| a == ti)?;
        let epi_in = epi_inputs.get(arg_pos).copied()?;
        let Op::Project { owner, index } = func.nodes[epi_in].op else {
            return None;
        };
        if owner != vec_gamma {
            return None;
        }
        mapped_inputs.push(vec_inputs.get(index).copied()?);
    }

    ctx.base.vec_gamma_inputs = Some(vec_inputs.clone());
    ctx.base.vec_gamma_args = Some(func.regions[vec_branches[1]].arguments.clone());
    Some((vec_gamma, epi_gamma, epi_theta, mapped_inputs))
}

fn is_passthrough_branch(func: &Function, br: RegionId) -> bool {
    let reg = &func.regions[br];
    !reg.nodes.iter().any(|&n| {
        matches!(
            func.nodes[n].op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Store { .. }
        )
    }) && reg
        .results
        .iter()
        .enumerate()
        .all(|(i, &r)| reg.arguments.get(i).copied() == Some(r))
}

pub(super) fn collect_single_theta(
    func: &Function,
    br: RegionId,
    allow_cold: bool,
) -> Option<NodeId> {
    let nodes = &func.regions[br].nodes;
    if nodes.iter().any(|&n| {
        matches!(func.nodes[n].op, Op::Gamma { .. })
            && !((allow_cold || br == func.root_region) && is_outer_non_loop_gamma(func, n))
    }) {
        return None;
    }
    let mut it = nodes
        .iter()
        .copied()
        .filter(|&n| matches!(func.nodes[n].op, Op::Theta { .. }));
    let first = it.next()?;
    it.next().is_none().then_some(first)
}

fn analyze_theta(
    func: &Function,
    loop_region: RegionId,
    theta_node: NodeId,
    inputs: &[NodeId],
    ctx: &SimdOuterCtx,
    outer_empty_val: Option<i64>,
    range: RootRange,
    is_bailout: bool,
) -> Option<CountedLoopSpec> {
    let Op::Theta { body, .. } = func.nodes[theta_node].op else {
        return None;
    };
    let breg = &func.regions[body];
    if breg.arguments.len() != inputs.len() || breg.results.len() != inputs.len() + 1 {
        return None;
    }

    for &bn in &breg.nodes {
        match func.nodes[bn].op {
            Op::HostEffect { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Div(..)
                if func.nodes[bn].ty != ElemTy::F32 =>
            {
                return None;
            }
            Op::Rem(..) => return None,
            Op::SafetyAssert { .. } if !is_discharged_safety_assert(func, &func.nodes[bn].op) => {
                return None;
            }
            _ => {}
        }
    }

    let iv = match_iv_and_locksteps(func, theta_node, body, breg, inputs, ctx)?;
    let (cmp_kind, i_slot, i_init, bound, alt_iv) =
        (iv.cmp_kind, iv.i_slot, iv.i_init, iv.bound, iv.alt_iv);
    let tb_i = breg.arguments[i_slot];

    // Classify mutable vs pass-through slots.
    let mut non_mem_mut_slots = Vec::new();
    let mut mem_slots = Vec::new();
    for slot in 0..inputs.len() {
        if iv.skip_slots.contains(&slot) {
            continue;
        }
        let arg = breg.arguments[slot];
        let res = breg.results[slot + 1];
        if func.nodes[arg].ty.is_mem_token() {
            mem_slots.push(slot);
        } else if res != arg {
            non_mem_mut_slots.push(slot);
        }
    }

    let has_stores = breg
        .nodes
        .iter()
        .any(|&bn| matches!(func.nodes[bn].op, Op::Store { .. }));
    if !has_stores && alt_iv.is_some() {
        return None;
    }
    let non_mem_ret_count = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    let mut shifted_bufs: Vec<ShiftedBufSpec> = Vec::new();
    let mut load_shift_slots: BTreeMap<NodeId, usize> = BTreeMap::new();

    let (elem_ty, acc_slot_out, kind, root_nodes_needed, f32_reduce) = if !has_stores
        && non_mem_mut_slots.len() == 1
    {
        let acc_slot = non_mem_mut_slots[0];
        let tb_acc = breg.arguments[acc_slot];
        let acc_ty = func.nodes[tb_acc].ty;
        let next_acc = breg.results[acc_slot + 1];
        let (red_op, elem_root) = super::ReductionOp::from_op(&func.nodes[next_acc].op, tb_acc)?;
        let ty_ok = match red_op {
            super::ReductionOp::Add => matches!(
                acc_ty,
                ElemTy::I64 | ElemTy::U64 | ElemTy::I32 | ElemTy::U32
            ),
            super::ReductionOp::BitXor | super::ReductionOp::BitOr => matches!(
                acc_ty,
                ElemTy::I64
                    | ElemTy::U64
                    | ElemTy::I32
                    | ElemTy::U32
                    | ElemTy::I16
                    | ElemTy::U16
                    | ElemTy::I8
                    | ElemTy::U8
            ),
        };
        if !ty_ok {
            return None;
        }
        if red_op != super::ReductionOp::Add
            && crate::monoid::classify_monoid_theta_raw(func, None).is_some()
        {
            return None;
        }
        let acc_init = ctx.resolve_invariant(func, inputs[acc_slot])?;
        if let Some(empty_c) = outer_empty_val {
            match acc_init {
                InvariantRef::Const(c) if c == empty_c => {}
                _ => return None,
            }
        }
        if non_mem_ret_count != 1 {
            return None;
        }
        let root_acc_slot = if range.root_owner == theta_node {
            acc_slot
        } else if let Op::Gamma { branches, .. } = &func.nodes[range.root_owner].op {
            let loop_br = branches
                .iter()
                .copied()
                .find(|&b| region_contains_theta(func, b))?;
            func.regions[loop_br]
                .results
                .iter()
                .position(|&r| !func.nodes[r].ty.is_mem_token())?
        } else {
            return None;
        };
        if !verify_root_returns_slot(
            func,
            loop_region,
            is_bailout,
            root_acc_slot,
            range.post_start,
        ) {
            return None;
        }
        let rc = |n: NodeId| ctx.resolve_const(func, n, inputs, &breg.arguments);
        let (vec_elem_root, hoisted_add) =
            if red_op == super::ReductionOp::Add && matches!(i_init, InvariantRef::Const(0)) {
                match func.nodes[elem_root].op {
                    Op::Add(a, b) => {
                        if let Some(c) = rc(b)
                            && rc(a).is_none()
                        {
                            (a, c)
                        } else if let Some(c) = rc(a)
                            && rc(b).is_none()
                        {
                            (b, c)
                        } else {
                            (elem_root, 0)
                        }
                    }
                    _ => (elem_root, 0),
                }
            } else {
                (elem_root, 0)
            };
        let (vec_elem_root, hoisted_mul) = if red_op == super::ReductionOp::Add
            && matches!(
                acc_ty,
                ElemTy::I32 | ElemTy::U32 | ElemTy::I64 | ElemTy::U64
            ) {
            match func.nodes[vec_elem_root].op {
                Op::Mul(a, b) => {
                    if let Some(k) = rc(b)
                        && k != 0
                        && rc(a).is_none()
                    {
                        (a, k)
                    } else if let Some(k) = rc(a)
                        && k != 0
                        && rc(b).is_none()
                    {
                        (b, k)
                    } else {
                        (vec_elem_root, 1)
                    }
                }
                Op::Add(a, b) => {
                    let is_double = |s: NodeId, x: NodeId| {
                        matches!(func.nodes[s].op, Op::Shl(v, sh) if v == x && rc(sh) == Some(1))
                            || matches!(func.nodes[s].op, Op::Add(u, w) if u == x && w == x)
                    };
                    if is_double(b, a) {
                        (a, 3)
                    } else if is_double(a, b) {
                        (b, 3)
                    } else {
                        (vec_elem_root, 1)
                    }
                }
                _ => (vec_elem_root, 1),
            }
        } else {
            (vec_elem_root, 1)
        };
        (
            acc_ty,
            Some(root_acc_slot),
            LoopKind::Reduction {
                op: red_op,
                acc_init,
                elem_root,
                vec_elem_root,
                hoisted_add,
                hoisted_mul,
            },
            vec![elem_root],
            None,
        )
    } else if has_stores && non_mem_mut_slots.len() == 1 {
        let acc_slot = non_mem_mut_slots[0];
        let tb_acc = breg.arguments[acc_slot];
        if func.nodes[tb_acc].ty != ElemTy::F32 || non_mem_ret_count != 1 {
            return None;
        }
        let acc_init = ctx.resolve_invariant(func, inputs[acc_slot])?;
        if let Some(empty_c) = outer_empty_val {
            match acc_init {
                InvariantRef::Const(c) if c == empty_c => {}
                _ => return None,
            }
        }
        let Op::Add(aa, ab) = func.nodes[breg.results[acc_slot + 1]].op else {
            return None;
        };
        let elem_root = if aa == tb_acc {
            ab
        } else if ab == tb_acc {
            aa
        } else {
            return None;
        };
        let root_acc_slot = if range.root_owner == theta_node {
            acc_slot
        } else if let Op::Gamma { branches, .. } = &func.nodes[range.root_owner].op {
            let loop_br = branches
                .iter()
                .copied()
                .find(|&b| region_contains_theta(func, b))?;
            func.regions[loop_br]
                .results
                .iter()
                .position(|&r| !func.nodes[r].ty.is_mem_token())?
        } else {
            return None;
        };
        if !verify_root_returns_slot(
            func,
            loop_region,
            is_bailout,
            root_acc_slot,
            range.post_start,
        ) {
            return None;
        }
        let (ety, stores, store_stride) =
            extract_shifted_map_stores(func, breg, inputs, ctx, &iv, &mut shifted_bufs)?;
        if ety != ElemTy::F32 || store_stride != 1 {
            return None;
        }
        let mut roots: Vec<NodeId> = stores.iter().map(|s| s.val_node).collect();
        roots.push(elem_root);
        (
            ElemTy::F32,
            Some(root_acc_slot),
            LoopKind::Map {
                stores,
                store_stride,
            },
            roots,
            Some((acc_init, elem_root)),
        )
    } else if has_stores && non_mem_mut_slots.is_empty() && non_mem_ret_count <= 1 {
        let (ety, stores, store_stride) =
            extract_shifted_map_stores(func, breg, inputs, ctx, &iv, &mut shifted_bufs)?;
        let roots: Vec<NodeId> = stores.iter().map(|s| s.val_node).collect();
        (
            ety,
            None,
            LoopKind::Map {
                stores,
                store_stride,
            },
            roots,
            None,
        )
    } else {
        return None;
    };

    let (class, ymm_lanes) = match elem_ty {
        ElemTy::I64 | ElemTy::U64 => (SelectedClass::VecI64x4, 4usize),
        ElemTy::F64 => (SelectedClass::VecF64x4, 4usize),
        ElemTy::I32 | ElemTy::U32 => (SelectedClass::VecI32x8, 8usize),
        ElemTy::F32 => (SelectedClass::VecF32x8, 8usize),
        ElemTy::I16 | ElemTy::U16 => (SelectedClass::VecI16x16, 16usize),
        ElemTy::I8 | ElemTy::U8 => (SelectedClass::VecU8x32, 32usize),
        _ => return None,
    };

    // Collect body DAG nodes in topological order and resolve invariants.
    let mut visited = BTreeSet::new();
    let mut body_eval_order = Vec::new();
    let mut invariants_map: BTreeMap<NodeId, InvariantRef> = BTreeMap::new();
    let mut has_load = false;
    let mut resolve = |n: NodeId| ctx.resolve_invariant(func, n);
    let mut dag_ctx = ThetaDagCollectCtx {
        func,
        body,
        tb_i,
        alt_iv: alt_iv.map(|(n, _)| n),
        theta_inputs: inputs,
        elem_ty,
        allow_shifts_and_mul: elem_ty.bytes() >= 2,
        u8_load_and_minmax: false,
        resolve: &mut resolve,
        visited: &mut visited,
        order: &mut body_eval_order,
        invariants: &mut invariants_map,
        has_load: &mut has_load,
    };
    let mut const_load_byte_offsets: BTreeMap<NodeId, i32> = BTreeMap::new();
    let mut aos4_loads: BTreeMap<NodeId, (u8, u8)> = BTreeMap::new();
    let mut shift_ctx = ShiftedDagCtx {
        breg,
        ctx,
        iv: &iv,
        shifted_bufs: &mut shifted_bufs,
        load_shift_slots: &mut load_shift_slots,
        const_load_byte_offsets: &mut const_load_byte_offsets,
        aos4_loads: Some(&mut aos4_loads),
    };

    for &root_n in &root_nodes_needed {
        if !collect_theta_body_dag_ext(&mut dag_ctx, Some(&mut shift_ctx), root_n) {
            return None;
        }
    }
    if !has_load && !has_stores {
        return None;
    }
    let mut load_byte_offsets = collect_load_byte_offsets(func, &body_eval_order, alt_iv)?;
    for (nid, disp) in const_load_byte_offsets {
        load_byte_offsets.entry(nid).or_insert(disp);
    }
    if !check_shifted_alias_safety(
        func,
        &shifted_bufs,
        &kind,
        &body_eval_order,
        &load_shift_slots,
    ) {
        return None;
    }

    // Ensure no Load aliases an output Store buffer in Map mode unless at same index `tb_i` before store.
    if let LoopKind::Map {
        ref stores,
        store_stride,
    } = kind
    {
        let no_stores = BTreeSet::new();
        let store_bufs: BTreeSet<u8> = stores.iter().map(|s| s.buf).collect();
        let store_alias_groups: BTreeSet<u16> = store_bufs
            .iter()
            .filter_map(|&s| func.bufs.get(usize::from(s)).map(|b| b.alias_group))
            .collect();
        for &bn in &body_eval_order {
            let (load_nid, load_buf) = match func.nodes[bn].op {
                Op::Load { buf, .. } => (bn, Some(buf)),
                Op::Cast { val, .. } => match func.nodes[val].op {
                    Op::Load { buf, .. } => (val, Some(buf)),
                    _ => (bn, None),
                },
                _ => (bn, None),
            };
            if let Some(buf) = load_buf {
                let nonzero = load_byte_offsets.get(&load_nid).copied().unwrap_or(0) != 0
                    || load_shift_slots.contains_key(&load_nid)
                    || aos4_loads.contains_key(&load_nid);
                let allowed = if nonzero || store_stride != 1 || !shifted_bufs.is_empty() {
                    &no_stores
                } else {
                    &store_bufs
                };
                if !map_load_access_ok(func, buf, allowed, &store_alias_groups) {
                    return None;
                }
            }
        }
    }

    let (vec_body_eval_order, vec_invariants_map) = match &kind {
        LoopKind::Reduction {
            vec_elem_root,
            hoisted_add,
            hoisted_mul,
            ..
        } if *hoisted_add != 0 || *hoisted_mul != 1 => {
            let mut v_vis = BTreeSet::new();
            let mut v_ord = Vec::new();
            let mut v_inv = BTreeMap::new();
            let mut v_load = false;
            let mut v_resolve = |n: NodeId| ctx.resolve_invariant(func, n);
            let mut v_ctx = ThetaDagCollectCtx {
                func,
                body,
                tb_i,
                alt_iv: alt_iv.map(|(n, _)| n),
                theta_inputs: inputs,
                elem_ty,
                allow_shifts_and_mul: elem_ty.bytes() >= 2,
                u8_load_and_minmax: false,
                resolve: &mut v_resolve,
                visited: &mut v_vis,
                order: &mut v_ord,
                invariants: &mut v_inv,
                has_load: &mut v_load,
            };
            let mut v_shift_bufs = shifted_bufs.clone();
            let mut v_load_slots = load_shift_slots.clone();
            let mut v_const_offs = BTreeMap::new();
            let mut v_shift = ShiftedDagCtx {
                breg,
                ctx,
                iv: &iv,
                shifted_bufs: &mut v_shift_bufs,
                load_shift_slots: &mut v_load_slots,
                const_load_byte_offsets: &mut v_const_offs,
                aos4_loads: None,
            };
            if collect_theta_body_dag_ext(&mut v_ctx, Some(&mut v_shift), *vec_elem_root) && v_load
            {
                (v_ord, v_inv)
            } else {
                (body_eval_order.clone(), invariants_map.clone())
            }
        }
        _ => (body_eval_order.clone(), invariants_map.clone()),
    };

    let _ = mem_slots;
    Some(CountedLoopSpec {
        theta_body: body,
        root_owner: range.root_owner,
        pre_end: range.pre_end,
        post_start: range.post_start,
        acc_slot: acc_slot_out,
        elem_ty,
        class,
        ymm_lanes,
        cmp_kind,
        i_init,
        bound,
        bound2: iv.bound2,
        kind,
        invariants: invariants_map.into_iter().collect(),
        vec_invariants: vec_invariants_map.into_iter().collect(),
        body_eval_order,
        vec_body_eval_order,
        load_byte_offsets,
        shifted_bufs,
        load_shift_slots,
        dual_trip: iv.dual_trip,
        guard_pairs: iv.guard_pairs,
        f32_reduce,
        aos4_loads,
        shadow_stride: iv.shadow_iv.map(|(_, s)| s),
    })
}

fn verify_root_returns_slot(
    func: &Function,
    loop_region: RegionId,
    is_bailout: bool,
    acc_slot: usize,
    post_start: usize,
) -> bool {
    let root = &func.regions[func.root_region];
    if !root
        .results
        .iter()
        .any(|&r| !func.nodes[r].ty.is_mem_token())
    {
        return false;
    }
    let check_region = if is_bailout {
        loop_region
    } else {
        func.root_region
    };
    if post_start < func.regions[check_region].nodes.len() {
        return true;
    }
    if check_region == func.root_region && loop_region != func.root_region {
        return true;
    }
    let Some(res) = func.regions[check_region]
        .results
        .iter()
        .copied()
        .find(|&r| !func.nodes[r].ty.is_mem_token())
    else {
        return false;
    };
    matches!(
        func.nodes[res].op,
        Op::Project { index, .. } if index == acc_slot
    )
}
