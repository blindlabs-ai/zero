//! Unified preheader shifted base-pointer, lockstep dual-IV, nested
//! `GuardedBailout` chain peeling, and cold scalar alias-disjointness planning.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, Region, RegionId};

use super::super::monoid_avx2::cold_host::BailoutSpec;
use super::cold_prefix::store_buf_unaliased_mut;
use super::detect::{
    is_discharged_safety_assert, node_range_in_region, region_any_op, region_contains_theta,
    root_only_allowed_ops,
};
use super::plan::{const_int_val, unwrap_bounds_and_int_cast};
use super::{CountedLoopSpec, InvariantRef, LoopKind, OuterContext, StoreSpec};

pub(super) const MAX_BAILOUT_DEPTH: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::asm::isle) struct ShiftedBufSpec {
    pub(in crate::asm::isle) orig_buf: u8,
    pub(in crate::asm::isle) offset: InvariantRef,
    pub(in crate::asm::isle) elem_bytes: u8,
}

pub(in crate::asm::isle) struct SimdOuterCtx {
    pub(super) base: OuterContext,
    pub(super) bail_chains: Vec<(Vec<NodeId>, Vec<NodeId>)>,
    pub(super) bail_regions: Vec<RegionId>,
}

impl SimdOuterCtx {
    pub(super) fn from_base(base: OuterContext) -> Self {
        Self {
            base,
            bail_chains: Vec::new(),
            bail_regions: Vec::new(),
        }
    }

    pub(super) fn from_bailouts(
        func: &Function,
        loop_region: RegionId,
        bailouts: &[BailoutSpec],
    ) -> Self {
        let mut bail_chains = Vec::with_capacity(bailouts.len());
        let mut bail_regions = Vec::with_capacity(bailouts.len());
        for b in bailouts {
            bail_chains.push((
                b.gamma_inputs.clone(),
                func.regions[b.br_ok].arguments.clone(),
            ));
            bail_regions.push(b.br_ok);
        }
        Self {
            base: OuterContext {
                loop_region,
                gamma_inputs: Vec::new(),
                gamma_args: Vec::new(),
                bail_gamma_inputs: None,
                bail_gamma_args: None,
                vec_gamma_inputs: None,
                vec_gamma_args: None,
            },
            bail_chains,
            bail_regions,
        }
    }

    pub(super) fn resolve_invariant(
        &self,
        func: &Function,
        mut nid: NodeId,
    ) -> Option<InvariantRef> {
        for _ in 0..16 {
            let node = &func.nodes[nid];
            if let Op::ConstInt(c) = node.op {
                return Some(InvariantRef::Const(c));
            }
            if let Op::ConstF32(b) = node.op {
                return Some(InvariantRef::Const(i64::from(b)));
            }
            if let Op::ConstF64(b) = node.op {
                return Some(InvariantRef::Const(b as i64));
            }
            if let Op::Min(a, b) | Op::Max(a, b) = node.op
                && let (Some(ra), Some(rb)) = (
                    self.resolve_invariant(func, a),
                    self.resolve_invariant(func, b),
                )
            {
                match (ra, rb) {
                    (InvariantRef::Const(ca), InvariantRef::Const(cb)) => {
                        let va = node.ty.cast_i128(i128::from(ca));
                        let vb = node.ty.cast_i128(i128::from(cb));
                        let folded = if matches!(node.op, Op::Min(..)) {
                            va.min(vb)
                        } else {
                            va.max(vb)
                        };
                        return Some(InvariantRef::Const(folded as i64));
                    }
                    _ if ra == rb => return Some(ra),
                    _ => {}
                }
            }
            if let Op::RegionArg { .. } = node.op {
                if let Some(vargs) = &self.base.vec_gamma_args
                    && let Some(pos) = vargs.iter().position(|&a| a == nid)
                    && let Some(vin) = self.base.vec_gamma_inputs.as_ref().and_then(|v| v.get(pos))
                {
                    nid = *vin;
                    continue;
                }
                if let Some(pos) = self.base.gamma_args.iter().position(|&a| a == nid)
                    && let Some(&gin) = self.base.gamma_inputs.get(pos)
                {
                    nid = gin;
                    continue;
                }
                let mut stepped = false;
                for (inputs, args) in self.bail_chains.iter().rev() {
                    if let Some(pos) = args.iter().position(|&a| a == nid)
                        && let Some(&bin) = inputs.get(pos)
                    {
                        nid = bin;
                        stepped = true;
                        break;
                    }
                }
                if stepped {
                    continue;
                }
                if let Some(bargs) = &self.base.bail_gamma_args
                    && let Some(pos) = bargs.iter().position(|&a| a == nid)
                    && let Some(bin) = self
                        .base
                        .bail_gamma_inputs
                        .as_ref()
                        .and_then(|v| v.get(pos))
                {
                    nid = *bin;
                    continue;
                }
                if node.region == func.root_region {
                    return Some(InvariantRef::RootNode(nid));
                }
                return None;
            }
            if node.region == func.root_region
                || node.region == self.base.loop_region
                || self.bail_regions.contains(&node.region)
            {
                return Some(InvariantRef::RootNode(nid));
            }
            return None;
        }
        None
    }

    pub(super) fn resolve_const(
        &self,
        func: &Function,
        nid: NodeId,
        theta_inputs: &[NodeId],
        theta_args: &[NodeId],
    ) -> Option<i64> {
        let target = theta_args
            .iter()
            .position(|&a| a == nid)
            .map_or(nid, |pos| theta_inputs[pos]);
        match self.resolve_invariant(func, target)? {
            InvariantRef::Const(c) => Some(c),
            InvariantRef::RootNode(_) => None,
        }
    }
}

pub(super) fn is_pred_dag_allowed(
    func: &Function,
    root: NodeId,
    allowed_regions: &[RegionId],
    cur_reg: RegionId,
    gamma_pos: usize,
) -> bool {
    let mut prior_cold_defs = BTreeSet::new();
    for &nid in &func.regions[cur_reg].nodes[..gamma_pos] {
        prior_cold_defs.insert(nid);
    }
    let (mut stack, mut visited, mut ops) = (vec![root], BTreeSet::new(), Vec::new());
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let node = &func.nodes[nid];
        if !allowed_regions.contains(&node.region) {
            return false;
        }
        if prior_cold_defs.contains(&nid)
            && matches!(
                node.op,
                Op::HostEffect { .. } | Op::Project { .. } | Op::Load { .. }
            )
        {
            continue;
        }
        if node.region != cur_reg
            && matches!(
                node.op,
                Op::HostEffect { .. } | Op::Project { .. } | Op::Load { .. }
            )
        {
            // Ancestor region pre-gamma HostEffect / cold Project / Load already cached in pre_cache.
            continue;
        }
        if matches!(
            node.op,
            Op::Theta { .. }
                | Op::Gamma { .. }
                | Op::HostEffect { .. }
                | Op::Store { .. }
                | Op::Div(..)
                | Op::Rem(..)
        ) {
            return false;
        }
        ops.clear();
        node.op.operands(&mut ops);
        stack.extend(ops.iter().copied());
    }
    true
}

/// Peels `1..=MAX_BAILOUT_DEPTH` nested `GuardedBailout` `Gamma` chains
/// starting at `func.root_region`, returning `(bailouts, inner_loop_region)`.
pub(super) fn peel_bailout_chain(
    func: &Function,
    is_outer_non_loop_gamma: &dyn Fn(&Function, NodeId) -> bool,
) -> Option<(Vec<BailoutSpec>, RegionId)> {
    let mut cur_reg = func.root_region;
    let mut allowed_regions = vec![func.root_region];
    let mut bailouts = Vec::new();

    while bailouts.len() < MAX_BAILOUT_DEPTH {
        let reg = &func.regions[cur_reg];
        let mut loop_gammas = Vec::new();
        for &nid in &reg.nodes {
            if let Op::Gamma { branches, .. } = &func.nodes[nid].op {
                if branches.len() == 2
                    && (region_contains_theta(func, branches[0])
                        ^ region_contains_theta(func, branches[1]))
                {
                    loop_gammas.push(nid);
                } else if !is_outer_non_loop_gamma(func, nid) {
                    return if bailouts.is_empty() {
                        None
                    } else {
                        Some((bailouts, cur_reg))
                    };
                }
            }
        }
        if loop_gammas.len() != 1 {
            break;
        }
        let gamma_node = loop_gammas[0];
        if !root_only_allowed_ops(func, cur_reg, &[gamma_node]) {
            break;
        }
        let Op::Gamma {
            pred,
            inputs,
            branches,
            ..
        } = &func.nodes[gamma_node].op
        else {
            break;
        };
        if branches.len() != 2 {
            break;
        }
        let (br0, br1) = (branches[0], branches[1]);
        let (empty_br, loop_br, bail_on_false) = match (
            region_contains_theta(func, br0),
            region_contains_theta(func, br1),
        ) {
            (false, true) => (br0, br1, true),
            (true, false) => (br1, br0, false),
            _ => break,
        };
        let is_bailout = region_any_op(
            func,
            empty_br,
            &|op| matches!(op, Op::HostEffect { op_tag, .. } if *op_tag == crate::opt::GUARDED_BAILOUT_HOST_TAG),
        );
        if !is_bailout {
            break;
        }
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
        let (pre_end, post_start) = node_range_in_region(func, cur_reg, gamma_node, gamma_node)?;
        if !is_pred_dag_allowed(func, *pred, &allowed_regions, cur_reg, pre_end) {
            return None;
        }
        bailouts.push(BailoutSpec {
            outer_gamma: gamma_node,
            pred: *pred,
            br_fail: empty_br,
            br_ok: loop_br,
            gamma_inputs: inputs.clone(),
            bail_on_false,
            root_pre_end: pre_end,
            root_post_start: post_start,
        });
        allowed_regions.push(loop_br);
        cur_reg = loop_br;
    }

    if bailouts.is_empty() {
        None
    } else {
        Some((bailouts, cur_reg))
    }
}

pub(super) fn inv_is_nonneg(func: &Function, iref: InvariantRef) -> bool {
    match iref {
        InvariantRef::Const(c) => c >= 0,
        InvariantRef::RootNode(mut rn) => {
            for _ in 0..8 {
                let Some(node) = func.nodes.get(rn) else {
                    return false;
                };
                if node.ty.is_unsigned() {
                    return true;
                }
                if let Op::BoundsCheck { idx, .. } = node.op {
                    rn = idx;
                    continue;
                }
                if let Op::ConstInt(c) = node.op {
                    return c >= 0;
                }
                return false;
            }
            false
        }
    }
}

pub(super) struct ExtendedIvMatch {
    pub(super) cmp_kind: CmpKind,
    pub(super) i_slot: usize,
    pub(super) alt_iv: Option<(NodeId, i64)>,
    pub(super) skip_slots: Vec<usize>,
    pub(super) i_init: InvariantRef,
    pub(super) bound: InvariantRef,
    pub(super) bound2: Option<InvariantRef>,
    pub(super) primary_shift: InvariantRef,
    pub(super) lockstep_ivs: Vec<(NodeId, InvariantRef)>,
    pub(super) dual_trip: Option<(InvariantRef, InvariantRef)>,
    pub(super) guard_pairs: Vec<(InvariantRef, InvariantRef)>,
    pub(super) shadow_iv: Option<(NodeId, u64)>,
}

pub(super) fn match_stepped_iv_cmp(
    func: &Function,
    body: RegionId,
    breg: &Region,
    cmp_nid: NodeId,
    inputs: &[NodeId],
    ctx: &SimdOuterCtx,
    allow_stride: bool,
) -> Option<(
    CmpKind,
    usize,
    Option<usize>,
    InvariantRef,
    InvariantRef,
    u64,
)> {
    let Op::Cmp(raw_ck, cmp_lhs, cmp_rhs) = func.nodes[cmp_nid].op else {
        return None;
    };
    let (cmp_kind, next_i, tb_lim) = match raw_ck {
        CmpKind::Ult | CmpKind::Lt => (raw_ck, cmp_lhs, cmp_rhs),
        CmpKind::Ugt => (CmpKind::Ult, cmp_rhs, cmp_lhs),
        CmpKind::Gt => (CmpKind::Lt, cmp_rhs, cmp_lhs),
        _ => return None,
    };
    let lim_slot = breg.arguments.iter().position(|&a| a == tb_lim);
    if let Some(ls) = lim_slot
        && breg.results[ls + 1] != tb_lim
    {
        return None;
    }
    let i_slot = breg.results.iter().skip(1).position(|&r| r == next_i)?;
    if Some(i_slot) == lim_slot {
        return None;
    }
    let tb_i = breg.arguments[i_slot];
    let Op::Add(ia, ib) = func.nodes[next_i].op else {
        return None;
    };
    let step_i = if ia == tb_i {
        ctx.resolve_const(func, ib, inputs, &breg.arguments)?
    } else if ib == tb_i {
        ctx.resolve_const(func, ia, inputs, &breg.arguments)?
    } else {
        return None;
    };
    let step = u64::try_from(step_i).ok()?;
    let step_ok = if allow_stride {
        step >= 2 && step.is_power_of_two()
    } else {
        step == 1
    };
    if !step_ok {
        return None;
    }
    let i_init = ctx.resolve_invariant(func, inputs[i_slot])?;
    let bound = if let Some(ls) = lim_slot {
        ctx.resolve_invariant(func, inputs[ls])?
    } else if !allow_stride && let Some(c) = const_int_val(func, tb_lim) {
        InvariantRef::Const(c)
    } else {
        if func.nodes[tb_lim].region == body {
            return None;
        }
        ctx.resolve_invariant(func, tb_lim)?
    };
    Some((cmp_kind, i_slot, lim_slot, i_init, bound, step))
}

pub(super) fn match_single_iv_cmp_ext(
    func: &Function,
    body: RegionId,
    breg: &Region,
    cmp_nid: NodeId,
    inputs: &[NodeId],
    ctx: &SimdOuterCtx,
) -> Option<(CmpKind, usize, Option<usize>, InvariantRef, InvariantRef)> {
    let (ck, i_slot, lim_slot, i_init, bound, _) =
        match_stepped_iv_cmp(func, body, breg, cmp_nid, inputs, ctx, false)?;
    Some((ck, i_slot, lim_slot, i_init, bound))
}

pub(super) fn theta_slot_has_project(func: &Function, theta_node: NodeId, slot: usize) -> bool {
    func.nodes.iter().enumerate().any(|(pnid, pnode)| {
        matches!(pnode.op, Op::Project { owner, index } if owner == theta_node && index == slot)
            && func.nodes.iter().any(|other| {
                let mut ops = Vec::new();
                other.op.operands(&mut ops);
                ops.contains(&pnid)
            })
    })
}

pub(super) fn iv_used_only_as_mem_idx_or_next(
    func: &Function,
    breg: &Region,
    iv_arg: NodeId,
    next_iv: NodeId,
) -> bool {
    let mut mem_idx_nodes = BTreeSet::new();
    for &bn in &breg.nodes {
        if let Op::Load { idx, .. } | Op::Store { idx, .. } = func.nodes[bn].op {
            mem_idx_nodes.insert(idx);
        }
    }
    let mut ok_users = BTreeSet::new();
    ok_users.insert(next_iv);
    // Any node along an index chain from `iv_arg` to a `Load`/`Store` `idx` is allowed if it only feeds `mem_idx_nodes`.
    let mut mem_idx_closure = BTreeSet::new();
    let mut stack: Vec<NodeId> = mem_idx_nodes.iter().copied().collect();
    let mut ops = Vec::new();
    while let Some(n) = stack.pop() {
        if !mem_idx_closure.insert(n) {
            continue;
        }
        if n == iv_arg {
            continue;
        }
        let node = &func.nodes[n];
        if node.region != breg.id {
            continue;
        }
        ops.clear();
        node.op.operands(&mut ops);
        stack.extend(ops.iter().copied());
    }

    for &bn in &breg.nodes {
        if bn == next_iv || mem_idx_closure.contains(&bn) {
            continue;
        }
        match func.nodes[bn].op {
            Op::Load { .. } => continue,
            Op::Store { val, .. } => {
                if val == iv_arg || mem_idx_closure.contains(&val) {
                    return false;
                }
                continue;
            }
            _ => {}
        }
        ops.clear();
        func.nodes[bn].op.operands(&mut ops);
        if ops.contains(&iv_arg) {
            return false;
        }
    }
    for (r_idx, &res) in breg.results.iter().enumerate() {
        if r_idx > 0 && res == iv_arg {
            return false;
        }
    }
    true
}

pub(super) fn collect_secondary_locksteps(
    func: &Function,
    theta_node: NodeId,
    breg: &Region,
    inputs: &[NodeId],
    ctx: &SimdOuterCtx,
    skip_slots: &mut Vec<usize>,
) -> Vec<(NodeId, InvariantRef)> {
    let mut out = Vec::new();
    for slot in 0..inputs.len() {
        if skip_slots.contains(&slot) {
            continue;
        }
        let arg = breg.arguments[slot];
        if func.nodes[arg].ty.is_mem_token() {
            continue;
        }
        let res = breg.results[slot + 1];
        let Op::Add(a, b) = func.nodes[res].op else {
            continue;
        };
        let is_unit = (a == arg && ctx.resolve_const(func, b, inputs, &breg.arguments) == Some(1))
            || (b == arg && ctx.resolve_const(func, a, inputs, &breg.arguments) == Some(1));
        if !is_unit {
            continue;
        }
        let Some(init) = ctx.resolve_invariant(func, inputs[slot]) else {
            continue;
        };
        if !inv_is_nonneg(func, init) || theta_slot_has_project(func, theta_node, slot) {
            continue;
        }
        if !iv_used_only_as_mem_idx_or_next(func, breg, arg, res) {
            continue;
        }
        skip_slots.push(slot);
        out.push((arg, init));
    }
    out
}

pub(super) fn match_iv_and_locksteps(
    func: &Function,
    theta_node: NodeId,
    body: RegionId,
    breg: &Region,
    inputs: &[NodeId],
    ctx: &SimdOuterCtx,
) -> Option<ExtendedIvMatch> {
    let cont = breg.results[0];
    if let Op::BitAnd(c0, c1) = func.nodes[cont].op {
        if let Some(m) = super::cold_prefix::match_shadow_iv_pair(
            func, theta_node, body, breg, inputs, ctx, c0, c1,
        ) {
            return Some(m);
        }
        let (ck0, s0, lim0, i0, b0) = match_single_iv_cmp_ext(func, body, breg, c0, inputs, ctx)?;
        let (ck1, s1, lim1, i1, b1) = match_single_iv_cmp_ext(func, body, breg, c1, inputs, ctx)?;
        if ck0 != ck1 {
            return None;
        }
        if s0 == s1 {
            let (bound, bound2) = super::cold_prefix::merge_compound_bounds(ck0, b0, b1);
            let mut skip_slots = vec![s0];
            if let Some(l0) = lim0 {
                skip_slots.push(l0);
            }
            if let Some(l1) = lim1
                && Some(l1) != lim0
            {
                skip_slots.push(l1);
            }
            let lockstep_ivs =
                collect_secondary_locksteps(func, theta_node, breg, inputs, ctx, &mut skip_slots);
            let primary_shift = if !lockstep_ivs.is_empty() && i0 != InvariantRef::Const(0) {
                if !inv_is_nonneg(func, i0)
                    || !iv_used_only_as_mem_idx_or_next(
                        func,
                        breg,
                        breg.arguments[s0],
                        breg.results[s0 + 1],
                    )
                {
                    return None;
                }
                i0
            } else {
                InvariantRef::Const(0)
            };
            return Some(ExtendedIvMatch {
                cmp_kind: ck0,
                i_slot: s0,
                alt_iv: None,
                skip_slots,
                i_init: i0,
                bound,
                bound2,
                primary_shift,
                lockstep_ivs,
                dual_trip: None,
                guard_pairs: Vec::new(),
                shadow_iv: None,
            });
        }

        let arg0 = breg.arguments[s0];
        let arg1 = breg.arguments[s1];
        let store_uses_s1 = breg.nodes.iter().any(|&bn| {
            matches!(func.nodes[bn].op, Op::Store { idx, .. } if unwrap_bounds_and_int_cast(func, idx) == arg1)
        });
        let store_uses_s0 = breg.nodes.iter().any(|&bn| {
            matches!(func.nodes[bn].op, Op::Store { idx, .. } if unwrap_bounds_and_int_cast(func, idx) == arg0)
        });

        let mut skip_slots = vec![s0, s1];
        if let Some(l0) = lim0 {
            skip_slots.push(l0);
        }
        if let Some(l1) = lim1 {
            skip_slots.push(l1);
        }

        if let (
            InvariantRef::Const(init0),
            InvariantRef::Const(bnd0),
            InvariantRef::Const(init1),
            InvariantRef::Const(bnd1),
        ) = (i0, b0, i1, b1)
            && !store_uses_s0
            && !store_uses_s1
            && bnd0 >= init0
            && bnd1 >= init1
            && (ck0 != CmpKind::Ult || (init0 >= 0 && init1 >= 0))
        {
            // Keep fast zero-GPR constant-disp path when secondary IV only offsets ReadOnly Loads.
            let ((p_slot, p_init, p_bnd), (a_slot, a_init, a_bnd)) =
                ((s0, init0, bnd0), (s1, init1, bnd1));
            if let Some(trip) = Some((p_bnd - p_init).min(a_bnd - a_init))
                && let Some(bound_c) = p_init.checked_add(trip)
                && let Some(elem_off) = a_init.checked_sub(p_init)
            {
                let mut fast_ok = true;
                for &bn in &breg.nodes {
                    if let Op::Load { buf, idx, .. } = func.nodes[bn].op
                        && idx == breg.arguments[a_slot]
                        && func
                            .bufs
                            .get(usize::from(buf))
                            .and_then(|b| elem_off.checked_mul(i64::from(b.elem_ty.bytes())))
                            .and_then(|bytes| i32::try_from(bytes).ok())
                            .is_none()
                    {
                        fast_ok = false;
                        break;
                    }
                }
                if fast_ok {
                    return Some(ExtendedIvMatch {
                        cmp_kind: ck0,
                        i_slot: p_slot,
                        alt_iv: Some((breg.arguments[a_slot], elem_off)),
                        skip_slots,
                        i_init: InvariantRef::Const(p_init),
                        bound: InvariantRef::Const(bound_c),
                        bound2: None,
                        primary_shift: InvariantRef::Const(0),
                        lockstep_ivs: Vec::new(),
                        dual_trip: None,
                        guard_pairs: Vec::new(),
                        shadow_iv: None,
                    });
                }
            }
        }

        // Unified runtime/const lockstep dual-IV path with preheader shifted base pointers.
        if !inv_is_nonneg(func, i0)
            || !inv_is_nonneg(func, i1)
            || (i0 == InvariantRef::Const(0) && i1 == InvariantRef::Const(0))
            || theta_slot_has_project(func, theta_node, s0)
            || theta_slot_has_project(func, theta_node, s1)
            || !iv_used_only_as_mem_idx_or_next(func, breg, arg0, breg.results[s0 + 1])
            || !iv_used_only_as_mem_idx_or_next(func, breg, arg1, breg.results[s1 + 1])
        {
            return None;
        }
        let ((p_slot, p_init, p_bnd), (a_slot, a_init, a_bnd)) = if store_uses_s1 && !store_uses_s0
        {
            ((s1, i1, b1), (s0, i0, b0))
        } else {
            ((s0, i0, b0), (s1, i1, b1))
        };
        let mut lockstep_ivs = vec![(breg.arguments[a_slot], a_init)];
        let extra =
            collect_secondary_locksteps(func, theta_node, breg, inputs, ctx, &mut skip_slots);
        lockstep_ivs.extend(extra);
        return Some(ExtendedIvMatch {
            cmp_kind: ck0,
            i_slot: p_slot,
            alt_iv: None,
            skip_slots,
            i_init: p_init,
            bound: p_bnd,
            bound2: None,
            primary_shift: p_init,
            lockstep_ivs,
            dual_trip: Some((a_init, a_bnd)),
            guard_pairs: vec![(p_init, p_bnd), (a_init, a_bnd)],
            shadow_iv: None,
        });
    }

    let (cmp_kind, i_slot, lim_slot, i_init, bound) =
        match_single_iv_cmp_ext(func, body, breg, cont, inputs, ctx)?;
    let mut skip_slots = vec![i_slot];
    if let Some(ls) = lim_slot {
        skip_slots.push(ls);
    }
    let lockstep_ivs =
        collect_secondary_locksteps(func, theta_node, breg, inputs, ctx, &mut skip_slots);
    let primary_shift = if !lockstep_ivs.is_empty() && i_init != InvariantRef::Const(0) {
        if !inv_is_nonneg(func, i_init)
            || !iv_used_only_as_mem_idx_or_next(
                func,
                breg,
                breg.arguments[i_slot],
                breg.results[i_slot + 1],
            )
        {
            return None;
        }
        i_init
    } else {
        InvariantRef::Const(0)
    };
    Some(ExtendedIvMatch {
        cmp_kind,
        i_slot,
        alt_iv: None,
        skip_slots,
        i_init,
        bound,
        bound2: None,
        primary_shift,
        lockstep_ivs,
        dual_trip: None,
        guard_pairs: Vec::new(),
        shadow_iv: None,
    })
}

fn unwrap_bounds_cast_only(func: &Function, nid: NodeId) -> NodeId {
    unwrap_bounds_and_int_cast(func, nid)
}

fn combine_offsets(func: &Function, a: InvariantRef, b: InvariantRef) -> Option<InvariantRef> {
    match (a, b) {
        (InvariantRef::Const(0), x) | (x, InvariantRef::Const(0)) => Some(x),
        (InvariantRef::Const(ca), InvariantRef::Const(cb)) => ca
            .checked_add(cb)
            .filter(|&s| s >= 0)
            .map(InvariantRef::Const),
        _ => {
            let _ = func;
            None
        }
    }
}

pub(super) fn resolve_idx_offset(
    func: &Function,
    breg: &Region,
    theta_inputs: &[NodeId],
    ctx: &SimdOuterCtx,
    iv: &ExtendedIvMatch,
    idx_nid: NodeId,
) -> Option<InvariantRef> {
    let tb_i = breg.arguments[iv.i_slot];
    let u = unwrap_bounds_cast_only(func, idx_nid);
    if u == tb_i {
        return Some(iv.primary_shift);
    }
    if let Some((_, init)) = iv.lockstep_ivs.iter().find(|&&(arg, _)| arg == u) {
        return Some(*init);
    }
    if let Op::Add(a, b) = func.nodes[u].op {
        let ua = unwrap_bounds_cast_only(func, a);
        let ub = unwrap_bounds_cast_only(func, b);
        let match_side = |iv_cand: NodeId, off_cand: NodeId| -> Option<InvariantRef> {
            let base_shift = if iv_cand == tb_i {
                iv.primary_shift
            } else if let Some((_, init)) = iv.lockstep_ivs.iter().find(|&&(arg, _)| arg == iv_cand)
            {
                *init
            } else {
                return None;
            };
            let inv = if let Some(pos) = breg.arguments.iter().position(|&arg| arg == off_cand) {
                if breg.results[pos + 1] != off_cand {
                    return None;
                }
                ctx.resolve_invariant(func, theta_inputs[pos])?
            } else if func.nodes[off_cand].region != breg.id {
                ctx.resolve_invariant(func, off_cand)?
            } else if let Some(c) = const_int_val(func, off_cand) {
                InvariantRef::Const(c)
            } else {
                return None;
            };
            if !inv_is_nonneg(func, inv) {
                return None;
            }
            combine_offsets(func, base_shift, inv)
        };
        if let Some(off) = match_side(ua, ub) {
            return Some(off);
        }
        if let Some(off) = match_side(ub, ua) {
            return Some(off);
        }
    }
    None
}

pub(super) fn register_shifted_buf(
    func: &Function,
    shifted_bufs: &mut Vec<ShiftedBufSpec>,
    orig_buf: u8,
    offset: InvariantRef,
) -> Option<Option<usize>> {
    if offset == InvariantRef::Const(0) {
        return Some(None);
    }
    if orig_buf == u8::MAX {
        return None;
    }
    let bdecl = func.bufs.get(usize::from(orig_buf))?;
    if !inv_is_nonneg(func, offset) {
        return None;
    }
    if let InvariantRef::Const(c) = offset
        && c.checked_mul(i64::from(bdecl.elem_ty.bytes())).is_none()
    {
        return None;
    }
    let spec = ShiftedBufSpec {
        orig_buf,
        offset,
        elem_bytes: bdecl.elem_ty.bytes(),
    };
    if let Some(idx) = shifted_bufs.iter().position(|s| s == &spec) {
        return Some(Some(idx));
    }
    let idx = shifted_bufs.len();
    shifted_bufs.push(spec);
    Some(Some(idx))
}

pub(super) fn extract_shifted_map_stores(
    func: &Function,
    breg: &Region,
    theta_inputs: &[NodeId],
    ctx: &SimdOuterCtx,
    iv: &ExtendedIvMatch,
    shifted_bufs: &mut Vec<ShiftedBufSpec>,
) -> Option<(ElemTy, Vec<StoreSpec>, u8)> {
    let tb_i = breg.arguments[iv.i_slot];
    if iv.primary_shift == InvariantRef::Const(0)
        && let Some((ety, stores, stride)) = super::plan::extract_map_stores(func, breg, tb_i)
    {
        return Some((ety, stores, stride));
    }
    let mut raw = Vec::new();
    let mut store_ty: Option<ElemTy> = None;
    for &bn in &breg.nodes {
        if let Op::Store { buf, idx, val, .. } = func.nodes[bn].op {
            let bty = func.bufs.get(usize::from(buf))?.elem_ty;
            if !matches!(
                bty,
                ElemTy::I64
                    | ElemTy::U64
                    | ElemTy::I32
                    | ElemTy::U32
                    | ElemTy::F32
                    | ElemTy::I16
                    | ElemTy::U16
                    | ElemTy::I8
                    | ElemTy::U8
            ) {
                return None;
            }
            if let Some(prev_ty) = store_ty
                && prev_ty.bytes() != bty.bytes()
            {
                return None;
            }
            store_ty = Some(bty);
            raw.push((buf, idx, val));
        }
    }
    let ety = store_ty?;
    let mut stores = Vec::with_capacity(raw.len());
    for (buf, idx, val_node) in raw {
        let bdecl = func.bufs.get(usize::from(buf))?;
        let off = resolve_idx_offset(func, breg, theta_inputs, ctx, iv, idx)?;
        if off != InvariantRef::Const(0) && bdecl.access != BufAccess::MutNoAlias {
            return None;
        }
        let shift_slot = register_shifted_buf(func, shifted_bufs, buf, off)?;
        stores.push(StoreSpec {
            buf,
            val_node,
            shift_slot,
        });
    }
    Some((ety, stores, 1))
}

/// Strict `MutNoAlias` distinct-`alias_group` check when any vector loop `Load` or `Store`
/// uses a shifted base pointer (`!shifted_bufs.is_empty()`).
pub(super) fn check_shifted_alias_safety(
    func: &Function,
    spec_shifted_bufs: &[ShiftedBufSpec],
    kind: &LoopKind,
    body_eval_order: &[NodeId],
    load_shift_slots: &BTreeMap<NodeId, usize>,
) -> bool {
    if spec_shifted_bufs.is_empty() && load_shift_slots.is_empty() {
        return true;
    }
    let mut store_groups: BTreeMap<u16, Option<usize>> = BTreeMap::new();
    if let LoopKind::Map { stores, .. } = kind {
        for st in stores {
            let Some(b) = func.bufs.get(usize::from(st.buf)) else {
                return false;
            };
            if b.access != BufAccess::MutNoAlias {
                return false;
            }
            if let Some(prev) = store_groups.get(&b.alias_group)
                && *prev != st.shift_slot
            {
                return false;
            }
            store_groups.insert(b.alias_group, st.shift_slot);
        }
    }
    for &bn in body_eval_order {
        let load_buf = match func.nodes[bn].op {
            Op::Load { buf, .. } => Some(buf),
            Op::Cast { val, .. } => match func.nodes[val].op {
                Op::Load { buf, .. } => Some(buf),
                _ => None,
            },
            _ => None,
        };
        if let Some(buf) = load_buf {
            let Some(b) = func.bufs.get(usize::from(buf)) else {
                return false;
            };
            if store_groups.contains_key(&b.alias_group) {
                return false;
            }
        }
    }
    true
}

fn mem_is_at_or_after(func: &Function, region_id: RegionId, start_pos: usize, mem: NodeId) -> bool {
    let nodes = &func.regions[region_id].nodes;
    let tail = nodes.get(start_pos..).unwrap_or(&[]);
    if tail.contains(&mem) {
        return true;
    }
    if let Op::Project { owner, .. } = func.nodes[mem].op {
        return tail.contains(&owner);
    }
    false
}

fn cold_mem_op_ok(
    func: &Function,
    region_id: RegionId,
    pre_end: usize,
    is_post: bool,
    vec_writes: &[(u8, u16)],
    buf: u8,
    mem: NodeId,
    is_store: bool,
) -> bool {
    if is_store && !store_buf_unaliased_mut(func, buf) {
        return false;
    }
    let Some(b) = func.bufs.get(usize::from(buf)) else {
        return false;
    };
    if b.elem_ty.is_float()
        || (!is_store
            && !matches!(
                b.access,
                BufAccess::ReadOnly | BufAccess::LookupTable(_) | BufAccess::MutNoAlias
            ))
    {
        return false;
    }
    if vec_writes
        .iter()
        .any(|&(wb, wg)| wb != buf && wg == b.alias_group)
    {
        return false;
    }
    !(is_post
        && vec_writes.iter().any(|&(wb, _)| wb == buf)
        && !mem_is_at_or_after(func, region_id, pre_end, mem))
}

/// Verifies cold prefix/suffix scalar `Load`/`Store` ops inside `region_id` (`0..pre_end`
/// and `post_start..`) target unaliased `MutNoAlias` buffers without cross-buffer
/// aliasing against vector-loop writes or stale pre-loop `MemToken` reads in post-loop.
pub(super) fn check_cold_scalar_mem_disjoint(
    func: &Function,
    region_id: RegionId,
    pre_end: usize,
    post_start: usize,
    specs: &[CountedLoopSpec],
) -> bool {
    let mut vec_writes: Vec<(u8, u16)> = Vec::new();
    for s in specs {
        if let LoopKind::Map { stores, .. } = &s.kind {
            for st in stores {
                if let Some(b) = func.bufs.get(usize::from(st.buf)) {
                    vec_writes.push((st.buf, b.alias_group));
                }
            }
        }
    }
    let nodes = &func.regions[region_id].nodes;
    let check_slice = |slice: &[NodeId], is_post: bool| -> bool {
        slice.iter().all(|&nid| match &func.nodes[nid].op {
            Op::Store { buf, mem, .. } => cold_mem_op_ok(
                func,
                region_id,
                pre_end,
                is_post,
                &vec_writes,
                *buf,
                *mem,
                true,
            ),
            Op::Load { buf, mem, .. } => cold_mem_op_ok(
                func,
                region_id,
                pre_end,
                is_post,
                &vec_writes,
                *buf,
                *mem,
                false,
            ),
            _ => true,
        })
    };
    pre_end <= nodes.len()
        && check_slice(&nodes[..pre_end], false)
        && post_start <= nodes.len()
        && check_slice(&nodes[post_start..], true)
}

/// Verifies cold scalar memory disjointness across the loop region and every peeled
/// bailout prefix/suffix region.
pub(super) fn cold_chain_mem_ok(
    func: &Function,
    loop_region: RegionId,
    bailouts: &[BailoutSpec],
    specs: &[CountedLoopSpec],
) -> bool {
    let pre_end = specs[0].pre_end;
    let post_start = specs.last().map_or(pre_end, |s| s.post_start);
    if !check_cold_scalar_mem_disjoint(func, loop_region, pre_end, post_start, specs) {
        return false;
    }
    for (idx, b) in bailouts.iter().enumerate() {
        let reg = if idx == 0 {
            func.root_region
        } else {
            bailouts[idx - 1].br_ok
        };
        if !check_cold_scalar_mem_disjoint(func, reg, b.root_pre_end, b.root_post_start, specs) {
            return false;
        }
    }
    true
}
