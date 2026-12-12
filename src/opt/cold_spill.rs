//! Cold-path stack-slot partitioning, strict zero-hot-loop spill guards,
//! O(V + E) MCS chordal graph coloring, and cost-guided rematerialization.

use std::collections::BTreeSet;

use crate::ir::{
    ArchProfile, DangerSignal, ElemTy, Function, NodeId, Op, PhysReg, RegClass, RegMap, RegionId,
    RegionKind,
};

use crate::opt::chordal_ra::{LivenessGraph, node_reg_class};
use crate::opt::ir_util::collect_region_outer_used_sparse;

/// Collects a dense `NodeId`-indexed mask of every node defined inside or live
/// inside any `RegionKind::ThetaBody` subtree. Any register pressure overflow
/// touching this set fails closed with `DangerSignal::RegisterSpill` (`hot_spills == 0`).
pub(crate) fn hot_theta_nodes(func: &Function) -> Vec<bool> {
    let mut in_theta_region = vec![false; func.regions.len()];
    for rid in 0..func.regions.len() {
        let mut cur = Some(rid);
        while let Some(r) = cur {
            if matches!(func.regions[r].kind, RegionKind::ThetaBody { .. }) {
                in_theta_region[rid] = true;
                break;
            }
            cur = func.regions[r].parent;
        }
    }

    let mut hot = vec![false; func.nodes.len()];
    let mut ops = Vec::new();
    for (rid, reg) in func.regions.iter().enumerate() {
        if !in_theta_region[rid] {
            continue;
        }
        for &arg_id in &reg.arguments {
            hot[arg_id] = true;
        }
        for &res_id in &reg.results {
            hot[res_id] = true;
        }
        for &nid in &reg.nodes {
            hot[nid] = true;
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                hot[op_id] = true;
            }
        }
    }
    hot
}

/// Precomputes in O(V) which nodes are unspillable (hot `ThetaBody` nodes,
/// `RegionArg`/`Project`, non-GPRs, or `Select::cond`).
/// `Gamma::pred`, `BoundsCheck::idx`, and `SafetyAssert::cond` are cold-spillable
/// when outside `ThetaBody`.
pub(crate) fn precompute_unspillable(
    func: &Function,
    hot_nodes: &[bool],
    static_active: &[bool],
) -> Vec<bool> {
    let mut unspillable = vec![false; func.nodes.len()];
    for (nid, node) in func.nodes.iter().enumerate() {
        if hot_nodes[nid]
            || !static_active[nid]
            || node_reg_class(func, nid) != Some(RegClass::Gpr)
            || matches!(node.op, Op::RegionArg { .. } | Op::Project { .. })
        {
            unspillable[nid] = true;
        }
        if let Op::Select { cond, .. } = &node.op {
            unspillable[*cond] = true;
        }
    }
    unspillable
}

/// Precomputes rematerialization costs in O(V) across all nodes.
/// Keeps `Select::cond` (`requires_reg = true` to avoid `s0` clobber when both arms spill)
/// and SIMD multi-operand register-only ops (`Fma`, `Shuffle`, `NarrowPack`) non-rematerializable.
pub(crate) fn precompute_remat_costs(func: &Function) -> Vec<Option<u8>> {
    let n = func.nodes.len();
    let mut requires_reg = vec![false; n];
    for &res_id in &func.regions[func.root_region].results {
        if func.nodes[res_id].ty == ElemTy::F32 {
            requires_reg[res_id] = true;
        }
    }
    for node in &func.nodes {
        match &node.op {
            Op::Select { cond, .. } => requires_reg[*cond] = true,
            Op::Fma(a, b, c) => {
                requires_reg[*a] = true;
                requires_reg[*b] = true;
                requires_reg[*c] = true;
            }
            Op::Shuffle { lhs, rhs, .. } | Op::NarrowPack { lhs, rhs, .. } => {
                requires_reg[*lhs] = true;
                requires_reg[*rhs] = true;
            }
            _ => {}
        }
    }

    let mut costs = vec![None; n];
    for nid in 0..n {
        if requires_reg[nid] {
            continue;
        }
        let cost = match func.nodes[nid].op {
            Op::ConstInt(_) | Op::ConstF32(_) | Op::BufPtr(_) => Some(0),
            Op::SliceLen(buf)
                if func
                    .bufs
                    .get(usize::from(buf))
                    .is_some_and(|b| b.known_len().is_some() || b.lanes > 0) =>
            {
                Some(0)
            }
            Op::Cast { val, to, .. }
                if func.nodes[val].ty != ElemTy::F32
                    && to != ElemTy::F32
                    && is_const_imm_chain(func, val, &requires_reg, 8) =>
            {
                Some(0)
            }
            _ if func.nodes[nid].ty != ElemTy::F32
                && is_const_imm_chain(func, nid, &requires_reg, 8) =>
            {
                Some(0)
            }
            _ => None,
        };
        costs[nid] = cost;
    }
    costs
}

/// Reserves two caller-saved scratch GPRs (`r10`, `r9`/next free caller-saved)
/// when cold stack spilling activates so binary ops with both operands spilled
/// never clobber each other during `SpillLoad`.
pub(crate) fn reserve_two_spill_scratches(
    profile: ArchProfile,
    gpr_pool: &mut Vec<PhysReg>,
    current_scratch: Option<PhysReg>,
    already_popped_scratch: bool,
    budget_max_gprs: usize,
    budget_max_vecs: usize,
) -> Result<(PhysReg, PhysReg), DangerSignal> {
    let pop_one = |pool: &mut Vec<PhysReg>| -> Option<PhysReg> {
        let pos = pool
            .iter()
            .rposition(|&r| !profile.is_callee_saved(r))
            .or_else(|| {
                if pool.is_empty() {
                    None
                } else {
                    Some(pool.len() - 1)
                }
            })?;
        Some(pool.remove(pos))
    };

    let s0 = if already_popped_scratch {
        current_scratch.ok_or(DangerSignal::RegisterSpill {
            profile,
            peak_gprs: budget_max_gprs + 1,
            max_gprs: budget_max_gprs,
            peak_vecs: 0,
            max_vecs: budget_max_vecs,
        })?
    } else {
        pop_one(gpr_pool).ok_or(DangerSignal::RegisterSpill {
            profile,
            peak_gprs: budget_max_gprs + 1,
            max_gprs: budget_max_gprs,
            peak_vecs: 0,
            max_vecs: budget_max_vecs,
        })?
    };

    let s1 = pop_one(gpr_pool).ok_or(DangerSignal::RegisterSpill {
        profile,
        peak_gprs: budget_max_gprs + 1,
        max_gprs: budget_max_gprs,
        peak_vecs: 0,
        max_vecs: budget_max_vecs,
    })?;

    if gpr_pool.is_empty() {
        return Err(DangerSignal::RegisterSpill {
            profile,
            peak_gprs: budget_max_gprs + 1,
            max_gprs: budget_max_gprs,
            peak_vecs: 0,
            max_vecs: budget_max_vecs,
        });
    }

    Ok((s0, s1))
}

#[inline]
fn is_cold_spillable_fast(nid: NodeId, excluded: &[bool], unspillable: &[bool]) -> bool {
    !excluded[nid] && !unspillable[nid]
}

/// Precomputed `O(V)` per-region last-use positions for Belady furthest-next-use
/// cold-spill victim selection.
pub(crate) struct BeladySpillTable {
    pos: Vec<(RegionId, usize)>,
    last_use: Vec<usize>,
    topo_order: Vec<NodeId>,
    global_last_use: Vec<usize>,
}

fn collect_topo_region(
    func: &Function,
    rid: RegionId,
    out: &mut Vec<NodeId>,
    reg_end: &mut [usize],
    visited: &mut [bool],
) {
    if visited[rid] {
        return;
    }
    visited[rid] = true;
    let reg = &func.regions[rid];
    for &arg in &reg.arguments {
        out.push(arg);
    }
    for &nid in &reg.nodes {
        out.push(nid);
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_topo_region(func, br, out, reg_end, visited);
                }
            }
            Op::Theta { body, .. } => {
                collect_topo_region(func, *body, out, reg_end, visited);
            }
            _ => {}
        }
    }
    reg_end[rid] = out.len();
}

impl BeladySpillTable {
    pub(crate) fn build(func: &Function) -> Self {
        let n = func.nodes.len();
        let mut pos = vec![(func.root_region, 0usize); n];
        for reg in &func.regions {
            for &arg_id in &reg.arguments {
                if arg_id < n {
                    pos[arg_id] = (reg.id, 0);
                }
            }
            for (idx, &nid) in reg.nodes.iter().enumerate() {
                if nid < n {
                    pos[nid] = (reg.id, idx + 1);
                }
            }
        }
        let outer_memo = collect_region_outer_used_sparse(func, false, None);
        let mut topo_order = Vec::with_capacity(n);
        let mut reg_end = vec![0usize; func.regions.len()];
        let mut visited_regs = vec![false; func.regions.len()];
        collect_topo_region(
            func,
            func.root_region,
            &mut topo_order,
            &mut reg_end,
            &mut visited_regs,
        );
        for rid in 0..func.regions.len() {
            if !visited_regs[rid] {
                collect_topo_region(func, rid, &mut topo_order, &mut reg_end, &mut visited_regs);
            }
        }
        let mut topo_pos = vec![0usize; n];
        for (idx, &nid) in topo_order.iter().enumerate() {
            if nid < n {
                topo_pos[nid] = idx + 1;
            }
        }

        let mut last_use = vec![0usize; n];
        let mut global_last_use = vec![0usize; n];
        let mut ops = Vec::new();
        for reg in &func.regions {
            for (idx, &nid) in reg.nodes.iter().enumerate() {
                let use_pos = idx + 1;
                let g_use_pos = topo_pos.get(nid).copied().unwrap_or(0);
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                for &op_id in &ops {
                    if op_id < n {
                        if pos[op_id].0 == reg.id {
                            last_use[op_id] = last_use[op_id].max(use_pos);
                        }
                        global_last_use[op_id] = global_last_use[op_id].max(g_use_pos);
                    }
                }
                let child_regs: &[RegionId] = match &func.nodes[nid].op {
                    Op::Gamma { branches, .. } => branches,
                    Op::Theta { body, .. } => std::slice::from_ref(body),
                    _ => &[],
                };
                for &cr in child_regs {
                    let g_cr_end = reg_end.get(cr).copied().unwrap_or(g_use_pos);
                    for &outer in &outer_memo[cr] {
                        if outer < n {
                            if pos[outer].0 == reg.id {
                                last_use[outer] = last_use[outer].max(use_pos);
                            }
                            global_last_use[outer] =
                                global_last_use[outer].max(g_cr_end).max(g_use_pos);
                        }
                    }
                }
            }
            let end_pos = reg.nodes.len() + 1;
            let g_end = reg_end.get(reg.id).copied().unwrap_or(0).saturating_add(1);
            for &g_id in reg.proof_guards.values() {
                if g_id < n {
                    if pos[g_id].0 == reg.id {
                        last_use[g_id] = last_use[g_id].max(end_pos);
                    }
                    global_last_use[g_id] = global_last_use[g_id].max(g_end);
                }
            }
            for &res_id in &reg.results {
                if res_id < n {
                    if pos[res_id].0 == reg.id {
                        last_use[res_id] = last_use[res_id].max(end_pos);
                    }
                    global_last_use[res_id] = global_last_use[res_id].max(g_end);
                }
            }
        }
        Self {
            pos,
            last_use,
            topo_order,
            global_last_use,
        }
    }

    #[inline]
    pub(crate) fn total_span(&self, nid: NodeId) -> usize {
        let def_pos = self.pos.get(nid).map_or(0, |&(_, p)| p);
        let lu = self.last_use.get(nid).copied().unwrap_or(0);
        lu.saturating_sub(def_pos)
    }

    #[inline]
    pub(crate) fn topo_order(&self) -> &[NodeId] {
        &self.topo_order
    }

    #[inline]
    pub(crate) fn global_last_use(&self, nid: NodeId) -> usize {
        self.global_last_use.get(nid).copied().unwrap_or(0)
    }
}

fn pick_best_candidate(
    liveness: &LivenessGraph,
    conflict_nodes: &[NodeId],
    fallback_nodes: &[NodeId],
    allow_fallback: bool,
    mut score: impl FnMut(NodeId) -> Option<(u8, usize)>,
) -> Option<NodeId> {
    let mut scan = |nodes: &[NodeId]| -> Option<NodeId> {
        let mut best: Option<((u8, usize, usize, NodeId), NodeId)> = None;
        for &n in nodes {
            if let Some((primary, secondary)) = score(n) {
                let deg = liveness.active_deg[n] as usize;
                let key = (primary, usize::MAX - deg, secondary, n);
                if best.is_none_or(|(bk, _)| key < bk) {
                    best = Some((key, n));
                }
            }
        }
        best.map(|(_, n)| n)
    };
    scan(conflict_nodes).or_else(|| {
        if allow_fallback {
            scan(fallback_nodes)
        } else {
            None
        }
    })
}

/// Selects a cold-only GPR node to spill to a stack slot using active degree
/// primary ordering with total live-span secondary tie-break. Returns `None`
/// if all conflicting candidates are hot (`ThetaBody`) or unspillable, forcing
/// fail-closed `DangerSignal::RegisterSpill`.
pub(crate) fn pick_cold_spill_candidate(
    func: &Function,
    liveness: &LivenessGraph,
    conflict_nodes: &[NodeId],
    excluded: &[bool],
    hot_nodes: &[bool],
    unspillable: &[bool],
    allow_global_fallback: bool,
    belady: Option<&BeladySpillTable>,
) -> Option<NodeId> {
    let allow_fallback = allow_global_fallback && !conflict_nodes.iter().any(|&n| hot_nodes[n]);
    pick_best_candidate(
        liveness,
        conflict_nodes,
        &liveness.nodes_by_class[0],
        allow_fallback,
        |n| {
            is_cold_spillable_fast(n, excluded, unspillable).then(|| {
                let span = belady.map_or(0, |b| b.total_span(n));
                (
                    u8::from(func.nodes[n].region != func.root_region),
                    usize::MAX - span,
                )
            })
        },
    )
}

/// Finalizes cold stack-slot assignments, SysV 16-byte aligned `frame_bytes`,
/// `spills`, and `hot_spills == 0` in `reg_map`.
pub(crate) fn finalize_cold_stack_slots(
    reg_map: &mut RegMap,
    spilled: &BTreeSet<NodeId>,
    spill_scratch_1: Option<PhysReg>,
) {
    reg_map.stack_slots.clear();
    for (slot_idx, &nid) in spilled.iter().enumerate() {
        reg_map.stack_slots.insert(nid, slot_idx as u16);
    }
    let count = reg_map.stack_slots.len();
    reg_map.spills = count;
    reg_map.hot_spills = 0;
    reg_map.frame_bytes = if count == 0 {
        0
    } else {
        (((count as u32) * 8 + 15) / 16) * 16
    };
    if count > 0 {
        if let Some(s1) = spill_scratch_1
            && reg_map.profile.is_callee_saved(s1)
            && !reg_map.callee_saved.contains(&s1)
        {
            reg_map.callee_saved.push(s1);
            reg_map
                .callee_saved
                .sort_by_key(|r| (r.class as u8, r.index));
        }
        if let Some(s0) = reg_map.scratch_gpr
            && reg_map.profile.is_callee_saved(s0)
            && !reg_map.callee_saved.contains(&s0)
        {
            reg_map.callee_saved.push(s0);
            reg_map
                .callee_saved
                .sort_by_key(|r| (r.class as u8, r.index));
        }
    }
}

/// O(V + E) Maximum Cardinality Search using a dense `Vec`-indexed bucket queue.
pub(crate) fn maximum_cardinality_peo(
    num_nodes: usize,
    nodes: &[NodeId],
    adj: &[Vec<NodeId>],
) -> Vec<NodeId> {
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut in_class = vec![false; num_nodes];
    let mut visited = vec![false; num_nodes];
    let mut weight = vec![0usize; num_nodes];
    let mut buckets: Vec<Vec<NodeId>> = vec![Vec::with_capacity(nodes.len())];
    for &n in nodes.iter().rev() {
        in_class[n] = true;
        buckets[0].push(n);
    }
    let mut max_w = 0usize;
    let mut peo = Vec::with_capacity(nodes.len());

    while peo.len() < nodes.len() {
        while max_w > 0 && buckets[max_w].is_empty() {
            max_w -= 1;
        }
        let Some(v) = buckets[max_w].pop() else {
            break;
        };
        if visited[v] {
            continue;
        }
        visited[v] = true;
        peo.push(v);
        for &u in &adj[v] {
            if in_class[u] && !visited[u] {
                let w = weight[u] + 1;
                weight[u] = w;
                if w >= buckets.len() {
                    buckets.resize_with(w + 1, Vec::new);
                }
                buckets[w].push(u);
                if w > max_w {
                    max_w = w;
                }
            }
        }
    }
    peo
}

#[inline]
fn reg_bit(reg: PhysReg) -> u64 {
    1u64 << (reg.index & 63)
}

fn propagate_return_abi_prefs(
    func: &Function,
    liveness: &LivenessGraph,
    abi_prefs: &[Vec<PhysReg>],
) -> Vec<Option<usize>> {
    let mut soft: Vec<Option<usize>> = vec![None; liveness.num_nodes];
    let has_ret_prefs = func.regions[func.root_region]
        .results
        .iter()
        .any(|&r| !abi_prefs[r].is_empty());
    if !has_ret_prefs {
        return soft;
    }
    let mut seen = vec![0u32; liveness.num_nodes];
    let mut stamp = 0u32;
    let mut queue = Vec::new();
    for &res_id in &func.regions[func.root_region].results {
        if abi_prefs[res_id].is_empty() {
            continue;
        }
        stamp += 1;
        seen[res_id] = stamp;
        queue.clear();
        queue.push(res_id);
        while let Some(cur) = queue.pop() {
            for &prev in &liveness.coalesce_prefs[cur] {
                if seen[prev] == stamp || !abi_prefs[prev].is_empty() {
                    continue;
                }
                seen[prev] = stamp;
                let interferes_seed = liveness.adj[res_id].binary_search(&prev).is_ok();
                let interferes_cur = liveness.adj[cur].binary_search(&prev).is_ok();
                if !interferes_seed && !interferes_cur {
                    if soft[prev].is_none() {
                        soft[prev] = Some(res_id);
                    }
                    queue.push(prev);
                }
            }
        }
    }
    soft
}

/// Precomputed MCS PEO and ABI preference masks for one register class.
/// By the Chordal Graph Theorem, removing any spilled subset preserves the PEO property.
pub(crate) struct ClassColorPlan {
    pub(crate) peo: Vec<NodeId>,
    pub(crate) soft_abi_prefs: Vec<Option<usize>>,
    pub(crate) node_pref_mask: Vec<u64>,
    pub(crate) hard_pref_mask: Vec<u64>,
    pub(crate) root_param_pins: Vec<(NodeId, PhysReg)>,
}

pub(crate) fn prepare_class_color_plan(
    func: &Function,
    liveness: &LivenessGraph,
    class: RegClass,
    abi_prefs: &[Vec<PhysReg>],
) -> ClassColorPlan {
    let nodes = &liveness.nodes_by_class[LivenessGraph::class_idx(class)];
    let peo = maximum_cardinality_peo(liveness.num_nodes, nodes, &liveness.adj);
    let soft_abi_prefs = propagate_return_abi_prefs(func, liveness, abi_prefs);
    let mut node_pref_mask = vec![0u64; liveness.num_nodes];
    let mut hard_pref_mask = vec![0u64; liveness.num_nodes];
    for &u in nodes {
        let mut hard_mask = 0u64;
        for &r in &abi_prefs[u] {
            hard_mask |= reg_bit(r);
        }
        let mut mask = hard_mask;
        if let Some(seed) = soft_abi_prefs[u] {
            for &r in &abi_prefs[seed] {
                mask |= reg_bit(r);
            }
        }
        hard_pref_mask[u] = hard_mask;
        node_pref_mask[u] = mask;
    }
    let mut root_param_pins = Vec::new();
    if class == RegClass::Vec {
        for &arg_id in &func.regions[func.root_region].arguments {
            if let Op::RegionArg { index, .. } = func.nodes[arg_id].op
                && func.params.get(index).and_then(|p| p.buf).is_none()
                && node_reg_class(func, arg_id) == Some(RegClass::Vec)
                && let Some(&home) = abi_prefs.get(arg_id).and_then(|p| p.first())
                && home.class == RegClass::Vec
                && home.index < 8
            {
                root_param_pins.push((arg_id, home));
            }
        }
    }
    ClassColorPlan {
        peo,
        soft_abi_prefs,
        node_pref_mask,
        hard_pref_mask,
        root_param_pins,
    }
}

#[inline]
pub(crate) fn reg_pool_mask(pool: &[PhysReg]) -> u64 {
    let mut pool_mask = 0u64;
    for &r in pool {
        pool_mask |= reg_bit(r);
    }
    pool_mask
}

fn pick_coalesce_or_soft_reg(
    liveness: &LivenessGraph,
    plan: &ClassColorPlan,
    abi_prefs: &[Vec<PhysReg>],
    colors: &[Option<PhysReg>],
    v: NodeId,
    masks: [u64; 3],
    respect_reserved: bool,
) -> Option<PhysReg> {
    let [forbidden_mask, pool_mask, reserved_mask] = masks;
    let ok = |reg: PhysReg| -> bool {
        let bit = reg_bit(reg);
        (forbidden_mask & bit) == 0
            && (pool_mask & bit) != 0
            && (!respect_reserved || (reserved_mask & bit) == 0)
    };
    for &p in &liveness.coalesce_prefs[v] {
        if let Some(pref_reg) = colors[p]
            && ok(pref_reg)
        {
            return Some(pref_reg);
        }
    }
    if let Some(seed) = plan.soft_abi_prefs[v] {
        for &pref_reg in &abi_prefs[seed] {
            if ok(pref_reg) {
                return Some(pref_reg);
            }
        }
    }
    None
}

pub(crate) fn try_pick_reg_for_node(
    profile: ArchProfile,
    liveness: &LivenessGraph,
    plan: &ClassColorPlan,
    excluded: &[bool],
    pool: &[PhysReg],
    pool_mask: u64,
    abi_prefs: &[Vec<PhysReg>],
    colors: &[Option<PhysReg>],
    v: NodeId,
) -> Option<PhysReg> {
    let mut forbidden_mask = 0u64;
    let mut reserved_mask = 0u64;
    let mut hard_reserved_mask = 0u64;
    for &u in &liveness.adj[v] {
        if excluded[u] {
            continue;
        }
        if let Some(c) = colors[u] {
            forbidden_mask |= reg_bit(c);
        } else {
            reserved_mask |= plan.node_pref_mask[u];
            hard_reserved_mask |= plan.hard_pref_mask[u];
        }
    }

    for &pref_reg in &abi_prefs[v] {
        let bit = reg_bit(pref_reg);
        if (forbidden_mask & bit) == 0 && (pool_mask & bit) != 0 {
            return Some(pref_reg);
        }
    }
    let soft_masks = [forbidden_mask, pool_mask, hard_reserved_mask];
    if let Some(reg) =
        pick_coalesce_or_soft_reg(liveness, plan, abi_prefs, colors, v, soft_masks, true)
    {
        return Some(reg);
    }
    if let Some(reg) = pool.iter().copied().find(|&r| {
        let bit = reg_bit(r);
        (forbidden_mask & bit) == 0 && !profile.is_callee_saved(r) && (reserved_mask & bit) == 0
    }) {
        return Some(reg);
    }
    if let Some(reg) =
        pick_coalesce_or_soft_reg(liveness, plan, abi_prefs, colors, v, soft_masks, false)
    {
        return Some(reg);
    }
    pool.iter()
        .copied()
        .find(|&r| (forbidden_mask & reg_bit(r)) == 0)
}

pub(crate) fn collect_conflict_clique(
    liveness: &LivenessGraph,
    excluded: &[bool],
    colors: &[Option<PhysReg>],
    v: NodeId,
) -> Vec<NodeId> {
    let mut clique: Vec<NodeId> = vec![v];
    for &u in &liveness.adj[v] {
        if !excluded[u] && colors[u].is_some() {
            clique.push(u);
        }
    }
    clique
}

pub(crate) fn color_class_with_plan(
    profile: ArchProfile,
    liveness: &LivenessGraph,
    plan: &ClassColorPlan,
    excluded: &[bool],
    pool: &[PhysReg],
    abi_prefs: &[Vec<PhysReg>],
) -> Result<Vec<(NodeId, PhysReg)>, Vec<NodeId>> {
    let mut colors: Vec<Option<PhysReg>> = vec![None; liveness.num_nodes];
    let mut colored_pairs = Vec::with_capacity(plan.peo.len());
    let pool_mask = reg_pool_mask(pool);

    for &(v, home) in &plan.root_param_pins {
        if v >= excluded.len() || excluded[v] || colors[v].is_some() {
            continue;
        }
        let bit = reg_bit(home);
        if (pool_mask & bit) == 0 {
            continue;
        }
        let conflict = liveness.adj[v]
            .iter()
            .any(|&u| !excluded[u] && colors[u] == Some(home));
        if !conflict {
            colors[v] = Some(home);
            colored_pairs.push((v, home));
        }
    }

    for &v in &plan.peo {
        if excluded[v] || colors[v].is_some() {
            continue;
        }
        if let Some(reg) = try_pick_reg_for_node(
            profile, liveness, plan, excluded, pool, pool_mask, abi_prefs, &colors, v,
        ) {
            colors[v] = Some(reg);
            colored_pairs.push((v, reg));
        } else {
            return Err(collect_conflict_clique(liveness, excluded, &colors, v));
        }
    }

    Ok(colored_pairs)
}

pub(crate) fn is_clique(liveness: &LivenessGraph, nodes: &[NodeId]) -> bool {
    for (i, &a) in nodes.iter().enumerate() {
        for &b in &nodes[i + 1..] {
            if a == b || liveness.adj[a].binary_search(&b).is_err() {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if `color_class` on `liveness` fails at a vertex `v` whose
/// colored neighbors contain a clique of size `pool.len() + 1`, proving no
/// valid `pool.len()`-coloring exists for any superset of `liveness`.
pub(crate) fn fails_with_proven_clique(
    liveness: &LivenessGraph,
    class: RegClass,
    pool: &[PhysReg],
) -> bool {
    let nodes = &liveness.nodes_by_class[LivenessGraph::class_idx(class)];
    if nodes.len() <= pool.len() {
        return false;
    }
    let peo = maximum_cardinality_peo(liveness.num_nodes, nodes, &liveness.adj);
    let mut colors: Vec<Option<PhysReg>> = vec![None; liveness.num_nodes];
    let mut pool_mask = 0u64;
    for &r in pool {
        pool_mask |= reg_bit(r);
    }
    for &v in &peo {
        let mut forbidden_mask = 0u64;
        for &u in &liveness.adj[v] {
            if let Some(c) = colors[u] {
                forbidden_mask |= reg_bit(c);
            }
        }
        let chosen = pool
            .iter()
            .copied()
            .find(|&r| (forbidden_mask & reg_bit(r)) == 0);
        if let Some(reg) = chosen {
            colors[v] = Some(reg);
        } else {
            let mut witness: Vec<NodeId> = Vec::with_capacity(pool.len() + 1);
            witness.push(v);
            let mut seen_colors = 0u64;
            for &u in &liveness.adj[v] {
                if let Some(c) = colors[u] {
                    let bit = reg_bit(c);
                    if (pool_mask & bit) != 0 && (seen_colors & bit) == 0 {
                        seen_colors |= bit;
                        witness.push(u);
                    }
                }
            }
            return witness.len() > pool.len() && is_clique(liveness, &witness);
        }
    }
    false
}

#[inline]
fn is_scalar_int_non_float(ty: ElemTy) -> bool {
    !matches!(ty, ElemTy::F32 | ElemTy::Ptr | ElemTy::MemToken)
}

fn is_const_imm_chain(func: &Function, nid: NodeId, requires_reg: &[bool], depth: u8) -> bool {
    if depth == 0 || requires_reg[nid] {
        return false;
    }
    let ty = func.nodes[nid].ty;
    if !is_scalar_int_non_float(ty) {
        return false;
    }
    match func.nodes[nid].op {
        Op::ConstInt(_) => true,
        Op::SliceLen(buf) => func
            .bufs
            .get(usize::from(buf))
            .is_some_and(|b| b.known_len().is_some() || b.lanes > 0),
        Op::Cast { val, to, .. } => {
            is_scalar_int_non_float(to)
                && is_scalar_int_non_float(func.nodes[val].ty)
                && is_const_imm_chain(func, val, requires_reg, depth - 1)
        }
        Op::BitNot(a) | Op::Neg(a) | Op::Popcnt(a) | Op::Tzcnt(a) | Op::Lzcnt(a) | Op::Abs(a) => {
            is_const_imm_chain(func, a, requires_reg, depth - 1)
        }
        Op::Cmp(_, a, b)
        | Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Min(a, b)
        | Op::Max(a, b) => {
            is_const_imm_chain(func, a, requires_reg, depth - 1)
                && is_const_imm_chain(func, b, requires_reg, depth - 1)
        }
        _ => false,
    }
}

pub(crate) fn pick_remat_candidate(
    liveness: &LivenessGraph,
    class: RegClass,
    conflict_nodes: &[NodeId],
    excluded: &[bool],
    remat_costs: &[Option<u8>],
    allow_global_fallback: bool,
) -> Option<NodeId> {
    pick_best_candidate(
        liveness,
        conflict_nodes,
        &liveness.nodes_by_class[LivenessGraph::class_idx(class)],
        allow_global_fallback,
        |n| {
            (!excluded[n])
                .then(|| remat_costs[n].map(|c| (c, 0)))
                .flatten()
        },
    )
}

/// Pins up to 8 root scalar `Vec` parameter nodes onto their SysV `xmm0..xmm7` homes.
#[cfg(test)]
pub(crate) fn assign_root_vec_homes(params: &[NodeId], reg_map: &mut RegMap) -> bool {
    if params.is_empty() {
        return false;
    }
    let limit = params.len().min(8);
    for (i, &nid) in params[..limit].iter().enumerate() {
        if params[..i].contains(&nid) {
            return false;
        }
    }
    for (i, &nid) in params[..limit].iter().enumerate() {
        reg_map.assignments.insert(nid, PhysReg::vec(i as u8));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_vec_home_assignment_laws() {
        let mut rm = RegMap::default();
        assert!(!assign_root_vec_homes(&[], &mut rm));
        assert!(!assign_root_vec_homes(&[1, 2, 1], &mut rm));
        let params5 = [10, 11, 12, 13, 14];
        assert!(assign_root_vec_homes(&params5, &mut rm));
        for (i, &nid) in params5.iter().enumerate() {
            assert_eq!(rm.assignments.get(&nid), Some(&PhysReg::vec(i as u8)));
        }
        let mut rm10 = RegMap::default();
        let params10: Vec<NodeId> = (0..10).collect();
        assert!(assign_root_vec_homes(&params10, &mut rm10));
        for i in 0..8 {
            assert_eq!(rm10.assignments.get(&i), Some(&PhysReg::vec(i as u8)));
        }
        assert!(!rm10.assignments.contains_key(&8));
        assert!(!rm10.assignments.contains_key(&9));
    }
}
