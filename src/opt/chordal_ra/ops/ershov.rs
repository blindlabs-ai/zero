//! Sethi-Ullman / Ershov pure DAG scheduling, pressure-aware offset
//! sink-to-use, and outer-to-inner invariant deduplication for pre-RA
//! register pressure collapse.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, ElemTy, Function, NodeId, Op, RegClass, RegMap, RegionId, RegionKind,
};
use crate::opt::ir_util::remap_op_ids;

use super::abi::{is_register_allocated_def_static, node_reg_class, setup_abi_and_pools};
use super::theta_pack::{dedup_region_invariants, prune_invariant_passthroughs_status};

/// Returns `true` when `op` is a region-internal control or memory-mutating barrier
/// whose relative order with other barriers and `Load` epochs must be preserved.
#[inline]
fn is_schedule_barrier(op: &Op) -> bool {
    !op.is_pure()
        && !matches!(
            op,
            Op::Load { .. } | Op::BoundsCheck { .. } | Op::RegionArg { .. } | Op::Project { .. }
        )
}

/// Computes the Sethi-Ullman / Ershov register-need number for every node in `region`.
#[must_use]
pub fn compute_region_ershov_numbers(func: &Function, region: RegionId) -> Vec<u32> {
    let n = func.nodes.len();
    let mut ershov = vec![0u32; n];
    let reg = &func.regions[region];
    let mut in_reg_nodes = vec![false; n];
    for &nid in &reg.nodes {
        in_reg_nodes[nid] = true;
    }
    let mut ops = Vec::new();
    let mut child_e: Vec<u32> = Vec::new();
    for &nid in &reg.nodes {
        let op = &func.nodes[nid].op;
        if matches!(
            op,
            Op::ConstInt(_)
                | Op::ConstF32(_)
                | Op::ConstF64(_)
                | Op::BufPtr(_)
                | Op::SliceLen(_)
                | Op::MemInit
        ) {
            ershov[nid] = 0;
            continue;
        }
        if matches!(op, Op::Load { .. } | Op::Project { .. }) {
            ershov[nid] = 1;
            continue;
        }
        ops.clear();
        op.operands(&mut ops);
        child_e.clear();
        for &dep in &ops {
            if func.nodes[dep].ty.is_mem_token() {
                continue;
            }
            let e = if in_reg_nodes[dep] {
                ershov[dep]
            } else if matches!(
                func.nodes[dep].op,
                Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_) | Op::BufPtr(_)
            ) {
                0
            } else {
                1
            };
            child_e.push(e);
        }
        ershov[nid] = match child_e.as_slice() {
            [] => 1,
            [a] => (*a).max(1),
            [a, b] => {
                if *a == *b {
                    (*a + 1).max(1)
                } else {
                    (*a).max(*b).max(1)
                }
            }
            _ => {
                child_e.sort_unstable_by(|x, y| y.cmp(x));
                let mut best = 1u32;
                for (idx, &val) in child_e.iter().enumerate() {
                    best = best.max(val.saturating_add(idx as u32));
                }
                best
            }
        };
    }
    ershov
}

fn collect_subtree_outer_refs(
    func: &Function,
    rid: RegionId,
    in_reg: &[bool],
    out: &mut Vec<NodeId>,
) {
    let mut stack = vec![rid];
    let mut ops = Vec::new();
    while let Some(cur_r) = stack.pop() {
        let reg = &func.regions[cur_r];
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if op_id < in_reg.len() && in_reg[op_id] {
                    out.push(op_id);
                }
            }
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => stack.extend(branches.iter().copied()),
                Op::Theta { body, .. } => stack.push(*body),
                _ => {}
            }
        }
        for &res_id in &reg.results {
            if res_id < in_reg.len() && in_reg[res_id] {
                out.push(res_id);
            }
        }
        for &guard_id in reg.proof_guards.values() {
            if guard_id < in_reg.len() && in_reg[guard_id] {
                out.push(guard_id);
            }
        }
    }
}

#[inline]
fn dynamic_avail_gprs(func: &Function) -> usize {
    setup_abi_and_pools(func, ArchProfile::X86_64Avx2, &mut RegMap::default())
        .map_or(12, |a| a.gpr_pool.len())
}

/// Schedules `region.nodes` via demand-driven Sethi-Ullman / Ershov postorder
/// (heaviest-Ershov subtree first) within barrier-bounded epochs, sinking pure
/// definitions directly to their uses without crossing barriers or altering `NodeId`s.
pub fn schedule_region_ershov(func: &mut Function, region: RegionId) {
    let _ = schedule_region_ershov_status(func, region, dynamic_avail_gprs(func));
}

fn schedule_region_ershov_status(func: &mut Function, region: RegionId, avail_gprs: usize) -> bool {
    if func.regions[region].nodes.len() <= 1 {
        return false;
    }
    let orig_nodes = func.regions[region].nodes.clone();
    let has_host_effect = orig_nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::HostEffect { .. }));
    let ershov = compute_region_ershov_numbers(func, region);
    let num_nodes = func.nodes.len();
    let mut in_reg = vec![false; num_nodes];
    let mut orig_pos = vec![usize::MAX; num_nodes];
    for (idx, &nid) in orig_nodes.iter().enumerate() {
        in_reg[nid] = true;
        orig_pos[nid] = idx;
    }

    let mut epoch_of = vec![0usize; num_nodes];
    let mut barriers: Vec<NodeId> = Vec::new();
    let mut cur_epoch = 0usize;
    for &nid in &orig_nodes {
        epoch_of[nid] = cur_epoch;
        if is_schedule_barrier(&func.nodes[nid].op) {
            barriers.push(nid);
            cur_epoch += 1;
        }
    }

    let mut epoch_pinned: Vec<Vec<NodeId>> = vec![Vec::new(); barriers.len() + 1];
    let mut has_user = vec![false; num_nodes];
    let mut tmp_ops = Vec::new();
    for &nid in &orig_nodes {
        tmp_ops.clear();
        func.nodes[nid].op.operands(&mut tmp_ops);
        for &op_id in &tmp_ops {
            if op_id < num_nodes {
                has_user[op_id] = true;
            }
        }
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                tmp_ops.clear();
                for &br in branches {
                    collect_subtree_outer_refs(func, br, &in_reg, &mut tmp_ops);
                }
                for &op_id in &tmp_ops {
                    has_user[op_id] = true;
                }
            }
            Op::Theta { body, .. } => {
                tmp_ops.clear();
                collect_subtree_outer_refs(func, *body, &in_reg, &mut tmp_ops);
                for &op_id in &tmp_ops {
                    has_user[op_id] = true;
                }
            }
            _ => {}
        }
    }
    for &res_id in &func.regions[region].results {
        if res_id < num_nodes {
            has_user[res_id] = true;
        }
    }
    for &guard_id in func.regions[region].proof_guards.values() {
        if guard_id < num_nodes {
            has_user[guard_id] = true;
        }
    }

    for &nid in &orig_nodes {
        let op = &func.nodes[nid].op;
        if matches!(op, Op::BoundsCheck { .. } | Op::Load { .. }) || !has_user[nid] {
            epoch_pinned[epoch_of[nid]].push(nid);
        }
    }

    let mut use_counts = vec![0usize; num_nodes];
    let mut pure_epoch_consumers: Vec<Vec<(NodeId, Vec<NodeId>)>> =
        vec![Vec::new(); barriers.len() + 1];
    for &nid in &orig_nodes {
        tmp_ops.clear();
        func.nodes[nid].op.operands(&mut tmp_ops);
        if let Some(&g_id) = func.regions[region].proof_guards.get(&nid) {
            tmp_ops.push(g_id);
        }
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_subtree_outer_refs(func, br, &in_reg, &mut tmp_ops);
                }
            }
            Op::Theta { body, .. } => {
                collect_subtree_outer_refs(func, *body, &in_reg, &mut tmp_ops);
            }
            _ => {}
        }
        tmp_ops.sort_unstable();
        tmp_ops.dedup();
        for &d in &tmp_ops {
            if d < num_nodes {
                use_counts[d] += 1;
            }
        }
        if func.nodes[nid].op.is_pure() && !is_schedule_barrier(&func.nodes[nid].op) {
            pure_epoch_consumers[epoch_of[nid]].push((nid, tmp_ops.clone()));
        }
    }
    for &res_id in &func.regions[region].results {
        if res_id < num_nodes {
            use_counts[res_id] += 1;
        }
    }

    let mut visited = vec![false; num_nodes];
    let mut scheduled = Vec::with_capacity(orig_nodes.len());
    let mut projects_by_owner: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    if !barriers.is_empty() {
        for &nid in &orig_nodes {
            if let Op::Project { owner, .. } = func.nodes[nid].op {
                projects_by_owner.entry(owner).or_default().push(nid);
            }
        }
    }

    struct DemandCtx<'a> {
        func: &'a Function,
        in_reg: &'a [bool],
        orig_pos: &'a [usize],
        ershov: &'a [u32],
        proof_guards: &'a BTreeMap<NodeId, NodeId>,
    }

    fn emit_demand(
        ctx: &DemandCtx<'_>,
        visited: &mut [bool],
        scheduled: &mut Vec<NodeId>,
        nid: NodeId,
    ) {
        let mut stack: Vec<(NodeId, bool)> = vec![(nid, false)];
        let mut deps = Vec::new();
        let mut local_deps = Vec::new();
        while let Some((cur, post)) = stack.pop() {
            if visited[cur] {
                continue;
            }
            if post {
                visited[cur] = true;
                scheduled.push(cur);
                continue;
            }
            stack.push((cur, true));
            deps.clear();
            ctx.func.nodes[cur].op.operands(&mut deps);
            if let Some(&g_id) = ctx.proof_guards.get(&cur) {
                deps.push(g_id);
            }
            match &ctx.func.nodes[cur].op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        collect_subtree_outer_refs(ctx.func, br, ctx.in_reg, &mut deps);
                    }
                }
                Op::Theta { body, .. } => {
                    collect_subtree_outer_refs(ctx.func, *body, ctx.in_reg, &mut deps);
                }
                _ => {}
            }
            local_deps.clear();
            for &d in &deps {
                if ctx.in_reg[d] && !visited[d] {
                    local_deps.push(d);
                }
            }
            local_deps.sort_unstable();
            local_deps.dedup();
            local_deps.sort_unstable_by(|&a, &b| {
                let a_mem = ctx.func.nodes[a].ty.is_mem_token();
                let b_mem = ctx.func.nodes[b].ty.is_mem_token();
                a_mem
                    .cmp(&b_mem)
                    .then_with(|| ctx.ershov[a].cmp(&ctx.ershov[b]))
                    .then_with(|| ctx.orig_pos[b].cmp(&ctx.orig_pos[a]))
            });
            stack.extend(local_deps.iter().copied().map(|d| (d, false)));
        }
    }

    let dctx = DemandCtx {
        func,
        in_reg: &in_reg,
        orig_pos: &orig_pos,
        ershov: &ershov,
        proof_guards: &func.regions[region].proof_guards,
    };

    let results = func.regions[region].results.clone();
    let collect_local_deps = |nid: NodeId| -> Vec<NodeId> {
        let mut deps = Vec::new();
        dctx.func.nodes[nid].op.operands(&mut deps);
        if let Some(&g_id) = dctx.proof_guards.get(&nid) {
            deps.push(g_id);
        }
        match &dctx.func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_subtree_outer_refs(dctx.func, br, dctx.in_reg, &mut deps);
                }
            }
            Op::Theta { body, .. } => {
                collect_subtree_outer_refs(dctx.func, *body, dctx.in_reg, &mut deps);
            }
            _ => {}
        }
        let mut local_deps: Vec<NodeId> = deps.into_iter().filter(|&d| dctx.in_reg[d]).collect();
        local_deps.sort_unstable();
        local_deps.dedup();
        local_deps.sort_unstable_by(|&a, &b| {
            let a_mem = dctx.func.nodes[a].ty.is_mem_token();
            let b_mem = dctx.func.nodes[b].ty.is_mem_token();
            b_mem
                .cmp(&a_mem)
                .then_with(|| dctx.ershov[b].cmp(&dctx.ershov[a]))
                .then_with(|| dctx.orig_pos[a].cmp(&dctx.orig_pos[b]))
        });
        local_deps
    };

    for (ep_idx, pinned) in epoch_pinned.iter().enumerate() {
        if let Some(&b_nid) = barriers.get(ep_idx) {
            for dep in collect_local_deps(b_nid) {
                if !visited[dep] {
                    emit_demand(&dctx, &mut visited, &mut scheduled, dep);
                }
            }
            for &nid in pinned {
                if in_reg[nid] && !visited[nid] {
                    emit_demand(&dctx, &mut visited, &mut scheduled, nid);
                }
            }
            if in_reg[b_nid] && !visited[b_nid] {
                emit_demand(&dctx, &mut visited, &mut scheduled, b_nid);
            }
            if let Some(projs) = projects_by_owner.get(&b_nid) {
                for &pid in projs {
                    if in_reg[pid] && !visited[pid] {
                        visited[pid] = true;
                        scheduled.push(pid);
                    }
                }
            }
            if matches!(func.nodes[b_nid].op, Op::HostEffect { .. })
                && let Some(next_consumers) = pure_epoch_consumers.get(ep_idx + 1)
            {
                let mut host_outs = Vec::new();
                if !func.nodes[b_nid].ty.is_mem_token() && use_counts[b_nid] == 1 {
                    host_outs.push(b_nid);
                }
                if let Some(projs) = projects_by_owner.get(&b_nid) {
                    for &pid in projs {
                        if !func.nodes[pid].ty.is_mem_token() && use_counts[pid] == 1 {
                            host_outs.push(pid);
                        }
                    }
                }
                if !host_outs.is_empty() {
                    for (cid, c_deps) in next_consumers {
                        if visited[*cid] {
                            continue;
                        }
                        let uses_host_out = c_deps.iter().any(|d| host_outs.contains(d));
                        let ready = c_deps
                            .iter()
                            .all(|&d| !in_reg[d] || visited[d] || ershov[d] == 0);
                        if uses_host_out && ready {
                            emit_demand(&dctx, &mut visited, &mut scheduled, *cid);
                        }
                    }
                }
            }
        } else {
            for &nid in pinned {
                if in_reg[nid] && !visited[nid] {
                    emit_demand(&dctx, &mut visited, &mut scheduled, nid);
                }
            }
            for &res_id in &results {
                if res_id < num_nodes && in_reg[res_id] && !visited[res_id] {
                    emit_demand(&dctx, &mut visited, &mut scheduled, res_id);
                }
            }
        }
    }
    for &nid in &orig_nodes {
        if !visited[nid] {
            emit_demand(&dctx, &mut visited, &mut scheduled, nid);
        }
    }
    if scheduled.len() == orig_nodes.len() && scheduled != orig_nodes {
        let peak_after = peak_region_gprs(func, region, &scheduled);
        let peak_before = peak_region_gprs(func, region, &orig_nodes);
        let accept = if has_host_effect {
            peak_after <= avail_gprs && peak_after <= peak_before
        } else {
            peak_after <= peak_before
        };
        if accept {
            func.regions[region].nodes = scheduled;
            return true;
        }
    }
    false
}

/// Computes the exact peak live GPR count (and per-position live GPR count) over
/// `nodes` in `O(|V|)` backward scan.
fn region_gpr_profile(func: &Function, region: RegionId, nodes: &[NodeId]) -> (usize, Vec<usize>) {
    let num_nodes = func.nodes.len();
    let Some(reg) = func.regions.get(region) else {
        return (0, Vec::new());
    };
    let is_gpr: Vec<bool> = (0..num_nodes)
        .map(|id| {
            is_register_allocated_def_static(func, id)
                && node_reg_class(func, id) == Some(RegClass::Gpr)
        })
        .collect();
    let all_mask = vec![true; num_nodes];
    let mut live = vec![false; num_nodes];
    let mut live_count = 0usize;
    for &res_id in &reg.results {
        if res_id < num_nodes && is_gpr[res_id] && !live[res_id] {
            live[res_id] = true;
            live_count += 1;
        }
    }
    let mut peak = live_count;
    let mut at_pos = vec![0usize; nodes.len()];
    let mut ops = Vec::new();
    for (idx, &nid) in nodes.iter().enumerate().rev() {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if live[nid] {
            live[nid] = false;
            live_count -= 1;
        }
        ops.clear();
        node.op.operands(&mut ops);
        if let Some(&g_id) = reg.proof_guards.get(&nid) {
            ops.push(g_id);
        }
        match &node.op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_subtree_outer_refs(func, br, &all_mask, &mut ops);
                }
            }
            Op::Theta { body, .. } => {
                collect_subtree_outer_refs(func, *body, &all_mask, &mut ops);
            }
            _ => {}
        }
        for &op_id in &ops {
            if op_id < num_nodes && is_gpr[op_id] && !live[op_id] {
                live[op_id] = true;
                live_count += 1;
            }
        }
        at_pos[idx] = live_count;
        peak = peak.max(live_count);
    }
    for &arg_id in &reg.arguments {
        if arg_id < num_nodes && is_gpr[arg_id] && !live[arg_id] {
            live[arg_id] = true;
            live_count += 1;
        }
    }
    (peak.max(live_count), at_pos)
}

fn peak_region_gprs(func: &Function, region: RegionId, nodes: &[NodeId]) -> usize {
    region_gpr_profile(func, region, nodes).0
}

/// Deduplicates outer values passed as invariant `Gamma` or `Theta` inputs so inner
/// regions read their local `RegionArg` instead of holding the outer node live across
/// the nested region boundary.
pub fn dedup_outer_to_inner_invariants(func: &mut Function, protected_nodes: Option<&[bool]>) {
    if func.regions.len() <= 1 {
        return;
    }
    let empty = BTreeMap::new();
    let _ = dedup_region_invariants(func, func.root_region, &empty, protected_nodes);
}

/// Clones multi-use pure `Add(base, ConstInt)` / `Sub(base, ConstInt)` offset nodes
/// so each `BoundsCheck` / `Load` / `Store` gets its own local offset, eliminating
/// cross-instruction offset interference.
fn is_sinkable_pure_or_ro_op(func: &Function, nid: NodeId) -> (bool, bool) {
    let node = &func.nodes[nid];
    if node.checked_overflow {
        return (false, false);
    }
    let is_int = matches!(
        node.ty,
        ElemTy::U8
            | ElemTy::I8
            | ElemTy::U16
            | ElemTy::I16
            | ElemTy::U32
            | ElemTy::I32
            | ElemTy::U64
            | ElemTy::I64
            | ElemTy::Bool
    );
    match node.op {
        Op::Add(a, b) | Op::Sub(a, b) => (
            is_int
                && (matches!(func.nodes[a].op, Op::ConstInt(_))
                    || matches!(func.nodes[b].op, Op::ConstInt(_))),
            false,
        ),
        _ => (false, false),
    }
}

/// Demand-clones cheap pure expressions (and same-epoch `ReadOnly` constant-index
/// loads) near their uses when crossing barrier epochs or under high pressure.
pub fn sink_pure_offsets_to_uses(
    func: &mut Function,
    region: RegionId,
    protected_nodes: Option<&[bool]>,
) {
    sink_pure_offsets_with_budget(func, region, dynamic_avail_gprs(func), protected_nodes);
}

fn sink_pure_offsets_with_budget(
    func: &mut Function,
    region: RegionId,
    avail_gprs: usize,
    protected_nodes: Option<&[bool]>,
) {
    let reg_nodes = func.regions[region].nodes.clone();
    let has_host_effect = reg_nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::HostEffect { .. }));
    let (peak_before, live_at_pos) = region_gpr_profile(func, region, &reg_nodes);
    let has_sinkable = reg_nodes
        .iter()
        .any(|&nid| is_sinkable_pure_or_ro_op(func, nid).0);
    if !has_sinkable {
        return;
    }
    let orig_nodes_len = func.nodes.len();
    let mut saved_user_ops: BTreeMap<NodeId, crate::ir::Op> = BTreeMap::new();
    let mut in_reg = BTreeSet::new();
    let mut pos_in_reg: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (idx, &nid) in reg_nodes.iter().enumerate() {
        in_reg.insert(nid);
        pos_in_reg.insert(nid, idx);
    }
    let mut outer_used = BTreeSet::new();
    let mut ops = Vec::new();
    for (rid, reg) in func.regions.iter().enumerate() {
        if rid == region {
            continue;
        }
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if in_reg.contains(&op_id) {
                    outer_used.insert(op_id);
                }
            }
        }
        for &res_id in &reg.results {
            if in_reg.contains(&res_id) {
                outer_used.insert(res_id);
            }
        }
    }

    let mut guards = BTreeSet::new();
    for (&op_id, &g) in &func.regions[region].proof_guards {
        guards.insert(op_id);
        guards.insert(g);
    }

    let mut uses_by_node: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for &nid in &reg_nodes {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if in_reg.contains(&op_id) {
                uses_by_node.entry(op_id).or_default().push(nid);
            }
        }
    }
    for &res_id in &func.regions[region].results {
        if in_reg.contains(&res_id) {
            outer_used.insert(res_id);
        }
    }

    let mut epoch_of: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut cur_ep = 0usize;
    for &nid in &reg_nodes {
        epoch_of.insert(nid, cur_ep);
        if is_schedule_barrier(&func.nodes[nid].op) {
            cur_ep += 1;
        }
    }

    let max_epochs = 6usize;
    let max_users = 4usize;
    let mut new_nodes_to_insert: Vec<(NodeId, NodeId)> = Vec::new();
    for &off_id in &reg_nodes {
        if outer_used.contains(&off_id)
            || guards.contains(&off_id)
            || protected_nodes.is_some_and(|p| p.get(off_id).copied().unwrap_or(false))
        {
            continue;
        }
        let (sinkable, same_epoch_only) = is_sinkable_pure_or_ro_op(func, off_id);
        if !sinkable {
            continue;
        }
        let is_zero_cost_const = matches!(
            func.nodes[off_id].op,
            Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_) | Op::SliceLen(_)
        );
        if is_zero_cost_const && has_host_effect {
            continue;
        }
        let Some(users) = uses_by_node.get(&off_id) else {
            continue;
        };
        if users.len() < 2 {
            continue;
        }
        if !is_zero_cost_const
            && has_host_effect
            && peak_before > avail_gprs
            && users.iter().any(|&uid| {
                pos_in_reg
                    .get(&uid)
                    .is_some_and(|&p| live_at_pos[p] > avail_gprs)
            })
        {
            continue;
        }
        let node = &func.nodes[off_id];
        let (op_clone, ty_clone, hint_clone) = (node.op.clone(), node.ty, node.domain_hint);
        let def_ep = epoch_of.get(&off_id).copied().unwrap_or(0);

        if !same_epoch_only {
            let mut by_epoch: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
            for &uid in users {
                let ep = epoch_of.get(&uid).copied().unwrap_or(0);
                by_epoch.entry(ep).or_default().push(uid);
            }
            if by_epoch.len() >= 2 && by_epoch.len() <= max_epochs {
                let first_ep = *by_epoch.keys().next().unwrap_or(&0);
                for (ep, ep_users) in by_epoch {
                    if ep == first_ep {
                        continue;
                    }
                    let eligible: Vec<NodeId> = ep_users
                        .into_iter()
                        .filter(|&uid| {
                            !protected_nodes.is_some_and(|p| p.get(uid).copied().unwrap_or(false))
                        })
                        .collect();
                    if eligible.is_empty() {
                        continue;
                    }
                    let clone_id = func.nodes.len();
                    func.nodes.push(crate::ir::Node {
                        id: clone_id,
                        region,
                        ty: ty_clone,
                        domain_hint: hint_clone,
                        checked_overflow: false,
                        op: op_clone.clone(),
                    });
                    let first_uid = eligible[0];
                    for uid in eligible {
                        saved_user_ops
                            .entry(uid)
                            .or_insert_with(|| func.nodes[uid].op.clone());
                        remap_op_ids(&mut func.nodes[uid].op, |id| {
                            if id == off_id { clone_id } else { id }
                        });
                    }
                    new_nodes_to_insert.push((first_uid, clone_id));
                }
                continue;
            }
        }

        if users.len() > max_users {
            continue;
        }
        let sink_users: Vec<NodeId> = users
            .iter()
            .copied()
            .filter(|&uid| {
                (!same_epoch_only || epoch_of.get(&uid).copied().unwrap_or(0) == def_ep)
                    && matches!(
                        func.nodes[uid].op,
                        Op::BoundsCheck { .. } | Op::Load { .. } | Op::Store { .. }
                    )
            })
            .collect();
        if sink_users.len() < 2 {
            continue;
        }
        for &user_id in &sink_users[1..] {
            if protected_nodes.is_some_and(|p| p.get(user_id).copied().unwrap_or(false)) {
                continue;
            }
            let clone_id = func.nodes.len();
            func.nodes.push(crate::ir::Node {
                id: clone_id,
                region,
                ty: ty_clone,
                domain_hint: hint_clone,
                checked_overflow: false,
                op: op_clone.clone(),
            });
            saved_user_ops
                .entry(user_id)
                .or_insert_with(|| func.nodes[user_id].op.clone());
            remap_op_ids(&mut func.nodes[user_id].op, |id| {
                if id == off_id { clone_id } else { id }
            });
            new_nodes_to_insert.push((user_id, clone_id));
        }
    }

    if !new_nodes_to_insert.is_empty() {
        let mut updated =
            Vec::with_capacity(func.regions[region].nodes.len() + new_nodes_to_insert.len());
        for &nid in &func.regions[region].nodes {
            for &(user_id, clone_id) in &new_nodes_to_insert {
                if user_id == nid {
                    updated.push(clone_id);
                }
            }
            updated.push(nid);
        }
        let peak_after = peak_region_gprs(func, region, &updated);
        let rollback = peak_after > peak_before || (has_host_effect && peak_after > avail_gprs);
        if rollback {
            func.nodes.truncate(orig_nodes_len);
            for (uid, orig_op) in saved_user_ops {
                func.nodes[uid].op = orig_op;
            }
            func.regions[region].nodes = reg_nodes;
        } else {
            func.regions[region].nodes = updated;
        }
    }
}

pub(crate) fn apply_pre_ra_collapse_status(
    func: &mut Function,
    protected_nodes: Option<&[bool]>,
    protected_regions: Option<&[bool]>,
) -> bool {
    if func.regions.len() == 1
        && func.regions[func.root_region].nodes.len() <= 14
        && peak_region_gprs(
            func,
            func.root_region,
            &func.regions[func.root_region].nodes,
        ) <= 10
    {
        return false;
    }
    let mut changed = false;
    if func.regions.len() > 1 {
        let empty = BTreeMap::new();
        if dedup_region_invariants(func, func.root_region, &empty, protected_nodes) {
            changed = true;
        }
        if prune_invariant_passthroughs_status(func, protected_nodes, protected_regions) {
            changed = true;
        }
    }
    let avail_gprs = dynamic_avail_gprs(func);
    for rid in 0..func.regions.len() {
        if matches!(
            func.regions[rid].kind,
            RegionKind::Root | RegionKind::ThetaBody { .. } | RegionKind::GammaBranch { .. }
        ) && !func.regions[rid]
            .nodes
            .iter()
            .any(|&nid| matches!(func.nodes[nid].op, Op::HostEffect { .. }))
        {
            let nodes_before = func.nodes.len();
            sink_pure_offsets_with_budget(func, rid, avail_gprs, protected_nodes);
            if func.nodes.len() != nodes_before {
                changed = true;
            }
            if schedule_region_ershov_status(func, rid, avail_gprs) {
                changed = true;
            }
        }
    }
    if super::simd_lane_pack::offload_high_pressure_scalars_to_vec(
        func,
        protected_nodes,
        protected_regions,
    ) {
        changed = true;
    }
    changed
}

/// Runs the full pre-RA pressure-collapse pipeline on `func`:
/// 1) outer-to-inner invariant deduplication,
/// 2) pure `Gamma` passthrough pruning,
/// 3) pressure-aware pure ALU offset sink-to-use,
/// 4) Sethi-Ullman / Ershov demand-driven scheduling.
pub fn apply_pre_ra_collapse(
    func: &mut Function,
    protected_nodes: Option<&[bool]>,
    protected_regions: Option<&[bool]>,
) {
    let _ = apply_pre_ra_collapse_status(func, protected_nodes, protected_regions);
}
