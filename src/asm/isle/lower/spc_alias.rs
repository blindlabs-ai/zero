//! Wizard-SPC constant hoisting, region bitmask helpers, and single-pass `ZeroDState` driver.

use std::collections::BTreeMap;

use crate::ir::{
    ArchProfile, DangerSignal, Function, Node, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    RegionId, RegionKind, SafetyWitness,
};

use super::super::lower_regions::sequentialize_parallel_moves_in_scope;
use super::super::regalloc::visit_region_uses;
use super::spc_verify::is_map_tcb_valid;
use super::types::GeneralLowerCtx;
use super::zerod_state::{ValLoc, ZeroDState};

pub(in super::super) struct SpcAliasPlan {
    pub work_map: RegMap,
    pub const_vals: Vec<Option<i64>>,
    pub aliases: BTreeMap<NodeId, PhysReg>,
    pub region_live_masks: Vec<(u32, u32, u32)>,
}

fn is_non_imm_constant_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Div(..)
            | Op::Rem(..)
            | Op::Min(..)
            | Op::Max(..)
            | Op::Select { .. }
            | Op::HostEffect { .. }
            | Op::Store { .. }
    )
}

fn is_non_comm_lhs_op(op: &Op, nid: NodeId) -> bool {
    match op {
        Op::Sub(a, _) | Op::Shl(a, _) | Op::Shr(a, _) | Op::Ushr(a, _) => *a == nid,
        _ => false,
    }
}

pub(super) fn hoist_loop_invariant_consts(
    func: &Function,
    profile: ArchProfile,
    work_map: &mut RegMap,
    aliases: &mut BTreeMap<NodeId, PhysReg>,
    const_vals: &[Option<i64>],
    require_scratches: (bool, bool),
) {
    let mut used_in_theta = vec![false; func.nodes.len()];
    let mut non_imm_in_theta = vec![false; func.nodes.len()];
    visit_region_uses(func, func.root_region, true, false, &mut |op_opt, op_id| {
        used_in_theta[op_id] = true;
        if let Some(op) = op_opt
            && (is_non_imm_constant_op(op) || is_non_comm_lhs_op(op, op_id))
        {
            non_imm_in_theta[op_id] = true;
        }
    });

    let max_gprs = profile.budget().max_gprs.min(32);
    let reserved = GeneralLowerCtx::reserved_abi_gpr_mask(func, profile, work_map);
    let mut imm_to_reg: BTreeMap<i64, PhysReg> = BTreeMap::new();
    for &(_, imm, reg) in &work_map.hoisted_consts {
        imm_to_reg.insert(imm, reg);
    }

    let (s0_init, s1_init) =
        GeneralLowerCtx::compute_spill_scratches(func, profile, work_map, aliases);
    if s0_init.is_none() || (require_scratches.1 && s1_init.is_none()) {
        return;
    }

    let mut used_mask = reserved | (1u32 << 9);
    for &r in work_map.assignments.values() {
        if r.class == RegClass::Gpr && r.index < 32 {
            used_mask |= 1u32 << r.index;
        }
    }
    for &r in aliases.values() {
        if r.class == RegClass::Gpr && r.index < 32 {
            used_mask |= 1u32 << r.index;
        }
    }
    for &(_, _, r) in &work_map.hoisted_consts {
        if r.class == RegClass::Gpr && r.index < 32 {
            used_mask |= 1u32 << r.index;
        }
    }
    for mvs in work_map.loop_back_edges.values() {
        for mv in mvs {
            if mv.dst.index < 32 {
                used_mask |= 1u32 << mv.dst.index;
            }
            if mv.src.index < 32 {
                used_mask |= 1u32 << mv.src.index;
            }
        }
    }

    let min_keep = if require_scratches.1 { 2 } else { 1 };
    let mut free_count = (0..max_gprs)
        .filter(|&i| (used_mask & (1u32 << i)) == 0)
        .count();

    for (nid, &c_opt) in const_vals.iter().enumerate() {
        let Some(imm) = c_opt else { continue };
        if !used_in_theta[nid] || work_map.stack_slots.contains_key(&nid) {
            continue;
        }
        let node = &func.nodes[nid];
        if matches!(
            node.op,
            Op::RegionArg { .. } | Op::Project { .. } | Op::Gamma { .. } | Op::Theta { .. }
        ) {
            continue;
        }
        let needs_hoist = i32::try_from(imm).is_err() || non_imm_in_theta[nid];
        if !needs_hoist {
            continue;
        }
        if work_map.hoisted_consts.iter().any(|&(h, _, _)| h == nid) {
            continue;
        }
        if let Some(&existing_r) = imm_to_reg.get(&imm) {
            work_map.assignments.remove(&nid);
            aliases.insert(nid, existing_r);
            continue;
        }
        if free_count <= min_keep {
            continue;
        }
        let candidate = (0..max_gprs)
            .map(|i| PhysReg::gpr(i as u8))
            .filter(|r| (used_mask & (1u32 << r.index)) == 0)
            .find(|&r| !profile.is_callee_saved(r))
            .or_else(|| {
                (0..max_gprs)
                    .map(|i| PhysReg::gpr(i as u8))
                    .find(|r| (used_mask & (1u32 << r.index)) == 0)
            });
        if let Some(reg) = candidate {
            work_map.assignments.remove(&nid);
            work_map.hoisted_consts.push((nid, imm, reg));
            work_map.peak_gprs = work_map
                .peak_gprs
                .max(usize::from(reg.index) + 1)
                .min(profile.budget().max_gprs);
            used_mask |= 1u32 << reg.index;
            free_count = free_count.saturating_sub(1);
            imm_to_reg.insert(imm, reg);
        }
    }
}

#[inline]
pub(super) const fn gpr_bit(reg: PhysReg) -> u32 {
    if matches!(reg.class, RegClass::Gpr) && reg.index < 32 {
        1u32 << reg.index
    } else {
        0
    }
}

#[inline]
pub(super) fn node_writes_gpr(node: &Node) -> bool {
    !node.ty.is_mem_token()
        && !matches!(
            node.op,
            Op::RegionArg { .. }
                | Op::ConstInt(_)
                | Op::ConstF32(_)
                | Op::ConstF64(_)
                | Op::MemInit
                | Op::BufPtr(_)
                | Op::Alloc { .. }
                | Op::Free { .. }
                | Op::Init { .. }
                | Op::CheckGen { .. }
                | Op::SafetyAssert { .. }
                | Op::Store { .. }
        )
}

pub(super) fn resolve_node_gpr(
    func: &Function,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    nid: NodeId,
) -> Option<PhysReg> {
    let r = if let Op::BufPtr(buf) = func.nodes[nid].op {
        map.buf_regs.get(&buf).copied()?
    } else if let Op::SliceLen(buf) = func.nodes[nid].op
        && !aliases.contains_key(&nid)
        && !map.assignments.contains_key(&nid)
    {
        map.buf_len_regs.get(&buf).copied()?
    } else if let Some(&(_, _, hr)) = map.hoisted_consts.iter().find(|&&(h, _, _)| h == nid) {
        hr
    } else {
        aliases
            .get(&nid)
            .or_else(|| map.assignments.get(&nid))
            .copied()?
    };
    (r.class == RegClass::Gpr).then_some(r)
}

pub(super) fn compute_single_region_written_mask(
    func: &Function,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    projects_by_owner: &[Vec<(usize, NodeId)>],
    masks: &[u32],
    rid: RegionId,
    use_explicit_back_edges: bool,
) -> u32 {
    let mut mask = 0u32;
    for &nid in &func.regions[rid].nodes {
        let node = &func.nodes[nid];
        if node_writes_gpr(node)
            && let Some(&r) = map.assignments.get(&nid)
        {
            mask |= gpr_bit(r);
        }
        let (inputs, regs, is_theta) = match &node.op {
            Op::Gamma {
                inputs, branches, ..
            } => (inputs.as_slice(), branches.as_slice(), false),
            Op::Theta { inputs, body, .. } => (inputs.as_slice(), std::slice::from_ref(body), true),
            _ => continue,
        };
        for &(_, pid) in &projects_by_owner[nid] {
            if let Some(&r) = map.assignments.get(&pid) {
                mask |= gpr_bit(r);
            }
        }
        for &child in regs {
            mask |= masks[child];
            for (slot, &arg_id) in func.regions[child].arguments.iter().enumerate() {
                if !func.nodes[arg_id].ty.is_mem_token()
                    && let Some(r) = resolve_node_gpr(func, map, aliases, arg_id)
                    && inputs
                        .get(slot)
                        .copied()
                        .and_then(|in_id| resolve_node_gpr(func, map, aliases, in_id))
                        != Some(r)
                {
                    mask |= gpr_bit(r);
                }
            }
            if is_theta {
                if use_explicit_back_edges {
                    if let Some(mvs) = map.loop_back_edges.get(&child) {
                        for mv in mvs {
                            if mv.dst != mv.src {
                                mask |= gpr_bit(mv.dst);
                            }
                        }
                    }
                } else {
                    let body_reg = &func.regions[child];
                    for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                        if func.nodes[barg].ty.is_mem_token() {
                            continue;
                        }
                        if let Some(dst) = resolve_node_gpr(func, map, aliases, barg)
                            && let Some(&next_node) = body_reg.results.get(slot + 1)
                            && let Some(src) = resolve_node_gpr(func, map, aliases, next_node)
                            && dst != src
                        {
                            mask |= gpr_bit(dst);
                        }
                    }
                }
            }
        }
    }
    mask
}

pub(super) fn compute_region_written_masks(
    func: &Function,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    region_post_order: &[RegionId],
    projects_by_owner: &[Vec<(usize, NodeId)>],
) -> Vec<u32> {
    let mut masks = vec![0u32; func.regions.len()];
    for &rid in region_post_order {
        masks[rid] = compute_single_region_written_mask(
            func,
            map,
            aliases,
            projects_by_owner,
            &masks,
            rid,
            true,
        );
    }
    masks
}

pub(super) fn compute_euler_and_preorder(
    func: &Function,
) -> (Vec<usize>, Vec<usize>, Vec<RegionId>) {
    let n = func.regions.len();
    let mut tin = vec![0usize; n];
    let mut tout = vec![0usize; n];
    let mut preorder = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    let mut time = 0usize;

    let mut stack: Vec<(RegionId, bool)> = vec![(func.root_region, false)];
    while let Some((rid, exiting)) = stack.pop() {
        if exiting {
            tout[rid] = time;
            continue;
        }
        if visited[rid] {
            continue;
        }
        visited[rid] = true;
        tin[rid] = time;
        time += 1;
        preorder.push(rid);
        stack.push((rid, true));
        for &nid in func.regions[rid].nodes.iter().rev() {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => {
                    for &br in branches.iter().rev() {
                        if !visited[br] {
                            stack.push((br, false));
                        }
                    }
                }
                Op::Theta { body, .. } => {
                    if !visited[*body] {
                        stack.push((*body, false));
                    }
                }
                _ => {}
            }
        }
    }
    for (r, &vis) in visited.iter().enumerate() {
        if !vis {
            tin[r] = time;
            time += 1;
            tout[r] = time;
            preorder.push(r);
        }
    }
    (tin, tout, preorder)
}

impl<'a> ZeroDState<'a> {
    /// Computes `enclosing_live_mask[rid]`, `enclosing_alias_forbidden_mask[rid]`, and
    /// `region_live_masks[rid]` top-down in `O(|V| + |E|)` without recursion or `BTreeSet`s.
    pub(in super::super) fn refresh_enclosing_masks(&mut self) {
        let n_regs = self.func.regions.len();
        let n_nodes = self.func.nodes.len();
        self.enclosing_live_mask.fill(0);
        self.enclosing_alias_forbidden_mask.fill(0);
        self.region_live_masks.fill((0, 0, 0));
        let mut live_vec: Vec<NodeId> = Vec::new();
        let mut in_live: Vec<u32> = vec![0u32; n_nodes];
        let mut stamp: u32 = 0;
        let mut ops = Vec::new();
        let mut enc_assign_masks = vec![0u32; n_regs];
        let mut enc_alias_masks = vec![0u32; n_regs];
        let mut child_alias_forbid = vec![0u32; n_regs];

        for idx in 0..self.region_pre_order.len() {
            let rid = self.region_pre_order[idx];
            let region = &self.func.regions[rid];
            let mut enc_mask = enc_assign_masks[rid];
            let exit_mask = enc_mask | enc_alias_masks[rid];
            let mut entry_mask = exit_mask;
            for &u in &self.liveness.outer_memo[rid] {
                match self.loc_of(u) {
                    Some(ValLoc::Gpr(r)) => {
                        let bit = gpr_bit(r);
                        if matches!(region.kind, RegionKind::ThetaBody { .. }) {
                            enc_mask |= bit;
                        }
                        entry_mask |= bit;
                    }
                    Some(ValLoc::Alias(r)) => {
                        entry_mask |= gpr_bit(r);
                    }
                    _ => {}
                }
            }
            let mut back_mask = entry_mask;
            for &arg_id in &region.arguments {
                if let Some(r) = self.resolve_gpr(arg_id) {
                    back_mask |= gpr_bit(r);
                }
            }
            if matches!(region.kind, RegionKind::ThetaBody { .. }) {
                for &res_id in &region.results {
                    if let Some(r) = self.resolve_gpr(res_id) {
                        back_mask |= gpr_bit(r);
                    }
                }
                if let Some(&pred_id) = region.results.first() {
                    let mut p_ops = Vec::new();
                    self.func.nodes[pred_id].op.operands(&mut p_ops);
                    for &op_id in &p_ops {
                        if let Some(r) = self.resolve_gpr(op_id) {
                            back_mask |= gpr_bit(r);
                        }
                        if matches!(self.func.nodes[pred_id].op, Op::BitAnd(..)) {
                            let mut sub_ops = Vec::new();
                            self.func.nodes[op_id].op.operands(&mut sub_ops);
                            for &sub_id in &sub_ops {
                                if let Some(r) = self.resolve_gpr(sub_id) {
                                    back_mask |= gpr_bit(r);
                                }
                            }
                        }
                    }
                }
            }
            self.enclosing_live_mask[rid] = enc_mask;
            self.region_live_masks[rid] = (entry_mask, exit_mask, back_mask);

            let mut alias_forbid = child_alias_forbid[rid];
            for &arg_id in &region.arguments {
                if let Some(ValLoc::Alias(ar)) = self.loc_of(arg_id) {
                    let bit = gpr_bit(ar);
                    if matches!(region.kind, RegionKind::ThetaBody { .. }) {
                        alias_forbid |= bit;
                    } else if matches!(region.kind, RegionKind::GammaBranch { .. })
                        && (enc_mask & bit) != 0
                    {
                        alias_forbid |= bit;
                    }
                }
            }
            self.enclosing_alias_forbidden_mask[rid] = alias_forbid;

            if self.child_ops[rid].is_empty() {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_live.fill(0);
                stamp = 1;
            }
            live_vec.clear();
            let push_live = |id: NodeId, vec: &mut Vec<NodeId>, marks: &mut [u32], st: u32| {
                if id < marks.len()
                    && marks[id] != st
                    && matches!(self.loc_of(id), Some(ValLoc::Gpr(_) | ValLoc::Alias(_)))
                {
                    marks[id] = st;
                    vec.push(id);
                }
            };
            if matches!(region.kind, RegionKind::ThetaBody { .. }) {
                for &u in &self.liveness.outer_memo[rid] {
                    push_live(u, &mut live_vec, &mut in_live, stamp);
                }
            }
            for &res_id in &region.results {
                push_live(res_id, &mut live_vec, &mut in_live, stamp);
            }
            let m = region.nodes.len();
            let mut child_masks: Vec<(u32, u32)> = vec![(0, 0); self.child_ops[rid].len()];
            let mut step_to_pos = vec![usize::MAX; m];
            for (c_idx, &(step, _)) in self.child_ops[rid].iter().enumerate() {
                step_to_pos[step] = c_idx;
            }
            for (step, &nid) in region.nodes.iter().enumerate().rev() {
                if nid < in_live.len() {
                    in_live[nid] = 0;
                }
                if step_to_pos[step] != usize::MAX {
                    live_vec.retain(|&id| in_live[id] == stamp);
                    let mut c_assign = 0u32;
                    let mut c_alias = 0u32;
                    for &id in &live_vec {
                        match self.loc_of(id) {
                            Some(ValLoc::Gpr(r)) => c_assign |= gpr_bit(r),
                            Some(ValLoc::Alias(r)) => c_alias |= gpr_bit(r),
                            _ => {}
                        }
                    }
                    child_masks[step_to_pos[step]] = (c_assign, c_alias);
                }
                match &self.func.nodes[nid].op {
                    Op::Gamma { branches, .. } => {
                        for &br in branches {
                            for &u in &self.liveness.outer_memo[br] {
                                push_live(u, &mut live_vec, &mut in_live, stamp);
                            }
                        }
                    }
                    Op::Theta { body, .. } => {
                        for &u in &self.liveness.outer_memo[*body] {
                            push_live(u, &mut live_vec, &mut in_live, stamp);
                        }
                    }
                    _ => {}
                }
                ops.clear();
                self.func.nodes[nid].op.operands(&mut ops);
                for &op_id in &ops {
                    push_live(op_id, &mut live_vec, &mut in_live, stamp);
                }
            }
            let mut arg_alias_steps: Vec<(u32, usize)> = Vec::new();
            if matches!(region.kind, RegionKind::GammaBranch { .. }) {
                for &arg_id in &region.arguments {
                    if let Some(ValLoc::Alias(ar)) = self.loc_of(arg_id) {
                        let lu = self.liveness.arg_last_use_step_in(rid, arg_id).unwrap_or(0);
                        arg_alias_steps.push((gpr_bit(ar), lu));
                    }
                }
            }
            for (c_idx, &(step, cid)) in self.child_ops[rid].iter().enumerate() {
                let mut child_forbid = alias_forbid;
                for &(bit, lu) in &arg_alias_steps {
                    if step <= lu {
                        child_forbid |= bit;
                    }
                }
                let child_regs: &[RegionId] = match &self.func.nodes[cid].op {
                    Op::Gamma { branches, .. } => branches.as_slice(),
                    Op::Theta { body, .. } => std::slice::from_ref(body),
                    _ => &[],
                };
                let (c_assign, c_alias) = child_masks[c_idx];
                let next_assign = enc_assign_masks[rid] | c_assign;
                let next_alias = enc_alias_masks[rid] | c_alias;
                for &cr in child_regs {
                    enc_assign_masks[cr] = next_assign;
                    enc_alias_masks[cr] = next_alias;
                    child_alias_forbid[cr] = child_forbid;
                }
            }
        }
    }
}

fn collect_theta_back_moves_for_map(
    func: &Function,
    profile: ArchProfile,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    const_vals: &[Option<i64>],
    body: RegionId,
    scope_live_mask: Option<u32>,
) -> Result<Option<Vec<ParallelMove>>, DangerSignal> {
    let body_reg = &func.regions[body];
    let mut raw = Vec::new();
    for (slot, &barg) in body_reg.arguments.iter().enumerate() {
        if func.nodes[barg].ty.is_mem_token() {
            continue;
        }
        let Some(dst) = aliases
            .get(&barg)
            .or_else(|| map.assignments.get(&barg))
            .copied()
        else {
            continue;
        };
        let next_node = body_reg.results[slot + 1];
        if map.stack_slots.contains_key(&next_node)
            && !map.assignments.contains_key(&next_node)
            && !aliases.contains_key(&next_node)
        {
            continue;
        }
        let is_const = const_vals.get(next_node).copied().flatten().is_some()
            && !map.assignments.contains_key(&next_node)
            && !map.hoisted_consts.iter().any(|&(h, _, _)| h == next_node);
        if is_const
            || matches!(
                func.nodes[next_node].op,
                Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_)
            )
                && !map.hoisted_consts.iter().any(|&(h, _, _)| h == next_node)
                && !map.assignments.contains_key(&next_node)
        {
            continue;
        }
        let src = if let Op::BufPtr(buf) = func.nodes[next_node].op {
            map.buf_regs.get(&buf).copied()
        } else if let Op::SliceLen(buf) = func.nodes[next_node].op
            && !aliases.contains_key(&next_node)
            && !map.assignments.contains_key(&next_node)
        {
            map.buf_len_regs.get(&buf).copied()
        } else if let Some(&(_, _, hr)) =
            map.hoisted_consts.iter().find(|&&(h, _, _)| h == next_node)
        {
            Some(hr)
        } else {
            aliases
                .get(&next_node)
                .or_else(|| map.assignments.get(&next_node))
                .copied()
        };
        if let Some(s) = src
            && dst != s
        {
            raw.push(ParallelMove { dst, src: s });
        }
    }
    sequentialize_parallel_moves_in_scope(
        func,
        profile,
        map,
        aliases,
        &raw,
        Some(body),
        scope_live_mask,
        &[],
    )
}

fn recompute_all_theta_back_edges(
    func: &Function,
    profile: ArchProfile,
    map: &mut RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    const_vals: &[Option<i64>],
    region_live_masks: Option<&[(u32, u32, u32)]>,
) -> bool {
    for reg in &func.regions {
        if let RegionKind::ThetaBody { .. } = reg.kind {
            let mask = region_live_masks.and_then(|m| m.get(reg.id)).map(|x| x.2);
            match collect_theta_back_moves_for_map(
                func, profile, map, aliases, const_vals, reg.id, mask,
            ) {
                Ok(Some(moves)) => {
                    map.loop_back_edges.insert(reg.id, moves);
                }
                Ok(None) => {
                    map.loop_back_edges.remove(&reg.id);
                }
                Err(_) => return false,
            }
        }
    }
    true
}

pub(in super::super) fn run_spc_alias(
    func: &Function,
    profile: ArchProfile,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    projects_by_owner: &[Vec<(usize, NodeId)>],
    use_counts: &[u32],
) -> SpcAliasPlan {
    let mut state = ZeroDState::build(func, profile, safety, map, projects_by_owner, use_counts);
    let baseline_map = state.work_map.clone();
    let baseline_aliases = state.aliases.clone();
    let baseline_masks = state.region_live_masks.clone();

    if is_map_tcb_valid(
        func,
        profile,
        &state.work_map,
        &state.aliases,
        &state.liveness,
        projects_by_owner,
        state.require_scratches,
    ) {
        for _ in 0..2 {
            let c1 = state.alias_region_args_pass();
            let c2 = state.coalesce_post_order_pass();
            if !c1 && !c2 {
                break;
            }
        }
        super::super::regalloc::pack_caller_saved_gprs(&mut state);
        if state.alias_region_args_pass() {
            super::super::regalloc::pack_caller_saved_gprs(&mut state);
        }
        let back_ok = recompute_all_theta_back_edges(
            func,
            profile,
            &mut state.work_map,
            &state.aliases,
            &state.const_vals,
            Some(&state.region_live_masks),
        );
        if !back_ok
            || !is_map_tcb_valid(
                func,
                profile,
                &state.work_map,
                &state.aliases,
                &state.liveness,
                projects_by_owner,
                state.require_scratches,
            )
        {
            state.work_map = baseline_map;
            state.aliases = baseline_aliases;
            state.region_live_masks = baseline_masks;
            let _ = recompute_all_theta_back_edges(
                func,
                profile,
                &mut state.work_map,
                &state.aliases,
                &state.const_vals,
                Some(&state.region_live_masks),
            );
        }
    } else if !state.aliases.is_empty() || !state.work_map.hoisted_consts.is_empty() {
        let _ = recompute_all_theta_back_edges(
            func,
            profile,
            &mut state.work_map,
            &state.aliases,
            &state.const_vals,
            Some(&state.region_live_masks),
        );
    }

    SpcAliasPlan {
        work_map: state.work_map,
        const_vals: state.const_vals,
        aliases: state.aliases,
        region_live_masks: state.region_live_masks,
    }
}
