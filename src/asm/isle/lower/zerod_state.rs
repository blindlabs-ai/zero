//! Single-pass `O(|V| + |E|)` Wizard-SPC `0D` lowering state (`ZeroDState`).
//!
//! Replaces the quadratic per-candidate `is_map_tcb_valid` trial loop with
//! `O(1)` / `O(log K)` incremental interval, owner, and region-write-bitmask
//! checks, followed by a single final `is_map_tcb_valid` verification pass.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, Function, NodeId, Op, PhysReg, RegClass, RegMap, RegionId, RegionKind,
    SafetyWitness,
};

use super::super::patterns::{SelectedClass, is_discharged, op_to_alu};
use super::spc_alias::{
    compute_euler_and_preorder, compute_single_region_written_mask, gpr_bit, node_writes_gpr,
    resolve_node_gpr,
};
use super::spc_const::{propagate_region_consts_with_safety, seed_safety_singletons};
use super::spc_verify::{LivenessCache, collect_conflicting_project_owners, is_root_arg};
use super::types::{GeneralLowerCtx, class_for_elem};

/// `0D` abstract value location tracked during single-pass lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum ValLoc {
    Imm(i64),
    Gpr(PhysReg),
    Alias(PhysReg),
    BufGpr(PhysReg),
    Vec(PhysReg),
    Slot(u16),
}

pub(in super::super) struct ZeroDState<'a> {
    pub func: &'a Function,
    pub profile: ArchProfile,
    pub work_map: RegMap,
    pub aliases: BTreeMap<NodeId, PhysReg>,
    pub const_vals: Vec<Option<i64>>,
    pub locs: Vec<Option<ValLoc>>,
    pub liveness: LivenessCache,
    pub projects_by_owner: &'a [Vec<(usize, NodeId)>],
    pub conflict_owners: BTreeSet<NodeId>,
    pub require_scratches: (bool, bool),
    pub max_gprs: usize,
    pub reserved_mask: u32,
    pub forbid_rbp: bool,
    /// Per-(region, gpr) sorted disjoint live intervals `(start, end, nid)`.
    pub reg_owners: Vec<Vec<(usize, usize, NodeId)>>,
    /// Per-region GPR write bitmask (nodes, projects, entry writes, child subtrees).
    pub written_masks: Vec<u32>,
    /// Global count of `assignments` + `aliases` + `hoisted_consts` + `buf_regs` per GPR.
    pub global_gpr_counts: [u32; 32],
    /// Euler tour timestamps `[tin[r], tout[r]]` for `O(1)` descendant checks.
    tin: Vec<usize>,
    tout: Vec<usize>,
    /// Pre-order region list (iterative).
    pub region_pre_order: Vec<RegionId>,
    /// Direct child `Gamma`/`Theta` nodes `(step, nid)` per region, sorted by step.
    pub child_ops: Vec<Vec<(usize, NodeId)>>,
    /// Conservative bitmask of ancestor live GPRs across each region.
    pub enclosing_live_mask: Vec<u32>,
    /// Bitmask of `RootOnly(b)` `buf_len_regs` live across each region.
    pub root_len_live_across_mask: Vec<u32>,
    /// Bitmask of GPRs forbidden inside `rid` due to an enclosing aliased `RegionArg`.
    pub enclosing_alias_forbidden_mask: Vec<u32>,
    /// Per-region `(entry, exit, theta_back)` exact live GPR bitmasks for parallel-move scratch selection.
    pub region_live_masks: Vec<(u32, u32, u32)>,
}

impl<'a> ZeroDState<'a> {
    #[inline]
    pub(super) fn owner_idx(&self, rid: RegionId, g: usize) -> usize {
        rid * self.max_gprs + g
    }

    #[inline]
    pub(super) fn is_descendant(&self, region: RegionId, ancestor: RegionId) -> bool {
        self.tin[ancestor] <= self.tin[region] && self.tout[region] <= self.tout[ancestor]
    }

    #[inline]
    pub(super) fn has_two_free_scratches(&self) -> bool {
        let mut free_cnt = 0usize;
        for g in 0..self.max_gprs {
            if (self.reserved_mask & (1u32 << g)) == 0 && self.global_gpr_counts[g] == 0 {
                free_cnt += 1;
                if free_cnt >= 2 {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub(super) fn loc_of(&self, nid: NodeId) -> Option<ValLoc> {
        self.locs.get(nid).copied().flatten()
    }

    #[inline]
    pub(super) fn resolve_gpr(&self, nid: NodeId) -> Option<PhysReg> {
        match self.loc_of(nid) {
            Some(ValLoc::Gpr(r) | ValLoc::Alias(r) | ValLoc::BufGpr(r)) => Some(r),
            Some(ValLoc::Vec(_) | ValLoc::Imm(_) | ValLoc::Slot(_)) => None,
            None => resolve_node_gpr(self.func, &self.work_map, &self.aliases, nid),
        }
    }

    #[inline]
    pub(in super::super) fn has_free_scratches_after(
        &self,
        freed: Option<u8>,
        added: Option<u8>,
    ) -> bool {
        if !self.require_scratches.0 && !self.require_scratches.1 {
            return true;
        }
        let mut free_cnt = 0usize;
        for g in 0..self.max_gprs {
            if (self.reserved_mask & (1u32 << g)) != 0 {
                continue;
            }
            let mut cnt = self.global_gpr_counts[g];
            if freed == Some(g as u8) {
                cnt = cnt.saturating_sub(1);
            }
            if added == Some(g as u8) {
                cnt += 1;
            }
            if cnt == 0 {
                free_cnt += 1;
            }
        }
        let need = if self.require_scratches.1 { 2 } else { 1 };
        free_cnt >= need
    }

    #[inline]
    pub(in super::super) fn can_assign_gpr_in_reg(&self, g: usize) -> bool {
        g < self.max_gprs && (self.reserved_mask & (1u32 << g)) == 0 && !(self.forbid_rbp && g == 9)
    }

    fn visit_overlapping_owners(
        &self,
        rid: RegionId,
        g: usize,
        sa: usize,
        ea: usize,
        ignore: &[NodeId],
        mut on_hit: impl FnMut(NodeId) -> bool,
    ) -> bool {
        let list = &self.reg_owners[self.owner_idx(rid, g)];
        if list.is_empty() {
            return false;
        }
        let idx = list.partition_point(|&(s, _, _)| s < ea);
        let mut i = idx;
        while i > 0 {
            i -= 1;
            let (sb, eb, pid) = list[i];
            if eb <= sa {
                break;
            }
            if !ignore.contains(&pid) && sa < eb && sb < ea && on_hit(pid) {
                return true;
            }
        }
        if idx < list.len() {
            let (sb, eb, pid) = list[idx];
            if !ignore.contains(&pid) && sa < eb && sb < ea && on_hit(pid) {
                return true;
            }
        }
        false
    }

    pub(super) fn interval_overlaps_owners(
        &self,
        rid: RegionId,
        g: usize,
        sa: usize,
        ea: usize,
        ignore: &[NodeId],
    ) -> bool {
        self.visit_overlapping_owners(rid, g, sa, ea, ignore, |_| true)
    }

    pub(super) fn collect_local_blockers(
        &self,
        rid: RegionId,
        g: usize,
        sa: usize,
        ea: usize,
        ignore: &[NodeId],
        out: &mut Vec<NodeId>,
    ) {
        self.visit_overlapping_owners(rid, g, sa, ea, ignore, |pid| {
            if !out.contains(&pid) {
                out.push(pid);
            }
            false
        });
    }

    pub(super) fn insert_owner(&mut self, rid: RegionId, g: usize, nid: NodeId) {
        let Some((r, sa, ea)) = self.liveness.interval_of(nid) else {
            return;
        };
        if r != rid {
            return;
        }
        let idx_flat = self.owner_idx(rid, g);
        let list = &mut self.reg_owners[idx_flat];
        let pos = list.partition_point(|&(s, _, id)| (s, id) < (sa, nid));
        list.insert(pos, (sa, ea, nid));
    }

    pub(super) fn remove_owner(&mut self, rid: RegionId, g: usize, nid: NodeId) {
        let idx_flat = self.owner_idx(rid, g);
        let list = &mut self.reg_owners[idx_flat];
        if let Some(pos) = list.iter().position(|&(_, _, id)| id == nid) {
            list.remove(pos);
        }
    }

    pub(in super::super) fn set_node_assignment(&mut self, nid: NodeId, new_r: PhysReg) {
        let rid = self.func.nodes[nid].region;
        let old_r = self.work_map.assignments.insert(nid, new_r);
        if let Some(or) = old_r
            && or.class == RegClass::Gpr
            && usize::from(or.index) < self.max_gprs
        {
            let og = usize::from(or.index);
            self.remove_owner(rid, og, nid);
            self.global_gpr_counts[og] = self.global_gpr_counts[og].saturating_sub(1);
        }
        if new_r.class == RegClass::Gpr && usize::from(new_r.index) < self.max_gprs {
            let ng = usize::from(new_r.index);
            self.insert_owner(rid, ng, nid);
            self.global_gpr_counts[ng] += 1;
            self.locs[nid] = Some(ValLoc::Gpr(new_r));
            if node_writes_gpr(&self.func.nodes[nid]) {
                self.written_masks[rid] |= 1u32 << ng;
            }
        } else if new_r.class == RegClass::Vec {
            self.locs[nid] = Some(ValLoc::Vec(new_r));
        }
    }

    pub(in super::super) fn recompute_region_written_mask(&mut self, rid: RegionId) {
        self.written_masks[rid] = compute_single_region_written_mask(
            self.func,
            &self.work_map,
            &self.aliases,
            self.projects_by_owner,
            &self.written_masks,
            rid,
            false,
        );
    }

    pub(super) fn build(
        func: &'a Function,
        profile: ArchProfile,
        safety: Option<&SafetyWitness>,
        base_map: &RegMap,
        projects_by_owner: &'a [Vec<(usize, NodeId)>],
        use_counts: &[u32],
    ) -> Self {
        let n_nodes = func.nodes.len();
        let n_regs = func.regions.len();
        let (tin, tout, region_pre_order) = compute_euler_and_preorder(func);

        let mut const_vals = vec![None; n_nodes];
        seed_safety_singletons(func, safety, &mut const_vals, &region_pre_order);
        propagate_region_consts_with_safety(
            func,
            safety,
            &region_pre_order,
            &mut const_vals,
            projects_by_owner,
        );

        let mut work_map = base_map.clone();
        let mut aliases = BTreeMap::new();

        let (s0_init, s1_init) =
            GeneralLowerCtx::compute_spill_scratches(func, profile, &work_map, &aliases);
        let needs_two_host_scratches =
            host_effect_needs_two_scratches(func, &work_map, &const_vals);
        let require_scratches = (
            s0_init.is_some(),
            (!work_map.stack_slots.is_empty() || needs_two_host_scratches) && s1_init.is_some(),
        );

        let track_removed = require_scratches.0 || require_scratches.1;
        let mut removed_assignments: Vec<(NodeId, PhysReg)> = Vec::new();
        for (nid, node) in func.nodes.iter().enumerate() {
            if work_map.stack_slots.contains_key(&nid) || is_root_arg(func, nid) {
                continue;
            }
            let is_const = is_unhoisted_const_node(func, nid, &const_vals);
            let is_dead_discharged_bc = matches!(node.op, Op::BoundsCheck { .. })
                && is_discharged(safety, node.region, nid, true)
                && use_counts.get(nid).copied().unwrap_or(1) == 0;
            if ((is_const && !work_map.hoisted_consts.iter().any(|&(h, _, _)| h == nid))
                || is_dead_discharged_bc)
                && let Some(prev_r) = work_map.assignments.remove(&nid)
                && track_removed
            {
                removed_assignments.push((nid, prev_r));
            }
        }
        if track_removed && !removed_assignments.is_empty() {
            let (s0, s1) =
                GeneralLowerCtx::compute_spill_scratches(func, profile, &work_map, &aliases);
            if (require_scratches.0 && s0.is_none()) || (require_scratches.1 && s1.is_none()) {
                for (nid, prev_r) in removed_assignments {
                    work_map.assignments.insert(nid, prev_r);
                }
            }
        }

        let base_len = func.nodes.len();
        if !work_map.buf_len_regs.is_empty() {
            for (idx, &r) in work_map.buf_len_regs.values().enumerate() {
                aliases.insert(base_len + idx, r);
            }
        }
        super::spc_alias::hoist_loop_invariant_consts(
            func,
            profile,
            &mut work_map,
            &mut aliases,
            &const_vals,
            require_scratches,
        );
        if !work_map.buf_len_regs.is_empty() {
            aliases.retain(|&k, _| k < base_len);
        }

        let liveness = LivenessCache::build(func);
        let conflict_owners = collect_conflicting_project_owners(&work_map, projects_by_owner);

        let max_gprs = profile.budget().max_gprs.min(32);
        let base_reserved = GeneralLowerCtx::reserved_abi_gpr_mask(func, profile, &work_map);
        let has_alloc = func.nodes.iter().any(|n| matches!(n.op, Op::Alloc { .. }));
        let forbid_rbp = has_alloc || (base_reserved & (1u32 << 9)) != 0;
        let reserved_mask = base_reserved | if forbid_rbp { 1u32 << 9 } else { 0 };

        let mut locs = vec![None; n_nodes];
        let mut reg_owners = vec![Vec::new(); n_regs * max_gprs];
        let mut global_gpr_counts = [0u32; 32];

        for (&nid, &slot) in &work_map.stack_slots {
            locs[nid] = Some(ValLoc::Slot(slot));
        }
        for (nid, &c_opt) in const_vals.iter().enumerate() {
            if let Some(c) = c_opt
                && !work_map.assignments.contains_key(&nid)
                && !work_map.stack_slots.contains_key(&nid)
                && !aliases.contains_key(&nid)
            {
                locs[nid] = Some(ValLoc::Imm(c));
            }
        }
        for &(_, _, hr) in &work_map.hoisted_consts {
            if hr.class == RegClass::Gpr && usize::from(hr.index) < max_gprs {
                global_gpr_counts[usize::from(hr.index)] += 1;
            }
        }
        for r in work_map.all_buf_regs() {
            if r.class == RegClass::Gpr && usize::from(r.index) < max_gprs {
                global_gpr_counts[usize::from(r.index)] += 1;
            }
        }
        for (nid, node) in func.nodes.iter().enumerate() {
            if let Op::BufPtr(buf) = node.op
                && let Some(&r) = work_map.buf_regs.get(&buf)
            {
                locs[nid] = Some(ValLoc::BufGpr(r));
            } else if let Op::SliceLen(buf) = node.op
                && locs[nid].is_none()
                && let Some(&r) = work_map.buf_len_regs.get(&buf)
            {
                locs[nid] = Some(ValLoc::BufGpr(r));
            }
        }
        for &(nid, _, hr) in &work_map.hoisted_consts {
            if nid < locs.len() && hr.class == RegClass::Gpr {
                locs[nid] = Some(ValLoc::BufGpr(hr));
            }
        }
        for (&nid, &r) in &work_map.assignments {
            match r.class {
                RegClass::Gpr => {
                    locs[nid] = Some(ValLoc::Gpr(r));
                    let g = usize::from(r.index);
                    if g < max_gprs {
                        global_gpr_counts[g] += 1;
                        if let Some((reg, sa, ea)) = liveness.interval_of(nid) {
                            reg_owners[reg * max_gprs + g].push((sa, ea, nid));
                        }
                    }
                }
                RegClass::Vec => {
                    locs[nid] = Some(ValLoc::Vec(r));
                }
            }
        }
        for (&nid, &r) in &aliases {
            if r.class == RegClass::Gpr {
                locs[nid] = Some(ValLoc::Alias(r));
                let g = usize::from(r.index);
                if g < max_gprs {
                    global_gpr_counts[g] += 1;
                }
            }
        }
        let (_, root_len_last_use, root_len_rep) = liveness.partition_buf_lens(func, &work_map);
        for (&r, &rep_nid) in &root_len_rep {
            if r.class == RegClass::Gpr
                && usize::from(r.index) < max_gprs
                && let Some(&lu) = root_len_last_use.get(&r)
            {
                let list = &mut reg_owners[func.root_region * max_gprs + usize::from(r.index)];
                list.retain(|&(_, _, id)| id != rep_nid);
                list.push((0, lu + 2, rep_nid));
            }
        }
        for list in &mut reg_owners {
            if list.len() > 1 {
                list.sort_unstable_by_key(|&(sa, _, id)| (sa, id));
            }
        }

        let mut child_ops = vec![Vec::new(); n_regs];
        for (rid, reg) in func.regions.iter().enumerate() {
            for (step, &nid) in reg.nodes.iter().enumerate() {
                if matches!(func.nodes[nid].op, Op::Gamma { .. } | Op::Theta { .. }) {
                    child_ops[rid].push((step, nid));
                }
            }
        }
        let mut root_len_live_across_mask = vec![0u32; n_regs];
        if !root_len_last_use.is_empty() {
            for &(step, cid) in &child_ops[func.root_region] {
                let mut mask = 0u32;
                for (&r, &lu) in &root_len_last_use {
                    if lu > step {
                        mask |= gpr_bit(r);
                    }
                }
                if mask == 0 {
                    continue;
                }
                match &func.nodes[cid].op {
                    Op::Gamma { branches, .. } => {
                        for &br in branches {
                            root_len_live_across_mask[br] |= mask;
                        }
                    }
                    Op::Theta { body, .. } => {
                        root_len_live_across_mask[*body] |= mask;
                    }
                    _ => {}
                }
            }
            for &rid in &region_pre_order {
                let mask = root_len_live_across_mask[rid];
                if mask == 0 {
                    continue;
                }
                for &(_, sub_cid) in &child_ops[rid] {
                    match &func.nodes[sub_cid].op {
                        Op::Gamma { branches, .. } => {
                            for &br in branches {
                                root_len_live_across_mask[br] |= mask;
                            }
                        }
                        Op::Theta { body, .. } => {
                            root_len_live_across_mask[*body] |= mask;
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut state = Self {
            func,
            profile,
            work_map,
            aliases,
            const_vals,
            locs,
            liveness,
            projects_by_owner,
            conflict_owners,
            require_scratches,
            max_gprs,
            reserved_mask,
            forbid_rbp,
            reg_owners,
            written_masks: vec![0u32; n_regs],
            global_gpr_counts,
            tin,
            tout,
            region_pre_order,
            child_ops,
            enclosing_live_mask: vec![0u32; n_regs],
            root_len_live_across_mask,
            enclosing_alias_forbidden_mask: vec![0u32; n_regs],
            region_live_masks: vec![(0u32, 0u32, 0u32); n_regs],
        };
        let post = state.liveness.region_post_order.clone();
        for rid in post {
            state.recompute_region_written_mask(rid);
        }
        state.refresh_enclosing_masks();
        state
    }

    pub(super) fn pick_evacuate_gprs(&self, rid: RegionId, avoid: PhysReg) -> Vec<PhysReg> {
        let mut region_used = self.reserved_mask
            | (1u32 << 9)
            | self.enclosing_live_mask[rid]
            | self.root_len_live_across_mask[rid];
        for g in 0..self.max_gprs {
            if !self.reg_owners[self.owner_idx(rid, g)].is_empty() {
                region_used |= 1u32 << g;
            }
        }
        let mut out = Vec::new();
        for i in 0..self.max_gprs {
            let r = PhysReg::gpr(i as u8);
            if r != avoid && (region_used & (1u32 << i)) == 0 && !self.profile.is_callee_saved(r) {
                out.push(r);
            }
        }
        for i in 0..self.max_gprs {
            let r = PhysReg::gpr(i as u8);
            if r != avoid
                && (region_used & (1u32 << i)) == 0
                && self.profile.is_callee_saved(r)
                && (self.global_gpr_counts[i] > 0 || self.profile.is_callee_saved(avoid))
            {
                out.push(r);
            }
        }
        for i in 0..self.max_gprs {
            let r = PhysReg::gpr(i as u8);
            if r != avoid
                && (self.reserved_mask & (1u32 << i)) == 0
                && (self.root_len_live_across_mask[rid] & (1u32 << i)) == 0
                && !out.contains(&r)
                && (!self.profile.is_callee_saved(r)
                    || self.global_gpr_counts[i] > 0
                    || self.profile.is_callee_saved(avoid))
            {
                out.push(r);
            }
        }
        out
    }

    pub(in super::super) fn node_can_take_gpr(
        &self,
        nid: NodeId,
        target: PhysReg,
        ignore: &[NodeId],
    ) -> bool {
        if target.class != RegClass::Gpr {
            return false;
        }
        let g = usize::from(target.index);
        if !self.can_assign_gpr_in_reg(g) {
            return false;
        }
        let rid = self.func.nodes[nid].region;
        let bit = 1u32 << g;
        if (self.enclosing_live_mask[rid] & bit) != 0
            || (self.enclosing_alias_forbidden_mask[rid] & bit) != 0
            || (self.root_len_live_across_mask[rid] & bit) != 0
        {
            return false;
        }
        let Some((r, sa, ea)) = self.liveness.interval_of(nid) else {
            return false;
        };
        if r != rid || self.interval_overlaps_owners(rid, g, sa, ea, ignore) {
            return false;
        }
        // Check spanned child Gamma/Theta regions inside `rid`.
        let children = &self.child_ops[rid];
        if !children.is_empty() {
            let start_pos = if sa >= 2 { sa - 2 } else { 0 };
            let end_pos = if ea == usize::MAX {
                usize::MAX
            } else if ea >= 2 {
                ea - 2
            } else {
                0
            };
            let lo_idx = children.partition_point(|&(cstep, _)| cstep < start_pos);
            for &(cstep, cid) in &children[lo_idx..] {
                if cstep > end_pos {
                    break;
                }
                let child_regs: &[RegionId] = match &self.func.nodes[cid].op {
                    Op::Gamma { branches, .. } => branches.as_slice(),
                    Op::Theta { body, .. } => std::slice::from_ref(body),
                    _ => &[],
                };
                for &cr in child_regs {
                    if cstep == end_pos && !self.liveness.outer_contains(cr, nid) {
                        continue;
                    }
                    if (self.written_masks[cr] & bit) != 0 {
                        return false;
                    }
                    for &carg in &self.func.regions[cr].arguments {
                        if self.resolve_gpr(carg) == Some(target) {
                            return false;
                        }
                    }
                }
            }
        }
        // Check local region aliased args if `nid` writes GPR.
        if node_writes_gpr(&self.func.nodes[nid]) {
            let reg = &self.func.regions[rid];
            for &arg_id in &reg.arguments {
                if matches!(self.loc_of(arg_id), Some(ValLoc::Alias(r)) if r == target) {
                    if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
                        return false;
                    }
                    if let Some(lu) = self.liveness.arg_last_use_step_in(rid, arg_id) {
                        let w_step = if sa >= 2 { sa - 2 } else { 0 };
                        if w_step < lu || lu == usize::MAX {
                            return false;
                        }
                    }
                }
            }
        }
        // Check Theta body back-edge & entry conflicts if `nid` is a RegionArg.
        if matches!(self.func.nodes[nid].op, Op::RegionArg { .. }) {
            for &other in &self.func.regions[rid].arguments {
                if other != nid && self.resolve_gpr(other) == Some(target) {
                    return false;
                }
            }
        }
        true
    }

    pub(in super::super) fn collect_theta_back_conflicts(
        &self,
        rid: RegionId,
        nid: NodeId,
        target: PhysReg,
    ) -> bool {
        if let RegionKind::ThetaBody { .. } = self.func.regions[rid].kind {
            let body_reg = &self.func.regions[rid];
            for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                if self.func.nodes[barg].ty.is_mem_token() {
                    continue;
                }
                if body_reg.results.get(slot + 1).copied() == Some(nid)
                    && self.resolve_gpr(barg) != Some(target)
                    && ((self.enclosing_live_mask[rid] | self.root_len_live_across_mask[rid])
                        & gpr_bit(target))
                        != 0
                {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn parent_live_across_region(
        &self,
        parent_rid: RegionId,
        child_step: usize,
        child_reg: RegionId,
        target: PhysReg,
    ) -> bool {
        if target.class != RegClass::Gpr {
            return false;
        }
        let g = usize::from(target.index);
        if g >= self.max_gprs {
            return false;
        }
        let step_key = child_step + 2;
        let list = &self.reg_owners[self.owner_idx(parent_rid, g)];
        let idx = list.partition_point(|&(sa, _, _)| sa <= step_key);
        let mut i = idx;
        while i > 0 {
            i -= 1;
            let (_, ea, nid) = list[i];
            if ea > step_key || (ea == step_key && self.liveness.outer_contains(child_reg, nid)) {
                return true;
            }
        }
        false
    }

    pub(in super::super) fn reg_has_host_effects(&self) -> Vec<bool> {
        if !self
            .func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }))
        {
            return Vec::new();
        }
        let mut flags = vec![false; self.func.regions.len()];
        for &rid in &self.liveness.region_post_order {
            flags[rid] =
                self.func.regions[rid]
                    .nodes
                    .iter()
                    .any(|&cid| match &self.func.nodes[cid].op {
                        Op::HostEffect { .. } => true,
                        Op::Gamma { branches, .. } => branches.iter().any(|&br| flags[br]),
                        Op::Theta { body, .. } => flags[*body],
                        _ => false,
                    });
        }
        flags
    }

    pub(in super::super) fn node_crosses_host_effect(
        &self,
        reg_has_host: &[bool],
        nid: NodeId,
    ) -> bool {
        if reg_has_host.is_empty() {
            return false;
        }
        let Some((rid, sa, ea)) = self.liveness.interval_of(nid) else {
            return true;
        };
        for (k, &cid) in self.func.regions[rid].nodes.iter().enumerate() {
            let cstep = k + 2;
            if cstep <= sa || cstep > ea {
                continue;
            }
            match &self.func.nodes[cid].op {
                Op::HostEffect { .. } if cstep < ea => return true,
                Op::Gamma { branches, .. } => {
                    if branches.iter().any(|&br| {
                        reg_has_host[br] && (cstep < ea || self.liveness.outer_contains(br, nid))
                    }) {
                        return true;
                    }
                }
                Op::Theta { body, .. } => {
                    if reg_has_host[*body]
                        && (cstep < ea || self.liveness.outer_contains(*body, nid))
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
}

fn is_unhoisted_const_node(func: &Function, nid: NodeId, const_vals: &[Option<i64>]) -> bool {
    let node = &func.nodes[nid];
    matches!(node.op, Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_))
        || (const_vals[nid].is_some()
            && (matches!(
                node.op,
                Op::SliceLen(_)
                    | Op::Cast { .. }
                    | Op::Cmp(..)
                    | Op::Select { .. }
                    | Op::BitNot(_)
                    | Op::Neg(_)
                    | Op::Popcnt(_)
                    | Op::Tzcnt(_)
                    | Op::Lzcnt(_)
                    | Op::Abs(_)
                    | Op::Project { .. }
            ) || op_to_alu(&node.op).is_some()))
}

fn host_effect_needs_two_scratches(
    func: &Function,
    work_map: &RegMap,
    const_vals: &[Option<i64>],
) -> bool {
    func.nodes.iter().any(|n| {
        let Op::HostEffect { args, .. } = &n.op else {
            return false;
        };
        let mut seen_ids: Vec<NodeId> = Vec::new();
        let mut seen_imms: Vec<(SelectedClass, i64)> = Vec::new();
        for &arg_id in args {
            let node = &func.nodes[arg_id];
            if matches!(node.op, Op::BufPtr(buf) if work_map.buf_regs.contains_key(&buf))
                || matches!(node.op, Op::SliceLen(buf) if work_map.buf_len_regs.contains_key(&buf))
                || work_map.hoisted_consts.iter().any(|&(h, _, _)| h == arg_id)
            {
                continue;
            }
            if work_map.stack_slots.contains_key(&arg_id) {
                if !seen_ids.contains(&arg_id) {
                    seen_ids.push(arg_id);
                }
                if seen_ids.len() + seen_imms.len() >= 2 {
                    return true;
                }
                continue;
            }
            let will_drop =
                !is_root_arg(func, arg_id) && is_unhoisted_const_node(func, arg_id, const_vals);
            let imm_opt = if will_drop || !work_map.assignments.contains_key(&arg_id) {
                const_vals
                    .get(arg_id)
                    .copied()
                    .flatten()
                    .or_else(|| match node.op {
                        Op::ConstInt(c) => Some(node.ty.cast_i64(c)),
                        Op::ConstF32(b) => Some(i64::from(b)),
                        Op::ConstF64(b) => Some(b as i64),
                        Op::SliceLen(buf) => func
                            .bufs
                            .get(usize::from(buf))
                            .and_then(|b| b.known_len())
                            .map(|len| len as i64),
                        _ => None,
                    })
            } else {
                None
            };
            if let Some(c) = imm_opt {
                let k = (class_for_elem(node.ty), c);
                if !seen_imms.contains(&k) {
                    seen_imms.push(k);
                }
            } else if !work_map.assignments.contains_key(&arg_id) && !seen_ids.contains(&arg_id) {
                seen_ids.push(arg_id);
            }
            if seen_ids.len() + seen_imms.len() >= 2 {
                return true;
            }
        }
        false
    })
}
