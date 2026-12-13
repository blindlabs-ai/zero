//! Single-pass `O(|V| + |E|)` region-argument aliasing and post-order coalescing
//! over `ZeroDState`.

use crate::ir::{NodeId, Op, PhysReg, RegClass, RegionId, RegionKind};

use super::super::patterns::op_to_alu;
use super::spc_alias::gpr_bit;
use super::spc_verify::{earliest_reg_write_in_region, is_root_arg};
use super::zerod_state::{ValLoc, ZeroDState};

impl<'a> ZeroDState<'a> {
    fn propagate_enc_to_child(
        &self,
        enc_mask: &mut [u32],
        enc_multi: &mut [u32],
        enc_sole: &mut [[u32; 32]],
        parent: RegionId,
        child: RegionId,
        local_live: &[NodeId],
    ) {
        let mut cmask = enc_mask[parent];
        let mut cmulti = enc_multi[parent];
        let mut csole = enc_sole[parent];
        for &lid in local_live {
            if let Some(ValLoc::Gpr(r)) = self.loc_of(lid) {
                let g = usize::from(r.index);
                if g < self.max_gprs {
                    let bit = 1u32 << g;
                    let uid = lid as u32;
                    if (cmask & bit) == 0 {
                        cmask |= bit;
                        csole[g] = uid;
                    } else if csole[g] != uid {
                        cmulti |= bit;
                    }
                }
            }
        }
        enc_mask[child] = cmask;
        enc_multi[child] = cmulti;
        enc_sole[child] = csole;
    }

    pub(super) fn alias_region_args_pass(&mut self) -> bool {
        let func = self.func;
        let n_regs = func.regions.len();
        let n_nodes = func.nodes.len();
        let mut live_vec: Vec<NodeId> = Vec::new();
        let mut in_live: Vec<u32> = vec![0u32; n_nodes];
        let mut stamp: u32 = 0;
        let mut ops = Vec::new();
        let mut enc_mask = vec![0u32; n_regs];
        let mut enc_multi = vec![0u32; n_regs];
        let mut enc_sole = vec![[u32::MAX; 32]; n_regs];
        let mut changed = false;

        for idx in 0..self.region_pre_order.len() {
            let rid = self.region_pre_order[idx];
            if self.child_ops[rid].is_empty() {
                continue;
            }
            let reg = &func.regions[rid];
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_live.fill(0);
                stamp = 1;
            }
            live_vec.clear();
            let push_live = |id: NodeId, vec: &mut Vec<NodeId>, marks: &mut [u32], st: u32| {
                if id < marks.len()
                    && marks[id] != st
                    && matches!(self.loc_of(id), Some(ValLoc::Gpr(_)))
                {
                    marks[id] = st;
                    vec.push(id);
                }
            };
            if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
                for &u in &self.liveness.outer_memo[rid] {
                    push_live(u, &mut live_vec, &mut in_live, stamp);
                }
            }
            for &res_id in &reg.results {
                push_live(res_id, &mut live_vec, &mut in_live, stamp);
            }
            let m = reg.nodes.len();
            let mut step_to_pos = vec![usize::MAX; m];
            for (c_idx, &(step, _)) in self.child_ops[rid].iter().enumerate() {
                step_to_pos[step] = c_idx;
            }
            let mut live_after_child = vec![Vec::new(); self.child_ops[rid].len()];
            for (step, &nid) in reg.nodes.iter().enumerate().rev() {
                if nid < in_live.len() {
                    in_live[nid] = 0;
                }
                if step_to_pos[step] != usize::MAX {
                    live_vec.retain(|&id| in_live[id] == stamp);
                    live_after_child[step_to_pos[step]] = live_vec.clone();
                }
                match &func.nodes[nid].op {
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
                func.nodes[nid].op.operands(&mut ops);
                for &op_id in &ops {
                    push_live(op_id, &mut live_vec, &mut in_live, stamp);
                }
            }

            let mut rid_changed = false;
            let mut did_evacuate_in_rid = false;
            let n_children = self.child_ops[rid].len();
            for c_idx in 0..n_children {
                let (_, cid) = self.child_ops[rid][c_idx];
                let mut after_mask = enc_mask[rid];
                for &lid in &live_after_child[c_idx] {
                    if let Some(ValLoc::Gpr(r)) = self.loc_of(lid) {
                        after_mask |= gpr_bit(r);
                    }
                }
                match &func.nodes[cid].op {
                    Op::Theta { inputs, body, .. } => {
                        let body = *body;
                        let mut pers_nodes = live_after_child[c_idx].clone();
                        for &u in &self.liveness.outer_memo[body] {
                            if matches!(self.loc_of(u), Some(ValLoc::Gpr(_)))
                                && !pers_nodes.contains(&u)
                            {
                                pers_nodes.push(u);
                            }
                        }
                        let bargs = &func.regions[body].arguments;
                        let bres = &func.regions[body].results;
                        let mut body_changed = false;
                        for (slot, &barg) in bargs.iter().enumerate() {
                            let node = &func.nodes[barg];
                            if node.ty.is_mem_token()
                                || node.ty.is_float()
                                || matches!(self.loc_of(barg), Some(ValLoc::Slot(_)))
                                || bres.get(slot + 1).copied() != Some(barg)
                            {
                                continue;
                            }
                            let Some(&in_id) = inputs.get(slot) else {
                                continue;
                            };
                            let Some(in_reg) = self.resolve_gpr(in_id) else {
                                continue;
                            };
                            if matches!(self.loc_of(barg), Some(ValLoc::Alias(r)) if r == in_reg) {
                                continue;
                            }
                            let g = usize::from(in_reg.index);
                            if !self.can_assign_gpr_in_reg(g) {
                                continue;
                            }
                            let bit = 1u32 << g;
                            if (self.written_masks[body] & bit) != 0 {
                                continue;
                            }
                            if bargs
                                .iter()
                                .any(|&o| o != barg && self.resolve_gpr(o) == Some(in_reg))
                            {
                                continue;
                            }
                            let anc_conflict = (enc_mask[rid] & bit) != 0
                                && ((enc_multi[rid] & bit) != 0
                                    || enc_sole[rid][g] != in_id as u32);
                            if anc_conflict {
                                continue;
                            }
                            let pers_conflicts: Vec<NodeId> = pers_nodes
                                .iter()
                                .copied()
                                .filter(|&u| {
                                    u != in_id
                                        && matches!(self.loc_of(u), Some(ValLoc::Gpr(r)) if r == in_reg)
                                })
                                .collect();
                            if pers_conflicts.is_empty() {
                                self.commit_arg_alias(body, barg, in_reg);
                                body_changed = true;
                            } else if pers_conflicts.len() == 1 {
                                let blk_id = pers_conflicts[0];
                                if !is_root_arg(func, blk_id)
                                    && !matches!(func.nodes[blk_id].op, Op::RegionArg { .. })
                                    && func.nodes[blk_id].region == rid
                                    && self.try_evacuate_node(blk_id, in_reg, &[])
                                {
                                    pers_nodes.retain(|&u| u != blk_id);
                                    self.commit_arg_alias(body, barg, in_reg);
                                    body_changed = true;
                                    did_evacuate_in_rid = true;
                                }
                            }
                        }
                        if !self.child_ops[body].is_empty() {
                            self.propagate_enc_to_child(
                                &mut enc_mask,
                                &mut enc_multi,
                                &mut enc_sole,
                                rid,
                                body,
                                &live_after_child[c_idx],
                            );
                        }
                        if body_changed {
                            self.recompute_region_written_mask(body);
                            rid_changed = true;
                            changed = true;
                        }
                    }
                    Op::Gamma {
                        inputs, branches, ..
                    } => {
                        let local_live = &live_after_child[c_idx];
                        for &br in branches {
                            if !self.child_ops[br].is_empty() {
                                self.propagate_enc_to_child(
                                    &mut enc_mask,
                                    &mut enc_multi,
                                    &mut enc_sole,
                                    rid,
                                    br,
                                    local_live,
                                );
                            }
                            let bargs = &func.regions[br].arguments;
                            for (slot, &arg_id) in bargs.iter().enumerate() {
                                let node = &func.nodes[arg_id];
                                if node.ty.is_mem_token()
                                    || node.ty.is_float()
                                    || matches!(self.loc_of(arg_id), Some(ValLoc::Slot(_)))
                                {
                                    continue;
                                }
                                let Some(&in_id) = inputs.get(slot) else {
                                    continue;
                                };
                                let Some(in_reg) = self.resolve_gpr(in_id) else {
                                    continue;
                                };
                                if matches!(self.loc_of(arg_id), Some(ValLoc::Alias(r)) if r == in_reg)
                                {
                                    continue;
                                }
                                let g = usize::from(in_reg.index);
                                if !self.can_assign_gpr_in_reg(g) {
                                    continue;
                                }
                                if bargs
                                    .iter()
                                    .any(|&o| o != arg_id && self.resolve_gpr(o) == Some(in_reg))
                                {
                                    continue;
                                }
                                let bit = 1u32 << g;
                                let anc_conflict = (enc_mask[rid] & bit) != 0
                                    && ((enc_multi[rid] & bit) != 0
                                        || enc_sole[rid][g] != in_id as u32);
                                if (after_mask & bit) != 0
                                    && (anc_conflict
                                        || local_live.iter().any(|&lid| {
                                            lid != in_id && self.resolve_gpr(lid) == Some(in_reg)
                                        }))
                                {
                                    continue;
                                }
                                let written_in_br = (self.written_masks[br] & bit) != 0;
                                if !written_in_br {
                                    self.commit_arg_alias(br, arg_id, in_reg);
                                    rid_changed = true;
                                    changed = true;
                                    continue;
                                }
                                if (after_mask & bit) != 0 {
                                    continue;
                                }
                                if self.gamma_arg_write_after_use_ok(br, arg_id, in_reg) {
                                    self.commit_arg_alias(br, arg_id, in_reg);
                                    rid_changed = true;
                                    changed = true;
                                } else if self.try_evacuate_gamma_branch(br, in_reg)
                                    && ((self.written_masks[br] & bit) == 0
                                        || self.gamma_arg_write_after_use_ok(br, arg_id, in_reg))
                                {
                                    self.commit_arg_alias(br, arg_id, in_reg);
                                    rid_changed = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if did_evacuate_in_rid && n_children > 1 {
                for (prev_idx, &(_, prev_cid)) in
                    self.child_ops[rid][..n_children - 1].iter().enumerate()
                {
                    let child_regs: &[RegionId] = match &func.nodes[prev_cid].op {
                        Op::Gamma { branches, .. } => branches.as_slice(),
                        Op::Theta { body, .. } => std::slice::from_ref(body),
                        _ => &[],
                    };
                    for &cr in child_regs {
                        if !self.child_ops[cr].is_empty() {
                            self.propagate_enc_to_child(
                                &mut enc_mask,
                                &mut enc_multi,
                                &mut enc_sole,
                                rid,
                                cr,
                                &live_after_child[prev_idx],
                            );
                        }
                    }
                }
            }
            if rid_changed {
                self.recompute_region_written_mask(rid);
            }
        }
        if changed {
            self.refresh_enclosing_masks();
        }
        changed
    }

    fn gamma_arg_write_after_use_ok(&self, br: RegionId, arg_id: NodeId, alias_r: PhysReg) -> bool {
        let Some(w_step) = earliest_reg_write_in_region(
            self.func,
            &self.work_map,
            &self.aliases,
            self.projects_by_owner,
            Some(&self.written_masks),
            br,
            alias_r,
        ) else {
            return true;
        };
        let Some(lu) = self.liveness.arg_last_use_step_in(br, arg_id) else {
            return true;
        };
        if lu == usize::MAX {
            return false;
        }
        let child_op = &self.func.nodes[self.func.regions[br].nodes[w_step]].op;
        let is_child = matches!(child_op, Op::Gamma { .. } | Op::Theta { .. });
        if is_child { w_step > lu } else { w_step >= lu }
    }

    fn commit_arg_alias(&mut self, reg_id: RegionId, arg_id: NodeId, in_reg: PhysReg) {
        if let Some(old_r) = self.work_map.assignments.remove(&arg_id)
            && old_r.class == RegClass::Gpr
        {
            let og = usize::from(old_r.index);
            if og < self.max_gprs {
                self.remove_owner(reg_id, og, arg_id);
                self.global_gpr_counts[og] = self.global_gpr_counts[og].saturating_sub(1);
            }
        }
        if let Some(prev_r) = self.aliases.insert(arg_id, in_reg)
            && prev_r.class == RegClass::Gpr
        {
            let pg = usize::from(prev_r.index);
            if pg < self.max_gprs {
                self.global_gpr_counts[pg] = self.global_gpr_counts[pg].saturating_sub(1);
            }
        }
        if in_reg.class == RegClass::Gpr {
            let ig = usize::from(in_reg.index);
            if ig < self.max_gprs {
                self.global_gpr_counts[ig] += 1;
            }
        }
        self.locs[arg_id] = Some(ValLoc::Alias(in_reg));
    }

    fn try_evacuate_node(&mut self, blk_id: NodeId, avoid: PhysReg, ignore: &[NodeId]) -> bool {
        if is_root_arg(self.func, blk_id) {
            return false;
        }
        let old_g = match self.loc_of(blk_id) {
            Some(ValLoc::Slot(_) | ValLoc::Alias(_)) => return false,
            Some(ValLoc::Gpr(r)) => Some(r.index),
            _ => None,
        };
        let rid = self.func.nodes[blk_id].region;
        for alt in self.pick_evacuate_gprs(rid, avoid) {
            let ag = usize::from(alt.index);
            if self.node_can_take_gpr(blk_id, alt, ignore)
                && self.collect_theta_back_conflicts(rid, blk_id, alt)
                && self.has_free_scratches_after(old_g, Some(ag as u8))
            {
                self.set_node_assignment(blk_id, alt);
                return true;
            }
        }
        false
    }

    fn try_evacuate_gamma_branch(&mut self, br: RegionId, avoid: PhysReg) -> bool {
        let g = usize::from(avoid.index);
        if g >= self.max_gprs {
            return false;
        }
        let bit = 1u32 << g;
        let mut blockers = Vec::new();
        let mut stack = vec![br];
        while let Some(sub) = stack.pop() {
            if (self.written_masks[sub] & bit) == 0 {
                continue;
            }
            for &(_, _, nid) in &self.reg_owners[self.owner_idx(sub, g)] {
                if !is_root_arg(self.func, nid)
                    && !matches!(self.func.nodes[nid].op, Op::Project { .. })
                    && self.is_descendant(sub, br)
                {
                    blockers.push(nid);
                    if blockers.len() > 4 {
                        return false;
                    }
                }
            }
            for &(_, cid) in &self.child_ops[sub] {
                match &self.func.nodes[cid].op {
                    Op::Gamma { branches, .. } => stack.extend(branches.iter().copied()),
                    Op::Theta { body, .. } => stack.push(*body),
                    _ => {}
                }
            }
        }
        if blockers.is_empty() || blockers.len() > 4 {
            return false;
        }
        let mut moved: Vec<(NodeId, PhysReg)> = Vec::new();
        for &blk_id in &blockers {
            let Some(ValLoc::Gpr(old_r) | ValLoc::Vec(old_r)) = self.loc_of(blk_id) else {
                for (m_id, orig_r) in moved {
                    self.set_node_assignment(m_id, orig_r);
                }
                return false;
            };
            if self.try_evacuate_node(blk_id, avoid, &[]) {
                moved.push((blk_id, old_r));
            } else {
                for (m_id, orig_r) in moved {
                    self.set_node_assignment(m_id, orig_r);
                }
                return false;
            }
        }
        let mut sub_pre = vec![br];
        let mut idx = 0usize;
        while idx < sub_pre.len() {
            let cur = sub_pre[idx];
            idx += 1;
            for &(_, cid) in &self.child_ops[cur] {
                match &self.func.nodes[cid].op {
                    Op::Gamma { branches, .. } => sub_pre.extend(branches.iter().copied()),
                    Op::Theta { body, .. } => sub_pre.push(*body),
                    _ => {}
                }
            }
        }
        for sub in sub_pre.into_iter().rev() {
            self.recompute_region_written_mask(sub);
        }
        true
    }

    fn try_recolor_group(&mut self, nodes: &[NodeId], target: PhysReg) -> bool {
        if target.class != RegClass::Gpr {
            return false;
        }
        let g = usize::from(target.index);
        if !self.can_assign_gpr_in_reg(g) {
            return false;
        }
        let mut to_move = Vec::new();
        for &nid in nodes {
            if is_root_arg(self.func, nid) {
                continue;
            }
            let Some(ValLoc::Gpr(cur_r) | ValLoc::Vec(cur_r)) = self.loc_of(nid) else {
                continue;
            };
            if let Op::Project { owner, .. } = self.func.nodes[nid].op
                && self.conflict_owners.contains(&owner)
            {
                continue;
            }
            if cur_r != target {
                to_move.push(nid);
            }
        }
        if to_move.is_empty() {
            return false;
        }

        let mut all_ok = true;
        let mut blockers = Vec::new();
        for &nid in &to_move {
            let rid = self.func.nodes[nid].region;
            if let Some((_, sa, ea)) = self.liveness.interval_of(nid) {
                self.collect_local_blockers(rid, g, sa, ea, &to_move, &mut blockers);
            }
            if !self.node_can_take_gpr(nid, target, &to_move)
                || !self.collect_theta_back_conflicts(rid, nid, target)
            {
                all_ok = false;
                if blockers.is_empty() {
                    return false;
                }
            }
        }

        if all_ok && blockers.is_empty() {
            if self.has_free_scratches_after(None, Some(g as u8)) || self.global_gpr_counts[g] > 0 {
                for &nid in &to_move {
                    self.set_node_assignment(nid, target);
                }
                return true;
            }
            return false;
        }

        if !(1..=3).contains(&blockers.len()) {
            return false;
        }
        for &blk_id in &blockers {
            if is_root_arg(self.func, blk_id)
                || matches!(
                    self.func.nodes[blk_id].op,
                    Op::RegionArg { .. } | Op::Project { .. }
                )
            {
                return false;
            }
        }
        let mut saved: Vec<(NodeId, PhysReg)> = Vec::new();
        for &blk_id in &blockers {
            let Some(ValLoc::Gpr(old_r) | ValLoc::Vec(old_r)) = self.loc_of(blk_id) else {
                for (id, r) in saved {
                    self.set_node_assignment(id, r);
                }
                return false;
            };
            if self.try_evacuate_node(blk_id, target, &to_move) {
                saved.push((blk_id, old_r));
            } else {
                for (id, r) in saved {
                    self.set_node_assignment(id, r);
                }
                return false;
            }
        }
        for &nid in &to_move {
            if !self.node_can_take_gpr(nid, target, &to_move)
                || !self.collect_theta_back_conflicts(self.func.nodes[nid].region, nid, target)
            {
                for (id, r) in saved {
                    self.set_node_assignment(id, r);
                }
                return false;
            }
        }
        if !(self.has_free_scratches_after(None, Some(g as u8)) || self.global_gpr_counts[g] > 0) {
            for (id, r) in saved {
                self.set_node_assignment(id, r);
            }
            return false;
        }
        for &nid in &to_move {
            self.set_node_assignment(nid, target);
        }
        true
    }

    pub(super) fn coalesce_post_order_pass(&mut self) -> bool {
        let func = self.func;
        let projects_by_owner = self.projects_by_owner;
        let mut changed = false;
        let post_len = self.liveness.region_post_order.len();
        for p_idx in 0..post_len {
            let rid = self.liveness.region_post_order[p_idx];
            let mut rid_changed = false;
            for (step, &nid) in func.regions[rid].nodes.iter().enumerate() {
                match &func.nodes[nid].op {
                    Op::Theta { body, .. } => {
                        let body = *body;
                        let bargs = &func.regions[body].arguments;
                        let bres = &func.regions[body].results;
                        let mut body_changed = false;
                        for (slot, &barg) in bargs.iter().enumerate() {
                            let Some(barg_r) = self.resolve_gpr(barg) else {
                                continue;
                            };
                            let Some(&next_node) = bres.get(slot + 1) else {
                                continue;
                            };
                            if next_node != barg
                                && !self.parent_live_across_region(rid, step, body, barg_r)
                                && self.try_recolor_group(&[next_node], barg_r)
                            {
                                body_changed = true;
                            }
                        }
                        if !self.conflict_owners.contains(&nid) {
                            for &(index, proj_id) in &projects_by_owner[nid] {
                                if let Some(&barg) = bargs.get(index)
                                    && let Some(barg_r) = self.resolve_gpr(barg)
                                    && self.try_recolor_group(&[proj_id], barg_r)
                                {
                                    rid_changed = true;
                                    changed = true;
                                }
                            }
                        }
                        if body_changed {
                            self.recompute_region_written_mask(body);
                            rid_changed = true;
                            changed = true;
                        }
                    }
                    Op::Gamma { branches, .. } => {
                        let mut gamma_changed = false;
                        if !self.conflict_owners.contains(&nid) {
                            for &(index, proj_id) in &projects_by_owner[nid] {
                                let Some(proj_r) = self.resolve_gpr(proj_id) else {
                                    continue;
                                };
                                let mut cands = Vec::new();
                                for &br in branches {
                                    if let Some(&r_id) = func.regions[br].results.get(index)
                                        && let Some(rr) = self.resolve_gpr(r_id)
                                        && rr != proj_r
                                    {
                                        cands.push(rr);
                                    }
                                }
                                for target in cands {
                                    let mut group = vec![proj_id];
                                    for &br in branches {
                                        if let Some(&r_id) = func.regions[br].results.get(index)
                                            && !matches!(func.nodes[r_id].op, Op::RegionArg { .. })
                                            && !self
                                                .parent_live_across_region(rid, step, br, target)
                                        {
                                            group.push(r_id);
                                        }
                                    }
                                    if self.try_recolor_group(&group, target)
                                        || (group.len() > 1
                                            && self.try_recolor_group(&[proj_id], target))
                                    {
                                        gamma_changed = true;
                                        break;
                                    }
                                }
                                let cur_pr = self.resolve_gpr(proj_id).unwrap_or(proj_r);
                                for &br in branches {
                                    if let Some(&r_id) = func.regions[br].results.get(index)
                                        && !matches!(func.nodes[r_id].op, Op::RegionArg { .. })
                                        && self.resolve_gpr(r_id) != Some(cur_pr)
                                        && !self.parent_live_across_region(rid, step, br, cur_pr)
                                        && self.try_recolor_group(&[r_id], cur_pr)
                                    {
                                        gamma_changed = true;
                                    }
                                }
                            }
                        }
                        if gamma_changed {
                            for &br in branches {
                                self.recompute_region_written_mask(br);
                            }
                            rid_changed = true;
                            changed = true;
                        }
                    }
                    Op::Select { t_val, f_val, .. } => {
                        let (t_val, f_val) = (*t_val, *f_val);
                        let other_non_reg =
                            self.resolve_gpr(t_val).is_none() || self.resolve_gpr(f_val).is_none();
                        let allow_recolor = !other_non_reg || self.has_two_free_scratches();
                        if allow_recolor {
                            for src_id in [f_val, t_val] {
                                if let Some(sr) = self.resolve_gpr(src_id)
                                    && self.try_recolor_group(&[nid], sr)
                                {
                                    rid_changed = true;
                                    changed = true;
                                    break;
                                }
                            }
                        }
                    }
                    Op::Cast { val, to, .. } if !to.is_float() => {
                        if let Some(vr) = self.resolve_gpr(*val)
                            && self.try_recolor_group(&[nid], vr)
                        {
                            rid_changed = true;
                            changed = true;
                        }
                    }
                    ref op if op_to_alu(op).is_some() => {
                        let (ak, a, b) = op_to_alu(op).expect("alu");
                        let comm = matches!(
                            ak,
                            crate::ir::AluKind::Add
                                | crate::ir::AluKind::Mul
                                | crate::ir::AluKind::And
                                | crate::ir::AluKind::Or
                                | crate::ir::AluKind::Xor
                        );
                        let mut tried = false;
                        if let Some(ra) = self.resolve_gpr(a) {
                            tried = self.try_recolor_group(&[nid], ra);
                            if tried {
                                rid_changed = true;
                                changed = true;
                            }
                        }
                        if !tried
                            && comm
                            && let Some(rb) = self.resolve_gpr(b)
                            && self.try_recolor_group(&[nid], rb)
                        {
                            rid_changed = true;
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            if rid_changed {
                self.recompute_region_written_mask(rid);
            }
        }
        if changed {
            self.refresh_enclosing_masks();
        }
        changed
    }
}
