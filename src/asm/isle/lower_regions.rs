//! Structured `Gamma` / `Theta` region lowering and `LoweredFunction` assembly.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, BufAccess, DangerSignal, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op,
    ParallelMove, PhysReg, RegMap, RegionId, RegionKind, SafetyWitness,
};

use super::lower::types::{FusedBoolBranch, precompute_uses_and_projects};
use super::lower::{GeneralLowerCtx, class_for_elem};
use super::lower_moves::{
    LoweredMoveStep, compute_region_in_theta, dedup_and_partition_moves,
    pick_gpr_move_scratch_for_map, sequentialize_vec_moves_for_map, try_sequentialize_acyclic,
};
use super::patterns::{LoweredBlock, LoweredFunction, LoweredInstr, PackedSimdInfo, SelectedClass};
use super::sequentialize_parallel_moves;

pub(super) type ArgPair = (PhysReg, NodeId, ElemTy, Option<NodeId>);

pub(super) struct ThetaCont {
    theta_node: NodeId,
    body: RegionId,
    header_block: usize,
    theta_exit_mask: u32,
    cont_pred: NodeId,
    back_imms: Vec<(PhysReg, NodeId, ElemTy)>,
    fused_theta: Option<FusedBoolBranch>,
}

/// Resolves parallel moves for `RegMap::loop_back_edges`: returns `Ok(Some(moves))`
/// when `FreeGpr`/acyclic suffices, or `Ok(None)` when a cyclic `ThetaBody` GPR
/// permutation requires `XorSwap` lowering via `sequentialize_checked_in_scope`.
pub(super) fn sequentialize_parallel_moves_in_scope(
    func: &Function,
    profile: ArchProfile,
    map: &RegMap,
    aliases: &BTreeMap<NodeId, PhysReg>,
    moves: &[ParallelMove],
    scope_region: Option<RegionId>,
    scope_live_mask: Option<u32>,
    extra_forbidden: &[PhysReg],
) -> Result<Option<Vec<ParallelMove>>, DangerSignal> {
    if moves.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let (raw_gpr, vec_moves) = dedup_and_partition_moves(moves)?;
    let gpr_moves: Vec<ParallelMove> = raw_gpr.into_iter().filter(|m| m.dst != m.src).collect();
    let (s0, s1) = GeneralLowerCtx::compute_spill_scratches(func, profile, map, aliases);
    let mut ordered = Vec::with_capacity(moves.len() + 2);
    let mut needs_xor_swap = false;
    if !gpr_moves.is_empty() {
        if let Some(scratch) = pick_gpr_move_scratch_for_map(
            func,
            profile,
            map,
            aliases,
            s0,
            s1,
            scope_region,
            scope_live_mask,
            &gpr_moves,
            extra_forbidden,
        ) {
            ordered.extend(sequentialize_parallel_moves(&gpr_moves, scratch));
        } else if let Some(acyclic) = try_sequentialize_acyclic(&gpr_moves) {
            ordered.extend(acyclic);
        } else {
            let in_theta = scope_region.is_some_and(|r| {
                let mut cur = Some(r);
                let mut hops = 0usize;
                while let Some(rid) = cur {
                    if hops >= func.regions.len() {
                        break;
                    }
                    hops += 1;
                    if matches!(func.regions[rid].kind, RegionKind::ThetaBody { .. }) {
                        return true;
                    }
                    cur = func.regions[rid].parent;
                }
                false
            });
            let has_alloc = func.nodes.iter().any(|n| matches!(n.op, Op::Alloc { .. }));
            if in_theta || has_alloc {
                needs_xor_swap = true;
            } else {
                let budget = profile.budget();
                return Err(DangerSignal::RegisterSpill {
                    profile,
                    peak_gprs: budget.max_gprs + 1,
                    max_gprs: budget.max_gprs,
                    peak_vecs: 0,
                    max_vecs: budget.max_vecs,
                });
            }
        }
    }
    let vec_ordered = sequentialize_vec_moves_for_map(profile, map, &vec_moves)?;
    if needs_xor_swap {
        return Ok(None);
    }
    ordered.extend(vec_ordered);
    Ok(Some(ordered))
}

impl<'a> GeneralLowerCtx<'a> {
    fn emit_move_steps(
        &mut self,
        block: usize,
        steps: &[LoweredMoveStep],
        mov_source_node: Option<NodeId>,
    ) {
        for &step in steps {
            match step {
                LoweredMoveStep::Mov { dst, src } => {
                    if let Some(sn) = mov_source_node {
                        self.push_ins(
                            block,
                            LoweredInstr::mov(
                                SelectedClass::Scalar64,
                                dst,
                                MachineOperand::Reg(src),
                                Some(sn),
                            ),
                        );
                    } else {
                        self.blocks[block].mov_r(dst, src);
                    }
                }
                LoweredMoveStep::SpillStore { slot, src } => {
                    self.emit_spill_store_opt(block, slot, src, ElemTy::I64, None);
                }
                LoweredMoveStep::SpillLoad { dst, slot } => {
                    self.emit_spill_load_opt(block, dst, slot, ElemTy::I64, None);
                }
                LoweredMoveStep::XorSwap(a, b) => {
                    for (dst, rhs) in [(a, b), (b, a), (a, b)] {
                        self.push_ins(
                            block,
                            LoweredInstr::alu(
                                SelectedClass::Scalar64,
                                crate::ir::AluKind::Xor,
                                dst,
                                dst,
                                MachineOperand::Reg(rhs),
                                ElemTy::I64,
                                64,
                                None,
                            ),
                        );
                    }
                }
            }
        }
    }
    pub(super) fn cmp_operands_unclobbered_except(
        &self,
        nodes: &[NodeId],
        lhs_reg: PhysReg,
        rhs_op: MachineOperand,
        skip: &[NodeId],
    ) -> bool {
        let rhs_reg = match rhs_op {
            MachineOperand::Reg(r) => Some(r),
            _ => None,
        };
        nodes.iter().all(|&nid| {
            skip.contains(&nid)
                || (!matches!(self.func.nodes[nid].op, Op::Gamma { .. } | Op::Theta { .. })
                    && self
                        .node_written_reg(nid)
                        .is_none_or(|wr| wr != lhs_reg && rhs_reg != Some(wr)))
        })
    }

    pub(super) fn cmp_operands_unclobbered_in(
        &self,
        nodes: &[NodeId],
        lhs_reg: PhysReg,
        rhs_op: MachineOperand,
    ) -> bool {
        self.cmp_operands_unclobbered_except(nodes, lhs_reg, rhs_op, &[])
    }

    pub(super) fn collect_arg_pairs(
        &self,
        args: &[NodeId],
        inputs: &[NodeId],
        skip_unused: bool,
    ) -> Result<Vec<ArgPair>, DangerSignal> {
        let mut pairs = Vec::new();
        for (&arg_id, &in_id) in args.iter().zip(inputs) {
            let ty = self.func.nodes[arg_id].ty;
            if !ty.is_mem_token() && !(skip_unused && self.use_counts[arg_id] == 0) {
                pairs.push((self.reg_of(arg_id)?, in_id, ty, Some(arg_id)));
            }
        }
        Ok(pairs)
    }

    pub(super) fn emit_parallel_arg_moves(
        &mut self,
        block: usize,
        scope_live_mask: u32,
        pairs: &[ArgPair],
    ) -> Result<(), DangerSignal> {
        let mut reg_moves = Vec::new();
        let mut live_reg_dsts: Vec<(PhysReg, PhysReg)> = Vec::with_capacity(pairs.len());
        let mut non_reg: Vec<(PhysReg, NodeId, ElemTy, Option<NodeId>, MachineOperand)> =
            Vec::new();
        let dup_err = |dst: PhysReg, a: String, b: String| DangerSignal::MalformedBinary {
            detail: format!(
                "duplicate destination {dst:?} in parallel moves (conflicting operands {a} vs {b})"
            ),
        };
        for &(dst, val_node, ty, src_node) in pairs {
            let op = self.operand_of(val_node)?;
            if let MachineOperand::Reg(src) = op {
                if let Some(&(_, prev)) = live_reg_dsts.iter().find(|&&(d, _)| d == dst) {
                    if prev == src {
                        continue;
                    }
                    return Err(dup_err(
                        dst,
                        format!("Reg({prev:?})"),
                        format!("Reg({src:?})"),
                    ));
                }
                live_reg_dsts.push((dst, src));
                if dst != src {
                    reg_moves.push(ParallelMove { dst, src });
                }
            } else {
                if let Some(&(_, _, _, _, prev)) = non_reg.iter().find(|&&(d, ..)| d == dst) {
                    if prev == op {
                        continue;
                    }
                    return Err(dup_err(dst, format!("{prev:?}"), format!("{op:?}")));
                }
                non_reg.push((dst, val_node, ty, src_node, op));
            }
        }
        let mut non_reg_dsts = Vec::with_capacity(non_reg.len());
        for &(dst, _, _, _, op) in &non_reg {
            if let Some(&(_, prev)) = live_reg_dsts.iter().find(|&&(d, _)| d == dst) {
                return Err(dup_err(dst, format!("Reg({prev:?})"), format!("{op:?}")));
            }
            non_reg_dsts.push(dst);
        }
        let in_theta = self
            .blocks
            .get(block)
            .and_then(|b| self.region_in_theta.get(b.region))
            .copied()
            .unwrap_or(true);
        let steps = self.sequentialize_checked_in_scope(
            in_theta,
            &reg_moves,
            scope_live_mask,
            &non_reg_dsts,
        )?;
        self.emit_move_steps(block, &steps, None);
        for (dst, val_node, ty, src_node, _) in non_reg {
            self.materialize_into(block, dst, val_node, ty, src_node)?;
        }
        Ok(())
    }

    fn collect_theta_back_moves(
        &mut self,
        body: RegionId,
    ) -> Result<Vec<LoweredMoveStep>, DangerSignal> {
        if let Some(explicit) = self.map.loop_back_edges.get(&body) {
            return Ok(explicit
                .iter()
                .map(|m| LoweredMoveStep::Mov {
                    dst: m.dst,
                    src: m.src,
                })
                .collect());
        }
        let body_reg = &self.func.regions[body];
        let mut raw = Vec::new();
        for (slot, &barg) in body_reg.arguments.iter().enumerate() {
            if !self.func.nodes[barg].ty.is_mem_token() {
                let dst = self.reg_of(barg)?;
                if let MachineOperand::Reg(src) = self.operand_of(body_reg.results[slot + 1])?
                    && dst != src
                {
                    raw.push(ParallelMove { dst, src });
                }
            }
        }
        self.sequentialize_checked_in_scope(true, &raw, self.region_live_masks[body].2, &[])
    }

    fn emit_theta_back_copies(
        &mut self,
        blk: usize,
        theta_node: NodeId,
        back_moves: &[LoweredMoveStep],
        back_imms: &[(PhysReg, NodeId, ElemTy)],
    ) -> Result<(), DangerSignal> {
        self.emit_move_steps(blk, back_moves, Some(theta_node));
        for &(dst, next_node, ty) in back_imms {
            self.materialize_into(blk, dst, next_node, ty, Some(next_node))?;
        }
        Ok(())
    }

    fn emit_fallthrough_jmp(&mut self, from: usize, to: usize, sn: Option<NodeId>) {
        self.push_ins(from, LoweredInstr::jmp(to, sn));
    }

    pub(super) fn start_theta(
        &mut self,
        entry_block: usize,
        theta_node: NodeId,
        inputs: &[NodeId],
        body: RegionId,
    ) -> Result<(usize, ThetaCont), DangerSignal> {
        let (theta_entry_mask, theta_exit_mask, _) = self.region_live_masks[body];
        let init_pairs =
            self.collect_arg_pairs(&self.func.regions[body].arguments, inputs, false)?;
        self.emit_parallel_arg_moves(entry_block, theta_entry_mask, &init_pairs)?;

        let header_block = self.new_block(body, true, true);
        self.push_ins(
            entry_block,
            LoweredInstr::jmp(header_block, Some(theta_node)),
        );

        let body_reg = &self.func.regions[body];
        let cont_pred = body_reg.results[0];
        let mut back_imms: Vec<(PhysReg, NodeId, ElemTy)> = Vec::new();
        for (slot, &barg) in body_reg.arguments.iter().enumerate() {
            let ty = self.func.nodes[barg].ty;
            if !ty.is_mem_token() {
                let dst = self.reg_of(barg)?;
                let next_node = body_reg.results[slot + 1];
                if !matches!(self.operand_of(next_node)?, MachineOperand::Reg(_)) {
                    back_imms.push((dst, next_node, ty));
                }
            }
        }
        let unclobbered_by_back =
            |bms: &[LoweredMoveStep], lhs_reg: PhysReg, rhs_op: MachineOperand| {
                let rhs_reg = match rhs_op {
                    MachineOperand::Reg(r) => Some(r),
                    _ => None,
                };
                bms.iter()
                    .all(|m| !m.writes_reg(lhs_reg) && rhs_reg.is_none_or(|r| !m.writes_reg(r)))
                    && back_imms
                        .iter()
                        .all(|&(d, _, _)| d != lhs_reg && rhs_reg != Some(d))
            };

        let body_nodes = body_reg.nodes.clone();
        let node_pos: BTreeMap<NodeId, usize> = body_nodes
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let bms_opt = self.collect_theta_back_moves(body).ok();
        let fused_theta = bms_opt.as_ref().and_then(|bms| {
            self.match_fused_bool_branch(
                body,
                &body_nodes,
                &node_pos,
                cont_pred,
                body_nodes.len(),
                |_, sp| unclobbered_by_back(bms, sp.1, sp.2),
            )
        });
        Ok((
            header_block,
            ThetaCont {
                theta_node,
                body,
                header_block,
                theta_exit_mask,
                cont_pred,
                back_imms,
                fused_theta,
            },
        ))
    }

    pub(super) fn finish_theta(
        &mut self,
        cont: ThetaCont,
        body_exit: usize,
    ) -> Result<usize, DangerSignal> {
        let func = self.func;
        let Op::Theta { output_tys, .. } = &func.nodes[cont.theta_node].op else {
            unreachable!("ThetaCont expects Op::Theta");
        };
        let back_moves = self.collect_theta_back_moves(cont.body)?;
        let parent_region = func.nodes[cont.theta_node].region;
        let sn = Some(cont.theta_node);

        let exit_block = match cont.fused_theta {
            Some(FusedBoolBranch::Single((ck, lhs, rhs))) => {
                self.emit_theta_back_copies(
                    body_exit,
                    cont.theta_node,
                    &back_moves,
                    &cont.back_imms,
                )?;
                self.push_ins(
                    body_exit,
                    LoweredInstr::cbr(ck, lhs, rhs, false, cont.header_block, sn),
                );
                let exit_block = self.new_block(parent_region, false, false);
                self.emit_fallthrough_jmp(body_exit, exit_block, sn);
                exit_block
            }
            Some(FusedBoolBranch::Dual((k1, l1, r1), (k2, l2, r2))) => {
                self.emit_theta_back_copies(
                    body_exit,
                    cont.theta_node,
                    &back_moves,
                    &cont.back_imms,
                )?;
                let body_exit_2 = self.new_block(cont.body, false, false);
                let exit_block = self.new_block(parent_region, false, false);
                self.push_ins(
                    body_exit,
                    LoweredInstr::cbr(k1, l1, r1, true, exit_block, sn),
                );
                self.emit_fallthrough_jmp(body_exit, body_exit_2, sn);
                self.push_ins(
                    body_exit_2,
                    LoweredInstr::cbr(k2, l2, r2, false, cont.header_block, sn),
                );
                self.emit_fallthrough_jmp(body_exit_2, exit_block, sn);
                exit_block
            }
            None => {
                let pred_reg = self.ensure_operand_reg(body_exit, cont.cont_pred)?;
                let (s0, s1) = self.spill_scratches();
                let is_touched = |r: PhysReg| {
                    back_moves.iter().any(|m| m.touches_reg(r))
                        || cont.back_imms.iter().any(|&(d, _, _)| d == r)
                };
                if back_moves.iter().any(|m| m.writes_reg(pred_reg))
                    || cont.back_imms.iter().any(|&(d, _, _)| d == pred_reg)
                {
                    if let Some(safe) = [s0, s1]
                        .into_iter()
                        .flatten()
                        .find(|&c| c != pred_reg && !is_touched(c))
                    {
                        self.blocks[body_exit].mov_r(safe, pred_reg);
                        self.emit_theta_back_copies(
                            body_exit,
                            cont.theta_node,
                            &back_moves,
                            &cont.back_imms,
                        )?;
                        self.push_ins(
                            body_exit,
                            LoweredInstr::br_if(safe, false, cont.header_block, sn),
                        );
                        let exit_block = self.new_block(parent_region, false, false);
                        self.emit_fallthrough_jmp(body_exit, exit_block, sn);
                        exit_block
                    } else {
                        let back_blk = self.new_block(cont.body, false, false);
                        let exit_copy_blk = self.new_block(cont.body, false, false);
                        let exit_block = self.new_block(parent_region, false, false);
                        self.push_ins(
                            body_exit,
                            LoweredInstr::br_if(pred_reg, true, exit_copy_blk, sn),
                        );
                        self.push_ins(body_exit, LoweredInstr::jmp(back_blk, sn));
                        self.emit_theta_back_copies(
                            back_blk,
                            cont.theta_node,
                            &back_moves,
                            &cont.back_imms,
                        )?;
                        self.push_ins(back_blk, LoweredInstr::jmp(cont.header_block, sn));
                        self.emit_theta_back_copies(
                            exit_copy_blk,
                            cont.theta_node,
                            &back_moves,
                            &cont.back_imms,
                        )?;
                        self.push_ins(exit_copy_blk, LoweredInstr::jmp(exit_block, sn));
                        exit_block
                    }
                } else {
                    self.emit_theta_back_copies(
                        body_exit,
                        cont.theta_node,
                        &back_moves,
                        &cont.back_imms,
                    )?;
                    self.push_ins(
                        body_exit,
                        LoweredInstr::br_if(pred_reg, false, cont.header_block, sn),
                    );
                    let exit_block = self.new_block(parent_region, false, false);
                    self.emit_fallthrough_jmp(body_exit, exit_block, sn);
                    exit_block
                }
            }
        };

        let proj_regs = self.find_project_regs(cont.theta_node, output_tys.len());
        let mut exit_pairs = Vec::new();
        for (slot, dst_opt) in proj_regs.into_iter().enumerate() {
            if !output_tys[slot].is_mem_token()
                && let Some(dst) = dst_opt
            {
                let barg = func.regions[cont.body].arguments[slot];
                exit_pairs.push((dst, barg, output_tys[slot], sn));
            }
        }
        self.emit_parallel_arg_moves(exit_block, cont.theta_exit_mask, &exit_pairs)?;
        Ok(exit_block)
    }

    pub(super) fn find_project_regs(&self, owner: NodeId, count: usize) -> Vec<Option<PhysReg>> {
        let mut regs = vec![None; count];
        if let Some(projs) = self.projects_by_owner.get(owner) {
            for &(index, nid) in projs {
                if index < count && self.use_counts[nid] > 0 {
                    regs[index] = self.map.assignments.get(&nid).copied();
                }
            }
        }
        regs
    }
}

pub(super) fn lower_general_rvsdg_with_stack_scratch(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    allow_stack_scratch: bool,
) -> Result<LoweredFunction, DangerSignal> {
    let (use_counts, projects_by_owner) = precompute_uses_and_projects(func);
    let plan = super::lower::spc_alias::run_spc_alias(
        func,
        profile,
        safety,
        map,
        &projects_by_owner,
        &use_counts,
    );
    let map = &plan.work_map;
    let cached_spill_scratches =
        GeneralLowerCtx::compute_spill_scratches(func, profile, map, &plan.aliases);
    let base_scratch_slot = map.stack_slots.values().copied().max().map_or(0, |s| s + 1);
    let region_in_theta = compute_region_in_theta(func);
    let mut ctx = GeneralLowerCtx {
        func,
        safety,
        map,
        profile,
        blocks: Vec::new(),
        project_vals: BTreeMap::new(),
        fused_cmps: BTreeSet::new(),
        fused_lsb_parts: BTreeSet::new(),
        dead_nodes: BTreeSet::new(),
        use_counts,
        projects_by_owner,
        cached_spill_scratches,
        region_live_masks: plan.region_live_masks,
        const_vals: plan.const_vals,
        aliases: plan.aliases,
        allow_stack_scratch,
        base_scratch_slot,
        stack_scratch_slots_used: 0,
        region_in_theta,
        pending_stack_restores: Vec::new(),
        current_op_forbidden_gprs: 0,
    };
    let entry_block = ctx.new_block(func.root_region, false, false);
    for &(nid, imm, reg) in &map.hoisted_consts {
        ctx.push_ins(
            entry_block,
            LoweredInstr::mov(
                SelectedClass::Scalar64,
                reg,
                MachineOperand::Imm(imm),
                Some(nid),
            ),
        );
    }

    let exit_block = ctx.lower_region(func.root_region, entry_block)?;
    let root = &func.regions[func.root_region];
    let (s0, s1) = ctx.spill_scratches();
    let spill_sig = ctx.spill_signal();
    let max_gprs = profile.budget().max_gprs.min(32);
    let mut reserved = Vec::with_capacity(root.results.len());
    for (i, &res_id) in root.results.iter().enumerate() {
        let ty = func.return_tys.get(i).copied().unwrap_or(ElemTy::I64);
        if !ty.is_mem_token()
            && let MachineOperand::Reg(r) = ctx.operand_of(res_id)?
            && !reserved.contains(&r)
        {
            reserved.push(r);
        }
    }
    let pick_ret_gpr = |preferred: Option<PhysReg>,
                        res: &[PhysReg]|
     -> Result<PhysReg, DangerSignal> {
        preferred
            .into_iter()
            .chain([s0, s1].into_iter().flatten())
            .chain((0..max_gprs).map(|i| PhysReg::gpr(i as u8)))
            .find(|&r| {
                !res.contains(&r) && (!profile.is_callee_saved(r) || map.callee_saved.contains(&r))
            })
            .ok_or_else(|| spill_sig.clone())
    };
    let mut ret_vals = Vec::with_capacity(root.results.len());
    for (i, &res_id) in root.results.iter().enumerate() {
        let ty = func.return_tys.get(i).copied().unwrap_or(ElemTy::I64);
        if ty.is_mem_token() {
            continue;
        }
        let r = match ctx.operand_of(res_id)? {
            MachineOperand::Reg(r) => r,
            MachineOperand::StackSlot(slot) => {
                let dst = pick_ret_gpr(if i == 0 { s0 } else { s1 }, &reserved)?;
                reserved.push(dst);
                ctx.emit_spill_load(exit_block, dst, slot, ty, res_id);
                dst
            }
            MachineOperand::Imm(c) => {
                let dst = pick_ret_gpr(Some(PhysReg::gpr(i as u8)), &reserved)?;
                reserved.push(dst);
                ctx.push_ins(
                    exit_block,
                    LoweredInstr::mov(
                        class_for_elem(ty),
                        dst,
                        MachineOperand::Imm(c),
                        Some(res_id),
                    ),
                );
                dst
            }
            MachineOperand::Mem { .. } => {
                let dst = pick_ret_gpr(Some(PhysReg::gpr(i as u8)), &reserved)?;
                reserved.push(dst);
                dst
            }
        };
        ret_vals.push(r);
    }
    ctx.blocks[exit_block].ret(ret_vals);
    super::lower::spc_cfg::thread_and_clean_cfg(func, profile, &mut ctx.blocks);

    let has_theta = func.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. }));
    let mut synced_map = map.clone();
    for &nid in ctx
        .fused_cmps
        .iter()
        .chain(ctx.fused_lsb_parts.iter())
        .chain(ctx.dead_nodes.iter())
    {
        synced_map.assignments.remove(&nid);
    }
    let mut used_cs = Vec::new();
    let mut record_cs = |r: PhysReg| {
        if profile.is_callee_saved(r) && !used_cs.contains(&r) {
            used_cs.push(r);
        }
    };
    for r in synced_map
        .assignments
        .values()
        .copied()
        .chain(synced_map.all_buf_regs())
    {
        record_cs(r);
    }
    for &(_, _, r) in &synced_map.hoisted_consts {
        record_cs(r);
    }
    for blk in &ctx.blocks {
        for instr in &blk.instrs {
            if let Some(dst) = match &instr.witness_op {
                MachineOp::Mov { dst, .. }
                | MachineOp::Alu { dst, .. }
                | MachineOp::Cmp { dst, .. }
                | MachineOp::Select { dst, .. }
                | MachineOp::Load { dst, .. }
                | MachineOp::SpillLoad { dst, .. }
                | MachineOp::SimdPack { dst, .. }
                | MachineOp::SimdBroadcast { dst, .. }
                | MachineOp::SimdBroadcastConst { dst, .. }
                | MachineOp::SimdShuffle { dst, .. }
                | MachineOp::BarrettMulShift { dst, .. }
                | MachineOp::MersenneFold { dst, .. }
                | MachineOp::SimdFma { dst, .. }
                | MachineOp::StackArgLoad { dst, .. } => Some(*dst),
                MachineOp::HostBarrier { dst: Some(dst), .. } => Some(*dst),
                _ => None,
            } {
                record_cs(dst);
            }
        }
    }
    for moves in synced_map.loop_back_edges.values() {
        for mv in moves {
            record_cs(mv.dst);
            record_cs(mv.src);
        }
    }
    used_cs.sort_by_key(|r| (r.class as u8, r.index));
    synced_map.callee_saved = used_cs;
    if ctx.stack_scratch_slots_used > 0 {
        let needed =
            ((usize::from(ctx.base_scratch_slot) + usize::from(ctx.stack_scratch_slots_used)) * 8)
                .next_multiple_of(16) as u32;
        synced_map.frame_bytes = synced_map.frame_bytes.max(needed);
    }

    Ok(build_lowered_function(
        func,
        &synced_map,
        profile,
        SelectedClass::Scalar64,
        ctx.blocks,
        None,
        has_theta,
    ))
}

pub(super) fn build_lowered_function(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    primary_class: SelectedClass,
    blocks: Vec<LoweredBlock>,
    packed_info: Option<PackedSimdInfo>,
    has_theta: bool,
) -> LoweredFunction {
    let root = &func.regions[func.root_region];
    let (mut scalar_param_regs, mut scalar_param_tys) = (Vec::new(), Vec::new());
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && let Some(&pr) = map.assignments.get(&arg_id) {
            scalar_param_regs.push(pr);
            scalar_param_tys.push(func.nodes[arg_id].ty);
        }
    }
    LoweredFunction {
        name: func.name.clone(),
        profile,
        primary_class,
        reg_map: map.clone(),
        blocks,
        scalar_param_regs,
        scalar_param_tys,
        buf_count: func.bufs.len(),
        buf_elems: func.bufs.iter().map(|b| b.elem_ty).collect(),
        buf_lanes: func.bufs.iter().map(|b| b.lanes).collect(),
        buf_block_bytes: func.bufs.iter().map(|b| b.block_bytes()).collect(),
        buf_readonly: func
            .bufs
            .iter()
            .map(|b| !matches!(b.access, BufAccess::MutNoAlias))
            .collect(),
        buf_dyn_len: func
            .bufs
            .iter()
            .map(|b| b.known_len().is_none() && b.lanes == 0)
            .collect(),
        return_tys: func.return_tys.clone(),
        packed_info,
        has_theta,
    }
}
