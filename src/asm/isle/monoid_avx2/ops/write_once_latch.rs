//! Lowering for pure read-only single-live-output write-once sentinel-latch
//! `Theta` scan loops (`if cond && found == sentinel { found = expr }`) with
//! hoisted bounds, fused conditional branches, `0` hot spills, and immediate
//! early exit on first match.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, NodeId, Op, PhysReg, RegMap, RegionId,
};
use crate::monoid::const_i64;
use crate::opt::monoid_vec::WriteOnceLatchPlan;

use super::super::compute_low8_only_nodes;
use super::super::types::LowerCtx;
use super::algebra_fold::{collect_theta_live_param_gprs, should_peel_i0};
use super::guard_epilogue::{OuterGuardState, eval_outer_and_root_results, live_scalar_param_gprs};
use super::tail::{
    can_eval_inplace_to_dst, collect_gamma_proj_map, compute_zero_ext_slots, finish_latch_lowering,
    hoist_latch_slice_lens, is_zero_ext_u64_in, materialize_bound_nodes, materialize_init_acc,
    normalize_root_param_regs,
};
use super::write_once_latch_expr::{
    collect_needed_nodes, compute_multi_use_nodes, eval_pre_into, is_pure_tb_i_latch,
    nodes_read_node, patch_cmp_br_target, resolve_alias_node, resolve_branch_arg, resolve_const,
};
use crate::asm::isle::{LoweredFunction, LoweredOp, SelectedClass};

pub(super) struct LatchLower<'a> {
    pub(super) ctx: LowerCtx,
    pub(super) func: &'a Function,
    pub(super) plan: &'a WriteOnceLatchPlan,
    pub(super) map: &'a RegMap,
    pub(super) r_i: PhysReg,
    r_lim: PhysReg,
    pub(super) hit_exit_sites: Vec<(usize, usize)>,
    pub(super) r_hit_out: Option<PhysReg>,
    pub(super) slot_regs: BTreeMap<usize, PhysReg>,
    aliases: BTreeMap<NodeId, NodeId>,
    pub(super) invariant_regs: BTreeMap<NodeId, PhysReg>,
    pub(super) slice_len_regs: BTreeMap<u8, PhysReg>,
    pub(super) zero_ext_nodes: BTreeSet<NodeId>,
    pub(super) low8_only_nodes: BTreeSet<NodeId>,
    pub(super) inplace_dst: Option<PhysReg>,
    pub(super) tb_latch: NodeId,
    pub(super) multi_use: BTreeSet<NodeId>,
    pub(super) hit_leaf_blks: Vec<(usize, NodeId, BTreeMap<NodeId, NodeId>)>,
    pub(super) peel_i_mode: u8,
}

pub(super) fn lower_write_once_latch(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &WriteOnceLatchPlan,
) -> Option<LoweredFunction> {
    let mut ctx = LowerCtx::new(func, map);
    let mut gs = OuterGuardState::emit_entry_guards_for_latch(
        &mut ctx,
        func,
        &plan.loc,
        &plan.bound_nodes,
        plan.init_iv,
        plan.signed_cmp,
        plan.init_latch,
        map,
    )?;
    let pre_blk = gs.loop_pre_blk;
    let loop_hdr = ctx.new_block(plan.theta_body, true, true);

    let r_lim = materialize_bound_nodes(
        &mut ctx,
        func,
        &plan.bound_nodes,
        plan.signed_cmp,
        pre_blk,
        map,
        &mut gs.cache,
        &gs.aliases,
    )?;

    let init_latch_const = const_i64(func, plan.init_latch);
    let init_latch_param_reg = if matches!(
        func.nodes[plan.init_latch].op,
        Op::RegionArg { region, .. } if region == func.root_region
    ) {
        map.assignments.get(&plan.init_latch).copied()
    } else {
        None
    };
    let r_init_latch_pre = if init_latch_const.is_none() && init_latch_param_reg.is_none() {
        Some(materialize_init_acc(
            &mut ctx,
            func,
            Some(plan.init_latch),
            pre_blk,
            map,
            &mut gs.cache,
        )?)
    } else {
        None
    };

    let mut keep = live_scalar_param_gprs(func, &plan.loc, map);
    for r in [Some(r_lim), init_latch_param_reg, r_init_latch_pre]
        .into_iter()
        .flatten()
    {
        if !keep.contains(&r) {
            keep.push(r);
        }
    }
    collect_theta_live_param_gprs(func, plan, map, &gs.aliases, &mut keep);

    gs.release_pre_cache(&mut ctx, &keep);
    ctx.release_scalar_params_except(&keep);

    let r_i = ctx.alloc_gpr()?;
    ctx.mov_imm(pre_blk, r_i, plan.init_iv);

    let mut slot_regs = BTreeMap::new();
    for &slot in &plan.mut_slots {
        let r_s = ctx.alloc_gpr()?;
        let inp = plan.loc.theta_inputs[slot];
        if let Some(c) = resolve_const(func, inp, &gs.aliases) {
            ctx.mov_imm(pre_blk, r_s, c);
        } else {
            eval_pre_into(&mut ctx, func, inp, pre_blk, map, &mut gs, &keep, r_s)?;
        }
        slot_regs.insert(slot, r_s);
    }

    let breg = &func.regions[plan.theta_body];
    let mut aliases = gs.aliases.clone();
    let mut invariant_regs = BTreeMap::new();
    let tb_latch = breg.arguments[plan.latch_slot];

    for (slot, &inp) in plan.loc.theta_inputs.iter().enumerate() {
        let arg = breg.arguments[slot];
        if func.nodes[arg].ty.is_mem_token()
            || slot == plan.iv_slot
            || slot == plan.latch_slot
            || plan.mut_slots.contains(&slot)
        {
            continue;
        }
        let resolved = resolve_alias_node(inp, &gs.aliases);
        match func.nodes[resolved].op {
            Op::ConstInt(_) => {
                aliases.insert(arg, resolved);
            }
            Op::RegionArg { region, .. } if region == func.root_region => {
                aliases.insert(arg, resolved);
                if let Some(&pr) = map.assignments.get(&resolved) {
                    let ty = func.nodes[resolved].ty;
                    let reg = if ty.bits() < 64 && !ty.is_mem_token() {
                        let norm_r = ctx.alloc_gpr()?;
                        ctx.emit(
                            pre_blk,
                            LoweredOp::Cast {
                                dst: norm_r,
                                src: pr,
                                from: ElemTy::U64,
                                to: ty,
                                signed: !ty.is_unsigned(),
                            },
                            SelectedClass::Scalar64,
                        );
                        norm_r
                    } else {
                        pr
                    };
                    invariant_regs.insert(resolved, reg);
                    invariant_regs.insert(arg, reg);
                }
            }
            _ => {
                let r_inv = ctx.alloc_gpr()?;
                eval_pre_into(&mut ctx, func, inp, pre_blk, map, &mut gs, &keep, r_inv)?;
                invariant_regs.insert(arg, r_inv);
            }
        }
    }

    normalize_root_param_regs(
        &mut ctx,
        func,
        map,
        pre_blk,
        plan.init_latch,
        init_latch_param_reg,
        &mut invariant_regs,
    );

    let latch_all_tb_i = is_pure_tb_i_latch(
        func,
        breg.results[plan.latch_slot + 1],
        plan.tb_i,
        tb_latch,
        &aliases,
    );
    let r_hit_out = if latch_all_tb_i {
        None
    } else {
        Some(ctx.alloc_gpr()?)
    };

    let slice_len_regs = hoist_latch_slice_lens(&mut ctx, func, plan, pre_blk, map);
    let mut zero_ext_nodes = compute_zero_ext_slots(func, plan, &gs.aliases, &aliases);
    let low8_only_nodes =
        compute_low8_only_nodes(func, plan, &aliases, &mut zero_ext_nodes, |n, al, ze| {
            is_zero_ext_u64_in(func, n, al, 8, 4, ze)
        });

    let peel = should_peel_i0(func, plan, &aliases);
    let mut pre_clean_sites = vec![(pre_blk, ctx.blocks[pre_blk].instrs.len())];
    ctx.cbr_r(pre_blk, CmpKind::Uge, r_i, r_lim, 0);
    if !peel {
        ctx.jmp(pre_blk, loop_hdr);
    }

    let multi_use = compute_multi_use_nodes(func);
    let mut ll = LatchLower {
        ctx,
        func,
        plan,
        map,
        r_i,
        r_lim,
        hit_exit_sites: Vec::new(),
        r_hit_out,
        slot_regs,
        aliases,
        invariant_regs,
        slice_len_regs,
        zero_ext_nodes,
        low8_only_nodes,
        inplace_dst: None,
        tb_latch,
        multi_use,
        hit_leaf_blks: Vec::new(),
        peel_i_mode: u8::from(peel),
    };

    if peel {
        let pb = ll.emit_theta_body(pre_blk)?;
        ll.ctx.mov_imm(pb, ll.r_i, 1);
        pre_clean_sites.push((pb, ll.ctx.blocks[pb].instrs.len()));
        ll.ctx.cbr_r(pb, CmpKind::Uge, ll.r_i, ll.r_lim, 0);
        ll.ctx.jmp(pb, loop_hdr);
        ll.peel_i_mode = 2;
    }
    let mut end_blk = ll.emit_theta_body(loop_hdr)?;
    ll.ctx.alu_i(
        end_blk,
        SelectedClass::Scalar64,
        AluKind::Add,
        [ll.r_i, ll.r_i],
        1,
        ElemTy::U64,
    );
    ll.ctx
        .cbr_r(end_blk, CmpKind::Ult, ll.r_i, ll.r_lim, loop_hdr);
    let clean_exit = ll.ctx.new_block(func.root_region, false, false);
    for (b, i) in pre_clean_sites {
        patch_cmp_br_target(&mut ll.ctx, b, i, clean_exit);
    }
    ll.ctx.jmp(end_blk, clean_exit);
    end_blk = clean_exit;
    let hit_exit = ll.ctx.new_block(func.root_region, false, false);
    for (b_idx, ins_idx) in std::mem::take(&mut ll.hit_exit_sites) {
        patch_cmp_br_target(&mut ll.ctx, b_idx, ins_idx, hit_exit);
    }

    let hit_reg = ll.r_hit_out.unwrap_or(ll.r_i);
    let (hit_end, hit_rets) = eval_outer_and_root_results(
        &mut ll.ctx,
        func,
        &plan.loc,
        hit_exit,
        map,
        &[(plan.latch_slot, hit_reg)],
        &gs.aliases,
    )?;

    let r_clean_latch = if let Some(c) = init_latch_const {
        let rc = ll.ctx.alloc_gpr()?;
        ll.ctx.mov_imm(end_blk, rc, c);
        rc
    } else if let Some(rp) = init_latch_param_reg {
        rp
    } else {
        r_init_latch_pre?
    };

    let (clean_end, clean_rets) = eval_outer_and_root_results(
        &mut ll.ctx,
        func,
        &plan.loc,
        end_blk,
        map,
        &[(plan.latch_slot, r_clean_latch)],
        &gs.aliases,
    )?;

    let hit_leaves = std::mem::take(&mut ll.hit_leaf_blks);
    for (lblk, val_nid, leaf_aliases) in hit_leaves {
        let dst = ll.r_hit_out?;
        let mut cache = ll.base_cache();
        let mut temps = Vec::new();
        let r_val = ll.eval_pure(lblk, val_nid, &leaf_aliases, &mut cache, &mut temps)?;
        ll.ctx.mov_rr(lblk, dst, r_val);
        ll.free_temps(&mut cache, &mut temps);
        ll.ctx.jmp(lblk, hit_exit);
    }

    finish_latch_lowering(
        ll.ctx, func, plan, map, profile, &gs, clean_end, clean_rets, hit_end, hit_rets,
    )
}

impl<'a> LatchLower<'a> {
    fn emit_theta_body(&mut self, start_blk: usize) -> Option<usize> {
        let breg = &self.func.regions[self.plan.theta_body];
        let mut mut_targets: Vec<(usize, NodeId)> = self
            .plan
            .mut_slots
            .iter()
            .map(|&s| (s, breg.results[s + 1]))
            .collect();
        let latch_res = breg.results[self.plan.latch_slot + 1];
        let mut need = BTreeSet::new();
        for &(_, res) in &mut_targets {
            collect_needed_nodes(self.func, res, &mut need);
        }
        collect_needed_nodes(self.func, latch_res, &mut need);
        let (mut cache, mut temps, mut cur_blk) = (self.base_cache(), Vec::new(), start_blk);
        let aliases = self.aliases.clone();
        let mut slot_out_regs: BTreeMap<usize, PhysReg> = BTreeMap::new();
        let nodes = &breg.nodes;
        for (idx, &nid) in nodes.iter().enumerate() {
            if !need.contains(&nid) {
                continue;
            }
            if let Op::Gamma { branches, .. } = &self.func.nodes[nid].op {
                if branches.len() != 2 {
                    return None;
                }
                let proj_map = collect_gamma_proj_map(self.func, nid, &nodes[idx + 1..], &need);
                cur_blk = self.emit_gamma(
                    cur_blk,
                    nid,
                    &proj_map,
                    &mut mut_targets,
                    latch_res,
                    &aliases,
                    &mut cache,
                    &mut temps,
                    &mut slot_out_regs,
                    &nodes[idx + 1..],
                    &[],
                )?;
            } else if self.multi_use.contains(&nid)
                && !matches!(
                    self.func.nodes[nid].op,
                    Op::ConstInt(_) | Op::Project { .. }
                )
            {
                self.eval_pure(cur_blk, nid, &aliases, &mut cache, &mut temps)?;
            }
        }

        let mut pending_moves = Vec::new();
        for &(slot, res) in &mut_targets {
            if let Some(&out_r) = slot_out_regs.get(&slot) {
                let target_r = self.slot_regs[&slot];
                if out_r != target_r {
                    pending_moves.push((target_r, out_r));
                }
            } else {
                let r_val = self.eval_pure(cur_blk, res, &aliases, &mut cache, &mut temps)?;
                let target_r = self.slot_regs[&slot];
                if r_val != target_r {
                    pending_moves.push((target_r, r_val));
                }
            }
        }
        for (dst, src) in pending_moves {
            self.ctx.mov_rr(cur_blk, dst, src);
        }

        if !matches!(self.func.nodes[latch_res].op, Op::Project { .. }) {
            cur_blk = self.emit_latch_expr(cur_blk, latch_res, &aliases, &mut cache, &mut temps)?;
        }

        self.free_temps(&mut cache, &mut temps);
        Some(cur_blk)
    }

    fn emit_gamma(
        &mut self,
        cur_blk: usize,
        gamma_id: NodeId,
        proj_map: &[(usize, NodeId)],
        mut_targets: &mut [(usize, NodeId)],
        latch_res: NodeId,
        aliases: &BTreeMap<NodeId, NodeId>,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
        slot_out_regs: &mut BTreeMap<usize, PhysReg>,
        after_nodes: &[NodeId],
        parent_out_regs: &[(NodeId, PhysReg)],
    ) -> Option<usize> {
        let Op::Gamma {
            pred,
            inputs,
            branches,
            ..
        } = &self.func.nodes[gamma_id].op
        else {
            return None;
        };
        let (pred, inputs, branches) = (*pred, inputs.as_slice(), branches.as_slice());
        let br0 = &self.func.regions[branches[0]];

        let mut latch_out_idx: Option<usize> = None;
        let mut value_outs: Vec<(usize, NodeId, Option<usize>)> = Vec::new();
        for &(out_idx, proj_nid) in proj_map {
            if proj_nid == latch_res {
                latch_out_idx = Some(out_idx);
            } else {
                let target_slot = mut_targets
                    .iter()
                    .find(|&&(_, res)| res == proj_nid)
                    .map(|&(s, _)| s);
                value_outs.push((out_idx, proj_nid, target_slot));
            }
        }

        if let Some(static_pred) = self.eval_static_bool(pred, aliases) {
            let chosen = usize::from(static_pred);
            return self.emit_gamma_branch_inline(
                cur_blk,
                branches[chosen],
                inputs,
                &value_outs,
                latch_out_idx,
                aliases,
                cache,
                temps,
                slot_out_regs,
            );
        }

        let br0_passthrough = br0.nodes.iter().all(|&n| {
            matches!(
                self.func.nodes[n].op,
                Op::ConstInt(_) | Op::Cast { .. } | Op::BoundsCheck { .. }
            )
        }) && latch_out_idx.is_none_or(|idx| {
            resolve_branch_arg(self.func, br0, inputs, br0.results[idx], aliases) == self.tb_latch
        }) && value_outs.iter().all(|&(idx, _, _)| {
            let v = resolve_branch_arg(self.func, br0, inputs, br0.results[idx], aliases);
            cache.contains_key(&v) || resolve_const(self.func, v, aliases).is_some()
        });

        let mut out_regs: Vec<(usize, NodeId, PhysReg, Option<usize>)> = Vec::new();
        for &(out_idx, proj_nid, target_slot) in &value_outs {
            let br0_val =
                || resolve_branch_arg(self.func, br0, inputs, br0.results[out_idx], aliases);
            let can_reuse_slot = br0_passthrough
                && target_slot.is_some_and(|s| {
                    let arg_s = self.func.regions[self.plan.theta_body].arguments[s];
                    br0_val() == arg_s && !nodes_read_node(self.func, after_nodes, arg_s, aliases)
                });
            let parent_dst = if br0_passthrough {
                parent_out_regs
                    .iter()
                    .find(|&&(res_nid, _)| res_nid == proj_nid)
                    .and_then(|&(_, pr)| {
                        let v = br0_val();
                        (cache.get(&v) == Some(&pr)
                            && !nodes_read_node(self.func, after_nodes, v, aliases))
                        .then_some(pr)
                    })
            } else {
                None
            };
            let dst = if can_reuse_slot {
                let s = target_slot?;
                slot_out_regs.insert(s, self.slot_regs[&s]);
                self.slot_regs[&s]
            } else if let Some(pr) = parent_dst {
                pr
            } else {
                let r = self.ctx.alloc_gpr()?;
                temps.push(r);
                if br0_passthrough {
                    let v =
                        resolve_branch_arg(self.func, br0, inputs, br0.results[out_idx], aliases);
                    if let Some(&sr) = cache.get(&v) {
                        self.ctx.mov_rr(cur_blk, r, sr);
                    } else if let Some(c) = resolve_const(self.func, v, aliases) {
                        self.ctx.mov_imm(cur_blk, r, c);
                    }
                }
                r
            };
            cache.insert(proj_nid, dst);
            out_regs.push((out_idx, proj_nid, dst, target_slot));
        }

        if br0_passthrough {
            let mut patch_sites = Vec::new();
            let branch_blk = self.emit_cond_jump(
                cur_blk,
                pred,
                false,
                aliases,
                cache,
                temps,
                0,
                &mut patch_sites,
            )?;
            let br1_blk = self.emit_gamma_side(
                branch_blk,
                branches[1],
                inputs,
                &out_regs,
                latch_out_idx,
                aliases,
                cache,
            )?;
            let merge_blk = self.ctx.new_block(self.plan.theta_body, false, false);
            for (b_idx, ins_idx) in patch_sites {
                patch_cmp_br_target(&mut self.ctx, b_idx, ins_idx, merge_blk);
            }
            self.ctx.jmp(br1_blk, merge_blk);
            return Some(merge_blk);
        }

        let mut false_sites = Vec::new();
        let br1_entry = self.emit_cond_jump(
            cur_blk,
            pred,
            false,
            aliases,
            cache,
            temps,
            0,
            &mut false_sites,
        )?;
        let br1_end = self.emit_gamma_side(
            br1_entry,
            branches[1],
            inputs,
            &out_regs,
            latch_out_idx,
            aliases,
            cache,
        )?;

        let br0_blk = self.ctx.new_block(self.plan.theta_body, false, false);
        for (b_idx, ins_idx) in false_sites {
            patch_cmp_br_target(&mut self.ctx, b_idx, ins_idx, br0_blk);
        }
        let br0_end = self.emit_gamma_side(
            br0_blk,
            branches[0],
            inputs,
            &out_regs,
            latch_out_idx,
            aliases,
            cache,
        )?;

        let merge_blk = self.ctx.new_block(self.plan.theta_body, false, false);
        self.ctx.jmp(br1_end, merge_blk);
        self.ctx.jmp(br0_end, merge_blk);
        Some(merge_blk)
    }

    fn emit_gamma_side(
        &mut self,
        start_blk: usize,
        br_id: RegionId,
        inputs: &[NodeId],
        out_regs: &[(usize, NodeId, PhysReg, Option<usize>)],
        latch_out_idx: Option<usize>,
        aliases: &BTreeMap<NodeId, NodeId>,
        parent_cache: &BTreeMap<NodeId, PhysReg>,
    ) -> Option<usize> {
        let br_reg = &self.func.regions[br_id];
        let mut br_cache = parent_cache.clone();
        let mut br_temps = Vec::new();
        let mut br_aliases = aliases.clone();
        for (i, &inp) in inputs.iter().enumerate() {
            if !self.func.nodes[inp].ty.is_mem_token() {
                br_aliases.insert(br_reg.arguments[i], resolve_alias_node(inp, aliases));
            }
        }
        let end_blk = self.emit_branch_body(
            start_blk,
            br_id,
            out_regs,
            latch_out_idx,
            &br_aliases,
            &mut br_cache,
            &mut br_temps,
        )?;
        self.free_temps(&mut br_cache, &mut br_temps);
        Some(end_blk)
    }

    fn emit_gamma_branch_inline(
        &mut self,
        cur_blk: usize,
        br_id: RegionId,
        inputs: &[NodeId],
        value_outs: &[(usize, NodeId, Option<usize>)],
        latch_out_idx: Option<usize>,
        aliases: &BTreeMap<NodeId, NodeId>,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
        slot_out_regs: &mut BTreeMap<usize, PhysReg>,
    ) -> Option<usize> {
        let br_reg = &self.func.regions[br_id];
        let mut br_aliases = aliases.clone();
        for (i, &inp) in inputs.iter().enumerate() {
            if !self.func.nodes[inp].ty.is_mem_token() {
                br_aliases.insert(br_reg.arguments[i], resolve_alias_node(inp, aliases));
            }
        }
        let mut out_regs = Vec::new();
        for &(out_idx, proj_nid, target_slot) in value_outs {
            let dst = if let Some(s) = target_slot {
                slot_out_regs.insert(s, self.slot_regs[&s]);
                self.slot_regs[&s]
            } else {
                let r = self.ctx.alloc_gpr()?;
                temps.push(r);
                r
            };
            cache.insert(proj_nid, dst);
            out_regs.push((out_idx, proj_nid, dst, target_slot));
        }
        self.emit_branch_body(
            cur_blk,
            br_id,
            &out_regs,
            latch_out_idx,
            &br_aliases,
            cache,
            temps,
        )
    }

    fn emit_branch_body(
        &mut self,
        start_blk: usize,
        br_id: RegionId,
        out_regs: &[(usize, NodeId, PhysReg, Option<usize>)],
        latch_out_idx: Option<usize>,
        aliases: &BTreeMap<NodeId, NodeId>,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
    ) -> Option<usize> {
        let br_reg = &self.func.regions[br_id];
        let mut need = BTreeSet::new();
        for &(out_idx, _, _, _) in out_regs {
            collect_needed_nodes(self.func, br_reg.results[out_idx], &mut need);
        }
        if let Some(l_idx) = latch_out_idx {
            collect_needed_nodes(self.func, br_reg.results[l_idx], &mut need);
        }

        let mut cur_blk = start_blk;
        let mut inner_outs: BTreeMap<usize, PhysReg> = BTreeMap::new();
        let parent_out_pairs: Vec<(NodeId, PhysReg)> = out_regs
            .iter()
            .map(|&(out_idx, _, dst, _)| (br_reg.results[out_idx], dst))
            .collect();
        let nodes = &br_reg.nodes;
        let mut idx = 0usize;
        while idx < nodes.len() {
            let nid = nodes[idx];
            idx += 1;
            if !need.contains(&nid) {
                continue;
            }
            if let Op::Gamma { branches, .. } = &self.func.nodes[nid].op {
                if branches.len() != 2 {
                    return None;
                }
                let proj_map = collect_gamma_proj_map(self.func, nid, &nodes[idx..], &need);
                let latch_res = latch_out_idx.map_or(usize::MAX, |li| br_reg.results[li]);
                let mut empty_targets = Vec::new();
                cur_blk = self.emit_gamma(
                    cur_blk,
                    nid,
                    &proj_map,
                    &mut empty_targets,
                    latch_res,
                    aliases,
                    cache,
                    temps,
                    &mut inner_outs,
                    &nodes[idx..],
                    &parent_out_pairs,
                )?;
            }
        }

        let mut pending_moves = Vec::new();
        for (idx_o, &(out_idx, _, dst, _)) in out_regs.iter().enumerate() {
            let res = br_reg.results[out_idx];
            let mut other_roots: Vec<NodeId> = out_regs[idx_o + 1..]
                .iter()
                .map(|&(oi, _, _, _)| br_reg.results[oi])
                .collect();
            if let Some(l_idx) = latch_out_idx {
                other_roots.push(br_reg.results[l_idx]);
            }
            let inplace_old = (!cache.contains_key(&res))
                .then(|| {
                    can_eval_inplace_to_dst(
                        self.func,
                        res,
                        dst,
                        cache,
                        &other_roots,
                        self.multi_use.contains(&res),
                        aliases,
                    )
                })
                .flatten();
            self.inplace_dst = inplace_old.as_ref().map(|_| dst);
            let r_val = self.eval_pure(cur_blk, res, aliases, cache, temps)?;
            self.inplace_dst = None;
            if let Some(old_nids) = inplace_old
                && r_val == dst
            {
                for old_nid in old_nids {
                    cache.remove(&old_nid);
                }
            }
            if r_val != dst {
                pending_moves.push((dst, r_val));
            }
        }
        for (dst, src) in pending_moves {
            self.ctx.mov_rr(cur_blk, dst, src);
        }

        if let Some(l_idx) = latch_out_idx {
            let l_res = br_reg.results[l_idx];
            if !matches!(self.func.nodes[l_res].op, Op::Project { .. }) {
                cur_blk = self.emit_latch_expr(cur_blk, l_res, aliases, cache, temps)?;
            }
        }
        Some(cur_blk)
    }
}
