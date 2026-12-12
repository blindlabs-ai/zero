//! Pure `Gamma` passthrough pruning and `adt_pack` `VariantPackingSolver`
//! `2x u32 -> u64` invariant packing for tight `ThetaBody` register budgets.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};
use crate::opt::adt_pack::{
    AdtSchema, VariantSchema, emit_decode_field_node, emit_encode_variant_nodes, solve_adt_packing,
};
use crate::opt::ir_util::remap_op_ids;

/// Prunes pure passthrough output slots from non-protected `Op::Gamma` nodes.
pub fn prune_invariant_passthroughs(
    func: &mut Function,
    protected_nodes: Option<&[bool]>,
    protected_regions: Option<&[bool]>,
) {
    let _ = prune_invariant_passthroughs_status(func, protected_nodes, protected_regions);
}

pub(super) fn prune_invariant_passthroughs_status(
    func: &mut Function,
    protected_nodes: Option<&[bool]>,
    protected_regions: Option<&[bool]>,
) -> bool {
    if func.regions.len() <= 1 {
        return false;
    }
    let mut changed = false;
    let mut region_stack = vec![func.root_region];
    let mut regions_post = Vec::new();
    while let Some(rid) = region_stack.pop() {
        regions_post.push(rid);
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => region_stack.extend(branches.iter().copied()),
                Op::Theta { body, .. } => region_stack.push(*body),
                _ => {}
            }
        }
    }

    for &rid in regions_post.iter().rev() {
        let nodes = func.regions[rid].nodes.clone();
        for nid in nodes {
            if protected_nodes.is_some_and(|p| p.get(nid).copied().unwrap_or(false)) {
                continue;
            }
            let Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } = func.nodes[nid].op.clone()
            else {
                continue;
            };
            if branches.is_empty()
                || branches.iter().any(|&br| {
                    protected_regions.is_some_and(|p| p.get(br).copied().unwrap_or(false))
                })
            {
                continue;
            }
            let mut protected_out = vec![false; output_tys.len()];
            if let Some(pnodes) = protected_nodes {
                for &cand in &func.regions[rid].nodes {
                    if pnodes.get(cand).copied().unwrap_or(false)
                        && let Op::Project { owner, index } = func.nodes[cand].op
                        && owner == nid
                        && index < protected_out.len()
                    {
                        protected_out[index] = true;
                    }
                }
            }
            let mut out_replacement: Vec<Option<NodeId>> = vec![None; output_tys.len()];
            for (out_idx, repl) in out_replacement.iter_mut().enumerate() {
                if protected_out[out_idx] {
                    continue;
                }
                let mut shared_slot: Option<usize> = None;
                let mut ok = true;
                for &br in &branches {
                    let Some(&res_id) = func.regions[br].results.get(out_idx) else {
                        ok = false;
                        break;
                    };
                    if let Op::RegionArg {
                        region,
                        index: slot,
                    } = func.nodes[res_id].op
                        && region == br
                    {
                        match shared_slot {
                            None => shared_slot = Some(slot),
                            Some(prev) if prev == slot => {}
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok
                    && let Some(slot) = shared_slot
                    && let Some(&in_id) = inputs.get(slot)
                    && !output_tys[out_idx].is_mem_token()
                {
                    *repl = Some(in_id);
                }
            }
            if !out_replacement.iter().any(|r| r.is_some()) {
                continue;
            }
            let mut proj_map = BTreeMap::new();
            let mut new_out_idx = Vec::with_capacity(output_tys.len());
            let mut next_idx = 0usize;
            for repl in &out_replacement {
                if repl.is_some() {
                    new_out_idx.push(None);
                } else {
                    new_out_idx.push(Some(next_idx));
                    next_idx += 1;
                }
            }
            for &cand in &func.regions[rid].nodes {
                if let Op::Project { owner, index } = func.nodes[cand].op
                    && owner == nid
                {
                    if let Some(Some(in_id)) = out_replacement.get(index) {
                        proj_map.insert(cand, *in_id);
                    } else if let Some(Some(mapped_i)) = new_out_idx.get(index) {
                        func.nodes[cand].op = Op::Project {
                            owner: nid,
                            index: *mapped_i,
                        };
                    }
                }
            }
            if !proj_map.is_empty() {
                let mut remap_stack = vec![rid];
                while let Some(cur_r) = remap_stack.pop() {
                    let cur_nodes = func.regions[cur_r].nodes.clone();
                    for cand in cur_nodes {
                        remap_op_ids(&mut func.nodes[cand].op, |id| {
                            proj_map.get(&id).copied().unwrap_or(id)
                        });
                        match &func.nodes[cand].op {
                            Op::Gamma { branches, .. } => {
                                remap_stack.extend(branches.iter().copied())
                            }
                            Op::Theta { body, .. } => remap_stack.push(*body),
                            _ => {}
                        }
                    }
                    for res in &mut func.regions[cur_r].results {
                        if let Some(&m) = proj_map.get(res) {
                            *res = m;
                        }
                    }
                    for guard in func.regions[cur_r].proof_guards.values_mut() {
                        if let Some(&m) = proj_map.get(guard) {
                            *guard = m;
                        }
                    }
                }
                func.regions[rid]
                    .nodes
                    .retain(|id| !proj_map.contains_key(id));
            }
            let mut new_tys = Vec::with_capacity(next_idx);
            for (idx, ty) in output_tys.iter().enumerate() {
                if out_replacement[idx].is_none() {
                    new_tys.push(*ty);
                }
            }
            for &br in &branches {
                let old_res = std::mem::take(&mut func.regions[br].results);
                func.regions[br].results = old_res
                    .into_iter()
                    .enumerate()
                    .filter(|(idx, _)| out_replacement[*idx].is_none())
                    .map(|(_, r)| r)
                    .collect();
            }
            let mut slot_used = vec![false; inputs.len()];
            let mut tmp = Vec::new();
            for &br in &branches {
                let mut arg_to_slot = BTreeMap::new();
                for (s, &aid) in func.regions[br].arguments.iter().enumerate() {
                    arg_to_slot.insert(aid, s);
                }
                let mut br_stack = vec![br];
                while let Some(cur_r) = br_stack.pop() {
                    let breg = &func.regions[cur_r];
                    for &bnid in &breg.nodes {
                        tmp.clear();
                        func.nodes[bnid].op.operands(&mut tmp);
                        for &op_id in &tmp {
                            if let Some(&s) = arg_to_slot.get(&op_id) {
                                slot_used[s] = true;
                            }
                        }
                        match &func.nodes[bnid].op {
                            Op::Gamma { branches, .. } => br_stack.extend(branches.iter().copied()),
                            Op::Theta { body, .. } => br_stack.push(*body),
                            _ => {}
                        }
                    }
                    for &res_id in &breg.results {
                        if let Some(&s) = arg_to_slot.get(&res_id) {
                            slot_used[s] = true;
                        }
                    }
                    for &guard_id in breg.proof_guards.values() {
                        if let Some(&s) = arg_to_slot.get(&guard_id) {
                            slot_used[s] = true;
                        }
                    }
                }
            }
            let new_inputs: Vec<NodeId> = inputs
                .iter()
                .enumerate()
                .filter(|(s, _)| slot_used[*s])
                .map(|(_, &id)| id)
                .collect();
            for &br in &branches {
                let old_args = std::mem::take(&mut func.regions[br].arguments);
                let mut kept_args = Vec::with_capacity(new_inputs.len());
                for (s, aid) in old_args.into_iter().enumerate() {
                    if slot_used[s] {
                        let new_s = kept_args.len();
                        func.nodes[aid].op = Op::RegionArg {
                            region: br,
                            index: new_s,
                        };
                        kept_args.push(aid);
                    }
                }
                func.regions[br].arguments = kept_args;
            }
            func.nodes[nid].op = Op::Gamma {
                pred,
                inputs: new_inputs,
                branches,
                output_tys: new_tys,
            };
            changed = true;
        }
    }
    changed
}

/// Packs pairs of outer loop-invariant `U32` values used inside a high-pressure
/// `ThetaBody` into a single `U64` carrier via `adt_pack::VariantPackingSolver`
/// (`+0` TCB pure `Shl`/`BitOr`/`Ushr`/`BitAnd`).
pub fn pack_theta_u32_invariants(
    func: &mut Function,
    theta_nid: NodeId,
    protected_nodes: Option<&[bool]>,
) -> bool {
    let Op::Theta { body, .. } = func.nodes[theta_nid].op else {
        return false;
    };
    let parent_rid = func.nodes[theta_nid].region;
    if protected_nodes.is_some_and(|p| p.get(theta_nid).copied().unwrap_or(false)) {
        return false;
    }

    let mut sub_regions = Vec::new();
    let mut stack = vec![body];
    while let Some(r) = stack.pop() {
        sub_regions.push(r);
        for &nid in &func.regions[r].nodes {
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => stack.extend(branches.iter().copied()),
                Op::Theta { body: b, .. } => stack.push(*b),
                _ => {}
            }
        }
    }
    let sub_set: BTreeSet<RegionId> = sub_regions.iter().copied().collect();

    let mut outer_u32: Vec<NodeId> = Vec::new();
    let mut ops = Vec::new();
    for &r in &sub_regions {
        for &nid in &func.regions[r].nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if !sub_set.contains(&func.nodes[op_id].region)
                    && func.nodes[op_id].ty == ElemTy::U32
                    && !matches!(
                        func.nodes[op_id].op,
                        Op::ConstInt(_)
                            | Op::Broadcast { .. }
                            | Op::Shuffle { .. }
                            | Op::NarrowPack { .. }
                    )
                    && !outer_u32.contains(&op_id)
                {
                    outer_u32.push(op_id);
                }
            }
        }
    }
    if outer_u32.len() < 2 {
        return false;
    }
    let Ok(v) = VariantSchema::from_widths(0, &[32, 32]) else {
        return false;
    };
    let Ok(schema) = AdtSchema::from_variants(&[v]) else {
        return false;
    };
    let Ok(plan) = solve_adt_packing(&schema) else {
        return false;
    };

    let mut changed = false;
    for pair in outer_u32.chunks_exact(2) {
        let (a, b) = (pair[0], pair[1]);
        let before_len = func.nodes.len();
        let Ok(packed_id) = emit_encode_variant_nodes(func, parent_rid, &plan, 0, &[a, b]) else {
            continue;
        };
        let encoded_nodes: Vec<NodeId> = (before_len..func.nodes.len()).collect();
        let pnodes = &mut func.regions[parent_rid].nodes;
        pnodes.retain(|id| !encoded_nodes.contains(id));
        if let Some(pos) = pnodes.iter().position(|&id| id == theta_nid) {
            pnodes.splice(pos..pos, encoded_nodes);
        } else {
            pnodes.extend(encoded_nodes);
        }
        for &r in &sub_regions {
            let rnodes = func.regions[r].nodes.clone();
            for nid in rnodes {
                if protected_nodes.is_some_and(|p| p.get(nid).copied().unwrap_or(false)) {
                    continue;
                }
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                let uses_a = ops.contains(&a);
                let uses_b = ops.contains(&b);
                if !uses_a && !uses_b {
                    continue;
                }
                let mut inserted = Vec::new();
                let dec_a = if uses_a {
                    let s0 = func.nodes.len();
                    let Ok(d) = emit_decode_field_node(func, r, &plan, packed_id, 0, 0) else {
                        continue;
                    };
                    inserted.extend(s0..func.nodes.len());
                    Some(d)
                } else {
                    None
                };
                let dec_b = if uses_b {
                    let s0 = func.nodes.len();
                    let Ok(d) = emit_decode_field_node(func, r, &plan, packed_id, 0, 1) else {
                        continue;
                    };
                    inserted.extend(s0..func.nodes.len());
                    Some(d)
                } else {
                    None
                };
                remap_op_ids(&mut func.nodes[nid].op, |id| {
                    if id == a {
                        dec_a.unwrap_or(id)
                    } else if id == b {
                        dec_b.unwrap_or(id)
                    } else {
                        id
                    }
                });
                let rlist = &mut func.regions[r].nodes;
                rlist.retain(|id| !inserted.contains(id));
                if let Some(pos) = rlist.iter().position(|&id| id == nid) {
                    rlist.splice(pos..pos, inserted);
                }
            }
        }
        changed = true;
    }
    changed
}

fn is_equiv_through_gamma(func: &Function, expr: NodeId, target: NodeId, depth: usize) -> bool {
    if expr == target {
        return true;
    }
    if depth >= 6 {
        return false;
    }
    let Op::Project { owner, index } = func.nodes[expr].op else {
        return false;
    };
    let Op::Gamma {
        inputs, branches, ..
    } = &func.nodes[owner].op
    else {
        return false;
    };
    if branches.is_empty() {
        return false;
    }
    branches.iter().all(|&br| {
        let breg = &func.regions[br];
        let Some(&res) = breg.results.get(index) else {
            return false;
        };
        if let Op::RegionArg {
            region,
            index: slot,
        } = func.nodes[res].op
            && region == br
            && let Some(&in_id) = inputs.get(slot)
        {
            return is_equiv_through_gamma(func, in_id, target, depth + 1);
        }
        false
    })
}

pub(super) fn dedup_region_invariants(
    func: &mut Function,
    rid: RegionId,
    env: &BTreeMap<NodeId, NodeId>,
    protected_nodes: Option<&[bool]>,
) -> bool {
    let mut changed = false;
    if !env.is_empty() {
        let nids = func.regions[rid].nodes.clone();
        for nid in nids {
            if protected_nodes.is_some_and(|p| p.get(nid).copied().unwrap_or(false)) {
                continue;
            }
            remap_op_ids(&mut func.nodes[nid].op, |id| {
                env.get(&id).copied().unwrap_or(id)
            });
            changed = true;
        }
        for res in &mut func.regions[rid].results {
            if let Some(&mapped) = env.get(res) {
                *res = mapped;
                changed = true;
            }
        }
        for guard in func.regions[rid].proof_guards.values_mut() {
            if let Some(&mapped) = env.get(guard) {
                *guard = mapped;
                changed = true;
            }
        }
    }

    let children: Vec<NodeId> = func.regions[rid].nodes.clone();
    for nid in children {
        match func.nodes[nid].op.clone() {
            Op::Gamma {
                inputs, branches, ..
            } => {
                for br in branches {
                    let mut sub_env = BTreeMap::new();
                    let bargs = func.regions[br].arguments.clone();
                    for (slot, &arg_id) in bargs.iter().enumerate() {
                        if let Some(&in_id) = inputs.get(slot)
                            && !func.nodes[arg_id].ty.is_mem_token()
                        {
                            sub_env.insert(in_id, arg_id);
                            for (&outer_k, &mapped_v) in env {
                                if mapped_v == in_id {
                                    sub_env.insert(outer_k, arg_id);
                                }
                            }
                        }
                    }
                    if dedup_region_invariants(func, br, &sub_env, protected_nodes) {
                        changed = true;
                    }
                }
            }
            Op::Theta { inputs, body, .. } => {
                let mut sub_env = BTreeMap::new();
                let bargs = func.regions[body].arguments.clone();
                for (slot, &arg_id) in bargs.iter().enumerate() {
                    let Some(&in_id) = inputs.get(slot) else {
                        continue;
                    };
                    let Some(&res_id) = func.regions[body].results.get(slot + 1) else {
                        continue;
                    };
                    if !func.nodes[arg_id].ty.is_mem_token()
                        && is_equiv_through_gamma(func, res_id, arg_id, 0)
                    {
                        func.regions[body].results[slot + 1] = arg_id;
                        changed = true;
                        sub_env.insert(in_id, arg_id);
                        for (&outer_k, &mapped_v) in env {
                            if mapped_v == in_id {
                                sub_env.insert(outer_k, arg_id);
                            }
                        }
                    }
                }
                if dedup_region_invariants(func, body, &sub_env, protected_nodes) {
                    changed = true;
                }
            }
            _ => {}
        }
    }
    changed
}
