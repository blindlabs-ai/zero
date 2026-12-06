//! Pure read-only prefix `Gamma` lowering for outer guard regions in `monoid_avx2`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, PhysReg, RegionId};

use super::super::types::LowerCtx;
use super::cold_host::{emit_cold_region_range, has_cold_ops_in_range};
use super::expr::ExprUseTracker;
use super::guard_epilogue::{EvalEnv, visit_fail_uses};

fn is_pure_readonly_gamma(func: &Function, nid: NodeId) -> bool {
    let Op::Gamma { branches, .. } = &func.nodes[nid].op else {
        return false;
    };
    if branches.len() != 2
        || !branches.iter().any(|&b| {
            func.regions[b]
                .nodes
                .iter()
                .any(|&bn| matches!(func.nodes[bn].op, Op::Load { .. }))
        })
    {
        return false;
    }
    branches.iter().all(|&b| {
        func.regions[b]
            .nodes
            .iter()
            .all(|&bn| match &func.nodes[bn].op {
                Op::HostEffect { .. }
                | Op::Store { .. }
                | Op::Theta { .. }
                | Op::Gamma { .. }
                | Op::Alloc { .. }
                | Op::Free { .. }
                | Op::Init { .. }
                | Op::CheckGen { .. }
                | Op::Div(..)
                | Op::Rem(..) => false,
                Op::Load { buf, .. } => func.bufs.get(usize::from(*buf)).is_some_and(|d| {
                    matches!(d.access, BufAccess::ReadOnly | BufAccess::LookupTable(_))
                }),
                _ => true,
            })
    })
}

fn emit_pure_readonly_gamma(
    ctx: &mut LowerCtx,
    ev: &mut EvalEnv<'_>,
    reg_id: RegionId,
    gamma_id: NodeId,
    cur_blk: usize,
) -> Option<usize> {
    let Op::Gamma {
        pred,
        inputs,
        branches,
        output_tys,
    } = &ev.func.nodes[gamma_id].op
    else {
        return None;
    };
    let prev_alloc_len = ev.allocs.len();
    let prev_cached: BTreeSet<NodeId> = ev.cache.keys().copied().collect();
    let r_pred = ctx.eval_expr_in_env(
        ev.func,
        *pred,
        cur_blk,
        ev.map,
        &mut ev.cache,
        &ev.aliases,
        Some(&mut ev.allocs),
    )?;
    let mut pred_bool_regs = Vec::new();
    ev.cache.retain(|&nid, &mut r| {
        if !prev_cached.contains(&nid) && ev.func.nodes[nid].ty == ElemTy::Bool {
            if !pred_bool_regs.contains(&r) {
                pred_bool_regs.push(r);
            }
            false
        } else {
            true
        }
    });
    let br0_blk = ctx.new_block(branches[0], false, false);
    let br1_blk = ctx.new_block(branches[1], false, false);
    let join_blk = ctx.new_block(reg_id, false, false);
    ctx.branch_if(cur_blk, r_pred, false, br1_blk);
    for r in pred_bool_regs {
        if !ev.cache.values().any(|&cr| cr == r)
            && let Some(pos) = ev.allocs[prev_alloc_len..].iter().position(|&ar| ar == r)
        {
            ev.allocs.remove(prev_alloc_len + pos);
            ctx.free_gpr(r);
        }
    }
    let mut out_regs: Vec<Option<PhysReg>> = Vec::with_capacity(output_tys.len());
    for ty in output_tys {
        if ty.is_mem_token() {
            out_regs.push(None);
        } else {
            let r_out = ctx.alloc_gpr()?;
            ev.allocs.push(r_out);
            out_regs.push(Some(r_out));
        }
    }

    for (br_idx, &br_blk) in [br0_blk, br1_blk].iter().enumerate() {
        let breg = &ev.func.regions[branches[br_idx]];
        let mut br_aliases = ev.aliases.clone();
        for (i, &inp) in inputs.iter().enumerate() {
            if !ev.func.nodes[inp].ty.is_mem_token() {
                br_aliases.insert(breg.arguments[i], inp);
            }
        }
        let mut br_cache = ev.cache.clone();
        let mut br_allocs = Vec::new();
        for (slot, r_opt) in out_regs.iter().enumerate() {
            if let Some(r_out) = *r_opt {
                let res_id = *breg.results.get(slot)?;
                let r_val = ctx.eval_expr_in_env(
                    ev.func,
                    res_id,
                    br_blk,
                    ev.map,
                    &mut br_cache,
                    &br_aliases,
                    Some(&mut br_allocs),
                )?;
                ctx.mov_rr(br_blk, r_out, r_val);
            }
        }
        for r in br_allocs {
            ctx.free_gpr(r);
        }
        ctx.jmp(br_blk, join_blk);
    }

    for &nid in &ev.func.regions[reg_id].nodes {
        if let Op::Project { owner, index } = ev.func.nodes[nid].op
            && owner == gamma_id
            && let Some(Some(r_out)) = out_regs.get(index)
        {
            ev.cache.insert(nid, *r_out);
        }
    }
    Some(join_blk)
}

/// Emit a region prefix up to `end_pos`, lowering pure read-only conditional-load
/// `Gamma` diamonds inline alongside cold prefix ops.
pub(super) fn emit_prefix_region(
    ctx: &mut LowerCtx,
    ev: &mut EvalEnv<'_>,
    reg_id: RegionId,
    end_pos: usize,
    mut cur_blk: usize,
) -> Option<usize> {
    let nodes = &ev.func.regions[reg_id].nodes;
    let mut seg_start = 0usize;
    for pos in 0..end_pos {
        let nid = nodes[pos];
        if is_pure_readonly_gamma(ev.func, nid) {
            if has_cold_ops_in_range(ev.func, reg_id, seg_start, pos) {
                cur_blk = emit_cold_region_range(ctx, ev, reg_id, seg_start, pos, cur_blk)?;
            }
            cur_blk = emit_pure_readonly_gamma(ctx, ev, reg_id, nid, cur_blk)?;
            seg_start = pos + 1;
        }
    }
    if has_cold_ops_in_range(ev.func, reg_id, seg_start, end_pos) {
        cur_blk = emit_cold_region_range(ctx, ev, reg_id, seg_start, end_pos, cur_blk)?;
    }
    Some(cur_blk)
}

/// Evaluates an outer guard predicate while freeing sub-expression temporaries
/// not live in `cache` or subsequent fail/root results.
pub(super) fn eval_guard_pred_tracked(
    ctx: &mut LowerCtx,
    ev: &mut EvalEnv<'_>,
    gamma_idx: usize,
    pred: NodeId,
    cur_blk: usize,
) -> Option<PhysReg> {
    let empty_pm = BTreeMap::new();
    let mut uses = BTreeMap::new();
    visit_fail_uses(ev.func, pred, &ev.aliases, &empty_pm, &mut uses);
    for &nid in ev.cache.keys() {
        uses.entry(nid).and_modify(|c| *c += 1).or_insert(1);
    }
    for &(g_id, c_br) in &ev.loc.outer_gamma_chain[gamma_idx..] {
        if let Op::Gamma { branches, .. } = &ev.func.nodes[g_id].op
            && let Some(&er) = branches.get(1 - c_br)
        {
            for &r in &ev.func.regions[er].results {
                uses.entry(r).and_modify(|c| *c += 1).or_insert(1);
            }
        }
    }
    for &r in &ev.func.regions[ev.func.root_region].results {
        uses.entry(r).and_modify(|c| *c += 1).or_insert(1);
    }
    let mut tracker = ExprUseTracker {
        project_map: empty_pm,
        uses,
    };
    ctx.eval_expr_tracked(
        ev.func,
        pred,
        cur_blk,
        ev.map,
        &mut ev.cache,
        &ev.aliases,
        &ev.const_bools,
        Some(&mut ev.allocs),
        Some(&mut tracker),
    )
}
