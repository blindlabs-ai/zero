use std::collections::BTreeMap;

use crate::ir::{BufAccess, NodeId, Op, PhysReg, RegionId};
use crate::monoid::{const_i64, unwrap_idx_and_cast};

use super::super::super::types::LowerCtx;
use super::super::ctx::CtxStep;
use super::super::expr::{canon_expr_node, const_bool_val};
use super::super::guard_epilogue::bind_owner_projects;
use super::env::{
    ColdEnv, bind_cold_const_bools, eval_ev, eval_with_stmt_tracker, release_dead_local_allocs,
    release_dead_stmt_roots,
};
use super::is_wire_passthrough;
use super::liveness::compute_last_uses;
use super::schedule::emit_cold_results_impl;
use crate::asm::isle::lower::class_for_elem;
use crate::asm::isle::simd_loop::region_any_op;
use crate::asm::isle::{LoweredOp, SelectedClass};

fn emit_cold_theta(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    reg_id: RegionId,
    nid: NodeId,
    pos: usize,
    inputs: &[NodeId],
    body: RegionId,
    cur_blk: usize,
    last_use: &BTreeMap<NodeId, usize>,
) -> Option<usize> {
    let func = ev.func;
    let breg = &func.regions[body];
    if breg.arguments.len() != inputs.len()
        || breg.results.len() != inputs.len() + 1
        || breg.results.is_empty()
    {
        return None;
    }
    if breg.nodes.iter().any(|&bn| {
        matches!(
            func.nodes[bn].op,
            Op::Alloc { .. } | Op::Free { .. } | Op::Init { .. } | Op::CheckGen { .. }
        )
    }) {
        return None;
    }
    let mut slot_regs: Vec<Option<PhysReg>> = Vec::with_capacity(inputs.len());
    for (slot, &arg_id) in breg.arguments.iter().enumerate() {
        if func.nodes[arg_id].ty.is_mem_token() {
            slot_regs.push(None);
        } else {
            let init_r = eval_ev(ctx, ev, inputs[slot], cur_blk)?;
            let sr = ctx.alloc_gpr()?;
            if init_r != sr {
                ctx.mov_rr(cur_blk, sr, init_r);
            }
            slot_regs.push(Some(sr));
        }
    }
    let hdr_blk = ctx.new_block(body, true, true);
    ctx.emit_steps(cur_blk, &[CtxStep::Jmp(hdr_blk)]);

    let mut theta_env = ColdEnv {
        func,
        map: ev.map,
        cache: ev.cache.clone(),
        aliases: ev.aliases.clone(),
        const_bools: ev.const_bools.clone(),
        allocs: Vec::new(),
        tracker: None,
    };
    for (slot, &maybe_sr) in slot_regs.iter().enumerate() {
        if let Some(sr) = maybe_sr {
            theta_env.cache.insert(breg.arguments[slot], sr);
        }
    }
    let (body_end, res_regs) = emit_cold_results_impl(ctx, &mut theta_env, body, 0, hdr_blk)?;
    let raw_cond = res_regs[0]?;
    let eff_cond = if slot_regs.contains(&Some(raw_cond)) {
        let tmp = ctx.alloc_gpr()?;
        theta_env.allocs.push(tmp);
        ctx.mov_rr(body_end, tmp, raw_cond);
        tmp
    } else {
        raw_cond
    };
    let mut moves: Vec<(PhysReg, PhysReg)> = slot_regs
        .iter()
        .enumerate()
        .filter_map(|(slot, &dst_opt)| {
            let dst = dst_opt?;
            let src = res_regs.get(slot + 1).copied().flatten()?;
            (dst != src).then_some((dst, src))
        })
        .collect();
    while !moves.is_empty() {
        if let Some(i) = moves
            .iter()
            .position(|&(d, _)| moves.iter().all(|&(_, s)| s != d))
        {
            let (d, s) = moves.swap_remove(i);
            ctx.mov_rr(body_end, d, s);
        } else {
            let tmp = ctx.alloc_gpr()?;
            let (d0, s0) = moves[0];
            ctx.mov_rr(body_end, tmp, s0);
            for m in &mut moves {
                if m.1 == s0 {
                    m.1 = tmp;
                }
            }
            ctx.mov_rr(body_end, d0, tmp);
            moves.swap_remove(0);
            ctx.free_gpr(tmp);
        }
    }
    ctx.branch_if(body_end, eff_cond, false, hdr_blk);
    let exit_blk = ctx.new_block(reg_id, false, false);
    ctx.emit_steps(body_end, &[CtxStep::Jmp(exit_blk)]);
    for r in theta_env.allocs {
        ctx.free_gpr(r);
    }
    for (slot, maybe_sr) in slot_regs.into_iter().enumerate() {
        let Some(sr) = maybe_sr else { continue };
        let mut used = false;
        for (pnid, pnode) in func.nodes.iter().enumerate() {
            if let Op::Project { owner, index } = pnode.op
                && owner == nid
                && index == slot
                && last_use.get(&pnid).copied().is_some_and(|lu| lu > pos)
            {
                ev.cache.insert(pnid, sr);
                used = true;
            }
        }
        if used {
            ev.allocs.push(sr);
        } else {
            ctx.free_gpr(sr);
        }
    }
    Some(exit_blk)
}

pub(super) fn emit_cold_load(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    nid: NodeId,
    buf: u8,
    idx: NodeId,
    pos: usize,
    cur_blk: usize,
    last_use: &BTreeMap<NodeId, usize>,
) -> Option<()> {
    let func = ev.func;
    let decl = func.bufs.get(usize::from(buf))?;
    if decl.elem_ty.is_float()
        || !matches!(
            decl.access,
            BufAccess::ReadOnly | BufAccess::LookupTable(_) | BufAccess::MutNoAlias
        )
    {
        return None;
    }
    let u = unwrap_idx_and_cast(func, idx);
    let idx_r = if const_i64(func, u) == Some(0) {
        None
    } else {
        Some(eval_with_stmt_tracker(ev, &[u], pos, last_use, |ev| {
            eval_ev(ctx, ev, u, cur_blk)
        })?)
    };
    let dst = ctx.alloc_gpr()?;
    ev.allocs.push(dst);
    ev.cache.insert(nid, dst);
    let step = CtxStep::Load(
        class_for_elem(decl.elem_ty),
        dst,
        buf,
        idx_r,
        0,
        decl.elem_ty,
        1,
    );
    ctx.emit_steps(cur_blk, &[step]);
    if idx_r.is_some() {
        release_dead_stmt_roots(ctx, ev, &[u], pos, last_use);
    }
    Some(())
}

pub(super) fn emit_cold_range_impl(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    reg_id: RegionId,
    start_pos: usize,
    end_pos: usize,
    cur_blk: usize,
) -> Option<usize> {
    emit_cold_range_with_deferred(ctx, ev, reg_id, start_pos, end_pos, cur_blk, None)
}

pub(super) fn emit_cold_range_with_deferred(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    reg_id: RegionId,
    start_pos: usize,
    end_pos: usize,
    mut cur_blk: usize,
    mut deferred_loads: Option<&mut Vec<NodeId>>,
) -> Option<usize> {
    let func = ev.func;
    let nodes = func.regions[reg_id].nodes.get(start_pos..end_pos)?;
    let last_use = compute_last_uses(
        func,
        reg_id,
        start_pos,
        end_pos,
        true,
        &ev.const_bools,
        &ev.aliases,
        &ev.cache,
    );
    let mut local_defs = Vec::new();
    for (offset, &nid) in nodes.iter().enumerate() {
        let pos = start_pos + offset;
        local_defs.push(nid);
        match &func.nodes[nid].op {
            Op::HostEffect { op_tag, args, .. } => {
                let arg_regs = eval_with_stmt_tracker(ev, args, pos, &last_use, |ev| {
                    let mut out = Vec::with_capacity(args.len());
                    for &a in args {
                        out.push(eval_ev(ctx, ev, a, cur_blk)?);
                    }
                    Some(out)
                })?;
                let dst = if func.nodes[nid].ty.is_mem_token() {
                    None
                } else {
                    let r = ctx.alloc_gpr()?;
                    ev.allocs.push(r);
                    ev.cache.insert(nid, r);
                    Some(r)
                };
                let op = LoweredOp::HostBarrier {
                    op_tag: *op_tag,
                    args: arg_regs,
                    dst,
                };
                ctx.emit(cur_blk, op, SelectedClass::Scalar64);
                release_dead_stmt_roots(ctx, ev, args, pos, &last_use);
                release_dead_local_allocs(ctx, ev, &local_defs, pos, &last_use);
            }
            Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } if branches.len() == 2
                && !branches.iter().all(|&b| is_wire_passthrough(func, b))
                && !branches
                    .iter()
                    .any(|&b| region_any_op(func, b, &|op| matches!(op, Op::Theta { .. }))) =>
            {
                if let Some(b) = const_bool_val(func, *pred, &ev.const_bools, &ev.aliases) {
                    let br_id = *branches.get(usize::from(b))?;
                    let br_reg = &func.regions[br_id];
                    for (i, &inp) in inputs.iter().enumerate() {
                        if !func.nodes[inp].ty.is_mem_token() {
                            ev.aliases.insert(br_reg.arguments[i], inp);
                        }
                    }
                    let (br_end, br_rets) = emit_cold_results_impl(ctx, ev, br_id, 0, cur_blk)?;
                    bind_owner_projects(func, nid, &br_rets, &mut ev.cache);
                    bind_cold_const_bools(func, nid, &br_reg.results, ev);
                    cur_blk = br_end;
                    release_dead_local_allocs(ctx, ev, &local_defs, pos, &last_use);
                    continue;
                }
                let r_pred = eval_ev(ctx, ev, *pred, cur_blk)?;
                let mut g_outs = Vec::with_capacity(func.regions[branches[0]].results.len());
                for &res0 in &func.regions[branches[0]].results {
                    if func.nodes[res0].ty.is_mem_token() {
                        g_outs.push(None);
                    } else {
                        let r = ctx.alloc_gpr()?;
                        ev.allocs.push(r);
                        g_outs.push(Some(r));
                    }
                }
                let br0_blk = ctx.new_block(branches[0], false, false);
                let br1_blk = ctx.new_block(branches[1], false, false);
                let join_blk = ctx.new_block(reg_id, false, false);
                ctx.branch_if(cur_blk, r_pred, false, br1_blk);
                ctx.emit_steps(cur_blk, &[CtxStep::Jmp(br0_blk)]);

                for (br_id, br_blk) in [(branches[0], br0_blk), (branches[1], br1_blk)] {
                    let br_reg = &func.regions[br_id];
                    let mut br_ev = ColdEnv {
                        func: ev.func,
                        map: ev.map,
                        cache: ev.cache.clone(),
                        aliases: ev.aliases.clone(),
                        const_bools: ev.const_bools.clone(),
                        allocs: Vec::new(),
                        tracker: None,
                    };
                    for (i, &inp) in inputs.iter().enumerate() {
                        if !func.nodes[inp].ty.is_mem_token() {
                            br_ev.aliases.insert(br_reg.arguments[i], inp);
                        }
                    }
                    let (br_end, br_rets) =
                        emit_cold_results_impl(ctx, &mut br_ev, br_id, 0, br_blk)?;
                    for (d, s) in g_outs.iter().zip(&br_rets) {
                        if let (Some(dst), Some(src)) = (*d, *s)
                            && dst != src
                        {
                            ctx.mov_rr(br_end, dst, src);
                        }
                    }
                    ctx.emit_steps(br_end, &[CtxStep::Jmp(join_blk)]);
                    for r in br_ev.allocs {
                        ctx.free_gpr(r);
                    }
                }
                bind_owner_projects(func, nid, &g_outs, &mut ev.cache);
                cur_blk = join_blk;
                release_dead_local_allocs(ctx, ev, &local_defs, pos, &last_use);
            }
            Op::Load { buf, idx, .. } => {
                if last_use.contains_key(&nid) && !ev.cache.contains_key(&nid) {
                    let u = unwrap_idx_and_cast(func, *idx);
                    let cu = canon_expr_node(func, u, &ev.aliases, &BTreeMap::new());
                    let decl_ok = func.bufs.get(usize::from(*buf)).is_some_and(|decl| {
                        !decl.elem_ty.is_float()
                            && matches!(
                                decl.access,
                                BufAccess::ReadOnly
                                    | BufAccess::LookupTable(_)
                                    | BufAccess::MutNoAlias
                            )
                    });
                    let idx_ready = const_i64(func, cu).is_some()
                        || (ev.cache.contains_key(&cu) && !local_defs.contains(&cu));
                    let no_later_barrier = !nodes[offset + 1..].iter().any(|&k| {
                        matches!(
                            func.nodes[k].op,
                            Op::Store { .. }
                                | Op::HostEffect { .. }
                                | Op::Gamma { .. }
                                | Op::Theta { .. }
                        )
                    });
                    if let Some(def) = deferred_loads.as_deref_mut()
                        && decl_ok
                        && last_use.get(&nid).copied() == Some(usize::MAX)
                        && idx_ready
                        && no_later_barrier
                    {
                        def.push(nid);
                        continue;
                    }
                    emit_cold_load(ctx, ev, nid, *buf, *idx, pos, cur_blk, &last_use)?;
                }
                release_dead_local_allocs(ctx, ev, &local_defs, pos, &last_use);
            }
            Op::Store { buf, idx, val, .. } => {
                let decl = func.bufs.get(usize::from(*buf))?;
                if decl.elem_ty.is_float()
                    || decl.access != BufAccess::MutNoAlias
                    || func.bufs.iter().enumerate().any(|(i, other)| {
                        i != usize::from(*buf) && other.alias_group == decl.alias_group
                    })
                {
                    return None;
                }
                let u = unwrap_idx_and_cast(func, *idx);
                let idx_is_zero = const_i64(func, u) == Some(0);
                let roots: Vec<NodeId> = if idx_is_zero {
                    vec![*val]
                } else {
                    vec![u, *val]
                };
                let (idx_r, val_r) = eval_with_stmt_tracker(ev, &roots, pos, &last_use, |ev| {
                    let ir = if idx_is_zero {
                        None
                    } else {
                        Some(eval_ev(ctx, ev, u, cur_blk)?)
                    };
                    let vr = eval_ev(ctx, ev, *val, cur_blk)?;
                    Some((ir, vr))
                })?;
                ctx.emit_steps(
                    cur_blk,
                    &[CtxStep::Store(
                        class_for_elem(decl.elem_ty),
                        *buf,
                        idx_r,
                        0,
                        val_r,
                        decl.elem_ty,
                        1,
                    )],
                );
                release_dead_stmt_roots(ctx, ev, &roots, pos, &last_use);
                release_dead_local_allocs(ctx, ev, &local_defs, pos, &last_use);
            }
            Op::Gamma { branches, .. } => {
                if !branches.iter().all(|&b| is_wire_passthrough(func, b)) {
                    return None;
                }
            }
            Op::SafetyAssert { cond, .. } => {
                if !matches!(func.nodes[*cond].op, Op::ConstInt(1)) {
                    return None;
                }
            }
            Op::Theta { inputs, body, .. } => {
                cur_blk =
                    emit_cold_theta(ctx, ev, reg_id, nid, pos, inputs, *body, cur_blk, &last_use)?;
                release_dead_local_allocs(ctx, ev, &local_defs, pos, &last_use);
            }
            Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::CheckGen { .. }
            | Op::Div(..)
            | Op::Rem(..) => return None,
            _ => {}
        }
    }
    Some(cur_blk)
}
