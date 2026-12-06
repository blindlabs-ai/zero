//! Pre-loop, mid-loop, and post-loop cold bailout chain lowering for `simd_loop` and `u8_theta_map`.

use std::collections::BTreeMap;

use crate::ir::{Function, NodeId, Op, PhysReg, RegMap, RegionId};

use super::cold_host::{
    ColdEnv, ColdHostSession, bind_cold_const_bools, build_stmt_tracker, emit_cold_results_impl,
    has_cold_ops_in_range,
};
use super::guard_epilogue::bind_owner_projects;
use crate::asm::isle::LoweredBlock;
use crate::asm::isle::batch_0d1d_scalar::root_arg_regs;

/// Outer `GuardedBailout` `Gamma` specification for `simd_loop` and `u8_theta_map`.
#[derive(Clone, Debug)]
pub(in crate::asm::isle) struct BailoutSpec {
    pub(in crate::asm::isle) outer_gamma: NodeId,
    pub(in crate::asm::isle) pred: NodeId,
    pub(in crate::asm::isle) br_fail: RegionId,
    pub(in crate::asm::isle) br_ok: RegionId,
    pub(in crate::asm::isle) gamma_inputs: Vec<NodeId>,
    pub(in crate::asm::isle) bail_on_false: bool,
    pub(in crate::asm::isle) root_pre_end: usize,
    pub(in crate::asm::isle) root_post_start: usize,
}

/// Result of pre-loop cold `HostEffect` / cold `Gamma` lowering.
pub(in crate::asm::isle) struct PreColdResult {
    pub(in crate::asm::isle) blocks: Vec<LoweredBlock>,
    pub(in crate::asm::isle) cur_blk: usize,
    pub(in crate::asm::isle) cache: BTreeMap<NodeId, PhysReg>,
    pub(in crate::asm::isle) aliases: BTreeMap<NodeId, NodeId>,
    pub(in crate::asm::isle) used_gprs: [bool; 13],
}

fn bind_region_aliases(
    func: &Function,
    reg_id: RegionId,
    inputs: &[NodeId],
    aliases: &mut BTreeMap<NodeId, NodeId>,
) {
    let reg = &func.regions[reg_id];
    for (i, &inp) in inputs.iter().enumerate() {
        if !func.nodes[inp].ty.is_mem_token()
            && let Some(&arg) = reg.arguments.get(i)
        {
            aliases.insert(arg, inp);
        }
    }
}

/// Lowers pre-loop cold ops and any outer `GuardedBailout` runtime bailout edge.
pub(in crate::asm::isle) fn emit_pre_loop_cold_ext(
    func: &Function,
    map: &RegMap,
    loop_region: RegionId,
    pre_end: usize,
    bailout: Option<&BailoutSpec>,
) -> Option<PreColdResult> {
    emit_pre_loop_cold_chain_reserved(
        func,
        map,
        loop_region,
        pre_end,
        bailout.map(std::slice::from_ref).unwrap_or(&[]),
        &[],
    )
}

/// Lowers pre-loop cold ops and `1..=4` nested `GuardedBailout` runtime bailout edges
/// while keeping `reserved_gprs` untouched across every block (for `ext_map.buf_regs`).
pub(in crate::asm::isle) fn emit_pre_loop_cold_chain_reserved(
    func: &Function,
    map: &RegMap,
    loop_region: RegionId,
    pre_end: usize,
    bailouts: &[BailoutSpec],
    reserved_gprs: &[PhysReg],
) -> Option<PreColdResult> {
    let blocks = vec![LoweredBlock {
        id: 0,
        region: func.root_region,
        align16: false,
        is_loop_header: false,
        instrs: Vec::new(),
    }];
    if bailouts.is_empty() {
        if pre_end > 0 && has_cold_ops_in_range(func, func.root_region, 0, pre_end) {
            let mut session = ColdHostSession::new(func, map, blocks);
            for &r in reserved_gprs {
                session.reserve_gpr(r);
            }
            let cur_blk = session.emit_range(func.root_region, 0, pre_end, 0)?;
            let used_gprs = session.used_gprs_mask();
            let cache = session.cache().clone();
            let blocks = session.finish();
            return Some(PreColdResult {
                blocks,
                cur_blk,
                cache,
                aliases: BTreeMap::new(),
                used_gprs,
            });
        }
        let mut used_gprs = [false; 13];
        for &r in reserved_gprs {
            if let Some(slot) = used_gprs.get_mut(usize::from(r.index)) {
                *slot = true;
            }
        }
        return Some(PreColdResult {
            blocks,
            cur_blk: 0,
            cache: root_arg_regs(func, map),
            aliases: BTreeMap::new(),
            used_gprs,
        });
    }

    let mut session = ColdHostSession::new(func, map, blocks);
    for &r in reserved_gprs {
        session.reserve_gpr(r);
    }
    let mut cur_reg = func.root_region;
    let mut cur_blk = 0usize;

    for (level, b) in bailouts.iter().enumerate() {
        if b.root_pre_end > 0 && has_cold_ops_in_range(func, cur_reg, 0, b.root_pre_end) {
            cur_blk = session.emit_range(cur_reg, 0, b.root_pre_end, cur_blk)?;
        }
        let b_bail = session.ctx.new_block(b.br_fail, false, false);
        let mut pred_terms = Vec::new();
        let mut stack = vec![b.pred];
        while let Some(p) = stack.pop() {
            match (&func.nodes[p].op, b.bail_on_false) {
                (Op::BitAnd(lhs, rhs), true) | (Op::BitOr(lhs, rhs), false) => {
                    stack.push(*rhs);
                    stack.push(*lhs);
                }
                _ => pred_terms.push(p),
            }
        }
        let mut pred_blk = cur_blk;
        for (ti, &term) in pred_terms.iter().enumerate() {
            let mut pred_cache = session.env.cache.clone();
            let mut pred_allocs = Vec::new();
            let mut tracker = build_stmt_tracker(
                func,
                &[term],
                &session.env.aliases,
                &pred_cache,
                &BTreeMap::new(),
                0,
            );
            let r_pred = session.ctx.eval_expr_tracked(
                func,
                term,
                pred_blk,
                map,
                &mut pred_cache,
                &session.env.aliases,
                &session.env.const_bools,
                Some(&mut pred_allocs),
                Some(&mut tracker),
            )?;
            session
                .ctx
                .branch_if(pred_blk, r_pred, b.bail_on_false, b_bail);
            for r in pred_allocs {
                session.ctx.free_gpr(r);
            }
            if ti + 1 < pred_terms.len() {
                let next_pred_blk = session.ctx.new_block(cur_reg, false, false);
                session.ctx.jmp(pred_blk, next_pred_blk);
                pred_blk = next_pred_blk;
            }
        }
        let ok_entry = session.ctx.new_block(b.br_ok, false, false);
        session.ctx.jmp(pred_blk, ok_entry);

        let mut bail_env = ColdEnv {
            func,
            map,
            cache: session.env.cache.clone(),
            aliases: session.env.aliases.clone(),
            const_bools: session.env.const_bools.clone(),
            allocs: Vec::new(),
            tracker: None,
        };
        bind_region_aliases(func, b.br_fail, &b.gamma_inputs, &mut bail_env.aliases);
        let (bail_end, fail_res) =
            emit_cold_results_impl(&mut session.ctx, &mut bail_env, b.br_fail, 0, b_bail)?;
        bind_owner_projects(func, b.outer_gamma, &fail_res, &mut bail_env.cache);
        bind_cold_const_bools(
            func,
            b.outer_gamma,
            &func.regions[b.br_fail].results,
            &mut bail_env,
        );
        let (mut cur_fail_blk, mut cur_res) = emit_cold_results_impl(
            &mut session.ctx,
            &mut bail_env,
            cur_reg,
            b.root_post_start,
            bail_end,
        )?;
        for k in (0..level).rev() {
            let outer_b = &bailouts[k];
            let outer_reg = if k == 0 {
                func.root_region
            } else {
                bailouts[k - 1].br_ok
            };
            bind_owner_projects(func, outer_b.outer_gamma, &cur_res, &mut bail_env.cache);
            bind_cold_const_bools(
                func,
                outer_b.outer_gamma,
                &func.regions[outer_b.br_ok].results,
                &mut bail_env,
            );
            (cur_fail_blk, cur_res) = emit_cold_results_impl(
                &mut session.ctx,
                &mut bail_env,
                outer_reg,
                outer_b.root_post_start,
                cur_fail_blk,
            )?;
        }
        let fail_ret_regs: Vec<PhysReg> = cur_res.into_iter().flatten().collect();
        session.ctx.ret(cur_fail_blk, fail_ret_regs);
        for r in bail_env.allocs {
            session.ctx.free_gpr(r);
        }

        bind_region_aliases(func, b.br_ok, &b.gamma_inputs, &mut session.env.aliases);
        cur_reg = b.br_ok;
        cur_blk = ok_entry;
    }

    if pre_end > 0 && has_cold_ops_in_range(func, loop_region, 0, pre_end) {
        cur_blk = session.emit_range(loop_region, 0, pre_end, cur_blk)?;
    }
    let used_gprs = session.used_gprs_mask();
    let cache = session.env.cache.clone();
    let aliases = session.env.aliases.clone();
    let blocks = session.finish();
    Some(PreColdResult {
        blocks,
        cur_blk,
        cache,
        aliases,
        used_gprs,
    })
}

/// Lowers cold ops between sequential loops inside `loop_region`.
pub(in crate::asm::isle) fn emit_mid_loop_cold(
    func: &Function,
    map: &RegMap,
    blocks: Vec<LoweredBlock>,
    cur_blk: usize,
    loop_region: RegionId,
    start_pos: usize,
    end_pos: usize,
    pre_cache: &BTreeMap<NodeId, PhysReg>,
    pre_aliases: &BTreeMap<NodeId, NodeId>,
    used_gprs: &[bool; 13],
) -> Option<(
    Vec<LoweredBlock>,
    usize,
    BTreeMap<NodeId, PhysReg>,
    [bool; 13],
)> {
    if end_pos <= start_pos || !has_cold_ops_in_range(func, loop_region, start_pos, end_pos) {
        return Some((blocks, cur_blk, pre_cache.clone(), *used_gprs));
    }
    let mut session = ColdHostSession::new(func, map, blocks);
    for (idx, &used) in used_gprs.iter().enumerate() {
        if used {
            session.reserve_gpr(PhysReg::gpr(idx as u8));
        }
    }
    for (&nid, &r) in pre_cache {
        session.bind_node(nid, r);
    }
    session
        .env
        .aliases
        .extend(pre_aliases.iter().map(|(&k, &v)| (k, v)));
    let next_blk = session.emit_range(loop_region, start_pos, end_pos, cur_blk)?;
    let out_used = session.used_gprs_mask();
    let out_cache = session.cache().clone();
    Some((session.finish(), next_blk, out_cache, out_used))
}

/// Lowers post-loop cold ops in `loop_region` (and outer `root_region` when `bailout` is `Some`).
pub(in crate::asm::isle) fn emit_post_loop_cold_ext(
    func: &Function,
    map: &RegMap,
    blocks: Vec<LoweredBlock>,
    exit_blk: usize,
    loop_region: RegionId,
    post_start: usize,
    bailout: Option<&BailoutSpec>,
    pre_aliases: &BTreeMap<NodeId, NodeId>,
    live_gprs: &[PhysReg],
    owner_bindings: &[(NodeId, usize, PhysReg)],
    pre_cache: &BTreeMap<NodeId, PhysReg>,
) -> Option<Vec<LoweredBlock>> {
    emit_post_loop_cold_chain(
        func,
        map,
        blocks,
        exit_blk,
        loop_region,
        post_start,
        bailout.map(std::slice::from_ref).unwrap_or(&[]),
        pre_aliases,
        live_gprs,
        owner_bindings,
        pre_cache,
    )
}

/// Lowers post-loop cold ops across `loop_region` and `1..=4` peeled `BailoutSpec` levels.
pub(in crate::asm::isle) fn emit_post_loop_cold_chain(
    func: &Function,
    map: &RegMap,
    blocks: Vec<LoweredBlock>,
    exit_blk: usize,
    loop_region: RegionId,
    post_start: usize,
    bailouts: &[BailoutSpec],
    pre_aliases: &BTreeMap<NodeId, NodeId>,
    live_gprs: &[PhysReg],
    owner_bindings: &[(NodeId, usize, PhysReg)],
    pre_cache: &BTreeMap<NodeId, PhysReg>,
) -> Option<Vec<LoweredBlock>> {
    let mut session = ColdHostSession::new(func, map, blocks);
    session
        .env
        .aliases
        .extend(pre_aliases.iter().map(|(&k, &v)| (k, v)));
    for (&nid, &r) in pre_cache {
        session.bind_node(nid, r);
    }
    for &r in live_gprs {
        session.reserve_gpr(r);
    }
    for &(owner_id, slot, r) in owner_bindings {
        for (nid, node) in func.nodes.iter().enumerate() {
            if let Op::Project { owner, index } = node.op
                && owner == owner_id
                && index == slot
            {
                session.bind_node(nid, r);
            }
        }
    }
    let (final_blk, res_regs) = if bailouts.is_empty() {
        session.emit_results(func.root_region, post_start, exit_blk)?
    } else {
        let (mut cur_blk, mut cur_res) = session.emit_results(loop_region, post_start, exit_blk)?;
        for k in (0..bailouts.len()).rev() {
            let b = &bailouts[k];
            let outer_reg = if k == 0 {
                func.root_region
            } else {
                bailouts[k - 1].br_ok
            };
            bind_owner_projects(func, b.outer_gamma, &cur_res, &mut session.env.cache);
            bind_cold_const_bools(
                func,
                b.outer_gamma,
                &func.regions[b.br_ok].results,
                &mut session.env,
            );
            (cur_blk, cur_res) = session.emit_results(outer_reg, b.root_post_start, cur_blk)?;
        }
        (cur_blk, cur_res)
    };
    let mut blocks = session.finish();
    let ret_regs: Vec<PhysReg> = res_regs.into_iter().flatten().collect();
    blocks[final_blk].ret(ret_regs);
    Some(blocks)
}
