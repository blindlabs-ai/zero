// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Narrow-waist automatic GPU kernel lifter (`auto_gpu_lift`).
//!
//! Proves a counted plain-Rust `for i in 0..bound { ... }` RVSDG loop
//! (`Gamma(0 < bound, [nop, Theta])` or statically positive bare `Theta`) is
//! 100% data-parallel across iterations via `AliasZoneMap`, strict IV index
//! equivalence, and zero non-IV loop-carried scalar state, then lifts it to a
//! validated G14X GPU grid `Function` guarded by `if gid_x < bound { ... }`
//! while preserving `Op::SliceLen` bounds so `grid_lower` synthesizes
//! `len_buf*` uniforms automatically.

use std::collections::{BTreeMap, BTreeSet};

use crate::asm::agx::grid_util::param_name_to_agx_sr;
use crate::ir::packed_dbm::AliasZoneMap;
use crate::ir::{
    BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};
use crate::opt::ir_util::try_clone_op_mapped;

/// Result of lifting a proven data-parallel plain loop to a `gid_x` GPU kernel.
///
/// Precondition for host dispatch: every buffer in `input_bufs` must satisfy
/// `len(in_k) >= bound` at launch time (the guard only bounds `gid_x < bound`).
#[derive(Clone, Debug)]
pub struct AutoGpuLiftPlan {
    pub lifted: Function,
    pub output_bufs: Vec<u8>,
    pub input_bufs: Vec<u8>,
    pub bound_is_slice_len: bool,
}

struct LoopMatch {
    outer_branch_then: Option<RegionId>,
    theta_body: RegionId,
    cmp_kind: CmpKind,
    bound_root: NodeId,
    iv_slot: usize,
    mem_slot: usize,
    iv_ty: ElemTy,
    mem_out: NodeId,
    gamma_inputs: Vec<NodeId>,
    theta_inputs: Vec<NodeId>,
    next_iv: NodeId,
    next_cond: NodeId,
    output_bufs: Vec<u8>,
    input_bufs: Vec<u8>,
}

struct ThetaCtx<'a> {
    func: &'a Function,
    alias_map: &'a AliasZoneMap,
    orig_root: RegionId,
    outer_branch_then: Option<RegionId>,
    gamma_inputs: &'a [NodeId],
    theta_inputs: &'a [NodeId],
    tb_rid: RegionId,
    cmp_kind: CmpKind,
    bound_root: NodeId,
}

/// Proves that `func` has a single counted, side-effect-free, data-parallel
/// loop and lifts it into a validated `gid_x: u32` GPU grid `Function`.
///
/// Fails closed (`None`) on loop-carried scalars, shifted/aliased store or
/// same-group-load indices, multiple written alias zones, scalar returns,
/// existing GPU special-register params, nested loops, or opaque effects.
#[must_use]
pub fn try_auto_lift_plain_loop_to_gpu(func: &Function) -> Option<AutoGpuLiftPlan> {
    if func.validate().is_err() || func.bufs.is_empty() {
        return None;
    }
    let root_rid = func.root_region;
    let root = func.regions.get(root_rid)?;
    if root.arguments.len() != func.params.len() {
        return None;
    }
    let ret_ok = func.return_tys.is_empty() || (func.return_tys.len() == 1 && func.return_tys[0].is_mem_token());
    if !ret_ok || func.params.iter().any(|p| param_name_to_agx_sr(&p.name).is_some()) { return None; }
    if func.nodes.iter().any(|n| matches!(n.op, Op::Alloc { .. } | Op::Free { .. } | Op::Init { .. } | Op::CheckGen { .. } | Op::HostEffect { .. })) { return None; }
    if func.bufs.iter().any(|b| !matches!(b.access, BufAccess::ReadOnly | BufAccess::MutNoAlias | BufAccess::LookupTable(_))) { return None; }

    let alias_map = AliasZoneMap::from_function(func);
    let m = match_single_counted_loop(func, root_rid, &alias_map)?;
    let bound_is_slice_len = is_slice_len_bound(func, m.bound_root);
    let lifted = build_lifted_kernel(func, root_rid, &m)?;
    if lifted.validate().is_err() {
        return None;
    }
    Some(AutoGpuLiftPlan {
        lifted,
        output_bufs: m.output_bufs,
        input_bufs: m.input_bufs,
        bound_is_slice_len,
    })
}

fn peel_bounds_and_casts(func: &Function, mut nid: NodeId) -> NodeId {
    for _ in 0..16 {
        let Some(node) = func.nodes.get(nid) else { break; };
        match node.op {
            Op::BoundsCheck { idx, .. } => nid = idx,
            Op::Cast { val, to, .. }
                if to.is_int()
                    && to != ElemTy::Bool
                    && func.nodes.get(val).is_some_and(|s| {
                        s.ty.is_int() && s.ty != ElemTy::Bool && to.bits() >= s.ty.bits()
                    }) =>
            {
                nid = val;
            }
            _ => break,
        }
    }
    nid
}

fn is_const_int_eq(func: &Function, nid: NodeId, target: i64) -> bool {
    let base = peel_bounds_and_casts(func, nid);
    matches!(func.nodes.get(base).map(|n| &n.op), Some(Op::ConstInt(k)) if *k == target)
}

fn is_slice_len_bound(func: &Function, nid: NodeId) -> bool {
    match func.nodes.get(peel_bounds_and_casts(func, nid)).map(|n| &n.op) {
        Some(Op::SliceLen(_)) => true,
        Some(Op::Min(a, b)) => is_slice_len_bound(func, *a) && is_slice_len_bound(func, *b),
        _ => false,
    }
}

fn is_identity_copy(func: &Function, nid: NodeId, target: NodeId) -> bool {
    nid == target || peel_bounds_and_casts(func, nid) == target
}

fn is_step_plus_one(func: &Function, next_iv: NodeId, iv_arg: NodeId) -> bool {
    let Some(Op::Add(a, b)) = func.nodes.get(peel_bounds_and_casts(func, next_iv)).map(|n| &n.op)
    else {
        return false;
    };
    (peel_bounds_and_casts(func, *a) == iv_arg && is_const_int_eq(func, *b, 1))
        || (peel_bounds_and_casts(func, *b) == iv_arg && is_const_int_eq(func, *a, 1))
}

fn resolve_to_root(
    func: &Function,
    mut nid: NodeId,
    br1_rid: Option<RegionId>,
    gamma_inputs: &[NodeId],
    tb_rid: RegionId,
    theta_inputs: &[NodeId],
) -> NodeId {
    for _ in 0..8 {
        let Some(node) = func.nodes.get(nid) else {
            break;
        };
        match node.op {
            Op::RegionArg { region, index } if region == tb_rid => {
                let Some(&inp) = theta_inputs.get(index) else { break; };
                nid = inp;
            }
            Op::RegionArg { region, index } if Some(region) == br1_rid => {
                let Some(&inp) = gamma_inputs.get(index) else { break; };
                nid = inp;
            }
            _ => break,
        }
    }
    nid
}

fn same_bound_expr(func: &Function, a: NodeId, b: NodeId, depth: u8) -> bool {
    if depth >= 8 {
        return false;
    }
    let (pa, pb) = (peel_bounds_and_casts(func, a), peel_bounds_and_casts(func, b));
    if pa == pb {
        return true;
    }
    let (Some(na), Some(nb)) = (func.nodes.get(pa), func.nodes.get(pb)) else {
        return false;
    };
    match (&na.op, &nb.op) {
        (Op::SliceLen(ba), Op::SliceLen(bb)) => ba == bb,
        (Op::ConstInt(ka), Op::ConstInt(kb)) => ka == kb,
        (Op::Min(a0, a1), Op::Min(b0, b1)) => {
            (same_bound_expr(func, *a0, *b0, depth + 1)
                && same_bound_expr(func, *a1, *b1, depth + 1))
                || (same_bound_expr(func, *a0, *b1, depth + 1)
                    && same_bound_expr(func, *a1, *b0, depth + 1))
        }
        _ => false,
    }
}

fn remap_op_with(op: &Op, mut f: impl FnMut(NodeId) -> Option<NodeId>) -> Option<Op> {
    try_clone_op_mapped(op, |id| {
        f(id).ok_or_else(|| crate::ir::DangerSignal::MalformedBinary { detail: "dep".into() })
    }).ok()
}

fn is_pure_setup_op(op: &Op) -> bool {
    !matches!(op, Op::Gamma { .. } | Op::Theta { .. } | Op::Project { .. } | Op::Alloc { .. }
        | Op::Free { .. } | Op::Init { .. } | Op::Load { .. } | Op::Store { .. }
        | Op::SafetyAssert { .. } | Op::HostEffect { .. } | Op::CheckGen { .. })
}

fn is_pure_region_nop(func: &Function, rid: RegionId, n_inputs: usize) -> bool {
    let Some(reg) = func.regions.get(rid) else { return false; };
    reg.results.len() == n_inputs
        && reg.nodes.iter().all(|&nid| func.nodes.get(nid).is_some_and(|n| is_pure_setup_op(&n.op)))
        && reg.results.iter().enumerate().all(|(i, &r)| reg.arguments.get(i).is_some_and(|&a| is_identity_copy(func, r, a)))
}

fn match_single_counted_loop(func: &Function, root_rid: RegionId, alias_map: &AliasZoneMap) -> Option<LoopMatch> {
    let root = func.regions.get(root_rid)?;
    let mut loop_nodes = Vec::new();
    for &nid in &root.nodes {
        let op = &func.nodes.get(nid)?.op;
        match op {
            Op::Gamma { .. } | Op::Theta { .. } => loop_nodes.push(nid),
            Op::Project { .. } => {}
            _ if is_pure_setup_op(op) => {}
            _ => return None,
        }
    }
    if loop_nodes.len() != 1 { return None; }
    let loop_nid = loop_nodes[0];
    if root.nodes.iter().any(|&nid| matches!(func.nodes[nid].op, Op::Project { owner, .. } if owner != loop_nid)) {
        return None;
    }

    match &func.nodes[loop_nid].op {
        Op::Gamma { pred, inputs, branches, output_tys } => {
            if branches.len() != 2 || output_tys.len() != inputs.len() { return None; }
            let Op::Cmp(cmp_kind @ (CmpKind::Ult | CmpKind::Lt), lhs, bound_root) = func.nodes.get(*pred)?.op else { return None; };
            if !is_const_int_eq(func, lhs, 0) || !is_pure_region_nop(func, branches[0], inputs.len()) { return None; }
            let br1_rid = branches[1];
            let br1 = func.regions.get(br1_rid)?;
            let mut thetas = Vec::new();
            for &nid in &br1.nodes {
                let op = &func.nodes.get(nid)?.op;
                match op {
                    Op::Theta { .. } => thetas.push(nid),
                    Op::Project { .. } => {}
                    _ if is_pure_setup_op(op) => {}
                    _ => return None,
                }
            }
            if thetas.len() != 1 { return None; }
            let theta_nid = thetas[0];
            let Op::Theta { inputs: ref theta_inputs, body: tb_rid, output_tys: ref theta_out_tys } = func.nodes[theta_nid].op else { return None; };
            if theta_out_tys.len() != theta_inputs.len() { return None; }
            let m = verify_and_extract_theta(&ThetaCtx {
                func, alias_map, orig_root: root_rid, outer_branch_then: Some(br1_rid),
                gamma_inputs: inputs, theta_inputs, tb_rid, cmp_kind, bound_root,
            })?;
            for &res in &br1.results {
                match func.nodes.get(res)?.op {
                    Op::Project { owner, .. } if owner == theta_nid => {}
                    Op::RegionArg { region, .. } if region == br1_rid => {}
                    _ => return None,
                }
            }
            for &r_out in &root.results {
                let rn = func.nodes.get(r_out)?;
                let Op::Project { owner, index } = rn.op else { return None; };
                if !rn.ty.is_mem_token() || owner != loop_nid { return None; }
                let br1_res = *br1.results.get(index)?;
                if !matches!(func.nodes.get(br1_res)?.op, Op::Project { owner, index } if owner == theta_nid && index == m.mem_slot) {
                    return None;
                }
            }
            Some(m)
        }
        Op::Theta { inputs: theta_inputs, body: tb_rid, output_tys: theta_out_tys } => {
            if theta_out_tys.len() != theta_inputs.len() { return None; }
            let cond_nid = func.regions.get(*tb_rid)?.theta_continue_pred()?;
            let Op::Cmp(cmp_kind @ (CmpKind::Ult | CmpKind::Lt), _, rhs) = func.nodes.get(cond_nid)?.op else { return None; };
            let b_root = resolve_to_root(func, rhs, None, &[], *tb_rid, theta_inputs);
            let Op::ConstInt(k) = func.nodes.get(peel_bounds_and_casts(func, b_root))?.op else { return None; };
            if k <= 0 { return None; }
            let m = verify_and_extract_theta(&ThetaCtx {
                func, alias_map, orig_root: root_rid, outer_branch_then: None,
                gamma_inputs: &[], theta_inputs, tb_rid: *tb_rid, cmp_kind, bound_root: b_root,
            })?;
            for &r_out in &root.results {
                let rn = func.nodes.get(r_out)?;
                if !rn.ty.is_mem_token() || !matches!(rn.op, Op::Project { owner, index } if owner == loop_nid && index == m.mem_slot) {
                    return None;
                }
            }
            Some(m)
        }
        _ => None,
    }
}

fn verify_and_extract_theta(ctx: &ThetaCtx<'_>) -> Option<LoopMatch> {
    let (func, alias_map, tb_rid) = (ctx.func, ctx.alias_map, ctx.tb_rid);
    let tb = func.regions.get(tb_rid)?;
    if tb.results.len() != ctx.theta_inputs.len() + 1
        || tb.arguments.len() != ctx.theta_inputs.len()
    {
        return None;
    }
    let next_cond = tb.results[0];
    let back_edges = &tb.results[1..];
    let (mut iv_slots, mut mem_slots) = (Vec::new(), Vec::new());
    for (slot, &arg_nid) in tb.arguments.iter().enumerate() {
        let arg_ty = func.nodes.get(arg_nid)?.ty;
        let next_nid = back_edges[slot];
        if arg_ty.is_mem_token() {
            mem_slots.push(slot);
        } else if is_identity_copy(func, next_nid, arg_nid) {
            continue;
        } else if arg_ty.is_ptr() {
            return None;
        } else {
            let init_root = resolve_to_root(
                func,
                ctx.theta_inputs[slot],
                ctx.outer_branch_then,
                ctx.gamma_inputs,
                tb_rid,
                ctx.theta_inputs,
            );
            if arg_ty.is_int()
                && arg_ty != ElemTy::Bool
                && is_const_int_eq(func, init_root, 0)
                && is_step_plus_one(func, next_nid, arg_nid)
            {
                iv_slots.push(slot);
            } else {
                return None;
            }
        }
    }
    if iv_slots.len() != 1 || mem_slots.len() != 1 {
        return None;
    }
    let (iv_slot, mem_slot) = (iv_slots[0], mem_slots[0]);
    let iv_arg = tb.arguments[iv_slot];
    let iv_ty = func.nodes.get(iv_arg)?.ty;
    if !matches!(iv_ty, ElemTy::U32 | ElemTy::I32 | ElemTy::U64 | ElemTy::I64)
        || (ctx.cmp_kind == CmpKind::Lt && !iv_ty.is_signed())
        || (ctx.cmp_kind == CmpKind::Ult && iv_ty.is_signed())
    {
        return None;
    }
    let bound_ty = func.nodes.get(ctx.bound_root)?.ty;
    if !bound_ty.is_int()
        || bound_ty == ElemTy::Bool
        || bound_ty.bits() > iv_ty.bits()
        || bound_ty.is_signed() != iv_ty.is_signed()
    {
        return None;
    }
    let (next_iv, mem_out) = (back_edges[iv_slot], back_edges[mem_slot]);

    let Op::Cmp(c_kind, c_lhs, c_rhs) = func.nodes.get(next_cond)?.op else {
        return None;
    };
    let resolved_rhs = resolve_to_root(
        func,
        c_rhs,
        ctx.outer_branch_then,
        ctx.gamma_inputs,
        tb_rid,
        ctx.theta_inputs,
    );
    if c_kind != ctx.cmp_kind
        || peel_bounds_and_casts(func, c_lhs) != peel_bounds_and_casts(func, next_iv)
        || !same_bound_expr(func, resolved_rhs, ctx.bound_root, 0)
    {
        return None;
    }

    let mut inv_set = BTreeSet::new();
    for (slot, &arg_nid) in tb.arguments.iter().enumerate() {
        if slot != iv_slot && slot != mem_slot {
            inv_set.insert(arg_nid);
        }
    }
    for &nid in &tb.nodes {
        let op = &func.nodes.get(nid)?.op;
        if is_pure_setup_op(op) && !matches!(op, Op::RegionArg { .. } | Op::MemInit) {
            let mut ops = Vec::with_capacity(4);
            op.operands(&mut ops);
            if ops.iter().all(|&d| is_loop_inv(func, d, ctx.orig_root, ctx.outer_branch_then, &inv_set)) {
                inv_set.insert(nid);
            }
        }
    }

    let (mut write_group, mut out_bufs, mut load_bufs) = (None, BTreeSet::new(), BTreeSet::new());
    let (mut stack, mut visited, mut loads) = (vec![tb_rid], BTreeSet::new(), Vec::new());
    while let Some(rid) = stack.pop() {
        if !visited.insert(rid) { continue; }
        for &nid in &func.regions.get(rid)?.nodes {
            match &func.nodes.get(nid)?.op {
                Op::Theta { .. } | Op::HostEffect { .. } | Op::SafetyAssert { .. }
                | Op::Alloc { .. } | Op::Free { .. } | Op::Init { .. } | Op::CheckGen { .. } => return None,
                Op::Gamma { branches, .. } => stack.extend_from_slice(branches),
                Op::Store { buf, idx, .. } => {
                    let (grp, access) = alias_map.buf_info(*buf)?;
                    let sole_buf = alias_map.zone(grp).is_some_and(|z| z.bufs.len() == 1);
                    if !matches!(access, BufAccess::MutNoAlias) || !sole_buf
                        || write_group.is_some_and(|prev| prev != grp)
                        || peel_bounds_and_casts(func, *idx) != iv_arg
                    { return None; }
                    write_group = Some(grp);
                    out_bufs.insert(*buf);
                }
                Op::Load { buf, idx, .. } => {
                    loads.push((alias_map.buf_info(*buf)?.0, *idx));
                    load_bufs.insert(*buf);
                }
                _ => {}
            }
        }
    }
    let write_group = write_group?;
    if out_bufs.is_empty() { return None; }
    for (grp, idx) in loads {
        let base_idx = peel_bounds_and_casts(func, idx);
        if grp == write_group || !alias_map.is_read_only_zone(grp) {
            if base_idx != iv_arg { return None; }
        } else if base_idx != iv_arg && !is_loop_inv(func, idx, ctx.orig_root, ctx.outer_branch_then, &inv_set) {
            return None;
        }
    }

    let output_bufs: Vec<u8> = out_bufs.iter().copied().collect();
    let input_bufs: Vec<u8> = load_bufs
        .into_iter()
        .filter(|b| !out_bufs.contains(b))
        .collect();
    Some(LoopMatch {
        outer_branch_then: ctx.outer_branch_then,
        theta_body: tb_rid,
        cmp_kind: ctx.cmp_kind,
        bound_root: ctx.bound_root,
        iv_slot,
        mem_slot,
        iv_ty,
        mem_out,
        gamma_inputs: ctx.gamma_inputs.to_vec(),
        theta_inputs: ctx.theta_inputs.to_vec(),
        next_iv,
        next_cond,
        output_bufs,
        input_bufs,
    })
}

fn is_loop_inv(
    func: &Function,
    nid: NodeId,
    orig_root: RegionId,
    outer_branch_then: Option<RegionId>,
    inv_set: &BTreeSet<NodeId>,
) -> bool {
    inv_set.contains(&nid)
        || func.nodes.get(nid).is_some_and(|n| {
            (n.region == orig_root || Some(n.region) == outer_branch_then)
                && !matches!(n.op, Op::Load { .. } | Op::Store { .. })
        })
}

struct LiftBuilder<'a> {
    orig: &'a Function,
    out: Function,
    orig_root: RegionId,
    br1_rid: Option<RegionId>,
    tb_rid: RegionId,
    gamma_inputs: &'a [NodeId],
    theta_inputs: &'a [NodeId],
    root_map: BTreeMap<NodeId, NodeId>,
}

impl<'a> LiftBuilder<'a> {
    fn ensure_root_node(&mut self, orig_nid: NodeId, depth: u8) -> Option<NodeId> {
        if depth >= 64 {
            return None;
        }
        let resolved = resolve_to_root(
            self.orig,
            orig_nid,
            self.br1_rid,
            self.gamma_inputs,
            self.tb_rid,
            self.theta_inputs,
        );
        if let Some(&mapped) = self.root_map.get(&resolved) {
            return Some(mapped);
        }
        let node = self.orig.nodes.get(resolved)?;
        if (node.region != self.orig_root && Some(node.region) != self.br1_rid) || !is_pure_setup_op(&node.op) {
            return None;
        }
        let new_op = remap_op_with(&node.op, |dep| self.ensure_root_node(dep, depth + 1))?;
        let new_id = self.out.push_node(0, node.ty, new_op);
        self.root_map.insert(resolved, new_id);
        if resolved != orig_nid {
            self.root_map.insert(orig_nid, new_id);
        }
        Some(new_id)
    }

    fn resolve_dep(&mut self, dep: NodeId, nmap: &BTreeMap<NodeId, NodeId>) -> Option<NodeId> {
        match nmap.get(&dep).copied() {
            Some(m) => Some(m),
            None => self.ensure_root_node(dep, 0),
        }
    }

    fn clone_region(
        &mut self,
        src_rid: RegionId,
        dst_rid: RegionId,
        nmap: &mut BTreeMap<NodeId, NodeId>,
        skip: Option<&BTreeSet<NodeId>>,
    ) -> Option<()> {
        for orig_nid in self.orig.regions.get(src_rid)?.nodes.clone() {
            if skip.is_some_and(|s| s.contains(&orig_nid)) || nmap.contains_key(&orig_nid) { continue; }
            let node = self.orig.nodes.get(orig_nid)?.clone();
            match &node.op {
                Op::RegionArg { .. } => continue,
                Op::Gamma { pred, inputs, branches, output_tys } => {
                    let new_pred = self.resolve_dep(*pred, nmap)?;
                    let mut new_in = Vec::with_capacity(inputs.len());
                    for &inp in inputs { new_in.push(self.resolve_dep(inp, nmap)?); }
                    let mut new_brs = Vec::with_capacity(branches.len());
                    for (branch_idx, &br) in branches.iter().enumerate() {
                        let new_br = self.out.new_region(dst_rid, RegionKind::GammaBranch { gamma_node: 0, branch_idx });
                        for &ba in &self.orig.regions.get(br)?.arguments.clone() {
                            nmap.insert(ba, self.out.add_region_arg(new_br, self.orig.nodes.get(ba)?.ty, None));
                        }
                        self.clone_region(br, new_br, nmap, None)?;
                        let mut new_res = Vec::new();
                        for &rn in &self.orig.regions.get(br)?.results.clone() { new_res.push(self.resolve_dep(rn, nmap)?); }
                        self.out.set_results(new_br, new_res);
                        new_brs.push(new_br);
                    }
                    let ng = self.out.push_node(dst_rid, node.ty, Op::Gamma { pred: new_pred, inputs: new_in, branches: new_brs, output_tys: output_tys.clone() });
                    nmap.insert(orig_nid, ng);
                }
                Op::Project { owner, index } => {
                    let np = self.out.push_node(dst_rid, node.ty, Op::Project { owner: *nmap.get(owner)?, index: *index });
                    nmap.insert(orig_nid, np);
                }
                _ => {
                    let new_op = remap_op_with(&node.op, |dep| self.resolve_dep(dep, nmap))?;
                    nmap.insert(orig_nid, self.out.push_node(dst_rid, node.ty, new_op));
                }
            }
        }
        Some(())
    }
}

fn dead_loop_ctrl_nodes(func: &Function, m: &LoopMatch) -> BTreeSet<NodeId> {
    let (mut live, mut work, mut ops) = (BTreeSet::new(), vec![m.mem_out], Vec::with_capacity(4));
    while let Some(nid) = work.pop() {
        if !live.insert(nid) { continue; }
        let Some(node) = func.nodes.get(nid) else { continue; };
        if node.region != m.theta_body { continue; }
        ops.clear();
        node.op.operands(&mut ops);
        work.extend(ops.iter().copied());
        if let Op::Gamma { branches, .. } = &node.op {
            for &br in branches {
                if let Some(reg) = func.regions.get(br) {
                    work.extend(reg.nodes.iter().copied());
                    work.extend(reg.results.iter().copied());
                }
            }
        }
    }
    let mut skip = BTreeSet::new();
    if let Some(tb) = func.regions.get(m.theta_body) {
        for &nid in &tb.nodes {
            if !live.contains(&nid) {
                skip.insert(nid);
            }
        }
    }
    skip.insert(m.next_iv);
    skip.insert(m.next_cond);
    skip
}

fn build_lifted_kernel(func: &Function, root_rid: RegionId, m: &LoopMatch) -> Option<Function> {
    let mut out = Function::new(func.name.clone());
    out.bufs = func.bufs.clone();
    out.opt_hint = func.opt_hint;
    let mut root_map = BTreeMap::new();
    let orig_root = func.regions.get(root_rid)?;
    for (idx, p) in func.params.iter().enumerate() {
        let orig_arg = *orig_root.arguments.get(idx)?;
        let new_arg = out.add_param(p.name.clone(), p.ty, p.domain);
        out.params[idx].buf = p.buf;
        root_map.insert(orig_arg, new_arg);
    }
    let gid_node = out.add_param("gid_x", ElemTy::U32, ValueDomain::top());
    let mut b = LiftBuilder {
        orig: func,
        out,
        orig_root: root_rid,
        br1_rid: m.outer_branch_then,
        tb_rid: m.theta_body,
        gamma_inputs: &m.gamma_inputs,
        theta_inputs: &m.theta_inputs,
        root_map,
    };

    let bound_new = b.ensure_root_node(m.bound_root, 0)?;
    let bound_ty = b.out.nodes.get(bound_new)?.ty;
    let mem_init_orig = resolve_to_root(
        func,
        m.theta_inputs[m.mem_slot],
        m.outer_branch_then,
        &m.gamma_inputs,
        m.theta_body,
        &m.theta_inputs,
    );
    let mem_new = b.ensure_root_node(mem_init_orig, 0)?;

    let gid_as_iv = if m.iv_ty == ElemTy::U32 {
        gid_node
    } else {
        b.out.push_node(0, m.iv_ty, Op::Cast { val: gid_node, to: m.iv_ty, signed: false })
    };
    let bound_rhs = if bound_ty == m.iv_ty {
        bound_new
    } else {
        b.out.push_node(0, m.iv_ty, Op::Cast { val: bound_new, to: m.iv_ty, signed: m.iv_ty.is_signed() })
    };
    let pred = if m.cmp_kind == CmpKind::Lt {
        let zero = b.out.push_node(0, m.iv_ty, Op::ConstInt(0));
        let pos = b.out.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Lt, zero, bound_rhs));
        let in_r = b.out.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ult, gid_as_iv, bound_rhs));
        b.out.push_node(0, ElemTy::Bool, Op::BitAnd(pos, in_r))
    } else {
        b.out.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ult, gid_as_iv, bound_rhs))
    };

    let br_else = b.out.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
    let else_mem = b.out.add_region_arg(br_else, ElemTy::MemToken, None);
    b.out.set_results(br_else, vec![else_mem]);

    let br_then = b.out.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
    let then_mem = b.out.add_region_arg(br_then, ElemTy::MemToken, None);
    let mut bmap = BTreeMap::new();
    for (slot, &arg_nid) in func.regions.get(m.theta_body)?.arguments.iter().enumerate() {
        let target = if slot == m.mem_slot {
            then_mem
        } else if slot == m.iv_slot {
            gid_as_iv
        } else {
            b.ensure_root_node(m.theta_inputs[slot], 0)?
        };
        bmap.insert(arg_nid, target);
    }
    let skip = dead_loop_ctrl_nodes(func, m);
    b.clone_region(m.theta_body, br_then, &mut bmap, Some(&skip))?;
    b.out.set_results(br_then, vec![*bmap.get(&m.mem_out)?]);

    let g = b.out.push_node(
        0,
        ElemTy::MemToken,
        Op::Gamma {
            pred,
            inputs: vec![mem_new],
            branches: vec![br_else, br_then],
            output_tys: vec![ElemTy::MemToken],
        },
    );
    let mem_proj = b.out.push_node(0, ElemTy::MemToken, Op::Project { owner: g, index: 0 });
    b.out.set_results(0, vec![mem_proj]);
    b.out.return_tys = vec![ElemTy::MemToken];
    Some(b.out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::agx::device::{AgxDevice, AgxDispatchConfig};
    use crate::asm::agx::device_mem::AgxBuffer;
    use crate::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x_opt;
    use crate::asm::agx::grid_verify::{AGX_GRID_DEFAULT_SEED, verify_agx_grid_full};
    use crate::fe::kernel_fe::parse_rust_module;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn run_saxpy_parity(n_elems: usize, grid_threads: u32) {
        let src = "pub fn saxpy(a: &[f32], b: &[f32], out: &mut [f32], alpha: f32) {
            for i in 0..out.len() {
                out[i] = a[i].mul_add(alpha, b[i]);
            }
        }";
        let m = parse_rust_module(src).expect("parse plain saxpy");
        let func = &m.functions[0];
        let plan = try_auto_lift_plain_loop_to_gpu(func).expect("lift plain saxpy");
        plan.lifted.validate().expect("lifted validate");
        assert!(plan.bound_is_slice_len);
        assert_eq!((plan.output_bufs.as_slice(), plan.input_bufs.as_slice()), ([2].as_slice(), [0, 1].as_slice()));
        let (art, _) = compile_grid_rvsdg_to_agx_g14x_opt(&plan.lifted, true).expect("compile agx");
        assert!(art.uses_gid_x && art.uniform_params.contains(&"alpha".to_owned()));
        assert!(art.uniform_params.contains(&"len_buf2".to_owned()));
        let receipt = verify_agx_grid_full(&plan.lifted, &art, src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
            .expect("verify_agx_grid_full");
        assert!(receipt.z3_icf);

        let mut rng = 0x51A0_0001_u64 ^ (n_elems as u64);
        let a_vals: Vec<f32> = (0..n_elems).map(|_| (((splitmix64(&mut rng) & 63) as i32) - 31) as f32 * 0.25).collect();
        let b_vals: Vec<f32> = (0..n_elems).map(|_| (((splitmix64(&mut rng) & 63) as i32) - 31) as f32 * 0.5).collect();
        let (alpha, sentinel) = (1.75f32, 0xDEAD_BEEFu32);

        let mut cpu_bufs = vec![
            a_vals.iter().map(|v| i64::from(v.to_bits())).collect::<Vec<_>>(),
            b_vals.iter().map(|v| i64::from(v.to_bits())).collect::<Vec<_>>(),
            vec![i64::from(sentinel); n_elems],
        ];
        func.eval(&[i64::from(alpha.to_bits())], &mut cpu_bufs).expect("cpu func.eval");
        let cpu_out: Vec<u32> = cpu_bufs[2].iter().map(|&v| v as u32).collect();

        let pad_len = grid_threads as usize;
        let (mut a_pad, mut b_pad) = (a_vals.clone(), b_vals.clone());
        a_pad.resize(pad_len, 0.0);
        b_pad.resize(pad_len, 0.0);
        let mut dev = AgxDevice::new();
        dev.bind_buffer(0, AgxBuffer::from_f32(&a_pad));
        dev.bind_buffer(1, AgxBuffer::from_f32(&b_pad));
        dev.bind_buffer(2, AgxBuffer::from_u32(&vec![sentinel; pad_len]));
        let u_vals: Vec<u32> = art.uniform_params.iter().map(|u| {
            if u == "alpha" { alpha.to_bits() } else if u.starts_with("len_buf") { n_elems as u32 } else { 0 }
        }).collect();
        dev.set_uniforms(&u_vals).expect("set_uniforms");
        let cfg = AgxDispatchConfig::threadgroups([1, 1, 1], [grid_threads, 1, 1], 0);
        dev.dispatch_binarch(&art.binarch_bytes, cfg).expect("dispatch_binarch");
        let gpu_out = dev.buffers[&2].to_u32_vec();

        for i in 0..n_elems {
            assert_eq!(gpu_out[i], cpu_out[i], "lane {i} n={n_elems}");
            assert_eq!(gpu_out[i], a_vals[i].mul_add(alpha, b_vals[i]).to_bits());
        }
        for (i, &got) in gpu_out.iter().enumerate().skip(n_elems) {
            assert_eq!(got, sentinel, "OOB clobber lane {i} n={n_elems}");
        }
        // Counterfactual knockout: zeroing `len_buf*` leaves lane 0 at sentinel.
        let zero_u: Vec<u32> = art.uniform_params.iter().map(|u| if u == "alpha" { alpha.to_bits() } else { 0 }).collect();
        dev.bind_buffer(2, AgxBuffer::from_u32(&vec![sentinel; pad_len]));
        dev.set_uniforms(&zero_u).expect("set_uniforms zero");
        dev.dispatch_binarch(&art.binarch_bytes, cfg).expect("dispatch zero");
        assert_eq!(dev.buffers[&2].to_u32_vec()[0], sentinel);
        assert_ne!(gpu_out[0], dev.buffers[&2].to_u32_vec()[0]);
    }

    #[test]
    fn auto_lifts_plain_saxpy_slice_len_64_and_37_with_z3_icf() {
        run_saxpy_parity(64, 64);
        run_saxpy_parity(37, 64);
    }

    #[test]
    fn auto_lifts_plain_vadd_scalar_bound_n_and_inplace() {
        let src = "pub fn vadd_n(a: &[f32], b: &[f32], out: &mut [f32], n: u32) {
            for i in 0..n {
                out[i as usize] = a[i as usize] + b[i as usize];
            }
        }";
        let m = parse_rust_module(src).expect("parse vadd_n");
        let plan = try_auto_lift_plain_loop_to_gpu(&m.functions[0]).expect("lift vadd_n");
        assert!(!plan.bound_is_slice_len);
        plan.lifted.validate().expect("validate vadd_n");
        let (art, _) = compile_grid_rvsdg_to_agx_g14x_opt(&plan.lifted, true).expect("compile vadd_n");
        let receipt = verify_agx_grid_full(&plan.lifted, &art, src.as_bytes(), AGX_GRID_DEFAULT_SEED, true)
            .expect("verify vadd_n");
        assert!(receipt.z3_icf);

        let inplace = "pub fn add_ip(a: &[f32], out: &mut [f32]) {
            for i in 0..out.len() { out[i] = out[i] + a[i]; }
        }";
        let mi = parse_rust_module(inplace).expect("parse inplace");
        let ip = try_auto_lift_plain_loop_to_gpu(&mi.functions[0]).expect("lift inplace");
        ip.lifted.validate().expect("validate inplace");
        assert_eq!((ip.output_bufs.as_slice(), ip.input_bufs.as_slice()), ([1].as_slice(), [0].as_slice()));
    }

    #[test]
    fn auto_lift_fails_closed_on_unsound_or_non_plain_loops() {
        let cases = [
            ("loop_carried_dep", "pub fn f(a: &[f32], out: &mut [f32]) { for i in 1..out.len() { out[i] = out[i - 1] + a[i]; } }"),
            ("shifted_written_idx", "pub fn f(out: &mut [f32]) { for i in 0..out.len() { out[i] = out[i + 1]; } }"),
            ("scalar_reduction", "pub fn f(a: &[f32]) -> f32 { let mut acc: f32 = 0.0; for i in 0..a.len() { acc = acc + a[i]; } acc }"),
            ("already_gid_x", "pub fn f(a: &[f32], out: &mut [f32], gid_x: u32) { out[gid_x as usize] = a[gid_x as usize]; }"),
            ("nested_loops", "pub fn f(a: &[f32], out: &mut [f32], n: u32) { for i in 0..n { for j in 0..n { out[i as usize] = a[j as usize]; } } }"),
            ("strided_store", "pub fn f(a: &[f32], out: &mut [f32]) { for i in 0..out.len() { out[i * 2] = a[i]; } }"),
            ("narrow_cast_idx", "pub fn f(a: &[f32], out: &mut [f32]) { for i in 0..out.len() { out[(i as u8) as usize] = a[i]; } }"),
            ("narrow_iv_u8", "pub fn f(a: &[f32], out: &mut [f32], n: u8) { for i in 0u8..n { out[i as usize] = a[i as usize]; } }"),
            ("narrow_iv_u16", "pub fn f(a: &[f32], out: &mut [f32], n: u16) { for i in 0u16..n { out[i as usize] = a[i as usize]; } }"),
        ];
        for (name, src) in cases {
            let m = parse_rust_module(src).unwrap_or_else(|e| panic!("parse {name}: {e}"));
            assert!(try_auto_lift_plain_loop_to_gpu(&m.functions[0]).is_none(), "{name} must fail closed");
        }
        // Knockouts requiring hand-built RVSDG: HostEffect, shared AliasZone, nested Gamma non-inv load idx.
        let mk_loop = |mode: u8| {
            let mut f = Function::new("ko");
            let b0 = f.add_buf(crate::ir::BufDecl {
                id: 0, name: "out".into(), access: BufAccess::MutNoAlias, elem_ty: ElemTy::F32,
                lanes: 1, static_len: None, domain: ValueDomain::top(), pre_init: false, alias_group: 0,
            });
            let b1 = if mode != 0 {
                f.add_buf(crate::ir::BufDecl {
                    id: 1, name: "in_b".into(), access: BufAccess::ReadOnly, elem_ty: ElemTy::F32,
                    lanes: 1, static_len: None, domain: ValueDomain::top(), pre_init: false,
                    alias_group: if mode == 1 { 0 } else { 1 },
                })
            } else { b0 };
            let m0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
            let len = f.push_node(0, ElemTy::U64, Op::SliceLen(b0));
            let z = f.push_node(0, ElemTy::U64, Op::ConstInt(0));
            let cond = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Ult, z, len));
            let br0 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
            let (b0_i, b0_m) = (f.add_region_arg(br0, ElemTy::U64, None), f.add_region_arg(br0, ElemTy::MemToken, None));
            f.set_results(br0, vec![b0_i, b0_m]);
            let br1 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
            let (b1_i, b1_m) = (f.add_region_arg(br1, ElemTy::U64, None), f.add_region_arg(br1, ElemTy::MemToken, None));
            let tb = f.new_region(br1, RegionKind::ThetaBody { theta_node: 0 });
            let (ti, tm) = (f.add_region_arg(tb, ElemTy::U64, None), f.add_region_arg(tb, ElemTy::MemToken, None));
            let one = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
            let (tm_st, val_st) = match mode {
                0 => (f.push_node(tb, ElemTy::MemToken, Op::HostEffect { mem: tm, op_tag: 0x42, args: vec![ti] }), f.push_node(tb, ElemTy::F32, Op::ConstF32(1.0f32.to_bits()))),
                1 => (tm, f.push_node(tb, ElemTy::F32, Op::Load { mem: tm, buf: b1, idx: ti })),
                _ => {
                    let gp = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ti, len));
                    let gb0 = f.new_region(tb, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
                    let bm0 = f.add_region_arg(gb0, ElemTy::MemToken, None);
                    let _ = f.add_region_arg(gb0, ElemTy::U64, None);
                    let fv0 = f.push_node(gb0, ElemTy::F32, Op::ConstF32(0.0f32.to_bits()));
                    f.set_results(gb0, vec![bm0, fv0]);
                    let gb1 = f.new_region(tb, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
                    let bm1 = f.add_region_arg(gb1, ElemTy::MemToken, None);
                    let bi = f.add_region_arg(gb1, ElemTy::U64, None);
                    let nidx = f.push_node(gb1, ElemTy::U64, Op::Add(bi, one));
                    let lv = f.push_node(gb1, ElemTy::F32, Op::Load { mem: bm1, buf: b1, idx: nidx });
                    f.set_results(gb1, vec![bm1, lv]);
                    let ig = f.push_node(tb, ElemTy::MemToken, Op::Gamma { pred: gp, inputs: vec![tm, ti], branches: vec![gb0, gb1], output_tys: vec![ElemTy::MemToken, ElemTy::F32] });
                    (f.push_node(tb, ElemTy::MemToken, Op::Project { owner: ig, index: 0 }), f.push_node(tb, ElemTy::F32, Op::Project { owner: ig, index: 1 }))
                }
            };
            let tm3 = f.push_node(tb, ElemTy::MemToken, Op::Store { mem: tm_st, buf: b0, idx: ti, val: val_st });
            let ni = f.push_node(tb, ElemTy::U64, Op::Add(ti, one));
            let nc = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, len));
            f.set_results(tb, vec![nc, ni, tm3]);
            let th = f.push_node(br1, ElemTy::MemToken, Op::Theta { inputs: vec![b1_i, b1_m], body: tb, output_tys: vec![ElemTy::U64, ElemTy::MemToken] });
            let (p_i, p_m) = (f.push_node(br1, ElemTy::U64, Op::Project { owner: th, index: 0 }), f.push_node(br1, ElemTy::MemToken, Op::Project { owner: th, index: 1 }));
            f.set_results(br1, vec![p_i, p_m]);
            let g = f.push_node(0, ElemTy::MemToken, Op::Gamma { pred: cond, inputs: vec![z, m0], branches: vec![br0, br1], output_tys: vec![ElemTy::U64, ElemTy::MemToken] });
            let gm = f.push_node(0, ElemTy::MemToken, Op::Project { owner: g, index: 1 });
            f.set_results(0, vec![gm]);
            f.return_tys = vec![ElemTy::MemToken];
            f.validate().expect("ko fn valid");
            f
        };
        assert!(try_auto_lift_plain_loop_to_gpu(&mk_loop(0)).is_none(), "host_effect must fail");
        assert!(try_auto_lift_plain_loop_to_gpu(&mk_loop(1)).is_none(), "shared alias_group must fail");
        assert!(try_auto_lift_plain_loop_to_gpu(&mk_loop(2)).is_none(), "nested gamma non-inv idx must fail");
    }
}
