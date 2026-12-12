//! Structural RVSDG `Theta` classifier for pure read-only single-live-output
//! write-once sentinel-latch scans (`if cond && found == sentinel { found = expr }`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionId};
use crate::monoid::{
    IvSpec, ThetaLoc, build_slice_args, const_eval_i64, const_i64, locate_theta_site,
    resolve_to_root,
};
use crate::opt::monoid_vec::types::WriteOnceLatchPlan;

use super::twobuf_scan::{extract_iv_with_outer_bounds, is_theta_proj_live_to_root};

const MAX_LATCH_GAMMA_DEPTH: u8 = 8;
const MAX_LATCH_LEAVES: usize = 32;
const MAX_LATCH_MUT_SLOTS: usize = 6;

struct LatchWriteLeaf {
    conds: Vec<(NodeId, bool, BTreeMap<NodeId, NodeId>)>,
    val: NodeId,
    aliases: BTreeMap<NodeId, NodeId>,
}

/// Classifies an RVSDG `Function` into a [`WriteOnceLatchPlan`] without
/// running mutating pre-normalization (safe to call directly from `asm::isle`).
#[must_use]
pub fn classify_write_once_latch_raw(func: &Function) -> Option<WriteOnceLatchPlan> {
    if func.validate().is_err() {
        return None;
    }
    let loc = locate_theta_site(func)?;
    if !loc.post_exit_gammas.is_empty() {
        return None;
    }

    let breg = &func.regions[loc.theta_body];
    if breg.arguments.len() != loc.theta_inputs.len()
        || breg.results.len() != loc.theta_inputs.len() + 1
    {
        return None;
    }

    let mut loads = Vec::new();
    if !scan_pure_readonly_region(func, loc.theta_body, &mut loads, 0) {
        return None;
    }

    let iv = extract_iv_with_outer_bounds(func, &loc)?;
    if iv.iv_stride != 1 || !iv.extra_iv_slots.is_empty() || iv.early_flag.is_some() {
        return None;
    }

    let latch_slot = single_live_non_iv_slot(func, &loc, iv.iv_slot)?;
    let init_latch = resolve_to_root(func, &loc, loc.theta_inputs[latch_slot])?;

    let tb_latch = breg.arguments[latch_slot];
    let next_latch = breg.results[latch_slot + 1];
    if next_latch == tb_latch {
        return None;
    }

    let mut leaves = Vec::new();
    let mut conds = Vec::new();
    let empty_aliases = BTreeMap::new();
    if !trace_latch_writes(
        func,
        next_latch,
        tb_latch,
        &empty_aliases,
        &mut conds,
        &mut leaves,
    ) || leaves.is_empty()
    {
        return None;
    }

    for leaf in &leaves {
        let mut flat = Vec::new();
        for (c_nid, expect, al) in &leaf.conds {
            flatten_conjunct(func, *c_nid, *expect, al, &mut flat, 0);
        }
        let has_sentinel_guard = flat.iter().any(|(c_nid, expect, al)| {
            matches_sentinel_eq(func, &loc, *c_nid, *expect, al, tb_latch, init_latch)
        });
        if !has_sentinel_guard {
            return None;
        }
        if !write_value_disjoint_from_sentinel(func, &loc, &iv, leaf.val, &leaf.aliases, init_latch)
        {
            return None;
        }
    }

    let mut mut_slots = Vec::new();
    for slot in 0..loc.theta_inputs.len() {
        if slot == iv.iv_slot || slot == latch_slot {
            continue;
        }
        let arg = breg.arguments[slot];
        let res = breg.results[slot + 1];
        if !func.nodes[arg].ty.is_mem_token() && res != arg {
            if func.nodes[arg].ty == ElemTy::F32 {
                return None;
            }
            mut_slots.push(slot);
        }
    }
    if mut_slots.len() > MAX_LATCH_MUT_SLOTS {
        return None;
    }

    let slice_args = build_slice_args(func, &loads, &[])?;
    Some(WriteOnceLatchPlan {
        loc: loc.clone(),
        theta_body: loc.theta_body,
        iv_slot: iv.iv_slot,
        tb_i: iv.tb_i,
        init_iv: iv.init_val,
        signed_cmp: iv.signed_cmp,
        bound_nodes: iv.bound_nodes,
        slice_args,
        latch_slot,
        init_latch,
        mut_slots,
    })
}

fn scan_pure_readonly_region(
    func: &Function,
    reg_id: RegionId,
    loads: &mut Vec<(u8, NodeId)>,
    depth: u8,
) -> bool {
    for &nid in &func.regions[reg_id].nodes {
        match &func.nodes[nid].op {
            Op::Store { .. }
            | Op::HostEffect { .. }
            | Op::Theta { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::CheckGen { .. }
            | Op::SafetyAssert { .. }
            | Op::Div(..)
            | Op::Rem(..) => return false,
            Op::Load { buf, idx, .. } => {
                let Some(decl) = func.bufs.get(usize::from(*buf)) else {
                    return false;
                };
                if !matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_)) {
                    return false;
                }
                loads.push((*buf, *idx));
            }
            Op::Gamma { branches, .. } => {
                if depth >= MAX_LATCH_GAMMA_DEPTH || branches.len() != 2 {
                    return false;
                }
                for &br in branches {
                    if !scan_pure_readonly_region(func, br, loads, depth + 1) {
                        return false;
                    }
                }
            }
            _ => {}
        }
    }
    true
}

fn single_live_non_iv_slot(func: &Function, loc: &ThetaLoc, iv_slot: usize) -> Option<usize> {
    let parent_reg = func.nodes[loc.theta_node].region;
    let mut live_slots = BTreeSet::new();
    for &nid in &func.regions[parent_reg].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == loc.theta_node
            && !func.nodes[nid].ty.is_mem_token()
            && is_theta_proj_live_to_root(func, loc, nid)
        {
            live_slots.insert(index);
        }
    }
    if live_slots.len() != 1 {
        return None;
    }
    let slot = *live_slots.iter().next()?;
    (slot != iv_slot).then_some(slot)
}

fn resolve_alias(mut nid: NodeId, aliases: &BTreeMap<NodeId, NodeId>) -> NodeId {
    for _ in 0..32 {
        if let Some(&next) = aliases.get(&nid) {
            nid = next;
        } else {
            break;
        }
    }
    nid
}

fn trace_latch_writes(
    func: &Function,
    nid: NodeId,
    tb_latch: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
    conds: &mut Vec<(NodeId, bool, BTreeMap<NodeId, NodeId>)>,
    leaves: &mut Vec<LatchWriteLeaf>,
) -> bool {
    if leaves.len() >= MAX_LATCH_LEAVES {
        return false;
    }
    let cur = resolve_alias(nid, aliases);
    if cur == tb_latch {
        return true;
    }
    let Some(node) = func.nodes.get(cur) else {
        return false;
    };
    match &node.op {
        Op::Select { cond, t_val, f_val } => {
            conds.push((*cond, true, aliases.clone()));
            let ok_t = trace_latch_writes(func, *t_val, tb_latch, aliases, conds, leaves);
            conds.pop();
            if !ok_t {
                return false;
            }
            conds.push((*cond, false, aliases.clone()));
            let ok_f = trace_latch_writes(func, *f_val, tb_latch, aliases, conds, leaves);
            conds.pop();
            ok_f
        }
        Op::Project { owner, index } => {
            let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes[*owner].op
            else {
                return false;
            };
            if branches.len() != 2 {
                return false;
            }
            for (br_idx, expect) in [(0usize, false), (1usize, true)] {
                let br_reg = &func.regions[branches[br_idx]];
                let Some(&br_res) = br_reg.results.get(*index) else {
                    return false;
                };
                let mut br_aliases = aliases.clone();
                for (i, &inp) in inputs.iter().enumerate() {
                    if !func.nodes[inp].ty.is_mem_token() {
                        br_aliases.insert(br_reg.arguments[i], resolve_alias(inp, aliases));
                    }
                }
                conds.push((*pred, expect, aliases.clone()));
                let ok = trace_latch_writes(func, br_res, tb_latch, &br_aliases, conds, leaves);
                conds.pop();
                if !ok {
                    return false;
                }
            }
            true
        }
        _ => {
            leaves.push(LatchWriteLeaf {
                conds: conds.clone(),
                val: cur,
                aliases: aliases.clone(),
            });
            true
        }
    }
}

fn flatten_conjunct(
    func: &Function,
    nid: NodeId,
    expect: bool,
    aliases: &BTreeMap<NodeId, NodeId>,
    out: &mut Vec<(NodeId, bool, BTreeMap<NodeId, NodeId>)>,
    depth: u8,
) {
    if depth > 16 {
        return;
    }
    let cur = resolve_alias(nid, aliases);
    let Some(node) = func.nodes.get(cur) else {
        return;
    };
    match node.op {
        Op::BitAnd(a, b) if expect && node.ty == ElemTy::Bool => {
            flatten_conjunct(func, a, true, aliases, out, depth + 1);
            flatten_conjunct(func, b, true, aliases, out, depth + 1);
        }
        Op::BitOr(a, b) if !expect && node.ty == ElemTy::Bool => {
            flatten_conjunct(func, a, false, aliases, out, depth + 1);
            flatten_conjunct(func, b, false, aliases, out, depth + 1);
        }
        Op::BitNot(inner) if node.ty == ElemTy::Bool => {
            flatten_conjunct(func, inner, !expect, aliases, out, depth + 1);
        }
        _ => out.push((cur, expect, aliases.clone())),
    }
}

fn matches_sentinel_eq(
    func: &Function,
    loc: &ThetaLoc,
    nid: NodeId,
    expect: bool,
    aliases: &BTreeMap<NodeId, NodeId>,
    tb_latch: NodeId,
    init_latch: NodeId,
) -> bool {
    let want_ck = if expect { CmpKind::Eq } else { CmpKind::Ne };
    let Op::Cmp(ck, lhs, rhs) = func.nodes[nid].op else {
        return false;
    };
    if ck != want_ck {
        return false;
    }
    let l = resolve_alias(lhs, aliases);
    let r = resolve_alias(rhs, aliases);
    if l == tb_latch && is_sentinel_node(func, loc, r, init_latch) {
        return true;
    }
    r == tb_latch && is_sentinel_node(func, loc, l, init_latch)
}

fn is_sentinel_node(func: &Function, loc: &ThetaLoc, nid: NodeId, init_latch: NodeId) -> bool {
    if nid == init_latch || resolve_to_root(func, loc, nid) == Some(init_latch) {
        return true;
    }
    if let (Some(a), Some(b)) = (const_i64(func, nid), const_eval_i64(func, init_latch))
        && a == b
    {
        return true;
    }
    let breg = &func.regions[loc.theta_body];
    if let Op::RegionArg { region, index } = func.nodes[nid].op
        && region == loc.theta_body
        && breg.results.get(index + 1).copied() == Some(nid)
        && let Some(&inp) = loc.theta_inputs.get(index)
        && let Some(root_inp) = resolve_to_root(func, loc, inp)
    {
        if root_inp == init_latch {
            return true;
        }
        if let (Some(a), Some(b)) = (
            const_eval_i64(func, root_inp),
            const_eval_i64(func, init_latch),
        ) {
            return a == b;
        }
    }
    false
}

fn unwrap_cast_with_aliases(
    func: &Function,
    mut nid: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> NodeId {
    for _ in 0..16 {
        nid = resolve_alias(nid, aliases);
        if let Some(node) = func.nodes.get(nid)
            && let Op::Cast { val, .. } | Op::BoundsCheck { idx: val, .. } = node.op
        {
            nid = val;
            continue;
        }
        break;
    }
    nid
}

fn write_value_disjoint_from_sentinel(
    func: &Function,
    loc: &ThetaLoc,
    iv: &IvSpec,
    write_val: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
    init_latch: NodeId,
) -> bool {
    let base = unwrap_cast_with_aliases(func, write_val, aliases);
    if base == iv.tb_i {
        if iv.bound_nodes.contains(&init_latch) {
            return true;
        }
        if !iv.signed_cmp
            && let Some(sent_c) = const_eval_i64(func, init_latch)
        {
            if sent_c == -1 || sent_c < iv.init_val {
                return true;
            }
            if iv
                .bound_nodes
                .iter()
                .filter_map(|&b| const_eval_i64(func, b))
                .any(|b| b >= 0 && sent_c >= b)
            {
                return true;
            }
        }
    }
    if let (Some(wv), Some(sv)) = (
        const_eval_i64(func, write_val),
        const_eval_i64(func, init_latch),
    ) && wv != sv
    {
        return true;
    }
    if let Some(sv) = const_eval_i64(func, init_latch)
        && let Some(dom) = func.nodes[write_val].domain_hint
        && !dom.is_empty()
        && (i128::from(sv) < dom.lo || i128::from(sv) > dom.hi)
    {
        return true;
    }
    let _ = loc;
    false
}
