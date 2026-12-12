//! Shared region traversal, `PackedDbm` bounds certification, and slice/DAG helpers
//! for canonical monoid classification.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, PackedDbm, RegionId};

use super::const_eval::const_eval_i64;
use super::consts::MAX_SLICE_ARGS;
use super::types::{BoundsOracle, MonoidSliceArg};

/// Returns `true` iff `region_id` (or nested `Gamma` branches) contains any `Op::Theta`.
pub fn contains_nested_theta(func: &Function, region_id: RegionId, depth: usize) -> bool {
    let mut stack = vec![(region_id, depth)];
    while let Some((rid, d)) = stack.pop() {
        if d >= 32 {
            return true;
        }
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Theta { .. } => return true,
                Op::Gamma { branches, .. } => {
                    stack.extend(branches.iter().map(|&br| (br, d + 1)));
                }
                _ => {}
            }
        }
    }
    false
}

/// Collects leaf bound nodes through nested `Op::Min(a, b)` trees in `O(1)` depth.
pub fn collect_min_bound_leaves(func: &Function, nid: NodeId, out: &mut Vec<NodeId>) {
    let mut stack = vec![nid];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) || seen.len() > 16 {
            continue;
        }
        match func.nodes[cur].op {
            Op::Min(a, b) => {
                stack.push(b);
                stack.push(a);
            }
            Op::Cast {
                val,
                to: ElemTy::I64,
                ..
            } if func.nodes[val].ty == ElemTy::U64 => {
                stack.push(val);
            }
            _ => out.push(cur),
        }
    }
}

/// Checks via `PackedDbm` (and optional `BoundsOracle`) that every accessed linear
/// buffer satisfies `0 <= iv < bound <= buf.len()` so strip-mining never over-reads.
pub fn certify_bounds_with_dbm(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    tb_i: NodeId,
    bound_nodes: &[NodeId],
    linear_bufs: &[u8],
    iv_stride: u8,
) -> bool {
    if bound_nodes.is_empty() || linear_bufs.is_empty() {
        return false;
    }

    let mut leaf_bounds = Vec::new();
    for &b in bound_nodes {
        collect_min_bound_leaves(func, b, &mut leaf_bounds);
    }

    let mut slice_len_nodes: BTreeMap<u8, Vec<NodeId>> = BTreeMap::new();
    if oracle.is_some() {
        for node in &func.nodes {
            if let Op::SliceLen(b) = node.op {
                slice_len_nodes.entry(b).or_default().push(node.id);
            }
        }
    }

    let mut dbm = PackedDbm::new();
    let _ = dbm.add_lower(tb_i, 0);
    for &b in &leaf_bounds {
        let _ = dbm.add_diff(tb_i, b, -i128::from(iv_stride.max(1)));
    }

    for &buf_id in linear_bufs {
        let Some(decl) = func.bufs.get(usize::from(buf_id)) else {
            return false;
        };
        let known_len = decl.known_len();
        let mut buf_proved = false;

        for &lb in &leaf_bounds {
            if let Op::SliceLen(b) = func.nodes[lb].op
                && b == buf_id
            {
                let _ = dbm.add_diff(tb_i, lb, -1);
                if dbm.diff_bound(tb_i, lb).is_some_and(|d| d <= -1) {
                    buf_proved = true;
                    break;
                }
            }
            if let Some(klen) = known_len {
                if let Some(c) = const_eval_i64(func, lb)
                    && c >= 0
                    && usize::try_from(c).is_ok_and(|cu| cu <= klen)
                {
                    let _ = dbm.add_upper(tb_i, i128::from(c) - 1);
                    buf_proved = true;
                    break;
                }
                if let Some(or) = oracle
                    && let Some(dom) = or.node_domain(lb)
                    && !dom.is_empty()
                    && dom.lo >= 0
                    && dom.hi <= klen as i128
                {
                    let _ = dbm.add_upper(tb_i, dom.hi - 1);
                    buf_proved = true;
                    break;
                }
            }
            if let Some(or) = oracle
                && let Some(lens) = slice_len_nodes.get(&buf_id)
                && lens.iter().any(|&ln| or.any_entry_dbm_le(lb, ln))
            {
                buf_proved = true;
                break;
            }
        }
        if !buf_proved {
            return false;
        }
    }

    !dbm.is_bottom()
}

/// Builds deduplicated `MonoidSliceArg` records from loop loads and stores.
pub fn build_slice_args(
    func: &Function,
    loads: &[(u8, NodeId)],
    stores: &[(u8, NodeId, NodeId)],
) -> Option<Vec<MonoidSliceArg>> {
    let mut seen = BTreeSet::new();
    let mut args = Vec::new();
    for &(b, _) in loads {
        if seen.insert(b) {
            let decl = func.bufs.get(usize::from(b))?;
            args.push(MonoidSliceArg {
                buf: b,
                elem_ty: decl.elem_ty,
                read_only: matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_)),
            });
        }
    }
    for &(b, _, _) in stores {
        if seen.insert(b) {
            let decl = func.bufs.get(usize::from(b))?;
            args.push(MonoidSliceArg {
                buf: b,
                elem_ty: decl.elem_ty,
                read_only: false,
            });
        }
    }
    (args.len() <= MAX_SLICE_ARGS).then_some(args)
}

/// Returns `true` iff `target` is reachable in the operand DAG rooted at `root`.
pub fn dag_references_node(func: &Function, root: NodeId, target: NodeId) -> bool {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if nid == target {
            return true;
        }
        if !visited.insert(nid) {
            continue;
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        stack.extend(ops.iter().copied());
    }
    false
}
