//! Fail-closed AoS-to-SoA scalarization and unit-stride column splitting.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::rvsdg::{node_mem_input, set_node_mem_input};
use crate::ir::{BufDecl, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RewriteTrace};
use crate::opt::aegraph::dce_compact;
use crate::opt::fixpoint::{self, FunctionFixpoint};
use crate::opt::ir_util::remap_op_ids;

use super::detect::detect_strided_aos;
use super::types::{
    AffineFieldAccess, AoSBufPlan, SoaBufferSplit, SoaDetectionReport, SoaLayoutPlan,
    SoaRewriteResult, SoaThetaPlan, StructSoaReport, count_value_uses, is_mem_token_result_slot,
};

fn bypass_mem_node(func: &mut Function, region: RegionId, target: NodeId, replacement_mem: NodeId) {
    let nodes = func.regions[region].nodes.clone();
    for nid in nodes {
        if nid == target {
            continue;
        }
        if node_mem_input(&func.nodes[nid].op) == Some(target) {
            let _ = set_node_mem_input(&mut func.nodes[nid].op, replacement_mem);
        }
    }
    let n_res = func.regions[region].results.len();
    for slot in 0..n_res {
        if func.regions[region].results[slot] == target
            && is_mem_token_result_slot(func, region, slot)
        {
            func.regions[region].results[slot] = replacement_mem;
        }
    }
    func.regions[region].nodes.retain(|&id| id != target);
}

fn replace_value_uses_in_region(func: &mut Function, region: RegionId, from: NodeId, to: NodeId) {
    let nodes = func.regions[region].nodes.clone();
    for nid in nodes {
        remap_op_ids(
            &mut func.nodes[nid].op,
            |id| if id == from { to } else { id },
        );
    }
    for res in &mut func.regions[region].results {
        if *res == from {
            *res = to;
        }
    }
}

fn scalarize_theta_in_place(
    func: &mut Function,
    theta: &SoaThetaPlan,
    dirty: &mut [bool],
    dead_loads: &mut usize,
    forwarded_loads: &mut usize,
) -> usize {
    let mut rewritten = 0usize;
    let uses = count_value_uses(func);
    let mut acc_by_node: BTreeMap<NodeId, &AffineFieldAccess> = BTreeMap::new();
    let mut safe_dce_bufs = BTreeSet::new();
    for cand in &theta.candidates {
        if cand.bounds_safe_for_dce {
            safe_dce_bufs.insert(cand.buf);
        }
        for acc in &cand.accesses {
            acc_by_node.insert(acc.node, acc);
        }
    }

    let body = theta.body_region;
    let mut known_field_val: BTreeMap<(u8, u8), NodeId> = BTreeMap::new();
    let scan_nodes = func.regions[body].nodes.clone();

    for nid in scan_nodes {
        let Some(&acc) = acc_by_node.get(&nid) else {
            continue;
        };
        if acc.is_write {
            if let Some(val) = acc.val_node {
                known_field_val.insert((acc.buf, acc.field_off), val);
            }
            continue;
        }

        let is_dead = uses.get(nid).copied().unwrap_or(0) == 0
            && !func.regions[body].proof_guards.contains_key(&nid);
        if is_dead && safe_dce_bufs.contains(&acc.buf) {
            let cur_mem = node_mem_input(&func.nodes[nid].op).unwrap_or(acc.mem_node);
            bypass_mem_node(func, body, nid, cur_mem);
            dirty[nid] = true;
            *dead_loads += 1;
            rewritten += 1;
            continue;
        }

        if let Some(&known) = known_field_val.get(&(acc.buf, acc.field_off))
            && safe_dce_bufs.contains(&acc.buf)
        {
            let cur_mem = node_mem_input(&func.nodes[nid].op).unwrap_or(acc.mem_node);
            bypass_mem_node(func, body, nid, cur_mem);
            replace_value_uses_in_region(func, body, nid, known);
            dirty[nid] = true;
            *forwarded_loads += 1;
            rewritten += 1;
            continue;
        }

        known_field_val.insert((acc.buf, acc.field_off), nid);
    }

    rewritten
}

/// Runs ABI-preserving in-place strided field scalarization for `optimize_verified_pipeline_with_pre`.
/// Returns `Ok(None)` when no safe scalarization applies (`Ablation == Off` bit-exact identity).
pub(crate) fn scalarize_in_place_for_pipeline(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<Option<(Function, FunctionFixpoint, BTreeMap<NodeId, NodeId>)>, DangerSignal> {
    let det = detect_strided_aos(func, Some(fix));
    if det.thetas.is_empty() {
        return Ok(None);
    }

    let orig_len = func.nodes.len();
    let mut out = func.clone();
    let mut dirty = vec![false; orig_len];
    let mut dead_loads = 0usize;
    let mut forwarded = 0usize;
    let mut total_rewritten = 0usize;

    for theta in &det.thetas {
        total_rewritten +=
            scalarize_theta_in_place(&mut out, theta, &mut dirty, &mut dead_loads, &mut forwarded);
    }

    if total_rewritten == 0 {
        return Ok(None);
    }

    let mut dummy_trace = RewriteTrace::default();
    let remap = dce_compact(&mut out, &mut dummy_trace);
    if out == *func {
        return Ok(None);
    }
    out.validate()?;
    let Ok(out_fix) = fixpoint::analyze_function_prevalidated(&out) else {
        return Ok(None);
    };

    let mut out_to_in = BTreeMap::new();
    for (orig_id, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty
            && let Some(new_id) = remap.get(orig_id).and_then(|x| *x)
            && out.nodes.get(new_id).map(|n| n.region) == func.nodes.get(orig_id).map(|n| n.region)
        {
            out_to_in.insert(new_id, orig_id);
        }
    }
    Ok(Some((out, out_fix, out_to_in)))
}

fn buf_used_outside_thetas(func: &Function, buf: u8, theta_bodies: &BTreeSet<RegionId>) -> bool {
    for node in &func.nodes {
        match node.op {
            Op::BufPtr(b) if b == buf => return true,
            Op::Load { buf: b, .. }
            | Op::Store { buf: b, .. }
            | Op::Alloc { buf: b, .. }
            | Op::Free { buf: b, .. }
            | Op::Init { buf: b, .. }
            | Op::CheckGen { buf: b, .. }
                if b == buf && !theta_bodies.contains(&node.region) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn split_eligible_buffers(
    func: &mut Function,
    det: &SoaDetectionReport,
) -> Option<(SoaLayoutPlan, usize)> {
    let mut cand_by_buf: BTreeMap<u8, Vec<(&SoaThetaPlan, &AoSBufPlan)>> = BTreeMap::new();
    let mut theta_bodies = BTreeSet::new();
    for theta in &det.thetas {
        theta_bodies.insert(theta.body_region);
        for cand in &theta.candidates {
            cand_by_buf.entry(cand.buf).or_default().push((theta, cand));
        }
    }

    let mut next_alias = func
        .bufs
        .iter()
        .map(|b| b.alias_group)
        .max()
        .unwrap_or(0)
        .saturating_add(1);
    let orig_buf_count = func.bufs.len();
    let mut splits = Vec::new();
    let mut fields_rewritten = 0usize;

    let buf_ids: Vec<u8> = cand_by_buf.keys().copied().collect();
    for buf in buf_ids {
        if buf_used_outside_thetas(func, buf, &theta_bodies) {
            continue;
        }
        let entries = &cand_by_buf[&buf];
        let stride = entries[0].1.stride;
        if !entries.iter().all(|(_, c)| c.stride == stride) {
            continue;
        }

        let mut live_fields_set = BTreeSet::new();
        for (_, cand) in entries {
            live_fields_set.extend(cand.live_fields.iter().copied());
        }
        if live_fields_set.is_empty() {
            continue;
        }
        let live_fields: Vec<u8> = live_fields_set.into_iter().collect();
        if func.bufs.len() + live_fields.len().saturating_sub(1) > 250 {
            continue;
        }

        let orig_decl = func.bufs[usize::from(buf)].clone();
        let col_static_len = orig_decl.static_len.map(|n| n / usize::from(stride));
        let mut field_to_col_buf = Vec::with_capacity(live_fields.len());

        for (idx, &f_off) in live_fields.iter().enumerate() {
            let col_id = if idx == 0 {
                let d = &mut func.bufs[usize::from(buf)];
                d.name = format!("{}_f{}", orig_decl.name, f_off);
                d.static_len = col_static_len;
                buf
            } else {
                let ag = next_alias;
                next_alias = next_alias.saturating_add(1);
                func.add_buf(BufDecl {
                    id: 0,
                    name: format!("{}_f{}", orig_decl.name, f_off),
                    access: orig_decl.access,
                    elem_ty: orig_decl.elem_ty,
                    lanes: 0,
                    static_len: col_static_len,
                    domain: orig_decl.domain,
                    pre_init: orig_decl.pre_init,
                    alias_group: ag,
                })
            };
            field_to_col_buf.push((f_off, col_id));
        }

        let field_map: BTreeMap<u8, u8> = field_to_col_buf.iter().copied().collect();
        rewrite_buf_accesses_to_unit_stride(func, buf, stride, &field_map, entries);
        fields_rewritten += live_fields.len();
        splits.push(SoaBufferSplit {
            orig_buf: buf,
            stride,
            elem_ty: orig_decl.elem_ty,
            field_to_col_buf,
        });
    }

    if splits.is_empty() {
        return None;
    }

    Some((
        SoaLayoutPlan {
            splits,
            orig_buf_count,
            new_buf_count: func.bufs.len(),
        },
        fields_rewritten,
    ))
}

fn rewrite_buf_accesses_to_unit_stride(
    func: &mut Function,
    orig_buf: u8,
    stride: u8,
    field_map: &BTreeMap<u8, u8>,
    entries: &[(&SoaThetaPlan, &AoSBufPlan)],
) {
    let primary_col = field_map.values().next().copied().unwrap_or(orig_buf);
    for &(theta, cand) in entries {
        let body = theta.body_region;
        let mut col_len_nodes: BTreeMap<u8, NodeId> = BTreeMap::new();
        for acc in &cand.accesses {
            let Some(&col_buf) = field_map.get(&acc.field_off) else {
                continue;
            };
            let new_idx = if acc.has_bounds_check {
                let start = func.regions[body].nodes.len();
                let slen_ty = if func.nodes[acc.k_node].ty == ElemTy::U64 {
                    ElemTy::U64
                } else {
                    ElemTy::I64
                };
                let len_nid = *col_len_nodes
                    .entry(col_buf)
                    .or_insert_with(|| func.push_node(body, slen_ty, Op::SliceLen(col_buf)));
                let k_ty = func.nodes[acc.k_node].ty;
                let bc_nid = func.push_node(
                    body,
                    k_ty,
                    Op::BoundsCheck {
                        idx: acc.k_node,
                        len: len_nid,
                    },
                );
                let added = func.regions[body].nodes.len() - start;
                if let Some(pos) = func.regions[body].nodes[..start]
                    .iter()
                    .position(|&id| id == acc.node)
                {
                    func.regions[body].nodes[pos..].rotate_right(added);
                }
                bc_nid
            } else {
                acc.k_node
            };

            match &mut func.nodes[acc.node].op {
                Op::Load { buf, idx, .. } => {
                    *buf = col_buf;
                    *idx = new_idx;
                }
                Op::Store { buf, idx, .. } => {
                    *buf = col_buf;
                    *idx = new_idx;
                }
                _ => {}
            }
        }
    }

    rewrite_slice_len_refs(func, orig_buf, primary_col, stride);
}

fn rewrite_slice_len_refs(func: &mut Function, orig_buf: u8, primary_col: u8, stride: u8) {
    let slen_nodes: Vec<(NodeId, RegionId, ElemTy)> = func
        .nodes
        .iter()
        .filter_map(|n| {
            matches!(n.op, Op::SliceLen(b) if b == orig_buf).then_some((n.id, n.region, n.ty))
        })
        .collect();

    for (slen_id, reg, ty) in slen_nodes {
        let mut div_users = Vec::new();
        for node in &func.nodes {
            let is_stride_div = match node.op {
                Op::Div(a, b) if a == slen_id => {
                    matches!(func.nodes.get(b).map(|n| &n.op), Some(Op::ConstInt(s)) if *s == i64::from(stride))
                }
                Op::Ushr(a, b) if a == slen_id && stride.is_power_of_two() => {
                    let sh = i64::from(stride.trailing_zeros());
                    matches!(func.nodes.get(b).map(|n| &n.op), Some(Op::ConstInt(c)) if *c == sh)
                }
                _ => false,
            };
            if is_stride_div {
                div_users.push(node.id);
            }
        }
        let start = func.regions[reg].nodes.len();
        let col_len = func.push_node(reg, ty, Op::SliceLen(primary_col));
        for div_id in div_users {
            for r in 0..func.regions.len() {
                replace_value_uses_in_region(func, r, div_id, col_len);
            }
        }
        let still_used = func.nodes.iter().any(|n| {
            let mut ops = Vec::new();
            n.op.operands(&mut ops);
            ops.contains(&slen_id)
        }) || func.regions.iter().any(|r| r.results.contains(&slen_id));
        if still_used {
            let c_stride = func.push_node(reg, ty, Op::ConstInt(i64::from(stride)));
            let scaled = func.push_node(reg, ty, Op::Mul(col_len, c_stride));
            for r in 0..func.regions.len() {
                replace_value_uses_in_region(func, r, slen_id, scaled);
            }
        }
        let added = func.regions[reg].nodes.len() - start;
        if let Some(pos) = func.regions[reg].nodes[..start]
            .iter()
            .position(|&id| id == slen_id)
        {
            func.regions[reg].nodes[pos..].rotate_right(added);
        }
    }
}

/// Runs full fail-closed AoS-to-SoA scalarization and unit-stride field splitting.
pub fn rewrite_aos_to_soa(func: &Function) -> Result<SoaRewriteResult, DangerSignal> {
    func.validate()?;
    let fix = fixpoint::analyze_function(func).ok();
    let det = detect_strided_aos(func, fix.as_ref());

    let mut report = StructSoaReport {
        analyzed_thetas: det.analyzed_thetas,
        candidate_thetas: det.thetas.len(),
        rejected: det.rejected.clone(),
        ..StructSoaReport::default()
    };

    if det.thetas.is_empty() || fix.is_none() {
        return Ok(SoaRewriteResult {
            func: func.clone(),
            report,
            layout: None,
        });
    }

    let mut out = func.clone();
    let mut dirty = vec![false; func.nodes.len()];
    for theta in &det.thetas {
        report.rewritten_fields += scalarize_theta_in_place(
            &mut out,
            theta,
            &mut dirty,
            &mut report.eliminated_dead_loads,
            &mut report.forwarded_field_loads,
        );
    }

    let fix_after = fixpoint::analyze_function(&out)?;
    let det_after = detect_strided_aos(&out, Some(&fix_after));
    let layout = if let Some((plan, split_fields)) = split_eligible_buffers(&mut out, &det_after) {
        report.split_buffers = plan.splits.len();
        report.rewritten_fields += split_fields;
        Some(plan)
    } else {
        None
    };

    if report.rewritten_fields == 0 && layout.is_none() {
        return Ok(SoaRewriteResult {
            func: func.clone(),
            report,
            layout: None,
        });
    }

    let mut dummy_trace = RewriteTrace::default();
    let _ = dce_compact(&mut out, &mut dummy_trace);
    out.validate()?;
    report.changed = out != *func;

    Ok(SoaRewriteResult {
        func: out,
        report,
        layout,
    })
}
