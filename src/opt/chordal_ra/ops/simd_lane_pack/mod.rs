//! Pre-RA SIMD lane packing (`4x32`/`2x64` quad closure) and idle-`xmm`
//! scalar pressure collapse (`Broadcast -> Vec -> Cast`) over `U32|I32|U64|I64`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::util::reachable_regions_from;
use crate::ir::{ElemTy, Function, NodeId, Op, RegClass, RegionId, RegionKind};
use crate::opt::ir_util::remap_op_ids;

use super::abi::node_reg_class;

pub(super) mod offload;
pub(super) mod remap;
pub use offload::offload_high_pressure_scalars_to_vec;

pub(super) const XMM_SAFE_LIMIT: usize = 14;
pub(super) const X86_MAX_GPRS: usize = 14;
const X86_SYSV_MAX_REG_ARGS: usize = 6;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuadPackKind {
    Simd4x32 { lanes: u8 },
    VecBankQuad { lanes: u8 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuadLanePlan {
    pub kind: QuadPackKind,
    pub region: RegionId,
    pub roots: Vec<NodeId>,
    pub lanes: usize,
    pub elem_ty: ElemTy,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LanePackResult {
    pub changed: bool,
    pub packed_quads: usize,
    pub offloaded_scalars: usize,
    pub plan: Option<QuadLanePlan>,
}

pub(super) fn is_scalar_ty(ty: ElemTy) -> bool {
    !matches!(
        ty,
        ElemTy::F32 | ElemTy::F64 | ElemTy::Ptr | ElemTy::MemToken
    )
}

pub(super) fn vec_elem_ty(ty: ElemTy) -> ElemTy {
    match ty {
        ElemTy::U64 | ElemTy::I64 | ElemTy::U32 | ElemTy::I32 => ty,
        _ => ElemTy::U32,
    }
}

pub(super) fn is_imm32(c: i64) -> bool {
    (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&c)
}

pub(super) fn is_prot(mask: Option<&[bool]>, idx: usize) -> bool {
    mask.is_some_and(|m| m.get(idx).copied().unwrap_or(false))
}

pub(super) fn mk_bcast(func: &mut Function, r: RegionId, ty: ElemTy, val: NodeId) -> NodeId {
    func.push_node(r, ty, Op::Broadcast { val, lanes: 1 })
}

pub(super) fn mk_cast(func: &mut Function, r: RegionId, to: ElemTy, val: NodeId) -> NodeId {
    func.push_node(
        r,
        to,
        Op::Cast {
            val,
            to,
            signed: false,
        },
    )
}

pub(super) fn count_region_vecs(func: &Function, rid: RegionId) -> usize {
    func.regions[rid]
        .nodes
        .iter()
        .chain(func.regions[rid].arguments.iter())
        .filter(|&&nid| node_reg_class(func, nid) == Some(RegClass::Vec))
        .count()
}

pub(super) fn splice_nodes(
    nodes: &mut Vec<NodeId>,
    target: NodeId,
    inserted: &[NodeId],
    after: bool,
) {
    if inserted.is_empty() {
        return;
    }
    nodes.retain(|id| !inserted.contains(id));
    if let Some(pos) = nodes.iter().position(|&id| id == target) {
        let idx = pos + usize::from(after);
        nodes.splice(idx..idx, inserted.iter().copied());
    } else {
        nodes.extend(inserted.iter().copied());
    }
}

pub(super) fn mk_bcast_scalar(
    func: &mut Function,
    r: RegionId,
    orig_ty: ElemTy,
    val: NodeId,
    inserted: &mut Vec<NodeId>,
) -> NodeId {
    let vty = vec_elem_ty(orig_ty);
    if vty != orig_ty {
        let w = mk_cast(func, r, vty, val);
        let b = mk_bcast(func, r, vty, w);
        inserted.extend([w, b]);
        b
    } else {
        let b = mk_bcast(func, r, vty, val);
        inserted.push(b);
        b
    }
}

pub(super) fn emit_vec_unpack(
    func: &mut Function,
    region: RegionId,
    vec_id: NodeId,
    ty: ElemTy,
    inserted: &mut Vec<NodeId>,
) -> NodeId {
    if matches!(
        ty,
        ElemTy::I32 | ElemTy::U8 | ElemTy::I8 | ElemTy::U16 | ElemTy::I16 | ElemTy::Bool
    ) {
        let u32_tmp = mk_cast(func, region, ElemTy::U32, vec_id);
        let out_val = mk_cast(func, region, ty, u32_tmp);
        inserted.extend([u32_tmp, out_val]);
        out_val
    } else {
        let id = mk_cast(func, region, ty, vec_id);
        inserted.push(id);
        id
    }
}

pub(super) fn guard_set(func: &Function, rid: RegionId) -> BTreeSet<NodeId> {
    let mut g: BTreeSet<NodeId> = func.regions[rid].proof_guards.values().copied().collect();
    for &nid in &func.regions[rid].nodes {
        if matches!(
            func.nodes[nid].op,
            Op::SafetyAssert { .. } | Op::BoundsCheck { .. } | Op::CheckGen { .. }
        ) {
            g.insert(nid);
        }
    }
    g
}

pub(super) fn is_guarded_use(
    func: &Function,
    guards: &BTreeSet<NodeId>,
    user: NodeId,
    target: NodeId,
) -> bool {
    let node = &func.nodes[user];
    guards.contains(&user)
        || node.checked_overflow
        || match node.op {
            Op::Load { idx, .. } | Op::Store { idx, .. } | Op::Init { idx, .. } => idx == target,
            Op::Cmp(_, a, b) => {
                matches!(func.nodes[a].op, Op::SliceLen(_))
                    || matches!(func.nodes[b].op, Op::SliceLen(_))
                    || (matches!(func.regions[node.region].kind, RegionKind::ThetaBody { .. })
                        && func.regions[node.region].results.first() == Some(&user)
                        && func.regions[node.region]
                            .nodes
                            .iter()
                            .any(|&nid| matches!(func.nodes[nid].op, Op::BoundsCheck { .. })))
            }
            Op::Div(..) | Op::Rem(..) => true,
            Op::Shl(_, rhs) | Op::Shr(_, rhs) | Op::Ushr(_, rhs) => rhs == target,
            Op::Alloc { len, .. } => len == target,
            _ => false,
        }
}

fn ring_op_tag(func: &Function, nid: NodeId) -> Option<(u8, ElemTy)> {
    let node = func.nodes.get(nid)?;
    if !is_scalar_ty(node.ty) {
        return None;
    }
    let tag = match &node.op {
        Op::Add(..) => 1,
        Op::Sub(..) => 2,
        Op::Mul(..) => 3,
        Op::BitAnd(..) => 4,
        Op::BitOr(..) => 5,
        Op::BitXor(..) => 6,
        Op::Min(..) => 7,
        Op::Max(..) => 8,
        Op::BitNot(..) => 9,
        Op::Neg(..) => 10,
        Op::Shl(_, sh) | Op::Shr(_, sh) | Op::Ushr(_, sh) => {
            let Op::ConstInt(c) = func.nodes.get(*sh)?.op else {
                return None;
            };
            if !is_imm32(c) {
                return None;
            }
            match node.op {
                Op::Shl(..) => 11,
                Op::Shr(..) => 12,
                _ => 13,
            }
        }
        Op::Load { .. } => 14,
        Op::ConstInt(c) if is_imm32(*c) => 15,
        Op::RegionArg { .. } | Op::Project { .. } => 16,
        _ => return None,
    };
    Some((tag, node.ty))
}

fn compute_ring_hashes(
    func: &Function,
    region: RegionId,
) -> (Vec<Option<(u64, u16)>>, BTreeSet<NodeId>) {
    let mut hashes: Vec<Option<(u64, u16)>> = vec![None; func.nodes.len()];
    let in_region: BTreeSet<NodeId> = func.regions[region].nodes.iter().copied().collect();
    let mut ops = Vec::new();
    for &nid in &func.regions[region].nodes {
        let Some((tag, ty)) = ring_op_tag(func, nid) else {
            continue;
        };
        if tag >= 14 {
            hashes[nid] = Some(((u64::from(tag) << 8) ^ (ty as u64), 0));
            continue;
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        let mut h = (u64::from(tag) << 16) ^ (ty as u64);
        let mut max_d = 0u16;
        let mut ok = true;
        for &op_id in &ops {
            if let Op::ConstInt(c) = func.nodes[op_id].op {
                ok &= is_imm32(c);
                h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7;
            } else if in_region.contains(&op_id) {
                if let Some((sub_h, d)) = hashes[op_id]
                    && func.nodes[op_id].ty == ty
                {
                    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ sub_h;
                    max_d = max_d.max(d);
                } else {
                    ok = false;
                }
            } else {
                let op_ty = func.nodes[op_id].ty;
                ok &= is_scalar_ty(op_ty) && op_ty == ty;
                h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
            }
            if !ok {
                break;
            }
        }
        if ok {
            hashes[nid] = Some((h, max_d + 1));
        }
    }
    (hashes, in_region)
}

fn collect_internal_cone(
    func: &Function,
    root: NodeId,
    in_region: &BTreeSet<NodeId>,
    out: &mut BTreeSet<NodeId>,
) {
    let mut stack = vec![root];
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if !in_region.contains(&nid) || !out.insert(nid) {
            continue;
        }
        if matches!(
            func.nodes[nid].op,
            Op::ConstInt(_) | Op::Load { .. } | Op::RegionArg { .. } | Op::Project { .. }
        ) {
            continue;
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            if in_region.contains(&op_id) && !matches!(func.nodes[op_id].op, Op::ConstInt(_)) {
                stack.push(op_id);
            }
        }
    }
}

fn has_cross_lane_violation(func: &Function, region: RegionId, cones: &[BTreeSet<NodeId>]) -> bool {
    let mut cone_of = BTreeMap::new();
    for (idx, cone) in cones.iter().enumerate() {
        for &nid in cone {
            if cone_of.insert(nid, idx).is_some() {
                return true;
            }
        }
    }
    let is_theta = matches!(func.regions[region].kind, RegionKind::ThetaBody { .. });
    let mut arg_owner: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut ops = Vec::new();
    for (idx, cone) in cones.iter().enumerate() {
        for &nid in cone {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if is_theta
                    && matches!(func.nodes[op_id].op, Op::RegionArg { region: r, .. } if r == region)
                {
                    if let Some(&prev) = arg_owner.get(&op_id)
                        && prev != idx
                    {
                        return true;
                    }
                    arg_owner.insert(op_id, idx);
                }
            }
        }
    }
    for &nid in &func.regions[region].nodes {
        if cone_of.contains_key(&nid) {
            continue;
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        let mut touched = BTreeSet::new();
        for &op_id in &ops {
            if let Some(&c) = cone_of.get(&op_id) {
                touched.insert(c);
            }
        }
        if touched.len() == 1 && !func.regions[region].results.contains(&nid) {
            let src_lane = *touched.iter().next().unwrap();
            for &other in &func.regions[region].nodes {
                ops.clear();
                func.nodes[other].op.operands(&mut ops);
                if ops.contains(&nid) && cone_of.get(&other).is_some_and(|&c| c != src_lane) {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) fn offload_nodes_in_region(
    func: &mut Function,
    region: RegionId,
    candidates: &[NodeId],
    protected_nodes: Option<&[bool]>,
    vec_limit: usize,
    max_offload: usize,
    min_span: usize,
) -> usize {
    let guards = guard_set(func, region);
    let mut cur_vecs = count_region_vecs(func, region);
    let mut offloaded = 0usize;
    let mut ops = Vec::new();
    let ordered: Vec<NodeId> = if min_span > 0 {
        let mut pos_of = BTreeMap::new();
        for &arg_id in &func.regions[region].arguments {
            pos_of.insert(arg_id, 0);
        }
        for (idx, &nid) in func.regions[region].nodes.iter().enumerate() {
            pos_of.insert(nid, idx + 1);
        }
        let mut last_use: BTreeMap<NodeId, usize> = BTreeMap::new();
        for (idx, &u) in func.regions[region].nodes.iter().enumerate() {
            let use_pos = idx + 1;
            ops.clear();
            func.nodes[u].op.operands(&mut ops);
            for &op_id in &ops {
                last_use
                    .entry(op_id)
                    .and_modify(|e| *e = (*e).max(use_pos))
                    .or_insert(use_pos);
            }
        }
        let mut ranked: Vec<(usize, NodeId)> = candidates
            .iter()
            .copied()
            .filter_map(|nid| {
                let def_i = *pos_of.get(&nid)?;
                let use_i = *last_use.get(&nid)?;
                let span = use_i.saturating_sub(def_i);
                (span > min_span).then_some((span, nid))
            })
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.into_iter().map(|(_, nid)| nid).collect()
    } else {
        candidates.to_vec()
    };
    let child_regions = reachable_regions_from(func, region);
    for nid in ordered {
        if cur_vecs >= vec_limit || offloaded >= max_offload {
            break;
        }
        let ty = func.nodes[nid].ty;
        if is_prot(protected_nodes, nid)
            || guards.contains(&nid)
            || !is_scalar_ty(ty)
            || matches!(ty, ElemTy::Bool)
            || node_reg_class(func, nid) == Some(RegClass::Vec)
            || matches!(
                func.nodes[nid].op,
                Op::ConstInt(_)
                    | Op::BufPtr(_)
                    | Op::SliceLen(_)
                    | Op::Broadcast { .. }
                    | Op::Gamma { .. }
                    | Op::Theta { .. }
                    | Op::HostEffect { .. }
            )
        {
            continue;
        }
        let mut bad_user = func.regions[region].results.contains(&nid);
        let mut gamma_users = Vec::new();
        let mut child_capture_regions = Vec::new();
        if !bad_user && child_regions.len() > 1 {
            for &cr in &child_regions[1..] {
                if matches!(func.regions[cr].kind, RegionKind::ThetaBody { .. }) {
                    for &u in &func.regions[cr].nodes {
                        ops.clear();
                        func.nodes[u].op.operands(&mut ops);
                        if ops.contains(&nid) {
                            bad_user = true;
                            break;
                        }
                    }
                    if bad_user || func.regions[cr].results.contains(&nid) {
                        bad_user = true;
                        break;
                    }
                    continue;
                }
                let mut used_in_cr = func.regions[cr].results.contains(&nid);
                if !used_in_cr {
                    for &u in &func.regions[cr].nodes {
                        ops.clear();
                        func.nodes[u].op.operands(&mut ops);
                        if ops.contains(&nid) {
                            used_in_cr = true;
                            break;
                        }
                    }
                }
                if used_in_cr {
                    child_capture_regions.push(cr);
                }
            }
        }
        if !bad_user
            && !child_capture_regions.is_empty()
            && !remap::can_remap_capture_in_subtree(
                func,
                &child_capture_regions,
                nid,
                protected_nodes,
            )
        {
            bad_user = true;
        }
        let mut users = Vec::new();
        if !bad_user {
            for &u in &func.regions[region].nodes {
                if u == nid {
                    continue;
                }
                ops.clear();
                func.nodes[u].op.operands(&mut ops);
                if !ops.contains(&nid) {
                    continue;
                }
                if is_prot(protected_nodes, u) || is_guarded_use(func, &guards, u, nid) {
                    bad_user = true;
                    break;
                }
                match &func.nodes[u].op {
                    Op::Gamma {
                        pred,
                        inputs,
                        branches,
                        ..
                    } if *pred != nid && !branches.is_empty() && branches.len() <= 4 => {
                        let mut ok = true;
                        for (slot, &in_id) in inputs.iter().enumerate() {
                            if in_id == nid {
                                for &br in branches {
                                    if let Some(&barg) = func.regions[br].arguments.get(slot)
                                        && !remap::can_unpack_in_region(
                                            func,
                                            br,
                                            barg,
                                            protected_nodes,
                                        )
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        if !ok {
                            bad_user = true;
                            break;
                        }
                        gamma_users.push(u);
                    }
                    Op::Gamma { .. }
                    | Op::Theta { .. }
                    | Op::Broadcast { .. }
                    | Op::Project { .. }
                    | Op::HostEffect { .. } => {
                        bad_user = true;
                        break;
                    }
                    _ => users.push(u),
                }
            }
        }
        if bad_user
            || (users.is_empty() && gamma_users.is_empty() && child_capture_regions.is_empty())
        {
            continue;
        }
        let mut b_ins = Vec::new();
        let b_id = mk_bcast_scalar(func, region, ty, nid, &mut b_ins);
        if func.regions[region].nodes.contains(&nid) {
            splice_nodes(&mut func.regions[region].nodes, nid, &b_ins, true);
        } else if let Some(&first_nid) = func.regions[region].nodes.first() {
            splice_nodes(&mut func.regions[region].nodes, first_nid, &b_ins, false);
        }
        for u in users {
            let mut inserted = Vec::new();
            let dec = emit_vec_unpack(func, region, b_id, ty, &mut inserted);
            splice_nodes(&mut func.regions[region].nodes, u, &inserted, false);
            remap_op_ids(&mut func.nodes[u].op, |id| if id == nid { dec } else { id });
        }
        for g_nid in gamma_users {
            if let Op::Gamma {
                pred,
                mut inputs,
                branches,
                output_tys,
            } = func.nodes[g_nid].op.clone()
            {
                let mut slots = Vec::new();
                for (slot, in_id) in inputs.iter_mut().enumerate() {
                    if *in_id == nid {
                        *in_id = b_id;
                        slots.push(slot);
                    }
                }
                func.nodes[g_nid].op = Op::Gamma {
                    pred,
                    inputs,
                    branches: branches.clone(),
                    output_tys,
                };
                for slot in slots {
                    for &br in &branches {
                        if let Some(&barg) = func.regions[br].arguments.get(slot) {
                            remap::unpack_vec_consumers(func, br, barg, ty, protected_nodes);
                        }
                    }
                }
            }
        }
        if !child_capture_regions.is_empty() {
            remap::remap_capture_in_subtree(
                func,
                &child_capture_regions,
                nid,
                b_id,
                ty,
                protected_nodes,
            );
        }
        cur_vecs += 1;
        offloaded += 1;
    }
    offloaded
}

/// Packs `4x32` (`U32|I32`) or `2x64` (`U64|I64`) isomorphic pure ring-op lanes
/// inside `region` into `xmm` banks (`Broadcast -> Vec -> Cast`) when `live_gpr > 14`.
pub fn pack_scalar_quads_to_vec(
    func: &mut Function,
    region: RegionId,
    live_gpr: usize,
) -> LanePackResult {
    if live_gpr <= X86_MAX_GPRS || region >= func.regions.len() {
        return LanePackResult::default();
    }
    let has_disallowed = func.regions[region].nodes.iter().any(|&nid| {
        matches!(
            func.nodes[nid].op,
            Op::HostEffect { .. }
                | Op::Div(..)
                | Op::Rem(..)
                | Op::BarrettDiv { .. }
                | Op::MersenneRem { .. }
        )
    });
    if has_disallowed {
        return LanePackResult::default();
    }
    let (hashes, in_region) = compute_ring_hashes(func, region);
    let mut groups: BTreeMap<(u16, u8, u64), Vec<NodeId>> = BTreeMap::new();
    for &nid in &func.regions[region].nodes {
        if !matches!(
            func.nodes[nid].op,
            Op::ConstInt(_) | Op::RegionArg { .. } | Op::Project { .. }
        ) && let Some((h, depth)) = hashes[nid]
            && depth >= 2
        {
            groups
                .entry((depth, func.nodes[nid].ty as u8, h))
                .or_default()
                .push(nid);
        }
    }

    let mut chosen = None;
    for (_, roots) in groups.into_iter().rev() {
        let ty = func.nodes[roots[0]].ty;
        let need = if matches!(ty, ElemTy::U32 | ElemTy::I32) {
            4
        } else {
            2
        };
        if roots.len() < need {
            continue;
        }
        let cand: Vec<NodeId> = roots.iter().rev().take(need).copied().collect();
        let mut cones = Vec::with_capacity(need);
        for &r in &cand {
            let mut cone = BTreeSet::new();
            collect_internal_cone(func, r, &in_region, &mut cone);
            cones.push(cone);
        }
        if !has_cross_lane_violation(func, region, &cones) {
            chosen = Some((ty, need, cand, cones));
            break;
        }
    }
    let Some((ty, lanes, roots, cones)) = chosen else {
        return LanePackResult::default();
    };
    let snapshot = func.clone();
    let pack_nodes: Vec<NodeId> = cones.into_iter().flatten().collect();
    let offloaded = offload_nodes_in_region(
        func,
        region,
        &pack_nodes,
        None,
        XMM_SAFE_LIMIT,
        usize::MAX,
        0,
    );
    if offloaded == 0 || func.validate().is_err() {
        *func = snapshot;
        return LanePackResult::default();
    }
    let kind = if lanes == 4 {
        QuadPackKind::Simd4x32 { lanes: 4 }
    } else {
        QuadPackKind::VecBankQuad { lanes: lanes as u8 }
    };
    LanePackResult {
        changed: true,
        packed_quads: 1,
        offloaded_scalars: offloaded,
        plan: Some(QuadLanePlan {
            kind,
            region,
            roots,
            lanes,
            elem_ty: ty,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ValueDomain;

    fn build_4x_u32_clique(with_div: bool, cross_lane: bool, mixed_ty: bool) -> Function {
        let mut f = Function::new("quad_test");
        f.return_tys = vec![ElemTy::U32];
        let p = f.add_param("p", ElemTy::U32, ValueDomain::top());
        let r = f.root_region;
        let mut roots = Vec::new();
        let mut first_a = None;
        for lane in 0..4i64 {
            let ty = if mixed_ty && lane == 3 {
                ElemTy::U64
            } else {
                ElemTy::U32
            };
            let base = if mixed_ty && lane == 3 {
                mk_cast(&mut f, r, ElemTy::U64, p)
            } else {
                p
            };
            let k1 = f.push_node(r, ty, Op::ConstInt(11 + lane * 3));
            let k2 = f.push_node(r, ty, Op::ConstInt(23 + lane * 5));
            let k3 = f.push_node(r, ty, Op::ConstInt(37 + lane * 7));
            let a = f.push_node(r, ty, Op::Add(base, k1));
            if first_a.is_none() {
                first_a = Some(a);
            }
            let b_in = if cross_lane && lane == 1 {
                first_a.unwrap()
            } else {
                a
            };
            let b = f.push_node(r, ty, Op::Mul(b_in, k2));
            let c = if with_div && lane == 0 {
                f.push_node(r, ty, Op::Div(b, k3))
            } else {
                f.push_node(r, ty, Op::BitXor(b, k3))
            };
            roots.push(c);
        }
        let mut acc = roots[0];
        for (i, &rt) in roots.iter().enumerate().skip(1) {
            let rhs = if mixed_ty && i == 3 {
                mk_cast(&mut f, r, ElemTy::U32, rt)
            } else {
                rt
            };
            acc = f.push_node(r, ElemTy::U32, Op::Add(acc, rhs));
        }
        f.set_results(r, vec![acc]);
        f
    }

    #[test]
    fn unit_pack_4x_u32_positive_and_counterfactuals() {
        let mut pos = build_4x_u32_clique(false, false, false);
        let pos_root = pos.root_region;
        let res = pack_scalar_quads_to_vec(&mut pos, pos_root, 16);
        assert!(res.changed && res.plan.is_some() && pos.validate().is_ok());

        for (name, mut f) in [
            ("div", build_4x_u32_clique(true, false, false)),
            ("cross_lane", build_4x_u32_clique(false, true, false)),
            ("mixed_ty", build_4x_u32_clique(false, false, true)),
        ] {
            let f_root = f.root_region;
            let r_neg = pack_scalar_quads_to_vec(&mut f, f_root, 16);
            assert!(
                !r_neg.changed && r_neg.plan.is_none(),
                "counterfactual {name} must return changed == false"
            );
        }
    }
}
