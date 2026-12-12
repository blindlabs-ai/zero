//! Structural 1D and 0D 16-entry nibble LUT detectors shared across `opt` and `asm`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::const_eval::{const_i64, is_pure_passthrough, unwrap_idx_and_cast};
use super::consts::{MONOID_VEC_WIDTH_16, MONOID_VEC_WIDTH_32};
use super::helpers::{build_slice_args, certify_bounds_with_dbm};
use super::types::{
    BodyInventory, BoundsOracle, CanonMonoidPlan, IvSpec, MonoidEpilogueOp, MonoidVecKind,
    ThetaLoc, ZeroDLut8Plan,
};

#[derive(Clone, Copy)]
enum NibbleSrc {
    Loop { tb_i: NodeId, stride: u8 },
    FixedLane { in_buf: u8, lane: i64 },
}

/// Classifies a 1D `Theta` nibble-LUT map (`u8` -> `u16` ASCII hex or LUT16 store).
pub fn classify_lut16_map(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
) -> Option<CanonMonoidPlan> {
    if inv.loads.is_empty() || inv.stores.is_empty() {
        return None;
    }
    let mut out_buf: Option<u8> = None;
    let mut in_buf: Option<u8> = None;
    for &(sb, s_idx, s_val) in &inv.stores {
        if out_buf.is_some_and(|p| p != sb) {
            return None;
        }
        out_buf = Some(sb);
        if !matches_iv_plus_lane(func, s_idx, iv.tb_i, iv.iv_stride)
            || !is_nibble_lut_dag(
                func,
                Some(loc.theta_body),
                s_val,
                NibbleSrc::Loop {
                    tb_i: iv.tb_i,
                    stride: iv.iv_stride,
                },
            )
        {
            return None;
        }
    }
    for &(lb, l_idx) in &inv.loads {
        let decl = func.bufs.get(usize::from(lb))?;
        if matches!(decl.access, BufAccess::LookupTable(16)) {
            continue;
        }
        if in_buf.is_some_and(|p| p != lb) || !matches!(decl.elem_ty, ElemTy::U8 | ElemTy::I8) {
            return None;
        }
        in_buf = Some(lb);
        if !matches_iv_plus_lane(func, l_idx, iv.tb_i, iv.iv_stride) {
            return None;
        }
    }
    let in_b = in_buf?;
    let out_b = out_buf?;
    let out_ty = func.bufs.get(usize::from(out_b))?.elem_ty;
    if out_ty != ElemTy::U16 {
        return None;
    }
    let slice_args = build_slice_args(func, &inv.loads, &inv.stores)?;
    if !certify_bounds_with_dbm(
        func,
        oracle,
        iv.tb_i,
        &iv.bound_nodes,
        &[in_b, out_b],
        iv.iv_stride,
    ) {
        return None;
    }
    let vec_width_bytes = if iv.iv_stride == 8 && out_ty.bytes() == 2 {
        MONOID_VEC_WIDTH_16
    } else {
        MONOID_VEC_WIDTH_32
    };
    Some(CanonMonoidPlan {
        kind: MonoidVecKind::Lut16Map {
            in_elem_bits: 8,
            out_elem_bits: out_ty.bits(),
        },
        loc: loc.clone(),
        theta_body: loc.theta_body,
        vec_width_bytes,
        branchless_inner: true,
        iv_slot: iv.iv_slot,
        tb_i: iv.tb_i,
        init_iv: iv.init_val,
        iv_stride: iv.iv_stride,
        signed_cmp: iv.signed_cmp,
        bound_nodes: iv.bound_nodes.clone(),
        dbm_bound_certified: true,
        slice_args,
        acc_slot: None,
        init_acc: None,
        init_acc_const: None,
        target_node: None,
        mask_node: None,
        early_flag: None,
        epilogue_op: MonoidEpilogueOp::None,
    })
}

fn matches_iv_plus_lane(func: &Function, idx: NodeId, tb_i: NodeId, stride: u8) -> bool {
    let core = unwrap_idx_and_cast(func, idx);
    if core == tb_i {
        return true;
    }
    if stride > 1
        && let Op::Add(a, b) = func.nodes[core].op
    {
        return (a == tb_i && const_i64(func, b).is_some_and(|c| c >= 0 && c < i64::from(stride)))
            || (b == tb_i && const_i64(func, a).is_some_and(|c| c >= 0 && c < i64::from(stride)));
    }
    false
}

fn is_nibble_lut_dag(
    func: &Function,
    body_filter: Option<RegionId>,
    root: NodeId,
    src: NibbleSrc,
) -> bool {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    let mut allowed_regions = BTreeSet::new();
    if let Some(body) = body_filter {
        allowed_regions.insert(body);
    }
    let mut saw_load = matches!(src, NibbleSrc::Loop { .. });
    let mut saw_sh4 = false;
    let mut saw_m15 = false;
    let mut saw_ascii = false;
    let mut saw_lut16 = false;
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let node = &func.nodes[nid];
        if body_filter.is_some()
            && !allowed_regions.contains(&node.region)
            && !matches!(node.op, Op::ConstInt(_) | Op::Cast { .. })
        {
            continue;
        }
        match &node.op {
            Op::ConstInt(48) | Op::ConstInt(87) => saw_ascii = true,
            Op::ConstInt(_) => {}
            Op::RegionArg { region, index } => {
                if let RegionKind::GammaBranch { gamma_node, .. } = func.regions[*region].kind
                    && let Op::Gamma { inputs, .. } = &func.nodes[gamma_node].op
                    && let Some(&inp) = inputs.get(*index)
                {
                    stack.push(inp);
                }
            }
            Op::Load { buf, idx, .. } => {
                let is_lut16 = func
                    .bufs
                    .get(usize::from(*buf))
                    .is_some_and(|d| matches!(d.access, BufAccess::LookupTable(16)));
                match src {
                    NibbleSrc::Loop { tb_i, stride } => {
                        if is_lut16 {
                            saw_lut16 = true;
                            stack.push(*idx);
                        } else if !matches_iv_plus_lane(func, *idx, tb_i, stride) {
                            return false;
                        }
                    }
                    NibbleSrc::FixedLane { in_buf, lane } => {
                        if *buf != in_buf
                            || const_i64(func, unwrap_idx_and_cast(func, *idx)) != Some(lane)
                        {
                            return false;
                        }
                        saw_load = true;
                    }
                }
            }
            Op::Select { cond, t_val, f_val } => {
                stack.push(*cond);
                stack.push(*t_val);
                stack.push(*f_val);
            }
            Op::Project { owner, index } => {
                let Op::Gamma { pred, branches, .. } = &func.nodes[*owner].op else {
                    return false;
                };
                if branches.len() != 2 {
                    return false;
                }
                stack.push(*pred);
                for &br in branches {
                    allowed_regions.insert(br);
                    if let Some(&res) = func.regions[br].results.get(*index) {
                        stack.push(res);
                    }
                }
            }
            Op::Ushr(a, b) | Op::Shr(a, b) | Op::Shl(a, b) => {
                if const_i64(func, *b) == Some(4) {
                    saw_sh4 = true;
                }
                stack.push(*a);
            }
            Op::BitAnd(a, b) => {
                if const_i64(func, *b) == Some(15) || const_i64(func, *a) == Some(15) {
                    saw_m15 = true;
                }
                stack.push(*a);
                stack.push(*b);
            }
            Op::Add(a, b) | Op::BitOr(a, b) | Op::Cmp(_, a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            Op::Cast { val, .. } => stack.push(*val),
            _ => return false,
        }
    }
    saw_load && ((saw_ascii && saw_sh4 && saw_m15) || (saw_lut16 && (saw_m15 || saw_sh4)))
}

/// Detects an unrolled 0D 8-byte nibble-to-hex LUT kernel in `func`.
pub fn detect_0d_lut8(func: &Function) -> Option<ZeroDLut8Plan> {
    if !func.return_tys.is_empty() || func.bufs.len() != 2 {
        return None;
    }
    let root = &func.regions[func.root_region];
    let mut stores: BTreeMap<i64, (u8, NodeId)> = BTreeMap::new();
    for &nid in &root.nodes {
        match &func.nodes[nid].op {
            Op::Theta { .. }
            | Op::Div(..)
            | Op::Rem(..)
            | Op::HostEffect { .. }
            | Op::Alloc { .. }
            | Op::Free { .. } => return None,
            Op::Gamma { branches, .. } => {
                if branches.len() != 2
                    || !branches
                        .iter()
                        .all(|&b| is_pure_passthrough(func, &func.regions[b]))
                {
                    return None;
                }
            }
            Op::Store { buf, idx, val, .. } => {
                let lane = const_i64(func, unwrap_idx_and_cast(func, *idx))?;
                if !(0..8).contains(&lane) || stores.insert(lane, (*buf, *val)).is_some() {
                    return None;
                }
            }
            _ => {}
        }
    }
    if stores.len() != 8 {
        return None;
    }
    let out_buf = stores[&0].0;
    if !stores.values().all(|&(b, _)| b == out_buf) {
        return None;
    }
    let out_decl = func.bufs.get(usize::from(out_buf))?;
    if out_decl.elem_ty != ElemTy::U16 || out_decl.known_len().is_some_and(|l| l < 8) {
        return None;
    }
    let in_buf = if out_buf == 0 { 1 } else { 0 };
    let in_decl = func.bufs.get(usize::from(in_buf))?;
    if !matches!(in_decl.elem_ty, ElemTy::U8 | ElemTy::I8)
        || in_decl.known_len().is_some_and(|l| l < 8)
    {
        return None;
    }
    for (&lane, &(_, val)) in &stores {
        if !is_nibble_lut_dag(func, None, val, NibbleSrc::FixedLane { in_buf, lane }) {
            return None;
        }
    }
    Some(ZeroDLut8Plan { in_buf, out_buf })
}
