// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Recognizer for branchless rank-d RVSDG kernels and width-polymorphic
//! equality-scan loops (`u16x16`, `u32x8`, `u64x4`) for `SoaBTree` leaves.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::width::NdWidthPlan;

/// Supported width-polymorphic equality-scan shapes over 256-bit vector leaves.
///
/// Canonical source pattern:
/// `for i in 0..W { mask |= ((keys[i] == target) as u32) << i; }`
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EqScanWidth {
    /// 16 x `u16` (`vpcmpeqw` + `vpmovmskb`, 2 bytes per lane, mask bits `2*i`).
    U16x16,
    /// 8 x `u32` (`vpcmpeqd` + `vpmovmskb`, 4 bytes per lane, mask bits `4*i`).
    U32x8,
    /// 4 x `u64` (`vpcmpeqq` + `vpmovmskb`, 8 bytes per lane, mask bits `8*i`).
    U64x4,
}

impl EqScanWidth {
    /// Element count `W` in `{16, 8, 4}`.
    #[must_use]
    pub const fn lanes(self) -> usize {
        match self {
            Self::U16x16 => 16,
            Self::U32x8 => 8,
            Self::U64x4 => 4,
        }
    }

    /// Element bit width in `{16, 32, 64}`.
    #[must_use]
    pub const fn elem_bits(self) -> u32 {
        match self {
            Self::U16x16 => 16,
            Self::U32x8 => 32,
            Self::U64x4 => 64,
        }
    }

    /// Byte stride between consecutive lane masks inside a `vpmovmskb` 32-bit result.
    #[must_use]
    pub const fn byte_stride(self) -> u32 {
        match self {
            Self::U16x16 => 2,
            Self::U32x8 => 4,
            Self::U64x4 => 8,
        }
    }

    /// Exact `pext` collapse mask selecting one canonical bit per lane from `vpmovmskb`.
    #[must_use]
    pub const fn pext_lane_mask(self) -> u32 {
        match self {
            Self::U16x16 => 0x5555_5555,
            Self::U32x8 => 0x1111_1111,
            Self::U64x4 => 0x0101_0101,
        }
    }

    /// Output bitmask spanning all `W` lanes.
    #[must_use]
    pub const fn output_mask(self) -> u32 {
        match self {
            Self::U16x16 => 0x0000_FFFF,
            Self::U32x8 => 0x0000_00FF,
            Self::U64x4 => 0x0000_000F,
        }
    }

    /// Number of 128-bit vector chunks needed to cover 256 bits (`2`).
    #[must_use]
    pub const fn chunks_128(self) -> usize {
        2
    }

    /// Matching `ElemTy` for unsigned/signed elements of this width.
    #[must_use]
    pub const fn from_elem_and_lanes(ty: ElemTy, lanes: usize) -> Option<Self> {
        match (ty, lanes) {
            (ElemTy::U16 | ElemTy::I16, 16) => Some(Self::U16x16),
            (ElemTy::U32 | ElemTy::I32, 8) => Some(Self::U32x8),
            (ElemTy::U64 | ElemTy::I64, 4) => Some(Self::U64x4),
            _ => None,
        }
    }

    /// Canonical Zen 2 pext-free AVX2 mnemonic sequence for this equality scan.
    #[must_use]
    pub const fn avx2_mnemonics(self) -> (&'static str, &'static str) {
        match self {
            Self::U16x16 => ("vpcmpeqw", "vpacksswb+vpermq+vpmovmskb"),
            Self::U32x8 => ("vpcmpeqd", "vmovmskps"),
            Self::U64x4 => ("vpcmpeqq", "vmovmskpd"),
        }
    }

    /// Canonical ARM64 NEON compare mnemonic for this equality scan.
    #[must_use]
    pub const fn neon_mnemonic(self) -> &'static str {
        match self {
            Self::U16x16 => "cmeq.8h",
            Self::U32x8 => "cmeq.4s",
            Self::U64x4 => "cmeq.2d",
        }
    }

    /// Canonical Wasm32 SIMD128 compare+bitmask mnemonics for this equality scan.
    #[must_use]
    pub const fn wasm_mnemonics(self) -> (&'static str, &'static str) {
        match self {
            Self::U16x16 => ("i16x8.eq", "i16x8.bitmask"),
            Self::U32x8 => ("i32x4.eq", "i32x4.bitmask"),
            Self::U64x4 => ("i64x2.eq", "i64x2.bitmask"),
        }
    }
}

/// Branchless rank-d kernel families recognized inside RVSDG functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NdKernelKind {
    /// Branchless `Select(cond != 0, t_val, f_val)`.
    BranchlessSelect,
    /// Modular addition `add_mod_q0`: `(a + b) - ((a + b >= q0) ? q0 : 0)`.
    AddModQ0,
    /// Shoup modular multiply `ShoupMulMod(q0)`.
    ShoupMulMod,
    /// Cooley-Tukey negacyclic NTT butterfly `(u + v_mod, u - v_mod)`.
    NttButterflyCt,
    /// Gentleman-Sande negacyclic NTT butterfly `(u + v, (u - v) * w mod q0)`.
    NttButterflyGs,
    /// `DirectFlatGroup` branchless filter-aggregation (`acc + Select(pred, val, 0)`).
    DirectFlatGroup,
    /// `VacuumMode2Fractal` dyadic merge (`(a + b) >> 1` or carryless/halved pair).
    VacuumMode2Fractal,
    /// Width-polymorphic `SoaBTree` equality-scan (`u16x16`, `u32x8`, `u64x4`).
    EqScan(EqScanWidth),
}

/// Recognized equality-scan match in an RVSDG function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EqScanMatch {
    pub width: EqScanWidth,
    pub region: RegionId,
    pub root_node: NodeId,
    pub target_node: NodeId,
    pub key_nodes: Vec<NodeId>,
    pub from_theta: bool,
}

/// Recognized Nd kernel match in an RVSDG function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NdKernelMatch {
    pub kind: NdKernelKind,
    pub region: RegionId,
    pub root_node: NodeId,
    pub effective_width: usize,
}

/// Summary report returned by [`lift_nd_kernels_and_eq_scan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NdLiftReport {
    pub enabled: bool,
    pub lifted_count: usize,
    pub width_plan: NdWidthPlan,
    pub kernels: Vec<NdKernelMatch>,
    pub eq_scans: Vec<EqScanMatch>,
    pub rsp_mem: usize,
}

fn unwrap_cast(func: &Function, mut nid: NodeId) -> NodeId {
    for _ in 0..4 {
        match func.nodes.get(nid).map(|n| &n.op) {
            Some(Op::Cast { val, .. }) => nid = *val,
            _ => break,
        }
    }
    nid
}

fn const_i64(func: &Function, nid: NodeId) -> Option<i64> {
    match func.nodes.get(unwrap_cast(func, nid)).map(|n| &n.op) {
        Some(Op::ConstInt(v)) => Some(*v),
        _ => None,
    }
}

fn is_zero_node(func: &Function, nid: NodeId) -> bool {
    const_i64(func, nid) == Some(0)
}

/// Match `((key == target) as u32) << lane_idx` (or unshifted lane 0).
fn match_eq_lane_term(func: &Function, nid: NodeId) -> Option<(NodeId, NodeId, Option<usize>)> {
    let base = unwrap_cast(func, nid);
    match func.nodes.get(base)?.op {
        Op::Shl(lhs, rhs) => {
            let shift = const_i64(func, rhs)?;
            if shift < 0 || shift >= 16 {
                return None;
            }
            let inner = unwrap_cast(func, lhs);
            if let Op::Cmp(CmpKind::Eq, a, b) = func.nodes.get(inner)?.op {
                Some((a, b, Some(shift as usize)))
            } else {
                None
            }
        }
        Op::Cmp(CmpKind::Eq, a, b) => Some((a, b, Some(0))),
        _ => None,
    }
}

fn flatten_bitor_terms(func: &Function, nid: NodeId, out: &mut Vec<NodeId>, depth: usize) {
    if depth == 0 {
        out.push(nid);
        return;
    }
    if let Some(Op::BitOr(a, b)) = func.nodes.get(nid).map(|n| &n.op) {
        flatten_bitor_terms(func, *a, out, depth - 1);
        flatten_bitor_terms(func, *b, out, depth - 1);
    } else if !is_zero_node(func, nid) {
        out.push(nid);
    }
}

fn detect_unrolled_eq_scan(func: &Function, region: RegionId) -> Option<EqScanMatch> {
    let mut best: Option<EqScanMatch> = None;
    for &nid in &func.regions[region].nodes {
        if !matches!(func.nodes[nid].op, Op::BitOr(..)) {
            continue;
        }
        let mut terms = Vec::new();
        flatten_bitor_terms(func, nid, &mut terms, 32);
        if terms.len() != 4 && terms.len() != 8 && terms.len() != 16 {
            continue;
        }
        let mut lane_pairs: BTreeMap<usize, (NodeId, NodeId)> = BTreeMap::new();
        let mut target_counts: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut all_ok = true;
        for t in terms {
            let Some((a, b, Some(lane))) = match_eq_lane_term(func, t) else {
                all_ok = false;
                break;
            };
            if lane_pairs.insert(lane, (a, b)).is_some() {
                all_ok = false;
                break;
            }
            *target_counts.entry(a).or_insert(0) += 1;
            *target_counts.entry(b).or_insert(0) += 1;
        }
        if !all_ok {
            continue;
        }
        let n_lanes = lane_pairs.len();
        if !(0..n_lanes).all(|i| lane_pairs.contains_key(&i)) {
            continue;
        }
        let Some((&target_node, &cnt)) = target_counts.iter().max_by_key(|&(_, c)| *c) else {
            continue;
        };
        if cnt != n_lanes {
            continue;
        }
        let mut key_nodes = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            let (a, b) = lane_pairs[&i];
            key_nodes.push(if a == target_node { b } else { a });
        }
        let elem_ty = func.nodes[target_node].ty;
        let Some(width) = EqScanWidth::from_elem_and_lanes(elem_ty, n_lanes) else {
            continue;
        };
        if best.as_ref().is_none_or(|b| n_lanes > b.width.lanes()) {
            best = Some(EqScanMatch {
                width,
                region,
                root_node: nid,
                target_node,
                key_nodes,
                from_theta: false,
            });
        }
    }
    best
}

fn detect_theta_eq_scan(func: &Function, region: RegionId) -> Option<EqScanMatch> {
    let RegionKind::ThetaBody { theta_node } = func.regions[region].kind else {
        return None;
    };
    let Op::Theta { inputs, .. } = &func.nodes[theta_node].op else {
        return None;
    };
    let body = &func.regions[region];
    // Find `continue_pred = Cmp(Lt|Ult, next_idx, ConstInt(W))`.
    let pred_id = *body.results.first()?;
    let (bound, idx_arg) = match func.nodes.get(pred_id)?.op {
        Op::Cmp(CmpKind::Lt | CmpKind::Ult, next_idx, lim) => {
            let w = const_i64(func, lim)?;
            let arg = match func.nodes.get(next_idx)?.op {
                Op::Add(a, b) if const_i64(func, b) == Some(1) => a,
                Op::Add(a, b) if const_i64(func, a) == Some(1) => b,
                _ => return None,
            };
            (w as usize, arg)
        }
        _ => return None,
    };
    if !matches!(bound, 4 | 8 | 16) {
        return None;
    }
    let idx_slot = body.arguments.iter().position(|&a| a == idx_arg)?;
    if const_i64(func, *inputs.get(idx_slot)?) != Some(0) {
        return None;
    }
    // Look for `mask_next = BitOr(mask_arg, Shl(Cast(Cmp(Eq, key, target)), idx_arg))`.
    for (res_pos, &res_id) in body.results.iter().enumerate().skip(1) {
        let Op::BitOr(lhs, rhs) = func.nodes.get(res_id)?.op else {
            continue;
        };
        let mask_slot = res_pos - 1;
        let mask_arg = *body.arguments.get(mask_slot)?;
        let term = if lhs == mask_arg {
            rhs
        } else if rhs == mask_arg {
            lhs
        } else {
            continue;
        };
        let term_base = unwrap_cast(func, term);
        let Op::Shl(val, sh) = func.nodes.get(term_base)?.op else {
            continue;
        };
        if unwrap_cast(func, sh) != idx_arg {
            continue;
        }
        let cmp_id = unwrap_cast(func, val);
        let Op::Cmp(CmpKind::Eq, a, b) = func.nodes.get(cmp_id)?.op else {
            continue;
        };
        let (key_node, target_node) = if matches!(func.nodes[a].op, Op::Load { .. }) {
            (a, b)
        } else if matches!(func.nodes[b].op, Op::Load { .. }) {
            (b, a)
        } else {
            continue;
        };
        let Some(width) = EqScanWidth::from_elem_and_lanes(func.nodes[key_node].ty, bound) else {
            continue;
        };
        return Some(EqScanMatch {
            width,
            region,
            root_node: res_id,
            target_node,
            key_nodes: vec![key_node],
            from_theta: true,
        });
    }
    None
}

/// Detect all width-polymorphic equality-scan patterns (`u16x16`, `u32x8`, `u64x4`).
#[must_use]
pub fn detect_eq_scan(func: &Function) -> Vec<EqScanMatch> {
    let mut out = Vec::new();
    for rid in 0..func.regions.len() {
        if let Some(m) = detect_unrolled_eq_scan(func, rid) {
            out.push(m);
        }
        if let Some(m) = detect_theta_eq_scan(func, rid) {
            out.push(m);
        }
    }
    out
}

fn is_add_mod_q0(func: &Function, nid: NodeId) -> Option<(NodeId, NodeId)> {
    // Pattern 1: Select(Cmp(Uge|Ge, sum, q0), Sub(sum, q0), sum)
    // Pattern 2: Sub(sum, Select(Cmp(Uge|Ge, sum, q0), q0, 0))
    match func.nodes.get(nid)?.op {
        Op::Select { cond, t_val, f_val } => {
            if let Op::Cmp(CmpKind::Uge | CmpKind::Ge | CmpKind::Ugt, lhs, q0) =
                func.nodes.get(cond)?.op
                && lhs == f_val
                && let Op::Sub(sa, sb) = func.nodes.get(t_val)?.op
                && sa == f_val
                && sb == q0
                && matches!(func.nodes.get(f_val)?.op, Op::Add(..))
            {
                return Some((f_val, q0));
            }
            None
        }
        Op::Sub(sum, adj) => {
            if matches!(func.nodes.get(sum)?.op, Op::Add(..))
                && let Op::Select { t_val, f_val, .. } = func.nodes.get(adj)?.op
                && is_zero_node(func, f_val)
            {
                return Some((sum, t_val));
            }
            None
        }
        _ => None,
    }
}

fn is_sub_mod_q0(func: &Function, nid: NodeId) -> Option<(NodeId, NodeId)> {
    // Select(Cmp(Ult|Lt, a, b), Add(Sub(a, b), q0), Sub(a, b)) or Add(diff, Select(_, q0, 0))
    match func.nodes.get(nid)?.op {
        Op::Select { cond, t_val, f_val } => {
            if let Op::Cmp(CmpKind::Ult | CmpKind::Lt, _, _) = func.nodes.get(cond)?.op
                && matches!(func.nodes.get(f_val)?.op, Op::Sub(..))
                && let Op::Add(aa, ab) = func.nodes.get(t_val)?.op
            {
                if aa == f_val {
                    return Some((f_val, ab));
                }
                if ab == f_val {
                    return Some((f_val, aa));
                }
            }
            None
        }
        Op::Add(diff, adj) => {
            if matches!(func.nodes.get(diff)?.op, Op::Sub(..))
                && let Op::Select { t_val, f_val, .. } = func.nodes.get(adj)?.op
                && is_zero_node(func, f_val)
            {
                return Some((diff, t_val));
            }
            None
        }
        _ => None,
    }
}

fn is_shoup_mul_mod(func: &Function, nid: NodeId) -> Option<NodeId> {
    // r = a*b - ((a*b_shoup) >> shift) * q0; cond-sub q0
    let candidate = match func.nodes.get(nid)?.op {
        Op::Select { f_val, .. } => f_val,
        Op::Sub(lhs, _) => lhs,
        _ => return None,
    };
    let (prod_ab, prod_tq) = match func.nodes.get(candidate)?.op {
        Op::Sub(a, b) => (a, b),
        _ => match func.nodes.get(nid)?.op {
            Op::Sub(a, b) => (a, b),
            _ => return None,
        },
    };
    let is_mul_ab = matches!(func.nodes.get(prod_ab)?.op, Op::Mul(..));
    let tq_q = match func.nodes.get(prod_tq)?.op {
        Op::Mul(t, q) => {
            let t_shift = matches!(func.nodes.get(t)?.op, Op::Ushr(..) | Op::Shr(..));
            let q_shift = matches!(func.nodes.get(q)?.op, Op::Ushr(..) | Op::Shr(..));
            if t_shift {
                Some(q)
            } else if q_shift {
                Some(t)
            } else {
                None
            }
        }
        _ => None,
    };
    if is_mul_ab { tq_q } else { None }
}

fn is_direct_flat_group(func: &Function, nid: NodeId) -> bool {
    let Some(Op::Add(a, b)) = func.nodes.get(nid).map(|n| &n.op) else {
        return false;
    };
    let is_masked = |x: NodeId| {
        matches!(
            func.nodes.get(x).map(|n| &n.op),
            Some(Op::Select { f_val, .. }) if is_zero_node(func, *f_val)
        )
    };
    is_masked(*a) || is_masked(*b)
}

fn is_vacuum_mode2_fractal(func: &Function, nid: NodeId) -> bool {
    match func.nodes.get(nid).map(|n| &n.op) {
        Some(Op::Ushr(sum, sh)) | Some(Op::Shr(sum, sh)) => {
            const_i64(func, *sh) == Some(1)
                && matches!(func.nodes.get(*sum).map(|n| &n.op), Some(Op::Add(..)))
        }
        Some(Op::Add(x, sh)) => {
            matches!(func.nodes.get(*x).map(|n| &n.op), Some(Op::BitXor(..)))
                && matches!(
                    func.nodes.get(*sh).map(|n| &n.op),
                    Some(Op::Shl(and_n, c)) if const_i64(func, *c) == Some(1)
                        && matches!(func.nodes.get(*and_n).map(|n| &n.op), Some(Op::BitAnd(..)))
                )
        }
        _ => false,
    }
}

/// Detect all branchless rank-d Nd kernels (including equality scans) inside `func`.
#[must_use]
pub fn detect_nd_kernels(func: &Function, width_plan: &NdWidthPlan) -> Vec<NdKernelMatch> {
    let mut matches = Vec::new();
    let eff_w = if width_plan.feasible && width_plan.width > 0 {
        width_plan.width
    } else {
        1
    };
    let eq_scans = detect_eq_scan(func);
    let mut eq_roots: BTreeSet<NodeId> = BTreeSet::new();
    for m in &eq_scans {
        eq_roots.insert(m.root_node);
        matches.push(NdKernelMatch {
            kind: NdKernelKind::EqScan(m.width),
            region: m.region,
            root_node: m.root_node,
            effective_width: m.width.lanes().min(width_plan.vec_budget.max(1) * 4),
        });
    }
    for rid in 0..func.regions.len() {
        let mut add_mod_nodes = Vec::new();
        let mut sub_mod_nodes = Vec::new();
        let mut shoup_nodes = Vec::new();
        for &nid in &func.regions[rid].nodes {
            if eq_roots.contains(&nid) {
                continue;
            }
            if is_shoup_mul_mod(func, nid).is_some() {
                shoup_nodes.push(nid);
                matches.push(NdKernelMatch {
                    kind: NdKernelKind::ShoupMulMod,
                    region: rid,
                    root_node: nid,
                    effective_width: eff_w,
                });
                continue;
            }
            if is_add_mod_q0(func, nid).is_some() {
                add_mod_nodes.push(nid);
                matches.push(NdKernelMatch {
                    kind: NdKernelKind::AddModQ0,
                    region: rid,
                    root_node: nid,
                    effective_width: eff_w,
                });
                continue;
            }
            if is_sub_mod_q0(func, nid).is_some() {
                sub_mod_nodes.push(nid);
                continue;
            }
            if is_direct_flat_group(func, nid) {
                matches.push(NdKernelMatch {
                    kind: NdKernelKind::DirectFlatGroup,
                    region: rid,
                    root_node: nid,
                    effective_width: eff_w,
                });
                continue;
            }
            if is_vacuum_mode2_fractal(func, nid) {
                matches.push(NdKernelMatch {
                    kind: NdKernelKind::VacuumMode2Fractal,
                    region: rid,
                    root_node: nid,
                    effective_width: eff_w,
                });
                continue;
            }
            if matches!(func.nodes[nid].op, Op::Select { .. }) {
                matches.push(NdKernelMatch {
                    kind: NdKernelKind::BranchlessSelect,
                    region: rid,
                    root_node: nid,
                    effective_width: eff_w,
                });
            }
        }
        // Distinguish CT vs GS butterfly pairs inside the same region.
        if !add_mod_nodes.is_empty() && !sub_mod_nodes.is_empty() && !shoup_nodes.is_empty() {
            let mut shoup_feeds_add = false;
            for &am in &add_mod_nodes {
                let Some((sum_node, _)) = is_add_mod_q0(func, am) else {
                    continue;
                };
                if let Op::Add(a, b) = func.nodes[sum_node].op
                    && (shoup_nodes.contains(&a) || shoup_nodes.contains(&b))
                {
                    shoup_feeds_add = true;
                    break;
                }
            }
            let (kind, root_node) = if shoup_feeds_add {
                (NdKernelKind::NttButterflyCt, add_mod_nodes[0])
            } else {
                (NdKernelKind::NttButterflyGs, shoup_nodes[0])
            };
            matches.push(NdKernelMatch {
                kind,
                region: rid,
                root_node,
                effective_width: eff_w,
            });
        }
    }
    matches
}

/// Run recognition and lift planning under explicit `enable_nd_lift` toggle.
#[must_use]
pub fn lift_nd_kernels_and_eq_scan(
    func: &Function,
    enable_nd_lift: bool,
    width_plan: &NdWidthPlan,
) -> NdLiftReport {
    if !enable_nd_lift || !width_plan.feasible || width_plan.rsp_mem != 0 {
        return NdLiftReport {
            enabled: enable_nd_lift,
            lifted_count: 0,
            width_plan: *width_plan,
            kernels: Vec::new(),
            eq_scans: Vec::new(),
            rsp_mem: width_plan.rsp_mem,
        };
    }
    let eq_scans = detect_eq_scan(func);
    let kernels = detect_nd_kernels(func, width_plan);
    NdLiftReport {
        enabled: true,
        lifted_count: kernels.len(),
        width_plan: *width_plan,
        kernels,
        eq_scans,
        rsp_mem: 0,
    }
}
