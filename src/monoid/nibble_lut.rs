//! Universal Langdale-Lemire 2-nibble `vpshufb` lookup-table factorization
//! for 256-bit byte-class truth tables (`<= 8` distinct non-zero row classes).

use std::collections::BTreeSet;

use super::const_eval::const_i64;
use super::types::ByteClassPred;
use crate::ir::util::reachable_regions_from;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

fn try_factor_matrix(mask: [u64; 4], hit_on_nonzero: bool) -> Option<(u8, ByteClassPred)> {
    let mut patterns = [0u16; 8];
    let mut n_pats = 0u8;
    let mut lo_lut = [0u8; 16];
    let mut hi_lut = [0u8; 16];

    for hi in 0..16usize {
        let word = mask[hi >> 2];
        let row_bits = ((word >> ((hi & 3) * 16)) & 0xFFFF) as u16;
        if row_bits == 0 {
            continue;
        }
        let bit_idx = match patterns[..usize::from(n_pats)]
            .iter()
            .position(|&p| p == row_bits)
        {
            Some(idx) => idx as u8,
            None => {
                if n_pats >= 8 {
                    return None;
                }
                let idx = n_pats;
                patterns[usize::from(idx)] = row_bits;
                n_pats += 1;
                idx
            }
        };
        let bit_mask = 1u8 << bit_idx;
        hi_lut[hi] = bit_mask;
        for (lo, slot) in lo_lut.iter_mut().enumerate() {
            if (row_bits & (1u16 << lo)) != 0 {
                *slot |= bit_mask;
            }
        }
    }

    for b in 0u8..=255u8 {
        let lut_nz = (lo_lut[usize::from(b & 0xF)] & hi_lut[usize::from(b >> 4)]) != 0;
        let bit = ((mask[usize::from(b >> 6)] >> (b & 63)) & 1) != 0;
        if lut_nz != bit {
            return None;
        }
    }

    Some((
        n_pats,
        ByteClassPred::NibbleLut {
            lo_lut,
            hi_lut,
            hit_on_nonzero,
        },
    ))
}

/// Factors any non-trivial 256-bit `hit_mask` (`bit b == 1` iff early exit) into a
/// Langdale-Lemire 2-nibble `vpshufb` LUT iff either `hit_mask` or `!hit_mask` has
/// `<= 8` distinct non-zero 16-bit row patterns, failing closed (`None`) otherwise.
#[must_use]
pub fn factor_nibble_lut(hit_mask: [u64; 4]) -> Option<ByteClassPred> {
    if hit_mask == [0; 4] || hit_mask == [u64::MAX; 4] {
        return None;
    }
    let cont_mask = [!hit_mask[0], !hit_mask[1], !hit_mask[2], !hit_mask[3]];
    match (
        try_factor_matrix(hit_mask, true),
        try_factor_matrix(cont_mask, false),
    ) {
        (Some((nh, ph)), Some((nc, pc))) => Some(if nc < nh { pc } else { ph }),
        (Some((_, ph)), None) => Some(ph),
        (None, Some((_, pc))) => Some(pc),
        (None, None) => None,
    }
}

/// Packs a 16-byte nibble LUT into two little-endian `u64` words (`lut[0..8]`, `lut[8..16]`).
#[must_use]
pub fn nibble_lut_words(lut: &[u8; 16]) -> (u64, u64) {
    let mut lo = [0u8; 8];
    let mut hi = [0u8; 8];
    lo.copy_from_slice(&lut[..8]);
    hi.copy_from_slice(&lut[8..]);
    (u64::from_le_bytes(lo), u64::from_le_bytes(hi))
}

/// Emits the canonical pure RVSDG continuation-predicate DAG inside `body`
/// for `pred` applied to byte-load node `ld_node`.
pub fn build_byte_class_pred_node(
    func: &mut Function,
    body: RegionId,
    ld_node: NodeId,
    pred: ByteClassPred,
) -> Option<NodeId> {
    let b_src = if func.nodes[ld_node].ty == ElemTy::I8 {
        func.push_node(
            body,
            ElemTy::U8,
            Op::Cast {
                val: ld_node,
                to: ElemTy::U8,
                signed: false,
            },
        )
    } else {
        ld_node
    };
    match pred {
        ByteClassPred::DynamicEq { .. } => None,
        ByteClassPred::ConstSet {
            bytes,
            len,
            hit_on_member,
        } => {
            let n = usize::from(len);
            if !(1..=4).contains(&n) {
                return None;
            }
            let ck = if hit_on_member {
                CmpKind::Ne
            } else {
                CmpKind::Eq
            };
            let mut acc: Option<NodeId> = None;
            for &b in bytes.iter().take(n) {
                let c = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(b)));
                let cmp = func.push_node(body, ElemTy::Bool, Op::Cmp(ck, b_src, c));
                acc = Some(match acc {
                    None => cmp,
                    Some(prev) if hit_on_member => {
                        func.push_node(body, ElemTy::Bool, Op::BitAnd(prev, cmp))
                    }
                    Some(prev) => func.push_node(body, ElemTy::Bool, Op::BitOr(prev, cmp)),
                });
            }
            acc
        }
        ByteClassPred::Range {
            lo,
            hi,
            hit_on_in_range,
        } => {
            if hi < lo || hi - lo == 255 {
                return None;
            }
            let node = if !hit_on_in_range {
                if lo == 0 {
                    let c = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(hi) + 1));
                    func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, b_src, c))
                } else if hi == 255 {
                    let c = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(lo)));
                    func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Uge, b_src, c))
                } else if lo == hi {
                    let c = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(lo)));
                    func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, b_src, c))
                } else {
                    let c_lo = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(lo)));
                    let c_hi = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(hi)));
                    let ge = func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Uge, b_src, c_lo));
                    let le = func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ule, b_src, c_hi));
                    func.push_node(body, ElemTy::Bool, Op::BitAnd(ge, le))
                }
            } else if lo == 0 {
                let c = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(hi)));
                func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, b_src, c))
            } else if hi == 255 {
                let c = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(lo)));
                func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, b_src, c))
            } else if lo == hi {
                let c = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(lo)));
                func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ne, b_src, c))
            } else {
                let c_lo = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(lo)));
                let c_hi = func.push_node(body, ElemTy::U8, Op::ConstInt(i64::from(hi)));
                let lt = func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, b_src, c_lo));
                let gt = func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, b_src, c_hi));
                func.push_node(body, ElemTy::Bool, Op::BitOr(lt, gt))
            };
            Some(node)
        }
        ByteClassPred::NibbleLut {
            lo_lut,
            hi_lut,
            hit_on_nonzero,
        } => {
            let b_u64 = func.push_node(
                body,
                ElemTy::U64,
                Op::Cast {
                    val: b_src,
                    to: ElemTy::U64,
                    signed: false,
                },
            );
            let c_0f = func.push_node(body, ElemTy::U64, Op::ConstInt(0x0F));
            let c_4 = func.push_node(body, ElemTy::U64, Op::ConstInt(4));
            let c_7 = func.push_node(body, ElemTy::U64, Op::ConstInt(7));
            let c_8 = func.push_node(body, ElemTy::U64, Op::ConstInt(8));
            let c_3 = func.push_node(body, ElemTy::U64, Op::ConstInt(3));
            let c_ff = func.push_node(body, ElemTy::U64, Op::ConstInt(0xFF));
            let c_0 = func.push_node(body, ElemTy::U64, Op::ConstInt(0));

            let lo_nib = func.push_node(body, ElemTy::U64, Op::BitAnd(b_u64, c_0f));
            let hi_nib = func.push_node(body, ElemTy::U64, Op::Ushr(b_u64, c_4));
            let mut emit_lookup = |nib: NodeId, lut: &[u8; 16]| -> NodeId {
                let (w0, w1) = nibble_lut_words(lut);
                let cw0 = func.push_node(body, ElemTy::U64, Op::ConstInt(w0 as i64));
                let cw1 = func.push_node(body, ElemTy::U64, Op::ConstInt(w1 as i64));
                let is_hi = func.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Uge, nib, c_8));
                let word = func.push_node(
                    body,
                    ElemTy::U64,
                    Op::Select {
                        cond: is_hi,
                        t_val: cw1,
                        f_val: cw0,
                    },
                );
                let idx_w = func.push_node(body, ElemTy::U64, Op::BitAnd(nib, c_7));
                let sh = func.push_node(body, ElemTy::U64, Op::Shl(idx_w, c_3));
                let shifted = func.push_node(body, ElemTy::U64, Op::Ushr(word, sh));
                func.push_node(body, ElemTy::U64, Op::BitAnd(shifted, c_ff))
            };
            let lo_byte = emit_lookup(lo_nib, &lo_lut);
            let hi_byte = emit_lookup(hi_nib, &hi_lut);
            let overlap = func.push_node(body, ElemTy::U64, Op::BitAnd(lo_byte, hi_byte));
            let ck = if hit_on_nonzero {
                CmpKind::Eq
            } else {
                CmpKind::Ne
            };
            Some(func.push_node(body, ElemTy::Bool, Op::Cmp(ck, overlap, c_0)))
        }
    }
}

/// Resolves a `Theta` input slot through enclosing `GammaBranch` arguments to a constant integer.
pub fn resolve_theta_input_const(func: &Function, theta_nid: NodeId, slot: usize) -> Option<i64> {
    let mut cur = match &func.nodes[theta_nid].op {
        Op::Theta { inputs, .. } => *inputs.get(slot)?,
        _ => return None,
    };
    for _ in 0..8 {
        if let Some(c) = const_i64(func, cur) {
            return Some(c);
        }
        let Op::RegionArg { region, index } = func.nodes[cur].op else {
            return None;
        };
        let RegionKind::GammaBranch { gamma_node, .. } = func.regions[region].kind else {
            return None;
        };
        let Op::Gamma { inputs, .. } = &func.nodes[gamma_node].op else {
            return None;
        };
        cur = *inputs.get(index)?;
    }
    None
}

/// Returns `true` iff an enclosing `Gamma` entry guard guarantees `init_iv < bound`.
pub fn outer_guard_guarantees_lt(
    func: &Function,
    theta_nid: NodeId,
    iv_slot: usize,
    signed: bool,
    bound: NodeId,
) -> bool {
    let mut cur_reg = func.nodes[theta_nid].region;
    let mut cur_init = match &func.nodes[theta_nid].op {
        Op::Theta { inputs, .. } => match inputs.get(iv_slot) {
            Some(&n) => n,
            None => return false,
        },
        _ => return false,
    };
    let mut cur_bound = bound;
    let init_const = resolve_theta_input_const(func, theta_nid, iv_slot);
    for _ in 0..8 {
        let RegionKind::GammaBranch {
            gamma_node,
            branch_idx,
        } = func.regions[cur_reg].kind
        else {
            break;
        };
        let Op::Gamma { pred, inputs, .. } = &func.nodes[gamma_node].op else {
            break;
        };
        let prev_reg = cur_reg;
        cur_reg = func.nodes[gamma_node].region;
        if let Op::RegionArg { region, index } = func.nodes[cur_init].op
            && region == prev_reg
            && let Some(&inp) = inputs.get(index)
        {
            cur_init = inp;
        }
        if let Op::RegionArg { region, index } = func.nodes[cur_bound].op
            && region == prev_reg
            && let Some(&inp) = inputs.get(index)
        {
            cur_bound = inp;
        }
        if let Op::Cmp(ck, l, r) = func.nodes[*pred].op {
            let matches_init = |n: NodeId| {
                n == cur_init || (init_const.is_some() && const_i64(func, n) == init_const)
            };
            let matches_bound = |n: NodeId| {
                n == cur_bound
                    || (const_i64(func, cur_bound).is_some()
                        && const_i64(func, n) == const_i64(func, cur_bound))
            };
            let ok = match (branch_idx, ck, signed) {
                (1, CmpKind::Ult, false) | (1, CmpKind::Lt, true) => {
                    matches_init(l) && matches_bound(r)
                }
                (1, CmpKind::Ugt, false) | (1, CmpKind::Gt, true) => {
                    matches_init(r) && matches_bound(l)
                }
                (0, CmpKind::Uge, false) | (0, CmpKind::Ge, true) => {
                    matches_init(l) && matches_bound(r)
                }
                (0, CmpKind::Ule, false) | (0, CmpKind::Le, true) => {
                    matches_init(r) && matches_bound(l)
                }
                _ => false,
            };
            if ok {
                return true;
            }
        }
    }
    false
}

/// Collects `(signed, bound)` pairs proven to satisfy `tb_i < bound` on entry and back-edges.
pub fn collect_inductive_lt_bounds(
    func: &Function,
    theta_nid: NodeId,
    body: RegionId,
    iv_slot: usize,
    tb_i: NodeId,
) -> Vec<(bool, NodeId)> {
    let mut out = Vec::new();
    let breg = &func.regions[body];
    let next_i = breg.results[iv_slot + 1];
    let cond_filter: Option<(bool, NodeId)> = match func.nodes[next_i].op {
        Op::Select { cond, t_val, f_val }
            if f_val == tb_i
                && matches!(
                    func.nodes[t_val].op,
                    Op::Add(a, b)
                        if (a == tb_i && const_i64(func, b) == Some(1))
                            || (b == tb_i && const_i64(func, a) == Some(1))
                ) =>
        {
            match func.nodes[cond].op {
                Op::Cmp(CmpKind::Ult, l, r) if l == tb_i => Some((false, r)),
                Op::Cmp(CmpKind::Lt, l, r) if l == tb_i => Some((true, r)),
                Op::Cmp(CmpKind::Ugt, l, r) if r == tb_i => Some((false, l)),
                Op::Cmp(CmpKind::Gt, l, r) if r == tb_i => Some((true, l)),
                _ => return out,
            }
        }
        _ if matches!(
            func.nodes[next_i].op,
            Op::Add(a, b)
                if (a == tb_i && const_i64(func, b) == Some(1))
                    || (b == tb_i && const_i64(func, a) == Some(1))
        ) =>
        {
            None
        }
        _ => return out,
    };

    let mut stack = vec![breg.results[0]];
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) {
            continue;
        }
        match func.nodes[nid].op {
            Op::BitAnd(a, b) if func.nodes[nid].ty == ElemTy::Bool => {
                stack.push(a);
                stack.push(b);
            }
            Op::Cmp(ck, l, r) => {
                let candidate = match ck {
                    CmpKind::Ult if l == next_i => Some((false, r)),
                    CmpKind::Lt if l == next_i => Some((true, r)),
                    CmpKind::Ugt if r == next_i => Some((false, l)),
                    CmpKind::Gt if r == next_i => Some((true, l)),
                    _ => None,
                };
                if let Some((signed, bound)) = candidate
                    && cond_filter.is_none_or(|cf| cf == (signed, bound))
                    && outer_guard_guarantees_lt(func, theta_nid, iv_slot, signed, bound)
                    && !out.contains(&(signed, bound))
                {
                    out.push((signed, bound));
                }
            }
            _ => {}
        }
    }
    out
}

fn pred_implies_bool_val(
    func: &Function,
    pred: NodeId,
    target: NodeId,
    want_pred: bool,
    hit_val: bool,
) -> bool {
    if pred == target {
        return want_pred == hit_val;
    }
    let check_cmp = |val: NodeId, c: i64, is_ne: bool| -> bool {
        if let Op::Select { cond, t_val, f_val } = func.nodes[val].op
            && func.nodes[cond].ty == ElemTy::Bool
            && let (Some(tv), Some(fv)) = (const_i64(func, t_val), const_i64(func, f_val))
        {
            let ty = func.nodes[val].ty;
            let c_norm = ty.cast_i64(c);
            let t_match = (ty.cast_i64(tv) == c_norm) ^ is_ne;
            let f_match = (ty.cast_i64(fv) == c_norm) ^ is_ne;
            if t_match == f_match {
                return false;
            }
            let next_want = if t_match { want_pred } else { !want_pred };
            return pred_implies_bool_val(func, cond, target, next_want, hit_val);
        }
        if c != 0 && c != 1 {
            return false;
        }
        let target_node = match func.nodes[val].op {
            Op::Cast {
                val: inner,
                signed: false,
                ..
            } if func.nodes[inner].ty == ElemTy::Bool => inner,
            Op::Cast { val: inner, .. } if func.nodes[inner].ty == ElemTy::Bool && c == 0 => inner,
            _ => val,
        };
        let eq_one = (c == 1) ^ is_ne;
        let next_want = if eq_one { want_pred } else { !want_pred };
        pred_implies_bool_val(func, target_node, target, next_want, hit_val)
    };
    match func.nodes[pred].op {
        Op::Select { cond, t_val, f_val } if func.nodes[cond].ty == ElemTy::Bool => {
            let (Some(tv), Some(fv)) = (const_i64(func, t_val), const_i64(func, f_val)) else {
                return false;
            };
            if !matches!((tv, fv), (0, 1) | (1, 0)) {
                return false;
            }
            let next_want = if tv == 1 { want_pred } else { !want_pred };
            pred_implies_bool_val(func, cond, target, next_want, hit_val)
        }
        Op::Cmp(CmpKind::Eq, a, b) => {
            if let Some(c) = const_i64(func, b) {
                check_cmp(a, c, false)
            } else if let Some(c) = const_i64(func, a) {
                check_cmp(b, c, false)
            } else {
                false
            }
        }
        Op::Cmp(CmpKind::Ne, a, b) => {
            if let Some(c) = const_i64(func, b) {
                check_cmp(a, c, true)
            } else if let Some(c) = const_i64(func, a) {
                check_cmp(b, c, true)
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Returns `true` iff `target` is referenced in `rid` or any transitively
/// reachable `Gamma`/`Theta` subregion.
pub fn region_uses_val(func: &Function, rid: RegionId, target: NodeId) -> bool {
    let mut ops = Vec::new();
    for r in reachable_regions_from(func, rid) {
        let reg = &func.regions[r];
        if reg.results.contains(&target) {
            return true;
        }
        for &nid in &reg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if ops.contains(&target) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` iff every region in `roots` (up to `Gamma` depth 16) contains only
/// pure 2-branch `Gamma`s and scalar ops, allowing `Op::Load` only in `allow_load_in`.
pub fn scan_regions_pure_gammas(
    func: &Function,
    roots: &[RegionId],
    init_depth: u8,
    allow_load_in: Option<RegionId>,
) -> bool {
    let mut stack: Vec<(RegionId, u8)> = roots.iter().map(|&r| (r, init_depth)).collect();
    while let Some((rid, depth)) = stack.pop() {
        if depth > 16 {
            return false;
        }
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::Store { .. }
                | Op::Init { .. }
                | Op::Alloc { .. }
                | Op::Free { .. }
                | Op::CheckGen { .. }
                | Op::HostEffect { .. }
                | Op::Theta { .. }
                | Op::SafetyAssert { .. } => return false,
                Op::Load { .. } if Some(rid) != allow_load_in => return false,
                Op::Gamma { branches, .. } => {
                    if branches.len() != 2 {
                        return false;
                    }
                    stack.extend(branches.iter().map(|&br| (br, depth + 1)));
                }
                _ => {}
            }
        }
    }
    true
}

/// Returns `true` iff `theta_nid`'s `ret_slot` projection is only consumed inside
/// an outer `Gamma` branch gated on `hit_flag == (hit_val)`.
pub fn direct_iv_only_used_on_hit(
    func: &Function,
    theta_nid: NodeId,
    ret_slot: usize,
    hit_flag: Option<(usize, bool)>,
) -> bool {
    let Some((flag_slot, hit_val)) = hit_flag else {
        return false;
    };
    let parent_rid = func.nodes[theta_nid].region;
    let find_unique_proj = |rid: RegionId, owner: NodeId, idx: usize| -> Option<NodeId> {
        let mut found = None;
        for &n in &func.regions[rid].nodes {
            if matches!(
                func.nodes[n].op,
                Op::Project { owner: o, index: i } if o == owner && i == idx
            ) {
                if found.is_some() {
                    return None;
                }
                found = Some(n);
            }
        }
        found
    };
    let (Some(mut fp), Some(mut rp)) = (
        find_unique_proj(parent_rid, theta_nid, flag_slot),
        find_unique_proj(parent_rid, theta_nid, ret_slot),
    ) else {
        return false;
    };
    if let RegionKind::GammaBranch {
        gamma_node,
        branch_idx,
    } = func.regions[parent_rid].kind
    {
        let preg = &func.regions[parent_rid];
        if preg.results.iter().filter(|&&r| r == rp).count() != 1 {
            return false;
        }
        let mut ops = Vec::new();
        for &nid in &preg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if ops.contains(&rp) {
                return false;
            }
            match &func.nodes[nid].op {
                Op::Gamma { branches, .. }
                    if branches.iter().any(|&br| region_uses_val(func, br, rp)) =>
                {
                    return false;
                }
                Op::Theta { body, .. } if region_uses_val(func, *body, rp) => return false,
                _ => {}
            }
        }
        let (Some(fi), Some(ri)) = (
            preg.results.iter().position(|&r| r == fp),
            preg.results.iter().position(|&r| r == rp),
        ) else {
            return false;
        };
        let gp = func.nodes[gamma_node].region;
        let Op::Gamma { branches, .. } = &func.nodes[gamma_node].op else {
            return false;
        };
        let other = branches[1 - branch_idx];
        if const_i64(func, func.regions[other].results[fi]) != Some(i64::from(!hit_val)) {
            return false;
        }
        let (Some(gfp), Some(grp)) = (
            find_unique_proj(gp, gamma_node, fi),
            find_unique_proj(gp, gamma_node, ri),
        ) else {
            return false;
        };
        fp = gfp;
        rp = grp;
    }
    let check_reg = func.nodes[rp].region;
    if func.regions[check_reg].results.contains(&rp) {
        return false;
    }
    let mut ops = Vec::new();
    let mut used = false;
    for &nid in &func.regions[check_reg].nodes {
        match &func.nodes[nid].op {
            Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } if branches.len() == 2 => {
                if *pred == rp {
                    return false;
                }
                for (bi, &br) in branches.iter().enumerate() {
                    let direct_use = region_uses_val(func, br, rp);
                    let input_use = inputs.iter().enumerate().any(|(k, &inp)| {
                        inp == rp
                            && func.regions[br]
                                .arguments
                                .get(k)
                                .is_some_and(|&arg| region_uses_val(func, br, arg))
                    });
                    if direct_use || input_use {
                        if !pred_implies_bool_val(func, *pred, fp, bi == 1, hit_val) {
                            return false;
                        }
                        used = true;
                    }
                }
            }
            Op::Gamma { branches, .. } => {
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                if ops.contains(&rp) || branches.iter().any(|&br| region_uses_val(func, br, rp)) {
                    return false;
                }
            }
            Op::Theta { body, .. } => {
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                if ops.contains(&rp) || region_uses_val(func, *body, rp) {
                    return false;
                }
            }
            _ => {
                ops.clear();
                func.nodes[nid].op.operands(&mut ops);
                if ops.contains(&rp) {
                    return false;
                }
            }
        }
    }
    used
}
