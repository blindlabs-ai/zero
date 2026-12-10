//! Finite-basis `[u64; 4]` byte-class predicate classification and symbolic
//! `0..=255` truth-table evaluation for early-exit `BytePredScan` loops.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::const_eval::unwrap_idx_and_cast;
use super::types::{ByteClassPred, EarlyFlagSpec};

/// Symbolic abstract value used when evaluating pure byte-scan `ThetaBody` DAGs
/// for a concrete byte `b: u8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymByteVal {
    Int(i64, ElemTy),
    Iv,
    IvPlus1,
    SlotArg(usize),
    BoundLt { signed: bool, bound: NodeId },
    Mem,
    Other,
}

/// Environment descriptor for evaluating a `ThetaBody` byte-scan DAG.
#[derive(Clone, Copy, Debug)]
pub struct ByteScanEnv {
    pub theta_body: RegionId,
    pub iv_slot: usize,
    pub tb_i: NodeId,
    pub mem_slot: Option<usize>,
    pub buf: u8,
}

fn width_mask(ty: ElemTy) -> u64 {
    let b = ty.bits();
    if b >= 64 {
        u64::MAX
    } else if b == 0 {
        0
    } else {
        (1u64 << b) - 1
    }
}

fn mask_to_ty(val: i64, ty: ElemTy) -> i64 {
    if !ty.is_int() {
        return val;
    }
    let bits = ty.bits();
    if ty.is_signed() && bits > 0 && bits < 64 {
        let shift = 64 - bits;
        (val << shift) >> shift
    } else {
        ((val as u64) & width_mask(ty)) as i64
    }
}

fn cast_int(val: i64, from: ElemTy, to: ElemTy, signed: bool) -> i64 {
    let raw = if signed {
        match from {
            ElemTy::Bool => val & 1,
            ElemTy::U8 | ElemTy::I8 => i64::from(val as i8),
            ElemTy::U16 | ElemTy::I16 => i64::from(val as i16),
            ElemTy::U32 | ElemTy::I32 => i64::from(val as i32),
            _ => val,
        }
    } else {
        ((val as u64) & width_mask(from)) as i64
    };
    mask_to_ty(raw, to)
}

fn eval_cmp_ints(ck: CmpKind, a: i64, b: i64, ty: ElemTy) -> bool {
    let m = width_mask(ty);
    let ua = (a as u64) & m;
    let ub = (b as u64) & m;
    let sa = cast_int(a, ty, ElemTy::I64, true);
    let sb = cast_int(b, ty, ElemTy::I64, true);
    match ck {
        CmpKind::Eq => ua == ub,
        CmpKind::Ne => ua != ub,
        CmpKind::Lt => sa < sb,
        CmpKind::Le => sa <= sb,
        CmpKind::Gt => sa > sb,
        CmpKind::Ge => sa >= sb,
        CmpKind::Ult => ua < ub,
        CmpKind::Ule => ua <= ub,
        CmpKind::Ugt => ua > ub,
        CmpKind::Uge => ua >= ub,
    }
}

fn is_outside_theta(func: &Function, theta_body: RegionId, nid: NodeId) -> bool {
    let mut cur = func.nodes[nid].region;
    for _ in 0..16 {
        if cur == theta_body {
            return false;
        }
        match func.regions[cur].kind {
            RegionKind::GammaBranch { gamma_node, .. } => cur = func.nodes[gamma_node].region,
            RegionKind::ThetaBody { theta_node } => cur = func.nodes[theta_node].region,
            RegionKind::Root => return true,
        }
    }
    false
}

struct ByteScanEvalCtx<'a> {
    func: &'a Function,
    env: &'a ByteScanEnv,
    byte_val: u8,
    proven_lt_bounds: &'a [(bool, NodeId)],
}

/// Evaluates `nid` in region `reg` for a concrete loaded byte `byte_val: u8`.
pub fn eval_byte_scan_node(
    func: &Function,
    env: &ByteScanEnv,
    reg: RegionId,
    nid: NodeId,
    byte_val: u8,
    br_args: &[SymByteVal],
    memo: &mut BTreeMap<(RegionId, NodeId), SymByteVal>,
    depth: u8,
) -> SymByteVal {
    let ctx = ByteScanEvalCtx {
        func,
        env,
        byte_val,
        proven_lt_bounds: &[],
    };
    eval_byte_scan_node_rec(&ctx, reg, nid, br_args, memo, depth)
}

/// Evaluates `nid` in region `reg` for `byte_val`, additionally folding comparisons
/// `tb_i < bound` whose loop-inductive validity is pre-established in `proven_lt_bounds`.
pub fn eval_byte_scan_node_with_bounds(
    func: &Function,
    env: &ByteScanEnv,
    reg: RegionId,
    nid: NodeId,
    byte_val: u8,
    proven_lt_bounds: &[(bool, NodeId)],
    memo: &mut BTreeMap<(RegionId, NodeId), SymByteVal>,
) -> SymByteVal {
    let ctx = ByteScanEvalCtx {
        func,
        env,
        byte_val,
        proven_lt_bounds,
    };
    eval_byte_scan_node_rec(&ctx, reg, nid, &[], memo, 0)
}

fn eval_byte_scan_node_rec(
    ctx: &ByteScanEvalCtx<'_>,
    reg: RegionId,
    nid: NodeId,
    br_args: &[SymByteVal],
    memo: &mut BTreeMap<(RegionId, NodeId), SymByteVal>,
    depth: u8,
) -> SymByteVal {
    let (func, env, byte_val, proven_lt_bounds) =
        (ctx.func, ctx.env, ctx.byte_val, ctx.proven_lt_bounds);
    if depth > 64 {
        return SymByteVal::Other;
    }
    if let Some(&cached) = memo.get(&(reg, nid)) {
        return cached;
    }
    let Some(node) = func.nodes.get(nid) else {
        return SymByteVal::Other;
    };
    let val = match &node.op {
        Op::RegionArg { region, index } => {
            if *region == env.theta_body {
                if *index == env.iv_slot {
                    SymByteVal::Iv
                } else if env.mem_slot == Some(*index) {
                    SymByteVal::Mem
                } else {
                    SymByteVal::SlotArg(*index)
                }
            } else if *region == reg {
                br_args.get(*index).copied().unwrap_or(SymByteVal::Other)
            } else {
                SymByteVal::Other
            }
        }
        Op::ConstInt(c) => SymByteVal::Int(mask_to_ty(*c, node.ty), node.ty),
        Op::BoundsCheck { idx, .. } => {
            eval_byte_scan_node_rec(ctx, reg, *idx, br_args, memo, depth + 1)
        }
        Op::Load { buf, idx, .. } => {
            let core = unwrap_idx_and_cast(func, *idx);
            let idx_ok = core == env.tb_i
                || matches!(
                    eval_byte_scan_node_rec(ctx, reg, *idx, br_args, memo, depth + 1),
                    SymByteVal::Iv
                );
            if *buf == env.buf && idx_ok {
                match node.ty {
                    ElemTy::U8 => SymByteVal::Int(i64::from(byte_val), ElemTy::U8),
                    ElemTy::I8 => SymByteVal::Int(i64::from(byte_val as i8), ElemTy::I8),
                    _ => SymByteVal::Other,
                }
            } else {
                SymByteVal::Other
            }
        }
        Op::Cast { val, to, signed } => {
            match eval_byte_scan_node_rec(ctx, reg, *val, br_args, memo, depth + 1) {
                SymByteVal::Int(v, from) => SymByteVal::Int(cast_int(v, from, *to, *signed), *to),
                SymByteVal::Iv if !*signed && *to == func.nodes[env.tb_i].ty => SymByteVal::Iv,
                _ => SymByteVal::Other,
            }
        }
        Op::Add(a, b) => {
            let va = eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1);
            let vb = eval_byte_scan_node_rec(ctx, reg, *b, br_args, memo, depth + 1);
            match (va, vb) {
                (SymByteVal::Iv, SymByteVal::Int(1, _))
                | (SymByteVal::Int(1, _), SymByteVal::Iv) => SymByteVal::IvPlus1,
                (SymByteVal::Int(x, _), SymByteVal::Int(y, _)) => {
                    SymByteVal::Int(mask_to_ty(x.wrapping_add(y), node.ty), node.ty)
                }
                _ => SymByteVal::Other,
            }
        }
        Op::Sub(a, b) => {
            let va = eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1);
            let vb = eval_byte_scan_node_rec(ctx, reg, *b, br_args, memo, depth + 1);
            match (va, vb) {
                (SymByteVal::Int(x, _), SymByteVal::Int(y, _)) => {
                    SymByteVal::Int(mask_to_ty(x.wrapping_sub(y), node.ty), node.ty)
                }
                _ => SymByteVal::Other,
            }
        }
        Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
            let va = eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1);
            let vb = eval_byte_scan_node_rec(ctx, reg, *b, br_args, memo, depth + 1);
            match (va, vb) {
                (SymByteVal::Int(x, _), SymByteVal::Int(y, _))
                    if y >= 0
                        && u32::try_from(y)
                            .ok()
                            .is_some_and(|s| s < u32::from(node.ty.bits())) =>
                {
                    let s = y as u32;
                    let bits = node.ty.bits();
                    let res = match &node.op {
                        Op::Shl(..) => ((x as u64) & width_mask(node.ty)).wrapping_shl(s) as i64,
                        Op::Shr(..) => {
                            let sx = if bits > 0 && bits < 64 {
                                let sh = 64 - bits;
                                (x << sh) >> sh
                            } else {
                                x
                            };
                            sx.wrapping_shr(s)
                        }
                        _ => (((x as u64) & width_mask(node.ty)).wrapping_shr(s)) as i64,
                    };
                    SymByteVal::Int(mask_to_ty(res, node.ty), node.ty)
                }
                _ => SymByteVal::Other,
            }
        }
        Op::BitNot(a) => match eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1) {
            SymByteVal::Int(v, ElemTy::Bool) => {
                SymByteVal::Int(i64::from((v & 1) == 0), ElemTy::Bool)
            }
            SymByteVal::Int(v, ty) => SymByteVal::Int(mask_to_ty(!v, ty), ty),
            _ => SymByteVal::Other,
        },
        Op::BitAnd(a, b) => {
            let va = eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1);
            if node.ty == ElemTy::Bool && va == SymByteVal::Int(0, ElemTy::Bool) {
                SymByteVal::Int(0, ElemTy::Bool)
            } else {
                let vb = eval_byte_scan_node_rec(ctx, reg, *b, br_args, memo, depth + 1);
                if node.ty == ElemTy::Bool && vb == SymByteVal::Int(0, ElemTy::Bool) {
                    SymByteVal::Int(0, ElemTy::Bool)
                } else {
                    match (va, vb) {
                        (SymByteVal::Int(1, ElemTy::Bool), other)
                        | (other, SymByteVal::Int(1, ElemTy::Bool))
                            if node.ty == ElemTy::Bool =>
                        {
                            other
                        }
                        (SymByteVal::Int(x, _), SymByteVal::Int(y, _)) => {
                            SymByteVal::Int(mask_to_ty(x & y, node.ty), node.ty)
                        }
                        _ => SymByteVal::Other,
                    }
                }
            }
        }
        Op::BitOr(a, b) => {
            let va = eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1);
            if node.ty == ElemTy::Bool && va == SymByteVal::Int(1, ElemTy::Bool) {
                SymByteVal::Int(1, ElemTy::Bool)
            } else {
                let vb = eval_byte_scan_node_rec(ctx, reg, *b, br_args, memo, depth + 1);
                if node.ty == ElemTy::Bool && vb == SymByteVal::Int(1, ElemTy::Bool) {
                    SymByteVal::Int(1, ElemTy::Bool)
                } else {
                    match (va, vb) {
                        (SymByteVal::Int(0, ElemTy::Bool), other)
                        | (other, SymByteVal::Int(0, ElemTy::Bool))
                            if node.ty == ElemTy::Bool =>
                        {
                            other
                        }
                        (SymByteVal::Int(x, _), SymByteVal::Int(y, _)) => {
                            SymByteVal::Int(mask_to_ty(x | y, node.ty), node.ty)
                        }
                        _ => SymByteVal::Other,
                    }
                }
            }
        }
        Op::BitXor(a, b) => {
            let va = eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1);
            let vb = eval_byte_scan_node_rec(ctx, reg, *b, br_args, memo, depth + 1);
            match (va, vb) {
                (SymByteVal::Int(x, _), SymByteVal::Int(y, _)) => {
                    SymByteVal::Int(mask_to_ty(x ^ y, node.ty), node.ty)
                }
                _ => SymByteVal::Other,
            }
        }
        Op::Cmp(ck, a, b) => {
            let va = eval_byte_scan_node_rec(ctx, reg, *a, br_args, memo, depth + 1);
            let vb = eval_byte_scan_node_rec(ctx, reg, *b, br_args, memo, depth + 1);
            match (va, vb) {
                (SymByteVal::Int(x, tx), SymByteVal::Int(y, _)) => {
                    SymByteVal::Int(i64::from(eval_cmp_ints(*ck, x, y, tx)), ElemTy::Bool)
                }
                (SymByteVal::Iv, _)
                    if matches!(ck, CmpKind::Ult | CmpKind::Lt)
                        && is_outside_theta(func, env.theta_body, *b)
                        && proven_lt_bounds.contains(&(*ck == CmpKind::Lt, *b)) =>
                {
                    SymByteVal::Int(1, ElemTy::Bool)
                }
                (_, SymByteVal::Iv)
                    if matches!(ck, CmpKind::Ugt | CmpKind::Gt)
                        && is_outside_theta(func, env.theta_body, *a)
                        && proven_lt_bounds.contains(&(*ck == CmpKind::Gt, *a)) =>
                {
                    SymByteVal::Int(1, ElemTy::Bool)
                }
                (SymByteVal::IvPlus1, _)
                    if matches!(ck, CmpKind::Ult | CmpKind::Lt)
                        && is_outside_theta(func, env.theta_body, *b) =>
                {
                    SymByteVal::BoundLt {
                        signed: *ck == CmpKind::Lt,
                        bound: *b,
                    }
                }
                (_, SymByteVal::IvPlus1)
                    if matches!(ck, CmpKind::Ugt | CmpKind::Gt)
                        && is_outside_theta(func, env.theta_body, *a) =>
                {
                    SymByteVal::BoundLt {
                        signed: *ck == CmpKind::Gt,
                        bound: *a,
                    }
                }
                _ => SymByteVal::Other,
            }
        }
        Op::Select { cond, t_val, f_val } => {
            match eval_byte_scan_node_rec(ctx, reg, *cond, br_args, memo, depth + 1) {
                SymByteVal::Int(1, ElemTy::Bool) => {
                    eval_byte_scan_node_rec(ctx, reg, *t_val, br_args, memo, depth + 1)
                }
                SymByteVal::Int(0, ElemTy::Bool) => {
                    eval_byte_scan_node_rec(ctx, reg, *f_val, br_args, memo, depth + 1)
                }
                _ => SymByteVal::Other,
            }
        }
        Op::Project { owner, index } => {
            if let Some(g_node) = func.nodes.get(*owner)
                && let Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    ..
                } = &g_node.op
                && g_node.region == reg
                && branches.len() == 2
                && let SymByteVal::Int(p, ElemTy::Bool) =
                    eval_byte_scan_node_rec(ctx, reg, *pred, br_args, memo, depth + 1)
                && let Some(&chosen_br) = branches.get(usize::from(p != 0))
                && let Some(&br_res) = func.regions[chosen_br].results.get(*index)
            {
                let mut child_args = Vec::with_capacity(inputs.len());
                for &inp in inputs {
                    child_args.push(eval_byte_scan_node_rec(
                        ctx,
                        reg,
                        inp,
                        br_args,
                        memo,
                        depth + 1,
                    ));
                }
                eval_byte_scan_node_rec(ctx, chosen_br, br_res, &child_args, memo, depth + 1)
            } else {
                SymByteVal::Other
            }
        }
        _ => SymByteVal::Other,
    };
    memo.insert((reg, nid), val);
    val
}

fn range_mask(lo: u8, hi: u8) -> [u64; 4] {
    let mut m = [0u64; 4];
    for b in lo..=hi {
        m[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    m
}

fn match_contiguous_range(m: [u64; 4]) -> Option<(u8, u8)> {
    let mut lo: Option<u8> = None;
    let mut hi: Option<u8> = None;
    for (w_idx, &w) in m.iter().enumerate() {
        if w == 0 {
            continue;
        }
        let w_lo = (w_idx as u8) * 64 + (w.trailing_zeros() as u8);
        let w_hi = (w_idx as u8) * 64 + (63 - w.leading_zeros() as u8);
        lo = Some(lo.map_or(w_lo, |prev| prev.min(w_lo)));
        hi = Some(hi.map_or(w_hi, |prev| prev.max(w_hi)));
    }
    let (lo, hi) = (lo?, hi?);
    if hi < lo || hi - lo == 255 {
        return None;
    }
    (m == range_mask(lo, hi)).then_some((lo, hi))
}

fn collect_set_bytes(m: [u64; 4]) -> ([u8; 4], u8) {
    let mut out = [0u8; 4];
    let mut len = 0usize;
    for (w_idx, &w) in m.iter().enumerate() {
        let mut cur = w;
        while cur != 0 && len < 4 {
            let bit = cur.trailing_zeros() as u8;
            out[len] = (w_idx as u8) * 64 + bit;
            len += 1;
            cur &= cur - 1;
        }
    }
    (out, len as u8)
}

/// Classifies a 256-bit `hit_mask` (bit `b == 1` iff loop exits early on byte `b`)
/// into `ConstSet` (`1..=4` bytes) or contiguous `Range` (`0 <= hi - lo <= 254`).
/// Rejects empty (`[0; 4]`) and tautological (`[u64::MAX; 4]`, `hi - lo == 255`) masks.
#[must_use]
pub fn classify_byte_hit_mask(hit_mask: [u64; 4]) -> Option<ByteClassPred> {
    if hit_mask == [0; 4] || hit_mask == [u64::MAX; 4] {
        return None;
    }
    let cont_mask = [!hit_mask[0], !hit_mask[1], !hit_mask[2], !hit_mask[3]];
    let hit_pop: u32 = hit_mask.iter().map(|w| w.count_ones()).sum();
    let cont_pop = 256 - hit_pop;
    if (1..=4).contains(&hit_pop) {
        let (bytes, len) = collect_set_bytes(hit_mask);
        return Some(ByteClassPred::ConstSet {
            bytes,
            len,
            hit_on_member: true,
        });
    }
    if (1..=4).contains(&cont_pop) {
        let (bytes, len) = collect_set_bytes(cont_mask);
        return Some(ByteClassPred::ConstSet {
            bytes,
            len,
            hit_on_member: false,
        });
    }
    if let Some((lo, hi)) = match_contiguous_range(hit_mask) {
        return Some(ByteClassPred::Range {
            lo,
            hi,
            hit_on_in_range: true,
        });
    }
    if let Some((lo, hi)) = match_contiguous_range(cont_mask) {
        return Some(ByteClassPred::Range {
            lo,
            hi,
            hit_on_in_range: false,
        });
    }
    super::nibble_lut::factor_nibble_lut(hit_mask)
}

/// Returns the 256-bit `hit_mask` (`bit b == 1` iff early exit) for `ConstSet`/`Range`.
#[must_use]
pub fn byte_class_hit_mask(pred: ByteClassPred) -> Option<[u64; 4]> {
    match pred {
        ByteClassPred::DynamicEq { .. } => None,
        ByteClassPred::ConstSet {
            bytes,
            len,
            hit_on_member,
        } => {
            let mut m = [0u64; 4];
            for &b in bytes.iter().take(usize::from(len)) {
                m[usize::from(b >> 6)] |= 1u64 << (b & 63);
            }
            if !hit_on_member {
                for w in &mut m {
                    *w = !*w;
                }
            }
            Some(m)
        }
        ByteClassPred::Range {
            lo,
            hi,
            hit_on_in_range,
        } => {
            if hi < lo || hi - lo == 255 {
                return None;
            }
            let mut m = range_mask(lo, hi);
            if !hit_on_in_range {
                for w in &mut m {
                    *w = !*w;
                }
            }
            Some(m)
        }
        ByteClassPred::NibbleLut {
            lo_lut,
            hi_lut,
            hit_on_nonzero,
        } => {
            let mut m = [0u64; 4];
            for b in 0u8..=255u8 {
                let nz = (lo_lut[usize::from(b & 0xF)] & hi_lut[usize::from(b >> 4)]) != 0;
                if nz == hit_on_nonzero {
                    m[usize::from(b >> 6)] |= 1u64 << (b & 63);
                }
            }
            Some(m)
        }
    }
}

fn validate_pure_pred_dag(
    func: &Function,
    body: RegionId,
    root: NodeId,
    tb_i: NodeId,
) -> Option<(NodeId, u8)> {
    let mut stack = vec![root];
    let mut seen = std::collections::BTreeSet::new();
    let mut found_load: Option<(NodeId, u8)> = None;
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) {
            continue;
        }
        if seen.len() > 64 {
            return None;
        }
        let node = func.nodes.get(nid)?;
        if node.region != body {
            return None;
        }
        match &node.op {
            Op::ConstInt(_) => {}
            Op::Load { buf, idx, .. } => {
                if unwrap_idx_and_cast(func, *idx) != tb_i {
                    return None;
                }
                let ty = func.bufs.get(usize::from(*buf))?.elem_ty;
                if !matches!(ty, ElemTy::U8 | ElemTy::I8) {
                    return None;
                }
                if let Some((_, prev_buf)) = found_load
                    && prev_buf != *buf
                {
                    return None;
                }
                found_load = Some((nid, *buf));
            }
            Op::Cast { val, .. } => stack.push(*val),
            Op::BitNot(a) => stack.push(*a),
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Cmp(_, a, b) => {
                stack.push(*a);
                stack.push(*b);
            }
            Op::Select { cond, t_val, f_val } => {
                stack.push(*cond);
                stack.push(*t_val);
                stack.push(*f_val);
            }
            _ => return None,
        }
    }
    found_load
}

/// Extracts `(load_node, ByteClassPred)` from a pure boolean `pred_node` (`true` = continue).
pub fn extract_byte_class_pred_from_expr(
    func: &Function,
    body: RegionId,
    pred_node: NodeId,
    tb_i: NodeId,
) -> Option<(NodeId, ByteClassPred)> {
    if func.nodes.get(pred_node)?.ty != ElemTy::Bool {
        return None;
    }
    let (ld_node, buf) = validate_pure_pred_dag(func, body, pred_node, tb_i)?;
    let breg = &func.regions[body];
    let iv_slot = breg.arguments.iter().position(|&a| a == tb_i)?;
    let env = ByteScanEnv {
        theta_body: body,
        iv_slot,
        tb_i,
        mem_slot: None,
        buf,
    };
    let mut hit_mask = [0u64; 4];
    let mut memo = BTreeMap::new();
    for b in 0u8..=255u8 {
        memo.clear();
        let SymByteVal::Int(cont, ElemTy::Bool) =
            eval_byte_scan_node(func, &env, body, pred_node, b, &[], &mut memo, 0)
        else {
            return None;
        };
        if cont == 0 {
            hit_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
        }
    }
    let pred = classify_byte_hit_mask(hit_mask)?;
    Some((ld_node, pred))
}

/// Extracts the `ByteClassPred` for an early-exit `BytePredScan` `EarlyFlagSpec`.
pub fn extract_byte_class_pred_for_scan(
    func: &Function,
    body: RegionId,
    ef: EarlyFlagSpec,
    tb_i: NodeId,
) -> Option<ByteClassPred> {
    let pred_node = ef.direct_cmp?;
    extract_byte_class_pred_from_expr(func, body, pred_node, tb_i).map(|(_, p)| p)
}
