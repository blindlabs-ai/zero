//! Unified `Phi0D` narrow-waist classifier for two-buffer associative/product
//! `Theta` reductions (`WidenMulU8I32`, `SubSqU8I32`, `Cosine3U8I32`,
//! `XorPopcntU64`, `XorPopcntU8`, `F32*`, `F64*`, `Bf16*`, `F16*`).

use std::collections::BTreeSet;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, ProofTier, RegionKind};

use super::classify::{
    active_non_iv_mut_slots, extract_iv_and_bounds, locate_theta_site, scan_theta_body_with_opts,
};
use super::const_eval::{
    const_eval_i64, const_i64, is_post_exit_cold_gamma, is_pure_passthrough, resolve_to_root,
    unwrap_cast_only, unwrap_gamma_branch_arg, unwrap_idx_and_cast,
};
use super::epilogue::find_root_acc_node;
use super::helpers::{
    build_slice_args, certify_bounds_with_dbm, collect_min_bound_leaves, dag_references_node,
};
use super::twobuf_fp_decode::{match_bf16_load, match_f16_load};
use super::types::{
    BoundsOracle, IvSpec, ThetaLoc, TwoBufPostEpilogue, TwoBufReduceOp, TwoBufReduceSpec,
};

/// Returns `true` iff bounded tree-FMA float associativity is active via scoped mode or `ZERO_ALLOW_FP_ASSOC=1`.
#[must_use]
pub fn allow_fp_assoc_env() -> bool {
    if let Some(m) = crate::cli::fp_contract::active_scoped_fp_contract() {
        return m.allows_tree_fma();
    }
    std::env::var("ZERO_ALLOW_FP_ASSOC").ok().as_deref() == Some("1")
}

/// Classifies an un-normalized RVSDG `Function` into a [`TwoBufReduceSpec`],
/// reading `ZERO_ALLOW_FP_ASSOC=1` to gate `F32FmaDot` and `F32L2Sq` (fail-closed
/// by default).
#[must_use]
pub fn classify_twobuf_reduce_raw(func: &Function) -> Option<TwoBufReduceSpec> {
    classify_twobuf_reduce_with_fp_flag(func, None, allow_fp_assoc_env())
}

/// Classifies an RVSDG `Function` into a [`TwoBufReduceSpec`] with an explicit
/// `BoundsOracle` and `allow_fp_assoc` flag.
#[must_use]
pub fn classify_twobuf_reduce_with_fp_flag(
    func: &Function,
    oracle: Option<&dyn BoundsOracle>,
    allow_fp_assoc: bool,
) -> Option<TwoBufReduceSpec> {
    if func.validate().is_err() {
        return None;
    }
    let loc = locate_theta_site(func)?;
    if !loc
        .post_exit_gammas
        .iter()
        .all(|&g| is_post_exit_cold_gamma(func, g))
    {
        return None;
    }
    let inv = scan_theta_body_with_opts(func, loc.theta_body, &loc.theta_inputs, allow_fp_assoc)?;
    if !inv.stores.is_empty() || inv.loads.len() < 2 {
        return None;
    }
    let iv = extract_iv_and_bounds(func, &loc)?;
    if iv.iv_stride != 1 || iv.early_flag.is_some() {
        return None;
    }

    let mut bufs = Vec::new();
    for &(b, idx) in &inv.loads {
        let core = unwrap_idx_and_cast(func, idx);
        if core != iv.tb_i && !iv.extra_iv_slots.iter().any(|&(_, tb)| core == tb) {
            return None;
        }
        if !bufs.contains(&b) {
            bufs.push(b);
        }
    }
    if bufs.len() != 2 {
        return None;
    }
    let (buf_a, buf_b) = (bufs[0], bufs[1]);
    let ty_a = func.bufs.get(usize::from(buf_a))?.elem_ty;
    let ty_b = func.bufs.get(usize::from(buf_b))?.elem_ty;
    if ty_a != ty_b || (!inv.inner_gammas.is_empty() && ty_a != ElemTy::U16) {
        return None;
    }
    let slice_args = build_slice_args(func, &inv.loads, &inv.stores)?;
    if !certify_bounds_with_dbm(func, oracle, iv.tb_i, &iv.bound_nodes, &[buf_a, buf_b], 1) {
        return None;
    }
    if !has_proven_nonzero_trip(func, &loc, &iv) {
        return None;
    }

    let acc_slots = active_non_iv_mut_slots(func, &loc, &inv, &iv);
    if !matches!(acc_slots.len(), 1 | 3) {
        return None;
    }
    check_unused_extra_slots(func, &loc, &iv, &acc_slots)?;

    if acc_slots.len() == 3 {
        if ty_a != ElemTy::U8 {
            return None;
        }
        let (ordered_slots, out_buf, epilogue) =
            classify_cosine3_u8(func, &loc, &iv, &acc_slots, buf_a, buf_b)?;
        return Some(TwoBufReduceSpec {
            op: TwoBufReduceOp::Cosine3U8I32,
            epilogue,
            loc,
            iv,
            slice_args,
            buf_a,
            buf_b,
            acc_slots: ordered_slots,
            out_buf,
            allow_fp_assoc: false,
            proof_tier: ProofTier::BitExactQFBV,
        });
    }

    let acc_slot = acc_slots[0];
    let breg = &func.regions[loc.theta_body];
    let tb_acc = breg.arguments[acc_slot];
    let next_acc = breg.results[acc_slot + 1];
    let acc_ty = func.nodes[tb_acc].ty;

    let (op, epilogue) = match ty_a {
        ElemTy::U8 if acc_ty == ElemTy::I32 => {
            let op = classify_u8_i32_body(func, &iv, tb_acc, next_acc, buf_a, buf_b)?;
            let epi = detect_i32_epilogue(func, &loc, acc_slot)?;
            (op, epi)
        }
        ElemTy::U64 | ElemTy::U8 if matches!(acc_ty, ElemTy::U64 | ElemTy::U32 | ElemTy::I64) => {
            let op = classify_xor_popcnt_body(func, &iv, tb_acc, next_acc, buf_a, buf_b, ty_a)?;
            let epi = detect_u64_epilogue(func, &loc, acc_slot)?;
            (op, epi)
        }
        ElemTy::F32 if acc_ty == ElemTy::F32 => {
            if !allow_fp_assoc {
                return None;
            }
            let op = classify_fp_body(func, &iv, tb_acc, next_acc, buf_a, buf_b, ElemTy::F32)?;
            let epi = detect_fp_epilogue(func, &loc, acc_slot, ElemTy::F32)?;
            (op, epi)
        }
        ElemTy::F64 if acc_ty == ElemTy::F64 => {
            if !allow_fp_assoc {
                return None;
            }
            let op = classify_fp_body(func, &iv, tb_acc, next_acc, buf_a, buf_b, ElemTy::F64)?;
            let epi = detect_fp_epilogue(func, &loc, acc_slot, ElemTy::F64)?;
            (op, epi)
        }
        ElemTy::U16 if acc_ty == ElemTy::F32 => {
            if !allow_fp_assoc {
                return None;
            }
            let op = classify_fp_body(func, &iv, tb_acc, next_acc, buf_a, buf_b, ElemTy::U16)?;
            let epi = detect_fp_epilogue(func, &loc, acc_slot, ElemTy::F32)?;
            (op, epi)
        }
        _ => return None,
    };

    let proof_tier = if op.is_fp_assoc() {
        ProofTier::FloatApproxSafety
    } else {
        ProofTier::BitExactQFBV
    };
    Some(TwoBufReduceSpec {
        op,
        epilogue,
        loc,
        iv,
        slice_args,
        buf_a,
        buf_b,
        acc_slots,
        out_buf: None,
        allow_fp_assoc: op.is_fp_assoc(),
        proof_tier,
    })
}

fn collect_proven_gt_init(
    func: &Function,
    loc: &ThetaLoc,
    nid: NodeId,
    want_true: bool,
    init_val: i64,
    signed_cmp: bool,
    out: &mut BTreeSet<NodeId>,
    depth: usize,
) {
    if depth > 12 {
        return;
    }
    let node = &func.nodes[nid];
    match node.op {
        Op::BitNot(inner) if node.ty == ElemTy::Bool => {
            collect_proven_gt_init(
                func,
                loc,
                inner,
                !want_true,
                init_val,
                signed_cmp,
                out,
                depth + 1,
            );
        }
        Op::BitAnd(a, b) if node.ty == ElemTy::Bool && want_true => {
            collect_proven_gt_init(func, loc, a, true, init_val, signed_cmp, out, depth + 1);
            collect_proven_gt_init(func, loc, b, true, init_val, signed_cmp, out, depth + 1);
        }
        Op::BitOr(a, b) if node.ty == ElemTy::Bool && !want_true => {
            collect_proven_gt_init(func, loc, a, false, init_val, signed_cmp, out, depth + 1);
            collect_proven_gt_init(func, loc, b, false, init_val, signed_cmp, out, depth + 1);
        }
        Op::Cmp(raw_ck, l, r) => {
            let ck = if want_true {
                raw_ck
            } else {
                match raw_ck {
                    CmpKind::Eq => CmpKind::Ne,
                    CmpKind::Ne => CmpKind::Eq,
                    CmpKind::Lt => CmpKind::Ge,
                    CmpKind::Le => CmpKind::Gt,
                    CmpKind::Gt => CmpKind::Le,
                    CmpKind::Ge => CmpKind::Lt,
                    CmpKind::Ult => CmpKind::Uge,
                    CmpKind::Ule => CmpKind::Ugt,
                    CmpKind::Ugt => CmpKind::Ule,
                    CmpKind::Uge => CmpKind::Ult,
                }
            };
            let rl = resolve_to_root(func, loc, l).unwrap_or(l);
            let rr = resolve_to_root(func, loc, r).unwrap_or(r);
            let cl = const_eval_i64(func, rl);
            let cr = const_eval_i64(func, rr);
            let bound = match ck {
                CmpKind::Ult if !signed_cmp && cl == Some(init_val) => Some(rr),
                CmpKind::Ugt if !signed_cmp && cr == Some(init_val) => Some(rl),
                CmpKind::Ule
                    if !signed_cmp && cl.is_some_and(|c| (c as u64) > (init_val as u64)) =>
                {
                    Some(rr)
                }
                CmpKind::Uge
                    if !signed_cmp && cr.is_some_and(|c| (c as u64) > (init_val as u64)) =>
                {
                    Some(rl)
                }
                CmpKind::Lt if signed_cmp && cl == Some(init_val) => Some(rr),
                CmpKind::Gt if signed_cmp && cr == Some(init_val) => Some(rl),
                CmpKind::Le if signed_cmp && cl.is_some_and(|c| c > init_val) => Some(rr),
                CmpKind::Ge if signed_cmp && cr.is_some_and(|c| c > init_val) => Some(rl),
                CmpKind::Ne if !signed_cmp && init_val == 0 && cl == Some(0) => Some(rr),
                CmpKind::Ne if !signed_cmp && init_val == 0 && cr == Some(0) => Some(rl),
                _ => None,
            };
            if let Some(b) = bound {
                out.insert(b);
                let mut leaves = Vec::new();
                collect_min_bound_leaves(func, b, &mut leaves);
                out.extend(leaves);
            }
        }
        _ => {}
    }
}

fn bound_proven_gt_init(
    func: &Function,
    nid: NodeId,
    proven: &BTreeSet<NodeId>,
    init_val: i64,
    signed_cmp: bool,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    if proven.contains(&nid) {
        return true;
    }
    if let Some(c) = const_eval_i64(func, nid) {
        return if signed_cmp {
            c > init_val
        } else {
            (c as u64) > (init_val as u64)
        };
    }
    match func.nodes[nid].op {
        Op::Min(a, b) => {
            bound_proven_gt_init(func, a, proven, init_val, signed_cmp, depth + 1)
                && bound_proven_gt_init(func, b, proven, init_val, signed_cmp, depth + 1)
        }
        Op::Cast {
            val,
            to: ElemTy::I64,
            ..
        } if !signed_cmp && func.nodes[val].ty == ElemTy::U64 => {
            bound_proven_gt_init(func, val, proven, init_val, signed_cmp, depth + 1)
        }
        _ => false,
    }
}

/// Fail-closed 0-trip check: an RVSDG `Op::Theta` is a do-while loop, whereas
/// lowered machine code executes a while loop. Accept only when outer `Gamma`
/// guards or constant bounds prove `lim > init_val` on `Theta` entry.
fn has_proven_nonzero_trip(func: &Function, loc: &ThetaLoc, iv: &IvSpec) -> bool {
    let mut proven = BTreeSet::new();
    for &(gamma_id, cont_br) in &loc.outer_gamma_chain {
        if let Op::Gamma { pred, .. } = func.nodes[gamma_id].op {
            collect_proven_gt_init(
                func,
                loc,
                pred,
                cont_br == 1,
                iv.init_val,
                iv.signed_cmp,
                &mut proven,
                0,
            );
        }
    }
    !iv.bound_nodes.is_empty()
        && iv
            .bound_nodes
            .iter()
            .all(|&b| bound_proven_gt_init(func, b, &proven, iv.init_val, iv.signed_cmp, 0))
}

fn check_unused_extra_slots(
    func: &Function,
    loc: &ThetaLoc,
    iv: &IvSpec,
    acc_slots: &[usize],
) -> Option<()> {
    let breg = &func.regions[loc.theta_body];
    for slot in 0..loc.theta_inputs.len() {
        let arg = breg.arguments[slot];
        let res = breg.results[slot + 1];
        if func.nodes[arg].ty.is_mem_token()
            || slot == iv.iv_slot
            || iv.extra_iv_slots.iter().any(|&(es, _)| es == slot)
            || acc_slots.contains(&slot)
        {
            continue;
        }
        if res != arg {
            return None;
        }
    }
    Some(())
}

fn match_iv_load_buf(func: &Function, iv: &IvSpec, nid: NodeId) -> Option<u8> {
    let core = unwrap_idx_and_cast(func, nid);
    if let Op::Load { buf, idx, .. } = func.nodes[core].op {
        let idx_core = unwrap_idx_and_cast(func, idx);
        if idx_core == iv.tb_i || iv.extra_iv_slots.iter().any(|&(_, tb)| idx_core == tb) {
            return Some(buf);
        }
    }
    None
}

fn match_u8_to_i32_load(func: &Function, iv: &IvSpec, nid: NodeId) -> Option<u8> {
    let mut cur = nid;
    for _ in 0..8 {
        match func.nodes[cur].op {
            Op::Cast { val, to, .. }
                if matches!(to, ElemTy::I32 | ElemTy::U32 | ElemTy::I16 | ElemTy::U16) =>
            {
                cur = val;
            }
            Op::Load { buf, idx, .. } => {
                let idx_core = unwrap_idx_and_cast(func, idx);
                if (idx_core == iv.tb_i || iv.extra_iv_slots.iter().any(|&(_, tb)| idx_core == tb))
                    && func.bufs.get(usize::from(buf)).map(|b| b.elem_ty) == Some(ElemTy::U8)
                {
                    return Some(buf);
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn match_add_acc(func: &Function, next_acc: NodeId, tb_acc: NodeId) -> Option<NodeId> {
    let core = unwrap_cast_only(func, next_acc);
    match func.nodes[core].op {
        Op::Add(a, b) if unwrap_cast_only(func, a) == tb_acc => Some(b),
        Op::Add(a, b) if unwrap_cast_only(func, b) == tb_acc => Some(a),
        _ => None,
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum PairReduceShape {
    Mul,
    SubSq,
}

fn match_sub_pair(
    func: &Function,
    iv: &IvSpec,
    nid: NodeId,
    unwrap_casts: bool,
    match_leaf: fn(&Function, &IvSpec, NodeId) -> Option<u8>,
) -> Option<(u8, u8)> {
    let core = if unwrap_casts {
        unwrap_cast_only(func, nid)
    } else {
        nid
    };
    let Op::Sub(a, b) = func.nodes[core].op else {
        return None;
    };
    Some((match_leaf(func, iv, a)?, match_leaf(func, iv, b)?))
}

fn classify_pair_mul_or_subsq(
    func: &Function,
    iv: &IvSpec,
    m1: NodeId,
    m2: NodeId,
    buf_a: u8,
    buf_b: u8,
    unwrap_casts: bool,
    match_leaf: fn(&Function, &IvSpec, NodeId) -> Option<u8>,
) -> Option<PairReduceShape> {
    let same_pair = |x: u8, y: u8| (x == buf_a && y == buf_b) || (x == buf_b && y == buf_a);
    if let (Some(b1), Some(b2)) = (match_leaf(func, iv, m1), match_leaf(func, iv, m2))
        && same_pair(b1, b2)
    {
        return Some(PairReduceShape::Mul);
    }
    if let (Some((a1, b1)), Some((a2, b2))) = (
        match_sub_pair(func, iv, m1, unwrap_casts, match_leaf),
        match_sub_pair(func, iv, m2, unwrap_casts, match_leaf),
    ) && a1 == a2
        && b1 == b2
        && same_pair(a1, b1)
    {
        return Some(PairReduceShape::SubSq);
    }
    None
}

fn classify_u8_i32_body(
    func: &Function,
    iv: &IvSpec,
    tb_acc: NodeId,
    next_acc: NodeId,
    buf_a: u8,
    buf_b: u8,
) -> Option<TwoBufReduceOp> {
    let rhs = match_add_acc(func, next_acc, tb_acc)?;
    if dag_references_node(func, rhs, tb_acc) {
        return None;
    }
    let Op::Mul(m1, m2) = func.nodes[unwrap_cast_only(func, rhs)].op else {
        return None;
    };
    match classify_pair_mul_or_subsq(func, iv, m1, m2, buf_a, buf_b, true, match_u8_to_i32_load)? {
        PairReduceShape::Mul => Some(TwoBufReduceOp::WidenMulU8I32),
        PairReduceShape::SubSq => Some(TwoBufReduceOp::SubSqU8I32),
    }
}

fn classify_cosine3_u8(
    func: &Function,
    loc: &ThetaLoc,
    iv: &IvSpec,
    acc_slots: &[usize],
    buf_a: u8,
    buf_b: u8,
) -> Option<(Vec<usize>, Option<u8>, TwoBufPostEpilogue)> {
    let breg = &func.regions[loc.theta_body];
    let (mut dot_slot, mut n1_slot, mut n2_slot) = (None, None, None);
    for &slot in acc_slots {
        let tb_acc = breg.arguments[slot];
        let next_acc = breg.results[slot + 1];
        if func.nodes[tb_acc].ty != ElemTy::I32 {
            return None;
        }
        let rhs = match_add_acc(func, next_acc, tb_acc)?;
        if dag_references_node(func, rhs, tb_acc) {
            return None;
        }
        let Op::Mul(m1, m2) = func.nodes[unwrap_cast_only(func, rhs)].op else {
            return None;
        };
        let b1 = match_u8_to_i32_load(func, iv, m1)?;
        let b2 = match_u8_to_i32_load(func, iv, m2)?;
        if (b1 == buf_a && b2 == buf_b) || (b1 == buf_b && b2 == buf_a) {
            if dot_slot.is_some() {
                return None;
            }
            dot_slot = Some(slot);
        } else if b1 == buf_a && b2 == buf_a {
            if n1_slot.is_some() {
                return None;
            }
            n1_slot = Some(slot);
        } else if b1 == buf_b && b2 == buf_b {
            if n2_slot.is_some() {
                return None;
            }
            n2_slot = Some(slot);
        } else {
            return None;
        }
    }
    let (ds, s1, s2) = (dot_slot?, n1_slot?, n2_slot?);
    let dot_out = find_root_acc_node(func, loc, ds)?;
    let n1_out = find_root_acc_node(func, loc, s1)?;
    let n2_out = find_root_acc_node(func, loc, s2)?;
    let root = &func.regions[func.root_region];

    // Form 1: out_buf stores `(dot, norm1, norm2)` at `out[0], out[1], out[2]`.
    let mut stores = [None, None, None];
    let mut store_buf = None;
    for &nid in &root.nodes {
        if let Op::Store { buf, idx, val, .. } = func.nodes[nid].op {
            let ci = const_i64(func, unwrap_idx_and_cast(func, idx))?;
            if !(0..=2).contains(&ci) || func.bufs.get(usize::from(buf))?.elem_ty != ElemTy::I32 {
                return None;
            }
            if let Some(prev) = store_buf
                && prev != buf
            {
                return None;
            }
            store_buf = Some(buf);
            stores[ci as usize] = Some(unwrap_cast_only(func, val));
        }
    }
    if let Some(ob) = store_buf
        && ob != buf_a
        && ob != buf_b
        && stores == [Some(dot_out), Some(n1_out), Some(n2_out)]
        && root
            .results
            .iter()
            .all(|&r| func.nodes[r].ty.is_mem_token())
    {
        return Some((vec![ds, s1, s2], Some(ob), TwoBufPostEpilogue::IdentityI32));
    }

    // Form 2: packed 2-register return `(u64, i32)` = `(dot | (n1 << 32), n2)`.
    if root.results.len() == 2
        && is_packed_two_i32(func, root.results[0], dot_out, n1_out)
        && unwrap_cast_only(func, root.results[1]) == n2_out
    {
        return Some((vec![ds, s1, s2], None, TwoBufPostEpilogue::IdentityI32));
    }

    // Form 3: scalar `Cosine3F32` epilogue `dot_f / sqrt(n1_f * n2_f)` or `dot_f / (sqrt(n1_f) * sqrt(n2_f))`.
    if root.results.len() == 1
        && func.nodes[root.results[0]].ty == ElemTy::F32
        && let Some((zero_guard, fused_sqrt)) =
            is_cosine3_f32_epilogue(func, root.results[0], dot_out, n1_out, n2_out)
    {
        return Some((
            vec![ds, s1, s2],
            None,
            TwoBufPostEpilogue::Cosine3F32 {
                zero_guard,
                fused_sqrt,
            },
        ));
    }

    None
}

fn is_packed_two_i32(func: &Function, nid: NodeId, lo: NodeId, hi: NodeId) -> bool {
    let Op::BitOr(a, b) = func.nodes[unwrap_cast_only(func, nid)].op else {
        return false;
    };
    let is_lo = |n: NodeId| unwrap_cast_only(func, n) == lo;
    let is_hi = |n: NodeId| {
        matches!(
            func.nodes[unwrap_cast_only(func, n)].op,
            Op::Shl(v, s) if unwrap_cast_only(func, v) == hi && const_i64(func, s) == Some(32)
        )
    };
    (is_lo(a) && is_hi(b)) || (is_lo(b) && is_hi(a))
}

fn is_i32_to_f32(func: &Function, nid: NodeId, target: NodeId) -> bool {
    matches!(
        func.nodes[nid].op,
        Op::Cast { val, to: ElemTy::F32, signed: true } if unwrap_cast_only(func, val) == target
    )
}

fn resolve_gamma_arg_chain(func: &Function, mut nid: NodeId) -> NodeId {
    for _ in 0..8 {
        let Op::RegionArg { region, .. } = func.nodes[nid].op else {
            break;
        };
        let RegionKind::GammaBranch { gamma_node, .. } = func.regions[region].kind else {
            break;
        };
        let next = unwrap_gamma_branch_arg(func, gamma_node, region, nid);
        if next == nid {
            break;
        }
        nid = next;
    }
    nid
}

fn match_zero_norm_guard(func: &Function, pred: NodeId) -> Option<(NodeId, bool)> {
    let core = unwrap_cast_only(func, pred);
    match func.nodes[core].op {
        Op::Cmp(CmpKind::Ne | CmpKind::Gt | CmpKind::Ugt, a, b)
            if const_i64(func, b) == Some(0) =>
        {
            Some((unwrap_cast_only(func, a), true))
        }
        Op::Cmp(CmpKind::Ne | CmpKind::Lt | CmpKind::Ult, a, b)
            if const_i64(func, a) == Some(0) =>
        {
            Some((unwrap_cast_only(func, b), true))
        }
        Op::Cmp(CmpKind::Eq, a, b) if const_i64(func, b) == Some(0) => {
            Some((unwrap_cast_only(func, a), false))
        }
        Op::Cmp(CmpKind::Eq, a, b) if const_i64(func, a) == Some(0) => {
            Some((unwrap_cast_only(func, b), false))
        }
        _ => Some((core, true)),
    }
}

fn unwrap_zero_guard_gamma(func: &Function, expr: NodeId) -> Option<(NodeId, NodeId)> {
    let Op::Project { owner: g, index } = func.nodes[expr].op else {
        return None;
    };
    let Op::Gamma { pred, branches, .. } = &func.nodes[g].op else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }
    let (tested, zero_goes_br0) = match_zero_norm_guard(func, *pred)?;
    let (zero_br, cont_br) = if zero_goes_br0 {
        (branches[0], branches[1])
    } else {
        (branches[1], branches[0])
    };
    if !is_pure_passthrough(func, &func.regions[zero_br]) {
        return None;
    }
    let zero_res = *func.regions[zero_br].results.get(index)?;
    let resolved_zero = resolve_gamma_arg_chain(func, zero_res);
    if !matches!(func.nodes[resolved_zero].op, Op::ConstF32(0)) {
        return None;
    }
    let has_side_effects = func.regions[cont_br].nodes.iter().any(|&nid| {
        matches!(
            func.nodes[nid].op,
            Op::Theta { .. }
                | Op::Store { .. }
                | Op::Load { .. }
                | Op::HostEffect { .. }
                | Op::Alloc { .. }
                | Op::Free { .. }
        )
    });
    if has_side_effects {
        return None;
    }
    let cont_res = *func.regions[cont_br].results.get(index)?;
    Some((tested, cont_res))
}

fn matches_pair_i32_to_f32(
    func: &Function,
    a: NodeId,
    b: NodeId,
    n1_out: NodeId,
    n2_out: NodeId,
) -> bool {
    (is_i32_to_f32(func, a, n1_out) && is_i32_to_f32(func, b, n2_out))
        || (is_i32_to_f32(func, a, n2_out) && is_i32_to_f32(func, b, n1_out))
}

fn is_cosine3_f32_epilogue(
    func: &Function,
    ret: NodeId,
    dot_out: NodeId,
    n1_out: NodeId,
    n2_out: NodeId,
) -> Option<(bool, bool)> {
    let (zero_guard, div_node) = if let Some((t1, r1)) = unwrap_zero_guard_gamma(func, ret) {
        let (t2, r2) = unwrap_zero_guard_gamma(func, r1)?;
        if !((t1 == n1_out && t2 == n2_out) || (t1 == n2_out && t2 == n1_out)) {
            return None;
        }
        (true, r2)
    } else {
        (false, ret)
    };
    let Op::Div(num, den) = func.nodes[div_node].op else {
        return None;
    };
    if !is_i32_to_f32(func, num, dot_out) {
        return None;
    }
    match func.nodes[den].op {
        Op::FSqrt(prod) => {
            let Op::Mul(a, b) = func.nodes[prod].op else {
                return None;
            };
            matches_pair_i32_to_f32(func, a, b, n1_out, n2_out).then_some((zero_guard, true))
        }
        Op::Mul(l, r) => {
            let (Op::FSqrt(s1), Op::FSqrt(s2)) = (&func.nodes[l].op, &func.nodes[r].op) else {
                return None;
            };
            matches_pair_i32_to_f32(func, *s1, *s2, n1_out, n2_out).then_some((zero_guard, false))
        }
        _ => None,
    }
}

fn unwrap_unsigned_cast(func: &Function, mut nid: NodeId) -> NodeId {
    for _ in 0..8 {
        if let Op::Cast { val, to, signed } = func.nodes[nid].op
            && (!signed || !matches!(to, ElemTy::I8 | ElemTy::I16))
        {
            nid = val;
        } else {
            break;
        }
    }
    nid
}

fn classify_xor_popcnt_body(
    func: &Function,
    iv: &IvSpec,
    tb_acc: NodeId,
    next_acc: NodeId,
    buf_a: u8,
    buf_b: u8,
    elem_ty: ElemTy,
) -> Option<TwoBufReduceOp> {
    let rhs = match_add_acc(func, next_acc, tb_acc)?;
    if dag_references_node(func, rhs, tb_acc) {
        return None;
    }
    let pc = unwrap_unsigned_cast(func, rhs);
    let Op::Popcnt(inner) = func.nodes[pc].op else {
        return None;
    };
    let Op::BitXor(x, y) = func.nodes[unwrap_unsigned_cast(func, inner)].op else {
        return None;
    };
    let b1 = match_iv_load_buf(func, iv, x)?;
    let b2 = match_iv_load_buf(func, iv, y)?;
    if !((b1 == buf_a && b2 == buf_b) || (b1 == buf_b && b2 == buf_a)) {
        return None;
    }
    match elem_ty {
        ElemTy::U64 => Some(TwoBufReduceOp::XorPopcntU64),
        ElemTy::U8 => Some(TwoBufReduceOp::XorPopcntU8),
        _ => None,
    }
}

fn classify_fp_body(
    func: &Function,
    iv: &IvSpec,
    tb_acc: NodeId,
    next_acc: NodeId,
    buf_a: u8,
    buf_b: u8,
    elem_ty: ElemTy,
) -> Option<TwoBufReduceOp> {
    let (m1, m2) = match func.nodes[next_acc].op {
        Op::Fma(a, b, c) if c == tb_acc => (a, b),
        Op::Add(a, b) => {
            let rhs = if a == tb_acc {
                b
            } else if b == tb_acc {
                a
            } else {
                return None;
            };
            let Op::Mul(x, y) = func.nodes[rhs].op else {
                return None;
            };
            (x, y)
        }
        _ => return None,
    };
    if dag_references_node(func, m1, tb_acc) || dag_references_node(func, m2, tb_acc) {
        return None;
    }
    match elem_ty {
        ElemTy::F32 => {
            match classify_pair_mul_or_subsq(
                func,
                iv,
                m1,
                m2,
                buf_a,
                buf_b,
                false,
                match_iv_load_buf,
            )? {
                PairReduceShape::Mul => Some(TwoBufReduceOp::F32FmaDot),
                PairReduceShape::SubSq => Some(TwoBufReduceOp::F32L2Sq),
            }
        }
        ElemTy::F64 => {
            match classify_pair_mul_or_subsq(
                func,
                iv,
                m1,
                m2,
                buf_a,
                buf_b,
                false,
                match_iv_load_buf,
            )? {
                PairReduceShape::Mul => Some(TwoBufReduceOp::F64FmaDot),
                PairReduceShape::SubSq => Some(TwoBufReduceOp::F64L2Sq),
            }
        }
        ElemTy::U16 => {
            if let Some(shape) =
                classify_pair_mul_or_subsq(func, iv, m1, m2, buf_a, buf_b, false, match_bf16_load)
            {
                return Some(match shape {
                    PairReduceShape::Mul => TwoBufReduceOp::Bf16FmaDot,
                    PairReduceShape::SubSq => TwoBufReduceOp::Bf16L2Sq,
                });
            }
            match classify_pair_mul_or_subsq(func, iv, m1, m2, buf_a, buf_b, false, match_f16_load)?
            {
                PairReduceShape::Mul => Some(TwoBufReduceOp::F16FmaDot),
                PairReduceShape::SubSq => Some(TwoBufReduceOp::F16L2Sq),
            }
        }
        _ => None,
    }
}

fn detect_i32_epilogue(
    func: &Function,
    loc: &ThetaLoc,
    acc_slot: usize,
) -> Option<TwoBufPostEpilogue> {
    let acc_out = find_root_acc_node(func, loc, acc_slot)?;
    let root = &func.regions[func.root_region];
    if root.results.len() != 1 {
        return None;
    }
    let ret = root.results[0];
    if unwrap_cast_only(func, ret) == acc_out && func.nodes[ret].ty == ElemTy::I32 {
        return Some(TwoBufPostEpilogue::IdentityI32);
    }
    match func.nodes[ret].op {
        Op::Neg(v) if unwrap_cast_only(func, v) == acc_out && func.nodes[ret].ty == ElemTy::I32 => {
            Some(TwoBufPostEpilogue::NegI32)
        }
        Op::Sub(z, v)
            if const_i64(func, z) == Some(0)
                && unwrap_cast_only(func, v) == acc_out
                && func.nodes[ret].ty == ElemTy::I32 =>
        {
            Some(TwoBufPostEpilogue::NegI32)
        }
        Op::Cast {
            val,
            to: ElemTy::F32,
            signed: true,
        } if unwrap_cast_only(func, val) == acc_out => Some(TwoBufPostEpilogue::I32ToF32),
        Op::Cast {
            val,
            to: ElemTy::F32,
            signed: true,
        } if matches!(func.nodes[val].op, Op::Neg(v) if unwrap_cast_only(func, v) == acc_out)
            || matches!(func.nodes[val].op, Op::Sub(z, v) if const_i64(func, z) == Some(0) && unwrap_cast_only(func, v) == acc_out) =>
        {
            Some(TwoBufPostEpilogue::NegI32ToF32)
        }
        Op::Neg(v) if is_i32_to_f32(func, v, acc_out) => Some(TwoBufPostEpilogue::I32ToF32Neg),
        _ => None,
    }
}

fn detect_u64_epilogue(
    func: &Function,
    loc: &ThetaLoc,
    acc_slot: usize,
) -> Option<TwoBufPostEpilogue> {
    let acc_out = find_root_acc_node(func, loc, acc_slot)?;
    let root = &func.regions[func.root_region];
    if root.results.len() != 1 {
        return None;
    }
    let ret = root.results[0];
    (unwrap_cast_only(func, ret) == acc_out).then_some(TwoBufPostEpilogue::IdentityU64)
}

fn detect_fp_epilogue(
    func: &Function,
    loc: &ThetaLoc,
    acc_slot: usize,
    acc_ty: ElemTy,
) -> Option<TwoBufPostEpilogue> {
    let acc_out = find_root_acc_node(func, loc, acc_slot)?;
    let root = &func.regions[func.root_region];
    if root.results.len() != 1 {
        return None;
    }
    let ret = root.results[0];
    let (id_epi, neg_epi) = if acc_ty == ElemTy::F64 {
        (TwoBufPostEpilogue::IdentityF64, TwoBufPostEpilogue::NegF64)
    } else {
        (TwoBufPostEpilogue::IdentityF32, TwoBufPostEpilogue::NegF32)
    };
    if ret == acc_out {
        return Some(id_epi);
    }
    match func.nodes[ret].op {
        Op::Neg(v) if v == acc_out => Some(neg_epi),
        Op::Sub(z, v)
            if acc_ty == ElemTy::F32
                && matches!(func.nodes[z].op, Op::ConstF32(bits) if bits == 0x8000_0000)
                && v == acc_out =>
        {
            Some(neg_epi)
        }
        Op::Sub(z, v)
            if acc_ty == ElemTy::F64
                && matches!(func.nodes[z].op, Op::ConstF64(bits) if bits == 0x8000_0000_0000_0000)
                && v == acc_out =>
        {
            Some(neg_epi)
        }
        _ => None,
    }
}

/// Ensures `acc_slots` and `buf` indices are self-consistent when constructing
/// or validating a [`TwoBufReduceSpec`].
#[must_use]
pub fn validate_twobuf_reduce_spec(spec: &TwoBufReduceSpec) -> bool {
    let distinct_accs: BTreeSet<usize> = spec.acc_slots.iter().copied().collect();
    spec.buf_a != spec.buf_b
        && distinct_accs.len() == spec.acc_slots.len()
        && (!spec.op.is_fp_assoc() || spec.allow_fp_assoc)
}
