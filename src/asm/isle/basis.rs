//! Orthogonal declarative ISLE vector rule basis and lane-group matchers.

use crate::ir::{AluKind, CmpKind, Function, NodeId, Op, SafetyWitness};

use super::patterns::{ISLE_RULES, IslePattern, SelectedClass, node_domain, op_to_alu};
use super::simd::infer_expr_domain;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecBasisKind {
    BroadcastArg,
    BroadcastConst,
    BroadcastMem,
    LoadContiguous,
    LoadExtend,
    LoadReverseShuffle,
    StripAnd255,
    FoldMaxNegAbs,
    FoldSubSignCmp,
    FoldXorBlend,
    AluShiftImm,
    AluBinary,
    UnaryAbs,
    UnaryNeg,
    CmpXorZeroEq,
    CmpUltOneEq,
    CmpMask,
    CmpBool,
    SelectMask,
    CastIdentity,
    MersenneRem,
    BarrettDiv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VecBasisRule {
    pub name: &'static str,
    pub kind: VecBasisKind,
    pub cost_pattern: IslePattern,
    pub commutes: bool,
}

const fn r(n: &'static str, k: VecBasisKind, p: IslePattern, c: bool) -> VecBasisRule {
    VecBasisRule {
        name: n,
        kind: k,
        cost_pattern: p,
        commutes: c,
    }
}

use AluKind::{Abs, Add, And, Shl, Sub};
use IslePattern as IP;
use VecBasisKind::*;

pub const VEC_BASIS_RULES: &[VecBasisRule] = &[
    r("vec_broadcast_arg", BroadcastArg, IP::Broadcast, false),
    r("vec_broadcast_const", BroadcastConst, IP::Broadcast, false),
    r("vec_broadcast_mem", BroadcastMem, IP::Broadcast, false),
    r("vec_load_contiguous", LoadContiguous, IP::Load, false),
    r("vec_load_extend", LoadExtend, IP::LoadNarrowExtend, false),
    r(
        "vec_load_reverse_shuffle",
        LoadReverseShuffle,
        IP::Shuffle,
        false,
    ),
    r("vec_strip_and_255", StripAnd255, IP::Alu(And), true),
    r("vec_fold_max_neg_abs", FoldMaxNegAbs, IP::Alu(Abs), true),
    r("vec_fold_sub_sign_cmp", FoldSubSignCmp, IP::Cmp, false),
    r("vec_fold_xor_blend", FoldXorBlend, IP::Select, true),
    r("vec_alu_shift_imm", AluShiftImm, IP::Alu(Shl), false),
    r("vec_alu_binary", AluBinary, IP::Alu(Add), true),
    r("vec_unary_abs", UnaryAbs, IP::Alu(Abs), false),
    r("vec_unary_neg", UnaryNeg, IP::Alu(Sub), false),
    r("vec_cmp_xor_zero_eq", CmpXorZeroEq, IP::Cmp, true),
    r("vec_cmp_ult_one_eq", CmpUltOneEq, IP::Cmp, false),
    r("vec_cmp_mask", CmpMask, IP::Cmp, false),
    r("vec_cmp_bool", CmpBool, IP::Cmp, false),
    r("vec_select_mask", SelectMask, IP::Select, false),
    r("vec_cast_identity", CastIdentity, IP::Cast, false),
    r("vec_mersenne_rem", MersenneRem, IP::MersenneRem, false),
    r("vec_barrett_div", BarrettDiv, IP::BarrettDiv, false),
];

#[must_use]
pub const fn rule_basis_bytes() -> usize {
    std::mem::size_of_val(ISLE_RULES) + std::mem::size_of_val(VEC_BASIS_RULES)
}

pub(super) fn clamp_shift_u8(sh: i64, bits: u8) -> u8 {
    let max = i64::from(bits.saturating_sub(1));
    if sh < 0 {
        0
    } else if sh > max {
        max as u8
    } else {
        sh as u8
    }
}

pub(super) fn comm_op_tag(op: &Op) -> (u8, u16) {
    match op {
        Op::ConstInt(_) | Op::ConstF32(_) | Op::ConstF64(_) => (4, 0),
        Op::RegionArg { index, .. } => (3, *index as u16),
        Op::Load { buf, .. } => (2, u16::from(*buf)),
        Op::Shl(..) => (1, 1),
        Op::Shr(..) => (1, 2),
        Op::Ushr(..) => (1, 3),
        Op::Mul(..) => (1, 4),
        Op::Add(..) => (1, 5),
        Op::Sub(..) => (1, 6),
        Op::BitAnd(..) => (1, 7),
        Op::BitOr(..) => (1, 8),
        Op::BitXor(..) => (1, 9),
        Op::Neg(..) => (1, 10),
        Op::Abs(..) => (1, 11),
        Op::Cast { .. } => (1, 12),
        _ => (0, 0),
    }
}

pub(super) fn collect_same_binary(
    func: &Function,
    ids: &[NodeId],
) -> Option<(AluKind, Vec<NodeId>, Vec<NodeId>)> {
    let (ak, _, _) = op_to_alu(&func.nodes[ids[0]].op)?;
    let comm = matches!(
        ak,
        AluKind::Add
            | AluKind::Mul
            | AluKind::And
            | AluKind::Or
            | AluKind::Xor
            | AluKind::Min
            | AluKind::Max
    );
    let mut lhs = Vec::with_capacity(ids.len());
    let mut rhs = Vec::with_capacity(ids.len());
    for &id in ids {
        let (oak, mut a, mut b) = op_to_alu(&func.nodes[id].op)?;
        if oak != ak {
            return None;
        }
        if comm && comm_op_tag(&func.nodes[a].op) > comm_op_tag(&func.nodes[b].op) {
            std::mem::swap(&mut a, &mut b);
        }
        lhs.push(a);
        rhs.push(b);
    }
    Some((ak, lhs, rhs))
}

pub(super) fn collect_same_unary(func: &Function, ids: &[NodeId]) -> Option<Vec<NodeId>> {
    let tag = std::mem::discriminant(&func.nodes[ids[0]].op);
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        let op = &func.nodes[id].op;
        if std::mem::discriminant(op) != tag {
            return None;
        }
        match *op {
            Op::Abs(a) | Op::Neg(a) | Op::BitNot(a) => out.push(a),
            _ => return None,
        }
    }
    Some(out)
}

pub(super) fn collect_same_cmp(
    func: &Function,
    ids: &[NodeId],
    kind: CmpKind,
) -> Option<(Vec<NodeId>, Vec<NodeId>)> {
    ids.iter()
        .map(|&id| match func.nodes[id].op {
            Op::Cmp(ok, a, b) if ok == kind => Some((a, b)),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(|pairs| pairs.into_iter().unzip())
}

pub(super) fn collect_same_select(
    func: &Function,
    ids: &[NodeId],
) -> Option<(Vec<NodeId>, Vec<NodeId>, Vec<NodeId>)> {
    let mut cs = Vec::with_capacity(ids.len());
    let mut ts = Vec::with_capacity(ids.len());
    let mut fs = Vec::with_capacity(ids.len());
    for &id in ids {
        let Op::Select { cond, t_val, f_val } = func.nodes[id].op else {
            return None;
        };
        cs.push(cond);
        ts.push(t_val);
        fs.push(f_val);
    }
    Some((cs, ts, fs))
}

pub(super) fn uniform_const(func: &Function, ids: &[NodeId]) -> Option<i64> {
    let Op::ConstInt(c) = func.nodes[*ids.first()?].op else {
        return None;
    };
    ids.iter()
        .all(|&id| func.nodes[id].op == Op::ConstInt(c))
        .then_some(c)
}

pub(super) fn is_neg_pair(func: &Function, lhs: &[NodeId], rhs: &[NodeId]) -> bool {
    let chk = |a: &[NodeId], b: &[NodeId]| {
        a.iter().zip(b).all(|(&x, &y)| match func.nodes[y].op {
            Op::Neg(i) => i == x,
            Op::Sub(z, i) => i == x && func.nodes[z].op == Op::ConstInt(0),
            _ => false,
        })
    };
    chk(lhs, rhs) || chk(rhs, lhs)
}

pub(super) fn signed_lane_bounds(class: SelectedClass) -> Option<(i128, i128)> {
    match class {
        SelectedClass::VecI16x16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
        SelectedClass::VecI32x8 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        SelectedClass::VecI64x4 => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        _ => None,
    }
}

pub(super) fn is_bool_zero_one_node(
    func: &Function,
    safety: Option<&SafetyWitness>,
    nid: NodeId,
) -> bool {
    let d = node_domain(func, safety, func.root_region, nid);
    if !d.is_empty() && d.lo >= 0 && d.hi <= 1 {
        return true;
    }
    match func.nodes[nid].op {
        Op::Cmp(..) => true,
        Op::Cast { val, .. } => matches!(func.nodes[val].op, Op::Cmp(..)),
        Op::Select { cond, t_val, f_val } => {
            matches!(func.nodes[cond].op, Op::Cmp(..))
                && func.nodes[t_val].op == Op::ConstInt(1)
                && func.nodes[f_val].op == Op::ConstInt(0)
        }
        _ => false,
    }
}

pub(super) fn is_sign_mask_node(
    func: &Function,
    safety: Option<&SafetyWitness>,
    nid: NodeId,
    depth: u8,
) -> bool {
    let d = node_domain(func, safety, func.root_region, nid);
    if !d.is_empty() && d.lo >= -1 && d.hi <= 0 {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match func.nodes[nid].op {
        Op::Shr(val, sh) => {
            let bits = i64::from(func.nodes[val].ty.bits().max(1));
            matches!(func.nodes[sh].op, Op::ConstInt(c) if c >= bits - 1)
        }
        Op::Sub(z, x) => {
            func.nodes[z].op == Op::ConstInt(0) && is_bool_zero_one_node(func, safety, x)
        }
        Op::Neg(x) => is_bool_zero_one_node(func, safety, x),
        Op::BitAnd(a, b) | Op::BitOr(a, b) | Op::BitXor(a, b) => {
            is_sign_mask_node(func, safety, a, depth - 1)
                && is_sign_mask_node(func, safety, b, depth - 1)
        }
        _ => false,
    }
}

pub(super) fn try_extract_sub_sign_cmp(
    func: &Function,
    safety: Option<&SafetyWitness>,
    ids: &[NodeId],
    class: SelectedClass,
) -> Option<(CmpKind, Vec<NodeId>, Vec<NodeId>)> {
    let (lane_min, lane_max) = signed_lane_bounds(class)?;
    let (AluKind::Shr, val_ids, sh_ids) = collect_same_binary(func, ids)? else {
        return None;
    };
    if uniform_const(func, &sh_ids)? < i64::from(class.lane_bits().saturating_sub(1)) {
        return None;
    }
    let (ak, lhs_ids, rhs_ids) = collect_same_binary(func, &val_ids)?;
    let rc = uniform_const(func, &rhs_ids);
    let (kind, a_ids, b_ids, sub_one) =
        if (ak == AluKind::Sub && rc == Some(1)) || (ak == AluKind::Add && rc == Some(-1)) {
            let (AluKind::Sub, a_ids, b_ids) = collect_same_binary(func, &lhs_ids)? else {
                return None;
            };
            (CmpKind::Le, a_ids, b_ids, true)
        } else if ak == AluKind::Sub {
            (CmpKind::Lt, lhs_ids, rhs_ids, false)
        } else {
            return None;
        };
    let adj = i128::from(sub_one);
    for (&a, &b) in a_ids.iter().zip(&b_ids) {
        let da = infer_expr_domain(func, safety, a);
        let db = infer_expr_domain(func, safety, b);
        if da.is_empty()
            || db.is_empty()
            || da.lo - db.hi - adj < lane_min
            || da.hi - db.lo > lane_max
        {
            return None;
        }
    }
    Some((kind, a_ids, b_ids))
}

pub(super) fn try_extract_le_pair(
    func: &Function,
    safety: Option<&SafetyWitness>,
    ids: &[NodeId],
    class: SelectedClass,
) -> Option<(Vec<NodeId>, Vec<NodeId>)> {
    if let Some((CmpKind::Le, a_ids, b_ids)) = try_extract_sub_sign_cmp(func, safety, ids, class) {
        return Some((a_ids, b_ids));
    }
    if class != SelectedClass::VecU8x32
        && let Some((a_ids, b_ids)) = collect_same_cmp(func, ids, CmpKind::Le)
        && !func.nodes[a_ids[0]].ty.is_unsigned()
    {
        return Some((a_ids, b_ids));
    }
    None
}

pub(super) fn is_synth_vec_imm(class: SelectedClass, imm: i64) -> bool {
    if imm == 0 {
        return true;
    }
    if class == SelectedClass::VecU8x32 {
        return (imm as u8) == 0xFF;
    }
    let mask = match class {
        SelectedClass::VecI16x16 => 0xFFFFu64,
        SelectedClass::VecI32x8 => 0xFFFF_FFFFu64,
        SelectedClass::VecI64x4 => u64::MAX,
        _ => return false,
    };
    let uval = (imm as u64) & mask;
    let inv = (!uval) & mask;
    uval == 0
        || uval == mask
        || (uval & uval.wrapping_add(1)) == 0
        || (inv != 0 && (inv & inv.wrapping_add(1)) == 0)
        || uval.is_power_of_two()
}
