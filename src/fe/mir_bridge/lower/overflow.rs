//! Overflow-flag lowering for checked MIR binary arithmetic, including 64-bit `MulWithOverflow`.

use super::FnEmit;
use crate::ir::host_effect::MIR_OPAQUE_OVERFLOW;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionId, RegionKind};

use super::super::MirBinOp;
use super::place_host::emit_host_val_and_barrier_raw;
use crate::fe::FrontendError;

/// Emits pure RVSDG nodes computing the boolean overflow flag for `(kind, ty, a, b)`.
pub(super) fn compute_overflow_flag(
    func: &mut Function,
    region: RegionId,
    kind: MirBinOp,
    ty: ElemTy,
    (a, b): (NodeId, NodeId),
    permissive: bool,
    mem: &mut NodeId,
) -> Result<NodeId, FrontendError> {
    if ty.bits() < 64 && !ty.is_float() {
        return Ok(compute_narrow_overflow(func, region, kind, ty, a, b));
    }
    if ty == ElemTy::U64 {
        if kind == MirBinOp::AddOv {
            let sum = func.op(region, ElemTy::U64, Op::Add(a, b));
            return Ok(func.cmp(region, CmpKind::Ult, sum, a));
        }
        if kind == MirBinOp::SubOv {
            return Ok(func.cmp(region, CmpKind::Ult, a, b));
        }
        if kind == MirBinOp::MulOv {
            return Ok(mul_ov_u64(func, region, a, b, mem));
        }
    }
    if ty == ElemTy::I64 {
        if matches!(kind, MirBinOp::AddOv | MirBinOp::SubOv) {
            return Ok(add_sub_ov_i64(func, region, kind, a, b));
        }
        if kind == MirBinOp::MulOv {
            return Ok(mul_ov_i64(func, region, a, b, mem));
        }
    }
    if permissive {
        return Ok(emit_host_val_and_barrier_raw(
            func,
            region,
            ElemTy::Bool,
            MIR_OPAQUE_OVERFLOW,
            vec![a, b],
            mem,
        ));
    }
    Err(FrontendError::new(format!(
        "unmodeled overflow check ({kind:?}, {ty:?}) in strict mode"
    )))
}

fn compute_narrow_overflow(
    func: &mut Function,
    region: RegionId,
    kind: MirBinOp,
    ty: ElemTy,
    a: NodeId,
    b: NodeId,
) -> NodeId {
    let a64 = func.op(
        region,
        ElemTy::I64,
        Op::Cast {
            val: a,
            to: ElemTy::I64,
            signed: ty.is_signed(),
        },
    );
    let b64 = func.op(
        region,
        ElemTy::I64,
        Op::Cast {
            val: b,
            to: ElemTy::I64,
            signed: ty.is_signed(),
        },
    );
    let wide = match kind {
        MirBinOp::AddOv => func.op(region, ElemTy::I64, Op::Add(a64, b64)),
        MirBinOp::SubOv => func.op(region, ElemTy::I64, Op::Sub(a64, b64)),
        _ => func.op(region, ElemTy::I64, Op::Mul(a64, b64)),
    };
    let dom = ty.natural_domain();
    let min_c = func.ci(region, ElemTy::I64, dom.lo as i64);
    let max_c = func.ci(region, ElemTy::I64, dom.hi as i64);
    let lt = func.cmp(region, CmpKind::Lt, wide, min_c);
    let gt = func.cmp(region, CmpKind::Gt, wide, max_c);
    func.op(region, ElemTy::Bool, Op::BitOr(lt, gt))
}

fn add_sub_ov_i64(
    func: &mut Function,
    region: RegionId,
    kind: MirBinOp,
    a: NodeId,
    b: NodeId,
) -> NodeId {
    let z = func.ci(region, ElemTy::I64, 0);
    let i64_max = func.ci(region, ElemTy::I64, i64::MAX);
    let i64_min = func.ci(region, ElemTy::I64, i64::MIN);
    let pos_b = func.cmp(region, CmpKind::Gt, b, z);
    let neg_b = func.cmp(region, CmpKind::Lt, b, z);
    let b_pos = func.op(
        region,
        ElemTy::I64,
        Op::Select {
            cond: pos_b,
            t_val: b,
            f_val: z,
        },
    );
    let b_neg = func.op(
        region,
        ElemTy::I64,
        Op::Select {
            cond: neg_b,
            t_val: b,
            f_val: z,
        },
    );
    let (hi_cond, hi_lim, lo_cond, lo_lim) = if kind == MirBinOp::AddOv {
        (
            pos_b,
            func.op(region, ElemTy::I64, Op::Sub(i64_max, b_pos)),
            neg_b,
            func.op(region, ElemTy::I64, Op::Sub(i64_min, b_neg)),
        )
    } else {
        (
            neg_b,
            func.op(region, ElemTy::I64, Op::Add(i64_max, b_neg)),
            pos_b,
            func.op(region, ElemTy::I64, Op::Add(i64_min, b_pos)),
        )
    };
    let a_gt_hi = func.cmp(region, CmpKind::Gt, a, hi_lim);
    let ov_hi = func.op(region, ElemTy::Bool, Op::BitAnd(hi_cond, a_gt_hi));
    let a_lt_lo = func.cmp(region, CmpKind::Lt, a, lo_lim);
    let ov_lo = func.op(region, ElemTy::Bool, Op::BitAnd(lo_cond, a_lt_lo));
    func.op(region, ElemTy::Bool, Op::BitOr(ov_hi, ov_lo))
}

fn new_gamma_mem_ab(
    func: &mut Function,
    parent: RegionId,
    branch_idx: usize,
    ty: ElemTy,
) -> (RegionId, NodeId, NodeId, NodeId) {
    let br = func.new_region(
        parent,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx,
        },
    );
    let br_mem = func.add_region_arg(br, ElemTy::MemToken, None);
    let br_a = func.add_region_arg(br, ty, None);
    let br_b = func.add_region_arg(br, ty, None);
    (br, br_mem, br_a, br_b)
}

fn push_guarded_div(
    func: &mut Function,
    reg: RegionId,
    mem: NodeId,
    ty: ElemTy,
    num: i64,
    denom: NodeId,
    guard_cmp: CmpKind,
    guard_rhs: i64,
) -> (NodeId, NodeId) {
    let rhs_c = func.ci(reg, ty, guard_rhs);
    let guard_cond = func.cmp(reg, guard_cmp, denom, rhs_c);
    let sa = func.op(
        reg,
        ElemTy::MemToken,
        Op::SafetyAssert {
            mem,
            cond: guard_cond,
            kind: ObligationKind::DivZero,
        },
    );
    let num_c = func.ci(reg, ty, num);
    let q = func.op(reg, ty, Op::Div(num_c, denom));
    func.bind_proof_guard(reg, q, sa);
    (sa, q)
}

fn mul_ov_u64(
    func: &mut Function,
    region: RegionId,
    a: NodeId,
    b: NodeId,
    mem: &mut NodeId,
) -> NodeId {
    let z = func.ci(region, ElemTy::U64, 0);
    let pred = func.cmp(region, CmpKind::Ugt, b, z);

    let (br0, br0_mem, _, _) = new_gamma_mem_ab(func, region, 0, ElemTy::U64);
    let ov0 = func.ci(br0, ElemTy::Bool, 0);
    func.set_results(br0, vec![br0_mem, ov0]);

    let (br1, br1_mem, br1_a, br1_b) = new_gamma_mem_ab(func, region, 1, ElemTy::U64);
    let (sa, lim) = push_guarded_div(
        func,
        br1,
        br1_mem,
        ElemTy::U64,
        u64::MAX as i64,
        br1_b,
        CmpKind::Ugt,
        0,
    );
    let ov1 = func.cmp(br1, CmpKind::Ugt, br1_a, lim);
    func.set_results(br1, vec![sa, ov1]);

    emit_gamma_mem_bool(func, region, pred, vec![*mem, a, b], br0, br1, mem)
}

fn mul_ov_i64(
    func: &mut Function,
    region: RegionId,
    a: NodeId,
    b: NodeId,
    mem: &mut NodeId,
) -> NodeId {
    let z = func.ci(region, ElemTy::I64, 0);
    let pred_pos = func.cmp(region, CmpKind::Gt, b, z);

    // branch_idx 1: b > 0 (dr.lo = 1, never 0 or -1).
    let br_pos = build_i64_mul_div_branch(func, region, 1, CmpKind::Gt, 0, i64::MAX, i64::MIN);

    // branch_idx 0: b <= 0, split on b < -1 vs b in {0, -1}.
    let (br_nonpos, mut np_mem, np_a, np_b) = new_gamma_mem_ab(func, region, 0, ElemTy::I64);
    let m1 = func.ci(br_nonpos, ElemTy::I64, -1);
    let pred_lt_m1 = func.cmp(br_nonpos, CmpKind::Lt, np_b, m1);

    // Inner branch_idx 0: b in {-1, 0} -> overflows iff (b == -1 && a == i64::MIN).
    let (br_zm1, zm_mem, zm_a, zm_b) = new_gamma_mem_ab(func, br_nonpos, 0, ElemTy::I64);
    let zm_m1 = func.ci(br_zm1, ElemTy::I64, -1);
    let zm_min = func.ci(br_zm1, ElemTy::I64, i64::MIN);
    let is_m1 = func.cmp(br_zm1, CmpKind::Eq, zm_b, zm_m1);
    let is_min = func.cmp(br_zm1, CmpKind::Eq, zm_a, zm_min);
    let f_val = func.ci(br_zm1, ElemTy::Bool, 0);
    let ov_zm1 = func.op(
        br_zm1,
        ElemTy::Bool,
        Op::Select {
            cond: is_m1,
            t_val: is_min,
            f_val,
        },
    );
    func.set_results(br_zm1, vec![zm_mem, ov_zm1]);

    // Inner branch_idx 1: b < -1 (dr.hi = -2, never 0 or -1).
    let br_lt_m1 =
        build_i64_mul_div_branch(func, br_nonpos, 1, CmpKind::Lt, -1, i64::MIN, i64::MAX);

    let ov_nonpos = emit_gamma_mem_bool(
        func,
        br_nonpos,
        pred_lt_m1,
        vec![np_mem, np_a, np_b],
        br_zm1,
        br_lt_m1,
        &mut np_mem,
    );
    func.set_results(br_nonpos, vec![np_mem, ov_nonpos]);

    emit_gamma_mem_bool(
        func,
        region,
        pred_pos,
        vec![*mem, a, b],
        br_nonpos,
        br_pos,
        mem,
    )
}

fn build_i64_mul_div_branch(
    func: &mut Function,
    parent: RegionId,
    branch_idx: usize,
    guard_cmp: CmpKind,
    guard_rhs: i64,
    pos_a_num: i64,
    neg_a_num: i64,
) -> RegionId {
    let (br, br_mem, br_a, br_b) = new_gamma_mem_ab(func, parent, branch_idx, ElemTy::I64);
    let (sa, hi_lim) = push_guarded_div(
        func,
        br,
        br_mem,
        ElemTy::I64,
        pos_a_num,
        br_b,
        guard_cmp,
        guard_rhs,
    );
    let lo_num = func.ci(br, ElemTy::I64, neg_a_num);
    let lo_lim = func.op(br, ElemTy::I64, Op::Div(lo_num, br_b));
    func.bind_proof_guard(br, lo_lim, sa);
    let z = func.ci(br, ElemTy::I64, 0);
    let pos_a = func.cmp(br, CmpKind::Gt, br_a, z);
    let ov_hi = func.cmp(br, CmpKind::Gt, br_a, hi_lim);
    let ov_lo = func.cmp(br, CmpKind::Lt, br_a, lo_lim);
    let ov = func.op(
        br,
        ElemTy::Bool,
        Op::Select {
            cond: pos_a,
            t_val: ov_hi,
            f_val: ov_lo,
        },
    );
    func.set_results(br, vec![sa, ov]);
    br
}

fn emit_gamma_mem_bool(
    func: &mut Function,
    region: RegionId,
    pred: NodeId,
    inputs: Vec<NodeId>,
    br0: RegionId,
    br1: RegionId,
    mem: &mut NodeId,
) -> NodeId {
    let gamma = func.op(
        region,
        ElemTy::MemToken,
        Op::Gamma {
            pred,
            inputs,
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::MemToken, ElemTy::Bool],
        },
    );
    *mem = func.op(
        region,
        ElemTy::MemToken,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    func.op(
        region,
        ElemTy::Bool,
        Op::Project {
            owner: gamma,
            index: 1,
        },
    )
}
