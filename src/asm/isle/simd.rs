//! Unrolled SIMD lane-group vectorization and vector register recoloring.

use std::collections::{BTreeMap, BTreeSet};

use crate::asm::target::TargetCpu;
use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op,
    PhysReg, RegClass, RegMap, SafetyWitness, ValueDomain,
};

use super::lower_regions::build_lowered_function;
use super::patterns::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass,
    flip_cmp_kind, node_domain,
};
use super::simd_match::match_vec_group;

#[derive(Clone)]
pub(super) struct PackedOutput {
    out_buf: u8,
    pub(super) lane_roots: Vec<NodeId>,
}

#[derive(Clone)]
struct PackedPattern {
    class: SelectedClass,
    lanes: usize,
    outputs: Vec<PackedOutput>,
    is_counted_loop: bool,
}

pub(super) fn try_select_unrolled_lane(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    cpu: TargetCpu,
) -> Option<LoweredFunction> {
    let pat = detect_unrolled_lane_pattern(func, safety, profile, cpu)?;
    lower_unrolled_simd(func, safety, map, profile, &pat)
}

fn detect_unrolled_lane_pattern(
    func: &Function,
    safety: Option<&SafetyWitness>,
    profile: ArchProfile,
    cpu: TargetCpu,
) -> Option<PackedPattern> {
    let root = &func.regions[func.root_region];
    if func.bufs.is_empty() {
        return None;
    }
    let mut stores_by_buf: BTreeMap<u8, Vec<(i64, NodeId, NodeId)>> = BTreeMap::new();
    for &nid in &root.nodes {
        let node = &func.nodes[nid];
        if matches!(
            node.op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Div(..) | Op::Rem(..)
        ) {
            return None;
        }
        if let Op::Store { buf, idx, val, .. } = node.op {
            let Op::ConstInt(lane) = func.nodes[idx].op else {
                return None;
            };
            stores_by_buf.entry(buf).or_default().push((lane, val, nid));
        }
    }
    if !(1..=2).contains(&stores_by_buf.len()) {
        return None;
    }
    let mut outputs = Vec::with_capacity(stores_by_buf.len());
    let mut store_nids = Vec::new();
    let mut lanes = 0usize;
    let mut out_ty = ElemTy::I64;
    for (&out_buf, entries) in &stores_by_buf {
        let mut sorted = entries.clone();
        sorted.sort_by_key(|e| e.0);
        let cur_lanes = sorted.len();
        if !matches!(cur_lanes, 4 | 8 | 16 | 32) {
            return None;
        }
        for (expected, &(lane, _, _)) in sorted.iter().enumerate() {
            if lane != expected as i64 {
                return None;
            }
        }
        let cur_ty = func.bufs[usize::from(out_buf)].elem_ty;
        if outputs.is_empty() {
            lanes = cur_lanes;
            out_ty = cur_ty;
        } else if cur_lanes != lanes || cur_ty.bytes() != out_ty.bytes() {
            return None;
        }
        for &(_, _, sid) in &sorted {
            store_nids.push(sid);
        }
        outputs.push(PackedOutput {
            out_buf,
            lane_roots: sorted.into_iter().map(|e| e.1).collect(),
        });
    }

    let mut all_nodes = Vec::new();
    let mut visited = BTreeSet::new();
    for out in &outputs {
        for &r in &out.lane_roots {
            collect_dag_nodes(func, r, &mut visited, &mut all_nodes);
        }
    }

    let mut inferred: BTreeMap<NodeId, ValueDomain> = BTreeMap::new();
    for &nid in &all_nodes {
        let dom = infer_node_domain(func, safety, nid, &inferred);
        inferred.insert(nid, dom);
    }

    let is_out_buf = |id: u8| outputs.iter().any(|o| o.out_buf == id);
    let mut fits_u8 = outputs.iter().all(|o| {
        matches!(
            func.bufs[usize::from(o.out_buf)].elem_ty,
            ElemTy::U8 | ElemTy::I8
        )
    });
    let mut fits_i16 = outputs.iter().all(|o| {
        matches!(
            func.bufs[usize::from(o.out_buf)].elem_ty,
            ElemTy::U8 | ElemTy::I8 | ElemTy::I16 | ElemTy::U16
        )
    });
    let mut uses_shift_or_mul = false;

    for &nid in &all_nodes {
        let node = &func.nodes[nid];
        let dom = inferred
            .get(&nid)
            .copied()
            .unwrap_or_else(|| node_domain(func, safety, func.root_region, nid));
        if matches!(
            node.op,
            Op::Shl(..) | Op::Shr(..) | Op::Ushr(..) | Op::Mul(..)
        ) {
            uses_shift_or_mul = true;
        }
        if !dom.is_empty() {
            if dom.lo < 0 || dom.hi > 255 {
                fits_u8 = false;
            }
            if dom.lo < i128::from(i16::MIN) || dom.hi > i128::from(i16::MAX) {
                fits_i16 = false;
            }
        } else {
            fits_u8 = false;
            fits_i16 = false;
        }
    }

    let in_u8 = func
        .bufs
        .iter()
        .all(|b| matches!(b.elem_ty, ElemTy::U8 | ElemTy::I8));
    let in_fits_i16 = func
        .bufs
        .iter()
        .all(|b| is_out_buf(b.id) || b.elem_ty.bits() <= 16);
    let in_elem_ty = func
        .bufs
        .iter()
        .filter(|b| !is_out_buf(b.id))
        .map(|b| b.elem_ty)
        .max_by_key(|t| t.bits())
        .unwrap_or(out_ty);
    let has_i64_in = func
        .bufs
        .iter()
        .any(|b| matches!(b.elem_ty, ElemTy::I64 | ElemTy::U64));
    let mut candidates = Vec::new();
    if out_ty.is_float() && lanes == 16 && matches!(profile, ArchProfile::X86_64Avx512) {
        candidates.push(SelectedClass::VecF32x16);
    }
    if ((in_u8 && fits_u8) || matches!(out_ty, ElemTy::U8 | ElemTy::I8))
        && !uses_shift_or_mul
        && matches!(lanes, 8 | 16 | 32)
    {
        candidates.push(SelectedClass::VecU8x32);
    }
    if (in_u8 && (fits_i16 || fits_u8) && matches!(lanes, 8 | 16 | 32))
        || (in_fits_i16 && matches!(out_ty, ElemTy::I16 | ElemTy::U16) && matches!(lanes, 8 | 16))
        || (in_fits_i16 && matches!(out_ty, ElemTy::U8 | ElemTy::I8) && matches!(lanes, 8 | 16))
    {
        candidates.push(SelectedClass::VecI16x16);
    }
    let i64_to_u16_fits = matches!(out_ty, ElemTy::U16 | ElemTy::I16)
        && has_i64_in
        && lanes == 8
        && outputs.iter().all(|o| {
            let oty = func.bufs[usize::from(o.out_buf)].elem_ty;
            o.lane_roots.iter().all(|&r| {
                let check_id = match func.nodes[r].op {
                    Op::Cast { val, .. } => val,
                    _ => r,
                };
                let d = inferred
                    .get(&check_id)
                    .copied()
                    .unwrap_or_else(|| node_domain(func, safety, func.root_region, check_id));
                let hi = if oty == ElemTy::I16 {
                    i128::from(i16::MAX)
                } else {
                    i128::from(u16::MAX)
                };
                !d.is_empty() && d.lo >= 0 && d.hi <= hi
            })
        });
    if (matches!(out_ty, ElemTy::I64 | ElemTy::U64) && matches!(lanes, 4 | 8))
        || (matches!(out_ty, ElemTy::I32 | ElemTy::U32) && lanes == 8 && has_i64_in)
        || i64_to_u16_fits
    {
        candidates.push(SelectedClass::VecI64x4);
    }
    if matches!(out_ty, ElemTy::I32 | ElemTy::U32) && lanes == 8 && !has_i64_in {
        candidates.push(SelectedClass::VecI32x8);
    }
    let mut loop_cands = vec![super::cost::LoopCandidate {
        class: SelectedClass::Scalar64,
        unroll: 1,
    }];
    for c in candidates {
        loop_cands.push(super::cost::LoopCandidate {
            class: c,
            unroll: 1,
        });
    }
    let mut cost_nodes = all_nodes;
    cost_nodes.extend(store_nids);
    let chosen = super::cost::select_best_loop_class_for_profile(
        func,
        &cost_nodes,
        in_elem_ty,
        out_ty,
        &loop_cands,
        profile,
        cpu,
    )?;
    if !chosen.class.is_vec() {
        return None;
    }
    let class = chosen.class;

    Some(PackedPattern {
        class,
        lanes,
        outputs,
        is_counted_loop: false,
    })
}

pub(super) fn infer_expr_domain(
    func: &Function,
    safety: Option<&SafetyWitness>,
    nid: NodeId,
) -> ValueDomain {
    let mut visited = BTreeSet::new();
    let mut order = Vec::new();
    collect_dag_nodes(func, nid, &mut visited, &mut order);
    let mut memo = BTreeMap::new();
    for &id in &order {
        let dom = infer_node_domain(func, safety, id, &memo);
        memo.insert(id, dom);
    }
    memo.get(&nid)
        .copied()
        .unwrap_or_else(|| node_domain(func, safety, func.root_region, nid))
}

pub(super) fn infer_node_domain(
    func: &Function,
    safety: Option<&SafetyWitness>,
    nid: NodeId,
    memo: &BTreeMap<NodeId, ValueDomain>,
) -> ValueDomain {
    let base = node_domain(func, safety, func.root_region, nid);
    let get = |id: NodeId| -> ValueDomain {
        memo.get(&id)
            .copied()
            .unwrap_or_else(|| node_domain(func, safety, func.root_region, id))
    };
    let op_dom = match func.nodes[nid].op {
        Op::ConstInt(c) => ValueDomain::exact(func.nodes[nid].ty.cast_i128(i128::from(c))),
        Op::Load { buf, .. } => func.bufs[usize::from(buf)].domain,
        Op::Add(a, b) => {
            let (da, db) = (get(a), get(b));
            ValueDomain::range(da.lo.saturating_add(db.lo), da.hi.saturating_add(db.hi))
        }
        Op::Sub(a, b) => {
            let (da, db) = (get(a), get(b));
            ValueDomain::range(da.lo.saturating_sub(db.hi), da.hi.saturating_sub(db.lo))
        }
        Op::Mul(a, b) => {
            let (da, db) = (get(a), get(b));
            if !da.is_empty() && !db.is_empty() {
                let p0 = da.lo.saturating_mul(db.lo);
                let p1 = da.lo.saturating_mul(db.hi);
                let p2 = da.hi.saturating_mul(db.lo);
                let p3 = da.hi.saturating_mul(db.hi);
                ValueDomain::range(p0.min(p1).min(p2).min(p3), p0.max(p1).max(p2).max(p3))
            } else {
                base
            }
        }
        Op::Abs(a) => {
            let da = get(a);
            if da.lo >= 0 {
                da
            } else if da.hi <= 0 {
                ValueDomain::range(da.hi.saturating_neg(), da.lo.saturating_neg())
            } else {
                ValueDomain::range(0, da.lo.saturating_abs().max(da.hi.saturating_abs()))
            }
        }
        Op::Neg(a) => {
            let da = get(a);
            ValueDomain::range(da.hi.saturating_neg(), da.lo.saturating_neg())
        }
        Op::Shr(a, b) => {
            let (da, db) = (get(a), get(b));
            if db.lo == db.hi && (0..64).contains(&db.lo) {
                ValueDomain::range(da.lo >> db.lo, da.hi >> db.lo)
            } else {
                base
            }
        }
        Op::Ushr(a, b) => {
            let (da, db) = (get(a), get(b));
            if da.lo >= 0 && db.lo == db.hi && (0..64).contains(&db.lo) {
                ValueDomain::range(da.lo >> db.lo, da.hi >> db.lo)
            } else {
                base
            }
        }
        Op::BitAnd(a, b) => {
            let (da, db) = (get(a), get(b));
            if da.lo >= -1 && da.hi <= 0 && db.lo >= -1 && db.hi <= 0 {
                ValueDomain::range(-1, 0)
            } else if da.lo >= 0 && db.lo >= -1 && db.hi <= 0 {
                ValueDomain::range(0, da.hi)
            } else if db.lo >= 0 && da.lo >= -1 && da.hi <= 0 {
                ValueDomain::range(0, db.hi)
            } else if da.lo >= 0 && db.lo >= 0 {
                ValueDomain::range(0, da.hi.min(db.hi))
            } else if db.lo == db.hi && db.lo >= 0 {
                ValueDomain::range(0, db.lo)
            } else if da.lo >= 0
                && (func.nodes[nid].ty.is_unsigned() || da.hi <= i128::from(i64::MAX))
            {
                ValueDomain::range(0, da.hi)
            } else if db.lo >= 0
                && (func.nodes[nid].ty.is_unsigned() || db.hi <= i128::from(i64::MAX))
            {
                ValueDomain::range(0, db.hi)
            } else {
                base
            }
        }
        Op::BitXor(a, b) => {
            let (da, db) = (get(a), get(b));
            if da.lo >= 0 && da.hi <= 255 && db.lo >= 0 && db.hi <= 255 {
                ValueDomain::range(0, 255)
            } else {
                base
            }
        }
        Op::Cmp(..) => ValueDomain::range(0, 1),
        Op::Cast { val, to, .. } => {
            let dv = get(val);
            let nat = to.natural_domain();
            if !dv.is_empty() && dv.lo >= nat.lo && dv.hi <= nat.hi {
                dv
            } else {
                nat
            }
        }
        Op::Min(a, b) => {
            let (da, db) = (get(a), get(b));
            ValueDomain::range(da.lo.min(db.lo), da.hi.min(db.hi))
        }
        Op::Max(a, b) => {
            let (da, db) = (get(a), get(b));
            ValueDomain::range(da.lo.max(db.lo), da.hi.max(db.hi))
        }
        Op::Select { cond, t_val, f_val } => {
            if let Some(clamped) = infer_select_clamp_domain(func, cond, t_val, f_val, &get) {
                clamped
            } else {
                let (dt, df) = (get(t_val), get(f_val));
                ValueDomain::range(dt.lo.min(df.lo), dt.hi.max(df.hi))
            }
        }
        _ => base,
    };
    ValueDomain::range(base.lo.max(op_dom.lo), base.hi.min(op_dom.hi))
}

fn is_clamp_var_expr(func: &Function, nid: NodeId, var: NodeId, depth: u8) -> bool {
    if nid == var {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match func.nodes[nid].op {
        Op::Cast { val, .. } => is_clamp_var_expr(func, val, var, depth - 1),
        Op::Select {
            cond, t_val, f_val, ..
        } => {
            if let Op::Cmp(_, a, b) = func.nodes[cond].op {
                (a == var || b == var)
                    && (is_clamp_var_expr(func, t_val, var, depth - 1)
                        || is_clamp_var_expr(func, f_val, var, depth - 1))
            } else {
                false
            }
        }
        _ => false,
    }
}

fn infer_select_clamp_domain(
    func: &Function,
    cond: NodeId,
    t_val: NodeId,
    f_val: NodeId,
    get: &impl Fn(NodeId) -> ValueDomain,
) -> Option<ValueDomain> {
    let Op::Cmp(ck, a, b) = func.nodes[cond].op else {
        return None;
    };
    let (norm_ck, var, bound_node) = match (&func.nodes[a].op, &func.nodes[b].op) {
        (_, Op::ConstInt(_)) => (ck, a, b),
        (Op::ConstInt(_), _) => (flip_cmp_kind(ck), b, a),
        _ => return None,
    };
    let Op::ConstInt(c) = func.nodes[bound_node].op else {
        return None;
    };
    let (is_upper, inner) = match (norm_ck, &func.nodes[t_val].op, &func.nodes[f_val].op) {
        (CmpKind::Gt | CmpKind::Ge, Op::ConstInt(tc), _) if *tc == c => (true, f_val),
        (CmpKind::Lt | CmpKind::Le, _, Op::ConstInt(fc)) if *fc == c => (true, t_val),
        (CmpKind::Lt | CmpKind::Le, Op::ConstInt(tc), _) if *tc == c => (false, f_val),
        (CmpKind::Gt | CmpKind::Ge, _, Op::ConstInt(fc)) if *fc == c => (false, t_val),
        _ => return None,
    };
    if !is_clamp_var_expr(func, inner, var, 2) {
        return None;
    }
    let di = get(inner);
    let c_val = func.nodes[bound_node].ty.cast_i128(i128::from(c));
    if is_upper {
        Some(ValueDomain::range(di.lo.min(c_val), di.hi.min(c_val)))
    } else {
        Some(ValueDomain::range(di.lo.max(c_val), di.hi.max(c_val)))
    }
}

pub(super) fn collect_dag_nodes(
    func: &Function,
    nid: NodeId,
    visited: &mut BTreeSet<NodeId>,
    out: &mut Vec<NodeId>,
) {
    if !visited.insert(nid) {
        return;
    }
    let mut ops = Vec::new();
    func.nodes[nid].op.operands(&mut ops);
    for &child in &ops {
        collect_dag_nodes(func, child, visited, out);
    }
    out.push(nid);
}

#[derive(Clone, Copy)]
pub(super) struct SimdLowerEnv<'a> {
    pub(super) func: &'a Function,
    pub(super) safety: Option<&'a SafetyWitness>,
    pub(super) map: &'a RegMap,
}

pub(super) type LoadCacheKey = (u8, Option<NodeId>, bool, i32, u8, bool, SelectedClass);

#[derive(Default)]
pub(super) struct VecBuildCtx {
    pub(super) next_vec: u8,
    pub(super) memo: Vec<(Vec<NodeId>, bool, PhysReg)>,
    pub(super) load_cache: BTreeMap<LoadCacheKey, PhysReg>,
    pub(super) hoisted_consts: BTreeMap<i64, PhysReg>,
    pub(super) instrs: Vec<LoweredInstr>,
}

impl VecBuildCtx {
    pub(super) fn alloc_vec(&mut self) -> Option<PhysReg> {
        let idx = self.next_vec;
        self.next_vec = self.next_vec.checked_add(1)?;
        Some(PhysReg::vec(idx))
    }

    pub(super) fn emit(&mut self, op: LoweredOp, class: SelectedClass, src: Option<NodeId>) {
        self.instrs.push(LoweredInstr::from_op(op, class, src));
    }

    pub(super) fn alu(
        &mut self,
        class: SelectedClass,
        elem_ty: ElemTy,
        kind: AluKind,
        lhs: PhysReg,
        rhs: MachineOperand,
        src: Option<NodeId>,
    ) -> Option<PhysReg> {
        let dst = self.alloc_vec()?;
        let op = LoweredOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            elem_ty,
        };
        self.emit(op, class, src);
        Some(dst)
    }
}

fn visit_operand_vec_mut(op: &mut MachineOperand, f: &mut impl FnMut(&mut PhysReg)) {
    match op {
        MachineOperand::Reg(r) if r.class == RegClass::Vec => f(r),
        MachineOperand::Mem { index: Some(r), .. } if r.class == RegClass::Vec => f(r),
        _ => {}
    }
}

pub(super) fn visit_lowered_op_vecs_mut(op: &mut LoweredOp, mut f: impl FnMut(&mut PhysReg, bool)) {
    let mut touch = |r: &mut PhysReg, is_def: bool| {
        if r.class == RegClass::Vec {
            f(r, is_def);
        }
    };
    match op {
        LoweredOp::Mov { dst, src } | LoweredOp::Broadcast { dst, src, .. } => {
            visit_operand_vec_mut(src, &mut |r| touch(r, false));
            touch(dst, true);
        }
        LoweredOp::Load { dst, idx, .. } | LoweredOp::LoadExtend { dst, idx, .. } => {
            if let Some(r) = idx {
                touch(r, false);
            }
            touch(dst, true);
        }
        LoweredOp::Store { idx, src, .. } => {
            if let Some(r) = idx {
                touch(r, false);
            }
            touch(src, false);
        }
        LoweredOp::StorePack { idx, lhs, rhs, .. } => {
            for r in idx
                .iter_mut()
                .chain(std::iter::once(lhs))
                .chain(rhs.iter_mut())
            {
                touch(r, false);
            }
        }
        LoweredOp::SliceLen { dst, .. } | LoweredOp::SpillLoad { dst, .. } => touch(dst, true),
        LoweredOp::BranchIf { cond: r, .. } | LoweredOp::SpillStore { src: r, .. } => {
            touch(r, false)
        }
        LoweredOp::Alu { dst, lhs, rhs, .. }
        | LoweredOp::Cmp { dst, lhs, rhs, .. }
        | LoweredOp::SimdMulI64Lo32 { dst, lhs, rhs, .. } => {
            touch(lhs, false);
            visit_operand_vec_mut(rhs, &mut |r| touch(r, false));
            touch(dst, true);
        }
        LoweredOp::Unary { dst, src, .. }
        | LoweredOp::Cast { dst, src, .. }
        | LoweredOp::BarrettDiv { dst, src, .. }
        | LoweredOp::MersenneRem { dst, src, .. }
        | LoweredOp::BranchlessLsbXor { dst, src, .. } => {
            touch(src, false);
            touch(dst, true);
        }
        LoweredOp::Select {
            dst,
            cond: a,
            t_val: b,
            f_val: c,
            ..
        }
        | LoweredOp::Fma { dst, a, b, c } => {
            for r in [a, b, c] {
                touch(r, false);
            }
            touch(dst, true);
        }
        LoweredOp::Shuffle { dst, lhs, rhs, .. } => {
            touch(lhs, false);
            touch(rhs, false);
            touch(dst, true);
        }
        LoweredOp::TrapIf { lhs, rhs, .. } | LoweredOp::CmpBranch { lhs, rhs, .. } => {
            touch(lhs, false);
            visit_operand_vec_mut(rhs, &mut |r| touch(r, false));
        }
        LoweredOp::Ret { vals } => vals.iter_mut().for_each(|r| touch(r, false)),
        LoweredOp::HostBarrier { args, dst, .. } => {
            args.iter_mut().for_each(|r| touch(r, false));
            if let Some(d) = dst {
                touch(d, true);
            }
        }
        LoweredOp::SimdHReduceSum {
            dst,
            src,
            tmp,
            tmp2,
            ..
        } => {
            touch(dst, true);
            touch(src, false);
            touch(tmp, true);
            touch(tmp2, true);
        }
        LoweredOp::SimdConstMask { dst, lhs, .. } => {
            touch(lhs, false);
            touch(dst, true);
        }
        LoweredOp::Prefetch { .. } | LoweredOp::Jump { .. } | LoweredOp::VZeroUpper => {}
    }
}

pub(super) fn visit_machine_op_vecs_mut(op: &mut MachineOp, mut f: impl FnMut(&mut PhysReg)) {
    let mut on_r = |r: &mut PhysReg| {
        if r.class == RegClass::Vec {
            f(r);
        }
    };
    match op {
        MachineOp::Mov { dst, src } => {
            on_r(dst);
            visit_operand_vec_mut(src, &mut on_r);
        }
        MachineOp::Alu { dst, lhs, rhs, .. } | MachineOp::Cmp { dst, lhs, rhs, .. } => {
            on_r(dst);
            on_r(lhs);
            visit_operand_vec_mut(rhs, &mut on_r);
        }
        MachineOp::Select {
            dst,
            cond: a,
            t_val: b,
            f_val: c,
            ..
        }
        | MachineOp::SimdFma { dst, a, b, c, .. } => {
            for r in [dst, a, b, c] {
                on_r(r);
            }
        }
        MachineOp::Load { dst, idx, .. } => {
            on_r(dst);
            visit_operand_vec_mut(idx, &mut on_r);
        }
        MachineOp::Store { idx, src, .. } => {
            visit_operand_vec_mut(idx, &mut on_r);
            on_r(src);
        }
        MachineOp::SimdPack { dst, lhs, rhs, .. }
        | MachineOp::SimdShuffle { dst, lhs, rhs, .. } => {
            for r in [dst, lhs, rhs] {
                on_r(r);
            }
        }
        MachineOp::SimdBroadcast { dst, src, .. }
        | MachineOp::BarrettMulShift { dst, src, .. }
        | MachineOp::MersenneFold { dst, src, .. } => {
            on_r(dst);
            on_r(src);
        }
        MachineOp::SimdBroadcastConst { dst: r, .. }
        | MachineOp::BranchIf { cond: r, .. }
        | MachineOp::SpillStore { src: r, .. }
        | MachineOp::SpillLoad { dst: r, .. }
        | MachineOp::StackArgLoad { dst: r, .. } => on_r(r),
        MachineOp::CmpBranch { lhs, rhs, .. } => {
            on_r(lhs);
            visit_operand_vec_mut(rhs, &mut on_r);
        }
        MachineOp::Ret { vals } => vals.iter_mut().for_each(&mut on_r),
        MachineOp::HostBarrier { args, dst, .. } => {
            args.iter_mut().for_each(&mut on_r);
            if let Some(d) = dst {
                on_r(d);
            }
        }
        MachineOp::SimdConstMask { dst, lhs, .. } => {
            on_r(dst);
            on_r(lhs);
        }
        MachineOp::Jump { .. } | MachineOp::NopMarker => {}
    }
}

fn recolor_vec_chunk(
    func: &Function,
    instrs: &mut [LoweredInstr],
    max_vecs: u8,
    min_vec: u8,
    free_root: &mut [Option<usize>],
    seen_nodes: &mut BTreeSet<NodeId>,
) -> Option<()> {
    let root = &func.regions[func.root_region];
    let mut pos_in_root: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (idx, &nid) in root.nodes.iter().enumerate() {
        pos_in_root.insert(nid, idx);
    }
    let mut last_use_in_root: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut ops = Vec::new();
    for (idx, &nid) in root.nodes.iter().enumerate() {
        last_use_in_root.entry(nid).or_insert(idx);
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op in &ops {
            let entry = last_use_in_root.entry(op).or_insert(idx);
            *entry = (*entry).max(idx);
        }
    }
    for &res in &root.results {
        last_use_in_root.insert(res, usize::MAX);
    }

    let mut chunk_nodes: Vec<NodeId> = Vec::new();
    let mut def_idx: BTreeMap<u8, usize> = BTreeMap::new();
    let mut last_use_idx: BTreeMap<u8, usize> = BTreeMap::new();
    let mut def_node: BTreeMap<u8, NodeId> = BTreeMap::new();
    for (idx, instr) in instrs.iter_mut().enumerate() {
        if let Some(nid) = instr.source_node
            && seen_nodes.contains(&nid)
        {
            instr.source_node = None;
        }
        let sn = instr.source_node;
        visit_lowered_op_vecs_mut(&mut instr.op, |r, is_def| {
            if is_def {
                def_idx.entry(r.index).or_insert(idx);
                last_use_idx.entry(r.index).or_insert(idx);
                if let Some(nid) = sn {
                    def_node.entry(r.index).or_insert(nid);
                    chunk_nodes.push(nid);
                }
            } else {
                let e = last_use_idx.entry(r.index).or_insert(idx);
                *e = (*e).max(idx);
            }
        });
    }

    let mut intervals: Vec<(usize, u8)> = def_idx.iter().map(|(&v, &d)| (d, v)).collect();
    intervals.sort_unstable();

    let mut free_instr = vec![0usize; usize::from(max_vecs)];
    let mut remap: BTreeMap<u8, u8> = BTreeMap::new();

    for (d, v) in intervals {
        let lu = last_use_idx[&v];
        let v_pos = def_node.get(&v).and_then(|n| pos_in_root.get(n).copied());
        let v_root_end = def_node
            .get(&v)
            .and_then(|n| last_use_in_root.get(n).copied());
        let chosen = (usize::from(min_vec)..usize::from(max_vecs)).find(|&p| {
            let instr_ok = free_instr[p] <= d;
            let root_ok = match (free_root[p], v_pos) {
                (Some(r_end), Some(np)) => r_end < np,
                _ => true,
            };
            instr_ok && root_ok
        })?;
        free_instr[chosen] = lu;
        if let Some(re) = v_root_end {
            free_root[chosen] = Some(free_root[chosen].map_or(re, |prev| prev.max(re)));
        }
        remap.insert(v, chosen as u8);
    }
    seen_nodes.extend(chunk_nodes);

    for instr in instrs.iter_mut() {
        visit_lowered_op_vecs_mut(&mut instr.op, |r, _| {
            if let Some(&p) = remap.get(&r.index) {
                r.index = p;
            }
        });
        visit_machine_op_vecs_mut(&mut instr.witness_op, |r| {
            if let Some(&p) = remap.get(&r.index) {
                r.index = p;
            }
        });
    }
    Some(())
}

fn lower_unrolled_simd(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    pat: &PackedPattern,
) -> Option<LoweredFunction> {
    let chunk = match pat.class {
        SelectedClass::VecI64x4 => 4usize,
        SelectedClass::VecI32x8 => 8usize,
        SelectedClass::VecI16x16 => 16usize,
        SelectedClass::VecU8x32 => pat.lanes.min(32),
        SelectedClass::VecF32x16 => 16usize,
        _ => return None,
    };
    let num_chunks = pat.lanes.div_ceil(chunk);
    let mut all_instrs = Vec::new();
    let max_vecs = profile.budget().max_vecs.saturating_sub(2) as u8;
    let x86_pinned = if matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512) {
        super::batch_0d1d_scalar::pin_scratch_abi_reg_map(func, map)
    } else {
        None
    };
    let eff_map = x86_pinned.as_ref().map_or(map, |(m, _)| m);

    let rewritten = if pat.class == SelectedClass::VecI64x4 {
        super::simd_ntt::rewrite_vec_i64_casts(func, &pat.outputs)
    } else {
        None
    };
    let eff_func = rewritten.as_ref().unwrap_or(func);
    let env = SimdLowerEnv {
        func: eff_func,
        safety,
        map: eff_map,
    };
    let mut free_root = vec![None::<usize>; usize::from(max_vecs)];
    let mut seen_nodes = BTreeSet::new();
    let first_out_ty = func.bufs[usize::from(pat.outputs[0].out_buf)].elem_ty;
    if pat.class == SelectedClass::VecI64x4
        && matches!(
            first_out_ty,
            ElemTy::I32 | ElemTy::U32 | ElemTy::I16 | ElemTy::U16
        )
        && pat.lanes == 8
    {
        let mut ctx = VecBuildCtx::default();
        let mut inferred = BTreeMap::new();
        let mut visited = BTreeSet::new();
        let mut order = Vec::new();
        for out in &pat.outputs {
            for &r in &out.lane_roots {
                collect_dag_nodes(func, r, &mut visited, &mut order);
            }
        }
        for &nid in &order {
            let dom = infer_node_domain(func, safety, nid, &inferred);
            inferred.insert(nid, dom);
        }
        for out in &pat.outputs {
            let out_ty = func.bufs[usize::from(out.out_buf)].elem_ty;
            let out_lo =
                match_vec_group(env, &mut ctx, &out.lane_roots[0..4], pat.class, 0, false)?;
            let out_hi =
                match_vec_group(env, &mut ctx, &out.lane_roots[4..8], pat.class, 4, false)?;
            let dst_nat = out_ty.natural_domain();
            let lo_bound = if out_ty == ElemTy::I16 { 0 } else { dst_nat.lo };
            let roots_fit_dst = out.lane_roots.iter().all(|&r| {
                let check_id = match func.nodes[r].op {
                    Op::Cast { val, .. } => val,
                    _ => r,
                };
                let d = inferred
                    .get(&check_id)
                    .copied()
                    .unwrap_or_else(|| node_domain(func, safety, func.root_region, check_id));
                !d.is_empty() && d.lo >= lo_bound && d.hi <= dst_nat.hi
            });
            if matches!(out_ty, ElemTy::I16 | ElemTy::U16) && !roots_fit_dst {
                return None;
            }
            let all_trunc_cast = matches!(out_ty, ElemTy::I32 | ElemTy::U32)
                && out
                    .lane_roots
                    .iter()
                    .all(|&r| matches!(func.nodes[r].op, Op::Cast { to, .. } if to == out_ty));
            let saturating = !roots_fit_dst && !all_trunc_cast;
            ctx.emit(
                LoweredOp::StorePack {
                    buf: out.out_buf,
                    idx: None,
                    disp: 0,
                    lhs: out_lo,
                    rhs: Some(out_hi),
                    src_ty: ElemTy::I64,
                    dst_ty: out_ty,
                    saturating,
                    lanes: 8,
                },
                pat.class,
                None,
            );
        }
        super::monoid_avx2::sched_vec_chunk(&mut ctx.instrs);
        recolor_vec_chunk(
            eff_func,
            &mut ctx.instrs,
            max_vecs,
            0,
            &mut free_root,
            &mut seen_nodes,
        )?;
        all_instrs.extend(ctx.instrs);
    } else {
        let (base_hoisted, next_hoist) = if num_chunks >= 2 {
            super::simd_ntt::hoist_unrolled_consts(
                eff_func,
                &pat.outputs,
                pat.class,
                chunk as u8,
                max_vecs,
                &mut all_instrs,
            )?
        } else {
            (BTreeMap::new(), 0)
        };
        for c_idx in 0..num_chunks {
            let start = c_idx * chunk;
            let end = (start + chunk).min(pat.lanes);
            if end - start < chunk && pat.class != SelectedClass::VecI16x16 {
                return None;
            }
            let mut ctx = VecBuildCtx::default();
            ctx.next_vec = next_hoist;
            ctx.hoisted_consts = base_hoisted.clone();
            for out in &pat.outputs {
                let out_ty = func.bufs[usize::from(out.out_buf)].elem_ty;
                let slice_roots = &out.lane_roots[start..end];
                let out_reg = match_vec_group(env, &mut ctx, slice_roots, pat.class, start, false)?;
                let disp = (start * usize::from(out_ty.bytes())) as i32;
                if pat.class == SelectedClass::VecI16x16
                    && matches!(out_ty, ElemTy::U8 | ElemTy::I8)
                {
                    let roots_u8_range = slice_roots.iter().all(|&r| {
                        let d = node_domain(func, safety, func.root_region, r);
                        !d.is_empty() && d.lo >= 0 && d.hi <= 255
                    });
                    let pack_dst_ty = if roots_u8_range { ElemTy::U8 } else { out_ty };
                    let saturating = !roots_u8_range;
                    ctx.emit(
                        LoweredOp::StorePack {
                            buf: out.out_buf,
                            idx: None,
                            disp,
                            lhs: out_reg,
                            rhs: None,
                            src_ty: ElemTy::I16,
                            dst_ty: pack_dst_ty,
                            saturating,
                            lanes: slice_roots.len() as u8,
                        },
                        pat.class,
                        slice_roots.first().copied(),
                    );
                } else {
                    ctx.emit(
                        LoweredOp::Store {
                            buf: out.out_buf,
                            idx: None,
                            disp,
                            src: out_reg,
                            elem_ty: out_ty,
                            vec_lanes: slice_roots.len() as u8,
                        },
                        pat.class,
                        slice_roots.first().copied(),
                    );
                }
            }
            super::monoid_avx2::sched_vec_chunk(&mut ctx.instrs);
            recolor_vec_chunk(
                eff_func,
                &mut ctx.instrs,
                max_vecs,
                next_hoist,
                &mut free_root,
                &mut seen_nodes,
            )?;
            all_instrs.extend(ctx.instrs);
        }
    }

    all_instrs.push(LoweredInstr::from_op(
        LoweredOp::Ret { vals: Vec::new() },
        pat.class,
        None,
    ));

    let mut block = LoweredBlock {
        id: 0,
        region: func.root_region,
        align16: false,
        is_loop_header: false,
        instrs: all_instrs,
    };

    let mut synced_map = eff_map.clone();
    synced_map.spills = 0;
    synced_map.hoisted_consts.clear();
    synced_map.loop_back_edges.clear();
    synced_map.assignments = super::batch_0d1d_scalar::root_arg_regs(func, eff_map);
    synced_map.peak_gprs = synced_map.buf_regs.len() + synced_map.assignments.len();
    let mut peak_vecs = 0usize;
    let mut seen_source_nodes: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
    for instr in &mut block.instrs {
        let mut w = instr.witness_op.clone();
        visit_machine_op_vecs_mut(&mut w, &mut |r: &mut PhysReg| {
            peak_vecs = peak_vecs.max(usize::from(r.index) + 1);
        });
        if let Some(nid) = instr.source_node {
            if func.nodes.get(nid).is_none() {
                instr.source_node = None;
                continue;
            }
            let dst_opt = match &instr.witness_op {
                MachineOp::Mov { dst, .. }
                | MachineOp::Alu { dst, .. }
                | MachineOp::Cmp { dst, .. }
                | MachineOp::Select { dst, .. }
                | MachineOp::Load { dst, .. }
                | MachineOp::SimdPack { dst, .. }
                | MachineOp::SimdBroadcast { dst, .. }
                | MachineOp::SimdBroadcastConst { dst, .. }
                | MachineOp::SimdShuffle { dst, .. }
                | MachineOp::BarrettMulShift { dst, .. }
                | MachineOp::MersenneFold { dst, .. }
                | MachineOp::SimdFma { dst, .. }
                | MachineOp::StackArgLoad { dst, .. } => Some(*dst),
                _ => None,
            };
            if let Some(dst) = dst_opt {
                if let Some(&prev_dst) = seen_source_nodes.get(&nid) {
                    if prev_dst != dst {
                        instr.source_node = None;
                    }
                } else {
                    seen_source_nodes.insert(nid, dst);
                    synced_map.assignments.insert(nid, dst);
                }
            }
        }
    }
    synced_map.peak_vecs = peak_vecs;
    let mut callee_saved = Vec::new();
    for &r in synced_map
        .buf_regs
        .values()
        .chain(synced_map.assignments.values())
    {
        if profile.is_callee_saved(r) && !callee_saved.contains(&r) {
            callee_saved.push(r);
        }
    }
    synced_map.callee_saved = callee_saved;

    Some(build_lowered_function(
        func,
        &synced_map,
        profile,
        pat.class,
        vec![block],
        Some(PackedSimdInfo {
            class: pat.class,
            lanes: pat.lanes as u8,
            block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
            is_counted_loop: pat.is_counted_loop,
        }),
        false,
    ))
}
