//! Shared CFG, `LoweredInstr`, root-expression, and `RegMap` sync helpers
//! for `batch_0d1d` lowering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegClass,
    RegMap, RegionId, SafetyWitness, ValueDomain,
};

use super::batch_0d1d::{BatchLoopSpec, InvRef};
use super::lower_regions::build_lowered_function;
use super::patterns::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass,
    flip_cmp_kind, node_domain,
};
use super::simd::{VecBuildCtx, infer_expr_domain, visit_machine_op_vecs_mut};
use super::u8x32_batch::recolor_chunk_above;

pub(super) const MAX_SAFE_GPR: u8 = 13;
pub(super) const MAX_SAFE_VEC: u8 = 13;

pub(super) fn alloc_safe_gpr(next_gpr: &mut u8) -> Option<PhysReg> {
    if *next_gpr == 9 {
        *next_gpr += 1;
    }
    if *next_gpr > MAX_SAFE_GPR {
        return None;
    }
    let r = PhysReg::gpr(*next_gpr);
    *next_gpr += 1;
    Some(r)
}

pub(super) fn root_arg_regs(func: &Function, map: &RegMap) -> BTreeMap<NodeId, PhysReg> {
    func.regions[func.root_region]
        .arguments
        .iter()
        .copied()
        .enumerate()
        .filter(|&(i, arg_id)| {
            func.params.get(i).and_then(|p| p.buf).is_none()
                && !func.nodes[arg_id].ty.is_mem_token()
        })
        .filter_map(|(_, arg_id)| map.assignments.get(&arg_id).map(|&r| (arg_id, r)))
        .collect()
}

pub(super) fn max_used_base_gpr(func: &Function, map: &RegMap) -> u8 {
    let mut used = map.all_buf_regs().map(|r| r.index + 1).max().unwrap_or(0);
    for &r in root_arg_regs(func, map).values() {
        used = used.max(r.index + 1);
    }
    used
}

pub(super) fn eval_root_node(
    func: &Function,
    blk: &mut LoweredBlock,
    nid: NodeId,
    dst: PhysReg,
    cache: &mut BTreeMap<NodeId, PhysReg>,
    next_gpr: &mut u8,
) -> Option<()> {
    if let Some(&cached) = cache.get(&nid) {
        if cached != dst {
            blk.mov_r(dst, cached);
        }
        return Some(());
    }
    match &func.nodes[nid].op {
        Op::ConstInt(c) => {
            blk.mov_i(dst, *c);
            return Some(());
        }
        Op::SliceLen(buf) => {
            blk.push_slice_len_of(func, dst, *buf, Some(nid));
            cache.insert(nid, dst);
            return Some(());
        }
        Op::Cast { val, to, .. } if !to.is_float() => {
            eval_root_node(func, blk, *val, dst, cache, next_gpr)?;
            cache.insert(nid, dst);
            return Some(());
        }
        Op::Min(a, b)
        | Op::Max(a, b)
        | Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::BitAnd(a, b) => {
            let ty = func.nodes[nid].ty;
            let kind = match &func.nodes[nid].op {
                Op::Min(..) => AluKind::Min,
                Op::Max(..) => AluKind::Max,
                Op::Add(..) => AluKind::Add,
                Op::Sub(..) => AluKind::Sub,
                Op::Mul(..) => AluKind::Mul,
                _ => {
                    if !matches!(ty, ElemTy::I64 | ElemTy::U64) {
                        return None;
                    }
                    AluKind::And
                }
            };
            let saved_gpr = *next_gpr;
            let ra = if let Some(&r) = cache.get(a) {
                r
            } else if cache.get(b) != Some(&dst) {
                let mut sub = cache.clone();
                eval_root_node(func, blk, *a, dst, &mut sub, next_gpr)?;
                *next_gpr = saved_gpr;
                dst
            } else {
                let t = alloc_safe_gpr(next_gpr)?;
                let mut sub = cache.clone();
                eval_root_node(func, blk, *a, t, &mut sub, next_gpr)?;
                t
            };
            let saved_after_a = *next_gpr;
            let rhs = if let Op::ConstInt(c) = func.nodes[*b].op {
                MachineOperand::Imm(c)
            } else if let Some(&r) = cache.get(b) {
                MachineOperand::Reg(r)
            } else {
                let t = alloc_safe_gpr(next_gpr)?;
                let mut sub = cache.clone();
                eval_root_node(func, blk, *b, t, &mut sub, next_gpr)?;
                MachineOperand::Reg(t)
            };
            *next_gpr = saved_after_a;
            blk.alu_s(
                kind,
                dst,
                ra,
                rhs,
                if matches!(kind, AluKind::And) {
                    ty
                } else {
                    ElemTy::I64
                },
            );
            *next_gpr = saved_gpr;
            cache.insert(nid, dst);
            return Some(());
        }
        Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
            let ty = func.nodes[nid].ty;
            if !matches!(ty, ElemTy::I64 | ElemTy::U64) {
                return None;
            }
            let Op::ConstInt(c) = func.nodes[*b].op else {
                return None;
            };
            if !(0..i64::from(ty.bits())).contains(&c) {
                return None;
            }
            let kind = match &func.nodes[nid].op {
                Op::Shl(..) => AluKind::Shl,
                Op::Shr(..) => AluKind::Shr,
                _ => AluKind::Ushr,
            };
            let saved_gpr = *next_gpr;
            let ra = if let Some(&r) = cache.get(a) {
                r
            } else {
                let mut sub = cache.clone();
                eval_root_node(func, blk, *a, dst, &mut sub, next_gpr)?;
                *next_gpr = saved_gpr;
                dst
            };
            blk.alu_s(kind, dst, ra, MachineOperand::Imm(c), ty);
            *next_gpr = saved_gpr;
            cache.insert(nid, dst);
            return Some(());
        }
        Op::Select { cond, t_val, f_val } => {
            let r_cond = alloc_safe_gpr(next_gpr)?;
            eval_root_node(func, blk, *cond, r_cond, cache, next_gpr)?;
            let mut eval_or_cached = |id: NodeId| -> Option<PhysReg> {
                if let Some(&r) = cache.get(&id) {
                    return Some(r);
                }
                let t = alloc_safe_gpr(next_gpr)?;
                eval_root_node(func, blk, id, t, cache, next_gpr)?;
                Some(t)
            };
            let (r_t, r_f) = (eval_or_cached(*t_val)?, eval_or_cached(*f_val)?);
            blk.emit(
                LoweredOp::Select {
                    dst,
                    cond: r_cond,
                    t_val: r_t,
                    f_val: r_f,
                    elem_ty: ElemTy::U64,
                    cond_is_mask: false,
                },
                SelectedClass::Scalar64,
                Some(nid),
            );
            cache.insert(nid, dst);
            return Some(());
        }
        Op::Cmp(ck, a, b) => {
            let ra = if let Some(&r) = cache.get(a) {
                r
            } else {
                let t = alloc_safe_gpr(next_gpr)?;
                eval_root_node(func, blk, *a, t, cache, next_gpr)?;
                t
            };
            let rhs = if let Op::ConstInt(c) = func.nodes[*b].op {
                MachineOperand::Imm(c)
            } else if let Some(&r) = cache.get(b) {
                MachineOperand::Reg(r)
            } else {
                let t = alloc_safe_gpr(next_gpr)?;
                eval_root_node(func, blk, *b, t, cache, next_gpr)?;
                MachineOperand::Reg(t)
            };
            blk.emit(
                LoweredOp::Cmp {
                    kind: *ck,
                    dst,
                    lhs: ra,
                    rhs,
                    elem_ty: ElemTy::U64,
                    mask_only: false,
                },
                SelectedClass::Scalar64,
                Some(nid),
            );
            cache.insert(nid, dst);
            return Some(());
        }
        _ => None,
    }
}

fn visit_op_gprs(op: &LoweredOp, mut f: impl FnMut(PhysReg)) {
    let mut touch = |r: PhysReg| {
        if r.class == RegClass::Gpr {
            f(r);
        }
    };
    let touch_m = |m: MachineOperand, touch: &mut dyn FnMut(PhysReg)| match m {
        MachineOperand::Reg(r) | MachineOperand::Mem { index: Some(r), .. } => touch(r),
        _ => {}
    };
    match op {
        LoweredOp::Mov { dst, src } | LoweredOp::Broadcast { dst, src, .. } => {
            touch(*dst);
            touch_m(*src, &mut touch);
        }
        LoweredOp::Load { dst, idx, .. } | LoweredOp::LoadExtend { dst, idx, .. } => {
            touch(*dst);
            if let Some(r) = *idx {
                touch(r);
            }
        }
        LoweredOp::Store { idx, src, .. } => {
            touch(*src);
            if let Some(r) = *idx {
                touch(r);
            }
        }
        LoweredOp::StorePack { idx, lhs, rhs, .. } => {
            if let Some(r) = *idx {
                touch(r);
            }
            touch(*lhs);
            if let Some(r) = *rhs {
                touch(r);
            }
        }
        LoweredOp::SliceLen { dst, .. } | LoweredOp::SpillLoad { dst, .. } => touch(*dst),
        LoweredOp::BranchIf { cond: r, .. } | LoweredOp::SpillStore { src: r, .. } => touch(*r),
        LoweredOp::Alu { dst, lhs, rhs, .. }
        | LoweredOp::Cmp { dst, lhs, rhs, .. }
        | LoweredOp::SimdMulI64Lo32 { dst, lhs, rhs, .. } => {
            touch(*dst);
            touch(*lhs);
            touch_m(*rhs, &mut touch);
        }
        LoweredOp::CmpBranch { lhs, rhs, .. } | LoweredOp::TrapIf { lhs, rhs, .. } => {
            touch(*lhs);
            touch_m(*rhs, &mut touch);
        }
        LoweredOp::Unary { dst, src, .. }
        | LoweredOp::Cast { dst, src, .. }
        | LoweredOp::BarrettDiv { dst, src, .. }
        | LoweredOp::MersenneRem { dst, src, .. }
        | LoweredOp::BranchlessLsbXor { dst, src, .. } => {
            touch(*dst);
            touch(*src);
        }
        LoweredOp::Select {
            dst: a,
            cond: b,
            t_val: c,
            f_val: d,
            ..
        }
        | LoweredOp::SimdHReduceSum {
            dst: a,
            src: b,
            tmp: c,
            tmp2: d,
            ..
        }
        | LoweredOp::Fma {
            dst: a,
            a: b,
            b: c,
            c: d,
        } => {
            for &r in &[a, b, c, d] {
                touch(*r);
            }
        }
        LoweredOp::Shuffle { dst, lhs, rhs, .. } => {
            for &r in &[dst, lhs, rhs] {
                touch(*r);
            }
        }
        LoweredOp::SimdConstMask { dst, lhs, .. } => {
            touch(*dst);
            touch(*lhs);
        }
        LoweredOp::Ret { vals } => vals.iter().copied().for_each(touch),
        LoweredOp::HostBarrier { args, dst, .. } => {
            args.iter().copied().for_each(&mut touch);
            if let Some(d) = *dst {
                touch(d);
            }
        }
        LoweredOp::Prefetch { .. } | LoweredOp::Jump { .. } | LoweredOp::VZeroUpper => {}
    }
}

pub(super) fn build_synced_function(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    primary_class: SelectedClass,
    blocks: Vec<LoweredBlock>,
    packed_info: Option<PackedSimdInfo>,
    has_theta: bool,
) -> LoweredFunction {
    build_synced_function_with_peaks(
        func,
        map,
        profile,
        primary_class,
        blocks,
        packed_info,
        has_theta,
        0,
        0,
        false,
    )
}

pub(crate) fn build_synced_function_with_peaks(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    primary_class: SelectedClass,
    blocks: Vec<LoweredBlock>,
    packed_info: Option<PackedSimdInfo>,
    has_theta: bool,
    min_peak_gprs: usize,
    min_peak_vecs: usize,
    sort_callee_saved: bool,
) -> LoweredFunction {
    let mut synced = map.clone();
    synced.spills = 0;
    synced.hot_spills = 0;
    synced.frame_bytes = 0;
    synced.stack_slots.clear();
    synced.hoisted_consts.clear();
    synced.loop_back_edges.clear();

    let mut kept = BTreeMap::new();
    for (i, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && let Some(&r) = map.assignments.get(&arg_id) {
            kept.insert(arg_id, r);
        }
    }
    synced.assignments = kept;

    let (mut peak_gprs, mut peak_vecs, mut callee_saved) =
        (min_peak_gprs, min_peak_vecs, Vec::new());
    let mut record_gpr = |r: PhysReg| {
        if r.class == RegClass::Gpr {
            peak_gprs = peak_gprs.max(usize::from(r.index) + 1);
            if profile.is_callee_saved(r) && !callee_saved.contains(&r) {
                callee_saved.push(r);
            }
        }
    };
    for r in synced
        .all_buf_regs()
        .chain(synced.assignments.values().copied())
    {
        record_gpr(r);
    }
    for blk in &blocks {
        for instr in &blk.instrs {
            visit_op_gprs(&instr.op, &mut record_gpr);
            let mut w = instr.witness_op.clone();
            visit_machine_op_vecs_mut(&mut w, &mut |r: &mut PhysReg| {
                peak_vecs = peak_vecs.max(usize::from(r.index) + 1);
            });
        }
    }
    if sort_callee_saved {
        callee_saved.sort_by_key(|r| r.index);
    }
    synced.peak_gprs = peak_gprs;
    synced.peak_vecs = peak_vecs;
    synced.callee_saved = callee_saved;

    build_lowered_function(
        func,
        &synced,
        profile,
        primary_class,
        blocks,
        packed_info,
        has_theta,
    )
}

const ABI_LOGICAL_GPRS: [u8; 6] = [4, 3, 2, 1, 5, 6];
const FREE_GPR_ORDER: [u8; 13] = [0, 7, 1, 3, 6, 2, 4, 5, 8, 10, 11, 12, 13];

pub(super) fn pin_scratch_abi_reg_map(
    func: &Function,
    map: &RegMap,
) -> Option<(RegMap, [bool; 14])> {
    #[derive(Clone, Copy)]
    enum AbiSlot {
        BufPtr(u8),
        BufLen(u8),
        Scalar(NodeId),
    }

    let mut entries: Vec<(AbiSlot, usize)> = Vec::new();
    let mut abi_idx = 0usize;
    for b_id in 0..func.bufs.len() {
        let key = b_id as u8;
        if map.buf_regs.contains_key(&key) {
            entries.push((AbiSlot::BufPtr(key), abi_idx));
            abi_idx += 1;
        }
        if func.bufs[b_id].known_len().is_none() && func.bufs[b_id].lanes == 0 {
            if map.buf_len_regs.contains_key(&key) {
                entries.push((AbiSlot::BufLen(key), abi_idx));
            }
            abi_idx += 1;
        }
    }
    for (i, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && map.assignments.contains_key(&arg_id) {
            entries.push((AbiSlot::Scalar(arg_id), abi_idx));
            abi_idx += 1;
        }
    }

    let mut pinned = map.clone();
    let mut used = [false; 14];
    for &(slot, idx) in &entries {
        if idx < ABI_LOGICAL_GPRS.len() {
            let g = ABI_LOGICAL_GPRS[idx];
            used[usize::from(g)] = true;
            let pr = PhysReg::gpr(g);
            match slot {
                AbiSlot::BufPtr(b_id) => {
                    pinned.buf_regs.insert(b_id, pr);
                }
                AbiSlot::BufLen(b_id) => {
                    pinned.buf_len_regs.insert(b_id, pr);
                }
                AbiSlot::Scalar(arg_id) => {
                    pinned.assignments.insert(arg_id, pr);
                }
            }
        }
    }
    for &(slot, idx) in &entries {
        if idx >= ABI_LOGICAL_GPRS.len() {
            let pr = alloc_free_gpr(&mut used)?;
            match slot {
                AbiSlot::BufPtr(b_id) => {
                    pinned.buf_regs.insert(b_id, pr);
                }
                AbiSlot::BufLen(b_id) => {
                    pinned.buf_len_regs.insert(b_id, pr);
                }
                AbiSlot::Scalar(arg_id) => {
                    pinned.assignments.insert(arg_id, pr);
                }
            }
        }
    }
    Some((pinned, used))
}

pub(super) fn alloc_free_gpr(used: &mut [bool; 14]) -> Option<PhysReg> {
    let g = *FREE_GPR_ORDER
        .iter()
        .find(|&&cand| !used[usize::from(cand)])?;
    used[usize::from(g)] = true;
    Some(PhysReg::gpr(g))
}

pub(super) fn unwrap_all_casts(func: &Function, mut nid: NodeId) -> NodeId {
    while let Op::Cast { val, .. } = func.nodes[nid].op {
        nid = val;
    }
    nid
}

pub(super) fn domain_of(
    func: &Function,
    safety: Option<&SafetyWitness>,
    region: RegionId,
    inferred: &BTreeMap<NodeId, ValueDomain>,
    nid: NodeId,
) -> ValueDomain {
    inferred
        .get(&nid)
        .copied()
        .unwrap_or_else(|| node_domain(func, safety, region, nid))
}

pub(super) fn fits_domain(d: ValueDomain, lo: i128, hi: i128) -> bool {
    !d.is_empty() && d.lo >= lo && d.hi <= hi
}

pub(super) fn emit_mask_u16(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    vec_elem: ElemTy,
    lanes: u8,
    src: PhysReg,
    hoisted_consts: &BTreeMap<i64, PhysReg>,
) -> Option<PhysReg> {
    let mask_reg = if let Some(&r) = hoisted_consts.get(&0xFFFF) {
        r
    } else {
        let r = ctx.alloc_vec()?;
        ctx.instrs.push(LoweredInstr::from_op(
            LoweredOp::Broadcast {
                dst: r,
                src: MachineOperand::Imm(0xFFFF),
                elem_ty: vec_elem,
                lanes,
            },
            class,
            None,
        ));
        r
    };
    let dst = ctx.alloc_vec()?;
    ctx.instrs.push(LoweredInstr::alu(
        class,
        AluKind::And,
        dst,
        src,
        MachineOperand::Reg(mask_reg),
        vec_elem,
        class.lane_bits(),
        None,
    ));
    Some(dst)
}

pub(super) fn push_store_pack_and_recolor(
    ctx: &mut VecBuildCtx,
    class: SelectedClass,
    out_buf: u8,
    disp: i32,
    lhs: PhysReg,
    rhs: Option<PhysReg>,
    src_ty: ElemTy,
    dst_ty: ElemTy,
    saturating: bool,
    lanes: u8,
    next_hoist: u8,
    template_instrs: &mut Vec<LoweredInstr>,
) -> Option<()> {
    ctx.instrs.push(LoweredInstr::from_op(
        LoweredOp::StorePack {
            buf: out_buf,
            idx: None,
            disp,
            lhs,
            rhs,
            src_ty,
            dst_ty,
            saturating,
            lanes,
        },
        class,
        None,
    ));
    for instr in &mut ctx.instrs {
        instr.source_node = None;
    }
    recolor_chunk_above(&mut ctx.instrs, next_hoist, MAX_SAFE_VEC, 0)?;
    template_instrs.extend(ctx.instrs.drain(..));
    Some(())
}

pub(super) fn is_u32_zext_safe(
    func: &Function,
    safety: Option<&SafetyWitness>,
    region: RegionId,
    inferred: &BTreeMap<NodeId, ValueDomain>,
    mut cur: NodeId,
) -> bool {
    while let Op::Cast { val, to, signed } = func.nodes[cur].op {
        let vd = domain_of(func, safety, region, inferred, val);
        if matches!(to, ElemTy::I64 | ElemTy::U64) {
            if signed && !fits_domain(vd, 0, i128::from(i32::MAX)) {
                return false;
            }
        } else {
            let nat = to.natural_domain();
            if (to.bytes() < func.nodes[val].ty.bytes() && !fits_domain(vd, nat.lo, nat.hi))
                || (to == ElemTy::I32 && !fits_domain(vd, 0, i128::from(i32::MAX)))
            {
                return false;
            }
        }
        cur = val;
    }
    let (inner_ty, inner_dom) = (
        func.nodes[cur].ty,
        domain_of(func, safety, region, inferred, cur),
    );
    matches!(inner_ty, ElemTy::U16 | ElemTy::U32)
        || (inner_ty == ElemTy::I32 && fits_domain(inner_dom, 0, i128::from(i32::MAX)))
        || (matches!(inner_ty, ElemTy::U64 | ElemTy::I64)
            && fits_domain(inner_dom, 0, i128::from(u32::MAX)))
}

pub(super) fn can_widen_u32_to_64(
    func: &Function,
    safety: Option<&SafetyWitness>,
    spec: &BatchLoopSpec,
    out_buf: u8,
    inferred: &BTreeMap<NodeId, ValueDomain>,
) -> bool {
    let region = spec.theta_body;
    let i32_hi = i128::from(i32::MAX);
    let u32_hi = i128::from(u32::MAX);
    for b in &func.bufs {
        if b.id != out_buf
            && !(matches!(b.elem_ty, ElemTy::U16 | ElemTy::U32)
                || (b.elem_ty == ElemTy::I32 && fits_domain(b.domain, 0, i32_hi)))
        {
            return false;
        }
    }
    for (&arg_nid, &iref) in &spec.invariants {
        let ty = func.nodes[arg_nid].ty;
        let dom = match iref {
            InvRef::Const(c) => ValueDomain::exact(i128::from(c)),
            InvRef::Root(_) => domain_of(func, safety, region, inferred, arg_nid),
        };
        if !(matches!(ty, ElemTy::U16 | ElemTy::U32)
            || (ty == ElemTy::I32 && fits_domain(dom, 0, i32_hi))
            || (matches!(ty, ElemTy::U64 | ElemTy::I64) && fits_domain(dom, 0, u32_hi)))
        {
            return false;
        }
    }
    let (mut visited, mut work, mut ops) = (
        BTreeSet::new(),
        spec.stores.iter().map(|s| s.val).collect::<Vec<_>>(),
        Vec::new(),
    );
    while let Some(nid) = work.pop() {
        if func.nodes[nid].region != region || !visited.insert(nid) {
            continue;
        }
        let node = &func.nodes[nid];
        let is_64 = matches!(node.ty, ElemTy::U64 | ElemTy::I64);
        match node.op {
            Op::ConstInt(c) if c < 0 || c > i64::from(u32::MAX) => return false,
            Op::ConstInt(_) | Op::Load { .. } | Op::RegionArg { .. } | Op::MemInit => {}
            Op::Abs(_) | Op::Neg(_) => return false,
            Op::BitNot(_) if is_64 => return false,
            Op::Shr(a, _) => {
                if !fits_domain(domain_of(func, safety, region, inferred, a), 0, i32_hi) {
                    return false;
                }
                work.push(a);
            }
            Op::Ushr(a, s) => {
                if is_64
                    && (!fits_domain(domain_of(func, safety, region, inferred, a), 0, u32_hi)
                        || !fits_domain(domain_of(func, safety, region, inferred, s), 0, 31))
                {
                    return false;
                }
                work.extend([a, s]);
            }
            Op::Min(a, b) | Op::Max(a, b) => {
                if !fits_domain(domain_of(func, safety, region, inferred, a), 0, i32_hi)
                    || !fits_domain(domain_of(func, safety, region, inferred, b), 0, i32_hi)
                {
                    return false;
                }
                work.extend([a, b]);
            }
            Op::Cmp(ck, a, b) => {
                if matches!(ck, CmpKind::Lt | CmpKind::Le | CmpKind::Gt | CmpKind::Ge)
                    && !matches!(func.nodes[a].ty, ElemTy::U16 | ElemTy::U32)
                    && (!fits_domain(domain_of(func, safety, region, inferred, a), 0, i32_hi)
                        || !fits_domain(domain_of(func, safety, region, inferred, b), 0, i32_hi))
                {
                    return false;
                }
                work.extend([a, b]);
            }
            Op::Add(..)
            | Op::Sub(..)
            | Op::Mul(..)
            | Op::Shl(..)
            | Op::BarrettDiv { .. }
            | Op::MersenneRem { .. } => {
                if is_64 && !fits_domain(domain_of(func, safety, region, inferred, nid), 0, u32_hi)
                {
                    return false;
                }
                ops.clear();
                node.op.operands(&mut ops);
                work.extend(ops.iter().copied());
            }
            Op::Cast { val, to, signed } => {
                let vd = domain_of(func, safety, region, inferred, val);
                if matches!(to, ElemTy::I64 | ElemTy::U64) {
                    if signed && !fits_domain(vd, 0, i32_hi) {
                        return false;
                    }
                } else {
                    let nat = to.natural_domain();
                    if (to.bytes() < func.nodes[val].ty.bytes() && !fits_domain(vd, nat.lo, nat.hi))
                        || (to == ElemTy::I32 && !fits_domain(vd, 0, i32_hi))
                    {
                        return false;
                    }
                }
                work.push(val);
            }
            _ => {
                ops.clear();
                node.op.operands(&mut ops);
                work.extend(ops.iter().copied());
            }
        }
    }
    spec.stores
        .iter()
        .all(|st| is_u32_zext_safe(func, safety, region, inferred, st.val))
}

#[derive(Clone, Copy)]
struct ClampStep {
    is_upper: bool,
    var: NodeId,
    bound_val: i64,
    inner: NodeId,
}

fn const_int_i64(bf: &Function, nid: NodeId) -> Option<i64> {
    match bf.nodes[nid].op {
        Op::ConstInt(v) => Some(v),
        Op::Cast { val, to, .. } => match bf.nodes[val].op {
            Op::ConstInt(v) => Some(to.cast_i64(v)),
            _ => None,
        },
        _ => None,
    }
}

fn is_const_eq(bf: &Function, nid: NodeId, target: i64) -> bool {
    const_int_i64(bf, nid)
        .is_some_and(|v| bf.nodes[nid].ty.cast_i128(i128::from(v)) == i128::from(target))
}

fn match_clamp_step(bf: &Function, nid: NodeId) -> Option<ClampStep> {
    let Op::Select { cond, t_val, f_val } = bf.nodes[nid].op else {
        return None;
    };
    let Op::Cmp(ck, a, b) = bf.nodes[cond].op else {
        return None;
    };
    let cmp_ty = bf.nodes[a].ty;
    if cmp_ty != bf.nodes[b].ty || !matches!(cmp_ty, ElemTy::I16 | ElemTy::I32 | ElemTy::I64) {
        return None;
    }
    let (norm_ck, var, c) = if let Some(c) = const_int_i64(bf, b) {
        (ck, a, c)
    } else if let Some(c) = const_int_i64(bf, a) {
        (flip_cmp_kind(ck), b, c)
    } else {
        return None;
    };
    match norm_ck {
        CmpKind::Gt | CmpKind::Ge if is_const_eq(bf, t_val, c) => Some(ClampStep {
            is_upper: true,
            var,
            bound_val: c,
            inner: f_val,
        }),
        CmpKind::Lt | CmpKind::Le if is_const_eq(bf, f_val, c) => Some(ClampStep {
            is_upper: true,
            var,
            bound_val: c,
            inner: t_val,
        }),
        CmpKind::Lt | CmpKind::Le if is_const_eq(bf, t_val, c) => Some(ClampStep {
            is_upper: false,
            var,
            bound_val: c,
            inner: f_val,
        }),
        CmpKind::Gt | CmpKind::Ge if is_const_eq(bf, f_val, c) => Some(ClampStep {
            is_upper: false,
            var,
            bound_val: c,
            inner: t_val,
        }),
        _ => None,
    }
}

fn match_nonconst_minmax(bf: &Function, nid: NodeId) -> Option<Op> {
    let Op::Select { cond, t_val, f_val } = bf.nodes[nid].op else {
        return None;
    };
    let Op::Cmp(ck, a, b) = bf.nodes[cond].op else {
        return None;
    };
    let ty = bf.nodes[a].ty;
    if ty != bf.nodes[b].ty
        || bf.nodes[nid].ty != ty
        || !matches!(ty, ElemTy::I16 | ElemTy::I32 | ElemTy::I64)
    {
        return None;
    }
    match ck {
        CmpKind::Lt | CmpKind::Le if t_val == a && f_val == b => Some(Op::Min(a, b)),
        CmpKind::Gt | CmpKind::Ge if t_val == b && f_val == a => Some(Op::Min(a, b)),
        CmpKind::Gt | CmpKind::Ge if t_val == a && f_val == b => Some(Op::Max(a, b)),
        CmpKind::Lt | CmpKind::Le if t_val == b && f_val == a => Some(Op::Max(a, b)),
        _ => None,
    }
}

fn get_or_push_const(
    bf: &mut Function,
    consts: &mut BTreeMap<(ElemTy, i64), NodeId>,
    ty: ElemTy,
    val: i64,
) -> NodeId {
    let root = bf.root_region;
    *consts
        .entry((ty, val))
        .or_insert_with(|| bf.push_node(root, ty, Op::ConstInt(val)))
}

fn try_canonicalize_select_clamp(
    bf: &mut Function,
    nid: NodeId,
    memo: &mut BTreeMap<NodeId, NodeId>,
    consts: &mut BTreeMap<(ElemTy, i64), NodeId>,
) -> Option<NodeId> {
    let (outer_ty, root) = (bf.nodes[nid].ty, bf.root_region);
    if let Some(outer) = match_clamp_step(bf, nid) {
        let (var, var_ty) = (outer.var, bf.nodes[outer.var].ty);
        let wrap_ty = |bf: &mut Function, node: NodeId| {
            if outer_ty == var_ty {
                Some(node)
            } else {
                Some(bf.push_node(
                    root,
                    outer_ty,
                    Op::Cast {
                        val: node,
                        to: outer_ty,
                        signed: !outer_ty.is_unsigned(),
                    },
                ))
            }
        };
        if let Some(inner) = match_clamp_step(bf, outer.inner)
            && inner.var == var
            && inner.is_upper != outer.is_upper
        {
            let (lo, hi) = if outer.is_upper {
                (inner.bound_val, outer.bound_val)
            } else {
                (outer.bound_val, inner.bound_val)
            };
            let cast_ok = inner.inner == var
                || matches!(bf.nodes[inner.inner].op, Op::Cast { val, to, .. } if val == var && i128::from(lo) >= to.natural_domain().lo && i128::from(hi) <= to.natural_domain().hi);
            let onat = outer_ty.natural_domain();
            if lo <= hi
                && cast_ok
                && (outer_ty == var_ty || (i128::from(lo) >= onat.lo && i128::from(hi) <= onat.hi))
            {
                let cvar = canon_clamp_node(bf, var, memo, consts);
                let c_hi = get_or_push_const(bf, consts, var_ty, hi);
                let c_lo = get_or_push_const(bf, consts, var_ty, lo);
                let m1 = bf.push_node(root, var_ty, Op::Min(cvar, c_hi));
                let m2 = bf.push_node(root, var_ty, Op::Max(m1, c_lo));
                return wrap_ty(bf, m2);
            }
        }
        let single_ok = if outer.inner == var {
            outer_ty == var_ty
        } else if let Op::Cast { val, to, .. } = bf.nodes[outer.inner].op
            && val == var
        {
            let vd = infer_expr_domain(bf, None, var);
            let (nat, onat) = (to.natural_domain(), outer_ty.natural_domain());
            let (lo, hi) = if outer.is_upper {
                (vd.lo, i128::from(outer.bound_val))
            } else {
                (i128::from(outer.bound_val), vd.hi)
            };
            !vd.is_empty()
                && lo >= nat.lo
                && hi <= nat.hi
                && (outer_ty == var_ty || (lo >= onat.lo && hi <= onat.hi))
        } else {
            false
        };
        if single_ok {
            let cvar = canon_clamp_node(bf, var, memo, consts);
            let c_b = get_or_push_const(bf, consts, var_ty, outer.bound_val);
            let op = if outer.is_upper {
                Op::Min(cvar, c_b)
            } else {
                Op::Max(cvar, c_b)
            };
            let clamped = bf.push_node(root, var_ty, op);
            return wrap_ty(bf, clamped);
        }
    }
    if let Some(op) = match_nonconst_minmax(bf, nid) {
        let (Op::Min(a, b) | Op::Max(a, b)) = op else {
            return None;
        };
        let (ca, cb) = (
            canon_clamp_node(bf, a, memo, consts),
            canon_clamp_node(bf, b, memo, consts),
        );
        return Some(bf.push_node(
            root,
            outer_ty,
            if matches!(op, Op::Min(..)) {
                Op::Min(ca, cb)
            } else {
                Op::Max(ca, cb)
            },
        ));
    }
    None
}

fn canon_clamp_node(
    bf: &mut Function,
    nid: NodeId,
    memo: &mut BTreeMap<NodeId, NodeId>,
    consts: &mut BTreeMap<(ElemTy, i64), NodeId>,
) -> NodeId {
    if let Some(&cached) = memo.get(&nid) {
        return cached;
    }
    if let Some(rewritten) = try_canonicalize_select_clamp(bf, nid, memo, consts) {
        memo.insert(nid, rewritten);
        return rewritten;
    }
    let (orig_op, ty, hint, root) = (
        bf.nodes[nid].op.clone(),
        bf.nodes[nid].ty,
        bf.nodes[nid].domain_hint,
        bf.root_region,
    );
    let mut c = |id: NodeId| canon_clamp_node(bf, id, memo, consts);
    let bin = |a, b, na, nb, f: fn(NodeId, NodeId) -> Op| (na != a || nb != b).then(|| f(na, nb));
    let un = |a, na, f: fn(NodeId) -> Op| (na != a).then(|| f(na));
    let new_op = match orig_op {
        Op::Add(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Add)
        }
        Op::Sub(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Sub)
        }
        Op::Mul(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Mul)
        }
        Op::Shl(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Shl)
        }
        Op::Shr(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Shr)
        }
        Op::Ushr(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Ushr)
        }
        Op::BitAnd(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::BitAnd)
        }
        Op::BitOr(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::BitOr)
        }
        Op::BitXor(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::BitXor)
        }
        Op::Min(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Min)
        }
        Op::Max(a, b) => {
            let (na, nb) = (c(a), c(b));
            bin(a, b, na, nb, Op::Max)
        }
        Op::Abs(a) => {
            let na = c(a);
            un(a, na, Op::Abs)
        }
        Op::Neg(a) => {
            let na = c(a);
            un(a, na, Op::Neg)
        }
        Op::BitNot(a) => {
            let na = c(a);
            un(a, na, Op::BitNot)
        }
        Op::Cmp(ck, a, b) => {
            let (na, nb) = (c(a), c(b));
            (na != a || nb != b).then_some(Op::Cmp(ck, na, nb))
        }
        Op::Select { cond, t_val, f_val } => {
            let (nc, nt, nf) = (c(cond), c(t_val), c(f_val));
            (nc != cond || nt != t_val || nf != f_val).then_some(Op::Select {
                cond: nc,
                t_val: nt,
                f_val: nf,
            })
        }
        Op::Cast { val, to, signed } => {
            let nv = c(val);
            (nv != val).then_some(Op::Cast {
                val: nv,
                to,
                signed,
            })
        }
        Op::MersenneRem { val, k } => {
            let nv = c(val);
            (nv != val).then_some(Op::MersenneRem { val: nv, k })
        }
        Op::BarrettDiv {
            val,
            divisor,
            mul_const,
            shift,
            signed,
        } => {
            let nv = c(val);
            (nv != val).then_some(Op::BarrettDiv {
                val: nv,
                divisor,
                mul_const,
                shift,
                signed,
            })
        }
        _ => None,
    };
    let out = if let Some(op) = new_op {
        let new_id = bf.push_node(root, ty, op);
        bf.nodes[new_id].domain_hint = hint;
        new_id
    } else {
        nid
    };
    memo.insert(nid, out);
    out
}

/// Canonicalizes signed clamping `Op::Select` chains (including guarded narrowing
/// `Op::Cast` leaves whose clamped bounds fit the cast type) into `Op::Min`/`Op::Max`.
pub(super) fn canonicalize_select_clamps(bf: &mut Function, lane_roots: &mut [NodeId]) {
    let (mut memo, mut consts) = (BTreeMap::new(), BTreeMap::new());
    for (nid, node) in bf.nodes.iter().enumerate() {
        if let Op::ConstInt(v) = node.op {
            consts.entry((node.ty, v)).or_insert(nid as NodeId);
        }
    }
    for root in lane_roots.iter_mut() {
        *root = canon_clamp_node(bf, *root, &mut memo, &mut consts);
    }
    for nid in 0..bf.nodes.len() {
        if let Op::Store { val, .. } = bf.nodes[nid].op {
            let new_val = canon_clamp_node(bf, val, &mut memo, &mut consts);
            if new_val != val
                && let Op::Store { val: slot, .. } = &mut bf.nodes[nid].op
            {
                *slot = new_val;
            }
        }
    }
}
