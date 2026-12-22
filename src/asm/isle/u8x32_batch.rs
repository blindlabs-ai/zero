//! Multi-chunk `u8x32`/`i64x4`/`u32x8` streaming, hoisted invariant broadcasts,
//! and branchless `rans_refill`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
    SafetyWitness, ValueDomain,
};

use super::batch_0d1d_scalar::{build_synced_function_with_peaks, pin_scratch_abi_reg_map};
use super::patterns::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass,
    node_domain,
};
use super::simd::{
    SimdLowerEnv, VecBuildCtx, collect_dag_nodes, infer_node_domain, visit_lowered_op_vecs_mut,
    visit_machine_op_vecs_mut,
};
use super::simd_match::match_vec_group;

/// Attempts to lower `rans_refill_branchless` or multi-chunk 1D SIMD batches with hoisted broadcasts.
pub(super) fn try_select_u8x32_batch(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if profile != ArchProfile::X86_64Avx2 || !map.stack_slots.is_empty() {
        return None;
    }
    if let Some(rans_fn) = try_lower_rans_refill_branchless(func, map, profile) {
        return Some(rans_fn);
    }
    try_lower_1d_multi_chunk(func, safety, map, profile)
}

fn unwrap_cast(func: &Function, mut nid: NodeId) -> NodeId {
    while let Op::Cast { val, .. } = func.nodes[nid].op {
        nid = val;
    }
    nid
}

fn match_rans_cond(func: &Function, nid: NodeId, arg_next: NodeId) -> bool {
    match func.nodes[nid].op {
        Op::Cmp(CmpKind::Ult, a, b) => a == arg_next && func.nodes[b].op == Op::ConstInt(32_768),
        Op::Cmp(CmpKind::Ugt, a, b) => b == arg_next && func.nodes[a].op == Op::ConstInt(32_768),
        _ => false,
    }
}

fn match_rans_need(func: &Function, nid: NodeId, arg_next: NodeId) -> Option<NodeId> {
    let Op::Select { cond, t_val, f_val } = func.nodes[nid].op else {
        return None;
    };
    if func.nodes[t_val].op == Op::ConstInt(1)
        && func.nodes[f_val].op == Op::ConstInt(0)
        && match_rans_cond(func, cond, arg_next)
    {
        Some(cond)
    } else {
        None
    }
}

fn match_rans_refill_expr(
    func: &Function,
    nid: NodeId,
    arg_next: NodeId,
    arg_word: NodeId,
) -> bool {
    let Op::BitOr(a, b) = func.nodes[nid].op else {
        return false;
    };
    let check_pair = |sh_n: NodeId, w_n: NodeId| -> bool {
        let sh_ok = matches!(
            func.nodes[sh_n].op,
            Op::Shl(x, s) if x == arg_next && func.nodes[s].op == Op::ConstInt(16)
        );
        let w_ok = unwrap_cast(func, w_n) == arg_word;
        sh_ok && w_ok
    };
    check_pair(a, b) || check_pair(b, a)
}

fn try_lower_rans_refill_branchless(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if !func.bufs.is_empty()
        || func.params.len() != 2
        || func.return_tys.as_slice() != [ElemTy::U32, ElemTy::U64]
    {
        return None;
    }
    let root = &func.regions[func.root_region];
    if root.arguments.len() != 2 || root.results.len() != 2 {
        return None;
    }
    for &nid in &root.nodes {
        if matches!(func.nodes[nid].op, Op::Gamma { .. } | Op::Theta { .. }) {
            return None;
        }
    }
    let arg_next = root.arguments[0];
    let arg_word = root.arguments[1];
    if func.params[0].ty != ElemTy::U32 || func.params[1].ty != ElemTy::U16 {
        return None;
    }

    let res_state = root.results[0];
    let res_bytes = root.results[1];

    // Match `bytes_read = (need as u64) << 1` or `Select(cond, 2, 0)`.
    let cond_from_bytes = match func.nodes[res_bytes].op {
        Op::Shl(v, s) if func.nodes[s].op == Op::ConstInt(1) => {
            match_rans_need(func, unwrap_cast(func, v), arg_next)?
        }
        Op::Select { cond, t_val, f_val }
            if func.nodes[t_val].op == Op::ConstInt(2)
                && func.nodes[f_val].op == Op::ConstInt(0)
                && match_rans_cond(func, cond, arg_next) =>
        {
            cond
        }
        _ => return None,
    };

    // Match `state = next ^ (((refill ^ next) & (0 - need)))` or `Select(cond, refill, next)`.
    let state_ok = match func.nodes[res_state].op {
        Op::Select { cond, t_val, f_val } => {
            cond == cond_from_bytes
                && f_val == arg_next
                && match_rans_refill_expr(func, t_val, arg_next, arg_word)
        }
        Op::BitXor(xa, xb) => {
            let masked = if xa == arg_next {
                xb
            } else if xb == arg_next {
                xa
            } else {
                return None;
            };
            let Op::BitAnd(ma, mb) = func.nodes[masked].op else {
                return None;
            };
            let check_masked = |diff_n: NodeId, mask_n: NodeId| -> bool {
                let mask_ok = matches!(
                    func.nodes[mask_n].op,
                    Op::Sub(z, nd) if func.nodes[z].op == Op::ConstInt(0)
                        && match_rans_need(func, nd, arg_next) == Some(cond_from_bytes)
                );
                if !mask_ok {
                    return false;
                }
                let Op::BitXor(da, db) = func.nodes[diff_n].op else {
                    return false;
                };
                (da == arg_next && match_rans_refill_expr(func, db, arg_next, arg_word))
                    || (db == arg_next && match_rans_refill_expr(func, da, arg_next, arg_word))
            };
            check_masked(ma, mb) || check_masked(mb, ma)
        }
        _ => false,
    };
    if !state_ok {
        return None;
    }

    let r_next = *map.assignments.get(&arg_next)?;
    let r_word = *map.assignments.get(&arg_word)?;
    let r_state = PhysReg::gpr(0);
    let r_bytes = PhysReg::gpr(2);
    let pick_tmp = |avoid0: PhysReg, avoid1: PhysReg, avoid2: PhysReg| -> Option<PhysReg> {
        [1u8, 5, 6, 7, 0, 2]
            .into_iter()
            .map(PhysReg::gpr)
            .find(|&r| r != avoid0 && r != avoid1 && r != avoid2)
    };
    let r_cond = pick_tmp(r_next, r_word, r_state)?;
    let r_refill = pick_tmp(r_next, r_word, r_cond)?;

    let mut b = LoweredBlock {
        id: 0,
        region: func.root_region,
        align16: false,
        is_loop_header: false,
        instrs: Vec::with_capacity(6),
    };
    let cmp = LoweredOp::Cmp {
        kind: CmpKind::Ult,
        dst: r_cond,
        lhs: r_next,
        rhs: MachineOperand::Imm(32_768),
        elem_ty: ElemTy::U32,
        mask_only: false,
    };
    b.instrs
        .push(LoweredInstr::from_op(cmp, SelectedClass::Scalar32, None));
    b.alu_i(AluKind::Shl, r_refill, r_next, 16, ElemTy::U32);
    b.alu_r(AluKind::Or, r_refill, r_refill, r_word, ElemTy::U32);
    let sel = LoweredOp::Select {
        dst: r_state,
        cond: r_cond,
        t_val: r_refill,
        f_val: r_next,
        elem_ty: ElemTy::U32,
        cond_is_mask: false,
    };
    b.instrs
        .push(LoweredInstr::from_op(sel, SelectedClass::Scalar32, None));
    b.alu_i(AluKind::Shl, r_bytes, r_cond, 1, ElemTy::U64);
    let ret = LoweredOp::Ret {
        vals: vec![r_state, r_bytes],
    };
    b.instrs
        .push(LoweredInstr::from_op(ret, SelectedClass::Scalar64, None));
    Some(build_synced_function_with_peaks(
        func,
        map,
        profile,
        SelectedClass::Scalar64,
        vec![b],
        None,
        false,
        0,
        0,
        false,
    ))
}

pub(super) fn try_lower_select_mask_const(
    env: SimdLowerEnv<'_>,
    ctx: &mut VecBuildCtx,
    slice_roots: &[NodeId],
    class: SelectedClass,
    vec_elem: ElemTy,
    lane_base: usize,
    hoisted_consts: &BTreeMap<i64, PhysReg>,
) -> Option<PhysReg> {
    let func = env.func;
    let first = *slice_roots.first()?;
    let mut conds = Vec::with_capacity(slice_roots.len());
    let mut t_vals = Vec::with_capacity(slice_roots.len());
    let c = match func.nodes[first].op {
        Op::Select {
            t_val: first_t,
            f_val: first_f,
            ..
        } => {
            let Op::ConstInt(c) = func.nodes[first_t].op else {
                return None;
            };
            if func.nodes[first_f].op != Op::ConstInt(0) {
                return None;
            }
            for &nid in slice_roots {
                let Op::Select { cond, t_val, f_val } = func.nodes[nid].op else {
                    return None;
                };
                if !matches!(func.nodes[cond].op, Op::Cmp(..))
                    || func.nodes[t_val].op != Op::ConstInt(c)
                    || func.nodes[f_val].op != Op::ConstInt(0)
                {
                    return None;
                }
                conds.push(cond);
                t_vals.push(t_val);
            }
            c
        }
        Op::Cast { val: first_val, .. }
            if matches!(func.nodes[first_val].op, Op::Cmp(..)) && func.nodes[first].ty.is_int() =>
        {
            for &nid in slice_roots {
                let Op::Cast { val, .. } = func.nodes[nid].op else {
                    return None;
                };
                if !matches!(func.nodes[val].op, Op::Cmp(..)) {
                    return None;
                }
                conds.push(val);
            }
            1
        }
        Op::Cmp(..) if func.nodes[first].ty == ElemTy::Bool => {
            for &nid in slice_roots {
                if !matches!(func.nodes[nid].op, Op::Cmp(..)) {
                    return None;
                }
                conds.push(nid);
            }
            1
        }
        _ => return None,
    };
    if c == 1 && matches!(vec_elem, ElemTy::U8 | ElemTy::I8) {
        let zero_reg = if let Some(&r) = hoisted_consts.get(&0) {
            r
        } else {
            let z = ctx.alloc_vec()?;
            let op = LoweredOp::Broadcast {
                dst: z,
                src: MachineOperand::Imm(0),
                elem_ty: vec_elem,
                lanes: slice_roots.len() as u8,
            };
            ctx.emit(op, class, None);
            z
        };
        let mask_reg = match_vec_group(env, ctx, &conds, class, lane_base, true)?;
        return ctx.alu(
            class,
            vec_elem,
            AluKind::Sub,
            zero_reg,
            MachineOperand::Reg(mask_reg),
            Some(first),
        );
    }
    let c_reg = if let Some(&r) = hoisted_consts.get(&c) {
        r
    } else if !t_vals.is_empty() {
        match_vec_group(env, ctx, &t_vals, class, lane_base, false)?
    } else {
        return None;
    };
    let mask_reg = match_vec_group(env, ctx, &conds, class, lane_base, true)?;
    ctx.alu(
        class,
        vec_elem,
        AluKind::And,
        mask_reg,
        MachineOperand::Reg(c_reg),
        Some(first),
    )
}

fn try_lower_1d_multi_chunk(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if func.bufs.is_empty() || !func.return_tys.is_empty() {
        return None;
    }
    let root = &func.regions[func.root_region];
    let mut stores_by_buf: BTreeMap<u8, Vec<(i64, NodeId)>> = BTreeMap::new();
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
            stores_by_buf.entry(buf).or_default().push((lane, val));
        }
    }
    if stores_by_buf.len() != 1 {
        return None;
    }
    let (&out_buf, entries) = stores_by_buf.iter().next()?;
    let mut sorted = entries.clone();
    sorted.sort_by_key(|e| e.0);
    let lanes = sorted.len();
    for (expected, &(lane, _)) in sorted.iter().enumerate() {
        if lane != expected as i64 {
            return None;
        }
    }
    let out_ty = func.bufs[usize::from(out_buf)].elem_ty;
    let has_i64_buf = func
        .bufs
        .iter()
        .any(|b| matches!(b.elem_ty, ElemTy::I64 | ElemTy::U64));

    let is_u8_batch = matches!(out_ty, ElemTy::U8 | ElemTy::I8) && matches!(lanes, 32 | 64 | 128);
    let is_i64_batch = matches!(out_ty, ElemTy::I64 | ElemTy::U64) && lanes == 16;
    let is_u32_batch = matches!(out_ty, ElemTy::I32 | ElemTy::U32) && lanes == 32 && !has_i64_buf;
    if !is_u8_batch && !is_i64_batch && !is_u32_batch {
        return None;
    }

    let lane_roots: Vec<NodeId> = sorted.iter().map(|e| e.1).collect();
    let mut all_nodes = Vec::new();
    let mut visited = BTreeSet::new();
    for &r in &lane_roots {
        collect_dag_nodes(func, r, &mut visited, &mut all_nodes);
    }

    let mut inferred: BTreeMap<NodeId, ValueDomain> = BTreeMap::new();
    let mut fits_u8 = matches!(out_ty, ElemTy::U8 | ElemTy::I8);
    let mut fits_i16 = matches!(out_ty, ElemTy::U8 | ElemTy::I8 | ElemTy::I16 | ElemTy::U16);
    let mut uses_shift_or_mul = false;

    for &nid in &all_nodes {
        let dom = infer_node_domain(func, safety, nid, &inferred);
        inferred.insert(nid, dom);
        if matches!(
            func.nodes[nid].op,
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

    let (class, chunk) = if is_u8_batch {
        if in_u8 && !uses_shift_or_mul && fits_u8 {
            (SelectedClass::VecU8x32, 32usize)
        } else if in_u8 && (fits_i16 || fits_u8) {
            (SelectedClass::VecI16x16, 16usize)
        } else {
            return None;
        }
    } else if is_i64_batch {
        (SelectedClass::VecI64x4, 4usize)
    } else {
        (SelectedClass::VecI32x8, 8usize)
    };

    let vec_elem = match class {
        SelectedClass::VecU8x32 => ElemTy::U8,
        SelectedClass::VecI16x16 => ElemTy::I16,
        SelectedClass::VecI32x8 => ElemTy::I32,
        SelectedClass::VecI64x4 => ElemTy::I64,
        _ => return None,
    };

    let (pinned_map, _used) = pin_scratch_abi_reg_map(func, map)?;
    let max_vecs = profile.budget().max_vecs.saturating_sub(2) as u8;
    let num_chunks = lanes / chunk;

    // Collect uniform invariant RegionArg and ConstInt nodes across chunks for hoisting to ymm0..ymm(H-1).
    let cmp_hoist_val = i64::from(!matches!(vec_elem, ElemTy::U8 | ElemTy::I8));
    let mut const_vals = BTreeSet::new();
    let mut arg_ids = BTreeSet::new();
    let mut non_shift_nodes = BTreeSet::new();
    for &nid in &lane_roots {
        if matches!(func.nodes[nid].op, Op::Cmp(..)) || func.nodes[nid].ty == ElemTy::Bool {
            const_vals.insert(cmp_hoist_val);
        }
    }
    let mut stack = lane_roots.clone();
    while let Some(nid) = stack.pop() {
        if !non_shift_nodes.insert(nid) {
            continue;
        }
        match func.nodes[nid].op {
            Op::Shl(a, _) | Op::Shr(a, _) | Op::Ushr(a, _) => {
                stack.push(a);
            }
            Op::Load { .. } | Op::SliceLen(..) | Op::BufPtr(..) | Op::MemInit => {}
            Op::Store { val, .. } => {
                if matches!(func.nodes[val].op, Op::Cmp(..)) || func.nodes[val].ty == ElemTy::Bool {
                    const_vals.insert(cmp_hoist_val);
                }
                stack.push(val);
            }
            Op::BoundsCheck { idx, .. } => stack.push(idx),
            Op::Select { cond, t_val, f_val }
                if matches!(func.nodes[cond].op, Op::Cmp(..))
                    && func.nodes[f_val].op == Op::ConstInt(0) =>
            {
                stack.push(cond);
                if matches!(vec_elem, ElemTy::U8 | ElemTy::I8)
                    && func.nodes[t_val].op == Op::ConstInt(1)
                {
                    const_vals.insert(0);
                } else {
                    stack.push(t_val);
                }
            }
            Op::Cast { val, .. } if matches!(func.nodes[val].op, Op::Cmp(..)) => {
                const_vals.insert(cmp_hoist_val);
                stack.push(val);
            }
            Op::Cmp(CmpKind::Ult, a, b)
                if func.nodes[b].op == Op::ConstInt(1)
                    && matches!(func.nodes[a].op, Op::BitXor(..)) =>
            {
                if !matches!(out_ty, ElemTy::U8 | ElemTy::I8) {
                    const_vals.insert(1);
                }
                stack.push(a);
            }
            Op::Cmp(CmpKind::Ugt, a, b)
                if func.nodes[a].op == Op::ConstInt(1)
                    && matches!(func.nodes[b].op, Op::BitXor(..)) =>
            {
                if !matches!(out_ty, ElemTy::U8 | ElemTy::I8) {
                    const_vals.insert(1);
                }
                stack.push(b);
            }
            _ => {
                let mut ops = Vec::new();
                func.nodes[nid].op.operands(&mut ops);
                stack.extend(ops);
            }
        }
    }
    for &nid in &non_shift_nodes {
        match func.nodes[nid].op {
            Op::ConstInt(c) => {
                const_vals.insert(c);
            }
            Op::RegionArg { .. } if !func.nodes[nid].ty.is_mem_token() => {
                arg_ids.insert(nid);
            }
            _ => {}
        }
    }

    let mut all_instrs = Vec::new();
    let mut hoisted_consts: BTreeMap<i64, PhysReg> = BTreeMap::new();
    let mut hoisted_args: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
    let mut next_hoist = 0u8;
    let hoist_limit = max_vecs.saturating_sub(4);

    for arg_id in arg_ids {
        if next_hoist >= hoist_limit {
            break;
        }
        let Some(&sr) = pinned_map.assignments.get(&arg_id) else {
            continue;
        };
        let dst = PhysReg::vec(next_hoist);
        next_hoist += 1;
        hoisted_args.insert(arg_id, dst);
        let op = LoweredOp::Broadcast {
            dst,
            src: MachineOperand::Reg(sr),
            elem_ty: vec_elem,
            lanes: chunk as u8,
        };
        all_instrs.push(LoweredInstr::from_op(op, class, None));
    }
    for c in const_vals {
        if next_hoist >= hoist_limit {
            break;
        }
        let dst = PhysReg::vec(next_hoist);
        next_hoist += 1;
        hoisted_consts.insert(c, dst);
        let op = LoweredOp::Broadcast {
            dst,
            src: MachineOperand::Imm(c),
            elem_ty: vec_elem,
            lanes: chunk as u8,
        };
        all_instrs.push(LoweredInstr::from_op(op, class, None));
    }

    let out_is_disjoint = !all_nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::Load { buf, .. } if buf == out_buf));
    let env = SimdLowerEnv {
        func,
        safety,
        map: &pinned_map,
    };
    let mut chunk_instrs = Vec::with_capacity(num_chunks);
    let mut max_chunk_vecs = 0usize;
    for c_idx in 0..num_chunks {
        let start = c_idx * chunk;
        let end = start + chunk;
        let slice_roots = &lane_roots[start..end];

        let mut ctx = VecBuildCtx::default();
        ctx.next_vec = next_hoist;
        for &nid in &non_shift_nodes {
            match func.nodes[nid].op {
                Op::ConstInt(c) => {
                    if let Some(&r) = hoisted_consts.get(&c) {
                        ctx.memo.push((vec![nid; chunk], false, r));
                    }
                }
                Op::RegionArg { .. } => {
                    if let Some(&r) = hoisted_args.get(&nid) {
                        ctx.memo.push((vec![nid; chunk], false, r));
                    }
                }
                _ => {}
            }
        }

        let out_reg = if let Some(r) = try_lower_select_mask_const(
            env,
            &mut ctx,
            slice_roots,
            class,
            vec_elem,
            start,
            &hoisted_consts,
        ) {
            r
        } else {
            match_vec_group(env, &mut ctx, slice_roots, class, start, false)?
        };
        let disp = (start * usize::from(out_ty.bytes())) as i32;
        if class == SelectedClass::VecI16x16 && matches!(out_ty, ElemTy::U8 | ElemTy::I8) {
            let roots_u8_range = slice_roots.iter().all(|&r| {
                let d = inferred
                    .get(&r)
                    .copied()
                    .unwrap_or_else(|| node_domain(func, safety, func.root_region, r));
                !d.is_empty() && d.lo >= 0 && d.hi <= 255
            });
            let pack_dst_ty = if roots_u8_range { ElemTy::U8 } else { out_ty };
            let saturating = !roots_u8_range;
            let op = LoweredOp::StorePack {
                buf: out_buf,
                idx: None,
                disp,
                lhs: out_reg,
                rhs: None,
                src_ty: ElemTy::I16,
                dst_ty: pack_dst_ty,
                saturating,
                lanes: chunk as u8,
            };
            ctx.instrs.push(LoweredInstr::from_op(op, class, None));
        } else {
            let op = LoweredOp::Store {
                buf: out_buf,
                idx: None,
                disp,
                src: out_reg,
                elem_ty: out_ty,
                vec_lanes: chunk as u8,
            };
            ctx.instrs.push(LoweredInstr::from_op(op, class, None));
        }
        for instr in &mut ctx.instrs {
            instr.source_node = None;
        }
        let raw_instrs = ctx.instrs;
        let can_split_chunk = raw_instrs.iter().all(|i| match &i.op {
            LoweredOp::Load { idx, .. } | LoweredOp::LoadExtend { idx, .. } => idx.is_none(),
            _ => true,
        });
        let mut piped_instrs = if can_split_chunk {
            split_lcs(raw_instrs.iter().cloned())
        } else {
            raw_instrs.clone()
        };
        recolor_chunk_above_stride(&mut piped_instrs, next_hoist, max_vecs, 0, 1)?;
        let mut used_vecs = BTreeSet::new();
        for instr in &mut piped_instrs {
            visit_lowered_op_vecs_mut(&mut instr.op, |r, _| {
                if r.index >= next_hoist {
                    used_vecs.insert(r.index);
                }
            });
        }
        max_chunk_vecs = max_chunk_vecs.max(used_vecs.len());
        chunk_instrs.push((raw_instrs, piped_instrs, can_split_chunk));
    }

    let avail = usize::from(max_vecs.saturating_sub(next_hoist));
    let all_splittable = chunk_instrs.iter().all(|(_, _, ok)| *ok);
    let can_pipe = num_chunks == 4
        && out_is_disjoint
        && all_splittable
        && max_chunk_vecs > 0
        && max_chunk_vecs * num_chunks <= avail;
    let rot_stride = if can_pipe { max_chunk_vecs } else { 3 };
    let mut seen_pipe_vecs = BTreeSet::new();
    for (c_idx, (raw_instrs, piped_instrs, _)) in chunk_instrs.into_iter().enumerate() {
        let mut cinstrs = if can_pipe { piped_instrs } else { raw_instrs };
        recolor_chunk_above_stride(&mut cinstrs, next_hoist, max_vecs, c_idx, rot_stride)?;
        if can_pipe {
            let mut chunk_vecs = BTreeSet::new();
            for instr in &mut cinstrs {
                visit_lowered_op_vecs_mut(&mut instr.op, |r, _| {
                    if r.index >= next_hoist {
                        chunk_vecs.insert(r.index);
                    }
                });
            }
            if !chunk_vecs.is_disjoint(&seen_pipe_vecs) {
                return None;
            }
            seen_pipe_vecs.extend(chunk_vecs);
        }
        all_instrs.extend(cinstrs);
    }
    if can_pipe {
        let hoist_len = all_instrs
            .iter()
            .position(|i| !matches!(i.op, LoweredOp::Broadcast { .. }))
            .unwrap_or(all_instrs.len());
        let tail = all_instrs.split_off(hoist_len);
        all_instrs.extend(split_lcs(tail));
    }

    all_instrs.push(LoweredInstr::from_op(
        LoweredOp::Ret { vals: Vec::new() },
        class,
        None,
    ));
    let block = LoweredBlock {
        id: 0,
        region: func.root_region,
        align16: false,
        is_loop_header: false,
        instrs: all_instrs,
    };
    let info = PackedSimdInfo {
        class,
        lanes: chunk as u8,
        block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
        is_counted_loop: false,
    };
    let min_gprs =
        pinned_map.buf_regs.len() + pinned_map.buf_len_regs.len() + pinned_map.assignments.len();
    Some(build_synced_function_with_peaks(
        func,
        &pinned_map,
        profile,
        class,
        vec![block],
        Some(info),
        false,
        min_gprs,
        usize::from(next_hoist),
        false,
    ))
}

fn split_lcs(instrs: impl IntoIterator<Item = LoweredInstr>) -> Vec<LoweredInstr> {
    let (mut loads, mut compute, mut stores) = (Vec::new(), Vec::new(), Vec::new());
    for i in instrs {
        match &i.op {
            LoweredOp::Load { .. } | LoweredOp::LoadExtend { .. } => loads.push(i),
            LoweredOp::Store { .. } | LoweredOp::StorePack { .. } => stores.push(i),
            _ => compute.push(i),
        }
    }
    loads.extend(compute);
    loads.extend(stores);
    loads
}

pub(super) fn recolor_chunk_above(
    instrs: &mut [LoweredInstr],
    base_vec: u8,
    max_vecs: u8,
    chunk_idx: usize,
) -> Option<()> {
    recolor_chunk_above_stride(instrs, base_vec, max_vecs, chunk_idx, 3)
}

fn recolor_chunk_above_stride(
    instrs: &mut [LoweredInstr],
    base_vec: u8,
    max_vecs: u8,
    chunk_idx: usize,
    rot_stride: usize,
) -> Option<()> {
    let mut def_idx: BTreeMap<u8, usize> = BTreeMap::new();
    let mut last_use_idx: BTreeMap<u8, usize> = BTreeMap::new();
    for (idx, instr) in instrs.iter_mut().enumerate() {
        visit_lowered_op_vecs_mut(&mut instr.op, |r, is_def| {
            if r.index < base_vec {
                return;
            }
            if is_def {
                def_idx.entry(r.index).or_insert(idx);
                last_use_idx.entry(r.index).or_insert(idx);
            } else {
                let e = last_use_idx.entry(r.index).or_insert(idx);
                *e = (*e).max(idx);
            }
        });
    }

    let mut intervals: Vec<(usize, u8)> = def_idx.iter().map(|(&v, &d)| (d, v)).collect();
    intervals.sort_unstable();

    let avail = usize::from(max_vecs.saturating_sub(base_vec));
    if avail == 0 && !intervals.is_empty() {
        return None;
    }
    let rot = if avail > 0 {
        (chunk_idx * rot_stride) % avail
    } else {
        0
    };
    let mut free_instr = vec![0usize; usize::from(max_vecs)];
    let mut remap: BTreeMap<u8, u8> = BTreeMap::new();
    for (d, v) in intervals {
        let lu = last_use_idx[&v];
        let chosen = (0..avail)
            .map(|i| {
                let sum = i + rot;
                let idx = if sum >= avail { sum - avail } else { sum };
                usize::from(base_vec) + idx
            })
            .find(|&p| free_instr[p] <= d)?;
        free_instr[chosen] = lu;
        remap.insert(v, chosen as u8);
    }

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
