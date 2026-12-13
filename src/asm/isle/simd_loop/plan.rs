//! Register allocation and unroll planning for counted `Theta` SIMD loops.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, BufAccess, ElemTy, Function, NodeId, Op, PhysReg, RegClass, RegMap, Region,
};

pub(super) use super::empty_guard::{
    empty_guard_matches_fn, is_empty_guard_candidate, match_empty_skip_gamma,
};
use super::offset_plan::{
    ExtendedIvMatch, ShiftedBufSpec, SimdOuterCtx, register_shifted_buf, resolve_idx_offset,
};
use super::{
    CountedLoopSpec, InvariantRef, LoopKind, LowerPlan, MAX_SAFE_GPR, MAX_SAFE_VEC, OuterContext,
    ThetaDagCollectCtx,
};

pub(super) fn is_supported_widening_load(buf_ty: ElemTy, work_ty: ElemTy) -> bool {
    matches!(
        (buf_ty, work_ty),
        (ElemTy::I8, ElemTy::I16 | ElemTy::U16)
            | (
                ElemTy::U8,
                ElemTy::I16 | ElemTy::U16 | ElemTy::I32 | ElemTy::U32 | ElemTy::I64 | ElemTy::U64
            )
            | (
                ElemTy::U16,
                ElemTy::I32 | ElemTy::U32 | ElemTy::I64 | ElemTy::U64
            )
            | (ElemTy::U32, ElemTy::I64 | ElemTy::U64)
    )
}

pub(super) fn unwrap_bounds_and_int_cast(func: &Function, mut nid: NodeId) -> NodeId {
    loop {
        match func.nodes[nid].op {
            Op::BoundsCheck { idx, .. } => nid = idx,
            Op::Cast { val, to, .. } if to.is_int() && to.bytes() >= 4 => nid = val,
            _ => return nid,
        }
    }
}

fn is_mul2_of_iv(func: &Function, nid: NodeId, tb_i: NodeId) -> bool {
    super::aos4_f32::match_scaled_iv(func, tb_i, nid, 2)
}

fn match_stride2_idx(func: &Function, nid: NodeId, tb_i: NodeId) -> Option<u8> {
    let u = unwrap_bounds_and_int_cast(func, nid);
    if is_mul2_of_iv(func, u, tb_i) {
        return Some(0);
    }
    if let Op::Add(a, b) | Op::BitOr(a, b) = func.nodes[u].op
        && ((const_int_val(func, b) == Some(1) && is_mul2_of_iv(func, a, tb_i))
            || (const_int_val(func, a) == Some(1) && is_mul2_of_iv(func, b, tb_i)))
    {
        return Some(1);
    }
    None
}

pub(in crate::asm::isle) fn extract_map_stores(
    func: &Function,
    breg: &Region,
    tb_i: NodeId,
) -> Option<(ElemTy, Vec<super::StoreSpec>, u8)> {
    let mut raw = Vec::new();
    let mut store_ty: Option<ElemTy> = None;
    for &bn in &breg.nodes {
        if let Op::Store { buf, idx, val, .. } = func.nodes[bn].op {
            let bty = func.bufs.get(usize::from(buf))?.elem_ty;
            if !matches!(
                bty,
                ElemTy::I64
                    | ElemTy::U64
                    | ElemTy::I32
                    | ElemTy::U32
                    | ElemTy::F32
                    | ElemTy::I16
                    | ElemTy::U16
                    | ElemTy::I8
                    | ElemTy::U8
            ) {
                return None;
            }
            if let Some(prev_ty) = store_ty
                && prev_ty.bytes() != bty.bytes()
            {
                return None;
            }
            store_ty = Some(bty);
            raw.push((buf, idx, val));
        }
    }
    let ety = store_ty?;
    if raw.iter().all(|&(_, idx, _)| idx == tb_i) {
        let stores = raw
            .into_iter()
            .map(|(buf, _, val_node)| super::StoreSpec {
                buf,
                val_node,
                shift_slot: None,
            })
            .collect();
        return Some((ety, stores, 1));
    }
    if raw.len() == 2 && raw[0].0 == raw[1].0 && matches!(ety.bytes(), 1 | 2) {
        let l0 = match_stride2_idx(func, raw[0].1, tb_i)?;
        let l1 = match_stride2_idx(func, raw[1].1, tb_i)?;
        if l0 != l1 {
            let (even, odd) = if l0 == 0 {
                (raw[0], raw[1])
            } else {
                (raw[1], raw[0])
            };
            let stores = [even, odd]
                .into_iter()
                .map(|(buf, _, val_node)| super::StoreSpec {
                    buf,
                    val_node,
                    shift_slot: None,
                })
                .collect();
            return Some((ety, stores, 2));
        }
    }
    None
}

pub(in crate::asm::isle) fn byte_shift_mask(op: &Op, c: i64) -> i64 {
    if matches!(op, Op::Ushr(..)) {
        i64::from(0xFFu8 >> (c as u32))
    } else {
        i64::from((0xFFu8 << (c as u32)) as i8)
    }
}

pub(in crate::asm::isle) fn needs_multistep_widen(
    func: &Function,
    nid: NodeId,
    elem_ty: ElemTy,
) -> bool {
    let Op::Cast { val, .. } = func.nodes[nid].op else {
        return false;
    };
    let Op::Load { buf, .. } = func.nodes[val].op else {
        return false;
    };
    let Some(bdecl) = func.bufs.get(usize::from(buf)) else {
        return false;
    };
    matches!(
        (bdecl.elem_ty, elem_ty.bytes()),
        (ElemTy::U8, 4 | 8) | (ElemTy::U16, 8)
    )
}

pub(super) struct ShiftedDagCtx<'a> {
    pub(super) breg: &'a Region,
    pub(super) ctx: &'a SimdOuterCtx,
    pub(super) iv: &'a ExtendedIvMatch,
    pub(super) shifted_bufs: &'a mut Vec<ShiftedBufSpec>,
    pub(super) load_shift_slots: &'a mut BTreeMap<NodeId, usize>,
    pub(super) const_load_byte_offsets: &'a mut BTreeMap<NodeId, i32>,
    pub(super) aos4_loads: Option<&'a mut BTreeMap<NodeId, (u8, u8)>>,
}

fn load_idx_ok(
    d: &ThetaDagCollectCtx<'_>,
    shift: &mut Option<&mut ShiftedDagCtx<'_>>,
    load_nid: NodeId,
    buf: u8,
    idx: NodeId,
) -> bool {
    if let Some(s) = shift.as_deref_mut()
        && let Some(off) = resolve_idx_offset(d.func, s.breg, d.theta_inputs, s.ctx, s.iv, idx)
    {
        if s.iv.dual_trip.is_none()
            && s.iv.primary_shift == InvariantRef::Const(0)
            && s.iv.lockstep_ivs.is_empty()
            && let InvariantRef::Const(c) = off
            && let Some(bdecl) = d.func.bufs.get(usize::from(buf))
            && let Some(disp) = c
                .checked_mul(i64::from(bdecl.elem_ty.bytes()))
                .and_then(|bytes| i32::try_from(bytes).ok())
        {
            if disp != 0 {
                s.const_load_byte_offsets.insert(load_nid, disp);
            }
            return true;
        }
        let Some(slot_opt) = register_shifted_buf(d.func, s.shifted_bufs, buf, off) else {
            return false;
        };
        if let Some(slot) = slot_opt {
            s.load_shift_slots.insert(load_nid, slot);
        }
        return true;
    }
    if d.elem_ty == ElemTy::F32
        && let Some(s) = shift.as_deref_mut()
        && let Some(aos4_map) = s.aos4_loads.as_deref_mut()
        && let Some((abuf, off)) = super::match_aos4_f32_load_shadow(
            d.func,
            d.tb_i,
            s.iv.shadow_iv.and_then(|(n, st)| (st == 4).then_some(n)),
            buf,
            idx,
        )
    {
        aos4_map.insert(load_nid, (abuf, off));
        return true;
    }
    idx == d.tb_i || d.alt_iv == Some(idx)
}

pub(in crate::asm::isle) fn match_f32_minmax_select(
    func: &Function,
    nid: NodeId,
) -> Option<(AluKind, NodeId, NodeId)> {
    super::match_f32_minmax_select_ext(func, nid)
}

pub(in crate::asm::isle) fn collect_theta_body_dag(
    d: &mut ThetaDagCollectCtx<'_>,
    nid: NodeId,
) -> bool {
    collect_theta_body_dag_ext(d, None, nid)
}

pub(super) fn collect_theta_body_dag_ext(
    d: &mut ThetaDagCollectCtx<'_>,
    mut shift: Option<&mut ShiftedDagCtx<'_>>,
    nid: NodeId,
) -> bool {
    if d.visited.contains(&nid) {
        return true;
    }
    let node = &d.func.nodes[nid];
    if node.region != d.body || matches!(node.op, Op::RegionArg { .. }) {
        if nid == d.tb_i
            || d.alt_iv == Some(nid)
            || shift
                .as_ref()
                .is_some_and(|s| s.iv.lockstep_ivs.iter().any(|&(arg, _)| arg == nid))
        {
            return false;
        }
        let inv = if let Op::RegionArg { index, .. } = node.op {
            if node.region == d.body {
                let Some(&tin) = d.theta_inputs.get(index) else {
                    return false;
                };
                (d.resolve)(tin)
            } else {
                (d.resolve)(nid)
            }
        } else {
            (d.resolve)(nid)
        };
        let Some(iref) = inv else {
            return false;
        };
        d.invariants.insert(nid, iref);
        d.visited.insert(nid);
        return true;
    }

    match &node.op {
        Op::ConstInt(c) => {
            d.invariants.insert(nid, InvariantRef::Const(*c));
            d.visited.insert(nid);
            return true;
        }
        Op::ConstF32(b) if d.elem_ty == ElemTy::F32 => {
            d.invariants.insert(nid, InvariantRef::Const(i64::from(*b)));
            d.visited.insert(nid);
            return true;
        }
        Op::ConstF64(b) if d.elem_ty == ElemTy::F64 => {
            d.invariants.insert(nid, InvariantRef::Const(*b as i64));
            d.visited.insert(nid);
            return true;
        }
        Op::Load { buf, idx, .. } => {
            if !load_idx_ok(d, &mut shift, nid, *buf, *idx) {
                return false;
            }
            let Some(bdecl) = d.func.bufs.get(usize::from(*buf)) else {
                return false;
            };
            let load_ok = if d.u8_load_and_minmax {
                matches!(bdecl.elem_ty, ElemTy::U8 | ElemTy::I8)
            } else if d.elem_ty.is_float() {
                bdecl.elem_ty == d.elem_ty
            } else {
                bdecl.elem_ty.bytes() == d.elem_ty.bytes() && !bdecl.elem_ty.is_float()
            };
            if !load_ok {
                return false;
            }
            *d.has_load = true;
            d.visited.insert(nid);
            d.order.push(nid);
            return true;
        }
        Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b)
            if !d.elem_ty.is_float()
                && (d.allow_shifts_and_mul
                    || (d.elem_ty.bytes() == 1
                        && matches!(node.op, Op::Shl(..) | Op::Ushr(..)))) =>
        {
            let (a, b) = (*a, *b);
            let theta_args = &d.func.regions[d.body].arguments;
            let target = theta_args
                .iter()
                .position(|&arg| arg == b)
                .map_or(b, |pos| d.theta_inputs[pos]);
            let Some(InvariantRef::Const(c)) = (d.resolve)(target) else {
                return false;
            };
            if d.elem_ty.bytes() == 1 {
                if !(1..=7).contains(&c) {
                    return false;
                }
                if matches!(node.op, Op::Ushr(..))
                    && (d.func.nodes[a].ty != ElemTy::U8 || node.ty != ElemTy::U8)
                {
                    return false;
                }
            }
            d.invariants.insert(b, InvariantRef::Const(c));
            if !collect_theta_body_dag_ext(d, shift.as_deref_mut(), a) {
                return false;
            }
            d.visited.insert(nid);
            d.order.push(nid);
            return true;
        }
        Op::Cast { val, to, signed } => {
            if let Op::Load { buf, idx, .. } = d.func.nodes[*val].op
                && load_idx_ok(d, &mut shift, *val, buf, idx)
                && let Some(bdecl) = d.func.bufs.get(usize::from(buf))
                && bdecl.elem_ty.bytes() < d.elem_ty.bytes()
                && to.bytes() == d.elem_ty.bytes()
                && is_supported_widening_load(bdecl.elem_ty, d.elem_ty)
            {
                *d.has_load = true;
                d.visited.insert(nid);
                d.order.push(nid);
                return true;
            }
            if to.is_int()
                && to.bytes() == d.elem_ty.bytes()
                && d.func.nodes[*val].ty.bytes() == d.elem_ty.bytes()
            {
                if !collect_theta_body_dag_ext(d, shift.as_deref_mut(), *val) {
                    return false;
                }
                d.visited.insert(nid);
                d.order.push(nid);
                return true;
            }
            return super::reduce_op::collect_widened_bitwise_cast(d, nid, *val, *to, *signed);
        }
        Op::Min(..) | Op::Max(..)
            if if d.u8_load_and_minmax {
                d.elem_ty != ElemTy::U8 || node.ty != ElemTy::U8
            } else if d.elem_ty == ElemTy::F32 {
                node.ty != ElemTy::F32
            } else {
                !matches!(
                    d.elem_ty,
                    ElemTy::U8 | ElemTy::I16 | ElemTy::I32 | ElemTy::I64
                ) || !matches!(
                    node.ty,
                    ElemTy::U8 | ElemTy::I16 | ElemTy::I32 | ElemTy::I64
                )
            } =>
        {
            return false;
        }
        Op::Select { .. } if d.elem_ty == ElemTy::F32 => {
            let mut sel_ops = Vec::new();
            if !super::collect_f32_select_operands(d.func, nid, &mut sel_ops) {
                return false;
            }
            for op_id in sel_ops {
                if !collect_theta_body_dag_ext(d, shift.as_deref_mut(), op_id) {
                    return false;
                }
            }
            d.visited.insert(nid);
            d.order.push(nid);
            return true;
        }
        Op::Div(..) | Op::Fma(..) if d.elem_ty.is_float() && node.ty == d.elem_ty => {}
        Op::BitAnd(..) | Op::BitOr(..) | Op::BitXor(..) | Op::BitNot(..) | Op::Cmp(..)
            if d.elem_ty.is_float() =>
        {
            return false;
        }
        Op::Mul(..) if !d.allow_shifts_and_mul => return false,
        Op::Add(..)
        | Op::Sub(..)
        | Op::Mul(..)
        | Op::BitAnd(..)
        | Op::BitOr(..)
        | Op::BitXor(..)
        | Op::Min(..)
        | Op::Max(..)
        | Op::Abs(..)
        | Op::Neg(..)
        | Op::BitNot(..)
        | Op::Cmp(..)
        | Op::Select { .. } => {}
        _ => return false,
    }

    let mut local_ops = Vec::new();
    node.op.operands(&mut local_ops);
    for op_id in local_ops {
        if !collect_theta_body_dag_ext(d, shift.as_deref_mut(), op_id) {
            return false;
        }
    }
    d.visited.insert(nid);
    d.order.push(nid);
    true
}

pub(super) fn const_int_val(func: &Function, nid: NodeId) -> Option<i64> {
    match func.nodes[nid].op {
        Op::ConstInt(c) => Some(c),
        _ => None,
    }
}

pub(in crate::asm::isle) fn map_load_access_ok(
    func: &Function,
    buf: u8,
    store_bufs: &BTreeSet<u8>,
    store_alias_groups: &BTreeSet<u16>,
) -> bool {
    let Some(b_decl) = func.bufs.get(usize::from(buf)) else {
        return false;
    };
    matches!(
        b_decl.access,
        BufAccess::ReadOnly | BufAccess::LookupTable(_)
    ) || (b_decl.access == BufAccess::MutNoAlias
        && (store_bufs.contains(&buf) || !store_alias_groups.contains(&b_decl.alias_group)))
}

pub(in crate::asm::isle) fn resolve_invariant(
    func: &Function,
    nid: NodeId,
    ctx: &OuterContext,
) -> Option<InvariantRef> {
    let ext = SimdOuterCtx::from_base(OuterContext {
        loop_region: ctx.loop_region,
        gamma_inputs: ctx.gamma_inputs.clone(),
        gamma_args: ctx.gamma_args.clone(),
        bail_gamma_inputs: ctx.bail_gamma_inputs.clone(),
        bail_gamma_args: ctx.bail_gamma_args.clone(),
        vec_gamma_inputs: ctx.vec_gamma_inputs.clone(),
        vec_gamma_args: ctx.vec_gamma_args.clone(),
    });
    ext.resolve_invariant(func, nid)
}

pub(super) fn collect_load_byte_offsets(
    func: &Function,
    order: &[NodeId],
    alt_iv: Option<(NodeId, i64)>,
) -> Option<BTreeMap<NodeId, i32>> {
    let mut out = BTreeMap::new();
    let Some((alt_node, elem_off)) = alt_iv else {
        return Some(out);
    };
    for &nid in order {
        let load_nid = match func.nodes[nid].op {
            Op::Load { .. } => nid,
            Op::Cast { val, .. } if matches!(func.nodes[val].op, Op::Load { .. }) => val,
            _ => continue,
        };
        if let Op::Load { buf, idx, .. } = func.nodes[load_nid].op
            && idx == alt_node
        {
            let bty = func.bufs.get(usize::from(buf))?.elem_ty;
            let bytes = elem_off.checked_mul(i64::from(bty.bytes()))?;
            out.insert(load_nid, i32::try_from(bytes).ok()?);
        }
    }
    Some(out)
}

pub(super) fn mark_abi_used_gprs(func: &Function, map: &RegMap, used_gprs: &mut [bool; 13]) {
    mark_abi_used_gprs_filtered(func, map, used_gprs, None);
}

fn mark_abi_used_gprs_filtered(
    func: &Function,
    map: &RegMap,
    used_gprs: &mut [bool; 13],
    skip_buf_lens: Option<&BTreeSet<u8>>,
) {
    if crate::asm::isle::regalloc::needs_frame_rbp(func, map.profile) {
        used_gprs[9] = true;
    }
    let mut mark_gpr = |r: PhysReg| {
        if r.class == RegClass::Gpr
            && let Some(slot) = used_gprs.get_mut(usize::from(r.index))
        {
            *slot = true;
        }
    };
    for &r in map.buf_regs.values() {
        mark_gpr(r);
    }
    for (&b, &r) in &map.buf_len_regs {
        if !skip_buf_lens.is_some_and(|skip| skip.contains(&b)) {
            mark_gpr(r);
        }
    }
    let root = &func.regions[func.root_region];
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && let Some(&r) = map.assignments.get(&arg_id) {
            mark_gpr(r);
        }
    }
}

/// Pre-allocates synthetic buffer-pointer GPRs for all `shifted_bufs` across a loop chain
/// before pre-loop/mid-loop/post-loop cold code runs so no non-`Mov` op writes them.
pub(super) fn reserve_shifted_gprs(
    func: &Function,
    map: &RegMap,
    count: usize,
) -> Option<Vec<PhysReg>> {
    let mut out = Vec::with_capacity(count);
    if count == 0 {
        return Some(out);
    }
    let mut used = [false; 13];
    mark_abi_used_gprs(func, map, &mut used);
    for _ in 0..count {
        out.push(crate::asm::isle::gpr_plan::alloc_caller_first_from_used(
            map.profile,
            &mut used,
            true,
        )?);
    }
    Some(out)
}

fn mark_root_deps(
    func: &Function,
    iref: InvariantRef,
    sl_mask: &mut u64,
    root_nodes: &mut BTreeSet<NodeId>,
    stop_owner: Option<(NodeId, Option<usize>)>,
) {
    let InvariantRef::RootNode(start) = iref else {
        return;
    };
    let mut stack = vec![start];
    let mut ops = Vec::new();
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) || func.nodes[nid].region != func.root_region {
            continue;
        }
        root_nodes.insert(nid);
        match &func.nodes[nid].op {
            Op::SliceLen(b) => {
                if usize::from(*b) < 64 {
                    *sl_mask |= 1u64 << *b;
                }
            }
            Op::Project { owner, index } => {
                if stop_owner.is_some_and(|(so, acc)| {
                    *owner == so && (func.nodes[nid].ty.is_mem_token() || Some(*index) == acc)
                }) {
                    continue;
                }
                match &func.nodes[*owner].op {
                    Op::Gamma { inputs, .. } | Op::Theta { inputs, .. } => {
                        stack.extend(inputs.iter().copied());
                    }
                    _ => {}
                }
            }
            op => {
                ops.clear();
                op.operands(&mut ops);
                stack.extend(ops.iter().copied());
            }
        }
    }
}

fn root_post_deps(func: &Function, spec: &CountedLoopSpec) -> (u64, BTreeSet<NodeId>, bool) {
    let root = &func.regions[func.root_region];
    let owner = if func.nodes[spec.root_owner].region == func.root_region {
        Some(spec.root_owner)
    } else {
        let mut r = spec.theta_body;
        while let Some(p) = func.regions[r].parent {
            if p == func.root_region {
                break;
            }
            r = p;
        }
        root.nodes
            .iter()
            .copied()
            .find(|&nid| match &func.nodes[nid].op {
                Op::Gamma { branches, .. } => branches.contains(&r),
                Op::Theta { body, .. } => *body == r,
                _ => false,
            })
    };
    let Some(loop_pos) = owner.and_then(|o| root.nodes.iter().position(|&n| n == o)) else {
        return (u64::MAX, BTreeSet::new(), false);
    };
    let stop_acc = owner
        .filter(|&o| o == spec.root_owner)
        .and_then(|_| spec.acc_slot);
    let stop = owner.map(|o| (o, stop_acc));
    let mut mask = 0u64;
    let mut nodes = BTreeSet::new();
    for &nid in root.nodes[loop_pos + 1..].iter().chain(root.results.iter()) {
        mark_root_deps(
            func,
            InvariantRef::RootNode(nid),
            &mut mask,
            &mut nodes,
            stop,
        );
    }
    let mut owner_regions = BTreeSet::new();
    if let Some(o) = owner {
        let mut r_stack = match &func.nodes[o].op {
            Op::Gamma { branches, .. } => branches.clone(),
            Op::Theta { body, .. } => vec![*body],
            _ => Vec::new(),
        };
        while let Some(rid) = r_stack.pop() {
            if owner_regions.insert(rid) {
                for &nid in &func.regions[rid].nodes {
                    match &func.nodes[nid].op {
                        Op::Gamma { branches, .. } => r_stack.extend(branches.iter().copied()),
                        Op::Theta { body, .. } => r_stack.push(*body),
                        _ => {}
                    }
                }
            }
        }
    }
    let mut reg_ops = Vec::new();
    for reg in &func.regions {
        if reg.id == func.root_region || owner_regions.contains(&reg.id) {
            continue;
        }
        for &nid in &reg.nodes {
            reg_ops.clear();
            func.nodes[nid].op.operands(&mut reg_ops);
            for &op_id in &reg_ops {
                if func.nodes[op_id].region == func.root_region {
                    mark_root_deps(
                        func,
                        InvariantRef::RootNode(op_id),
                        &mut mask,
                        &mut nodes,
                        stop,
                    );
                }
            }
        }
        for &res_id in &reg.results {
            if func.nodes[res_id].region == func.root_region {
                mark_root_deps(
                    func,
                    InvariantRef::RootNode(res_id),
                    &mut mask,
                    &mut nodes,
                    stop,
                );
            }
        }
    }
    (mask, nodes, true)
}

pub(in crate::asm::isle) fn build_lower_plan(
    func: &Function,
    map: &RegMap,
    spec: &CountedLoopSpec,
    pre_used_gprs: &[bool; 13],
    pre_cache: &BTreeMap<NodeId, PhysReg>,
    next_syn_buf: usize,
    reserved_shifted: &[PhysReg],
) -> Option<LowerPlan> {
    if next_syn_buf.saturating_add(spec.shifted_bufs.len()) >= usize::from(u8::MAX)
        || reserved_shifted.len() != spec.shifted_bufs.len()
    {
        return None;
    }
    let mut abi_gprs = [false; 13];
    mark_abi_used_gprs(func, map, &mut abi_gprs);
    let mut used_gprs = *pre_used_gprs;
    mark_abi_used_gprs(func, map, &mut used_gprs);
    let (_, root_only_bufs) = crate::opt::chordal_ra::classify_buf_len_liveness(func);
    let mut protected_gprs = [false; 13];
    if crate::asm::isle::regalloc::needs_frame_rbp(func, map.profile) {
        protected_gprs[9] = true;
    }
    for (idx, (&pre, &abi)) in pre_used_gprs.iter().zip(abi_gprs.iter()).enumerate() {
        if pre && !abi {
            protected_gprs[idx] = true;
        }
    }
    for &r in map.buf_regs.values() {
        if r.class == RegClass::Gpr && usize::from(r.index) < 13 {
            protected_gprs[usize::from(r.index)] = true;
        }
    }
    for (&b, &r) in &map.buf_len_regs {
        if r.class == RegClass::Gpr && usize::from(r.index) < 13 && !root_only_bufs.contains(&b) {
            protected_gprs[usize::from(r.index)] = true;
        }
    }

    let mut shifted_bufs = Vec::with_capacity(spec.shifted_bufs.len());
    for (k, sb) in spec.shifted_bufs.iter().enumerate() {
        if !map.buf_regs.contains_key(&sb.orig_buf) {
            return None;
        }
        let r_sh = reserved_shifted[k];
        if r_sh.index == 9 {
            return None;
        }
        if let Some(slot) = used_gprs.get_mut(usize::from(r_sh.index)) {
            *slot = true;
            protected_gprs[usize::from(r_sh.index)] = true;
        }
        shifted_bufs.push(((next_syn_buf + k) as u8, r_sh, sb.clone()));
    }

    let mut inv_gprs = BTreeMap::new();
    let mut inv_vecs = BTreeMap::new();
    let mut const_vecs = BTreeMap::new();
    let mut used_vecs = [false; MAX_SAFE_VEC as usize];
    let mut root_gpr_cache = super::super::batch_0d1d_scalar::root_arg_regs(func, map);
    for &r in root_gpr_cache.values() {
        if r.class == RegClass::Vec {
            let idx = usize::from(r.index);
            if idx >= MAX_SAFE_VEC as usize {
                return None;
            }
            used_vecs[idx] = true;
        }
    }
    for (&nid, &r) in pre_cache {
        root_gpr_cache.entry(nid).or_insert(r);
        if r.class == RegClass::Gpr
            && usize::from(r.index) < 13
            && !matches!(func.nodes[nid].op, Op::SliceLen(_))
        {
            protected_gprs[usize::from(r.index)] = true;
        }
    }

    let root = &func.regions[func.root_region];
    let mut scalar_root_args: Vec<(NodeId, usize)> = Vec::new();
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf
            && let Some(&r) = map.assignments.get(&arg_id)
            && r.class == RegClass::Gpr
            && usize::from(r.index) < 13
        {
            if pre_cache.contains_key(&arg_id) {
                protected_gprs[usize::from(r.index)] = true;
            } else {
                scalar_root_args.push((arg_id, usize::from(r.index)));
            }
        }
    }

    let mut post_bound_free: Vec<u8> = Vec::new();
    if !root_only_bufs.is_empty() || !scalar_root_args.is_empty() {
        let mut bound_sl = 0u64;
        let mut bound_nodes = BTreeSet::new();
        for iref in [Some(spec.bound), spec.bound2].into_iter().flatten() {
            mark_root_deps(func, iref, &mut bound_sl, &mut bound_nodes, None);
        }
        let (mut after_sl, mut after_nodes, owner_found) = root_post_deps(func, spec);
        if owner_found {
            let acc_init = match &spec.kind {
                LoopKind::Reduction { acc_init, .. } => Some(*acc_init),
                _ => spec.f32_reduce.map(|x| x.0),
            };
            for iref in [
                spec.dual_trip.map(|x| x.0),
                spec.dual_trip.map(|x| x.1),
                Some(spec.i_init),
                acc_init,
            ]
            .into_iter()
            .flatten()
            {
                mark_root_deps(func, iref, &mut after_sl, &mut after_nodes, None);
            }
            for sb in &spec.shifted_bufs {
                mark_root_deps(func, sb.offset, &mut after_sl, &mut after_nodes, None);
            }
            for &(_, iref) in &spec.invariants {
                mark_root_deps(func, iref, &mut after_sl, &mut after_nodes, None);
            }
            for &(a, b) in &spec.guard_pairs {
                mark_root_deps(func, a, &mut after_sl, &mut after_nodes, None);
                mark_root_deps(func, b, &mut after_sl, &mut after_nodes, None);
            }
            let mut has_candidate = [false; 13];
            let mut live_after_bound = [false; 13];
            let mut live_in_bound = [false; 13];
            for (&b, &r) in &map.buf_len_regs {
                if r.class == RegClass::Gpr && root_only_bufs.contains(&b) {
                    let idx = usize::from(r.index);
                    if idx < 13 && !protected_gprs[idx] {
                        has_candidate[idx] = true;
                        let bit = if usize::from(b) < 64 {
                            1u64 << b
                        } else {
                            u64::MAX
                        };
                        if (after_sl & bit) != 0 {
                            live_after_bound[idx] = true;
                        } else if (bound_sl & bit) != 0 {
                            live_in_bound[idx] = true;
                        }
                    }
                }
            }
            for &(arg_id, idx) in &scalar_root_args {
                if !protected_gprs[idx] {
                    has_candidate[idx] = true;
                    if after_nodes.contains(&arg_id) {
                        live_after_bound[idx] = true;
                    } else if bound_nodes.contains(&arg_id) {
                        live_in_bound[idx] = true;
                    }
                }
            }
            for idx in 0..13 {
                if has_candidate[idx] && !live_after_bound[idx] {
                    if live_in_bound[idx] {
                        post_bound_free.push(idx as u8);
                    } else {
                        used_gprs[idx] = false;
                    }
                }
            }
        }
    }

    let normalize_idx = spec.dual_trip.is_some()
        || (!spec.shifted_bufs.is_empty() && spec.i_init != InvariantRef::Const(0));
    let r_vec_lim_pre = if spec.dual_trip.is_none() {
        post_bound_free.pop().map(PhysReg::gpr)
    } else {
        None
    };
    let r_idx_pre = if !normalize_idx {
        post_bound_free.pop().map(PhysReg::gpr)
    } else {
        None
    };
    let is_red = matches!(spec.kind, LoopKind::Reduction { .. });

    let reserve_rbp = crate::asm::isle::regalloc::needs_frame_rbp(func, map.profile);
    let mut alloc_gpr = || -> Option<PhysReg> {
        crate::asm::isle::gpr_plan::alloc_caller_first_from_used(
            map.profile,
            &mut used_gprs,
            reserve_rbp,
        )
    };

    let r_idx = match r_idx_pre {
        Some(r) => r,
        None => alloc_gpr()?,
    };
    let r_lim = alloc_gpr()?;
    let r_vec_lim = match r_vec_lim_pre {
        Some(r) => r,
        None => alloc_gpr()?,
    };
    let r_acc = if is_red { Some(alloc_gpr()?) } else { None };
    let r_idx4 = if !spec.aos4_loads.is_empty() {
        Some(alloc_gpr()?)
    } else {
        None
    };

    for &(body_nid, iref) in &spec.invariants {
        if let InvariantRef::RootNode(rn) = iref {
            if func.nodes[rn].ty == ElemTy::F32 {
                let &r = root_gpr_cache.get(&rn)?;
                if r.class != RegClass::Vec || r.index >= MAX_SAFE_VEC {
                    return None;
                }
                used_vecs[usize::from(r.index)] = true;
                inv_vecs.insert(body_nid, r);
            } else {
                let r = if let Some(&existing) = root_gpr_cache.get(&rn) {
                    if existing.class != RegClass::Gpr {
                        return None;
                    }
                    existing
                } else {
                    let g = alloc_gpr()?;
                    root_gpr_cache.insert(rn, g);
                    g
                };
                inv_gprs.insert(body_nid, r);
            }
        }
    }
    for &r in inv_gprs.values() {
        if usize::from(r.index) < MAX_SAFE_GPR as usize {
            used_gprs[usize::from(r.index)] = true;
        }
    }

    let mut tmp_reserved_mask = 0u16;
    for (idx, &used) in used_gprs[..MAX_SAFE_GPR as usize].iter().enumerate() {
        if used {
            tmp_reserved_mask |= 1u16 << idx;
        }
    }
    if (0..MAX_SAFE_GPR).all(|g| (tmp_reserved_mask & (1u16 << g)) != 0) {
        return None;
    }

    let mut skip_const_nodes: BTreeSet<NodeId> = BTreeSet::new();
    let mut cmp_bias_consts: Vec<i64> = Vec::new();
    let mut const_uses: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut ops = Vec::new();
    for &bn in &spec.vec_body_eval_order {
        ops.clear();
        func.nodes[bn].op.operands(&mut ops);
        for &op_id in &ops {
            *const_uses.entry(op_id).or_default() += 1;
        }
    }
    let vec_const = |nid: NodeId| {
        spec.vec_invariants.iter().find_map(|&(k, r)| match r {
            InvariantRef::Const(c) if k == nid => Some(c),
            _ => None,
        })
    };
    let mut maybe_skip = |nid: NodeId| {
        if const_uses.get(&nid).copied().unwrap_or(0) <= 1 {
            skip_const_nodes.insert(nid);
        }
    };
    let mut extra_byte_masks: Vec<i64> = Vec::new();
    let mut multistep_widens = 0u8;
    let mut extra_cmp_vecs = 0u8;
    for &bn in &spec.vec_body_eval_order {
        if needs_multistep_widen(func, bn, spec.elem_ty) {
            multistep_widens += 1;
        }
        if spec.elem_ty.bytes() == 1
            && let Op::Shl(_, b) | Op::Ushr(_, b) = func.nodes[bn].op
            && let Some(c) = vec_const(b)
        {
            extra_byte_masks.push(byte_shift_mask(&func.nodes[bn].op, c));
            maybe_skip(b);
        }
        match func.nodes[bn].op {
            Op::Cmp(ck, a, b) if spec.elem_ty.is_unsigned() => {
                extra_cmp_vecs += 1;
                let const_pair = vec_const(b)
                    .map(|c| (a, b, c, true))
                    .or_else(|| vec_const(a).map(|c| (b, a, c, false)));
                if let Some((_, c_nid, c, const_is_rhs)) = const_pair
                    && let Some((_, sign_bit, biased)) =
                        super::super::simd_match_cmp::unsigned_cmp_bias(
                            ck,
                            c,
                            const_is_rhs,
                            spec.class.lane_bits(),
                            true,
                        )
                {
                    cmp_bias_consts.push(sign_bit);
                    cmp_bias_consts.push(biased);
                    maybe_skip(c_nid);
                }
            }
            Op::Select { cond, f_val, .. }
                if !spec.elem_ty.is_float()
                    && matches!(func.nodes[cond].op, Op::Cmp(..))
                    && vec_const(f_val) == Some(0) =>
            {
                maybe_skip(f_val);
            }
            _ => {}
        }
    }
    for &(k, iref) in &spec.vec_invariants {
        if let InvariantRef::Const(c) = iref
            && !skip_const_nodes.contains(&k)
        {
            const_vecs.entry(c).or_insert(PhysReg::vec(0));
        }
    }
    for c in cmp_bias_consts.into_iter().chain(extra_byte_masks) {
        const_vecs.entry(c).or_insert(PhysReg::vec(0));
    }
    if multistep_widens > 0 {
        const_vecs.entry(0).or_insert(PhysReg::vec(0));
    }

    let reserved_vecs = used_vecs.iter().filter(|&&u| u).count() as u8;
    let fixed_vecs = reserved_vecs + (inv_gprs.len() + const_vecs.len()) as u8;
    let stride2_extra = if matches!(
        spec.kind,
        LoopKind::Map {
            store_stride: 2,
            ..
        }
    ) {
        4u8
    } else {
        0u8
    };
    let body_need = if !spec.aos4_loads.is_empty() {
        10u8
    } else {
        (spec.vec_body_eval_order.len() as u8
            + extra_cmp_vecs
            + multistep_widens * 3
            + stride2_extra)
            .max(1)
    };
    let acc_needed = if is_red {
        4u8
    } else if spec.f32_reduce.is_some() {
        1u8
    } else {
        0u8
    };
    let can_unroll8 = !is_red
        && spec.f32_reduce.is_none()
        && spec.aos4_loads.is_empty()
        && matches!(
            &spec.kind,
            LoopKind::Map {
                stores,
                store_stride: 1
            } if stores.len() == 1
        )
        && spec.vec_body_eval_order.len() <= 2
        && fixed_vecs + 8 <= MAX_SAFE_VEC;
    let mut unroll_factor = if spec.f32_reduce.is_some() || !spec.aos4_loads.is_empty() {
        1usize
    } else if can_unroll8 {
        8usize
    } else if acc_needed + fixed_vecs + body_need <= MAX_SAFE_VEC {
        4usize
    } else {
        2usize
    };
    let const_trip = match (spec.bound2, spec.dual_trip, spec.i_init, spec.bound) {
        (None, None, InvariantRef::Const(lo), InvariantRef::Const(hi)) if hi > lo => {
            Some(hi.saturating_sub(lo))
        }
        (
            None,
            Some((InvariantRef::Const(i1), InvariantRef::Const(b1))),
            InvariantRef::Const(i0),
            InvariantRef::Const(b0),
        ) if b0 > i0 && b1 > i1 => Some(b0.saturating_sub(i0).min(b1.saturating_sub(i1))),
        _ => None,
    };
    if let Some(k) = const_trip
        && k >= spec.ymm_lanes as i64
    {
        if k < (2 * spec.ymm_lanes) as i64 {
            unroll_factor = 1;
        } else if k < (4 * spec.ymm_lanes) as i64 {
            unroll_factor = unroll_factor.min(2);
        } else if k < (8 * spec.ymm_lanes) as i64 {
            unroll_factor = unroll_factor.min(4);
        }
    }

    let mut alloc_vec = || -> Option<PhysReg> {
        let idx = (0..MAX_SAFE_VEC as usize).find(|&i| !used_vecs[i])?;
        used_vecs[idx] = true;
        Some(PhysReg::vec(idx as u8))
    };

    let v_accs = if is_red {
        let a0 = alloc_vec()?;
        let a1 = if unroll_factor > 1 { alloc_vec()? } else { a0 };
        let [a2, a3] = if unroll_factor > 2 {
            [alloc_vec()?, alloc_vec()?]
        } else {
            [a0, a1]
        };
        [a0, a1, a2, a3]
    } else if spec.f32_reduce.is_some() {
        let a0 = alloc_vec()?;
        [a0, a0, a0, a0]
    } else {
        [PhysReg::vec(0); 4]
    };

    for &body_nid in inv_gprs.keys() {
        inv_vecs.insert(body_nid, alloc_vec()?);
    }
    let const_keys: Vec<i64> = const_vecs.keys().copied().collect();
    for c in const_keys {
        const_vecs.insert(c, alloc_vec()?);
    }

    let next_vec = used_vecs
        .iter()
        .rposition(|&u| u)
        .map_or(0, |p| (p + 1) as u8);
    if next_vec + body_need > MAX_SAFE_VEC {
        return None;
    }

    Some(LowerPlan {
        class: spec.class,
        elem_ty: spec.elem_ty,
        ymm_lanes: spec.ymm_lanes,
        unroll_k: spec.ymm_lanes * unroll_factor,
        cmp_kind: spec.cmp_kind,
        theta_body: spec.theta_body,
        root_owner: spec.root_owner,
        post_start: spec.post_start,
        acc_slot: spec.acc_slot,
        bound: spec.bound,
        bound2: spec.bound2,
        i_init: spec.i_init,
        kind: spec.kind.clone(),
        r_idx,
        r_lim,
        r_vec_lim,
        r_acc,
        r_idx4,
        tmp_reserved_mask,
        inv_gprs,
        inv_vecs,
        const_vecs,
        v_accs,
        unroll_factor,
        next_free_vec: next_vec,
        body_eval_order: spec.vec_body_eval_order.clone(),
        shifted_bufs,
        f32_reduce: spec.f32_reduce,
        aos4_loads: spec.aos4_loads.clone(),
    })
}
