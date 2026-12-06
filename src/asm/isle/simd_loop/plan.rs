//! Register allocation and unroll planning for counted `Theta` SIMD loops.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BufAccess, CmpKind, ElemTy, Function, NodeId, Op, PhysReg, RegMap, Region, RegionId,
};

use super::super::monoid_avx2::cold_host::region_has_host_effect;
use super::detect::{
    collect_single_theta, empty_branch_const_val, is_discharged_safety_assert,
    region_contains_theta,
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
    let u = unwrap_bounds_and_int_cast(func, nid);
    match func.nodes[u].op {
        Op::Shl(a, b) => {
            unwrap_bounds_and_int_cast(func, a) == tb_i && const_int_val(func, b) == Some(1)
        }
        Op::Mul(a, b) => {
            (unwrap_bounds_and_int_cast(func, a) == tb_i && const_int_val(func, b) == Some(2))
                || (unwrap_bounds_and_int_cast(func, b) == tb_i
                    && const_int_val(func, a) == Some(2))
        }
        Op::Add(a, b) => {
            unwrap_bounds_and_int_cast(func, a) == tb_i
                && unwrap_bounds_and_int_cast(func, b) == tb_i
        }
        _ => false,
    }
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
            let stores = vec![
                super::StoreSpec {
                    buf: even.0,
                    val_node: even.2,
                    shift_slot: None,
                },
                super::StoreSpec {
                    buf: odd.0,
                    val_node: odd.2,
                    shift_slot: None,
                },
            ];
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
    idx == d.tb_i || d.alt_iv == Some(idx)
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
        Op::Load { buf, idx, .. } => {
            if !load_idx_ok(d, &mut shift, nid, *buf, *idx) {
                return false;
            }
            let Some(bdecl) = d.func.bufs.get(usize::from(*buf)) else {
                return false;
            };
            let load_ok = if d.u8_load_and_minmax {
                matches!(bdecl.elem_ty, ElemTy::U8 | ElemTy::I8)
            } else {
                bdecl.elem_ty.bytes() == d.elem_ty.bytes()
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
            if d.allow_shifts_and_mul
                || (d.elem_ty.bytes() == 1 && matches!(node.op, Op::Shl(..) | Op::Ushr(..))) =>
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
        Op::Cast { val, to, .. } => {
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
            return false;
        }
        Op::Min(..) | Op::Max(..)
            if if d.u8_load_and_minmax {
                d.elem_ty != ElemTy::U8 || node.ty != ElemTy::U8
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
    for &r in map.buf_regs.values() {
        if let Some(slot) = used_gprs.get_mut(usize::from(r.index)) {
            *slot = true;
        }
    }
    let root = &func.regions[func.root_region];
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf
            && let Some(&r) = map.assignments.get(&arg_id)
            && let Some(slot) = used_gprs.get_mut(usize::from(r.index))
        {
            *slot = true;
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
        let idx = (0..MAX_SAFE_GPR as usize).find(|&i| i != 9 && !used[i])?;
        used[idx] = true;
        out.push(PhysReg::gpr(idx as u8));
    }
    Some(out)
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
    let mut used_gprs = *pre_used_gprs;
    mark_abi_used_gprs(func, map, &mut used_gprs);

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
        }
        shifted_bufs.push(((next_syn_buf + k) as u8, r_sh, sb.clone()));
    }

    let mut alloc_gpr = || -> Option<PhysReg> {
        let idx = (0..MAX_SAFE_GPR as usize).find(|&i| !used_gprs[i])?;
        used_gprs[idx] = true;
        Some(PhysReg::gpr(idx as u8))
    };

    let r_idx = alloc_gpr()?;
    let r_lim = alloc_gpr()?;
    let r_vec_lim = alloc_gpr()?;
    let r_acc = if matches!(spec.kind, LoopKind::Reduction { .. }) {
        Some(alloc_gpr()?)
    } else {
        None
    };

    let mut inv_gprs = BTreeMap::new();
    let mut const_vecs = BTreeMap::new();
    let mut root_gpr_cache = super::super::batch_0d1d_scalar::root_arg_regs(func, map);
    for (&nid, &r) in pre_cache {
        root_gpr_cache.entry(nid).or_insert(r);
    }

    for &(body_nid, iref) in &spec.invariants {
        if let InvariantRef::RootNode(rn) = iref {
            let r = if let Some(&existing) = root_gpr_cache.get(&rn) {
                existing
            } else {
                let g = alloc_gpr()?;
                root_gpr_cache.insert(rn, g);
                g
            };
            inv_gprs.insert(body_nid, r);
        }
    }
    let tmp_gpr_start = used_gprs
        .iter()
        .rposition(|&u| u)
        .map_or(0, |p| (p + 1) as u8);
    // Require at least 2 scratch GPRs for prelude/scalar_epilogue expression evaluation.
    if tmp_gpr_start + 2 > MAX_SAFE_GPR {
        return None;
    }

    let mut skip_const_nodes: BTreeSet<NodeId> = BTreeSet::new();
    let mut cmp_bias_consts: Vec<i64> = Vec::new();
    let mut const_uses: BTreeMap<NodeId, usize> = BTreeMap::new();
    for &bn in &spec.vec_body_eval_order {
        let mut ops = Vec::new();
        func.nodes[bn].op.operands(&mut ops);
        for op_id in ops {
            *const_uses.entry(op_id).or_default() += 1;
        }
    }
    let mut extra_byte_masks: Vec<i64> = Vec::new();
    for &bn in &spec.vec_body_eval_order {
        if spec.elem_ty.bytes() == 1
            && let Op::Shl(_, b) | Op::Ushr(_, b) = func.nodes[bn].op
            && let Some(c) = spec.vec_invariants.iter().find_map(|&(k, r)| match r {
                InvariantRef::Const(c) if k == b => Some(c),
                _ => None,
            })
        {
            extra_byte_masks.push(byte_shift_mask(&func.nodes[bn].op, c));
            if const_uses.get(&b).copied().unwrap_or(0) <= 1 {
                skip_const_nodes.insert(b);
            }
        }
        match func.nodes[bn].op {
            Op::Cmp(ck, a, b) if spec.elem_ty.is_unsigned() => {
                let const_pair = spec.vec_invariants.iter().find_map(|&(k, r)| match r {
                    InvariantRef::Const(c) if k == b => Some((a, b, c, true)),
                    InvariantRef::Const(c) if k == a => Some((b, a, c, false)),
                    _ => None,
                });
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
                    if const_uses.get(&c_nid).copied().unwrap_or(0) <= 1 {
                        skip_const_nodes.insert(c_nid);
                    }
                }
            }
            Op::Select { cond, f_val, .. }
                if matches!(func.nodes[cond].op, Op::Cmp(..))
                    && spec
                        .vec_invariants
                        .iter()
                        .any(|&(k, r)| k == f_val && matches!(r, InvariantRef::Const(0))) =>
            {
                if const_uses.get(&f_val).copied().unwrap_or(0) <= 1 {
                    skip_const_nodes.insert(f_val);
                }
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
    let multistep_widens = spec
        .vec_body_eval_order
        .iter()
        .filter(|&&bn| needs_multistep_widen(func, bn, spec.elem_ty))
        .count() as u8;
    if multistep_widens > 0 {
        const_vecs.entry(0).or_insert(PhysReg::vec(0));
    }

    let fixed_vecs = (inv_gprs.len() + const_vecs.len()) as u8;
    let extra_cmp_vecs = if spec.elem_ty.is_unsigned() {
        spec.vec_body_eval_order
            .iter()
            .filter(|&&bn| matches!(func.nodes[bn].op, Op::Cmp(..)))
            .count() as u8
    } else {
        0
    };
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
    let body_need = (spec.vec_body_eval_order.len() as u8
        + extra_cmp_vecs
        + multistep_widens * 3
        + stride2_extra)
        .max(1);
    let acc_needed = if matches!(spec.kind, LoopKind::Reduction { .. }) {
        4u8
    } else {
        0u8
    };
    let mut unroll_factor = if acc_needed + fixed_vecs + body_need <= MAX_SAFE_VEC {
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
        }
    }

    let mut next_vec = 0u8;
    let mut alloc_vec = || -> Option<PhysReg> {
        if next_vec >= MAX_SAFE_VEC {
            return None;
        }
        let v = PhysReg::vec(next_vec);
        next_vec += 1;
        Some(v)
    };

    let v_accs = if matches!(spec.kind, LoopKind::Reduction { .. }) {
        let a0 = alloc_vec()?;
        if unroll_factor == 1 {
            [a0, a0, a0, a0]
        } else if unroll_factor == 2 {
            let a1 = alloc_vec()?;
            [a0, a1, a0, a1]
        } else {
            let a1 = alloc_vec()?;
            [a0, a1, alloc_vec()?, alloc_vec()?]
        }
    } else {
        [PhysReg::vec(0); 4]
    };

    let mut inv_vecs = BTreeMap::new();
    for (&body_nid, &gpr) in &inv_gprs {
        let _ = gpr;
        inv_vecs.insert(body_nid, alloc_vec()?);
    }
    let const_keys: Vec<i64> = const_vecs.keys().copied().collect();
    for c in const_keys {
        const_vecs.insert(c, alloc_vec()?);
    }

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
        tmp_gpr_start,
        inv_gprs,
        inv_vecs,
        const_vecs,
        v_accs,
        unroll_factor,
        next_free_vec: next_vec,
        body_eval_order: spec.vec_body_eval_order.clone(),
        shifted_bufs,
    })
}

fn is_positive_bound_guard_rec(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if expect_pos_on_true && let Op::BitAnd(a, b) = func.nodes[pred].op {
        return is_positive_bound_guard_rec(func, a, true, depth + 1)
            && is_positive_bound_guard_rec(func, b, true, depth + 1);
    }
    let Op::Cmp(kind, lhs, rhs) = func.nodes[pred].op else {
        return false;
    };
    let lhs_c = const_int_val(func, lhs);
    let rhs_c = const_int_val(func, rhs);
    if expect_pos_on_true {
        matches!(
            (kind, lhs_c, rhs_c),
            (CmpKind::Ugt | CmpKind::Gt | CmpKind::Ne, _, Some(0))
                | (CmpKind::Ult | CmpKind::Lt | CmpKind::Ne, Some(0), _)
                | (CmpKind::Ge, _, Some(1))
                | (CmpKind::Le, Some(1), _)
        )
    } else {
        matches!(
            (kind, lhs_c, rhs_c),
            (CmpKind::Ule | CmpKind::Le | CmpKind::Eq, _, Some(0))
                | (CmpKind::Uge | CmpKind::Ge | CmpKind::Eq, Some(0), _)
        )
    }
}

pub(super) fn is_empty_guard_candidate(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
) -> bool {
    is_empty_guard_candidate_rec(func, pred, expect_pos_on_true, 0)
}

fn is_empty_guard_candidate_rec(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if expect_pos_on_true && let Op::BitAnd(a, b) = func.nodes[pred].op {
        return is_empty_guard_candidate_rec(func, a, true, depth + 1)
            && is_empty_guard_candidate_rec(func, b, true, depth + 1);
    }
    is_positive_bound_guard_rec(func, pred, expect_pos_on_true, depth)
        || matches!(
            (&func.nodes[pred].op, expect_pos_on_true),
            (
                Op::Cmp(
                    CmpKind::Ult | CmpKind::Lt | CmpKind::Ugt | CmpKind::Gt,
                    _,
                    _
                ),
                true,
            ) | (
                Op::Cmp(
                    CmpKind::Ule | CmpKind::Le | CmpKind::Uge | CmpKind::Ge,
                    _,
                    _
                ),
                false,
            )
        )
}

pub(in crate::asm::isle) fn empty_guard_matches(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    i_init: InvariantRef,
    bound: InvariantRef,
    cmp_kind: CmpKind,
    ctx: &OuterContext,
) -> bool {
    let resolve = |n: NodeId| resolve_invariant(func, n, ctx);
    empty_guard_matches_rec(
        func,
        pred,
        expect_pos_on_true,
        i_init,
        bound,
        cmp_kind,
        &resolve,
        0,
    )
}

pub(super) fn empty_guard_matches_fn(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    i_init: InvariantRef,
    bound: InvariantRef,
    cmp_kind: CmpKind,
    resolve: &dyn Fn(NodeId) -> Option<InvariantRef>,
) -> bool {
    empty_guard_matches_rec(
        func,
        pred,
        expect_pos_on_true,
        i_init,
        bound,
        cmp_kind,
        resolve,
        0,
    )
}

fn empty_guard_matches_rec(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    i_init: InvariantRef,
    bound: InvariantRef,
    cmp_kind: CmpKind,
    resolve: &dyn Fn(NodeId) -> Option<InvariantRef>,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if expect_pos_on_true && let Op::BitAnd(a, b) = func.nodes[pred].op {
        return empty_guard_matches_rec(func, a, true, i_init, bound, cmp_kind, resolve, depth + 1)
            && empty_guard_matches_rec(func, b, true, i_init, bound, cmp_kind, resolve, depth + 1);
    }
    if matches!(i_init, InvariantRef::Const(0))
        && is_positive_bound_guard_rec(func, pred, expect_pos_on_true, depth)
    {
        return true;
    }
    let Op::Cmp(ck, lhs, rhs) = func.nodes[pred].op else {
        return false;
    };
    let (pred_signed, l, r) = match (expect_pos_on_true, ck) {
        (true, CmpKind::Ult) | (false, CmpKind::Uge) => (false, lhs, rhs),
        (true, CmpKind::Ugt) | (false, CmpKind::Ule) => (false, rhs, lhs),
        (true, CmpKind::Lt) | (false, CmpKind::Ge) => (true, lhs, rhs),
        (true, CmpKind::Gt) | (false, CmpKind::Le) => (true, rhs, lhs),
        _ => return false,
    };
    if (cmp_kind == CmpKind::Lt) != pred_signed {
        return false;
    }
    resolve(l) == Some(i_init) && resolve(r) == Some(bound)
}

pub(in crate::asm::isle) fn match_empty_skip_gamma(
    func: &Function,
    inner_g: NodeId,
    allow_cold_in_loop_br: bool,
) -> Option<(RegionId, NodeId, Option<i64>, bool, NodeId)> {
    let Op::Gamma { pred, branches, .. } = &func.nodes[inner_g].op else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }
    let br0 = branches[0];
    let br1 = branches[1];
    let (empty_br, loop_br, expect_pos_on_true) = match (
        region_contains_theta(func, br0),
        region_contains_theta(func, br1),
    ) {
        (false, true) => (br0, br1, true),
        (true, false) => (br1, br0, false),
        _ => return None,
    };
    if region_has_host_effect(func, empty_br)
        || !is_empty_guard_candidate(func, *pred, expect_pos_on_true)
    {
        return None;
    }
    let (empty_val, _) = empty_branch_const_val(func, empty_br)?;
    if !allow_cold_in_loop_br && region_has_host_effect(func, loop_br) {
        return None;
    }
    if func.regions[loop_br].nodes.iter().any(|&n| {
        matches!(func.nodes[n].op, Op::Div(..) | Op::Rem(..))
            || (matches!(func.nodes[n].op, Op::SafetyAssert { .. })
                && !is_discharged_safety_assert(func, &func.nodes[n].op))
    }) {
        return None;
    }
    let theta_node = collect_single_theta(func, loop_br, allow_cold_in_loop_br)?;
    Some((loop_br, theta_node, empty_val, expect_pos_on_true, *pred))
}
