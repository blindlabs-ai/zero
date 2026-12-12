//! Decoupled `LOAD^k -> ALU^k -> STORE^k` vector chunk scheduler for `simd_loop`.
//!
//! When `unroll_factor >= 2` on a `LoopKind::Map` loop and every load/store pair
//! is proven disjoint via `T1` [`MemSliceToken`] commutation (`effects_commute`)
//! and distinct buffer identity, unrolled vector chunks are batched as
//! `LOAD^k -> ALU^k -> STORE^k` to eliminate Zen-2 4K-page store-to-load
//! forwarding false aliasing. Any aliasing hazard or `ymm` register exhaustion
//! fails closed to standard interleaved `LOAD(c) -> ALU(c) -> STORE(c)` emission.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BufAccess, EffectAccess, ElemTy, Function, MachineOperand, MemSliceToken, NodeId, Op, PhysReg,
    RegClass, RegMap, SafetyWitness, effects_commute, node_slice_token,
};

use super::super::patterns::{LoweredBlock, LoweredOp, op_to_alu};
use super::super::simd_loop_emit::{emit_non_load_dag_node, emit_stride2_stores};
use super::{
    CountedLoopSpec, InvariantRef, LoopKind, LowerPlan, MAX_SAFE_VEC, REDUCE_TMP0, StoreSpec,
    collect_f32_select_operands, emit_widening_load, needs_multistep_widen,
};

/// Mutable YMM register watermark across unrolled vector chunks.
pub(in crate::asm::isle) struct VecChunkState {
    pub(in crate::asm::isle) next_v: u8,
    pub(in crate::asm::isle) peak_v: u8,
}

/// Read-only lowering context passed to `lcs_emit`.
pub(in crate::asm::isle) struct LoopEmitCtx<'a> {
    pub(in crate::asm::isle) func: &'a Function,
    pub(in crate::asm::isle) safety: Option<&'a SafetyWitness>,
    pub(in crate::asm::isle) map: &'a RegMap,
    pub(in crate::asm::isle) spec: &'a CountedLoopSpec,
    pub(in crate::asm::isle) plan: &'a LowerPlan,
}

pub(in crate::asm::isle) struct VecPool {
    base_v: u8,
    cap_v: u8,
    free_mask: u16,
    pub(super) peak_v: u8,
}

impl VecPool {
    pub(super) fn new(base_v: u8, initial_peak: u8, cap_v: u8) -> Self {
        let mut free_mask = 0u16;
        for v in base_v..cap_v {
            free_mask |= 1u16 << v;
        }
        Self {
            base_v,
            cap_v,
            free_mask,
            peak_v: initial_peak.max(base_v),
        }
    }

    fn alloc(&mut self) -> Option<PhysReg> {
        if self.free_mask == 0 {
            return None;
        }
        let bit = self.free_mask.trailing_zeros() as u8;
        if bit >= self.cap_v {
            return None;
        }
        self.free_mask &= !(1u16 << bit);
        self.peak_v = self.peak_v.max(bit + 1);
        Some(PhysReg::vec(bit))
    }

    pub(super) fn free(&mut self, reg: PhysReg) {
        if reg.index >= self.base_v && reg.index < self.cap_v {
            self.free_mask |= 1u16 << reg.index;
        }
    }
}

pub(in crate::asm::isle) enum ChunkAlloc<'a> {
    Pooled {
        pool: &'a mut VecPool,
        temps: Vec<PhysReg>,
    },
    Linear(&'a mut VecChunkState),
}

impl ChunkAlloc<'_> {
    pub(in crate::asm::isle) fn alloc(&mut self) -> Option<PhysReg> {
        match self {
            Self::Pooled { pool, .. } => pool.alloc(),
            Self::Linear(state) => {
                if state.next_v >= MAX_SAFE_VEC {
                    return None;
                }
                let r = PhysReg::vec(state.next_v);
                state.next_v += 1;
                state.peak_v = state.peak_v.max(state.next_v);
                Some(r)
            }
        }
    }

    pub(in crate::asm::isle) fn alloc_temp(&mut self) -> Option<PhysReg> {
        let r = self.alloc()?;
        if let Self::Pooled { temps, .. } = self {
            temps.push(r);
        }
        Some(r)
    }

    pub(in crate::asm::isle) fn release_temps(&mut self) {
        if let Self::Pooled { pool, temps } = self {
            for r in temps.drain(..) {
                pool.free(r);
            }
        }
    }
}

const fn safe_vec_cap(kind: &LoopKind) -> u8 {
    match kind {
        LoopKind::Reduction { .. } => REDUCE_TMP0,
        LoopKind::Map { .. } => MAX_SAFE_VEC,
    }
}

fn eff_load_buf(spec: &CountedLoopSpec, plan: &LowerPlan, load_nid: NodeId, orig_buf: u8) -> u8 {
    spec.load_shift_slots
        .get(&load_nid)
        .and_then(|&slot| plan.shifted_bufs.get(slot))
        .map_or(orig_buf, |x| x.0)
}

fn eff_store_buf(plan: &LowerPlan, st: &StoreSpec) -> u8 {
    st.shift_slot
        .and_then(|slot| plan.shifted_bufs.get(slot))
        .map_or(st.buf, |x| x.0)
}

pub(in crate::asm::isle) fn resolve_vec_operand(
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
    id: NodeId,
    regs: &BTreeMap<NodeId, PhysReg>,
) -> Option<PhysReg> {
    regs.get(&id)
        .or_else(|| plan.inv_vecs.get(&id))
        .copied()
        .or_else(|| {
            spec.invariants.iter().find_map(|&(k, r)| match r {
                InvariantRef::Const(c) if k == id => plan.const_vecs.get(&c).copied(),
                _ => None,
            })
        })
}

fn load_source_node(func: &Function, elem_ty: ElemTy, nid: NodeId) -> Option<(NodeId, u8, bool)> {
    match func.nodes[nid].op {
        Op::Load { buf, .. } => {
            let widen = func
                .bufs
                .get(usize::from(buf))
                .is_some_and(|b| b.elem_ty.bytes() < elem_ty.bytes());
            Some((nid, buf, widen))
        }
        Op::Cast { val, .. } => {
            if let Op::Load { buf, .. } = func.nodes[val].op
                && let Some(bty) = func.bufs.get(usize::from(buf)).map(|b| b.elem_ty)
                && bty.bytes() < elem_ty.bytes()
            {
                Some((val, buf, true))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Returns `true` iff every load and store in the unrolled `Map` batch commutes
/// under `T1` [`MemSliceToken`] `effects_commute` with disjoint buffers and zero barriers.
fn can_use_lcs_batching(env: &LoopEmitCtx<'_>) -> bool {
    let (func, plan) = (env.func, env.plan);
    if plan.unroll_factor < 2 {
        return false;
    }
    let LoopKind::Map {
        stores,
        store_stride: 1,
    } = &plan.kind
    else {
        return false;
    };
    if stores.is_empty() {
        return false;
    }
    let mut store_tokens = Vec::with_capacity(stores.len());
    for st in stores {
        let Some(decl) = func.bufs.get(usize::from(st.buf)) else {
            return false;
        };
        if decl.access != BufAccess::MutNoAlias
            || (env.safety.is_none() && decl.known_len().is_none())
        {
            return false;
        }
        store_tokens.push((st.buf, MemSliceToken::from_buf_decl(decl, true)));
    }
    for &nid in &plan.body_eval_order {
        if let Some(tok) = node_slice_token(func, nid)
            && tok.access == EffectAccess::HostIo
        {
            return false;
        }
        if let Some((load_nid, load_buf, _)) = load_source_node(func, plan.elem_ty, nid) {
            let Some(load_decl) = func.bufs.get(usize::from(load_buf)) else {
                return false;
            };
            if env.safety.is_none() && load_decl.known_len().is_none() {
                return false;
            }
            let Some(load_tok) = node_slice_token(func, load_nid) else {
                return false;
            };
            let eff_lbuf = eff_load_buf(env.spec, plan, load_nid, load_buf);
            for &(store_buf, store_tok) in &store_tokens {
                if load_buf == store_buf
                    || eff_lbuf == store_buf
                    || !effects_commute(load_tok, store_tok)
                {
                    return false;
                }
            }
        }
    }
    true
}

fn emit_load_dag_node(
    env: &LoopEmitCtx<'_>,
    blk: &mut LoweredBlock,
    disp: i32,
    nid: NodeId,
    alloc: &mut ChunkAlloc<'_>,
) -> Option<PhysReg> {
    let (func, spec, plan) = (env.func, env.spec, env.plan);
    let (load_nid, buf, is_widen) = load_source_node(func, plan.elem_ty, nid)?;
    let dst = alloc.alloc()?;
    let extra = spec.load_byte_offsets.get(&load_nid).copied().unwrap_or(0);
    if is_widen {
        let bty = func.bufs.get(usize::from(buf))?.elem_ty;
        let b_disp = ((disp / i32::from(plan.elem_ty.bytes())) * i32::from(bty.bytes()))
            .checked_add(extra)?;
        emit_widening_load(
            blk,
            plan,
            dst,
            eff_load_buf(spec, plan, load_nid, buf),
            bty,
            b_disp,
            &mut || alloc.alloc_temp(),
        )?;
        alloc.release_temps();
    } else {
        blk.vld(
            plan.class,
            dst,
            eff_load_buf(spec, plan, load_nid, buf),
            Some(plan.r_idx),
            disp.checked_add(extra)?,
            plan.elem_ty,
            plan.ymm_lanes as u8,
        );
    }
    Some(dst)
}

fn emit_chunk_stores_or_reduce(
    env: &LoopEmitCtx<'_>,
    blk: &mut LoweredBlock,
    disp: i32,
    regs: &BTreeMap<NodeId, PhysReg>,
    acc_dst: Option<PhysReg>,
    alloc: &mut ChunkAlloc<'_>,
) -> Option<()> {
    let (spec, plan) = (env.spec, env.plan);
    match &plan.kind {
        LoopKind::Reduction {
            op, vec_elem_root, ..
        } => {
            let acc = acc_dst?;
            blk.valu_r(
                plan.class,
                op.alu_kind(),
                acc,
                acc,
                resolve_vec_operand(spec, plan, *vec_elem_root, regs)?,
                plan.elem_ty,
            );
        }
        LoopKind::Map {
            stores,
            store_stride: 1,
        } => {
            for st in stores {
                blk.vst(
                    plan.class,
                    eff_store_buf(plan, st),
                    Some(plan.r_idx),
                    disp,
                    resolve_vec_operand(spec, plan, st.val_node, regs)?,
                    plan.elem_ty,
                    plan.ymm_lanes as u8,
                );
            }
        }
        LoopKind::Map {
            stores,
            store_stride: 2,
        } if stores.len() == 2 => {
            let (v_even, v_odd) = (
                resolve_vec_operand(spec, plan, stores[0].val_node, regs)?,
                resolve_vec_operand(spec, plan, stores[1].val_node, regs)?,
            );
            emit_stride2_stores(blk, plan, disp, stores, v_even, v_odd, &mut || {
                alloc.alloc()
            })?;
        }
        LoopKind::Map { .. } => return None,
    }
    Some(())
}

pub(super) fn compute_body_last_use_ext(
    func: &Function,
    order: &[NodeId],
    plan: &LowerPlan,
    skip_aos4: bool,
) -> BTreeMap<NodeId, usize> {
    let mut last_use: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut ops = Vec::new();
    for (step, &nid) in order.iter().enumerate() {
        if (skip_aos4 && plan.aos4_loads.contains_key(&nid))
            || load_source_node(func, plan.elem_ty, nid).is_some()
        {
            continue;
        }
        if let Op::Select { .. } = func.nodes[nid].op
            && plan.elem_ty == ElemTy::F32
        {
            ops.clear();
            if collect_f32_select_operands(func, nid, &mut ops) {
                for &op_id in &ops {
                    last_use.insert(op_id, step);
                }
                continue;
            }
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            last_use.insert(op_id, step);
        }
    }
    if let LoopKind::Map { stores, .. } = &plan.kind {
        for st in stores {
            last_use.insert(st.val_node, usize::MAX);
        }
    }
    if let Some((_, elem_root)) = plan.f32_reduce {
        last_use.insert(elem_root, usize::MAX);
    }
    last_use
}

fn compute_body_last_use(env: &LoopEmitCtx<'_>) -> BTreeMap<NodeId, usize> {
    compute_body_last_use_ext(env.func, &env.plan.body_eval_order, env.plan, false)
}

fn collect_folded_mem_loads(
    env: &LoopEmitCtx<'_>,
    lane_bytes: i32,
) -> (BTreeMap<NodeId, (NodeId, NodeId)>, BTreeSet<NodeId>) {
    let (func, plan) = (env.func, env.plan);
    let mut folded_alu = BTreeMap::new();
    let mut folded_loads = BTreeSet::new();
    if plan.elem_ty.is_float() {
        return (folded_alu, folded_loads);
    }
    let mut use_count: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut ops = Vec::new();
    for &nid in &plan.body_eval_order {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            *use_count.entry(op_id).or_default() += 1;
        }
    }
    if let LoopKind::Map { stores, .. } = &plan.kind {
        for st in stores {
            *use_count.entry(st.val_node).or_default() += 1;
        }
    }
    let max_chunk_disp = ((plan.unroll_factor.saturating_sub(1)) as i32).saturating_mul(lane_bytes);
    let can_fold = |op_nid: NodeId, folded: &BTreeSet<NodeId>| -> bool {
        let Some((load_nid, buf, false)) = load_source_node(func, plan.elem_ty, op_nid) else {
            return false;
        };
        if load_nid != op_nid
            || folded.contains(&op_nid)
            || use_count.get(&op_nid).copied().unwrap_or(0) != 1
            || buf == u8::MAX
            || eff_load_buf(env.spec, plan, load_nid, buf) != buf
        {
            return false;
        }
        let Some(bdecl) = func.bufs.get(usize::from(buf)) else {
            return false;
        };
        if bdecl.access != BufAccess::ReadOnly || bdecl.elem_ty.bytes() != plan.elem_ty.bytes() {
            return false;
        }
        let base_ok = env
            .map
            .buf_regs
            .get(&buf)
            .is_some_and(|r| r.class == RegClass::Gpr && r.index != 9 && r.index < 14);
        let extra = env
            .spec
            .load_byte_offsets
            .get(&load_nid)
            .copied()
            .unwrap_or(0);
        base_ok && extra >= 0 && max_chunk_disp.checked_add(extra).is_some()
    };
    for &nid in &plan.body_eval_order {
        let (a, b) = match func.nodes[nid].op {
            Op::BitXor(a, b) | Op::BitOr(a, b) | Op::BitAnd(a, b) => (a, b),
            Op::Add(a, b) if plan.class == super::SelectedClass::VecI32x8 => (a, b),
            _ => continue,
        };
        if a == b {
            continue;
        }
        if can_fold(b, &folded_loads) {
            folded_loads.insert(b);
            folded_alu.insert(nid, (a, b));
        } else if can_fold(a, &folded_loads) {
            folded_loads.insert(a);
            folded_alu.insert(nid, (b, a));
        }
    }
    (folded_alu, folded_loads)
}

fn try_emit_lcs_map_batch(
    env: &LoopEmitCtx<'_>,
    blk: &mut LoweredBlock,
    lane_bytes: i32,
    state: &mut VecChunkState,
) -> Option<()> {
    if !can_use_lcs_batching(env) {
        return None;
    }
    let (func, plan) = (env.func, env.plan);
    let k = plan.unroll_factor;
    let safe_cap = safe_vec_cap(&plan.kind);
    let (folded_alu, folded_loads) = collect_folded_mem_loads(env, lane_bytes);
    let load_count = plan
        .body_eval_order
        .iter()
        .filter(|&&nid| {
            !folded_loads.contains(&nid) && load_source_node(func, plan.elem_ty, nid).is_some()
        })
        .count();
    let store_count = match &plan.kind {
        LoopKind::Map { stores, .. } => stores.len(),
        LoopKind::Reduction { .. } => 0,
    };
    let batch_live_vecs = k.saturating_mul(load_count.max(store_count));
    if usize::from(plan.next_free_vec).saturating_add(batch_live_vecs) > usize::from(safe_cap) {
        return None;
    }
    let last_use = compute_body_last_use(env);
    let mut pool = VecPool::new(plan.next_free_vec, state.peak_v, safe_cap);
    let mut scratch_blk = LoweredBlock {
        id: blk.id,
        region: blk.region,
        align16: blk.align16,
        is_loop_header: blk.is_loop_header,
        instrs: Vec::new(),
    };
    let mut chunk_regs: Vec<BTreeMap<NodeId, PhysReg>> = vec![BTreeMap::new(); k];

    {
        let mut alloc = ChunkAlloc::Pooled {
            pool: &mut pool,
            temps: Vec::new(),
        };
        for (c, regs) in chunk_regs.iter_mut().enumerate() {
            let disp = (c as i32) * lane_bytes;
            for &nid in &plan.body_eval_order {
                if !folded_loads.contains(&nid)
                    && load_source_node(func, plan.elem_ty, nid).is_some()
                {
                    let dst = emit_load_dag_node(env, &mut scratch_blk, disp, nid, &mut alloc)?;
                    regs.insert(nid, dst);
                }
            }
        }
        for (c, regs) in chunk_regs.iter_mut().enumerate() {
            let disp = (c as i32) * lane_bytes;
            for (step, &nid) in plan.body_eval_order.iter().enumerate() {
                if let Some(&(other_nid, load_nid)) = folded_alu.get(&nid) {
                    let dst = alloc.alloc()?;
                    let vl = resolve_vec_operand(env.spec, plan, other_nid, regs)?;
                    let Op::Load { buf, .. } = func.nodes[load_nid].op else {
                        return None;
                    };
                    let extra = env
                        .spec
                        .load_byte_offsets
                        .get(&load_nid)
                        .copied()
                        .unwrap_or(0);
                    let mem_disp = disp.checked_add(extra).filter(|&d| d >= 0)?;
                    let (ak, _, _) = op_to_alu(&func.nodes[nid].op)?;
                    scratch_blk.emit(
                        LoweredOp::Alu {
                            kind: ak,
                            dst,
                            lhs: vl,
                            rhs: MachineOperand::Mem {
                                buf,
                                index: Some(plan.r_idx),
                                disp: mem_disp,
                                elem_bytes: plan.elem_ty.bytes(),
                            },
                            elem_ty: plan.elem_ty,
                        },
                        plan.class,
                        None,
                    );
                    regs.insert(nid, dst);
                } else if !folded_loads.contains(&nid)
                    && load_source_node(func, plan.elem_ty, nid).is_none()
                {
                    emit_non_load_dag_node(env, &mut scratch_blk, nid, regs, &mut alloc)?;
                }
                let candidates: Vec<PhysReg> = regs.values().copied().collect();
                for r in candidates {
                    if r.index >= plan.next_free_vec
                        && !regs.iter().any(|(&n, &reg)| {
                            reg == r && last_use.get(&n).copied().unwrap_or(0) > step
                        })
                        && let ChunkAlloc::Pooled { pool: p, .. } = &mut alloc
                    {
                        p.free(r);
                    }
                }
                regs.retain(|&n, _| last_use.get(&n).copied().unwrap_or(0) > step);
            }
        }
        for (c, regs) in chunk_regs.iter().enumerate() {
            let disp = (c as i32) * lane_bytes;
            emit_chunk_stores_or_reduce(env, &mut scratch_blk, disp, regs, None, &mut alloc)?;
        }
    }

    blk.instrs.extend(scratch_blk.instrs);
    state.peak_v = state.peak_v.max(pool.peak_v);
    state.next_v = plan.next_free_vec;
    Some(())
}

fn emit_vec_chunk(
    env: &LoopEmitCtx<'_>,
    blk: &mut LoweredBlock,
    disp: i32,
    state: &mut VecChunkState,
    regs: &mut BTreeMap<NodeId, PhysReg>,
    acc_dst: Option<PhysReg>,
) -> Option<()> {
    let (func, plan) = (env.func, env.plan);
    let mut alloc = ChunkAlloc::Linear(state);
    for &nid in &plan.body_eval_order {
        if load_source_node(func, plan.elem_ty, nid).is_some() {
            let dst = emit_load_dag_node(env, blk, disp, nid, &mut alloc)?;
            regs.insert(nid, dst);
        } else {
            emit_non_load_dag_node(env, blk, nid, regs, &mut alloc)?;
        }
    }
    emit_chunk_stores_or_reduce(env, blk, disp, regs, acc_dst, &mut alloc)
}

/// Emits the unrolled vector loop body onto `blk`, choosing batched `LOAD^k -> ALU^k -> STORE^k`
/// when `can_use_lcs_batching` and YMM headroom both succeed, or failing closed to interleaved
/// per-chunk `LOAD(c) -> ALU(c) -> STORE(c)` emission.
pub(in crate::asm::isle) fn emit_unrolled_loop_body(
    env: &LoopEmitCtx<'_>,
    blk: &mut LoweredBlock,
    lane_bytes: i32,
    state: &mut VecChunkState,
) -> Option<()> {
    if try_emit_lcs_map_batch(env, blk, lane_bytes, state).is_some() {
        return Some(());
    }
    let (func, plan) = (env.func, env.plan);
    let extra_cmp = if plan.elem_ty.is_unsigned() {
        plan.body_eval_order
            .iter()
            .filter(|&&bn| matches!(func.nodes[bn].op, Op::Cmp(..)))
            .count() as u8
    } else {
        0
    };
    let extra_widen = plan
        .body_eval_order
        .iter()
        .filter(|&&bn| needs_multistep_widen(func, bn, plan.elem_ty))
        .count() as u8
        * 3;
    let extra_stride2 = if matches!(
        plan.kind,
        LoopKind::Map {
            store_stride: 2,
            ..
        }
    ) {
        4u8
    } else {
        0u8
    };
    let needed_per_chunk =
        plan.body_eval_order.len() as u8 + extra_cmp + extra_widen + extra_stride2;
    for c in 0..plan.unroll_factor {
        if c > 0 && state.next_v + needed_per_chunk > MAX_SAFE_VEC {
            state.next_v = plan.next_free_vec;
        }
        emit_vec_chunk(
            env,
            blk,
            (c as i32) * lane_bytes,
            state,
            &mut BTreeMap::new(),
            plan.v_accs.get(c).copied(),
        )?;
    }
    Some(())
}
