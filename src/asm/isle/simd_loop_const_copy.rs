//! Straight-line 0D constant-trip `vmovdqu` copy/fill emission (`16 <= N <= 64`)
//! and shared SIMD widening/pack emission helpers for `simd_loop`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, CmpKind, ElemTy, Function, MachineOp, NodeId, Op, PhysReg, RegMap, SafetyWitness,
};

use super::super::batch_0d1d_scalar::build_synced_function_with_peaks;
use super::super::monoid_avx2::cold_host::{
    emit_mid_loop_cold, emit_post_loop_cold_chain, emit_pre_loop_cold_chain_reserved,
    has_cold_ops_after,
};
use super::super::patterns::{
    LoweredBlock, LoweredFunction, LoweredOp, PackedSimdInfo, SelectedClass,
};
use super::super::simd_loop_scalar::eval_root_target;
use super::detect::detect_counted_loop_chain;
use super::plan::mark_abi_used_gprs;
use super::{CountedLoopSpec, InvariantRef, LoopKind, LowerPlan, MAX_SAFE_GPR, MAX_SAFE_VEC};

#[derive(Clone, Copy)]
enum ConstStoreOp {
    Copy {
        src_buf: u8,
        src_disp: i32,
        dst_buf: u8,
        dst_disp: i32,
    },
    Fill {
        dst_buf: u8,
        dst_disp: i32,
        val: InvariantRef,
    },
}

struct ConstLoopPlan {
    trip: i64,
    ops: Vec<ConstStoreOp>,
}

/// Emits a `SimdPack` lane-packing instruction onto `blk`.
pub(in crate::asm::isle) fn emit_pack_lane(
    blk: &mut LoweredBlock,
    class: SelectedClass,
    opc: u8,
    l: u8,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    src_ty: ElemTy,
    dst_ty: ElemTy,
) {
    let mut mask = [0u8; 32];
    mask[0] = opc;
    mask[1] = 0xA0;
    mask[2] = l & 1;
    blk.push(
        LoweredOp::Shuffle {
            dst,
            lhs,
            rhs,
            mask,
            lanes: class.lanes(),
        },
        class,
        None,
        MachineOp::SimdPack {
            dst,
            lhs,
            rhs,
            src_ty,
            dst_ty,
            saturating: false,
        },
    );
}

fn emit_pack_zero(
    blk: &mut LoweredBlock,
    class: SelectedClass,
    opc: u8,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    src_ty: ElemTy,
    dst_ty: ElemTy,
) {
    emit_pack_lane(blk, class, opc, 0, dst, lhs, rhs, src_ty, dst_ty);
}

/// Emits a tagged `LoweredOp::Shuffle` instruction onto `blk`.
pub(in crate::asm::isle) fn emit_shuf_tag(
    blk: &mut LoweredBlock,
    class: SelectedClass,
    tag: u8,
    imm8: u8,
    dst: PhysReg,
    lhs: PhysReg,
    rhs: PhysReg,
    lanes: u8,
) {
    let mut mask = [0u8; 32];
    mask[0] = imm8;
    mask[1] = tag;
    blk.emit(
        LoweredOp::Shuffle {
            dst,
            lhs,
            rhs,
            mask,
            lanes,
        },
        class,
        None,
    );
}

/// Emits a single- or multi-step widening vector load for `bty -> plan.elem_ty`.
pub(in crate::asm::isle) fn emit_widening_load(
    blk: &mut LoweredBlock,
    plan: &LowerPlan,
    dst: PhysReg,
    buf: u8,
    bty: ElemTy,
    b_disp: i32,
    alloc_v: &mut dyn FnMut() -> Option<PhysReg>,
) -> Option<()> {
    match (bty, plan.elem_ty) {
        (ElemTy::I8 | ElemTy::U8, ElemTy::I16 | ElemTy::U16)
        | (ElemTy::U16, ElemTy::I32 | ElemTy::U32)
        | (ElemTy::U32, ElemTy::I64 | ElemTy::U64) => {
            blk.emit(
                LoweredOp::LoadExtend {
                    dst,
                    buf,
                    idx: Some(plan.r_idx),
                    disp: b_disp,
                    src_ty: bty,
                    dst_ty: plan.elem_ty,
                    lanes: plan.ymm_lanes as u8,
                },
                plan.class,
                None,
            );
            Some(())
        }
        (ElemTy::U8, ElemTy::I32 | ElemTy::U32) => {
            let zero = *plan.const_vecs.get(&0)?;
            let (t0, lo, hi) = (alloc_v()?, alloc_v()?, alloc_v()?);
            blk.emit(
                LoweredOp::LoadExtend {
                    dst: t0,
                    buf,
                    idx: Some(plan.r_idx),
                    disp: b_disp,
                    src_ty: ElemTy::U8,
                    dst_ty: ElemTy::U16,
                    lanes: 8,
                },
                SelectedClass::VecI16x16,
                None,
            );
            emit_pack_zero(
                blk,
                SelectedClass::VecI16x16,
                0x61,
                lo,
                t0,
                zero,
                ElemTy::U16,
                ElemTy::U32,
            );
            emit_pack_zero(
                blk,
                SelectedClass::VecI16x16,
                0x69,
                hi,
                t0,
                zero,
                ElemTy::U16,
                ElemTy::U32,
            );
            emit_shuf_tag(blk, SelectedClass::VecI32x8, 0xC0, 1, dst, lo, hi, 8);
            Some(())
        }
        (ElemTy::U8 | ElemTy::U16, ElemTy::I64 | ElemTy::U64) => {
            let zero = *plan.const_vecs.get(&0)?;
            let (t0, t1, t2) = (alloc_v()?, alloc_v()?, alloc_v()?);
            if bty == ElemTy::U8 {
                blk.emit(
                    LoweredOp::LoadExtend {
                        dst: t0,
                        buf,
                        idx: Some(plan.r_idx),
                        disp: b_disp,
                        src_ty: ElemTy::U8,
                        dst_ty: ElemTy::U16,
                        lanes: 4,
                    },
                    SelectedClass::VecI16x16,
                    None,
                );
            } else {
                blk.vld(
                    SelectedClass::VecI16x16,
                    t0,
                    buf,
                    Some(plan.r_idx),
                    b_disp,
                    ElemTy::U16,
                    4,
                );
            }
            emit_pack_zero(
                blk,
                SelectedClass::VecI16x16,
                0x61,
                t1,
                t0,
                zero,
                ElemTy::U16,
                ElemTy::U32,
            );
            emit_shuf_tag(blk, SelectedClass::VecI32x8, 0xE0, 0x50, t0, t1, t1, 8);
            emit_shuf_tag(blk, SelectedClass::VecI32x8, 0xF1, 0x0A, t0, t0, zero, 8);
            emit_shuf_tag(blk, SelectedClass::VecI32x8, 0xE0, 0xFA, t2, t1, t1, 8);
            emit_shuf_tag(blk, SelectedClass::VecI32x8, 0xF1, 0x0A, t2, t2, zero, 8);
            emit_shuf_tag(blk, SelectedClass::VecI64x4, 0xC0, 1, dst, t0, t2, 4);
            Some(())
        }
        _ => None,
    }
}

fn const_interval_trip(cmp_kind: CmpKind, init: i64, bnd: i64) -> Option<i64> {
    match cmp_kind {
        CmpKind::Ult => {
            if init < 0 || bnd < 0 {
                return None;
            }
            Some(
                (bnd as u64)
                    .saturating_sub(init as u64)
                    .min(i64::MAX as u64) as i64,
            )
        }
        CmpKind::Lt => Some(bnd.checked_sub(init)?.max(0)),
        _ => None,
    }
}

fn const_trip_count(spec: &CountedLoopSpec) -> Option<(i64, i64)> {
    let InvariantRef::Const(init0) = spec.i_init else {
        return None;
    };
    let InvariantRef::Const(bnd0) = spec.bound else {
        return None;
    };
    for &(gi, gb) in &spec.guard_pairs {
        let (InvariantRef::Const(gi_val), InvariantRef::Const(gb_val)) = (gi, gb) else {
            return None;
        };
        if const_interval_trip(spec.cmp_kind, gi_val, gb_val)? == 0 {
            return None;
        }
    }
    let bnd_eff = match spec.bound2 {
        Some(InvariantRef::Const(b2)) => {
            if spec.cmp_kind == CmpKind::Ult && b2 < 0 {
                return None;
            }
            bnd0.min(b2)
        }
        Some(InvariantRef::RootNode(_)) => return None,
        None => bnd0,
    };
    let mut trip = const_interval_trip(spec.cmp_kind, init0, bnd_eff)?;
    if let Some((i1_ref, b1_ref)) = spec.dual_trip {
        let (InvariantRef::Const(i1), InvariantRef::Const(b1)) = (i1_ref, b1_ref) else {
            return None;
        };
        trip = trip.min(const_interval_trip(spec.cmp_kind, i1, b1)?);
    }
    (16..=64).contains(&trip).then_some((trip, init0))
}

fn resolve_const_disp(
    spec: &CountedLoopSpec,
    slot_opt: Option<usize>,
    extra: i32,
    base_extra: i64,
    trip: i64,
) -> Option<i32> {
    let off = match slot_opt {
        Some(slot) => match spec.shifted_bufs.get(slot)?.offset {
            InvariantRef::Const(c) if c >= 0 => c,
            _ => return None,
        },
        None => 0,
    };
    let byte_off = off.checked_add(i64::from(extra))?.checked_add(base_extra)?;
    if byte_off < 0 {
        return None;
    }
    let end = byte_off.checked_add(trip)?;
    i32::try_from(end).ok()?;
    i32::try_from(byte_off).ok()
}

fn qualify_const_loop(
    func: &Function,
    map: &RegMap,
    spec: &CountedLoopSpec,
) -> Option<ConstLoopPlan> {
    if !matches!(spec.elem_ty, ElemTy::U8 | ElemTy::I8) {
        return None;
    }
    let LoopKind::Map {
        stores,
        store_stride: 1,
    } = &spec.kind
    else {
        return None;
    };
    if stores.is_empty() {
        return None;
    }
    let (trip, i_init) = const_trip_count(spec)?;
    let base_extra = if i_init == 0 {
        0
    } else if i_init > 0 && spec.shifted_bufs.is_empty() && spec.dual_trip.is_none() {
        i_init
    } else if i_init > 0 && spec.dual_trip.is_some() {
        0
    } else {
        return None;
    };

    let chunks_per_copy = if trip == 16 || trip == 32 { 1 } else { 2 };
    let mut vec_regs_needed = 0usize;
    let mut accounted_nodes = BTreeSet::new();
    let mut written_bufs = BTreeSet::new();
    let mut written_groups = BTreeSet::new();
    let mut read_srcs = Vec::new();
    let mut ops = Vec::with_capacity(stores.len());

    for st in stores {
        let dst_decl = func.bufs.get(usize::from(st.buf))?;
        if written_bufs.contains(&st.buf)
            || written_groups.contains(&dst_decl.alias_group)
            || !map.buf_regs.contains_key(&st.buf)
        {
            return None;
        }
        let dst_disp = resolve_const_disp(spec, st.shift_slot, 0, base_extra, trip)?;
        if read_srcs.iter().any(|&(rb, rg, rdisp)| {
            (rb == st.buf || rg == dst_decl.alias_group) && rdisp != dst_disp
        }) {
            return None;
        }
        let load_nid = match func.nodes[st.val_node].op {
            Op::Cast { val, to, .. }
                if to.bytes() == 1
                    && func.nodes[val].ty.bytes() == 1
                    && matches!(func.nodes[val].op, Op::Load { .. }) =>
            {
                accounted_nodes.insert(st.val_node);
                val
            }
            _ => st.val_node,
        };
        if let Op::Load { buf: src_buf, .. } = func.nodes[load_nid].op {
            let src_decl = func.bufs.get(usize::from(src_buf))?;
            if src_decl.elem_ty.bytes() != 1
                || !map.buf_regs.contains_key(&src_buf)
                || written_bufs.contains(&src_buf)
                || written_groups.contains(&src_decl.alias_group)
            {
                return None;
            }
            let extra_load = spec.load_byte_offsets.get(&load_nid).copied().unwrap_or(0);
            let src_slot = spec.load_shift_slots.get(&load_nid).copied();
            let src_disp = resolve_const_disp(spec, src_slot, extra_load, base_extra, trip)?;
            if (src_buf == st.buf || src_decl.alias_group == dst_decl.alias_group)
                && src_disp != dst_disp
            {
                return None;
            }
            read_srcs.push((src_buf, src_decl.alias_group, src_disp));
            accounted_nodes.insert(load_nid);
            vec_regs_needed += chunks_per_copy;
            ops.push(ConstStoreOp::Copy {
                src_buf,
                src_disp,
                dst_buf: st.buf,
                dst_disp,
            });
        } else {
            let val = spec
                .invariants
                .iter()
                .find_map(|&(k, r)| (k == st.val_node).then_some(r))?;
            vec_regs_needed += 1;
            ops.push(ConstStoreOp::Fill {
                dst_buf: st.buf,
                dst_disp,
                val,
            });
        }
        written_bufs.insert(st.buf);
        written_groups.insert(dst_decl.alias_group);
    }

    if !spec
        .body_eval_order
        .iter()
        .all(|nid| accounted_nodes.contains(nid))
        || vec_regs_needed > usize::from(MAX_SAFE_VEC)
    {
        return None;
    }

    Some(ConstLoopPlan { trip, ops })
}

/// Lowers straight-line 0D constant-trip `u8`/`i8` copy/fill chains (`16 <= N <= 64`)
/// directly to unrolled `vmovdqu` loads/stores without any loop preheader.
pub(super) fn try_emit_const_small_copy_fill(
    func: &Function,
    _safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if profile != ArchProfile::X86_64Avx2 || !map.stack_slots.is_empty() || func.bufs.is_empty() {
        return None;
    }
    let chain = detect_counted_loop_chain(func)?;
    let plans: Vec<ConstLoopPlan> = chain
        .specs
        .iter()
        .map(|spec| qualify_const_loop(func, map, spec))
        .collect::<Option<Vec<_>>>()?;

    let pre = emit_pre_loop_cold_chain_reserved(
        func,
        map,
        chain.loop_region,
        chain.specs[0].pre_end,
        &chain.bailouts,
        &[],
    )?;
    let mut blocks = pre.blocks;
    let mut cur_blk = pre.cur_blk;
    let mut cold_cache = pre.cache;
    let mut cur_used_gprs = pre.used_gprs;
    mark_abi_used_gprs(func, map, &mut cur_used_gprs);
    let pre_aliases = pre.aliases;
    let mut max_peak_gpr = 0usize;
    let mut max_peak_vec = 0usize;
    let mut max_vec_lanes = 16u8;

    for (j, (spec, cplan)) in chain.specs.iter().zip(&plans).enumerate() {
        if j > 0 {
            (blocks, cur_blk, cold_cache, cur_used_gprs) = emit_mid_loop_cold(
                func,
                map,
                blocks,
                cur_blk,
                chain.loop_region,
                chain.specs[j - 1].post_start,
                spec.pre_end,
                &cold_cache,
                &pre_aliases,
                &cur_used_gprs,
            )?;
            mark_abi_used_gprs(func, map, &mut cur_used_gprs);
        }

        let n = cplan.trip as i32;
        let vec_lanes: u8 = if n >= 32 { 32 } else { 16 };
        max_vec_lanes = max_vec_lanes.max(vec_lanes);
        let step = i32::from(vec_lanes);
        let chunk_offs: [i32; 2] = [0, n - step];
        let chunks = if n == step {
            &chunk_offs[..1]
        } else {
            &chunk_offs[..2]
        };

        let mut loop_used_gprs = cur_used_gprs;
        let mut loop_cache = cold_cache.clone();
        let mut fill_gprs: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
        for op in &cplan.ops {
            if let ConstStoreOp::Fill {
                val: InvariantRef::RootNode(rn),
                ..
            } = op
                && !fill_gprs.contains_key(rn)
            {
                let r_fill = if let Some(&existing) = loop_cache.get(rn) {
                    existing
                } else {
                    let idx = (0..usize::from(MAX_SAFE_GPR)).find(|&i| !loop_used_gprs[i])?;
                    loop_used_gprs[idx] = true;
                    let r = PhysReg::gpr(idx as u8);
                    let mut next_tmp = loop_used_gprs
                        .iter()
                        .rposition(|&u| u)
                        .map_or(0, |p| (p + 1) as u8);
                    eval_root_target(
                        func,
                        &mut blocks[cur_blk],
                        InvariantRef::RootNode(*rn),
                        r,
                        &mut loop_cache,
                        &pre_aliases,
                        &mut next_tmp,
                    )?;
                    max_peak_gpr = max_peak_gpr.max(usize::from(next_tmp));
                    r
                };
                fill_gprs.insert(*rn, r_fill);
            }
        }

        // Load/broadcast EVERY chunk before emitting ANY store so overlapping
        // `[0..W]` + `[N-W..N]` (and in-place `src == dst`) updates stay exact.
        let mut next_vec = 0u8;
        let mut pending_stores: Vec<(u8, i32, PhysReg)> =
            Vec::with_capacity(cplan.ops.len() * chunks.len());
        for op in &cplan.ops {
            match *op {
                ConstStoreOp::Copy {
                    src_buf,
                    src_disp,
                    dst_buf,
                    dst_disp,
                } => {
                    for &chunk_off in chunks {
                        let v = PhysReg::vec(next_vec);
                        next_vec += 1;
                        blocks[cur_blk].vld(
                            SelectedClass::VecU8x32,
                            v,
                            src_buf,
                            None,
                            src_disp + chunk_off,
                            ElemTy::U8,
                            vec_lanes,
                        );
                        pending_stores.push((dst_buf, dst_disp + chunk_off, v));
                    }
                }
                ConstStoreOp::Fill {
                    dst_buf,
                    dst_disp,
                    val,
                } => {
                    let v = PhysReg::vec(next_vec);
                    next_vec += 1;
                    match val {
                        InvariantRef::Const(c) => {
                            let imm = i64::from(c as u8);
                            blocks[cur_blk].bcast_i(
                                SelectedClass::Scalar64,
                                v,
                                imm,
                                ElemTy::U8,
                                vec_lanes,
                            );
                        }
                        InvariantRef::RootNode(rn) => {
                            let r_fill = *fill_gprs.get(&rn)?;
                            blocks[cur_blk].bcast_r(
                                SelectedClass::Scalar64,
                                v,
                                r_fill,
                                ElemTy::U8,
                                vec_lanes,
                            );
                        }
                    }
                    for &chunk_off in chunks {
                        pending_stores.push((dst_buf, dst_disp + chunk_off, v));
                    }
                }
            }
        }
        for (dst_buf, disp, v) in pending_stores {
            blocks[cur_blk].vst(
                SelectedClass::VecU8x32,
                dst_buf,
                None,
                disp,
                v,
                ElemTy::U8,
                vec_lanes,
            );
        }
        max_peak_vec = max_peak_vec.max(usize::from(next_vec));
    }

    let last_post = chain.specs.last()?.post_start;
    let has_non_mem_ret = func.return_tys.iter().any(|t| !t.is_mem_token());
    let blocks = if !chain.bailouts.is_empty()
        || has_non_mem_ret
        || last_post < func.regions[chain.loop_region].nodes.len()
        || has_cold_ops_after(func, chain.loop_region, last_post)
    {
        emit_post_loop_cold_chain(
            func,
            map,
            blocks,
            cur_blk,
            chain.loop_region,
            last_post,
            &chain.bailouts,
            &pre_aliases,
            &[],
            &[],
            &cold_cache,
        )?
    } else {
        blocks[cur_blk].ret(Vec::new());
        blocks
    };

    Some(build_synced_function_with_peaks(
        func,
        map,
        profile,
        SelectedClass::VecU8x32,
        blocks,
        Some(PackedSimdInfo {
            class: SelectedClass::VecU8x32,
            lanes: max_vec_lanes,
            block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
            is_counted_loop: false,
        }),
        false,
        max_peak_gpr,
        max_peak_vec,
        false,
    ))
}
