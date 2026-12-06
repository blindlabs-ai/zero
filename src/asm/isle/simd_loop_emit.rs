//! AVX2 multi-block emission for `simd_loop`.

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op,
    PhysReg, RegClass, RegMap, SafetyWitness,
};

use super::batch_0d1d_scalar::build_synced_function_with_peaks;
use super::lower::class_for_elem;
use super::monoid_avx2::cold_host::{
    PreColdResult, emit_mid_loop_cold, emit_post_loop_cold_chain, has_cold_ops_after,
};
use super::patterns::{
    LoweredBlock, LoweredFunction, LoweredOp, PackedSimdInfo, SelectedClass, UnaryKind,
    node_domain, op_to_alu,
};
use super::simd_loop::{
    CountedLoopChain, CountedLoopSpec, InvariantRef, LoopKind, LowerPlan, MAX_SAFE_VEC,
    REDUCE_TMP0, REDUCE_TMP1, alloc_free_gpr, build_lower_plan, byte_shift_mask, emit_pack_lane,
    emit_shuf_tag, emit_widening_load, match_f32_minmax_select, needs_multistep_widen,
};
use super::simd_loop_scalar::{emit_scalar_epilogue, eval_root_target_masked};

pub(super) fn emit_vec_guard(
    blk: &mut LoweredBlock,
    cmp_kind: CmpKind,
    r_idx: PhysReg,
    r_lim: PhysReg,
    r_vec_lim: PhysReg,
    unroll_k: usize,
    b_epi_guard: usize,
    b_vec_pre: usize,
) {
    emit_vec_guard_ext(
        blk,
        cmp_kind,
        r_idx,
        r_lim,
        r_vec_lim,
        unroll_k,
        b_epi_guard,
        b_vec_pre,
        false,
    );
}

fn emit_vec_guard_ext(
    blk: &mut LoweredBlock,
    cmp_kind: CmpKind,
    r_idx: PhysReg,
    r_lim: PhysReg,
    r_vec_lim: PhysReg,
    unroll_k: usize,
    b_epi_guard: usize,
    b_vec_pre: usize,
    init_is_zero: bool,
) {
    let mask = !((unroll_k as i64) - 1);
    if cmp_kind == CmpKind::Ult && init_is_zero {
        blk.alu_i(AluKind::And, r_vec_lim, r_lim, mask, ElemTy::U64);
        blk.cbr_i(CmpKind::Eq, r_vec_lim, 0, b_epi_guard);
        blk.jmp(b_vec_pre);
        return;
    }
    let skip_cmp = if cmp_kind == CmpKind::Lt {
        CmpKind::Le
    } else {
        CmpKind::Ule
    };
    blk.cbr_r(skip_cmp, r_lim, r_idx, b_epi_guard);
    blk.alu_r(AluKind::Sub, r_vec_lim, r_lim, r_idx, ElemTy::U64);
    blk.alu_i(AluKind::And, r_vec_lim, r_vec_lim, mask, ElemTy::U64);
    blk.cbr_i(CmpKind::Eq, r_vec_lim, 0, b_epi_guard);
    blk.alu_r(AluKind::Add, r_vec_lim, r_vec_lim, r_idx, ElemTy::U64);
    blk.jmp(b_vec_pre);
}

pub(super) fn emit_simd_loop_chain(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    chain: &CountedLoopChain,
    pre: PreColdResult,
    pre_reserved_gprs: &[PhysReg],
) -> Option<LoweredFunction> {
    let outer_blk_region = if !chain.bailouts.is_empty() {
        chain.loop_region
    } else {
        func.root_region
    };
    let pre_aliases = pre.aliases;
    let mut blocks = pre.blocks;
    let mut cur_blk = pre.cur_blk;
    let mut cur_cache = pre.cache;
    let mut cur_used_gprs = pre.used_gprs;
    let mut ext_map = map.clone();
    let mut next_syn_buf = func.bufs.len();
    let mut max_peak_gpr = 0usize;
    let mut max_peak_vec = 0u8;
    let mut last_plan_info = None;
    let mut extra_live_gprs: Vec<PhysReg> = Vec::new();
    let mut sh_cursor = 0usize;

    for (j, spec) in chain.specs.iter().enumerate() {
        if j > 0 {
            let prev_post = chain.specs[j - 1].post_start;
            (blocks, cur_blk, cur_cache, cur_used_gprs) = emit_mid_loop_cold(
                func,
                &ext_map,
                blocks,
                cur_blk,
                chain.loop_region,
                prev_post,
                spec.pre_end,
                &cur_cache,
                &pre_aliases,
                &cur_used_gprs,
            )?;
        }
        let sh_end = sh_cursor + spec.shifted_bufs.len();
        let spec_reserved = pre_reserved_gprs.get(sh_cursor..sh_end)?;
        sh_cursor = sh_end;
        let plan = build_lower_plan(
            func,
            &ext_map,
            spec,
            &cur_used_gprs,
            &cur_cache,
            next_syn_buf,
            spec_reserved,
        )?;
        next_syn_buf += plan.shifted_bufs.len();
        for &(b_syn, r_sh, _) in &plan.shifted_bufs {
            ext_map.buf_regs.insert(b_syn, r_sh);
            if let Some(slot) = cur_used_gprs.get_mut(usize::from(r_sh.index)) {
                *slot = true;
            }
            extra_live_gprs.push(r_sh);
        }
        let env = LoopEmitCtx {
            func,
            safety,
            map: &ext_map,
            spec,
            plan: &plan,
        };
        let (next_blk, peak_vec) = emit_single_loop_blocks(
            &env,
            outer_blk_region,
            &mut blocks,
            cur_blk,
            &cur_cache,
            &pre_aliases,
        )?;
        cur_blk = next_blk;
        max_peak_gpr = max_peak_gpr.max(usize::from(plan.first_tmp_gpr()?.index));
        max_peak_vec = max_peak_vec.max(peak_vec);
        last_plan_info = Some((
            plan.class,
            plan.ymm_lanes as u8,
            plan.root_owner,
            plan.post_start,
            plan.acc_slot,
            plan.r_acc,
        ));
    }

    let (primary_class, lanes_u8, root_owner, post_start, acc_slot, r_acc) = last_plan_info?;
    let has_non_mem_ret = func.return_tys.iter().any(|t| !t.is_mem_token());
    let blocks = if !chain.bailouts.is_empty()
        || has_non_mem_ret
        || post_start < func.regions[chain.loop_region].nodes.len()
        || has_cold_ops_after(func, chain.loop_region, post_start)
    {
        let mut live_gprs: Vec<PhysReg> = r_acc.into_iter().collect();
        live_gprs.extend(extra_live_gprs);
        let owner_bindings: Vec<(NodeId, usize, PhysReg)> = acc_slot
            .zip(r_acc)
            .map(|(slot, r)| (root_owner, slot, r))
            .into_iter()
            .collect();
        emit_post_loop_cold_chain(
            func,
            &ext_map,
            blocks,
            cur_blk,
            chain.loop_region,
            post_start,
            &chain.bailouts,
            &pre_aliases,
            &live_gprs,
            &owner_bindings,
            &cur_cache,
        )?
    } else {
        blocks[cur_blk].ret(r_acc.into_iter().collect());
        blocks
    };

    Some(build_synced_function_with_peaks(
        func,
        &ext_map,
        profile,
        primary_class,
        blocks,
        Some(PackedSimdInfo {
            class: primary_class,
            lanes: lanes_u8,
            block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
            is_counted_loop: true,
        }),
        true,
        max_peak_gpr,
        usize::from(max_peak_vec),
        false,
    ))
}

fn emit_single_loop_blocks(
    env: &LoopEmitCtx<'_>,
    outer_blk_region: crate::ir::RegionId,
    blocks: &mut Vec<LoweredBlock>,
    b_pre: usize,
    pre_cache: &BTreeMap<NodeId, PhysReg>,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<(usize, u8)> {
    let (func, spec, plan) = (env.func, env.spec, env.plan);
    let body_id = plan.theta_body;
    let base = blocks.len();
    let (b_vec_guard, b_vec_pre, b_vec_hdr, b_vec_post, b_epi_guard, b_epi_hdr, b_exit) = (
        base,
        base + 1,
        base + 2,
        base + 3,
        base + 4,
        base + 5,
        base + 6,
    );
    for off in 0..7 {
        blocks.push(LoweredBlock {
            id: base + off,
            region: if matches!(off, 1 | 2 | 3 | 5) {
                body_id
            } else {
                outer_blk_region
            },
            align16: matches!(off, 2 | 5),
            is_loop_header: matches!(off, 2 | 5),
            instrs: Vec::new(),
        });
    }

    let mut root_cache = pre_cache.clone();
    let mut prelude_tmp = 0u8;
    let normalize_idx = spec.dual_trip.is_some()
        || (!plan.shifted_bufs.is_empty() && plan.i_init != InvariantRef::Const(0));
    if normalize_idx {
        let min_ty = if plan.cmp_kind == CmpKind::Ult {
            ElemTy::U64
        } else {
            ElemTy::I64
        };
        let mut emit_clamped_trip =
            |init_r: InvariantRef, bnd_r: InvariantRef, dst_r: PhysReg| -> Option<()> {
                let mut tc = root_cache.clone();
                let mut tmp = prelude_tmp;
                eval_root_target_masked(
                    func,
                    &mut blocks[b_pre],
                    bnd_r,
                    dst_r,
                    &mut tc,
                    aliases,
                    &mut tmp,
                    plan.tmp_reserved_mask,
                )?;
                if init_r != InvariantRef::Const(0) {
                    eval_root_target_masked(
                        func,
                        &mut blocks[b_pre],
                        init_r,
                        plan.r_idx,
                        &mut tc,
                        aliases,
                        &mut tmp,
                        plan.tmp_reserved_mask,
                    )?;
                    blocks[b_pre].push_alu(
                        SelectedClass::Scalar64,
                        AluKind::Max,
                        dst_r,
                        dst_r,
                        MachineOperand::Reg(plan.r_idx),
                        min_ty,
                        64,
                    );
                    blocks[b_pre].alu_r(AluKind::Sub, dst_r, dst_r, plan.r_idx, ElemTy::U64);
                } else if min_ty == ElemTy::I64 {
                    blocks[b_pre].push_alu(
                        SelectedClass::Scalar64,
                        AluKind::Max,
                        dst_r,
                        dst_r,
                        MachineOperand::Imm(0),
                        ElemTy::I64,
                        64,
                    );
                }
                Some(())
            };
        emit_clamped_trip(plan.i_init, plan.bound, plan.r_lim)?;
        if let Some((i1, b1)) = spec.dual_trip {
            emit_clamped_trip(i1, b1, plan.r_vec_lim)?;
            blocks[b_pre].push_alu(
                SelectedClass::Scalar64,
                AluKind::Min,
                plan.r_lim,
                plan.r_lim,
                MachineOperand::Reg(plan.r_vec_lim),
                ElemTy::U64,
                64,
            );
        }
    } else {
        eval_root_target_masked(
            func,
            &mut blocks[b_pre],
            plan.bound,
            plan.r_lim,
            &mut root_cache,
            aliases,
            &mut prelude_tmp,
            plan.tmp_reserved_mask,
        )?;
        if let Some(b2) = plan.bound2 {
            let min_ty = if plan.cmp_kind == CmpKind::Ult {
                ElemTy::U64
            } else {
                ElemTy::I64
            };
            let saved_tmp = prelude_tmp;
            let rhs = match b2 {
                InvariantRef::Const(c) => MachineOperand::Imm(c),
                InvariantRef::RootNode(rn) => {
                    let r = if let Some(&cached) = root_cache.get(&rn) {
                        cached
                    } else {
                        let tmp = alloc_free_gpr(&mut prelude_tmp, plan.tmp_reserved_mask)?;
                        eval_root_target_masked(
                            func,
                            &mut blocks[b_pre],
                            InvariantRef::RootNode(rn),
                            tmp,
                            &mut root_cache,
                            aliases,
                            &mut prelude_tmp,
                            plan.tmp_reserved_mask,
                        )?;
                        tmp
                    };
                    MachineOperand::Reg(r)
                }
            };
            root_cache.retain(|_, &mut r| {
                r != plan.r_lim
                    && (r.class != RegClass::Gpr
                        || r.index < saved_tmp
                        || (r.index < 16 && (plan.tmp_reserved_mask & (1u16 << r.index)) != 0))
            });
            prelude_tmp = saved_tmp;
            blocks[b_pre].push_alu(
                SelectedClass::Scalar64,
                AluKind::Min,
                plan.r_lim,
                plan.r_lim,
                rhs,
                min_ty,
                64,
            );
        }
    }
    for &(_, r_shifted, ref sb) in &plan.shifted_bufs {
        let r_base = *env.map.buf_regs.get(&sb.orig_buf)?;
        let saved_tmp = prelude_tmp;
        let r_tmp = alloc_free_gpr(&mut prelude_tmp, plan.tmp_reserved_mask)?;
        match sb.offset {
            InvariantRef::Const(c) => {
                let byte_off = c.checked_mul(i64::from(sb.elem_bytes))?;
                if let Ok(imm32) = i32::try_from(byte_off) {
                    blocks[b_pre].push_alu(
                        SelectedClass::Scalar64,
                        AluKind::Add,
                        r_tmp,
                        r_base,
                        MachineOperand::Imm(i64::from(imm32)),
                        ElemTy::U64,
                        64,
                    );
                } else {
                    blocks[b_pre].mov_i(r_tmp, byte_off);
                    blocks[b_pre].alu_r(AluKind::Add, r_tmp, r_tmp, r_base, ElemTy::U64);
                }
            }
            InvariantRef::RootNode(rn) => {
                eval_root_target_masked(
                    func,
                    &mut blocks[b_pre],
                    InvariantRef::RootNode(rn),
                    r_tmp,
                    &mut root_cache,
                    aliases,
                    &mut prelude_tmp,
                    plan.tmp_reserved_mask,
                )?;
                let sh = match sb.elem_bytes {
                    1 => 0,
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => return None,
                };
                if sh > 0 {
                    blocks[b_pre].alu_i(AluKind::Shl, r_tmp, r_tmp, sh, ElemTy::U64);
                }
                blocks[b_pre].alu_r(AluKind::Add, r_tmp, r_tmp, r_base, ElemTy::U64);
            }
        }
        blocks[b_pre].mov_r(r_shifted, r_tmp);
        root_cache.retain(|_, &mut r| {
            r.class != RegClass::Gpr
                || r.index < saved_tmp
                || (r.index < 16 && (plan.tmp_reserved_mask & (1u16 << r.index)) != 0)
        });
        prelude_tmp = saved_tmp;
    }
    for &(body_nid, iref) in &spec.invariants {
        if let InvariantRef::RootNode(rn) = iref
            && let Some(&dst_r) = plan.inv_gprs.get(&body_nid)
        {
            eval_root_target_masked(
                func,
                &mut blocks[b_pre],
                InvariantRef::RootNode(rn),
                dst_r,
                &mut root_cache,
                aliases,
                &mut prelude_tmp,
                plan.tmp_reserved_mask,
            )?;
        }
    }
    if let LoopKind::Reduction { acc_init, .. } = &plan.kind {
        eval_root_target_masked(
            func,
            &mut blocks[b_pre],
            *acc_init,
            plan.r_acc?,
            &mut root_cache,
            aliases,
            &mut prelude_tmp,
            plan.tmp_reserved_mask,
        )?;
    }
    let init_target = if normalize_idx {
        InvariantRef::Const(0)
    } else {
        plan.i_init
    };
    eval_root_target_masked(
        func,
        &mut blocks[b_pre],
        init_target,
        plan.r_idx,
        &mut root_cache,
        aliases,
        &mut prelude_tmp,
        plan.tmp_reserved_mask,
    )?;
    blocks[b_pre].jmp(b_vec_guard);

    emit_vec_guard_ext(
        &mut blocks[b_vec_guard],
        plan.cmp_kind,
        plan.r_idx,
        plan.r_lim,
        plan.r_vec_lim,
        plan.unroll_k,
        b_epi_guard,
        b_vec_pre,
        init_target == InvariantRef::Const(0),
    );

    let lanes_u8 = plan.ymm_lanes as u8;
    if matches!(plan.kind, LoopKind::Reduction { .. }) {
        for &v_acc in &plan.v_accs[..plan.unroll_factor] {
            blocks[b_vec_pre].bcast_i(plan.class, v_acc, 0, plan.elem_ty, lanes_u8);
        }
    }
    for (&c, &vd) in &plan.const_vecs {
        blocks[b_vec_pre].bcast_i(plan.class, vd, c, plan.elem_ty, lanes_u8);
    }
    for (&bn, &vd) in &plan.inv_vecs {
        if let Some(&gpr) = plan.inv_gprs.get(&bn) {
            blocks[b_vec_pre].bcast_r(plan.class, vd, gpr, plan.elem_ty, lanes_u8);
        } else {
            blocks[b_vec_pre].push(
                LoweredOp::Alu {
                    kind: AluKind::FAdd,
                    dst: vd,
                    lhs: vd,
                    rhs: MachineOperand::Reg(vd),
                    elem_ty: ElemTy::F32,
                },
                plan.class,
                None,
                MachineOp::SimdBroadcast {
                    dst: vd,
                    src: vd,
                    lanes: lanes_u8,
                },
            );
        }
    }
    blocks[b_vec_pre].jmp(b_vec_hdr);

    let mut vec_state = VecChunkState {
        next_v: plan.next_free_vec,
        peak_v: plan.next_free_vec,
    };
    let lane_bytes = (plan.ymm_lanes * usize::from(plan.elem_ty.bytes())) as i32;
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
        if c > 0 && vec_state.next_v + needed_per_chunk > MAX_SAFE_VEC {
            vec_state.next_v = plan.next_free_vec;
        }
        emit_vec_chunk(
            env,
            &mut blocks[b_vec_hdr],
            (c as i32) * lane_bytes,
            &mut vec_state,
            &mut BTreeMap::new(),
            Some(plan.v_accs[c]),
        )?;
    }
    let mut need_peak_vec = vec_state.peak_v;
    blocks[b_vec_hdr].alu_i(
        AluKind::Add,
        plan.r_idx,
        plan.r_idx,
        plan.unroll_k as i64,
        ElemTy::U64,
    );
    blocks[b_vec_hdr].cbr_r(plan.cmp_kind, plan.r_idx, plan.r_vec_lim, b_vec_hdr);
    blocks[b_vec_hdr].jmp(b_vec_post);

    if let LoopKind::Reduction {
        hoisted_add,
        hoisted_mul,
        ..
    } = &plan.kind
    {
        let r_acc = plan.r_acc?;
        if plan.unroll_factor == 4 {
            blocks[b_vec_post].valu_r(
                plan.class,
                AluKind::Add,
                plan.v_accs[0],
                plan.v_accs[0],
                plan.v_accs[2],
                plan.elem_ty,
            );
            blocks[b_vec_post].valu_r(
                plan.class,
                AluKind::Add,
                plan.v_accs[1],
                plan.v_accs[1],
                plan.v_accs[3],
                plan.elem_ty,
            );
        }
        if plan.unroll_factor >= 2 {
            blocks[b_vec_post].valu_r(
                plan.class,
                AluKind::Add,
                plan.v_accs[0],
                plan.v_accs[0],
                plan.v_accs[1],
                plan.elem_ty,
            );
        }
        let hreduce_dst = plan.first_tmp_gpr()?;
        need_peak_vec = need_peak_vec.max(REDUCE_TMP1 + 1);
        blocks[b_vec_post].emit(
            LoweredOp::SimdHReduceSum {
                dst: hreduce_dst,
                src: plan.v_accs[0],
                tmp: PhysReg::vec(REDUCE_TMP0),
                tmp2: PhysReg::vec(REDUCE_TMP1),
                elem_ty: plan.elem_ty,
            },
            plan.class,
            None,
        );
        let sc_cls = class_for_elem(plan.elem_ty);
        if *hoisted_mul != 1 {
            blocks[b_vec_post].push_alu(
                sc_cls,
                AluKind::Mul,
                hreduce_dst,
                hreduce_dst,
                MachineOperand::Imm(*hoisted_mul),
                plan.elem_ty,
                64,
            );
        }
        blocks[b_vec_post].push_alu(
            sc_cls,
            AluKind::Add,
            r_acc,
            r_acc,
            MachineOperand::Reg(hreduce_dst),
            plan.elem_ty,
            64,
        );
        if *hoisted_add != 0 {
            let add_op = if *hoisted_add == 1 {
                MachineOperand::Reg(plan.r_vec_lim)
            } else {
                let tmp = plan.first_tmp_gpr()?;
                blocks[b_vec_post].push_alu(
                    sc_cls,
                    AluKind::Mul,
                    tmp,
                    plan.r_vec_lim,
                    MachineOperand::Imm(*hoisted_add),
                    plan.elem_ty,
                    64,
                );
                MachineOperand::Reg(tmp)
            };
            blocks[b_vec_post].push_alu(
                sc_cls,
                AluKind::Add,
                r_acc,
                r_acc,
                add_op,
                plan.elem_ty,
                64,
            );
        }
    }
    blocks[b_vec_post].push_vzeroupper();
    blocks[b_vec_post].jmp(b_epi_guard);

    blocks[b_epi_guard].cbr_r(
        if plan.cmp_kind == CmpKind::Lt {
            CmpKind::Ge
        } else {
            CmpKind::Uge
        },
        plan.r_idx,
        plan.r_lim,
        b_exit,
    );
    if plan.elem_ty == ElemTy::F32 {
        for (&c, &vd) in &plan.const_vecs {
            blocks[b_epi_guard].emit(
                LoweredOp::Mov {
                    dst: vd,
                    src: MachineOperand::Imm(c),
                },
                SelectedClass::Scalar32,
                None,
            );
        }
    }
    blocks[b_epi_guard].jmp(b_epi_hdr);

    emit_scalar_epilogue(func, spec, plan, &mut blocks[b_epi_hdr])?;
    blocks[b_epi_hdr].alu_i(AluKind::Add, plan.r_idx, plan.r_idx, 1, ElemTy::U64);
    blocks[b_epi_hdr].cbr_r(plan.cmp_kind, plan.r_idx, plan.r_lim, b_epi_hdr);
    blocks[b_epi_hdr].jmp(b_exit);

    Some((b_exit, need_peak_vec))
}

struct VecChunkState {
    next_v: u8,
    peak_v: u8,
}

struct LoopEmitCtx<'a> {
    func: &'a Function,
    safety: Option<&'a SafetyWitness>,
    map: &'a RegMap,
    spec: &'a CountedLoopSpec,
    plan: &'a LowerPlan,
}

fn node_fits_u32(env: &LoopEmitCtx<'_>, id: NodeId) -> bool {
    if let Some((_, InvariantRef::Const(c))) = env.spec.invariants.iter().find(|&&(k, _)| k == id) {
        return (0..=i64::from(u32::MAX)).contains(c);
    }
    if let Op::ConstInt(c) = env.func.nodes[id].op {
        return (0..=i64::from(u32::MAX)).contains(&c);
    }
    if let Op::Cast { val, .. } = env.func.nodes[id].op
        && let Op::Load { buf, .. } = env.func.nodes[val].op
        && matches!(
            env.func.bufs[usize::from(buf)].elem_ty,
            ElemTy::U8 | ElemTy::U16 | ElemTy::U32
        )
    {
        return true;
    }
    let dom = match env.func.nodes[id].op {
        Op::Load { buf, .. } => env.func.bufs[usize::from(buf)].domain,
        _ => node_domain(env.func, env.safety, env.plan.theta_body, id),
    };
    !dom.is_empty() && dom.lo >= 0 && dom.hi <= i128::from(u32::MAX)
}

fn emit_vec_chunk(
    env: &LoopEmitCtx<'_>,
    blk: &mut LoweredBlock,
    disp: i32,
    state: &mut VecChunkState,
    regs: &mut BTreeMap<NodeId, PhysReg>,
    acc_dst: Option<PhysReg>,
) -> Option<()> {
    let (func, spec, plan) = (env.func, env.spec, env.plan);
    let mut alloc_v = || -> Option<PhysReg> {
        if state.next_v >= MAX_SAFE_VEC {
            return None;
        }
        let r = PhysReg::vec(state.next_v);
        state.next_v += 1;
        state.peak_v = state.peak_v.max(state.next_v);
        Some(r)
    };
    let resolve_v = |id: NodeId, regs: &BTreeMap<NodeId, PhysReg>| -> Option<PhysReg> {
        regs.get(&id)
            .or_else(|| plan.inv_vecs.get(&id))
            .copied()
            .or_else(|| {
                spec.invariants.iter().find_map(|&(k, r)| match r {
                    InvariantRef::Const(c) if k == id => plan.const_vecs.get(&c).copied(),
                    _ => None,
                })
            })
    };

    let eff_load_buf = |load_nid: NodeId, orig_buf: u8| -> u8 {
        spec.load_shift_slots
            .get(&load_nid)
            .and_then(|&slot| plan.shifted_bufs.get(slot))
            .map_or(orig_buf, |x| x.0)
    };
    let eff_store_buf = |st: &super::simd_loop::StoreSpec| -> u8 {
        st.shift_slot
            .and_then(|slot| plan.shifted_bufs.get(slot))
            .map_or(st.buf, |x| x.0)
    };

    for &nid in &plan.body_eval_order {
        let node = &func.nodes[nid];
        if let Op::Cast { val, .. } = node.op {
            if let Op::Load { buf, .. } = func.nodes[val].op
                && let Some(bty) = func.bufs.get(usize::from(buf)).map(|b| b.elem_ty)
                && bty.bytes() < plan.elem_ty.bytes()
            {
                let dst = alloc_v()?;
                let extra = spec.load_byte_offsets.get(&val).copied().unwrap_or(0);
                let b_disp = ((disp / i32::from(plan.elem_ty.bytes())) * i32::from(bty.bytes()))
                    .checked_add(extra)?;
                emit_widening_load(
                    blk,
                    plan,
                    dst,
                    eff_load_buf(val, buf),
                    bty,
                    b_disp,
                    &mut alloc_v,
                )?;
                regs.insert(nid, dst);
            } else {
                regs.insert(nid, resolve_v(val, regs)?);
            }
            continue;
        }
        let dst = alloc_v()?;
        match &node.op {
            Op::Load { buf, .. } => {
                let extra = spec.load_byte_offsets.get(&nid).copied().unwrap_or(0);
                blk.vld(
                    plan.class,
                    dst,
                    eff_load_buf(nid, *buf),
                    Some(plan.r_idx),
                    disp.checked_add(extra)?,
                    plan.elem_ty,
                    plan.ymm_lanes as u8,
                );
            }
            Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
                let va = resolve_v(*a, regs)?;
                let shift_c = spec.invariants.iter().find_map(|&(k, r)| match r {
                    InvariantRef::Const(c) if k == *b => Some(c),
                    _ => None,
                })?;
                let ak = match node.op {
                    Op::Shl(..) => AluKind::Shl,
                    Op::Shr(..) => AluKind::Shr,
                    _ => AluKind::Ushr,
                };
                if plan.elem_ty.bytes() == 1 {
                    let mask_v = *plan.const_vecs.get(&byte_shift_mask(&node.op, shift_c))?;
                    blk.valu_i(SelectedClass::VecI16x16, ak, dst, va, shift_c, ElemTy::U16);
                    blk.valu_r(plan.class, AluKind::And, dst, dst, mask_v, plan.elem_ty);
                } else {
                    blk.valu_i(plan.class, ak, dst, va, shift_c, plan.elem_ty);
                }
            }
            Op::Add(..)
            | Op::Sub(..)
            | Op::Mul(..)
            | Op::Div(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::Min(..)
            | Op::Max(..) => {
                let (ak, a, b) = op_to_alu(&node.op)?;
                if ak == AluKind::Div && plan.elem_ty != ElemTy::F32 {
                    return None;
                }
                let eff_ak = if plan.elem_ty == ElemTy::F32 {
                    match ak {
                        AluKind::Add => AluKind::FAdd,
                        AluKind::Sub => AluKind::FSub,
                        AluKind::Mul => AluKind::FMul,
                        AluKind::Div => AluKind::FDiv,
                        other => other,
                    }
                } else {
                    ak
                };
                let (va, vb) = (resolve_v(a, regs)?, resolve_v(b, regs)?);
                if eff_ak == AluKind::Mul && plan.class == SelectedClass::VecI64x4 {
                    let (a_u32, b_u32) = (node_fits_u32(env, a), node_fits_u32(env, b));
                    if a_u32 || b_u32 {
                        let (lhs, rhs) = if b_u32 { (va, vb) } else { (vb, va) };
                        blk.emit(
                            LoweredOp::SimdMulI64Lo32 {
                                dst,
                                lhs,
                                rhs: MachineOperand::Reg(rhs),
                                both_u32: a_u32 && b_u32,
                            },
                            plan.class,
                            None,
                        );
                        regs.insert(nid, dst);
                        continue;
                    }
                }
                blk.valu_r(plan.class, eff_ak, dst, va, vb, plan.elem_ty);
            }
            Op::Fma(a, b, c) if plan.elem_ty == ElemTy::F32 => {
                blk.emit(
                    LoweredOp::Fma {
                        dst,
                        a: resolve_v(*a, regs)?,
                        b: resolve_v(*b, regs)?,
                        c: resolve_v(*c, regs)?,
                    },
                    plan.class,
                    None,
                );
            }
            Op::Abs(a) | Op::Neg(a) | Op::BitNot(a) => {
                let uk = match node.op {
                    Op::Abs(_) => UnaryKind::Abs,
                    Op::Neg(_) => UnaryKind::Neg,
                    _ => UnaryKind::BitNot,
                };
                blk.emit(
                    LoweredOp::Unary {
                        op: uk,
                        dst,
                        src: resolve_v(*a, regs)?,
                        elem_ty: plan.elem_ty,
                    },
                    plan.class,
                    None,
                );
            }
            Op::Cmp(ck, a, b) => {
                let const_pair = spec.vec_invariants.iter().find_map(|&(k, r)| match r {
                    InvariantRef::Const(c) if k == *b => Some((*a, c, true)),
                    InvariantRef::Const(c) if k == *a => Some((*b, c, false)),
                    _ => None,
                });
                let bias_match = if plan.elem_ty.is_unsigned()
                    && let Some((var_n, c, const_is_rhs)) = const_pair
                    && let Some((sk, sb, bc)) = super::simd_match_cmp::unsigned_cmp_bias(
                        *ck,
                        c,
                        const_is_rhs,
                        plan.class.lane_bits(),
                        true,
                    )
                    && let (Some(&sr), Some(&br)) =
                        (plan.const_vecs.get(&sb), plan.const_vecs.get(&bc))
                {
                    Some((sk, var_n, sr, br))
                } else {
                    None
                };
                if let Some((sk, var_n, sr, br)) = bias_match {
                    let xored = alloc_v()?;
                    blk.valu_r(
                        plan.class,
                        AluKind::Xor,
                        xored,
                        resolve_v(var_n, regs)?,
                        sr,
                        plan.elem_ty,
                    );
                    blk.emit(
                        LoweredOp::Cmp {
                            kind: sk,
                            dst,
                            lhs: xored,
                            rhs: MachineOperand::Reg(br),
                            elem_ty: plan.elem_ty,
                            mask_only: true,
                        },
                        plan.class,
                        None,
                    );
                } else {
                    let eff_ck = if plan.elem_ty.is_unsigned() {
                        ck.as_unsigned()
                    } else {
                        *ck
                    };
                    blk.emit(
                        LoweredOp::Cmp {
                            kind: eff_ck,
                            dst,
                            lhs: resolve_v(*a, regs)?,
                            rhs: MachineOperand::Reg(resolve_v(*b, regs)?),
                            elem_ty: plan.elem_ty,
                            mask_only: true,
                        },
                        plan.class,
                        None,
                    );
                }
            }
            Op::Select { cond, t_val, f_val } => {
                if plan.elem_ty == ElemTy::F32 {
                    let (ak, lhs, rhs) = match_f32_minmax_select(func, nid)?;
                    let (va, vb) = (resolve_v(lhs, regs)?, resolve_v(rhs, regs)?);
                    blk.valu_r(plan.class, ak, dst, va, vb, plan.elem_ty);
                } else {
                    let (vc, vt) = (resolve_v(*cond, regs)?, resolve_v(*t_val, regs)?);
                    let f_is_zero = matches!(func.nodes[*cond].op, Op::Cmp(..))
                        && spec
                            .vec_invariants
                            .iter()
                            .any(|&(k, r)| k == *f_val && matches!(r, InvariantRef::Const(0)));
                    if f_is_zero {
                        blk.valu_r(plan.class, AluKind::And, dst, vc, vt, plan.elem_ty);
                    } else {
                        blk.emit(
                            LoweredOp::Select {
                                dst,
                                cond: vc,
                                t_val: vt,
                                f_val: resolve_v(*f_val, regs)?,
                                elem_ty: plan.elem_ty,
                                cond_is_mask: true,
                            },
                            plan.class,
                            None,
                        );
                    }
                }
            }
            _ => return None,
        }
        regs.insert(nid, dst);
    }

    match &plan.kind {
        LoopKind::Reduction { vec_elem_root, .. } => {
            let acc = acc_dst?;
            blk.valu_r(
                plan.class,
                AluKind::Add,
                acc,
                acc,
                resolve_v(*vec_elem_root, regs)?,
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
                    eff_store_buf(st),
                    Some(plan.r_idx),
                    disp,
                    resolve_v(st.val_node, regs)?,
                    plan.elem_ty,
                    plan.ymm_lanes as u8,
                );
            }
        }
        LoopKind::Map {
            stores,
            store_stride: 2,
        } if stores.len() == 2 => {
            let (lo_opc, hi_opc, st_cls, st_ty, st_lanes) = match plan.elem_ty.bytes() {
                1 => (0x60, 0x68, SelectedClass::VecI16x16, ElemTy::U16, 16u8),
                2 => (0x61, 0x69, SelectedClass::VecI32x8, ElemTy::U32, 8u8),
                _ => return None,
            };
            let (v_even, v_odd) = (
                resolve_v(stores[0].val_node, regs)?,
                resolve_v(stores[1].val_node, regs)?,
            );
            let (t_lo, t_hi, t_swap, out0) = (alloc_v()?, alloc_v()?, alloc_v()?, alloc_v()?);
            emit_pack_lane(
                blk,
                plan.class,
                lo_opc,
                1,
                t_lo,
                v_even,
                v_odd,
                plan.elem_ty,
                plan.elem_ty,
            );
            emit_pack_lane(
                blk,
                plan.class,
                hi_opc,
                1,
                t_hi,
                v_even,
                v_odd,
                plan.elem_ty,
                plan.elem_ty,
            );
            emit_shuf_tag(
                blk,
                SelectedClass::VecI64x4,
                0xD0,
                0x4E,
                t_swap,
                t_lo,
                t_lo,
                4,
            );
            emit_shuf_tag(
                blk,
                plan.class,
                0xC0,
                1,
                out0,
                t_lo,
                t_hi,
                plan.ymm_lanes as u8,
            );
            emit_shuf_tag(
                blk,
                plan.class,
                0xC0,
                0,
                t_hi,
                t_hi,
                t_swap,
                plan.ymm_lanes as u8,
            );
            let st_disp = disp.checked_mul(2)?;
            blk.vst(
                st_cls,
                stores[0].buf,
                Some(plan.r_idx),
                st_disp,
                out0,
                st_ty,
                st_lanes,
            );
            blk.vst(
                st_cls,
                stores[0].buf,
                Some(plan.r_idx),
                st_disp.checked_add(32)?,
                t_hi,
                st_ty,
                st_lanes,
            );
        }
        LoopKind::Map { .. } => return None,
    }
    Some(())
}
