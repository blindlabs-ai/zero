//! Counted `u8`/`i8` `Op::Theta` `Map` (`unroll_k = 128`, 4 x 32B + scalar tail).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
    RegionId, SafetyWitness,
};

use super::batch_0d1d_scalar::{build_synced_function_with_peaks, root_arg_regs};
use super::lower::class_for_elem;
use super::monoid_avx2::cold_host::{
    BailoutSpec, emit_post_loop_cold_ext, emit_pre_loop_cold_ext, has_cold_ops_after,
    is_cold_gamma, pos_after_node,
};
use super::patterns::{
    LoweredBlock, LoweredFunction, LoweredOp, PackedSimdInfo, SelectedClass, UnaryKind, op_to_alu,
};
use super::simd_loop::{
    InvariantRef, OuterContext, ThetaDagCollectCtx, collect_theta_body_dag, empty_guard_matches,
    find_outer_loop_gamma, is_discharged_safety_assert, map_load_access_ok, match_empty_skip_gamma,
    node_range_in_region, resolve_invariant,
};
use super::simd_loop_emit::emit_vec_guard;
use super::simd_loop_scalar::eval_root_target;

const MAX_SAFE_GPR: u8 = 13;
const MAX_SAFE_VEC: u8 = 13;

struct U8ThetaSpec {
    elem_ty: ElemTy,
    cmp_kind: CmpKind,
    i_init: InvariantRef,
    bound: InvariantRef,
    stores: Vec<(u8, NodeId)>,
    invariants: Vec<(NodeId, InvariantRef)>,
    body_order: Vec<NodeId>,
    theta_body: RegionId,
    loop_region: RegionId,
    pre_end: usize,
    post_start: usize,
    bailout: Option<BailoutSpec>,
}

/// Lowers counted `u8`/`i8` `Op::Theta` `Map` loops onto `4x/2x/1x 32B` + scalar tail.
pub(super) fn try_select_u8_theta_map(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    if profile != ArchProfile::X86_64Avx2
        || !map.stack_slots.is_empty()
        || func.bufs.is_empty()
        || func.return_tys.iter().filter(|t| !t.is_mem_token()).count() > 1
    {
        return None;
    }
    let spec = detect_u8_theta_map(func)?;
    emit_u8_theta_map(func, safety, map, profile, &spec)
}

fn region_has_bad_ctrl_or_arith(func: &Function, reg_id: RegionId) -> bool {
    func.regions[reg_id].nodes.iter().any(|&n| {
        matches!(func.nodes[n].op, Op::Div(..) | Op::Rem(..))
            || (matches!(func.nodes[n].op, Op::SafetyAssert { .. })
                && !is_discharged_safety_assert(func, &func.nodes[n].op))
    })
}

fn detect_u8_theta_map(func: &Function) -> Option<U8ThetaSpec> {
    let root = &func.regions[func.root_region];
    if region_has_bad_ctrl_or_arith(func, func.root_region) {
        return None;
    }
    let direct_thetas: Vec<NodeId> = root
        .nodes
        .iter()
        .copied()
        .filter(|&n| matches!(func.nodes[n].op, Op::Theta { .. }))
        .collect();
    let (theta_node, theta_inputs, ctx, loop_region, pre_end, post_start, bailout, guard_check) =
        if !direct_thetas.is_empty() {
            if direct_thetas.len() != 1
                || root.nodes.iter().any(|&n| {
                    matches!(func.nodes[n].op, Op::Gamma { .. }) && !is_cold_gamma(func, n)
                })
            {
                return None;
            }
            let t = direct_thetas[0];
            let pre_end = root.nodes.iter().position(|&n| n == t)?;
            let post_start = pos_after_node(func, func.root_region, t);
            let Op::Theta { inputs, .. } = &func.nodes[t].op else {
                return None;
            };
            let ctx = OuterContext {
                loop_region: func.root_region,
                gamma_inputs: Vec::new(),
                gamma_args: Vec::new(),
                bail_gamma_inputs: None,
                bail_gamma_args: None,
                vec_gamma_inputs: None,
                vec_gamma_args: None,
            };
            (
                t,
                inputs.clone(),
                ctx,
                func.root_region,
                pre_end,
                post_start,
                None,
                None,
            )
        } else {
            let outer = find_outer_loop_gamma(func, root)?;
            let Op::Gamma { inputs, .. } = &func.nodes[outer.outer_gamma].op else {
                return None;
            };
            if let Some(bail) = outer.bailout {
                let br_ok = outer.loop_br;
                if region_has_bad_ctrl_or_arith(func, br_ok) {
                    return None;
                }
                let ok_reg = &func.regions[br_ok];
                let inner_thetas: Vec<NodeId> = ok_reg
                    .nodes
                    .iter()
                    .copied()
                    .filter(|&n| matches!(func.nodes[n].op, Op::Theta { .. }))
                    .collect();
                let inner_gammas: Vec<NodeId> = ok_reg
                    .nodes
                    .iter()
                    .copied()
                    .filter(|&n| {
                        matches!(func.nodes[n].op, Op::Gamma { .. }) && !is_cold_gamma(func, n)
                    })
                    .collect();
                let bail_args = Some(ok_reg.arguments.clone());
                let bail_inputs = Some(inputs.clone());
                if inner_thetas.len() == 1 && inner_gammas.is_empty() {
                    let t = inner_thetas[0];
                    let (pre_end, post_start) = node_range_in_region(func, br_ok, t, t)?;
                    let Op::Theta { inputs: tin, .. } = &func.nodes[t].op else {
                        return None;
                    };
                    let ctx = OuterContext {
                        loop_region: br_ok,
                        gamma_inputs: Vec::new(),
                        gamma_args: Vec::new(),
                        bail_gamma_inputs: bail_inputs,
                        bail_gamma_args: bail_args,
                        vec_gamma_inputs: None,
                        vec_gamma_args: None,
                    };
                    (
                        t,
                        tin.clone(),
                        ctx,
                        br_ok,
                        pre_end,
                        post_start,
                        Some(bail),
                        None,
                    )
                } else if inner_thetas.is_empty() && inner_gammas.len() == 1 {
                    let inner_g = inner_gammas[0];
                    let (inner_loop_br, t, _, expect_pos, pred) =
                        match_empty_skip_gamma(func, inner_g, false)?;
                    let Op::Gamma { inputs: gin, .. } = &func.nodes[inner_g].op else {
                        return None;
                    };
                    let Op::Theta { inputs: tin, .. } = &func.nodes[t].op else {
                        return None;
                    };
                    let (pre_end, post_start) =
                        node_range_in_region(func, br_ok, inner_g, inner_g)?;
                    let pred_ctx = OuterContext {
                        loop_region: br_ok,
                        gamma_inputs: Vec::new(),
                        gamma_args: Vec::new(),
                        bail_gamma_inputs: bail_inputs.clone(),
                        bail_gamma_args: bail_args.clone(),
                        vec_gamma_inputs: None,
                        vec_gamma_args: None,
                    };
                    let ctx = OuterContext {
                        loop_region: br_ok,
                        gamma_inputs: gin.clone(),
                        gamma_args: func.regions[inner_loop_br].arguments.clone(),
                        bail_gamma_inputs: bail_inputs,
                        bail_gamma_args: bail_args,
                        vec_gamma_inputs: None,
                        vec_gamma_args: None,
                    };
                    (
                        t,
                        tin.clone(),
                        ctx,
                        br_ok,
                        pre_end,
                        post_start,
                        Some(bail),
                        Some((pred, expect_pos, pred_ctx)),
                    )
                } else {
                    return None;
                }
            } else {
                let loop_br = outer.loop_br;
                if region_has_bad_ctrl_or_arith(func, loop_br)
                    || func.regions[loop_br].nodes.iter().any(|&n| {
                        matches!(func.nodes[n].op, Op::HostEffect { .. } | Op::Gamma { .. })
                    })
                {
                    return None;
                }
                let mut thetas = func.regions[loop_br]
                    .nodes
                    .iter()
                    .copied()
                    .filter(|&n| matches!(func.nodes[n].op, Op::Theta { .. }));
                let t = thetas.next()?;
                if thetas.next().is_some() {
                    return None;
                }
                let Op::Theta { inputs: tin, .. } = &func.nodes[t].op else {
                    return None;
                };
                let (pre_end, post_start) = node_range_in_region(
                    func,
                    func.root_region,
                    outer.outer_gamma,
                    outer.outer_gamma,
                )?;
                let pred_ctx = OuterContext {
                    loop_region: func.root_region,
                    gamma_inputs: Vec::new(),
                    gamma_args: Vec::new(),
                    bail_gamma_inputs: None,
                    bail_gamma_args: None,
                    vec_gamma_inputs: None,
                    vec_gamma_args: None,
                };
                let ctx = OuterContext {
                    loop_region: loop_br,
                    gamma_inputs: inputs.clone(),
                    gamma_args: func.regions[loop_br].arguments.clone(),
                    bail_gamma_inputs: None,
                    bail_gamma_args: None,
                    vec_gamma_inputs: None,
                    vec_gamma_args: None,
                };
                (
                    t,
                    tin.clone(),
                    ctx,
                    func.root_region,
                    pre_end,
                    post_start,
                    None,
                    Some((outer.pred, outer.expect_pos_on_true, pred_ctx)),
                )
            }
        };

    let Op::Theta { body, .. } = func.nodes[theta_node].op else {
        return None;
    };
    let breg = &func.regions[body];
    if breg.nodes.iter().any(|&bn| {
        matches!(
            func.nodes[bn].op,
            Op::HostEffect { .. } | Op::Gamma { .. } | Op::Theta { .. } | Op::Div(..) | Op::Rem(..)
        ) || (matches!(func.nodes[bn].op, Op::SafetyAssert { .. })
            && !is_discharged_safety_assert(func, &func.nodes[bn].op))
    }) {
        return None;
    }
    if breg.arguments.len() != theta_inputs.len() || breg.results.len() != theta_inputs.len() + 1 {
        return None;
    }
    let Op::Cmp(raw_ck, cl, cr) = func.nodes[breg.results[0]].op else {
        return None;
    };
    let (cmp_kind, next_i, tb_lim) = match raw_ck {
        CmpKind::Ult | CmpKind::Lt => (raw_ck, cl, cr),
        CmpKind::Ugt => (CmpKind::Ult, cr, cl),
        CmpKind::Gt => (CmpKind::Lt, cr, cl),
        _ => return None,
    };
    let lim_slot = breg.arguments.iter().position(|&a| a == tb_lim);
    if lim_slot.is_some_and(|ls| breg.results[ls + 1] != tb_lim) {
        return None;
    }
    let i_slot = breg.results[1..].iter().position(|&r| r == next_i)?;
    let tb_i = breg.arguments[i_slot];
    let Op::Add(ia, ib) = func.nodes[next_i].op else {
        return None;
    };
    let is_one = |nid: NodeId| {
        func.nodes[nid].op == Op::ConstInt(1)
            || breg
                .arguments
                .iter()
                .position(|&a| a == nid)
                .is_some_and(|p| {
                    matches!(
                        resolve_invariant(func, theta_inputs[p], &ctx),
                        Some(InvariantRef::Const(1))
                    )
                })
    };
    if !((ia == tb_i && is_one(ib)) || (ib == tb_i && is_one(ia))) {
        return None;
    }
    let i_init = resolve_invariant(func, theta_inputs[i_slot], &ctx)?;
    let bound = match lim_slot {
        Some(ls) => resolve_invariant(func, theta_inputs[ls], &ctx)?,
        None => resolve_invariant(func, tb_lim, &ctx)?,
    };
    if let Some((pred, expect_pos, pred_ctx)) = guard_check
        && !empty_guard_matches(func, pred, expect_pos, i_init, bound, cmp_kind, &pred_ctx)
    {
        return None;
    }
    for slot in 0..theta_inputs.len() {
        if slot == i_slot || Some(slot) == lim_slot {
            continue;
        }
        let arg = breg.arguments[slot];
        if !func.nodes[arg].ty.is_mem_token() && breg.results[slot + 1] != arg {
            return None;
        }
    }

    let (mut stores, mut elem_ty) = (Vec::new(), None);
    for &bn in &breg.nodes {
        if let Op::Store { buf, idx, val, .. } = func.nodes[bn].op {
            if idx != tb_i {
                return None;
            }
            let bty = func.bufs.get(usize::from(buf))?.elem_ty;
            if !matches!(bty, ElemTy::U8 | ElemTy::I8) || elem_ty.is_some_and(|p| p != bty) {
                return None;
            }
            elem_ty = Some(bty);
            stores.push((buf, val));
        }
    }
    let ety = elem_ty?;

    let (mut visited, mut body_order, mut inv_ref_map, mut has_load) =
        (BTreeSet::new(), Vec::new(), BTreeMap::new(), false);
    let mut resolve = |n: NodeId| resolve_invariant(func, n, &ctx);
    let mut dag_ctx = ThetaDagCollectCtx {
        func,
        body,
        tb_i,
        alt_iv: None,
        theta_inputs: &theta_inputs,
        elem_ty: ety,
        allow_shifts_and_mul: false,
        u8_load_and_minmax: true,
        resolve: &mut resolve,
        visited: &mut visited,
        order: &mut body_order,
        invariants: &mut inv_ref_map,
        has_load: &mut has_load,
    };
    if !stores
        .iter()
        .all(|&(_, rv)| collect_theta_body_dag(&mut dag_ctx, rv))
    {
        return None;
    }
    let invariants: Vec<(NodeId, InvariantRef)> = inv_ref_map.into_iter().collect();
    let store_bufs: BTreeSet<u8> = stores.iter().map(|&(b, _)| b).collect();
    let store_alias_groups: BTreeSet<u16> = store_bufs
        .iter()
        .filter_map(|&s| func.bufs.get(usize::from(s)).map(|b| b.alias_group))
        .collect();
    for &bn in &body_order {
        if let Op::Load { buf, .. } = func.nodes[bn].op
            && !map_load_access_ok(func, buf, &store_bufs, &store_alias_groups)
        {
            return None;
        }
    }
    Some(U8ThetaSpec {
        elem_ty: ety,
        cmp_kind,
        i_init,
        bound,
        stores,
        invariants,
        body_order,
        theta_body: body,
        loop_region,
        pre_end,
        post_start,
        bailout,
    })
}

fn emit_u8_theta_map(
    func: &Function,
    _safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    spec: &U8ThetaSpec,
) -> Option<LoweredFunction> {
    let (root_id, body_id) = (func.root_region, spec.theta_body);
    let pre = emit_pre_loop_cold_ext(
        func,
        map,
        spec.loop_region,
        spec.pre_end,
        spec.bailout.as_ref(),
    )?;
    let mut used_gprs = pre.used_gprs;
    for r in map.all_buf_regs() {
        if let Some(slot) = used_gprs.get_mut(usize::from(r.index)) {
            *slot = true;
        }
    }
    let root = &func.regions[root_id];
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
    let pre_cache = pre.cache.clone();
    let pre_aliases = pre.aliases;
    let mut root_cache = pre.cache;
    let mut inv_root_regs = root_arg_regs(func, map);
    for (&nid, &r) in &root_cache {
        inv_root_regs.entry(nid).or_insert(r);
    }
    let reserve_rbp = crate::asm::isle::regalloc::needs_frame_rbp(func, map.profile);
    let mut alloc_g = || -> Option<PhysReg> {
        crate::asm::isle::gpr_plan::alloc_caller_first_from_used(
            map.profile,
            &mut used_gprs[..MAX_SAFE_GPR as usize],
            reserve_rbp,
        )
    };
    let (r_idx, r_lim, r_vec_lim) = (alloc_g()?, alloc_g()?, alloc_g()?);

    let (mut inv_gprs, mut inv_to_materialize, mut const_vals) =
        (BTreeMap::new(), Vec::new(), BTreeSet::new());
    for &(bn, iref) in &spec.invariants {
        match iref {
            InvariantRef::Const(c) => {
                const_vals.insert(c);
            }
            InvariantRef::RootNode(rn) => {
                let g = match inv_root_regs.get(&rn) {
                    Some(&ex) => ex,
                    None => {
                        let g = alloc_g()?;
                        inv_root_regs.insert(rn, g);
                        inv_to_materialize.push((rn, g));
                        g
                    }
                };
                inv_gprs.insert(bn, g);
            }
        }
    }
    let next_g = used_gprs
        .iter()
        .rposition(|&u| u)
        .map_or(0, |p| (p + 1) as u8);
    if next_g + 2 > MAX_SAFE_GPR {
        return None;
    }

    let (mut inv_vecs, mut const_vecs, mut next_v) = (BTreeMap::new(), BTreeMap::new(), 0u8);
    for &bn in inv_gprs.keys() {
        if next_v >= MAX_SAFE_VEC {
            return None;
        }
        inv_vecs.insert(bn, PhysReg::vec(next_v));
        next_v += 1;
    }
    for c in const_vals {
        if next_v >= MAX_SAFE_VEC {
            return None;
        }
        const_vecs.insert(c, PhysReg::vec(next_v));
        next_v += 1;
    }
    if next_v + (spec.body_order.len() as u8).max(1) > MAX_SAFE_VEC {
        return None;
    }

    let can_unroll8 = spec.stores.len() == 1 && spec.body_order.len() <= 4;
    let unroll_chunks = match (spec.i_init, spec.bound) {
        (InvariantRef::Const(lo), InvariantRef::Const(hi)) if hi > lo => {
            let k = hi.saturating_sub(lo);
            if (32..64).contains(&k) {
                1usize
            } else if (64..128).contains(&k) {
                2usize
            } else if (128..256).contains(&k) || !can_unroll8 {
                4usize
            } else {
                8usize
            }
        }
        _ if can_unroll8 => 8usize,
        _ => 4usize,
    };
    let unroll_k = unroll_chunks * 32;

    let outer_blk_region = if spec.bailout.is_some() {
        spec.loop_region
    } else {
        root_id
    };
    let mut blocks = pre.blocks;
    let b_pre = pre.cur_blk;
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

    let mut pre_tmp = next_g;
    eval_root_target(
        func,
        &mut blocks[b_pre],
        spec.bound,
        r_lim,
        &mut root_cache,
        &pre_aliases,
        &mut pre_tmp,
    )?;
    for (rn, dst_g) in inv_to_materialize {
        eval_root_target(
            func,
            &mut blocks[b_pre],
            InvariantRef::RootNode(rn),
            dst_g,
            &mut root_cache,
            &pre_aliases,
            &mut pre_tmp,
        )?;
        root_cache.insert(rn, dst_g);
    }
    eval_root_target(
        func,
        &mut blocks[b_pre],
        spec.i_init,
        r_idx,
        &mut root_cache,
        &pre_aliases,
        &mut pre_tmp,
    )?;
    blocks[b_pre].jmp(b_vec_guard);

    emit_vec_guard(
        &mut blocks[b_vec_guard],
        spec.cmp_kind,
        r_idx,
        r_lim,
        r_vec_lim,
        unroll_k,
        b_epi_guard,
        b_vec_pre,
    );

    let v32 = SelectedClass::VecU8x32;
    for (&c, &vd) in &const_vecs {
        blocks[b_vec_pre].bcast_i(v32, vd, c, spec.elem_ty, 32);
    }
    for (&bn, &vd) in &inv_vecs {
        blocks[b_vec_pre].bcast_r(v32, vd, *inv_gprs.get(&bn)?, spec.elem_ty, 32);
    }
    blocks[b_vec_pre].jmp(b_vec_hdr);

    // Vector loop block: `unroll_chunks x 32B`.
    let (mut peak_vec, body_need, mut cur_v) = (next_v, spec.body_order.len() as u8, next_v);
    for chunk_idx in 0..(unroll_chunks as i32) {
        if chunk_idx > 0 && cur_v + body_need > MAX_SAFE_VEC {
            cur_v = next_v;
        }
        let disp = chunk_idx * 32;
        let mut regs: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
        let resolve_v = |id: NodeId, regs: &BTreeMap<NodeId, PhysReg>| -> Option<PhysReg> {
            regs.get(&id)
                .or_else(|| inv_vecs.get(&id))
                .copied()
                .or_else(|| {
                    spec.invariants.iter().find_map(|&(k, r)| match r {
                        InvariantRef::Const(c) if k == id => const_vecs.get(&c).copied(),
                        _ => None,
                    })
                })
        };
        for &nid in &spec.body_order {
            if cur_v >= MAX_SAFE_VEC {
                return None;
            }
            let dst = PhysReg::vec(cur_v);
            cur_v += 1;
            peak_vec = peak_vec.max(cur_v);
            match &func.nodes[nid].op {
                Op::Load { buf, .. } => {
                    blocks[b_vec_hdr].vld(v32, dst, *buf, Some(r_idx), disp, spec.elem_ty, 32)
                }
                Op::Add(..)
                | Op::Sub(..)
                | Op::BitAnd(..)
                | Op::BitOr(..)
                | Op::BitXor(..)
                | Op::Min(..)
                | Op::Max(..) => {
                    let (ak, a, b) = op_to_alu(&func.nodes[nid].op)?;
                    blocks[b_vec_hdr].valu_r(
                        v32,
                        ak,
                        dst,
                        resolve_v(a, &regs)?,
                        resolve_v(b, &regs)?,
                        spec.elem_ty,
                    );
                }
                Op::Abs(a) | Op::Neg(a) | Op::BitNot(a) => {
                    let uk = match func.nodes[nid].op {
                        Op::Abs(_) => UnaryKind::Abs,
                        Op::Neg(_) => UnaryKind::Neg,
                        _ => UnaryKind::BitNot,
                    };
                    blocks[b_vec_hdr].emit(
                        LoweredOp::Unary {
                            op: uk,
                            dst,
                            src: resolve_v(*a, &regs)?,
                            elem_ty: spec.elem_ty,
                        },
                        v32,
                        None,
                    );
                }
                Op::Cmp(ck, a, b) => {
                    let eff_ck = if spec.elem_ty == ElemTy::U8 {
                        match ck {
                            CmpKind::Lt => CmpKind::Ult,
                            CmpKind::Le => CmpKind::Ule,
                            CmpKind::Gt => CmpKind::Ugt,
                            CmpKind::Ge => CmpKind::Uge,
                            other => *other,
                        }
                    } else {
                        *ck
                    };
                    blocks[b_vec_hdr].emit(
                        LoweredOp::Cmp {
                            kind: eff_ck,
                            dst,
                            lhs: resolve_v(*a, &regs)?,
                            rhs: MachineOperand::Reg(resolve_v(*b, &regs)?),
                            elem_ty: spec.elem_ty,
                            mask_only: true,
                        },
                        v32,
                        None,
                    );
                }
                Op::Select { cond, t_val, f_val } => {
                    blocks[b_vec_hdr].emit(
                        LoweredOp::Select {
                            dst,
                            cond: resolve_v(*cond, &regs)?,
                            t_val: resolve_v(*t_val, &regs)?,
                            f_val: resolve_v(*f_val, &regs)?,
                            elem_ty: spec.elem_ty,
                            cond_is_mask: true,
                        },
                        v32,
                        None,
                    );
                }
                _ => return None,
            }
            regs.insert(nid, dst);
        }
        for &(buf, val_node) in &spec.stores {
            blocks[b_vec_hdr].vst(
                v32,
                buf,
                Some(r_idx),
                disp,
                resolve_v(val_node, &regs)?,
                spec.elem_ty,
                32,
            );
        }
    }
    blocks[b_vec_hdr].alu_i(AluKind::Add, r_idx, r_idx, unroll_k as i64, ElemTy::U64);
    blocks[b_vec_hdr].cbr_r(spec.cmp_kind, r_idx, r_vec_lim, b_vec_hdr);
    blocks[b_vec_hdr].jmp(b_vec_post);

    blocks[b_vec_post].push_vzeroupper();
    blocks[b_vec_post].jmp(b_epi_guard);

    blocks[b_epi_guard].cbr_r(
        if spec.cmp_kind == CmpKind::Lt {
            CmpKind::Ge
        } else {
            CmpKind::Uge
        },
        r_idx,
        r_lim,
        b_exit,
    );
    blocks[b_epi_guard].jmp(b_epi_hdr);

    // Scalar byte epilogue.
    let (mut s_regs, mut cur_g) = (BTreeMap::new(), next_g);
    let mut alloc_sg = || -> Option<PhysReg> {
        if cur_g >= MAX_SAFE_GPR {
            return None;
        }
        let r = PhysReg::gpr(cur_g);
        cur_g += 1;
        Some(r)
    };
    let resolve_sop = |id: NodeId, s_regs: &BTreeMap<NodeId, PhysReg>| -> Option<MachineOperand> {
        s_regs
            .get(&id)
            .or_else(|| inv_gprs.get(&id))
            .copied()
            .map(MachineOperand::Reg)
            .or_else(|| {
                spec.invariants.iter().find_map(|&(k, r)| match r {
                    InvariantRef::Const(c) if k == id => Some(MachineOperand::Imm(c)),
                    _ => None,
                })
            })
    };
    let ensure_reg = |op: MachineOperand,
                      blk: &mut LoweredBlock,
                      alloc: &mut dyn FnMut() -> Option<PhysReg>|
     -> Option<PhysReg> {
        match op {
            MachineOperand::Reg(r) => Some(r),
            MachineOperand::Imm(c) => {
                let r = alloc()?;
                blk.mov_i(r, c);
                Some(r)
            }
            _ => None,
        }
    };
    let sc_cls = class_for_elem(spec.elem_ty);
    for &nid in &spec.body_order {
        let dst = alloc_sg()?;
        match &func.nodes[nid].op {
            Op::Load { buf, .. } => blocks[b_epi_hdr].push_load(
                sc_cls,
                dst,
                *buf,
                Some(r_idx),
                0,
                spec.elem_ty,
                1,
                None,
            ),
            Op::Add(..)
            | Op::Sub(..)
            | Op::BitAnd(..)
            | Op::BitOr(..)
            | Op::BitXor(..)
            | Op::Min(..)
            | Op::Max(..) => {
                let (ak, a, b) = op_to_alu(&func.nodes[nid].op)?;
                let lhs = match resolve_sop(a, &s_regs)? {
                    MachineOperand::Reg(r) => r,
                    MachineOperand::Imm(c) => {
                        blocks[b_epi_hdr].mov_i(dst, c);
                        dst
                    }
                    _ => return None,
                };
                blocks[b_epi_hdr].push_alu(
                    sc_cls,
                    ak,
                    dst,
                    lhs,
                    resolve_sop(b, &s_regs)?,
                    spec.elem_ty,
                    spec.elem_ty.bits(),
                );
            }
            Op::Abs(a) | Op::Neg(a) | Op::BitNot(a) => {
                let uk = match func.nodes[nid].op {
                    Op::Abs(_) => UnaryKind::Abs,
                    Op::Neg(_) => UnaryKind::Neg,
                    _ => UnaryKind::BitNot,
                };
                let src = match resolve_sop(*a, &s_regs)? {
                    MachineOperand::Reg(r) => r,
                    MachineOperand::Imm(c) => {
                        blocks[b_epi_hdr].mov_i(dst, c);
                        dst
                    }
                    _ => return None,
                };
                blocks[b_epi_hdr].emit(
                    LoweredOp::Unary {
                        op: uk,
                        dst,
                        src,
                        elem_ty: spec.elem_ty,
                    },
                    sc_cls,
                    None,
                );
            }
            Op::Cmp(ck, a, b) => {
                let lhs = ensure_reg(
                    resolve_sop(*a, &s_regs)?,
                    &mut blocks[b_epi_hdr],
                    &mut alloc_sg,
                )?;
                blocks[b_epi_hdr].emit(
                    LoweredOp::Cmp {
                        kind: *ck,
                        dst,
                        lhs,
                        rhs: resolve_sop(*b, &s_regs)?,
                        elem_ty: spec.elem_ty,
                        mask_only: false,
                    },
                    SelectedClass::Scalar64,
                    None,
                );
            }
            Op::Select { cond, t_val, f_val } => {
                let vc = ensure_reg(
                    resolve_sop(*cond, &s_regs)?,
                    &mut blocks[b_epi_hdr],
                    &mut alloc_sg,
                )?;
                let vt = ensure_reg(
                    resolve_sop(*t_val, &s_regs)?,
                    &mut blocks[b_epi_hdr],
                    &mut alloc_sg,
                )?;
                let vf = ensure_reg(
                    resolve_sop(*f_val, &s_regs)?,
                    &mut blocks[b_epi_hdr],
                    &mut alloc_sg,
                )?;
                blocks[b_epi_hdr].emit(
                    LoweredOp::Select {
                        dst,
                        cond: vc,
                        t_val: vt,
                        f_val: vf,
                        elem_ty: spec.elem_ty,
                        cond_is_mask: false,
                    },
                    sc_cls,
                    None,
                );
            }
            _ => return None,
        }
        s_regs.insert(nid, dst);
    }
    for &(buf, val_node) in &spec.stores {
        let src = ensure_reg(
            resolve_sop(val_node, &s_regs)?,
            &mut blocks[b_epi_hdr],
            &mut alloc_sg,
        )?;
        blocks[b_epi_hdr].push_store(sc_cls, buf, Some(r_idx), 0, src, spec.elem_ty, 1, None);
    }
    blocks[b_epi_hdr].alu_i(AluKind::Add, r_idx, r_idx, 1, ElemTy::U64);
    blocks[b_epi_hdr].cbr_r(spec.cmp_kind, r_idx, r_lim, b_epi_hdr);
    blocks[b_epi_hdr].jmp(b_exit);

    let has_non_mem_ret = func.return_tys.iter().any(|t| !t.is_mem_token());
    let blocks = if spec.bailout.is_some()
        || has_non_mem_ret
        || spec.post_start < func.regions[spec.loop_region].nodes.len()
        || has_cold_ops_after(func, spec.loop_region, spec.post_start)
    {
        emit_post_loop_cold_ext(
            func,
            map,
            blocks,
            b_exit,
            spec.loop_region,
            spec.post_start,
            spec.bailout.as_ref(),
            &pre_aliases,
            &[],
            &[],
            &pre_cache,
        )?
    } else {
        blocks[b_exit].ret(Vec::new());
        blocks
    };

    Some(build_synced_function_with_peaks(
        func,
        map,
        profile,
        v32,
        blocks,
        Some(PackedSimdInfo {
            class: v32,
            lanes: 32,
            block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
            is_counted_loop: true,
        }),
        true,
        usize::from(next_g),
        usize::from(peak_vec),
        false,
    ))
}
