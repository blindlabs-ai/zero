//! Template construction and single/two-group CFG emission for `batch_0d1d`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op,
    PhysReg, RegClass, RegMap, SafetyWitness,
};

use super::batch_0d1d::{BatchLoopSpec, InvRef, clone_body_for_m_batches, collect_hoist_sets};
use super::batch_0d1d_lcs::{LcsBodyArgs, select_lcs_unroll, try_emit_lcs_loop_body};
use super::batch_0d1d_scalar::{
    MAX_SAFE_GPR, MAX_SAFE_VEC, build_synced_function, can_widen_u32_to_64,
    canonicalize_select_clamps, domain_of, emit_mask_u16, eval_root_node, fits_domain,
    push_store_pack_and_recolor, root_arg_regs, unwrap_all_casts,
};
use super::gpr_plan::alloc_caller_first_from_mask;
use super::patterns::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass,
    node_domain,
};
use super::simd::{SimdLowerEnv, VecBuildCtx, collect_dag_nodes, infer_node_domain};
use super::simd_match::match_vec_group;
use super::u8x32_batch::{recolor_chunk_above, try_lower_select_mask_const};

pub(super) struct BodyChunkPlan {
    pub(super) hoist_instrs: Vec<LoweredInstr>,
    pub(super) template_instrs: Vec<LoweredInstr>,
}

struct HoistReuse<'a> {
    consts: &'a BTreeMap<i64, PhysReg>,
    gprs: &'a BTreeMap<PhysReg, PhysReg>,
    next_hoist: u8,
}

struct BatchCfgInput<'a> {
    func: &'a Function,
    map: &'a RegMap,
    profile: ArchProfile,
    spec: &'a BatchLoopSpec,
    class: SelectedClass,
    m_main: usize,
    m_tail: usize,
    unroll: usize,
    next_hoist: u8,
    main_plan: &'a BodyChunkPlan,
    tail_plan: &'a BodyChunkPlan,
    root_cache: &'a BTreeMap<NodeId, PhysReg>,
    param_gprs: &'a BTreeMap<NodeId, PhysReg>,
    used_gpr_mask: u32,
    peak_gprs: usize,
}

fn alloc_cfg_gpr(
    profile: ArchProfile,
    used_mask: &mut u32,
    peak_gprs: &mut usize,
) -> Option<PhysReg> {
    let max_gpr = profile.budget().max_gprs.min(usize::from(MAX_SAFE_GPR) + 1);
    alloc_caller_first_from_mask(profile, max_gpr, true, 0, used_mask, peak_gprs)
}

fn build_chunk_template(
    orig: &Function,
    safety: Option<&SafetyWitness>,
    spec: &BatchLoopSpec,
    param_gprs: &BTreeMap<NodeId, PhysReg>,
    m_batches: usize,
    class: SelectedClass,
    shared: Option<&HoistReuse<'_>>,
) -> Option<(
    BodyChunkPlan,
    BTreeMap<i64, PhysReg>,
    BTreeMap<PhysReg, PhysReg>,
    u8,
)> {
    let (mut bf, bmap, out_lanes, _, _) =
        clone_body_for_m_batches(orig, safety, spec, param_gprs, m_batches)?;
    let (out_buf, mut lane_roots) = out_lanes.into_iter().next()?;
    canonicalize_select_clamps(&mut bf, &mut lane_roots);
    let out_ty = bf.bufs[usize::from(out_buf)].elem_ty;

    let vec_elem = match class {
        SelectedClass::VecU8x32 => ElemTy::U8,
        SelectedClass::VecI16x16 => ElemTy::I16,
        SelectedClass::VecI32x8 => ElemTy::I32,
        SelectedClass::VecI64x4 => ElemTy::I64,
        _ => return None,
    };
    let (chunk, lanes) = (usize::from(class.lanes()), lane_roots.len());
    let (non_shift, mut const_vals, arg_ids) =
        collect_hoist_sets(&bf, &lane_roots, class.lane_bits());
    let (mut all_nodes, mut vis) = (Vec::new(), BTreeSet::new());
    for &r in &lane_roots {
        collect_dag_nodes(&bf, r, &mut vis, &mut all_nodes);
    }
    let mut inferred = BTreeMap::new();
    for &nid in &all_nodes {
        inferred.insert(nid, infer_node_domain(&bf, None, nid, &inferred));
    }
    let root_set: BTreeSet<NodeId> = lane_roots.iter().copied().collect();
    for &nid in &all_nodes {
        if !root_set.contains(&nid)
            && let Op::Cast { val, to, .. } = bf.nodes[nid].op
        {
            let load_ext_ok = matches!(
                (&bf.nodes[val].op, to),
                (Op::Load { buf, .. }, ElemTy::U32 | ElemTy::I32) if bf.bufs[usize::from(*buf)].elem_ty == ElemTy::U16
            ) || matches!(
                (&bf.nodes[val].op, to),
                (Op::Load { buf, .. }, ElemTy::I16 | ElemTy::U16) if matches!(bf.bufs[usize::from(*buf)].elem_ty, ElemTy::U8 | ElemTy::I8)
            );
            if !load_ext_ok && to.bytes() < bf.nodes[val].ty.bytes() {
                let vd = domain_of(&bf, None, bf.root_region, &inferred, val);
                let nat = to.natural_domain();
                if !fits_domain(vd, nat.lo, nat.hi) {
                    return None;
                }
            }
        }
    }
    let roots_fit_u16 = |roots: &[NodeId]| {
        roots.iter().all(|&r| {
            let d = domain_of(
                &bf,
                None,
                bf.root_region,
                &inferred,
                unwrap_all_casts(&bf, r),
            );
            fits_domain(d, 0, 65_535)
        })
    };
    if matches!(out_ty, ElemTy::U16 | ElemTy::I16)
        && matches!(class, SelectedClass::VecI64x4 | SelectedClass::VecI32x8)
        && !roots_fit_u16(&lane_roots)
    {
        const_vals.insert(0xFFFF);
    }

    let mut hoist_instrs = Vec::new();
    let mut hoisted_consts = shared.map(|s| s.consts.clone()).unwrap_or_default();
    let mut hoisted_gprs = shared.map(|s| s.gprs.clone()).unwrap_or_default();
    let mut next_hoist = shared.map_or(0, |s| s.next_hoist);
    let hoist_limit = MAX_SAFE_VEC.saturating_sub(4);
    let bcast_lanes =
        if class == SelectedClass::VecI64x4 && matches!(out_ty, ElemTy::I32 | ElemTy::U32) {
            4u8
        } else {
            lanes.min(chunk) as u8
        };

    if shared.is_none() {
        for arg_id in arg_ids {
            if next_hoist >= hoist_limit {
                break;
            }
            let Some(&sr) = bmap.assignments.get(&arg_id) else {
                continue;
            };
            if hoisted_gprs.contains_key(&sr) {
                continue;
            }
            let dst = PhysReg::vec(next_hoist);
            next_hoist += 1;
            hoisted_gprs.insert(sr, dst);
            hoist_instrs.push(LoweredInstr::from_op(
                LoweredOp::Broadcast {
                    dst,
                    src: MachineOperand::Reg(sr),
                    elem_ty: vec_elem,
                    lanes: bcast_lanes,
                },
                class,
                None,
            ));
        }
        for c in const_vals {
            if next_hoist >= hoist_limit {
                break;
            }
            let dst = PhysReg::vec(next_hoist);
            next_hoist += 1;
            hoisted_consts.insert(c, dst);
            hoist_instrs.push(LoweredInstr::from_op(
                LoweredOp::Broadcast {
                    dst,
                    src: MachineOperand::Imm(c),
                    elem_ty: vec_elem,
                    lanes: bcast_lanes,
                },
                class,
                None,
            ));
        }
    }

    let env = SimdLowerEnv {
        func: &bf,
        safety: None,
        map: &bmap,
    };
    let mut template_instrs = Vec::new();
    let seed_memo = |ctx: &mut VecBuildCtx, n_lanes: usize| {
        ctx.next_vec = next_hoist;
        ctx.hoisted_consts = hoisted_consts.clone();
        for &nid in &non_shift {
            match bf.nodes[nid].op {
                Op::ConstInt(c) => {
                    if let Some(&r) = hoisted_consts.get(&c) {
                        ctx.memo.push((vec![nid; n_lanes], false, r));
                    }
                }
                Op::RegionArg { .. } => {
                    if let Some(&sr) = bmap.assignments.get(&nid)
                        && let Some(&r) = hoisted_gprs.get(&sr)
                    {
                        ctx.memo.push((vec![nid; n_lanes], false, r));
                    }
                }
                _ => {}
            }
        }
    };

    if class == SelectedClass::VecI64x4
        && matches!(out_ty, ElemTy::U16 | ElemTy::I16)
        && (lanes == 4 || lanes % 8 == 0)
    {
        let step = if lanes == 4 { 4 } else { 8 };
        for start in (0..lanes).step_by(step) {
            let mut ctx = VecBuildCtx::default();
            seed_memo(&mut ctx, 4);
            let mut out_lo = match_vec_group(
                env,
                &mut ctx,
                &lane_roots[start..start + 4],
                class,
                start,
                false,
            )?;
            let mut out_hi = if step == 8 {
                Some(match_vec_group(
                    env,
                    &mut ctx,
                    &lane_roots[start + 4..start + 8],
                    class,
                    start + 4,
                    false,
                )?)
            } else {
                None
            };
            if !roots_fit_u16(&lane_roots[start..start + 4]) {
                out_lo = emit_mask_u16(&mut ctx, class, vec_elem, 4, out_lo, &hoisted_consts)?;
            }
            if let Some(hi) = out_hi
                && !roots_fit_u16(&lane_roots[start + 4..start + 8])
            {
                out_hi = Some(emit_mask_u16(
                    &mut ctx,
                    class,
                    vec_elem,
                    4,
                    hi,
                    &hoisted_consts,
                )?);
            }
            push_store_pack_and_recolor(
                &mut ctx,
                class,
                out_buf,
                (start * 2) as i32,
                out_lo,
                out_hi,
                ElemTy::I64,
                ElemTy::U16,
                false,
                step as u8,
                next_hoist,
                &mut template_instrs,
            )?;
        }
    } else if class == SelectedClass::VecI64x4
        && matches!(out_ty, ElemTy::I32 | ElemTy::U32)
        && lanes == 8
    {
        let mut ctx = VecBuildCtx::default();
        seed_memo(&mut ctx, 4);
        let out_lo = match_vec_group(env, &mut ctx, &lane_roots[0..4], class, 0, false)?;
        let out_hi = match_vec_group(env, &mut ctx, &lane_roots[4..8], class, 4, false)?;
        let dst_nat = out_ty.natural_domain();
        let roots_fit_dst = lane_roots.iter().all(|&r| {
            let d = domain_of(
                &bf,
                None,
                bf.root_region,
                &inferred,
                unwrap_all_casts(&bf, r),
            );
            fits_domain(d, dst_nat.lo, dst_nat.hi)
        });
        let any_cast_root = lane_roots
            .iter()
            .any(|&r| matches!(bf.nodes[r].op, Op::Cast { .. }));
        push_store_pack_and_recolor(
            &mut ctx,
            class,
            out_buf,
            0,
            out_lo,
            Some(out_hi),
            ElemTy::I64,
            out_ty,
            !roots_fit_dst && !any_cast_root,
            8,
            next_hoist,
            &mut template_instrs,
        )?;
    } else {
        for c_idx in 0..lanes.div_ceil(chunk) {
            let start = c_idx * chunk;
            let slice_roots = &lane_roots[start..(start + chunk).min(lanes)];
            if slice_roots.len() < chunk
                && !(slice_roots.len() == 4 && class == SelectedClass::VecI32x8)
                && !matches!(class, SelectedClass::VecI16x16 | SelectedClass::VecU8x32)
            {
                return None;
            }
            let mut ctx = VecBuildCtx::default();
            seed_memo(&mut ctx, slice_roots.len());
            let mut out_reg = try_lower_select_mask_const(
                env,
                &mut ctx,
                slice_roots,
                class,
                vec_elem,
                start,
                &hoisted_consts,
            )
            .or_else(|| match_vec_group(env, &mut ctx, slice_roots, class, start, false))?;
            let disp = (start * usize::from(out_ty.bytes())) as i32;
            let sl = slice_roots.len() as u8;
            if class == SelectedClass::VecI16x16 && matches!(out_ty, ElemTy::U8 | ElemTy::I8) {
                let u8_ok = slice_roots.iter().all(|&r| {
                    fits_domain(domain_of(&bf, None, bf.root_region, &inferred, r), 0, 255)
                });
                push_store_pack_and_recolor(
                    &mut ctx,
                    class,
                    out_buf,
                    disp,
                    out_reg,
                    None,
                    ElemTy::I16,
                    if u8_ok { ElemTy::U8 } else { out_ty },
                    !u8_ok,
                    sl,
                    next_hoist,
                    &mut template_instrs,
                )?;
                continue;
            } else if class == SelectedClass::VecI32x8
                && matches!(out_ty, ElemTy::U16 | ElemTy::I16)
            {
                if !roots_fit_u16(slice_roots) {
                    out_reg =
                        emit_mask_u16(&mut ctx, class, vec_elem, sl, out_reg, &hoisted_consts)?;
                }
                push_store_pack_and_recolor(
                    &mut ctx,
                    class,
                    out_buf,
                    disp,
                    out_reg,
                    None,
                    ElemTy::I32,
                    ElemTy::U16,
                    false,
                    sl,
                    next_hoist,
                    &mut template_instrs,
                )?;
                continue;
            } else if class == SelectedClass::VecI32x8
                && matches!(out_ty, ElemTy::U64 | ElemTy::I64)
            {
                push_store_pack_and_recolor(
                    &mut ctx,
                    class,
                    out_buf,
                    disp,
                    out_reg,
                    None,
                    ElemTy::U32,
                    out_ty,
                    false,
                    sl,
                    next_hoist,
                    &mut template_instrs,
                )?;
                continue;
            }
            ctx.instrs.push(LoweredInstr::from_op(
                LoweredOp::Store {
                    buf: out_buf,
                    idx: None,
                    disp,
                    src: out_reg,
                    elem_ty: out_ty,
                    vec_lanes: sl,
                },
                class,
                None,
            ));
            for instr in &mut ctx.instrs {
                instr.source_node = None;
            }
            recolor_chunk_above(&mut ctx.instrs, next_hoist, MAX_SAFE_VEC, 0)?;
            template_instrs.extend(ctx.instrs);
        }
    }

    Some((
        BodyChunkPlan {
            hoist_instrs,
            template_instrs,
        },
        hoisted_consts,
        hoisted_gprs,
        next_hoist,
    ))
}

pub(super) fn patch_template_copy(
    func: &Function,
    spec: &BatchLoopSpec,
    template: &[LoweredInstr],
    r_offs: &[PhysReg],
    batch_offset: usize,
    m_batches: usize,
    next_hoist: u8,
    recolor: bool,
    dst_instrs: &mut Vec<LoweredInstr>,
) {
    let elem_disp_delta = |buf: u8| {
        let g = spec.buf_group[&buf];
        let eb = usize::from(func.bufs[usize::from(buf)].elem_ty.bytes());
        (batch_offset * m_batches * spec.groups[g].stride * eb) as i32
    };
    let patch_mem = |op: &mut crate::ir::MachineOperand| {
        if let crate::ir::MachineOperand::Mem {
            buf, index, disp, ..
        } = op
            && *buf != u8::MAX
            && let Some(&g) = spec.buf_group.get(buf)
        {
            *index = Some(r_offs[g]);
            *disp += elem_disp_delta(*buf);
        }
    };
    let mut copy: Vec<LoweredInstr> = Vec::with_capacity(template.len());
    for orig in template {
        let mut instr = orig.clone();
        match &mut instr.op {
            LoweredOp::Load { buf, idx, disp, .. }
            | LoweredOp::LoadExtend { buf, idx, disp, .. } => {
                let r_off = r_offs[spec.buf_group[buf]];
                *idx = Some(r_off);
                *disp += elem_disp_delta(*buf);
                if let MachineOp::Load { idx: w_idx, .. } = &mut instr.witness_op {
                    *w_idx = MachineOperand::Reg(r_off);
                }
            }
            LoweredOp::Store { buf, idx, disp, .. } => {
                let r_off = r_offs[spec.buf_group[buf]];
                *idx = Some(r_off);
                *disp += elem_disp_delta(*buf);
                if let MachineOp::Store { idx: w_idx, .. } = &mut instr.witness_op {
                    *w_idx = MachineOperand::Reg(r_off);
                }
            }
            LoweredOp::StorePack { buf, idx, disp, .. } => {
                *idx = Some(r_offs[spec.buf_group[buf]]);
                *disp += elem_disp_delta(*buf);
            }
            LoweredOp::Alu { rhs, .. }
            | LoweredOp::Cmp { rhs, .. }
            | LoweredOp::CmpBranch { rhs, .. }
            | LoweredOp::TrapIf { rhs, .. } => {
                patch_mem(rhs);
            }
            LoweredOp::Mov { src, .. } | LoweredOp::Broadcast { src, .. } => {
                patch_mem(src);
            }
            _ => {}
        }
        match &mut instr.witness_op {
            MachineOp::Alu { rhs, .. }
            | MachineOp::Cmp { rhs, .. }
            | MachineOp::CmpBranch { rhs, .. } => patch_mem(rhs),
            MachineOp::Mov { src, .. } => patch_mem(src),
            _ => {}
        }
        copy.push(instr);
    }
    if recolor && batch_offset > 0 {
        let _ = recolor_chunk_above(&mut copy, next_hoist, MAX_SAFE_VEC, batch_offset);
    }
    dst_instrs.extend(copy);
}

pub(super) fn emit_general_batch_loop(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    spec: &BatchLoopSpec,
) -> Option<LoweredFunction> {
    if spec.out_bufs.len() != 1 || spec.groups.len() > 2 {
        return None;
    }
    let out_buf = spec.out_bufs[0];
    let out_ty = func.bufs[usize::from(out_buf)].elem_ty;
    let out_stride = spec.groups[spec.buf_group[&out_buf]].stride;

    let body_nodes = &func.regions[spec.theta_body].nodes;
    let mut inferred = BTreeMap::new();
    for &nid in body_nodes {
        inferred.insert(nid, infer_node_domain(func, safety, nid, &inferred));
    }
    let all_u8 = func
        .bufs
        .iter()
        .all(|b| matches!(b.elem_ty, ElemTy::U8 | ElemTy::I8));
    let has_i64_in_buf = func
        .bufs
        .iter()
        .any(|b| b.id != out_buf && matches!(b.elem_ty, ElemTy::I64 | ElemTy::U64));
    let mut uses_shift_or_mul = false;
    let mut fits_u8 = matches!(out_ty, ElemTy::U8 | ElemTy::I8);
    let mut fits_i16 = matches!(out_ty, ElemTy::U8 | ElemTy::I8 | ElemTy::I16 | ElemTy::U16);
    for &nid in body_nodes {
        if matches!(
            func.nodes[nid].op,
            Op::Shl(..) | Op::Shr(..) | Op::Ushr(..) | Op::Mul(..)
        ) {
            uses_shift_or_mul = true;
        }
        if let Some(d) = inferred.get(&nid).copied()
            && !d.is_empty()
            && matches!(func.nodes[nid].op, Op::Load { .. } | Op::Store { .. })
        {
            fits_u8 &= d.lo >= 0 && d.hi <= 255;
            fits_i16 &= d.lo >= i128::from(i16::MIN) && d.hi <= i128::from(i16::MAX);
        }
    }
    for st in &spec.stores {
        let d = node_domain(func, safety, spec.theta_body, st.val);
        fits_u8 &= !d.is_empty() && d.lo >= 0 && d.hi <= 255;
        fits_i16 &= !d.is_empty() && d.lo >= i128::from(i16::MIN) && d.hi <= i128::from(i16::MAX);
    }

    let (class, m_main, m_tail) = if spec.groups.len() == 2 {
        if has_i64_in_buf && matches!(out_ty, ElemTy::I32 | ElemTy::U32) && out_stride == 8 {
            (SelectedClass::VecI64x4, 1, 1)
        } else {
            return None;
        }
    } else if matches!(out_ty, ElemTy::U8 | ElemTy::I8) && all_u8 {
        if !uses_shift_or_mul && fits_u8 && 32 % out_stride == 0 {
            (SelectedClass::VecU8x32, 32 / out_stride, 1)
        } else if (fits_i16 || fits_u8) && 16 % out_stride == 0 {
            (SelectedClass::VecI16x16, 16 / out_stride, 1)
        } else {
            return None;
        }
    } else if matches!(out_ty, ElemTy::U16 | ElemTy::I16)
        && (out_stride == 4 || out_stride % 8 == 0)
    {
        let m = if out_stride == 4 { 2 } else { 1 };
        (
            if has_i64_in_buf {
                SelectedClass::VecI64x4
            } else {
                SelectedClass::VecI32x8
            },
            m,
            1,
        )
    } else if matches!(out_ty, ElemTy::I32 | ElemTy::U32) {
        if !has_i64_in_buf && 8 % out_stride == 0 {
            (SelectedClass::VecI32x8, 8 / out_stride, 1)
        } else if has_i64_in_buf && out_stride == 8 {
            (SelectedClass::VecI64x4, 1, 1)
        } else {
            return None;
        }
    } else if matches!(out_ty, ElemTy::I64 | ElemTy::U64)
        && (out_stride == 4 || out_stride % 8 == 0)
    {
        if !has_i64_in_buf && can_widen_u32_to_64(func, safety, spec, out_buf, &inferred) {
            (
                SelectedClass::VecI32x8,
                if out_stride == 4 { 2 } else { 1 },
                1,
            )
        } else if out_stride % 4 == 0 {
            (SelectedClass::VecI64x4, 1, 1)
        } else {
            return None;
        }
    } else if matches!(out_ty, ElemTy::I64 | ElemTy::U64) && out_stride % 4 == 0 {
        (SelectedClass::VecI64x4, 1, 1)
    } else {
        return None;
    };

    let mut root_cache = BTreeMap::new();
    for (i, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf && let Some(&r) = map.assignments.get(&arg_id) {
            root_cache.insert(arg_id, r);
        }
    }
    let mut used_gpr_mask = 0u32;
    let mut peak_gprs = 0usize;
    for r in map
        .all_buf_regs()
        .chain(root_arg_regs(func, map).values().copied())
    {
        if r.class == RegClass::Gpr && usize::from(r.index) < 32 {
            used_gpr_mask |= 1u32 << r.index;
            peak_gprs = peak_gprs.max(usize::from(r.index) + 1);
        }
    }
    let mut param_gprs = BTreeMap::new();
    for &iref in spec.invariants.values() {
        if let InvRef::Root(rn) = iref {
            let r = match root_cache.get(&rn) {
                Some(&existing) => existing,
                None => {
                    let g = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
                    root_cache.insert(rn, g);
                    g
                }
            };
            param_gprs.insert(rn, r);
        }
    }

    let (main_plan, hoisted_consts, hoisted_gprs, next_hoist) =
        build_chunk_template(func, safety, spec, &param_gprs, m_main, class, None)?;
    let tail_plan = if m_tail == m_main {
        BodyChunkPlan {
            hoist_instrs: Vec::new(),
            template_instrs: main_plan.template_instrs.clone(),
        }
    } else {
        let reuse = HoistReuse {
            consts: &hoisted_consts,
            gprs: &hoisted_gprs,
            next_hoist,
        };
        build_chunk_template(func, safety, spec, &param_gprs, m_tail, class, Some(&reuse))?.0
    };

    let base_unroll =
        if spec.groups.len() == 1 && m_main == 1 && main_plan.template_instrs.len() <= 14 {
            4
        } else if main_plan.template_instrs.len() <= 32 {
            2
        } else {
            1
        };
    let unroll = select_lcs_unroll(
        func,
        spec,
        &main_plan.template_instrs,
        next_hoist,
        base_unroll,
    )
    .unwrap_or(base_unroll);

    let cfg = BatchCfgInput {
        func,
        map,
        profile,
        spec,
        class,
        m_main,
        m_tail,
        unroll,
        next_hoist,
        main_plan: &main_plan,
        tail_plan: &tail_plan,
        root_cache: &root_cache,
        param_gprs: &param_gprs,
        used_gpr_mask,
        peak_gprs,
    };
    emit_group_cfg(&cfg)
}

fn emit_group_cfg(cfg: &BatchCfgInput<'_>) -> Option<LoweredFunction> {
    let BatchCfgInput {
        func,
        map,
        profile,
        spec,
        class,
        m_main,
        m_tail,
        unroll,
        next_hoist,
        main_plan,
        tail_plan,
        root_cache: root_cache_in,
        param_gprs,
        mut used_gpr_mask,
        mut peak_gprs,
    } = *cfg;
    let two_group = spec.groups.len() == 2;
    let mut blocks: Vec<LoweredBlock> = (0..8)
        .map(|id| LoweredBlock {
            id,
            region: if matches!(id, 3 | 5) {
                spec.theta_body
            } else {
                func.root_region
            },
            align16: matches!(id, 3 | 5),
            is_loop_header: matches!(id, 3 | 5),
            instrs: Vec::new(),
        })
        .collect();
    let mut root_cache = root_cache_in.clone();

    let single_no_tail = !two_group && unroll == 1 && m_main == m_tail;
    let (r_offs, r_ctr, r_main_stop, r_tail_stop, main_step, tail_step) = if !two_group {
        let stride = spec.groups[0].stride;
        let (main_elems, tail_elems) = (m_main * unroll * stride, m_tail * stride);
        let r_lim = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        let mut eval_tmp = (32 - used_gpr_mask.leading_zeros()) as u8;
        eval_root_node(
            func,
            &mut blocks[0],
            spec.groups[0].lim_root,
            r_lim,
            &mut root_cache,
            &mut eval_tmp,
        )?;
        for (&rn, &pgpr) in param_gprs {
            if root_cache.get(&rn) != Some(&pgpr) {
                eval_root_node(
                    func,
                    &mut blocks[0],
                    rn,
                    pgpr,
                    &mut root_cache,
                    &mut eval_tmp,
                )?;
            }
        }
        let r_off = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        let r_vec_stop = r_lim;
        let r_tail_stop = if single_no_tail {
            r_lim
        } else {
            alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?
        };
        blocks[0].mov_i(r_off, 0);
        blocks[0].cbr_i(CmpKind::Lt, r_lim, stride as i64, 7);
        blocks[0].jmp(1);

        blocks[1].instrs.extend(main_plan.hoist_instrs.clone());
        if single_no_tail {
            blocks[1].jmp(2);
        } else {
            if tail_elems == 1 {
                blocks[1].mov_r(r_tail_stop, r_lim);
            } else {
                blocks[1].alu_i(
                    AluKind::Sub,
                    r_tail_stop,
                    r_lim,
                    (tail_elems - 1) as i64,
                    ElemTy::I64,
                );
            }
            blocks[1].cbr_i(CmpKind::Lt, r_lim, main_elems as i64, 4);
            blocks[1].jmp(2);
        }

        if main_elems > 1 {
            blocks[2].alu_i(
                AluKind::Sub,
                r_vec_stop,
                r_lim,
                (main_elems - 1) as i64,
                ElemTy::I64,
            );
        }
        blocks[2].jmp(3);
        (
            vec![r_off],
            r_off,
            r_vec_stop,
            r_tail_stop,
            main_elems,
            tail_elems,
        )
    } else {
        let (s0, s1) = (spec.groups[0].stride, spec.groups[1].stride);
        if !s0.is_power_of_two() || !s1.is_power_of_two() {
            return None;
        }
        let r_batches = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        let r_tmp_b = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        let mut eval_tmp = (32 - used_gpr_mask.leading_zeros()) as u8;
        eval_root_node(
            func,
            &mut blocks[0],
            spec.groups[0].lim_root,
            r_batches,
            &mut root_cache,
            &mut eval_tmp,
        )?;
        eval_root_node(
            func,
            &mut blocks[0],
            spec.groups[1].lim_root,
            r_tmp_b,
            &mut root_cache,
            &mut eval_tmp,
        )?;
        for (&rn, &pgpr) in param_gprs {
            if root_cache.get(&rn) != Some(&pgpr) {
                eval_root_node(
                    func,
                    &mut blocks[0],
                    rn,
                    pgpr,
                    &mut root_cache,
                    &mut eval_tmp,
                )?;
            }
        }
        let r_bidx = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        let r_off0 = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        let r_off1 = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        let r_vec_stop = alloc_cfg_gpr(profile, &mut used_gpr_mask, &mut peak_gprs)?;
        for (r, sh) in [
            (r_batches, s0.trailing_zeros() as i64),
            (r_tmp_b, s1.trailing_zeros() as i64),
        ] {
            blocks[0].alu_i(AluKind::Max, r, r, 0, ElemTy::I64);
            if sh > 0 {
                blocks[0].alu_i(AluKind::Ushr, r, r, sh, ElemTy::U64);
            }
        }
        blocks[0].alu_r(AluKind::Min, r_batches, r_batches, r_tmp_b, ElemTy::I64);
        for r in [r_bidx, r_off0, r_off1] {
            blocks[0].mov_i(r, 0);
        }
        blocks[0].cbr_i(CmpKind::Le, r_batches, 0, 7);
        blocks[0].jmp(1);

        blocks[1].instrs.extend(main_plan.hoist_instrs.clone());
        blocks[1].cbr_i(CmpKind::Lt, r_batches, unroll as i64, 4);
        blocks[1].jmp(2);

        blocks[2].alu_i(
            AluKind::Sub,
            r_vec_stop,
            r_batches,
            (unroll - 1) as i64,
            ElemTy::I64,
        );
        blocks[2].jmp(3);
        (
            vec![r_off0, r_off1],
            r_bidx,
            r_vec_stop,
            r_batches,
            unroll,
            1,
        )
    };

    let batch_m = if two_group { 1 } else { m_main };
    if !try_emit_lcs_loop_body(
        &LcsBodyArgs {
            func,
            spec,
            template: &main_plan.template_instrs,
            r_offs: &r_offs,
            unroll,
            m_batches: batch_m,
            next_hoist,
        },
        &mut blocks[3].instrs,
    ) {
        for u in 0..unroll {
            patch_template_copy(
                func,
                spec,
                &main_plan.template_instrs,
                &r_offs,
                u,
                batch_m,
                next_hoist,
                true,
                &mut blocks[3].instrs,
            );
        }
    }
    if two_group {
        for (idx, g) in spec.groups.iter().enumerate() {
            blocks[3].alu_i(
                AluKind::Add,
                r_offs[idx],
                r_offs[idx],
                (unroll * g.stride) as i64,
                ElemTy::U64,
            );
        }
    }
    blocks[3].alu_i(AluKind::Add, r_ctr, r_ctr, main_step as i64, ElemTy::U64);
    blocks[3].cbr_r(CmpKind::Ult, r_ctr, r_main_stop, 3);
    blocks[3].jmp(if single_no_tail { 6 } else { 4 });

    if single_no_tail {
        blocks[4].jmp(6);
        blocks[5].jmp(6);
    } else {
        blocks[4].cbr_r(CmpKind::Uge, r_ctr, r_tail_stop, 6);
        blocks[4].jmp(5);

        let tail_m = if two_group { 1 } else { m_tail };
        if !try_emit_lcs_loop_body(
            &LcsBodyArgs {
                func,
                spec,
                template: &tail_plan.template_instrs,
                r_offs: &r_offs,
                unroll: 1,
                m_batches: tail_m,
                next_hoist,
            },
            &mut blocks[5].instrs,
        ) {
            patch_template_copy(
                func,
                spec,
                &tail_plan.template_instrs,
                &r_offs,
                0,
                tail_m,
                next_hoist,
                true,
                &mut blocks[5].instrs,
            );
        }
        if two_group {
            for (idx, g) in spec.groups.iter().enumerate() {
                blocks[5].alu_i(
                    AluKind::Add,
                    r_offs[idx],
                    r_offs[idx],
                    g.stride as i64,
                    ElemTy::U64,
                );
            }
        }
        blocks[5].alu_i(AluKind::Add, r_ctr, r_ctr, tail_step as i64, ElemTy::U64);
        blocks[5].cbr_r(CmpKind::Ult, r_ctr, r_tail_stop, 5);
        blocks[5].jmp(6);
    }

    blocks[6].push_vzeroupper();
    blocks[6].jmp(7);
    blocks[7].ret(Vec::new());

    let out_buf = spec.out_bufs[0];
    Some(build_synced_function(
        func,
        map,
        profile,
        class,
        blocks,
        Some(PackedSimdInfo {
            class,
            lanes: class.lanes(),
            block_bytes: func.bufs[usize::from(out_buf)].block_bytes(),
            is_counted_loop: true,
        }),
        true,
    ))
}
