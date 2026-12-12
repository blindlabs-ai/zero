//! Fused `ElemTy::F32` stride-4 AoS `8x4` transpose + left-to-right `vaddss`
//! Map+Reduction lowering and IEEE-754 bit-exact `Select -> Min/Max` matching.

use std::collections::BTreeMap;

use crate::ir::{AluKind, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg};
use crate::monoid::unwrap_idx_and_cast;
use crate::opt::struct_soa::eval_const_i64;

use super::super::patterns::{LoweredBlock, LoweredOp, SelectedClass, UnaryKind};
use super::lcs_emit::{
    ChunkAlloc, LoopEmitCtx, VecChunkState, VecPool, compute_body_last_use_ext, resolve_vec_operand,
};
use super::{CountedLoopSpec, LoopKind, LowerPlan, MAX_SAFE_VEC, emit_shuf_tag};

pub(super) fn match_scaled_iv(func: &Function, tb_i: NodeId, nid: NodeId, scale: i64) -> bool {
    let u = unwrap_idx_and_cast(func, nid);
    match func.nodes[u].op {
        Op::Mul(a, b) => {
            (unwrap_idx_and_cast(func, a) == tb_i && eval_const_i64(func, b) == Some(scale))
                || (unwrap_idx_and_cast(func, b) == tb_i && eval_const_i64(func, a) == Some(scale))
        }
        Op::Shl(a, b) if scale > 0 && (scale as u64).is_power_of_two() => {
            unwrap_idx_and_cast(func, a) == tb_i
                && eval_const_i64(func, b) == Some(i64::from(scale.trailing_zeros()))
        }
        Op::Add(a, b) if scale == 2 => {
            unwrap_idx_and_cast(func, a) == tb_i && unwrap_idx_and_cast(func, b) == tb_i
        }
        _ => false,
    }
}

/// Matches a stride-4 AoS `f32` load at `i * 4 + off` (`0 <= off < 4`), or at
/// `shadow4_iv + off` when `shadow4_iv` is a verified lockstep stride-4 IV.
pub(in crate::asm::isle) fn match_aos4_f32_load_shadow(
    func: &Function,
    tb_i: NodeId,
    shadow4_iv: Option<NodeId>,
    buf: u8,
    idx: NodeId,
) -> Option<(u8, u8)> {
    if func.bufs.get(usize::from(buf))?.elem_ty != ElemTy::F32 {
        return None;
    }
    let is_s4 = |u: NodeId| match_scaled_iv(func, tb_i, u, 4) || shadow4_iv == Some(u);
    let u = unwrap_idx_and_cast(func, idx);
    if is_s4(u) {
        return Some((buf, 0));
    }
    let (a, b) = match func.nodes[u].op {
        Op::Add(a, b) | Op::BitOr(a, b) => (a, b),
        _ => return None,
    };
    let off = if is_s4(unwrap_idx_and_cast(func, a)) {
        eval_const_i64(func, b)?
    } else if is_s4(unwrap_idx_and_cast(func, b)) {
        eval_const_i64(func, a)?
    } else {
        return None;
    };
    (0..4).contains(&off).then_some((buf, off as u8))
}

fn same_f32_expr(func: &Function, x: NodeId, y: NodeId, depth: u8) -> bool {
    if x == y {
        return true;
    }
    if depth >= 4 {
        return false;
    }
    match (&func.nodes[x].op, &func.nodes[y].op) {
        (Op::ConstF32(a), Op::ConstF32(b)) => a == b,
        (Op::Add(ax, bx), Op::Add(ay, by))
        | (Op::Sub(ax, bx), Op::Sub(ay, by))
        | (Op::Mul(ax, bx), Op::Mul(ay, by))
        | (Op::Min(ax, bx), Op::Min(ay, by))
        | (Op::Max(ax, bx), Op::Max(ay, by)) => {
            same_f32_expr(func, *ax, *ay, depth + 1) && same_f32_expr(func, *bx, *by, depth + 1)
        }
        _ => false,
    }
}

/// Bit-exact IEEE-754 `f32` `Select -> vminps / vmaxps` matcher preserving exact
/// x86 `src1, src2` operand order (including `NaN`, `-0.0`, and `avail > pref ? avail - pref : +0.0`).
pub(in crate::asm::isle) fn match_f32_minmax_select_ext(
    func: &Function,
    nid: NodeId,
) -> Option<(AluKind, NodeId, NodeId)> {
    let Op::Select { cond, t_val, f_val } = func.nodes[nid].op else {
        return None;
    };
    let Op::Cmp(ck, a, b) = func.nodes[cond].op else {
        return None;
    };
    if matches!(func.nodes[f_val].op, Op::ConstF32(0))
        && let Op::Sub(sa, sb) = func.nodes[t_val].op
    {
        let sub_matches = match ck {
            CmpKind::Gt => same_f32_expr(func, sa, a, 0) && same_f32_expr(func, sb, b, 0),
            CmpKind::Lt => same_f32_expr(func, sa, b, 0) && same_f32_expr(func, sb, a, 0),
            _ => false,
        };
        if sub_matches {
            return Some((AluKind::Max, t_val, f_val));
        }
    }
    match ck {
        CmpKind::Lt if same_f32_expr(func, t_val, a, 0) && same_f32_expr(func, f_val, b, 0) => {
            Some((AluKind::Min, t_val, f_val))
        }
        CmpKind::Gt if same_f32_expr(func, t_val, a, 0) && same_f32_expr(func, f_val, b, 0) => {
            Some((AluKind::Max, t_val, f_val))
        }
        CmpKind::Lt if same_f32_expr(func, t_val, b, 0) && same_f32_expr(func, f_val, a, 0) => {
            Some((AluKind::Max, t_val, f_val))
        }
        CmpKind::Gt if same_f32_expr(func, t_val, b, 0) && same_f32_expr(func, f_val, a, 0) => {
            Some((AluKind::Min, t_val, f_val))
        }
        _ => None,
    }
}

/// Matches general `Op::Select { cond: Cmp(Lt | Gt, a, b), t_val, f_val }` over `f32` values.
pub(in crate::asm::isle) fn match_f32_cmp_select(
    func: &Function,
    nid: NodeId,
) -> Option<(CmpKind, NodeId, NodeId, NodeId, NodeId)> {
    let Op::Select { cond, t_val, f_val } = func.nodes[nid].op else {
        return None;
    };
    let Op::Cmp(ck, a, b) = func.nodes[cond].op else {
        return None;
    };
    if !matches!(ck, CmpKind::Lt | CmpKind::Gt) {
        return None;
    }
    [a, b, t_val, f_val]
        .into_iter()
        .all(|id| func.nodes.get(id).is_some_and(|n| n.ty == ElemTy::F32))
        .then_some((ck, a, b, t_val, f_val))
}

/// Collects DAG value operands of an `f32` `Op::Select` without materializing its `Op::Cmp` node.
pub(in crate::asm::isle) fn collect_f32_select_operands(
    func: &Function,
    nid: NodeId,
    out: &mut Vec<NodeId>,
) -> bool {
    if let Some((_, lhs, rhs)) = match_f32_minmax_select_ext(func, nid) {
        out.push(lhs);
        out.push(rhs);
        return true;
    }
    if let Some((_, a, b, t_val, f_val)) = match_f32_cmp_select(func, nid) {
        out.push(a);
        out.push(b);
        out.push(t_val);
        out.push(f_val);
        return true;
    }
    false
}

/// Lowers general `Op::Select { cond: Cmp(Lt | Gt, a, b), t_val, f_val }` bit-exactly
/// across all IEEE-754 `f32` triples using `+0 TCB` `vmaxps/vminps + vpcmpeqd + vblendvps`.
pub(in crate::asm::isle) fn emit_f32_cmp_select(
    func: &Function,
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
    blk: &mut LoweredBlock,
    dst: PhysReg,
    nid: NodeId,
    scalar: bool,
    regs: &BTreeMap<NodeId, PhysReg>,
) -> Option<()> {
    let (ck, a, b, t_val, f_val) = match_f32_cmp_select(func, nid)?;
    let va = resolve_vec_operand(spec, plan, a, regs)?;
    let vb = resolve_vec_operand(spec, plan, b, regs)?;
    let vt = resolve_vec_operand(spec, plan, t_val, regs)?;
    let vf = resolve_vec_operand(spec, plan, f_val, regs)?;
    let cmp_alu = match ck {
        CmpKind::Lt => AluKind::Max,
        CmpKind::Gt => AluKind::Min,
        _ => return None,
    };
    let fp_class = if scalar {
        SelectedClass::Scalar32
    } else {
        SelectedClass::VecF32x8
    };
    blk.push_alu(
        fp_class,
        cmp_alu,
        dst,
        vb,
        MachineOperand::Reg(va),
        ElemTy::F32,
        32,
    );
    blk.emit(
        LoweredOp::Cmp {
            kind: CmpKind::Eq,
            dst,
            lhs: dst,
            rhs: MachineOperand::Reg(va),
            elem_ty: ElemTy::I32,
            mask_only: true,
        },
        SelectedClass::VecI32x8,
        None,
    );
    blk.emit(
        LoweredOp::Select {
            dst,
            cond: dst,
            t_val: vf,
            f_val: vt,
            elem_ty: ElemTy::I32,
            cond_is_mask: true,
        },
        SelectedClass::VecI32x8,
        None,
    );
    Some(())
}

/// Emits TCB-certified 8x4 AoS -> SoA transpose (`X, Y, Z, W` across 8 lanes)
/// using `vpermq (0xD0)`, `vpshufd (0xE0)`, and `vpblendd (0xF1)`.
fn emit_aos4_transpose(
    blk: &mut LoweredBlock,
    r_idx4: PhysReg,
    buf: u8,
    alloc: &mut ChunkAlloc<'_>,
) -> Option<[PhysReg; 4]> {
    let r0 = alloc.alloc()?;
    let r1 = alloc.alloc()?;
    let r2 = alloc.alloc()?;
    let r3 = alloc.alloc()?;
    let t0 = alloc.alloc_temp()?;
    let t1 = alloc.alloc_temp()?;
    for (k, &rk) in [r0, r1, r2, r3].iter().enumerate() {
        blk.vld(
            SelectedClass::VecF32x8,
            rk,
            buf,
            Some(r_idx4),
            (k as i32) * 32,
            ElemTy::F32,
            8,
        );
        emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0xD8, rk, rk, rk, 8);
        emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xE0, 0xD8, rk, rk, rk, 8);
    }
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0xB1, t0, r1, r1, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xCC, t1, r0, t0, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0xB1, t0, r0, r0, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xCC, r1, t0, r1, 8);

    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0xB1, r0, r3, r3, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xCC, t0, r2, r0, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0xB1, r0, r2, r2, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xCC, r3, r0, r3, 8);

    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0x4E, r0, t0, t0, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xF0, r0, t1, r0, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0x4E, r2, t1, t1, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xF0, r2, r2, t0, 8);

    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0x4E, t0, r3, r3, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xD0, 0x4E, t1, r1, r1, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xF0, r1, r1, t0, 8);
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF1, 0xF0, r3, t1, r3, 8);

    alloc.release_temps();
    Some([r0, r1, r2, r3])
}

fn push_addss(blk: &mut LoweredBlock, v_acc: PhysReg, src: PhysReg) {
    blk.push_alu(
        SelectedClass::Scalar32,
        AluKind::FAdd,
        v_acc,
        v_acc,
        MachineOperand::Reg(src),
        ElemTy::F32,
        32,
    );
}

/// Emits exact left-to-right 8-lane `f32` scalar reduction (`vaddss`) into `v_acc`
/// using `vpshufd (0xE0)` and `vextracti128 (0xF0)` for 0-ULP parity.
fn emit_f32_ltr_reduce(
    blk: &mut LoweredBlock,
    v_acc: PhysReg,
    v_area: PhysReg,
    alloc: &mut ChunkAlloc<'_>,
) -> Option<()> {
    let t0 = alloc.alloc_temp()?;
    let t1 = alloc.alloc_temp()?;
    push_addss(blk, v_acc, v_area);
    for imm in [0x39u8, 0x4E, 0x03] {
        emit_shuf_tag(
            blk,
            SelectedClass::VecF32x8,
            0xE0,
            imm,
            t0,
            v_area,
            v_area,
            8,
        );
        push_addss(blk, v_acc, t0);
    }
    emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xF0, 1, t1, v_area, v_area, 8);
    push_addss(blk, v_acc, t1);
    for imm in [0x39u8, 0x4E, 0x03] {
        emit_shuf_tag(blk, SelectedClass::VecF32x8, 0xE0, imm, t0, t1, t1, 8);
        push_addss(blk, v_acc, t0);
    }
    alloc.release_temps();
    Some(())
}

fn free_dead_regs(
    regs: &mut BTreeMap<NodeId, PhysReg>,
    next_free_vec: u8,
    last_use: &BTreeMap<NodeId, usize>,
    step: usize,
    alloc: &mut ChunkAlloc<'_>,
) {
    let candidates: Vec<PhysReg> = regs.values().copied().collect();
    for r in candidates {
        if r.index >= next_free_vec
            && !regs
                .iter()
                .any(|(&n, &reg)| reg == r && last_use.get(&n).copied().unwrap_or(0) > step)
            && let ChunkAlloc::Pooled { pool, .. } = alloc
        {
            pool.free(r);
        }
    }
    regs.retain(|&n, _| last_use.get(&n).copied().unwrap_or(0) > step);
}

/// Emits liveness-pooled `f32x8` AoS-4 + Map+Reduction vector loop body (`<= 13` YMMs).
pub(in crate::asm::isle) fn emit_aos4_f32_body(
    env: &LoopEmitCtx<'_>,
    blk: &mut LoweredBlock,
    state: &mut VecChunkState,
) -> Option<()> {
    let (func, spec, plan) = (env.func, env.spec, env.plan);
    let last_use = compute_body_last_use_ext(func, &plan.body_eval_order, plan, true);
    let mut pool = VecPool::new(plan.next_free_vec, state.peak_v, MAX_SAFE_VEC);
    let mut regs: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
    let mut alloc = ChunkAlloc::Pooled {
        pool: &mut pool,
        temps: Vec::new(),
    };
    for (step, &nid) in plan.body_eval_order.iter().enumerate() {
        if let Some(&(buf, _)) = plan.aos4_loads.get(&nid) {
            if !regs.contains_key(&nid) {
                let r_idx4 = plan.r_idx4?;
                let fields = emit_aos4_transpose(blk, r_idx4, buf, &mut alloc)?;
                let mut used_f = [false; 4];
                for (&lnid, &(lbuf, off)) in &plan.aos4_loads {
                    if lbuf == buf && last_use.get(&lnid).copied().unwrap_or(0) > step {
                        regs.insert(lnid, fields[usize::from(off)]);
                        used_f[usize::from(off)] = true;
                    }
                }
                for (f, &used) in used_f.iter().enumerate() {
                    if !used && let ChunkAlloc::Pooled { pool: p, .. } = &mut alloc {
                        p.free(fields[f]);
                    }
                }
            }
        } else if let Op::Load { buf, .. } = func.nodes[nid].op {
            let dst = alloc.alloc()?;
            let extra = spec.load_byte_offsets.get(&nid).copied().unwrap_or(0);
            let eff_buf = spec
                .load_shift_slots
                .get(&nid)
                .and_then(|&slot| plan.shifted_bufs.get(slot))
                .map_or(buf, |x| x.0);
            blk.vld(
                plan.class,
                dst,
                eff_buf,
                Some(plan.r_idx),
                extra,
                plan.elem_ty,
                plan.ymm_lanes as u8,
            );
            regs.insert(nid, dst);
        } else {
            super::super::simd_loop_emit::emit_non_load_dag_node(
                env, blk, nid, &mut regs, &mut alloc,
            )?;
        }
        free_dead_regs(&mut regs, plan.next_free_vec, &last_use, step, &mut alloc);
    }

    let LoopKind::Map {
        stores,
        store_stride: 1,
    } = &plan.kind
    else {
        return None;
    };
    for st in stores {
        let eff_buf = st
            .shift_slot
            .and_then(|slot| plan.shifted_bufs.get(slot))
            .map_or(st.buf, |x| x.0);
        blk.vst(
            plan.class,
            eff_buf,
            Some(plan.r_idx),
            0,
            resolve_vec_operand(spec, plan, st.val_node, &regs)?,
            plan.elem_ty,
            plan.ymm_lanes as u8,
        );
    }
    if let Some((_, elem_root)) = plan.f32_reduce {
        let v_area = resolve_vec_operand(spec, plan, elem_root, &regs)?;
        let keys: Vec<NodeId> = regs.keys().copied().collect();
        for k in keys {
            if let Some(r) = regs.remove(&k)
                && r != v_area
                && r.index >= plan.next_free_vec
                && !regs.values().any(|&other| other == r)
                && let ChunkAlloc::Pooled { pool: p, .. } = &mut alloc
            {
                p.free(r);
            }
        }
        emit_f32_ltr_reduce(blk, plan.v_accs[0], v_area, &mut alloc)?;
    }
    state.peak_v = state.peak_v.max(pool.peak_v);
    state.next_v = plan.next_free_vec;
    Some(())
}

/// Emits liveness-pooled `Scalar32` epilogue supporting AoS-4 loads and `f32` `vaddss` reduction.
pub(in crate::asm::isle) fn emit_f32_pooled_scalar_epilogue(
    func: &Function,
    spec: &CountedLoopSpec,
    plan: &LowerPlan,
    blk: &mut LoweredBlock,
) -> Option<()> {
    let last_use = compute_body_last_use_ext(func, &spec.body_eval_order, plan, true);
    let LoopKind::Map {
        stores,
        store_stride: 1,
    } = &plan.kind
    else {
        return None;
    };

    let mut pool = VecPool::new(plan.next_free_vec, plan.next_free_vec, MAX_SAFE_VEC);
    let mut alloc = ChunkAlloc::Pooled {
        pool: &mut pool,
        temps: Vec::new(),
    };
    let mut regs: BTreeMap<NodeId, PhysReg> = BTreeMap::new();

    for (step, &nid) in spec.body_eval_order.iter().enumerate() {
        let dst = alloc.alloc()?;
        let node = &func.nodes[nid];
        if let Some(&(buf, off)) = plan.aos4_loads.get(&nid) {
            blk.push_load(
                SelectedClass::Scalar32,
                dst,
                buf,
                Some(plan.r_idx4?),
                i32::from(off) * 4,
                ElemTy::F32,
                1,
                None,
            );
        } else {
            match &node.op {
                Op::Load { buf, .. } => {
                    let extra = spec.load_byte_offsets.get(&nid).copied().unwrap_or(0);
                    let eff_buf = spec
                        .load_shift_slots
                        .get(&nid)
                        .and_then(|&slot| plan.shifted_bufs.get(slot))
                        .map_or(*buf, |x| x.0);
                    blk.push_load(
                        SelectedClass::Scalar32,
                        dst,
                        eff_buf,
                        Some(plan.r_idx),
                        extra,
                        ElemTy::F32,
                        1,
                        None,
                    );
                }
                Op::Add(..)
                | Op::Sub(..)
                | Op::Mul(..)
                | Op::Div(..)
                | Op::Min(..)
                | Op::Max(..) => {
                    let (ak, a, b) = super::super::simd_loop_emit::op_to_alu_pub(&node.op)?;
                    let fk = match ak {
                        AluKind::Add => AluKind::FAdd,
                        AluKind::Sub => AluKind::FSub,
                        AluKind::Mul => AluKind::FMul,
                        AluKind::Div => AluKind::FDiv,
                        other => other,
                    };
                    let (va, vb) = (
                        resolve_vec_operand(spec, plan, a, &regs)?,
                        resolve_vec_operand(spec, plan, b, &regs)?,
                    );
                    blk.push_alu(
                        SelectedClass::Scalar32,
                        fk,
                        dst,
                        va,
                        MachineOperand::Reg(vb),
                        ElemTy::F32,
                        32,
                    );
                }
                Op::Fma(a, b, c) => {
                    blk.emit(
                        LoweredOp::Fma {
                            dst,
                            a: resolve_vec_operand(spec, plan, *a, &regs)?,
                            b: resolve_vec_operand(spec, plan, *b, &regs)?,
                            c: resolve_vec_operand(spec, plan, *c, &regs)?,
                        },
                        SelectedClass::Scalar32,
                        None,
                    );
                }
                Op::Abs(a) | Op::Neg(a) => {
                    let uk = if matches!(node.op, Op::Abs(_)) {
                        UnaryKind::Abs
                    } else {
                        UnaryKind::Neg
                    };
                    blk.emit(
                        LoweredOp::Unary {
                            op: uk,
                            dst,
                            src: resolve_vec_operand(spec, plan, *a, &regs)?,
                            elem_ty: ElemTy::F32,
                        },
                        SelectedClass::Scalar32,
                        None,
                    );
                }
                Op::Select { .. } => {
                    if let Some((ak, lhs, rhs)) = match_f32_minmax_select_ext(func, nid) {
                        let (va, vb) = (
                            resolve_vec_operand(spec, plan, lhs, &regs)?,
                            resolve_vec_operand(spec, plan, rhs, &regs)?,
                        );
                        blk.push_alu(
                            SelectedClass::Scalar32,
                            ak,
                            dst,
                            va,
                            MachineOperand::Reg(vb),
                            ElemTy::F32,
                            32,
                        );
                    } else {
                        emit_f32_cmp_select(func, spec, plan, blk, dst, nid, true, &regs)?;
                    }
                }
                _ => return None,
            }
        }
        regs.insert(nid, dst);
        free_dead_regs(&mut regs, plan.next_free_vec, &last_use, step, &mut alloc);
    }

    for st in stores {
        let src_r = resolve_vec_operand(spec, plan, st.val_node, &regs)?;
        let eff_buf = st
            .shift_slot
            .and_then(|slot| plan.shifted_bufs.get(slot))
            .map_or(st.buf, |x| x.0);
        blk.push_store(
            SelectedClass::Scalar32,
            eff_buf,
            Some(plan.r_idx),
            0,
            src_r,
            ElemTy::F32,
            1,
            None,
        );
    }
    if let Some((_, elem_root)) = plan.f32_reduce {
        let src_r = resolve_vec_operand(spec, plan, elem_root, &regs)?;
        blk.push_alu(
            SelectedClass::Scalar32,
            AluKind::FAdd,
            plan.v_accs[0],
            plan.v_accs[0],
            MachineOperand::Reg(src_r),
            ElemTy::F32,
            32,
        );
    }
    Some(())
}
