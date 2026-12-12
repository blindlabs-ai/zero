//! Post-copy Store-To-Load Forwarding (STLF) optimization, constant index folding,
//! and dead-source / return-value ALU coalescing.

use std::collections::BTreeMap;

use crate::ir::{AluKind, BufAccess, ElemTy, Function, MachineOperand, PhysReg, RegClass, RegMap};

use super::super::patterns::{LoweredBlock, LoweredInstr, LoweredOp};
use super::const_unroll::{ConstOpKind, ConstUnrollPlan};
use super::emit::instr_def_reg;

pub(super) fn is_straight_line_post(out_post: &[LoweredInstr]) -> bool {
    for ins in out_post {
        match &ins.op {
            LoweredOp::Load { .. }
            | LoweredOp::Store { .. }
            | LoweredOp::Cast { .. }
            | LoweredOp::Mov { .. }
            | LoweredOp::Alu { .. }
            | LoweredOp::Unary { .. }
            | LoweredOp::Cmp { .. }
            | LoweredOp::Select { .. }
            | LoweredOp::Ret { .. } => {}
            _ => return false,
        }
    }
    true
}

pub(super) fn visit_post_op_gpr_reads_mut(op: &mut LoweredOp, mut f: impl FnMut(&mut PhysReg)) {
    let mut gpr = |r: &mut PhysReg| {
        if r.class == RegClass::Gpr {
            f(r);
        }
    };
    match op {
        LoweredOp::Load { idx: Some(r), .. } | LoweredOp::Prefetch { idx: Some(r), .. } => gpr(r),
        LoweredOp::Store { idx, src, .. } => {
            if let Some(r) = idx.as_mut() {
                gpr(r);
            }
            gpr(src);
        }
        LoweredOp::Mov {
            src: MachineOperand::Reg(r) | MachineOperand::Mem { index: Some(r), .. },
            ..
        } => gpr(r),
        LoweredOp::Cast { src, .. } | LoweredOp::Unary { src, .. } => gpr(src),
        LoweredOp::Alu { lhs, rhs, .. } | LoweredOp::Cmp { lhs, rhs, .. } => {
            gpr(lhs);
            if let MachineOperand::Reg(r) | MachineOperand::Mem { index: Some(r), .. } = rhs {
                gpr(r);
            }
        }
        LoweredOp::Select {
            cond, t_val, f_val, ..
        } => [cond, t_val, f_val].into_iter().for_each(gpr),
        LoweredOp::Ret { vals } => vals.iter_mut().for_each(gpr),
        _ => {}
    }
}

fn op_touches_gpr(op: &LoweredOp, reg: PhysReg) -> bool {
    if instr_def_reg(op) == Some(reg) {
        return true;
    }
    let mut tmp = op.clone();
    let mut hit = false;
    visit_post_op_gpr_reads_mut(&mut tmp, |r| {
        if *r == reg {
            hit = true;
        }
    });
    hit
}

fn fold_const_mem_indices(out_post: &mut Vec<LoweredInstr>) {
    if !is_straight_line_post(out_post) {
        return;
    }
    let mut const_gprs: [Option<i64>; 16] = [None; 16];
    for ins in out_post.iter_mut() {
        match ins.op.clone() {
            LoweredOp::Mov {
                dst,
                src: MachineOperand::Imm(c),
            } if dst.class == RegClass::Gpr && usize::from(dst.index) < 16 => {
                const_gprs[usize::from(dst.index)] = Some(c);
            }
            LoweredOp::Load {
                dst,
                buf,
                idx: Some(ir),
                disp,
                elem_ty,
                vec_lanes,
            } => {
                if ir.class == RegClass::Gpr
                    && usize::from(ir.index) < 16
                    && let Some(c) = const_gprs[usize::from(ir.index)]
                    && let Some(off) = c.checked_mul(i64::from(elem_ty.bytes()))
                    && let Some(sum) = i64::from(disp).checked_add(off)
                    && let Ok(d32) = i32::try_from(sum)
                {
                    let new_op = LoweredOp::Load {
                        dst,
                        buf,
                        idx: None,
                        disp: d32,
                        elem_ty,
                        vec_lanes,
                    };
                    *ins = LoweredInstr::from_op(new_op, ins.class, ins.source_node);
                }
                if dst.class == RegClass::Gpr && usize::from(dst.index) < 16 {
                    const_gprs[usize::from(dst.index)] = None;
                }
            }
            LoweredOp::Store {
                buf,
                idx: Some(ir),
                disp,
                src,
                elem_ty,
                vec_lanes,
            } => {
                if ir.class == RegClass::Gpr
                    && usize::from(ir.index) < 16
                    && let Some(c) = const_gprs[usize::from(ir.index)]
                    && let Some(off) = c.checked_mul(i64::from(elem_ty.bytes()))
                    && let Some(sum) = i64::from(disp).checked_add(off)
                    && let Ok(d32) = i32::try_from(sum)
                {
                    let new_op = LoweredOp::Store {
                        buf,
                        idx: None,
                        disp: d32,
                        src,
                        elem_ty,
                        vec_lanes,
                    };
                    *ins = LoweredInstr::from_op(new_op, ins.class, ins.source_node);
                }
            }
            _ => {
                if let Some(d) = instr_def_reg(&ins.op)
                    && d.class == RegClass::Gpr
                    && usize::from(d.index) < 16
                {
                    const_gprs[usize::from(d.index)] = None;
                }
            }
        }
    }

    let mut keep = vec![true; out_post.len()];
    for i in 0..out_post.len() {
        let LoweredOp::Mov {
            dst,
            src: MachineOperand::Imm(_),
        } = out_post[i].op
        else {
            continue;
        };
        if dst.class != RegClass::Gpr {
            continue;
        }
        let mut read_before_redef = false;
        for later in &out_post[i + 1..] {
            let mut tmp = later.op.clone();
            visit_post_op_gpr_reads_mut(&mut tmp, |r| {
                if *r == dst {
                    read_before_redef = true;
                }
            });
            if read_before_redef || instr_def_reg(&later.op) == Some(dst) {
                break;
            }
        }
        if !read_before_redef {
            keep[i] = false;
        }
    }
    let mut idx = 0usize;
    out_post.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

fn coalesce_post_copy_alus(out_post: &mut [LoweredInstr], map: &RegMap) {
    if !is_straight_line_post(out_post) {
        return;
    }
    for i in 0..out_post.len() {
        let LoweredOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            ..
        } = out_post[i].op
        else {
            continue;
        };
        if dst.class != RegClass::Gpr
            || lhs.class != RegClass::Gpr
            || dst == lhs
            || matches!(kind, AluKind::Div | AluKind::Rem)
            || matches!(rhs, MachineOperand::Reg(r) if r == dst || r == lhs)
            || map.all_buf_regs().any(|r| r == lhs)
        {
            continue;
        }
        let lhs_touched_later = out_post[i + 1..].iter_mut().any(|ins| {
            let mut hit = instr_def_reg(&ins.op) == Some(lhs);
            visit_post_op_gpr_reads_mut(&mut ins.op, |r| {
                if *r == lhs {
                    hit = true;
                }
            });
            hit
        });
        if lhs_touched_later {
            continue;
        }
        let mut new_op = out_post[i].op.clone();
        if let LoweredOp::Alu { dst: d, .. } = &mut new_op {
            *d = lhs;
        }
        out_post[i] = LoweredInstr::from_op(new_op, out_post[i].class, out_post[i].source_node);
        for ins in &mut out_post[i + 1..] {
            let mut changed = false;
            visit_post_op_gpr_reads_mut(&mut ins.op, |r| {
                if *r == dst {
                    *r = lhs;
                    changed = true;
                }
            });
            let redef = instr_def_reg(&ins.op) == Some(dst);
            if changed {
                *ins = LoweredInstr::from_op(ins.op.clone(), ins.class, ins.source_node);
            }
            if redef {
                break;
            }
        }
    }

    // Retarget single scalar return value to RAX (`PhysReg::gpr(0)`) when RAX is free.
    let rax = PhysReg::gpr(0);
    if !map.all_buf_regs().any(|r| r == rax)
        && let Some(LoweredOp::Ret { vals }) = out_post.last().map(|i| &i.op)
        && vals.len() == 1
        && vals[0].class == RegClass::Gpr
        && vals[0] != rax
    {
        let ret_r = vals[0];
        let def_idx = (0..out_post.len() - 1)
            .rev()
            .find(|&i| instr_def_reg(&out_post[i].op) == Some(ret_r));
        if let Some(di) = def_idx {
            let can_retarget_op = match &out_post[di].op {
                LoweredOp::Load { .. }
                | LoweredOp::Mov { .. }
                | LoweredOp::Cast { .. }
                | LoweredOp::Unary { .. } => true,
                LoweredOp::Alu { kind, rhs, .. } => {
                    !matches!(kind, AluKind::Div | AluKind::Rem)
                        && !matches!(rhs, MachineOperand::Reg(r) if *r == rax)
                }
                _ => false,
            };
            let rax_free_after = out_post[di + 1..]
                .iter()
                .all(|ins| !op_touches_gpr(&ins.op, rax));
            if can_retarget_op && rax_free_after {
                let mut new_op = out_post[di].op.clone();
                match &mut new_op {
                    LoweredOp::Load { dst, .. }
                    | LoweredOp::Mov { dst, .. }
                    | LoweredOp::Cast { dst, .. }
                    | LoweredOp::Unary { dst, .. }
                    | LoweredOp::Alu { dst, .. } => *dst = rax,
                    _ => {}
                }
                out_post[di] =
                    LoweredInstr::from_op(new_op, out_post[di].class, out_post[di].source_node);
                for ins in &mut out_post[di + 1..] {
                    let mut changed = false;
                    visit_post_op_gpr_reads_mut(&mut ins.op, |r| {
                        if *r == ret_r {
                            *r = rax;
                            changed = true;
                        }
                    });
                    let redef = instr_def_reg(&ins.op) == Some(ret_r);
                    if changed {
                        *ins = LoweredInstr::from_op(ins.op.clone(), ins.class, ins.source_node);
                    }
                    if redef {
                        break;
                    }
                }
            }
        }
    }
}

fn is_gpr_reserved(func: &Function, map: &RegMap, r: PhysReg) -> bool {
    if map.all_buf_regs().any(|br| br == r) {
        return true;
    }
    let root = &func.regions[func.root_region];
    root.arguments.iter().enumerate().any(|(i, &arg_id)| {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        !is_buf && map.assignments.get(&arg_id) == Some(&r)
    })
}

fn rename_load_dst_forward(out_post: &mut [LoweredInstr], idx: usize, old: PhysReg, new: PhysReg) {
    if let LoweredOp::Load { dst, .. } = &mut out_post[idx].op {
        *dst = new;
        out_post[idx] = LoweredInstr::from_op(
            out_post[idx].op.clone(),
            out_post[idx].class,
            out_post[idx].source_node,
        );
    }
    for ins in &mut out_post[idx + 1..] {
        let mut changed = false;
        visit_post_op_gpr_reads_mut(&mut ins.op, |r| {
            if *r == old {
                *r = new;
                changed = true;
            }
        });
        let redef = instr_def_reg(&ins.op) == Some(old);
        if changed {
            *ins = LoweredInstr::from_op(ins.op.clone(), ins.class, ins.source_node);
        }
        if redef {
            break;
        }
    }
}

/// Eliminates post-copy Store-To-Load Forwarding stalls, constant index moves,
/// redundant byte casts, and dead-`lhs` / return-value ALU copies.
pub(super) fn optimize_post_copy_stlf(
    func: &Function,
    map: &RegMap,
    plan: &ConstUnrollPlan,
    blocks: &mut [LoweredBlock],
    cur_blk: usize,
    ranges: (usize, usize, usize),
) {
    let (vst_start_idx, step0_vst_end, post_start_idx) = ranges;
    if blocks.len() != 1 || !plan.bailouts.is_empty() || plan.steps.is_empty() {
        return;
    }
    let step = &plan.steps[0];
    if step.stores.len() != 1 {
        return;
    }
    let st = &step.stores[0];
    let ConstOpKind::Load {
        buf: src_buf,
        disp: src_disp,
    } = st.nodes[st.root]
    else {
        return;
    };
    let (Some(src_decl), Some(dst_decl)) = (
        func.bufs.get(usize::from(src_buf)),
        func.bufs.get(usize::from(st.dst_buf)),
    ) else {
        return;
    };
    if src_buf == st.dst_buf
        || dst_decl.access != BufAccess::MutNoAlias
        || src_decl.alias_group == dst_decl.alias_group
        || func
            .bufs
            .iter()
            .enumerate()
            .any(|(i, b)| i != usize::from(st.dst_buf) && b.alias_group == dst_decl.alias_group)
        || (src_decl.access == BufAccess::MutNoAlias
            && func
                .bufs
                .iter()
                .enumerate()
                .any(|(i, b)| i != usize::from(src_buf) && b.alias_group == src_decl.alias_group))
    {
        return;
    }
    let instrs = &mut blocks[cur_blk].instrs;
    if vst_start_idx >= step0_vst_end
        || step0_vst_end > post_start_idx
        || post_start_idx >= instrs.len()
    {
        return;
    }
    let mut src_written_in_steps = false;
    for (rel_idx, ins) in instrs[vst_start_idx..post_start_idx].iter().enumerate() {
        match ins.op {
            LoweredOp::Store { buf, .. } => {
                if buf == st.dst_buf && vst_start_idx + rel_idx >= step0_vst_end {
                    return;
                }
                if buf == src_buf {
                    src_written_in_steps = true;
                }
            }
            LoweredOp::Broadcast { .. } | LoweredOp::VZeroUpper => {}
            _ => return,
        }
    }

    let mut out_post = instrs.split_off(post_start_idx);
    fold_const_mem_indices(&mut out_post);

    let mut dst_written_all = false;
    let mut dst_written_ranges: Vec<(i32, i32)> = Vec::new();
    let mut src_written_in_post = false;
    let mut loaded_src: BTreeMap<(i32, ElemTy), PhysReg> = BTreeMap::new();
    let mut u8_gprs = [false; 16];
    let mut rewritten: Vec<(LoweredInstr, Option<(i32, bool)>)> =
        Vec::with_capacity(out_post.len());

    for ins in out_post {
        match ins.op {
            LoweredOp::Load {
                dst,
                buf,
                idx: None,
                disp,
                elem_ty,
                vec_lanes: 1,
            } if dst.class == RegClass::Gpr && usize::from(dst.index) < 16 => {
                let mut cur_ins = ins;
                let mut eff_buf = buf;
                let mut eff_disp = disp;
                let mut fwd_orig_disp: Option<(i32, bool)> = None;
                let end_disp = i64::from(disp) + i64::from(elem_ty.bytes());
                let range_overlaps_written = dst_written_all
                    || dst_written_ranges
                        .iter()
                        .any(|&(s, e)| i64::from(disp) < i64::from(e) && end_disp > i64::from(s));
                if !range_overlaps_written
                    && !src_written_in_post
                    && buf == st.dst_buf
                    && disp >= st.dst_disp
                    && end_disp <= i64::from(st.dst_disp) + i64::from(step.total_bytes)
                {
                    eff_buf = src_buf;
                    eff_disp = src_disp + (disp - st.dst_disp);
                    fwd_orig_disp = Some((disp, true));
                    cur_ins = LoweredInstr::from_op(
                        LoweredOp::Load {
                            dst,
                            buf: eff_buf,
                            idx: None,
                            disp: eff_disp,
                            elem_ty,
                            vec_lanes: 1,
                        },
                        cur_ins.class,
                        cur_ins.source_node,
                    );
                }
                if eff_buf == src_buf && (!src_written_in_steps || fwd_orig_disp.is_some()) {
                    if let Some(&prev_r) = loaded_src.get(&(eff_disp, elem_ty)) {
                        if prev_r == dst {
                            continue;
                        }
                        let mov = LoweredOp::Mov {
                            dst,
                            src: MachineOperand::Reg(prev_r),
                        };
                        cur_ins = LoweredInstr::from_op(mov, cur_ins.class, cur_ins.source_node);
                        loaded_src.retain(|_, &mut r| r != dst);
                        u8_gprs[usize::from(dst.index)] = u8_gprs[usize::from(prev_r.index)];
                        rewritten.push((cur_ins, None));
                        continue;
                    }
                    loaded_src.retain(|_, &mut r| r != dst);
                    loaded_src.insert((eff_disp, elem_ty), dst);
                    u8_gprs[usize::from(dst.index)] = elem_ty == ElemTy::U8;
                    rewritten.push((cur_ins, fwd_orig_disp.or(Some((eff_disp, false)))));
                    continue;
                }
                loaded_src.retain(|_, &mut r| r != dst);
                u8_gprs[usize::from(dst.index)] = elem_ty == ElemTy::U8;
                rewritten.push((cur_ins, None));
            }
            LoweredOp::Store {
                buf,
                idx,
                disp,
                elem_ty,
                ..
            } => {
                if buf == st.dst_buf {
                    if idx.is_none() {
                        if let Some(end) = disp.checked_add(i32::from(elem_ty.bytes())) {
                            dst_written_ranges.push((disp, end));
                        } else {
                            dst_written_all = true;
                        }
                    } else {
                        dst_written_all = true;
                    }
                } else if buf == src_buf {
                    src_written_in_post = true;
                    loaded_src.clear();
                }
                rewritten.push((ins, None));
            }
            LoweredOp::Cast {
                dst,
                src,
                to: ElemTy::U8,
                ..
            } if dst.class == RegClass::Gpr
                && src.class == RegClass::Gpr
                && dst == src
                && usize::from(dst.index) < 16
                && u8_gprs[usize::from(dst.index)] =>
            {
                continue;
            }
            LoweredOp::Mov {
                dst,
                src: MachineOperand::Reg(s),
            } if dst.class == RegClass::Gpr && s.class == RegClass::Gpr => {
                let d_idx = usize::from(dst.index);
                let s_idx = usize::from(s.index);
                if d_idx < 16 {
                    u8_gprs[d_idx] = s_idx < 16 && u8_gprs[s_idx];
                    loaded_src.retain(|_, &mut r| r != dst);
                }
                rewritten.push((ins, None));
            }
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                ..
            } if dst.class == RegClass::Gpr => {
                let d_idx = usize::from(dst.index);
                let l_u8 = lhs.class == RegClass::Gpr
                    && usize::from(lhs.index) < 16
                    && u8_gprs[usize::from(lhs.index)];
                let next_u8 = match (kind, rhs) {
                    (AluKind::And, MachineOperand::Imm(c)) => {
                        (0..=127).contains(&c) || (l_u8 && (0..=255).contains(&c))
                    }
                    (AluKind::Or, MachineOperand::Imm(c)) => l_u8 && (0..=127).contains(&c),
                    (AluKind::Shr | AluKind::Ushr, _) => l_u8,
                    _ => false,
                };
                if d_idx < 16 {
                    u8_gprs[d_idx] = next_u8;
                    loaded_src.retain(|_, &mut r| r != dst);
                }
                rewritten.push((ins, None));
            }
            LoweredOp::Cast { dst, to, .. } if dst.class == RegClass::Gpr => {
                let d_idx = usize::from(dst.index);
                if d_idx < 16 {
                    u8_gprs[d_idx] = to == ElemTy::U8;
                    loaded_src.retain(|_, &mut r| r != dst);
                }
                rewritten.push((ins, None));
            }
            LoweredOp::Ret { .. } => {
                rewritten.push((ins, None));
            }
            _ => {
                rewritten.push((ins, None));
                dst_written_all = true;
                src_written_in_post = true;
                loaded_src.clear();
                u8_gprs = [false; 16];
            }
        }
    }

    let mut out_post: Vec<LoweredInstr> = Vec::with_capacity(rewritten.len());
    let mut fwd_meta: Vec<Option<(i32, bool)>> = Vec::with_capacity(rewritten.len());
    for (ins, meta) in rewritten {
        out_post.push(ins);
        fwd_meta.push(meta);
    }

    coalesce_post_copy_alus(&mut out_post, map);
    let added = super::pre_store_mask::fuse_pre_store_const_masks(
        st,
        step0_vst_end - vst_start_idx,
        instrs,
        vst_start_idx,
        src_written_in_steps,
        &mut out_post,
        &mut fwd_meta,
    );
    let post_start_idx = post_start_idx + added;

    // Hoist forwarded/pre-zeroize `Load(src_buf)` instructions before `vst_start_idx`.
    let mut hoisted: Vec<LoweredInstr> = Vec::new();
    let mut k = 0usize;
    while k < out_post.len() {
        match out_post[k].op {
            LoweredOp::Store { buf, .. } if buf == src_buf => break,
            LoweredOp::Load {
                dst,
                buf,
                idx: None,
                elem_ty,
                vec_lanes: 1,
                ..
            } if buf == src_buf
                && dst.class == RegClass::Gpr
                && fwd_meta[k].is_some()
                && (!src_written_in_steps || fwd_meta[k].is_some_and(|(_, is_fwd)| is_fwd)) =>
            {
                let mut hoist_reg = None;
                let dst_clear = !is_gpr_reserved(func, map, dst)
                    && instrs[vst_start_idx..post_start_idx]
                        .iter()
                        .all(|ins| !op_touches_gpr(&ins.op, dst))
                    && out_post[..k]
                        .iter()
                        .all(|ins| !op_touches_gpr(&ins.op, dst));
                if dst_clear {
                    hoist_reg = Some(dst);
                } else {
                    for g in 0u8..8u8 {
                        let cand = PhysReg::gpr(g);
                        if !is_gpr_reserved(func, map, cand)
                            && instrs[vst_start_idx..post_start_idx]
                                .iter()
                                .all(|ins| !op_touches_gpr(&ins.op, cand))
                            && out_post.iter().all(|ins| !op_touches_gpr(&ins.op, cand))
                        {
                            rename_load_dst_forward(&mut out_post, k, dst, cand);
                            hoist_reg = Some(cand);
                            break;
                        }
                    }
                }
                if hoist_reg.is_some() {
                    let ld = out_post.remove(k);
                    fwd_meta.remove(k);
                    hoisted.push(ld);
                    continue;
                } else if src_written_in_steps
                    && let Some((orig_disp, true)) = fwd_meta[k]
                    && let LoweredOp::Load { disp, buf, .. } = &mut out_post[k].op
                {
                    *buf = st.dst_buf;
                    *disp = orig_disp;
                    out_post[k] = LoweredInstr::from_op(
                        out_post[k].op.clone(),
                        out_post[k].class,
                        out_post[k].source_node,
                    );
                }
                let _ = elem_ty;
            }
            LoweredOp::Load { .. }
            | LoweredOp::Store { .. }
            | LoweredOp::Cast { .. }
            | LoweredOp::Mov { .. }
            | LoweredOp::Alu { .. }
            | LoweredOp::Unary { .. }
            | LoweredOp::Cmp { .. }
            | LoweredOp::Select { .. }
            | LoweredOp::Ret { .. } => {}
            _ => break,
        }
        k += 1;
    }

    let hoisted_len = hoisted.len();
    for (offset, ld) in hoisted.into_iter().enumerate() {
        instrs.insert(vst_start_idx + offset, ld);
    }
    let vec_start = vst_start_idx + hoisted_len;
    let mut vst_seq = instrs.split_off(vec_start);
    let pre_vst = schedule_early_post_stores(func, map, &mut vst_seq, &mut out_post);
    instrs.extend(pre_vst);
    instrs.extend(vst_seq);
    instrs.extend(out_post);
}

fn ranges_disjoint(func: &Function, a: (u8, i64, i64), b: (u8, i64, i64)) -> bool {
    let (Some(ba), Some(bb)) = (
        func.bufs.get(usize::from(a.0)),
        func.bufs.get(usize::from(b.0)),
    ) else {
        return false;
    };
    if ba.alias_group != bb.alias_group {
        return true;
    }
    a.0 == b.0 && (a.2 <= b.1 || b.2 <= a.1)
}

pub(super) fn gpr_bit_mask(r: PhysReg) -> u32 {
    if r.class == RegClass::Gpr && r.index < 32 {
        1u32 << r.index
    } else {
        0
    }
}

fn op_gpr_rw(map: &RegMap, op: &LoweredOp) -> (u32, u32, bool) {
    let mut reads = 0u32;
    let mut writes = 0u32;
    if let Some(d) = instr_def_reg(op) {
        writes |= gpr_bit_mask(d);
    }
    let mut tmp = op.clone();
    visit_post_op_gpr_reads_mut(&mut tmp, |r| reads |= gpr_bit_mask(*r));
    let mem_buf = match op {
        LoweredOp::Load { buf, .. } | LoweredOp::Store { buf, .. } => Some(*buf),
        _ => None,
    };
    if let Some(buf) = mem_buf
        && let Some(&br) = map.buf_regs.get(&buf)
    {
        reads |= gpr_bit_mask(br);
    }
    if let LoweredOp::SliceLen { buf, .. } = op
        && let Some(&lr) = map.buf_len_regs.get(buf)
    {
        reads |= gpr_bit_mask(lr);
    }
    let is_pure_gpr = match op {
        LoweredOp::Mov { dst, src } => {
            dst.class == RegClass::Gpr
                && (matches!(src, MachineOperand::Reg(r) if r.class == RegClass::Gpr)
                    || matches!(src, MachineOperand::Imm(c) if i32::try_from(*c).is_ok()))
        }
        LoweredOp::Alu {
            kind,
            dst,
            lhs,
            rhs,
            ..
        } => {
            dst.class == RegClass::Gpr
                && lhs.class == RegClass::Gpr
                && !matches!(kind, AluKind::Div | AluKind::Rem)
                && (matches!(rhs, MachineOperand::Reg(r) if r.class == RegClass::Gpr)
                    || matches!(rhs, MachineOperand::Imm(c) if i32::try_from(*c).is_ok()))
        }
        LoweredOp::Unary { dst, src, .. } | LoweredOp::Cast { dst, src, .. } => {
            dst.class == RegClass::Gpr && src.class == RegClass::Gpr
        }
        LoweredOp::Cmp { dst, lhs, rhs, .. } => {
            dst.class == RegClass::Gpr
                && lhs.class == RegClass::Gpr
                && (matches!(rhs, MachineOperand::Reg(r) if r.class == RegClass::Gpr)
                    || matches!(rhs, MachineOperand::Imm(c) if i32::try_from(*c).is_ok()))
        }
        _ => false,
    };
    (reads, writes, is_pure_gpr)
}

fn schedule_early_post_stores(
    func: &Function,
    map: &RegMap,
    vst_seq: &mut Vec<LoweredInstr>,
    out_post: &mut Vec<LoweredInstr>,
) -> Vec<LoweredInstr> {
    if vst_seq.is_empty() || out_post.is_empty() {
        return Vec::new();
    }
    let mut vst_read_gprs = 0u32;
    let mut vst_writes: Vec<Option<(u8, i64, i64)>> = Vec::with_capacity(vst_seq.len());
    for ins in vst_seq.iter() {
        let (r, w, _) = op_gpr_rw(map, &ins.op);
        if w != 0 {
            return Vec::new();
        }
        vst_read_gprs |= r;
        match &ins.op {
            LoweredOp::Store {
                buf,
                idx: None,
                disp,
                src,
                elem_ty,
                vec_lanes,
            } if src.class == RegClass::Vec => {
                let start = i64::from(*disp);
                let width = i64::from(elem_ty.bytes()) * i64::from(*vec_lanes);
                vst_writes.push(Some((*buf, start, start + width)));
            }
            LoweredOp::Broadcast {
                dst,
                src: MachineOperand::Imm(_),
                ..
            } if dst.class == RegClass::Vec => vst_writes.push(None),
            LoweredOp::SimdConstMask { .. } => vst_writes.push(None),
            LoweredOp::VZeroUpper => vst_writes.push(None),
            _ => return Vec::new(),
        }
    }

    // Hoist pure non-memory GPR ops before `vst_seq[0]` when they do not clobber
    // `vst_seq` base GPRs or violate RAW/WAR/WAW hazards with unhoisted ops.
    let mut pre_vst: Vec<LoweredInstr> = Vec::new();
    let mut unhoisted_reads = 0u32;
    let mut unhoisted_writes = 0u32;
    let mut hoist_flags = vec![false; out_post.len()];
    for (idx, ins) in out_post.iter().enumerate() {
        if matches!(
            ins.op,
            LoweredOp::Ret { .. } | LoweredOp::HostBarrier { .. }
        ) {
            break;
        }
        let (reads, writes, is_pure_gpr) = op_gpr_rw(map, &ins.op);
        if is_pure_gpr
            && (writes & (vst_read_gprs | unhoisted_reads | unhoisted_writes)) == 0
            && (reads & unhoisted_writes) == 0
        {
            hoist_flags[idx] = true;
        } else {
            unhoisted_reads |= reads;
            unhoisted_writes |= writes;
            if !matches!(
                ins.op,
                LoweredOp::Load { .. }
                    | LoweredOp::Store { .. }
                    | LoweredOp::Mov { .. }
                    | LoweredOp::Alu { .. }
                    | LoweredOp::Unary { .. }
                    | LoweredOp::Cast { .. }
                    | LoweredOp::Cmp { .. }
                    | LoweredOp::Select { .. }
            ) {
                break;
            }
        }
    }
    if hoist_flags.iter().any(|&h| h) {
        let mut pos = 0usize;
        out_post.retain(|ins| {
            let h = hoist_flags[pos];
            pos += 1;
            if h {
                pre_vst.push(ins.clone());
                false
            } else {
                true
            }
        });
    }

    if vst_seq.len() < 2 {
        return pre_vst;
    }
    let mut last_store_end = 0usize;
    let mut post_writes: Vec<(u8, i64, i64)> = Vec::new();
    for (idx, ins) in out_post.iter().enumerate() {
        match &ins.op {
            LoweredOp::Mov { dst, src }
                if dst.class == RegClass::Gpr
                    && (matches!(src, MachineOperand::Reg(r) if r.class == RegClass::Gpr)
                        || matches!(src, MachineOperand::Imm(_))) => {}
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                ..
            } if dst.class == RegClass::Gpr
                && lhs.class == RegClass::Gpr
                && !matches!(kind, AluKind::Div | AluKind::Rem)
                && !matches!(rhs, MachineOperand::Reg(r) if r.class != RegClass::Gpr) => {}
            LoweredOp::Unary { dst, src, .. } | LoweredOp::Cast { dst, src, .. }
                if dst.class == RegClass::Gpr && src.class == RegClass::Gpr => {}
            LoweredOp::Cmp { dst, lhs, rhs, .. }
                if dst.class == RegClass::Gpr
                    && lhs.class == RegClass::Gpr
                    && !matches!(rhs, MachineOperand::Reg(r) if r.class != RegClass::Gpr) => {}
            LoweredOp::Select {
                dst,
                cond,
                t_val,
                f_val,
                ..
            } if dst.class == RegClass::Gpr
                && cond.class == RegClass::Gpr
                && t_val.class == RegClass::Gpr
                && f_val.class == RegClass::Gpr => {}
            LoweredOp::Store {
                buf,
                idx: None,
                disp,
                src,
                elem_ty,
                vec_lanes: 1,
            } if src.class == RegClass::Gpr => {
                let start = i64::from(*disp);
                let end = start + i64::from(elem_ty.bytes());
                post_writes.push((*buf, start, end));
                last_store_end = idx + 1;
            }
            _ => break,
        }
    }
    if last_store_end == 0 {
        return pre_vst;
    }
    let mut split_vst = vst_seq.len();
    while split_vst > 1 {
        let prev = split_vst - 1;
        let ok = match vst_writes[prev] {
            None => true,
            Some(vr) => post_writes.iter().all(|&pr| ranges_disjoint(func, vr, pr)),
        };
        if !ok {
            break;
        }
        split_vst = prev;
    }
    if split_vst == vst_seq.len() {
        return pre_vst;
    }
    // Ensure remaining post-ops do not load/store buffers written by `vst_seq[split_vst..]`.
    for ins in &out_post[last_store_end..] {
        let mem_buf = match ins.op {
            LoweredOp::Load { buf, .. } | LoweredOp::Store { buf, .. } => Some(buf),
            _ => None,
        };
        if let Some(buf) = mem_buf {
            let l_grp = func.bufs.get(usize::from(buf)).map(|b| b.alias_group);
            if vst_writes[split_vst..]
                .iter()
                .flatten()
                .any(|&(vb, _, _)| func.bufs.get(usize::from(vb)).map(|b| b.alias_group) == l_grp)
            {
                return pre_vst;
            }
        }
    }
    let early_ops: Vec<LoweredInstr> = out_post.drain(..last_store_end).collect();
    let tail_vst: Vec<LoweredInstr> = vst_seq.drain(split_vst..).collect();
    vst_seq.extend(early_ops);
    vst_seq.extend(tail_vst);
    pre_vst
}
