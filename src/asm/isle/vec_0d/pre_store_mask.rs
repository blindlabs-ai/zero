//! General algebraic pre-store `ConstMask32` fusion for straight-line byte-patch chains.

use crate::ir::{AluKind, ElemTy, MachineOperand, PhysReg, RegClass};

use super::super::patterns::{LoweredInstr, LoweredOp, SelectedClass};
use super::const_unroll::{ConstOpKind, ConstStoreDag};
use super::emit::instr_def_reg;
use super::post_copy_opt::{gpr_bit_mask, is_straight_line_post, visit_post_op_gpr_reads_mut};

#[derive(Clone, Copy)]
struct BytePatchExpr {
    disp: i32,
    and_mask: Option<u8>,
    or_mask: Option<u8>,
    deps: [usize; 4],
    dep_len: u8,
}

impl BytePatchExpr {
    fn push_dep(&mut self, idx: usize) -> bool {
        if usize::from(self.dep_len) >= self.deps.len() {
            return false;
        }
        self.deps[usize::from(self.dep_len)] = idx;
        self.dep_len += 1;
        true
    }
}

fn vec_reg_safe_before_store(tail: &[LoweredInstr], pos: usize, vec_reg: PhysReg) -> bool {
    for ins in &tail[pos + 1..] {
        match &ins.op {
            LoweredOp::Broadcast { dst, src, .. } => {
                if matches!(src, MachineOperand::Reg(r) if *r == vec_reg) {
                    return false;
                }
                if *dst == vec_reg {
                    return true;
                }
            }
            LoweredOp::Store { src, .. } if *src == vec_reg => return false,
            LoweredOp::VZeroUpper | LoweredOp::Store { .. } => {}
            _ => return false,
        }
    }
    true
}

/// Fuses straight-line constant-offset `And`/`Or` byte patches on `st.dst_buf`
/// into pre-store `LoweredOp::SimdConstMask` operations before `Store_W`.
pub(super) fn fuse_pre_store_const_masks(
    st: &ConstStoreDag,
    step0_cnt: usize,
    instrs: &mut Vec<LoweredInstr>,
    vst_start_idx: usize,
    src_written_in_steps: bool,
    out_post: &mut Vec<LoweredInstr>,
    fwd_meta: &mut Vec<Option<(i32, bool)>>,
) -> usize {
    if !is_straight_line_post(out_post) || out_post.is_empty() {
        return 0;
    }
    let ConstOpKind::Load {
        buf: src_buf,
        disp: src_disp,
    } = st.nodes[st.root]
    else {
        return 0;
    };
    let tail_vec = &instrs[vst_start_idx..];
    struct Cand {
        rel: usize,
        disp: i32,
        w: usize,
        vreg: PhysReg,
        m_and: [u8; 32],
        m_or: [u8; 32],
        used: bool,
    }
    let mut cands: Vec<Cand> = Vec::new();
    for (rel, ins) in tail_vec[..step0_cnt.min(tail_vec.len())].iter().enumerate() {
        if let LoweredOp::Store {
            buf,
            idx: None,
            disp,
            src,
            elem_ty,
            vec_lanes,
        } = ins.op
        {
            let w = usize::from(elem_ty.bytes()) * usize::from(vec_lanes);
            if buf == st.dst_buf
                && src.class == RegClass::Vec
                && matches!(w, 16 | 32)
                && vec_reg_safe_before_store(tail_vec, rel, src)
            {
                cands.push(Cand {
                    rel,
                    disp,
                    w,
                    vreg: src,
                    m_and: [0xFF; 32],
                    m_or: [0x00; 32],
                    used: false,
                });
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    for i in 0..cands.len() {
        for j in (i + 1)..cands.len() {
            let (a0, a1) = (
                i64::from(cands[i].disp),
                i64::from(cands[i].disp) + cands[i].w as i64,
            );
            let (b0, b1) = (
                i64::from(cands[j].disp),
                i64::from(cands[j].disp) + cands[j].w as i64,
            );
            if a0 < b1 && b0 < a1 {
                return 0;
            }
        }
    }
    let find_cand = |d: i32| -> Option<(usize, usize)> {
        cands.iter().enumerate().find_map(|(ci, c)| {
            (d >= c.disp && i64::from(d) < i64::from(c.disp) + c.w as i64)
                .then(|| (ci, (d - c.disp) as usize))
        })
    };
    let is_dirty = |dirty: &[(i64, i64)], d: i32| -> bool {
        let s = i64::from(d);
        dirty.iter().any(|&(ds, de)| s < de && s + 1 > ds)
    };
    let gpr_idx = |r: PhysReg| -> Option<usize> {
        (r.class == RegClass::Gpr && usize::from(r.index) < 16).then(|| usize::from(r.index))
    };

    let mut reg_expr: [Option<BytePatchExpr>; 16] = [None; 16];
    let mut dirty: Vec<(i64, i64)> = Vec::new();
    let mut dst_reads: Vec<(usize, i64, i64)> = Vec::new();
    let mut patches: Vec<(usize, i32, usize, usize, BytePatchExpr)> = Vec::new();
    let mut src_written_post = false;

    for (idx, ins) in out_post.iter().enumerate() {
        match &ins.op {
            LoweredOp::Load {
                dst,
                buf,
                idx: None,
                disp,
                elem_ty,
                vec_lanes: 1,
            } if gpr_idx(*dst).is_some() => {
                let d_idx = gpr_idx(*dst).expect("checked");
                let u8_lane = matches!(elem_ty, ElemTy::U8 | ElemTy::I8);
                let od = if !u8_lane {
                    None
                } else if let Some((o, true)) = fwd_meta[idx] {
                    Some(o)
                } else if *buf == st.dst_buf {
                    Some(*disp)
                } else if *buf == src_buf && !src_written_in_steps && !src_written_post {
                    Some(st.dst_disp + (*disp - src_disp))
                } else {
                    None
                };
                if *buf == st.dst_buf && !fwd_meta[idx].is_some_and(|(_, f)| f) {
                    let s = i64::from(*disp);
                    dst_reads.push((idx, s, s + i64::from(elem_ty.bytes())));
                }
                reg_expr[d_idx] = od
                    .filter(|&o| !is_dirty(&dirty, o) && find_cand(o).is_some())
                    .map(|o| BytePatchExpr {
                        disp: o,
                        and_mask: None,
                        or_mask: None,
                        deps: [idx, 0, 0, 0],
                        dep_len: 1,
                    });
            }
            LoweredOp::Load {
                dst,
                buf,
                idx: lidx,
                disp,
                elem_ty,
                vec_lanes,
            } => {
                if *buf == st.dst_buf {
                    if lidx.is_some() {
                        return 0;
                    }
                    let s = i64::from(*disp);
                    dst_reads.push((
                        idx,
                        s,
                        s + i64::from(elem_ty.bytes()) * i64::from(*vec_lanes),
                    ));
                }
                if let Some(di) = gpr_idx(*dst) {
                    reg_expr[di] = None;
                }
            }
            LoweredOp::Mov {
                dst,
                src: MachineOperand::Reg(s),
            }
            | LoweredOp::Cast {
                dst,
                src: s,
                to: ElemTy::U8,
                ..
            } if gpr_idx(*dst).is_some() && gpr_idx(*s).is_some() => {
                let mut next = reg_expr[gpr_idx(*s).expect("checked")];
                if let Some(ref mut e) = next
                    && !e.push_dep(idx)
                {
                    next = None;
                }
                reg_expr[gpr_idx(*dst).expect("checked")] = next;
            }
            LoweredOp::Alu {
                kind: kind @ (AluKind::And | AluKind::Or),
                dst,
                lhs,
                rhs: MachineOperand::Imm(c),
                ..
            } if gpr_idx(*dst).is_some() && gpr_idx(*lhs).is_some() => {
                let b = (*c & 0xFF) as u8;
                let mut next = reg_expr[gpr_idx(*lhs).expect("checked")];
                if let Some(ref mut e) = next {
                    let ok = if *kind == AluKind::And {
                        e.or_mask.is_none()
                            && e.and_mask.is_none()
                            && (b == 0xFF || {
                                e.and_mask = Some(b);
                                true
                            })
                    } else {
                        e.or_mask.is_none()
                            && (b == 0x00 || {
                                e.or_mask = Some(b);
                                true
                            })
                    };
                    if !ok || !e.push_dep(idx) {
                        next = None;
                    }
                }
                reg_expr[gpr_idx(*dst).expect("checked")] = next;
            }
            LoweredOp::Store {
                buf,
                idx: sidx,
                disp,
                src,
                elem_ty,
                vec_lanes: 1,
            } => {
                if *buf == st.dst_buf {
                    if sidx.is_some() {
                        break;
                    }
                    let ok = matches!(elem_ty, ElemTy::U8 | ElemTy::I8)
                        && !is_dirty(&dirty, *disp)
                        && gpr_idx(*src).is_some_and(|si| {
                            reg_expr[si].is_some_and(|e| {
                                e.disp == *disp && (e.and_mask.is_some() || e.or_mask.is_some())
                            })
                        })
                        && find_cand(*disp).is_some();
                    if ok {
                        let e = reg_expr[gpr_idx(*src).expect("checked")].expect("checked");
                        let (ci, rel) = find_cand(*disp).expect("checked");
                        patches.push((idx, *disp, ci, rel, e));
                        dirty.push((i64::from(*disp), i64::from(*disp) + 1));
                    } else {
                        let (s, e) = (
                            i64::from(*disp),
                            i64::from(*disp) + i64::from(elem_ty.bytes()),
                        );
                        dirty.push((s, e));
                        for slot in &mut reg_expr {
                            if slot
                                .is_some_and(|ex| i64::from(ex.disp) >= s && i64::from(ex.disp) < e)
                            {
                                *slot = None;
                            }
                        }
                    }
                } else if *buf == src_buf {
                    src_written_post = true;
                    for slot in &mut reg_expr {
                        if let Some(ex) = *slot
                            && !fwd_meta[ex.deps[0]].is_some_and(|(_, f)| f)
                        {
                            *slot = None;
                        }
                    }
                }
            }
            LoweredOp::Ret { .. } => break,
            _ => {
                if let Some(di) = instr_def_reg(&ins.op).and_then(gpr_idx) {
                    reg_expr[di] = None;
                }
            }
        }
    }
    if patches.is_empty() {
        return 0;
    }

    let mut dep_all = vec![false; out_post.len()];
    for &(_, _, _, _, e) in &patches {
        for &di in &e.deps[..usize::from(e.dep_len)] {
            dep_all[di] = true;
        }
    }
    let mut cand_deps = vec![false; out_post.len()];
    let mut del = vec![false; out_post.len()];
    for &(s_idx, d, ci, rel, e) in &patches {
        if dst_reads
            .iter()
            .any(|&(ri, rs, re)| !dep_all[ri] && i64::from(d) >= rs && i64::from(d) < re)
        {
            continue;
        }
        if let Some(a) = e.and_mask {
            cands[ci].m_and[rel] = a;
        }
        if let Some(o) = e.or_mask {
            cands[ci].m_or[rel] = o;
        }
        cands[ci].used = true;
        del[s_idx] = true;
        for &di in &e.deps[..usize::from(e.dep_len)] {
            cand_deps[di] = true;
        }
    }
    if !cands.iter().any(|c| c.used) {
        return 0;
    }

    let mut live_gprs = 0u32;
    for i in (0..out_post.len()).rev() {
        if del[i] {
            continue;
        }
        let def = instr_def_reg(&out_post[i].op);
        if cand_deps[i]
            && let Some(d) = def
            && (live_gprs & gpr_bit_mask(d)) == 0
        {
            del[i] = true;
            continue;
        }
        if let Some(d) = def {
            live_gprs &= !gpr_bit_mask(d);
        }
        let mut tmp = out_post[i].op.clone();
        visit_post_op_gpr_reads_mut(&mut tmp, |r| live_gprs |= gpr_bit_mask(*r));
    }
    if dst_reads.iter().any(|&(ri, _, _)| !del[ri]) {
        return 0;
    }

    let mut pos = 0usize;
    out_post.retain(|_| {
        let keep = !del[pos];
        pos += 1;
        keep
    });
    let mut fpos = 0usize;
    fwd_meta.retain(|_| {
        let keep = !del[fpos];
        fpos += 1;
        keep
    });
    let mut added = 0usize;
    for c in cands.iter().rev() {
        if !c.used {
            continue;
        }
        let ins_at = vst_start_idx + c.rel;
        for (active, kind, mask) in [
            (
                c.m_or[..c.w].iter().any(|&b| b != 0x00),
                AluKind::Or,
                c.m_or,
            ),
            (
                c.m_and[..c.w].iter().any(|&b| b != 0xFF),
                AluKind::And,
                c.m_and,
            ),
        ] {
            if active {
                instrs.insert(
                    ins_at,
                    LoweredInstr::from_op(
                        LoweredOp::SimdConstMask {
                            kind,
                            dst: c.vreg,
                            lhs: c.vreg,
                            mask,
                            lanes: c.w as u8,
                        },
                        SelectedClass::VecU8x32,
                        None,
                    ),
                );
                added += 1;
            }
        }
    }
    added
}
