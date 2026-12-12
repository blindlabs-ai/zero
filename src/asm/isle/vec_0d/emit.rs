//! Clean dispatch from unified `VecPlan` to TCB-verified AVX2/EVEX/SIMD emitters
//! (`Ablation(New == Old)` parity + Seam A straight-line `const_unroll`).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::asm::target::TargetCpu;
use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, LoopSelectorId, MachineOp, MachineOperand,
    NodeId, Op, PhysReg, RegClass, RegMap, SafetyWitness,
};
use crate::monoid::const_eval_i64;

use super::super::patterns::{LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, UnaryKind};
use super::const_unroll::emit_const_unroll;
use super::types::VecPlan;

/// Normalizes `Cast { val: Ushr(x, c), to }` -> `Ushr(Cast { val: x, to, signed: false }, c)`
/// when `x` is an unsigned narrower integer (`U8|U16|U32`) and `0 <= c < x.bits()`,
/// unlocking widening SIMD reductions without changing semantics.
fn normalize_shift_before_cast(func: &Function) -> Option<Function> {
    let mut rewrites: Vec<(usize, NodeId, NodeId, ElemTy, NodeId)> = Vec::new();
    for (reg_idx, reg) in func.regions.iter().enumerate() {
        for (pos, &nid) in reg.nodes.iter().enumerate() {
            if let Op::Cast { val, to, .. } = func.nodes[nid].op
                && to.is_int()
                && let Op::Ushr(x, sh_amt) = func.nodes[val].op
            {
                let x_ty = func.nodes[x].ty;
                if matches!(x_ty, ElemTy::U8 | ElemTy::U16 | ElemTy::U32)
                    && to.bytes() > x_ty.bytes()
                    && let Some(c) = const_eval_i64(func, sh_amt)
                    && (0..i64::from(x_ty.bits())).contains(&c)
                {
                    rewrites.push((reg_idx, nid, x, to, sh_amt));
                    let _ = pos;
                }
            }
        }
    }
    if rewrites.is_empty() {
        return None;
    }
    let mut out = func.clone();
    for (reg_idx, cast_nid, x, to, sh_amt) in rewrites {
        let new_cast_id = out.push_node(
            reg_idx,
            to,
            Op::Cast {
                val: x,
                to,
                signed: false,
            },
        );
        out.regions[reg_idx].nodes.pop();
        out.nodes[cast_nid].op = Op::Ushr(new_cast_id, sh_amt);
        if let Some(pos) = out.regions[reg_idx]
            .nodes
            .iter()
            .position(|&id| id == cast_nid)
        {
            out.regions[reg_idx].nodes.insert(pos, new_cast_id);
        } else {
            out.regions[reg_idx].nodes.push(new_cast_id);
        }
    }
    Some(out)
}

pub(super) fn instr_def_reg(op: &LoweredOp) -> Option<PhysReg> {
    match op {
        LoweredOp::Mov { dst, .. }
        | LoweredOp::Load { dst, .. }
        | LoweredOp::LoadExtend { dst, .. }
        | LoweredOp::SliceLen { dst, .. }
        | LoweredOp::Alu { dst, .. }
        | LoweredOp::Unary { dst, .. }
        | LoweredOp::Cmp { dst, .. }
        | LoweredOp::Select { dst, .. }
        | LoweredOp::Cast { dst, .. }
        | LoweredOp::Fma { dst, .. }
        | LoweredOp::Broadcast { dst, .. }
        | LoweredOp::Shuffle { dst, .. } => Some(*dst),
        _ => None,
    }
}

fn instr_reads_vec(op: &LoweredOp, r: PhysReg) -> bool {
    let mut read = false;
    let mut tmp = op.clone();
    if let LoweredOp::Cmp {
        kind: CmpKind::Eq,
        lhs,
        rhs: MachineOperand::Reg(rr),
        ..
    } = &tmp
        && lhs == rr
    {
        return false;
    }
    super::super::simd::visit_lowered_op_vecs_mut(&mut tmp, |vr, is_def| {
        if !is_def && *vr == r {
            read = true;
        }
    });
    read
}

fn vec_uses_before_redef(instrs: &[LoweredInstr], def_idx: usize, reg: PhysReg) -> usize {
    let mut uses = 0usize;
    for ins in &instrs[def_idx + 1..] {
        if instr_reads_vec(&ins.op, reg) {
            uses += 1;
        }
        if instr_def_reg(&ins.op) == Some(reg) {
            break;
        }
    }
    uses
}

fn lane_mask_u64(bits: u8) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn sign_ext_lane(val: u64, bits: u8) -> i64 {
    match bits {
        8 => i64::from((val as u8) as i8),
        16 => i64::from((val as u16) as i16),
        32 => i64::from((val as u32) as i32),
        _ => val as i64,
    }
}

/// Straight-line `0D` peepholes for `UnrolledLane`:
/// 1) breaks `vpcmpeqd dst, x, x` false dependencies when `dst` is already defined;
/// 2) lowers `shl x, 1` to `add x, x` (`vpaddd` shorter encoding);
/// 3) unfolds `(x << a) >> b` (`0 < a < b < bits`) to `(x >> (b - a)) & mask`;
/// 4) folds synthesized constant masks into `AluKind::And(_, Imm(c))` (`vpand [rip+disp32]`);
/// 5) folds `Load(buf, disp=0, U32/I32, lanes=8) -> And(0xFFFF) -> Or(shl 16)` to `vpblendw [base], 0x55`;
/// 6) rewrites bounded `[0, 2^30]` `i32` `Cmp(Gt/Lt)` feeding `vblendvps` to `vpsubd`;
/// 7) eliminates dead pure vector definitions.
fn vec_cmp_feeds_sign_blend_only(instrs: &[LoweredInstr], start: usize, reg: PhysReg) -> bool {
    let mut uses = 0usize;
    for (idx, ins) in instrs.iter().enumerate().skip(start + 1) {
        if instr_reads_vec(&ins.op, reg) {
            uses += 1;
            match ins.op {
                LoweredOp::Select {
                    cond,
                    t_val,
                    f_val,
                    cond_is_mask: true,
                    ..
                } if cond == reg && t_val != reg && f_val != reg => {}
                LoweredOp::Alu {
                    kind: AluKind::And | AluKind::Or | AluKind::Xor,
                    dst,
                    lhs,
                    rhs: MachineOperand::Reg(r),
                    ..
                } if (lhs == reg || r == reg)
                    && dst.class == RegClass::Vec
                    && vec_cmp_feeds_sign_blend_only(instrs, idx, dst) => {}
                _ => return false,
            }
        }
        if instr_def_reg(&ins.op) == Some(reg) {
            break;
        }
    }
    uses > 0
}

fn optimize_unrolled_lane_0d(func: &Function, lf: &mut LoweredFunction) {
    if lf.has_theta || lf.blocks.len() != 1 {
        return;
    }
    let instrs = &mut lf.blocks[0].instrs;
    let mut defined_vecs: BTreeSet<PhysReg> = BTreeSet::new();
    for ins in instrs.iter_mut() {
        match &mut ins.op {
            LoweredOp::Cmp {
                kind: CmpKind::Eq,
                dst,
                lhs,
                rhs: MachineOperand::Reg(rhs),
                ..
            } if *lhs == *rhs && *dst != *lhs && defined_vecs.contains(dst) => {
                *lhs = *dst;
                *rhs = *dst;
                ins.witness_op = MachineOp::Cmp {
                    kind: CmpKind::Eq,
                    dst: *dst,
                    lhs: *dst,
                    rhs: MachineOperand::Reg(*dst),
                };
            }
            LoweredOp::Alu {
                kind: kind @ AluKind::Shl,
                dst,
                lhs,
                rhs: rhs @ MachineOperand::Imm(1),
                elem_ty,
            } if dst.class == RegClass::Vec && elem_ty.bits() >= 16 => {
                let (d, l, et) = (*dst, *lhs, *elem_ty);
                *kind = AluKind::Add;
                *rhs = MachineOperand::Reg(l);
                ins.witness_op = MachineOp::Alu {
                    kind: AluKind::Add,
                    dst: d,
                    lhs: l,
                    rhs: MachineOperand::Reg(l),
                    width_bits: et.bits(),
                };
            }
            _ => {}
        }
        if let Some(d) = instr_def_reg(&ins.op)
            && d.class == RegClass::Vec
        {
            defined_vecs.insert(d);
        }
    }

    for i1 in 0..instrs.len() {
        let LoweredOp::Alu {
            kind: AluKind::Shl,
            dst: t,
            lhs: vx,
            rhs: MachineOperand::Imm(a),
            elem_ty,
        } = instrs[i1].op
        else {
            continue;
        };
        let bits = elem_ty.bits();
        if t.class != RegClass::Vec || bits < 16 || a <= 0 || a >= i64::from(bits) {
            continue;
        }
        if vec_uses_before_redef(instrs, i1, t) != 1 {
            continue;
        }
        let mut found_i2 = None;
        for (j, ins) in instrs.iter().enumerate().skip(i1 + 1) {
            if instr_reads_vec(&ins.op, t) {
                found_i2 = Some(j);
                break;
            }
            if instr_def_reg(&ins.op) == Some(t) {
                break;
            }
        }
        let Some(i2) = found_i2 else {
            continue;
        };
        let LoweredOp::Alu {
            kind: AluKind::Ushr,
            dst: d,
            lhs: t2,
            rhs: MachineOperand::Imm(b),
            elem_ty: et2,
        } = instrs[i2].op
        else {
            continue;
        };
        if t2 != t || et2 != elem_ty || b <= a || b >= i64::from(bits) {
            continue;
        }
        let s = b - a;
        let w = (bits as i64) - b;
        let mask = sign_ext_lane((1u64 << (w as u32)) - 1, bits);
        let cls1 = instrs[i1].class;
        instrs[i1] = LoweredInstr::new(
            LoweredOp::Alu {
                kind: AluKind::Ushr,
                dst: t,
                lhs: vx,
                rhs: MachineOperand::Imm(s),
                elem_ty,
            },
            cls1,
            None,
            MachineOp::Alu {
                kind: AluKind::Ushr,
                dst: t,
                lhs: vx,
                rhs: MachineOperand::Imm(s),
                width_bits: bits,
            },
        );
        let sn2 = instrs[i2].source_node;
        let cls2 = instrs[i2].class;
        instrs[i2] = LoweredInstr::new(
            LoweredOp::Alu {
                kind: AluKind::And,
                dst: d,
                lhs: t,
                rhs: MachineOperand::Imm(mask),
                elem_ty,
            },
            cls2,
            sn2,
            MachineOp::Alu {
                kind: AluKind::And,
                dst: d,
                lhs: t,
                rhs: MachineOperand::Imm(mask),
                width_bits: bits,
            },
        );
    }

    let mut const_vecs: BTreeMap<PhysReg, (u64, u8)> = BTreeMap::new();
    for ins in instrs.iter_mut() {
        match &mut ins.op {
            LoweredOp::Broadcast {
                dst,
                src: MachineOperand::Imm(c),
                elem_ty,
                ..
            } if dst.class == RegClass::Vec => {
                let bits = elem_ty.bits();
                const_vecs.insert(*dst, ((*c as u64) & lane_mask_u64(bits), bits));
            }
            LoweredOp::Cmp {
                kind: CmpKind::Eq,
                dst,
                lhs,
                rhs: MachineOperand::Reg(r),
                elem_ty,
                ..
            } if dst.class == RegClass::Vec && lhs == r => {
                let bits = elem_ty.bits();
                const_vecs.insert(*dst, (lane_mask_u64(bits), bits));
            }
            LoweredOp::Alu {
                kind,
                dst,
                lhs,
                rhs,
                elem_ty,
            } if dst.class == RegClass::Vec => {
                let bits = elem_ty.bits();
                let lm = lane_mask_u64(bits);
                if *kind == AluKind::And && bits >= 16 {
                    if let MachineOperand::Reg(r) = *rhs
                        && let Some(&(cv, cb)) = const_vecs.get(&r)
                        && cb == bits
                        && cv != 0
                        && cv != lm
                    {
                        let imm = sign_ext_lane(cv, bits);
                        *rhs = MachineOperand::Imm(imm);
                        ins.witness_op = MachineOp::Alu {
                            kind: AluKind::And,
                            dst: *dst,
                            lhs: *lhs,
                            rhs: MachineOperand::Imm(imm),
                            width_bits: bits,
                        };
                    } else if let MachineOperand::Reg(r) = *rhs
                        && let Some(&(cv, cb)) = const_vecs.get(lhs)
                        && !const_vecs.contains_key(&r)
                        && cb == bits
                        && cv != 0
                        && cv != lm
                    {
                        let imm = sign_ext_lane(cv, bits);
                        *lhs = r;
                        *rhs = MachineOperand::Imm(imm);
                        ins.witness_op = MachineOp::Alu {
                            kind: AluKind::And,
                            dst: *dst,
                            lhs: r,
                            rhs: MachineOperand::Imm(imm),
                            width_bits: bits,
                        };
                    }
                }
                let new_val = match (*kind, *rhs) {
                    (AluKind::Ushr, MachineOperand::Imm(sh)) => {
                        const_vecs.get(lhs).and_then(|&(v, cb)| {
                            (cb == bits && sh >= 0 && sh < i64::from(bits))
                                .then_some(((v & lm) >> (sh as u32)) & lm)
                        })
                    }
                    (AluKind::Shl, MachineOperand::Imm(sh)) => {
                        const_vecs.get(lhs).and_then(|&(v, cb)| {
                            (cb == bits && sh >= 0 && sh < i64::from(bits))
                                .then_some((v << (sh as u32)) & lm)
                        })
                    }
                    (
                        AluKind::Add | AluKind::Sub | AluKind::And | AluKind::Or | AluKind::Xor,
                        MachineOperand::Reg(r),
                    ) => const_vecs.get(lhs).zip(const_vecs.get(&r)).and_then(
                        |(&(a, ab), &(b, bb))| {
                            if ab != bits || bb != bits {
                                return None;
                            }
                            let res = match *kind {
                                AluKind::Add => a.wrapping_add(b),
                                AluKind::Sub => a.wrapping_sub(b),
                                AluKind::And => a & b,
                                AluKind::Or => a | b,
                                AluKind::Xor => a ^ b,
                                _ => unreachable!(),
                            };
                            Some(res & lm)
                        },
                    ),
                    _ => None,
                };
                if let Some(nv) = new_val {
                    const_vecs.insert(*dst, (nv, bits));
                } else {
                    const_vecs.remove(dst);
                }
            }
            other => {
                if let Some(d) = instr_def_reg(other)
                    && d.class == RegClass::Vec
                {
                    const_vecs.remove(&d);
                }
            }
        }
    }

    if lf.primary_class == SelectedClass::VecI32x8 {
        for i_or in 0..instrs.len() {
            let LoweredOp::Alu {
                kind: AluKind::Or,
                dst: d_or,
                lhs: l_or,
                rhs: MachineOperand::Reg(r_or),
                ..
            } = instrs[i_or].op
            else {
                continue;
            };
            if d_or.class != RegClass::Vec {
                continue;
            }
            for (cand_shl, cand_and) in [(l_or, r_or), (r_or, l_or)] {
                let Some(i_and) = (0..i_or)
                    .rev()
                    .find(|&j| instr_def_reg(&instrs[j].op) == Some(cand_and))
                else {
                    continue;
                };
                let LoweredOp::Alu {
                    kind: AluKind::And,
                    lhs: cand_load,
                    rhs: MachineOperand::Imm(imm_and),
                    ..
                } = instrs[i_and].op
                else {
                    continue;
                };
                if (imm_and as u32) != 0xFFFF || vec_uses_before_redef(instrs, i_and, cand_and) != 1
                {
                    continue;
                }
                let Some(i_load) = (0..i_and)
                    .rev()
                    .find(|&j| instr_def_reg(&instrs[j].op) == Some(cand_load))
                else {
                    continue;
                };
                let LoweredOp::Load {
                    buf,
                    idx: None,
                    disp: 0,
                    elem_ty,
                    vec_lanes: 8,
                    ..
                } = instrs[i_load].op
                else {
                    continue;
                };
                if !matches!(elem_ty, ElemTy::U32 | ElemTy::I32)
                    || vec_uses_before_redef(instrs, i_load, cand_load) != 1
                {
                    continue;
                }
                let has_alias_store = instrs[i_load..i_or].iter().any(|ins| {
                    matches!(
                        ins.op,
                        LoweredOp::Store { buf: sb, .. } | LoweredOp::StorePack { buf: sb, .. }
                            if sb == buf
                    )
                });
                if has_alias_store {
                    continue;
                }
                let Some(&buf_gpr) = lf.reg_map.buf_regs.get(&buf) else {
                    continue;
                };
                if buf_gpr.class != RegClass::Gpr {
                    continue;
                }
                let Some(i_shl) = (0..i_or)
                    .rev()
                    .find(|&j| instr_def_reg(&instrs[j].op) == Some(cand_shl))
                else {
                    continue;
                };
                let LoweredOp::Alu {
                    kind: AluKind::Shl,
                    rhs: MachineOperand::Imm(16),
                    ..
                } = instrs[i_shl].op
                else {
                    continue;
                };
                let mut mask = [0u8; 32];
                mask[0] = 0x55;
                mask[1] = 0x0E;
                instrs[i_or] = LoweredInstr::new(
                    LoweredOp::Shuffle {
                        dst: d_or,
                        lhs: cand_shl,
                        rhs: buf_gpr,
                        mask,
                        lanes: 0x55,
                    },
                    SelectedClass::VecI32x8,
                    None,
                    MachineOp::SimdShuffle {
                        dst: d_or,
                        lhs: cand_shl,
                        rhs: buf_gpr,
                        lanes: 0x55,
                    },
                );
                break;
            }
        }
    }

    if lf.primary_class == SelectedClass::VecI32x8 {
        let mut bounds: [Option<(i128, i128)>; 32] = [None; 32];
        let mut rewrites: Vec<(usize, PhysReg, PhysReg, PhysReg)> = Vec::new();
        let safe_i32 = 1i128 << 30;
        let in_safe = |b: Option<(i128, i128)>| b.is_some_and(|(lo, hi)| lo >= 0 && hi <= safe_i32);
        let vec_idx = |r: PhysReg| {
            (r.class == RegClass::Vec)
                .then_some(usize::from(r.index))
                .filter(|&i| i < 32)
        };
        for (idx, ins) in instrs.iter().enumerate() {
            let next_b = match ins.op {
                LoweredOp::Load {
                    dst, buf, elem_ty, ..
                } if dst.class == RegClass::Vec && elem_ty == ElemTy::I32 => func
                    .bufs
                    .get(usize::from(buf))
                    .filter(|b| {
                        !b.domain.is_empty() && b.domain.lo >= -safe_i32 && b.domain.hi <= safe_i32
                    })
                    .map(|b| (b.domain.lo, b.domain.hi)),
                LoweredOp::Broadcast {
                    dst,
                    src: MachineOperand::Imm(c),
                    ..
                } if dst.class == RegClass::Vec => {
                    let v = i128::from(c as i32);
                    (v >= -safe_i32 && v <= safe_i32).then_some((v, v))
                }
                LoweredOp::Alu {
                    kind: AluKind::Add | AluKind::Sub,
                    dst,
                    lhs,
                    rhs: MachineOperand::Reg(r),
                    elem_ty: ElemTy::I32,
                } if dst.class == RegClass::Vec => vec_idx(lhs)
                    .and_then(|li| bounds[li])
                    .zip(vec_idx(r).and_then(|ri| bounds[ri]))
                    .and_then(|((l0, l1), (r0, r1))| {
                        let (lo, hi) = if matches!(
                            ins.op,
                            LoweredOp::Alu {
                                kind: AluKind::Add,
                                ..
                            }
                        ) {
                            (l0 + r0, l1 + r1)
                        } else {
                            (l0 - r1, l1 - r0)
                        };
                        (lo >= -safe_i32 && hi <= safe_i32).then_some((lo, hi))
                    }),
                LoweredOp::Unary {
                    op: UnaryKind::Abs,
                    dst,
                    src,
                    elem_ty: ElemTy::I32,
                } if dst.class == RegClass::Vec => vec_idx(src)
                    .and_then(|si| bounds[si])
                    .filter(|&(lo, hi)| lo >= -safe_i32 && hi <= safe_i32)
                    .map(|(lo, hi)| (0, (-lo).max(hi))),
                LoweredOp::Select {
                    dst, t_val, f_val, ..
                } if dst.class == RegClass::Vec => vec_idx(t_val)
                    .and_then(|ti| bounds[ti])
                    .zip(vec_idx(f_val).and_then(|fi| bounds[fi]))
                    .map(|((t0, t1), (f0, f1))| (t0.min(f0), t1.max(f1))),
                LoweredOp::Cmp {
                    kind: kind @ (CmpKind::Gt | CmpKind::Lt),
                    dst,
                    lhs,
                    rhs: MachineOperand::Reg(r),
                    elem_ty: ElemTy::I32,
                    ..
                } if dst.class == RegClass::Vec => {
                    let bl = vec_idx(lhs).and_then(|li| bounds[li]);
                    let br = vec_idx(r).and_then(|ri| bounds[ri]);
                    if in_safe(bl) && in_safe(br) && vec_cmp_feeds_sign_blend_only(instrs, idx, dst)
                    {
                        let (sub_l, sub_r) = if kind == CmpKind::Gt {
                            (r, lhs)
                        } else {
                            (lhs, r)
                        };
                        rewrites.push((idx, dst, sub_l, sub_r));
                    }
                    None
                }
                _ => None,
            };
            if let Some(d) = instr_def_reg(&ins.op).and_then(vec_idx) {
                bounds[d] = next_b;
            }
        }
        for (idx, dst, sub_l, sub_r) in rewrites {
            let cls = instrs[idx].class;
            let sn = instrs[idx].source_node;
            instrs[idx] = LoweredInstr::new(
                LoweredOp::Alu {
                    kind: AluKind::Sub,
                    dst,
                    lhs: sub_l,
                    rhs: MachineOperand::Reg(sub_r),
                    elem_ty: ElemTy::I32,
                },
                cls,
                sn,
                MachineOp::Alu {
                    kind: AluKind::Sub,
                    dst,
                    lhs: sub_l,
                    rhs: MachineOperand::Reg(sub_r),
                    width_bits: 32,
                },
            );
        }
    }

    let mut live: BTreeSet<PhysReg> = BTreeSet::new();
    let mut keep = vec![true; instrs.len()];
    for (idx, ins) in instrs.iter().enumerate().rev() {
        let side_effect = matches!(
            ins.op,
            LoweredOp::Store { .. }
                | LoweredOp::StorePack { .. }
                | LoweredOp::Prefetch { .. }
                | LoweredOp::TrapIf { .. }
                | LoweredOp::BranchIf { .. }
                | LoweredOp::CmpBranch { .. }
                | LoweredOp::Jump { .. }
                | LoweredOp::Ret { .. }
                | LoweredOp::SpillStore { .. }
                | LoweredOp::HostBarrier { .. }
                | LoweredOp::VZeroUpper
                | LoweredOp::SimdHReduceSum { .. }
        );
        let vec_dst = instr_def_reg(&ins.op).filter(|d| d.class == RegClass::Vec);
        if !side_effect
            && let Some(d) = vec_dst
            && !live.contains(&d)
        {
            keep[idx] = false;
            continue;
        }
        if let Some(d) = vec_dst {
            live.remove(&d);
        }
        let is_self_eq = matches!(
            ins.op,
            LoweredOp::Cmp {
                kind: CmpKind::Eq,
                lhs,
                rhs: MachineOperand::Reg(r),
                ..
            } if lhs == r
        );
        if !is_self_eq {
            let mut tmp = ins.op.clone();
            super::super::simd::visit_lowered_op_vecs_mut(&mut tmp, |vr, is_def| {
                if !is_def {
                    live.insert(*vr);
                }
            });
        }
    }
    let mut pos = 0usize;
    instrs.retain(|_| {
        let k = keep[pos];
        pos += 1;
        k
    });
    sched_0d_post_recolor(instrs);
}

fn sched_0d_post_recolor(instrs: &mut Vec<LoweredInstr>) {
    let mut body_len = instrs.len();
    while body_len > 0
        && matches!(
            instrs[body_len - 1].op,
            LoweredOp::Ret { .. } | LoweredOp::VZeroUpper
        )
    {
        body_len -= 1;
    }
    if body_len <= 2 || body_len > 64 {
        return;
    }
    let (mut deps, mut lat, mut last_def, mut readers) =
        ([0u64; 64], [1u16; 64], [u8::MAX; 64], [0u64; 64]);
    let (mut mem_all, mut stores) = (0u64, 0u64);
    for (i, ins) in instrs[..body_len].iter().enumerate() {
        let is_zero_or_ones = matches!(
            &ins.op,
            LoweredOp::Cmp {
                kind: CmpKind::Eq,
                lhs,
                rhs: MachineOperand::Reg(r),
                ..
            } | LoweredOp::Alu {
                kind: AluKind::Xor,
                lhs,
                rhs: MachineOperand::Reg(r),
                ..
            } if lhs == r
        );
        lat[i] = match &ins.op {
            _ if is_zero_or_ones => 0,
            LoweredOp::Load { .. } | LoweredOp::LoadExtend { .. } => 4,
            LoweredOp::SimdConstMask { .. } => 5,
            LoweredOp::Shuffle { rhs, .. } if rhs.class == RegClass::Gpr => 5,
            LoweredOp::Alu {
                kind: AluKind::And,
                rhs: MachineOperand::Imm(c),
                ..
            } if *c != 0 && *c != -1 => 5,
            LoweredOp::Alu {
                kind: AluKind::Mul, ..
            } => 10,
            LoweredOp::Fma { .. } | LoweredOp::SimdMulI64Lo32 { .. } => 3,
            LoweredOp::Select { .. }
            | LoweredOp::Store { .. }
            | LoweredOp::StorePack { .. }
            | LoweredOp::Alu { .. }
            | LoweredOp::Cmp { .. }
            | LoweredOp::Unary { .. }
            | LoweredOp::Cast { .. }
            | LoweredOp::Shuffle { .. }
            | LoweredOp::Broadcast { .. }
            | LoweredOp::Mov { .. } => 1,
            _ => return,
        };
        if instr_def_reg(&ins.op).is_some_and(|r| r.class == RegClass::Gpr) {
            return;
        }
        let (mut tmp, mut def_idx, mut ok) = (ins.op.clone(), None::<usize>, true);
        super::super::simd::visit_lowered_op_vecs_mut(&mut tmp, |vr, is_def| {
            let idx = usize::from(vr.index);
            if idx >= 64 {
                ok = false;
                return;
            }
            if is_def {
                def_idx = Some(idx);
            } else if !is_zero_or_ones {
                if last_def[idx] != u8::MAX {
                    deps[i] |= 1u64 << last_def[idx];
                }
                readers[idx] |= 1u64 << i;
            }
        });
        if !ok {
            return;
        }
        if let Some(d) = def_idx {
            if last_def[d] != u8::MAX {
                deps[i] |= 1u64 << last_def[d];
            }
            deps[i] |= readers[d] & !(1u64 << i);
            last_def[d] = i as u8;
            readers[d] = 0;
        }
        if matches!(
            ins.op,
            LoweredOp::Store { .. } | LoweredOp::StorePack { .. }
        ) {
            deps[i] |= mem_all;
            stores |= 1u64 << i;
            mem_all |= 1u64 << i;
        } else if matches!(
            ins.op,
            LoweredOp::Load { .. } | LoweredOp::LoadExtend { .. }
        ) || matches!(&ins.op, LoweredOp::Shuffle { rhs, .. } if rhs.class == RegClass::Gpr)
        {
            deps[i] |= stores;
            mem_all |= 1u64 << i;
        }
    }
    let mut h = [0u16; 64];
    for i in (0..body_len).rev() {
        h[i] = lat[i]
            + (i + 1..body_len)
                .filter(|&j| (deps[j] >> i) & 1 != 0)
                .map(|j| h[j])
                .max()
                .unwrap_or(0);
    }
    let (mut done, mut order) = (0u64, Vec::with_capacity(instrs.len()));
    for _ in 0..body_len {
        let Some(u) = (0..body_len)
            .filter(|&i| (done >> i) & 1 == 0 && (deps[i] & !done) == 0)
            .max_by_key(|&i| {
                let tier = match &instrs[i].op {
                    LoweredOp::Load { .. } | LoweredOp::LoadExtend { .. } => 2u8,
                    LoweredOp::Shuffle { rhs, .. } if rhs.class == RegClass::Gpr => 2,
                    LoweredOp::Alu {
                        kind: AluKind::And,
                        rhs: MachineOperand::Imm(c),
                        ..
                    } if *c != 0 && *c != -1 => 2,
                    LoweredOp::Store { .. } | LoweredOp::StorePack { .. } => 1,
                    _ => 0,
                };
                let tie = match &instrs[i].op {
                    LoweredOp::Alu {
                        kind: AluKind::Ushr | AluKind::Shr,
                        ..
                    }
                    | LoweredOp::Cmp { .. } => 2u8,
                    LoweredOp::Select { .. } => 0,
                    _ => 1,
                };
                (tier, h[i], tie, usize::MAX - i)
            })
        else {
            return;
        };
        done |= 1u64 << u;
        order.push(u);
    }
    order.extend(body_len..instrs.len());
    let mut slots: Vec<Option<LoweredInstr>> =
        std::mem::take(instrs).into_iter().map(Some).collect();
    *instrs = order
        .into_iter()
        .map(|i| slots[i].take().unwrap())
        .collect();
}

/// Evaluates one `LoopSelectorId` through a pre-classified [`VecPlan`].
#[must_use]
pub fn emit_vec_plan_for_selector(
    plan: &VecPlan,
    id: LoopSelectorId,
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    cpu: TargetCpu,
) -> Option<LoweredFunction> {
    if !plan.supports_selector(id) {
        return None;
    }
    let norm_owned = if matches!(
        id,
        LoopSelectorId::MonoidAvx2 | LoopSelectorId::ThetaSimdLoop | LoopSelectorId::VecAlgebraAvx2
    ) {
        normalize_shift_before_cast(func)
    } else {
        None
    };
    let eff_func: Cow<'_, Function> = match norm_owned {
        Some(f) => Cow::Owned(f),
        None => Cow::Borrowed(func),
    };
    let fref = eff_func.as_ref();
    match id {
        LoopSelectorId::SgemmAvx512 => {
            if cpu.spec().evex_512 && profile == ArchProfile::X86_64Avx512 {
                super::super::sgemm_avx512::try_select_sgemm_avx512(fref, safety, map, cpu)
            } else {
                None
            }
        }
        LoopSelectorId::SgemmAvx2 => {
            super::super::sgemm_avx2::try_select_sgemm_avx2(fref, safety, map, profile)
        }
        LoopSelectorId::MonoidAvx2 => {
            super::super::monoid_avx2::try_select_monoid_avx2(fref, safety, map, profile)
        }
        LoopSelectorId::ThetaSimdLoop => {
            if !plan.delegate_const_copy
                && let Some(ref cu) = plan.const_unroll
                && let Some(lf) = emit_const_unroll(fref, map, profile, cu)
            {
                return Some(lf);
            }
            super::super::simd_loop::try_select_theta_simd_loop(fref, safety, map, profile)
        }
        LoopSelectorId::VecAlgebraAvx2 => {
            super::super::monoid_avx2::try_select_vec_algebra_avx2(fref, safety, map, profile)
        }
        LoopSelectorId::U8x32Batch => {
            super::super::u8x32_batch::try_select_u8x32_batch(fref, safety, map, profile)
        }
        LoopSelectorId::UnrolledLane => {
            let mut lf =
                super::super::simd::try_select_unrolled_lane(fref, safety, map, profile, cpu)?;
            optimize_unrolled_lane_0d(fref, &mut lf);
            Some(lf)
        }
    }
}

/// Collects all matching `(LoopSelectorId, LoweredFunction)` candidates for `order`
/// using the unified `VecPlan`, preserving exact selector deduplication and provenance.
#[must_use]
pub fn emit_vec_plan_candidates(
    plan: &VecPlan,
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    cpu: TargetCpu,
    order: &[LoopSelectorId],
) -> Vec<(LoopSelectorId, LoweredFunction)> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for &id in order {
        if !seen.insert(id) {
            continue;
        }
        if let Some(lf) = emit_vec_plan_for_selector(plan, id, func, safety, map, profile, cpu) {
            out.push((id, lf));
        }
    }
    out
}
