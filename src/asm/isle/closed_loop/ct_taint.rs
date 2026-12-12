//! CFG-flow-sensitive constant-time taint non-interference analysis.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ir::{AluKind, MachineOperand, PhysReg, RegClass};

use super::super::patterns::{LoweredFunction, LoweredOp, UnaryKind};

#[derive(Clone, PartialEq, Eq, Default)]
struct TaintState {
    gpr: u64,
    vec: u64,
    bufs: u64,
    slots: u64,
    extra_regs: BTreeSet<(RegClass, u8)>,
    extra_bufs: BTreeSet<u8>,
    extra_slots: BTreeSet<u16>,
}

impl TaintState {
    fn from_mask(buf_count: usize, scalar_regs: &[PhysReg], secret_mask: u64) -> Self {
        let mut st = Self::default();
        let total = buf_count.saturating_add(scalar_regs.len());
        let all_secret = total < 64 && (secret_mask >> total) != 0;
        for b in 0..buf_count {
            if all_secret || (b < 64 && ((secret_mask >> b) & 1) != 0) {
                st.taint_buf(b as u8);
            }
        }
        for (j, &pr) in scalar_regs.iter().enumerate() {
            let bit = buf_count.saturating_add(j);
            if all_secret || (bit < 64 && ((secret_mask >> bit) & 1) != 0) {
                st.set_reg(pr, true);
            }
        }
        st
    }

    fn is_reg(&self, r: PhysReg) -> bool {
        if r.index < 64 {
            let mask = match r.class {
                RegClass::Gpr => self.gpr,
                RegClass::Vec => self.vec,
            };
            ((mask >> r.index) & 1) != 0
        } else {
            self.extra_regs.contains(&(r.class, r.index))
        }
    }

    fn set_reg(&mut self, r: PhysReg, tainted: bool) {
        if r.index < 64 {
            let bit = 1u64 << r.index;
            let mask = match r.class {
                RegClass::Gpr => &mut self.gpr,
                RegClass::Vec => &mut self.vec,
            };
            if tainted {
                *mask |= bit;
            } else {
                *mask &= !bit;
            }
        } else if tainted {
            self.extra_regs.insert((r.class, r.index));
        } else {
            self.extra_regs.remove(&(r.class, r.index));
        }
    }

    fn is_buf(&self, buf: u8) -> bool {
        if buf < 64 {
            ((self.bufs >> buf) & 1) != 0
        } else {
            self.extra_bufs.contains(&buf)
        }
    }

    fn taint_buf(&mut self, buf: u8) {
        if buf < 64 {
            self.bufs |= 1u64 << buf;
        } else {
            self.extra_bufs.insert(buf);
        }
    }

    fn is_slot(&self, slot: u16) -> bool {
        if slot < 64 {
            ((self.slots >> slot) & 1) != 0
        } else {
            self.extra_slots.contains(&slot)
        }
    }

    fn set_slot(&mut self, slot: u16, tainted: bool) {
        if slot < 64 {
            let bit = 1u64 << slot;
            if tainted {
                self.slots |= bit;
            } else {
                self.slots &= !bit;
            }
        } else if tainted {
            self.extra_slots.insert(slot);
        } else {
            self.extra_slots.remove(&slot);
        }
    }

    fn join_from(&mut self, other: &Self) -> bool {
        let old = (
            self.gpr,
            self.vec,
            self.bufs,
            self.slots,
            self.extra_regs.len(),
            self.extra_bufs.len(),
            self.extra_slots.len(),
        );
        self.gpr |= other.gpr;
        self.vec |= other.vec;
        self.bufs |= other.bufs;
        self.slots |= other.slots;
        self.extra_regs.extend(other.extra_regs.iter().copied());
        self.extra_bufs.extend(other.extra_bufs.iter().copied());
        self.extra_slots.extend(other.extra_slots.iter().copied());
        let new = (
            self.gpr,
            self.vec,
            self.bufs,
            self.slots,
            self.extra_regs.len(),
            self.extra_bufs.len(),
            self.extra_slots.len(),
        );
        new != old
    }

    fn eval_operand(&self, op: MachineOperand) -> Option<bool> {
        match op {
            MachineOperand::Reg(r) => Some(self.is_reg(r)),
            MachineOperand::Imm(_) => Some(false),
            MachineOperand::StackSlot(s) => Some(self.is_slot(s)),
            MachineOperand::Mem { buf, index, .. } => {
                if index.is_some_and(|idx_r| self.is_reg(idx_r)) {
                    None
                } else {
                    Some(self.is_buf(buf))
                }
            }
        }
    }
}

/// Checks CFG-flow-sensitive constant-time non-interference over `lf` for `secret_mask`.
///
/// Bit layout: `0..lf.buf_count` map to secret buffers (`SliceLen` stays public),
/// `lf.buf_count..lf.buf_count + lf.scalar_param_regs.len()` map to secret scalar
/// parameters, and any higher bit set conservatively taints all inputs.
#[must_use]
pub fn check_ct_taint_non_interference(lf: &LoweredFunction, secret_mask: u64) -> bool {
    if secret_mask == 0 || lf.blocks.is_empty() {
        return true;
    }
    let n = lf.blocks.len();
    let id_to_idx: BTreeMap<usize, usize> = lf
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut in_states: Vec<Option<TaintState>> = vec![None; n];
    in_states[0] = Some(TaintState::from_mask(
        lf.buf_count,
        &lf.scalar_param_regs,
        secret_mask,
    ));
    let mut worklist = VecDeque::from([0usize]);
    let mut in_queue = vec![false; n];
    in_queue[0] = true;

    let enqueue = |tgt: usize,
                   st: &TaintState,
                   states: &mut [Option<TaintState>],
                   wl: &mut VecDeque<usize>,
                   iq: &mut [bool]| {
        let changed = match &mut states[tgt] {
            Some(existing) => existing.join_from(st),
            slot @ None => {
                *slot = Some(st.clone());
                true
            }
        };
        if changed && !iq[tgt] {
            iq[tgt] = true;
            wl.push_back(tgt);
        }
    };

    while let Some(bi) = worklist.pop_front() {
        in_queue[bi] = false;
        let Some(mut st) = in_states[bi].clone() else {
            continue;
        };
        let mut terminated = false;
        for instr in &lf.blocks[bi].instrs {
            match &instr.op {
                LoweredOp::Mov { dst, src } => {
                    let Some(t) = st.eval_operand(*src) else {
                        return false;
                    };
                    st.set_reg(*dst, t);
                }
                LoweredOp::Load { dst, buf, idx, .. }
                | LoweredOp::LoadExtend { dst, buf, idx, .. } => {
                    if idx.is_some_and(|r| st.is_reg(r)) {
                        return false;
                    }
                    let t = st.is_buf(*buf);
                    st.set_reg(*dst, t);
                }
                LoweredOp::Store { buf, idx, src, .. } => {
                    if idx.is_some_and(|r| st.is_reg(r)) {
                        return false;
                    }
                    if st.is_reg(*src) {
                        st.taint_buf(*buf);
                    }
                }
                LoweredOp::StorePack {
                    buf, idx, lhs, rhs, ..
                } => {
                    if idx.is_some_and(|r| st.is_reg(r)) {
                        return false;
                    }
                    if st.is_reg(*lhs) || rhs.is_some_and(|r| st.is_reg(r)) {
                        st.taint_buf(*buf);
                    }
                }
                LoweredOp::Prefetch { idx, .. } => {
                    if idx.is_some_and(|r| st.is_reg(r)) {
                        return false;
                    }
                }
                LoweredOp::SliceLen { dst, .. } => st.set_reg(*dst, false),
                LoweredOp::Alu {
                    kind,
                    dst,
                    lhs,
                    rhs,
                    ..
                } => {
                    let Some(rt) = st.eval_operand(*rhs) else {
                        return false;
                    };
                    let t = st.is_reg(*lhs) || rt;
                    if matches!(kind, AluKind::Div | AluKind::Rem | AluKind::FDiv) && t {
                        return false;
                    }
                    st.set_reg(*dst, t);
                }
                LoweredOp::Unary { op, dst, src, .. } => {
                    let t = st.is_reg(*src);
                    if matches!(op, UnaryKind::FSqrt) && t {
                        return false;
                    }
                    st.set_reg(*dst, t);
                }
                LoweredOp::Cmp { dst, lhs, rhs, .. } => {
                    let Some(rt) = st.eval_operand(*rhs) else {
                        return false;
                    };
                    let t = st.is_reg(*lhs) || rt;
                    st.set_reg(*dst, t);
                }
                LoweredOp::Select {
                    dst,
                    cond,
                    t_val,
                    f_val,
                    ..
                } => {
                    let t = st.is_reg(*cond) || st.is_reg(*t_val) || st.is_reg(*f_val);
                    st.set_reg(*dst, t);
                }
                LoweredOp::Cast { dst, src, .. }
                | LoweredOp::BarrettDiv { dst, src, .. }
                | LoweredOp::MersenneRem { dst, src, .. }
                | LoweredOp::BranchlessLsbXor { dst, src, .. } => {
                    let t = st.is_reg(*src);
                    st.set_reg(*dst, t);
                }
                LoweredOp::Fma { dst, a, b, c } => {
                    let t = st.is_reg(*a) || st.is_reg(*b) || st.is_reg(*c);
                    st.set_reg(*dst, t);
                }
                LoweredOp::Broadcast { dst, src, .. } => {
                    let Some(t) = st.eval_operand(*src) else {
                        return false;
                    };
                    st.set_reg(*dst, t);
                }
                LoweredOp::Shuffle { dst, lhs, rhs, .. } => {
                    let t = st.is_reg(*lhs) || st.is_reg(*rhs);
                    st.set_reg(*dst, t);
                }
                LoweredOp::SimdConstMask { dst, lhs, .. } => {
                    let t = st.is_reg(*lhs);
                    st.set_reg(*dst, t);
                }
                LoweredOp::SimdHReduceSum {
                    dst,
                    src,
                    tmp,
                    tmp2,
                    ..
                } => {
                    let t = st.is_reg(*src);
                    st.set_reg(*tmp, t);
                    st.set_reg(*tmp2, t);
                    st.set_reg(*dst, t);
                }
                LoweredOp::SimdMulI64Lo32 { dst, lhs, rhs, .. } => {
                    let Some(rt) = st.eval_operand(*rhs) else {
                        return false;
                    };
                    let t = st.is_reg(*lhs) || rt;
                    st.set_reg(*dst, t);
                }
                LoweredOp::SpillStore { slot, src, .. } => {
                    let t = st.is_reg(*src);
                    st.set_slot(*slot, t);
                }
                LoweredOp::SpillLoad { dst, slot, .. } => {
                    let t = st.is_slot(*slot);
                    st.set_reg(*dst, t);
                }
                LoweredOp::HostBarrier { args, dst, .. } => {
                    let t = args.iter().any(|&r| st.is_reg(r));
                    if let Some(d) = *dst {
                        st.set_reg(d, t);
                    }
                }
                LoweredOp::TrapIf { lhs, rhs, .. } => {
                    let Some(rt) = st.eval_operand(*rhs) else {
                        return false;
                    };
                    if st.is_reg(*lhs) || rt {
                        return false;
                    }
                }
                LoweredOp::BranchIf {
                    cond, target_block, ..
                } => {
                    if st.is_reg(*cond) {
                        return false;
                    }
                    if let Some(&ti) = id_to_idx.get(target_block) {
                        enqueue(ti, &st, &mut in_states, &mut worklist, &mut in_queue);
                    }
                }
                LoweredOp::CmpBranch {
                    lhs,
                    rhs,
                    target_block,
                    ..
                } => {
                    let Some(rt) = st.eval_operand(*rhs) else {
                        return false;
                    };
                    if st.is_reg(*lhs) || rt {
                        return false;
                    }
                    if let Some(&ti) = id_to_idx.get(target_block) {
                        enqueue(ti, &st, &mut in_states, &mut worklist, &mut in_queue);
                    }
                }
                LoweredOp::Jump { target_block } => {
                    if let Some(&ti) = id_to_idx.get(target_block) {
                        enqueue(ti, &st, &mut in_states, &mut worklist, &mut in_queue);
                    }
                    terminated = true;
                    break;
                }
                LoweredOp::Ret { .. } => {
                    terminated = true;
                    break;
                }
                LoweredOp::VZeroUpper => {}
            }
        }
        if !terminated && bi + 1 < n {
            enqueue(bi + 1, &st, &mut in_states, &mut worklist, &mut in_queue);
        }
    }
    true
}
