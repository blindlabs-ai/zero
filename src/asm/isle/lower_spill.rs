//! Cold-path stack-slot spill lowering and `Op::HostEffect` barrier helpers.

use std::collections::BTreeMap;

use crate::ir::{
    ArchProfile, CmpKind, DangerSignal, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg,
    RegClass, RegMap,
};

use super::lower::{GeneralLowerCtx, class_for_elem};
use super::patterns::{LoweredInstr, LoweredOp, SelectedClass, flip_cmp_kind};

impl<'a> GeneralLowerCtx<'a> {
    pub(super) fn is_spilled(&self, node: NodeId) -> bool {
        !matches!(self.func.nodes[node].op, Op::BufPtr(_))
            && self.map.stack_slots.contains_key(&node)
            && !self.map.assignments.contains_key(&node)
            && !self.project_vals.contains_key(&node)
            && !self.aliases.contains_key(&node)
    }

    pub(super) fn spill_slot(&self, node: NodeId) -> Option<u16> {
        self.is_spilled(node)
            .then(|| self.map.stack_slots.get(&node).copied())
            .flatten()
    }

    pub(super) fn reserved_abi_gpr_mask(
        func: &Function,
        profile: ArchProfile,
        map: &RegMap,
    ) -> u32 {
        let is_x86_sysv = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512);
        let has_host_effect = func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }));
        let has_alloc = func.nodes.iter().any(|n| matches!(n.op, Op::Alloc { .. }));
        let has_stack_args = is_x86_sysv && {
            let mut abi_args = 0usize;
            for buf in &func.bufs {
                abi_args += 1 + usize::from(buf.known_len().is_none() && buf.lanes == 0);
            }
            for &arg_id in &func.regions[func.root_region].arguments {
                if let Op::RegionArg { index, .. } = func.nodes[arg_id].op
                    && func.params.get(index).and_then(|p| p.buf).is_none()
                    && !func.nodes[arg_id].ty.is_mem_token()
                {
                    abi_args += 1;
                }
            }
            abi_args > 6
        };
        let mut mask = 0u32;
        if is_x86_sysv && (has_alloc || has_stack_args) {
            mask |= 1u32 << 9;
        }
        if is_x86_sysv && has_host_effect {
            mask |= 1u32 << 13;
        }
        let (immortal_bufs, _) = crate::opt::chordal_ra::classify_buf_len_liveness(func);
        for b in map.buf_regs.values().copied().chain(
            map.buf_len_regs
                .iter()
                .filter(|(id, _)| immortal_bufs.contains(id))
                .map(|(_, &r)| r),
        ) {
            if b.class == RegClass::Gpr && b.index < 32 {
                mask |= 1u32 << b.index;
            }
        }
        for &(_, _, h) in &map.hoisted_consts {
            if h.class == RegClass::Gpr && h.index < 32 {
                mask |= 1u32 << h.index;
            }
        }
        mask
    }

    pub(super) fn compute_spill_scratches(
        func: &Function,
        profile: ArchProfile,
        map: &RegMap,
        aliases: &BTreeMap<NodeId, PhysReg>,
    ) -> (Option<PhysReg>, Option<PhysReg>) {
        let reserved_mask = Self::reserved_abi_gpr_mask(func, profile, map);
        let max_gprs = profile.budget().max_gprs.min(32);
        let is_free = |r: PhysReg| -> bool {
            (reserved_mask & (1u32 << r.index)) == 0
                && !map.all_buf_regs().any(|a| a == r)
                && !map.assignments.values().any(|&a| a == r)
                && !aliases.values().any(|&a| a == r)
                && !map
                    .loop_back_edges
                    .values()
                    .any(|mvs| mvs.iter().any(|m| m.dst == r || m.src == r))
        };
        let pick_free = |exclude: Option<PhysReg>| -> Option<PhysReg> {
            let r9 = PhysReg::gpr(6);
            let candidates = || {
                std::iter::once(r9)
                    .chain((0..max_gprs).rev().map(|i| PhysReg::gpr(i as u8)))
                    .filter(|&c| exclude != Some(c) && is_free(c))
            };
            candidates()
                .find(|&c| !profile.is_callee_saved(c))
                .or_else(|| candidates().next())
        };
        let s0 = map
            .scratch_gpr
            .filter(|&r| is_free(r))
            .or_else(|| pick_free(None));
        let s1 = s0.and_then(|first| pick_free(Some(first)));
        (s0, s1)
    }

    #[inline]
    pub(super) fn spill_scratches(&self) -> (Option<PhysReg>, Option<PhysReg>) {
        self.cached_spill_scratches
    }

    #[inline]
    pub(super) fn spill_signal(&self) -> DangerSignal {
        let budget = self.profile.budget();
        DangerSignal::RegisterSpill {
            profile: self.profile,
            peak_gprs: budget.max_gprs + 1,
            max_gprs: budget.max_gprs,
            peak_vecs: 0,
            max_vecs: budget.max_vecs,
        }
    }

    pub(super) fn reg_of(&self, node: NodeId) -> Result<PhysReg, DangerSignal> {
        if let Op::BufPtr(buf) = self.func.nodes[node].op
            && let Some(&r) = self.map.buf_regs.get(&buf)
        {
            return Ok(r);
        }
        if let Op::SliceLen(buf) = self.func.nodes[node].op
            && !self.map.assignments.contains_key(&node)
            && !self.is_spilled(node)
            && let Some(&r) = self.map.buf_len_regs.get(&buf)
        {
            return Ok(r);
        }
        self.project_vals
            .get(&node)
            .or_else(|| self.aliases.get(&node))
            .or_else(|| self.map.assignments.get(&node))
            .copied()
            .ok_or_else(|| DangerSignal::TcbRefinementFailure {
                node,
                detail: "missing physical register in RegMap".to_owned(),
            })
    }

    pub(super) fn operand_of(&self, node: NodeId) -> Result<MachineOperand, DangerSignal> {
        if let Op::BufPtr(buf) = self.func.nodes[node].op
            && let Some(&r) = self.map.buf_regs.get(&buf)
        {
            return Ok(MachineOperand::Reg(r));
        }
        if let Some(slot) = self.spill_slot(node) {
            return Ok(MachineOperand::StackSlot(slot));
        }
        if let Some(&(_, _, reg)) = self.map.hoisted_consts.iter().find(|&&(h, _, _)| h == node) {
            return Ok(MachineOperand::Reg(reg));
        }
        if let Some(c) = self.const_vals.get(node).copied().flatten()
            && !self.map.assignments.contains_key(&node)
            && !self.aliases.contains_key(&node)
        {
            return Ok(MachineOperand::Imm(c));
        }
        match self.func.nodes[node].op {
            Op::ConstInt(c) => Ok(MachineOperand::Imm(self.func.nodes[node].ty.cast_i64(c))),
            Op::ConstF32(b) => Ok(MachineOperand::Imm(i64::from(b))),
            Op::SliceLen(buf) if !self.map.assignments.contains_key(&node) => {
                if let Some(len) = self.func.bufs.get(usize::from(buf)).and_then(|b| {
                    b.known_len()
                        .or((b.lanes > 0).then_some(usize::from(b.lanes)))
                }) {
                    return Ok(MachineOperand::Imm(len as i64));
                }
                Ok(MachineOperand::Reg(self.reg_of(node)?))
            }
            Op::Cast { val, to, .. } if !self.map.assignments.contains_key(&node) => {
                match self.operand_of(val)? {
                    MachineOperand::Imm(c) => Ok(MachineOperand::Imm(to.cast_i64(c))),
                    _ => Ok(MachineOperand::Reg(self.reg_of(node)?)),
                }
            }
            _ => Ok(MachineOperand::Reg(self.reg_of(node)?)),
        }
    }

    pub(super) fn emit_spill_load(
        &mut self,
        block: usize,
        dst: PhysReg,
        slot: u16,
        elem_ty: ElemTy,
        operand_nid: NodeId,
    ) {
        let op = LoweredOp::SpillLoad { dst, slot, elem_ty };
        self.blocks[block].emit(op, class_for_elem(elem_ty), Some(operand_nid));
    }

    pub(super) fn emit_spill_store(
        &mut self,
        block: usize,
        slot: u16,
        src: PhysReg,
        elem_ty: ElemTy,
        def_nid: NodeId,
    ) {
        let op = LoweredOp::SpillStore { slot, src, elem_ty };
        self.blocks[block].emit(op, class_for_elem(elem_ty), Some(def_nid));
    }

    pub(super) fn emit_dst(
        &mut self,
        block: usize,
        nid: NodeId,
        dst: PhysReg,
        spill: Option<u16>,
        ins: LoweredInstr,
    ) -> Result<(), DangerSignal> {
        self.push_ins(block, ins);
        if let Some(slot) = spill {
            self.emit_spill_store(block, slot, dst, self.func.nodes[nid].ty, nid);
        }
        Ok(())
    }

    pub(super) fn resolve_dst_and_spill(
        &self,
        nid: NodeId,
    ) -> Result<(PhysReg, Option<u16>), DangerSignal> {
        if let Some(slot) = self.spill_slot(nid) {
            let scratch = self
                .cached_spill_scratches
                .0
                .ok_or_else(|| self.spill_signal())?;
            return Ok((scratch, Some(slot)));
        }
        Ok((self.reg_of(nid)?, None))
    }

    pub(super) fn load_operand_with_scratch(
        &mut self,
        block: usize,
        node: NodeId,
        scratch: Option<PhysReg>,
    ) -> Result<PhysReg, DangerSignal> {
        if let Some(&(_, _, reg)) = self.map.hoisted_consts.iter().find(|&&(h, _, _)| h == node) {
            return Ok(reg);
        }
        match self.operand_of(node)? {
            MachineOperand::Reg(r) => Ok(r),
            MachineOperand::StackSlot(slot) => {
                let sc = scratch.ok_or_else(|| self.spill_signal())?;
                self.emit_spill_load(block, sc, slot, self.func.nodes[node].ty, node);
                Ok(sc)
            }
            MachineOperand::Imm(_) | MachineOperand::Mem { .. } => {
                let (dst, sn) = match self.reg_of(node) {
                    Ok(r) => (r, Some(node)),
                    Err(_) => (scratch.ok_or_else(|| self.spill_signal())?, None),
                };
                self.materialize_into(block, dst, node, self.func.nodes[node].ty, sn)?;
                Ok(dst)
            }
        }
    }

    pub(super) fn operand_reg_or_imm(
        &mut self,
        block: usize,
        node: NodeId,
        scratch: Option<PhysReg>,
    ) -> Result<MachineOperand, DangerSignal> {
        match self.operand_of(node)? {
            MachineOperand::StackSlot(slot) => {
                let sc = scratch.ok_or_else(|| self.spill_signal())?;
                self.emit_spill_load(block, sc, slot, self.func.nodes[node].ty, node);
                Ok(MachineOperand::Reg(sc))
            }
            other => Ok(other),
        }
    }

    pub(super) fn ensure_operand_reg(
        &mut self,
        block: usize,
        node: NodeId,
    ) -> Result<PhysReg, DangerSignal> {
        let (s0, _) = self.spill_scratches();
        self.load_operand_with_scratch(block, node, s0)
    }

    pub(super) fn materialize_into(
        &mut self,
        block: usize,
        dst: PhysReg,
        val_node: NodeId,
        ty: ElemTy,
        source_node: Option<NodeId>,
    ) -> Result<(), DangerSignal> {
        let src = self.operand_of(val_node)?;
        if src == MachineOperand::Reg(dst) {
            return Ok(());
        }
        if let MachineOperand::StackSlot(slot) = src {
            self.emit_spill_load(block, dst, slot, ty, val_node);
            return Ok(());
        }
        self.push_ins(
            block,
            LoweredInstr::mov(class_for_elem(ty), dst, src, source_node),
        );
        Ok(())
    }

    pub(super) fn normalize_cmp_branch_operands(
        &self,
        ck: CmpKind,
        a: NodeId,
        b: NodeId,
    ) -> Option<(CmpKind, PhysReg, MachineOperand)> {
        if self.is_spilled(a) || self.is_spilled(b) {
            return None;
        }
        let (eff_ck, lhs_reg, rhs_op) = match (self.operand_of(a).ok()?, self.operand_of(b).ok()?) {
            (MachineOperand::Imm(_), MachineOperand::Imm(_))
            | (MachineOperand::Mem { .. } | MachineOperand::StackSlot(_), _)
            | (_, MachineOperand::Mem { .. } | MachineOperand::StackSlot(_)) => return None,
            (op_a @ MachineOperand::Imm(_), MachineOperand::Reg(rb)) => {
                (flip_cmp_kind(ck), rb, op_a)
            }
            (MachineOperand::Reg(ra), op_b) => (ck, ra, op_b),
        };
        if lhs_reg.class != RegClass::Gpr
            || matches!(rhs_op, MachineOperand::Reg(rr) if rr.class != RegClass::Gpr)
        {
            return None;
        }
        Some((eff_ck, lhs_reg, rhs_op))
    }

    pub(super) fn lower_host_effect(
        &mut self,
        block: usize,
        nid: NodeId,
        op_tag: u16,
        args: &[NodeId],
    ) -> Result<(), DangerSignal> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum HostNonRegKey {
            Node(NodeId),
            Imm(SelectedClass, i64),
        }

        let (s0, s1) = self.spill_scratches();
        let scratches = [s0, s1];
        let mut arg_regs = Vec::with_capacity(args.len());
        let mut loaded_non_reg: Vec<(HostNonRegKey, PhysReg)> = Vec::new();
        let mut used = 0usize;
        for &arg_id in args {
            let ty = self.func.nodes[arg_id].ty;
            let op = self.operand_of(arg_id)?;
            let (key, slot_opt) = match op {
                MachineOperand::Reg(r) => {
                    arg_regs.push(r);
                    continue;
                }
                MachineOperand::Imm(c) => (HostNonRegKey::Imm(class_for_elem(ty), c), None),
                MachineOperand::StackSlot(slot) => (HostNonRegKey::Node(arg_id), Some(slot)),
                MachineOperand::Mem { .. } => (HostNonRegKey::Node(arg_id), None),
            };
            if let Some(&(_, r)) = loaded_non_reg.iter().find(|&&(k, _)| k == key) {
                arg_regs.push(r);
                continue;
            }
            let sc = scratches
                .get(used)
                .copied()
                .flatten()
                .ok_or_else(|| self.spill_signal())?;
            if let Some(slot) = slot_opt {
                self.emit_spill_load(block, sc, slot, ty, arg_id);
            } else {
                self.materialize_into(block, sc, arg_id, ty, None)?;
            }
            loaded_non_reg.push((key, sc));
            used += 1;
            arg_regs.push(sc);
        }
        let node_ty = self.func.nodes[nid].ty;
        let (dst, spill) = if node_ty.is_mem_token() {
            (None, None)
        } else {
            let (d, sp) = self.resolve_dst_and_spill(nid)?;
            (Some(d), sp)
        };
        let op = LoweredOp::HostBarrier {
            op_tag,
            args: arg_regs,
            dst,
        };
        self.blocks[block].emit(op, SelectedClass::Scalar64, Some(nid));
        if let (Some(slot), Some(src)) = (spill, dst) {
            self.emit_spill_store(block, slot, src, node_ty, nid);
        }
        Ok(())
    }
}
