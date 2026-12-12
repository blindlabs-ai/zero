//! Comparison and conditional-select lowering.

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, CmpKind, DangerSignal, ElemTy, MachineOperand, NodeId, Op, PhysReg, RegClass, RegionId,
};

use super::super::super::patterns::{
    LoweredInstr, LoweredOp, SelectedClass, flip_cmp_kind, node_domain,
};
use super::super::types::{CmpBrSpec, FusedBoolBranch, GeneralLowerCtx};

impl<'a> GeneralLowerCtx<'a> {
    pub(in super::super::super) fn match_fused_bool_branch(
        &mut self,
        region_id: RegionId,
        region_nodes: &[NodeId],
        node_pos: &BTreeMap<NodeId, usize>,
        pred: NodeId,
        end_idx: usize,
        extra_ok: impl Fn(&Self, &CmpBrSpec) -> bool,
    ) -> Option<FusedBoolBranch> {
        if self.func.nodes[pred].region != region_id
            || self.use_counts[pred] != 1
            || self.fused_cmps.contains(&pred)
        {
            return None;
        }
        match self.func.nodes[pred].op {
            Op::Cmp(ck, a, b) => {
                let c_idx = *node_pos.get(&pred)?;
                if c_idx >= end_idx {
                    return None;
                }
                let spec = self.normalize_cmp_branch_operands(ck, a, b)?;
                if self.cmp_operands_unclobbered_in(
                    &region_nodes[c_idx + 1..end_idx],
                    spec.1,
                    spec.2,
                ) && extra_ok(self, &spec)
                {
                    self.fused_cmps.insert(pred);
                    Some(FusedBoolBranch::Single(spec))
                } else {
                    None
                }
            }
            Op::BitAnd(c1, c2) if c1 != c2 => {
                let skip = [c1, c2, pred];
                if self.func.nodes[c1].region != region_id
                    || self.func.nodes[c2].region != region_id
                    || self.use_counts[c1] != 1
                    || self.use_counts[c2] != 1
                    || self.fused_cmps.contains(&c1)
                    || self.fused_cmps.contains(&c2)
                {
                    return None;
                }
                let Op::Cmp(k1, a1, b1) = self.func.nodes[c1].op else {
                    return None;
                };
                let Op::Cmp(k2, a2, b2) = self.func.nodes[c2].op else {
                    return None;
                };
                let p1 = *node_pos.get(&c1)?;
                let p2 = *node_pos.get(&c2)?;
                let p_and = *node_pos.get(&pred)?;
                if p1 >= end_idx || p2 >= end_idx || p_and >= end_idx {
                    return None;
                }
                let sp1 = self.normalize_cmp_branch_operands(k1, a1, b1)?;
                let sp2 = self.normalize_cmp_branch_operands(k2, a2, b2)?;
                if self.cmp_operands_unclobbered_except(
                    &region_nodes[p1 + 1..end_idx],
                    sp1.1,
                    sp1.2,
                    &skip,
                ) && self.cmp_operands_unclobbered_except(
                    &region_nodes[p2 + 1..end_idx],
                    sp2.1,
                    sp2.2,
                    &skip,
                ) && extra_ok(self, &sp1)
                    && extra_ok(self, &sp2)
                {
                    self.fused_cmps.extend(skip);
                    Some(if sp1 == sp2 {
                        FusedBoolBranch::Single(sp1)
                    } else {
                        FusedBoolBranch::Dual(sp1, sp2)
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(super) fn collect_fused_gamma_and_select_cmps(
        &mut self,
        region_id: RegionId,
        region_nodes: &[NodeId],
    ) -> (
        BTreeMap<NodeId, FusedBoolBranch>,
        BTreeMap<NodeId, (PhysReg, FusedBoolBranch)>,
    ) {
        let node_pos: BTreeMap<NodeId, usize> = region_nodes
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();
        let mut gamma_fused = BTreeMap::new();
        let mut select_fused = BTreeMap::new();
        for (idx, &nid) in region_nodes.iter().enumerate() {
            match self.func.nodes[nid].op {
                Op::Gamma { pred, .. } => {
                    if let Some(br) = self.match_fused_bool_branch(
                        region_id,
                        region_nodes,
                        &node_pos,
                        pred,
                        idx,
                        |_, _| true,
                    ) {
                        gamma_fused.insert(nid, br);
                    }
                }
                Op::Select { cond, t_val, f_val }
                    if !self.is_spilled(nid) && self.operand_of(cond).is_ok() =>
                {
                    let Ok(dst) = self.reg_of(nid) else {
                        continue;
                    };
                    let (Ok(op_t), Ok(op_f)) = (self.operand_of(t_val), self.operand_of(f_val))
                    else {
                        continue;
                    };
                    let want_fuse = matches!(self.func.nodes[cond].op, Op::BitAnd(..))
                        || (matches!(self.func.nodes[cond].op, Op::Cmp(..))
                            && (op_t == MachineOperand::Reg(dst)
                                || op_f == MachineOperand::Reg(dst)));
                    if want_fuse
                        && let Some(br) = self.match_fused_bool_branch(
                            region_id,
                            region_nodes,
                            &node_pos,
                            cond,
                            idx,
                            |_, _| true,
                        )
                    {
                        select_fused.insert(nid, (dst, br));
                    }
                }
                _ => {}
            }
        }
        (gamma_fused, select_fused)
    }

    pub(super) fn lower_cmp(
        &mut self,
        cur_block: usize,
        nid: NodeId,
        ck: CmpKind,
        a: NodeId,
        b: NodeId,
        class: SelectedClass,
    ) -> Result<(), DangerSignal> {
        if self.fused_cmps.contains(&nid) {
            return Ok(());
        }
        let (s0, s1) = self.spill_scratches();
        let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
        let (kind, ca, cb) = if matches!(self.operand_of(a)?, MachineOperand::Imm(_))
            && !matches!(self.operand_of(b)?, MachineOperand::Imm(_))
        {
            (flip_cmp_kind(ck), b, a)
        } else {
            (ck, a, b)
        };
        let lhs = self.load_operand_with_scratch(cur_block, ca, s0)?;
        let rhs = if ca == cb && self.is_spilled(ca) {
            MachineOperand::Reg(lhs)
        } else {
            self.operand_reg_or_imm(cur_block, cb, s1)?
        };
        let op = LoweredOp::Cmp {
            kind,
            dst,
            lhs,
            rhs,
            elem_ty: self.func.nodes[ca].ty,
            mask_only: false,
        };
        self.emit_dst(
            cur_block,
            nid,
            dst,
            spill,
            LoweredInstr::from_op(op, class, Some(nid)),
        )
    }

    pub(super) fn lower_select(
        &mut self,
        cur_block: usize,
        region_id: RegionId,
        nid: NodeId,
        cond: NodeId,
        t_val: NodeId,
        f_val: NodeId,
        class: SelectedClass,
        fused: Option<(PhysReg, FusedBoolBranch)>,
    ) -> Result<usize, DangerSignal> {
        if let Some((dst, branch)) = fused {
            return self
                .lower_select_fused_branch(cur_block, region_id, nid, dst, t_val, f_val, branch);
        }
        let elem_ty = self.func.nodes[nid].ty;
        let (s0, s1) = self.spill_scratches();
        let (dst, spill) = self.resolve_dst_and_spill_in_block(cur_block, nid, 0)?;
        if let MachineOperand::Imm(c) = self.operand_of(cond)? {
            let chosen = if c != 0 { t_val } else { f_val };
            self.materialize_into(cur_block, dst, chosen, elem_ty, Some(nid))?;
            if let Some(slot) = spill {
                self.emit_spill_store(cur_block, slot, dst, elem_ty, nid);
            }
            return Ok(cur_block);
        }
        let cond_dom = node_domain(self.func, self.safety, region_id, cond);
        let cond_is_bool = matches!(self.func.nodes[cond].op, Op::Cmp(..))
            || (!cond_dom.is_empty() && cond_dom.lo >= 0 && cond_dom.hi <= 1);
        let (op_t, op_f) = (self.operand_of(t_val)?, self.operand_of(f_val)?);
        if op_t == op_f && op_t == MachineOperand::Reg(dst) && spill.is_none() {
            return Ok(cur_block);
        }
        if dst.class == RegClass::Gpr
            && cond_is_bool
            && op_t == MachineOperand::Imm(1)
            && op_f == MachineOperand::Imm(0)
        {
            let vc = self.load_operand_with_scratch(cur_block, cond, s0)?;
            let ins = LoweredInstr::mov(class, dst, MachineOperand::Reg(vc), Some(nid));
            self.emit_dst(cur_block, nid, dst, spill, ins)?;
            return Ok(cur_block);
        }
        if dst.class == RegClass::Gpr
            && cond_is_bool
            && op_t == MachineOperand::Imm(0)
            && op_f == MachineOperand::Imm(1)
        {
            let vc = self.load_operand_with_scratch(cur_block, cond, s0)?;
            let ins = LoweredInstr::alu(
                class,
                AluKind::Xor,
                dst,
                vc,
                MachineOperand::Imm(1),
                elem_ty,
                elem_ty.bits().max(32),
                Some(nid),
            );
            self.emit_dst(cur_block, nid, dst, spill, ins)?;
            return Ok(cur_block);
        }
        let cond_is_strict_bool = self.func.nodes[cond].ty == ElemTy::Bool || cond_is_bool;
        if dst.class == RegClass::Gpr
            && spill.is_none()
            && !self.is_spilled(cond)
            && cond_is_strict_bool
            && let MachineOperand::Reg(rc) = self.operand_of(cond)?
            && rc != dst
        {
            let bits = elem_ty.bits().max(32);
            if let (MachineOperand::Imm(ct), MachineOperand::Imm(cf)) = (op_t, op_f)
                && i32::try_from(ct ^ cf).is_ok()
                && i32::try_from(ct).is_ok()
            {
                self.push_ins(
                    cur_block,
                    LoweredInstr::mov(class, dst, MachineOperand::Reg(rc), None),
                );
                self.push_ins(
                    cur_block,
                    LoweredInstr::alu(
                        class,
                        AluKind::Sub,
                        dst,
                        dst,
                        MachineOperand::Imm(1),
                        elem_ty,
                        bits,
                        None,
                    ),
                );
                self.push_ins(
                    cur_block,
                    LoweredInstr::alu(
                        class,
                        AluKind::And,
                        dst,
                        dst,
                        MachineOperand::Imm(ct ^ cf),
                        elem_ty,
                        bits,
                        None,
                    ),
                );
                let ins = LoweredInstr::alu(
                    class,
                    AluKind::Xor,
                    dst,
                    dst,
                    MachineOperand::Imm(ct),
                    elem_ty,
                    bits,
                    Some(nid),
                );
                self.emit_dst(cur_block, nid, dst, spill, ins)?;
                return Ok(cur_block);
            }
            if op_t == MachineOperand::Imm(0)
                && let MachineOperand::Reg(rf) = op_f
                && rf != dst
            {
                self.push_ins(
                    cur_block,
                    LoweredInstr::mov(class, dst, MachineOperand::Reg(rc), None),
                );
                self.push_ins(
                    cur_block,
                    LoweredInstr::alu(
                        class,
                        AluKind::Sub,
                        dst,
                        dst,
                        MachineOperand::Imm(1),
                        elem_ty,
                        bits,
                        None,
                    ),
                );
                let ins = LoweredInstr::alu(
                    class,
                    AluKind::And,
                    dst,
                    dst,
                    MachineOperand::Reg(rf),
                    elem_ty,
                    bits,
                    Some(nid),
                );
                self.emit_dst(cur_block, nid, dst, spill, ins)?;
                return Ok(cur_block);
            }
        }
        if spill.is_none()
            && let MachineOperand::Reg(rc) = self.operand_of(cond)?
            && ((s0.is_none()
                && (!matches!(op_t, MachineOperand::Reg(_))
                    || (!matches!(op_f, MachineOperand::Reg(_))
                        && (op_t == MachineOperand::Reg(dst) || rc == dst))))
                || (dst.class == RegClass::Vec
                    && (!matches!(op_t, MachineOperand::Reg(r) if r.class == RegClass::Vec)
                        || !matches!(op_f, MachineOperand::Reg(r) if r.class == RegClass::Vec))))
        {
            return self.lower_select_branch(cur_block, region_id, nid, rc, dst);
        }
        let cond_spilled = self.is_spilled(cond);
        let cond = self.load_operand_with_scratch(cur_block, cond, s0)?;
        let vt =
            self.load_operand_with_scratch(cur_block, t_val, if cond_spilled { s1 } else { s0 })?;
        let f_scratch = if Some(vt) != s1 && Some(cond) != s1 {
            s1
        } else if Some(vt) != s0 && Some(cond) != s0 {
            s0
        } else {
            None
        };
        let vf = if t_val == f_val && self.is_spilled(t_val) {
            vt
        } else if f_scratch.is_none()
            && !matches!(self.operand_of(f_val)?, MachineOperand::Reg(_))
            && vt != dst
            && cond != dst
            && spill.is_none()
        {
            self.materialize_into(cur_block, dst, f_val, elem_ty, None)?;
            dst
        } else {
            self.load_operand_with_scratch(cur_block, f_val, f_scratch)?
        };
        if dst.class == RegClass::Vec && (vt.class != RegClass::Vec || vf.class != RegClass::Vec) {
            return Err(self.spill_signal());
        }
        let op = LoweredOp::Select {
            dst,
            cond,
            t_val: vt,
            f_val: vf,
            elem_ty,
            cond_is_mask: false,
        };
        self.emit_dst(
            cur_block,
            nid,
            dst,
            spill,
            LoweredInstr::from_op(op, class, Some(nid)),
        )?;
        Ok(cur_block)
    }

    fn lower_select_branch(
        &mut self,
        cur_block: usize,
        region_id: RegionId,
        nid: NodeId,
        rc: PhysReg,
        dst: PhysReg,
    ) -> Result<usize, DangerSignal> {
        self.flush_stack_restores(cur_block);
        let elem_ty = self.func.nodes[nid].ty;
        let Op::Select { t_val, f_val, .. } = self.func.nodes[nid].op else {
            return Err(self.spill_signal());
        };
        let (op_t, op_f) = (self.operand_of(t_val)?, self.operand_of(f_val)?);
        let sn = Some(nid);
        if op_f == MachineOperand::Reg(dst) {
            let then_blk = self.new_block(region_id, false, false);
            let join_blk = self.new_block(region_id, false, false);
            self.push_ins(cur_block, LoweredInstr::br_if(rc, true, join_blk, sn));
            self.push_ins(cur_block, LoweredInstr::jmp(then_blk, sn));
            self.materialize_into(then_blk, dst, t_val, elem_ty, sn)?;
            self.push_ins(then_blk, LoweredInstr::jmp(join_blk, sn));
            return Ok(join_blk);
        }
        if op_t == MachineOperand::Reg(dst) {
            let else_blk = self.new_block(region_id, false, false);
            let join_blk = self.new_block(region_id, false, false);
            self.push_ins(cur_block, LoweredInstr::br_if(rc, false, join_blk, sn));
            self.push_ins(cur_block, LoweredInstr::jmp(else_blk, sn));
            self.materialize_into(else_blk, dst, f_val, elem_ty, sn)?;
            self.push_ins(else_blk, LoweredInstr::jmp(join_blk, sn));
            return Ok(join_blk);
        }
        let then_blk = self.new_block(region_id, false, false);
        let else_blk = self.new_block(region_id, false, false);
        let join_blk = self.new_block(region_id, false, false);
        self.push_ins(cur_block, LoweredInstr::br_if(rc, true, else_blk, sn));
        self.push_ins(cur_block, LoweredInstr::jmp(then_blk, sn));
        self.materialize_into(then_blk, dst, t_val, elem_ty, sn)?;
        self.push_ins(then_blk, LoweredInstr::jmp(join_blk, sn));
        self.materialize_into(else_blk, dst, f_val, elem_ty, sn)?;
        self.push_ins(else_blk, LoweredInstr::jmp(join_blk, sn));
        Ok(join_blk)
    }

    fn lower_select_fused_branch(
        &mut self,
        cur_block: usize,
        region_id: RegionId,
        nid: NodeId,
        dst: PhysReg,
        t_val: NodeId,
        f_val: NodeId,
        branch: FusedBoolBranch,
    ) -> Result<usize, DangerSignal> {
        self.flush_stack_restores(cur_block);
        let elem_ty = self.func.nodes[nid].ty;
        let (op_t, op_f) = (self.operand_of(t_val)?, self.operand_of(f_val)?);
        let sn = Some(nid);
        let emit_false_guard =
            |ctx: &mut Self, br: FusedBoolBranch, false_target: usize, true_target: usize| match br
            {
                FusedBoolBranch::Single((ck, lhs, rhs)) => {
                    ctx.push_ins(
                        cur_block,
                        LoweredInstr::cbr(ck, lhs, rhs, true, false_target, sn),
                    );
                    ctx.push_ins(cur_block, LoweredInstr::jmp(true_target, sn));
                }
                FusedBoolBranch::Dual((k1, l1, r1), (k2, l2, r2)) => {
                    let mid = ctx.new_block(region_id, false, false);
                    ctx.push_ins(
                        cur_block,
                        LoweredInstr::cbr(k1, l1, r1, true, false_target, sn),
                    );
                    ctx.push_ins(cur_block, LoweredInstr::jmp(mid, sn));
                    ctx.push_ins(mid, LoweredInstr::cbr(k2, l2, r2, true, false_target, sn));
                    ctx.push_ins(mid, LoweredInstr::jmp(true_target, sn));
                }
            };
        if op_f == MachineOperand::Reg(dst) {
            let then_blk = self.new_block(region_id, false, false);
            emit_false_guard(self, branch, usize::MAX, then_blk);
            self.materialize_into(then_blk, dst, t_val, elem_ty, sn)?;
            let join_blk = self.new_block(region_id, false, false);
            self.push_ins(then_blk, LoweredInstr::jmp(join_blk, sn));
            for blk in &mut self.blocks[cur_block..join_blk] {
                for ins in &mut blk.instrs {
                    if let LoweredOp::CmpBranch {
                        kind,
                        lhs,
                        rhs,
                        invert,
                        target_block,
                    } = ins.op
                        && target_block == usize::MAX
                    {
                        *ins = LoweredInstr::cbr(kind, lhs, rhs, invert, join_blk, ins.source_node);
                    }
                }
            }
            return Ok(join_blk);
        }
        let then_blk = if op_t == MachineOperand::Reg(dst) {
            None
        } else {
            Some(self.new_block(region_id, false, false))
        };
        let else_target = match branch {
            FusedBoolBranch::Single((ck, lhs, rhs)) => {
                let else_blk = self.new_block(region_id, false, false);
                let t_dst = then_blk.unwrap_or(else_blk);
                self.push_ins(
                    cur_block,
                    LoweredInstr::cbr(ck, lhs, rhs, true, else_blk, sn),
                );
                self.push_ins(cur_block, LoweredInstr::jmp(t_dst, sn));
                else_blk
            }
            FusedBoolBranch::Dual((k1, l1, r1), (k2, l2, r2)) => {
                let mid = self.new_block(region_id, false, false);
                let else_blk = self.new_block(region_id, false, false);
                let t_dst = then_blk.unwrap_or(else_blk);
                self.push_ins(cur_block, LoweredInstr::cbr(k1, l1, r1, true, else_blk, sn));
                self.push_ins(cur_block, LoweredInstr::jmp(mid, sn));
                self.push_ins(mid, LoweredInstr::cbr(k2, l2, r2, true, else_blk, sn));
                self.push_ins(mid, LoweredInstr::jmp(t_dst, sn));
                else_blk
            }
        };
        if let Some(tb) = then_blk {
            self.materialize_into(tb, dst, t_val, elem_ty, sn)?;
            let join_blk = self.new_block(region_id, false, false);
            self.push_ins(tb, LoweredInstr::jmp(join_blk, sn));
            self.materialize_into(else_target, dst, f_val, elem_ty, sn)?;
            self.push_ins(else_target, LoweredInstr::jmp(join_blk, sn));
            return Ok(join_blk);
        }
        // op_t == Reg(dst): jump to join_blk when true!
        self.materialize_into(else_target, dst, f_val, elem_ty, sn)?;
        let join_blk = self.new_block(region_id, false, false);
        self.push_ins(else_target, LoweredInstr::jmp(join_blk, sn));
        for blk in &mut self.blocks[cur_block..else_target] {
            for ins in &mut blk.instrs {
                if let LoweredOp::Jump { target_block } = ins.op
                    && target_block == else_target
                {
                    *ins = LoweredInstr::jmp(join_blk, ins.source_node);
                }
            }
        }
        Ok(join_blk)
    }
}
