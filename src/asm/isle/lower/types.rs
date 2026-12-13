//! Core context type and shared helpers for general RVSDG lowering.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op, PhysReg, RegMap,
    RegionId, SafetyWitness,
};

use super::super::patterns::{
    LoweredBlock, LoweredInstr, LoweredOp, SelectedClass, push_lowered_block,
};

pub(in super::super) type CmpBrSpec = (CmpKind, PhysReg, MachineOperand);

#[derive(Clone, Copy)]
pub(in super::super) enum FusedBoolBranch {
    Single(CmpBrSpec),
    Dual(CmpBrSpec, CmpBrSpec),
}

pub(in super::super) struct GeneralLowerCtx<'a> {
    pub(in super::super) func: &'a Function,
    pub(in super::super) safety: Option<&'a SafetyWitness>,
    pub(in super::super) map: &'a RegMap,
    pub(in super::super) profile: ArchProfile,
    pub(in super::super) blocks: Vec<LoweredBlock>,
    pub(in super::super) project_vals: BTreeMap<NodeId, PhysReg>,
    pub(in super::super) fused_cmps: BTreeSet<NodeId>,
    pub(in super::super) fused_lsb_parts: BTreeSet<NodeId>,
    pub(in super::super) dead_nodes: BTreeSet<NodeId>,
    pub(in super::super) use_counts: Vec<u32>,
    pub(in super::super) projects_by_owner: Vec<Vec<(usize, NodeId)>>,
    pub(in super::super) cached_spill_scratches: (Option<PhysReg>, Option<PhysReg>),
    pub(in super::super) region_live_masks: Vec<(u32, u32, u32)>,
    pub(in super::super) const_vals: Vec<Option<i64>>,
    pub(in super::super) aliases: BTreeMap<NodeId, PhysReg>,
    pub(in super::super) allow_stack_scratch: bool,
    pub(in super::super) base_scratch_slot: u16,
    pub(in super::super) stack_scratch_slots_used: u16,
    pub(in super::super) region_in_theta: Vec<bool>,
    pub(in super::super) pending_stack_restores: Vec<(PhysReg, u16)>,
    pub(in super::super) current_op_forbidden_gprs: u32,
}

pub(in super::super) fn precompute_uses_and_projects(
    func: &Function,
) -> (Vec<u32>, Vec<Vec<(usize, NodeId)>>) {
    let n = func.nodes.len();
    let mut use_counts = vec![0u32; n];
    let mut projects_by_owner: Vec<Vec<(usize, NodeId)>> = vec![Vec::new(); n];
    let mut ops = Vec::new();
    for node in &func.nodes {
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            if let Some(c) = use_counts.get_mut(op_id) {
                *c += 1;
            }
        }
        if let Op::Project { owner, index } = node.op
            && !node.ty.is_mem_token()
            && let Some(list) = projects_by_owner.get_mut(owner)
        {
            list.push((index, node.id));
        }
    }
    for reg in &func.regions {
        for &res_id in &reg.results {
            if let Some(c) = use_counts.get_mut(res_id) {
                *c += 1;
            }
        }
    }
    (use_counts, projects_by_owner)
}

impl<'a> GeneralLowerCtx<'a> {
    pub(in super::super) fn new_block(
        &mut self,
        region: RegionId,
        align16: bool,
        is_loop_header: bool,
    ) -> usize {
        push_lowered_block(&mut self.blocks, region, align16, is_loop_header)
    }

    pub(in super::super) fn push_ins(&mut self, block: usize, ins: LoweredInstr) {
        self.blocks[block].instrs.push(ins);
    }

    pub(in super::super) fn push_instr(
        &mut self,
        block: usize,
        op: LoweredOp,
        class: SelectedClass,
        source_node: Option<NodeId>,
        witness_op: MachineOp,
    ) {
        self.blocks[block].push(op, class, source_node, witness_op);
    }

    pub(in super::super) fn node_written_reg(&self, nid: NodeId) -> Option<PhysReg> {
        let node = &self.func.nodes[nid];
        if node.ty.is_mem_token()
            || self.const_vals.get(nid).copied().flatten().is_some()
            || matches!(
                node.op,
                Op::RegionArg { .. }
                    | Op::ConstInt(_)
                    | Op::ConstF32(_)
                    | Op::ConstF64(_)
                    | Op::MemInit
                    | Op::BufPtr(_)
                    | Op::Alloc { .. }
                    | Op::Free { .. }
                    | Op::Init { .. }
                    | Op::CheckGen { .. }
                    | Op::SafetyAssert { .. }
                    | Op::Store { .. }
            )
        {
            return None;
        }
        self.project_vals
            .get(&nid)
            .or_else(|| self.map.assignments.get(&nid))
            .copied()
    }
}

pub(in super::super) const fn class_for_elem(ty: ElemTy) -> SelectedClass {
    if matches!(
        ty,
        ElemTy::I8
            | ElemTy::I16
            | ElemTy::I32
            | ElemTy::U8
            | ElemTy::U16
            | ElemTy::U32
            | ElemTy::F32
    ) {
        SelectedClass::Scalar32
    } else {
        SelectedClass::Scalar64
    }
}

pub(in super::super) fn count_node_uses(func: &Function, target: NodeId) -> usize {
    let mut count = 0usize;
    let mut ops = Vec::new();
    for node in &func.nodes {
        ops.clear();
        node.op.operands(&mut ops);
        count += ops.iter().filter(|&&id| id == target).count();
    }
    for reg in &func.regions {
        count += reg.results.iter().filter(|&&id| id == target).count();
    }
    count
}
