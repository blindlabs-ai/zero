//! Untrusted witness schema and verification receipt for local bisimulation
//! (`+0` TCB: `UntrustedWitness` is strictly an untrusted proof-search hint).

use std::collections::BTreeMap;

use crate::ir::{ArchProfile, ElemTy, NodeId, RegionId};
use crate::tv::smt2::TvVerdict;

/// Machine storage location claimed by an untrusted witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitnessLoc {
    Gpr(u8),
    Xmm(u8),
    Ymm(u8),
    StackSlot(u16),
    Imm(i64),
}

/// Classification of a contiguous machine-code step window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WitnessStepKind {
    PrologueAbi,
    EvalNode,
    Store,
    Branch,
    LoopBackEdge,
    EpilogueRet,
    PaddingNop,
}

/// Single contiguous machine-code window mapped to an optional RVSDG node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessNodeStep {
    pub step_idx: usize,
    pub block_id: usize,
    pub region_id: RegionId,
    pub node_id: Option<NodeId>,
    pub pc_start: usize,
    pub pc_end: usize,
    pub dst_loc: Option<WitnessLoc>,
    pub operand_locs: Vec<(NodeId, WitnessLoc)>,
    pub kind: WitnessStepKind,
}

/// Loop-carried state binding at a `Theta` cutpoint header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessCarrySlot {
    pub slot_idx: usize,
    pub init_node: NodeId,
    pub arg_node: NodeId,
    pub result_node: NodeId,
    pub elem_ty: ElemTy,
    pub loc: WitnessLoc,
}

/// Inductive cutpoint hint for an RVSDG `Op::Theta` loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessLoopCutpoint {
    pub theta_node: NodeId,
    pub body_region: RegionId,
    pub header_block_id: usize,
    pub exit_block_id: usize,
    pub header_pc: usize,
    pub latch_pc_end: usize,
    pub carry_slots: Vec<WitnessCarrySlot>,
    pub cont_pred_node: NodeId,
}

/// Contiguous block span and declared CFG successors inside `.text`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessBlockSpan {
    pub block_id: usize,
    pub region_id: RegionId,
    pub pc_start: usize,
    pub pc_end: usize,
    pub succs: Vec<usize>,
    pub is_loop_header: bool,
}

/// Entry/exit ABI map checked independently against `Function` (`+0` TCB).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessAbiEntry {
    pub buf_ptrs: Vec<(u8, WitnessLoc)>,
    pub buf_lens: Vec<(u8, WitnessLoc)>,
    pub scalar_params: Vec<(NodeId, ElemTy, WitnessLoc)>,
    pub returns: Vec<(ElemTy, WitnessLoc)>,
    pub frame_bytes: u32,
}

/// Untrusted witness certificate emitted alongside a lowered x86-64 artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UntrustedWitness {
    pub fn_name: String,
    pub profile: ArchProfile,
    pub code_len: usize,
    pub entry_pc: usize,
    pub abi: WitnessAbiEntry,
    pub blocks: Vec<WitnessBlockSpan>,
    pub steps: Vec<WitnessNodeStep>,
    pub loop_cutpoints: Vec<WitnessLoopCutpoint>,
    pub node_locs: BTreeMap<NodeId, WitnessLoc>,
}

/// Honest verification receipt produced by local Z3 bisimulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitnessBisimReceipt {
    pub verified_steps: usize,
    pub total_z3_ms: u64,
    pub max_step_ms: u64,
    pub verdict: TvVerdict,
}
