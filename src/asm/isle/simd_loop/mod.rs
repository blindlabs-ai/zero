//! Multi-block Zen 2 AVX2 strip-mined `Theta` loop selector.
//!
//! Lowers counted slice `Op::Theta` reduction and map loops (both direct/guarded
//! `Theta`s and strip-mined `Gamma_vec + Gamma_epi` pairs) over `I64/U64` (`k = 8`)
//! and `I32/U32` (`k = 16`) onto an 8-block underflow-free AVX2 CFG with 2x
//! independent YMM accumulators and a hoisted `VZeroUpper`.

mod aos4_f32;
mod cold_prefix;
#[path = "../simd_loop_const_copy.rs"]
mod const_copy;
mod detect;
mod empty_guard;
mod lcs_emit;
mod offset_plan;
mod plan;
mod reduce_op;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, CmpKind, ElemTy, Function, NodeId, PhysReg, RegMap, RegionId, SafetyWitness,
};

use super::monoid_avx2::cold_host::BailoutSpec;
use super::patterns::{LoweredFunction, SelectedClass};

pub(in crate::asm::isle) use aos4_f32::{
    collect_f32_select_operands, emit_aos4_f32_body, emit_f32_cmp_select,
    emit_f32_pooled_scalar_epilogue, match_aos4_f32_load_shadow, match_f32_minmax_select_ext,
};
pub(super) use cold_prefix::empty_guard_matches_compound;
pub(in crate::asm::isle) use const_copy::{emit_pack_lane, emit_shuf_tag, emit_widening_load};
pub(crate) use detect::region_any_op;
pub(in crate::asm::isle) use detect::{
    detect_counted_loop_chain, find_outer_loop_gamma, is_discharged_safety_assert,
    node_range_in_region,
};
pub(in crate::asm::isle) use empty_guard::{empty_guard_matches, match_empty_skip_gamma};
pub(in crate::asm::isle) use lcs_emit::{
    ChunkAlloc, LoopEmitCtx, VecChunkState, emit_unrolled_loop_body, resolve_vec_operand,
};
pub(in crate::asm::isle) use plan::{
    build_lower_plan, collect_theta_body_dag, map_load_access_ok, resolve_invariant,
};
pub(super) use plan::{byte_shift_mask, match_f32_minmax_select, needs_multistep_widen};
pub(in crate::asm::isle) use reduce_op::{
    ReductionOp, emit_bitop_hreduce, emit_bitop_scalar_epilogue,
};

pub(super) const MAX_SAFE_GPR: u8 = 13;
pub(super) const MAX_SAFE_VEC: u8 = 13;
pub(super) const REDUCE_TMP0: u8 = 11;
pub(super) const REDUCE_TMP1: u8 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::asm::isle) enum InvariantRef {
    Const(i64),
    RootNode(NodeId),
}

#[derive(Clone, Debug)]
pub(super) struct StoreSpec {
    pub(super) buf: u8,
    pub(super) val_node: NodeId,
    pub(super) shift_slot: Option<usize>,
}

#[derive(Clone, Debug)]
pub(super) enum LoopKind {
    Reduction {
        op: ReductionOp,
        acc_init: InvariantRef,
        elem_root: NodeId,
        vec_elem_root: NodeId,
        hoisted_add: i64,
        hoisted_mul: i64,
    },
    Map {
        stores: Vec<StoreSpec>,
        store_stride: u8,
    },
}

pub(super) struct CountedLoopSpec {
    pub(super) theta_body: RegionId,
    pub(super) root_owner: NodeId,
    pub(super) pre_end: usize,
    pub(super) post_start: usize,
    pub(super) acc_slot: Option<usize>,
    pub(super) elem_ty: ElemTy,
    pub(super) class: SelectedClass,
    pub(super) ymm_lanes: usize,
    pub(super) cmp_kind: CmpKind,
    pub(super) i_init: InvariantRef,
    pub(super) bound: InvariantRef,
    pub(super) bound2: Option<InvariantRef>,
    pub(super) kind: LoopKind,
    pub(super) invariants: Vec<(NodeId, InvariantRef)>,
    pub(super) vec_invariants: Vec<(NodeId, InvariantRef)>,
    pub(super) body_eval_order: Vec<NodeId>,
    pub(super) vec_body_eval_order: Vec<NodeId>,
    pub(super) load_byte_offsets: BTreeMap<NodeId, i32>,
    pub(super) shifted_bufs: Vec<offset_plan::ShiftedBufSpec>,
    pub(super) load_shift_slots: BTreeMap<NodeId, usize>,
    pub(super) dual_trip: Option<(InvariantRef, InvariantRef)>,
    pub(super) guard_pairs: Vec<(InvariantRef, InvariantRef)>,
    pub(super) f32_reduce: Option<(InvariantRef, NodeId)>,
    pub(super) aos4_loads: BTreeMap<NodeId, (u8, u8)>,
    pub(super) shadow_stride: Option<u64>,
}

pub(super) struct CountedLoopChain {
    pub(super) loop_region: RegionId,
    pub(super) bailouts: Vec<BailoutSpec>,
    pub(super) specs: Vec<CountedLoopSpec>,
}

pub(in crate::asm::isle) struct OuterContext {
    pub(in crate::asm::isle) loop_region: RegionId,
    pub(in crate::asm::isle) gamma_inputs: Vec<NodeId>,
    pub(in crate::asm::isle) gamma_args: Vec<NodeId>,
    pub(in crate::asm::isle) bail_gamma_inputs: Option<Vec<NodeId>>,
    pub(in crate::asm::isle) bail_gamma_args: Option<Vec<NodeId>>,
    pub(in crate::asm::isle) vec_gamma_inputs: Option<Vec<NodeId>>,
    pub(in crate::asm::isle) vec_gamma_args: Option<Vec<NodeId>>,
}

pub(super) struct LowerPlan {
    pub(super) class: SelectedClass,
    pub(super) elem_ty: ElemTy,
    pub(super) ymm_lanes: usize,
    pub(super) unroll_k: usize,
    pub(super) cmp_kind: CmpKind,
    pub(super) theta_body: RegionId,
    pub(super) root_owner: NodeId,
    pub(super) post_start: usize,
    pub(super) acc_slot: Option<usize>,
    pub(super) i_init: InvariantRef,
    pub(super) bound: InvariantRef,
    pub(super) bound2: Option<InvariantRef>,
    pub(super) kind: LoopKind,
    pub(super) r_idx: PhysReg,
    pub(super) r_lim: PhysReg,
    pub(super) r_vec_lim: PhysReg,
    pub(super) r_acc: Option<PhysReg>,
    pub(super) r_idx4: Option<PhysReg>,
    pub(super) tmp_reserved_mask: u16,
    pub(super) inv_gprs: BTreeMap<NodeId, PhysReg>,
    pub(super) inv_vecs: BTreeMap<NodeId, PhysReg>,
    pub(super) const_vecs: BTreeMap<i64, PhysReg>,
    pub(super) v_accs: [PhysReg; 4],
    pub(super) unroll_factor: usize,
    pub(super) next_free_vec: u8,
    pub(super) body_eval_order: Vec<NodeId>,
    pub(super) shifted_bufs: Vec<(u8, PhysReg, offset_plan::ShiftedBufSpec)>,
    pub(super) f32_reduce: Option<(InvariantRef, NodeId)>,
    pub(super) aos4_loads: BTreeMap<NodeId, (u8, u8)>,
}

impl LowerPlan {
    pub(super) fn first_tmp_gpr(&self) -> Option<PhysReg> {
        (0..MAX_SAFE_GPR)
            .find(|&g| (self.tmp_reserved_mask & (1u16 << g)) == 0)
            .map(PhysReg::gpr)
    }
}

pub(super) fn alloc_free_gpr(next_g: &mut u8, reserved_mask: u16) -> Option<PhysReg> {
    while *next_g < MAX_SAFE_GPR {
        let g = *next_g;
        *next_g += 1;
        if (reserved_mask & (1u16 << g)) == 0 {
            return Some(PhysReg::gpr(g));
        }
    }
    None
}

pub(super) struct ThetaDagCollectCtx<'a> {
    pub(super) func: &'a Function,
    pub(super) body: RegionId,
    pub(super) tb_i: NodeId,
    pub(super) alt_iv: Option<NodeId>,
    pub(super) theta_inputs: &'a [NodeId],
    pub(super) elem_ty: ElemTy,
    pub(super) allow_shifts_and_mul: bool,
    pub(super) u8_load_and_minmax: bool,
    pub(super) resolve: &'a mut dyn FnMut(NodeId) -> Option<InvariantRef>,
    pub(super) visited: &'a mut BTreeSet<NodeId>,
    pub(super) order: &'a mut Vec<NodeId>,
    pub(super) invariants: &'a mut BTreeMap<NodeId, InvariantRef>,
    pub(super) has_load: &'a mut bool,
}

/// Attempts to lower a counted slice `Theta` loop (or strip-mined `Gamma_vec + Gamma_epi`)
/// onto a 4x/2x-unrolled AVX2 vector loop + scalar epilogue for Zen 2 (`X86_64Avx2`).
pub(super) fn try_select_theta_simd_loop(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
) -> Option<LoweredFunction> {
    let non_mem_rets = func.return_tys.iter().filter(|t| !t.is_mem_token()).count();
    if profile != ArchProfile::X86_64Avx2
        || !map.stack_slots.is_empty()
        || func.bufs.is_empty()
        || non_mem_rets > 1
    {
        return None;
    }
    if let Some(const_fn) = const_copy::try_emit_const_small_copy_fill(func, safety, map, profile) {
        return Some(const_fn);
    }
    if let Some(u8_fn) = super::u8_theta_map::try_select_u8_theta_map(func, safety, map, profile) {
        return Some(u8_fn);
    }
    if let Some(chain) = detect::detect_counted_loop_chain(func) {
        let total_shifted = chain.specs.iter().map(|s| s.shifted_bufs.len()).sum();
        if let Some(pre_reserved_gprs) = plan::reserve_shifted_gprs(func, map, total_shifted)
            && let Some(pre) = super::monoid_avx2::cold_host::emit_pre_loop_cold_chain_reserved(
                func,
                map,
                chain.loop_region,
                chain.specs[0].pre_end,
                &chain.bailouts,
                &pre_reserved_gprs,
            )
            && let Some(loop_fn) = super::simd_loop_emit::emit_simd_loop_chain(
                func,
                safety,
                map,
                profile,
                &chain,
                pre,
                &pre_reserved_gprs,
            )
        {
            return Some(loop_fn);
        }
    }
    super::batch_0d1d::try_select_batch_0d1d(func, safety, map, profile)
}
