//! Closed-loop intrinsic Arrow-IIA plan scoring, verified Pareto selection,
//! multi-selector candidate tournament orchestration, Zen 2 32B uop-cache
//! crossing measurement, and CFG-flow-sensitive CT taint non-interference.

mod ct_taint;
mod score;

use std::collections::{BTreeMap, BTreeSet};

use crate::asm::aarch64::compile_aarch64_object;
use crate::asm::target::TargetCpu;
use crate::asm::wasm32::compile_wasm32;
use crate::asm::x86_64::{compile_evex_object, compile_x86_64_object_with_layout};
use crate::ir::{
    ArchProfile, CompiledPlanRank, DangerSignal, EquivWitness, Function, IrVariantId,
    LoopSelectorId, MachineOperand, RegMap, RvsdgModule, SafetyWitness, SccCallContext,
};
use crate::tcb::check_lowering;

use super::cost::CpuCostModel;
use super::patterns::{LoweredFunction, LoweredOp, SelectedClass};

pub use ct_taint::check_ct_taint_non_interference;
pub use score::{count_uop_window_crossings, score_compiled_plan};

/// Default canonical backend loop/SIMD selector set.
pub const DEFAULT_LOOP_SELECTOR_ORDER: [LoopSelectorId; 6] = [
    LoopSelectorId::SgemmAvx2,
    LoopSelectorId::MonoidAvx2,
    LoopSelectorId::ThetaSimdLoop,
    LoopSelectorId::VecAlgebraAvx2,
    LoopSelectorId::U8x32Batch,
    LoopSelectorId::UnrolledLane,
];

/// TCB-verified and CT-audited compiled backend candidate for intrinsic IIA selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCompiledPath {
    pub ir_variant: IrVariantId,
    pub selector: Option<LoopSelectorId>,
    pub lowered: LoweredFunction,
    pub code_bytes: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub witness: EquivWitness,
    pub encoded_bytes: usize,
    pub hot_code_bytes: usize,
    pub cold_code_bytes: usize,
    pub uop_window_crossings: u16,
    pub tcb_ok: bool,
    pub ct_taint_ok: bool,
    pub b_inner: usize,
    pub rank: CompiledPlanRank,
}

fn count_inner_cond_branches(lf: &LoweredFunction) -> usize {
    let loops = score::find_lowered_loops(lf);
    if loops.is_empty() {
        return 0;
    }
    let mut header_for_block: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for lp in &loops {
        let hdr_id = lf.blocks[lp.header].id;
        for &bi in &lp.blocks {
            header_for_block.entry(bi).or_default().insert(hdr_id);
        }
    }
    let mut inner = 0usize;
    for (bi, hdrs) in header_for_block {
        for instr in &lf.blocks[bi].instrs {
            match instr.op {
                LoweredOp::TrapIf { .. } => inner += 1,
                LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. }
                    if !hdrs.contains(&target_block) =>
                {
                    inner += 1;
                }
                _ => {}
            }
        }
    }
    inner
}

struct FnvDigest(u64);

impl FnvDigest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn b(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn u(&mut self, v: usize) {
        self.b(&(v as u64).to_le_bytes());
    }

    fn i32(&mut self, v: i32) {
        self.b(&v.to_le_bytes());
    }

    fn op(&mut self, op: MachineOperand) {
        match op {
            MachineOperand::Reg(r) => self.b(&[1, r.class as u8, r.index]),
            MachineOperand::Imm(v) => {
                self.b(&[2]);
                self.b(&v.to_le_bytes());
            }
            MachineOperand::Mem {
                buf,
                index,
                disp,
                elem_bytes,
            } => {
                self.b(&[3, buf, elem_bytes]);
                self.i32(disp);
                if let Some(ir) = index {
                    self.b(&[1, ir.class as u8, ir.index]);
                } else {
                    self.b(&[0]);
                }
            }
            MachineOperand::StackSlot(s) => {
                self.b(&[4]);
                self.b(&s.to_le_bytes());
            }
        }
    }
}

pub(super) fn canonical_op_digest(lf: &LoweredFunction) -> u64 {
    let mut d = FnvDigest::new();
    d.b(&[lf.profile as u8, lf.primary_class as u8]);
    if let Some(pi) = lf.packed_info {
        d.b(&[1, pi.class as u8, pi.lanes, pi.is_counted_loop as u8]);
    } else {
        d.b(&[0]);
    }
    d.u(lf.blocks.len());
    let opt_idx = |r: Option<crate::ir::PhysReg>| r.map_or(255, |x| x.index);
    for blk in &lf.blocks {
        d.b(&[blk.align16 as u8, blk.is_loop_header as u8]);
        d.u(blk.id);
        d.u(blk.instrs.len());
        for instr in &blk.instrs {
            d.b(&[instr.class as u8]);
            match &instr.op {
                LoweredOp::Mov { dst, src } => {
                    d.b(&[1, dst.class as u8, dst.index]);
                    d.op(*src);
                }
                LoweredOp::Load {
                    dst,
                    buf,
                    idx,
                    disp,
                    elem_ty,
                    vec_lanes,
                } => {
                    d.b(&[
                        2,
                        dst.class as u8,
                        dst.index,
                        *buf,
                        *elem_ty as u8,
                        *vec_lanes,
                        opt_idx(*idx),
                    ]);
                    d.i32(*disp);
                }
                LoweredOp::LoadExtend {
                    dst,
                    buf,
                    idx,
                    disp,
                    src_ty,
                    dst_ty,
                    lanes,
                } => {
                    d.b(&[
                        3,
                        dst.class as u8,
                        dst.index,
                        *buf,
                        *src_ty as u8,
                        *dst_ty as u8,
                        *lanes,
                        opt_idx(*idx),
                    ]);
                    d.i32(*disp);
                }
                LoweredOp::Store {
                    buf,
                    idx,
                    disp,
                    src,
                    elem_ty,
                    vec_lanes,
                } => {
                    d.b(&[
                        4,
                        *buf,
                        src.class as u8,
                        src.index,
                        *elem_ty as u8,
                        *vec_lanes,
                        opt_idx(*idx),
                    ]);
                    d.i32(*disp);
                }
                LoweredOp::StorePack {
                    buf,
                    lhs,
                    src_ty,
                    dst_ty,
                    lanes,
                    ..
                } => d.b(&[5, *buf, lhs.index, *src_ty as u8, *dst_ty as u8, *lanes]),
                LoweredOp::SliceLen { dst, buf } => d.b(&[6, dst.index, *buf]),
                LoweredOp::Alu {
                    kind,
                    dst,
                    lhs,
                    rhs,
                    elem_ty,
                } => {
                    d.b(&[7, *kind as u8, dst.index, lhs.index, *elem_ty as u8]);
                    d.op(*rhs);
                }
                LoweredOp::Unary {
                    op,
                    dst,
                    src,
                    elem_ty,
                } => d.b(&[8, *op as u8, dst.index, src.index, *elem_ty as u8]),
                LoweredOp::Cmp {
                    kind,
                    dst,
                    lhs,
                    rhs,
                    elem_ty,
                    mask_only,
                } => {
                    d.b(&[
                        9,
                        *kind as u8,
                        dst.index,
                        lhs.index,
                        *elem_ty as u8,
                        *mask_only as u8,
                    ]);
                    d.op(*rhs);
                }
                LoweredOp::Select {
                    dst,
                    cond,
                    t_val,
                    f_val,
                    elem_ty,
                    ..
                } => d.b(&[
                    10,
                    dst.index,
                    cond.index,
                    t_val.index,
                    f_val.index,
                    *elem_ty as u8,
                ]),
                LoweredOp::Cast {
                    dst,
                    src,
                    from,
                    to,
                    signed,
                } => d.b(&[
                    11,
                    dst.index,
                    src.index,
                    *from as u8,
                    *to as u8,
                    *signed as u8,
                ]),
                LoweredOp::Fma { dst, a, b, c } => d.b(&[12, dst.index, a.index, b.index, c.index]),
                LoweredOp::BarrettDiv {
                    dst, src, shift, ..
                } => {
                    d.b(&[13, dst.index, src.index, *shift]);
                }
                LoweredOp::MersenneRem { dst, src, k } => d.b(&[14, dst.index, src.index, *k]),
                LoweredOp::Broadcast {
                    dst,
                    src,
                    elem_ty,
                    lanes,
                } => {
                    d.b(&[15, dst.index, *elem_ty as u8, *lanes]);
                    d.op(*src);
                }
                LoweredOp::Shuffle {
                    dst,
                    lhs,
                    rhs,
                    lanes,
                    ..
                } => d.b(&[16, dst.index, lhs.index, rhs.index, *lanes]),
                LoweredOp::Prefetch { buf, disp, .. } => {
                    d.b(&[17, *buf]);
                    d.i32(*disp);
                }
                LoweredOp::TrapIf { cmp, lhs, rhs, .. } => {
                    d.b(&[18, *cmp as u8, lhs.index]);
                    d.op(*rhs);
                }
                LoweredOp::BranchIf {
                    cond,
                    invert,
                    target_block,
                } => {
                    d.b(&[19, cond.index, *invert as u8]);
                    d.u(*target_block);
                }
                LoweredOp::CmpBranch {
                    kind,
                    lhs,
                    rhs,
                    invert,
                    target_block,
                } => {
                    d.b(&[20, *kind as u8, lhs.index, *invert as u8]);
                    d.op(*rhs);
                    d.u(*target_block);
                }
                LoweredOp::Jump { target_block } => {
                    d.b(&[21]);
                    d.u(*target_block);
                }
                LoweredOp::Ret { vals } => {
                    d.b(&[22, vals.len() as u8]);
                    for r in vals {
                        d.b(&[r.class as u8, r.index]);
                    }
                }
                LoweredOp::SpillStore { slot, src, .. } => {
                    d.b(&[23, src.index]);
                    d.b(&slot.to_le_bytes());
                }
                LoweredOp::SpillLoad { dst, slot, .. } => {
                    d.b(&[24, dst.index]);
                    d.b(&slot.to_le_bytes());
                }
                LoweredOp::HostBarrier { op_tag, args, .. } => {
                    d.b(&[25, args.len() as u8]);
                    d.b(&op_tag.to_le_bytes());
                }
                LoweredOp::SimdHReduceSum {
                    dst, src, elem_ty, ..
                } => d.b(&[26, dst.index, src.index, *elem_ty as u8]),
                LoweredOp::SimdMulI64Lo32 {
                    dst,
                    lhs,
                    rhs,
                    both_u32,
                } => {
                    d.b(&[27, dst.index, lhs.index, *both_u32 as u8]);
                    d.op(*rhs);
                }
                LoweredOp::BranchlessLsbXor { dst, src, poly, .. } => {
                    d.b(&[28, dst.index, src.index]);
                    d.b(&poly.to_le_bytes());
                }
                LoweredOp::SimdConstMask {
                    kind,
                    dst,
                    lhs,
                    mask,
                    lanes,
                } => {
                    d.b(&[30, *kind as u8, dst.index, lhs.index, *lanes]);
                    d.b(mask);
                }
                LoweredOp::VZeroUpper => d.b(&[29]),
            }
        }
    }
    d.0
}

/// Encodes `lowered` for `(lowered.profile, cpu)`, verifies it through `zero-tcb::check_lowering`,
/// evaluates CT taint and 32B uop-window crossings, and returns a `VerifiedCompiledPath`.
pub fn encode_and_verify_path(
    opt_func: &Function,
    ir_variant: IrVariantId,
    selector: Option<LoopSelectorId>,
    lowered: LoweredFunction,
    ctx: &SccCallContext,
    cpu: TargetCpu,
) -> Result<VerifiedCompiledPath, DangerSignal> {
    let (code_bytes, elf_bytes, witness, x86_layout) = match lowered.profile {
        ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512 => {
            if cpu.spec().evex_512
                && lowered.reg_map.frame_bytes > 0
                && lowered.reg_map.stack_slots.is_empty()
                && lowered
                    .packed_info
                    .is_some_and(|p| p.class == SelectedClass::VecF32x16 && p.is_counted_loop)
            {
                let compiled = compile_evex_object(&lowered)?;
                (
                    compiled.code_bytes,
                    compiled.elf_bytes,
                    compiled.witness,
                    None,
                )
            } else {
                let (compiled, layout) = compile_x86_64_object_with_layout(&lowered)?;
                (
                    compiled.code_bytes,
                    compiled.elf_bytes,
                    compiled.witness,
                    Some(layout),
                )
            }
        }
        ArchProfile::Aarch64Neon => {
            let compiled = compile_aarch64_object(&lowered)?;
            (
                compiled.code_bytes,
                compiled.elf_bytes,
                compiled.witness,
                None,
            )
        }
        ArchProfile::Wasm32Simd128 => {
            let compiled = compile_wasm32(&lowered)?;
            let start = compiled.witness.layout.code_offset;
            let end = start.saturating_add(compiled.witness.layout.code_len);
            let code_bytes = compiled
                .wasm_bytes
                .get(start..end)
                .unwrap_or(&compiled.wasm_bytes)
                .to_vec();
            (code_bytes, compiled.wasm_bytes, compiled.witness, None)
        }
    };

    let (_blocks, code_len) = check_lowering(&RvsdgModule::single(opt_func.clone()), &witness)?;
    let (hot_code_bytes, cold_code_bytes) = match x86_layout {
        Some(layout)
            if layout.hot_code_bytes.saturating_add(layout.cold_code_bytes) == code_len =>
        {
            (layout.hot_code_bytes, layout.cold_code_bytes)
        }
        Some(layout) => {
            let hot = layout.hot_code_bytes.min(code_len);
            (hot, code_len.saturating_sub(hot))
        }
        None => (code_len, 0),
    };
    let uop_window_crossings = count_uop_window_crossings(&witness);
    let ct_taint_ok = check_ct_taint_non_interference(&lowered, ctx.secret_param_mask);
    let b_inner = count_inner_cond_branches(&lowered);
    let rank = score_compiled_plan(
        &lowered,
        code_len,
        uop_window_crossings,
        ctx,
        CpuCostModel::new(cpu),
    );
    Ok(VerifiedCompiledPath {
        ir_variant,
        selector,
        lowered,
        code_bytes,
        elf_bytes,
        witness,
        encoded_bytes: code_len,
        hot_code_bytes,
        cold_code_bytes,
        uop_window_crossings,
        tcb_ok: true,
        ct_taint_ok,
        b_inner,
        rank,
    })
}

/// Intrinsic Arrow-IIA selector over TCB-verified paths using exact verified Pareto pruning.
///
/// Vetoes any path failing `tcb_ok`, having `hot_spills > 0`, or violating
/// `check_ct_taint_non_interference`, prunes strictly Pareto-dominated plans,
/// and chooses the unique intrinsic minimum independent of slice permutation or menu additions.
#[must_use]
pub fn select_iia_compiled_path<'a>(
    verified: &'a [VerifiedCompiledPath],
    ctx: &SccCallContext,
    cpu: TargetCpu,
) -> Option<&'a VerifiedCompiledPath> {
    let model = CpuCostModel::new(cpu);
    let valid: Vec<(&'a VerifiedCompiledPath, CompiledPlanRank)> = verified
        .iter()
        .filter(|p| {
            p.tcb_ok
                && p.lowered.reg_map.hot_spills == 0
                && check_ct_taint_non_interference(&p.lowered, ctx.secret_param_mask)
        })
        .map(|p| {
            let rank = score_compiled_plan(
                &p.lowered,
                p.encoded_bytes,
                p.uop_window_crossings,
                ctx,
                model,
            );
            (p, rank)
        })
        .collect();
    if valid.is_empty() {
        return None;
    }

    let mut non_dominated: Vec<(&'a VerifiedCompiledPath, CompiledPlanRank)> =
        Vec::with_capacity(valid.len());
    for &(cand_p, cand_rank) in &valid {
        let dominated = valid
            .iter()
            .any(|&(_, other_rank)| other_rank.pareto_dominates(&cand_rank));
        if !dominated {
            non_dominated.push((cand_p, cand_rank));
        }
    }
    let pool = if non_dominated.is_empty() {
        &valid
    } else {
        &non_dominated
    };
    pool.iter()
        .min_by(|(pa, ra), (pb, rb)| {
            ra.cmp(rb)
                .then_with(|| pa.selector.is_none().cmp(&pb.selector.is_none()))
                .then_with(|| pa.selector.cmp(&pb.selector))
                .then_with(|| pa.ir_variant.cmp(&pb.ir_variant))
                .then_with(|| pa.code_bytes.cmp(&pb.code_bytes))
        })
        .map(|(p, _)| *p)
}

/// Evaluates `order` selectors through the unified `O(N)` `vec_0d::classify_theta_0d`
/// algebra without dropping overlaps, returning all matching `(LoopSelectorId, LoweredFunction)`
/// candidates deduplicated by selector ID.
#[must_use]
pub fn collect_packed_simd_candidates(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    target_cpu: TargetCpu,
    order: &[LoopSelectorId],
) -> Vec<(LoopSelectorId, LoweredFunction)> {
    if matches!(profile, ArchProfile::Wasm32Simd128) && func.bufs.is_empty() {
        return Vec::new();
    }
    let Some(plan) = super::vec_0d::classify_theta_0d(func, safety, profile, target_cpu) else {
        return Vec::new();
    };
    super::vec_0d::emit_vec_plan_candidates(&plan, func, safety, map, profile, target_cpu, order)
}

/// Evaluates `order` selectors independently, encodes and TCB-verifies every
/// candidate when 2 or more match (zero blind pre-encode eviction), and selects
/// both the winning `LoopSelectorId` and `LoweredFunction`.
#[must_use]
pub fn select_packed_simd_with_selector(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    cpu: TargetCpu,
    ctx: &SccCallContext,
    order: &[LoopSelectorId],
) -> Option<(LoopSelectorId, LoweredFunction)> {
    let mut candidates = collect_packed_simd_candidates(func, safety, map, profile, cpu, order);
    if candidates.is_empty() {
        return None;
    }
    if candidates.len() == 1 {
        let (id, lf) = candidates.pop()?;
        if ctx.secret_param_mask != 0
            && !check_ct_taint_non_interference(&lf, ctx.secret_param_mask)
        {
            return None;
        }
        return Some((id, lf));
    }

    candidates.sort_by_key(|(id, _)| *id);
    let mut verified = Vec::with_capacity(candidates.len());
    for (id, lf) in candidates {
        if let Ok(path) = encode_and_verify_path(func, IrVariantId::Direct, Some(id), lf, ctx, cpu)
        {
            verified.push(path);
        }
    }
    let best = select_iia_compiled_path(&verified, ctx, cpu)?;
    let sel = best.selector.unwrap_or(LoopSelectorId::UnrolledLane);
    Some((sel, best.lowered.clone()))
}

/// Evaluates `order` selectors independently and returns the winning `LoweredFunction`.
#[must_use]
pub fn select_packed_simd_with_order(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    cpu: TargetCpu,
    ctx: &SccCallContext,
    order: &[LoopSelectorId],
) -> Option<LoweredFunction> {
    select_packed_simd_with_selector(func, safety, map, profile, cpu, ctx, order).map(|(_, lf)| lf)
}

pub(super) fn try_select_packed_simd_for_cpu(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    profile: ArchProfile,
    cpu: TargetCpu,
) -> Option<LoweredFunction> {
    let zipf = SccCallContext::default_zipf();
    if super::simd_loop_scalar::chain_has_static_small8(func, safety)
        && let Some(lf) = select_packed_simd_with_order(
            func,
            safety,
            map,
            profile,
            cpu,
            &zipf,
            &[LoopSelectorId::ThetaSimdLoop],
        )
    {
        return Some(lf);
    }
    select_packed_simd_with_order(
        func,
        safety,
        map,
        profile,
        cpu,
        &zipf,
        &DEFAULT_LOOP_SELECTOR_ORDER,
    )
}
