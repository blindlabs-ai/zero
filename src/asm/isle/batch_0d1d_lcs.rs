//! Decoupled `LOAD^k -> ALU^k -> STORE^k` chunk scheduler and cross-chunk YMM
//! rotation for `batch_0d1d_cfg`.
//!
//! When every read `BufId` in a `batch_0d1d` loop commutes with `out_buf` under
//! `T1` [`MemSliceToken`] (`effects_commute`) without `HostIo` barriers and live
//! `ymm` headroom fits `k * chunk_peak_ymm`, unrolled vector chunks are reordered
//! into `LOAD^k -> ALU^k -> STORE^k` with disjoint rotated `ymm` slices to break
//! Zen-2 4K-aliasing STLF replays and WAR/WAW serialization. Any alias collision
//! or `ymm` pressure deficit fails closed to interleaved emission.

use std::collections::BTreeMap;

use crate::ir::PhysReg;
use crate::ir::{
    BufAccess, EffectAccess, Function, MachineOperand, MemSliceToken, effects_commute,
    node_slice_token,
};

use super::batch_0d1d::BatchLoopSpec;
use super::batch_0d1d_cfg::patch_template_copy;
use super::batch_0d1d_scalar::MAX_SAFE_VEC;
use super::patterns::{LoweredInstr, LoweredOp};
use super::simd::visit_lowered_op_vecs_mut;

struct SsaChunk {
    loads: Vec<LoweredInstr>,
    alus: Vec<LoweredInstr>,
    stores: Vec<LoweredInstr>,
    colors: Vec<u8>,
    peak_ymm: usize,
}

const fn is_lcs_load(op: &LoweredOp) -> bool {
    matches!(op, LoweredOp::Load { .. } | LoweredOp::LoadExtend { .. })
}

const fn is_mem_read_alu(op: &LoweredOp) -> bool {
    matches!(
        op,
        LoweredOp::Alu {
            rhs: MachineOperand::Mem { .. },
            ..
        } | LoweredOp::Cmp {
            rhs: MachineOperand::Mem { .. },
            ..
        } | LoweredOp::Mov {
            src: MachineOperand::Mem { .. },
            ..
        } | LoweredOp::Broadcast {
            src: MachineOperand::Mem { .. },
            ..
        }
    )
}

const fn is_lcs_store(op: &LoweredOp) -> bool {
    matches!(op, LoweredOp::Store { .. } | LoweredOp::StorePack { .. })
}

const fn is_lcs_alu(op: &LoweredOp) -> bool {
    let blocked_ctrl = matches!(
        op,
        LoweredOp::Jump { .. }
            | LoweredOp::BranchIf { .. }
            | LoweredOp::CmpBranch { .. }
            | LoweredOp::TrapIf { .. }
            | LoweredOp::Ret { .. }
    );
    let blocked_misc = matches!(
        op,
        LoweredOp::SliceLen { .. }
            | LoweredOp::SpillLoad { .. }
            | LoweredOp::SpillStore { .. }
            | LoweredOp::Prefetch { .. }
            | LoweredOp::VZeroUpper
            | LoweredOp::HostBarrier { .. }
            | LoweredOp::SimdHReduceSum { .. }
    );
    !is_lcs_load(op) && !is_lcs_store(op) && !blocked_ctrl && !blocked_misc
}

/// Returns `true` iff every load and store in `template` commutes under `T1`
/// [`MemSliceToken`] `effects_commute` with zero `HostIo` barriers.
pub(super) fn can_use_batch_lcs(
    func: &Function,
    spec: &BatchLoopSpec,
    template: &[LoweredInstr],
) -> bool {
    if spec.out_bufs.len() != 1 || template.is_empty() {
        return false;
    }
    let out_buf = spec.out_bufs[0];
    let Some(out_decl) = func.bufs.get(usize::from(out_buf)) else {
        return false;
    };
    if out_decl.access != BufAccess::MutNoAlias {
        return false;
    }
    for &nid in &func.regions[spec.theta_body].nodes {
        if node_slice_token(func, nid).is_some_and(|t| t.access == EffectAccess::HostIo) {
            return false;
        }
    }

    let write_tok = MemSliceToken::from_buf_decl(out_decl, true);
    let (mut saw_load, mut saw_store) = (false, false);
    for instr in template {
        match instr.op {
            LoweredOp::Load { buf, .. } | LoweredOp::LoadExtend { buf, .. } => {
                saw_load = true;
                let Some(in_decl) = func.bufs.get(usize::from(buf)) else {
                    return false;
                };
                if buf == out_buf
                    || !effects_commute(MemSliceToken::from_buf_decl(in_decl, false), write_tok)
                {
                    return false;
                }
            }
            LoweredOp::Store { buf, .. } | LoweredOp::StorePack { buf, .. } => {
                saw_store = true;
                if buf != out_buf {
                    return false;
                }
            }
            _ => {
                let mut check_mem_read = |op: &MachineOperand| -> bool {
                    if let MachineOperand::Mem { buf, .. } = op {
                        saw_load = true;
                        let Some(in_decl) = func.bufs.get(usize::from(*buf)) else {
                            return false;
                        };
                        if *buf == out_buf
                            || !effects_commute(
                                MemSliceToken::from_buf_decl(in_decl, false),
                                write_tok,
                            )
                        {
                            return false;
                        }
                    }
                    true
                };
                match &instr.op {
                    LoweredOp::Alu { rhs, .. }
                    | LoweredOp::Cmp { rhs, .. }
                    | LoweredOp::CmpBranch { rhs, .. }
                    | LoweredOp::TrapIf { rhs, .. } => {
                        if !check_mem_read(rhs) {
                            return false;
                        }
                    }
                    LoweredOp::Mov { src, .. } | LoweredOp::Broadcast { src, .. } => {
                        if !check_mem_read(src) {
                            return false;
                        }
                    }
                    _ => {}
                }
                if !is_lcs_alu(&instr.op) {
                    return false;
                }
            }
        }
    }
    saw_load && saw_store && template.last().is_some_and(|i| is_lcs_store(&i.op))
}

fn split_template_chunks(template: &[LoweredInstr]) -> Option<Vec<&[LoweredInstr]>> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    for (idx, instr) in template.iter().enumerate() {
        if is_lcs_store(&instr.op) {
            chunks.push(&template[start..=idx]);
            start = idx + 1;
        }
    }
    if start != template.len() || chunks.is_empty() {
        return None;
    }
    Some(chunks)
}

fn ssa_reorder_and_color_chunk(chunk: &[LoweredInstr], next_hoist: u8) -> Option<SsaChunk> {
    let mut cur_vreg: BTreeMap<u8, u8> = BTreeMap::new();
    let mut next_v: u8 = next_hoist;
    let (mut loads, mut alus, mut stores) = (Vec::new(), Vec::new(), Vec::new());

    for orig in chunk {
        let mut op = orig.op.clone();
        let mut missing_def = false;
        let mut reads_local_vec = false;
        visit_lowered_op_vecs_mut(&mut op, |r, is_def| {
            if !is_def && r.index >= next_hoist {
                reads_local_vec = true;
                if let Some(&v) = cur_vreg.get(&r.index) {
                    r.index = v;
                } else {
                    missing_def = true;
                }
            }
        });
        if missing_def {
            return None;
        }
        let mut overflow = false;
        visit_lowered_op_vecs_mut(&mut op, |r, is_def| {
            if is_def && r.index >= next_hoist {
                if let Some(nxt) = next_v.checked_add(1) {
                    let v = next_v;
                    next_v = nxt;
                    cur_vreg.insert(r.index, v);
                    r.index = v;
                } else {
                    overflow = true;
                }
            }
        });
        if overflow {
            return None;
        }

        let lowered = LoweredInstr::from_op(op, orig.class, orig.source_node);
        if is_lcs_load(&lowered.op) || (is_mem_read_alu(&lowered.op) && !reads_local_vec) {
            loads.push(lowered);
        } else if is_lcs_store(&lowered.op) {
            stores.push(lowered);
        } else if is_lcs_alu(&lowered.op) {
            alus.push(lowered);
        } else {
            return None;
        }
    }

    let n_v = usize::from(next_v.saturating_sub(next_hoist));
    let mut def_pos = vec![usize::MAX; n_v];
    let mut last_use = vec![0usize; n_v];
    for (pos, instr) in loads.iter().chain(&alus).chain(&stores).enumerate() {
        let mut op_copy = instr.op.clone();
        visit_lowered_op_vecs_mut(&mut op_copy, |r, is_def| {
            if r.index >= next_hoist {
                let vi = usize::from(r.index - next_hoist);
                if vi < n_v {
                    if is_def && def_pos[vi] == usize::MAX {
                        def_pos[vi] = pos;
                    }
                    last_use[vi] = last_use[vi].max(pos);
                }
            }
        });
    }

    let mut intervals: Vec<(usize, usize, usize)> = (0..n_v)
        .filter(|&vi| def_pos[vi] != usize::MAX)
        .map(|vi| (def_pos[vi], last_use[vi], vi))
        .collect();
    intervals.sort_unstable();

    let mut free_at: Vec<usize> = Vec::new();
    let mut colors = vec![0u8; n_v];
    for (dp, lu, vi) in intervals {
        let slot = if let Some(c) = free_at.iter().position(|&t| t <= dp) {
            free_at[c] = lu;
            c
        } else {
            free_at.push(lu);
            free_at.len() - 1
        };
        colors[vi] = u8::try_from(slot).ok()?;
    }

    Some(SsaChunk {
        loads,
        alus,
        stores,
        colors,
        peak_ymm: free_at.len(),
    })
}

fn apply_slice_colors(instrs: &mut [LoweredInstr], next_hoist: u8, slice_base: u8, colors: &[u8]) {
    for instr in instrs.iter_mut() {
        let mut op = instr.op.clone();
        visit_lowered_op_vecs_mut(&mut op, |r, _| {
            if r.index >= next_hoist {
                let vi = usize::from(r.index - next_hoist);
                if let Some(&c) = colors.get(vi) {
                    r.index = slice_base + c;
                }
            }
        });
        *instr = LoweredInstr::from_op(op, instr.class, instr.source_node);
    }
}

/// Selects the optimal `k`-batched unroll factor in `[4, 2, 1]` that fits both
/// `avail_ymm >= k * chunk_peak_ymm` and the Zen-2 32-op uop-cache footprint.
/// Returns `None` when LCS batching is inapplicable or YMM headroom is short.
pub(super) fn select_lcs_unroll(
    func: &Function,
    spec: &BatchLoopSpec,
    template: &[LoweredInstr],
    next_hoist: u8,
    base_unroll: usize,
) -> Option<usize> {
    if !can_use_batch_lcs(func, spec, template) {
        return None;
    }
    let chunks = split_template_chunks(template)?;
    let mut max_peak = 0usize;
    for chunk in &chunks {
        let ssa = ssa_reorder_and_color_chunk(chunk, next_hoist)?;
        max_peak = max_peak.max(ssa.peak_ymm);
    }
    if max_peak == 0 {
        return None;
    }
    let avail_ymm = usize::from(MAX_SAFE_VEC.saturating_sub(next_hoist));
    let num_chunks = chunks.len();
    for u in [4usize, 2, 1] {
        if u > base_unroll {
            continue;
        }
        let k = u.saturating_mul(num_chunks);
        if k.saturating_mul(max_peak) <= avail_ymm
            && (num_chunks == 1 || u.saturating_mul(template.len()) <= 24)
        {
            return Some(u);
        }
    }
    None
}

/// Parameters for [`try_emit_lcs_loop_body`].
pub(super) struct LcsBodyArgs<'a> {
    pub(super) func: &'a Function,
    pub(super) spec: &'a BatchLoopSpec,
    pub(super) template: &'a [LoweredInstr],
    pub(super) r_offs: &'a [PhysReg],
    pub(super) unroll: usize,
    pub(super) m_batches: usize,
    pub(super) next_hoist: u8,
}

/// Attempts to emit `unroll` patched copies of `template` as decoupled
/// `LOAD^k -> ALU^k -> STORE^k` with disjoint rotated YMM slices per chunk.
/// Returns `false` (emitting nothing into `dst_instrs`) on any safety or YMM
/// headroom failure.
pub(super) fn try_emit_lcs_loop_body(
    args: &LcsBodyArgs<'_>,
    dst_instrs: &mut Vec<LoweredInstr>,
) -> bool {
    let LcsBodyArgs {
        func,
        spec,
        template,
        r_offs,
        unroll,
        m_batches,
        next_hoist,
    } = *args;
    if unroll == 0 || !can_use_batch_lcs(func, spec, template) {
        return false;
    }
    let mut patched = Vec::with_capacity(unroll * template.len());
    for u in 0..unroll {
        patch_template_copy(
            func,
            spec,
            template,
            r_offs,
            u,
            m_batches,
            next_hoist,
            false,
            &mut patched,
        );
    }
    let Some(chunks) = split_template_chunks(&patched) else {
        return false;
    };
    let mut ssa_chunks = Vec::with_capacity(chunks.len());
    let mut max_peak = 0usize;
    for chunk in chunks {
        let Some(ssa) = ssa_reorder_and_color_chunk(chunk, next_hoist) else {
            return false;
        };
        max_peak = max_peak.max(ssa.peak_ymm);
        ssa_chunks.push(ssa);
    }
    let avail_ymm = usize::from(MAX_SAFE_VEC.saturating_sub(next_hoist));
    if max_peak == 0 || ssa_chunks.len().saturating_mul(max_peak) > avail_ymm {
        return false;
    }

    for (c_idx, sc) in ssa_chunks.iter_mut().enumerate() {
        let slice_base = next_hoist + (c_idx * max_peak) as u8;
        apply_slice_colors(&mut sc.loads, next_hoist, slice_base, &sc.colors);
        apply_slice_colors(&mut sc.alus, next_hoist, slice_base, &sc.colors);
        apply_slice_colors(&mut sc.stores, next_hoist, slice_base, &sc.colors);
    }
    for sc in &ssa_chunks {
        dst_instrs.extend(sc.loads.iter().cloned());
    }
    for sc in &ssa_chunks {
        dst_instrs.extend(sc.alus.iter().cloned());
    }
    for sc in &ssa_chunks {
        dst_instrs.extend(sc.stores.iter().cloned());
    }
    true
}
