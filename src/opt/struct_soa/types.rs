//! Types and AoS/SoA buffer packing plans for strided struct scalarization.

use crate::ir::rvsdg::node_mem_input;
use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

/// Supported AoS struct element strides.
pub const SUPPORTED_SOA_STRIDES: [u8; 4] = [2, 3, 4, 8];

/// Fail-closed rejection reason for an `Op::Theta` loop or candidate buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SoaRejectReason {
    HostEffectBarrier,
    UnsupportedControlFlow,
    NoCountedTheta,
    NonAffineOrDynamicStride,
    OutOfRangeFieldOffset,
    MixedBufferStride,
    PossibleIndexOverflow,
    AliasingGroupHazard,
    NoEligibleAoSBuffer,
}

/// One affine strided memory operation inside a counted `Op::Theta` body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineFieldAccess {
    pub node: NodeId,
    pub buf: u8,
    pub is_write: bool,
    pub stride: u8,
    pub field_off: u8,
    pub has_bounds_check: bool,
    pub idx_node: NodeId,
    pub k_node: NodeId,
    pub mem_node: NodeId,
    pub val_node: Option<NodeId>,
}

/// Verified strided AoS access plan for one `BufDecl` inside a counted `Op::Theta`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AoSBufPlan {
    pub buf: u8,
    pub stride: u8,
    pub elem_ty: ElemTy,
    pub access: BufAccess,
    pub alias_group: u16,
    pub bounds_safe_for_dce: bool,
    pub live_fields: Vec<u8>,
    pub dead_load_fields: Vec<u8>,
    pub accesses: Vec<AffineFieldAccess>,
}

/// Verified counted `Op::Theta` candidate containing strided AoS buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoaThetaPlan {
    pub theta_node: NodeId,
    pub body_region: RegionId,
    pub parent_region: RegionId,
    pub iv_slot: usize,
    pub iv_arg: NodeId,
    pub limit_node: NodeId,
    pub candidates: Vec<AoSBufPlan>,
}

/// Function-wide strided AoS detection summary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SoaDetectionReport {
    pub analyzed_thetas: usize,
    pub thetas: Vec<SoaThetaPlan>,
    pub rejected: Vec<(NodeId, SoaRejectReason)>,
}

/// Mapping from one AoS buffer to its unit-stride SoA column buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoaBufferSplit {
    pub orig_buf: u8,
    pub stride: u8,
    pub elem_ty: ElemTy,
    pub field_to_col_buf: Vec<(u8, u8)>,
}

/// Complete AoS <-> SoA buffer packing/unpacking bijection for a rewritten `Function`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SoaLayoutPlan {
    pub splits: Vec<SoaBufferSplit>,
    pub orig_buf_count: usize,
    pub new_buf_count: usize,
}

fn pack_aos_generic<T: Copy>(
    plan: &SoaLayoutPlan,
    aos_bufs: &[Vec<T>],
    elem_units: impl Fn(&SoaBufferSplit) -> usize,
) -> Vec<Vec<T>> {
    let mut out = vec![Vec::new(); plan.new_buf_count];
    for (idx, buf) in aos_bufs.iter().enumerate() {
        if idx < out.len() {
            out[idx] = buf.clone();
        }
    }
    for split in &plan.splits {
        let src = aos_bufs
            .get(usize::from(split.orig_buf))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let units = elem_units(split).max(1);
        let struct_units = usize::from(split.stride) * units;
        let n_structs = if struct_units == 0 {
            0
        } else {
            src.len() / struct_units
        };
        for &(field_off, col_buf) in &split.field_to_col_buf {
            let f = usize::from(field_off);
            let mut col = Vec::with_capacity(n_structs * units);
            for k in 0..n_structs {
                let off = k * struct_units + f * units;
                col.extend_from_slice(&src[off..off + units]);
            }
            if let Some(slot) = out.get_mut(usize::from(col_buf)) {
                *slot = col;
            }
        }
    }
    out
}

impl SoaLayoutPlan {
    /// Packs AoS interleaved `i64` buffers into unit-stride SoA column buffers
    /// matching the rewritten `Function::bufs` order.
    #[must_use]
    pub fn pack_aos_to_soa(&self, aos_bufs: &[Vec<i64>]) -> Vec<Vec<i64>> {
        pack_aos_generic(self, aos_bufs, |_| 1)
    }

    /// Unpacks modified SoA column buffers back into AoS interleaved `i64` buffers.
    pub fn unpack_soa_to_aos(&self, soa_bufs: &[Vec<i64>], aos_bufs: &mut [Vec<i64>]) {
        for (idx, dst) in aos_bufs.iter_mut().enumerate() {
            let is_split = self.splits.iter().any(|s| usize::from(s.orig_buf) == idx);
            if !is_split && let Some(src) = soa_bufs.get(idx) {
                *dst = src.clone();
            }
        }
        for split in &self.splits {
            let Some(dst) = aos_bufs.get_mut(usize::from(split.orig_buf)) else {
                continue;
            };
            let stride = usize::from(split.stride);
            let n_structs = if stride == 0 { 0 } else { dst.len() / stride };
            for &(field_off, col_buf) in &split.field_to_col_buf {
                let f = usize::from(field_off);
                let Some(col) = soa_bufs.get(usize::from(col_buf)) else {
                    continue;
                };
                for k in 0..n_structs.min(col.len()) {
                    dst[k * stride + f] = col[k];
                }
            }
        }
    }

    /// Packs AoS raw byte buffers into SoA column byte buffers for native `ExecSpec`.
    #[must_use]
    pub fn pack_aos_to_soa_bytes(&self, aos_bufs: &[Vec<u8>]) -> Vec<Vec<u8>> {
        pack_aos_generic(self, aos_bufs, |s| usize::from(s.elem_ty.bytes()))
    }
}

/// Summary metrics emitted by `struct_soa` analysis and rewriting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StructSoaReport {
    pub analyzed_thetas: usize,
    pub candidate_thetas: usize,
    pub rewritten_fields: usize,
    pub eliminated_dead_loads: usize,
    pub forwarded_field_loads: usize,
    pub split_buffers: usize,
    pub rejected: Vec<(NodeId, SoaRejectReason)>,
    pub changed: bool,
}

/// Result of standalone AoS-to-SoA layout transformation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoaRewriteResult {
    pub func: Function,
    pub report: StructSoaReport,
    pub layout: Option<SoaLayoutPlan>,
}

pub(super) fn is_mem_token_result_slot(func: &Function, reg_id: RegionId, slot: usize) -> bool {
    match func.regions[reg_id].kind {
        RegionKind::ThetaBody { theta_node } => {
            slot > 0
                && matches!(
                    func.nodes.get(theta_node).map(|n| &n.op),
                    Some(Op::Theta { output_tys, .. })
                        if output_tys.get(slot - 1) == Some(&ElemTy::MemToken)
                )
        }
        RegionKind::GammaBranch { gamma_node, .. } => matches!(
            func.nodes.get(gamma_node).map(|n| &n.op),
            Some(Op::Gamma { output_tys, .. })
                if output_tys.get(slot) == Some(&ElemTy::MemToken)
        ),
        RegionKind::Root => func.return_tys.get(slot) == Some(&ElemTy::MemToken),
    }
}

pub(super) fn count_value_uses(func: &Function) -> Vec<usize> {
    let mut uses = vec![0usize; func.nodes.len()];
    let mut ops = Vec::new();
    for (rid, reg) in func.regions.iter().enumerate() {
        for &nid in &reg.nodes {
            ops.clear();
            let op = &func.nodes[nid].op;
            op.operands(&mut ops);
            let mut skip_mem = node_mem_input(op);
            for &op_id in &ops {
                if skip_mem == Some(op_id) {
                    skip_mem = None;
                    continue;
                }
                if let Some(slot) = uses.get_mut(op_id) {
                    *slot += 1;
                }
            }
        }
        for (slot, &res) in reg.results.iter().enumerate() {
            if !is_mem_token_result_slot(func, rid, slot)
                && let Some(cnt) = uses.get_mut(res)
            {
                *cnt += 1;
            }
        }
        for (&op_id, &guard_id) in &reg.proof_guards {
            for id in [op_id, guard_id] {
                if let Some(cnt) = uses.get_mut(id) {
                    *cnt += 1;
                }
            }
        }
    }
    uses
}
