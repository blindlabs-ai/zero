//! Straight-line `0D` unrolled AVX2 emitter for constant-trip (`16..=128 B`)
//! copy/fill chains and lane-wise `u8`/`u16`/`u32`/`u64` transforms (`xor`/`add`/`sub`/`and`/`or`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, NodeId, Op, PhysReg, RegMap, RegionId,
};
use crate::monoid::const_eval_i64;
use crate::opt::GUARDED_BAILOUT_HOST_TAG;

use super::super::batch_0d1d_scalar::{
    MAX_SAFE_GPR, MAX_SAFE_VEC, build_synced_function_with_peaks,
};
use super::super::monoid_avx2::cold_host::{
    BailoutSpec, emit_mid_loop_cold, emit_post_loop_cold_chain, emit_pre_loop_cold_chain_reserved,
    has_cold_ops_after, is_cold_gamma,
};
use super::super::patterns::{LoweredBlock, LoweredFunction, PackedSimdInfo, SelectedClass};
use super::super::simd_loop::{InvariantRef, is_discharged_safety_assert, node_range_in_region};
use super::super::simd_loop_scalar::eval_root_target;

const MAX_CHAIN_LOOPS: usize = 8;
const MAX_BAIL_DEPTH: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ConstOpKind {
    Load {
        buf: u8,
        disp: i32,
    },
    Const(i64),
    Invariant(NodeId),
    Alu {
        kind: AluKind,
        lhs: usize,
        rhs: usize,
    },
}

#[derive(Clone, Debug)]
pub(super) struct ConstStoreDag {
    pub dst_buf: u8,
    pub dst_disp: i32,
    pub nodes: Vec<ConstOpKind>,
    pub root: usize,
}

#[derive(Clone, Debug)]
pub(super) struct ConstThetaStep {
    pub pre_end: usize,
    pub post_start: usize,
    pub elem_ty: ElemTy,
    pub total_bytes: u16,
    pub stores: Vec<ConstStoreDag>,
}

#[derive(Clone, Debug)]
pub(super) struct ConstUnrollPlan {
    pub loop_region: RegionId,
    pub bailouts: Vec<BailoutSpec>,
    pub steps: Vec<ConstThetaStep>,
    pub all_legacy_copy_fill_le64: bool,
    pub has_post_ops: bool,
}

fn unwrap_idx(func: &Function, mut nid: NodeId) -> NodeId {
    loop {
        if let Op::BoundsCheck { idx, .. } = func.nodes[nid].op {
            nid = idx;
        } else if let Op::Cast { val, to, .. } = func.nodes[nid].op
            && to.is_int()
            && to.bytes() >= 4
        {
            nid = val;
        } else {
            return nid;
        }
    }
}

fn resolve_const_inv(func: &Function, nid: NodeId, body: RegionId) -> Option<i64> {
    if func.nodes[nid].region == body {
        match func.nodes[nid].op {
            Op::ConstInt(v) => Some(v),
            Op::Cast { val, to, .. } if to.is_int() => resolve_const_inv(func, val, body),
            Op::Min(a, b) => {
                Some(resolve_const_inv(func, a, body)?.min(resolve_const_inv(func, b, body)?))
            }
            _ => None,
        }
    } else {
        const_eval_i64(func, nid)
    }
}

fn resolve_region_inv(
    func: &Function,
    nid: NodeId,
    body: RegionId,
    theta_inputs: &[NodeId],
    theta_args: &[NodeId],
) -> Option<NodeId> {
    let cur = func.nodes[nid].region;
    if cur == body {
        let pos = theta_args.iter().position(|&a| a == nid)?;
        return theta_inputs.get(pos).copied();
    }
    Some(nid)
}

enum PeelStep {
    Bail(BailoutSpec, RegionId),
    Done(RegionId),
    Abort,
}

fn peel_one_const_bailout(func: &Function, cur_reg: RegionId) -> PeelStep {
    let reg = &func.regions[cur_reg];
    let mut loop_gamma = None;
    for &nid in &reg.nodes {
        let Op::Gamma { branches, .. } = &func.nodes[nid].op else {
            continue;
        };
        if branches.len() != 2 {
            continue;
        }
        let has_theta_0 = crate::opt::unroll::contains_nested_theta(func, branches[0], 0);
        let has_theta_1 = crate::opt::unroll::contains_nested_theta(func, branches[1], 0);
        if has_theta_0 != has_theta_1 {
            if loop_gamma.replace(nid).is_some() {
                return PeelStep::Done(cur_reg);
            }
        } else if !is_cold_gamma(func, nid) {
            return PeelStep::Abort;
        }
    }
    let Some(g) = loop_gamma else {
        return PeelStep::Done(cur_reg);
    };
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes[g].op
    else {
        return PeelStep::Done(cur_reg);
    };
    let (empty_br, loop_br, bail_on_false) =
        if crate::opt::unroll::contains_nested_theta(func, branches[1], 0) {
            (branches[0], branches[1], true)
        } else {
            (branches[1], branches[0], false)
        };
    let empty_nodes = &func.regions[empty_br].nodes;
    let has_bail = empty_nodes.iter().any(|&n| {
        matches!(func.nodes[n].op, Op::HostEffect { op_tag, .. } if op_tag == GUARDED_BAILOUT_HOST_TAG)
    });
    if !has_bail {
        return PeelStep::Done(cur_reg);
    }
    let bad_empty = empty_nodes.iter().any(|&n| {
        matches!(
            func.nodes[n].op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Store { .. } | Op::Div(..) | Op::Rem(..)
        ) || (matches!(func.nodes[n].op, Op::SafetyAssert { .. })
            && !is_discharged_safety_assert(func, &func.nodes[n].op))
    });
    if bad_empty {
        return PeelStep::Abort;
    }
    let Some((pre_end, post_start)) = node_range_in_region(func, cur_reg, g, g) else {
        return PeelStep::Abort;
    };
    PeelStep::Bail(
        BailoutSpec {
            outer_gamma: g,
            pred: *pred,
            br_fail: empty_br,
            br_ok: loop_br,
            gamma_inputs: inputs.clone(),
            bail_on_false,
            root_pre_end: pre_end,
            root_post_start: post_start,
        },
        loop_br,
    )
}

fn peel_const_bailouts(func: &Function) -> Option<(Vec<BailoutSpec>, RegionId)> {
    let mut cur_reg = func.root_region;
    let mut bailouts = Vec::new();
    while bailouts.len() < MAX_BAIL_DEPTH {
        match peel_one_const_bailout(func, cur_reg) {
            PeelStep::Bail(spec, next_reg) => {
                bailouts.push(spec);
                cur_reg = next_reg;
            }
            PeelStep::Done(r) => return Some((bailouts, r)),
            PeelStep::Abort => {
                return (!bailouts.is_empty()).then_some((bailouts, cur_reg));
            }
        }
    }
    Some((bailouts, cur_reg))
}

fn parse_iv_offset(
    func: &Function,
    idx_nid: NodeId,
    tb_i: NodeId,
    body: RegionId,
    theta_inputs: &[NodeId],
    theta_args: &[NodeId],
) -> Option<i64> {
    let u = unwrap_idx(func, idx_nid);
    if u == tb_i {
        return Some(0);
    }
    let Op::Add(a, b) = func.nodes[u].op else {
        return None;
    };
    let (ua, ub) = (unwrap_idx(func, a), unwrap_idx(func, b));
    let off_nid = if ua == tb_i {
        ub
    } else if ub == tb_i {
        ua
    } else {
        return None;
    };
    if func.nodes[off_nid].region == body {
        resolve_const_inv(func, off_nid, body)
    } else {
        let root_n = resolve_region_inv(func, off_nid, body, theta_inputs, theta_args)?;
        const_eval_i64(func, root_n)
    }
}

struct DagBuildCtx<'a> {
    func: &'a Function,
    body: RegionId,
    tb_i: NodeId,
    elem_ty: ElemTy,
    base_elem_off: i64,
    total_bytes: i64,
    theta_inputs: &'a [NodeId],
    theta_args: &'a [NodeId],
    loop_region: RegionId,
    nodes: Vec<ConstOpKind>,
    accounted: &'a mut BTreeSet<NodeId>,
    read_loads: &'a mut Vec<(u8, u16, i32)>,
    has_alu: bool,
}

impl<'a> DagBuildCtx<'a> {
    fn build(&mut self, nid: NodeId) -> Option<usize> {
        let node = &self.func.nodes[nid];
        if node.region != self.body {
            if let Some(c) = const_eval_i64(self.func, nid) {
                let idx = self.nodes.len();
                self.nodes.push(ConstOpKind::Const(c));
                return Some(idx);
            }
            if node.region == self.loop_region || node.region == self.func.root_region {
                let idx = self.nodes.len();
                self.nodes.push(ConstOpKind::Invariant(nid));
                return Some(idx);
            }
            return None;
        }
        if let Some(arg_pos) = self.theta_args.iter().position(|&a| a == nid) {
            let inp = *self.theta_inputs.get(arg_pos)?;
            if let Some(c) = const_eval_i64(self.func, inp) {
                let idx = self.nodes.len();
                self.nodes.push(ConstOpKind::Const(c));
                return Some(idx);
            }
            if self.func.nodes[inp].region == self.loop_region
                || self.func.nodes[inp].region == self.func.root_region
            {
                let idx = self.nodes.len();
                self.nodes.push(ConstOpKind::Invariant(inp));
                return Some(idx);
            }
            return None;
        }

        match node.op {
            Op::ConstInt(c) => {
                self.accounted.insert(nid);
                let idx = self.nodes.len();
                self.nodes.push(ConstOpKind::Const(c));
                Some(idx)
            }
            Op::Cast { val, to, .. }
                if to.bytes() == self.elem_ty.bytes()
                    && self.func.nodes[val].ty.bytes() == self.elem_ty.bytes() =>
            {
                self.accounted.insert(nid);
                self.build(val)
            }
            Op::Load { buf, idx, .. } => {
                let decl = self.func.bufs.get(usize::from(buf))?;
                if decl.elem_ty.bytes() != self.elem_ty.bytes() {
                    return None;
                }
                let off = parse_iv_offset(
                    self.func,
                    idx,
                    self.tb_i,
                    self.body,
                    self.theta_inputs,
                    self.theta_args,
                )?;
                let byte_disp = self
                    .base_elem_off
                    .checked_add(off)?
                    .checked_mul(i64::from(self.elem_ty.bytes()))?;
                if byte_disp < 0 || byte_disp.checked_add(self.total_bytes)? > i64::from(i32::MAX) {
                    return None;
                }
                let disp = i32::try_from(byte_disp).ok()?;
                self.accounted.insert(nid);
                self.read_loads.push((buf, decl.alias_group, disp));
                let out_idx = self.nodes.len();
                self.nodes.push(ConstOpKind::Load { buf, disp });
                Some(out_idx)
            }
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::BitXor(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b) => {
                let kind = match node.op {
                    Op::Add(..) => AluKind::Add,
                    Op::Sub(..) => AluKind::Sub,
                    Op::BitXor(..) => AluKind::Xor,
                    Op::BitAnd(..) => AluKind::And,
                    _ => AluKind::Or,
                };
                self.accounted.insert(nid);
                self.has_alu = true;
                let lhs = self.build(a)?;
                let rhs = self.build(b)?;
                let out_idx = self.nodes.len();
                self.nodes.push(ConstOpKind::Alu { kind, lhs, rhs });
                Some(out_idx)
            }
            _ => None,
        }
    }
}

fn qualify_theta_step(
    func: &Function,
    loop_region: RegionId,
    theta_nid: NodeId,
) -> Option<(ConstThetaStep, bool)> {
    let Op::Theta {
        inputs,
        body,
        output_tys,
    } = &func.nodes[theta_nid].op
    else {
        return None;
    };
    let b_reg = &func.regions[*body];
    if b_reg.arguments.len() != inputs.len()
        || b_reg.results.len() != inputs.len() + 1
        || inputs.len() < 2
    {
        return None;
    }
    if b_reg.nodes.iter().any(|&n| {
        matches!(
            func.nodes[n].op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::HostEffect { .. } | Op::Div(..) | Op::Rem(..)
        ) || (matches!(func.nodes[n].op, Op::SafetyAssert { .. })
            && !is_discharged_safety_assert(func, &func.nodes[n].op))
    }) {
        return None;
    }

    // Identify IV slot, constant init, +1 step, and constant bound.
    let mut iv_slot = None;
    let mut i_init = 0i64;
    let mut bound = 0i64;
    let cont_nid = b_reg.results[0];
    let Op::Cmp(cmp_kind, cmp_a, cmp_b) = func.nodes[cont_nid].op else {
        return None;
    };
    if !matches!(cmp_kind, CmpKind::Ult | CmpKind::Lt) {
        return None;
    }
    for slot in 0..inputs.len() {
        let arg = b_reg.arguments[slot];
        if !func.nodes[arg].ty.is_int() {
            continue;
        }
        let next = b_reg.results[slot + 1];
        if let Op::Add(x, y) = func.nodes[next].op
            && ((x == arg && resolve_const_inv(func, y, *body) == Some(1))
                || (y == arg && resolve_const_inv(func, x, *body) == Some(1)))
            && cmp_a == next
        {
            let bnd_root = resolve_region_inv(func, cmp_b, *body, inputs, &b_reg.arguments)?;
            let bnd_v = const_eval_i64(func, bnd_root)?;
            let init_v = const_eval_i64(func, inputs[slot])?;
            if init_v < 0 || (cmp_kind == CmpKind::Ult && bnd_v < 0) {
                return None;
            }
            iv_slot = Some(slot);
            i_init = init_v;
            bound = bnd_v;
            break;
        }
    }
    let iv_slot = iv_slot?;
    let tb_i = b_reg.arguments[iv_slot];
    let trip = bound.checked_sub(i_init)?;
    if trip <= 0 {
        return None;
    }

    // Ensure no non-mem result of Theta is consumed outside.
    for (uid, u_node) in func.nodes.iter().enumerate() {
        if let Op::Project { owner, index } = u_node.op
            && owner == theta_nid
            && !output_tys.get(index).is_some_and(|t| t.is_mem_token())
        {
            let mut ops_buf = Vec::new();
            let has_use = func.nodes.iter().enumerate().any(|(other_id, other)| {
                if other_id == uid {
                    return false;
                }
                ops_buf.clear();
                other.op.operands(&mut ops_buf);
                ops_buf.contains(&uid)
            }) || func.regions[loop_region].results.contains(&uid);
            if has_use {
                return None;
            }
        }
    }

    // Collect stores in body.
    let mut raw_stores = Vec::new();
    for &nid in &b_reg.nodes {
        if let Op::Store { buf, idx, val, .. } = func.nodes[nid].op {
            raw_stores.push((nid, buf, idx, val));
        }
    }
    if raw_stores.is_empty() {
        return None;
    }
    let elem_ty = func.bufs.get(usize::from(raw_stores[0].1))?.elem_ty;
    if !matches!(
        elem_ty,
        ElemTy::U8
            | ElemTy::I8
            | ElemTy::U16
            | ElemTy::I16
            | ElemTy::U32
            | ElemTy::I32
            | ElemTy::U64
            | ElemTy::I64
    ) {
        return None;
    }
    let total_bytes = trip.checked_mul(i64::from(elem_ty.bytes()))?;
    if !((16..=64).contains(&total_bytes)
        || ((66..=128).contains(&total_bytes) && total_bytes % 8 == 0))
    {
        return None;
    }

    let mut accounted = BTreeSet::new();
    let mut written_bufs = BTreeSet::new();
    let mut written_groups = BTreeSet::new();
    let mut store_reads: Vec<(u8, u16, Vec<(u8, u16, i32)>, i32)> = Vec::new();
    let mut stores = Vec::with_capacity(raw_stores.len());
    let mut any_alu = false;
    let mut all_copy_fill = matches!(elem_ty, ElemTy::U8 | ElemTy::I8) && total_bytes <= 64;

    for &(st_nid, dst_buf, idx_nid, val_nid) in &raw_stores {
        let dst_decl = func.bufs.get(usize::from(dst_buf))?;
        if dst_decl.elem_ty != elem_ty
            || written_bufs.contains(&dst_buf)
            || written_groups.contains(&dst_decl.alias_group)
        {
            return None;
        }
        let dst_off = parse_iv_offset(func, idx_nid, tb_i, *body, inputs, &b_reg.arguments)?;
        let dst_byte_disp = i_init
            .checked_add(dst_off)?
            .checked_mul(i64::from(elem_ty.bytes()))?;
        if dst_byte_disp < 0 || dst_byte_disp.checked_add(total_bytes)? > i64::from(i32::MAX) {
            return None;
        }
        let dst_disp = i32::try_from(dst_byte_disp).ok()?;

        let mut reads = Vec::new();
        let mut ctx = DagBuildCtx {
            func,
            body: *body,
            tb_i,
            elem_ty,
            base_elem_off: i_init,
            total_bytes,
            theta_inputs: inputs,
            theta_args: &b_reg.arguments,
            loop_region,
            nodes: Vec::new(),
            accounted: &mut accounted,
            read_loads: &mut reads,
            has_alu: false,
        };
        let root = ctx.build(val_nid)?;
        let has_alu = ctx.has_alu;
        let nodes = ctx.nodes;
        let is_fill = !has_alu
            && matches!(
                nodes[root],
                ConstOpKind::Const(_) | ConstOpKind::Invariant(_)
            );
        if is_fill && !matches!(elem_ty, ElemTy::U8 | ElemTy::I8) {
            return None;
        }
        if has_alu {
            any_alu = true;
            all_copy_fill = false;
        }
        written_bufs.insert(dst_buf);
        written_groups.insert(dst_decl.alias_group);
        store_reads.push((dst_buf, dst_decl.alias_group, reads, dst_disp));
        accounted.insert(st_nid);
        stores.push(ConstStoreDag {
            dst_buf,
            dst_disp,
            nodes,
            root,
        });
    }

    // Preserve legacy counted path for 2-ReadOnly-buffer U8 > 32B ALU maps (`u8_xor_64`).
    if any_alu && matches!(elem_ty, ElemTy::U8 | ElemTy::I8) && total_bytes > 32 {
        let ro_bufs: BTreeSet<u8> = store_reads
            .iter()
            .flat_map(|(_, _, rds, _)| rds.iter().map(|&(b, _, _)| b))
            .filter(|b| !written_bufs.contains(b))
            .collect();
        if ro_bufs.len() >= 2 {
            return None;
        }
    }

    // Full transitive alias_group + RAW/WAR verification across all stores in the Theta.
    for &(dst_buf, dst_group, ref reads, dst_disp) in &store_reads {
        for &(src_buf, src_group, src_disp) in reads {
            let matches_self = src_buf == dst_buf || src_group == dst_group;
            if matches_self && src_disp != dst_disp {
                return None;
            }
            for &(other_dst, other_group, _, _) in &store_reads {
                if (other_dst != dst_buf || other_group != dst_group)
                    && (src_buf == other_dst || src_group == other_group)
                {
                    return None;
                }
            }
        }
    }

    // Reject unaccounted impure/side-effecting or escaping nodes in theta_body.
    let step_nid = b_reg.results[iv_slot + 1];
    for &nid in &b_reg.nodes {
        if accounted.contains(&nid) || nid == cont_nid || nid == step_nid {
            continue;
        }
        match func.nodes[nid].op {
            Op::ConstInt(_) | Op::BoundsCheck { .. } | Op::Cast { .. } => {}
            _ => return None,
        }
    }

    let (pre_end, post_start) = node_range_in_region(func, loop_region, theta_nid, theta_nid)?;
    let step = ConstThetaStep {
        pre_end,
        post_start,
        elem_ty,
        total_bytes: total_bytes as u16,
        stores,
    };
    Some((step, all_copy_fill))
}

/// Classifies straight-line constant-trip copy/fill (`16..=128 B`) and lane transforms.
pub(super) fn classify_const_unroll(func: &Function) -> Option<ConstUnrollPlan> {
    if func.bufs.is_empty() || func.return_tys.iter().filter(|t| !t.is_mem_token()).count() > 1 {
        return None;
    }
    let (bailouts, loop_region) = peel_const_bailouts(func)?;
    let reg = &func.regions[loop_region];
    let thetas: Vec<NodeId> = reg
        .nodes
        .iter()
        .copied()
        .filter(|&n| matches!(func.nodes[n].op, Op::Theta { .. }))
        .collect();
    if thetas.is_empty() || thetas.len() > MAX_CHAIN_LOOPS {
        return None;
    }
    // Check there are no non-cold Gammas or nested Loops inside loop_region.
    for &nid in &reg.nodes {
        if let Op::Gamma { .. } = func.nodes[nid].op
            && !is_cold_gamma(func, nid)
        {
            return None;
        }
        if matches!(func.nodes[nid].op, Op::Div(..) | Op::Rem(..)) {
            return None;
        }
        if matches!(func.nodes[nid].op, Op::SafetyAssert { .. })
            && !is_discharged_safety_assert(func, &func.nodes[nid].op)
        {
            return None;
        }
    }
    // HostEffect inside loop_region is fine only in cold pre/mid/post regions (never in Theta),
    // which `qualify_theta_step` enforces per-Theta and `cold_host` handles around it.

    let mut steps = Vec::with_capacity(thetas.len());
    let mut all_legacy = true;
    for &th in &thetas {
        let (step, is_legacy) = qualify_theta_step(func, loop_region, th)?;
        all_legacy &= is_legacy;
        steps.push(step);
    }

    let last_post = steps.last()?.post_start;
    let has_non_mem_ret = func.return_tys.iter().any(|t| !t.is_mem_token());
    let has_post_ops = !bailouts.is_empty()
        || has_non_mem_ret
        || last_post < func.regions[loop_region].nodes.len()
        || has_cold_ops_after(func, loop_region, last_post);

    Some(ConstUnrollPlan {
        loop_region,
        bailouts,
        steps,
        all_legacy_copy_fill_le64: all_legacy,
        has_post_ops,
    })
}

fn chunk_offsets_for(total_bytes: i32, vec_bytes: i32) -> Option<Vec<(i32, i32)>> {
    if total_bytes <= vec_bytes {
        Some(vec![(0, vec_bytes)])
    } else if total_bytes == 48 {
        Some(vec![(0, 32), (32, 16)])
    } else if total_bytes <= 64 {
        Some(vec![(0, vec_bytes), (total_bytes - vec_bytes, vec_bytes)])
    } else if total_bytes == 80 {
        Some(vec![(0, 32), (32, 32), (64, 16)])
    } else if total_bytes <= 96 {
        Some(vec![(0, 32), (32, 32), (total_bytes - 32, 32)])
    } else if total_bytes == 112 {
        Some(vec![(0, 32), (32, 32), (64, 32), (96, 16)])
    } else if total_bytes <= 128 {
        Some(vec![(0, 32), (32, 32), (64, 32), (total_bytes - 32, 32)])
    } else {
        None
    }
}

fn class_for_elem_ty(ty: ElemTy) -> Option<SelectedClass> {
    if !ty.is_int() || ty == ElemTy::Bool {
        return None;
    }
    match ty.bytes() {
        1 => Some(SelectedClass::VecU8x32),
        2 => Some(SelectedClass::VecI16x16),
        4 => Some(SelectedClass::VecI32x8),
        8 => Some(SelectedClass::VecI64x4),
        _ => None,
    }
}

fn mark_used_gprs(func: &Function, map: &RegMap, used: &mut [bool; 13]) {
    let mut set_gpr = |r: PhysReg| {
        if let Some(slot) = used.get_mut(usize::from(r.index)) {
            *slot = true;
        }
    };
    map.all_buf_regs().for_each(&mut set_gpr);
    let root_args = &func.regions[func.root_region].arguments;
    for (param, &arg_id) in func.params.iter().zip(root_args) {
        if param.buf.is_none()
            && !func.nodes[arg_id].ty.is_mem_token()
            && let Some(&r) = map.assignments.get(&arg_id)
        {
            set_gpr(r);
        }
    }
}

fn eval_dag_node(
    blk: &mut LoweredBlock,
    class: SelectedClass,
    elem_ty: ElemTy,
    vec_lanes: u8,
    dag: &ConstStoreDag,
    node_idx: usize,
    chunk_off: i32,
    const_vecs: &BTreeMap<i64, PhysReg>,
    inv_vecs: &BTreeMap<NodeId, PhysReg>,
    next_tmp_vec: &mut u8,
    peak_vec: &mut usize,
) -> Option<PhysReg> {
    match dag.nodes[node_idx] {
        ConstOpKind::Const(c) => const_vecs.get(&c).copied(),
        ConstOpKind::Invariant(nid) => inv_vecs.get(&nid).copied(),
        ConstOpKind::Load { buf, disp } => {
            if *next_tmp_vec >= MAX_SAFE_VEC {
                return None;
            }
            let dst = PhysReg::vec(*next_tmp_vec);
            *next_tmp_vec += 1;
            *peak_vec = (*peak_vec).max(usize::from(*next_tmp_vec));
            blk.vld(
                class,
                dst,
                buf,
                None,
                disp.checked_add(chunk_off)?,
                elem_ty,
                vec_lanes,
            );
            Some(dst)
        }
        ConstOpKind::Alu { kind, lhs, rhs } => {
            let vl = eval_dag_node(
                blk,
                class,
                elem_ty,
                vec_lanes,
                dag,
                lhs,
                chunk_off,
                const_vecs,
                inv_vecs,
                next_tmp_vec,
                peak_vec,
            )?;
            let vr = eval_dag_node(
                blk,
                class,
                elem_ty,
                vec_lanes,
                dag,
                rhs,
                chunk_off,
                const_vecs,
                inv_vecs,
                next_tmp_vec,
                peak_vec,
            )?;
            if *next_tmp_vec >= MAX_SAFE_VEC {
                return None;
            }
            let dst = PhysReg::vec(*next_tmp_vec);
            *next_tmp_vec += 1;
            *peak_vec = (*peak_vec).max(usize::from(*next_tmp_vec));
            blk.valu_r(class, kind, dst, vl, vr, elem_ty);
            Some(dst)
        }
    }
}

/// Emits straight-line `0D` `vmovdqu` + lane-ALU instructions for a verified `ConstUnrollPlan`.
pub(super) fn emit_const_unroll(
    func: &Function,
    map: &RegMap,
    profile: ArchProfile,
    plan: &ConstUnrollPlan,
) -> Option<LoweredFunction> {
    if !matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512)
        || !map.stack_slots.is_empty()
        || func.bufs.is_empty()
    {
        return None;
    }
    for step in &plan.steps {
        for st in &step.stores {
            if !map.buf_regs.contains_key(&st.dst_buf) {
                return None;
            }
            for n in &st.nodes {
                if let ConstOpKind::Load { buf, .. } = n
                    && !map.buf_regs.contains_key(buf)
                {
                    return None;
                }
            }
        }
    }

    let has_div_rem = func
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::Div(..) | Op::Rem(..)));
    let pinned = (!has_div_rem)
        .then(|| super::super::batch_0d1d_scalar::pin_scratch_abi_reg_map(func, map))
        .flatten();
    let map = pinned.as_ref().map_or(map, |(m, _)| m);

    let pre = emit_pre_loop_cold_chain_reserved(
        func,
        map,
        plan.loop_region,
        plan.steps[0].pre_end,
        &plan.bailouts,
        &[],
    )?;
    let mut blocks = pre.blocks;
    let mut cur_blk = pre.cur_blk;
    let mut cold_cache = pre.cache;
    let mut cur_used_gprs = pre.used_gprs;
    mark_used_gprs(func, map, &mut cur_used_gprs);
    let pre_aliases = pre.aliases;
    let mut max_peak_gpr = 0usize;
    let mut max_peak_vec = 0usize;
    let mut primary_class = SelectedClass::VecU8x32;
    let mut primary_lanes = 16u8;

    let mut step0_blk = usize::MAX;
    let mut vst_start_idx = usize::MAX;
    let mut step0_vst_end = usize::MAX;
    let mut post_start_idx = usize::MAX;
    for (j, step) in plan.steps.iter().enumerate() {
        if j > 0 {
            (blocks, cur_blk, cold_cache, cur_used_gprs) = emit_mid_loop_cold(
                func,
                map,
                blocks,
                cur_blk,
                plan.loop_region,
                plan.steps[j - 1].post_start,
                step.pre_end,
                &cold_cache,
                &pre_aliases,
                &cur_used_gprs,
            )?;
            mark_used_gprs(func, map, &mut cur_used_gprs);
        }

        let total = i32::from(step.total_bytes);
        let vec_bytes: i32 = if total >= 32 { 32 } else { 16 };
        let elem_shift = step.elem_ty.scale_shift();
        let vec_lanes = (vec_bytes as u8) >> elem_shift;
        let class = class_for_elem_ty(step.elem_ty)?;
        if j == 0 || vec_bytes > i32::from(primary_lanes * step.elem_ty.bytes()) {
            primary_class = class;
            primary_lanes = vec_lanes;
        }
        let chunks = chunk_offsets_for(total, vec_bytes)?;

        // Hoist broadcasts for all constant and invariant operands once before the chunks.
        let mut loop_used_gprs = cur_used_gprs;
        let mut loop_cache = cold_cache.clone();
        let mut next_vec = 0u8;
        let mut const_vecs: BTreeMap<i64, PhysReg> = BTreeMap::new();
        let mut inv_vecs: BTreeMap<NodeId, PhysReg> = BTreeMap::new();
        for st in &step.stores {
            for op in &st.nodes {
                match *op {
                    ConstOpKind::Const(c) if !const_vecs.contains_key(&c) => {
                        if next_vec >= MAX_SAFE_VEC {
                            return None;
                        }
                        let v = PhysReg::vec(next_vec);
                        next_vec += 1;
                        blocks[cur_blk].bcast_i(
                            SelectedClass::Scalar64,
                            v,
                            c,
                            step.elem_ty,
                            vec_lanes,
                        );
                        const_vecs.insert(c, v);
                    }
                    ConstOpKind::Invariant(rn) if !inv_vecs.contains_key(&rn) => {
                        let r_inv = if let Some(&existing) = loop_cache.get(&rn) {
                            existing
                        } else {
                            let idx =
                                (0..usize::from(MAX_SAFE_GPR)).find(|&i| !loop_used_gprs[i])?;
                            loop_used_gprs[idx] = true;
                            let r = PhysReg::gpr(idx as u8);
                            let mut next_tmp = loop_used_gprs
                                .iter()
                                .rposition(|&u| u)
                                .map_or(0, |p| (p + 1) as u8);
                            eval_root_target(
                                func,
                                &mut blocks[cur_blk],
                                InvariantRef::RootNode(rn),
                                r,
                                &mut loop_cache,
                                &pre_aliases,
                                &mut next_tmp,
                            )?;
                            max_peak_gpr = max_peak_gpr.max(usize::from(next_tmp));
                            r
                        };
                        if next_vec >= MAX_SAFE_VEC {
                            return None;
                        }
                        let v = PhysReg::vec(next_vec);
                        next_vec += 1;
                        blocks[cur_blk].bcast_r(
                            SelectedClass::Scalar64,
                            v,
                            r_inv,
                            step.elem_ty,
                            vec_lanes,
                        );
                        inv_vecs.insert(rn, v);
                    }
                    _ => {}
                }
            }
        }
        max_peak_vec = max_peak_vec.max(usize::from(next_vec));

        // Evaluate all chunks into dedicated output registers before emitting ANY store
        // so overlapping and in-place `[0..W]..[N-W..N]` updates stay bit-exact.
        let mut out_reg_base = next_vec;
        let mut pending_stores: Vec<(u8, i32, PhysReg, u8)> =
            Vec::with_capacity(step.stores.len() * chunks.len());
        for &(chunk_off, chunk_bytes) in &chunks {
            let chunk_lanes = (chunk_bytes as u8) >> elem_shift;
            for st in &step.stores {
                let mut temp_cursor = out_reg_base;
                let res_v = eval_dag_node(
                    &mut blocks[cur_blk],
                    class,
                    step.elem_ty,
                    chunk_lanes,
                    st,
                    st.root,
                    chunk_off,
                    &const_vecs,
                    &inv_vecs,
                    &mut temp_cursor,
                    &mut max_peak_vec,
                )?;
                let final_v = if res_v.index >= out_reg_base {
                    // Already in a fresh register at or above `out_reg_base`; pin it as output.
                    if res_v.index != out_reg_base {
                        // Reuse `res_v` directly and advance watermark past `res_v` if needed,
                        // or copy via `vpor` only when needed. Advancing watermark is zero extra insns!
                        out_reg_base = res_v.index + 1;
                    } else {
                        out_reg_base += 1;
                    }
                    res_v
                } else {
                    // Result is a broadcast constant/invariant; store directly from `res_v`!
                    res_v
                };
                pending_stores.push((st.dst_buf, st.dst_disp + chunk_off, final_v, chunk_lanes));
            }
        }
        if j == 0 {
            step0_blk = cur_blk;
            vst_start_idx = blocks[cur_blk].instrs.len();
        }
        for (dst_buf, disp, v, chunk_lanes) in pending_stores {
            blocks[cur_blk].vst(class, dst_buf, None, disp, v, step.elem_ty, chunk_lanes);
        }
        if j == 0 {
            step0_vst_end = blocks[cur_blk].instrs.len();
        }
    }
    if cur_blk == step0_blk {
        post_start_idx = blocks[cur_blk].instrs.len();
    }

    let last_post = plan.steps.last()?.post_start;
    let has_non_mem_ret = func.return_tys.iter().any(|t| !t.is_mem_token());
    let mut blocks = if !plan.bailouts.is_empty()
        || has_non_mem_ret
        || last_post < func.regions[plan.loop_region].nodes.len()
        || has_cold_ops_after(func, plan.loop_region, last_post)
    {
        emit_post_loop_cold_chain(
            func,
            map,
            blocks,
            cur_blk,
            plan.loop_region,
            last_post,
            &plan.bailouts,
            &pre_aliases,
            &[],
            &[],
            &cold_cache,
        )?
    } else {
        blocks[cur_blk].ret(Vec::new());
        blocks
    };
    if cur_blk == step0_blk && vst_start_idx < step0_vst_end && step0_vst_end <= post_start_idx {
        super::post_copy_opt::optimize_post_copy_stlf(
            func,
            map,
            plan,
            &mut blocks,
            cur_blk,
            (vst_start_idx, step0_vst_end, post_start_idx),
        );
    }

    Some(build_synced_function_with_peaks(
        func,
        map,
        profile,
        primary_class,
        blocks,
        Some(PackedSimdInfo {
            class: primary_class,
            lanes: primary_lanes,
            block_bytes: func.bufs.first().map_or(0, |b| b.block_bytes()),
            is_counted_loop: false,
        }),
        false,
        max_peak_gpr,
        max_peak_vec,
        false,
    ))
}
