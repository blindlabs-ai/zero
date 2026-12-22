//! Intrinsic Arrow-IIA plan scoring, `E_iter` loop inference, pipeline
//! bottleneck accumulation (`PipeAccum`), and Zen 2 32B uop-window crossings.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, BlockLoweringWitness, CompiledPlanRank, EquivWitness, MachineOp, MachineOperand,
    PhysReg, RegClass, SccCallContext,
};

use super::super::cost::CpuCostModel;
use super::super::patterns::{
    IslePattern, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass, UnaryKind,
};
use super::canonical_op_digest;

pub(super) struct NaturalLoop {
    pub(super) header: usize,
    pub(super) blocks: BTreeSet<usize>,
    pub(super) e_iter: u64,
    pub(super) has_vec: bool,
}

pub(super) fn collect_natural_loops<F>(
    n: usize,
    block_ids: &[usize],
    mut edges_of: F,
) -> Vec<(usize, BTreeSet<usize>)>
where
    F: FnMut(usize) -> (Vec<usize>, bool),
{
    let id_to_idx: BTreeMap<usize, usize> = block_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let mut succs = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for i in 0..n {
        let (targets, terminated) = edges_of(i);
        for tgt_id in targets {
            if let Some(&ti) = id_to_idx.get(&tgt_id) {
                succs[i].push(ti);
                preds[ti].push(i);
            }
        }
        if !terminated && i + 1 < n {
            succs[i].push(i + 1);
            preds[i + 1].push(i);
        }
    }

    let mut by_header: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for u in 0..n {
        for &v in &succs[u] {
            if v <= u {
                let body = by_header.entry(v).or_default();
                body.insert(v);
                if body.insert(u) {
                    let mut stack = vec![u];
                    while let Some(cur) = stack.pop() {
                        for &p in &preds[cur] {
                            if p >= v && body.insert(p) {
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
    }
    by_header.into_iter().collect()
}

fn count_uop_crossings_in_blocks(
    blocks: &[BlockLoweringWitness],
    subset: Option<&BTreeSet<usize>>,
) -> u16 {
    let mut crossings = 0u16;
    for (bi, blk) in blocks.iter().enumerate() {
        if subset.is_some_and(|set| !set.contains(&bi)) {
            continue;
        }
        let mut off = blk.byte_offset;
        for instr in &blk.instrs {
            let len = usize::from(instr.byte_len);
            if len > 0
                && !matches!(instr.op, MachineOp::NopMarker)
                && off / 32 != (off + len - 1) / 32
            {
                crossings = crossings.saturating_add(1);
            }
            off = off.saturating_add(len);
        }
    }
    crossings
}

/// Counts 32-byte Zen 2 uop-cache window crossings on hot loop blocks (or all
/// blocks if straight-line), skipping `MachineOp::NopMarker` padding bytes.
#[must_use]
pub fn count_uop_window_crossings(equiv: &EquivWitness) -> u16 {
    if equiv.blocks.is_empty() {
        return 0;
    }
    let block_ids: Vec<usize> = equiv.blocks.iter().map(|b| b.block_id).collect();
    let loops = collect_natural_loops(equiv.blocks.len(), &block_ids, |i| {
        let mut targets = Vec::new();
        let mut terminated = false;
        for instr in &equiv.blocks[i].instrs {
            match instr.op {
                MachineOp::BranchIf { target_block, .. }
                | MachineOp::CmpBranch { target_block, .. } => targets.push(target_block),
                MachineOp::Jump { target_block } => {
                    targets.push(target_block);
                    terminated = true;
                }
                MachineOp::Ret { .. } => terminated = true,
                _ => {}
            }
        }
        (targets, terminated)
    });
    if loops.is_empty() {
        return count_uop_crossings_in_blocks(&equiv.blocks, None);
    }

    let mut best_key: Option<(bool, u64, std::cmp::Reverse<usize>)> = None;
    let mut best_blocks: Option<&BTreeSet<usize>> = None;
    for (hdr, set) in &loops {
        let mut has_vec = false;
        let mut max_step = 0u64;
        for &bi in set {
            for instr in &equiv.blocks[bi].instrs {
                match instr.op {
                    MachineOp::Load { dst, .. }
                    | MachineOp::SimdBroadcast { dst, .. }
                    | MachineOp::SimdBroadcastConst { dst, .. }
                    | MachineOp::SimdShuffle { dst, .. }
                    | MachineOp::SimdPack { dst, .. }
                    | MachineOp::SimdFma { dst, .. }
                        if dst.class == RegClass::Vec =>
                    {
                        has_vec = true;
                    }
                    MachineOp::Alu {
                        kind: AluKind::Add,
                        dst,
                        lhs,
                        rhs: MachineOperand::Imm(step),
                        width_bits,
                    } => {
                        if width_bits > 64 || dst.class == RegClass::Vec {
                            has_vec = true;
                        }
                        if dst == lhs && step > 0 {
                            max_step = max_step.max(step as u64);
                        }
                    }
                    MachineOp::Alu {
                        dst, width_bits, ..
                    } if width_bits > 64 || dst.class == RegClass::Vec => {
                        has_vec = true;
                    }
                    _ => {}
                }
            }
        }
        let key = (has_vec, max_step.max(1), std::cmp::Reverse(*hdr));
        if best_key.is_none_or(|bk| key > bk) {
            best_key = Some(key);
            best_blocks = Some(set);
        }
    }
    count_uop_crossings_in_blocks(&equiv.blocks, best_blocks)
}

fn resolve_alias(aliases: &BTreeMap<PhysReg, PhysReg>, mut reg: PhysReg) -> PhysReg {
    for _ in 0..8 {
        let Some(&next) = aliases.get(&reg) else {
            break;
        };
        if next == reg {
            break;
        }
        reg = next;
    }
    reg
}

fn infer_loop_meta(lf: &LoweredFunction, header: usize, body: &BTreeSet<usize>) -> NaturalLoop {
    let hdr_id = lf.blocks[header].id;
    let mut aliases: BTreeMap<PhysReg, PhysReg> = BTreeMap::new();
    let mut latch_regs: Vec<PhysReg> = Vec::new();
    let mut all_add_steps: Vec<(PhysReg, PhysReg, u64)> = Vec::new();
    let mut buf_lanes: BTreeMap<u8, (u64, u64)> = BTreeMap::new();
    let mut has_vec = false;

    for &bi in body {
        let blk = &lf.blocks[bi];
        let mut last_cmp_lhs: Option<(PhysReg, PhysReg)> = None;
        for instr in &blk.instrs {
            if instr.class.is_vec() {
                has_vec = true;
            }
            let mem_lanes = |cls: SelectedClass| {
                if cls.is_vec() {
                    u64::from(cls.lanes().max(1))
                } else {
                    1
                }
            };
            let check_mem_op =
                |op: MachineOperand, cls: SelectedClass, map: &mut BTreeMap<u8, (u64, u64)>| {
                    if let MachineOperand::Mem { buf, .. } = op {
                        let e = map.entry(buf).or_default();
                        e.0 = e.0.saturating_add(mem_lanes(cls));
                    }
                };
            match &instr.op {
                LoweredOp::Mov { dst, src } => {
                    if let MachineOperand::Reg(sr) = *src {
                        aliases.insert(*dst, sr);
                    }
                    check_mem_op(*src, instr.class, &mut buf_lanes);
                }
                LoweredOp::Load { buf, vec_lanes, .. } => {
                    let e = buf_lanes.entry(*buf).or_default();
                    e.0 = e.0.saturating_add(u64::from((*vec_lanes).max(1)));
                }
                LoweredOp::LoadExtend { buf, lanes, .. } => {
                    let e = buf_lanes.entry(*buf).or_default();
                    e.0 = e.0.saturating_add(u64::from((*lanes).max(1)));
                }
                LoweredOp::Store { buf, vec_lanes, .. } => {
                    let e = buf_lanes.entry(*buf).or_default();
                    e.1 = e.1.saturating_add(u64::from((*vec_lanes).max(1)));
                }
                LoweredOp::StorePack { buf, lanes, .. } => {
                    let e = buf_lanes.entry(*buf).or_default();
                    e.1 = e.1.saturating_add(u64::from((*lanes).max(1)));
                }
                LoweredOp::Alu {
                    kind: AluKind::Add,
                    dst,
                    lhs,
                    rhs,
                    ..
                } => {
                    if let MachineOperand::Imm(step) = *rhs
                        && step > 0
                        && dst.class == RegClass::Gpr
                    {
                        all_add_steps.push((*dst, *lhs, step as u64));
                    }
                    check_mem_op(*rhs, instr.class, &mut buf_lanes);
                }
                LoweredOp::Alu { rhs, .. }
                | LoweredOp::Broadcast { src: rhs, .. }
                | LoweredOp::TrapIf { rhs, .. }
                | LoweredOp::SimdMulI64Lo32 { rhs, .. } => {
                    check_mem_op(*rhs, instr.class, &mut buf_lanes);
                }
                LoweredOp::Cmp { dst, lhs, rhs, .. } => {
                    last_cmp_lhs = Some((*dst, *lhs));
                    check_mem_op(*rhs, instr.class, &mut buf_lanes);
                }
                LoweredOp::CmpBranch {
                    lhs,
                    rhs,
                    target_block,
                    ..
                } => {
                    check_mem_op(*rhs, instr.class, &mut buf_lanes);
                    if *target_block == hdr_id {
                        latch_regs.push(*lhs);
                    }
                }
                LoweredOp::BranchIf {
                    cond, target_block, ..
                } => {
                    if *target_block == hdr_id
                        && let Some((cd, cl)) = last_cmp_lhs
                        && cd == *cond
                    {
                        latch_regs.push(cl);
                    }
                }
                _ => {}
            }
        }
    }

    let mut iv_step: Option<u64> = None;
    for lr in &latch_regs {
        let base_lr = resolve_alias(&aliases, *lr);
        for &(dst, lhs, step) in &all_add_steps {
            let base_dst = resolve_alias(&aliases, dst);
            let base_lhs = resolve_alias(&aliases, lhs);
            if dst == *lr || lhs == *lr || base_dst == base_lr || base_lhs == base_lr {
                iv_step = Some(iv_step.map_or(step, |prev| prev.max(step)));
            }
        }
    }
    if iv_step.is_none() {
        for &(dst, lhs, step) in &all_add_steps {
            if dst == lhs || resolve_alias(&aliases, dst) == lhs {
                iv_step = Some(iv_step.map_or(step, |prev| prev.max(step)));
            }
        }
    }

    let max_mem_lanes = buf_lanes
        .values()
        .map(|&(r, w)| r.max(w))
        .max()
        .unwrap_or(0);
    let e_iter = match (iv_step, max_mem_lanes) {
        (Some(step), m) if m > 0 => step.min(m).max(1),
        (Some(step), _) => step.max(1),
        (None, m) if m > 0 => m.max(1),
        (None, _) => 1,
    };
    NaturalLoop {
        header,
        blocks: body.clone(),
        e_iter,
        has_vec,
    }
}

pub(super) fn find_lowered_loops(lf: &LoweredFunction) -> Vec<NaturalLoop> {
    if lf.blocks.is_empty() {
        return Vec::new();
    }
    let block_ids: Vec<usize> = lf.blocks.iter().map(|b| b.id).collect();
    let raw = collect_natural_loops(lf.blocks.len(), &block_ids, |i| {
        let mut targets = Vec::new();
        let mut terminated = false;
        for instr in &lf.blocks[i].instrs {
            match instr.op {
                LoweredOp::BranchIf { target_block, .. }
                | LoweredOp::CmpBranch { target_block, .. } => targets.push(target_block),
                LoweredOp::Jump { target_block } => {
                    targets.push(target_block);
                    terminated = true;
                }
                LoweredOp::Ret { .. } => terminated = true,
                _ => {}
            }
        }
        (targets, terminated)
    });
    raw.into_iter()
        .map(|(hdr, body)| infer_loop_meta(lf, hdr, &body))
        .collect()
}

#[derive(Default)]
struct PipeAccum {
    alu: u64,
    fma: u64,
    load: u64,
    store: u64,
    shuf: u64,
    serial_mc: u64,
}

impl PipeAccum {
    fn add_instr(&mut self, instr: &LoweredInstr, model: CpuCostModel) {
        let cls = instr.class;
        let is_vec = cls.is_vec();
        let spec = model.spec;
        let is_512 = cls == SelectedClass::VecF32x16;
        let dp = u64::from(
            ((spec.native_vec_bits == 128 && is_vec && !is_512)
                || (is_512 && spec.double_pumped_512)) as u8
                + 1,
        );
        let has_mem_rhs = |op: MachineOperand| matches!(op, MachineOperand::Mem { .. });
        match &instr.op {
            LoweredOp::Load { .. } => self.load += 1000 * dp,
            LoweredOp::LoadExtend { .. } => {
                self.load += 1000 * dp;
                self.shuf += 500 * dp;
            }
            LoweredOp::Store { .. } => self.store += 1000 * dp,
            LoweredOp::StorePack { .. } => {
                self.shuf += 1500 * dp;
                self.store += 1000 * dp;
            }
            LoweredOp::Alu { kind, rhs, .. } => {
                if has_mem_rhs(*rhs) {
                    self.load += 1000 * dp;
                }
                let pat = IslePattern::Alu(*kind);
                let c = model.op_cost(cls, pat);
                if matches!(kind, AluKind::Div | AluKind::Rem | AluKind::FDiv) {
                    self.serial_mc += u64::from(c.latency) * 600;
                } else if matches!(kind, AluKind::Mul | AluKind::FMul) {
                    if is_vec && cls == SelectedClass::VecI64x4 {
                        self.fma += 3000;
                        self.alu += 2000;
                    } else {
                        self.fma += u64::from(c.rtp_tenths) * 100;
                    }
                } else if is_vec {
                    self.fma += u64::from(c.rtp_tenths) * 100;
                } else {
                    self.alu += u64::from(c.rtp_tenths) * 100;
                }
            }
            LoweredOp::SimdMulI64Lo32 { both_u32, rhs, .. } => {
                if has_mem_rhs(*rhs) {
                    self.load += 1000 * dp;
                }
                if *both_u32 {
                    self.fma += 1500 * dp;
                } else {
                    self.fma += 3000 * dp;
                    self.alu += 2500 * dp;
                }
            }
            LoweredOp::Fma { .. } => self.fma += 1000 * dp,
            LoweredOp::Unary { op, .. } => {
                if matches!(op, UnaryKind::FSqrt) {
                    self.serial_mc += 12_000;
                } else if is_vec {
                    self.fma += 500 * dp;
                } else {
                    self.alu += 500;
                }
            }
            LoweredOp::BarrettDiv { .. } => {
                if is_vec {
                    self.fma += 2000 * dp;
                    self.alu += 2000;
                } else {
                    self.alu += 4000;
                }
            }
            LoweredOp::MersenneRem { .. } => self.alu += if is_vec { 3000 * dp } else { 3000 },
            LoweredOp::Broadcast { src, .. } => {
                if has_mem_rhs(*src) {
                    self.load += 1000 * dp;
                }
                self.shuf += 1000 * dp;
            }
            LoweredOp::Shuffle { .. } => self.shuf += 1000 * dp,
            LoweredOp::SimdConstMask { .. } => {
                self.load += 1000;
                self.alu += 500 * dp;
            }
            LoweredOp::Select { .. } => {
                if is_vec {
                    self.shuf += 1000 * dp;
                } else {
                    self.alu += 500;
                }
            }
            LoweredOp::Cmp { rhs, .. } => {
                if has_mem_rhs(*rhs) {
                    self.load += 1000 * dp;
                }
                if is_vec {
                    self.fma += 500 * dp;
                } else {
                    self.alu += 300;
                }
            }
            LoweredOp::SimdHReduceSum { .. } => {
                self.shuf += 2000 * dp;
                self.fma += 2000 * dp;
            }
            LoweredOp::Mov { src, .. } => {
                if has_mem_rhs(*src) {
                    self.load += 1000;
                }
                self.alu += 250;
            }
            LoweredOp::SpillStore { .. } => self.store += 1000,
            LoweredOp::SpillLoad { .. } => self.load += 1000,
            LoweredOp::CmpBranch { rhs, .. } | LoweredOp::TrapIf { rhs, .. } => {
                if has_mem_rhs(*rhs) {
                    self.load += 1000;
                }
                self.alu += 300;
            }
            LoweredOp::Jump { .. } | LoweredOp::VZeroUpper => {}
            LoweredOp::Ret { .. } => self.alu += 300,
            LoweredOp::SliceLen { .. }
            | LoweredOp::Cast { .. }
            | LoweredOp::BranchIf { .. }
            | LoweredOp::BranchlessLsbXor { .. }
            | LoweredOp::Prefetch { .. }
            | LoweredOp::HostBarrier { .. } => self.alu += 300,
        }
    }

    fn total_mc(&self, model: CpuCostModel) -> u64 {
        let s = model.spec;
        let port_mc = (self.alu / u64::from(s.alu_ports.max(1)))
            .max(self.fma / u64::from(s.fma_pipes.max(1)))
            .max(self.load / u64::from(s.load_pipes.max(1)))
            .max(self.store / u64::from(s.store_pipes.max(1)))
            .max(self.shuf / u64::from(s.shuffle_pipes.max(1)));
        port_mc.saturating_add(self.serial_mc).max(1)
    }
}

fn block_mc_filtered(
    lf: &LoweredFunction,
    indices: &[usize],
    model: CpuCostModel,
    scalar_only: bool,
) -> u64 {
    let mut acc = PipeAccum::default();
    for &bi in indices {
        for instr in &lf.blocks[bi].instrs {
            if scalar_only && instr.class.is_vec() {
                continue;
            }
            acc.add_instr(instr, model);
        }
    }
    acc.total_mc(model)
}

/// Computes the purely intrinsic `CompiledPlanRank` over `(lf, encoded_bytes, uop_crossings, ctx, model)`.
#[must_use]
pub fn score_compiled_plan(
    lf: &LoweredFunction,
    encoded_bytes: usize,
    uop_crossings: u16,
    ctx: &SccCallContext,
    model: CpuCostModel,
) -> CompiledPlanRank {
    let loops = find_lowered_loops(lf);
    let (c_iter_mc, e_iter, c_pro_epi_mc, c_scalar_pro_mc, has_scalar_tail) = if loops.is_empty() {
        let all: Vec<usize> = (0..lf.blocks.len()).collect();
        let total = block_mc_filtered(lf, &all, model, false);
        let lanes = lf.packed_info.map_or(1, |p| u64::from(p.lanes.max(1)));
        (total, lanes, 0u64, 0u64, false)
    } else {
        let hot = loops
            .iter()
            .max_by_key(|lp| (lp.has_vec, lp.e_iter, std::cmp::Reverse(lp.header)))
            .expect("loops non-empty");
        let hot_vec: Vec<usize> = hot.blocks.iter().copied().collect();
        let mut loop_blocks = BTreeSet::new();
        for lp in &loops {
            loop_blocks.extend(lp.blocks.iter().copied());
        }
        let non_loop: Vec<usize> = (0..lf.blocks.len())
            .filter(|bi| !loop_blocks.contains(bi))
            .collect();
        let has_tail = hot.e_iter > 1 && loops.iter().any(|lp| lp.e_iter == 1);
        (
            block_mc_filtered(lf, &hot_vec, model, false).max(1000),
            hot.e_iter.max(1),
            block_mc_filtered(lf, &non_loop, model, false),
            block_mc_filtered(lf, &non_loop, model, true),
            has_tail,
        )
    };

    let iter_per_elem_mc = c_iter_mc.div_ceil(e_iter).max(1);
    // Hard CT Non-Interference Lock + fail-closed hint validation: CT functions and
    // poisoned trip-count distributions freeze on static `DEFAULT_ZIPF_TRIP_DIST`.
    let trip_dist =
        if ctx.secret_param_mask != 0 || crate::ir::validate_trip_dist(&ctx.trip_dist).is_err() {
            crate::ir::DEFAULT_ZIPF_TRIP_DIST
        } else {
            ctx.trip_dist
        };
    let mut expected_mc_zipf = 0u64;
    let mut worst_bucket_mc = 0u64;
    for &(trip_n, weight) in &trip_dist {
        if weight == 0 {
            continue;
        }
        let n_b = u64::from(trip_n.max(1));
        let pro = if has_scalar_tail && n_b < e_iter {
            c_scalar_pro_mc
        } else {
            c_pro_epi_mc
        };
        let c_b = iter_per_elem_mc.saturating_add(div_u64_exact(pro, n_b));
        expected_mc_zipf = expected_mc_zipf.saturating_add(u64::from(weight).saturating_mul(c_b));
        worst_bucket_mc = worst_bucket_mc.max(c_b);
    }

    CompiledPlanRank {
        has_hot_spill: lf.reg_map.hot_spills > 0,
        spills: lf.reg_map.spills,
        expected_mc_zipf,
        worst_bucket_mc,
        uop_window_crossings: uop_crossings,
        encoded_bytes,
        peak_vecs: lf.reg_map.peak_vecs.min(usize::from(u8::MAX)) as u8,
        peak_gprs: lf.reg_map.peak_gprs.min(usize::from(u8::MAX)) as u8,
        canonical_op_digest: canonical_op_digest(lf),
    }
}

fn div_u64_exact(num: u64, den: u64) -> u64 {
    debug_assert!(den > 0);
    let tz = den.trailing_zeros();
    let mut rem = num >> tz;
    let d = den >> tz;
    if d == 1 {
        return rem;
    }
    if d == 3 {
        return (((rem as u128) * 0xAAAA_AAAA_AAAA_AAABu128) >> 65) as u64;
    }
    if rem < d {
        return 0;
    }
    let max_shift = d.leading_zeros() - rem.leading_zeros();
    let mut q = 0u64;
    let mut shifted_d = d << max_shift;
    for _ in 0..=max_shift {
        q <<= 1;
        if rem >= shifted_d {
            rem -= shifted_d;
            q |= 1;
        }
        shifted_d >>= 1;
    }
    q
}
