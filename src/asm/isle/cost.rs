//! Microarchitectural latency, reciprocal-throughput, and port-pressure cost
//! models for declarative ISLE selection (`Zen2` default + 11-CPU `TargetCpu`).

use std::collections::BTreeSet;

use crate::asm::target::{CpuSpec, SgemmTileSchedule, TargetCpu};
use crate::ir::{AluKind, ArchProfile, BufAccess, ElemTy, Function, NodeId, Op, ValueDomain};

use super::patterns::{
    ISLE_RULES, IslePattern, IsleRule, RuleAction, SelectedClass, op_to_alu, rule_matches,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Zen2Cost {
    pub latency: u16,
    pub rtp_tenths: u16,
    pub ymm_ports: u8,
    pub bridge_tenths: u16,
}

pub type CpuOpCost = Zen2Cost;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuCostModel {
    pub cpu: TargetCpu,
    pub spec: &'static CpuSpec,
}

const fn zc(latency: u16, rtp_tenths: u16, ymm_ports: u8, bridge_tenths: u16) -> Zen2Cost {
    Zen2Cost {
        latency,
        rtp_tenths,
        ymm_ports,
        bridge_tenths,
    }
}

fn select_min_cost<T: Copy>(cands: &[T], mut score: impl FnMut(T) -> Option<u32>) -> Option<T> {
    let mut best: Option<(T, u32)> = None;
    for &c in cands {
        if let Some(s) = score(c)
            && best.is_none_or(|(_, bs)| s < bs)
        {
            best = Some((c, s));
        }
    }
    best.map(|(c, _)| c)
}

impl CpuCostModel {
    #[must_use]
    pub const fn new(cpu: TargetCpu) -> Self {
        Self {
            cpu,
            spec: cpu.spec(),
        }
    }

    #[must_use]
    pub const fn zen2() -> Self {
        Self::new(TargetCpu::Zen2)
    }

    #[must_use]
    pub const fn sgemm_schedule(self) -> SgemmTileSchedule {
        self.spec.sgemm_schedule()
    }

    #[must_use]
    pub const fn op_cost(self, class: SelectedClass, pattern: IslePattern) -> CpuOpCost {
        let base = zen2_op_cost(class, pattern);
        if matches!(self.cpu, TargetCpu::Zen2) || !class.is_vec() {
            return base;
        }
        let is_512 = matches!(class, SelectedClass::VecF32x16);
        let dp = (self.spec.native_vec_bits == 128 && !is_512)
            || (is_512 && self.spec.double_pumped_512);
        let scale = if dp { 2 } else { 1 };
        let bonus = if self.spec.load_pipes >= 4 && matches!(pattern, IslePattern::Load) {
            1
        } else {
            0
        };
        let rtp = base.rtp_tenths.saturating_mul(scale).saturating_sub(bonus);
        let ports = if dp {
            base.ymm_ports.saturating_mul(2)
        } else {
            base.ymm_ports
        };
        zc(base.latency, rtp, ports, base.bridge_tenths)
    }

    #[must_use]
    pub fn score_simd_candidate_for_profile(
        self,
        func: &Function,
        nodes: &[NodeId],
        out_ty: ElemTy,
        lanes: usize,
        class: SelectedClass,
        profile: ArchProfile,
    ) -> Option<u32> {
        score_simd_inner(func, nodes, out_ty, lanes, class, profile, self)
    }

    #[must_use]
    pub fn score_simd_candidate(
        self,
        func: &Function,
        nodes: &[NodeId],
        out_ty: ElemTy,
        lanes: usize,
        class: SelectedClass,
    ) -> Option<u32> {
        self.score_simd_candidate_for_profile(
            func,
            nodes,
            out_ty,
            lanes,
            class,
            self.spec.arch_profile(),
        )
    }

    #[must_use]
    pub fn select_best_simd_class_for_profile(
        self,
        func: &Function,
        nodes: &[NodeId],
        out_ty: ElemTy,
        lanes: usize,
        cands: &[SelectedClass],
        profile: ArchProfile,
    ) -> Option<SelectedClass> {
        select_min_cost(cands, |c| {
            self.score_simd_candidate_for_profile(func, nodes, out_ty, lanes, c, profile)
        })
    }

    #[must_use]
    pub fn select_best_simd_class(
        self,
        func: &Function,
        nodes: &[NodeId],
        out_ty: ElemTy,
        lanes: usize,
        cands: &[SelectedClass],
    ) -> Option<SelectedClass> {
        self.select_best_simd_class_for_profile(
            func,
            nodes,
            out_ty,
            lanes,
            cands,
            self.spec.arch_profile(),
        )
    }

    #[must_use]
    pub fn score_loop_lowering_for_profile(
        self,
        func: &Function,
        body_nodes: &[NodeId],
        in_ty: ElemTy,
        out_ty: ElemTy,
        cand: LoopCandidate,
        profile: ArchProfile,
    ) -> Option<u32> {
        score_loop_inner(func, body_nodes, in_ty, out_ty, cand, profile, self)
    }

    #[must_use]
    pub fn score_loop_lowering(
        self,
        func: &Function,
        body_nodes: &[NodeId],
        in_ty: ElemTy,
        out_ty: ElemTy,
        cand: LoopCandidate,
    ) -> Option<u32> {
        self.score_loop_lowering_for_profile(
            func,
            body_nodes,
            in_ty,
            out_ty,
            cand,
            self.spec.arch_profile(),
        )
    }

    #[must_use]
    pub fn select_best_loop_class_for_profile(
        self,
        func: &Function,
        body_nodes: &[NodeId],
        in_ty: ElemTy,
        out_ty: ElemTy,
        cands: &[LoopCandidate],
        profile: ArchProfile,
    ) -> Option<LoopCandidate> {
        select_min_cost(cands, |c| {
            self.score_loop_lowering_for_profile(func, body_nodes, in_ty, out_ty, c, profile)
        })
    }

    #[must_use]
    pub fn select_best_loop_class(
        self,
        func: &Function,
        body_nodes: &[NodeId],
        in_ty: ElemTy,
        out_ty: ElemTy,
        cands: &[LoopCandidate],
    ) -> Option<LoopCandidate> {
        self.select_best_loop_class_for_profile(
            func,
            body_nodes,
            in_ty,
            out_ty,
            cands,
            self.spec.arch_profile(),
        )
    }
}

impl Zen2Cost {
    #[must_use]
    pub const fn score(self) -> u32 {
        (self.latency as u32) * 10 + (self.rtp_tenths as u32) + (self.bridge_tenths as u32)
    }
}

#[must_use]
pub const fn zen2_op_cost(class: SelectedClass, pattern: IslePattern) -> Zen2Cost {
    use IslePattern as IP;
    use SelectedClass as SC;
    match (class, pattern) {
        (SC::Scalar32 | SC::Scalar64, IP::Alu(AluKind::Mul)) => zc(3, 10, 0, 0),
        (SC::Scalar32 | SC::Scalar64, IP::Alu(AluKind::Div | AluKind::Rem)) => zc(20, 120, 0, 0),
        (SC::Scalar32 | SC::Scalar64, _) => zc(1, 3, 0, 0),
        (SC::VecI64x4, IP::Alu(AluKind::Mul)) => zc(10, 30, 2, 0),
        (SC::VecI32x8 | SC::VecI16x16, IP::Alu(AluKind::Mul)) => zc(5, 10, 1, 0),
        (_, IP::LoadNarrowExtend) => zc(1, 10, 1, 12),
        (_, IP::StoreNarrowPack) => zc(2, 15, 1, 18),
        (_, IP::Shuffle) => zc(2, 10, 1, 0),
        (SC::VecF32x8 | SC::VecF64x4, IP::Fma) => zc(4, 5, 1, 0),
        (SC::VecF32x16, IP::Fma) => zc(4, 5, 2, 0),
        (SC::VecF32x8 | SC::VecF64x4, IP::Alu(AluKind::Div | AluKind::FDiv)) => zc(11, 45, 1, 0),
        (SC::VecF32x16, IP::Alu(AluKind::Div | AluKind::FDiv)) => zc(11, 45, 2, 0),
        (_, IP::Select) => zc(1, 8, 1, 0),
        (_, IP::BarrettDiv) => zc(7, 20, 2, 0),
        (_, IP::MersenneRem) => zc(3, 10, 1, 0),
        (_, IP::ShiftVar) => zc(1, 10, 1, 0),
        _ => zc(1, 5, 1, 0),
    }
}

#[must_use]
pub fn op_cost_pattern(op: &Op) -> IslePattern {
    use IslePattern as IP;
    if let Some((ak, _, _)) = op_to_alu(op) {
        return IP::Alu(ak);
    }
    match op {
        Op::Load { .. } => IP::Load,
        Op::Store { .. } => IP::Store,
        Op::Abs(..) => IP::Alu(AluKind::Abs),
        Op::Cmp(..) => IP::Cmp,
        Op::Select { .. } => IP::Select,
        Op::Cast { .. } => IP::Cast,
        Op::Fma(..) => IP::Fma,
        Op::FSqrt(..) => IP::FSqrt,
        Op::BarrettDiv { .. } => IP::BarrettDiv,
        Op::MersenneRem { .. } => IP::MersenneRem,
        Op::Broadcast { .. } => IP::Broadcast,
        Op::Shuffle { .. } => IP::Shuffle,
        Op::NarrowPack { .. } => IP::NarrowPack,
        _ => IP::Const,
    }
}

fn check_vec_profile(class: SelectedClass, profile: ArchProfile) -> Option<()> {
    if !class.is_vec()
        || (class == SelectedClass::VecF32x16 && !matches!(profile, ArchProfile::X86_64Avx512))
    {
        return None;
    }
    matches!(
        profile,
        ArchProfile::X86_64Avx2
            | ArchProfile::X86_64Avx512
            | ArchProfile::Aarch64Neon
            | ArchProfile::Wasm32Simd128
    )
    .then_some(())
}

#[must_use]
pub fn score_simd_candidate(
    func: &Function,
    nodes: &[NodeId],
    out_ty: ElemTy,
    lanes: usize,
    class: SelectedClass,
    profile: ArchProfile,
) -> Option<u32> {
    score_simd_inner(
        func,
        nodes,
        out_ty,
        lanes,
        class,
        profile,
        CpuCostModel::zen2(),
    )
}

fn score_simd_inner(
    func: &Function,
    nodes: &[NodeId],
    out_ty: ElemTy,
    lanes: usize,
    class: SelectedClass,
    profile: ArchProfile,
    model: CpuCostModel,
) -> Option<u32> {
    check_vec_profile(class, profile)?;
    let chunk = if class == SelectedClass::VecU8x32 {
        lanes.min(32).max(1)
    } else {
        usize::from(class.lanes())
    };
    let num_chunks = lanes.div_ceil(chunk) as u32;
    let dag_score = nodes.iter().fold(0u32, |acc, &nid| {
        acc.saturating_add(
            model
                .op_cost(class, op_cost_pattern(&func.nodes[nid].op))
                .score(),
        )
    });
    let in_u8 = func
        .bufs
        .iter()
        .all(|b| matches!(b.elem_ty, ElemTy::U8 | ElemTy::I8));
    let ext = if in_u8 && class == SelectedClass::VecI16x16 {
        model.op_cost(class, IslePattern::LoadNarrowExtend).score()
    } else {
        0
    };
    let pack = if (class == SelectedClass::VecI16x16 && matches!(out_ty, ElemTy::U8 | ElemTy::I8))
        || (class == SelectedClass::VecI64x4 && matches!(out_ty, ElemTy::I32 | ElemTy::U32))
    {
        model.op_cost(class, IslePattern::StoreNarrowPack).score()
    } else {
        0
    };
    Some(num_chunks.saturating_mul(dag_score + ext + pack))
}

#[must_use]
pub fn select_best_simd_class(
    func: &Function,
    nodes: &[NodeId],
    out_ty: ElemTy,
    lanes: usize,
    cands: &[SelectedClass],
    profile: ArchProfile,
) -> Option<SelectedClass> {
    select_min_cost(cands, |c| {
        score_simd_candidate(func, nodes, out_ty, lanes, c, profile)
    })
}

#[must_use]
pub fn select_rule_with_cost(
    pattern: IslePattern,
    domain: ValueDomain,
    discharged: bool,
    profile: ArchProfile,
) -> Option<(&'static IsleRule, Zen2Cost)> {
    let mut best: Option<(&'static IsleRule, Zen2Cost)> = None;
    for rule in ISLE_RULES {
        if !rule_matches(rule, pattern, domain, discharged, profile) {
            continue;
        }
        let class = match rule.action {
            RuleAction::EmitVecU8x32 => SelectedClass::VecU8x32,
            RuleAction::EmitVecI16x16 => SelectedClass::VecI16x16,
            RuleAction::EmitVecI32x8 => SelectedClass::VecI32x8,
            RuleAction::EmitVecI64x4 => SelectedClass::VecI64x4,
            RuleAction::EmitVecF32x8 => SelectedClass::VecF32x8,
            RuleAction::EmitVecF32x16 => SelectedClass::VecF32x16,
            _ => SelectedClass::Scalar64,
        };
        let cost = zen2_op_cost(class, pattern);
        if best.is_none_or(|(br, bc)| {
            rule.priority > br.priority
                || (rule.priority == br.priority && cost.score() < bc.score())
        }) {
            best = Some((rule, cost));
        }
    }
    best
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopCandidate {
    pub class: SelectedClass,
    pub unroll: u8,
}

#[derive(Clone, Copy, Default)]
struct Zen2Ports {
    alu: u32,
    fma: u32,
    load: u32,
    store: u32,
    shuf: u32,
    blend: u32,
    serial_mc: u32,
}

impl Zen2Ports {
    fn bottleneck_mc(self, spec: &CpuSpec, double_pump: bool) -> u32 {
        let p = if double_pump { 2000u32 } else { 1000u32 };
        let div = |u: u32, mul: u32, pipes: u8| u.saturating_mul(mul) / u32::from(pipes).max(1);
        div(self.alu, 1000, spec.alu_ports)
            .max(div(self.fma, p, spec.fma_pipes))
            .max(div(self.load, p, spec.load_pipes))
            .max(div(self.store, p, spec.store_pipes))
            .max(div(self.shuf, p, spec.shuffle_pipes))
            .max(div(self.blend, p, spec.shuffle_pipes))
            .max(self.serial_mc)
    }

    fn scale_vec(self, eff: u32, chunks: u32) -> Self {
        let sc = |u: u32| {
            if u == 0 {
                0
            } else {
                u.div_ceil(eff).saturating_mul(chunks)
            }
        };
        Self {
            alu: sc(self.alu),
            fma: sc(self.fma),
            load: sc(self.load),
            store: sc(self.store),
            shuf: sc(self.shuf),
            blend: sc(self.blend),
            serial_mc: self.serial_mc,
        }
    }
}

fn max_buf_stores(func: &Function, nodes: &[NodeId]) -> u32 {
    let mut by_buf = [0u32; 16];
    let mut best = 0u32;
    for &nid in nodes {
        if let Op::Store { buf, .. } = func.nodes[nid].op
            && let Some(slot) = by_buf.get_mut(usize::from(buf))
        {
            *slot = slot.saturating_add(1);
            best = best.max(*slot);
        }
    }
    best
}

fn estimate_dag_elems(func: &Function, body_nodes: &[NodeId], has_theta: bool) -> u32 {
    let m = max_buf_stores(func, body_nodes);
    if m > 0 {
        return m;
    }
    if !has_theta {
        let rm = max_buf_stores(func, &func.regions[func.root_region].nodes);
        if rm > 0 {
            return rm;
        }
        if let Some(len) = func.bufs.iter().filter_map(|b| b.known_len()).max() {
            return (len as u32).max(1);
        }
    }
    1
}

fn count_broadcast_consts(func: &Function, body_nodes: &[NodeId]) -> u32 {
    let mut ints = BTreeSet::new();
    let mut f32s = BTreeSet::new();
    let mut rec = |id: NodeId| {
        if let Some(n) = func.nodes.get(id) {
            match n.op {
                Op::ConstInt(c) => {
                    ints.insert(c);
                }
                Op::ConstF32(f) => {
                    f32s.insert(f);
                }
                Op::ConstF64(f) => {
                    ints.insert(f as i64);
                }
                _ => {}
            }
        }
    };
    let mut ops = Vec::new();
    for &nid in body_nodes {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        match node.op {
            Op::Load { .. }
            | Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::ConstF64(_)
            | Op::MemInit
            | Op::Theta { .. }
            | Op::Gamma { .. } => {}
            Op::Store { val, .. } => rec(val),
            Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
                rec(a);
                if !matches!(func.nodes.get(b).map(|n| &n.op), Some(Op::ConstInt(s)) if (0..64).contains(s))
                {
                    rec(b);
                }
            }
            _ => {
                ops.clear();
                node.op.operands(&mut ops);
                ops.iter().for_each(|&id| rec(id));
            }
        }
    }
    (ints.len() + f32s.len()) as u32
}

fn check_capacity(
    func: &Function,
    body_nodes: &[NodeId],
    cand: LoopCandidate,
    has_theta: bool,
    dag_elems: u32,
    spec: &CpuSpec,
) -> Option<()> {
    let unroll = u32::from(cand.unroll.max(1));
    let buf_gprs = func.bufs.len() as u32;
    let sc_params = func.params.iter().filter(|p| p.buf.is_none()).count() as u32;
    let loop_gprs = if has_theta { 3 } else { 0 };
    let work_gprs = if !cand.class.is_vec() {
        if dag_elems >= 4 {
            unroll
        } else {
            unroll.min(4)
        }
    } else {
        1
    };
    if buf_gprs + sc_params + loop_gprs + work_gprs > 13 {
        return None;
    }
    if cand.class.is_vec()
        && count_broadcast_consts(func, body_nodes).min(4) + unroll * 2
            > u32::from(spec.num_vec_regs.saturating_sub(2))
    {
        return None;
    }
    let pages: u32 = func
        .bufs
        .iter()
        .map(|b| {
            let elems = if !has_theta {
                b.known_len().unwrap_or(16)
            } else {
                (dag_elems as usize).saturating_mul(unroll as usize)
            };
            let p = (elems * usize::from(b.elem_ty.bytes())).div_ceil(4096);
            (if has_theta { p.max(1) } else { p }) as u32
        })
        .sum();
    (pages <= (spec.l1d_bytes / 512) as u32).then_some(())
}

fn accum_ports(
    func: &Function,
    body_nodes: &[NodeId],
    class: SelectedClass,
    miss: u32,
) -> Zen2Ports {
    let is_vec = class.is_vec();
    let mut p = Zen2Ports {
        store: miss,
        ..Zen2Ports::default()
    };
    for &nid in body_nodes {
        match func.nodes[nid].op {
            Op::Store { .. } => p.store += 1,
            Op::Load { .. } => p.load += 1,
            Op::Fma(..) | Op::FSqrt(..) => p.fma += if is_vec { 1 } else { 2 },
            Op::Mul(..) if !is_vec => p.fma += 1,
            Op::Mul(..) if class == SelectedClass::VecI64x4 => {
                p.fma += 3;
                p.alu += 4;
            }
            Op::Mul(..) => p.fma += 2,
            Op::MersenneRem { .. } => p.alu += 8,
            Op::BarrettDiv { .. } if is_vec => {
                p.fma += 2;
                p.alu += 2;
            }
            Op::BarrettDiv { .. } => p.alu += 6,
            Op::Div(..) | Op::Rem(..) => p.serial_mc += 12_000,
            Op::Select { .. } if is_vec => p.blend += 1,
            Op::Select { .. } | Op::Cmp(..) | Op::Abs(..) | Op::Min(..) | Op::Max(..)
                if !is_vec =>
            {
                p.alu += 2
            }
            Op::Shuffle { .. } | Op::Broadcast { .. } if is_vec => p.shuf += 1,
            Op::NarrowPack { .. } if is_vec => p.shuf += 2,
            Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::ConstF64(_)
            | Op::MemInit
            | Op::Cast { .. } => {}
            _ => p.alu += 1,
        }
    }
    p
}

/// Scores a loop lowering candidate for `(profile, cpu)`.
#[must_use]
pub fn score_loop_lowering_for_profile(
    func: &Function,
    body_nodes: &[NodeId],
    in_ty: ElemTy,
    out_ty: ElemTy,
    cand: LoopCandidate,
    profile: ArchProfile,
    cpu: TargetCpu,
) -> Option<u32> {
    score_loop_inner(
        func,
        body_nodes,
        in_ty,
        out_ty,
        cand,
        profile,
        CpuCostModel::new(cpu),
    )
}

#[must_use]
pub fn score_loop_lowering(
    func: &Function,
    body_nodes: &[NodeId],
    in_ty: ElemTy,
    out_ty: ElemTy,
    cand: LoopCandidate,
    profile: ArchProfile,
) -> Option<u32> {
    score_loop_lowering_for_profile(
        func,
        body_nodes,
        in_ty,
        out_ty,
        cand,
        profile,
        TargetCpu::Zen2,
    )
}

fn score_loop_inner(
    func: &Function,
    body_nodes: &[NodeId],
    in_ty: ElemTy,
    out_ty: ElemTy,
    cand: LoopCandidate,
    profile: ArchProfile,
    model: CpuCostModel,
) -> Option<u32> {
    let spec = model.spec;
    let unroll = u32::from(cand.unroll.max(1));
    let has_theta = func.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. }));
    let has_dyn = func.bufs.iter().any(|b| b.known_len().is_none());
    let dag_elems = estimate_dag_elems(func, body_nodes, has_theta);
    check_capacity(func, body_nodes, cand, has_theta, dag_elems, spec)?;

    let mut body_stores = 0u32;
    let mut narrow_cast = false;
    let mut wide_sh_mul = false;
    for &nid in body_nodes {
        match func.nodes[nid].op {
            Op::Store { .. } => body_stores += 1,
            Op::Cast { to, .. } if to.bits() < in_ty.bits() => narrow_cast = true,
            Op::Shl(_, b) | Op::Shr(_, b) | Op::Ushr(_, b) => {
                wide_sh_mul |= !matches!(func.nodes[b].op, Op::ConstInt(s) if s < 16);
            }
            Op::Mul(..) => wide_sh_mul = true,
            _ => {}
        }
    }
    let out_bufs = func
        .bufs
        .iter()
        .filter(|b| b.access != BufAccess::ReadOnly)
        .count()
        .max(1) as u32;
    let miss_stores = if body_stores == 0 {
        dag_elems.saturating_mul(out_bufs)
    } else {
        0
    };
    let sp = accum_ports(func, body_nodes, cand.class, miss_stores);

    if !cand.class.is_vec() {
        let oh = if has_theta { 800 / unroll } else { 0 } + if unroll > 4 { 150 } else { 0 };
        return Some((sp.bottleneck_mc(spec, false) / dag_elems).saturating_add(oh));
    }

    check_vec_profile(cand.class, profile)?;
    if u32::from(in_ty.bits()) > u32::from(cand.class.lane_bits())
        && (wide_sh_mul || in_ty.bits() == 64)
    {
        return None;
    }

    let lane_w = u32::from(cand.class.lanes()).max(1);
    let chunks = dag_elems.div_ceil(lane_w).max(1);
    let eff = dag_elems.max(lane_w);
    let mut vp = sp.scale_vec(eff, chunks);
    let (in_b, out_b) = (in_ty.bits(), out_ty.bits());
    if u32::from(in_b) < u32::from(cand.class.lane_bits()) {
        vp.shuf += chunks;
    }
    if in_b == 64 && out_b <= 16 && (narrow_cast || cand.class == SelectedClass::VecI64x4) {
        let pg = dag_elems.div_ceil(8).max(1);
        vp.shuf += pg * 4;
        vp.store = pg;
    } else if in_b > out_b {
        let pg = dag_elems.div_ceil(8).max(1);
        vp.shuf += pg * 2;
        vp.store = vp.store.min(pg).max(1);
    }
    let is_512 = cand.class == SelectedClass::VecF32x16;
    let dp = (spec.native_vec_bits == 128 && !is_512) || (is_512 && spec.double_pumped_512);
    let elem_mc = vp.bottleneck_mc(spec, dp) / eff;
    let loop_oh = if has_theta { 250 / unroll } else { 0 };
    let trip = if !has_theta && !has_dyn {
        func.bufs
            .iter()
            .filter_map(|b| b.known_len())
            .max()
            .unwrap_or(16)
            .max(1) as u32
    } else {
        1024
    };
    let startup = (if has_theta { 4500u32 } else { 2000u32 })
        .saturating_add(count_broadcast_consts(func, body_nodes).min(4) * 500)
        / trip;
    Some(elem_mc.saturating_add(loop_oh).saturating_add(startup))
}

/// Selects the lowest-cost loop candidate for `(profile, cpu)`.
#[must_use]
pub fn select_best_loop_class_for_profile(
    func: &Function,
    body_nodes: &[NodeId],
    in_ty: ElemTy,
    out_ty: ElemTy,
    cands: &[LoopCandidate],
    profile: ArchProfile,
    cpu: TargetCpu,
) -> Option<LoopCandidate> {
    select_min_cost(cands, |c| {
        score_loop_lowering_for_profile(func, body_nodes, in_ty, out_ty, c, profile, cpu)
    })
}

#[must_use]
pub fn select_best_loop_class(
    func: &Function,
    body_nodes: &[NodeId],
    in_ty: ElemTy,
    out_ty: ElemTy,
    cands: &[LoopCandidate],
    profile: ArchProfile,
) -> Option<LoopCandidate> {
    select_best_loop_class_for_profile(
        func,
        body_nodes,
        in_ty,
        out_ty,
        cands,
        profile,
        TargetCpu::Zen2,
    )
}
