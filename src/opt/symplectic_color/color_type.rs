#![forbid(unsafe_code)]

//! Eight-axis color typing over RVSDG functions in the strict minimization
//! cube `Z>=0^8` (lower is strictly better on every axis).

use crate::ir::host_effect::{self as he, is_gpu_intrinsic_tag, GPU_TAG_TG_BARRIER};
use crate::ir::lattice::{NodeId, RegionId};
use crate::ir::rvsdg::{ElemTy, Function, Op, RegionKind};

use super::isa_words::{select_8word_basis, IsaId, IsaWord, IsaWordBasis};

/// Eight orthogonal minimization axes of the color-type cube `Z>=0^8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ColorAxis {
    LaneWaste = 0,
    RegPressure = 1,
    PortImbalance = 2,
    MemContention = 3,
    Divergence = 4,
    LatencyDepth = 5,
    CodeFootprint = 6,
    ProofGap = 7,
}

/// Strict minimization vector in `Z>=0^8`: lower is strictly better on all 8 axes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ColorVec(pub [u64; 8]);

impl ColorVec {
    /// All-zero ideal origin vector.
    pub const ZERO: Self = Self([0; 8]);

    /// Strict Pareto dominance: `<=` on all 8 axes and `<` on at least one.
    #[must_use]
    pub fn dominates(&self, other: &Self) -> bool {
        let mut strict = false;
        let mut i = 0usize;
        while i < 8 {
            if self.0[i] > other.0[i] {
                return false;
            }
            if self.0[i] < other.0[i] {
                strict = true;
            }
            i += 1;
        }
        strict
    }

    /// Saturating L1 sum across all 8 axes for deterministic tie-breaking.
    #[must_use]
    pub fn scalar_l1(&self) -> u64 {
        let mut acc = 0u64;
        let mut i = 0usize;
        while i < 8 {
            acc = acc.saturating_add(self.0[i]);
            i += 1;
        }
        acc
    }

    /// Componentwise saturating addition.
    #[must_use]
    pub fn add_sat(&self, other: &Self) -> Self {
        let mut out = [0u64; 8];
        let mut i = 0usize;
        while i < 8 {
            out[i] = self.0[i].saturating_add(other.0[i]);
            i += 1;
        }
        Self(out)
    }

    /// Canonical lowercase names indexed by `ColorAxis as usize`.
    #[must_use]
    pub const fn axis_names() -> [&'static str; 8] {
        [
            "lane_waste",
            "reg_pressure",
            "port_imbalance",
            "mem_contention",
            "divergence",
            "latency_depth",
            "code_footprint",
            "proof_gap",
        ]
    }

    /// Reads the value on `axis`.
    #[must_use]
    pub const fn get(&self, axis: ColorAxis) -> u64 {
        self.0[axis as usize]
    }

    /// Updates the value on `axis`.
    pub fn set(&mut self, axis: ColorAxis, val: u64) {
        self.0[axis as usize] = val;
    }
}

/// Per-node color assignment paired with its classified ISA micro-word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColoredNode {
    pub node: NodeId,
    pub region: RegionId,
    pub word: IsaWord,
    pub color: ColorVec,
    pub is_effectful: bool,
}

/// Full color-typed view of an RVSDG function projected onto one target ISA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColoredFunction {
    pub fn_name: String,
    pub isa: IsaId,
    pub nodes: Vec<ColoredNode>,
    pub word_hist: [u32; 24],
    pub total_color: ColorVec,
    pub basis: IsaWordBasis,
    pub max_loop_depth: u32,
    pub has_gpu_ops: bool,
}

fn is_vector_node_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. }
    )
}

fn is_vector_fed(func: &Function, nid: NodeId) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    let mut ops = Vec::with_capacity(4);
    node.op.operands(&mut ops);
    ops.iter()
        .any(|&src| func.nodes.get(src).is_some_and(|n| is_vector_node_op(&n.op)))
}

fn classify_gpu_tag(op_tag: u16) -> Option<IsaWord> {
    match op_tag {
        he::GPU_TAG_FRSQRT32
        | he::GPU_TAG_FEXP32
        | he::GPU_TAG_FLOG32
        | he::GPU_TAG_FSIN32
        | he::GPU_TAG_FCOS32 => Some(IsaWord::FTranscend),
        he::GPU_TAG_SIMD_SUM_U32
        | he::GPU_TAG_SIMD_SUM_F32
        | he::GPU_TAG_SIMD_MAX_F32
        | he::GPU_TAG_SIMD_MIN_F32
        | he::GPU_TAG_SIMD_PREFIX_SUM_U32
        | he::GPU_TAG_SIMD_BALLOT => Some(IsaWord::SimdReduce),
        he::GPU_TAG_SIMD_BROADCAST | he::GPU_TAG_SIMD_SHUFFLE_XOR => Some(IsaWord::SimdShuffle),
        he::GPU_TAG_TG_BARRIER => Some(IsaWord::TgBarrier),
        he::GPU_TAG_TG_LOAD_U32 | he::GPU_TAG_TG_LOAD_F32 => Some(IsaWord::TgLoad),
        he::GPU_TAG_TG_STORE_U32 | he::GPU_TAG_TG_STORE_F32 => Some(IsaWord::TgStore),
        he::GPU_TAG_ATOMIC_ADD_U32
        | he::GPU_TAG_ATOMIC_SUB_U32
        | he::GPU_TAG_ATOMIC_MAX_U32
        | he::GPU_TAG_ATOMIC_MIN_U32
        | he::GPU_TAG_ATOMIC_XCHG_U32
        | he::GPU_TAG_ATOMIC_ADD_F32
        | he::GPU_TAG_TG_ATOMIC_ADD_U32
        | he::GPU_TAG_TG_ATOMIC_MAX_U32
        | he::GPU_TAG_TG_ATOMIC_MIN_U32
        | he::GPU_TAG_TG_ATOMIC_ADD_F32 => Some(IsaWord::AtomicRmw),
        _ => None,
    }
}

/// Maps a concrete RVSDG node `nid` to its canonical `IsaWord`, or `None` for
/// structural/meta nodes that emit no machine operation.
#[must_use]
pub fn classify_rvsdg_op_to_word(func: &Function, nid: NodeId) -> Option<IsaWord> {
    let node = func.nodes.get(nid)?;
    let vec_fed = is_vector_fed(func, nid);
    let pick = |v, s| Some(if vec_fed { v } else { s });
    match &node.op {
        Op::RegionArg { .. }
        | Op::ConstInt(_)
        | Op::ConstF32(_)
        | Op::ConstF64(_)
        | Op::MemInit
        | Op::BufPtr(_)
        | Op::SliceLen(_)
        | Op::Project { .. } => None,
        Op::Gamma { .. } | Op::Theta { .. } => Some(IsaWord::CtrlBranch),
        Op::Load { .. } => Some(IsaWord::VecLoad),
        Op::Store { .. } | Op::Alloc { .. } | Op::Free { .. } | Op::Init { .. } | Op::CheckGen { .. } => {
            Some(IsaWord::VecStore)
        }
        Op::BoundsCheck { .. } | Op::SafetyAssert { .. } => Some(IsaWord::ScalarCmp),
        Op::HostEffect { op_tag, .. } => Some(classify_gpu_tag(*op_tag).unwrap_or(IsaWord::CtrlBranch)),
        Op::Add(..) | Op::Sub(..) => pick(IsaWord::VecAdd, IsaWord::ScalarAlu),
        Op::Mul(..) => pick(IsaWord::VecMul, IsaWord::ScalarMul),
        Op::Div(..) | Op::Rem(..) => Some(IsaWord::ScalarDivMod),
        Op::BitAnd(..) | Op::BitOr(..) | Op::BitXor(..) | Op::BitNot(..) => {
            pick(IsaWord::VecBitwise, IsaWord::ScalarAlu)
        }
        Op::Shl(..) | Op::Shr(..) | Op::Ushr(..) => pick(IsaWord::VecShift, IsaWord::ScalarAlu),
        Op::Neg(..) | Op::Popcnt(..) | Op::Tzcnt(..) | Op::Lzcnt(..) | Op::Cast { .. } | Op::Abs(..) => {
            Some(IsaWord::ScalarAlu)
        }
        Op::Cmp(..) => pick(IsaWord::VecEqScan, IsaWord::ScalarCmp),
        Op::Select { .. } | Op::Min(..) | Op::Max(..) => Some(IsaWord::BranchlessSelect),
        Op::Fma(..) => Some(IsaWord::VecFma),
        Op::FSqrt(..) => Some(IsaWord::FTranscend),
        Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. } => Some(IsaWord::VecShuffle),
        Op::BarrettDiv { .. } | Op::MersenneRem { .. } => Some(IsaWord::BarrettShoup),
    }
}

fn compute_region_loop_depths(func: &Function) -> (Vec<u32>, u32) {
    let n = func.regions.len();
    let mut depths = vec![0u32; n];
    let mut max_depth = 0u32;
    for r in 0..n {
        let mut depth = 0u32;
        let mut cur = Some(r);
        let mut steps = 0usize;
        while let Some(rid) = cur {
            if steps >= n {
                break;
            }
            steps += 1;
            let Some(reg) = func.regions.get(rid) else {
                break;
            };
            if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
                depth = depth.saturating_add(1);
            }
            cur = reg.parent;
        }
        depths[r] = depth;
        if depth > max_depth {
            max_depth = depth;
        }
    }
    (depths, max_depth)
}

fn collect_region_preorder(func: &Function, rid: RegionId, visited: &mut [bool], out: &mut Vec<NodeId>) {
    if rid >= func.regions.len() || visited[rid] {
        return;
    }
    visited[rid] = true;
    let reg = &func.regions[rid];
    for &arg in &reg.arguments {
        out.push(arg);
    }
    for &nid in &reg.nodes {
        out.push(nid);
        if let Some(node) = func.nodes.get(nid) {
            match &node.op {
                Op::Gamma { branches, .. } => {
                    for &br in branches {
                        collect_region_preorder(func, br, visited, out);
                    }
                }
                Op::Theta { body, .. } => {
                    collect_region_preorder(func, *body, visited, out);
                }
                _ => {}
            }
        }
    }
}

fn compute_live_pressure(func: &Function) -> Vec<u32> {
    let n = func.nodes.len();
    let mut rem_uses = vec![0u32; n];
    let mut ops = Vec::with_capacity(4);
    for node in &func.nodes {
        ops.clear();
        node.op.operands(&mut ops);
        for &src in &ops {
            if src < n {
                rem_uses[src] = rem_uses[src].saturating_add(1);
            }
        }
    }
    for reg in &func.regions {
        for &res in &reg.results {
            if res < n {
                rem_uses[res] = rem_uses[res].saturating_add(1);
            }
        }
    }

    let mut visited = vec![false; func.regions.len()];
    let mut order = Vec::with_capacity(n);
    collect_region_preorder(func, func.root_region, &mut visited, &mut order);
    let mut is_live = vec![false; n];
    let mut live_count = 0u32;

    let mut live_at = vec![0u32; n];
    for nid in order {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        ops.clear();
        node.op.operands(&mut ops);
        for &src in &ops {
            if src < n && rem_uses[src] > 0 {
                rem_uses[src] -= 1;
                if rem_uses[src] == 0 && is_live[src] {
                    is_live[src] = false;
                    live_count = live_count.saturating_sub(1);
                }
            }
        }
        if node.ty != ElemTy::MemToken && rem_uses[nid] > 0 && !is_live[nid] {
            is_live[nid] = true;
            live_count = live_count.saturating_add(1);
        }
        live_at[nid] = live_count;
    }
    live_at
}

fn owner_input_node(func: &Function, region: RegionId, index: usize) -> Option<NodeId> {
    let reg = func.regions.get(region)?;
    let owner_nid = match reg.kind {
        RegionKind::GammaBranch { gamma_node, .. } => gamma_node,
        RegionKind::ThetaBody { theta_node } => theta_node,
        RegionKind::Root => return None,
    };
    match &func.nodes.get(owner_nid)?.op {
        Op::Gamma { inputs, .. } | Op::Theta { inputs, .. } => inputs.get(index).copied(),
        _ => None,
    }
}

fn node_latency_depth(
    func: &Function,
    isa: IsaId,
    words: &[Option<IsaWord>],
    region_loop_depths: &[u32],
    nid: NodeId,
    state: &mut [u8],
    memo: &mut [u64],
) -> u64 {
    if nid >= func.nodes.len() {
        return 0;
    }
    if state[nid] == 2 {
        return memo[nid];
    }
    if state[nid] == 1 {
        return 0;
    }
    state[nid] = 1;
    let node = &func.nodes[nid];
    let mut deps = Vec::with_capacity(4);
    match &node.op {
        Op::RegionArg { region, index } => {
            if let Some(inp) = owner_input_node(func, *region, *index) {
                deps.push(inp);
            }
        }
        Op::Gamma { branches, .. } => {
            node.op.operands(&mut deps);
            for &br in branches {
                if let Some(breg) = func.regions.get(br) {
                    deps.extend_from_slice(&breg.results);
                }
            }
        }
        Op::Theta { body, .. } => {
            node.op.operands(&mut deps);
            if let Some(breg) = func.regions.get(*body) {
                deps.extend_from_slice(&breg.results);
            }
        }
        _ => node.op.operands(&mut deps),
    }

    let mut max_pred = 0u64;
    for src in deps {
        max_pred = max_pred.max(node_latency_depth(
            func,
            isa,
            words,
            region_loop_depths,
            src,
            state,
            memo,
        ));
    }
    let loop_weight = 1u64.saturating_add(u64::from(
        region_loop_depths.get(node.region).copied().unwrap_or(0),
    ));
    let own_lat = words[nid].map_or(0, |w| w.latency_cycles(isa).saturating_mul(loop_weight));
    let total = max_pred.saturating_add(own_lat);
    memo[nid] = total;
    state[nid] = 2;
    total
}

fn active_lanes_for_op(op: &Op, word: IsaWord, isa_lanes: u64) -> u64 {
    if isa_lanes <= 1 {
        return 1;
    }
    match op {
        Op::Broadcast { lanes, .. } | Op::Shuffle { lanes, .. } => {
            let l = u64::from(*lanes).max(1);
            l.min(isa_lanes)
        }
        Op::NarrowPack { .. } => isa_lanes,
        _ if word.is_simd_or_gpu() || word == IsaWord::FTranscend => isa_lanes,
        _ => 1,
    }
}

fn mem_contention_for_word(word: IsaWord, loop_depth: u32) -> u64 {
    let base: u64 = match word {
        IsaWord::AtomicRmw => 100,
        IsaWord::VecStore => 40,
        IsaWord::VecLoad => 25,
        IsaWord::TgStore => 10,
        IsaWord::TgLoad => 5,
        _ => 0,
    };
    base.saturating_mul(1u64.saturating_add(u64::from(loop_depth)))
}

fn divergence_for_op(op: &Op, word: IsaWord) -> u64 {
    match op {
        Op::Gamma { branches, .. } => (branches.len() as u64).saturating_mul(100),
        Op::Theta { .. } => 50,
        Op::HostEffect { op_tag, .. } => {
            if *op_tag == GPU_TAG_TG_BARRIER {
                150
            } else if is_gpu_intrinsic_tag(*op_tag) {
                if word == IsaWord::SimdReduce {
                    40
                } else {
                    0
                }
            } else {
                80
            }
        }
        _ => 0,
    }
}

fn proof_gap_for_node(func: &Function, op: &Op, region: RegionId, nid: NodeId) -> u64 {
    if matches!(op, Op::HostEffect { op_tag, .. } if !is_gpu_intrinsic_tag(*op_tag)) {
        return 100;
    }
    if let Some(&guard) = func.regions.get(region).and_then(|r| r.proof_guards.get(&nid)) {
        if guard >= func.nodes.len() {
            return 50;
        }
    }
    0
}

/// Computes per-node and aggregate 8-axis color types for `func` on `isa`,
/// strictly grounded in RVSDG region hierarchy, liveness, DAG latency,
/// `Region::proof_guards`, and effect tags.
#[must_use]
pub fn color_type_function(func: &Function, isa: IsaId) -> ColoredFunction {
    let n = func.nodes.len();
    let (region_loop_depths, max_loop_depth) = compute_region_loop_depths(func);
    let words: Vec<Option<IsaWord>> = (0..n).map(|nid| classify_rvsdg_op_to_word(func, nid)).collect();
    let live_at = compute_live_pressure(func);

    let mut visited_reg = vec![false; func.regions.len()];
    let mut region_order = Vec::with_capacity(n);
    collect_region_preorder(func, func.root_region, &mut visited_reg, &mut region_order);

    let mut lat_state = vec![0u8; n];
    let mut lat_memo = vec![0u64; n];
    for &nid in &region_order {
        let _ = node_latency_depth(
            func,
            isa,
            &words,
            &region_loop_depths,
            nid,
            &mut lat_state,
            &mut lat_memo,
        );
    }

    let mut word_hist = [0u32; 24];
    let mut port_counts = [0u64; 4];
    let mut has_gpu_ops = false;
    for &nid in &region_order {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if let Op::HostEffect { op_tag, .. } = node.op {
            if is_gpu_intrinsic_tag(op_tag) {
                has_gpu_ops = true;
            }
        }
        if let Some(w) = words[nid] {
            word_hist[w.index()] = word_hist[w.index()].saturating_add(1);
            port_counts[w.port_class() as usize] =
                port_counts[w.port_class() as usize].saturating_add(1);
        }
    }

    let total_classified: u64 = port_counts.iter().copied().sum();
    let max_port = port_counts.iter().copied().max().unwrap_or(0);
    let agg_port_imbalance = if total_classified == 0 {
        0
    } else {
        max_port
            .saturating_mul(4)
            .saturating_sub(total_classified)
            .saturating_mul(1000)
            / total_classified.saturating_mul(3)
    };
    let port_shares: [u64; 4] = if total_classified == 0 {
        [0; 4]
    } else {
        [
            port_counts[0].saturating_mul(1000) / total_classified,
            port_counts[1].saturating_mul(1000) / total_classified,
            port_counts[2].saturating_mul(1000) / total_classified,
            port_counts[3].saturating_mul(1000) / total_classified,
        ]
    };

    let isa_lanes = u64::from(isa.simd_lanes_u32()).max(1);
    let lane_shift = isa_lanes.trailing_zeros();
    let max_regs = u64::from(isa.max_live_regs());

    let mut colored_nodes = Vec::new();
    let mut sum_lane_waste = 0u64;
    let mut peak_reg_pressure = 0u64;
    let mut sum_mem_contention = 0u64;
    let mut sum_divergence = 0u64;
    let mut max_latency_depth = 0u64;
    let mut sum_code_bytes = 0u64;
    let mut sum_proof_gap = 0u64;

    for &nid in &region_order {
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        let Some(word) = words[nid] else {
            continue;
        };
        let loop_depth = region_loop_depths.get(node.region).copied().unwrap_or(0);
        let loop_weight = 1u64.saturating_add(u64::from(loop_depth));
        let active = active_lanes_for_op(&node.op, word, isa_lanes);
        let lane_waste = isa_lanes.saturating_sub(active).saturating_mul(1000) >> lane_shift;

        let live = u64::from(live_at[nid]);
        let reg_pressure = if live > max_regs {
            live.saturating_add(live.saturating_sub(max_regs).saturating_mul(1000))
        } else {
            live
        };

        let port_share = port_shares[word.port_class() as usize];
        let mem_cont = mem_contention_for_word(word, loop_depth);
        let div = divergence_for_op(&node.op, word).saturating_mul(loop_weight);
        let lat_depth = lat_memo[nid];
        let code_bytes = word.code_bytes(isa);
        let pgap = proof_gap_for_node(func, &node.op, node.region, nid);
        let is_effectful = word.is_effectful() || !node.op.is_pure();

        let color = ColorVec([
            lane_waste,
            reg_pressure,
            port_share,
            mem_cont,
            div,
            lat_depth,
            code_bytes,
            pgap,
        ]);

        sum_lane_waste = sum_lane_waste.saturating_add(lane_waste);
        if reg_pressure > peak_reg_pressure {
            peak_reg_pressure = reg_pressure;
        }
        sum_mem_contention = sum_mem_contention.saturating_add(mem_cont);
        sum_divergence = sum_divergence.saturating_add(div);
        if lat_depth > max_latency_depth {
            max_latency_depth = lat_depth;
        }
        sum_code_bytes = sum_code_bytes.saturating_add(code_bytes);
        sum_proof_gap = sum_proof_gap.saturating_add(pgap);

        colored_nodes.push(ColoredNode {
            node: nid,
            region: node.region,
            word,
            color,
            is_effectful,
        });
    }

    let avg_lane_waste = if colored_nodes.is_empty() {
        0
    } else {
        sum_lane_waste / (colored_nodes.len() as u64)
    };

    let total_color = ColorVec([
        avg_lane_waste,
        peak_reg_pressure,
        agg_port_imbalance,
        sum_mem_contention,
        sum_divergence,
        max_latency_depth,
        sum_code_bytes,
        sum_proof_gap,
    ]);

    let basis = select_8word_basis(isa, &word_hist);

    ColoredFunction {
        fn_name: func.name.clone(),
        isa,
        nodes: colored_nodes,
        word_hist,
        total_color,
        basis,
        max_loop_depth,
        has_gpu_ops,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::host_effect::MIR_OPAQUE_FIELD;
    use crate::ir::lattice::ValueDomain;

    fn make_base_add_fn() -> (Function, NodeId, NodeId, NodeId) {
        let mut f = Function::new("base_add");
        let a = f.add_param("a", ElemTy::U64, ValueDomain::top());
        let b = f.add_param("b", ElemTy::U64, ValueDomain::top());
        let r = f.root_region;
        let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
        let sum = f.push_node(r, ElemTy::U64, Op::Add(a, b));
        f.regions[r].results = vec![sum];
        (f, a, b, mem)
    }

    #[test]
    fn pareto_dominance_laws() {
        let a = ColorVec([1, 2, 3, 4, 5, 6, 7, 8]);
        let b = ColorVec([1, 3, 3, 4, 5, 6, 7, 8]);
        let c = ColorVec([2, 3, 3, 4, 5, 6, 7, 9]);
        let d = ColorVec([0, 9, 3, 4, 5, 6, 7, 8]);

        assert!(!a.dominates(&a));
        assert!(a.dominates(&b) && !b.dominates(&a));
        assert!(b.dominates(&c) && a.dominates(&c));
        assert!(!a.dominates(&d) && !d.dominates(&a));
        assert_eq!(a.scalar_l1(), 36);
        assert_eq!(
            ColorVec([u64::MAX; 8]).add_sat(&ColorVec([1; 8])),
            ColorVec([u64::MAX; 8])
        );
        assert_eq!(ColorVec::axis_names().len(), 8);
    }

    #[test]
    fn counterfactual_div_gamma_barrier_and_opaque_effect() {
        let (base, a, b, mem) = make_base_add_fn();
        let c_base = color_type_function(&base, IsaId::AppleAgxG14x);
        assert_eq!(c_base.total_color.get(ColorAxis::ProofGap), 0);
        assert!(!c_base.has_gpu_ops);

        let mut with_div = base.clone();
        let r = with_div.root_region;
        let q = with_div.push_node(r, ElemTy::U64, Op::Div(a, b));
        with_div.regions[r].results = vec![q];
        let c_div = color_type_function(&with_div, IsaId::AppleAgxG14x);
        assert_ne!(c_base.total_color, c_div.total_color);
        assert!(
            c_div.total_color.get(ColorAxis::LatencyDepth)
                > c_base.total_color.get(ColorAxis::LatencyDepth)
        );

        let mut with_gamma = base.clone();
        let br0 = with_gamma.new_region(r, RegionKind::Root);
        let br1 = with_gamma.new_region(r, RegionKind::Root);
        let z0 = with_gamma.push_node(br0, ElemTy::U64, Op::ConstInt(1));
        let z1 = with_gamma.push_node(br1, ElemTy::U64, Op::ConstInt(2));
        with_gamma.regions[br0].results = vec![z0];
        with_gamma.regions[br1].results = vec![z1];
        let g = with_gamma.push_node(
            r,
            ElemTy::U64,
            Op::Gamma {
                pred: a,
                inputs: vec![],
                branches: vec![br0, br1],
                output_tys: vec![ElemTy::U64],
            },
        );
        with_gamma.regions[r].results = vec![g];
        let c_gamma = color_type_function(&with_gamma, IsaId::AppleAgxG14x);
        assert!(
            c_gamma.total_color.get(ColorAxis::Divergence)
                > c_base.total_color.get(ColorAxis::Divergence)
        );

        let mut with_barrier = base.clone();
        with_barrier.push_node(
            r,
            ElemTy::MemToken,
            Op::HostEffect {
                mem,
                op_tag: GPU_TAG_TG_BARRIER,
                args: vec![],
            },
        );
        let c_bar = color_type_function(&with_barrier, IsaId::AppleAgxG14x);
        assert!(c_bar.has_gpu_ops);
        assert_eq!(c_bar.total_color.get(ColorAxis::ProofGap), 0);
        assert!(
            c_bar.total_color.get(ColorAxis::Divergence)
                > c_base.total_color.get(ColorAxis::Divergence)
        );

        let mut with_opaque = base;
        with_opaque.push_node(
            r,
            ElemTy::MemToken,
            Op::HostEffect {
                mem,
                op_tag: MIR_OPAQUE_FIELD,
                args: vec![a],
            },
        );
        let c_opq = color_type_function(&with_opaque, IsaId::AppleAgxG14x);
        assert_eq!(c_opq.total_color.get(ColorAxis::ProofGap), 100);
        assert_ne!(c_base.total_color, c_opq.total_color);
    }

    #[test]
    fn counterfactual_spill_pressure_and_vector_lifting() {
        // Build 12 simultaneously live values -> spills on SbpfV2 (9), fits on AVX-512 (30).
        let mut f = Function::new("live_fan");
        let r = f.root_region;
        let p0 = f.add_param("p0", ElemTy::U64, ValueDomain::top());
        let p1 = f.add_param("p1", ElemTy::U64, ValueDomain::top());
        let mut vals = Vec::new();
        for i in 0..12i64 {
            let k = f.push_node(r, ElemTy::U64, Op::ConstInt(i + 1));
            let v = f.push_node(r, ElemTy::U64, Op::Add(p0, k));
            vals.push(v);
        }
        let mut acc = p1;
        for v in vals {
            acc = f.push_node(r, ElemTy::U64, Op::Add(acc, v));
        }
        f.regions[r].results = vec![acc];

        let c_sbpf = color_type_function(&f, IsaId::SbpfV2);
        let c_avx512 = color_type_function(&f, IsaId::X86_64Avx512);
        assert!(c_sbpf.total_color.get(ColorAxis::RegPressure) >= 1000);
        assert!(c_avx512.total_color.get(ColorAxis::RegPressure) < 1000);

        // Broadcast feeds Add -> classifies as VecAdd and cuts LaneWaste on AVX2.
        let mut f_vec = Function::new("vec_add");
        let rv = f_vec.root_region;
        let x = f_vec.add_param("x", ElemTy::U32, ValueDomain::top());
        let bx = f_vec.push_node(rv, ElemTy::U32, Op::Broadcast { val: x, lanes: 8 });
        let va = f_vec.push_node(rv, ElemTy::U32, Op::Add(bx, bx));
        f_vec.regions[rv].results = vec![va];
        assert_eq!(classify_rvsdg_op_to_word(&f_vec, va), Some(IsaWord::VecAdd));

        let c_vec = color_type_function(&f_vec, IsaId::X86_64Avx2);
        let (f_scal, _, _, _) = make_base_add_fn();
        let c_scal = color_type_function(&f_scal, IsaId::X86_64Avx2);
        assert!(
            c_vec.total_color.get(ColorAxis::LaneWaste)
                < c_scal.total_color.get(ColorAxis::LaneWaste)
        );
    }

    #[test]
    fn counterfactual_agx_vs_avx2_theta_weight_and_proof_guard() {
        let mut f = Function::new("gpu_rmsnorm_like");
        let r = f.root_region;
        let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
        let x = f.add_param("x", ElemTy::F32, ValueDomain::top());
        let sq = f.push_node(r, ElemTy::F32, Op::Fma(x, x, x));
        let red = f.push_node(
            r,
            ElemTy::F32,
            Op::HostEffect {
                mem,
                op_tag: he::GPU_TAG_SIMD_SUM_F32,
                args: vec![sq],
            },
        );
        let inv = f.push_node(
            r,
            ElemTy::F32,
            Op::HostEffect {
                mem,
                op_tag: he::GPU_TAG_FRSQRT32,
                args: vec![red],
            },
        );
        let body = f.new_region(r, RegionKind::Root);
        let ba = f.add_region_arg(body, ElemTy::F32, None);
        let ld = f.push_node(
            body,
            ElemTy::F32,
            Op::HostEffect {
                mem,
                op_tag: he::GPU_TAG_TG_LOAD_F32,
                args: vec![ba],
            },
        );
        let pred = f.push_node(body, ElemTy::Bool, Op::ConstInt(0));
        f.regions[body].results = vec![pred, ld];
        let th = f.push_node(
            r,
            ElemTy::F32,
            Op::Theta {
                inputs: vec![inv],
                body,
                output_tys: vec![ElemTy::F32],
            },
        );
        f.regions[r].results = vec![th];

        let c_agx = color_type_function(&f, IsaId::AppleAgxG14x);
        let c_avx = color_type_function(&f, IsaId::X86_64Avx2);
        assert!(c_agx.has_gpu_ops && c_agx.max_loop_depth == 1);
        assert_ne!(c_agx.total_color, c_avx.total_color);
        assert_ne!(c_agx.basis.words, c_avx.basis.words);
        assert_eq!(c_agx.total_color.get(ColorAxis::ProofGap), 0);
        // Loop-weighted MemContention inside ThetaBody exceeds single root TgLoad (5).
        assert!(c_agx.total_color.get(ColorAxis::MemContention) > 5);

        // Dangling proof guard strictly flips ProofGap from 0 to 50.
        let mut bad_guard = f;
        bad_guard.regions[r].proof_guards.insert(sq, usize::MAX);
        let c_bad = color_type_function(&bad_guard, IsaId::AppleAgxG14x);
        assert_eq!(c_bad.total_color.get(ColorAxis::ProofGap), 50);
    }
}
