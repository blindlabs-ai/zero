//! Platonic 4-tier storage lattice, capacities, eligibility, and unified
//! RVSDG liveness/interference builder composing on `chordal_ra` and `cold_spill`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, RegClass, Region, RegionId, RegionKind,
};
use crate::opt::chordal_ra::{LivenessGraph, classify_buf_len_liveness, node_reg_class};
use crate::opt::cold_spill::{hot_theta_nodes, precompute_remat_costs};
use crate::opt::ir_util::collect_region_outer_used_sparse;

/// Ordered storage-lattice tiers: `Imm(0) < Gpr(1) < Xmm(2) < Stack(10)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageTier {
    Imm = 0,
    Gpr = 1,
    Xmm = 2,
    Stack = 10,
}

/// Monotone unit cost of one live value assigned to `tier`.
#[must_use]
pub const fn tier_cost(tier: StorageTier) -> u32 {
    match tier {
        StorageTier::Imm => 0,
        StorageTier::Gpr => 1,
        StorageTier::Xmm => 2,
        StorageTier::Stack => 10,
    }
}

/// Target capacity vector `(k_gpr, k_xmm)` and immediate-remat enablement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageCaps {
    pub k_gpr: usize,
    pub k_xmm: usize,
    pub allow_imm: bool,
}

impl StorageCaps {
    #[must_use]
    pub const fn new(k_gpr: usize, k_xmm: usize, allow_imm: bool) -> Self {
        Self {
            k_gpr,
            k_xmm,
            allow_imm,
        }
    }

    #[must_use]
    pub const fn with_allow_imm(mut self, allow_imm: bool) -> Self {
        self.allow_imm = allow_imm;
        self
    }

    #[must_use]
    pub const fn with_k_xmm(mut self, k_xmm: usize) -> Self {
        self.k_xmm = k_xmm;
        self
    }

    /// Derives available `(k_gpr, k_xmm)` from `profile` and `func` ABI reservations.
    #[must_use]
    pub fn from_function_profile(func: &Function, profile: ArchProfile) -> Self {
        let budget = profile.budget();
        let (immortal_bufs, _) = classify_buf_len_liveness(func);
        let mut reserved_gpr = func.bufs.len() + immortal_bufs.len();
        let is_x86 = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512);
        if is_x86 {
            let mut abi_args = reserved_gpr;
            for &arg_id in &func.regions[func.root_region].arguments {
                if let Op::RegionArg { index, .. } = func.nodes[arg_id].op
                    && func.params.get(index).and_then(|p| p.buf).is_none()
                    && !func.nodes[arg_id].ty.is_mem_token()
                {
                    abi_args += 1;
                }
            }
            if abi_args > 6 {
                reserved_gpr += 1;
            }
            let has_host = func
                .nodes
                .iter()
                .any(|n| matches!(n.op, Op::HostEffect { .. }));
            if has_host {
                reserved_gpr += 2;
            } else if func.regions.len() > 1 {
                reserved_gpr += 1;
            }
        }
        let has_nested = func.regions.iter().any(|r| {
            matches!(
                r.kind,
                RegionKind::ThetaBody { .. } | RegionKind::GammaBranch { .. }
            )
        });
        let reserved_vec = usize::from(has_nested && budget.max_vecs > 1);
        Self {
            k_gpr: budget.max_gprs.saturating_sub(reserved_gpr),
            k_xmm: budget.max_vecs.saturating_sub(reserved_vec),
            allow_imm: true,
        }
    }
}

/// Per-node storage eligibility mask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeEligibility {
    pub active: bool,
    pub can_imm: bool,
    pub can_gpr: bool,
    pub can_xmm: bool,
    pub is_hot: bool,
}

/// Concrete storage assignment for one RVSDG node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageLoc {
    Imm,
    Gpr(u8),
    Xmm(u8),
    Stack(u16),
}

impl StorageLoc {
    #[must_use]
    pub const fn tier(self) -> StorageTier {
        if matches!(self, Self::Imm) {
            StorageTier::Imm
        } else if matches!(self, Self::Gpr(_)) {
            StorageTier::Gpr
        } else if matches!(self, Self::Xmm(_)) {
            StorageTier::Xmm
        } else {
            StorageTier::Stack
        }
    }

    #[must_use]
    pub const fn cost(self) -> u32 {
        tier_cost(self.tier())
    }

    #[must_use]
    pub const fn conflicts_with(self, other: Self) -> bool {
        match (self, other) {
            (Self::Gpr(a), Self::Gpr(b)) => a == b,
            (Self::Xmm(a), Self::Xmm(b)) => a == b,
            (Self::Stack(a), Self::Stack(b)) => a == b,
            _ => false,
        }
    }

    #[must_use]
    pub const fn fits(self, caps: StorageCaps, elig: NodeEligibility) -> bool {
        match self {
            Self::Imm => caps.allow_imm && elig.can_imm,
            Self::Gpr(r) => elig.can_gpr && (r as usize) < caps.k_gpr,
            Self::Xmm(x) => elig.can_xmm && (x as usize) < caps.k_xmm,
            Self::Stack(_) => !elig.is_hot,
        }
    }
}

/// Exact closed-form weighted lattice pigeonhole lower bound for a clique of `n`
/// nodes (`m_imm` `can_imm`, `m_xmm` `can_xmm`) under `caps`.
#[must_use]
pub fn pigeonhole_lattice_floor(n: usize, m_imm: usize, m_xmm: usize, caps: StorageCaps) -> u64 {
    let eff_imm = if caps.allow_imm { m_imm.min(n) } else { 0 };
    let rem = n - eff_imm;
    let used_gpr = rem.min(caps.k_gpr);
    let rem_after_gpr = rem - used_gpr;
    let eff_xmm = m_xmm.min(caps.k_xmm);
    let used_xmm = rem_after_gpr.min(eff_xmm);
    let used_stack = rem_after_gpr - used_xmm;
    (used_gpr as u64) + 2 * (used_xmm as u64) + 10 * (used_stack as u64)
}

/// Computes `pigeonhole_lattice_floor` for an explicit clique node slice.
#[must_use]
pub fn clique_floor_for_nodes(
    nodes: &[NodeId],
    elig: &[NodeEligibility],
    caps: StorageCaps,
) -> u64 {
    let m_imm = nodes.iter().filter(|&&v| elig[v].can_imm).count();
    let m_xmm = nodes.iter().filter(|&&v| elig[v].can_xmm).count();
    pigeonhole_lattice_floor(nodes.len(), m_imm, m_xmm, caps)
}

/// Verified output of the unified storage-lattice coloring pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoragePlan {
    pub caps: StorageCaps,
    pub active: Vec<bool>,
    pub eligibility: Vec<NodeEligibility>,
    pub locs: BTreeMap<NodeId, StorageLoc>,
    pub imm_count: usize,
    pub gpr_count: usize,
    pub xmm_count: usize,
    pub stack_spills: usize,
    pub stack_slots_coalesced: usize,
    pub hot_spills: usize,
    pub total_cost: u64,
    pub peak_clique_nodes: Vec<NodeId>,
    pub peak_clique_floor: u64,
}

/// Fail-closed errors from `color_storage_lattice` or `verify_storage_plan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LatticeErr {
    InvalidFunction(DangerSignal),
    HotLoopOverCapacity {
        node: NodeId,
        k_gpr: usize,
        k_xmm: usize,
    },
    MissingAssignment {
        node: NodeId,
    },
    UnexpectedAssignment {
        node: NodeId,
    },
    NodeIneligible {
        node: NodeId,
        loc: StorageLoc,
    },
    InterferenceConflict {
        a: NodeId,
        b: NodeId,
        loc: StorageLoc,
    },
    HotSpillForbidden {
        node: NodeId,
        slot: u16,
    },
    InvalidCliqueCertificate {
        node: NodeId,
    },
    LowerBoundViolated {
        actual_cost: u64,
        clique_floor: u64,
    },
    TallyMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    CostMismatch {
        expected: u64,
        actual: u64,
    },
    LeanDigestMismatch {
        expected: &'static str,
        actual: String,
    },
    BannedLeanToken {
        token: &'static str,
    },
    LeanArtifactsPresent {
        path: String,
    },
}

pub(crate) fn compute_node_eligibility(func: &Function) -> Vec<NodeEligibility> {
    let n = func.nodes.len();
    let remat = precompute_remat_costs(func);
    let hot = hot_theta_nodes(func);
    let mut has_use = vec![false; n];
    let mut pinned_gpr = vec![false; n];
    let mut ops = Vec::new();
    for (nid, node) in func.nodes.iter().enumerate() {
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            if let Some(slot) = has_use.get_mut(op_id) {
                *slot = true;
            }
        }
        if let Op::Select { cond, .. } = &node.op
            && let Some(slot) = pinned_gpr.get_mut(*cond)
        {
            *slot = true;
        }
        if node.region == func.root_region && matches!(node.op, Op::RegionArg { .. }) {
            pinned_gpr[nid] = true;
        }
    }
    for reg in &func.regions {
        for &res_id in &reg.results {
            if let Some(slot) = has_use.get_mut(res_id) {
                *slot = true;
            }
        }
    }

    (0..n)
        .map(|nid| {
            let node = &func.nodes[nid];
            let cls = node_reg_class(func, nid);
            let is_root_buf_arg = node.region == func.root_region
                && matches!(
                    node.op,
                    Op::RegionArg { index, .. }
                        if func.params.get(index).and_then(|p| p.buf).is_some()
                );
            let is_dyn_len = matches!(
                node.op,
                Op::SliceLen(b)
                    if func
                        .bufs
                        .get(usize::from(b))
                        .is_some_and(|d| d.known_len().is_none() && d.lanes == 0)
            );
            let is_ctrl_or_mem = matches!(
                node.op,
                Op::MemInit
                    | Op::BufPtr(_)
                    | Op::Alloc { .. }
                    | Op::Free { .. }
                    | Op::Init { .. }
                    | Op::Store { .. }
                    | Op::SafetyAssert { .. }
                    | Op::CheckGen { .. }
                    | Op::Gamma { .. }
                    | Op::Theta { .. }
            );
            let dead_proj = matches!(node.op, Op::Project { .. }) && !has_use[nid];
            let active =
                cls.is_some() && !is_root_buf_arg && !is_dyn_len && !is_ctrl_or_mem && !dead_proj;
            if !active {
                return NodeEligibility::default();
            }
            let is_vec = cls == Some(RegClass::Vec);
            let can_imm = remat[nid].is_some();
            let can_gpr = !is_vec;
            let can_xmm = is_vec || !pinned_gpr[nid];
            NodeEligibility {
                active: true,
                can_imm,
                can_gpr,
                can_xmm,
                is_hot: hot[nid],
            }
        })
        .collect()
}

fn sweep_region(
    func: &Function,
    elig: &[NodeEligibility],
    outer_used: &[Vec<NodeId>],
    rid: RegionId,
    enclosing: &[NodeId],
    gamma_ins: Option<&[NodeId]>,
    visited: &mut [bool],
    graph: &mut LivenessGraph,
) {
    if visited[rid] {
        return;
    }
    visited[rid] = true;
    let reg: &Region = &func.regions[rid];
    let mut live: BTreeSet<NodeId> = reg
        .results
        .iter()
        .copied()
        .filter(|&id| elig[id].active)
        .collect();
    if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
        for &u in &outer_used[rid] {
            if elig[u].active {
                live.insert(u);
            }
        }
        for (slot, &arg_id) in reg.arguments.iter().enumerate() {
            if let Some(&res_id) = reg.results.get(slot + 1)
                && elig[arg_id].active
                && elig[res_id].active
            {
                graph.add_coalesce_pref(res_id, arg_id);
            }
        }
    }

    for &arg_id in &reg.arguments {
        if !elig[arg_id].active {
            continue;
        }
        let direct_in = gamma_ins.and_then(|ins| {
            let slot = reg.arguments.iter().position(|&a| a == arg_id)?;
            ins.get(slot).copied()
        });
        if let Some(in_id) = direct_in
            && elig[in_id].active
        {
            graph.add_coalesce_pref(arg_id, in_id);
        }
        for &enc in enclosing {
            if direct_in != Some(enc) {
                graph.add_edge(enc, arg_id);
            }
        }
    }
    for &nid in &reg.nodes {
        if elig[nid].active {
            for &enc in enclosing {
                graph.add_edge(enc, nid);
            }
        }
    }

    let mut ops = Vec::new();
    let mut children: Vec<(RegionId, Vec<NodeId>, Option<&[NodeId]>)> = Vec::new();
    for &nid in reg.nodes.iter().rev() {
        if elig[nid].active {
            for &peer in &live {
                graph.add_edge(nid, peer);
            }
            live.remove(&nid);
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        if elig[nid].active
            && matches!(
                func.nodes[nid].op,
                Op::Add(..) | Op::Sub(..) | Op::BitXor(..)
            )
            && let Some(&first_op) = ops.first()
            && elig[first_op].active
        {
            graph.add_coalesce_pref(nid, first_op);
        }
        match &func.nodes[nid].op {
            Op::Gamma {
                inputs, branches, ..
            } => {
                let mut across: BTreeSet<NodeId> = enclosing.iter().copied().collect();
                across.extend(live.iter().copied());
                let across_vec: Vec<NodeId> = across.into_iter().collect();
                for &br in branches {
                    children.push((br, across_vec.clone(), Some(inputs.as_slice())));
                    for &u in &outer_used[br] {
                        if elig[u].active {
                            live.insert(u);
                        }
                    }
                }
            }
            Op::Theta { body, .. } => {
                let mut across: BTreeSet<NodeId> = enclosing.iter().copied().collect();
                across.extend(live.iter().copied());
                for &u in &outer_used[*body] {
                    if elig[u].active {
                        across.insert(u);
                        live.insert(u);
                    }
                }
                children.push((*body, across.into_iter().collect(), None));
            }
            _ => {}
        }
        for &op_id in &ops {
            if elig[op_id].active {
                live.insert(op_id);
            }
        }
    }

    for &arg_id in &reg.arguments {
        if elig[arg_id].active {
            live.insert(arg_id);
        }
    }
    let live_vec: Vec<NodeId> = live.into_iter().collect();
    for (i, &u) in live_vec.iter().enumerate() {
        for &v in &live_vec[i + 1..] {
            let skip = gamma_ins.is_some_and(|ins| {
                reg.arguments.iter().enumerate().any(|(slot, &a)| {
                    let inp = ins.get(slot).copied();
                    (a == u && inp == Some(v)) || (a == v && inp == Some(u))
                })
            });
            if !skip {
                graph.add_edge(u, v);
            }
        }
    }
    for (ch, across, ins) in children {
        sweep_region(func, elig, outer_used, ch, &across, ins, visited, graph);
    }
}

/// Builds a single unified interference graph over all storage-active RVSDG nodes.
pub(crate) fn build_unified_liveness(func: &Function, elig: &[NodeEligibility]) -> LivenessGraph {
    let n = func.nodes.len();
    let mut graph = LivenessGraph {
        num_nodes: n,
        nodes_by_class: [Vec::new(), Vec::new()],
        adj: vec![Vec::new(); n],
        active_deg: vec![0u32; n],
        coalesce_prefs: vec![Vec::new(); n],
        peak_gprs: 0,
        peak_vecs: 0,
    };
    for nid in 0..n {
        if elig[nid].active {
            let idx = usize::from(!elig[nid].can_gpr);
            graph.nodes_by_class[idx].push(nid);
        }
    }
    let outer_used = collect_region_outer_used_sparse(func, false, None);
    let mut visited = vec![false; func.regions.len()];
    sweep_region(
        func,
        elig,
        &outer_used,
        func.root_region,
        &[],
        None,
        &mut visited,
        &mut graph,
    );
    for rid in 0..func.regions.len() {
        if !visited[rid] {
            sweep_region(
                func,
                elig,
                &outer_used,
                rid,
                &[],
                None,
                &mut visited,
                &mut graph,
            );
        }
    }
    for (nid, adj) in graph.adj.iter_mut().enumerate() {
        if adj.len() > 1 {
            adj.sort_unstable();
            adj.dedup();
        }
        graph.active_deg[nid] = adj.len() as u32;
    }
    graph
}
