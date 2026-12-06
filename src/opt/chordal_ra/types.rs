//! Shared types for SSA liveness, ABI pool layout, and conflict resolution.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{Function, NodeId, PhysReg, RegClass};

/// Undirected interference and coalescing-preference graph over RVSDG nodes.
pub(crate) struct LivenessGraph {
    pub(crate) num_nodes: usize,
    pub(crate) nodes_by_class: [Vec<NodeId>; 2],
    pub(crate) adj: Vec<Vec<NodeId>>,
    pub(crate) active_deg: Vec<u32>,
    pub(crate) coalesce_prefs: Vec<Vec<NodeId>>,
    pub(crate) peak_gprs: usize,
    pub(crate) peak_vecs: usize,
}

impl LivenessGraph {
    pub(crate) fn class_idx(class: RegClass) -> usize {
        match class {
            RegClass::Gpr => 0,
            RegClass::Vec => 1,
        }
    }

    #[inline]
    pub(crate) fn add_edge(&mut self, a: NodeId, b: NodeId) {
        if a != b {
            self.adj[a].push(b);
            self.adj[b].push(a);
        }
    }

    #[inline]
    pub(crate) fn add_coalesce_pref(&mut self, a: NodeId, b: NodeId) {
        self.coalesce_prefs[a].push(b);
        self.coalesce_prefs[b].push(a);
    }
}

/// Mutable scratch state shared across recursive region liveness traversals.
pub(crate) struct LivenessCtx<'a> {
    pub(crate) func: &'a Function,
    pub(crate) active: &'a [bool],
    pub(crate) node_class: &'a [Option<RegClass>],
    pub(crate) outer_memo: &'a [Option<Vec<NodeId>>],
    pub(crate) visited: &'a mut [bool],
    pub(crate) in_live: &'a mut [bool],
    pub(crate) enclosing_mask: &'a mut [bool],
    pub(crate) mark_stamp: &'a mut [u32],
    pub(crate) stamp: &'a mut u32,
    pub(crate) slice_len_rep: &'a [Option<NodeId>],
    pub(crate) root_reps: &'a [NodeId],
    pub(crate) graph: &'a mut LivenessGraph,
}

/// Physical register pools, ABI preferences, and reserved scratches for a function.
pub(crate) struct AbiSetup {
    pub(crate) used_for_bufs: BTreeSet<PhysReg>,
    pub(crate) root_only_reps: BTreeMap<u8, NodeId>,
    pub(crate) abi_prefs: Vec<Vec<PhysReg>>,
    pub(crate) gpr_pool: Vec<PhysReg>,
    pub(crate) vec_pool: Vec<PhysReg>,
    pub(crate) popped_scratch_gpr: bool,
    pub(crate) scratch_gpr: Option<PhysReg>,
    pub(crate) scratch_vec: Option<PhysReg>,
    pub(crate) spill_scratch_1: Option<PhysReg>,
    pub(crate) required_host_scratches: usize,
}

/// Shared allocation masks and precomputed cost tables used during spill/remat.
pub(crate) struct AllocTables<'a> {
    pub(crate) func: &'a Function,
    pub(crate) hot_nodes: &'a [bool],
    pub(crate) unspillable: &'a [bool],
    pub(crate) remat_costs: &'a [Option<u8>],
    pub(crate) node_class: &'a [Option<RegClass>],
    pub(crate) static_active: &'a [bool],
    pub(crate) cmp_lhs_fallbacks: &'a [Vec<(NodeId, NodeId)>],
    pub(crate) buf_count: usize,
}

/// Active live-set window tracked during a single region backward sweep.
pub(crate) struct RegionLiveState {
    pub(crate) live_list: Vec<NodeId>,
    pub(crate) class_live: [Vec<NodeId>; 2],
    pub(crate) live_gprs: usize,
    pub(crate) live_vecs: usize,
}

/// Mutable state threaded across iterative GPR/Vec coloring and spill/remat loops.
pub(crate) struct SpillResolutionState {
    pub(crate) liveness: LivenessGraph,
    pub(crate) excluded: Vec<bool>,
    pub(crate) spilled: BTreeSet<NodeId>,
    pub(crate) spill_scratch_1: Option<PhysReg>,
    pub(crate) unremovable_liveness: Option<LivenessGraph>,
    pub(crate) vec_clique_checked: bool,
}
