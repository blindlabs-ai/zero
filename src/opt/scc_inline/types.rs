use crate::ir::closed_loop::MODULE_MULTI_VERSION_L1I_CAP_BYTES;
use crate::ir::{NodeId, RegionId, RewriteTrace};

/// Budget and feature gates for pure-DAG interprocedural SCC inlining.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineBudget {
    pub max_callee_nodes: usize,
    pub max_depth: usize,
    pub max_caller_growth: usize,
    pub max_module_growth: usize,
    pub allow_pure_theta: bool,
    pub allow_ro_and_mut_bufs: bool,
}

impl Default for InlineBudget {
    fn default() -> Self {
        Self {
            max_callee_nodes: 256,
            max_depth: 4,
            max_caller_growth: 512,
            max_module_growth: MODULE_MULTI_VERSION_L1I_CAP_BYTES / 16,
            allow_pure_theta: true,
            allow_ro_and_mut_bufs: true,
        }
    }
}

/// Witness metadata for one dissolved interprocedural call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineWitnessStep {
    pub caller_fid: usize,
    pub callee_fid: usize,
    pub call_node: NodeId,
    pub region: RegionId,
    pub callee_structural_hash: u64,
    pub param_map: Vec<NodeId>,
    pub buf_map: Vec<(u8, u8)>,
    pub node_map: Vec<(NodeId, NodeId)>,
    pub inlined_ret_nodes: Vec<NodeId>,
    pub depth: usize,
}

/// Aggregate interprocedural pure-DAG SCC inline summary and TCB rewrite trace.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InlineWitness {
    pub calls_eliminated: usize,
    pub host_effects_dissolved: usize,
    pub nodes_added: usize,
    pub max_depth_used: usize,
    pub steps: Vec<InlineWitnessStep>,
    pub trace: RewriteTrace,
}

/// Static eligibility summary for one candidate callee function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalleeEligibility {
    pub is_eligible: bool,
    pub has_theta: bool,
    pub has_mem_writes: bool,
    pub node_count: usize,
    pub buf_count: usize,
    pub depth: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedCallSite {
    pub call_node: NodeId,
    pub companion_mem_node: Option<NodeId>,
    pub region: RegionId,
    pub callee_fid: usize,
    pub param_map: Vec<NodeId>,
    pub buf_map: Vec<(u8, u8)>,
    pub mem_in: NodeId,
}

#[derive(Clone, Debug)]
pub(crate) struct SplicedSiteRecord {
    pub callee_fid: usize,
    pub callee_hash: u64,
    pub arg_count: u8,
    pub buf_count: u8,
    pub mem_in: NodeId,
    pub mem_out: NodeId,
    pub target_region: RegionId,
    pub buf_map: Vec<(u8, u8)>,
    pub node_map: Vec<(NodeId, NodeId)>,
}
