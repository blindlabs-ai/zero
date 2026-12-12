//! Tarjan SCC condensation, `CalleeSummary` module contracts, and non-vacuous
//! `Z3Pool` slice execution for `alive_slice`.

use std::collections::BTreeMap;

use crate::tv::inductive_loop::Z3Pool;
use crate::tv::smt2::{SmtBuilder, TvError, TvVerdict, smt_or};

use super::AliveSliceConfig;
use super::scc_contract::{
    AliveCalleeSummary, SccDagNode, SccTvReport, summarize_dag_callee_with_env,
    verify_ordered_nodes,
};

/// Interprocedural callee summary contract for Alive2 compositional TV.
pub type CalleeSummary = AliveCalleeSummary;

/// One strongly connected component produced by Tarjan SCC condensation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TarjanScc {
    pub op_tags: Vec<u16>,
    pub is_cyclic: bool,
}

/// Bottom-up Tarjan SCC condensation summaries across a module call graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SccModuleSummary {
    pub sccs: Vec<TarjanScc>,
    pub summaries: BTreeMap<u16, CalleeSummary>,
    pub cyclic_tags: Vec<u16>,
}

struct TarjanCtx<'a> {
    nodes: &'a [SccDagNode],
    tag_to_idx: &'a BTreeMap<u16, usize>,
    next_index: usize,
    indices: Vec<usize>,
    lowlink: Vec<usize>,
    on_stack: Vec<bool>,
    stack: Vec<usize>,
    sccs: Vec<TarjanScc>,
}

impl TarjanCtx<'_> {
    fn strongconnect(&mut self, v: usize) {
        self.indices[v] = self.next_index;
        self.lowlink[v] = self.next_index;
        self.next_index += 1;
        self.stack.push(v);
        self.on_stack[v] = true;

        for &ctag in &self.nodes[v].callees {
            let w = self.tag_to_idx[&ctag];
            if self.indices[w] == usize::MAX {
                self.strongconnect(w);
                if self.lowlink[w] < self.lowlink[v] {
                    self.lowlink[v] = self.lowlink[w];
                }
            } else if self.on_stack[w] && self.indices[w] < self.lowlink[v] {
                self.lowlink[v] = self.indices[w];
            }
        }

        if self.lowlink[v] == self.indices[v] {
            let mut op_tags = Vec::new();
            loop {
                let w = self.stack.pop().expect("tarjan stack non-empty");
                self.on_stack[w] = false;
                op_tags.push(self.nodes[w].op_tag);
                if w == v {
                    break;
                }
            }
            let is_cyclic =
                op_tags.len() > 1 || self.nodes[v].callees.contains(&self.nodes[v].op_tag);
            self.sccs.push(TarjanScc { op_tags, is_cyclic });
        }
    }
}

fn build_tag_index(nodes: &[SccDagNode]) -> Result<BTreeMap<u16, usize>, TvError> {
    let mut tag_to_idx = BTreeMap::new();
    for (idx, node) in nodes.iter().enumerate() {
        if tag_to_idx.insert(node.op_tag, idx).is_some() {
            return Err(TvError::InvalidIr(format!(
                "duplicate SccDagNode op_tag {}",
                node.op_tag
            )));
        }
    }
    for node in nodes {
        for &ctag in &node.callees {
            if !tag_to_idx.contains_key(&ctag) {
                return Err(TvError::InvalidIr(format!(
                    "missing callee op_tag {ctag} in SccDagNode list"
                )));
            }
        }
    }
    Ok(tag_to_idx)
}

/// Computes Tarjan SCC condensation in bottom-up (callees-before-callers) order.
pub fn tarjan_scc_condensation(nodes: &[SccDagNode]) -> Result<Vec<TarjanScc>, TvError> {
    let tag_to_idx = build_tag_index(nodes)?;
    let n = nodes.len();
    let mut ctx = TarjanCtx {
        nodes,
        tag_to_idx: &tag_to_idx,
        next_index: 0,
        indices: vec![usize::MAX; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::with_capacity(n),
        sccs: Vec::new(),
    };
    for v in 0..n {
        if ctx.indices[v] == usize::MAX {
            ctx.strongconnect(v);
        }
    }
    Ok(ctx.sccs)
}

/// Summarizes a module call graph via bottom-up Tarjan SCC condensation,
/// assigning conservative fail-closed summaries to cyclic SCCs and their callers.
pub fn summarize_scc_module(
    nodes: &[SccDagNode],
    cfg: &AliveSliceConfig,
) -> Result<SccModuleSummary, TvError> {
    let tag_to_idx = build_tag_index(nodes)?;
    let sccs = tarjan_scc_condensation(nodes)?;
    let mut summaries: BTreeMap<u16, CalleeSummary> = BTreeMap::new();
    let mut cyclic_tags = Vec::new();

    for scc in &sccs {
        if scc.is_cyclic {
            for &tag in &scc.op_tags {
                let node = &nodes[tag_to_idx[&tag]];
                cyclic_tags.push(tag);
                summaries.insert(tag, CalleeSummary::conservative_cycle(&node.tgt.name, tag));
            }
            continue;
        }
        let tag = scc.op_tags[0];
        let node = &nodes[tag_to_idx[&tag]];
        let calls_cycle = node.callees.iter().any(|ctag| {
            summaries
                .get(ctag)
                .is_none_or(|s| !s.is_pure_dag || s.is_cyclic)
        });
        if calls_cycle {
            cyclic_tags.push(tag);
            summaries.insert(tag, CalleeSummary::conservative_cycle(&node.tgt.name, tag));
        } else {
            let sum = summarize_dag_callee_with_env(
                node.op_tag,
                &node.tgt,
                &node.return_domains,
                &summaries,
                cfg,
            )?;
            summaries.insert(node.op_tag, sum);
        }
    }

    Ok(SccModuleSummary {
        sccs,
        summaries,
        cyclic_tags,
    })
}

/// Verifies a module call graph via Tarjan SCC condensation and `CalleeSummary` contracts,
/// rejecting any cyclic SCC fail-closed.
pub fn verify_scc_with_summaries(
    nodes: &[SccDagNode],
    cfg: &AliveSliceConfig,
) -> Result<SccTvReport, TvError> {
    let tag_to_idx = build_tag_index(nodes)?;
    let sccs = tarjan_scc_condensation(nodes)?;
    let mut order = Vec::with_capacity(nodes.len());
    for scc in &sccs {
        if scc.is_cyclic {
            return Err(TvError::UnsupportedIr(format!(
                "cyclic Tarjan SCC {:?} rejected fail-closed",
                scc.op_tags
            )));
        }
        order.push(tag_to_idx[&scc.op_tags[0]]);
    }
    verify_ordered_nodes(nodes, &order, cfg)
}

/// Verifies that the precondition base (`pre_src /\ pre_tgt`) is satisfiable (non-vacuous)
/// and then checks all refinement slices via `Z3Pool::check_slices_push_pop`.
pub(super) fn run_nonvacuous_pool_slices(
    builder: &SmtBuilder,
    queries: &[String],
    carrier_bits: u16,
    timeout_ms: u32,
    cfg: &AliveSliceConfig,
) -> Result<TvVerdict, TvError> {
    let norm_queries: Vec<String> = queries
        .iter()
        .map(|q| builder.normalize_term(q, None))
        .collect();
    let nonvac_ms = if timeout_ms > 1 && timeout_ms < 50 {
        50
    } else {
        timeout_ms
    };
    let nonvac_script = builder.render_body(nonvac_ms);
    let simd_bv = builder.simd_bv_tactic();
    let pool = Z3Pool::new(cfg.z3_path.as_deref(), nonvac_ms)?;
    pool.warm_and_refresh()?;

    match pool.check_slices_push_pop(&nonvac_script, &[String::from("true")], simd_bv)? {
        TvVerdict::Counterexample(_) => {}
        TvVerdict::ProvenEquivalent => {
            return Err(TvError::InvalidIr(
                "alive_slice fail-closed: vacuous precondition base (pre_src /\\ pre_tgt is unsat)"
                    .to_owned(),
            ));
        }
        TvVerdict::Unknown(reason) => {
            return Err(TvError::InvalidIr(format!(
                "alive_slice fail-closed: precondition non-vacuity unknown ({reason})"
            )));
        }
    }

    let (base_script, slice_pool) = if nonvac_ms != timeout_ms {
        drop(pool);
        let p = Z3Pool::new(cfg.z3_path.as_deref(), timeout_ms)?;
        p.warm_and_refresh()?;
        (builder.render_body(timeout_ms), p)
    } else {
        if timeout_ms > 1 {
            pool.refresh_deadline();
        }
        (nonvac_script, pool)
    };
    if carrier_bits == 8 && norm_queries.len() > 1 {
        let combined = smt_or(&norm_queries);
        slice_pool.check_slices_push_pop(&base_script, &[combined], simd_bv)
    } else {
        slice_pool.check_slices_push_pop(&base_script, &norm_queries, simd_bv)
    }
}
