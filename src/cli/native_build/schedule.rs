//! Ready-queue DAG scheduler state, build-override cone partition, and CP heights.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use super::cache::BuildScriptDirectives;
use super::compile::{BuiltTarget, DepExtern};
use super::compile_tests::{LibState, RootBinTask, dep_is_proc_macro, sorted_deps};
use super::plan::{BuildPlan, DepEdge};

pub(super) enum BinState {
    Pending,
    Running,
    Done(BuiltTarget),
}

pub(super) struct DagSched {
    pub(super) libs: BTreeMap<String, LibState>,
    pub(super) bs_dirs: BTreeMap<String, BuildScriptDirectives>,
    pub(super) lib_order: Vec<String>,
    pub(super) bins: Vec<BinState>,
    pub(super) active_bins: usize,
    pub(super) first_err: Option<String>,
}

impl DagSched {
    pub(super) fn all_done(&self) -> bool {
        self.libs.values().all(LibState::is_done)
            && self.bins.iter().all(|b| matches!(b, BinState::Done(_)))
    }

    pub(super) fn pending_libs(&self) -> usize {
        self.libs
            .values()
            .filter(|s| matches!(s, LibState::Pending))
            .count()
    }
}

pub(super) enum NextWork {
    Lib(String, Vec<DepExtern>, Vec<DepExtern>),
    Bin(usize, Vec<DepExtern>, Vec<DepExtern>),
    Wait,
    Exit,
}

fn collect_edges_extern(libs: &BTreeMap<String, LibState>, edges: &[DepEdge]) -> Vec<DepExtern> {
    sorted_deps(
        edges
            .iter()
            .filter_map(|e| libs.get(&e.node_id).and_then(|s| s.to_dep_extern(&e.alias)))
            .collect(),
    )
}

pub(super) fn pop_next_work(
    st: &mut DagSched,
    plan: &BuildPlan,
    bin_tasks: &[RootBinTask],
    max_workers: usize,
) -> NextWork {
    if st.first_err.is_some() || st.all_done() {
        return NextWork::Exit;
    }
    for id in &st.lib_order {
        if !matches!(st.libs.get(id), Some(LibState::Pending)) {
            continue;
        }
        let Some(node) = plan.nodes.get(id) else {
            continue;
        };
        let need_done = node.lib.as_ref().is_some_and(|l| l.proc_macro);
        let deps_ready = node.deps.iter().all(|e| {
            let d_done = need_done || dep_is_proc_macro(plan, &e.node_id);
            st.libs.get(&e.node_id).is_none_or(|ls| {
                if d_done {
                    ls.is_done()
                } else {
                    ls.is_meta_or_done()
                }
            })
        });
        let bdeps_ready = node
            .build_deps
            .iter()
            .all(|e| st.libs.get(&e.node_id).is_none_or(LibState::is_done));
        if deps_ready && bdeps_ready {
            let deps = collect_edges_extern(&st.libs, &node.deps);
            let bdeps = collect_edges_extern(&st.libs, &node.build_deps);
            st.libs.insert(id.clone(), LibState::Running);
            return NextWork::Lib(id.clone(), deps, bdeps);
        }
    }
    let allow_bin = st.libs.values().all(LibState::is_meta_or_done)
        && (st.pending_libs() == 0 || max_workers <= 1 || st.active_bins + 1 < max_workers);
    if allow_bin {
        for (idx, bt) in bin_tasks.iter().enumerate() {
            if !matches!(st.bins.get(idx), Some(BinState::Pending)) {
                continue;
            }
            let ready = bt.dep_specs.iter().all(|(_, nid)| {
                let d_done = max_workers <= 1 || dep_is_proc_macro(plan, nid);
                st.libs.get(nid).is_none_or(|ls| {
                    if d_done {
                        ls.is_done()
                    } else {
                        ls.is_meta_or_done()
                    }
                })
            });
            let bdeps_ready = plan.nodes.get(&bt.root_id).is_none_or(|n| {
                n.build_deps
                    .iter()
                    .all(|e| st.libs.get(&e.node_id).is_none_or(LibState::is_done))
            });
            if ready && bdeps_ready {
                let deps = sorted_deps(
                    bt.dep_specs
                        .iter()
                        .filter_map(|(a, nid)| st.libs.get(nid).and_then(|s| s.to_dep_extern(a)))
                        .collect(),
                );
                let bdeps = plan.nodes.get(&bt.root_id).map_or_else(Vec::new, |n| {
                    collect_edges_extern(&st.libs, &n.build_deps)
                });
                st.bins[idx] = BinState::Running;
                st.active_bins += 1;
                return NextWork::Bin(idx, deps, bdeps);
            }
        }
    }
    NextWork::Wait
}

/// Returns the set of node IDs reachable strictly via proc-macro or `build-dependencies`
/// edges and NOT reachable from any root via normal runtime dependency edges.
/// Dual-use crates always stay outside this set so target runtime code retains release flags.
#[must_use]
pub fn compute_build_override_only(plan: &BuildPlan) -> BTreeSet<String> {
    let mut target_reach = BTreeSet::new();
    let mut t_stack: Vec<&str> = plan.root_ids.iter().map(String::as_str).collect();
    while let Some(id) = t_stack.pop() {
        let Some(node) = plan.nodes.get(id) else {
            continue;
        };
        if node.lib.as_ref().is_some_and(|l| l.proc_macro) {
            continue;
        }
        if !target_reach.insert(id.to_owned()) {
            continue;
        }
        for e in &node.deps {
            let is_pm = plan
                .nodes
                .get(&e.node_id)
                .is_some_and(|dn| dn.lib.as_ref().is_some_and(|l| l.proc_macro));
            if !is_pm {
                t_stack.push(e.node_id.as_str());
            }
        }
    }

    let mut host_reach = BTreeSet::new();
    let mut h_stack: Vec<&str> = Vec::new();
    for node in plan.nodes.values() {
        if node.lib.as_ref().is_some_and(|l| l.proc_macro) {
            h_stack.push(node.id.as_str());
        }
        for e in &node.build_deps {
            h_stack.push(e.node_id.as_str());
        }
    }
    while let Some(id) = h_stack.pop() {
        if !host_reach.insert(id.to_owned()) {
            continue;
        }
        if let Some(node) = plan.nodes.get(id) {
            for e in &node.deps {
                h_stack.push(e.node_id.as_str());
            }
            for e in &node.build_deps {
                h_stack.push(e.node_id.as_str());
            }
        }
    }

    host_reach.difference(&target_reach).cloned().collect()
}

/// Returns nodes whose `.rlib` must match upstream `rustc` SVH because a downstream
/// `bin`, `test`, `proc-macro`, or `build.rs` target statically links them in this plan.
pub(super) fn compute_svh_link_needed(
    plan: &BuildPlan,
    bin_tasks: &[RootBinTask],
    build_tests: bool,
) -> BTreeSet<String> {
    let mut needed = BTreeSet::new();
    let mut stack: Vec<String> = Vec::new();
    for bt in bin_tasks {
        stack.push(bt.root_id.clone());
        for (_, nid) in &bt.dep_specs {
            stack.push(nid.clone());
        }
    }
    for node in plan.nodes.values() {
        if node.lib.as_ref().is_some_and(|l| l.proc_macro) {
            for e in node.deps.iter().chain(node.build_deps.iter()) {
                stack.push(e.node_id.clone());
            }
        }
        for e in &node.build_deps {
            stack.push(e.node_id.clone());
        }
    }
    if build_tests {
        for rid in &plan.root_ids {
            stack.push(rid.clone());
            if let Some(node) = plan.nodes.get(rid) {
                for e in node.deps.iter().chain(node.dev_deps.iter()) {
                    stack.push(e.node_id.clone());
                }
            }
        }
    }
    while let Some(id) = stack.pop() {
        if !needed.insert(id.clone()) {
            continue;
        }
        if let Some(node) = plan.nodes.get(&id) {
            for e in node.deps.iter().chain(node.build_deps.iter()) {
                stack.push(e.node_id.clone());
            }
        }
    }
    needed
}

/// Computes deterministic reverse critical-path height for every node in `plan`.
/// Every dependency strictly dominates its dependent (`cp(dep) >= cp(node) + 1`).
#[must_use]
pub fn compute_cp_heights(plan: &BuildPlan) -> BTreeMap<String, usize> {
    let mut cp: BTreeMap<String, usize> = BTreeMap::new();
    for wave in plan.waves.iter().rev() {
        for id in wave {
            let cur = *cp.entry(id.clone()).or_insert(0);
            if let Some(node) = plan.nodes.get(id) {
                for e in node.deps.iter().chain(node.build_deps.iter()) {
                    let next = cur.saturating_add(1);
                    let entry = cp.entry(e.node_id.clone()).or_insert(0);
                    if next > *entry {
                        *entry = next;
                    }
                }
            }
        }
    }
    cp
}
