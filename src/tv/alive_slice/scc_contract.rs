//! Compositional `AliveCalleeSummary` contracts for linear `O(|SCC|)`
//! interprocedural translation validation over pure-DAG call graphs.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CalleeEffectSummary, ElemTy, Function, Node, Op, ValueDomain};
use crate::tv::smt2::{SmtBuilder, TvError, bv_u64, bveq, smt_and, smt_not, smt_or};

use super::slices::encode_alive_function;
use super::width_prefilter::domain_pred_at_carrier;
use super::{
    AliveInputs, AliveSliceConfig, CallSiteRecord, PassSliceKind, SliceOutcome, SymVal, TvStage,
    allocate_alive_inputs, assert_domain_at_carrier, check_refinement_at_width,
    enforce_fail_closed,
};

/// Alive2 interprocedural contract exported bottom-up by a pure-DAG callee.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AliveCalleeSummary {
    pub name: String,
    pub op_tag: u16,
    pub param_tys: Vec<ElemTy>,
    pub param_domains: Vec<ValueDomain>,
    pub return_tys: Vec<ElemTy>,
    pub return_domains: Vec<ValueDomain>,
    pub effect_summary: CalleeEffectSummary,
    pub is_pure_dag: bool,
    pub has_internal_ub: bool,
    pub is_cyclic: bool,
}

impl AliveCalleeSummary {
    /// Fail-closed summary for cyclic or non-DAG SCCs.
    #[must_use]
    pub fn conservative_cycle(name: impl Into<String>, op_tag: u16) -> Self {
        Self {
            name: name.into(),
            op_tag,
            param_tys: Vec::new(),
            param_domains: Vec::new(),
            return_tys: Vec::new(),
            return_domains: Vec::new(),
            effect_summary: CalleeEffectSummary {
                read_groups_mask: 0,
                write_groups_mask: 0,
                touches_host_io: true,
                pure_when_guards_hold: false,
            },
            is_pure_dag: false,
            has_internal_ub: true,
            is_cyclic: true,
        }
    }
}

/// One node in a pure-DAG call graph for linear `O(|SCC|)` compositional TV.
#[derive(Clone, Debug)]
pub struct SccDagNode {
    pub op_tag: u16,
    pub src: Function,
    pub tgt: Function,
    pub callees: Vec<u16>,
    pub return_domains: Vec<ValueDomain>,
}

/// Report produced by compositional pure-DAG SCC translation validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SccTvReport {
    pub summaries: BTreeMap<u16, AliveCalleeSummary>,
    pub queries_executed: usize,
    pub all_proven: bool,
    pub first_counterexample: Option<(u16, PassSliceKind, TvStage, String)>,
}

fn check_acyclic_pure_dag(
    op_tag: u16,
    func: &Function,
    known: &BTreeMap<u16, AliveCalleeSummary>,
) -> Result<(), TvError> {
    for node in &func.nodes {
        match &node.op {
            Op::Theta { .. } => {
                return Err(TvError::UnsupportedIr(format!(
                    "callee {} (tag {op_tag}) contains Theta loop; not a pure DAG",
                    func.name
                )));
            }
            Op::HostEffect {
                op_tag: target_tag, ..
            } => {
                if *target_tag == op_tag {
                    return Err(TvError::UnsupportedIr(format!(
                        "self-recursive callee {} (tag {op_tag}) rejected fail-closed",
                        func.name
                    )));
                }
                match known.get(target_tag) {
                    Some(sum) if sum.is_pure_dag && !sum.is_cyclic => {}
                    _ => {
                        return Err(TvError::UnsupportedIr(format!(
                            "callee {} calls unsummarized or cyclic op_tag {target_tag}",
                            func.name
                        )));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Summarizes a pure-DAG leaf callee and discharges its postcondition contract via Z3.
pub fn summarize_pure_dag_callee(
    op_tag: u16,
    func: &Function,
    expected_ret_domains: &[ValueDomain],
    cfg: &AliveSliceConfig,
) -> Result<AliveCalleeSummary, TvError> {
    summarize_dag_callee_with_env(op_tag, func, expected_ret_domains, &BTreeMap::new(), cfg)
}

/// Summarizes a pure-DAG callee given already-verified summaries of its callees.
pub fn summarize_dag_callee_with_env(
    op_tag: u16,
    func: &Function,
    expected_ret_domains: &[ValueDomain],
    known_summaries: &BTreeMap<u16, AliveCalleeSummary>,
    cfg: &AliveSliceConfig,
) -> Result<AliveCalleeSummary, TvError> {
    if cfg.full_timeout_ms == 0 {
        return Err(TvError::InvalidIr(
            "scc_contract fail-closed: full_timeout_ms must be > 0".to_owned(),
        ));
    }
    func.validate()
        .map_err(|s| TvError::InvalidIr(s.to_string()))?;
    check_acyclic_pure_dag(op_tag, func, known_summaries)?;

    let effect_summary = CalleeEffectSummary::from_function(func);
    let mut param_tys = Vec::new();
    let mut param_domains = Vec::new();
    let root = &func.regions[func.root_region];
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        let is_buf = func.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
        if is_buf {
            continue;
        }
        let mut dom = node.ty.natural_domain();
        if let Some(p) = func.params.get(idx) {
            dom = dom.meet(p.domain);
        }
        param_tys.push(node.ty);
        param_domains.push(dom);
    }

    let mut builder = SmtBuilder::new();
    let inputs = allocate_alive_inputs(&mut builder, func, 64)?;
    let enc = encode_alive_function(
        &mut builder,
        func,
        "callee",
        &inputs,
        cfg.max_unroll,
        known_summaries,
    )?;
    for p in &enc.bound_preconds {
        builder.assert(p);
    }

    let mut any_poison = vec![enc.immediate_ub.clone()];
    for r in &enc.returns {
        any_poison.push(r.poison_smt.clone());
    }
    let ub_pred = smt_or(&any_poison);

    let mut ub_builder = builder.clone();
    ub_builder.assert(&ub_pred);
    let ub_raw = ub_builder.check_sat_with_z3(cfg.z3_path.as_deref(), cfg.full_timeout_ms)?;
    let has_internal_ub =
        enforce_fail_closed(ub_raw, PassSliceKind::OverflowTrap, TvStage::SccContract)?.is_some();

    let mut return_domains = Vec::with_capacity(func.return_tys.len());
    let mut post_violations = Vec::new();
    for (idx, &rty) in func.return_tys.iter().enumerate() {
        let dom = expected_ret_domains
            .get(idx)
            .copied()
            .unwrap_or_else(|| rty.natural_domain());
        return_domains.push(dom);
        if rty.is_mem_token() || dom == rty.natural_domain() {
            continue;
        }
        if let Some(rv) = enc.returns.get(idx) {
            let pred = domain_pred_at_carrier(&rv.val_smt, rty, dom, 64);
            post_violations.push(smt_and(&[smt_not(&ub_pred), smt_not(&pred)]));
        }
    }
    if !post_violations.is_empty() {
        let raw = builder.check_sat_slices_with_z3(
            cfg.z3_path.as_deref(),
            cfg.full_timeout_ms,
            &post_violations,
        )?;
        if enforce_fail_closed(raw, PassSliceKind::ConstantFold, TvStage::SccContract)?.is_some() {
            return Err(TvError::InvalidIr(format!(
                "callee {} (tag {op_tag}) violates exported return ValueDomain contract",
                func.name
            )));
        }
    }

    Ok(AliveCalleeSummary {
        name: func.name.clone(),
        op_tag,
        param_tys,
        param_domains,
        return_tys: func.return_tys.clone(),
        return_domains,
        effect_summary,
        is_pure_dag: true,
        has_internal_ub,
        is_cyclic: false,
    })
}

fn topo_order_dag(nodes: &[SccDagNode]) -> Result<Vec<usize>, TvError> {
    let mut tag_to_idx = BTreeMap::new();
    for (idx, n) in nodes.iter().enumerate() {
        if tag_to_idx.insert(n.op_tag, idx).is_some() {
            return Err(TvError::InvalidIr(format!(
                "duplicate SccDagNode op_tag {}",
                n.op_tag
            )));
        }
    }
    let mut state = vec![0u8; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    fn dfs(
        u: usize,
        nodes: &[SccDagNode],
        tag_to_idx: &BTreeMap<u16, usize>,
        state: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), TvError> {
        state[u] = 1;
        for &ctag in &nodes[u].callees {
            let &v = tag_to_idx.get(&ctag).ok_or_else(|| {
                TvError::InvalidIr(format!("missing callee op_tag {ctag} in SccDagNode list"))
            })?;
            match state[v] {
                1 => {
                    return Err(TvError::UnsupportedIr(format!(
                        "cyclic SCC edge {} -> {ctag} rejected fail-closed",
                        nodes[u].op_tag
                    )));
                }
                0 => dfs(v, nodes, tag_to_idx, state, order)?,
                _ => {}
            }
        }
        state[u] = 2;
        order.push(u);
        Ok(())
    }
    for idx in 0..nodes.len() {
        if state[idx] == 0 {
            dfs(idx, nodes, &tag_to_idx, &mut state, &mut order)?;
        }
    }
    let mut seen = BTreeSet::new();
    for &idx in &order {
        seen.insert(idx);
    }
    if seen.len() != nodes.len() {
        return Err(TvError::InvalidIr(
            "incomplete DAG topological order".to_owned(),
        ));
    }
    Ok(order)
}

/// Encodes an `Op::HostEffect` site using an `AliveCalleeSummary` when present,
/// enforcing callee parameter-domain preconditions and recording Ackermann congruence data.
pub(super) fn encode_host_effect_call(
    builder: &mut SmtBuilder,
    inputs: &AliveInputs,
    summaries: &BTreeMap<u16, AliveCalleeSummary>,
    prefix: &str,
    node: &Node,
    arg_syms: &[SymVal],
    call_sites: &mut Vec<CallSiteRecord>,
) -> Result<(SymVal, String), TvError> {
    let nid = node.id;
    let op_tag = match node.op {
        Op::HostEffect { op_tag, .. } => op_tag,
        _ => return Err(TvError::InvalidIr("expected HostEffect".to_owned())),
    };
    let bits = inputs.carrier_bits;
    let arg_vals: Vec<String> = arg_syms.iter().map(|s| s.val_smt.clone()).collect();
    let arg_poisons: Vec<String> = arg_syms.iter().map(|s| s.poison_smt.clone()).collect();
    if let Some(summary) = summaries.get(&op_tag) {
        if !summary.is_pure_dag {
            return Err(TvError::UnsupportedIr(format!(
                "non-pure-DAG callee {op_tag}"
            )));
        }
        let rty = summary.return_tys.first().copied().unwrap_or(node.ty);
        let rdom = summary
            .return_domains
            .first()
            .copied()
            .unwrap_or_else(|| rty.natural_domain());
        let ret_sym = if rty.is_mem_token() {
            bv_u64(0, bits)
        } else {
            let s = builder.declare_bv(&format!("{prefix}_call{nid}_{op_tag}"), bits);
            assert_domain_at_carrier(builder, &s, rty, rdom, bits);
            s
        };
        let mut ub_terms = arg_poisons;
        for (av, (pty, pdom)) in arg_vals.iter().zip(
            summary
                .param_tys
                .iter()
                .copied()
                .zip(summary.param_domains.iter().copied()),
        ) {
            if pdom != pty.natural_domain() {
                ub_terms.push(smt_not(&domain_pred_at_carrier(av, pty, pdom, bits)));
            }
        }
        let call_ub = smt_or(&ub_terms);
        call_sites.push(CallSiteRecord {
            op_tag,
            args: arg_vals,
            ret_sym: ret_sym.clone(),
            ret_poison: call_ub.clone(),
        });
        return Ok((
            SymVal {
                bits,
                val_smt: ret_sym,
                poison_smt: "false".to_owned(),
            },
            call_ub,
        ));
    }
    let call_ub = smt_or(&arg_poisons);
    let val_smt = if node.ty.is_mem_token() {
        bv_u64(0, bits)
    } else if let Some(sym) = inputs.host_effects.get(&nid) {
        sym.clone()
    } else {
        let sym = builder.declare_bv(&format!("{prefix}_heff{nid}"), bits);
        assert_domain_at_carrier(builder, &sym, node.ty, node.ty.natural_domain(), bits);
        sym
    };
    Ok((
        SymVal {
            bits,
            val_smt,
            poison_smt: "false".to_owned(),
        },
        call_ub,
    ))
}

/// Asserts Ackermann congruence axioms for shared pure-DAG `CalleeSummary` sites.
pub fn assert_call_site_congruence(
    builder: &mut SmtBuilder,
    src_calls: &[CallSiteRecord],
    tgt_calls: &[CallSiteRecord],
) {
    let all: Vec<&CallSiteRecord> = src_calls.iter().chain(tgt_calls.iter()).collect();
    for i in 0..all.len() {
        for j in (i + 1)..all.len() {
            let (ci, cj) = (all[i], all[j]);
            if ci.op_tag == cj.op_tag && ci.args.len() == cj.args.len() {
                let eq_args: Vec<String> = ci
                    .args
                    .iter()
                    .zip(cj.args.iter())
                    .map(|(a, b)| bveq(a, b))
                    .collect();
                let pre = if eq_args.is_empty() {
                    "true".to_owned()
                } else {
                    smt_and(&eq_args)
                };
                builder.assert(&smt_or(&[smt_not(&pre), bveq(&ci.ret_sym, &cj.ret_sym)]));
            }
        }
    }
}

/// Compositional linear `O(|SCC|)` translation validation over a pure-DAG call graph.
/// Each node is verified intraprocedurally against summarized callees (no exponential inlining).
pub fn verify_pure_dag_scc_compositional(
    nodes: &[SccDagNode],
    cfg: &AliveSliceConfig,
) -> Result<SccTvReport, TvError> {
    let order = topo_order_dag(nodes)?;
    verify_ordered_nodes(nodes, &order, cfg)
}

pub(super) fn verify_ordered_nodes(
    nodes: &[SccDagNode],
    order: &[usize],
    cfg: &AliveSliceConfig,
) -> Result<SccTvReport, TvError> {
    let mut summaries = BTreeMap::new();
    let mut queries_executed = 0usize;

    for &idx in order {
        let node = &nodes[idx];
        queries_executed += 1;
        let outcome = check_refinement_at_width(
            &node.src,
            &node.tgt,
            64,
            cfg.full_timeout_ms,
            cfg.max_unroll,
            &summaries,
            None,
            TvStage::SccContract,
            cfg,
        )?;
        if let SliceOutcome::Counterexample {
            slice,
            stage,
            model,
        } = outcome
        {
            return Ok(SccTvReport {
                summaries,
                queries_executed,
                all_proven: false,
                first_counterexample: Some((node.op_tag, slice, stage, model)),
            });
        }
        queries_executed += 1;
        let sum = summarize_dag_callee_with_env(
            node.op_tag,
            &node.tgt,
            &node.return_domains,
            &summaries,
            cfg,
        )?;
        summaries.insert(node.op_tag, sum);
    }

    Ok(SccTvReport {
        summaries,
        queries_executed,
        all_proven: true,
        first_counterexample: None,
    })
}
