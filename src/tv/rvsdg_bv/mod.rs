//! Bit-accurate SMT-LIB2 `QF_BV` (and `QF_ABV` for buffer memory) translation
//! of straight-line, `Gamma`-structured, and bounded `Theta` `zero-ir` RVSDG functions.

mod ops;

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId, ValueDomain};

/// Default concrete-counter and bounded symbolic loop unrolling limit for `Op::Theta`.
pub const DEFAULT_MAX_THETA_UNROLL: usize = 32;

pub use ops::return_values_equal;

use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_u64, bveq, bvne, cast_bv64_to_elem_ty, combine_smt_and,
    smt_and, smt_ite, smt_not, zero_extend,
};

/// Shared symbolic input carriers allocated once per equivalence query so that
/// source and target functions operate over identical inputs and initial memory.
#[derive(Clone, Debug)]
pub struct SharedBvInputs {
    pub scalar_args: Vec<String>,
    pub buf_lens: Vec<String>,
    pub initial_mems: Vec<String>,
    pub host_effects: BTreeMap<NodeId, String>,
}

/// Symbolic outputs and final buffer memory arrays produced by encoding a `Function`.
#[derive(Clone, Debug)]
pub struct EncodedFunctionBv {
    pub returns: Vec<String>,
    pub final_mems: Vec<String>,
}

/// Concrete and symbolic store-slot summary recorded while encoding a function,
/// enabling sound per-slot equivalence slicing for array outputs.
#[derive(Clone, Debug, Default)]
pub struct StoreSlots {
    pub concrete_slots: Vec<BTreeSet<u64>>,
    pub has_symbolic_store: Vec<bool>,
}

impl StoreSlots {
    #[must_use]
    pub fn new(num_bufs: usize) -> Self {
        Self {
            concrete_slots: vec![BTreeSet::new(); num_bufs],
            has_symbolic_store: vec![false; num_bufs],
        }
    }

    pub fn record(&mut self, buf_idx: usize, concrete_slot: Option<u64>) {
        if buf_idx >= self.concrete_slots.len() {
            return;
        }
        match concrete_slot {
            Some(slot) => {
                self.concrete_slots[buf_idx].insert(slot);
            }
            None => {
                self.has_symbolic_store[buf_idx] = true;
            }
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        for (dst, src) in self
            .concrete_slots
            .iter_mut()
            .zip(other.concrete_slots.iter())
        {
            dst.extend(src.iter().copied());
        }
        for (dst, src) in self
            .has_symbolic_store
            .iter_mut()
            .zip(other.has_symbolic_store.iter())
        {
            *dst |= *src;
        }
    }
}

/// Allocates shared symbolic input constants and asserts `func`'s input
/// `ValueDomain` preconditions and buffer declarations onto `builder`.
pub fn allocate_shared_inputs(
    builder: &mut SmtBuilder,
    func: &Function,
) -> Result<SharedBvInputs, TvError> {
    func.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;

    if func.nodes.iter().any(|n| n.ty == ElemTy::F32) || func.return_tys.contains(&ElemTy::F32) {
        builder.mark_uses_fp();
    }

    let root = &func.regions[func.root_region];
    let mut scalar_args = Vec::new();
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        let is_buf = func.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
        if is_buf {
            continue;
        }
        if node.ty == ElemTy::F32 {
            builder.mark_uses_fp();
            let fp32 = builder.declare_bv(&format!("in_arg_{}", scalar_args.len()), 32);
            let sym = builder.define_bv(
                &format!("in_arg_{}_z64", scalar_args.len()),
                64,
                &zero_extend(32, &fp32),
            );
            scalar_args.push(sym);
            continue;
        }
        if node.ty.is_float() {
            return Err(TvError::UnsupportedIr(format!(
                "floating-point parameter at node {arg_id} is outside QF_BV"
            )));
        }
        let sym = builder.declare_bv(&format!("in_arg_{}", scalar_args.len()), 64);
        let mut dom = node.ty.natural_domain();
        if let Some(p) = func.params.get(idx) {
            dom = dom.meet(p.domain);
        }
        if let Some(hint) = node.domain_hint {
            dom = dom.meet(hint);
        }
        builder.assert_value_domain(&sym, node.ty, dom);
        scalar_args.push(sym);
    }

    let mut buf_lens = Vec::with_capacity(func.bufs.len());
    let mut initial_mems = Vec::with_capacity(func.bufs.len());
    for decl in &func.bufs {
        let len_sym = builder.declare_bv(&format!("buf_len_{}", decl.id), 64);
        if let Some(known) = decl.known_len() {
            builder.assert(&bveq(&len_sym, &bv_u64(known as u64, 64)));
        } else {
            builder.assert_value_domain(
                &len_sym,
                ElemTy::U64,
                ValueDomain::range(0, i128::from(i64::MAX)),
            );
        }
        buf_lens.push(len_sym);

        let mem_sym = format!("buf_mem_init_{}", decl.id);
        initial_mems.push(mem_sym);
    }

    let uses_mem = func
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::Load { .. } | Op::Store { .. }));
    if uses_mem {
        for (i, sym) in initial_mems.iter_mut().enumerate() {
            *sym = builder.declare_array(&format!("buf_mem_{i}"));
        }
    }

    let mut host_effects = BTreeMap::new();
    for node in &func.nodes {
        if matches!(node.op, Op::HostEffect { .. }) && !node.ty.is_mem_token() {
            let sym = builder.declare_bv(&format!("host_eff_{}", node.id), 64);
            builder.assert_value_domain(&sym, node.ty, node.ty.natural_domain());
            host_effects.insert(node.id, sym);
        }
    }

    Ok(SharedBvInputs {
        scalar_args,
        buf_lens,
        initial_mems,
        host_effects,
    })
}

/// Encodes a straight-line, `Gamma`-structured, or bounded `Theta` RVSDG
/// `Function` into `QF_BV` (or `QF_ABV` when `Load`/`Store` ops are present) over `inputs`.
pub fn encode_function_bv(
    builder: &mut SmtBuilder,
    func: &Function,
    prefix: &str,
    inputs: &SharedBvInputs,
) -> Result<EncodedFunctionBv, TvError> {
    encode_function_bv_bounded(builder, func, prefix, inputs, DEFAULT_MAX_THETA_UNROLL)
}

/// Encodes an RVSDG `Function` into `QF_BV`/`QF_ABV` with an explicit `Op::Theta`
/// unrolling bound (`max_unroll`).
pub fn encode_function_bv_bounded(
    builder: &mut SmtBuilder,
    func: &Function,
    prefix: &str,
    inputs: &SharedBvInputs,
    max_unroll: usize,
) -> Result<EncodedFunctionBv, TvError> {
    let (encoded, _) =
        encode_function_bv_bounded_with_stores(builder, func, prefix, inputs, max_unroll)?;
    Ok(encoded)
}

/// Encodes an RVSDG `Function` into `QF_BV`/`QF_ABV` with an explicit `Op::Theta`
/// unrolling bound (`max_unroll`), also returning per-buffer store slots.
pub fn encode_function_bv_bounded_with_stores(
    builder: &mut SmtBuilder,
    func: &Function,
    prefix: &str,
    inputs: &SharedBvInputs,
    max_unroll: usize,
) -> Result<(EncodedFunctionBv, StoreSlots), TvError> {
    let (encoded, slots, bound_preconds) =
        encode_function_bv_bounded_with_bounds(builder, func, prefix, inputs, max_unroll)?;
    for pred in bound_preconds {
        builder.assert(&pred);
    }
    Ok((encoded, slots))
}

/// Maximum bounded-loop partition cells before keeping the existing exhaustive partition.
const MAX_PARTITION_CELLS: usize = 64;

fn combine_pred(a: &str, b: &str) -> String {
    combine_smt_and(a, b)
}

fn merge_partitions(cur: Vec<String>, next: Vec<String>) -> Vec<String> {
    if next.is_empty() {
        return cur;
    }
    if cur.is_empty() {
        return next;
    }
    if cur.len().saturating_mul(next.len()) <= MAX_PARTITION_CELLS {
        let mut combined = Vec::with_capacity(cur.len() * next.len());
        for a in &cur {
            for b in &next {
                let pred = combine_pred(a, b);
                if pred != "false" {
                    combined.push(pred);
                }
            }
        }
        if !combined.is_empty() {
            return combined;
        }
    }
    cur
}

/// Encodes an RVSDG `Function` into `QF_BV`/`QF_ABV` with an explicit `Op::Theta`
/// unrolling bound (`max_unroll`), returning store slots and bounded-unroll preconditions.
pub fn encode_function_bv_bounded_with_bounds(
    builder: &mut SmtBuilder,
    func: &Function,
    prefix: &str,
    inputs: &SharedBvInputs,
    max_unroll: usize,
) -> Result<(EncodedFunctionBv, StoreSlots, Vec<String>), TvError> {
    let (encoded, slots, bounds, _) =
        encode_function_bv_bounded_with_partition(builder, func, prefix, inputs, max_unroll)?;
    Ok((encoded, slots, bounds))
}

/// Encodes an RVSDG `Function` into `QF_BV`/`QF_ABV` with an explicit `Op::Theta`
/// unrolling bound (`max_unroll`), returning store slots, bounded-unroll
/// preconditions, and a candidate bounded-loop exit partition.
pub fn encode_function_bv_bounded_with_partition(
    builder: &mut SmtBuilder,
    func: &Function,
    prefix: &str,
    inputs: &SharedBvInputs,
    max_unroll: usize,
) -> Result<(EncodedFunctionBv, StoreSlots, Vec<String>, Vec<String>), TvError> {
    func.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;

    if func.nodes.iter().any(|n| n.ty == ElemTy::F32) || func.return_tys.contains(&ElemTy::F32) {
        builder.mark_uses_fp();
    }

    let mut env: BTreeMap<NodeId, String> = BTreeMap::new();
    let mut concrete: BTreeMap<NodeId, i64> = BTreeMap::new();
    let tuple_outs: BTreeMap<NodeId, Vec<String>> = BTreeMap::new();
    let tuple_conc: BTreeMap<NodeId, Vec<Option<i64>>> = BTreeMap::new();
    let mems = inputs.initial_mems.clone();
    let store_slots = StoreSlots::new(func.bufs.len());

    let root = &func.regions[func.root_region];
    let mut s_idx = 0usize;
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        let is_buf = func.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
        if is_buf {
            env.insert(arg_id, bv_u64(0, 64));
        } else {
            let sym = inputs.scalar_args.get(s_idx).ok_or_else(|| {
                TvError::InvalidIr(format!(
                    "function `{}` scalar arg count mismatch at slot {s_idx}",
                    func.name
                ))
            })?;
            env.insert(arg_id, sym.clone());
            let mut dom = node.ty.natural_domain();
            if let Some(p) = func.params.get(idx) {
                dom = dom.meet(p.domain);
            }
            if let Some(hint) = node.domain_hint {
                dom = dom.meet(hint);
            }
            if dom.lo == dom.hi && !dom.is_empty() {
                concrete.insert(arg_id, dom.lo as i64);
            }
            s_idx += 1;
        }
    }

    let mut ctx = EncodeCtx {
        builder,
        func,
        prefix,
        inputs,
        env,
        concrete,
        tuple_outs,
        tuple_conc,
        mems,
        store_slots,
        max_unroll,
        bound_preconds: Vec::new(),
        theta_depth: 0,
        partition: Vec::new(),
    };
    let returns = ctx.encode_region(func.root_region)?;

    Ok((
        EncodedFunctionBv {
            returns,
            final_mems: ctx.mems,
        },
        ctx.store_slots,
        ctx.bound_preconds,
        ctx.partition,
    ))
}

pub(super) struct EncodeCtx<'a> {
    pub(super) builder: &'a mut SmtBuilder,
    pub(super) func: &'a Function,
    pub(super) prefix: &'a str,
    pub(super) inputs: &'a SharedBvInputs,
    pub(super) env: BTreeMap<NodeId, String>,
    pub(super) concrete: BTreeMap<NodeId, i64>,
    pub(super) tuple_outs: BTreeMap<NodeId, Vec<String>>,
    pub(super) tuple_conc: BTreeMap<NodeId, Vec<Option<i64>>>,
    pub(super) mems: Vec<String>,
    pub(super) store_slots: StoreSlots,
    pub(super) max_unroll: usize,
    pub(super) bound_preconds: Vec<String>,
    pub(super) theta_depth: usize,
    pub(super) partition: Vec<String>,
}

impl<'a> EncodeCtx<'a> {
    fn encode_theta(
        &mut self,
        nid: NodeId,
        inputs: &[NodeId],
        body: RegionId,
        output_tys: &[ElemTy],
    ) -> Result<(), TvError> {
        let body_reg = &self.func.regions[body];
        if body_reg.arguments.len() != inputs.len() || body_reg.results.len() != inputs.len() + 1 {
            return Err(TvError::InvalidIr(format!(
                "Theta {nid} arity mismatch: inputs={}, body args={}, body res={}",
                inputs.len(),
                body_reg.arguments.len(),
                body_reg.results.len()
            )));
        }
        let mut init_vals = Vec::with_capacity(inputs.len());
        for (slot, &in_id) in inputs.iter().enumerate() {
            let barg = body_reg.arguments[slot];
            let bv = ops::lookup_env(&self.env, in_id, nid)?;
            let conc = self.concrete.get(&in_id).copied();
            init_vals.push((barg, bv, conc));
        }
        for (barg, bv, conc) in init_vals {
            self.env.insert(barg, bv);
            if let Some(c) = conc {
                self.concrete.insert(barg, c);
            } else {
                self.concrete.remove(&barg);
            }
        }

        let saved_partition = std::mem::take(&mut self.partition);
        self.theta_depth += 1;

        let mut running_cond: Option<String> = None;
        let mut exit_arms: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
        let mut step = 0usize;

        loop {
            step += 1;
            let res = self.encode_region(body)?;
            let cont_id = body_reg.results[0];
            let cont_conc = self.concrete.get(&cont_id).copied();

            if running_cond.is_none()
                && let Some(cont_val) = cont_conc
            {
                if cont_val == 0 {
                    let mut merged_outs = Vec::with_capacity(output_tys.len());
                    let mut merged_conc = Vec::with_capacity(output_tys.len());
                    for (idx, &out_ty) in output_tys.iter().enumerate() {
                        let raw_bv = res.get(idx + 1).ok_or_else(|| {
                            TvError::InvalidIr(format!("Theta {nid} missing output {idx}"))
                        })?;
                        let casted = cast_bv64_to_elem_ty(raw_bv, out_ty);
                        let bound = self.builder.define_bv(
                            &format!("{}_t{nid}_{idx}", self.prefix),
                            64,
                            &casted,
                        );
                        merged_outs.push(bound);
                        let next_id = body_reg.results[idx + 1];
                        merged_conc.push(
                            self.concrete
                                .get(&next_id)
                                .copied()
                                .map(|v| out_ty.cast_i64(v)),
                        );
                    }
                    self.tuple_outs.insert(nid, merged_outs);
                    self.tuple_conc.insert(nid, merged_conc);
                    self.theta_depth -= 1;
                    self.partition = saved_partition;
                    return Ok(());
                }
                if step >= self.max_unroll {
                    return Err(TvError::UnsupportedIr(format!(
                        "Theta loop at node {nid} exceeded max_unroll ({})",
                        self.max_unroll
                    )));
                }
            } else {
                let cont_bv = res.first().cloned().ok_or_else(|| {
                    TvError::InvalidIr(format!("Theta {nid} missing continue predicate"))
                })?;
                let is_exit = bveq(&cont_bv, &bv_u64(0, 64));
                let is_cont = bvne(&cont_bv, &bv_u64(0, 64));
                let exit_cond = match &running_cond {
                    None => is_exit,
                    Some(rc) => smt_and(&[rc.clone(), is_exit]),
                };
                let mut arm_outs = Vec::with_capacity(output_tys.len());
                for (idx, &out_ty) in output_tys.iter().enumerate() {
                    let raw_bv = res.get(idx + 1).ok_or_else(|| {
                        TvError::InvalidIr(format!("Theta {nid} missing output {idx}"))
                    })?;
                    let casted = cast_bv64_to_elem_ty(raw_bv, out_ty);
                    arm_outs.push(self.builder.define_bv(
                        &format!("{}_t{nid}_s{step}_{idx}", self.prefix),
                        64,
                        &casted,
                    ));
                }
                exit_arms.push((exit_cond, arm_outs, self.mems.clone()));
                running_cond = Some(match running_cond {
                    None => is_cont,
                    Some(rc) => smt_and(&[rc, is_cont]),
                });

                if step >= self.max_unroll {
                    if let Some(rc) = &running_cond {
                        self.bound_preconds.push(smt_not(rc));
                    }
                    break;
                }
            }

            let mut next_bindings = Vec::with_capacity(inputs.len());
            for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                let next_id = body_reg.results[slot + 1];
                let next_bv = res.get(slot + 1).cloned().ok_or_else(|| {
                    TvError::InvalidIr(format!("Theta {nid} missing next slot {slot}"))
                })?;
                let next_conc = self.concrete.get(&next_id).copied();
                next_bindings.push((barg, next_bv, next_conc));
            }
            for (barg, bv, conc) in next_bindings {
                self.env.insert(barg, bv);
                if let Some(c) = conc {
                    self.concrete.insert(barg, c);
                } else {
                    self.concrete.remove(&barg);
                }
            }
        }

        self.theta_depth -= 1;
        if exit_arms.is_empty() {
            return Err(TvError::UnsupportedIr(format!(
                "Theta loop at node {nid} produced no exit path"
            )));
        }
        if self.theta_depth == 0 && exit_arms.len() > 1 {
            let theta_parts: Vec<String> = exit_arms.iter().map(|(c, _, _)| c.clone()).collect();
            self.partition = merge_partitions(saved_partition, theta_parts);
        } else {
            self.partition = saved_partition;
        }
        let mut merged_outs = Vec::with_capacity(output_tys.len());
        for (idx, &out_ty) in output_tys.iter().enumerate() {
            let mut expr = exit_arms.last().unwrap().1[idx].clone();
            for (cond, vals, _) in exit_arms[..exit_arms.len() - 1].iter().rev() {
                expr = smt_ite(cond, &vals[idx], &expr);
            }
            let casted = cast_bv64_to_elem_ty(&expr, out_ty);
            merged_outs.push(self.builder.define_bv(
                &format!("{}_t{nid}_{idx}", self.prefix),
                64,
                &casted,
            ));
        }

        let uses_mem = self
            .func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Load { .. } | Op::Store { .. }));
        if uses_mem {
            for m_idx in 0..self.mems.len() {
                let first_mem = &exit_arms[0].2[m_idx];
                if exit_arms.iter().all(|(_, _, ms)| &ms[m_idx] == first_mem) {
                    self.mems[m_idx] = first_mem.clone();
                } else {
                    let mut expr = exit_arms.last().unwrap().2[m_idx].clone();
                    for (cond, _, ms) in exit_arms[..exit_arms.len() - 1].iter().rev() {
                        expr = smt_ite(cond, &ms[m_idx], &expr);
                    }
                    self.mems[m_idx] = self
                        .builder
                        .define_array(&format!("{}_t{nid}_mem{m_idx}", self.prefix), &expr);
                }
            }
        }

        self.tuple_outs.insert(nid, merged_outs);
        self.tuple_conc.remove(&nid);
        Ok(())
    }

    fn encode_gamma(
        &mut self,
        nid: NodeId,
        pred: NodeId,
        g_inputs: &[NodeId],
        branches: &[RegionId],
        output_tys: &[ElemTy],
    ) -> Result<(), TvError> {
        if branches.is_empty() {
            return Err(TvError::InvalidIr(format!(
                "Gamma node {nid} has zero branches"
            )));
        }
        let pred_bv = ops::lookup_env(&self.env, pred, nid)?;
        let base_mems = self.mems.clone();
        let saved_partition = std::mem::take(&mut self.partition);
        let mut branch_results: Vec<Vec<String>> = Vec::with_capacity(branches.len());
        let mut branch_mems: Vec<Vec<String>> = Vec::with_capacity(branches.len());
        let mut branch_partitions: Vec<Vec<String>> = Vec::with_capacity(branches.len());

        for &br_id in branches {
            let br_reg = &self.func.regions[br_id];
            for (slot, &in_id) in g_inputs.iter().enumerate() {
                let in_val = ops::lookup_env(&self.env, in_id, nid)?;
                let arg_id = br_reg.arguments[slot];
                self.env.insert(arg_id, in_val);
                if let Some(c) = self.concrete.get(&in_id).copied() {
                    self.concrete.insert(arg_id, c);
                } else {
                    self.concrete.remove(&arg_id);
                }
            }
            self.mems = base_mems.clone();
            self.partition.clear();
            let res = self.encode_region(br_id)?;
            branch_partitions.push(std::mem::take(&mut self.partition));
            branch_results.push(res);
            branch_mems.push(self.mems.clone());
        }
        self.mems = base_mems.clone();
        if self.theta_depth == 0 && branch_partitions.iter().any(|p| !p.is_empty()) {
            let mut prev_conds = Vec::with_capacity(branches.len());
            let mut gamma_part = Vec::new();
            for (br_idx, br_part) in branch_partitions.into_iter().enumerate() {
                let cond = if branches.len() == 1 {
                    "true".to_owned()
                } else if br_idx + 1 == branches.len() {
                    smt_not(&crate::tv::smt2::smt_or(&prev_conds))
                } else if br_idx == 0 {
                    let c = crate::tv::smt2::bvsle(&pred_bv, &bv_u64(0, 64));
                    prev_conds.push(c.clone());
                    c
                } else {
                    let c = bveq(&pred_bv, &bv_u64(br_idx as u64, 64));
                    prev_conds.push(c.clone());
                    c
                };
                if br_part.is_empty() {
                    if cond != "false" {
                        gamma_part.push(cond);
                    }
                } else {
                    for cell in br_part {
                        let combined = combine_pred(&cond, &cell);
                        if combined != "false" {
                            gamma_part.push(combined);
                        }
                    }
                }
            }
            self.partition = merge_partitions(saved_partition, gamma_part);
        } else {
            self.partition = saved_partition;
        }

        let mut merged_outs = Vec::with_capacity(output_tys.len());
        for (out_idx, out_ty) in output_tys.iter().enumerate() {
            let mut combined = branch_results
                .last()
                .and_then(|v| v.get(out_idx))
                .cloned()
                .ok_or_else(|| {
                    TvError::InvalidIr(format!("Gamma {nid} missing output {out_idx}"))
                })?;
            for br_idx in (0..branches.len() - 1).rev() {
                let br_val = &branch_results[br_idx][out_idx];
                let cond = if br_idx == 0 {
                    crate::tv::smt2::bvsle(&pred_bv, &bv_u64(0, 64))
                } else {
                    bveq(&pred_bv, &bv_u64(br_idx as u64, 64))
                };
                combined = smt_ite(&cond, br_val, &combined);
            }
            let casted = cast_bv64_to_elem_ty(&combined, *out_ty);
            let bound =
                self.builder
                    .define_bv(&format!("{}_g{nid}_{out_idx}", self.prefix), 64, &casted);
            merged_outs.push(bound);
        }

        let uses_mem = self
            .func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Load { .. } | Op::Store { .. }));
        if uses_mem {
            for m_idx in 0..self.mems.len() {
                let mut combined_mem = branch_mems
                    .last()
                    .map(|v| v[m_idx].clone())
                    .unwrap_or_else(|| base_mems[m_idx].clone());
                for br_idx in (0..branches.len() - 1).rev() {
                    let cond = if br_idx == 0 {
                        crate::tv::smt2::bvsle(&pred_bv, &bv_u64(0, 64))
                    } else {
                        bveq(&pred_bv, &bv_u64(br_idx as u64, 64))
                    };
                    combined_mem = smt_ite(&cond, &branch_mems[br_idx][m_idx], &combined_mem);
                }
                self.mems[m_idx] = self
                    .builder
                    .define_array(&format!("{}_g{nid}_mem{m_idx}", self.prefix), &combined_mem);
            }
        }

        self.tuple_outs.insert(nid, merged_outs);
        self.tuple_conc.remove(&nid);
        Ok(())
    }

    pub(super) fn encode_region(&mut self, region_id: RegionId) -> Result<Vec<String>, TvError> {
        let region = &self.func.regions[region_id];
        for &nid in &region.nodes {
            let node = &self.func.nodes[nid];
            if node.ty.is_float() && node.ty != ElemTy::F32 {
                return Err(TvError::UnsupportedIr(format!(
                    "floating-point node {nid} is outside QF_BV"
                )));
            }
            match &node.op {
                Op::RegionArg { .. } => {}
                Op::Theta {
                    inputs,
                    body,
                    output_tys,
                } => {
                    self.encode_theta(nid, inputs, *body, output_tys)?;
                }
                Op::Gamma {
                    pred,
                    inputs: g_inputs,
                    branches,
                    output_tys,
                } => {
                    self.encode_gamma(nid, *pred, g_inputs, branches, output_tys)?;
                }
                Op::Project { owner, index } => {
                    let outs = self.tuple_outs.get(owner).ok_or_else(|| {
                        TvError::InvalidIr(format!("Project {nid} missing tuple owner {owner}"))
                    })?;
                    let val = outs.get(*index).ok_or_else(|| {
                        TvError::InvalidIr(format!("Project {nid} index {index} out of bounds"))
                    })?;
                    self.env.insert(nid, val.clone());
                    if let Some(c) = self
                        .tuple_conc
                        .get(owner)
                        .and_then(|v| v.get(*index))
                        .copied()
                        .flatten()
                    {
                        self.concrete.insert(nid, c);
                    } else {
                        self.concrete.remove(&nid);
                    }
                }
                _ => {
                    let raw = self.encode_scalar_op(node)?;
                    let casted = cast_bv64_to_elem_ty(&raw, node.ty);
                    let sym =
                        self.builder
                            .define_bv(&format!("{}_n{nid}", self.prefix), 64, &casted);
                    self.env.insert(nid, sym);
                    if let Some(conc) = self.eval_concrete_op(node) {
                        self.concrete.insert(nid, node.ty.cast_i64(conc));
                    } else {
                        self.concrete.remove(&nid);
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(region.results.len());
        for &rid in &region.results {
            out.push(ops::lookup_env(&self.env, rid, rid)?);
        }
        Ok(out)
    }
}

/// Validates bit-for-bit semantic refinement between two straight-line,
/// `Gamma`-structured, or bounded `Theta` RVSDG functions (`src` and `tgt`).
pub fn validate_ir_refinement(src: &Function, tgt: &Function) -> Result<TvVerdict, TvError> {
    src.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;
    tgt.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;

    if src.bufs.len() != tgt.bufs.len() {
        return Err(TvError::InvalidIr(format!(
            "buffer count mismatch: src {} != tgt {}",
            src.bufs.len(),
            tgt.bufs.len()
        )));
    }
    if src.return_tys.len() != tgt.return_tys.len() {
        return Err(TvError::InvalidIr(format!(
            "return arity mismatch: src {} != tgt {}",
            src.return_tys.len(),
            tgt.return_tys.len()
        )));
    }

    let mut builder = SmtBuilder::new();
    let inputs = allocate_shared_inputs(&mut builder, src)?;
    let (src_out, _, src_bounds) = encode_function_bv_bounded_with_bounds(
        &mut builder,
        src,
        "src",
        &inputs,
        DEFAULT_MAX_THETA_UNROLL,
    )?;
    let (tgt_out, _, tgt_bounds) = encode_function_bv_bounded_with_bounds(
        &mut builder,
        tgt,
        "tgt",
        &inputs,
        DEFAULT_MAX_THETA_UNROLL,
    )?;

    for pred in src_bounds.into_iter().chain(tgt_bounds) {
        builder.assert(&pred);
    }

    if src_out.returns.len() != tgt_out.returns.len() {
        return Err(TvError::InvalidIr(format!(
            "root result count mismatch: src {} != tgt {}",
            src_out.returns.len(),
            tgt_out.returns.len()
        )));
    }

    let mut eq_terms = Vec::with_capacity(src_out.returns.len() + src_out.final_mems.len());
    for (idx, (s_ret, t_ret)) in src_out
        .returns
        .iter()
        .zip(tgt_out.returns.iter())
        .enumerate()
    {
        let ty = src.return_tys.get(idx).copied().unwrap_or(ElemTy::I64);
        if ty.is_mem_token() {
            continue;
        }
        eq_terms.push(return_values_equal(s_ret, t_ret, ty));
    }

    let uses_mem = src
        .nodes
        .iter()
        .chain(tgt.nodes.iter())
        .any(|n| matches!(n.op, Op::Store { .. }));
    if uses_mem {
        for (s_mem, t_mem) in src_out.final_mems.iter().zip(tgt_out.final_mems.iter()) {
            eq_terms.push(bveq(s_mem, t_mem));
        }
    }

    builder.assert(&smt_not(&smt_and(&eq_terms)));
    builder.check_sat()
}
