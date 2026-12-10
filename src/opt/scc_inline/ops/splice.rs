use std::collections::{BTreeMap, BTreeSet};

use crate::cli::closed_loop::phi_compose::{
    DEFAULT_CALL_BOUNDARY_MC, ElemLayout, PHI_MAX_FUSED_GPRS, PHI_MAX_FUSED_VECS, PhiBudget,
    PhiPlanKind, PhiPolicy, PhiSubspace, estimate_function_phi_kernel, select_phi_subspace,
};
use crate::ir::closed_loop::MODULE_MULTI_VERSION_L1I_CAP_BYTES;
use crate::ir::{DangerSignal, ElemTy, Function, Node, NodeId, Op, RegionId, RegionKind};
use crate::opt::ir_util::{remap_op_ids, resolve_subst_slice, try_clone_op_mapped};

use super::super::types::{CalleeEligibility, InlineBudget, ResolvedCallSite};

pub(crate) struct SpliceOutcome {
    pub ret_node: NodeId,
    pub mem_out: NodeId,
    pub callee_to_caller: Vec<Option<NodeId>>,
    pub reg_map: BTreeMap<RegionId, RegionId>,
    pub added_nodes: usize,
}

struct SpliceCtx<'a> {
    callee: &'a Function,
    dst: &'a mut Function,
    mapped_mem: NodeId,
    buf_remap: Vec<u8>,
    callee_map: Vec<Option<NodeId>>,
    reg_map: BTreeMap<RegionId, RegionId>,
    added: usize,
}

impl<'a> SpliceCtx<'a> {
    fn push_node(
        &mut self,
        region: RegionId,
        ty: ElemTy,
        op: Op,
        checked_overflow: bool,
        domain_hint: Option<crate::ir::ValueDomain>,
    ) -> NodeId {
        let id = self.dst.nodes.len();
        self.dst.nodes.push(Node {
            id,
            region,
            ty,
            op,
            checked_overflow,
            domain_hint,
        });
        self.added += 1;
        id
    }

    fn map_id(&self, id: NodeId) -> Result<NodeId, DangerSignal> {
        self.callee_map
            .get(id)
            .copied()
            .flatten()
            .ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("scc_inline unmapped callee node {id}"),
            })
    }

    fn remap_buf_in_op(&self, op: &mut Op) {
        let map_b = |b: &mut u8| {
            if let Some(&fb) = self.buf_remap.get(usize::from(*b)) {
                *b = fb;
            }
        };
        match op {
            Op::BufPtr(b)
            | Op::SliceLen(b)
            | Op::Load { buf: b, .. }
            | Op::Store { buf: b, .. }
            | Op::Init { buf: b, .. } => map_b(b),
            _ => {}
        }
    }

    fn splice_region(
        &mut self,
        src_rid: RegionId,
        dst_rid: RegionId,
        is_root: bool,
        out_root: Option<&mut Vec<NodeId>>,
    ) -> Result<(), DangerSignal> {
        let src_reg =
            self.callee
                .regions
                .get(src_rid)
                .ok_or_else(|| DangerSignal::MalformedBinary {
                    detail: format!("scc_inline missing region {src_rid}"),
                })?;
        self.reg_map.insert(src_rid, dst_rid);
        if !is_root {
            let arg_ids = src_reg.arguments.clone();
            for arg_id in arg_ids {
                let arg = &self.callee.nodes[arg_id];
                let new_arg = self.dst.add_region_arg(dst_rid, arg.ty, arg.domain_hint);
                self.callee_map[arg_id] = Some(new_arg);
            }
        }

        let src_nodes = self.callee.regions[src_rid].nodes.clone();
        let mut local_nodes = if is_root { None } else { Some(Vec::new()) };
        for src_nid in src_nodes {
            let src_node = self.callee.nodes[src_nid].clone();
            let new_nid = match &src_node.op {
                Op::MemInit => {
                    self.callee_map[src_nid] = Some(self.mapped_mem);
                    continue;
                }
                Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    output_tys,
                } => {
                    let new_pred = self.map_id(*pred)?;
                    let mut new_inputs = Vec::with_capacity(inputs.len());
                    for &in_id in inputs {
                        new_inputs.push(self.map_id(in_id)?);
                    }
                    let mut new_branches = Vec::with_capacity(branches.len());
                    for &br in branches {
                        let new_br = self.dst.new_region(dst_rid, RegionKind::Root);
                        self.splice_region(br, new_br, false, None)?;
                        new_branches.push(new_br);
                    }
                    let nid = self.push_node(
                        dst_rid,
                        src_node.ty,
                        Op::Gamma {
                            pred: new_pred,
                            inputs: new_inputs,
                            branches: new_branches.clone(),
                            output_tys: output_tys.clone(),
                        },
                        src_node.checked_overflow,
                        src_node.domain_hint,
                    );
                    for (branch_idx, br) in new_branches.into_iter().enumerate() {
                        self.dst.regions[br].kind = RegionKind::GammaBranch {
                            gamma_node: nid,
                            branch_idx,
                        };
                    }
                    nid
                }
                Op::Theta {
                    inputs,
                    body,
                    output_tys,
                } => {
                    let mut new_inputs = Vec::with_capacity(inputs.len());
                    for &in_id in inputs {
                        new_inputs.push(self.map_id(in_id)?);
                    }
                    let new_body = self
                        .dst
                        .new_region(dst_rid, RegionKind::ThetaBody { theta_node: 0 });
                    self.splice_region(*body, new_body, false, None)?;
                    let nid = self.push_node(
                        dst_rid,
                        src_node.ty,
                        Op::Theta {
                            inputs: new_inputs,
                            body: new_body,
                            output_tys: output_tys.clone(),
                        },
                        src_node.checked_overflow,
                        src_node.domain_hint,
                    );
                    self.dst.regions[new_body].kind = RegionKind::ThetaBody { theta_node: nid };
                    nid
                }
                _ => {
                    let mut new_op = try_clone_op_mapped(&src_node.op, |id| self.map_id(id))?;
                    self.remap_buf_in_op(&mut new_op);
                    self.push_node(
                        dst_rid,
                        src_node.ty,
                        new_op,
                        src_node.checked_overflow,
                        src_node.domain_hint,
                    )
                }
            };
            self.callee_map[src_nid] = Some(new_nid);
            if let Some(ref mut v) = local_nodes {
                v.push(new_nid);
            }
        }

        if let Some(out_vec) = out_root {
            for &src_nid in &self.callee.regions[src_rid].nodes {
                if !matches!(self.callee.nodes[src_nid].op, Op::MemInit)
                    && let Some(new_nid) = self.callee_map[src_nid]
                {
                    out_vec.push(new_nid);
                }
            }
        } else if let Some(nodes) = local_nodes {
            self.dst.regions[dst_rid].nodes = nodes;
            let res_ids = self.callee.regions[src_rid].results.clone();
            let mut mapped_res = Vec::with_capacity(res_ids.len());
            for rid in res_ids {
                mapped_res.push(self.map_id(rid)?);
            }
            self.dst.set_results(dst_rid, mapped_res);
        }

        let guards = self.callee.regions[src_rid].proof_guards.clone();
        for (op_id, guard_id) in guards {
            if let (Some(mo), Some(mg)) = (
                self.callee_map.get(op_id).copied().flatten(),
                self.callee_map.get(guard_id).copied().flatten(),
            ) {
                self.dst.regions[dst_rid].proof_guards.insert(mo, mg);
            }
        }
        Ok(())
    }

    /// Maps dead/detached nodes left in `callee.nodes` after pruning/lowering
    /// so every entry in `0..callee.nodes.len()` receives an injective caller ID
    /// without polluting live `dst.regions` node lists.
    fn map_detached_nodes(&mut self, dst_rid: RegionId) {
        for nid in 0..self.callee.nodes.len() {
            if self.callee_map[nid].is_none() {
                let mapped = match &self.callee.nodes[nid].op {
                    Op::MemInit => self.mapped_mem,
                    _ => self.push_node(dst_rid, ElemTy::I64, Op::ConstInt(0), false, None),
                };
                self.callee_map[nid] = Some(mapped);
            }
        }
    }
}

pub(crate) fn splice_callee_at_site(
    dst: &mut Function,
    dst_rid: RegionId,
    callee: &Function,
    mapped_mem: NodeId,
    mapped_args: &[NodeId],
    buf_map: &[(u8, u8)],
    out_nodes: &mut Vec<NodeId>,
) -> Result<SpliceOutcome, DangerSignal> {
    let root_args = &callee.regions[callee.root_region].arguments;
    if root_args.len() != mapped_args.len() {
        return Err(DangerSignal::MalformedBinary {
            detail: "scc_inline param arity mismatch".to_owned(),
        });
    }
    let mut buf_remap = vec![0u8; callee.bufs.len()];
    for &(gb, fb) in buf_map {
        if let Some(slot) = buf_remap.get_mut(usize::from(gb)) {
            *slot = fb;
        }
    }
    let mut callee_map = vec![None; callee.nodes.len()];
    for (&g_arg, &f_arg) in root_args.iter().zip(mapped_args.iter()) {
        callee_map[g_arg] = Some(f_arg);
    }

    let mut ctx = SpliceCtx {
        callee,
        dst,
        mapped_mem,
        buf_remap,
        callee_map,
        reg_map: BTreeMap::new(),
        added: 0,
    };
    ctx.splice_region(callee.root_region, dst_rid, true, Some(out_nodes))?;
    ctx.map_detached_nodes(dst_rid);

    let last_mem = callee.regions[callee.root_region]
        .nodes
        .iter()
        .rev()
        .copied()
        .find(|&id| callee.nodes[id].ty == ElemTy::MemToken);
    let mem_out = match last_mem {
        Some(lm) => ctx.map_id(lm)?,
        None => mapped_mem,
    };
    let ret_node = if callee.return_tys.is_empty() {
        mem_out
    } else {
        let ret_src = callee.regions[callee.root_region].results[0];
        ctx.map_id(ret_src)?
    };
    Ok(SpliceOutcome {
        ret_node,
        mem_out,
        callee_to_caller: ctx.callee_map,
        reg_map: ctx.reg_map,
        added_nodes: ctx.added,
    })
}

pub(crate) struct CallerRewriteResult {
    pub sited_outcomes: Vec<(ResolvedCallSite, SpliceOutcome)>,
    pub caller_subst: Vec<Option<NodeId>>,
    pub nodes_added: usize,
    pub host_effects_dissolved: usize,
}

fn count_live_across_site(caller: &Function, rid: RegionId, call_node: NodeId) -> usize {
    let nodes = &caller.regions[rid].nodes;
    let Some(call_pos) = nodes.iter().position(|&nid| nid == call_node) else {
        return 0;
    };
    let n = caller.nodes.len();
    let mut last_use = vec![0usize; n];
    let mut ops_buf = Vec::new();
    for (pos, &nid) in nodes.iter().enumerate() {
        ops_buf.clear();
        caller.nodes[nid].op.operands(&mut ops_buf);
        for &inp in &ops_buf {
            if inp < n {
                last_use[inp] = last_use[inp].max(pos);
            }
        }
    }
    for &res in &caller.regions[rid].results {
        if res < n {
            last_use[res] = nodes.len();
        }
    }
    let mut live = BTreeSet::new();
    for &nid in &nodes[..call_pos] {
        let node = &caller.nodes[nid];
        let ty = node.ty;
        if !matches!(node.op, Op::ConstInt(_) | Op::ConstF32(_) | Op::MemInit)
            && !ty.is_mem_token()
            && ty != ElemTy::Bool
            && !ty.is_float()
            && last_use[nid] > call_pos
        {
            live.insert(nid);
        }
    }
    live.len().saturating_sub(caller.params.len().min(6))
}

fn phi_allows_site(
    caller: &Function,
    callee: &Function,
    site: &ResolvedCallSite,
    budget: &InlineBudget,
    used_module_nodes: usize,
    used_caller_nodes: usize,
) -> bool {
    let mut caller_spec = estimate_function_phi_kernel(0, caller, None, None, None);
    let mut callee_spec = estimate_function_phi_kernel(site.callee_fid, callee, None, None, None);
    caller_spec.touches_host_io = false;
    caller_spec.tokens.clear();
    if caller_spec.layout == ElemLayout::Scalar && callee_spec.layout != ElemLayout::Scalar {
        caller_spec.layout = callee_spec.layout;
    } else if callee_spec.layout == ElemLayout::Scalar && caller_spec.layout != ElemLayout::Scalar {
        callee_spec.layout = caller_spec.layout;
    }
    let fused_layout = caller_spec.layout;
    let shuffle_mc = if caller_spec.layout == callee_spec.layout {
        0
    } else {
        DEFAULT_CALL_BOUNDARY_MC + 4
    };
    let live_across = count_live_across_site(caller, site.region, site.call_node);
    // Only trigger G2 pre-inline rejection when fusion is genuinely superadditive;
    // final exact post-Ershov <= 14 enforcement runs in O_1 + verify_inline_tcb_boundary.
    let gpr_overflow = callee_spec.peak_gprs > 0
        && live_across.saturating_add(callee_spec.peak_gprs) > PHI_MAX_FUSED_GPRS;
    let fused_peak_gprs = if gpr_overflow {
        live_across.saturating_add(callee_spec.peak_gprs)
    } else {
        live_across
            .saturating_add(callee_spec.peak_gprs)
            .min(PHI_MAX_FUSED_GPRS)
    };
    let vec_overflow = callee_spec.peak_vecs > 0
        && caller_spec.peak_vecs.saturating_add(callee_spec.peak_vecs) > PHI_MAX_FUSED_VECS;
    let fused_peak_vecs = if vec_overflow {
        caller_spec.peak_vecs.saturating_add(callee_spec.peak_vecs)
    } else {
        caller_spec
            .peak_vecs
            .saturating_add(callee_spec.peak_vecs)
            .min(PHI_MAX_FUSED_VECS)
    };
    let rem_nodes = budget
        .max_module_growth
        .saturating_sub(used_module_nodes)
        .min(budget.max_caller_growth.saturating_sub(used_caller_nodes));
    let phi_budget = PhiBudget {
        remaining_l1i_bytes: rem_nodes.saturating_mul(16),
        l1i_cap_bytes: MODULE_MULTI_VERSION_L1I_CAP_BYTES
            .max(budget.max_module_growth.saturating_mul(16)),
    };
    let fused_est_mc = caller_spec.est_mc.saturating_add(callee_spec.est_mc);
    let subspace = PhiSubspace {
        kernels: vec![caller_spec, callee_spec],
        boundary_mc: DEFAULT_CALL_BOUNDARY_MC,
        fused_est_mc,
        fused_peak_gprs,
        fused_peak_vecs,
        fused_hot_spills: 0,
        fused_cold_spills: 0,
        fused_l1i_bytes: callee.nodes.len().saturating_mul(16),
        fused_layout,
        shuffle_mc,
        l1_store_fwd_stall_mc: 0,
        touches_host_io: false,
        host_fallback_mc: None,
    };
    select_phi_subspace(&subspace, &PhiPolicy::default(), &phi_budget).kind
        == PhiPlanKind::GlobalFused
}

pub(crate) fn apply_sites_to_caller(
    caller: &mut Function,
    funcs_snapshot: &[Function],
    sites: Vec<ResolvedCallSite>,
    eligs: &[CalleeEligibility],
    budget: &InlineBudget,
    module_added: usize,
) -> Result<CallerRewriteResult, DangerSignal> {
    let mut selected = BTreeMap::new();
    let mut companion_map = BTreeMap::new();
    let mut caller_added = 0usize;
    for site in sites {
        let cost = eligs[site.callee_fid].node_count;
        if caller_added + cost > budget.max_caller_growth
            || module_added + caller_added + cost > budget.max_module_growth
        {
            continue;
        }
        if !phi_allows_site(
            caller,
            &funcs_snapshot[site.callee_fid],
            &site,
            budget,
            module_added + caller_added,
            caller_added,
        ) {
            continue;
        }
        caller_added += cost;
        if let Some(cm) = site.companion_mem_node {
            companion_map.insert(cm, site.call_node);
        }
        selected.insert(site.call_node, site);
    }

    let caller_subst = vec![None; caller.nodes.len()];
    let mut result = CallerRewriteResult {
        sited_outcomes: Vec::new(),
        caller_subst: Vec::new(),
        nodes_added: 0,
        host_effects_dissolved: 0,
    };
    if selected.is_empty() {
        result.caller_subst = caller_subst;
        return Ok(result);
    }

    let mut ctx = RewriteCtx {
        funcs_snapshot,
        selected: &selected,
        companion_map: &companion_map,
        dissolved_mem_out: BTreeMap::new(),
        caller_subst,
        result,
    };
    rewrite_caller_region(caller, caller.root_region, &mut ctx)?;
    ctx.result.caller_subst = ctx.caller_subst;
    Ok(ctx.result)
}

struct RewriteCtx<'a> {
    funcs_snapshot: &'a [Function],
    selected: &'a BTreeMap<NodeId, ResolvedCallSite>,
    companion_map: &'a BTreeMap<NodeId, NodeId>,
    dissolved_mem_out: BTreeMap<NodeId, NodeId>,
    caller_subst: Vec<Option<NodeId>>,
    result: CallerRewriteResult,
}

fn rewrite_caller_region(
    caller: &mut Function,
    rid: RegionId,
    ctx: &mut RewriteCtx<'_>,
) -> Result<(), DangerSignal> {
    let old_nodes = std::mem::take(&mut caller.regions[rid].nodes);
    let mut new_nodes = Vec::with_capacity(old_nodes.len());

    for nid in old_nodes {
        let _ = remap_op_ids(&mut caller.nodes[nid].op, |id| {
            resolve_subst_slice(&ctx.caller_subst, id)
        });

        if let Some(&call_nid) = ctx.companion_map.get(&nid)
            && let Some(&mem_out) = ctx.dissolved_mem_out.get(&call_nid)
        {
            ctx.caller_subst[nid] = Some(mem_out);
            caller.nodes[nid].op = Op::MemInit;
            ctx.result.host_effects_dissolved += 1;
            continue;
        }

        if let Some(site) = ctx.selected.get(&nid)
            && let Op::HostEffect { mem, args, .. } = caller.nodes[nid].op.clone()
        {
            let callee = &ctx.funcs_snapshot[site.callee_fid];
            let outcome = splice_callee_at_site(
                caller,
                rid,
                callee,
                mem,
                &args,
                &site.buf_map,
                &mut new_nodes,
            )?;
            ctx.caller_subst[nid] = Some(outcome.ret_node);
            caller.nodes[nid].op = if caller.nodes[nid].ty.is_mem_token() {
                Op::MemInit
            } else {
                Op::ConstInt(0)
            };
            ctx.dissolved_mem_out.insert(nid, outcome.mem_out);
            ctx.result.nodes_added += outcome.added_nodes;
            ctx.result.host_effects_dissolved += 1;
            let mut updated_site = site.clone();
            updated_site.mem_in = mem;
            updated_site.param_map = args;
            ctx.result.sited_outcomes.push((updated_site, outcome));
            continue;
        }

        new_nodes.push(nid);
        match caller.nodes[nid].op.clone() {
            Op::Gamma { branches, .. } => {
                for br in branches {
                    rewrite_caller_region(caller, br, ctx)?;
                }
            }
            Op::Theta { body, .. } => {
                rewrite_caller_region(caller, body, ctx)?;
            }
            _ => {}
        }
    }

    caller.regions[rid].nodes = new_nodes;
    for res in &mut caller.regions[rid].results {
        *res = resolve_subst_slice(&ctx.caller_subst, *res);
    }
    if !caller.regions[rid].proof_guards.is_empty() {
        let old_guards = std::mem::take(&mut caller.regions[rid].proof_guards);
        for (k, v) in old_guards {
            caller.regions[rid].proof_guards.insert(
                resolve_subst_slice(&ctx.caller_subst, k),
                resolve_subst_slice(&ctx.caller_subst, v),
            );
        }
    }
    Ok(())
}
