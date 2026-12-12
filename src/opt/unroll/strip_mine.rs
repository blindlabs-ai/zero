//! Certified Zen 2 AVX2 strip-mining transformation (`AxiomId::StripMineLoop`).
//!
//! Splits a counted slice `Op::Theta` over `[0, bound)` into:
//! - underflow-free `vec_limit = min(bound - (bound & (k - 1)), bound)`,
//! - guarded vector `vec_theta` advancing by stride `k` (with `k` unrolled lanes
//!   proven in-bounds via `vec_last = vec_limit - (k - 1)`), and
//! - guarded scalar `epilogue_theta` executing the remaining `idx < bound` tail.

use std::collections::BTreeMap;

use crate::ir::{
    AxiomId, CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind,
    RewriteStep, RewriteTrace, SideCondition,
};

use crate::opt::aegraph::OptimizedFunction;
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::ir_util::{region_node_domain, remap_op_ids};

use super::clone::{
    clear_region_subtree, clone_op_folded, clone_subtree_region, push_inline_node,
    record_project_substs, resolve_subst, resolve_theta_const,
};
use super::{MappedUnrollResult, run_loop_transform_with_map};

/// Strip-mines eligible counted slice `Op::Theta` loops by `vec_lanes` (a power
/// of two `>= 2`), emitting `AxiomId::StripMineLoop` with `StripMineFactor`.
pub fn strip_mine_function(
    func: &Function,
    fix: &FunctionFixpoint,
    vec_lanes: usize,
) -> Result<OptimizedFunction, DangerSignal> {
    let mapped = strip_mine_function_with_map(func, fix, vec_lanes)?;
    Ok(OptimizedFunction {
        func: mapped.func,
        trace: mapped.trace,
    })
}

pub(crate) fn strip_mine_function_with_map(
    func: &Function,
    fix: &FunctionFixpoint,
    vec_lanes: usize,
) -> Result<MappedUnrollResult, DangerSignal> {
    strip_mine_function_with_map_inner(func, fix, vec_lanes, false)
}

pub(crate) fn strip_mine_function_with_map_prevalidated(
    func: &Function,
    fix: &FunctionFixpoint,
    vec_lanes: usize,
) -> Result<MappedUnrollResult, DangerSignal> {
    strip_mine_function_with_map_inner(func, fix, vec_lanes, true)
}

fn strip_mine_function_with_map_inner(
    func: &Function,
    fix: &FunctionFixpoint,
    vec_lanes: usize,
    prevalidated: bool,
) -> Result<MappedUnrollResult, DangerSignal> {
    if vec_lanes < 2 || !vec_lanes.is_power_of_two() || vec_lanes > 32 {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("invalid strip_mine vec_lanes={vec_lanes}"),
        });
    }
    run_loop_transform_with_map(
        func,
        prevalidated,
        |out, orig_len, trace, subst, replaced_owners, changed| {
            let root = out.root_region;
            let mut state = StripMineState {
                out,
                orig_len,
                fix,
                vec_lanes,
                trace,
                subst,
                replaced_owners,
                changed,
            };
            strip_mine_region(&mut state, root)
        },
    )
}

struct StripMineState<'a> {
    out: &'a mut Function,
    orig_len: usize,
    fix: &'a FunctionFixpoint,
    vec_lanes: usize,
    trace: &'a mut RewriteTrace,
    subst: &'a mut BTreeMap<NodeId, NodeId>,
    replaced_owners: &'a mut BTreeMap<NodeId, NodeId>,
    changed: &'a mut bool,
}

struct ThetaSite<'a> {
    parent_region: RegionId,
    theta_id: NodeId,
    inputs: &'a [NodeId],
    body: RegionId,
    output_tys: &'a [ElemTy],
}

fn strip_mine_region(st: &mut StripMineState<'_>, region_id: RegionId) -> Result<(), DangerSignal> {
    let nodes = st.out.regions[region_id].nodes.clone();
    let mut new_nodes = Vec::with_capacity(nodes.len());

    for &nid in &nodes {
        let mut op = st.out.nodes[nid].op.clone();
        remap_op_ids(&mut op, &|id| resolve_subst(st.subst, id));
        st.out.nodes[nid].op = op.clone();
        if let Op::Project { owner, .. } = op
            && st.replaced_owners.contains_key(&owner)
        {
            continue;
        }

        match op {
            Op::Gamma { branches, .. } => {
                new_nodes.push(nid);
                for br in branches {
                    strip_mine_region(st, br)?;
                }
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                if let Some(spec) = detect_counted_slice_theta(
                    st.out,
                    st.orig_len,
                    st.fix,
                    region_id,
                    &inputs,
                    body,
                    st.vec_lanes,
                ) {
                    let site = ThetaSite {
                        parent_region: region_id,
                        theta_id: nid,
                        inputs: &inputs,
                        body,
                        output_tys: &output_tys,
                    };
                    emit_strip_mined_theta(st, &site, &spec, &mut new_nodes)?;
                    *st.changed = true;
                } else {
                    new_nodes.push(nid);
                }
            }
            _ => new_nodes.push(nid),
        }
    }

    st.out.regions[region_id].nodes = new_nodes;
    Ok(())
}

struct StripMineSpec {
    i_slot: usize,
    lim_slot: Option<usize>,
    cmp_kind: CmpKind,
    next_i_node: NodeId,
    cont_node: NodeId,
    bound_node: NodeId,
}

fn detect_counted_slice_theta(
    func: &Function,
    orig_len: usize,
    fix: &FunctionFixpoint,
    parent_region: RegionId,
    inputs: &[NodeId],
    body: RegionId,
    vec_lanes: usize,
) -> Option<StripMineSpec> {
    let reg = &func.regions[body];
    let cont_node = *reg.results.first()?;
    if reg.results.len() != inputs.len() + 1 || reg.arguments.len() != inputs.len() {
        return None;
    }

    // Require flat, pure-control body with no HostEffect or nested CFG.
    for &bn in &reg.nodes {
        match &func.nodes[bn].op {
            Op::HostEffect { .. } | Op::Gamma { .. } | Op::Theta { .. } => return None,
            Op::Div(..) | Op::Rem(..) => return None,
            _ => {}
        }
    }

    let Op::Cmp(cmp_kind, lhs, rhs) = func.nodes[cont_node].op else {
        return None;
    };
    if !matches!(cmp_kind, CmpKind::Ult | CmpKind::Lt) {
        return None;
    }

    let (lim_slot, bound_node) = if let Some(slot) = reg.arguments.iter().position(|&a| a == rhs) {
        if reg.results[slot + 1] != rhs {
            return None;
        }
        (Some(slot), inputs[slot])
    } else if func.nodes[rhs].region != body {
        (None, rhs)
    } else {
        return None;
    };
    let bound_ty = func.nodes[bound_node].ty;
    let bound_dom = region_node_domain(func, orig_len, fix, parent_region, bound_node, bound_ty);
    if bound_dom.is_empty() || bound_dom.lo < 0 {
        return None;
    }

    let i_slot = reg.results.iter().skip(1).position(|&r| r == lhs)?;
    if Some(i_slot) == lim_slot {
        return None;
    }
    let tb_i = reg.arguments[i_slot];
    let Op::Add(a, b) = func.nodes[lhs].op else {
        return None;
    };
    let step_ok = (a == tb_i
        && resolve_theta_const(func, orig_len, fix, body, inputs, b) == Some(1))
        || (b == tb_i && resolve_theta_const(func, orig_len, fix, body, inputs, a) == Some(1));
    if !step_ok {
        return None;
    }

    let i_init = inputs[i_slot];
    let i_ty = func.nodes[i_init].ty;
    let i_dom = region_node_domain(func, orig_len, fix, parent_region, i_init, i_ty);
    let Ok(lanes_i128) = i128::try_from(vec_lanes) else {
        return None;
    };
    if i_dom.is_empty() || i_dom.lo < 0 || i_dom.hi > i128::from(i64::MAX) - lanes_i128 {
        return None;
    }

    // Must touch at least one memory Load/Store indexed by `tb_i`.
    let mut touches_indexed_mem = false;
    for &bn in &reg.nodes {
        match &func.nodes[bn].op {
            Op::Load { idx, .. } | Op::Store { idx, .. } => {
                if *idx != tb_i {
                    return None;
                }
                touches_indexed_mem = true;
            }
            _ => {}
        }
    }
    if !touches_indexed_mem {
        return None;
    }

    Some(StripMineSpec {
        i_slot,
        lim_slot,
        cmp_kind,
        next_i_node: lhs,
        cont_node,
        bound_node,
    })
}

fn emit_strip_mined_theta(
    st: &mut StripMineState<'_>,
    site: &ThetaSite<'_>,
    spec: &StripMineSpec,
    new_nodes: &mut Vec<NodeId>,
) -> Result<(), DangerSignal> {
    let StripMineState {
        out,
        vec_lanes,
        trace,
        subst,
        replaced_owners,
        ..
    } = st;
    let out: &mut Function = out;
    let vec_lanes = *vec_lanes;
    let ThetaSite {
        parent_region,
        theta_id,
        inputs,
        body,
        output_tys,
    } = *site;
    let bound = spec.bound_node;
    let lim_ty = out.nodes[bound].ty;
    let i_init = inputs[spec.i_slot];
    let i_ty = out.nodes[i_init].ty;
    let k_i64 = vec_lanes as i64;

    let mask_c = push_inline_node(
        out,
        parent_region,
        lim_ty,
        Op::ConstInt(k_i64 - 1),
        new_nodes,
    );
    let rem = push_inline_node(
        out,
        parent_region,
        lim_ty,
        Op::BitAnd(bound, mask_c),
        new_nodes,
    );
    let raw_vec_lim = push_inline_node(out, parent_region, lim_ty, Op::Sub(bound, rem), new_nodes);
    let vec_limit = push_inline_node(
        out,
        parent_region,
        lim_ty,
        Op::Min(raw_vec_lim, bound),
        new_nodes,
    );
    let c_k = push_inline_node(out, parent_region, i_ty, Op::ConstInt(k_i64), new_nodes);
    let first_end = push_inline_node(out, parent_region, i_ty, Op::Add(i_init, c_k), new_nodes);
    let le_cmp = if spec.cmp_kind.is_unsigned() {
        CmpKind::Ule
    } else {
        CmpKind::Le
    };
    let has_vec = push_inline_node(
        out,
        parent_region,
        ElemTy::Bool,
        Op::Cmp(le_cmp, first_end, vec_limit),
        new_nodes,
    );

    // Build `Gamma_vec`: branch 0 skips vector loop, branch 1 runs `vec_theta`.
    let mut vec_gamma_inputs = inputs.to_vec();
    vec_gamma_inputs.push(vec_limit);
    let vec_lim_input_slot = inputs.len();

    let br_skip = out.new_region(
        parent_region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let mut skip_args = Vec::with_capacity(vec_gamma_inputs.len());
    for &inp in &vec_gamma_inputs {
        let a = out.add_region_arg(br_skip, out.nodes[inp].ty, out.nodes[inp].domain_hint);
        skip_args.push(a);
    }
    out.set_results(br_skip, skip_args[..inputs.len()].to_vec());

    let br_vec = out.new_region(
        parent_region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let mut brv_args = Vec::with_capacity(vec_gamma_inputs.len());
    for &inp in &vec_gamma_inputs {
        let a = out.add_region_arg(br_vec, out.nodes[inp].ty, out.nodes[inp].domain_hint);
        brv_args.push(a);
    }
    let brv_vec_lim = brv_args[vec_lim_input_slot];
    let mut brv_nodes = Vec::new();
    let c_km1 = push_inline_node(out, br_vec, lim_ty, Op::ConstInt(k_i64 - 1), &mut brv_nodes);
    let vec_last = push_inline_node(
        out,
        br_vec,
        lim_ty,
        Op::Sub(brv_vec_lim, c_km1),
        &mut brv_nodes,
    );

    let mut vec_theta_inputs = brv_args[..inputs.len()].to_vec();
    vec_theta_inputs.push(vec_last);
    let mut vec_theta_tys = output_tys.to_vec();
    vec_theta_tys.push(lim_ty);

    let vec_body = build_unrolled_vec_theta_body(out, br_vec, body, spec, vec_lanes)?;
    let vec_theta = push_inline_node(
        out,
        br_vec,
        *output_tys.first().unwrap_or(&ElemTy::I64),
        Op::Theta {
            inputs: vec_theta_inputs,
            body: vec_body,
            output_tys: vec_theta_tys,
        },
        &mut brv_nodes,
    );
    out.regions[vec_body].kind = RegionKind::ThetaBody {
        theta_node: vec_theta,
    };

    let mut brv_results = Vec::with_capacity(output_tys.len());
    for (idx, &ty) in output_tys.iter().enumerate() {
        let proj = push_inline_node(
            out,
            br_vec,
            ty,
            Op::Project {
                owner: vec_theta,
                index: idx,
            },
            &mut brv_nodes,
        );
        brv_results.push(proj);
    }
    out.regions[br_vec].nodes = brv_nodes;
    out.set_results(br_vec, brv_results);

    let vec_gamma = push_inline_node(
        out,
        parent_region,
        *output_tys.first().unwrap_or(&ElemTy::I64),
        Op::Gamma {
            pred: has_vec,
            inputs: vec_gamma_inputs,
            branches: vec![br_skip, br_vec],
            output_tys: output_tys.to_vec(),
        },
        new_nodes,
    );
    out.regions[br_skip].kind = RegionKind::GammaBranch {
        gamma_node: vec_gamma,
        branch_idx: 0,
    };
    out.regions[br_vec].kind = RegionKind::GammaBranch {
        gamma_node: vec_gamma,
        branch_idx: 1,
    };

    let mut after_vec = Vec::with_capacity(output_tys.len());
    for (idx, &ty) in output_tys.iter().enumerate() {
        after_vec.push(push_inline_node(
            out,
            parent_region,
            ty,
            Op::Project {
                owner: vec_gamma,
                index: idx,
            },
            new_nodes,
        ));
    }

    // Build `Gamma_epi`: branch 0 skips epilogue, branch 1 runs scalar `epilogue_theta`.
    let has_epi = push_inline_node(
        out,
        parent_region,
        ElemTy::Bool,
        Op::Cmp(spec.cmp_kind, after_vec[spec.i_slot], bound),
        new_nodes,
    );

    let br_no_epi = out.new_region(
        parent_region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let mut no_epi_args = Vec::with_capacity(after_vec.len());
    for &av in &after_vec {
        no_epi_args.push(out.add_region_arg(
            br_no_epi,
            out.nodes[av].ty,
            out.nodes[av].domain_hint,
        ));
    }
    out.set_results(br_no_epi, no_epi_args);

    let br_epi = out.new_region(
        parent_region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let mut epi_args = Vec::with_capacity(after_vec.len());
    for &av in &after_vec {
        epi_args.push(out.add_region_arg(br_epi, out.nodes[av].ty, out.nodes[av].domain_hint));
    }
    let epi_body = clone_subtree_region(
        out,
        body,
        br_epi,
        RegionKind::ThetaBody { theta_node: 0 },
        &|id| id,
    )?;
    let mut epi_nodes = Vec::new();
    let epi_theta = push_inline_node(
        out,
        br_epi,
        *output_tys.first().unwrap_or(&ElemTy::I64),
        Op::Theta {
            inputs: epi_args,
            body: epi_body,
            output_tys: output_tys.to_vec(),
        },
        &mut epi_nodes,
    );
    out.regions[epi_body].kind = RegionKind::ThetaBody {
        theta_node: epi_theta,
    };
    let mut epi_results = Vec::with_capacity(output_tys.len());
    for (idx, &ty) in output_tys.iter().enumerate() {
        epi_results.push(push_inline_node(
            out,
            br_epi,
            ty,
            Op::Project {
                owner: epi_theta,
                index: idx,
            },
            &mut epi_nodes,
        ));
    }
    out.regions[br_epi].nodes = epi_nodes;
    out.set_results(br_epi, epi_results);

    let epi_gamma = push_inline_node(
        out,
        parent_region,
        *output_tys.first().unwrap_or(&ElemTy::I64),
        Op::Gamma {
            pred: has_epi,
            inputs: after_vec,
            branches: vec![br_no_epi, br_epi],
            output_tys: output_tys.to_vec(),
        },
        new_nodes,
    );
    out.regions[br_no_epi].kind = RegionKind::GammaBranch {
        gamma_node: epi_gamma,
        branch_idx: 0,
    };
    out.regions[br_epi].kind = RegionKind::GammaBranch {
        gamma_node: epi_gamma,
        branch_idx: 1,
    };

    let mut proj_map = BTreeMap::new();
    let mut first_epi_proj = None;
    for (idx, &ty) in output_tys.iter().enumerate() {
        let p = push_inline_node(
            out,
            parent_region,
            ty,
            Op::Project {
                owner: epi_gamma,
                index: idx,
            },
            new_nodes,
        );
        if first_epi_proj.is_none() {
            first_epi_proj = Some(p);
        }
        proj_map.insert(idx, p);
    }
    record_project_substs(out, parent_region, theta_id, &proj_map, subst);

    let after_node = first_epi_proj.unwrap_or(epi_gamma);
    replaced_owners.insert(theta_id, after_node);
    trace.steps.push(RewriteStep {
        region: parent_region,
        before_node: theta_id,
        after_node,
        axiom: AxiomId::StripMineLoop,
        side_conditions: vec![SideCondition::StripMineFactor {
            vec_lanes: vec_lanes as u8,
            trip_node: bound,
        }],
    });

    clear_region_subtree(out, body);
    Ok(())
}

fn build_unrolled_vec_theta_body(
    out: &mut Function,
    br_vec: RegionId,
    orig_body: RegionId,
    spec: &StripMineSpec,
    vec_lanes: usize,
) -> Result<RegionId, DangerSignal> {
    let orig_reg = out.regions[orig_body].clone();
    let vec_body = out.new_region(br_vec, RegionKind::ThetaBody { theta_node: 0 });
    let mut vb_args = Vec::with_capacity(orig_reg.arguments.len() + 1);
    for &old_arg in &orig_reg.arguments {
        let an = &out.nodes[old_arg];
        vb_args.push(out.add_region_arg(vec_body, an.ty, an.domain_hint));
    }
    let lim_ty = out.nodes[spec.bound_node].ty;
    let tb_vec_last = out.add_region_arg(vec_body, lim_ty, None);
    let tb_i = vb_args[spec.i_slot];
    let i_ty = out.nodes[tb_i].ty;

    let mut cur_state = vb_args.clone();
    let mut body_nodes = Vec::new();

    for lane in 0..vec_lanes {
        let lane_idx = if lane == 0 {
            tb_i
        } else {
            let c_lane = push_inline_node(
                out,
                vec_body,
                i_ty,
                Op::ConstInt(lane as i64),
                &mut body_nodes,
            );
            push_inline_node(out, vec_body, i_ty, Op::Add(tb_i, c_lane), &mut body_nodes)
        };

        let mut local_map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        for (slot, &old_arg) in orig_reg.arguments.iter().enumerate() {
            let mapped = if slot == spec.i_slot {
                lane_idx
            } else {
                cur_state[slot]
            };
            local_map.insert(old_arg, mapped);
        }

        for &nid in &orig_reg.nodes {
            if nid == spec.next_i_node || nid == spec.cont_node {
                continue;
            }
            let node = out.nodes[nid].clone();
            let map_op = |id: NodeId| local_map.get(&id).copied().unwrap_or(id);
            let cloned = clone_op_folded(out, vec_body, &node, &map_op, &mut body_nodes)?;
            local_map.insert(nid, cloned);
        }

        for slot in 0..cur_state.len() {
            if slot == spec.i_slot || Some(slot) == spec.lim_slot {
                continue;
            }
            let res_id = orig_reg.results[slot + 1];
            cur_state[slot] = local_map.get(&res_id).copied().unwrap_or(res_id);
        }
    }

    let c_k = push_inline_node(
        out,
        vec_body,
        i_ty,
        Op::ConstInt(vec_lanes as i64),
        &mut body_nodes,
    );
    let next_i = push_inline_node(out, vec_body, i_ty, Op::Add(tb_i, c_k), &mut body_nodes);
    let cont = push_inline_node(
        out,
        vec_body,
        ElemTy::Bool,
        Op::Cmp(spec.cmp_kind, next_i, tb_vec_last),
        &mut body_nodes,
    );
    cur_state[spec.i_slot] = next_i;

    let mut results = Vec::with_capacity(cur_state.len() + 2);
    results.push(cont);
    results.extend(cur_state);
    results.push(tb_vec_last);

    out.regions[vec_body].nodes = body_nodes;
    out.set_results(vec_body, results);
    Ok(vec_body)
}
