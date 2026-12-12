//! Multi-arm (`branches.len() >= 2`) and nested cold early-exit `Op::Gamma`
//! cascade splitting for `hot_path_split`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::opt::unroll::clone::push_inline_node;

use super::classify::is_guaranteed_bool_01;
use super::rewrite::{
    FinalizeThetaSpec, bind_pending_guards, clone_region_nodes_mapped, collect_nodes_refs,
    collect_region_refs, dummy_zero_node, finalize_hot_theta_and_outer_gamma,
    init_hot_theta_scaffold, is_non_trapping_flat_node,
};
use super::{ArmAction, ColdGammaPlan};

pub(super) fn split_cascade_theta(
    func: &mut Function,
    parent: RegionId,
    theta_id: NodeId,
    plan: &ColdGammaPlan,
    new_parent_nodes: &mut Vec<NodeId>,
    subst: &mut BTreeMap<NodeId, NodeId>,
) -> Result<(), DangerSignal> {
    let Op::Theta {
        inputs: theta_inputs,
        body: body_rid,
        output_tys: orig_tys,
    } = func.nodes[theta_id].op.clone()
    else {
        return Ok(());
    };
    let body_reg = func.regions[body_rid].clone();
    let k = theta_inputs.len();
    let Some(gamma_pos) = body_reg.nodes.iter().position(|&n| n == plan.gamma_node) else {
        return Ok(());
    };
    let (pre_nodes, post_nodes) = (
        &body_reg.nodes[..gamma_pos],
        &body_reg.nodes[gamma_pos + 1..],
    );
    let mut pre_or_arg = Vec::with_capacity(k + pre_nodes.len());
    pre_or_arg.extend_from_slice(&body_reg.arguments);
    pre_or_arg.extend_from_slice(pre_nodes);
    let pre_set: BTreeSet<NodeId> = pre_or_arg.iter().copied().collect();
    let mut needed = BTreeSet::new();
    collect_plan_cold_refs(func, plan, &pre_set, &mut needed);
    collect_nodes_refs(func, post_nodes, &pre_set, &mut needed);
    needed.extend(
        body_reg.results[1..]
            .iter()
            .copied()
            .filter(|r| pre_set.contains(r)),
    );
    needed.extend(
        post_nodes
            .iter()
            .filter_map(|n| body_reg.proof_guards.get(n).copied())
            .filter(|g| pre_set.contains(g)),
    );
    let captured: Vec<NodeId> = pre_or_arg
        .iter()
        .copied()
        .filter(|id| needed.contains(id))
        .collect();

    let mut scaf = init_hot_theta_scaffold(
        func,
        parent,
        &theta_inputs,
        &orig_tys,
        &body_reg,
        (pre_nodes, &captured),
        new_parent_nodes,
    )?;
    let (hit_opt, g_projs) = emit_cascade_gamma(
        func,
        scaf.hot_body,
        plan,
        &pre_or_arg,
        &mut scaf.hot_map,
        &mut scaf.hot_nodes,
        true,
    )?;
    let hit_cold_now = hit_opt.unwrap_or(g_projs[0]);
    let hit_cold_i64 = push_inline_node(
        func,
        scaf.hot_body,
        ElemTy::I64,
        Op::Cast {
            val: hit_cold_now,
            to: ElemTy::I64,
            signed: false,
        },
        &mut scaf.hot_nodes,
    );
    let (final_cont, hot_next) = emit_hot_post_guard(
        func,
        scaf.hot_body,
        (plan.gamma_node, hit_cold_now),
        (&g_projs, &scaf.hot_args[..k], &pre_or_arg, post_nodes),
        (&body_reg, &orig_tys),
        &scaf.hot_map,
        &mut scaf.hot_nodes,
    )?;
    finalize_hot_theta_and_outer_gamma(
        func,
        FinalizeThetaSpec(
            parent,
            theta_id,
            body_rid,
            &orig_tys,
            &captured,
            final_cont,
            &hot_next,
            hit_cold_i64,
        ),
        scaf,
        new_parent_nodes,
        subst,
        |func, outer_cold, cold_map, cold_nodes, cold_guards| {
            let (_, cold_projs) = emit_cascade_gamma(
                func,
                outer_cold,
                plan,
                &pre_or_arg,
                cold_map,
                cold_nodes,
                false,
            )?;
            bind_gamma_projs(func, plan.gamma_node, &cold_projs, post_nodes, cold_map);
            clone_region_nodes_mapped(
                func,
                outer_cold,
                Some(plan.gamma_node),
                post_nodes,
                &body_reg.proof_guards,
                cold_map,
                cold_nodes,
                cold_guards,
            )?;
            Ok(body_reg.results[1..]
                .iter()
                .map(|&r| cold_map.get(&r).copied().unwrap_or(r))
                .collect())
        },
    )
}

fn bind_gamma_projs(
    func: &Function,
    gamma_node: NodeId,
    projs: &[NodeId],
    post_nodes: &[NodeId],
    map: &mut BTreeMap<NodeId, NodeId>,
) {
    crate::opt::ir_util::bind_project_substs(
        func,
        post_nodes,
        gamma_node,
        |i| projs.get(i).copied(),
        map,
    );
}

fn collect_plan_cold_refs(
    func: &Function,
    plan: &ColdGammaPlan,
    cand: &BTreeSet<NodeId>,
    out: &mut BTreeSet<NodeId>,
) {
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes[plan.gamma_node].op
    else {
        return;
    };
    if cand.contains(pred) {
        out.insert(*pred);
    }
    out.extend(inputs.iter().copied().filter(|id| cand.contains(id)));
    for (i, arm) in plan.arms.iter().enumerate() {
        if !matches!(arm, ArmAction::PureHot) {
            collect_region_refs(func, branches[i], cand, out);
        }
    }
}

fn collect_gamma_scope_inputs(
    func: &Function,
    branches: &[RegionId],
    gamma_pred: NodeId,
    gamma_inputs: &[NodeId],
    scope_orig: &[NodeId],
    map: &BTreeMap<NodeId, NodeId>,
) -> Vec<NodeId> {
    let scope_set: BTreeSet<NodeId> = scope_orig.iter().copied().collect();
    let mut needed = BTreeSet::new();
    needed.extend(
        gamma_inputs
            .iter()
            .copied()
            .filter(|i| scope_set.contains(i)),
    );
    if scope_set.contains(&gamma_pred) {
        needed.insert(gamma_pred);
    }
    branches
        .iter()
        .for_each(|&br| collect_region_refs(func, br, &scope_set, &mut needed));
    let (mut seen, mut out) = (BTreeSet::new(), Vec::new());
    for &orig_id in scope_orig {
        if needed.contains(&orig_id)
            && let Some(&m) = map.get(&orig_id)
            && seen.insert(m)
        {
            out.push(m);
        }
    }
    for &id in gamma_inputs.iter().chain(std::iter::once(&gamma_pred)) {
        let m = map.get(&id).copied().unwrap_or(id);
        if seen.insert(m) {
            out.push(m);
        }
    }
    out
}

pub(super) fn bind_scope_args(
    func: &mut Function,
    region: RegionId,
    scope_inputs: &[NodeId],
    parent_map: &BTreeMap<NodeId, NodeId>,
) -> (Vec<NodeId>, BTreeMap<NodeId, NodeId>) {
    let mut br_args = Vec::with_capacity(scope_inputs.len());
    let mut br_map = parent_map.clone();
    for &inp in scope_inputs {
        let arg = func.add_region_arg(region, func.nodes[inp].ty, None);
        br_args.push(arg);
        br_map.insert(inp, arg);
        for (&orig_id, &mapped_id) in parent_map {
            if mapped_id == inp {
                br_map.insert(orig_id, arg);
            }
        }
    }
    (br_args, br_map)
}

fn emit_binary_cascade(
    func: &mut Function,
    dst: RegionId,
    (mapped_pred, orig_pred): (NodeId, NodeId),
    scope_inputs: &[NodeId],
    out_tys: &[ElemTy],
    branches: &[RegionId],
    step: usize,
    dst_nodes: &mut Vec<NodeId>,
) -> Vec<NodeId> {
    let step_pred = if step == 0 || (step == 1 && is_guaranteed_bool_01(func, orig_pred)) {
        mapped_pred
    } else {
        let c = push_inline_node(
            func,
            dst,
            func.nodes[mapped_pred].ty,
            Op::ConstInt(i64::try_from(step).unwrap_or(i64::MAX)),
            dst_nodes,
        );
        push_inline_node(
            func,
            dst,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Gt, mapped_pred, c),
            dst_nodes,
        )
    };
    if step + 2 == branches.len() {
        let g = push_binary_gamma(
            func,
            dst,
            step_pred,
            scope_inputs.to_vec(),
            (branches[step], branches[step + 1]),
            out_tys,
            dst_nodes,
        );
        return project_all(func, dst, g, out_tys, dst_nodes);
    }
    let else_reg = func.new_region(
        dst,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let mut else_args = Vec::with_capacity(scope_inputs.len());
    let mut pred_in_else = None;
    for &inp in scope_inputs {
        let arg = func.add_region_arg(else_reg, func.nodes[inp].ty, None);
        if inp == mapped_pred {
            pred_in_else = Some(arg);
        }
        else_args.push(arg);
    }
    let mut else_nodes = Vec::new();
    let else_projs = emit_binary_cascade(
        func,
        else_reg,
        (pred_in_else.unwrap_or(mapped_pred), orig_pred),
        &else_args,
        out_tys,
        branches,
        step + 1,
        &mut else_nodes,
    );
    func.regions[else_reg].nodes = else_nodes;
    func.set_results(else_reg, else_projs);
    let g = push_binary_gamma(
        func,
        dst,
        step_pred,
        scope_inputs.to_vec(),
        (branches[step], else_reg),
        out_tys,
        dst_nodes,
    );
    project_all(func, dst, g, out_tys, dst_nodes)
}

pub(super) fn push_binary_gamma(
    func: &mut Function,
    dst: RegionId,
    pred: NodeId,
    inputs: Vec<NodeId>,
    (br0, br1): (RegionId, RegionId),
    out_tys: &[ElemTy],
    dst_nodes: &mut Vec<NodeId>,
) -> NodeId {
    let g = push_inline_node(
        func,
        dst,
        out_tys.first().copied().unwrap_or(ElemTy::I64),
        Op::Gamma {
            pred,
            inputs,
            branches: vec![br0, br1],
            output_tys: out_tys.to_vec(),
        },
        dst_nodes,
    );
    func.regions[br0].kind = RegionKind::GammaBranch {
        gamma_node: g,
        branch_idx: 0,
    };
    func.regions[br1].kind = RegionKind::GammaBranch {
        gamma_node: g,
        branch_idx: 1,
    };
    g
}

pub(super) fn project_all(
    func: &mut Function,
    dst: RegionId,
    owner: NodeId,
    tys: &[ElemTy],
    dst_nodes: &mut Vec<NodeId>,
) -> Vec<NodeId> {
    tys.iter()
        .enumerate()
        .map(|(index, &ty)| {
            push_inline_node(func, dst, ty, Op::Project { owner, index }, dst_nodes)
        })
        .collect()
}

fn emit_cascade_gamma(
    func: &mut Function,
    dst: RegionId,
    plan: &ColdGammaPlan,
    scope_orig: &[NodeId],
    parent_map: &mut BTreeMap<NodeId, NodeId>,
    dst_nodes: &mut Vec<NodeId>,
    is_hot: bool,
) -> Result<(Option<NodeId>, Vec<NodeId>), DangerSignal> {
    let Op::Gamma {
        pred: gamma_pred,
        inputs: gamma_inputs,
        branches,
        output_tys,
    } = func.nodes[plan.gamma_node].op.clone()
    else {
        return Err(DangerSignal::MalformedBinary {
            detail: "expected Op::Gamma in cascade".to_owned(),
        });
    };
    let scope_inputs = collect_gamma_scope_inputs(
        func,
        &branches,
        gamma_pred,
        &gamma_inputs,
        scope_orig,
        parent_map,
    );
    let mut out_tys = Vec::with_capacity(usize::from(is_hot) + output_tys.len());
    if is_hot {
        out_tys.push(ElemTy::Bool);
    }
    out_tys.extend_from_slice(&output_tys);
    let mut built = Vec::with_capacity(branches.len());
    for (b_idx, &orig_br) in branches.iter().enumerate() {
        let br_id = func.new_region(
            dst,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let (_, mut br_map) = bind_scope_args(func, br_id, &scope_inputs, parent_map);
        let orig_reg = func.regions[orig_br].clone();
        for (&arg_id, &inp) in orig_reg.arguments.iter().zip(&gamma_inputs) {
            br_map.insert(arg_id, br_map.get(&inp).copied().unwrap_or(inp));
        }
        let (mut br_nodes, mut br_guards) = (Vec::new(), Vec::new());
        let br_res = match (&plan.arms[b_idx], is_hot) {
            (ArmAction::PureHot, true) | (ArmAction::ColdLeafExit, false) => {
                clone_region_nodes_mapped(
                    func,
                    br_id,
                    None,
                    &orig_reg.nodes,
                    &orig_reg.proof_guards,
                    &mut br_map,
                    &mut br_nodes,
                    &mut br_guards,
                )?;
                let mut res = Vec::with_capacity(usize::from(is_hot) + orig_reg.results.len());
                if is_hot {
                    res.push(push_inline_node(
                        func,
                        br_id,
                        ElemTy::Bool,
                        Op::ConstInt(0),
                        &mut br_nodes,
                    ));
                }
                res.extend(
                    orig_reg
                        .results
                        .iter()
                        .map(|&r| br_map.get(&r).copied().unwrap_or(r)),
                );
                res
            }
            (ArmAction::ColdLeafExit, true) | (ArmAction::PureHot, false) => {
                let mut res = Vec::with_capacity(usize::from(is_hot) + output_tys.len());
                if is_hot {
                    res.push(push_inline_node(
                        func,
                        br_id,
                        ElemTy::Bool,
                        Op::ConstInt(1),
                        &mut br_nodes,
                    ));
                }
                res.extend(
                    output_tys
                        .iter()
                        .map(|&ty| dummy_zero_node(func, br_id, ty, &mut br_nodes)),
                );
                res
            }
            (ArmAction::Nested(nested), _) => {
                let (pre, post) = (
                    &orig_reg.nodes[..nested.gamma_pos],
                    &orig_reg.nodes[nested.gamma_pos + 1..],
                );
                clone_region_nodes_mapped(
                    func,
                    br_id,
                    None,
                    pre,
                    &orig_reg.proof_guards,
                    &mut br_map,
                    &mut br_nodes,
                    &mut br_guards,
                )?;
                let mut inner_orig = scope_orig.to_vec();
                inner_orig.extend_from_slice(&orig_reg.arguments);
                inner_orig.extend_from_slice(pre);
                let (inner_hit_opt, inner_projs) = emit_cascade_gamma(
                    func,
                    br_id,
                    &nested.inner,
                    &inner_orig,
                    &mut br_map,
                    &mut br_nodes,
                    is_hot,
                )?;
                bind_gamma_projs(
                    func,
                    nested.inner.gamma_node,
                    &inner_projs,
                    post,
                    &mut br_map,
                );
                if !is_hot || post.is_empty() {
                    clone_region_nodes_mapped(
                        func,
                        br_id,
                        Some(nested.inner.gamma_node),
                        post,
                        &orig_reg.proof_guards,
                        &mut br_map,
                        &mut br_nodes,
                        &mut br_guards,
                    )?;
                    let mut res = Vec::with_capacity(usize::from(is_hot) + orig_reg.results.len());
                    res.extend(inner_hit_opt);
                    res.extend(
                        orig_reg
                            .results
                            .iter()
                            .map(|&r| br_map.get(&r).copied().unwrap_or(r)),
                    );
                    res
                } else {
                    emit_guard_post_after_nested(
                        func,
                        br_id,
                        (
                            inner_hit_opt.unwrap_or(inner_projs[0]),
                            nested.inner.gamma_node,
                        ),
                        (&inner_orig, post, &orig_reg.results),
                        (&orig_reg.proof_guards, &out_tys),
                        &br_map,
                        &mut br_nodes,
                    )?
                }
            }
        };
        func.regions[br_id].nodes = br_nodes;
        func.set_results(br_id, br_res);
        bind_pending_guards(func, br_id, &br_guards);
        built.push(br_id);
    }
    let mapped_pred = parent_map.get(&gamma_pred).copied().unwrap_or(gamma_pred);
    let projs = emit_binary_cascade(
        func,
        dst,
        (mapped_pred, gamma_pred),
        &scope_inputs,
        &out_tys,
        &built,
        0,
        dst_nodes,
    );
    Ok(if is_hot {
        (Some(projs[0]), projs[1..].to_vec())
    } else {
        (None, projs)
    })
}

fn emit_guard_post_after_nested(
    func: &mut Function,
    dst: RegionId,
    (hit_cold, inner_gamma): (NodeId, NodeId),
    (scope_orig, post_nodes, orig_res): (&[NodeId], &[NodeId], &[NodeId]),
    (guards, out_tys): (&BTreeMap<NodeId, NodeId>, &[ElemTy]),
    parent_map: &BTreeMap<NodeId, NodeId>,
    dst_nodes: &mut Vec<NodeId>,
) -> Result<Vec<NodeId>, DangerSignal> {
    let mut scope_set: BTreeSet<NodeId> = scope_orig.iter().copied().collect();
    scope_set.extend(post_nodes.iter().copied().filter(
        |&n| matches!(func.nodes[n].op, Op::Project { owner, .. } if owner == inner_gamma),
    ));
    let mut needed = BTreeSet::new();
    collect_nodes_refs(func, post_nodes, &scope_set, &mut needed);
    needed.extend(orig_res.iter().copied().filter(|r| scope_set.contains(r)));
    needed.extend(
        post_nodes
            .iter()
            .filter_map(|n| guards.get(n).copied())
            .filter(|g| scope_set.contains(g)),
    );
    let (mut seen, mut g_inputs) = (BTreeSet::new(), Vec::new());
    for &orig_id in &scope_set {
        if needed.contains(&orig_id)
            && let Some(&m) = parent_map.get(&orig_id)
            && seen.insert(m)
        {
            g_inputs.push(m);
        }
    }
    let br0 = func.new_region(
        dst,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let (_, mut br0_map) = bind_scope_args(func, br0, &g_inputs, parent_map);
    let (mut br0_nodes, mut br0_guards) = (Vec::new(), Vec::new());
    clone_region_nodes_mapped(
        func,
        br0,
        Some(inner_gamma),
        post_nodes,
        guards,
        &mut br0_map,
        &mut br0_nodes,
        &mut br0_guards,
    )?;
    let mut br0_res = Vec::with_capacity(out_tys.len());
    br0_res.push(push_inline_node(
        func,
        br0,
        ElemTy::Bool,
        Op::ConstInt(0),
        &mut br0_nodes,
    ));
    br0_res.extend(
        orig_res
            .iter()
            .map(|&r| br0_map.get(&r).copied().unwrap_or(r)),
    );
    func.regions[br0].nodes = br0_nodes;
    func.set_results(br0, br0_res);
    bind_pending_guards(func, br0, &br0_guards);

    let br1 = func.new_region(
        dst,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    for &inp in &g_inputs {
        let _ = func.add_region_arg(br1, func.nodes[inp].ty, None);
    }
    let mut br1_nodes = Vec::new();
    let mut br1_res = Vec::with_capacity(out_tys.len());
    br1_res.push(push_inline_node(
        func,
        br1,
        ElemTy::Bool,
        Op::ConstInt(1),
        &mut br1_nodes,
    ));
    br1_res.extend(
        out_tys[1..]
            .iter()
            .map(|&ty| dummy_zero_node(func, br1, ty, &mut br1_nodes)),
    );
    func.regions[br1].nodes = br1_nodes;
    func.set_results(br1, br1_res);

    let g = push_binary_gamma(
        func,
        dst,
        hit_cold,
        g_inputs,
        (br0, br1),
        out_tys,
        dst_nodes,
    );
    Ok(project_all(func, dst, g, out_tys, dst_nodes))
}

fn emit_hot_post_guard(
    func: &mut Function,
    hot_body: RegionId,
    (g_root, hit_cold_now): (NodeId, NodeId),
    (g_projs, hot_state_args, pre_or_arg, post_nodes): (&[NodeId], &[NodeId], &[NodeId], &[NodeId]),
    (body_reg, orig_tys): (&crate::ir::Region, &[ElemTy]),
    hot_map: &BTreeMap<NodeId, NodeId>,
    hot_nodes: &mut Vec<NodeId>,
) -> Result<(NodeId, Vec<NodeId>), DangerSignal> {
    let inline_flat = post_nodes
        .iter()
        .all(|&n| is_non_trapping_flat_node(func, n) && !body_reg.proof_guards.contains_key(&n));
    if inline_flat {
        let mut flat_map = hot_map.clone();
        bind_gamma_projs(func, g_root, g_projs, post_nodes, &mut flat_map);
        let mut ignored = Vec::new();
        clone_region_nodes_mapped(
            func,
            hot_body,
            Some(g_root),
            post_nodes,
            &body_reg.proof_guards,
            &mut flat_map,
            hot_nodes,
            &mut ignored,
        )?;
        let hot_cont = flat_map
            .get(&body_reg.results[0])
            .copied()
            .unwrap_or(body_reg.results[0]);
        let cont_ty = func.nodes[hot_cont].ty;
        let z = push_inline_node(func, hot_body, cont_ty, Op::ConstInt(0), hot_nodes);
        let cont_sel = push_inline_node(
            func,
            hot_body,
            cont_ty,
            Op::Select {
                cond: hit_cold_now,
                t_val: z,
                f_val: hot_cont,
            },
            hot_nodes,
        );
        let states = body_reg.results[1..]
            .iter()
            .map(|&r| flat_map.get(&r).copied().unwrap_or(r))
            .collect();
        return Ok((cont_sel, states));
    }
    let k = hot_state_args.len();
    let mut map_p = hot_map.clone();
    bind_gamma_projs(func, g_root, g_projs, post_nodes, &mut map_p);
    let mut scope_list: Vec<NodeId> = hot_state_args.to_vec();
    scope_list.extend(pre_or_arg.iter().filter_map(|id| hot_map.get(id).copied()));
    scope_list.extend_from_slice(g_projs);
    let pre_set: BTreeSet<NodeId> = pre_or_arg.iter().copied().collect();
    let mut post_refs = BTreeSet::new();
    collect_nodes_refs(func, post_nodes, &pre_set, &mut post_refs);
    post_refs.extend(
        body_reg
            .results
            .iter()
            .copied()
            .filter(|r| pre_set.contains(r)),
    );
    post_refs.extend(
        post_nodes
            .iter()
            .filter_map(|n| body_reg.proof_guards.get(n).copied())
            .filter(|g| pre_set.contains(g)),
    );
    let mut needed: BTreeSet<NodeId> = hot_state_args.iter().chain(g_projs).copied().collect();
    needed.extend(post_refs.iter().filter_map(|id| map_p.get(id).copied()));
    let mut seen = BTreeSet::new();
    let pure_inps: Vec<NodeId> = scope_list
        .into_iter()
        .filter(|id| needed.contains(id) && seen.insert(*id))
        .collect();
    let cont_ty = func.nodes[body_reg.results[0]].ty;
    let mut pg_tys = Vec::with_capacity(1 + k);
    pg_tys.push(cont_ty);
    pg_tys.extend_from_slice(orig_tys);

    let pg_br0 = func.new_region(
        hot_body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let (_, mut br0_map) = bind_scope_args(func, pg_br0, &pure_inps, &map_p);
    let (mut br0_nodes, mut br0_guards) = (Vec::new(), Vec::new());
    clone_region_nodes_mapped(
        func,
        pg_br0,
        Some(g_root),
        post_nodes,
        &body_reg.proof_guards,
        &mut br0_map,
        &mut br0_nodes,
        &mut br0_guards,
    )?;
    let br0_res: Vec<NodeId> = body_reg
        .results
        .iter()
        .map(|&r| br0_map.get(&r).copied().unwrap_or(r))
        .collect();
    func.regions[pg_br0].nodes = br0_nodes;
    func.set_results(pg_br0, br0_res);
    bind_pending_guards(func, pg_br0, &br0_guards);

    let pg_br1 = func.new_region(
        hot_body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let (br1_args, _) = bind_scope_args(func, pg_br1, &pure_inps, &map_p);
    let mut br1_nodes = Vec::new();
    let mut br1_res = Vec::with_capacity(1 + k);
    br1_res.push(push_inline_node(
        func,
        pg_br1,
        cont_ty,
        Op::ConstInt(0),
        &mut br1_nodes,
    ));
    for &h_arg in hot_state_args {
        let pos = pure_inps.iter().position(|&x| x == h_arg).unwrap_or(0);
        br1_res.push(br1_args[pos]);
    }
    func.regions[pg_br1].nodes = br1_nodes;
    func.set_results(pg_br1, br1_res);

    let pg = push_binary_gamma(
        func,
        hot_body,
        hit_cold_now,
        pure_inps,
        (pg_br0, pg_br1),
        &pg_tys,
        hot_nodes,
    );
    let projs = project_all(func, hot_body, pg, &pg_tys, hot_nodes);
    Ok((projs[0], projs[1..].to_vec()))
}
