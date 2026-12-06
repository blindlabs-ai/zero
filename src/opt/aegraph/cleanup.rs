//! Post-extraction RVSDG port trimming and dead-code compaction.

use std::collections::BTreeSet;

use crate::ir::{Function, NodeId, Op, RegionId, RegionKind, RewriteTrace};
use crate::opt::ir_util::{
    collect_protected_nodes, count_global_uses, remap_op_ids, resolve_subst_slice,
};

pub(crate) fn trim_and_compact(
    func: &mut Function,
    trace: &mut RewriteTrace,
) -> Vec<Option<NodeId>> {
    trim_and_compact_status(func, trace).0
}

pub(crate) fn trim_and_compact_status(
    func: &mut Function,
    trace: &mut RewriteTrace,
) -> (Vec<Option<NodeId>>, bool) {
    let mut port_changed = false;
    if func.regions.len() > 1 {
        for _ in 0..16 {
            let changed = trim_theta_ports(func) | trim_gamma_ports(func);
            port_changed |= changed;
            if !changed {
                break;
            }
        }
    }
    let old_len = func.nodes.len();
    let remap = dce_compact(func, trace);
    (remap, port_changed || func.nodes.len() != old_len)
}

fn collect_projects_by_owner(func: &Function) -> Vec<Vec<(usize, NodeId)>> {
    let mut out = vec![Vec::new(); func.nodes.len()];
    for reg in &func.regions {
        for &pnid in &reg.nodes {
            if let Op::Project { owner, index } = func.nodes[pnid].op
                && let Some(bucket) = out.get_mut(owner)
            {
                bucket.push((index, pnid));
            }
        }
    }
    out
}

pub(crate) fn collect_region_nodes_preorder(func: &Function, rid: RegionId, out: &mut Vec<NodeId>) {
    for &nid in &func.regions[rid].nodes {
        out.push(nid);
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_region_nodes_preorder(func, br, out);
                }
            }
            Op::Theta { body, .. } => collect_region_nodes_preorder(func, *body, out),
            _ => {}
        }
    }
}

fn record_subst(subst: &mut [Option<NodeId>], uses: &mut [usize], from: NodeId, to: NodeId) {
    let target = resolve_subst_slice(subst, to);
    if target != from {
        subst[from] = Some(target);
        uses[target] += std::mem::take(&mut uses[from]);
    }
}

fn apply_subst(func: &mut Function, subst: &[Option<NodeId>]) {
    if !subst.iter().any(Option::is_some) {
        return;
    }
    let map_id = |id: NodeId| resolve_subst_slice(subst, id);
    for node in &mut func.nodes {
        remap_op_ids(&mut node.op, &map_id);
    }
    for reg in &mut func.regions {
        for res in &mut reg.results {
            *res = map_id(*res);
        }
        reg.proof_guards = std::mem::take(&mut reg.proof_guards)
            .into_iter()
            .map(|(o, g)| (map_id(o), map_id(g)))
            .collect();
    }
}

fn is_const_remat_input(func: &Function, mut nid: NodeId) -> bool {
    for _ in 0..8 {
        match func.nodes[nid].op {
            Op::ConstInt(_) | Op::ConstF32(_) | Op::BufPtr(_) => return true,
            Op::SliceLen(buf) => {
                return func
                    .bufs
                    .get(usize::from(buf))
                    .and_then(|b| b.known_len())
                    .is_some();
            }
            Op::Cast { val, .. } => nid = val,
            _ => return false,
        }
    }
    false
}

fn renumber_region_args(func: &mut Function, region: RegionId) {
    for (index, arg_id) in func.regions[region]
        .arguments
        .clone()
        .into_iter()
        .enumerate()
    {
        func.nodes[arg_id].op = Op::RegionArg { region, index };
    }
}

fn projs_for_slots(projs: &[(usize, NodeId)], slots: usize) -> Vec<Vec<NodeId>> {
    let mut out = vec![Vec::new(); slots];
    for &(idx, pnid) in projs {
        if idx < slots {
            out[idx].push(pnid);
        }
    }
    out
}

fn remap_slot_projs(
    func: &mut Function,
    owner: NodeId,
    projs: &[Vec<NodeId>],
    remap: &[Option<usize>],
) {
    for (old_s, ps) in projs.iter().enumerate() {
        if let Some(index) = remap[old_s] {
            for &p in ps {
                func.nodes[p].op = Op::Project { owner, index };
            }
        }
    }
}

fn trim_theta_ports(func: &mut Function) -> bool {
    let mut changed = false;
    let protected = collect_protected_nodes(func);
    let n = func.nodes.len();
    let mut uses = count_global_uses(func);
    let projs_by_owner = collect_projects_by_owner(func);
    let mut subst = vec![None; n];
    let mut order = Vec::with_capacity(n);
    collect_region_nodes_preorder(func, func.root_region, &mut order);

    for nid in order {
        let Op::Theta {
            inputs,
            body,
            output_tys,
        } = func.nodes[nid].op.clone()
        else {
            continue;
        };
        if inputs.is_empty() {
            continue;
        }
        let projs = projs_for_slots(&projs_by_owner[nid], inputs.len());
        let body_args = func.regions[body].arguments.clone();
        let body_results = func.regions[body].results.clone();
        let mut keep = vec![true; inputs.len()];

        for s in 0..inputs.len() {
            let arg_id = body_args[s];
            if output_tys[s].is_mem_token()
                || protected.contains(&arg_id)
                || projs[s].iter().any(|p| protected.contains(p))
            {
                continue;
            }
            if body_results
                .get(s + 1)
                .map(|&r| resolve_subst_slice(&subst, r))
                == Some(arg_id)
            {
                let ext_in = resolve_subst_slice(&subst, inputs[s]);
                record_subst(&mut subst, &mut uses, arg_id, ext_in);
                for &p in &projs[s] {
                    record_subst(&mut subst, &mut uses, p, ext_in);
                }
                keep[s] = false;
                changed = true;
            } else if projs[s].iter().all(|&p| uses[p] == 0) && uses[arg_id] == 0 {
                keep[s] = false;
                changed = true;
            }
        }
        if keep.iter().all(|&k| k) {
            continue;
        }

        let (mut new_in, mut new_tys, mut new_args) = (Vec::new(), Vec::new(), Vec::new());
        let mut new_res = vec![body_results[0]];
        let mut slot_remap = vec![None; inputs.len()];
        for s in 0..inputs.len() {
            if keep[s] {
                slot_remap[s] = Some(new_in.len());
                new_in.push(inputs[s]);
                new_tys.push(output_tys[s]);
                new_args.push(body_args[s]);
                new_res.push(body_results[s + 1]);
            }
        }
        func.nodes[nid].op = Op::Theta {
            inputs: new_in,
            body,
            output_tys: new_tys,
        };
        func.regions[body].arguments = new_args;
        func.regions[body].results = new_res;
        renumber_region_args(func, body);
        remap_slot_projs(func, nid, &projs, &slot_remap);
    }
    apply_subst(func, &subst);
    changed
}

fn resolve_gamma_branch_outer(
    func: &Function,
    subst: &[Option<NodeId>],
    br_id: RegionId,
    res_id: NodeId,
    inputs: &[NodeId],
) -> Option<NodeId> {
    let res = resolve_subst_slice(subst, res_id);
    if let Op::RegionArg { region, index } = func.nodes[res].op
        && region == br_id
    {
        return inputs.get(index).map(|&id| resolve_subst_slice(subst, id));
    }
    (func.nodes[res].region != br_id).then_some(res)
}

fn trim_gamma_ports(func: &mut Function) -> bool {
    let mut changed = false;
    let protected = collect_protected_nodes(func);
    let n = func.nodes.len();
    let mut uses = count_global_uses(func);
    let projs_by_owner = collect_projects_by_owner(func);
    let mut subst = vec![None; n];
    let mut order = Vec::with_capacity(n);
    collect_region_nodes_preorder(func, func.root_region, &mut order);

    for nid in order {
        let Op::Gamma {
            pred,
            mut inputs,
            branches,
            mut output_tys,
        } = func.nodes[nid].op.clone()
        else {
            continue;
        };
        for (s, &in_raw) in inputs.iter().enumerate() {
            let rin = resolve_subst_slice(&subst, in_raw);
            if func.nodes[rin].ty.is_mem_token() || !is_const_remat_input(func, rin) {
                continue;
            }
            for &br_id in &branches {
                let arg_id = func.regions[br_id].arguments[s];
                if !protected.contains(&arg_id) && uses[arg_id] > 0 {
                    record_subst(&mut subst, &mut uses, arg_id, rin);
                    changed = true;
                }
            }
        }

        let projs = projs_for_slots(&projs_by_owner[nid], output_tys.len());
        let mut keep_out = vec![true; output_tys.len()];
        for s in 0..output_tys.len() {
            if output_tys[s].is_mem_token() || projs[s].iter().any(|p| protected.contains(p)) {
                continue;
            }
            if projs[s].iter().all(|&p| uses[p] == 0) {
                keep_out[s] = false;
                changed = true;
                continue;
            }
            let first = branches.first().and_then(|&br| {
                resolve_gamma_branch_outer(func, &subst, br, func.regions[br].results[s], &inputs)
            });
            if let Some(outer_id) = first
                && branches.iter().all(|&br| {
                    resolve_gamma_branch_outer(
                        func,
                        &subst,
                        br,
                        func.regions[br].results[s],
                        &inputs,
                    ) == Some(outer_id)
                })
            {
                for &p in &projs[s] {
                    record_subst(&mut subst, &mut uses, p, outer_id);
                }
                keep_out[s] = false;
                changed = true;
            }
        }

        if keep_out.iter().any(|&k| !k) {
            let mut new_tys = Vec::new();
            let mut out_remap = vec![None; output_tys.len()];
            for (s, &k) in keep_out.iter().enumerate() {
                if k {
                    out_remap[s] = Some(new_tys.len());
                    new_tys.push(output_tys[s]);
                }
            }
            for &br_id in &branches {
                func.regions[br_id].results = std::mem::take(&mut func.regions[br_id].results)
                    .into_iter()
                    .enumerate()
                    .filter_map(|(s, r)| keep_out[s].then_some(r))
                    .collect();
            }
            remap_slot_projs(func, nid, &projs, &out_remap);
            output_tys = new_tys;
        }

        if !inputs.is_empty() {
            let mut keep_in = vec![true; inputs.len()];
            for s in 0..inputs.len() {
                if !func.nodes[inputs[s]].ty.is_mem_token()
                    && branches.iter().all(|&br| {
                        let a = func.regions[br].arguments[s];
                        !protected.contains(&a) && uses[a] == 0
                    })
                {
                    keep_in[s] = false;
                    changed = true;
                }
            }
            if keep_in.iter().any(|&k| !k) {
                inputs = inputs
                    .into_iter()
                    .enumerate()
                    .filter_map(|(s, v)| keep_in[s].then_some(v))
                    .collect();
                for &br_id in &branches {
                    func.regions[br_id].arguments =
                        std::mem::take(&mut func.regions[br_id].arguments)
                            .into_iter()
                            .enumerate()
                            .filter_map(|(s, a)| keep_in[s].then_some(a))
                            .collect();
                    renumber_region_args(func, br_id);
                }
            }
        }
        func.nodes[nid].op = Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        };
    }
    apply_subst(func, &subst);
    changed
}

fn push_live_node(id: NodeId, live: &mut BTreeSet<NodeId>, wl: &mut Vec<NodeId>) {
    if live.insert(id) {
        wl.push(id);
    }
}

pub(crate) fn dce_compact(func: &mut Function, trace: &mut RewriteTrace) -> Vec<Option<NodeId>> {
    let mut live = BTreeSet::new();
    let mut wl = Vec::new();
    let mut live_regs = vec![false; func.regions.len()];
    let mut rq = vec![func.root_region];
    live_regs[func.root_region] = true;
    let mut ops = Vec::new();
    while !rq.is_empty() || !wl.is_empty() {
        while let Some(rid) = rq.pop() {
            let reg = &func.regions[rid];
            for &r in &reg.results {
                push_live_node(r, &mut live, &mut wl);
            }
            for (&op_id, &gid) in &reg.proof_guards {
                push_live_node(op_id, &mut live, &mut wl);
                push_live_node(gid, &mut live, &mut wl);
            }
            live.extend(reg.arguments.iter().copied());
            for &nid in &reg.nodes {
                let n = &func.nodes[nid];
                let force = match &n.op {
                    Op::Project { .. } => n.ty.is_mem_token(),
                    Op::Gamma { .. } | Op::Theta { .. } => true,
                    _ => !n.op.is_pure(),
                };
                if force {
                    push_live_node(nid, &mut live, &mut wl);
                }
            }
        }
        while let Some(nid) = wl.pop() {
            let op = &func.nodes[nid].op;
            ops.clear();
            op.operands(&mut ops);
            for &op_id in &ops {
                push_live_node(op_id, &mut live, &mut wl);
            }
            let children: &[RegionId] = match op {
                Op::Gamma { branches, .. } => branches,
                Op::Theta { body, .. } => std::slice::from_ref(body),
                _ => &[],
            };
            for &ch in children {
                if let Some(slot) = live_regs.get_mut(ch)
                    && !*slot
                {
                    *slot = true;
                    rq.push(ch);
                }
            }
        }
    }

    let mut remap = vec![None; func.nodes.len()];
    let mut new_nodes = Vec::with_capacity(live.len());
    for (old_id, node) in func.nodes.iter().enumerate() {
        if live.contains(&old_id) {
            let new_id = new_nodes.len();
            remap[old_id] = Some(new_id);
            let mut c = node.clone();
            c.id = new_id;
            new_nodes.push(c);
        }
    }
    let dirty_dead = live_regs.iter().enumerate().any(|(rid, &ok)| {
        let r = &func.regions[rid];
        !ok && (!r.arguments.is_empty()
            || !r.nodes.is_empty()
            || !r.results.is_empty()
            || !r.proof_guards.is_empty())
    });
    if new_nodes.len() == func.nodes.len() && !dirty_dead {
        return (0..func.nodes.len()).map(Some).collect();
    }

    let map_id = |id: NodeId| remap[id].expect("live operand must be remapped");
    for node in &mut new_nodes {
        remap_op_ids(&mut node.op, &map_id);
    }
    func.nodes = new_nodes;

    for reg in &mut func.regions {
        if !live_regs[reg.id] {
            reg.arguments.clear();
            reg.nodes.clear();
            reg.results.clear();
            reg.proof_guards.clear();
            continue;
        }
        match &mut reg.kind {
            RegionKind::Root => {}
            RegionKind::GammaBranch {
                gamma_node: owner, ..
            }
            | RegionKind::ThetaBody { theta_node: owner } => {
                if let Some(new_id) = remap.get(*owner).copied().flatten() {
                    *owner = new_id;
                }
            }
        }
        reg.arguments = reg.arguments.iter().filter_map(|&id| remap[id]).collect();
        reg.nodes = reg.nodes.iter().filter_map(|&id| remap[id]).collect();
        reg.results = reg.results.iter().map(|&id| map_id(id)).collect();
        reg.proof_guards = std::mem::take(&mut reg.proof_guards)
            .into_iter()
            .map(|(o, g)| (map_id(o), map_id(g)))
            .collect();
    }
    for rid in 0..func.regions.len() {
        if !matches!(func.regions[rid].kind, RegionKind::Root) {
            renumber_region_args(func, rid);
        }
    }
    trace.steps.retain_mut(|step| {
        remap
            .get(step.after_node)
            .copied()
            .flatten()
            .is_some_and(|new_after| {
                step.after_node = new_after;
                true
            })
    });
    remap
}
