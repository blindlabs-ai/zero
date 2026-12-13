//! Per-region backward SSA liveness sweep and nested region live-across propagation.

use crate::ir::{NodeId, Op, RegClass, Region, RegionId, RegionKind};

use super::super::types::{LivenessCtx, RegionLiveState};
use super::coalesce::record_node_coalesce_and_operand_edges;

impl RegionLiveState {
    fn new() -> Self {
        Self {
            live_list: Vec::new(),
            class_live: [Vec::new(), Vec::new()],
            live_gprs: 0,
            live_vecs: 0,
        }
    }

    fn adjust_counts(&mut self, ctx: &LivenessCtx<'_>, id: NodeId, add: bool) {
        if ctx.enclosing_mask[id] {
            return;
        }
        match (ctx.node_class[id], add) {
            (Some(RegClass::Gpr), true) => self.live_gprs += 1,
            (Some(RegClass::Gpr), false) => self.live_gprs -= 1,
            (Some(RegClass::Vec), true) => self.live_vecs += 1,
            (Some(RegClass::Vec), false) => self.live_vecs -= 1,
            (None, _) => {}
        }
    }

    fn insert(&mut self, ctx: &mut LivenessCtx<'_>, id: NodeId) {
        if ctx.active[id] && !ctx.in_live[id] {
            ctx.in_live[id] = true;
            self.live_list.push(id);
            if let Some(cls) = ctx.node_class[id] {
                self.class_live[usize::from(cls == RegClass::Vec)].push(id);
            }
            self.adjust_counts(ctx, id, true);
        }
    }

    fn remove(&mut self, ctx: &mut LivenessCtx<'_>, id: NodeId) {
        if ctx.in_live[id] {
            ctx.in_live[id] = false;
            if let Some(pos) = self.live_list.iter().position(|&x| x == id) {
                self.live_list.swap_remove(pos);
            }
            if let Some(cls) = ctx.node_class[id] {
                let cl = &mut self.class_live[usize::from(cls == RegClass::Vec)];
                if let Some(pos) = cl.iter().position(|&x| x == id) {
                    cl.swap_remove(pos);
                }
            }
            self.adjust_counts(ctx, id, false);
        }
    }

    #[inline]
    fn bump_peaks(&self, ctx: &mut LivenessCtx<'_>, eg: usize, ev: usize) {
        ctx.graph.peak_gprs = ctx.graph.peak_gprs.max(eg + self.live_gprs);
        ctx.graph.peak_vecs = ctx.graph.peak_vecs.max(ev + self.live_vecs);
    }
}

fn record_enclosing_interference(
    ctx: &mut LivenessCtx<'_>,
    rid: RegionId,
    enclosing: &[NodeId],
    gamma_ins: Option<&[NodeId]>,
) {
    let mut enc = [Vec::new(), Vec::new()];
    for &id in enclosing {
        ctx.enclosing_mask[id] = true;
        if let Some(cls) = ctx.node_class[id] {
            enc[usize::from(cls == RegClass::Vec)].push(id);
        }
    }
    if enc[0].is_empty() && enc[1].is_empty() {
        return;
    }
    let reg = &ctx.func.regions[rid];
    for (slot, &id) in reg.arguments.iter().enumerate() {
        if !ctx.active[id] {
            continue;
        }
        let direct_in = gamma_ins.and_then(|ins| ins.get(slot).copied());
        if let Some(in_id) = direct_in
            && ctx.active[in_id]
            && ctx.node_class[in_id] == ctx.node_class[id]
        {
            ctx.graph.add_coalesce_pref(id, in_id);
        }
        if let Some(cls) = ctx.node_class[id] {
            for &outer in &enc[usize::from(cls == RegClass::Vec)] {
                if direct_in != Some(outer) {
                    ctx.graph.add_edge(outer, id);
                }
            }
        }
    }
    for &id in &reg.nodes {
        if ctx.active[id]
            && let Some(cls) = ctx.node_class[id]
        {
            for &outer in &enc[usize::from(cls == RegClass::Vec)] {
                ctx.graph.add_edge(outer, id);
            }
        }
    }
}

fn collect_child_live_across<'a>(
    ctx: &mut LivenessCtx<'a>,
    nid: NodeId,
    live_list: &[NodeId],
    enclosing: &[NodeId],
    out: &mut Vec<(RegionId, Vec<NodeId>, usize, usize, Option<&'a [NodeId]>)>,
) {
    *ctx.stamp += 1;
    let s = *ctx.stamp;
    let mut across = Vec::with_capacity(live_list.len() + enclosing.len());
    let (mut cg, mut cv) = (0usize, 0usize);
    let mut mark = |id: NodeId, ctx: &mut LivenessCtx<'a>| {
        if ctx.mark_stamp[id] != s {
            ctx.mark_stamp[id] = s;
            across.push(id);
            match ctx.node_class[id] {
                Some(RegClass::Gpr) => cg += 1,
                Some(RegClass::Vec) => cv += 1,
                None => {}
            }
        }
    };
    for &id in live_list {
        if id != nid && !matches!(ctx.func.nodes[id].op, Op::Project { owner, .. } if owner == nid)
        {
            mark(id, ctx);
        }
    }
    for &id in enclosing {
        mark(id, ctx);
    }
    match &ctx.func.nodes[nid].op {
        Op::Gamma {
            inputs, branches, ..
        } => {
            let ins = Some(inputs.as_slice());
            for (idx, &br) in branches.iter().enumerate() {
                let v = if idx + 1 == branches.len() {
                    std::mem::take(&mut across)
                } else {
                    across.clone()
                };
                out.push((br, v, cg, cv, ins));
            }
        }
        Op::Theta { body, .. } => {
            if let Some(used) = &ctx.outer_memo[*body] {
                for &u in used {
                    let eff = ctx.slice_len_rep.get(u).copied().flatten().unwrap_or(u);
                    if ctx.active[eff] {
                        mark(eff, ctx);
                    }
                }
            }
            out.push((*body, across, cg, cv, None));
        }
        _ => {}
    }
}

pub(crate) fn compute_region_liveness<'a>(
    ctx: &mut LivenessCtx<'a>,
    rid: RegionId,
    enclosing: &[NodeId],
    eg: usize,
    ev: usize,
    gamma_ins: Option<&'a [NodeId]>,
) {
    let mut work: Vec<(RegionId, Vec<NodeId>, usize, usize, Option<&'a [NodeId]>)> =
        vec![(rid, enclosing.to_vec(), eg, ev, gamma_ins)];
    let mut ops = Vec::new();
    let mut children = Vec::new();
    while let Some((rid, enclosing, eg, ev, gamma_ins)) = work.pop() {
        if ctx.visited[rid] {
            continue;
        }
        ctx.visited[rid] = true;
        record_enclosing_interference(ctx, rid, &enclosing, gamma_ins);

        let reg = &ctx.func.regions[rid];
        let mut state = RegionLiveState::new();
        for &res in &reg.results {
            state.insert(ctx, res);
        }
        if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
            if let Some(used_outer) = &ctx.outer_memo[reg.id] {
                for &u in used_outer {
                    state.insert(ctx, u);
                }
            }
            for (slot, &arg_id) in reg.arguments.iter().enumerate() {
                if let Some(&res_id) = reg.results.get(slot + 1)
                    && ctx.active[arg_id]
                    && ctx.active[res_id]
                {
                    ctx.graph.add_coalesce_pref(res_id, arg_id);
                }
            }
        }
        state.bump_peaks(ctx, eg, ev);

        children.clear();
        for &nid in reg.nodes.iter().rev() {
            let nid_cls = ctx.node_class[nid];
            if ctx.active[nid]
                && let Some(cls) = nid_cls
            {
                let peers = &state.class_live[usize::from(cls == RegClass::Vec)];
                ctx.graph.adj[nid].reserve(peers.len());
                for &other in peers {
                    ctx.graph.add_edge(nid, other);
                }
            }
            if matches!(
                ctx.func.nodes[nid].op,
                Op::Gamma { .. } | Op::Theta { .. }
            ) {
                let mut sibs: [Vec<NodeId>; 2] = [Vec::new(), Vec::new()];
                for &cand in &reg.nodes {
                    if let Op::Project { owner, .. } = ctx.func.nodes[cand].op
                        && owner == nid
                        && ctx.active[cand]
                        && let Some(cls) = ctx.node_class[cand]
                    {
                        sibs[usize::from(cls == RegClass::Vec)].push(cand);
                    }
                }
                for group in &sibs {
                    for (i, &u) in group.iter().enumerate() {
                        for &v in &group[i + 1..] {
                            ctx.graph.add_edge(u, v);
                        }
                    }
                }
            }
            ops.clear();
            ctx.func.nodes[nid].op.operands(&mut ops);
            if ctx.active[nid] {
                record_node_coalesce_and_operand_edges(ctx, nid, nid_cls, &ops);
            }
            let is_root_slice_rep = ctx.slice_len_rep.get(nid).copied().flatten().is_some();
            if !is_root_slice_rep {
                state.remove(ctx, nid);
            }
            let sub: &[RegionId] = match &ctx.func.nodes[nid].op {
                Op::Gamma { branches, .. } => branches,
                Op::Theta { body, .. } => std::slice::from_ref(body),
                _ => &[],
            };
            if !sub.is_empty() {
                collect_child_live_across(ctx, nid, &state.live_list, &enclosing, &mut children);
            } else if rid == ctx.func.root_region
                && ctx.active[nid]
                && nid_cls == Some(RegClass::Gpr)
            {
                for &op_id in &ops {
                    if let Some(rep) = ctx.slice_len_rep.get(op_id).copied().flatten()
                        && ctx.active[rep]
                    {
                        ctx.graph.add_edge(nid, rep);
                    }
                }
            }
            for &op_id in &ops {
                let eff_id = ctx
                    .slice_len_rep
                    .get(op_id)
                    .copied()
                    .flatten()
                    .unwrap_or(op_id);
                state.insert(ctx, eff_id);
            }
            for &ch in sub {
                if let Some(used) = &ctx.outer_memo[ch] {
                    for &u in used {
                        state.insert(ctx, u);
                    }
                }
            }
            state.bump_peaks(ctx, eg, ev);
        }

        for &arg_id in &reg.arguments {
            state.insert(ctx, arg_id);
        }
        if rid == ctx.func.root_region {
            for &rep in ctx.root_reps {
                state.insert(ctx, rep);
            }
        }
        state.bump_peaks(ctx, eg, ev);
        for peers in &state.class_live {
            for (i, &u) in peers.iter().enumerate() {
                for &v in &peers[i + 1..] {
                    if !is_direct_gamma_passthrough(reg, gamma_ins, u, v) {
                        ctx.graph.add_edge(u, v);
                    }
                }
            }
        }
        for &id in &state.live_list {
            ctx.in_live[id] = false;
        }
        for &id in &enclosing {
            ctx.enclosing_mask[id] = false;
        }
        for child in children.drain(..).rev() {
            work.push(child);
        }
    }
}

fn is_direct_gamma_passthrough(
    reg: &Region,
    gamma_ins: Option<&[NodeId]>,
    u: NodeId,
    v: NodeId,
) -> bool {
    let Some(ins) = gamma_ins else {
        return false;
    };
    reg.arguments.iter().enumerate().any(|(slot, &arg)| {
        let inp = ins.get(slot).copied();
        (arg == u && inp == Some(v)) || (arg == v && inp == Some(u))
    })
}
