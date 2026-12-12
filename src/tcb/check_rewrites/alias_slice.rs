use crate::ir::EffectAccess::HostIo;
use crate::ir::Op::{HostEffect, MemInit, SafetyAssert};
use crate::ir::rvsdg::{node_mem_input, set_node_mem_input};
use crate::ir::{
    AliasZoneMap, AxiomId, DangerSignal, Function, NodeId, Op, RegionId, RewriteStep,
    SideCondition, effects_commute, node_slice_token,
};

use super::{ensure, fail_rewrite};

type Res = Result<(), DangerSignal>;

fn is_bar(op: &Op) -> bool {
    matches!(op, HostEffect { .. } | SafetyAssert { .. } | MemInit)
}

fn check_pair(f: &Function, r: RegionId, z: &AliasZoneMap, p: (NodeId, NodeId)) -> Res {
    let (e, l) = p;
    let reg = f
        .regions
        .get(r)
        .ok_or_else(|| fail_rewrite(l, "missing region"))?;
    let pos = |id| reg.nodes.iter().position(|&x| x == id);
    let (Some(pe), Some(pl)) = (pos(e), pos(l)) else {
        return Err(fail_rewrite(l, "DisjointAliasSlices missing node"));
    };
    ensure(pe < pl, l, "order reversed")?;
    let (Some(ae), Some(al)) = (node_slice_token(f, e), node_slice_token(f, l)) else {
        return Err(fail_rewrite(l, "missing token"));
    };
    let ok = ae.access != HostIo && al.access != HostIo && effects_commute(ae, al);
    ensure(ok, l, "tokens do not commute")?;
    let hit_bar = reg.nodes[pe..=pl].iter().any(|&id| is_bar(&f.nodes[id].op));
    ensure(
        !hit_bar && z.can_commute_slice_tokens(f, r, e, l).commutes(),
        l,
        "blocked",
    )
}

pub(super) fn check_disjoint_slices_cond(
    f: &Function,
    r: RegionId,
    n: NodeId,
    sc: &SideCondition,
) -> Res {
    let SideCondition::DisjointAliasSlices {
        earlier: e,
        later: l,
        earlier_token: et,
        later_token: lt,
    } = *sc
    else {
        return Ok(());
    };
    let tok_ok = node_slice_token(f, e) == Some(et) && node_slice_token(f, l) == Some(lt);
    ensure(tok_ok, n, "slice token mismatch")?;
    check_pair(f, r, &AliasZoneMap::from_function(f), (e, l))
}

/// Verifies `DisjointSliceCommute` operand parity and full mem-chain safety.
pub fn verify_alias_slice_relax(in_f: &Function, opt_f: &Function, step: &RewriteStep) -> Res {
    let bn = step.before_node;
    ensure(step.axiom == AxiomId::DisjointSliceCommute, bn, "bad axiom")?;
    let (b, a) = (&in_f.nodes[bn], &opt_f.nodes[step.after_node]);
    let (Some(orig_m), Some(tgt_m)) = (node_mem_input(&b.op), node_mem_input(&a.op)) else {
        return Err(fail_rewrite(bn, "missing mem input"));
    };
    let mut exp = b.op.clone();
    let op_ok = b.ty == a.ty && set_node_mem_input(&mut exp, tgt_m) && exp == a.op;
    ensure(
        op_ok && !is_bar(&b.op) && !is_bar(&a.op),
        step.after_node,
        "op diverged",
    )?;
    let zones = AliasZoneMap::from_function(in_f);
    let mut seen = Vec::new();
    for sc in &step.side_conditions {
        let SideCondition::DisjointAliasSlices { earlier, later, .. } = *sc else {
            continue;
        };
        ensure(later == bn, bn, "later != before_node")?;
        check_disjoint_slices_cond(in_f, step.region, bn, sc)?;
        seen.push(earlier);
    }
    ensure(!seen.is_empty(), bn, "missing DisjointAliasSlices")?;
    let (mut cur, mut steps) = (orig_m, 0usize);
    let limit = in_f.regions[step.region].nodes.len();
    while cur != tgt_m {
        steps += 1;
        ensure(
            steps <= limit && seen.contains(&cur),
            bn,
            "unwitnessed mem-chain skip",
        )?;
        check_pair(in_f, step.region, &zones, (cur, bn))?;
        cur = node_mem_input(&in_f.nodes[cur].op).ok_or_else(|| fail_rewrite(bn, "chain end"))?;
    }
    Ok(())
}
