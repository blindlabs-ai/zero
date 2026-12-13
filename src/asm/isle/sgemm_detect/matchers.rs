//! Counted-loop and linear-index matchers for triple-nested SGEMM `Op::Theta` detection.

use crate::ir::{CmpKind, Function, NodeId, Op, RegionId};

use super::DimRef;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LoopVar {
    I,
    J,
    K,
    Dim(DimRef),
}

pub(super) fn unwrap_cast(func: &Function, mut nid: NodeId) -> NodeId {
    while let Op::Cast { val, .. } = func.nodes[nid].op {
        nid = val;
    }
    nid
}

pub(super) fn resolve_dim_in_root(func: &Function, nid: NodeId) -> Option<DimRef> {
    let nid = unwrap_cast(func, nid);
    let node = &func.nodes[nid];
    if let Op::ConstInt(c) = node.op {
        return Some(DimRef::Const(c));
    }
    (node.region == func.root_region
        && matches!(node.op, Op::RegionArg { .. })
        && !node.ty.is_mem_token())
    .then_some(DimRef::Root(nid))
}

pub(super) struct ThetaHeader {
    pub(super) body: RegionId,
    pub(super) inputs: Vec<NodeId>,
    pub(super) tb_var: NodeId,
    pub(super) var_slot: usize,
    pub(super) lim_slot: Option<usize>,
    pub(super) bound: NodeId,
}

pub(super) fn match_counted_theta(
    func: &Function,
    theta_nid: NodeId,
    outer_const: &dyn Fn(NodeId) -> Option<i64>,
) -> Option<ThetaHeader> {
    let Op::Theta { inputs, body, .. } = &func.nodes[theta_nid].op else {
        return None;
    };
    let breg = &func.regions[*body];
    if breg.arguments.len() != inputs.len() || breg.results.len() != inputs.len() + 1 {
        return None;
    }
    let Op::Cmp(raw_ck, cl, cr) = func.nodes[breg.results[0]].op else {
        return None;
    };
    let (next_v, tb_lim) = match raw_ck {
        CmpKind::Ult | CmpKind::Lt => (cl, cr),
        CmpKind::Ugt | CmpKind::Gt => (cr, cl),
        _ => return None,
    };
    let lim_slot = breg.arguments.iter().position(|&a| a == tb_lim);
    if lim_slot.is_some_and(|ls| breg.results[ls + 1] != tb_lim) {
        return None;
    }
    let var_slot = breg.results.iter().skip(1).position(|&r| r == next_v)?;
    if Some(var_slot) == lim_slot {
        return None;
    }
    let tb_var = breg.arguments[var_slot];
    let Op::Add(aa, ab) = func.nodes[next_v].op else {
        return None;
    };
    let is_one = |nid: NodeId| -> bool {
        func.nodes[nid].op == Op::ConstInt(1)
            || breg
                .arguments
                .iter()
                .position(|&a| a == nid)
                .is_some_and(|p| outer_const(inputs[p]) == Some(1))
    };
    if !((aa == tb_var && is_one(ab)) || (ab == tb_var && is_one(aa)))
        || outer_const(inputs[var_slot]) != Some(0)
    {
        return None;
    }
    let bound = if let Some(ls) = lim_slot {
        inputs[ls]
    } else {
        let u = unwrap_cast(func, tb_lim);
        if func.nodes[u].region == *body && !matches!(func.nodes[u].op, Op::ConstInt(_)) {
            return None;
        }
        tb_lim
    };
    Some(ThetaHeader {
        body: *body,
        inputs: inputs.clone(),
        tb_var,
        var_slot,
        lim_slot,
        bound,
    })
}

pub(super) fn find_single_theta(func: &Function, rid: RegionId) -> Option<NodeId> {
    let mut found = None;
    for &nid in &func.regions[rid].nodes {
        match func.nodes[nid].op {
            Op::Theta { .. } => {
                if found.replace(nid).is_some() {
                    return None;
                }
            }
            Op::Gamma { .. } | Op::Div(..) | Op::Rem(..) | Op::HostEffect { .. } => return None,
            _ => {}
        }
    }
    found
}

pub(super) struct VarEnv<'a> {
    pub(super) func: &'a Function,
    pub(super) i_hdr: &'a ThetaHeader,
    pub(super) j_hdr: &'a ThetaHeader,
    pub(super) k_hdr: Option<&'a ThetaHeader>,
}

pub(super) fn classify_var(env: &VarEnv<'_>, mut nid: NodeId) -> Option<LoopVar> {
    for _ in 0..8 {
        nid = unwrap_cast(env.func, nid);
        let levels = [
            env.k_hdr.map(|h| (h, LoopVar::K)),
            Some((env.j_hdr, LoopVar::J)),
            Some((env.i_hdr, LoopVar::I)),
        ];
        let mut stepped = false;
        for (hdr, lv) in levels.into_iter().flatten() {
            if nid == hdr.tb_var {
                return Some(lv);
            }
            if env.func.nodes[nid].region == hdr.body
                && let Op::RegionArg { index, .. } = env.func.nodes[nid].op
            {
                nid = *hdr.inputs.get(index)?;
                stepped = true;
                break;
            }
        }
        if !stepped {
            return resolve_dim_in_root(env.func, nid).map(LoopVar::Dim);
        }
    }
    None
}

fn unwrap_inv_expr(env: &VarEnv<'_>, mut nid: NodeId) -> NodeId {
    for _ in 0..8 {
        nid = unwrap_cast(env.func, nid);
        let levels = [env.k_hdr, Some(env.j_hdr), Some(env.i_hdr)];
        let mut stepped = false;
        for hdr in levels.into_iter().flatten() {
            if nid == hdr.tb_var {
                return nid;
            }
            if env.func.nodes[nid].region == hdr.body
                && let Op::RegionArg { index, .. } = env.func.nodes[nid].op
                && let Some(&outer) = hdr.inputs.get(index)
            {
                nid = outer;
                stepped = true;
                break;
            }
        }
        if !stepped {
            break;
        }
    }
    nid
}

fn match_shl_const(env: &VarEnv<'_>, nid: NodeId, row: LoopVar) -> Option<i64> {
    let Op::Shl(val, sh_n) = env.func.nodes[unwrap_inv_expr(env, nid)].op else {
        return None;
    };
    if classify_var(env, val) != Some(row) {
        return None;
    }
    let Some(LoopVar::Dim(DimRef::Const(sh))) = classify_var(env, sh_n) else {
        return None;
    };
    (0..63).contains(&sh).then_some(sh)
}

fn match_scaled_row(env: &VarEnv<'_>, nid: NodeId, row: LoopVar, stride: DimRef) -> bool {
    let nid = unwrap_inv_expr(env, nid);
    if stride == DimRef::Const(1) && classify_var(env, nid) == Some(row) {
        return true;
    }
    match env.func.nodes[nid].op {
        Op::Mul(a, b) => {
            let chk = |r: NodeId, s: NodeId| {
                classify_var(env, r) == Some(row)
                    && classify_var(env, s) == Some(LoopVar::Dim(stride))
            };
            chk(a, b) || chk(b, a)
        }
        Op::Shl(..) => matches!(
            stride,
            DimRef::Const(s) if match_shl_const(env, nid, row).is_some_and(|sh| (1i64 << sh) == s)
        ),
        Op::Add(x, y) => matches!(
            stride,
            DimRef::Const(s) if [(x, y), (y, x)].into_iter().any(|(a, b)| {
                match_shl_const(env, a, row).is_some_and(|sh| {
                    classify_var(env, b) == Some(row) && (1i64 << sh).saturating_add(1) == s
                })
            })
        ),
        Op::Sub(x, y) => matches!(
            stride,
            DimRef::Const(s) if match_shl_const(env, x, row).is_some_and(|sh| {
                classify_var(env, y) == Some(row) && (1i64 << sh) - 1 == s
            })
        ),
        _ => false,
    }
}

pub(super) fn match_linear_idx(
    env: &VarEnv<'_>,
    nid: NodeId,
    row: LoopVar,
    stride: DimRef,
    col: LoopVar,
) -> bool {
    let Op::Add(a, b) = env.func.nodes[unwrap_inv_expr(env, nid)].op else {
        return false;
    };
    let chk = |s: NodeId, c: NodeId| {
        classify_var(env, c) == Some(col) && match_scaled_row(env, s, row, stride)
    };
    chk(a, b) || chk(b, a)
}

pub(super) fn resolve_const_in_hdr(
    func: &Function,
    hdr: &ThetaHeader,
    outer: &dyn Fn(NodeId) -> Option<i64>,
    nid: NodeId,
) -> Option<i64> {
    let n = unwrap_cast(func, nid);
    if let Op::ConstInt(c) = func.nodes[n].op {
        return Some(c);
    }
    if func.nodes[n].region == hdr.body
        && let Op::RegionArg { index, .. } = func.nodes[n].op
    {
        return outer(*hdr.inputs.get(index)?);
    }
    None
}
