//! Triple-nested `ElemTy::F32` SGEMM `Op::Theta` detector.

use crate::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DimRef {
    Const(i64),
    Root(NodeId),
}

pub(super) struct SgemmSpec {
    pub(super) a_buf: u8,
    pub(super) b_buf: u8,
    pub(super) c_buf: u8,
    pub(super) m_dim: DimRef,
    pub(super) n_dim: DimRef,
    pub(super) k_dim: DimRef,
    pub(super) root_region: RegionId,
    pub(super) k_body: RegionId,
    pub(super) a_load_node: NodeId,
    pub(super) b_load_node: NodeId,
    pub(super) fma_node: NodeId,
    pub(super) c_store_node: NodeId,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopVar {
    I,
    J,
    K,
    Dim(DimRef),
}

fn unwrap_cast(func: &Function, mut nid: NodeId) -> NodeId {
    while let Op::Cast { val, .. } = func.nodes[nid].op {
        nid = val;
    }
    nid
}

fn resolve_dim_in_root(func: &Function, nid: NodeId) -> Option<DimRef> {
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

struct ThetaHeader {
    body: RegionId,
    inputs: Vec<NodeId>,
    tb_var: NodeId,
    var_slot: usize,
    lim_slot: Option<usize>,
    bound: NodeId,
}

fn match_counted_theta(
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

fn find_single_theta(func: &Function, rid: RegionId) -> Option<NodeId> {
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

struct VarEnv<'a> {
    func: &'a Function,
    i_hdr: &'a ThetaHeader,
    j_hdr: &'a ThetaHeader,
    k_hdr: Option<&'a ThetaHeader>,
}

fn classify_var(env: &VarEnv<'_>, mut nid: NodeId) -> Option<LoopVar> {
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

fn match_shl_const(env: &VarEnv<'_>, nid: NodeId, row: LoopVar) -> Option<i64> {
    let Op::Shl(val, sh_n) = env.func.nodes[unwrap_cast(env.func, nid)].op else {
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
    let nid = unwrap_cast(env.func, nid);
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

fn match_linear_idx(
    env: &VarEnv<'_>,
    nid: NodeId,
    row: LoopVar,
    stride: DimRef,
    col: LoopVar,
) -> bool {
    let Op::Add(a, b) = env.func.nodes[unwrap_cast(env.func, nid)].op else {
        return false;
    };
    let chk = |s: NodeId, c: NodeId| {
        classify_var(env, c) == Some(col) && match_scaled_row(env, s, row, stride)
    };
    chk(a, b) || chk(b, a)
}

fn resolve_const_in_hdr(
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

pub(super) fn detect_sgemm(func: &Function) -> Option<SgemmSpec> {
    let root_id = func.root_region;
    let i_theta = find_single_theta(func, root_id)?;
    let root_const = |nid: NodeId| match func.nodes[unwrap_cast(func, nid)].op {
        Op::ConstInt(c) => Some(c),
        _ => None,
    };
    let i_hdr = match_counted_theta(func, i_theta, &root_const)?;
    let m_dim = resolve_dim_in_root(func, i_hdr.bound)?;
    if func.regions[i_hdr.body]
        .nodes
        .iter()
        .any(|&n| matches!(func.nodes[n].op, Op::Store { .. }))
    {
        return None;
    }

    let j_theta = find_single_theta(func, i_hdr.body)?;
    let i_const = |nid| resolve_const_in_hdr(func, &i_hdr, &root_const, nid);
    let j_hdr = match_counted_theta(func, j_theta, &i_const)?;
    let env_j = VarEnv {
        func,
        i_hdr: &i_hdr,
        j_hdr: &j_hdr,
        k_hdr: None,
    };
    let LoopVar::Dim(n_dim) = classify_var(&env_j, j_hdr.bound)? else {
        return None;
    };

    let k_theta = find_single_theta(func, j_hdr.body)?;
    let mut c_stores = Vec::new();
    for &bn in &func.regions[j_hdr.body].nodes {
        if let Op::Store { buf, idx, val, .. } = func.nodes[bn].op {
            c_stores.push((bn, buf, idx, val));
        }
    }
    if c_stores.len() != 1 {
        return None;
    }
    let (c_store_node, c_buf, c_idx, c_val) = c_stores[0];
    if !match_linear_idx(&env_j, c_idx, LoopVar::I, n_dim, LoopVar::J) {
        return None;
    }
    let Op::Project {
        owner,
        index: acc_idx,
    } = func.nodes[unwrap_cast(func, c_val)].op
    else {
        return None;
    };
    if owner != k_theta {
        return None;
    }

    let j_const = |nid| resolve_const_in_hdr(func, &j_hdr, &i_const, nid);
    let k_hdr = match_counted_theta(func, k_theta, &j_const)?;
    let env_k = VarEnv {
        func,
        i_hdr: &i_hdr,
        j_hdr: &j_hdr,
        k_hdr: Some(&k_hdr),
    };
    let LoopVar::Dim(k_dim) = classify_var(&env_k, k_hdr.bound)? else {
        return None;
    };

    let k_reg = &func.regions[k_hdr.body];
    if k_reg.nodes.iter().any(|&bn| {
        matches!(
            func.nodes[bn].op,
            Op::Gamma { .. } | Op::Theta { .. } | Op::Store { .. } | Op::Div(..) | Op::Rem(..)
        )
    }) {
        return None;
    }
    let non_mem_mut: Vec<usize> = (0..k_hdr.inputs.len())
        .filter(|&s| {
            s != k_hdr.var_slot
                && Some(s) != k_hdr.lim_slot
                && !func.nodes[k_reg.arguments[s]].ty.is_mem_token()
                && k_reg.results[s + 1] != k_reg.arguments[s]
        })
        .collect();
    if non_mem_mut.as_slice() != [acc_idx] {
        return None;
    }
    let tb_acc = k_reg.arguments[acc_idx];
    if func.nodes[tb_acc].ty != ElemTy::F32
        || !matches!(
            func.nodes[unwrap_cast(func, k_hdr.inputs[acc_idx])].op,
            Op::ConstF32(0) | Op::ConstInt(0)
        )
    {
        return None;
    }
    let next_acc = unwrap_cast(func, k_reg.results[acc_idx + 1]);
    let (lhs_p, rhs_p) = match func.nodes[next_acc].op {
        Op::Fma(a, b, c) if unwrap_cast(func, c) == tb_acc => (a, b),
        Op::Add(x, y) if unwrap_cast(func, x) == tb_acc => {
            match func.nodes[unwrap_cast(func, y)].op {
                Op::Mul(a, b) => (a, b),
                _ => return None,
            }
        }
        Op::Add(x, y) if unwrap_cast(func, y) == tb_acc => {
            match func.nodes[unwrap_cast(func, x)].op {
                Op::Mul(a, b) => (a, b),
                _ => return None,
            }
        }
        _ => return None,
    };

    let (lu, ru) = (unwrap_cast(func, lhs_p), unwrap_cast(func, rhs_p));
    let (
        Op::Load {
            buf: b0, idx: i0, ..
        },
        Op::Load {
            buf: b1, idx: i1, ..
        },
    ) = (&func.nodes[lu].op, &func.nodes[ru].op)
    else {
        return None;
    };
    let is_a = |buf: u8, idx: NodeId| {
        buf != c_buf && match_linear_idx(&env_k, idx, LoopVar::I, k_dim, LoopVar::K)
    };
    let is_b = |buf: u8, idx: NodeId| {
        buf != c_buf && match_linear_idx(&env_k, idx, LoopVar::K, n_dim, LoopVar::J)
    };
    let (a_buf, a_load_node, b_buf, b_load_node) = if is_a(*b0, *i0) && is_b(*b1, *i1) {
        (*b0, lu, *b1, ru)
    } else if is_a(*b1, *i1) && is_b(*b0, *i0) {
        (*b1, ru, *b0, lu)
    } else {
        return None;
    };

    Some(SgemmSpec {
        a_buf,
        b_buf,
        c_buf,
        m_dim,
        n_dim,
        k_dim,
        root_region: root_id,
        k_body: k_hdr.body,
        a_load_node,
        b_load_node,
        fma_node: next_acc,
        c_store_node,
    })
}

#[derive(Clone, Copy)]
enum SgemmStrideMode {
    Mul,
    #[cfg(test)]
    Shl(i64),
    #[cfg(test)]
    Unit,
    #[cfg(test)]
    AddShift(i64),
    #[cfg(test)]
    SubShift(i64),
}

fn emit_scaled_row(
    f: &mut Function,
    reg: RegionId,
    row: NodeId,
    stride: NodeId,
    mode: SgemmStrideMode,
) -> NodeId {
    match mode {
        SgemmStrideMode::Mul => f.push_node(reg, ElemTy::U64, Op::Mul(row, stride)),
        #[cfg(test)]
        SgemmStrideMode::Shl(sh) => {
            let s = f.push_node(reg, ElemTy::I64, Op::ConstInt(sh));
            f.push_node(reg, ElemTy::U64, Op::Shl(row, s))
        }
        #[cfg(test)]
        SgemmStrideMode::Unit => row,
        #[cfg(test)]
        SgemmStrideMode::AddShift(sh) => {
            let s = f.push_node(reg, ElemTy::I64, Op::ConstInt(sh));
            let shl = f.push_node(reg, ElemTy::U64, Op::Shl(row, s));
            f.push_node(reg, ElemTy::U64, Op::Add(row, shl))
        }
        #[cfg(test)]
        SgemmStrideMode::SubShift(sh) => {
            let s = f.push_node(reg, ElemTy::I64, Op::ConstInt(sh));
            let shl = f.push_node(reg, ElemTy::U64, Op::Shl(row, s));
            f.push_node(reg, ElemTy::U64, Op::Sub(shl, row))
        }
    }
}

struct SgemmIrBuildOpts {
    name: String,
    dims: [i64; 3],
    static_lens: Option<[usize; 3]>,
    carry_dims: bool,
    modes: [SgemmStrideMode; 3],
    commute_b_add: bool,
}

fn push_theta(
    f: &mut Function,
    parent: RegionId,
    body: RegionId,
    inputs: Vec<NodeId>,
    output_tys: Vec<ElemTy>,
) -> NodeId {
    let op = Op::Theta {
        inputs,
        body,
        output_tys,
    };
    let th = f.push_node(parent, ElemTy::MemToken, op);
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    th
}

fn build_sgemm_const_ir_with_opts(opts: SgemmIrBuildOpts) -> (Function, [NodeId; 4]) {
    let mut f = Function::new(opts.name);
    for (idx, (id, name, access)) in [
        (0u8, "a", BufAccess::ReadOnly),
        (1u8, "b", BufAccess::ReadOnly),
        (2u8, "c", BufAccess::MutNoAlias),
    ]
    .into_iter()
    .enumerate()
    {
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty: ElemTy::F32,
            lanes: 0,
            static_len: opts.static_lens.map(|l| l[idx]),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
    }

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let i0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c_m = f.push_node(r, ElemTy::U64, Op::ConstInt(opts.dims[0]));
    let c_n = f.push_node(r, ElemTy::U64, Op::ConstInt(opts.dims[1]));
    let c_k = f.push_node(r, ElemTy::U64, Op::ConstInt(opts.dims[2]));

    let i_body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ib_mem = f.add_region_arg(i_body, ElemTy::MemToken, None);
    let ib_i = f.add_region_arg(i_body, ElemTy::U64, None);
    let (ib_m, ib_n, ib_k) = if opts.carry_dims {
        (
            f.add_region_arg(i_body, ElemTy::U64, None),
            f.add_region_arg(i_body, ElemTy::U64, None),
            f.add_region_arg(i_body, ElemTy::U64, None),
        )
    } else {
        (c_m, c_n, c_k)
    };
    let ib_j0 = f.push_node(i_body, ElemTy::U64, Op::ConstInt(0));
    let ib_c1 = f.push_node(i_body, ElemTy::U64, Op::ConstInt(1));

    let j_body = f.new_region(i_body, RegionKind::ThetaBody { theta_node: 0 });
    let jb_mem = f.add_region_arg(j_body, ElemTy::MemToken, None);
    let jb_j = f.add_region_arg(j_body, ElemTy::U64, None);
    let (jb_i, jb_n, jb_k) = if opts.carry_dims {
        (
            f.add_region_arg(j_body, ElemTy::U64, None),
            f.add_region_arg(j_body, ElemTy::U64, None),
            f.add_region_arg(j_body, ElemTy::U64, None),
        )
    } else {
        (ib_i, c_n, c_k)
    };
    let jb_k0 = f.push_node(j_body, ElemTy::U64, Op::ConstInt(0));
    let jb_acc0 = f.push_node(j_body, ElemTy::F32, Op::ConstF32(0));
    let jb_c1 = f.push_node(j_body, ElemTy::U64, Op::ConstInt(1));

    let k_body = f.new_region(j_body, RegionKind::ThetaBody { theta_node: 0 });
    let kb_mem = f.add_region_arg(k_body, ElemTy::MemToken, None);
    let kb_kk = f.add_region_arg(k_body, ElemTy::U64, None);
    let kb_acc = f.add_region_arg(k_body, ElemTy::F32, None);
    let (kb_i, kb_j, kb_n, kb_k) = if opts.carry_dims {
        (
            f.add_region_arg(k_body, ElemTy::U64, None),
            f.add_region_arg(k_body, ElemTy::U64, None),
            f.add_region_arg(k_body, ElemTy::U64, None),
            f.add_region_arg(k_body, ElemTy::U64, None),
        )
    } else {
        (ib_i, jb_j, c_n, c_k)
    };
    let kb_c1 = f.push_node(k_body, ElemTy::U64, Op::ConstInt(1));
    let a_row = emit_scaled_row(&mut f, k_body, kb_i, kb_k, opts.modes[0]);
    let a_idx = f.push_node(k_body, ElemTy::U64, Op::Add(a_row, kb_kk));
    let b_row = emit_scaled_row(&mut f, k_body, kb_kk, kb_n, opts.modes[1]);
    let b_idx = f.push_node(
        k_body,
        ElemTy::U64,
        if opts.commute_b_add {
            Op::Add(kb_j, b_row)
        } else {
            Op::Add(b_row, kb_j)
        },
    );
    let a_val = f.push_node(
        k_body,
        ElemTy::F32,
        Op::Load {
            mem: kb_mem,
            buf: 0,
            idx: a_idx,
        },
    );
    let b_val = f.push_node(
        k_body,
        ElemTy::F32,
        Op::Load {
            mem: kb_mem,
            buf: 1,
            idx: b_idx,
        },
    );
    let fma_node = f.push_node(k_body, ElemTy::F32, Op::Fma(a_val, b_val, kb_acc));
    let next_kk = f.push_node(k_body, ElemTy::U64, Op::Add(kb_kk, kb_c1));
    let k_cont = f.push_node(k_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_kk, kb_k));
    let mut k_res = vec![k_cont, kb_mem, next_kk, fma_node];
    let mut k_in = vec![jb_mem, jb_k0, jb_acc0];
    let mut k_tys = vec![ElemTy::MemToken, ElemTy::U64, ElemTy::F32];
    if opts.carry_dims {
        k_res.extend_from_slice(&[kb_i, kb_j, kb_n, kb_k]);
        k_in.extend_from_slice(&[jb_i, jb_j, jb_n, jb_k]);
        k_tys.extend_from_slice(&[ElemTy::U64; 4]);
    }
    f.set_results(k_body, k_res);

    let k_th = push_theta(&mut f, j_body, k_body, k_in, k_tys);
    let k_mem = f.push_node(
        j_body,
        ElemTy::MemToken,
        Op::Project {
            owner: k_th,
            index: 0,
        },
    );
    let k_acc = f.push_node(
        j_body,
        ElemTy::F32,
        Op::Project {
            owner: k_th,
            index: 2,
        },
    );
    let c_row = emit_scaled_row(&mut f, j_body, jb_i, jb_n, opts.modes[2]);
    let c_idx = f.push_node(j_body, ElemTy::U64, Op::Add(c_row, jb_j));
    let c_st = f.push_node(
        j_body,
        ElemTy::MemToken,
        Op::Store {
            mem: k_mem,
            buf: 2,
            idx: c_idx,
            val: k_acc,
        },
    );
    let next_j = f.push_node(j_body, ElemTy::U64, Op::Add(jb_j, jb_c1));
    let j_cont = f.push_node(j_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_j, jb_n));
    let mut j_res = vec![j_cont, c_st, next_j];
    let mut j_in = vec![ib_mem, ib_j0];
    let mut j_tys = vec![ElemTy::MemToken, ElemTy::U64];
    if opts.carry_dims {
        j_res.extend_from_slice(&[jb_i, jb_n, jb_k]);
        j_in.extend_from_slice(&[ib_i, ib_n, ib_k]);
        j_tys.extend_from_slice(&[ElemTy::U64; 3]);
    }
    f.set_results(j_body, j_res);

    let j_th = push_theta(&mut f, i_body, j_body, j_in, j_tys);
    let j_mem = f.push_node(
        i_body,
        ElemTy::MemToken,
        Op::Project {
            owner: j_th,
            index: 0,
        },
    );
    let next_i = f.push_node(i_body, ElemTy::U64, Op::Add(ib_i, ib_c1));
    let i_cont = f.push_node(i_body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, ib_m));
    let mut i_res = vec![i_cont, j_mem, next_i];
    let mut i_in = vec![mem0, i0];
    let mut i_tys = vec![ElemTy::MemToken, ElemTy::U64];
    if opts.carry_dims {
        i_res.extend_from_slice(&[ib_m, ib_n, ib_k]);
        i_in.extend_from_slice(&[c_m, c_n, c_k]);
        i_tys.extend_from_slice(&[ElemTy::U64; 3]);
    }
    f.set_results(i_body, i_res);

    push_theta(&mut f, r, i_body, i_in, i_tys);
    f.set_results(r, Vec::new());
    (f, [a_val, b_val, fma_node, c_st])
}

/// Canonical triple-nested `ElemTy::F32` SGEMM (`C = A * B`) RVSDG builder with
/// `ConstInt` dimensions and static buffer extents.
#[must_use]
pub(crate) fn build_sgemm_f32_const_ir(m: usize, n: usize, k: usize) -> Function {
    build_sgemm_const_ir_with_opts(SgemmIrBuildOpts {
        name: format!("sgemm_f32_{m}x{n}x{k}"),
        dims: [m as i64, n as i64, k as i64],
        static_lens: Some([m * k, k * n, m * n]),
        carry_dims: true,
        modes: [SgemmStrideMode::Mul; 3],
        commute_b_add: false,
    })
    .0
}

#[cfg(test)]
mod tests {
    use super::*;

    type M = SgemmStrideMode;

    fn mk(dims: [i64; 3], modes: [M; 3]) -> (Function, [NodeId; 4]) {
        build_sgemm_const_ir_with_opts(SgemmIrBuildOpts {
            name: "sgemm_const".to_owned(),
            dims,
            static_lens: None,
            carry_dims: false,
            modes,
            commute_b_add: true,
        })
    }

    #[test]
    fn detect_sgemm_handles_all_post_aegraph_stride_forms() {
        let (f_shl, [a_n, b_n, fma_n, c_n]) = mk([64, 64, 64], [M::Shl(6); 3]);
        let s = detect_sgemm(&f_shl).expect("Shl(row, 6) SGEMM must be detected");
        assert_eq!(
            [s.a_load_node, s.b_load_node, s.fma_node, s.c_store_node],
            [a_n, b_n, fma_n, c_n]
        );

        let (f_mix, _) = mk([3, 5, 1], [M::Unit, M::AddShift(2), M::AddShift(2)]);
        assert!(detect_sgemm(&f_mix).is_some());

        let (f_sub, _) = mk([4, 7, 7], [M::SubShift(3), M::Mul, M::SubShift(3)]);
        assert!(detect_sgemm(&f_sub).is_some());
    }
}
