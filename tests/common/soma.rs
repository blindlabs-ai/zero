#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use zero::ir::CmpKind::Ult;
use zero::ir::ElemTy::{Bool, MemToken, Ptr, U8, U64};
use zero::ir::{
    BufAccess, BufDecl, ElemTy, Function, NodeId, Op, ReducedState, RegionId, RegionInvariant,
    RegionKind, SafetyWitness, ValueDomain,
};

pub fn ci(f: &mut Function, reg: RegionId, ty: ElemTy, val: i64) -> NodeId {
    f.push_node(reg, ty, Op::ConstInt(val))
}

pub fn pn(f: &mut Function, reg: RegionId, ty: ElemTy, op: Op) -> NodeId {
    f.push_node(reg, ty, op)
}

pub fn add_u8_buf(
    f: &mut Function,
    name: &str,
    access: BufAccess,
    static_len: Option<usize>,
) -> u8 {
    let id = f.bufs.len() as u8;
    f.add_buf(BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty: U8,
        lanes: 0,
        static_len,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: u16::from(id),
    });
    let _ = f.add_param(name, Ptr, ValueDomain::top());
    f.params.last_mut().expect("param").buf = Some(id);
    id
}

pub fn new_theta(f: &mut Function, p: RegionId, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
    let tb = f.new_region(p, RegionKind::ThetaBody { theta_node: 0 });
    let args = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    (tb, args)
}

pub fn wire_theta(
    f: &mut Function,
    p: RegionId,
    inputs: Vec<NodeId>,
    body: RegionId,
    out_tys: &[ElemTy],
) -> Vec<NodeId> {
    let th = pn(
        f,
        p,
        out_tys[0],
        Op::Theta {
            inputs,
            body,
            output_tys: out_tys.to_vec(),
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    (0..out_tys.len())
        .map(|i| {
            pn(
                f,
                p,
                out_tys[i],
                Op::Project {
                    owner: th,
                    index: i,
                },
            )
        })
        .collect()
}

pub fn new_br(
    f: &mut Function,
    p: RegionId,
    idx: usize,
    tys: &[ElemTy],
) -> (RegionId, Vec<NodeId>) {
    let br = f.new_region(
        p,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: idx,
        },
    );
    let args = tys.iter().map(|&t| f.add_region_arg(br, t, None)).collect();
    (br, args)
}

pub fn wire_gamma(
    f: &mut Function,
    p: RegionId,
    pred: NodeId,
    inputs: Vec<NodeId>,
    branches: Vec<RegionId>,
    out_tys: &[ElemTy],
) -> Vec<NodeId> {
    let g = pn(
        f,
        p,
        out_tys[0],
        Op::Gamma {
            pred,
            inputs,
            branches: branches.clone(),
            output_tys: out_tys.to_vec(),
        },
    );
    for (idx, br) in branches.into_iter().enumerate() {
        f.regions[br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx: idx,
        };
    }
    (0..out_tys.len())
        .map(|i| pn(f, p, out_tys[i], Op::Project { owner: g, index: i }))
        .collect()
}

pub fn bc_load(
    f: &mut Function,
    reg: RegionId,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
    len: NodeId,
) -> NodeId {
    let bc = pn(f, reg, U64, Op::BoundsCheck { idx, len });
    pn(f, reg, U8, Op::Load { mem, buf, idx: bc })
}

pub fn emit_guarded_load_step(
    f: &mut Function,
    reg: RegionId,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
    bound: NodeId,
) -> (NodeId, NodeId, NodeId, NodeId) {
    let pred = pn(f, reg, Bool, Op::Cmp(Ult, idx, bound));
    let tys = [MemToken, U64, U64];
    let (b0, b0a) = new_br(f, reg, 0, &tys);
    let z = ci(f, b0, U8, 0);
    f.set_results(b0, vec![z, b0a[0]]);
    let (b1, b1a) = new_br(f, reg, 1, &tys);
    let ld = bc_load(f, b1, b1a[0], buf, b1a[1], b1a[2]);
    f.set_results(b1, vec![ld, b1a[0]]);
    let proj = wire_gamma(
        f,
        reg,
        pred,
        vec![mem, idx, bound],
        vec![b0, b1],
        &[U8, MemToken],
    );
    let c1 = ci(f, reg, U64, 1);
    let inc = pn(f, reg, U64, Op::Add(idx, c1));
    let next_i = pn(
        f,
        reg,
        U64,
        Op::Select {
            cond: pred,
            t_val: inc,
            f_val: idx,
        },
    );
    (pred, proj[0], proj[1], next_i)
}

pub fn emit_post_cold_host_gamma(
    f: &mut Function,
    parent: RegionId,
    pred: NodeId,
    mem: NodeId,
    op_tag: u16,
) -> (NodeId, NodeId) {
    let (p0, p0a) = new_br(f, parent, 0, &[MemToken]);
    let ph = pn(
        f,
        p0,
        MemToken,
        Op::HostEffect {
            mem: p0a[0],
            op_tag,
            args: vec![],
        },
    );
    let r0 = ci(f, p0, Bool, 0);
    f.set_results(p0, vec![r0, ph]);
    let (p1, p1a) = new_br(f, parent, 1, &[MemToken]);
    let r1 = ci(f, p1, Bool, 1);
    f.set_results(p1, vec![r1, p1a[0]]);
    let out = wire_gamma(f, parent, pred, vec![mem], vec![p0, p1], &[Bool, MemToken]);
    (out[0], out[1])
}

pub fn set_bounds(st: &mut ReducedState, nid: NodeId, lo: i128, hi: i128) {
    st.values.insert(nid, ValueDomain::range(lo, hi));
    let _ = st.dbm.add_lower(nid, lo);
    let _ = st.dbm.add_upper(nid, hi);
}

pub fn build_soma5_sw(f: &Function) -> SafetyWitness {
    let i64_max = i128::from(i64::MAX);
    let mut regions = BTreeMap::new();
    for reg in &f.regions {
        let mut entry = ReducedState::top();
        let exit = ReducedState::top();
        let mut loop_inv = None;
        if let RegionKind::GammaBranch { branch_idx: 1, .. } = reg.kind {
            for &nid in &reg.nodes {
                if let Op::BoundsCheck { idx, len } = f.nodes[nid].op {
                    let hi = match f.nodes[len].op {
                        Op::ConstInt(c) if c > 0 => i128::from(c) - 1,
                        _ => i64_max - 1,
                    };
                    set_bounds(&mut entry, idx, 0, hi);
                    let _ = entry.dbm.add_constraint(idx, len, -1);
                }
            }
            assert!(entry.dbm.close());
        }
        if let RegionKind::ThetaBody { .. } = reg.kind {
            let mut inv = entry.clone();
            for &nid in &reg.nodes {
                if let Op::BoundsCheck { idx, len } = f.nodes[nid].op {
                    let hi = match f.nodes[len].op {
                        Op::ConstInt(c) if c > 0 => i128::from(c) - 1,
                        _ => i64_max,
                    };
                    set_bounds(&mut inv, idx, 0, hi);
                    if !matches!(f.nodes[len].op, Op::ConstInt(_)) {
                        set_bounds(&mut inv, len, 1, i64_max);
                    }
                    let _ = inv.dbm.add_constraint(idx, len, -1);
                }
            }
            assert!(inv.dbm.close());
            for v in inv.dbm.tracked_vars().to_vec() {
                inv.reduce_node(v);
            }
            entry = inv.clone();
            loop_inv = Some(inv);
        }
        regions.insert(
            reg.id,
            RegionInvariant {
                region: reg.id,
                entry_state: entry,
                exit_state: exit,
                loop_invariant: loop_inv,
            },
        );
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: Vec::new(),
    }
}
