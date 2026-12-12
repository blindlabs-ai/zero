//! Interval-splitting RVSDG builders for `GuardedSafeBailout`.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::{clone_region_into, push_bailout_body};

#[derive(Clone, Copy)]
pub(super) struct DivSplitSpec {
    pub den_root: NodeId,
    pub num_root: Option<NodeId>,
    pub ty: ElemTy,
}

#[derive(Clone, Copy)]
pub(super) struct OvfSplitSpec {
    pub a_root: NodeId,
    pub b_root: NodeId,
    pub ty: ElemTy,
    pub is_sub: bool,
}

#[derive(Clone, Copy)]
pub(super) struct MulSplitSpec {
    pub a_root: NodeId,
    pub b_root: NodeId,
    pub ty: ElemTy,
    pub bound: i64,
}

pub(super) struct SplitEnv<'a> {
    pub src: &'a Function,
    pub src_root: RegionId,
    pub mem_id: NodeId,
    pub body_map: BTreeMap<NodeId, NodeId>,
    pub root_to_cur: BTreeMap<NodeId, NodeId>,
}

impl<'a> SplitEnv<'a> {
    pub(super) fn step(&self, cur_to_br: &BTreeMap<NodeId, NodeId>) -> Self {
        Self {
            src: self.src,
            src_root: self.src_root,
            mem_id: cur_to_br.get(&self.mem_id).copied().unwrap_or(self.mem_id),
            body_map: compose_node_map(&self.body_map, cur_to_br),
            root_to_cur: compose_node_map(&self.root_to_cur, cur_to_br),
        }
    }
}

fn c_int(dst: &mut Function, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
    dst.push_node(r, ty, Op::ConstInt(v))
}

fn cmp(dst: &mut Function, r: RegionId, k: CmpKind, a: NodeId, b: NodeId) -> NodeId {
    dst.push_node(r, ElemTy::Bool, Op::Cmp(k, a, b))
}

fn and(dst: &mut Function, r: RegionId, a: NodeId, b: NodeId) -> NodeId {
    dst.push_node(r, ElemTy::Bool, Op::BitAnd(a, b))
}

fn in_signed_box(
    dst: &mut Function,
    r: RegionId,
    (a, b): (NodeId, NodeId),
    ty: ElemTy,
    (lo, hi): (i64, i64),
) -> NodeId {
    let (lc, hc) = (c_int(dst, r, ty, lo), c_int(dst, r, ty, hi));
    let (al, ah) = (
        cmp(dst, r, CmpKind::Ge, a, lc),
        cmp(dst, r, CmpKind::Le, a, hc),
    );
    let (bl, bh) = (
        cmp(dst, r, CmpKind::Ge, b, lc),
        cmp(dst, r, CmpKind::Le, b, hc),
    );
    let (am, bm) = (and(dst, r, al, ah), and(dst, r, bl, bh));
    and(dst, r, am, bm)
}

fn bail_arm(
    dst: &mut Function,
    br: RegionId,
    env: &SplitEnv<'_>,
    m: &BTreeMap<NodeId, NodeId>,
) -> Result<(), ()> {
    let e = env.step(m);
    push_bailout_body(dst, br, e.mem_id, &e.src.return_tys);
    Ok(())
}

const MAX_INTERVAL_SPLITS: usize = 3;
const MAX_POST_SPLIT_NODES: usize = 4096;

pub(super) fn emit_interval_split_body(
    dst: &mut Function,
    reg: RegionId,
    env: SplitEnv<'_>,
    div_splits: &[DivSplitSpec],
    ovf_splits: &[OvfSplitSpec],
    mul_splits: &[MulSplitSpec],
) -> Result<(), ()> {
    if div_splits.len() + ovf_splits.len() + mul_splits.len() > MAX_INTERVAL_SPLITS
        || dst.nodes.len().saturating_add(env.src.nodes.len()) > MAX_POST_SPLIT_NODES
    {
        return Err(());
    }
    if let Some((&f, rest)) = div_splits.split_first() {
        let den = *env.root_to_cur.get(&f.den_root).ok_or(())?;
        let z = c_int(dst, reg, f.ty, 0);
        let gt0 = cmp(dst, reg, CmpKind::Gt, den, z);
        return emit_binary_gamma_wrap(
            reg,
            dst,
            gt0,
            &env.root_to_cur,
            &env.src.return_tys,
            |dst, br, m| {
                emit_interval_split_body(dst, br, env.step(&m), rest, ovf_splits, mul_splits)
            },
            |dst, br, m| {
                let e1 = env.step(&m);
                let z1 = c_int(dst, br, f.ty, 0);
                let den1 = *e1.root_to_cur.get(&f.den_root).ok_or(())?;
                let lt0 = cmp(dst, br, CmpKind::Lt, den1, z1);
                emit_binary_gamma_wrap(
                    br,
                    dst,
                    lt0,
                    &e1.root_to_cur,
                    &e1.src.return_tys,
                    |dst, br2, m2| {
                        let e2 = e1.step(&m2);
                        let Some(num_root) = f.num_root else {
                            return emit_interval_split_body(
                                dst, br2, e2, rest, ovf_splits, mul_splits,
                            );
                        };
                        let n1 = c_int(dst, br2, f.ty, -1);
                        let den2 = *e2.root_to_cur.get(&f.den_root).ok_or(())?;
                        let lt_n1 = cmp(dst, br2, CmpKind::Lt, den2, n1);
                        emit_binary_gamma_wrap(
                            br2,
                            dst,
                            lt_n1,
                            &e2.root_to_cur,
                            &e2.src.return_tys,
                            |dst, br3, m3| {
                                emit_interval_split_body(
                                    dst,
                                    br3,
                                    e2.step(&m3),
                                    rest,
                                    ovf_splits,
                                    mul_splits,
                                )
                            },
                            |dst, br3, m3| {
                                let e3 = e2.step(&m3);
                                let min_v =
                                    i64::try_from(f.ty.natural_domain().lo).map_err(|_| ())?;
                                let cm = c_int(dst, br3, f.ty, min_v);
                                let num3 = *e3.root_to_cur.get(&num_root).ok_or(())?;
                                let gt_m = cmp(dst, br3, CmpKind::Gt, num3, cm);
                                emit_binary_gamma_wrap(
                                    br3,
                                    dst,
                                    gt_m,
                                    &e3.root_to_cur,
                                    &e3.src.return_tys,
                                    |dst, br4, m4| {
                                        emit_interval_split_body(
                                            dst,
                                            br4,
                                            e3.step(&m4),
                                            rest,
                                            ovf_splits,
                                            mul_splits,
                                        )
                                    },
                                    |dst, br4, m4| bail_arm(dst, br4, &e3, &m4),
                                )
                            },
                        )
                    },
                    |dst, br2, m2| bail_arm(dst, br2, &e1, &m2),
                )
            },
        );
    }
    if let Some((&f, rest)) = ovf_splits.split_first() {
        let (a, b) = (
            *env.root_to_cur.get(&f.a_root).ok_or(())?,
            *env.root_to_cur.get(&f.b_root).ok_or(())?,
        );
        let z = c_int(dst, reg, f.ty, 0);
        let (c1, c2) = (
            cmp(dst, reg, CmpKind::Ge, a, z),
            cmp(
                dst,
                reg,
                if f.is_sub { CmpKind::Ge } else { CmpKind::Lt },
                b,
                z,
            ),
        );
        let q1 = and(dst, reg, c1, c2);
        return emit_binary_gamma_wrap(
            reg,
            dst,
            q1,
            &env.root_to_cur,
            &env.src.return_tys,
            |dst, br, m| emit_interval_split_body(dst, br, env.step(&m), &[], rest, mul_splits),
            |dst, br, m| {
                let e1 = env.step(&m);
                let z1 = c_int(dst, br, f.ty, 0);
                let (a1, b1) = (
                    *e1.root_to_cur.get(&f.a_root).ok_or(())?,
                    *e1.root_to_cur.get(&f.b_root).ok_or(())?,
                );
                let (c1, c2) = (
                    cmp(dst, br, CmpKind::Lt, a1, z1),
                    cmp(
                        dst,
                        br,
                        if f.is_sub { CmpKind::Lt } else { CmpKind::Ge },
                        b1,
                        z1,
                    ),
                );
                let q2 = and(dst, br, c1, c2);
                emit_binary_gamma_wrap(
                    br,
                    dst,
                    q2,
                    &e1.root_to_cur,
                    &e1.src.return_tys,
                    |dst, br2, m2| {
                        emit_interval_split_body(dst, br2, e1.step(&m2), &[], rest, mul_splits)
                    },
                    |dst, br2, m2| {
                        let e2 = e1.step(&m2);
                        let nat = f.ty.natural_domain();
                        let (a2, b2) = (
                            *e2.root_to_cur.get(&f.a_root).ok_or(())?,
                            *e2.root_to_cur.get(&f.b_root).ok_or(())?,
                        );
                        let mid = in_signed_box(
                            dst,
                            br2,
                            (a2, b2),
                            f.ty,
                            ((nat.lo / 2) as i64, (nat.hi / 2) as i64),
                        );
                        emit_binary_gamma_wrap(
                            br2,
                            dst,
                            mid,
                            &e2.root_to_cur,
                            &e2.src.return_tys,
                            |dst, br3, m3| {
                                emit_interval_split_body(
                                    dst,
                                    br3,
                                    e2.step(&m3),
                                    &[],
                                    rest,
                                    mul_splits,
                                )
                            },
                            |dst, br3, m3| bail_arm(dst, br3, &e2, &m3),
                        )
                    },
                )
            },
        );
    }
    if let Some((&f, rest)) = mul_splits.split_first() {
        let a = *env.root_to_cur.get(&f.a_root).ok_or(())?;
        let z = c_int(dst, reg, f.ty, 0);
        let a0 = cmp(dst, reg, CmpKind::Eq, a, z);
        return emit_binary_gamma_wrap(
            reg,
            dst,
            a0,
            &env.root_to_cur,
            &env.src.return_tys,
            |dst, br, m| emit_interval_split_body(dst, br, env.step(&m), &[], &[], rest),
            |dst, br, m| {
                let e1 = env.step(&m);
                let z1 = c_int(dst, br, f.ty, 0);
                let b1 = *e1.root_to_cur.get(&f.b_root).ok_or(())?;
                let b0 = cmp(dst, br, CmpKind::Eq, b1, z1);
                emit_binary_gamma_wrap(
                    br,
                    dst,
                    b0,
                    &e1.root_to_cur,
                    &e1.src.return_tys,
                    |dst, br2, m2| emit_interval_split_body(dst, br2, e1.step(&m2), &[], &[], rest),
                    |dst, br2, m2| {
                        let e2 = e1.step(&m2);
                        let (a2, b2) = (
                            *e2.root_to_cur.get(&f.a_root).ok_or(())?,
                            *e2.root_to_cur.get(&f.b_root).ok_or(())?,
                        );
                        let cond = if f.ty.is_unsigned() {
                            let hc = c_int(dst, br2, f.ty, f.bound);
                            let (al, bl) = (
                                cmp(dst, br2, CmpKind::Ule, a2, hc),
                                cmp(dst, br2, CmpKind::Ule, b2, hc),
                            );
                            and(dst, br2, al, bl)
                        } else {
                            in_signed_box(dst, br2, (a2, b2), f.ty, (-f.bound, f.bound))
                        };
                        emit_binary_gamma_wrap(
                            br2,
                            dst,
                            cond,
                            &e2.root_to_cur,
                            &e2.src.return_tys,
                            |dst, br3, m3| {
                                emit_interval_split_body(dst, br3, e2.step(&m3), &[], &[], rest)
                            },
                            |dst, br3, m3| bail_arm(dst, br3, &e2, &m3),
                        )
                    },
                )
            },
        );
    }
    clone_region_into(env.src, env.src_root, dst, reg, &env.body_map);
    Ok(())
}

pub(super) fn compose_node_map(
    src_map: &BTreeMap<NodeId, NodeId>,
    cur_to_br: &BTreeMap<NodeId, NodeId>,
) -> BTreeMap<NodeId, NodeId> {
    src_map
        .iter()
        .map(|(&k, &v)| (k, cur_to_br.get(&v).copied().unwrap_or(v)))
        .collect()
}

pub(super) fn mk_gamma_br(
    dst: &mut Function,
    parent: RegionId,
    branch_idx: usize,
    inputs: &[NodeId],
) -> (RegionId, BTreeMap<NodeId, NodeId>) {
    let br = dst.new_region(
        parent,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx,
        },
    );
    let map = inputs
        .iter()
        .map(|&i| (i, dst.add_region_arg(br, dst.nodes[i].ty, None)))
        .collect();
    (br, map)
}

pub(super) fn emit_binary_gamma_wrap<FTrue, FFalse>(
    parent: RegionId,
    dst: &mut Function,
    pred: NodeId,
    root_to_cur: &BTreeMap<NodeId, NodeId>,
    return_tys: &[ElemTy],
    on_true: FTrue,
    on_false: FFalse,
) -> Result<(), ()>
where
    FTrue: FnOnce(&mut Function, RegionId, BTreeMap<NodeId, NodeId>) -> Result<(), ()>,
    FFalse: FnOnce(&mut Function, RegionId, BTreeMap<NodeId, NodeId>) -> Result<(), ()>,
{
    let mut inputs: Vec<NodeId> = root_to_cur.values().copied().collect();
    inputs.sort_unstable();
    inputs.dedup();
    let (br_f, f_map) = mk_gamma_br(dst, parent, 0, &inputs);
    on_false(dst, br_f, f_map)?;
    let (br_t, t_map) = mk_gamma_br(dst, parent, 1, &inputs);
    on_true(dst, br_t, t_map)?;
    let gamma = dst.push_node(
        parent,
        return_tys.first().copied().unwrap_or(ElemTy::I64),
        Op::Gamma {
            pred,
            inputs,
            branches: vec![br_f, br_t],
            output_tys: return_tys.to_vec(),
        },
    );
    let results = return_tys
        .iter()
        .enumerate()
        .map(|(index, &ty)| {
            dst.push_node(
                parent,
                ty,
                Op::Project {
                    owner: gamma,
                    index,
                },
            )
        })
        .collect();
    dst.set_results(parent, results);
    Ok(())
}
