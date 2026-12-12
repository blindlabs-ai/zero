//! Root-region pure expression & Gamma diamond materialization for `GuardedSafeBailout`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, ValueDomain};
use crate::opt::ir_util::remap_op_ids;

use super::collect::{resolve_gamma_passthrough, static_dom};

pub(super) struct RootMatCtx<'a> {
    pub src: &'a Function,
    pub dst: &'a mut Function,
    pub root: RegionId,
    pub expr_map: BTreeMap<NodeId, NodeId>,
    pub slice_lens: BTreeMap<u8, NodeId>,
    pub unrefined_doms: BTreeMap<NodeId, ValueDomain>,
}

impl<'a> RootMatCtx<'a> {
    pub(super) fn slice_len_node(&mut self, buf: u8) -> NodeId {
        if let Some(&id) = self.slice_lens.get(&buf) {
            return id;
        }
        let ty = self
            .src
            .nodes
            .iter()
            .find_map(|n| matches!(n.op, Op::SliceLen(b) if b == buf).then_some(n.ty))
            .unwrap_or(ElemTy::I64);
        let id = self.dst.push_node(self.root, ty, Op::SliceLen(buf));
        self.slice_lens.insert(buf, id);
        id
    }

    pub(super) fn materialize(&mut self, src_nid: NodeId) -> Result<NodeId, ()> {
        self.materialize_in(self.root, src_nid, &mut BTreeMap::new())
    }

    fn unrefined_dom(&self, nid: NodeId) -> ValueDomain {
        static_dom(self.src, &self.unrefined_doms, nid)
    }

    fn materialize_in(
        &mut self,
        target_reg: RegionId,
        src_nid: NodeId,
        local_map: &mut BTreeMap<NodeId, NodeId>,
    ) -> Result<NodeId, ()> {
        let canon = resolve_gamma_passthrough(self.src, src_nid).ok_or(())?;
        if target_reg == self.root
            && let Some(&mapped) = self.expr_map.get(&canon)
        {
            return Ok(mapped);
        }
        if let Some(&mapped) = local_map.get(&canon) {
            return Ok(mapped);
        }
        let node = &self.src.nodes[canon];
        let out_id = match &node.op {
            Op::SliceLen(buf) if target_reg == self.root => self.slice_len_node(*buf),
            Op::SliceLen(buf) => self.dst.push_node(target_reg, node.ty, Op::SliceLen(*buf)),
            Op::ConstInt(c) => self.dst.push_node(target_reg, node.ty, Op::ConstInt(*c)),
            Op::Project { owner, index } => {
                self.materialize_gamma_project(target_reg, *owner, *index, node.ty, local_map)?
            }
            Op::Shl(a, b) | Op::Shr(a, b) | Op::Ushr(a, b) => {
                let (ma, mb) = (
                    self.materialize_in(target_reg, *a, local_map)?,
                    self.materialize_in(target_reg, *b, local_map)?,
                );
                let (w, db) = (node.ty.bits().max(1), self.unrefined_dom(*b));
                if target_reg == self.root && db.lo >= 0 && db.hi < i128::from(w) {
                    let mut op = node.op.clone();
                    let _ = remap_op_ids(&mut op, |id| if id == *a { ma } else { mb });
                    self.dst.push_node(target_reg, node.ty, op)
                } else {
                    self.emit_guarded_shift(target_reg, &node.op, node.ty, (ma, mb), w)
                }
            }
            Op::Div(a, b) | Op::Rem(a, b) => {
                let (ma, mb) = (
                    self.materialize_in(target_reg, *a, local_map)?,
                    self.materialize_in(target_reg, *b, local_map)?,
                );
                let (da, db) = (self.unrefined_dom(*a), self.unrefined_dom(*b));
                let signed_risk = node.ty.is_signed()
                    && da.contains(node.ty.natural_domain().lo)
                    && db.contains(-1);
                if target_reg == self.root && !db.contains(0) && !signed_risk {
                    let mut op = node.op.clone();
                    let _ = remap_op_ids(&mut op, |id| if id == *a { ma } else { mb });
                    self.dst.push_node(target_reg, node.ty, op)
                } else {
                    self.emit_guarded_div_rem(
                        target_reg,
                        matches!(node.op, Op::Rem(..)),
                        node.ty,
                        (ma, mb),
                    )
                }
            }
            _ => {
                let mut ops = Vec::new();
                node.op.operands(&mut ops);
                let mut op_map = BTreeMap::new();
                for op_id in ops {
                    let m = self.materialize_in(target_reg, op_id, local_map)?;
                    op_map.insert(op_id, m);
                }
                let mut new_op = node.op.clone();
                let _ = remap_op_ids(&mut new_op, |id| op_map[&id]);
                let nid = self.dst.push_node(target_reg, node.ty, new_op);
                self.dst.nodes[nid].domain_hint = node.domain_hint;
                nid
            }
        };
        let dst_map = if target_reg == self.root {
            &mut self.expr_map
        } else {
            local_map
        };
        dst_map.insert(canon, out_id);
        dst_map.insert(src_nid, out_id);
        Ok(out_id)
    }

    fn materialize_gamma_project(
        &mut self,
        target_reg: RegionId,
        owner: NodeId,
        index: usize,
        proj_ty: ElemTy,
        local_map: &mut BTreeMap<NodeId, NodeId>,
    ) -> Result<NodeId, ()> {
        let Op::Gamma { pred, branches, .. } = &self.src.nodes.get(owner).ok_or(())?.op else {
            return Err(());
        };
        let pred_out = self.materialize_in(target_reg, *pred, local_map)?;
        let (mut ext_srcs, mut visiting) = (BTreeSet::new(), BTreeSet::new());
        for &br_id in branches {
            let res_id = self
                .src
                .regions
                .get(br_id)
                .and_then(|r| r.results.get(index).copied())
                .ok_or(())?;
            collect_branch_externals(self.src, br_id, res_id, &mut visiting, &mut ext_srcs)?;
        }
        let (mut gamma_inputs, mut src_to_slot) = (Vec::new(), BTreeMap::new());
        for src_ext in ext_srcs {
            let mapped = self.materialize_in(target_reg, src_ext, local_map)?;
            let slot = gamma_inputs
                .iter()
                .position(|&x| x == mapped)
                .unwrap_or_else(|| {
                    gamma_inputs.push(mapped);
                    gamma_inputs.len() - 1
                });
            src_to_slot.insert(src_ext, slot);
        }
        let mut dst_branches = Vec::with_capacity(branches.len());
        for (branch_idx, &br_id) in branches.iter().enumerate() {
            let dst_br = self.dst.new_region(
                target_reg,
                RegionKind::GammaBranch {
                    gamma_node: 0,
                    branch_idx,
                },
            );
            let br_args: Vec<NodeId> = gamma_inputs
                .iter()
                .map(|&i| self.dst.add_region_arg(dst_br, self.dst.nodes[i].ty, None))
                .collect();
            let mut br_map: BTreeMap<NodeId, NodeId> = src_to_slot
                .iter()
                .map(|(&s, &slot)| (s, br_args[slot]))
                .collect();
            let br_res =
                self.materialize_in(dst_br, self.src.regions[br_id].results[index], &mut br_map)?;
            self.dst.set_results(dst_br, vec![br_res]);
            dst_branches.push(dst_br);
        }
        let g = self.dst.push_node(
            target_reg,
            proj_ty,
            Op::Gamma {
                pred: pred_out,
                inputs: gamma_inputs,
                branches: dst_branches,
                output_tys: vec![proj_ty],
            },
        );
        Ok(self
            .dst
            .push_node(target_reg, proj_ty, Op::Project { owner: g, index: 0 }))
    }

    fn bin_gamma1(
        &mut self,
        reg: RegionId,
        pred: NodeId,
        (lhs, rhs): (NodeId, NodeId),
        ty: ElemTy,
        f0: impl FnOnce(&mut Self, RegionId, NodeId, NodeId) -> NodeId,
        f1: impl FnOnce(&mut Self, RegionId, NodeId, NodeId) -> NodeId,
    ) -> NodeId {
        let (tl, tr) = (self.dst.nodes[lhs].ty, self.dst.nodes[rhs].ty);
        let br0 = self.dst.new_region(
            reg,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let (a0, b0) = (
            self.dst.add_region_arg(br0, tl, None),
            self.dst.add_region_arg(br0, tr, None),
        );
        let r0 = f0(self, br0, a0, b0);
        self.dst.set_results(br0, vec![r0]);
        let br1 = self.dst.new_region(
            reg,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let (a1, b1) = (
            self.dst.add_region_arg(br1, tl, None),
            self.dst.add_region_arg(br1, tr, None),
        );
        let r1 = f1(self, br1, a1, b1);
        self.dst.set_results(br1, vec![r1]);
        let g = self.dst.push_node(
            reg,
            ty,
            Op::Gamma {
                pred,
                inputs: vec![lhs, rhs],
                branches: vec![br0, br1],
                output_tys: vec![ty],
            },
        );
        self.dst
            .push_node(reg, ty, Op::Project { owner: g, index: 0 })
    }

    fn emit_guarded_shift(
        &mut self,
        reg: RegionId,
        op: &Op,
        ty: ElemTy,
        (lhs, rhs): (NodeId, NodeId),
        width: u8,
    ) -> NodeId {
        let rhs_ty = self.dst.nodes[rhs].ty;
        let cw = self
            .dst
            .push_node(reg, rhs_ty, Op::ConstInt(i64::from(width)));
        let pred = if rhs_ty.is_unsigned() {
            self.dst
                .push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ult, rhs, cw))
        } else {
            let c0 = self.dst.push_node(reg, rhs_ty, Op::ConstInt(0));
            let ge0 = self
                .dst
                .push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Ge, rhs, c0));
            let lt_w = self
                .dst
                .push_node(reg, ElemTy::Bool, Op::Cmp(CmpKind::Lt, rhs, cw));
            self.dst.push_node(reg, ElemTy::Bool, Op::BitAnd(ge0, lt_w))
        };
        let kind = match op {
            Op::Shl(..) => 0u8,
            Op::Shr(..) => 1,
            _ => 2,
        };
        self.bin_gamma1(
            reg,
            pred,
            (lhs, rhs),
            ty,
            |s, r, _, _| s.dst.push_node(r, ty, Op::ConstInt(0)),
            |s, r, a, b| {
                let op = match kind {
                    0 => Op::Shl(a, b),
                    1 => Op::Shr(a, b),
                    _ => Op::Ushr(a, b),
                };
                s.dst.push_node(r, ty, op)
            },
        )
    }

    fn emit_guarded_div_rem(
        &mut self,
        reg: RegionId,
        is_rem: bool,
        ty: ElemTy,
        (lhs, rhs): (NodeId, NodeId),
    ) -> NodeId {
        let make_op = |a, b| if is_rem { Op::Rem(a, b) } else { Op::Div(a, b) };
        let z = self.dst.push_node(reg, ty, Op::ConstInt(0));
        let gt0 = self.dst.push_node(
            reg,
            ElemTy::Bool,
            Op::Cmp(
                if ty.is_unsigned() {
                    CmpKind::Ugt
                } else {
                    CmpKind::Gt
                },
                rhs,
                z,
            ),
        );
        self.bin_gamma1(
            reg,
            gt0,
            (lhs, rhs),
            ty,
            |s, br_f, fl, fr| {
                if ty.is_unsigned() {
                    return s.dst.push_node(br_f, ty, Op::ConstInt(0));
                }
                let zf = s.dst.push_node(br_f, ty, Op::ConstInt(0));
                let lt0 = s
                    .dst
                    .push_node(br_f, ElemTy::Bool, Op::Cmp(CmpKind::Lt, fr, zf));
                s.bin_gamma1(
                    br_f,
                    lt0,
                    (fl, fr),
                    ty,
                    |s, r, _, _| s.dst.push_node(r, ty, Op::ConstInt(0)),
                    |s, br_lt, la, lb| {
                        let cn1 = s.dst.push_node(br_lt, ty, Op::ConstInt(-1));
                        let lt_n1 =
                            s.dst
                                .push_node(br_lt, ElemTy::Bool, Op::Cmp(CmpKind::Lt, lb, cn1));
                        s.bin_gamma1(
                            br_lt,
                            lt_n1,
                            (la, lb),
                            ty,
                            |s, br_e, ea, eb| {
                                let cm = s.dst.push_node(
                                    br_e,
                                    ty,
                                    Op::ConstInt(ty.natural_domain().lo as i64),
                                );
                                let gt_m = s.dst.push_node(
                                    br_e,
                                    ElemTy::Bool,
                                    Op::Cmp(CmpKind::Gt, ea, cm),
                                );
                                s.bin_gamma1(
                                    br_e,
                                    gt_m,
                                    (ea, eb),
                                    ty,
                                    |s, r, _, _| s.dst.push_node(r, ty, Op::ConstInt(0)),
                                    |s, r, a, b| s.dst.push_node(r, ty, make_op(a, b)),
                                )
                            },
                            |s, r, a, b| s.dst.push_node(r, ty, make_op(a, b)),
                        )
                    },
                )
            },
            |s, r, a, b| s.dst.push_node(r, ty, make_op(a, b)),
        )
    }

    pub(super) fn push_cmp(&mut self, kind: CmpKind, lhs: NodeId, rhs: NodeId) -> NodeId {
        self.dst
            .push_node(self.root, ElemTy::Bool, Op::Cmp(kind, lhs, rhs))
    }

    pub(super) fn push_const(&mut self, ty: ElemTy, val: i64) -> NodeId {
        self.dst.push_node(self.root, ty, Op::ConstInt(val))
    }

    pub(super) fn push_and(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.dst
            .push_node(self.root, ElemTy::Bool, Op::BitAnd(a, b))
    }

    pub(super) fn push_or(&mut self, a: NodeId, b: NodeId) -> NodeId {
        self.dst.push_node(self.root, ElemTy::Bool, Op::BitOr(a, b))
    }
}

fn in_subtree(func: &Function, mut reg: RegionId, root_br: RegionId) -> bool {
    loop {
        if reg == root_br {
            return true;
        }
        let Some(parent) = func.regions.get(reg).and_then(|r| r.parent) else {
            return false;
        };
        reg = parent;
    }
}

fn collect_branch_externals(
    func: &Function,
    root_br: RegionId,
    nid: NodeId,
    visiting: &mut BTreeSet<NodeId>,
    ext: &mut BTreeSet<NodeId>,
) -> Result<(), ()> {
    let canon = resolve_gamma_passthrough(func, nid).ok_or(())?;
    let node = func.nodes.get(canon).ok_or(())?;
    if !in_subtree(func, node.region, root_br) {
        ext.insert(canon);
        return Ok(());
    }
    if !visiting.insert(canon) {
        return Err(());
    }
    match &node.op {
        Op::Project { owner, index } => {
            let Op::Gamma { pred, branches, .. } = &func.nodes.get(*owner).ok_or(())?.op else {
                return Err(());
            };
            collect_branch_externals(func, root_br, *pred, visiting, ext)?;
            for &b in branches {
                let r = func
                    .regions
                    .get(b)
                    .and_then(|reg| reg.results.get(*index).copied())
                    .ok_or(())?;
                collect_branch_externals(func, root_br, r, visiting, ext)?;
            }
        }
        _ => {
            let mut ops = Vec::new();
            node.op.operands(&mut ops);
            for op_id in ops {
                collect_branch_externals(func, root_br, op_id, visiting, ext)?;
            }
        }
    }
    visiting.remove(&canon);
    Ok(())
}
