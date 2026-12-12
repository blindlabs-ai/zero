//! General RVSDG `0D -> 1D` batch-lifting transformation (`batch_lift_0d_to_1d`).
//!
//! Transforms any fixed-stride buffered 0D kernel or pure scalar/tuple-returning
//! 0D kernel into a verified dynamic-slice 1D batch loop (`Op::Theta` guarded by
//! `Op::Gamma`) using Cousot/Mine linear induction-variable strength reduction
//! (`off = 0`, `off' = off + stride`) so `PackedDbm` discharges every buffer access
//! in O(1) without nonlinear index multiplications.

use std::collections::BTreeMap;

use crate::ir::{
    BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind,
    ValueDomain,
};

struct LiftGroup {
    stride: usize,
    bufs: Vec<u8>,
}

struct BodyLiftCtx<'a> {
    old_func: &'a Function,
    new_func: &'a mut Function,
    buf_stride: &'a BTreeMap<u8, usize>,
    buf_group: &'a BTreeMap<u8, usize>,
    node_map: BTreeMap<NodeId, NodeId>,
    off_nodes: Vec<NodeId>,
    last_off: Vec<Option<(i64, NodeId)>>,
    cur_mem: NodeId,
}

/// Lifts a fixed-stride buffered or pure scalar/tuple 0D RVSDG `Function` into
/// a dynamic-slice 1D batched kernel over `n_batches: u64`.
pub fn batch_lift_0d_to_1d(func: &Function) -> Result<Function, DangerSignal> {
    func.validate()?;
    let pure_scalar = func.bufs.is_empty();
    if pure_scalar && func.return_tys.is_empty() {
        return Err(DangerSignal::MalformedBinary {
            detail: format!(
                "0D function '{}' has neither buffers nor return values",
                func.name
            ),
        });
    }
    for (nid, node) in func.nodes.iter().enumerate() {
        if matches!(
            node.op,
            Op::Alloc { .. } | Op::Free { .. } | Op::HostEffect { .. } | Op::CheckGen { .. }
        ) {
            return Err(DangerSignal::MalformedBinary {
                detail: format!(
                    "0D function '{}' contains unsupported stateful op at node {nid}",
                    func.name
                ),
            });
        }
    }

    let mut out = Function::new(format!("{}_batch", func.name));
    let mut buf_stride: BTreeMap<u8, usize> = BTreeMap::new();
    let mut param_buf_ids: Vec<u8> = Vec::new();
    let mut ret_buf_ids: Vec<u8> = Vec::new();

    if pure_scalar {
        for (idx, p) in func.params.iter().enumerate() {
            let bid = out.add_buf(BufDecl {
                id: idx as u8,
                name: format!("{}_in", p.name),
                access: BufAccess::ReadOnly,
                elem_ty: p.ty,
                lanes: 0,
                static_len: None,
                domain: p.domain,
                pre_init: true,
                alias_group: idx as u16,
            });
            buf_stride.insert(bid, 1);
            param_buf_ids.push(bid);
        }
    } else {
        for b in &func.bufs {
            let stride = b
                .known_len()
                .or_else(|| (b.lanes > 0).then_some(usize::from(b.lanes)))
                .filter(|&s| s >= 1)
                .ok_or_else(|| DangerSignal::MalformedBinary {
                    detail: format!(
                        "buffer '{}' in '{}' has dynamic length; cannot batch-lift",
                        b.name, func.name
                    ),
                })?;
            let bid = out.add_buf(BufDecl {
                id: b.id,
                name: b.name.clone(),
                access: b.access,
                elem_ty: b.elem_ty,
                lanes: 0,
                static_len: None,
                domain: b.domain,
                pre_init: b.pre_init,
                alias_group: b.alias_group,
            });
            buf_stride.insert(bid, stride);
        }
    }

    for (r_idx, &ret_ty) in func.return_tys.iter().enumerate() {
        let next_id = out.bufs.len();
        if next_id >= 255 {
            return Err(DangerSignal::MalformedBinary {
                detail: "buffer count exceeds u8 capacity during batch lifting".to_owned(),
            });
        }
        let bid = out.add_buf(BufDecl {
            id: next_id as u8,
            name: format!("out_{r_idx}"),
            access: BufAccess::MutNoAlias,
            elem_ty: ret_ty,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: false,
            alias_group: next_id as u16,
        });
        buf_stride.insert(bid, 1);
        ret_buf_ids.push(bid);
    }

    let mut stride_to_group: BTreeMap<usize, usize> = BTreeMap::new();
    let mut groups: Vec<LiftGroup> = Vec::new();
    let mut buf_group: BTreeMap<u8, usize> = BTreeMap::new();
    for b in &out.bufs {
        let stride = buf_stride[&b.id];
        let g_idx = if let Some(&existing) = stride_to_group.get(&stride) {
            existing
        } else {
            let idx = groups.len();
            groups.push(LiftGroup {
                stride,
                bufs: Vec::new(),
            });
            stride_to_group.insert(stride, idx);
            idx
        };
        groups[g_idx].bufs.push(b.id);
        buf_group.insert(b.id, g_idx);
    }

    let max_stride = groups.iter().map(|g| g.stride as i128).max().unwrap_or(1);
    let max_batches = (1i128 << 30).min(i128::from(i64::MAX) / max_stride.max(1));

    let mut kept_param_nodes = Vec::new();
    let mut kept_old_param_indices = Vec::new();
    if !pure_scalar {
        for (p_idx, p) in func.params.iter().enumerate() {
            if p.buf.is_some() || p.ty.is_mem_token() {
                continue;
            }
            let pn = out.add_param(p.name.clone(), p.ty, p.domain);
            kept_param_nodes.push((pn, p.ty));
            kept_old_param_indices.push(p_idx);
        }
    }
    let n_batches = out.add_param("n_batches", ElemTy::U64, ValueDomain::range(0, max_batches));

    let root = out.root_region;
    let mem0 = out.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = out.push_node(root, ElemTy::I64, Op::ConstInt(0));
    let n_i64 = out.push_node(
        root,
        ElemTy::I64,
        Op::Cast {
            val: n_batches,
            to: ElemTy::I64,
            signed: false,
        },
    );

    let mut lim_nodes = Vec::with_capacity(groups.len());
    let mut guard_opt: Option<NodeId> = None;
    for g in &groups {
        let mut min_len: Option<NodeId> = None;
        for &bid in &g.bufs {
            let len_node = out.push_node(root, ElemTy::I64, Op::SliceLen(bid));
            min_len = Some(match min_len {
                None => len_node,
                Some(prev) => out.push_node(root, ElemTy::I64, Op::Min(prev, len_node)),
            });
        }
        let min_len = min_len.expect("each stride group has >= 1 buffer");
        let cap_g = if g.stride == 1 {
            n_i64
        } else {
            let cs = out.push_node(root, ElemTy::I64, Op::ConstInt(g.stride as i64));
            out.push_node(root, ElemTy::I64, Op::Mul(n_i64, cs))
        };
        let lim_g = out.push_node(root, ElemTy::I64, Op::Min(cap_g, min_len));
        lim_nodes.push(lim_g);
        let cond_g = if g.stride == 1 {
            out.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, lim_g, c0))
        } else {
            let c_sm1 = out.push_node(root, ElemTy::I64, Op::ConstInt((g.stride - 1) as i64));
            out.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, lim_g, c_sm1))
        };
        guard_opt = Some(match guard_opt {
            None => cond_g,
            Some(prev) => out.push_node(root, ElemTy::Bool, Op::BitAnd(prev, cond_g)),
        });
    }
    let guard = guard_opt.expect("at least one stride group");

    let mut gamma_inputs = Vec::with_capacity(1 + lim_nodes.len() + kept_param_nodes.len());
    gamma_inputs.push(mem0);
    gamma_inputs.extend_from_slice(&lim_nodes);
    for &(pn, _) in &kept_param_nodes {
        gamma_inputs.push(pn);
    }

    let empty_br = out.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let be_mem = out.add_region_arg(empty_br, ElemTy::MemToken, None);
    for _ in &lim_nodes {
        let _ = out.add_region_arg(empty_br, ElemTy::I64, None);
    }
    for &(_, pty) in &kept_param_nodes {
        let _ = out.add_region_arg(empty_br, pty, None);
    }
    out.set_results(empty_br, vec![be_mem]);

    let loop_br = out.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let bl_mem0 = out.add_region_arg(loop_br, ElemTy::MemToken, None);
    let bl_lims: Vec<NodeId> = lim_nodes
        .iter()
        .map(|_| out.add_region_arg(loop_br, ElemTy::I64, None))
        .collect();
    let bl_params: Vec<NodeId> = kept_param_nodes
        .iter()
        .map(|&(_, pty)| out.add_region_arg(loop_br, pty, None))
        .collect();
    let bl_zero = out.push_node(loop_br, ElemTy::I64, Op::ConstInt(0));

    let body = out.new_region(loop_br, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = out.add_region_arg(body, ElemTy::MemToken, None);
    let tb_offs: Vec<NodeId> = groups
        .iter()
        .map(|_| out.add_region_arg(body, ElemTy::I64, None))
        .collect();
    let tb_lims: Vec<NodeId> = groups
        .iter()
        .map(|_| out.add_region_arg(body, ElemTy::I64, None))
        .collect();
    let tb_params: Vec<NodeId> = kept_param_nodes
        .iter()
        .map(|&(_, pty)| out.add_region_arg(body, pty, None))
        .collect();

    let mut ctx = BodyLiftCtx {
        old_func: func,
        new_func: &mut out,
        buf_stride: &buf_stride,
        buf_group: &buf_group,
        node_map: BTreeMap::new(),
        off_nodes: tb_offs.clone(),
        last_off: vec![None; tb_offs.len()],
        cur_mem: tb_mem,
    };

    let old_root = &func.regions[func.root_region];
    if pure_scalar {
        for (p_idx, &old_arg) in old_root.arguments.iter().enumerate() {
            let bid = param_buf_ids[p_idx];
            let g_idx = buf_group[&bid];
            let idx_node = tb_offs[g_idx];
            let ty = func.nodes[old_arg].ty;
            let loaded = ctx.new_func.push_node(
                body,
                ty,
                Op::Load {
                    mem: tb_mem,
                    buf: bid,
                    idx: idx_node,
                },
            );
            ctx.node_map.insert(old_arg, loaded);
        }
    } else {
        for (k_idx, &old_p_idx) in kept_old_param_indices.iter().enumerate() {
            if let Some(&old_arg) = old_root.arguments.get(old_p_idx) {
                ctx.node_map.insert(old_arg, tb_params[k_idx]);
            }
        }
    }

    clone_region_nodes(&mut ctx, func.root_region, body, true)?;

    if !ret_buf_ids.is_empty() {
        let old_results = &func.regions[func.root_region].results;
        if old_results.len() != ret_buf_ids.len() {
            return Err(DangerSignal::MalformedBinary {
                detail: format!(
                    "0D function '{}' return count mismatch ({} vs {})",
                    func.name,
                    old_results.len(),
                    ret_buf_ids.len()
                ),
            });
        }
        for (r_idx, &old_res) in old_results.iter().enumerate() {
            let bid = ret_buf_ids[r_idx];
            let g_idx = buf_group[&bid];
            let idx_node = tb_offs[g_idx];
            let val_node = ctx.map_node(old_res)?;
            let st = ctx.new_func.push_node(
                body,
                ElemTy::MemToken,
                Op::Store {
                    mem: ctx.cur_mem,
                    buf: bid,
                    idx: idx_node,
                    val: val_node,
                },
            );
            ctx.cur_mem = st;
        }
    }

    let final_mem = ctx.cur_mem;
    let _ = ctx;

    let mut next_offs = Vec::with_capacity(groups.len());
    let mut cont_opt: Option<NodeId> = None;
    for (g_idx, g) in groups.iter().enumerate() {
        let cs = out.push_node(body, ElemTy::I64, Op::ConstInt(g.stride as i64));
        let next_off = out.push_node(body, ElemTy::I64, Op::Add(tb_offs[g_idx], cs));
        next_offs.push(next_off);
        let check_pos = if g.stride == 1 {
            next_off
        } else {
            let c_sm1 = out.push_node(body, ElemTy::I64, Op::ConstInt((g.stride - 1) as i64));
            out.push_node(body, ElemTy::I64, Op::Add(next_off, c_sm1))
        };
        let cond_g = out.push_node(
            body,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Lt, check_pos, tb_lims[g_idx]),
        );
        cont_opt = Some(match cont_opt {
            None => cond_g,
            Some(prev) => out.push_node(body, ElemTy::Bool, Op::BitAnd(prev, cond_g)),
        });
    }
    let cont = cont_opt.expect("at least one stride group");

    let mut body_results =
        Vec::with_capacity(2 + next_offs.len() + tb_lims.len() + tb_params.len());
    body_results.push(cont);
    body_results.push(final_mem);
    body_results.extend_from_slice(&next_offs);
    body_results.extend_from_slice(&tb_lims);
    body_results.extend_from_slice(&tb_params);
    out.set_results(body, body_results);

    let mut theta_inputs = Vec::with_capacity(1 + groups.len() + bl_lims.len() + bl_params.len());
    theta_inputs.push(bl_mem0);
    for _ in &groups {
        theta_inputs.push(bl_zero);
    }
    theta_inputs.extend_from_slice(&bl_lims);
    theta_inputs.extend_from_slice(&bl_params);

    let mut theta_tys = Vec::with_capacity(theta_inputs.len());
    theta_tys.push(ElemTy::MemToken);
    for _ in 0..(groups.len() + bl_lims.len()) {
        theta_tys.push(ElemTy::I64);
    }
    for &(_, pty) in &kept_param_nodes {
        theta_tys.push(pty);
    }

    let theta = out.push_node(
        loop_br,
        ElemTy::MemToken,
        Op::Theta {
            inputs: theta_inputs,
            body,
            output_tys: theta_tys,
        },
    );
    let th_mem = out.push_node(
        loop_br,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    out.set_results(loop_br, vec![th_mem]);

    let _gamma = out.push_node(
        root,
        ElemTy::MemToken,
        Op::Gamma {
            pred: guard,
            inputs: gamma_inputs,
            branches: vec![empty_br, loop_br],
            output_tys: vec![ElemTy::MemToken],
        },
    );
    out.set_results(root, vec![]);
    out.validate()?;
    Ok(out)
}

impl<'a> BodyLiftCtx<'a> {
    fn map_node(&self, old_id: NodeId) -> Result<NodeId, DangerSignal> {
        self.node_map
            .get(&old_id)
            .copied()
            .ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("batch_lift_0d_to_1d: unmapped node {old_id}"),
            })
    }

    fn rebase_index(
        &mut self,
        target_reg: RegionId,
        buf: u8,
        old_idx: NodeId,
        local_offs: Option<&[NodeId]>,
    ) -> Result<NodeId, DangerSignal> {
        let g_idx = self.buf_group[&buf];
        let base_off = local_offs.map_or(self.off_nodes[g_idx], |offs| offs[g_idx]);
        let mut unwrapped = old_idx;
        while let Op::BoundsCheck { idx, .. } = self.old_func.nodes[unwrapped].op {
            unwrapped = idx;
        }
        if let Op::ConstInt(k) = self.old_func.nodes[unwrapped].op {
            if k == 0 {
                return Ok(base_off);
            }
            if local_offs.is_none()
                && let Some((prev_k, prev_node)) = self.last_off[g_idx]
                && prev_k == k
            {
                return Ok(prev_node);
            }
            let ck = self
                .new_func
                .push_node(target_reg, ElemTy::I64, Op::ConstInt(k));
            let sum = self
                .new_func
                .push_node(target_reg, ElemTy::I64, Op::Add(base_off, ck));
            if local_offs.is_none() {
                self.last_off[g_idx] = Some((k, sum));
            }
            return Ok(sum);
        }
        let mapped_idx = self.map_node(unwrapped)?;
        let idx_i64 = if self.new_func.nodes[mapped_idx].ty == ElemTy::I64 {
            mapped_idx
        } else {
            self.new_func.push_node(
                target_reg,
                ElemTy::I64,
                Op::Cast {
                    val: mapped_idx,
                    to: ElemTy::I64,
                    signed: false,
                },
            )
        };
        Ok(self
            .new_func
            .push_node(target_reg, ElemTy::I64, Op::Add(base_off, idx_i64)))
    }
}

fn region_uses_buffers(func: &Function, reg_id: RegionId) -> bool {
    crate::ir::util::reachable_regions_from(func, reg_id)
        .into_iter()
        .any(|rid| {
            func.regions[rid]
                .nodes
                .iter()
                .any(|&nid| matches!(func.nodes[nid].op, Op::Load { .. } | Op::Store { .. }))
        })
}

fn clone_region_nodes(
    ctx: &mut BodyLiftCtx<'_>,
    old_reg_id: RegionId,
    new_reg_id: RegionId,
    is_old_root: bool,
) -> Result<(), DangerSignal> {
    clone_region_nodes_with_offs(ctx, old_reg_id, new_reg_id, is_old_root, None)
}

fn clone_region_nodes_with_offs(
    ctx: &mut BodyLiftCtx<'_>,
    old_reg_id: RegionId,
    new_reg_id: RegionId,
    is_old_root: bool,
    local_offs: Option<&[NodeId]>,
) -> Result<(), DangerSignal> {
    let node_ids = ctx.old_func.regions[old_reg_id].nodes.clone();
    for old_nid in node_ids {
        let old_node = &ctx.old_func.nodes[old_nid];
        let ty = old_node.ty;
        let checked = old_node.checked_overflow;
        let hint = old_node.domain_hint;

        let new_id = match &old_node.op {
            Op::MemInit if is_old_root => {
                ctx.node_map.insert(old_nid, ctx.cur_mem);
                continue;
            }
            Op::SliceLen(buf) => {
                let stride = ctx.buf_stride[buf];
                ctx.new_func
                    .push_node(new_reg_id, ty, Op::ConstInt(stride as i64))
            }
            Op::Load { mem, buf, idx } => {
                let m = ctx.map_node(*mem)?;
                let rebased = ctx.rebase_index(new_reg_id, *buf, *idx, local_offs)?;
                ctx.new_func.push_node_checked(
                    new_reg_id,
                    ty,
                    Op::Load {
                        mem: m,
                        buf: *buf,
                        idx: rebased,
                    },
                    checked,
                )
            }
            Op::Store { mem, buf, idx, val } => {
                let m = ctx.map_node(*mem)?;
                let rebased = ctx.rebase_index(new_reg_id, *buf, *idx, local_offs)?;
                let v = ctx.map_node(*val)?;
                let st = ctx.new_func.push_node_checked(
                    new_reg_id,
                    ty,
                    Op::Store {
                        mem: m,
                        buf: *buf,
                        idx: rebased,
                        val: v,
                    },
                    checked,
                );
                if is_old_root {
                    ctx.cur_mem = st;
                }
                st
            }
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                let pred_n = ctx.map_node(*pred)?;
                let mut new_inputs = Vec::with_capacity(inputs.len() + ctx.off_nodes.len());
                for &inp in inputs {
                    new_inputs.push(ctx.map_node(inp)?);
                }
                let pass_offs = branches
                    .iter()
                    .any(|&br| region_uses_buffers(ctx.old_func, br));
                let cur_offs: Vec<NodeId> =
                    local_offs.map_or_else(|| ctx.off_nodes.clone(), |s| s.to_vec());
                if pass_offs {
                    new_inputs.extend_from_slice(&cur_offs);
                }
                let mut new_branches = Vec::with_capacity(branches.len());
                for (b_idx, &old_br) in branches.iter().enumerate() {
                    let new_br = ctx.new_func.new_region(
                        new_reg_id,
                        RegionKind::GammaBranch {
                            gamma_node: 0,
                            branch_idx: b_idx,
                        },
                    );
                    let old_br_args = ctx.old_func.regions[old_br].arguments.clone();
                    for &oa in &old_br_args {
                        let na = ctx.new_func.add_region_arg(
                            new_br,
                            ctx.old_func.nodes[oa].ty,
                            ctx.old_func.nodes[oa].domain_hint,
                        );
                        ctx.node_map.insert(oa, na);
                    }
                    let br_offs = if pass_offs {
                        let mut v = Vec::with_capacity(cur_offs.len());
                        for _ in 0..cur_offs.len() {
                            v.push(ctx.new_func.add_region_arg(new_br, ElemTy::I64, None));
                        }
                        Some(v)
                    } else {
                        None
                    };
                    clone_region_nodes_with_offs(ctx, old_br, new_br, false, br_offs.as_deref())?;
                    let old_res = ctx.old_func.regions[old_br].results.clone();
                    let mut new_res = Vec::with_capacity(old_res.len());
                    for r in old_res {
                        new_res.push(ctx.map_node(r)?);
                    }
                    ctx.new_func.set_results(new_br, new_res);
                    new_branches.push(new_br);
                }
                let g_node = ctx.new_func.push_node_checked(
                    new_reg_id,
                    ty,
                    Op::Gamma {
                        pred: pred_n,
                        inputs: new_inputs,
                        branches: new_branches,
                        output_tys: output_tys.clone(),
                    },
                    checked,
                );
                if is_old_root && output_tys.contains(&ElemTy::MemToken) {
                    ctx.cur_mem = g_node;
                }
                g_node
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                let mut new_inputs = Vec::with_capacity(inputs.len() + ctx.off_nodes.len());
                for &inp in inputs {
                    new_inputs.push(ctx.map_node(inp)?);
                }
                let pass_offs = region_uses_buffers(ctx.old_func, *body);
                let cur_offs: Vec<NodeId> =
                    local_offs.map_or_else(|| ctx.off_nodes.clone(), |s| s.to_vec());
                if pass_offs {
                    new_inputs.extend_from_slice(&cur_offs);
                }
                let new_body = ctx
                    .new_func
                    .new_region(new_reg_id, RegionKind::ThetaBody { theta_node: 0 });
                let old_args = ctx.old_func.regions[*body].arguments.clone();
                for &oa in &old_args {
                    let na = ctx.new_func.add_region_arg(
                        new_body,
                        ctx.old_func.nodes[oa].ty,
                        ctx.old_func.nodes[oa].domain_hint,
                    );
                    ctx.node_map.insert(oa, na);
                }
                let body_offs = if pass_offs {
                    let mut v = Vec::with_capacity(cur_offs.len());
                    for _ in 0..cur_offs.len() {
                        v.push(ctx.new_func.add_region_arg(new_body, ElemTy::I64, None));
                    }
                    Some(v)
                } else {
                    None
                };
                clone_region_nodes_with_offs(ctx, *body, new_body, false, body_offs.as_deref())?;
                let old_res = ctx.old_func.regions[*body].results.clone();
                let mut new_res = Vec::with_capacity(old_res.len());
                for r in old_res {
                    new_res.push(ctx.map_node(r)?);
                }
                if let Some(ref offs) = body_offs {
                    new_res.extend_from_slice(offs);
                }
                ctx.new_func.set_results(new_body, new_res);
                let mut new_out_tys = output_tys.clone();
                if pass_offs {
                    for _ in 0..cur_offs.len() {
                        new_out_tys.push(ElemTy::I64);
                    }
                }
                ctx.new_func.push_node_checked(
                    new_reg_id,
                    ty,
                    Op::Theta {
                        inputs: new_inputs,
                        body: new_body,
                        output_tys: new_out_tys,
                    },
                    checked,
                )
            }
            other => {
                let mapped_op = map_simple_op(ctx, other)?;
                ctx.new_func
                    .push_node_checked(new_reg_id, ty, mapped_op, checked)
            }
        };

        if let Some(h) = hint {
            ctx.new_func.nodes[new_id].domain_hint = Some(h);
        }
        ctx.node_map.insert(old_nid, new_id);
    }
    Ok(())
}

fn map_simple_op(ctx: &BodyLiftCtx<'_>, op: &Op) -> Result<Op, DangerSignal> {
    if matches!(
        op,
        Op::RegionArg { .. }
            | Op::SliceLen(_)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Load { .. }
            | Op::Store { .. }
            | Op::HostEffect { .. }
            | Op::CheckGen { .. }
            | Op::Gamma { .. }
            | Op::Theta { .. }
    ) {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("batch_lift_0d_to_1d: unsupported op {op:?}"),
        });
    }
    crate::opt::ir_util::try_clone_op_mapped(op, |id| ctx.map_node(id))
}
