//! Expression, condition, and alias helpers for `write_once_latch`.

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, CmpKind, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op, PhysReg,
};
use crate::monoid::{const_i64, unwrap_idx_and_cast};

use super::super::types::LowerCtx;
use super::ctx::CtxStep::Load;
use super::write_once_latch::LatchLower;
use crate::asm::isle::{LoweredOp, SelectedClass};

impl<'a> LatchLower<'a> {
    pub(super) fn base_cache(&self) -> BTreeMap<NodeId, PhysReg> {
        let mut c = self.invariant_regs.clone();
        c.insert(self.plan.tb_i, self.r_i);
        for (&slot, &reg) in &self.slot_regs {
            let arg = self.func.regions[self.plan.theta_body].arguments[slot];
            c.insert(arg, reg);
        }
        c
    }

    pub(super) fn free_temps(
        &mut self,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
    ) {
        for r in temps.drain(..) {
            cache.retain(|_, &mut cr| cr != r);
            self.ctx.free_gpr(r);
        }
    }

    pub(super) fn release_dead_temps_since(
        &mut self,
        start_idx: usize,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
        keep_reg: Option<PhysReg>,
    ) {
        let mut i = start_idx;
        while i < temps.len() {
            let r = temps[i];
            if Some(r) == keep_reg || cache.values().any(|&cr| cr == r) {
                i += 1;
            } else {
                temps.remove(i);
                self.ctx.free_gpr(r);
            }
        }
    }

    pub(super) fn emit_latch_expr(
        &mut self,
        cur_blk: usize,
        nid: NodeId,
        aliases: &BTreeMap<NodeId, NodeId>,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
    ) -> Option<usize> {
        let cur = resolve_alias_node(nid, aliases);
        if cur == self.tb_latch {
            return Some(cur_blk);
        }
        if let Op::Select { cond, t_val, f_val } = self.func.nodes[cur].op {
            let tv = resolve_alias_node(t_val, aliases);
            let fv = resolve_alias_node(f_val, aliases);
            if fv == self.tb_latch && tv != self.tb_latch {
                return self
                    .emit_latch_branch_on_cond(cur_blk, cond, true, tv, aliases, cache, temps);
            }
            if tv == self.tb_latch && fv != self.tb_latch {
                return self
                    .emit_latch_branch_on_cond(cur_blk, cond, false, fv, aliases, cache, temps);
            }
            return None;
        }
        self.emit_latch_hit_jump(cur_blk, cur, aliases);
        Some(cur_blk)
    }

    fn emit_latch_branch_on_cond(
        &mut self,
        cur_blk: usize,
        cond: NodeId,
        expect_true: bool,
        write_val: NodeId,
        aliases: &BTreeMap<NodeId, NodeId>,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
    ) -> Option<usize> {
        if let Some(static_c) = self.eval_static_bool(cond, aliases) {
            if static_c == expect_true {
                self.emit_latch_hit_jump(cur_blk, write_val, aliases);
            }
            return Some(cur_blk);
        }
        let can_direct_hit =
            self.r_hit_out.is_none() && resolve_alias_node(write_val, aliases) == self.plan.tb_i;
        if can_direct_hit {
            let mut sites = Vec::new();
            let cont_blk = self.emit_cond_jump(
                cur_blk,
                cond,
                expect_true,
                aliases,
                cache,
                temps,
                0,
                &mut sites,
            )?;
            self.hit_exit_sites.extend(sites);
            return Some(cont_blk);
        }
        let leaf_blk = self.ctx.new_block(self.func.root_region, false, false);
        let mut sites = Vec::new();
        let cont_blk = self.emit_cond_jump(
            cur_blk,
            cond,
            expect_true,
            aliases,
            cache,
            temps,
            leaf_blk,
            &mut sites,
        )?;
        self.hit_leaf_blks
            .push((leaf_blk, write_val, aliases.clone()));
        Some(cont_blk)
    }

    fn emit_latch_hit_jump(
        &mut self,
        cur_blk: usize,
        write_val: NodeId,
        aliases: &BTreeMap<NodeId, NodeId>,
    ) {
        if self.r_hit_out.is_none() && resolve_alias_node(write_val, aliases) == self.plan.tb_i {
            let idx = self.ctx.blocks[cur_blk].instrs.len();
            self.ctx.jmp(cur_blk, 0);
            self.hit_exit_sites.push((cur_blk, idx));
        } else {
            let leaf_blk = self.ctx.new_block(self.func.root_region, false, false);
            self.ctx.jmp(cur_blk, leaf_blk);
            self.hit_leaf_blks
                .push((leaf_blk, write_val, aliases.clone()));
        }
    }

    pub(super) fn eval_static_bool(
        &self,
        nid: NodeId,
        aliases: &BTreeMap<NodeId, NodeId>,
    ) -> Option<bool> {
        super::algebra_fold::eval_static_bool(
            self.func,
            self.plan,
            self.tb_latch,
            self.peel_i_mode,
            nid,
            aliases,
        )
    }

    pub(super) fn emit_cond_jump(
        &mut self,
        cur_blk: usize,
        cond: NodeId,
        jump_if_true: bool,
        aliases: &BTreeMap<NodeId, NodeId>,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
        target_blk: usize,
        patch_sites: &mut Vec<(usize, usize)>,
    ) -> Option<usize> {
        let cur = resolve_alias_node(cond, aliases);
        let node = self.func.nodes.get(cur)?;
        match node.op {
            Op::BitNot(inner) if node.ty == ElemTy::Bool => self.emit_cond_jump(
                cur_blk,
                inner,
                !jump_if_true,
                aliases,
                cache,
                temps,
                target_blk,
                patch_sites,
            ),
            Op::BitAnd(a, b) if node.ty == ElemTy::Bool => {
                for (st, other) in [
                    (self.eval_static_bool(a, aliases), b),
                    (self.eval_static_bool(b, aliases), a),
                ] {
                    if let Some(sv) = st {
                        if sv {
                            return self.emit_cond_jump(
                                cur_blk,
                                other,
                                jump_if_true,
                                aliases,
                                cache,
                                temps,
                                target_blk,
                                patch_sites,
                            );
                        }
                        if !jump_if_true {
                            let idx = self.ctx.blocks[cur_blk].instrs.len();
                            self.ctx.jmp(cur_blk, target_blk);
                            patch_sites.push((cur_blk, idx));
                        }
                        return Some(cur_blk);
                    }
                }
                if !jump_if_true {
                    let b1 = self.emit_cond_jump(
                        cur_blk,
                        a,
                        false,
                        aliases,
                        cache,
                        temps,
                        target_blk,
                        patch_sites,
                    )?;
                    self.emit_cond_jump(
                        b1,
                        b,
                        false,
                        aliases,
                        cache,
                        temps,
                        target_blk,
                        patch_sites,
                    )
                } else {
                    let mut skip_sites = Vec::new();
                    let b1 = self.emit_cond_jump(
                        cur_blk,
                        a,
                        false,
                        aliases,
                        cache,
                        temps,
                        0,
                        &mut skip_sites,
                    )?;
                    let b2 = self.emit_cond_jump(
                        b1,
                        b,
                        true,
                        aliases,
                        cache,
                        temps,
                        target_blk,
                        patch_sites,
                    )?;
                    let after_blk = self.ctx.new_block(self.plan.theta_body, false, false);
                    for (sb, si) in skip_sites {
                        patch_cmp_br_target(&mut self.ctx, sb, si, after_blk);
                    }
                    self.ctx.jmp(b2, after_blk);
                    Some(after_blk)
                }
            }
            Op::Cmp(ck, lhs, rhs) => {
                let eff_ck = if jump_if_true { ck } else { ck.negate() };
                let nz_op = if resolve_const(self.func, rhs, aliases) == Some(0) {
                    Some(lhs)
                } else if resolve_const(self.func, lhs, aliases) == Some(0) {
                    Some(rhs)
                } else {
                    None
                };
                if let Some(nz) = nz_op
                    && matches!(eff_ck, CmpKind::Eq | CmpKind::Ne)
                    && let Some((ba, bb)) = super::algebra_fold::has_zero_ext_bitand_zero(
                        self.func,
                        nz,
                        aliases,
                        &self.zero_ext_nodes,
                    )
                {
                    let t_start = temps.len();
                    let ra = self.eval_pure(cur_blk, ba, aliases, cache, temps)?;
                    let rb = self.eval_pure(cur_blk, bb, aliases, cache, temps)?;
                    let ins_idx = self.ctx.blocks[cur_blk].instrs.len();
                    self.ctx.blocks[cur_blk]
                        .instrs
                        .push(crate::asm::isle::LoweredInstr::from_op(
                            LoweredOp::CmpBranch {
                                kind: eff_ck,
                                lhs: ra,
                                rhs: MachineOperand::Reg(rb),
                                invert: false,
                                target_block: target_blk,
                            },
                            SelectedClass::Scalar32,
                            None,
                        ));
                    self.release_dead_temps_since(t_start, cache, temps, None);
                    patch_sites.push((cur_blk, ins_idx));
                    return Some(cur_blk);
                }
                let t_start = temps.len();
                let r_lhs = self.eval_pure(cur_blk, lhs, aliases, cache, temps)?;
                let cmp_ty = self.func.nodes[lhs].ty;
                let ins_idx = if let Some(c) = resolve_const(self.func, rhs, aliases) {
                    let norm_c = normalize_const_for_ty(c, cmp_ty);
                    let idx = self.ctx.blocks[cur_blk].instrs.len();
                    self.ctx.cbr_i(cur_blk, eff_ck, r_lhs, norm_c, target_blk);
                    idx
                } else {
                    let r_rhs = self.eval_pure(cur_blk, rhs, aliases, cache, temps)?;
                    let idx = self.ctx.blocks[cur_blk].instrs.len();
                    self.ctx.cbr_r(cur_blk, eff_ck, r_lhs, r_rhs, target_blk);
                    idx
                };
                self.release_dead_temps_since(t_start, cache, temps, None);
                patch_sites.push((cur_blk, ins_idx));
                Some(cur_blk)
            }
            _ => {
                let t_start = temps.len();
                let r_cond = self.eval_pure(cur_blk, cur, aliases, cache, temps)?;
                let eff_ck = if jump_if_true {
                    CmpKind::Ne
                } else {
                    CmpKind::Eq
                };
                let ins_idx = self.ctx.blocks[cur_blk].instrs.len();
                self.ctx.cbr_i(cur_blk, eff_ck, r_cond, 0, target_blk);
                self.release_dead_temps_since(t_start, cache, temps, None);
                patch_sites.push((cur_blk, ins_idx));
                Some(cur_blk)
            }
        }
    }

    pub(super) fn eval_pure(
        &mut self,
        blk: usize,
        nid: NodeId,
        aliases: &BTreeMap<NodeId, NodeId>,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        temps: &mut Vec<PhysReg>,
    ) -> Option<PhysReg> {
        let cur = resolve_alias_node(nid, aliases);
        if let Some(&r) = cache.get(&cur) {
            return Some(r);
        }
        let node = self.func.nodes.get(cur)?;
        if let Op::BoundsCheck { idx, .. } = &node.op {
            return self.eval_pure(blk, *idx, aliases, cache, temps);
        }
        let t_start = temps.len();
        let out = match &node.op {
            Op::RegionArg { region, .. } if *region == self.func.root_region => {
                *self.map.assignments.get(&cur)?
            }
            Op::BufPtr(buf) => *self.map.buf_regs.get(buf)?,
            Op::ConstInt(c) => {
                let dst = self.ctx.alloc_gpr()?;
                temps.push(dst);
                self.ctx.mov_imm(blk, dst, *c);
                dst
            }
            Op::SliceLen(buf) => {
                if let Some(&r_len) = self.slice_len_regs.get(buf) {
                    return Some(r_len);
                }
                let dst = self.ctx.alloc_gpr()?;
                temps.push(dst);
                self.ctx.slice_len(blk, dst, *buf);
                dst
            }
            Op::Load { buf, idx, .. } => {
                let decl = self.func.bufs.get(usize::from(*buf))?;
                let u = unwrap_idx_and_cast(self.func, *idx);
                let idx_r = if resolve_const(self.func, u, aliases) == Some(0) {
                    None
                } else {
                    Some(self.eval_pure(blk, u, aliases, cache, temps)?)
                };
                let dst = self.ctx.alloc_gpr()?;
                temps.push(dst);
                self.ctx.emit_steps(
                    blk,
                    &[Load(
                        SelectedClass::Scalar64,
                        dst,
                        *buf,
                        idx_r,
                        0,
                        decl.elem_ty,
                        1,
                    )],
                );
                dst
            }
            Op::Cast { val, to, signed } => {
                if !*signed
                    && matches!(to, ElemTy::U8 | ElemTy::U16 | ElemTy::U32 | ElemTy::U64)
                    && super::tail::is_zero_ext_u64_in(
                        self.func,
                        *val,
                        aliases,
                        to.bits().min(64) as u8,
                        4,
                        &self.zero_ext_nodes,
                    )
                {
                    return self.eval_pure(blk, *val, aliases, cache, temps);
                }
                let src = self.eval_pure(blk, *val, aliases, cache, temps)?;
                let dst = self.ctx.alloc_gpr()?;
                temps.push(dst);
                self.ctx.emit(
                    blk,
                    LoweredOp::Cast {
                        dst,
                        src,
                        from: self.func.nodes[*val].ty,
                        to: *to,
                        signed: *signed,
                    },
                    SelectedClass::Scalar64,
                );
                dst
            }
            Op::BitNot(a) => {
                let va = self.eval_pure(blk, *a, aliases, cache, temps)?;
                let dst = self.ctx.alloc_gpr()?;
                temps.push(dst);
                let imm = if node.ty == ElemTy::Bool { 1 } else { -1 };
                self.ctx.alu_i(
                    blk,
                    SelectedClass::Scalar64,
                    AluKind::Xor,
                    [dst, va],
                    imm,
                    node.ty,
                );
                dst
            }
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b) => {
                let kind = match node.op {
                    Op::Add(..) => AluKind::Add,
                    Op::Sub(..) => AluKind::Sub,
                    Op::Mul(..) => AluKind::Mul,
                    Op::Shl(..) => AluKind::Shl,
                    Op::Shr(..) => AluKind::Shr,
                    Op::Ushr(..) => AluKind::Ushr,
                    Op::BitAnd(..) => AluKind::And,
                    Op::BitOr(..) => AluKind::Or,
                    Op::BitXor(..) => AluKind::Xor,
                    Op::Min(..) => AluKind::Min,
                    _ => AluKind::Max,
                };
                let lhs_start = temps.len();
                let ra = resolve_alias_node(*a, aliases);
                let lhs = if matches!(
                    kind,
                    AluKind::Add
                        | AluKind::Sub
                        | AluKind::Mul
                        | AluKind::And
                        | AluKind::Or
                        | AluKind::Xor
                ) && node.ty.is_unsigned()
                    && node.ty.bits() < 64
                    && !self.multi_use.contains(&ra)
                    && !cache.contains_key(&ra)
                    && let Op::Shl(sh_l, sh_r) = self.func.nodes[ra].op
                    && self.func.nodes[ra].ty == node.ty
                    && let Some(sh_c) = resolve_const(self.func, sh_r, aliases)
                    && (0..i64::from(node.ty.bits())).contains(&sh_c)
                {
                    let sl = self.eval_pure(blk, sh_l, aliases, cache, temps)?;
                    let sl_reuse =
                        temps[lhs_start..].contains(&sl) && !cache.values().any(|&cr| cr == sl);
                    let sh_dst = if sl_reuse || Some(sl) == self.inplace_dst {
                        sl
                    } else {
                        let d = self.ctx.alloc_gpr()?;
                        temps.push(d);
                        d
                    };
                    self.ctx.alu(
                        blk,
                        SelectedClass::Scalar64,
                        AluKind::Shl,
                        sh_dst,
                        sl,
                        MachineOperand::Imm(sh_c),
                        ElemTy::U64,
                    );
                    sh_dst
                } else {
                    self.eval_pure(blk, *a, aliases, cache, temps)?
                };
                let rhs = if let Some(c) = resolve_const(self.func, *b, aliases) {
                    MachineOperand::Imm(normalize_const_for_ty(c, node.ty))
                } else {
                    MachineOperand::Reg(self.eval_pure(blk, *b, aliases, cache, temps)?)
                };
                let reuse = |r: PhysReg| {
                    temps[lhs_start..].contains(&r) && !cache.values().any(|&cr| cr == r)
                };
                let comm = matches!(
                    kind,
                    AluKind::Add
                        | AluKind::Mul
                        | AluKind::And
                        | AluKind::Or
                        | AluKind::Xor
                        | AluKind::Min
                        | AluKind::Max
                );
                let (dst, el, er) = if reuse(lhs) || Some(lhs) == self.inplace_dst {
                    (lhs, lhs, rhs)
                } else if comm
                    && let MachineOperand::Reg(rr) = rhs
                    && reuse(rr)
                {
                    (rr, rr, MachineOperand::Reg(lhs))
                } else {
                    let d = self.ctx.alloc_gpr()?;
                    temps.push(d);
                    (d, lhs, rhs)
                };
                let emit_ty = if self.low8_only_nodes.contains(&cur)
                    || (kind == AluKind::And
                        && node.ty.is_unsigned()
                        && node.ty.bits() < 64
                        && super::tail::is_zero_ext_u64_in(
                            self.func,
                            *a,
                            aliases,
                            node.ty.bits() as u8,
                            4,
                            &self.zero_ext_nodes,
                        )
                        && super::tail::is_zero_ext_u64_in(
                            self.func,
                            *b,
                            aliases,
                            node.ty.bits() as u8,
                            4,
                            &self.zero_ext_nodes,
                        )) {
                    ElemTy::U64
                } else {
                    node.ty
                };
                self.ctx
                    .alu(blk, SelectedClass::Scalar64, kind, dst, el, er, emit_ty);
                dst
            }
            Op::Cmp(ck, a, b) => {
                let va = self.eval_pure(blk, *a, aliases, cache, temps)?;
                let vb = self.eval_pure(blk, *b, aliases, cache, temps)?;
                let dst = self.ctx.alloc_gpr()?;
                temps.push(dst);
                self.ctx.cmp(
                    blk,
                    SelectedClass::Scalar64,
                    *ck,
                    dst,
                    va,
                    MachineOperand::Reg(vb),
                    self.func.nodes[*a].ty,
                    false,
                );
                dst
            }
            Op::Select { cond, t_val, f_val } => {
                if let Some(sb) = self.eval_static_bool(*cond, aliases) {
                    let chosen = if sb { *t_val } else { *f_val };
                    return self.eval_pure(blk, chosen, aliases, cache, temps);
                }
                let vc = self.eval_pure(blk, *cond, aliases, cache, temps)?;
                let vt = self.eval_pure(blk, *t_val, aliases, cache, temps)?;
                let vf = self.eval_pure(blk, *f_val, aliases, cache, temps)?;
                let dst = self.ctx.alloc_gpr()?;
                temps.push(dst);
                self.ctx.select(blk, dst, vc, vt, vf, node.ty);
                dst
            }
            _ => return None,
        };
        if self.multi_use.contains(&cur) {
            cache.insert(cur, out);
        }
        self.release_dead_temps_since(t_start, cache, temps, Some(out));
        Some(out)
    }
}

pub(super) use super::tail::{
    collect_needed_nodes, compute_multi_use_nodes, eval_pre_into, is_pure_tb_i_latch,
    nodes_read_node,
};

pub(super) fn resolve_alias_node(mut nid: NodeId, aliases: &BTreeMap<NodeId, NodeId>) -> NodeId {
    for _ in 0..32 {
        if let Some(&next) = aliases.get(&nid) {
            nid = next;
        } else {
            break;
        }
    }
    nid
}

pub(super) fn resolve_const(
    func: &Function,
    nid: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<i64> {
    const_i64(func, resolve_alias_node(nid, aliases))
}

pub(super) fn resolve_branch_arg(
    func: &Function,
    br_reg: &crate::ir::Region,
    inputs: &[NodeId],
    res: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> NodeId {
    let mut cur = res;
    if let Op::RegionArg { region, index } = func.nodes[cur].op
        && region == br_reg.id
        && let Some(&inp) = inputs.get(index)
    {
        cur = inp;
    }
    resolve_alias_node(cur, aliases)
}

pub(super) fn normalize_const_for_ty(c: i64, ty: ElemTy) -> i64 {
    match ty {
        ElemTy::U8 => i64::from(c as u8),
        ElemTy::I8 => i64::from(c as i8),
        ElemTy::U16 => i64::from(c as u16),
        ElemTy::I16 => i64::from(c as i16),
        ElemTy::U32 => i64::from(c as u32),
        ElemTy::I32 => i64::from(c as i32),
        ElemTy::Bool => i64::from(c != 0),
        _ => c,
    }
}

pub(super) fn patch_cmp_br_target(ctx: &mut LowerCtx, blk: usize, ins_idx: usize, new_tgt: usize) {
    let ins = &mut ctx.blocks[blk].instrs[ins_idx];
    match &mut ins.op {
        LoweredOp::CmpBranch { target_block, .. } | LoweredOp::Jump { target_block } => {
            *target_block = new_tgt;
        }
        _ => {}
    }
    match &mut ins.witness_op {
        MachineOp::CmpBranch { target_block, .. } | MachineOp::Jump { target_block } => {
            *target_block = new_tgt;
        }
        _ => {}
    }
}
