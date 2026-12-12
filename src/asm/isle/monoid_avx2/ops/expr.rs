//! Pure RVSDG expression evaluator into GPRs for `monoid_avx2`.

use std::collections::BTreeMap;

use crate::ir::{
    AluKind, BufAccess, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap, RegionId,
};

use crate::monoid::{const_i64, is_pure_passthrough, unwrap_idx_and_cast};

use super::super::types::LowerCtx;
use super::ctx::CtxStep::Load;
use crate::asm::isle::{LoweredOp, SelectedClass};

/// Tracks remaining expression DAG uses so terminal blocks can free dead GPRs.
pub(super) struct ExprUseTracker {
    pub(super) project_map: BTreeMap<NodeId, NodeId>,
    pub(super) uses: BTreeMap<NodeId, usize>,
}

/// Resolves `nid` through `const_bools`, `aliases`, `ElemTy::Bool` constants,
/// and boolean `Op::BitNot` to a compile-time `bool` if known.
pub(super) fn const_bool_val(
    func: &Function,
    mut nid: NodeId,
    const_bools: &BTreeMap<NodeId, bool>,
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<bool> {
    for _ in 0..32 {
        if let Some(&b) = const_bools.get(&nid) {
            return Some(b);
        }
        if let Some(&a) = aliases.get(&nid) {
            nid = a;
            continue;
        }
        let node = func.nodes.get(nid)?;
        match node.op {
            Op::ConstInt(c) if node.ty == ElemTy::Bool => return Some(c != 0),
            Op::BitNot(inner) if node.ty == ElemTy::Bool => {
                return const_bool_val(func, inner, const_bools, aliases).map(|b| !b);
            }
            Op::Select { cond, t_val, f_val } if node.ty == ElemTy::Bool => {
                let c = const_bool_val(func, cond, const_bools, aliases)?;
                return const_bool_val(func, if c { t_val } else { f_val }, const_bools, aliases);
            }
            _ => return None,
        }
    }
    None
}

/// Resolves aliases, mapped `Op::Project`s, and `Op::BoundsCheck` to the
/// canonical expression `NodeId`.
pub(super) fn canon_expr_node(
    func: &Function,
    mut nid: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
    project_map: &BTreeMap<NodeId, NodeId>,
) -> NodeId {
    for _ in 0..32 {
        if let Some(&a) = aliases.get(&nid) {
            nid = a;
        } else if let Some(&p) = project_map.get(&nid) {
            nid = p;
        } else if let Some(node) = func.nodes.get(nid)
            && let Op::BoundsCheck { idx, .. } = node.op
        {
            nid = idx;
        } else {
            break;
        }
    }
    nid
}

struct ExprEval<'a> {
    ctx: &'a mut LowerCtx,
    func: &'a Function,
    blk: usize,
    map: &'a RegMap,
    cache: &'a mut BTreeMap<NodeId, PhysReg>,
    aliases: &'a BTreeMap<NodeId, NodeId>,
    const_bools: &'a BTreeMap<NodeId, bool>,
    allocs: Option<&'a mut Vec<PhysReg>>,
    tracker: Option<&'a mut ExprUseTracker>,
}

impl ExprEval<'_> {
    fn alloc(&mut self) -> Option<PhysReg> {
        let r = self.ctx.alloc_gpr()?;
        if let Some(v) = self.allocs.as_deref_mut() {
            v.push(r);
        }
        Some(r)
    }

    fn consume_with(&mut self, nid: NodeId, r: PhysReg, aliases: &BTreeMap<NodeId, NodeId>) {
        let Some(tr) = self.tracker.as_deref_mut() else {
            return;
        };
        let c = canon_expr_node(self.func, nid, aliases, &tr.project_map);
        let Some(cnt) = tr.uses.get_mut(&c) else {
            return;
        };
        if *cnt > 0 {
            *cnt -= 1;
            if *cnt == 0
                && let Some(al) = self.allocs.as_deref_mut()
                && let Some(pos) = al.iter().position(|&ar| ar == r)
            {
                al.remove(pos);
                self.cache.retain(|_, &mut cr| cr != r);
                self.ctx.free_gpr(r);
            }
        }
    }

    fn consume(&mut self, nid: NodeId, r: PhysReg) {
        self.consume_with(nid, r, self.aliases);
    }

    fn eval_gamma_br(
        &mut self,
        branches: &[RegionId],
        inputs: &[NodeId],
        index: usize,
        br_idx: usize,
    ) -> Option<(PhysReg, NodeId, BTreeMap<NodeId, NodeId>)> {
        let breg = &self.func.regions[*branches.get(br_idx)?];
        let res = *breg.results.get(index)?;
        let mut br_al = self.aliases.clone();
        for (i, &inp) in inputs.iter().enumerate() {
            if !self.func.nodes[inp].ty.is_mem_token() {
                br_al.insert(breg.arguments[i], inp);
            }
        }
        let mut sub = ExprEval {
            ctx: self.ctx,
            func: self.func,
            blk: self.blk,
            map: self.map,
            cache: self.cache,
            aliases: &br_al,
            const_bools: self.const_bools,
            allocs: self.allocs.as_deref_mut(),
            tracker: self.tracker.as_deref_mut(),
        };
        let r = sub.eval(res)?;
        Some((r, res, br_al))
    }

    fn eval(&mut self, nid: NodeId) -> Option<PhysReg> {
        if let Some(&r) = self.cache.get(&nid) {
            return Some(r);
        }
        if let Some(&a) = self.aliases.get(&nid) {
            return self.eval(a);
        }
        let node = self.func.nodes.get(nid)?;
        if !matches!(node.op, Op::ConstInt(_))
            && let Some(b) = const_bool_val(self.func, nid, self.const_bools, self.aliases)
        {
            let dst = self.alloc()?;
            self.ctx.mov_imm(self.blk, dst, i64::from(b));
            self.cache.insert(nid, dst);
            return Some(dst);
        }
        let blk = self.blk;
        let out = match &node.op {
            Op::RegionArg { region, .. } if *region == self.func.root_region => {
                *self.map.assignments.get(&nid)?
            }
            Op::BufPtr(buf) => *self.map.buf_regs.get(buf)?,
            Op::ConstInt(c) => {
                let dst = self.alloc()?;
                self.ctx.mov_imm(blk, dst, *c);
                dst
            }
            Op::SliceLen(buf) => {
                if let Some(&len_reg) = self.map.buf_len_regs.get(buf)
                    && self.ctx.is_reg_pinned_or_param(len_reg)
                {
                    len_reg
                } else {
                    let dst = self.alloc()?;
                    self.ctx.slice_len(blk, dst, *buf);
                    dst
                }
            }
            Op::BoundsCheck { idx, .. } => return self.eval(*idx),
            Op::Load { buf, idx, .. } => {
                let decl = self.func.bufs.get(usize::from(*buf))?;
                if !matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_)) {
                    return None;
                }
                let u = unwrap_idx_and_cast(self.func, *idx);
                let idx_r = if const_i64(self.func, u) == Some(0) {
                    None
                } else {
                    Some(self.eval(u)?)
                };
                let dst = self.alloc()?;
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
                if let Some(ir) = idx_r {
                    self.consume(u, ir);
                }
                dst
            }
            Op::Cast { val, to, signed } => {
                let src = self.eval(*val)?;
                let dst = self.alloc()?;
                let op = LoweredOp::Cast {
                    dst,
                    src,
                    from: self.func.nodes[*val].ty,
                    to: *to,
                    signed: *signed,
                };
                self.ctx.emit(blk, op, SelectedClass::Scalar64);
                self.consume(*val, src);
                dst
            }
            Op::BitNot(a) => {
                let va = self.eval(*a)?;
                let dst = self.alloc()?;
                let imm = if node.ty == ElemTy::Bool { 1 } else { -1 };
                self.ctx.alu_i(
                    blk,
                    SelectedClass::Scalar64,
                    AluKind::Xor,
                    [dst, va],
                    imm,
                    node.ty,
                );
                self.consume(*a, va);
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
                let lhs = self.eval(*a)?;
                let rhs = if let Op::ConstInt(c) = self.func.nodes[*b].op {
                    MachineOperand::Imm(c)
                } else {
                    MachineOperand::Reg(self.eval(*b)?)
                };
                let dst = self.alloc()?;
                self.ctx
                    .alu(blk, SelectedClass::Scalar64, kind, dst, lhs, rhs, node.ty);
                self.consume(*a, lhs);
                if let MachineOperand::Reg(rb) = rhs {
                    self.consume(*b, rb);
                }
                dst
            }
            Op::Cmp(ck, a, b) => {
                let (va, vb) = (self.eval(*a)?, self.eval(*b)?);
                self.consume(*a, va);
                self.consume(*b, vb);
                let dst = self.alloc()?;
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
                let (vc, vt, vf) = (self.eval(*cond)?, self.eval(*t_val)?, self.eval(*f_val)?);
                let dst = self.alloc()?;
                self.ctx.select(blk, dst, vc, vt, vf, node.ty);
                self.consume(*cond, vc);
                self.consume(*t_val, vt);
                self.consume(*f_val, vf);
                dst
            }
            Op::Project { owner, index } => {
                let Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    ..
                } = &self.func.nodes[*owner].op
                else {
                    return None;
                };
                if branches.len() != 2
                    || !is_pure_passthrough(self.func, &self.func.regions[branches[0]])
                    || !is_pure_passthrough(self.func, &self.func.regions[branches[1]])
                {
                    return None;
                }
                if let Some(b) = const_bool_val(self.func, *pred, self.const_bools, self.aliases) {
                    let (r, res, al) =
                        self.eval_gamma_br(branches, inputs, *index, usize::from(b))?;
                    let dst = self.alloc()?;
                    self.ctx.mov_rr(blk, dst, r);
                    self.consume_with(res, r, &al);
                    dst
                } else {
                    let r_pred = self.eval(*pred)?;
                    let (r0, res0, al0) = self.eval_gamma_br(branches, inputs, *index, 0)?;
                    let (r1, res1, al1) = self.eval_gamma_br(branches, inputs, *index, 1)?;
                    let dst = self.alloc()?;
                    self.ctx.select(blk, dst, r_pred, r1, r0, node.ty);
                    self.consume(*pred, r_pred);
                    self.consume_with(res0, r0, &al0);
                    self.consume_with(res1, r1, &al1);
                    dst
                }
            }
            _ => return None,
        };
        self.cache.insert(nid, out);
        Some(out)
    }
}

impl LowerCtx {
    /// Evaluates a pure root-region expression node into a GPR, caching results.
    pub(super) fn eval_root_expr(
        &mut self,
        func: &Function,
        nid: NodeId,
        blk: usize,
        map: &RegMap,
        cache: &mut BTreeMap<NodeId, PhysReg>,
    ) -> Option<PhysReg> {
        let empty = BTreeMap::new();
        self.eval_expr_in_env(func, nid, blk, map, cache, &empty, None)
    }

    /// Evaluates a pure expression node in `blk` using `cache`, `aliases`,
    /// and optional temporary GPR tracking `allocs`.
    pub(super) fn eval_expr_in_env(
        &mut self,
        func: &Function,
        nid: NodeId,
        blk: usize,
        map: &RegMap,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        aliases: &BTreeMap<NodeId, NodeId>,
        allocs: Option<&mut Vec<PhysReg>>,
    ) -> Option<PhysReg> {
        let empty = BTreeMap::new();
        self.eval_expr_tracked(func, nid, blk, map, cache, aliases, &empty, allocs, None)
    }

    pub(super) fn eval_expr_tracked(
        &mut self,
        func: &Function,
        nid: NodeId,
        blk: usize,
        map: &RegMap,
        cache: &mut BTreeMap<NodeId, PhysReg>,
        aliases: &BTreeMap<NodeId, NodeId>,
        const_bools: &BTreeMap<NodeId, bool>,
        allocs: Option<&mut Vec<PhysReg>>,
        tracker: Option<&mut ExprUseTracker>,
    ) -> Option<PhysReg> {
        let mut ev = ExprEval {
            ctx: self,
            func,
            blk,
            map,
            cache,
            aliases,
            const_bools,
            allocs,
            tracker,
        };
        ev.eval(nid)
    }
}
