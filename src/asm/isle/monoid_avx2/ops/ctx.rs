//! `LowerCtx` register allocator and data-driven instruction emitters for `monoid_avx2`.

use crate::ir::{
    AluKind, CmpKind, ElemTy, Function, MachineOp, MachineOperand, PhysReg, RegClass, RegMap,
    RegionId,
};

use super::super::consts::{
    MAX_SAFE_GPR, MAX_SAFE_VEC, TAG_PACK_OR_SADBW, TAG_VINSERTI128, TAG_VPSHUFB,
};
use super::super::types::LowerCtx;
use crate::asm::isle::{LoweredOp, SelectedClass, UnaryKind, push_lowered_block};

/// Compact instruction script step for data-driven `LowerCtx::emit_steps`.
#[derive(Clone, Copy)]
pub(super) enum CtxStep {
    Alu(
        SelectedClass,
        AluKind,
        PhysReg,
        PhysReg,
        MachineOperand,
        ElemTy,
    ),
    Load(SelectedClass, PhysReg, u8, Option<PhysReg>, i32, ElemTy, u8),
    LoadExtend(
        SelectedClass,
        PhysReg,
        u8,
        Option<PhysReg>,
        i32,
        ElemTy,
        ElemTy,
        u8,
    ),
    Store(SelectedClass, u8, Option<PhysReg>, i32, PhysReg, ElemTy, u8),
    Pack(
        SelectedClass,
        u8,
        u8,
        PhysReg,
        PhysReg,
        PhysReg,
        ElemTy,
        ElemTy,
    ),
    Pshufb(SelectedClass, u8, PhysReg, PhysReg, PhysReg),
    Insert128(PhysReg, PhysReg, PhysReg, u8),
    HReduce(SelectedClass, PhysReg, PhysReg, PhysReg, PhysReg, ElemTy),
    Unary(UnaryKind, PhysReg, PhysReg, ElemTy),
    Cmp(
        SelectedClass,
        CmpKind,
        PhysReg,
        PhysReg,
        MachineOperand,
        ElemTy,
        bool,
    ),
    CmpBr(CmpKind, PhysReg, MachineOperand, usize),
    Jmp(usize),
}

impl LowerCtx {
    /// Creates a new `LowerCtx`, reserving all ABI buffer and root parameter GPRs.
    pub(in super::super) fn new(func: &Function, map: &RegMap) -> Self {
        let (mut used, mut pinned) = (
            [false; MAX_SAFE_GPR as usize],
            [false; MAX_SAFE_GPR as usize],
        );
        let (mut params, mut peak_g) = (Vec::new(), 0usize);
        let mut mark = |r: PhysReg, pin: bool| {
            if r.class == RegClass::Gpr {
                let idx = usize::from(r.index);
                if idx < used.len() {
                    used[idx] = true;
                    if pin {
                        pinned[idx] = true;
                    } else if !params.contains(&r) {
                        params.push(r);
                    }
                }
                peak_g = peak_g.max(idx + 1);
            }
        };
        let (immortal_bufs, root_only_bufs) =
            crate::opt::chordal_ra::classify_buf_len_liveness(func);
        for r in map.buf_regs.values().copied() {
            mark(r, true);
        }
        for (&b, &r) in &map.buf_len_regs {
            let pin = immortal_bufs.contains(&b) || !root_only_bufs.contains(&b);
            mark(r, pin);
        }
        for (i, &arg_id) in func.regions[func.root_region].arguments.iter().enumerate() {
            let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
                || func.nodes[arg_id].ty.is_mem_token();
            if !is_buf && let Some(&r) = map.assignments.get(&arg_id) {
                mark(r, false);
            }
        }
        if crate::asm::isle::regalloc::needs_frame_rbp(func, map.profile) {
            mark(PhysReg::gpr(9), true);
        }
        let fail_param_gprs = params.clone();
        let buf_known_lens = func
            .bufs
            .iter()
            .map(|b| {
                b.known_len()
                    .or((b.lanes > 0).then_some(usize::from(b.lanes)))
                    .map(|k| k as u32)
            })
            .collect();
        Self {
            blocks: Vec::new(),
            used_gprs: used,
            pinned_gprs: pinned,
            param_gprs: params,
            fail_param_gprs,
            buf_known_lens,
            next_v: 0,
            peak_g,
            peak_v: 0,
        }
    }

    pub(super) fn is_reg_pinned_or_param(&self, r: PhysReg) -> bool {
        if r.class != RegClass::Gpr {
            return false;
        }
        let i = usize::from(r.index);
        (i < self.pinned_gprs.len() && self.pinned_gprs[i]) || self.param_gprs.contains(&r)
    }

    pub(super) fn free_gpr(&mut self, r: PhysReg) {
        if r.class == RegClass::Gpr {
            let i = usize::from(r.index);
            if i < self.used_gprs.len() && !self.pinned_gprs[i] && !self.param_gprs.contains(&r) {
                self.used_gprs[i] = false;
            }
        }
    }

    /// Releases scalar parameter GPRs not in `keep` for loop allocation while
    /// preserving `fail_param_gprs` for pre-loop guard-fail blocks.
    pub(super) fn release_scalar_params_except(&mut self, keep: &[PhysReg]) {
        let mut retained = Vec::new();
        for r in std::mem::take(&mut self.param_gprs) {
            if keep.contains(&r) {
                retained.push(r);
            } else {
                self.free_gpr(r);
            }
        }
        self.param_gprs = retained;
    }

    /// Unpins and releases `buf_len_regs` no longer referenced outside the
    /// lowered loop bounds (e.g. `SliceLen` only kept alive by `BoundsCheck`
    /// inside `theta_body`).
    pub(super) fn release_dead_buf_len_gprs(
        &mut self,
        func: &Function,
        map: &RegMap,
        keep: &[PhysReg],
    ) {
        let rbp_needed = crate::asm::isle::regalloc::needs_frame_rbp(func, map.profile);
        for &r in map.buf_len_regs.values() {
            if r.class == RegClass::Gpr
                && !keep.contains(&r)
                && !map.buf_regs.values().any(|&br| br == r)
                && !(rbp_needed && r == PhysReg::gpr(9))
            {
                let i = usize::from(r.index);
                if i < self.pinned_gprs.len() {
                    self.pinned_gprs[i] = false;
                }
                self.free_gpr(r);
            }
        }
    }

    /// Pins `r` into `fail_param_gprs` so disjoint guard-fail blocks preserve it.
    pub(super) fn pin_fail_gpr(&mut self, r: PhysReg) {
        if r.class == RegClass::Gpr && !self.fail_param_gprs.contains(&r) {
            self.fail_param_gprs.push(r);
        }
    }

    /// Resets non-pinned, non-parameter GPR allocations before lowering a
    /// disjoint terminal block (e.g. an early guard-fail return block).
    pub(super) fn reset_for_disjoint_block(&mut self) {
        self.used_gprs.copy_from_slice(&self.pinned_gprs);
        for &r in &self.fail_param_gprs {
            let i = usize::from(r.index);
            if i < self.used_gprs.len() {
                self.used_gprs[i] = true;
            }
        }
    }

    pub(super) fn new_block(&mut self, region: RegionId, align16: bool, header: bool) -> usize {
        push_lowered_block(&mut self.blocks, region, align16, header)
    }

    pub(super) fn alloc_gpr(&mut self) -> Option<PhysReg> {
        let (idx, used) = self.used_gprs.iter_mut().enumerate().find(|(_, u)| !**u)?;
        *used = true;
        self.peak_g = self.peak_g.max(idx + 1);
        Some(PhysReg::gpr(idx as u8))
    }

    pub(super) fn alloc_vec(&mut self) -> Option<PhysReg> {
        if self.next_v >= MAX_SAFE_VEC {
            return None;
        }
        let r = PhysReg::vec(self.next_v);
        self.next_v += 1;
        self.peak_v = self.peak_v.max(usize::from(self.next_v));
        Some(r)
    }

    pub(super) fn emit(&mut self, blk: usize, op: LoweredOp, cls: SelectedClass) {
        self.blocks[blk].emit(op, cls, None);
    }

    pub(super) fn push(&mut self, blk: usize, op: LoweredOp, cls: SelectedClass, wop: MachineOp) {
        self.blocks[blk].push(op, cls, None, wop);
    }

    pub(super) fn mov_op(
        &mut self,
        blk: usize,
        cls: SelectedClass,
        dst: PhysReg,
        src: MachineOperand,
    ) {
        if src == MachineOperand::Reg(dst) {
            return;
        }
        if dst.class == RegClass::Vec
            && let MachineOperand::Reg(s) = src
            && s.class == RegClass::Vec
        {
            self.alu(blk, cls, AluKind::Or, dst, s, src, ElemTy::U64);
            return;
        }
        self.emit(blk, LoweredOp::Mov { dst, src }, cls);
    }

    pub(super) fn mov_rr(&mut self, blk: usize, dst: PhysReg, src: PhysReg) {
        self.mov_op(blk, SelectedClass::Scalar64, dst, MachineOperand::Reg(src));
    }

    pub(super) fn mov_imm(&mut self, blk: usize, dst: PhysReg, imm: i64) {
        self.mov_op(blk, SelectedClass::Scalar64, dst, MachineOperand::Imm(imm));
    }

    pub(super) fn vpmovmskb(&mut self, blk: usize, dst: PhysReg, src: PhysReg) {
        self.mov_op(blk, SelectedClass::VecU8x32, dst, MachineOperand::Reg(src));
    }

    pub(super) fn slice_len(&mut self, blk: usize, dst: PhysReg, buf: u8) {
        if let Some(Some(known)) = self.buf_known_lens.get(usize::from(buf)).copied() {
            self.mov_imm(blk, dst, i64::from(known));
        } else {
            self.blocks[blk].push_slice_len(dst, buf);
        }
    }

    pub(super) fn alu(
        &mut self,
        blk: usize,
        cls: SelectedClass,
        kind: AluKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        elem_ty: ElemTy,
    ) {
        let w = if cls.is_vec() {
            elem_ty.bits().max(8)
        } else {
            elem_ty.bits().max(32)
        };
        self.blocks[blk].push_alu(cls, kind, dst, lhs, rhs, elem_ty, w);
    }

    pub(super) fn alu_seq(
        &mut self,
        blk: usize,
        cls: SelectedClass,
        elem_ty: ElemTy,
        steps: &[(AluKind, PhysReg, PhysReg, MachineOperand)],
    ) {
        for &(k, d, l, r) in steps {
            self.alu(blk, cls, k, d, l, r, elem_ty);
        }
    }

    pub(super) fn cmp(
        &mut self,
        blk: usize,
        cls: SelectedClass,
        kind: CmpKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        elem_ty: ElemTy,
        mask_only: bool,
    ) {
        let op = LoweredOp::Cmp {
            kind,
            dst,
            lhs,
            rhs,
            elem_ty,
            mask_only,
        };
        self.emit(blk, op, cls);
    }

    pub(super) fn select(
        &mut self,
        blk: usize,
        dst: PhysReg,
        cond: PhysReg,
        t_val: PhysReg,
        f_val: PhysReg,
        elem_ty: ElemTy,
    ) {
        let op = LoweredOp::Select {
            dst,
            cond,
            t_val,
            f_val,
            elem_ty,
            cond_is_mask: false,
        };
        self.emit(blk, op, SelectedClass::Scalar64);
    }

    pub(super) fn bcast(
        &mut self,
        blk: usize,
        cls: SelectedClass,
        dst: PhysReg,
        src: MachineOperand,
        elem_ty: ElemTy,
        lanes: u8,
    ) {
        self.blocks[blk].push_broadcast(cls, dst, src, elem_ty, lanes, None);
    }

    pub(super) fn bcast_seq(
        &mut self,
        blk: usize,
        cls: SelectedClass,
        elem_ty: ElemTy,
        lanes: u8,
        steps: &[(PhysReg, MachineOperand)],
    ) {
        for &(d, s) in steps {
            self.bcast(blk, cls, d, s, elem_ty, lanes);
        }
    }

    pub(super) fn vzeroupper(&mut self, blk: usize) {
        self.blocks[blk].push_vzeroupper();
    }

    pub(super) fn branch_if(&mut self, blk: usize, cond: PhysReg, inv: bool, tgt: usize) -> usize {
        let idx = self.blocks[blk].instrs.len();
        let op = LoweredOp::BranchIf {
            cond,
            invert: inv,
            target_block: tgt,
        };
        self.emit(blk, op, SelectedClass::Scalar64);
        idx
    }

    pub(super) fn patch_branch_target(&mut self, blk: usize, idx: usize, new_tgt: usize) -> bool {
        let Some(ins) = self.blocks.get_mut(blk).and_then(|b| b.instrs.get_mut(idx)) else {
            return false;
        };
        let op_tgt = match &mut ins.op {
            LoweredOp::BranchIf { target_block, .. }
            | LoweredOp::CmpBranch { target_block, .. }
            | LoweredOp::Jump { target_block } => target_block,
            _ => return false,
        };
        let wop_tgt = match &mut ins.witness_op {
            MachineOp::BranchIf { target_block, .. }
            | MachineOp::CmpBranch { target_block, .. }
            | MachineOp::Jump { target_block } => target_block,
            _ => return false,
        };
        *op_tgt = new_tgt;
        *wop_tgt = new_tgt;
        true
    }

    pub(super) fn jmp(&mut self, b: usize, t: usize) {
        self.blocks[b].push_jmp(t);
    }

    pub(super) fn cbr_i(&mut self, b: usize, k: CmpKind, l: PhysReg, v: i64, t: usize) {
        self.blocks[b].push_cmp_br(k, l, MachineOperand::Imm(v), t);
    }

    pub(super) fn cbr_r(&mut self, b: usize, k: CmpKind, l: PhysReg, r: PhysReg, t: usize) {
        self.blocks[b].push_cmp_br(k, l, MachineOperand::Reg(r), t);
    }

    pub(super) fn alu_i(
        &mut self,
        b: usize,
        c: SelectedClass,
        k: AluKind,
        r: [PhysReg; 2],
        v: i64,
        ty: ElemTy,
    ) {
        self.alu(b, c, k, r[0], r[1], MachineOperand::Imm(v), ty);
    }

    pub(super) fn alu_r(
        &mut self,
        b: usize,
        c: SelectedClass,
        k: AluKind,
        r: [PhysReg; 3],
        ty: ElemTy,
    ) {
        self.alu(b, c, k, r[0], r[1], MachineOperand::Reg(r[2]), ty);
    }

    pub(super) fn ret(&mut self, blk: usize, vals: Vec<PhysReg>) {
        self.blocks[blk].push_ret(vals);
    }

    pub(super) fn emit_steps(&mut self, blk: usize, steps: &[CtxStep]) {
        for &s in steps {
            match s {
                CtxStep::Alu(c, k, d, l, r, t) => self.alu(blk, c, k, d, l, r, t),
                CtxStep::Load(c, d, b, i, dp, t, vl) => {
                    self.blocks[blk].push_load(c, d, b, i, dp, t, vl, None);
                }
                CtxStep::LoadExtend(c, dst, buf, idx, disp, src_ty, dst_ty, lanes) => {
                    let op = LoweredOp::LoadExtend {
                        dst,
                        buf,
                        idx,
                        disp,
                        src_ty,
                        dst_ty,
                        lanes,
                    };
                    self.emit(blk, op, c);
                }
                CtxStep::Store(c, b, i, dp, s, t, vl) => {
                    self.blocks[blk].push_store(c, b, i, dp, s, t, vl, None);
                }
                CtxStep::Pack(c, opc, l, dst, lhs, rhs, src_ty, dst_ty) => {
                    let mut mask = [0u8; 32];
                    (mask[0], mask[1], mask[2]) = (opc, TAG_PACK_OR_SADBW, l & 1);
                    let lop = LoweredOp::Shuffle {
                        dst,
                        lhs,
                        rhs,
                        mask,
                        lanes: c.lanes(),
                    };
                    let mop = MachineOp::SimdPack {
                        dst,
                        lhs,
                        rhs,
                        src_ty,
                        dst_ty,
                        saturating: false,
                    };
                    self.push(blk, lop, c, mop);
                }
                CtxStep::Pshufb(c, l, dst, lhs, rhs) => {
                    let mut mask = [0u8; 32];
                    (mask[1], mask[2]) = (TAG_VPSHUFB, l & 1);
                    self.emit(
                        blk,
                        LoweredOp::Shuffle {
                            dst,
                            lhs,
                            rhs,
                            mask,
                            lanes: c.lanes(),
                        },
                        c,
                    );
                }
                CtxStep::Insert128(dst, lhs, rhs, imm8) => {
                    let mut mask = [0u8; 32];
                    (mask[0], mask[1]) = (imm8, TAG_VINSERTI128);
                    let op = LoweredOp::Shuffle {
                        dst,
                        lhs,
                        rhs,
                        mask,
                        lanes: 32,
                    };
                    self.emit(blk, op, SelectedClass::VecU8x32);
                }
                CtxStep::HReduce(c, dst, src, tmp, tmp2, elem_ty) => {
                    let op = LoweredOp::SimdHReduceSum {
                        dst,
                        src,
                        tmp,
                        tmp2,
                        elem_ty,
                    };
                    self.emit(blk, op, c);
                }
                CtxStep::Unary(op, dst, src, elem_ty) => {
                    let cls = if elem_ty.bits() <= 32 {
                        SelectedClass::Scalar32
                    } else {
                        SelectedClass::Scalar64
                    };
                    self.emit(
                        blk,
                        LoweredOp::Unary {
                            op,
                            dst,
                            src,
                            elem_ty,
                        },
                        cls,
                    );
                }
                CtxStep::Cmp(c, k, d, l, r, t, m) => self.cmp(blk, c, k, d, l, r, t, m),
                CtxStep::CmpBr(k, l, r, t) => self.blocks[blk].push_cmp_br(k, l, r, t),
                CtxStep::Jmp(t) => self.blocks[blk].push_jmp(t),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ElemTy, Function, Op};

    fn dummy_ctx() -> LowerCtx {
        let mut func = Function::new("patch_branch_target_test");
        let root = func.root_region;
        let ret_val = func.push_node(root, ElemTy::I32, Op::ConstInt(0));
        func.regions[root].results = vec![ret_val];
        func.return_tys = vec![ElemTy::I32];
        let map = RegMap::default();
        let mut ctx = LowerCtx::new(&func, &map);
        let b0 = ctx.new_block(root, false, false);
        let b1 = ctx.new_block(root, false, false);
        let b2 = ctx.new_block(root, false, false);
        assert_eq!((b0, b1, b2), (0, 1, 2));
        ctx
    }

    #[test]
    fn patch_branch_target_positive_and_fail_closed_negative() {
        let mut ctx = dummy_ctx();
        let r0 = PhysReg::gpr(0);
        let br_idx = ctx.branch_if(0, r0, false, 1);
        ctx.cbr_i(0, CmpKind::Ult, r0, 16, 1);
        let cbr_idx = ctx.blocks[0].instrs.len() - 1;
        ctx.jmp(0, 1);
        let jmp_idx = ctx.blocks[0].instrs.len() - 1;
        ctx.mov_imm(0, r0, 42);
        let mov_idx = ctx.blocks[0].instrs.len() - 1;

        assert!(ctx.patch_branch_target(0, br_idx, 2));
        assert!(matches!(
            ctx.blocks[0].instrs[br_idx].op,
            LoweredOp::BranchIf {
                target_block: 2,
                ..
            }
        ));
        assert!(matches!(
            ctx.blocks[0].instrs[br_idx].witness_op,
            MachineOp::BranchIf {
                target_block: 2,
                ..
            }
        ));

        assert!(ctx.patch_branch_target(0, cbr_idx, 2));
        assert!(matches!(
            ctx.blocks[0].instrs[cbr_idx].op,
            LoweredOp::CmpBranch {
                target_block: 2,
                ..
            }
        ));
        assert!(matches!(
            ctx.blocks[0].instrs[cbr_idx].witness_op,
            MachineOp::CmpBranch {
                target_block: 2,
                ..
            }
        ));

        assert!(ctx.patch_branch_target(0, jmp_idx, 2));
        assert!(matches!(
            ctx.blocks[0].instrs[jmp_idx].op,
            LoweredOp::Jump { target_block: 2 }
        ));
        assert!(matches!(
            ctx.blocks[0].instrs[jmp_idx].witness_op,
            MachineOp::Jump { target_block: 2 }
        ));

        // Negative fail-closed knockouts: non-branch op, desynced witness_op, OOB blk/idx.
        let mov_before = ctx.blocks[0].instrs[mov_idx].clone();
        assert!(!ctx.patch_branch_target(0, mov_idx, 2));
        assert_eq!(ctx.blocks[0].instrs[mov_idx], mov_before);
        assert!(!ctx.patch_branch_target(0, 99, 2));
        assert!(!ctx.patch_branch_target(99, 0, 2));

        ctx.push(
            0,
            LoweredOp::Jump { target_block: 1 },
            SelectedClass::Scalar64,
            MachineOp::NopMarker,
        );
        let desync_idx = ctx.blocks[0].instrs.len() - 1;
        assert!(!ctx.patch_branch_target(0, desync_idx, 2));
        assert!(matches!(
            ctx.blocks[0].instrs[desync_idx].op,
            LoweredOp::Jump { target_block: 1 }
        ));
    }
}
