//! Low-level `x86_64` REX, VEX, EVEX, ModR/M, SIB, and branch-patch encoding primitives.

use crate::asm::backend_common::{begin_witness_block_x86, mal_bin, record_witness_insn};
use crate::asm::isle::{LoweredFunction, SelectedClass};
use crate::ir::{
    BlockLoweringWitness, CmpKind, DangerSignal, ElemTy, MachineOp, MachineOperand, NodeId,
    PhysReg, RegClass,
};

/// Stack-allocated fixed-capacity buffer for a single encoded x86_64 instruction.
#[derive(Clone, Copy)]
pub(super) struct EncodedInsn {
    bytes: [u8; 16],
    len: u8,
}

impl EncodedInsn {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            bytes: [0u8; 16],
            len: 0,
        }
    }

    #[inline]
    pub(super) fn push(&mut self, b: u8) {
        let idx = usize::from(self.len);
        self.bytes[idx] = b;
        self.len += 1;
    }

    #[inline]
    pub(super) fn extend(&mut self, slice: &[u8]) {
        let start = usize::from(self.len);
        let end = start + slice.len();
        self.bytes[start..end].copy_from_slice(slice);
        self.len = end as u8;
    }
}

impl std::ops::Deref for EncodedInsn {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

pub(super) const RAX: u8 = 0;
pub(super) const RCX: u8 = 1;
pub(super) const RDX: u8 = 2;
pub(super) const RBX: u8 = 3;
pub(super) const RSP: u8 = 4;
pub(super) const RBP: u8 = 5;
pub(super) const RSI: u8 = 6;
pub(super) const RDI: u8 = 7;
pub(super) const R8: u8 = 8;
pub(super) const R9: u8 = 9;
pub(super) const R10: u8 = 10;
pub(super) const R11: u8 = 11;
pub(super) const R12: u8 = 12;
pub(super) const R13: u8 = 13;
pub(super) const R14: u8 = 14;
pub(super) const R15: u8 = 15;

pub(super) const fn vec_vex_l(lf: &LoweredFunction, class: SelectedClass) -> u8 {
    let bits = match lf.packed_info {
        Some(p) => {
            let (a, b) = (p.class.lane_bits(), class.lane_bits());
            (p.lanes as usize) * (if a > b { a } else { b } as usize)
        }
        None => (class.lanes() as usize) * (class.lane_bits() as usize),
    };
    if bits > 128 { 1 } else { 0 }
}

const X86_GPR_TABLE: [u8; 14] = [
    RAX, RCX, RDX, RSI, RDI, R8, R9, R10, RBX, RBP, R12, R13, R14, R15,
];
pub(super) const X86_ABI_ARGS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];
pub(super) const X86_CALLEE_SAVED: [u8; 6] = [RBX, RBP, R12, R13, R14, R15];

pub(super) const fn map_gpr(reg: PhysReg) -> u8 {
    X86_GPR_TABLE[(reg.index as usize) % X86_GPR_TABLE.len()]
}

pub(super) const fn map_vec(reg: PhysReg, max_vecs: u8) -> u8 {
    reg.index % max_vecs
}

pub(super) const fn rex_byte(w: bool, reg: u8, idx: u8, base: u8) -> u8 {
    0x40 | (if w { 8 } else { 0 })
        | (((reg >> 3) & 1) << 2)
        | (((idx >> 3) & 1) << 1)
        | ((base >> 3) & 1)
}

pub(super) const fn modrm(md: u8, reg: u8, rm: u8) -> u8 {
    ((md & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
}

pub(super) const fn sib(scale: u8, idx: u8, base: u8) -> u8 {
    ((scale & 3) << 6) | ((idx & 7) << 3) | (base & 7)
}

const fn vex3_bytes(r: u8, x: u8, b: u8, map: u8, w: u8, vvvv: u8, l: u8, pp: u8) -> [u8; 3] {
    let b1 = ((!r & 1) << 7) | ((!x & 1) << 6) | ((!b & 1) << 5) | (map & 0x1F);
    let b2 = ((w & 1) << 7) | ((!vvvv & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3);
    [0xC4, b1, b2]
}

pub(super) fn emit_vex_alu_mem_scaled(
    buf: &mut Vec<u8>,
    opc: u8,
    dst: u8,
    vvvv: u8,
    base: u8,
    idx: Option<(u8, u8)>,
    disp: i32,
    l256: bool,
) {
    let (l, idx_hi, base_hi, dst_hi) = (
        u8::from(l256),
        idx.map_or(0, |(i, _)| (i >> 3) & 1),
        (base >> 3) & 1,
        (dst >> 3) & 1,
    );
    let bytes = if idx_hi == 0 && base_hi == 0 {
        let b1 = ((!dst_hi & 1) << 7) | ((!vvvv & 0x0F) << 3) | ((l & 1) << 2) | 1;
        X86Builder::encode_mem(&[0xC5, b1], &[opc], dst, base, idx, disp, false)
    } else {
        let p = vex3_bytes(dst_hi, idx_hi, base_hi, 1, 0, vvvv, l, 1);
        X86Builder::encode_mem(&p, &[opc], dst, base, idx, disp, false)
    };
    buf.extend_from_slice(&bytes);
}

pub fn emit_vex_alu_mem(
    buf: &mut Vec<u8>,
    opc: u8,
    dst: u8,
    vvvv: u8,
    base: u8,
    idx: Option<u8>,
    disp: i32,
    l256: bool,
) {
    emit_vex_alu_mem_scaled(buf, opc, dst, vvvv, base, idx.map(|i| (i, 0)), disp, l256);
}

#[must_use]
pub const fn evex4_bytes(
    reg: u8,
    idx: u8,
    base: u8,
    vvvv: u8,
    is_reg_rm: bool,
    map: u8,
    w: u8,
    pp: u8,
    ll: u8,
) -> [u8; 4] {
    let (r, r2, b, v2) = (
        (reg >> 3) & 1,
        (reg >> 4) & 1,
        (base >> 3) & 1,
        (vvvv >> 4) & 1,
    );
    let x = if is_reg_rm {
        (base >> 4) & 1
    } else {
        (idx >> 3) & 1
    };
    let p0 = ((!r & 1) << 7) | ((!x & 1) << 6) | ((!b & 1) << 5) | ((!r2 & 1) << 4) | (map & 3);
    let p1 = ((w & 1) << 7) | ((!vvvv & 0xF) << 3) | 0x04 | (pp & 3);
    let p2 = ((ll & 3) << 5) | ((!v2 & 1) << 3);
    [0x62, p0, p1, p2]
}

pub(super) fn count_abi_args(lf: &LoweredFunction) -> usize {
    let mut count = 0usize;
    for b_id in 0..lf.buf_count {
        count += usize::from(lf.reg_map.buf_regs.contains_key(&(b_id as u8)));
        count += usize::from(lf.buf_dyn_len.get(b_id).copied().unwrap_or(false));
    }
    count
        + lf.scalar_param_regs
            .iter()
            .filter(|r| r.class == RegClass::Gpr)
            .count()
}

pub(super) fn collect_callee_saved(lf: &LoweredFunction, has_stack_args: bool) -> Vec<u8> {
    let mut used_mask = 0u16;
    let mut rec = |pr: PhysReg| {
        if pr.class == RegClass::Gpr {
            let hw = map_gpr(pr);
            if X86_CALLEE_SAVED.contains(&hw) && !(has_stack_args && hw == RBP) {
                used_mask |= 1u16 << hw;
            }
        }
    };
    for &r in lf
        .reg_map
        .assignments
        .values()
        .chain(lf.reg_map.buf_regs.values())
        .chain(lf.reg_map.buf_len_regs.values())
        .chain(lf.reg_map.callee_saved.iter())
    {
        rec(r);
    }
    for b in &lf.blocks {
        for i in &b.instrs {
            if let MachineOp::Mov { dst, .. }
            | MachineOp::Alu { dst, .. }
            | MachineOp::Load { dst, .. }
            | MachineOp::SpillLoad { dst, .. }
            | MachineOp::Cmp { dst, .. }
            | MachineOp::Select { dst, .. }
            | MachineOp::BarrettMulShift { dst, .. }
            | MachineOp::MersenneFold { dst, .. }
            | MachineOp::SimdFma { dst, .. }
            | MachineOp::StackArgLoad { dst, .. }
            | MachineOp::HostBarrier { dst: Some(dst), .. } = i.witness_op
            {
                rec(dst);
            }
            if let MachineOp::SimdShuffle { rhs, .. } = i.witness_op {
                rec(rhs);
            }
        }
    }
    let mut callee_used = Vec::with_capacity(used_mask.count_ones() as usize);
    for hw in 0..16u8 {
        if (used_mask & (1u16 << hw)) != 0 {
            callee_used.push(hw);
        }
    }
    callee_used
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ConstPoolEntry {
    pub(super) align: usize,
    pub(super) bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ConstPoolPatch {
    pub(super) disp_off: usize,
    pub(super) next_ip: usize,
    pub(super) entry_idx: usize,
}

#[derive(Default)]
pub(super) struct X86Builder {
    pub(super) code: Vec<u8>,
    pub(super) blocks: Vec<BlockLoweringWitness>,
    pub(super) cur_block_idx: Option<usize>,
    pub(super) insns: usize,
    pub(super) used_ymm: bool,
    pub(super) used_avx512: bool,
    pub(super) jcc_patches: Vec<(usize, usize, usize)>,
    pub(super) const_pool: Vec<ConstPoolEntry>,
    pub(super) const_pool_patches: Vec<ConstPoolPatch>,
    pub(super) const_pool_len: usize,
    pub(super) max_vecs: u8,
    pub(super) allow_vex2_mem: bool,
}

impl X86Builder {
    pub(super) fn new(max_vecs: u8) -> Self {
        Self {
            max_vecs,
            ..Self::default()
        }
    }

    pub(super) fn begin_block(
        &mut self,
        block_id: usize,
        region: usize,
        align16: bool,
        is_loop_header: bool,
    ) {
        let align_bytes = if is_loop_header {
            32
        } else if align16 {
            16
        } else {
            0
        };
        begin_witness_block_x86(
            &mut self.code,
            &mut self.blocks,
            &mut self.cur_block_idx,
            block_id,
            region,
            align_bytes,
        );
    }

    pub(super) fn emit_raw_insn(&mut self, bytes: &[u8], op: MachineOp, sn: Option<NodeId>) {
        record_witness_insn(
            &mut self.code,
            &mut self.blocks,
            self.cur_block_idx,
            &mut self.insns,
            bytes,
            op,
            sn,
        );
    }

    pub(super) fn raw(&mut self, bytes: &[u8], wop: &MachineOp, sn: Option<NodeId>) {
        self.emit_raw_insn(bytes, wop.clone(), sn);
    }

    pub(super) fn noop(&mut self, bytes: &[u8]) {
        self.emit_raw_insn(bytes, MachineOp::NopMarker, None);
    }

    pub(super) fn op_rr(
        &mut self,
        w: bool,
        opc: u8,
        r: u8,
        rm: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.raw(&[rex_byte(w, r, 0, rm), opc, modrm(3, r, rm)], wop, sn);
    }

    pub(super) fn op_rr2(
        &mut self,
        w: bool,
        o0: u8,
        o1: u8,
        r: u8,
        rm: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.raw(&[rex_byte(w, r, 0, rm), o0, o1, modrm(3, r, rm)], wop, sn);
    }

    pub(super) fn opt_rr(
        &mut self,
        w: bool,
        opc: u8,
        r: u8,
        rm: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        if w || r >= 8 || rm >= 8 {
            self.op_rr(w, opc, r, rm, wop, sn);
        } else {
            self.raw(&[opc, modrm(3, r, rm)], wop, sn);
        }
    }

    pub(super) fn shift64_ri(
        &mut self,
        sub: u8,
        rm: u8,
        imm: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.raw(
            &[rex_byte(true, 0, 0, rm), 0xC1, modrm(3, sub, rm), imm],
            wop,
            sn,
        );
    }

    pub(super) fn alu_rsp(&mut self, is_sub: bool, bytes: u32) {
        if bytes == 0 {
            return;
        }
        let mod_b = if is_sub { 0xEC } else { 0xC4 };
        if let Ok(imm8) = i8::try_from(bytes) {
            self.noop(&[0x48, 0x83, mod_b, imm8 as u8]);
        } else {
            let b = bytes.to_le_bytes();
            self.noop(&[0x48, 0x81, mod_b, b[0], b[1], b[2], b[3]]);
        }
    }

    pub(super) fn emit_mov_rr(&mut self, dst: u8, src: u8, w_op: MachineOp, sn: Option<NodeId>) {
        if dst != src {
            self.emit_raw_insn(
                &[rex_byte(true, src, 0, dst), 0x89, modrm(3, src, dst)],
                w_op,
                sn,
            );
        }
    }

    pub(super) fn emit_parallel_gpr_moves(
        &mut self,
        moves: &[(u8, u8)],
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        let mut pending: Vec<(u8, u8)> = moves.iter().copied().filter(|&(d, s)| d != s).collect();
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _)| pending.iter().all(|&(_, s)| s != d))
            {
                let (d, s) = pending.remove(pos);
                self.emit_mov_rr(d, s, w_op.clone(), sn);
            } else {
                let (_, s0) = pending[0];
                self.emit_mov_rr(R11, s0, w_op.clone(), sn);
                for (_, s) in &mut pending {
                    if *s == s0 {
                        *s = R11;
                    }
                }
            }
        }
    }

    pub(super) fn emit_parallel_vec_moves(&mut self, moves: &[(u8, u8)], sn: Option<NodeId>) {
        let sc = self.max_vecs - 1;
        let mut pending: Vec<(u8, u8)> = moves.iter().copied().filter(|&(d, s)| d != s).collect();
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _)| pending.iter().all(|&(_, s)| s != d))
            {
                let (d, s) = pending.remove(pos);
                let wop = MachineOp::Mov {
                    dst: PhysReg::vec(d),
                    src: MachineOperand::Reg(PhysReg::vec(s)),
                };
                self.emit_vex_rrr(1, 0, 0, 0, 0x10, d, 0, s, wop, sn);
            } else {
                let (_, s0) = pending[0];
                let wop = MachineOp::Mov {
                    dst: PhysReg::vec(sc),
                    src: MachineOperand::Reg(PhysReg::vec(s0)),
                };
                self.emit_vex_rrr(1, 0, 0, 0, 0x10, sc, 0, s0, wop, sn);
                for (_, s) in &mut pending {
                    if *s == s0 {
                        *s = sc;
                    }
                }
            }
        }
    }

    pub(super) fn emit_abi_arg_setup(&mut self, lf: &LoweredFunction) {
        let (mut abi_idx, mut xmm_idx, mut moves, mut vec_moves, mut stack_loads) =
            (0usize, 0usize, Vec::new(), Vec::new(), Vec::new());
        let mut rec = |pr: PhysReg, idx: usize| {
            if let Some(&abi_r) = X86_ABI_ARGS.get(idx) {
                moves.push((map_gpr(pr), abi_r));
            } else {
                stack_loads.push((pr, idx as u16));
            }
        };
        for b_id in 0..lf.buf_count {
            if let Some(&pr) = lf.reg_map.buf_regs.get(&(b_id as u8)) {
                rec(pr, abi_idx);
                abi_idx += 1;
            }
            if lf.buf_dyn_len.get(b_id).copied().unwrap_or(false) {
                if let Some(&len_pr) = lf.reg_map.buf_len_regs.get(&(b_id as u8)) {
                    rec(len_pr, abi_idx);
                }
                abi_idx += 1;
            }
        }
        let mut norm_gprs = Vec::new();
        for (s_idx, &pr) in lf.scalar_param_regs.iter().enumerate() {
            if pr.class == RegClass::Gpr {
                rec(pr, abi_idx);
                abi_idx += 1;
                if let Some(&ty) = lf.scalar_param_tys.get(s_idx)
                    && matches!(
                        ty,
                        ElemTy::I8
                            | ElemTy::U8
                            | ElemTy::I16
                            | ElemTy::U16
                            | ElemTy::I32
                            | ElemTy::U32
                            | ElemTy::Bool
                    )
                    && !(matches!(ty, ElemTy::I32 | ElemTy::U32)
                        && super::scalar_ops::scalar_param_only_used_in_32bit_broadcast(lf, pr))
                {
                    norm_gprs.push((pr, ty));
                }
            } else if pr.class == RegClass::Vec && xmm_idx < 8 {
                vec_moves.push((map_vec(pr, self.max_vecs), xmm_idx as u8));
                xmm_idx += 1;
            }
        }
        self.emit_parallel_gpr_moves(&moves, MachineOp::NopMarker, None);
        self.emit_parallel_vec_moves(&vec_moves, None);
        for (pr, arg_index) in stack_loads {
            let disp = 16i32 + 8 * (i32::from(arg_index) - 6);
            let bytes = Self::encode_mem(&[], &[0x8B], map_gpr(pr), RBP, None, disp, true);
            self.emit_raw_insn(&bytes, MachineOp::StackArgLoad { dst: pr, arg_index }, None);
        }
        for (pr, ty) in norm_gprs {
            let wop = MachineOp::Mov {
                dst: pr,
                src: MachineOperand::Reg(pr),
            };
            if ty == ElemTy::Bool {
                self.emit_normalize_elem_ty(map_gpr(pr), ElemTy::U8, wop.clone(), None);
            }
            self.emit_normalize_elem_ty(map_gpr(pr), ty, wop, None);
        }
    }

    pub(super) fn emit_vec_mov(
        &mut self,
        class: SelectedClass,
        dst: PhysReg,
        src: MachineOperand,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let vd = map_vec(dst, self.max_vecs);
        match src {
            MachineOperand::Reg(s) if s.class == RegClass::Vec => {
                let vs = map_vec(s, self.max_vecs);
                if vd != vs {
                    self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vs, wop, sn);
                }
            }
            MachineOperand::Reg(s) if s.class == RegClass::Gpr => {
                let w = u8::from(matches!(
                    class,
                    SelectedClass::Scalar64 | SelectedClass::VecI64x4
                ));
                self.emit_vex_rrr(1, 1, 0, w, 0x6E, vd, 0, map_gpr(s), wop, sn);
            }
            MachineOperand::Imm(0) => self.v66(0, 0xEF, vd, vd, vd, &wop, sn),
            MachineOperand::Imm(c) => {
                self.emit_mov_imm64(R11, c, wop.clone(), sn);
                self.emit_vex_rrr(1, 1, 0, 0, 0x6E, vd, 0, R11, wop, sn);
            }
            _ => {}
        }
    }

    pub(super) fn emit_scalar_f32_cmp(
        &mut self,
        kind: CmpKind,
        dst: PhysReg,
        lhs: PhysReg,
        rhs: MachineOperand,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (d, vl, sc) = (map_gpr(dst), map_vec(lhs, self.max_vecs), self.max_vecs - 1);
        let vr = match rhs {
            MachineOperand::Reg(r) => map_vec(r, self.max_vecs),
            MachineOperand::Imm(0) => {
                self.v66(0, 0xEF, sc, sc, sc, &wop, sn);
                sc
            }
            MachineOperand::Imm(c) => {
                self.emit_mov_imm64(R11, c, wop.clone(), sn);
                self.emit_vex_rrr(1, 1, 0, 0, 0x6E, sc, 0, R11, wop.clone(), sn);
                sc
            }
            _ => sc,
        };
        let (va, vb) = match kind {
            CmpKind::Lt | CmpKind::Le | CmpKind::Ult | CmpKind::Ule => (vr, vl),
            _ => (vl, vr),
        };
        self.emit_vex_rrr(1, 0, 0, 0, 0x2E, va, 0, vb, wop.clone(), sn);
        let setcc_movzx = |s: &mut Self, cc: u8, reg: u8| {
            if reg >= 4 {
                s.raw(
                    &[rex_byte(false, 0, 0, reg), 0x0F, cc, modrm(3, 0, reg)],
                    &wop,
                    sn,
                );
            } else {
                s.raw(&[0x0F, cc, modrm(3, 0, reg)], &wop, sn);
            }
            s.op_rr2(true, 0x0F, 0xB6, reg, reg, &wop, sn);
        };
        match kind {
            CmpKind::Lt | CmpKind::Gt | CmpKind::Ult | CmpKind::Ugt => setcc_movzx(self, 0x97, d),
            CmpKind::Le | CmpKind::Ge | CmpKind::Ule | CmpKind::Uge => setcc_movzx(self, 0x93, d),
            CmpKind::Eq => {
                setcc_movzx(self, 0x94, d);
                setcc_movzx(self, 0x9B, R11);
                self.op_rr(true, 0x21, R11, d, &wop, sn);
            }
            CmpKind::Ne => {
                setcc_movzx(self, 0x95, d);
                setcc_movzx(self, 0x9A, R11);
                self.op_rr(true, 0x09, R11, d, &wop, sn);
            }
        }
    }

    pub(super) fn emit_vec_gpr_select(
        &mut self,
        dst: PhysReg,
        cond: PhysReg,
        t_val: PhysReg,
        f_val: PhysReg,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (vd, c, vt, vf) = (
            map_vec(dst, self.max_vecs),
            map_gpr(cond),
            map_vec(t_val, self.max_vecs),
            map_vec(f_val, self.max_vecs),
        );
        let vlen = |rm: u8| if rm < 8 { 4u8 } else { 5u8 };
        if vd == vt && vd == vf {
            self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vt, wop, sn);
        } else if vd == vf {
            self.op_rr(true, 0x85, c, c, &wop, sn);
            self.raw(&[0x74, vlen(vt)], &wop, sn);
            self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vt, wop, sn);
        } else if vd == vt {
            self.op_rr(true, 0x85, c, c, &wop, sn);
            self.raw(&[0x75, vlen(vf)], &wop, sn);
            self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vf, wop, sn);
        } else {
            self.op_rr(true, 0x85, c, c, &wop, sn);
            self.raw(&[0x74, vlen(vt) + 2], &wop, sn);
            self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vt, wop.clone(), sn);
            self.raw(&[0xEB, vlen(vf)], &wop, sn);
            self.emit_vex_rrr(1, 0, 0, 0, 0x10, vd, 0, vf, wop, sn);
        }
    }

    pub(super) fn emit_fma_op(
        &mut self,
        lf: &LoweredFunction,
        class: SelectedClass,
        dst: PhysReg,
        a: PhysReg,
        b: PhysReg,
        c: PhysReg,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (vd, va, vb, vc) = (
            map_vec(dst, self.max_vecs),
            map_vec(a, self.max_vecs),
            map_vec(b, self.max_vecs),
            map_vec(c, self.max_vecs),
        );
        let is_scalar_f32 = class == SelectedClass::Scalar32;
        let is_evex = matches!(class, SelectedClass::VecF32x16)
            || lf.profile == crate::ir::ArchProfile::X86_64Avx512;
        let l = u8::from(!is_scalar_f32);
        let (eff_a, eff_b) = if vd != vc && (vd == va || vd == vb) {
            let sc = self.max_vecs - 1;
            if is_evex {
                self.emit_evex_rrr(1, 0, 0, 0x10, sc, 0, vd, wop.clone(), sn);
            } else {
                self.emit_vex_rrr(1, 0, l, 0, 0x10, sc, 0, vd, wop.clone(), sn);
            }
            (
                if vd == va { sc } else { va },
                if vd == vb { sc } else { vb },
            )
        } else {
            (va, vb)
        };
        if is_evex {
            if vd != vc {
                self.emit_evex_rrr(1, 0, 0, 0x28, vd, 0, vc, wop.clone(), sn);
            }
            self.emit_evex_rrr(2, 1, 0, 0xB8, vd, eff_a, eff_b, wop, sn);
        } else {
            if vd != vc {
                self.emit_vex_rrr(1, 0, l, 0, 0x10, vd, 0, vc, wop.clone(), sn);
            }
            let opc = if is_scalar_f32 { 0xB9 } else { 0xB8 };
            self.emit_vex_rrr(2, 1, l, 0, opc, vd, eff_a, eff_b, wop, sn);
        }
    }

    pub(super) fn emit_ret_vals(&mut self, vals: &[PhysReg], wop: &MachineOp) {
        if vals.len() >= 2 && vals[0].class == RegClass::Vec && vals[1].class == RegClass::Vec {
            let (v0, v1) = (
                map_vec(vals[0], self.max_vecs),
                map_vec(vals[1], self.max_vecs),
            );
            self.emit_vex_rrr(1, 0, 0, 0, 0x14, 0, v0, v1, wop.clone(), None);
        } else if vals.len() >= 2
            && vals[0].class == RegClass::Gpr
            && vals[1].class == RegClass::Gpr
        {
            let (v0, v1) = (map_gpr(vals[0]), map_gpr(vals[1]));
            if v0 == RDX && v1 == RAX {
                self.emit_mov_rr(R11, v1, MachineOp::NopMarker, None);
                self.emit_mov_rr(RAX, v0, MachineOp::NopMarker, None);
                self.emit_mov_rr(RDX, R11, MachineOp::NopMarker, None);
            } else if v1 == RAX {
                self.emit_mov_rr(RDX, v1, MachineOp::NopMarker, None);
                self.emit_mov_rr(RAX, v0, MachineOp::NopMarker, None);
            } else {
                self.emit_mov_rr(RAX, v0, MachineOp::NopMarker, None);
                self.emit_mov_rr(RDX, v1, MachineOp::NopMarker, None);
            }
        } else {
            for &v in vals.iter().take(2) {
                if v.class == RegClass::Gpr {
                    self.emit_mov_rr(RAX, map_gpr(v), MachineOp::NopMarker, None);
                } else {
                    let vv = map_vec(v, self.max_vecs);
                    if vv != 0 {
                        self.emit_vex_rrr(1, 0, 0, 0, 0x10, 0, 0, vv, wop.clone(), None);
                    }
                }
            }
        }
    }

    pub(super) fn emit_mov_imm64(
        &mut self,
        dst: u8,
        imm: i64,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        let mut buf = [0u8; 10];
        let len = if imm == 0 {
            let mut n = 0usize;
            if dst >= 8 {
                buf[n] = rex_byte(false, dst, 0, dst);
                n += 1;
            }
            buf[n] = 0x31;
            buf[n + 1] = modrm(3, dst, dst);
            n + 2
        } else if let Ok(u32_v) = u32::try_from(imm) {
            let mut n = 0usize;
            if dst >= 8 {
                buf[n] = rex_byte(false, 0, 0, dst);
                n += 1;
            }
            buf[n] = 0xB8 + (dst & 7);
            buf[n + 1..n + 5].copy_from_slice(&u32_v.to_le_bytes());
            n + 5
        } else if let Ok(i32_v) = i32::try_from(imm) {
            buf[0] = rex_byte(true, 0, 0, dst);
            buf[1] = 0xC7;
            buf[2] = modrm(3, 0, dst);
            buf[3..7].copy_from_slice(&i32_v.to_le_bytes());
            7
        } else {
            buf[0] = rex_byte(true, 0, 0, dst);
            buf[1] = 0xB8 + (dst & 7);
            buf[2..10].copy_from_slice(&imm.to_le_bytes());
            10
        };
        self.emit_raw_insn(&buf[..len], w_op, sn);
    }

    fn emit_stack_reg(&mut self, base_opc: u8, r: u8) {
        if r >= 8 {
            self.noop(&[0x41, base_opc + (r & 7)]);
        } else {
            self.noop(&[base_opc + (r & 7)]);
        }
    }

    pub(super) fn emit_push(&mut self, r: u8) {
        self.emit_stack_reg(0x50, r);
    }

    pub(super) fn emit_pop(&mut self, r: u8) {
        self.emit_stack_reg(0x58, r);
    }

    pub(super) fn encode_mem(
        prefix: &[u8],
        opcode: &[u8],
        reg: u8,
        base: u8,
        idx: Option<(u8, u8)>,
        disp: i32,
        rex_w: bool,
    ) -> EncodedInsn {
        let mut out = EncodedInsn::new();
        out.extend(prefix);
        let rex = rex_byte(rex_w, reg, idx.map_or(0, |(i, _)| i), base);
        if prefix.is_empty() && (rex != 0x40 || rex_w) {
            out.push(rex);
        }
        out.extend(opcode);
        let (md, disp_bytes): (u8, usize) = if disp == 0 && (base & 7) != RBP {
            (0, 0)
        } else if i8::try_from(disp).is_ok() {
            (1, 1)
        } else {
            (2, 4)
        };
        if idx.is_some() || (base & 7) == RSP {
            let (si, sc) = idx.unwrap_or((RSP, 0));
            out.extend(&[modrm(md, reg, RSP), sib(sc, si, base)]);
        } else {
            out.push(modrm(md, reg, base));
        }
        match disp_bytes {
            1 => out.push((disp as i8) as u8),
            4 => out.extend(&disp.to_le_bytes()),
            _ => {}
        }
        out
    }

    fn emit_vex_reg_op(
        &mut self,
        spec: [u8; 4],
        opc: u8,
        r_bit: u8,
        vvvv: u8,
        reg_field: u8,
        rm: u8,
        imm8: Option<u8>,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        if spec[2] == 1 {
            self.used_ymm = true;
        }
        let b_bit = (rm >> 3) & 1;
        let mut buf = [0u8; 6];
        let mut len = if spec[0] == 1 && spec[3] == 0 && b_bit == 0 && opc != 0xD7 {
            let b1 =
                ((!r_bit & 1) << 7) | ((!vvvv & 0x0F) << 3) | ((spec[2] & 1) << 2) | (spec[1] & 3);
            buf[0] = 0xC5;
            buf[1] = b1;
            2
        } else {
            let p = vex3_bytes(r_bit, 0, b_bit, spec[0], spec[3], vvvv, spec[2], spec[1]);
            buf[0] = p[0];
            buf[1] = p[1];
            buf[2] = p[2];
            3
        };
        buf[len] = opc;
        buf[len + 1] = modrm(3, reg_field, rm);
        len += 2;
        if let Some(imm) = imm8 {
            buf[len] = imm;
            len += 1;
        }
        self.emit_raw_insn(&buf[..len], w_op, sn);
    }

    pub(super) fn emit_vex_rrr(
        &mut self,
        map: u8,
        pp: u8,
        l: u8,
        w: u8,
        opc: u8,
        dst: u8,
        vvvv: u8,
        rm: u8,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_reg_op(
            [map, pp, l, w],
            opc,
            (dst >> 3) & 1,
            vvvv,
            dst,
            rm,
            None,
            w_op,
            sn,
        );
    }

    pub(super) fn emit_vex_rri(
        &mut self,
        map: u8,
        pp: u8,
        l: u8,
        w: u8,
        opc: u8,
        dst: u8,
        vvvv: u8,
        rm: u8,
        imm8: u8,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        let spec = [map, pp, l, w];
        self.emit_vex_reg_op(
            spec,
            opc,
            (dst >> 3) & 1,
            vvvv,
            dst,
            rm,
            Some(imm8),
            w_op,
            sn,
        );
    }

    pub(super) fn emit_vex_shift_imm(
        &mut self,
        pp: u8,
        l: u8,
        opc: u8,
        subop: u8,
        dst: u8,
        src: u8,
        imm8: u8,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_reg_op([1, pp, l, 0], opc, 0, dst, subop, src, Some(imm8), w_op, sn);
    }

    pub(super) fn v66(
        &mut self,
        l: u8,
        opc: u8,
        d: u8,
        v: u8,
        m: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rrr(1, 1, l, 0, opc, d, v, m, wop.clone(), sn);
    }

    pub(super) fn v38(
        &mut self,
        l: u8,
        opc: u8,
        d: u8,
        v: u8,
        m: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rrr(2, 1, l, 0, opc, d, v, m, wop.clone(), sn);
    }

    pub(super) fn vsh(
        &mut self,
        l: u8,
        opc: u8,
        sub: u8,
        d: u8,
        s: u8,
        imm: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_shift_imm(1, l, opc, sub, d, s, imm, wop.clone(), sn);
    }

    pub(super) fn vpermq(&mut self, d: u8, m: u8, imm: u8, wop: &MachineOp, sn: Option<NodeId>) {
        self.emit_vex_rri(3, 1, 1, 1, 0x00, d, 0, m, imm, wop.clone(), sn);
    }

    pub(super) fn vpshufd(
        &mut self,
        l: u8,
        d: u8,
        m: u8,
        imm: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rri(1, 1, l, 0, 0x70, d, 0, m, imm, wop.clone(), sn);
    }

    pub(super) fn vpblendvb(
        &mut self,
        l: u8,
        d: u8,
        f: u8,
        t: u8,
        mask: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rri(3, 1, l, 0, 0x4C, d, f, t, mask << 4, wop.clone(), sn);
    }

    pub(super) fn vblendvps(
        &mut self,
        l: u8,
        d: u8,
        vvvv: u8,
        rm: u8,
        mask: u8,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_rri(3, 1, l, 0, 0x4A, d, vvvv, rm, mask << 4, wop.clone(), sn);
    }

    pub(super) fn emit_vex_mem_rri(
        &mut self,
        s: [u8; 4],
        opc: u8,
        reg: u8,
        vvvv: u8,
        mem: (u8, Option<(u8, u8)>, i32),
        imm8: Option<u8>,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        if s[2] == 1 {
            self.used_ymm = true;
        }
        let (base, idx, disp) = mem;
        let idx_hi = idx.map_or(0, |(i, _)| (i >> 3) & 1);
        let p = vex3_bytes(
            (reg >> 3) & 1,
            idx_hi,
            (base >> 3) & 1,
            s[0],
            s[3],
            vvvv,
            s[2],
            s[1],
        );
        let mut insn = Self::encode_mem(&p, &[opc], reg, base, idx, disp, false);
        if let Some(imm) = imm8 {
            insn.push(imm);
        }
        self.emit_raw_insn(&insn, w_op, sn);
    }

    pub(super) fn emit_vpblendw_mem(
        &mut self,
        l: u8,
        vd: u8,
        vl: u8,
        base: u8,
        imm8: u8,
        wop: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_vex_mem_rri(
            [3, 1, l, 0],
            0x0E,
            vd,
            vl,
            (base, None, 0),
            Some(imm8),
            wop,
            sn,
        );
    }

    fn add_const_pool_entry(&mut self, align: usize, bytes: Vec<u8>) -> usize {
        if let Some((idx, entry)) = self
            .const_pool
            .iter_mut()
            .enumerate()
            .find(|(_, e)| e.bytes == bytes)
        {
            entry.align = entry.align.max(align);
            return idx;
        }
        let idx = self.const_pool.len();
        self.const_pool.push(ConstPoolEntry { align, bytes });
        idx
    }

    pub(super) fn emit_vex_rip_mem(
        &mut self,
        s: [u8; 4],
        opc: u8,
        reg: u8,
        vvvv: u8,
        align: usize,
        bytes: Vec<u8>,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        if s[2] == 1 {
            self.used_ymm = true;
        }
        let entry_idx = self.add_const_pool_entry(align, bytes);
        let p = vex3_bytes((reg >> 3) & 1, 0, 0, s[0], s[3], vvvv, s[2], s[1]);
        let raw = [p[0], p[1], p[2], opc, modrm(0, reg, 5), 0, 0, 0, 0];
        let insn_off = self.code.len();
        self.emit_raw_insn(&raw, w_op, sn);
        self.const_pool_patches.push(ConstPoolPatch {
            disp_off: insn_off + 5,
            next_ip: insn_off + raw.len(),
            entry_idx,
        });
    }

    pub(super) fn finalize_const_pool(&mut self) -> Result<usize, DangerSignal> {
        if self.const_pool_patches.is_empty() {
            return Ok(0);
        }
        let last_blk = self
            .blocks
            .last()
            .ok_or_else(|| mal_bin("const_pool requires non-empty blocks"))?;
        let last_instr = last_blk
            .instrs
            .last()
            .ok_or_else(|| mal_bin("const_pool requires terminating instruction"))?;
        let term_off = last_blk.byte_offset + last_blk.byte_len - usize::from(last_instr.byte_len);
        let is_uncond_term = match last_instr.op {
            MachineOp::Ret { .. } => true,
            MachineOp::Jump { .. } => matches!(self.code.get(term_off), Some(0xE9 | 0xEB)),
            _ => false,
        };
        if !is_uncond_term {
            return Err(mal_bin(
                "trailing const_pool requires final Ret or unconditional Jump",
            ));
        }
        let code_len = self.code.len();
        let pool_rem = self.code.len() % 64;
        if pool_rem != 0 {
            self.code.resize(self.code.len() + (64 - pool_rem), 0xCC);
        }
        let mut entry_rel = vec![0usize; self.const_pool.len()];
        let mut order: Vec<usize> = (0..self.const_pool.len()).collect();
        order.sort_by(|&a, &b| self.const_pool[b].align.cmp(&self.const_pool[a].align));
        for idx in order {
            let align = self.const_pool[idx].align.max(1);
            let rem = self.code.len() % align;
            if rem != 0 {
                self.code.resize(self.code.len() + (align - rem), 0xCC);
            }
            entry_rel[idx] = self.code.len();
            self.code.extend_from_slice(&self.const_pool[idx].bytes);
        }
        for patch in &self.const_pool_patches {
            let target_rel = entry_rel[patch.entry_idx];
            let disp = i32::try_from(target_rel as i64 - patch.next_ip as i64)
                .map_err(|_| mal_bin("const_pool disp32 overflow"))?;
            self.code[patch.disp_off..patch.disp_off + 4].copy_from_slice(&disp.to_le_bytes());
        }
        self.const_pool_len = self.code.len() - code_len;
        Ok(self.const_pool_len)
    }

    fn emit_prefixed_mem(
        &mut self,
        evex: bool,
        s: [u8; 4],
        opc: u8,
        reg: u8,
        mem: (u8, Option<(u8, u8)>, i32),
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        let (base, idx, disp) = mem;
        let bytes = if evex {
            self.used_avx512 = true;
            let p = evex4_bytes(
                reg,
                idx.map_or(0, |(i, _)| i),
                base,
                0,
                false,
                s[0],
                s[3],
                s[1],
                s[2],
            );
            Self::encode_mem(&p, &[opc], reg, base, idx, disp, false)
        } else {
            if s[2] == 1 {
                self.used_ymm = true;
            }
            let r_bit = (reg >> 3) & 1;
            let idx_hi = idx.map_or(0, |(i, _)| (i >> 3) & 1);
            let b_bit = (base >> 3) & 1;
            if self.allow_vex2_mem && s[0] == 1 && s[3] == 0 && idx_hi == 0 && b_bit == 0 {
                let b1 = ((!r_bit & 1) << 7) | (0x0F << 3) | ((s[2] & 1) << 2) | (s[1] & 3);
                Self::encode_mem(&[0xC5, b1], &[opc], reg, base, idx, disp, false)
            } else {
                let p = vex3_bytes(r_bit, idx_hi, b_bit, s[0], s[3], 0, s[2], s[1]);
                Self::encode_mem(&p, &[opc], reg, base, idx, disp, false)
            }
        };
        self.emit_raw_insn(&bytes, w_op, sn);
    }

    pub(super) fn emit_vex_mem(
        &mut self,
        spec: [u8; 4],
        opc: u8,
        reg: u8,
        mem: (u8, Option<(u8, u8)>, i32),
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_prefixed_mem(false, spec, opc, reg, mem, w_op, sn);
    }

    pub(super) fn emit_evex_rrr(
        &mut self,
        map: u8,
        pp: u8,
        w: u8,
        opc: u8,
        dst: u8,
        vvvv: u8,
        rm: u8,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.used_avx512 = true;
        let insn = super::evex::encode_evex_rr_w(dst, vvvv, rm, map, w, pp, opc, 2);
        self.emit_raw_insn(&insn, w_op, sn);
    }

    pub(super) fn emit_evex_mem(
        &mut self,
        spec: [u8; 4],
        opc: u8,
        reg: u8,
        mem: (u8, Option<(u8, u8)>, i32),
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_prefixed_mem(true, spec, opc, reg, mem, w_op, sn);
    }

    fn emit_rel32_branch(
        &mut self,
        bytes: &[u8],
        disp_rel: usize,
        tgt: usize,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        let insn_off = self.code.len();
        self.emit_raw_insn(bytes, w_op, sn);
        self.jcc_patches
            .push((insn_off + disp_rel, insn_off + bytes.len(), tgt));
    }

    pub(super) fn emit_jcc_rel32(
        &mut self,
        cc: u8,
        target_block: usize,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_rel32_branch(&[0x0F, cc, 0, 0, 0, 0], 2, target_block, w_op, sn);
    }

    pub(super) fn emit_jmp_rel32(
        &mut self,
        target_block: usize,
        w_op: MachineOp,
        sn: Option<NodeId>,
    ) {
        self.emit_rel32_branch(&[0xE9, 0, 0, 0, 0], 1, target_block, w_op, sn);
    }

    pub(super) fn patch_branches(
        &mut self,
        block_offsets: &[Option<usize>],
    ) -> Result<(), DangerSignal> {
        for &(disp_off, next_ip, target_block) in &self.jcc_patches {
            let target_off = block_offsets
                .get(target_block)
                .copied()
                .flatten()
                .ok_or_else(|| mal_bin(format!("branch target block {target_block} missing")))?;
            let rel = (target_off as i64 - next_ip as i64) as i32;
            self.code[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
        }
        Ok(())
    }
}
