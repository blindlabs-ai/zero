//! Direct fixed-32-bit AAPCS64 `AArch64` scalar + `NEON` encoder and `EM_AARCH64`
//! `ELF64` (`ET_REL`) emitter with exact `EquivWitness` generation.

mod ops;

use std::collections::BTreeMap;

use crate::asm::backend_common::{
    begin_witness_block, buf_hw_reg_common, compile_elf_object, mal_bin, record_witness_insn,
};
use crate::asm::isle::LoweredFunction;
use crate::ir::util::EM_AARCH64;
use crate::ir::{
    BlockLoweringWitness, DangerSignal, EquivWitness, MachineOp, MachineOperand, NodeId, PhysReg,
    RegClass,
};

pub(super) const X16: u8 = 16;
pub(super) const X17: u8 = 17;
pub(super) const XZR: u8 = 31;
const SP: u8 = 31;

#[derive(Clone, Debug)]
pub struct CompiledAarch64 {
    pub kernel_sym: String,
    pub code_bytes: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub witness: EquivWitness,
    pub direct_insns: usize,
}

pub(super) const fn map_gpr(reg: PhysReg) -> u8 {
    reg.index % 29
}

pub(super) const fn map_vec(reg: PhysReg) -> u8 {
    reg.index % 32
}

pub(super) const fn r3(base: u32, d: u8, n: u8, m: u8) -> u32 {
    base | (((m & 31) as u32) << 16) | (((n & 31) as u32) << 5) | ((d & 31) as u32)
}

#[derive(Default)]
pub(super) struct Aarch64Builder {
    pub(super) code: Vec<u8>,
    blocks: Vec<BlockLoweringWitness>,
    cur_block_idx: Option<usize>,
    insns: usize,
    pub(super) branch_patches: Vec<(usize, bool, usize)>,
}

impl Aarch64Builder {
    pub(super) fn w(&mut self, word: u32, op: &MachineOp, sn: Option<NodeId>) {
        record_witness_insn(
            &mut self.code,
            &mut self.blocks,
            self.cur_block_idx,
            &mut self.insns,
            &word.to_le_bytes(),
            op.clone(),
            sn,
        );
    }

    pub(super) fn emit_mov_rr(&mut self, dst: u8, src: u8, wop: &MachineOp, sn: Option<NodeId>) {
        if dst != src {
            self.w(r3(0xAA00_03E0, dst, 0, src), wop, sn);
        }
    }

    pub(super) fn emit_mov_imm64(
        &mut self,
        dst: u8,
        imm: i64,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        let (bits, rd) = (imm as u64, u32::from(dst & 31));
        self.w(0xD280_0000 | (((bits & 0xFFFF) as u32) << 5) | rd, wop, sn);
        for sh in [1u32, 2, 3] {
            let hw = ((bits >> (sh * 16)) & 0xFFFF) as u32;
            if hw != 0 {
                self.w(0xF280_0000 | (sh << 21) | (hw << 5) | rd, wop, sn);
            }
        }
    }

    pub(super) fn rhs_gpr(
        &mut self,
        rhs: MachineOperand,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) -> u8 {
        match rhs {
            MachineOperand::Reg(r) => map_gpr(r),
            MachineOperand::Imm(c) => {
                self.emit_mov_imm64(X16, c, wop, sn);
                X16
            }
            _ => X16,
        }
    }

    pub(super) fn emit_sp_pair(&mut self, base: u32, r1: u8, r2: u8) {
        let word = base | (u32::from(r2 & 31) << 10) | (u32::from(SP) << 5) | u32::from(r1 & 31);
        self.w(word, &MachineOp::NopMarker, None);
    }

    pub(super) fn emit_sp_adj(&mut self, add: bool, fb: u32) {
        let noop = MachineOp::NopMarker;
        if fb < 4096 {
            let base = if add { 0x9100_03FF } else { 0xD100_03FF };
            self.w(base | ((fb & 0xFFF) << 10), &noop, None);
        } else {
            self.emit_mov_imm64(X16, i64::from(fb), &noop, None);
            let base = if add { 0x8B20_63FF } else { 0xCB20_63FF };
            self.w(base | (u32::from(X16) << 16), &noop, None);
        }
    }

    fn emit_abi_arg_setup(&mut self, lf: &LoweredFunction) -> Result<(), DangerSignal> {
        let (mut abi, mut moves) = (0u8, Vec::new());
        for b in 0..lf.buf_count {
            if let Some(&pr) = lf.reg_map.buf_regs.get(&(b as u8)) {
                if abi >= 8 {
                    return Err(mal_bin("AAPCS64 exceeds 8 argument registers"));
                }
                moves.push((map_gpr(pr), abi));
                abi += 1;
            }
            if lf.buf_dyn_len.get(b).copied().unwrap_or(false) {
                if let Some(&len_pr) = lf.reg_map.buf_len_regs.get(&(b as u8)) {
                    if abi >= 8 {
                        return Err(mal_bin("AAPCS64 exceeds 8 argument registers"));
                    }
                    moves.push((map_gpr(len_pr), abi));
                }
                abi += 1;
            }
        }
        for &pr in &lf.scalar_param_regs {
            if pr.class == RegClass::Gpr {
                if abi >= 8 {
                    return Err(mal_bin("AAPCS64 exceeds 8 argument registers"));
                }
                moves.push((map_gpr(pr), abi));
                abi += 1;
            }
        }
        let mut pending: Vec<(u8, u8)> = moves.into_iter().filter(|&(d, s)| d != s).collect();
        let noop = MachineOp::NopMarker;
        while !pending.is_empty() {
            if let Some(pos) = pending
                .iter()
                .position(|&(d, _)| pending.iter().all(|&(_, s)| s != d))
            {
                let (d, s) = pending.remove(pos);
                self.emit_mov_rr(d, s, &noop, None);
            } else {
                let s0 = pending[0].1;
                self.emit_mov_rr(X16, s0, &noop, None);
                for (_, s) in &mut pending {
                    if *s == s0 {
                        *s = X16;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_mem(
        &mut self,
        fl: (bool, bool, u32, bool),
        rt: u8,
        rn: u8,
        idx: Option<(u8, u8)>,
        disp: i32,
        wop: &MachineOp,
        sn: Option<NodeId>,
    ) {
        let (store, vec, sz, signed) = fl;
        let base = if disp != 0 {
            self.emit_mov_imm64(X17, i64::from(disp), wop, sn);
            self.w(r3(0x8B00_0000, X17, rn, X17), wop, sn);
            X17
        } else {
            rn
        };
        let scalar_opc = match (store, signed, sz) {
            (true, _, _) => 0u32,
            (false, true, s) if s != 3 => 2,
            _ => 1,
        };
        let word = match (idx, vec) {
            (Some((rm, sc)), true) => {
                let o = if store { 0x0080_0000 } else { 0x00C0_0000 };
                r3(0x3C20_6800 | o | (u32::from(sc > 0) << 12), rt, base, rm)
            }
            (Some((rm, sc)), false) => r3(
                0x3820_6800 | (sz << 30) | (scalar_opc << 22) | (u32::from(sc > 0) << 12),
                rt,
                base,
                rm,
            ),
            (None, true) => r3(0x3D80_0000 | (u32::from(!store) << 22), rt, base, 0),
            (None, false) => r3(0x3900_0000 | (sz << 30) | (scalar_opc << 22), rt, base, 0),
        };
        self.w(word, wop, sn);
    }

    fn lower_function_body(&mut self, lf: &LoweredFunction) -> Result<(), DangerSignal> {
        let mut cs: Vec<u8> = lf
            .reg_map
            .callee_saved
            .iter()
            .filter(|r| r.class == RegClass::Gpr)
            .map(|&r| map_gpr(r))
            .filter(|hw| (19..=28).contains(hw))
            .collect();
        cs.sort_unstable();
        cs.dedup();
        let pairs: Vec<(u8, u8)> = cs
            .chunks(2)
            .map(|c| (c[0], *c.get(1).unwrap_or(&c[0])))
            .collect();

        let mut block_offsets = BTreeMap::new();
        let pad = 0xD503_201Fu32.to_le_bytes();
        for (idx, block) in lf.blocks.iter().enumerate() {
            let p: &[u8] = if block.align16 { &pad } else { &[] };
            begin_witness_block(
                &mut self.code,
                &mut self.blocks,
                &mut self.cur_block_idx,
                block.id,
                block.region,
                p,
                4,
            );
            block_offsets.insert(block.id, self.code.len());
            if idx == 0 {
                for &(r1, r2) in &pairs {
                    self.emit_sp_pair(0xA9BF_0000, r1, r2);
                }
                if lf.reg_map.frame_bytes > 0 {
                    self.emit_sp_adj(false, lf.reg_map.frame_bytes);
                }
                self.emit_abi_arg_setup(lf)?;
            }
            for instr in &block.instrs {
                self.emit_lowered_op(lf, instr, &pairs)?;
            }
        }
        for &(off, cbnz, tgt) in &self.branch_patches {
            let toff = *block_offsets
                .get(&tgt)
                .ok_or_else(|| mal_bin(format!("AArch64 target block {tgt} missing")))?;
            let diff = ((toff as i64) - (off as i64)) >> 2;
            let mut word = u32::from_le_bytes(self.code[off..off + 4].try_into().unwrap());
            word |= if cbnz {
                ((diff as u32) & 0x7FFFF) << 5
            } else {
                (diff as u32) & 0x03FF_FFFF
            };
            self.code[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }

    pub(super) fn buf_hw_reg(&self, lf: &LoweredFunction, buf: u8) -> Result<u8, DangerSignal> {
        buf_hw_reg_common(lf, buf, map_gpr, "AArch64")
    }
}

pub fn compile_aarch64_object(lf: &LoweredFunction) -> Result<CompiledAarch64, DangerSignal> {
    let (obj, direct_insns) = compile_elf_object(lf, EM_AARCH64, |lf| {
        let mut b = Aarch64Builder::default();
        b.lower_function_body(lf)?;
        Ok((b.code, b.blocks, b.insns))
    })?;
    Ok(CompiledAarch64 {
        kernel_sym: obj.kernel_sym,
        code_bytes: obj.code_bytes,
        elf_bytes: obj.elf_bytes,
        witness: obj.witness,
        direct_insns,
    })
}
