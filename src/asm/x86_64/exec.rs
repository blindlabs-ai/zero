//! `ELF64` (`ET_REL` and `ET_EXEC`) emitters and standalone `_start` harness for `x86_64`.

use crate::asm::backend_common::{compile_elf_object_with_pool, mal_bin};
use crate::asm::elf64::{
    ELF_EXEC_TEXT_OFF, ELF_EXEC_TEXT_VADDR, ElfSymbol, elf64_exec_data_vaddr, emit_elf64_executable,
};
use crate::asm::isle::LoweredFunction;
use crate::ir::{
    AluKind, BinaryFormat, BinaryLayout, DangerSignal, ElemTy, EquivWitness, MachineOp,
    MachineOperand, PhysReg, RegClass,
};

use super::EM_X86_64;
use super::encode::{
    R11, R12, R13, R14, R15, RAX, RBP, RBX, RDI, RDX, RSI, RSP, X86_ABI_ARGS, X86Builder, modrm,
    rex_byte,
};
use super::hot_cold::X86HotColdLayout;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecHostStub {
    pub op_tag: u16,
    pub code: Vec<u8>,
}

#[derive(Clone, Debug, Default)]
pub struct ExecSpec {
    pub buf_inputs: Vec<Vec<u8>>,
    pub scalar_args: Vec<i64>,
    pub primary_out_buf: Option<u8>,
    pub bench_iters: u64,
    pub exit_checksum: bool,
    pub batch_blocks: usize,
}

#[derive(Clone, Copy)]
struct ExecAbiArg {
    abi_reg: Option<u8>,
    val: i64,
    stride_bytes: usize,
    is_vaddr: bool,
}

struct ExecStartLayout<'a> {
    lf: &'a LoweredFunction,
    spec: &'a ExecSpec,
    data_vaddr: u64,
    buf_offsets: &'a [usize],
    buf_lens: &'a [usize],
    buf_strides: &'a [usize],
    ret_slot_off: usize,
    host_table_off: Option<usize>,
    kernel_len: usize,
}

#[derive(Clone, Debug)]
pub struct CompiledX86 {
    pub kernel_sym: String,
    pub code_bytes: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub witness: EquivWitness,
    pub direct_insns: usize,
    pub uses_avx512: bool,
}

impl CompiledX86 {
    pub(super) fn from_built(
        obj: crate::asm::backend_common::BuiltElfObject,
        direct_insns: usize,
        uses_avx512: bool,
    ) -> Self {
        Self {
            kernel_sym: obj.kernel_sym,
            code_bytes: obj.code_bytes,
            elf_bytes: obj.elf_bytes,
            witness: obj.witness,
            direct_insns,
            uses_avx512,
        }
    }
}

const fn mov_imm_wop(gpr_idx: u8, val: i64) -> MachineOp {
    MachineOp::Mov {
        dst: PhysReg::gpr(gpr_idx),
        src: MachineOperand::Imm(val),
    }
}

impl X86Builder {
    fn collect_exec_abi_args(
        lf: &LoweredFunction,
        spec: &ExecSpec,
        data_vaddr: u64,
        buf_offsets: &[usize],
        buf_lens: &[usize],
        buf_strides: &[usize],
    ) -> (Vec<ExecAbiArg>, Vec<(u8, i64)>) {
        let (mut out, mut vec_args, mut abi_idx, mut xmm_idx) =
            (Vec::new(), Vec::new(), 0usize, 0u8);
        let mut next_abi = || {
            let r = X86_ABI_ARGS.get(abi_idx).copied();
            abi_idx += 1;
            r
        };
        for b_idx in 0..lf.buf_count {
            if lf.reg_map.buf_regs.is_empty() || lf.reg_map.buf_regs.contains_key(&(b_idx as u8)) {
                out.push(ExecAbiArg {
                    abi_reg: next_abi(),
                    val: (data_vaddr + buf_offsets[b_idx] as u64) as i64,
                    stride_bytes: buf_strides[b_idx],
                    is_vaddr: true,
                });
            }
            if lf.buf_dyn_len.get(b_idx).copied().unwrap_or(false) {
                let eb_shift = lf.buf_elems[b_idx].scale_shift();
                out.push(ExecAbiArg {
                    abi_reg: next_abi(),
                    val: (buf_lens[b_idx] >> eb_shift) as i64,
                    stride_bytes: 0,
                    is_vaddr: false,
                });
            }
        }
        for (s_idx, &pr) in lf.scalar_param_regs.iter().enumerate() {
            if pr.class == RegClass::Gpr {
                out.push(ExecAbiArg {
                    abi_reg: next_abi(),
                    val: spec.scalar_args.get(s_idx).copied().unwrap_or(0),
                    stride_bytes: 0,
                    is_vaddr: false,
                });
            } else if pr.class == RegClass::Vec && xmm_idx < 8 {
                vec_args.push((xmm_idx, spec.scalar_args.get(s_idx).copied().unwrap_or(0)));
                xmm_idx += 1;
            }
        }
        (out, vec_args)
    }

    fn emit_exec_vec_args(&mut self, vec_args: &[(u8, i64)]) {
        for &(xmm, val) in vec_args {
            let wop = MachineOp::Mov {
                dst: PhysReg::vec(xmm),
                src: MachineOperand::Imm(val),
            };
            if val == 0 {
                self.emit_vex_rrr(1, 1, 0, 0, 0xEF, xmm, xmm, xmm, wop, None);
            } else {
                self.emit_mov_imm64(R11, val, mov_imm_wop(0, val), None);
                self.emit_vex_rrr(1, 1, 0, 0, 0x6E, xmm, 0, R11, wop, None);
            }
        }
    }

    fn emit_mov_abs64(&mut self, dst: u8, imm: u64, w_op: MachineOp) {
        let mut v = Vec::with_capacity(10);
        v.extend_from_slice(&[rex_byte(true, 0, 0, dst), 0xB8 + (dst & 7)]);
        v.extend_from_slice(&imm.to_le_bytes());
        self.emit_raw_insn(&v, w_op, None);
    }

    fn emit_exec_arg_imm(&mut self, dst: u8, arg: ExecAbiArg) {
        let w_op = mov_imm_wop(0, arg.val);
        if arg.is_vaddr {
            self.emit_mov_abs64(dst, arg.val as u64, w_op);
        } else {
            self.emit_mov_imm64(dst, arg.val, w_op, None);
        }
    }

    fn emit_exec_push_stack_args(&mut self, stack_args: &[ExecAbiArg]) -> usize {
        if stack_args.is_empty() {
            return 0;
        }
        let pad = stack_args.len() % 2;
        if pad == 1 {
            self.noop(&[0x48, 0x83, 0xEC, 0x08]);
        }
        for arg in stack_args.iter().rev() {
            self.emit_exec_arg_imm(R11, *arg);
            self.emit_push(R11);
        }
        (stack_args.len() + pad) * 8
    }

    fn emit_exec_pop_stack_args(&mut self, clean_bytes: usize) {
        if clean_bytes > 0 {
            self.emit_exec_add_sub_imm(RSP, clean_bytes as i64, false);
        }
    }

    fn emit_exec_add_sub_imm(&mut self, reg: u8, imm: i64, is_sub: bool) {
        if imm == 0 {
            return;
        }
        let wop = MachineOp::Alu {
            kind: if is_sub { AluKind::Sub } else { AluKind::Add },
            dst: PhysReg::gpr(0),
            lhs: PhysReg::gpr(0),
            rhs: MachineOperand::Imm(imm),
            width_bits: 64,
        };
        let subop = if is_sub { 5 } else { 0 };
        if let Ok(imm8) = i8::try_from(imm) {
            self.emit_raw_insn(
                &[
                    rex_byte(true, 0, 0, reg),
                    0x83,
                    modrm(3, subop, reg),
                    imm8 as u8,
                ],
                wop,
                None,
            );
        } else if let Ok(imm32) = i32::try_from(imm) {
            let b = imm32.to_le_bytes();
            self.emit_raw_insn(
                &[
                    rex_byte(true, 0, 0, reg),
                    0x81,
                    modrm(3, subop, reg),
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                ],
                wop,
                None,
            );
        } else {
            self.emit_mov_imm64(R11, imm, wop.clone(), None);
            self.op_rr(true, if is_sub { 0x29 } else { 0x01 }, R11, reg, &wop, None);
        }
    }

    fn emit_exec_call_kernel(&mut self, kernel_len: usize, entry_off: usize) {
        let rel = -((kernel_len + (self.code.len() - entry_off)) as i64 + 5) as i32;
        let b = rel.to_le_bytes();
        self.emit_raw_insn(
            &[0xE8, b[0], b[1], b[2], b[3]],
            MachineOp::Jump { target_block: 0 },
            None,
        );
    }

    fn emit_exec_jnz_back(&mut self, target_off: usize) {
        let rel = (target_off as i64 - (self.code.len() as i64 + 6)) as i32;
        let b = rel.to_le_bytes();
        let wop = MachineOp::BranchIf {
            cond: PhysReg::gpr(8),
            target_block: 0,
        };
        self.emit_raw_insn(&[0x0F, 0x85, b[0], b[1], b[2], b[3]], wop, None);
    }

    fn emit_exec_start(&mut self, layout: &ExecStartLayout<'_>) -> Result<u64, DangerSignal> {
        let (lf, spec) = (layout.lf, layout.spec);
        let batch_blocks = spec.batch_blocks.max(1);
        let entry_off = self.code.len();
        self.begin_block(10_000, 0, false, false);

        let (exec_args, vec_args) = Self::collect_exec_abi_args(
            lf,
            spec,
            layout.data_vaddr,
            layout.buf_offsets,
            layout.buf_lens,
            layout.buf_strides,
        );
        let reg_args: Vec<ExecAbiArg> = exec_args
            .iter()
            .copied()
            .filter(|a| a.abi_reg.is_some())
            .collect();
        let stack_args: Vec<ExecAbiArg> = exec_args
            .iter()
            .copied()
            .filter(|a| a.abi_reg.is_none())
            .collect();
        let hoist_regs = [RBP, R12, R13, R14, R15];

        if spec.bench_iters <= 1 && batch_blocks == 1 {
            if let Some(ht_off) = layout.host_table_off {
                let ht_vaddr = layout.data_vaddr + ht_off as u64;
                self.emit_mov_abs64(R15, ht_vaddr, mov_imm_wop(13, ht_vaddr as i64));
            }
            for arg in &reg_args {
                self.emit_exec_arg_imm(arg.abi_reg.expect("reg arg"), *arg);
            }
            let clean = self.emit_exec_push_stack_args(&stack_args);
            self.emit_exec_vec_args(&vec_args);
            self.emit_exec_call_kernel(layout.kernel_len, entry_off);
            self.emit_exec_pop_stack_args(clean);
        } else {
            let hoisted_count = reg_args.len().min(hoist_regs.len());
            let batch_in_r15 = batch_blocks > 1 && hoisted_count <= 4;
            if batch_blocks > 1
                && (reg_args
                    .iter()
                    .skip(hoisted_count)
                    .any(|a| a.stride_bytes > 0)
                    || stack_args.iter().any(|a| a.stride_bytes > 0))
            {
                return Err(mal_bin(
                    "batch_blocks > 1 supports at most 5 hoisted buffer pointers",
                ));
            }
            for i in 0..hoisted_count {
                self.emit_exec_arg_imm(hoist_regs[i], reg_args[i]);
            }
            if batch_blocks > 1 && !batch_in_r15 {
                self.noop(&[0x48, 0x83, 0xEC, 0x10]);
            }
            if spec.bench_iters > 1 {
                self.emit_mov_imm64(
                    RBX,
                    spec.bench_iters as i64,
                    mov_imm_wop(8, spec.bench_iters as i64),
                    None,
                );
            }
            let outer_top = self.code.len();
            let inner_top = if batch_blocks > 1 {
                let dst_cnt = if batch_in_r15 { R15 } else { R11 };
                self.emit_mov_imm64(
                    dst_cnt,
                    batch_blocks as i64,
                    mov_imm_wop(0, batch_blocks as i64),
                    None,
                );
                if !batch_in_r15 {
                    self.noop(&Self::encode_mem(&[], &[0x89], R11, RSP, None, 0, true));
                }
                self.code.len()
            } else {
                outer_top
            };
            let mov_rr_wop = MachineOp::Mov {
                dst: PhysReg::gpr(0),
                src: MachineOperand::Reg(PhysReg::gpr(0)),
            };
            for i in 0..hoisted_count {
                self.emit_mov_rr(
                    reg_args[i].abi_reg.expect("reg arg"),
                    hoist_regs[i],
                    mov_rr_wop.clone(),
                    None,
                );
            }
            for arg in reg_args.iter().skip(hoisted_count) {
                self.emit_exec_arg_imm(arg.abi_reg.expect("reg arg"), *arg);
            }
            let clean = self.emit_exec_push_stack_args(&stack_args);
            self.emit_exec_vec_args(&vec_args);
            self.emit_exec_call_kernel(layout.kernel_len, entry_off);
            self.emit_exec_pop_stack_args(clean);

            if batch_blocks > 1 {
                for i in 0..hoisted_count {
                    if reg_args[i].stride_bytes != 0 {
                        self.emit_exec_add_sub_imm(
                            hoist_regs[i],
                            reg_args[i].stride_bytes as i64,
                            false,
                        );
                    }
                }
                if batch_in_r15 {
                    let sub_wop = MachineOp::Alu {
                        kind: AluKind::Sub,
                        dst: PhysReg::gpr(0),
                        lhs: PhysReg::gpr(0),
                        rhs: MachineOperand::Imm(1),
                        width_bits: 64,
                    };
                    self.emit_raw_insn(
                        &[rex_byte(true, 0, 0, R15), 0x83, modrm(3, 5, R15), 1],
                        sub_wop,
                        None,
                    );
                } else {
                    self.noop(&Self::encode_mem(&[], &[0xFF], 1, RSP, None, 0, true));
                }
                self.emit_exec_jnz_back(inner_top);
                if spec.bench_iters > 1 {
                    for i in 0..hoisted_count {
                        if reg_args[i].stride_bytes != 0 {
                            self.emit_exec_add_sub_imm(
                                hoist_regs[i],
                                (batch_blocks * reg_args[i].stride_bytes) as i64,
                                true,
                            );
                        }
                    }
                }
            }
            if spec.bench_iters > 1 {
                let sub8 = MachineOp::Alu {
                    kind: AluKind::Sub,
                    dst: PhysReg::gpr(8),
                    lhs: PhysReg::gpr(8),
                    rhs: MachineOperand::Imm(1),
                    width_bits: 64,
                };
                self.emit_raw_insn(&[0x48, 0x83, 0xEB, 0x01], sub8, None);
                self.emit_exec_jnz_back(outer_top);
            }
            if batch_blocks > 1 && !batch_in_r15 {
                self.noop(&[0x48, 0x83, 0xC4, 0x10]);
            }
        }

        let (write_ptr, write_len) = if let Some(out_b) = spec.primary_out_buf {
            let bi = usize::from(out_b);
            if bi < lf.buf_count {
                (
                    layout.data_vaddr + layout.buf_offsets[bi] as u64,
                    layout.buf_lens[bi] as i64,
                )
            } else {
                (layout.data_vaddr + layout.ret_slot_off as u64, 8)
            }
        } else if lf.return_tys.is_empty() && lf.buf_count > 0 {
            let last = lf.buf_count - 1;
            (
                layout.data_vaddr + layout.buf_offsets[last] as u64,
                layout.buf_lens[last] as i64,
            )
        } else {
            let slot = layout.data_vaddr + layout.ret_slot_off as u64;
            self.emit_mov_abs64(R11, slot, mov_imm_wop(0, slot as i64));
            let st_op = |disp, gpr_i| MachineOp::Store {
                buf: 0,
                idx: MachineOperand::Imm(disp),
                src: PhysReg::gpr(gpr_i),
                elem_ty: ElemTy::I64,
            };
            let vec_st = |disp, elem_ty| MachineOp::Store {
                buf: 0,
                idx: MachineOperand::Imm(disp),
                src: PhysReg::vec(0),
                elem_ty,
            };
            let first = lf.return_tys.first().copied();
            let second = lf.return_tys.get(1).copied();
            if matches!(first, Some(ElemTy::F32 | ElemTy::F64)) {
                let f0 = first.unwrap_or(ElemTy::F32);
                if f0 == ElemTy::F64 && second == Some(ElemTy::F64) {
                    self.emit_vex_mem(
                        [1, 1, 0, 0],
                        0x11,
                        0,
                        (R11, None, 0),
                        vec_st(0, ElemTy::F64),
                        None,
                    );
                    (slot, 16)
                } else {
                    let pp0 = if f0 == ElemTy::F64 { 3 } else { 2 };
                    self.emit_vex_mem([1, pp0, 0, 0], 0x11, 0, (R11, None, 0), vec_st(0, f0), None);
                    if let Some(f1 @ (ElemTy::F32 | ElemTy::F64)) = second {
                        self.vpshufd(0, 0, 0, if f0 == ElemTy::F64 { 0xEE } else { 1 }, &MachineOp::NopMarker, None);
                        let pp1 = if f1 == ElemTy::F64 { 3 } else { 2 };
                        self.emit_vex_mem([1, pp1, 0, 0], 0x11, 0, (R11, None, 8), vec_st(8, f1), None);
                        (slot, 16)
                    } else if lf.return_tys.len() >= 2 {
                        self.emit_raw_insn(
                            &[rex_byte(true, RAX, 0, R11), 0x89, modrm(1, RAX, R11), 8],
                            st_op(8, 0),
                            None,
                        );
                        (slot, 16)
                    } else {
                        (slot, 8)
                    }
                }
            } else {
                self.emit_raw_insn(
                    &[rex_byte(true, RAX, 0, R11), 0x89, modrm(0, RAX, R11)],
                    st_op(0, 0),
                    None,
                );
                if let Some(f1 @ (ElemTy::F32 | ElemTy::F64)) = second {
                    let pp1 = if f1 == ElemTy::F64 { 3 } else { 2 };
                    self.emit_vex_mem([1, pp1, 0, 0], 0x11, 0, (R11, None, 8), vec_st(8, f1), None);
                    (slot, 16)
                } else if lf.return_tys.len() >= 2 {
                    self.emit_raw_insn(
                        &[rex_byte(true, RDX, 0, R11), 0x89, modrm(1, RDX, R11), 8],
                        st_op(8, 2),
                        None,
                    );
                    (slot, 16)
                } else {
                    (slot, 8)
                }
            }
        };

        self.emit_mov_imm64(RAX, 1, MachineOp::NopMarker, None);
        self.emit_mov_imm64(RDI, 1, MachineOp::NopMarker, None);
        self.emit_mov_abs64(RSI, write_ptr, MachineOp::NopMarker);
        self.emit_mov_imm64(RDX, write_len, MachineOp::NopMarker, None);
        self.noop(&[0x0F, 0x05]);
        self.emit_mov_imm64(RAX, 60, MachineOp::NopMarker, None);
        self.emit_mov_imm64(RDI, 0, MachineOp::NopMarker, None);
        self.noop(&[0x0F, 0x05]);
        Ok(entry_off as u64)
    }
}

pub fn compile_x86_64_object(lf: &LoweredFunction) -> Result<CompiledX86, DangerSignal> {
    compile_x86_64_object_with_layout(lf).map(|(compiled, _)| compiled)
}

pub fn compile_x86_64_object_with_layout(
    lf: &LoweredFunction,
) -> Result<(CompiledX86, X86HotColdLayout), DangerSignal> {
    let (obj, (direct_insns, uses_avx512, layout)) =
        compile_elf_object_with_pool(lf, EM_X86_64, |lf| {
            let mut b = X86Builder::new(lf.profile.budget().max_vecs as u8);
            let mut layout = b.lower_function_body_with_layout(lf, true)?;
            b.finalize_host_call_stubs(&mut layout)?;
            let const_pool_len = b.finalize_const_pool()?;
            Ok((
                b.code,
                b.blocks,
                const_pool_len,
                (b.insns, b.used_avx512, layout),
            ))
        })?;
    Ok((
        CompiledX86::from_built(obj, direct_insns, uses_avx512),
        layout,
    ))
}

pub fn compile_x86_64_exec(
    lf: &LoweredFunction,
    spec: &ExecSpec,
) -> Result<CompiledX86, DangerSignal> {
    compile_x86_64_exec_with_hosts(lf, spec, &[])
}

pub fn compile_x86_64_exec_with_hosts(
    lf: &LoweredFunction,
    spec: &ExecSpec,
    host_stubs: &[ExecHostStub],
) -> Result<CompiledX86, DangerSignal> {
    compile_x86_64_exec_with_hosts_and_layout(lf, spec, host_stubs).map(|(compiled, _)| compiled)
}

pub fn compile_x86_64_exec_with_hosts_and_layout(
    lf: &LoweredFunction,
    spec: &ExecSpec,
    host_stubs: &[ExecHostStub],
) -> Result<(CompiledX86, X86HotColdLayout), DangerSignal> {
    let max_vecs = lf.profile.budget().max_vecs as u8;
    let mut b = X86Builder::new(max_vecs);
    let mut hc_layout = b.lower_function_body_with_layout(lf, true)?;
    b.finalize_host_call_stubs(&mut hc_layout)?;
    let const_pool_len = b.finalize_const_pool()?;
    let kernel_code_len = b.code.len() - const_pool_len;
    let (kernel_len, kernel_blocks, batch_blocks) =
        (b.code.len(), b.blocks.clone(), spec.batch_blocks.max(1));

    let (mut data, mut buf_offsets, mut buf_lens, mut buf_strides) = (
        Vec::new(),
        Vec::with_capacity(lf.buf_count),
        Vec::with_capacity(lf.buf_count),
        Vec::with_capacity(lf.buf_count),
    );
    for idx in 0..lf.buf_count {
        let eb_shift = lf.buf_elems[idx].scale_shift();
        let eb = 1usize << eb_shift;
        let is_dyn = lf.buf_dyn_len.get(idx).copied().unwrap_or(false);
        let opt_raw = spec.buf_inputs.get(idx).map(Vec::as_slice);
        let raw = opt_raw.unwrap_or(&[]);
        let len_elems = match opt_raw {
            Some(r) if is_dyn || !r.is_empty() => r.len() >> eb_shift,
            _ => usize::from(lf.buf_lanes[idx]).max(1),
        };
        let min_bytes = len_elems * eb;
        let legacy_minus8 = is_dyn && !lf.reg_map.buf_len_regs.contains_key(&(idx as u8));
        let block_stride = if is_dyn && batch_blocks > 1 {
            (min_bytes + if legacy_minus8 { 8 } else { 0 }).div_ceil(32) * 32
        } else {
            min_bytes
        };
        if legacy_minus8 {
            while data.len() % 32 != 24 {
                data.push(0);
            }
            data.extend_from_slice(&(len_elems as u64).to_le_bytes());
        } else {
            while !data.len().is_multiple_of(32) {
                data.push(0);
            }
        }
        buf_offsets.push(data.len());
        for bi in 0..batch_blocks {
            let take = raw.len().min(min_bytes);
            data.extend_from_slice(&raw[..take]);
            data.resize(data.len() + (min_bytes - take), 0);
            if is_dyn && batch_blocks > 1 && bi + 1 < batch_blocks {
                if legacy_minus8 {
                    data.resize(data.len() + (block_stride - min_bytes - 8), 0);
                    data.extend_from_slice(&(len_elems as u64).to_le_bytes());
                } else {
                    data.resize(data.len() + (block_stride - min_bytes), 0);
                }
            }
        }
        buf_lens.push(min_bytes);
        buf_strides.push(block_stride);
    }
    while !data.len().is_multiple_of(16) {
        data.push(0);
    }
    let ret_slot_off = data.len();
    data.resize(ret_slot_off + lf.return_tys.len().min(2).max(1) * 8 + 8, 0);

    let host_table_off = if host_stubs.is_empty() {
        None
    } else {
        if spec.bench_iters > 1 || batch_blocks > 1 {
            return Err(mal_bin(
                "ET_EXEC host_stubs cannot be combined with bench_iters/batch_blocks",
            ));
        }
        let (mut seen, mut max_tag) = (Vec::with_capacity(host_stubs.len()), 0usize);
        for stub in host_stubs {
            if stub.code.is_empty() {
                return Err(mal_bin(format!(
                    "host_stub op_tag={} cannot have empty code",
                    stub.op_tag
                )));
            }
            if seen.contains(&stub.op_tag) {
                return Err(mal_bin(format!(
                    "duplicate host_stub op_tag={}",
                    stub.op_tag
                )));
            }
            seen.push(stub.op_tag);
            max_tag = max_tag.max(usize::from(stub.op_tag));
        }
        let off = data.len();
        data.resize(off + (max_tag + 1) * 8, 0);
        Some(off)
    };

    let mut start_probe = X86Builder::new(max_vecs);
    let probe_layout = ExecStartLayout {
        lf,
        spec,
        data_vaddr: 0x40_2000,
        buf_offsets: &buf_offsets,
        buf_lens: &buf_lens,
        buf_strides: &buf_strides,
        ret_slot_off,
        host_table_off,
        kernel_len,
    };
    start_probe.emit_exec_start(&probe_layout)?;
    let actual_start_len = start_probe.code.len();
    let stubs_len: usize = host_stubs.iter().map(|s| s.code.len()).sum();
    let data_vaddr = elf64_exec_data_vaddr(kernel_len + actual_start_len + stubs_len);

    if let Some(ht_off) = host_table_off {
        let mut cur_off = kernel_len + actual_start_len;
        for stub in host_stubs {
            let slot_off = ht_off + usize::from(stub.op_tag) * 8;
            data[slot_off..slot_off + 8]
                .copy_from_slice(&(ELF_EXEC_TEXT_VADDR + cur_off as u64).to_le_bytes());
            cur_off += stub.code.len();
        }
    }

    let entry_off = b.emit_exec_start(&ExecStartLayout {
        data_vaddr,
        ..probe_layout
    })?;
    let final_start_len = b.code.len() - kernel_len;
    if final_start_len != actual_start_len {
        return Err(mal_bin(format!(
            "ET_EXEC _start length changed between probe ({actual_start_len}) and final ({final_start_len})"
        )));
    }
    for stub in host_stubs {
        b.code.extend_from_slice(&stub.code);
    }

    let sym_name = format!("zero_{}", lf.name);
    let syms = [
        ElfSymbol {
            name: sym_name.clone(),
            offset: 0,
            size: kernel_code_len as u64,
        },
        ElfSymbol {
            name: "_start".to_owned(),
            offset: entry_off,
            size: (b.code.len() as u64) - entry_off,
        },
    ];
    let elf_bytes = emit_elf64_executable(EM_X86_64, &b.code, entry_off, &data, 0, &syms)?;
    let witness = EquivWitness {
        profile: lf.profile,
        reg_map: lf.reg_map.clone(),
        blocks: kernel_blocks,
        layout: BinaryLayout {
            format: BinaryFormat::Elf64Exec,
            entry_offset: entry_off as usize,
            code_offset: ELF_EXEC_TEXT_OFF as usize,
            code_len: kernel_code_len,
            const_pool_len,
            stack_nx: true,
            wx_enforced: true,
        },
        bytes: elf_bytes.clone(),
    };
    Ok((
        CompiledX86 {
            kernel_sym: sym_name,
            code_bytes: b.code,
            elf_bytes,
            witness,
            direct_insns: b.insns,
            uses_avx512: b.used_avx512,
        },
        hc_layout,
    ))
}
