// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Decoded G14X AGX machine-code symbolic executor and live Z3 TV / `ZICF0001` sealer.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::ir::Function;
use crate::tv::is_compiled_from::{IcfTarget, IsCompiledFromCert, VerifiedZ3Witness};
use crate::tv::smt2::{TvVerdict, run_z3_query};

use super::gpu_ops::{
    ALL_AGX_SRS, gpu_sr_for_param_name, is_valid_agx_sr, smt_atomic_rmw, smt_simd_op,
    smt_simd_shuffle_dyn, sr_smt_name,
};
use super::super::eval::AGX_NUM_REGS;
use super::super::grid_lower::CompiledAgxGridArtifact;
use super::super::isa::{
    AgxInsn, IDIV_MODE_SDIV, IDIV_MODE_SREM, IDIV_MODE_UDIV, IDIV_MODE_UREM, SHIFT_MODE_IMM_LEFT,
    SHIFT_MODE_REG_ASHR, SHIFT_MODE_REG_LEFT, SHIFT_MODE_REG_LSHR, SIMD_OP_SHUFFLE_DYN,
    UNIFORM_MODE_CONST_I32, UNIFORM_MODE_INVERT_MASK, UNIFORM_MODE_LOAD_SLOT, UNIFORM_MODE_MASK_AND_NZ,
    UNIFORM_MODE_POP_MASK, UNIFORM_MODE_PRED_EQ_ZERO, UNIFORM_MODE_PUSH_MASK_COPY,
    UNIFORM_MODE_PUSH_MASK_NZ, UNIFORM_MODE_RESET_MASK, decode_agx_insn,
};
use super::smt_rvsdg::{RvsdgSymExec, SmtBuilder, count_nested_theta_depth};
use super::{
    AGX_GRID_Z3_MAX_UNROLL, AGX_GRID_Z3_NESTED_UNROLL, verify_binarch_matches_code,
};

struct DecodedInsn {
    off: usize,
    insn: AgxInsn,
}

fn decode_all_agx_insns(code: &[u8]) -> Result<Vec<DecodedInsn>, String> {
    if code.is_empty() {
        return Err("AGX code buffer is empty".into());
    }
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < code.len() {
        let (len, insn) = decode_agx_insn(code, off);
        if len == 0 {
            return Err(format!("zero-length AGX decode at offset 0x{off:x}"));
        }
        match insn {
            AgxInsn::Raw16 { word } => {
                return Err(format!("unmapped AGX opcode 0x{word:04x} at offset 0x{off:x}"));
            }
            AgxInsn::Tail { byte } => {
                return Err(format!("truncated AGX tail byte 0x{byte:02x} at offset 0x{off:x}"));
            }
            _ => {}
        }
        out.push(DecodedInsn { off, insn });
        off += len;
    }
    if !matches!(out.last().map(|d| d.insn), Some(AgxInsn::Stop)) {
        return Err("decoded AGX code missing trailing Stop instruction".into());
    }
    if out.len() > 1 && out[..out.len() - 1].iter().any(|d| matches!(d.insn, AgxInsn::Stop)) {
        return Err("decoded AGX code contains premature Stop before end of stream".into());
    }
    Ok(out)
}

struct AgxSymExec<'a> {
    insns: &'a [DecodedInsn],
    off_to_idx: BTreeMap<usize, usize>,
    smt: &'a mut SmtBuilder,
    r: Vec<String>,
    mem: BTreeMap<u8, String>,
    tg_mem: String,
    barrier_epoch: u32,
    barrier_divergent: String,
    uniform_by_slot: &'a BTreeMap<u8, String>,
    active: String,
    exec_stack: Vec<String>,
    loop_overflow: String,
    mask_mismatch: String,
    unroll_bound: usize,
    saw_stop: bool,
    steps: usize,
}

impl<'a> AgxSymExec<'a> {
    fn write_reg(&mut self, dst: u8, val: &str) -> Result<(), String> {
        let idx = usize::from(dst);
        if idx >= AGX_NUM_REGS {
            return Err(format!("AGX symbolic reg r{dst} OOB"));
        }
        let old = self.r[idx].clone();
        self.r[idx] = self.smt.ite_bv(&self.active, val, &old);
        Ok(())
    }

    fn read_reg(&self, src: u8) -> Result<String, String> {
        let idx = usize::from(src);
        if idx >= AGX_NUM_REGS {
            return Err(format!("AGX symbolic reg r{src} OOB"));
        }
        Ok(self.r[idx].clone())
    }

    fn exec_range(&mut self, start_idx: usize, end_idx: usize) -> Result<(), String> {
        let mut i = start_idx;
        while i < end_idx && !self.saw_stop {
            self.steps += 1;
            if self.steps > 16_384 {
                return Err("AGX symbolic execution step budget exceeded".into());
            }
            let cur = &self.insns[i];
            let cur_off = cur.off;
            let insn = cur.insn;
            match insn {
                AgxInsn::JmpIfNonZero { cond, delta_bytes } if delta_bytes < 0 => {
                    let target_off = (cur_off as isize)
                        .checked_add(delta_bytes as isize)
                        .ok_or("AGX backward jump overflow")?;
                    if target_off < 0 {
                        return Err("AGX backward jump target negative".into());
                    }
                    let &head_idx = self.off_to_idx.get(&(target_off as usize)).ok_or_else(
                        || format!("AGX backward jump target 0x{target_off:x} misaligned"),
                    )?;
                    if head_idx < start_idx || head_idx >= i {
                        return Err("AGX unstructured backward jump outside loop range".into());
                    }
                    // Iteration 0 already ran from `head_idx..i`; run remaining `unroll_bound - 1`.
                    // Track `iter_active` strictly from decoded mask ops (`self.active`), never
                    // synthesized from `JmpIfNonZero.cond`, and flag any active-vs-cond mismatch.
                    let entry_active = self
                        .exec_stack
                        .last()
                        .cloned()
                        .unwrap_or_else(|| "true".to_owned());
                    let c0_val = self.read_reg(cond)?;
                    let c0_bool = self.smt.nz_bool(&c0_val);
                    if self.active != c0_bool {
                        let xor0 = self
                            .smt
                            .fresh_bool(&format!("(distinct {} {c0_bool})", self.active));
                        let m0 = self.smt.and_bool(&entry_active, &xor0);
                        self.mask_mismatch = self.smt.or_bool(&self.mask_mismatch, &m0);
                    }
                    let mut iter_active = self.active.clone();
                    for _ in 1..self.unroll_bound {
                        let prev_active = iter_active.clone();
                        let pre_r = self.r.clone();
                        let pre_mem = self.mem.clone();
                        let pre_tg_mem = self.tg_mem.clone();
                        let pre_stack = self.exec_stack.clone();
                        self.active = "true".to_owned();
                        self.exec_range(head_idx, i)?;
                        if self.exec_stack.len() != pre_stack.len() {
                            return Err("AGX unbalanced SIMT mask stack inside loop body".into());
                        }
                        self.exec_stack = pre_stack;
                        let body_active = self.active.clone();
                        let body_r = std::mem::replace(&mut self.r, pre_r);
                        let body_mem = std::mem::replace(&mut self.mem, pre_mem);
                        let body_tg = std::mem::replace(&mut self.tg_mem, pre_tg_mem);
                        for idx in 0..AGX_NUM_REGS {
                            let merged = self.smt.ite_bv(&prev_active, &body_r[idx], &self.r[idx]);
                            self.r[idx] = merged;
                        }
                        for (bid, new_m) in body_mem {
                            let old_m = self.mem.get(&bid).cloned().unwrap_or_else(|| new_m.clone());
                            let merged = self.smt.ite_arr(&prev_active, &new_m, &old_m);
                            self.mem.insert(bid, merged);
                        }
                        if body_tg != self.tg_mem {
                            self.tg_mem = self.smt.ite_arr(&prev_active, &body_tg, &self.tg_mem);
                        }
                        let next_c_val = &body_r[usize::from(cond)];
                        let next_c_bool = self.smt.nz_bool(next_c_val);
                        if body_active != next_c_bool {
                            let xork = self
                                .smt
                                .fresh_bool(&format!("(distinct {body_active} {next_c_bool})"));
                            let mk = self.smt.and_bool(&prev_active, &xork);
                            self.mask_mismatch = self.smt.or_bool(&self.mask_mismatch, &mk);
                        }
                        iter_active = self.smt.and_bool(&prev_active, &body_active);
                    }
                    self.loop_overflow = self.smt.or_bool(&self.loop_overflow, &iter_active);
                    self.active = iter_active;
                    i += 1;
                    continue;
                }
                _ => {
                    self.exec_one(insn)?;
                    i += 1;
                }
            }
        }
        Ok(())
    }

    fn exec_one(&mut self, insn: AgxInsn) -> Result<(), String> {
        match insn {
            AgxInsn::Stop => {
                self.saw_stop = true;
            }
            AgxInsn::Wait { .. } => {}
            AgxInsn::Trap => {
                return Err("decoded AGX code contains Trap instruction".into());
            }
            AgxInsn::GetSr { dst, sr } => {
                if !is_valid_agx_sr(sr) {
                    return Err(format!("unsupported AGX SR {sr} in grid Z3 TV"));
                }
                let v = sr_smt_name(sr);
                self.write_reg(dst, &v)?;
            }
            AgxInsn::DeviceLoad { dst, ubase, fmt, idx_reg, has_idx_reg } => {
                let arr = self
                    .mem
                    .get(&ubase)
                    .cloned()
                    .ok_or_else(|| format!("AGX decoded load from undeclared buffer u{ubase}"))?;
                let idx = if has_idx_reg {
                    self.read_reg(idx_reg)?
                } else {
                    sr_smt_name(super::super::isa::AGX_SR_GID_X)
                };
                let lv = self.smt.load_fmt(&arr, &idx, fmt)?;
                self.write_reg(dst, &lv)?;
            }
            AgxInsn::DeviceStore { src, ubase, fmt, idx_reg, has_idx_reg } => {
                let old_arr = self
                    .mem
                    .get(&ubase)
                    .cloned()
                    .ok_or_else(|| format!("AGX decoded store to undeclared buffer u{ubase}"))?;
                let idx = if has_idx_reg {
                    self.read_reg(idx_reg)?
                } else {
                    sr_smt_name(super::super::isa::AGX_SR_GID_X)
                };
                let sv = self.read_reg(src)?;
                let new_arr = self.smt.store_fmt(&old_arr, &idx, &sv, fmt)?;
                let merged = self.smt.ite_arr(&self.active, &new_arr, &old_arr);
                self.mem.insert(ubase, merged);
            }
            AgxInsn::TgLoad { dst, idx_reg, fmt } => {
                let idx = self.read_reg(idx_reg)?;
                let lv = self.smt.load_fmt(&self.tg_mem, &idx, fmt)?;
                self.write_reg(dst, &lv)?;
            }
            AgxInsn::TgStore { src, idx_reg, fmt } => {
                let idx = self.read_reg(idx_reg)?;
                let sv = self.read_reg(src)?;
                let updated = self.smt.store_fmt(&self.tg_mem, &idx, &sv, fmt)?;
                self.tg_mem = self.smt.ite_arr(&self.active, &updated, &self.tg_mem);
            }
            AgxInsn::TgBarrier => {
                let not_act = self.smt.not_bool(&self.active);
                self.barrier_divergent = self.smt.or_bool(&self.barrier_divergent, &not_act);
                self.barrier_epoch = self.barrier_epoch.wrapping_add(1);
                self.tg_mem = self.smt.tg_barrier_arr(&self.tg_mem, self.barrier_epoch);
            }
            AgxInsn::SimdOp { dst, src, lane_or_mask, op } => {
                let val = self.read_reg(src)?;
                let out = if op == SIMD_OP_SHUFFLE_DYN {
                    let lane_bv = self.read_reg(lane_or_mask)?;
                    smt_simd_shuffle_dyn(self.smt, &val, &lane_bv)
                } else {
                    let aux = format!("#x{:08x}", u32::from(lane_or_mask));
                    smt_simd_op(self.smt, &self.active, &val, &aux, op)?
                };
                self.write_reg(dst, &out)?;
            }
            AgxInsn::AtomicOp { dst, ubase, idx_reg, val_reg, op, is_tg } => {
                let idx = self.read_reg(idx_reg)?;
                let val = self.read_reg(val_reg)?;
                let old_v = if is_tg {
                    let (old_v, next_arr) =
                        smt_atomic_rmw(self.smt, &self.tg_mem, &idx, &val, &self.active, op)?;
                    self.tg_mem = next_arr;
                    old_v
                } else {
                    let old_arr = self
                        .mem
                        .get(&ubase)
                        .cloned()
                        .ok_or_else(|| format!("AGX decoded atomic on undeclared buffer u{ubase}"))?;
                    let (old_v, next_arr) =
                        smt_atomic_rmw(self.smt, &old_arr, &idx, &val, &self.active, op)?;
                    self.mem.insert(ubase, next_arr);
                    old_v
                };
                self.write_reg(dst, &old_v)?;
            }
            AgxInsn::IAdd { dst, src_a, src_b, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.fresh_bv(&format!("(bvadd {va} {vb})"));
                self.write_reg(dst, &out)?;
            }
            AgxInsn::ISub { dst, src_a, src_b, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.fresh_bv(&format!("(bvsub {va} {vb})"));
                self.write_reg(dst, &out)?;
            }
            AgxInsn::IMul { dst, src_a, src_b, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.fresh_bv(&format!("(bvmul {va} {vb})"));
                self.write_reg(dst, &out)?;
            }
            AgxInsn::IMad { dst, src_a, src_b, src_c, .. } => {
                let (va, vb, vc) = (
                    self.read_reg(src_a)?,
                    self.read_reg(src_b)?,
                    self.read_reg(src_c)?,
                );
                let prod = self.smt.fresh_bv(&format!("(bvmul {va} {vb})"));
                let out = self.smt.fresh_bv(&format!("(bvadd {prod} {vc})"));
                self.write_reg(dst, &out)?;
            }
            AgxInsn::IDiv { dst, src_a, src_b, mode } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let op = match mode {
                    IDIV_MODE_SDIV => "bvsdiv",
                    IDIV_MODE_UDIV => "bvudiv",
                    IDIV_MODE_SREM => "bvsrem",
                    IDIV_MODE_UREM => "bvurem",
                    other => return Err(format!("unsupported AGX idiv mode {other}")),
                };
                let out = self.smt.fresh_bv(&format!("({op} {va} {vb})"));
                self.write_reg(dst, &out)?;
            }
            AgxInsn::IShl { dst, src_a, src_b, mode, sh, .. } => {
                let va = self.read_reg(src_a)?;
                let out = match mode {
                    SHIFT_MODE_IMM_LEFT => self
                        .smt
                        .fresh_bv(&format!("(bvshl {va} #x{:08x})", u32::from(sh & 31))),
                    SHIFT_MODE_REG_LEFT => {
                        let vb = self.read_reg(src_b)?;
                        self.smt
                            .fresh_bv(&format!("(bvshl {va} (bvand {vb} #x0000001f))"))
                    }
                    SHIFT_MODE_REG_LSHR => {
                        let vb = self.read_reg(src_b)?;
                        self.smt
                            .fresh_bv(&format!("(bvlshr {va} (bvand {vb} #x0000001f))"))
                    }
                    SHIFT_MODE_REG_ASHR => {
                        let vb = self.read_reg(src_b)?;
                        self.smt
                            .fresh_bv(&format!("(bvashr {va} (bvand {vb} #x0000001f))"))
                    }
                    other => return Err(format!("unsupported AGX ishl mode {other}")),
                };
                self.write_reg(dst, &out)?;
            }
            AgxInsn::BitOp { dst, src_a, src_b, lut, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.bitop_lut(&va, &vb, lut);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::BitCnt { dst, src, mode } => {
                let va = self.read_reg(src)?;
                let out = self.smt.bitcnt_bv(&va, mode)?;
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FAdd32 { dst, src_a, src_b, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.uf_call("z_f32_add", &[&va, &vb]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FSub32 { dst, src_a, src_b, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.uf_call("z_f32_sub", &[&va, &vb]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FMul32 { dst, src_a, src_b, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.uf_call("z_f32_mul", &[&va, &vb]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FDiv32 { dst, src_a, src_b, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.uf_call("z_f32_div", &[&va, &vb]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FFma32 { dst, src_a, src_b, src_c, .. } => {
                let (va, vb, vc) = (
                    self.read_reg(src_a)?,
                    self.read_reg(src_b)?,
                    self.read_reg(src_c)?,
                );
                let out = self.smt.uf_call("z_f32_fma", &[&va, &vb, &vc]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FMin32 { dst, src_a, src_b } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.uf_call("z_f32_min", &[&va, &vb]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FMax32 { dst, src_a, src_b } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.uf_call("z_f32_max", &[&va, &vb]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FLdexp32 { dst, src_x, src_exp } => {
                let (vx, ve) = (self.read_reg(src_x)?, self.read_reg(src_exp)?);
                let out = self.smt.uf_call("uf_fldexp32", &[&vx, &ve]);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FCvt { dst, src, mode } => {
                let va = self.read_reg(src)?;
                let out = self.smt.fcvt_bv(&va, mode)?;
                self.write_reg(dst, &out)?;
            }
            AgxInsn::ICmp { dst, src_a, src_b, cond, .. } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.icmp_bv(&va, &vb, cond)?;
                self.write_reg(dst, &out)?;
            }
            AgxInsn::FCmp { dst, src_a, src_b, cond } => {
                let (va, vb) = (self.read_reg(src_a)?, self.read_reg(src_b)?);
                let out = self.smt.fcmp_bv(&va, &vb, cond)?;
                self.write_reg(dst, &out)?;
            }
            AgxInsn::Select { dst, cond, t_val, f_val, .. } => {
                let (vc, vt, vf) = (
                    self.read_reg(cond)?,
                    self.read_reg(t_val)?,
                    self.read_reg(f_val)?,
                );
                let c = self.smt.nz_bool(&vc);
                let out = self.smt.ite_bv(&c, &vt, &vf);
                self.write_reg(dst, &out)?;
            }
            AgxInsn::Mov { dst, src } => {
                let vs = self.read_reg(src)?;
                self.write_reg(dst, &vs)?;
            }
            AgxInsn::StUniform { dst, slot, mode, imm32, .. } => match mode {
                UNIFORM_MODE_CONST_I32 => {
                    self.write_reg(dst, &format!("#x{imm32:08x}"))?;
                }
                UNIFORM_MODE_LOAD_SLOT => {
                    let s = slot & 0x7f;
                    let v = self
                        .uniform_by_slot
                        .get(&s)
                        .cloned()
                        .ok_or_else(|| format!("AGX decoded load from undeclared uniform u[{s}]"))?;
                    self.write_reg(dst, &v)?;
                }
                UNIFORM_MODE_PRED_EQ_ZERO => {
                    let vd = self.read_reg(dst)?;
                    let eq0 = self.smt.fresh_bool(&format!("(= {vd} #x00000000)"));
                    self.active = self.smt.and_bool(&self.active, &eq0);
                }
                UNIFORM_MODE_RESET_MASK => {
                    self.active = "true".to_owned();
                    self.exec_stack.clear();
                }
                UNIFORM_MODE_PUSH_MASK_NZ => {
                    let vd = self.read_reg(dst)?;
                    let nz = self.smt.nz_bool(&vd);
                    self.exec_stack.push(self.active.clone());
                    self.active = self.smt.and_bool(&self.active, &nz);
                }
                UNIFORM_MODE_INVERT_MASK => {
                    let parent = self
                        .exec_stack
                        .last()
                        .cloned()
                        .ok_or_else(|| "AGX SIMT exec_stack underflow".to_owned())?;
                    let na = self.smt.not_bool(&self.active);
                    self.active = self.smt.and_bool(&parent, &na);
                }
                UNIFORM_MODE_POP_MASK => {
                    self.active = self
                        .exec_stack
                        .pop()
                        .ok_or_else(|| "AGX SIMT exec_stack underflow".to_owned())?;
                }
                UNIFORM_MODE_PUSH_MASK_COPY => {
                    self.exec_stack.push(self.active.clone());
                }
                UNIFORM_MODE_MASK_AND_NZ => {
                    let vd = self.read_reg(dst)?;
                    let nz = self.smt.nz_bool(&vd);
                    self.active = self.smt.and_bool(&self.active, &nz);
                }
                other => return Err(format!("unsupported AGX st_uniform mode {other}")),
            },
            other => {
                return Err(format!("unsupported decoded AGX insn in grid Z3 TV: {other:?}"));
            }
        }
        Ok(())
    }
}

/// Decode the actual emitted G14X bytes (`art.agx_code`), run live Z3 translation validation
/// against the RVSDG per-lane semantics, and seal a `ZICF0001` certificate on `UNSAT`.
///
/// Fails closed if `art.binarch_bytes` diverges from `art.agx_code`, decoding hits an invalid
/// opcode, Z3 is unavailable, or Z3 returns `SAT` / `UNKNOWN`.
pub fn verify_agx_grid_z3_tv(
    func: &Function,
    art: &CompiledAgxGridArtifact,
    raw_src: &[u8],
) -> Result<(IsCompiledFromCert, usize, Option<usize>, bool, bool), String> {
    let (cert, sbytes, bound, complete, fuf, _guf) =
        verify_agx_grid_z3_tv_with_tier(func, art, raw_src)?;
    Ok((cert, sbytes, bound, complete, fuf))
}

pub(super) fn verify_agx_grid_z3_tv_with_tier(
    func: &Function,
    art: &CompiledAgxGridArtifact,
    raw_src: &[u8],
) -> Result<(IsCompiledFromCert, usize, Option<usize>, bool, bool, bool), String> {
    verify_binarch_matches_code(art)?;
    let insns = decode_all_agx_insns(&art.agx_code)?;
    let mut off_to_idx = BTreeMap::new();
    for (idx, d) in insns.iter().enumerate() {
        off_to_idx.insert(d.off, idx);
    }

    let theta_depth = count_nested_theta_depth(func, 0);
    let (loop_unroll_bound, unroll) = if theta_depth == 0 {
        (None, 0usize)
    } else if theta_depth == 1 {
        (Some(AGX_GRID_Z3_MAX_UNROLL), AGX_GRID_Z3_MAX_UNROLL)
    } else {
        (Some(AGX_GRID_Z3_NESTED_UNROLL), AGX_GRID_Z3_NESTED_UNROLL)
    };

    let mut smt = SmtBuilder::new();
    for &sr in &ALL_AGX_SRS {
        let _ = writeln!(&mut smt.body, "(declare-const {} (_ BitVec 32))", sr_smt_name(sr));
    }
    let _ = writeln!(
        &mut smt.body,
        "(declare-const init_tg_mem (Array (_ BitVec 32) (_ BitVec 32)))"
    );

    let mut uniform_by_name = BTreeMap::new();
    let mut uniform_by_slot = BTreeMap::new();
    for (slot, name) in art.uniform_params.iter().enumerate() {
        let sym = format!("sym_u_{slot}");
        let _ = writeln!(&mut smt.body, "(declare-const {sym} (_ BitVec 32))");
        uniform_by_name.insert(name.clone(), sym.clone());
        uniform_by_slot.insert(slot as u8, sym);
    }

    let mut init_mem = BTreeMap::new();
    for b in &func.bufs {
        let sym = format!("init_mem_{}", b.id);
        let _ = writeln!(
            &mut smt.body,
            "(declare-const {sym} (Array (_ BitVec 32) (_ BitVec 32)))"
        );
        init_mem.insert(b.id, sym);
    }

    // 1. Symbolically execute RVSDG reference semantics.
    let root = func.regions.first().ok_or("empty RVSDG function")?.clone();
    let mut rvsdg_node_bv = BTreeMap::new();
    for (p_idx, p) in func.params.iter().enumerate() {
        let Some(&arg_id) = root.arguments.get(p_idx) else {
            continue;
        };
        if p.buf.is_some() || p.ty.is_mem_token() || p.ty.is_ptr() {
            continue;
        }
        let sym = if let Some(sr) = gpu_sr_for_param_name(&p.name) {
            sr_smt_name(sr)
        } else {
            uniform_by_name
                .get(&p.name)
                .cloned()
                .ok_or_else(|| format!("RVSDG param {} missing uniform slot", p.name))?
        };
        rvsdg_node_bv.insert(arg_id, sym);
    }

    let mut rvsdg_exec = RvsdgSymExec {
        func,
        smt: &mut smt,
        node_bv: rvsdg_node_bv,
        mem: init_mem.clone(),
        tg_mem: "init_tg_mem".to_owned(),
        barrier_epoch: 0,
        barrier_divergent: "false".to_owned(),
        uniform_slot: uniform_by_name,
        active: "true".to_owned(),
        loop_overflow: "false".to_owned(),
        unroll_bound: unroll,
    };
    rvsdg_exec.emit_region(0)?;
    let rvsdg_ret = match root.results.first() {
        Some(&ret_nid) if !rvsdg_exec.ty_of(ret_nid).is_mem_token() => {
            Some(rvsdg_exec.bv_of(ret_nid)?)
        }
        _ => None,
    };
    let rvsdg_mem = rvsdg_exec.mem;
    let rvsdg_tg_mem = rvsdg_exec.tg_mem;
    let rvsdg_barrier_epoch = rvsdg_exec.barrier_epoch;
    let rvsdg_barrier_divergent = rvsdg_exec.barrier_divergent;
    let rvsdg_overflow = rvsdg_exec.loop_overflow;

    // 2. Symbolically execute ACTUAL decoded G14X machine instructions.
    let mut agx_exec = AgxSymExec {
        insns: &insns,
        off_to_idx,
        smt: &mut smt,
        r: vec!["#x00000000".to_owned(); AGX_NUM_REGS],
        mem: init_mem,
        tg_mem: "init_tg_mem".to_owned(),
        barrier_epoch: 0,
        barrier_divergent: "false".to_owned(),
        uniform_by_slot: &uniform_by_slot,
        active: "true".to_owned(),
        exec_stack: Vec::new(),
        loop_overflow: "false".to_owned(),
        mask_mismatch: "false".to_owned(),
        unroll_bound: unroll,
        saw_stop: false,
        steps: 0,
    };
    agx_exec.exec_range(0, insns.len())?;
    if !agx_exec.saw_stop {
        return Err("AGX symbolic execution ended without reaching Stop".into());
    }
    if !agx_exec.exec_stack.is_empty() {
        return Err(format!(
            "AGX unbalanced SIMT mask stack at Stop (depth={})",
            agx_exec.exec_stack.len()
        ));
    }
    let agx_mem = agx_exec.mem;
    let agx_tg_mem = agx_exec.tg_mem;
    let agx_barrier_epoch = agx_exec.barrier_epoch;
    let agx_barrier_divergent = agx_exec.barrier_divergent;
    let agx_overflow = agx_exec.loop_overflow;
    let agx_mask_mismatch = agx_exec.mask_mismatch;
    let agx_r0 = agx_exec.r[0].clone();

    // 3. Build negated equivalence obligation.
    let mut diffs = Vec::new();
    for b in &func.bufs {
        if let (Some(rm), Some(am)) = (rvsdg_mem.get(&b.id), agx_mem.get(&b.id)) {
            diffs.push(format!("(distinct {rm} {am})"));
        }
    }
    if rvsdg_tg_mem != agx_tg_mem {
        diffs.push(format!("(distinct {rvsdg_tg_mem} {agx_tg_mem})"));
    }
    if rvsdg_barrier_epoch != agx_barrier_epoch {
        diffs.push(format!(
            "(distinct #x{rvsdg_barrier_epoch:08x} #x{agx_barrier_epoch:08x})"
        ));
    }
    if let Some(rr) = rvsdg_ret {
        diffs.push(format!("(distinct {rr} {agx_r0})"));
    }
    if diffs.is_empty() {
        return Err(format!(
            "AGX grid Z3 TV vacuous obligation on {}: no buffers or scalar return",
            func.name
        ));
    }
    if theta_depth > 0 {
        diffs.push(format!("(and (not {rvsdg_overflow}) {agx_overflow})"));
    }
    if agx_mask_mismatch != "false" {
        diffs.push(agx_mask_mismatch);
    }
    if rvsdg_barrier_divergent != "false" {
        diffs.push(rvsdg_barrier_divergent);
    }
    if agx_barrier_divergent != "false" {
        diffs.push(agx_barrier_divergent);
    }

    let logic = if smt.uses_float_uf || smt.uses_gpu_uf {
        "QF_AUFBV"
    } else {
        "QF_ABV"
    };
    let mut query_body = format!("(set-logic {logic})\n");
    query_body.push_str(&smt.body);
    if theta_depth > 0 && rvsdg_overflow != "false" {
        let _ = writeln!(&mut query_body, "(assert (not {rvsdg_overflow}))");
    }
    let _ = writeln!(&mut query_body, "(assert (or {}))", diffs.join(" "));

    match run_z3_query(&query_body) {
        Ok(TvVerdict::ProvenEquivalent) => {}
        Ok(TvVerdict::Counterexample(model)) => {
            return Err(format!(
                "AGX grid Z3 TV FAILED (SAT counterexample) on {}: {model}",
                func.name
            ));
        }
        Ok(TvVerdict::Unknown(reason)) => {
            return Err(format!(
                "AGX grid Z3 TV FAILED (UNKNOWN) on {}: {reason}",
                func.name
            ));
        }
        Err(e) => {
            return Err(format!(
                "AGX grid Z3 TV FAILED (solver error) on {}: {e}",
                func.name
            ));
        }
    }

    // Also check whether the RVSDG loop provably terminates within `unroll` for all inputs.
    let complete_for_all_inputs = if theta_depth == 0 || rvsdg_overflow == "false" {
        true
    } else {
        let mut term_q = format!("(set-logic {logic})\n");
        term_q.push_str(&smt.body);
        let _ = writeln!(&mut term_q, "(assert {rvsdg_overflow})");
        matches!(run_z3_query(&term_q), Ok(TvVerdict::ProvenEquivalent))
    };

    let full_smt2 = format!("{query_body}(check-sat)\n");
    let wit = VerifiedZ3Witness::from_live_verdict(full_smt2.as_bytes(), true)?;
    let cert = IsCompiledFromCert::seal_with_witness(
        IcfTarget::MetalAir,
        raw_src,
        &art.binarch_bytes,
        &wit,
    )?;
    let smt2_bytes = full_smt2.len();
    Ok((
        cert,
        smt2_bytes,
        loop_unroll_bound,
        complete_for_all_inputs,
        smt.uses_float_uf,
        smt.uses_gpu_uf,
    ))
}
