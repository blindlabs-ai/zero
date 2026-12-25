// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Structured RVSDG (device buffers + `Theta` loops + `Gamma` branches + 2D grid + `f32`/`i32`/`u32`)
//! lowering into Apple Silicon M2 Max G14X AGX machine code, executable Metal Shading Language
//! (`MSL`), and multi-slice driver-envelope `MTLBinaryArchive`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, RegionId};

use super::binarch::{build_agx_driver_binarch, locate_agx_code};
use super::grid_util::{
    cmp_to_agx_cond, cmp_to_agx_fcond, cmp_to_msl_op, elem_ty_to_agx_fmt, is_gid_x_name,
    is_gid_y_name, msl_elem_ty,
};
use super::isa::{
    AGX_SR_GID_X, AGX_SR_GID_Y, BITCNT_BITNOT, BITCNT_LZCNT, BITCNT_POPCNT, BITCNT_TZCNT,
    BITOP_LUT_AND, BITOP_LUT_OR, BITOP_LUT_XOR, FCVT_F32_TO_I32, FCVT_FABS32, FCVT_FNEG32,
    FCVT_FSQRT32, FCVT_I32_TO_F32, FCVT_U32_TO_F32, ICMP_GTS, ICMP_GTU, ICMP_LTS, ICMP_LTU,
    IDIV_MODE_SDIV, IDIV_MODE_SREM, IDIV_MODE_UDIV, IDIV_MODE_UREM, SHIFT_MODE_REG_ASHR,
    SHIFT_MODE_REG_LEFT, SHIFT_MODE_REG_LSHR, UNIFORM_MODE_CONST_I32, UNIFORM_MODE_INVERT_MASK,
    UNIFORM_MODE_LOAD_SLOT, UNIFORM_MODE_MASK_AND_NZ, UNIFORM_MODE_POP_MASK,
    UNIFORM_MODE_PUSH_MASK_COPY, UNIFORM_MODE_PUSH_MASK_NZ, encode_agx_bitcnt, encode_agx_bitop,
    encode_agx_device_load, encode_agx_device_store, encode_agx_fadd32, encode_agx_fcmp,
    encode_agx_fcvt, encode_agx_fdiv32, encode_agx_ffma32, encode_agx_fmax32, encode_agx_fmin32,
    encode_agx_fmul32, encode_agx_fsub32, encode_agx_get_sr, encode_agx_iadd, encode_agx_icmp,
    encode_agx_idiv, encode_agx_imul, encode_agx_ishl, encode_agx_isub, encode_agx_jmp_if_nz,
    encode_agx_mov, encode_agx_select, encode_agx_st_uniform, encode_agx_stop, encode_agx_wait,
};

/// Compiled multi-buffer / loop / 2D-grid Apple M2 Max G14X AGX kernel artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledAgxGridArtifact {
    pub fn_name: String,
    pub buffer_count: usize,
    pub uniform_params: Vec<String>,
    pub uses_gid_x: bool,
    pub uses_gid_y: bool,
    pub loop_count: usize,
    pub branch_count: usize,
    pub agx_code: Vec<u8>,
    pub binarch_bytes: Vec<u8>,
    pub msl: String,
    pub agx_insn_count: usize,
}

struct GridEmitState<'a> {
    func: &'a Function,
    code: Vec<u8>,
    insns: usize,
    next_reg: u8,
    node_reg: BTreeMap<NodeId, u8>,
    node_ty: BTreeMap<NodeId, ElemTy>,
    node_var: BTreeMap<NodeId, String>,
    uniform_params: Vec<String>,
    buf_len_slot: BTreeMap<u8, u8>,
    uses_gid_x: bool,
    uses_gid_y: bool,
    loop_count: usize,
    branch_count: usize,
    msl_body: String,
}

impl<'a> GridEmitState<'a> {
    fn new(func: &'a Function) -> Self {
        let mut node_ty = BTreeMap::new();
        for n in &func.nodes {
            node_ty.insert(n.id, n.ty);
        }
        Self {
            func,
            code: Vec::with_capacity(func.nodes.len() * 8 + 32),
            insns: 0,
            next_reg: 0,
            node_reg: BTreeMap::new(),
            node_ty,
            node_var: BTreeMap::new(),
            uniform_params: Vec::new(),
            buf_len_slot: BTreeMap::new(),
            uses_gid_x: false,
            uses_gid_y: false,
            loop_count: 0,
            branch_count: 0,
            msl_body: String::new(),
        }
    }

    fn alloc_reg(&mut self) -> Result<u8, String> {
        if self.next_reg >= 30 {
            return Err("AGX grid register pressure exceeded 30 live GPRs (r30/r31 reserved)".into());
        }
        let r = self.next_reg;
        self.next_reg += 1;
        Ok(r)
    }

    fn alloc_uniform(&mut self, name: String) -> Result<u8, String> {
        if let Some(pos) = self.uniform_params.iter().position(|u| u == &name) {
            return Ok(pos as u8);
        }
        if self.uniform_params.len() >= 120 {
            return Err("AGX uniform parameter count exceeds 120 slots".into());
        }
        let slot = self.uniform_params.len() as u8;
        self.uniform_params.push(name);
        Ok(slot)
    }

    fn push_insn(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
        self.insns += 1;
    }

    fn reg_of(&self, id: NodeId) -> Result<u8, String> {
        self.node_reg
            .get(&id)
            .copied()
            .ok_or_else(|| format!("AGX grid lowering missing register for node {id}"))
    }

    fn var_of(&self, id: NodeId) -> Result<&str, String> {
        self.node_var
            .get(&id)
            .map(String::as_str)
            .ok_or_else(|| format!("AGX MSL lowering missing var for node {id}"))
    }

    fn ty_of(&self, id: NodeId) -> ElemTy {
        self.node_ty.get(&id).copied().unwrap_or(ElemTy::U32)
    }

    fn buf_elem_ty(&self, buf_id: u8) -> ElemTy {
        self.func
            .bufs
            .iter()
            .find(|b| b.id == buf_id)
            .map(|b| b.elem_ty)
            .unwrap_or(ElemTy::U32)
    }

    fn emit_indent(out: &mut String, depth: usize) {
        for _ in 0..depth {
            out.push_str("    ");
        }
    }

    fn emit_region(&mut self, region_id: RegionId, depth: usize) -> Result<(), String> {
        let reg = self
            .func
            .regions
            .get(region_id as usize)
            .ok_or_else(|| format!("missing RVSDG region {region_id}"))?
            .clone();

        for &nid in &reg.nodes {
            let node = self
                .func
                .nodes
                .get(nid as usize)
                .ok_or_else(|| format!("missing RVSDG node {nid}"))?
                .clone();
            self.emit_node(nid, node.ty, &node.op, depth)?;
        }
        Ok(())
    }

    fn emit_node(
        &mut self,
        nid: NodeId,
        ty: ElemTy,
        op: &Op,
        depth: usize,
    ) -> Result<(), String> {
        let vname = format!("v{nid}");
        let mty = msl_elem_ty(ty);
        match *op {
            Op::RegionArg { .. } | Op::MemInit | Op::BufPtr(_) => {}
            Op::SliceLen(buf_id) => {
                let slot = match self.buf_len_slot.get(&buf_id).copied() {
                    Some(s) => s,
                    None => {
                        let s = self.alloc_uniform(format!("len_buf{buf_id}"))?;
                        self.buf_len_slot.insert(buf_id, s);
                        s
                    }
                };
                let dst = self.alloc_reg()?;
                let insn = encode_agx_st_uniform(dst, slot, UNIFORM_MODE_LOAD_SLOT, 0)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})_zero_u[{slot}u];");
                self.node_var.insert(nid, vname);
            }
            Op::ConstInt(v) => {
                let dst = self.alloc_reg()?;
                let insn = encode_agx_st_uniform(dst, 0, UNIFORM_MODE_CONST_I32, v as u32)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({}u);", v as u32);
                self.node_var.insert(nid, vname);
            }
            Op::ConstF32(bits) => {
                let dst = self.alloc_reg()?;
                let insn = encode_agx_st_uniform(dst, 0, UNIFORM_MODE_CONST_I32, bits)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "float {vname} = as_type<float>(0x{bits:08x}u);");
                self.node_var.insert(nid, vname);
            }
            Op::ConstF64(bits) => {
                let f32_bits = (f64::from_bits(bits) as f32).to_bits();
                let dst = self.alloc_reg()?;
                let insn = encode_agx_st_uniform(dst, 0, UNIFORM_MODE_CONST_I32, f32_bits)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(
                    &mut self.msl_body,
                    "float {vname} = as_type<float>(0x{f32_bits:08x}u);"
                );
                self.node_var.insert(nid, vname);
            }
            Op::BoundsCheck { idx, .. } => {
                let r = self.reg_of(idx)?;
                self.node_reg.insert(nid, r);
                let iv = self.var_of(idx)?.to_owned();
                self.node_var.insert(nid, iv);
            }
            Op::SafetyAssert { .. } | Op::CheckGen { .. } | Op::Init { .. } => {}
            Op::Load { buf, idx, .. } => {
                let ir = self.reg_of(idx)?;
                let dst = self.alloc_reg()?;
                let fmt = elem_ty_to_agx_fmt(self.buf_elem_ty(buf));
                let insn = encode_agx_device_load(dst, buf, fmt, ir)?;
                self.push_insn(&insn);
                let w = encode_agx_wait(0);
                self.push_insn(&w);
                self.node_reg.insert(nid, dst);
                let iv = self.var_of(idx)?.to_owned();
                let bty = msl_elem_ty(self.buf_elem_ty(buf));
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})(({bty})buf{buf}[(uint)({iv})]);");
                self.node_var.insert(nid, vname);
            }
            Op::Store { buf, idx, val, .. } => {
                let ir = self.reg_of(idx)?;
                let sr = self.reg_of(val)?;
                let fmt = elem_ty_to_agx_fmt(self.buf_elem_ty(buf));
                let insn = encode_agx_device_store(sr, buf, fmt, ir)?;
                self.push_insn(&insn);
                let iv = self.var_of(idx)?.to_owned();
                let vv = self.var_of(val)?.to_owned();
                let bty = msl_elem_ty(self.buf_elem_ty(buf));
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "buf{buf}[(uint)({iv})] = ({bty})({vv});");
            }
            Op::Add(a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                if ty.is_float() {
                    let insn = encode_agx_fadd32(dst, ra, rb)?;
                    self.push_insn(&insn);
                } else {
                    let insn = encode_agx_iadd(dst, ra, rb)?;
                    self.push_insn(&insn);
                }
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({va}) + ({mty})({vb});");
                self.node_var.insert(nid, vname);
            }
            Op::Sub(a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                if ty.is_float() {
                    let insn = encode_agx_fsub32(dst, ra, rb)?;
                    self.push_insn(&insn);
                } else {
                    let insn = encode_agx_isub(dst, ra, rb)?;
                    self.push_insn(&insn);
                }
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({va}) - ({mty})({vb});");
                self.node_var.insert(nid, vname);
            }
            Op::Mul(a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                if ty.is_float() {
                    let insn = encode_agx_fmul32(dst, ra, rb)?;
                    self.push_insn(&insn);
                } else {
                    let insn = encode_agx_imul(dst, ra, rb)?;
                    self.push_insn(&insn);
                }
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({va}) * ({mty})({vb});");
                self.node_var.insert(nid, vname);
            }
            Op::Div(a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                if ty.is_float() {
                    let insn = encode_agx_fdiv32(dst, ra, rb)?;
                    self.push_insn(&insn);
                } else {
                    let mode = if ty.is_signed() { IDIV_MODE_SDIV } else { IDIV_MODE_UDIV };
                    let insn = encode_agx_idiv(dst, ra, rb, mode)?;
                    self.push_insn(&insn);
                }
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({va}) / ({mty})({vb});");
                self.node_var.insert(nid, vname);
            }
            Op::Rem(a, b) if !ty.is_float() => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                let mode = if ty.is_signed() { IDIV_MODE_SREM } else { IDIV_MODE_UREM };
                let insn = encode_agx_idiv(dst, ra, rb, mode)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({va}) % ({mty})({vb});");
                self.node_var.insert(nid, vname);
            }
            Op::BitNot(a) | Op::Popcnt(a) | Op::Tzcnt(a) | Op::Lzcnt(a) => {
                let (ra, dst) = (self.reg_of(a)?, self.alloc_reg()?);
                let (mode, mfn) = match *op {
                    Op::Popcnt(_) => (BITCNT_POPCNT, "popcount"),
                    Op::Tzcnt(_) => (BITCNT_TZCNT, "ctz"),
                    Op::Lzcnt(_) => (BITCNT_LZCNT, "clz"),
                    _ => (BITCNT_BITNOT, "~"),
                };
                let insn = encode_agx_bitcnt(dst, ra, mode)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                let va = self.var_of(a)?.to_owned();
                Self::emit_indent(&mut self.msl_body, depth);
                if mfn == "~" {
                    let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})(~(uint)({va}));");
                } else {
                    let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty}){mfn}((uint)({va}));");
                }
                self.node_var.insert(nid, vname);
            }
            Op::Abs(a) => {
                let (ra, dst) = (self.reg_of(a)?, self.alloc_reg()?);
                if ty.is_float() {
                    let insn = encode_agx_fcvt(dst, ra, FCVT_FABS32)?;
                    self.push_insn(&insn);
                } else {
                    let z = encode_agx_st_uniform(30, 0, UNIFORM_MODE_CONST_I32, 0)?;
                    self.push_insn(&z);
                    let neg = encode_agx_isub(31, 30, ra)?;
                    self.push_insn(&neg);
                    let lt = encode_agx_icmp(30, ra, 30, ICMP_LTS)?;
                    self.push_insn(&lt);
                    let sel = encode_agx_select(dst, 30, 31, ra)?;
                    self.push_insn(&sel);
                }
                self.node_reg.insert(nid, dst);
                let va = self.var_of(a)?.to_owned();
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = abs(({mty})({va}));");
                self.node_var.insert(nid, vname);
            }
            Op::Min(a, b) | Op::Max(a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                let is_min = matches!(*op, Op::Min(_, _));
                if ty.is_float() {
                    let insn = if is_min { encode_agx_fmin32(dst, ra, rb)? } else { encode_agx_fmax32(dst, ra, rb)? };
                    self.push_insn(&insn);
                } else {
                    let cond = match (is_min, ty.is_signed()) {
                        (true, true) => ICMP_LTS,
                        (true, false) => ICMP_LTU,
                        (false, true) => ICMP_GTS,
                        (false, false) => ICMP_GTU,
                    };
                    let cmp = encode_agx_icmp(30, ra, rb, cond)?;
                    self.push_insn(&cmp);
                    let sel = encode_agx_select(dst, 30, ra, rb)?;
                    self.push_insn(&sel);
                }
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                let mfn = if is_min { "min" } else { "max" };
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = {mfn}(({mty})({va}), ({mty})({vb}));");
                self.node_var.insert(nid, vname);
            }
            Op::Fma(a, b, c) => {
                let (ra, rb, rc, dst) = (
                    self.reg_of(a)?,
                    self.reg_of(b)?,
                    self.reg_of(c)?,
                    self.alloc_reg()?,
                );
                let insn = encode_agx_ffma32(dst, ra, rb, rc)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                let (va, vb, vc) = (
                    self.var_of(a)?.to_owned(),
                    self.var_of(b)?.to_owned(),
                    self.var_of(c)?.to_owned(),
                );
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "float {vname} = fma({va}, {vb}, {vc});");
                self.node_var.insert(nid, vname);
            }
            Op::FSqrt(a) => {
                let (ra, dst) = (self.reg_of(a)?, self.alloc_reg()?);
                let insn = encode_agx_fcvt(dst, ra, FCVT_FSQRT32)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                let va = self.var_of(a)?.to_owned();
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "float {vname} = sqrt((float)({va}));");
                self.node_var.insert(nid, vname);
            }
            Op::Neg(a) => {
                let (ra, dst) = (self.reg_of(a)?, self.alloc_reg()?);
                if ty.is_float() {
                    let insn = encode_agx_fcvt(dst, ra, FCVT_FNEG32)?;
                    self.push_insn(&insn);
                } else {
                    let z = encode_agx_st_uniform(30, 0, UNIFORM_MODE_CONST_I32, 0)?;
                    self.push_insn(&z);
                    let insn = encode_agx_isub(dst, 30, ra)?;
                    self.push_insn(&insn);
                }
                self.node_reg.insert(nid, dst);
                let va = self.var_of(a)?.to_owned();
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = -({mty})({va});");
                self.node_var.insert(nid, vname);
            }
            Op::BitAnd(a, b) | Op::BitOr(a, b) | Op::BitXor(a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                let (lut, mop) = match *op {
                    Op::BitAnd(_, _) => (BITOP_LUT_AND, "&"),
                    Op::BitOr(_, _) => (BITOP_LUT_OR, "|"),
                    _ => (BITOP_LUT_XOR, "^"),
                };
                let insn = encode_agx_bitop(dst, ra, rb, lut)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(
                    &mut self.msl_body,
                    "{mty} {vname} = ({mty})((uint)({va}) {mop} (uint)({vb}));"
                );
                self.node_var.insert(nid, vname);
            }
            Op::Shl(a, b) | Op::Ushr(a, b) | Op::Shr(a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                let (mode, msl_expr_fmt) = match *op {
                    Op::Shl(_, _) => (SHIFT_MODE_REG_LEFT, "<<"),
                    Op::Ushr(_, _) => (SHIFT_MODE_REG_LSHR, ">>"),
                    _ => (
                        if ty.is_signed() { SHIFT_MODE_REG_ASHR } else { SHIFT_MODE_REG_LSHR },
                        ">>",
                    ),
                };
                let insn = encode_agx_ishl(dst, ra, rb, mode, 0)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(
                    &mut self.msl_body,
                    "{mty} {vname} = ({mty})(({mty})({va}) {msl_expr_fmt} ((uint)({vb}) & 31u));"
                );
                self.node_var.insert(nid, vname);
            }
            Op::Cmp(kind, a, b) => {
                let (ra, rb, dst) = (self.reg_of(a)?, self.reg_of(b)?, self.alloc_reg()?);
                let a_ty = self.ty_of(a);
                if a_ty.is_float() {
                    let insn = encode_agx_fcmp(dst, ra, rb, cmp_to_agx_fcond(kind))?;
                    self.push_insn(&insn);
                } else {
                    let cond = cmp_to_agx_cond(kind, a_ty.is_signed());
                    let insn = encode_agx_icmp(dst, ra, rb, cond)?;
                    self.push_insn(&insn);
                }
                self.node_reg.insert(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                let cop = cmp_to_msl_op(kind);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "uint {vname} = (({va}) {cop} ({vb})) ? 1u : 0u;");
                self.node_var.insert(nid, vname);
            }
            Op::Select { cond, t_val, f_val } => {
                let (rc, rt, rf, dst) = (
                    self.reg_of(cond)?,
                    self.reg_of(t_val)?,
                    self.reg_of(f_val)?,
                    self.alloc_reg()?,
                );
                let insn = encode_agx_select(dst, rc, rt, rf)?;
                self.push_insn(&insn);
                self.node_reg.insert(nid, dst);
                let (vc, vt, vf) = (
                    self.var_of(cond)?.to_owned(),
                    self.var_of(t_val)?.to_owned(),
                    self.var_of(f_val)?.to_owned(),
                );
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({vc} != 0u) ? ({vt}) : ({vf});");
                self.node_var.insert(nid, vname);
            }
            Op::Cast { val, to, signed } => {
                let ra = self.reg_of(val)?;
                let src_ty = self.ty_of(val);
                let dst = self.alloc_reg()?;
                if to.is_float() && !src_ty.is_float() {
                    let mode = if signed || src_ty.is_signed() {
                        FCVT_I32_TO_F32
                    } else {
                        FCVT_U32_TO_F32
                    };
                    let insn = encode_agx_fcvt(dst, ra, mode)?;
                    self.push_insn(&insn);
                } else if !to.is_float() && src_ty.is_float() {
                    let insn = encode_agx_fcvt(dst, ra, FCVT_F32_TO_I32)?;
                    self.push_insn(&insn);
                } else {
                    let insn = encode_agx_mov(dst, ra)?;
                    self.push_insn(&insn);
                }
                self.node_reg.insert(nid, dst);
                let va = self.var_of(val)?.to_owned();
                let to_m = msl_elem_ty(to);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{to_m} {vname} = ({to_m})({va});");
                self.node_var.insert(nid, vname);
            }
            Op::Theta { ref inputs, body, ref output_tys } => {
                self.emit_theta(nid, inputs, body, output_tys, depth)?;
            }
            Op::Gamma { pred, ref inputs, ref branches, ref output_tys } => {
                self.emit_gamma(nid, pred, inputs, branches, output_tys, depth)?;
            }
            Op::Project { owner, index } => {
                if ty.is_mem_token() || ty.is_ptr() {
                    return Ok(());
                }
                let key = format!("proj_{owner}_{index}");
                if let Some(r) = self.node_reg.get(&nid).copied() {
                    self.node_reg.insert(nid, r);
                } else {
                    return Err(format!("AGX grid missing pre-bound projection {key}"));
                }
            }
            ref other => {
                return Err(format!("unsupported RVSDG op for AGX grid lowering: {other:?}"));
            }
        }
        Ok(())
    }

    fn emit_theta(
        &mut self,
        theta_id: NodeId,
        inputs: &[NodeId],
        body_rid: RegionId,
        output_tys: &[ElemTy],
        depth: usize,
    ) -> Result<(), String> {
        self.loop_count += 1;
        let body = self
            .func
            .regions
            .get(body_rid as usize)
            .ok_or("missing Theta body region")?
            .clone();
        if body.arguments.len() != inputs.len() {
            return Err("Theta body arity mismatch".into());
        }
        let mut carry_regs: Vec<Option<u8>> = Vec::with_capacity(inputs.len());
        let mut carry_vars: Vec<Option<String>> = Vec::with_capacity(inputs.len());
        for (idx, (&inp, &arg_nid)) in inputs.iter().zip(body.arguments.iter()).enumerate() {
            let oty = output_tys.get(idx).copied().unwrap_or_else(|| self.ty_of(inp));
            if oty.is_mem_token() || oty.is_ptr() {
                carry_regs.push(None);
                carry_vars.push(None);
                continue;
            }
            let src_r = self.reg_of(inp)?;
            let c_reg = self.alloc_reg()?;
            let mv = encode_agx_mov(c_reg, src_r)?;
            self.push_insn(&mv);
            self.node_reg.insert(arg_nid, c_reg);
            let cname = format!("th{theta_id}_s{idx}");
            let src_v = self.var_of(inp)?.to_owned();
            Self::emit_indent(&mut self.msl_body, depth);
            let _ = writeln!(&mut self.msl_body, "{} {cname} = {src_v};", msl_elem_ty(oty));
            self.node_var.insert(arg_nid, cname.clone());
            carry_regs.push(Some(c_reg));
            carry_vars.push(Some(cname));
        }

        // Push SIMT execution mask so lanes with divergent trip counts freeze upon exit.
        self.push_insn(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_PUSH_MASK_COPY, 0)?);
        let loop_head = self.code.len();
        Self::emit_indent(&mut self.msl_body, depth);
        self.msl_body.push_str("for (;;) {\n");
        let saved_reg = self.next_reg;
        self.emit_region(body_rid, depth + 1)?;
        self.next_reg = saved_reg;

        let pred_nid = body
            .theta_continue_pred()
            .ok_or("Theta body missing continue predicate")?;
        let pred_reg = self.reg_of(pred_nid)?;
        let pred_var = self.var_of(pred_nid)?.to_owned();
        let back_edges = body.theta_back_edge_results();
        if back_edges.len() != inputs.len() {
            return Err("Theta back-edge count mismatch".into());
        }
        // Snapshot back-edge next values into MSL temps & G14X regs cleanly.
        let mut next_msl_vars = Vec::with_capacity(back_edges.len());
        for (idx, &be_nid) in back_edges.iter().enumerate() {
            if let (Some(c_reg), Some(c_var)) = (carry_regs[idx], &carry_vars[idx]) {
                let be_r = self.reg_of(be_nid)?;
                if be_r != c_reg {
                    let mv = encode_agx_mov(c_reg, be_r)?;
                    self.push_insn(&mv);
                }
                let bv = self.var_of(be_nid)?.to_owned();
                let tv = format!("th{theta_id}_n{idx}");
                let oty = output_tys.get(idx).copied().unwrap_or(ElemTy::U32);
                Self::emit_indent(&mut self.msl_body, depth + 1);
                let _ = writeln!(&mut self.msl_body, "{} {tv} = {bv};", msl_elem_ty(oty));
                next_msl_vars.push((c_var.clone(), tv));
            }
        }
        for (c_var, tv) in next_msl_vars {
            Self::emit_indent(&mut self.msl_body, depth + 1);
            let _ = writeln!(&mut self.msl_body, "{c_var} = {tv};");
        }
        Self::emit_indent(&mut self.msl_body, depth + 1);
        let _ = writeln!(&mut self.msl_body, "if ({pred_var} == 0u) break;");
        Self::emit_indent(&mut self.msl_body, depth);
        self.msl_body.push_str("}\n");

        // Narrow SIMT execution mask to lanes continuing, loop while any lane remains active, then pop.
        self.push_insn(&encode_agx_st_uniform(pred_reg, 0, UNIFORM_MODE_MASK_AND_NZ, 0)?);
        let back_jmp_off = self.code.len();
        let back_delta = (loop_head as isize) - (back_jmp_off as isize);
        let d32 = i32::try_from(back_delta).map_err(|_| "Theta back-edge delta overflow")?;
        let jmp = encode_agx_jmp_if_nz(pred_reg, d32)?;
        self.push_insn(&jmp);
        self.push_insn(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_POP_MASK, 0)?);

        // Bind any `Project { owner: theta_id, index }` nodes in parent region.
        for n in &self.func.nodes {
            if let Op::Project { owner, index } = n.op
                && owner == theta_id
                && let Some(Some(r)) = carry_regs.get(index)
                && let Some(Some(v)) = carry_vars.get(index)
            {
                self.node_reg.insert(n.id, *r);
                self.node_var.insert(n.id, v.clone());
            }
        }
        Ok(())
    }

    fn emit_gamma(
        &mut self,
        gamma_id: NodeId,
        pred: NodeId,
        inputs: &[NodeId],
        branches: &[RegionId],
        output_tys: &[ElemTy],
        depth: usize,
    ) -> Result<(), String> {
        if branches.len() != 2 {
            return Err(format!("AGX grid Gamma supports 2 branches, got {}", branches.len()));
        }
        self.branch_count += 1;
        let pred_reg = self.reg_of(pred)?;
        let pred_var = self.var_of(pred)?.to_owned();

        let mut out_regs: Vec<Option<u8>> = Vec::with_capacity(output_tys.len());
        let mut out_vars: Vec<Option<String>> = Vec::with_capacity(output_tys.len());
        for (idx, &oty) in output_tys.iter().enumerate() {
            if oty.is_mem_token() || oty.is_ptr() {
                out_regs.push(None);
                out_vars.push(None);
                continue;
            }
            let r = self.alloc_reg()?;
            let nm = format!("gm{gamma_id}_o{idx}");
            Self::emit_indent(&mut self.msl_body, depth);
            let _ = writeln!(&mut self.msl_body, "{} {nm} = ({})0;", msl_elem_ty(oty), msl_elem_ty(oty));
            out_regs.push(Some(r));
            out_vars.push(Some(nm));
        }

        // Predicated SIMT Gamma via hardware execution-mask stack:
        // Branch 1 executes for lanes with `pred != 0`; Branch 0 for lanes with `pred == 0`.
        self.push_insn(&encode_agx_st_uniform(pred_reg, 0, UNIFORM_MODE_PUSH_MASK_NZ, 0)?);

        Self::emit_indent(&mut self.msl_body, depth);
        let _ = writeln!(&mut self.msl_body, "if ({pred_var} != 0u) {{");
        let b1 = self.func.regions[branches[1] as usize].clone();
        for (&inp, &arg_nid) in inputs.iter().zip(b1.arguments.iter()) {
            if let Some(r) = self.node_reg.get(&inp).copied() {
                self.node_reg.insert(arg_nid, r);
            }
            if let Some(v) = self.node_var.get(&inp).cloned() {
                self.node_var.insert(arg_nid, v);
            }
        }
        let saved_reg = self.next_reg;
        self.emit_region(branches[1], depth + 1)?;
        for (idx, &res_nid) in b1.results.iter().enumerate() {
            if let (Some(or), Some(ref ov)) = (out_regs.get(idx).copied().flatten(), out_vars.get(idx).and_then(|x| x.as_ref())) {
                let rr = self.reg_of(res_nid)?;
                let mv = encode_agx_mov(or, rr)?;
                self.push_insn(&mv);
                let rv = self.var_of(res_nid)?.to_owned();
                Self::emit_indent(&mut self.msl_body, depth + 1);
                let _ = writeln!(&mut self.msl_body, "{ov} = {rv};");
            }
        }
        self.next_reg = saved_reg;

        self.push_insn(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_INVERT_MASK, 0)?);
        Self::emit_indent(&mut self.msl_body, depth);
        self.msl_body.push_str("} else {\n");
        let b0 = self.func.regions[branches[0] as usize].clone();
        for (&inp, &arg_nid) in inputs.iter().zip(b0.arguments.iter()) {
            if let Some(r) = self.node_reg.get(&inp).copied() {
                self.node_reg.insert(arg_nid, r);
            }
            if let Some(v) = self.node_var.get(&inp).cloned() {
                self.node_var.insert(arg_nid, v);
            }
        }
        self.emit_region(branches[0], depth + 1)?;
        for (idx, &res_nid) in b0.results.iter().enumerate() {
            if let (Some(or), Some(ref ov)) = (out_regs.get(idx).copied().flatten(), out_vars.get(idx).and_then(|x| x.as_ref())) {
                let rr = self.reg_of(res_nid)?;
                let mv = encode_agx_mov(or, rr)?;
                self.push_insn(&mv);
                let rv = self.var_of(res_nid)?.to_owned();
                Self::emit_indent(&mut self.msl_body, depth + 1);
                let _ = writeln!(&mut self.msl_body, "{ov} = {rv};");
            }
        }
        self.next_reg = saved_reg;
        self.push_insn(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_POP_MASK, 0)?);

        Self::emit_indent(&mut self.msl_body, depth);
        self.msl_body.push_str("}\n");

        for n in &self.func.nodes {
            if let Op::Project { owner, index } = n.op
                && owner == gamma_id
                && let Some(Some(r)) = out_regs.get(index)
                && let Some(Some(v)) = out_vars.get(index)
            {
                self.node_reg.insert(n.id, *r);
                self.node_var.insert(n.id, v.clone());
            }
        }
        Ok(())
    }
}

/// Compile a device-buffer / loop / 2D-grid RVSDG `Function` into raw G14X AGX machine code,
/// executable Metal Shading Language (`MSL`), and an Apple M2 Max driver-envelope `MTLBinaryArchive`.
pub fn compile_grid_rvsdg_to_agx_g14x(
    func: &Function,
) -> Result<CompiledAgxGridArtifact, String> {
    let root = func.regions.first().ok_or("empty RVSDG function")?.clone();
    let mut st = GridEmitState::new(func);

    // Bind root scalar parameters: `gid`/`gx` -> sr80, `gid_y`/`gy` -> sr83, others -> uniform slots.
    for (p_idx, p) in func.params.iter().enumerate() {
        let Some(&arg_nid) = root.arguments.get(p_idx) else {
            continue;
        };
        if p.buf.is_some() || p.ty.is_mem_token() || p.ty.is_ptr() {
            continue;
        }
        let dst = st.alloc_reg()?;
        let mty = msl_elem_ty(p.ty);
        if is_gid_x_name(&p.name) {
            st.uses_gid_x = true;
            let insn = encode_agx_get_sr(dst, AGX_SR_GID_X)?;
            st.push_insn(&insn);
            let _ = writeln!(&mut st.msl_body, "    {mty} p_{} = ({mty})_gid.x;", p.name);
        } else if is_gid_y_name(&p.name) {
            st.uses_gid_y = true;
            let insn = encode_agx_get_sr(dst, AGX_SR_GID_Y)?;
            st.push_insn(&insn);
            let _ = writeln!(&mut st.msl_body, "    {mty} p_{} = ({mty})_gid.y;", p.name);
        } else {
            let slot = st.alloc_uniform(p.name.clone())?;
            let insn = encode_agx_st_uniform(dst, slot, UNIFORM_MODE_LOAD_SLOT, 0)?;
            st.push_insn(&insn);
            let _ = writeln!(&mut st.msl_body, "    {mty} p_{} = ({mty})_zero_u[{slot}u];", p.name);
        }
        st.node_reg.insert(arg_nid, dst);
        st.node_var.insert(arg_nid, format!("p_{}", p.name));
    }

    st.emit_region(0, 1)?;

    // If the function returns a non-MemToken scalar, move it into `r0` for scalar/interpreter readout.
    if let Some(&ret_nid) = root.results.first()
        && !st.ty_of(ret_nid).is_mem_token()
        && let Ok(rr) = st.reg_of(ret_nid)
        && rr != 0
    {
        let mv = encode_agx_mov(0, rr)?;
        st.push_insn(&mv);
    }
    st.push_insn(&encode_agx_stop());

    // Assemble complete executable Metal Shading Language kernel source.
    let mut msl = String::with_capacity(st.msl_body.len() + 512);
    msl.push_str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    let _ = writeln!(&mut msl, "kernel void {}(", func.name);
    for b in &func.bufs {
        let qual = match b.access {
            BufAccess::ReadOnly | BufAccess::LookupTable(_) => "device const",
            BufAccess::MutNoAlias => "device",
        };
        let bty = msl_elem_ty(b.elem_ty);
        let _ = writeln!(&mut msl, "    {qual} {bty}* buf{} [[buffer({})]],", b.id, b.id);
    }
    let u_buf_idx = func.bufs.iter().map(|b| usize::from(b.id) + 1).max().unwrap_or(0);
    if !st.uniform_params.is_empty() {
        let _ = writeln!(&mut msl, "    constant uint* _zero_u [[buffer({u_buf_idx})]],");
    }
    msl.push_str("    uint2 _gid [[thread_position_in_grid]]\n) {\n");
    msl.push_str(&st.msl_body);
    msl.push_str("}\n");

    let n_bufs = (func.bufs.len() + usize::from(!st.uniform_params.is_empty())) as u32;
    let binarch_bytes = build_agx_driver_binarch(&st.code, &func.name, n_bufs, &msl);
    let span = locate_agx_code(&binarch_bytes)?;
    if binarch_bytes.get(span.file_off + span.main_rel..span.file_off + span.size)
        != Some(st.code.as_slice())
    {
        return Err("AGX driver MTLBinaryArchive round-trip mismatch".into());
    }

    Ok(CompiledAgxGridArtifact {
        fn_name: func.name.clone(),
        buffer_count: func.bufs.len(),
        uniform_params: st.uniform_params,
        uses_gid_x: st.uses_gid_x,
        uses_gid_y: st.uses_gid_y,
        loop_count: st.loop_count,
        branch_count: st.branch_count,
        agx_code: st.code,
        binarch_bytes,
        msl,
        agx_insn_count: st.insns,
    })
}
