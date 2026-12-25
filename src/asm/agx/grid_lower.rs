// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Structured RVSDG (device buffers + `Theta` loops + `Gamma` branches + 2D grid + `f32`/`i32`/`u32`)
//! lowering into Apple Silicon M2 Max G14X AGX machine code, executable Metal Shading Language
//! (`MSL`), and multi-slice driver-envelope `MTLBinaryArchive`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use super::binarch::{build_agx_driver_binarch, locate_agx_code};
use super::grid_lower_gpu::{
    GpuEffectSink, RegPool, RegionLiveness, compute_all_liveness, emit_gpu_host_effect,
    try_emit_scalar_ext_op,
};
use super::grid_util::{
    assemble_msl_kernel, elem_ty_to_agx_fmt, emit_parallel_copy_agx, msl_elem_ty,
    param_name_to_agx_sr,
};
use super::isa::{
    IDIV_MODE_SDIV, IDIV_MODE_SREM, IDIV_MODE_UDIV, IDIV_MODE_UREM, UNIFORM_MODE_CONST_I32,
    UNIFORM_MODE_INVERT_MASK, UNIFORM_MODE_LOAD_SLOT, UNIFORM_MODE_MASK_AND_NZ,
    UNIFORM_MODE_POP_MASK, UNIFORM_MODE_PUSH_MASK_COPY, UNIFORM_MODE_PUSH_MASK_NZ,
    encode_agx_device_load, encode_agx_device_store, encode_agx_fadd32, encode_agx_fdiv32,
    encode_agx_fmul32, encode_agx_fsub32, encode_agx_get_sr, encode_agx_iadd, encode_agx_idiv,
    encode_agx_imul, encode_agx_isub, encode_agx_jmp_if_nz, encode_agx_mov, encode_agx_st_uniform,
    encode_agx_stop, encode_agx_wait,
};

/// Compiled multi-buffer / loop / 2D-grid Apple M2 Max G14X AGX kernel artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledAgxGridArtifact {
    pub fn_name: String,
    pub buffer_count: usize,
    pub uniform_params: Vec<String>,
    pub uses_gid_x: bool,
    pub uses_gid_y: bool,
    pub uses_tg_mem: bool,
    pub uses_simd: bool,
    pub uses_atomics: bool,
    pub peak_live_gprs: u8,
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
    regs: RegPool,
    liveness: Vec<RegionLiveness>,
    referenced_nodes: BTreeSet<NodeId>,
    node_ty: BTreeMap<NodeId, ElemTy>,
    node_var: BTreeMap<NodeId, String>,
    uniform_params: Vec<String>,
    buf_len_slot: BTreeMap<u8, u8>,
    used_sr_attrs: BTreeSet<&'static str>,
    uses_gid_x: bool,
    uses_gid_y: bool,
    uses_tg_mem: bool,
    uses_simd: bool,
    uses_atomics: bool,
    loop_count: usize,
    branch_count: usize,
    msl_body: String,
}

fn collect_all_referenced_nodes(func: &Function) -> BTreeSet<NodeId> {
    let mut used = BTreeSet::new();
    let mut ops = Vec::with_capacity(8);
    for reg in &func.regions {
        for &nid in &reg.nodes {
            if let Some(node) = func.nodes.get(nid as usize) {
                match node.op {
                    Op::BoundsCheck { idx, .. } => {
                        used.insert(idx);
                    }
                    Op::SafetyAssert { .. } | Op::CheckGen { .. } | Op::Init { .. } => {}
                    _ => {
                        ops.clear();
                        node.op.operands(&mut ops);
                        used.extend(ops.iter().copied());
                    }
                }
            }
        }
        used.extend(reg.results.iter().copied());
        for (&guarded, &guard) in &reg.proof_guards {
            used.insert(guarded);
            used.insert(guard);
        }
    }
    used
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
            regs: RegPool::new(),
            liveness: compute_all_liveness(func),
            referenced_nodes: collect_all_referenced_nodes(func),
            node_ty,
            node_var: BTreeMap::new(),
            uniform_params: Vec::new(),
            buf_len_slot: BTreeMap::new(),
            used_sr_attrs: BTreeSet::new(),
            uses_gid_x: false,
            uses_gid_y: false,
            uses_tg_mem: false,
            uses_simd: false,
            uses_atomics: false,
            loop_count: 0,
            branch_count: 0,
            msl_body: String::new(),
        }
    }

    fn alloc_reg(&mut self) -> Result<u8, String> {
        self.regs.alloc_fresh()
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
        self.regs.reg_of(id)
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
        let liv = self.liveness[region_id as usize].clone();

        for (pos, &nid) in reg.nodes.iter().enumerate() {
            let node = self
                .func
                .nodes
                .get(nid as usize)
                .ok_or_else(|| format!("missing RVSDG node {nid}"))?
                .clone();
            self.emit_node(nid, node.ty, &node.op, depth)?;
            let mut ops = Vec::with_capacity(4);
            node.op.operands(&mut ops);
            if let Some(caps) = liv.node_captures.get(&nid) {
                ops.extend_from_slice(caps);
            }
            ops.push(nid);
            self.regs.release_dead_at(&liv, pos, &ops);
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
                if !self.referenced_nodes.contains(&nid) {
                    return Ok(());
                }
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
                self.regs.bind_node(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})_zero_u[{slot}u];");
                self.node_var.insert(nid, vname);
            }
            Op::ConstInt(v) => {
                let dst = self.alloc_reg()?;
                let insn = encode_agx_st_uniform(dst, 0, UNIFORM_MODE_CONST_I32, v as u32)?;
                self.push_insn(&insn);
                self.regs.bind_node(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({}u);", v as u32);
                self.node_var.insert(nid, vname);
            }
            Op::ConstF32(bits) => {
                let dst = self.alloc_reg()?;
                let insn = encode_agx_st_uniform(dst, 0, UNIFORM_MODE_CONST_I32, bits)?;
                self.push_insn(&insn);
                self.regs.bind_node(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "float {vname} = as_type<float>(0x{bits:08x}u);");
                self.node_var.insert(nid, vname);
            }
            Op::ConstF64(bits) => {
                let f32_bits = (f64::from_bits(bits) as f32).to_bits();
                let dst = self.alloc_reg()?;
                let insn = encode_agx_st_uniform(dst, 0, UNIFORM_MODE_CONST_I32, f32_bits)?;
                self.push_insn(&insn);
                self.regs.bind_node(nid, dst);
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(
                    &mut self.msl_body,
                    "float {vname} = as_type<float>(0x{f32_bits:08x}u);"
                );
                self.node_var.insert(nid, vname);
            }
            Op::BoundsCheck { idx, .. } => {
                let r = self.reg_of(idx)?;
                self.regs.bind_node(nid, r);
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
                self.regs.bind_node(nid, dst);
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
                self.regs.bind_node(nid, dst);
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
                self.regs.bind_node(nid, dst);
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
                self.regs.bind_node(nid, dst);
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
                self.regs.bind_node(nid, dst);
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
                self.regs.bind_node(nid, dst);
                let (va, vb) = (self.var_of(a)?.to_owned(), self.var_of(b)?.to_owned());
                Self::emit_indent(&mut self.msl_body, depth);
                let _ = writeln!(&mut self.msl_body, "{mty} {vname} = ({mty})({va}) % ({mty})({vb});");
                self.node_var.insert(nid, vname);
            }
            Op::HostEffect { op_tag, ref args, .. } => {
                let mut sink = GpuEffectSink {
                    code: &mut self.code,
                    insns: &mut self.insns,
                    regs: &mut self.regs,
                    node_ty: &self.node_ty,
                    node_var: &mut self.node_var,
                    msl_body: &mut self.msl_body,
                    uses_tg_mem: &mut self.uses_tg_mem,
                    uses_simd: &mut self.uses_simd,
                    uses_atomics: &mut self.uses_atomics,
                };
                emit_gpu_host_effect(self.func, &mut sink, nid, ty, op_tag, args, depth)?;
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
                if let Some(r) = self.regs.node_reg.get(&nid).copied() {
                    self.regs.bind_node(nid, r);
                } else {
                    return Err(format!("AGX grid missing pre-bound projection {key}"));
                }
            }
            ref other => {
                let mut sink = GpuEffectSink {
                    code: &mut self.code,
                    insns: &mut self.insns,
                    regs: &mut self.regs,
                    node_ty: &self.node_ty,
                    node_var: &mut self.node_var,
                    msl_body: &mut self.msl_body,
                    uses_tg_mem: &mut self.uses_tg_mem,
                    uses_simd: &mut self.uses_simd,
                    uses_atomics: &mut self.uses_atomics,
                };
                if !try_emit_scalar_ext_op(&mut sink, nid, ty, other, depth)? {
                    return Err(format!("unsupported RVSDG op for AGX grid lowering: {other:?}"));
                }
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
            if oty.is_mem_token()
                || oty.is_ptr()
                || self.ty_of(arg_nid).is_mem_token()
                || self.ty_of(arg_nid).is_ptr()
            {
                carry_regs.push(None);
                carry_vars.push(None);
                continue;
            }
            let src_r = self.reg_of(inp)?;
            let c_reg = self.alloc_reg()?;
            let mv = encode_agx_mov(c_reg, src_r)?;
            self.push_insn(&mv);
            self.regs.bind_node(arg_nid, c_reg);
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
        self.emit_region(body_rid, depth + 1)?;

        let pred_nid = body
            .theta_continue_pred()
            .ok_or("Theta body missing continue predicate")?;
        let pred_reg = self.reg_of(pred_nid)?;
        let pred_var = self.var_of(pred_nid)?.to_owned();
        let back_edges = body.theta_back_edge_results();
        if back_edges.len() != inputs.len() {
            return Err("Theta back-edge count mismatch".into());
        }
        // Snapshot back-edge next values into MSL temps & resolve parallel G14X copies via r30.
        // Preserve `pred_reg` in reserved scratch `r31` if any carry register overwrites it.
        let mut next_msl_vars = Vec::with_capacity(back_edges.len());
        let mut copy_pairs = Vec::with_capacity(back_edges.len());
        let mut pred_clobbered = false;
        for (idx, &be_nid) in back_edges.iter().enumerate() {
            if let (Some(c_reg), Some(c_var)) = (carry_regs[idx], &carry_vars[idx]) {
                let be_r = self.reg_of(be_nid)?;
                if be_r != c_reg {
                    copy_pairs.push((c_reg, be_r));
                    if c_reg == pred_reg {
                        pred_clobbered = true;
                    }
                }
                let bv = self.var_of(be_nid)?.to_owned();
                let tv = format!("th{theta_id}_n{idx}");
                let oty = output_tys.get(idx).copied().unwrap_or(ElemTy::U32);
                Self::emit_indent(&mut self.msl_body, depth + 1);
                let _ = writeln!(&mut self.msl_body, "{} {tv} = {bv};", msl_elem_ty(oty));
                next_msl_vars.push((c_var.clone(), tv));
            }
        }
        let (latch_pred_reg, latch_pred_var) = if pred_clobbered {
            self.push_insn(&encode_agx_mov(31, pred_reg)?);
            let pv = format!("th{theta_id}_p");
            Self::emit_indent(&mut self.msl_body, depth + 1);
            let _ = writeln!(&mut self.msl_body, "uint {pv} = (uint)({pred_var});");
            (31, pv)
        } else {
            (pred_reg, pred_var)
        };
        emit_parallel_copy_agx(&copy_pairs, &mut self.code, &mut self.insns)?;
        for (c_var, tv) in next_msl_vars {
            Self::emit_indent(&mut self.msl_body, depth + 1);
            let _ = writeln!(&mut self.msl_body, "{c_var} = {tv};");
        }
        Self::emit_indent(&mut self.msl_body, depth + 1);
        let _ = writeln!(&mut self.msl_body, "if ({latch_pred_var} == 0u) break;");
        Self::emit_indent(&mut self.msl_body, depth);
        self.msl_body.push_str("}\n");

        // Narrow SIMT execution mask to lanes continuing, loop while any lane remains active, then pop.
        self.push_insn(&encode_agx_st_uniform(latch_pred_reg, 0, UNIFORM_MODE_MASK_AND_NZ, 0)?);
        let back_jmp_off = self.code.len();
        let back_delta = (loop_head as isize) - (back_jmp_off as isize);
        let d32 = i32::try_from(back_delta).map_err(|_| "Theta back-edge delta overflow")?;
        let jmp = encode_agx_jmp_if_nz(latch_pred_reg, d32)?;
        self.push_insn(&jmp);
        self.push_insn(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_POP_MASK, 0)?);

        // Bind any `Project { owner: theta_id, index }` nodes in parent region before releasing body.
        for n in &self.func.nodes {
            if let Op::Project { owner, index } = n.op
                && owner == theta_id
                && let Some(Some(r)) = carry_regs.get(index)
                && let Some(Some(v)) = carry_vars.get(index)
            {
                self.regs.bind_node(n.id, *r);
                self.node_var.insert(n.id, v.clone());
            }
        }
        let body_liv = self.liveness[body_rid as usize].clone();
        self.regs.release_region_end(&body_liv);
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
            self.regs.hold_reg(r);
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
            if self.ty_of(arg_nid).is_mem_token() || self.ty_of(arg_nid).is_ptr() {
                continue;
            }
            if let Some(r) = self.regs.node_reg.get(&inp).copied() {
                self.regs.bind_node(arg_nid, r);
            }
            if let Some(v) = self.node_var.get(&inp).cloned() {
                self.node_var.insert(arg_nid, v);
            }
        }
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
        let b1_liv = self.liveness[branches[1] as usize].clone();
        self.regs.release_region_end(&b1_liv);

        self.push_insn(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_INVERT_MASK, 0)?);
        Self::emit_indent(&mut self.msl_body, depth);
        self.msl_body.push_str("} else {\n");
        let b0 = self.func.regions[branches[0] as usize].clone();
        for (&inp, &arg_nid) in inputs.iter().zip(b0.arguments.iter()) {
            if self.ty_of(arg_nid).is_mem_token() || self.ty_of(arg_nid).is_ptr() {
                continue;
            }
            if let Some(r) = self.regs.node_reg.get(&inp).copied() {
                self.regs.bind_node(arg_nid, r);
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
        let b0_liv = self.liveness[branches[0] as usize].clone();
        self.regs.release_region_end(&b0_liv);
        self.push_insn(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_POP_MASK, 0)?);

        Self::emit_indent(&mut self.msl_body, depth);
        self.msl_body.push_str("}\n");

        for n in &self.func.nodes {
            if let Op::Project { owner, index } = n.op
                && owner == gamma_id
                && let Some(Some(r)) = out_regs.get(index)
                && let Some(Some(v)) = out_vars.get(index)
            {
                self.regs.bind_node(n.id, *r);
                self.node_var.insert(n.id, v.clone());
            }
        }
        for r in out_regs.into_iter().flatten() {
            self.regs.release_hold(r);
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

    // Bind root scalar parameters: all 18 hardware SRs via `param_name_to_agx_sr`, others -> uniforms.
    for (p_idx, p) in func.params.iter().enumerate() {
        let Some(&arg_nid) = root.arguments.get(p_idx) else {
            continue;
        };
        if p.buf.is_some() || p.ty.is_mem_token() || p.ty.is_ptr() {
            continue;
        }
        let dst = st.alloc_reg()?;
        let mty = msl_elem_ty(p.ty);
        if let Some((sr, attr, expr)) = param_name_to_agx_sr(&p.name) {
            if sr == super::isa::AGX_SR_GID_X {
                st.uses_gid_x = true;
            } else if sr == super::isa::AGX_SR_GID_Y {
                st.uses_gid_y = true;
            }
            st.used_sr_attrs.insert(attr);
            let insn = encode_agx_get_sr(dst, sr)?;
            st.push_insn(&insn);
            let _ = writeln!(&mut st.msl_body, "    {mty} p_{} = ({mty}){expr};", p.name);
        } else {
            let slot = st.alloc_uniform(p.name.clone())?;
            let insn = encode_agx_st_uniform(dst, slot, UNIFORM_MODE_LOAD_SLOT, 0)?;
            st.push_insn(&insn);
            let _ = writeln!(&mut st.msl_body, "    {mty} p_{} = ({mty})_zero_u[{slot}u];", p.name);
        }
        st.regs.bind_node(arg_nid, dst);
        st.node_var.insert(arg_nid, format!("p_{}", p.name));
    }

    st.emit_region(0, 1)?;

    // If the function returns a non-MemToken scalar, move it into `r0` for scalar/interpreter readout.
    let ret_is_mem = func.return_tys.first().is_some_and(|t| t.is_mem_token());
    if !ret_is_mem
        && let Some(&ret_nid) = root.results.first()
        && !st.ty_of(ret_nid).is_mem_token()
        && let Ok(rr) = st.reg_of(ret_nid)
        && rr != 0
    {
        let mv = encode_agx_mov(0, rr)?;
        st.push_insn(&mv);
    }
    st.push_insn(&encode_agx_stop());

    let msl = assemble_msl_kernel(
        func,
        !st.uniform_params.is_empty(),
        &st.used_sr_attrs,
        st.uses_tg_mem,
        &st.msl_body,
    );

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
        uses_tg_mem: st.uses_tg_mem,
        uses_simd: st.uses_simd,
        uses_atomics: st.uses_atomics,
        peak_live_gprs: st.regs.peak_live_gprs(),
        loop_count: st.loop_count,
        branch_count: st.branch_count,
        agx_code: st.code,
        binarch_bytes,
        msl,
        agx_insn_count: st.insns,
    })
}

/// Optimize `func` through the symplectic color-waist pass targeting Apple G14X AGX,
/// then compile to raw AGX machine code, MSL, and `MTLBinaryArchive`.
pub fn compile_grid_rvsdg_to_agx_g14x_opt(
    func: &Function,
    allow_fp_fma: bool,
) -> Result<(CompiledAgxGridArtifact, crate::opt::symplectic_color::ColorWaistPlan), String> {
    let plan = crate::opt::symplectic_color::optimize_function_via_color_waist(
        func,
        crate::opt::symplectic_color::IsaId::AppleAgxG14x,
        allow_fp_fma,
    )?;
    let art = compile_grid_rvsdg_to_agx_g14x(&plan.opt_func)?;
    Ok((art, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::agx::device::{AgxDevice, AgxDispatchConfig};
    use crate::asm::agx::device_mem::AgxBuffer;
    use crate::asm::agx::isa::{
        AgxInsn, FCVT_FFLOOR32, FCVT_FNEG32, SIMD_OP_SHUFFLE_DYN, SIMD_OP_SUM_U32,
        decode_agx_insn, encode_agx_fldexp32, encode_agx_simd_op, ldexp_f32_exact,
    };
    use crate::fe::kernel_fe::parse_rust_module;
    use crate::ir::{BufAccess, BufDecl, ValueDomain};

    #[test]
    fn w2_floor_ldexp_dyn_shuffle_and_dead_slicelen_knockouts() {
        assert_eq!(ldexp_f32_exact(1.5, 3).to_bits(), 12.0f32.to_bits());
        assert_eq!(ldexp_f32_exact(f32::from_bits(1), 149).to_bits(), 1.0f32.to_bits());
        assert_eq!(ldexp_f32_exact(f32::from_bits(3), -1).to_bits(), 2u32);
        assert_eq!(ldexp_f32_exact(-0.0, 200).to_bits(), (-0.0f32).to_bits());
        assert_eq!(ldexp_f32_exact(1.0, 200), f32::INFINITY);
        assert_eq!(ldexp_f32_exact(-1.0, -200).to_bits(), (-0.0f32).to_bits());
        assert!(ldexp_f32_exact(f32::NAN, 5).is_nan());
        let enc_ld = encode_agx_fldexp32(4, 2, 3).expect("fldexp encode");
        assert_eq!(enc_ld, [0x9a, 8, 2, 3]);
        assert_eq!(decode_agx_insn(&enc_ld, 0), (4, AgxInsn::FLdexp32 { dst: 4, src_x: 2, src_exp: 3 }));
        let enc_sum = encode_agx_simd_op(5, 1, 0, SIMD_OP_SUM_U32).expect("sum encode");
        let enc_sh = encode_agx_simd_op(5, 1, 7, SIMD_OP_SHUFFLE_DYN).expect("dyn shfl encode");
        assert_eq!((enc_sum[1] & 1, enc_sh[1] & 1), (1, 0));
        assert_eq!(decode_agx_insn(&enc_sh, 0), (4, AgxInsn::SimdOp { dst: 5, src: 1, lane_or_mask: 7, op: SIMD_OP_SHUFFLE_DYN }));
        assert_ne!(decode_agx_insn(&enc_sh, 0).1, decode_agx_insn(&enc_sum, 0).1);

        let src = "pub fn k(x: &[f32], out: &mut [f32], gid_x: u32) {
            let v = x[gid_x as usize];
            let fl = floor_f32(v) + v.floor();
            let ld = ldexp_f32(fl, 1i32);
            let target = (gid_x + 7u32) & 31u32;
            out[gid_x as usize] = simd_shuffle(ld, target);
        }";
        let m = parse_rust_module(src).expect("parse w2 kernel");
        let art = compile_grid_rvsdg_to_agx_g14x(&m.functions[0]).expect("compile w2");
        assert!(art.msl.contains("floor(") && art.msl.contains("ldexp(") && art.msl.contains("simd_shuffle("));
        assert!(art.uniform_params.is_empty() && !art.msl.contains("_zero_u"));
        let mut dev = AgxDevice::new();
        let x_data: Vec<f32> = (0..32).map(|i| (i as f32) * 0.75 - 4.2).collect();
        dev.bind_buffer(0, AgxBuffer::from_f32(&x_data));
        dev.bind_buffer(1, AgxBuffer::zeroed(32 * 4));
        let cfg = AgxDispatchConfig::threadgroups([1, 1, 1], [32, 1, 1], 0);
        dev.dispatch(&art.agx_code, cfg).expect("exec w2");
        let out_ok = dev.buffers[&1].to_f32_vec();
        for (l, &got) in out_ok.iter().enumerate() {
            let exp = ldexp_f32_exact(x_data[(l + 7) & 31].floor() * 2.0, 1);
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        let mut tampered = art.agx_code.clone();
        let pos = tampered.windows(4).position(|w| w[0] == 0x4a && w[3] == FCVT_FFLOOR32).expect("floor insn");
        tampered[pos + 3] = FCVT_FNEG32;
        dev.bind_buffer(1, AgxBuffer::zeroed(32 * 4));
        dev.dispatch(&tampered, cfg).expect("exec tampered");
        assert_ne!(out_ok[0].to_bits(), dev.buffers[&1].to_f32_vec()[0].to_bits());

        let mk = |use_len: bool| {
            let mut g = Function::new("dead_slicelen");
            g.bufs.push(BufDecl {
                id: 0, name: "a".into(), access: BufAccess::MutNoAlias, elem_ty: ElemTy::U32,
                lanes: 1, static_len: None, domain: ValueDomain::top(), pre_init: false, alias_group: 0,
            });
            let m0 = g.push_node(0, ElemTy::MemToken, Op::MemInit);
            let len_nid = g.push_node(0, ElemTy::U32, Op::SliceLen(0));
            let gid = g.add_param("gid_x", ElemTy::U32, ValueDomain::top());
            let st = g.push_node(0, ElemTy::MemToken, Op::Store { mem: m0, buf: 0, idx: gid, val: if use_len { len_nid } else { gid } });
            g.regions[0].results = vec![st];
            g.return_tys = vec![ElemTy::MemToken];
            compile_grid_rvsdg_to_agx_g14x(&g).expect("compile slicelen")
        };
        let (a_dead, a_live) = (mk(false), mk(true));
        assert!(a_dead.uniform_params.is_empty() && !a_dead.msl.contains("_zero_u"));
        assert_eq!(a_live.uniform_params, vec!["len_buf0"]);
        assert!(a_live.msl.contains("constant uint* _zero_u [[buffer(1)]]"));
        assert_ne!(a_dead.uniform_params, a_live.uniform_params);
    }
}
