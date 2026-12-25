// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Deterministic SplitMix64 multi-threadgroup `AgxDevice::dispatch_binarch` execution parity
//! (`>= 32` lanes, 2048-word `tg_sram`, lockstep 32-lane `TgBarrier` wave phasing, all 18 SRs,
//! all 5 transcendentals, all 8 `simd_*` collectives, and all device/TG `atomic_*` ops).

use std::collections::BTreeMap;

use crate::ir::host_effect::{
    GPU_TAG_FLDEXP32, GPU_TAG_SIMD_SHUFFLE_DYN, GPU_TAG_TG_BARRIER, GPU_TAG_TG_LOAD_F32,
    GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_F32, GPU_TAG_TG_STORE_U32,
};
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::gpu_ops::{
    AGX_GRID_TG_SRAM_BYTES, SrContext, eval_ref_atomic_rmw, eval_ref_fcvt, eval_ref_fldexp32,
    eval_ref_simd_op, eval_ref_simd_shuffle_dyn, extract_const_u32, func_needs_lockstep_gpu,
    func_uses_extended_sr, func_uses_sr_y, gpu_sr_for_param_name, gpu_tag_to_atomic_op,
    gpu_tag_to_fcvt_mode, gpu_tag_to_simd_op, read_sr_value, simd_op_has_aux,
};
use super::super::device::{AgxDevice, AgxDispatchConfig};
use super::super::device_mem::{AgxBuffer, read_mem_fmt, write_mem_fmt};
use super::super::eval::{AGX_DEFAULT_FUEL, AGX_SIMD_LANES, AgxMachine};
use super::super::grid_lower::CompiledAgxGridArtifact;
use super::super::grid_util::elem_ty_to_agx_fmt;
use super::super::isa::{AGX_FMT_F32, AGX_FMT_U32};
use super::{
    AGX_GRID_DEFAULT_DIM_2D, AGX_GRID_DEFAULT_LANES_1D, AGX_GRID_MIN_PARITY_LANES,
    AGX_GRID_REF_LOOP_FUEL, build_input_buffer, build_uniform_values, collect_divisor_guards,
    verify_binarch_matches_code,
};

fn eval_ref_icmp(kind: CmpKind, ua: u32, ub: u32, signed: bool) -> u32 {
    let (sa, sb) = (ua as i32, ub as i32);
    let r = match (kind, signed) {
        (CmpKind::Eq, _) => ua == ub,
        (CmpKind::Ne, _) => ua != ub,
        (CmpKind::Lt, true) => sa < sb,
        (CmpKind::Le, true) => sa <= sb,
        (CmpKind::Gt, true) => sa > sb,
        (CmpKind::Ge, true) => sa >= sb,
        (CmpKind::Lt, false) | (CmpKind::Ult, _) => ua < ub,
        (CmpKind::Le, false) | (CmpKind::Ule, _) => ua <= ub,
        (CmpKind::Gt, false) | (CmpKind::Ugt, _) => ua > ub,
        (CmpKind::Ge, false) | (CmpKind::Uge, _) => ua >= ub,
    };
    u32::from(r)
}

fn eval_ref_fcmp(kind: CmpKind, ua: u32, ub: u32) -> u32 {
    let (fa, fb) = (f32::from_bits(ua), f32::from_bits(ub));
    let r = match kind {
        CmpKind::Eq => fa == fb,
        CmpKind::Ne => fa != fb,
        CmpKind::Lt | CmpKind::Ult => fa < fb,
        CmpKind::Le | CmpKind::Ule => fa <= fb,
        CmpKind::Gt | CmpKind::Ugt => fa > fb,
        CmpKind::Ge | CmpKind::Uge => fa >= fb,
    };
    u32::from(r)
}

fn advance_lid(lx: &mut u32, ly: &mut u32, lz: &mut u32, tx: u32, ty: u32) {
    *lx += 1;
    if *lx == tx {
        *lx = 0;
        *ly += 1;
        if *ly == ty {
            *ly = 0;
            *lz += 1;
        }
    }
}

enum WaveFrame {
    Region { rid: RegionId, pc: usize },
    GammaThen {
        nid: NodeId,
        else_rid: RegionId,
        inputs: Vec<NodeId>,
        output_tys: Vec<ElemTy>,
        saved: u32,
        else_mask: u32,
        vals: Vec<[Option<u32>; AGX_SIMD_LANES]>,
    },
    GammaElse {
        nid: NodeId,
        output_tys: Vec<ElemTy>,
        saved: u32,
        else_mask: u32,
        vals: Vec<[Option<u32>; AGX_SIMD_LANES]>,
    },
    ThetaIter {
        nid: NodeId,
        body: RegionId,
        saved: u32,
        loop_mask: u32,
        carry: Vec<[Option<u32>; AGX_SIMD_LANES]>,
        iters: usize,
    },
}

struct WaveState {
    vals: Vec<BTreeMap<NodeId, u32>>,
    mask: u32,
    stack: Vec<WaveFrame>,
    at_barrier: bool,
    halted: bool,
    fuel: usize,
}

impl WaveState {
    fn new(
        func: &Function,
        umap: &BTreeMap<String, u32>,
        ctxs: &[SrContext],
        mask: u32,
    ) -> Result<Self, String> {
        let root = func.regions.first().ok_or("empty RVSDG function")?;
        let mut vals = Vec::with_capacity(AGX_SIMD_LANES);
        for (l, ctx) in ctxs.iter().enumerate() {
            let mut lm = BTreeMap::new();
            if ((mask >> l) & 1) == 1 {
                for (i, p) in func.params.iter().enumerate() {
                    let Some(&arg) = root.arguments.get(i) else { continue };
                    if p.buf.is_some() || p.ty.is_mem_token() || p.ty.is_ptr() {
                        continue;
                    }
                    let v = match gpu_sr_for_param_name(&p.name) {
                        Some(sr) => read_sr_value(sr, ctx).ok_or_else(|| format!("bad SR {sr}"))?,
                        None => umap.get(&p.name).copied().unwrap_or(0),
                    };
                    lm.insert(arg, v);
                }
            }
            vals.push(lm);
        }
        Ok(Self {
            vals,
            mask,
            stack: vec![WaveFrame::Region { rid: 0, pc: 0 }],
            at_barrier: false,
            halted: mask == 0,
            fuel: AGX_GRID_REF_LOOP_FUEL.saturating_mul(AGX_SIMD_LANES),
        })
    }

    fn val_at(&self, l: usize, id: NodeId) -> Result<u32, String> {
        self.vals[l]
            .get(&id)
            .copied()
            .ok_or_else(|| format!("wave ref eval missing lane={l} node={id}"))
    }

    fn copy_args(&mut self, func: &Function, rid: RegionId, inputs: &[NodeId], m: u32) {
        let args = &func.regions[rid as usize].arguments;
        for l in 0..AGX_SIMD_LANES {
            if ((m >> l) & 1) == 1 {
                for (&inp, &arg) in inputs.iter().zip(args.iter()) {
                    if let Some(v) = self.vals[l].get(&inp).copied() {
                        self.vals[l].insert(arg, v);
                    }
                }
            }
        }
    }

    fn collect_res(
        &self,
        func: &Function,
        rid: RegionId,
        otys: &[ElemTy],
        m: u32,
        dst: &mut [[Option<u32>; AGX_SIMD_LANES]],
    ) -> Result<(), String> {
        for (i, &res) in func.regions[rid as usize].results.iter().enumerate() {
            if let Some(&oty) = otys.get(i)
                && !oty.is_mem_token()
                && !oty.is_ptr()
            {
                for l in 0..AGX_SIMD_LANES {
                    if ((m >> l) & 1) == 1 {
                        dst[i][l] = Some(self.val_at(l, res)?);
                    }
                }
            }
        }
        Ok(())
    }

    fn scatter_projects(
        &mut self,
        func: &Function,
        owner: NodeId,
        saved: u32,
        slots: &[[Option<u32>; AGX_SIMD_LANES]],
    ) {
        self.mask = saved;
        for n in &func.nodes {
            if let Op::Project { owner: o, index } = n.op
                && o == owner
                && let Some(slot) = slots.get(index)
            {
                for l in 0..AGX_SIMD_LANES {
                    if ((saved >> l) & 1) == 1
                        && let Some(v) = slot[l]
                    {
                        self.vals[l].insert(n.id, v);
                    }
                }
            }
        }
    }

    fn step_until_barrier(
        &mut self,
        func: &Function,
        bufs: &mut BTreeMap<u8, AgxBuffer>,
        buf_elems: &BTreeMap<u8, usize>,
        tg_sram: &mut [u8],
    ) -> Result<(), String> {
        let ty_of = |id: NodeId| func.nodes.get(id as usize).map(|n| n.ty).unwrap_or(ElemTy::U32);
        let buf_ty = |bid: u8| {
            func.bufs.iter().find(|b| b.id == bid).map(|b| b.elem_ty).unwrap_or(ElemTy::U32)
        };
        while !self.halted && !self.at_barrier {
            let Some(frame) = self.stack.pop() else {
                self.halted = true;
                return Ok(());
            };
            match frame {
                WaveFrame::Region { rid, pc } => {
                    let reg = func.regions.get(rid as usize).ok_or("missing RVSDG region")?;
                    if pc >= reg.nodes.len() {
                        continue;
                    }
                    let nid = reg.nodes[pc];
                    self.stack.push(WaveFrame::Region { rid, pc: pc + 1 });
                    if self.fuel == 0 {
                        return Err("wave ref eval fuel exhausted".into());
                    }
                    self.fuel -= 1;
                    let node = func.nodes.get(nid as usize).ok_or("missing RVSDG node")?;
                    self.eval_node(func, nid, node.ty, &node.op, bufs, buf_elems, tg_sram, &ty_of, &buf_ty)?;
                }
                WaveFrame::GammaThen { nid, else_rid, inputs, output_tys, saved, else_mask, mut vals } => {
                    let then_rid = match func.nodes[nid as usize].op {
                        Op::Gamma { ref branches, .. } => branches[1],
                        _ => return Err("wave Gamma frame mismatch".into()),
                    };
                    self.collect_res(func, then_rid, &output_tys, self.mask, &mut vals)?;
                    self.copy_args(func, else_rid, &inputs, else_mask);
                    self.mask = else_mask;
                    self.stack.push(WaveFrame::GammaElse { nid, output_tys, saved, else_mask, vals });
                    self.stack.push(WaveFrame::Region { rid: else_rid, pc: 0 });
                }
                WaveFrame::GammaElse { nid, output_tys, saved, else_mask, mut vals } => {
                    let else_rid = match func.nodes[nid as usize].op {
                        Op::Gamma { ref branches, .. } => branches[0],
                        _ => return Err("wave Gamma frame mismatch".into()),
                    };
                    self.collect_res(func, else_rid, &output_tys, else_mask, &mut vals)?;
                    self.scatter_projects(func, nid, saved, &vals);
                }
                WaveFrame::ThetaIter { nid, body, saved, loop_mask, mut carry, iters } => {
                    let reg = &func.regions[body as usize];
                    let pred = reg.theta_continue_pred().ok_or("Theta missing continue pred")?;
                    let back = reg.theta_back_edge_results().to_vec();
                    let args = reg.arguments.clone();
                    for (i, &be) in back.iter().enumerate() {
                        for l in 0..AGX_SIMD_LANES {
                            if ((loop_mask >> l) & 1) == 1 && carry[i][l].is_some() {
                                carry[i][l] = Some(self.val_at(l, be)?);
                            }
                        }
                    }
                    let mut next = 0u32;
                    for l in 0..AGX_SIMD_LANES {
                        if ((loop_mask >> l) & 1) == 1 && self.val_at(l, pred)? != 0 {
                            next |= 1u32 << l;
                        }
                    }
                    if next != 0 {
                        if iters >= AGX_GRID_REF_LOOP_FUEL {
                            return Err("wave Theta loop exceeded fuel".into());
                        }
                        for (i, &arg) in args.iter().enumerate() {
                            for l in 0..AGX_SIMD_LANES {
                                if ((next >> l) & 1) == 1
                                    && let Some(v) = carry[i][l]
                                {
                                    self.vals[l].insert(arg, v);
                                }
                            }
                        }
                        self.mask = next;
                        self.stack.push(WaveFrame::ThetaIter { nid, body, saved, loop_mask: next, carry, iters: iters + 1 });
                        self.stack.push(WaveFrame::Region { rid: body, pc: 0 });
                    } else {
                        self.scatter_projects(func, nid, saved, &carry);
                    }
                }
            }
        }
        Ok(())
    }

    fn eval_host_effect(
        &mut self,
        func: &Function,
        nid: NodeId,
        op_tag: u16,
        args: &[NodeId],
        bufs: &mut BTreeMap<u8, AgxBuffer>,
        tg_sram: &mut [u8],
    ) -> Result<(), String> {
        let mask = self.mask;
        if op_tag == GPU_TAG_TG_BARRIER {
            self.at_barrier = true;
            return Ok(());
        }
        if let Some(mode) = gpu_tag_to_fcvt_mode(op_tag) {
            for l in 0..AGX_SIMD_LANES {
                if ((mask >> l) & 1) == 1 {
                    let v = eval_ref_fcvt(mode, self.val_at(l, args[0])?)?;
                    self.vals[l].insert(nid, v);
                }
            }
            return Ok(());
        }
        if op_tag == GPU_TAG_FLDEXP32 {
            for l in 0..AGX_SIMD_LANES {
                if ((mask >> l) & 1) == 1 {
                    let v = eval_ref_fldexp32(self.val_at(l, args[0])?, self.val_at(l, args[1])?);
                    self.vals[l].insert(nid, v);
                }
            }
            return Ok(());
        }
        if op_tag == GPU_TAG_SIMD_SHUFFLE_DYN {
            let mut src = [0u32; AGX_SIMD_LANES];
            let mut lanes = [0u32; AGX_SIMD_LANES];
            for l in 0..AGX_SIMD_LANES {
                src[l] = self.vals[l].get(&args[0]).copied().unwrap_or(0);
                lanes[l] = self.vals[l].get(&args[1]).copied().unwrap_or(0);
            }
            for (l, ov) in eval_ref_simd_shuffle_dyn(mask, &src, &lanes).into_iter().enumerate() {
                if let Some(v) = ov {
                    self.vals[l].insert(nid, v);
                }
            }
            return Ok(());
        }
        if let Some(sop) = gpu_tag_to_simd_op(op_tag) {
            let mut src = [0u32; AGX_SIMD_LANES];
            for (l, sv) in src.iter_mut().enumerate() {
                *sv = self.vals[l].get(&args[0]).copied().unwrap_or(0);
            }
            let imm = if simd_op_has_aux(sop) { extract_const_u32(func, args[1])? as u8 } else { 0 };
            for (l, ov) in eval_ref_simd_op(sop, mask, &src, imm)?.into_iter().enumerate() {
                if let Some(v) = ov {
                    self.vals[l].insert(nid, v);
                }
            }
            return Ok(());
        }
        match op_tag {
            GPU_TAG_TG_LOAD_U32 | GPU_TAG_TG_LOAD_F32 => {
                let fmt = if op_tag == GPU_TAG_TG_LOAD_F32 { AGX_FMT_F32 } else { AGX_FMT_U32 };
                for l in 0..AGX_SIMD_LANES {
                    if ((mask >> l) & 1) == 1 {
                        let v = read_mem_fmt(tg_sram, self.val_at(l, args[0])? as usize, fmt)?;
                        self.vals[l].insert(nid, v);
                    }
                }
                return Ok(());
            }
            GPU_TAG_TG_STORE_U32 | GPU_TAG_TG_STORE_F32 => {
                let fmt = if op_tag == GPU_TAG_TG_STORE_F32 { AGX_FMT_F32 } else { AGX_FMT_U32 };
                for l in 0..AGX_SIMD_LANES {
                    if ((mask >> l) & 1) == 1 {
                        write_mem_fmt(tg_sram, self.val_at(l, args[0])? as usize, fmt, self.val_at(l, args[1])?)?;
                    }
                }
                return Ok(());
            }
            _ => {}
        }
        if let Some((aop, is_tg)) = gpu_tag_to_atomic_op(op_tag) {
            if is_tg {
                for l in 0..AGX_SIMD_LANES {
                    if ((mask >> l) & 1) == 1 {
                        let old = eval_ref_atomic_rmw(tg_sram, self.val_at(l, args[0])? as usize, self.val_at(l, args[1])?, aop)?;
                        self.vals[l].insert(nid, old);
                    }
                }
            } else {
                let bid = u8::try_from(extract_const_u32(func, args[0])?).map_err(|_| "atomic buf_id > u8")?;
                let buf = bufs.get_mut(&bid).ok_or_else(|| format!("unbound atomic buf {bid}"))?;
                for l in 0..AGX_SIMD_LANES {
                    if ((mask >> l) & 1) == 1 {
                        let old = eval_ref_atomic_rmw(&mut buf.bytes, self.val_at(l, args[1])? as usize, self.val_at(l, args[2])?, aop)?;
                        self.vals[l].insert(nid, old);
                    }
                }
            }
            return Ok(());
        }
        Err(format!("unsupported GPU HostEffect 0x{op_tag:04x} in wave ref eval"))
    }

    fn eval_node(
        &mut self,
        func: &Function,
        nid: NodeId,
        ty: ElemTy,
        op: &Op,
        bufs: &mut BTreeMap<u8, AgxBuffer>,
        buf_elems: &BTreeMap<u8, usize>,
        tg_sram: &mut [u8],
        ty_of: &impl Fn(NodeId) -> ElemTy,
        buf_ty: &impl Fn(u8) -> ElemTy,
    ) -> Result<(), String> {
        let mask = self.mask;
        match *op {
            Op::RegionArg { .. } | Op::MemInit | Op::BufPtr(_) | Op::SafetyAssert { .. } | Op::CheckGen { .. } | Op::Init { .. } => {}
            Op::HostEffect { op_tag, ref args, .. } => {
                self.eval_host_effect(func, nid, op_tag, args, bufs, tg_sram)?;
            }
            Op::Theta { ref inputs, body, ref output_tys } => {
                let mut carry = vec![[None; AGX_SIMD_LANES]; inputs.len()];
                let bargs = &func.regions[body as usize].arguments;
                for (i, &inp) in inputs.iter().enumerate() {
                    let oty = output_tys.get(i).copied().unwrap_or_else(|| ty_of(inp));
                    if !oty.is_mem_token() && !oty.is_ptr() {
                        for l in 0..AGX_SIMD_LANES {
                            if ((mask >> l) & 1) == 1 {
                                let v = self.val_at(l, inp)?;
                                carry[i][l] = Some(v);
                                if let Some(&arg) = bargs.get(i) {
                                    self.vals[l].insert(arg, v);
                                }
                            }
                        }
                    }
                }
                self.stack.push(WaveFrame::ThetaIter { nid, body, saved: mask, loop_mask: mask, carry, iters: 1 });
                self.stack.push(WaveFrame::Region { rid: body, pc: 0 });
            }
            Op::Gamma { pred, ref inputs, ref branches, ref output_tys } => {
                if branches.len() != 2 {
                    return Err("wave Gamma expects 2 branches".into());
                }
                let (mut t_mask, mut e_mask) = (0u32, 0u32);
                for l in 0..AGX_SIMD_LANES {
                    if ((mask >> l) & 1) == 1 {
                        if self.val_at(l, pred)? != 0 { t_mask |= 1 << l; } else { e_mask |= 1 << l; }
                    }
                }
                self.copy_args(func, branches[1], inputs, t_mask);
                self.mask = t_mask;
                self.stack.push(WaveFrame::GammaThen {
                    nid,
                    else_rid: branches[0],
                    inputs: inputs.clone(),
                    output_tys: output_tys.clone(),
                    saved: mask,
                    else_mask: e_mask,
                    vals: vec![[None; AGX_SIMD_LANES]; output_tys.len()],
                });
                self.stack.push(WaveFrame::Region { rid: branches[1], pc: 0 });
            }
            Op::Project { .. } => {
                if !ty.is_mem_token() && !ty.is_ptr() {
                    for l in 0..AGX_SIMD_LANES {
                        if ((mask >> l) & 1) == 1 && !self.vals[l].contains_key(&nid) {
                            return Err(format!("wave missing Project node {nid}"));
                        }
                    }
                }
            }
            ref other => {
                for l in 0..AGX_SIMD_LANES {
                    if ((mask >> l) & 1) == 1
                        && let Some(out) = self.eval_scalar(l, ty, other, bufs, buf_elems, ty_of, buf_ty)?
                    {
                        self.vals[l].insert(nid, out);
                    }
                }
            }
        }
        Ok(())
    }

    fn eval_scalar(
        &self,
        l: usize,
        ty: ElemTy,
        op: &Op,
        bufs: &mut BTreeMap<u8, AgxBuffer>,
        buf_elems: &BTreeMap<u8, usize>,
        ty_of: &impl Fn(NodeId) -> ElemTy,
        buf_ty: &impl Fn(u8) -> ElemTy,
    ) -> Result<Option<u32>, String> {
        let v = |id| self.val_at(l, id);
        let out = match *op {
            Op::SliceLen(bid) => buf_elems.get(&bid).copied().unwrap_or(0) as u32,
            Op::ConstInt(x) => x as u32,
            Op::ConstF32(b) => b,
            Op::ConstF64(b) => (f64::from_bits(b) as f32).to_bits(),
            Op::BoundsCheck { idx, .. } => v(idx)?,
            Op::Load { buf, idx, .. } => {
                let b = bufs.get(&buf).ok_or_else(|| format!("unbound buf {buf}"))?;
                read_mem_fmt(&b.bytes, v(idx)? as usize, elem_ty_to_agx_fmt(buf_ty(buf)))?
            }
            Op::Store { buf, idx, val, .. } => {
                let b = bufs.get_mut(&buf).ok_or_else(|| format!("unbound buf {buf}"))?;
                write_mem_fmt(&mut b.bytes, v(idx)? as usize, elem_ty_to_agx_fmt(buf_ty(buf)), v(val)?)?;
                return Ok(None);
            }
            Op::Add(a, b) => {
                let (va, vb) = (v(a)?, v(b)?);
                if ty.is_float() { (f32::from_bits(va) + f32::from_bits(vb)).to_bits() } else { va.wrapping_add(vb) }
            }
            Op::Sub(a, b) => {
                let (va, vb) = (v(a)?, v(b)?);
                if ty.is_float() { (f32::from_bits(va) - f32::from_bits(vb)).to_bits() } else { va.wrapping_sub(vb) }
            }
            Op::Mul(a, b) => {
                let (va, vb) = (v(a)?, v(b)?);
                if ty.is_float() { (f32::from_bits(va) * f32::from_bits(vb)).to_bits() } else { va.wrapping_mul(vb) }
            }
            Op::Div(a, b) => {
                let (va, vb) = (v(a)?, v(b)?);
                if ty.is_float() { (f32::from_bits(va) / f32::from_bits(vb)).to_bits() }
                else if vb == 0 { return Err("ref eval div by zero".into()); }
                else if ty.is_signed() { (va as i32).wrapping_div(vb as i32) as u32 }
                else { va / vb }
            }
            Op::Rem(a, b) if !ty.is_float() => {
                let (va, vb) = (v(a)?, v(b)?);
                if vb == 0 { return Err("ref eval rem by zero".into()); }
                if ty.is_signed() { (va as i32).wrapping_rem(vb as i32) as u32 } else { va % vb }
            }
            Op::BitNot(a) => !v(a)?,
            Op::Popcnt(a) => v(a)?.count_ones(),
            Op::Tzcnt(a) => v(a)?.trailing_zeros(),
            Op::Lzcnt(a) => v(a)?.leading_zeros(),
            Op::Abs(a) => {
                let va = v(a)?;
                if ty.is_float() { f32::from_bits(va).abs().to_bits() } else if (va as i32) < 0 { 0u32.wrapping_sub(va) } else { va }
            }
            Op::Min(a, b) | Op::Max(a, b) => {
                let (va, vb) = (v(a)?, v(b)?);
                let is_min = matches!(*op, Op::Min(_, _));
                if ty.is_float() {
                    let (fa, fb) = (f32::from_bits(va), f32::from_bits(vb));
                    if is_min { fa.min(fb).to_bits() } else { fa.max(fb).to_bits() }
                } else {
                    let take_a = match (is_min, ty.is_signed()) {
                        (true, true) => (va as i32) < (vb as i32),
                        (true, false) => va < vb,
                        (false, true) => (va as i32) > (vb as i32),
                        (false, false) => va > vb,
                    };
                    if take_a { va } else { vb }
                }
            }
            Op::Fma(a, b, c) => f32::from_bits(v(a)?).mul_add(f32::from_bits(v(b)?), f32::from_bits(v(c)?)).to_bits(),
            Op::FSqrt(a) => f32::from_bits(v(a)?).sqrt().to_bits(),
            Op::Neg(a) => {
                let va = v(a)?;
                if ty.is_float() { (-f32::from_bits(va)).to_bits() } else { 0u32.wrapping_sub(va) }
            }
            Op::BitAnd(a, b) => v(a)? & v(b)?,
            Op::BitOr(a, b) => v(a)? | v(b)?,
            Op::BitXor(a, b) => v(a)? ^ v(b)?,
            Op::Shl(a, b) => v(a)?.wrapping_shl(v(b)? & 31),
            Op::Ushr(a, b) => v(a)?.wrapping_shr(v(b)? & 31),
            Op::Shr(a, b) => {
                let (va, vb) = (v(a)?, v(b)?);
                if ty.is_signed() { ((va as i32).wrapping_shr(vb & 31)) as u32 } else { va.wrapping_shr(vb & 31) }
            }
            Op::Cmp(kind, a, b) => {
                let (va, vb) = (v(a)?, v(b)?);
                let at = ty_of(a);
                if at.is_float() { eval_ref_fcmp(kind, va, vb) } else { eval_ref_icmp(kind, va, vb, at.is_signed()) }
            }
            Op::Select { cond, t_val, f_val } => if v(cond)? != 0 { v(t_val)? } else { v(f_val)? },
            Op::Cast { val, to, signed } => {
                let va = v(val)?;
                let st = ty_of(val);
                if to.is_float() && !st.is_float() {
                    if signed || st.is_signed() { ((va as i32) as f32).to_bits() } else { (va as f32).to_bits() }
                } else if !to.is_float() && st.is_float() {
                    (f32::from_bits(va) as i32) as u32
                } else {
                    va
                }
            }
            ref other => return Err(format!("unsupported RVSDG op in wave ref eval: {other:?}")),
        };
        Ok(Some(out))
    }
}

fn run_ref_grid(
    func: &Function,
    cfg: AgxDispatchConfig,
    umap: &BTreeMap<String, u32>,
    bufs: &mut BTreeMap<u8, AgxBuffer>,
    buf_elems: &BTreeMap<u8, usize>,
) -> Result<(), String> {
    let [tx, ty, tz] = cfg.tg_threads;
    let tg_total = (tx as usize).checked_mul(ty as usize).and_then(|v| v.checked_mul(tz as usize)).ok_or("tg overflow")?;
    let n_sg = tg_total.div_ceil(AGX_SIMD_LANES);
    for tgz in 0..cfg.grid_tgs[2] {
        for tgy in 0..cfg.grid_tgs[1] {
            for tgx in 0..cfg.grid_tgs[0] {
                let mut tg_sram = vec![0u8; cfg.tg_sram_bytes];
                let mut waves = Vec::with_capacity(n_sg);
                for sg_idx in 0..n_sg {
                    let base = sg_idx * AGX_SIMD_LANES;
                    let (mut lx, mut ly, mut lz) = (0u32, 0u32, 0u32);
                    for _ in 0..base {
                        advance_lid(&mut lx, &mut ly, &mut lz, tx, ty);
                    }
                    let mut mask = 0u32;
                    let mut ctxs = Vec::with_capacity(AGX_SIMD_LANES);
                    for lane in 0..AGX_SIMD_LANES {
                        let flat = base + lane;
                        let gid = [tgx * tx + lx, tgy * ty + ly, tgz * tz + lz];
                        if flat < tg_total && gid[0] < cfg.grid_threads[0] && gid[1] < cfg.grid_threads[1] && gid[2] < cfg.grid_threads[2] {
                            mask |= 1u32 << lane;
                        }
                        ctxs.push(SrContext {
                            gid, lid: [lx, ly, lz], tg_id: [tgx, tgy, tgz], tg_size: cfg.tg_threads,
                            grid_size: cfg.grid_threads, flat_tid: flat as u32, lane_id: lane as u32, simd_id: sg_idx as u32,
                        });
                        if flat < tg_total {
                            advance_lid(&mut lx, &mut ly, &mut lz, tx, ty);
                        }
                    }
                    waves.push(WaveState::new(func, umap, &ctxs, mask)?);
                }
                loop {
                    let (mut all_h, mut active_nh, mut waiting) = (true, 0usize, 0usize);
                    for w in &mut waves {
                        if w.halted { continue; }
                        all_h = false;
                        active_nh += 1;
                        if !w.at_barrier {
                            w.step_until_barrier(func, bufs, buf_elems, &mut tg_sram)?;
                        }
                        if w.at_barrier { waiting += 1; }
                    }
                    if all_h { break; }
                    if waiting > 0 {
                        if waiting != active_nh {
                            return Err("RVSDG tg_barrier divergence across simdgroups".into());
                        }
                        for w in &mut waves { w.at_barrier = false; }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Verify bit-exact execution parity between the lockstep RVSDG wave reference evaluator and
/// multi-threadgroup `AgxDevice::dispatch_binarch` (`>= 32` lanes, 2048-word `tg_sram`).
pub fn verify_agx_grid_execution_parity(
    func: &Function,
    art: &CompiledAgxGridArtifact,
    seed: u64,
) -> Result<(usize, usize), String> {
    verify_binarch_matches_code(art)?;
    let (nx, ny, tg) = if art.uses_gid_y || func_uses_sr_y(func) {
        (AGX_GRID_DEFAULT_DIM_2D, AGX_GRID_DEFAULT_DIM_2D, [8u32, 4, 1])
    } else {
        (AGX_GRID_DEFAULT_LANES_1D, 1usize, [32u32, 1, 1])
    };
    let total_lanes = nx * ny;
    if total_lanes < AGX_GRID_MIN_PARITY_LANES {
        return Err("AGX grid parity requires >= 32 lanes".into());
    }
    let buf_elems = total_lanes;
    let (div_bufs, div_params, idx_bufs) = collect_divisor_guards(func);
    let mut rng = seed;
    let uniform_vals = build_uniform_values(func, art, nx, ny, buf_elems, &div_params, &mut rng);
    let mut umap = BTreeMap::new();
    for (slot, name) in art.uniform_params.iter().enumerate() {
        umap.insert(name.clone(), uniform_vals[slot]);
    }
    let mut init_bufs = BTreeMap::new();
    let mut buf_elems_map = BTreeMap::new();
    for b in &func.bufs {
        init_bufs.insert(
            b.id,
            build_input_buffer(b.elem_ty, b.access, buf_elems, div_bufs.contains(&b.id), !idx_bufs.contains(&b.id), &mut rng),
        );
        buf_elems_map.insert(b.id, buf_elems);
    }

    if func.bufs.is_empty() && !func_needs_lockstep_gpu(func) && !func_uses_extended_sr(func) {
        for idx in 0..total_lanes {
            let mut s_rng = seed.wrapping_add(idx as u64);
            let u_vals = build_uniform_values(func, art, nx, ny, 0, &div_params, &mut s_rng);
            let mut u_map = BTreeMap::new();
            for (slot, name) in art.uniform_params.iter().enumerate() {
                u_map.insert(name.clone(), u_vals[slot]);
            }
            let mut empty_bufs = BTreeMap::new();
            let ctxs: Vec<SrContext> = (0..AGX_SIMD_LANES)
                .map(|lane| SrContext {
                    gid: [idx as u32, 0, 0], lid: [lane as u32, 0, 0], tg_id: [0, 0, 0],
                    tg_size: [1, 1, 1], grid_size: [total_lanes as u32, 1, 1],
                    flat_tid: 0, lane_id: lane as u32, simd_id: 0,
                })
                .collect();
            let mut wave = WaveState::new(func, &u_map, &ctxs, 1u32)?;
            let mut tg_sram = vec![0u8; AGX_GRID_TG_SRAM_BYTES];
            wave.step_until_barrier(func, &mut empty_bufs, &buf_elems_map, &mut tg_sram)?;
            let ref_ret = func.regions.first().and_then(|r| r.results.first())
                .filter(|&&nid| !func.nodes[nid as usize].ty.is_mem_token())
                .and_then(|&nid| wave.vals[0].get(&nid).copied());
            let mut mach = AgxMachine::new(0, idx as u32);
            for (slot, &v) in u_vals.iter().enumerate() { mach.uniforms[slot] = v; }
            mach.run(&art.agx_code, AGX_DEFAULT_FUEL)?;
            if let Some(expected) = ref_ret && mach.r[0][0] != expected {
                return Err(format!("AGX scalar-grid parity mismatch on {} lane={idx}: rvsdg=0x{expected:08x} agx=0x{:08x}", func.name, mach.r[0][0]));
            }
        }
        return Ok((total_lanes, total_lanes));
    }

    let cfg = AgxDispatchConfig::threads([nx as u32, ny as u32, 1], tg, AGX_GRID_TG_SRAM_BYTES);
    let mut ref_bufs = init_bufs.clone();
    run_ref_grid(func, cfg, &umap, &mut ref_bufs, &buf_elems_map)?;

    let mut dev = AgxDevice::new();
    for (&bid, buf) in &init_bufs { dev.bind_buffer(bid, buf.clone()); }
    dev.set_uniforms(&uniform_vals)?;
    dev.dispatch_binarch(&art.binarch_bytes, cfg)?;

    let mut checked = 0usize;
    for b in &func.bufs {
        let fmt = elem_ty_to_agx_fmt(b.elem_ty);
        let rb = ref_bufs.get(&b.id).ok_or_else(|| format!("missing ref buf {}", b.id))?;
        let db = dev.buffer(b.id).ok_or_else(|| format!("missing dev buf {}", b.id))?;
        if rb.bytes.len() != db.bytes.len() {
            return Err(format!("AGX grid parity byte len mismatch on {} buf{}", func.name, b.id));
        }
        for i in 0..buf_elems {
            let rv = read_mem_fmt(&rb.bytes, i, fmt)?;
            let dv = read_mem_fmt(&db.bytes, i, fmt)?;
            if rv != dv {
                return Err(format!("AGX grid parity mismatch on {} buf{}[{i}]: rvsdg=0x{rv:08x} agx=0x{dv:08x}", func.name, b.id));
            }
            checked += 1;
        }
    }
    Ok((total_lanes, checked))
}
