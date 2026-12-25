// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Deterministic SplitMix64 `AgxDevice` 32+ lane execution parity for G14X grid kernels.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::super::device::{AgxDevice, AgxDispatchConfig};
use super::super::device_mem::{AgxBuffer, read_mem_fmt, write_mem_fmt};
use super::super::eval::{AGX_DEFAULT_FUEL, AgxMachine};
use super::super::grid_lower::CompiledAgxGridArtifact;
use super::super::grid_util::{elem_ty_to_agx_fmt, is_gid_x_name, is_gid_y_name};
use super::super::isa::{AGX_FMT_I8, AGX_FMT_I16, AGX_FMT_U8, AGX_FMT_U16};
use super::super::lower::splitmix64_next;
use super::{
    AGX_GRID_DEFAULT_DIM_2D, AGX_GRID_DEFAULT_LANES_1D, AGX_GRID_MIN_PARITY_LANES,
    AGX_GRID_REF_LOOP_FUEL, verify_binarch_matches_code,
};

fn collect_divisor_guards(func: &Function) -> (BTreeSet<u8>, BTreeSet<String>, BTreeSet<u8>) {
    let mut div_bufs = BTreeSet::new();
    let mut div_params = BTreeSet::new();
    let mut idx_bufs = BTreeSet::new();
    let mut root_arg_name = BTreeMap::new();
    if let Some(root) = func.regions.first() {
        for (idx, p) in func.params.iter().enumerate() {
            if let Some(&arg_id) = root.arguments.get(idx) {
                root_arg_name.insert(arg_id, p.name.clone());
            }
        }
    }
    for n in &func.nodes {
        match n.op {
            Op::Load { idx, .. } | Op::Store { idx, .. } => {
                if let Some(rn) = func.nodes.get(idx as usize)
                    && let Op::Load { buf, .. } = rn.op
                {
                    idx_bufs.insert(buf);
                }
            }
            Op::Div(_, b) | Op::Rem(_, b) if !n.ty.is_float() => {
                if let Some(rn) = func.nodes.get(b as usize) {
                    match rn.op {
                        Op::Load { buf, .. } => {
                            div_bufs.insert(buf);
                        }
                        Op::RegionArg { .. } => {
                            if let Some(nm) = root_arg_name.get(&b) {
                                div_params.insert(nm.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    (div_bufs, div_params, idx_bufs)
}

fn is_dim_x_name(name: &str) -> bool {
    matches!(
        name,
        "n" | "n_cols" | "cols" | "width" | "len" | "size" | "count" | "len_x" | "nx"
    )
}

fn is_dim_y_name(name: &str) -> bool {
    matches!(name, "m" | "n_rows" | "rows" | "height" | "len_y" | "ny")
}

fn is_inner_dim_name(name: &str) -> bool {
    matches!(name, "k" | "k_dim" | "inner" | "steps" | "iters" | "depth")
}

fn build_uniform_values(
    func: &Function,
    art: &CompiledAgxGridArtifact,
    nx: usize,
    ny: usize,
    buf_elems: usize,
    div_params: &BTreeSet<String>,
    rng: &mut u64,
) -> Vec<u32> {
    let mut vals = Vec::with_capacity(art.uniform_params.len());
    for uname in &art.uniform_params {
        if uname.starts_with("len_buf") {
            vals.push(buf_elems as u32);
            continue;
        }
        let param_ty = func
            .params
            .iter()
            .find(|p| &p.name == uname)
            .map(|p| p.ty)
            .unwrap_or(ElemTy::U32);
        let sm = splitmix64_next(rng);
        let v = if param_ty.is_float() {
            let mag = ((sm % 15) + 1) as f32 * 0.25;
            let signed = if (sm & 16) != 0 { -mag } else { mag };
            signed.to_bits()
        } else if is_dim_x_name(uname) {
            nx as u32
        } else if is_dim_y_name(uname) {
            ny as u32
        } else if is_inner_dim_name(uname) {
            4u32
        } else {
            let mut raw = ((sm & 0x3f) as i32) - 31;
            if raw == 0 && div_params.contains(uname) {
                raw = 3;
            } else if raw == 0 {
                raw = 7;
            }
            if param_ty.is_unsigned() {
                ((sm % 31) + 1) as u32
            } else {
                raw as u32
            }
        };
        vals.push(v);
    }
    vals
}

fn build_input_buffer(
    elem_ty: ElemTy,
    access: BufAccess,
    count: usize,
    avoid_zero: bool,
    allow_extremes: bool,
    rng: &mut u64,
) -> AgxBuffer {
    let fmt = elem_ty_to_agx_fmt(elem_ty);
    let elem_bytes = match fmt {
        AGX_FMT_U8 | AGX_FMT_I8 => 1usize,
        AGX_FMT_U16 | AGX_FMT_I16 => 2usize,
        _ => 4usize,
    };
    let mut buf = AgxBuffer::zeroed(count * elem_bytes);
    for i in 0..count {
        let sm = splitmix64_next(rng);
        let v: u32 = match access {
            BufAccess::MutNoAlias => (0x5a00_0000u32).wrapping_add(i as u32),
            BufAccess::ReadOnly | BufAccess::LookupTable(_) => match elem_ty {
                ElemTy::F32 | ElemTy::F64 => {
                    if allow_extremes && i < 4 {
                        match i {
                            0 => if avoid_zero { 1.0f32.to_bits() } else { 0.0f32.to_bits() },
                            1 => 1.0f32.to_bits(),
                            2 => (-1.0f32).to_bits(),
                            _ => 0.5f32.to_bits(),
                        }
                    } else {
                        let mut x = ((sm % 63) as i32) - 31;
                        if x == 0 && avoid_zero {
                            x = 1;
                        }
                        ((x as f32) * 0.25).to_bits()
                    }
                }
                ElemTy::Bool => (sm & 1) as u32,
                ElemTy::I8 => {
                    let mut x = ((sm & 0x7f) as i8) - 63;
                    if x == 0 && avoid_zero {
                        x = 3;
                    }
                    (x as i32) as u32
                }
                ElemTy::U8 => {
                    let mut x = (sm & 0x7f) as u32;
                    if x == 0 && avoid_zero {
                        x = 3;
                    }
                    x
                }
                ElemTy::I16 => {
                    let mut x = ((sm % 2001) as i32) - 1000;
                    if x == 0 && avoid_zero {
                        x = 5;
                    }
                    x as u32
                }
                ElemTy::U16 => {
                    let mut x = (sm % 4096) as u32;
                    if x == 0 && avoid_zero {
                        x = 5;
                    }
                    x
                }
                ElemTy::I32 | ElemTy::I64 => {
                    if allow_extremes && i < 5 {
                        match i {
                            0 => if avoid_zero { 1u32 } else { 0u32 },
                            1 => 1u32,
                            2 => u32::MAX,
                            3 => i32::MIN as u32,
                            _ => i32::MAX as u32,
                        }
                    } else {
                        let mut x = ((sm % 201) as i32) - 100;
                        if x == 0 && avoid_zero {
                            x = 7;
                        }
                        x as u32
                    }
                }
                _ => {
                    if allow_extremes && i < 3 {
                        match i {
                            0 => if avoid_zero { 1u32 } else { 0u32 },
                            1 => 1u32,
                            _ => u32::MAX,
                        }
                    } else {
                        let mut x = (sm % 256) as u32;
                        if x == 0 && avoid_zero {
                            x = 7;
                        }
                        x
                    }
                }
            },
        };
        let _ = write_mem_fmt(&mut buf.bytes, i, fmt, v);
    }
    buf
}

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

struct RefEval<'a> {
    func: &'a Function,
    bufs: &'a mut BTreeMap<u8, AgxBuffer>,
    buf_elems: &'a BTreeMap<u8, usize>,
    uniform_map: &'a BTreeMap<String, u32>,
    node_val: BTreeMap<NodeId, u32>,
    fuel: usize,
}

impl<'a> RefEval<'a> {
    fn val_of(&self, id: NodeId) -> Result<u32, String> {
        self.node_val
            .get(&id)
            .copied()
            .ok_or_else(|| format!("RVSDG grid ref eval missing value for node {id}"))
    }

    fn ty_of(&self, id: NodeId) -> ElemTy {
        self.func
            .nodes
            .get(id as usize)
            .map(|n| n.ty)
            .unwrap_or(ElemTy::U32)
    }

    fn buf_elem_ty(&self, buf_id: u8) -> ElemTy {
        self.func
            .bufs
            .iter()
            .find(|b| b.id == buf_id)
            .map(|b| b.elem_ty)
            .unwrap_or(ElemTy::U32)
    }

    fn eval_region(&mut self, rid: RegionId) -> Result<(), String> {
        let nodes = self
            .func
            .regions
            .get(rid as usize)
            .ok_or_else(|| format!("missing RVSDG region {rid}"))?
            .nodes
            .clone();
        for nid in nodes {
            if self.fuel == 0 {
                return Err("RVSDG grid ref eval fuel exhausted".into());
            }
            self.fuel -= 1;
            let node = self
                .func
                .nodes
                .get(nid as usize)
                .ok_or_else(|| format!("missing RVSDG node {nid}"))?
                .clone();
            self.eval_node(nid, node.ty, &node.op)?;
        }
        Ok(())
    }

    fn eval_node(&mut self, nid: NodeId, ty: ElemTy, op: &Op) -> Result<(), String> {
        match *op {
            Op::RegionArg { .. }
            | Op::MemInit
            | Op::BufPtr(_)
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. }
            | Op::Init { .. } => {}
            Op::SliceLen(buf_id) => {
                let len = self.buf_elems.get(&buf_id).copied().unwrap_or(0) as u32;
                self.node_val.insert(nid, len);
            }
            Op::ConstInt(v) => {
                self.node_val.insert(nid, v as u32);
            }
            Op::ConstF32(bits) => {
                self.node_val.insert(nid, bits);
            }
            Op::ConstF64(bits) => {
                let f32_bits = (f64::from_bits(bits) as f32).to_bits();
                self.node_val.insert(nid, f32_bits);
            }
            Op::BoundsCheck { idx, .. } => {
                let v = self.val_of(idx)?;
                self.node_val.insert(nid, v);
            }
            Op::Load { buf, idx, .. } => {
                let i = self.val_of(idx)? as usize;
                let fmt = elem_ty_to_agx_fmt(self.buf_elem_ty(buf));
                let b = self
                    .bufs
                    .get(&buf)
                    .ok_or_else(|| format!("ref eval unbound buffer {buf}"))?;
                let v = read_mem_fmt(&b.bytes, i, fmt)?;
                self.node_val.insert(nid, v);
            }
            Op::Store { buf, idx, val, .. } => {
                let i = self.val_of(idx)? as usize;
                let v = self.val_of(val)?;
                let fmt = elem_ty_to_agx_fmt(self.buf_elem_ty(buf));
                let b = self
                    .bufs
                    .get_mut(&buf)
                    .ok_or_else(|| format!("ref eval unbound buffer {buf}"))?;
                write_mem_fmt(&mut b.bytes, i, fmt, v)?;
            }
            Op::Add(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                let out = if ty.is_float() {
                    (f32::from_bits(va) + f32::from_bits(vb)).to_bits()
                } else {
                    va.wrapping_add(vb)
                };
                self.node_val.insert(nid, out);
            }
            Op::Sub(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                let out = if ty.is_float() {
                    (f32::from_bits(va) - f32::from_bits(vb)).to_bits()
                } else {
                    va.wrapping_sub(vb)
                };
                self.node_val.insert(nid, out);
            }
            Op::Mul(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                let out = if ty.is_float() {
                    (f32::from_bits(va) * f32::from_bits(vb)).to_bits()
                } else {
                    va.wrapping_mul(vb)
                };
                self.node_val.insert(nid, out);
            }
            Op::Div(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                let out = if ty.is_float() {
                    (f32::from_bits(va) / f32::from_bits(vb)).to_bits()
                } else if vb == 0 {
                    return Err("RVSDG ref eval integer division by zero".into());
                } else if ty.is_signed() {
                    (va as i32).wrapping_div(vb as i32) as u32
                } else {
                    va / vb
                };
                self.node_val.insert(nid, out);
            }
            Op::Rem(a, b) if !ty.is_float() => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                if vb == 0 {
                    return Err("RVSDG ref eval integer remainder by zero".into());
                }
                let out = if ty.is_signed() {
                    (va as i32).wrapping_rem(vb as i32) as u32
                } else {
                    va % vb
                };
                self.node_val.insert(nid, out);
            }
            Op::BitNot(a) => {
                self.node_val.insert(nid, !self.val_of(a)?);
            }
            Op::Popcnt(a) => {
                self.node_val.insert(nid, self.val_of(a)?.count_ones());
            }
            Op::Tzcnt(a) => {
                self.node_val.insert(nid, self.val_of(a)?.trailing_zeros());
            }
            Op::Lzcnt(a) => {
                self.node_val.insert(nid, self.val_of(a)?.leading_zeros());
            }
            Op::Abs(a) => {
                let va = self.val_of(a)?;
                let out = if ty.is_float() {
                    f32::from_bits(va).abs().to_bits()
                } else if (va as i32) < 0 {
                    0u32.wrapping_sub(va)
                } else {
                    va
                };
                self.node_val.insert(nid, out);
            }
            Op::Min(a, b) | Op::Max(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                let is_min = matches!(*op, Op::Min(_, _));
                let out = if ty.is_float() {
                    let (fa, fb) = (f32::from_bits(va), f32::from_bits(vb));
                    if is_min { fa.min(fb).to_bits() } else { fa.max(fb).to_bits() }
                } else if is_min {
                    let take_a = if ty.is_signed() { (va as i32) < (vb as i32) } else { va < vb };
                    if take_a { va } else { vb }
                } else {
                    let take_a = if ty.is_signed() { (va as i32) > (vb as i32) } else { va > vb };
                    if take_a { va } else { vb }
                };
                self.node_val.insert(nid, out);
            }
            Op::Fma(a, b, c) => {
                let (va, vb, vc) = (self.val_of(a)?, self.val_of(b)?, self.val_of(c)?);
                let out = f32::from_bits(va)
                    .mul_add(f32::from_bits(vb), f32::from_bits(vc))
                    .to_bits();
                self.node_val.insert(nid, out);
            }
            Op::FSqrt(a) => {
                let out = f32::from_bits(self.val_of(a)?).sqrt().to_bits();
                self.node_val.insert(nid, out);
            }
            Op::Neg(a) => {
                let va = self.val_of(a)?;
                let out = if ty.is_float() {
                    (-f32::from_bits(va)).to_bits()
                } else {
                    0u32.wrapping_sub(va)
                };
                self.node_val.insert(nid, out);
            }
            Op::BitAnd(a, b) => {
                self.node_val.insert(nid, self.val_of(a)? & self.val_of(b)?);
            }
            Op::BitOr(a, b) => {
                self.node_val.insert(nid, self.val_of(a)? | self.val_of(b)?);
            }
            Op::BitXor(a, b) => {
                self.node_val.insert(nid, self.val_of(a)? ^ self.val_of(b)?);
            }
            Op::Shl(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                self.node_val.insert(nid, va.wrapping_shl(vb & 31));
            }
            Op::Ushr(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                self.node_val.insert(nid, va.wrapping_shr(vb & 31));
            }
            Op::Shr(a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                let out = if ty.is_signed() {
                    ((va as i32).wrapping_shr(vb & 31)) as u32
                } else {
                    va.wrapping_shr(vb & 31)
                };
                self.node_val.insert(nid, out);
            }
            Op::Cmp(kind, a, b) => {
                let (va, vb) = (self.val_of(a)?, self.val_of(b)?);
                let a_ty = self.ty_of(a);
                let out = if a_ty.is_float() {
                    eval_ref_fcmp(kind, va, vb)
                } else {
                    eval_ref_icmp(kind, va, vb, a_ty.is_signed())
                };
                self.node_val.insert(nid, out);
            }
            Op::Select { cond, t_val, f_val } => {
                let c = self.val_of(cond)?;
                let out = if c != 0 {
                    self.val_of(t_val)?
                } else {
                    self.val_of(f_val)?
                };
                self.node_val.insert(nid, out);
            }
            Op::Cast { val, to, signed } => {
                let va = self.val_of(val)?;
                let src_ty = self.ty_of(val);
                let out = if to.is_float() && !src_ty.is_float() {
                    if signed || src_ty.is_signed() {
                        ((va as i32) as f32).to_bits()
                    } else {
                        (va as f32).to_bits()
                    }
                } else if !to.is_float() && src_ty.is_float() {
                    (f32::from_bits(va) as i32) as u32
                } else {
                    va
                };
                self.node_val.insert(nid, out);
            }
            Op::Theta { ref inputs, body, ref output_tys } => {
                let reg = self
                    .func
                    .regions
                    .get(body as usize)
                    .ok_or("missing Theta body region")?
                    .clone();
                let mut carry: Vec<Option<u32>> = Vec::with_capacity(inputs.len());
                for (i, &inp) in inputs.iter().enumerate() {
                    let oty = output_tys.get(i).copied().unwrap_or_else(|| self.ty_of(inp));
                    carry.push(if oty.is_mem_token() || oty.is_ptr() {
                        None
                    } else {
                        Some(self.val_of(inp)?)
                    });
                }
                let pred_nid = reg
                    .theta_continue_pred()
                    .ok_or("Theta missing continue pred")?;
                let back_edges = reg.theta_back_edge_results().to_vec();
                let mut iters = 0usize;
                loop {
                    if iters >= AGX_GRID_REF_LOOP_FUEL {
                        return Err("RVSDG ref eval Theta loop exceeded fuel".into());
                    }
                    iters += 1;
                    for (i, &arg_id) in reg.arguments.iter().enumerate() {
                        if let Some(v) = carry[i] {
                            self.node_val.insert(arg_id, v);
                        }
                    }
                    self.eval_region(body)?;
                    let mut next = carry.clone();
                    for (i, &be) in back_edges.iter().enumerate() {
                        if carry[i].is_some() {
                            next[i] = Some(self.val_of(be)?);
                        }
                    }
                    carry = next;
                    if self.val_of(pred_nid)? == 0 {
                        break;
                    }
                }
                for n in &self.func.nodes {
                    if let Op::Project { owner, index } = n.op
                        && owner == nid
                        && let Some(Some(v)) = carry.get(index)
                    {
                        self.node_val.insert(n.id, *v);
                    }
                }
            }
            Op::Gamma { pred, ref inputs, ref branches, ref output_tys } => {
                if branches.len() != 2 {
                    return Err("RVSDG ref eval Gamma expects 2 branches".into());
                }
                let br_idx = usize::from(self.val_of(pred)? != 0);
                let br = self.func.regions[branches[br_idx] as usize].clone();
                for (&inp, &arg_id) in inputs.iter().zip(br.arguments.iter()) {
                    if let Some(v) = self.node_val.get(&inp).copied() {
                        self.node_val.insert(arg_id, v);
                    }
                }
                self.eval_region(branches[br_idx])?;
                let mut outs: Vec<Option<u32>> = vec![None; output_tys.len()];
                for (i, &res_id) in br.results.iter().enumerate() {
                    if let Some(&oty) = output_tys.get(i)
                        && !oty.is_mem_token()
                        && !oty.is_ptr()
                    {
                        outs[i] = Some(self.val_of(res_id)?);
                    }
                }
                for n in &self.func.nodes {
                    if let Op::Project { owner, index } = n.op
                        && owner == nid
                        && let Some(Some(v)) = outs.get(index)
                    {
                        self.node_val.insert(n.id, *v);
                    }
                }
            }
            Op::Project { .. } => {
                let ty = self.ty_of(nid);
                if !ty.is_mem_token() && !ty.is_ptr() && !self.node_val.contains_key(&nid) {
                    return Err(format!("RVSDG ref eval missing Project node {nid}"));
                }
            }
            ref other => {
                return Err(format!("unsupported RVSDG op in AGX grid ref eval: {other:?}"));
            }
        }
        Ok(())
    }

    fn run_lane(&mut self, gid_x: u32, gid_y: u32) -> Result<Option<u32>, String> {
        let root = self.func.regions.first().ok_or("empty RVSDG function")?.clone();
        for (p_idx, p) in self.func.params.iter().enumerate() {
            let Some(&arg_id) = root.arguments.get(p_idx) else {
                continue;
            };
            if p.buf.is_some() || p.ty.is_mem_token() || p.ty.is_ptr() {
                continue;
            }
            let v = if is_gid_x_name(&p.name) {
                gid_x
            } else if is_gid_y_name(&p.name) {
                gid_y
            } else {
                self.uniform_map.get(&p.name).copied().unwrap_or(0)
            };
            self.node_val.insert(arg_id, v);
        }
        self.eval_region(0)?;
        if let Some(&ret_nid) = root.results.first()
            && !self.ty_of(ret_nid).is_mem_token()
        {
            return Ok(Some(self.val_of(ret_nid)?));
        }
        Ok(None)
    }
}

/// Verify bit-exact execution parity between the RVSDG reference evaluator and
/// `AgxDevice::dispatch_binarch` across `>= 32` lanes using deterministic SplitMix64 inputs.
///
/// Returns `(parity_lanes, checked_elements)`.
pub fn verify_agx_grid_execution_parity(
    func: &Function,
    art: &CompiledAgxGridArtifact,
    seed: u64,
) -> Result<(usize, usize), String> {
    verify_binarch_matches_code(art)?;
    let (nx, ny, tg) = if art.uses_gid_y {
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
    let uniform_vals =
        build_uniform_values(func, art, nx, ny, buf_elems, &div_params, &mut rng);
    let mut uniform_map = BTreeMap::new();
    for (slot, name) in art.uniform_params.iter().enumerate() {
        uniform_map.insert(name.clone(), uniform_vals[slot]);
    }

    let mut init_bufs = BTreeMap::new();
    let mut buf_elem_counts = BTreeMap::new();
    for b in &func.bufs {
        let ab = build_input_buffer(
            b.elem_ty,
            b.access,
            buf_elems,
            div_bufs.contains(&b.id),
            !idx_bufs.contains(&b.id),
            &mut rng,
        );
        init_bufs.insert(b.id, ab);
        buf_elem_counts.insert(b.id, buf_elems);
    }

    // Bufferless pure scalar kernel lowered via `grid_lower`: check `r0` via `AgxMachine`.
    if func.bufs.is_empty() {
        let mut checked = 0usize;
        for idx in 0..total_lanes {
            let mut s_rng = seed.wrapping_add(idx as u64);
            let u_vals =
                build_uniform_values(func, art, nx, ny, 0, &div_params, &mut s_rng);
            let mut u_map = BTreeMap::new();
            for (slot, name) in art.uniform_params.iter().enumerate() {
                u_map.insert(name.clone(), u_vals[slot]);
            }
            let mut empty_bufs = BTreeMap::new();
            let mut ev = RefEval {
                func,
                bufs: &mut empty_bufs,
                buf_elems: &buf_elem_counts,
                uniform_map: &u_map,
                node_val: BTreeMap::new(),
                fuel: AGX_GRID_REF_LOOP_FUEL,
            };
            let ref_ret = ev.run_lane(idx as u32, 0)?;
            let mut mach = AgxMachine::new(0, idx as u32);
            for (slot, &v) in u_vals.iter().enumerate() {
                mach.uniforms[slot] = v;
            }
            mach.run(&art.agx_code, AGX_DEFAULT_FUEL)?;
            if let Some(expected) = ref_ret {
                let got = mach.r[0][0];
                if got != expected {
                    return Err(format!(
                        "AGX scalar-grid parity mismatch on {} lane={idx}: rvsdg=0x{expected:08x} agx=0x{got:08x}",
                        func.name
                    ));
                }
            }
            checked += 1;
        }
        return Ok((total_lanes, checked));
    }

    // Execute reference RVSDG evaluator across every `(gy, gx)` lane.
    let mut ref_bufs = init_bufs.clone();
    for gy in 0..ny {
        for gx in 0..nx {
            let mut ev = RefEval {
                func,
                bufs: &mut ref_bufs,
                buf_elems: &buf_elem_counts,
                uniform_map: &uniform_map,
                node_val: BTreeMap::new(),
                fuel: AGX_GRID_REF_LOOP_FUEL,
            };
            let _ = ev.run_lane(gx as u32, gy as u32)?;
        }
    }

    // Execute actual `MTLBinaryArchive` (`_agc.main`) on `AgxDevice`.
    let mut dev = AgxDevice::new();
    for (&bid, buf) in &init_bufs {
        dev.bind_buffer(bid, buf.clone());
    }
    dev.set_uniforms(&uniform_vals)?;
    let cfg = AgxDispatchConfig::threads([nx as u32, ny as u32, 1], tg, 0);
    dev.dispatch_binarch(&art.binarch_bytes, cfg)?;

    let mut checked = 0usize;
    for b in &func.bufs {
        let fmt = elem_ty_to_agx_fmt(b.elem_ty);
        let ref_buf = ref_bufs
            .get(&b.id)
            .ok_or_else(|| format!("missing ref buffer {}", b.id))?;
        let dev_buf = dev
            .buffer(b.id)
            .ok_or_else(|| format!("missing AgxDevice buffer {}", b.id))?;
        if ref_buf.bytes.len() != dev_buf.bytes.len() {
            return Err(format!(
                "AGX grid parity byte length mismatch on {} buf{}: ref={} dev={}",
                func.name,
                b.id,
                ref_buf.bytes.len(),
                dev_buf.bytes.len()
            ));
        }
        for i in 0..buf_elems {
            let rv = read_mem_fmt(&ref_buf.bytes, i, fmt)?;
            let dv = read_mem_fmt(&dev_buf.bytes, i, fmt)?;
            if rv != dv {
                return Err(format!(
                    "AGX grid parity mismatch on {} buf{}[{}]: rvsdg=0x{rv:08x} agx=0x{dv:08x}",
                    func.name, b.id, i
                ));
            }
            checked += 1;
        }
    }
    Ok((total_lanes, checked))
}

