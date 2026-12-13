//! Little-endian byte-array `(Array (_ BitVec 64) (_ BitVec 8))` memory
//! primitives and RVSDG IR encoder (`ByteMemIrCtx`) with `Gamma` + bounded `Theta`.

use std::collections::BTreeMap;

use crate::ir::{CmpKind, ElemTy, Function, Node, NodeId, Op, RegionId};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_i64, bv_u64, bvadd, bvand, bveq, bvlshr, bvmul, bvne, bvor, bvsge,
    bvsgt, bvshl, bvsle, bvslt, bvsub, bvuge, bvugt, bvule, bvult, bvxor, cast_bv64_to_elem_ty,
    concat, extract, sign_extend, smt_and, smt_ite, smt_not, zero_extend,
};

use super::{buf_base_addr, encode_ir_f32_cmp, encode_ir_f32_op};

const BYTE_ARRAY_SORT: &str = "(Array (_ BitVec 64) (_ BitVec 8))";

/// Declares an unconstrained symbolic little-endian byte array.
pub fn declare_byte_array(builder: &mut SmtBuilder, prefix: &str) -> String {
    builder.mark_uses_arrays();
    let name = builder.fresh_name(prefix);
    builder
        .declarations
        .push(format!("(declare-const {name} {BYTE_ARRAY_SORT})"));
    name
}

/// Defines a named little-endian byte array SSA binding.
pub fn define_byte_array(builder: &mut SmtBuilder, prefix: &str, expr: &str) -> String {
    builder.mark_uses_arrays();
    builder.emit_binding(prefix, BYTE_ARRAY_SORT, expr)
}

fn byte_addr_at(addr: &str, off: u64) -> String {
    if off == 0 {
        addr.to_owned()
    } else {
        bvadd(addr, &bv_u64(off, 64))
    }
}

/// Reads a 32-bit little-endian `f32` bit carrier from `(Array (_ BitVec 64) (_ BitVec 8))`.
#[must_use]
pub fn load_f32_le_bv32(mem: &str, addr: &str) -> String {
    let b0 = format!("(select {mem} {})", byte_addr_at(addr, 0));
    let b1 = format!("(select {mem} {})", byte_addr_at(addr, 1));
    let b2 = format!("(select {mem} {})", byte_addr_at(addr, 2));
    let b3 = format!("(select {mem} {})", byte_addr_at(addr, 3));
    concat(&b3, &concat(&b2, &concat(&b1, &b0)))
}

/// Stores a 32-bit little-endian `f32` bit carrier into `(Array (_ BitVec 64) (_ BitVec 8))`.
#[must_use]
pub fn store_f32_le_bv32(mem: &str, addr: &str, bv32: &str) -> String {
    let mut cur = mem.to_owned();
    for i in 0u16..4 {
        let lo = i * 8;
        let byte_val = extract(lo + 7, lo, bv32);
        let byte_addr = byte_addr_at(addr, u64::from(i));
        cur = format!("(store {cur} {byte_addr} {byte_val})");
    }
    cur
}

trait Clamp1To8 {
    fn clamp_val_1_to_8(self) -> u8;
}

impl Clamp1To8 for u8 {
    fn clamp_val_1_to_8(self) -> u8 {
        if self < 1 {
            1
        } else if self > 8 {
            8
        } else {
            self
        }
    }
}

/// Reads `1..=8` little-endian bytes from a byte array and normalizes to 64 bits.
#[must_use]
pub fn load_le_bytes_bv64(mem: &str, addr: &str, bytes: u8, ty: ElemTy) -> String {
    let count = bytes.clamp_val_1_to_8();
    if count == 4 {
        let bv32 = load_f32_le_bv32(mem, addr);
        return match ty {
            ElemTy::I32 => sign_extend(32, &bv32),
            ElemTy::U32 | ElemTy::F32 => zero_extend(32, &bv32),
            _ => cast_bv64_to_elem_ty(&zero_extend(32, &bv32), ty),
        };
    }
    let mut acc = format!("(select {mem} {})", byte_addr_at(addr, 0));
    for i in 1..u64::from(count) {
        let b = format!("(select {mem} {})", byte_addr_at(addr, i));
        acc = concat(&b, &acc);
    }
    let bits = u16::from(count) * 8;
    if bits < 64 {
        match ty {
            ElemTy::I8 | ElemTy::I16 | ElemTy::I32 => sign_extend(64 - bits, &acc),
            ElemTy::U8 | ElemTy::U16 | ElemTy::U32 | ElemTy::F32 => zero_extend(64 - bits, &acc),
            _ => cast_bv64_to_elem_ty(&zero_extend(64 - bits, &acc), ty),
        }
    } else {
        cast_bv64_to_elem_ty(&acc, ty)
    }
}

/// Stores `1..=8` little-endian bytes of `val64` into a byte array.
#[must_use]
pub fn store_le_bytes_bv64(mem: &str, addr: &str, val64: &str, bytes: u8) -> String {
    let count = bytes.clamp_val_1_to_8();
    if count == 4 {
        return store_f32_le_bv32(mem, addr, &extract(31, 0, val64));
    }
    let mut cur = mem.to_owned();
    for i in 0..u16::from(count) {
        let lo = i * 8;
        let byte_val = extract(lo + 7, lo, val64);
        let byte_addr = byte_addr_at(addr, u64::from(i));
        cur = format!("(store {cur} {byte_addr} {byte_val})");
    }
    cur
}

pub(super) struct ByteMemIrCtx<'a> {
    pub builder: &'a mut SmtBuilder,
    pub func: &'a Function,
    pub buf_lens: &'a [String],
    pub mems: Vec<String>,
    pub env: BTreeMap<NodeId, String>,
    pub concrete: BTreeMap<NodeId, i64>,
    pub tuple_outs: BTreeMap<NodeId, Vec<String>>,
    pub tuple_conc: BTreeMap<NodeId, Vec<Option<i64>>>,
    pub bound_preconds: Vec<String>,
    pub partition: Vec<String>,
    pub theta_depth: usize,
    pub max_unroll: usize,
}

impl<'a> ByteMemIrCtx<'a> {
    pub(super) fn encode_region(&mut self, rid: RegionId) -> Result<Vec<String>, TvError> {
        let node_ids = self.func.regions[rid].nodes.clone();
        for nid in node_ids {
            self.encode_region_node(nid)?;
        }
        self.func.regions[rid]
            .results
            .iter()
            .map(|&id| {
                self.env
                    .get(&id)
                    .cloned()
                    .ok_or_else(|| TvError::InvalidIr(format!("missing region result {id}")))
            })
            .collect()
    }

    fn encode_region_node(&mut self, nid: NodeId) -> Result<(), TvError> {
        let node = self.func.nodes[nid].clone();
        match &node.op {
            Op::RegionArg { .. } => Ok(()),
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => self.encode_theta(nid, inputs, *body, output_tys),
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => self.encode_gamma(nid, *pred, inputs, branches, output_tys),
            Op::Project { owner, index } => self.apply_project(nid, *owner, *index),
            _ => {
                let raw = self.encode_node(&node)?;
                let casted = cast_bv64_to_elem_ty(&raw, node.ty);
                let sym = self.builder.define_bv(&format!("ir_n{nid}"), 64, &casted);
                self.env.insert(nid, sym);
                match node.op {
                    Op::ConstInt(c) => {
                        self.concrete.insert(nid, node.ty.cast_i64(c));
                    }
                    Op::ConstF32(bits) => {
                        self.concrete.insert(nid, i64::from(bits));
                    }
                    Op::ConstF64(bits) => {
                        self.concrete.insert(nid, bits as i64);
                    }
                    _ => {
                        self.concrete.remove(&nid);
                    }
                }
                Ok(())
            }
        }
    }

    fn apply_project(&mut self, nid: NodeId, owner: NodeId, index: usize) -> Result<(), TvError> {
        let val = self
            .tuple_outs
            .get(&owner)
            .and_then(|v| v.get(index))
            .cloned()
            .ok_or_else(|| TvError::InvalidIr(format!("Project {nid} missing {owner}.{index}")))?;
        self.env.insert(nid, val);
        if let Some(c) = self
            .tuple_conc
            .get(&owner)
            .and_then(|v| v.get(index))
            .copied()
            .flatten()
        {
            self.concrete.insert(nid, c);
        } else {
            self.concrete.remove(&nid);
        }
        Ok(())
    }

    fn encode_node(&mut self, node: &Node) -> Result<String, TvError> {
        let nid = node.id;
        let get = |id: NodeId| -> Result<String, TvError> {
            self.env
                .get(&id)
                .cloned()
                .ok_or_else(|| TvError::InvalidIr(format!("missing operand {id} for {nid}")))
        };
        if node.ty == ElemTy::F32
            && matches!(
                node.op,
                Op::Add(..)
                    | Op::Sub(..)
                    | Op::Mul(..)
                    | Op::Div(..)
                    | Op::Fma(..)
                    | Op::FSqrt(_)
                    | Op::Neg(_)
                    | Op::Abs(_)
                    | Op::Min(..)
                    | Op::Max(..)
            )
        {
            let (a, b, c) = match &node.op {
                Op::Add(a, b)
                | Op::Sub(a, b)
                | Op::Mul(a, b)
                | Op::Div(a, b)
                | Op::Min(a, b)
                | Op::Max(a, b) => (get(*a)?, Some(get(*b)?), None),
                Op::Fma(a, b, c) => (get(*a)?, Some(get(*b)?), Some(get(*c)?)),
                Op::FSqrt(a) | Op::Neg(a) | Op::Abs(a) => (get(*a)?, None, None),
                _ => unreachable!(),
            };
            return encode_ir_f32_op(
                self.builder,
                "ir",
                nid,
                &node.op,
                &a,
                b.as_deref(),
                c.as_deref(),
            );
        }
        match &node.op {
            Op::ConstInt(c) => Ok(bv_i64(*c, 64)),
            Op::ConstF32(bits) => Ok(bv_u64(u64::from(*bits), 64)),
            Op::ConstF64(bits) => Ok(bv_u64(*bits, 64)),
            Op::MemInit
            | Op::BufPtr(_)
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::Init { .. }
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. } => Ok(bv_u64(0, 64)),
            Op::SliceLen(b) => self
                .buf_lens
                .get(usize::from(*b))
                .cloned()
                .ok_or_else(|| TvError::InvalidIr(format!("missing SliceLen {b}"))),
            Op::BoundsCheck { idx, .. } => get(*idx),
            Op::Load { buf, idx, .. } => {
                let bi = usize::from(*buf);
                let decl = &self.func.bufs[bi];
                let eb = u64::from(decl.elem_ty.bytes().max(1));
                let addr = bvadd(
                    &bv_u64(buf_base_addr(bi), 64),
                    &bvmul(&get(*idx)?, &bv_u64(eb, 64)),
                );
                let loaded = if decl.elem_ty == ElemTy::F32 {
                    let bv32 = self.builder.define_bv(
                        &format!("ir_ld32_{nid}"),
                        32,
                        &load_f32_le_bv32(&self.mems[bi], &addr),
                    );
                    zero_extend(32, &bv32)
                } else {
                    load_le_bytes_bv64(
                        &self.mems[bi],
                        &addr,
                        decl.elem_ty.bytes().max(1),
                        decl.elem_ty,
                    )
                };
                let sym = self.builder.define_bv(&format!("ir_ld{nid}"), 64, &loaded);
                let dom = decl.domain.meet(decl.elem_ty.natural_domain());
                self.builder.assert_value_domain(&sym, decl.elem_ty, dom);
                Ok(sym)
            }
            Op::Store { buf, idx, val, .. } => {
                let bi = usize::from(*buf);
                let decl = &self.func.bufs[bi];
                let eb = u64::from(decl.elem_ty.bytes().max(1));
                let addr = bvadd(
                    &bv_u64(buf_base_addr(bi), 64),
                    &bvmul(&get(*idx)?, &bv_u64(eb, 64)),
                );
                let stored = cast_bv64_to_elem_ty(&get(*val)?, decl.elem_ty);
                let next = store_le_bytes_bv64(
                    &self.mems[bi],
                    &addr,
                    &stored,
                    decl.elem_ty.bytes().max(1),
                );
                self.mems[bi] =
                    define_byte_array(self.builder, &format!("ir_st{nid}_b{bi}"), &next);
                Ok(bv_u64(0, 64))
            }
            Op::Add(a, b) => Ok(bvadd(&get(*a)?, &get(*b)?)),
            Op::Sub(a, b) => Ok(bvsub(&get(*a)?, &get(*b)?)),
            Op::Mul(a, b) => Ok(bvmul(&get(*a)?, &get(*b)?)),
            Op::Shl(a, b) => Ok(bvshl(
                &get(*a)?,
                &bvand(&get(*b)?, &bv_u64(u64::from(node.ty.bits().max(1) - 1), 64)),
            )),
            Op::Ushr(a, b) => Ok(bvlshr(
                &get(*a)?,
                &bvand(&get(*b)?, &bv_u64(u64::from(node.ty.bits().max(1) - 1), 64)),
            )),
            Op::BitAnd(a, b) => Ok(bvand(&get(*a)?, &get(*b)?)),
            Op::BitOr(a, b) => Ok(bvor(&get(*a)?, &get(*b)?)),
            Op::BitXor(a, b) => Ok(bvxor(&get(*a)?, &get(*b)?)),
            Op::Cmp(k, a, b) if self.func.nodes[*a].ty == ElemTy::F32 => {
                Ok(encode_ir_f32_cmp(self.builder, *k, &get(*a)?, &get(*b)?))
            }
            Op::Cmp(k, a, b) => {
                let (l, r) = (get(*a)?, get(*b)?);
                let p = match k {
                    CmpKind::Eq => bveq(&l, &r),
                    CmpKind::Ne => bvne(&l, &r),
                    CmpKind::Lt => bvslt(&l, &r),
                    CmpKind::Le => bvsle(&l, &r),
                    CmpKind::Gt => bvsgt(&l, &r),
                    CmpKind::Ge => bvsge(&l, &r),
                    CmpKind::Ult => bvult(&l, &r),
                    CmpKind::Ule => bvule(&l, &r),
                    CmpKind::Ugt => bvugt(&l, &r),
                    CmpKind::Uge => bvuge(&l, &r),
                };
                Ok(smt_ite(&p, &bv_u64(1, 64), &bv_u64(0, 64)))
            }
            Op::Select { cond, t_val, f_val } => Ok(smt_ite(
                &bvne(&get(*cond)?, &bv_u64(0, 64)),
                &get(*t_val)?,
                &get(*f_val)?,
            )),
            Op::Cast { val, to, .. } => Ok(cast_bv64_to_elem_ty(&get(*val)?, *to)),
            _ => Err(TvError::UnsupportedIr(format!(
                "unsupported op in QF_ABVFP byte-array encoder: {:?}",
                node.op
            ))),
        }
    }

    fn encode_gamma(
        &mut self,
        nid: NodeId,
        pred: NodeId,
        g_inputs: &[NodeId],
        branches: &[RegionId],
        output_tys: &[ElemTy],
    ) -> Result<(), TvError> {
        let pred_bv = self.env[&pred].clone();
        let base_mems = self.mems.clone();
        let mut br_res = Vec::with_capacity(branches.len());
        let mut br_mems = Vec::with_capacity(branches.len());
        for &br_id in branches {
            let reg = &self.func.regions[br_id];
            for (slot, &in_id) in g_inputs.iter().enumerate() {
                self.env
                    .insert(reg.arguments[slot], self.env[&in_id].clone());
                if let Some(c) = self.concrete.get(&in_id).copied() {
                    self.concrete.insert(reg.arguments[slot], c);
                } else {
                    self.concrete.remove(&reg.arguments[slot]);
                }
            }
            self.mems = base_mems.clone();
            br_res.push(self.encode_region(br_id)?);
            br_mems.push(self.mems.clone());
        }
        self.mems = base_mems;
        let mut outs = Vec::with_capacity(output_tys.len());
        for (oi, &oty) in output_tys.iter().enumerate() {
            let mut acc = br_res.last().unwrap()[oi].clone();
            for bi in (0..branches.len() - 1).rev() {
                let cond = if bi == 0 {
                    bvsle(&pred_bv, &bv_u64(0, 64))
                } else {
                    bveq(&pred_bv, &bv_u64(bi as u64, 64))
                };
                acc = smt_ite(&cond, &br_res[bi][oi], &acc);
            }
            let sym = self.builder.define_bv(
                &format!("ir_g{nid}_{oi}"),
                64,
                &cast_bv64_to_elem_ty(&acc, oty),
            );
            outs.push(sym);
        }
        for mi in 0..self.mems.len() {
            if !br_mems.iter().all(|m| m[mi] == br_mems[0][mi]) {
                let mut acc = br_mems.last().unwrap()[mi].clone();
                for bi in (0..branches.len() - 1).rev() {
                    let cond = if bi == 0 {
                        bvsle(&pred_bv, &bv_u64(0, 64))
                    } else {
                        bveq(&pred_bv, &bv_u64(bi as u64, 64))
                    };
                    acc = smt_ite(&cond, &br_mems[bi][mi], &acc);
                }
                self.mems[mi] = define_byte_array(self.builder, &format!("ir_gm{nid}_{mi}"), &acc);
            }
        }
        self.tuple_outs.insert(nid, outs);
        self.tuple_conc.remove(&nid);
        Ok(())
    }

    fn encode_theta(
        &mut self,
        nid: NodeId,
        inputs: &[NodeId],
        body: RegionId,
        output_tys: &[ElemTy],
    ) -> Result<(), TvError> {
        let breg_args = self.func.regions[body].arguments.clone();
        let mut init_pairs = Vec::with_capacity(inputs.len());
        for (s, &in_id) in inputs.iter().enumerate() {
            init_pairs.push((
                breg_args[s],
                self.env[&in_id].clone(),
                self.concrete.get(&in_id).copied(),
            ));
        }
        for (a, v, c) in init_pairs {
            self.env.insert(a, v);
            if let Some(cv) = c {
                self.concrete.insert(a, cv);
            } else {
                self.concrete.remove(&a);
            }
        }
        self.theta_depth += 1;
        let mut running: Option<String> = None;
        let mut arms: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
        for step in 1..=self.max_unroll {
            let res = self.encode_region(body)?;
            let cont_bv = res[0].clone();
            let is_exit = bveq(&cont_bv, &bv_u64(0, 64));
            let is_cont = bvne(&cont_bv, &bv_u64(0, 64));
            let exit_c = match &running {
                None => is_exit,
                Some(rc) => smt_and(&[rc.clone(), is_exit]),
            };
            let mut arm_outs = Vec::with_capacity(output_tys.len());
            for (i, &oty) in output_tys.iter().enumerate() {
                arm_outs.push(self.builder.define_bv(
                    &format!("ir_t{nid}_s{step}_{i}"),
                    64,
                    &cast_bv64_to_elem_ty(&res[i + 1], oty),
                ));
            }
            arms.push((exit_c, arm_outs, self.mems.clone()));
            running = Some(match running {
                None => is_cont,
                Some(rc) => smt_and(&[rc, is_cont]),
            });
            if step == self.max_unroll {
                if let Some(rc) = &running {
                    self.bound_preconds.push(smt_not(rc));
                }
                break;
            }
            for (s, &arg) in breg_args.iter().enumerate() {
                self.env.insert(arg, res[s + 1].clone());
                self.concrete.remove(&arg);
            }
        }
        self.theta_depth -= 1;
        let mut merged = Vec::with_capacity(output_tys.len());
        for (i, &oty) in output_tys.iter().enumerate() {
            let mut acc = arms.last().unwrap().1[i].clone();
            for (c, vs, _) in arms[..arms.len() - 1].iter().rev() {
                acc = smt_ite(c, &vs[i], &acc);
            }
            merged.push(self.builder.define_bv(
                &format!("ir_t{nid}_{i}"),
                64,
                &cast_bv64_to_elem_ty(&acc, oty),
            ));
        }
        for mi in 0..self.mems.len() {
            if !arms.iter().all(|(_, _, m)| m[mi] == arms[0].2[mi]) {
                let mut acc = arms.last().unwrap().2[mi].clone();
                for (c, _, ms) in arms[..arms.len() - 1].iter().rev() {
                    acc = smt_ite(c, &ms[mi], &acc);
                }
                self.mems[mi] = define_byte_array(self.builder, &format!("ir_tm{nid}_{mi}"), &acc);
            }
        }
        if self.theta_depth == 0 {
            self.partition = arms.into_iter().map(|(c, _, _)| c).collect();
        }
        self.tuple_outs.insert(nid, merged);
        self.tuple_conc.remove(&nid);
        Ok(())
    }
}
