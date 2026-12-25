// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Shared SMT2 bitvector/array builder and RVSDG symbolic executor (`QF_ABV` / `QF_AUFBV`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::gpu_ops::{GpuSmtState, emit_gpu_host_effect_smt, fcvt_uf_name};
use super::super::grid_util::elem_ty_to_agx_fmt;
use super::super::isa::{
    AGX_FMT_F32, AGX_FMT_I8, AGX_FMT_I16, AGX_FMT_U8, AGX_FMT_U16, AGX_FMT_U32, BITCNT_BITNOT,
    BITCNT_LZCNT, BITCNT_POPCNT, BITCNT_TZCNT, FCMP_OEQ, FCMP_OGE, FCMP_OGT, FCMP_OLE, FCMP_OLT,
    FCMP_ONE, FCVT_F32_TO_I32, FCVT_FABS32, FCVT_FNEG32, FCVT_FSQRT32, FCVT_I32_TO_F32,
    FCVT_U32_TO_F32, ICMP_EQ, ICMP_GES, ICMP_GEU, ICMP_GTS, ICMP_GTU, ICMP_LES, ICMP_LEU,
    ICMP_LTS, ICMP_LTU, ICMP_NE,
};

pub(super) struct SmtBuilder {
    pub(super) body: String,
    next_id: usize,
    pub(super) uses_float_uf: bool,
    pub(super) uses_gpu_uf: bool,
    declared_ufs: BTreeSet<&'static str>,
    declared_arr_ufs: BTreeSet<&'static str>,
    bv_cache: BTreeMap<String, String>,
    bool_cache: BTreeMap<String, String>,
    arr_cache: BTreeMap<String, String>,
}

impl SmtBuilder {
    pub(super) fn new() -> Self {
        Self {
            body: String::with_capacity(4096),
            next_id: 0,
            uses_float_uf: false,
            uses_gpu_uf: false,
            declared_ufs: BTreeSet::new(),
            declared_arr_ufs: BTreeSet::new(),
            bv_cache: BTreeMap::new(),
            bool_cache: BTreeMap::new(),
            arr_cache: BTreeMap::new(),
        }
    }

    pub(super) fn fresh_bv(&mut self, expr: &str) -> String {
        if let Some(hit) = self.bv_cache.get(expr) {
            return hit.clone();
        }
        let nm = format!("t{}", self.next_id);
        self.next_id += 1;
        let _ = writeln!(&mut self.body, "(declare-const {nm} (_ BitVec 32))");
        let _ = writeln!(&mut self.body, "(assert (= {nm} {expr}))");
        self.bv_cache.insert(expr.to_owned(), nm.clone());
        nm
    }

    pub(super) fn fresh_bool(&mut self, expr: &str) -> String {
        if expr == "true" || expr == "false" {
            return expr.to_owned();
        }
        if let Some(hit) = self.bool_cache.get(expr) {
            return hit.clone();
        }
        let nm = format!("p{}", self.next_id);
        self.next_id += 1;
        let _ = writeln!(&mut self.body, "(declare-const {nm} Bool)");
        let _ = writeln!(&mut self.body, "(assert (= {nm} {expr}))");
        self.bool_cache.insert(expr.to_owned(), nm.clone());
        nm
    }

    fn fresh_arr(&mut self, expr: &str) -> String {
        if let Some(hit) = self.arr_cache.get(expr) {
            return hit.clone();
        }
        let nm = format!("m{}", self.next_id);
        self.next_id += 1;
        let _ = writeln!(
            &mut self.body,
            "(declare-const {nm} (Array (_ BitVec 32) (_ BitVec 32)))"
        );
        let _ = writeln!(&mut self.body, "(assert (= {nm} {expr}))");
        self.arr_cache.insert(expr.to_owned(), nm.clone());
        nm
    }

    pub(super) fn and_bool(&mut self, a: &str, b: &str) -> String {
        match (a, b) {
            ("true", x) | (x, "true") => x.to_owned(),
            ("false", _) | (_, "false") => "false".to_owned(),
            _ if a == b => a.to_owned(),
            _ => self.fresh_bool(&format!("(and {a} {b})")),
        }
    }

    pub(super) fn or_bool(&mut self, a: &str, b: &str) -> String {
        match (a, b) {
            ("false", x) | (x, "false") => x.to_owned(),
            ("true", _) | (_, "true") => "true".to_owned(),
            _ if a == b => a.to_owned(),
            _ => self.fresh_bool(&format!("(or {a} {b})")),
        }
    }

    pub(super) fn not_bool(&mut self, a: &str) -> String {
        match a {
            "true" => "false".to_owned(),
            "false" => "true".to_owned(),
            _ => self.fresh_bool(&format!("(not {a})")),
        }
    }

    pub(super) fn ite_bv(&mut self, cond: &str, t: &str, f: &str) -> String {
        match cond {
            "true" => t.to_owned(),
            "false" => f.to_owned(),
            _ if t == f => t.to_owned(),
            _ => self.fresh_bv(&format!("(ite {cond} {t} {f})")),
        }
    }

    pub(super) fn ite_arr(&mut self, cond: &str, t: &str, f: &str) -> String {
        match cond {
            "true" => t.to_owned(),
            "false" => f.to_owned(),
            _ if t == f => t.to_owned(),
            _ => self.fresh_arr(&format!("(ite {cond} {t} {f})")),
        }
    }

    pub(super) fn nz_bool(&mut self, bv: &str) -> String {
        self.fresh_bool(&format!("(distinct {bv} #x00000000)"))
    }

    fn declare_uf(&mut self, name: &'static str, arity: usize) {
        if self.declared_ufs.insert(name) {
            let mut sig = String::new();
            for i in 0..arity {
                if i > 0 {
                    sig.push(' ');
                }
                sig.push_str("(_ BitVec 32)");
            }
            let _ = writeln!(
                &mut self.body,
                "(declare-fun {name} ({sig}) (_ BitVec 32))"
            );
        }
    }

    pub(super) fn uf_call(&mut self, name: &'static str, args: &[&str]) -> String {
        self.uses_float_uf = true;
        self.declare_uf(name, args.len());
        let mut expr = format!("({name}");
        for a in args {
            expr.push(' ');
            expr.push_str(a);
        }
        expr.push(')');
        self.fresh_bv(&expr)
    }

    pub(super) fn uf_call_gpu(&mut self, name: &'static str, args: &[&str]) -> String {
        self.uses_gpu_uf = true;
        self.declare_uf(name, args.len());
        let mut expr = format!("({name}");
        for a in args {
            expr.push(' ');
            expr.push_str(a);
        }
        expr.push(')');
        self.fresh_bv(&expr)
    }

    pub(super) fn tg_barrier_arr(&mut self, arr: &str, epoch: u32) -> String {
        self.uses_gpu_uf = true;
        if self.declared_arr_ufs.insert("uf_tg_barrier") {
            let _ = writeln!(
                &mut self.body,
                "(declare-fun uf_tg_barrier ((Array (_ BitVec 32) (_ BitVec 32)) (_ BitVec 32)) (Array (_ BitVec 32) (_ BitVec 32)))"
            );
        }
        self.fresh_arr(&format!("(uf_tg_barrier {arr} #x{epoch:08x})"))
    }

    pub(super) fn load_fmt(&mut self, arr: &str, idx: &str, fmt: u8) -> Result<String, String> {
        let raw = self.fresh_bv(&format!("(select {arr} {idx})"));
        let expr = match fmt {
            AGX_FMT_U32 | AGX_FMT_F32 => return Ok(raw),
            AGX_FMT_U8 => format!("((_ zero_extend 24) ((_ extract 7 0) {raw}))"),
            AGX_FMT_I8 => format!("((_ sign_extend 24) ((_ extract 7 0) {raw}))"),
            AGX_FMT_U16 => format!("((_ zero_extend 16) ((_ extract 15 0) {raw}))"),
            AGX_FMT_I16 => format!("((_ sign_extend 16) ((_ extract 15 0) {raw}))"),
            other => return Err(format!("unsupported SMT2 load fmt {other}")),
        };
        Ok(self.fresh_bv(&expr))
    }

    pub(super) fn store_fmt(&mut self, arr: &str, idx: &str, val: &str, fmt: u8) -> Result<String, String> {
        let masked = match fmt {
            AGX_FMT_U32 | AGX_FMT_F32 => val.to_owned(),
            AGX_FMT_U8 | AGX_FMT_I8 => {
                self.fresh_bv(&format!("((_ zero_extend 24) ((_ extract 7 0) {val}))"))
            }
            AGX_FMT_U16 | AGX_FMT_I16 => {
                self.fresh_bv(&format!("((_ zero_extend 16) ((_ extract 15 0) {val}))"))
            }
            other => return Err(format!("unsupported SMT2 store fmt {other}")),
        };
        Ok(self.fresh_arr(&format!("(store {arr} {idx} {masked})")))
    }

    pub(super) fn bitcnt_bv(&mut self, val: &str, mode: u8) -> Result<String, String> {
        match mode {
            BITCNT_BITNOT => Ok(self.fresh_bv(&format!("(bvnot {val})"))),
            BITCNT_POPCNT => {
                let mut acc = "#x00000000".to_owned();
                for bit in 0..32 {
                    let b = self.fresh_bv(&format!(
                        "((_ zero_extend 31) ((_ extract {bit} {bit}) {val}))"
                    ));
                    acc = self.fresh_bv(&format!("(bvadd {acc} {b})"));
                }
                Ok(acc)
            }
            BITCNT_TZCNT => {
                let mut expr = "#x00000020".to_owned();
                for bit in (0..32).rev() {
                    expr = format!(
                        "(ite (= ((_ extract {bit} {bit}) {val}) #b1) #x{bit:08x} {expr})"
                    );
                }
                Ok(self.fresh_bv(&expr))
            }
            BITCNT_LZCNT => {
                let mut expr = "#x00000020".to_owned();
                for bit in 0..32 {
                    let lz = 31 - bit;
                    expr = format!(
                        "(ite (= ((_ extract {bit} {bit}) {val}) #b1) #x{lz:08x} {expr})"
                    );
                }
                Ok(self.fresh_bv(&expr))
            }
            other => Err(format!("unsupported SMT2 bitcnt mode {other}")),
        }
    }

    pub(super) fn icmp_bv(&mut self, va: &str, vb: &str, cond: u8) -> Result<String, String> {
        let pred = match cond {
            ICMP_EQ => format!("(= {va} {vb})"),
            ICMP_NE => format!("(distinct {va} {vb})"),
            ICMP_LTS => format!("(bvslt {va} {vb})"),
            ICMP_LES => format!("(bvsle {va} {vb})"),
            ICMP_GTS => format!("(bvsgt {va} {vb})"),
            ICMP_GES => format!("(bvsge {va} {vb})"),
            ICMP_LTU => format!("(bvult {va} {vb})"),
            ICMP_LEU => format!("(bvule {va} {vb})"),
            ICMP_GTU => format!("(bvugt {va} {vb})"),
            ICMP_GEU => format!("(bvuge {va} {vb})"),
            other => return Err(format!("unsupported SMT2 icmp cond {other}")),
        };
        Ok(self.fresh_bv(&format!("(ite {pred} #x00000001 #x00000000)")))
    }

    pub(super) fn fcmp_bv(&mut self, va: &str, vb: &str, cond: u8) -> Result<String, String> {
        let name = match cond {
            FCMP_OEQ => "z_f32_oeq",
            FCMP_ONE => "z_f32_one",
            FCMP_OLT => "z_f32_olt",
            FCMP_OLE => "z_f32_ole",
            FCMP_OGT => "z_f32_ogt",
            FCMP_OGE => "z_f32_oge",
            other => return Err(format!("unsupported SMT2 fcmp cond {other}")),
        };
        Ok(self.uf_call(name, &[va, vb]))
    }

    pub(super) fn fcvt_bv(&mut self, va: &str, mode: u8) -> Result<String, String> {
        match mode {
            FCVT_FNEG32 => Ok(self.fresh_bv(&format!("(bvxor {va} #x80000000)"))),
            FCVT_FABS32 => Ok(self.fresh_bv(&format!("(bvand {va} #x7fffffff)"))),
            other => {
                let nm = fcvt_uf_name(other)
                    .ok_or_else(|| format!("unsupported SMT2 fcvt mode {other}"))?;
                Ok(self.uf_call(nm, &[va]))
            }
        }
    }

    pub(super) fn bitop_lut(&mut self, va: &str, vb: &str, lut: u8) -> String {
        match lut {
            0x8 => self.fresh_bv(&format!("(bvand {va} {vb})")),
            0xe => self.fresh_bv(&format!("(bvor {va} {vb})")),
            0x6 => self.fresh_bv(&format!("(bvxor {va} {vb})")),
            _ => {
                let mut acc = "#x00000000".to_owned();
                if (lut & 0x1) != 0 {
                    let t = self.fresh_bv(&format!("(bvand (bvnot {va}) (bvnot {vb}))"));
                    acc = self.fresh_bv(&format!("(bvor {acc} {t})"));
                }
                if (lut & 0x2) != 0 {
                    let t = self.fresh_bv(&format!("(bvand (bvnot {va}) {vb})"));
                    acc = self.fresh_bv(&format!("(bvor {acc} {t})"));
                }
                if (lut & 0x4) != 0 {
                    let t = self.fresh_bv(&format!("(bvand {va} (bvnot {vb}))"));
                    acc = self.fresh_bv(&format!("(bvor {acc} {t})"));
                }
                if (lut & 0x8) != 0 {
                    let t = self.fresh_bv(&format!("(bvand {va} {vb})"));
                    acc = self.fresh_bv(&format!("(bvor {acc} {t})"));
                }
                acc
            }
        }
    }
}

fn icmp_kind_code(kind: CmpKind, signed: bool) -> u8 {
    match (kind, signed) {
        (CmpKind::Eq, _) => ICMP_EQ,
        (CmpKind::Ne, _) => ICMP_NE,
        (CmpKind::Lt, true) => ICMP_LTS,
        (CmpKind::Le, true) => ICMP_LES,
        (CmpKind::Gt, true) => ICMP_GTS,
        (CmpKind::Ge, true) => ICMP_GES,
        (CmpKind::Lt, false) | (CmpKind::Ult, _) => ICMP_LTU,
        (CmpKind::Le, false) | (CmpKind::Ule, _) => ICMP_LEU,
        (CmpKind::Gt, false) | (CmpKind::Ugt, _) => ICMP_GTU,
        (CmpKind::Ge, false) | (CmpKind::Uge, _) => ICMP_GEU,
    }
}

fn fcmp_kind_code(kind: CmpKind) -> u8 {
    match kind {
        CmpKind::Eq => FCMP_OEQ,
        CmpKind::Ne => FCMP_ONE,
        CmpKind::Lt | CmpKind::Ult => FCMP_OLT,
        CmpKind::Le | CmpKind::Ule => FCMP_OLE,
        CmpKind::Gt | CmpKind::Ugt => FCMP_OGT,
        CmpKind::Ge | CmpKind::Uge => FCMP_OGE,
    }
}

pub(super) fn count_nested_theta_depth(func: &Function, rid: RegionId) -> usize {
    let Some(reg) = func.regions.get(rid as usize) else {
        return 0;
    };
    let mut max_d = 0usize;
    for &nid in &reg.nodes {
        let Some(node) = func.nodes.get(nid as usize) else {
            continue;
        };
        match node.op {
            Op::Theta { body, .. } => {
                max_d = max_d.max(1 + count_nested_theta_depth(func, body));
            }
            Op::Gamma { ref branches, .. } => {
                for &br in branches {
                    max_d = max_d.max(count_nested_theta_depth(func, br));
                }
            }
            _ => {}
        }
    }
    max_d
}

pub(super) struct RvsdgSymExec<'a> {
    pub(super) func: &'a Function,
    pub(super) smt: &'a mut SmtBuilder,
    pub(super) node_bv: BTreeMap<NodeId, String>,
    pub(super) mem: BTreeMap<u8, String>,
    pub(super) tg_mem: String,
    pub(super) barrier_epoch: u32,
    pub(super) barrier_divergent: String,
    pub(super) uniform_slot: BTreeMap<String, String>,
    pub(super) active: String,
    pub(super) loop_overflow: String,
    pub(super) unroll_bound: usize,
}

impl<'a> RvsdgSymExec<'a> {
    pub(super) fn bv_of(&self, id: NodeId) -> Result<String, String> {
        self.node_bv
            .get(&id)
            .cloned()
            .ok_or_else(|| format!("RVSDG SMT2 missing bv for node {id}"))
    }

    pub(super) fn ty_of(&self, id: NodeId) -> ElemTy {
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

    pub(super) fn emit_region(&mut self, rid: RegionId) -> Result<(), String> {
        let nodes = self
            .func
            .regions
            .get(rid as usize)
            .ok_or_else(|| format!("missing RVSDG region {rid}"))?
            .nodes
            .clone();
        for nid in nodes {
            let node = self
                .func
                .nodes
                .get(nid as usize)
                .ok_or_else(|| format!("missing RVSDG node {nid}"))?
                .clone();
            self.emit_node(nid, node.ty, &node.op)?;
        }
        Ok(())
    }

    fn emit_node(&mut self, nid: NodeId, ty: ElemTy, op: &Op) -> Result<(), String> {
        match *op {
            Op::RegionArg { .. }
            | Op::MemInit
            | Op::BufPtr(_)
            | Op::SafetyAssert { .. }
            | Op::CheckGen { .. }
            | Op::Init { .. } => {}
            Op::SliceLen(buf_id) => {
                let key = format!("len_buf{buf_id}");
                let sym = self
                    .uniform_slot
                    .get(&key)
                    .cloned()
                    .ok_or_else(|| format!("RVSDG SMT2 missing uniform {key}"))?;
                self.node_bv.insert(nid, sym);
            }
            Op::ConstInt(v) => {
                self.node_bv.insert(nid, format!("#x{:08x}", v as u32));
            }
            Op::ConstF32(bits) => {
                self.node_bv.insert(nid, format!("#x{bits:08x}"));
            }
            Op::ConstF64(bits) => {
                let f32_bits = (f64::from_bits(bits) as f32).to_bits();
                self.node_bv.insert(nid, format!("#x{f32_bits:08x}"));
            }
            Op::BoundsCheck { idx, .. } => {
                let v = self.bv_of(idx)?;
                self.node_bv.insert(nid, v);
            }
            Op::Load { buf, idx, .. } => {
                let iv = self.bv_of(idx)?;
                let arr = self
                    .mem
                    .get(&buf)
                    .cloned()
                    .ok_or_else(|| format!("RVSDG SMT2 unbound buffer {buf}"))?;
                let fmt = elem_ty_to_agx_fmt(self.buf_elem_ty(buf));
                let lv = self.smt.load_fmt(&arr, &iv, fmt)?;
                self.node_bv.insert(nid, lv);
            }
            Op::Store { buf, idx, val, .. } => {
                let iv = self.bv_of(idx)?;
                let vv = self.bv_of(val)?;
                let old_arr = self
                    .mem
                    .get(&buf)
                    .cloned()
                    .ok_or_else(|| format!("RVSDG SMT2 unbound buffer {buf}"))?;
                let fmt = elem_ty_to_agx_fmt(self.buf_elem_ty(buf));
                let new_arr = self.smt.store_fmt(&old_arr, &iv, &vv, fmt)?;
                let merged = self.smt.ite_arr(&self.active, &new_arr, &old_arr);
                self.mem.insert(buf, merged);
            }
            Op::Add(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = if ty.is_float() {
                    self.smt.uf_call("z_f32_add", &[&va, &vb])
                } else {
                    self.smt.fresh_bv(&format!("(bvadd {va} {vb})"))
                };
                self.node_bv.insert(nid, out);
            }
            Op::Sub(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = if ty.is_float() {
                    self.smt.uf_call("z_f32_sub", &[&va, &vb])
                } else {
                    self.smt.fresh_bv(&format!("(bvsub {va} {vb})"))
                };
                self.node_bv.insert(nid, out);
            }
            Op::Mul(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = if ty.is_float() {
                    self.smt.uf_call("z_f32_mul", &[&va, &vb])
                } else {
                    self.smt.fresh_bv(&format!("(bvmul {va} {vb})"))
                };
                self.node_bv.insert(nid, out);
            }
            Op::Div(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = if ty.is_float() {
                    self.smt.uf_call("z_f32_div", &[&va, &vb])
                } else if ty.is_signed() {
                    self.smt.fresh_bv(&format!("(bvsdiv {va} {vb})"))
                } else {
                    self.smt.fresh_bv(&format!("(bvudiv {va} {vb})"))
                };
                self.node_bv.insert(nid, out);
            }
            Op::Rem(a, b) if !ty.is_float() => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = if ty.is_signed() {
                    self.smt.fresh_bv(&format!("(bvsrem {va} {vb})"))
                } else {
                    self.smt.fresh_bv(&format!("(bvurem {va} {vb})"))
                };
                self.node_bv.insert(nid, out);
            }
            Op::BitNot(a) => {
                let va = self.bv_of(a)?;
                let out = self.smt.bitcnt_bv(&va, BITCNT_BITNOT)?;
                self.node_bv.insert(nid, out);
            }
            Op::Popcnt(a) => {
                let va = self.bv_of(a)?;
                let out = self.smt.bitcnt_bv(&va, BITCNT_POPCNT)?;
                self.node_bv.insert(nid, out);
            }
            Op::Tzcnt(a) => {
                let va = self.bv_of(a)?;
                let out = self.smt.bitcnt_bv(&va, BITCNT_TZCNT)?;
                self.node_bv.insert(nid, out);
            }
            Op::Lzcnt(a) => {
                let va = self.bv_of(a)?;
                let out = self.smt.bitcnt_bv(&va, BITCNT_LZCNT)?;
                self.node_bv.insert(nid, out);
            }
            Op::Abs(a) => {
                let va = self.bv_of(a)?;
                let out = if ty.is_float() {
                    self.smt.fcvt_bv(&va, FCVT_FABS32)?
                } else {
                    let neg = self.smt.fresh_bv(&format!("(bvsub #x00000000 {va})"));
                    let lt = self.smt.icmp_bv(&va, "#x00000000", ICMP_LTS)?;
                    let c = self.smt.nz_bool(&lt);
                    self.smt.ite_bv(&c, &neg, &va)
                };
                self.node_bv.insert(nid, out);
            }
            Op::Min(a, b) | Op::Max(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let is_min = matches!(*op, Op::Min(_, _));
                let out = if ty.is_float() {
                    let nm = if is_min { "z_f32_min" } else { "z_f32_max" };
                    self.smt.uf_call(nm, &[&va, &vb])
                } else {
                    let cond = match (is_min, ty.is_signed()) {
                        (true, true) => ICMP_LTS,
                        (true, false) => ICMP_LTU,
                        (false, true) => ICMP_GTS,
                        (false, false) => ICMP_GTU,
                    };
                    let cmp = self.smt.icmp_bv(&va, &vb, cond)?;
                    let c = self.smt.nz_bool(&cmp);
                    self.smt.ite_bv(&c, &va, &vb)
                };
                self.node_bv.insert(nid, out);
            }
            Op::Fma(a, b, c) => {
                let (va, vb, vc) = (self.bv_of(a)?, self.bv_of(b)?, self.bv_of(c)?);
                let out = self.smt.uf_call("z_f32_fma", &[&va, &vb, &vc]);
                self.node_bv.insert(nid, out);
            }
            Op::FSqrt(a) => {
                let va = self.bv_of(a)?;
                let out = self.smt.fcvt_bv(&va, FCVT_FSQRT32)?;
                self.node_bv.insert(nid, out);
            }
            Op::Neg(a) => {
                let va = self.bv_of(a)?;
                let out = if ty.is_float() {
                    self.smt.fcvt_bv(&va, FCVT_FNEG32)?
                } else {
                    self.smt.fresh_bv(&format!("(bvsub #x00000000 {va})"))
                };
                self.node_bv.insert(nid, out);
            }
            Op::BitAnd(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = self.smt.bitop_lut(&va, &vb, 0x8);
                self.node_bv.insert(nid, out);
            }
            Op::BitOr(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = self.smt.bitop_lut(&va, &vb, 0xe);
                self.node_bv.insert(nid, out);
            }
            Op::BitXor(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = self.smt.bitop_lut(&va, &vb, 0x6);
                self.node_bv.insert(nid, out);
            }
            Op::Shl(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = self
                    .smt
                    .fresh_bv(&format!("(bvshl {va} (bvand {vb} #x0000001f))"));
                self.node_bv.insert(nid, out);
            }
            Op::Ushr(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let out = self
                    .smt
                    .fresh_bv(&format!("(bvlshr {va} (bvand {vb} #x0000001f))"));
                self.node_bv.insert(nid, out);
            }
            Op::Shr(a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let sop = if ty.is_signed() { "bvashr" } else { "bvlshr" };
                let out = self
                    .smt
                    .fresh_bv(&format!("({sop} {va} (bvand {vb} #x0000001f))"));
                self.node_bv.insert(nid, out);
            }
            Op::Cmp(kind, a, b) => {
                let (va, vb) = (self.bv_of(a)?, self.bv_of(b)?);
                let a_ty = self.ty_of(a);
                let out = if a_ty.is_float() {
                    self.smt.fcmp_bv(&va, &vb, fcmp_kind_code(kind))?
                } else {
                    self.smt.icmp_bv(&va, &vb, icmp_kind_code(kind, a_ty.is_signed()))?
                };
                self.node_bv.insert(nid, out);
            }
            Op::Select { cond, t_val, f_val } => {
                let (vc, vt, vf) = (self.bv_of(cond)?, self.bv_of(t_val)?, self.bv_of(f_val)?);
                let c = self.smt.nz_bool(&vc);
                let out = self.smt.ite_bv(&c, &vt, &vf);
                self.node_bv.insert(nid, out);
            }
            Op::Cast { val, to, signed } => {
                let va = self.bv_of(val)?;
                let src_ty = self.ty_of(val);
                let out = if to.is_float() && !src_ty.is_float() {
                    let mode = if signed || src_ty.is_signed() {
                        FCVT_I32_TO_F32
                    } else {
                        FCVT_U32_TO_F32
                    };
                    self.smt.fcvt_bv(&va, mode)?
                } else if !to.is_float() && src_ty.is_float() {
                    self.smt.fcvt_bv(&va, FCVT_F32_TO_I32)?
                } else {
                    va
                };
                self.node_bv.insert(nid, out);
            }
            Op::Theta { ref inputs, body, ref output_tys } => {
                let reg = self
                    .func
                    .regions
                    .get(body as usize)
                    .ok_or("missing Theta body region")?
                    .clone();
                let mut carry: Vec<Option<String>> = Vec::with_capacity(inputs.len());
                for (i, &inp) in inputs.iter().enumerate() {
                    let oty = output_tys.get(i).copied().unwrap_or_else(|| self.ty_of(inp));
                    carry.push(if oty.is_mem_token() || oty.is_ptr() {
                        None
                    } else {
                        Some(self.bv_of(inp)?)
                    });
                }
                let pred_nid = reg
                    .theta_continue_pred()
                    .ok_or("Theta missing continue pred")?;
                let back_edges = reg.theta_back_edge_results().to_vec();
                let saved_active = self.active.clone();
                let mut iter_active = self.active.clone();
                for _ in 0..self.unroll_bound {
                    let pre_mem = self.mem.clone();
                    let pre_tg_mem = self.tg_mem.clone();
                    self.active = "true".to_owned();
                    for (i, &arg_id) in reg.arguments.iter().enumerate() {
                        if let Some(ref v) = carry[i] {
                            self.node_bv.insert(arg_id, v.clone());
                        }
                    }
                    self.emit_region(body)?;
                    let body_mem = std::mem::replace(&mut self.mem, pre_mem);
                    for (bid, new_m) in body_mem {
                        let old_m = self.mem.get(&bid).cloned().unwrap_or_else(|| new_m.clone());
                        let merged = self.smt.ite_arr(&iter_active, &new_m, &old_m);
                        self.mem.insert(bid, merged);
                    }
                    let body_tg = std::mem::replace(&mut self.tg_mem, pre_tg_mem);
                    if body_tg != self.tg_mem {
                        self.tg_mem = self.smt.ite_arr(&iter_active, &body_tg, &self.tg_mem);
                    }
                    for (i, &be) in back_edges.iter().enumerate() {
                        if let Some(old_v) = carry[i].clone() {
                            let new_v = self.bv_of(be)?;
                            let merged = self.smt.ite_bv(&iter_active, &new_v, &old_v);
                            carry[i] = Some(merged);
                        }
                    }
                    let pred_bv = self.bv_of(pred_nid)?;
                    let pred_b = self.smt.nz_bool(&pred_bv);
                    iter_active = self.smt.and_bool(&iter_active, &pred_b);
                }
                self.loop_overflow = self.smt.or_bool(&self.loop_overflow, &iter_active);
                self.active = saved_active;
                for n in &self.func.nodes {
                    if let Op::Project { owner, index } = n.op
                        && owner == nid
                        && let Some(Some(v)) = carry.get(index)
                    {
                        self.node_bv.insert(n.id, v.clone());
                    }
                }
            }
            Op::Gamma { pred, ref inputs, ref branches, ref output_tys } => {
                if branches.len() != 2 {
                    return Err("RVSDG SMT2 Gamma supports 2 branches".into());
                }
                let pred_bv = self.bv_of(pred)?;
                let pred_b = self.smt.nz_bool(&pred_bv);
                let saved_active = self.active.clone();
                let act1 = self.smt.and_bool(&saved_active, &pred_b);
                let not_p = self.smt.not_bool(&pred_b);
                let act0 = self.smt.and_bool(&saved_active, &not_p);

                let b1 = self.func.regions[branches[1] as usize].clone();
                for (&inp, &arg_id) in inputs.iter().zip(b1.arguments.iter()) {
                    if let Some(v) = self.node_bv.get(&inp).cloned() {
                        self.node_bv.insert(arg_id, v);
                    }
                }
                self.active = act1.clone();
                self.emit_region(branches[1])?;
                let mut res1: Vec<Option<String>> = vec![None; output_tys.len()];
                for (i, &res_id) in b1.results.iter().enumerate() {
                    if let Some(&oty) = output_tys.get(i)
                        && !oty.is_mem_token()
                        && !oty.is_ptr()
                    {
                        res1[i] = Some(self.bv_of(res_id)?);
                    }
                }

                let b0 = self.func.regions[branches[0] as usize].clone();
                for (&inp, &arg_id) in inputs.iter().zip(b0.arguments.iter()) {
                    if let Some(v) = self.node_bv.get(&inp).cloned() {
                        self.node_bv.insert(arg_id, v);
                    }
                }
                self.active = act0;
                self.emit_region(branches[0])?;
                let mut res0: Vec<Option<String>> = vec![None; output_tys.len()];
                for (i, &res_id) in b0.results.iter().enumerate() {
                    if let Some(&oty) = output_tys.get(i)
                        && !oty.is_mem_token()
                        && !oty.is_ptr()
                    {
                        res0[i] = Some(self.bv_of(res_id)?);
                    }
                }

                self.active = saved_active;
                for n in &self.func.nodes {
                    if let Op::Project { owner, index } = n.op
                        && owner == nid
                        && let (Some(Some(v1)), Some(Some(v0))) =
                            (res1.get(index), res0.get(index))
                    {
                        let merged = self.smt.ite_bv(&pred_b, v1, v0);
                        self.node_bv.insert(n.id, merged);
                    }
                }
            }
            Op::HostEffect { op_tag, ref args, .. } => {
                let mut st = GpuSmtState {
                    smt: &mut *self.smt,
                    active: &self.active,
                    mem: &mut self.mem,
                    tg_mem: &mut self.tg_mem,
                    barrier_epoch: &mut self.barrier_epoch,
                    barrier_divergent: &mut self.barrier_divergent,
                };
                let nbv = &self.node_bv;
                let res = emit_gpu_host_effect_smt(self.func, &mut st, op_tag, args, |id| {
                    nbv.get(&id)
                        .cloned()
                        .ok_or_else(|| format!("RVSDG SMT2 missing bv for node {id}"))
                })?;
                if let Some(bv) = res {
                    self.node_bv.insert(nid, bv);
                }
            }
            Op::Project { .. } => {
                let ty = self.ty_of(nid);
                if !ty.is_mem_token() && !ty.is_ptr() && !self.node_bv.contains_key(&nid) {
                    return Err(format!("RVSDG SMT2 missing Project node {nid}"));
                }
            }
            ref other => {
                return Err(format!("unsupported RVSDG op in AGX grid Z3 TV: {other:?}"));
            }
        }
        Ok(())
    }
}
