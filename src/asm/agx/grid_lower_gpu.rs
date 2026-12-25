// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! AGX full-machine GPU helpers for `grid_lower`:
//! - Exact per-region liveness analysis and alias-safe GPR recycling pool (`0..30`, `r30`/`r31` scratch).
//! - Lowering of `GPU_TAG_*` (`0xA601..=0xA63B`) `Op::HostEffect` intrinsics to G14X bytes + MSL.
//! - Extended scalar RVSDG op lowering (`Abs`, `Min`, `Max`, `Bit*`, `Sh*`, `FCmp`, `Select`, `Cast`).
//! - Minimal-attribute Metal Shading Language (`MSL`) kernel signature assembly.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ir::host_effect::{
    GPU_TAG_ATOMIC_ADD_F32, GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_ATOMIC_MAX_U32,
    GPU_TAG_ATOMIC_MIN_U32, GPU_TAG_ATOMIC_SUB_U32, GPU_TAG_ATOMIC_XCHG_U32, GPU_TAG_FCOS32,
    GPU_TAG_FEXP32, GPU_TAG_FFLOOR32, GPU_TAG_FLDEXP32, GPU_TAG_FLOG32, GPU_TAG_FRSQRT32,
    GPU_TAG_FSIN32, GPU_TAG_SIMD_BALLOT, GPU_TAG_SIMD_BROADCAST, GPU_TAG_SIMD_MAX_F32,
    GPU_TAG_SIMD_MIN_F32, GPU_TAG_SIMD_PREFIX_SUM_U32, GPU_TAG_SIMD_SHUFFLE_DYN,
    GPU_TAG_SIMD_SHUFFLE_XOR, GPU_TAG_SIMD_SUM_F32,
    GPU_TAG_SIMD_SUM_U32, GPU_TAG_TG_ATOMIC_ADD_F32, GPU_TAG_TG_ATOMIC_ADD_U32,
    GPU_TAG_TG_ATOMIC_MAX_U32, GPU_TAG_TG_ATOMIC_MIN_U32, GPU_TAG_TG_BARRIER, GPU_TAG_TG_LOAD_F32,
    GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_F32, GPU_TAG_TG_STORE_U32,
};
use crate::ir::{BufAccess, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::grid_util::{cmp_to_agx_cond, cmp_to_agx_fcond, cmp_to_msl_op, msl_elem_ty};
use super::isa::{
    AGX_FMT_F32, AGX_FMT_U32, ATOMIC_ADD_F32, ATOMIC_ADD_U32, ATOMIC_MAX_U32, ATOMIC_MIN_U32,
    ATOMIC_SUB_U32, ATOMIC_XCHG_U32, BITCNT_BITNOT, BITCNT_LZCNT, BITCNT_POPCNT, BITCNT_TZCNT,
    BITOP_LUT_AND, BITOP_LUT_OR, BITOP_LUT_XOR, FCVT_F32_TO_I32, FCVT_FABS32, FCVT_FCOS32,
    FCVT_FEXP32, FCVT_FFLOOR32, FCVT_FLOG32, FCVT_FNEG32, FCVT_FRSQRT32, FCVT_FSIN32,
    FCVT_FSQRT32, FCVT_I32_TO_F32, FCVT_U32_TO_F32, ICMP_GTS, ICMP_GTU, ICMP_LTS, ICMP_LTU,
    SHIFT_MODE_REG_ASHR, SHIFT_MODE_REG_LEFT, SHIFT_MODE_REG_LSHR, SIMD_OP_BALLOT,
    SIMD_OP_BROADCAST, SIMD_OP_MAX_F32, SIMD_OP_MIN_F32, SIMD_OP_PREFIX_SUM_U32,
    SIMD_OP_SHUFFLE_DYN, SIMD_OP_SHUFFLE_XOR, SIMD_OP_SUM_F32, SIMD_OP_SUM_U32,
    UNIFORM_MODE_CONST_I32, encode_agx_atomic, encode_agx_bitcnt, encode_agx_bitop,
    encode_agx_fcmp, encode_agx_fcvt, encode_agx_ffma32, encode_agx_fldexp32, encode_agx_fmax32,
    encode_agx_fmin32,
    encode_agx_icmp, encode_agx_ishl, encode_agx_isub, encode_agx_mov, encode_agx_select,
    encode_agx_simd_op, encode_agx_st_uniform, encode_agx_tg_barrier, encode_agx_tg_load,
    encode_agx_tg_store,
};

pub(super) const AGX_ALLOC_GPRS: usize = 30;

#[derive(Clone, Debug, Default)]
pub(super) struct RegionLiveness {
    pub(super) last_use_pos: BTreeMap<NodeId, usize>,
    pub(super) pinned: BTreeSet<NodeId>,
    pub(super) owned: BTreeSet<NodeId>,
    /// Outer-region nodes captured by each child `Theta`/`Gamma` node in this region.
    pub(super) node_captures: BTreeMap<NodeId, Vec<NodeId>>,
}

fn collect_region_refs(func: &Function, rid: RegionId, out: &mut BTreeSet<NodeId>) {
    let Some(reg) = func.regions.get(rid as usize) else {
        return;
    };
    let mut ops = Vec::with_capacity(8);
    for &nid in &reg.nodes {
        let Some(node) = func.nodes.get(nid as usize) else {
            continue;
        };
        ops.clear();
        node.op.operands(&mut ops);
        out.extend(ops.iter().copied());
        match &node.op {
            Op::Theta { body, .. } => collect_region_refs(func, *body, out),
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    collect_region_refs(func, br, out);
                }
            }
            _ => {}
        }
    }
    for &res in &reg.results {
        out.insert(res);
    }
}

fn bump_last_use(map: &mut BTreeMap<NodeId, usize>, owned: &BTreeSet<NodeId>, nid: NodeId, pos: usize) {
    if owned.contains(&nid) {
        map.entry(nid).and_modify(|p| *p = (*p).max(pos)).or_insert(pos);
    }
}

pub(super) fn compute_all_liveness(func: &Function) -> Vec<RegionLiveness> {
    let mut out = Vec::with_capacity(func.regions.len());
    let mut ops = Vec::with_capacity(8);
    for reg in &func.regions {
        let mut owned: BTreeSet<NodeId> = reg.arguments.iter().copied().collect();
        owned.extend(reg.nodes.iter().copied());
        let mut pinned: BTreeSet<NodeId> = reg.results.iter().copied().filter(|n| owned.contains(n)).collect();
        if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
            pinned.extend(reg.arguments.iter().copied());
        }
        let mut last_use_pos = BTreeMap::new();
        let mut node_captures: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        let mut child_refs = BTreeSet::new();
        for (pos, &nid) in reg.nodes.iter().enumerate() {
            let Some(node) = func.nodes.get(nid as usize) else {
                continue;
            };
            ops.clear();
            node.op.operands(&mut ops);
            for &op_nid in &ops {
                bump_last_use(&mut last_use_pos, &owned, op_nid, pos);
            }
            match &node.op {
                Op::Theta { body, .. } => {
                    child_refs.clear();
                    collect_region_refs(func, *body, &mut child_refs);
                    let mut caps = Vec::new();
                    for &r in &child_refs {
                        if owned.contains(&r) {
                            bump_last_use(&mut last_use_pos, &owned, r, pos);
                            caps.push(r);
                        }
                    }
                    if !caps.is_empty() {
                        node_captures.insert(nid, caps);
                    }
                }
                Op::Gamma { branches, .. } => {
                    child_refs.clear();
                    for &br in branches {
                        collect_region_refs(func, br, &mut child_refs);
                    }
                    let mut caps = Vec::new();
                    for &r in &child_refs {
                        if owned.contains(&r) {
                            bump_last_use(&mut last_use_pos, &owned, r, pos);
                            caps.push(r);
                        }
                    }
                    if !caps.is_empty() {
                        node_captures.insert(nid, caps);
                    }
                }
                _ => {}
            }
        }
        out.push(RegionLiveness { last_use_pos, pinned, owned, node_captures });
    }
    out
}

/// Alias-safe GPR allocator with exact last-use recycling over `r0..r29` (`r30`/`r31` reserved).
pub(super) struct RegPool {
    next_reg: u8,
    peak_live_gprs: u8,
    free_regs: Vec<u8>,
    refcount: [usize; AGX_ALLOC_GPRS],
    pub(super) node_reg: BTreeMap<NodeId, u8>,
    released: BTreeSet<NodeId>,
}

impl RegPool {
    pub(super) fn new() -> Self {
        Self {
            next_reg: 0,
            peak_live_gprs: 0,
            free_regs: Vec::with_capacity(AGX_ALLOC_GPRS),
            refcount: [0usize; AGX_ALLOC_GPRS],
            node_reg: BTreeMap::new(),
            released: BTreeSet::new(),
        }
    }

    pub(super) fn peak_live_gprs(&self) -> u8 {
        self.peak_live_gprs
    }

    pub(super) fn alloc_fresh(&mut self) -> Result<u8, String> {
        let r = if !self.free_regs.is_empty() {
            let mut best = 0usize;
            for (idx, &cand) in self.free_regs.iter().enumerate().skip(1) {
                if cand < self.free_regs[best] {
                    best = idx;
                }
            }
            self.free_regs.swap_remove(best)
        } else {
            if usize::from(self.next_reg) >= AGX_ALLOC_GPRS {
                return Err("AGX grid register pressure exceeded 30 live GPRs (r30/r31 reserved)".into());
            }
            let r = self.next_reg;
            self.next_reg += 1;
            r
        };
        self.peak_live_gprs = self.peak_live_gprs.max(r + 1);
        Ok(r)
    }

    pub(super) fn hold_reg(&mut self, reg: u8) {
        self.refcount[usize::from(reg)] += 1;
    }

    pub(super) fn release_hold(&mut self, reg: u8) {
        let idx = usize::from(reg);
        if self.refcount[idx] > 0 {
            self.refcount[idx] -= 1;
            if self.refcount[idx] == 0 {
                self.free_regs.push(reg);
            }
        }
    }

    pub(super) fn bind_node(&mut self, nid: NodeId, reg: u8) {
        match self.node_reg.insert(nid, reg) {
            Some(prev) if prev != reg && !self.released.contains(&nid) => {
                self.release_hold(prev);
                self.hold_reg(reg);
            }
            None if !self.released.contains(&nid) => self.hold_reg(reg),
            _ => {}
        }
    }

    pub(super) fn reg_of(&self, nid: NodeId) -> Result<u8, String> {
        self.node_reg
            .get(&nid)
            .copied()
            .ok_or_else(|| format!("AGX grid lowering missing register for node {nid}"))
    }

    pub(super) fn release_node(&mut self, nid: NodeId) {
        if let Some(&reg) = self.node_reg.get(&nid)
            && self.released.insert(nid)
        {
            self.release_hold(reg);
        }
    }

    pub(super) fn release_dead_at(&mut self, liv: &RegionLiveness, cur_pos: usize, candidates: &[NodeId]) {
        for &nid in candidates {
            if liv.owned.contains(&nid)
                && !liv.pinned.contains(&nid)
                && liv.last_use_pos.get(&nid).copied().unwrap_or(0) <= cur_pos
            {
                self.release_node(nid);
            }
        }
    }

    pub(super) fn release_region_end(&mut self, liv: &RegionLiveness) {
        for &nid in &liv.owned {
            self.release_node(nid);
        }
    }
}

pub(super) struct GpuEffectSink<'a> {
    pub(super) code: &'a mut Vec<u8>,
    pub(super) insns: &'a mut usize,
    pub(super) regs: &'a mut RegPool,
    pub(super) node_ty: &'a BTreeMap<NodeId, ElemTy>,
    pub(super) node_var: &'a mut BTreeMap<NodeId, String>,
    pub(super) msl_body: &'a mut String,
    pub(super) uses_tg_mem: &'a mut bool,
    pub(super) uses_simd: &'a mut bool,
    pub(super) uses_atomics: &'a mut bool,
}

impl<'a> GpuEffectSink<'a> {
    fn push_insn(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
        *self.insns += 1;
    }

    fn indent(out: &mut String, depth: usize) {
        for _ in 0..depth {
            out.push_str("    ");
        }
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
}

fn const_int_arg(func: &Function, nid: NodeId) -> Option<i64> {
    match func.nodes.get(nid as usize)?.op {
        Op::ConstInt(v) => Some(v),
        _ => None,
    }
}

/// Lower extended scalar RVSDG ops (`Bit*`, `Abs`, `Min`, `Max`, `Fma`, `FSqrt`, `Neg`,
/// `Sh*`, `Cmp`, `Select`, `Cast`). Returns `Ok(true)` if handled.
pub(super) fn try_emit_scalar_ext_op(
    sink: &mut GpuEffectSink<'_>,
    nid: NodeId,
    ty: ElemTy,
    op: &Op,
    depth: usize,
) -> Result<bool, String> {
    let vname = format!("v{nid}");
    let mty = msl_elem_ty(ty);
    match *op {
        Op::BitNot(a) | Op::Popcnt(a) | Op::Tzcnt(a) | Op::Lzcnt(a) => {
            let (ra, dst) = (sink.regs.reg_of(a)?, sink.regs.alloc_fresh()?);
            let (mode, mfn) = match *op {
                Op::Popcnt(_) => (BITCNT_POPCNT, "popcount"),
                Op::Tzcnt(_) => (BITCNT_TZCNT, "ctz"),
                Op::Lzcnt(_) => (BITCNT_LZCNT, "clz"),
                _ => (BITCNT_BITNOT, "~"),
            };
            sink.push_insn(&encode_agx_bitcnt(dst, ra, mode)?);
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(a)?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            if mfn == "~" {
                let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty})(~(uint)({va}));");
            } else {
                let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty}){mfn}((uint)({va}));");
            }
            sink.node_var.insert(nid, vname);
        }
        Op::Abs(a) => {
            let (ra, dst) = (sink.regs.reg_of(a)?, sink.regs.alloc_fresh()?);
            if ty.is_float() {
                sink.push_insn(&encode_agx_fcvt(dst, ra, FCVT_FABS32)?);
            } else {
                sink.push_insn(&encode_agx_st_uniform(30, 0, UNIFORM_MODE_CONST_I32, 0)?);
                sink.push_insn(&encode_agx_isub(31, 30, ra)?);
                sink.push_insn(&encode_agx_icmp(30, ra, 30, ICMP_LTS)?);
                sink.push_insn(&encode_agx_select(dst, 30, 31, ra)?);
            }
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(a)?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = abs(({mty})({va}));");
            sink.node_var.insert(nid, vname);
        }
        Op::Min(a, b) | Op::Max(a, b) => {
            let (ra, rb, dst) = (sink.regs.reg_of(a)?, sink.regs.reg_of(b)?, sink.regs.alloc_fresh()?);
            let is_min = matches!(*op, Op::Min(_, _));
            if ty.is_float() {
                let insn = if is_min { encode_agx_fmin32(dst, ra, rb)? } else { encode_agx_fmax32(dst, ra, rb)? };
                sink.push_insn(&insn);
            } else {
                let cond = match (is_min, ty.is_signed()) {
                    (true, true) => ICMP_LTS,
                    (true, false) => ICMP_LTU,
                    (false, true) => ICMP_GTS,
                    (false, false) => ICMP_GTU,
                };
                sink.push_insn(&encode_agx_icmp(30, ra, rb, cond)?);
                sink.push_insn(&encode_agx_select(dst, 30, ra, rb)?);
            }
            sink.regs.bind_node(nid, dst);
            let (va, vb) = (sink.var_of(a)?.to_owned(), sink.var_of(b)?.to_owned());
            let mfn = if is_min { "min" } else { "max" };
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = {mfn}(({mty})({va}), ({mty})({vb}));");
            sink.node_var.insert(nid, vname);
        }
        Op::Fma(a, b, c) => {
            let (ra, rb, rc, dst) = (sink.regs.reg_of(a)?, sink.regs.reg_of(b)?, sink.regs.reg_of(c)?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_ffma32(dst, ra, rb, rc)?);
            sink.regs.bind_node(nid, dst);
            let (va, vb, vc) = (sink.var_of(a)?.to_owned(), sink.var_of(b)?.to_owned(), sink.var_of(c)?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "float {vname} = fma({va}, {vb}, {vc});");
            sink.node_var.insert(nid, vname);
        }
        Op::FSqrt(a) => {
            let (ra, dst) = (sink.regs.reg_of(a)?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_fcvt(dst, ra, FCVT_FSQRT32)?);
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(a)?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "float {vname} = sqrt((float)({va}));");
            sink.node_var.insert(nid, vname);
        }
        Op::Neg(a) => {
            let (ra, dst) = (sink.regs.reg_of(a)?, sink.regs.alloc_fresh()?);
            if ty.is_float() {
                sink.push_insn(&encode_agx_fcvt(dst, ra, FCVT_FNEG32)?);
            } else {
                sink.push_insn(&encode_agx_st_uniform(30, 0, UNIFORM_MODE_CONST_I32, 0)?);
                sink.push_insn(&encode_agx_isub(dst, 30, ra)?);
            }
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(a)?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = -({mty})({va});");
            sink.node_var.insert(nid, vname);
        }
        Op::BitAnd(a, b) | Op::BitOr(a, b) | Op::BitXor(a, b) => {
            let (ra, rb, dst) = (sink.regs.reg_of(a)?, sink.regs.reg_of(b)?, sink.regs.alloc_fresh()?);
            let (lut, mop) = match *op {
                Op::BitAnd(_, _) => (BITOP_LUT_AND, "&"),
                Op::BitOr(_, _) => (BITOP_LUT_OR, "|"),
                _ => (BITOP_LUT_XOR, "^"),
            };
            sink.push_insn(&encode_agx_bitop(dst, ra, rb, lut)?);
            sink.regs.bind_node(nid, dst);
            let (va, vb) = (sink.var_of(a)?.to_owned(), sink.var_of(b)?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty})((uint)({va}) {mop} (uint)({vb}));");
            sink.node_var.insert(nid, vname);
        }
        Op::Shl(a, b) | Op::Ushr(a, b) | Op::Shr(a, b) => {
            let (ra, rb, dst) = (sink.regs.reg_of(a)?, sink.regs.reg_of(b)?, sink.regs.alloc_fresh()?);
            let (mode, mop) = match *op {
                Op::Shl(_, _) => (SHIFT_MODE_REG_LEFT, "<<"),
                Op::Ushr(_, _) => (SHIFT_MODE_REG_LSHR, ">>"),
                _ => (if ty.is_signed() { SHIFT_MODE_REG_ASHR } else { SHIFT_MODE_REG_LSHR }, ">>"),
            };
            sink.push_insn(&encode_agx_ishl(dst, ra, rb, mode, 0)?);
            sink.regs.bind_node(nid, dst);
            let (va, vb) = (sink.var_of(a)?.to_owned(), sink.var_of(b)?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty})(({mty})({va}) {mop} ((uint)({vb}) & 31u));");
            sink.node_var.insert(nid, vname);
        }
        Op::Cmp(kind, a, b) => {
            let (ra, rb, dst) = (sink.regs.reg_of(a)?, sink.regs.reg_of(b)?, sink.regs.alloc_fresh()?);
            let a_ty = sink.ty_of(a);
            if a_ty.is_float() {
                sink.push_insn(&encode_agx_fcmp(dst, ra, rb, cmp_to_agx_fcond(kind))?);
            } else {
                sink.push_insn(&encode_agx_icmp(dst, ra, rb, cmp_to_agx_cond(kind, a_ty.is_signed()))?);
            }
            sink.regs.bind_node(nid, dst);
            let (va, vb) = (sink.var_of(a)?.to_owned(), sink.var_of(b)?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "uint {vname} = (({va}) {} ({vb})) ? 1u : 0u;", cmp_to_msl_op(kind));
            sink.node_var.insert(nid, vname);
        }
        Op::Select { cond, t_val, f_val } => {
            let (rc, rt, rf, dst) = (sink.regs.reg_of(cond)?, sink.regs.reg_of(t_val)?, sink.regs.reg_of(f_val)?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_select(dst, rc, rt, rf)?);
            sink.regs.bind_node(nid, dst);
            let (vc, vt, vf) = (sink.var_of(cond)?.to_owned(), sink.var_of(t_val)?.to_owned(), sink.var_of(f_val)?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({vc} != 0u) ? ({vt}) : ({vf});");
            sink.node_var.insert(nid, vname);
        }
        Op::Cast { val, to, signed } => {
            let (ra, src_ty, dst) = (sink.regs.reg_of(val)?, sink.ty_of(val), sink.regs.alloc_fresh()?);
            if to.is_float() && !src_ty.is_float() {
                let mode = if signed || src_ty.is_signed() { FCVT_I32_TO_F32 } else { FCVT_U32_TO_F32 };
                sink.push_insn(&encode_agx_fcvt(dst, ra, mode)?);
            } else if !to.is_float() && src_ty.is_float() {
                sink.push_insn(&encode_agx_fcvt(dst, ra, FCVT_F32_TO_I32)?);
            } else {
                sink.push_insn(&encode_agx_mov(dst, ra)?);
            }
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(val)?.to_owned();
            let to_m = msl_elem_ty(to);
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{to_m} {vname} = ({to_m})({va});");
            sink.node_var.insert(nid, vname);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Lower one canonical `GPU_TAG_*` (`0xA601..=0xA63B`) `Op::HostEffect` into G14X bytes + MSL.
pub(super) fn emit_gpu_host_effect(
    func: &Function,
    sink: &mut GpuEffectSink<'_>,
    nid: NodeId,
    ty: ElemTy,
    op_tag: u16,
    args: &[NodeId],
    depth: usize,
) -> Result<(), String> {
    let vname = format!("v{nid}");
    let mty = msl_elem_ty(ty);
    let chk = |n: usize| -> Result<(), String> {
        if args.len() != n {
            return Err(format!("AGX GPU tag 0x{op_tag:04x} expects {n} arg(s), got {}", args.len()));
        }
        Ok(())
    };
    match op_tag {
        GPU_TAG_FRSQRT32 | GPU_TAG_FEXP32 | GPU_TAG_FLOG32 | GPU_TAG_FSIN32 | GPU_TAG_FCOS32 | GPU_TAG_FFLOOR32 => {
            chk(1)?;
            let (mode, mfn) = match op_tag {
                GPU_TAG_FRSQRT32 => (FCVT_FRSQRT32, "rsqrt"),
                GPU_TAG_FEXP32 => (FCVT_FEXP32, "exp"),
                GPU_TAG_FLOG32 => (FCVT_FLOG32, "log"),
                GPU_TAG_FSIN32 => (FCVT_FSIN32, "sin"),
                GPU_TAG_FFLOOR32 => (FCVT_FFLOOR32, "floor"),
                _ => (FCVT_FCOS32, "cos"),
            };
            let (ra, dst) = (sink.regs.reg_of(args[0])?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_fcvt(dst, ra, mode)?);
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(args[0])?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "float {vname} = {mfn}((float)({va}));");
            sink.node_var.insert(nid, vname);
        }
        GPU_TAG_FLDEXP32 => {
            chk(2)?;
            let (rx, re, dst) = (sink.regs.reg_of(args[0])?, sink.regs.reg_of(args[1])?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_fldexp32(dst, rx, re)?);
            sink.regs.bind_node(nid, dst);
            let (vx, ve) = (sink.var_of(args[0])?.to_owned(), sink.var_of(args[1])?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "float {vname} = ldexp((float)({vx}), (int)({ve}));");
            sink.node_var.insert(nid, vname);
        }
        GPU_TAG_SIMD_SUM_U32 | GPU_TAG_SIMD_SUM_F32 | GPU_TAG_SIMD_MAX_F32 | GPU_TAG_SIMD_MIN_F32 | GPU_TAG_SIMD_PREFIX_SUM_U32 | GPU_TAG_SIMD_BALLOT => {
            chk(1)?;
            *sink.uses_simd = true;
            let (sop, pat) = match op_tag {
                GPU_TAG_SIMD_SUM_U32 => (SIMD_OP_SUM_U32, "simd_sum((uint)({v}))"),
                GPU_TAG_SIMD_SUM_F32 => (SIMD_OP_SUM_F32, "simd_sum((float)({v}))"),
                GPU_TAG_SIMD_MAX_F32 => (SIMD_OP_MAX_F32, "simd_max((float)({v}))"),
                GPU_TAG_SIMD_MIN_F32 => (SIMD_OP_MIN_F32, "simd_min((float)({v}))"),
                GPU_TAG_SIMD_PREFIX_SUM_U32 => (SIMD_OP_PREFIX_SUM_U32, "simd_prefix_exclusive_sum((uint)({v}))"),
                _ => (SIMD_OP_BALLOT, "(uint)(simd_vote::vote_t)simd_ballot(({v}) != 0u)"),
            };
            let (ra, dst) = (sink.regs.reg_of(args[0])?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_simd_op(dst, ra, 0, sop)?);
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(args[0])?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty})({});", pat.replace("{v}", &va));
            sink.node_var.insert(nid, vname);
        }
        GPU_TAG_SIMD_SHUFFLE_DYN => {
            chk(2)?;
            *sink.uses_simd = true;
            let (ra, rl, dst) = (sink.regs.reg_of(args[0])?, sink.regs.reg_of(args[1])?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_simd_op(dst, ra, rl, SIMD_OP_SHUFFLE_DYN)?);
            sink.regs.bind_node(nid, dst);
            let (va, vl) = (sink.var_of(args[0])?.to_owned(), sink.var_of(args[1])?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty})simd_shuffle({va}, ((uint)({vl})) & 31u);");
            sink.node_var.insert(nid, vname);
        }
        GPU_TAG_SIMD_BROADCAST | GPU_TAG_SIMD_SHUFFLE_XOR => {
            chk(2)?;
            *sink.uses_simd = true;
            let aux_i = const_int_arg(func, args[1]).ok_or_else(|| format!("AGX SIMD tag 0x{op_tag:04x} requires ConstInt lane/mask"))?;
            if !(0..32).contains(&aux_i) {
                return Err(format!("AGX SIMD tag 0x{op_tag:04x} lane/mask {aux_i} out of 0..32"));
            }
            let aux = aux_i as u8;
            let (sop, mfn) = if op_tag == GPU_TAG_SIMD_BROADCAST { (SIMD_OP_BROADCAST, "simd_broadcast") } else { (SIMD_OP_SHUFFLE_XOR, "simd_shuffle_xor") };
            let (ra, dst) = (sink.regs.reg_of(args[0])?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_simd_op(dst, ra, aux, sop)?);
            sink.regs.bind_node(nid, dst);
            let va = sink.var_of(args[0])?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty}){mfn}({va}, {aux}u);");
            sink.node_var.insert(nid, vname);
        }
        GPU_TAG_TG_BARRIER => {
            chk(0)?;
            sink.push_insn(&encode_agx_tg_barrier());
            GpuEffectSink::indent(sink.msl_body, depth);
            sink.msl_body.push_str("threadgroup_barrier(mem_flags::mem_threadgroup);\n");
        }
        GPU_TAG_TG_LOAD_U32 | GPU_TAG_TG_LOAD_F32 => {
            chk(1)?;
            *sink.uses_tg_mem = true;
            let (ir, dst) = (sink.regs.reg_of(args[0])?, sink.regs.alloc_fresh()?);
            let is_f = op_tag == GPU_TAG_TG_LOAD_F32;
            sink.push_insn(&encode_agx_tg_load(dst, ir, if is_f { AGX_FMT_F32 } else { AGX_FMT_U32 })?);
            sink.regs.bind_node(nid, dst);
            let iv = sink.var_of(args[0])?.to_owned();
            GpuEffectSink::indent(sink.msl_body, depth);
            if is_f {
                let _ = writeln!(sink.msl_body, "float {vname} = as_type<float>(_zero_tg[(uint)({iv})]);");
            } else {
                let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty})_zero_tg[(uint)({iv})];");
            }
            sink.node_var.insert(nid, vname);
        }
        GPU_TAG_TG_STORE_U32 | GPU_TAG_TG_STORE_F32 => {
            chk(2)?;
            *sink.uses_tg_mem = true;
            let (ir, vr) = (sink.regs.reg_of(args[0])?, sink.regs.reg_of(args[1])?);
            let is_f = op_tag == GPU_TAG_TG_STORE_F32;
            sink.push_insn(&encode_agx_tg_store(vr, ir, if is_f { AGX_FMT_F32 } else { AGX_FMT_U32 })?);
            let (iv, vv) = (sink.var_of(args[0])?.to_owned(), sink.var_of(args[1])?.to_owned());
            GpuEffectSink::indent(sink.msl_body, depth);
            if is_f {
                let _ = writeln!(sink.msl_body, "_zero_tg[(uint)({iv})] = as_type<uint>((float)({vv}));");
            } else {
                let _ = writeln!(sink.msl_body, "_zero_tg[(uint)({iv})] = (uint)({vv});");
            }
        }
        GPU_TAG_ATOMIC_ADD_U32 | GPU_TAG_ATOMIC_SUB_U32 | GPU_TAG_ATOMIC_MAX_U32 | GPU_TAG_ATOMIC_MIN_U32 | GPU_TAG_ATOMIC_XCHG_U32 | GPU_TAG_ATOMIC_ADD_F32 => {
            chk(3)?;
            *sink.uses_atomics = true;
            let buf_i = const_int_arg(func, args[0]).ok_or_else(|| format!("AGX atomic 0x{op_tag:04x} requires ConstInt buf_id"))?;
            if !(0..=127).contains(&buf_i) {
                return Err(format!("AGX atomic 0x{op_tag:04x} buf_id {buf_i} out of 0..=127"));
            }
            let buf_id = buf_i as u8;
            let decl = func.bufs.iter().find(|b| b.id == buf_id).ok_or_else(|| {
                format!("AGX atomic 0x{op_tag:04x} targets undeclared buffer {buf_id}")
            })?;
            if decl.access != BufAccess::MutNoAlias {
                return Err(format!(
                    "AGX atomic 0x{op_tag:04x} requires BufAccess::MutNoAlias on buf {buf_id}"
                ));
            }
            let (aop, mfn, is_f) = match op_tag {
                GPU_TAG_ATOMIC_ADD_U32 => (ATOMIC_ADD_U32, "atomic_fetch_add_explicit", false),
                GPU_TAG_ATOMIC_SUB_U32 => (ATOMIC_SUB_U32, "atomic_fetch_sub_explicit", false),
                GPU_TAG_ATOMIC_MAX_U32 => (ATOMIC_MAX_U32, "atomic_fetch_max_explicit", false),
                GPU_TAG_ATOMIC_MIN_U32 => (ATOMIC_MIN_U32, "atomic_fetch_min_explicit", false),
                GPU_TAG_ATOMIC_XCHG_U32 => (ATOMIC_XCHG_U32, "atomic_exchange_explicit", false),
                _ => (ATOMIC_ADD_F32, "atomic_fetch_add_explicit", true),
            };
            let (ir, vr, dst) = (sink.regs.reg_of(args[1])?, sink.regs.reg_of(args[2])?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_atomic(dst, buf_id, ir, vr, aop, false)?);
            sink.regs.bind_node(nid, dst);
            let (iv, vv) = (sink.var_of(args[1])?.to_owned(), sink.var_of(args[2])?.to_owned());
            let (aty, vc) = if is_f { ("atomic_float", "float") } else { ("atomic_uint", "uint") };
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty}){mfn}((device {aty}*)&buf{buf_id}[(uint)({iv})], ({vc})({vv}), memory_order_relaxed);");
            sink.node_var.insert(nid, vname);
        }
        GPU_TAG_TG_ATOMIC_ADD_U32 | GPU_TAG_TG_ATOMIC_MAX_U32 | GPU_TAG_TG_ATOMIC_MIN_U32 | GPU_TAG_TG_ATOMIC_ADD_F32 => {
            chk(2)?;
            *sink.uses_tg_mem = true;
            *sink.uses_atomics = true;
            let (aop, mfn, is_f) = match op_tag {
                GPU_TAG_TG_ATOMIC_ADD_U32 => (ATOMIC_ADD_U32, "atomic_fetch_add_explicit", false),
                GPU_TAG_TG_ATOMIC_MAX_U32 => (ATOMIC_MAX_U32, "atomic_fetch_max_explicit", false),
                GPU_TAG_TG_ATOMIC_MIN_U32 => (ATOMIC_MIN_U32, "atomic_fetch_min_explicit", false),
                _ => (ATOMIC_ADD_F32, "atomic_fetch_add_explicit", true),
            };
            let (ir, vr, dst) = (sink.regs.reg_of(args[0])?, sink.regs.reg_of(args[1])?, sink.regs.alloc_fresh()?);
            sink.push_insn(&encode_agx_atomic(dst, 0, ir, vr, aop, true)?);
            sink.regs.bind_node(nid, dst);
            let (iv, vv) = (sink.var_of(args[0])?.to_owned(), sink.var_of(args[1])?.to_owned());
            let (aty, vc) = if is_f { ("atomic_float", "float") } else { ("atomic_uint", "uint") };
            GpuEffectSink::indent(sink.msl_body, depth);
            let _ = writeln!(sink.msl_body, "{mty} {vname} = ({mty}){mfn}((threadgroup {aty}*)&_zero_tg[(uint)({iv})], ({vc})({vv}), memory_order_relaxed);");
            sink.node_var.insert(nid, vname);
        }
        other => return Err(format!("unsupported HostEffect op_tag 0x{other:04x} for AGX grid lowering")),
    }
    Ok(())
}
