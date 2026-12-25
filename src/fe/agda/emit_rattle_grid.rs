// Copyright 2026 BlindLabs
//! Deterministic RVSDG -> `#![dialect(Rust)]` Rattle `.rt` emitter for parallel
//! GPU buffer/grid kernels, counted `Theta` loops, `Gamma` branches, `f32` math,
//! and `0xA600..0xA63F` Apple G14X AGX hardware intrinsics (`GPU_TAG_*`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x;
use crate::asm::agx::grid_verify::{AGX_GRID_DEFAULT_SEED, verify_agx_grid_execution_parity};
use crate::ir::host_effect as he;
use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionId, RvsdgModule};

use super::emit_rattle::{
    carrier_ty_name, cast_expr, format_const_int, int_ty_name, sanitize_ident, signed_twin,
    unsigned_twin, validate_sha256_tag,
};

/// Returns `true` when `func` requires the grid/loop/float/GPU-intrinsic path.
#[must_use]
pub fn is_grid_rvsdg_fn(func: &Function) -> bool {
    if !func.bufs.is_empty() || func.regions.len() > 1 {
        return true;
    }
    if func.nodes.iter().any(|n| {
        n.ty.is_float()
            || matches!(
                n.op,
                Op::Theta { .. }
                    | Op::Load { .. }
                    | Op::Store { .. }
                    | Op::FSqrt(_)
                    | Op::Fma(_, _, _)
                    | Op::HostEffect { .. }
                    | Op::Div(_, _)
                    | Op::Rem(_, _)
                    | Op::Abs(_)
                    | Op::Min(_, _)
                    | Op::Max(_, _)
            )
    }) {
        return true;
    }
    let ret64 = func.return_tys.len() == 1 && matches!(func.return_tys[0], ElemTy::I64 | ElemTy::U64);
    let par64 = func.params.iter().all(|p| p.buf.is_none() && matches!(p.ty, ElemTy::I64 | ElemTy::U64));
    !(ret64 && par64)
}

/// Returns `true` when `func` contains any `Op::HostEffect` node.
#[must_use]
pub fn has_host_effect(func: &Function) -> bool {
    func.nodes.iter().any(|n| matches!(n.op, Op::HostEffect { .. }))
}

fn fmt_float_lit(val_str: String, suffix: &str) -> String {
    if val_str.contains('.') {
        format!("{val_str}{suffix}")
    } else {
        format!("{val_str}.0{suffix}")
    }
}

fn format_f32_lit(bits: u32) -> Result<String, String> {
    let f = f32::from_bits(bits);
    if !f.is_finite() {
        return Err(format!("non-finite f32 literal 0x{bits:08x}"));
    }
    Ok(fmt_float_lit(format!("{f:?}"), "f32"))
}

fn format_f64_lit(bits: u64) -> Result<String, String> {
    let f = f64::from_bits(bits);
    if !f.is_finite() {
        return Err(format!("non-finite f64 literal 0x{bits:016x}"));
    }
    Ok(fmt_float_lit(format!("{f:?}"), "f64"))
}

fn is_erased(ty: ElemTy) -> bool {
    ty.is_mem_token() || ty.is_ptr()
}

const GPU_TAG_NAMES: &[(u16, &str)] = &[
    (he::GPU_TAG_FRSQRT32, "rsqrt"),
    (he::GPU_TAG_FEXP32, "exp"),
    (he::GPU_TAG_FLOG32, "log"),
    (he::GPU_TAG_FSIN32, "sin"),
    (he::GPU_TAG_FCOS32, "cos"),
    (he::GPU_TAG_SIMD_SUM_U32, "simd_sum_u32"),
    (he::GPU_TAG_SIMD_SUM_F32, "simd_sum_f32"),
    (he::GPU_TAG_SIMD_MAX_F32, "simd_max_f32"),
    (he::GPU_TAG_SIMD_MIN_F32, "simd_min_f32"),
    (he::GPU_TAG_SIMD_BROADCAST, "simd_broadcast"),
    (he::GPU_TAG_SIMD_SHUFFLE_XOR, "simd_shuffle_xor"),
    (he::GPU_TAG_SIMD_PREFIX_SUM_U32, "simd_prefix_sum_u32"),
    (he::GPU_TAG_SIMD_BALLOT, "simd_ballot"),
    (he::GPU_TAG_TG_BARRIER, "tg_barrier"),
    (he::GPU_TAG_TG_LOAD_U32, "tg_load_u32"),
    (he::GPU_TAG_TG_LOAD_F32, "tg_load_f32"),
    (he::GPU_TAG_TG_STORE_U32, "tg_store_u32"),
    (he::GPU_TAG_TG_STORE_F32, "tg_store_f32"),
    (he::GPU_TAG_ATOMIC_ADD_U32, "atomic_add_u32"),
    (he::GPU_TAG_ATOMIC_SUB_U32, "atomic_sub_u32"),
    (he::GPU_TAG_ATOMIC_MAX_U32, "atomic_max_u32"),
    (he::GPU_TAG_ATOMIC_MIN_U32, "atomic_min_u32"),
    (he::GPU_TAG_ATOMIC_XCHG_U32, "atomic_xchg_u32"),
    (he::GPU_TAG_ATOMIC_ADD_F32, "atomic_add_f32"),
    (he::GPU_TAG_TG_ATOMIC_ADD_U32, "tg_atomic_add_u32"),
    (he::GPU_TAG_TG_ATOMIC_MAX_U32, "tg_atomic_max_u32"),
    (he::GPU_TAG_TG_ATOMIC_MIN_U32, "tg_atomic_min_u32"),
    (he::GPU_TAG_TG_ATOMIC_ADD_F32, "tg_atomic_add_f32"),
];

fn gpu_tag_name(tag: u16) -> Result<&'static str, String> {
    GPU_TAG_NAMES
        .iter()
        .find(|(t, _)| *t == tag)
        .map(|(_, s)| *s)
        .ok_or_else(|| format!("unsupported HostEffect tag 0x{tag:04x}"))
}

fn node_uses(op: &Op, target: NodeId) -> bool {
    let mut ops = Vec::new();
    op.operands(&mut ops);
    ops.contains(&target)
}

fn f_err(e: std::fmt::Error) -> String {
    format!("fmt: {e}")
}

struct GridEmitter<'a> {
    func: &'a Function,
    buf_names: BTreeMap<u8, String>,
    bindings: BTreeMap<NodeId, (String, ElemTy)>,
    projs: BTreeMap<(NodeId, usize), (String, ElemTy)>,
    loop_seq: usize,
}

impl<'a> GridEmitter<'a> {
    fn is_dead_pure(&self, nid: NodeId) -> bool {
        // Check `is_dead_pure` safely: only skip `Cmp` when NOT referenced by ANY unfused Gamma/node/result.
        let used_op = self.func.nodes.iter().any(|u| {
            match &u.op {
                Op::Gamma { pred, branches, .. } if *pred == nid && branches.len() == 2 => {
                    let b0 = &self.func.regions[branches[0]];
                    let b1 = &self.func.regions[branches[1]];
                    let is_fused = b1.nodes.iter().filter(|&&n| matches!(self.func.nodes[n].op, Op::Theta { .. })).count() == 1
                        && !b0.nodes.iter().any(|&n| !matches!(self.func.nodes[n].op, Op::RegionArg { .. }))
                        && !b1.nodes.iter().any(|&n| !matches!(self.func.nodes[n].op, Op::RegionArg { .. } | Op::Theta { .. } | Op::Project { .. }));
                    !is_fused
                }
                other => node_uses(other, nid),
            }
        });
        let used_res = self.func.regions.iter().any(|r| r.results.contains(&nid));
        !used_op && !used_res
    }
    fn get(&self, nid: NodeId) -> Result<(&str, ElemTy), String> {
        self.bindings
            .get(&nid)
            .map(|(n, t)| (n.as_str(), *t))
            .ok_or_else(|| format!("unbound node v{nid} in Rattle grid emitter"))
    }

    fn coerce(&self, nid: NodeId, dst: ElemTy) -> Result<String, String> {
        let (nm, src) = self.get(nid)?;
        cast_expr(nm, src, dst, src.is_signed())
    }

    fn pred(&self, nid: NodeId) -> Result<String, String> {
        let (nm, ty) = self.get(nid)?;
        if ty == ElemTy::Bool {
            Ok(nm.to_owned())
        } else {
            let s = int_ty_name(ty)?;
            Ok(format!("(({nm} & 1{s}) != 0{s})"))
        }
    }

    fn buf(&self, id: u8) -> Result<(&str, ElemTy), String> {
        let nm = self.buf_names.get(&id).map(String::as_str).ok_or("unknown buf id")?;
        let ty = self.func.bufs.iter().find(|b| b.id == id).map(|b| b.elem_ty).unwrap_or(ElemTy::U32);
        Ok((nm, ty))
    }

    fn emit_cmp(&self, kind: CmpKind, a: NodeId, b: NodeId) -> Result<String, String> {
        let (na, ta) = self.get(a)?;
        let (nb, tb) = self.get(b)?;
        if ta == ElemTy::Bool && tb == ElemTy::Bool {
            let s = match kind {
                CmpKind::Eq => "==",
                CmpKind::Ne => "!=",
                other => return Err(format!("bad bool cmp {other:?}")),
            };
            return Ok(format!("({na} {s} {nb})"));
        }
        let sym = match kind {
            CmpKind::Eq => "==",
            CmpKind::Ne => "!=",
            CmpKind::Lt | CmpKind::Ult => "<",
            CmpKind::Le | CmpKind::Ule => "<=",
            CmpKind::Gt | CmpKind::Ugt => ">",
            CmpKind::Ge | CmpKind::Uge => ">=",
        };
        if ta.is_float() || tb.is_float() {
            let fty = if ta == ElemTy::F64 || tb == ElemTy::F64 { ElemTy::F64 } else { ElemTy::F32 };
            return Ok(format!("({} {sym} {})", cast_expr(na, ta, fty, ta.is_signed())?, cast_expr(nb, tb, fty, tb.is_signed())?));
        }
        let tgt = if ta.bits() >= tb.bits() { ta } else { tb };
        let signed = match kind {
            CmpKind::Eq | CmpKind::Ne => tgt.is_signed(),
            CmpKind::Lt | CmpKind::Le | CmpKind::Gt | CmpKind::Ge => true,
            _ => false,
        };
        let ct = if signed { signed_twin(tgt)? } else { unsigned_twin(tgt)? };
        let side = |nm: &str, t: ElemTy| -> Result<String, String> {
            if t.rust_name() == ct {
                Ok(nm.to_owned())
            } else {
                Ok(format!("({} as {ct})", cast_expr(nm, t, tgt, signed)?))
            }
        };
        Ok(format!("({} {sym} {})", side(na, ta)?, side(nb, tb)?))
    }

    fn emit_region(&mut self, rid: RegionId, args: &[Option<String>], ind: &str, out: &mut String) -> Result<Vec<(String, ElemTy)>, String> {
        let saved = self.bindings.clone();
        let live = self.emit_region_open(rid, args, ind, out)?;
        self.bindings = saved;
        Ok(live)
    }

    fn emit_region_open(&mut self, rid: RegionId, args: &[Option<String>], ind: &str, out: &mut String) -> Result<Vec<(String, ElemTy)>, String> {
        let region = self.func.regions.get(rid).ok_or("missing RVSDG region")?.clone();
        if region.arguments.len() != args.len() {
            return Err("grid region arg arity mismatch".into());
        }
        for (&aid, opt) in region.arguments.iter().zip(args.iter()) {
            let aty = self.func.nodes[aid].ty;
            if let Some(nm) = opt && !is_erased(aty) {
                let _ = carrier_ty_name(aty)?;
                self.bindings.insert(aid, (nm.clone(), aty));
            }
        }
        for &nid in &region.nodes {
            let node = self.func.nodes[nid].clone();
            let nty = node.ty;
            let vn = format!("v{nid}");
            match &node.op {
                Op::RegionArg { region: r, index } => {
                    if *r == rid && !is_erased(nty) && let Some(Some(nm)) = args.get(*index) {
                        self.bindings.insert(nid, (nm.clone(), nty));
                    }
                }
                Op::MemInit | Op::BufPtr(_) | Op::SafetyAssert { .. } | Op::CheckGen { .. } | Op::Init { .. } => {}
                Op::BoundsCheck { idx, .. } => {
                    let (inm, ity) = self.get(*idx)?;
                    self.bindings.insert(nid, (inm.to_owned(), ity));
                }
                Op::SliceLen(bid) => {
                    let only_bc = self.func.nodes.iter().all(|u| {
                        matches!(&u.op, Op::BoundsCheck { len, .. } if *len == nid)
                            || !node_uses(&u.op, nid)
                    });
                    if only_bc { continue; }
                    let (bn, _) = self.buf(*bid)?;
                    let ts = carrier_ty_name(nty)?;
                    let ex = if nty == ElemTy::U64 { format!("({bn}.len() as u64)") } else { format!("(({bn}.len() as u64) as {ts})") };
                    writeln!(out, "{ind}let {vn}: {ts} = {ex};").map_err(f_err)?;
                    self.bindings.insert(nid, (vn, nty));
                }
                Op::ConstInt(v) => {
                    let lit = if nty == ElemTy::F32 { format_f32_lit(*v as u32)? } else if nty == ElemTy::F64 { format_f64_lit(*v as u64)? } else { format_const_int(nty, *v)? };
                    self.bindings.insert(nid, (lit, nty));
                }
                Op::ConstF32(b) => {
                    self.bindings.insert(nid, (format_f32_lit(*b)?, nty));
                }
                Op::ConstF64(b) => {
                    self.bindings.insert(nid, (format_f64_lit(*b)?, nty));
                }
                Op::Cast { val, to, .. } if *to == ElemTy::U64 && self.func.nodes.iter().all(|u| matches!(&u.op, Op::BoundsCheck { idx, .. } if *idx == nid) || !node_uses(&u.op, nid)) => {
                    let (snm, sty) = self.get(*val)?;
                    self.bindings.insert(nid, (snm.to_owned(), sty));
                }
                Op::Cmp(..) if self.is_dead_pure(nid) => {}
                Op::Load { buf, idx, .. } => {
                    let (bn, bty) = self.buf(*buf)?;
                    let (inm, _) = self.get(*idx)?;
                    let ts = carrier_ty_name(nty)?;
                    let ex = cast_expr(&format!("{bn}[{inm} as usize]"), bty, nty, bty.is_signed())?;
                    writeln!(out, "{ind}let {vn}: {ts} = {ex};").map_err(f_err)?;
                    self.bindings.insert(nid, (vn, nty));
                }
                Op::Store { buf, idx, val, .. } => {
                    let (bn, bty) = self.buf(*buf)?;
                    let (inm, _) = self.get(*idx)?;
                    let ve = self.coerce(*val, bty)?;
                    writeln!(out, "{ind}{bn}[{inm} as usize] = {ve};").map_err(f_err)?;
                }
                Op::Project { owner, index } => {
                    if !is_erased(nty) {
                        let b = self.projs.get(&(*owner, *index)).cloned().ok_or_else(|| format!("unknown proj v{owner}[{index}]"))?;
                        self.bindings.insert(nid, b);
                    }
                }
                Op::Gamma { pred, inputs, branches, output_tys } => {
                    self.emit_gamma(nid, *pred, inputs, branches, output_tys, ind, out)?;
                }
                Op::Theta { inputs, body, output_tys } => {
                    self.emit_theta(nid, inputs, *body, output_tys, ind, out)?;
                }
                Op::HostEffect { op_tag, args, .. } => {
                    let cn = gpu_tag_name(*op_tag)?;
                    let astrs = self.format_gpu_effect_args(*op_tag, args)?;
                    if is_erased(nty) {
                        writeln!(out, "{ind}{cn}({});", astrs.join(", ")).map_err(f_err)?;
                    } else {
                        let ts = carrier_ty_name(nty)?;
                        writeln!(out, "{ind}let {vn}: {ts} = {cn}({});", astrs.join(", ")).map_err(f_err)?;
                        self.bindings.insert(nid, (vn, nty));
                    }
                }
                other => {
                    if is_erased(nty) {
                        return Err(format!("erased op in grid emitter: {other:?}"));
                    }
                    let ts = carrier_ty_name(nty)?;
                    let ex = self.emit_op(other, nty)?;
                    writeln!(out, "{ind}let {vn}: {ts} = {ex};").map_err(f_err)?;
                    self.bindings.insert(nid, (vn, nty));
                }
            }
        }
        let mut live = Vec::new();
        for &rnid in &region.results {
            if !is_erased(self.func.nodes[rnid].ty) {
                let (nm, ty) = self.get(rnid)?;
                live.push((nm.to_owned(), ty));
            }
        }
        Ok(live)
    }

    fn emit_gamma(&mut self, nid: NodeId, pred: NodeId, inputs: &[NodeId], branches: &[RegionId], output_tys: &[ElemTy], ind: &str, out: &mut String) -> Result<(), String> {
        if branches.len() != 2 {
            return Err(format!("grid Gamma v{nid} requires 2 branches"));
        }
        // Fuse canonical `Gamma(start < end, ..., [identity, Theta(i+1 < end)])` into one `while` loop
        // so strict Rattle re-parse never introduces a redundant double-Gamma (halves live GPR pressure!).
        if let Some(()) = self.try_emit_counted_while(nid, pred, inputs, branches, output_tys, ind, out)? {
            return Ok(());
        }
        let live_outs: Vec<(usize, ElemTy)> = output_tys.iter().enumerate().filter(|(_, t)| !is_erased(**t)).map(|(k, t)| (k, *t)).collect();
        let in_nms: Vec<Option<String>> = inputs
            .iter()
            .map(|&inp| if is_erased(self.func.nodes[inp].ty) { Ok(None) } else { self.get(inp).map(|(s, _)| Some(s.to_owned())) })
            .collect::<Result<Vec<_>, String>>()?;
        let pb = self.pred(pred)?;
        let inner = format!("{ind}    ");
        if live_outs.is_empty() {
            writeln!(out, "{ind}if {pb} {{").map_err(f_err)?;
            let _ = self.emit_region(branches[1], &in_nms, &inner, out)?;
            writeln!(out, "{ind}}} else {{").map_err(f_err)?;
            let _ = self.emit_region(branches[0], &in_nms, &inner, out)?;
            writeln!(out, "{ind}}}").map_err(f_err)?;
            return Ok(());
        }
        let tnames: Vec<&str> = live_outs.iter().map(|(_, t)| carrier_ty_name(*t)).collect::<Result<_, _>>()?;
        let onames: Vec<String> = (0..live_outs.len()).map(|k| if live_outs.len() == 1 { format!("v{nid}") } else { format!("gm{nid}_{k}") }).collect();
        let lhs = if live_outs.len() == 1 { format!("{}: {}", onames[0], tnames[0]) } else { format!("({}): ({})", onames.join(", "), tnames.join(", ")) };
        writeln!(out, "{ind}let {lhs} = if {pb} {{").map_err(f_err)?;
        let tl = self.emit_region(branches[1], &in_nms, &inner, out)?;
        write_tail(&inner, &tl, out)?;
        writeln!(out, "{ind}}} else {{").map_err(f_err)?;
        let fl = self.emit_region(branches[0], &in_nms, &inner, out)?;
        write_tail(&inner, &fl, out)?;
        writeln!(out, "{ind}}};").map_err(f_err)?;
        for (pos, &(orig, oty)) in live_outs.iter().enumerate() {
            self.projs.insert((nid, orig), (onames[pos].clone(), oty));
            if pos == 0 {
                self.bindings.insert(nid, (onames[pos].clone(), oty));
            }
        }
        Ok(())
    }

    fn format_gpu_effect_args(&self, tag: u16, args: &[NodeId]) -> Result<Vec<String>, String> {
        let mut out = Vec::with_capacity(args.len());
        match tag {
            he::GPU_TAG_FRSQRT32 | he::GPU_TAG_FEXP32 | he::GPU_TAG_FLOG32
            | he::GPU_TAG_FSIN32 | he::GPU_TAG_FCOS32
            | he::GPU_TAG_SIMD_SUM_F32 | he::GPU_TAG_SIMD_MAX_F32 | he::GPU_TAG_SIMD_MIN_F32 => {
                out.push(self.coerce(args[0], ElemTy::F32)?);
            }
            he::GPU_TAG_SIMD_SUM_U32 | he::GPU_TAG_SIMD_PREFIX_SUM_U32 | he::GPU_TAG_SIMD_BALLOT
            | he::GPU_TAG_TG_LOAD_U32 | he::GPU_TAG_TG_LOAD_F32 => {
                out.push(self.coerce(args[0], ElemTy::U32)?);
            }
            he::GPU_TAG_SIMD_BROADCAST | he::GPU_TAG_SIMD_SHUFFLE_XOR => {
                out.push(self.get(args[0])?.0.to_owned());
                let imm = match self.func.nodes[args[1]].op {
                    Op::ConstInt(v) if (0..32).contains(&v) => v,
                    _ => return Err("SIMD broadcast/shuffle lane must be ConstInt in 0..32".into()),
                };
                out.push(format!("{imm}u32"));
            }
            he::GPU_TAG_TG_BARRIER => {}
            he::GPU_TAG_TG_STORE_U32 | he::GPU_TAG_TG_ATOMIC_ADD_U32
            | he::GPU_TAG_TG_ATOMIC_MAX_U32 | he::GPU_TAG_TG_ATOMIC_MIN_U32 => {
                out.push(self.coerce(args[0], ElemTy::U32)?);
                out.push(self.coerce(args[1], ElemTy::U32)?);
            }
            he::GPU_TAG_TG_STORE_F32 | he::GPU_TAG_TG_ATOMIC_ADD_F32 => {
                out.push(self.coerce(args[0], ElemTy::U32)?);
                out.push(self.coerce(args[1], ElemTy::F32)?);
            }
            he::GPU_TAG_ATOMIC_ADD_U32 | he::GPU_TAG_ATOMIC_SUB_U32
            | he::GPU_TAG_ATOMIC_MAX_U32 | he::GPU_TAG_ATOMIC_MIN_U32
            | he::GPU_TAG_ATOMIC_XCHG_U32 | he::GPU_TAG_ATOMIC_ADD_F32 => {
                let Op::ConstInt(bid) = self.func.nodes[args[0]].op else {
                    return Err("DevAtomic arg[0] must be ConstInt(buf_id)".into());
                };
                out.push(self.buf(bid as u8)?.0.to_owned());
                out.push(self.coerce(args[1], ElemTy::U32)?);
                let val_ty = if tag == he::GPU_TAG_ATOMIC_ADD_F32 { ElemTy::F32 } else { ElemTy::U32 };
                out.push(self.coerce(args[2], val_ty)?);
            }
            _ => {
                for &a in args {
                    out.push(self.get(a)?.0.to_owned());
                }
            }
        }
        Ok(out)
    }

    fn try_emit_counted_while(&mut self, gid: NodeId, pred: NodeId, inputs: &[NodeId], branches: &[RegionId], output_tys: &[ElemTy], ind: &str, out: &mut String) -> Result<Option<()>, String> {
        let b0 = &self.func.regions[branches[0]];
        let b1 = &self.func.regions[branches[1]];
        if b1.nodes.iter().filter(|&&n| matches!(self.func.nodes[n].op, Op::Theta { .. })).count() != 1 {
            return Ok(None);
        }
        let Op::Cmp(kind @ (CmpKind::Lt | CmpKind::Ult), _, _) = self.func.nodes[pred].op else {
            return Ok(None);
        };
        let Some(&th_id) = b1.nodes.iter().find(|&&n| matches!(self.func.nodes[n].op, Op::Theta { .. })) else {
            return Ok(None);
        };
        let Op::Theta { inputs: ref t_in, body: tb_rid, output_tys: ref t_tys } = self.func.nodes[th_id].op.clone() else {
            return Ok(None);
        };
        if b0.nodes.iter().any(|&n| !matches!(self.func.nodes[n].op, Op::RegionArg { .. }))
            || b1.nodes.iter().any(|&n| !matches!(self.func.nodes[n].op, Op::RegionArg { .. } | Op::Theta { .. } | Op::Project { .. }))
        {
            return Ok(None);
        }
        if t_in.len() < 3 || inputs.len() != t_in.len() {
            return Ok(None);
        }
        let (acc_ty, cnt_ty) = (t_tys[0], t_tys[1]);
        if is_erased(acc_ty) || is_erased(cnt_ty) {
            return Ok(None);
        }
        let tb = self.func.regions[tb_rid].clone();
        let Some(p_nid) = tb.theta_continue_pred() else { return Ok(None); };
        if !matches!(self.func.nodes[p_nid].op, Op::Cmp(k, _, _) if k == kind) {
            return Ok(None);
        }
        let be = tb.theta_back_edge_results();
        let hi_inv = be.get(2).copied() == tb.arguments.get(2).copied();
        let lo_inv = be.get(1).copied() == tb.arguments.get(1).copied();
        if !hi_inv && !lo_inv {
            return Ok(None);
        }
        let inv_slot = if hi_inv { 2usize } else { 1usize };
        let seq = self.loop_seq;
        self.loop_seq += 1;
        let mut arg_nms: Vec<Option<String>> = Vec::with_capacity(t_in.len());
        let mut svars = Vec::new();
        for (idx, &inp) in inputs.iter().enumerate() {
            let oty = t_tys.get(idx).copied().unwrap_or(self.func.nodes[inp].ty);
            if is_erased(oty) {
                arg_nms.push(None);
                continue;
            }
            if idx == inv_slot {
                arg_nms.push(Some(self.get(inp)?.0.to_owned()));
                continue;
            }
            let sv = format!("lp{seq}_s{idx}");
            writeln!(out, "{ind}let mut {sv}: {} = {};", carrier_ty_name(oty)?, self.coerce(inp, oty)?).map_err(f_err)?;
            arg_nms.push(Some(sv.clone()));
            svars.push((idx, sv, oty));
        }
        let lo_var = arg_nms[1].as_deref().ok_or("missing loop lo")?;
        let hi_var = arg_nms[2].as_deref().ok_or("missing loop hi")?;
        writeln!(out, "{ind}while ({lo_var} < {hi_var}) {{").map_err(f_err)?;
        let inner = format!("{ind}    ");
        let saved = self.bindings.clone();
        let _ = self.emit_region_open(tb_rid, &arg_nms, &inner, out)?;
        let mut assigns = Vec::with_capacity(svars.len());
        for (idx, sv, oty) in &svars {
            let &bn = be.get(*idx).ok_or("loop back-edge out of bounds")?;
            let tv = format!("lp{seq}_n{idx}");
            writeln!(out, "{inner}let {tv}: {} = {};", carrier_ty_name(*oty)?, self.coerce(bn, *oty)?).map_err(f_err)?;
            assigns.push((sv.clone(), tv));
        }
        for (sv, tv) in assigns {
            writeln!(out, "{inner}{sv} = {tv};").map_err(f_err)?;
        }
        self.bindings = saved;
        writeln!(out, "{ind}}}").map_err(f_err)?;
        let out_name = svars[0].1.clone();
        for (k, &oty) in output_tys.iter().enumerate() {
            if !is_erased(oty) {
                self.projs.insert((gid, k), (out_name.clone(), oty));
                if k == 0 {
                    self.bindings.insert(gid, (out_name.clone(), oty));
                }
            }
        }
        Ok(Some(()))
    }

    fn emit_theta(&mut self, nid: NodeId, inputs: &[NodeId], body_rid: RegionId, output_tys: &[ElemTy], ind: &str, out: &mut String) -> Result<(), String> {
        let seq = self.loop_seq;
        self.loop_seq += 1;
        let cv = format!("th{seq}_go");
        let mut arg_nms: Vec<Option<String>> = Vec::with_capacity(inputs.len());
        let mut svars = Vec::new();
        for (idx, &inp) in inputs.iter().enumerate() {
            let oty = output_tys.get(idx).copied().unwrap_or(self.func.nodes[inp].ty);
            if is_erased(oty) {
                arg_nms.push(None);
                continue;
            }
            let sv = format!("th{seq}_s{idx}");
            writeln!(out, "{ind}let mut {sv}: {} = {};", carrier_ty_name(oty)?, self.coerce(inp, oty)?).map_err(f_err)?;
            arg_nms.push(Some(sv.clone()));
            svars.push((idx, sv, oty));
        }
        writeln!(out, "{ind}let mut {cv}: bool = true;").map_err(f_err)?;
        writeln!(out, "{ind}while {cv} {{").map_err(f_err)?;
        let inner = format!("{ind}    ");
        let body = self.func.regions[body_rid].clone();
        let pred_nid = body.theta_continue_pred().ok_or("Theta missing continue pred")?;
        let be = body.theta_back_edge_results();
        let saved = self.bindings.clone();
        let _ = self.emit_region_open(body_rid, &arg_nms, &inner, out)?;
        let mut assigns = Vec::with_capacity(svars.len());
        for (idx, sv, oty) in &svars {
            let &bn = be.get(*idx).ok_or("Theta back-edge out of bounds")?;
            let tv = format!("th{seq}_n{idx}");
            writeln!(out, "{inner}let {tv}: {} = {};", carrier_ty_name(*oty)?, self.coerce(bn, *oty)?).map_err(f_err)?;
            assigns.push((sv.clone(), tv));
        }
        writeln!(out, "{inner}{cv} = {};", self.pred(pred_nid)?).map_err(f_err)?;
        for (sv, tv) in assigns {
            writeln!(out, "{inner}{sv} = {tv};").map_err(f_err)?;
        }
        self.bindings = saved;
        writeln!(out, "{ind}}}").map_err(f_err)?;
        for (pos, (idx, sv, oty)) in svars.into_iter().enumerate() {
            self.projs.insert((nid, idx), (sv.clone(), oty));
            if pos == 0 {
                self.bindings.insert(nid, (sv, oty));
            }
        }
        Ok(())
    }

    fn emit_op(&self, op: &Op, ty: ElemTy) -> Result<String, String> {
        let bin = |a, b, sep: &str| -> Result<String, String> { Ok(format!("({} {sep} {})", self.coerce(a, ty)?, self.coerce(b, ty)?)) };
        let wbin = |a, b, m: &str| -> Result<String, String> { Ok(format!("{}.{m}({})", self.coerce(a, ty)?, self.coerce(b, ty)?)) };
        match *op {
            Op::ConstInt(v) => if ty == ElemTy::F32 { format_f32_lit(v as u32) } else if ty == ElemTy::F64 { format_f64_lit(v as u64) } else { format_const_int(ty, v) },
            Op::ConstF32(b) => format_f32_lit(b),
            Op::ConstF64(b) => format_f64_lit(b),
            Op::Add(a, b) if ty.is_float() => bin(a, b, "+"),
            Op::Sub(a, b) if ty.is_float() => bin(a, b, "-"),
            Op::Mul(a, b) if ty.is_float() => bin(a, b, "*"),
            Op::Div(a, b) if ty.is_float() => bin(a, b, "/"),
            Op::Neg(a) if ty.is_float() => Ok(format!("(-{})", self.coerce(a, ty)?)),
            Op::Abs(a) if ty.is_unsigned() => self.coerce(a, ty),
            Op::Abs(a) => Ok(format!("({}).abs()", self.coerce(a, ty)?)),
            Op::FSqrt(a) => Ok(format!("({}).sqrt()", self.coerce(a, ty)?)),
            Op::Fma(a, b, c) => Ok(format!("({}).mul_add({}, {})", self.coerce(a, ty)?, self.coerce(b, ty)?, self.coerce(c, ty)?)),
            Op::Min(a, b) => Ok(format!("({}).min({})", self.coerce(a, ty)?, self.coerce(b, ty)?)),
            Op::Max(a, b) => Ok(format!("({}).max({})", self.coerce(a, ty)?, self.coerce(b, ty)?)),
            Op::Add(a, b) => wbin(a, b, "wrapping_add"),
            Op::Sub(a, b) => wbin(a, b, "wrapping_sub"),
            Op::Mul(a, b) => wbin(a, b, "wrapping_mul"),
            Op::Div(a, b) => bin(a, b, "/"),
            Op::Rem(a, b) => bin(a, b, "%"),
            Op::Neg(a) => Ok(format!("{}.wrapping_neg()", self.coerce(a, ty)?)),
            Op::BitAnd(a, b) => bin(a, b, "&"),
            Op::BitOr(a, b) => bin(a, b, "|"),
            Op::BitXor(a, b) => bin(a, b, "^"),
            Op::BitNot(a) => Ok(format!("(!{})", self.coerce(a, ty)?)),
            Op::Shl(a, b) => {
                let s = int_ty_name(ty)?;
                Ok(format!("({} << ({} & {}{s}))", self.coerce(a, ty)?, self.coerce(b, ty)?, ty.bits().saturating_sub(1)))
            }
            Op::Ushr(a, b) => {
                let (s, m) = (int_ty_name(ty)?, ty.bits().saturating_sub(1));
                if ty.is_unsigned() {
                    Ok(format!("({} >> ({} & {m}{s}))", self.coerce(a, ty)?, self.coerce(b, ty)?))
                } else {
                    let u = unsigned_twin(ty)?;
                    Ok(format!("((({} as {u}) >> (({} as {u}) & {m}{u})) as {s})", self.coerce(a, ty)?, self.coerce(b, ty)?))
                }
            }
            Op::Shr(a, b) => {
                let (s, m) = (int_ty_name(ty)?, ty.bits().saturating_sub(1));
                if ty.is_signed() {
                    Ok(format!("({} >> ({} & {m}{s}))", self.coerce(a, ty)?, self.coerce(b, ty)?))
                } else {
                    let sg = signed_twin(ty)?;
                    Ok(format!("((({} as {sg}) >> (({} as {sg}) & {m}{sg})) as {s})", self.coerce(a, ty)?, self.coerce(b, ty)?))
                }
            }
            Op::Cmp(k, a, b) => self.emit_cmp(k, a, b),
            Op::Select { cond, t_val, f_val } => Ok(format!("if {} {{ {} }} else {{ {} }}", self.pred(cond)?, self.coerce(t_val, ty)?, self.coerce(f_val, ty)?)),
            Op::Cast { val, to, signed } => {
                let (nm, src) = self.get(val)?;
                cast_expr(nm, src, to, signed)
            }
            ref other => Err(format!("unsupported op in Rattle grid emitter: {other:?}")),
        }
    }
}

fn write_tail(ind: &str, live: &[(String, ElemTy)], out: &mut String) -> Result<(), String> {
    if live.len() == 1 {
        writeln!(out, "{ind}{}", live[0].0).map_err(f_err)
    } else {
        let items: Vec<&str> = live.iter().map(|(s, _)| s.as_str()).collect();
        writeln!(out, "{ind}({})", items.join(", ")).map_err(f_err)
    }
}

fn emit_fn_body(func: &Function, out: &mut String) -> Result<(), String> {
    let root = func.regions.get(func.root_region).ok_or("missing root region")?;
    let fn_name = sanitize_ident(&func.name, "agda_kernel", 0)?;
    let (mut decls, mut anms, mut bufs, mut used) = (Vec::new(), Vec::new(), BTreeMap::new(), Vec::new());
    for (i, p) in func.params.iter().enumerate() {
        let mut pn = sanitize_ident(&p.name, "arg", i)?;
        if used.contains(&pn) { pn = format!("{pn}_{i}"); }
        used.push(pn.clone());
        if let Some(bid) = p.buf {
            let b = func.bufs.iter().find(|d| d.id == bid).ok_or("missing BufDecl")?;
            let pfx = if matches!(b.access, BufAccess::MutNoAlias) { "&mut " } else { "&" };
            decls.push(format!("{pn}: {pfx}[{}]", carrier_ty_name(b.elem_ty)?));
            bufs.insert(bid, pn);
            anms.push(None);
        } else {
            decls.push(format!("{pn}: {}", carrier_ty_name(p.ty)?));
            anms.push(Some(pn));
        }
    }
    let rtys: Vec<ElemTy> = func.return_tys.iter().copied().filter(|t| !is_erased(*t)).collect();
    if rtys.is_empty() {
        writeln!(out, "pub fn {fn_name}({}) {{", decls.join(", ")).map_err(f_err)?;
    } else if rtys.len() == 1 {
        writeln!(out, "pub fn {fn_name}({}) -> {} {{", decls.join(", "), carrier_ty_name(rtys[0])?).map_err(f_err)?;
    } else {
        return Err("grid emitter supports 0 or 1 live returns".into());
    }
    let mut em = GridEmitter { func, buf_names: bufs, bindings: BTreeMap::new(), projs: BTreeMap::new(), loop_seq: 0 };
    let live = em.emit_region(root.id, &anms, "    ", out)?;
    if !rtys.is_empty() {
        let (nm, ty) = live.first().ok_or("missing return value")?;
        writeln!(out, "    {}", cast_expr(nm, *ty, rtys[0], ty.is_signed())?).map_err(f_err)?;
    }
    writeln!(out, "}}").map_err(f_err)
}

fn write_header(agda_sha: &str, agx_sha: &str, out: &mut String) -> Result<(), String> {
    validate_sha256_tag("agda_sha256", agda_sha)?;
    validate_sha256_tag("agx_sha256", agx_sha)?;
    writeln!(out, "#![dialect(Rust)]").map_err(f_err)?;
    writeln!(out, "// zero-provenance: agda_sha256={} agx_sha256={} z3_icf=true", agda_sha.to_ascii_lowercase(), agx_sha.to_ascii_lowercase()).map_err(f_err)
}

/// Emits locked `#![dialect(Rust)]` Rattle `.rt` source for one grid/loop/float/GPU kernel.
pub fn emit_grid_rattle_from_agda_rvsdg(func: &Function, agda_sha256: &str, agx_sha256: &str) -> Result<String, String> {
    let mut out = String::new();
    write_header(agda_sha256, agx_sha256, &mut out)?;
    writeln!(out, "// zero-agda-fn: {}", func.name).map_err(f_err)?;
    emit_fn_body(func, &mut out)?;
    if !out.is_ascii() { return Err("non-ASCII emitted grid Rattle source".into()); }
    Ok(out)
}

/// Emits locked Rattle `.rt` for ALL functions (scalar + grid) in one `RvsdgModule`.
pub fn emit_module_to_rattle(module: &RvsdgModule, agda_sha256: &str, agx_sha256: &str) -> Result<String, String> {
    let mut out = String::new();
    write_header(agda_sha256, agx_sha256, &mut out)?;
    for (idx, f) in module.functions.iter().enumerate() {
        if idx > 0 { writeln!(out).map_err(f_err)?; }
        writeln!(out, "// zero-agda-fn: {}", f.name).map_err(f_err)?;
        emit_fn_body(f, &mut out)?;
    }
    if !out.is_ascii() { return Err("non-ASCII emitted module Rattle source".into()); }
    Ok(out)
}

/// Emits grid Rattle `.rt`, strictly re-parses via `parse_rust_module` (zero bypass),
/// compiles both Path A (`func`) and Path B (`rt_fn`) to G14X AGX, and proves 64-lane
/// multi-TG `[2, 1, 1] x [32, 1, 1]` `AgxDevice::dispatch_binarch` parity (`Path A == Path B`).
pub fn emit_and_verify_grid_rattle_from_agda_rvsdg(func: &Function, agda_sha256: &str, agx_sha256: &str) -> Result<String, String> {
    let rt_src = emit_grid_rattle_from_agda_rvsdg(func, agda_sha256, agx_sha256)?;
    let parsed = crate::fe::parse_rust_module(&rt_src).map_err(|e| format!("emitted grid .rt re-parse: {e}"))?;
    let rt_fn = parsed.functions.first().ok_or("re-parsed grid .rt has no fn")?;
    if rt_fn.bufs.len() != func.bufs.len() {
        return Err("re-parsed grid .rt buf count mismatch".into());
    }
    let art_a = compile_grid_rvsdg_to_agx_g14x(func)?;
    let art_b = compile_grid_rvsdg_to_agx_g14x(rt_fn)?;
    verify_agx_grid_execution_parity(func, &art_a, AGX_GRID_DEFAULT_SEED)?;
    verify_agx_grid_execution_parity(rt_fn, &art_b, AGX_GRID_DEFAULT_SEED)?;
    // Direct Path A vs Path B 64-lane multi-TG dispatch check on identical SplitMix64 buffers.
    let uses_tg = func.nodes.iter().any(|n| matches!(n.op, Op::HostEffect { op_tag, .. } if (0xA620..=0xA624).contains(&op_tag) || (0xA638..=0xA63B).contains(&op_tag)));
    let tg_sram = if uses_tg { 4096usize } else { 0usize };
    let mut rng = AGX_GRID_DEFAULT_SEED;
    let (mut dev_a, mut dev_b) = (crate::asm::agx::device::AgxDevice::new(), crate::asm::agx::device::AgxDevice::new());
    for b in &func.bufs {
        let mut vals = vec![0u32; 64];
        for v in &mut vals {
            let r = crate::asm::agx::splitmix64_next(&mut rng);
            *v = if b.elem_ty.is_float() { (((r & 0xFF) as f32) * 0.0625 + 0.5).to_bits() } else { (r & 0x3FFF) as u32 };
        }
        let ab = crate::asm::agx::device_mem::AgxBuffer::from_u32(&vals);
        dev_a.bind_buffer(b.id, ab.clone());
        dev_b.bind_buffer(b.id, ab);
    }
    let uniforms = vec![64u32; art_a.uniform_params.len().max(art_b.uniform_params.len()).max(func.bufs.len())];
    dev_a.set_uniforms(&uniforms)?;
    dev_b.set_uniforms(&uniforms)?;
    let cfg = crate::asm::agx::device::AgxDispatchConfig::threadgroups([2, 1, 1], [32, 1, 1], tg_sram);
    dev_a.dispatch_binarch(&art_a.binarch_bytes, cfg)?;
    dev_b.dispatch_binarch(&art_b.binarch_bytes, cfg)?;
    for b in &func.bufs {
        if dev_a.buffer(b.id).map(|x| &x.bytes) != dev_b.buffer(b.id).map(|x| &x.bytes) {
            return Err(format!("Path A vs Path B 64-lane divergence on buf{} `{}`", b.id, b.name));
        }
    }
    Ok(rt_src)
}
