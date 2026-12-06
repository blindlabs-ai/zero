//! Online `ET_REL` `.text` `QF_BV` 1-to-W bisimulation support for compositional
//! `zero_opt::monoid_vec::VecAlgebraKind` plans (`FusedMapFold`, `PopcountBitmap`,
//! `ArgMax`, `PrefixScan`, `TwoAccFold`, and `LegacyMonoid`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::ir::{ElemTy, EquivWitness, Function, NodeId, Op, RegionId};
use crate::opt::monoid_vec::{AlgebraFoldOp, VecAlgebraKind, VecAlgebraPlan, monoid_kind_tag};

use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, bv_abs, bv_cmp_pred, bv_i64, bv_lzcnt64, bv_popcnt64, bv_smax,
    bv_smin, bv_tzcnt64, bv_u64, bvadd, bvand, bvashr, bveq, bvlshr, bvmul, bvne, bvneg, bvnot,
    bvor, bvsgt, bvshl, bvslt, bvsub, bvugt, bvult, bvxor, extract, sign_extend, smt_ite, smt_or,
    zero_extend,
};
use crate::tv::x86_decode::mem::concat_le_lanes;
use crate::tv::x86_decode::{RmOperand, X86AluOp, X86Op};

use super::mem_buf::{BisimState, PtrRegion, set_concrete_gpr};
use super::online_bridge::verify_popcnt_u64_two_query;
use super::online_elf::{OnlineElfBisimReport, mem_load_bytes_and_addr};
use super::online_mutate::{
    DecodedSpan, decode_block_spans, find_matching_block_slice, find_vec_block, phys_to_hw_gpr,
    slice_setup_bytes,
};
use super::step_smt::exec_step_bytes;

/// Formats a stable human-readable tag for any [`VecAlgebraKind`] variant.
#[must_use]
pub fn vec_algebra_kind_tag(kind: &VecAlgebraKind) -> String {
    match kind {
        VecAlgebraKind::LegacyMonoid(m) => monoid_kind_tag(*m),
        VecAlgebraKind::FusedMapFold {
            op,
            elem_bits,
            acc_bits,
            map_ops,
        } => format!("FusedMapFold({op:?},e{elem_bits}->a{acc_bits},m{map_ops})"),
        VecAlgebraKind::PopcountBitmap {
            elem_bits,
            acc_bits,
            slice_count,
        } => format!("PopcountBitmap(e{elem_bits}->a{acc_bits},s{slice_count})"),
        VecAlgebraKind::ArgMax {
            elem_bits,
            idx_bits,
            is_min,
            signed,
        } => format!("ArgMax(e{elem_bits},i{idx_bits},min={is_min},s={signed})"),
        VecAlgebraKind::PrefixScan {
            op,
            elem_bits,
            acc_bits,
            inclusive,
        } => format!("PrefixScan({op:?},e{elem_bits}->a{acc_bits},inc={inclusive})"),
        VecAlgebraKind::TwoAccFold {
            op1,
            op2,
            elem_bits,
            acc1_bits,
            acc2_bits,
            coupled_adler,
        } => format!(
            "TwoAccFold({op1:?},{op2:?},e{elem_bits}->a{acc1_bits}/{acc2_bits},adler={coupled_adler})"
        ),
    }
}

fn mem_store_base(op: X86Op) -> Option<u8> {
    match op {
        X86Op::VexStore {
            rm: RmOperand::Mem(addr),
            ..
        } => addr.base,
        _ => None,
    }
}

fn collect_written_gprs(spans: &[DecodedSpan]) -> Vec<u8> {
    let mut gprs = Vec::new();
    for s in spans {
        let reg = match s.op {
            X86Op::AluRmReg {
                op,
                rm: RmOperand::Reg(dst),
                ..
            } if !matches!(op, X86AluOp::Cmp) => Some(dst),
            X86Op::AluRegRm { op, reg, .. } if !matches!(op, X86AluOp::Cmp) => Some(reg),
            X86Op::Cmovcc { reg, .. } | X86Op::MovRegRm { reg, .. } => Some(reg),
            X86Op::VexMovXmmToGpr {
                rm: RmOperand::Reg(dst),
                ..
            }
            | X86Op::VexPextr {
                rm: RmOperand::Reg(dst),
                ..
            } => Some(dst),
            _ => None,
        };
        if let Some(r) = reg
            && !gprs.contains(&r)
        {
            gprs.push(r);
        }
    }
    gprs
}

fn discover_acc_gprs(
    func: &Function,
    plan: &VecAlgebraPlan,
    witness: &EquivWitness,
    tail_spans: &[DecodedSpan],
) -> Result<Vec<u8>, TvError> {
    let breg = &func.regions[plan.theta_body];
    let mut from_map = Vec::with_capacity(plan.acc_slots.len());
    for &slot in &plan.acc_slots {
        if let Some(&arg_id) = breg.arguments.get(slot)
            && let Some(&phys) = witness.reg_map.assignments.get(&arg_id)
            && let Some(hw) = phys_to_hw_gpr(phys)
        {
            from_map.push(hw);
        }
    }
    if from_map.len() == plan.acc_slots.len() && !from_map.is_empty() {
        return Ok(from_map);
    }
    let written = collect_written_gprs(tail_spans);
    if written.len() >= plan.acc_slots.len() {
        return Ok(written[written.len() - plan.acc_slots.len()..].to_vec());
    }
    Err(TvError::LoweringStructure(
        "cannot discover accumulator GPR(s) for VecAlgebra plan".to_owned(),
    ))
}

fn cast_bv_expr(val: &str, src_bits: u16, dst_bits: u16, dst_signed: bool) -> String {
    if dst_bits == src_bits {
        val.to_owned()
    } else if dst_bits < src_bits {
        extract(dst_bits - 1, 0, val)
    } else if dst_signed {
        sign_extend(dst_bits - src_bits, val)
    } else {
        zero_extend(dst_bits - src_bits, val)
    }
}

fn node_width(func: &Function, nid: NodeId) -> u16 {
    let ty = func.nodes[nid].ty;
    if ty == ElemTy::Bool {
        1
    } else {
        u16::from(ty.bits()).max(1)
    }
}

struct MapBvCtx<'a> {
    builder: &'a mut SmtBuilder,
    func: &'a Function,
    theta_body: RegionId,
    slice_elems: &'a HashMap<u8, Vec<String>>,
    elem_idx: usize,
    overrides: &'a HashMap<NodeId, String>,
    cache: &'a mut HashMap<NodeId, String>,
    tag: &'a str,
}

impl MapBvCtx<'_> {
    fn eval(&mut self, nid: NodeId) -> Result<String, TvError> {
        if let Some(v) = self.overrides.get(&nid).or_else(|| self.cache.get(&nid)) {
            return Ok(v.clone());
        }
        let node = &self.func.nodes[nid];
        let w = node_width(self.func, nid);
        if node.region != self.theta_body {
            let sym = self
                .builder
                .declare_bv(&format!("{}_ext_{nid}", self.tag), w);
            self.cache.insert(nid, sym.clone());
            return Ok(sym);
        }
        let expr = match &node.op {
            Op::ConstInt(c) => bv_i64(*c, w),
            Op::Load { buf, .. } => self
                .slice_elems
                .get(buf)
                .and_then(|v| v.get(self.elem_idx))
                .cloned()
                .ok_or_else(|| {
                    TvError::LoweringStructure(format!(
                        "missing symbolic load for buf {buf}[{}]",
                        self.elem_idx
                    ))
                })?,
            Op::Cast { val, to, .. } => {
                let (sw, sv) = (node_width(self.func, *val), self.eval(*val)?);
                let dw = if *to == ElemTy::Bool {
                    1
                } else {
                    u16::from(to.bits()).max(1)
                };
                cast_bv_expr(&sv, sw, dw, to.is_signed())
            }
            Op::BitNot(a) => bvnot(&self.eval(*a)?),
            Op::Neg(a) => bvneg(&self.eval(*a)?),
            Op::Abs(a) => bv_abs(&self.eval(*a)?, w),
            Op::Popcnt(a) | Op::Tzcnt(a) | Op::Lzcnt(a) => {
                let a64 = cast_bv_expr(&self.eval(*a)?, node_width(self.func, *a), 64, false);
                let r64 = match node.op {
                    Op::Popcnt(_) => bv_popcnt64(self.builder, &a64),
                    Op::Tzcnt(_) => bv_tzcnt64(self.builder, &a64),
                    _ => bv_lzcnt64(self.builder, &a64),
                };
                cast_bv_expr(&r64, 64, w, false)
            }
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::BitOr(a, b)
            | Op::BitAnd(a, b)
            | Op::BitXor(a, b)
            | Op::Min(a, b)
            | Op::Max(a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b) => {
                let (av, bv) = (self.eval(*a)?, self.eval(*b)?);
                match &node.op {
                    Op::Add(..) => bvadd(&av, &bv),
                    Op::Sub(..) => bvsub(&av, &bv),
                    Op::Mul(..) => bvmul(&av, &bv),
                    Op::BitOr(..) => bvor(&av, &bv),
                    Op::BitAnd(..) => bvand(&av, &bv),
                    Op::BitXor(..) => bvxor(&av, &bv),
                    Op::Min(..) => {
                        if node.ty.is_signed() {
                            bv_smin(&av, &bv)
                        } else {
                            bv_umin(&av, &bv)
                        }
                    }
                    Op::Max(..) => {
                        if node.ty.is_signed() {
                            bv_smax(&av, &bv)
                        } else {
                            bv_umax(&av, &bv)
                        }
                    }
                    Op::Shl(..) => bvshl(&av, &bv),
                    Op::Shr(..) => bvashr(&av, &bv),
                    _ => bvlshr(&av, &bv),
                }
            }
            Op::Cmp(ck, a, b) => {
                let (av, bv) = (self.eval(*a)?, self.eval(*b)?);
                smt_ite(&bv_cmp_pred(*ck, &av, &bv), "#b1", "#b0")
            }
            Op::Select { cond, t_val, f_val } => {
                let (cv, tv, fv) = (self.eval(*cond)?, self.eval(*t_val)?, self.eval(*f_val)?);
                smt_ite(&bveq(&cv, "#b1"), &tv, &fv)
            }
            other => {
                return Err(TvError::UnsupportedIr(format!(
                    "unsupported map DAG node {other:?} in VecAlgebra online bisim"
                )));
            }
        };
        let sym = self
            .builder
            .define_bv(&format!("{}_n{nid}", self.tag), w, &expr);
        self.cache.insert(nid, sym.clone());
        Ok(sym)
    }
}

fn eval_theta_map_bv(
    builder: &mut SmtBuilder,
    func: &Function,
    theta_body: RegionId,
    slice_elems: &HashMap<u8, Vec<String>>,
    elem_idx: usize,
    overrides: &HashMap<NodeId, String>,
    cache: &mut HashMap<NodeId, String>,
    nid: NodeId,
    tag: &str,
) -> Result<String, TvError> {
    MapBvCtx {
        builder,
        func,
        theta_body,
        slice_elems,
        elem_idx,
        overrides,
        cache,
        tag,
    }
    .eval(nid)
}

fn bv_umin(a: &str, b: &str) -> String {
    smt_ite(&bvult(a, b), a, b)
}

fn bv_umax(a: &str, b: &str) -> String {
    smt_ite(&bvugt(a, b), a, b)
}

fn fold_step_bv(
    builder: &mut SmtBuilder,
    op: AlgebraFoldOp,
    acc: &str,
    rhs: &str,
    acc_bits: u16,
    signed: bool,
    tag: &str,
) -> String {
    let acc_w = cast_bv_expr(acc, 64, acc_bits, false);
    let rhs_w = rhs;
    let next_w = match op {
        AlgebraFoldOp::Add => bvadd(&acc_w, rhs_w),
        AlgebraFoldOp::Mul => bvmul(&acc_w, rhs_w),
        AlgebraFoldOp::BitOr => bvor(&acc_w, rhs_w),
        AlgebraFoldOp::BitAnd => bvand(&acc_w, rhs_w),
        AlgebraFoldOp::BitXor => bvxor(&acc_w, rhs_w),
        AlgebraFoldOp::Min => {
            if signed {
                bv_smin(&acc_w, rhs_w)
            } else {
                bv_umin(&acc_w, rhs_w)
            }
        }
        AlgebraFoldOp::Max => {
            if signed {
                bv_smax(&acc_w, rhs_w)
            } else {
                bv_umax(&acc_w, rhs_w)
            }
        }
        AlgebraFoldOp::Popcnt => {
            let p64 = bv_popcnt64(builder, &cast_bv_expr(rhs_w, acc_bits, 64, false));
            bvadd(&acc_w, &cast_bv_expr(&p64, 64, acc_bits, false))
        }
    };
    let next64 = cast_bv_expr(&next_w, acc_bits, 64, false);
    builder.define_bv(tag, 64, &next64)
}

fn match_assoc_rhs(func: &Function, next_acc: NodeId, tb_acc: NodeId) -> Option<NodeId> {
    let (a, b) = match func.nodes[next_acc].op {
        Op::Add(a, b)
        | Op::Mul(a, b)
        | Op::BitOr(a, b)
        | Op::BitAnd(a, b)
        | Op::BitXor(a, b)
        | Op::Min(a, b)
        | Op::Max(a, b) => (a, b),
        _ => return None,
    };
    if a == tb_acc {
        Some(b)
    } else if b == tb_acc {
        Some(a)
    } else {
        None
    }
}

fn extract_argmax_cand(func: &Function, next_val: NodeId, tb_val: NodeId) -> Option<NodeId> {
    match &func.nodes[next_val].op {
        Op::Select { t_val, f_val, .. } => {
            if *f_val == tb_val {
                Some(*t_val)
            } else {
                Some(*f_val)
            }
        }
        Op::Project { owner, index } => {
            let Op::Gamma { branches, .. } = &func.nodes[*owner].op else {
                return None;
            };
            let r0 = *func.regions.get(*branches.first()?)?.results.get(*index)?;
            let r1 = *func.regions.get(*branches.get(1)?)?.results.get(*index)?;
            Some(if r0 == tb_val { r1 } else { r0 })
        }
        _ => None,
    }
}

fn compare_observed_acc(got64: &str, exp64: &str, acc_bits: u8) -> String {
    if acc_bits <= 32 {
        bvne(&extract(31, 0, got64), &extract(31, 0, exp64))
    } else {
        bvne(got64, exp64)
    }
}

fn kind_elem_bits(kind: &VecAlgebraKind) -> u8 {
    match kind {
        VecAlgebraKind::FusedMapFold { elem_bits, .. }
        | VecAlgebraKind::PopcountBitmap { elem_bits, .. }
        | VecAlgebraKind::ArgMax { elem_bits, .. }
        | VecAlgebraKind::PrefixScan { elem_bits, .. }
        | VecAlgebraKind::TwoAccFold { elem_bits, .. } => *elem_bits,
        VecAlgebraKind::LegacyMonoid(_) => 64,
    }
}

/// Verifies an extended `VecAlgebraKind` compiled `ET_REL` kernel in live Z3
/// `QF_BV` via 1-to-W step bisimulation. Returns `Err(TvError::UnsupportedIr)`
/// cleanly when the compiled witness has no AVX2 vector setup/body blocks.
pub(crate) fn verify_extended_vec_algebra_online(
    func: &Function,
    plan: &VecAlgebraPlan,
    text: &[u8],
    witness: &EquivWitness,
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<OnlineElfBisimReport, TvError> {
    let Ok((setup_idx, _, setup_bytes)) = slice_setup_bytes(text, &witness.blocks) else {
        return Err(TvError::UnsupportedIr(format!(
            "VecAlgebra {:?} compiled without AVX2 setup block",
            plan.kind
        )));
    };
    let Ok((vec_idx, vec_spans, vec_bytes)) = find_vec_block(text, &witness.blocks, setup_idx + 1)
    else {
        return Err(TvError::UnsupportedIr(format!(
            "VecAlgebra {:?} compiled without AVX2 vector loop body",
            plan.kind
        )));
    };

    let mut step_bytes = setup_bytes;
    step_bytes.extend_from_slice(&vec_bytes);
    let mut tail_spans = vec_spans.clone();

    let hred_opt = find_matching_block_slice(
        text,
        &witness.blocks,
        vec_idx + 1,
        |spans| {
            spans.iter().any(|s| {
                matches!(
                    s.op,
                    X86Op::VexPmovmskb { .. }
                        | X86Op::VexMovXmmToGpr { .. }
                        | X86Op::VexPextr { .. }
                )
            })
        },
        "no trailing reduce block",
    )
    .ok();
    if hred_opt
        .as_ref()
        .is_none_or(|(idx, _, _)| *idx > vec_idx + 1)
    {
        if let Some(merge_blk) = witness.blocks.get(vec_idx + 1) {
            let m_spans = decode_block_spans(text, merge_blk)?;
            for s in &m_spans {
                if matches!(s.op, X86Op::VexVecAlu { .. }) {
                    step_bytes.extend_from_slice(&text[s.off..s.off + s.len]);
                    tail_spans.push(*s);
                } else {
                    break;
                }
            }
        }
    }
    if let Some((_, hred_spans, hred_bytes)) = hred_opt {
        step_bytes.extend_from_slice(&hred_bytes);
        tail_spans.extend(hred_spans);
    }

    let in_slices: Vec<_> = plan.slice_args.iter().filter(|s| s.read_only).collect();
    let first_in = in_slices
        .first()
        .copied()
        .or_else(|| plan.slice_args.first())
        .ok_or_else(|| TvError::LoweringStructure("missing input slice arg".to_owned()))?;
    let in_phys = *witness
        .reg_map
        .buf_regs
        .get(&first_in.buf)
        .ok_or_else(|| TvError::LoweringStructure("missing primary in_buf reg".to_owned()))?;
    let in_hw = phys_to_hw_gpr(in_phys)
        .ok_or_else(|| TvError::LoweringStructure("in_buf not mapped to GPR".to_owned()))?;

    let mut total_in_bytes = 0usize;
    let mut r_i_hw = None;
    for s in &vec_spans {
        if let Some((addr, b)) = mem_load_bytes_and_addr(s.op)
            && addr.base == Some(in_hw)
        {
            total_in_bytes += b;
            if let Some((idx_r, _)) = addr.index {
                r_i_hw = Some(idx_r);
            }
        }
    }
    let r_i_hw = r_i_hw.ok_or_else(|| {
        TvError::LoweringStructure("missing SIB index in VecAlgebra vec_blk".to_owned())
    })?;

    let elem_bits = kind_elem_bits(&plan.kind);
    let elem_bytes = usize::from(elem_bits / 8).max(1);
    let chunk_elems = total_in_bytes / elem_bytes;
    if chunk_elems == 0 {
        return Err(TvError::LoweringStructure(
            "zero chunk elements decoded in VecAlgebra vec_blk".to_owned(),
        ));
    }

    let acc_gprs = discover_acc_gprs(func, plan, witness, &tail_spans)?;
    let mut builder = SmtBuilder::new();
    builder.enable_simd_bv_tactic();

    let mut slice_byte_vecs: Vec<(u8, u8, Vec<String>)> = Vec::with_capacity(in_slices.len());
    for (idx, sarg) in in_slices.iter().enumerate() {
        let phys = *witness
            .reg_map
            .buf_regs
            .get(&sarg.buf)
            .ok_or_else(|| TvError::LoweringStructure("missing slice buf reg".to_owned()))?;
        let hw = phys_to_hw_gpr(phys)
            .ok_or_else(|| TvError::LoweringStructure("slice buf not in GPR".to_owned()))?;
        let bytes: Vec<String> = (0..total_in_bytes)
            .map(|k| builder.declare_bv(&format!("s{idx}_b{k}"), 8))
            .collect();
        slice_byte_vecs.push((sarg.buf, hw, bytes));
    }

    let out_hw = if matches!(plan.kind, VecAlgebraKind::PrefixScan { .. }) {
        let out_arg = plan
            .slice_args
            .iter()
            .find(|s| !s.read_only)
            .ok_or_else(|| TvError::LoweringStructure("missing PrefixScan out_buf".to_owned()))?;
        let out_phys = *witness
            .reg_map
            .buf_regs
            .get(&out_arg.buf)
            .ok_or_else(|| TvError::LoweringStructure("missing out_buf reg".to_owned()))?;
        let ohw = phys_to_hw_gpr(out_phys)
            .ok_or_else(|| TvError::LoweringStructure("out_buf not in GPR".to_owned()))?;
        let _ = vec_spans
            .iter()
            .find_map(|s| mem_store_base(s.op))
            .filter(|&b| b == ohw);
        Some(ohw)
    } else {
        None
    };

    let out_bytes_len = match plan.kind {
        VecAlgebraKind::PrefixScan { acc_bits, .. } => {
            chunk_elems * usize::from(acc_bits / 8).max(1)
        }
        _ => 0,
    };

    let primary_bytes = slice_byte_vecs[0].2.clone();
    let mut state = BisimState::new(
        &mut builder,
        primary_bytes.clone(),
        out_bytes_len,
        Vec::new(),
    );
    state.ptrs[usize::from(in_hw)] = Some(PtrRegion::InBuf(0));
    if slice_byte_vecs.len() > 1 {
        state.extra_in_bytes = slice_byte_vecs[1..]
            .iter()
            .map(|(_, _, b)| b.clone())
            .collect();
        for (idx, (_, hw, _)) in slice_byte_vecs[1..].iter().enumerate() {
            state.ptrs[usize::from(*hw)] = Some(PtrRegion::ExtraInBuf(idx, 0));
        }
    }
    if let Some(ohw) = out_hw {
        state.ptrs[usize::from(ohw)] = Some(PtrRegion::OutBuf(0));
    }
    set_concrete_gpr(&mut builder, &mut state, r_i_hw, 0, "init_ri");

    let acc0_syms: Vec<String> = (0..acc_gprs.len())
        .map(|i| builder.declare_bv(&format!("va_acc{i}_0"), 64))
        .collect();
    for (&hw, sym) in acc_gprs.iter().zip(acc0_syms.iter()) {
        state.regs[usize::from(hw)] = sym.clone();
        state.ptrs[usize::from(hw)] = None;
    }

    let decoded_insns = exec_step_bytes(&mut builder, &mut state, &step_bytes)?;

    let mut slice_elems: HashMap<u8, Vec<String>> = HashMap::new();
    for (buf_id, _, bytes) in &slice_byte_vecs {
        let e_ty = func
            .bufs
            .get(usize::from(*buf_id))
            .map(|d| d.elem_ty)
            .unwrap_or(ElemTy::U8);
        let eb = usize::from(e_ty.bytes()).max(1);
        let elems: Vec<String> = (0..chunk_elems)
            .map(|k| {
                let raw = concat_le_lanes(&bytes[k * eb..(k + 1) * eb]);
                builder.define_bv(&format!("va_b{buf_id}_e{k}"), u16::from(e_ty.bits()), &raw)
            })
            .collect();
        slice_elems.insert(*buf_id, elems);
    }

    let breg = &func.regions[plan.theta_body];
    let (verdict, smt2_bytes, z3_ms) = match &plan.kind {
        VecAlgebraKind::PopcountBitmap {
            elem_bits: 64,
            acc_bits: 64,
            slice_count: 1,
        } => {
            let got = state.regs[usize::from(acc_gprs[0])].clone();
            verify_popcnt_u64_two_query(
                &mut builder,
                &got,
                &acc0_syms[0],
                &primary_bytes,
                z3_path,
                timeout_ms,
            )?
        }
        VecAlgebraKind::FusedMapFold { acc_bits, .. }
        | VecAlgebraKind::PopcountBitmap { acc_bits, .. } => {
            let op = match &plan.kind {
                VecAlgebraKind::FusedMapFold { op, .. } => *op,
                _ => AlgebraFoldOp::Add,
            };
            let acc_slot = plan.acc_slots[0];
            let tb_acc = breg.arguments[acc_slot];
            let next_acc = breg.results[acc_slot + 1];
            let rhs_node = match_assoc_rhs(func, next_acc, tb_acc).ok_or_else(|| {
                TvError::InvalidIr("VecAlgebra fold missing associative update".to_owned())
            })?;
            let signed = func.nodes[tb_acc].ty.is_signed();
            let mut acc = acc0_syms[0].clone();
            let empty_ovr = HashMap::new();
            for k in 0..chunk_elems {
                let mut cache = HashMap::new();
                let rhs = eval_theta_map_bv(
                    &mut builder,
                    func,
                    plan.theta_body,
                    &slice_elems,
                    k,
                    &empty_ovr,
                    &mut cache,
                    rhs_node,
                    &format!("fmf_{k}"),
                )?;
                let rhs_fit = cast_bv_expr(
                    &rhs,
                    node_width(func, rhs_node),
                    u16::from(*acc_bits),
                    signed,
                );
                acc = fold_step_bv(
                    &mut builder,
                    op,
                    &acc,
                    &rhs_fit,
                    u16::from(*acc_bits),
                    signed,
                    &format!("fmf_acc_{k}"),
                );
            }
            let got = &state.regs[usize::from(acc_gprs[0])];
            builder.assert(&compare_observed_acc(got, &acc, *acc_bits));
            run_z3_check(&builder, z3_path, timeout_ms)?
        }
        VecAlgebraKind::ArgMax {
            elem_bits,
            idx_bits,
            is_min,
            signed,
        } => {
            let val_slot = plan.acc_slots[0];
            let tb_val = breg.arguments[val_slot];
            let next_val = breg.results[val_slot + 1];
            let cand_node = extract_argmax_cand(func, next_val, tb_val).ok_or_else(|| {
                TvError::InvalidIr("ArgMax missing candidate value branch".to_owned())
            })?;
            let mut best_val = acc0_syms[0].clone();
            let mut best_idx = acc0_syms[1].clone();
            let ew = u16::from(*elem_bits);
            let iw = u16::from(*idx_bits);
            let empty_ovr = HashMap::new();
            for k in 0..chunk_elems {
                let mut cache = HashMap::new();
                let cand = eval_theta_map_bv(
                    &mut builder,
                    func,
                    plan.theta_body,
                    &slice_elems,
                    k,
                    &empty_ovr,
                    &mut cache,
                    cand_node,
                    &format!("amx_{k}"),
                )?;
                let cand_w = cast_bv_expr(&cand, node_width(func, cand_node), ew, *signed);
                let best_w = cast_bv_expr(&best_val, 64, ew, *signed);
                let take = match (*is_min, *signed) {
                    (true, true) => bvslt(&cand_w, &best_w),
                    (true, false) => bvult(&cand_w, &best_w),
                    (false, true) => bvsgt(&cand_w, &best_w),
                    (false, false) => bvugt(&cand_w, &best_w),
                };
                let cand_64 = cast_bv_expr(&cand_w, ew, 64, *signed);
                let idx_k = bv_u64(k as u64, iw);
                let idx_64 = cast_bv_expr(&idx_k, iw, 64, false);
                best_val = builder.define_bv(
                    &format!("amx_v_{k}"),
                    64,
                    &smt_ite(&take, &cand_64, &best_val),
                );
                best_idx = builder.define_bv(
                    &format!("amx_i_{k}"),
                    64,
                    &smt_ite(&take, &idx_64, &best_idx),
                );
            }
            let got_v = &state.regs[usize::from(acc_gprs[0])];
            let got_i = &state.regs[usize::from(acc_gprs[1])];
            let diff = smt_or(&[
                compare_observed_acc(got_v, &best_val, *elem_bits),
                compare_observed_acc(got_i, &best_idx, *idx_bits),
            ]);
            builder.assert(&diff);
            run_z3_check(&builder, z3_path, timeout_ms)?
        }
        VecAlgebraKind::PrefixScan {
            op,
            acc_bits,
            inclusive,
            ..
        } => {
            let acc_slot = plan.acc_slots[0];
            let tb_acc = breg.arguments[acc_slot];
            let next_acc = breg.results[acc_slot + 1];
            let rhs_node = match_assoc_rhs(func, next_acc, tb_acc).ok_or_else(|| {
                TvError::InvalidIr("PrefixScan missing associative update".to_owned())
            })?;
            let signed = func.nodes[tb_acc].ty.is_signed();
            let acc_bytes = usize::from(*acc_bits / 8).max(1);
            let mut acc = acc0_syms[0].clone();
            let mut diffs = Vec::new();
            let empty_ovr = HashMap::new();
            for k in 0..chunk_elems {
                let mut cache = HashMap::new();
                let rhs = eval_theta_map_bv(
                    &mut builder,
                    func,
                    plan.theta_body,
                    &slice_elems,
                    k,
                    &empty_ovr,
                    &mut cache,
                    rhs_node,
                    &format!("ps_{k}"),
                )?;
                let rhs_fit = cast_bv_expr(
                    &rhs,
                    node_width(func, rhs_node),
                    u16::from(*acc_bits),
                    signed,
                );
                let next = fold_step_bv(
                    &mut builder,
                    *op,
                    &acc,
                    &rhs_fit,
                    u16::from(*acc_bits),
                    signed,
                    &format!("ps_acc_{k}"),
                );
                let stored = if *inclusive { &next } else { &acc };
                for b_idx in 0..acc_bytes {
                    let lo = (b_idx * 8) as u16;
                    let exp_b = extract(lo + 7, lo, stored);
                    let got_b = state
                        .out_bytes
                        .get(k * acc_bytes + b_idx)
                        .and_then(|o| o.as_ref())
                        .ok_or_else(|| {
                            TvError::LoweringStructure(format!(
                                "missing PrefixScan store out_byte[{}]",
                                k * acc_bytes + b_idx
                            ))
                        })?;
                    diffs.push(bvne(got_b, &exp_b));
                }
                acc = next;
            }
            diffs.push(compare_observed_acc(
                &state.regs[usize::from(acc_gprs[0])],
                &acc,
                *acc_bits,
            ));
            builder.assert(&smt_or(&diffs));
            run_z3_check(&builder, z3_path, timeout_ms)?
        }
        VecAlgebraKind::TwoAccFold {
            op1,
            op2,
            acc1_bits,
            acc2_bits,
            coupled_adler,
            ..
        } => {
            let (s1, s2) = (plan.acc_slots[0], plan.acc_slots[1]);
            let (tb1, next1) = (breg.arguments[s1], breg.results[s1 + 1]);
            let (tb2, next2) = (breg.arguments[s2], breg.results[s2 + 1]);
            let rhs1_node = match_assoc_rhs(func, next1, tb1)
                .ok_or_else(|| TvError::InvalidIr("TwoAccFold missing acc1 update".to_owned()))?;
            let rhs2_node = match_assoc_rhs(func, next2, tb2)
                .ok_or_else(|| TvError::InvalidIr("TwoAccFold missing acc2 update".to_owned()))?;
            let (s1_signed, s2_signed) = (
                func.nodes[tb1].ty.is_signed(),
                func.nodes[tb2].ty.is_signed(),
            );
            let mut acc1 = acc0_syms[0].clone();
            let mut acc2 = acc0_syms[1].clone();
            for k in 0..chunk_elems {
                let mut cache1 = HashMap::new();
                let empty_ovr = HashMap::new();
                let rhs1 = eval_theta_map_bv(
                    &mut builder,
                    func,
                    plan.theta_body,
                    &slice_elems,
                    k,
                    &empty_ovr,
                    &mut cache1,
                    rhs1_node,
                    &format!("t1_{k}"),
                )?;
                let rhs1_fit = cast_bv_expr(
                    &rhs1,
                    node_width(func, rhs1_node),
                    u16::from(*acc1_bits),
                    s1_signed,
                );
                let next_acc1 = fold_step_bv(
                    &mut builder,
                    *op1,
                    &acc1,
                    &rhs1_fit,
                    u16::from(*acc1_bits),
                    s1_signed,
                    &format!("ta1_{k}"),
                );
                let mut ovr2 = HashMap::new();
                if *coupled_adler {
                    let a1_w = cast_bv_expr(&next_acc1, 64, u16::from(*acc1_bits), s1_signed);
                    ovr2.insert(next1, a1_w.clone());
                    ovr2.insert(
                        tb1,
                        cast_bv_expr(&acc1, 64, u16::from(*acc1_bits), s1_signed),
                    );
                }
                let mut cache2 = HashMap::new();
                let rhs2 = eval_theta_map_bv(
                    &mut builder,
                    func,
                    plan.theta_body,
                    &slice_elems,
                    k,
                    &ovr2,
                    &mut cache2,
                    rhs2_node,
                    &format!("t2_{k}"),
                )?;
                let rhs2_fit = cast_bv_expr(
                    &rhs2,
                    node_width(func, rhs2_node),
                    u16::from(*acc2_bits),
                    s2_signed,
                );
                acc2 = fold_step_bv(
                    &mut builder,
                    *op2,
                    &acc2,
                    &rhs2_fit,
                    u16::from(*acc2_bits),
                    s2_signed,
                    &format!("ta2_{k}"),
                );
                acc1 = next_acc1;
            }
            let diff = smt_or(&[
                compare_observed_acc(&state.regs[usize::from(acc_gprs[0])], &acc1, *acc1_bits),
                compare_observed_acc(&state.regs[usize::from(acc_gprs[1])], &acc2, *acc2_bits),
            ]);
            builder.assert(&diff);
            run_z3_check(&builder, z3_path, timeout_ms)?
        }
        VecAlgebraKind::LegacyMonoid(_) => unreachable!(),
    };

    Ok(OnlineElfBisimReport {
        verdict,
        decoded_insns,
        chunk_elems,
        elem_bits,
        z3_ms,
        smt2_bytes,
        elf_text_bytes: text.len(),
        kind_tag: vec_algebra_kind_tag(&plan.kind),
    })
}

fn run_z3_check(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    timeout_ms: u32,
) -> Result<(TvVerdict, usize, u64), TvError> {
    let smt2_bytes = builder.render_body(timeout_ms).len();
    let t0 = Instant::now();
    let verdict = builder.check_sat_with_z3(z3_path, timeout_ms)?;
    let z3_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok((verdict, smt2_bytes, z3_ms))
}
