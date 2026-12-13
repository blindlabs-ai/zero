//! Fast `< 5 ms` `w = 8` width-reduced Z3 `QF_BV` pre-filter for catching
//! broken rewrites before full-width `w = 64` proof discharge.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::ir::{ElemTy, Function, ObligationKind, Op, ValueDomain};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_abs, bv_i128, bv_popcnt64, bv_smax, bv_smin, bv_u64, bv_umax, bv_umin,
    bvadd, bvashr, bveq, bvlshr, bvmul, bvne, bvneg, bvsdiv, bvsge, bvshl, bvsle, bvsrem, bvsub,
    bvudiv, bvuge, bvule, bvult, bvurem, cast_bv64_to_elem_ty, encode_barrett_64, extract,
    saturating_pack_bv, sign_extend, smt_and, smt_ite, smt_or, zero_extend,
};

use super::scc_contract::AliveCalleeSummary;
use super::{
    AliveSliceConfig, LatticeBinOp, PassSliceKind, SliceOutcome, SymVal, TvStage, WrapFlags,
    check_refinement_at_width,
};

/// Computes active bitwidth for `ty` under `carrier_bits` (`8` or `64`).
#[must_use]
pub fn active_bits_for(ty: ElemTy, carrier_bits: u16) -> u16 {
    if ty == ElemTy::Bool {
        1
    } else {
        u16::from(ty.bits().max(1)).min(carrier_bits)
    }
}

pub(super) fn slice_low(expr: &str, active: u16, carrier: u16) -> String {
    if active >= carrier {
        expr.to_owned()
    } else {
        extract(active - 1, 0, expr)
    }
}

pub(super) fn extend_to_carrier(expr: &str, active: u16, carrier: u16, signed: bool) -> String {
    if active >= carrier {
        expr.to_owned()
    } else if signed {
        sign_extend(carrier - active, expr)
    } else {
        zero_extend(carrier - active, expr)
    }
}

/// Canonicalizes `expr` (at `carrier_bits`) to `ty` semantics.
#[must_use]
pub fn cast_at_carrier(expr: &str, ty: ElemTy, carrier: u16) -> String {
    if carrier == 64 {
        return cast_bv64_to_elem_ty(expr, ty);
    }
    if ty == ElemTy::Bool {
        return smt_ite(
            &bvne(expr, &bv_u64(0, carrier)),
            &bv_u64(1, carrier),
            &bv_u64(0, carrier),
        );
    }
    let w = active_bits_for(ty, carrier);
    extend_to_carrier(&slice_low(expr, w, carrier), w, carrier, ty.is_signed())
}

fn overflow_pred_for_mode(op: LatticeBinOp, a_w: &str, b_w: &str, w: u16, signed: bool) -> String {
    if !signed && op == LatticeBinOp::Sub {
        return bvult(a_w, b_w);
    }
    let extra = if op == LatticeBinOp::Mul { w } else { 1 };
    let ext = |e: &str| {
        if signed {
            sign_extend(extra, e)
        } else {
            zero_extend(extra, e)
        }
    };
    let (ae, be) = (ext(a_w), ext(b_w));
    let wide = match op {
        LatticeBinOp::Add => bvadd(&ae, &be),
        LatticeBinOp::Sub => bvsub(&ae, &be),
        LatticeBinOp::Mul => bvmul(&ae, &be),
    };
    bvne(&wide, &ext(&extract(w - 1, 0, &wide)))
}

/// Explicit Alive2 `(value, poison)` encoding on `Z / 2^w Z` with `WrapFlags`.
#[must_use]
pub fn encode_int_binop_lattice(
    op: LatticeBinOp,
    flags: WrapFlags,
    bits: u16,
    lhs: &SymVal,
    rhs: &SymVal,
) -> SymVal {
    let a = slice_low(&lhs.val_smt, bits, lhs.bits);
    let b = slice_low(&rhs.val_smt, bits, rhs.bits);
    let val_smt = match op {
        LatticeBinOp::Add => bvadd(&a, &b),
        LatticeBinOp::Sub => bvsub(&a, &b),
        LatticeBinOp::Mul => bvmul(&a, &b),
    };
    let mut poison = vec![lhs.poison_smt.clone(), rhs.poison_smt.clone()];
    if matches!(flags, WrapFlags::Nsw | WrapFlags::NswNuw) {
        poison.push(overflow_pred_for_mode(op, &a, &b, bits, true));
    }
    if matches!(flags, WrapFlags::Nuw | WrapFlags::NswNuw) {
        poison.push(overflow_pred_for_mode(op, &a, &b, bits, false));
    }
    SymVal {
        bits,
        val_smt,
        poison_smt: smt_or(&poison),
    }
}

/// Builds an SMT predicate checking whether `expr` falls inside `dom` at `carrier_bits`.
#[must_use]
pub fn domain_pred_at_carrier(expr: &str, ty: ElemTy, dom: ValueDomain, bits: u16) -> String {
    if dom.is_empty() {
        return "false".to_owned();
    }
    if dom == ty.natural_domain() {
        return "true".to_owned();
    }
    let iv = dom.interval();
    let (lo, hi) = if bits == 64 {
        (iv.lo, iv.hi)
    } else if ty.is_signed() {
        (iv.lo.max(-128), iv.hi.min(127))
    } else {
        (iv.lo.max(0), iv.hi.min(255))
    };
    let (lo_bv, hi_bv) = (bv_i128(lo, bits), bv_i128(hi, bits));
    if ty.is_signed() {
        smt_and(&[bvsge(expr, &lo_bv), bvsle(expr, &hi_bv)])
    } else {
        smt_and(&[bvuge(expr, &lo_bv), bvule(expr, &hi_bv)])
    }
}

/// Reduced bitwidth used by the fast pre-filter.
pub const PREFILTER_WIDTH_BITS: u16 = 8;

/// Default Z3 solver timeout (ms) for the fast `w = 8` pre-filter.
pub const DEFAULT_PREFILTER_TIMEOUT_MS: u32 = 25;

/// Soundness eligibility verdict for `w = 8` width reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthEligibility {
    Eligible,
    Ineligible(&'static str),
}

/// Result of running the `w = 8` fast pre-filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrefilterVerdict {
    CaughtBug {
        slice: PassSliceKind,
        model: String,
        elapsed_us: u64,
    },
    PassedW8 {
        elapsed_us: u64,
    },
    Skipped {
        reason: &'static str,
    },
}

/// Checks whether an expression's constants and ops permit sound bitwidth reduction
/// from `src_bits` to `dst_bits` without constant truncation or width-locked semantics.
#[must_use]
pub fn can_soundly_shrink_width(
    expr_consts: &[i128],
    src_bits: u8,
    dst_bits: u8,
    has_width_locked_ops: bool,
) -> bool {
    if has_width_locked_ops || dst_bits < 8 || dst_bits > src_bits {
        return false;
    }
    if dst_bits == src_bits {
        return true;
    }
    let min_signed = -(1i128 << (u32::from(dst_bits) - 1));
    let max_unsigned = (1i128 << u32::from(dst_bits)) - 1;
    expr_consts
        .iter()
        .all(|&c| c >= min_signed && c <= max_unsigned)
}

fn domain_fits_w8(dom: ValueDomain, ty: ElemTy) -> bool {
    if dom == ty.natural_domain() {
        return true;
    }
    let iv = dom.interval();
    let cong = dom.congruence();
    let fits = if ty.is_signed() {
        iv.lo >= -128 && iv.hi <= 127
    } else {
        iv.lo >= 0 && iv.hi <= 255
    };
    fits && cong.modulus <= 255
}

fn const_fits_w8(c: i64, ty: ElemTy) -> bool {
    if ty.is_signed() {
        (-128..=127).contains(&c)
    } else {
        (0..=255).contains(&c)
    }
}

fn check_func_w8_eligible(func: &Function) -> Result<(), &'static str> {
    for p in &func.params {
        if !domain_fits_w8(p.domain, p.ty) {
            return Err("narrow parameter domain exceeds w=8");
        }
    }
    for node in &func.nodes {
        if let Some(hint) = node.domain_hint
            && !domain_fits_w8(hint, node.ty)
        {
            return Err("domain_hint exceeds w=8");
        }
        match &node.op {
            Op::Load { .. } | Op::Store { .. } => return Err("memory array ops require w=64"),
            Op::Popcnt(_) | Op::Tzcnt(_) | Op::Lzcnt(_) => {
                return Err("bitcount ops require w=64");
            }
            Op::BarrettDiv { .. } | Op::NarrowPack { .. } => {
                return Err("width-locked lowering op requires w=64");
            }
            Op::MersenneRem { k, .. } if *k > 8 => return Err("MersenneRem k > 8"),
            Op::ConstF32(_) | Op::ConstF64(_) | Op::FSqrt(_) => {
                return Err("float op outside QF_BV");
            }
            Op::Cast { to, .. } if *to != ElemTy::Bool => {
                return Err("width-changing cast requires w=64");
            }
            Op::ConstInt(c) if !const_fits_w8(*c, node.ty) => {
                return Err("constant outside 8-bit range");
            }
            Op::Shl(_, b) | Op::Shr(_, b) | Op::Ushr(_, b) => {
                if let Op::ConstInt(k) = func.nodes[*b].op
                    && !(0..8).contains(&k)
                {
                    return Err("shift amount >= 8");
                }
                if let Op::BitAnd(_, mask_id) = func.nodes[*b].op
                    && let Op::ConstInt(m) = func.nodes[mask_id].op
                    && m > 7
                {
                    return Err("shift mask > 7");
                }
            }
            Op::SafetyAssert { kind, .. } => match kind {
                ObligationKind::IntegerOverflow { bits, .. } if *bits < 64 => {
                    return Err("explicit narrow overflow width");
                }
                ObligationKind::ShiftBounds { width } if *width < 64 => {
                    return Err("explicit shift width");
                }
                _ => {}
            },
            _ => {}
        }
    }
    Ok(())
}

/// Determines whether `(src, tgt)` can soundly run the `< 5 ms` `w = 8` pre-filter.
#[must_use]
pub fn check_w8_eligibility(src: &Function, tgt: &Function) -> WidthEligibility {
    if let Err(reason) = check_func_w8_eligible(src) {
        return WidthEligibility::Ineligible(reason);
    }
    if let Err(reason) = check_func_w8_eligible(tgt) {
        return WidthEligibility::Ineligible(reason);
    }
    WidthEligibility::Eligible
}

/// Runs the `< 5 ms` `w = 8` width-reduced Z3 `QF_BV` pre-filter when eligible.
/// Fails closed (`Err`) if `prefilter_timeout_ms == 0` or Z3 returns `unknown`.
pub fn run_w8_prefilter(
    src: &Function,
    tgt: &Function,
    summaries: &BTreeMap<u16, AliveCalleeSummary>,
    explicit_slice: Option<PassSliceKind>,
    cfg: &AliveSliceConfig,
) -> Result<PrefilterVerdict, TvError> {
    if cfg.prefilter_timeout_ms == 0 {
        return Err(TvError::InvalidIr(
            "w=8 prefilter fail-closed: prefilter_timeout_ms must be > 0".to_owned(),
        ));
    }
    if let WidthEligibility::Ineligible(reason) = check_w8_eligibility(src, tgt) {
        return Ok(PrefilterVerdict::Skipped { reason });
    }
    let t0 = Instant::now();
    let outcome = check_refinement_at_width(
        src,
        tgt,
        PREFILTER_WIDTH_BITS,
        cfg.prefilter_timeout_ms,
        cfg.max_unroll,
        summaries,
        explicit_slice,
        TvStage::PrefilterW8,
        cfg,
    )?;
    let elapsed_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    match outcome {
        SliceOutcome::Counterexample { slice, model, .. } => Ok(PrefilterVerdict::CaughtBug {
            slice,
            model,
            elapsed_us,
        }),
        SliceOutcome::ProvenEquivalent { .. } => Ok(PrefilterVerdict::PassedW8 { elapsed_us }),
    }
}

pub(super) fn encode_extended_scalar_op(
    builder: &mut SmtBuilder,
    node: &crate::ir::Node,
    args: &[SymVal],
    bits: u16,
    region_ub: &mut String,
) -> Result<SymVal, TvError> {
    let active = active_bits_for(node.ty, bits);
    let sym = |val_smt: String, poison_smt: String| SymVal {
        bits,
        val_smt,
        poison_smt,
    };
    let rec_ub = |rub: &mut String, cond: &str| {
        if cond != "false" {
            *rub = smt_or(&[rub.clone(), cond.to_owned()]);
        }
    };
    match &node.op {
        Op::Neg(_) => {
            let sa = &args[0];
            let aw = slice_low(&sa.val_smt, active, bits);
            let val = cast_at_carrier(
                &extend_to_carrier(&bvneg(&aw), active, bits, node.ty.is_signed()),
                node.ty,
                bits,
            );
            let mut pt = vec![sa.poison_smt.clone()];
            if node.checked_overflow {
                if node.ty.is_signed() && active > 1 {
                    pt.push(bveq(&aw, &bv_i128(-(1i128 << (active - 1)), active)));
                } else if node.ty.is_unsigned() {
                    pt.push(bvne(&aw, &bv_u64(0, active)));
                }
            }
            let poison = smt_or(&pt);
            if node.checked_overflow {
                rec_ub(region_ub, &poison);
            }
            Ok(sym(val, poison))
        }
        Op::Div(_, _) | Op::Rem(_, _) => {
            let (sa, sb) = (&args[0], &args[1]);
            let (aw, bw) = (
                slice_low(&sa.val_smt, active, bits),
                slice_low(&sb.val_smt, active, bits),
            );
            let mut ub = vec![
                sa.poison_smt.clone(),
                sb.poison_smt.clone(),
                bveq(&bw, &bv_u64(0, active)),
            ];
            if !node.ty.is_unsigned() && active > 1 {
                let min_v = bv_i128(-(1i128 << (active - 1)), active);
                ub.push(smt_and(&[
                    bveq(&aw, &min_v),
                    bveq(&bw, &bv_i128(-1, active)),
                ]));
            }
            rec_ub(region_ub, &smt_or(&ub));
            let raw = match (node.ty.is_unsigned(), matches!(node.op, Op::Rem(..))) {
                (true, false) => bvudiv(&aw, &bw),
                (true, true) => bvurem(&aw, &bw),
                (false, false) => bvsdiv(&aw, &bw),
                (false, true) => bvsrem(&aw, &bw),
            };
            Ok(sym(
                extend_to_carrier(&raw, active, bits, node.ty.is_signed()),
                "false".to_owned(),
            ))
        }
        Op::Shl(_, _) | Op::Shr(_, _) | Op::Ushr(_, _) => {
            let (sa, sb) = (&args[0], &args[1]);
            let (aw, bw) = (
                slice_low(&sa.val_smt, active, bits),
                slice_low(&sb.val_smt, active, bits),
            );
            let oob = bvuge(&bw, &bv_u64(u64::from(active), active));
            let raw = match &node.op {
                Op::Shl(..) => bvshl(&aw, &bw),
                Op::Shr(..) => bvashr(&aw, &bw),
                Op::Ushr(..) => bvlshr(&aw, &bw),
                _ => unreachable!(),
            };
            let val = cast_at_carrier(
                &extend_to_carrier(&raw, active, bits, node.ty.is_signed()),
                node.ty,
                bits,
            );
            Ok(sym(
                val,
                smt_or(&[sa.poison_smt.clone(), sb.poison_smt.clone(), oob]),
            ))
        }
        Op::Popcnt(_) | Op::Tzcnt(_) | Op::Lzcnt(_) => {
            if bits != 64 {
                return Err(TvError::UnsupportedIr(
                    "bitcount ops require 64-bit".to_owned(),
                ));
            }
            let sa = &args[0];
            let val = match &node.op {
                Op::Popcnt(..) => bv_popcnt64(builder, &sa.val_smt),
                Op::Tzcnt(..) => crate::tv::smt2::bv_tzcnt64(builder, &sa.val_smt),
                Op::Lzcnt(..) => crate::tv::smt2::bv_lzcnt64(builder, &sa.val_smt),
                _ => unreachable!(),
            };
            Ok(sym(val, sa.poison_smt.clone()))
        }
        Op::Fma(_, _, _) => {
            if node.ty.is_float() {
                return Err(TvError::UnsupportedIr(format!("float Fma at {}", node.id)));
            }
            let (sa, sb, sc) = (&args[0], &args[1], &args[2]);
            let val = cast_at_carrier(
                &bvadd(&bvmul(&sa.val_smt, &sb.val_smt), &sc.val_smt),
                node.ty,
                bits,
            );
            Ok(sym(
                val,
                smt_or(&[
                    sa.poison_smt.clone(),
                    sb.poison_smt.clone(),
                    sc.poison_smt.clone(),
                ]),
            ))
        }
        Op::Abs(_) => {
            let sa = &args[0];
            Ok(sym(
                cast_at_carrier(&bv_abs(&sa.val_smt, bits), node.ty, bits),
                sa.poison_smt.clone(),
            ))
        }
        Op::Min(_, _) | Op::Max(_, _) => {
            if node.ty.is_float() {
                return Err(TvError::UnsupportedIr(format!(
                    "float {:?} at {}",
                    node.op, node.id
                )));
            }
            let (sa, sb) = (&args[0], &args[1]);
            let (va, vb) = (
                cast_at_carrier(&sa.val_smt, node.ty, bits),
                cast_at_carrier(&sb.val_smt, node.ty, bits),
            );
            let val = match (matches!(node.op, Op::Min(..)), node.ty.is_unsigned()) {
                (true, true) => bv_umin(&va, &vb),
                (true, false) => bv_smin(&va, &vb),
                (false, true) => bv_umax(&va, &vb),
                (false, false) => bv_smax(&va, &vb),
            };
            Ok(sym(
                val,
                smt_or(&[sa.poison_smt.clone(), sb.poison_smt.clone()]),
            ))
        }
        Op::BarrettDiv {
            mul_const,
            shift,
            signed,
            ..
        } => {
            if bits != 64 {
                return Err(TvError::UnsupportedIr(
                    "BarrettDiv requires 64-bit".to_owned(),
                ));
            }
            let sv = &args[0];
            Ok(sym(
                encode_barrett_64(&sv.val_smt, *mul_const, *shift, *signed),
                sv.poison_smt.clone(),
            ))
        }
        Op::MersenneRem { k, .. } => {
            if *k == 0 || *k > 64 || u16::from(*k) > bits {
                return Err(TvError::InvalidIr(format!(
                    "MersenneRem k={k} out of range"
                )));
            }
            let sv = &args[0];
            let m = if *k == 64 {
                u64::MAX
            } else {
                (1u64 << u32::from(*k)) - 1
            };
            Ok(sym(
                bvurem(&sv.val_smt, &bv_u64(m, bits)),
                sv.poison_smt.clone(),
            ))
        }
        Op::NarrowPack {
            src_ty,
            dst_ty,
            saturating,
            ..
        } => {
            if bits != 64 {
                return Err(TvError::UnsupportedIr(
                    "NarrowPack requires 64-bit".to_owned(),
                ));
            }
            let sv = &args[0];
            let val = if *saturating {
                saturating_pack_bv(&sv.val_smt, u16::from(src_ty.bits().max(1)), *dst_ty)
            } else {
                cast_bv64_to_elem_ty(&sv.val_smt, *dst_ty)
            };
            Ok(sym(val, sv.poison_smt.clone()))
        }
        _ => Err(TvError::InvalidIr(
            "unexpected op in extended encoder".to_owned(),
        )),
    }
}
