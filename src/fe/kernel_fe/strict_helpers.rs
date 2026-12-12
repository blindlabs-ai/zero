//! Extracted strict lexer, lifetime-generic, and pure std-method helpers for `kernel_fe`.

use crate::fe::FrontendError;
use crate::fe::builder::RvsdgEmit;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::lexer::{Cur, Tok};
use super::shared::{ExprVal, emit_saturating_op, new_gamma_pair};

/// Decodes a byte or char literal starting at `i` (`b'...'` when `is_byte`, `'...'` otherwise).
pub(super) fn decode_byte_or_char_escape(
    src: &str,
    b: &[u8],
    i: usize,
    is_byte: bool,
) -> Option<(u32, usize)> {
    let j = i + 1 + usize::from(is_byte);
    if b.get(j) == Some(&b'\\') {
        let (code, end) = match b.get(j + 1).copied()? {
            b'n' => (u32::from(b'\n'), j + 2),
            b'r' => (u32::from(b'\r'), j + 2),
            b't' => (u32::from(b'\t'), j + 2),
            b'0' => (0, j + 2),
            b'\\' => (u32::from(b'\\'), j + 2),
            b'\'' => (u32::from(b'\''), j + 2),
            b'"' => (u32::from(b'"'), j + 2),
            b'x' => {
                let val = u32::from_str_radix(src.get(j + 2..j + 4)?, 16).ok()?;
                if !is_byte && val > 0x7F {
                    return None;
                }
                (val, j + 4)
            }
            b'u' if !is_byte && b.get(j + 2) == Some(&b'{') => {
                let rel = b[j + 3..].iter().position(|&c| c == b'}')?;
                let end = j + 4 + rel;
                let val = u32::from_str_radix(src.get(j + 3..end - 1)?, 16).ok()?;
                if val > 0x10_FFFF || (0xD800..=0xDFFF).contains(&val) {
                    return None;
                }
                (val, end)
            }
            _ => return None,
        };
        return (b.get(end) == Some(&b'\'')).then_some((code, end + 1));
    }
    if is_byte {
        let ch = *b.get(j)?;
        return (ch.is_ascii()
            && ch != b'\''
            && ch != b'\n'
            && ch != b'\r'
            && b.get(j + 1) == Some(&b'\''))
        .then_some((u32::from(ch), j + 2));
    }
    let ch = src.get(j..)?.chars().next()?;
    (ch != '\'' && ch != '\n' && ch != '\r' && b.get(j + ch.len_utf8()) == Some(&b'\''))
        .then_some((u32::from(ch), j + ch.len_utf8() + 1))
}

pub(super) fn skip_char_lit(b: &[u8], mut i: usize) -> usize {
    i += usize::from(b.get(i) == Some(&b'\\')) + usize::from(i < b.len());
    while i < b.len() && b[i] != b'\'' {
        i += 1;
    }
    (i + 1).min(b.len())
}

/// Lexes `b'...'`, `'...'`, or `'lifetime` tokens when `b[i]` starts one.
pub(super) fn lex_quote_or_byte_lit(
    src: &str,
    b: &[u8],
    mut i: usize,
    strict: bool,
) -> Result<Option<(usize, Tok)>, FrontendError> {
    if b[i] == b'b' && b.get(i + 1) == Some(&b'\'') {
        if let Some((code, next_i)) = decode_byte_or_char_escape(src, b, i, true) {
            return Ok(Some((next_i, Tok::Int(i64::from(code), Some(ElemTy::U8)))));
        }
        if strict {
            return Err(FrontendError::new("bad byte literal"));
        }
        return Ok(Some((
            skip_char_lit(b, i + 2),
            Tok::Int(0, Some(ElemTy::U8)),
        )));
    }
    if b[i] != b'\'' {
        return Ok(None);
    }
    if let Some((code, next_i)) = decode_byte_or_char_escape(src, b, i, false) {
        if strict && code > 0x7F {
            return Err(FrontendError::new("non-ASCII char literal"));
        }
        return Ok(Some((next_i, Tok::Int(i64::from(code), Some(ElemTy::U32)))));
    }
    if b.get(i + 1) == Some(&b'\\') {
        if strict {
            return Err(FrontendError::new("bad char literal"));
        }
        return Ok(Some((
            skip_char_lit(b, i + 1),
            Tok::Int(0, Some(ElemTy::U32)),
        )));
    }
    if strict
        && !b
            .get(i + 1)
            .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
    {
        return Err(FrontendError::new("bad char or lifetime literal"));
    }
    i += 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        i += 1;
    }
    Ok(Some((i, Tok::Lifetime)))
}

/// Consumes an optional `<'a, ...>` lifetime-only generic parameter list on a `fn` declaration.
pub(super) fn skip_lifetime_generics(p: &mut Cur<'_>) -> Result<(), FrontendError> {
    if !p.eat_s("<") {
        return Ok(());
    }
    while p.pos < p.toks.len() {
        if p.eat_s(">") {
            return Ok(());
        }
        match p.peek() {
            Some(Tok::Lifetime) => p.pos += 1,
            Some(Tok::Sym(s)) if matches!(s.as_str(), "," | ":" | "+") => p.pos += 1,
            _ => return Err(p.err("unsupported generic parameter")),
        }
    }
    Err(p.err("unclosed generic parameter list"))
}

pub(super) fn req_arity(m: &str, args: &[NodeId], expected: usize) -> Result<(), FrontendError> {
    if args.len() != expected {
        return Err(FrontendError::new(format!(
            "`.{m}()` expects {expected} arg(s), got {}",
            args.len()
        )));
    }
    Ok(())
}

fn unsigned_int_ty(ty: ElemTy) -> Result<ElemTy, FrontendError> {
    if !ty.is_int() || ty == ElemTy::Bool {
        return Err(FrontendError::new("expected integer type"));
    }
    Ok(match ty.bits() {
        8 => ElemTy::U8,
        16 => ElemTy::U16,
        32 => ElemTy::U32,
        _ => ElemTy::U64,
    })
}

fn push_guarded_shift(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    ty: ElemTy,
    lhs: NodeId,
    cnt: NodeId,
    is_shl: bool,
) -> NodeId {
    let sa = func.sassert_shift_bounds(reg, mem, cnt, ty.bits());
    let op = if is_shl {
        Op::Shl(lhs, cnt)
    } else {
        Op::Ushr(lhs, cnt)
    };
    let id = func.push_node(reg, ty, op);
    func.bind_proof_guard(reg, id, sa);
    id
}

fn emit_rotate(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    ty: ElemTy,
    rn: NodeId,
    n_raw: NodeId,
    left: bool,
) -> Result<NodeId, FrontendError> {
    let uty = unsigned_int_ty(ty)?;
    let w = i64::from(ty.bits().max(1));
    let ux = func.coerce(reg, rn, uty);
    let n32 = func.coerce(reg, n_raw, ElemTy::U32);
    let mask = func.ci(reg, ElemTy::U32, w - 1);
    let s = func.op(reg, ElemTy::U32, Op::BitAnd(n32, mask));
    let w_c = func.ci(reg, ElemTy::U32, w);
    let diff = func.op(reg, ElemTy::U32, Op::Sub(w_c, s));
    let inv = func.op(reg, ElemTy::U32, Op::BitAnd(diff, mask));
    let p1 = push_guarded_shift(func, reg, mem, uty, ux, s, left);
    let p2 = push_guarded_shift(func, reg, mem, uty, ux, inv, !left);
    let res = func.op(reg, uty, Op::BitOr(p1, p2));
    Ok(if ty.bits() < 64 {
        func.cast(reg, res, ty)
    } else {
        func.coerce(reg, res, ty)
    })
}

fn emit_swap_bytes(
    func: &mut Function,
    reg: RegionId,
    ty: ElemTy,
    rn: NodeId,
) -> Result<NodeId, FrontendError> {
    let uty = unsigned_int_ty(ty)?;
    if uty == ElemTy::U8 {
        return Ok(rn);
    }
    let ux = func.coerce(reg, rn, uty);
    let step = |f: &mut Function, v: NodeId, mask_v: u64, sh: i64| -> NodeId {
        let s = f.ci(reg, ElemTy::U32, sh);
        let m = f.ci(reg, uty, mask_v as i64);
        let lo = f.op(reg, uty, Op::BitAnd(v, m));
        let lsh = f.op(reg, uty, Op::Shl(lo, s));
        let rsh = f.op(reg, uty, Op::Ushr(v, s));
        let hi = f.op(reg, uty, Op::BitAnd(rsh, m));
        f.op(reg, uty, Op::BitOr(lsh, hi))
    };
    let swapped = match uty {
        ElemTy::U16 => {
            let s8 = func.ci(reg, ElemTy::U32, 8);
            let hi = func.op(reg, uty, Op::Shl(ux, s8));
            let lo = func.op(reg, uty, Op::Ushr(ux, s8));
            func.op(reg, uty, Op::BitOr(hi, lo))
        }
        ElemTy::U32 => {
            let t1 = step(func, ux, 0x00FF_00FF, 8);
            let s16 = func.ci(reg, ElemTy::U32, 16);
            let hi = func.op(reg, uty, Op::Shl(t1, s16));
            let lo = func.op(reg, uty, Op::Ushr(t1, s16));
            func.op(reg, uty, Op::BitOr(hi, lo))
        }
        ElemTy::U64 => {
            let t1 = step(func, ux, 0x00FF_00FF_00FF_00FF, 8);
            let t2 = step(func, t1, 0x0000_FFFF_0000_FFFF, 16);
            let s32 = func.ci(reg, ElemTy::U32, 32);
            let hi = func.op(reg, uty, Op::Shl(t2, s32));
            let lo = func.op(reg, uty, Op::Ushr(t2, s32));
            func.op(reg, uty, Op::BitOr(hi, lo))
        }
        _ => unreachable!(),
    };
    Ok(if ty.bits() < 64 {
        func.cast(reg, swapped, ty)
    } else {
        func.coerce(reg, swapped, ty)
    })
}

fn emit_i64_sat_mul(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    a: NodeId,
    b: NodeId,
) -> NodeId {
    let zi = func.ci(reg, ElemTy::I64, 0);
    let a_neg = func.cmp(reg, CmpKind::Lt, a, zi);
    let b_neg = func.cmp(reg, CmpKind::Lt, b, zi);
    let neg_res = func.op(reg, ElemTy::Bool, Op::BitXor(a_neg, b_neg));
    let abs_u64 = |f: &mut Function, x: NodeId, is_neg: NodeId| {
        let xu = f.coerce(reg, x, ElemTy::U64);
        let nx = f.op(reg, ElemTy::U64, Op::Neg(xu));
        f.sel(reg, ElemTy::U64, is_neg, nx, xu)
    };
    let ua = abs_u64(func, a, a_neg);
    let ub = abs_u64(func, b, b_neg);
    let zu = func.ci(reg, ElemTy::U64, 0);
    let ua_z = func.cmp(reg, CmpKind::Eq, ua, zu);
    let [br_nz, br_z] = new_gamma_pair(func, reg);

    // br_z: ua == 0 -> 0
    {
        for _ in 0..3 {
            let _ = func.add_region_arg(br_z, ElemTy::U64, None);
        }
        let _ = func.add_region_arg(br_z, ElemTy::Bool, None);
        let mz = func.add_region_arg(br_z, ElemTy::MemToken, None);
        let z0 = func.ci(br_z, ElemTy::I64, 0);
        func.set_results(br_z, vec![z0, mz]);
    }

    // br_nz: ua >= 1 -> single unsigned division limit_mag / ua
    {
        let ua0 = func.add_region_arg(br_nz, ElemTy::U64, None);
        let ub0 = func.add_region_arg(br_nz, ElemTy::U64, None);
        let lim0 = func.add_region_arg(br_nz, ElemTy::U64, None);
        let neg0 = func.add_region_arg(br_nz, ElemTy::Bool, None);
        let m0 = func.add_region_arg(br_nz, ElemTy::MemToken, None);
        let q = func.op(br_nz, ElemTy::U64, Op::Div(lim0, ua0));
        let ov = func.cmp(br_nz, CmpKind::Ugt, ub0, q);
        let prod_u = func.op(br_nz, ElemTy::U64, Op::Mul(ua0, ub0));
        let neg_u = func.op(br_nz, ElemTy::U64, Op::Neg(prod_u));
        let signed_u = func.sel(br_nz, ElemTy::U64, neg0, neg_u, prod_u);
        let signed_i = func.coerce(br_nz, signed_u, ElemTy::I64);
        let imin = func.ci(br_nz, ElemTy::I64, i64::MIN);
        let imax = func.ci(br_nz, ElemTy::I64, i64::MAX);
        let edge = func.sel(br_nz, ElemTy::I64, neg0, imin, imax);
        let out = func.sel(br_nz, ElemTy::I64, ov, edge, signed_i);
        func.set_results(br_nz, vec![out, m0]);
    }

    let umin = func.ci(reg, ElemTy::U64, i64::MIN);
    let umax = func.ci(reg, ElemTy::U64, i64::MAX);
    let lim = func.sel(reg, ElemTy::U64, neg_res, umin, umax);
    let tys = [ElemTy::I64, ElemTy::MemToken];
    let g = Op::Gamma {
        pred: ua_z,
        inputs: vec![ua, ub, lim, neg_res, *mem],
        branches: vec![br_nz, br_z],
        output_tys: tys.to_vec(),
    };
    let outs = crate::fe::builder::push_projs(func, reg, g, &tys);
    *mem = outs[1];
    outs[0]
}

fn gamma3_args(func: &mut Function, br: RegionId, ty: ElemTy) -> (NodeId, NodeId, NodeId) {
    (
        func.add_region_arg(br, ty, None),
        func.add_region_arg(br, ty, None),
        func.add_region_arg(br, ElemTy::MemToken, None),
    )
}

fn emit_gamma2(
    func: &mut Function,
    reg: RegionId,
    pred: NodeId,
    inputs: [NodeId; 3],
    brs: [RegionId; 2],
    ty: ElemTy,
    mem: &mut NodeId,
) -> NodeId {
    let tys = [ty, ElemTy::MemToken];
    let g = Op::Gamma {
        pred,
        inputs: inputs.to_vec(),
        branches: brs.to_vec(),
        output_tys: tys.to_vec(),
    };
    let outs = crate::fe::builder::push_projs(func, reg, g, &tys);
    *mem = outs[1];
    outs[0]
}

fn emit_saturating_exact(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    m: &str,
    ty: ElemTy,
    a: NodeId,
    b_raw: NodeId,
) -> Result<NodeId, FrontendError> {
    if !ty.is_int() || ty == ElemTy::Bool {
        return Err(FrontendError::new(format!(
            "unsupported `.{m}()` on {ty:?}"
        )));
    }
    let b = func.coerce(reg, b_raw, ty);
    if ty == ElemTy::U32 && m == "saturating_mul" {
        let a64 = func.coerce(reg, a, ElemTy::U64);
        let b64 = func.coerce(reg, b, ElemTy::U64);
        let prod = func.op(reg, ElemTy::U64, Op::Mul(a64, b64));
        let hi = func.ci(reg, ElemTy::U64, i64::from(u32::MAX));
        let sat = func.op(reg, ElemTy::U64, Op::Min(prod, hi));
        return Ok(func.coerce(reg, sat, ElemTy::U32));
    }
    if ty.bits() < 64 || (ty == ElemTy::U64 && m != "saturating_mul") {
        return Ok(emit_saturating_op(func, reg, m, ty, a, b));
    }
    if ty == ElemTy::U64 {
        let z = func.ci(reg, ElemTy::U64, 0);
        let az = func.cmp(reg, CmpKind::Eq, a, z);
        let [br0, br1] = new_gamma_pair(func, reg);
        let (_, _, m1) = gamma3_args(func, br1, ElemTy::U64);
        let z1 = func.ci(br1, ElemTy::U64, 0);
        func.set_results(br1, vec![z1, m1]);

        let (a0, b0, m0) = gamma3_args(func, br0, ElemTy::U64);
        let max0 = func.ci(br0, ElemTy::U64, u64::MAX as i64);
        let lim = func.op(br0, ElemTy::U64, Op::Div(max0, a0));
        let ov = func.cmp(br0, CmpKind::Ugt, b0, lim);
        let prod = func.op(br0, ElemTy::U64, Op::Mul(a0, b0));
        let res0 = func.sel(br0, ElemTy::U64, ov, max0, prod);
        func.set_results(br0, vec![res0, m0]);
        return Ok(emit_gamma2(
            func,
            reg,
            az,
            [a, b, *mem],
            [br0, br1],
            ElemTy::U64,
            mem,
        ));
    }
    // ElemTy::I64
    if m == "saturating_mul" {
        return Ok(emit_i64_sat_mul(func, reg, mem, a, b));
    }
    let is_add = m == "saturating_add";
    let res = func.op(
        reg,
        ElemTy::I64,
        if is_add { Op::Add(a, b) } else { Op::Sub(a, b) },
    );
    let zero = func.ci(reg, ElemTy::I64, 0);
    let imax = func.ci(reg, ElemTy::I64, i64::MAX);
    let imin = func.ci(reg, ElemTy::I64, i64::MIN);
    let b_neg = func.cmp(reg, CmpKind::Lt, b, zero);
    let lt_a = func.cmp(reg, CmpKind::Lt, res, a);
    let gt_a = func.cmp(reg, CmpKind::Gt, res, a);
    let (neg_ov, pos_ov) = if is_add { (gt_a, lt_a) } else { (lt_a, gt_a) };
    let (ov_when_b_neg, edge_b_neg, ov_when_b_pos, edge_b_pos) = if is_add {
        (neg_ov, imin, pos_ov, imax)
    } else {
        (neg_ov, imax, pos_ov, imin)
    };
    let on_b_neg = func.sel(reg, ElemTy::I64, ov_when_b_neg, edge_b_neg, res);
    let on_b_pos = func.sel(reg, ElemTy::I64, ov_when_b_pos, edge_b_pos, res);
    Ok(func.sel(reg, ElemTy::I64, b_neg, on_b_neg, on_b_pos))
}

/// Lowers pure std-method extensions in strict `kernel_fe`.
pub(super) fn try_lower_strict_method(
    func: &mut Function,
    reg: RegionId,
    mem: &mut NodeId,
    m: &str,
    rn: NodeId,
    rty: ElemTy,
    args: &[NodeId],
) -> Result<Option<ExprVal>, FrontendError> {
    if m == "is_empty"
        && let Op::BufPtr(buf) = func.nodes[rn].op
    {
        req_arity(m, args, 0)?;
        let len = crate::fe::builder::buf_len_node(func, reg, buf);
        let z = func.ci(reg, ElemTy::U64, 0);
        let cmp = func.cmp(reg, CmpKind::Eq, len, z);
        return Ok(Some(ExprVal::Scalar(cmp, ElemTy::Bool)));
    }
    match m {
        "wrapping_shl" | "wrapping_shr" => {
            req_arity(m, args, 1)?;
            let out = func.emit_masked_shift(reg, mem, rty, rn, args[0], m == "wrapping_shl");
            let out = if m == "wrapping_shl" && rty.bits() < 64 {
                func.cast(reg, out, rty)
            } else {
                out
            };
            Ok(Some(ExprVal::Scalar(out, rty)))
        }
        "rotate_left" | "rotate_right" => {
            req_arity(m, args, 1)?;
            let out = emit_rotate(func, reg, mem, rty, rn, args[0], m == "rotate_left")?;
            Ok(Some(ExprVal::Scalar(out, rty)))
        }
        "swap_bytes" => {
            req_arity(m, args, 0)?;
            let out = emit_swap_bytes(func, reg, rty, rn)?;
            Ok(Some(ExprVal::Scalar(out, rty)))
        }
        "saturating_add" | "saturating_sub" | "saturating_mul" => {
            req_arity(m, args, 1)?;
            let out = emit_saturating_exact(func, reg, mem, m, rty, rn, args[0])?;
            Ok(Some(ExprVal::Scalar(out, rty)))
        }
        _ => Ok(None),
    }
}
