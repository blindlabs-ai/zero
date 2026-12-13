//! Place, operand, constant, type, and string-splitting parsers for MIR text.

use std::collections::BTreeMap;

use super::consts::{ConstResolved, MirConstEnv};
use super::{MirBinOp, MirFieldHint, MirOperand, MirPlace, MirProj, MirTy};
use crate::fe::{FrontendError, parse_i64_lit};
use crate::ir::ElemTy;

pub(super) fn parse_operand_with_consts(
    s: &str,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<MirOperand, FrontendError> {
    let s = s.trim();
    if let Some(r) = s.strip_prefix("copy ") {
        return Ok(MirOperand::Copy(parse_place(r.trim())?));
    }
    if let Some(r) = s.strip_prefix("move ") {
        return Ok(MirOperand::Move(parse_place(r.trim())?));
    }
    if let Some(r) = s.strip_prefix("const ") {
        return parse_mir_const_with_consts(r.trim(), permissive, consts);
    }
    if s.starts_with(['_', '(', '*'])
        && let Ok(place) = parse_place(s)
    {
        return Ok(MirOperand::Copy(place));
    }
    parse_mir_const_with_consts(s, permissive, consts)
}

pub(super) fn parse_mir_const_with_consts(
    s: &str,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<MirOperand, FrontendError> {
    let s = s.trim();
    if s == "()" || s.starts_with("ZeroSized:") {
        return Ok(MirOperand::ConstUnit);
    }
    match s {
        "true" => return Ok(MirOperand::ConstInt(1, ElemTy::Bool)),
        "false" => return Ok(MirOperand::ConstInt(0, ElemTy::Bool)),
        "Less" | "Ordering::Less" => return Ok(MirOperand::ConstInt(-1, ElemTy::I8)),
        "Equal" | "Ordering::Equal" => return Ok(MirOperand::ConstInt(0, ElemTy::I8)),
        "Greater" | "Ordering::Greater" => return Ok(MirOperand::ConstInt(1, ElemTy::I8)),
        _ if s.ends_with("::Ordering::Less") => return Ok(MirOperand::ConstInt(-1, ElemTy::I8)),
        _ if s.ends_with("::Ordering::Equal") => return Ok(MirOperand::ConstInt(0, ElemTy::I8)),
        _ if s.ends_with("::Ordering::Greater") => return Ok(MirOperand::ConstInt(1, ElemTy::I8)),
        _ => {}
    }
    if (s == "None" || s.ends_with("::None")) && (s == "None" || s.contains("Option")) {
        return Ok(MirOperand::ConstNone);
    }
    if s.contains("Range") && s.contains("{{") {
        let start = extract_field_int(s, "start:").unwrap_or(0);
        let end = extract_field_int(s, "end:").unwrap_or(0);
        return Ok(MirOperand::ConstRange(start, end, ElemTy::U64));
    }
    if let Some(op) = super::consts_prim::resolve_assoc_prim_const(s) {
        return Ok(op);
    }
    if let Some(ch) = s
        .strip_prefix('\'')
        .and_then(|r| r.strip_suffix('\''))
        .and_then(parse_mir_char_inner)
    {
        return Ok(MirOperand::ConstInt(i64::from(ch as u32), ElemTy::U32));
    }
    if let Some(f_s) = s.strip_suffix("_f32").or_else(|| s.strip_suffix("f32")) {
        if let Ok(f) = f_s.replace('_', "").parse::<f32>() {
            return Ok(MirOperand::ConstF32(f.to_bits()));
        }
        if f_s.starts_with(|c: char| c.is_ascii_digit() || c == '+' || c == '-') {
            return Err(FrontendError::new(format!("bad f32 const: {s}")));
        }
    }
    if let Some(f_s) = s.strip_suffix("_f64").or_else(|| s.strip_suffix("f64")) {
        if let Ok(f) = f_s.replace('_', "").parse::<f64>() {
            return Ok(MirOperand::ConstF64(f.to_bits()));
        }
        if f_s.starts_with(|c: char| c.is_ascii_digit() || c == '+' || c == '-') {
            return Err(FrontendError::new(format!("bad f64 const: {s}")));
        }
    }
    if let Some(f_s) = s.strip_suffix("_f128").or_else(|| s.strip_suffix("f128"))
        && f_s.starts_with(|c: char| c.is_ascii_digit() || c == '+' || c == '-')
    {
        return Err(FrontendError::new(format!(
            "unsupported f128 MIR constant: {s}"
        )));
    }
    if let Some((num_s, ty_s)) = s.rsplit_once('_')
        && let Some(ty) = ElemTy::from_rust_name(ty_s)
        && let Some(val) = parse_i64_lit(num_s)
    {
        return Ok(MirOperand::ConstInt(val, ty));
    }
    if let Some(val) = parse_i64_lit(s) {
        return Ok(MirOperand::ConstInt(val, ElemTy::I64));
    }
    if let Some(res) = consts.resolve(s) {
        return Ok(match res {
            ConstResolved::Scalar(val, ty) => MirOperand::ConstInt(val, ty),
            ConstResolved::Table(elem, len, bytes) => MirOperand::ConstTable(elem, len, bytes),
            ConstResolved::RangeInclusive(lo, hi, ty) => {
                let mut bytes = Vec::new();
                let _ = super::lower::const_table::encode_le_scalar(lo, ty, &mut bytes);
                let _ = super::lower::const_table::encode_le_scalar(hi, ty, &mut bytes);
                MirOperand::ConstTable(
                    ty,
                    super::lower::const_table::RANGE_INCLUSIVE_SENTINEL_LEN,
                    bytes,
                )
            }
        });
    }
    if consts.is_known_fn_item(s) {
        return Ok(MirOperand::ConstUnit);
    }
    if let Some(op) = parse_extended_mir_const(s, consts) {
        return Ok(op);
    }
    if permissive {
        Ok(MirOperand::ConstOpaque)
    } else {
        Err(FrontendError::new(format!("unsupported MIR constant: {s}")))
    }
}

fn str_ref_indirection(ty_s: &str) -> Option<bool> {
    let (mut1, inner1) = super::consts_prim::strip_ref_or_raw_ptr(ty_s)?;
    if mut1 {
        return None;
    }
    if inner1 == "str" {
        return Some(false);
    }
    let (mut2, inner2) = super::consts_prim::strip_ref_or_raw_ptr(inner1)?;
    (!mut2 && inner2 == "str").then_some(true)
}

fn parse_extended_mir_const(s: &str, consts: &MirConstEnv<'_>) -> Option<MirOperand> {
    if let Some(inner) = s
        .strip_prefix("<static(DefId(")
        .and_then(|r| r.strip_suffix("))>"))
        && let Some(alloc_id) =
            consts.static_alloc_id(inner.rsplit("::").next().unwrap_or(inner).trim())
    {
        return Some(MirOperand::ConstAlloc(alloc_id, MirTy::Opaque));
    }
    if let Some(inner) = s.strip_prefix('{').and_then(|r| r.strip_suffix('}'))
        && let Some((alloc_s, ty_s)) = split_top_level_colon(inner.trim())
        && let Some(alloc_id) = alloc_s
            .trim()
            .strip_prefix("alloc")
            .and_then(|n| n.parse().ok())
    {
        let ty_trimmed = ty_s.trim();
        if let Some(is_double_ref) = str_ref_indirection(ty_trimmed)
            && let Some(bytes) = consts.resolve_ascii_str_alloc(alloc_id, is_double_ref)
        {
            return Some(MirOperand::ConstTable(ElemTy::U8, bytes.len(), bytes));
        }
        return Some(MirOperand::ConstAlloc(alloc_id, parse_mir_ty(ty_trimmed)));
    }
    let str_lit = s.strip_prefix('b').unwrap_or(s);
    if str_lit.starts_with('"')
        && scan_string_literal_end(str_lit, 0) == str_lit.len()
        && str_lit.len() >= 2
        && let Some(bytes) = unescape_mir_bytes(&str_lit[1..str_lit.len() - 1])
    {
        return Some(MirOperand::ConstTable(ElemTy::U8, bytes.len(), bytes));
    }
    if let Some((lhs, rhs)) = split_cast_as(s) {
        let dst_s = rhs.trim().strip_suffix("(IntToInt)")?.trim();
        let dst_ty = match dst_s {
            "bool" => ElemTy::Bool,
            "char" => ElemTy::U32,
            _ => ElemTy::from_rust_name(dst_s)?,
        };
        if lhs != s
            && let Ok(MirOperand::ConstInt(val, src_ty)) =
                parse_mir_const_with_consts(lhs, false, consts)
        {
            return Some(MirOperand::ConstInt(
                dst_ty.cast_i64(src_ty.cast_i64(val)),
                dst_ty,
            ));
        }
    }
    None
}

fn unescape_mir_bytes(raw: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            continue;
        }
        let b = match chars.next()? {
            'n' => b'\n',
            'r' => b'\r',
            't' => b'\t',
            '\\' => b'\\',
            '\'' => b'\'',
            '"' => b'"',
            '0' => b'\0',
            'x' => {
                let hex = [
                    u8::try_from(chars.next()?).ok()?,
                    u8::try_from(chars.next()?).ok()?,
                ];
                u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?
            }
            _ => return None,
        };
        out.push(b);
    }
    Some(out)
}

pub(super) fn parse_place(s: &str) -> Result<MirPlace, FrontendError> {
    parse_place_depth(s, 0)
}

fn parse_place_depth(s: &str, depth: usize) -> Result<MirPlace, FrontendError> {
    if depth > 32 {
        return Err(FrontendError::new(format!(
            "MIR place recursion depth exceeded: {s}"
        )));
    }
    let mut cur = s.trim();
    while matching_outer_parens(cur)
        && let Some(inner) = cur.strip_prefix('(').and_then(|r| r.strip_suffix(')'))
    {
        cur = inner.trim();
    }
    if let Some((inner, _)) = split_top_level_colon(cur) {
        return parse_place_depth(inner.trim(), depth + 1);
    }
    if let Some((base_s, var)) = split_top_level_downcast(cur) {
        let mut p = parse_place_depth(base_s, depth + 1)?;
        p.projs.push(MirProj::Downcast(var.to_owned()));
        return Ok(p);
    }
    if let Some(open) = find_top_level_trailing_bracket(cur) {
        let base_s = cur.get(..open).unwrap_or("").trim();
        let idx_s = cur
            .strip_suffix(']')
            .and_then(|r| r.get(open + 1..))
            .unwrap_or("")
            .trim();
        let mut p = parse_place_depth(base_s, depth + 1)?;
        if let Some(id) = parse_local_id(idx_s) {
            p.projs.push(MirProj::Index(id));
            return Ok(p);
        }
        if let Some((left, _)) = idx_s.split_once(" of ")
            && let Some(cidx) = parse_i64_lit(left.trim()).map(|v| v.max(0) as usize)
        {
            p.projs.push(MirProj::ConstIndex(cidx));
            return Ok(p);
        }
        return Err(FrontendError::new(format!("unsupported index place: {s}")));
    }
    if let Some((base_s, field)) = split_top_level_field(cur) {
        let mut p = parse_place_depth(base_s, depth + 1)?;
        p.projs.push(MirProj::Field(field));
        return Ok(p);
    }
    if let Some(inner) = cur.strip_prefix('*') {
        let mut p = parse_place_depth(inner.trim(), depth + 1)?;
        p.projs.push(MirProj::Deref);
        return Ok(p);
    }
    let local = parse_local_id(cur).ok_or_else(|| FrontendError::new(format!("bad place: {s}")))?;
    Ok(MirPlace {
        local,
        projs: Vec::new(),
    })
}

fn split_top_level_at<'a>(
    s: &'a str,
    mut pred: impl FnMut(&'a str, usize, char) -> Option<(&'a str, &'a str)>,
) -> Option<(&'a str, &'a str)> {
    visit_top_level(s, false, |i, ch, d, _| {
        (d == 0).then(|| pred(s, i, ch)).flatten()
    })
}

fn split_top_level_downcast(s: &str) -> Option<(&str, &str)> {
    split_top_level_at(s, |src, i, ch| {
        (ch == ' ' && src.get(i..)?.starts_with(" as ")).then_some(())?;
        let (lhs, rhs) = (src.get(..i)?.trim(), src.get(i + 4..)?.trim());
        (!lhs.is_empty() && !rhs.is_empty() && !rhs.contains(' ')).then_some((lhs, rhs))
    })
}

fn find_top_level_trailing_bracket(s: &str) -> Option<usize> {
    if !s.ends_with(']') {
        return None;
    }
    let mut open = None;
    visit_top_level(s, false, |i, ch, prev, next| {
        if prev == 0 && next == 1 {
            open = (ch == '[').then_some(i);
        } else if prev == 1 && next == 0 && ch == ']' && i + 1 == s.len() {
            return open;
        }
        None
    })
}

fn split_top_level_field(s: &str) -> Option<(&str, usize)> {
    let mut last_dot = None;
    visit_top_level(s, false, |i, ch, d, _| {
        if ch == '.' && d == 0 {
            last_dot = Some(i);
        }
        None::<()>
    });
    let dot = last_dot?;
    Some((s.get(..dot)?.trim(), s.get(dot + 1..)?.trim().parse().ok()?))
}

pub(super) fn parse_mir_ty(s: &str) -> MirTy {
    parse_mir_ty_depth(s, 0)
}

fn scalar_or_char_ty(s: &str) -> Option<ElemTy> {
    if s == "char" {
        Some(ElemTy::U32)
    } else {
        ElemTy::from_rust_name(s)
    }
}

fn parse_slice_or_array_ty(inner: &str, mutable: bool) -> MirTy {
    if let Some((es, ls)) = super::consts_prim::split_top_level_semicolon(inner) {
        let len = parse_i64_lit(ls.trim()).map(|v| v.max(0) as usize);
        match scalar_or_char_ty(es.trim()) {
            Some(elem) => MirTy::Ref(mutable, elem, len, false),
            None => MirTy::NonScalarRef(mutable, len, false),
        }
    } else {
        match scalar_or_char_ty(inner.trim()) {
            Some(elem) => MirTy::Ref(mutable, elem, None, true),
            None => MirTy::NonScalarRef(mutable, None, true),
        }
    }
}

fn strip_any_generic<'a>(s: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    prefixes
        .iter()
        .find_map(|p| s.strip_prefix(p))
        .and_then(|r| r.strip_suffix('>'))
}

fn parse_mir_ty_depth(s: &str, depth: usize) -> MirTy {
    if depth > 32 {
        return MirTy::Opaque;
    }
    let s = s.trim();
    match s {
        "()" => return MirTy::Unit,
        "str" => {
            return MirTy::Ref(true, ElemTy::U8, None, true);
        }
        "char" => return MirTy::Scalar(ElemTy::U32),
        "std::cmp::Ordering" | "core::cmp::Ordering" | "Ordering" => {
            return MirTy::Scalar(ElemTy::I8);
        }
        _ => {}
    }
    if let Some(nz) = parse_nonzero_ty(s) {
        return MirTy::NonZero(nz);
    }
    if let Some(elem) = ElemTy::from_rust_name(s) {
        return MirTy::Scalar(elem);
    }
    if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        return parse_slice_or_array_ty(inner, true);
    }
    if let Some((mutable, target)) = super::consts_prim::strip_ref_or_raw_ptr(s) {
        if let Some(inner) = target.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            return parse_slice_or_array_ty(inner, mutable);
        }
        if target == "str" {
            return MirTy::Ref(mutable, ElemTy::U8, None, true);
        }
        return MirTy::PtrTo(mutable, Box::new(parse_mir_ty_depth(target, depth + 1)));
    }
    if let Some(inner) = strip_any_generic(s, &["std::ops::Range<", "core::ops::Range<"]) {
        return MirTy::Range(ElemTy::from_rust_name(inner.trim()).unwrap_or(ElemTy::U64));
    }
    if let Some(inner) = strip_any_generic(
        s,
        &["std::option::Option<", "core::option::Option<", "Option<"],
    ) {
        return MirTy::OptionTy(Box::new(parse_mir_ty_depth(inner, depth + 1)));
    }
    if let Some(inner) = strip_any_generic(
        s,
        &["std::result::Result<", "core::result::Result<", "Result<"],
    ) {
        let p = split_top_level_commas(inner);
        let v0 = p
            .first()
            .map_or(MirTy::Opaque, |x| parse_mir_ty_depth(x, depth + 1));
        let v1 = p
            .get(1)
            .map_or(MirTy::Opaque, |x| parse_mir_ty_depth(x, depth + 1));
        return MirTy::Either(Box::new(v0), Box::new(v1));
    }
    if let Some(inner) = strip_any_generic(
        s,
        &[
            "std::ops::ControlFlow<",
            "core::ops::ControlFlow<",
            "ControlFlow<",
        ],
    ) {
        let p = split_top_level_commas(inner);
        let (v0, v1) = if p.len() >= 2 {
            (
                parse_mir_ty_depth(p[1], depth + 1),
                parse_mir_ty_depth(p[0], depth + 1),
            )
        } else {
            (
                MirTy::Unit,
                p.first()
                    .map_or(MirTy::Opaque, |x| parse_mir_ty_depth(x, depth + 1)),
            )
        };
        return MirTy::Either(Box::new(v0), Box::new(v1));
    }
    if s.starts_with("std::slice::Iter")
        || s.starts_with("core::slice::Iter")
        || s.starts_with("std::slice::iter::Iter")
        || s.starts_with("core::slice::iter::Iter")
    {
        let elem_s = s
            .rsplit(',')
            .next()
            .unwrap_or("i32")
            .trim()
            .trim_end_matches('>');
        return MirTy::SliceIter(
            ElemTy::from_rust_name(elem_s).unwrap_or(ElemTy::I32),
            s.contains("IterMut"),
        );
    }
    if let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        return MirTy::Tuple(
            split_top_level_commas(inner)
                .into_iter()
                .map(|p| parse_mir_ty_depth(p, depth + 1))
                .collect(),
        );
    }
    MirTy::Opaque
}

fn parse_nonzero_ty(s: &str) -> Option<ElemTy> {
    let tail = s.rsplit("::").next().unwrap_or(s).trim();
    if let Some(inner) = tail
        .strip_prefix("NonZero<")
        .and_then(|r| r.strip_suffix('>'))
    {
        return ElemTy::from_rust_name(inner.trim());
    }
    match tail {
        "NonZeroU8" => Some(ElemTy::U8),
        "NonZeroU16" => Some(ElemTy::U16),
        "NonZeroU32" => Some(ElemTy::U32),
        "NonZeroU64" | "NonZeroUsize" => Some(ElemTy::U64),
        "NonZeroI8" => Some(ElemTy::I8),
        "NonZeroI16" => Some(ElemTy::I16),
        "NonZeroI32" => Some(ElemTy::I32),
        "NonZeroI64" | "NonZeroIsize" => Some(ElemTy::I64),
        _ => None,
    }
}

pub(super) fn parse_binop_name(name: &str) -> Option<MirBinOp> {
    Some(match name {
        "Add" | "AddUnchecked" | "Offset" => MirBinOp::Add,
        "Sub" | "SubUnchecked" => MirBinOp::Sub,
        "Mul" | "MulUnchecked" => MirBinOp::Mul,
        "Div" => MirBinOp::Div,
        "Rem" => MirBinOp::Rem,
        "BitAnd" => MirBinOp::BitAnd,
        "BitOr" => MirBinOp::BitOr,
        "BitXor" => MirBinOp::BitXor,
        "Shl" | "ShlUnchecked" => MirBinOp::Shl,
        "Shr" | "ShrUnchecked" => MirBinOp::Shr,
        "Eq" => MirBinOp::Eq,
        "Ne" => MirBinOp::Ne,
        "Lt" => MirBinOp::Lt,
        "Le" => MirBinOp::Le,
        "Gt" => MirBinOp::Gt,
        "Ge" => MirBinOp::Ge,
        "AddWithOverflow" => MirBinOp::AddOv,
        "SubWithOverflow" => MirBinOp::SubOv,
        "MulWithOverflow" => MirBinOp::MulOv,
        _ => return None,
    })
}

fn parse_mir_char_inner(inner: &str) -> Option<char> {
    let mut chars = inner.chars();
    let first = chars.next()?;
    if chars.next().is_none() {
        return Some(first);
    }
    match inner.strip_prefix('\\')? {
        "n" => Some('\n'),
        "r" => Some('\r'),
        "t" => Some('\t'),
        "\\" => Some('\\'),
        "'" => Some('\''),
        "\"" => Some('"'),
        "0" => Some('\0'),
        esc => {
            if let Some(hex) = esc.strip_prefix('x') {
                let b = u8::from_str_radix(hex, 16).ok()?;
                (b <= 0x7F).then_some(b as char)
            } else {
                let hex = esc.strip_prefix("u{")?.strip_suffix('}')?;
                char::from_u32(u32::from_str_radix(hex, 16).ok()?)
            }
        }
    }
}

fn scan_string_literal_end(s: &str, quote_byte_idx: usize) -> usize {
    let Some(rest) = s.get(quote_byte_idx + 1..) else {
        return s.len();
    };
    let mut esc = false;
    for (idx, ch) in rest.char_indices() {
        if esc {
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return quote_byte_idx + idx + 2;
        }
    }
    s.len()
}

fn scan_char_literal_end(s: &str, quote_byte_idx: usize) -> Option<usize> {
    let mut chars = s.get(quote_byte_idx + 1..)?.char_indices();
    let (_, first) = chars.next()?;
    if first == '\\' {
        match chars.next()?.1 {
            'u' => {
                if chars.next()?.1 != '{' {
                    return None;
                }
                let (mut cnt, mut closed) = (0usize, false);
                for (_, ch) in chars.by_ref() {
                    if ch == '}' {
                        closed = true;
                        break;
                    }
                    if !ch.is_ascii_hexdigit() || cnt >= 6 {
                        return None;
                    }
                    cnt += 1;
                }
                if !closed || cnt == 0 {
                    return None;
                }
            }
            'x' if !chars.next()?.1.is_ascii_hexdigit() || !chars.next()?.1.is_ascii_hexdigit() => {
                return None;
            }
            _ => {}
        }
    } else if matches!(first, '\'' | '\n' | '\r') {
        return None;
    }
    let (close_idx, close_ch) = chars.next()?;
    (close_ch == '\'').then_some(quote_byte_idx + close_idx + 2)
}

fn visit_top_level<R>(
    s: &str,
    track_angles: bool,
    mut f: impl FnMut(usize, char, usize, usize) -> Option<R>,
) -> Option<R> {
    let (mut depth, mut i) = (0usize, 0usize);
    while let Some(ch) = s.get(i..)?.chars().next() {
        if ch == '"' {
            i = scan_string_literal_end(s, i);
            continue;
        }
        if ch == '\''
            && let Some(end) = scan_char_literal_end(s, i)
        {
            i = end;
            continue;
        }
        let prev = depth;
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            '<' if track_angles => depth += 1,
            '>' if track_angles => depth = depth.saturating_sub(1),
            _ => {}
        }
        if let Some(res) = f(i, ch, prev, depth) {
            return Some(res);
        }
        i += ch.len_utf8();
    }
    None
}

pub(super) fn split_op_call(s: &str) -> Option<(&str, &str)> {
    let (head, rest) = s.split_once('(')?;
    let name = head.trim();
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric()))
        .then(|| Some((name, rest.strip_suffix(')')?)))
        .flatten()
}

pub(super) fn split_cast_as(s: &str) -> Option<(&str, &str)> {
    split_top_level_at(s, |src, i, ch| {
        (ch == ' ' && src.get(i..)?.starts_with(" as ")).then_some(())?;
        let lhs = src.get(..i)?.trim();
        let rhs = src.get(i + 4..)?.trim();
        (rhs.contains('(')
            || ElemTy::from_rust_name(rhs).is_some()
            || matches!(rhs, "f16" | "f128")
            || lhs.starts_with("copy ")
            || lhs.starts_with("move ")
            || lhs.starts_with("const "))
        .then_some((lhs, rhs))
    })
}

pub(super) fn split_call_arrow(s: &str) -> Option<(&str, &str)> {
    visit_top_level(s, true, |i, ch, d, _| {
        (d == 0 && ch == '-' && s.get(i..)?.starts_with("->"))
            .then(|| Some((s.get(..i)?.trim(), s.get(i + 2..)?.trim())))
            .flatten()
    })
}

fn split_top_level_single(
    s: &str,
    target: char,
    allow_zero: bool,
    valid: impl Fn(Option<char>, Option<char>) -> bool,
) -> Option<(&str, &str)> {
    split_top_level_at(s, |src, i, ch| {
        (ch == target && (allow_zero || i > 0)).then_some(())?;
        let (prev, next) = (
            src.get(..i)?.chars().next_back(),
            src.get(i + 1..)?.chars().next(),
        );
        valid(prev, next).then_some((src.get(..i)?, src.get(i + 1..)?))
    })
}

pub(super) fn split_top_level_eq(s: &str) -> Option<(&str, &str)> {
    split_top_level_single(s, '=', false, |p, n| {
        !matches!(p, Some('!' | '<' | '>')) && !matches!(n, Some('=' | '>'))
    })
}

pub(super) fn split_top_level_colon(s: &str) -> Option<(&str, &str)> {
    split_top_level_single(s, ':', true, |p, n| p != Some(':') && n != Some(':'))
}

pub(in crate::fe::mir_bridge) fn split_top_level_commas(s: &str) -> Vec<&str> {
    let (mut out, mut start) = (Vec::new(), 0usize);
    visit_top_level(s, true, |i, ch, d, _| {
        if ch == ',' && d == 0 {
            if let Some(p) = s.get(start..i) {
                out.push(p);
            }
            start = i + 1;
        }
        None::<()>
    });
    if let Some(t) = s.get(start..) {
        out.push(t);
    }
    out
}

pub(super) fn extract_balanced_parens(s: &str) -> Result<(&str, &str), FrontendError> {
    let tail = s
        .get(
            s.find('(')
                .ok_or_else(|| FrontendError::new(format!("expected '(' in {s}")))?..,
        )
        .unwrap();
    if let Some(close) = visit_top_level(tail, false, |i, ch, _, nd| {
        (ch == ')' && nd == 0).then_some(i)
    }) && let (Some(inside), Some(after)) = (tail.get(1..close), tail.get(close + 1..))
    {
        return Ok((inside, after));
    }
    Err(FrontendError::new(format!("unclosed '(' in {s}")))
}

pub(super) fn matching_outer_parens(s: &str) -> bool {
    if !s.starts_with('(') || !s.ends_with(')') {
        return false;
    }
    let (mut early, mut final_d) = (false, 0usize);
    visit_top_level(s, false, |i, ch, _, nd| {
        final_d = nd;
        if ch == ')' && nd == 0 && i + 1 < s.len() {
            early = true;
            return Some(());
        }
        None
    });
    !early && final_d == 0
}

pub(super) fn parse_local_id(s: &str) -> Option<usize> {
    s.strip_prefix('_')?.parse().ok()
}

pub(super) fn parse_bb_id(s: &str) -> Result<usize, FrontendError> {
    s.trim()
        .strip_prefix("bb")
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| FrontendError::new(format!("invalid basic block id: {s}")))
}

pub(super) fn extract_named_bb(s: &str, key: &str) -> Result<usize, FrontendError> {
    let (_, after) = s
        .split_once(key)
        .ok_or_else(|| FrontendError::new(format!("missing `{key}` in `{s}`")))?;
    let rest = after.trim();
    parse_bb_id(
        &rest[..rest
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(rest.len())],
    )
}

fn extract_field_int(s: &str, key: &str) -> Option<i64> {
    let rest = s.split_once(key)?.1.trim();
    let tok = rest[..rest.find([',', '}']).unwrap_or(rest.len())].trim();
    parse_i64_lit(tok.rsplit_once('_').map_or(tok, |(n, _)| n))
}

pub(super) fn collect_line_field_hints(line: &str, out: &mut Vec<MirFieldHint>) {
    let mut i = 0usize;
    while let Some(rest) = line.get(i..) {
        let Some(ch) = rest.chars().next() else { break };
        if ch == '"' {
            i = scan_string_literal_end(line, i);
            continue;
        }
        if ch == '\''
            && let Some(end) = scan_char_literal_end(line, i)
        {
            i = end;
            continue;
        }
        if ch == '('
            && let Ok((inside, _)) = extract_balanced_parens(rest)
            && let Some((lhs, ty_s)) = split_top_level_colon(inside.trim())
            && let Ok(place) = parse_place(lhs.trim())
            && matches!(place.projs.last(), Some(MirProj::Field(_)))
            && !place.projs.iter().any(|p| {
                matches!(
                    p,
                    MirProj::Downcast(_) | MirProj::Index(_) | MirProj::ConstIndex(_)
                )
            })
        {
            out.push(MirFieldHint {
                place,
                ty: parse_mir_ty(ty_s.trim()),
            });
        }
        i += ch.len_utf8();
    }
}

fn parse_alloc_header(t: &str) -> Option<(usize, Option<usize>)> {
    let (id_s, meta) = t
        .strip_prefix("alloc")
        .filter(|_| t.ends_with('{'))
        .and_then(|r| r.split_once('('))?;
    let alloc_id = id_s.trim().parse::<usize>().ok()?;
    let exp_sz = meta
        .split("size:")
        .nth(1)
        .and_then(|s| s.split([',', ')']).next())
        .and_then(|n| n.trim().parse::<usize>().ok());
    Some((alloc_id, exp_sz))
}

fn alloc_line_payload(bl: &str) -> &str {
    let sep = if bl.contains('\u{2502}') {
        '\u{2502}'
    } else {
        '|'
    };
    let mut parts = bl.split(sep);
    let first = parts.next().unwrap_or("");
    match (parts.next(), parts.next()) {
        (Some(mid), Some(_)) => mid,
        (Some(sec), None) if first.trim_start().starts_with("0x") => sec,
        _ => first,
    }
}

fn parse_str_ptr_line(bl: &str) -> Option<(usize, usize)> {
    let mid = alloc_line_payload(bl);
    let (lo, hi) = (mid.find('\u{257e}')?, mid.find('\u{257c}')?);
    if hi <= lo {
        return None;
    }
    let ptr_tok = mid[lo + '\u{257e}'.len_utf8()..hi].trim_matches(['\u{2500}', ' ']);
    let target_s = ptr_tok.strip_prefix("alloc")?;
    let target_num = target_s
        .strip_suffix("<imm>")
        .or_else(|| target_s.strip_suffix("<mut>"))
        .unwrap_or(target_s);
    if target_num.is_empty() || !target_num.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let target_id = target_num.parse::<usize>().ok()?;
    let mut len_bytes = [0u8; 8];
    let mut n = 0usize;
    for tok in mid[hi + '\u{257c}'.len_utf8()..].split_whitespace() {
        if n >= 8 || tok.len() != 2 || !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        len_bytes[n] = u8::from_str_radix(tok, 16).ok()?;
        n += 1;
    }
    (n == 8)
        .then(|| usize::try_from(u64::from_le_bytes(len_bytes)).ok())
        .flatten()
        .map(|len| (target_id, len))
}

pub(super) fn parse_str_ptr_allocs(
    lines: &[&str],
    out: &mut BTreeMap<usize, Option<(usize, usize)>>,
) {
    let mut i = 0usize;
    while i < lines.len() {
        let Some((alloc_id, exp_sz)) = parse_alloc_header(lines[i].trim()) else {
            i += 1;
            continue;
        };
        i += 1;
        let (mut found, mut invalid, mut seen) = (None, exp_sz != Some(16), 0usize);
        while i < lines.len() {
            let bl = lines[i].trim();
            i += 1;
            if bl == "}" {
                break;
            }
            if !invalid && !bl.is_empty() {
                seen += 1;
                if seen == 1 {
                    found = parse_str_ptr_line(bl);
                }
                if seen > 1 || found.is_none() {
                    invalid = true;
                }
            }
        }
        if !invalid && let Some(entry) = found {
            out.entry(alloc_id)
                .and_modify(|cur| {
                    if *cur != Some(entry) {
                        *cur = None;
                    }
                })
                .or_insert(Some(entry));
        } else if out.contains_key(&alloc_id) {
            out.insert(alloc_id, None);
        }
    }
}

pub(super) fn parse_trailing_allocs(
    lines: &[&str],
    start_idx: usize,
    out: &mut BTreeMap<usize, Vec<u8>>,
) -> usize {
    let mut i = start_idx;
    while i < lines.len() {
        let t = lines[i].trim();
        if t.is_empty() || (t.starts_with("//") && t != "// MIR FOR CTFE") {
            i += 1;
            continue;
        }
        let Some((alloc_id, exp_sz)) = parse_alloc_header(t) else {
            break;
        };
        i += 1;
        let (mut bytes, mut valid) = (Vec::new(), exp_sz.is_some_and(|sz| sz > 0 && sz <= 4096));
        while i < lines.len() {
            let bl = lines[i].trim();
            i += 1;
            if bl == "}" {
                break;
            }
            if !valid {
                continue;
            }
            if bl.contains("__") || bl.contains('\u{257c}') {
                valid = false;
                continue;
            }
            for tok in alloc_line_payload(bl).split_whitespace() {
                if tok.len() == 2
                    && tok.bytes().all(|b| b.is_ascii_hexdigit())
                    && let Ok(b) = u8::from_str_radix(tok, 16)
                {
                    bytes.push(b);
                } else {
                    valid = false;
                    break;
                }
            }
        }
        if valid && exp_sz == Some(bytes.len()) {
            out.insert(alloc_id, bytes);
        }
    }
    i
}
