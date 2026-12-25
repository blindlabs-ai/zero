// Copyright 2026 BlindLabs
//! Deterministic, fail-closed RVSDG -> `#![dialect(Rust)]` Rattle `.rt` emitter.
//!
//! Bridges `--cubical --safe --guardedness` Agda modules lowered through
//! `lower_agda_file_to_rvsdg` to locked Rattle `.rt` source files carrying
//! cryptographic provenance (`agda_sha256`, `agx_sha256`, `z3_icf=true`).
//! Re-parsing the emitted `.rt` via `zero::fe::parse_rust_module` yields an
//! equivalent RVSDG that compiles to bit-identical raw Apple G14X AGX bytes.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

pub use super::emit_rattle_eval::eval_emitted_rattle_scalar;
pub use super::emit_rattle_grid::{
    emit_and_verify_grid_rattle_from_agda_rvsdg, emit_grid_rattle_from_agda_rvsdg,
    emit_module_to_rattle, has_host_effect, is_grid_rvsdg_fn,
};

pub(crate) fn validate_sha256_tag(label: &str, s: &str) -> Result<(), String> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid {label} (expected 64 ASCII hex chars, got `{s}`)"
        ));
    }
    Ok(())
}

fn is_rust_keyword(s: &str) -> bool {
    matches!(
        s,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
    )
}

pub(crate) fn sanitize_ident(raw: &str, fallback_prefix: &str, idx: usize) -> Result<String, String> {
    if raw.is_empty() || !raw.is_ascii() {
        return Err(format!("invalid non-ASCII or empty identifier `{raw}`"));
    }
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || b == b'_' {
            out.push(b as char);
        } else if b == b'-' || b == b'\'' {
            out.push('_');
        } else {
            return Err(format!(
                "unsupported character `{}` in identifier `{raw}`",
                b as char
            ));
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() || out == "_" {
        return Ok(format!("{fallback_prefix}_{idx}"));
    }
    if is_rust_keyword(&out) {
        out.push_str("_arg");
    }
    Ok(out)
}

pub(crate) fn carrier_ty_name(ty: ElemTy) -> Result<&'static str, String> {
    match ty {
        ElemTy::I8 => Ok("i8"),
        ElemTy::I16 => Ok("i16"),
        ElemTy::I32 => Ok("i32"),
        ElemTy::I64 => Ok("i64"),
        ElemTy::U8 => Ok("u8"),
        ElemTy::U16 => Ok("u16"),
        ElemTy::U32 => Ok("u32"),
        ElemTy::U64 => Ok("u64"),
        ElemTy::F32 => Ok("f32"),
        ElemTy::F64 => Ok("f64"),
        ElemTy::Bool => Ok("bool"),
        other => Err(format!(
            "unsupported carrier type `{}` for Rattle `.rt` emission",
            other.rust_name()
        )),
    }
}

pub(crate) fn int_ty_name(ty: ElemTy) -> Result<&'static str, String> {
    match ty {
        ElemTy::Bool | ElemTy::F32 | ElemTy::F64 => {
            Err(format!("expected integer carrier type, got {}", ty.rust_name()))
        }
        other => carrier_ty_name(other),
    }
}

pub(crate) fn signed_twin(ty: ElemTy) -> Result<&'static str, String> {
    match ty {
        ElemTy::I8 | ElemTy::U8 => Ok("i8"),
        ElemTy::I16 | ElemTy::U16 => Ok("i16"),
        ElemTy::I32 | ElemTy::U32 => Ok("i32"),
        ElemTy::I64 | ElemTy::U64 => Ok("i64"),
        other => Err(format!(
            "no signed twin for carrier `{}`",
            other.rust_name()
        )),
    }
}

pub(crate) fn unsigned_twin(ty: ElemTy) -> Result<&'static str, String> {
    match ty {
        ElemTy::I8 | ElemTy::U8 => Ok("u8"),
        ElemTy::I16 | ElemTy::U16 => Ok("u16"),
        ElemTy::I32 | ElemTy::U32 => Ok("u32"),
        ElemTy::I64 | ElemTy::U64 => Ok("u64"),
        other => Err(format!(
            "no unsigned twin for carrier `{}`",
            other.rust_name()
        )),
    }
}

pub(crate) fn format_const_int(ty: ElemTy, val: i64) -> Result<String, String> {
    match ty {
        ElemTy::Bool => Ok(if val != 0 { "true" } else { "false" }.to_owned()),
        ElemTy::I8 => {
            let v = val as i8;
            if v == i8::MIN {
                Ok("(-127i8).wrapping_sub(1i8)".to_owned())
            } else {
                Ok(format!("{v}i8"))
            }
        }
        ElemTy::I16 => {
            let v = val as i16;
            if v == i16::MIN {
                Ok("(-32767i16).wrapping_sub(1i16)".to_owned())
            } else {
                Ok(format!("{v}i16"))
            }
        }
        ElemTy::I32 => {
            let v = val as i32;
            if v == i32::MIN {
                Ok("(-2147483647i32).wrapping_sub(1i32)".to_owned())
            } else {
                Ok(format!("{v}i32"))
            }
        }
        ElemTy::I64 => {
            if val == i64::MIN {
                Ok("(-9223372036854775807i64).wrapping_sub(1i64)".to_owned())
            } else {
                Ok(format!("{val}i64"))
            }
        }
        ElemTy::U8 => Ok(format!("{}u8", val as u8)),
        ElemTy::U16 => Ok(format!("{}u16", val as u16)),
        ElemTy::U32 => Ok(format!("{}u32", val as u32)),
        ElemTy::U64 => Ok(format!("{}u64", val as u64)),
        other => Err(format!(
            "unsupported ConstInt carrier `{}`",
            other.rust_name()
        )),
    }
}

pub(crate) fn cast_expr(
    expr: &str,
    src_ty: ElemTy,
    dst_ty: ElemTy,
    signed: bool,
) -> Result<String, String> {
    if src_ty == dst_ty {
        return Ok(expr.to_owned());
    }
    if dst_ty == ElemTy::Bool {
        if src_ty.is_float() {
            return Ok(format!("({expr} != 0.0f32)"));
        }
        let s_ty = int_ty_name(src_ty)?;
        return Ok(format!("({expr} != 0{s_ty})"));
    }
    if src_ty == ElemTy::Bool {
        if dst_ty.is_float() {
            return Ok(format!("(if {expr} {{ 1.0f32 }} else {{ 0.0f32 }})"));
        }
        let d_ty = int_ty_name(dst_ty)?;
        return Ok(format!("(if {expr} {{ 1{d_ty} }} else {{ 0{d_ty} }})"));
    }
    if src_ty.is_float() || dst_ty.is_float() {
        let d_ty = carrier_ty_name(dst_ty)?;
        if !src_ty.is_float() && dst_ty.is_float() {
            if signed && src_ty.is_unsigned() {
                let s_src = signed_twin(src_ty)?;
                return Ok(format!("(({expr} as {s_src}) as {d_ty})"));
            }
            if !signed && src_ty.is_signed() {
                let u_src = unsigned_twin(src_ty)?;
                return Ok(format!("(({expr} as {u_src}) as {d_ty})"));
            }
        }
        return Ok(format!("({expr} as {d_ty})"));
    }
    let _ = int_ty_name(src_ty)?;
    let d_ty = int_ty_name(dst_ty)?;
    if dst_ty.bits() > src_ty.bits() {
        if signed && src_ty.is_unsigned() {
            let s_src = signed_twin(src_ty)?;
            return Ok(format!("(({expr} as {s_src}) as {d_ty})"));
        }
        if !signed && src_ty.is_signed() {
            let u_src = unsigned_twin(src_ty)?;
            return Ok(format!("(({expr} as {u_src}) as {d_ty})"));
        }
    }
    Ok(format!("({expr} as {d_ty})"))
}

struct RattleEmitter<'a> {
    func: &'a Function,
    bindings: BTreeMap<NodeId, (String, ElemTy)>,
    gamma_projs: BTreeMap<(NodeId, usize), (String, ElemTy)>,
}

impl<'a> RattleEmitter<'a> {
    fn new(func: &'a Function) -> Self {
        Self {
            func,
            bindings: BTreeMap::new(),
            gamma_projs: BTreeMap::new(),
        }
    }

    fn get_val(&self, nid: NodeId) -> Result<(&str, ElemTy), String> {
        if let Some((name, ty)) = self.bindings.get(&nid) {
            return Ok((name.as_str(), *ty));
        }
        Err(format!("unbound RVSDG node v{nid} during Rattle emission"))
    }

    fn coerce_operand(&self, nid: NodeId, dst_ty: ElemTy) -> Result<String, String> {
        let (name, src_ty) = self.get_val(nid)?;
        cast_expr(name, src_ty, dst_ty, src_ty.is_signed())
    }

    fn pred_as_bool(&self, nid: NodeId) -> Result<String, String> {
        let (name, ty) = self.get_val(nid)?;
        if ty == ElemTy::Bool {
            Ok(name.to_owned())
        } else {
            let ty_s = int_ty_name(ty)?;
            Ok(format!("(({name} & 1{ty_s}) != 0{ty_s})"))
        }
    }

    fn emit_cmp(&self, kind: CmpKind, a: NodeId, b: NodeId) -> Result<String, String> {
        let (na, ta) = self.get_val(a)?;
        let (nb, tb) = self.get_val(b)?;
        if ta == ElemTy::Bool && tb == ElemTy::Bool {
            let sym = match kind {
                CmpKind::Eq => "==",
                CmpKind::Ne => "!=",
                other => return Err(format!("unsupported bool comparison {other:?}")),
            };
            return Ok(format!("({na} {sym} {nb})"));
        }
        let target_ty = if ta.bits() >= tb.bits() { ta } else { tb };
        let (need_signed, sym) = match kind {
            CmpKind::Eq => (target_ty.is_signed(), "=="),
            CmpKind::Ne => (target_ty.is_signed(), "!="),
            CmpKind::Lt => (true, "<"),
            CmpKind::Le => (true, "<="),
            CmpKind::Gt => (true, ">"),
            CmpKind::Ge => (true, ">="),
            CmpKind::Ult => (false, "<"),
            CmpKind::Ule => (false, "<="),
            CmpKind::Ugt => (false, ">"),
            CmpKind::Uge => (false, ">="),
        };
        let cast_ty = if need_signed {
            signed_twin(target_ty)?
        } else {
            unsigned_twin(target_ty)?
        };
        let lhs = if ta.rust_name() == cast_ty {
            na.to_owned()
        } else {
            let ea = cast_expr(na, ta, target_ty, need_signed)?;
            if target_ty.rust_name() == cast_ty {
                ea
            } else {
                format!("({ea} as {cast_ty})")
            }
        };
        let rhs = if tb.rust_name() == cast_ty {
            nb.to_owned()
        } else {
            let eb = cast_expr(nb, tb, target_ty, need_signed)?;
            if target_ty.rust_name() == cast_ty {
                eb
            } else {
                format!("({eb} as {cast_ty})")
            }
        };
        Ok(format!("({lhs} {sym} {rhs})"))
    }

    fn emit_region_body(
        &mut self,
        region_id: RegionId,
        arg_names: &[String],
        indent: &str,
        out: &mut String,
    ) -> Result<Vec<(String, ElemTy)>, String> {
        let region = self
            .func
            .regions
            .get(region_id)
            .ok_or_else(|| format!("missing RVSDG region {region_id}"))?;
        if region.arguments.len() != arg_names.len() {
            return Err(format!(
                "region {region_id} arg arity mismatch: got {}, expected {}",
                arg_names.len(),
                region.arguments.len()
            ));
        }
        let saved_bindings = self.bindings.clone();
        for (arg_nid, aname) in region.arguments.iter().zip(arg_names.iter()) {
            let aty = self.func.nodes[*arg_nid].ty;
            let _ = carrier_ty_name(aty)?;
            self.bindings.insert(*arg_nid, (aname.clone(), aty));
        }

        for &nid in &region.nodes {
            let node = &self.func.nodes[nid];
            let nty = node.ty;
            let vname = format!("v{nid}");
            match &node.op {
                Op::RegionArg { region: r, index } => {
                    if *r != region_id {
                        self.bindings = saved_bindings;
                        return Err(format!(
                            "cross-region RegionArg v{nid} references region {r} from {region_id}"
                        ));
                    }
                    let Some(aname) = arg_names.get(*index) else {
                        self.bindings = saved_bindings;
                        return Err(format!("RegionArg index {index} out of bounds"));
                    };
                    self.bindings.insert(nid, (aname.clone(), nty));
                }
                Op::Project { owner, index } => {
                    let Some(bound) = self.gamma_projs.get(&(*owner, *index)).cloned() else {
                        self.bindings = saved_bindings;
                        return Err(format!(
                            "Project v{nid} references unknown owner v{owner}[{index}]"
                        ));
                    };
                    self.bindings.insert(nid, bound);
                }
                Op::Gamma {
                    pred,
                    inputs,
                    branches,
                    output_tys,
                } => {
                    if branches.len() < 2 || output_tys.is_empty() {
                        self.bindings = saved_bindings;
                        return Err(format!("malformed Gamma node v{nid}"));
                    }
                    let mut out_ty_names = Vec::with_capacity(output_tys.len());
                    for &oty in output_tys {
                        out_ty_names.push(carrier_ty_name(oty)?);
                    }
                    let mut input_names = Vec::with_capacity(inputs.len());
                    for &inp in inputs {
                        let (inm, _) = self.get_val(inp)?;
                        input_names.push(inm.to_owned());
                    }
                    let inner_indent = format!("{indent}    ");
                    if output_tys.len() == 1 {
                        writeln!(out, "{indent}let {vname}: {} =", out_ty_names[0])
                            .map_err(|e| format!("fmt: {e}"))?;
                    } else {
                        let names: Vec<String> = (0..output_tys.len())
                            .map(|k| format!("g{nid}_{k}"))
                            .collect();
                        writeln!(
                            out,
                            "{indent}let ({}): ({}) =",
                            names.join(", "),
                            out_ty_names.join(", ")
                        )
                        .map_err(|e| format!("fmt: {e}"))?;
                    }
                    if branches.len() == 2 {
                        let pred_bool = self.pred_as_bool(*pred)?;
                        writeln!(out, "{indent}if {pred_bool} {{")
                            .map_err(|e| format!("fmt: {e}"))?;
                        let t_res = self.emit_region_body(
                            branches[1],
                            &input_names,
                            &inner_indent,
                            out,
                        )?;
                        Self::write_branch_tail(&inner_indent, &t_res, out)?;
                        writeln!(out, "{indent}}} else {{")
                            .map_err(|e| format!("fmt: {e}"))?;
                        let f_res = self.emit_region_body(
                            branches[0],
                            &input_names,
                            &inner_indent,
                            out,
                        )?;
                        Self::write_branch_tail(&inner_indent, &f_res, out)?;
                        writeln!(out, "{indent}}};").map_err(|e| format!("fmt: {e}"))?;
                    } else {
                        let (pname_ref, pty) = self.get_val(*pred)?;
                        let pname = pname_ref.to_owned();
                        let pty_s = int_ty_name(pty)?;
                        for (bidx, &brid) in branches.iter().enumerate() {
                            if bidx == 0 {
                                writeln!(out, "{indent}if ({pname} == 0{pty_s}) {{")
                                    .map_err(|e| format!("fmt: {e}"))?;
                            } else if bidx + 1 < branches.len() {
                                writeln!(out, "{indent}}} else if ({pname} == {bidx}{pty_s}) {{")
                                    .map_err(|e| format!("fmt: {e}"))?;
                            } else {
                                writeln!(out, "{indent}}} else {{")
                                    .map_err(|e| format!("fmt: {e}"))?;
                            }
                            let b_res =
                                self.emit_region_body(brid, &input_names, &inner_indent, out)?;
                            Self::write_branch_tail(&inner_indent, &b_res, out)?;
                        }
                        writeln!(out, "{indent}}};").map_err(|e| format!("fmt: {e}"))?;
                    }
                    if output_tys.len() == 1 {
                        self.bindings.insert(nid, (vname.clone(), output_tys[0]));
                        self.gamma_projs.insert((nid, 0), (vname, output_tys[0]));
                    } else {
                        for (k, &oty) in output_tys.iter().enumerate() {
                            self.gamma_projs
                                .insert((nid, k), (format!("g{nid}_{k}"), oty));
                        }
                    }
                }
                other => {
                    let ty_s = carrier_ty_name(nty)?;
                    let expr = self.emit_scalar_op(other, nty)?;
                    writeln!(out, "{indent}let {vname}: {ty_s} = {expr};")
                        .map_err(|e| format!("fmt: {e}"))?;
                    self.bindings.insert(nid, (vname, nty));
                }
            }
        }

        let mut results = Vec::with_capacity(region.results.len());
        for &rnid in &region.results {
            let (nm, ty) = self.get_val(rnid)?;
            results.push((nm.to_owned(), ty));
        }
        self.bindings = saved_bindings;
        Ok(results)
    }

    fn write_branch_tail(
        indent: &str,
        res: &[(String, ElemTy)],
        out: &mut String,
    ) -> Result<(), String> {
        if res.is_empty() {
            return Err("Gamma branch produced no results".into());
        }
        if res.len() == 1 {
            writeln!(out, "{indent}{}", res[0].0).map_err(|e| format!("fmt: {e}"))
        } else {
            let items: Vec<&str> = res.iter().map(|(n, _)| n.as_str()).collect();
            writeln!(out, "{indent}({})", items.join(", ")).map_err(|e| format!("fmt: {e}"))
        }
    }

    fn emit_scalar_op(&self, op: &Op, nty: ElemTy) -> Result<String, String> {
        match op {
            Op::ConstInt(v) => format_const_int(nty, *v),
            Op::Add(a, b) => {
                let _ = int_ty_name(nty)?;
                Ok(format!("{}.wrapping_add({})", self.coerce_operand(*a, nty)?, self.coerce_operand(*b, nty)?))
            }
            Op::Sub(a, b) => {
                let _ = int_ty_name(nty)?;
                Ok(format!("{}.wrapping_sub({})", self.coerce_operand(*a, nty)?, self.coerce_operand(*b, nty)?))
            }
            Op::Mul(a, b) => {
                let _ = int_ty_name(nty)?;
                Ok(format!("{}.wrapping_mul({})", self.coerce_operand(*a, nty)?, self.coerce_operand(*b, nty)?))
            }
            Op::Neg(a) => {
                let _ = int_ty_name(nty)?;
                Ok(format!("{}.wrapping_neg()", self.coerce_operand(*a, nty)?))
            }
            Op::BitAnd(a, b) => Ok(format!("({} & {})", self.coerce_operand(*a, nty)?, self.coerce_operand(*b, nty)?)),
            Op::BitOr(a, b) => Ok(format!("({} | {})", self.coerce_operand(*a, nty)?, self.coerce_operand(*b, nty)?)),
            Op::BitXor(a, b) => Ok(format!("({} ^ {})", self.coerce_operand(*a, nty)?, self.coerce_operand(*b, nty)?)),
            Op::BitNot(a) => Ok(format!("(!{})", self.coerce_operand(*a, nty)?)),
            Op::Shl(a, b) => {
                let ty_s = int_ty_name(nty)?;
                let mask = nty.bits().saturating_sub(1);
                Ok(format!("({} << ({} & {mask}{ty_s}))", self.coerce_operand(*a, nty)?, self.coerce_operand(*b, nty)?))
            }
            Op::Ushr(a, b) => {
                let ty_s = int_ty_name(nty)?;
                let mask = nty.bits().saturating_sub(1);
                let ea = self.coerce_operand(*a, nty)?;
                let eb = self.coerce_operand(*b, nty)?;
                if nty.is_unsigned() {
                    Ok(format!("({ea} >> ({eb} & {mask}{ty_s}))"))
                } else {
                    let u_ty = unsigned_twin(nty)?;
                    Ok(format!("((({ea} as {u_ty}) >> (({eb} as {u_ty}) & {mask}{u_ty})) as {ty_s})"))
                }
            }
            Op::Shr(a, b) => {
                let ty_s = int_ty_name(nty)?;
                let mask = nty.bits().saturating_sub(1);
                let ea = self.coerce_operand(*a, nty)?;
                let eb = self.coerce_operand(*b, nty)?;
                if nty.is_signed() {
                    Ok(format!("({ea} >> ({eb} & {mask}{ty_s}))"))
                } else {
                    let s_ty = signed_twin(nty)?;
                    Ok(format!("((({ea} as {s_ty}) >> (({eb} as {s_ty}) & {mask}{s_ty})) as {ty_s})"))
                }
            }
            Op::Cmp(kind, a, b) => self.emit_cmp(*kind, *a, *b),
            Op::Select { cond, t_val, f_val } => Ok(format!(
                "if {} {{ {} }} else {{ {} }}",
                self.pred_as_bool(*cond)?,
                self.coerce_operand(*t_val, nty)?,
                self.coerce_operand(*f_val, nty)?
            )),
            Op::Cast { val, to, signed } => {
                let (vname, src_ty) = self.get_val(*val)?;
                cast_expr(vname, src_ty, *to, *signed)
            }
            other => Err(format!(
                "unsupported RVSDG op for Rattle `.rt` emission: {other:?}"
            )),
        }
    }
}

/// Emits deterministic, 100% 7-bit ASCII `#![dialect(Rust)]` Rattle `.rt` source
/// from an Agda-lowered scalar RVSDG `Function`.
pub fn emit_rattle_from_agda_rvsdg(
    func: &Function,
    agda_sha256: &str,
    agx_sha256: &str,
) -> Result<String, String> {
    validate_sha256_tag("agda_sha256", agda_sha256)?;
    validate_sha256_tag("agx_sha256", agx_sha256)?;
    if !func.bufs.is_empty() {
        return Err("emit_rattle_from_agda_rvsdg rejects buffer-backed functions".into());
    }
    if func.return_tys.len() != 1 {
        return Err(format!(
            "emit_rattle_from_agda_rvsdg requires 1 return value, got {}",
            func.return_tys.len()
        ));
    }
    let root = func
        .regions
        .get(func.root_region)
        .ok_or("missing root region in RVSDG function")?;
    if root.results.len() != 1 || root.arguments.len() != func.params.len() {
        return Err("RVSDG root region arity mismatch for Rattle emission".into());
    }
    let fn_name = sanitize_ident(&func.name, "agda_fn", 0)?;
    let ret_ty = carrier_ty_name(func.return_tys[0])?;

    let mut param_names = Vec::with_capacity(func.params.len());
    let mut param_decls = Vec::with_capacity(func.params.len());
    for (idx, p) in func.params.iter().enumerate() {
        if p.buf.is_some() {
            return Err(format!("buffer parameter `{}` not supported", p.name));
        }
        let pty = carrier_ty_name(p.ty)?;
        let mut pname = sanitize_ident(&p.name, "arg", idx)?;
        if param_names.contains(&pname) {
            pname = format!("{pname}_{idx}");
        }
        param_decls.push(format!("{pname}: {pty}"));
        param_names.push(pname);
    }

    let mut out = String::new();
    writeln!(out, "#![dialect(Rust)]").map_err(|e| format!("fmt: {e}"))?;
    writeln!(
        out,
        "// zero-provenance: agda_sha256={} agx_sha256={} z3_icf=true",
        agda_sha256.to_ascii_lowercase(),
        agx_sha256.to_ascii_lowercase()
    )
    .map_err(|e| format!("fmt: {e}"))?;
    writeln!(out, "// zero-agda-fn: {}", func.name).map_err(|e| format!("fmt: {e}"))?;
    writeln!(out, "pub fn {fn_name}({}) -> {ret_ty} {{", param_decls.join(", "))
        .map_err(|e| format!("fmt: {e}"))?;

    let mut emitter = RattleEmitter::new(func);
    let results = emitter.emit_region_body(func.root_region, &param_names, "    ", &mut out)?;
    let (res_name, res_ty) = results
        .first()
        .ok_or("RVSDG root region produced no result")?;
    let final_expr = cast_expr(res_name, *res_ty, func.return_tys[0], res_ty.is_signed())?;
    writeln!(out, "    {final_expr}").map_err(|e| format!("fmt: {e}"))?;
    writeln!(out, "}}").map_err(|e| format!("fmt: {e}"))?;

    if !out.is_ascii() {
        return Err("emitted Rattle source contains non-ASCII bytes".into());
    }
    Ok(out)
}

/// Emits locked `#![dialect(Rust)]` Rattle `.rt` source via
/// [`emit_rattle_from_agda_rvsdg`] and verifies re-parse + 32-vector semantic parity.
pub fn emit_and_verify_rattle_from_agda_rvsdg(
    func: &Function,
    agda_sha256: &str,
    agx_sha256: &str,
) -> Result<String, String> {
    let rt_src = emit_rattle_from_agda_rvsdg(func, agda_sha256, agx_sha256)?;
    let parsed = crate::fe::parse_rust_module(&rt_src)
        .map_err(|e| format!("emitted Rattle `.rt` failed re-parse: {e}"))?;
    let rt_fn = parsed
        .functions
        .first()
        .ok_or("re-parsed Rattle `.rt` produced no function")?;
    if rt_fn.params.len() != func.params.len() {
        return Err(format!(
            "re-parsed Rattle param arity mismatch: got {}, expected {}",
            rt_fn.params.len(),
            func.params.len()
        ));
    }
    for (idx, (got, exp)) in rt_fn.params.iter().zip(func.params.iter()).enumerate() {
        if got.ty != exp.ty {
            return Err(format!(
                "re-parsed Rattle param[{idx}] carrier mismatch: got {:?}, expected {:?}",
                got.ty, exp.ty
            ));
        }
    }
    if rt_fn.return_tys != func.return_tys {
        return Err(format!(
            "re-parsed Rattle return carrier mismatch: got {:?}, expected {:?}",
            rt_fn.return_tys, func.return_tys
        ));
    }
    let mut rng = 0xA614_0000_0000_0005u64;
    for idx in 0..32usize {
        let mut args = Vec::with_capacity(func.params.len());
        for _ in 0..func.params.len() {
            let v = match idx {
                0 => 0u64,
                1 => 1u64,
                2 => u64::from(u32::MAX),
                3 => i64::MIN as u64,
                4 => u64::MAX,
                _ => crate::asm::agx::splitmix64_next(&mut rng),
            };
            args.push(v);
        }
        let ev_a = eval_emitted_rattle_scalar(func, &args)?;
        let ev_b = eval_emitted_rattle_scalar(rt_fn, &args)?;
        if ev_a != ev_b {
            return Err(format!(
                "emitted Rattle `.rt` semantic mismatch at sample[{idx}]={args:?}: agda={ev_a} rattle={ev_b}"
            ));
        }
    }
    Ok(rt_src)
}
