//! Textual `rustc --emit=mir` parser for functions, locals, statements, and terminators.

use std::collections::BTreeMap;

use super::consts::MirConstEnv;
use super::parse_place::{
    collect_line_field_hints, extract_balanced_parens, extract_named_bb, parse_bb_id,
    parse_local_id, parse_mir_ty, parse_operand_with_consts, parse_place, parse_trailing_allocs,
    split_call_arrow, split_cast_as, split_op_call, split_top_level_colon, split_top_level_commas,
    split_top_level_eq,
};
use super::{
    MirBlock, MirFieldHint, MirFn, MirLocalDecl, MirOperand, MirPlace, MirRvalue, MirStmt, MirTerm,
};
use crate::fe::{FrontendError, parse_i64_lit};
use crate::ir::ElemTy;

pub(super) fn record_file_alloc(
    file_allocs: &mut BTreeMap<usize, Option<Vec<u8>>>,
    id: usize,
    bytes: &[u8],
) {
    file_allocs
        .entry(id)
        .and_modify(|s| {
            if s.as_deref() != Some(bytes) {
                *s = None;
            }
        })
        .or_insert_with(|| Some(bytes.to_vec()));
}

pub(super) fn parse_all_mir_functions(
    text: &str,
    permissive: bool,
) -> Result<Vec<MirFn>, FrontendError> {
    let consts = MirConstEnv::from_mir_text(text);
    let lines: Vec<&str> = text.lines().collect();
    let (mut i, mut fns, mut skip_ctfe) = (0usize, Vec::new(), false);
    let mut last_err: Option<FrontendError> = None;
    let mut file_allocs: BTreeMap<usize, Option<Vec<u8>>> = BTreeMap::new();
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed == "// MIR FOR CTFE" {
            skip_ctfe = true;
            i += 1;
            continue;
        }
        if line.starts_with("const ") && trimmed.ends_with('{') {
            skip_ctfe = false;
            i = skip_braced_block(&lines, i);
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("fn ") {
            if skip_ctfe {
                skip_ctfe = false;
                i = skip_braced_block(&lines, i);
                continue;
            }
            match parse_one_mir_fn_with_consts(&lines, i, rest, permissive, &consts) {
                Ok(Some((mut mir_fn, next_i))) => {
                    let after = parse_trailing_allocs(&lines, next_i, &mut mir_fn.allocs);
                    for (&id, bytes) in &mir_fn.allocs {
                        record_file_alloc(&mut file_allocs, id, bytes);
                    }
                    super::lower::struct_scalar::scalarize_mir_fn_locals(&mut mir_fn);
                    fns.push(mir_fn);
                    i = after;
                    continue;
                }
                Ok(None) => {}
                Err(e) if !permissive => return Err(e),
                Err(e) => {
                    if last_err.is_none() {
                        last_err = Some(e);
                    }
                    i = skip_braced_block(&lines, i);
                    continue;
                }
            }
        } else if trimmed.starts_with("alloc") {
            let mut orphan = BTreeMap::new();
            let after = parse_trailing_allocs(&lines, i, &mut orphan);
            if after > i {
                skip_ctfe = false;
                for (&id, bytes) in &orphan {
                    record_file_alloc(&mut file_allocs, id, bytes);
                }
                i = after;
                continue;
            }
        } else if !trimmed.is_empty() && !trimmed.starts_with("//") {
            skip_ctfe = false;
        }
        i += 1;
    }
    super::lower::struct_scalar::propagate_crate_struct_schemas(&mut fns);
    for mir_fn in &mut fns {
        for (&id, maybe_bytes) in &file_allocs {
            if let Some(bytes) = maybe_bytes {
                mir_fn.allocs.entry(id).or_insert_with(|| bytes.clone());
            }
        }
    }
    if fns.is_empty()
        && let Some(err) = last_err
    {
        return Err(err);
    }
    Ok(fns)
}

pub(super) fn skip_braced_block(lines: &[&str], start_idx: usize) -> usize {
    let (mut depth, mut seen_open, mut i) = (0isize, false, start_idx);
    while i < lines.len() {
        let (mut in_str, mut esc) = (false, false);
        for &b in lines[i].as_bytes() {
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else if b == b'"' {
                in_str = true;
            } else if b == b'{' {
                depth += 1;
                seen_open = true;
            } else if b == b'}' {
                depth -= 1;
            }
        }
        i += 1;
        if seen_open && depth <= 0 {
            break;
        }
    }
    i
}

fn raw_ty_has_f128(ty_s: &str) -> bool {
    ty_s.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok == "f128")
}

fn ensure_local_slot(
    locals: &mut Vec<MirLocalDecl>,
    idx: usize,
    ty_s: &str,
) -> Result<(), FrontendError> {
    let t = ty_s.trim();
    if raw_ty_has_f128(t) {
        return Err(FrontendError::new("unsupported f128: fail-closed"));
    }
    while locals.len() <= idx {
        locals.push(MirLocalDecl {
            ty: super::MirTy::Opaque,
            raw_ty: String::new(),
            debug_name: None,
        });
    }
    locals[idx].ty = parse_mir_ty(t);
    locals[idx].raw_ty = t.to_owned();
    Ok(())
}

pub(super) fn parse_one_mir_fn_with_consts(
    lines: &[&str],
    start_idx: usize,
    sig_rest: &str,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<Option<(MirFn, usize)>, FrontendError> {
    let Some(open) = sig_rest.find('(') else {
        return Ok(None);
    };
    let name = sig_rest[..open].trim().to_owned();
    let (args_str, after_args) = extract_balanced_parens(&sig_rest[open..])?;
    let ret_s = after_args
        .trim()
        .strip_prefix("->")
        .map(|s| s.trim().trim_end_matches('{').trim())
        .unwrap_or("()");
    if raw_ty_has_f128(ret_s) {
        return Err(FrontendError::new("unsupported f128: fail-closed"));
    }
    let mut locals = vec![MirLocalDecl {
        ty: parse_mir_ty(ret_s),
        raw_ty: ret_s.trim().to_owned(),
        debug_name: None,
    }];
    let mut arg_count = 0usize;
    for arg in split_top_level_commas(args_str)
        .into_iter()
        .map(str::trim)
        .filter(|a| !a.is_empty())
    {
        if let Some((lhs, ty_s)) = arg.split_once(':') {
            let idx = parse_local_id(lhs.trim()).unwrap_or(locals.len());
            ensure_local_slot(&mut locals, idx, ty_s)?;
            arg_count = arg_count.max(idx);
        }
    }

    let mut block_map: BTreeMap<usize, MirBlock> = BTreeMap::new();
    let mut field_hints: Vec<MirFieldHint> = Vec::new();
    let (mut cur_bb, mut cur_stmts, mut cur_term) = (None, Vec::new(), None);
    let (mut scope_depth, mut i) = (0usize, start_idx + 1);
    while i < lines.len() {
        let line = lines[i].trim();
        i += 1;
        if cur_bb.is_none() && line == "}" {
            if scope_depth == 0 {
                break;
            }
            scope_depth -= 1;
            continue;
        }
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        if cur_bb.is_none() {
            if line.starts_with("scope ") && line.ends_with('{') {
                scope_depth += 1;
            } else if let Some(rest) = line.strip_prefix("debug ") {
                if let Some((dn, dl)) = rest.trim_end_matches(';').split_once("=>")
                    && let Some(decl) = parse_local_id(dl.trim()).and_then(|id| locals.get_mut(id))
                {
                    decl.debug_name = Some(dn.trim().to_owned());
                }
            } else if let Some(rest) = line.strip_prefix("let ") {
                let r = rest.trim().strip_prefix("mut ").unwrap_or(rest.trim());
                if let Some((ls, ts)) = r.trim_end_matches(';').split_once(':')
                    && let Some(id) = parse_local_id(ls.trim())
                {
                    ensure_local_slot(&mut locals, id, ts)?;
                }
            } else if line.starts_with("bb") && line.ends_with('{') {
                let head = line
                    .trim_end_matches('{')
                    .trim()
                    .trim_end_matches(':')
                    .trim();
                let bb_id = parse_bb_id(head.split_whitespace().next().unwrap_or(head))?;
                cur_bb = Some((bb_id, head.contains("(cleanup)")));
                cur_stmts.clear();
                cur_term = None;
            }
            continue;
        }
        if line == "}" {
            let (id, is_cleanup) = cur_bb.take().unwrap_or((0, false));
            block_map.insert(
                id,
                MirBlock {
                    id,
                    is_cleanup,
                    stmts: std::mem::take(&mut cur_stmts),
                    term: cur_term.take().unwrap_or(MirTerm::Unreachable),
                },
            );
            continue;
        }
        collect_line_field_hints(line, &mut field_hints);
        if let Err(e) = parse_bb_line(
            line,
            &locals,
            &mut cur_stmts,
            &mut cur_term,
            permissive,
            consts,
        ) && (!permissive || e.to_string().contains("unsupported MIR cast"))
        {
            return Err(e);
        }
    }
    let Some(&max_bb) = block_map.keys().max() else {
        return Ok(None);
    };
    let blocks = (0..=max_bb)
        .map(|id| {
            block_map.remove(&id).unwrap_or(MirBlock {
                id,
                is_cleanup: true,
                stmts: Vec::new(),
                term: MirTerm::Unreachable,
            })
        })
        .collect();
    Ok(Some((
        MirFn {
            name,
            arg_count,
            locals,
            blocks,
            field_hints,
            allocs: BTreeMap::new(),
        },
        i,
    )))
}

fn parse_bb_line(
    line: &str,
    locals: &[MirLocalDecl],
    stmts: &mut Vec<MirStmt>,
    term: &mut Option<MirTerm>,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<(), FrontendError> {
    let s = line.trim().trim_end_matches(';').trim();
    if s.is_empty()
        || s == "nop"
        || [
            "FakeRead(",
            "Deinit(",
            "Retag(",
            "PlaceMention(",
            "AscribeUserType(",
            "Coverage(",
        ]
        .iter()
        .any(|p| s.starts_with(p))
    {
        return Ok(());
    }
    if let Some(id) = s
        .strip_prefix("StorageLive(")
        .and_then(|r| r.strip_suffix(')'))
        .and_then(|i| parse_local_id(i.trim()))
    {
        stmts.push(MirStmt::StorageLive(id));
        return Ok(());
    }
    if let Some(id) = s
        .strip_prefix("StorageDead(")
        .and_then(|r| r.strip_suffix(')'))
        .and_then(|i| parse_local_id(i.trim()))
    {
        stmts.push(MirStmt::StorageDead(id));
        return Ok(());
    }
    if s == "return" {
        *term = Some(MirTerm::Return);
        return Ok(());
    }
    if matches!(s, "unreachable" | "resume" | "abort") || s.starts_with("unwind terminate") {
        *term = Some(MirTerm::Unreachable);
        return Ok(());
    }
    if let Some(rest) = s.strip_prefix("goto -> ") {
        *term = Some(MirTerm::Goto(parse_bb_id(rest.trim())?));
        return Ok(());
    }
    if let Some(rest) = s
        .strip_prefix("falseEdge -> ")
        .or_else(|| s.strip_prefix("falseUnwind -> "))
    {
        if let Ok(t) = extract_named_bb(rest, "real:") {
            *term = Some(MirTerm::Goto(t));
        }
        return Ok(());
    }
    if s.starts_with("drop(") {
        *term = Some(
            split_call_arrow(s)
                .and_then(|(cp, ep)| {
                    let (ins, _) =
                        extract_balanced_parens(cp.strip_prefix("drop").unwrap_or(cp)).ok()?;
                    Some((ins, ep))
                })
                .map(|(ins, ep)| {
                    let place = parse_place(ins.trim())?;
                    Ok::<_, FrontendError>(match extract_named_bb(ep, "return:") {
                        Ok(target) => MirTerm::Drop(place, target),
                        Err(_) => MirTerm::Unreachable,
                    })
                })
                .transpose()?
                .unwrap_or(MirTerm::Unreachable),
        );
        return Ok(());
    }
    if s.starts_with("assert(") {
        *term = Some(parse_assert_term(s, permissive, consts)?);
        return Ok(());
    }
    if s.starts_with("switchInt(") {
        *term = Some(parse_switch_term(s, permissive, consts)?);
        return Ok(());
    }
    if let Some((lhs, rhs)) = split_top_level_eq(s) {
        let dest = parse_place(lhs.trim())?;
        if let Some((cp, ep)) = split_call_arrow(rhs.trim()) {
            let (func, args) = parse_call_expr(cp, permissive, consts)?;
            if ep.contains("return:") {
                let target = extract_named_bb(ep, "return:")?;
                *term = Some(MirTerm::Call(func, args, dest, target));
                return Ok(());
            }
            if permissive {
                *term = Some(MirTerm::CallDiverge(func, args, dest));
                return Ok(());
            }
        }
        stmts.push(MirStmt::Assign(
            dest,
            parse_rvalue(rhs.trim(), locals, permissive, consts)?,
        ));
        return Ok(());
    }
    if permissive
        && let Some((cp, ep)) = split_call_arrow(s)
        && let Ok((func, args)) = parse_call_expr(cp, true, consts)
    {
        let dest = MirPlace {
            local: 0,
            projs: Vec::new(),
        };
        *term = Some(match extract_named_bb(ep, "return:") {
            Ok(target) => MirTerm::Call(func, args, dest, target),
            Err(_) => MirTerm::CallDiverge(func, args, dest),
        });
    }
    Ok(())
}

fn parse_assert_term(
    s: &str,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<MirTerm, FrontendError> {
    let (inside, after) = extract_balanced_parens(s.strip_prefix("assert").unwrap_or(s))?;
    let parts = split_top_level_commas(inside);
    let raw_cond = parts.first().map_or("const true", |p| p.trim());
    let (expected, op_s) = raw_cond
        .strip_prefix('!')
        .map_or((true, raw_cond), |r| (false, r.trim()));
    let cond = parse_operand_with_consts(op_s, permissive, consts)?;
    let msg = parts
        .get(1)
        .map(|m| m.trim().trim_matches('"').to_owned())
        .unwrap_or_default();
    Ok(MirTerm::Assert(
        cond,
        expected,
        msg,
        extract_named_bb(after, "success:")?,
    ))
}

fn parse_switch_term(
    s: &str,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<MirTerm, FrontendError> {
    let (inside, after) = extract_balanced_parens(s.strip_prefix("switchInt").unwrap_or(s))?;
    let disc = parse_operand_with_consts(inside.trim(), permissive, consts)?;
    let bs = after
        .find('[')
        .ok_or_else(|| FrontendError::new(format!("switchInt missing [: {s}")))?;
    let be = after
        .rfind(']')
        .ok_or_else(|| FrontendError::new(format!("switchInt missing ]: {s}")))?;
    let (mut targets, mut otherwise) = (Vec::new(), None);
    for arm in split_top_level_commas(&after[bs + 1..be]) {
        if let Some((k, v)) = arm.trim().split_once(':') {
            let bb = parse_bb_id(v.trim())?;
            if k.trim() == "otherwise" {
                otherwise = Some(bb);
            } else {
                targets.push((parse_i64_lit(k.trim()).unwrap_or(0), bb));
            }
        }
    }
    Ok(MirTerm::SwitchInt(
        disc,
        targets,
        otherwise.ok_or_else(|| FrontendError::new(format!("missing otherwise: {s}")))?,
    ))
}

fn parse_call_expr(
    s: &str,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<(String, Vec<MirOperand>), FrontendError> {
    let open = s
        .rfind('(')
        .ok_or_else(|| FrontendError::new(format!("call missing parens: {s}")))?;
    let (args_s, _) = extract_balanced_parens(&s[open..])?;
    let args = split_top_level_commas(args_s)
        .into_iter()
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .map(|a| parse_operand_with_consts(a, permissive, consts))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((s[..open].trim().to_owned(), args))
}

fn is_deref_copy_place_allowed(
    inner: &str,
    locals: &[MirLocalDecl],
    permissive: bool,
) -> Option<MirPlace> {
    let place = parse_place(inner).ok()?;
    if place.projs.is_empty()
        || !place
            .projs
            .iter()
            .all(|p| matches!(p, super::MirProj::Deref))
    {
        return None;
    }
    let mut ty_s = locals.get(place.local)?.raw_ty.as_str();
    for _ in 0..place.projs.len() {
        let (is_mut, tgt) = super::consts_prim::strip_ref_or_raw_ptr(ty_s)?;
        if is_mut && !permissive {
            return None;
        }
        ty_s = tgt;
    }
    super::consts_prim::is_deref_copy_allowed_ty(ty_s, permissive).then_some(place)
}

fn parse_rvalue(
    s: &str,
    locals: &[MirLocalDecl],
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<MirRvalue, FrontendError> {
    let s = s.trim();
    if let Some(rv) = super::consts_prim::parse_layout_rvalue(s) {
        return Ok(rv);
    }
    let strip_call = |p: &str| {
        s.strip_prefix(p)
            .and_then(|r| r.strip_suffix(')'))
            .map(str::trim)
    };
    if let Some(i) = strip_call("PtrMetadata(").or_else(|| strip_call("Len(")) {
        return Ok(MirRvalue::PtrMetadata(parse_operand_with_consts(
            i, permissive, consts,
        )?));
    }
    if let Some(i) = strip_call("CopyForDeref(") {
        return Ok(MirRvalue::Use(MirOperand::Copy(parse_place(i)?)));
    }
    if let Some(inner) = s.strip_prefix("deref_copy ").map(str::trim) {
        let mut tc = inner;
        while tc.starts_with('(')
            && let Ok((ins, after)) = extract_balanced_parens(tc)
            && after.trim().is_empty()
        {
            tc = ins.trim();
        }
        return match split_top_level_colon(tc) {
            Some((_, ts)) if super::consts_prim::is_deref_copy_allowed_ty(ts, permissive) => {
                Ok(MirRvalue::Use(MirOperand::Copy(parse_place(inner)?)))
            }
            None if is_deref_copy_place_allowed(tc, locals, permissive).is_some() => {
                let place = is_deref_copy_place_allowed(tc, locals, permissive)
                    .ok_or_else(|| FrontendError::new(format!("bad deref_copy: {s}")))?;
                Ok(MirRvalue::Use(MirOperand::Copy(place)))
            }
            _ if permissive => Ok(MirRvalue::Use(MirOperand::ConstOpaque)),
            Some(_) => Err(FrontendError::new(format!(
                "unsupported mutable/raw deref_copy: {s}"
            ))),
            None => Err(FrontendError::new(format!(
                "unsupported deref_copy without &T annotation: {s}"
            ))),
        };
    }
    if let Some(i) = strip_call("ShallowInitBox(") {
        let first = split_top_level_commas(i)
            .into_iter()
            .next()
            .unwrap_or(i)
            .trim();
        return Ok(MirRvalue::Use(parse_operand_with_consts(
            first, permissive, consts,
        )?));
    }
    if let Some(i) = strip_call("discriminant(") {
        return Ok(MirRvalue::Discriminant(parse_place(i)?));
    }
    if let Some(i) = strip_call("Not(") {
        return Ok(MirRvalue::UnaryNot(parse_operand_with_consts(
            i, permissive, consts,
        )?));
    }
    if let Some(i) = strip_call("Neg(") {
        return Ok(MirRvalue::UnaryNeg(parse_operand_with_consts(
            i, permissive, consts,
        )?));
    }
    if let Some(r) = [
        "&raw const (fake) ",
        "&raw mut (fake) ",
        "&raw const ",
        "&raw mut ",
    ]
    .iter()
    .find_map(|p| s.strip_prefix(p))
    {
        return Ok(MirRvalue::Ref(parse_place(r.trim())?));
    }
    if let Some(r) = s.strip_prefix("&mut ").or_else(|| s.strip_prefix('&'))
        && !r.starts_with('[')
    {
        if let Ok(place) = parse_place(r.trim()) {
            return Ok(MirRvalue::Ref(place));
        }
        if permissive {
            return Ok(MirRvalue::Use(MirOperand::ConstOpaque));
        }
    }
    if let Some(rv) = try_parse_range_aggregate(s, permissive, consts)? {
        return Ok(rv);
    }
    if s.starts_with('(') && s.ends_with(')') && !s.ends_with("IntToInt)") && !s.contains(") (") {
        let parts = split_top_level_commas(&s[1..s.len() - 1]);
        if parts.len() > 1 {
            return parts
                .into_iter()
                .map(|p| parse_operand_with_consts(p.trim(), permissive, consts))
                .collect::<Result<Vec<_>, _>>()
                .map(MirRvalue::TupleAgg);
        }
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = &s[1..s.len() - 1];
        if let Some((vs, cs)) = inner.split_once(';') {
            let val = parse_operand_with_consts(vs.trim(), permissive, consts)?;
            return Ok(MirRvalue::RepeatAgg(
                val,
                parse_i64_lit(cs.trim()).unwrap_or(0).max(0) as usize,
            ));
        }
        if permissive {
            return split_top_level_commas(inner)
                .into_iter()
                .map(str::trim)
                .filter(|x| !x.is_empty())
                .map(|x| parse_operand_with_consts(x, true, consts))
                .collect::<Result<Vec<_>, _>>()
                .map(MirRvalue::TupleAgg);
        }
    }
    if let Some((op_name, inner)) = split_op_call(s)
        && let Some(binop) = super::parse_place::parse_binop_name(op_name)
    {
        let args = split_top_level_commas(inner);
        if args.len() == 2 {
            return Ok(MirRvalue::Binary(
                binop,
                parse_operand_with_consts(args[0].trim(), permissive, consts)?,
                parse_operand_with_consts(args[1].trim(), permissive, consts)?,
            ));
        }
    }
    if let Some((lhs, rhs)) = split_cast_as(s) {
        let op = parse_operand_with_consts(lhs, permissive, consts)?;
        if is_slice_ref_unsize(rhs) {
            return Ok(MirRvalue::Use(op));
        }
        if let Some(t_s) = rhs.trim().strip_suffix("(Transmute)").map(str::trim) {
            let to = match t_s {
                "char" => Some(ElemTy::U32),
                _ => ElemTy::from_rust_name(t_s)
                    .filter(|e| e.is_float() || (e.is_int() && *e != ElemTy::Bool)),
            };
            if let Some(to) = to {
                return Ok(MirRvalue::Transmute(op, to));
            }
            return Err(FrontendError::new(format!("unsupported MIR cast `{rhs}`")));
        }
        let rhs_t = rhs.trim();
        let is_int_to_float = rhs_t.ends_with("(IntToFloat)");
        let is_float_to_float = rhs_t.ends_with("(FloatToFloat)");
        let ty_tok = rhs_t
            .strip_suffix("(IntToInt)")
            .or_else(|| rhs_t.strip_suffix("(IntToFloat)"))
            .or_else(|| rhs_t.strip_suffix("(FloatToFloat)"))
            .or_else(|| {
                permissive
                    .then(|| rhs_t.strip_suffix("(PointerExposeProvenance)"))
                    .flatten()
            })
            .map(str::trim);
        let bare = (!rhs.contains('(')).then_some(rhs_t);
        let to = ty_tok.or(bare).and_then(|t| {
            if t == "char" {
                Some(ElemTy::U32)
            } else {
                ElemTy::from_rust_name(t).filter(|e| {
                    if is_int_to_float || is_float_to_float {
                        e.is_float()
                    } else {
                        e.is_int()
                    }
                })
            }
        });
        if let Some(to) = to {
            return Ok(MirRvalue::Cast(op, to));
        }
        return Err(FrontendError::new(format!("unsupported MIR cast `{rhs}`")));
    }
    if let Some(agg) = try_parse_adt_aggregate(s, consts, permissive)? {
        return Ok(agg);
    }
    if permissive {
        return Ok(MirRvalue::Use(
            parse_operand_with_consts(s, true, consts).unwrap_or(MirOperand::ConstOpaque),
        ));
    }
    Ok(MirRvalue::Use(parse_operand_with_consts(s, false, consts)?))
}

fn is_slice_ref_unsize(rhs: &str) -> bool {
    rhs.contains("PointerCoercion(Unsize")
        && super::consts_prim::strip_ref_or_raw_ptr(rhs)
            .is_some_and(|(_, tgt)| tgt.starts_with('[') && !rhs.trim_start().starts_with('*'))
}

fn parse_adt_arg(
    item: &str,
    consts: &MirConstEnv<'_>,
    permissive: bool,
) -> Result<MirOperand, FrontendError> {
    if permissive {
        Ok(parse_operand_with_consts(item, true, consts).unwrap_or(MirOperand::ConstOpaque))
    } else {
        parse_operand_with_consts(item, false, consts)
    }
}

fn is_strict_option_variant(head: &str) -> bool {
    head.contains("Option") && (head.ends_with("::Some") || head.ends_with("::None"))
}

fn is_tuple_struct_ctor(s: &str) -> bool {
    let Some((raw_head, _)) = s.split_once('(') else {
        return false;
    };
    let head = raw_head.trim();
    if head.is_empty() || head.contains(' ') {
        return false;
    }
    let last = head.rsplit("::").next().unwrap_or(head);
    last.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && head.split("::").all(|seg| {
            !seg.is_empty() && seg.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
        && super::parse_place::parse_binop_name(last).is_none()
        && super::lower::struct_scalar::is_braced_struct_variant(head)
}

fn try_parse_adt_aggregate(
    s: &str,
    consts: &MirConstEnv<'_>,
    permissive: bool,
) -> Result<Option<MirRvalue>, FrontendError> {
    let is_closure = s.starts_with("{closure@");
    if s.ends_with('}') {
        let open_opt = if is_closure {
            s.find('}')
                .and_then(|c| s[c + 1..].find('{').map(|r| c + 1 + r))
        } else {
            s.find('{')
        };
        let Some(open) = open_opt else {
            return Ok(None);
        };
        let head = s[..open].trim();
        if head.is_empty()
            || head == "const"
            || (!permissive
                && !is_closure
                && !super::lower::struct_scalar::is_braced_struct_variant(head))
        {
            return Ok(None);
        }
        let ops = split_top_level_commas(&s[open + 1..s.len() - 1])
            .into_iter()
            .map(str::trim)
            .filter(|f| !f.is_empty())
            .map(|f| {
                parse_adt_arg(
                    f.split_once(':').map_or(f, |(_, v)| v.trim()),
                    consts,
                    permissive,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Some(MirRvalue::AdtAgg(head.to_owned(), ops, true)));
    }
    if s.ends_with(')')
        && !s.starts_with("copy ")
        && !s.starts_with("move ")
        && (s.contains("::") || is_tuple_struct_ctor(s))
    {
        let Some(open) = s
            .rfind("::")
            .and_then(|d| s[d..].find('(').map(|p| d + p))
            .or_else(|| s.find('('))
        else {
            return Ok(None);
        };
        let head = s[..open].trim();
        if (!head.contains("::") && !is_tuple_struct_ctor(s))
            || (!permissive && !is_strict_option_variant(head) && !is_tuple_struct_ctor(s))
        {
            return Ok(None);
        }
        let Ok((inside, after)) = extract_balanced_parens(&s[open..]) else {
            return Ok(None);
        };
        if !after.trim().is_empty() {
            return Ok(None);
        }
        let ops = split_top_level_commas(inside)
            .into_iter()
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .map(|x| parse_adt_arg(x, consts, permissive))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Some(MirRvalue::AdtAgg(head.to_owned(), ops, false)));
    }
    if s.contains("::") && !s.contains(' ') && (permissive || is_strict_option_variant(s)) {
        return Ok(Some(MirRvalue::AdtAgg(s.to_owned(), Vec::new(), false)));
    }
    Ok(None)
}

fn try_parse_range_aggregate(
    s: &str,
    permissive: bool,
    consts: &MirConstEnv<'_>,
) -> Result<Option<MirRvalue>, FrontendError> {
    let Some(brace) = s.ends_with('}').then(|| s.find('{')).flatten() else {
        return Ok(None);
    };
    let head = s[..brace].trim();
    let base = head.split("::<").next().unwrap_or(head).trim();
    let kind = if base == "RangeTo" || base.ends_with("::RangeTo") {
        1u8
    } else if base == "RangeFrom" || base.ends_with("::RangeFrom") {
        2u8
    } else if base == "Range" || base.ends_with("::Range") {
        0u8
    } else {
        return Ok(None);
    };
    let (mut start, mut end) = (None, None);
    for (k, v) in split_top_level_commas(&s[brace + 1..s.len() - 1])
        .into_iter()
        .filter_map(|f| f.split_once(':'))
    {
        match k.trim() {
            "start" => start = Some(parse_operand_with_consts(v.trim(), permissive, consts)?),
            "end" => end = Some(parse_operand_with_consts(v.trim(), permissive, consts)?),
            _ => {}
        }
    }
    let ty = if head.contains("i64") {
        ElemTy::I64
    } else if head.contains("i32") {
        ElemTy::I32
    } else if head.contains("u32") {
        ElemTy::U32
    } else {
        ElemTy::U64
    };
    Ok(match (kind, start, end) {
        (0, Some(start), Some(end)) => Some(MirRvalue::RangeAgg(start, end, ty)),
        (1, _, Some(end)) => Some(MirRvalue::RangeToAgg(end, ty)),
        (2, Some(start), _) => Some(MirRvalue::RangeFromAgg(start, ty)),
        _ => None,
    })
}
