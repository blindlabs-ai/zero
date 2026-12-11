use std::collections::HashMap;

use crate::tv::sexpr::{SExpr, parse_all_sexprs};
use crate::tv::smt2_prune::parse_bv_sort_bits;

use super::eval::{DeclInfo, DefInfo, Expr, FastMap, NonDefInfo, ScriptData};
use super::eval_wide::{
    parse_expr_bv_lit, parse_indexed_extend, parse_indexed_extract, syntactic_sext_upper_bits,
    syntactic_zero_upper_bits,
};

fn has_any_prefix(name: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| name.starts_with(p))
}

pub(super) fn is_ir_sym(name: &str) -> bool {
    const IR_PREFIXES: [&str; 6] = ["ir_", "st_ir_", "ep_ir_", "pro_ir_", "main_ir_", "tail_ir_"];
    has_any_prefix(name, &IR_PREFIXES)
}

fn is_ir_tagged_sym(name: &str, legacy_prefix: &str, tag_char: char) -> bool {
    name.starts_with(legacy_prefix)
        || (is_ir_sym(name)
            && name.split('_').any(|seg| {
                seg.starts_with(tag_char) && seg.len() > 1 && seg.as_bytes()[1].is_ascii_digit()
            }))
}

pub(super) fn is_ir_gamma_sym(name: &str) -> bool {
    is_ir_tagged_sym(name, "ir_g", 'g')
}

pub(super) fn is_ir_theta_sym(name: &str) -> bool {
    is_ir_tagged_sym(name, "ir_t", 't')
}

pub(super) fn is_inductive_script(script: &ScriptData) -> bool {
    for decl in &script.decls {
        if decl.name.starts_with("st_ir_")
            || decl.name.starts_with("ep_ir_")
            || decl.name.starts_with("main_ir_")
            || decl.name.starts_with("tail_ir_")
            || decl.name.starts_with("cut_ir_")
        {
            return true;
        }
    }
    false
}

pub(super) fn is_x86_sym(name: &str) -> bool {
    const X86_PREFIXES: [&str; 7] = [
        "b_", "st_x_", "ep_x_", "pro_x_", "main_x_", "tail_x_", "xpro_",
    ];
    has_any_prefix(name, &X86_PREFIXES)
}

pub(in crate::tv::x86_decode::cutpoint) fn collect_expr_refs(
    e: &Expr,
    decl_map: &FastMap<String, usize>,
    out: &mut Vec<usize>,
) {
    match e {
        Expr::Sym(idx) => out.push(*idx),
        Expr::Atom(s) => {
            if let Some(&idx) = decl_map.get(s.as_str()) {
                out.push(idx);
            }
        }
        Expr::List(items) => {
            for item in items {
                collect_expr_refs(item, decl_map, out);
            }
        }
    }
}

fn has_zero_bvsub(e: &Expr) -> bool {
    match e {
        Expr::Atom(_) | Expr::Sym(_) => false,
        Expr::List(items) => {
            (items.len() == 3
                && items[0].is_atom("bvsub")
                && matches!(parse_expr_bv_lit(&items[1]), Some((0, _))))
                || items.iter().any(has_zero_bvsub)
        }
    }
}

pub(in crate::tv::x86_decode::cutpoint) fn expr_has_any_op(e: &Expr, ops: &[&str]) -> bool {
    match e {
        Expr::Atom(_) | Expr::Sym(_) => false,
        Expr::List(items) => {
            items
                .first()
                .and_then(Expr::as_atom)
                .is_some_and(|h| ops.contains(&h))
                || items.iter().any(|c| expr_has_any_op(c, ops))
        }
    }
}

fn is_bv_01_or_bool_lit(e: &Expr) -> bool {
    matches!(parse_expr_bv_lit(e), Some((0 | 1, _)))
        || e.as_atom().is_some_and(|a| a == "true" || a == "false")
}

fn unwrap_bv_ext(mut e: &Expr) -> &Expr {
    while let Expr::List(items) = e
        && items.len() == 2
        && (parse_indexed_extract(&items[0]).is_some() || parse_indexed_extend(&items[0]).is_some())
    {
        e = &items[1];
    }
    e
}

fn expr_has_compound_bv_op(e: &Expr, compound: &[bool], decl_map: &FastMap<String, usize>) -> bool {
    match e {
        Expr::Sym(idx) => compound[*idx],
        Expr::Atom(s) => decl_map.get(s.as_str()).is_some_and(|&idx| compound[idx]),
        Expr::List(items) => {
            if let Some(op) = items.first().and_then(Expr::as_atom)
                && matches!(
                    op,
                    "bvadd"
                        | "bvsub"
                        | "bvmul"
                        | "bvxor"
                        | "bvor"
                        | "bvand"
                        | "bvshl"
                        | "bvlshr"
                        | "bvashr"
                        | "bvurem"
                        | "bvudiv"
                        | "bvsrem"
                        | "bvsdiv"
                        | "ite"
                )
            {
                return true;
            }
            items
                .iter()
                .any(|c| expr_has_compound_bv_op(c, compound, decl_map))
        }
    }
}

fn has_nontrivial_op(e: &Expr, exp: bool) -> bool {
    match e {
        Expr::Atom(_) | Expr::Sym(_) => false,
        Expr::List(items) => {
            if let Some(Expr::List(head)) = items.first()
                && head.len() >= 2
                && head[0].is_atom("_")
                && head[1]
                    .as_atom()
                    .is_some_and(super::fp_cut::is_fp_nontrivial_op)
            {
                return true;
            }
            if let Some(op) = items.first().and_then(Expr::as_atom) {
                if matches!(op, "bvurem" | "bvudiv" | "bvsrem" | "bvsdiv")
                    || super::fp_cut::is_fp_nontrivial_op(op)
                {
                    return true;
                }
                if op == "bvmul"
                    && items.len() == 3
                    && !matches!(parse_expr_bv_lit(&items[1]), Some((v, _)) if v == 0 || v.is_power_of_two())
                    && !matches!(parse_expr_bv_lit(&items[2]), Some((v, _)) if v == 0 || v.is_power_of_two())
                {
                    return true;
                }
                if op == "bvsub"
                    && items.len() == 3
                    && !matches!(parse_expr_bv_lit(&items[1]), Some((0, _)))
                {
                    return true;
                }
                if exp
                    && op == "ite"
                    && items.len() == 4
                    && (super::fp_cut::expr_uses_fp(e)
                        || !(is_bv_01_or_bool_lit(&items[2]) && is_bv_01_or_bool_lit(&items[3])))
                {
                    return true;
                }
            }
            items.iter().any(|c| has_nontrivial_op(c, exp))
        }
    }
}

pub(crate) fn parse_script_data(script_text: &str, drop_last_assert: bool) -> Option<ScriptData> {
    parse_script_data_with_tail(script_text, usize::from(drop_last_assert)).map(|(d, _)| d)
}

pub(crate) fn parse_script_data_with_tail(
    script_text: &str,
    tail_asserts: usize,
) -> Option<(ScriptData, Vec<Expr>)> {
    let cmds = parse_all_sexprs(script_text)?;
    let empty_data = ScriptData {
        decls: Vec::new(),
        decl_map: FastMap::default(),
        defs: Vec::new(),
        defs_order: Vec::new(),
        def_rank: Vec::new(),
        non_defs: Vec::new(),
        zext_bits: Vec::new(),
        sext_bits: Vec::new(),
        depends_on_arr: Vec::new(),
        depends_on_ir_g: Vec::new(),
        ext_inner: Vec::new(),
        uses_fp: false,
        has_vec128: false,
        has_sdiv_rem: false,
    };
    let mut decls = Vec::new();
    let mut decl_map = FastMap::default();
    let mut raw_asserts = Vec::new();
    let mut decl_after_assert = false;
    for cmd in cmds {
        let SExpr::List(items) = cmd else {
            return None;
        };
        let head = items.first()?.as_atom()?;
        match head {
            "set-logic" | "set-option" => {}
            "declare-const" if items.len() == 3 => {
                if !raw_asserts.is_empty() {
                    decl_after_assert = true;
                }
                let name = items[1].as_atom()?.to_owned();
                let bv_width = parse_bv_sort_bits(&items[2]);
                let (sort_str, is_array, is_bool, is_fp32, arr_elem_width) =
                    if let Some(w) = bv_width {
                        let s = if w == 64 {
                            "(_ BitVec 64)".to_owned()
                        } else {
                            format!("(_ BitVec {w})")
                        };
                        (s, false, false, false, None)
                    } else {
                        let sort = Expr::from_sexpr(&items[2]);
                        let mut sort_str = String::new();
                        sort.fmt_into(&mut sort_str, &HashMap::new(), &empty_data);
                        let is_array = sort_str.contains("Array");
                        let is_bool = sort_str == "Bool";
                        let is_fp32 = super::fp_cut::is_fp32_sort(&sort_str);
                        let arr_elem_width = if is_array
                            && let SExpr::List(s_items) = &items[2]
                            && s_items.len() == 3
                        {
                            parse_bv_sort_bits(&s_items[2])
                        } else {
                            None
                        };
                        (sort_str, is_array, is_bool, is_fp32, arr_elem_width)
                    };
                let idx = decls.len();
                decl_map.insert(name.clone(), idx);
                decls.push(DeclInfo {
                    name,
                    sort_str,
                    bv_width,
                    is_array,
                    is_bool,
                    is_fp32,
                    arr_elem_width,
                });
            }
            "assert" if items.len() == 2 => {
                raw_asserts.push(Expr::from_sexpr_interned(&items[1], &decl_map));
            }
            _ => return None,
        }
    }
    if decl_after_assert {
        for expr in &mut raw_asserts {
            expr.intern_syms(&decl_map);
        }
    }
    if raw_asserts.len() < tail_asserts {
        return None;
    }
    let tail_start = raw_asserts.len() - tail_asserts;
    let tail = raw_asserts.split_off(tail_start);
    let n = decls.len();
    let mut eq_counts = vec![0usize; n];
    let mut assert_sym: Vec<Option<usize>> = vec![None; raw_asserts.len()];
    for (a_idx, expr) in raw_asserts.iter().enumerate() {
        if let Expr::List(items) = expr
            && items.len() == 3
            && items[0].is_atom("=")
            && let Some(d_idx) = items[1].sym_idx(&decl_map)
        {
            eq_counts[d_idx] += 1;
            assert_sym[a_idx] = Some(d_idx);
        }
    }
    let mut defs: Vec<Option<DefInfo>> = (0..n).map(|_| None).collect();
    let mut raw_defs_order = Vec::new();
    let mut non_defs = Vec::new();
    for (a_idx, expr) in raw_asserts.into_iter().enumerate() {
        if let Some(d_idx) = assert_sym[a_idx]
            && eq_counts[d_idx] == 1
        {
            if let Expr::List(mut items) = expr {
                let rhs = items.swap_remove(2);
                let mut deps = Vec::new();
                collect_expr_refs(&rhs, &decl_map, &mut deps);
                deps.sort_unstable();
                deps.dedup();
                if !deps.contains(&d_idx) {
                    defs[d_idx] = Some(DefInfo {
                        rhs,
                        deps,
                        has_nontrivial_ir_op: false,
                    });
                    raw_defs_order.push(d_idx);
                    continue;
                }
                items.push(rhs);
                let restored = Expr::List(items);
                let mut refs = Vec::new();
                collect_expr_refs(&restored, &decl_map, &mut refs);
                refs.sort_unstable();
                refs.dedup();
                non_defs.push(NonDefInfo {
                    expr: restored,
                    refs,
                });
            }
        } else {
            let mut refs = Vec::new();
            collect_expr_refs(&expr, &decl_map, &mut refs);
            refs.sort_unstable();
            refs.dedup();
            non_defs.push(NonDefInfo { expr, refs });
        }
    }
    let mut defs_order = Vec::with_capacity(raw_defs_order.len());
    let mut topo_state = vec![0u8; n];
    fn visit_def_topo(
        d_idx: usize,
        defs: &[Option<DefInfo>],
        state: &mut [u8],
        out: &mut Vec<usize>,
    ) {
        if state[d_idx] != 0 {
            return;
        }
        state[d_idx] = 1;
        if let Some(def) = &defs[d_idx] {
            for &dep in &def.deps {
                if defs[dep].is_some() {
                    visit_def_topo(dep, defs, state, out);
                }
            }
        }
        state[d_idx] = 2;
        out.push(d_idx);
    }
    for &d_idx in &raw_defs_order {
        visit_def_topo(d_idx, &defs, &mut topo_state, &mut defs_order);
    }
    let has_vec128 = decls.iter().any(|d| matches!(d.bv_width, Some(128 | 256)));
    let mut uses_fp = decls.iter().any(|d| d.is_fp32);
    let mut has_sdiv_rem = false;
    let may_fp =
        !uses_fp && (script_text.contains("(_ FloatingPoint") || script_text.contains("(fp."));
    let may_sdiv = script_text.contains("bvsrem") || script_text.contains("bvsdiv");
    if may_fp || may_sdiv {
        for ex in defs
            .iter()
            .flatten()
            .map(|d| &d.rhs)
            .chain(non_defs.iter().map(|nd| &nd.expr))
        {
            if may_fp {
                uses_fp |= super::fp_cut::expr_uses_fp(ex);
            }
            if may_sdiv {
                has_sdiv_rem |= expr_has_any_op(ex, &["bvsrem", "bvsdiv"]);
            }
        }
    }
    let inductive = decls.iter().any(|d| {
        has_any_prefix(
            &d.name,
            &["st_ir_", "ep_ir_", "main_ir_", "tail_ir_", "cut_ir_"],
        )
    });
    let exp = uses_fp || has_vec128 || has_sdiv_rem;
    for def in defs.iter_mut().flatten() {
        def.has_nontrivial_ir_op = has_nontrivial_op(&def.rhs, exp || inductive);
    }
    let mut zext_bits = vec![0u16; n];
    let mut sext_bits = vec![0u16; n];
    let mut depends_on_arr: Vec<bool> = decls.iter().map(|d| d.is_array).collect();
    let mut depends_on_ir_g: Vec<bool> = decls.iter().map(|d| is_ir_gamma_sym(&d.name)).collect();
    let mut zero_sub_mask = vec![false; n];
    let mut compound_bv = vec![false; n];
    let mut state_or_store_deps = Vec::new();
    let mut crc_round_hits = 0usize;
    for &d_idx in &defs_order {
        if let Some(def) = &defs[d_idx] {
            if let Some(w) = decls[d_idx].bv_width {
                zext_bits[d_idx] =
                    syntactic_zero_upper_bits(&def.rhs, &zext_bits, &decls, &decl_map, w);
                sext_bits[d_idx] =
                    syntactic_sext_upper_bits(&def.rhs, &sext_bits, &decls, &decl_map, w);
            }
            if exp || inductive {
                if !def.has_nontrivial_ir_op {
                    if is_ir_sym(&decls[d_idx].name)
                        && let Expr::List(join_items) = unwrap_bv_ext(&def.rhs)
                        && join_items.len() == 3
                        && ((join_items[0].is_atom("bvadd")
                            && (expr_has_compound_bv_op(&join_items[1], &compound_bv, &decl_map)
                                || expr_has_compound_bv_op(
                                    &join_items[2],
                                    &compound_bv,
                                    &decl_map,
                                )))
                            || (join_items[0].is_atom("bvor")
                                && expr_has_compound_bv_op(
                                    &join_items[1],
                                    &compound_bv,
                                    &decl_map,
                                )
                                && expr_has_compound_bv_op(
                                    &join_items[2],
                                    &compound_bv,
                                    &decl_map,
                                )))
                    {
                        state_or_store_deps.push(d_idx);
                        compound_bv[d_idx] = true;
                    } else {
                        compound_bv[d_idx] =
                            expr_has_compound_bv_op(&def.rhs, &compound_bv, &decl_map);
                    }
                }
                if !def.has_nontrivial_ir_op
                    && is_ir_gamma_sym(&decls[d_idx].name)
                    && let Expr::List(items) = &def.rhs
                    && items.first().is_some_and(|h| h.is_atom("ite"))
                    && (decls[d_idx].is_fp32
                        || decls[d_idx].bv_width == Some(128)
                        || (inductive && decls[d_idx].bv_width == Some(32))
                        || def.deps.iter().any(|&dep| {
                            decls[dep].is_fp32
                                || decls[dep].bv_width == Some(128)
                                || (inductive && decls[dep].bv_width == Some(32))
                                || defs[dep].as_ref().is_some_and(|d| d.has_nontrivial_ir_op)
                        }))
                {
                    state_or_store_deps.push(d_idx);
                }
                if is_ir_sym(&decls[d_idx].name)
                    && expr_has_any_op(&def.rhs, &["bvurem", "bvudiv", "bvsrem", "bvsdiv"])
                {
                    for &dep in &def.deps {
                        if is_ir_sym(&decls[dep].name) && !decls[dep].is_array && compound_bv[dep] {
                            state_or_store_deps.push(dep);
                        }
                    }
                }
            }
            if def.deps.iter().any(|&dep| depends_on_arr[dep]) {
                depends_on_arr[d_idx] = true;
            }
            if def.deps.iter().any(|&dep| depends_on_ir_g[dep]) {
                depends_on_ir_g[d_idx] = true;
            }
            if has_zero_bvsub(&def.rhs) {
                zero_sub_mask[d_idx] = true;
            } else if def.deps.iter().any(|&dep| zero_sub_mask[dep]) {
                if expr_has_any_op(&def.rhs, &["bvand"]) {
                    zero_sub_mask[d_idx] = true;
                } else if expr_has_any_op(&def.rhs, &["bvxor"]) {
                    crc_round_hits += 1;
                    if crc_round_hits % 8 == 4 {
                        state_or_store_deps.push(d_idx);
                    }
                }
            }
            if is_ir_theta_sym(&decls[d_idx].name) && decls[d_idx].name.contains("_s") {
                for &dep in &def.deps {
                    if is_ir_sym(&decls[dep].name) && !decls[dep].is_array {
                        state_or_store_deps.push(dep);
                    }
                }
            } else if let Expr::List(items) = &def.rhs
                && items.len() == 4
                && items[0].is_atom("store")
            {
                collect_expr_refs(&items[3], &decl_map, &mut state_or_store_deps);
            }
        }
    }
    for dep in state_or_store_deps {
        if is_ir_sym(&decls[dep].name)
            && !decls[dep].is_array
            && let Some(def) = &mut defs[dep]
        {
            def.has_nontrivial_ir_op = true;
        }
    }
    let mut ext_inner = vec![None; n];
    for &d_idx in &defs_order {
        if is_x86_sym(&decls[d_idx].name)
            && let Some(def) = &defs[d_idx]
            && let Expr::List(items) = &def.rhs
            && items.len() == 2
            && let Some((_, extra)) = parse_indexed_extend(&items[0])
            && let Some(inner_idx) = items[1].sym_idx(&decl_map)
            && is_x86_sym(&decls[inner_idx].name)
            && let Some(lo) = decls[inner_idx].bv_width
            && lo > 0
            && decls[d_idx].bv_width == Some(lo + extra)
        {
            ext_inner[d_idx] = Some((inner_idx, lo));
        }
    }
    let mut def_rank = vec![usize::MAX; n];
    for (rank, &d_idx) in defs_order.iter().enumerate() {
        def_rank[d_idx] = rank;
    }
    Some((
        ScriptData {
            decls,
            decl_map,
            defs,
            defs_order,
            def_rank,
            non_defs,
            zext_bits,
            sext_bits,
            depends_on_arr,
            depends_on_ir_g,
            ext_inner,
            uses_fp,
            has_vec128,
            has_sdiv_rem,
        },
        tail,
    ))
}
