//! Cut-point query emission and frontier Skolem rendering.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::eval::{Expr, NonDefInfo, ScriptData, collect_expr_refs};

#[cfg(test)]
pub(super) use super::render_script::render_cell_script;

impl Expr {
    pub(super) fn fmt_into(
        &self,
        out: &mut String,
        subst: &HashMap<usize, usize>,
        script: &ScriptData,
    ) {
        match self {
            Self::Sym(idx) => {
                let t = subst.get(idx).copied().unwrap_or(*idx);
                out.push_str(&script.decls[t].name);
            }
            Self::Atom(s) => {
                if let Some(&idx) = script.decl_map.get(s.as_str())
                    && let Some(&rep) = subst.get(&idx)
                {
                    out.push_str(&script.decls[rep].name);
                    return;
                }
                out.push_str(s);
            }
            Self::List(items) => {
                out.push('(');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    item.fmt_into(out, subst, script);
                }
                out.push(')');
            }
        }
    }

    /// Formats an expression while lowering binary `distinct` to `(not (= a b))`
    /// so Z3 incremental bit-vector sessions never hit untranslated `distinct`.
    pub(super) fn fmt_no_distinct(
        &self,
        out: &mut String,
        subst: &HashMap<usize, usize>,
        script: &ScriptData,
    ) {
        if let Self::List(items) = self
            && items.len() == 3
            && items[0].is_atom("distinct")
        {
            out.push_str("(not (= ");
            items[1].fmt_no_distinct(out, subst, script);
            out.push(' ');
            items[2].fmt_no_distinct(out, subst, script);
            out.push_str("))");
            return;
        }
        match self {
            Self::Atom(_) | Self::Sym(_) => self.fmt_into(out, subst, script),
            Self::List(items) => {
                out.push('(');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    item.fmt_no_distinct(out, subst, script);
                }
                out.push(')');
            }
        }
    }

    fn fmt_no_distinct_lut(&self, out: &mut String, lut: &SubstLut, script: &ScriptData) {
        match self {
            Self::Sym(idx) => fmt_sym_lut(*idx, lut, script, out),
            Self::Atom(s) => {
                if let Some(&idx) = script.decl_map.get(s.as_str()) {
                    fmt_sym_lut(idx, lut, script, out);
                } else {
                    out.push_str(s);
                }
            }
            Self::List(items) => {
                if items.len() == 3 && items[0].is_atom("distinct") {
                    out.push_str("(not (= ");
                    items[1].fmt_no_distinct_lut(out, lut, script);
                    out.push(' ');
                    items[2].fmt_no_distinct_lut(out, lut, script);
                    out.push_str("))");
                    return;
                }
                out.push('(');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    item.fmt_no_distinct_lut(out, lut, script);
                }
                out.push(')');
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct SubstLut {
    pub target: Vec<usize>,
    pub extract_lo: Vec<u16>,
}

impl SubstLut {
    pub(super) fn apply_pair(&mut self, script: &ScriptData, b_idx: usize, ir_idx: usize) {
        if b_idx >= self.target.len() || ir_idx >= self.target.len() {
            return;
        }
        self.target[b_idx] = ir_idx;
        self.extract_lo[b_idx] = 0;
        if let Some((b_inner, lo)) = script.ext_inner[b_idx]
            && self.target[b_inner] == b_inner
        {
            self.target[b_inner] = ir_idx;
            self.extract_lo[b_inner] = lo;
        }
    }
}

pub(super) fn fmt_sym_lut(idx: usize, lut: &SubstLut, script: &ScriptData, out: &mut String) {
    let t = lut.target[idx];
    let lo = lut.extract_lo[idx];
    if lo > 0 {
        let _ = write!(out, "((_ extract {} 0) {})", lo - 1, script.decls[t].name);
    } else {
        out.push_str(&script.decls[t].name);
    }
}

pub(super) fn emit_frontier_skolem_decl(out: &mut String, script: &ScriptData, idx: usize) {
    if let Some(w) = script.decls[idx].bv_width
        && (1..=128).contains(&w)
    {
        let zb = script.zext_bits[idx].min(w);
        let sb = if zb == 0 {
            script.sext_bits[idx].min(w - 1)
        } else {
            0
        };
        let ext = if zb > 0 { zb } else { sb };
        if (1..w).contains(&ext) {
            let lo = w - ext;
            let _ = writeln!(out, "(declare-const __cp_lo_{idx} (_ BitVec {lo}))");
        }
    }
}

pub(super) fn emit_frontier_skolem_assert(out: &mut String, script: &ScriptData, idx: usize) {
    let Some(w) = script.decls[idx].bv_width else {
        return;
    };
    if w == 0 || w > 128 {
        return;
    }
    let zb = script.zext_bits[idx].min(w);
    if zb == w {
        let _ = writeln!(out, "(assert (= {} (_ bv0 {w})))", script.decls[idx].name);
    } else if zb > 0 {
        let _ = writeln!(
            out,
            "(assert (= {} ((_ zero_extend {zb}) __cp_lo_{idx})))",
            script.decls[idx].name
        );
    } else {
        let sb = script.sext_bits[idx].min(w - 1);
        if sb > 0 {
            let _ = writeln!(
                out,
                "(assert (= {} ((_ sign_extend {sb}) __cp_lo_{idx})))",
                script.decls[idx].name
            );
        }
    }
}

pub(super) fn can_skolemize_frontier(script: &ScriptData, idx: usize) -> bool {
    let d = &script.decls[idx];
    d.sort_str != "Bool"
        && !d
            .bv_width
            .is_some_and(|w| script.zext_bits[idx].saturating_add(1) >= w)
}

pub(super) fn is_pure_eq_coupling(script: &ScriptData, nd: &NonDefInfo) -> bool {
    matches!(
        &nd.expr,
        Expr::List(items) if items.len() == 3 && items[0].is_atom("=")
    ) && !nd.refs.is_empty()
        && !nd.refs.iter().any(|&r| script.depends_on_arr[r])
        && !super::fp_cut::expr_uses_fp(&nd.expr)
}

struct RenderScratch {
    lut: SubstLut,
    frontier: Vec<bool>,
    needed: Vec<bool>,
    expanded: Vec<bool>,
    needed_list: Vec<usize>,
    work: Vec<usize>,
    tmp_refs: Vec<usize>,
}

impl RenderScratch {
    fn from_parts(lut: SubstLut, frontier: Vec<bool>) -> Self {
        let n = lut.target.len();
        Self {
            lut,
            frontier,
            needed: vec![false; n],
            expanded: vec![false; n],
            needed_list: Vec::with_capacity(64),
            work: Vec::with_capacity(64),
            tmp_refs: Vec::with_capacity(16),
        }
    }

    fn reset_needed(&mut self) {
        for idx in self.needed_list.drain(..) {
            self.needed[idx] = false;
            self.expanded[idx] = false;
        }
    }
}

fn mark_needed_from(
    script: &ScriptData,
    roots: &[usize],
    extra: &[&Expr],
    cell_guard: Option<&Expr>,
    scratch: &mut RenderScratch,
) {
    scratch.work.clear();
    let push_tok = |idx: usize, scratch: &mut RenderScratch| {
        let t = scratch.lut.target[idx];
        if !scratch.needed[t] {
            scratch.needed[t] = true;
            scratch.needed_list.push(t);
            if script.defs[t].is_some() && !scratch.frontier[t] {
                scratch.expanded[t] = true;
                scratch.work.push(t);
            }
        }
    };
    let drain_work = |scratch: &mut RenderScratch| {
        while let Some(cur) = scratch.work.pop() {
            if let Some(def) = &script.defs[cur] {
                for &dep in &def.deps {
                    push_tok(dep, scratch);
                }
            }
        }
    };
    for &r in roots {
        push_tok(r, scratch);
    }
    for e in extra {
        scratch.tmp_refs.clear();
        collect_expr_refs(e, &script.decl_map, &mut scratch.tmp_refs);
        for ri in 0..scratch.tmp_refs.len() {
            let r = scratch.tmp_refs[ri];
            push_tok(r, scratch);
        }
    }
    if let Some(cg) = cell_guard {
        scratch.tmp_refs.clear();
        collect_expr_refs(cg, &script.decl_map, &mut scratch.tmp_refs);
        for ri in 0..scratch.tmp_refs.len() {
            let r = scratch.tmp_refs[ri];
            push_tok(r, scratch);
        }
    }
    drain_work(scratch);
    if super::eval_parse::is_inductive_script(script) {
        for _ in 0..4 {
            let before = scratch.needed_list.len();
            for nd in &script.non_defs {
                if is_pure_eq_coupling(script, nd)
                    && nd
                        .refs
                        .iter()
                        .any(|&r| scratch.needed[scratch.lut.target[r]])
                {
                    for &r in &nd.refs {
                        push_tok(r, scratch);
                    }
                }
            }
            if scratch.needed_list.len() == before {
                break;
            }
            drain_work(scratch);
        }
    }
}

pub(super) fn build_subst_lut(script: &ScriptData, subst: &HashMap<usize, usize>) -> SubstLut {
    let n = script.decls.len();
    let mut lut = SubstLut {
        target: (0..n).collect(),
        extract_lo: vec![0; n],
    };
    for (&k, &v) in subst {
        if k < n && v < n {
            lut.target[k] = v;
        }
    }
    for k in 0..n {
        if let Some(&v) = subst.get(&k)
            && v < n
            && let Some((b_inner, lo)) = script.ext_inner[k]
            && !subst.contains_key(&b_inner)
            && lut.target[b_inner] == b_inner
        {
            lut.target[b_inner] = v;
            lut.extract_lo[b_inner] = lo;
        }
    }
    lut
}

fn build_frontier_mask(script: &ScriptData, frontier: &HashSet<usize>) -> Vec<bool> {
    let mut mask = vec![false; script.decls.len()];
    for &i in frontier {
        if i < mask.len() && can_skolemize_frontier(script, i) {
            mask[i] = true;
        }
    }
    mask
}

fn render_cutpoint_prefix(
    script: &ScriptData,
    roots: &[usize],
    extra: &[&Expr],
    scratch: &mut RenderScratch,
    cell_guard: Option<&Expr>,
) -> (&'static str, String, bool, bool, bool, bool) {
    scratch.reset_needed();
    mark_needed_from(script, roots, extra, cell_guard, scratch);
    scratch.needed_list.sort_unstable();

    let uses_arr = scratch
        .needed_list
        .iter()
        .any(|&i| script.decls[i].is_array);
    let mut body = String::with_capacity(scratch.needed_list.len() * 128 + 256);
    for &i in &scratch.needed_list {
        let _ = writeln!(
            body,
            "(declare-const {} {})",
            script.decls[i].name, script.decls[i].sort_str
        );
        if scratch.frontier[i] {
            emit_frontier_skolem_decl(&mut body, script, i);
        }
    }
    for nd in &script.non_defs {
        if !nd.refs.is_empty()
            && nd
                .refs
                .iter()
                .all(|&r| scratch.needed[scratch.lut.target[r]])
        {
            body.push_str("(assert ");
            nd.expr.fmt_no_distinct_lut(&mut body, &scratch.lut, script);
            body.push_str(")\n");
        }
    }
    scratch
        .needed_list
        .sort_unstable_by_key(|&d| script.def_rank[d]);
    for &d_idx in &scratch.needed_list {
        if scratch.expanded[d_idx]
            && let Some(def) = &script.defs[d_idx]
        {
            body.push_str("(assert (= ");
            body.push_str(&script.decls[d_idx].name);
            body.push(' ');
            def.rhs.fmt_no_distinct_lut(&mut body, &scratch.lut, script);
            body.push_str("))\n");
        } else if scratch.frontier[d_idx] {
            emit_frontier_skolem_assert(&mut body, script, d_idx);
        }
    }
    if let Some(cg) = cell_guard {
        body.push_str("(assert ");
        cg.fmt_no_distinct_lut(&mut body, &scratch.lut, script);
        body.push_str(")\n");
    }
    for e in extra {
        body.push_str("(assert ");
        e.fmt_no_distinct_lut(&mut body, &scratch.lut, script);
        body.push_str(")\n");
    }
    let uses_fp = script.uses_fp && super::fp_cut::is_fp_query(&body);
    let logic = super::fp_cut::smt_logic_for(uses_arr, uses_fp);
    let has_sdiv_rem = body.contains("bvsrem") || body.contains("bvsdiv");
    let has_udiv_rem = body.contains("bvurem") || body.contains("bvudiv");
    (logic, body, uses_arr, has_sdiv_rem, has_udiv_rem, uses_fp)
}

fn build_cutpoint_query_with_scratch(
    script: &ScriptData,
    roots: &[usize],
    extra: &[&Expr],
    scratch: &mut RenderScratch,
    cell_guard: Option<&Expr>,
    timeout_ms: u32,
    max_rem_ms: u32,
) -> String {
    let (logic, body, uses_arr, has_sdiv_rem, has_udiv_rem, uses_fp) =
        render_cutpoint_prefix(script, roots, extra, scratch, cell_guard);
    let is_expanded = script.uses_fp || script.has_vec128 || script.has_sdiv_rem;
    let cap_ms = max_rem_ms.max(1);
    let eff_ms = if uses_fp || (uses_arr && is_expanded) {
        timeout_ms.max(180).min(cap_ms)
    } else if (has_sdiv_rem || (is_expanded && has_udiv_rem)) && !uses_fp && !uses_arr {
        timeout_ms.max(850).min(cap_ms)
    } else {
        timeout_ms.min(cap_ms)
    }
    .max(1);
    let mut out = format!("(set-logic {logic})\n(set-option :timeout {eff_ms})\n{body}");
    if eff_ms <= 5 || timeout_ms <= 5 {
        out.push_str("(check-sat)\n");
    } else if (has_sdiv_rem || (is_expanded && has_udiv_rem)) && !uses_fp && !uses_arr {
        let t_qfbv = eff_ms.min(260).max(5);
        let t_bb = eff_ms.saturating_sub(t_qfbv).max(5);
        let _ = writeln!(
            out,
            "(check-sat-using (or-else (try-for (then simplify propagate-values solve-eqs qfbv) {t_qfbv}) (try-for (then simplify propagate-values solve-eqs reduce-bv-size bit-blast sat) {t_bb}) default))"
        );
    } else if uses_fp || (uses_arr && is_expanded) {
        let t_fast = (eff_ms / 2).max(5);
        let tactic = if uses_fp || has_sdiv_rem || has_udiv_rem {
            "(then simplify propagate-values solve-eqs smt)"
        } else {
            "(then simplify propagate-values solve-eqs ackermannize_bv smt)"
        };
        let _ = writeln!(
            out,
            "(check-sat-using (or-else (try-for {tactic} {t_fast}) default))"
        );
    } else if uses_arr && super::eval_parse::is_inductive_script(script) && !has_udiv_rem {
        let t_fast = (eff_ms / 2).max(5);
        let _ = writeln!(
            out,
            "(check-sat-using (or-else (try-for (then simplify propagate-values solve-eqs ackermannize_bv smt) {t_fast}) default))"
        );
    } else if uses_arr || has_udiv_rem {
        let t_fast = if uses_arr {
            eff_ms.min(25)
        } else {
            eff_ms.min(5)
        };
        let _ = writeln!(
            out,
            "(check-sat-using (or-else (try-for (then simplify solve-eqs smt) {t_fast}) default))"
        );
    } else {
        out.push_str("(check-sat)\n");
    }
    out
}

pub(super) fn build_cutpoint_query(
    script: &ScriptData,
    roots: &[usize],
    extra: &[&Expr],
    subst: &HashMap<usize, usize>,
    frontier: &HashSet<usize>,
    cell_guard: Option<&Expr>,
    timeout_ms: u32,
    max_rem_ms: u32,
) -> String {
    let mut scratch = RenderScratch::from_parts(
        build_subst_lut(script, subst),
        build_frontier_mask(script, frontier),
    );
    build_cutpoint_query_with_scratch(
        script,
        roots,
        extra,
        &mut scratch,
        cell_guard,
        timeout_ms,
        max_rem_ms,
    )
}

pub(super) fn cell_check_cmd(prepared: &str, ms: u32) -> String {
    if ms <= 5 {
        return "(check-sat)\n".to_owned();
    }
    if super::fp_cut::is_fp_query(prepared) {
        if ms >= 150 {
            return crate::tv::smt2_tactics::check_sat_tactic_cmd(prepared, Some(ms), false);
        }
        let t1 = (ms / 2).max(5);
        return format!(
            "(check-sat-using (or-else (try-for (then simplify ctx-simplify solve-eqs propagate-values elim-uncnstr ackermannize_bv fpa2bv aig bit-blast (if is-propositional sat smt)) {t1}) default))\n"
        );
    }
    if prepared.contains("(set-logic ALL)") {
        return "(check-sat)\n".to_owned();
    }
    if prepared.contains("(set-logic QF_ABV)") {
        let (t_ack, t_som) = if ms < 350 {
            ((ms / 4).max(5), ((ms * 2) / 5).max(5))
        } else {
            ((ms / 3).min(2_000).max(40), (ms / 4).min(250).max(40))
        };
        return format!(
            "(check-sat-using (or-else (try-for (then simplify propagate-values solve-eqs ackermannize_bv smt) {t_ack}) (try-for (then simplify propagate-values solve-eqs ackermannize_bv (using-params simplify :som true :flat true :bv_sort_ac true) bit-blast (if is-propositional sat smt)) {t_som}) default))\n"
        );
    }
    let t1 = if ms < 350 {
        (ms / 2).max(5)
    } else {
        (ms / 4).min(250).max(40)
    };
    let tactic =
        "(then simplify propagate-values solve-eqs bit-blast (if is-propositional sat smt))";
    format!("(check-sat-using (or-else (try-for {tactic} {t1}) default))\n")
}

pub(super) fn collect_free_syms(script: &ScriptData, smt_src: &str) -> Vec<usize> {
    smt_src
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix("(declare-const ")?;
            let name = rest.split_whitespace().next()?;
            let &idx = script.decl_map.get(name)?;
            script.defs[idx].is_none().then_some(idx)
        })
        .collect()
}

pub(super) fn build_cutpoint_batch_queries(
    script: &ScriptData,
    pairs: &[(usize, usize)],
    subst: &HashMap<usize, usize>,
    frontier: &HashSet<usize>,
    cell_guard: Option<&Expr>,
    timeout_ms: u32,
    max_rem_ms: u32,
) -> Option<Vec<String>> {
    if timeout_ms <= 5 || max_rem_ms <= 5 || pairs.is_empty() {
        return None;
    }
    let n = script.decls.len();
    if pairs
        .iter()
        .any(|&(ir_idx, b_idx)| ir_idx >= n || b_idx >= n)
    {
        return None;
    }
    let batch_cap_ms = max_rem_ms.min(900);
    let base_lut = build_subst_lut(script, subst);
    let base_frontier = build_frontier_mask(script, frontier);
    let pair_skolem: Vec<bool> = pairs
        .iter()
        .map(|&(ir_idx, _)| can_skolemize_frontier(script, ir_idx))
        .collect();
    let render_pos = |pos: usize, applied: &mut usize, scratch: &mut RenderScratch| -> String {
        while *applied < pos {
            let (ir_j, b_j) = pairs[*applied];
            scratch.lut.apply_pair(script, b_j, ir_j);
            if pair_skolem[*applied] {
                scratch.frontier[ir_j] = true;
            }
            *applied += 1;
        }
        let (ir_idx, b_idx) = pairs[pos];
        let distinct = Expr::List(vec![
            Expr::Atom("distinct".to_owned()),
            Expr::Sym(ir_idx),
            Expr::Sym(b_idx),
        ]);
        build_cutpoint_query_with_scratch(
            script,
            &[ir_idx, b_idx],
            &[&distinct],
            scratch,
            cell_guard,
            timeout_ms,
            batch_cap_ms,
        )
    };
    let workers = if pairs.len() >= 4 {
        std::thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1)
            .min(8)
            .min(pairs.len())
            .max(1)
    } else {
        1
    };
    if workers == 1 {
        let mut queries = Vec::with_capacity(pairs.len());
        let mut scratch = RenderScratch::from_parts(base_lut, base_frontier);
        let mut applied = 0usize;
        for pos in 0..pairs.len() {
            queries.push(render_pos(pos, &mut applied, &mut scratch));
        }
        return Some(queries);
    }
    let next = AtomicUsize::new(0);
    let mut queries = vec![String::new(); pairs.len()];
    let per_worker: Vec<Vec<(usize, String)>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            handles.push(scope.spawn(|| {
                let mut local = Vec::new();
                let mut scratch =
                    RenderScratch::from_parts(base_lut.clone(), base_frontier.clone());
                let mut applied = 0usize;
                loop {
                    let pos = next.fetch_add(1, Ordering::Relaxed);
                    if pos >= pairs.len() {
                        break;
                    }
                    local.push((pos, render_pos(pos, &mut applied, &mut scratch)));
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    for chunk in per_worker {
        for (pos, q) in chunk {
            queries[pos] = q;
        }
    }
    Some(queries)
}
