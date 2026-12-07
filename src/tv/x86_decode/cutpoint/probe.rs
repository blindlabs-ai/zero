//! Concrete evaluation environment generation and shared-base incremental
//! Boolean predicate probing across partition cells.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::tv::fuzz_rvsdg::SplitMix64;
use crate::tv::sexpr::{SExpr, bv_mask, parse_all_sexprs};
use crate::tv::smt2::{TvError, Z3Session, smt_and, smt_or};

use super::eval::{
    EvalVal, Expr, ScriptData, collect_expr_refs, eval_expr, expr_has_any_op, parse_expr_bv_lit,
};

const MAX_CELL_BOOL_PROBES: usize = 256;

#[derive(Default)]
pub(super) struct BoolFacts {
    pub atoms: HashMap<usize, bool>,
    pub exprs: HashMap<Expr, bool>,
}

struct BoolCand {
    expr: Expr,
    sym: String,
    atom_idx: Option<usize>,
}

pub(super) fn build_eval_envs(
    script: &ScriptData,
    session: &mut Z3Session,
    extra_guard: Option<&Expr>,
    timeout_ms: u32,
) -> Result<Option<Vec<Vec<EvalVal>>>, TvError> {
    let n = script.decls.len();
    let free_bvs: Vec<usize> = (0..n)
        .filter(|&i| {
            script.defs[i].is_none()
                && !script.decls[i].is_array
                && script.decls[i].bv_width.is_some_and(|w| w <= 128)
        })
        .collect();
    let mut needed = vec![false; n];
    let mut work = Vec::new();
    let mut extra_refs = Vec::new();
    if let Some(g) = extra_guard {
        collect_expr_refs(g, &script.decl_map, &mut extra_refs);
        for r in extra_refs {
            if !needed[r] {
                needed[r] = true;
                work.push(r);
            }
        }
    }
    let mut kept_nd = vec![false; script.non_defs.len()];
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if !nd.refs.iter().any(|&r| script.depends_on_arr[r]) {
            kept_nd[ni] = true;
            for &r in &nd.refs {
                if !needed[r] {
                    needed[r] = true;
                    work.push(r);
                }
            }
        }
    }
    while let Some(idx) = work.pop() {
        if let Some(def) = &script.defs[idx] {
            for &dep in &def.deps {
                if !needed[dep] {
                    needed[dep] = true;
                    work.push(dep);
                }
            }
        }
    }
    let empty_subst = HashMap::new();
    let mut m0: Vec<EvalVal> = (0..n)
        .map(|i| {
            if script.decls[i].is_array {
                EvalVal::Arr(HashMap::new(), 0x1234_5678_9abc_def0 ^ (i as u64))
            } else if let Some(w) = script.decls[i].bv_width {
                EvalVal::Bv(0, w)
            } else if script.decls[i].is_bool {
                EvalVal::Bv(0, 1)
            } else {
                EvalVal::Other
            }
        })
        .collect();

    let query_free: Vec<usize> = free_bvs.iter().copied().filter(|&i| needed[i]).collect();
    if !query_free.is_empty() || extra_guard.is_some() {
        let uses_arr = (0..n).any(|i| needed[i] && script.decls[i].is_array);
        let logic = if uses_arr { "QF_ABV" } else { "QF_BV" };
        let mut q = format!("(set-logic {logic})\n(set-option :timeout {timeout_ms})\n");
        for i in 0..n {
            if needed[i] {
                let _ = writeln!(
                    q,
                    "(declare-const {} {})",
                    script.decls[i].name, script.decls[i].sort_str
                );
            }
        }
        for &d_idx in &script.defs_order {
            if needed[d_idx]
                && let Some(def) = &script.defs[d_idx]
            {
                q.push_str("(assert (= ");
                q.push_str(&script.decls[d_idx].name);
                q.push(' ');
                def.rhs.fmt_into(&mut q, &empty_subst, script);
                q.push_str("))\n");
            }
        }
        for (ni, nd) in script.non_defs.iter().enumerate() {
            if kept_nd[ni] {
                q.push_str("(assert ");
                nd.expr.fmt_into(&mut q, &empty_subst, script);
                q.push_str(")\n");
            }
        }
        if let Some(g) = extra_guard {
            q.push_str("(assert ");
            g.fmt_into(&mut q, &empty_subst, script);
            q.push_str(")\n");
        }
        q.push_str("(check-sat)\n");
        if !query_free.is_empty() {
            q.push_str("(get-value (");
            for (k, &fi) in query_free.iter().enumerate() {
                if k > 0 {
                    q.push(' ');
                }
                q.push_str(&script.decls[fi].name);
            }
            q.push_str("))\n");
        }
        let out = session.run_query(&q)?;
        let mut lines = out.lines().map(str::trim).filter(|l| !l.is_empty());
        match lines.next() {
            Some("unsat") => return Ok(None),
            Some("sat") => {
                if !query_free.is_empty() {
                    let rest: String = lines.collect::<Vec<_>>().join(" ");
                    if let Some(SExpr::List(pairs)) =
                        parse_all_sexprs(&rest).and_then(|mut v| v.pop())
                    {
                        for pair in pairs {
                            if let SExpr::List(kv) = pair
                                && kv.len() == 2
                                && let Some(name) = kv[0].as_atom()
                                && let Some(&idx) = script.decl_map.get(name)
                                && let Some((val, w)) = parse_expr_bv_lit(&Expr::from_sexpr(&kv[1]))
                            {
                                m0[idx] = EvalVal::Bv(val, w);
                            }
                        }
                    }
                }
            }
            _ => return Ok(Some(Vec::new())),
        }
    }

    let check_constraints = |env: &mut Vec<EvalVal>| -> bool {
        for &d_idx in &script.defs_order {
            if needed[d_idx]
                && let Some(def) = &script.defs[d_idx]
            {
                env[d_idx] = eval_expr(&def.rhs, env, &script.decl_map);
            }
        }
        for (ni, nd) in script.non_defs.iter().enumerate() {
            if kept_nd[ni]
                && let EvalVal::Bv(0, _) = eval_expr(&nd.expr, env, &script.decl_map)
            {
                return false;
            }
        }
        if let Some(g) = extra_guard
            && let EvalVal::Bv(0, _) = eval_expr(g, env, &script.decl_map)
        {
            return false;
        }
        true
    };

    let mut envs = Vec::with_capacity(6);
    let seeds = [
        0x1122_3344_5566_7788u64,
        0xdead_beef_cafe_babe,
        0x0102_0304_0506_0708,
        0x9e37_79b9_7f4a_7c15,
        0xfedc_ba98_7654_3210,
        0x517c_c1b7_2722_0a95,
    ];
    for (v_idx, &seed_init) in seeds.iter().enumerate() {
        let mut sm = SplitMix64::new(seed_init);
        let mut env = m0.clone();
        for i in 0..n {
            if script.decls[i].is_array {
                env[i] = EvalVal::Arr(HashMap::new(), sm.next_u64());
            }
        }
        for &fi in &free_bvs {
            if v_idx == 0 && needed[fi] {
                continue;
            }
            let w = script.decls[fi].bv_width.unwrap_or(64);
            let mask = bv_mask(w);
            let r = u128::from(sm.next_u64()) & mask;
            let prev = env[fi].clone();
            let cands = [
                r,
                r & 0xffff_ffff,
                (r & 0xffff) | 32,
                (r & 0x7f) + 32,
                r & 0xff,
                (r & 0x1f) + 1,
                (r & 0x7) + 1,
                32,
            ];
            let mut ok = false;
            for cand in cands {
                env[fi] = EvalVal::Bv(cand & mask, w);
                if check_constraints(&mut env) {
                    ok = true;
                    break;
                }
            }
            if !ok {
                env[fi] = prev;
            }
        }
        for &d_idx in &script.defs_order {
            if let Some(def) = &script.defs[d_idx] {
                env[d_idx] = eval_expr(&def.rhs, &env, &script.decl_map);
            }
        }
        envs.push(env);
    }
    Ok(Some(envs))
}

fn expr_has_mul_div(e: &Expr) -> bool {
    expr_has_any_op(e, &["bvmul", "bvurem", "bvudiv", "bvsrem", "bvsdiv"])
}

fn expr_pure_ctrl(e: &Expr, script: &ScriptData, pure_ctrl: &[bool]) -> bool {
    if expr_has_mul_div(e) {
        return false;
    }
    let mut refs = Vec::new();
    collect_expr_refs(e, &script.decl_map, &mut refs);
    refs.into_iter().all(|r| pure_ctrl[r])
}

fn push_bool_cand(
    e: &Expr,
    atom_idx: Option<usize>,
    script: &ScriptData,
    pure_ctrl: &[bool],
    seen: &mut HashSet<String>,
    out: &mut Vec<BoolCand>,
) {
    if !expr_pure_ctrl(e, script, pure_ctrl) {
        return;
    }
    let mut smt = String::new();
    e.fmt_into(&mut smt, &HashMap::new(), script);
    if seen.insert(smt.clone()) {
        let sym = if atom_idx.is_some() {
            smt
        } else {
            format!("_p_{}", out.len())
        };
        out.push(BoolCand {
            expr: e.clone(),
            sym,
            atom_idx,
        });
    }
}

fn collect_cond_leaves(
    cond: &Expr,
    script: &ScriptData,
    pure_ctrl: &[bool],
    seen: &mut HashSet<String>,
    out: &mut Vec<BoolCand>,
) {
    if let Some(name) = cond.as_atom() {
        if let Some(&idx) = script.decl_map.get(name)
            && script.decls[idx].is_bool
        {
            push_bool_cand(cond, Some(idx), script, pure_ctrl, seen, out);
        }
        return;
    }
    if let Expr::List(items) = cond
        && let Some(op) = items.first().and_then(Expr::as_atom)
    {
        if matches!(op, "and" | "or" | "not") {
            for arg in &items[1..] {
                collect_cond_leaves(arg, script, pure_ctrl, seen, out);
            }
        } else if matches!(
            op,
            "=" | "distinct"
                | "bvult"
                | "bvule"
                | "bvugt"
                | "bvuge"
                | "bvslt"
                | "bvsle"
                | "bvsgt"
                | "bvsge"
        ) {
            push_bool_cand(cond, None, script, pure_ctrl, seen, out);
        }
    }
}

fn collect_bool_ite_conds(
    e: &Expr,
    script: &ScriptData,
    pure_ctrl: &[bool],
    seen: &mut HashSet<String>,
    out: &mut Vec<BoolCand>,
) {
    if let Expr::List(items) = e {
        if items.len() == 4 && items[0].is_atom("ite") {
            collect_cond_leaves(&items[1], script, pure_ctrl, seen, out);
        }
        for item in items {
            collect_bool_ite_conds(item, script, pure_ctrl, seen, out);
        }
    }
}

fn record_bool_fact(c: &BoolCand, val: bool, facts: &mut BoolFacts) {
    if let Some(ai) = c.atom_idx {
        facts.atoms.insert(ai, val);
    } else {
        facts.exprs.insert(c.expr.clone(), val);
    }
}

fn probe_bool_side(
    session: &mut Z3Session,
    cands: &[usize],
    all_cands: &[BoolCand],
    negate: bool,
    facts: &mut BoolFacts,
) -> Result<(), TvError> {
    if cands.is_empty() {
        return Ok(());
    }
    let mk_clause = |slice: &[usize]| -> String {
        let terms: Vec<String> = slice.iter().map(|&i| all_cands[i].sym.clone()).collect();
        if negate {
            format!("(not {})", smt_and(&terms))
        } else {
            smt_or(&terms)
        }
    };
    let mut rem: Vec<usize> = cands.to_vec();
    let flip_atom = if negate { "false" } else { "true" };
    for _ in 0..4 {
        if rem.len() <= 4 {
            break;
        }
        let mut q = format!("(push 1)\n(assert {})\n(check-sat)\n", mk_clause(&rem));
        let st_out = session.run_raw_no_reset(&q)?;
        let st = st_out.lines().next().map(str::trim);
        if st == Some("unsat") {
            session.run_raw_no_reset("(pop 1)\n")?;
            for &ci in &rem {
                record_bool_fact(&all_cands[ci], negate, facts);
            }
            return Ok(());
        }
        if st != Some("sat") {
            session.run_raw_no_reset("(pop 1)\n")?;
            break;
        }
        q.clear();
        q.push_str("(get-value (");
        for (k, &ci) in rem.iter().enumerate() {
            if k > 0 {
                q.push(' ');
            }
            q.push_str(&all_cands[ci].sym);
        }
        q.push_str("))\n(pop 1)\n");
        let val_out = session.run_raw_no_reset(&q)?;
        let prev_len = rem.len();
        if let Some(SExpr::List(pairs)) = parse_all_sexprs(&val_out).and_then(|mut v| v.pop()) {
            let mut next_rem = Vec::with_capacity(rem.len());
            for (pos, &ci) in rem.iter().enumerate() {
                let flipped = pairs
                    .get(pos)
                    .and_then(|p| match p {
                        SExpr::List(kv) if kv.len() == 2 => Some(kv[1].is_atom(flip_atom)),
                        _ => None,
                    })
                    .unwrap_or(false);
                if !flipped {
                    next_rem.push(ci);
                }
            }
            rem = next_rem;
        }
        if rem.len() == prev_len {
            break;
        }
    }
    if rem.is_empty() {
        return Ok(());
    }
    let mut suspect = Vec::new();
    if rem.len() <= 8 {
        suspect.extend_from_slice(&rem);
    } else {
        let mut q_chunks = String::new();
        let chunks: Vec<&[usize]> = rem.chunks(8).collect();
        for ch in &chunks {
            let _ = writeln!(
                q_chunks,
                "(push 1)\n(assert {})\n(check-sat)\n(pop 1)",
                mk_clause(ch)
            );
        }
        let out = session.run_raw_no_reset(&q_chunks)?;
        for (ch, st) in chunks
            .iter()
            .zip(out.lines().map(str::trim).filter(|l| !l.is_empty()))
        {
            if st == "unsat" {
                for &ci in *ch {
                    record_bool_fact(&all_cands[ci], negate, facts);
                }
            } else {
                suspect.extend_from_slice(ch);
            }
        }
    }
    if !suspect.is_empty() {
        let mut q_ind = String::new();
        for &ci in &suspect {
            let cond = if negate {
                format!("(not {})", all_cands[ci].sym)
            } else {
                all_cands[ci].sym.clone()
            };
            let _ = writeln!(q_ind, "(push 1)\n(assert {cond})\n(check-sat)\n(pop 1)");
        }
        let out_ind = session.run_raw_no_reset(&q_ind)?;
        for (&ci, st) in suspect
            .iter()
            .zip(out_ind.lines().map(str::trim).filter(|l| !l.is_empty()))
        {
            if st == "unsat" {
                record_bool_fact(&all_cands[ci], negate, facts);
            }
        }
    }
    Ok(())
}

/// Probes cell-implied Boolean atoms and non-array `ite` branch conditions across
/// all partition cells in one shared-base incremental Z3 session.
pub(super) fn probe_all_cells_bool_facts(
    script: &ScriptData,
    cell_exprs: &[Expr],
    goal_expr: &Expr,
    subst: &HashMap<usize, usize>,
    envs: Option<&[Vec<EvalVal>]>,
    session: &mut Z3Session,
    rem_ms: &dyn Fn() -> u32,
) -> Result<Option<Vec<Option<BoolFacts>>>, TvError> {
    let n = script.decls.len();
    let mut needed = vec![false; n];
    let mut work = Vec::new();
    let mut refs = Vec::new();
    collect_expr_refs(goal_expr, &script.decl_map, &mut refs);
    for ce in cell_exprs {
        collect_expr_refs(ce, &script.decl_map, &mut refs);
    }
    for r in refs {
        let t = subst.get(&r).copied().unwrap_or(r);
        if !needed[t] {
            needed[t] = true;
            work.push(t);
        }
    }
    while let Some(cur) = work.pop() {
        if let Some(def) = &script.defs[cur] {
            for &dep in &def.deps {
                let t = subst.get(&dep).copied().unwrap_or(dep);
                if !needed[t] {
                    needed[t] = true;
                    work.push(t);
                }
            }
        }
    }

    let mut cell_cone = vec![false; n];
    let mut cone_work = Vec::new();
    for ce in cell_exprs {
        collect_expr_refs(ce, &script.decl_map, &mut cone_work);
    }
    for &r in &cone_work {
        cell_cone[r] = true;
    }
    while let Some(cur) = cone_work.pop() {
        if let Some(def) = &script.defs[cur] {
            for &dep in &def.deps {
                if !cell_cone[dep] {
                    cell_cone[dep] = true;
                    cone_work.push(dep);
                }
            }
        }
    }
    let mut no_mul_div = vec![false; n];
    for (i, d) in script.decls.iter().enumerate() {
        if script.defs[i].is_none() && !d.is_array {
            no_mul_div[i] = true;
        }
    }
    for &d_idx in &script.defs_order {
        if let Some(def) = &script.defs[d_idx]
            && !script.depends_on_arr[d_idx]
            && !expr_has_mul_div(&def.rhs)
            && def.deps.iter().all(|&dep| no_mul_div[dep])
        {
            no_mul_div[d_idx] = true;
        }
    }
    let mut pure_ctrl = vec![false; n];
    for i in 0..n {
        if cell_cone[i] && no_mul_div[i] {
            pure_ctrl[i] = true;
        }
    }

    let mut seen_b = HashSet::new();
    let mut bool_cands = Vec::new();
    let mut goal_refs = Vec::new();
    collect_expr_refs(goal_expr, &script.decl_map, &mut goal_refs);
    for r in goal_refs {
        if script.decls[r].is_bool {
            let e = Expr::Atom(script.decls[r].name.clone());
            push_bool_cand(
                &e,
                Some(r),
                script,
                &no_mul_div,
                &mut seen_b,
                &mut bool_cands,
            );
        }
    }
    for &d_idx in script.defs_order.iter().rev() {
        if bool_cands.len() >= MAX_CELL_BOOL_PROBES {
            break;
        }
        if needed[d_idx] && script.decls[d_idx].is_bool && no_mul_div[d_idx] {
            let e = Expr::Atom(script.decls[d_idx].name.clone());
            push_bool_cand(
                &e,
                Some(d_idx),
                script,
                &no_mul_div,
                &mut seen_b,
                &mut bool_cands,
            );
        }
    }
    for &d_idx in script.defs_order.iter().rev() {
        if bool_cands.len() >= MAX_CELL_BOOL_PROBES {
            break;
        }
        if needed[d_idx]
            && script.decls[d_idx].name.starts_with("ir_")
            && let Some(def) = &script.defs[d_idx]
        {
            collect_bool_ite_conds(&def.rhs, script, &pure_ctrl, &mut seen_b, &mut bool_cands);
        }
    }
    bool_cands.truncate(MAX_CELL_BOOL_PROBES);

    let mut b_need = vec![false; n];
    let mut b_work = Vec::new();
    let mut c_refs = Vec::new();
    for ce in cell_exprs {
        collect_expr_refs(ce, &script.decl_map, &mut c_refs);
    }
    for cand in &bool_cands {
        collect_expr_refs(&cand.expr, &script.decl_map, &mut c_refs);
    }
    for r in c_refs {
        if !b_need[r] {
            b_need[r] = true;
            b_work.push(r);
        }
    }
    let mut b_nd = vec![false; script.non_defs.len()];
    loop {
        while let Some(cur) = b_work.pop() {
            if let Some(def) = &script.defs[cur] {
                for &dep in &def.deps {
                    if !b_need[dep] {
                        b_need[dep] = true;
                        b_work.push(dep);
                    }
                }
            }
        }
        let mut added = false;
        for (ni, nd) in script.non_defs.iter().enumerate() {
            if !b_nd[ni]
                && !nd.refs.iter().any(|&r| script.depends_on_arr[r])
                && (nd.refs.is_empty() || nd.refs.iter().any(|&r| b_need[r]))
            {
                b_nd[ni] = true;
                added = true;
                for &r in &nd.refs {
                    if !b_need[r] {
                        b_need[r] = true;
                        b_work.push(r);
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    let left = rem_ms();
    if left <= 5 {
        return Ok(None);
    }
    let empty = HashMap::new();
    let uses_arr = (0..n).any(|i| b_need[i] && script.decls[i].is_array);
    let logic = if uses_arr { "QF_ABV" } else { "QF_BV" };
    let mut base = format!(
        "(set-logic {logic})\n(set-option :timeout {})\n",
        left.min(300)
    );
    for i in 0..n {
        if b_need[i] {
            let _ = writeln!(
                base,
                "(declare-const {} {})",
                script.decls[i].name, script.decls[i].sort_str
            );
        }
    }
    for &d_idx in &script.defs_order {
        if b_need[d_idx]
            && let Some(def) = &script.defs[d_idx]
        {
            base.push_str("(assert (= ");
            base.push_str(&script.decls[d_idx].name);
            base.push(' ');
            def.rhs.fmt_no_distinct(&mut base, &empty, script);
            base.push_str("))\n");
        }
    }
    for (ni, nd) in script.non_defs.iter().enumerate() {
        if b_nd[ni] {
            base.push_str("(assert ");
            nd.expr.fmt_no_distinct(&mut base, &empty, script);
            base.push_str(")\n");
        }
    }
    for cand in &bool_cands {
        if cand.atom_idx.is_none() {
            let _ = writeln!(base, "(declare-const {} Bool)", cand.sym);
            base.push_str("(assert (= ");
            base.push_str(&cand.sym);
            base.push(' ');
            cand.expr.fmt_no_distinct(&mut base, &empty, script);
            base.push_str("))\n");
        }
    }
    session.run_query(&base)?;

    let mut get_val = String::new();
    if !bool_cands.is_empty() {
        get_val.push_str("(get-value (");
        for (k, cand) in bool_cands.iter().enumerate() {
            if k > 0 {
                get_val.push(' ');
            }
            get_val.push_str(&cand.sym);
        }
        get_val.push_str("))\n");
    }

    let mut out_all = Vec::with_capacity(cell_exprs.len());
    let mut need_pop = false;
    for cell_expr in cell_exprs {
        if rem_ms() <= 5 {
            if need_pop {
                session.run_raw_no_reset("(pop 1)\n")?;
            }
            return Ok(None);
        }
        let mut q1 = String::from(if need_pop {
            "(pop 1)\n(push 1)\n(assert "
        } else {
            "(push 1)\n(assert "
        });
        cell_expr.fmt_no_distinct(&mut q1, &empty, script);
        q1.push_str(")\n(check-sat)\n");
        let out1 = session.run_raw_no_reset(&q1)?;
        need_pop = true;
        match out1.lines().next().map(str::trim) {
            Some("unsat") => {
                out_all.push(None);
                continue;
            }
            Some("sat") => {}
            _ => {
                out_all.push(Some(BoolFacts::default()));
                continue;
            }
        }
        let mut facts = BoolFacts::default();
        if !bool_cands.is_empty() {
            let mut env_seen_true = vec![false; bool_cands.len()];
            let mut env_seen_false = vec![false; bool_cands.len()];
            if let Some(eval_envs) = envs {
                for env in eval_envs {
                    if !matches!(
                        eval_expr(cell_expr, env, &script.decl_map),
                        EvalVal::Bv(1, 1)
                    ) {
                        continue;
                    }
                    for (ci, cand) in bool_cands.iter().enumerate() {
                        if env_seen_true[ci] && env_seen_false[ci] {
                            continue;
                        }
                        match eval_expr(&cand.expr, env, &script.decl_map) {
                            EvalVal::Bv(1, 1) => env_seen_true[ci] = true,
                            EvalVal::Bv(0, 1) => env_seen_false[ci] = true,
                            _ => {}
                        }
                    }
                }
            }
            let val_out = session.run_raw_no_reset(&get_val)?;
            let mut model_true = Vec::new();
            let mut model_false = Vec::new();
            if let Some(SExpr::List(pairs)) = parse_all_sexprs(&val_out).and_then(|mut v| v.pop()) {
                for (ci, pair) in pairs.iter().enumerate() {
                    if ci < bool_cands.len()
                        && let SExpr::List(kv) = pair
                        && kv.len() == 2
                    {
                        if kv[1].is_atom("true") && !env_seen_false[ci] {
                            model_true.push(ci);
                        } else if kv[1].is_atom("false") && !env_seen_true[ci] {
                            model_false.push(ci);
                        }
                    }
                }
            }
            probe_bool_side(session, &model_false, &bool_cands, false, &mut facts)?;
            probe_bool_side(session, &model_true, &bool_cands, true, &mut facts)?;
        }
        need_pop = true;
        out_all.push(Some(facts));
    }
    if need_pop {
        session.run_raw_no_reset("(pop 1)\n")?;
    }
    Ok(Some(out_all))
}
