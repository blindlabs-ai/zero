use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::tv::sexpr::{SExpr, parse_all_sexprs};
use crate::tv::smt2::{TvError, Z3Session, smt_and, smt_or};

use super::eval::{EvalVal, Expr, ScriptData, collect_expr_refs, eval_expr};
use super::eval_parse::is_ir_sym;
use super::primary_session;
use super::render_script::pow2_mul_as_shl;

const MAX_CELL_BOOL_PROBES: usize = 256;

#[derive(Default)]
pub(in crate::tv::x86_decode::cutpoint) struct BoolFacts {
    pub atoms: HashMap<usize, bool>,
    pub exprs: HashMap<Expr, bool>,
}

struct BoolCand {
    expr: Expr,
    sym: String,
    atom_idx: Option<usize>,
}

fn expr_has_mul_div(e: &Expr) -> bool {
    let Expr::List(items) = e else {
        return false;
    };
    if let Some(op) = items.first().and_then(Expr::as_atom) {
        if let Some((arg, _, _)) = pow2_mul_as_shl(items) {
            return expr_has_mul_div(arg);
        }
        if matches!(
            op,
            "bvmul"
                | "bvurem"
                | "bvudiv"
                | "bvsrem"
                | "bvsdiv"
                | "fp.mul"
                | "fp.div"
                | "fp.fma"
                | "fp.sqrt"
        ) {
            return true;
        }
    }
    items.iter().any(expr_has_mul_div)
}

fn expr_pure_ctrl(e: &Expr, script: &ScriptData, pure_ctrl: &[bool]) -> bool {
    if expr_has_mul_div(e) || super::fp_cut::expr_uses_fp(e) {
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
    if let Some(idx) = cond.sym_idx(&script.decl_map) {
        if script.decls[idx].is_bool {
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
        ) || super::fp_cut::is_fp_cmp_op(op)
        {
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
    probe_deadline: Instant,
    rem_ms: &(dyn Fn() -> u32 + Sync),
    facts: &mut BoolFacts,
) -> Result<(), TvError> {
    if cands.is_empty() {
        return Ok(());
    }
    let expired = || rem_ms() <= 5 || Instant::now() >= probe_deadline;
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
        if rem.len() <= 4 || expired() {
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
        if st != Some("sat") || expired() {
            session.run_raw_no_reset("(pop 1)\n")?;
            if st != Some("sat") {
                break;
            }
            return Ok(());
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
    if rem.is_empty() || expired() {
        return Ok(());
    }
    let mut suspect = Vec::new();
    if rem.len() <= 8 {
        suspect.extend_from_slice(&rem);
    } else {
        let chunks: Vec<&[usize]> = rem.chunks(8).collect();
        for sub in chunks.chunks(4) {
            if expired() {
                return Ok(());
            }
            let mut q_chunks = String::new();
            for ch in sub {
                let _ = writeln!(
                    q_chunks,
                    "(push 1)\n(assert {})\n(check-sat)\n(pop 1)",
                    mk_clause(ch)
                );
            }
            let out = session.run_raw_no_reset(&q_chunks)?;
            for (ch, st) in sub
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
    }
    for sub in suspect.chunks(4) {
        if expired() {
            return Ok(());
        }
        let mut q_ind = String::new();
        for &ci in sub {
            let cond = if negate {
                format!("(not {})", all_cands[ci].sym)
            } else {
                all_cands[ci].sym.clone()
            };
            let _ = writeln!(q_ind, "(push 1)\n(assert {cond})\n(check-sat)\n(pop 1)");
        }
        let out_ind = session.run_raw_no_reset(&q_ind)?;
        for (&ci, st) in sub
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
/// all partition cells, sharding cells across available Z3 sessions.
fn probe_cell_bool_facts(
    script: &ScriptData,
    cell_expr: &Expr,
    empty: &HashMap<usize, usize>,
    get_val: &str,
    bool_cands: &[BoolCand],
    envs: Option<&[Vec<EvalVal>]>,
    session: &mut Z3Session,
    need_pop: &mut bool,
    probe_deadline: Instant,
    rem_ms: &(dyn Fn() -> u32 + Sync),
) -> Result<Option<Option<BoolFacts>>, TvError> {
    if Instant::now() >= probe_deadline {
        return Ok(Some(Some(BoolFacts::default())));
    }
    let mut q1 = String::from(if *need_pop {
        "(pop 1)\n(push 1)\n(assert "
    } else {
        "(push 1)\n(assert "
    });
    cell_expr.fmt_no_distinct(&mut q1, empty, script);
    q1.push_str(")\n(check-sat)\n");
    let out1 = session.run_raw_no_reset(&q1)?;
    *need_pop = true;
    match out1.lines().next().map(str::trim) {
        Some("unsat") => return Ok(Some(None)),
        Some("sat") => {}
        _ => return Ok(Some(Some(BoolFacts::default()))),
    }
    let mut facts = BoolFacts::default();
    if !bool_cands.is_empty() {
        let mut env_seen_true = vec![false; bool_cands.len()];
        let mut env_seen_false = vec![false; bool_cands.len()];
        let mut env_cell_sat = false;
        if let Some(eval_envs) = envs {
            for env in eval_envs {
                if !matches!(
                    eval_expr(cell_expr, env, &script.decl_map),
                    EvalVal::Bv(1, 1)
                ) {
                    continue;
                }
                env_cell_sat = true;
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
        let all_falsified =
            env_cell_sat && (0..bool_cands.len()).all(|ci| env_seen_true[ci] && env_seen_false[ci]);
        if !all_falsified {
            let val_out = session.run_raw_no_reset(get_val)?;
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
            probe_bool_side(
                session,
                &model_false,
                bool_cands,
                false,
                probe_deadline,
                rem_ms,
                &mut facts,
            )?;
            if rem_ms() <= 5 {
                return Ok(None);
            }
            if Instant::now() < probe_deadline {
                probe_bool_side(
                    session,
                    &model_true,
                    bool_cands,
                    true,
                    probe_deadline,
                    rem_ms,
                    &mut facts,
                )?;
            }
        }
    }
    Ok(Some(Some(facts)))
}

pub(in crate::tv::x86_decode::cutpoint) fn probe_all_cells_bool_facts(
    script: &ScriptData,
    cell_exprs: &[Expr],
    goal_expr: &Expr,
    subst: &HashMap<usize, usize>,
    envs: Option<&[Vec<EvalVal>]>,
    sessions: &mut [Z3Session],
    rem_ms: &(dyn Fn() -> u32 + Sync),
) -> Result<Option<Vec<Option<BoolFacts>>>, TvError> {
    if cell_exprs.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let _ = primary_session(sessions)?;
    let n = script.decls.len();
    let lut = super::render::build_subst_lut(script, subst);
    let mut needed = vec![false; n];
    let mut work = Vec::new();
    let mut refs = Vec::new();
    collect_expr_refs(goal_expr, &script.decl_map, &mut refs);
    for ce in cell_exprs {
        collect_expr_refs(ce, &script.decl_map, &mut refs);
    }
    for r in refs {
        let t = lut.target[r];
        if !needed[t] {
            needed[t] = true;
            work.push(t);
        }
    }
    while let Some(cur) = work.pop() {
        if let Some(def) = &script.defs[cur] {
            for &dep in &def.deps {
                let t = lut.target[dep];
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
            && !script.decls[d_idx].is_fp32
            && !expr_has_mul_div(&def.rhs)
            && !super::fp_cut::expr_uses_fp(&def.rhs)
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
            && is_ir_sym(&script.decls[d_idx].name)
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
                && !super::fp_cut::expr_uses_fp(&nd.expr)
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
    let uses_fp = script.uses_fp
        && (0..n).any(|i| {
            b_need[i]
                && (script.decls[i].is_fp32
                    || script.defs[i]
                        .as_ref()
                        .is_some_and(|d| super::fp_cut::expr_uses_fp(&d.rhs)))
        });
    let logic = super::fp_cut::smt_logic_for(uses_arr, uses_fp);
    let expanded = super::is_expanded_profile(script);
    let probe_ms = if expanded {
        u64::from((left / 3).max(40))
    } else {
        (u64::from(left) * 2 / 3).max(40)
    };
    let probe_deadline = Instant::now() + Duration::from_millis(probe_ms);
    let cell_timeout = left.min(if expanded { 100 } else { 250 });
    let mut base = format!("(set-logic {logic})\n(set-option :timeout {cell_timeout})\n");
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
    let workers = sessions.len().min(cell_exprs.len()).max(1);
    let next = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    let run_worker =
        |sess: &mut Z3Session| -> Result<Option<Vec<(usize, Option<BoolFacts>)>>, TvError> {
            sess.run_query(&base)?;
            let mut local = Vec::new();
            let mut need_pop = false;
            loop {
                if aborted.load(Ordering::Relaxed) || rem_ms() <= 5 {
                    aborted.store(true, Ordering::Relaxed);
                    if need_pop {
                        sess.run_raw_no_reset("(pop 1)\n")?;
                    }
                    return Ok(None);
                }
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= cell_exprs.len() {
                    break;
                }
                match probe_cell_bool_facts(
                    script,
                    &cell_exprs[idx],
                    &empty,
                    &get_val,
                    &bool_cands,
                    envs,
                    sess,
                    &mut need_pop,
                    probe_deadline,
                    rem_ms,
                )? {
                    Some(cell_facts) => local.push((idx, cell_facts)),
                    None => {
                        aborted.store(true, Ordering::Relaxed);
                        if need_pop {
                            sess.run_raw_no_reset("(pop 1)\n")?;
                        }
                        return Ok(None);
                    }
                }
            }
            if need_pop {
                sess.run_raw_no_reset("(pop 1)\n")?;
            }
            Ok(Some(local))
        };

    let mut out_all: Vec<Option<BoolFacts>> = (0..cell_exprs.len()).map(|_| None).collect();
    if workers == 1 {
        let Some(local) = run_worker(&mut sessions[0])? else {
            return Ok(None);
        };
        for (idx, cf) in local {
            out_all[idx] = cf;
        }
    } else {
        let per_worker: Vec<Result<Option<Vec<(usize, Option<BoolFacts>)>>, TvError>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for sess in sessions.iter_mut().take(workers) {
                    handles.push(scope.spawn(|| run_worker(sess)));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(TvError::Z3Protocol(
                                "probe_facts worker panicked".to_owned(),
                            ))
                        })
                    })
                    .collect()
            });
        for res in per_worker {
            let Some(local) = res? else {
                return Ok(None);
            };
            for (idx, cf) in local {
                out_all[idx] = cf;
            }
        }
    }
    Ok(Some(out_all))
}
