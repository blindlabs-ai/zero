//! Sound simulation-guided cut-point equivalence prover for bounded loop TV.
//!
//! Concrete DAG evaluation is strictly an untrusted candidate proposer: every
//! cut-point substitution MUST be proved `UNSAT` by Z3 (with global lemmas
//! proved under `ir_bound_preconds` alone, and cell-scoped lemmas strictly
//! confined to `cell_k`), frontier upper-bit invariants are derived strictly
//! syntactically, and the final verdict always comes from Z3.

mod discover;
pub(crate) mod eval;
mod eval_parse;
mod eval_wide;
mod fp_cut;
mod probe;
mod probe_envs;
mod probe_facts;
mod render;
mod render_script;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::tv::smt2::{SmtBuilder, TvError, TvVerdict, Z3Session, resolve_z3_bin};
use crate::tv::smt2_prune::prune_and_ackermannize;

use self::discover::discover_and_prove_cutpoints;
use self::eval::{
    EvalVal, Expr, FastMap, ScriptData, eval_expr, parse_expr_bv_lit, parse_indexed_extend,
    parse_indexed_extract, parse_one_expr, parse_script_data_with_tail,
};
use self::probe::{
    BoolFacts, build_eval_envs, probe_all_cells_bool_facts, try_pinned_full,
    validate_sat_model_on_full,
};
use self::render::{cell_check_cmd, collect_free_syms};
use self::render_script::{cell_needed_mask, render_cell_script};

const CUTPOINT_Z3_TIMEOUT_MS: u32 = 80;
const CUTPOINT_FALLBACK_TIMEOUT_MS: u32 = 25;
const FAST_CELL_DEF_THRESHOLD: usize = 250;
const LEAN_FAST_CELL_TIMEOUT_MS: u32 = 100;
const EXPANDED_FAST_CELL_TIMEOUT_MS: u32 = 180;
const CUTPOINT_WORKERS: usize = 8;

fn is_expanded_profile(script: &ScriptData) -> bool {
    script.uses_fp || script.has_vec128 || script.has_sdiv_rem
}

fn representative_cell_order(len: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(len);
    if len == 0 {
        return out;
    }
    let last = len - 1;
    for cand in [0, 1, 8, 16, last, 4] {
        if cand < len && !out.contains(&cand) {
            out.push(cand);
        }
    }
    for idx in 0..len {
        if !out.contains(&idx) {
            out.push(idx);
        }
    }
    out
}

fn primary_session(sessions: &mut [Z3Session]) -> Result<&mut Z3Session, TvError> {
    sessions
        .first_mut()
        .ok_or_else(|| TvError::Z3Protocol("missing Z3 session".to_owned()))
}

enum CellCheck {
    Unsat,
    Counterexample(String),
    Unresolved(String),
}

struct CellCheckCtx<'a> {
    script: &'a ScriptData,
    subst: &'a HashMap<usize, usize>,
    bool_facts: &'a BoolFacts,
    envs: Option<&'a [Vec<EvalVal>]>,
    deadline: Instant,
}

pub(super) fn fetch_live_model(session: &mut Z3Session) -> Option<String> {
    let raw = session.run_raw_no_reset("(get-model)\n").ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Checks one rendered cell query; if `sat` with pruned `non_defs`, always
/// re-checks with `include_all_non_defs = true` before emitting `Counterexample`.
fn check_cell_or_recheck(
    ctx: &CellCheckCtx<'_>,
    cell_expr: &Expr,
    goal_expr: &Expr,
    timeout_ms: u32,
    full_timeout_ms: u32,
    session: &mut Z3Session,
) -> Result<CellCheck, TvError> {
    let (prepared, skipped_nd) = render_cell_script(
        ctx.script,
        cell_expr,
        goal_expr,
        ctx.subst,
        ctx.bool_facts,
        timeout_ms,
        false,
    );
    let cmd = cell_check_cmd(&prepared, timeout_ms);
    // Wall guard well below `4 * ms + 5 s`: probe waves must not outlive their budget.
    let wall_ms = u64::from(timeout_ms) * 2 + 1_000;
    let out = session.run_query_wall(&format!("{prepared}{cmd}"), wall_ms)?;
    let line0 = out.lines().next().map(str::trim).unwrap_or("");
    let has_facts = !ctx.bool_facts.atoms.is_empty() || !ctx.bool_facts.exprs.is_empty();
    match line0 {
        "unsat" => Ok(CellCheck::Unsat),
        "sat" if !skipped_nd && !has_facts => match fetch_live_model(session) {
            Some(model) => Ok(CellCheck::Counterexample(model)),
            None => Ok(CellCheck::Unresolved("model unavailable".to_owned())),
        },
        "sat" => {
            let expanded = is_expanded_profile(ctx.script);
            let empty_facts = BoolFacts::default();
            let render_full = |facts: &BoolFacts, ms: u32| {
                render_cell_script(ctx.script, cell_expr, goal_expr, ctx.subst, facts, ms, true).0
            };
            if expanded && skipped_nd && has_facts {
                let ff_prep = render_full(ctx.bool_facts, full_timeout_ms);
                let ff_cmd = cell_check_cmd(&ff_prep, full_timeout_ms);
                let ff_out = session.run_query(&format!("{ff_prep}{ff_cmd}"))?;
                match ff_out.lines().next().map(str::trim).unwrap_or("") {
                    "unsat" => return Ok(CellCheck::Unsat),
                    "sat" => {}
                    other => {
                        let full_prep = render_full(&empty_facts, full_timeout_ms);
                        if let Some(m) = validate_sat_model_on_full(
                            ctx.script,
                            ctx.envs,
                            cell_expr,
                            (&prepared, &full_prep),
                            (timeout_ms, ctx.deadline),
                            session,
                        )? {
                            return Ok(CellCheck::Counterexample(m));
                        }
                        return Ok(CellCheck::Unresolved(other.to_owned()));
                    }
                }
            }
            let full_prep = render_full(&empty_facts, full_timeout_ms);
            if !expanded
                && let Some(m) = validate_sat_model_on_full(
                    ctx.script,
                    ctx.envs,
                    cell_expr,
                    (&prepared, &full_prep),
                    (timeout_ms, ctx.deadline),
                    session,
                )?
            {
                return Ok(CellCheck::Counterexample(m));
            }
            let rem_f = u32::try_from(
                ctx.deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )
            .unwrap_or(0);
            if rem_f <= 5 {
                return Ok(CellCheck::Unresolved("timeout".to_owned()));
            }
            let eff_f = full_timeout_ms.min(rem_f);
            let full_prep = if eff_f < full_timeout_ms {
                render_full(&empty_facts, eff_f)
            } else {
                full_prep
            };
            let full_cmd = cell_check_cmd(&full_prep, eff_f);
            let full_out = session.run_query(&format!("{full_prep}{full_cmd}"))?;
            match full_out.lines().next().map(str::trim).unwrap_or("") {
                "unsat" => Ok(CellCheck::Unsat),
                "sat" => match fetch_live_model(session) {
                    Some(model) => Ok(CellCheck::Counterexample(model)),
                    None => Ok(CellCheck::Unresolved("model unavailable".to_owned())),
                },
                other => {
                    if expanded
                        && let Some(m) = validate_sat_model_on_full(
                            ctx.script,
                            ctx.envs,
                            cell_expr,
                            (&prepared, &full_prep),
                            (timeout_ms, ctx.deadline),
                            session,
                        )?
                    {
                        return Ok(CellCheck::Counterexample(m));
                    }
                    Ok(CellCheck::Unresolved(other.to_owned()))
                }
            }
        }
        other => Ok(CellCheck::Unresolved(other.to_owned())),
    }
}

fn run_one_cell_fast(
    shared: &CellFallbackCtx<'_>,
    cell_expr: &Expr,
    bool_facts: &BoolFacts,
    fast_cell_ms: u32,
    sess: &mut Z3Session,
) -> Result<CellCheck, TvError> {
    let left = u32::try_from(
        shared
            .budget
            .saturating_sub(shared.start.elapsed())
            .as_millis(),
    )
    .unwrap_or(u32::MAX);
    if left == 0 {
        return Ok(CellCheck::Unresolved("timeout".to_owned()));
    }
    let fast_ms = left.min(fast_cell_ms).max(1);
    let fast_ctx = CellCheckCtx {
        script: shared.script,
        subst: shared.base_subst,
        bool_facts,
        envs: shared.global_envs,
        deadline: shared.start + shared.budget,
    };
    check_cell_or_recheck(
        &fast_ctx,
        cell_expr,
        shared.goal_expr,
        fast_ms,
        fast_ms,
        sess,
    )
}

fn work_steal_cells<T: Sync, F>(
    items: &[T],
    cell_index: impl Fn(&T) -> usize + Sync,
    stop_on_unresolved: bool,
    sessions: &mut [Z3Session],
    run_item: F,
) -> Result<Vec<(usize, usize, CellCheck)>, TvError>
where
    F: Fn(&mut Z3Session, &T) -> Result<CellCheck, TvError> + Sync,
{
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let workers = sessions.len().min(items.len());
    let per_worker: Vec<Result<Vec<(usize, usize, CellCheck)>, TvError>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = sessions
                .iter_mut()
                .take(workers)
                .map(|sess| {
                    scope.spawn(|| -> Result<Vec<(usize, usize, CellCheck)>, TvError> {
                        let mut hits = Vec::new();
                        while !stop.load(Ordering::Relaxed) {
                            let pos = next.fetch_add(1, Ordering::Relaxed);
                            if pos >= items.len() {
                                break;
                            }
                            let item = &items[pos];
                            let res = run_item(sess, item)?;
                            let should_stop = matches!(res, CellCheck::Counterexample(_))
                                || (stop_on_unresolved && matches!(res, CellCheck::Unresolved(_)));
                            if !matches!(res, CellCheck::Unsat) {
                                hits.push((pos, cell_index(item), res));
                            }
                            if should_stop {
                                stop.store(true, Ordering::Relaxed);
                                break;
                            }
                        }
                        Ok(hits)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(TvError::Z3Protocol("cell worker panicked".to_owned()))
                    })
                })
                .collect()
        });
    let mut hits = Vec::new();
    for res in per_worker {
        hits.extend(res?);
    }
    hits.sort_unstable_by_key(|(pos, _, _)| *pos);
    Ok(hits)
}

fn verdict_from_hits(
    hits: &[(usize, usize, CellCheck)],
    report_unresolved: bool,
) -> Option<TvVerdict> {
    for (_, _, res) in hits {
        if let CellCheck::Counterexample(model) = res {
            return Some(TvVerdict::Counterexample(model.clone()));
        }
    }
    if report_unresolved {
        for (_, k, res) in hits {
            if let CellCheck::Unresolved(other) = res {
                return Some(TvVerdict::Unknown(format!("cell {k}: {other}")));
            }
        }
    }
    None
}

fn finish_unresolved(
    shared: &CellFallbackCtx<'_>,
    unresolved: Vec<(usize, &Expr, &BoolFacts)>,
    sessions: &mut [Z3Session],
) -> Result<Option<TvVerdict>, TvError> {
    if unresolved.is_empty() {
        return Ok(None);
    }
    if unresolved.len() == 1 || sessions.len() <= 1 {
        for (k, cell_expr, bool_facts) in unresolved {
            match solve_cell_fallback(shared, cell_expr, bool_facts, sessions)? {
                CellCheck::Unsat => {}
                CellCheck::Counterexample(model) => {
                    return Ok(Some(TvVerdict::Counterexample(model)));
                }
                CellCheck::Unresolved(other) => {
                    return Ok(Some(TvVerdict::Unknown(format!("cell {k}: {other}"))));
                }
            }
        }
        return Ok(None);
    }
    let hits = work_steal_cells(
        &unresolved,
        |&(k, _, _)| k,
        true,
        sessions,
        |sess, &(_, cell_expr, bool_facts)| {
            solve_cell_fallback(shared, cell_expr, bool_facts, std::slice::from_mut(sess))
        },
    )?;
    Ok(verdict_from_hits(&hits, true))
}

fn discharge_active_cells(
    shared: &CellFallbackCtx<'_>,
    active_cells: &[(usize, &Expr, BoolFacts)],
    fast_cell_ms: u32,
    sessions: &mut [Z3Session],
) -> Result<Option<TvVerdict>, TvError> {
    if active_cells.is_empty() {
        return Ok(None);
    }
    if sessions.len() <= 1 || active_cells.len() <= 1 {
        let mut unresolved = Vec::new();
        {
            let sess = primary_session(sessions)?;
            for (k, cell_expr, bool_facts) in active_cells {
                match run_one_cell_fast(shared, cell_expr, bool_facts, fast_cell_ms, sess)? {
                    CellCheck::Unsat => {}
                    CellCheck::Counterexample(model) => {
                        return Ok(Some(TvVerdict::Counterexample(model)));
                    }
                    CellCheck::Unresolved(_) => {
                        unresolved.push((*k, *cell_expr, bool_facts));
                    }
                }
            }
        }
        return finish_unresolved(shared, unresolved, sessions);
    }

    let hits = work_steal_cells(
        active_cells,
        |&(k, _, _)| k,
        false,
        sessions,
        |sess, &(_, cell_expr, ref bool_facts)| {
            run_one_cell_fast(shared, cell_expr, bool_facts, fast_cell_ms, sess)
        },
    )?;
    if let Some(v) = verdict_from_hits(&hits, false) {
        return Ok(Some(v));
    }
    let unresolved: Vec<(usize, &Expr, &BoolFacts)> = hits
        .into_iter()
        .filter_map(|(pos, k, res)| match res {
            CellCheck::Unresolved(_) => {
                let (_, cell_expr, bool_facts) = &active_cells[pos];
                Some((k, *cell_expr, bool_facts))
            }
            _ => None,
        })
        .collect();
    finish_unresolved(shared, unresolved, sessions)
}

/// Solves a Z3-certified exhaustive partition via global (`ir_bound_preconds`-only)
/// and strictly cell-scoped simulation-guided cut-points across persistent Z3 sessions.
pub(in crate::tv::x86_decode) fn solve_partition_with_cutpoints(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    effective_ms: u32,
    partition: &[String],
    goal: &str,
    prefer_sat_first: bool,
) -> Result<TvVerdict, TvError> {
    if effective_ms <= 5 {
        return Ok(TvVerdict::Unknown("timeout".to_owned()));
    }
    let raw_body = builder.render_body(effective_ms);
    if let Some(verdict) = solve_raw_partition_with_cutpoints_with_mode(
        &raw_body,
        z3_path,
        effective_ms,
        partition,
        goal,
        None,
        prefer_sat_first,
    )? {
        return Ok(verdict);
    }
    builder.check_sat_slices_with_z3(z3_path, effective_ms, &[goal.to_owned()])
}

fn try_eval_envs_counterexample(
    script: &ScriptData,
    cell_exprs: &[Expr],
    goal_expr: &Expr,
    global_subst: &HashMap<usize, usize>,
    envs: &[Vec<EvalVal>],
    sess: &mut Z3Session,
    rem_ms: &dyn Fn() -> u32,
) -> Result<Option<TvVerdict>, TvError> {
    let empty_facts = BoolFacts::default();
    for env in envs {
        if rem_ms() <= 20 {
            break;
        }
        for cell_expr in cell_exprs {
            if rem_ms() <= 20 {
                break;
            }
            if matches!(
                eval_expr(cell_expr, env, &script.decl_map),
                EvalVal::Bv(1, 1)
            ) && matches!(
                eval_expr(goal_expr, env, &script.decl_map),
                EvalVal::Bv(1, 1)
            ) {
                let (full_prep, _) = render_cell_script(
                    script,
                    cell_expr,
                    goal_expr,
                    global_subst,
                    &empty_facts,
                    rem_ms().min(300).max(1),
                    true,
                );
                let full_free = collect_free_syms(script, &full_prep);
                if !full_free.is_empty()
                    && let Some(model) = try_pinned_full(
                        script,
                        &full_prep,
                        &full_free,
                        None,
                        Some(env.as_slice()),
                        sess,
                    )?
                {
                    return Ok(Some(TvVerdict::Counterexample(model)));
                }
            }
        }
    }
    Ok(None)
}

fn run_sat_probe_wave(
    ctx: &CellCheckCtx<'_>,
    cell_exprs: &[Expr],
    goal_expr: &Expr,
    indices: &[usize],
    probe_ms: u32,
    sessions: &mut [Z3Session],
) -> Result<Option<TvVerdict>, TvError> {
    if indices.is_empty() {
        return Ok(None);
    }
    let probe_cells: Vec<(usize, &Expr)> = indices.iter().map(|&k| (k, &cell_exprs[k])).collect();
    let hits = work_steal_cells(
        &probe_cells,
        |(k, _)| *k,
        false,
        sessions,
        |sess, &(_, ce)| check_cell_or_recheck(ctx, ce, goal_expr, probe_ms, probe_ms, sess),
    )?;
    Ok(match verdict_from_hits(&hits, false) {
        Some(TvVerdict::Counterexample(m)) => Some(TvVerdict::Counterexample(m)),
        _ => None,
    })
}

#[cfg(test)]
pub(crate) fn solve_raw_partition_with_cutpoints(
    raw_body: &str,
    z3_path: Option<&Path>,
    effective_ms: u32,
    partition: &[String],
    goal: &str,
) -> Result<Option<TvVerdict>, TvError> {
    solve_raw_partition_with_cutpoints_capped(
        raw_body,
        z3_path,
        effective_ms,
        partition,
        goal,
        None,
    )
}

fn not_expr(e: Expr) -> Expr {
    Expr::List(vec![Expr::Atom("not".to_owned()), e])
}

fn and_expr(mut parts: Vec<Expr>) -> Expr {
    if parts.len() == 1 {
        return parts.pop().unwrap();
    }
    let mut items = Vec::with_capacity(parts.len() + 1);
    items.push(Expr::Atom("and".to_owned()));
    items.extend(parts);
    Expr::List(items)
}

fn is_plain_arr_or_non_ite(script: &ScriptData, e: &Expr) -> bool {
    let Some(idx) = e.sym_idx(&script.decl_map) else {
        return false;
    };
    script.defs[idx].is_none()
}

fn peel_bv_wrapper<'a>(script: &'a ScriptData, mut cur: &'a Expr) -> &'a Expr {
    for _ in 0..16 {
        if let Some(idx) = cur.sym_idx(&script.decl_map)
            && let Some(def) = &script.defs[idx]
        {
            cur = &def.rhs;
        } else if let Expr::List(items) = cur
            && items.len() == 2
            && (parse_indexed_extend(&items[0]).is_some()
                || parse_indexed_extract(&items[0]).is_some())
        {
            cur = &items[1];
        } else if let Expr::List(items) = cur
            && items.len() == 3
            && items[0].is_atom("bvand")
        {
            if parse_expr_bv_lit(&items[1]).is_some() {
                cur = &items[2];
            } else if parse_expr_bv_lit(&items[2]).is_some() {
                cur = &items[1];
            } else {
                break;
            }
        } else {
            break;
        }
    }
    cur
}

fn extract_ite_store_steps(script: &ScriptData, root: &Expr) -> Option<Vec<(Expr, bool)>> {
    let mut cur = root;
    let mut steps = Vec::new();
    for _ in 0..4 {
        let resolved = peel_bv_wrapper(script, cur);
        let Expr::List(items) = resolved else {
            break;
        };
        if items.len() != 4 || !items[0].is_atom("ite") {
            break;
        }
        let cond = &items[1];
        let mut refs = Vec::new();
        self::eval::collect_expr_refs(cond, &script.decl_map, &mut refs);
        if fp_cut::expr_uses_fp(cond) || refs.iter().any(|&r| script.depends_on_arr[r]) {
            return None;
        }
        let then_plain = is_plain_arr_or_non_ite(script, &items[2]);
        let else_plain = is_plain_arr_or_non_ite(script, &items[3]);
        if then_plain && !else_plain {
            steps.push((cond.clone(), true));
            cur = &items[3];
        } else if else_plain && !then_plain {
            steps.push((cond.clone(), false));
            cur = &items[2];
        } else {
            break;
        }
    }
    (steps.len() >= 2).then_some(steps)
}

fn refine_ite_store_partition(
    script: &ScriptData,
    goal_expr: &Expr,
    cell_exprs: Vec<Expr>,
) -> Vec<Expr> {
    if !script.uses_fp || cell_exprs.len() != 1 {
        return cell_exprs;
    }
    let (lhs, rhs) = match goal_expr {
        Expr::List(items) if items.len() == 3 && items[0].is_atom("distinct") => {
            (&items[1], &items[2])
        }
        Expr::List(items) if items.len() == 2 && items[0].is_atom("not") => {
            let Expr::List(eq) = &items[1] else {
                return cell_exprs;
            };
            if eq.len() != 3 || !eq[0].is_atom("=") {
                return cell_exprs;
            }
            (&eq[1], &eq[2])
        }
        _ => return cell_exprs,
    };
    let steps =
        extract_ite_store_steps(script, rhs).or_else(|| extract_ite_store_steps(script, lhs));
    let Some(steps) = steps else {
        return cell_exprs;
    };
    let cell0 = cell_exprs.into_iter().next().unwrap();
    let mut out = Vec::with_capacity(steps.len() + 1);
    let mut enters = Vec::with_capacity(steps.len());
    for (cond, bypass_is_then) in &steps {
        let bypass = if *bypass_is_then {
            cond.clone()
        } else {
            not_expr(cond.clone())
        };
        let enter = if *bypass_is_then {
            not_expr(cond.clone())
        } else {
            cond.clone()
        };
        let mut conj = Vec::with_capacity(enters.len() + 2);
        conj.push(cell0.clone());
        conj.extend(enters.iter().cloned());
        conj.push(bypass);
        out.push(and_expr(conj));
        enters.push(enter);
    }
    let mut last = Vec::with_capacity(enters.len() + 1);
    last.push(cell0);
    last.extend(enters);
    out.push(and_expr(last));
    out
}

fn is_cp_pin_atom(expr: &Expr, pin_idx: Option<usize>) -> bool {
    matches!(expr, Expr::Sym(id) if Some(*id) == pin_idx) || expr.is_atom("__cp_pin")
}

fn unwrap_cp_pin(expr: Expr, pin_idx: Option<usize>) -> Option<Expr> {
    if is_cp_pin_atom(&expr, pin_idx) {
        return Some(Expr::Atom("false".to_owned()));
    }
    if expr.is_atom("true") {
        return Some(Expr::Atom("true".to_owned()));
    }
    let Expr::List(items) = expr else {
        return None;
    };
    if !items.first().is_some_and(|h| h.is_atom("or")) {
        return None;
    }
    let mut saw_pin = false;
    let mut rest = Vec::with_capacity(items.len().saturating_sub(1));
    for item in items.into_iter().skip(1) {
        if is_cp_pin_atom(&item, pin_idx) {
            saw_pin = true;
        } else {
            rest.push(item);
        }
    }
    if !saw_pin {
        return None;
    }
    Some(match rest.len() {
        0 => Expr::Atom("false".to_owned()),
        1 => rest.pop().unwrap(),
        _ => {
            let mut out = Vec::with_capacity(rest.len() + 1);
            out.push(Expr::Atom("or".to_owned()));
            out.extend(rest);
            Expr::List(out)
        }
    })
}

fn is_smt_literal_or_kw(s: &str) -> bool {
    matches!(
        s,
        "true"
            | "false"
            | "RNE"
            | "RNA"
            | "RTP"
            | "RTN"
            | "RTZ"
            | "roundNearestTiesToEven"
            | "roundNearestTiesToAway"
            | "roundTowardPositive"
            | "roundTowardNegative"
            | "roundTowardZero"
    ) || s.starts_with("#x")
        || s.starts_with("#b")
        || s.starts_with(':')
        || (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}

fn has_uninterned_sym(expr: &Expr, decl_map: &FastMap<String, usize>) -> bool {
    match expr {
        Expr::Sym(_) => false,
        Expr::Atom(s) => !decl_map.contains_key(s.as_str()) && !is_smt_literal_or_kw(s),
        Expr::List(items) => {
            let Some(head) = items.first() else {
                return false;
            };
            if head.is_atom("_") || head.is_atom("as") {
                return false;
            }
            items[1..].iter().any(|c| has_uninterned_sym(c, decl_map))
        }
    }
}

pub(crate) fn solve_raw_partition_with_cutpoints_capped(
    raw_body: &str,
    z3_path: Option<&Path>,
    effective_ms: u32,
    partition: &[String],
    goal: &str,
    worker_cap_override: Option<usize>,
) -> Result<Option<TvVerdict>, TvError> {
    solve_raw_partition_with_cutpoints_with_mode(
        raw_body,
        z3_path,
        effective_ms,
        partition,
        goal,
        worker_cap_override,
        false,
    )
}

fn solve_raw_partition_with_cutpoints_with_mode(
    raw_body: &str,
    z3_path: Option<&Path>,
    effective_ms: u32,
    partition: &[String],
    goal: &str,
    worker_cap_override: Option<usize>,
    prefer_sat_first: bool,
) -> Result<Option<TvVerdict>, TvError> {
    if effective_ms <= 5 {
        return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
    }
    let start = Instant::now();
    let budget = Duration::from_millis(u64::from(effective_ms));
    if raw_body.contains("__cp_pin")
        || goal.contains("__cp_pin")
        || partition.iter().any(|c| c.contains("__cp_pin"))
        || parse_one_expr(goal).is_none()
        || partition.iter().any(|c| parse_one_expr(c).is_none())
    {
        return Ok(None);
    }

    let mut combined =
        format!("{raw_body}(declare-const __cp_pin Bool)\n(assert (or __cp_pin {goal}))\n");
    for cell in partition {
        let _ = writeln!(combined, "(assert (or __cp_pin {cell}))");
    }
    let acked = prune_and_ackermannize(&combined);
    let Some((script, tail)) = parse_script_data_with_tail(&acked, 1 + partition.len()) else {
        return Ok(None);
    };
    let pin_idx = script.decl_map.get("__cp_pin").copied();
    let mut tail_iter = tail.into_iter();
    let Some(goal_expr) = tail_iter.next().and_then(|e| unwrap_cp_pin(e, pin_idx)) else {
        return Ok(None);
    };
    let mut cell_exprs = Vec::with_capacity(partition.len());
    for te in tail_iter {
        let Some(ce) = unwrap_cp_pin(te, pin_idx) else {
            return Ok(None);
        };
        cell_exprs.push(ce);
    }
    let mut cell_exprs = refine_ite_store_partition(&script, &goal_expr, cell_exprs);
    for ce in &mut cell_exprs {
        ce.intern_syms(&script.decl_map);
    }
    if has_uninterned_sym(&goal_expr, &script.decl_map)
        || cell_exprs
            .iter()
            .any(|ce| has_uninterned_sym(ce, &script.decl_map))
    {
        return Ok(None);
    }

    let expanded = is_expanded_profile(&script);
    let budget = if !expanded && effective_ms > 4_000 {
        Duration::from_millis(3_500)
    } else {
        budget
    };
    let z3_bin = resolve_z3_bin(z3_path)?;
    let worker_cap = worker_cap_override
        .unwrap_or(if !expanded && cell_exprs.len() <= 8 {
            3
        } else {
            CUTPOINT_WORKERS
        })
        .max(1);
    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(worker_cap);
    let want_workers = if (script.defs_order.len() > FAST_CELL_DEF_THRESHOLD
        || (script.uses_fp && cell_exprs.len() > 1))
        && effective_ms > 50
    {
        max_workers
    } else {
        1
    };
    let mut sessions = if want_workers <= 1 {
        vec![Z3Session::spawn(&z3_bin)?]
    } else {
        let spawned: Vec<Result<Z3Session, TvError>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..want_workers)
                .map(|_| scope.spawn(|| Z3Session::spawn(&z3_bin)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(TvError::Z3Protocol("Z3Session spawn panicked".to_owned()))
                    })
                })
                .collect()
        });
        let mut out = Vec::with_capacity(want_workers);
        for s in spawned {
            out.push(s?);
        }
        out
    };
    let rem_ms = || -> u32 {
        u32::try_from(budget.saturating_sub(start.elapsed()).as_millis()).unwrap_or(u32::MAX)
    };
    if rem_ms() <= 5 {
        return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
    }

    // Global cut-points under `ir_bound_preconds` alone, capped at 1/2 budget.
    let mut global_subst = HashMap::new();
    let mut global_envs = None;
    if script.defs_order.len() > FAST_CELL_DEF_THRESHOLD
        && let Some(envs) = build_eval_envs(
            &script,
            primary_session(&mut sessions)?,
            None,
            rem_ms().min(500),
        )?
    {
        if let Some(v) = try_eval_envs_counterexample(
            &script,
            &cell_exprs,
            &goal_expr,
            &global_subst,
            &envs,
            primary_session(&mut sessions)?,
            &rem_ms,
        )? {
            return Ok(Some(v));
        }
        if prefer_sat_first && rem_ms() > 20 && !cell_exprs.is_empty() {
            let last = cell_exprs.len() - 1;
            if cell_exprs.len() > 1
                && rem_ms() > 50
                && let Some(last_envs) = build_eval_envs(
                    &script,
                    primary_session(&mut sessions)?,
                    Some(&cell_exprs[last]),
                    rem_ms().min(200),
                )?
                && let Some(v) = try_eval_envs_counterexample(
                    &script,
                    std::slice::from_ref(&cell_exprs[last]),
                    &goal_expr,
                    &global_subst,
                    &last_envs,
                    primary_session(&mut sessions)?,
                    &rem_ms,
                )?
            {
                return Ok(Some(v));
            }
            if rem_ms() > 20 {
                let mut sat_wave = Vec::with_capacity(5);
                for cand in [last, 0, 1, 8, 16] {
                    if cand < cell_exprs.len() && !sat_wave.contains(&cand) {
                        sat_wave.push(cand);
                    }
                }
                let empty_facts = BoolFacts::default();
                let probe_ctx = CellCheckCtx {
                    script: &script,
                    subst: &global_subst,
                    bool_facts: &empty_facts,
                    envs: Some(&envs),
                    deadline: start + budget,
                };
                if let Some(v) = run_sat_probe_wave(
                    &probe_ctx,
                    &cell_exprs,
                    &goal_expr,
                    &sat_wave,
                    rem_ms().min(500).max(1),
                    &mut sessions,
                )? {
                    return Ok(Some(v));
                }
            }
        }
        let pass_deadline = if expanded {
            start + (budget / 2)
        } else {
            start + (budget * 17) / 20
        };
        discover_and_prove_cutpoints(
            &script,
            &envs,
            &mut sessions,
            &mut global_subst,
            None,
            None,
            start,
            budget,
            pass_deadline,
        )?;
        if global_subst.is_empty() && !expanded && raw_body.len() > 256 * 1024 {
            if rem_ms() > 20 && !cell_exprs.is_empty() {
                let probe_indices: Vec<usize> = representative_cell_order(cell_exprs.len())
                    .into_iter()
                    .take(5)
                    .collect();
                let empty_facts = BoolFacts::default();
                let probe_ctx = CellCheckCtx {
                    script: &script,
                    subst: &global_subst,
                    bool_facts: &empty_facts,
                    envs: Some(&envs),
                    deadline: start + budget,
                };
                if let Some(v) = run_sat_probe_wave(
                    &probe_ctx,
                    &cell_exprs,
                    &goal_expr,
                    &probe_indices,
                    rem_ms().min(500).max(1),
                    &mut sessions,
                )? {
                    return Ok(Some(v));
                }
            }
            return Ok(Some(TvVerdict::Unknown("no global cutpoints".to_owned())));
        }
        global_envs = Some(envs);
    }

    let Some(mut all_bool_facts) = probe_all_cells_bool_facts(
        &script,
        &cell_exprs,
        &goal_expr,
        &global_subst,
        global_envs.as_deref(),
        &mut sessions,
        &rem_ms,
    )?
    else {
        return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
    };

    let effective_budget = if global_subst.is_empty() && !script.uses_fp {
        budget.min(Duration::from_millis(3_500))
    } else {
        budget
    };
    let eff_rem_ms = || -> u32 {
        u32::try_from(effective_budget.saturating_sub(start.elapsed()).as_millis())
            .unwrap_or(u32::MAX)
    };
    if eff_rem_ms() <= 5 {
        return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
    }
    let active_cells: Vec<(usize, &Expr, BoolFacts)> = representative_cell_order(cell_exprs.len())
        .into_iter()
        .filter_map(|k| all_bool_facts[k].take().map(|bf| (k, &cell_exprs[k], bf)))
        .collect();
    let shared = CellFallbackCtx {
        script: &script,
        base_subst: &global_subst,
        global_envs: global_envs.as_deref(),
        goal_expr: &goal_expr,
        start,
        budget: effective_budget,
    };
    let fast_cell_ms = if expanded {
        EXPANDED_FAST_CELL_TIMEOUT_MS
    } else {
        LEAN_FAST_CELL_TIMEOUT_MS
    };
    if let Some(verdict) =
        discharge_active_cells(&shared, &active_cells, fast_cell_ms, &mut sessions)?
    {
        return Ok(Some(verdict));
    }

    Ok(Some(TvVerdict::ProvenEquivalent))
}

#[derive(Clone, Copy)]
struct CellFallbackCtx<'a> {
    script: &'a ScriptData,
    base_subst: &'a HashMap<usize, usize>,
    global_envs: Option<&'a [Vec<EvalVal>]>,
    goal_expr: &'a Expr,
    start: Instant,
    budget: Duration,
}

fn solve_cell_fallback(
    shared: &CellFallbackCtx<'_>,
    cell_expr: &Expr,
    bool_facts: &BoolFacts,
    sessions: &mut [Z3Session],
) -> Result<CellCheck, TvError> {
    let rem = || -> u32 {
        u32::try_from(
            shared
                .budget
                .saturating_sub(shared.start.elapsed())
                .as_millis(),
        )
        .unwrap_or(u32::MAX)
    };
    let left2 = rem();
    if left2 <= 5 {
        return Ok(CellCheck::Unresolved("timeout".to_owned()));
    }
    let mut cell_subst = shared.base_subst.clone();
    let mut cell_envs = None;
    if let Some(envs) = build_eval_envs(
        shared.script,
        primary_session(sessions)?,
        Some(cell_expr),
        left2.min(300),
    )? {
        let scope_needed = cell_needed_mask(
            shared.script,
            cell_expr,
            shared.goal_expr,
            &cell_subst,
            bool_facts,
            false,
        );
        let pass_deadline = Instant::now() + Duration::from_millis(u64::from(left2 / 2));
        discover_and_prove_cutpoints(
            shared.script,
            &envs,
            sessions,
            &mut cell_subst,
            Some(cell_expr),
            Some(&scope_needed),
            shared.start,
            shared.budget,
            pass_deadline,
        )?;
        cell_envs = Some(envs);
    }
    let left3 = rem();
    if left3 == 0 {
        return Ok(CellCheck::Unresolved("timeout".to_owned()));
    }
    let full_ctx = CellCheckCtx {
        script: shared.script,
        subst: &cell_subst,
        bool_facts,
        envs: cell_envs.as_deref().or(shared.global_envs),
        deadline: shared.start + shared.budget,
    };
    check_cell_or_recheck(
        &full_ctx,
        cell_expr,
        shared.goal_expr,
        left3,
        rem().max(1),
        primary_session(sessions)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bool_diamond_eliminated_atom_in_goal_and_cell_anchors_via_cp_pin() {
        let raw_body = "\
(set-logic QF_ABV)
(declare-const x (_ BitVec 8))
(declare-const y (_ BitVec 8))
(declare-const c Bool)
(declare-const st_x_23_p174_tk_462 Bool)
(assert (= c (= x (_ bv0 8))))
(assert (= st_x_23_p174_tk_462 (and c true)))
(assert (= y x))
";
        let partition = vec![
            "st_x_23_p174_tk_462".to_owned(),
            "(not st_x_23_p174_tk_462)".to_owned(),
        ];
        let goal = "(or (and st_x_23_p174_tk_462 (distinct x (_ bv0 8))) (and (not st_x_23_p174_tk_462) (distinct x y)))";
        let verdict = solve_raw_partition_with_cutpoints_capped(
            raw_body,
            None,
            4_000,
            &partition,
            goal,
            Some(1),
        )
        .expect("cutpoint solver must not emit Z3Protocol unknown constant")
        .expect("cutpoint solver must return verdict");
        assert!(
            matches!(verdict, TvVerdict::ProvenEquivalent),
            "expected ProvenEquivalent, got {verdict:?}"
        );
    }

    #[test]
    fn representative_cell_order_front_wave_and_bijection() {
        assert!(representative_cell_order(0).is_empty());
        assert_eq!(representative_cell_order(1), vec![0]);
        let order = representative_cell_order(33);
        assert_eq!(order.len(), 33);
        assert_eq!(&order[..6], &[0, 1, 8, 16, 32, 4]);
        let mut sorted = order;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..33).collect::<Vec<_>>());
    }

    #[test]
    fn prefer_sat_first_catches_last_cell_only_counterexample() {
        let mut raw_body = String::from(
            "(set-logic QF_ABV)\n(declare-const x (_ BitVec 32))\n(declare-const y (_ BitVec 32))\n",
        );
        for i in 0..=FAST_CELL_DEF_THRESHOLD {
            let _ = writeln!(raw_body, "(declare-const d{i} (_ BitVec 32))");
            if i == 0 {
                let _ = writeln!(raw_body, "(assert (= d0 (bvadd x (_ bv1 32))))");
            } else {
                let _ = writeln!(raw_body, "(assert (= d{i} (bvadd d{} (_ bv1 32))))", i - 1);
            }
        }
        let mut partition: Vec<String> = (0..32).map(|k| format!("(= x (_ bv{k} 32))")).collect();
        partition.push("(bvuge x (_ bv32 32))".to_owned());
        let goal = "(and (= x (_ bv32 32)) (distinct x y))";
        let verdict = solve_raw_partition_with_cutpoints_with_mode(
            &raw_body,
            None,
            4_000,
            &partition,
            goal,
            Some(2),
            true,
        )
        .expect("cutpoint solver must succeed")
        .expect("cutpoint solver must return verdict");
        assert!(
            matches!(verdict, TvVerdict::Counterexample(_)),
            "expected Counterexample on last cell, got {verdict:?}"
        );
    }
}
