//! Work-stealing cell dispatch, SAT-probe waves, and verdict aggregation for
//! the simulation-guided cut-point prover.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::eval::{EvalVal, Expr, ScriptData, eval_expr};
use super::probe::{BoolFacts, try_pinned_full, validate_sat_model_on_full};
use super::render::{cell_check_cmd, collect_free_syms};
use super::render_script::render_cell_script;
use super::{
    CellFallbackCtx, EXPANDED_FAST_CELL_TIMEOUT_MS, LEAN_FAST_CELL_TIMEOUT_MS,
    discover_cohort_subst, fetch_live_model, is_expanded_profile, solve_cell_fallback,
};
use crate::tv::smt2::{TvError, TvVerdict, Z3Session};

pub(super) fn representative_cell_order(len: usize) -> Vec<usize> {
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

pub(super) fn work_steal_cells<T: Sync, F>(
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

pub(super) fn verdict_from_hits(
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

fn intersect_bool_facts<'a>(items: impl Iterator<Item = &'a BoolFacts>) -> BoolFacts {
    let mut iter = items;
    let Some(first) = iter.next() else {
        return BoolFacts::default();
    };
    let mut out = BoolFacts {
        atoms: first.atoms.clone(),
        exprs: first.exprs.clone(),
    };
    for bf in iter {
        out.atoms.retain(|k, v| bf.atoms.get(k) == Some(v));
        out.exprs.retain(|k, v| bf.exprs.get(k) == Some(v));
    }
    out
}

fn cohort_key_for_cell(
    shared: &CellFallbackCtx<'_>,
    cell_expr: &Expr,
    bool_facts: &BoolFacts,
) -> Option<usize> {
    let needed = super::render_script::cell_needed_mask(
        shared.script,
        cell_expr,
        shared.goal_expr,
        shared.base_subst,
        bool_facts,
        false,
    );
    shared.script.defs_order.iter().copied().find(|&d_idx| {
        needed[d_idx]
            && !shared.base_subst.contains_key(&d_idx)
            && super::eval_parse::is_x86_sym(&shared.script.decls[d_idx].name)
            && shared.script.defs[d_idx]
                .as_ref()
                .is_some_and(|d| d.has_nontrivial_ir_op)
    })
}

fn run_cohort_cells_fast(
    shared: &CellFallbackCtx<'_>,
    cohort: &[(usize, &Expr, &BoolFacts)],
    subst: &HashMap<usize, usize>,
    envs: &[Vec<EvalVal>],
    sessions: &mut [Z3Session],
) -> Result<Result<Vec<(usize, usize, CellCheck)>, TvVerdict>, TvError> {
    let fast_ms = if is_expanded_profile(shared.script) {
        EXPANDED_FAST_CELL_TIMEOUT_MS
    } else {
        LEAN_FAST_CELL_TIMEOUT_MS
    };
    if sessions.len() <= 1 || cohort.len() <= 1 {
        let sess = primary_session(sessions)?;
        let mut rem_cells = Vec::new();
        for (pos, &(k, cell_expr, bool_facts)) in cohort.iter().enumerate() {
            let res = run_one_cell_with_subst(
                shared,
                subst,
                Some(envs),
                cell_expr,
                bool_facts,
                fast_ms,
                sess,
            )?;
            if let CellCheck::Counterexample(model) = res {
                return Ok(Err(TvVerdict::Counterexample(model)));
            }
            if !matches!(res, CellCheck::Unsat) {
                rem_cells.push((pos, k, res));
            }
        }
        return Ok(Ok(rem_cells));
    }
    let hits = work_steal_cells(
        cohort,
        |&(k, _, _)| k,
        false,
        sessions,
        |sess, &(_, cell_expr, bool_facts)| {
            run_one_cell_with_subst(
                shared,
                subst,
                Some(envs),
                cell_expr,
                bool_facts,
                fast_ms,
                sess,
            )
        },
    )?;
    if let Some(v) = verdict_from_hits(&hits, false) {
        return Ok(Err(v));
    }
    Ok(Ok(hits))
}

pub(super) fn finish_unresolved(
    shared: &CellFallbackCtx<'_>,
    unresolved: Vec<(usize, &Expr, &BoolFacts)>,
    sessions: &mut [Z3Session],
) -> Result<Option<TvVerdict>, TvError> {
    if unresolved.is_empty() {
        return Ok(None);
    }
    let mut cohort_seeds: Vec<(HashMap<usize, usize>, Vec<Vec<EvalVal>>)> = Vec::new();
    let mut still_unresolved: Vec<(usize, &Expr, &BoolFacts, Option<usize>)> = Vec::new();
    if unresolved.len() >= 2 {
        let mut cohorts: Vec<Vec<(usize, &Expr, &BoolFacts)>> = Vec::new();
        let mut key_to_idx: HashMap<Option<usize>, usize> = HashMap::new();
        for item in unresolved {
            let key = cohort_key_for_cell(shared, item.1, item.2);
            if let Some(&idx) = key_to_idx.get(&key) {
                cohorts[idx].push(item);
            } else {
                let idx = cohorts.len();
                key_to_idx.insert(key, idx);
                cohorts.push(vec![item]);
            }
        }
        for cohort in cohorts {
            if cohort.len() >= 2 {
                let cohort_cells: Vec<&Expr> = cohort.iter().map(|&(_, ce, _)| ce).collect();
                let cohort_facts = intersect_bool_facts(cohort.iter().map(|&(_, _, bf)| bf));
                if let Some((cohort_subst, cohort_envs)) =
                    discover_cohort_subst(shared, &cohort_cells, &cohort_facts, sessions)?
                {
                    match run_cohort_cells_fast(
                        shared,
                        &cohort,
                        &cohort_subst,
                        &cohort_envs,
                        sessions,
                    )? {
                        Err(verdict) => return Ok(Some(verdict)),
                        Ok(hits) => {
                            let seed_idx = cohort_seeds.len();
                            let mut any_unres = false;
                            for (pos, _, res) in hits {
                                if matches!(res, CellCheck::Unresolved(_)) {
                                    let (k, ce, bf) = cohort[pos];
                                    still_unresolved.push((k, ce, bf, Some(seed_idx)));
                                    any_unres = true;
                                }
                            }
                            if any_unres {
                                cohort_seeds.push((cohort_subst, cohort_envs));
                            }
                        }
                    }
                    continue;
                }
            }
            still_unresolved.extend(cohort.into_iter().map(|(k, ce, bf)| (k, ce, bf, None)));
        }
    } else {
        still_unresolved = unresolved
            .into_iter()
            .map(|(k, ce, bf)| (k, ce, bf, None))
            .collect();
    }

    if still_unresolved.is_empty() {
        return Ok(None);
    }
    if still_unresolved.len() == 1 || sessions.len() <= 1 {
        for (k, cell_expr, bool_facts, seed_idx) in still_unresolved {
            let seed = seed_idx.map(|i| (&cohort_seeds[i].0, cohort_seeds[i].1.as_slice()));
            match solve_cell_fallback(shared, seed, cell_expr, bool_facts, sessions)? {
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
        &still_unresolved,
        |&(k, _, _, _)| k,
        true,
        sessions,
        |sess, &(_, cell_expr, bool_facts, seed_idx)| {
            let seed = seed_idx.map(|i| (&cohort_seeds[i].0, cohort_seeds[i].1.as_slice()));
            solve_cell_fallback(
                shared,
                seed,
                cell_expr,
                bool_facts,
                std::slice::from_mut(sess),
            )
        },
    )?;
    Ok(verdict_from_hits(&hits, true))
}

pub(super) fn discharge_active_cells(
    shared: &CellFallbackCtx<'_>,
    active_cells: &[(usize, &Expr, BoolFacts)],
    fast_cell_ms: u32,
    sessions: &mut [Z3Session],
) -> Result<Option<TvVerdict>, TvError> {
    if active_cells.is_empty() {
        return Ok(None);
    }
    let left_now = shared
        .budget
        .saturating_sub(shared.start.elapsed())
        .as_millis();
    let fast_budget_ms = u64::try_from((left_now * 2) / 5).unwrap_or(u64::MAX);
    let fast_deadline = Instant::now() + Duration::from_millis(fast_budget_ms);
    const MAX_FAST_UNRESOLVED: usize = 4;

    if sessions.len() <= 1 || active_cells.len() <= 1 {
        let mut unresolved = Vec::new();
        {
            let sess = primary_session(sessions)?;
            for (pos, (k, cell_expr, bool_facts)) in active_cells.iter().enumerate() {
                if active_cells.len() > 1
                    && (Instant::now() >= fast_deadline || unresolved.len() >= MAX_FAST_UNRESOLVED)
                {
                    for (rk, rce, rbf) in &active_cells[pos..] {
                        unresolved.push((*rk, *rce, rbf));
                    }
                    break;
                }
                let step_ms = if active_cells.len() > 1 {
                    let f_rem = u32::try_from(
                        fast_deadline
                            .saturating_duration_since(Instant::now())
                            .as_millis(),
                    )
                    .unwrap_or(u32::MAX)
                    .max(1);
                    fast_cell_ms.min(f_rem)
                } else {
                    fast_cell_ms
                };
                match run_one_cell_fast(shared, cell_expr, bool_facts, step_ms, sess)? {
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

    let done_unsat: Vec<AtomicBool> = (0..active_cells.len())
        .map(|_| AtomicBool::new(false))
        .collect();
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let unres_cnt = AtomicUsize::new(0);
    let workers = sessions.len().min(active_cells.len());
    let per_worker: Vec<Result<Option<String>, TvError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .iter_mut()
            .take(workers)
            .map(|sess| {
                scope.spawn(|| -> Result<Option<String>, TvError> {
                    while !stop.load(Ordering::Relaxed) {
                        let f_rem = u32::try_from(
                            fast_deadline
                                .saturating_duration_since(Instant::now())
                                .as_millis(),
                        )
                        .unwrap_or(u32::MAX);
                        if f_rem == 0 {
                            stop.store(true, Ordering::Relaxed);
                            break;
                        }
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        if pos >= active_cells.len() {
                            break;
                        }
                        let (_, cell_expr, ref bool_facts) = active_cells[pos];
                        let step_ms = fast_cell_ms.min(f_rem).max(1);
                        match run_one_cell_fast(shared, cell_expr, bool_facts, step_ms, sess)? {
                            CellCheck::Unsat => {
                                done_unsat[pos].store(true, Ordering::Relaxed);
                            }
                            CellCheck::Counterexample(model) => {
                                stop.store(true, Ordering::Relaxed);
                                return Ok(Some(model));
                            }
                            CellCheck::Unresolved(_) => {
                                if unres_cnt.fetch_add(1, Ordering::Relaxed) + 1
                                    >= MAX_FAST_UNRESOLVED
                                {
                                    stop.store(true, Ordering::Relaxed);
                                    break;
                                }
                            }
                        }
                    }
                    Ok(None)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(TvError::Z3Protocol("cell worker panicked".to_owned())))
            })
            .collect()
    });
    for res in per_worker {
        if let Some(model) = res? {
            return Ok(Some(TvVerdict::Counterexample(model)));
        }
    }
    let unresolved: Vec<(usize, &Expr, &BoolFacts)> = active_cells
        .iter()
        .enumerate()
        .filter_map(|(pos, (k, cell_expr, bool_facts))| {
            (!done_unsat[pos].load(Ordering::Relaxed)).then_some((*k, *cell_expr, bool_facts))
        })
        .collect();
    finish_unresolved(shared, unresolved, sessions)
}

pub(super) fn try_eval_envs_counterexample(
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

pub(super) fn run_sat_probe_wave(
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

pub(super) fn primary_session(sessions: &mut [Z3Session]) -> Result<&mut Z3Session, TvError> {
    sessions
        .first_mut()
        .ok_or_else(|| TvError::Z3Protocol("missing Z3 session".to_owned()))
}

pub(super) enum CellCheck {
    Unsat,
    Counterexample(String),
    Unresolved(String),
}

pub(super) struct CellCheckCtx<'a> {
    pub(super) script: &'a ScriptData,
    pub(super) subst: &'a HashMap<usize, usize>,
    pub(super) bool_facts: &'a BoolFacts,
    pub(super) envs: Option<&'a [Vec<EvalVal>]>,
    pub(super) deadline: Instant,
}

/// Checks one rendered cell query; if `sat` with pruned `non_defs`, always
/// re-checks with `include_all_non_defs = true` before emitting `Counterexample`.
pub(super) fn check_cell_or_recheck(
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
                        if Instant::now() < ctx.deadline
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
                        && Instant::now() < ctx.deadline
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

pub(super) fn run_one_cell_with_subst(
    shared: &CellFallbackCtx<'_>,
    subst: &HashMap<usize, usize>,
    envs: Option<&[Vec<EvalVal>]>,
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
    let fast_dl = Instant::now() + Duration::from_millis(u64::from(fast_ms) * 2);
    let fast_ctx = CellCheckCtx {
        script: shared.script,
        subst,
        bool_facts,
        envs,
        deadline: (shared.start + shared.budget).min(fast_dl),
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

pub(super) fn run_one_cell_fast(
    shared: &CellFallbackCtx<'_>,
    cell_expr: &Expr,
    bool_facts: &BoolFacts,
    fast_cell_ms: u32,
    sess: &mut Z3Session,
) -> Result<CellCheck, TvError> {
    run_one_cell_with_subst(
        shared,
        shared.base_subst,
        shared.global_envs,
        cell_expr,
        bool_facts,
        fast_cell_ms,
        sess,
    )
}
