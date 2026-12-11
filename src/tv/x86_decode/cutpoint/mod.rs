//! Sound simulation-guided cut-point equivalence prover for bounded loop TV.
//!
//! Concrete DAG evaluation is strictly an untrusted candidate proposer: every
//! cut-point substitution MUST be proved `UNSAT` by Z3 (with global lemmas
//! proved under `ir_bound_preconds` alone, and cell-scoped lemmas strictly
//! confined to `cell_k`), frontier upper-bit invariants are derived strictly
//! syntactically, and the final verdict always comes from Z3.

mod discover;
mod dispatch;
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
use std::time::{Duration, Instant};

use crate::tv::smt2::{SmtBuilder, TvError, TvVerdict, Z3Session, resolve_z3_bin};
use crate::tv::smt2_prune::prune_and_ackermannize;

use self::discover::discover_and_prove_cutpoints;
use self::dispatch::{
    CellCheck, CellCheckCtx, check_cell_or_recheck, discharge_active_cells, primary_session,
    representative_cell_order, run_sat_probe_wave, try_eval_envs_counterexample,
};
use self::eval::{
    EvalVal, Expr, FastMap, ScriptData, parse_expr_bv_lit, parse_indexed_extend,
    parse_indexed_extract, parse_one_expr, parse_script_data_with_tail,
};
use self::probe::{BoolFacts, build_eval_envs, probe_all_cells_bool_facts};
#[cfg(test)]
use self::render::cell_check_cmd;
use self::render_script::cell_needed_mask;

const CUTPOINT_Z3_TIMEOUT_MS: u32 = 80;
const CUTPOINT_FALLBACK_TIMEOUT_MS: u32 = 25;
const FAST_CELL_DEF_THRESHOLD: usize = 250;
const LEAN_FAST_CELL_TIMEOUT_MS: u32 = 100;
const EXPANDED_FAST_CELL_TIMEOUT_MS: u32 = 280;
const CUTPOINT_WORKERS: usize = 8;

fn is_expanded_profile(script: &ScriptData) -> bool {
    script.uses_fp || script.has_vec128 || script.has_sdiv_rem
}

pub(super) fn fetch_live_model(session: &mut Z3Session) -> Option<String> {
    let raw = session.run_raw_no_reset("(get-model)\n").ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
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

fn discover_cohort_subst(
    shared: &CellFallbackCtx<'_>,
    cohort_cells: &[&Expr],
    cohort_facts: &BoolFacts,
    sessions: &mut [Z3Session],
) -> Result<Option<(HashMap<usize, usize>, Vec<Vec<EvalVal>>)>, TvError> {
    let rem = || -> u32 {
        u32::try_from(
            shared
                .budget
                .saturating_sub(shared.start.elapsed())
                .as_millis(),
        )
        .unwrap_or(u32::MAX)
    };
    let left = rem();
    if left <= 50 || cohort_cells.len() < 2 {
        return Ok(None);
    }
    let mut or_items = Vec::with_capacity(cohort_cells.len() + 1);
    or_items.push(Expr::Atom("or".to_owned()));
    or_items.extend(cohort_cells.iter().map(|&c| c.clone()));
    let cohort_guard = Expr::List(or_items);
    let Some(envs) = build_eval_envs(
        shared.script,
        primary_session(sessions)?,
        Some(&cohort_guard),
        left.min(300),
    )?
    else {
        return Ok(None);
    };
    let mut cohort_subst = shared.base_subst.clone();
    let scope_needed = cell_needed_mask(
        shared.script,
        &cohort_guard,
        shared.goal_expr,
        &cohort_subst,
        cohort_facts,
        false,
    );
    let left2 = rem();
    if left2 <= 20 {
        return Ok(None);
    }
    let pass_budget = ((left2 * 2) / 5).min(3_500).max(200).min(left2);
    let pass_deadline = Instant::now() + Duration::from_millis(u64::from(pass_budget));
    discover_and_prove_cutpoints(
        shared.script,
        &envs,
        sessions,
        &mut cohort_subst,
        Some(&cohort_guard),
        Some(&scope_needed),
        shared.start,
        shared.budget,
        pass_deadline,
    )?;
    if cohort_subst.len() <= shared.base_subst.len() {
        return Ok(None);
    }
    Ok(Some((cohort_subst, envs)))
}

fn solve_cell_fallback(
    shared: &CellFallbackCtx<'_>,
    seed: Option<(&HashMap<usize, usize>, &[Vec<EvalVal>])>,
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
    let mut cell_subst = seed.map_or(shared.base_subst, |(s, _)| s).clone();
    let mut cell_envs = None;
    if let Some(envs) = build_eval_envs(
        shared.script,
        primary_session(sessions)?,
        Some(cell_expr),
        left2.min(300),
    )? {
        if let Some(TvVerdict::Counterexample(model)) = try_eval_envs_counterexample(
            shared.script,
            std::slice::from_ref(cell_expr),
            shared.goal_expr,
            &cell_subst,
            &envs,
            primary_session(sessions)?,
            &rem,
        )? {
            return Ok(CellCheck::Counterexample(model));
        }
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
        envs: cell_envs
            .as_deref()
            .or(seed.map(|(_, e)| e))
            .or(shared.global_envs),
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
