//! Sound simulation-guided cut-point equivalence prover for bounded loop TV.
//!
//! Concrete DAG evaluation is strictly an untrusted candidate proposer: every
//! cut-point substitution MUST be proved `UNSAT` by Z3 (with global lemmas
//! proved under `ir_bound_preconds` alone, and cell-scoped lemmas strictly
//! confined to `cell_k`), frontier upper-bit invariants are derived strictly
//! syntactically, and the final verdict always comes from Z3.

mod eval;
mod fp_cut;
mod probe;
mod render;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::tv::smt2::{SmtBuilder, TvError, TvVerdict, Z3Session, resolve_z3_bin, smt_or};
use crate::tv::smt2_prune::prune_and_ackermannize;

use self::eval::{EvalVal, Expr, ScriptData, eval_expr, parse_one_expr, parse_script_data};
use self::probe::{
    BoolFacts, build_eval_envs, probe_all_cells_bool_facts, try_pinned_full,
    validate_sat_model_on_full,
};
use self::render::{
    build_cutpoint_batch_queries, build_cutpoint_query, cell_check_cmd, cell_needed_mask,
    collect_free_syms, render_cell_script,
};

const CUTPOINT_Z3_TIMEOUT_MS: u32 = 80;
const CUTPOINT_FALLBACK_TIMEOUT_MS: u32 = 25;
const FAST_CELL_DEF_THRESHOLD: usize = 250;
const LEAN_FAST_CELL_TIMEOUT_MS: u32 = 50;
const EXPANDED_FAST_CELL_TIMEOUT_MS: u32 = 180;
const CUTPOINT_WORKERS: usize = 6;

fn is_expanded_profile(script: &ScriptData) -> bool {
    script.uses_fp || script.has_vec128 || script.has_sdiv_rem
}

fn primary_session(sessions: &mut [Z3Session]) -> Result<&mut Z3Session, TvError> {
    sessions
        .first_mut()
        .ok_or_else(|| TvError::Z3Protocol("missing Z3 session".to_owned()))
}

fn run_queries_round_robin(
    sessions: &mut [Z3Session],
    queries: &[String],
) -> Result<Vec<String>, TvError> {
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    let w = sessions.len();
    if w <= 1 || queries.len() <= 1 {
        let sess = primary_session(sessions)?;
        let mut out_lines = Vec::with_capacity(queries.len());
        for q in queries {
            let out = sess.run_query(q)?;
            out_lines.push(out.lines().next().map(str::trim).unwrap_or("").to_owned());
        }
        return Ok(out_lines);
    }
    let next = AtomicUsize::new(0);
    let per_worker: Vec<Result<Vec<(usize, String)>, TvError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(w);
        for sess in sessions.iter_mut() {
            handles.push(scope.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let pos = next.fetch_add(1, Ordering::Relaxed);
                    if pos >= queries.len() {
                        break;
                    }
                    let out = sess.run_query(&queries[pos])?;
                    let line = out.lines().next().map(str::trim).unwrap_or("").to_owned();
                    local.push((pos, line));
                }
                Ok(local)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(TvError::Z3Protocol("cutpoint worker panicked".to_owned()))
                })
            })
            .collect()
    });
    let mut ordered = vec![String::new(); queries.len()];
    for res in per_worker {
        for (pos, line) in res? {
            if let Some(slot) = ordered.get_mut(pos) {
                *slot = line;
            }
        }
    }
    Ok(ordered)
}

fn is_barrett_or_mul(script: &ScriptData, idx: usize) -> bool {
    let mut cur = idx;
    for _ in 0..5 {
        let Some(def) = &script.defs[cur] else {
            return false;
        };
        let Expr::List(items) = &def.rhs else {
            return false;
        };
        if let Some(op) = items.first().and_then(Expr::as_atom) {
            if matches!(
                op,
                "bvsub" | "bvmul" | "bvurem" | "bvudiv" | "bvsrem" | "bvsdiv"
            ) {
                return true;
            }
            if items.len() == 2
                && let Some(next_name) = items[1].as_atom()
                && let Some(&next_idx) = script.decl_map.get(next_name)
            {
                cur = next_idx;
                continue;
            }
        } else if items.len() == 2
            && let Expr::List(head) = &items[0]
            && head.len() >= 2
            && head[0].is_atom("_")
        {
            if let Some(next_name) = items[1].as_atom()
                && let Some(&next_idx) = script.decl_map.get(next_name)
            {
                cur = next_idx;
                continue;
            }
            if let Expr::List(inner) = &items[1]
                && inner.len() == 2
                && let Some(next_name) = inner[1].as_atom()
                && let Some(&next_idx) = script.decl_map.get(next_name)
            {
                cur = next_idx;
                continue;
            }
        }
        return false;
    }
    false
}

fn discover_and_prove_cutpoints(
    script: &ScriptData,
    envs: &[Vec<EvalVal>],
    sessions: &mut [Z3Session],
    subst: &mut HashMap<usize, usize>,
    cell_guard: Option<&Expr>,
    scope_needed: Option<&[bool]>,
    start: Instant,
    budget: Duration,
    pass_deadline: Instant,
) -> Result<(), TvError> {
    if envs.len() < 3 {
        return Ok(());
    }
    let expanded = is_expanded_profile(script);
    let sig_of = |idx: usize| -> Option<(u128, u128, u128, u64, u16)> {
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        let mut any_diff = false;
        let val_key = |ev: &EvalVal| -> Option<(u128, u16)> {
            match ev {
                EvalVal::Bv(v, 64) => Some((*v, 64)),
                EvalVal::Bv(v, w) if expanded && matches!(w, 32 | 128) => Some((*v, *w)),
                EvalVal::Fp32(b) if expanded => Some((u128::from(*b), 0xF32)),
                _ => None,
            }
        };
        let (first, tag) = val_key(&envs[0][idx])?;
        for env in envs {
            let (v, t) = val_key(&env[idx])?;
            if t != tag {
                return None;
            }
            if v != first {
                any_diff = true;
            }
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (v as u64) ^ ((v >> 64) as u64);
            h ^= h >> 30;
        }
        if !any_diff {
            return None;
        }
        let (a, _) = val_key(&envs[0][idx])?;
        let (b, _) = val_key(&envs[1][idx])?;
        let (c, _) = val_key(&envs[2][idx])?;
        Some((a, b, c, h, tag))
    };

    let mut b_by_sig: HashMap<(u128, u128, u128, u64, u16), Vec<usize>> = HashMap::new();
    let mut ir_order = Vec::new();
    let mut ir_base = usize::MAX;
    let mut b_base = usize::MAX;
    for &d_idx in &script.defs_order {
        let decl = &script.decls[d_idx];
        let name = &decl.name;
        if scope_needed.is_some_and(|mask| !mask[d_idx]) {
            continue;
        }
        let width_ok = if expanded {
            decl.is_fp32 || decl.bv_width.is_some_and(|w| matches!(w, 32 | 64 | 128))
        } else {
            decl.bv_width == Some(64)
        };
        if !width_ok {
            continue;
        }
        let Some(sig) = sig_of(d_idx) else {
            continue;
        };
        let is_ir_cand = name.starts_with("ir_")
            && !name.starts_with("ir_t")
            && if expanded {
                scope_needed.is_some() || !script.depends_on_ir_g[d_idx]
            } else {
                !name.starts_with("ir_g")
            }
            && script.defs[d_idx]
                .as_ref()
                .is_some_and(|d| d.has_nontrivial_ir_op);
        if is_ir_cand {
            ir_base = ir_base.min(script.def_rank[d_idx]);
            ir_order.push((d_idx, sig));
        } else if name.starts_with("b_") && !subst.contains_key(&d_idx) {
            b_base = b_base.min(script.def_rank[d_idx]);
            b_by_sig.entry(sig).or_default().push(d_idx);
        }
    }

    let mut frontier: HashSet<usize> = subst.values().copied().collect();
    let mut work_items: Vec<(usize, Vec<usize>)> = Vec::new();
    for (ir_idx, sig) in ir_order {
        if frontier.contains(&ir_idx) {
            continue;
        }
        let Some(b_cands) = b_by_sig.get(&sig) else {
            continue;
        };
        let mut sorted = b_cands.clone();
        let ir_zb = script.zext_bits[ir_idx];
        let ir_rel = script.def_rank[ir_idx].saturating_sub(ir_base);
        sorted.sort_by_key(|&bi| {
            let compat = usize::from(script.zext_bits[bi] < ir_zb);
            let iter_band = if expanded {
                script.def_rank[bi].saturating_sub(b_base).abs_diff(ir_rel) / 35
            } else {
                0
            };
            let bname = &script.decls[bi].name;
            let temp = usize::from(
                bname.contains("_alul_")
                    || bname.contains("_alur_")
                    || bname.contains("_ldreg_")
                    || (expanded && bname.contains("_xmm_tmp_")),
            );
            let non_nontrivial = usize::from(
                !is_barrett_or_mul(script, bi)
                    && (!expanded
                        || (!script.decls[bi].is_fp32
                            && !script.defs[bi]
                                .as_ref()
                                .is_some_and(|d| d.has_nontrivial_ir_op))),
            );
            let is_z32 = usize::from(bname.contains("_z32_"));
            let tie = if expanded { script.def_rank[bi] } else { bi };
            (compat, iter_band, temp, non_nontrivial, is_z32, tie)
        });
        work_items.push((ir_idx, sorted));
    }

    let mut idx = 0usize;
    let mut unproved = 0usize;
    let mut tot_to = 0usize;
    let mut consec_to = 0usize;
    let mut exp_bm = 4usize;
    let consec_cap = if scope_needed.is_none() { 6 } else { 10 };
    let total_cap = if scope_needed.is_none() { 12 } else { 20 };
    let rem_cap_now = || -> u32 {
        let now = Instant::now();
        let pr = pass_deadline.saturating_duration_since(now).as_millis();
        let br = budget
            .saturating_sub(now.saturating_duration_since(start))
            .as_millis();
        u32::try_from(pr.min(br)).unwrap_or(u32::MAX)
    };
    while idx < work_items.len() {
        let rem_cap = rem_cap_now();
        if rem_cap == 0
            || (!expanded && unproved >= 5)
            || (expanded && (consec_to >= consec_cap || tot_to >= total_cap))
        {
            break;
        }
        let q_ms = CUTPOINT_Z3_TIMEOUT_MS.min(rem_cap).max(1);
        let query_cap = if expanded { rem_cap.min(900) } else { q_ms };
        let batch_max = if expanded {
            exp_bm
        } else if idx < 24 {
            4
        } else {
            16
        };
        let mut batch_pairs = Vec::with_capacity(batch_max);
        let mut batch_indices = Vec::with_capacity(batch_max);
        let mut b_used = HashSet::new();
        let mut scan = idx;
        while (!expanded || batch_max >= 2)
            && scan < work_items.len()
            && batch_pairs.len() < batch_max
        {
            let (ir_idx, sorted) = &work_items[scan];
            if let Some(&b0) = sorted
                .iter()
                .take(6)
                .find(|&&bi| !subst.contains_key(&bi) && !b_used.contains(&bi))
            {
                b_used.insert(b0);
                batch_pairs.push((*ir_idx, b0));
                batch_indices.push(scan);
            }
            scan += 1;
        }
        if batch_pairs.len() >= 2
            && let Some(batch_queries) = build_cutpoint_batch_queries(
                script,
                &batch_pairs,
                subst,
                &frontier,
                cell_guard,
                q_ms,
                query_cap,
            )
        {
            let lines = run_queries_round_robin(sessions, &batch_queries)?;
            let mut accepted = 0usize;
            for (pos, &(ir_idx, b_idx)) in batch_pairs.iter().enumerate() {
                if lines.get(pos).map(String::as_str) == Some("unsat") {
                    subst.insert(b_idx, ir_idx);
                    frontier.insert(ir_idx);
                    accepted += 1;
                } else {
                    break;
                }
            }
            if accepted > 0 {
                consec_to = 0;
            }
            if expanded && accepted == batch_pairs.len() {
                exp_bm = (exp_bm * 2).min(12);
            } else if expanded && accepted == 0 {
                exp_bm = 1;
            }
            if accepted < batch_pairs.len()
                && let Some(&item_j) = batch_indices.get(accepted)
            {
                let rem_cap_f = rem_cap_now();
                let budget_ok = rem_cap_f > 0
                    && if expanded {
                        consec_to < consec_cap && tot_to < total_cap
                    } else {
                        unproved < 5
                    };
                if budget_ok && let Some((ir_idx, sorted)) = work_items.get(item_j) {
                    let b0_line = lines.get(accepted).map(String::as_str);
                    let skip_b0 = b0_line == Some("sat");
                    let b0_timed_out = b0_line == Some("unknown");
                    let q_cap_f = if expanded { rem_cap_f.min(900) } else { q_ms };
                    let (proved, timed_out) = probe_single_cutpoint(
                        script,
                        (*ir_idx, sorted),
                        (subst, &mut frontier),
                        cell_guard,
                        (q_ms, q_cap_f, skip_b0, b0_timed_out),
                        sessions,
                    )?;
                    if proved {
                        consec_to = 0;
                    } else {
                        unproved += 1;
                        if timed_out {
                            consec_to += 1;
                            tot_to += 1;
                            if expanded {
                                exp_bm = 1;
                            }
                        }
                    }
                    idx = item_j + 1;
                } else {
                    idx = item_j;
                }
            } else if accepted < batch_pairs.len() {
                idx += 1;
            } else {
                idx = scan;
            }
            continue;
        }

        if let Some((ir_idx, sorted)) = work_items.get(idx) {
            let (proved, timed_out) = probe_single_cutpoint(
                script,
                (*ir_idx, sorted),
                (subst, &mut frontier),
                cell_guard,
                (q_ms, query_cap, false, false),
                sessions,
            )?;
            if proved {
                consec_to = 0;
                if expanded && exp_bm < 2 {
                    exp_bm = 2;
                }
            } else {
                unproved += 1;
                if timed_out {
                    consec_to += 1;
                    tot_to += 1;
                    if expanded {
                        exp_bm = 1;
                    }
                }
            }
        }
        idx += 1;
    }
    Ok(())
}

fn probe_single_cutpoint(
    script: &ScriptData,
    (ir_idx, sorted): (usize, &[usize]),
    (subst, frontier): (&mut HashMap<usize, usize>, &mut HashSet<usize>),
    cell_guard: Option<&Expr>,
    (q_ms, max_rem_ms, skip_b0_frontier, b0_timed_out): (u32, u32, bool, bool),
    sessions: &mut [Z3Session],
) -> Result<(bool, bool), TvError> {
    let expanded = is_expanded_profile(script);
    let mut sat_cands = Vec::new();
    let mut timeouts = usize::from(b0_timed_out);
    let mut par_cands = Vec::new();
    for (ci, &b_idx) in sorted.iter().take(6).enumerate() {
        if subst.contains_key(&b_idx) {
            continue;
        }
        let distinct = Expr::List(vec![
            Expr::Atom("distinct".to_owned()),
            Expr::Atom(script.decls[ir_idx].name.clone()),
            Expr::Atom(script.decls[b_idx].name.clone()),
        ]);
        if ci == 0 && (skip_b0_frontier || b0_timed_out) {
            sat_cands.push((b_idx, distinct));
            if !expanded && b0_timed_out {
                break;
            }
            continue;
        }
        let q = build_cutpoint_query(
            script,
            &[ir_idx, b_idx],
            &[&distinct],
            subst,
            frontier,
            cell_guard,
            q_ms,
            max_rem_ms,
        );
        par_cands.push((b_idx, distinct, q));
    }
    if expanded && sessions.len() >= 2 && par_cands.len() >= 2 {
        let queries: Vec<String> = par_cands.iter().map(|(_, _, q)| q.clone()).collect();
        let lines = run_queries_round_robin(sessions, &queries)?;
        for ((b_idx, distinct, _), st) in par_cands.into_iter().zip(lines) {
            match st.as_str() {
                "unsat" => {
                    subst.insert(b_idx, ir_idx);
                    frontier.insert(ir_idx);
                    return Ok((true, false));
                }
                "sat" => sat_cands.push((b_idx, distinct)),
                _ => timeouts += 1,
            }
        }
    } else {
        let session = primary_session(sessions)?;
        for (b_idx, distinct, q) in par_cands {
            let st = session.run_query(&q)?;
            match st.lines().next().map(str::trim) {
                Some("unsat") => {
                    subst.insert(b_idx, ir_idx);
                    frontier.insert(ir_idx);
                    return Ok((true, false));
                }
                Some("sat") => sat_cands.push((b_idx, distinct)),
                _ => {
                    timeouts += 1;
                    if !expanded || timeouts >= 2 {
                        break;
                    }
                }
            }
        }
    }
    if !frontier.is_empty()
        && let Some((b_idx, distinct)) = sat_cands.into_iter().next()
    {
        let fb_ms = CUTPOINT_FALLBACK_TIMEOUT_MS.min(q_ms);
        let q_full = build_cutpoint_query(
            script,
            &[ir_idx, b_idx],
            &[&distinct],
            subst,
            &HashSet::new(),
            cell_guard,
            fb_ms,
            max_rem_ms.min(fb_ms),
        );
        if primary_session(sessions)?
            .run_query(&q_full)?
            .lines()
            .next()
            .map(str::trim)
            == Some("unsat")
        {
            subst.insert(b_idx, ir_idx);
            frontier.insert(ir_idx);
            return Ok((true, false));
        }
    }
    Ok((false, timeouts > 0))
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
    let out = session.run_query(&format!("{prepared}{cmd}"))?;
    let has_facts = !ctx.bool_facts.atoms.is_empty() || !ctx.bool_facts.exprs.is_empty();
    match out.lines().next().map(str::trim).unwrap_or("") {
        "unsat" => Ok(CellCheck::Unsat),
        "sat" if !skipped_nd && !has_facts => {
            let model_out = session.run_query(&format!("{prepared}{cmd}(get-model)\n"))?;
            let model = model_out
                .strip_prefix("sat")
                .unwrap_or(&model_out)
                .trim()
                .to_owned();
            Ok(CellCheck::Counterexample(model))
        }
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
                "sat" => {
                    let model_out =
                        session.run_query(&format!("{full_prep}{full_cmd}(get-model)\n"))?;
                    let model = model_out
                        .strip_prefix("sat")
                        .unwrap_or(&model_out)
                        .trim()
                        .to_owned();
                    Ok(CellCheck::Counterexample(model))
                }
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

fn run_cell_fast_chunk(
    script: &ScriptData,
    global_subst: &HashMap<usize, usize>,
    global_envs: Option<&[Vec<EvalVal>]>,
    goal_expr: &Expr,
    chunk: &[(usize, &Expr, BoolFacts)],
    fast_ms: u32,
    deadline: Instant,
    sessions: &mut [Z3Session],
) -> Result<Vec<CellCheck>, TvError> {
    if sessions.len() <= 1 || chunk.len() <= 1 {
        let sess = primary_session(sessions)?;
        let mut out = Vec::with_capacity(chunk.len());
        for (_, cell_expr, bool_facts) in chunk {
            let fast_ctx = CellCheckCtx {
                script,
                subst: global_subst,
                bool_facts,
                envs: global_envs,
                deadline,
            };
            out.push(check_cell_or_recheck(
                &fast_ctx, cell_expr, goal_expr, fast_ms, fast_ms, sess,
            )?);
        }
        return Ok(out);
    }
    let per_cell: Vec<Result<CellCheck, TvError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunk.len());
        for ((_, cell_expr, bool_facts), sess) in chunk.iter().zip(sessions.iter_mut()) {
            handles.push(scope.spawn(move || {
                let fast_ctx = CellCheckCtx {
                    script,
                    subst: global_subst,
                    bool_facts,
                    envs: global_envs,
                    deadline,
                };
                check_cell_or_recheck(&fast_ctx, cell_expr, goal_expr, fast_ms, fast_ms, sess)
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(TvError::Z3Protocol(
                        "cell fast-check worker panicked".to_owned(),
                    ))
                })
            })
            .collect()
    });
    let mut out = Vec::with_capacity(per_cell.len());
    for res in per_cell {
        out.push(res?);
    }
    Ok(out)
}

/// Solves a Z3-certified exhaustive partition via global (`ir_bound_preconds`-only)
/// and strictly cell-scoped simulation-guided cut-points across persistent Z3 sessions.
pub(super) fn solve_partition_with_cutpoints(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    effective_ms: u32,
    partition: &[String],
    goal: &str,
) -> Result<TvVerdict, TvError> {
    if effective_ms <= 5 {
        return Ok(TvVerdict::Unknown("timeout".to_owned()));
    }
    let raw_body = builder.render_body(effective_ms);
    if let Some(verdict) =
        solve_raw_partition_with_cutpoints(&raw_body, z3_path, effective_ms, partition, goal)?
    {
        return Ok(verdict);
    }
    builder.check_sat_slices_with_z3(z3_path, effective_ms, &[goal.to_owned()])
}

pub(super) fn solve_raw_partition_with_cutpoints(
    raw_body: &str,
    z3_path: Option<&Path>,
    effective_ms: u32,
    partition: &[String],
    goal: &str,
) -> Result<Option<TvVerdict>, TvError> {
    if effective_ms <= 5 {
        return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
    }
    let start = Instant::now();
    let budget = Duration::from_millis(u64::from(effective_ms));
    let Some(goal_expr) = parse_one_expr(goal) else {
        return Ok(None);
    };
    let mut cell_exprs = Vec::with_capacity(partition.len());
    for cell in partition {
        let Some(ce) = parse_one_expr(cell) else {
            return Ok(None);
        };
        cell_exprs.push(ce);
    }

    let combined = format!("{raw_body}(assert (or {goal} {}))\n", smt_or(partition));
    let acked = prune_and_ackermannize(&combined);
    let Some(script) = parse_script_data(&acked, true) else {
        return Ok(None);
    };

    let expanded = is_expanded_profile(&script);
    let budget = if !expanded && effective_ms > 4_000 {
        Duration::from_millis(3_500)
    } else {
        budget
    };
    let z3_bin = resolve_z3_bin(z3_path)?;
    let worker_cap = if !expanded { 3 } else { CUTPOINT_WORKERS };
    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(worker_cap);
    let want_workers = if script.defs_order.len() > FAST_CELL_DEF_THRESHOLD && effective_ms > 50 {
        max_workers
    } else {
        1
    };
    let mut sessions = Vec::with_capacity(want_workers);
    for _ in 0..want_workers {
        sessions.push(Z3Session::spawn(&z3_bin)?);
    }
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
        let empty_facts = BoolFacts::default();
        for env in &envs {
            for cell_expr in &cell_exprs {
                if matches!(
                    eval_expr(cell_expr, env, &script.decl_map),
                    EvalVal::Bv(1, 1)
                ) && matches!(
                    eval_expr(&goal_expr, env, &script.decl_map),
                    EvalVal::Bv(1, 1)
                ) {
                    let (full_prep, _) = render_cell_script(
                        &script,
                        cell_expr,
                        &goal_expr,
                        &global_subst,
                        &empty_facts,
                        rem_ms().min(300).max(1),
                        true,
                    );
                    let full_free = collect_free_syms(&script, &full_prep);
                    if !full_free.is_empty()
                        && let Some(model) = try_pinned_full(
                            &script,
                            &full_prep,
                            &full_free,
                            None,
                            Some(env.as_slice()),
                            primary_session(&mut sessions)?,
                        )?
                    {
                        return Ok(Some(TvVerdict::Counterexample(model)));
                    }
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
            return Ok(Some(TvVerdict::Unknown("no global cutpoints".to_owned())));
        }
        global_envs = Some(envs);
    }

    let Some(all_bool_facts) = probe_all_cells_bool_facts(
        &script,
        &cell_exprs,
        &goal_expr,
        &global_subst,
        global_envs.as_deref(),
        primary_session(&mut sessions)?,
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
    let active_cells: Vec<(usize, &Expr, BoolFacts)> = cell_exprs
        .iter()
        .zip(all_bool_facts)
        .enumerate()
        .filter_map(|(k, (ce, maybe_facts))| maybe_facts.map(|bf| (k, ce, bf)))
        .collect();
    let chunk_size = sessions.len().max(1);
    let shared = CellFallbackCtx {
        script: &script,
        base_subst: &global_subst,
        global_envs: global_envs.as_deref(),
        goal_expr: &goal_expr,
        start,
        budget: effective_budget,
    };
    for chunk in active_cells.chunks(chunk_size) {
        let left = eff_rem_ms();
        if left == 0 {
            if let Some(&(k, _, _)) = chunk.first() {
                return Ok(Some(TvVerdict::Unknown(format!("cell {k}: timeout"))));
            }
            break;
        }
        let fast_cell_ms = if expanded {
            EXPANDED_FAST_CELL_TIMEOUT_MS
        } else {
            LEAN_FAST_CELL_TIMEOUT_MS
        };
        let fast_ms = left.min(fast_cell_ms).max(1);
        let outcomes = run_cell_fast_chunk(
            &script,
            &global_subst,
            global_envs.as_deref(),
            &goal_expr,
            chunk,
            fast_ms,
            start + effective_budget,
            &mut sessions,
        )?;
        let mut unresolved = Vec::new();
        for ((k, cell_expr, bool_facts), outcome) in chunk.iter().zip(outcomes) {
            match outcome {
                CellCheck::Unsat => continue,
                CellCheck::Counterexample(model) => {
                    return Ok(Some(TvVerdict::Counterexample(model)));
                }
                CellCheck::Unresolved(_) => unresolved.push((*k, *cell_expr, bool_facts)),
            }
        }
        if !expanded || unresolved.len() == 1 || sessions.len() <= 1 {
            for (k, cell_expr, bool_facts) in unresolved {
                match solve_cell_fallback(&shared, cell_expr, bool_facts, &mut sessions)? {
                    CellCheck::Unsat => {}
                    CellCheck::Counterexample(model) => {
                        return Ok(Some(TvVerdict::Counterexample(model)));
                    }
                    CellCheck::Unresolved(other) => {
                        return Ok(Some(TvVerdict::Unknown(format!("cell {k}: {other}"))));
                    }
                }
            }
        } else if !unresolved.is_empty() {
            let par_res: Vec<(usize, Result<CellCheck, TvError>)> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(unresolved.len());
                for ((k, cell_expr, bool_facts), sess) in unresolved.iter().zip(sessions.iter_mut())
                {
                    let k = *k;
                    let cell_expr = *cell_expr;
                    let bool_facts = *bool_facts;
                    handles.push(scope.spawn(move || {
                        let res = solve_cell_fallback(
                            &shared,
                            cell_expr,
                            bool_facts,
                            std::slice::from_mut(sess),
                        );
                        (k, res)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            (
                                0,
                                Err(TvError::Z3Protocol(
                                    "cell fallback worker panicked".to_owned(),
                                )),
                            )
                        })
                    })
                    .collect()
            });
            for (k, res) in par_res {
                match res? {
                    CellCheck::Unsat => {}
                    CellCheck::Counterexample(model) => {
                        return Ok(Some(TvVerdict::Counterexample(model)));
                    }
                    CellCheck::Unresolved(other) => {
                        return Ok(Some(TvVerdict::Unknown(format!("cell {k}: {other}"))));
                    }
                }
            }
        }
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
