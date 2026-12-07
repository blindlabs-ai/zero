//! Sound simulation-guided cut-point equivalence prover for bounded loop TV.
//!
//! Concrete DAG evaluation is strictly an untrusted candidate proposer: every
//! cut-point substitution MUST be proved `UNSAT` by Z3 (with global lemmas
//! proved under `ir_bound_preconds` alone, and cell-scoped lemmas strictly
//! confined to `cell_k`), frontier upper-bit invariants are derived strictly
//! syntactically, and the final verdict always comes from Z3.

mod eval;
mod probe;
mod render;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::tv::sexpr::{SExpr, parse_all_sexprs};
use crate::tv::smt2::{SmtBuilder, TvError, TvVerdict, Z3Session, resolve_z3_bin, smt_or};
use crate::tv::smt2_prune::prune_and_ackermannize;
use crate::tv::smt2_tactics::check_sat_tactic_cmd;

use self::eval::{
    DeclInfo, EvalVal, Expr, ScriptData, eval_expr, parse_one_expr, parse_script_data,
};
use self::probe::{BoolFacts, build_eval_envs, probe_all_cells_bool_facts};
use self::render::{
    build_cutpoint_batch_queries, build_cutpoint_query, cell_needed_mask, render_cell_script,
};

const CUTPOINT_Z3_TIMEOUT_MS: u32 = 80;
const CUTPOINT_FALLBACK_TIMEOUT_MS: u32 = 25;
const FAST_CELL_DEF_THRESHOLD: usize = 250;
const FAST_CELL_TIMEOUT_MS: u32 = 50;
const CUTPOINT_WORKERS: usize = 3;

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
    let per_worker: Vec<Result<Vec<(usize, String)>, TvError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(w);
        for (wid, sess) in sessions.iter_mut().enumerate() {
            handles.push(scope.spawn(move || {
                let mut local = Vec::new();
                for (pos, q) in queries.iter().enumerate() {
                    if pos % w == wid {
                        let out = sess.run_query(q)?;
                        let line = out.lines().next().map(str::trim).unwrap_or("").to_owned();
                        local.push((pos, line));
                    }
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
    let sig_of = |idx: usize| -> Option<(u128, u128, u128, u64)> {
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        let mut any_diff = false;
        let first = match envs[0][idx] {
            EvalVal::Bv(v, 64) => v,
            _ => return None,
        };
        for env in envs {
            let EvalVal::Bv(v, 64) = env[idx] else {
                return None;
            };
            if v != first {
                any_diff = true;
            }
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ (v as u64);
            h ^= h >> 30;
        }
        if !any_diff {
            return None;
        }
        match (&envs[0][idx], &envs[1][idx], &envs[2][idx]) {
            (EvalVal::Bv(a, 64), EvalVal::Bv(b, 64), EvalVal::Bv(c, 64)) => Some((*a, *b, *c, h)),
            _ => None,
        }
    };

    let mut b_by_sig: HashMap<(u128, u128, u128, u64), Vec<usize>> = HashMap::new();
    let mut ir_order = Vec::new();
    for &d_idx in &script.defs_order {
        if scope_needed.is_some_and(|mask| !mask[d_idx]) {
            continue;
        }
        if script.decls[d_idx].bv_width != Some(64) {
            continue;
        }
        let Some(sig) = sig_of(d_idx) else {
            continue;
        };
        let name = &script.decls[d_idx].name;
        if name.starts_with("ir_")
            && !name.starts_with("ir_t")
            && !name.starts_with("ir_g")
            && script.defs[d_idx]
                .as_ref()
                .is_some_and(|d| d.has_nontrivial_ir_op)
        {
            ir_order.push((d_idx, sig));
        } else if name.starts_with("b_") && !subst.contains_key(&d_idx) {
            b_by_sig.entry(sig).or_default().push(d_idx);
        }
    }

    let mut frontier: HashSet<usize> = subst.values().copied().collect();
    let mut total_unproved = 0usize;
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
        sorted.sort_by_key(|&bi| {
            let compat = usize::from(script.zext_bits[bi] < ir_zb);
            let temp = usize::from(
                script.decls[bi].name.contains("_alul_")
                    || script.decls[bi].name.contains("_alur_")
                    || script.decls[bi].name.contains("_ldreg_"),
            );
            let non_barrett = usize::from(!is_barrett_or_mul(script, bi));
            let is_z32 = usize::from(script.decls[bi].name.contains("_z32_"));
            (compat, temp, non_barrett, is_z32, bi)
        });
        work_items.push((ir_idx, sorted));
    }

    let mut idx = 0usize;
    while idx < work_items.len() {
        let now = Instant::now();
        if now >= pass_deadline
            || now.saturating_duration_since(start) >= budget
            || total_unproved >= 5
        {
            break;
        }
        let rem_ms = budget.saturating_sub(start.elapsed()).as_millis().max(1);
        let q_ms = CUTPOINT_Z3_TIMEOUT_MS.min(u32::try_from(rem_ms).unwrap_or(u32::MAX));

        // Telescoping Cut-Rule batch (4 early, up to 16 after): prove k-th equality under 0..k-1
        // frontier/subst, accepting ONLY the maximal contiguous unsat prefix 0..j.
        let batch_max = if idx < 24 { 4 } else { 16 };
        let mut batch_pairs = Vec::with_capacity(batch_max);
        let mut batch_indices = Vec::with_capacity(batch_max);
        let mut batch_b_used = HashSet::new();
        let mut scan = idx;
        while scan < work_items.len() && batch_pairs.len() < batch_max {
            let (ir_idx, sorted) = &work_items[scan];
            if let Some(&b0) = sorted
                .iter()
                .take(6)
                .find(|&&bi| !subst.contains_key(&bi) && !batch_b_used.contains(&bi))
            {
                batch_b_used.insert(b0);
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
            if accepted < batch_pairs.len()
                && let Some(&item_j) = batch_indices.get(accepted)
            {
                let now_f = Instant::now();
                if now_f < pass_deadline
                    && now_f.saturating_duration_since(start) < budget
                    && total_unproved < 5
                    && let Some((ir_idx, sorted)) = work_items.get(item_j)
                {
                    let b0_line = lines.get(accepted).map(String::as_str);
                    let skip_b0 = b0_line == Some("sat");
                    let b0_timed_out = b0_line == Some("unknown");
                    if !probe_single_cutpoint(
                        script,
                        (*ir_idx, sorted),
                        (subst, &mut frontier),
                        cell_guard,
                        (q_ms, skip_b0, b0_timed_out),
                        primary_session(sessions)?,
                    )? {
                        total_unproved += 1;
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

        if let Some((ir_idx, sorted)) = work_items.get(idx)
            && !probe_single_cutpoint(
                script,
                (*ir_idx, sorted),
                (subst, &mut frontier),
                cell_guard,
                (q_ms, false, false),
                primary_session(sessions)?,
            )?
        {
            total_unproved += 1;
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
    (q_ms, skip_b0_frontier, b0_timed_out): (u32, bool, bool),
    session: &mut Z3Session,
) -> Result<bool, TvError> {
    let mut sat_cands = Vec::new();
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
            if b0_timed_out {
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
        );
        let st = session.run_query(&q)?;
        match st.lines().next().map(str::trim) {
            Some("unsat") => {
                subst.insert(b_idx, ir_idx);
                frontier.insert(ir_idx);
                return Ok(true);
            }
            Some("sat") => {
                sat_cands.push((b_idx, distinct));
            }
            _ => {
                break;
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
        );
        if session.run_query(&q_full)?.lines().next().map(str::trim) == Some("unsat") {
            subst.insert(b_idx, ir_idx);
            frontier.insert(ir_idx);
            return Ok(true);
        }
    }
    Ok(false)
}

enum CellCheck {
    Unsat,
    Counterexample(String),
    Unresolved(String),
}

fn cell_check_cmd(prepared: &str, ms: u32) -> String {
    if (6..350).contains(&ms) {
        let t1 = (ms / 2).max(5);
        let tactic = if prepared.contains("(set-logic QF_ABV)") {
            "(then simplify propagate-values solve-eqs ackermannize_bv smt)"
        } else {
            "(then simplify propagate-values solve-eqs bit-blast sat)"
        };
        format!(
            "(check-sat-using (or-else (try-for {t1_tactic} {t1}) default))\n",
            t1_tactic = tactic
        )
    } else {
        check_sat_tactic_cmd(prepared, Some(ms), false)
    }
}

fn collect_free_syms(script: &ScriptData, smt_src: &str) -> Vec<usize> {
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

fn ground_sort_val(sort: &SExpr<'_>, fill_byte: u8) -> Option<String> {
    match sort {
        SExpr::Atom(a) if a.as_ref() == "Bool" => {
            Some(if fill_byte == 0 { "false" } else { "true" }.to_owned())
        }
        SExpr::List(items)
            if items.len() == 3 && items[0].is_atom("_") && items[1].is_atom("BitVec") =>
        {
            let w: u16 = items[2].as_atom()?.parse().ok()?;
            if w == 0 || w > 128 {
                return None;
            }
            let val: u128 = if fill_byte == 0 {
                0
            } else {
                let mut v = 0u128;
                for _ in 0..usize::from(w).div_ceil(8) {
                    v = (v << 8) | u128::from(fill_byte);
                }
                if w < 128 { v & ((1u128 << w) - 1) } else { v }
            };
            Some(format!("(_ bv{val} {w})"))
        }
        _ => None,
    }
}

fn bv_sort_width(sort: &SExpr<'_>) -> Option<u16> {
    match sort {
        SExpr::List(items)
            if items.len() == 3 && items[0].is_atom("_") && items[1].is_atom("BitVec") =>
        {
            let w: u16 = items[2].as_atom()?.parse().ok()?;
            (1..=128).contains(&w).then_some(w)
        }
        _ => None,
    }
}

fn ground_array_const(sort_str: &str, fill_byte: u8) -> Option<String> {
    let sexprs = parse_all_sexprs(sort_str)?;
    if sexprs.len() != 1 {
        return None;
    }
    let SExpr::List(items) = &sexprs[0] else {
        return None;
    };
    if items.len() != 3 || !items[0].is_atom("Array") {
        return None;
    }
    let elem = ground_sort_val(&items[2], fill_byte)?;
    Some(format!("((as const {sort_str}) {elem})"))
}

fn ground_array_splitmix(sort_str: &str, seed_salt: u64) -> Option<String> {
    let sexprs = parse_all_sexprs(sort_str)?;
    if sexprs.len() != 1 {
        return None;
    }
    let SExpr::List(items) = &sexprs[0] else {
        return None;
    };
    if items.len() != 3 || !items[0].is_atom("Array") {
        return None;
    }
    let idx_w = bv_sort_width(&items[1])?;
    let elem_w = bv_sort_width(&items[2])?;
    let mask = if elem_w < 128 {
        (1u128 << elem_w) - 1
    } else {
        u128::MAX
    };
    let mut expr = format!("((as const {sort_str}) (_ bv0 {elem_w}))");
    let mut s = seed_salt ^ 0x9e37_79b9_7f4a_7c15;
    for i in 0..32u64 {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let val = u128::from(z) & mask;
        expr = format!("(store {expr} (_ bv{i} {idx_w}) (_ bv{val} {elem_w}))");
    }
    Some(expr)
}

fn format_scalar_fallback(decl: &DeclInfo, env_val: Option<&EvalVal>) -> Option<String> {
    if decl.is_bool {
        let b = matches!(env_val, Some(EvalVal::Bv(v, _)) if *v != 0);
        return Some(if b { "true" } else { "false" }.to_owned());
    }
    let w = decl.bv_width?;
    if w == 0 || w > 128 {
        return None;
    }
    let v = match env_val {
        Some(EvalVal::Bv(val, _)) => *val,
        _ => 0,
    };
    let masked = if w < 128 { v & ((1u128 << w) - 1) } else { v };
    Some(format!("(_ bv{masked} {w})"))
}

fn try_pinned_full(
    script: &ScriptData,
    full_prep: &str,
    full_free: &[usize],
    prep_vals: Option<&HashMap<String, String>>,
    env: Option<&[EvalVal]>,
    session: &mut Z3Session,
) -> Result<Option<String>, TvError> {
    let mut scalar_pins = String::new();
    let mut array_idxs = Vec::new();
    for &idx in full_free {
        let decl = &script.decls[idx];
        if decl.is_array {
            array_idxs.push(idx);
        } else if let Some(val) = prep_vals.and_then(|m| m.get(&decl.name)) {
            scalar_pins.push_str("(assert (= ");
            scalar_pins.push_str(&decl.name);
            scalar_pins.push(' ');
            scalar_pins.push_str(val);
            scalar_pins.push_str("))\n");
        } else if let Some(val) = format_scalar_fallback(decl, env.and_then(|e| e.get(idx))) {
            scalar_pins.push_str("(assert (= ");
            scalar_pins.push_str(&decl.name);
            scalar_pins.push(' ');
            scalar_pins.push_str(&val);
            scalar_pins.push_str("))\n");
        }
    }
    if scalar_pins.is_empty() && array_idxs.is_empty() {
        return Ok(None);
    }
    let check_cmd = "(check-sat-using (then simplify propagate-values solve-eqs smt))\n";
    let fills: &[Option<u8>] = if array_idxs.is_empty() {
        &[Some(0x00)]
    } else {
        &[Some(0x00), Some(0x5a), None]
    };
    for &fill_opt in fills {
        let mut pinned = String::with_capacity(full_prep.len() + scalar_pins.len() + 256);
        pinned.push_str(full_prep);
        pinned.push_str(&scalar_pins);
        for &idx in &array_idxs {
            let decl = &script.decls[idx];
            let arr_const = match fill_opt {
                Some(fb) => ground_array_const(&decl.sort_str, fb),
                None => ground_array_splitmix(&decl.sort_str, idx as u64),
            };
            let Some(arr_const) = arr_const else {
                return Ok(None);
            };
            pinned.push_str("(assert (= ");
            pinned.push_str(&decl.name);
            pinned.push(' ');
            pinned.push_str(&arr_const);
            pinned.push_str("))\n");
        }
        let check_out = session.run_query(&format!("{pinned}{check_cmd}"))?;
        match check_out.lines().next().map(str::trim) {
            Some("sat") => {
                let model_out = session.run_query(&format!("{pinned}{check_cmd}(get-model)\n"))?;
                let model = model_out
                    .strip_prefix("sat")
                    .unwrap_or(&model_out)
                    .trim()
                    .to_owned();
                return Ok(Some(model));
            }
            Some("unsat") => continue,
            _ => return Ok(None),
        }
    }
    Ok(None)
}

fn validate_sat_model_on_full(
    ctx: &CellCheckCtx<'_>,
    cell_expr: &Expr,
    prepared: &str,
    full_prep: &str,
    prep_timeout_ms: u32,
    session: &mut Z3Session,
) -> Result<Option<String>, TvError> {
    let script = ctx.script;
    let prep_scalars: Vec<&str> = collect_free_syms(script, prepared)
        .into_iter()
        .filter(|&idx| !script.decls[idx].is_array)
        .map(|idx| script.decls[idx].name.as_str())
        .collect();
    let mut prep_vals: HashMap<String, String> = HashMap::new();
    if !prep_scalars.is_empty() {
        let cmd = cell_check_cmd(prepared, prep_timeout_ms);
        let val_query = format!("{prepared}{cmd}(get-value ({}))\n", prep_scalars.join(" "));
        let val_out = session.run_query(&val_query)?;
        let mut lines = val_out.lines().map(str::trim).filter(|l| !l.is_empty());
        if lines.next() != Some("sat") {
            return Ok(None);
        }
        let rest: String = lines.collect::<Vec<_>>().join(" ");
        let Some(SExpr::List(pairs)) = parse_all_sexprs(&rest).and_then(|mut v| v.pop()) else {
            return Ok(None);
        };
        let empty = HashMap::new();
        for pair in pairs {
            if let SExpr::List(kv) = pair
                && kv.len() == 2
                && let Some(sym) = kv[0].as_atom()
            {
                let mut val_str = String::new();
                Expr::from_sexpr(&kv[1]).fmt_into(&mut val_str, &empty, script);
                prep_vals.insert(sym.to_owned(), val_str);
            }
        }
    }

    let full_free = collect_free_syms(script, full_prep);
    if full_free.is_empty() {
        return Ok(None);
    }
    let env0 = ctx.envs.and_then(|e| e.first()).map(Vec::as_slice);
    if let Some(model) = try_pinned_full(
        script,
        full_prep,
        &full_free,
        Some(&prep_vals),
        env0,
        session,
    )? {
        return Ok(Some(model));
    }
    if let Some(cell_envs) =
        build_eval_envs(script, session, Some(cell_expr), prep_timeout_ms.max(120))?
    {
        for env in &cell_envs {
            if let Some(model) = try_pinned_full(
                script,
                full_prep,
                &full_free,
                Some(&prep_vals),
                Some(env.as_slice()),
                session,
            )? {
                return Ok(Some(model));
            }
            if let Some(model) = try_pinned_full(
                script,
                full_prep,
                &full_free,
                None,
                Some(env.as_slice()),
                session,
            )? {
                return Ok(Some(model));
            }
        }
    }
    Ok(None)
}

struct CellCheckCtx<'a> {
    script: &'a ScriptData,
    subst: &'a HashMap<usize, usize>,
    bool_facts: &'a BoolFacts,
    envs: Option<&'a [Vec<EvalVal>]>,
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
    match out.lines().next().map(str::trim).unwrap_or("") {
        "unsat" => Ok(CellCheck::Unsat),
        "sat"
            if !skipped_nd
                && ctx.bool_facts.atoms.is_empty()
                && ctx.bool_facts.exprs.is_empty() =>
        {
            let model_out = session.run_query(&format!("{prepared}{cmd}(get-model)\n"))?;
            let model = model_out
                .strip_prefix("sat")
                .unwrap_or(&model_out)
                .trim()
                .to_owned();
            Ok(CellCheck::Counterexample(model))
        }
        "sat" => {
            let empty_facts = BoolFacts::default();
            let (full_prep, _) = render_cell_script(
                ctx.script,
                cell_expr,
                goal_expr,
                ctx.subst,
                &empty_facts,
                full_timeout_ms,
                true,
            );
            if let Some(model) = validate_sat_model_on_full(
                ctx, cell_expr, &prepared, &full_prep, timeout_ms, session,
            )? {
                return Ok(CellCheck::Counterexample(model));
            }
            let full_cmd = cell_check_cmd(&full_prep, full_timeout_ms);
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
                other => Ok(CellCheck::Unresolved(other.to_owned())),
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
    let start = Instant::now();
    let budget = Duration::from_millis(u64::from(effective_ms));
    let Some(goal_expr) = parse_one_expr(goal) else {
        return builder.check_sat_slices_with_z3(z3_path, effective_ms, &[goal.to_owned()]);
    };
    let mut cell_exprs = Vec::with_capacity(partition.len());
    for cell in partition {
        let Some(ce) = parse_one_expr(cell) else {
            return builder.check_sat_slices_with_z3(z3_path, effective_ms, &[goal.to_owned()]);
        };
        cell_exprs.push(ce);
    }

    let raw_body = builder.render_body(effective_ms);
    let combined = format!("{raw_body}(assert (or {goal} {}))\n", smt_or(partition));
    let acked = prune_and_ackermannize(&combined);
    let Some(script) = parse_script_data(&acked, true) else {
        return builder.check_sat_slices_with_z3(z3_path, effective_ms, &[goal.to_owned()]);
    };

    let z3_bin = resolve_z3_bin(z3_path)?;
    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(CUTPOINT_WORKERS);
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
        return Ok(TvVerdict::Unknown("timeout".to_owned()));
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
                        return Ok(TvVerdict::Counterexample(model));
                    }
                }
            }
        }
        let pass_deadline = start + (budget * 17) / 20;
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
        return Ok(TvVerdict::Unknown("timeout".to_owned()));
    };

    let active_cells: Vec<(usize, &Expr, BoolFacts)> = cell_exprs
        .iter()
        .zip(all_bool_facts)
        .enumerate()
        .filter_map(|(k, (ce, maybe_facts))| maybe_facts.map(|bf| (k, ce, bf)))
        .collect();
    let chunk_size = sessions.len().max(1);
    for chunk in active_cells.chunks(chunk_size) {
        let left = rem_ms();
        if left == 0 {
            if let Some(&(k, _, _)) = chunk.first() {
                return Ok(TvVerdict::Unknown(format!("cell {k}: timeout")));
            }
            break;
        }
        let fast_ms = left.min(FAST_CELL_TIMEOUT_MS).max(1);
        let outcomes = run_cell_fast_chunk(
            &script,
            &global_subst,
            global_envs.as_deref(),
            &goal_expr,
            chunk,
            fast_ms,
            &mut sessions,
        )?;
        for ((k, cell_expr, bool_facts), outcome) in chunk.iter().zip(outcomes) {
            match outcome {
                CellCheck::Unsat => continue,
                CellCheck::Counterexample(model) => return Ok(TvVerdict::Counterexample(model)),
                CellCheck::Unresolved(_) => {}
            }

            let left2 = rem_ms();
            if left2 <= 5 {
                return Ok(TvVerdict::Unknown(format!("cell {k}: timeout")));
            }
            let mut cell_subst = global_subst.clone();
            let mut cell_envs = None;
            if let Some(envs) = build_eval_envs(
                &script,
                primary_session(&mut sessions)?,
                Some(cell_expr),
                left2.min(300),
            )? {
                let scope_needed = cell_needed_mask(
                    &script,
                    cell_expr,
                    &goal_expr,
                    &cell_subst,
                    bool_facts,
                    false,
                );
                let pass_deadline = Instant::now() + Duration::from_millis(u64::from(left2 / 2));
                discover_and_prove_cutpoints(
                    &script,
                    &envs,
                    &mut sessions,
                    &mut cell_subst,
                    Some(cell_expr),
                    Some(&scope_needed),
                    start,
                    budget,
                    pass_deadline,
                )?;
                cell_envs = Some(envs);
            }
            let left3 = rem_ms();
            if left3 == 0 {
                return Ok(TvVerdict::Unknown(format!("cell {k}: timeout")));
            }
            let full_ctx = CellCheckCtx {
                script: &script,
                subst: &cell_subst,
                bool_facts,
                envs: cell_envs.as_deref().or(global_envs.as_deref()),
            };
            match check_cell_or_recheck(
                &full_ctx,
                cell_expr,
                &goal_expr,
                left3,
                rem_ms().max(1),
                primary_session(&mut sessions)?,
            )? {
                CellCheck::Unsat => {}
                CellCheck::Counterexample(model) => return Ok(TvVerdict::Counterexample(model)),
                CellCheck::Unresolved(other) => {
                    return Ok(TvVerdict::Unknown(format!("cell {k}: {other}")));
                }
            }
        }
    }

    Ok(TvVerdict::ProvenEquivalent)
}
