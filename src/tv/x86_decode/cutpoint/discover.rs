use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::tv::smt2::{TvError, Z3Session};

use super::eval::{EvalVal, Expr, ScriptData};
use super::eval_parse::{
    is_inductive_script, is_ir_gamma_sym, is_ir_sym, is_ir_theta_sym, is_x86_sym,
};
use super::render::{build_cutpoint_batch_queries, build_cutpoint_query, can_skolemize_frontier};

fn record_cutpoint_pair(
    script: &ScriptData,
    subst: &mut HashMap<usize, usize>,
    frontier: &mut HashSet<usize>,
    b_idx: usize,
    ir_idx: usize,
) {
    subst.insert(b_idx, ir_idx);
    if can_skolemize_frontier(script, ir_idx) {
        frontier.insert(ir_idx);
    }
}
use super::{
    CUTPOINT_FALLBACK_TIMEOUT_MS, CUTPOINT_Z3_TIMEOUT_MS, is_expanded_profile, primary_session,
};

fn run_pipelined_worker(
    sess: &mut Z3Session,
    indices: &[usize],
    queries: &[String],
) -> Result<Vec<(usize, String)>, TvError> {
    if indices.is_empty() {
        return Ok(Vec::new());
    }
    if indices.len() == 1 {
        let pos = indices[0];
        let out = sess.run_query(&queries[pos])?;
        let line = out.lines().next().map(str::trim).unwrap_or("").to_owned();
        return Ok(vec![(pos, line)]);
    }
    let total_len: usize = indices.iter().map(|&p| queries[p].len() + 9).sum();
    let mut buf = String::with_capacity(total_len);
    for &pos in indices {
        buf.push_str("(reset)\n");
        buf.push_str(&queries[pos]);
        if !queries[pos].ends_with('\n') {
            buf.push('\n');
        }
    }
    let out = sess.run_raw_no_reset(&buf)?;
    let lines: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() == indices.len()
        && lines
            .iter()
            .all(|l| matches!(*l, "unsat" | "sat" | "unknown"))
    {
        Ok(indices
            .iter()
            .copied()
            .zip(lines.into_iter().map(str::to_owned))
            .collect())
    } else {
        Ok(indices.iter().map(|&pos| (pos, String::new())).collect())
    }
}

fn run_queries_round_robin(
    sessions: &mut [Z3Session],
    queries: &[String],
) -> Result<Vec<String>, TvError> {
    if queries.is_empty() {
        return Ok(Vec::new());
    }
    let w = sessions.len().min(queries.len());
    if w <= 1 {
        let sess = primary_session(sessions)?;
        let indices: Vec<usize> = (0..queries.len()).collect();
        let pairs = run_pipelined_worker(sess, &indices, queries)?;
        return Ok(pairs.into_iter().map(|(_, s)| s).collect());
    }
    let per_worker: Vec<Result<Vec<(usize, String)>, TvError>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(w);
        for (wi, sess) in sessions.iter_mut().take(w).enumerate() {
            handles.push(scope.spawn(move || {
                let indices: Vec<usize> = (wi..queries.len()).step_by(w).collect();
                run_pipelined_worker(sess, &indices, queries)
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
                && let Some(next_idx) = items[1].sym_idx(&script.decl_map)
            {
                cur = next_idx;
                continue;
            }
        } else if items.len() == 2
            && let Expr::List(head) = &items[0]
            && head.len() >= 2
            && head[0].is_atom("_")
        {
            if let Some(next_idx) = items[1].sym_idx(&script.decl_map) {
                cur = next_idx;
                continue;
            }
            if let Expr::List(inner) = &items[1]
                && inner.len() == 2
                && let Some(next_idx) = inner[1].sym_idx(&script.decl_map)
            {
                cur = next_idx;
                continue;
            }
        }
        return false;
    }
    false
}

pub(super) fn discover_and_prove_cutpoints(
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
    let inductive = is_inductive_script(script);
    let sig_of = |idx: usize| -> Option<(u128, u128, u128, u64, u16)> {
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        let mut any_diff = false;
        let val_key = |ev: &EvalVal| -> Option<(u128, u16)> {
            match ev {
                EvalVal::Bv(v, 64) => Some((*v, 64)),
                EvalVal::Bv(v, w)
                    if (expanded && matches!(w, 32 | 128)) || (inductive && *w == 32) =>
                {
                    Some((*v, *w))
                }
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
        } else if inductive {
            decl.bv_width.is_some_and(|w| matches!(w, 32 | 64))
        } else {
            decl.bv_width == Some(64)
        };
        if !width_ok {
            continue;
        }
        let Some(sig) = sig_of(d_idx) else {
            continue;
        };
        let is_ir_cand = is_ir_sym(name)
            && !is_ir_theta_sym(name)
            && if expanded {
                scope_needed.is_some() || !script.depends_on_ir_g[d_idx]
            } else if inductive {
                scope_needed.is_some() || !is_ir_gamma_sym(name)
            } else {
                !is_ir_gamma_sym(name)
            }
            && script.defs[d_idx]
                .as_ref()
                .is_some_and(|d| d.has_nontrivial_ir_op);
        if is_ir_cand {
            ir_base = ir_base.min(script.def_rank[d_idx]);
            ir_order.push((d_idx, sig));
        } else if is_x86_sym(name) && !subst.contains_key(&d_idx) {
            b_base = b_base.min(script.def_rank[d_idx]);
            b_by_sig.entry(sig).or_default().push(d_idx);
        }
    }

    let mut frontier: HashSet<usize> = subst
        .iter()
        .filter(|&(&b, &i)| {
            can_skolemize_frontier(script, i) && scope_needed.is_none_or(|mask| mask[b])
        })
        .map(|(_, &i)| i)
        .collect();
    let mut work_items: Vec<(usize, Vec<usize>)> = Vec::new();
    for (ir_idx, sig) in ir_order {
        let already_covered = subst
            .iter()
            .any(|(&b, &v)| v == ir_idx && scope_needed.is_none_or(|mask| mask[b]));
        if already_covered {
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
                // Exact Granlund-Montgomery reciprocal for / 35 over all u64: ceil(2^70 / 35).
                const INV_35_M: u128 = 0x1_d41d_41d4_1d41_d41e;
                let diff = script.def_rank[bi].saturating_sub(b_base).abs_diff(ir_rel);
                ((diff as u128 * INV_35_M) >> 70) as usize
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
    let mut exp_bm = 8usize;
    let mut lean_bm = sessions.len().max(4) * 2;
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
            || (!(expanded || inductive) && unproved >= 5)
            || ((expanded || inductive) && (consec_to >= consec_cap || tot_to >= total_cap))
        {
            break;
        }
        let q_ms = if inductive && !expanded {
            150
        } else {
            CUTPOINT_Z3_TIMEOUT_MS
        }
        .min(rem_cap)
        .max(1);
        let query_cap = if expanded {
            rem_cap.min(900)
        } else if inductive {
            rem_cap.min(350)
        } else {
            q_ms
        };
        let batch_max = if expanded {
            exp_bm
        } else if !inductive {
            lean_bm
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
                    record_cutpoint_pair(script, subst, &mut frontier, b_idx, ir_idx);
                    accepted += 1;
                } else {
                    break;
                }
            }
            if accepted > 0 {
                consec_to = 0;
            }
            if expanded && accepted == batch_pairs.len() {
                exp_bm = (exp_bm * 2).min(24);
            } else if expanded && accepted == 0 {
                exp_bm = 1;
            } else if !expanded && !inductive {
                if accepted == batch_pairs.len() {
                    lean_bm = (lean_bm * 2).min(32);
                } else {
                    lean_bm = 8;
                }
            }
            if accepted < batch_pairs.len()
                && let Some(&item_j) = batch_indices.get(accepted)
            {
                let rem_cap_f = rem_cap_now();
                let budget_ok = rem_cap_f > 0
                    && if expanded || inductive {
                        consec_to < consec_cap && tot_to < total_cap
                    } else {
                        unproved < 5
                    };
                if budget_ok && let Some((ir_idx, sorted)) = work_items.get(item_j) {
                    let b0_line = lines.get(accepted).map(String::as_str);
                    let skip_b0 = b0_line == Some("sat");
                    let b0_timed_out = b0_line == Some("unknown");
                    let q_cap_f = if expanded {
                        rem_cap_f.min(900)
                    } else if inductive {
                        rem_cap_f.min(350)
                    } else {
                        q_ms
                    };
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
    if sessions.len() >= 2 && par_cands.len() >= 2 {
        let queries: Vec<String> = par_cands.iter().map(|(_, _, q)| q.clone()).collect();
        let lines = run_queries_round_robin(sessions, &queries)?;
        for ((b_idx, distinct, _), st) in par_cands.into_iter().zip(lines) {
            match st.as_str() {
                "unsat" => {
                    record_cutpoint_pair(script, subst, frontier, b_idx, ir_idx);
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
                    record_cutpoint_pair(script, subst, frontier, b_idx, ir_idx);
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
            record_cutpoint_pair(script, subst, frontier, b_idx, ir_idx);
            return Ok((true, false));
        }
    }
    Ok((false, timeouts > 0))
}
