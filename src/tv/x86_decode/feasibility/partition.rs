use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::ir::{Function, Op};

use crate::tv::rvsdg_bv::{EncodedFunctionBv, StoreSlots, return_values_equal};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, arr_select, bv_u64, bvne, resolve_z3_bin, run_z3_query_with,
    smt_and, smt_not, smt_or,
};

use super::certify::certify_partition_lemmas_with_deadline;
use super::{PARTITION_FAST_PROBE_MS, rem_deadline_ms};

/// Checks `slices` against `builder`, decomposing via `partition` only after
/// Slice 0 (`(not (or P_0 ... P_m))`) proves `unsat` in Z3. Falls back to the
/// monolithic `slices` query if Slice 0 is `sat` or `unknown`. When a cell
/// hits the fast probe budget, derives Z3-certified pure-BV lemmas (`(= sym K)`
/// and `(distinct inp 0)`) per remaining cell before re-solving with `effective_ms`.
#[cfg(test)]
pub(super) fn check_sat_with_partition(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    effective_ms: u32,
    slices: &[String],
    partition: &[String],
) -> Result<TvVerdict, TvError> {
    check_sat_with_partition_with_mode(builder, z3_path, effective_ms, slices, partition, false)
}

fn check_sat_with_partition_with_mode(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    effective_ms: u32,
    slices: &[String],
    partition: &[String],
    prefer_sat_first: bool,
) -> Result<TvVerdict, TvError> {
    if partition.len() <= 1 || slices.is_empty() {
        return builder.check_sat_slices_with_z3(z3_path, effective_ms, slices);
    }

    let deadline = Instant::now() + Duration::from_millis(u64::from(effective_ms));

    // Slice 0: self-certifying exhaustiveness proof over input domains and IR bounds.
    // By monotonicity, UNSAT on a cone-pruned subset of assertions implies UNSAT on full `builder`.
    let exhaust_guard = smt_not(&smt_or(partition));
    let light_verdict = try_light_exhaust_guard(
        builder,
        z3_path,
        rem_deadline_ms(deadline).min(250),
        &exhaust_guard,
    )?;
    let exhaust_verdict = match light_verdict {
        Some(TvVerdict::ProvenEquivalent) => TvVerdict::ProvenEquivalent,
        _ => {
            let rem = rem_deadline_ms(deadline).min(4_000).max(1);
            builder.check_sat_slices_with_z3(z3_path, rem, std::slice::from_ref(&exhaust_guard))?
        }
    };
    if exhaust_verdict != TvVerdict::ProvenEquivalent {
        let rem = rem_deadline_ms(deadline);
        if rem <= 5 {
            return Ok(TvVerdict::Unknown("timeout".to_owned()));
        }
        return builder.check_sat_slices_with_z3(z3_path, rem, slices);
    }

    let goal = smt_or(slices);
    if partition.len() > 4 {
        let rem = rem_deadline_ms(deadline);
        if rem <= 5 {
            return Ok(TvVerdict::Unknown("timeout".to_owned()));
        }
        let cut_ms = if rem > 4_000 { rem.min(18_000) } else { rem };
        let cut_verdict = crate::tv::x86_decode::cutpoint::solve_partition_with_cutpoints(
            builder,
            z3_path,
            cut_ms,
            partition,
            &goal,
            prefer_sat_first,
        )?;
        if !matches!(cut_verdict, TvVerdict::Unknown(_)) || rem_deadline_ms(deadline) <= 500 {
            return Ok(cut_verdict);
        }
    }
    let part_slices: Vec<String> = partition
        .iter()
        .map(|cell| smt_and(&[cell.clone(), goal.clone()]))
        .collect();

    let mut pos = 0usize;
    let mut step_idx = 0usize;
    let skip_unrefined_probe = partition.len() > 8
        && effective_ms > 4_000
        && builder.render_body(PARTITION_FAST_PROBE_MS).len() + part_slices[0].len() > 128 * 1024;
    while pos < part_slices.len() {
        let rem = rem_deadline_ms(deadline);
        if rem <= 5 {
            return Ok(TvVerdict::Unknown("timeout".to_owned()));
        }
        let probe_ms = rem.min(PARTITION_FAST_PROBE_MS);
        let end = (pos
            + match step_idx {
                0 => 2,
                1 => 1,
                _ => 4,
            })
        .min(part_slices.len());
        let probe_verdict = if skip_unrefined_probe {
            TvVerdict::Unknown("skip unrefined".to_owned())
        } else {
            builder.check_sat_slices_with_z3(z3_path, probe_ms, &part_slices[pos..end])?
        };
        match probe_verdict {
            TvVerdict::ProvenEquivalent => {
                pos = end;
                step_idx += 1;
            }
            TvVerdict::Counterexample(model) => return Ok(TvVerdict::Counterexample(model)),
            TvVerdict::Unknown(_) => {
                let rem_ms = rem_deadline_ms(deadline);
                if rem_ms <= 5 {
                    return Ok(TvVerdict::Unknown("timeout".to_owned()));
                }
                let refined = match build_refined_partition_slices_with_deadline(
                    builder,
                    z3_path,
                    rem_ms,
                    deadline,
                    &partition[pos..],
                    &goal,
                ) {
                    Ok(r) => r,
                    Err(TvError::Z3Protocol(msg))
                        if msg.contains("`unknown`") || msg.contains("canceled") =>
                    {
                        return Ok(TvVerdict::Unknown("timeout".to_owned()));
                    }
                    Err(e) => return Err(e),
                };
                return builder.check_sat_slices_monotone(z3_path, deadline, &refined);
            }
        }
    }
    Ok(TvVerdict::ProvenEquivalent)
}

fn build_refined_partition_slices_with_deadline(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    timeout_ms: u32,
    deadline: Instant,
    cells: &[String],
    goal: &str,
) -> Result<Vec<String>, TvError> {
    let certified =
        certify_partition_lemmas_with_deadline(builder, z3_path, cells, timeout_ms, deadline)?;
    let mut refined = Vec::new();
    for (cell, maybe_lemmas) in cells.iter().zip(certified.into_iter()) {
        let Some(lemmas) = maybe_lemmas else {
            continue;
        };
        let mut terms = Vec::with_capacity(2 + lemmas.len());
        terms.push(cell.clone());
        terms.extend(lemmas);
        terms.push(goal.to_owned());
        refined.push(smt_and(&terms));
    }
    Ok(refined)
}

#[cfg(test)]
pub(super) fn build_refined_partition_slices(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    timeout_ms: u32,
    cells: &[String],
    goal: &str,
) -> Result<Vec<String>, TvError> {
    let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
    build_refined_partition_slices_with_deadline(
        builder, z3_path, timeout_ms, deadline, cells, goal,
    )
}

pub(in crate::tv::x86_decode) fn solve_tv_with_partition(
    builder: &SmtBuilder,
    func: &Function,
    ir_out: &EncodedFunctionBv,
    byte_out: &EncodedFunctionBv,
    ir_slots: &StoreSlots,
    byte_slots: &StoreSlots,
    trap_conds: Vec<String>,
    loop_overflow_conds: Vec<String>,
    ir_partition: &[String],
    z3_path: Option<&Path>,
    timeout_ms: u64,
    prefer_sat_first: bool,
) -> Result<(TvVerdict, u64), TvError> {
    let mut ret_eq_terms = Vec::with_capacity(ir_out.returns.len());
    let mut non_mem_idx = 0usize;
    for &ty in &func.return_tys {
        if ty.is_mem_token() {
            continue;
        }
        if let (Some(ir_ret), Some(b_ret)) = (
            ir_out.returns.get(non_mem_idx),
            byte_out.returns.get(non_mem_idx),
        ) {
            ret_eq_terms.push(return_values_equal(ir_ret, b_ret, ty));
        }
        non_mem_idx += 1;
    }

    let mut slices = Vec::new();
    let mut head_terms = trap_conds;
    head_terms.extend(loop_overflow_conds);
    if !ret_eq_terms.is_empty() {
        head_terms.push(smt_not(&smt_and(&ret_eq_terms)));
    }
    if !head_terms.is_empty() {
        slices.push(smt_or(&head_terms));
    }

    let uses_mem = func.nodes.iter().any(|n| matches!(n.op, Op::Store { .. }));
    if uses_mem {
        for (b_idx, (ir_mem, byte_mem)) in ir_out
            .final_mems
            .iter()
            .zip(byte_out.final_mems.iter())
            .enumerate()
        {
            if ir_mem == byte_mem {
                continue;
            }
            let ir_sym = ir_slots
                .has_symbolic_store
                .get(b_idx)
                .copied()
                .unwrap_or(false);
            let byte_sym = byte_slots
                .has_symbolic_store
                .get(b_idx)
                .copied()
                .unwrap_or(false);
            if !ir_sym && !byte_sym {
                let mut slots = BTreeSet::new();
                if let Some(s) = ir_slots.concrete_slots.get(b_idx) {
                    slots.extend(s.iter().copied());
                }
                if let Some(s) = byte_slots.concrete_slots.get(b_idx) {
                    slots.extend(s.iter().copied());
                }
                if slots.is_empty() {
                    slices.push(bvne(ir_mem, byte_mem));
                } else {
                    for slot in slots {
                        let slot_bv = bv_u64(slot, 64);
                        slices.push(bvne(
                            &arr_select(ir_mem, &slot_bv),
                            &arr_select(byte_mem, &slot_bv),
                        ));
                    }
                }
            } else {
                slices.push(bvne(ir_mem, byte_mem));
            }
        }
    }

    let effective_ms = if timeout_ms == 0 {
        crate::tv::smt2::DEFAULT_Z3_TIMEOUT_MS
    } else {
        u32::try_from(timeout_ms).unwrap_or(u32::MAX)
    };
    let t0 = Instant::now();
    let verdict = check_sat_with_partition_with_mode(
        builder,
        z3_path,
        effective_ms,
        &slices,
        ir_partition,
        prefer_sat_first,
    )?;
    let z3_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok((verdict, z3_ms))
}

fn scan_decl_tokens<'a>(s: &str, all_decls: &HashSet<&'a str>, out: &mut HashSet<&'a str>) {
    for tok in s.split(|c: char| c.is_ascii_whitespace() || c == '(' || c == ')') {
        if let Some(&sym) = all_decls.get(tok) {
            out.insert(sym);
        }
    }
}

fn extract_def_lhs(a: &str) -> Option<&str> {
    let rest = a.trim().strip_prefix("(assert (= ")?;
    let lhs = rest.split([' ', '\t', ')']).next()?;
    (!lhs.is_empty() && rest[lhs.len()..].starts_with(' ')).then_some(lhs)
}

fn try_light_exhaust_guard(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    timeout_ms: u32,
    exhaust_guard: &str,
) -> Result<Option<TvVerdict>, TvError> {
    if timeout_ms <= 5 {
        return Ok(None);
    }
    let decls = builder.declarations();
    let asserts = builder.assertions();
    if asserts.len() < 32 {
        return Ok(None);
    }
    let mut decl_names: Vec<Option<&str>> = Vec::with_capacity(decls.len());
    let mut all_decls: HashSet<&str> = HashSet::with_capacity(decls.len());
    for d in decls {
        let name = d
            .strip_prefix("(declare-const ")
            .and_then(|r| r.split_whitespace().next());
        if let Some(sym) = name {
            all_decls.insert(sym);
        }
        decl_names.push(name);
    }
    let mut needed: HashSet<&str> = HashSet::new();
    scan_decl_tokens(exhaust_guard, &all_decls, &mut needed);

    let def_lhs: Vec<Option<&str>> = asserts
        .iter()
        .map(|a| extract_def_lhs(a).filter(|lhs| all_decls.contains(lhs)))
        .collect();
    let mut keep = vec![false; asserts.len()];
    for _ in 0..2 {
        let mut non_def_added = false;
        for i in (0..asserts.len()).rev() {
            if keep[i] {
                continue;
            }
            let a = asserts[i].as_str();
            let (is_non_def, take) = if let Some(lhs) = def_lhs[i] {
                (false, needed.contains(lhs))
            } else {
                let hit = a.trim() == "(assert false)"
                    || a.split(|c: char| c.is_ascii_whitespace() || c == '(' || c == ')')
                        .any(|t| !t.is_empty() && needed.contains(t));
                (true, hit)
            };
            if take {
                keep[i] = true;
                scan_decl_tokens(a, &all_decls, &mut needed);
                if is_non_def {
                    non_def_added = true;
                }
            }
        }
        if !non_def_added {
            break;
        }
    }

    let kept_count = keep.iter().filter(|&&k| k).count();
    if kept_count >= asserts.len() {
        return Ok(None);
    }

    let mut uses_arrays = exhaust_guard.contains("Array")
        || exhaust_guard.contains("(select ")
        || exhaust_guard.contains("(store ");
    let mut uses_fp = exhaust_guard.contains("(_ FloatingPoint") || exhaust_guard.contains("(fp.");
    let mut body = String::new();
    for (d, name) in decls.iter().zip(decl_names.iter()) {
        if name.is_some_and(|sym| needed.contains(sym)) {
            uses_arrays |= d.contains("Array");
            uses_fp |= d.contains("(_ FloatingPoint");
            body.push_str(d);
            body.push('\n');
        }
    }
    for (a, &k) in asserts.iter().zip(keep.iter()) {
        if k {
            uses_arrays |= a.contains("Array") || a.contains("(select ") || a.contains("(store ");
            uses_fp |= a.contains("(_ FloatingPoint") || a.contains("(fp.");
            body.push_str(a);
            body.push('\n');
        }
    }
    let logic = match (uses_arrays, uses_fp) {
        (true, true) => "ALL",
        (false, true) => "QF_BVFP",
        (true, false) => "QF_ABV",
        (false, false) => "QF_BV",
    };
    let light_script = format!(
        "(set-logic {logic})\n(set-option :timeout {timeout_ms})\n{body}(assert {exhaust_guard})\n"
    );
    let z3_bin = resolve_z3_bin(z3_path)?;
    match run_z3_query_with(&z3_bin, &light_script) {
        Ok(TvVerdict::ProvenEquivalent) => Ok(Some(TvVerdict::ProvenEquivalent)),
        Ok(_) | Err(TvError::Z3Protocol(_)) => Ok(None),
        Err(e) => Err(e),
    }
}
