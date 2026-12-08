use std::collections::{HashMap, HashSet};
use std::path::Path;
#[cfg(test)]
use std::time::Duration;
use std::time::Instant;

use crate::tv::sexpr::{
    SExpr, format_sexpr, is_zero_bv_lit, parse_all_sexprs_prefix, tokenize_smt2,
};
use crate::tv::smt2::{SmtBuilder, TvError, bv_u64, bveq, bvne, invoke_z3_with, resolve_z3_bin};

use super::{LEMMA_PROBE_TIMEOUT_MS, rem_deadline_ms};

const MAX_CANDIDATE_ITES: usize = 32;
const MAX_CANDIDATE_INPUTS: usize = 16;

#[derive(Clone, Debug)]
struct CandidateSym {
    name: String,
    width: u16,
    is_input: bool,
}

struct PureBvContext {
    script_header: String,
    depends_on_arr: HashSet<String>,
    candidates: Vec<CandidateSym>,
}

fn parse_bv_width(sort: &str) -> Option<u16> {
    sort.strip_prefix("(_ BitVec ")?
        .strip_suffix(')')?
        .trim()
        .parse::<u16>()
        .ok()
}

fn expr_refs_any(expr: &str, targets: &HashSet<String>) -> bool {
    tokenize_smt2(expr)
        .unwrap_or_default()
        .into_iter()
        .any(|tok| targets.contains(tok))
}

fn extract_pure_bv_context(builder: &SmtBuilder, timeout_ms: u32) -> PureBvContext {
    let bounded_ms = timeout_ms.min(LEMMA_PROBE_TIMEOUT_MS);
    let body = builder.render_body(bounded_ms);
    let mut decls: Vec<(String, String)> = Vec::new();
    let mut decl_map: HashMap<String, usize> = HashMap::new();
    let mut defs: Vec<(String, String)> = Vec::new();
    let mut def_map: HashMap<String, usize> = HashMap::new();
    let mut other_asserts: Vec<String> = Vec::new();

    for line in body.lines() {
        let s = line.trim();
        if let Some(rest) = s
            .strip_prefix("(declare-const ")
            .and_then(|r| r.strip_suffix(')'))
            && let Some((name, sort)) = rest.split_once(' ')
        {
            let idx = decls.len();
            decl_map.insert(name.to_owned(), idx);
            decls.push((name.to_owned(), sort.to_owned()));
            continue;
        }
        if let Some(rest) = s
            .strip_prefix("(assert (= ")
            .and_then(|r| r.strip_suffix("))"))
            && let Some((name, rhs)) = rest.split_once(' ')
            && decl_map.contains_key(name)
            && !def_map.contains_key(name)
        {
            let idx = defs.len();
            def_map.insert(name.to_owned(), idx);
            defs.push((name.to_owned(), rhs.to_owned()));
            continue;
        }
        if s.starts_with("(assert ") {
            other_asserts.push(s.to_owned());
        }
    }

    let mut depends_on_arr: HashSet<String> = decls
        .iter()
        .filter(|(_, sort)| {
            sort.contains("Array") || sort.contains("FloatingPoint") || sort == "Float32"
        })
        .map(|(name, _)| name.clone())
        .collect();

    loop {
        let mut changed = false;
        for (sym, rhs) in &defs {
            if !depends_on_arr.contains(sym) && expr_refs_any(rhs, &depends_on_arr) {
                depends_on_arr.insert(sym.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut ite_cands: Vec<CandidateSym> = Vec::new();
    let mut input_cands: Vec<CandidateSym> = Vec::new();
    for (name, sort) in &decls {
        if depends_on_arr.contains(name) {
            continue;
        }
        let Some(width) = parse_bv_width(sort) else {
            continue;
        };
        if let Some(&d_idx) = def_map.get(name) {
            let rhs = &defs[d_idx].1;
            if rhs.starts_with("(ite ") && !rhs.ends_with("#x0000000000000001 #x0000000000000000)")
            {
                ite_cands.push(CandidateSym {
                    name: name.clone(),
                    width,
                    is_input: false,
                });
            }
        } else if input_cands.len() < MAX_CANDIDATE_INPUTS {
            input_cands.push(CandidateSym {
                name: name.clone(),
                width,
                is_input: true,
            });
        }
    }

    if ite_cands.len() > MAX_CANDIDATE_ITES {
        let half = MAX_CANDIDATE_ITES / 2;
        let tail_start = ite_cands.len() - half;
        let mut trimmed = ite_cands[..half].to_vec();
        trimmed.extend_from_slice(&ite_cands[tail_start..]);
        ite_cands = trimmed;
    }

    let mut candidates = ite_cands;
    candidates.extend(input_cands);

    let bounded_ms = timeout_ms.min(LEMMA_PROBE_TIMEOUT_MS);
    let mut header = format!("(set-logic QF_BV)\n(set-option :timeout {bounded_ms})\n");
    for (name, sort) in &decls {
        if !depends_on_arr.contains(name) {
            header.push_str(&format!("(declare-const {name} {sort})\n"));
        }
    }
    for (sym, rhs) in &defs {
        if !depends_on_arr.contains(sym) {
            header.push_str(&format!("(assert (= {sym} {rhs}))\n"));
        }
    }
    for a in &other_asserts {
        if !expr_refs_any(a, &depends_on_arr) && !a.contains("fp.") && !a.contains("to_fp") {
            header.push_str(a);
            header.push('\n');
        }
    }

    PureBvContext {
        script_header: header,
        depends_on_arr,
        candidates,
    }
}

fn split_z3_statuses<'a>(
    out: &'a str,
    expected: usize,
    step: &str,
) -> Result<Vec<&'a str>, TvError> {
    let st: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if st.len() != expected {
        return Err(TvError::Z3Protocol(format!(
            "certify_partition_lemmas {step} expected {expected} statuses, got {} (`{}`)",
            st.len(),
            out.trim()
        )));
    }
    Ok(st)
}

/// Discovers and Z3-certifies pure-BV cell lemmas (`(= sym val)` and `(distinct inp 0)`)
/// in `QF_BV`. Returns `None` for any cell proved `unsat` by `bv_base /\ P_k` alone,
/// or `Some(lemmas)` preserving exact equisatisfiability for both UNSAT and SAT.
pub(super) fn certify_partition_lemmas_with_deadline(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    cells: &[String],
    timeout_ms: u32,
    deadline: Instant,
) -> Result<Vec<Option<Vec<String>>>, TvError> {
    if timeout_ms == 0 {
        return Err(TvError::InvalidIr(
            "certify_partition_lemmas fail-closed: timeout_ms must be > 0".to_owned(),
        ));
    }
    let mut results: Vec<Option<Vec<String>>> = vec![Some(Vec::new()); cells.len()];
    let ctx = extract_pure_bv_context(builder, timeout_ms);
    let active: Vec<usize> = cells
        .iter()
        .enumerate()
        .filter(|(_, c)| !expr_refs_any(c, &ctx.depends_on_arr))
        .map(|(i, _)| i)
        .collect();
    if active.is_empty() {
        return Ok(results);
    }

    let z3_bin = resolve_z3_bin(z3_path)?;
    let check_budget = |dl: Instant| -> Result<(), TvError> {
        if timeout_ms > 1 && rem_deadline_ms(dl) <= 5 {
            return Err(TvError::Z3Protocol(
                "certify_partition_lemmas timeout: `unknown`".to_owned(),
            ));
        }
        Ok(())
    };
    check_budget(deadline)?;

    // Step 1a: check pure-BV feasibility of each cell in one batched Z3 run.
    let mut q1a = ctx.script_header.clone();
    for &idx in &active {
        q1a.push_str(&format!(
            "(push)\n(assert {})\n(check-sat)\n(pop)\n",
            cells[idx]
        ));
    }
    let out1a = invoke_z3_with(&z3_bin, &q1a)?;
    let st1a = split_z3_statuses(&out1a, active.len(), "step 1a")?;

    let mut sat_indices = Vec::new();
    for (&cell_idx, &status) in active.iter().zip(st1a.iter()) {
        match status {
            "unsat" => results[cell_idx] = None,
            "sat" => sat_indices.push(cell_idx),
            other => {
                return Err(TvError::Z3Protocol(format!(
                    "certify_partition_lemmas fail-closed on cell {cell_idx}: `{other}`"
                )));
            }
        }
    }
    if sat_indices.is_empty() || ctx.candidates.is_empty() {
        return Ok(results);
    }
    check_budget(deadline)?;

    // Step 1b: extract one concrete model per feasible cell in one batched Z3 run.
    let cand_names: Vec<&str> = ctx.candidates.iter().map(|c| c.name.as_str()).collect();
    let get_val_list = cand_names.join(" ");
    let mut q1b = ctx.script_header.clone();
    for &idx in &sat_indices {
        q1b.push_str(&format!(
            "(push)\n(assert {})\n(check-sat)\n(get-value ({get_val_list}))\n(pop)\n",
            cells[idx]
        ));
    }
    let out1b = invoke_z3_with(&z3_bin, &q1b)?;
    let sexprs = parse_all_sexprs_prefix(&out1b);
    let mut models: Vec<HashMap<String, String>> = Vec::with_capacity(sat_indices.len());
    let mut pos = 0usize;
    while pos + 1 < sexprs.len() {
        if sexprs[pos].is_atom("sat")
            && let SExpr::List(pairs) = &sexprs[pos + 1]
        {
            let mut map = HashMap::new();
            for pair in pairs {
                if let SExpr::List(kv) = pair
                    && kv.len() == 2
                    && let Some(k) = kv[0].as_atom()
                {
                    map.insert(k.to_owned(), format_sexpr(&kv[1]));
                }
            }
            models.push(map);
            pos += 2;
        } else {
            pos += 1;
        }
    }
    if models.len() != sat_indices.len() {
        return Err(TvError::Z3Protocol(format!(
            "certify_partition_lemmas step 1b expected {} models, got {} (`{}`)",
            sat_indices.len(),
            models.len(),
            out1b.trim()
        )));
    }
    check_budget(deadline)?;

    // Step 2: certify each candidate lemma by proving its negation is `unsat` in one batch.
    let mut q2 = ctx.script_header;
    let mut probes: Vec<(usize, String)> = Vec::new();
    for (&cell_idx, model) in sat_indices.iter().zip(models.iter()) {
        q2.push_str(&format!("(push)\n(assert {})\n", cells[cell_idx]));
        for cand in &ctx.candidates {
            let Some(val) = model.get(&cand.name) else {
                continue;
            };
            let eq_lemma = bveq(&cand.name, val);
            let neg_eq = bvne(&cand.name, val);
            q2.push_str(&format!("(push)\n(assert {neg_eq})\n(check-sat)\n(pop)\n"));
            probes.push((cell_idx, eq_lemma));

            if cand.is_input && !is_zero_bv_lit(val) {
                let zero = bv_u64(0, cand.width);
                let ne_lemma = bvne(&cand.name, &zero);
                let eq_zero = bveq(&cand.name, &zero);
                q2.push_str(&format!("(push)\n(assert {eq_zero})\n(check-sat)\n(pop)\n"));
                probes.push((cell_idx, ne_lemma));
            }
        }
        q2.push_str("(pop)\n");
    }
    if probes.is_empty() {
        return Ok(results);
    }

    let out2 = invoke_z3_with(&z3_bin, &q2)?;
    let st2 = split_z3_statuses(&out2, probes.len(), "step 2")?;
    for ((cell_idx, lemma), status) in probes.into_iter().zip(st2.into_iter()) {
        match status {
            "unsat" => {
                if let Some(vec) = &mut results[cell_idx] {
                    vec.push(lemma);
                }
            }
            "sat" => {}
            other => {
                return Err(TvError::Z3Protocol(format!(
                    "certify_partition_lemmas fail-closed on probe for cell {cell_idx}: `{other}`"
                )));
            }
        }
    }
    Ok(results)
}

#[cfg(test)]
pub(super) fn certify_partition_lemmas(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    cells: &[String],
    timeout_ms: u32,
) -> Result<Vec<Option<Vec<String>>>, TvError> {
    let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
    certify_partition_lemmas_with_deadline(builder, z3_path, cells, timeout_ms, deadline)
}
