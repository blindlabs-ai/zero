//! Conservative Z3 branch-feasibility pruner and self-certifying partition
//! solver for bounded symbolic loops.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::ir::{Function, Op};

use crate::tv::rvsdg_bv::{EncodedFunctionBv, StoreSlots, return_values_equal};
use crate::tv::sexpr::{
    SExpr, format_sexpr, is_zero_bv_lit, parse_all_sexprs_prefix, tokenize_smt2,
};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, arr_select, bv_u64, bveq, bvne, invoke_z3_with,
    resolve_z3_bin, smt_and, smt_not, smt_or,
};

const PROBE_TIMEOUT_MS: u32 = 150;
const TOTAL_BUDGET_MS: u64 = 2_000;
const PARTITION_FAST_PROBE_MS: u32 = 450;
const LEMMA_PROBE_TIMEOUT_MS: u32 = 500;
const MAX_CANDIDATE_ITES: usize = 32;
const MAX_CANDIDATE_INPUTS: usize = 16;

struct IncrementalDecl {
    line: String,
    is_array: bool,
}

struct IncrementalNonDef {
    assert_idx: usize,
    line: String,
    refs: Vec<usize>,
}

/// Prunes provably unreachable symbolic branch arms and back-edges using
/// bounded-budget Z3 probes over incremental COI slices of `SmtBuilder`.
pub(super) struct FeasibilityProber<'a> {
    z3_path: Option<&'a Path>,
    has_ir_bounds: bool,
    budget_ms: u64,
    spent_ms: u64,
    disabled_targets: BTreeSet<usize>,
    seen_decls: usize,
    seen_asserts: usize,
    decls: Vec<IncrementalDecl>,
    decl_map: HashMap<String, usize>,
    eq_counts: Vec<usize>,
    defs: Vec<Option<(usize, String, Vec<usize>)>>,
    non_defs: Vec<IncrementalNonDef>,
    session: Option<Z3Session>,
}

impl<'a> FeasibilityProber<'a> {
    pub(super) fn with_budget(
        z3_path: Option<&'a Path>,
        has_ir_bounds: bool,
        budget_ms: u64,
    ) -> Self {
        Self {
            z3_path,
            has_ir_bounds,
            budget_ms,
            spent_ms: 0,
            disabled_targets: BTreeSet::new(),
            seen_decls: 0,
            seen_asserts: 0,
            decls: Vec::new(),
            decl_map: HashMap::new(),
            eq_counts: Vec::new(),
            defs: Vec::new(),
            non_defs: Vec::new(),
            session: None,
        }
    }

    pub(super) fn new(z3_path: Option<&'a Path>, has_ir_bounds: bool) -> Self {
        Self::with_budget(z3_path, has_ir_bounds, TOTAL_BUDGET_MS)
    }

    pub(super) fn should_probe(
        &self,
        target: usize,
        pc: usize,
        back_edge_counts: &BTreeMap<usize, usize>,
    ) -> bool {
        self.has_ir_bounds || target <= pc || !back_edge_counts.is_empty()
    }

    fn sync_builder(&mut self, builder: &SmtBuilder) {
        let decls = builder.declarations();
        while self.seen_decls < decls.len() {
            let line = &decls[self.seen_decls];
            self.seen_decls += 1;
            if let Some(rest) = line
                .trim()
                .strip_prefix("(declare-const ")
                .and_then(|r| r.strip_suffix(')'))
                && let Some((name, sort)) = rest.split_once(' ')
            {
                let idx = self.decls.len();
                self.decl_map.insert(name.to_owned(), idx);
                self.decls.push(IncrementalDecl {
                    line: line.clone(),
                    is_array: sort.contains("Array"),
                });
                self.eq_counts.push(0);
                self.defs.push(None);
            }
        }
        let asserts = builder.assertions();
        while self.seen_asserts < asserts.len() {
            let assert_idx = self.seen_asserts;
            let line = &asserts[assert_idx];
            self.seen_asserts += 1;
            let s = line.trim();
            let mut refs = Vec::new();
            for tok in tokenize_smt2(s).unwrap_or_default() {
                if let Some(&idx) = self.decl_map.get(tok) {
                    refs.push(idx);
                }
            }
            refs.sort_unstable();
            refs.dedup();
            if let Some(rest) = s
                .strip_prefix("(assert (= ")
                .and_then(|r| r.strip_suffix("))"))
                && let Some((lhs, rhs)) = rest.split_once(' ')
                && let Some(&lhs_idx) = self.decl_map.get(lhs)
            {
                let mut rhs_refs = Vec::new();
                for tok in tokenize_smt2(rhs).unwrap_or_default() {
                    if let Some(&idx) = self.decl_map.get(tok) {
                        rhs_refs.push(idx);
                    }
                }
                rhs_refs.sort_unstable();
                rhs_refs.dedup();
                self.eq_counts[lhs_idx] += 1;
                if self.eq_counts[lhs_idx] == 1 && !rhs_refs.contains(&lhs_idx) {
                    self.defs[lhs_idx] = Some((assert_idx, line.clone(), rhs_refs));
                    continue;
                }
                if let Some((prev_idx, prev_line, prev_rhs_refs)) = self.defs[lhs_idx].take() {
                    let mut full_refs = prev_rhs_refs;
                    full_refs.push(lhs_idx);
                    full_refs.sort_unstable();
                    full_refs.dedup();
                    self.non_defs.push(IncrementalNonDef {
                        assert_idx: prev_idx,
                        line: prev_line,
                        refs: full_refs,
                    });
                }
            }
            self.non_defs.push(IncrementalNonDef {
                assert_idx,
                line: line.clone(),
                refs,
            });
        }
    }

    fn build_coi_query(&self, cond: &str) -> String {
        let n = self.decls.len();
        let mut needed = vec![false; n];
        let mut work = Vec::new();
        for tok in tokenize_smt2(cond).unwrap_or_default() {
            if let Some(&idx) = self.decl_map.get(tok)
                && !needed[idx]
            {
                needed[idx] = true;
                work.push(idx);
            }
        }
        let mut used_non_defs = vec![false; self.non_defs.len()];
        loop {
            while let Some(idx) = work.pop() {
                if let Some((_, _, deps)) = &self.defs[idx] {
                    for &dep in deps {
                        if !needed[dep] {
                            needed[dep] = true;
                            work.push(dep);
                        }
                    }
                }
            }
            let mut added = false;
            for (ni, nd) in self.non_defs.iter().enumerate() {
                if used_non_defs[ni] {
                    continue;
                }
                if nd.refs.is_empty() || nd.refs.iter().any(|&r| needed[r]) {
                    used_non_defs[ni] = true;
                    added = true;
                    for &r in &nd.refs {
                        if !needed[r] {
                            needed[r] = true;
                            work.push(r);
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }
        let uses_arrays = (0..n).any(|i| needed[i] && self.decls[i].is_array);
        let logic = if uses_arrays { "QF_ABV" } else { "QF_BV" };
        let mut out = format!("(set-logic {logic})\n(set-option :timeout {PROBE_TIMEOUT_MS})\n");
        for i in 0..n {
            if needed[i] {
                out.push_str(&self.decls[i].line);
                out.push('\n');
            }
        }
        let mut ordered_asserts: Vec<(usize, &str)> = Vec::new();
        for i in 0..n {
            if needed[i]
                && let Some((a_idx, line, _)) = &self.defs[i]
            {
                ordered_asserts.push((*a_idx, line.as_str()));
            }
        }
        for (ni, nd) in self.non_defs.iter().enumerate() {
            if used_non_defs[ni] {
                ordered_asserts.push((nd.assert_idx, nd.line.as_str()));
            }
        }
        ordered_asserts.sort_unstable_by_key(|(idx, _)| *idx);
        for (_, line) in ordered_asserts {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str(&format!("(assert {cond})\n(check-sat)\n"));
        out
    }

    /// Returns `false` ONLY when Z3 proves `unsat` within the probe budget;
    /// conservatively returns `true` on `sat`, `unknown`, timeout, or error.
    pub(super) fn is_feasible(&mut self, builder: &SmtBuilder, cond: &str, target: usize) -> bool {
        if cond == "false" {
            return false;
        }
        if cond == "true"
            || self.spent_ms >= self.budget_ms
            || self.disabled_targets.contains(&target)
        {
            return true;
        }
        self.sync_builder(builder);
        let query = self.build_coi_query(cond);
        let t0 = Instant::now();
        if self.session.is_none() {
            let Ok(z3_bin) = resolve_z3_bin(self.z3_path) else {
                return true;
            };
            let Ok(sess) = Z3Session::spawn(&z3_bin) else {
                return true;
            };
            self.session = Some(sess);
        }
        let res = self.session.as_mut().and_then(|s| s.run_query(&query).ok());
        let elapsed = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.spent_ms = self.spent_ms.saturating_add(elapsed);

        match res.as_deref().and_then(|s| s.lines().next()).map(str::trim) {
            Some("unsat") => false,
            Some("sat") => true,
            _ => {
                self.disabled_targets.insert(target);
                self.session = None;
                true
            }
        }
    }
}

fn rem_deadline_ms(deadline: Instant) -> u32 {
    u32::try_from(
        deadline
            .saturating_duration_since(Instant::now())
            .as_millis(),
    )
    .unwrap_or(u32::MAX)
}

/// Checks `slices` against `builder`, decomposing via `partition` only after
/// Slice 0 (`(not (or P_0 ... P_m))`) proves `unsat` in Z3. Falls back to the
/// monolithic `slices` query if Slice 0 is `sat` or `unknown`. When a cell
/// hits the fast probe budget, derives Z3-certified pure-BV lemmas (`(= sym K)`
/// and `(distinct inp 0)`) per remaining cell before re-solving with `effective_ms`.
pub(crate) fn check_sat_with_partition(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    effective_ms: u32,
    slices: &[String],
    partition: &[String],
) -> Result<TvVerdict, TvError> {
    if partition.len() <= 1 || slices.is_empty() {
        return builder.check_sat_slices_with_z3(z3_path, effective_ms, slices);
    }

    let deadline = Instant::now() + Duration::from_millis(u64::from(effective_ms));

    // Slice 0: self-certifying exhaustiveness proof over input domains and IR bounds.
    let exhaust_guard = smt_not(&smt_or(partition));
    let exhaust_verdict = builder.check_sat_slices_with_z3(
        z3_path,
        rem_deadline_ms(deadline).min(4_000).max(1),
        std::slice::from_ref(&exhaust_guard),
    )?;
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
        let cut_ms = if rem > 4_000 { rem.min(3_500) } else { rem };
        let cut_verdict = super::cutpoint::solve_partition_with_cutpoints(
            builder, z3_path, cut_ms, partition, &goal,
        )?;
        if !matches!(cut_verdict, TvVerdict::Unknown(_)) || rem_deadline_ms(deadline) <= 5 {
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
                    Err(TvError::Z3Protocol(msg)) if msg.contains("`unknown`") => {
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
fn certify_partition_lemmas_with_deadline(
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
fn certify_partition_lemmas(
    builder: &SmtBuilder,
    z3_path: Option<&Path>,
    cells: &[String],
    timeout_ms: u32,
) -> Result<Vec<Option<Vec<String>>>, TvError> {
    let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
    certify_partition_lemmas_with_deadline(builder, z3_path, cells, timeout_ms, deadline)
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
fn build_refined_partition_slices(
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

pub(super) fn solve_tv_with_partition(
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
    let verdict = check_sat_with_partition(builder, z3_path, effective_ms, &slices, ir_partition)?;
    let z3_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    Ok((verdict, z3_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{CmpKind, ElemTy, RegionKind, ValueDomain};

    use crate::tv::rvsdg_bv::{allocate_shared_inputs, encode_function_bv_bounded_with_partition};
    use crate::tv::smt2::bveq;

    fn build_bounded_gamma_theta_fn() -> Function {
        let mut f = Function::new("bounded_sum");
        let root = f.root_region;
        let n = f.add_param("n", ElemTy::U64, ValueDomain::top());
        let c0 = f.push_node(root, ElemTy::I64, Op::ConstInt(0));
        let c0u = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
        let enter = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, n, c0u));

        let br_skip = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let skip_acc = f.add_region_arg(br_skip, ElemTy::I64, None);
        let _skip_n = f.add_region_arg(br_skip, ElemTy::U64, None);
        f.set_results(br_skip, vec![skip_acc]);

        let br_loop = f.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let lp_acc0 = f.add_region_arg(br_loop, ElemTy::I64, None);
        let lp_n = f.add_region_arg(br_loop, ElemTy::U64, None);
        let tb = f.new_region(br_loop, RegionKind::ThetaBody { theta_node: 0 });
        let tb_i = f.add_region_arg(tb, ElemTy::U64, None);
        let tb_acc = f.add_region_arg(tb, ElemTy::I64, None);
        let tb_n = f.add_region_arg(tb, ElemTy::U64, None);
        let c1u = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
        let c7i = f.push_node(tb, ElemTy::I64, Op::ConstInt(7));
        let next_i = f.push_node(tb, ElemTy::U64, Op::Add(tb_i, c1u));
        let next_acc = f.push_node(tb, ElemTy::I64, Op::Add(tb_acc, c7i));
        let cont = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, tb_n));
        f.set_results(tb, vec![cont, next_i, next_acc, tb_n]);

        let c0_lp = f.push_node(br_loop, ElemTy::U64, Op::ConstInt(0));
        let theta = f.push_node(
            br_loop,
            ElemTy::U64,
            Op::Theta {
                inputs: vec![c0_lp, lp_acc0, lp_n],
                body: tb,
                output_tys: vec![ElemTy::U64, ElemTy::I64, ElemTy::U64],
            },
        );
        f.regions[tb].kind = RegionKind::ThetaBody { theta_node: theta };
        let res_acc = f.push_node(
            br_loop,
            ElemTy::I64,
            Op::Project {
                owner: theta,
                index: 1,
            },
        );
        f.set_results(br_loop, vec![res_acc]);

        let gamma = f.push_node(
            root,
            ElemTy::I64,
            Op::Gamma {
                pred: enter,
                inputs: vec![c0, n],
                branches: vec![br_skip, br_loop],
                output_tys: vec![ElemTy::I64],
            },
        );
        f.regions[br_skip].kind = RegionKind::GammaBranch {
            gamma_node: gamma,
            branch_idx: 0,
        };
        f.regions[br_loop].kind = RegionKind::GammaBranch {
            gamma_node: gamma,
            branch_idx: 1,
        };
        let out = f.push_node(
            root,
            ElemTy::I64,
            Op::Project {
                owner: gamma,
                index: 0,
            },
        );
        f.return_tys = vec![ElemTy::I64];
        f.set_results(root, vec![out]);
        f
    }

    #[test]
    fn incomplete_partition_is_rejected_by_slice0_and_fails_closed() {
        let func = build_bounded_gamma_theta_fn();
        let mut builder = SmtBuilder::new();
        let inputs = allocate_shared_inputs(&mut builder, &func).expect("inputs");
        let (ir_out, _, bounds, partition) =
            encode_function_bv_bounded_with_partition(&mut builder, &func, "ir", &inputs, 4)
                .expect("encode partition");
        for b in bounds {
            builder.assert(&b);
        }
        // Expect 1 Gamma-skip cell (n == 0) + 4 Theta exit cells (n in 1..=4) = 5 cells.
        assert_eq!(partition.len(), 5);

        // Complete partition passes Slice 0 exhaustiveness proof (unsat).
        let complete_guard = smt_not(&smt_or(&partition));
        let complete_verdict = builder
            .check_sat_slices_with_z3(None, 4_000, std::slice::from_ref(&complete_guard))
            .expect("complete slice 0");
        assert_eq!(complete_verdict, TvVerdict::ProvenEquivalent);

        // Dropping step 4 creates an incomplete partition; Slice 0 MUST catch it (SAT).
        let incomplete = partition[..4].to_vec();
        let incomplete_guard = smt_not(&smt_or(&incomplete));
        let incomplete_verdict = builder
            .check_sat_slices_with_z3(None, 4_000, std::slice::from_ref(&incomplete_guard))
            .expect("incomplete slice 0");
        assert_ne!(incomplete_verdict, TvVerdict::ProvenEquivalent);
        assert!(matches!(incomplete_verdict, TvVerdict::Counterexample(_)));

        // Fail-closed check: a failure predicate active ONLY on the missing cell (n == 4 -> ret == 28)
        // must NOT be falsely reported UNSAT when using the incomplete partition.
        let bug_on_step4 = bveq(&ir_out.returns[0], &bv_u64(28, 64));
        let fail_closed = check_sat_with_partition(
            &builder,
            None,
            4_000,
            std::slice::from_ref(&bug_on_step4),
            &incomplete,
        )
        .expect("fail-closed fallback");
        assert_ne!(fail_closed, TvVerdict::ProvenEquivalent);
        assert!(matches!(fail_closed, TvVerdict::Counterexample(_)));

        // Sound baseline on a valid invariant (`ret == n * 7`? Here check `ret != 99` under complete partition).
        let no_99 = bveq(&ir_out.returns[0], &bv_u64(99, 64));
        let ok_verdict =
            check_sat_with_partition(&builder, None, 4_000, &[no_99], &partition).expect("unsat");
        assert_eq!(ok_verdict, TvVerdict::ProvenEquivalent);
    }

    #[test]
    fn forged_or_unproved_lemma_is_rejected_by_self_certifier() {
        use crate::tv::smt2::{bvuge, bvule, smt_ite};

        let mut builder = SmtBuilder::new();
        let n = builder.declare_bv("n", 64);
        let lim_expr = smt_ite(&bvule(&n, &bv_u64(10, 64)), &n, &bv_u64(10, 64));
        let m = builder.define_bv("merge_lim", 64, &lim_expr);

        // Cell 0 (`n >= 5`): `n != 0` IS entailed, whereas `m == 5` is NOT entailed (m can be 5..=10).
        // Cell 1 (`n < 5`): completes the partition so Slice 0 is exhaustive.
        let cell_ge5 = bvuge(&n, &bv_u64(5, 64));
        let cell_lt5 = crate::tv::smt2::bvult(&n, &bv_u64(5, 64));

        let certified = certify_partition_lemmas(
            &builder,
            None,
            &[cell_ge5.clone(), cell_lt5.clone()],
            LEMMA_PROBE_TIMEOUT_MS,
        )
        .expect("certify");
        let lemmas_ge5 = certified[0].as_ref().expect("cell_ge5 is feasible");
        assert!(
            lemmas_ge5.iter().any(|l| l == &bvne(&n, &bv_u64(0, 64))),
            "expected certified non-zero lemma for n under n >= 5, got {lemmas_ge5:?}"
        );
        assert!(
            !lemmas_ge5.iter().any(|l| l == &bveq(&m, &bv_u64(5, 64))),
            "forged/unproved equality m == 5 must NOT be certified under n >= 5"
        );

        // Counterfactual: a forged equality `m == 5` makes `(distinct m 6)` still SAT,
        // whereas under `n == 5` (`m == 5` IS certified), a buggy target `m != 6` MUST stay SAT (`assert_ne!`).
        let cell_eq5 = bveq(&n, &bv_u64(5, 64));
        let certified_eq5 =
            certify_partition_lemmas(&builder, None, &[cell_eq5.clone()], LEMMA_PROBE_TIMEOUT_MS)
                .expect("certify eq5");
        let lemmas_eq5 = certified_eq5[0].as_ref().expect("cell_eq5 is feasible");
        assert!(
            lemmas_eq5.iter().any(|l| l == &bveq(&m, &bv_u64(5, 64))),
            "exact cell n == 5 must certify m == 5, got {lemmas_eq5:?}"
        );

        let buggy_goal = bvne(&m, &bv_u64(6, 64));
        let refined_bug = build_refined_partition_slices(
            &builder,
            None,
            LEMMA_PROBE_TIMEOUT_MS,
            &[cell_ge5, cell_lt5],
            &buggy_goal,
        )
        .expect("refined");
        let bug_verdict = builder
            .check_sat_slices_with_z3(None, 4_000, &refined_bug)
            .expect("z3");
        assert_ne!(bug_verdict, TvVerdict::ProvenEquivalent);
        assert!(matches!(bug_verdict, TvVerdict::Counterexample(_)));
    }

    #[test]
    fn forced_1ms_z3_timeout_in_certify_partition_lemmas_fails_closed() {
        use crate::tv::smt2::{bvadd, bvmul, bvor, bvudiv, bvurem};

        let mut builder = SmtBuilder::new();
        let x = builder.declare_bv("x", 64);
        let y = builder.declare_bv("y", 64);
        let yp1 = bvor(&y, &bv_u64(1, 64));
        let lhs = bvadd(&bvmul(&bvudiv(&x, &yp1), &yp1), &bvurem(&x, &yp1));
        let hard_cell = bvne(&lhs, &x);
        let easy_cell = bveq(&x, &bv_u64(7, 64));

        let err_0ms = certify_partition_lemmas(&builder, None, &[easy_cell.clone()], 0);
        assert!(err_0ms.is_err(), "0ms timeout must fail closed");

        let t0 = Instant::now();
        let err_1ms = certify_partition_lemmas(&builder, None, &[hard_cell], 1);
        assert!(
            err_1ms.is_err(),
            "forced 1ms Z3 timeout must fail closed with Err, got {err_1ms:?}"
        );
        assert!(t0.elapsed().as_secs() < 5, "1ms Z3 timeout must not hang");

        let ok_easy = certify_partition_lemmas(&builder, None, &[easy_cell], 4_000);
        assert!(ok_easy.is_ok());
        assert_ne!(err_1ms.is_ok(), ok_easy.is_ok());
    }
}
