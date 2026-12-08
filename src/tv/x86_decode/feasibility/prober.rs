use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::time::Instant;

use crate::tv::sexpr::tokenize_smt2;
use crate::tv::smt2::{SmtBuilder, Z3Session, resolve_z3_bin};

const PROBE_TIMEOUT_MS: u32 = 150;
const TOTAL_BUDGET_MS: u64 = 2_000;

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
pub(in crate::tv::x86_decode) struct FeasibilityProber<'a> {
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
    pub(in crate::tv::x86_decode) fn with_budget(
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

    pub(in crate::tv::x86_decode) fn new(z3_path: Option<&'a Path>, has_ir_bounds: bool) -> Self {
        Self::with_budget(z3_path, has_ir_bounds, TOTAL_BUDGET_MS)
    }

    pub(in crate::tv::x86_decode) fn should_probe(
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
    pub(in crate::tv::x86_decode) fn is_feasible(
        &mut self,
        builder: &SmtBuilder,
        cond: &str,
        target: usize,
    ) -> bool {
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
