//! Fail-closed persistent Z3 worker pool using `(reset)` + `(push 1)`/`(pop 1)`.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::tv::sexpr::{SExpr, format_sexpr, format_sexpr_into, parse_single_sexpr};
use crate::tv::smt2::{TvError, TvVerdict, Z3Session, resolve_z3_bin};
use crate::tv::smt2_fp_mem::upgrade_fp_logic;
use crate::tv::smt2_prune::prune_and_ackermannize;
use crate::tv::smt2_tactics::check_sat_tactic_cmd;
use crate::tv::x86_decode::cutpoint::solve_raw_partition_with_cutpoints_capped;

/// Persistent pool of `z3 -smt2 -in` sessions bounded by `min(cpus, 4)` with
/// a shared monotonic deadline and fail-closed timeout/EOF/parse hygiene.
pub struct Z3Pool {
    z3_bin: String,
    timeout_ms: u32,
    deadline: Mutex<Instant>,
    max_sessions: usize,
    sessions: Mutex<Vec<Z3Session>>,
}

impl Z3Pool {
    /// Creates a Z3 worker pool capped at `min(available_parallelism, 4)`,
    /// respecting `CARGO_BUILD_JOBS` (`min(jobs, 4)`) and bounded further by
    /// `ZERO_Z3_WORKERS`.
    pub fn new(z3_path: Option<&Path>, timeout_ms: u32) -> Result<Self, TvError> {
        let z3_bin = resolve_z3_bin(z3_path)?;
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(4)
            .max(1);
        let cargo_cap = std::env::var("CARGO_BUILD_JOBS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map(|n| n.min(4));
        let base_cap = cargo_cap.map_or(avail, |n| n.min(avail)).max(1);
        let env_cap = std::env::var("ZERO_Z3_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        let max_sessions = env_cap.map_or(base_cap, |n| n.min(base_cap)).max(1);
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        Ok(Self {
            z3_bin,
            timeout_ms,
            deadline: Mutex::new(deadline),
            max_sessions,
            sessions: Mutex::new(Vec::new()),
        })
    }

    /// Configured maximum number of concurrent Z3 worker sessions.
    #[must_use]
    pub fn max_sessions(&self) -> usize {
        self.max_sessions
    }

    /// Configured timeout in milliseconds.
    #[must_use]
    pub fn timeout_ms(&self) -> u32 {
        self.timeout_ms
    }

    /// Current shared monotonic deadline.
    #[must_use]
    pub fn deadline(&self) -> Instant {
        *self.deadline.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Refreshes the shared monotonic deadline to `Instant::now() + timeout_ms`.
    pub fn refresh_deadline(&self) {
        let mut guard = self.deadline.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Instant::now() + Duration::from_millis(u64::from(self.timeout_ms));
    }

    /// Pre-spawns one session and refreshes the deadline.
    pub fn warm_and_refresh(&self) -> Result<(), TvError> {
        if self.timeout_ms <= 1 {
            return Ok(());
        }
        let sess = self.checkout()?;
        self.checkin(sess);
        self.refresh_deadline();
        Ok(())
    }

    /// Remaining milliseconds before the shared monotonic deadline expires.
    #[must_use]
    pub fn remaining_ms(&self) -> u32 {
        if self.timeout_ms <= 1 {
            return 0;
        }
        let dl = self.deadline();
        u32::try_from(dl.saturating_duration_since(Instant::now()).as_millis()).unwrap_or(u32::MAX)
    }

    /// Number of idle sessions currently cached in the pool.
    #[must_use]
    pub fn idle_sessions(&self) -> usize {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    fn checkout(&self) -> Result<Z3Session, TvError> {
        if let Some(sess) = self
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
        {
            return Ok(sess);
        }
        Z3Session::spawn(&self.z3_bin)
    }

    fn checkin(&self, mut sess: Z3Session) {
        let mut guard = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < self.max_sessions {
            guard.push(sess);
        } else {
            sess.kill_and_wait();
        }
    }

    /// Evaluates `slices` under a single `base_script` on one pooled `Z3Session`
    /// using `(reset)` once, immediate `(set-option :timeout <rem>)` +
    /// `(set-logic ...)`, and per-slice `(push 1)/(assert ...)/(check-sat)/(pop 1)`.
    pub fn check_slices_push_pop(
        &self,
        base_script: &str,
        slices: &[String],
        simd_bv: bool,
    ) -> Result<TvVerdict, TvError> {
        self.check_slices_push_pop_inner(base_script, slices, simd_bv, None)
    }

    fn check_slices_push_pop_inner(
        &self,
        base_script: &str,
        slices: &[String],
        simd_bv: bool,
        nested_workers: Option<usize>,
    ) -> Result<TvVerdict, TvError> {
        if self.timeout_ms <= 1 || self.remaining_ms() <= 1 {
            return Ok(TvVerdict::Unknown("timeout".to_owned()));
        }
        if slices.is_empty() {
            return Ok(TvVerdict::ProvenEquivalent);
        }

        let prep = PreparedBase::new(base_script);
        let mut ws = WorkerSession::default();
        for slice in slices {
            if let Some(verdict) =
                self.check_one_slice(&mut ws, &prep, slice, slices.len(), simd_bv, nested_workers)?
            {
                if let Some(s) = ws.sess.take() {
                    self.checkin(s);
                }
                return Ok(verdict);
            }
        }

        if let Some(s) = ws.sess {
            self.checkin(s);
        }
        Ok(TvVerdict::ProvenEquivalent)
    }

    fn prepare_session(&self, sess: &mut Z3Session, prep: &PreparedBase) -> Result<bool, TvError> {
        let rem = self.remaining_ms();
        if rem <= 1 {
            return Ok(false);
        }
        let mut preamble = String::with_capacity(prep.body_lines.len() + 96);
        preamble.push_str("(reset)\n");
        let _ = writeln!(preamble, "(set-option :timeout {rem})");
        preamble.push_str(&prep.logic_line);
        preamble.push('\n');
        preamble.push_str(&prep.body_lines);
        if !preamble.ends_with('\n') {
            preamble.push('\n');
        }
        let wall_ms = u64::from(rem).saturating_add(750);
        sess.run_raw_with_wall(&preamble, wall_ms).map(|_| true)
    }

    fn check_one_slice(
        &self,
        ws: &mut WorkerSession,
        prep: &PreparedBase,
        slice: &str,
        num_slices: usize,
        simd_bv: bool,
        nested_workers: Option<usize>,
    ) -> Result<Option<TvVerdict>, TvError> {
        let slice_rem = self.remaining_ms();
        if slice_rem <= 1 {
            ws.kill();
            return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
        }
        let attempt_ms = if prep.is_qf_abv {
            if slice_rem > 2_200 {
                slice_rem.min(2_000)
            } else {
                slice_rem
            }
        } else if prep.uses_fp && slice_rem > 550 {
            if num_slices > 8 {
                slice_rem.min(300)
            } else {
                slice_rem.min(400)
            }
        } else {
            slice_rem
        };
        let slice_wall = u64::from(attempt_ms).saturating_add(750);

        let mut pruned_script: Option<String> = None;
        if self.timeout_ms <= 5_000
            && prep.is_qf_abv
            && prep.tactic_hint.len() > 24_000
            && num_slices > 1
        {
            let single = format!("{}(assert {slice})\n", prep.tactic_hint);
            let pruned = prune_and_ackermannize(&single);
            if pruned.len() * 4 < single.len() * 3 || pruned.contains("(set-logic QF_BV)") {
                pruned_script = Some(pruned);
            }
        }

        let (cmd, needs_pop) = if let Some(pruned) = &pruned_script {
            let check_cmd = check_sat_tactic_cmd(pruned, Some(attempt_ms), simd_bv);
            let mut cmd = String::with_capacity(pruned.len() + check_cmd.len() + 64);
            cmd.push_str("(reset)\n");
            let _ = writeln!(cmd, "(set-option :timeout {attempt_ms})");
            cmd.push_str(pruned);
            if !cmd.ends_with('\n') {
                cmd.push('\n');
            }
            cmd.push_str(&check_cmd);
            ws.prepared = false;
            (cmd, false)
        } else {
            let check_cmd = check_sat_tactic_cmd(&prep.tactic_hint, Some(attempt_ms), simd_bv);
            let mut cmd = String::with_capacity(slice.len() + check_cmd.len() + 64);
            let _ = writeln!(cmd, "(set-option :timeout {attempt_ms})");
            cmd.push_str("(push 1)\n(assert ");
            cmd.push_str(slice);
            cmd.push_str(")\n");
            cmd.push_str(&check_cmd);
            (cmd, true)
        };

        if ws.sess.is_none() {
            ws.sess = Some(self.checkout()?);
            ws.prepared = false;
        }
        if needs_pop && !ws.prepared {
            let sess = ws.sess.as_mut().expect("session checked out");
            match self.prepare_session(sess, prep) {
                Ok(true) => ws.prepared = true,
                Ok(false) => {
                    ws.kill();
                    return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
                }
                Err(err) => {
                    ws.kill();
                    return map_io_failure(err).map(Some);
                }
            }
        }

        let out = match ws
            .sess
            .as_mut()
            .expect("session available")
            .run_raw_with_wall(&cmd, slice_wall)
        {
            Ok(out) => out,
            Err(err) => {
                ws.kill();
                return map_io_failure(err).map(Some);
            }
        };
        let status = out
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        match status {
            "unsat" => {
                if needs_pop {
                    let pop_wall = u64::from(self.remaining_ms()).saturating_add(250);
                    if let Err(err) = ws
                        .sess
                        .as_mut()
                        .expect("session available")
                        .run_raw_with_wall("(pop 1)\n", pop_wall)
                    {
                        ws.kill();
                        return map_io_failure(err).map(Some);
                    }
                }
                Ok(None)
            }
            "sat" => {
                let model_wall = u64::from(self.remaining_ms()).saturating_add(500);
                let model_out = match ws
                    .sess
                    .as_mut()
                    .expect("session available")
                    .run_raw_with_wall("(get-model)\n", model_wall)
                {
                    Ok(m) => m,
                    Err(err) => {
                        ws.kill();
                        return map_io_failure(err).map(Some);
                    }
                };
                let trimmed = model_out.trim().to_owned();
                if trimmed.is_empty() {
                    ws.kill();
                    return Err(TvError::Z3Protocol(
                        "Z3 returned sat without a model".to_owned(),
                    ));
                }
                if needs_pop {
                    let pop_wall = u64::from(self.remaining_ms()).saturating_add(250);
                    if ws
                        .sess
                        .as_mut()
                        .expect("session available")
                        .run_raw_with_wall("(pop 1)\n", pop_wall)
                        .is_err()
                    {
                        ws.kill();
                    }
                }
                Ok(Some(TvVerdict::Counterexample(trimmed)))
            }
            "unknown" => {
                if needs_pop {
                    let rem_after = self.remaining_ms();
                    if rem_after > 1 {
                        let _ = ws
                            .sess
                            .as_mut()
                            .expect("session available")
                            .run_raw_with_wall(
                                "(get-info :reason-unknown)\n",
                                u64::from(rem_after).min(250),
                            );
                    }
                }
                ws.kill();
                if self.remaining_ms() <= 5 {
                    return Ok(Some(TvVerdict::Unknown("timeout".to_owned())));
                }
                match self.solve_unknown_slice_fallback(
                    &prep.tactic_hint,
                    slice,
                    simd_bv,
                    nested_workers,
                )? {
                    TvVerdict::ProvenEquivalent => Ok(None),
                    other => Ok(Some(other)),
                }
            }
            other => {
                ws.kill();
                Err(TvError::Z3Protocol(format!(
                    "unexpected Z3 status `{other}` (full output: `{}`)",
                    out.trim()
                )))
            }
        }
    }

    fn solve_unknown_slice_fallback(
        &self,
        clean_base: &str,
        slice: &str,
        simd_bv: bool,
        nested_workers: Option<usize>,
    ) -> Result<TvVerdict, TvError> {
        let rem = self.remaining_ms();
        if rem <= 5 {
            return Ok(TvVerdict::Unknown("timeout".to_owned()));
        }
        let single = format!("{clean_base}(assert {slice})\n");
        let pruned = prune_and_ackermannize(&single);
        let has_fp = pruned.contains("(_ FloatingPoint") || pruned.contains("(set-logic ALL)");
        if !has_fp {
            let is_arx = pruned.len() > 8_192
                && ["bvshl", "bvlshr", "bvor", "bvxor", "bvadd"]
                    .iter()
                    .all(|o| pruned.contains(o));
            let try_ms = rem.min(if is_arx { 150 } else { 1_500 });
            let mut sess = self.checkout()?;
            let check_cmd = check_sat_tactic_cmd(&pruned, Some(try_ms), simd_bv);
            let mut query = String::with_capacity(pruned.len() + check_cmd.len() + 64);
            query.push_str("(reset)\n");
            let _ = writeln!(query, "(set-option :timeout {try_ms})");
            query.push_str(&pruned);
            if !query.ends_with('\n') {
                query.push('\n');
            }
            query.push_str(&check_cmd);

            let wall = u64::from(try_ms).saturating_add(750);
            if let Ok(out) = sess.run_raw_with_wall(&query, wall) {
                let status = out
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .unwrap_or("");
                if status == "unsat" {
                    self.checkin(sess);
                    return Ok(TvVerdict::ProvenEquivalent);
                }
                if status == "sat" {
                    let model = sess
                        .run_raw_with_wall(
                            "(get-model)\n",
                            u64::from(self.remaining_ms()).saturating_add(500),
                        )
                        .unwrap_or_default();
                    let trimmed = model.trim().to_owned();
                    if trimmed.is_empty() {
                        sess.kill_and_wait();
                        return Err(TvError::Z3Protocol(
                            "Z3 returned sat without a model".to_owned(),
                        ));
                    }
                    self.checkin(sess);
                    return Ok(TvVerdict::Counterexample(trimmed));
                }
            }
            sess.kill_and_wait();
        }

        let rem2 = self.remaining_ms();
        if rem2 <= 5 {
            return Ok(TvVerdict::Unknown("timeout".to_owned()));
        }
        let (guard, goal) = split_guard_and_goal(slice);
        let partition = [guard];
        if let Some(verdict) = solve_raw_partition_with_cutpoints_capped(
            clean_base,
            Some(Path::new(&self.z3_bin)),
            rem2,
            &partition,
            &goal,
            nested_workers,
        )? {
            return Ok(verdict);
        }
        Ok(TvVerdict::Unknown("unknown".to_owned()))
    }

    /// Evaluates independent predicate slices in parallel across up to `max_sessions`
    /// pooled workers sharing the monotonic deadline, halting on the first non-UNSAT.
    pub fn check_slices_parallel(
        &self,
        base_script: &str,
        slices: &[String],
        simd_bv: bool,
    ) -> Result<TvVerdict, TvError> {
        if self.timeout_ms <= 1 || self.remaining_ms() <= 1 {
            return Ok(TvVerdict::Unknown("timeout".to_owned()));
        }
        if slices.len() <= 1 {
            return self.check_slices_push_pop(base_script, slices, simd_bv);
        }
        let workers = self.max_sessions.min(slices.len());
        if workers <= 1 {
            return self.check_slices_push_pop_inner(base_script, slices, simd_bv, Some(1));
        }
        let prep = PreparedBase::new(base_script);
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let prep_ref = &prep;
        let next_ref = &next;
        let stop_ref = &stop;
        let results: Vec<Result<Option<(usize, TvVerdict)>, TvError>> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(move || -> Result<Option<(usize, TvVerdict)>, TvError> {
                            let mut ws = WorkerSession::default();
                            let mut hit: Option<(usize, TvVerdict)> = None;
                            while !stop_ref.load(Ordering::Relaxed) {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= slices.len() {
                                    break;
                                }
                                if let Some(verdict) = self.check_one_slice(
                                    &mut ws,
                                    prep_ref,
                                    &slices[idx],
                                    slices.len(),
                                    simd_bv,
                                    Some(1),
                                )? {
                                    stop_ref.store(true, Ordering::Relaxed);
                                    hit = Some((idx, verdict));
                                    break;
                                }
                            }
                            if let Some(s) = ws.sess {
                                self.checkin(s);
                            }
                            Ok(hit)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(TvError::Z3Protocol("Z3Pool worker panicked".to_owned()))
                        })
                    })
                    .collect()
            });

        let mut first_cex: Option<(usize, String)> = None;
        let mut first_unk: Option<(usize, String)> = None;
        for res in results {
            if let Some((idx, verdict)) = res? {
                match verdict {
                    TvVerdict::ProvenEquivalent => {}
                    TvVerdict::Counterexample(m) => {
                        if first_cex.as_ref().is_none_or(|(b, _)| idx < *b) {
                            first_cex = Some((idx, m));
                        }
                    }
                    TvVerdict::Unknown(u) => {
                        if first_unk.as_ref().is_none_or(|(b, _)| idx < *b) {
                            first_unk = Some((idx, u));
                        }
                    }
                }
            }
        }
        if let Some((_, m)) = first_cex {
            return Ok(TvVerdict::Counterexample(m));
        }
        if let Some((_, u)) = first_unk {
            return Ok(TvVerdict::Unknown(u));
        }
        Ok(TvVerdict::ProvenEquivalent)
    }
}

#[derive(Default)]
struct WorkerSession {
    sess: Option<Z3Session>,
    prepared: bool,
}

impl WorkerSession {
    fn kill(&mut self) {
        if let Some(mut s) = self.sess.take() {
            s.kill_and_wait();
        }
        self.prepared = false;
    }
}

struct PreparedBase {
    logic_line: String,
    body_lines: String,
    tactic_hint: String,
    is_qf_abv: bool,
    uses_fp: bool,
}

impl PreparedBase {
    fn new(base_script: &str) -> Self {
        let (logic_line, body_lines) = split_logic_and_body(base_script);
        let tactic_hint = format!("{logic_line}\n{body_lines}");
        let is_qf_abv = logic_line == "(set-logic QF_ABV)";
        let uses_fp = logic_line != "(set-logic QF_BV)" && !is_qf_abv;
        Self {
            logic_line,
            body_lines,
            tactic_hint,
            is_qf_abv,
            uses_fp,
        }
    }
}

fn split_guard_and_goal(slice: &str) -> (String, String) {
    if let Some(SExpr::List(items)) = parse_single_sexpr(slice)
        && items.len() >= 3
        && items[0].is_atom("and")
    {
        let guard_items = &items[1..items.len() - 1];
        let guard = if guard_items.len() == 1 {
            format_sexpr(&guard_items[0])
        } else {
            let mut g = "(and".to_owned();
            for item in guard_items {
                g.push(' ');
                format_sexpr_into(item, &mut g);
            }
            g.push(')');
            g
        };
        let goal = format_sexpr(&items[items.len() - 1]);
        return (guard, goal);
    }
    ("true".to_owned(), slice.to_owned())
}

fn split_logic_and_body(base_script: &str) -> (String, String) {
    let upgraded = upgrade_fp_logic(base_script);
    let mut logic: Option<String> = None;
    let mut body = String::with_capacity(upgraded.len());
    for line in upgraded.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("(set-logic ") {
            if logic.is_none() {
                logic = Some(trimmed.to_owned());
            }
            continue;
        }
        if trimmed.starts_with("(set-option :timeout ") || trimmed == "(reset)" {
            continue;
        }
        body.push_str(line);
        body.push('\n');
    }
    let logic_line = logic.unwrap_or_else(|| {
        if upgraded.contains("(_ FloatingPoint") || upgraded.contains("(fp.") {
            if upgraded.contains("Array") || upgraded.contains("(select ") {
                "(set-logic ALL)".to_owned()
            } else {
                "(set-logic QF_BVFP)".to_owned()
            }
        } else if upgraded.contains("Array") || upgraded.contains("(select ") {
            "(set-logic QF_ABV)".to_owned()
        } else {
            "(set-logic QF_BV)".to_owned()
        }
    });
    (logic_line, body)
}

fn map_io_failure(err: TvError) -> Result<TvVerdict, TvError> {
    match &err {
        TvError::Z3Protocol(msg)
            if msg.contains("timed out")
                || msg.contains("exited unexpectedly")
                || msg.contains("stdout read")
                || msg.contains("write")
                || msg.contains("closed") =>
        {
            Ok(TvVerdict::Unknown("timeout".to_owned()))
        }
        _ => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z3_pool_push_pop_reuses_worker_and_fails_closed_on_1ms() {
        let pool = Z3Pool::new(None, 5_000).expect("pool");
        let base = "(declare-const x (_ BitVec 64))\n";
        let unsat = pool
            .check_slices_push_pop(base, &["(not (= x x))".to_owned()], false)
            .expect("unsat");
        assert_eq!(unsat, TvVerdict::ProvenEquivalent);
        assert_eq!(pool.idle_sessions(), 1);

        let sat = pool
            .check_slices_push_pop(base, &["(= x (_ bv42 64))".to_owned()], false)
            .expect("sat");
        assert!(matches!(sat, TvVerdict::Counterexample(_)));
        assert_eq!(pool.idle_sessions(), 1);

        let tiny = Z3Pool::new(None, 1).expect("1ms pool");
        let unk = tiny
            .check_slices_push_pop(base, &["(= x (_ bv1 64))".to_owned()], false)
            .expect("timeout");
        assert_eq!(unk, TvVerdict::Unknown("timeout".to_owned()));
        assert_eq!(tiny.idle_sessions(), 0);
    }
}
