//! SMT-LIB2 `QF_BV` (and `QF_ABV` when symbolic buffer memory is present)
//! expression builder and deterministic Z3 subprocess oracle.

use std::fmt;
use std::path::Path;
use std::time::Instant;

use crate::ir::{CmpKind, ElemTy, ValueDomain};

use crate::tv::sexpr::is_zero_bv_lit;
use crate::tv::smt2_bv_norm::PopcntCseState;
use crate::tv::smt2_fp_mem::fp_cse::FpCseState;
use crate::tv::smt2_fp_mem::{Z3SessionIo, invoke_z3_io};
use crate::tv::smt2_tactics::{DefinePlan, SmtNormalizer, check_sat_tactic_cmd};

/// Default Z3 executable name resolved on `PATH` (overridable via `ZERO_TV_Z3`).
pub const DEFAULT_Z3_PATH: &str = "z3";

/// Default per-query Z3 solver timeout in milliseconds.
pub const DEFAULT_Z3_TIMEOUT_MS: u32 = 5_000;

/// Result of a Z3 bitvector translation validation query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TvVerdict {
    /// Solver returned `unsat`: source and target are bit-for-bit equivalent
    /// across all inputs satisfying the preconditions.
    ProvenEquivalent,
    /// Solver returned `sat`: concrete counterexample model witnessing divergence.
    Counterexample(String),
    /// Solver returned `unknown` or hit timeout without a proof or model.
    Unknown(String),
}

/// Errors produced while constructing or solving translation-validation queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TvError {
    Z3Unavailable(String),
    Z3Protocol(String),
    UnsupportedIr(String),
    InvalidIr(String),
    LoweringStructure(String),
}

impl fmt::Display for TvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Z3Unavailable(msg) => write!(f, "Z3 solver unavailable: {msg}"),
            Self::Z3Protocol(msg) => write!(f, "Z3 protocol error: {msg}"),
            Self::UnsupportedIr(msg) => write!(f, "unsupported IR construct: {msg}"),
            Self::InvalidIr(msg) => write!(f, "invalid RVSDG IR: {msg}"),
            Self::LoweringStructure(msg) => write!(f, "lowering structure mismatch: {msg}"),
        }
    }
}

impl std::error::Error for TvError {}

/// Incremental SMT-LIB2 script builder for quantifier-free bitvector queries.
#[derive(Clone, Debug)]
pub struct SmtBuilder {
    pub(crate) declarations: Vec<String>,
    assertions: Vec<String>,
    uses_arrays: bool,
    uses_fp: bool,
    pub(crate) simd_bv_tactic: bool,
    next_id: usize,
    tactics: SmtNormalizer,
    pub(crate) fp: FpCseState,
    pub(crate) popcnt_norm: PopcntCseState,
}

impl Default for SmtBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SmtBuilder {
    /// Creates an empty `QF_BV` SMT-LIB2 script builder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            declarations: Vec::new(),
            assertions: Vec::new(),
            uses_arrays: false,
            uses_fp: false,
            simd_bv_tactic: false,
            next_id: 0,
            tactics: SmtNormalizer::new(),
            fp: Default::default(),
            popcnt_norm: Default::default(),
        }
    }

    /// Opts this query into the SIMD-oriented `QF_BV` Z3 tactic (`:flat false` + `:mul2concat true`).
    pub fn enable_simd_bv_tactic(&mut self) {
        self.simd_bv_tactic = true;
        self.tactics.mark_simd_bv_tactic();
    }

    /// Allocates a unique symbol name with the given prefix.
    pub fn fresh_name(&mut self, prefix: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        format!("{prefix}_{id}")
    }

    /// Declares an unconstrained symbolic bitvector constant of width `bits`.
    pub fn declare_bv(&mut self, prefix: &str, bits: u16) -> String {
        let name = self.fresh_name(prefix);
        self.declarations
            .push(format!("(declare-const {name} {})", bv_sort(bits)));
        self.tactics.register_bv_const(&name, bits);
        if self.uses_fp {
            self.fp.on_declare(bits, &name);
        }
        name
    }

    pub(crate) fn emit_binding(&mut self, prefix: &str, sort: &str, canonical: &str) -> String {
        let name = self.fresh_name(prefix);
        self.declarations
            .push(format!("(declare-const {name} {sort})"));
        self.assertions
            .push(format!("(assert (= {name} {canonical}))"));
        name
    }

    fn finish_define(&mut self, prefix: &str, expr: &str, bits: Option<u16>) -> String {
        if bits == Some(64)
            && let Some(pop_sym) = self.popcnt_norm.collapse_zext_popcnt(expr)
        {
            return pop_sym;
        }
        let (sort, plan) = match bits {
            Some(w) => (bv_sort(w), self.tactics.prepare_bv(w, expr)),
            None => (
                "(Array (_ BitVec 64) (_ BitVec 64))".to_owned(),
                self.tactics.prepare_array(expr),
            ),
        };
        match plan {
            DefinePlan::Reuse(existing) => existing,
            DefinePlan::Emit { canonical } => {
                let name = self.emit_binding(prefix, &sort, &canonical);
                match bits {
                    Some(w) => {
                        if self.uses_fp {
                            self.fp.on_define(w, &name, &canonical);
                        }
                        self.popcnt_norm.record_bv_def(w, &name, &canonical);
                        self.tactics.commit_bv(name.clone(), w, canonical);
                    }
                    None => self.tactics.commit_array(name.clone(), canonical),
                }
                name
            }
        }
    }

    /// Defines a named bitvector SSA binding (`declare-const` + `assert (= ...)`)
    /// with exact hash-consed DAG CSE and sound algebraic/array normalization.
    pub fn define_bv(&mut self, prefix: &str, bits: u16, expr: &str) -> String {
        self.finish_define(prefix, expr, Some(bits))
    }

    /// Defines a named boolean SSA binding (`declare-const ... Bool` + `assert (= ...)`).
    pub fn define_bool(&mut self, prefix: &str, expr: &str) -> String {
        let fp_canon = if self.uses_fp {
            self.fp.canon_bool_str(expr)
        } else {
            None
        };
        let eff_expr = fp_canon.as_deref().unwrap_or(expr);
        match self.tactics.prepare_bool(eff_expr) {
            DefinePlan::Reuse(existing) => existing,
            DefinePlan::Emit { canonical } => {
                let name = self.emit_binding(prefix, "Bool", &canonical);
                if self.uses_fp {
                    self.fp.on_bool(&name, &canonical);
                }
                self.tactics.commit_bool(name.clone(), canonical);
                name
            }
        }
    }

    /// Declares an unconstrained symbolic array `(Array (_ BitVec 64) (_ BitVec 64))`.
    pub fn declare_array(&mut self, prefix: &str) -> String {
        self.uses_arrays = true;
        let name = self.fresh_name(prefix);
        self.declarations.push(format!(
            "(declare-const {name} (Array (_ BitVec 64) (_ BitVec 64)))"
        ));
        name
    }

    /// Defines a named symbolic array binding after a functional store update.
    pub fn define_array(&mut self, prefix: &str, expr: &str) -> String {
        self.uses_arrays = true;
        self.finish_define(prefix, expr, None)
    }

    /// Marks the query as requiring array theory (`QF_ABV`).
    pub fn mark_uses_arrays(&mut self) {
        self.uses_arrays = true;
    }

    /// Marks the query as using IEEE-754 FP (`QF_BVFP` / `ALL`).
    pub fn mark_uses_fp(&mut self) {
        self.uses_fp = true;
        self.tactics.mark_uses_fp();
    }

    pub(crate) fn record_fp_sub(&mut self, sym: &str, canonical: &str) {
        self.tactics.record_fp_sub(sym, canonical);
    }

    /// Normalizes a term using the builder's hash-consed alias and concrete-store cache.
    #[must_use]
    pub fn normalize_term(&self, expr: &str, bits: Option<u16>) -> String {
        let norm = self.tactics.normalize_term(expr, bits);
        if (bits == Some(64) || bits.is_none())
            && let Some(pop_sym) = self.popcnt_norm.collapse_zext_popcnt(&norm)
        {
            return pop_sym;
        }
        norm
    }

    pub(crate) fn declarations(&self) -> &[String] {
        &self.declarations
    }

    pub(crate) fn assertions(&self) -> &[String] {
        &self.assertions
    }

    pub(crate) fn simd_bv_tactic(&self) -> bool {
        self.simd_bv_tactic
    }

    /// Appends a boolean assertion to the script.
    pub fn assert(&mut self, pred: &str) {
        if let Some(norm) = self.tactics.normalize_assertion(pred) {
            self.assertions.push(format!("(assert {norm})"));
        }
    }

    /// Asserts that `expr` satisfies the `ValueDomain` interval and congruence
    /// constraints under `ty`-appropriate unsigned (`bvuge`/`bvule`) or signed
    /// (`bvsge`/`bvsle`) 64-bit two's-complement semantics.
    pub fn assert_value_domain(&mut self, expr: &str, ty: ElemTy, dom: ValueDomain) {
        if dom.is_empty() {
            self.assert("false");
            return;
        }
        let i64_min = i128::from(i64::MIN);
        let i64_max = i128::from(i64::MAX);
        let u64_max = i128::from(u64::MAX);
        let is_unsigned = ty.is_unsigned() || (!ty.is_signed() && dom.lo >= 0);

        if dom.lo >= 0 && dom.hi <= i64_max {
            // Non-negative intervals bounded by `i64::MAX` have identical signed
            // and unsigned bitvector semantics; Z3 simplifies `bvsge`/`bvsle`
            // (e.g. `bvsge x 0` for `[0, i64::MAX]`) far faster than `bvule`.
            if dom.lo > i64_min {
                self.assert(&bvsge(expr, &bv_i128(dom.lo, 64)));
            }
            if dom.hi < i64_max {
                self.assert(&bvsle(expr, &bv_i128(dom.hi, 64)));
            }
            self.assert_domain_congruence(expr, dom, is_unsigned);
        } else if is_unsigned {
            if dom.lo > u64_max || dom.hi < 0 {
                self.assert("false");
                return;
            }
            if dom.lo > 0 {
                self.assert(&bvuge(expr, &bv_u128(dom.lo as u128, 64)));
            }
            if dom.hi < u64_max {
                self.assert(&bvule(expr, &bv_u128(dom.hi as u128, 64)));
            }
            self.assert_domain_congruence(expr, dom, true);
        } else if ty.is_signed() || dom.hi <= i64_max {
            if dom.lo > i64_max || dom.hi < i64_min {
                self.assert("false");
                return;
            }
            if dom.lo > i64_min {
                self.assert(&bvsge(expr, &bv_i128(dom.lo, 64)));
            }
            if dom.hi < i64_max {
                self.assert(&bvsle(expr, &bv_i128(dom.hi, 64)));
            }
            self.assert_domain_congruence(expr, dom, false);
        } else {
            self.assert_domain_congruence(expr, dom, false);
        }
    }

    fn assert_domain_congruence(&mut self, expr: &str, dom: ValueDomain, is_unsigned: bool) {
        if dom.modulus <= 1 {
            return;
        }
        let i64_max = i128::from(i64::MAX);
        let u64_max = i128::from(u64::MAX);
        let norm_rem = dom.rem.rem_euclid(dom.modulus);
        if is_unsigned {
            if dom.modulus > u64_max {
                if norm_rem > u64_max {
                    self.assert("false");
                } else {
                    self.assert(&bveq(expr, &bv_u128(norm_rem as u128, 64)));
                }
            } else {
                // Evaluate `x mod modulus == norm_rem` in 65 bits via zero_extend(1, expr).
                let x65 = zero_extend(1, expr);
                let rem65 = bv_u128(norm_rem as u128, 65);
                let mod65 = bv_u128(dom.modulus as u128, 65);
                self.assert(&bveq(&bvurem(&x65, &mod65), &rem65));
            }
        } else if dom.modulus <= i64_max + 1 {
            // Evaluate `(x - rem) % modulus == 0` in 65 bits to avoid signed overflow.
            let x65 = sign_extend(1, expr);
            let rem65 = bv_i128(norm_rem, 65);
            let mod65 = bv_i128(dom.modulus, 65);
            let diff = bvsub(&x65, &rem65);
            let rem = bvsrem(&diff, &mod65);
            self.assert(&bveq(&rem, &bv_u128(0, 65)));
        } else {
            let x128 = sign_extend(64, expr);
            let rem128 = bv_i128(norm_rem, 128);
            let mod128 = bv_i128(dom.modulus, 128);
            let diff = bvsub(&x128, &rem128);
            let rem = bvsrem(&diff, &mod128);
            self.assert(&bveq(&rem, &bv_u128(0, 128)));
        }
    }

    /// Renders the complete SMT-LIB2 query without `(check-sat)`.
    #[must_use]
    pub fn render_body(&self, timeout_ms: u32) -> String {
        let logic = match (self.uses_arrays, self.uses_fp) {
            // Z3 4.15.1 rejects QF_ABVFP.
            (true, true) => "ALL",
            (false, true) => "QF_BVFP",
            (true, false) => "QF_ABV",
            (false, false) => "QF_BV",
        };
        let mut out = String::new();
        out.push_str(&format!("(set-logic {logic})\n"));
        out.push_str(&format!("(set-option :timeout {timeout_ms})\n"));
        for d in &self.declarations {
            out.push_str(d);
            out.push('\n');
        }
        for a in &self.assertions {
            out.push_str(a);
            out.push('\n');
        }
        out
    }

    /// Executes the built query via Z3 using [`DEFAULT_Z3_TIMEOUT_MS`].
    pub fn check_sat(&self) -> Result<TvVerdict, TvError> {
        self.check_sat_with_timeout(DEFAULT_Z3_TIMEOUT_MS)
    }

    /// Executes the built query via Z3 with an explicit millisecond timeout.
    pub fn check_sat_with_timeout(&self, timeout_ms: u32) -> Result<TvVerdict, TvError> {
        let z3_bin = resolve_z3_bin(None)?;
        run_z3_query_with_mode(&z3_bin, &self.render_body(timeout_ms), self.simd_bv_tactic)
    }

    /// Executes the built query via an explicit Z3 executable path (or the default
    /// `ZERO_TV_Z3` / `PATH` resolver when `None`) with an explicit millisecond timeout.
    pub fn check_sat_with_z3(
        &self,
        z3_path: Option<&Path>,
        timeout_ms: u32,
    ) -> Result<TvVerdict, TvError> {
        let z3_bin = resolve_z3_bin(z3_path)?;
        run_z3_query_with_mode(&z3_bin, &self.render_body(timeout_ms), self.simd_bv_tactic)
    }

    /// Checks a disjunction of predicate slices via `(reset)`-delimited
    /// non-incremental `(check-sat)` queries in a single Z3 process. Returns
    /// `ProvenEquivalent` only when every slice is `unsat`, and extracts a
    /// concrete counterexample model if any slice is `sat`.
    pub fn check_sat_slices_with_z3(
        &self,
        z3_path: Option<&Path>,
        timeout_ms: u32,
        slices: &[String],
    ) -> Result<TvVerdict, TvError> {
        self.check_sat_slices_impl(z3_path, None, timeout_ms, slices)
    }

    pub(crate) fn check_sat_slices_monotone(
        &self,
        z3_path: Option<&Path>,
        deadline: Instant,
        slices: &[String],
    ) -> Result<TvVerdict, TvError> {
        self.check_sat_slices_impl(z3_path, Some(deadline), 0, slices)
    }

    fn check_sat_slices_impl(
        &self,
        z3_path: Option<&Path>,
        deadline: Option<Instant>,
        timeout_ms: u32,
        slices: &[String],
    ) -> Result<TvVerdict, TvError> {
        let z3_bin = resolve_z3_bin(z3_path)?;
        let norm_slices: Vec<String> = slices
            .iter()
            .map(|s| self.tactics.normalize_term(s, None))
            .collect();
        let body = self.render_body(timeout_ms);
        match deadline {
            Some(dl) => crate::tv::smt2_fp_mem::run_z3_slices_monotone(
                &z3_bin,
                &body,
                dl,
                &norm_slices,
                self.simd_bv_tactic,
            ),
            None => run_z3_slices_with_mode(&z3_bin, &body, &norm_slices, self.simd_bv_tactic),
        }
    }
}

/// Returns the SMT-LIB2 bitvector sort string `(_ BitVec W)`.
#[must_use]
pub fn bv_sort(bits: u16) -> String {
    format!("(_ BitVec {bits})")
}

/// Formats an unsigned 64-bit integer as an SMT-LIB2 bitvector literal of width `bits`.
#[must_use]
pub fn bv_u64(val: u64, bits: u16) -> String {
    bv_u128(u128::from(val), bits)
}

/// Formats a signed 64-bit integer as a two's-complement SMT-LIB2 literal of width `bits`.
#[must_use]
pub fn bv_i64(val: i64, bits: u16) -> String {
    bv_i128(i128::from(val), bits)
}

/// Formats an unsigned 128-bit integer as an SMT-LIB2 bitvector literal of width `bits`.
#[must_use]
pub fn bv_u128(val: u128, bits: u16) -> String {
    let masked = if bits >= 128 {
        val
    } else if bits == 0 {
        0
    } else {
        val & ((1u128 << u32::from(bits)) - 1)
    };
    match bits {
        8 => format!("#x{:02x}", masked as u8),
        16 => format!("#x{:04x}", masked as u16),
        32 => format!("#x{:08x}", masked as u32),
        64 => format!("#x{:016x}", masked as u64),
        128 => format!("#x{masked:032x}"),
        _ => format!("(_ bv{masked} {bits})"),
    }
}

/// Formats a signed 128-bit integer as a two's-complement SMT-LIB2 literal of width `bits`.
#[must_use]
pub fn bv_i128(val: i128, bits: u16) -> String {
    bv_u128(val as u128, bits)
}

fn is_decimal_width(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_one_bv_lit(s: &str) -> bool {
    if let Some(hex) = s.strip_prefix("#x") {
        return !hex.is_empty()
            && hex[..hex.len() - 1].bytes().all(|b| b == b'0')
            && hex.as_bytes()[hex.len() - 1] == b'1';
    }
    if let Some(bin) = s.strip_prefix("#b") {
        return !bin.is_empty()
            && bin[..bin.len() - 1].bytes().all(|b| b == b'0')
            && bin.as_bytes()[bin.len() - 1] == b'1';
    }
    s.strip_prefix("(_ bv1 ")
        .and_then(|rest| rest.strip_suffix(')'))
        .is_some_and(is_decimal_width)
}

macro_rules! def_smt_bin {
    ($($fn:ident => $op:literal),* $(,)?) => { $(
        #[must_use]
        pub fn $fn(a: &str, b: &str) -> String { format!(concat!("(", $op, " {} {})"), a, b) }
    )* };
}
macro_rules! def_smt_zero_id {
    ($($fn:ident => $op:literal),* $(,)?) => { $(
        #[must_use]
        pub fn $fn(a: &str, b: &str) -> String {
            if is_zero_bv_lit(a) { b.to_owned() } else if is_zero_bv_lit(b) { a.to_owned() } else { format!(concat!("(", $op, " {} {})"), a, b) }
        }
    )* };
}
macro_rules! def_smt_shift {
    ($($fn:ident => $op:literal),* $(,)?) => { $(
        #[must_use]
        pub fn $fn(a: &str, b: &str) -> String {
            if is_zero_bv_lit(b) || is_zero_bv_lit(a) { a.to_owned() } else { format!(concat!("(", $op, " {} {})"), a, b) }
        }
    )* };
}
macro_rules! def_smt_div {
    ($($fn:ident => $op:literal),* $(,)?) => { $(
        #[must_use]
        pub fn $fn(a: &str, b: &str) -> String {
            if is_one_bv_lit(b) { a.to_owned() } else { format!(concat!("(", $op, " {} {})"), a, b) }
        }
    )* };
}
macro_rules! def_smt_ext {
    ($($fn:ident => $op:literal),* $(,)?) => { $(
        #[must_use]
        pub fn $fn(extra_bits: u16, expr: &str) -> String {
            if extra_bits == 0 { expr.to_owned() } else { format!(concat!("((_ ", $op, " {}) {})"), extra_bits, expr) }
        }
    )* };
}

def_smt_zero_id!(bvadd => "bvadd", bvor => "bvor", bvxor => "bvxor");
def_smt_shift!(bvshl => "bvshl", bvlshr => "bvlshr", bvashr => "bvashr");
def_smt_div!(bvudiv => "bvudiv", bvsdiv => "bvsdiv");
def_smt_ext!(zero_extend => "zero_extend", sign_extend => "sign_extend");
def_smt_bin!(
    bvurem => "bvurem", bvsrem => "bvsrem", bveq => "=", bvne => "distinct",
    bvult => "bvult", bvule => "bvule", bvugt => "bvugt", bvuge => "bvuge",
    bvslt => "bvslt", bvsle => "bvsle", bvsgt => "bvsgt", bvsge => "bvsge",
    concat => "concat", arr_select => "select",
);

#[must_use]
pub fn bvsub(a: &str, b: &str) -> String {
    if is_zero_bv_lit(b) {
        a.to_owned()
    } else {
        format!("(bvsub {a} {b})")
    }
}

#[must_use]
pub fn bvmul(a: &str, b: &str) -> String {
    if is_zero_bv_lit(a) || is_one_bv_lit(b) {
        a.to_owned()
    } else if is_zero_bv_lit(b) || is_one_bv_lit(a) {
        b.to_owned()
    } else {
        format!("(bvmul {a} {b})")
    }
}

#[must_use]
pub fn bvand(a: &str, b: &str) -> String {
    if is_zero_bv_lit(a) {
        a.to_owned()
    } else if is_zero_bv_lit(b) {
        b.to_owned()
    } else {
        format!("(bvand {a} {b})")
    }
}

#[must_use]
pub fn bvnot(a: &str) -> String {
    format!("(bvnot {a})")
}
#[must_use]
pub fn bvneg(a: &str) -> String {
    format!("(bvneg {a})")
}
#[must_use]
pub fn extract(hi: u16, lo: u16, expr: &str) -> String {
    format!("((_ extract {hi} {lo}) {expr})")
}
#[must_use]
pub fn arr_store(arr: &str, idx: &str, val: &str) -> String {
    format!("(store {arr} {idx} {val})")
}

#[must_use]
pub fn smt_ite(cond: &str, t_expr: &str, f_expr: &str) -> String {
    if cond == "true" || t_expr == f_expr {
        t_expr.to_owned()
    } else if cond == "false" {
        f_expr.to_owned()
    } else {
        format!("(ite {cond} {t_expr} {f_expr})")
    }
}

fn smt_bool_nary(terms: &[String], op: &str, identity: &str, annihilator: &str) -> String {
    let mut kept: Vec<&str> = Vec::with_capacity(terms.len());
    for term in terms {
        if term == annihilator {
            return annihilator.to_owned();
        }
        if term != identity {
            kept.push(term.as_str());
        }
    }
    match kept.len() {
        0 => identity.to_owned(),
        1 => kept[0].to_owned(),
        _ => format!("({op} {})", kept.join(" ")),
    }
}

pub(crate) fn combine_smt_and(a: &str, b: &str) -> String {
    if a == "true" {
        b.to_owned()
    } else if b == "true" {
        a.to_owned()
    } else if a == "false" || b == "false" {
        "false".to_owned()
    } else {
        smt_and(&[a.to_owned(), b.to_owned()])
    }
}

#[must_use]
pub fn smt_and(terms: &[String]) -> String {
    smt_bool_nary(terms, "and", "true", "false")
}
#[must_use]
pub fn smt_or(terms: &[String]) -> String {
    smt_bool_nary(terms, "or", "false", "true")
}
#[must_use]
pub fn smt_not(pred: &str) -> String {
    match pred {
        "true" => "false".to_owned(),
        "false" => "true".to_owned(),
        _ => format!("(not {pred})"),
    }
}

/// Evaluates `CmpKind` on two bitvector expressions, returning an SMT `Bool` term.
#[must_use]
pub fn bv_cmp_pred(kind: CmpKind, a: &str, b: &str) -> String {
    match kind {
        CmpKind::Eq => bveq(a, b),
        CmpKind::Ne => bvne(a, b),
        CmpKind::Lt => bvslt(a, b),
        CmpKind::Le => bvsle(a, b),
        CmpKind::Gt => bvsgt(a, b),
        CmpKind::Ge => bvsge(a, b),
        CmpKind::Ult => bvult(a, b),
        CmpKind::Ule => bvule(a, b),
        CmpKind::Ugt => bvugt(a, b),
        CmpKind::Uge => bvuge(a, b),
    }
}

/// Evaluates `CmpKind` and converts the result into a 64-bit `0`/`1` bitvector.
#[must_use]
pub fn bv_cmp_u64(kind: CmpKind, a: &str, b: &str) -> String {
    smt_ite(&bv_cmp_pred(kind, a, b), &bv_u64(1, 64), &bv_u64(0, 64))
}

/// Signed two's-complement absolute value at bit width `bits`.
#[must_use]
pub fn bv_abs(a: &str, bits: u16) -> String {
    let zero = bv_u64(0, bits);
    smt_ite(&bvslt(a, &zero), &bvneg(a), a)
}

/// Encodes exact 64-bit Barrett division (`barrettSignedTdiv` when `signed == true`,
/// unsigned 128-bit `(x * m) >> shift` when `signed == false`).
#[must_use]
pub(crate) fn encode_barrett_64(src64: &str, mul_const: i64, shift: u8, signed: bool) -> String {
    let sh128 = bv_u128(u128::from(shift), 128);
    let m128 = zero_extend(64, &bv_u64(mul_const as u64, 64));
    if signed {
        let abs64 = bv_abs(src64, 64);
        let abs128 = zero_extend(64, &abs64);
        let q64 = extract(63, 0, &bvlshr(&bvmul(&abs128, &m128), &sh128));
        smt_ite(&bvslt(src64, &bv_u64(0, 64)), &bvneg(&q64), &q64)
    } else {
        let v128 = zero_extend(64, src64);
        let q128 = bvlshr(&bvmul(&v128, &m128), &sh128);
        extract(63, 0, &q128)
    }
}

/// Signed two's-complement minimum.
#[must_use]
pub fn bv_smin(a: &str, b: &str) -> String {
    smt_ite(&bvslt(a, b), a, b)
}

/// Signed two's-complement maximum.
#[must_use]
pub fn bv_smax(a: &str, b: &str) -> String {
    smt_ite(&bvsgt(a, b), a, b)
}

/// Unsigned bitvector minimum.
#[must_use]
pub fn bv_umin(a: &str, b: &str) -> String {
    smt_ite(&bvult(a, b), a, b)
}

/// Unsigned bitvector maximum.
#[must_use]
pub fn bv_umax(a: &str, b: &str) -> String {
    smt_ite(&bvugt(a, b), a, b)
}

/// Truncates or sign-extends a 64-bit bitvector to match [`ElemTy::cast_i64`].
#[must_use]
pub fn cast_bv64_to_elem_ty(expr: &str, ty: ElemTy) -> String {
    match ty {
        ElemTy::I8 => sign_extend(56, &extract(7, 0, expr)),
        ElemTy::I16 => sign_extend(48, &extract(15, 0, expr)),
        ElemTy::I32 => sign_extend(32, &extract(31, 0, expr)),
        ElemTy::U8 => zero_extend(56, &extract(7, 0, expr)),
        ElemTy::U16 => zero_extend(48, &extract(15, 0, expr)),
        ElemTy::U32 | ElemTy::F32 => zero_extend(32, &extract(31, 0, expr)),
        ElemTy::Bool => smt_ite(&bvne(expr, &bv_u64(0, 64)), &bv_u64(1, 64), &bv_u64(0, 64)),
        ElemTy::I64 | ElemTy::U64 | ElemTy::F64 | ElemTy::Ptr | ElemTy::MemToken => expr.to_owned(),
    }
}

/// Saturating pack of a signed `src_bits`-wide bitvector `val` into `dst_ty`,
/// returning a 64-bit carrier matching `ElemTy::cast_i64` on the packed lane.
#[must_use]
pub fn saturating_pack_bv(val: &str, src_bits: u16, dst_ty: ElemTy) -> String {
    let s64 = if src_bits < 64 {
        sign_extend(64 - src_bits, &extract(src_bits - 1, 0, val))
    } else {
        val.to_owned()
    };
    let (lo, hi) = match dst_ty {
        ElemTy::U8 => (0i64, 255i64),
        ElemTy::I8 => (-128, 127),
        ElemTy::U16 => (0, 65_535),
        ElemTy::I16 => (-32_768, 32_767),
        ElemTy::U32 => (0, i64::from(u32::MAX)),
        ElemTy::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        _ => return cast_bv64_to_elem_ty(&s64, dst_ty),
    };
    let lo_bv = bv_i64(lo, 64);
    let hi_bv = bv_i64(hi, 64);
    let clamped = smt_ite(
        &bvslt(&s64, &lo_bv),
        &lo_bv,
        &smt_ite(&bvsgt(&s64, &hi_bv), &hi_bv, &s64),
    );
    cast_bv64_to_elem_ty(&clamped, dst_ty)
}

pub use crate::tv::smt2_bv_norm::bv_popcnt64;

pub(crate) fn bv_popcnt64_parts(b: &mut SmtBuilder, x: &str) -> (String, String, String) {
    let m1 = bv_u64(0x5555_5555_5555_5555, 64);
    let m2 = bv_u64(0x3333_3333_3333_3333, 64);
    let m4 = bv_u64(0x0f0f_0f0f_0f0f_0f0f, 64);
    let s1 = b.define_bv(
        "pop1",
        64,
        &bvsub(x, &bvand(&bvlshr(x, &bv_u64(1, 64)), &m1)),
    );
    let s2 = b.define_bv(
        "pop2",
        64,
        &bvadd(&bvand(&s1, &m2), &bvand(&bvlshr(&s1, &bv_u64(2, 64)), &m2)),
    );
    let s3 = b.define_bv(
        "pop3",
        64,
        &bvand(&bvadd(&s2, &bvlshr(&s2, &bv_u64(4, 64))), &m4),
    );
    let bytes: Vec<String> = (0u16..8).map(|i| extract(8 * i + 7, 8 * i, &s3)).collect();
    let q0 = bvadd(&bvadd(&bytes[0], &bytes[1]), &bvadd(&bytes[2], &bytes[3]));
    let q1 = bvadd(&bvadd(&bytes[4], &bytes[5]), &bvadd(&bytes[6], &bytes[7]));
    let sum8 = b.define_bv("pop_s8", 8, &bvadd(&q0, &q1));
    // Expose GF(2) parity explicitly on bit 0 so `popcnt(x) & 1` cancels in pure `bvxor`.
    let mut par: Option<String> = None;
    for k in 0u16..64 {
        let bk = b.normalize_term(&extract(k, k, x), Some(1));
        if bk != "#b0" {
            par = Some(match par {
                None => bk,
                Some(acc) => bvxor(&acc, &bk),
            });
        }
    }
    let bit0 = b.define_bv("pop_p0", 1, par.as_deref().unwrap_or("#b0"));
    let hi7 = b.define_bv("pop_hi", 7, &extract(7, 1, &sum8));
    let pop = b.define_bv("popcnt", 64, &zero_extend(56, &concat(&hi7, &bit0)));
    (pop, s3, sum8)
}

fn bv_cnt_zero64(b: &mut SmtBuilder, x: &str, prefix: &str, from_lsb: bool) -> String {
    let mut acc = bv_u64(64, 64);
    for step in 0u16..64 {
        let bit = if from_lsb { 63 - step } else { step };
        let count = if from_lsb { bit } else { 63 - bit };
        let is_one = bveq(&extract(bit, bit, x), "#b1");
        acc = smt_ite(&is_one, &bv_u64(u64::from(count), 64), &acc);
    }
    b.define_bv(prefix, 64, &acc)
}

/// Pure `QF_BV` trailing zero count over a 64-bit bitvector (`0..=64`).
#[must_use]
pub fn bv_tzcnt64(b: &mut SmtBuilder, x: &str) -> String {
    bv_cnt_zero64(b, x, "tzcnt", true)
}

/// Pure `QF_BV` leading zero count over a 64-bit bitvector (`0..=64`).
#[must_use]
pub fn bv_lzcnt64(b: &mut SmtBuilder, x: &str) -> String {
    bv_cnt_zero64(b, x, "lzcnt", false)
}

/// Resolves the default Z3 executable command name (`"z3"` on `PATH`).
#[must_use]
pub fn resolve_z3_executable() -> &'static str {
    DEFAULT_Z3_PATH
}

pub(crate) fn resolve_z3_bin(z3_path: Option<&Path>) -> Result<String, TvError> {
    if let Some(p) = z3_path {
        let s = p
            .to_str()
            .ok_or_else(|| TvError::Z3Unavailable(format!("non-UTF-8 Z3 path: {}", p.display())))?;
        return Ok(s.to_owned());
    }
    if let Ok(env_bin) = std::env::var("ZERO_TV_Z3") {
        let trimmed = env_bin.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    Ok(resolve_z3_executable().to_owned())
}

pub(crate) fn invoke_z3_with(z3_bin: &str, script: &str) -> Result<String, TvError> {
    let (status, stdout, stderr) = invoke_z3_io(z3_bin, script)?;
    if !status.success() {
        return Err(TvError::Z3Protocol(format!(
            "Z3 exited {status:?}: stdout=`{}` stderr=`{}`",
            stdout.trim(),
            stderr.trim()
        )));
    }
    sanitize_z3_output(stdout, &stderr)
}

fn is_z3_canceled_err(line: &str) -> bool {
    let t = line.trim();
    t == "(error \"tactic failed: canceled\")"
        || t == "(error \"canceled\")"
        || (t.starts_with("(error \"line ") && t.ends_with("canceled\")"))
}

fn sanitize_z3_output(stdout: String, stderr: &str) -> Result<String, TvError> {
    let has_other_err = |s: &str| {
        s.lines()
            .any(|l| l.contains("(error ") && !is_z3_canceled_err(l))
    };
    if has_other_err(&stdout) || has_other_err(stderr) {
        return Err(TvError::Z3Protocol(format!(
            "Z3 reported SMT-LIB2 error: stdout=`{}` stderr=`{}`",
            stdout.trim(),
            stderr.trim()
        )));
    }
    if !stdout.contains("(error ") {
        return Ok(stdout);
    }
    let mut cleaned = String::with_capacity(stdout.len());
    for line in stdout.lines() {
        cleaned.push_str(if is_z3_canceled_err(line) {
            "unknown"
        } else {
            line
        });
        cleaned.push('\n');
    }
    Ok(cleaned)
}

const Z3_DONE_MARKER: &str = "__Z3_DONE__";

/// Persistent `z3 -smt2 -in` child process supporting `(reset)`-delimited queries
/// without process-spawn overhead.
pub(crate) struct Z3Session {
    io: Z3SessionIo,
}

impl Z3Session {
    pub(crate) fn spawn(z3_bin: &str) -> Result<Self, TvError> {
        Ok(Self {
            io: Z3SessionIo::spawn(z3_bin)?,
        })
    }

    pub(crate) fn run_query(&mut self, script: &str) -> Result<String, TvError> {
        let out = self.io.exec(script, true, Z3_DONE_MARKER)?;
        sanitize_z3_output(out, "")
    }

    /// Reset query whose wall-clock kill guard is `wall_ms` instead of `4 * timeout + 5 s`.
    pub(crate) fn run_query_wall(&mut self, script: &str, wall_ms: u64) -> Result<String, TvError> {
        let out = self
            .io
            .exec_with_wall(script, true, Z3_DONE_MARKER, Some(wall_ms), true)?;
        sanitize_z3_output(out, "")
    }

    pub(crate) fn run_raw_no_reset(&mut self, script: &str) -> Result<String, TvError> {
        let out = self.io.exec(script, false, Z3_DONE_MARKER)?;
        sanitize_z3_output(out, "")
    }

    pub(crate) fn run_raw_with_wall(
        &mut self,
        script: &str,
        wall_ms: u64,
    ) -> Result<String, TvError> {
        let out = self
            .io
            .exec_with_wall(script, false, Z3_DONE_MARKER, Some(wall_ms), false)?;
        sanitize_z3_output(out, "")
    }

    pub(crate) fn kill_and_wait(&mut self) {
        self.io.kill_and_wait();
    }
}

/// Runs `(check-sat)` on `body` using `ZERO_TV_Z3` or `resolve_z3_executable()`,
/// and if `sat`, runs `(check-sat)\n(get-model)` to extract a concrete counterexample model.
pub fn run_z3_query(body: &str) -> Result<TvVerdict, TvError> {
    let z3_bin = resolve_z3_bin(None)?;
    run_z3_query_with(&z3_bin, body)
}

pub(crate) fn extract_timeout_ms(body: &str) -> Option<u32> {
    body.lines().find_map(|line| {
        line.trim()
            .strip_prefix("(set-option :timeout ")
            .and_then(|rest| rest.strip_suffix(')'))
            .and_then(|num| num.trim().parse::<u32>().ok())
    })
}

pub(crate) fn check_sat_cmd_for_body(body: &str, simd_bv: bool) -> String {
    check_sat_tactic_cmd(body, extract_timeout_ms(body), simd_bv)
}

/// Runs `(check-sat)` on `body` against an explicit Z3 binary path or command name,
/// and extracts `(get-model)` when `sat`.
pub fn run_z3_query_with(z3_bin: &str, body: &str) -> Result<TvVerdict, TvError> {
    run_z3_query_with_mode(z3_bin, body, false)
}

pub(crate) fn interpret_z3_status_in_session(
    sess: &mut Z3Session,
    stdout: &str,
) -> Result<TvVerdict, TvError> {
    match stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
    {
        "unsat" => Ok(TvVerdict::ProvenEquivalent),
        "sat" => {
            let model = sess.run_raw_no_reset("(get-model)\n")?;
            let trimmed = model.trim().to_owned();
            if trimmed.is_empty() {
                Err(TvError::Z3Protocol(
                    "Z3 returned sat without a model".to_owned(),
                ))
            } else {
                Ok(TvVerdict::Counterexample(trimmed))
            }
        }
        "unknown" => {
            let reason = sess
                .run_raw_no_reset("(get-info :reason-unknown)\n")
                .unwrap_or_default();
            Ok(TvVerdict::Unknown(
                format!("unknown {}", reason.trim()).trim().to_owned(),
            ))
        }
        other => Err(TvError::Z3Protocol(format!(
            "unexpected Z3 status `{other}` (full output: `{}`)",
            stdout.trim()
        ))),
    }
}

fn run_z3_query_with_mode(z3_bin: &str, body: &str, simd_bv: bool) -> Result<TvVerdict, TvError> {
    let prepared = crate::tv::smt2_prune::prune_and_ackermannize(body);
    let check_cmd = check_sat_cmd_for_body(&prepared, simd_bv);
    let mut sess = Z3Session::spawn(z3_bin)?;
    let stdout = sess.run_raw_no_reset(&format!("{prepared}{check_cmd}"))?;
    interpret_z3_status_in_session(&mut sess, &stdout)
}

/// Checks each SMT-LIB2 boolean predicate in `slices` incrementally over `body`
/// via `(reset)`-delimited `(check-sat)` queries in a single Z3 process.
pub fn run_z3_slices_with(
    z3_bin: &str,
    body: &str,
    slices: &[String],
) -> Result<TvVerdict, TvError> {
    run_z3_slices_with_mode(z3_bin, body, slices, false)
}

fn run_z3_slices_with_mode(
    z3_bin: &str,
    body: &str,
    slices: &[String],
    simd_bv: bool,
) -> Result<TvVerdict, TvError> {
    if slices.is_empty() {
        return Ok(TvVerdict::ProvenEquivalent);
    }
    if slices.len() == 1 {
        return run_z3_query_with_mode(z3_bin, &format!("{body}(assert {})\n", slices[0]), simd_bv);
    }
    let mut script = String::new();
    for (idx, pred) in slices.iter().enumerate() {
        if idx > 0 {
            script.push_str("(reset)\n");
        }
        let prepared =
            crate::tv::smt2_prune::prune_and_ackermannize(&format!("{body}(assert {pred})\n"));
        let check_cmd = check_sat_cmd_for_body(&prepared, simd_bv);
        script.push_str(&prepared);
        script.push_str(&check_cmd);
    }
    let stdout = invoke_z3_with(z3_bin, &script)?;
    let statuses: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if statuses.len() != slices.len() {
        return Err(TvError::Z3Protocol(format!(
            "expected {} Z3 slice statuses, got {} (output: `{}`)",
            slices.len(),
            statuses.len(),
            stdout.trim()
        )));
    }
    if let Some(i) = statuses.iter().position(|s| *s == "sat") {
        return run_z3_query_with_mode(z3_bin, &format!("{body}(assert {})\n", slices[i]), simd_bv);
    }
    if let Some(i) = statuses.iter().position(|s| *s == "unknown") {
        return Ok(TvVerdict::Unknown(format!("slice {i}: unknown")));
    }
    if let Some((i, st)) = statuses.iter().enumerate().find(|(_, s)| **s != "unsat") {
        return Err(TvError::Z3Protocol(format!(
            "unexpected Z3 status `{st}` on slice {i} (full output: `{}`)",
            stdout.trim()
        )));
    }
    Ok(TvVerdict::ProvenEquivalent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smt2_builder_proves_unsat_and_extracts_sat_model() {
        let mut ok_q = SmtBuilder::new();
        let x = ok_q.declare_bv("x", 64);
        ok_q.assert(&bvne(&bvadd(&x, &bv_u64(0, 64)), &x));
        assert_eq!(ok_q.check_sat(), Ok(TvVerdict::ProvenEquivalent));

        let mut bad_q = SmtBuilder::new();
        let y = bad_q.declare_bv("y", 64);
        bad_q.assert(&bvne(&bvadd(&y, &bv_u64(1, 64)), &y));
        match bad_q.check_sat() {
            Ok(TvVerdict::Counterexample(model)) => {
                assert!(!model.is_empty());
                assert!(model.contains("define-fun y_0"));
            }
            other => panic!("expected sat counterexample, got {other:?}"),
        }
    }

    #[test]
    fn smt2_identity_folding_preserves_width_and_collapses_identities() {
        let z64 = bv_u64(0, 64);
        let o64 = bv_u64(1, 64);
        let z32 = bv_u64(0, 32);
        assert_eq!(bvadd("x", &z64), "x");
        assert_eq!(bvadd(&z64, "x"), "x");
        assert_eq!(bvsub("x", &z64), "x");
        assert_eq!(bvmul("x", &o64), "x");
        assert_eq!(bvmul(&o64, "x"), "x");
        assert_eq!(bvmul("x", &z32), z32);
        assert_eq!(bvmul(&z64, "x"), z64);
        assert_eq!(bvxor("x", &z64), "x");
        assert_eq!(bvor("x", &z64), "x");
        assert_eq!(bvand("x", &z32), z32);
        assert_eq!(bvshl("x", &z64), "x");
        assert_eq!(bvlshr("x", &z64), "x");
        assert_eq!(bvashr("x", &z64), "x");
        assert_eq!(smt_not("true"), "false");
        assert_eq!(smt_not("false"), "true");
        assert_eq!(smt_and(&["true".to_owned(), "p".to_owned()]), "p");
        assert_eq!(smt_and(&["p".to_owned(), "false".to_owned()]), "false");
        assert_eq!(smt_or(&["false".to_owned(), "p".to_owned()]), "p");
        assert_eq!(smt_or(&["p".to_owned(), "true".to_owned()]), "true");
        assert_eq!(smt_ite("c", "same", "same"), "same");
        assert_eq!(smt_ite("true", "a", "b"), "a");
        assert_eq!(smt_ite("false", "a", "b"), "b");
    }
}
