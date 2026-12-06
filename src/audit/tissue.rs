//! Polly Matzinger anti-Goodhart tissue classifier for Rust functions.
//!
//! Enforces the hard structural AST invariant that any function containing
//! numeric/slice hot loops, slice/array indexing, numeric compute over
//! numeric/slice parameters, or unsafe/raw-pointer operations can NEVER be
//! classified as `HostShell`.

use std::collections::BTreeMap;

use crate::audit::scanner::{LexTok, ScannedFn, TokKind, id_at, is_id, is_sym};

/// Structural classification of a scanned Rust function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TissueKind {
    HostShell,
    AsyncStateMachine,
    NumericKernel,
    CyclicSliceKernel,
}

impl TissueKind {
    /// Stable lowercase identifier for reports and JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostShell => "host_shell",
            Self::AsyncStateMachine => "async_state_machine",
            Self::NumericKernel => "numeric_kernel",
            Self::CyclicSliceKernel => "cyclic_slice_kernel",
        }
    }
}

/// Complete AST classification summary for a single scanned function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TissueClassification {
    pub file: String,
    pub fn_name: String,
    pub line: usize,
    pub kind: TissueKind,
    pub has_loop: bool,
    pub has_indexing: bool,
    pub has_numeric_compute: bool,
    pub has_async_boundary: bool,
    pub has_unsafe_or_raw: bool,
    pub has_slice_param: bool,
    pub has_numeric_param: bool,
    pub disqualifies_host_shell: bool,
    pub reason: String,
}

#[derive(Clone, Copy, Debug, Default)]
struct AstSignals {
    has_numeric_param: bool,
    has_slice_param: bool,
    has_numeric_ret: bool,
    has_loop: bool,
    has_indexing: bool,
    has_numeric_compute: bool,
    has_async_boundary: bool,
    has_unsafe_or_raw: bool,
}

fn is_numeric_ty_ident(id: &str) -> bool {
    matches!(
        id,
        "u8" | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f32"
            | "f64"
    )
}

fn is_numeric_method(id: &str) -> bool {
    id.starts_with("wrapping_")
        || id.starts_with("saturating_")
        || id.starts_with("checked_")
        || id.starts_with("overflowing_")
        || matches!(
            id,
            "rotate_left"
                | "rotate_right"
                | "leading_zeros"
                | "trailing_zeros"
                | "count_ones"
                | "swap_bytes"
                | "pow"
                | "div_ceil"
                | "div_euclid"
                | "rem_euclid"
        )
}

fn is_unsafe_or_raw_ident(id: &str) -> bool {
    matches!(
        id,
        "unsafe"
            | "get_unchecked"
            | "get_unchecked_mut"
            | "transmute"
            | "transmute_copy"
            | "assume_init"
            | "assume_init_read"
            | "assume_init_ref"
            | "assume_init_mut"
            | "uninitialized"
            | "set_len"
            | "as_ptr"
            | "as_mut_ptr"
            | "addr_of_mut"
            | "drop_in_place"
            | "copy_nonoverlapping"
    )
}

const INDEX_NON_RECEIVERS: &[&str] = &[
    "let", "const", "static", "type", "struct", "enum", "fn", "pub", "mut", "ref", "return", "if",
    "else", "match", "in", "where", "as", "while", "for", "loop", "break", "continue", "Some",
    "Ok", "Err", "Box", "Vec",
];

fn is_index_receiver_ident(id: &str) -> bool {
    !INDEX_NON_RECEIVERS.contains(&id)
}

fn is_value_token(tok: &LexTok) -> bool {
    matches!(
        tok.kind,
        TokKind::Ident(_) | TokKind::Int(..) | TokKind::Sym(")" | "]")
    )
}

fn scan_ast_signals(toks: &[LexTok], func: &ScannedFn) -> AstSignals {
    let mut sig = AstSignals::default();

    let (ps, pe) = func.params_range;
    for k in ps..pe.min(toks.len()) {
        if let Some(id) = id_at(toks, k) {
            if is_numeric_ty_ident(id) {
                sig.has_numeric_param = true;
            }
            if id == "Vec" {
                sig.has_slice_param = true;
            }
        } else if is_sym(toks, k, "[") {
            sig.has_slice_param = true;
        }
    }

    let (rs, re) = func.ret_range;
    for k in rs..re.min(toks.len()) {
        if let Some(id) = id_at(toks, k) {
            if is_numeric_ty_ident(id) {
                sig.has_numeric_ret = true;
            }
        }
    }

    sig.has_async_boundary = func.is_async
        || (func.short_name == "poll"
            && ((ps..pe.min(toks.len())).any(|k| is_id(toks, k, "Context"))
                || (rs..re.min(toks.len())).any(|k| is_id(toks, k, "Poll"))));

    sig.has_unsafe_or_raw = func.is_unsafe;

    let (bs, be) = func.body_range;
    let blim = be.min(toks.len());
    for k in bs..blim {
        match &toks[k].kind {
            TokKind::Ident(id) => {
                if matches!(id.as_str(), "for" | "while" | "loop") {
                    sig.has_loop = true;
                }
                if id == "await" && k > bs && is_sym(toks, k - 1, ".") {
                    sig.has_async_boundary = true;
                }
                if is_numeric_method(id) && k > bs && is_sym(toks, k - 1, ".") {
                    sig.has_numeric_compute = true;
                }
                if is_unsafe_or_raw_ident(id)
                    || (matches!(id.as_str(), "from_raw_parts" | "from_raw_parts_mut")
                        && k >= bs + 2
                        && is_sym(toks, k - 1, "::")
                        && is_id(toks, k - 2, "slice"))
                {
                    sig.has_unsafe_or_raw = true;
                }
                if id == "as" {
                    if let Some(ty_id) = id_at(toks, k + 1) {
                        if is_numeric_ty_ident(ty_id) {
                            sig.has_numeric_compute = true;
                        }
                    } else if is_sym(toks, k + 1, "*") {
                        sig.has_unsafe_or_raw = true;
                    }
                }
            }
            TokKind::Sym(sym) => match *sym {
                "[" if k > bs => {
                    let prev = &toks[k - 1];
                    let is_recv = match &prev.kind {
                        TokKind::Ident(id) => is_index_receiver_ident(id),
                        TokKind::Sym(")" | "]") => true,
                        _ => false,
                    };
                    if is_recv {
                        sig.has_indexing = true;
                    }
                }
                "*" => {
                    if k > bs && is_value_token(&toks[k - 1]) {
                        sig.has_numeric_compute = true;
                    }
                }
                "/" | "%" | "<<" | ">>" | "^" | "+=" | "-=" | "*=" | "/=" | "%=" | "<<="
                | ">>=" | "^=" | "&=" | "|=" => {
                    sig.has_numeric_compute = true;
                }
                "+" | "-" | "&" | "|" => {
                    if k > bs && is_value_token(&toks[k - 1]) {
                        sig.has_numeric_compute = true;
                    }
                }
                _ => {}
            },
            TokKind::Int(..) => {}
        }
    }

    sig
}

impl AstSignals {
    const fn disqualifies_host_shell(self) -> bool {
        let has_num_or_slice_sig =
            self.has_numeric_param || self.has_slice_param || self.has_numeric_ret;
        self.has_indexing
            || self.has_unsafe_or_raw
            || (self.has_loop
                && (self.has_numeric_compute || self.has_numeric_param || self.has_slice_param))
            || (has_num_or_slice_sig && self.has_numeric_compute)
    }
}

/// Hard anti-Goodhart invariant: returns `true` iff `func` contains numeric/slice
/// loops, slice/array indexing, numeric compute over numeric/slice signatures, or
/// unsafe/raw-pointer operations and therefore MUST NEVER be classified as `HostShell`.
#[must_use]
pub fn has_disqualifying_kernel_ast(toks: &[LexTok], func: &ScannedFn) -> bool {
    scan_ast_signals(toks, func).disqualifies_host_shell()
}

/// Classifies a scanned function into `HostShell`, `AsyncStateMachine`,
/// `NumericKernel`, or `CyclicSliceKernel`.
#[must_use]
pub fn classify_function(
    file: &str,
    toks: &[LexTok],
    func: &ScannedFn,
    _consts: &BTreeMap<String, i64>,
) -> TissueClassification {
    let sig = scan_ast_signals(toks, func);
    let disqualifies = sig.disqualifies_host_shell();

    let (kind, reason) = if sig.has_async_boundary {
        (
            TissueKind::AsyncStateMachine,
            "async fn, .await suspension, or Future::poll transition".to_owned(),
        )
    } else if sig.has_indexing || (sig.has_loop && (sig.has_slice_param || sig.has_numeric_compute))
    {
        (
            TissueKind::CyclicSliceKernel,
            "cyclic loop and/or slice indexing kernel".to_owned(),
        )
    } else if disqualifies {
        (
            TissueKind::NumericKernel,
            "numeric/unsafe kernel disqualified from host shell".to_owned(),
        )
    } else {
        (
            TissueKind::HostShell,
            "non-looping host coordination without slice indexing or numeric kernel compute"
                .to_owned(),
        )
    };

    TissueClassification {
        file: file.to_owned(),
        fn_name: func.full_name.clone(),
        line: func.line,
        kind,
        has_loop: sig.has_loop,
        has_indexing: sig.has_indexing,
        has_numeric_compute: sig.has_numeric_compute,
        has_async_boundary: sig.has_async_boundary,
        has_unsafe_or_raw: sig.has_unsafe_or_raw,
        has_slice_param: sig.has_slice_param,
        has_numeric_param: sig.has_numeric_param,
        disqualifies_host_shell: disqualifies,
        reason,
    }
}
