//! Stratified `100+` Real-Crate Kernel Harvester & Symmetric `call reg` Benchmark.

#![forbid(unsafe_code)]

pub mod cli;
pub mod harness;
pub mod select;
pub mod taxonomy;
pub mod types;

pub use cli::{HarvestCliAction, run_harvest_cli_action, try_parse_harvest_cli};
pub use harness::{
    compile_and_run_symmetric_harness, compile_and_run_symmetric_harness_campaign,
    emit_symmetric_call_reg_driver,
};
pub use select::{
    ExclusionMembrane, canonical_spellings, harvest_stratified_kernels, normalize_crate_stem,
};
pub use taxonomy::{
    build_harvest_report, classify_executed_kernel, classify_kernel_gap, disassemble_symbol_stats,
    format_harvest_report, has_sub64_signed_scalar_param, is_supported_harvest_sig,
    is_unmodeled_transcendental, summarize_failure_taxonomy,
};
pub use types::{
    DEFAULT_EXCLUSIONS_TXT_PATH, DEFAULT_HOLDOUT_SHA256_PATH, ExecutedKernelMetrics, FailureClass,
    HarvestBenchConfig, HarvestReport, HarvestRow, HarvestSelectionResult, HarvestedKernel,
    Stratum,
};

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::audit::scanner::{ScannedFn, is_ident_byte, is_ident_start, mask_rust_source};
use crate::cli::bench_h2h::TempDirGuard;
use crate::cli::offload_tier::compile_and_classify_native_elf;
use crate::fe::parse_rust_kernel;

pub(super) const C_PREAMBLE: &str = r#"#define _GNU_SOURCE
#include <float.h>
#include <math.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern void *__real_malloc(size_t s); extern void *__real_calloc(size_t n, size_t s); extern void *__real_realloc(void *p, size_t s);
static _Atomic int g_alloc_armed = 0; static _Atomic size_t g_alloc_bytes = 0;
void *__wrap_malloc(size_t s) { if (atomic_load_explicit(&g_alloc_armed, memory_order_relaxed)) atomic_fetch_add_explicit(&g_alloc_bytes, s, memory_order_relaxed); return __real_malloc(s); }
void *__wrap_calloc(size_t n, size_t s) { if (atomic_load_explicit(&g_alloc_armed, memory_order_relaxed)) atomic_fetch_add_explicit(&g_alloc_bytes, n * s, memory_order_relaxed); return __real_calloc(n, s); }
void *__wrap_realloc(void *p, size_t s) { if (atomic_load_explicit(&g_alloc_armed, memory_order_relaxed)) atomic_fetch_add_explicit(&g_alloc_bytes, s, memory_order_relaxed); return __real_realloc(p, s); }
static inline uint64_t now_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC_RAW, &ts); return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; }
static inline uint64_t splitmix64(uint64_t *x) { uint64_t z = (*x += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL; z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return z ^ (z >> 31); }
static int cmp_d(const void *a, const void *b) { double da = *(const double *)a, db = *(const double *)b; return (da > db) - (da < db); }
static double median7(double *v) { qsort(v, 7, sizeof(double), cmp_d); return v[3]; }
static inline uint32_t f32_b(float v) { uint32_t u = 0; memcpy(&u, &v, 4); return u; }
static inline float b_f32(uint32_t u) { float v = 0.0f; memcpy(&v, &u, 4); return v; }
static inline int f32_ok(float a, float b) { uint32_t ba = f32_b(a), bb = f32_b(b); return ba == bb || (isnan(a) && isnan(b) && (ba & 0x7fc00000U) == 0x7fc00000U && (bb & 0x7fc00000U) == 0x7fc00000U); }
static const uint64_t EDGE_U64[] = { 0ULL, 1ULL, UINT64_MAX, (uint64_t)INT64_MIN, (uint64_t)INT64_MAX, 7ULL, 8ULL, 15ULL, 16ULL, 31ULL, 32ULL, 33ULL, 63ULL, 64ULL, 65ULL, 255ULL, 256ULL, 257ULL, 1024ULL };
static const uint32_t EDGE_F32[] = { 0U, 0x80000000U, 1U, 0x00400000U, 0x3f800000U, 0xbf800000U, 0x7f7fffffU, 0x7f800000U, 0xff800000U, 0x7fc00000U };
static const size_t EDGE_LEN[] = { 0, 1, 7, 8, 15, 16, 31, 32, 33, 255, 257, 1024 };
static volatile uint64_t g_sink = 0;
__attribute__((noinline)) static uint64_t probe_id(uint64_t x) { return x ^ 0x9E3779B97F4A7C15ULL; }
typedef uint64_t (*fn_probe_t)(uint64_t);
"#;

#[derive(Clone, Copy, PartialEq, Eq)]
enum HarvTokKind {
    Ident,
    ColonColon,
    Dot,
    Bang,
    LParen,
    LBrace,
    Lt,
    Gt,
    Other,
}

fn skip_attr(src: &str, bytes: &[u8], i: usize) -> Option<(usize, bool)> {
    if bytes[i] != b'#' {
        return None;
    }
    let open_b = if bytes.get(i + 1) == Some(&b'[') {
        i + 1
    } else if bytes.get(i + 1) == Some(&b'!') && bytes.get(i + 2) == Some(&b'[') {
        i + 2
    } else {
        return None;
    };
    let mut j = open_b + 1;
    let mut depth = 1usize;
    while j < bytes.len() && depth > 0 {
        if bytes[j] == b'[' {
            depth += 1;
        } else if bytes[j] == b']' {
            depth -= 1;
        }
        j += 1;
    }
    let inner = src[open_b + 1..j.saturating_sub(1)].trim_start();
    let is_cfg = inner.starts_with("cfg(")
        || inner.starts_with("cfg ")
        || inner.starts_with("cfg_attr(")
        || inner.starts_with("cfg_attr ");
    Some((j, is_cfg))
}

fn lex_harvest_tokens(src: &str) -> (Vec<(HarvTokKind, &str, usize)>, bool) {
    let masked = mask_rust_source(src.as_bytes());
    let mut toks = Vec::new();
    let mut has_cfg = false;
    let mut i = 0usize;
    while i < masked.len() {
        if masked[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if let Some((next, is_cfg)) = skip_attr(src, &masked, i) {
            has_cfg |= is_cfg;
            i = next;
            continue;
        }
        if is_ident_start(masked[i]) || masked[i] >= 0x80 {
            let st = i;
            while i < masked.len() {
                if is_ident_byte(masked[i]) {
                    i += 1;
                } else if masked[i] >= 0x80 {
                    i += src[i..].chars().next().map_or(1, char::len_utf8);
                } else {
                    break;
                }
            }
            toks.push((HarvTokKind::Ident, &src[st..i], st));
        } else if masked[i].is_ascii_digit() {
            let st = i;
            i += 1;
            while i < masked.len() && is_ident_byte(masked[i]) {
                i += 1;
            }
            toks.push((HarvTokKind::Other, &src[st..i], st));
        } else if masked[i] == b':' && masked.get(i + 1) == Some(&b':') {
            toks.push((HarvTokKind::ColonColon, "::", i));
            i += 2;
        } else {
            let kind = match masked[i] {
                b'.' => HarvTokKind::Dot,
                b'!' => HarvTokKind::Bang,
                b'(' => HarvTokKind::LParen,
                b'{' => HarvTokKind::LBrace,
                b'<' => HarvTokKind::Lt,
                b'>' => HarvTokKind::Gt,
                _ => HarvTokKind::Other,
            };
            toks.push((kind, &src[i..i + 1], i));
            i += 1;
        }
    }
    (toks, has_cfg)
}

fn find_fn_sig_open_paren(src: &str) -> Option<usize> {
    let (toks, _) = lex_harvest_tokens(src);
    let fn_pos = toks
        .iter()
        .position(|(k, s, _)| *k == HarvTokKind::Ident && *s == "fn")?;
    let mut idx = fn_pos + 1;
    if toks
        .get(idx)
        .is_some_and(|(k, _, _)| *k == HarvTokKind::Ident)
    {
        idx += 1;
    }
    if toks.get(idx).is_some_and(|(k, _, _)| *k == HarvTokKind::Lt) {
        let mut depth = 0usize;
        while idx < toks.len() {
            match toks[idx].0 {
                HarvTokKind::Lt => depth += 1,
                HarvTokKind::Gt => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        idx += 1;
                        break;
                    }
                }
                _ => {}
            }
            idx += 1;
        }
    }
    toks.get(idx..)
        .and_then(|rest| rest.iter().find(|(k, _, _)| *k == HarvTokKind::LParen))
        .map(|(_, _, off)| *off)
}

fn is_allowed_harvest_path_root(toks: &[(HarvTokKind, &str, usize)], root: usize) -> bool {
    match toks[root].1 {
        "std" => toks
            .get(root + 2)
            .is_some_and(|t| matches!(t.1, "cmp" | "mem" | "slice" | "num" | "ops" | "hint")),
        "core" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8" | "i16" | "i32" | "i64"
        | "i128" | "isize" | "f32" | "f64" | "bool" => true,
        _ => false,
    }
}

fn is_rust_paren_keyword(ident: &str) -> bool {
    const KEYWORDS: &[&str] = &[
        "if", "else", "while", "for", "loop", "match", "return", "break", "continue", "let", "mut",
        "ref", "as", "in", "unsafe", "const", "fn", "where", "type", "pub",
    ];
    KEYWORDS.contains(&ident)
}

/// Returns `true` if `src` references `#[cfg(...)]`, `Self`, external `::` paths,
/// or unresolved free helper functions/macros not defined in the extracted snippet.
#[must_use]
pub fn has_unresolved_harvest_refs(src: &str, short_name: &str) -> bool {
    let (toks, has_cfg) = lex_harvest_tokens(src);
    if has_cfg {
        return true;
    }
    let fn_pos = toks
        .iter()
        .position(|(k, s, _)| *k == HarvTokKind::Ident && *s == "fn");
    if let Some(fp) = fn_pos {
        if toks[..fp]
            .iter()
            .any(|(k, s, _)| *k == HarvTokKind::Ident && matches!(*s, "unsafe" | "async"))
        {
            return true;
        }
        let mut gi = fp + 2;
        if toks.get(gi).is_some_and(|t| t.0 == HarvTokKind::Lt) {
            let mut d = 0usize;
            while gi < toks.len() {
                match toks[gi].0 {
                    HarvTokKind::Lt => d += 1,
                    HarvTokKind::Gt => {
                        d = d.saturating_sub(1);
                        if d == 0 {
                            break;
                        }
                    }
                    HarvTokKind::Ident if !(gi > 0 && toks[gi - 1].1 == "'") => return true,
                    _ => {}
                }
                gi += 1;
            }
        }
    }
    let body_lbrace = fn_pos.and_then(|fp| {
        toks[fp..]
            .iter()
            .position(|(k, _, _)| *k == HarvTokKind::LBrace)
            .map(|rel| fp + rel)
    });
    for (k, &(kind, text, _)) in toks.iter().enumerate() {
        if kind == HarvTokKind::Ident && matches!(text, "Self" | "self") {
            return true;
        }
        if kind == HarvTokKind::ColonColon {
            if k == 0 || toks[k - 1].0 != HarvTokKind::Ident {
                return true;
            }
            let mut root = k - 1;
            while root >= 2
                && toks[root - 1].0 == HarvTokKind::ColonColon
                && toks[root - 2].0 == HarvTokKind::Ident
            {
                root -= 2;
            }
            if root > 0 && toks[root - 1].0 == HarvTokKind::Dot {
                if !toks.get(k + 1).is_some_and(|t| t.0 == HarvTokKind::Lt) {
                    return true;
                }
            } else if !is_allowed_harvest_path_root(&toks, root) {
                return true;
            }
        }
        if body_lbrace.is_some_and(|b| k > b) && kind == HarvTokKind::Ident {
            let next_kind = toks.get(k + 1).map(|t| t.0);
            if next_kind == Some(HarvTokKind::LParen) {
                if is_unmodeled_transcendental(text)
                    || (k >= 2
                        && toks[k - 1].0 == HarvTokKind::ColonColon
                        && matches!(toks[k - 2].1, "f32" | "f64"))
                {
                    return true;
                }
                let prev_is_recv_or_path =
                    k > 0 && matches!(toks[k - 1].0, HarvTokKind::Dot | HarvTokKind::ColonColon);
                if !prev_is_recv_or_path && text != short_name && !is_rust_paren_keyword(text) {
                    return true;
                }
            } else if next_kind == Some(HarvTokKind::Bang)
                && !matches!(
                    text,
                    "debug_assert"
                        | "debug_assert_eq"
                        | "debug_assert_ne"
                        | "assert"
                        | "assert_eq"
                        | "assert_ne"
                        | "unreachable"
                )
            {
                return true;
            }
        }
    }
    false
}

fn extract_const_name(trimmed: &str) -> Option<&str> {
    let rest = trimmed
        .strip_prefix("const ")
        .or_else(|| trimmed.split_once(" const ").map(|(_, r)| r))?;
    let name = rest
        .trim_start()
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .next()?;
    (!name.is_empty()).then_some(name)
}

fn const_line_is_self_contained(line: &str, name: &str, seen: &BTreeSet<String>) -> bool {
    const ALLOWED: &[&str] = &[
        "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize",
        "f32", "f64", "bool", "char", "str", "static", "const", "as", "true", "false", "mut",
        "ref", "in", "if", "else", "match", "unsafe",
    ];
    let (toks, has_cfg) = lex_harvest_tokens(line);
    if has_cfg {
        return false;
    }
    let Some(c_pos) = toks
        .iter()
        .position(|(k, s, _)| *k == HarvTokKind::Ident && *s == "const")
    else {
        return false;
    };
    for (idx, &(k, s, _)) in toks.iter().enumerate().skip(c_pos + 1) {
        if k != HarvTokKind::Ident {
            continue;
        }
        if idx == c_pos + 1 && s == name {
            continue;
        }
        if idx > 0 && matches!(toks[idx - 1].0, HarvTokKind::Dot | HarvTokKind::ColonColon) {
            continue;
        }
        if !ALLOWED.contains(&s) && !seen.contains(s) {
            return false;
        }
    }
    true
}

/// Extracts deduplicated module-scope `const` items while skipping `#[cfg(test)]` blocks.
#[must_use]
pub fn harvest_module_consts(src: &str, ls: &[&str], fns: &[ScannedFn]) -> String {
    let mut in_fn = vec![false; ls.len()];
    for f in fns {
        in_fn[f.doc_start_line.saturating_sub(1).min(ls.len())..f.end_line.min(ls.len())]
            .fill(true);
    }
    let masked = mask_rust_source(src.as_bytes());
    let mut out = String::new();
    let mut seen = BTreeSet::new();
    let mut depth = 0usize;
    let mut skip_depth: Option<usize> = None;
    let mut pending_cfg_test = false;

    for (i, (mline, &line)) in masked.split(|&b| b == b'\n').zip(ls.iter()).enumerate() {
        let t = line.trim();
        let mut is_cfg_test_attr = false;
        if t.starts_with("#[") && t.contains("cfg") && t.contains("test") {
            let inner = t.trim_start_matches('#').trim();
            if inner.starts_with("[cfg(") || inner.starts_with("[cfg ") {
                pending_cfg_test = true;
                is_cfg_test_attr = true;
            }
        }
        if depth == 0
            && skip_depth.is_none()
            && !pending_cfg_test
            && !is_cfg_test_attr
            && !in_fn[i]
            && t.ends_with(';')
            && t.contains('=')
            && let Some(name) = extract_const_name(t)
            && (t.starts_with("const ") || t.starts_with("pub"))
            && !has_unresolved_harvest_refs(t, "")
            && const_line_is_self_contained(t, name, &seen)
            && seen.insert(name.to_owned())
        {
            let _ = writeln!(out, "{t}");
        }
        for &b in mline {
            match b {
                b'{' => {
                    if pending_cfg_test && skip_depth.is_none() {
                        skip_depth = Some(depth);
                        pending_cfg_test = false;
                    }
                    depth += 1;
                }
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if skip_depth == Some(depth) {
                        skip_depth = None;
                    }
                }
                b';' if pending_cfg_test && skip_depth.is_none() => {
                    pending_cfg_test = false;
                }
                _ => {}
            }
        }
    }
    out
}

/// Parses parameter type strings and return type string from an extracted function signature.
#[must_use]
pub fn parse_orig_sig_types(src: &str) -> (Vec<String>, String) {
    let Some(open) = find_fn_sig_open_paren(src) else {
        return (Vec::new(), String::new());
    };
    let rest = &src[open + 1..];
    let (mut depth, mut close) = (1usize, None);
    for (i, ch) in rest.char_indices() {
        depth = match ch {
            '(' => depth + 1,
            ')' => depth - 1,
            _ => depth,
        };
        if depth == 0 {
            close = Some(i);
            break;
        }
    }
    let Some(ci) = close else {
        return (Vec::new(), String::new());
    };
    let after = &rest[ci + 1..];
    let sig_tail = &after[..after.find('{').unwrap_or(after.len())];
    let ret = sig_tail
        .find("->")
        .map_or_else(String::new, |a| sig_tail[a + 2..].trim().to_owned());
    let (mut tys, mut cur, mut brk, mut par) = (Vec::new(), String::new(), 0usize, 0usize);
    for ch in rest[..ci].chars() {
        match ch {
            '[' => {
                brk += 1;
                cur.push(ch);
            }
            ']' => {
                brk = brk.saturating_sub(1);
                cur.push(ch);
            }
            '(' => {
                par += 1;
                cur.push(ch);
            }
            ')' => {
                par = par.saturating_sub(1);
                cur.push(ch);
            }
            ',' if brk == 0 && par == 0 => {
                if let Some((_, t)) = cur.split_once(':') {
                    tys.push(t.trim().to_owned());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    if let Some((_, t)) = cur.split_once(':') {
        tys.push(t.trim().to_owned());
    }
    (tys, ret)
}

/// Runs the `--self-check` counterfactual probe over symmetric `call reg` dispatch.
/// When `inject_1bit_mutation` is `true`, flips 1 bit and MUST fail closed with `Err`.
pub fn run_harvest_self_check(seed: u64, inject_1bit_mutation: bool) -> Result<(), String> {
    let src_s = "pub fn self_check_mix(x: u64, y: u64) -> u64 { let t = x ^ y.wrapping_mul(3); (t << 7) | (t >> 57) }";
    let mut func_s = parse_rust_kernel(src_s).map_err(|e| format!("self-check parse: {e}"))?;
    func_s.name = "h000_self_check_mix".to_owned();
    let (bundle, _, assess) = compile_and_classify_native_elf(&func_s)?;
    let kernel = HarvestedKernel {
        id: "h000_self_check_mix".to_owned(),
        crate_name: "self_check".to_owned(),
        crate_rank: 0,
        fn_name: "self_check_mix".to_owned(),
        source_file: "<self_check>".to_owned(),
        line: 1,
        consts_source: String::new(),
        fn_source: src_s.to_owned(),
        stratum: Stratum::SmallScalar,
        structural_hash: 0x5E1F_C4EC_4000_0001u64,
        direct_insns: assess.direct_insns,
        has_theta: false,
        has_simd: false,
        hot_spills: bundle.opt.reg_map.hot_spills,
        moves: bundle
            .opt
            .reg_map
            .loop_back_edges
            .values()
            .map(Vec::len)
            .sum(),
        candidates_evaluated: 1,
        func: func_s,
        lowered: bundle.lowered,
    };
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!(
        "zero_harv_sc_{pid}_{}",
        usize::from(inject_1bit_mutation)
    ));
    let _guard = TempDirGuard(work_dir.clone());
    compile_and_run_symmetric_harness(&[kernel], seed, &work_dir, inject_1bit_mutation).map(|_| ())
}

/// Runs the full stratified corpus harvest, symmetric `call reg` harness, and gate check.
pub fn run_harvest_bench(cfg: &HarvestBenchConfig) -> Result<HarvestReport, String> {
    let mut self_check_passed = true;
    if cfg.self_check {
        run_harvest_self_check(cfg.seed, false)?;
        if run_harvest_self_check(cfg.seed, true).is_ok() {
            self_check_passed = false;
        }
    }
    let sel = harvest_stratified_kernels(cfg)?;
    if sel.kernels.is_empty() {
        return Err(format!(
            "no harvestable pure kernels found under {}",
            cfg.corpus_dir.display()
        ));
    }
    let work_dir = cfg
        .out_dir
        .join(format!("run_{}_{}", std::process::id(), cfg.seed));
    let _guard = TempDirGuard(work_dir.clone());
    let (overhead_delta_ns, metrics) =
        compile_and_run_symmetric_harness_campaign(&sel.kernels, cfg.seed, &work_dir, false)?;
    Ok(build_harvest_report(
        cfg,
        &sel,
        overhead_delta_ns,
        &metrics,
        self_check_passed,
    ))
}
