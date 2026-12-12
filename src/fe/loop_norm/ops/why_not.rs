//! `WhyNotFe` structured diagnostics (`diagnose_fe_function`, `diagnose_fe_source`)
//! classifying native support vs exact rejection reasons.

use std::collections::BTreeSet;

use crate::ir::host_effect::{
    MIR_DROP, MIR_OPAQUE_MISSING_RET, MIR_OPAQUE_TOP_ADT, MIR_OPAQUE_TOP_BORROWED,
    MIR_OPAQUE_TOP_OPTION, MIR_OPAQUE_TOP_RANGE_CUR, MIR_OPAQUE_TOP_RANGE_END,
    MIR_OPAQUE_TOP_SCALAR, MIR_SHAPE_FOLD,
};
use crate::ir::{Function, Op};

use crate::fe::kernel_fe::parse_rust_fn_permissive;
use crate::fe::loop_norm::types::{FeFuncDiagnostic, FeRejectionReason};

use super::guard_elide::extract_proven_iv;
use super::helpers::{collect_reachable_regions, locate_theta_sites};

/// Diagnoses an already-lowered RVSDG `Function` into a structured `FeFuncDiagnostic`.
#[must_use]
pub fn diagnose_fe_function(func: &Function) -> FeFuncDiagnostic {
    let valid = func.validate().is_ok();
    let mut host_effect_count = 0usize;
    let mut theta_count = 0usize;
    let mut has_alloc = false;
    let mut host_tags = Vec::new();

    for rid in collect_reachable_regions(func) {
        for &nid in &func.regions[rid].nodes {
            match &func.nodes[nid].op {
                Op::HostEffect { op_tag, .. } => {
                    host_effect_count += 1;
                    host_tags.push(*op_tag);
                }
                Op::Theta { .. } => theta_count += 1,
                Op::Alloc { .. } | Op::Free { .. } => has_alloc = true,
                _ => {}
            }
        }
    }

    let counted_loop_count = locate_theta_sites(func)
        .iter()
        .filter(|site| extract_proven_iv(func, site).is_some())
        .count();

    if !valid {
        return FeFuncDiagnostic {
            fn_name: func.name.clone(),
            is_native: false,
            host_effect_count,
            theta_count,
            counted_loop_count,
            reason: FeRejectionReason::ParseOrSyntaxError,
            detail: "invalid RVSDG function".to_owned(),
        };
    }

    if host_effect_count == 0 {
        return FeFuncDiagnostic {
            fn_name: func.name.clone(),
            is_native: true,
            host_effect_count: 0,
            theta_count,
            counted_loop_count,
            reason: FeRejectionReason::SupportedNative,
            detail: "lowered natively with zero HostEffect barriers".to_owned(),
        };
    }

    let reason = classify_ir_rejection(&host_tags, has_alloc, theta_count, counted_loop_count);
    let detail = format!(
        "{host_effect_count} HostEffect barrier(s), {theta_count} Theta loop(s), {counted_loop_count} counted"
    );
    FeFuncDiagnostic {
        fn_name: func.name.clone(),
        is_native: false,
        host_effect_count,
        theta_count,
        counted_loop_count,
        reason,
        detail,
    }
}

/// Parses and diagnoses every Rust function item in `src`, returning one
/// `FeFuncDiagnostic` per function (or a `ParseOrSyntaxError` entry on failure).
#[must_use]
pub fn diagnose_fe_source(src: &str) -> Vec<FeFuncDiagnostic> {
    if src.trim().is_empty() {
        return Vec::new();
    }
    let items = split_fn_items(src);
    if items.is_empty() {
        return vec![FeFuncDiagnostic {
            fn_name: "<none>".to_owned(),
            is_native: false,
            host_effect_count: 0,
            theta_count: 0,
            counted_loop_count: 0,
            reason: classify_source_reason(src, true, 0, 0),
            detail: "no function item found in source".to_owned(),
        }];
    }

    let mut out = Vec::with_capacity(items.len());
    for (fname, item_src) in items {
        match parse_rust_fn_permissive(&item_src) {
            Ok(func) => {
                let mut diag = diagnose_fe_function(&func);
                if !diag.is_native {
                    diag.reason = classify_source_reason(
                        &item_src,
                        false,
                        diag.theta_count,
                        diag.counted_loop_count,
                    );
                }
                out.push(diag);
            }
            Err(err) => out.push(FeFuncDiagnostic {
                fn_name: fname,
                is_native: false,
                host_effect_count: 0,
                theta_count: 0,
                counted_loop_count: 0,
                reason: classify_source_reason(&item_src, true, 0, 0),
                detail: err.message,
            }),
        }
    }
    out
}

fn classify_ir_rejection(
    host_tags: &[u16],
    has_alloc: bool,
    theta_count: usize,
    counted_loop_count: usize,
) -> FeRejectionReason {
    if has_alloc || host_tags.contains(&MIR_DROP) {
        return FeRejectionReason::UnsupportedHeapAlloc;
    }
    if host_tags.iter().any(|t| {
        matches!(
            *t,
            MIR_OPAQUE_TOP_SCALAR
                | MIR_OPAQUE_TOP_OPTION
                | MIR_OPAQUE_TOP_ADT
                | MIR_OPAQUE_TOP_BORROWED
                | MIR_OPAQUE_TOP_RANGE_CUR
                | MIR_OPAQUE_TOP_RANGE_END
        )
    }) {
        return FeRejectionReason::UnsupportedEnumMatch;
    }
    if host_tags
        .iter()
        .any(|t| matches!(*t, MIR_SHAPE_FOLD | MIR_OPAQUE_MISSING_RET))
    {
        return FeRejectionReason::UnsupportedControlFlow;
    }
    if counted_loop_count > 0 {
        return FeRejectionReason::HasCountedLoop;
    }
    if theta_count > 0 {
        return FeRejectionReason::UnsupportedControlFlow;
    }
    FeRejectionReason::UnsupportedForeignCall
}

fn classify_source_reason(
    src: &str,
    parse_failed: bool,
    theta_count: usize,
    counted_loop_count: usize,
) -> FeRejectionReason {
    if contains_word(src, "async")
        || contains_word(src, "unsafe")
        || contains_word(src, "extern")
        || src.contains("*const ")
        || src.contains("*mut ")
    {
        return FeRejectionReason::UnsupportedAsyncOrUnsafe;
    }
    if src.contains("Vec::")
        || src.contains("Box::")
        || src.contains("String::")
        || src.contains("HashMap::")
        || src.contains("BTreeMap::")
        || src.contains("vec![")
        || src.contains(".to_vec()")
        || src.contains(".to_owned()")
        || src.contains(".collect()")
    {
        return FeRejectionReason::UnsupportedHeapAlloc;
    }
    if has_closure_syntax(src) {
        return FeRejectionReason::UnsupportedClosure;
    }
    if contains_word(src, "dyn")
        || contains_word(src, "impl")
        || contains_word(src, "where")
        || src.contains("::default()")
        || src.contains(".into()")
        || src.contains("Iterator")
    {
        return FeRejectionReason::UnsupportedTraitDispatch;
    }
    if contains_word(src, "match")
        || src.contains("Some(")
        || src.contains("None")
        || src.contains("Ok(")
        || src.contains("Err(")
        || src.contains(".unwrap()")
        || src.contains(".expect(")
    {
        return FeRejectionReason::UnsupportedEnumMatch;
    }
    if src.contains("&str") || src.contains("-> Self") || has_generic_fn_params(src) {
        return FeRejectionReason::UnsupportedGenericOrType;
    }
    if parse_failed {
        return FeRejectionReason::ParseOrSyntaxError;
    }
    if counted_loop_count > 0 {
        return FeRejectionReason::HasCountedLoop;
    }
    if theta_count > 0 || contains_word(src, "loop") {
        return FeRejectionReason::UnsupportedControlFlow;
    }
    FeRejectionReason::UnsupportedForeignCall
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn word_boundary_at(bytes: &[u8], idx: usize, word: &[u8]) -> bool {
    let end = idx + word.len();
    end <= bytes.len()
        && &bytes[idx..end] == word
        && (idx == 0 || !is_ident_byte(bytes[idx - 1]))
        && (end == bytes.len() || !is_ident_byte(bytes[end]))
}

fn contains_word(hay: &str, word: &str) -> bool {
    let bytes = hay.as_bytes();
    let wbytes = word.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = hay[pos..].find(word) {
        let idx = pos + rel;
        if word_boundary_at(bytes, idx, wbytes) {
            return true;
        }
        pos = idx + 1;
    }
    false
}

fn has_closure_syntax(src: &str) -> bool {
    for comb in [
        ".map(",
        ".filter(",
        ".fold(",
        ".any(",
        ".all(",
        ".find(",
        ".position(",
    ] {
        if src.contains(comb) {
            return true;
        }
    }
    let bytes = src.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'|'
            && (i == 0 || bytes[i - 1] != b'|')
            && (i + 1 >= bytes.len() || bytes[i + 1] != b'|')
        {
            let prev = src[..i].trim_end();
            if prev.ends_with('(') || prev.ends_with('=') || prev.ends_with(',') {
                return true;
            }
        }
    }
    false
}

fn has_generic_fn_params(src: &str) -> bool {
    let Some(fn_pos) = src.find("fn ") else {
        return false;
    };
    let rest = &src[fn_pos + 3..];
    let Some(paren) = rest.find('(') else {
        return false;
    };
    rest[..paren].contains('<')
}

fn split_fn_items(src: &str) -> Vec<(String, String)> {
    let bytes = src.as_bytes();
    let mut items = Vec::new();
    let mut seen_names = BTreeSet::new();
    let mut i = 0usize;
    let mut depth = 0usize;

    while i < bytes.len() {
        i = skip_ws_and_comments(bytes, i);
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'"' {
            i = crate::fe::kernel_fe::shared::skip_quoted_str(bytes, i + 1);
            continue;
        }
        if depth == 0 && word_boundary_at(bytes, i, b"fn") {
            let start = find_item_start(bytes, i);
            let name =
                parse_ident_after_fn(bytes, i + 2).unwrap_or_else(|| format!("fn_{}", items.len()));
            if let Some(end) = find_fn_end(bytes, i + 2) {
                let mut unique = name.clone();
                if !seen_names.insert(unique.clone()) {
                    unique = format!("{name}_{}", items.len());
                    seen_names.insert(unique.clone());
                }
                items.push((unique, src[start..end].to_owned()));
                i = end;
                continue;
            }
            items.push((name, src[start..].to_owned()));
            break;
        }
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    items
}

fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut d = 1usize;
            while i + 1 < bytes.len() && d > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    d += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    d -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
        } else {
            break;
        }
    }
    i
}

fn find_item_start(bytes: &[u8], fn_pos: usize) -> usize {
    let mut line_start = fn_pos;
    while line_start > 0 && bytes[line_start - 1] != b'\n' {
        line_start -= 1;
    }
    line_start
}

fn parse_ident_after_fn(bytes: &[u8], mut i: usize) -> Option<String> {
    i = skip_ws_and_comments(bytes, i);
    let start = i;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    (i > start).then(|| String::from_utf8_lossy(&bytes[start..i]).into_owned())
}

fn find_fn_end(bytes: &[u8], mut i: usize) -> Option<usize> {
    let mut paren = 0usize;
    let mut angle = 0usize;
    while i < bytes.len() {
        i = skip_ws_and_comments(bytes, i);
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == b'"' {
            i = crate::fe::kernel_fe::shared::skip_quoted_str(bytes, i + 1);
            continue;
        }
        match bytes[i] {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b';' if paren == 0 && angle == 0 => return Some(i + 1),
            b'{' if paren == 0 => {
                let mut depth = 1usize;
                i += 1;
                while i < bytes.len() && depth > 0 {
                    i = skip_ws_and_comments(bytes, i);
                    if i >= bytes.len() {
                        return Some(bytes.len());
                    }
                    if bytes[i] == b'"' {
                        i = crate::fe::kernel_fe::shared::skip_quoted_str(bytes, i + 1);
                        continue;
                    }
                    match bytes[i] {
                        b'{' => depth += 1,
                        b'}' => depth -= 1,
                        _ => {}
                    }
                    i += 1;
                }
                return Some(i);
            }
            _ => {}
        }
        i += 1;
    }
    None
}
