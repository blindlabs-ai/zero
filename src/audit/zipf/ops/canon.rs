//! Canonical blocker template normalization for Zipfian histogram grouping.

use crate::audit::catalyze::BlockerKind;

use super::super::consts::{CANONICAL_RULES, REJECT_STAGES, STAGE_PREFIXES};

fn strip_stage_and_fn(detail: &str) -> &str {
    let mut s = detail.trim();
    for pfx in STAGE_PREFIXES {
        if let Some(rest) = s.strip_prefix(pfx) {
            s = rest.trim_start();
            break;
        }
    }
    for stage in REJECT_STAGES {
        if let Some(rest) = s.strip_prefix(stage) {
            if let Some((_, rhs)) = rest.split_once(": ") {
                return rhs.trim();
            }
        }
    }
    s
}

fn parse_over_pair(s: &str, tag: &str, out_prefix: &str) -> Option<String> {
    let (_, rest) = s.split_once(tag)?;
    let pair = rest.split(',').next().unwrap_or("").trim();
    let (peak_s, max_s) = pair.split_once('/')?;
    let (peak, max) = (peak_s.parse::<u32>().ok()?, max_s.parse::<u32>().ok()?);
    (peak > max).then(|| format!("{out_prefix}_{max}"))
}

fn parse_register_spill_template(s: &str) -> Option<String> {
    if !s.contains("gprs ") {
        return None;
    }
    parse_over_pair(s, "gprs ", "gprs_over")
        .or_else(|| parse_over_pair(s, "vecs ", "vecs_over"))
        .or_else(|| Some("register_spill".to_owned()))
}

fn slugify_template(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some((_, rhs)) = s.split_once("TCB refinement failure at node ") {
        s = rhs.split_once(": ").map_or(s, |(_, inner)| inner.trim());
    } else if let Some((_, inner)) = s.split_once("malformed binary/IR: ") {
        s = inner.trim();
    }
    let (mut out, mut prev_us, mut in_bt) = (String::new(), false, false);
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '`' {
            in_bt = !in_bt;
            continue;
        }
        if in_bt {
            continue;
        }
        if ch.is_ascii_digit() {
            while chars
                .peek()
                .is_some_and(|c| c.is_ascii_digit() || *c == 'x')
            {
                let _ = chars.next();
            }
            continue;
        }
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
        if out.len() >= 48 {
            break;
        }
    }
    while out.ends_with('_') {
        let _ = out.pop();
    }
    if out.is_empty() {
        "other".to_owned()
    } else {
        out
    }
}

/// Canonicalizes a `BlockerEntry` into `(kind_code, template_name)` for Zipf aggregation.
#[must_use]
pub(crate) fn canonicalize_blocker(kind: BlockerKind, detail: &str) -> (String, String) {
    let kind_str = kind.code().to_owned();
    let body = strip_stage_and_fn(detail);
    if kind == BlockerKind::SafetyLint {
        if let Some((lint_code, _)) = body.split_once(':') {
            let trimmed = lint_code.trim();
            if !trimmed.is_empty() {
                return (kind_str, trimmed.to_owned());
            }
        }
    }
    for (needle, tmpl) in CANONICAL_RULES {
        if body.contains(needle) {
            return (kind_str, (*tmpl).to_owned());
        }
    }
    if let Some(spill) = parse_register_spill_template(body) {
        return (kind_str, spill);
    }
    (kind_str, slugify_template(body))
}
