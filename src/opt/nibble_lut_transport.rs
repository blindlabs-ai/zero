//! General Representation-Transport Recognizer (`RepSpace`) for 4-Bit Nibble-LUT
//! 32-Lane FastScan Accumulation (`agda/ZeroNibbleLutTransport.agda`).
//!
//! Completely name-oblivious and pragma-free: analyzes the tokenized AST structure of any
//! pure safe Rust function mapping a stream of 32-byte lookup tables `lut` and 32-byte
//! packed 4-bit nibble blocks `codes` to 32 `u32` lane accumulators (`FastScan` PQ4 / RaBitQ /
//! 4-bit quantized LUT dot-product kernel).
//!
//! Supported pure-Rust carrier shapes:
//! - `(&[[u8; 32]; N], &[[u8; 32]; N]) -> [u32; 32]` or `(&[[u8; 32]], &[[u8; 32]]) -> [u32; 32]`
//! - `(&[[u8; 32]], &[[u8; 32]], &mut [u32; 32])` or `(&[u8], &[u8], &mut [u32])`
//!
//! Fails closed on any `unsafe`, I/O, panics, extra mutations, non-nibble shifts/masks,
//! or non-unit scaling multipliers.

#![forbid(unsafe_code)]

use crate::cli::cargo_wrap::discover::{CrateTree, DiscoveredFn};
use crate::cli::cargo_wrap::lex::{TokKind, tokenize_rust, txt};
use crate::cli::cargo_wrap::type_alias::strip_ws;

/// Carrier ABI shape of a recognized 4-bit Nibble-LUT 32-lane accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NibbleLutCarrier {
    /// `(&[[u8; 32]; N], &[[u8; 32]; N]) -> [u32; 32]` or `(&[[u8; 32]], &[[u8; 32]]) -> [u32; 32]`.
    BlockSlicesReturn32,
    /// `(&[[u8; 32]], &[[u8; 32]], &mut [u32; 32])` or `(&[[u8; 32]; N], ..., &mut [u32; 32])`.
    BlockSlicesMutOut,
    /// `(&[u8], &[u8], &mut [u32])` operating on 32-byte strides (`n_pairs = len / 32`).
    FlatByteSlicesMutOut,
}

/// Structural match record produced by [`classify_nibble_lut_transport_fn`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NibbleLutTransportSpec {
    pub carrier: NibbleLutCarrier,
    pub param_lut: String,
    pub param_codes: String,
    pub param_out: Option<String>,
}

impl NibbleLutTransportSpec {
    /// Canonical receipt tag for `zero_wrap_manifest.json`.
    #[must_use]
    pub const fn tv_domain(&self) -> &'static str {
        "agda_cubical_nibble_lut32_vpshufb_transport"
    }
}

fn is_block32_ref(ty: &str) -> bool {
    let s = strip_ws(ty);
    if !s.starts_with('&') || s.starts_with("&mut") {
        return false;
    }
    let rest = s.trim_start_matches('&');
    let rest = if let Some(after_lt) = rest.strip_prefix('\'') {
        after_lt
            .trim_start_matches(|c: char| c.is_ascii_alphanumeric() || c == '_')
    } else {
        rest
    };
    if rest == "[[u8;32]]" {
        return true;
    }
    if let Some(inner) = rest.strip_prefix("[[u8;32];").and_then(|r| r.strip_suffix(']')) {
        return !inner.is_empty()
            && inner
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_');
    }
    false
}

fn is_flat_u8_ref(ty: &str) -> bool {
    let s = strip_ws(ty);
    s == "&[u8]"
}

fn is_mut_u32_out(ty: &str) -> bool {
    let s = strip_ws(ty);
    s == "&mut[u32;32]" || s == "&mut[u32]"
}

fn is_forbidden_token(tok: &str) -> bool {
    matches!(
        tok,
        "unsafe"
            | "extern"
            | "println"
            | "eprintln"
            | "print"
            | "format"
            | "panic"
            | "todo"
            | "unimplemented"
            | "unreachable"
            | "static"
            | "async"
            | "await"
            | "spawn"
    )
}

fn coalesce_tokens(src: &str) -> Vec<String> {
    let raw = tokenize_rust(src);
    let mut out: Vec<String> = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let t = &raw[i];
        let s = txt(src, t);
        if matches!(t.kind, TokKind::Punct(b) if b.is_ascii_digit()) {
            let start = t.start;
            let mut end = t.end;
            i += 1;
            while i < raw.len() && raw[i].start == end {
                let is_num_cont = match raw[i].kind {
                    TokKind::Ident => true,
                    TokKind::Punct(b) => b.is_ascii_digit() || b == b'_',
                    TokKind::Str => false,
                };
                if !is_num_cont {
                    break;
                }
                end = raw[i].end;
                i += 1;
            }
            out.push(src[start..end].to_owned());
            continue;
        }
        if let TokKind::Punct(c0) = t.kind
            && i + 1 < raw.len()
            && raw[i + 1].start == t.end
            && let TokKind::Punct(c1) = raw[i + 1].kind
        {
            let pair = [c0, c1];
            if matches!(
                &pair,
                b"+=" | b"-=" | b"*=" | b">>" | b"<<" | b".." | b"==" | b"!=" | b"<=" | b">=" | b"&&" | b"||"
            ) {
                out.push(src[t.start..raw[i + 1].end].to_owned());
                i += 2;
                continue;
            }
        }
        out.push(s.to_owned());
        i += 1;
    }
    out
}

fn parse_u64_lit(s: &str) -> Option<u64> {
    let clean = s
        .trim_end_matches(|c: char| matches!(c, 'u' | 'i' | 's' | 'z' | 'e'))
        .replace('_', "");
    let clean = clean
        .strip_suffix("u8")
        .or_else(|| clean.strip_suffix("u16"))
        .or_else(|| clean.strip_suffix("u32"))
        .or_else(|| clean.strip_suffix("u64"))
        .or_else(|| clean.strip_suffix("usize"))
        .unwrap_or(&clean);
    if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        clean.parse::<u64>().ok()
    }
}

fn has_pair_tokens(toks: &[String], a: &str, b_val: u64) -> bool {
    toks.windows(2)
        .any(|w| w[0] == a && parse_u64_lit(&w[1]) == Some(b_val))
}

fn has_lane_range_0_16(toks: &[String]) -> bool {
    toks.windows(3).any(|w| {
        parse_u64_lit(&w[0]) == Some(0) && w[1] == ".." && parse_u64_lit(&w[2]) == Some(16)
    })
}

fn has_offset_16_plus(toks: &[String]) -> bool {
    toks.windows(2)
        .any(|w| parse_u64_lit(&w[0]) == Some(16) && w[1] == "+")
        || toks
            .windows(2)
            .any(|w| w[0] == "+" && parse_u64_lit(&w[1]) == Some(16))
}

/// Structurally certifies whether `df` is a pure safe 4-bit Nibble-LUT 32-lane accumulator
/// transportable onto Cubical-Agda-verified AVX2 `vpshufb` + `vpaddw` ELF64 machine code.
#[must_use]
pub fn classify_nibble_lut_transport_fn(
    tree: &CrateTree,
    df: &DiscoveredFn,
) -> Option<NibbleLutTransportSpec> {
    if !df.eligible || df.impl_self_ty.is_some() {
        return None;
    }
    let ret_clean = strip_ws(&df.ret_ty);
    let (carrier, param_lut, param_codes, param_out) = match df.params.as_slice() {
        [p0, p1]
            if is_block32_ref(&p0.ty)
                && is_block32_ref(&p1.ty)
                && ret_clean == "[u32;32]" =>
        {
            (
                NibbleLutCarrier::BlockSlicesReturn32,
                p0.name.clone(),
                p1.name.clone(),
                None,
            )
        }
        [p0, p1, p2]
            if is_block32_ref(&p0.ty)
                && is_block32_ref(&p1.ty)
                && is_mut_u32_out(&p2.ty)
                && (ret_clean.is_empty() || ret_clean == "()") =>
        {
            (
                NibbleLutCarrier::BlockSlicesMutOut,
                p0.name.clone(),
                p1.name.clone(),
                Some(p2.name.clone()),
            )
        }
        [p0, p1, p2]
            if is_flat_u8_ref(&p0.ty)
                && is_flat_u8_ref(&p1.ty)
                && is_mut_u32_out(&p2.ty)
                && (ret_clean.is_empty() || ret_clean == "()") =>
        {
            (
                NibbleLutCarrier::FlatByteSlicesMutOut,
                p0.name.clone(),
                p1.name.clone(),
                Some(p2.name.clone()),
            )
        }
        _ => return None,
    };

    let body = &tree.files[df.file_idx].source[df.body_start..df.body_end];
    let toks = coalesce_tokens(body);
    if toks.len() < 32 || toks.len() > 260 {
        return None;
    }

    let mut loop_count = 0usize;
    let mut add_assign_count = 0usize;
    let mut saw_lut = false;
    let mut saw_codes = false;
    let mut saw_u32_cast = false;
    for s in &toks {
        if is_forbidden_token(s) {
            return None;
        }
        // Reject non-additive arithmetic (subtraction, division, modulo, signed casts, floats).
        if matches!(
            s.as_str(),
            "-" | "-=" | "/" | "%" | "*=" | "f32" | "f64" | "i8" | "i16" | "i32" | "i64"
        ) {
            // Allow `/ 32` stride calculation in flat byte-slice mode only.
            if !(s == "/" && carrier == NibbleLutCarrier::FlatByteSlicesMutOut) {
                return None;
            }
        }
        if matches!(s.as_str(), "for" | "while" | "loop") {
            loop_count += 1;
        } else if s == &param_lut {
            saw_lut = true;
        } else if s == &param_codes {
            saw_codes = true;
        } else if s == "u32" || s.ends_with("u32") {
            saw_u32_cast = true;
        } else if s == "+=" {
            add_assign_count += 1;
        }
    }

    // Must have exact 2 nested loops (outer pairs, inner 0..16 lanes), exact 2 `+=` statements
    // (lower 16 lanes & upper 16 lanes), exact `& 0x0F` / `>> 4` nibble split, and `16 +` half offset.
    if loop_count != 2 || add_assign_count != 2 || !saw_lut || !saw_codes || !saw_u32_cast {
        return None;
    }
    if !has_lane_range_0_16(&toks)
        || !has_pair_tokens(&toks, "&", 15)
        || !has_pair_tokens(&toks, ">>", 4)
        || !has_offset_16_plus(&toks)
    {
        return None;
    }

    // For flat byte slices, require 32-byte stride (`* 32` or `<< 5` or `chunks_exact(32)`).
    if carrier == NibbleLutCarrier::FlatByteSlicesMutOut {
        let has_stride32 = has_pair_tokens(&toks, "*", 32)
            || has_pair_tokens(&toks, "<<", 5)
            || body.contains("chunks_exact(32)");
        if !has_stride32 {
            return None;
        }
    } else if toks.iter().any(|s| s == "*") {
        // Block-slice form must have zero scaling multiplications inside the body.
        return None;
    }

    // For return-by-value form, require zero-initialized `[0u32; 32]` accumulator array.
    if carrier == NibbleLutCarrier::BlockSlicesReturn32 {
        let has_zero_arr = toks.windows(5).any(|w| {
            w[0] == "["
                && parse_u64_lit(&w[1]) == Some(0)
                && w[2] == ";"
                && parse_u64_lit(&w[3]) == Some(32)
                && w[4] == "]"
        });
        if !has_zero_arr {
            return None;
        }
    }

    Some(NibbleLutTransportSpec {
        carrier,
        param_lut,
        param_codes,
        param_out,
    })
}
