// Copyright 2026 BlindLabs
//! Fail-closed parser for Rust `#[optimize(speed|size|none)]` attributes.
//!
//! Shared by both strict (`parse_rust_module`) and permissive
//! (`parse_rust_fn_permissive_with_consts`) `kernel_fe` entrypoints so
//! `OptHint` contracts stay consistent across both frontend dialects.

#![forbid(unsafe_code)]

use crate::fe::FrontendError;
use crate::ir::OptHint;

use super::lexer::{Cur, Tok};

/// Parses and consumes leading outer/inner attributes and `pub(...)` visibility
/// specifiers, returning the last outer `#[optimize(speed|size|none)]` hint.
///
/// Fails closed on empty `#[optimize()]`, unknown modes, or malformed syntax
/// such as `#[optimize]`, `#[optimize = "speed"]`, or trailing tokens inside
/// the attribute brackets.
pub(super) fn parse_attrs_and_vis_with_opt(c: &mut Cur<'_>) -> Result<OptHint, FrontendError> {
    let mut hint = OptHint::Default;
    loop {
        if c.at_s("#") {
            let parsed = parse_one_attr(c)?;
            if let Some(h) = parsed {
                hint = h;
            }
        } else if c.eat_k("pub") {
            if c.eat_s("(") {
                c.skip_bal("(", ")");
            }
        } else {
            break;
        }
    }
    Ok(hint)
}

fn parse_one_attr(c: &mut Cur<'_>) -> Result<Option<OptHint>, FrontendError> {
    let _ = c.eat_s("#");
    let is_inner = c.eat_s("!");
    if !c.eat_s("[") {
        return Ok(None);
    }
    if is_inner {
        c.skip_bal("[", "]");
        return Ok(None);
    }
    let is_optimize = matches!(c.peek(), Some(Tok::Id(name)) if name == "optimize");
    if !is_optimize {
        c.skip_bal("[", "]");
        return Ok(None);
    }
    c.pos += 1;
    if !c.eat_s("(") {
        return Err(FrontendError::new(
            "malformed `#[optimize]` attribute; expected `#[optimize(speed|size|none)]`",
        ));
    }
    let inner = c.collect_balanced("(", ")");
    if !c.eat_s("]") {
        return Err(FrontendError::new(
            "malformed `#[optimize(...)]` attribute; expected closing `]`",
        ));
    }
    let mode = match inner.as_slice() {
        [Tok::Id(m)] if m == "speed" => OptHint::Speed,
        [Tok::Id(m)] if m == "size" => OptHint::Size,
        [Tok::Id(m)] if m == "none" => OptHint::None,
        [] => {
            return Err(FrontendError::new(
                "empty `#[optimize()]` attribute; expected `speed`, `size`, or `none`",
            ));
        }
        _ => {
            return Err(FrontendError::new(
                "invalid `#[optimize(...)]` mode; expected `speed`, `size`, or `none`",
            ));
        }
    };
    Ok(Some(mode))
}
