//! Typed post-ELF epilogue classification and `d == 0` fast-exit analysis.

#![forbid(unsafe_code)]

use super::bridge::BridgeFnSpec;
use super::bridge_tokens::is_zero_d0_identity_body;
use super::type_alias::strip_ws;

/// Typed classification of the post-ELF Rust bridge wrapper epilogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostEpilogueKind {
    /// No post-ELF epilogue: keep `#[cold] #[inline(never)]` ShrinkWrapping, `zero_d0 = false`.
    None,
    /// Light sentinel/`Option`/`bool` wrapper around the ELF64 return (e.g. `Option<usize>`):
    /// keep `#[cold] #[inline(never)]` ShrinkWrapping so short-slice loops have zero spills,
    /// and `zero_d0 = false`.
    LightSentinelWrap,
    /// Single-scalar cast post-epilogue without struct return or FP `sqrt`/`div`
    /// (e.g. `i32 as f32`): keep `#[cold] #[inline(never)]` ShrinkWrapping on the ELF call stub
    /// while enabling `zero_d0` fast-exit for identity `f32` reductions.
    LightScalarCast,
    /// Multi-scalar struct return + FP normalization (`ZeroCos3` + `sqrt`/`div`):
    /// inline directly without cold hop and enable `zero_d0` fast-path.
    HeavyFloatPost,
}

impl PostEpilogueKind {
    /// Returns `true` when the fast-path ELF call stays inside a `#[cold] #[inline(never)]` stub.
    #[must_use]
    pub const fn uses_cold_shrink_wrap(self) -> bool {
        !matches!(self, Self::HeavyFloatPost)
    }

    /// Returns `true` when `d == 0` identity short-circuiting is enabled before the vector cutoff.
    #[must_use]
    pub const fn allows_zero_d0(self) -> bool {
        matches!(self, Self::LightScalarCast | Self::HeavyFloatPost)
    }

    /// Returns `true` when unsafe inline emission must materialize `spec.inline_binds` directly.
    #[must_use]
    pub const fn needs_inline_binds(self) -> bool {
        matches!(self, Self::HeavyFloatPost)
    }
}

/// Derives [`PostEpilogueKind`] strictly from `spec`'s typed return/epilogue structure.
#[must_use]
pub fn classify_post_epilogue(spec: &BridgeFnSpec) -> PostEpilogueKind {
    if !spec.has_post_epilogue {
        return PostEpilogueKind::None;
    }
    let ret = strip_ws(&spec.rust_ret_ty);
    if ret.starts_with("::core::option::Option<") || ret.starts_with("Option<") || ret == "bool" {
        return PostEpilogueKind::LightSentinelWrap;
    }
    if spec.pair_struct.is_some_and(|p| p.contains("ZeroCos3"))
        || spec.ret_expr.contains("_mm_sqrt_ss")
        || spec.ret_expr.contains(".sqrt()")
    {
        return PostEpilogueKind::HeavyFloatPost;
    }
    if ret == "f32" || ret == "f64" || spec.ret_expr.contains(" as f32") {
        PostEpilogueKind::LightScalarCast
    } else {
        PostEpilogueKind::LightSentinelWrap
    }
}

/// Returns `Some("0.0f32")` when `spec` enables `zero_d0` (`LightScalarCast` / `HeavyFloatPost`)
/// and `src` is an identity reduction returning `0.0` at `n == 0`.
#[must_use]
pub fn zero_d0_ret_expr(spec: &BridgeFnSpec, src: &str) -> Option<&'static str> {
    if !classify_post_epilogue(spec).allows_zero_d0() || spec.bound_ret_by_guard_len {
        return None;
    }
    if spec.pair_struct.is_some_and(|p| p.contains("ZeroCos3")) && spec.ret_expr.contains("0.0f32")
    {
        return Some("0.0f32");
    }
    if strip_ws(&spec.rust_ret_ty) != "f32" {
        return None;
    }
    is_zero_d0_identity_body(src).then_some("0.0f32")
}
