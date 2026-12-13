//! Direct-to-metal `zero cargo` / `zero build` compilation bridge for Cubical-Agda-verified
//! bounded-delta representation transport kernels (`agda/ZeroDeltaBitTransport.agda`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::asm::x86_64::delta_bitpar::{
    STACK_MULTIWORD_MAX_N, emit_delta2_lcs_elf64, emit_delta3_edit_distance_elf64,
};
use crate::ir::util::sha256_hex;
use crate::opt::delta_transport::{
    DeltaInputCarrier, DeltaTransportKind, DeltaTransportSpec, classify_delta_transport_fn,
};

use super::bridge::BridgeFnSpec;
use super::discover::{CrateTree, DiscoveredFn};
use super::wrap_compile::CompiledKernel;

fn sanitize_sym(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if out.is_empty() {
        out.push_str("fn");
    }
    if out.len() > 40 {
        out.truncate(40);
    }
    out
}

fn build_delta_bridge_spec(
    df: &DiscoveredFn,
    spec: &DeltaTransportSpec,
    sym_name: &str,
) -> BridgeFnSpec {
    let (pa, pb) = (&spec.param_a, &spec.param_b);
    let is_str = matches!(spec.carrier, DeltaInputCarrier::Utf8StrChars)
        || df.params[0].ty.contains("str");
    let (a_bytes, b_bytes) = if is_str {
        (format!("{pa}.as_bytes()"), format!("{pb}.as_bytes()"))
    } else {
        (pa.clone(), pb.clone())
    };
    let ty_ref = if is_str { "&str" } else { "&[u8]" };
    let bridge_params = format!("{pa}: {ty_ref}, {pb}: {ty_ref}");
    let call_args = format!("{pa}, {pb}");
    let extern_decl = format!(
        "fn {sym_name}(a_ptr: *const u8, a_len: usize, b_ptr: *const u8, b_len: usize) -> usize;"
    );
    let raw_call = format!(
        "unsafe {{ {sym_name}({a_bytes}.as_ptr(), {a_bytes}.len(), {b_bytes}.as_ptr(), {b_bytes}.len()) }}"
    );
    let ret_expr = if spec.rust_ret_ty == "usize" {
        raw_call
    } else {
        format!("({raw_call}) as {}", spec.rust_ret_ty)
    };
    let size_cond = format!(
        "({a_bytes}.len().min({b_bytes}.len()) <= 64 || {a_bytes}.len().max({b_bytes}.len()) <= {STACK_MULTIWORD_MAX_N})"
    );
    let guard_bool = match spec.carrier {
        DeltaInputCarrier::Utf8StrChars => {
            format!("({pa}.is_ascii() && {pb}.is_ascii() && {size_cond})")
        }
        DeltaInputCarrier::ByteSlice => size_cond,
    };
    BridgeFnSpec {
        fn_name: df.fn_name.clone(),
        symbol_name: sym_name.to_owned(),
        extern_decl,
        call_args: call_args.clone(),
        ret_expr,
        rust_ret_ty: spec.rust_ret_ty.clone(),
        bridge_params,
        bridge_param_names: vec![pa.clone(), pb.clone()],
        hybrid_call_args: call_args,
        hybrid_guard: Some((format!("usize::from({guard_bool})"), 1)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: false,
        pair_struct: None,
        inline_binds: Vec::new(),
    }
}

/// Scans `tree.fns` for bounded-delta 2D DP functions (`Delta3` / `Delta2`) not yet compiled
/// by the MIR path, emitting Cubical-Agda-certified `x86_64` ELF64 bit-parallel kernels.
pub(super) fn compile_delta_transport_kernels(
    tree: &CrateTree,
    crate_hash16: &str,
    already_compiled: &BTreeMap<usize, ()>,
) -> Vec<CompiledKernel> {
    let mut out = Vec::new();
    for (df_idx, df) in tree.fns.iter().enumerate() {
        if already_compiled.contains_key(&df_idx) {
            continue;
        }
        let Some(spec) = classify_delta_transport_fn(tree, df) else {
            continue;
        };
        let key = format!("{crate_hash16}:delta:{}", df.qualified_mir_name);
        let h8 = &sha256_hex(key.as_bytes())[..8];
        let tag = match spec.kind {
            DeltaTransportKind::Delta3EditDistance => "delta3",
            DeltaTransportKind::Delta2Lcs => "delta2",
        };
        let sym_name = format!("__zero_{tag}_{h8}_{}", sanitize_sym(&df.fn_name));
        let emitted = match spec.kind {
            DeltaTransportKind::Delta3EditDistance => emit_delta3_edit_distance_elf64(&sym_name),
            DeltaTransportKind::Delta2Lcs => emit_delta2_lcs_elf64(&sym_name),
        };
        let Ok((elf_bytes, code_len)) = emitted else {
            continue;
        };
        let bridge_spec = build_delta_bridge_spec(df, &spec, &sym_name);
        out.push(CompiledKernel {
            df_idx,
            symbol_name: sym_name,
            elf_bytes,
            code_len,
            tcb_check_ns: 0,
            byte_tv_domain: spec.kind.tv_domain().to_owned(),
            witness_z3_ms: None,
            allow_inline_wrap: false,
            mask_cutoff: false,
            spec: bridge_spec,
        });
    }
    out
}
