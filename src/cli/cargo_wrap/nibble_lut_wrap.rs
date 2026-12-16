//! Direct-to-metal `zero cargo` / `zero build` compilation bridge for Cubical-Agda-verified
//! 4-Bit Nibble-LUT 32-Lane FastScan Accumulation (`agda/ZeroNibbleLutTransport.agda`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::asm::x86_64::nibble_lut_accum::emit_nibble_lut32_accum_elf64;
use crate::ir::util::sha256_hex;
use crate::opt::nibble_lut_transport::{
    NibbleLutCarrier, NibbleLutTransportSpec, classify_nibble_lut_transport_fn,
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

fn build_nibble_lut_bridge_spec(
    df: &DiscoveredFn,
    spec: &NibbleLutTransportSpec,
    sym_name: &str,
) -> BridgeFnSpec {
    let (pl, pc) = (&spec.param_lut, &spec.param_codes);
    let extern_decl = format!(
        "fn {sym_name}(lut: *const u8, codes: *const u8, n_pairs: usize, out: *mut u32);"
    );
    match spec.carrier {
        NibbleLutCarrier::BlockSlicesReturn32 => {
            let bridge_params = format!("{pl}: &[[u8; 32]], {pc}: &[[u8; 32]]");
            let call_args = format!("&({pl})[..], &({pc})[..]");
            let ret_expr = format!(
                "{{ let mut __zout = [0u32; 32]; let __zn = {pl}.len().min({pc}.len()); \
                 unsafe {{ {sym_name}({pl}.as_ptr() as *const u8, {pc}.as_ptr() as *const u8, __zn, __zout.as_mut_ptr()); }} \
                 __zout }}"
            );
            let guard = format!(
                "usize::from(cfg!(target_feature = \"avx2\") && ({pl}).len() == ({pc}).len())"
            );
            BridgeFnSpec {
                fn_name: df.fn_name.clone(),
                symbol_name: sym_name.to_owned(),
                extern_decl,
                call_args: call_args.clone(),
                ret_expr,
                rust_ret_ty: "[u32; 32]".to_owned(),
                bridge_params,
                bridge_param_names: vec![pl.clone(), pc.clone()],
                hybrid_call_args: call_args,
                hybrid_guard: Some((guard, 1)),
                bound_ret_by_guard_len: false,
                has_post_epilogue: false,
                pair_struct: None,
                inline_binds: Vec::new(),
            }
        }
        NibbleLutCarrier::BlockSlicesMutOut => {
            let po = spec.param_out.as_deref().unwrap_or("out");
            let bridge_params = format!("{pl}: &[[u8; 32]], {pc}: &[[u8; 32]], {po}: &mut [u32]");
            let call_args = format!("&({pl})[..], &({pc})[..], &mut ({po})[..]");
            let ret_expr = format!(
                "{{ let __zn = {pl}.len().min({pc}.len()); \
                 unsafe {{ {sym_name}({pl}.as_ptr() as *const u8, {pc}.as_ptr() as *const u8, __zn, {po}.as_mut_ptr()); }} }}"
            );
            let guard = format!(
                "usize::from(cfg!(target_feature = \"avx2\") && ({pl}).len() == ({pc}).len() && ({po}).len() >= 32)"
            );
            BridgeFnSpec {
                fn_name: df.fn_name.clone(),
                symbol_name: sym_name.to_owned(),
                extern_decl,
                call_args: call_args.clone(),
                ret_expr,
                rust_ret_ty: "()".to_owned(),
                bridge_params,
                bridge_param_names: vec![pl.clone(), pc.clone(), po.to_owned()],
                hybrid_call_args: call_args,
                hybrid_guard: Some((guard, 1)),
                bound_ret_by_guard_len: false,
                has_post_epilogue: false,
                pair_struct: None,
                inline_binds: Vec::new(),
            }
        }
        NibbleLutCarrier::FlatByteSlicesMutOut => {
            let po = spec.param_out.as_deref().unwrap_or("out");
            let bridge_params = format!("{pl}: &[u8], {pc}: &[u8], {po}: &mut [u32]");
            let call_args = format!("{pl}, {pc}, &mut ({po})[..]");
            let ret_expr = format!(
                "{{ let __zn = {pl}.len().min({pc}.len()) >> 5; \
                 unsafe {{ {sym_name}({pl}.as_ptr(), {pc}.as_ptr(), __zn, {po}.as_mut_ptr()); }} }}"
            );
            let guard = format!(
                "usize::from(cfg!(target_feature = \"avx2\") && ({pl}).len() == ({pc}).len() && (({pl}).len() & 31) == 0 && ({po}).len() >= 32)"
            );
            BridgeFnSpec {
                fn_name: df.fn_name.clone(),
                symbol_name: sym_name.to_owned(),
                extern_decl,
                call_args: call_args.clone(),
                ret_expr,
                rust_ret_ty: "()".to_owned(),
                bridge_params,
                bridge_param_names: vec![pl.clone(), pc.clone(), po.to_owned()],
                hybrid_call_args: call_args,
                hybrid_guard: Some((guard, 1)),
                bound_ret_by_guard_len: false,
                has_post_epilogue: false,
                pair_struct: None,
                inline_binds: Vec::new(),
            }
        }
    }
}

/// Scans `tree.fns` for pure safe 4-bit Nibble-LUT 32-lane accumulators not yet compiled,
/// emitting Cubical-Agda-certified `x86_64` AVX2 `vpshufb` ELF64 kernels.
pub(super) fn compile_nibble_lut_transport_kernels(
    tree: &CrateTree,
    crate_hash16: &str,
    already_compiled: &BTreeMap<usize, ()>,
) -> Vec<CompiledKernel> {
    let mut out = Vec::new();
    for (df_idx, df) in tree.fns.iter().enumerate() {
        if already_compiled.contains_key(&df_idx) {
            continue;
        }
        let Some(spec) = classify_nibble_lut_transport_fn(tree, df) else {
            continue;
        };
        let key = format!("{crate_hash16}:niblut:{}:{}", df.qualified_mir_name, df_idx);
        let h8 = &sha256_hex(key.as_bytes())[..8];
        let sym_name = format!("__zero_niblut_{h8}_{}", sanitize_sym(&df.fn_name));
        let Ok((elf_bytes, code_len)) = emit_nibble_lut32_accum_elf64(&sym_name) else {
            continue;
        };
        let bridge_spec = build_nibble_lut_bridge_spec(df, &spec, &sym_name);
        out.push(CompiledKernel {
            df_idx,
            symbol_name: sym_name,
            elf_bytes,
            code_len,
            tcb_check_ns: 0,
            byte_tv_domain: spec.tv_domain().to_owned(),
            witness_z3_ms: None,
            allow_inline_wrap: false,
            mask_cutoff: false,
            spec: bridge_spec,
        });
    }
    out
}
