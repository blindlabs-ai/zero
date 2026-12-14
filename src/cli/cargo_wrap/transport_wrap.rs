//! Direct-to-metal `zero cargo` / `zero build` compilation bridge for Cubical-Agda-verified
//! Tropical `(max, +)` DP & Unaligned Affine Stream transports
//! (`agda/ZeroTropicalDpTransport.agda`, `agda/ZeroUnalignedAffineTransport.agda`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use crate::asm::x86_64::affine_stream::emit_unaligned_affine_f32_elf64;
use crate::asm::x86_64::tropical_dp::emit_tropical_max_plus_dp_elf64;
use crate::ir::util::sha256_hex;
use crate::opt::tropical_transport::{
    UnalignedAffineKind, find_tropical_dp_loops, find_unaligned_affine_streams,
};

use super::discover::CrateTree;
use super::splice::SpanSplice;

/// Compiled direct-to-metal span-transport kernel artifact.
pub(super) struct CompiledSpanKernel {
    pub(super) symbol_name: String,
    pub(super) elf_bytes: Vec<u8>,
    pub(super) splice: SpanSplice,
    pub(super) extra_splices: Vec<SpanSplice>,
}

fn orig_to_single_line(orig: &str) -> String {
    orig.lines()
        .map(|l| l.split("//").next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn pad_newlines(mut code: String, orig: &str) -> String {
    let orig_nl = orig.bytes().filter(|&b| b == b'\n').count();
    let cur_nl = code.bytes().filter(|&b| b == b'\n').count();
    if cur_nl < orig_nl {
        code.push_str(&"\n".repeat(orig_nl - cur_nl));
    }
    code
}

/// Scans `tree.files` for Tropical `(max, +)` DP loops and Unaligned Affine streams,
/// emitting standalone `x86_64` AVX2+FMA ELF64 `.o` artifacts and line-preserving `SpanSplice`s.
pub(super) fn compile_span_transport_kernels(
    tree: &CrateTree,
    crate_hash16: &str,
    forbid_unsafe: bool,
) -> Vec<CompiledSpanKernel> {
    if forbid_unsafe {
        return Vec::new();
    }
    let mut out = Vec::new();

    for (idx, m) in find_tropical_dp_loops(tree).into_iter().enumerate() {
        let key = format!("{crate_hash16}:tropical:{}:{idx}", m.file_idx);
        let h8 = &sha256_hex(key.as_bytes())[..8];
        let sym = format!("__zero_tropical_{h8}_{idx}");
        let Ok((elf_bytes, _code_len)) = emit_tropical_max_plus_dp_elf64(&sym) else {
            continue;
        };
        let orig_one_line = orig_to_single_line(&m.orig_text);
        let fallback_prefix = if m.elide_fill_span.is_some() {
            format!("({}).fill(0); ", m.cur_runs_expr)
        } else {
            String::new()
        };
        let body = format!(
            "{{ \
            #[repr(C)] struct __ZTp {{ prev_runs: *const u32, cur_runs: *mut u32, lut: *const f64, c_ins: f64, c_del: f64, key: u32, max_exp: u32, shift: u32, pad: u32 }} \
            unsafe extern \"C\" {{ fn {sym}(old: *const u32, prev: *const f64, cur: *mut f64, n: usize, p: *const __ZTp); }} \
            let __zn: usize = ({old}).len(); \
            let __zme_i32: i32 = {max_exp}; \
            let __z_ins: f64 = {c_ins}; \
            let __z_del: f64 = {c_del}; \
            let __z_base: f64 = {eq_base}; \
            if __zn > 0 && __zme_i32 >= 0 && __zme_i32 <= 64 && ({prev_s}).len() > __zn && ({cur_s}).len() > __zn && ({prev_r}).len() > __zn && ({cur_r}).len() > __zn && ({cur_s})[0].is_finite() && __z_ins.is_finite() && __z_del.is_finite() && __z_base.is_finite() {{ \
                let mut __z_lut = [0.0f64; 65]; \
                let mut __zk: i32 = 0; \
                while __zk <= __zme_i32 {{ __z_lut[__zk as usize] = __z_base.powi(__zk); __zk += 1; }} \
                let __zp = __ZTp {{ prev_runs: ({prev_r}).as_ptr(), cur_runs: ({cur_r}).as_mut_ptr(), lut: __z_lut.as_ptr(), c_ins: __z_ins, c_del: __z_del, key: ({key}) as u32, max_exp: __zme_i32 as u32, shift: {shift}u32, pad: 0 }}; \
                unsafe {{ {sym}(({old}).as_ptr() as *const u32, ({prev_s}).as_ptr(), ({cur_s}).as_mut_ptr(), __zn, &__zp); }} \
            }} else {{ {fb_pre}{orig} }} \
            }}",
            sym = sym,
            old = m.old_expr,
            prev_s = m.prev_scores_expr,
            cur_s = m.cur_scores_expr,
            prev_r = m.prev_runs_expr,
            cur_r = m.cur_runs_expr,
            key = m.key_expr,
            c_ins = m.c_ins_expr,
            c_del = m.c_del_expr,
            eq_base = m.eq_base_expr,
            max_exp = m.max_exp_expr,
            shift = m.run_shift,
            fb_pre = fallback_prefix,
            orig = orig_one_line,
        );
        let replacement = pad_newlines(body, &m.orig_text);
        let mut extra_splices = Vec::new();
        if let Some((fs, fe)) = m.elide_fill_span {
            let fill_orig = &tree.files[m.file_idx].source[fs..fe];
            extra_splices.push(SpanSplice {
                file_idx: m.file_idx,
                start: fs,
                end: fe,
                replacement: pad_newlines(String::new(), fill_orig),
            });
        }
        out.push(CompiledSpanKernel {
            symbol_name: sym,
            elf_bytes,
            splice: SpanSplice {
                file_idx: m.file_idx,
                start: m.replace_start,
                end: m.replace_end,
                replacement,
            },
            extra_splices,
        });
    }

    for (idx, m) in find_unaligned_affine_streams(tree).into_iter().enumerate() {
        let key = format!("{crate_hash16}:affine:{}:{idx}", m.file_idx);
        let h8 = &sha256_hex(key.as_bytes())[..8];
        let sym = format!("__zero_affine_{h8}_{idx}");
        let Ok((elf_bytes, _code_len)) = emit_unaligned_affine_f32_elf64(&sym) else {
            continue;
        };
        let orig_one_line = orig_to_single_line(&m.orig_text);
        let body = match m.kind {
            UnalignedAffineKind::InPlaceWeightedMean { c_expr, norm_expr } => format!(
                "{{ \
                unsafe extern \"C\" {{ fn {sym}(dst: *mut u8, a: *const u8, b: *const u8, n: usize, alpha: f32, beta: f32); }} \
                let __zc: f32 = {c}; \
                let __znorm: f32 = {norm}; \
                let __zc1: f32 = __zc + 1.0f32; \
                let __zn: usize = ({a}).len(); \
                if std::mem::size_of::<Self::VectorCodec>() == 4 && __zn >= 8 && __zn == ({b}).len() && ({a}).as_bytes().len() == __zn * 4 && ({b}).as_bytes().len() == __zn * 4 && __zc.is_finite() && __zc1.is_finite() && __zc1 != 0.0 && __znorm.is_finite() && __znorm != 0.0 {{ \
                    let __za: f32 = __zc / __zc1; \
                    let __zb: f32 = 1.0f32 / (__znorm * __zc1); \
                    let __zb_ptr: *const u8 = ({b}).as_ptr(); \
                    if let std::borrow::Cow::Owned(ref mut __zdst) = {a} {{ \
                        let __zp = __zdst.as_mut_ptr(); \
                        unsafe {{ {sym}(__zp, __zp as *const u8, __zb_ptr, __zn, __za, __zb); }} \
                    }} else {{ \
                        let mut __zdst = vec![0u8; __zn * 4]; \
                        unsafe {{ {sym}(__zdst.as_mut_ptr(), ({a}).as_ptr(), __zb_ptr, __zn, __za, __zb); }} \
                        {a} = std::borrow::Cow::Owned(__zdst); \
                    }} \
                }} else {{ {orig} }} \
                }}",
                sym = sym,
                a = m.a_expr,
                b = m.b_expr,
                c = c_expr,
                norm = norm_expr,
                orig = orig_one_line,
            ),
            UnalignedAffineKind::AllocDifference { out_binding } => {
                let out_var = out_binding
                    .strip_prefix("let ")
                    .unwrap_or(&out_binding)
                    .trim_start_matches("mut ")
                    .split(':')
                    .next()
                    .unwrap_or(&out_binding)
                    .trim();
                format!(
                    "{out_bind} = {{ \
                unsafe extern \"C\" {{ fn {sym}(dst: *mut u8, a: *const u8, b: *const u8, n: usize, alpha: f32, beta: f32); }} \
                let __zn: usize = ({a}).len(); \
                if __zn >= 8 && __zn == ({b}).len() && ({a}).as_bytes().len() == __zn * 4 && ({b}).as_bytes().len() == __zn * 4 {{ \
                    let mut __zdst = vec![0u8; __zn * 4]; \
                    unsafe {{ {sym}(__zdst.as_mut_ptr(), ({a}).as_ptr(), ({b}).as_ptr(), __zn, 1.0f32, -1.0f32); }} \
                    std::borrow::Cow::Owned(__zdst) \
                }} else {{ {orig} {out_var} }} \
                }};",
                    out_bind = out_binding,
                    sym = sym,
                    a = m.a_expr,
                    b = m.b_expr,
                    orig = orig_one_line,
                    out_var = out_var,
                )
            }
        };
        let replacement = pad_newlines(body, &m.orig_text);
        out.push(CompiledSpanKernel {
            symbol_name: sym,
            elf_bytes,
            splice: SpanSplice {
                file_idx: m.file_idx,
                start: m.replace_start,
                end: m.replace_end,
                replacement,
            },
            extra_splices: Vec::new(),
        });
    }

    out
}

/// Fast `< 0.2 ms` directory pre-check for non-primary dependency crates in `args.rs`.
#[must_use]
pub(super) fn crate_root_has_fast_transport_hint(input_rs: &Path) -> bool {
    let Some(dir) = input_rs.parent() else {
        return false;
    };
    scan_dir_for_hint(dir, 0)
}

fn scan_dir_for_hint(dir: &Path, depth: usize) -> bool {
    if depth > 3 {
        return false;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if scan_dir_for_hint(&p, depth + 1) {
                return true;
            }
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs")
            && let Ok(text) = fs::read_to_string(&p)
            && crate::opt::tropical_transport::file_has_fast_transport_hint(&text)
        {
            return true;
        }
    }
    false
}
