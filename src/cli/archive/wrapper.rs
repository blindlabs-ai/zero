//! Zero-copy Rust FFI wrapper and JSON manifest generators for `zero emit-archive`.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

use crate::audit::catalyze::json_escape;
use crate::ir::{BufAccess, ElemTy, RegClass};

use super::{EmitArchiveConfig, KernelEntry};

fn abi_ty(ty: ElemTy) -> &'static str {
    match ty {
        ElemTy::Bool => "u8",
        ElemTy::Ptr | ElemTy::MemToken => "u64",
        _ => ty.rust_name(),
    }
}

fn cast_ret(v: &str, ty: ElemTy) -> String {
    match ty {
        ElemTy::Bool => format!("({v} & 1) != 0"),
        ElemTy::F32 => format!("f32::from_bits({v} as u32)"),
        _ => format!("({v} as {})", ty.rust_name()),
    }
}

fn parse_sig_param_tys(fallback: &str) -> Vec<(String, String)> {
    let Some(fn_pos) = fallback.find("fn ") else {
        return Vec::new();
    };
    let rest = &fallback[fn_pos..];
    let Some(open) = rest.find('(') else {
        return Vec::new();
    };
    let mut depth = 0usize;
    let mut close = None;
    for (i, b) in rest[open..].bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close_idx) = close else {
        return Vec::new();
    };
    rest[open + 1..close_idx]
        .split(',')
        .filter_map(|part| {
            let (name, ty_s) = part.split_once(':')?;
            let clean_name = name.trim().trim_start_matches("mut ").trim().to_owned();
            let clean_ty: String = ty_s.chars().filter(|c| !c.is_whitespace()).collect();
            Some((clean_name, clean_ty))
        })
        .collect()
}

fn wrapper_param_ty(
    sig_tys: &[(String, String)],
    param_idx: usize,
    name: &str,
    ty: ElemTy,
) -> &'static str {
    let matched = sig_tys
        .iter()
        .find(|(n, _)| n == name)
        .or_else(|| sig_tys.get(param_idx))
        .map(|(_, t)| t.as_str());
    match (ty, matched) {
        (ElemTy::U64, Some("usize")) => "usize",
        (ElemTy::I64, Some("isize")) => "isize",
        _ => ty.rust_name(),
    }
}

pub(super) fn gen_wrapper(lib: &str, entries: &[KernelEntry]) -> Result<String, String> {
    macro_rules! pushf {
        ($s:expr, $($t:tt)*) => {{ if !$s.is_empty() { $s.push_str(", "); } let _ = write!($s, $($t)*); }};
    }
    let ptm = [("*const", "as_ptr"), ("*mut", "as_mut_ptr")];
    let (mut ext, mut fns, mut fallback_stubs) = (String::new(), String::new(), String::new());
    let (mut needs_gpr_pair, mut needs_f32_pair) = (false, false);
    let whole_mod = entries.iter().any(|e| e.meta.whole_module);
    let total_calls: usize = entries.iter().map(|e| e.meta.calls_eliminated).sum();
    let all_alive = !entries.is_empty() && entries.iter().all(|e| e.meta.alive_slice_verified);
    for e in entries {
        let (f, lf) = (&e.func, &e.lowered);
        let [mut decls, mut args, mut rps] = [const { String::new() }; 3];
        for (bid, b) in f.bufs.iter().enumerate() {
            let im = matches!(b.access, BufAccess::MutNoAlias);
            let idyn = lf.buf_dyn_len.get(bid).copied().unwrap_or(false);
            let bn = &b.name;
            if lf.reg_map.buf_regs.contains_key(&(bid as u8)) {
                let (pt, mt) = ptm[im as usize];
                let ty = abi_ty(b.elem_ty);
                pushf!(decls, "b_{bn}: {pt} {ty}");
                if ty == b.elem_ty.rust_name() {
                    pushf!(args, "{bn}.{mt}()");
                } else {
                    pushf!(args, "{bn}.{mt}() as {pt} {ty}");
                }
            }
            if idyn {
                pushf!(decls, "l_{bn}: u64");
                pushf!(args, "{bn}.len() as u64");
            }
        }
        let sig_tys = parse_sig_param_tys(&e.fallback);
        let (sym, mut si) = (&e.meta.symbol_name, 0usize);
        for (p_idx, p) in f.params.iter().enumerate() {
            if let Some(bid) = p.buf {
                let b = f.bufs.get(usize::from(bid)).ok_or("missing buf")?;
                let mr = ["&", "&mut "][matches!(b.access, BufAccess::MutNoAlias) as usize];
                let (el, bn) = (b.elem_ty.rust_name(), &b.name);
                let suf = b.known_len().map_or_else(String::new, |n| format!("; {n}"));
                pushf!(rps, "{bn}: {mr}[{el}{suf}]");
                continue;
            }
            if p.ty.is_mem_token() {
                continue;
            }
            let (pn, ty) = (&p.name, abi_ty(p.ty));
            let wrap_ty = wrapper_param_ty(&sig_tys, p_idx, pn, p.ty);
            pushf!(rps, "{pn}: {wrap_ty}");
            if lf
                .scalar_param_regs
                .get(si)
                .is_some_and(|r| matches!(r.class, RegClass::Gpr | RegClass::Vec))
            {
                pushf!(decls, "s_{pn}: {ty}");
                if p.ty == ElemTy::Bool {
                    pushf!(args, "u8::from({pn})");
                } else if p.ty == ElemTy::F32 {
                    pushf!(args, "{pn}");
                } else {
                    pushf!(args, "{pn} as {ty}");
                }
            }
            si += 1;
        }
        let call = format!("unsafe {{ {sym}({args}) }}");
        let (rc, rr, ev) = match f.return_tys.as_slice() {
            [] => (String::new(), String::new(), format!("{call};")),
            [t] => (
                format!(" -> {}", abi_ty(*t)),
                format!(" -> {}", t.rust_name()),
                if *t == ElemTy::Bool {
                    format!("({call} & 1) != 0")
                } else {
                    call
                },
            ),
            [ElemTy::F32, ElemTy::F32] => {
                needs_f32_pair = true;
                (
                    " -> ZeroRetF32Pair".into(),
                    " -> (f32, f32)".into(),
                    format!("let _r = {call}; (_r.0, _r.1)"),
                )
            }
            [a, b] if *a != ElemTy::F32 && *b != ElemTy::F32 => {
                needs_gpr_pair = true;
                (
                    " -> ZeroRetPair".into(),
                    format!(" -> ({}, {})", a.rust_name(), b.rust_name()),
                    format!(
                        "let _r = {call}; ({}, {})",
                        cast_ret("_r.0", *a),
                        cast_ret("_r.1", *b)
                    ),
                )
            }
            [_, _] => return Err("unsupported mixed float/int 2-return tuple".into()),
            _ => return Err("unsupported >2 return tuple".into()),
        };
        let _ = writeln!(ext, "        fn {sym}({decls}){rc};");
        let _ = writeln!(
            fns,
            "    #[inline]\n    pub fn {}({rps}){rr} {{\n        {ev}\n    }}",
            e.meta.fn_name
        );
        if e.fallback.trim().is_empty() {
            let _ = writeln!(
                fallback_stubs,
                "    pub fn {}({rps}){rr} {{\n        compile_error!(\"whole-module IR-only kernel `{}` requires x86_64 avx2\");\n    }}",
                e.meta.fn_name, e.meta.fn_name
            );
        }
    }
    let mut pair = String::new();
    if needs_gpr_pair {
        pair.push_str("    #[repr(C)]\n    pub(super) struct ZeroRetPair(u64, u64);\n");
    }
    if needs_f32_pair {
        pair.push_str("    #[repr(C)]\n    pub(super) struct ZeroRetF32Pair(f32, f32);\n");
    }
    let wm_hdr = if whole_mod {
        format!(
            "// whole_module=true calls_eliminated={total_calls} alive_slice_verified={all_alive}\n"
        )
    } else {
        String::new()
    };
    let mut out = format!(
        "// Generated by `zero emit-archive`.\n{wm_hdr}\
         #[cfg(all(target_arch = \"x86_64\", target_feature = \"avx2\"))]\nmod imp {{\n{pair}\
         \x20   #[link(name = \"{lib}\", kind = \"static\")]\n    unsafe extern \"C\" {{\n{ext}    }}\n\n{fns}}}\n\n\
         #[cfg(not(all(target_arch = \"x86_64\", target_feature = \"avx2\")))]\nmod imp {{\n"
    );
    let cs: BTreeSet<_> = entries
        .iter()
        .flat_map(|e| e.consts.lines())
        .filter(|l| !l.is_empty())
        .collect();
    let helpers: BTreeSet<_> = entries
        .iter()
        .flat_map(|e| e.helper_fallbacks.iter().map(String::as_str))
        .filter(|s| !s.trim().is_empty())
        .collect();
    for l in cs
        .into_iter()
        .chain(helpers.into_iter().flat_map(str::lines))
        .chain(entries.iter().flat_map(|e| e.fallback.lines()))
        .chain(fallback_stubs.lines())
    {
        let _ = writeln!(out, "    {l}");
    }
    out.push_str("}\n\npub use self::imp::*;\n");
    Ok(out)
}

pub(super) fn gen_manifest(
    cfg: &EmitArchiveConfig,
    ar: &Path,
    wr: &Path,
    sha: &str,
    entries: &[KernelEntry],
) -> String {
    let j = json_escape;
    let whole_mod = entries.iter().any(|e| e.meta.whole_module);
    let total_calls: usize = entries.iter().map(|e| e.meta.calls_eliminated).sum();
    let mut out = format!(
        "{{\"lib_name\":{},\"archive_path\":{},\"wrapper_path\":{},\"archive_sha256\":{},\
         \"tv_verified\":{},\"whole_module\":{},\"calls_eliminated\":{},\"kernels\":[",
        j(&cfg.lib_name),
        j(&ar.to_string_lossy()),
        j(&wr.to_string_lossy()),
        j(sha),
        cfg.verify_tv,
        whole_mod,
        total_calls
    );
    for (idx, e) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let m = &e.meta;
        let z3 = m.z3_ms.map_or_else(|| "null".into(), |v| v.to_string());
        let _ = write!(
            out,
            "{{\"fn_name\":{},\"symbol_name\":{},\"elf_sha256\":{},\"elf_bytes\":{},\
             \"code_len\":{},\"const_pool_len\":{},\"direct_insns\":{},\"proof_tier\":{},\
             \"byte_tv_domain\":{},\"offload_tier\":{},\"tcb_check_ns\":{},\"z3_ms\":{z3},\
             \"whole_module\":{},\"calls_eliminated\":{},\"alive_slice_verified\":{}}}",
            j(&m.fn_name),
            j(&m.symbol_name),
            j(&m.elf_sha256),
            e.elf_bytes.len(),
            m.code_len,
            m.const_pool_len,
            m.direct_insns,
            j(&m.proof_tier),
            j(&m.byte_tv_domain),
            j(&m.offload_tier),
            m.tcb_check_ns,
            m.whole_module,
            m.calls_eliminated,
            m.alive_slice_verified
        );
    }
    out.push_str("]}");
    out
}
