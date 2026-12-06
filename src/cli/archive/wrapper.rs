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

pub(super) fn gen_wrapper(lib: &str, entries: &[KernelEntry]) -> Result<String, String> {
    macro_rules! pushf {
        ($s:expr, $($t:tt)*) => {{ if !$s.is_empty() { $s.push_str(", "); } let _ = write!($s, $($t)*); }};
    }
    let ptm = [("*const", "as_ptr"), ("*mut", "as_mut_ptr")];
    let (mut ext, mut fns) = (String::new(), String::new());
    let (mut needs_gpr_pair, mut needs_f32_pair) = (false, false);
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
        let (sym, mut si) = (&e.meta.symbol_name, 0usize);
        for p in &f.params {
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
            pushf!(rps, "{pn}: {}", p.ty.rust_name());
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
    }
    let mut pair = String::new();
    if needs_gpr_pair {
        pair.push_str("    #[repr(C)]\n    pub(super) struct ZeroRetPair(u64, u64);\n");
    }
    if needs_f32_pair {
        pair.push_str("    #[repr(C)]\n    pub(super) struct ZeroRetF32Pair(f32, f32);\n");
    }
    let mut out = format!(
        "// Generated by `zero emit-archive`.\n\
         #[cfg(all(target_arch = \"x86_64\", target_feature = \"avx2\"))]\nmod imp {{\n{pair}\
         \x20   #[link(name = \"{lib}\", kind = \"static\")]\n    unsafe extern \"C\" {{\n{ext}    }}\n\n{fns}}}\n\n\
         #[cfg(not(all(target_arch = \"x86_64\", target_feature = \"avx2\")))]\nmod imp {{\n"
    );
    let cs: BTreeSet<_> = entries
        .iter()
        .flat_map(|e| e.consts.lines())
        .filter(|l| !l.is_empty())
        .collect();
    for l in cs
        .into_iter()
        .chain(entries.iter().flat_map(|e| e.fallback.lines()))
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
    let mut out = format!(
        "{{\"lib_name\":{},\"archive_path\":{},\"wrapper_path\":{},\"archive_sha256\":{},\"tv_verified\":{},\"kernels\":[",
        j(&cfg.lib_name),
        j(&ar.to_string_lossy()),
        j(&wr.to_string_lossy()),
        j(sha),
        cfg.verify_tv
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
             \"byte_tv_domain\":{},\"offload_tier\":{},\"tcb_check_ns\":{},\"z3_ms\":{z3}}}",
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
            m.tcb_check_ns
        );
    }
    out.push_str("]}");
    out
}
