//! Symmetric `volatile fn_t` indirect `call reg` harness, atomic `alloc_bytes == 0`
//! interposer, and 10,000 SplitMix64 + IEEE-754 edge fuzzer.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::asm::LoweredFunction;
use crate::cli::bench_h2h::{compile_rustc_src_to_staticlib, compile_zero_obj};
use crate::ir::{BufAccess, ElemTy, Function, Op, RegClass};

use super::taxonomy::parse_harvest_driver_stdout;
use super::types::{ExecutedKernelMetrics, HarvestedKernel};
use super::{C_PREAMBLE, parse_orig_sig_types};

const MAX_HARVEST_BUF_ELEMS: usize = 1024;
const C_TYS: [&str; 12] = [
    "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "float", "uint8_t", "int64_t", "int64_t",
];
const R_ABI_TYS: [&str; 12] = [
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "u8", "u64", "u64",
];

fn c_ty(t: ElemTy) -> &'static str {
    C_TYS[(t as usize).min(11)]
}

fn r_abi_ty(t: ElemTy) -> &'static str {
    R_ABI_TYS[(t as usize).min(11)]
}

#[derive(Clone, Copy, Debug)]
enum AbiKind {
    Ptr {
        bid: usize,
        ty: ElemTy,
        is_mut: bool,
        slen: Option<usize>,
    },
    DynLen {
        bid: usize,
    },
    Scalar {
        ty: ElemTy,
    },
}

#[derive(Clone, Debug)]
struct AbiParam {
    c_type: String,
    r_type: String,
    r_call: String,
    c_name: String,
    kind: AbiKind,
}

#[derive(Clone, Debug)]
struct KernelAbi {
    params: Vec<AbiParam>,
    ret_ty: Option<ElemTy>,
    c_ret: &'static str,
    r_ret: &'static str,
    orig_ret_usize: bool,
    orig_ret_isize: bool,
    min_len: usize,
}

fn infer_min_len(func: &Function) -> usize {
    let mut min_l = 0usize;
    for n in &func.nodes {
        if let Op::Load { idx, .. } | Op::Store { idx, .. } = n.op
            && let Op::ConstInt(c) = func.nodes[idx].op
            && c >= 0
        {
            min_l = min_l.max((c as usize).saturating_add(1));
        }
    }
    for b in &func.bufs {
        if let Some(len) = b.known_len() {
            min_l = min_l.max(len);
        }
    }
    min_l.min(MAX_HARVEST_BUF_ELEMS)
}

fn build_kernel_abi(func: &Function, lf: &LoweredFunction, fn_src: &str) -> KernelAbi {
    let (orig_tys, orig_ret) = parse_orig_sig_types(fn_src);
    let mut params = Vec::new();
    let mut ptr_names: Vec<Option<String>> = vec![None; func.bufs.len()];
    let mut len_names: Vec<Option<String>> = vec![None; func.bufs.len()];

    for (bid, b) in func.bufs.iter().enumerate() {
        let is_mut = matches!(b.access, BufAccess::MutNoAlias);
        if lf.reg_map.buf_regs.contains_key(&(bid as u8)) {
            let pn = format!("b_{bid}");
            let (cp, rp) = if is_mut {
                ("*", "*mut")
            } else {
                ("const ", "*const")
            };
            let c_type = if is_mut {
                format!("{} *", c_ty(b.elem_ty))
            } else {
                format!("{cp}{} *", c_ty(b.elem_ty))
            };
            let r_type = format!("{rp} {}", r_abi_ty(b.elem_ty));
            ptr_names[bid] = Some(pn.clone());
            params.push(AbiParam {
                c_type,
                r_type,
                r_call: String::new(),
                c_name: pn,
                kind: AbiKind::Ptr {
                    bid,
                    ty: b.elem_ty,
                    is_mut,
                    slen: b.known_len(),
                },
            });
        }
        if lf.buf_dyn_len.get(bid).copied().unwrap_or(false) {
            let ln = format!("l_{bid}");
            len_names[bid] = Some(ln.clone());
            params.push(AbiParam {
                c_type: "uint64_t".into(),
                r_type: "u64".into(),
                r_call: String::new(),
                c_name: ln,
                kind: AbiKind::DynLen { bid },
            });
        }
    }

    let (mut si, mut oi, mut call_args) = (0usize, 0usize, Vec::new());
    for p in &func.params {
        if let Some(bid_u8) = p.buf {
            let bid = usize::from(bid_u8);
            let b = &func.bufs[bid];
            let oty = orig_tys.get(oi).map(String::as_str).unwrap_or("");
            oi += 1;
            let pa = ptr_names[bid]
                .clone()
                .unwrap_or_else(|| "core::ptr::null()".into());
            let le = len_names[bid].as_ref().map_or_else(
                || format!("{}usize", b.known_len().unwrap_or(0)),
                |n| format!("{n} as usize"),
            );
            let (is_mut, tr) = (
                matches!(b.access, BufAccess::MutNoAlias),
                if oty.contains("usize") {
                    "usize"
                } else if oty.contains("isize") {
                    "isize"
                } else {
                    b.elem_ty.rust_name()
                },
            );
            let expr = if oty.contains(';') {
                let n = b.known_len().unwrap_or(1);
                if is_mut {
                    format!("unsafe {{ &mut *({pa} as *mut [{tr}; {n}]) }}")
                } else {
                    format!("unsafe {{ &*({pa} as *const [{tr}; {n}]) }}")
                }
            } else if is_mut {
                format!("unsafe {{ std::slice::from_raw_parts_mut({pa} as *mut {tr}, {le}) }}")
            } else {
                format!("unsafe {{ std::slice::from_raw_parts({pa} as *const {tr}, {le}) }}")
            };
            call_args.push(expr);
            continue;
        }
        if p.ty.is_mem_token() {
            continue;
        }
        let oty = orig_tys.get(oi).map(String::as_str).unwrap_or("");
        oi += 1;
        let sn = format!("s_{si}");
        let kept = lf
            .scalar_param_regs
            .get(si)
            .is_some_and(|r| matches!(r.class, RegClass::Gpr | RegClass::Vec));
        if kept {
            params.push(AbiParam {
                c_type: c_ty(p.ty).into(),
                r_type: r_abi_ty(p.ty).into(),
                r_call: String::new(),
                c_name: sn.clone(),
                kind: AbiKind::Scalar { ty: p.ty },
            });
            call_args.push(match oty {
                "usize" => format!("{sn} as usize"),
                "isize" => format!("{sn} as isize"),
                _ if p.ty == ElemTy::Bool => format!("{sn} != 0"),
                _ => sn,
            });
        } else {
            call_args.push(
                match oty {
                    "bool" => "false",
                    "f32" => "0.0f32",
                    _ => "0",
                }
                .into(),
            );
        }
        si += 1;
    }
    if let Some(first) = params.first_mut() {
        first.r_call = call_args.join(", ");
    } else if !call_args.is_empty() {
        params.push(AbiParam {
            c_type: String::new(),
            r_type: String::new(),
            r_call: call_args.join(", "),
            c_name: String::new(),
            kind: AbiKind::DynLen { bid: usize::MAX },
        });
    }
    let ret_ty = func.return_tys.first().copied();
    let (c_ret, r_ret) = ret_ty.map_or(("void", ""), |t| (c_ty(t), r_abi_ty(t)));
    KernelAbi {
        params,
        ret_ty,
        c_ret,
        r_ret,
        orig_ret_usize: orig_ret == "usize",
        orig_ret_isize: orig_ret == "isize",
        min_len: infer_min_len(func),
    }
}

fn append_rustc_wrapper(out: &mut String, k: &HarvestedKernel, abi: &KernelAbi) {
    let short = k.fn_name.rsplit("::").next().unwrap_or(&k.fn_name);
    let _ = writeln!(out, "mod w_{} {{", k.id);
    if !k.consts_source.trim().is_empty() {
        let _ = writeln!(out, "{}", k.consts_source);
    }
    let _ = writeln!(out, "{}\n", k.fn_source);
    let mut sig = Vec::new();
    let mut call_args = String::new();
    for p in &abi.params {
        if !p.r_call.is_empty() {
            call_args = p.r_call.clone();
        }
        if !p.c_name.is_empty() {
            sig.push(format!("{}: {}", p.c_name, p.r_type));
        }
    }
    let rsig = if abi.r_ret.is_empty() {
        String::new()
    } else {
        format!(" -> {}", abi.r_ret)
    };
    let _ = writeln!(
        out,
        "#[no_mangle] #[inline(never)] pub extern \"C\" fn rustc_{}({}){rsig} {{",
        k.id,
        sig.join(", ")
    );
    let call = format!("std::hint::black_box({short}({call_args}))");
    match abi.ret_ty {
        None => {
            let _ = writeln!(out, "    {call};");
        }
        Some(ElemTy::Bool) => {
            let _ = writeln!(out, "    u8::from({call})");
        }
        Some(_) if abi.orig_ret_usize => {
            let _ = writeln!(out, "    ({call}) as u64");
        }
        Some(_) if abi.orig_ret_isize => {
            let _ = writeln!(out, "    ({call}) as i64");
        }
        Some(_) => {
            let _ = writeln!(out, "    {call}");
        }
    }
    let _ = writeln!(out, "}}\n}}");
}

fn c_val_expr(ty: ElemTy, expr: &str) -> String {
    if ty == ElemTy::Bool {
        format!("(uint8_t)(({expr}) & 1ULL)")
    } else if ty == ElemTy::F32 {
        format!("b_f32((uint32_t)({expr}))")
    } else {
        format!("({})({expr})", c_ty(ty))
    }
}

fn emit_kernel_c_runner(s: &mut String, k: &HarvestedKernel, abi: &KernelAbi, seed: u64) {
    let p_decl: Vec<String> = abi
        .params
        .iter()
        .filter(|p| !p.c_name.is_empty())
        .map(|p| format!("{} {}", p.c_type, p.c_name))
        .collect();
    let p_sig = if p_decl.is_empty() {
        "void".into()
    } else {
        p_decl.join(", ")
    };
    let _ = writeln!(
        s,
        "extern {} zero_{}({p_sig});\nextern {} rustc_{}({p_sig});\ntypedef {} (*fn_{}_t)({p_sig});",
        abi.c_ret, k.id, abi.c_ret, k.id, abi.c_ret, k.id
    );
    let _ = writeln!(
        s,
        "static void run_{}(int inj) {{\n    volatile fn_{}_t fp_z = zero_{}, fp_r = rustc_{};\n    uint64_t rng = 0x{:016x}ULL;",
        k.id,
        k.id,
        k.id,
        k.id,
        seed ^ k.structural_hash
    );

    let mut bufs = Vec::new();
    for p in &abi.params {
        if let AbiKind::Ptr {
            bid,
            ty,
            is_mut,
            slen,
        } = p.kind
        {
            bufs.push((bid, ty, is_mut, slen));
            let ct = c_ty(ty);
            let _ = writeln!(
                s,
                "    static _Alignas(32) {ct} bz_{bid}[1024], br_{bid}[1024];"
            );
        } else if let AbiKind::Scalar { ty } = p.kind
            && !p.c_name.is_empty()
        {
            let _ = writeln!(s, "    {} {} = 0;", c_ty(ty), p.c_name);
        }
    }
    let _ = writeln!(
        s,
        "    size_t perr = 0, abytes = 0; int sdiff = 0, fv = -1; uint64_t fsig = 0, fa0 = 0, fz = 0, fr = 0;\n    for (int v = 0; v < 10020; v++) {{\n        size_t len = EDGE_LEN[v % 12]; if (len < {}) len = {};",
        abi.min_len, abi.min_len
    );
    for &(bid, ty, _, slen) in &bufs {
        let cap = slen
            .unwrap_or(MAX_HARVEST_BUF_ELEMS)
            .min(MAX_HARVEST_BUF_ELEMS);
        let _ = writeln!(
            s,
            "        size_t bl_{bid} = len > {cap} ? {cap} : len;\n        for (size_t j = 0; j < bl_{bid}; j++) {{ uint64_t rv = splitmix64(&rng);"
        );
        if ty == ElemTy::F32 {
            let _ = writeln!(
                s,
                "            uint32_t fb = (v < 10) ? EDGE_F32[(v + j) % 10] : (uint32_t)rv; bz_{bid}[j] = b_f32(fb); br_{bid}[j] = b_f32(fb); }}"
            );
        } else {
            let ex = c_val_expr(ty, "(v < 19) ? EDGE_U64[(v + j) % 19] : rv");
            let _ = writeln!(
                s,
                "            bz_{bid}[j] = {ex}; br_{bid}[j] = bz_{bid}[j]; }}"
            );
        }
    }
    let (mut za, mut ra) = (Vec::new(), Vec::new());
    for p in &abi.params {
        if p.c_name.is_empty() {
            continue;
        }
        match p.kind {
            AbiKind::Ptr { bid, .. } => {
                za.push(format!("bz_{bid}"));
                ra.push(format!("br_{bid}"));
            }
            AbiKind::DynLen { bid } => {
                za.push(format!("(uint64_t)bl_{bid}"));
                ra.push(format!("(uint64_t)bl_{bid}"));
            }
            AbiKind::Scalar { ty } => {
                let _ = writeln!(s, "        uint64_t raw_{} = splitmix64(&rng);", p.c_name);
                if ty == ElemTy::F32 {
                    let _ = writeln!(
                        s,
                        "        {} = (v < 10) ? b_f32(EDGE_F32[v]) : b_f32((uint32_t)raw_{});",
                        p.c_name, p.c_name
                    );
                } else {
                    let ex = c_val_expr(ty, &format!("(v < 19) ? EDGE_U64[v] : raw_{}", p.c_name));
                    let _ = writeln!(s, "        {} = {ex};", p.c_name);
                }
                za.push(p.c_name.clone());
                ra.push(p.c_name.clone());
            }
        }
    }
    let (zc, rc) = (
        format!("(*fp_z)({})", za.join(", ")),
        format!("(*fp_r)({})", ra.join(", ")),
    );
    let _ = writeln!(
        s,
        "        atomic_store_explicit(&g_alloc_bytes, 0, memory_order_relaxed); atomic_store_explicit(&g_alloc_armed, 1, memory_order_relaxed);"
    );
    let first_in = abi
        .params
        .iter()
        .find_map(|p| match p.kind {
            AbiKind::Scalar { ty: ElemTy::F32 } if !p.c_name.is_empty() => {
                Some(format!("(uint64_t)f32_b({})", p.c_name))
            }
            AbiKind::Scalar { .. } if !p.c_name.is_empty() => {
                Some(format!("(uint64_t){}", p.c_name))
            }
            _ => None,
        })
        .unwrap_or_else(|| "0ULL".into());
    match abi.ret_ty {
        None => {
            let _ = writeln!(
                s,
                "        {zc}; {rc}; atomic_store_explicit(&g_alloc_armed, 0, memory_order_relaxed); abytes += atomic_load_explicit(&g_alloc_bytes, memory_order_relaxed);"
            );
            if let Some(&(bid, ty, _, _)) = bufs.iter().find(|b| b.2) {
                let _ = writeln!(
                    s,
                    "        if (inj && v == 0 && bl_{bid} > 0) bz_{bid}[0] ^= 1;\n        uint64_t cs = (uint64_t)bz_{bid}[0]; if (v == 0) fsig = cs; else if (cs != fsig) sdiff = 1;\n        if (memcmp(bz_{bid}, br_{bid}, bl_{bid} * sizeof({})) != 0) {{ if (perr == 0) {{ fv = v; fa0 = {first_in}; fz = cs; fr = (uint64_t)br_{bid}[0]; }} perr++; }}",
                    c_ty(ty)
                );
            }
        }
        Some(ElemTy::F32) => {
            let _ = writeln!(
                s,
                "        float rz = {zc}, rr = {rc}; atomic_store_explicit(&g_alloc_armed, 0, memory_order_relaxed); abytes += atomic_load_explicit(&g_alloc_bytes, memory_order_relaxed);"
            );
            let _ = writeln!(
                s,
                "        if (inj && v == 0) rz = b_f32(f32_b(rz) ^ 1U);\n        if (!f32_ok(rz, rr)) {{ if (perr == 0) {{ fv = v; fa0 = {first_in}; fz = (uint64_t)f32_b(rz); fr = (uint64_t)f32_b(rr); }} perr++; }}\n        uint64_t cs = (uint64_t)f32_b(rz); if (v == 0) fsig = cs; else if (cs != fsig) sdiff = 1;"
            );
        }
        Some(rt) => {
            let rct = c_ty(rt);
            let _ = writeln!(
                s,
                "        {rct} rz = {zc}, rr = {rc}; atomic_store_explicit(&g_alloc_armed, 0, memory_order_relaxed); abytes += atomic_load_explicit(&g_alloc_bytes, memory_order_relaxed);"
            );
            let _ = writeln!(
                s,
                "        if (inj && v == 0) rz = ({rct})(rz ^ 1);\n        if (rz != rr) {{ if (perr == 0) {{ fv = v; fa0 = {first_in}; fz = (uint64_t)rz; fr = (uint64_t)rr; }} perr++; }}\n        uint64_t cs = (uint64_t)rz; if (v == 0) fsig = cs; else if (cs != fsig) sdiff = 1;"
            );
        }
    }
    for &(bid, ty, is_mut, _) in &bufs {
        if is_mut && abi.ret_ty.is_some() {
            let _ = writeln!(
                s,
                "        if (memcmp(bz_{bid}, br_{bid}, bl_{bid} * sizeof({})) != 0) {{ if (perr == 0) {{ fv = v; fa0 = {first_in}; fz = (uint64_t)bz_{bid}[0]; fr = (uint64_t)br_{bid}[0]; }} perr++; }}",
                c_ty(ty)
            );
        }
    }
    let bl = abi.min_len.max(64).min(MAX_HARVEST_BUF_ELEMS);
    let _ = writeln!(s, "    }}");
    for &(bid, _, _, slen) in &bufs {
        let cap = slen
            .unwrap_or(MAX_HARVEST_BUF_ELEMS)
            .min(MAX_HARVEST_BUF_ELEMS);
        let _ = writeln!(s, "    size_t bl_{bid} = {bl} > {cap} ? {cap} : {bl};");
    }
    let bench_call = |call: &str| match abi.ret_ty {
        None => format!("{call};"),
        Some(ElemTy::F32) => format!("g_sink ^= (uint64_t)f32_b({call});"),
        Some(_) => format!("g_sink ^= (uint64_t){call};"),
    };
    let (zb, rb) = (bench_call(&zc), bench_call(&rc));
    let _ = writeln!(
        s,
        "    const uint64_t IT = 4096ULL;\n    for (uint64_t w = 0; w < 128ULL; w++) {{ {zb} {rb} }}\n    double tz[7], tr[7];\n    for (int t = 0; t < 7; t++) {{"
    );
    let _ = writeln!(
        s,
        "        if ((t & 1) == 0) {{ uint64_t a0 = now_ns(); for (uint64_t i = 0; i < IT; i++) {{ {zb} }} tz[t] = (double)(now_ns() - a0) / (double)IT; uint64_t b0 = now_ns(); for (uint64_t i = 0; i < IT; i++) {{ {rb} }} tr[t] = (double)(now_ns() - b0) / (double)IT; }}"
    );
    let _ = writeln!(
        s,
        "        else {{ uint64_t b0 = now_ns(); for (uint64_t i = 0; i < IT; i++) {{ {rb} }} tr[t] = (double)(now_ns() - b0) / (double)IT; uint64_t a0 = now_ns(); for (uint64_t i = 0; i < IT; i++) {{ {zb} }} tz[t] = (double)(now_ns() - a0) / (double)IT; }}\n    }}"
    );
    let _ = writeln!(
        s,
        "    if (perr > 0) printf(\"HARV_ERR {} %d 0x%016llx 0x%016llx 0x%016llx\\n\", fv, (unsigned long long)fa0, (unsigned long long)fz, (unsigned long long)fr);\n    printf(\"HARV_ROW {} %.4f %.4f %zu %zu %d\\n\", median7(tz), median7(tr), abytes, perr, sdiff);\n}}",
        k.id, k.id
    );
}

fn write_driver_c(
    kernels: &[HarvestedKernel],
    abis: &[KernelAbi],
    seed: u64,
    out_dir: &Path,
) -> Result<PathBuf, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let mut s = String::from(C_PREAMBLE);
    for (k, abi) in kernels.iter().zip(abis.iter()) {
        emit_kernel_c_runner(&mut s, k, abi, seed);
    }
    s.push_str("int main(int argc, char **argv) {\n    int inj = (argc > 1 && strcmp(argv[1], \"--inject-1bit-fault\") == 0);\n    volatile fn_probe_t fp_i = probe_id;\n    uint64_t acc = 1, d0 = now_ns();\n    for (uint64_t i = 0; i < 16384ULL; i++) acc ^= probe_id(i);\n    uint64_t d1 = now_ns(), i0 = now_ns();\n    for (uint64_t i = 0; i < 16384ULL; i++) acc ^= (*fp_i)(i);\n    uint64_t i1 = now_ns(); g_sink ^= acc;\n    printf(\"HARV_OVERHEAD %.4f\\n\", ((double)(i1 - i0) - (double)(d1 - d0)) / 16384.0);\n");
    for k in kernels {
        let _ = writeln!(
            s,
            "    {{ fflush(stdout); pid_t p = fork(); if (p == 0) {{ alarm(2); run_{}(inj); fflush(stdout); _exit(0); }} else if (p > 0) {{ int st = 0; if (waitpid(p, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) printf(\"HARV_TIMEOUT {} %d\\n\", WIFSIGNALED(st) ? WTERMSIG(st) : -1); }} else {{ run_{}(inj); }} }}",
            k.id, k.id, k.id
        );
    }
    s.push_str("    return 0;\n}\n");
    let p = out_dir.join("harvest_call_reg_driver.c");
    fs::write(&p, s).map_err(|e| format!("write {}: {e}", p.display()))?;
    Ok(p)
}

/// Emits the symmetric `volatile fn_t` indirect `call reg` C driver source file.
pub fn emit_symmetric_call_reg_driver(
    kernels: &[HarvestedKernel],
    seed: u64,
    out_dir: &Path,
) -> Result<PathBuf, String> {
    let mut abis = Vec::with_capacity(kernels.len());
    for k in kernels {
        abis.push(build_kernel_abi(&k.func, &k.lowered, &k.fn_source));
    }
    write_driver_c(kernels, &abis, seed, out_dir)
}

/// Compiles `zero` objects + `rustc -O3` staticlib + symmetric `call reg` C driver and executes
/// the full campaign with per-kernel 2s watchdog isolation, returning all kernel outcomes.
pub fn compile_and_run_symmetric_harness_campaign(
    kernels: &[HarvestedKernel],
    seed: u64,
    work_dir: &Path,
    inject_1bit_fault: bool,
) -> Result<(f64, Vec<ExecutedKernelMetrics>), String> {
    if kernels.is_empty() {
        return Err("cannot run symmetric harness on 0 kernels".into());
    }
    fs::create_dir_all(work_dir).map_err(|e| format!("mkdir {}: {e}", work_dir.display()))?;
    let (mut objs, mut z_insns, mut abis, mut r_src) =
        (Vec::new(), Vec::new(), Vec::new(), String::new());
    for k in kernels {
        let obj = compile_zero_obj(work_dir, &k.id, &k.func)?;
        let abi = build_kernel_abi(&k.func, &k.lowered, &k.fn_source);
        objs.push(obj.path);
        z_insns.push(obj.insns);
        append_rustc_wrapper(&mut r_src, k, &abi);
        abis.push(abi);
    }
    let r_lib =
        compile_rustc_src_to_staticlib(work_dir, "rustc_harvest.rs", "librustc_harvest.a", &r_src)?;
    let c_path = write_driver_c(kernels, &abis, seed, work_dir)?;
    let exe = work_dir.join("harvest_call_reg_driver");
    let cc = Command::new("cc")
        .args(["-O3", "-march=native"])
        .arg(&c_path)
        .args(&objs)
        .arg(&r_lib)
        .args([
            "-Wl,--wrap=malloc",
            "-Wl,--wrap=calloc",
            "-Wl,--wrap=realloc",
            "-lm",
            "-o",
        ])
        .arg(&exe)
        .output()
        .map_err(|e| format!("spawn cc: {e}"))?;
    if !cc.status.success() {
        return Err(format!(
            "harvest cc link failed: {}",
            String::from_utf8_lossy(&cc.stderr)
        ));
    }
    let mut cmd = Command::new(&exe);
    if inject_1bit_fault {
        cmd.arg("--inject-1bit-fault");
    }
    let run = cmd
        .output()
        .map_err(|e| format!("exec harvest driver: {e}"))?;
    if !run.status.success() {
        return Err(format!(
            "harvest driver failed: {}",
            String::from_utf8_lossy(&run.stderr)
        ));
    }

    parse_harvest_driver_stdout(&run.stdout, kernels, &z_insns, &r_lib)
}

/// Fail-closed symmetric harness runner requiring 0 timeouts, 0 parity failures, 0 allocs, and sdiff != 0.
pub fn compile_and_run_symmetric_harness(
    kernels: &[HarvestedKernel],
    seed: u64,
    work_dir: &Path,
    inject_1bit_fault: bool,
) -> Result<(f64, Vec<ExecutedKernelMetrics>), String> {
    let (ovh, metrics) =
        compile_and_run_symmetric_harness_campaign(kernels, seed, work_dir, inject_1bit_fault)?;
    for m in &metrics {
        if m.timed_out {
            return Err(format!("watchdog timeout on {} ({})", m.id, m.first_err));
        }
        if m.parity_failures > 0 {
            return Err(format!(
                "parity mismatch on {} ({})",
                m.id, m.parity_failures
            ));
        }
        if m.alloc_bytes > 0 {
            return Err(format!("heap allocation on {} ({} B)", m.id, m.alloc_bytes));
        }
        if m.constant_output {
            return Err(format!("constant output across fuzz vectors on {}", m.id));
        }
    }
    Ok((ovh, metrics))
}
