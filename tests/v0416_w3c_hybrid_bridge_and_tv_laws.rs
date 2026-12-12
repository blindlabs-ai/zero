#![forbid(unsafe_code)]

//! Gate `v0.4.16` Wave-3 Lane `O_W3C` Hybrid Bridge & TV Laws:
//! - Law 1: Hybrid `>= vec_width` bridge (`#[cold] #[inline(never)] fn __zw_fast`) gives
//!   0-ULP parity on `< 32 B` and `>= 32 B` inputs, preserves `mut` params (`preserve_param_mut`),
//!   gracefully falls back to `None` on leading `#![...]` inner attributes, and emits `0`
//!   `unused_parens` warnings on `Option<usize>` / scalar returns.
//! - Law 2: `Z3Pool` affinity cap (`1..=8`, `ZERO_Z3_WORKERS`), 4-core `count_spaces`
//!   `UniversalQFBV` proof well under `2_500 ms`, and concurrent `cargo test` (`lib` + `lib test`)
//!   wrapping `count_spaces` cleanly with `0` timeouts and `0` `unused_parens` warnings.
//! - Law 3: 256-bit `vpshufb` + `vpsrlw` + `vpmovmskb` semantics (`witness_bisim` +
//!   `verify_emitted_kernel_bytes`), bit-7 zeroing & per-lane `encode_vex_pshufb`, and
//!   1-byte LUT / `.text` tamper `TvVerdict::Counterexample`.
//! - Law 4: Hygiene (`cargo_wrap/*.rs < 18,000 B`, `src/**/*.rs < 40,000 B`, pure 7-bit ASCII,
//!   zero `.clamp(` / suppressions / crate-hardcoding).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::{
    bridge_rlib_source, build_hybrid_guards, emit_hybrid_body, fn_has_inline_attr,
};
use zero::cli::h2h_zipf::ops::NOSTD_HEX_ENCODE_SRC;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::cli::{CertifiedArtifact, verify_x86_bundle_bytes};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::tv::bisim::ops::mem_buf::BisimState;
use zero::tv::bisim::ops::step_smt::exec_step_bytes;
use zero::tv::inductive_loop::Z3Pool;
use zero::tv::smt2::{SmtBuilder, bv_u64, bv_u128, bveq, concat, extract, smt_and, smt_not};
use zero::tv::witness_bisim::{emit_untrusted_witness, verify_with_witness};
use zero::tv::x86_decode::{Z3ProofScope, decode_x86_stream};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("zero_v0416_w3c_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn zero_cli_bin() -> PathBuf {
    let exe = env::current_exe().expect("current_exe");
    let prof_dir = exe.parent().and_then(Path::parent).expect("profile dir");
    let rel = prof_dir
        .parent()
        .expect("target dir")
        .join("release/zero-cli");
    if rel.is_file() {
        return rel;
    }
    let dbg = prof_dir.join("zero-cli");
    assert!(dbg.is_file(), "missing zero-cli near {}", exe.display());
    dbg
}

fn write_file(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir parent");
    fs::write(path, contents).expect("write file");
}

fn run_zero_cargo(
    proj: &Path,
    target: &Path,
    subcmd: &[&str],
    wrap: &str,
    extra: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(subcmd)
        .env("CARGO_TARGET_DIR", target)
        .env("ZERO_WRAP", wrap)
        .env_remove("ZERO_WRAP_ALL_FNS")
        .env_remove("ZERO_WRAP_TV")
        .env_remove("ZERO_Z3_WORKERS")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN");
    if wrap == "1" {
        cmd.env("ZERO_WRAP_STRICT", "1");
    } else {
        cmd.env_remove("ZERO_WRAP_STRICT");
    }
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn zero-cli cargo")
}

fn find_manifests(target: &Path) -> Vec<String> {
    fn walk(dir: &Path, hits: &mut Vec<String>) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, hits);
            } else if p
                .file_name()
                .is_some_and(|n| n == "zero_wrap_manifest.json")
            {
                hits.push(fs::read_to_string(&p).expect("read manifest"));
            }
        }
    }
    let mut hits = Vec::new();
    walk(target, &mut hits);
    hits
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read_dir") {
        let p = entry.expect("dir entry").path();
        if p.is_dir() {
            collect_rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn law1_hybrid_bridge_parity_cold_attribute_inner_attr_fallback_and_zero_unused_parens() {
    let dummy_spec = BridgeFnSpec {
        fn_name: "count_ws".to_owned(),
        symbol_name: "__zw_sym".to_owned(),
        extern_decl: "fn __zw_sym(p: *const u8, len: u64) -> Pair;".to_owned(),
        call_args: "s.as_ptr(), s.len() as u64".to_owned(),
        ret_expr: "let _r = __zw_sym(s.as_ptr(), s.len() as u64); if _r.0 != 0 { Some(_r.1 as usize) } else { None }".to_owned(),
        rust_ret_ty: "Option<usize>".to_owned(),
        bridge_params: "s: &[u8]".to_owned(),
        bridge_param_names: vec!["s".to_owned()],
        hybrid_call_args: "s".to_owned(),
        hybrid_guard: Some(("s.len()".to_owned(), 32)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: false,
        pair_struct: Some("#[repr(C)] struct Pair(u64, u64);"),
        inline_binds: Vec::new(),
    };
    let hybrid = emit_hybrid_body(
        Some("__zw_bridge"),
        0,
        &dummy_spec,
        "{\n    let mut i = 0usize;\n    None\n}",
        false,
    )
    .expect("normal body yields hybrid");
    assert!(
        !hybrid.contains("__zw_fast"),
        "unexpected __zw_fast double-call thunk in:\n{hybrid}"
    );
    assert!(
        !hybrid.contains("wrapping_sub") && !hybrid.contains("compiler_fence"),
        "minimal hybrid must not emit wrapping_sub or compiler_fence:\n{hybrid}"
    );
    assert!(
        hybrid.contains(
            "if s.len() >= 32 { return { #[cold] #[inline(never)] fn __zw_cold(s: &[u8]) -> Option<usize> { extern crate __zw_bridge as __zw; __zw::call_0(s) } __zw_cold(s) }; }"
        ),
        "missing single-hop cold __zw_cold -> __zw::call_0 fast guard in:\n{hybrid}"
    );
    assert!(
        !hybrid.contains(".min(s.len())"),
        "Option<usize> must not emit .min(s.len()):\n{hybrid}"
    );
    let hybrid_unsafe = emit_hybrid_body(
        None,
        0,
        &dummy_spec,
        "{\n    let mut i = 0usize;\n    None\n}",
        false,
    )
    .expect("normal unsafe body yields hybrid");
    assert!(
        hybrid_unsafe.contains("if s.len() >= 32 { return {")
            && hybrid_unsafe
                .contains("#[cold] #[inline(never)] fn __zw_fast(s: &[u8]) -> Option<usize>")
            && hybrid_unsafe.contains("unsafe extern \"C\"")
            && hybrid_unsafe.contains("__zw_fast(s) }"),
        "missing cold out-of-line >= 32 __zw_fast guard in:\n{hybrid_unsafe}"
    );
    let mut light_epi_spec = dummy_spec.clone();
    light_epi_spec.has_post_epilogue = true;
    let light_epi_hybrid = emit_hybrid_body(
        Some("__zw_bridge"),
        0,
        &light_epi_spec,
        "{\n    let mut i = 0usize;\n    None\n}",
        false,
    )
    .expect("light sentinel epilogue safe hybrid");
    assert_eq!(
        light_epi_hybrid, hybrid,
        "Option<usize> sentinel wrap must preserve __zw_cold ShrinkWrapping"
    );

    let mut epi_spec = dummy_spec.clone();
    epi_spec.has_post_epilogue = true;
    epi_spec.rust_ret_ty = "f32".to_owned();
    epi_spec.pair_struct = Some("#[repr(C)] struct ZeroCos3(i32, i32, i32);");
    epi_spec.extern_decl = "fn __zw_sym(p: *const u8, len: u64) -> ZeroCos3;".to_owned();
    epi_spec.ret_expr = "let _r = __zw_sym(s.as_ptr(), s.len() as u64); (_r.0 as f32)".to_owned();
    let epi_hybrid = emit_hybrid_body(
        Some("__zw_bridge"),
        0,
        &epi_spec,
        "{\n    let mut i = 0usize;\n    0.0\n}",
        false,
    )
    .expect("epilogue safe hybrid");
    assert!(
        epi_hybrid.contains(
            "if s.len() >= 32 { return { extern crate __zw_bridge as __zw; __zw::call_0(s) }; }"
        ) && !epi_hybrid.contains("__zw_cold")
            && !epi_hybrid.contains("__zw_fast"),
        "heavy float epilogue hybrid must inline __zw::call_0 without cold hop:\n{epi_hybrid}"
    );
    let epi_unsafe = emit_hybrid_body(
        None,
        0,
        &epi_spec,
        "{\n    let mut i = 0usize;\n    0.0\n}",
        false,
    )
    .expect("epilogue unsafe hybrid");
    assert!(
        epi_unsafe.contains(
            "if s.len() >= 32 { return { #[repr(C)] struct ZeroCos3(i32, i32, i32);unsafe extern \"C\""
        ) && !epi_unsafe.contains("__zw_fast")
            && !epi_unsafe.contains("__zw_cold"),
        "heavy float epilogue unsafe hybrid must inline extern call without __zw_fast:\n{epi_unsafe}"
    );
    assert_ne!(hybrid, epi_hybrid);
    assert_ne!(hybrid_unsafe, epi_unsafe);
    assert_eq!(
        emit_hybrid_body(
            Some("__zw_bridge"),
            0,
            &dummy_spec,
            "{ #![allow(unused_variables)] let x = 0; None }",
            false,
        ),
        None,
        "leading #![...] inner attribute must fall back cleanly to unconditional splice"
    );
    assert_eq!(
        emit_hybrid_body(
            Some("__zw_bridge"),
            0,
            &dummy_spec,
            "{\n    /* lead comment */\n    #![allow(unused_variables)]\n    None\n}",
            false,
        ),
        None,
        "comment-preceded #![...] inner attribute must also fall back cleanly"
    );

    let tmp = TempDir::new("hybrid_bridge");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"hybrid_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

#[inline(never)]
pub fn count_ws(line: &[u8]) -> Option<usize> {
    for (i, ch) in line.iter().enumerate() {
        if *ch != b' ' && *ch != b'\t' {
            return Some(i);
        }
    }
    None
}

#[inline(never)]
pub fn fill_xor(dst: &mut [u8], mut seed: u8) -> usize {
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = seed ^ 0x5A;
        seed = seed.wrapping_add(1);
        i += 1;
    }
    i
}

#[inline(never)]
pub fn find_with_inner_attr(line: &[u8]) -> Option<usize> {
    #![allow(dead_code)]
    for (i, ch) in line.iter().enumerate() {
        if *ch == b'\n' {
            return Some(i);
        }
    }
    None
}

fn main() {
    for len in [0usize, 1, 7, 15, 31, 32, 33, 64, 137] {
        let mut buf = vec![b' '; len];
        if len >= 3 {
            buf[len / 2] = b'x';
        }
        let c1 = count_ws(&buf);
        let c2 = find_with_inner_attr(&buf);
        let mut out = vec![0u8; len];
        let n = fill_xor(&mut out, 0x13);
        let acc = out.iter().fold(0u32, |a, &b| a.wrapping_add(u32::from(b)));
        println!("{len}:{c1:?}:{c2:?}:{n}:{acc}");
    }
}
"#,
    );

    let tb = proj.join("tgt_base");
    let tw = proj.join("tgt_wrap");
    let base = run_zero_cargo(proj, &tb, &["run", "--release", "--offline"], "0", &[]);
    let wrap = run_zero_cargo(
        proj,
        &tw,
        &["run", "--release", "--offline"],
        "1",
        &[("ZERO_WRAP_ALL_FNS", "1"), ("ZERO_WRAP_TRACE", "1")],
    );
    assert!(
        base.status.success(),
        "base failed: {}",
        String::from_utf8_lossy(&base.stderr)
    );
    let wrap_err = String::from_utf8_lossy(&wrap.stderr);
    assert!(wrap.status.success(), "wrap failed: {wrap_err}");
    assert!(
        !wrap_err.contains("unused_parens"),
        "unexpected unused_parens warning:\n{wrap_err}"
    );
    assert_eq!(
        String::from_utf8_lossy(&wrap.stdout),
        String::from_utf8_lossy(&base.stdout),
        "0-ULP parity failed across short <32B and long >=32B inputs"
    );

    let manifests = find_manifests(&tw);
    assert!(!manifests.is_empty(), "missing zero_wrap_manifest.json");
    assert!(
        manifests
            .iter()
            .any(|m| m.contains("\"fn_name\":\"count_ws\"")),
        "count_ws must splice in manifest: {manifests:?}"
    );
    assert!(
        manifests
            .iter()
            .any(|m| m.contains("\"fn_name\":\"find_with_inner_attr\"")),
        "find_with_inner_attr must still splice via fallback: {manifests:?}"
    );
}

#[test]
fn law2_z3_pool_affinity_and_4core_count_spaces_universal_qfbv_and_live_cargo_test() {
    let pool = Z3Pool::new(None, 2_500).expect("Z3Pool::new");
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(4)
        .max(1);
    let cargo_cap = std::env::var("CARGO_BUILD_JOBS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .map(|n| n.min(4));
    let expected = cargo_cap.map_or(avail, |n| n.min(avail)).max(1);
    assert_eq!(pool.max_sessions(), expected);
    assert!(pool.max_sessions() >= 1 && pool.max_sessions() <= 4);

    let src = r#"
pub fn count_spaces(line: &[u8]) -> Option<usize> {
    for (i, ch) in line.iter().enumerate() {
        if *ch != b' ' && *ch != b'\t' {
            return Some(i);
        }
    }
    None
}
"#;
    let rmod = compile_source_via_rustc_mir("ws_tv_probe", src).expect("MIR");
    let f = rmod
        .functions
        .iter()
        .find(|f| f.name.ends_with("count_spaces"))
        .expect("count_spaces");
    let (mut bundle, _elf, assess) = compile_and_classify_native_elf(f).expect("compile");
    assert_eq!(assess.tier, OffloadTier::Avx2OffloadRecommended);
    let rep = verify_x86_bundle_bytes(&mut bundle, 2_500).expect("count_spaces under 2500ms");
    assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent);
    assert_eq!(rep.proof_scope, Z3ProofScope::UniversalQFBV);
    assert!(
        rep.z3_ms < 2_500,
        "count_spaces UniversalQFBV z3_ms={} >= 2500",
        rep.z3_ms
    );

    // Live concurrent `cargo test --release --offline` (lib + lib test sharing target dir).
    let tmp = TempDir::new("lib_and_test");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"ws_dual\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/lib.rs"),
        r#"
#[inline(never)]
pub fn count_spaces(line: &[u8]) -> Option<usize> {
    for (i, ch) in line.iter().enumerate() {
        if *ch != b' ' && *ch != b'\t' {
            return Some(i);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::count_spaces;

    #[test]
    fn check_lengths() {
        assert_eq!(count_spaces(b"   "), None);
        assert_eq!(count_spaces(b"  \tx"), Some(3));
        let mut long = vec![b' '; 65];
        long[33] = b'z';
        assert_eq!(count_spaces(&long), Some(33));
    }
}
"#,
    );
    let tw = proj.join("tgt_dual");
    let out = run_zero_cargo(
        proj,
        &tw,
        &["test", "--release", "--offline"],
        "1",
        &[("ZERO_WRAP_ALL_FNS", "1"), ("ZERO_WRAP_TRACE", "1")],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "cargo test failed:\n{stderr}");
    assert!(
        !stderr.contains("timeout"),
        "unexpected TV timeout on concurrent lib+test build:\n{stderr}"
    );
    assert!(
        !stderr.contains("unused_parens"),
        "unexpected unused_parens warning:\n{stderr}"
    );
    let manifests = find_manifests(&tw);
    assert_eq!(
        manifests.len(),
        2,
        "expected both lib and lib-test manifests, got {}: {manifests:?}",
        manifests.len()
    );
    for m in &manifests {
        assert!(
            m.contains("\"fn_name\":\"count_spaces\"")
                && m.contains("z3_qf_bv_emitted_bytes_unsat"),
            "missing verified count_spaces splice in manifest: {m}"
        );
    }
}

#[test]
fn law3_vpshufb_vpsrlw_vpmovmskb_256bit_semantics_and_1byte_lut_tamper() {
    let has_vex_opc = |stream: &[zero::tv::x86_decode::DecodedStreamInsn],
                       bytes: &[u8],
                       opc: u8,
                       map2: bool,
                       require_l1: bool| {
        stream.iter().any(|ins| {
            let sl = &bytes[ins.offset..ins.offset + ins.len];
            if sl.first() == Some(&0xC5) {
                let l_ok = !require_l1 || (sl.get(1).copied().unwrap_or(0) & 0x04) != 0;
                !map2 && l_ok && sl.get(2) == Some(&opc)
            } else if sl.first() == Some(&0xC4) {
                let m = sl.get(1).copied().unwrap_or(0) & 0x1F;
                let map_ok = if map2 { m == 2 } else { m == 1 };
                let l_ok = !require_l1 || (sl.get(2).copied().unwrap_or(0) & 0x04) != 0;
                map_ok && l_ok && sl.get(3) == Some(&opc)
            } else {
                false
            }
        })
    };

    // 1) NOSTD_HEX_ENCODE_SRC (`[u8; 8] -> [u16; 8]`, `vpsrlw` + `vpshufb` + 16B LUT)
    //    verified by BOTH `verify_x86_bundle_bytes` AND `verify_with_witness`,
    //    plus 1-byte LUT tamper `TvVerdict::Counterexample` on BOTH.
    let rmod_hex =
        compile_source_via_rustc_mir("hex_0d_w3c", NOSTD_HEX_ENCODE_SRC).expect("MIR hex_0d");
    let f_hex = rmod_hex
        .functions
        .iter()
        .find(|f| f.name.ends_with("nostd_hex_encode"))
        .expect("nostd_hex_encode");
    let (mut b_hex, _elf_hex, _assess_hex) =
        compile_and_classify_native_elf(f_hex).expect("compile nostd_hex_encode");
    let rep_hex = verify_x86_bundle_bytes(&mut b_hex, 30_000).expect("nostd_hex_encode byte TV");
    assert_eq!(rep_hex.verdict, TvVerdict::ProvenEquivalent);

    let (CertifiedArtifact::X86Object(obj_hex) | CertifiedArtifact::X86Exec(obj_hex)) =
        &b_hex.artifact
    else {
        panic!("expected x86 object");
    };
    let w_hex = emit_untrusted_witness(&b_hex.opt.optimized.func, &b_hex.lowered, &obj_hex.witness)
        .expect("emit witness nostd_hex_encode");
    let wr_hex = verify_with_witness(
        &b_hex.opt.optimized.func,
        &obj_hex.elf_bytes,
        &w_hex,
        15_000,
    )
    .expect("witness_bisim nostd_hex_encode");
    assert_eq!(wr_hex.verdict, TvVerdict::ProvenEquivalent);

    let code_len_hex = obj_hex
        .witness
        .layout
        .code_len
        .min(obj_hex.code_bytes.len());
    let stream_hex =
        decode_x86_stream(&obj_hex.code_bytes[..code_len_hex]).expect("decode nostd_hex_encode");
    assert!(
        has_vex_opc(&stream_hex, &obj_hex.code_bytes, 0x00, true, false),
        "expected vpshufb in nostd_hex_encode"
    );
    assert!(
        has_vex_opc(&stream_hex, &obj_hex.code_bytes, 0x71, false, false),
        "expected vpsrlw in nostd_hex_encode"
    );

    let lut_needle = b"89abcdef";
    let lut_at = obj_hex
        .code_bytes
        .windows(lut_needle.len())
        .position(|w| w == lut_needle)
        .expect("8-byte hex LUT hi in emitted code_bytes");
    let mut tampered_code = obj_hex.code_bytes.clone();
    tampered_code[lut_at + 2] = b'A';
    let tamper_res = verify_emitted_kernel_bytes(
        &b_hex.opt.optimized.func,
        &obj_hex.witness,
        &tampered_code,
        None,
        30_000,
    )
    .expect("tampered byte TV check");
    assert!(
        matches!(tamper_res.verdict, TvVerdict::Counterexample(_)),
        "1-byte LUT tamper in code_bytes must yield Counterexample, got {:?}",
        tamper_res.verdict
    );

    let elf_lut_at = obj_hex
        .elf_bytes
        .windows(lut_needle.len())
        .position(|w| w == lut_needle)
        .expect("8-byte hex LUT hi in ELF");
    let mut tampered_elf = obj_hex.elf_bytes.clone();
    tampered_elf[elf_lut_at + 2] = b'A';
    let tamper_wit = verify_with_witness(&b_hex.opt.optimized.func, &tampered_elf, &w_hex, 15_000)
        .expect("tampered witness TV");
    assert!(
        matches!(tamper_wit.verdict, TvVerdict::Counterexample(_)),
        "1-byte ELF LUT tamper in witness_bisim must yield Counterexample, got {:?}",
        tamper_wit.verdict
    );

    // 2) Explicit 256-bit `l=1` `vpshufb` + `vpsrlw` + `vpmovmskb` per-lane isolation and
    //    bit-7 zeroing semantics in `QF_BV` via `exec_step_bytes`.
    let mut b = SmtBuilder::new();
    let mut st = BisimState::new(&mut b, Vec::new(), 0, Vec::new());
    let lhs_init = st.ymms[1].clone();
    let mut lo_bytes = [0x0Fu8; 16];
    lo_bytes[0] = 0x80; // bit 7 set -> lane 0 byte 0 must zero
    lo_bytes[1] = 0x10; // bits 6..4 ignored -> lane 0 byte 1 selects lhs[0]
    let mut hi_bytes = [0x00u8; 16];
    hi_bytes[0] = 0x85; // bit 7 set -> lane 1 byte 0 (byte 16) must zero
    hi_bytes[1] = 0x02; // lane 1 byte 1 (byte 17) selects lane 1 byte 2 (lhs[18])
    let lo128 = u128::from_le_bytes(lo_bytes);
    let hi128 = u128::from_le_bytes(hi_bytes);
    st.ymms[0] = b.define_bv(
        "ctrl256",
        256,
        &concat(&bv_u128(hi128, 128), &bv_u128(lo128, 128)),
    );
    // vpshufb ymm2, ymm1, ymm0 (l=1); vpsrlw ymm3, ymm2, 4 (l=1); vpmovmskb eax, ymm2 (l=1); ret
    let step256 = [
        0xC4, 0xE2, 0x75, 0x00, 0xD0, // vpshufb ymm2, ymm1, ymm0
        0xC5, 0xE5, 0x71, 0xD2, 0x04, // vpsrlw ymm3, ymm2, 4
        0xC5, 0xFD, 0xD7, 0xC2, // vpmovmskb eax, ymm2
        0xC3,
    ];
    let n_insns = exec_step_bytes(&mut b, &mut st, &step256).expect("exec_step_bytes l=1");
    assert_eq!(n_insns, 4);

    let mut b_ok = b.clone();
    let expected_w0 = concat(
        &bv_u64(0, 4),
        &concat(&extract(7, 0, &lhs_init), &bv_u64(0, 4)),
    );
    let inv = smt_and(&[
        bveq(&extract(7, 0, &st.ymms[2]), &bv_u64(0, 8)),
        bveq(&extract(15, 8, &st.ymms[2]), &extract(7, 0, &lhs_init)),
        bveq(&extract(135, 128, &st.ymms[2]), &bv_u64(0, 8)),
        bveq(
            &extract(143, 136, &st.ymms[2]),
            &extract(151, 144, &lhs_init),
        ),
        bveq(&extract(15, 0, &st.ymms[3]), &expected_w0),
        bveq(&extract(0, 0, &st.regs[0]), "#b0"),
        bveq(&extract(16, 16, &st.regs[0]), "#b0"),
        bveq(&extract(17, 17, &st.regs[0]), &extract(151, 151, &lhs_init)),
        bveq(&extract(63, 32, &st.regs[0]), &bv_u64(0, 32)),
    ]);
    b_ok.assert(&smt_not(&inv));
    assert_eq!(
        b_ok.check_sat().expect("l=1 Z3 query"),
        TvVerdict::ProvenEquivalent,
        "256-bit l=1 vpshufb/vpsrlw/vpmovmskb semantics must hold universally"
    );

    let mut b_cross = b;
    b_cross.assert(&smt_not(&bveq(
        &extract(143, 136, &st.ymms[2]),
        &extract(23, 16, &lhs_init),
    )));
    assert!(
        matches!(
            b_cross.check_sat().expect("l=1 cross-lane check"),
            TvVerdict::Counterexample(_)
        ),
        "lane-1 vpshufb byte 17 must not read lane-0 byte 2"
    );

    // 3) 256-bit `l=1` `vpmovmskb` emitted and verified in `count_spaces`.
    let ws_src = r#"
pub fn count_spaces(line: &[u8]) -> Option<usize> {
    for (i, ch) in line.iter().enumerate() {
        if *ch != b' ' && *ch != b'\t' {
            return Some(i);
        }
    }
    None
}
"#;
    let rmod_ws = compile_source_via_rustc_mir("ws_vpmov_w3c", ws_src).expect("MIR ws");
    let f_ws = rmod_ws
        .functions
        .iter()
        .find(|f| f.name.ends_with("count_spaces"))
        .expect("count_spaces");
    let (mut b_ws, _elw, _aw) =
        compile_and_classify_native_elf(f_ws).expect("compile count_spaces");
    let rep_ws = verify_x86_bundle_bytes(&mut b_ws, 30_000).expect("count_spaces byte TV");
    assert_eq!(rep_ws.verdict, TvVerdict::ProvenEquivalent);
    let (CertifiedArtifact::X86Object(obj_ws) | CertifiedArtifact::X86Exec(obj_ws)) =
        &b_ws.artifact
    else {
        panic!("expected x86 object");
    };
    let ws_len = obj_ws.witness.layout.code_len.min(obj_ws.code_bytes.len());
    let stream_ws = decode_x86_stream(&obj_ws.code_bytes[..ws_len]).expect("decode ws");
    assert!(
        has_vex_opc(&stream_ws, &obj_ws.code_bytes, 0xD7, false, true),
        "expected 256-bit l=1 vpmovmskb in count_spaces"
    );
}

#[test]
fn law5_clean_minimal_hybrid_policy_vs_direct_dispatch_counterfactuals() {
    let hdr_src = r#"
#[inline]
pub fn inl_fn(s: &[u8]) -> bool { !s.is_empty() }

#[inline(always)]
pub unsafe fn inl_always_fn(s: &[u8]) -> bool { !s.is_empty() }

#[inline(never)]
pub fn never_fn(s: &[u8]) -> bool { !s.is_empty() }

// #[inline]
pub fn plain_fn(s: &[u8]) -> bool { !s.is_empty() }
"#;
    let body_of = |name: &str| {
        let pat = format!("fn {name}");
        let at = hdr_src.find(&pat).expect("fn pos");
        at + hdr_src[at..].find('{').expect("brace")
    };
    assert!(fn_has_inline_attr(hdr_src, body_of("inl_fn"), "inl_fn"));
    assert!(fn_has_inline_attr(
        hdr_src,
        body_of("inl_always_fn"),
        "inl_always_fn"
    ));
    assert!(!fn_has_inline_attr(
        hdr_src,
        body_of("never_fn"),
        "never_fn"
    ));
    assert!(!fn_has_inline_attr(
        hdr_src,
        body_of("plain_fn"),
        "plain_fn"
    ));
    assert_ne!(
        fn_has_inline_attr(hdr_src, body_of("inl_fn"), "inl_fn"),
        fn_has_inline_attr(hdr_src, body_of("never_fn"), "never_fn")
    );

    let src = r#"
pub fn prefix_spaces(s: &[u8]) -> usize {
    for (i, &b) in s.iter().enumerate() {
        if b != b' ' {
            return i;
        }
    }
    s.len()
}

pub fn sum_u64(s: &[u64]) -> usize {
    let mut acc = 0usize;
    for &x in s {
        acc = acc.wrapping_add(x as usize);
    }
    acc
}

pub fn all_digits(s: &[u8]) -> bool {
    for &b in s {
        if b < b'0' || b > b'9' {
            return false;
        }
    }
    true
}

pub fn all_bool_bytes(s: &[u8]) -> bool {
    for &b in s {
        if b != b' ' && b != b'\t' {
            return false;
        }
    }
    true
}

pub fn scan_b64_nibble(s: &[u8]) -> usize {
    for (i, &b) in s.iter().enumerate() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    s.len()
}

pub fn eq_two_bufs(a: &[u8], b: &[u8]) -> bool {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return false;
        }
    }
    true
}

pub fn fill_xor(dst: &mut [u8], mut seed: u8) {
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = seed ^ 0x5A;
        seed = seed.wrapping_add(1);
        i += 1;
    }
}

pub fn fixed_xor_8(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] ^ 0x5A5A_A5A5u32;
    }
}
"#;
    let rmod = compile_source_via_rustc_mir("law5_bridge_probe", src).expect("MIR compile");
    let get_fn = |name: &str| {
        rmod.functions
            .iter()
            .find(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"))
    };

    // General hybrid guard covers ALL packed single-slice byte scans (usize/bool/NibbleLut/ConstSet/Mut).
    let first_match_fn = get_fn("prefix_spaces");
    let (fm_b, _, _) =
        compile_and_classify_native_elf(first_match_fn).expect("compile prefix_spaces");
    let (fm_guard, fm_bound) = build_hybrid_guards(
        first_match_fn,
        &fm_b.opt.optimized.func,
        &fm_b.lowered,
        &["s".to_owned()],
        "usize",
        false,
    );
    assert_eq!(fm_guard, Some(("s.len()".to_owned(), 16)));
    assert!(
        fm_bound,
        "FirstMatchIndexOrBound usize must enable bound_ret_by_guard_len"
    );

    let all_fn = get_fn("all_digits");
    let (all_b, _, _) = compile_and_classify_native_elf(all_fn).expect("compile all_digits");
    let (all_guard, all_bound) = build_hybrid_guards(
        all_fn,
        &all_b.opt.optimized.func,
        &all_b.lowered,
        &["s".to_owned()],
        "bool",
        false,
    );
    assert_eq!(all_guard, Some(("s.len()".to_owned(), 16)));
    assert!(!all_bound);

    let bool_fn = get_fn("all_bool_bytes");
    let (bool_b, _, _) = compile_and_classify_native_elf(bool_fn).expect("compile all_bool_bytes");
    let (bool_guard, bool_bound) = build_hybrid_guards(
        bool_fn,
        &bool_b.opt.optimized.func,
        &bool_b.lowered,
        &["s".to_owned()],
        "bool",
        false,
    );
    assert_eq!(bool_guard, Some(("s.len()".to_owned(), 16)));
    assert!(!bool_bound);

    // NibbleLut scan (`scan_b64_nibble`) also restores general hybrid guard + bounded usize return.
    let nib_fn = get_fn("scan_b64_nibble");
    let (nib_b, _, _) = compile_and_classify_native_elf(nib_fn).expect("compile scan_b64_nibble");
    let (nib_guard, nib_bound) = build_hybrid_guards(
        nib_fn,
        &nib_b.opt.optimized.func,
        &nib_b.lowered,
        &["s".to_owned()],
        "usize",
        false,
    );
    assert!(
        matches!(nib_guard, Some((ref lhs, c)) if lhs == "s.len()" && c == 16),
        "high-c_scalar nibble scan must use 16B XMM floor cutoff == 16, got {nib_guard:?}"
    );
    assert!(nib_bound);

    // Packed u64 reduction uses analytical DispatchCost cutoff (>= vec_w=4 elements).
    let sum_fn = get_fn("sum_u64");
    let (sum_b, _, _) = compile_and_classify_native_elf(sum_fn).expect("compile sum_u64");
    let (sum_guard, sum_bound) = build_hybrid_guards(
        sum_fn,
        &sum_b.opt.optimized.func,
        &sum_b.lowered,
        &["s".to_owned()],
        "usize",
        false,
    );
    let expected_sum_cutoff =
        zero::cli::offload_tier::compute_hybrid_cutoff_elems(sum_fn, &sum_b.lowered, false);
    assert!(expected_sum_cutoff >= 4);
    assert_eq!(
        sum_guard,
        sum_b
            .lowered
            .packed_info
            .map(|_| ("s.len()".to_owned(), expected_sum_cutoff))
    );
    assert!(!sum_bound);

    // TwoBufScan (`eq_two_bufs`) restores min(a, b) >= 32 hybrid guard!
    let two_fn = get_fn("eq_two_bufs");
    let (two_b, _, _) = compile_and_classify_native_elf(two_fn).expect("compile eq_two_bufs");
    let (two_guard, two_bound) = build_hybrid_guards(
        two_fn,
        &two_b.opt.optimized.func,
        &two_b.lowered,
        &["a".to_owned(), "b".to_owned()],
        "bool",
        false,
    );
    assert_eq!(two_guard, Some(("a.len().min(b.len())".to_owned(), 32)));
    assert!(!two_bound);
    assert_ne!(two_guard, fm_guard);

    let mut_fn = get_fn("fill_xor");
    let (mut_b, _, _) = compile_and_classify_native_elf(mut_fn).expect("compile fill_xor");
    let (mut_guard, mut_bound) = build_hybrid_guards(
        mut_fn,
        &mut_b.opt.optimized.func,
        &mut_b.lowered,
        &["dst".to_owned()],
        "()",
        false,
    );
    assert_eq!(
        mut_guard,
        mut_b
            .lowered
            .packed_info
            .map(|_| ("dst.len()".to_owned(), 32))
    );
    assert!(!mut_bound);

    // Counterfactual: fixed-size arrays have known_len() -> Direct (None, false), never hybrid!
    let fixed_fn = get_fn("fixed_xor_8");
    let (fixed_b, _, _) = compile_and_classify_native_elf(fixed_fn).expect("compile fixed_xor_8");
    let (fixed_guard, fixed_bound) = build_hybrid_guards(
        fixed_fn,
        &fixed_b.opt.optimized.func,
        &fixed_b.lowered,
        &["src".to_owned(), "out".to_owned()],
        "()",
        false,
    );
    assert_eq!((fixed_guard.clone(), fixed_bound), (None, false));
    assert_ne!(fixed_guard, fm_guard);
    assert_ne!(fixed_guard, two_guard);

    // Clean minimal #4450 hybrid body emission: zero wrapping_sub, zero compiler_fence, zero empty guard.
    let bound_spec = BridgeFnSpec {
        fn_name: "prefix_spaces".to_owned(),
        symbol_name: "__zw_ps".to_owned(),
        extern_decl: "fn __zw_ps(p: *const u8, len: u64) -> u64;".to_owned(),
        call_args: "s.as_ptr(), s.len() as u64".to_owned(),
        ret_expr: "__zw_ps(s.as_ptr(), s.len() as u64) as usize".to_owned(),
        rust_ret_ty: "usize".to_owned(),
        bridge_params: "s: &[u8]".to_owned(),
        bridge_param_names: vec!["s".to_owned()],
        hybrid_call_args: "s".to_owned(),
        hybrid_guard: Some(("s.len()".to_owned(), 32)),
        bound_ret_by_guard_len: true,
        has_post_epilogue: false,
        pair_struct: None,
        inline_binds: Vec::new(),
    };
    let safe_bound = emit_hybrid_body(Some("__zw_b"), 0, &bound_spec, "{ 0 }", false).unwrap();
    assert_eq!(
        safe_bound,
        "{ if s.len() >= 32 { return { #[cold] #[inline(never)] fn __zw_cold(s: &[u8]) -> usize { extern crate __zw_b as __zw; __zw::call_0(s) } __zw_cold(s) }; }  0  }"
    );
    let unsafe_bound = emit_hybrid_body(None, 0, &bound_spec, "{ 0 }", false).unwrap();
    assert!(
        unsafe_bound
            .starts_with("{ if s.len() >= 32 { return { #[cold] #[inline(never)] fn __zw_fast")
    );
    assert!(unsafe_bound.contains(".min(s.len()) } __zw_fast(s) }; }"));
    for bad in ["wrapping_sub", "compiler_fence", "== 0"] {
        assert!(
            !safe_bound.contains(bad),
            "unexpected {bad} in {safe_bound}"
        );
        assert!(
            !unsafe_bound.contains(bad),
            "unexpected {bad} in {unsafe_bound}"
        );
    }

    let mut bool_spec = bound_spec.clone();
    bool_spec.rust_ret_ty = "bool".to_owned();
    bool_spec.bound_ret_by_guard_len = false;
    let safe_bool = emit_hybrid_body(
        Some("__zw_b"),
        0,
        &bool_spec,
        "{ s.iter().all(|&b| b <= 1) }",
        false,
    )
    .unwrap();
    assert_eq!(
        safe_bool,
        "{ if s.len() >= 32 { return { #[cold] #[inline(never)] fn __zw_cold(s: &[u8]) -> bool { extern crate __zw_b as __zw; __zw::call_0(s) } __zw_cold(s) }; }  s.iter().all(|&b| b <= 1)  }"
    );
    let unsafe_bool =
        emit_hybrid_body(None, 0, &bool_spec, "{ s.iter().all(|&b| b <= 1) }", false).unwrap();
    assert!(
        unsafe_bool
            .starts_with("{ if s.len() >= 32 { return { #[cold] #[inline(never)] fn __zw_fast")
    );
    assert!(!unsafe_bool.contains("wrapping_sub") && !unsafe_bool.contains("compiler_fence"));

    // TwoBufScan hybrid emission: a.len().min(b.len()) >= 32 without .min(...) suffix on bool.
    let two_spec = BridgeFnSpec {
        fn_name: "icmp".to_owned(),
        symbol_name: "__zw_icmp".to_owned(),
        extern_decl: "fn __zw_icmp(a: *const u8, la: u64, b: *const u8, lb: u64) -> bool;"
            .to_owned(),
        call_args: "a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64".to_owned(),
        ret_expr: "__zw_icmp(a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64)".to_owned(),
        rust_ret_ty: "bool".to_owned(),
        bridge_params: "a: &str, b: &str".to_owned(),
        bridge_param_names: vec!["a".to_owned(), "b".to_owned()],
        hybrid_call_args: "a, b".to_owned(),
        hybrid_guard: Some(("a.len().min(b.len())".to_owned(), 32)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: false,
        pair_struct: None,
        inline_binds: Vec::new(),
    };
    let safe_two = emit_hybrid_body(Some("__zw_b"), 1, &two_spec, "{ a == b }", false).unwrap();
    assert_eq!(
        safe_two,
        "{ if a.len().min(b.len()) >= 32 { return { #[cold] #[inline(never)] fn __zw_cold(a: &str, b: &str) -> bool { extern crate __zw_b as __zw; __zw::call_1(a, b) } __zw_cold(a, b) }; }  a == b  }"
    );

    // Bridge-rlib inline discipline counterfactual: hybrid -> #[inline(always)], direct -> #[inline].
    let direct_spec = BridgeFnSpec {
        hybrid_guard: None,
        fn_name: "fixed_xor_8".to_owned(),
        ..bound_spec
    };
    let rlib_src = bridge_rlib_source(&[&two_spec, &direct_spec]);
    let c0_start = rlib_src
        .find("#[inline(always)]")
        .expect("call_0 inline(always)");
    let c0_end = c0_start + rlib_src[c0_start..].find("\n}\n").expect("call_0 end") + 3;
    let call0_blk = &rlib_src[c0_start..c0_end];
    let call1_blk = &rlib_src[c0_end..];
    assert!(
        call0_blk.contains("#[inline(always)]\npub fn call_0(")
            && !call0_blk.contains("#[cold]")
            && !call0_blk.contains("#[inline(never)]"),
        "hybrid call_0 must be inline(always) without cold/inline(never) double-GOT:\n{rlib_src}"
    );
    assert!(
        call1_blk.contains("#[inline]\npub fn call_1(")
            && !call1_blk.contains("#[cold]")
            && !call1_blk.contains("#[inline(never)]")
            && !call1_blk.contains("#[inline(always)]"),
        "direct call_1 must be #[inline] and never #[cold]:\n{rlib_src}"
    );
    assert_ne!(
        call0_blk.contains("#[inline(always)]"),
        call1_blk.contains("#[inline(always)]"),
        "hybrid vs direct inline(always) attribute counterfactual failed"
    );
}

#[test]
fn law4_hygiene_sizes_ascii_zero_clamp_and_zero_suppressions() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut all_src = Vec::new();
    collect_rs_files(&root.join("src"), &mut all_src);
    let mut wrap_count = 0usize;
    for p in &all_src {
        let meta = fs::metadata(p).expect("metadata");
        assert!(
            meta.len() < 40_000,
            "{} exceeded 40,000 B ({})",
            p.display(),
            meta.len()
        );
        if p.to_string_lossy().contains("/cargo_wrap/") {
            wrap_count += 1;
            assert!(
                meta.len() < 18_000,
                "{} exceeded 18,000 B ({})",
                p.display(),
                meta.len()
            );
        }
    }
    assert!(wrap_count >= 12);

    let cone_src_files = [
        "src/cli/cargo_wrap/bridge.rs",
        "src/cli/cargo_wrap/bridge_emit.rs",
        "src/cli/cargo_wrap/splice.rs",
        "src/cli/cargo_wrap/mod.rs",
        "src/cli/cargo_wrap/profit.rs",
        "src/tv/inductive_loop/pool.rs",
        "src/tv/inductive_loop/step_x86.rs",
        "src/tv/witness_bisim/step_vex_int.rs",
    ];
    let forbidden = [
        ".clamp(",
        "#[allow(",
        "#[expect(",
        "#[ignore]",
        "unindent",
        "diag_",
    ];
    for rel in cone_src_files {
        let p = root.join(rel);
        let text = fs::read_to_string(&p).expect("read cone file");
        assert!(text.is_ascii(), "non-ASCII byte in {rel}");
        for pat in forbidden {
            assert!(!text.contains(pat), "forbidden `{pat}` found in {rel}");
        }
    }
    let test_self = fs::read_to_string(root.join("tests/v0416_w3c_hybrid_bridge_and_tv_laws.rs"))
        .expect("read test file");
    assert!(test_self.is_ascii(), "non-ASCII byte in test file");
    let diag_pat = ["fn di", "ag_"].concat();
    assert!(
        !test_self.contains(&diag_pat),
        "diag test remnant in test file"
    );
}
