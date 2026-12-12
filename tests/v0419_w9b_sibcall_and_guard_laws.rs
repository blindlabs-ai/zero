//! Wave-9 Lane B laws: single-hop `#![forbid(unsafe_code)]` cold sibcall,
//! `d == 0` fast-exit guard ordering, and decoupled `1-vec` / `16B XMM` / high-`c_scalar`
//! analytical cutoffs matching `ZeroQdrantFpSpec.decoupledCutoffElems`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::packed_base_reg_map;
use zero::asm::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass,
    verify_elf64_object,
};
use zero::cli::archive::emit_unix_ar_archive;
use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::{bridge_rlib_source, emit_hybrid_body};
use zero::cli::offload_tier::{
    compute_hybrid_cutoff_elems, hybrid_cutoff_elems, hybrid_cutoff_elems_decoupled,
};
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::ir::{
    AluKind, ArchProfile, ElemTy, Function, MachineOp, MachineOperand, PhysReg, RegMap, RvsdgModule,
};
use zero::monoid::classify_twobuf_reduce_with_fp_flag;
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        p.push(format!("zero_w9b_{tag}_{pid}_{nanos}"));
        fs::create_dir_all(&p).expect("mkdir temp");
        Self { path: p }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn dot_spec(cutoff: usize) -> BridgeFnSpec {
    BridgeFnSpec {
        fn_name: "dot_u8".to_owned(),
        symbol_name: "zero___zw_test_dot".to_owned(),
        extern_decl: "fn zero___zw_test_dot(a: *const u8, la: u64, b: *const u8, lb: u64) -> i32;"
            .to_owned(),
        call_args: "a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64".to_owned(),
        ret_expr:
            "unsafe { zero___zw_test_dot(a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64) }"
                .to_owned(),
        rust_ret_ty: "i32".to_owned(),
        bridge_params: "a: &[u8], b: &[u8]".to_owned(),
        bridge_param_names: vec!["a".to_owned(), "b".to_owned()],
        hybrid_call_args: "a, b".to_owned(),
        hybrid_guard: Some(("a.len().min(b.len())".to_owned(), cutoff)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: false,
        pair_struct: None,
        inline_binds: Vec::new(),
    }
}

fn cos_spec(cutoff: usize) -> BridgeFnSpec {
    BridgeFnSpec {
        fn_name: "cos_u8".to_owned(),
        symbol_name: "__zw_test_cos".to_owned(),
        extern_decl:
            "fn __zw_test_cos(a: *const u8, la: u64, b: *const u8, lb: u64) -> ZeroCos3;"
                .to_owned(),
        call_args: "a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64".to_owned(),
        ret_expr: "unsafe { let _r = __zw_test_cos(a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64); if _r.1 == 0 || _r.2 == 0 { 0.0f32 } else { (_r.0 as f32) / (::core::arch::x86_64::_mm_cvtss_f32(::core::arch::x86_64::_mm_sqrt_ss(::core::arch::x86_64::_mm_set_ss(_r.1 as f32))) * ::core::arch::x86_64::_mm_cvtss_f32(::core::arch::x86_64::_mm_sqrt_ss(::core::arch::x86_64::_mm_set_ss(_r.2 as f32)))) } }".to_owned(),
        rust_ret_ty: "f32".to_owned(),
        bridge_params: "a: &[u8], b: &[u8]".to_owned(),
        bridge_param_names: vec!["a".to_owned(), "b".to_owned()],
        hybrid_call_args: "a, b".to_owned(),
        hybrid_guard: Some(("a.len().min(b.len())".to_owned(), cutoff)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: true,
        pair_struct: Some("#[repr(C)] struct ZeroCos3(i32, i32, i32);"),
        inline_binds: Vec::new(),
    }
}

fn compile_crate_mir(name: &str, src: &str) -> RvsdgModule {
    static NEXT_NONCE: AtomicU64 = AtomicU64::new(0);
    let mut s = 0x517c_c1b7_2722_0a95u64 ^ NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
    let nonce = splitmix64(&mut s);
    let root =
        std::env::temp_dir().join(format!("zero_w9b_mir_{nonce:016x}_{}", std::process::id()));
    fs::create_dir_all(&root).expect("mkdir");
    let rs = root.join("lib.rs");
    let mir = root.join("out.mir");
    fs::write(&rs, src).expect("write rs");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            name,
            "--edition",
            "2021",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-A",
            "warnings",
            "-o",
            mir.to_str().unwrap(),
            rs.to_str().unwrap(),
        ])
        .output()
        .expect("run rustc");
    assert!(
        out.status.success(),
        "rustc failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mir_text = fs::read_to_string(&mir).expect("read mir");
    let _ = fs::remove_dir_all(&root);
    let pairs = parse_mir_crate_text(&mir_text).expect("parse_mir_crate_text");
    RvsdgModule {
        name: name.to_owned(),
        functions: pairs.into_iter().map(|(_, f)| f).collect(),
        entry: 0,
    }
}

fn prep_for_offload(orig_mod: &RvsdgModule, fid: usize) -> Function {
    let budget = InlineBudget {
        max_callee_nodes: 256,
        max_depth: 4,
        max_module_growth: 65536 / 16,
        ..InlineBudget::default()
    };
    let mut work_mod = orig_mod.clone();
    work_mod.entry = fid;
    let _ = inline_pure_dag(&mut work_mod, fid, budget).expect("inline_pure_dag");
    let mut cur = work_mod.functions[fid].clone();
    chordal_ra::apply_pre_ra_collapse(&mut cur, None, None);
    collapse_pure_gammas_and_hoist_bounds(&mut cur);
    let elab = elaborate_function_with_config(&cur, ElabConfig::default()).expect("elaborate");
    if elab.func != cur {
        cur = elab.func;
    }
    chordal_ra::apply_pre_ra_collapse(&mut cur, None, None);
    cur
}

fn mk_instr(op: LoweredOp, class: SelectedClass) -> LoweredInstr {
    LoweredInstr {
        op,
        class,
        source_node: None,
        witness_op: MachineOp::NopMarker,
    }
}

fn compile_dot_elf_archive(dir: &Path) -> PathBuf {
    let rmod = compile_crate_mir(
        "w9b_dot_k",
        r#"
pub fn dot_u8(a: &[u8], b: &[u8]) -> i32 {
    let mut acc = 0i32;
    for (x, y) in a.iter().zip(b) {
        acc = acc.wrapping_add((*x as i32) * (*y as i32));
    }
    acc
}
"#,
    );
    let mut f = prep_for_offload(&rmod, 0);
    f.name = "__zw_test_dot".to_owned();
    let bundle =
        compile_and_verify_function(&f, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function");
    let CertifiedArtifact::X86Object(obj) = bundle.artifact else {
        panic!("expected X86Object");
    };
    let elf = verify_elf64_object(&obj.elf_bytes).expect("verify elf");
    assert_eq!(
        elf.symbols.first().map(|s| s.name.as_str()),
        Some("zero___zw_test_dot")
    );
    let ar_path = dir.join("libzw_dot.a");
    let ar_bytes = emit_unix_ar_archive(&[("zw_dot.o", obj.elf_bytes.as_slice())]).expect("ar");
    fs::write(&ar_path, &ar_bytes).expect("write ar");
    ar_path
}

#[test]
fn law1_single_hop_cold_sibcall_drops_got_hops_across_all_editions() {
    let tmp = TempDir::new("sibcall");
    let _ = compile_dot_elf_archive(&tmp.path);

    let hybrid = dot_spec(32);
    let direct = BridgeFnSpec {
        symbol_name: "__zw_test_dot_direct".to_owned(),
        extern_decl: "fn __zw_test_dot_direct(a: *const u8, la: u64, b: *const u8, lb: u64) -> i32;"
            .to_owned(),
        ret_expr:
            "unsafe { __zw_test_dot_direct(a.as_ptr(), a.len() as u64, b.as_ptr(), b.len() as u64) }"
                .to_owned(),
        hybrid_guard: None,
        ..dot_spec(32)
    };
    let rlib_src = bridge_rlib_source(&[&hybrid, &direct]);
    assert!(rlib_src.contains("#[inline(always)]\npub fn call_0("));
    assert!(rlib_src.contains("#[inline]\npub fn call_1("));
    assert!(!rlib_src.contains("#[cold]"));
    assert!(!rlib_src.contains("#[inline(never)]"));

    let bridge_rs = tmp.path.join("bridge.rs");
    fs::write(&bridge_rs, &rlib_src).expect("write bridge.rs");

    let body = emit_hybrid_body(
        Some("__zw_b"),
        0,
        &hybrid,
        "{\n    let mut acc = 0i32;\n    for (x, y) in a.iter().zip(b) { acc = acc.wrapping_add((*x as i32) * (*y as i32)); }\n    acc\n}",
        false,
    )
    .expect("emit hybrid");
    assert!(body.contains("#[cold] #[inline(never)] fn __zw_cold(a: &[u8], b: &[u8]) -> i32"));
    assert!(body.contains("__zw::call_0(a, b)"));

    let lib_src = format!(
        "#![forbid(unsafe_code)]\n#![no_std]\npub fn dot_u8(a: &[u8], b: &[u8]) -> i32 {body}\n"
    );
    let lib_rs = tmp.path.join("lib.rs");
    fs::write(&lib_rs, &lib_src).expect("write lib.rs");

    for ed in ["2015", "2018", "2021", "2024"] {
        let br_rlib = tmp.path.join(format!("lib__zw_b_{ed}.rlib"));
        let out_br = Command::new("rustc")
            .args([
                "--crate-type",
                "rlib",
                "--edition",
                ed,
                "--crate-name",
                "__zw_b",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "-L",
                &format!("native={}", tmp.path.display()),
                "-l",
                "static:+bundle=zw_dot",
                "-o",
            ])
            .arg(&br_rlib)
            .arg(&bridge_rs)
            .output()
            .expect("rustc bridge");
        assert!(
            out_br.status.success(),
            "bridge ed={ed} failed: {}",
            String::from_utf8_lossy(&out_br.stderr)
        );
        let user_rlib = tmp.path.join(format!("libuser_{ed}.rlib"));
        let out_user = Command::new("rustc")
            .args([
                "--crate-type",
                "rlib",
                "--edition",
                ed,
                "--crate-name",
                "user_probe",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "--extern",
            ])
            .arg(format!("__zw_b={}", br_rlib.display()))
            .arg("-o")
            .arg(&user_rlib)
            .arg(&lib_rs)
            .output()
            .expect("rustc user");
        assert!(
            out_user.status.success(),
            "user ed={ed} failed: {}",
            String::from_utf8_lossy(&out_user.stderr)
        );
    }

    let main_rs = tmp.path.join("main.rs");
    fs::write(
        &main_rs,
        r#"
extern crate user_probe;
fn main() {
    let mut a = [0u8; 64];
    let mut b = [0u8; 64];
    for i in 0..64 {
        a[i] = (i as u8).wrapping_add(1);
        b[i] = (i as u8).wrapping_mul(3).wrapping_add(2);
    }
    let d0 = user_probe::dot_u8(std::hint::black_box(&a[..0]), std::hint::black_box(&b[..0]));
    let d1 = user_probe::dot_u8(std::hint::black_box(&a[..32]), std::hint::black_box(&b[..32]));
    let d2 = user_probe::dot_u8(std::hint::black_box(&a), std::hint::black_box(&b));
    assert_eq!(d0, 0);
    assert_ne!(d1, d2);
    println!("{d0} {d1} {d2}");
}
"#,
    )
    .expect("write main.rs");
    let bin_path = tmp.path.join("probe_bin");
    let out_bin = Command::new("rustc")
        .args([
            "--crate-type",
            "bin",
            "--edition",
            "2024",
            "-C",
            "opt-level=3",
            "-D",
            "warnings",
            "-L",
            &format!("dependency={}", tmp.path.display()),
            "--extern",
        ])
        .arg(format!(
            "user_probe={}",
            tmp.path.join("libuser_2024.rlib").display()
        ))
        .arg("-o")
        .arg(&bin_path)
        .arg(&main_rs)
        .output()
        .expect("rustc bin");
    assert!(
        out_bin.status.success(),
        "bin failed: {}",
        String::from_utf8_lossy(&out_bin.stderr)
    );
    let run_out = Command::new(&bin_path).output().expect("exec probe_bin");
    assert!(run_out.status.success());

    let nm_out = Command::new("nm")
        .args(["-C"])
        .arg(&bin_path)
        .output()
        .expect("nm");
    let nm_txt = String::from_utf8_lossy(&nm_out.stdout);
    assert!(
        !nm_txt.contains("call_0"),
        "#[inline(always)] bridge shim must leave 0 out-of-line call_0 symbols:\n{nm_txt}"
    );
    assert!(
        nm_txt.contains("__zw_cold"),
        "caller-side __zw_cold symbol expected:\n{nm_txt}"
    );

    let obj_out = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&bin_path)
        .output()
        .expect("objdump");
    let obj_txt = String::from_utf8_lossy(&obj_out.stdout);
    let cold_pos = obj_txt.find("__zw_cold").expect("__zw_cold in objdump");
    let cold_slice = &obj_txt[cold_pos..obj_txt.len().min(cold_pos + 320)];
    let got_jmps = cold_slice.matches("jmp    QWORD PTR").count()
        + cold_slice.matches("jmp QWORD PTR").count();
    assert!(
        got_jmps <= 1,
        "__zw_cold must have <= 1 GOT jump (0 double-GOT):\n{cold_slice}"
    );
}

#[test]
fn law2_cosine_zero_d0_fast_exit_precedes_cutoff_while_non_epilogue_stays_clean() {
    let bound = BridgeFnSpec {
        bound_ret_by_guard_len: true,
        rust_ret_ty: "usize".to_owned(),
        ..dot_spec(32)
    };
    let bound_body = emit_hybrid_body(Some("__zw_b"), 0, &bound, "{ 0 }", false).expect("bound");
    assert!(
        !bound_body.contains("== 0"),
        "non-epilogue bound_spec must NOT add == 0 check: {bound_body}"
    );

    let cos = cos_spec(44);
    let cos_orig = r#"{
    let (mut dot, mut n1, mut n2) = (0i32, 0i32, 0i32);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as i32) * (*y as i32);
        n1 += (*x as i32) * (*x as i32);
        n2 += (*y as i32) * (*y as i32);
    }
    if n1 == 0 || n2 == 0 { return 0.0; }
    dot as f32 / ((n1 as f32).sqrt() * (n2 as f32).sqrt())
}"#;
    let cos_body = emit_hybrid_body(Some("__zw_b"), 0, &cos, cos_orig, false).expect("cos");
    assert_ne!(cos_body, bound_body);
    let z_idx = cos_body
        .find("if __zw_n == 0 { return 0.0f32; }")
        .expect("d=0 fast exit");
    let c_idx = cos_body.find("if __zw_n >= 44").expect("cutoff check");
    assert!(
        z_idx < c_idx,
        "d=0 check must precede cutoff check: {cos_body}"
    );

    // Compile standalone binary & verify objdump places `test`+`je` strictly before `cmp 0x2b`+`ja`.
    let tmp = TempDir::new("cos_d0");
    let c_stub = tmp.path.join("cos_stub.c");
    fs::write(
        &c_stub,
        r#"
#include <stdint.h>
typedef struct { int32_t d; int32_t n1; int32_t n2; } ZeroCos3;
ZeroCos3 __zw_test_cos(const uint8_t *a, uint64_t la, const uint8_t *b, uint64_t lb) {
    uint64_t n = la < lb ? la : lb;
    int32_t d = 0, n1 = 0, n2 = 0;
    for (uint64_t i = 0; i < n; i++) {
        d += (int32_t)a[i] * (int32_t)b[i];
        n1 += (int32_t)a[i] * (int32_t)a[i];
        n2 += (int32_t)b[i] * (int32_t)b[i];
    }
    ZeroCos3 out = { d, n1, n2 };
    return out;
}
"#,
    )
    .expect("write c");
    let o_path = tmp.path.join("cos_stub.o");
    let a_path = tmp.path.join("libzw_cos.a");
    assert!(
        Command::new("cc")
            .args(["-O3", "-c"])
            .arg(&c_stub)
            .arg("-o")
            .arg(&o_path)
            .status()
            .expect("cc")
            .success()
    );
    assert!(
        Command::new("ar")
            .args(["rcs"])
            .arg(&a_path)
            .arg(&o_path)
            .status()
            .expect("ar")
            .success()
    );

    let br_rs = tmp.path.join("bridge.rs");
    let br_rlib = tmp.path.join("lib__zw_b.rlib");
    fs::write(&br_rs, bridge_rlib_source(&[&cos])).expect("write br");
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type",
                "rlib",
                "--edition",
                "2024",
                "--crate-name",
                "__zw_b",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "-L",
                &format!("native={}", tmp.path.display()),
                "-l",
                "static:+bundle=zw_cos",
                "-o",
            ])
            .arg(&br_rlib)
            .arg(&br_rs)
            .status()
            .expect("rustc br")
            .success()
    );

    let lib_rs = tmp.path.join("lib.rs");
    fs::write(
        &lib_rs,
        format!(
            "#![forbid(unsafe_code)]\n#[inline(never)]\npub fn cos_u8(a: &[u8], b: &[u8]) -> f32 {cos_body}\n"
        ),
    )
    .expect("write lib");
    let lib_rlib = tmp.path.join("libcos_probe.rlib");
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type",
                "rlib",
                "--edition",
                "2024",
                "--crate-name",
                "cos_probe",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "--extern",
            ])
            .arg(format!("__zw_b={}", br_rlib.display()))
            .arg("-o")
            .arg(&lib_rlib)
            .arg(&lib_rs)
            .status()
            .expect("rustc lib")
            .success()
    );

    let main_rs = tmp.path.join("main.rs");
    fs::write(
        &main_rs,
        r#"
extern crate cos_probe;
fn main() {
    let a = [3u8; 64];
    let b = [4u8; 64];
    let c0 = cos_probe::cos_u8(std::hint::black_box(&a[..0]), std::hint::black_box(&b[..0]));
    let c1 = cos_probe::cos_u8(std::hint::black_box(&a), std::hint::black_box(&b));
    assert_eq!(c0, 0.0);
    assert!((c1 - 1.0).abs() < 1e-5);
}
"#,
    )
    .expect("write main");
    let bin_path = tmp.path.join("cos_bin");
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type",
                "bin",
                "--edition",
                "2024",
                "-C",
                "opt-level=3",
                "-D",
                "warnings",
                "-L",
                &format!("dependency={}", tmp.path.display()),
                "--extern",
            ])
            .arg(format!("cos_probe={}", lib_rlib.display()))
            .arg("-o")
            .arg(&bin_path)
            .arg(&main_rs)
            .status()
            .expect("rustc bin")
            .success()
    );
    assert!(
        Command::new(&bin_path)
            .status()
            .expect("run cos_bin")
            .success()
    );

    let obj = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&bin_path)
        .output()
        .expect("objdump");
    let obj_txt = String::from_utf8_lossy(&obj.stdout);
    let fn_pos = obj_txt.find("9cos_probe6cos_u8").expect("cos_u8 symbol");
    let fn_body = &obj_txt[fn_pos..obj_txt.len().min(fn_pos + 600)];
    let test_pos = fn_body
        .find("test   ")
        .or_else(|| fn_body.find("test\t"))
        .expect("test insn");
    let cmp_pos = fn_body.find("0x2b").expect("cutoff 0x2b");
    assert!(
        test_pos < cmp_pos,
        "d==0 test must precede cutoff cmp 0x2b in cos_u8:\n{fn_body}"
    );
}

#[test]
fn law3_decoupled_cutoff_matches_lean_spec_and_1vec_16b_xmm_tiers() {
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    for _ in 0..256 {
        let vec_w = 4 + (splitmix64(&mut seed) % 29);
        let unroll = 1 + (splitmix64(&mut seed) % 8);
        let min_vec = 1 + (splitmix64(&mut seed) % (unroll * vec_w));
        let c_scalar = 50 + (splitmix64(&mut seed) % 800);
        let c_vec = 1 + (splitmix64(&mut seed) % (c_scalar * vec_w - 1));
        let c_call = 100 + (splitmix64(&mut seed) % 20_000);

        let dec = hybrid_cutoff_elems_decoupled(c_scalar, c_vec, c_call, min_vec, vec_w);
        assert!(dec >= min_vec);
        assert!(
            (dec as u128) * (c_vec as u128) + (c_call as u128) * (vec_w as u128)
                <= (dec as u128) * (c_scalar as u128) * (vec_w as u128)
        );
        if dec > min_vec {
            let below = dec - 1;
            assert!(
                (below as u128) * (c_scalar as u128) * (vec_w as u128)
                    < (below as u128) * (c_vec as u128) + (c_call as u128) * (vec_w as u128)
            );
        }
        assert_eq!(
            hybrid_cutoff_elems_decoupled(c_scalar, c_vec, c_call, unroll * vec_w, vec_w),
            hybrid_cutoff_elems(c_scalar, c_vec, c_call, unroll, vec_w)
        );
    }

    // Real MIR f32 1-ymm tier -> cutoff == 8 (decoupled from 4*8 == 32).
    let rmod = compile_crate_mir(
        "w9b_tier_probe",
        r#"
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n { acc += a[i] * b[i]; }
    acc
}
pub fn scan_num(bytes: &[u8]) -> bool {
    for &b in bytes {
        if !(b >= b'0' && b <= b'9') { return false; }
    }
    true
}
"#,
    );
    let dot_idx = rmod
        .functions
        .iter()
        .position(|f| f.name.ends_with("dot_f32"))
        .expect("dot_f32");
    let scan_idx = rmod
        .functions
        .iter()
        .position(|f| f.name.ends_with("scan_num"))
        .expect("scan_num");
    let dot_f = prep_for_offload(&rmod, dot_idx);
    let spec = classify_twobuf_reduce_with_fp_flag(&dot_f, None, true).expect("dot_f32 spec");
    let dot_lf = try_lower_twobuf_reduce_spec(
        &dot_f,
        &packed_base_reg_map(&dot_f, ArchProfile::X86_64Avx2).expect("map"),
        ArchProfile::X86_64Avx2,
        &spec,
    )
    .expect("dot_lf");
    assert_eq!(compute_hybrid_cutoff_elems(&dot_f, &dot_lf, false), 8);

    // Counterfactual: synthetic 16B XMM block drops byte_class_scan cutoff 32 -> 16,
    // whereas adding a 32B Store (hex_encode shape) disables block_is_xmm16_only (stays 32).
    let scan_f = prep_for_offload(&rmod, scan_idx);
    let mk_scan_lf = |with_32b_store: bool| {
        let mut instrs = vec![mk_instr(
            LoweredOp::Load {
                dst: PhysReg::vec(0),
                buf: 0,
                idx: None,
                disp: 0,
                elem_ty: ElemTy::U8,
                vec_lanes: 16,
            },
            SelectedClass::VecU8x32,
        )];
        if with_32b_store {
            instrs.push(mk_instr(
                LoweredOp::Store {
                    buf: 0,
                    idx: None,
                    disp: 0,
                    src: PhysReg::vec(0),
                    elem_ty: ElemTy::U8,
                    vec_lanes: 32,
                },
                SelectedClass::VecU8x32,
            ));
        }
        LoweredFunction {
            name: "probe".to_owned(),
            profile: ArchProfile::X86_64Avx2,
            primary_class: SelectedClass::VecU8x32,
            reg_map: RegMap::default(),
            blocks: vec![
                LoweredBlock {
                    id: 0,
                    region: 0,
                    instrs,
                    align16: false,
                    is_loop_header: false,
                },
                LoweredBlock {
                    id: 1,
                    region: 0,
                    instrs: vec![mk_instr(LoweredOp::VZeroUpper, SelectedClass::Scalar64)],
                    align16: false,
                    is_loop_header: false,
                },
            ],
            scalar_param_regs: Vec::new(),
            scalar_param_tys: Vec::new(),
            buf_count: 1,
            buf_elems: vec![ElemTy::U8],
            buf_lanes: vec![32],
            buf_block_bytes: vec![32],
            buf_readonly: vec![true],
            buf_dyn_len: vec![true],
            return_tys: vec![ElemTy::Bool],
            packed_info: Some(PackedSimdInfo {
                class: SelectedClass::VecU8x32,
                lanes: 32,
                block_bytes: 32,
                is_counted_loop: false,
            }),
            has_theta: true,
        }
    };
    let c_xmm = compute_hybrid_cutoff_elems(&scan_f, &mk_scan_lf(false), false);
    let c_ymm = compute_hybrid_cutoff_elems(&scan_f, &mk_scan_lf(true), false);
    assert_eq!(c_xmm, 16, "pure 16B XMM scan must use cutoff 16");
    assert_eq!(
        c_ymm, 32,
        "32B Store block must reject xmm16 tier and stay >= 32"
    );
    assert_ne!(c_xmm, c_ymm);

    // Negative counterfactual: 8x i32 Load (32 bytes despite vec_lanes == 8 <= 16) rejects xmm16.
    let mut lf_i32_32b = mk_scan_lf(false);
    lf_i32_32b.blocks[0].instrs.push(mk_instr(
        LoweredOp::Load {
            dst: PhysReg::vec(1),
            buf: 0,
            idx: None,
            disp: 0,
            elem_ty: ElemTy::I32,
            vec_lanes: 8,
        },
        SelectedClass::VecI32x8,
    ));
    assert_eq!(
        compute_hybrid_cutoff_elems(&scan_f, &lf_i32_32b, false),
        32,
        "8x i32 (32B) Load must reject block_is_xmm16_only"
    );

    // Structural vpmaddwd counterfactual: Alu(Mul, I32, VecI16x16) lowers c_vec_step 4x vs VecI32x8.
    let rmod_u8 = compile_crate_mir(
        "w9b_vpmaddwd_probe",
        r#"
pub fn dot_u8_k(a: &[u8], b: &[u8]) -> i32 {
    let n = a.len().min(b.len());
    let mut acc = 0i32;
    for i in 0..n { acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32)); }
    acc
}
pub fn cos_u8_k(a: &[u8], b: &[u8]) -> (i32, i32, i32) {
    let n = a.len().min(b.len());
    let (mut d, mut n1, mut n2) = (0i32, 0i32, 0i32);
    for i in 0..n {
        let (x, y) = (a[i] as i32, b[i] as i32);
        d = d.wrapping_add(x * y);
        n1 = n1.wrapping_add(x * x);
        n2 = n2.wrapping_add(y * y);
    }
    (d, n1, n2)
}
"#,
    );
    let dot_u8_idx = rmod_u8
        .functions
        .iter()
        .position(|f| f.name.ends_with("dot_u8_k"))
        .expect("dot_u8_k");
    let cos_u8_idx = rmod_u8
        .functions
        .iter()
        .position(|f| f.name.ends_with("cos_u8_k"))
        .expect("cos_u8_k");
    let dot_u8_f = prep_for_offload(&rmod_u8, dot_u8_idx);
    let cos_u8_f = prep_for_offload(&rmod_u8, cos_u8_idx);
    let mk_widen_lf = |use_vpmaddwd: bool, tree_hreduce: bool| {
        let mut epi_instrs = vec![mk_instr(
            LoweredOp::SimdHReduceSum {
                dst: PhysReg::gpr(0),
                src: PhysReg::vec(2),
                tmp: PhysReg::vec(3),
                tmp2: PhysReg::vec(4),
                elem_ty: ElemTy::I32,
            },
            SelectedClass::VecI32x8,
        )];
        if tree_hreduce {
            let mut mask = [0u8; 32];
            mask[1] = 0xF0;
            epi_instrs.push(mk_instr(
                LoweredOp::Shuffle {
                    dst: PhysReg::vec(2),
                    lhs: PhysReg::vec(2),
                    rhs: PhysReg::vec(2),
                    mask,
                    lanes: 8,
                },
                SelectedClass::VecI32x8,
            ));
        }
        epi_instrs.push(mk_instr(LoweredOp::VZeroUpper, SelectedClass::Scalar64));
        LoweredFunction {
            name: "dot_u8_k".to_owned(),
            profile: ArchProfile::X86_64Avx2,
            primary_class: SelectedClass::VecI32x8,
            reg_map: RegMap::default(),
            blocks: vec![
                LoweredBlock {
                    id: 0,
                    region: 0,
                    instrs: vec![
                        mk_instr(
                            LoweredOp::LoadExtend {
                                dst: PhysReg::vec(0),
                                buf: 0,
                                idx: None,
                                disp: 0,
                                src_ty: ElemTy::U8,
                                dst_ty: ElemTy::U16,
                                lanes: 16,
                            },
                            SelectedClass::VecI16x16,
                        ),
                        mk_instr(
                            LoweredOp::Alu {
                                kind: AluKind::Mul,
                                dst: PhysReg::vec(2),
                                lhs: PhysReg::vec(0),
                                rhs: MachineOperand::Reg(PhysReg::vec(1)),
                                elem_ty: ElemTy::I32,
                            },
                            if use_vpmaddwd {
                                SelectedClass::VecI16x16
                            } else {
                                SelectedClass::VecI32x8
                            },
                        ),
                    ],
                    align16: false,
                    is_loop_header: false,
                },
                LoweredBlock {
                    id: 1,
                    region: 0,
                    instrs: epi_instrs,
                    align16: false,
                    is_loop_header: false,
                },
            ],
            scalar_param_regs: Vec::new(),
            scalar_param_tys: Vec::new(),
            buf_count: 2,
            buf_elems: vec![ElemTy::U8, ElemTy::U8],
            buf_lanes: vec![16, 16],
            buf_block_bytes: vec![16, 16],
            buf_readonly: vec![true, true],
            buf_dyn_len: vec![true, true],
            return_tys: if tree_hreduce {
                vec![ElemTy::I32; 3]
            } else {
                vec![ElemTy::I32]
            },
            packed_info: Some(PackedSimdInfo {
                class: SelectedClass::VecI32x8,
                lanes: 16,
                block_bytes: 16,
                is_counted_loop: false,
            }),
            has_theta: true,
        }
    };
    let c_vpmulld = compute_hybrid_cutoff_elems(&cos_u8_f, &mk_widen_lf(false, true), true);
    let c_vpmaddwd = compute_hybrid_cutoff_elems(&cos_u8_f, &mk_widen_lf(true, true), true);
    assert!(
        c_vpmaddwd < c_vpmulld && (33..=64).contains(&c_vpmaddwd),
        "vpmaddwd (0.5 cyc/op) must give strictly lower cutoff than vpmulld (2.0 cyc/op) on multi-ret tree-hreduce cosine shape: vpmaddwd={c_vpmaddwd} vs vpmulld={c_vpmulld}"
    );
    assert_eq!(
        compute_hybrid_cutoff_elems(&dot_u8_f, &mk_widen_lf(true, false), true),
        16,
        "single-ret non-tree widen SQ epilogue drops to floor 1*16"
    );
    assert_eq!(
        compute_hybrid_cutoff_elems(&dot_u8_f, &mk_widen_lf(true, false), false),
        16,
        "vpmaddwd without post-epilogue hits floor 1*16"
    );
    let _ = Function::new("unused");
}

#[test]
fn law4_lane_b_file_caps_ascii_no_clamp_and_zero_hardcoding() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dot_clamp = [".", "clamp("].concat();
    let col_clamp = ["::", "clamp("].concat();
    let forbidden_names = [
        "qdrant",
        "qrcodegen",
        "binfarce",
        "cosine_similarity_bytes",
        "is_alphanumeric",
        "is_numeric",
    ];
    for entry in fs::read_dir(root.join("src/cli/cargo_wrap")).expect("read cargo_wrap") {
        let p = entry.expect("entry").path();
        if p.extension().is_some_and(|e| e == "rs") {
            let len = fs::metadata(&p).expect("meta").len();
            assert!(len < 18_000, "{} exceeded 18,000 B ({len})", p.display());
            let txt = fs::read_to_string(&p).expect("read");
            assert!(txt.is_ascii(), "non-ASCII in {}", p.display());
            assert!(
                !txt.contains(&dot_clamp),
                "forbidden .clamp( in {}",
                p.display()
            );
            assert!(
                !txt.contains(&col_clamp),
                "forbidden ::clamp( in {}",
                p.display()
            );
            for bad in forbidden_names {
                assert!(!txt.contains(bad), "hardcoding `{bad}` in {}", p.display());
            }
        }
    }
    for rel in [
        "src/cli/offload_tier.rs",
        "tests/v0419_w9b_sibcall_and_guard_laws.rs",
    ] {
        let p = root.join(rel);
        let len = fs::metadata(&p).expect("meta").len();
        assert!(len < 40_000, "{rel} exceeded 40,000 B ({len})");
        let txt = fs::read_to_string(&p).expect("read");
        assert!(txt.is_ascii(), "non-ASCII in {rel}");
        if rel.starts_with("src/") {
            for bad in forbidden_names {
                assert!(!txt.contains(bad), "hardcoding `{bad}` in {rel}");
            }
        }
    }
}
