#![forbid(unsafe_code)]

//! V0.4.20 Wave-10 Lane-C Direct 5-Byte rel32, Full RELRO + BIND_NOW,
//! Unified Inline-Dispatcher + `__zw_slow` Alignment, and Short-Slice Floor Laws:
//! - Law 1: Live `zero cargo` PIE `bin` and `cdylib` ELFs emit `0` `jmp/call QWORD PTR`
//!   (`ff 25` / `ff 15`), `0` `.got` relocs for `__zero_wrap_*`, 5-byte `e8`/`e9`
//!   `rel32`, and `GNU_RELRO` + `BIND_NOW` (with counterfactual proving PLT/GOT
//!   reappears when `-C relro-level=partial` and `-Wl,--relax,-Bsymbolic-functions`
//!   are omitted).
//! - Law 2: `min_vec_elems >= 16` on nibble-LUT scans (`c0d_scalar >= 350`) and
//!   `xor_popcnt_u64` cutoff `>= 4` (`8`).
//! - Law 3: Unified inline-dispatcher + `#[inline(never)] fn __zw_slow` alignment
//!   and safe-capture counterfactuals, plus live ELF verification of `0` entry pushes
//!   before `cmp cutoff` on short-slice hybrid wrappers.
//! - Law 4: `decoupled_cutoff` monotonicity across `non_mem_rets >= 2` and
//!   `callee_saved` (`17..=24` crossing), plus strict file-size/ASCII/hygiene caps.

#[path = "common/rng.rs"]
mod rng;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use rng::splitmix64;
use zero::asm::LoweredFunction;
use zero::cli::cargo_wrap::args::{RustcInvocation, build_shadow_rustc_args};
use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::{emit_hybrid_body, should_inject_inline};
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::offload_tier::{
    compile_and_classify_native_elf, compute_hybrid_cutoff_elems, hybrid_cutoff_elems_decoupled,
};
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::ir::{ElemTy, Function, PhysReg, RvsdgModule};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("zero_v0420_w10c_{tag}_{}_{id}", std::process::id()));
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

fn run_zero_cargo(proj: &Path, target: &Path, subcmd: &[&str]) -> Output {
    Command::new(zero_cli_bin())
        .current_dir(proj)
        .arg("cargo")
        .args(subcmd)
        .env("CARGO_TARGET_DIR", target)
        .env("ZERO_WRAP", "1")
        .env("ZERO_WRAP_STRICT", "1")
        .env_remove("ZERO_WRAP_ALL_FNS")
        .env_remove("ZERO_WRAP_TV")
        .env_remove("ZERO_Z3_WORKERS")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN")
        .output()
        .expect("spawn zero-cli cargo")
}

fn run_tool(bin: &str, args: &[&str]) -> String {
    let out = Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("spawn {bin} {:?}: {e}", args));
    assert!(
        out.status.success(),
        "{bin} {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn find_files_named(dir: &Path, file_name: &str, prefix: &str, ext: &str) -> Vec<PathBuf> {
    fn walk(dir: &Path, file_name: &str, prefix: &str, ext: &str, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, file_name, prefix, ext, out);
            } else if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                if !file_name.is_empty() && n == file_name {
                    out.push(p);
                } else if file_name.is_empty() && n.starts_with(prefix) && n.ends_with(ext) {
                    out.push(p);
                }
            }
        }
    }
    let mut hits = Vec::new();
    walk(dir, file_name, prefix, ext, &mut hits);
    hits
}

fn compile_crate_mir(name: &str, src: &str) -> RvsdgModule {
    let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nonce = splitmix64(&mut s);
    let root = env::temp_dir().join(format!("zero_w10c_mir_{nonce:016x}_{}", std::process::id()));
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

fn verify_elf_direct_rel32_and_relro(elf_path: &Path, label: &str) {
    let p_str = elf_path.to_str().expect("utf8 elf path");
    let objdump = run_tool("objdump", &["-d", "-M", "intel", p_str]);
    assert!(
        objdump.contains("__zero_wrap_"),
        "{label}: expected __zero_wrap_ symbol in disassembly"
    );

    let mut rel32_hits = 0usize;
    for line in objdump.lines() {
        if !line.contains("__zero_wrap_") {
            continue;
        }
        let is_branch = line.contains("\tcall ") || line.contains("\tjmp ");
        if is_branch {
            assert!(
                !line.contains("QWORD PTR"),
                "{label}: forbidden indirect GOT jump/call in `{line}`"
            );
            assert!(
                !line.contains("\tff 25 ") && !line.contains("\tff 15 "),
                "{label}: forbidden ff 25 / ff 15 encoding in `{line}`"
            );
            assert!(
                line.contains("\te8 ") || line.contains("\te9 "),
                "{label}: expected 5-byte e8/e9 rel32 encoding in `{line}`"
            );
            rel32_hits += 1;
        }
    }
    assert!(
        rel32_hits >= 1,
        "{label}: expected >= 1 direct 5-byte rel32 call/jmp to __zero_wrap_"
    );

    let relocs = run_tool("readelf", &["-r", "-W", p_str]);
    for line in relocs.lines() {
        assert!(
            !line.contains("__zero_wrap_"),
            "{label}: unexpected .got / dynamic reloc for __zero_wrap_ in `{line}`"
        );
    }

    let phdrs = run_tool("readelf", &["-l", "-W", p_str]);
    assert!(
        phdrs.contains("GNU_RELRO"),
        "{label}: missing GNU_RELRO segment in readelf -l"
    );
    let dyn_sec = run_tool("readelf", &["-d", "-W", p_str]);
    assert!(
        dyn_sec.contains("BIND_NOW") || dyn_sec.contains("NOW"),
        "{label}: missing BIND_NOW flag in readelf -d:\n{dyn_sec}"
    );
}

#[test]
fn law1_live_pie_bin_and_cdylib_direct_rel32_bind_now_and_counterfactual() {
    let tmp = TempDir::new("rel32");
    let ws = tmp.path.join("ws");
    let target = tmp.path.join("tgt");

    write_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"kern\", \"app\", \"cdy\"]\nresolver = \"2\"\n",
    );
    write_file(
        &ws.join("kern/Cargo.toml"),
        "[package]\nname = \"w10c_kern\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(
        &ws.join("kern/src/lib.rs"),
        r#"#![forbid(unsafe_code)]

pub fn all_ascii_digits(s: &[u8]) -> bool {
    s.iter().all(|&b| b >= b'0' && b <= b'9')
}
"#,
    );
    write_file(
        &ws.join("app/Cargo.toml"),
        "[package]\nname = \"w10c_app\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nw10c_kern = { path = \"../kern\" }\n",
    );
    write_file(
        &ws.join("app/src/main.rs"),
        r#"use std::hint::black_box;

fn main() {
    let ok = black_box(b"012345678901234567890123456789012345".as_slice());
    let bad = black_box(b"01234567890123456789012345678901234x".as_slice());
    println!("{} {}", w10c_kern::all_ascii_digits(ok), w10c_kern::all_ascii_digits(bad));
}
"#,
    );
    write_file(
        &ws.join("cdy/Cargo.toml"),
        "[package]\nname = \"w10c_cdy\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\ncrate-type = [\"cdylib\"]\n\n[dependencies]\nw10c_kern = { path = \"../kern\" }\n",
    );
    write_file(
        &ws.join("cdy/src/lib.rs"),
        r#"#[no_mangle]
pub unsafe extern "C" fn w10c_cdy_digits(ptr: *const u8, len: usize) -> bool {
    let s = core::slice::from_raw_parts(ptr, len);
    w10c_kern::all_ascii_digits(s)
}
"#,
    );

    let out = run_zero_cargo(&ws, &target, &["build", "--release", "--offline"]);
    assert!(
        out.status.success(),
        "zero cargo build failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let pie_bin = target.join("release/w10c_app");
    let cdylib_so = target.join("release/libw10c_cdy.so");
    assert!(pie_bin.is_file(), "missing PIE bin {}", pie_bin.display());
    assert!(
        cdylib_so.is_file(),
        "missing cdylib {}",
        cdylib_so.display()
    );

    let bin_run = Command::new(&pie_bin).output().expect("run pie bin");
    assert!(bin_run.status.success());
    assert_eq!(
        String::from_utf8_lossy(&bin_run.stdout).trim(),
        "true false"
    );

    verify_elf_direct_rel32_and_relro(&pie_bin, "PIE bin");
    verify_elf_direct_rel32_and_relro(&cdylib_so, "cdylib");

    // Counterfactual: compile a cdylib linking the exact bundled zero_wrap archive
    // WITHOUT `-C relro-level=partial` and WITHOUT `-Wl,--relax,-Bsymbolic-functions`,
    // proving GOTPCREL / PLT indirect `ff 25` (`QWORD PTR`) and dynamic relocs reappear.
    let shadow_dirs = find_files_named(&target, "zero_wrap_bridge.rs", "", "");
    assert!(
        !shadow_dirs.is_empty(),
        "expected zero_wrap_bridge.rs in {}",
        target.display()
    );
    let bridge_rs = &shadow_dirs[0];
    let shadow_dir = bridge_rs.parent().expect("shadow dir");
    let archives = find_files_named(shadow_dir, "", "libzero_wrap_", ".a");
    assert_eq!(archives.len(), 1, "expected 1 static archive in shadow dir");
    let ar_name = archives[0]
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap()
        .strip_prefix("lib")
        .unwrap();

    let cf_bridge_rlib = tmp.path.join("libcf_bridge.rlib");
    let cf_bridge_out = Command::new("rustc")
        .args([
            "--crate-type=rlib",
            "--edition=2021",
            "--crate-name=cf_bridge",
            "-Copt-level=3",
            "-Awarnings",
            "-L",
            &format!("native={}", shadow_dir.display()),
            "-l",
            &format!("static:+bundle={ar_name}"),
            "-o",
            cf_bridge_rlib.to_str().unwrap(),
            bridge_rs.to_str().unwrap(),
        ])
        .output()
        .expect("compile counterfactual bridge");
    assert!(
        cf_bridge_out.status.success(),
        "cf bridge compile failed: {}",
        String::from_utf8_lossy(&cf_bridge_out.stderr)
    );

    let cf_cdy_rs = tmp.path.join("cf_cdy.rs");
    fs::write(
        &cf_cdy_rs,
        r#"#[no_mangle]
pub unsafe extern "C" fn cf_probe(ptr: *const u8, len: usize) -> bool {
    let s = core::slice::from_raw_parts(ptr, len);
    cf_bridge::call_0(s)
}
"#,
    )
    .expect("write cf_cdy.rs");
    let cf_so = tmp.path.join("libcf_cdy.so");
    let cf_so_out = Command::new("rustc")
        .args([
            "--crate-type=cdylib",
            "--edition=2021",
            "-Copt-level=3",
            "-Awarnings",
            "--extern",
            &format!("cf_bridge={}", cf_bridge_rlib.display()),
            "-o",
            cf_so.to_str().unwrap(),
            cf_cdy_rs.to_str().unwrap(),
        ])
        .output()
        .expect("compile counterfactual cdylib");
    assert!(
        cf_so_out.status.success(),
        "cf cdylib compile failed: {}",
        String::from_utf8_lossy(&cf_so_out.stderr)
    );

    let cf_objdump = run_tool("objdump", &["-d", "-M", "intel", cf_so.to_str().unwrap()]);
    let mut in_cf_probe = false;
    let mut cf_has_got_or_plt = false;
    for l in cf_objdump.lines() {
        if l.contains("<cf_probe>:") {
            in_cf_probe = true;
            continue;
        }
        if in_cf_probe {
            if l.trim().is_empty() {
                break;
            }
            if l.contains("QWORD PTR") || l.contains("\tff 25 ") || l.contains("\tff 15 ") {
                cf_has_got_or_plt = true;
            }
        }
    }
    assert!(
        cf_has_got_or_plt,
        "counterfactual cdylib without partial-relro / -Bsymbolic-functions must emit indirect QWORD PTR / ff 25 / ff 15 in cf_probe:\n{cf_objdump}"
    );

    let wrap_cdy_objdump = run_tool(
        "objdump",
        &["-d", "-M", "intel", cdylib_so.to_str().unwrap()],
    );
    let wrap_has_got_or_plt = wrap_cdy_objdump
        .lines()
        .any(|l| l.contains("__zero_wrap_") && (l.contains("QWORD PTR") || l.contains("@plt")));
    assert_ne!(
        wrap_has_got_or_plt, cf_has_got_or_plt,
        "relro-level=partial + -Wl,--relax,-Bsymbolic-functions counterfactual failed"
    );

    // Also verify build_shadow_rustc_args injects the exact flags only when absent.
    let inv_bin = RustcInvocation::parse(&[
        "zero-cli".to_owned(),
        "rustc".to_owned(),
        "--crate-type=bin".to_owned(),
        "--crate-name=app".to_owned(),
        ws.join("app/src/main.rs").to_string_lossy().into_owned(),
    ])
    .expect("parse inv_bin");
    assert!(!inv_bin.is_rlib_bundle());
    let args_bin = build_shadow_rustc_args(
        &inv_bin,
        &ws.join("app/src/main.rs"),
        &ws.join("app/src"),
        &tmp.path,
        &ws.join("app"),
        "deadbeef01234567",
        None,
        true,
    );
    assert!(args_bin.contains(&"relro-level=partial".to_owned()));
    assert!(args_bin.contains(&"link-arg=-Wl,-z,now".to_owned()));
    assert!(args_bin.contains(&"link-arg=-Wl,-Bsymbolic-functions".to_owned()));
}

#[test]
fn law2_nibble_lut_min_vec_elems_ge_16_and_xor_popcnt_u64_cutoff_ge_4() {
    let src = r#"
pub fn nibble_b64_scan(bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}

pub fn xor_popcnt_u64(a: &[u64], b: &[u64]) -> usize {
    let n = a.len().min(b.len());
    let mut acc = 0usize;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}
"#;
    let rmod = compile_crate_mir("w10c_cutoff_probe", src);
    let find_id = |name: &str| {
        rmod.functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"))
    };

    let nib_f = prep_for_offload(&rmod, find_id("nibble_b64_scan"));
    let (nib_b, _, _) = compile_and_classify_native_elf(&nib_f).expect("compile nibble_b64_scan");
    let nib_cutoff = compute_hybrid_cutoff_elems(&nib_f, &nib_b.lowered, false);
    assert!(
        nib_cutoff >= 16,
        "nibble-LUT scan must keep min_vec_elems >= 16 (got cutoff={nib_cutoff})"
    );

    let xp_f = prep_for_offload(&rmod, find_id("xor_popcnt_u64"));
    let (xp_b, _, _) = compile_and_classify_native_elf(&xp_f).expect("compile xor_popcnt_u64");
    let xp_cutoff = compute_hybrid_cutoff_elems(&xp_f, &xp_b.lowered, false);
    assert!(
        xp_cutoff >= 4 && xp_cutoff == 8,
        "xor_popcnt_u64 cutoff must be >= 4 (expected 8, got {xp_cutoff})"
    );

    // Counterfactual: min_vec_elems = 16 vs 1 diverges when break-even < 16.
    let c_floor16 = hybrid_cutoff_elems_decoupled(500, 120, 800, 16, 32);
    let c_floor1 = hybrid_cutoff_elems_decoupled(500, 120, 800, 1, 32);
    assert!(c_floor16 >= 16 && c_floor1 < 16);
    assert_ne!(c_floor16, c_floor1);
}

#[test]
fn law3_inline_dispatcher_zw_slow_alignment_and_zero_entry_pushes_before_cmp() {
    let probe_src = r#"
static CHARSET: &str = "0123456789ABCDEF";

pub fn range_contains(text: &str) -> bool {
    text.chars().all(|c| ('0'..='9').contains(&c))
}

pub fn static_contains(text: &str) -> bool {
    text.chars().all(|c| CHARSET.contains(c))
}
"#;
    let tmp = TempDir::new("inline_slow");
    let lib_rs = tmp.path.join("lib.rs");
    fs::write(&lib_rs, probe_src).expect("write probe");
    let tree = discover_crate_tree(&lib_rs).expect("discover");
    let find_df = |name: &str| {
        tree.fns
            .iter()
            .find(|f| f.fn_name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
    };
    let df_range = find_df("range_contains");
    let df_static = find_df("static_contains");
    let body_range = &probe_src[df_range.body_start..df_range.body_end];
    let body_static = &probe_src[df_static.body_start..df_static.body_end];

    assert!(
        should_inject_inline(df_range, probe_src, body_range, true),
        "non-static .contains() leaf must allow #[inline] dispatcher"
    );
    assert!(
        !should_inject_inline(df_static, probe_src, body_static, true),
        "file-static .contains() leaf must forbid #[inline]"
    );

    let spec = BridgeFnSpec {
        fn_name: "range_contains".to_owned(),
        symbol_name: "__zw_range".to_owned(),
        extern_decl: "fn __zw_range(p: *const u8, l: u64) -> bool;".to_owned(),
        call_args: "text.as_ptr(), text.len() as u64".to_owned(),
        ret_expr: "__zw_range(text.as_ptr(), text.len() as u64)".to_owned(),
        rust_ret_ty: "bool".to_owned(),
        bridge_params: "text: &str".to_owned(),
        bridge_param_names: vec!["text".to_owned()],
        hybrid_call_args: "text".to_owned(),
        hybrid_guard: Some(("text.len()".to_owned(), 16)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: false,
        pair_struct: None,
        inline_binds: Vec::new(),
    };
    let emitted_range =
        emit_hybrid_body(Some("__zw_b"), 0, &spec, body_range, false).expect("range hybrid");
    assert!(
        emitted_range.contains("#[inline(never)] fn __zw_slow(text: &str) -> bool"),
        "expected __zw_slow isolation for .contains(..=) body: {emitted_range}"
    );
    assert!(
        emitted_range.contains("if text.len() >= 16"),
        "missing cutoff guard: {emitted_range}"
    );

    // Safe-capture guard counterfactuals: self / __zw_self / mask_cutoff=true must NOT emit __zw_slow.
    let masked = emit_hybrid_body(Some("__zw_b"), 0, &spec, body_range, true).expect("masked");
    assert!(!masked.contains("__zw_slow"));
    assert_ne!(emitted_range, masked);

    let self_spec = BridgeFnSpec {
        bridge_params: "__zw_self: &[u8]".to_owned(),
        hybrid_call_args: "__zw_self".to_owned(),
        ..spec.clone()
    };
    let emitted_self =
        emit_hybrid_body(Some("__zw_b"), 0, &self_spec, body_range, false).expect("self spec");
    assert!(!emitted_self.contains("__zw_slow"));

    // Live binary ELF verification: 0 entry pushes before `cmp` on non-inline hybrid wrapper,
    // and __zw_slow isolated as its own aligned function.
    let ws = tmp.path.join("ws");
    let tgt = tmp.path.join("tgt");
    write_file(
        &ws.join("Cargo.toml"),
        "[workspace]\nmembers = [\"k\", \"b\"]\nresolver = \"2\"\n",
    );
    write_file(
        &ws.join("k/Cargo.toml"),
        "[package]\nname = \"w10c_slow_k\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    write_file(
        &ws.join("k/src/lib.rs"),
        r#"#![forbid(unsafe_code)]
static CHARSET: &str = "0123456789ABCDEF";

pub fn is_hex_static(s: &str) -> bool {
    s.chars().all(|c| CHARSET.contains(c))
}

pub fn is_digit_range(s: &str) -> bool {
    s.chars().all(|c| ('0'..='9').contains(&c))
}
"#,
    );
    write_file(
        &ws.join("b/Cargo.toml"),
        "[package]\nname = \"w10c_slow_b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nw10c_slow_k = { path = \"../k\" }\n",
    );
    write_file(
        &ws.join("b/src/main.rs"),
        r#"use std::hint::black_box;
fn main() {
    let a = black_box("0123456789ABCDEF01234567");
    let b = black_box("0123456789");
    println!("{} {}", w10c_slow_k::is_hex_static(a), w10c_slow_k::is_digit_range(b));
}
"#,
    );
    let out = run_zero_cargo(&ws, &tgt, &["build", "--release", "--offline"]);
    assert!(
        out.status.success(),
        "zero cargo slow probe failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bin = tgt.join("release/w10c_slow_b");
    let run_out = Command::new(&bin).output().expect("run slow probe");
    assert!(run_out.status.success());
    assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "true true");

    let disasm = run_tool(
        "objdump",
        &["-d", "-C", "-M", "intel", bin.to_str().unwrap()],
    );
    let mut in_hex = false;
    let mut hex_insns = Vec::new();
    for line in disasm.lines() {
        if line.contains("<w10c_slow_k::is_hex_static>:") {
            in_hex = true;
            continue;
        }
        if in_hex {
            if line.trim().is_empty() {
                break;
            }
            hex_insns.push(line);
        }
    }
    assert!(
        !hex_insns.is_empty(),
        "missing is_hex_static in disassembly"
    );
    let cmp_pos = hex_insns
        .iter()
        .position(|l| l.contains("\tcmp "))
        .expect("missing cmp cutoff in is_hex_static");
    let pushes_before_cmp = hex_insns[..cmp_pos]
        .iter()
        .filter(|l| l.contains("\tpush "))
        .count();
    assert_eq!(
        pushes_before_cmp,
        0,
        "expected 0 entry pushes before cmp cutoff in is_hex_static:\n{}",
        hex_insns.join("\n")
    );
    assert!(
        disasm.contains("is_hex_static::__zw_slow>:")
            && disasm.contains("is_digit_range::__zw_slow>:"),
        "expected out-of-line __zw_slow functions in disassembly"
    );
}

#[test]
fn law4_decoupled_cutoff_monotonicity_multi_ret_callee_saved_and_hygiene() {
    let src = r#"
pub fn find_crlf_like(b: &[u8]) -> Option<usize> {
    b.iter().position(|c| *c == b'\r')
}
"#;
    let rmod = compile_crate_mir("w10c_crlf_probe", src);
    let fid = rmod
        .functions
        .iter()
        .position(|f| f.name.ends_with("find_crlf_like"))
        .expect("find_crlf_like");
    let f_2ret = prep_for_offload(&rmod, fid);
    let (bundle, _, _) = compile_and_classify_native_elf(&f_2ret).expect("compile find_crlf_like");
    assert!(
        f_2ret
            .return_tys
            .iter()
            .filter(|t| !t.is_mem_token())
            .count()
            >= 2,
        "Option<usize> must have >= 2 non-mem returns"
    );

    let mut f_1ret = f_2ret.clone();
    f_1ret.return_tys = vec![ElemTy::U64];
    let mk_lf = |n_cs: usize| -> LoweredFunction {
        let mut lf = bundle.lowered.clone();
        lf.reg_map.callee_saved = (0..n_cs).map(|i| PhysReg::gpr(i as u8 + 3)).collect();
        lf
    };
    let c_mir_0cs = compute_hybrid_cutoff_elems(&f_1ret, &mk_lf(0), false);
    let c_mir_4cs = compute_hybrid_cutoff_elems(&f_2ret, &mk_lf(4), false);
    assert!(
        c_mir_0cs >= 16 && c_mir_4cs >= c_mir_0cs,
        "compiled MIR cutoff must respect >= 16 floor and non-decreasing multi-ret/callee_saved: {c_mir_0cs} <= {c_mir_4cs}"
    );

    // Exact decoupled_cutoff monotonicity across multi_ret_cost (+600) and callee_saved_cost (+300 * n),
    // including the find_crlf-shape (c0d=130, 16B XMM, non_mem_rets>=2, callee_saved=4) crossing 17..=24 (22).
    let c_1ret_0cs_75 = hybrid_cutoff_elems_decoupled(75, 150, 800, 16, 32);
    let c_2ret_0cs_75 = hybrid_cutoff_elems_decoupled(75, 150, 800 + 600, 16, 32);
    let c_2ret_4cs_75 = hybrid_cutoff_elems_decoupled(75, 150, 800 + 600 + 4 * 300, 16, 32);
    assert!(
        c_1ret_0cs_75 < c_2ret_0cs_75 && c_2ret_0cs_75 < c_2ret_4cs_75,
        "decoupled cutoff must be strictly monotonic: {c_1ret_0cs_75} < {c_2ret_0cs_75} < {c_2ret_4cs_75}"
    );

    let c_crlf_0cs = hybrid_cutoff_elems_decoupled(130, 260, 800, 16, 32);
    let c_crlf_2ret_4cs = hybrid_cutoff_elems_decoupled(130, 260, 800 + 600 + 4 * 300, 16, 32);
    assert_eq!(c_crlf_0cs, 16);
    assert_eq!(c_crlf_2ret_4cs, 22);
    assert!(
        (17..=24).contains(&c_crlf_2ret_4cs) && c_crlf_0cs < c_crlf_2ret_4cs,
        "find_crlf-shape must cross into 17..=24 (got {c_crlf_2ret_4cs})"
    );

    // Hygiene checks: file size ceilings, pure 7-bit ASCII, zero clamp-call, zero ignore, zero hardcoding.
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dot_clamp = [".", "clamp("].concat();
    let col_clamp = ["::", "clamp("].concat();
    let attr_ignore = ["#[", "ignore]"].concat();
    let dbg_print = ["eprint", "ln!("].concat();
    let forbidden_names = [
        "qdrant",
        "qrcodegen",
        "structmeta",
        "ureq-proto",
        "is_alphanumeric",
        "is_numeric",
        "is_snake_case",
        "find_crlf",
    ];
    for (rel, cap) in [
        ("src/cli/cargo_wrap/args.rs", 18_000u64),
        ("src/cli/cargo_wrap/bridge_emit.rs", 18_000u64),
        ("src/cli/offload_tier.rs", 40_000u64),
        (
            "tests/v0420_w10c_direct_rel32_and_short_floor_laws.rs",
            40_000u64,
        ),
    ] {
        let p = root.join(rel);
        let len = fs::metadata(&p).expect("meta").len();
        assert!(len < cap, "{rel} exceeded {cap} B ({len})");
        let txt = fs::read_to_string(&p).expect("read");
        assert!(txt.is_ascii(), "non-ASCII in {rel}");
        assert!(!txt.contains(&dot_clamp), "forbidden {dot_clamp} in {rel}");
        assert!(!txt.contains(&col_clamp), "forbidden {col_clamp} in {rel}");
        assert!(
            !txt.contains(&attr_ignore),
            "forbidden ignore attr in {rel}"
        );
        assert!(!txt.contains(&dbg_print), "forbidden debug print in {rel}");
        if rel.starts_with("src/") {
            for bad in forbidden_names {
                assert!(!txt.contains(bad), "hardcoding `{bad}` in {rel}");
            }
        }
    }
}
