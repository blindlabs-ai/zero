#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::args::{
    RustcInvocation, build_mir_emit_args, build_shadow_rustc_args, is_rustc_wrapper_call,
    should_emit_overflow_checks_off,
};
use zero::cli::cargo_wrap::bridge::build_bridge_spec;
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::cargo_wrap::try_handle_cargo_wrap;
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::fe::mir_bridge::compile_source_via_rustc_mir;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_w13d_{tag}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&path).expect("mkdir temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn svec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_owned()).collect()
}

fn walk_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for ent in fs::read_dir(dir).expect("read_dir") {
        let p = ent.expect("dir entry").path();
        if p.is_dir() {
            walk_rs_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn law1_cargowrap_star_split_sizes_and_hygiene() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wrap_dir = root.join("src/cli/cargo_wrap");

    let expected_modules = [
        "args.rs",
        "args_emit.rs",
        "bridge.rs",
        "bridge_emit.rs",
        "bridge_epilogue.rs",
        "bridge_spec_ret.rs",
        "bridge_tokens.rs",
        "discover.rs",
        "discover_scan.rs",
        "impl_match.rs",
        "impl_scan.rs",
        "mod.rs",
        "wrap_compile.rs",
        "wrap_driver.rs",
    ];
    for name in expected_modules {
        let p = wrap_dir.join(name);
        assert!(p.exists(), "missing expected module {}", p.display());
    }

    let mut wrap_files = Vec::new();
    walk_rs_files(&wrap_dir, &mut wrap_files);
    assert!(wrap_files.len() >= 20, "unexpected cargo_wrap file count");

    for p in &wrap_files {
        let sz = fs::metadata(p).expect("stat cargo_wrap file").len();
        assert!(
            sz < 15_000,
            "{} = {sz} B must be strictly < 15,000 B",
            p.display()
        );
    }

    let mut all_src = Vec::new();
    walk_rs_files(&root.join("src"), &mut all_src);
    for p in &all_src {
        let sz = fs::metadata(p).expect("stat src file").len();
        assert!(
            sz < 40_000,
            "{} = {sz} B must remain < 40,000 B",
            p.display()
        );
    }

    let mod_src = fs::read_to_string(wrap_dir.join("mod.rs")).expect("read mod.rs");
    for decl in [
        "pub mod args_emit;",
        "pub mod bridge_spec_ret;",
        "pub mod discover_scan;",
        "pub mod impl_match;",
        "pub mod wrap_compile;",
        "pub mod wrap_driver;",
    ] {
        assert!(mod_src.contains(decl), "missing `{decl}` in mod.rs");
    }

    let test_self = root.join("tests/v0423_w13d_cargowrap_split_laws.rs");
    let forbidden = [
        concat!(".cla", "mp("),
        concat!("#[ig", "nore]"),
        concat!("#[al", "low("),
        concat!("#[ex", "pect("),
    ];
    for p in wrap_files.iter().chain(std::iter::once(&test_self)) {
        let s = fs::read_to_string(p).expect("read rs file");
        assert!(s.is_ascii(), "non-ASCII byte in {}", p.display());
        for pat in forbidden {
            assert!(!s.contains(pat), "forbidden `{pat}` in {}", p.display());
        }
    }
}

#[test]
fn law2_counterfactual_args_parsing_and_wrapper_routing() {
    let td = TempDir::new("args");
    let lib_rs = td.path.join("lib.rs");
    fs::write(&lib_rs, "pub fn id(x: u64) -> u64 { x }\n").expect("write lib.rs");
    let lib_str = lib_rs.to_string_lossy().into_owned();

    let rustc_call = svec(&[
        "zero",
        "/usr/bin/rustc",
        "--crate-name",
        "demo_crate",
        "--crate-type",
        "rlib",
        "--emit=dep-info,link",
        "--out-dir",
        "/tmp/out_d",
        "-C",
        "extra-filename=-ab12",
        "-C",
        "opt-level=3",
        &lib_str,
    ]);
    assert!(is_rustc_wrapper_call(&rustc_call));
    let sub_call = svec(&["zero", "cargo"]);
    assert!(!is_rustc_wrapper_call(&sub_call));
    assert!(matches!(try_handle_cargo_wrap(&sub_call), Some(Err(_))));
    assert!(try_handle_cargo_wrap(&svec(&["zero", "check-tcb"])).is_none());

    let inv_rlib = RustcInvocation::parse(&rustc_call).expect("parse rlib inv");
    assert!(inv_rlib.is_rlib_bundle());
    assert!(!inv_rlib.is_probe);
    assert_eq!(
        inv_rlib.dep_info_path(),
        Some(PathBuf::from("/tmp/out_d/demo_crate-ab12.d"))
    );

    let bin_call = svec(&[
        "zero",
        "/usr/bin/rustc",
        "--crate-name",
        "demo_bin",
        "--crate-type",
        "bin",
        "--emit=link",
        "-C",
        "opt-level=0",
        "-C",
        "debug-assertions=on",
        &lib_str,
    ]);
    let inv_bin = RustcInvocation::parse(&bin_call).expect("parse bin inv");
    assert!(!inv_bin.is_rlib_bundle());
    assert_eq!(inv_bin.dep_info_path(), None);
    assert_ne!(inv_rlib.is_rlib_bundle(), inv_bin.is_rlib_bundle());
    assert_ne!(inv_rlib.dep_info_path(), inv_bin.dep_info_path());

    assert!(should_emit_overflow_checks_off(&inv_rlib.raw_args));
    assert!(!should_emit_overflow_checks_off(&inv_bin.raw_args));
    assert!(!should_emit_overflow_checks_off(&svec(&[
        "-O",
        "-C",
        "overflow-checks=on"
    ])));

    let mir_rlib = build_mir_emit_args(&inv_rlib, Path::new("/tmp/out_d/demo.mir"));
    let mir_bin = build_mir_emit_args(&inv_bin, Path::new("/tmp/out_d/demo.mir"));
    assert_ne!(mir_rlib, mir_bin);
    assert!(mir_rlib.iter().any(|a| a == "overflow-checks=off"));
    assert!(!mir_bin.iter().any(|a| a == "overflow-checks=off"));
    assert!(mir_bin.iter().any(|a| a == "link-arg=-Wl,-z,now"));
    assert!(!mir_rlib.iter().any(|a| a == "link-arg=-Wl,-z,now"));

    let shadow_rlib = build_shadow_rustc_args(
        &inv_rlib,
        Path::new("/tmp/shadow/lib.rs"),
        Path::new("/tmp/shadow"),
        Path::new("/tmp/native"),
        td.path.as_path(),
        "0123456789abcdef",
        None,
        true,
    );
    let shadow_bin = build_shadow_rustc_args(
        &inv_bin,
        Path::new("/tmp/shadow/lib.rs"),
        Path::new("/tmp/shadow"),
        Path::new("/tmp/native"),
        td.path.as_path(),
        "0123456789abcdef",
        Some(Path::new("/tmp/deps/libbridge.rlib")),
        true,
    );
    assert_ne!(shadow_rlib, shadow_bin);
    assert!(
        shadow_rlib
            .iter()
            .any(|a| a == "static:+bundle=zero_wrap_0123456789abcdef")
    );
    assert!(
        shadow_bin
            .iter()
            .any(|a| a == "static=zero_wrap_0123456789abcdef")
    );
    assert!(
        shadow_bin
            .iter()
            .any(|a| a.starts_with("__zero_wrap_bridge_0123456789abcdef="))
    );
}

#[test]
fn law3_counterfactual_discover_impl_scan_and_bridge_spec_ret() {
    let td = TempDir::new("discover_bridge");
    let lib_rs = td.path.join("lib.rs");
    let math_rs = td.path.join("math.rs");

    let lib_src = concat!(
        "mod math;\n",
        "pub fn sum_u8(xs: &[u8]) -> u32 {\n",
        "    let mut s: u32 = 0;\n",
        "    let mut i = 0usize;\n",
        "    while i < xs.len() {\n",
        "        s = s.wrapping_add(xs[i] as u32);\n",
        "        i += 1;\n",
        "    }\n",
        "    s\n",
        "}\n",
        "pub struct Scale {\n",
        "    pub k: u32,\n",
        "}\n",
        "impl Scale {\n",
        "    pub fn apply(&self, xs: &[u8]) -> u32 {\n",
        "        let mut s: u32 = 0;\n",
        "        let mut i = 0usize;\n",
        "        while i < xs.len() {\n",
        "            s = s.wrapping_add((xs[i] as u32).wrapping_mul(self.k));\n",
        "            i += 1;\n",
        "        }\n",
        "        s\n",
        "    }\n",
        "}\n",
    );
    let math_src = concat!(
        "pub fn find_nz(xs: &[u8]) -> Option<usize> {\n",
        "    let mut i = 0usize;\n",
        "    while i < xs.len() {\n",
        "        if xs[i] != 0 {\n",
        "            return Some(i);\n",
        "        }\n",
        "        i += 1;\n",
        "    }\n",
        "    None\n",
        "}\n",
    );
    fs::write(&lib_rs, lib_src).expect("write lib.rs");
    fs::write(&math_rs, math_src).expect("write math.rs");

    let tree = discover_crate_tree(&lib_rs).expect("discover crate tree");
    assert_eq!(tree.files.len(), 2);
    assert_eq!(tree.mod_decls.len(), 1);
    assert_eq!(tree.fns.len(), 3);

    let df_sum = tree
        .fns
        .iter()
        .find(|f| f.fn_name == "sum_u8")
        .expect("find sum_u8");
    let df_apply = tree
        .fns
        .iter()
        .find(|f| f.fn_name == "apply")
        .expect("find apply");
    let df_opt = tree
        .fns
        .iter()
        .find(|f| f.fn_name == "find_nz")
        .expect("find find_nz");
    assert_ne!(df_sum.qualified_mir_name, df_opt.qualified_mir_name);
    assert!(df_apply.impl_self_ty.as_deref() == Some("Scale"));
    assert!(df_sum.impl_self_ty.is_none());

    let sum_only_src = concat!(
        "pub fn sum_u8(xs: &[u8]) -> u32 {\n",
        "    let mut s: u32 = 0;\n",
        "    let mut i = 0usize;\n",
        "    while i < xs.len() {\n",
        "        s = s.wrapping_add(xs[i] as u32);\n",
        "        i += 1;\n",
        "    }\n",
        "    s\n",
        "}\n",
    );
    let mod_sum = compile_source_via_rustc_mir("w13d_sum", sum_only_src).expect("mir sum_u8");
    let ir_sum = mod_sum
        .functions
        .iter()
        .find(|f| f.name.ends_with("sum_u8"))
        .expect("find sum_u8 ir");
    let mod_opt = compile_source_via_rustc_mir("w13d_opt", math_src).expect("mir find_nz");
    let ir_opt = mod_opt
        .functions
        .iter()
        .find(|f| f.name.ends_with("find_nz"))
        .expect("find find_nz ir");

    let (bundle_sum, _, _) = compile_and_classify_native_elf(ir_sum).expect("compile sum_u8");
    let (bundle_opt, _, _) = compile_and_classify_native_elf(ir_opt).expect("compile find_nz");

    let spec_sum = build_bridge_spec(
        &tree,
        df_sum,
        ir_sum,
        &bundle_sum.opt.optimized.func,
        &bundle_sum.lowered,
        "__zw_sum_u8",
    )
    .expect("bridge spec sum_u8");
    let spec_opt = build_bridge_spec(
        &tree,
        df_opt,
        ir_opt,
        &bundle_opt.opt.optimized.func,
        &bundle_opt.lowered,
        "__zw_find_nz",
    )
    .expect("bridge spec find_nz");

    assert_ne!(spec_sum.rust_ret_ty, spec_opt.rust_ret_ty);
    assert_ne!(spec_sum.pair_struct, spec_opt.pair_struct);
    assert_eq!(spec_sum.rust_ret_ty, "u32");
    assert_eq!(spec_opt.rust_ret_ty, "::core::option::Option<usize>");
    assert!(spec_opt.pair_struct.is_some());
    assert!(spec_opt.has_post_epilogue);
}
