#![forbid(unsafe_code)]

//! Gate `v0.4.15`: `zero cargo` profitability gate, `prune.rs` nested-scope soundness,
//! crate-local `type Alias = Prim;` & single-field `&mut Self` loop splicing, and zero hardcoding.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::tv_seam::WITNESS_TV_DOMAIN;
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::fe::normalize_counted_loops;
use zero::ir::{ArchProfile, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};
use zero::tv::TvVerdict;
use zero::tv::witness_bisim::{emit_untrusted_witness, verify_with_witness};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("zero_v0415_{tag}_{}_{id}", std::process::id()));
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
    assert!(
        dbg.is_file(),
        "could not locate zero-cli near {}",
        exe.display()
    );
    dbg
}

fn write_file(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir parent");
    fs::write(path, contents).expect("write file");
}

fn run_zero_cargo(proj: &Path, target: &Path, wrap: &str, extra: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(["run", "--release", "--offline"])
        .env("CARGO_TARGET_DIR", target)
        .env("ZERO_WRAP", wrap)
        .env_remove("ZERO_WRAP_ALL_FNS")
        .env_remove("ZERO_WRAP_TV")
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

fn find_manifest(target: &Path) -> PathBuf {
    fn walk(dir: &Path, hits: &mut Vec<PathBuf>) {
        for e in fs::read_dir(dir).expect("read_dir").flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, hits);
            } else if p
                .file_name()
                .is_some_and(|n| n == "zero_wrap_manifest.json")
            {
                hits.push(p);
            }
        }
    }
    let mut hits = Vec::new();
    walk(target, &mut hits);
    assert_eq!(hits.len(), 1, "expected one manifest: {hits:?}");
    hits.remove(0)
}

fn manifest_entry(json: &str, fn_name: &str) -> (String, Option<u64>) {
    let key = format!("\"fn_name\":\"{fn_name}\"");
    let at = json
        .find(&key)
        .unwrap_or_else(|| panic!("{fn_name} missing from manifest: {json}"));
    let rest = &json[at..];
    let end = rest.find('}').expect("entry end");
    let entry = &rest[..end];
    let dom_at = entry.find("\"byte_tv_domain\":\"").expect("domain") + 18;
    let domain = entry[dom_at..]
        .split('"')
        .next()
        .expect("domain str")
        .to_owned();
    let w_at = entry.find("\"witness_z3_ms\":").expect("witness_z3_ms") + 16;
    let w = entry[w_at..].trim();
    let ms = if w == "null" {
        None
    } else {
        Some(w.parse().expect("ms"))
    };
    (domain, ms)
}

fn nm_out(bin: &Path) -> String {
    let out = Command::new("nm").arg(bin).output().expect("spawn nm");
    assert!(out.status.success(), "nm failed");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn law1_profit_gate_counterfactual_skips_tiny_leaf_by_default() {
    let tmp = TempDir::new("profit_cf");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"profit_cf\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"pub fn tiny_leaf(a: u64, b: u64) -> u64 {
    (a ^ b).wrapping_add(0x9E37_79B9_7F4A_7C15)
}

pub fn sum_loop(xs: &[u64]) -> u64 {
    let mut acc = 0u64;
    let mut i = 0usize;
    while i < xs.len() {
        acc = acc.wrapping_add(tiny_leaf(xs[i], i as u64));
        i += 1;
    }
    acc
}

pub fn xor_mask_8(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] ^ 0x5A5A_A5A5u32;
    }
}

fn main() {
    let mut xs = vec![0u64; 64];
    for (i, slot) in xs.iter_mut().enumerate() {
        *slot = (i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    let src = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let mut out = [0u32; 8];
    xor_mask_8(&src, &mut out);
    println!("sum={} leaf={} m={}", sum_loop(&xs), tiny_leaf(xs[0], xs[1]), out[7]);
}
"#,
    );

    let tb = proj.join("target_base");
    let td = proj.join("target_def");
    let ta = proj.join("target_all");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let def = run_zero_cargo(proj, &td, "1", &[]);
    let all = run_zero_cargo(proj, &ta, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(
        def.status.success(),
        "def failed: {}",
        String::from_utf8_lossy(&def.stderr)
    );
    assert!(
        all.status.success(),
        "all failed: {}",
        String::from_utf8_lossy(&all.stderr)
    );

    let base_out = String::from_utf8_lossy(&base.stdout);
    let def_out = String::from_utf8_lossy(&def.stdout);
    let all_out = String::from_utf8_lossy(&all.stdout);
    assert_eq!(def_out, base_out, "default wrap output mismatch");
    assert_eq!(all_out, base_out, "wrap-all output mismatch");

    let def_nm = nm_out(&td.join("release/profit_cf"));
    let all_nm = nm_out(&ta.join("release/profit_cf"));
    assert!(
        def_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("xor_mask_8")),
        "default wrap must splice AVX2-packed kernel xor_mask_8"
    );
    for skipped in ["tiny_leaf", "sum_loop"] {
        assert!(
            !def_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(skipped)),
            "default wrap must skip non-AVX2 {skipped}"
        );
        assert!(
            all_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(skipped)),
            "ZERO_WRAP_ALL_FNS=1 counterfactual must splice {skipped}"
        );
    }
    assert_ne!(def_nm, all_nm, "counterfactual must differ from default");

    let def_man = fs::read_to_string(find_manifest(&td)).expect("def manifest");
    assert!(!def_man.contains("\"fn_name\":\"tiny_leaf\""));
    assert!(!def_man.contains("\"fn_name\":\"sum_loop\""));
    let (dom, ms) = manifest_entry(&def_man, "xor_mask_8");
    assert_eq!(dom, WITNESS_TV_DOMAIN);
    assert!(ms.is_some());
}

#[test]
fn law2_prune_nested_gamma_inside_theta_lexical_scope() {
    // 1. Direct RVSDG unit test: Theta body uses a RegionArg ONLY inside a nested Gamma.
    let mut f = Function::new("nested_theta_gamma_use");
    let p_n = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 64));
    let p_k = f.add_param("k", ElemTy::U64, ValueDomain::top());
    let root = f.root_region;
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));

    let tb = f.new_region(root, RegionKind::Root);
    let t_i = f.add_region_arg(tb, ElemTy::U64, Some(ValueDomain::range(0, 64)));
    let t_acc = f.add_region_arg(tb, ElemTy::U64, Some(ValueDomain::top()));
    let t_k = f.add_region_arg(tb, ElemTy::U64, Some(ValueDomain::top()));

    let c1_tb = f.push_node(tb, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(tb, ElemTy::U64, Op::Add(t_i, c1_tb));
    let cond = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, p_n));
    let par = f.push_node(tb, ElemTy::U64, Op::BitAnd(t_i, c1_tb));
    let g_pred = f.push_node(tb, ElemTy::Bool, Op::Cmp(CmpKind::Ne, par, c1_tb));
    let br0 = f.new_region(tb, RegionKind::Root);
    let g0_acc = f.add_region_arg(br0, ElemTy::U64, Some(ValueDomain::top()));
    let g0_k = f.add_region_arg(br0, ElemTy::U64, Some(ValueDomain::top()));
    let g0_res = f.push_node(br0, ElemTy::U64, Op::BitXor(g0_acc, g0_k));
    f.set_results(br0, vec![g0_res]);

    let br1 = f.new_region(tb, RegionKind::Root);
    let g1_acc = f.add_region_arg(br1, ElemTy::U64, Some(ValueDomain::top()));
    let g1_k = f.add_region_arg(br1, ElemTy::U64, Some(ValueDomain::top()));
    let g1_res = f.push_node(br1, ElemTy::U64, Op::Add(g1_acc, g1_k));
    f.set_results(br1, vec![g1_res]);

    let gid = f.push_node(
        tb,
        ElemTy::U64,
        Op::Gamma {
            pred: g_pred,
            inputs: vec![t_acc, t_k],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::U64],
        },
    );
    let next_acc = f.push_node(
        tb,
        ElemTy::U64,
        Op::Project {
            owner: gid,
            index: 0,
        },
    );
    f.set_results(tb, vec![cond, next_i, next_acc, t_k]);

    let tid = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, c0, p_k],
            body: tb,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U64],
        },
    );
    let out = f.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: tid,
            index: 1,
        },
    );
    f.set_results(root, vec![out]);
    f.return_tys = vec![ElemTy::U64];
    f.validate().expect("pre-norm valid");
    let _ = normalize_counted_loops(&mut f);
    f.validate()
        .expect("post-norm must preserve nested lexical scope");

    // 2. End-to-end MIR -> normalize_counted_loops -> X86Object + Z3 witness_bisim UNSAT.
    let src = r#"
pub fn keyed_mix_loop(data: &[u64], k0: u64, k1: u64) -> u64 {
    let mut acc = 0x1234_5678u64;
    let mut i = 0usize;
    while i < data.len() {
        let v = data[i];
        if (i & 1) == 0 {
            acc = acc.wrapping_add(v ^ k0);
        } else {
            acc = acc.wrapping_add(v ^ k1);
        }
        i += 1;
    }
    acc
}
"#;
    let rmod = compile_source_via_rustc_mir("nested_mir", src).expect("mir compile");
    let ir_fn = &rmod.functions[rmod.entry];
    ir_fn.validate().expect("mir lowered valid");
    let bundle =
        compile_and_verify_function(ir_fn, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function");
    let CertifiedArtifact::X86Object(c) = &bundle.artifact else {
        panic!("expected X86Object");
    };
    let w = emit_untrusted_witness(&bundle.opt.optimized.func, &bundle.lowered, &c.witness)
        .expect("emit witness");
    let tv = verify_with_witness(&bundle.opt.optimized.func, &c.elf_bytes, &w, 15_000)
        .expect("verify_with_witness");
    assert_eq!(tv.verdict, TvVerdict::ProvenEquivalent);
}

#[test]
fn law3_type_alias_and_single_field_mut_self_loop_splice() {
    let tmp = TempDir::new("alias_recv");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"alias_recv\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

#[cfg(target_pointer_width = "64")]
pub type Word = u64;
#[cfg(not(target_pointer_width = "64"))]
pub type Word = u32;

pub fn fold_words(words: &[Word], init: Word) -> Word {
    let mut acc = init;
    let mut i = 0usize;
    while i < words.len() {
        acc = acc.rotate_left(7) ^ words[i].wrapping_mul(0x9E37_79B9_7F4A_7C15);
        i += 1;
    }
    acc
}

pub struct RollingAcc {
    state: u32,
}

impl RollingAcc {
    pub fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    pub fn push_bytes(&mut self, data: &[u8]) {
        let mut s = self.state;
        for &b in data {
            s = s.wrapping_mul(16777619) ^ u32::from(b);
        }
        self.state = s;
    }

    pub fn finish(&self) -> u32 {
        self.state
    }
}

fn main() {
    let words: [Word; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
    let fw = fold_words(&words, 0xCAFE_BABEu64 as Word);
    let mut acc = RollingAcc::new(0x811C_9DC5);
    acc.push_bytes(b"blindlabs-zero-v0415");
    println!("fw={fw} acc={}", acc.finish());
}
"#,
    );

    let tb = proj.join("target_base");
    let td = proj.join("target_def");
    let tw = proj.join("target_wrap");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let def = run_zero_cargo(proj, &td, "1", &[]);
    let wrap = run_zero_cargo(proj, &tw, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(
        def.status.success(),
        "def failed: {}",
        String::from_utf8_lossy(&def.stderr)
    );
    assert!(
        wrap.status.success(),
        "wrap failed: {}",
        String::from_utf8_lossy(&wrap.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&def.stdout),
        String::from_utf8_lossy(&base.stdout),
        "default 0-ULP parity failed"
    );
    assert_eq!(
        String::from_utf8_lossy(&wrap.stdout),
        String::from_utf8_lossy(&base.stdout),
        "0-ULP parity failed"
    );

    let def_nm = nm_out(&td.join("release/alias_recv"));
    let wrap_nm = nm_out(&tw.join("release/alias_recv"));
    assert_ne!(def_nm, wrap_nm, "scalar ABI counterfactual must differ");
    for fn_name in ["fold_words", "push_bytes"] {
        assert!(
            !def_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(fn_name)),
            "scalar-only loop {fn_name} should not splice by default"
        );
        assert!(
            wrap_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(fn_name)),
            "missing spliced symbol for {fn_name} under ZERO_WRAP_ALL_FNS=1 in:\n{wrap_nm}"
        );
    }
    assert!(
        !def_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("finish")),
        "tiny getter finish should not splice by default"
    );
    let man = fs::read_to_string(find_manifest(&tw)).expect("manifest");
    for fn_name in ["fold_words", "push_bytes"] {
        let (dom, ms) = manifest_entry(&man, fn_name);
        assert_eq!(dom, WITNESS_TV_DOMAIN, "{fn_name} not witness-proven");
        assert!(ms.is_some(), "{fn_name} missing witness_z3_ms");
    }
}

#[test]
fn law4_zero_crate_or_kernel_hardcoding_in_src() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in fs::read_dir(dir).expect("read_dir").flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    walk(&root.join("src/cli/cargo_wrap"), &mut files);
    walk(&root.join("src/fe/mir_bridge"), &mut files);
    files.push(root.join("src/fe/loop_norm/ops/prune.rs"));

    let forbidden = [
        "urlencoding",
        "cesu8",
        "difflib",
        "hmac_sha512",
        "hmac-sha512",
        "hmac_sha256",
        "hmac-sha256",
        "cityhash",
        "minimal_lexical",
        "minimal-lexical",
        "crc24",
        "Crc24Hasher",
        "torin_layout_pass",
        "torin_abs_mask",
        "image_pipe_pass",
        "clamp_bound",
        "resolve_axis",
        "merge_area",
    ];
    let mut checked = BTreeSet::new();
    for p in files {
        let meta = fs::metadata(&p).expect("meta");
        let s = p.to_string_lossy();
        if s.contains("/cargo_wrap/") {
            assert!(
                meta.len() < 18_000,
                "{} exceeded 18KB: {}",
                p.display(),
                meta.len()
            );
        } else if s.contains("/mir_bridge/") {
            assert!(
                meta.len() < 36_000,
                "{} exceeded 36KB: {}",
                p.display(),
                meta.len()
            );
        }
        let text = fs::read_to_string(&p).expect("read rs");
        for pat in forbidden {
            assert!(
                !text.contains(pat),
                "hardcoded `{pat}` found in {}",
                p.display()
            );
        }
        checked.insert(s.into_owned());
    }
    assert!(checked.len() >= 10);
}

#[test]
fn law5_char_buf_receiver_rejected_u32_buf_accepted() {
    let tmp = TempDir::new("char_buf_recv");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"char_buf_recv\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub struct CharBuf([char; 4]);

impl CharBuf {
    pub fn flip_chars(&mut self) {
        let mut i = 0usize;
        while i < 2 {
            let tmp = self.0[i];
            self.0[i] = self.0[3 - i];
            self.0[3 - i] = tmp;
            i += 1;
        }
    }
}

pub struct U32Buf([u32; 4]);

impl U32Buf {
    pub fn mix_u32s(&mut self, k: u32) {
        let mut i = 0usize;
        while i < 4 {
            self.0[i] = self.0[i].wrapping_mul(0x9E37_79B1) ^ (k.wrapping_add(i as u32));
            i += 1;
        }
    }
}

fn main() {
    let mut cb = CharBuf(['a', 'b', 'c', 'd']);
    cb.flip_chars();
    let mut ub = U32Buf([1, 2, 3, 4]);
    ub.mix_u32s(0x55AA_1234);
    println!(
        "{:?} {:?}",
        (cb.0[0] as u32, cb.0[1] as u32, cb.0[2] as u32, cb.0[3] as u32),
        ub.0
    );
}
"#,
    );

    let tb = proj.join("target_base");
    let tw = proj.join("target_wrap");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let wrap = run_zero_cargo(proj, &tw, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(
        wrap.status.success(),
        "wrap failed: {}",
        String::from_utf8_lossy(&wrap.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&wrap.stdout),
        String::from_utf8_lossy(&base.stdout),
        "0-ULP parity failed"
    );

    let wrap_nm = nm_out(&tw.join("release/char_buf_recv"));
    assert!(
        !wrap_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("flip_chars")),
        "CharBuf([char; 4]) &mut self receiver must NEVER be bridged as *mut u32:\n{wrap_nm}"
    );
    assert!(
        wrap_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("mix_u32s")),
        "U32Buf([u32; 4]) &mut self receiver counterfactual must splice:\n{wrap_nm}"
    );
    let man = fs::read_to_string(find_manifest(&tw)).expect("manifest");
    assert!(
        !man.contains("\"fn_name\":\"flip_chars\""),
        "flip_chars leaked into manifest: {man}"
    );
    let (dom, ms) = manifest_entry(&man, "mix_u32s");
    assert_eq!(dom, WITNESS_TV_DOMAIN);
    assert!(ms.is_some(), "mix_u32s missing witness_z3_ms");
    assert_ne!(
        man.contains("\"fn_name\":\"flip_chars\""),
        man.contains("\"fn_name\":\"mix_u32s\"")
    );
}

#[test]
fn law6_scalar_byte_scan_loop_rejected_default_avx2_packed_spliced() {
    let tmp = TempDir::new("scalar_vs_avx2");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"scalar_vs_avx2\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub fn scan_ws_prefix(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() {
        let b = bytes[pos];
        if b != b' ' && b != b'\n' && b != b'\r' && b != b'\t' {
            break;
        }
        pos += 1;
    }
    pos
}

pub fn pack_mask_8(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] & 0x7FFF_FFFFu32;
    }
}

fn main() {
    let buf = b"   \r\n\t  PAYLOAD_BYTES_1234";
    let p = scan_ws_prefix(buf, 0);
    let src = [0x8000_0001u32, 2, 3, 4, 5, 6, 7, 0xFFFF_FFFFu32];
    let mut out = [0u32; 8];
    pack_mask_8(&src, &mut out);
    println!("p={p} out0={} out7={}", out[0], out[7]);
}
"#,
    );

    let tb = proj.join("target_base");
    let td = proj.join("target_def");
    let ta = proj.join("target_all");
    let base = run_zero_cargo(proj, &tb, "0", &[]);
    let def = run_zero_cargo(proj, &td, "1", &[]);
    let all = run_zero_cargo(proj, &ta, "1", &[("ZERO_WRAP_ALL_FNS", "1")]);
    assert!(base.status.success(), "base failed");
    assert!(
        def.status.success(),
        "def failed: {}",
        String::from_utf8_lossy(&def.stderr)
    );
    assert!(
        all.status.success(),
        "all failed: {}",
        String::from_utf8_lossy(&all.stderr)
    );

    let base_out = String::from_utf8_lossy(&base.stdout);
    assert_eq!(String::from_utf8_lossy(&def.stdout), base_out);
    assert_eq!(String::from_utf8_lossy(&all.stdout), base_out);

    let def_nm = nm_out(&td.join("release/scalar_vs_avx2"));
    let all_nm = nm_out(&ta.join("release/scalar_vs_avx2"));
    assert_ne!(def_nm, all_nm, "profit gate counterfactual must differ");
    assert!(
        def_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("pack_mask_8")),
        "AVX2-packed loop pack_mask_8 must splice by default:\n{def_nm}"
    );
    assert!(
        !def_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("scan_ws_prefix")),
        "scalar-only loop scan_ws_prefix must be rejected by default:\n{def_nm}"
    );
    assert!(
        all_nm
            .lines()
            .any(|l| l.contains("__zero_wrap_") && l.contains("scan_ws_prefix")),
        "ZERO_WRAP_ALL_FNS=1 counterfactual must splice scan_ws_prefix:\n{all_nm}"
    );

    let def_man = fs::read_to_string(find_manifest(&td)).expect("def manifest");
    assert!(
        !def_man.contains("\"fn_name\":\"scan_ws_prefix\""),
        "scalar-only loop leaked into default manifest: {def_man}"
    );
    let (dom, ms) = manifest_entry(&def_man, "pack_mask_8");
    assert_eq!(dom, WITNESS_TV_DOMAIN);
    assert!(ms.is_some());
}
