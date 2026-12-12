#![forbid(unsafe_code)]

//! Gate `v0.4.16` Lane C3 (`cargo_wrap` ABI unlock) laws:
//! (a) Multi-field `&Self` / `&mut Self` and named `&mut Struct` loops bridge safely
//!     under `#![forbid(unsafe_code)]`, with `z3_witness_bisim_unsat` + 0-ULP parity.
//! (b) Counterfactual UB guard: `struct BadChar { a: u32, c: [char; 4] }` `&mut self`
//!     is strictly rejected (`assert_ne!` vs `struct GoodU32 { a: u32, c: [u32; 4] }`),
//!     and scalar-field mutation on multi-field `&mut self` fails closed.
//! (c) `const fn` remains strictly fail-closed skipped.
//! (d) Zero crate/kernel names, `< 18,000 B` per file, pure 7-bit ASCII, zero `.clamp(`/attrs.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::cargo_wrap::struct_receiver::func_stores_to_buf;
use zero::cli::cargo_wrap::tv_seam::WITNESS_TV_DOMAIN;
use zero::ir::{ElemTy, Function, Node, Op};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("zero_v0416_c3_{tag}_{}_{id}", std::process::id()));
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
fn law1_multifield_struct_receiver_and_named_param_z3_0ulp_parity() {
    let tmp = TempDir::new("multi_ok");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"multi_ok\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub struct GoodU32 {
    pub a: u32,
    pub c: [u32; 4],
}

impl GoodU32 {
    #[inline(never)]
    pub fn mix_mut_self(&mut self, out: &mut [u32], k: u32) -> u32 {
        let mut i = 0usize;
        let mut acc = self.a;
        while i < 4 && i < out.len() {
            let v = self.c[i].wrapping_mul(0x9E37_79B1) ^ (self.a.wrapping_add(k ^ (i as u32)));
            out[i] = v;
            acc = acc.wrapping_add(v);
            i += 1;
        }
        acc
    }

    #[inline(never)]
    pub fn sum_imm_self(&self, salt: u32) -> u32 {
        let mut i = 0usize;
        let mut acc = self.a ^ salt;
        while i < 4 {
            acc = acc.wrapping_add(self.c[i].rotate_left((i as u32) + 1));
            i += 1;
        }
        acc
    }

    #[inline(never)]
    pub fn mut_scalar_fail_closed(&mut self, d: u32) -> u32 {
        self.a = self.a.wrapping_add(d);
        self.a
    }

    #[inline(never)]
    pub fn mut_scalar_plus_eq(&mut self, d: u32) -> u32 {
        self.a += d;
        self.a
    }

    #[inline(never)]
    pub fn mut_scalar_borrow(&mut self, d: u32) -> u32 {
        let r = &mut self.a;
        *r ^= d;
        *r
    }

    #[inline(never)]
    pub fn helper(&mut self, d: u32) -> u32 {
        self.a.wrapping_add(d)
    }

    #[inline(never)]
    pub fn mut_scalar_helper_call(&mut self, d: u32) -> u32 {
        self.helper(d)
    }
}

#[inline(never)]
pub fn step_named_struct(st: &mut GoodU32, out: &mut [u32], k: u32) -> u32 {
    let mut i = 0usize;
    let mut acc = st.a;
    while i < 4 && i < out.len() {
        let v = st.c[i].wrapping_add(st.a ^ k ^ (i as u32));
        out[i] = v;
        acc ^= v;
        i += 1;
    }
    acc
}

fn main() {
    let mut g = GoodU32 { a: 0x1234_5678, c: [11, 22, 33, 44] };
    let mut o1 = [0u32; 4];
    let mut o2 = [0u32; 4];
    let r1 = g.mix_mut_self(&mut o1, 0x55AA_00FF);
    let r2 = g.sum_imm_self(0x1357_2468);
    let r3 = step_named_struct(&mut g, &mut o2, 0x0F0F_F0F0);
    let r4 = g.mut_scalar_fail_closed(7);
    let r5 = g.mut_scalar_plus_eq(3);
    let r6 = g.mut_scalar_borrow(5);
    let r7 = g.mut_scalar_helper_call(9);
    println!("{r1} {r2} {r3} {r4} {r5} {r6} {r7} {} {o1:?} {o2:?}", g.a);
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

    let wrap_nm = nm_out(&tw.join("release/multi_ok"));
    let man = find_manifests(&tw).join("\n");
    for ok_fn in ["mix_mut_self", "sum_imm_self", "step_named_struct"] {
        assert!(
            wrap_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(ok_fn)),
            "{ok_fn} must splice:\n{wrap_nm}"
        );
        let (dom, ms) = manifest_entry(&man, ok_fn);
        assert_eq!(dom, WITNESS_TV_DOMAIN);
        assert!(ms.is_some(), "{ok_fn} missing witness_z3_ms");
    }
    for bad_fn in [
        "mut_scalar_fail_closed",
        "mut_scalar_plus_eq",
        "mut_scalar_borrow",
        "mut_scalar_helper_call",
    ] {
        assert!(
            !wrap_nm
                .lines()
                .any(|l| l.contains("__zero_wrap_") && l.contains(bad_fn)),
            "{bad_fn} must NOT splice:\n{wrap_nm}"
        );
    }
}

#[test]
fn law2_counterfactual_bad_char_array_rejected_good_u32_accepted() {
    let tmp = TempDir::new("char_cf");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"char_cf\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub struct BadChar {
    pub a: u32,
    pub c: [char; 4],
}

impl BadChar {
    #[inline(never)]
    pub fn flip_bad_chars(&mut self, out: &mut [u32]) -> u32 {
        let mut i = 0usize;
        let mut acc = self.a;
        while i < 4 && i < out.len() {
            let v = (self.c[i] as u32).wrapping_add(self.a);
            out[i] = v;
            acc = acc.wrapping_add(v);
            i += 1;
        }
        acc
    }
}

pub struct GoodU32 {
    pub a: u32,
    pub c: [u32; 4],
}

impl GoodU32 {
    #[inline(never)]
    pub fn mix_good_u32(&mut self, out: &mut [u32], k: u32) -> u32 {
        let mut i = 0usize;
        let mut acc = self.a;
        while i < 4 && i < out.len() {
            let v = self.c[i].wrapping_mul(0x9E37_79B1) ^ (k.wrapping_add(i as u32));
            out[i] = v;
            acc = acc.wrapping_add(v);
            i += 1;
        }
        acc
    }
}

fn main() {
    let mut bc = BadChar { a: 9, c: ['a', 'b', 'c', 'd'] };
    let mut ob = [0u32; 4];
    let r_bad = bc.flip_bad_chars(&mut ob);
    let mut gu = GoodU32 { a: 9, c: [1, 2, 3, 4] };
    let mut og = [0u32; 4];
    let r_good = gu.mix_good_u32(&mut og, 0x1122_3344);
    println!("{r_bad} {r_good} {ob:?} {og:?}");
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

    let wrap_nm = nm_out(&tw.join("release/char_cf"));
    let bad_spliced = wrap_nm
        .lines()
        .any(|l| l.contains("__zero_wrap_") && l.contains("flip_bad_chars"));
    let good_spliced = wrap_nm
        .lines()
        .any(|l| l.contains("__zero_wrap_") && l.contains("mix_good_u32"));
    assert!(
        !bad_spliced,
        "BadChar([char; 4]) &mut self MUST be rejected"
    );
    assert!(good_spliced, "GoodU32([u32; 4]) &mut self MUST splice");
    assert_ne!(bad_spliced, good_spliced);
}

#[test]
fn law3_const_fn_strictly_fail_closed_skipped() {
    let tmp = TempDir::new("const_skip");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"const_skip\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[profile.release]\nopt-level = 3\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

pub struct Pair {
    pub a: u32,
    pub b: u32,
}

impl Pair {
    pub const fn const_sum(&self, k: u32) -> u32 {
        let mut i = 0u32;
        let mut acc = self.a ^ self.b;
        while i < 8 {
            acc = acc.wrapping_add(k ^ i);
            i += 1;
        }
        acc
    }
}

pub const fn free_const_loop(n: u32) -> u32 {
    let mut i = 0u32;
    let mut acc = 1u32;
    while i < n {
        acc = acc.wrapping_mul(3).wrapping_add(i);
        i += 1;
    }
    acc
}

fn main() {
    const P: Pair = Pair { a: 5, b: 9 };
    const A: u32 = P.const_sum(7);
    const B: u32 = free_const_loop(6);
    println!("{A} {B} {} {}", P.const_sum(11), free_const_loop(9));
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
        "const_fn crate must build cleanly: {}",
        String::from_utf8_lossy(&wrap.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&wrap.stdout),
        String::from_utf8_lossy(&base.stdout)
    );
    assert!(find_manifests(&tw).is_empty(), "const fn must NEVER splice");
}

#[test]
fn law4_cargo_wrap_hygiene_size_ascii_and_zero_hardcoding() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for e in fs::read_dir(root.join("src/cli/cargo_wrap")).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_some_and(|x| x == "rs") {
            files.push(p);
        }
    }
    let forbidden_crates = [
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
        "data-encoding",
        "data_encoding",
        "zune-inflate",
        "zune_inflate",
        "const-siphasher",
        "const_siphasher",
        "pxfm",
        "md5",
        "torin_layout_pass",
        "torin_abs_mask",
        "image_pipe_pass",
    ];
    let forbidden_tokens = [".clamp(", "#[allow(", "#[expect(", "#[ignore]"];
    let mut checked = BTreeSet::new();
    for p in files {
        let meta = fs::metadata(&p).expect("meta");
        assert!(
            meta.len() < 18_000,
            "{} exceeded 18KB: {}",
            p.display(),
            meta.len()
        );
        let text = fs::read_to_string(&p).expect("read rs");
        assert!(text.is_ascii(), "non-ASCII byte in {}", p.display());
        for pat in forbidden_crates.iter().chain(forbidden_tokens.iter()) {
            assert!(
                !text.contains(pat),
                "forbidden `{pat}` found in {}",
                p.display()
            );
        }
        checked.insert(p);
    }
    assert!(checked.len() >= 14);
}

#[test]
fn law5_readonly_struct_buf_rejects_mutating_and_host_effect_ops() {
    let mk_node = |op: Op| Node {
        id: 0,
        region: 0,
        ty: ElemTy::MemToken,
        op,
        checked_overflow: false,
        domain_hint: None,
    };

    let mut load_fn = Function::new("load_only");
    load_fn.nodes.push(mk_node(Op::Load {
        mem: 0,
        buf: 0,
        idx: 1,
    }));
    assert!(!func_stores_to_buf(&load_fn, 0));

    let mut other_store_fn = Function::new("store_other_buf");
    other_store_fn.nodes.push(mk_node(Op::Store {
        mem: 0,
        buf: 1,
        idx: 1,
        val: 2,
    }));
    assert!(!func_stores_to_buf(&other_store_fn, 0));
    assert!(func_stores_to_buf(&other_store_fn, 1));

    for mutating_op in [
        Op::Store {
            mem: 0,
            buf: 0,
            idx: 1,
            val: 2,
        },
        Op::Init {
            mem: 0,
            buf: 0,
            idx: 1,
        },
        Op::Free { mem: 0, buf: 0 },
        Op::Alloc {
            mem: 0,
            buf: 0,
            len: 4,
        },
        Op::HostEffect {
            mem: 0,
            op_tag: 1,
            args: Vec::new(),
        },
    ] {
        let mut f = Function::new("mut_or_effect");
        f.nodes.push(mk_node(mutating_op.clone()));
        assert!(
            func_stores_to_buf(&f, 0),
            "read-only &Struct guard MUST reject {mutating_op:?}"
        );
    }
}
