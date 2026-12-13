//! `v0.4.26` Four-Pillar Upgrade Laws:
//! 1. Default `zero` is Cargo-free and peak-performance out of the box
//!    (bare `zero` -> `release` + `tree-fma-bound` + `target-cpu=native`, with
//!    `--dev`, `--portable`, and `--fp-contract=strict` counterfactual opt-outs).
//! 2. Automatic Cubical Agda proof + fuzzer compiler (`zero agda-sync --check`,
//!    `6/6` Agda modules, `3/3` extracted Rust modules, `31/31` positive + `99/99`
//!    adversarial live TCB fuzzer in `< 5 ms`, `0` `.agdai` in repo, 1-byte drift fail-closed).
//! 3. `symplectic-swarm`-guided Harley-Seal 8x32 (256B) stateless 3:2 CSA bit-compressor:
//!    SplitMix64 live `ET_EXEC` bit-exact parity + counterfactual `assert_ne!` across
//!    lengths `0..=1536` + cold Fubini bit-slice Z3 witness bisimulation `< 1,000 ms`.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec, select_function};
use zero::cli::agda_sync::{resolve_agda_bin, run_agda_vex_fuzzer};
use zero::cli::scorecard::dudect::{AGDA_4_SHA256_LOCKS, AGDA_EXTRACTED_RUST_LOCKS};
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::ArchProfile;
use zero::tcb::check_lowering::check_vex_basis_probe;
use zero::tv::TvVerdict;
use zero::tv::witness_bisim::{emit_untrusted_witness, verify_with_witness};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v0426_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("mkdir temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn zero_cli_bin() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_BIN_EXE_zero-cli"));
    assert!(p.is_file(), "missing zero-cli at {}", p.display());
    p
}

fn resolve_real_rustc() -> PathBuf {
    if let Ok(out) = Command::new("rustup")
        .args(["which", "rustc"])
        .env("RUSTUP_AUTO_INSTALL", "0")
        .output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if p.is_file() {
            return p;
        }
    }
    let path_os = std::env::var_os("PATH").expect("PATH");
    std::env::split_paths(&path_os)
        .map(|d| d.join("rustc"))
        .find(|p| p.is_file())
        .expect("locate rustc")
}

fn build_cargo_free_path(dir: &Path) -> PathBuf {
    let bin_dir = dir.join("clean_path");
    fs::create_dir_all(&bin_dir).expect("mkdir clean_path");
    let real_rustc = resolve_real_rustc();
    symlink(&real_rustc, bin_dir.join("rustc")).expect("symlink rustc");
    let path_os = std::env::var_os("PATH").unwrap_or_default();
    let path_dirs: Vec<PathBuf> = std::env::split_paths(&path_os).collect();
    for tool in ["cc", "gcc", "ld", "ar", "nm", "z3"] {
        for base in path_dirs
            .iter()
            .map(PathBuf::as_path)
            .chain([Path::new("/usr/bin"), Path::new("/bin")])
        {
            let cand = base.join(tool);
            if cand.is_file() {
                let dst = bin_dir.join(tool);
                if !dst.exists() {
                    let _ = symlink(&cand, &dst);
                }
                break;
            }
        }
    }
    assert_eq!(
        Command::new("cargo")
            .env("PATH", &bin_dir)
            .output()
            .expect_err("cargo must not exist on clean PATH")
            .kind(),
        ErrorKind::NotFound
    );
    bin_dir
}

fn list_zero_wrap_syms(bin_path: &Path) -> Vec<String> {
    let out = Command::new("nm")
        .arg(bin_path)
        .output()
        .expect("run nm on built binary");
    assert!(out.status.success(), "nm failed on {}", bin_path.display());
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.contains("__zero_kernel_"))
        .map(str::to_owned)
        .collect()
}

fn count_agdai(dir: &Path) -> usize {
    let mut n = 0usize;
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            if p.file_name().and_then(|s| s.to_str()) == Some("target") {
                continue;
            }
            n += count_agdai(&p);
        } else if p.extension().and_then(|s| s.to_str()) == Some("agdai") {
            n += 1;
        }
    }
    n
}

#[test]
fn law1_zero_default_cargo_free_peak_perf_and_opt_outs() {
    let td = TempDir::new("default_zero");
    let clean_path = build_cargo_free_path(&td.path);
    let proj = td.path.join("proj");
    fs::create_dir_all(proj.join("src")).expect("mkdir proj/src");
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"zero_def_app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write Cargo.toml");
    fs::write(
        proj.join("src/main.rs"),
        concat!(
            "#![forbid(unsafe_code)]\n",
            "use std::hint::black_box;\n",
            "#[inline(never)]\n",
            "pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {\n",
            "    let mut acc = 0.0f32;\n",
            "    for (x, y) in a.iter().zip(b.iter()) {\n",
            "        acc += *x * *y;\n",
            "    }\n",
            "    acc\n",
            "}\n",
            "#[inline(never)]\n",
            "pub fn dot_u8(a: &[u8], b: &[u8]) -> i32 {\n",
            "    let mut acc = 0i32;\n",
            "    for (x, y) in a.iter().zip(b.iter()) {\n",
            "        acc += i32::from(*x) * i32::from(*y);\n",
            "    }\n",
            "    acc\n",
            "}\n",
            "fn main() {\n",
            "    let af = vec![1.5f32; 64];\n",
            "    let bf = vec![2.0f32; 64];\n",
            "    let au = vec![3u8; 64];\n",
            "    let bu = vec![4u8; 64];\n",
            "    println!(\"DEF_OUT f32={:.1} u8={}\", dot_f32(black_box(&af), black_box(&bf)), dot_u8(black_box(&au), black_box(&bu)));\n",
            "}\n",
        ),
    )
    .expect("write main.rs");

    let cli = zero_cli_bin();

    // 1. Bare `zero` (ZERO args, ZERO cargo on PATH, ZERO env overrides!)
    let bare = Command::new(&cli)
        .current_dir(&proj)
        .env("PATH", &clean_path)
        .env_remove("ZERO_FP_CONTRACT")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .env_remove("ZERO_WRAP_ALL")
        .env_remove("ZERO_TARGET_CPU")
        .output()
        .expect("run bare zero");
    let bare_out = String::from_utf8_lossy(&bare.stdout);
    let bare_err = String::from_utf8_lossy(&bare.stderr);
    assert!(
        bare.status.success(),
        "bare zero failed:\n{bare_out}\n{bare_err}"
    );
    assert!(bare_out.contains("NATIVE_BUILD profile=release"), "{bare_out}");
    assert!(bare_out.contains("fp_contract=tree-fma-bound"), "{bare_out}");
    assert!(bare_out.contains("target_cpu=native"), "{bare_out}");
    assert!(
        bare_err.contains("FP_CONTRACT fp_contract=tree_fma_bound"),
        "expected transparent stderr receipt: {bare_err}"
    );
    let rel_bin = proj.join("target/zero-native/release/zero_def_app");
    assert!(rel_bin.is_file(), "missing default release binary");
    let syms_default = list_zero_wrap_syms(&rel_bin);
    assert!(
        syms_default.iter().any(|s| s.contains("dot_f32")),
        "default zero must wrap dot_f32 automatically: {syms_default:?}"
    );
    assert!(
        syms_default.iter().any(|s| s.contains("dot_u8")),
        "default zero must wrap dot_u8 automatically: {syms_default:?}"
    );

    // 2. Bare `zero run` (ZERO flags!) executes and matches exact output
    let run_out = Command::new(&cli)
        .current_dir(&proj)
        .env("PATH", &clean_path)
        .env_remove("ZERO_FP_CONTRACT")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .env_remove("ZERO_TARGET_CPU")
        .arg("run")
        .output()
        .expect("run zero run");
    let r_stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(run_out.status.success(), "zero run failed: {r_stdout}");
    assert!(r_stdout.contains("DEF_OUT f32=192.0 u8=768"), "{r_stdout}");

    // 3. Counterfactual opt-out #1: `--fp-contract=strict` MUST refuse float wrapping (`assert_ne!`)
    let strict_tgt = td.path.join("tgt_strict");
    let strict = Command::new(&cli)
        .current_dir(&proj)
        .env("PATH", &clean_path)
        .env_remove("ZERO_FP_CONTRACT")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .args([
            "build",
            "--fp-contract=strict",
            "--target-dir",
            strict_tgt.to_str().unwrap(),
        ])
        .output()
        .expect("run zero build --fp-contract=strict");
    let s_out = String::from_utf8_lossy(&strict.stdout);
    assert!(strict.status.success(), "strict build failed: {s_out}");
    assert!(s_out.contains("fp_contract=strict"), "{s_out}");
    let syms_strict = list_zero_wrap_syms(&strict_tgt.join("zero-native/release/zero_def_app"));
    assert!(
        !syms_strict.iter().any(|s| s.contains("dot_f32")),
        "strict opt-out must NOT wrap dot_f32: {syms_strict:?}"
    );
    assert_ne!(syms_default.len(), syms_strict.len());

    // 4. Counterfactual opt-out #2: `--dev` builds debug profile & `--portable` drops target-cpu=native
    let dev = Command::new(&cli)
        .current_dir(&proj)
        .env("PATH", &clean_path)
        .env_remove("ZERO_FP_CONTRACT")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .args(["build", "--dev", "--target-dir", strict_tgt.to_str().unwrap()])
        .output()
        .expect("run zero build --dev");
    let dev_out = String::from_utf8_lossy(&dev.stdout);
    assert!(dev.status.success(), "dev build failed: {dev_out}");
    assert!(dev_out.contains("NATIVE_BUILD profile=debug"), "{dev_out}");
    assert!(dev_out.contains("target_cpu=portable"), "{dev_out}");
    assert_ne!(bare_out, dev_out);

    let port = Command::new(&cli)
        .current_dir(&proj)
        .env("PATH", &clean_path)
        .env_remove("ZERO_FP_CONTRACT")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .args(["build", "--portable"])
        .output()
        .expect("run zero build --portable");
    let port_out = String::from_utf8_lossy(&port.stdout);
    assert!(port.status.success(), "portable build failed: {port_out}");
    assert!(port_out.contains("target_cpu=portable"), "{port_out}");
    assert!(
        port_out.contains("compiled=1"),
        "switching native -> portable must invalidate cache: {port_out}"
    );
}

#[test]
fn law2_zero_agda_sync_and_live_130_vector_adversarial_fuzzer() {
    // 1. Live 130-vector Agda-compiled adversarial fuzzer executes against TCB in < 5 ms
    let fz = run_agda_vex_fuzzer().expect("live Agda VEX fuzzer must pass 130/130");
    assert_eq!(fz.positive_passed, 31);
    assert_eq!(fz.adversarial_rejected, 99);
    assert_eq!(fz.total_vectors, 130);
    assert!(
        fz.elapsed_us < 5_000,
        "live Agda VEX fuzzer took {} us (>= 5000 us)",
        fz.elapsed_us
    );

    // Counterfactual knockouts directly on live TCB probe evaluator
    let valid_f64_fma = check_vex_basis_probe(6, 2, 1, 1, 1, 184, false, 0, 0);
    let flipped_w_fma = check_vex_basis_probe(6, 2, 1, 1, 0, 184, false, 0, 0);
    let load_as_store = check_vex_basis_probe(2, 1, 0, 0, 0, 16, false, 0, 0);
    assert!(valid_f64_fma);
    assert!(!flipped_w_fma);
    assert!(!load_as_store);
    assert_ne!(valid_f64_fma, flipped_w_fma);

    // 2. If Cubical Agda is installed, verify live `zero agda-sync --check` + 1-byte drift fail-closed
    if resolve_agda_bin().is_none() {
        return;
    }
    let root = workspace_root();
    let cli = zero_cli_bin();
    let ok_out = Command::new(&cli)
        .args(["agda-sync", "--check", "--root", root.to_str().unwrap()])
        .output()
        .expect("run zero agda-sync --check");
    let ok_stdout = String::from_utf8_lossy(&ok_out.stdout);
    let ok_stderr = String::from_utf8_lossy(&ok_out.stderr);
    assert!(
        ok_out.status.success(),
        "agda-sync --check failed:\n{ok_stdout}\n{ok_stderr}"
    );
    let exp_sync = format!(
        "AGDA_SYNC mode=check modules={} targets=3 updated=0 fuzz_pos=31/31 fuzz_adv=99/99",
        AGDA_4_SHA256_LOCKS.len()
    );
    assert!(
        ok_stdout.contains(&exp_sync),
        "unexpected agda-sync summary: {ok_stdout}"
    );
    assert_eq!(count_agdai(&root), 0, "repo must contain zero .agdai files");

    // Copy Agda specs + extracted Rust targets to temp root and tamper 1 byte -> must fail closed
    let td = TempDir::new("agda_drift");
    fs::create_dir_all(td.path.join("agda")).expect("mkdir agda");
    for &(nm, _) in &AGDA_4_SHA256_LOCKS {
        fs::copy(root.join("agda").join(nm), td.path.join("agda").join(nm)).expect("copy agda");
    }
    for &(rel, _) in &AGDA_EXTRACTED_RUST_LOCKS {
        let dst = td.path.join(rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).expect("mkdir parent");
        }
        fs::copy(root.join(rel), &dst).expect("copy extracted rust");
    }
    let fz_path = td.path.join("src/cli/agda_fuzzer_gen.rs");
    let mut bad = fs::read(&fz_path).expect("read agda_fuzzer_gen.rs");
    bad[0] = b'X';
    fs::write(&fz_path, &bad).expect("tamper agda_fuzzer_gen.rs");

    let bad_out = Command::new(&cli)
        .args(["agda-sync", "--check", "--root", td.path.to_str().unwrap()])
        .output()
        .expect("run tampered agda-sync --check");
    assert!(
        !bad_out.status.success(),
        "1-byte drift in agda_fuzzer_gen.rs MUST fail closed"
    );
}

const POPCNT_PAIR_SRC: &str = r#"
pub fn xor_popcnt_u64(v1: &[u64], v2: &[u64]) -> usize {
    let mut result = 0usize;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        result = result.wrapping_add((b1 ^ b2).count_ones() as usize);
    }
    result
}

pub fn xor_popcnt_u8(v1: &[u8], v2: &[u8]) -> usize {
    let mut result = 0usize;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        result = result.wrapping_add((b1 ^ b2).count_ones() as usize);
    }
    result
}
"#;

#[test]
fn law3_harley_seal_8x32_csa_live_parity_and_bitslice_tv() {
    let m = compile_source_via_rustc_mir("v0426_popcnt", POPCNT_PAIR_SRC)
        .expect("compile popcnt MIR");
    let f64 = m
        .functions
        .iter()
        .find(|f| f.name.ends_with("xor_popcnt_u64"))
        .expect("xor_popcnt_u64")
        .clone();
    let f8 = m
        .functions
        .iter()
        .find(|f| f.name.ends_with("xor_popcnt_u8"))
        .expect("xor_popcnt_u8")
        .clone();

    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut bytes_a = vec![0u8; 2048];
    let mut bytes_b = vec![0u8; 2048];
    let mut bytes_c = vec![0u8; 2048];
    for i in 0..2048 {
        bytes_a[i] = (splitmix64(&mut seed) & 0xFF) as u8;
        bytes_b[i] = (splitmix64(&mut seed) & 0xFF) as u8;
        bytes_c[i] = (splitmix64(&mut seed) & 0xFF) as u8;
    }

    // 1. Live ET_EXEC bit-exact parity + counterfactual assert_ne! across lengths 0..=1536
    let low_u8 = select_function(&f8, None, None, ArchProfile::X86_64Avx2).expect("select u8");
    for len in [0usize, 1, 7, 8, 15, 16, 31, 32, 33, 64, 128, 255, 256, 257, 512, 1536] {
        let spec = ExecSpec {
            buf_inputs: vec![bytes_a[..len].to_vec(), bytes_b[..len].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low_u8, &spec).expect("exec u8");
        let out = run_live_elf_exec(&format!("v0426_u8_{len}"), &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp: u64 = bytes_a[..len]
            .iter()
            .zip(&bytes_b[..len])
            .map(|(x, y)| u64::from((x ^ y).count_ones()))
            .sum();
        assert_eq!(got, exp, "xor_popcnt_u8 parity mismatch at len={len}");
        if len == 1536 {
            let spec_cf = ExecSpec {
                buf_inputs: vec![bytes_a[..len].to_vec(), bytes_c[..len].to_vec()],
                ..ExecSpec::default()
            };
            let ex_cf = compile_x86_64_exec(&low_u8, &spec_cf).expect("exec u8 cf");
            let out_cf = run_live_elf_exec("v0426_u8_cf", &ex_cf.elf_bytes);
            let got_cf = u64::from_le_bytes(out_cf[..8].try_into().unwrap());
            assert_ne!(got, got_cf, "counterfactual input must change xor_popcnt_u8");
        }
    }

    let low_u64 = select_function(&f64, None, None, ArchProfile::X86_64Avx2).expect("select u64");
    for n_u64 in [0usize, 1, 3, 4, 7, 15, 16, 31, 32, 33, 64, 192] {
        let nbytes = n_u64 * 8;
        let spec = ExecSpec {
            buf_inputs: vec![bytes_a[..nbytes].to_vec(), bytes_b[..nbytes].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low_u64, &spec).expect("exec u64");
        let out = run_live_elf_exec(&format!("v0426_u64_{n_u64}"), &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp: u64 = bytes_a[..nbytes]
            .iter()
            .zip(&bytes_b[..nbytes])
            .map(|(x, y)| u64::from((x ^ y).count_ones()))
            .sum();
        assert_eq!(got, exp, "xor_popcnt_u64 parity mismatch at len={n_u64}");
    }

    // 2. Cold Fubini bit-slice Z3 witness bisimulation < 1,000 ms for both kernels
    for func in [&f64, &f8] {
        let bundle = compile_and_verify_function(
            func,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Object,
        )
        .expect("compile obj");
        let CertifiedArtifact::X86Object(c) = &bundle.artifact else {
            panic!("expected X86Object");
        };
        let w = emit_untrusted_witness(&bundle.opt.optimized.func, &bundle.lowered, &c.witness)
            .expect("emit witness");
        let rec = verify_with_witness(&bundle.opt.optimized.func, &c.elf_bytes, &w, 5_000)
            .expect("verify_with_witness");
        assert_eq!(
            rec.verdict,
            TvVerdict::ProvenEquivalent,
            "{} must prove ProvenEquivalent via bit-slice TV",
            func.name
        );
        assert!(
            rec.total_z3_ms < 1_000,
            "{} Z3 TV took {} ms (>= 1000 ms)",
            func.name,
            rec.total_z3_ms
        );
    }
}
