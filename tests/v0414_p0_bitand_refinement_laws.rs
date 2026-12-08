#![forbid(unsafe_code)]

//! Gate `v0.4.14` Lane P0: Common-Mode `Op::BitAnd` Predicate Refinement Soundness Laws.
//!
//! Covers:
//!   - Law 1: Direct `Function::refine_pred_state` & `eval_rel_bool` non-regression across
//!     `U8..U64`, `I8..I64`, and `ElemTy::Bool`, plus sibling `BitAnd`/`BitOr`/`BitNot`/`Cast`/`Select`.
//!   - Law 2: End-to-end `fuzz_gamma_tup_18` (`vec=8` + 64 SplitMix64 vectors) through
//!     `prove_and_optimize` + frozen `verify_all` + `verify_x86_bundle_bytes` (Z3 UNSAT) +
//!     `ET_EXEC` + `zero cargo run --release --offline` vs `rustc -O3` (`0-ULP` parity).
//!   - Law 3: Sibling multi-bit `(BitAnd | BitOr) x (truth=true | truth=false)` + `BitXor` +
//!     `Select` parity across `0..16` bitmasks on `U32`/`U64`.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::{ExecSpec, compile_x86_64_exec};
use zero::cli::{
    CompileTarget, compile_and_verify_function, run_elf_exec_atomic, verify_x86_bundle_bytes,
};
use zero::fe::compile_source_via_rustc_mir_permissive;
use zero::ir::{ArchProfile, CmpKind, ElemTy, Function, Op, ReducedState, ValueDomain};

const Z3_TIMEOUT_MS: u64 = 15_000;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "zero_v0414_p0_bitand_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

fn zero_cli_bin() -> PathBuf {
    if let Some(p) = env::var_os("ZERO_CLI_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_zero-cli") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let exe = env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir");
    let prof_dir = deps_dir.parent().expect("profile dir");
    let same_prof = prof_dir.join("zero-cli");
    if same_prof.is_file() {
        return same_prof;
    }
    let target_root = prof_dir.parent().expect("target dir");
    let rel = target_root.join("release").join("zero-cli");
    if rel.is_file() {
        return rel;
    }
    panic!("could not locate zero-cli binary near {}", exe.display());
}

fn run_zero_cargo(proj: &Path, target_dir: &Path, cargo_args: &[&str]) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(cargo_args)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("ZERO_WRAP", "all")
        .env_remove("ZERO_WRAP_TV")
        .env_remove("ZERO_TV_Z3")
        .env_remove("ZERO_WRAP_STRICT")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN");
    cmd.output().expect("spawn zero-cli cargo")
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    let slice = bytes.get(off..off + 8).expect("stdout u64 slice");
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    u64::from_le_bytes(arr)
}

fn fuzz_gamma_tup_18_ref(a: u32, b: u32, c: u32, sel: u32) -> (u32, u32) {
    if (sel & 1u32) != 0u32 {
        if a < b {
            (a.wrapping_add(b), c ^ 0x65E2099Fu32)
        } else {
            (a.wrapping_sub(b), c.wrapping_mul(50143u32))
        }
    } else if (sel & 2u32) != 0u32 {
        (b ^ c, a.wrapping_add(50143u32))
    } else {
        (a ^ b ^ c, (b >> 3u32).wrapping_add(1u32))
    }
}

const FUZZ_GAMMA_TUP_18_SRC: &str = r#"
pub fn fuzz_gamma_tup_18(a: u32, b: u32, c: u32, sel: u32) -> (u32, u32) {
    if (sel & 1u32) != 0u32 {
        if a < b {
            (a.wrapping_add(b), c ^ 0x65E2099Fu32)
        } else {
            (a.wrapping_sub(b), c.wrapping_mul(50143u32))
        }
    } else {
        if (sel & 2u32) != 0u32 {
            (b ^ c, a.wrapping_add(50143u32))
        } else {
            (a ^ b ^ c, (b >> 3u32).wrapping_add(1u32))
        }
    }
}
"#;

#[test]
fn law1_bitand_refinement_respects_multibit_vs_bool() {
    let multibit_tys = [
        ElemTy::U8,
        ElemTy::U16,
        ElemTy::U32,
        ElemTy::U64,
        ElemTy::I8,
        ElemTy::I16,
        ElemTy::I32,
        ElemTy::I64,
    ];
    for ty in multibit_tys {
        let mut f = Function::new("multibit_bitand_false");
        let root = f.root_region;
        let sel = f.add_param("sel", ty, ty.natural_domain());
        let mask1 = f.push_node(root, ty, Op::ConstInt(1));
        let band = f.push_node(root, ty, Op::BitAnd(sel, mask1));

        // 1. (sel & 1 == 0) must NOT falsely narrow sel == 0 on multi-bit integers.
        let mut st_false = ReducedState::top();
        st_false.meet_domain(sel, ty.natural_domain());
        st_false.meet_domain(mask1, ValueDomain::exact(1));
        st_false.meet_domain(band, ty.natural_domain());
        f.refine_pred_state(&mut st_false, band, false);
        assert!(
            !st_false.is_bottom(),
            "refine(BitAnd(sel, 1), false) became bottom for {ty:?}"
        );
        assert_ne!(
            st_false.domain(sel).is_const(),
            Some(0),
            "UNSOUND narrowing: (sel & 1 == 0) forced sel == 0 for {ty:?}"
        );
        assert!(
            st_false.domain(sel).contains(2),
            "sel=2 satisfies (sel & 1 == 0) for {ty:?}"
        );

        // 2. (sel & 1 != 0) DOES soundly prove sel != 0 at all widths.
        let mut st_true = ReducedState::top();
        st_true.meet_domain(sel, ValueDomain::range(0, 15));
        st_true.meet_domain(mask1, ValueDomain::exact(1));
        st_true.meet_domain(band, ValueDomain::range(0, 1));
        f.refine_pred_state(&mut st_true, band, true);
        assert!(!st_true.is_bottom());
        assert!(!st_true.domain(sel).contains(0));
        assert_eq!(st_true.domain(sel), ValueDomain::range(1, 15));

        // 3. eval_rel_bool must NOT conclude (sel & 1) != 0 merely because sel != 0.
        let mut st_nz = ReducedState::top();
        st_nz.meet_domain(sel, ValueDomain::range(1, 10));
        st_nz.meet_domain(mask1, ValueDomain::exact(1));
        st_nz.meet_domain(band, ValueDomain::range(0, 1));
        assert_eq!(
            f.eval_rel_bool(&st_nz, band),
            None,
            "UNSOUND eval_rel_bool: sel in [1,10] includes sel=2 where (2 & 1)==0 for {ty:?}"
        );
    }

    // 4. On 1-bit ElemTy::Bool, (b1 & b2 == 0) STILL soundly refines when one operand is true.
    {
        let mut f = Function::new("bool_bitand_sound");
        let root = f.root_region;
        let b1 = f.add_param("b1", ElemTy::Bool, ElemTy::Bool.natural_domain());
        let b2 = f.add_param("b2", ElemTy::Bool, ElemTy::Bool.natural_domain());
        let band = f.push_node(root, ElemTy::Bool, Op::BitAnd(b1, b2));

        let mut st_known_b1 = ReducedState::top();
        st_known_b1.meet_domain(b1, ValueDomain::exact(1));
        st_known_b1.meet_domain(b2, ElemTy::Bool.natural_domain());
        st_known_b1.meet_domain(band, ElemTy::Bool.natural_domain());
        f.refine_pred_state(&mut st_known_b1, band, false);
        assert!(!st_known_b1.is_bottom());
        assert_eq!(st_known_b1.domain(b2), ValueDomain::exact(0));

        let mut st_both_true = ReducedState::top();
        st_both_true.meet_domain(b1, ValueDomain::exact(1));
        st_both_true.meet_domain(b2, ValueDomain::exact(1));
        st_both_true.meet_domain(band, ElemTy::Bool.natural_domain());
        assert_eq!(f.eval_rel_bool(&st_both_true, band), Some(true));
    }

    // 5. Sibling BitOr on U32: (x | y == 0) ==> x==0 && y==0; (x | y != 0) with x==0 ==> y!=0.
    {
        let mut f = Function::new("u32_bitor_sound");
        let root = f.root_region;
        let x = f.add_param("x", ElemTy::U32, ElemTy::U32.natural_domain());
        let y = f.add_param("y", ElemTy::U32, ElemTy::U32.natural_domain());
        let bor = f.push_node(root, ElemTy::U32, Op::BitOr(x, y));

        let mut st_or_false = ReducedState::top();
        st_or_false.meet_domain(x, ValueDomain::range(0, 10));
        st_or_false.meet_domain(y, ValueDomain::range(0, 10));
        st_or_false.meet_domain(bor, ValueDomain::range(0, 15));
        f.refine_pred_state(&mut st_or_false, bor, false);
        assert_eq!(st_or_false.domain(x), ValueDomain::exact(0));
        assert_eq!(st_or_false.domain(y), ValueDomain::exact(0));

        let mut st_or_true = ReducedState::top();
        st_or_true.meet_domain(x, ValueDomain::exact(0));
        st_or_true.meet_domain(y, ValueDomain::range(0, 10));
        st_or_true.meet_domain(bor, ValueDomain::range(0, 15));
        f.refine_pred_state(&mut st_or_true, bor, true);
        assert_eq!(st_or_true.domain(y), ValueDomain::range(1, 10));
    }

    // 6. Sibling BitNot on multi-bit U32 of Bool input must NOT invert truthiness.
    {
        let mut f = Function::new("multibit_bitnot_guard");
        let root = f.root_region;
        let b = f.add_param("b", ElemTy::Bool, ElemTy::Bool.natural_domain());
        let wide_not = f.push_node(root, ElemTy::U32, Op::BitNot(b));
        let mut st = ReducedState::top();
        st.meet_domain(b, ValueDomain::exact(1));
        st.meet_domain(wide_not, ElemTy::U32.natural_domain());
        // !1u32 == 0xFFFF_FFFE != 0, so eval_rel_bool must NOT report Some(false).
        assert_ne!(f.eval_rel_bool(&st, wide_not), Some(false));
        let mut st_false = ReducedState::top();
        st_false.meet_domain(b, ElemTy::Bool.natural_domain());
        st_false.meet_domain(wide_not, ElemTy::U32.natural_domain());
        f.refine_pred_state(&mut st_false, wide_not, false);
        assert_ne!(st_false.domain(b), ValueDomain::exact(1));
    }

    // 7. Cast(Bool -> U32) preserves ==0 vs !=0.
    {
        let mut f = Function::new("bool_cast_u32");
        let root = f.root_region;
        let a = f.add_param("a", ElemTy::U32, ElemTy::U32.natural_domain());
        let c5 = f.push_node(root, ElemTy::U32, Op::ConstInt(5));
        let cmp = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, a, c5));
        let cast = f.push_node(
            root,
            ElemTy::U32,
            Op::Cast {
                val: cmp,
                to: ElemTy::U32,
                signed: false,
            },
        );
        let mut st = ReducedState::top();
        st.meet_domain(a, ValueDomain::range(0, 10));
        st.meet_domain(c5, ValueDomain::exact(5));
        st.meet_domain(cmp, ElemTy::Bool.natural_domain());
        st.meet_domain(cast, ValueDomain::range(0, 1));
        f.refine_pred_state(&mut st, cast, true);
        assert_eq!(st.domain(a), ValueDomain::range(0, 4));
    }
}

#[test]
fn law2_fuzz_gamma_tup_18_0ulp_parity_and_z3_unsat() {
    // 1. Parse, optimize (`prove_and_optimize`), frozen TCB (`verify_all`), and Z3 byte-TV.
    let mir_mod = compile_source_via_rustc_mir_permissive("repro_tup_18", FUZZ_GAMMA_TUP_18_SRC)
        .expect("MIR parse fuzz_gamma_tup_18");
    let func = mir_mod
        .functions
        .iter()
        .find(|f| f.name == "fuzz_gamma_tup_18")
        .expect("find fuzz_gamma_tup_18");

    let mut bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function fuzz_gamma_tup_18");
    verify_x86_bundle_bytes(&mut bundle, Z3_TIMEOUT_MS).expect("Z3 byte-TV UNSAT");

    // 2. Build 65 test vectors: exact vec=8 failing case + 64 SplitMix64 vectors covering all 4 branches.
    let mut vecs: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(65);
    // Exact vec=8 failing case: Branch 3 (`sel & 1 == 0 && sel & 2 != 0`) -> 0xbd104385:0xa3d39299.
    vecs.push((0xa3d2_ceba, 0xeba7_21d8, 0x56b7_625d, 2));
    assert_eq!(
        fuzz_gamma_tup_18_ref(0xa3d2_ceba, 0xeba7_21d8, 0x56b7_625d, 2),
        (0xbd10_4385, 0xa3d3_9299)
    );
    let mut rng = SplitMix64::new(0x517C_C1B7_2722_0A95 ^ 0xDEAD_BEEF_CAFE_BABE);
    for idx in 0..64u32 {
        let a = rng.next_u32();
        let b = rng.next_u32();
        let c = rng.next_u32();
        // Ensure all 4 `(sel & 3)` branches are heavily covered, plus arbitrary upper bits.
        let sel = (rng.next_u32() & !3u32) | (idx & 3u32);
        vecs.push((a, b, c, sel));
    }

    // 3. ET_EXEC direct verification across all 65 vectors.
    for (vi, &(a, b, c, sel)) in vecs.iter().enumerate() {
        let spec = ExecSpec {
            scalar_args: vec![i64::from(a), i64::from(b), i64::from(c), i64::from(sel)],
            ..ExecSpec::default()
        };
        let exec = compile_x86_64_exec(&bundle.lowered, &spec).expect("compile_x86_64_exec");
        let (stdout, _) = run_elf_exec_atomic(&format!("p0_tup18_{vi}"), &exec.elf_bytes)
            .expect("run_elf_exec_atomic");
        let got0 = read_u64_le(&stdout, 0) as u32;
        let got1 = read_u64_le(&stdout, 8) as u32;
        let want = fuzz_gamma_tup_18_ref(a, b, c, sel);
        assert_eq!(
            (got0, got1),
            want,
            "ET_EXEC mismatch on vec={vi} ({a:#x},{b:#x},{c:#x},{sel:#x}): got={got0:08x}:{got1:08x} want={:08x}:{:08x}",
            want.0,
            want.1
        );
    }

    // 4. End-to-end live `zero cargo run --release --offline` vs `rustc -O3` parity.
    let tmp = TempDir::new("cargo_tup18");
    let proj = tmp.path();
    fs::create_dir_all(proj.join("src")).expect("mkdir src");
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"repro_tup18\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write Cargo.toml");

    let mut main_rs = String::from(FUZZ_GAMMA_TUP_18_SRC);
    main_rs.push_str("\nfn main() {\n    let vecs: [(u32, u32, u32, u32); 65] = [\n");
    for &(a, b, c, sel) in &vecs {
        let _ = writeln!(
            main_rs,
            "        ({a:#x}u32, {b:#x}u32, {c:#x}u32, {sel:#x}u32),"
        );
    }
    main_rs.push_str(
        "    ];\n    for (i, &(a, b, c, sel)) in vecs.iter().enumerate() {\n        let (r0, r1) = fuzz_gamma_tup_18(a, b, c, sel);\n        println!(\"{i}:{r0:08x}:{r1:08x}\");\n    }\n}\n",
    );
    fs::write(proj.join("src/main.rs"), &main_rs).expect("write main.rs");

    let plain_target = proj.join("target_plain");
    let plain_out = Command::new("cargo")
        .current_dir(proj)
        .args(["run", "--release", "--offline"])
        .env("CARGO_TARGET_DIR", &plain_target)
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .output()
        .expect("run plain rustc -O3");
    assert!(
        plain_out.status.success(),
        "plain cargo run failed: {}",
        String::from_utf8_lossy(&plain_out.stderr)
    );

    let zero_target = proj.join("target_zero");
    let zero_out = run_zero_cargo(proj, &zero_target, &["run", "--release", "--offline"]);
    assert!(
        zero_out.status.success(),
        "zero cargo run failed: {}",
        String::from_utf8_lossy(&zero_out.stderr)
    );

    let plain_stdout = String::from_utf8_lossy(&plain_out.stdout);
    let zero_stdout = String::from_utf8_lossy(&zero_out.stdout);
    let plain_lines: Vec<&str> = plain_stdout.lines().collect();
    let zero_lines: Vec<&str> = zero_stdout.lines().collect();
    assert_eq!(plain_lines.len(), 65);
    assert_eq!(zero_lines, plain_lines, "zero cargo vs rustc -O3 mismatch");
    assert_eq!(zero_lines[0], "0:bd104385:a3d39299");

    let bin_path = zero_target.join("release/repro_tup18");
    let nm = Command::new("nm")
        .arg(&bin_path)
        .output()
        .expect("nm release bin");
    assert!(nm.status.success());
    let nm_str = String::from_utf8_lossy(&nm.stdout);
    assert!(
        nm_str.contains("__zero_wrap_") && nm_str.contains("fuzz_gamma_tup_18"),
        "expected __zero_wrap_fuzz_gamma_tup_18 symbol in release bin"
    );
}

fn sibling_bitops_u32_ref(a: u32, b: u32, sel: u32, m: u32) -> (u32, u32) {
    let r0 = if (sel & m) == 0 {
        if (sel & (m ^ 7u32)) != 0 {
            a.wrapping_add(b)
        } else {
            a ^ b
        }
    } else if (sel & 1u32) != 0 {
        a.wrapping_sub(b)
    } else {
        b.wrapping_mul(3u32)
    };
    let r1 = if (a | m) == 0 {
        11u32
    } else if (b | m) != 0 {
        if (a ^ m) == 0 {
            a.wrapping_add(17u32)
        } else if (if (sel & 1u32) == 0 {
            sel & 2u32
        } else {
            sel & 4u32
        }) != 0
        {
            a.wrapping_add(b ^ m)
        } else if (sel & 4u32) == 0 && (sel & 8u32) != 0 {
            a.wrapping_add(55u32)
        } else {
            b.wrapping_add(29u32)
        }
    } else {
        41u32
    };
    (r0, r1)
}

fn sibling_bitops_u64_ref(a: u64, b: u64, sel: u64, m: u64) -> (u64, u64) {
    let r0 = if (sel & m) == 0 {
        if (sel & (m ^ 7u64)) != 0 {
            a.wrapping_add(b)
        } else {
            a ^ b
        }
    } else if (sel & 1u64) != 0 {
        a.wrapping_sub(b)
    } else {
        b.wrapping_mul(3u64)
    };
    let r1 = if (a | m) == 0 {
        11u64
    } else if (b | m) != 0 {
        if (a ^ m) == 0 {
            a.wrapping_add(17u64)
        } else if (if (sel & 1u64) == 0 {
            sel & 2u64
        } else {
            sel & 4u64
        }) != 0
        {
            a.wrapping_add(b ^ m)
        } else if (sel & 4u64) == 0 && (sel & 8u64) != 0 {
            a.wrapping_add(55u64)
        } else {
            b.wrapping_add(29u64)
        }
    } else {
        41u64
    };
    (r0, r1)
}

const SIBLING_BITOPS_SRC: &str = r#"
pub fn sibling_bitops_u32(a: u32, b: u32, sel: u32, m: u32) -> (u32, u32) {
    let r0 = if (sel & m) == 0u32 {
        if (sel & (m ^ 7u32)) != 0u32 {
            a.wrapping_add(b)
        } else {
            a ^ b
        }
    } else if (sel & 1u32) != 0u32 {
        a.wrapping_sub(b)
    } else {
        b.wrapping_mul(3u32)
    };
    let r1 = if (a | m) == 0u32 {
        11u32
    } else if (b | m) != 0u32 {
        if (a ^ m) == 0u32 {
            a.wrapping_add(17u32)
        } else if (if (sel & 1u32) == 0u32 { sel & 2u32 } else { sel & 4u32 }) != 0u32 {
            a.wrapping_add(b ^ m)
        } else if (sel & 4u32) == 0u32 && (sel & 8u32) != 0u32 {
            a.wrapping_add(55u32)
        } else {
            b.wrapping_add(29u32)
        }
    } else {
        41u32
    };
    (r0, r1)
}

pub fn sibling_bitops_u64(a: u64, b: u64, sel: u64, m: u64) -> (u64, u64) {
    let r0 = if (sel & m) == 0u64 {
        if (sel & (m ^ 7u64)) != 0u64 {
            a.wrapping_add(b)
        } else {
            a ^ b
        }
    } else if (sel & 1u64) != 0u64 {
        a.wrapping_sub(b)
    } else {
        b.wrapping_mul(3u64)
    };
    let r1 = if (a | m) == 0u64 {
        11u64
    } else if (b | m) != 0u64 {
        if (a ^ m) == 0u64 {
            a.wrapping_add(17u64)
        } else if (if (sel & 1u64) == 0u64 { sel & 2u64 } else { sel & 4u64 }) != 0u64 {
            a.wrapping_add(b ^ m)
        } else if (sel & 4u64) == 0u64 && (sel & 8u64) != 0u64 {
            a.wrapping_add(55u64)
        } else {
            b.wrapping_add(29u64)
        }
    } else {
        41u64
    };
    (r0, r1)
}
"#;

#[test]
fn law3_sibling_bitops_multibit_opt_and_o3_parity() {
    let mir_mod = compile_source_via_rustc_mir_permissive("sibling_bitops", SIBLING_BITOPS_SRC)
        .expect("MIR parse sibling_bitops");
    let fn_u32 = mir_mod
        .functions
        .iter()
        .find(|f| f.name == "sibling_bitops_u32")
        .expect("find sibling_bitops_u32");
    let fn_u64 = mir_mod
        .functions
        .iter()
        .find(|f| f.name == "sibling_bitops_u64")
        .expect("find sibling_bitops_u64");

    let mut b32 =
        compile_and_verify_function(fn_u32, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function sibling_bitops_u32");
    verify_x86_bundle_bytes(&mut b32, Z3_TIMEOUT_MS).expect("Z3 byte-TV UNSAT u32");

    let mut b64 =
        compile_and_verify_function(fn_u64, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function sibling_bitops_u64");
    verify_x86_bundle_bytes(&mut b64, Z3_TIMEOUT_MS).expect("Z3 byte-TV UNSAT u64");

    let mut rng = SplitMix64::new(0xA1B2_C3D4_E5F6_0718);
    let mut vecs = Vec::with_capacity(32);
    for m in 0..16u64 {
        let a = if m % 3 == 0 { 0 } else { m };
        let b = if m % 2 == 0 { 0 } else { m ^ 5 };
        let sel = (m + 1) & 15;
        vecs.push((a, b, sel, m));
    }
    for _ in 0..16 {
        vecs.push((
            rng.next_u64() & 0xFFFF,
            rng.next_u64() & 0xFFFF,
            rng.next_u64() & 15,
            rng.next_u64() & 15,
        ));
    }

    for (vi, &(a, b, sel, m)) in vecs.iter().enumerate() {
        let (a32, b32_in, sel32, m32) = (a as u32, b as u32, sel as u32, m as u32);
        let spec32 = ExecSpec {
            scalar_args: vec![
                i64::from(a32),
                i64::from(b32_in),
                i64::from(sel32),
                i64::from(m32),
            ],
            ..ExecSpec::default()
        };
        let ex32 = compile_x86_64_exec(&b32.lowered, &spec32).expect("exec32");
        let (out32, _) =
            run_elf_exec_atomic(&format!("p0_sib32_{vi}"), &ex32.elf_bytes).expect("run32");
        let got32 = (read_u64_le(&out32, 0) as u32, read_u64_le(&out32, 8) as u32);
        assert_eq!(
            got32,
            sibling_bitops_u32_ref(a32, b32_in, sel32, m32),
            "u32 mismatch vec={vi} ({a32},{b32_in},{sel32},{m32})"
        );

        let spec64 = ExecSpec {
            scalar_args: vec![a as i64, b as i64, sel as i64, m as i64],
            ..ExecSpec::default()
        };
        let ex64 = compile_x86_64_exec(&b64.lowered, &spec64).expect("exec64");
        let (out64, _) =
            run_elf_exec_atomic(&format!("p0_sib64_{vi}"), &ex64.elf_bytes).expect("run64");
        let got64 = (read_u64_le(&out64, 0), read_u64_le(&out64, 8));
        assert_eq!(
            got64,
            sibling_bitops_u64_ref(a, b, sel, m),
            "u64 mismatch vec={vi} ({a},{b},{sel},{m})"
        );
    }

    // End-to-end zero cargo vs rustc -O3 parity across 0..16 masks.
    let tmp = TempDir::new("cargo_sib");
    let proj = tmp.path();
    fs::create_dir_all(proj.join("src")).expect("mkdir src");
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"sibling_bitops\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write Cargo.toml");

    let mut main_rs = String::from(SIBLING_BITOPS_SRC);
    main_rs.push_str("\nfn main() {\n    let vecs: [(u64, u64, u64, u64); 32] = [\n");
    for &(a, b, sel, m) in &vecs {
        let _ = writeln!(main_rs, "        ({a}u64, {b}u64, {sel}u64, {m}u64),");
    }
    main_rs.push_str(
        "    ];\n    for (i, &(a, b, sel, m)) in vecs.iter().enumerate() {\n        let u32_r = sibling_bitops_u32(a as u32, b as u32, sel as u32, m as u32);\n        let u64_r = sibling_bitops_u64(a, b, sel, m);\n        println!(\"{i}:{:08x}:{:08x}:{:016x}:{:016x}\", u32_r.0, u32_r.1, u64_r.0, u64_r.1);\n    }\n}\n",
    );
    fs::write(proj.join("src/main.rs"), &main_rs).expect("write main.rs");

    let plain_out = Command::new("cargo")
        .current_dir(proj)
        .args(["run", "--release", "--offline"])
        .env("CARGO_TARGET_DIR", proj.join("target_plain"))
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .output()
        .expect("run plain rustc -O3");
    assert!(plain_out.status.success());

    let zero_out = run_zero_cargo(
        proj,
        &proj.join("target_zero"),
        &["run", "--release", "--offline"],
    );
    assert!(
        zero_out.status.success(),
        "zero cargo sibling_bitops failed: {}",
        String::from_utf8_lossy(&zero_out.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&zero_out.stdout),
        String::from_utf8_lossy(&plain_out.stdout),
        "sibling_bitops zero cargo vs rustc -O3 mismatch"
    );
}
