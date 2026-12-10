#![forbid(unsafe_code)]

//! V0.4.17 Wave-7 Qdrant Epilogue Factorization Laws:
//! - Law 1: `I32ToF32`, `NegI32ToF32` (`Cast(Neg(acc) -> F32)`, `+0.0`),
//!   `I32ToF32Neg` (`Neg(Cast(acc -> F32))`, `-0.0`), and all 4 parameterized
//!   `Cosine3F32 { zero_guard, fused_sqrt }` shapes classify from MIR, factor into
//!   pure integer `f_int`, lower to AVX2, and discharge Z3 `QF_BV` TV.
//! - Law 2: `build_bridge_spec_with_epilogue` + `bridge_rlib_source` deduplicate
//!   `#[repr(C)] struct ZeroCos3(i32, i32, i32);`, emit `_mm_sqrt_ss` (0 `.sqrt()`),
//!   compile cleanly as `#![no_std]` with `-D warnings`, and achieve 0-ULP bit-exact
//!   SplitMix64 counterfactual parity (including `+0.0` vs `-0.0` empty-slice `.to_bits()`).

#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use rng::splitmix64;
use zero::cli::CertifiedArtifact;
use zero::cli::archive::{emit_unix_ar_archive, verify_unix_ar_archive};
use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::{
    bridge_rlib_source, compile_bridge_rlib, emit_hybrid_body,
};
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::cargo_wrap::epilogue::{build_bridge_spec_with_epilogue, factor_post_epilogue};
use zero::cli::cargo_wrap::splice::{BodySplice, write_shadow_tree};
use zero::cli::cargo_wrap::tv_seam::verify_tv_bounded;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::ir::{Function, ProofTier, RvsdgModule};
use zero::monoid::{TwoBufPostEpilogue, classify_twobuf_reduce_with_fp_flag};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;

const EPILOGUE_CRATE_SRC: &str = r#"#![forbid(unsafe_code)]

pub type Score = f32;

pub fn dot_bytes_f32(v1: &[u8], v2: &[u8]) -> Score {
    let mut dot = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
    }
    dot as Score
}

pub fn euclid_neg_i32_to_f32(v1: &[u8], v2: &[u8]) -> Score {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let d = i32::from(*a) - i32::from(*b);
            d * d
        })
        .sum::<i32>() as Score
}

pub fn euclid_neg_after_cast_f32(v1: &[u8], v2: &[u8]) -> Score {
    -(v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let d = i32::from(*a) - i32::from(*b);
            d * d
        })
        .sum::<i32>() as Score)
}

pub fn cosine_guarded_fused(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot = 0i32;
    let mut n1 = 0i32;
    let mut n2 = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
        n1 += i32::from(*a) * i32::from(*a);
        n2 += i32::from(*b) * i32::from(*b);
    }
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }
    dot as f32 / (n1 as f32 * n2 as f32).sqrt()
}

pub fn cosine_guarded_split(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot = 0i32;
    let mut n1 = 0i32;
    let mut n2 = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
        n1 += i32::from(*a) * i32::from(*a);
        n2 += i32::from(*b) * i32::from(*b);
    }
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }
    dot as f32 / ((n1 as f32).sqrt() * (n2 as f32).sqrt())
}

pub fn cosine_unguarded_split(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot = 0i32;
    let mut n1 = 0i32;
    let mut n2 = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
        n1 += i32::from(*a) * i32::from(*a);
        n2 += i32::from(*b) * i32::from(*b);
    }
    dot as f32 / ((n1 as f32).sqrt() * (n2 as f32).sqrt())
}

pub fn cosine_unguarded_fused(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot = 0i32;
    let mut n1 = 0i32;
    let mut n2 = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
        n1 += i32::from(*a) * i32::from(*a);
        n2 += i32::from(*b) * i32::from(*b);
    }
    dot as f32 / (n1 as f32 * n2 as f32).sqrt()
}
"#;

const DRIVER_SRC: &str = r#"#![forbid(unsafe_code)]

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn gen_u8(len: usize, seed: &mut u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(((splitmix64(seed) >> 56) & 0x3F) as u8 + 1);
    }
    out
}

fn main() {
    assert_eq!(orig::dot_bytes_f32(&[], &[]).to_bits(), wrap::dot_bytes_f32(&[], &[]).to_bits());
    assert_eq!(wrap::euclid_neg_i32_to_f32(&[], &[]).to_bits(), 0x0000_0000u32);
    assert_eq!(wrap::euclid_neg_after_cast_f32(&[], &[]).to_bits(), 0x8000_0000u32);
    assert_eq!(orig::euclid_neg_i32_to_f32(&[], &[]).to_bits(), wrap::euclid_neg_i32_to_f32(&[], &[]).to_bits());
    assert_eq!(orig::euclid_neg_after_cast_f32(&[], &[]).to_bits(), wrap::euclid_neg_after_cast_f32(&[], &[]).to_bits());
    assert_eq!(wrap::cosine_guarded_fused(&[], &[]).to_bits(), 0x0000_0000u32);
    assert_eq!(wrap::cosine_guarded_split(&[], &[]).to_bits(), 0x0000_0000u32);

    let zeros = vec![0u8; 64];
    let ones = vec![1u8; 64];
    assert_eq!(wrap::cosine_guarded_fused(&zeros, &ones).to_bits(), 0x0000_0000u32);
    assert_eq!(wrap::cosine_guarded_split(&ones, &zeros).to_bits(), 0x0000_0000u32);

    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut prev_cos = None;
    for &d in &[1usize, 15, 16, 31, 32, 33, 64, 128] {
        let a = gen_u8(d, &mut seed);
        let b = gen_u8(d, &mut seed);
        assert_eq!(orig::dot_bytes_f32(&a, &b).to_bits(), wrap::dot_bytes_f32(&a, &b).to_bits(), "dot d={d}");
        assert_eq!(orig::euclid_neg_i32_to_f32(&a, &b).to_bits(), wrap::euclid_neg_i32_to_f32(&a, &b).to_bits(), "euc1 d={d}");
        assert_eq!(orig::euclid_neg_after_cast_f32(&a, &b).to_bits(), wrap::euclid_neg_after_cast_f32(&a, &b).to_bits(), "euc2 d={d}");
        let cf = wrap::cosine_guarded_fused(&a, &b);
        assert_eq!(orig::cosine_guarded_fused(&a, &b).to_bits(), cf.to_bits(), "cgf d={d}");
        assert_eq!(orig::cosine_guarded_split(&a, &b).to_bits(), wrap::cosine_guarded_split(&a, &b).to_bits(), "cgs d={d}");
        assert_eq!(orig::cosine_unguarded_split(&a, &b).to_bits(), wrap::cosine_unguarded_split(&a, &b).to_bits(), "cus d={d}");
        assert_eq!(orig::cosine_unguarded_fused(&a, &b).to_bits(), wrap::cosine_unguarded_fused(&a, &b).to_bits(), "cuf d={d}");
        if d >= 32 {
            if let Some(p) = prev_cos {
                assert_ne!(p, cf.to_bits(), "counterfactual non-degenerate");
            }
            prev_cos = Some(cf.to_bits());
        }
    }
}
"#;

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn prep_like_whole_module(orig_mod: &RvsdgModule, fid: usize) -> Function {
    let budget = InlineBudget {
        max_callee_nodes: 256,
        max_depth: 4,
        max_module_growth: 65536 / 16,
        ..InlineBudget::default()
    };
    let mut work_mod = orig_mod.clone();
    work_mod.entry = fid;
    let _ = inline_pure_dag(&mut work_mod, fid, budget).unwrap();
    let mut cur_fn = work_mod.functions[fid].clone();
    chordal_ra::apply_pre_ra_collapse(&mut cur_fn, None, None);
    collapse_pure_gammas_and_hoist_bounds(&mut cur_fn);
    let elab = elaborate_function_with_config(&cur_fn, ElabConfig::default()).unwrap();
    if elab.func != cur_fn {
        cur_fn = elab.func;
    }
    chordal_ra::apply_pre_ra_collapse(&mut cur_fn, None, None);
    cur_fn
}

fn run_rustc(args: &[&str]) {
    let out = Command::new("rustc").args(args).output().unwrap();
    assert!(
        out.status.success(),
        "rustc {:?} failed:\n{}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn law1_epilogue_factoring_z3_and_nostd_bridge_parity() {
    let mut s = 0x1234_5678_9abc_def0u64;
    let nonce = splitmix64(&mut s);
    let root = std::env::temp_dir().join(format!("zero_w7_epi_law_{nonce:016x}"));
    let _guard = TempDirGuard(root.clone());
    let src_dir = root.join("src");
    let shadow_dir = root.join("shadow");
    let out_dir = root.join("out");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&shadow_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let lib_rs = src_dir.join("lib.rs");
    fs::write(&lib_rs, EPILOGUE_CRATE_SRC).unwrap();
    let mir_path = root.join("epilogue.mir");
    run_rustc(&[
        "--crate-type",
        "lib",
        "--crate-name",
        "epi_test",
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
        mir_path.to_str().unwrap(),
        lib_rs.to_str().unwrap(),
    ]);

    let mir_text = fs::read_to_string(&mir_path).unwrap();
    let pairs = parse_mir_crate_text(&mir_text).unwrap();
    let names: Vec<String> = pairs.iter().map(|(n, _)| n.clone()).collect();
    let fns: Vec<Function> = pairs.into_iter().map(|(_, f)| f).collect();
    let orig_mod = RvsdgModule {
        name: "epi_test".to_owned(),
        functions: fns,
        entry: 0,
    };
    let tree = discover_crate_tree(&lib_rs).unwrap();
    assert!(tree.forbid_unsafe);

    let expected = [
        ("dot_bytes_f32", TwoBufPostEpilogue::I32ToF32),
        ("euclid_neg_i32_to_f32", TwoBufPostEpilogue::NegI32ToF32),
        ("euclid_neg_after_cast_f32", TwoBufPostEpilogue::I32ToF32Neg),
        (
            "cosine_guarded_fused",
            TwoBufPostEpilogue::Cosine3F32 {
                zero_guard: true,
                fused_sqrt: true,
            },
        ),
        (
            "cosine_guarded_split",
            TwoBufPostEpilogue::Cosine3F32 {
                zero_guard: true,
                fused_sqrt: false,
            },
        ),
        (
            "cosine_unguarded_split",
            TwoBufPostEpilogue::Cosine3F32 {
                zero_guard: false,
                fused_sqrt: false,
            },
        ),
        (
            "cosine_unguarded_fused",
            TwoBufPostEpilogue::Cosine3F32 {
                zero_guard: false,
                fused_sqrt: true,
            },
        ),
    ];

    let mut ar_objs: Vec<(String, Vec<u8>)> = Vec::new();
    let mut specs: Vec<BridgeFnSpec> = Vec::new();
    let mut splices: Vec<BodySplice> = Vec::new();
    let hash16 = "deadbeefcafebabe";
    let bridge_crate = format!("__zero_wrap_bridge_{hash16}");

    for (fn_name, expected_epi) in expected {
        let fid = names
            .iter()
            .position(|n| n == fn_name)
            .unwrap_or_else(|| panic!("missing MIR fn {fn_name}"));
        let df_idx = tree
            .fns
            .iter()
            .position(|d| d.fn_name == fn_name)
            .unwrap_or_else(|| panic!("missing discovered fn {fn_name}"));
        let mut cur_fn = prep_like_whole_module(&orig_mod, fid);
        let sym = format!("__zero_wrap_epi_{fn_name}");
        cur_fn.name = sym.clone();

        let orig_spec = classify_twobuf_reduce_with_fp_flag(&cur_fn, None, false)
            .unwrap_or_else(|| panic!("{fn_name} did not classify"));
        assert_eq!(orig_spec.epilogue, expected_epi, "{fn_name} epilogue");
        assert!(!orig_spec.is_directly_lowerable());

        let factored = factor_post_epilogue(&cur_fn)
            .unwrap_or_else(|| panic!("{fn_name} factor_post_epilogue failed"));
        assert_eq!(factored.epilogue, expected_epi);
        assert!(
            classify_twobuf_reduce_with_fp_flag(&factored.f_int, None, false)
                .is_some_and(|s| s.is_directly_lowerable()),
            "{fn_name} f_int must be directly lowerable"
        );

        let (mut bundle, elf, assess) = compile_and_classify_native_elf(&factored.f_int).unwrap();
        assert_eq!(
            bundle.proof.trust_boundary.proof_tier,
            ProofTier::BitExactQFBV
        );
        assert_eq!(assess.tier, OffloadTier::Avx2OffloadRecommended);
        verify_tv_bounded(&mut bundle).unwrap();

        let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
            panic!("expected X86Object");
        };
        let actual_sym = elf.symbols.first().map(|s| s.name.clone()).unwrap_or(sym);
        let spec = build_bridge_spec_with_epilogue(
            &tree,
            &tree.fns[df_idx],
            &factored.f_int,
            &bundle.opt.optimized.func,
            &bundle.lowered,
            &actual_sym,
            Some(factored.epilogue),
        )
        .unwrap();

        let df = &tree.fns[df_idx];
        let orig_body = &tree.files[df.file_idx].source[df.body_start..df.body_end];
        let body = emit_hybrid_body(Some(&bridge_crate), specs.len(), &spec, orig_body, true)
            .expect("hybrid body expected");
        splices.push(BodySplice {
            fn_idx: df_idx,
            replacement_body: body,
            preserve_param_mut: true,
            inject_inline: false,
        });
        ar_objs.push((format!("{actual_sym}.o"), obj.elf_bytes.clone()));
        specs.push(spec);
    }

    let ar_refs: Vec<(&str, &[u8])> = ar_objs
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect();
    let ar_bytes = emit_unix_ar_archive(&ar_refs).unwrap();
    verify_unix_ar_archive(&ar_bytes).unwrap();
    fs::write(
        shadow_dir.join(format!("libzero_wrap_{hash16}.a")),
        &ar_bytes,
    )
    .unwrap();

    let spec_refs: Vec<&BridgeFnSpec> = specs.iter().collect();
    let rlib_src = bridge_rlib_source(&spec_refs);
    assert!(rlib_src.starts_with("#![no_std]\n"));
    assert_eq!(
        rlib_src.matches("struct ZeroCos3(i32, i32, i32);").count(),
        1,
        "ZeroCos3 must be deduplicated across all 4 Cosine3F32 specs:\n{rlib_src}"
    );
    assert!(rlib_src.contains("_mm_sqrt_ss"));
    assert!(!rlib_src.contains(".sqrt()"));

    let rlib_path = compile_bridge_rlib(
        Path::new("rustc"),
        "2021",
        &shadow_dir,
        &out_dir,
        hash16,
        &spec_refs,
    )
    .unwrap();
    // Enforce zero warnings on the generated #![no_std] bridge crate.
    let warn_chk = Command::new("rustc")
        .args([
            "--crate-type",
            "rlib",
            "--edition",
            "2021",
            "--crate-name",
            &bridge_crate,
            "-D",
            "warnings",
            "-L",
            &format!("native={}", shadow_dir.display()),
            "-l",
            &format!("static:+bundle=zero_wrap_{hash16}"),
            "-o",
            out_dir.join("warn_chk.rlib").to_str().unwrap(),
            shadow_dir.join("zero_wrap_bridge.rs").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        warn_chk.status.success(),
        "bridge rlib -D warnings failed:\n{}",
        String::from_utf8_lossy(&warn_chk.stderr)
    );

    let shadow_plan = write_shadow_tree(&tree, &shadow_dir, &splices).unwrap();
    let orig_rlib = out_dir.join("liborig.rlib");
    let wrap_rlib = out_dir.join("libwrap.rlib");
    run_rustc(&[
        "--crate-type",
        "rlib",
        "--crate-name",
        "orig",
        "--edition",
        "2021",
        "-C",
        "opt-level=3",
        "-D",
        "warnings",
        "-o",
        orig_rlib.to_str().unwrap(),
        lib_rs.to_str().unwrap(),
    ]);
    run_rustc(&[
        "--crate-type",
        "rlib",
        "--crate-name",
        "wrap",
        "--edition",
        "2021",
        "-C",
        "opt-level=3",
        "-D",
        "warnings",
        "--extern",
        &format!("{bridge_crate}={}", rlib_path.display()),
        "-L",
        &format!("dependency={}", out_dir.display()),
        "-o",
        wrap_rlib.to_str().unwrap(),
        shadow_plan.shadow_root_input.to_str().unwrap(),
    ]);

    let driver_rs = root.join("driver.rs");
    let driver_bin = root.join("driver");
    fs::write(&driver_rs, DRIVER_SRC).unwrap();
    run_rustc(&[
        "--edition",
        "2021",
        "-C",
        "opt-level=3",
        "-D",
        "warnings",
        "--extern",
        &format!("orig={}", orig_rlib.display()),
        "--extern",
        &format!("wrap={}", wrap_rlib.display()),
        "-L",
        &format!("dependency={}", out_dir.display()),
        "-o",
        driver_bin.to_str().unwrap(),
        driver_rs.to_str().unwrap(),
    ]);
    let run_out = Command::new(&driver_bin).output().unwrap();
    assert!(
        run_out.status.success(),
        "driver parity failed:\n{}",
        String::from_utf8_lossy(&run_out.stderr)
    );
}
