#![forbid(unsafe_code)]

//! V0.4.18 Wave-8 Lane-A Short-Slice Zero-Overhead Tiering Laws:
//! - Law 1: `lean/ZeroPhiMasterSpec.lean` SHA-256 lock, `37` theorems,
//!   decoupled `cCall` signature (`DispatchCost.cCall` conflation removed),
//!   pure 7-bit ASCII, `< 39,500 B`, and zero banned tokens / `.olean`.
//! - Law 2: `hybrid_cutoff_elems` Lean bit-parity, soundness & strict
//!   `cutoff - 1` violation check, monotonicity, and SplitMix64 counterfactuals.
//! - Law 3: End-to-end `emitted_unroll_geometry` + `compute_hybrid_cutoff_elems`
//!   over MIR-compiled Qdrant kernels & single-slice AVX2 byte scans.
//! - Law 4: Hygiene (byte caps `< 40,000 B`, ASCII, zero `.clamp(`, zero name hardcoding).

#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::packed_base_reg_map;
use zero::cli::cargo_wrap::bridge::BridgeFnSpec;
use zero::cli::cargo_wrap::bridge_emit::{
    emit_hybrid_body, ir_allows_inline_wrap, ir_is_byte_hw_popcnt, is_fn_0d_dispatch_admissible,
    should_inject_inline,
};
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::cli::cargo_wrap::epilogue::factor_post_epilogue;
use zero::cli::offload_tier::{
    OffloadTier, compile_and_classify_native_elf, compute_0d_dispatch_cost,
    compute_hybrid_cutoff_elems, hybrid_cutoff_elems,
};
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::ir::{ArchProfile, ElemTy, Function, RvsdgModule};
use zero::monoid::classify_twobuf_reduce_with_fp_flag;
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;
use zero::tcb::sha256_hex;
use zero::tv::smt2::{SmtBuilder, bv_u64, smt_not};
use zero::tv::{TvVerdict, return_values_equal};

/// Exact SHA-256 hex digest of Wave-8 `lean/ZeroPhiMasterSpec.lean`.
pub const LEAN_PHI_MASTER_SPEC_W8_SHA256: &str =
    "b0d578bc0e85845fcfb8e3ab2fdec057c7961bae6557da09ecb12212b2efb142";

fn compile_crate_mir_release_like(name: &str, src: &str) -> RvsdgModule {
    static NEXT_NONCE: AtomicU64 = AtomicU64::new(0);
    let mut s = 0x517c_c1b7_2722_0a95u64 ^ NEXT_NONCE.fetch_add(1, Ordering::Relaxed);
    let nonce = splitmix64(&mut s);
    let root =
        std::env::temp_dir().join(format!("zero_w8a_mir_{nonce:016x}_{}", std::process::id()));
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

#[test]
fn law1_lean_phi_master_spec_w8_sha256_and_hygiene_locked() {
    let lean_dir = workspace::workspace_root().join("lean");
    let spec_path = lean_dir.join("ZeroPhiMasterSpec.lean");
    let bytes = fs::read(&spec_path).expect("read lean/ZeroPhiMasterSpec.lean");
    assert!(
        bytes.is_ascii(),
        "ZeroPhiMasterSpec.lean must be 7-bit ASCII"
    );
    assert!(
        bytes.len() < 39_500,
        "ZeroPhiMasterSpec.lean must stay < 39,500 B (got {})",
        bytes.len()
    );
    assert_eq!(sha256_hex(&bytes), LEAN_PHI_MASTER_SPEC_W8_SHA256);

    let mut tampered = bytes.clone();
    tampered[0] ^= 0x01;
    assert_ne!(sha256_hex(&tampered), LEAN_PHI_MASTER_SPEC_W8_SHA256);

    let src = std::str::from_utf8(&bytes).expect("utf8");
    for tok in [
        "sorry",
        "sorryAx",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
        "Mathlib",
    ] {
        assert!(!src.contains(tok), "banned token '{tok}'");
    }
    assert!(
        !src.lines().any(|l| {
            let t = l.trim_start();
            t == "axiom" || t.starts_with("axiom ") || t.starts_with("axiom\t")
        }),
        "banned 'axiom' declaration"
    );
    assert!(
        !src.contains("DispatchCost.cCall"),
        "DispatchCost.cCall conflation alias must stay removed"
    );

    let theorem_count = src.lines().filter(|l| l.starts_with("theorem ")).count();
    assert_eq!(
        theorem_count, 37,
        "expected 37 theorems in ZeroPhiMasterSpec.lean"
    );

    for decl in [
        "def hybridCutoffElems (vc : DispatchCost) (cCall unroll vecW : Nat) : Nat",
        "theorem hybrid_cutoff_breakeven_sound",
        "theorem hybrid_cutoff_below_fails_breakeven",
        "theorem hybrid_cutoff_monotone_call_and_unroll",
        "theorem sibcall_post_free_preserves_leaf",
        "theorem knockout_sibcall_blocked_by_post_work",
    ] {
        assert!(src.contains(decl), "missing declaration: {decl}");
    }

    let olean_count = fs::read_dir(&lean_dir)
        .expect("read lean dir")
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "olean"))
        .count();
    assert_eq!(olean_count, 0, "no .olean artifacts allowed in lean/");
}

#[test]
fn law2_hybrid_cutoff_elems_matches_lean_and_monotone_splitmix64() {
    assert_eq!(hybrid_cutoff_elems(120, 240, 200, 4, 8), 32);
    assert_eq!(hybrid_cutoff_elems(120, 240, 4000, 1, 32), 36);
    assert_eq!(hybrid_cutoff_elems(120, 240, 200, 4, 2), 0);
    assert_eq!(hybrid_cutoff_elems(100, 900, 200, 4, 8), 0);

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut saw_double_call_diff = false;
    let mut saw_double_unroll_diff = false;

    for _ in 0..256 {
        let vec_w = 4u64 + (splitmix64(&mut seed) % 29);
        let unroll = 1u64 + (splitmix64(&mut seed) % 8);
        let c_scalar = 50u64 + (splitmix64(&mut seed) % 600);
        let max_vec = c_scalar * vec_w - 1;
        let c_vec = 1u64 + (splitmix64(&mut seed) % max_vec);
        let c_call = 100u64 + (splitmix64(&mut seed) % 30_000);

        let cutoff = hybrid_cutoff_elems(c_scalar, c_vec, c_call, unroll, vec_w);
        assert!(cutoff >= unroll * vec_w);
        assert!(
            (cutoff as u128) * (c_vec as u128) + (c_call as u128) * (vec_w as u128)
                <= (cutoff as u128) * (c_scalar as u128) * (vec_w as u128)
        );

        if cutoff > unroll * vec_w {
            let below = cutoff - 1;
            assert!(
                (below as u128) * (c_scalar as u128) * (vec_w as u128)
                    < (below as u128) * (c_vec as u128) + (c_call as u128) * (vec_w as u128),
                "cutoff - 1 must fail break-even when ceil > unroll * vec_w"
            );
        }

        let cutoff_hi_call = hybrid_cutoff_elems(c_scalar, c_vec, c_call * 2, unroll, vec_w);
        let cutoff_hi_unroll = hybrid_cutoff_elems(c_scalar, c_vec, c_call, unroll * 2, vec_w);
        assert!(cutoff_hi_call >= cutoff);
        assert!(cutoff_hi_unroll >= cutoff);
        if cutoff_hi_call != cutoff {
            saw_double_call_diff = true;
        }
        if cutoff_hi_unroll != cutoff {
            saw_double_unroll_diff = true;
        }
    }
    assert!(saw_double_call_diff, "doubling c_call must raise cutoff");
    assert!(saw_double_unroll_diff, "doubling unroll must raise cutoff");
}

#[test]
fn law3_emitted_loop_geometry_and_qdrant_cutoffs_end_to_end() {
    let src = r#"
pub fn dot_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

pub fn euclid_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        let d = a[i] - b[i];
        acc += d * d;
    }
    acc
}

pub fn dot_bytes_i32(a: &[u8], b: &[u8]) -> i32 {
    let n = a.len().min(b.len());
    let mut acc = 0i32;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32));
    }
    acc
}

pub fn euclid_bytes_i32(a: &[u8], b: &[u8]) -> i32 {
    let n = a.len().min(b.len());
    let mut acc = 0i32;
    for i in 0..n {
        let d = (a[i] as i32) - (b[i] as i32);
        acc = acc.wrapping_add(d * d);
    }
    acc
}

pub fn dot_bytes_f32(a: &[u8], b: &[u8]) -> f32 {
    let mut dot = 0i32;
    for (x, y) in a.iter().zip(b) {
        dot = dot.wrapping_add(i32::from(*x) * i32::from(*y));
    }
    dot as f32
}

pub fn cosine_bytes_f32(a: &[u8], b: &[u8]) -> f32 {
    let (mut dot, mut n1, mut n2) = (0i32, 0i32, 0i32);
    for (x, y) in a.iter().zip(b) {
        dot = dot.wrapping_add(i32::from(*x) * i32::from(*y));
        n1 = n1.wrapping_add(i32::from(*x) * i32::from(*x));
        n2 = n2.wrapping_add(i32::from(*y) * i32::from(*y));
    }
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }
    dot as f32 / (n1 as f32 * n2 as f32).sqrt()
}

pub fn xor_popcnt_u8(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut acc = 0usize;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}

pub fn xor_popcnt_u64(a: &[u64], b: &[u64]) -> usize {
    let n = a.len().min(b.len());
    let mut acc = 0usize;
    for i in 0..n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}

pub fn nibble_b64_scan(bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}
"#;
    let rmod = compile_crate_mir_release_like("w8_short_slice_probe", src);
    let find_id = |name: &str| {
        rmod.functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"))
    };

    for name in ["dot_similarity_f32", "euclid_similarity_f32"] {
        let f = prep_for_offload(&rmod, find_id(name));
        let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true)
            .unwrap_or_else(|| panic!("{name}: must classify with allow_fp_assoc=true"));
        let map = packed_base_reg_map(&f, ArchProfile::X86_64Avx2).expect("reg map");
        let lf = try_lower_twobuf_reduce_spec(&f, &map, ArchProfile::X86_64Avx2, &spec)
            .unwrap_or_else(|| panic!("{name}: try_lower_twobuf_reduce_spec failed"));
        assert_eq!(lf.emitted_unroll_geometry(&f), (8, 8));
        assert_eq!(lf.vec_unroll_elems(&f), 64);
        let cutoff = compute_hybrid_cutoff_elems(&f, &lf, false);
        assert_eq!(cutoff, 8, "{name} 1-ymm decoupled cutoff={cutoff}");
    }

    for name in ["dot_bytes_i32", "euclid_bytes_i32"] {
        let f = prep_for_offload(&rmod, find_id(name));
        let (b, _, a) = compile_and_classify_native_elf(&f).expect("compile u8 i32");
        assert_eq!(a.tier, OffloadTier::Avx2OffloadRecommended);
        assert_eq!(b.lowered.emitted_unroll_geometry(&f), (2, 16));
        assert_eq!(b.lowered.vec_unroll_elems(&f), 32);
        let cutoff = compute_hybrid_cutoff_elems(&f, &b.lowered, false);
        assert_eq!(cutoff, 32, "{name} cutoff={cutoff}");
    }

    let dot_f32_raw = prep_for_offload(&rmod, find_id("dot_bytes_f32"));
    let dot_factored = factor_post_epilogue(&dot_f32_raw).expect("factor dot_bytes_f32");
    let (dot_b, _, _) = compile_and_classify_native_elf(&dot_factored.f_int).expect("dot_f_int");
    assert_eq!(
        dot_b.lowered.emitted_unroll_geometry(&dot_factored.f_int),
        (2, 16)
    );
    let dot_epi_false = compute_hybrid_cutoff_elems(&dot_factored.f_int, &dot_b.lowered, false);
    let dot_epi_true = compute_hybrid_cutoff_elems(&dot_factored.f_int, &dot_b.lowered, true);
    let dot_vc = compute_0d_dispatch_cost(&dot_factored.f_int, false, true);
    assert_eq!(
        dot_epi_false, 32,
        "dot_epi_false={dot_epi_false}, vc={dot_vc:?}"
    );
    assert_eq!(
        dot_epi_true, 32,
        "dot_bytes_f32 single-ret SQ epilogue cutoff={dot_epi_true} must allow d=32 offload (vc={dot_vc:?})"
    );

    let cos_raw = prep_for_offload(&rmod, find_id("cosine_bytes_f32"));
    let cos_factored = factor_post_epilogue(&cos_raw).expect("factor cosine_bytes_f32");
    let (cos_b, _, _) = compile_and_classify_native_elf(&cos_factored.f_int).expect("cos_f_int");
    assert_eq!(
        cos_b.lowered.emitted_unroll_geometry(&cos_factored.f_int),
        (2, 16)
    );
    let cos_epi_false = compute_hybrid_cutoff_elems(&cos_factored.f_int, &cos_b.lowered, false);
    let cos_epi_true = compute_hybrid_cutoff_elems(&cos_factored.f_int, &cos_b.lowered, true);
    let cos_vc = compute_0d_dispatch_cost(&cos_factored.f_int, false, true);
    assert_eq!(cos_epi_false, 32, "cos_epi_false={cos_epi_false}");
    assert_eq!(
        cos_epi_true, 32,
        "cosine_bytes_f32 cutoff={cos_epi_true} must enter AVX2 at d=32 while keeping d<=24 scalar (vc={cos_vc:?})"
    );
    assert_eq!(dot_epi_true, 32);

    let xu8 = prep_for_offload(&rmod, find_id("xor_popcnt_u8"));
    let (xu8_b, _, _) = compile_and_classify_native_elf(&xu8).expect("xu8");
    assert_eq!(xu8_b.lowered.emitted_unroll_geometry(&xu8), (1, 32));
    assert_eq!(xu8_b.lowered.vec_unroll_elems(&xu8), 32);
    assert_eq!(compute_hybrid_cutoff_elems(&xu8, &xu8_b.lowered, false), 8);

    let xu64 = prep_for_offload(&rmod, find_id("xor_popcnt_u64"));
    let (xu64_b, _, _) = compile_and_classify_native_elf(&xu64).expect("xu64");
    assert_eq!(xu64_b.lowered.emitted_unroll_geometry(&xu64), (2, 4));
    assert_eq!(xu64_b.lowered.vec_unroll_elems(&xu64), 8);
    assert_eq!(
        compute_hybrid_cutoff_elems(&xu64, &xu64_b.lowered, false),
        8
    );

    let scan = prep_for_offload(&rmod, find_id("nibble_b64_scan"));
    let (scan_b, _, _) = compile_and_classify_native_elf(&scan).expect("scan");
    assert_eq!(scan_b.lowered.emitted_unroll_geometry(&scan), (1, 32));
    assert_eq!(scan_b.lowered.vec_unroll_elems(&scan), 32);
    assert_eq!(
        compute_hybrid_cutoff_elems(&scan, &scan_b.lowered, false),
        16,
        "high-c_scalar nibble_b64_scan must enforce 16B XMM floor cutoff == 16"
    );
    assert_eq!(
        compute_hybrid_cutoff_elems(&scan, &scan_b.lowered, true),
        16,
        "high-c_scalar nibble_b64_scan (epilogue=true) must enforce 16B XMM floor cutoff == 16"
    );
}

#[test]
fn law4_wave8_lane_a_file_caps_ascii_and_no_clamp() {
    let root = workspace::workspace_root();
    let dot_pat = [".", "clamp("].concat();
    let col_pat = ["::", "clamp("].concat();
    let lane_a_files = [
        "lean/ZeroPhiMasterSpec.lean",
        "src/asm/isle/patterns.rs",
        "src/asm/isle/monoid_avx2/ops/twobuf_reduce.rs",
        "src/asm/isle/monoid_avx2/ops/twobuf_reduce_aux.rs",
        "src/asm/isle/monoid_avx2/ops/packed_info.rs",
        "src/cli/offload_tier.rs",
        "tests/v0418_short_slice_tiering_laws.rs",
    ];
    for rel in lane_a_files {
        let p = root.join(rel);
        let len = fs::metadata(&p).expect("meta").len();
        assert!(len < 40_000, "{rel} exceeded 40,000 B ({len})");
        let txt = fs::read_to_string(&p).expect("read");
        assert!(txt.is_ascii(), "non-ASCII in {rel}");
        if rel.starts_with("src/") {
            assert!(!txt.contains(&dot_pat), "forbidden dot-clamp in {rel}");
            assert!(!txt.contains(&col_pat), "forbidden col-clamp in {rel}");
            assert!(
                !txt.contains("qdrant") && !txt.contains("qrcodegen"),
                "forbidden crate hardcoding in {rel}"
            );
        }
    }
}

#[test]
fn law5_bool_tv_rejects_non_canonical_al_0x02_negative_knockout() {
    let assert_bool_verdict = |src_u64: u64, tgt_u64: u64| {
        let mut smt = SmtBuilder::new();
        let eq = return_values_equal(&bv_u64(src_u64, 64), &bv_u64(tgt_u64, 64), ElemTy::Bool);
        smt.assert(&smt_not(&eq));
        smt.check_sat_with_timeout(5_000).expect("z3 check_sat")
    };

    assert_eq!(assert_bool_verdict(0, 0), TvVerdict::ProvenEquivalent);
    assert_eq!(assert_bool_verdict(1, 1), TvVerdict::ProvenEquivalent);
    assert!(
        matches!(
            assert_bool_verdict(0, 0x02),
            TvVerdict::Counterexample { .. }
        ),
        "ElemTy::Bool must reject al == 2 (extract(7, 1) != 0)"
    );
    assert!(
        matches!(
            assert_bool_verdict(1, 0x03),
            TvVerdict::Counterexample { .. }
        ),
        "ElemTy::Bool must reject al == 3 (extract(7, 1) != 0)"
    );
}

#[test]
fn law6_should_inject_inline_is_pub_ir_allows_and_body_len_counterfactuals() {
    let probe_src = r#"
pub fn pub_leaf(bytes: &[u8]) -> usize {
    for (i, &b) in bytes.iter().enumerate() {
        if b == b' ' {
            return i;
        }
    }
    bytes.len()
}
pub(crate) fn crate_leaf(bytes: &[u8]) -> usize {
    pub_leaf(bytes)
}
pub mod inner {
    pub(super) fn super_leaf(bytes: &[u8]) -> usize {
        super::pub_leaf(bytes)
    }
}
pub(in crate) fn in_leaf(bytes: &[u8]) -> usize {
    pub_leaf(bytes)
}
fn priv_leaf(bytes: &[u8]) -> usize {
    pub_leaf(bytes)
}
pub struct BoundaryItem {
    pub field: usize,
}
fn after_pub_struct(bytes: &[u8]) -> usize {
    pub_leaf(bytes)
}
pub fn two_buf_popcnt(a: &[u8], b: &[u8]) -> usize {
    let mut acc = 0usize;
    for i in 0..a.len().min(b.len()) {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as usize);
    }
    acc
}
pub fn one_buf_hreduce_sum(a: &[i32]) -> i32 {
    let mut acc = 0i32;
    for &x in a {
        acc = acc.wrapping_add(x);
    }
    acc
}
"#;
    let mut s = 0x243f_6a88_85a3_08d3u64;
    let nonce = splitmix64(&mut s);
    let root = std::env::temp_dir().join(format!(
        "zero_w8_inline_probe_{nonce:016x}_{}",
        std::process::id()
    ));
    fs::create_dir_all(&root).expect("mkdir");
    let lib_rs = root.join("lib.rs");
    fs::write(&lib_rs, probe_src).expect("write probe lib.rs");

    let tree = discover_crate_tree(&lib_rs).expect("discover_crate_tree");
    let _ = fs::remove_dir_all(&root);

    let find_df = |name: &str| {
        tree.fns
            .iter()
            .find(|f| f.fn_name == name)
            .unwrap_or_else(|| panic!("missing discovered fn {name}"))
    };
    let pub_df = find_df("pub_leaf");
    assert!(pub_df.is_pub, "bare pub must set is_pub");
    let b41 = format!("{{ {} }}", "a".repeat(37));
    let b256 = format!("{{ {} }}", "a".repeat(252));
    let b257 = format!("{{ {} }}", "a".repeat(253));
    for non_pub in [
        "crate_leaf",
        "super_leaf",
        "in_leaf",
        "priv_leaf",
        "after_pub_struct",
    ] {
        let df = find_df(non_pub);
        assert!(!df.is_pub, "{non_pub} must have is_pub=false");
        assert!(!should_inject_inline(df, probe_src, &b41, true));
    }

    assert!(should_inject_inline(pub_df, probe_src, &b41, true));
    assert!(should_inject_inline(pub_df, probe_src, &b256, true));
    assert!(!should_inject_inline(pub_df, probe_src, &b257, true));
    assert!(!should_inject_inline(pub_df, probe_src, &b41, false));

    let rmod = compile_crate_mir_release_like("w8_inline_probe", probe_src);
    let find_ir = |name: &str| {
        rmod.functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing MIR fn {name}"))
    };
    let leaf_ir = prep_for_offload(&rmod, find_ir("pub_leaf"));
    let (leaf_b, _, _) = compile_and_classify_native_elf(&leaf_ir).expect("compile pub_leaf");
    assert!(
        ir_allows_inline_wrap(&leaf_ir, &leaf_b.lowered),
        "1-buf byte scan must allow #[inline]"
    );

    let two_ir = prep_for_offload(&rmod, find_ir("two_buf_popcnt"));
    let (two_b, _, _) = compile_and_classify_native_elf(&two_ir).expect("compile two_buf_popcnt");
    assert!(
        !ir_allows_inline_wrap(&two_ir, &two_b.lowered),
        "2-buf kernel must NOT allow #[inline]"
    );
    assert!(!should_inject_inline(
        find_df("two_buf_popcnt"),
        probe_src,
        "{ 0 }",
        ir_allows_inline_wrap(&two_ir, &two_b.lowered)
    ));

    let sum_ir = prep_for_offload(&rmod, find_ir("one_buf_hreduce_sum"));
    let (sum_b, _, _) =
        compile_and_classify_native_elf(&sum_ir).expect("compile one_buf_hreduce_sum");
    assert!(
        !ir_allows_inline_wrap(&sum_ir, &sum_b.lowered),
        "1-buf SimdHReduceSum reduction must NOT allow #[inline]"
    );
}

#[test]
fn law7_private_inline_never_0d_dispatch_admissibility_counterfactual() {
    let probe_src = r#"
#[inline(never)]
pub fn pub_never_icmp(a: &[u8], b: &[u8]) -> bool {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return false;
        }
    }
    true
}

#[inline(never)]
fn priv_never_icmp(a: &[u8], b: &[u8]) -> bool {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return false;
        }
    }
    true
}
"#;
    let mut s = 0x517c_c1b7_2722_0a95u64;
    let nonce = splitmix64(&mut s);
    let root = std::env::temp_dir().join(format!(
        "zero_w8_dispatch_probe_{nonce:016x}_{}",
        std::process::id()
    ));
    fs::create_dir_all(&root).expect("mkdir");
    let lib_rs = root.join("lib.rs");
    fs::write(&lib_rs, probe_src).expect("write probe lib.rs");
    let tree = discover_crate_tree(&lib_rs).expect("discover_crate_tree");
    let _ = fs::remove_dir_all(&root);

    let find_df = |name: &str| {
        tree.fns
            .iter()
            .find(|f| f.fn_name == name)
            .unwrap_or_else(|| panic!("missing discovered fn {name}"))
    };
    let pub_df = find_df("pub_never_icmp");
    let priv_df = find_df("priv_never_icmp");
    assert!(pub_df.is_pub && pub_df.has_inline_never_attr);
    assert!(!priv_df.is_pub && priv_df.has_inline_never_attr);

    let rmod = compile_crate_mir_release_like("w8_dispatch_probe", probe_src);
    let find_ir = |name: &str| {
        rmod.functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing MIR fn {name}"))
    };
    let pub_ir = prep_for_offload(&rmod, find_ir("pub_never_icmp"));
    let priv_ir = prep_for_offload(&rmod, find_ir("priv_never_icmp"));
    let (pub_b, _, _) = compile_and_classify_native_elf(&pub_ir).expect("compile pub_never_icmp");
    let (priv_b, _, _) =
        compile_and_classify_native_elf(&priv_ir).expect("compile priv_never_icmp");

    let pub_ok = is_fn_0d_dispatch_admissible(pub_df, &pub_ir, &pub_b.lowered);
    let priv_ok = is_fn_0d_dispatch_admissible(priv_df, &priv_ir, &priv_b.lowered);
    assert_ne!(
        pub_ok, priv_ok,
        "counterfactual pub vs private #[inline(never)]"
    );
    assert!(
        pub_ok,
        "pub #[inline(never)] must remain 0D dispatch admissible"
    );
    assert!(
        !priv_ok,
        "private #[inline(never)] must be rejected by 0D dispatch gate"
    );
}

#[test]
fn law8_emit_hybrid_body_black_box_cutoff_mask_counterfactual() {
    let spec = BridgeFnSpec {
        fn_name: "xor_popcnt_u8".to_owned(),
        symbol_name: "__zw_xor_popcnt_u8".to_owned(),
        extern_decl: "fn __zw_xor_popcnt_u8(a: *const u8, la: u64, b: *const u8, lb: u64) -> u64;"
            .to_owned(),
        call_args: "v1.as_ptr(), v1.len() as u64, v2.as_ptr(), v2.len() as u64".to_owned(),
        ret_expr: "__zw_xor_popcnt_u8(v1.as_ptr(), v1.len() as u64, v2.as_ptr(), v2.len() as u64)"
            .to_owned(),
        rust_ret_ty: "u32".to_owned(),
        bridge_params: "v1: &[u8], v2: &[u8]".to_owned(),
        bridge_param_names: vec!["v1".to_owned(), "v2".to_owned()],
        hybrid_call_args: "v1, v2".to_owned(),
        hybrid_guard: Some(("v1.len().min(v2.len())".to_owned(), 32)),
        bound_ret_by_guard_len: false,
        has_post_epilogue: false,
        pair_struct: None,
        inline_binds: Vec::new(),
    };
    let masked = emit_hybrid_body(Some("__zw_b"), 0, &spec, "{ 0 }", true).unwrap();
    let unmasked = emit_hybrid_body(Some("__zw_b"), 0, &spec, "{ 0 }", false).unwrap();
    assert_ne!(masked, unmasked);
    assert!(masked.contains("(v1.len() >= 32) & (v2.len() >= 32)"));
    assert!(unmasked.contains("v1.len().min(v2.len()) >= 32"));

    let ir_src = r#"
pub fn xor_popcnt_u8(a: &[u8], b: &[u8]) -> u32 {
    let n = a.len().min(b.len());
    let mut acc = 0u32;
    for i in 0..n { acc = acc.wrapping_add((a[i] ^ b[i]).count_ones()); }
    acc
}
pub fn xor_popcnt_u64(a: &[u64], b: &[u64]) -> u32 {
    let n = a.len().min(b.len());
    let mut acc = 0u32;
    for i in 0..n { acc = acc.wrapping_add((a[i] ^ b[i]).count_ones()); }
    acc
}
pub fn dot_bytes(a: &[u8], b: &[u8]) -> i32 {
    let mut acc = 0i32;
    for (x, y) in a.iter().zip(b) { acc = acc.wrapping_add((*x as i32) * (*y as i32)); }
    acc
}
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n { acc += a[i] * b[i]; }
    acc
}
"#;
    let rmod = compile_crate_mir_release_like("w83_mask_cutoff_probe", ir_src);
    let find_ir = |name: &str| {
        let idx = rmod
            .functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing MIR fn {name}"));
        prep_for_offload(&rmod, idx)
    };
    let u8_ir = find_ir("xor_popcnt_u8");
    let u64_ir = find_ir("xor_popcnt_u64");
    let db_ir = find_ir("dot_bytes");
    let df_ir = find_ir("dot_f32");
    let (u8_b, _, _) = compile_and_classify_native_elf(&u8_ir).expect("xu8");
    let (u64_b, _, _) = compile_and_classify_native_elf(&u64_ir).expect("xu64");
    let (db_b, _, _) = compile_and_classify_native_elf(&db_ir).expect("dot_bytes");
    let df_spec = classify_twobuf_reduce_with_fp_flag(&df_ir, None, true).expect("dot_f32 spec");
    let df_map = packed_base_reg_map(&df_ir, ArchProfile::X86_64Avx2).expect("dot_f32 map");
    let df_lf = try_lower_twobuf_reduce_spec(&df_ir, &df_map, ArchProfile::X86_64Avx2, &df_spec)
        .expect("dot_f32 lf");

    let m_u8 = ir_is_byte_hw_popcnt(&u8_ir, &u8_b.lowered);
    let m_u64 = ir_is_byte_hw_popcnt(&u64_ir, &u64_b.lowered);
    let m_db = ir_is_byte_hw_popcnt(&db_ir, &db_b.lowered);
    let m_df = ir_is_byte_hw_popcnt(&df_ir, &df_lf);
    assert!(m_u8, "byte hw popcnt 2-slice must enable mask_cutoff");
    assert!(!m_u64, "u64 hw popcnt must keep .min() cutoff");
    assert!(!m_db, "non-popcnt u8 2-slice must keep .min() cutoff");
    assert!(!m_df, "f32 2-slice must keep .min() cutoff");
    assert!(
        emit_hybrid_body(Some("__zw_b"), 0, &spec, "{ 0 }", m_u8)
            .unwrap()
            .contains("(v1.len() >= 32) & (v2.len() >= 32)")
    );
    assert!(
        emit_hybrid_body(Some("__zw_b"), 0, &spec, "{ 0 }", m_db)
            .unwrap()
            .contains("v1.len().min(v2.len()) >= 32")
    );
}

#[test]
fn law9_should_inject_inline_file_static_cgu_visibility_counterfactual() {
    let probe_src = r#"
static CHARSET: &str = "0123456789ABCDEF";
static mut MUT_FLAG: u8 = 0;

pub fn uses_static(s: &[u8]) -> bool {
    s.iter().all(|b| CHARSET.as_bytes().contains(b))
}

pub fn pure_leaf<'a>(s: &'static [u8]) -> bool {
    s.iter().all(|&b| b >= b'0' && b <= b'9')
}

pub fn uses_mut_static(s: &[u8]) -> bool {
    let _ = unsafe { MUT_FLAG };
    s.iter().all(|&b| b == 0)
}
"#;
    let mut s = 0x1337_cafe_babe_d00du64;
    let nonce = splitmix64(&mut s);
    let root = std::env::temp_dir().join(format!(
        "zero_w83_static_probe_{nonce:016x}_{}",
        std::process::id()
    ));
    fs::create_dir_all(&root).expect("mkdir");
    let lib_rs = root.join("lib.rs");
    fs::write(&lib_rs, probe_src).expect("write probe lib.rs");
    let tree = discover_crate_tree(&lib_rs).expect("discover_crate_tree");
    let _ = fs::remove_dir_all(&root);

    let find_df = |name: &str| {
        tree.fns
            .iter()
            .find(|f| f.fn_name == name)
            .unwrap_or_else(|| panic!("missing discovered fn {name}"))
    };
    let df_static = find_df("uses_static");
    let df_pure = find_df("pure_leaf");
    let df_mut = find_df("uses_mut_static");
    let body_static = &probe_src[df_static.body_start..df_static.body_end];
    let body_pure = &probe_src[df_pure.body_start..df_pure.body_end];
    let body_mut = &probe_src[df_mut.body_start..df_mut.body_end];

    let ok_static = should_inject_inline(df_static, probe_src, body_static, true);
    let ok_pure = should_inject_inline(df_pure, probe_src, body_pure, true);
    let ok_mut = should_inject_inline(df_mut, probe_src, body_mut, true);
    assert_ne!(ok_static, ok_pure);
    assert!(!ok_static, "file static ref must forbid #[inline]");
    assert!(!ok_mut, "file static mut ref must forbid #[inline]");
    assert!(ok_pure, "'static lifetime alone must allow #[inline]");
}

#[test]
fn law10_private_non_inline_two_reg_zero_ret_pair_0d_dispatch_counterfactual() {
    let probe_src = r#"
pub fn pub_opt_scan(a: &[u8]) -> Option<usize> {
    for (i, &b) in a.iter().enumerate() {
        if b != b' ' {
            return Some(i);
        }
    }
    None
}

fn priv_opt_scan(a: &[u8]) -> Option<usize> {
    for (i, &b) in a.iter().enumerate() {
        if b != b' ' {
            return Some(i);
        }
    }
    None
}

pub(crate) fn pub_crate_opt_scan(a: &[u8]) -> Option<usize> {
    for (i, &b) in a.iter().enumerate() {
        if b != b' ' {
            return Some(i);
        }
    }
    None
}
"#;
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let nonce = splitmix64(&mut s);
    let root = std::env::temp_dir().join(format!(
        "zero_w83_retpair_probe_{nonce:016x}_{}",
        std::process::id()
    ));
    fs::create_dir_all(&root).expect("mkdir");
    let lib_rs = root.join("lib.rs");
    fs::write(&lib_rs, probe_src).expect("write probe lib.rs");
    let tree = discover_crate_tree(&lib_rs).expect("discover_crate_tree");
    let _ = fs::remove_dir_all(&root);

    let find_df = |name: &str| {
        tree.fns
            .iter()
            .find(|f| f.fn_name == name)
            .unwrap_or_else(|| panic!("missing discovered fn {name}"))
    };
    let pub_df = find_df("pub_opt_scan");
    let priv_df = find_df("priv_opt_scan");
    let pc_df = find_df("pub_crate_opt_scan");
    assert!(pub_df.is_pub && pub_df.has_any_pub);
    assert!(!priv_df.is_pub && !priv_df.has_any_pub);
    assert!(!pc_df.is_pub && pc_df.has_any_pub);

    let rmod = compile_crate_mir_release_like("w83_retpair_probe", probe_src);
    let find_ir = |name: &str| {
        rmod.functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing MIR fn {name}"))
    };
    let pub_ir = prep_for_offload(&rmod, find_ir("pub_opt_scan"));
    let priv_ir = prep_for_offload(&rmod, find_ir("priv_opt_scan"));
    let pc_ir = prep_for_offload(&rmod, find_ir("pub_crate_opt_scan"));
    let (pub_b, _, _) = compile_and_classify_native_elf(&pub_ir).expect("compile pub_opt_scan");
    let (priv_b, _, _) = compile_and_classify_native_elf(&priv_ir).expect("compile priv_opt_scan");
    let (pc_b, _, _) = compile_and_classify_native_elf(&pc_ir).expect("compile pub_crate_opt_scan");

    let pub_ok = is_fn_0d_dispatch_admissible(pub_df, &pub_ir, &pub_b.lowered);
    let priv_ok = is_fn_0d_dispatch_admissible(priv_df, &priv_ir, &priv_b.lowered);
    let pc_ok = is_fn_0d_dispatch_admissible(pc_df, &pc_ir, &pc_b.lowered);
    assert_ne!(pub_ok, priv_ok);
    assert_ne!(pc_ok, priv_ok);
    assert!(
        pub_ok,
        "pub 2-ret helper must remain 0D dispatch admissible"
    );
    assert!(
        pc_ok,
        "pub(crate) 2-ret helper must remain 0D dispatch admissible"
    );
    assert!(
        !priv_ok,
        "strictly private non-#[inline] 2-ret helper must be rejected"
    );
    assert!(
        !should_inject_inline(pc_df, probe_src, "{ None }", true),
        "pub(crate) must NOT receive cross-crate #[inline] injection"
    );
}
