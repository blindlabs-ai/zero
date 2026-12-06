//! Wave `v0.5.0` Lane P_3 OOS SIMD loop-capture laws:
//! - Law 1: `core::cmp::min` two-slice XOR (`dryoc::utils::xor_buf` pattern)
//!   lowers to canonical counted `Op::Theta` (both `kernel_fe` and `mir_bridge`),
//!   passes unmodified `zero::tcb::verify_all`, and wins an AVX2 SIMD selector.
//! - Law 2: `for b in slice.iter_mut()` and `x.iter().zip(y.iter_mut())` lower
//!   to canonical counted `Op::Theta` with elided inner guards, pass `verify_all`,
//!   and win an AVX2 SIMD selector.
//! - Law 3: `slice.iter().fold(...)` and `slice.iter().sum::<u64>()` lower to
//!   canonical counted `Op::Theta` reductions, pass `verify_all`, and win an AVX2
//!   SIMD selector.
//! - Law 4 (Counterfactuals): unequal-length `zip(len=10, len=4)` executes strictly
//!   `4` iterations with zero OOB (`assert_ne!` against untouched tail), and a loop
//!   containing a genuine impure `HostEffect` is NOT falsely classified as pure SIMD.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

#[path = "common/exec.rs"]
mod exec;

use zero::asm::target::TargetCpu;
use zero::asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::cli::closed_loop::compile_module_scc_closed_loop;
use zero::fe::{
    compile_source_via_rustc_mir_permissive, normalize_counted_loops, parse_rust_fn_permissive,
};
use zero::ir::{
    ArchProfile, ElemTy, Function, LoopSelectorId, Op, ProofTier, RvsdgModule, ZeroStubOracle,
};
use zero::opt::prove_and_optimize;
use zero::tcb::verify_all;

fn find_fn<'a>(m: &'a RvsdgModule, name: &str) -> &'a Function {
    m.functions
        .iter()
        .find(|f| f.name == name || f.name.ends_with(&format!("::{name}")))
        .unwrap_or_else(|| panic!("missing function {name}"))
}

fn verify_and_select(func: &Function) -> BTreeMap<LoopSelectorId, usize> {
    let mut f = func.clone();
    normalize_counted_loops(&mut f);
    f.validate().expect("valid normalized IR");
    assert!(
        f.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. })),
        "expected canonical Op::Theta in {}",
        f.name
    );

    let m = RvsdgModule::single(f.clone());
    let rep =
        compile_module_scc_closed_loop(&m, None, TargetCpu::Zen2).expect("closed-loop SCC compile");
    let receipt = &rep.receipts[0];
    assert!(
        receipt.tcb_ok,
        "expected TCB-verified receipt for {}",
        f.name
    );

    let opt = prove_and_optimize(&f, ArchProfile::X86_64Avx2).expect("opt");
    let of = &opt.optimized.func;
    let low = select_function(
        of,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("asm select");
    let comp = compile_x86_64_object(&low).expect("compile_x86_64_object");
    let proof = verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(of.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &comp.witness,
    )
    .expect("unmodified crate::tcb::verify_all");
    assert_eq!(proof.trust_boundary.host_effect_count, 0);

    rep.selector_win_counts
}

#[test]
fn law1_core_cmp_min_xor_buf_captures_and_selects_simd() {
    let u8_src = r#"
pub fn xor_buf(out: &mut [u8], in_: &[u8]) {
    let len = core::cmp::min(out.len(), in_.len());
    for i in 0..len {
        out[i] ^= in_[i];
    }
}
"#;
    let u64_src = r#"
pub fn xor_buf_u64(out: &mut [u64], in_: &[u64]) {
    let len = core::cmp::min(out.len(), in_.len());
    for i in 0..len {
        out[i] ^= in_[i];
    }
}
"#;
    let kf_u8 = parse_rust_fn_permissive(u8_src).expect("kernel_fe xor_buf");
    let kf_u8_wins = verify_and_select(&kf_u8);
    assert!(
        !kf_u8_wins.is_empty(),
        "expected AVX2 wins for kernel_fe xor_buf, got {kf_u8_wins:?}"
    );
    let mir_u8 =
        compile_source_via_rustc_mir_permissive("v050_xor_buf_u8", u8_src).expect("mir xor_buf");
    let mir_u8_wins = verify_and_select(find_fn(&mir_u8, "xor_buf"));
    assert!(
        !mir_u8_wins.is_empty(),
        "expected AVX2 wins for mir xor_buf, got {mir_u8_wins:?}"
    );

    let kf_u64 = parse_rust_fn_permissive(u64_src).expect("kernel_fe xor_buf_u64");
    let kf_u64_wins = verify_and_select(&kf_u64);
    assert!(
        !kf_u64_wins.is_empty(),
        "expected AVX2 wins for kernel_fe xor_buf_u64, got {kf_u64_wins:?}"
    );
    let mir_u64 = compile_source_via_rustc_mir_permissive("v050_xor_buf_u64", u64_src)
        .expect("mir xor_buf_u64");
    let mir_u64_wins = verify_and_select(find_fn(&mir_u64, "xor_buf_u64"));
    assert!(
        !mir_u64_wins.is_empty(),
        "expected AVX2 wins for mir xor_buf_u64, got {mir_u64_wins:?}"
    );

    // Verify Op::Min appears as the loop bound in normalized IR for two-slice xor_buf.
    let mut norm_kf = kf_u8.clone();
    normalize_counted_loops(&mut norm_kf);
    assert!(
        norm_kf.nodes.iter().any(|n| matches!(n.op, Op::Min(..))),
        "expected canonical Op::Min bound in normalized xor_buf"
    );
    let mut norm_mir = find_fn(&mir_u8, "xor_buf").clone();
    normalize_counted_loops(&mut norm_mir);
    assert!(
        norm_mir.nodes.iter().any(|n| matches!(n.op, Op::Min(..))),
        "expected canonical Op::Min bound in normalized MIR xor_buf"
    );
}

#[test]
fn law2_iter_mut_and_zip_iter_mut_capture_and_select_simd() {
    let u8_in_place = r#"
pub fn xor_in_place(bytes: &mut [u8]) {
    for b in bytes.iter_mut() {
        *b ^= 0x5a;
    }
}
"#;
    let u8_zip = r#"
pub fn zip_xor(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= *s;
    }
}
"#;
    let u64_in_place = r#"
pub fn xor_in_place_u64(words: &mut [u64]) {
    for w in words.iter_mut() {
        *w ^= 0x5a5a_5a5a;
    }
}
"#;
    let u64_zip = r#"
pub fn zip_xor_u64(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= *s;
    }
}
"#;
    let w1 = verify_and_select(&parse_rust_fn_permissive(u8_in_place).expect("kernel_fe u8"));
    assert!(
        !w1.is_empty(),
        "expected AVX2 wins for u8_in_place, got {w1:?}"
    );
    let w2 = verify_and_select(&parse_rust_fn_permissive(u8_zip).expect("kernel_fe u8 zip"));
    assert!(!w2.is_empty(), "expected AVX2 wins for u8_zip, got {w2:?}");

    let k_mut = parse_rust_fn_permissive(u64_in_place).expect("kernel_fe xor_in_place_u64");
    let w3 = verify_and_select(&k_mut);
    assert!(
        !w3.is_empty(),
        "expected AVX2 wins for u64_in_place, got {w3:?}"
    );

    let k_zip = parse_rust_fn_permissive(u64_zip).expect("kernel_fe zip_xor_u64");
    let w4 = verify_and_select(&k_zip);
    assert!(!w4.is_empty(), "expected AVX2 wins for u64_zip, got {w4:?}");

    let mir_u8 = compile_source_via_rustc_mir_permissive(
        "v050_iter_mut_zip_u8",
        &format!("{u8_in_place}\n{u8_zip}"),
    )
    .expect("mir u8 iter_mut");
    let w5 = verify_and_select(find_fn(&mir_u8, "xor_in_place"));
    assert!(
        !w5.is_empty(),
        "expected AVX2 wins for mir xor_in_place, got {w5:?}"
    );
    let w6 = verify_and_select(find_fn(&mir_u8, "zip_xor"));
    assert!(
        !w6.is_empty(),
        "expected AVX2 wins for mir zip_xor, got {w6:?}"
    );

    let mir_u64 = compile_source_via_rustc_mir_permissive(
        "v050_iter_mut_zip_u64",
        &format!("{u64_in_place}\n{u64_zip}"),
    )
    .expect("mir u64 iter_mut");
    let w7 = verify_and_select(find_fn(&mir_u64, "xor_in_place_u64"));
    assert!(
        !w7.is_empty(),
        "expected AVX2 wins for mir xor_in_place_u64, got {w7:?}"
    );
    let w8 = verify_and_select(find_fn(&mir_u64, "zip_xor_u64"));
    assert!(
        !w8.is_empty(),
        "expected AVX2 wins for mir zip_xor_u64, got {w8:?}"
    );
}

#[test]
fn law3_iter_fold_and_sum_capture_and_select_simd() {
    let sum_src = r#"
pub fn sum_bytes(xs: &[u64]) -> u64 {
    xs.iter().copied().sum::<u64>()
}
"#;
    let fold_src = r#"
pub fn fold_xor_u8(xs: &[u8]) -> u8 {
    xs.iter().fold(0u8, |acc, &x| acc ^ x)
}
"#;
    let k_sum = parse_rust_fn_permissive(sum_src).expect("kernel_fe sum_bytes");
    let k_sum_wins = verify_and_select(&k_sum);
    assert!(
        !k_sum_wins.is_empty(),
        "expected AVX2 selector wins for kernel_fe sum_bytes, got {k_sum_wins:?}"
    );

    let k_fold = parse_rust_fn_permissive(fold_src).expect("kernel_fe fold_xor_u8");
    let k_fold_wins = verify_and_select(&k_fold);
    assert!(
        !k_fold_wins.is_empty(),
        "expected AVX2 selector wins for kernel_fe fold_xor_u8, got {k_fold_wins:?}"
    );
}

#[test]
fn law4_counterfactual_unequal_zip_and_impure_host_effect_rejection() {
    let zip_src = r#"
pub fn zip_xor_count(dst: &mut [u8], src: &[u8]) -> u64 {
    let mut count: u64 = 0;
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= *s;
        count += 1;
    }
    count
}
"#;
    for func in [
        parse_rust_fn_permissive(zip_src).expect("kernel_fe zip_xor_count"),
        find_fn(
            &compile_source_via_rustc_mir_permissive("v050_zip_cf", zip_src)
                .expect("mir zip_xor_count"),
            "zip_xor_count",
        )
        .clone(),
    ] {
        let mut f = func;
        normalize_counted_loops(&mut f);
        let orig_dst = vec![10i64, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        let dst = orig_dst.clone();
        let src = vec![1i64, 2, 3, 4];
        let mut oracle = ZeroStubOracle;
        let out = f
            .eval_with_host(&[], &mut [dst.clone(), src.clone()], &mut oracle)
            .expect("eval unequal zip");
        // Verify exact iteration count = min(10, 4) = 4 and zero OOB mutation!
        // Note: eval_with_host takes `&mut [Vec<i64>]` and mutates `bufs` in place:
        let mut bufs = vec![dst, src];
        let out2 = f
            .eval_with_host(&[], &mut bufs, &mut oracle)
            .expect("eval unequal zip in-place");
        assert_eq!(out, out2);
        assert_eq!(out2, vec![4]);
        for i in 0..4 {
            assert_eq!(bufs[0][i], orig_dst[i] ^ bufs[1][i]);
            assert_ne!(bufs[0][i], orig_dst[i]);
        }
        assert_eq!(&bufs[0][4..], &orig_dst[4..]);
    }

    // Counterfactual 2: genuine impure HostEffect inside loop body must NOT be
    // falsely marked pure SIMD (`selector_win_counts` empty and Regime1Pure rejects).
    let impure_src = r#"
#[inline(never)]
fn external_sink(x: u8) -> u8 {
    x.wrapping_add(1)
}

pub fn impure_zip(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d ^= external_sink(*s);
    }
}
"#;
    let mut impure_kf = parse_rust_fn_permissive(impure_src).expect("kernel_fe impure_zip");
    normalize_counted_loops(&mut impure_kf);
    assert!(
        impure_kf
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "expected HostEffect in impure_zip"
    );
    let impure_mod = RvsdgModule::single(impure_kf.clone());
    if let Ok(rep) = compile_module_scc_closed_loop(&impure_mod, None, TargetCpu::Zen2) {
        assert!(
            rep.selector_win_counts.is_empty(),
            "impure HostEffect loop must NOT win pure SIMD selectors, got {:?}",
            rep.selector_win_counts
        );
    }
    if let Ok(opt) = prove_and_optimize(&impure_kf, ArchProfile::X86_64Avx2)
        && let Ok(low) = select_function(
            &opt.optimized.func,
            Some(&opt.post_fixpoint.witness),
            Some(&opt.reg_map),
            ArchProfile::X86_64Avx2,
        )
        && let Ok(comp) = compile_x86_64_object(&low)
        && let Ok(proof) = verify_all(
            &RvsdgModule::single(impure_kf.clone()),
            &RvsdgModule::single(opt.optimized.func.clone()),
            &opt.pre_fixpoint.witness,
            &opt.trace,
            &comp.witness,
        )
    {
        assert_ne!(proof.trust_boundary.proof_tier, ProofTier::BitExactQFBV);
        assert!(proof.trust_boundary.host_effect_count > 0);
    }
    let _ = ElemTy::U8;
}

#[test]
fn law5_live_et_exec_parity_void_xor_buf_zero_nonzero_and_unequal_lengths() {
    let u8_src = r#"
pub fn xor_buf(out: &mut [u8], in_: &[u8]) {
    let len = core::cmp::min(out.len(), in_.len());
    for i in 0..len {
        out[i] ^= in_[i];
    }
}
"#;
    let kf_u8 = parse_rust_fn_permissive(u8_src).expect("kernel_fe xor_buf");
    let mir_u8_mod =
        compile_source_via_rustc_mir_permissive("v050_live_xor_buf", u8_src).expect("mir xor_buf");
    let mir_u8 = find_fn(&mir_u8_mod, "xor_buf").clone();

    for raw in [kf_u8, mir_u8] {
        let mut f = raw;
        normalize_counted_loops(&mut f);
        let opt = prove_and_optimize(&f, ArchProfile::X86_64Avx2).expect("opt xor_buf");
        let lf = select_function(
            &opt.optimized.func,
            Some(&opt.post_fixpoint.witness),
            Some(&opt.reg_map),
            ArchProfile::X86_64Avx2,
        )
        .expect("select xor_buf");

        let check_case = |tag: &str, out_init: &[u8], in_bytes: &[u8]| -> Vec<u8> {
            let mut host_bufs = vec![
                out_init.iter().map(|&b| i64::from(b)).collect::<Vec<_>>(),
                in_bytes.iter().map(|&b| i64::from(b)).collect::<Vec<_>>(),
            ];
            let mut oracle = ZeroStubOracle;
            let ret = f
                .eval_with_host(&[], &mut host_bufs, &mut oracle)
                .expect("eval_with_host xor_buf");
            assert!(ret.is_empty(), "void xor_buf must return empty");

            let spec = ExecSpec {
                buf_inputs: vec![out_init.to_vec(), in_bytes.to_vec()],
                primary_out_buf: Some(0),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&lf, &spec).expect("compile_x86_64_exec xor_buf");
            let live_out = exec::run_live_elf_exec(tag, &exe.elf_bytes);
            let eval_out: Vec<u8> = host_bufs[0].iter().map(|&v| v as u8).collect();
            assert_eq!(live_out, eval_out, "{tag}: ET_EXEC != eval_with_host");
            live_out
        };

        let out_zero = check_case("xor_buf_zero", &[0xA5; 10], &[0x00; 10]);
        let out_nonzero = check_case(
            "xor_buf_nonzero",
            &[0xA5; 10],
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        );
        assert_ne!(out_zero, out_nonzero);

        let unequal_init = [10u8, 11, 12, 13, 14, 15, 16, 17, 18, 19];
        let unequal_in = [1u8, 2, 3, 4];
        let unequal_out = check_case("xor_buf_unequal_10_4", &unequal_init, &unequal_in);
        for i in 0..4 {
            assert_eq!(unequal_out[i], unequal_init[i] ^ unequal_in[i]);
        }
        assert_eq!(&unequal_out[4..], &unequal_init[4..]);
    }
}

#[test]
fn law6_soma_equal_zip_captures_and_selects_simd() {
    let equal_src = r#"
pub fn equal_slices(left: &[u8], right: &[u8]) -> bool {
    let mut difference = 0_u8;
    for (own, other) in left.iter().zip(right.iter()) {
        difference |= *own ^ *other;
    }
    difference == 0
}
"#;
    let kf = parse_rust_fn_permissive(equal_src).expect("kernel_fe equal_slices");
    let kf_wins = verify_and_select(&kf);
    assert!(
        !kf_wins.is_empty(),
        "expected AVX2 wins for kernel_fe equal_slices, got {kf_wins:?}"
    );
    let mir_mod = compile_source_via_rustc_mir_permissive("v050_soma_equal", equal_src)
        .expect("mir equal_slices");
    let mir_fn = find_fn(&mir_mod, "equal_slices");
    let mir_wins = verify_and_select(mir_fn);
    assert!(
        !mir_wins.is_empty(),
        "expected AVX2 wins for mir equal_slices, got {mir_wins:?}"
    );
}

#[test]
fn law7_nested_for_slices_and_chunks_no_idx_collision() {
    let nested_slices_src = r#"
pub fn nested_slice_dot(a: &[u8], b: &[u8]) -> u64 {
    let mut acc = 0_u64;
    for &x in a.iter() {
        for &y in b.iter() {
            acc = acc.wrapping_add(u64::from(x ^ y));
        }
    }
    acc
}
"#;
    let kf_slices = parse_rust_fn_permissive(nested_slices_src).expect("nested_slice_dot");
    let mut oracle = ZeroStubOracle;
    let mut host_bufs = vec![vec![1, 2, 3], vec![4, 5]];
    let out = kf_slices
        .eval_with_host(&[], &mut host_bufs, &mut oracle)
        .expect("eval nested_slice_dot");
    assert_eq!(out, vec![35]);

    let nested_chunks_src = r#"
pub fn nested_chunks_sum(a: &[u8], b: &[u8]) -> u64 {
    let mut acc = 0_u64;
    for c in a.chunks_exact(2) {
        for c in b.chunks_exact(2) {
            acc = acc.wrapping_add(u64::from(c[0]));
        }
        acc = acc.wrapping_add(u64::from(c[0]));
    }
    acc
}
"#;
    let kf_chunks = parse_rust_fn_permissive(nested_chunks_src).expect("nested_chunks_sum");
    kf_chunks.validate().expect("validate nested_chunks_sum");
    assert!(
        kf_chunks
            .bufs
            .iter()
            .filter(|b| b.name.starts_with("chunk_") && b.static_len == Some(2))
            .count()
            >= 2
    );
}
