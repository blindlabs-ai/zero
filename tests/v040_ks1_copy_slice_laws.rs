//! Wave `v0.4.0` KS1-B `copy_from_slice` single-IV vs lockstep dual-IV TCB
//! soundness, SplitMix64 `ET_EXEC == eval_with_host` parity, and mismatch knockouts.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::{run_live_elf_exec, run_live_elf_output};
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive};
use zero::ir::{
    ArchProfile, DangerSignal, Function, HostOracle, Op, RegionKind, RvsdgModule, ZeroStubOracle,
};
use zero::opt::{
    GUARDED_BAILOUT_HOST_TAG, VerificationRegime, prove_and_optimize, synthesize_guarded_bailout,
};
use zero::tcb::verify_all;

#[derive(Default)]
struct BailTracker {
    bail_calls: usize,
}

impl HostOracle for BailTracker {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        if op_tag == GUARDED_BAILOUT_HOST_TAG {
            self.bail_calls += 1;
            return 0xBA11_0001;
        }
        0
    }
}

fn parse_and_norm(tag: &str, src: &str) -> Function {
    let mut f = parse_rust_fn_permissive(src).unwrap_or_else(|e| panic!("{tag} parse: {e}"));
    normalize_counted_loops(&mut f);
    f.validate()
        .unwrap_or_else(|e| panic!("{tag} validate: {e}"));
    f
}

fn theta_iv_counts(f: &Function) -> Vec<(usize, usize)> {
    f.regions
        .iter()
        .filter(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
        .map(|r| {
            let adds = r
                .nodes
                .iter()
                .filter(|&&n| matches!(f.nodes[n].op, Op::Add(_, _)))
                .count();
            (r.arguments.len().saturating_sub(1), adds)
        })
        .collect()
}

fn fill_prng(seed: &mut u64, len: usize) -> Vec<u8> {
    (0..len).map(|_| (splitmix64(seed) & 0xff) as u8).collect()
}

fn verify_and_run_u8(tag: &str, f: &Function, scalar_args: &[i64], bufs: &[Vec<u8>]) -> Vec<u8> {
    let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));

    let mut host_bufs: Vec<Vec<i64>> = bufs
        .iter()
        .map(|b| b.iter().map(|&x| i64::from(x)).collect())
        .collect();
    let mut oracle = ZeroStubOracle;
    f.eval_with_host(scalar_args, &mut host_bufs, &mut oracle)
        .unwrap_or_else(|e| panic!("{tag} eval_with_host: {e:?}"));
    let eval_bytes: Vec<u8> = host_bufs[0].iter().map(|&v| v as u8).collect();

    let exe = compile_x86_64_exec(
        &lf,
        &ExecSpec {
            buf_inputs: bufs.to_vec(),
            scalar_args: scalar_args.to_vec(),
            primary_out_buf: Some(0),
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag} exec: {e:?}"));
    let live = run_live_elf_exec(tag, &exe.elf_bytes);
    assert_eq!(live, eval_bytes, "{tag}: ET_EXEC != eval_with_host");
    live
}

fn guard_after_oob(tag: &str, f: &Function) -> Function {
    let raw = prove_and_optimize(f, ArchProfile::X86_64Avx2);
    assert!(
        matches!(raw, Err(DangerSignal::FaultOob { .. })),
        "{tag}: unguarded SafetyAssert MUST fail closed, got {raw:?}"
    );
    let rep = synthesize_guarded_bailout(f);
    assert_eq!(rep.regime, VerificationRegime::GuardedSafeBailout, "{tag}");
    rep.guarded_fn.expect("guarded_fn")
}

#[test]
fn law1_zero_offset_single_iv_elides_add_and_preserves_parity() {
    let static_src = r#"
pub fn copy_full_arr(dst: &mut [u8; 32], src: &[u8; 32]) {
    dst.copy_from_slice(src);
}
"#;
    let dyn_src = r#"
pub fn copy_full_slice(dst: &mut [u8], src: &[u8]) {
    dst.copy_from_slice(src);
}
"#;
    let f_static = parse_and_norm("copy_full_arr", static_src);
    assert_eq!(theta_iv_counts(&f_static), vec![(1, 1)]);
    let f_dyn = parse_and_norm("copy_full_slice", dyn_src);
    assert_eq!(theta_iv_counts(&f_dyn), vec![(1, 1)]);

    let mut seed = 0x1020_3040_5060_7080u64;
    let src32 = fill_prng(&mut seed, 32);
    let dst32 = fill_prng(&mut seed, 32);
    let live32 = verify_and_run_u8("copy_full_arr", &f_static, &[], &[dst32, src32.clone()]);
    assert_eq!(live32, src32);

    let g_dyn = guard_after_oob("copy_full_slice", &f_dyn);
    for len in [1usize, 5, 37] {
        let s = fill_prng(&mut seed, len);
        let d = fill_prng(&mut seed, len);
        let live = verify_and_run_u8("copy_full_slice", &g_dyn, &[], &[d, s.clone()]);
        assert_eq!(live, s);
    }

    let prefix_zero_src = r#"
pub fn copy_prefix_n(dst: &mut [u8], src: &[u8], n: usize) {
    dst[0..n].copy_from_slice(&src[0..n]);
}
"#;
    let f_pref = parse_and_norm("copy_prefix_n", prefix_zero_src);
    assert_eq!(theta_iv_counts(&f_pref), vec![(1, 1)]);
    let g_pref = guard_after_oob("copy_prefix_n", &f_pref);
    let s16 = fill_prng(&mut seed, 16);
    let d16 = fill_prng(&mut seed, 16);
    let live_zero = verify_and_run_u8("copy_prefix_zero", &g_pref, &[0], &[d16.clone(), s16]);
    assert_eq!(live_zero, d16);
}

#[test]
fn law2_const_nonzero_offsets_single_iv_and_prefix_suffix_preservation() {
    let static_src = r#"
pub fn copy_const_static(dst: &mut [u8; 40], src: &[u8; 32]) {
    dst[7..21].copy_from_slice(&src[9..23]);
}
"#;
    let dyn_src = r#"
pub fn copy_const_dyn(dst: &mut [u8], src: &[u8]) {
    dst[5..17].copy_from_slice(&src[3..15]);
}
"#;
    let f_st = parse_and_norm("copy_const_static", static_src);
    assert_eq!(theta_iv_counts(&f_st), vec![(1, 3)]);
    let f_dy = parse_and_norm("copy_const_dyn", dyn_src);
    assert_eq!(theta_iv_counts(&f_dy), vec![(1, 3)]);

    let mut seed = 0x9988_7766_5544_3322u64;
    let src40 = fill_prng(&mut seed, 32);
    let dst40 = fill_prng(&mut seed, 40);
    let live_st = verify_and_run_u8(
        "copy_const_static",
        &f_st,
        &[],
        &[dst40.clone(), src40.clone()],
    );
    assert_eq!(&live_st[..7], &dst40[..7]);
    assert_eq!(&live_st[7..21], &src40[9..23]);
    assert_eq!(&live_st[21..], &dst40[21..]);

    let g_dy = guard_after_oob("copy_const_dyn", &f_dy);
    let src20 = fill_prng(&mut seed, 20);
    let dst24 = fill_prng(&mut seed, 24);
    let live_dy = verify_and_run_u8(
        "copy_const_dyn",
        &g_dy,
        &[],
        &[dst24.clone(), src20.clone()],
    );
    assert_eq!(&live_dy[..5], &dst24[..5]);
    assert_eq!(&live_dy[5..17], &src20[3..15]);
    assert_eq!(&live_dy[17..], &dst24[17..]);
}

#[test]
fn law3_equal_runtime_starts_use_shared_range_single_iv() {
    let eq_src = r#"
pub fn copy_equal_runtime(dst: &mut [u8], src: &[u8], lo: usize, n: usize) {
    let hi = lo + n;
    dst[lo..hi].copy_from_slice(&src[lo..hi]);
}
"#;
    let f = parse_and_norm("copy_equal_runtime", eq_src);
    assert_eq!(theta_iv_counts(&f), vec![(1, 1)]);
    let g = guard_after_oob("copy_equal_runtime", &f);

    let mut seed = 0xCAFE_BABE_DEAD_BEEFu64;
    let src = fill_prng(&mut seed, 24);
    let dst = fill_prng(&mut seed, 24);
    let live = verify_and_run_u8(
        "copy_equal_runtime",
        &g,
        &[6, 11],
        &[dst.clone(), src.clone()],
    );
    assert_eq!(&live[..6], &dst[..6]);
    assert_eq!(&live[6..17], &src[6..17]);
    assert_eq!(&live[17..], &dst[17..]);

    let live_empty = verify_and_run_u8("copy_equal_empty", &g, &[6, 0], &[dst.clone(), src]);
    assert_eq!(live_empty, dst);
}

#[test]
fn law4_unequal_runtime_offsets_lockstep_dual_iv_count_zero_and_nonzero() {
    let dual_src = r#"
pub fn copy_unequal_runtime(dst: &mut [u8], src: &[u8], d_lo: usize, s_lo: usize, n: usize) {
    dst[d_lo..d_lo + n].copy_from_slice(&src[s_lo..s_lo + n]);
}
"#;
    let f = parse_and_norm("copy_unequal_runtime", dual_src);
    assert_eq!(theta_iv_counts(&f), vec![(2, 2)]);
    let g = guard_after_oob("copy_unequal_runtime", &f);

    let mut seed = 0x5A5A_C3C3_1234_5678u64;
    let src = fill_prng(&mut seed, 28);
    let dst = fill_prng(&mut seed, 28);

    let live_nz = verify_and_run_u8(
        "copy_unequal_nz",
        &g,
        &[9, 3, 13],
        &[dst.clone(), src.clone()],
    );
    assert_eq!(&live_nz[..9], &dst[..9]);
    assert_eq!(&live_nz[9..22], &src[3..16]);
    assert_eq!(&live_nz[22..], &dst[22..]);

    let live_zero = verify_and_run_u8("copy_unequal_zero", &g, &[9, 3, 0], &[dst.clone(), src]);
    assert_eq!(live_zero, dst);
}

#[test]
fn law5_mismatched_length_negative_knockout_and_bailout_safety() {
    let static_mismatch = r#"
pub fn copy_static_mismatch(dst: &mut [u8; 16], src: &[u8; 16]) {
    dst[0..8].copy_from_slice(&src[0..7]);
}
"#;
    let f_bad = parse_and_norm("copy_static_mismatch", static_mismatch);
    assert!(
        matches!(
            prove_and_optimize(&f_bad, ArchProfile::X86_64Avx2),
            Err(DangerSignal::FaultOob { .. })
        ),
        "static slice length mismatch MUST fail closed in prove_and_optimize"
    );

    let dyn_src = r#"
pub fn copy_dyn_mismatch(dst: &mut [u8], src: &[u8]) {
    dst.copy_from_slice(src);
}
"#;
    let f_dyn = parse_and_norm("copy_dyn_mismatch", dyn_src);
    let mut seed = 0xFACE_B00C_1122_3344u64;
    let dst_u8 = fill_prng(&mut seed, 12);
    let src_u8 = fill_prng(&mut seed, 9);
    let dst_i64: Vec<i64> = dst_u8.iter().map(|&x| i64::from(x)).collect();
    let src_i64: Vec<i64> = src_u8.iter().map(|&x| i64::from(x)).collect();

    let mut raw_bufs = vec![dst_i64.clone(), src_i64.clone()];
    let mut stub = ZeroStubOracle;
    let raw_eval = f_dyn.eval_with_host(&[], &mut raw_bufs, &mut stub);
    assert!(
        matches!(
            raw_eval,
            Err(DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. })
        ),
        "raw eval_with_host MUST trap on s_len != d_len, got {raw_eval:?}"
    );
    assert_eq!(raw_bufs[0], dst_i64);

    let g_dyn = guard_after_oob("copy_dyn_mismatch", &f_dyn);
    let mut tracker = BailTracker::default();
    let mut g_bufs = vec![dst_i64.clone(), src_i64];
    g_dyn
        .eval_with_host(&[], &mut g_bufs, &mut tracker)
        .expect("guarded bailout host path");
    assert_eq!(tracker.bail_calls, 1);
    assert_eq!(g_bufs[0], dst_i64);

    let opt = prove_and_optimize(&g_dyn, ArchProfile::X86_64Avx2).expect("opt guarded");
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select guarded");
    let exe = compile_x86_64_exec(
        &lf,
        &ExecSpec {
            buf_inputs: vec![dst_u8.clone(), src_u8],
            scalar_args: vec![],
            primary_out_buf: Some(0),
            ..ExecSpec::default()
        },
    )
    .expect("exec mismatch");
    let out = run_live_elf_output("copy_dyn_mismatch", &exe.elf_bytes);
    if out.status.success() {
        assert_eq!(out.stdout, dst_u8);
    }
}
