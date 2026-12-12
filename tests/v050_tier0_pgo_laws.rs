//! Wave `v0.5.0` Lane P_2 Executable Laws:
//! - Law 1: Tier-0 baseline zero-eviction immunity (`GuardedBailout`-only),
//!   per-crate Tier-1 `.text.hot` `8,192 B` cap, cold bailout separation, and
//!   exact multi-crate additivity (`compiled(A U B) == compiled(A) + compiled(B)`).
//! - Law 2: CT-isolated PGO (`select_trip_dist_for_fn` + `score_compiled_plan`):
//!   non-CT loops respond to dynamic `DeterministicCounterProfile`, while
//!   `secret_param_mask != 0` and `AutoAuditCrypto` stay frozen on static
//!   `DEFAULT_ZIPF_TRIP_DIST` with immutable SHA-256 profile digests.
//! - Law 3: Butler Lampson fail-closed Hint-vs-Truth Law: poisoned / zero-weight /
//!   overflow profiles fall back cleanly to `DEFAULT_ZIPF_TRIP_DIST` with 0 panics.
//! - Law 4: Pure-`zero` compile-time throughput telemetry (`wall_us`, `mir_extract_us`,
//!   `zero_compile_us`, `zero_compile_loc_per_sec`, `zero_compile_us_per_fn`),
//!   exact timing conservation, non-vacuous throughput floor, monotonic
//!   counterfactual, and report formatting (`Text`, `Md`, `Json`).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;

use zero::asm::isle::score_compiled_plan;
use zero::asm::target::TargetCpu;
use zero::cli::bench_h2h::H2hFormat;
use zero::cli::closed_loop::{
    audit_crate_dir_closed_loop, audit_crate_dir_closed_loop_with_profile,
    compile_function_with_context, compile_module_scc_closed_loop, compute_throughput_metrics,
    format_closed_loop_audit_report,
};
use zero::cli::h2h_zipf::ops::kernels_nostd::NOSTD_UTF8_ASCII_SCAN_SRC;
use zero::fe::parse_rust_kernel;
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    CmpKind, DEFAULT_ZIPF_TRIP_DIST, DeterministicCounterProfile, ElemTy, Function, IrVariantId,
    MODULE_MULTI_VERSION_L1I_CAP_BYTES, Op, RegionKind, RvsdgModule, SccCallContext, ValueDomain,
    allocate_l1i_mv_budgets, allocate_per_crate_l1i_mv_budgets, select_trip_dist_for_fn,
};

fn make_guarded_div_fn(name: &str, bias: u64) -> Function {
    let src = format!(
        "pub fn {name}(a: u64, d: u64) -> u64 {{
            let x = a.wrapping_add({bias}u64) / d;
            let y = x.wrapping_mul(3u64) / d.wrapping_add(1u64);
            let z = y.wrapping_add(a) / d.wrapping_add(2u64);
            x.wrapping_add(y).wrapping_add(z)
        }}"
    );
    parse_rust_kernel(&src).expect("parse guarded div fn")
}

fn make_hot_tile_fn(name: &str, seed_add: u64) -> Function {
    let src = format!(
        "pub fn {name}(xs: &[i64; 4], k: i64) -> i64 {{
            xs[0].wrapping_add(xs[2]).wrapping_add(k).wrapping_add({seed_add}i64)
        }}"
    );
    parse_rust_kernel(&src).expect("parse hot tile fn")
}

fn make_non_ct_loop_fn(name: &str) -> Function {
    let src = format!(
        "pub fn {name}(buf: &[u64]) -> u64 {{
            let mut acc: u64 = 0;
            let mut i: usize = 0;
            while i < buf.len() {{
                acc = acc.wrapping_add(buf[i]);
                i += 1;
            }}
            acc
        }}"
    );
    parse_rust_kernel(&src).expect("parse non-ct loop fn")
}

fn make_caller_theta_over(name: &str, targets: &[&str]) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U64];
    let root = f.root_region;
    let _p_n = f.add_param("n", ElemTy::U64, ValueDomain::range(1, 32));
    let _mem0 = f.add_param("mem", ElemTy::MemToken, ValueDomain::top());
    let arg_n = f.regions[root].arguments[0];
    let arg_mem = f.regions[root].arguments[1];
    let zero = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let one = f.push_node(root, ElemTy::U64, Op::ConstInt(1));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let b_i = f.add_region_arg(body, ElemTy::U64, None);
    let b_n = f.add_region_arg(body, ElemTy::U64, None);
    let b_one = f.add_region_arg(body, ElemTy::U64, None);
    let mut b_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    for callee in targets {
        b_mem = f.push_node(
            body,
            ElemTy::MemToken,
            Op::HostEffect {
                mem: b_mem,
                op_tag: fnv1a_u16(callee),
                args: vec![b_i],
            },
        );
    }
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(b_i, b_one));
    let cond = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, b_n));
    f.set_results(body, vec![cond, next_i, b_n, b_one, b_mem]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![zero, arg_n, one, arg_mem],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U64, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let out_i = f.push_node(
        root,
        ElemTy::U64,
        Op::Project {
            owner: theta,
            index: 0,
        },
    );
    f.set_results(root, vec![out_i]);
    f
}

fn temp_dir_for(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zero_v050_p2_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn law1_tier0_baseline_zero_eviction_and_exact_two_crate_additivity() {
    // 1. 200 GuardedBailout functions exceeding 8,192 B physical cold bytes must suffer 0 evictions.
    const GUARDED_N: usize = 200;
    let guarded_fns: Vec<Function> = (0..GUARDED_N)
        .map(|i| make_guarded_div_fn(&format!("g_div_{i:03}"), (i as u64) + 1))
        .collect();
    let guarded_mod = RvsdgModule {
        name: "tier0_guarded".to_owned(),
        functions: guarded_fns,
        entry: 0,
    };
    let g_rep = compile_module_scc_closed_loop(&guarded_mod, None, TargetCpu::Zen2)
        .expect("guarded module compile");
    assert_eq!(g_rep.receipts.len(), GUARDED_N);
    assert_eq!(g_rep.tier0_baseline_evictions, 0);
    assert!(g_rep.l1i_cap_respected);
    assert_eq!(
        g_rep.total_multi_version_bytes, 0,
        "Tier-0 GuardedBailout baselines must charge 0 B against .text.hot"
    );
    assert!(
        g_rep.total_cold_bailout_bytes > MODULE_MULTI_VERSION_L1I_CAP_BYTES,
        "200 GuardedBailout functions ({} B cold) must exceed 8,192 B yet incur 0 evictions",
        g_rep.total_cold_bailout_bytes
    );
    assert!(
        g_rep
            .receipts
            .iter()
            .all(|r| r.tcb_ok && r.winning_ir_variant == IrVariantId::GuardedBailout)
    );

    // 2. Counterfactual: 40 Tier-1 BatchLifted upgrades DO draw from .text.hot <= 8,192 B.
    const HOT_N: usize = 40;
    let mut hot_fns: Vec<Function> = (0..HOT_N)
        .map(|i| make_hot_tile_fn(&format!("hot_t1_{i:02}"), (i as u64) + 1))
        .collect();
    let hot_names: Vec<String> = hot_fns.iter().map(|f| f.name.clone()).collect();
    let hot_refs: Vec<&str> = hot_names.iter().map(String::as_str).collect();
    hot_fns.push(make_caller_theta_over("hot_t1_driver", &hot_refs));
    let hot_mod = RvsdgModule {
        name: "tier1_hot".to_owned(),
        functions: hot_fns,
        entry: HOT_N,
    };
    let large_prof = DeterministicCounterProfile::new(
        [(4096, 1000), (4096, 0), (4096, 0), (4096, 0), (4096, 0)],
        10_000,
        10,
    )
    .expect("valid profile");
    let h_rep = compile_module_scc_closed_loop(&hot_mod, Some(&large_prof), TargetCpu::Zen2)
        .expect("hot module compile");
    assert!(h_rep.l1i_cap_respected);
    assert_eq!(h_rep.tier0_baseline_evictions, 0);
    assert!(h_rep.total_multi_version_bytes > 0);
    assert!(h_rep.total_multi_version_bytes <= MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    assert_ne!(
        g_rep.total_multi_version_bytes, h_rep.total_multi_version_bytes,
        "Tier-0 cold bailouts must not consume Tier-1 .text.hot budget"
    );

    // 3. Per-crate L1i allocator independence vs global single-cap pooling.
    let reqs_a: Vec<(usize, usize, u32, usize)> = (0..10).map(|i| (0, i, 10, 1_500)).collect();
    let reqs_b: Vec<(usize, usize, u32, usize)> = (0..10).map(|i| (1, i, 10, 1_500)).collect();
    let mut combined = reqs_a.clone();
    combined.extend_from_slice(&reqs_b);
    let g_a = allocate_per_crate_l1i_mv_budgets(&reqs_a, MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    let g_b = allocate_per_crate_l1i_mv_budgets(&reqs_b, MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    let mut expected = g_a;
    expected.extend(g_b);
    expected.sort_unstable();
    let g_ab = allocate_per_crate_l1i_mv_budgets(&combined, MODULE_MULTI_VERSION_L1I_CAP_BYTES);
    assert_eq!(g_ab, expected);

    let flat_reqs: Vec<(usize, u32, usize)> = combined
        .iter()
        .enumerate()
        .map(|(k, &(_, _, w, b))| (k, w, b))
        .collect();
    let flat_sum: usize = allocate_l1i_mv_budgets(&flat_reqs, MODULE_MULTI_VERSION_L1I_CAP_BYTES)
        .iter()
        .map(|&(_, g)| g)
        .sum();
    let per_crate_sum: usize = g_ab.iter().map(|&(_, _, g)| g).sum();
    assert_ne!(
        per_crate_sum, flat_sum,
        "per-crate 8,192 B caps must give each crate its own hot MV budget"
    );

    // 4. End-to-end two-crate directory audit additivity: compiled(A U B) == compiled(A) + compiled(B).
    let root = temp_dir_for("two_crate");
    let crate_a = root.join("crate_a");
    let crate_b = root.join("crate_b");
    fs::create_dir_all(crate_a.join("src")).expect("mkdir a");
    fs::create_dir_all(crate_b.join("src")).expect("mkdir b");
    fs::write(
        crate_a.join("Cargo.toml"),
        "[package]\nname = \"crate_a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("toml a");
    fs::write(
        crate_b.join("Cargo.toml"),
        "[package]\nname = \"crate_b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("toml b");

    let mut src_a = String::new();
    for i in 0..200 {
        src_a.push_str(&format!(
            "pub fn guarded_a_{i:03}(a: u64, d: u64) -> u64 {{
                let x = a.wrapping_add({i}u64) / d;
                let y = x.wrapping_mul(3u64) / d.wrapping_add(1u64);
                let z = y.wrapping_add(a) / d.wrapping_add(2u64);
                x.wrapping_add(y).wrapping_add(z)
            }}\n"
        ));
    }
    let mut src_b = String::new();
    for i in 0..25 {
        src_b.push_str(&format!(
            "pub fn guarded_b_{i:02}(a: u64, d: u64) -> u64 {{ (a.wrapping_mul({i}u64 + 1)) / d }}\n"
        ));
        src_b.push_str(&format!(
            "pub fn direct_b_{i:02}(a: u64, b: u64) -> u64 {{ a.wrapping_add(b).wrapping_add({i}u64) }}\n"
        ));
    }
    fs::write(crate_a.join("src/lib.rs"), &src_a).expect("write a");
    fs::write(crate_b.join("src/lib.rs"), &src_b).expect("write b");

    let rep_a = audit_crate_dir_closed_loop(&crate_a, TargetCpu::Zen2).expect("audit a");
    let rep_b = audit_crate_dir_closed_loop(&crate_b, TargetCpu::Zen2).expect("audit b");
    let rep_ab = audit_crate_dir_closed_loop(&root, TargetCpu::Zen2).expect("audit ab");

    assert_eq!(rep_ab.crate_count, 2);
    assert_eq!(rep_ab.tier0_baseline_evictions, 0);
    assert!(rep_ab.l1i_cap_respected);
    assert_eq!(rep_ab.total_fns, rep_a.total_fns + rep_b.total_fns);
    assert_eq!(
        rep_ab.fe_lowered_fns,
        rep_a.fe_lowered_fns + rep_b.fe_lowered_fns
    );
    assert_eq!(rep_ab.compiled_fns, rep_a.compiled_fns + rep_b.compiled_fns);
    assert_eq!(rep_ab.rejected_fns, rep_a.rejected_fns + rep_b.rejected_fns);
    assert_eq!(
        rep_ab.total_cold_bailout_bytes,
        rep_a.total_cold_bailout_bytes + rep_b.total_cold_bailout_bytes
    );
    assert!(rep_ab.total_cold_bailout_bytes > MODULE_MULTI_VERSION_L1I_CAP_BYTES);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn law2_ct_pgo_non_interference_and_non_ct_sensitivity() {
    let short_prof =
        DeterministicCounterProfile::new([(2, 1000), (2, 0), (2, 0), (2, 0), (2, 0)], 200, 10)
            .expect("short prof");
    let large_prof = DeterministicCounterProfile::new(
        [(4096, 1000), (4096, 0), (4096, 0), (4096, 0), (4096, 0)],
        20_000,
        10,
    )
    .expect("large prof");
    assert_ne!(short_prof.sha256_digest(), large_prof.sha256_digest());

    // Helper lock checks.
    assert_eq!(
        select_trip_dist_for_fn(Some(&short_prof), 0, false),
        (short_prof.to_trip_dist(), true)
    );
    assert_eq!(
        select_trip_dist_for_fn(Some(&short_prof), 1, false),
        (DEFAULT_ZIPF_TRIP_DIST, false)
    );
    assert_eq!(
        select_trip_dist_for_fn(Some(&large_prof), 0, true),
        (DEFAULT_ZIPF_TRIP_DIST, false)
    );

    // Direct score_compiled_plan counterfactual: non-CT responds, CT stays frozen.
    let loop_fn = make_non_ct_loop_fn("non_ct_sum");
    let mut short_ctx = SccCallContext::default_zipf();
    short_ctx.trip_dist = short_prof.to_trip_dist();
    let mut large_ctx = SccCallContext::default_zipf();
    large_ctx.trip_dist = large_prof.to_trip_dist();

    let (compiled_path, _, _, _) =
        compile_function_with_context(&loop_fn, &SccCallContext::default_zipf(), TargetCpu::Zen2)
            .expect("compile loop");
    let model = zero::asm::CpuCostModel::new(TargetCpu::Zen2);
    let r_short = score_compiled_plan(
        &compiled_path.lowered,
        compiled_path.encoded_bytes,
        compiled_path.uop_window_crossings,
        &short_ctx,
        model,
    );
    let r_large = score_compiled_plan(
        &compiled_path.lowered,
        compiled_path.encoded_bytes,
        compiled_path.uop_window_crossings,
        &large_ctx,
        model,
    );
    assert_ne!(
        r_short.expected_mc_zipf, r_large.expected_mc_zipf,
        "non-CT loop cost must respond to dynamic trip-count distribution"
    );

    let mut ct_short = short_ctx.clone();
    ct_short.secret_param_mask = 1;
    let mut ct_large = large_ctx.clone();
    ct_large.secret_param_mask = 1;
    let mut ct_default = SccCallContext::default_zipf();
    ct_default.secret_param_mask = 1;

    let rank_ct_short = score_compiled_plan(
        &compiled_path.lowered,
        compiled_path.encoded_bytes,
        compiled_path.uop_window_crossings,
        &ct_short,
        model,
    );
    let rank_ct_large = score_compiled_plan(
        &compiled_path.lowered,
        compiled_path.encoded_bytes,
        compiled_path.uop_window_crossings,
        &ct_large,
        model,
    );
    let rank_ct_default = score_compiled_plan(
        &compiled_path.lowered,
        compiled_path.encoded_bytes,
        compiled_path.uop_window_crossings,
        &ct_default,
        model,
    );
    assert_eq!(rank_ct_short, rank_ct_default);
    assert_eq!(rank_ct_large, rank_ct_default);

    // Module-level AutoAuditCrypto freeze counterfactual.
    let utf8_ct = parse_rust_kernel(NOSTD_UTF8_ASCII_SCAN_SRC).expect("parse utf8 scan");
    let mixed_mod = RvsdgModule {
        name: "ct_pgo_mix".to_owned(),
        functions: vec![loop_fn, utf8_ct],
        entry: 0,
    };
    let rep_none = compile_module_scc_closed_loop(&mixed_mod, None, TargetCpu::Zen2)
        .expect("module compile none");
    let rep_short = compile_module_scc_closed_loop(&mixed_mod, Some(&short_prof), TargetCpu::Zen2)
        .expect("module compile short");
    let rep_large = compile_module_scc_closed_loop(&mixed_mod, Some(&large_prof), TargetCpu::Zen2)
        .expect("module compile large");

    assert_eq!(rep_none.ct_pgo_blocked_count, 0);
    assert!(rep_short.ct_pgo_blocked_count >= 1);
    assert!(rep_large.ct_pgo_blocked_count >= 1);
    assert_ne!(
        rep_short.receipts[0].est_mc, rep_large.receipts[0].est_mc,
        "non-CT function receipt est_mc must reflect short vs large PGO hints"
    );
    assert_eq!(
        rep_short.receipts[1], rep_none.receipts[1],
        "AutoAuditCrypto function receipt must stay bit-identical to static prior"
    );
    assert_eq!(rep_large.receipts[1], rep_none.receipts[1]);
    assert_eq!(rep_short.active_profile_sha256, short_prof.sha256_hex());
    assert_ne!(
        rep_short.active_profile_sha256,
        rep_large.active_profile_sha256
    );
}

#[test]
fn law3_poisoned_pgo_profile_fails_closed_to_static_prior() {
    let poisoned_cases = [
        DeterministicCounterProfile {
            trip_buckets: [(4, 0); 5],
            retired_uops: 0,
            hot_call_weight: 0,
        },
        DeterministicCounterProfile {
            trip_buckets: [(4, 500), (24, 501), (96, 0), (512, 0), (4096, 0)],
            retired_uops: u64::MAX,
            hot_call_weight: u32::MAX,
        },
        DeterministicCounterProfile {
            trip_buckets: [(0, 1000), (24, 0), (96, 0), (512, 0), (4096, 0)],
            retired_uops: 42,
            hot_call_weight: 5,
        },
    ];

    let loop_fn = make_non_ct_loop_fn("poison_target");
    let default_ctx = SccCallContext::default_zipf();
    let (compiled_path, _, _, _) =
        compile_function_with_context(&loop_fn, &default_ctx, TargetCpu::Zen2)
            .expect("compile loop");
    let model = zero::asm::CpuCostModel::new(TargetCpu::Zen2);
    let default_rank = score_compiled_plan(
        &compiled_path.lowered,
        compiled_path.encoded_bytes,
        compiled_path.uop_window_crossings,
        &default_ctx,
        model,
    );
    let test_mod = RvsdgModule {
        name: "poison_mod".to_owned(),
        functions: vec![loop_fn],
        entry: 0,
    };
    let clean_rep =
        compile_module_scc_closed_loop(&test_mod, None, TargetCpu::Zen2).expect("clean compile");

    for bad in &poisoned_cases {
        assert_eq!(
            select_trip_dist_for_fn(Some(bad), 0, false),
            (DEFAULT_ZIPF_TRIP_DIST, false)
        );
        let mut poisoned_ctx = default_ctx.clone();
        poisoned_ctx.trip_dist = bad.trip_buckets;
        let poisoned_rank = score_compiled_plan(
            &compiled_path.lowered,
            compiled_path.encoded_bytes,
            compiled_path.uop_window_crossings,
            &poisoned_ctx,
            model,
        );
        assert_eq!(poisoned_rank, default_rank);

        let rep = compile_module_scc_closed_loop(&test_mod, Some(bad), TargetCpu::Zen2)
            .expect("poisoned profile must fail closed without panics");
        assert_eq!(rep.receipts, clean_rep.receipts);
        assert_eq!(
            rep.active_profile_sha256,
            DeterministicCounterProfile::default_zipf().sha256_hex()
        );
    }
}

#[test]
fn law4_compile_throughput_telemetry_nonzero() {
    const PURE_ZERO_THROUGHPUT_FLOOR_LOC_PER_SEC: u64 = 10_000;

    let root = temp_dir_for("throughput");
    fs::create_dir_all(root.join("src")).expect("mkdir src");
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = \"tp_crate\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write Cargo.toml");
    let mut src = String::new();
    for i in 0..16 {
        src.push_str(&format!(
            "pub fn sha256_mix_{i:02}(a: u64, b: u64) -> u64 {{ a ^ b ^ {i}u64 }}\n"
        ));
    }
    for i in 0..112 {
        src.push_str(&format!(
            "pub fn pure_add_{i:03}(a: u64, b: u64) -> u64 {{ a.wrapping_add(b).wrapping_add({i}u64) }}\n"
        ));
    }
    fs::write(root.join("src/lib.rs"), &src).expect("write lib.rs");

    let custom =
        DeterministicCounterProfile::new([(16, 1000), (16, 0), (16, 0), (16, 0), (16, 0)], 100, 2)
            .expect("valid profile");
    let rep = audit_crate_dir_closed_loop_with_profile(&root, Some(&custom), TargetCpu::Zen2)
        .expect("audit with profile");

    assert_eq!(rep.crate_count, 1);
    assert_eq!(rep.tier0_baseline_evictions, 0);
    assert!(rep.compiled_fns >= 128);
    assert!(rep.ct_pgo_blocked_count >= 16);
    assert!(rep.total_lines >= 128);
    assert!(rep.wall_us > 0);
    assert!(rep.zero_compile_us >= 1);
    assert!(
        rep.zero_compile_us <= rep.wall_us,
        "pure zero compile time ({}) must not exceed wall time ({})",
        rep.zero_compile_us,
        rep.wall_us
    );
    assert!(
        rep.mir_extract_us.saturating_add(rep.zero_compile_us) <= rep.wall_us,
        "timing conservation violated: mir_extract_us ({}) + zero_compile_us ({}) > wall_us ({})",
        rep.mir_extract_us,
        rep.zero_compile_us,
        rep.wall_us
    );
    assert!(
        rep.zero_compile_loc_per_sec >= PURE_ZERO_THROUGHPUT_FLOOR_LOC_PER_SEC,
        "pure zero throughput ({} LOC/s) fell below {} LOC/s floor",
        rep.zero_compile_loc_per_sec,
        PURE_ZERO_THROUGHPUT_FLOOR_LOC_PER_SEC
    );
    assert!(
        rep.zero_compile_loc_per_sec >= rep.compile_loc_per_sec,
        "pure zero LOC/s ({}) must be >= total wall LOC/s ({})",
        rep.zero_compile_loc_per_sec,
        rep.compile_loc_per_sec
    );
    assert_eq!(rep.active_profile_sha256, custom.sha256_hex());

    let (_, exp_z_loc, exp_z_fn) =
        compute_throughput_metrics(rep.total_lines, rep.compiled_fns, rep.zero_compile_us);
    assert_eq!(rep.zero_compile_loc_per_sec, exp_z_loc);
    assert_eq!(rep.zero_compile_us_per_fn, exp_z_fn);

    let (_, slow_loc, slow_fn) = compute_throughput_metrics(
        rep.total_lines,
        rep.compiled_fns,
        rep.zero_compile_us.saturating_mul(4).max(4),
    );
    assert!(
        rep.zero_compile_loc_per_sec > slow_loc,
        "throughput must scale inversely with zero_compile_us ({} vs {slow_loc})",
        rep.zero_compile_loc_per_sec
    );
    assert!(slow_fn >= rep.zero_compile_us_per_fn);

    for fmt in [H2hFormat::Text, H2hFormat::Md, H2hFormat::Json] {
        let rendered = format_closed_loop_audit_report(&rep, fmt);
        assert!(rendered.contains("compile_loc_per_sec"));
        assert!(rendered.contains("compile_us_per_fn"));
        assert!(rendered.contains("wall_us"));
        assert!(rendered.contains("mir_extract_us"));
        assert!(rendered.contains("zero_compile_us"));
        assert!(rendered.contains("zero_compile_loc_per_sec"));
        assert!(rendered.contains("zero_compile_us_per_fn"));
        assert!(rendered.contains("tier0_baseline_evictions"));
        assert!(rendered.contains("total_cold_bailout_bytes"));
        assert!(rendered.contains("ct_pgo_blocked_count"));
        assert!(rendered.contains(&rep.active_profile_sha256));
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn law5_physical_x86_hot_cold_layout_wired_into_budget() {
    let ctx = SccCallContext::default_zipf();
    let guarded_fn = make_guarded_div_fn("law5_guarded", 1);
    let (g_path, g_rec, _, g_mv) =
        compile_function_with_context(&guarded_fn, &ctx, TargetCpu::Zen2).expect("compile guarded");
    assert_eq!(g_rec.winning_ir_variant, IrVariantId::GuardedBailout);
    assert!(g_path.cold_code_bytes > 0);
    assert!(g_path.hot_code_bytes > 0);
    assert_eq!(
        g_path.hot_code_bytes + g_path.cold_code_bytes,
        g_path.encoded_bytes
    );
    assert_eq!(g_path.code_bytes.len(), g_path.encoded_bytes);
    assert_eq!(g_mv, 0);

    let guarded_mod = RvsdgModule {
        name: "law5_guarded_mod".to_owned(),
        functions: vec![guarded_fn],
        entry: 0,
    };
    let g_rep = compile_module_scc_closed_loop(&guarded_mod, None, TargetCpu::Zen2)
        .expect("guarded module compile");
    assert_eq!(g_rep.total_cold_bailout_bytes, g_path.cold_code_bytes);
    assert_eq!(g_rep.total_multi_version_bytes, 0);
    assert_eq!(g_rep.tier0_baseline_evictions, 0);

    let direct_fn = make_hot_tile_fn("law5_direct", 7);
    let (d_path, d_rec, _, d_mv) =
        compile_function_with_context(&direct_fn, &ctx, TargetCpu::Zen2).expect("compile direct");
    assert_eq!(d_rec.winning_ir_variant, IrVariantId::Direct);
    assert_eq!(d_path.cold_code_bytes, 0);
    assert_eq!(d_path.hot_code_bytes, d_path.encoded_bytes);
    assert_eq!(
        d_path.hot_code_bytes + d_path.cold_code_bytes,
        d_path.encoded_bytes
    );
    assert_eq!(d_path.code_bytes.len(), d_path.encoded_bytes);
    assert_eq!(d_mv, 0);

    let direct_mod = RvsdgModule {
        name: "law5_direct_mod".to_owned(),
        functions: vec![direct_fn],
        entry: 0,
    };
    let d_rep = compile_module_scc_closed_loop(&direct_mod, None, TargetCpu::Zen2)
        .expect("direct module compile");
    assert_eq!(d_rep.total_cold_bailout_bytes, 0);
    assert_ne!(g_path.cold_code_bytes, d_path.cold_code_bytes);
    assert_ne!(
        g_rep.total_cold_bailout_bytes,
        d_rep.total_cold_bailout_bytes
    );
}
