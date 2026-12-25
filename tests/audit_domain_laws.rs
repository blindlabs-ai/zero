//! Consolidated `audit` domain laws (`32` tests from `8` legacy suites).

#![forbid(unsafe_code)]

#[path = "common/le_bytes.rs"]
mod le_bytes;
#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

#[path = "audit_domain/helpers.rs"]
mod helpers;
#[path = "audit_domain/oracle_h2h.rs"]
mod oracle_h2h;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use helpers::{
    assert_5tier_conservation, assert_7way_conserved, assert_no_blank_md_cells,
    find_cached_dnssec_prover_src, make_temp_corpus, shift_overflow_lines, write_src,
};
use rng::splitmix64;
use workspace::workspace_root;
use zero::asm::{compile_x86_64_object, select_function};
use zero::audit::{
    AuditEffectSummary, BlockerKind, CatalyzeOptions, DepAuditOptions, DepCrateNode, DepOrigin,
    EffectClass, LintKind, LintOptions, MAX_POLL_MEALY_REGS, POLL_MEALY_CACHE_LINE_BYTES,
    PollMealyFrame, TissueKind, ZipfConfig, audit_dep_graph, catalyze_dir, catalyze_source,
    classify_function, dep_graph::kahn_topo_sort, dep_graph_exit_code,
    has_disqualifying_kernel_ast, run_zipf_profile, scan_crate_dir_with_opts, scan_module_items,
    verify_poll_mealy_source,
};
use zero::ir::host_effect::{
    MIR_DROP, MIR_OPAQUE_CONST, MIR_OPAQUE_DEREF, MIR_OPAQUE_DOWNCAST, MIR_OPAQUE_FIELD,
    MIR_OPAQUE_MISSING_RET, MIR_OPAQUE_TOP_ADT, MIR_OPAQUE_TOP_BORROWED, MIR_OPAQUE_TOP_OPTION,
    MIR_OPAQUE_TOP_SCALAR, MIR_SHAPE_FOLD, MIR_UNSAFE_OBLIGATION,
};
use zero::ir::{
    ArchProfile, CmpKind, DangerSignal, ElemTy, Function, Node, Op, RegionKind, RvsdgModule,
    ValueDomain,
};
use zero::opt::fixpoint::audit_fast::prove_audit_fast;
use zero::tcb::verify_all;

fn push_audit_op(func: &mut Function, op: Op) {
    let id = func.nodes.len();
    func.nodes.push(Node {
        id,
        region: 0,
        ty: ElemTy::I64,
        op,
        checked_overflow: false,
        domain_hint: None,
    });
}

#[test]
fn anti_goodhart_knockout_defective_kernels_never_host_shell_and_lower_m_obs() {
    let clean_src = r#"
/// @domain x: 0..=1000, y: 1..=1000
pub fn clean_kernel(x: u64, y: u64) -> u64 { (x + 3) / y }
pub fn clean_host_printer(msg: &str) -> usize { msg.len() }
"#;
    let defective_src = r#"
/// @domain x: 0..=1000, y: 1..=1000
pub fn clean_kernel(x: u64, y: u64) -> u64 { (x + 3) / y }
pub fn bad_oob(xs: &[u64], idx: usize) -> u64 { xs[idx] }
pub fn bad_div(x: u64, d: u64) -> u64 { x / d }
pub fn bad_shift(x: u64, s: u32) -> u64 { x << s }
pub fn bad_loop(xs: &mut [u64]) { let mut i = 0usize; while i <= xs.len() { xs[i] = 1; i += 1; } }
pub fn bad_lit_shift(x: u32) -> u32 { x << 32 }
"#;
    let scan = scan_module_items(defective_src, true);
    for f in scan.fns.iter().filter(|f| f.short_name.starts_with("bad_")) {
        assert!(has_disqualifying_kernel_ast(&scan.toks, f));
        assert_ne!(
            classify_function("injected.rs", &scan.toks, f, &scan.consts).kind,
            TissueKind::HostShell
        );
    }
    let opts = CatalyzeOptions::self_audit();
    let clean_rep = catalyze_source("clean.rs", clean_src, &opts);
    let bad_rep = catalyze_source("bad.rs", defective_src, &opts);
    assert_eq!(
        (clean_rep.censored_fns, clean_rep.m_obs_permille),
        (0, 1000)
    );
    assert!(clean_rep.compiled_kernels >= 1 && clean_rep.tcb_compiled_fns >= 1);
    assert!(clean_rep.host_shell_fns >= 1);
    assert_5tier_conservation("clean", &clean_rep);
    assert!(bad_rep.censored_fns >= 5);
    assert_ne!(bad_rep.m_obs_permille, clean_rep.m_obs_permille);
    assert!(bad_rep.m_obs_permille < clean_rep.m_obs_permille);
    assert_5tier_conservation("defective", &bad_rep);
    assert_no_blank_md_cells(&clean_rep.to_markdown());
    assert_no_blank_md_cells(&bad_rep.to_markdown());
    let bad_host_rep = catalyze_source(
        "bad_host.rs",
        "pub fn bad_host(msg: &str) -> usize { let _ = msg; todo!() }",
        &opts,
    );
    assert_eq!(
        (bad_host_rep.host_shell_fns, bad_host_rep.censored_fns),
        (0, 1)
    );
    assert_5tier_conservation("bad_host", &bad_host_rep);
}

#[test]
fn poll_mealy_and_kahn_cycle_fail_closed() {
    assert_eq!(
        core::mem::size_of::<PollMealyFrame<MAX_POLL_MEALY_REGS>>(),
        POLL_MEALY_CACHE_LINE_BYTES
    );
    assert!(PollMealyFrame::<MAX_POLL_MEALY_REGS>::fits_single_cache_line());
    assert!(!PollMealyFrame::<8>::fits_single_cache_line());
    let bad_async = "pub async fn mutated_across_await(buf: &mut Vec<u8>) -> u8 { let n = buf.len(); buf.clear(); yield_now().await; buf[n - 1] }";
    assert!(verify_poll_mealy_source("async_bad.rs", bad_async, true).error_count() >= 1);
    let node = |id: &str, name: &str, origin, dep: &str| DepCrateNode {
        id: id.to_owned(),
        name: name.to_owned(),
        version: "0.1.0".to_owned(),
        origin,
        src_dir: None,
        crate_file: None,
        lock_checksum: None,
        deps: vec![dep.to_owned()],
    };
    let cyclic = vec![
        node("a@0.1.0", "a", DepOrigin::Root, "b@0.1.0"),
        node("b@0.1.0", "b", DepOrigin::WorkspacePath, "a@0.1.0"),
    ];
    assert!(kahn_topo_sort(&cyclic).is_err());
}

#[test]
fn self_audit_zero_crates() {
    let rep = catalyze_dir(
        &workspace_root().join("src"),
        &CatalyzeOptions::self_audit(),
    )
    .unwrap();
    assert_eq!(
        (rep.hot_spills, rep.spill_count, rep.safety_errors),
        (0, 0, 0)
    );
    assert!(rep.tcb_compiled_fns >= 100);
    assert!(rep.native_elf_fns > 0 && rep.mir_barrier_tcb_fns > 0 && rep.fe_fallback_tcb_fns > 0);
    assert!(rep.m_obs_permille > 0 && rep.m_obs_permille <= 1000);
    assert_5tier_conservation("zero/src", &rep);
    assert_no_blank_md_cells(&rep.to_markdown());
}

#[test]
fn mutual_audit_zero_cc_and_zero_check_if_present() {
    for rel in ["../zero-cc/src", "../zero-check/src"] {
        let dir = workspace_root().join(rel);
        if !dir.is_dir() {
            continue;
        }
        let rep = catalyze_dir(&dir, &CatalyzeOptions::self_audit()).unwrap();
        assert_eq!(rep.spill_count, 0);
        assert!(rep.tcb_compiled_fns >= 50);
        assert!(rep.m_obs_permille > 0 && rep.m_obs_permille <= 1000);
        assert_5tier_conservation(rel, &rep);
        assert_no_blank_md_cells(&rep.to_markdown());
    }
}

#[test]
fn live_wtx_catalyze_and_201_crate_deps_if_present() {
    let wtx_dir = Path::new("/tmp/wtx_repo/wtx");
    if !wtx_dir.is_dir() {
        return;
    }
    let rep = catalyze_dir(wtx_dir, &CatalyzeOptions::external_audit()).unwrap();
    assert!(rep.tcb_compiled_fns >= 100 && rep.m_obs_permille > 0 && rep.m_obs_permille <= 1000);
    assert_eq!(rep.spill_count, 0);
    assert_5tier_conservation("/tmp/wtx_repo/wtx", &rep);
    assert_no_blank_md_cells(&rep.to_markdown());
    let dep_rep = audit_dep_graph(
        wtx_dir,
        &DepAuditOptions {
            audit_external: true,
            ..DepAuditOptions::default()
        },
    )
    .unwrap();
    assert_eq!(
        dep_rep.total_tcb_compiled_fns
            + dep_rep.total_static_prover_fns
            + dep_rep.total_async_mealy_fns
            + dep_rep.total_host_shell_fns,
        dep_rep.total_proven_fns
    );
    for row in &dep_rep.rows {
        assert_eq!(
            row.tcb_compiled_fns + row.static_prover_fns + row.async_mealy_fns + row.host_shell_fns,
            row.proven_fns
        );
    }
    assert_eq!(
        (
            dep_rep.total_crates,
            dep_rep.tampered_tarballs,
            dep_rep.total_spills
        ),
        (201, 0, 0)
    );
    assert_eq!(dep_graph_exit_code(&dep_rep), 0);
    assert_no_blank_md_cells(&dep_rep.to_markdown());
}

#[test]
fn counterfactual_external_call_defects_fail_closed_and_cert_spill_fields() {
    let opts = CatalyzeOptions::self_audit();
    let bad_src = "pub fn bad(xs: &[u64], idx: usize) -> u64 { external_call(); xs[idx] } pub fn bad_div_ext(a: u64, b: u64) -> u64 { external_call(); a / b } pub fn bad_shift_ext(x: u64, s: u32) -> u64 { external_call(); x << s }";
    let good_src = r#"
/// @domain idx: 0..=1000
pub fn good_idx(xs: &[u64], idx: usize) -> u64 { external_call(); if idx < xs.len() { xs[idx] } else { 0 } }
/// @domain a: 0..=1000, b: 0..=1000
pub fn good_div_ext(a: u64, b: u64) -> u64 { external_call(); if b > 0 { a / b } else { 0 } }
pub fn good_shift_ext(x: u64, s: u32) -> u64 { external_call(); if s < 64 { x << s } else { 0 } }
"#;
    let bad_rep = catalyze_source("bad_ext.rs", bad_src, &opts);
    let good_rep = catalyze_source("good_ext.rs", good_src, &opts);
    assert_5tier_conservation("bad_ext", &bad_rep);
    assert_5tier_conservation("good_ext", &good_rep);
    assert_eq!((bad_rep.censored_fns, bad_rep.tcb_compiled_fns), (3, 0));
    assert_ne!(bad_rep.censored_fns, good_rep.censored_fns);
    assert_ne!(bad_rep.m_obs_permille, good_rep.m_obs_permille);
    assert!(good_rep.tcb_compiled_fns >= 1 && good_rep.censored_fns == 0);
    for cert in &good_rep.certs {
        assert_eq!((cert.spill_count, cert.hot_spills), (0, 0));
    }
    let mut spill_src = String::from("pub fn many_live(a: u64, b: u64) -> u64 {\n");
    let _ = writeln!(spill_src, "    let v0 = (a + b) * (a ^ 1);");
    for i in 1..18 {
        let (lhs, rhs) = if i % 2 == 1 { ("a", "b") } else { ("b", "a") };
        let _ = writeln!(
            spill_src,
            "    let v{i} = (v{} + {lhs}) * ({rhs} ^ {});",
            i - 1,
            i + 1
        );
    }
    let expr = (0..18)
        .map(|i| format!("v{i}"))
        .collect::<Vec<_>>()
        .join(" ^ ");
    let _ = writeln!(spill_src, "    {expr}\n}}");
    let spill_rep = catalyze_source("spill_probe.rs", &spill_src, &opts);
    assert_5tier_conservation("spill_probe", &spill_rep);
    assert_eq!(spill_rep.tcb_compiled_fns, 1);
    let cert = &spill_rep.certs[0];
    assert_eq!(
        (cert.spill_count, cert.hot_spills, cert.cold_spills),
        (0, 0, 0)
    );
    let mut clique_src = String::from(
        "pub fn clique16_spill(xs: &mut [u64], k: u64) -> u64 {\n    if xs.len() >= 17 {\n",
    );
    for i in 0..16usize {
        let _ = writeln!(
            clique_src,
            "        let v{i} = xs[{i}].wrapping_add(k ^ {});",
            (i as u64) * 0x13 + 7
        );
    }
    let _ = writeln!(clique_src, "        xs[16] = v0 ^ v15;");
    let _ = writeln!(clique_src, "        let mut acc = v0;");
    for i in 1..16usize {
        let _ = writeln!(
            clique_src,
            "        acc = (acc.wrapping_add(v{i} ^ {})).wrapping_add(v{i} ^ (acc << 1));",
            (i as u64) * 17 + 3
        );
    }
    clique_src.push_str("        acc\n    } else {\n        0\n    }\n}\n");
    let clique_rep = catalyze_source("clique16_probe.rs", &clique_src, &opts);
    assert_5tier_conservation("clique16_probe", &clique_rep);
    assert_eq!(clique_rep.tcb_compiled_fns, 1);
    let ccert = &clique_rep.certs[0];
    assert_eq!((ccert.spill_count, ccert.hot_spills), (0, 0));
    assert!(ccert.cold_spills > 0);
    let mut big_fn =
        String::from("pub fn oversized_rvsdg(x: u64) -> u64 {\n    let mut acc = x;\n");
    for i in 0..170 {
        let _ = writeln!(big_fn, "    acc = acc ^ {};", i + 1);
    }
    big_fn.push_str("    acc\n}\n");
    let big_rep = catalyze_source("oversized.rs", &big_fn, &opts);
    assert_5tier_conservation("oversized", &big_rep);
    assert_eq!(
        (
            big_rep.tcb_compiled_fns,
            big_rep.censored_fns,
            big_rep.hot_spills
        ),
        (1, 0, 0)
    );
}

#[test]
fn audit_fast_1000_node_30_region_sub_10ms_end_to_end() {
    let mut func = Function::new("audit_fast_1000_node_30_region");
    let x = func.add_param("x", ElemTy::U64, ValueDomain::range(1, 1000));
    func.return_tys = vec![ElemTy::U64];
    let root = func.root_region;
    let zero = func.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let mut acc = x;
    for step in 0..16u64 {
        let br0 = func.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let br1 = func.new_region(
            root,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let mut v0 = func.add_region_arg(br0, ElemTy::U64, None);
        let mut v1 = func.add_region_arg(br1, ElemTy::U64, None);
        for inner in 0..16u64 {
            let c0 = func.push_node(
                br0,
                ElemTy::U64,
                Op::ConstInt(((step * 17 + inner + 1) & 0xff) as i64),
            );
            v0 = func.push_node(br0, ElemTy::U64, Op::BitXor(v0, c0));
            let c1 = func.push_node(
                br1,
                ElemTy::U64,
                Op::ConstInt(((step * 19 + inner + 3) & 0xff) as i64),
            );
            v1 = func.push_node(br1, ElemTy::U64, Op::Add(v1, c1));
        }
        func.set_results(br0, vec![v0]);
        func.set_results(br1, vec![v1]);
        let pred = func.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, acc, zero));
        let gamma = func.push_node(
            root,
            ElemTy::U64,
            Op::Gamma {
                pred,
                inputs: vec![acc],
                branches: vec![br0, br1],
                output_tys: vec![ElemTy::U64],
            },
        );
        func.regions[br0].kind = RegionKind::GammaBranch {
            gamma_node: gamma,
            branch_idx: 0,
        };
        func.regions[br1].kind = RegionKind::GammaBranch {
            gamma_node: gamma,
            branch_idx: 1,
        };
        acc = func.push_node(
            root,
            ElemTy::U64,
            Op::Project {
                owner: gamma,
                index: 0,
            },
        );
    }
    func.set_results(root, vec![acc]);
    assert!(func.nodes.len() >= 1000 && func.regions.len() >= 30);
    let arch = ArchProfile::X86_64Avx2;
    let t0 = Instant::now();
    let opt = prove_audit_fast(&func, arch).unwrap();
    assert_eq!(opt.reg_map.hot_spills, 0);
    let lowered = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        arch,
    )
    .unwrap();
    let compiled = compile_x86_64_object(&lowered).unwrap();
    assert!(!compiled.code_bytes.is_empty());
    let proof = verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &compiled.witness,
    )
    .unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(proof.obligations_checked > 0);
    let budget_ms = if cfg!(debug_assertions) { 250.0 } else { 10.0 };
    assert!(elapsed_ms < budget_ms);
    let mut bad_func = func;
    let d = bad_func.add_param("d", ElemTy::U64, ValueDomain::top());
    let bad_div = bad_func.push_node(root, ElemTy::U64, Op::Div(acc, d));
    bad_func.set_results(root, vec![bad_div]);
    assert!(matches!(
        prove_audit_fast(&bad_func, arch),
        Err(DangerSignal::FaultDiv0 { .. })
    ));
}

#[test]
fn v0302_host_shell_routing_preserves_self_audit_and_compiles_external_audit() {
    let src = "pub fn clean_host_printer(msg: &str) -> usize { msg.len() } pub fn host_shell_passthrough(x: u64) -> u64 { helper_call(x) }";
    let self_rep = catalyze_source("host_mix.rs", src, &CatalyzeOptions::self_audit());
    assert_eq!(
        (
            self_rep.fns_scanned,
            self_rep.tissue_host_shell_fns,
            self_rep.tcb_compiled_fns,
            self_rep.host_shell_fns
        ),
        (2, 2, 0, 2)
    );
    let ext_rep = catalyze_source("host_mix.rs", src, &CatalyzeOptions::external_audit());
    assert_eq!(
        (
            ext_rep.fns_scanned,
            ext_rep.tissue_host_shell_fns,
            ext_rep.censored_fns
        ),
        (2, 2, 0)
    );
    assert!(ext_rep.tcb_compiled_fns >= 1 && ext_rep.tiers_conserved());
}

#[test]
fn v0302_unsafe_fn_folded_into_tcb_unsafe_obligation_fns_in_external_audit() {
    let src = "pub unsafe fn ext_unsafe_kernel(x: u64) -> u64 { x.wrapping_add(11) }";
    let self_rep = catalyze_source("unsafe_k.rs", src, &CatalyzeOptions::self_audit());
    assert_eq!(self_rep.censored_fns, 1);
    assert!(
        self_rep
            .blockers
            .iter()
            .any(|b| matches!(b.kind, BlockerKind::SafetyLint | BlockerKind::UnsafeHazard))
    );
    let ext_rep = catalyze_source("unsafe_k.rs", src, &CatalyzeOptions::external_audit());
    assert_eq!(
        (ext_rep.tcb_compiled_fns, ext_rep.tcb_unsafe_obligation_fns),
        (1, 1)
    );
    assert!(
        ext_rep
            .format_text()
            .contains("tcb_unsafe_obligation_fns=1")
    );
    assert!(
        ext_rep
            .to_markdown()
            .contains("| TCB UnsafeObligation Fns | 1 |")
    );
    assert!(
        ext_rep
            .to_json()
            .contains("\"tcb_unsafe_obligation_fns\":1")
    );
}

#[test]
fn v0302_tri_regime_non_inflation_and_unlowered_pure_visibility() {
    assert_ne!(
        AuditEffectSummary::classify_tag(MIR_DROP),
        EffectClass::UnloweredPure
    );
    assert_eq!(
        AuditEffectSummary::classify_tag(MIR_DROP),
        EffectClass::CapabilityCall
    );
    assert_eq!(
        AuditEffectSummary::classify_tag(MIR_UNSAFE_OBLIGATION),
        EffectClass::UnsafeObligation
    );
    for tag in [
        MIR_OPAQUE_TOP_ADT,
        MIR_OPAQUE_TOP_SCALAR,
        MIR_SHAPE_FOLD,
        MIR_OPAQUE_FIELD,
        MIR_OPAQUE_CONST,
        MIR_OPAQUE_DOWNCAST,
        MIR_OPAQUE_TOP_OPTION,
        MIR_OPAQUE_DEREF,
        MIR_OPAQUE_TOP_BORROWED,
        MIR_OPAQUE_MISSING_RET,
    ] {
        assert_eq!(
            AuditEffectSummary::classify_tag(tag),
            EffectClass::UnloweredPure
        );
    }
    let mut f = Function::new("tri_regime_sample");
    for c in [7, 9] {
        push_audit_op(&mut f, Op::ConstInt(c));
    }
    for tag in [MIR_OPAQUE_TOP_ADT, MIR_DROP, MIR_UNSAFE_OBLIGATION] {
        push_audit_op(
            &mut f,
            Op::HostEffect {
                mem: 0,
                op_tag: tag,
                args: Vec::new(),
            },
        );
    }
    let s = AuditEffectSummary::from_function(&f);
    assert_eq!(
        (
            s.native_ops,
            s.unlowered_pure_ops,
            s.capability_call_ops,
            s.unsafe_obligation_ops,
            s.host_effect_ops(),
            s.total_ops()
        ),
        (2, 1, 1, 1, 3, 5)
    );
    assert!(!s.is_pure_native());
    let opaque_src = "pub fn guarded_opaque_read(xs: &[u64]) -> u64 { let v = ext_val(xs) as usize; if v < xs.len() { xs[v] } else { 0 } }";
    let rep = catalyze_source("opaque_read.rs", opaque_src, &CatalyzeOptions::self_audit());
    assert_eq!(rep.tcb_compiled_fns, 1);
    assert!(rep.tcb_unlowered_pure_fns > 0 || rep.tcb_capability_call_fns > 0);
    assert!(rep.effect_summary.host_effect_ops() > 0 && rep.certs[0].effects == rep.effect_summary);
    assert!(rep.format_text().contains("[ZERO-EFFECTS]"));
    assert!(rep.to_markdown().contains("| Effect Ops (UnloweredPure) |"));
    assert!(rep.to_json().contains("\"effect_summary\":{"));
}

#[test]
fn v0302_splitmix64_counterfactual_sensitivity_on_effect_summary_and_report() {
    let (mut s1, mut s2) = (0x1234_5678_9abc_def0u64, 0xfedc_ba98_7654_3210u64);
    let build_from_seed = |seed: &mut u64, name: &str| {
        let mut f = Function::new(name);
        let n_native = (splitmix64(seed) % 5 + 1) as usize;
        let n_unlowered = (splitmix64(seed) % 4 + 1) as usize;
        let n_cap = (splitmix64(seed) % 3 + 1) as usize;
        let n_unsafe = (splitmix64(seed) % 3 + 1) as usize;
        for k in 0..n_native {
            push_audit_op(&mut f, Op::ConstInt((k + 1) as i64));
        }
        for (cnt, tag) in [
            (n_unlowered, MIR_OPAQUE_TOP_SCALAR),
            (n_cap, MIR_DROP),
            (n_unsafe, MIR_UNSAFE_OBLIGATION),
        ] {
            for _ in 0..cnt {
                push_audit_op(
                    &mut f,
                    Op::HostEffect {
                        mem: 0,
                        op_tag: tag,
                        args: Vec::new(),
                    },
                );
            }
        }
        AuditEffectSummary::from_function(&f)
    };
    assert_ne!(
        build_from_seed(&mut s1, "s1"),
        build_from_seed(&mut s2, "s2")
    );
    let k1 = format!(
        "pub fn cf_one(x: u64) -> u64 {{ x.wrapping_add({}) }}",
        (splitmix64(&mut s1) % 97) + 1
    );
    let k2 = format!(
        "pub unsafe fn cf_two(x: u64) -> u64 {{ let y = ext_val(x); y.wrapping_add({}) }}",
        (splitmix64(&mut s2) % 97) + 1
    );
    let opts = CatalyzeOptions::external_audit();
    let r1 = catalyze_source("cf1.rs", &k1, &opts);
    let r2 = catalyze_source("cf2.rs", &k2, &opts);
    assert_ne!(r1.tcb_unsafe_obligation_fns, r2.tcb_unsafe_obligation_fns);
    assert_ne!(r1.effect_summary, r2.effect_summary);
    assert_ne!(r1.to_json(), r2.to_json());
}

#[test]
fn quadrant_a_dnssec_prover_mul3_and_arithmetic_u128_i128_zero_fps() {
    let src = "pub fn mul_3_excerpt(a: &[u64; 3], b: &[u64; 3]) -> [u64; 6] { let (a0, a1, a2) = (a[0] as u128, a[1] as u128, a[2] as u128); let (b0, b1, b2) = (b[0] as u128, b[1] as u128, b[2] as u128); let (m4, m3a, m3b, m0) = (a2 * b2, a2 * b1, a1 * b2, a0 * b0); [((m0 >> 64) & u64::MAX as u128) as u64, ((m3a >> 64) & u64::MAX as u128) as u64, ((m3b >> 64) & u64::MAX as u128) as u64, ((m4 >> 64) & u64::MAX as u128) as u64, ((m4 >> 0) & u64::MAX as u128) as u64, (b0 >> 64) as u64] } pub fn wide_ops_and_closures(x: u64, y: i64, items: &[u128]) -> u64 { let sx: i128 = i128::from(y); let a = (sx >> 64) as i64; let b = (u128::from(x).wrapping_add(1) >> 64) as u64; let c = (u128::from(x).saturating_add(7) >> 64) as u64; let (sum, _ovf) = u128::from(x).overflowing_add(9); let d = (sum >> 64) as u64; let mut acc = 0; for &item in items { acc += item; } let e = (acc >> 64) as u64; let f = items.iter().map(|p| (p >> 64) as u64).next().unwrap_or(0); let conc = Some(x).zip(Some(x)).map(|(l, r)| u128::from(l) * u128::from(r)); let g = conc.map(|p| (p >> 64) as u64).unwrap_or(0); (a as u64) ^ b ^ c ^ d ^ e ^ f ^ g } pub fn if_let_chain_u8_shift(slice: &[u8], pos: usize) -> u8 { let mut rex = 0u8; if let Some(&b) = slice.get(pos) && (0x40..=0x4F).contains(&b) { rex = b; } (((rex & 1) << 3) | ((rex >> 2) & 1) | ((rex >> 1) & 1)) }";
    assert!(shift_overflow_lines(src).is_empty());
}

#[test]
fn quadrant_a_cached_dnssec_prover_zero_shift_overflow_fps() {
    let Some(src_dir) = find_cached_dnssec_prover_src() else {
        return;
    };
    let rep = scan_crate_dir_with_opts(
        &src_dir,
        &[],
        LintOptions {
            audit_external: true,
            include_perf: false,
            exclude_cfg_test: true,
            no_ledger: false,
        },
    )
    .unwrap();
    assert!(
        rep.findings
            .iter()
            .all(|f| f.kind != LintKind::ShiftOverflow)
    );
}

#[test]
fn quadrant_b_mixed_width_tuple_separates_u128_from_u64() {
    let src = "\npub fn mixed_tuple(x: u64, y: u32) -> u64 {\nlet (a, b) = (x as u128, y as u64);\nlet hi = (a >> 64) as u64;\nlet bad = b >> 64;\nhi ^ bad\n}";
    assert_eq!(shift_overflow_lines(src), vec![5]);
}

#[test]
fn quadrant_c_counterfactual_knockouts_and_generic_shift_ord_alignment() {
    let src = "\npub fn bad_u64(x: u64) -> u64 {\nx >> 64\n}\npub fn bad_u32(x: u32) -> u32 {\nx << 32\n}\npub fn ret_u128_must_not_mask_u64(x: u64) -> u128 {\n(x >> 64) as u128\n}\npub fn same_line_generic_closing_angles(x: u64, a: u128) -> u64 {\nlet _v: Vec<Option<u128>> = Vec::new(); let y: u64 = x >> 64;\nlet z = (a >> 64) as u64;\ny ^ z\n}";
    assert_eq!(shift_overflow_lines(src), vec![3, 6, 9, 12]);
}

#[test]
fn quadrant_d_catalyze_shift_prover_parity_and_polarity_split() {
    let safe_src = "pub async fn safe_mul_shift(a: &[u64; 2], b: &[u64; 2]) -> u64 { let (a0, a1) = (a[0] as u128, a[1] as u128); let (b0, b1) = (b[0] as u128, b[1] as u128); yield_now().await; let prod = a0 * b0 + a1 * b1; ((prod >> 64) & 0xffff_ffff_ffff_ffff) as u64 }";
    let safe_rep = catalyze_source("safe_shift.rs", safe_src, &CatalyzeOptions::default());
    assert_eq!((safe_rep.censored_fns, safe_rep.async_mealy_fns), (0, 1));
    let bad_rep = catalyze_source(
        "bad_shift.rs",
        "pub fn unsafe_u64_shift(x: u64) -> Option<u128> { Some((x >> 64) as u128) }",
        &CatalyzeOptions::default(),
    );
    assert_eq!(bad_rep.censored_fns, 1);
    assert!(bad_rep.blockers.iter().any(|b| matches!(
        b.kind,
        BlockerKind::SafetyLint | BlockerKind::UnguardedShift
    )));
    let bad_var_rep = catalyze_source(
        "bad_var_shift.rs",
        "pub async fn unsafe_u64_var_shift(x: u64, sh: u32) -> u64 { yield_now().await; if sh < 65 { return x >> sh; } 0 }",
        &CatalyzeOptions::default(),
    );
    assert!(
        bad_var_rep
            .blockers
            .iter()
            .any(|b| b.kind == BlockerKind::UnguardedShift)
    );
    let unknown_src =
        "pub async fn unknown_ty_shift(x: CustomWord) -> u64 { yield_now().await; x >> 32 }";
    assert!(shift_overflow_lines(unknown_src).is_empty());
    let unknown_rep = catalyze_source("unknown_shift.rs", unknown_src, &CatalyzeOptions::default());
    assert!(
        unknown_rep
            .blockers
            .iter()
            .any(|b| b.kind == BlockerKind::UnguardedShift)
    );
}

#[test]
fn v041_zipf_counterfactual_conservation_and_monotonicity() {
    let clean = make_temp_corpus("clean");
    write_src(
        &clean.0,
        "lib.rs",
        "pub fn safe_add(a: u64, b: u64) -> u64 { a.wrapping_add(b) }\npub fn safe_div(a: u64, d: u64) -> u64 { if d == 0 { return 0; } a / d }\n",
    );
    let blocked = make_temp_corpus("blocked");
    write_src(
        &blocked.0,
        "lib.rs",
        "pub fn bad_div_a(a: u64, d: u64) -> u64 { a / d }\npub fn bad_div_b(x: u64, y: u64) -> u64 { x / y }\npub fn bad_shift(x: u64, s: u32) -> u64 { x << s }\n",
    );
    let cfg = ZipfConfig::external_audit();
    let clean_rep = run_zipf_profile(std::slice::from_ref(&clean.0), &cfg).unwrap();
    let combined_rep = run_zipf_profile(&[clean.0.clone(), blocked.0.clone()], &cfg).unwrap();
    assert_7way_conserved(&clean_rep);
    assert_7way_conserved(&combined_rep);
    assert!(combined_rep.total_fns > clean_rep.total_fns);
    assert!(combined_rep.censored_fns > clean_rep.censored_fns);
    assert_ne!(
        clean_rep.total_censored_weight,
        combined_rep.total_censored_weight
    );
    assert_ne!(clean_rep.buckets, combined_rep.buckets);
    for w in combined_rep.buckets.windows(2) {
        assert!(w[0].total_weight >= w[1].total_weight);
    }
    assert!(combined_rep.buckets.iter().any(|b| b.fn_count >= 2));
    for w in combined_rep.tail_files.windows(2) {
        assert!(w[0].wall_us >= w[1].wall_us);
    }
    let text = combined_rep.format_text();
    let md = combined_rep.to_markdown();
    let json = combined_rep.to_json();
    assert!(text.is_ascii() && md.is_ascii() && json.is_ascii());
    assert!(md.contains("Zipfian Blocker Histogram") && json.contains("\"conserved\":true"));
}

#[test]
fn v041_zipf_fail_closed_and_self_profile_zipf_dir() {
    let cfg = ZipfConfig::self_audit();
    assert!(run_zipf_profile(&[], &cfg).is_err());
    assert!(run_zipf_profile(&[PathBuf::from("/nonexistent_v041_zipf_path")], &cfg).is_err());
    let rep = run_zipf_profile(&[workspace_root().join("src/audit/zipf")], &cfg).unwrap();
    assert_7way_conserved(&rep);
    assert!(rep.files_scanned >= 7 && rep.total_fns >= 10 && rep.proven_fns > 0);
}

#[test]
fn law_h12_iter_mut_and_cast_barrier_shift_overflow_precision() {
    let highway_src = r#"
pub fn rotate(lanes: &mut [u64; 4]) {
    for lane in lanes.iter_mut() {
        let half1: u32 = (*lane >> 32) as u32;
        *lane = (half1 as u64) | (*lane << 32);
    }
}
"#;
    assert!(shift_overflow_lines(highway_src).is_empty());

    let barrier_src = r#"
pub fn f(v: UnknownTy, arr: &[u32]) -> u32 {
    let h1: u32 = (v.x >> 32) as u32;
    let h2: u32 = foo(v.x >> 32);
    let h3: u32 = arr[v.x >> 32];
    let h4: u32 = ((v.x >> 32) & 0xffff) as u32;
    h1 ^ h2 ^ h3 ^ h4
}
"#;
    assert!(shift_overflow_lines(barrier_src).is_empty());

    let adapter_src = r#"
pub fn chunks_and_zip(lanes: &mut [u64; 4], other: &[u64; 4]) -> u64 {
    let mut acc = 0u64;
    for chunk in lanes.chunks_exact_mut(2) {
        acc ^= chunk[0] >> 32;
        for lane in chunk.iter_mut().rev() {
            acc ^= *lane >> 32;
        }
    }
    for (a, b) in lanes.iter().copied().zip(other.iter().copied()) {
        acc ^= (a >> 32) ^ (b >> 32);
    }
    for win in other.windows(2) {
        acc ^= win[1] >> 32;
    }
    acc
}
"#;
    assert!(shift_overflow_lines(adapter_src).is_empty());

    let bad_direct = "pub fn bad_direct(y: UnknownTy) -> u32 { let x: u32 = y >> 32; x }";
    let bad_arith = "pub fn bad_arith(y: UnknownTy) -> u32 { let x: u32 = (y >> 32) + 1; x }";
    let bad_iter_mut = "pub fn bad_iter(lanes_u32: &mut [u32; 4]) { for lane in lanes_u32.iter_mut() { let _ = *lane >> 32; } }";
    assert_ne!(shift_overflow_lines(bad_direct).len(), 0);
    assert_ne!(shift_overflow_lines(bad_arith).len(), 0);
    assert_ne!(shift_overflow_lines(bad_iter_mut).len(), 0);
}

#[test]
fn law_h13_tuple_struct_scoped_fields_and_u128_fallback_precision() {
    let valid_siblings = r#"
struct TupleU128(#[doc(hidden)] pub(crate) u128);
struct TuplePair<T>(pub u64, u128, T);
struct NamedU128 { hi: u128 }
struct NamedOther { hi: u64 }

impl TupleU128 {
    fn case_self_tuple0(&self) -> u64 {
        (self.0 >> 64) as u64
    }
}

impl<T> TuplePair<T> {
    fn case_self_tuple1(&self) -> u64 {
        (self.1 >> 64) as u64
    }
}

fn case_param_tuple(x: TupleU128) -> u64 {
    (x.0 >> 64) as u64
}

fn case_param_ref_tuple(x: &TuplePair<u8>) -> u64 {
    (x.1 >> 64) as u64
}

impl NamedU128 {
    fn case_colliding_named_field(&self) -> u64 {
        (self.hi >> 64) as u64
    }
}

fn case_unknown_fn_ret() -> u64 {
    let x = external_returns_u128();
    (x >> 64) as u64
}
"#;
    assert!(shift_overflow_lines(valid_siblings).is_empty());

    let bad_small_u32 =
        "struct SmallU32(u32); impl SmallU32 { fn f(&self) -> u32 { self.0 >> 32 } }";
    let bad_pair_0 = "struct TuplePair(u32, u64); fn f(x: TuplePair) -> u32 { x.0 >> 32 }";
    let bad_pair_1 = "struct TuplePair(u32, u64); fn f(x: TuplePair) -> u64 { x.1 >> 64 }";
    let bad_colliding = "struct NamedU128 { hi: u128 } struct NamedOther { hi: u64 } impl NamedOther { fn f(&self) -> u64 { self.hi >> 64 } }";
    let bad_u128_128 = "struct SmallBitVector(u128); impl SmallBitVector { fn f(&self) -> u128 { self.0 >> 128 } }";
    let bad_unknown_128 = "fn f() -> u128 { let x = ext(); let _ = x >> 128; 0 }";

    assert_ne!(shift_overflow_lines(bad_small_u32).len(), 0);
    assert_ne!(shift_overflow_lines(bad_pair_0).len(), 0);
    assert_ne!(shift_overflow_lines(bad_pair_1).len(), 0);
    assert_ne!(shift_overflow_lines(bad_colliding).len(), 0);
    assert_ne!(shift_overflow_lines(bad_u128_128).len(), 0);
    assert_ne!(shift_overflow_lines(bad_unknown_128).len(), 0);
}

#[test]
fn law_h15_if_match_bool_isolation_and_compound_shift_rhs_precision() {
    let lzma_src = r#"
impl S {
    pub fn f(&mut self, prev_pos: isize) {
        let mut prev_mask = self.prev_mask;
        prev_mask = (prev_mask << 1) | 1;
        prev_mask = if (prev_pos & !3) != 0 {
            0
        } else {
            prev_mask << (prev_pos - 1)
        };
        self.prev_mask = prev_mask;
    }
}
"#;
    assert!(shift_overflow_lines(lzma_src).is_empty());

    let match_guard_src = r#"
pub fn f(x: u32, y: u32) -> u32 {
    let v = match x {
        a if a != 0 => 0u32,
        _ => y,
    };
    v << 1
}
"#;
    assert!(shift_overflow_lines(match_guard_src).is_empty());

    let flacenc_src = r#"
pub trait Bits { const BITS: usize; }
impl Bits for u32 { const BITS: usize = 32; }
pub fn g<T: Bits + Into<u64>>(v: T) -> u64 {
    let mut val: u64 = v.into();
    val <<= 64 - T::BITS;
    let _ = val >> 64 / 2;
    let _ = val << 32 + 0;
    let _ = val << 64 >> 1;
    let _ = val << 64 as usize;
    val
}
"#;
    assert!(shift_overflow_lines(flacenc_src).is_empty());

    let bad_if_annotated = "pub fn f(cond: bool) -> u32 { let x: u32 = if cond { 1u32 } else { 2u32 }; let _ = x << 32; x }";
    let bad_if_inferred = "pub fn f(cond: bool) -> u32 { let x = if cond { 1u32 } else { 2u32 }; let _ = x << 32; x }";
    let bad_suffix = "pub fn f(mut val: u64) -> u64 { val <<= 64u32; val }";
    let bad_underscore_suffix = "pub fn f(mut val: u64) -> u64 { val <<= 64_u32; val }";
    let bad_paren_or = "pub fn f(val: u64) -> u64 { let y = (val << 64) | 1; y }";
    let bad_u32_eof = "pub fn f(val: u32) -> u32 { val >> 32 }";

    assert_ne!(shift_overflow_lines(bad_if_annotated).len(), 0);
    assert_ne!(shift_overflow_lines(bad_if_inferred).len(), 0);
    assert_ne!(shift_overflow_lines(bad_suffix).len(), 0);
    assert_ne!(shift_overflow_lines(bad_underscore_suffix).len(), 0);
    assert_ne!(shift_overflow_lines(bad_paren_or).len(), 0);
    assert_ne!(shift_overflow_lines(bad_u32_eof).len(), 0);
}
