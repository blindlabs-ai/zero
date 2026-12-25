// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Comprehensive law and counterfactual knockout suite for `zero::opt::symplectic_color`
//! and the seamless `zero rattle simd-opt` / `rattle simd-opt` CLI.

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use zero::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x;
use zero::asm::agx::grid_verify::{AGX_GRID_DEFAULT_SEED, verify_agx_grid_full};
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes,
};
use zero::fe::agda::{AgdaCheckOptions, audit_agda_source, check_agda_path};
use zero::fe::parse_rust_module;
use zero::fe::rattle::{lint_rattle_nd_source, rewrite_rattle_source};
use zero::ir::{ArchProfile, BufAccess, BufDecl, ElemTy, Function, Op, ValueDomain};
use zero::opt::symplectic_color::{
    ColorAxis, ColorVec, IsaId, IsaWord, IsaWordBasis, VacuumParetoReport,
    audit_rattle_simd_opt_path, build_commuting_eq8, build_fractal_room_tower,
    color_type_function, is_isotropic_subset, run_vacuum_simd_search, select_8word_basis,
    symplectic_omega, wrap_room_double_usub,
};
use zero::tv::smt2::TvVerdict;

const ZERO_BIN: &str = env!("CARGO_BIN_EXE_zero-cli");
const MANIFEST_DIR: &str = env!("CARGO_MANIFEST_DIR");

fn rattle_path(name: &str) -> PathBuf {
    Path::new(MANIFEST_DIR).join("rattle").join(name)
}

fn load_rattle_module(name: &str) -> zero::ir::RvsdgModule {
    let path = rattle_path(name);
    let raw = fs::read_to_string(&path).expect("read .rt file");
    let (rewritten, stripped) = rewrite_rattle_source(&raw);
    assert!(stripped, "expected #![dialect(Rust)] in {}", path.display());
    parse_rust_module(&rewritten).expect("parse rewritten .rt module")
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_color(rng: &mut u64) -> ColorVec {
    let mut v = [0u64; 8];
    for slot in &mut v {
        *slot = splitmix64(rng) & 0xFF;
    }
    ColorVec(v)
}

fn is_mask_isotropic_ref(omega: &[[i8; 8]; 8], mask: u8) -> bool {
    for i in 0..8usize {
        if (mask & (1u8 << i)) == 0 {
            continue;
        }
        for j in 0..8usize {
            if (mask & (1u8 << j)) == 0 {
                continue;
            }
            if omega[i][j] != 0 {
                return false;
            }
        }
    }
    true
}

fn assert_report_basis_and_frontier_invariants(rep: &VacuumParetoReport) {
    assert_eq!(rep.basis.isa, rep.isa);
    let unique: BTreeSet<IsaWord> = rep.basis.words.iter().copied().collect();
    assert_eq!(
        unique.len(),
        8,
        "basis must have 8 unique words for {}:{}",
        rep.fn_name,
        rep.isa.as_str()
    );
    for w in rep.basis.words {
        assert!(
            w.supported_on(rep.isa),
            "unsupported word {} in basis for {}:{}",
            w.as_str(),
            rep.fn_name,
            rep.isa.as_str()
        );
    }
    assert!(
        !rep.frontier.is_empty(),
        "frontier must be non-empty for {}:{}",
        rep.fn_name,
        rep.isa.as_str()
    );
    for (i, a) in rep.frontier.iter().enumerate() {
        for (j, b) in rep.frontier.iter().enumerate() {
            if i != j {
                assert!(
                    !a.color.dominates(&b.color),
                    "frontier schedule {i} dominates {j} for {}:{} ({:?} vs {:?})",
                    rep.fn_name,
                    rep.isa.as_str(),
                    a.color,
                    b.color
                );
            }
        }
    }
    let min_comm = rep
        .frontier
        .iter()
        .map(|s| s.comm_defect)
        .min()
        .expect("non-empty frontier");
    assert_eq!(
        rep.best_comm_defect, min_comm,
        "best_comm_defect mismatch for {}:{}",
        rep.fn_name,
        rep.isa.as_str()
    );
}

/// Law 1: SplitMix64 sweep over `ColorVec` strict Pareto dominance + counterfactual
/// mutation knockout + improvement on real `rattle/nd_contract.rt` kernels.
#[test]
fn law_1_color_vec_strict_dominance_and_nd_contract_improvement() {
    let mut rng = 0xC010_51AB_2026_0001u64;
    let mut saw_strict = false;
    for _ in 0..256 {
        let a = rand_color(&mut rng);
        let b = rand_color(&mut rng);
        let c = rand_color(&mut rng);
        // Irreflexive.
        assert!(!a.dominates(&a));
        // Asymmetric.
        if a.dominates(&b) {
            saw_strict = true;
            assert!(!b.dominates(&a));
        }
        // Transitive on constructed chain a <= b <= c.
        let mut mid = a;
        let mut hi = a;
        let idx1 = (splitmix64(&mut rng) as usize) % 8;
        let idx2 = (splitmix64(&mut rng) as usize) % 8;
        mid.0[idx1] = mid.0[idx1].saturating_add(1);
        hi.0[idx1] = mid.0[idx1];
        hi.0[idx2] = hi.0[idx2].saturating_add(2);
        assert!(a.dominates(&mid));
        assert!(mid.dominates(&hi));
        assert!(a.dominates(&hi));
        // Counterfactual knockout: degrading one axis of `a` strictly above `mid` breaks dominance.
        let mut broken = a;
        let mut other = (idx1 + 1) % 8;
        if other == idx2 {
            other = (other + 1) % 8;
        }
        broken.0[other] = mid.0[other].saturating_add(1);
        assert_ne!(a.dominates(&mid), broken.dominates(&mid));
        assert!(!broken.dominates(&mid));
        let _ = c;
    }
    assert!(saw_strict || ColorVec::ZERO.dominates(&ColorVec([1; 8])));

    // Real self-hosted CPU contract: every kernel achieves genuine Pareto improvement
    // (lower scalar L1, LaneWaste, PortImbalance, and LatencyDepth with ProofGap=0,
    // without being dominated by baseline).
    let nd_mod = load_rattle_module("nd_contract.rt");
    assert_eq!(nd_mod.functions.len(), 6, "expected 6 fns in nd_contract.rt");
    let mut improved_count = 0usize;
    for func in &nd_mod.functions {
        let rep = run_vacuum_simd_search(func, IsaId::X86_64Avx2, true)
            .expect("vacuum search on nd_contract fn");
        assert_report_basis_and_frontier_invariants(&rep);
        let best = rep
            .frontier
            .iter()
            .find(|s| {
                s.color.get(ColorAxis::ProofGap) == 0
                    && s.color.get(ColorAxis::LaneWaste) < rep.baseline.get(ColorAxis::LaneWaste)
                    && s.color.get(ColorAxis::PortImbalance)
                        < rep.baseline.get(ColorAxis::PortImbalance)
                    && s.color.get(ColorAxis::LatencyDepth)
                        < rep.baseline.get(ColorAxis::LatencyDepth)
                    && s.color.scalar_l1() < rep.baseline.scalar_l1()
                    && !rep.baseline.dominates(&s.color)
            });
        if let Some(s) = best {
            assert_ne!(s.color, rep.baseline);
            improved_count += 1;
        }
    }
    assert_eq!(
        improved_count, 6,
        "expected all 6 nd_contract.rt functions to achieve Pareto improvement over baseline"
    );
}

/// Law 2: Exhaustive skew-symmetry across all 24 * 24 * 6 = 3,456 `(isa, u, v)` triples
/// + exact 2^8 = 256 maximal isotropic subset exhaustion + non-commuting word knockout.
#[test]
fn law_2_symplectic_omega_exact_skew_symmetry_and_isotropic_exhaustion() {
    let mut triples = 0usize;
    for isa in IsaId::ALL {
        for u in IsaWord::ALL {
            assert_eq!(
                symplectic_omega(isa, u, u),
                0,
                "omega(u, u) != 0 for {} on {}",
                u.as_str(),
                isa.as_str()
            );
            for v in IsaWord::ALL {
                let uv = symplectic_omega(isa, u, v);
                let vu = symplectic_omega(isa, v, u);
                assert!(
                    (-1..=1).contains(&uv),
                    "omega out of range [-1, 1]: {uv}"
                );
                assert_eq!(
                    uv,
                    -vu,
                    "skew-symmetry failed for ({}, {}) on {}: uv={uv} vu={vu}",
                    u.as_str(),
                    v.as_str(),
                    isa.as_str()
                );
                triples += 1;
            }
        }
    }
    assert_eq!(triples, 24 * 24 * 6);

    // Full hazard basis containing conflicting pairs on every ISA.
    let hazard_words = [
        IsaWord::ScalarAlu,
        IsaWord::ScalarDivMod,
        IsaWord::VecLoad,
        IsaWord::VecStore,
        IsaWord::TgStore,
        IsaWord::TgBarrier,
        IsaWord::SimdShuffle,
        IsaWord::CtrlBranch,
    ];
    let pure_words = [
        IsaWord::ScalarAlu,
        IsaWord::ScalarMul,
        IsaWord::ScalarCmp,
        IsaWord::BranchlessSelect,
        IsaWord::BarrettShoup,
        IsaWord::VecAdd,
        IsaWord::VecFma,
        IsaWord::FTranscend,
    ];

    for isa in IsaId::ALL {
        let hazard_basis = IsaWordBasis {
            isa,
            words: hazard_words,
            vocab_len: 8,
            coverage_permille: 1000,
        };
        let eq = build_commuting_eq8(&hazard_basis);
        assert_eq!(eq.commuting_pairs + eq.non_commuting_pairs, 28);
        assert!(eq.non_commuting_pairs > 0);
        assert!(is_isotropic_subset(&eq, eq.max_isotropic_mask));

        // Exhaust all 256 subsets and verify exact maximality and lowest-mask tie-break.
        let mut best_dim = 0u8;
        let mut best_mask = 0u8;
        for raw in 0u16..=255 {
            let mask = raw as u8;
            let expected = is_mask_isotropic_ref(&eq.omega_matrix, mask);
            assert_eq!(is_isotropic_subset(&eq, mask), expected);
            if expected {
                let dim = mask.count_ones() as u8;
                if dim > best_dim {
                    best_dim = dim;
                    best_mask = mask;
                }
            }
        }
        assert_eq!(eq.max_isotropic_dim, best_dim);
        assert_eq!(eq.max_isotropic_mask, best_mask);

        // Counterfactual knockout: adding a conflicting non-commuting word (TgBarrier bit 5
        // alongside TgStore bit 4, or CtrlBranch bit 7 alongside TgBarrier bit 5) breaks isotropy.
        let iso_only = 1u8 << 4; // {TgStore}
        assert!(is_isotropic_subset(&eq, iso_only));
        let broken = iso_only | (1u8 << 5); // {TgStore, TgBarrier}
        assert_ne!(
            is_isotropic_subset(&eq, iso_only),
            is_isotropic_subset(&eq, broken),
            "adding non-commuting TgBarrier must flip is_isotropic_subset on {}",
            isa.as_str()
        );
        assert!(!is_isotropic_subset(&eq, broken));

        // Pure commuting basis reaches full Lagrangian dimension 8/8.
        let pure_basis = IsaWordBasis {
            isa,
            words: pure_words,
            vocab_len: 8,
            coverage_permille: 1000,
        };
        let eq_pure = build_commuting_eq8(&pure_basis);
        assert_eq!(eq_pure.non_commuting_pairs, 0);
        assert_eq!(eq_pure.commuting_pairs, 28);
        assert_eq!(eq_pure.max_isotropic_dim, 8);
        assert_ne!(eq_pure.max_isotropic_dim, eq.max_isotropic_dim);
    }

    // Check select_8word_basis uniqueness across empty histograms on all 6 ISAs.
    for isa in IsaId::ALL {
        let basis = select_8word_basis(isa, &[0u32; 24]);
        let uniq: BTreeSet<IsaWord> = basis.words.iter().copied().collect();
        assert_eq!(uniq.len(), 8);
        assert!(basis.words.iter().all(|w| w.supported_on(isa)));
    }
}

/// Law 3: Full 6-ISA audit across BOTH `rattle/nd_contract.rt` (6 CPU fns) and
/// `rattle/gpu_contract.rt` (4 GPU fns) -> 60 `(fn, isa)` reports with real oracle checks.
#[test]
fn law_3_8color_pareto_frontier_dominance_and_self_hosted_rattle_audit() {
    let nd_path = rattle_path("nd_contract.rt");
    let gpu_path = rattle_path("gpu_contract.rt");

    let nd_reps = audit_rattle_simd_opt_path(&nd_path, &IsaId::ALL, true)
        .expect("audit nd_contract.rt across all 6 ISAs");
    let gpu_reps = audit_rattle_simd_opt_path(&gpu_path, &IsaId::ALL, true)
        .expect("audit gpu_contract.rt across all 6 ISAs");

    assert_eq!(nd_reps.len(), 6 * 6, "expected 36 (fn, isa) reports for nd_contract.rt");
    assert_eq!(gpu_reps.len(), 4 * 6, "expected 24 (fn, isa) reports for gpu_contract.rt");
    assert_eq!(nd_reps.len() + gpu_reps.len(), 60);

    let mut cpu_x86_certified = 0usize;
    for r in &nd_reps {
        assert_report_basis_and_frontier_invariants(r);
        if r.isa == IsaId::X86_64Avx2 {
            assert!(
                r.oracle_certified_count >= 1,
                "expected oracle_certified_count >= 1 on x86_64 for {}",
                r.fn_name
            );
            let ok = r.frontier.iter().any(|s| {
                s.color.get(ColorAxis::ProofGap) == 0
                    && s.oracle
                        .as_ref()
                        .is_some_and(|o| o.z3_unsat && o.spills == 0)
            });
            assert!(
                ok,
                "expected z3_unsat=true, spills=0, ProofGap=0 on x86_64 for {}",
                r.fn_name
            );
            cpu_x86_certified += 1;
        }
    }
    assert_eq!(cpu_x86_certified, 6);

    let mut gpu_agx_certified = 0usize;
    let mut gpu_wasm_uncertified = 0usize;
    for r in &gpu_reps {
        assert_report_basis_and_frontier_invariants(r);
        if r.isa == IsaId::AppleAgxG14x {
            assert!(
                r.oracle_certified_count >= 1,
                "expected oracle_certified_count >= 1 on AGX for {}",
                r.fn_name
            );
            let ok = r.frontier.iter().any(|s| {
                s.color.get(ColorAxis::ProofGap) == 0
                    && s.oracle
                        .as_ref()
                        .is_some_and(|o| o.z3_unsat && o.peak_regs <= 30)
            });
            assert!(
                ok,
                "expected z3_unsat=true, peak_regs<=30, ProofGap=0 on AGX for {}",
                r.fn_name
            );
            gpu_agx_certified += 1;
        }
        if r.isa == IsaId::Wasm32Simd128 {
            assert_eq!(
                r.oracle_certified_count, 0,
                "GPU kernel {} must NOT fabricate certification on wasm32-simd128",
                r.fn_name
            );
            for s in &r.frontier {
                if let Some(ref o) = s.oracle {
                    assert!(
                        !o.certified,
                        "GPU kernel {} must report certified=false on wasm32-simd128",
                        r.fn_name
                    );
                }
            }
            gpu_wasm_uncertified += 1;
        }
    }
    assert_eq!(gpu_agx_certified, 4);
    assert_eq!(gpu_wasm_uncertified, 4);
}

/// Law 4: Barrier, branch, division, and alias-store perturbation strictly increases
/// `comm_defect` and separates `ColorVec` across `Divergence` / `LatencyDepth`.
#[test]
fn law_4_counterfactual_barrier_branch_alias_perturbation_breaks_vacuum_commutativity() {
    let clean_src = r#"
pub fn k_clean(inp: &[f32], out: &mut [f32], gid_x: u32) -> f32 {
    let x = inp[gid_x];
    let y = fma(x, x, 1.0);
    out[gid_x] = y;
    y
}
"#;
    let mutated_src = r#"
pub fn k_mutated(inp: &[f32], out: &mut [f32], tid_x: u32, gid_x: u32) -> f32 {
    let x = inp[gid_x];
    let mut y = x;
    if (tid_x & 1u32) == 0u32 {
        tg_store_f32(tid_x, x);
        tg_barrier();
        let z = tg_load_f32(tid_x);
        y = z / (x + 1.0);
    }
    out[gid_x] = y;
    y
}
"#;
    let m_clean = parse_rust_module(clean_src).expect("parse clean kernel");
    let m_mut = parse_rust_module(mutated_src).expect("parse mutated kernel");
    let f_clean = &m_clean.functions[0];
    let f_mut = &m_mut.functions[0];

    let cf_clean = color_type_function(f_clean, IsaId::AppleAgxG14x);
    let cf_mut = color_type_function(f_mut, IsaId::AppleAgxG14x);
    let t_clean = build_fractal_room_tower(&cf_clean);
    let t_mut = build_fractal_room_tower(&cf_mut);

    // Exact seam conservation across the 4 fractal room levels.
    let sum_clean: u64 = t_clean.rooms.iter().map(|r| r.seam_defect).sum();
    let sum_mut: u64 = t_mut.rooms.iter().map(|r| r.seam_defect).sum();
    assert_eq!(t_clean.total_seam_defect, sum_clean);
    assert_eq!(t_mut.total_seam_defect, sum_mut);

    // Double u-sub wrapping with a conflicting outer TgBarrier increases defect.
    let (wrapped_defect, preserves_iso) =
        wrap_room_double_usub(&t_mut, IsaWord::TgBarrier, zero::opt::symplectic_color::RoomLevel::Tile2);
    assert!(!preserves_iso);
    assert!(wrapped_defect >= t_mut.rooms[0].seam_defect);

    let rep_clean = run_vacuum_simd_search(f_clean, IsaId::AppleAgxG14x, false)
        .expect("vacuum search clean");
    let rep_mut = run_vacuum_simd_search(f_mut, IsaId::AppleAgxG14x, false)
        .expect("vacuum search mutated");

    assert_ne!(
        rep_mut.best_comm_defect, rep_clean.best_comm_defect,
        "barrier+branch perturbation must change best_comm_defect"
    );
    assert!(
        rep_mut.best_comm_defect > rep_clean.best_comm_defect,
        "expected comm_defect(mut)={} > comm_defect(clean)={}",
        rep_mut.best_comm_defect,
        rep_clean.best_comm_defect
    );
    assert_ne!(
        cf_mut.total_color.get(ColorAxis::Divergence),
        cf_clean.total_color.get(ColorAxis::Divergence),
        "branch+barrier must separate Divergence axis"
    );
    assert!(
        cf_mut.total_color.get(ColorAxis::LatencyDepth)
            > cf_clean.total_color.get(ColorAxis::LatencyDepth),
        "branch+barrier+div must strictly increase LatencyDepth"
    );
}

/// Law 5: Live Z3 machine-byte mutation knockout (`UNSAT -> SAT` / `Ok -> Err`).
/// Mutates 1 live emitted machine byte on BOTH a certified CPU kernel (`x86_64`)
/// and a certified GPU kernel (`AppleAgxG14x`) and proves verification flips.
#[test]
fn law_5_live_z3_machine_byte_mutation_knockout() {
    // 5a: CPU x86_64 `add_mod_branchless` from rattle/nd_contract.rt.
    let nd_mod = load_rattle_module("nd_contract.rt");
    let add_mod = nd_mod
        .functions
        .iter()
        .find(|f| f.name == "add_mod_branchless")
        .expect("add_mod_branchless in nd_contract.rt");

    let mut bundle =
        compile_and_verify_function(add_mod, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile add_mod_branchless x86_64");
    let baseline = verify_x86_bundle_bytes(&mut bundle, 15_000).expect("baseline Z3 verify");
    assert_eq!(baseline.verdict, TvVerdict::ProvenEquivalent);

    let mut mutated_flipped = false;
    let code_len = match &bundle.artifact {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => {
            c.witness.layout.code_len.min(c.code_bytes.len())
        }
        _ => panic!("expected x86 artifact"),
    };
    assert!(code_len > 0, "expected non-empty x86 code section");
    // Flip a byte inside the live emitted body and confirm Z3 rejects the mutation.
    for offset in [0usize, code_len / 2, code_len - 1] {
        let mut tampered = bundle.clone();
        match &mut tampered.artifact {
            CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => {
                c.code_bytes[offset] ^= 0x01;
            }
            _ => unreachable!(),
        }
        let check = verify_x86_bundle_bytes(&mut tampered, 15_000);
        let still_equiv = matches!(
            check,
            Ok(ref r) if matches!(r.verdict, TvVerdict::ProvenEquivalent)
        );
        if !still_equiv {
            mutated_flipped = true;
            assert_ne!(still_equiv, true);
            break;
        }
    }
    assert!(mutated_flipped, "x86 machine-byte mutation must flip Z3 UNSAT -> FAIL/SAT");

    // 5b: GPU AGX `gpu_loop_scan_u32` from rattle/gpu_contract.rt.
    let gpu_raw = fs::read(rattle_path("gpu_contract.rt")).expect("read gpu_contract.rt bytes");
    let gpu_mod = load_rattle_module("gpu_contract.rt");
    let loop_fn = gpu_mod
        .functions
        .iter()
        .find(|f| f.name == "gpu_loop_scan_u32")
        .expect("gpu_loop_scan_u32 in gpu_contract.rt");

    let mut art = compile_grid_rvsdg_to_agx_g14x(loop_fn).expect("compile gpu_loop_scan_u32 AGX");
    let base_rec = verify_agx_grid_full(loop_fn, &art, &gpu_raw, AGX_GRID_DEFAULT_SEED, true)
        .expect("baseline AGX Z3 verify");
    assert!(base_rec.z3_icf, "expected baseline AGX z3_icf=true");

    let agx_len = art.agx_code.len();
    assert!(agx_len >= 4, "expected non-empty AGX instruction stream");
    art.agx_code[0] ^= 0x01;
    let tampered_rec = verify_agx_grid_full(loop_fn, &art, &gpu_raw, AGX_GRID_DEFAULT_SEED, true);
    let tampered_ok = tampered_rec.is_ok_and(|r| r.z3_icf);
    assert_ne!(
        base_rec.z3_icf, tampered_ok,
        "AGX instruction byte mutation must flip Z3 certification from true to false"
    );
    assert!(!tampered_ok);
}

/// Law 6: Live subprocess verification for `rattle simd-opt` (`argv[0]="rattle"`) and
/// `zero rattle simd-opt`, including fail-closed exits on unknown/empty ISAs and bad flags.
#[test]
fn law_6_live_rattle_simd_opt_cli_and_argv0_subprocess() {
    let gpu_rt = rattle_path("gpu_contract.rt");
    let nd_rt = rattle_path("nd_contract.rt");

    // (a) `rattle simd-opt rattle/gpu_contract.rt --isa agx --json`
    let gpu_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "simd-opt",
            gpu_rt.to_str().expect("utf8"),
            "--isa",
            "agx",
            "--json",
        ])
        .output()
        .expect("run rattle simd-opt gpu --isa agx --json");
    let g_stdout = String::from_utf8_lossy(&gpu_out.stdout);
    let g_stderr = String::from_utf8_lossy(&gpu_out.stderr);
    assert!(
        gpu_out.status.success(),
        "gpu simd-opt failed:\nstdout={g_stdout}\nstderr={g_stderr}"
    );
    assert!(g_stdout.trim().starts_with('[') && g_stdout.trim().ends_with(']'));
    assert!(g_stdout.is_ascii(), "JSON output must be 7-bit ASCII");
    assert!(g_stdout.contains("\"z3_certified\":true"), "stdout={g_stdout}");
    assert!(g_stdout.contains("apple-agx-g14x"), "stdout={g_stdout}");
    for fn_name in [
        "gpu_rmsnorm_step_f32",
        "gpu_softmax_scale_f32",
        "gpu_atomic_hist_u32",
        "gpu_loop_scan_u32",
    ] {
        assert!(g_stdout.contains(fn_name), "missing {fn_name} in {g_stdout}");
    }

    // (b) `rattle simd-opt rattle/nd_contract.rt --isa x86_64`
    let nd_out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args(["simd-opt", nd_rt.to_str().expect("utf8"), "--isa", "x86_64"])
        .output()
        .expect("run rattle simd-opt nd --isa x86_64");
    let n_stdout = String::from_utf8_lossy(&nd_out.stdout);
    let n_stderr = String::from_utf8_lossy(&nd_out.stderr);
    assert!(
        nd_out.status.success(),
        "nd simd-opt failed:\nstdout={n_stdout}\nstderr={n_stderr}"
    );
    assert!(n_stdout.is_ascii(), "text output must be 7-bit ASCII");
    assert!(n_stdout.contains("VACUUM_OPT"), "stdout={n_stdout}");
    assert!(n_stdout.contains("x86_64-avx2"), "stdout={n_stdout}");
    assert!(n_stdout.contains("z3_certified=true"), "stdout={n_stdout}");
    for fn_name in [
        "select_spill_free_width",
        "add_mod_branchless",
        "sub_mod_branchless",
        "mulhi_u64",
        "shoup_mul_mod_step",
        "eq_mask_u64x4",
    ] {
        assert!(n_stdout.contains(fn_name), "missing {fn_name} in {n_stdout}");
    }

    // (c) `zero rattle simd-opt rattle/nd_contract.rt --isa x86_64,wasm32 --no-tv --json`
    let multi_out = Command::new(ZERO_BIN)
        .args([
            "rattle",
            "simd-opt",
            nd_rt.to_str().expect("utf8"),
            "--isa",
            "x86_64,wasm32",
            "--no-tv",
            "--json",
        ])
        .output()
        .expect("run zero rattle simd-opt multi-isa");
    let m_stdout = String::from_utf8_lossy(&multi_out.stdout);
    let m_stderr = String::from_utf8_lossy(&multi_out.stderr);
    assert!(
        multi_out.status.success(),
        "multi-isa simd-opt failed:\nstdout={m_stdout}\nstderr={m_stderr}"
    );
    assert!(m_stdout.contains("x86_64-avx2"), "stdout={m_stdout}");
    assert!(m_stdout.contains("wasm32-simd128"), "stdout={m_stdout}");
    assert_eq!(m_stdout.matches("\"fn\":").count(), 12, "stdout={m_stdout}");

    // (d) Fail-closed checks: unknown ISA, trailing comma, --isa on prove, missing path.
    let bad_isa = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args(["simd-opt", gpu_rt.to_str().expect("utf8"), "--isa", "bogus"])
        .output()
        .expect("run rattle simd-opt --isa bogus");
    assert!(!bad_isa.status.success(), "unknown --isa must fail closed");
    assert!(
        String::from_utf8_lossy(&bad_isa.stderr).contains("unknown ISA"),
        "stderr={}",
        String::from_utf8_lossy(&bad_isa.stderr)
    );

    let trailing_comma = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args(["simd-opt", nd_rt.to_str().expect("utf8"), "--isa", "x86_64,"])
        .output()
        .expect("run rattle simd-opt --isa x86_64,");
    assert!(!trailing_comma.status.success(), "empty ISA entry must fail closed");

    let isa_on_prove = Command::new(ZERO_BIN)
        .args([
            "rattle",
            "prove",
            nd_rt.to_str().expect("utf8"),
            "--isa",
            "x86_64",
        ])
        .output()
        .expect("run zero rattle prove --isa");
    assert!(!isa_on_prove.status.success(), "--isa on prove must fail closed");

    let missing_path = Command::new(ZERO_BIN)
        .args(["rattle", "simd-opt"])
        .output()
        .expect("run zero rattle simd-opt without path");
    assert!(!missing_path.status.success(), "missing path must fail closed");
}

/// Law 7: Alias-zone collision counterfactual in vacuum search.
/// Two 2-buffer RVSDG functions differing ONLY in `alias_group` (`0` vs `1` disjoint
/// vs `0` vs `0` colliding with `Op::Store`) must separate `best_comm_defect` and
/// preserve exact 4-level fractal-room seam conservation.
#[test]
fn law_alias_zone_same_group_vs_disjoint_vacuum_knockout() {
    let mk_two_buf_fn = |name: &str, grp1: u16| {
        let mut f = Function::new(name);
        let idx = f.add_param("idx", ElemTy::I64, ValueDomain::range(0, 63));
        let val = f.add_param("val", ElemTy::I64, ValueDomain::top());
        let b0 = f.add_buf(BufDecl {
            id: 0,
            name: "dst0".to_owned(),
            access: BufAccess::MutNoAlias,
            elem_ty: ElemTy::I64,
            lanes: 1,
            static_len: Some(64),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: 0,
        });
        let b1 = f.add_buf(BufDecl {
            id: 1,
            name: "dst1".to_owned(),
            access: BufAccess::MutNoAlias,
            elem_ty: ElemTy::I64,
            lanes: 1,
            static_len: Some(64),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: grp1,
        });
        let r = f.root_region;
        let m0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
        let s1 = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem: m0,
                buf: b0,
                idx,
                val,
            },
        );
        let s2 = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem: s1,
                buf: b1,
                idx,
                val,
            },
        );
        f.set_results(r, vec![s2]);
        f
    };

    let f_disjoint = mk_two_buf_fn("alias_disjoint", 1);
    let f_collide = mk_two_buf_fn("alias_collide", 0);

    let rep_disjoint = run_vacuum_simd_search(&f_disjoint, IsaId::X86_64Avx2, false)
        .expect("vacuum search disjoint alias");
    let rep_collide = run_vacuum_simd_search(&f_collide, IsaId::X86_64Avx2, false)
        .expect("vacuum search colliding alias");

    for rep in [&rep_disjoint, &rep_collide] {
        for sched in &rep.frontier {
            let seam_sum: u64 = sched.room_tower.rooms.iter().map(|r| r.seam_defect).sum();
            assert_eq!(sched.room_tower.total_seam_defect, seam_sum);
        }
    }

    assert_ne!(
        rep_collide.best_comm_defect, rep_disjoint.best_comm_defect,
        "colliding alias_group must change best_comm_defect"
    );
    assert!(
        rep_collide.best_comm_defect > rep_disjoint.best_comm_defect,
        "expected colliding comm_defect={} > disjoint comm_defect={}",
        rep_collide.best_comm_defect,
        rep_disjoint.best_comm_defect
    );
}

/// Law 8: Live `rattle simd-opt` basin16 `.agda` + `.rt` emission verified under
/// live `Agda 2.8.0 --cubical --safe --guardedness` and `lint_rattle_nd_source`,
/// plus fail-closed rejection on explicit single-ISA Z3 request (`--isa wasm32` on GPU `.rt`).
#[test]
fn law_live_rattle_simd_opt_basin16_agda_and_single_isa_fail_closed() {
    let nd_rt = rattle_path("nd_contract.rt");
    let gpu_rt = rattle_path("gpu_contract.rt");
    let tmp = std::env::temp_dir().join(format!(
        "zero_s4_r3_basin16_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir tmp basin16 dir");
    let agda_out = tmp.join("NdContractBasin.agda");
    let rt_out = tmp.join("nd_contract_basin.rt");

    // (a) Live subprocess emitting basin16 .agda + .rt + JSON telemetry.
    let out = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "simd-opt",
            nd_rt.to_str().expect("utf8"),
            "--isa",
            "x86_64",
            "--emit-basin-agda",
            agda_out.to_str().expect("utf8"),
            "--emit-basin-rattle",
            rt_out.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run rattle simd-opt --emit-basin-*");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "basin16 simd-opt failed:\nstdout={stdout}\nstderr={stderr}"
    );
    assert!(stdout.trim().starts_with('[') && stdout.trim().ends_with(']'));
    for key in ["\"basin_ball_ok\"", "\"strang_8_7\"", "\"top_word\""] {
        assert!(stdout.contains(key), "missing {key} in json: {stdout}");
    }

    let agda_src = fs::read_to_string(&agda_out).expect("read emitted .agda");
    let rt_src = fs::read_to_string(&rt_out).expect("read emitted .rt");
    assert!(agda_src.is_ascii() && rt_src.is_ascii());
    assert!(
        agda_src.contains("certifiedBasin : Basin16Cert"),
        "missing certifiedBasin : Basin16Cert in {agda_src}"
    );
    assert!(
        agda_src.contains("ballLeBase"),
        "missing ballLeBase in {agda_src}"
    );
    assert!(
        audit_agda_source(agda_out.clone(), agda_src.as_bytes(), true, None)
            .violations
            .is_empty(),
        "emitted .agda failed source audit"
    );
    let agda_res = check_agda_path(
        &agda_out,
        &AgdaCheckOptions {
            use_cache: false,
            cache_dir: None,
            jobs: 1,
            require_safe_options: true,
            max_file_bytes: None,
        },
    )
    .expect("live Agda 2.8.0 --cubical --safe --guardedness check");
    assert_eq!(agda_res.modules_checked, 1);

    let rt_findings = lint_rattle_nd_source("nd_contract_basin.rt", &rt_src);
    assert!(
        rt_findings.is_empty(),
        "expected 0 rattle_nd_lint findings, got: {rt_findings:?}"
    );
    let _ = fs::remove_dir_all(&tmp);

    // (b) Explicit single-ISA Z3 request on GPU contract with `--isa wasm32` must fail closed.
    let wasm_gpu = Command::new(ZERO_BIN)
        .arg0("rattle")
        .args([
            "simd-opt",
            gpu_rt.to_str().expect("utf8"),
            "--isa",
            "wasm32",
        ])
        .output()
        .expect("run rattle simd-opt gpu --isa wasm32");
    assert!(
        !wasm_gpu.status.success(),
        "rattle simd-opt gpu_contract.rt --isa wasm32 MUST fail closed!\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&wasm_gpu.stdout),
        String::from_utf8_lossy(&wasm_gpu.stderr)
    );
}
