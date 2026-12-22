// Copyright 2026 BlindLabs
//! `[ADM]` Rust Laws for First-Class Cubical Agda integration in `zero::fe::agda`:
//! 1. Fail-closed static soundness/hygiene gate + negative escape knockouts.
//! 2. Parallel Kahn-DAG Merkle caching + transitive dependency invalidation knockout.
//! 3. Portable `agda.lock` generation, verification, and 1-byte drift knockout.
//! 4. `--interaction-json` kernel normal-form evaluation & extraction drift knockout.
//! 5. Direct Cubical Agda -> RVSDG -> x86-64 / ARM64 / Apple Metal 4 / Wasm32 compilation
//!    with Agda-to-RVSDG oracle parity, Z3 `QF_BV` TV, and `ZICF0001` tamper knockout.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::icf_cli::verify_icf_bytes;
use zero::cli::{CompileTarget, compile_and_verify_function};
use zero::fe::agda::{
    AgdaCheckOptions, audit_agda_source, build_agda_merkle_dag, build_agda_scc_condensation,
    check_agda_path, compute_interface_quotient, eval_agda_expr, extract_agda_expr,
    extract_agda_path_laws, lock_agda_dir, lower_agda_file_to_rvsdg, parse_agda_meta,
    saturate_rvsdg_with_agda_laws, verify_agda_lock, verify_agda_rvsdg_oracle_parity,
};
use zero::ir::ArchProfile;
use zero::tv::arm64_machine::Arm64Machine;
use zero::tv::metal_machine::{MetalGpuMachine, TG_SRAM_BYTES, decode_zmtl_container};
use zero::tv::universal_compiler::{certify_rvsdg_all_targets, eval_rvsdg_scalar_i64};
use zero::tv::wasm32_machine::{Wasm32Machine, WasmVal, decode_wasm_ops};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "zero_agda_fc_test_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("mkdir scratch");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn manifest_agda_file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("agda")
        .join(name)
}

#[test]
fn agda_hygiene_fail_closed_and_escape_knockouts() {
    let p = manifest_agda_file("ZeroAgdaFirstClassQuotient.agda");
    let raw = fs::read(&p).expect("read ZeroAgdaFirstClassQuotient.agda");
    let clean = audit_agda_source(p.clone(), &raw, true, Some(40_960));
    assert!(
        clean.violations.is_empty(),
        "clean 21st Agda proof must have 0 violations: {:?}",
        clean.violations
    );
    assert!(clean.meta.theorem_count >= 6);

    let base_src = String::from_utf8(raw).expect("ascii");
    for (label, bad_line) in [
        ("postulate", "\npostulate badAx : Set\n"),
        ("interactive_hole", "\nbadHole : Nat\nbadHole = {! !}\n"),
        ("question_hole", "\nbadQ : Nat\nbadQ = ?\n"),
        ("terminating_pragma", "\n{-# TERMINATING #-}\n"),
        ("type_in_type", "{-# OPTIONS --type-in-type #-}\n"),
        ("trust_me", "\nbadT = primTrustMe\n"),
    ] {
        let mut mutated = base_src.clone();
        mutated.push_str(bad_line);
        let res = audit_agda_source(p.clone(), mutated.as_bytes(), true, None);
        assert!(
            !res.violations.is_empty(),
            "knockout {label} MUST be rejected fail-closed"
        );
    }

    // Non-ASCII byte knockout
    let mut non_ascii = base_src.into_bytes();
    non_ascii.push(0xE2);
    let na_res = audit_agda_source(p, &non_ascii, true, None);
    assert!(!na_res.violations.is_empty(), "non-ASCII byte MUST fail");
}

#[test]
fn agda_merkle_dag_warm_cache_and_transitive_invalidation_knockout() {
    let ws = ScratchDir::new("dag");
    let cache = ScratchDir::new("cache");
    let base_p = ws.path().join("BaseMod.agda");
    let derived_p = ws.path().join("DerivedMod.agda");

    let base_v1 = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module BaseMod where
open import Agda.Builtin.Nat using (Nat; _+_)
inc1 : Nat -> Nat
inc1 n = n + 1
";
    let derived_src = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module DerivedMod where
open import Agda.Builtin.Nat using (Nat; _+_)
open import BaseMod using (inc1)
inc2 : Nat -> Nat
inc2 n = inc1 (inc1 n)
";
    fs::write(&base_p, base_v1).expect("write BaseMod");
    fs::write(&derived_p, derived_src).expect("write DerivedMod");

    let opts = AgdaCheckOptions {
        use_cache: true,
        cache_dir: Some(cache.path().to_path_buf()),
        jobs: 2,
        require_safe_options: true,
        max_file_bytes: Some(40_960),
    };

    // 1. Cold check: 2 waves, 0 cache hits, 2 cold checks, 0 .agdai left in ws
    let r1 = check_agda_path(ws.path(), &opts).expect("cold check");
    assert_eq!(r1.modules_checked, 2);
    assert_eq!(r1.wave_count, 2);
    assert_eq!(r1.cache_hits, 0);
    assert_eq!(r1.cold_checked, 2);
    assert!(
        fs::read_dir(ws.path())
            .expect("rd")
            .flatten()
            .all(|e| e.path().extension().and_then(|s| s.to_str()) != Some("agdai")),
        "zero .agdai files may pollute the source directory"
    );

    // 2. Warm check: 2 cache hits, 0 cold checks
    let r2 = check_agda_path(ws.path(), &opts).expect("warm check");
    assert_eq!(r2.cache_hits, 2);
    assert_eq!(r2.cold_checked, 0);
    let derived_key_v1 = r2
        .files
        .iter()
        .find(|f| f.module_name == "DerivedMod")
        .expect("DerivedMod")
        .merkle_key
        .clone();

    // 3. Counterfactual Knockout: mutate ONLY BaseMod.agda -> DerivedMod's Merkle key MUST change!
    let base_v2 = base_v1.replace("n + 1", "n + 2");
    fs::write(&base_p, base_v2).expect("mutate BaseMod");
    let r3 = check_agda_path(ws.path(), &opts).expect("post-mutation check");
    assert_eq!(r3.cache_hits, 0);
    assert_eq!(r3.cold_checked, 2);
    let derived_key_v2 = r3
        .files
        .iter()
        .find(|f| f.module_name == "DerivedMod")
        .expect("DerivedMod")
        .merkle_key
        .clone();
    assert_ne!(
        derived_key_v1, derived_key_v2,
        "transitive dependency mutation MUST invalidate DerivedMod Merkle key"
    );

    // 4. Import cycle detection knockout
    let m_a = parse_agda_meta(
        PathBuf::from("CycA.agda"),
        b"{-# OPTIONS --cubical --safe --guardedness #-}\nmodule CycA where\nopen import CycB\n",
    );
    let m_b = parse_agda_meta(
        PathBuf::from("CycB.agda"),
        b"{-# OPTIONS --cubical --safe --guardedness #-}\nmodule CycB where\nopen import CycA\n",
    );
    assert!(
        build_agda_merkle_dag(vec![m_a, m_b], "Agda 2.8", "--cubical --safe").is_err(),
        "cyclic local Agda imports MUST fail closed"
    );
}

#[test]
fn agda_portable_lockfile_and_drift_knockout() {
    let ws = ScratchDir::new("lock");
    let cache = ScratchDir::new("lock_cache");
    let agda_dir = ws.path().join("agda");
    fs::create_dir_all(&agda_dir).expect("mkdir agda");
    let src_p = agda_dir.join("LockSample.agda");
    let lock_p = ws.path().join("agda.lock");
    let src = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module LockSample where
open import Agda.Builtin.Nat using (Nat; _+_)
f : Nat -> Nat
f n = n + 7
";
    fs::write(&src_p, src).expect("write LockSample");
    let opts = AgdaCheckOptions {
        use_cache: true,
        cache_dir: Some(cache.path().to_path_buf()),
        jobs: 2,
        require_safe_options: true,
        max_file_bytes: None,
    };

    let locked = lock_agda_dir(&agda_dir, &lock_p, &opts).expect("lock_agda_dir");
    assert_eq!(locked.entries.len(), 1);
    let verified = verify_agda_lock(&agda_dir, &lock_p, &opts).expect("verify_agda_lock");
    assert_eq!(verified.check_report.cache_hits, 1);

    // Mutate 1 byte -> verify_agda_lock MUST fail closed
    fs::write(&src_p, src.replace("n + 7", "n + 8")).expect("mutate LockSample");
    assert!(
        verify_agda_lock(&agda_dir, &lock_p, &opts).is_err(),
        "drifted module MUST fail verify_agda_lock"
    );
}

#[test]
fn agda_eval_extract_and_native_multi_target_compilation_single_axiom() {
    let agda_file = manifest_agda_file("ZeroAgdaFirstClassQuotient.agda");
    let out_dir = ScratchDir::new("extract");

    // 1. Live Agda kernel normal-form evaluation
    let nf = eval_agda_expr(&agda_file, "agdaKernelMix 7 11").expect("eval agdaKernelMix 7 11");
    assert_eq!(nf.trim(), "235");

    // 2. Generalized extraction + --check + drift knockout
    let out_txt = out_dir.path().join("extracted_val.txt");
    let rec = extract_agda_expr(&agda_file, "agdaKernelMix 7 11", &out_txt, false)
        .expect("extract write");
    assert!(rec.updated);
    let rec_chk = extract_agda_expr(&agda_file, "agdaKernelMix 7 11", &out_txt, true)
        .expect("extract check");
    assert!(!rec_chk.updated);
    fs::write(&out_txt, "999").expect("tamper extracted");
    assert!(
        extract_agda_expr(&agda_file, "agdaKernelMix 7 11", &out_txt, true).is_err(),
        "drifted extracted artifact MUST fail --check"
    );

    // 3. Direct Cubical Agda -> RVSDG lowering + live Agda/RVSDG oracle parity
    let opts = AgdaCheckOptions::default();
    let (module, infos) =
        lower_agda_file_to_rvsdg(&agda_file, Some("agdaKernelMix"), &opts).expect("lower agda");
    assert_eq!(infos.len(), 1);
    assert_eq!(infos[0].name, "agdaKernelMix");
    let func = &module.functions[0];
    for (a, b) in [(0u64, 0u64), (7, 11), (19, 23)] {
        let got = verify_agda_rvsdg_oracle_parity(&agda_file, func, &[a, b])
            .expect("agda == rvsdg oracle parity");
        let expected = (a + b) * (a + 3) + (b * 5);
        assert_eq!(got, expected);
    }

    // 4. Native x86-64 ELF64 compilation through zero-opt + zero-asm + zero-tcb
    let x86_bundle =
        compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("x86-64 compile from Cubical Agda");
    assert_eq!(x86_bundle.opt.reg_map.spills, 0);

    // 5. Native ARM64 Mach-O + Apple Metal 4 ZMTL0001 + Wasm32 .wasm with live Z3 TV + ZICF0001
    let raw_src = fs::read(&agda_file).expect("read agda src");
    let bundle = certify_rvsdg_all_targets(func, &raw_src)
        .expect("certify Cubical Agda kernel on ARM64 + Metal 4 + Wasm32");

    // Verify all 3 containers carry valid ZICF0001 certificates bound to the Agda source bytes
    assert!(verify_icf_bytes(&bundle.arm64_macho_bundled, Some(&raw_src)).is_ok());
    assert!(verify_icf_bytes(&bundle.metal_zmtl_bundled, Some(&raw_src)).is_ok());
    assert!(verify_icf_bytes(&bundle.wasm32_bundled, Some(&raw_src)).is_ok());

    // Live machine-model execution parity: Agda == RVSDG == ARM64 == Metal mod 2^32 == Wasm32
    let zmtl_len = bundle.metal_zmtl_bundled.len() - 146 - 8;
    let (_, metal_ops) =
        decode_zmtl_container(&bundle.metal_zmtl_bundled[..zmtl_len]).expect("decode zmtl");
    let wasm_ops = decode_wasm_ops(&bundle.wasm32_ops_raw).expect("decode wasm ops");
    for (a, b) in [(7u64, 11u64), (19, 23), (1234, 5678)] {
        let spec = eval_rvsdg_scalar_i64(func, &[a, b]).expect("rvsdg eval");
        let mut arm = Arm64Machine::new(0x1000, 0x0010_0000);
        arm.load_code(0x1000, &bundle.arm64_code);
        arm.x[0] = a;
        arm.x[1] = b;
        arm.run(128).expect("arm64 run");
        assert_eq!(arm.x[0], spec, "ARM64 != Agda/RVSDG for ({a}, {b})");

        let mut mtl = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("metal init");
        for lane in 0..32 {
            mtl.r_i32[lane][0] = a as i32;
            mtl.r_i32[lane][1] = b as i32;
        }
        mtl.run(&metal_ops, 128).expect("metal run");
        assert_eq!(
            mtl.r_i32[0][0] as u32, spec as u32,
            "Metal 4 != Agda/RVSDG mod 2^32 for ({a}, {b})"
        );

        let mut locals = vec![WasmVal::I64(a as i64), WasmVal::I64(b as i64)];
        locals.resize(32, WasmVal::I64(0));
        let mut wm = Wasm32Machine::new(1, 16, locals).expect("wasm32 init");
        assert_eq!(
            wm.run(&wasm_ops, 256).expect("wasm32 run").1,
            Some(WasmVal::I64(spec as i64)),
            "Wasm32 != Agda/RVSDG for ({a}, {b})"
        );
    }

    // Counterfactual 1-bit tamper knockout on Agda-compiled ARM64 Mach-O ZICF0001
    let mut tampered = bundle.arm64_macho_bundled.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    assert!(
        verify_icf_bytes(&tampered, Some(&raw_src)).is_err(),
        "1-bit tamper on Agda-compiled Mach-O ZICF0001 MUST fail closed"
    );
}

#[test]
fn agda_early_cutoff_proof_body_vs_comp_body_knockout() {
    let ws = ScratchDir::new("cutoff");
    let cache = ScratchDir::new("cutoff_cache");
    let base_p = ws.path().join("CutoffBase.agda");
    let down_p = ws.path().join("CutoffDown.agda");

    let base_v1 = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module CutoffBase where
open import Agda.Builtin.Nat using (Nat; _+_)
open import Agda.Builtin.Cubical.Path using (PathP)
_===_ : {A : Set} -> A -> A -> Set
_===_ {A} x y = PathP (\\ _ -> A) x y
f : Nat -> Nat
f n = n + 1
thm-f0 : f 0 === 1
thm-f0 = \\ _ -> 1
";
    let down_src = "\
{-# OPTIONS --cubical --safe --guardedness #-}
module CutoffDown where
open import Agda.Builtin.Nat using (Nat; _+_)
open import CutoffBase using (f)
g : Nat -> Nat
g n = f n + 2
";
    fs::write(&base_p, base_v1).expect("write CutoffBase");
    fs::write(&down_p, down_src).expect("write CutoffDown");

    let opts = AgdaCheckOptions {
        use_cache: true,
        cache_dir: Some(cache.path().to_path_buf()),
        jobs: 2,
        require_safe_options: true,
        max_file_bytes: Some(40_960),
    };

    let r1 = check_agda_path(ws.path(), &opts).expect("cold check");
    assert_eq!((r1.cold_checked, r1.cache_hits), (2, 0));

    // Edit ONLY the proof body + comments of `thm-f0`: interface_sha256 MUST stay identical,
    // so CutoffBase re-checks cold (1) and CutoffDown hits Early-Cutoff cache (1)!
    let base_proof_edit = base_v1.replace(
        "thm-f0 = \\ _ -> 1",
        "-- rewritten proof body\nthm-f0 = \\ _ -> f 0",
    );
    assert_eq!(
        compute_interface_quotient(base_v1).interface_sha256,
        compute_interface_quotient(&base_proof_edit).interface_sha256,
        "proof-body edit MUST preserve exported interface quotient"
    );
    fs::write(&base_p, &base_proof_edit).expect("write proof edit");
    let r2 = check_agda_path(ws.path(), &opts).expect("early-cutoff check");
    assert_eq!(r2.cold_checked, 1, "only CutoffBase should cold-recheck");
    assert_eq!(
        r2.cache_hits, 1,
        "CutoffDown MUST score an Early-Cutoff cache hit (0 cascade)"
    );

    // Soundness Knockout: editing computational body `n + 1` -> `n + 2` MUST invalidate CutoffDown!
    let base_comp_edit = base_proof_edit.replace("f n = n + 1", "f n = n + 2").replace("thm-f0 : f 0 === 1", "thm-f0 : f 0 === 2").replace("thm-f0 = \\ _ -> f 0", "thm-f0 = \\ _ -> 2");
    assert_ne!(
        compute_interface_quotient(&base_proof_edit).interface_sha256,
        compute_interface_quotient(&base_comp_edit).interface_sha256,
        "computational body edit MUST change exported interface quotient"
    );
    fs::write(&base_p, &base_comp_edit).expect("write comp edit");
    let r3 = check_agda_path(ws.path(), &opts).expect("post-comp-edit check");
    assert_eq!(
        (r3.cold_checked, r3.cache_hits),
        (2, 0),
        "computational change MUST invalidate downstream CutoffDown"
    );
}

#[test]
fn agda_tarjan_scc_cyclic_condensation_surpasses_dag() {
    let m_a = parse_agda_meta(
        PathBuf::from("MutA.agda"),
        b"{-# OPTIONS --cubical --safe --guardedness #-}\nmodule MutA where\nopen import MutB\n",
    );
    let m_b = parse_agda_meta(
        PathBuf::from("MutB.agda"),
        b"{-# OPTIONS --cubical --safe --guardedness #-}\nmodule MutB where\nopen import MutA\n",
    );
    let m_c = parse_agda_meta(
        PathBuf::from("Consumer.agda"),
        b"{-# OPTIONS --cubical --safe --guardedness #-}\nmodule Consumer where\nopen import MutA\n",
    );
    let mut ifaces = std::collections::BTreeMap::new();
    ifaces.insert("MutA".to_owned(), m_a.source_sha256.clone());
    ifaces.insert("MutB".to_owned(), m_b.source_sha256.clone());
    ifaces.insert("Consumer".to_owned(), m_c.source_sha256.clone());

    let sccs = build_agda_scc_condensation(
        vec![m_a, m_b, m_c],
        &ifaces,
        "Agda 2.8",
        "--cubical --safe --guardedness",
    )
    .expect("Tarjan SCC condensation MUST handle mutual cycles without DAG failure");
    assert_eq!(sccs.len(), 2);
    let cyclic = sccs.iter().find(|s| s.is_cyclic).expect("cyclic SCC");
    assert_eq!(cyclic.members.len(), 2);
    assert_eq!(cyclic.wave, 0);
    let consumer = sccs.iter().find(|s| !s.is_cyclic).expect("consumer SCC");
    assert_eq!(consumer.members.len(), 1);
    assert_eq!(consumer.wave, 1);
}

#[test]
fn agda_cubical_path_law_egraph_saturation_flywheel() {
    let agda_file = manifest_agda_file("ZeroBeyondDagFlywheel.agda");
    let raw = fs::read(&agda_file).expect("read ZeroBeyondDagFlywheel.agda");
    let src = String::from_utf8(raw.clone()).expect("ascii");

    // 1. Extract proven `===` algebraic path laws directly from verified Cubical Agda source
    let laws = extract_agda_path_laws(&src);
    assert!(
        laws.len() >= 7,
        "expected >= 7 proven Cubical Agda path laws, got {}",
        laws.len()
    );

    // 2. Lower `agdaUnoptPoly` and saturate via cyclic E-Graph using those Cubical Agda laws
    let opts = AgdaCheckOptions::default();
    let (module, _) =
        lower_agda_file_to_rvsdg(&agda_file, Some("agdaUnoptPoly"), &opts).expect("lower poly");
    let func = &module.functions[0];
    let (opt_fn, rec) =
        saturate_rvsdg_with_agda_laws(func, &laws, 16, 4096).expect("egraph saturate");
    assert!(rec.converged, "E-Graph saturation must reach fixed point");
    assert!(
        rec.merges_applied > 0,
        "Cubical E-Graph saturation with Agda laws must apply merges"
    );
    assert!(
        !rec.applied_laws.is_empty(),
        "saturation receipt must record applied Agda path laws"
    );
    assert_eq!(rec.cost_before, 16, "unoptimized poly cost should be 16 (4 Mul + 4 Add)");
    assert!(
        rec.cost_after <= 6,
        "Cubical E-Graph saturation must drop cost from 16 -> <= 6, got {}",
        rec.cost_after
    );

    // 2b. Counterfactual knockout: empty Agda law slice must perform 0 merges and preserve cost
    let (ko_fn, ko_rec) =
        saturate_rvsdg_with_agda_laws(func, &[], 16, 4096).expect("egraph knockout");
    assert_eq!(ko_rec.rules_loaded, 0);
    assert!(ko_rec.converged, "empty-law saturation must converge in 1 iter");
    assert_eq!(
        ko_rec.merges_applied, 0,
        "empty Agda law slice must apply 0 merges (fold_constants disabled)"
    );
    assert_eq!(
        ko_rec.cost_after, ko_rec.cost_before,
        "empty Agda law slice must preserve cost"
    );
    assert!(ko_rec.applied_laws.is_empty());
    assert_eq!(
        eval_rvsdg_scalar_i64(&ko_fn, &[3, 5]).expect("eval knockout rvsdg"),
        eval_rvsdg_scalar_i64(func, &[3, 5]).expect("eval input rvsdg"),
        "empty-law knockout must preserve scalar semantics"
    );
    assert_ne!(
        rec.cost_after, ko_rec.cost_after,
        "saturation with Agda laws must strictly diverge from empty-law knockout"
    );
    assert_ne!(
        rec.merges_applied, ko_rec.merges_applied,
        "merges_applied with Agda laws must differ from empty-law knockout"
    );

    // 2c. SSOT by construction: saturate.rs must not duplicate local E-Graph definitions
    let sat_src = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/fe/agda/saturate.rs"),
    )
    .expect("read src/fe/agda/saturate.rs");
    for banned in ["struct UnionFind", "struct EGraph", "enum ENode"] {
        assert!(
            !sat_src.contains(banned),
            "src/fe/agda/saturate.rs must delegate to crate::opt::egraph, found `{banned}`"
        );
    }

    // 3. Single-Axiom Oracle Parity: Agda normalizer == RVSDG before == RVSDG saturated
    for (a, b) in [(0u64, 0u64), (3, 5), (11, 17)] {
        let agda_v = verify_agda_rvsdg_oracle_parity(&agda_file, func, &[a, b])
            .expect("agda == unopt rvsdg");
        let opt_v = eval_rvsdg_scalar_i64(&opt_fn, &[a, b]).expect("eval saturated rvsdg");
        assert_eq!(
            agda_v, opt_v,
            "saturated RVSDG diverged from Agda normalizer on ({a}, {b})"
        );
    }

    // 4. Compile saturated optimal kernel to ARM64 + Metal 4 + Wasm32 with Z3 QF_BV TV + ZICF0001
    let bundle = certify_rvsdg_all_targets(&opt_fn, &raw)
        .expect("certify saturated Agda kernel across ARM64 + Metal 4 + Wasm32");
    assert!(verify_icf_bytes(&bundle.arm64_macho_bundled, Some(&raw)).is_ok());
    assert!(verify_icf_bytes(&bundle.metal_zmtl_bundled, Some(&raw)).is_ok());
    assert!(verify_icf_bytes(&bundle.wasm32_bundled, Some(&raw)).is_ok());
}
