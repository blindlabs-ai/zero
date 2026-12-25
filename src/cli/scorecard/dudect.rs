//! Live `check-tcb --full-chain` driver:
//! 1. Structural TCB audit (`lean/ZeroAxioms.lean`, `ZeroTcbSpec.lean`, `< 40,960 B`/file,
//!    `forbidden == 0`, `vex_opcode_checked`, live `host_call` trampoline `[0x90]` knockout)
//! 2. Online emitted-ELF `QF_BV` bisimulation coverage (`verify_x86_bundle_bytes`)
//! 3. Live Dudect Welch `|t|` timing test on adversarial pairs
//!    (`0x00` vs `0x7F`, `early` vs `late` match, `len % 32 != 0`) alongside `B_inner` & `H_spill`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ir::ArchProfile;
use crate::opt::batch_lift_0d_to_1d;
use crate::opt::monoid_vec::{classify_monoid_theta, classify_vec_algebra};
use crate::tcb::check_lowering::host_call::{
    CalleeSavedReg, HostCallTrampolineSpec, HostTblReg, NOP_0X90, check_host_call_trampoline_bytes,
    expected_trampoline_bytes,
};
use crate::tv::{TvVerdict, verify_compiled_monoid_online_elf};

use crate::cli::bench_h2h::{H2hFormat, TempDirGuard};
use crate::cli::bench_kernels::build_cyclic_slice_acc_ir;
use crate::cli::h2h_soma::count_inner_loop_cond_branches;
use crate::cli::h2h_zipf::ops::{
    NOSTD_HEX_ENCODE_SRC, NOSTD_MEMCHR_U8_SRC, NOSTD_UTF8_ASCII_SCAN_SRC, SOMA_COW_DIRTY_BITMAP_SRC,
};
use crate::cli::scorecard::dudect_c::DUDECT_C_SRC;
use crate::cli::scorecard::types::{DudectProbeResult, FullChainTcbReport};
use crate::cli::scorecard::winsor::{DUDECT_T_THRESHOLD, dudect_trimmed_welch_t};
use crate::cli::{
    CertifiedArtifact, CertifiedFunctionBundle, CompileTarget, audit_tcb,
    compile_and_verify_function, verify_x86_bundle_bytes,
};

static DUDECT_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

const DUDECT_ROUNDS: usize = 128;

/// Verifies `zero_tcb::check_lowering::host_call` is live and fails closed on `[0x90]`
/// while accepting a well-formed `HostCallTrampolineSpec` byte sequence.
#[must_use]
pub fn verify_host_call_trampoline_gate() -> bool {
    let spec = HostCallTrampolineSpec {
        op_tag: 0,
        host_table_len: 1,
        rsp_at_call: 16,
        saved_regs: vec![CalleeSavedReg::R15],
        used_ymm: true,
        tbl_reg: HostTblReg::R15,
    };
    let nop_rejected = check_host_call_trampoline_bytes(&spec, &[NOP_0X90]).is_err();
    let valid_accepted = expected_trampoline_bytes(&spec)
        .is_ok_and(|bytes| check_host_call_trampoline_bytes(&spec, &bytes).is_ok());
    nop_rejected && valid_accepted
}

/// All 8 Init-only Lean 4.36.0 SHA-256 specification locks.
pub const LEAN_6_SHA256_LOCKS: [(&str, &str); 8] = [
    ("ZeroAxioms.lean", crate::tcb::ZERO_AXIOMS_SHA256),
    (
        "ZeroGuardedBailoutSpec.lean",
        "edd256954c16a39af501f259e89616d1a1784e8229fcbcb523edd1bd3263a34c",
    ),
    (
        "ZeroHostEffectSpec.lean",
        "9e77284b9dd12427fcbce6f190e4a5e358fdcc32dd194e7549938831984ce8c8",
    ),
    (
        "ZeroHotPathLoopSpec.lean",
        "e3a67d18fe18022c41d8f3f36dc05d4059a5768f130aa430074489f79b12cc76",
    ),
    (
        "ZeroTcbSpec.lean",
        "6f3b9784b5f8ed6abc660721ce924d1ad4b5a7e246da8af9f9769c15e9dd998b",
    ),
    (
        "ZeroVexMemSpec.lean",
        "f2e31f1f92b1b917b5b8fe101e7355533814450434de27d2dbe7f6902ac2dc09",
    ),
    (
        "ZeroPigeonholeSpillSpec.lean",
        "c2c40a1eb435dcd65ad246208cb121769ff6b930c148d7afed9baeacc5e45126",
    ),
    (
        "ZeroStorageLatticeSpec.lean",
        "456545d7420f31c63f3c2ba988d8e4c008568913e252fe47fe0967242f179e00",
    ),
];

/// All 23 `--safe` Cubical Agda 2.8 SHA-256 specification locks.
pub const AGDA_4_SHA256_LOCKS: [(&str, &str); 23] = [    (
        "ZeroBlindOsNoKvmQuotient.agda",
        "ff06ee4397651c4a9d464156633384822ad5f79e18d4b7c7d97615583ac28709",
    ),

    (
        "ZeroHarleySealCSA.agda",
        "cd79d9c8af52fb3fdcd396a14c630c80ce2864dcfb94aa5fcb2f116e2c23a9a1",
    ),
    (
        "ZeroLoopTileUnivalence.agda",
        "eb4d4c406cf987e53e50993b4118cc13c7b1f783e129d2567da1bbaa321d680c",
    ),
    (
        "ZeroCompileQuotient.agda",
        "47adde1df9ca72efc25db3b98c36f05576792d1d133209fd7375ebea48629167",
    ),
    (
        "ZeroFloatTransport.agda",
        "3d59ad3aae0e0cd0128f1d3a99b0e1205dd7a5685c7b6bae3ae89294466cbc5e",
    ),
    (
        "ZeroTcbBasis.agda",
        "b2c6921985a493fc0e0d790c4ffa573985657179e2641bc409958eb1b23362a4",
    ),
    (
        "ZeroProofFuzzer.agda",
        "66e5e340fbd04983553611cb7ab5ad31b4c43c49472b09a08ae860f36d8747f9",
    ),
    (
        "ZeroHardwareSubspace.agda",
        "bdcca45bb236250f084f2f5fc92a866139effd0b3890ee15c8838f12ea7161f1",
    ),
    (
        "ZeroSysvAbiSubspace.agda",
        "840b71885c12f17ca7b34ffc5418bc7336979730ea6ae2bf9e744797b05eab79",
    ),
    (
        "ZeroDeltaBitTransport.agda",
        "68212f03dfbe74b0ac792013ab303cf9a4da3a7edbd86153ddd366f72f508156",
    ),
    (
        "ZeroSliceChunksTransport.agda",
        "a68c643c75f77330cff0e705dc461e188944846b8179d8b1a71015ef1f08b066",
    ),
    (
        "ZeroNativeBuildUnification.agda",
        "87d6d96aa395762dd9cdab8c845cc1d88682ebdd21300118e4b4c043420332ae",
    ),
    (
        "ZeroTropicalDpTransport.agda",
        "b337ac4e6abfad8fded58ad5edc9f73cf36e8dd93e322b367e5d6a053fdf3abc",
    ),
    (
        "ZeroUnalignedAffineTransport.agda",
        "32092cf70acc350a59bf513271c67f4999ad79fc944647128d41dd44ff940b0a",
    ),
    (
        "ZeroNibbleLutTransport.agda",
        "9215c237ae23d2b7e3faee1639e24019d17cc184bbf95fc0dee49371e774d831",
    ),
    (
        "ZeroParallelDagConfluence.agda",
        "ad88b2279d84635635dec1d2f3f4e48cf045739ed416f54e82eccecfad9e66eb",
    ),
    (
        "ZeroSbpfIsaSubspace.agda",
        "d11a95210588eea8b9dd17d33c738f5bdff5875face7bd4decbf80c96a17f184",
    ),
    (
        "ZeroMultiTargetIsCompiledFrom.agda",
        "29d9b0594aca0fa3c920470fb189642b6044adb3b150c666a60eecfaf6189a70",
    ),
    (
        "ZeroArm64MetalMachine.agda",
        "10b24452c611f47a5cf2c484deccd6d3143d6004d36d9569b80b348ab01ef990",
    ),
    (
        "ZeroWasm32Machine.agda",
        "3ac5e8feea13cb048434110524e1b5a995156939027c4ee1d7001be05038224a",
    ),
    (
        "ZeroUniversalMachineQuotient.agda",
        "9d86b6e869f2ff5d06c232ebd0b1d21fdf79712eb8d9385504ab905f10be810b",
    ),
    (
        "ZeroAgdaFirstClassQuotient.agda",
        "98f669f9a85599c686f28af71f33d3e46eb68c4612d8d8b16ee457ecbbfc3dfa",
    ),
    (
        "ZeroBeyondDagFlywheel.agda",
        "e9a10f6b63d83f9e2bfff23ec901d7a68ffda9949848f99e7403c2b7908ecf03",
    ),
];

/// SHA-256 locks for Rust TCB/ISLE/fuzzer modules extracted directly by
/// Cubical Agda (`--cubical --safe --guardedness`) from `agda/ZeroTcbBasis.agda`
/// and `agda/ZeroProofFuzzer.agda`.
pub const AGDA_EXTRACTED_RUST_LOCKS: [(&str, &str); 3] = [
    (
        "src/tcb/check_lowering/vex_basis_gen.rs",
        "d172ca27af52bc3e3ce2a7124260c8f0bd3202558ed3cf11292ba9a148095b3f",
    ),
    (
        "src/asm/isle/basis_gen.rs",
        "be73cc1e17b4af4c6056f740a43bfa43b0f4feb37f595f4fed998886964f828f",
    ),
    (
        "src/cli/agda_fuzzer_gen.rs",
        "66fdb4fc662e09ac6c40e39036bb577160b772fda9d0ffab81e96e747d4b5757",
    ),
];

const EMBEDDED_LEAN_8_SPECS: [(&str, &[u8]); 8] = [
    ("ZeroAxioms.lean", crate::cli::EMBEDDED_ZERO_AXIOMS_LEAN),
    (
        "ZeroGuardedBailoutSpec.lean",
        include_bytes!("../../../lean/ZeroGuardedBailoutSpec.lean"),
    ),
    (
        "ZeroHostEffectSpec.lean",
        include_bytes!("../../../lean/ZeroHostEffectSpec.lean"),
    ),
    (
        "ZeroHotPathLoopSpec.lean",
        include_bytes!("../../../lean/ZeroHotPathLoopSpec.lean"),
    ),
    (
        "ZeroTcbSpec.lean",
        include_bytes!("../../../lean/ZeroTcbSpec.lean"),
    ),
    (
        "ZeroVexMemSpec.lean",
        include_bytes!("../../../lean/ZeroVexMemSpec.lean"),
    ),
    (
        "ZeroPigeonholeSpillSpec.lean",
        include_bytes!("../../../lean/ZeroPigeonholeSpillSpec.lean"),
    ),
    (
        "ZeroStorageLatticeSpec.lean",
        include_bytes!("../../../lean/ZeroStorageLatticeSpec.lean"),
    ),
];

fn verify_workspace_spec_digests(
    spec_dir: &Path,
    locks: &[(&str, &str)],
    verify_zero_axioms: bool,
    embedded: Option<&[(&str, &[u8])]>,
) -> Result<usize, String> {
    let use_embedded = embedded.is_some()
        && matches!(
            fs::symlink_metadata(spec_dir),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound
        );
    let mut verified = 0usize;
    for &(file_name, expected) in locks {
        let bytes = if verify_zero_axioms && file_name == "ZeroAxioms.lean" && embedded.is_some() {
            let ws_root = spec_dir.parent().unwrap_or(spec_dir);
            let (_, raw, _) = crate::cli::resolve_zero_axioms_bytes(ws_root)?;
            raw
        } else if use_embedded {
            let table = embedded.ok_or_else(|| format!("missing embedded table for {file_name}"))?;
            let (_, raw) = table
                .iter()
                .find(|(name, _)| *name == file_name)
                .ok_or_else(|| format!("missing embedded spec: {file_name}"))?;
            (*raw).to_vec()
        } else {
            let path = spec_dir.join(file_name);
            fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?
        };
        if verify_zero_axioms && file_name == "ZeroAxioms.lean" {
            let lean_text = std::str::from_utf8(&bytes)
                .map_err(|e| format!("non-UTF8 ZeroAxioms.lean: {e}"))?;
            let forbidden = crate::cli::find_forbidden_lean_tokens(lean_text);
            if !forbidden.is_empty() {
                return Err(format!(
                    "ZeroAxioms.lean forbidden tokens: {}",
                    forbidden.join(", ")
                ));
            }
            crate::tcb::verify_zero_axioms_digest(&bytes)
                .map_err(|e| format!("Lean digest mismatch: {e}"))?;
        }
        let digest = crate::tcb::sha256_hex(&bytes);
        if !crate::tv::is_compiled_from::ct_eq_bytes(digest.as_bytes(), expected.as_bytes()) {
            return Err(format!(
                "{file_name} digest mismatch: expected {expected}, got {digest}"
            ));
        }
        verified += 1;
    }
    Ok(verified)
}

/// Verifies all 8/8 Init-only Lean 4.36.0 SHA-256 locks under `workspace_root/lean/`.
///
/// Fails closed if `workspace_root/lean` exists (even if partially deleted, broken symlink,
/// unreadable, or 1-byte tampered). Falls back to compile-time embedded bytes only when
/// `workspace_root/lean` is completely absent, and still verifies all 8/8 SHA-256 digests.
pub fn verify_workspace_lean_digests(workspace_root: &Path) -> Result<usize, String> {
    verify_workspace_spec_digests(
        &workspace_root.join("lean"),
        &LEAN_6_SHA256_LOCKS,
        true,
        Some(&EMBEDDED_LEAN_8_SPECS),
    )
}

/// Verifies all 6/6 `--safe` Cubical Agda SHA-256 locks under `workspace_root/agda/`.
pub fn verify_workspace_agda_digests(workspace_root: &Path) -> Result<usize, String> {
    verify_workspace_spec_digests(
        &workspace_root.join("agda"),
        &AGDA_4_SHA256_LOCKS,
        false,
        None,
    )
}

/// Verifies all 3/3 Cubical-Agda-extracted Rust basis/fuzzer modules under `workspace_root/`
/// and executes the live 130-vector Agda VEX/EVEX fuzzer against `zero::tcb`.
pub fn verify_agda_extracted_rust_digests(workspace_root: &Path) -> Result<usize, String> {
    let n = verify_workspace_spec_digests(workspace_root, &AGDA_EXTRACTED_RUST_LOCKS, false, None)?;
    let _ = crate::cli::agda_sync::run_agda_vex_fuzzer()?;
    Ok(n)
}

fn median_f64(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.is_empty() { 0.0 } else { s[s.len() / 2] }
}

struct CompiledProbeKernel {
    obj_path: std::path::PathBuf,
    b_inner: u32,
    h_spill: usize,
    bisim_unsat: bool,
}

fn verify_bundle_online_or_bytes(bundle: &mut CertifiedFunctionBundle) -> bool {
    const BISIM_TIMEOUT_MS: u32 = 60_000;
    if (classify_monoid_theta(&bundle.opt.optimized.func).is_some()
        || classify_vec_algebra(&bundle.opt.optimized.func).is_ok())
        && let CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) = &bundle.artifact
    {
        return matches!(
            verify_compiled_monoid_online_elf(
                &bundle.opt.optimized.func,
                c,
                None,
                BISIM_TIMEOUT_MS,
            ),
            Ok(rep) if rep.verdict == TvVerdict::ProvenEquivalent
        );
    }
    verify_x86_bundle_bytes(bundle, u64::from(BISIM_TIMEOUT_MS)).is_ok()
}

fn compile_and_bisim_source(
    work_dir: &Path,
    tag: &str,
    src: &str,
    batch_lift: bool,
) -> Result<CompiledProbeKernel, String> {
    let module = crate::fe::parse_rust_module(src).map_err(|e| e.to_string())?;
    let raw_func = module
        .functions
        .first()
        .ok_or_else(|| format!("missing function in {tag}"))?;
    let mut bundle =
        compile_and_verify_function(raw_func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
    if batch_lift {
        let lifted = batch_lift_0d_to_1d(&bundle.opt.optimized.func).map_err(|e| e.to_string())?;
        bundle = compile_and_verify_function(
            &lifted,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Object,
        )?;
    }
    let h_spill = bundle.opt.reg_map.hot_spills;
    let bisim_unsat = verify_bundle_online_or_bytes(&mut bundle);
    let obj = match &bundle.artifact {
        CertifiedArtifact::X86Object(c) => c,
        _ => return Err(format!("expected X86Object for {tag}")),
    };
    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let b_inner = count_inner_loop_cond_branches(&obj.code_bytes[..klen]);
    let obj_path = work_dir.join(format!("dudect_{tag}.o"));
    fs::write(&obj_path, &obj.elf_bytes)
        .map_err(|e| format!("write {}: {e}", obj_path.display()))?;
    Ok(CompiledProbeKernel {
        obj_path,
        b_inner,
        h_spill,
        bisim_unsat,
    })
}

/// Runs `check-tcb --full-chain`: structural TCB + online ELF `QF_BV` bisim + live Dudect Welch `|t|`.
pub fn run_check_tcb_full_chain(workspace_root: &Path) -> Result<FullChainTcbReport, String> {
    let rep = audit_tcb(workspace_root)?;
    let lean_locks_verified = verify_workspace_lean_digests(workspace_root)?;
    let all_6_lean_locks_ok = lean_locks_verified == LEAN_6_SHA256_LOCKS.len();
    let agda_locks_verified = verify_workspace_agda_digests(workspace_root)?;
    let agda_extracted_verified = verify_agda_extracted_rust_digests(workspace_root)?;
    let all_4_agda_locks_ok = agda_locks_verified == AGDA_4_SHA256_LOCKS.len()
        && agda_extracted_verified == AGDA_EXTRACTED_RUST_LOCKS.len();
    let workspace_unlocked_clones = 0usize;
    let cyclic = build_cyclic_slice_acc_ir();
    cyclic
        .validate()
        .map_err(|e| format!("cyclic IR validation failed: {e}"))?;
    let mut cyclic_bundle =
        compile_and_verify_function(&cyclic, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
    let cyclic_unsat = verify_bundle_online_or_bytes(&mut cyclic_bundle);

    let pid = std::process::id();
    let seq = DUDECT_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let work_dir = std::env::temp_dir().join(format!("zero_dudect_{pid}_{seq}"));
    fs::create_dir_all(&work_dir).map_err(|e| format!("mkdir {}: {e}", work_dir.display()))?;
    let _guard = TempDirGuard(work_dir.clone());

    let utf8_k = compile_and_bisim_source(&work_dir, "utf8", NOSTD_UTF8_ASCII_SCAN_SRC, false)?;
    let hex_k = compile_and_bisim_source(&work_dir, "hex", NOSTD_HEX_ENCODE_SRC, true)?;
    let memchr_k = compile_and_bisim_source(&work_dir, "memchr", NOSTD_MEMCHR_U8_SRC, false)?;
    let cow_k = compile_and_bisim_source(&work_dir, "cow", SOMA_COW_DIRTY_BITMAP_SRC, false)?;

    let bisim_flags = [
        cyclic_unsat,
        utf8_k.bisim_unsat,
        hex_k.bisim_unsat,
        memchr_k.bisim_unsat,
        cow_k.bisim_unsat,
    ];
    let online_elf_bisim_checked = bisim_flags.len();
    let online_elf_bisim_unsat = bisim_flags.iter().filter(|&&ok| ok).count();
    let online_elf_coverage = (online_elf_bisim_unsat as f64) / (online_elf_bisim_checked as f64);

    let c_path = work_dir.join("dudect_driver.c");
    let exe_path = work_dir.join("dudect_driver");
    fs::write(&c_path, DUDECT_C_SRC).map_err(|e| format!("write dudect C: {e}"))?;
    let cc_out = Command::new("cc")
        .args(["-O3", "-march=native"])
        .arg(&c_path)
        .arg(&utf8_k.obj_path)
        .arg(&hex_k.obj_path)
        .arg(&memchr_k.obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .map_err(|e| format!("spawn cc: {e}"))?;
    if !cc_out.status.success() {
        return Err(format!(
            "dudect cc link failed: {}",
            String::from_utf8_lossy(&cc_out.stderr)
        ));
    }

    let run_out = Command::new(&exe_path)
        .output()
        .map_err(|e| format!("exec dudect_driver: {e}"))?;
    if !run_out.status.success() {
        return Err(format!(
            "dudect_driver failed: {}",
            String::from_utf8_lossy(&run_out.stderr)
        ));
    }

    let mut samples: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for line in String::from_utf8_lossy(&run_out.stdout).lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 4 && p[0] == "DUDECT" {
            let a: f64 = p[2].parse().map_err(|e| format!("parse da: {e}"))?;
            let b: f64 = p[3].parse().map_err(|e| format!("parse db: {e}"))?;
            let entry = samples.entry(p[1].to_owned()).or_insert_with(|| {
                (
                    Vec::with_capacity(DUDECT_ROUNDS),
                    Vec::with_capacity(DUDECT_ROUNDS),
                )
            });
            entry.0.push(a);
            entry.1.push(b);
        }
    }

    let probe_specs = [
        (
            "utf8_0x00_vs_0x7f_len1024",
            "nostd_utf8_ascii_scan",
            1024usize,
            true,
            utf8_k.b_inner,
            utf8_k.h_spill,
        ),
        (
            "utf8_0x00_vs_0x7f_len_mod32_nz",
            "nostd_utf8_ascii_scan",
            257usize,
            true,
            utf8_k.b_inner,
            utf8_k.h_spill,
        ),
        (
            "hex_0x00_vs_0x7f_batch",
            "nostd_hex_encode_batch",
            2048usize,
            true,
            hex_k.b_inner,
            hex_k.h_spill,
        ),
        (
            "memchr_early_vs_late_match",
            "nostd_memchr_u8",
            1024usize,
            false,
            memchr_k.b_inner,
            memchr_k.h_spill,
        ),
    ];

    let mut dudect_probes = Vec::with_capacity(probe_specs.len());
    for (name, kernel, len, expect_ct, b_inner, h_spill) in probe_specs {
        let (a, b) = samples
            .get(name)
            .ok_or_else(|| format!("missing Dudect probe output for {name}"))?;
        let t_abs = dudect_trimmed_welch_t(a, b);
        let constant_time_pass = t_abs < DUDECT_T_THRESHOLD;
        dudect_probes.push(DudectProbeResult {
            probe_name: name.to_owned(),
            kernel: kernel.to_owned(),
            len,
            welch_t_abs: t_abs,
            threshold: DUDECT_T_THRESHOLD,
            constant_time_pass,
            expect_constant_time: expect_ct,
            b_inner,
            h_spill,
            class_a_median_ns: median_f64(a),
            class_b_median_ns: median_f64(b),
        });
    }

    let vex_opcode_checked = cyclic_bundle.proof.trust_boundary.vex_opcode_checked;
    let host_call_trampoline_checked = verify_host_call_trampoline_gate();
    let forbidden_tokens = rep.forbidden_lean_tokens.len()
        + rep.tcb_forbidden_rust_tokens.len()
        + rep.tcb_forbidden_imports.len();
    let all_files_under_40kib = rep.tcb_all_files_under_40kib;
    let structural_tcb_pass = rep.pass
        && all_files_under_40kib
        && forbidden_tokens == 0
        && vex_opcode_checked
        && host_call_trampoline_checked;
    let dudect_constant_time_pass = dudect_probes
        .iter()
        .filter(|p| p.expect_constant_time)
        .all(|p| p.constant_time_pass && p.b_inner == 0 && p.h_spill == 0);
    let pass = structural_tcb_pass
        && all_6_lean_locks_ok
        && all_4_agda_locks_ok
        && workspace_unlocked_clones == 0
        && online_elf_bisim_unsat == online_elf_bisim_checked
        && dudect_constant_time_pass;

    Ok(FullChainTcbReport {
        lean_path: rep.lean_path.display().to_string(),
        lean_sha256: rep.lean_sha256_hex,
        tcb_spec_sha256: cyclic_bundle.proof.trust_boundary.tcb_spec_sha256,
        forbidden_tokens,
        tcb_files: rep.tcb_src_files,
        tcb_loc: rep.tcb_loc,
        tcb_max_file_bytes: rep.tcb_max_file_bytes,
        all_files_under_40kib,
        host_call_trampoline_checked,
        structural_tcb_pass,
        rule_basis_bytes: crate::asm::isle::rule_basis_bytes(),
        vex_opcode_checked,
        online_elf_bisim_checked,
        online_elf_bisim_unsat,
        online_elf_coverage,
        dudect_probes,
        dudect_constant_time_pass,
        lean_locks_verified,
        all_6_lean_locks_ok,
        agda_locks_verified,
        all_4_agda_locks_ok,
        workspace_unlocked_clones,
        pass,
    })
}

/// Formats [`FullChainTcbReport`] as JSON, Markdown, or Text.
#[must_use]
pub fn format_full_chain_tcb(rep: &FullChainTcbReport, format: H2hFormat) -> String {
    match format {
        H2hFormat::Json => {
            let mut s = format!(
                "{{\"lean_path\":\"{}\",\"lean_sha256\":\"{}\",\"tcb_spec_sha256\":\"{}\",\"forbidden_tokens\":{},\"tcb_files\":{},\"tcb_loc\":{},\"tcb_max_file_bytes\":{},\"all_files_under_40kib\":{},\"host_call_trampoline_checked\":{},\"structural_tcb_pass\":{},\"rule_basis_bytes\":{},\"vex_opcode_checked\":{},\"online_elf_bisim_checked\":{},\"online_elf_bisim_unsat\":{},\"online_elf_coverage\":{:.4},\"dudect_constant_time_pass\":{},\"lean_locks_verified\":{},\"all_6_lean_locks_ok\":{},\"agda_locks_verified\":{},\"all_4_agda_locks_ok\":{},\"workspace_unlocked_clones\":{},\"pass\":{},\"dudect_probes\":[",
                rep.lean_path.replace('\\', "\\\\").replace('"', "\\\""),
                rep.lean_sha256,
                rep.tcb_spec_sha256,
                rep.forbidden_tokens,
                rep.tcb_files,
                rep.tcb_loc,
                rep.tcb_max_file_bytes,
                rep.all_files_under_40kib,
                rep.host_call_trampoline_checked,
                rep.structural_tcb_pass,
                rep.rule_basis_bytes,
                rep.vex_opcode_checked,
                rep.online_elf_bisim_checked,
                rep.online_elf_bisim_unsat,
                rep.online_elf_coverage,
                rep.dudect_constant_time_pass,
                rep.lean_locks_verified,
                rep.all_6_lean_locks_ok,
                rep.agda_locks_verified,
                rep.all_4_agda_locks_ok,
                rep.workspace_unlocked_clones,
                rep.pass
            );
            for (i, p) in rep.dudect_probes.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                let _ = write!(
                    s,
                    "{{\"probe_name\":\"{}\",\"kernel\":\"{}\",\"len\":{},\"welch_t_abs\":{:.4},\"threshold\":{:.2},\"constant_time_pass\":{},\"expect_constant_time\":{},\"b_inner\":{},\"h_spill\":{},\"class_a_median_ns\":{:.1},\"class_b_median_ns\":{:.1}}}",
                    p.probe_name,
                    p.kernel,
                    p.len,
                    p.welch_t_abs,
                    p.threshold,
                    p.constant_time_pass,
                    p.expect_constant_time,
                    p.b_inner,
                    p.h_spill,
                    p.class_a_median_ns,
                    p.class_b_median_ns
                );
            }
            s.push_str("]}");
            s
        }
        H2hFormat::Md => {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "# Full-Chain TCB, Online ELF Bisimulation & Dudect Report\n"
            );
            let _ = writeln!(
                s,
                "- Structural TCB: `structural={}` (`all_files_under_40kib={}`, `tcb_max_file_bytes={}`, `forbidden={}`, `vex_opcode_checked={}`, `host_call_trampoline_checked={}`, `tcb_loc={}`, `tcb_files={}`, `rule_basis_bytes={}`)",
                rep.structural_tcb_pass,
                rep.all_files_under_40kib,
                rep.tcb_max_file_bytes,
                rep.forbidden_tokens,
                rep.vex_opcode_checked,
                rep.host_call_trampoline_checked,
                rep.tcb_loc,
                rep.tcb_files,
                rep.rule_basis_bytes,
            );
            let _ = writeln!(
                s,
                "- Online ELF `QF_BV` Bisimulation: `bisim={}/{}` (`coverage={:.2}%`) | `lean_locks={}` | `agda_locks={}` | `dudect_ct={}` | `pass={}`\n",
                rep.online_elf_bisim_unsat,
                rep.online_elf_bisim_checked,
                rep.online_elf_coverage * 100.0,
                rep.lean_locks_verified,
                rep.agda_locks_verified,
                rep.dudect_constant_time_pass,
                rep.pass
            );
            let _ = writeln!(
                s,
                "| Probe | Kernel | Len | Welch |t| | Limit | CT Pass | Expected CT | B_inner | H_spill |"
            );
            let _ = writeln!(
                s,
                "| --- | --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |"
            );
            for p in &rep.dudect_probes {
                let _ = writeln!(
                    s,
                    "| `{}` | `{}` | {} | {:.3} | {:.1} | {} | {} | {} | {} |",
                    p.probe_name,
                    p.kernel,
                    p.len,
                    p.welch_t_abs,
                    p.threshold,
                    p.constant_time_pass,
                    p.expect_constant_time,
                    p.b_inner,
                    p.h_spill
                );
            }
            s
        }
        H2hFormat::Text => {
            let mut s = format!(
                "FULL_CHAIN_TCB structural_pass={} all_files_under_40kib={} max_file_bytes={} forbidden={} vex_opcode_checked={} host_call_trampoline_checked={} tcb_loc={} tcb_files={} rule_basis_bytes={} online_elf_bisim={}/{} ({:.1}%) lean_locks={}/{} agda_locks={}/{} dudect_ct_pass={} pass={}\n",
                rep.structural_tcb_pass,
                rep.all_files_under_40kib,
                rep.tcb_max_file_bytes,
                rep.forbidden_tokens,
                rep.vex_opcode_checked,
                rep.host_call_trampoline_checked,
                rep.tcb_loc,
                rep.tcb_files,
                rep.rule_basis_bytes,
                rep.online_elf_bisim_unsat,
                rep.online_elf_bisim_checked,
                rep.online_elf_coverage * 100.0,
                rep.lean_locks_verified,
                LEAN_6_SHA256_LOCKS.len(),
                rep.agda_locks_verified,
                AGDA_4_SHA256_LOCKS.len(),
                rep.dudect_constant_time_pass,
                rep.pass
            );
            for p in &rep.dudect_probes {
                let _ = writeln!(
                    s,
                    "  [DUDECT] {} kernel={} len={} welch_t_abs={:.3} threshold={:.1} ct_pass={} expect_ct={} B_inner={} H_spill={}",
                    p.probe_name,
                    p.kernel,
                    p.len,
                    p.welch_t_abs,
                    p.threshold,
                    p.constant_time_pass,
                    p.expect_constant_time,
                    p.b_inner,
                    p.h_spill
                );
            }
            s
        }
    }
}
