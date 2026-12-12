//! Track 5 (`v0.2.0`) executable laws:
//! - Law 1: `--h2h-soma-replay` unmodified `native_elf` discovery, `zero-tcb::verify_all`,
//!   live `X86Exec == Function::eval`, and SplitMix64 counterfactual `f(S1) != f(S2)`.
//! - Law 2 (Kill-Switch #2): `count_inner_loop_cond_branches` counterfactual shapes
//!   (bottom-tested 0 vs 1, top-tested 0 vs 1, `0x75` immediate immunity, max across loops)
//!   plus live Zen 2 `CLOCK_MONOTONIC_RAW` timing parity on alternating `0x00` vs `0x7F` payloads.
//! - Law 3 (Kill-Switch #1): live `--h2h-zipf` 6-tuple SQ-Fiber telemetry
//!   (`zipf_geomean_vs_rustc`, `S_zero_us`, `S_rustc_us`, `B_inner`, `H_spill`), `S_zero < S_rustc`,
//!   `0` spills, and `10/10` `bit-exact-qfbv`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use zero::cli::bench_h2h::H2hFormat;
use zero::cli::h2h_soma::{
    DEFAULT_SOMA_DIR, FALLBACK_HERMETIC_DIR, count_inner_loop_cond_branches, execute_soma_replay,
    format_soma_replay_report, run_soma_replay_cli,
};
use zero::cli::h2h_zipf::ops::{NOSTD_HEX_ENCODE_SRC, NOSTD_UTF8_ASCII_SCAN_SRC};
use zero::cli::h2h_zipf::{execute_zipf_h2h_bench, run_zipf_h2h_bench};
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::ir::{ArchProfile, ProofTier};
use zero::opt::batch_lift_0d_to_1d;

static KS2_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn hermetic_fallback_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FALLBACK_HERMETIC_DIR)
}

#[test]
fn soma_replay_unmodified_native_elf_parity_and_counterfactual() {
    let hermetic_dir = hermetic_fallback_dir();
    assert!(
        hermetic_dir.exists(),
        "hermetic fallback dir missing: {}",
        hermetic_dir.display()
    );
    let rep_ci = execute_soma_replay(Some(&hermetic_dir), Some(5))
        .expect("hermetic zero-ir/src replay must succeed");
    assert!(!rep_ci.used_fallback);
    assert!(rep_ci.replayed_count >= 5);
    assert_eq!(rep_ci.rows.len(), rep_ci.replayed_count);
    for r in &rep_ci.rows {
        assert_eq!(r.h_spill, 0, "hot spill on {}", r.fn_name);
        assert!(r.insns > 0 && r.code_bytes >= 8);
        assert!(r.s_zero_us > 0.0 && r.tcb_us > 0.0);
        assert_eq!(r.proof_tier, ProofTier::BitExactQFBV);
        assert_ne!(
            r.s1_out, r.s2_out,
            "counterfactual f(S1) != f(S2) failed on {}",
            r.fn_name
        );
    }

    let md = format_soma_replay_report(&rep_ci, H2hFormat::Md);
    let json = format_soma_replay_report(&rep_ci, H2hFormat::Json);
    assert!(md.contains("Unmodified SOMA native_elf Live Replay"));
    assert!(md.contains("| Function | Source | S_zero (us) | TCB (us) | B_inner | H_spill |"));
    assert!(json.contains("\"b_inner\":"));
    assert!(json.contains("\"h_spill\":0"));
    assert!(json.contains("\"proof_tier\":\"bit-exact-qfbv\""));

    let soma_dir = Path::new(DEFAULT_SOMA_DIR);
    if soma_dir.exists() {
        let rep_soma = execute_soma_replay(Some(soma_dir), Some(8))
            .expect("external /tmp/soma-audit/crates replay must succeed");
        assert!(!rep_soma.used_fallback);
        assert_eq!(rep_soma.replayed_count, 8);
        for r in &rep_soma.rows {
            assert_eq!(r.h_spill, 0, "hot spill on {}", r.fn_name);
            assert_eq!(r.proof_tier, ProofTier::BitExactQFBV);
            assert_ne!(
                r.s1_out, r.s2_out,
                "counterfactual f(S1) != f(S2) failed on {}",
                r.fn_name
            );
        }
        let cli_json =
            run_soma_replay_cli(Some(soma_dir), H2hFormat::Json).expect("run_soma_replay_cli json");
        assert!(cli_json.contains("\"replayed_count\":8"));
        eprintln!(
            "[SOMA-REPLAY] external=/tmp/soma-audit/crates replayed={} total_s_zero_us={:.1} total_tcb_us={:.1}",
            rep_soma.replayed_count, rep_soma.total_s_zero_us, rep_soma.total_tcb_us
        );
    }
}

#[test]
fn killswitch2_branchless_inner_loop_and_zero_hot_spills() {
    // 1. Bottom-tested branchless loop: add rax, 1; cmp rax, rcx; jb 0; ret -> 0
    let bottom_branchless = [0x48, 0x83, 0xC0, 0x01, 0x48, 0x39, 0xC8, 0x72, 0xF7, 0xC3];
    assert_eq!(count_inner_loop_cond_branches(&bottom_branchless), 0);

    // 2. Bottom-tested loop with 1 inner `if` (test al, 1; jnz +3; inc rdx; add rax, 1; cmp rax, rcx; jb 0; ret) -> 1
    let bottom_with_if = [
        0xA8, 0x01, 0x75, 0x03, 0x48, 0xFF, 0xC2, 0x48, 0x83, 0xC0, 0x01, 0x48, 0x39, 0xC8, 0x72,
        0xF0, 0xC3,
    ];
    assert_eq!(count_inner_loop_cond_branches(&bottom_with_if), 1);

    // 3. Top-tested branchless loop: cmp rax, rcx; jae +6 (ret); add rax, 1; jmp -11 (0); ret -> 0
    let top_branchless = [
        0x48, 0x39, 0xC8, 0x73, 0x06, 0x48, 0x83, 0xC0, 0x01, 0xEB, 0xF5, 0xC3,
    ];
    assert_eq!(count_inner_loop_cond_branches(&top_branchless), 0);

    // 4. Top-tested loop with 1 inner `if`: cmp rax, rcx; jae +13 (ret); test al, 1; jnz +3; inc rdx; add rax, 1; jmp -18 (0); ret -> 1
    let top_with_if = [
        0x48, 0x39, 0xC8, 0x73, 0x0D, 0xA8, 0x01, 0x75, 0x03, 0x48, 0xFF, 0xC2, 0x48, 0x83, 0xC0,
        0x01, 0xEB, 0xEE, 0xC3,
    ];
    assert_eq!(count_inner_loop_cond_branches(&top_with_if), 1);

    // 5. Immediate/payload `0x75` immunity: mov rax, imm64(0x75..); add rax, 0x75; cmp rax, rcx; jb 0; ret -> 0
    let imm_0x75_loop = [
        0x48, 0xB8, 0x75, 0x75, 0x75, 0x75, 0x75, 0x75, 0x75, 0x75, 0x48, 0x83, 0xC0, 0x75, 0x48,
        0x39, 0xC8, 0x72, 0xED, 0xC3,
    ];
    assert_eq!(count_inner_loop_cond_branches(&imm_0x75_loop), 0);

    // 6. Max across multiple innermost loops inside an outer loop:
    //    inner_a (offset 0..10, B_inner=0) + inner_b (offset 10..26, B_inner=1) + outer jb 0 -> max = 1
    let two_inner_loops = [
        // inner_a: add rax, 1; cmp rax, rcx; jb 0 (offset 7, target 0)
        0x48, 0x83, 0xC0, 0x01, 0x48, 0x39, 0xC8, 0x72, 0xF7,
        // inner_b (starts at 9): test al, 1; jnz +3; inc rdx; add rsi, 1; cmp rsi, rcx; jb 9 (offset 23, target 9)
        0xA8, 0x01, 0x75, 0x03, 0x48, 0xFF, 0xC2, 0x48, 0x83, 0xC6, 0x01, 0x48, 0x39, 0xCE, 0x72,
        0xF0, // outer back-edge (offset 25): dec rdi; jnz 0 (target 0, disp -29)
        0x48, 0xFF, 0xCF, 0x75, 0xE3, 0xC3,
    ];
    assert_eq!(count_inner_loop_cond_branches(&two_inner_loops), 1);

    // 7. Live Zen 2 CLOCK_MONOTONIC_RAW timing parity across alternating all-0x00 vs all-0x7F payloads.
    let pid = std::process::id();
    let seq = KS2_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("zero_ks2_timing_{pid}_{seq}"));
    fs::create_dir_all(&dir).expect("mkdir ks2");

    let utf8_mod = zero::fe::parse_rust_module(NOSTD_UTF8_ASCII_SCAN_SRC).expect("parse utf8");
    let utf8_b = compile_and_verify_function(
        &utf8_mod.functions[0],
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )
    .expect("compile utf8");
    assert_eq!(utf8_b.opt.reg_map.hot_spills, 0);
    let utf8_obj = match &utf8_b.artifact {
        CertifiedArtifact::X86Object(c) => &c.elf_bytes,
        _ => panic!("expected X86Object"),
    };
    let utf8_o = dir.join("utf8.o");
    fs::write(&utf8_o, utf8_obj).expect("write utf8.o");

    let hex_mod = zero::fe::parse_rust_module(NOSTD_HEX_ENCODE_SRC).expect("parse hex");
    let hex_unbatched = compile_and_verify_function(
        &hex_mod.functions[0],
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )
    .expect("compile hex");
    let hex_lifted = batch_lift_0d_to_1d(&hex_unbatched.opt.optimized.func).expect("lift hex");
    let hex_b = compile_and_verify_function(
        &hex_lifted,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )
    .expect("compile hex_batch");
    assert_eq!(hex_b.opt.reg_map.hot_spills, 0);
    let hex_obj = match &hex_b.artifact {
        CertifiedArtifact::X86Object(c) => &c.elf_bytes,
        _ => panic!("expected X86Object"),
    };
    let hex_o = dir.join("hex.o");
    fs::write(&hex_o, hex_obj).expect("write hex.o");

    let c_src = r#"
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern uint8_t zero_nostd_utf8_ascii_scan(const uint8_t *bytes, uint64_t len, uint64_t n);
extern void zero_nostd_hex_encode_batch(const uint8_t *src, uint64_t slen, uint16_t *out, uint64_t olen, uint64_t nb);

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static volatile uint64_t g_sink = 0;

#define DECL_HDR_BUF(TY, NAME, CAP, LEN_VAL) \
    static _Alignas(32) uint8_t NAME##_raw[32 + (CAP) * sizeof(TY)]; \
    TY *NAME = (TY *)(NAME##_raw + 32); \
    *(uint64_t *)(NAME##_raw + 24) = (uint64_t)(LEN_VAL);

int main(void) {
    DECL_HDR_BUF(uint8_t, u00, 1024, 1024)
    DECL_HDR_BUF(uint8_t, u7f, 1024, 1024)
    DECL_HDR_BUF(uint8_t, h00, 16384, 16384)
    DECL_HDR_BUF(uint8_t, h7f, 16384, 16384)
    DECL_HDR_BUF(uint16_t, ho00, 16384, 16384)
    DECL_HDR_BUF(uint16_t, ho7f, 16384, 16384)
    memset(u00, 0x00, 1024);
    memset(u7f, 0x7F, 1024);
    memset(h00, 0x00, 16384);
    memset(h7f, 0x7F, 16384);

    if (zero_nostd_utf8_ascii_scan(u00, 1024, 1024) != 1 || zero_nostd_utf8_ascii_scan(u7f, 1024, 1024) != 1) return 2;
    zero_nostd_hex_encode_batch(h00, 16384, ho00, 16384, 2048);
    zero_nostd_hex_encode_batch(h7f, 16384, ho7f, 16384, 2048);
    if (ho00[0] != 0x3030U || ho7f[0] != 0x6637U) return 3;

    uint64_t u_best_00 = UINT64_MAX, u_best_7f = UINT64_MAX;
    uint64_t h_best_00 = UINT64_MAX, h_best_7f = UINT64_MAX;
    for (int r = 0; r < 7; r++) {
        uint64_t t0 = now_ns();
        for (int it = 0; it < 5000; it++) g_sink ^= zero_nostd_utf8_ascii_scan(u00, 1024, 1024);
        uint64_t d0 = now_ns() - t0;
        if (d0 < u_best_00) u_best_00 = d0;

        t0 = now_ns();
        for (int it = 0; it < 5000; it++) g_sink ^= zero_nostd_utf8_ascii_scan(u7f, 1024, 1024);
        uint64_t d1 = now_ns() - t0;
        if (d1 < u_best_7f) u_best_7f = d1;

        t0 = now_ns();
        for (int it = 0; it < 300; it++) { zero_nostd_hex_encode_batch(h00, 16384, ho00, 16384, 2048); g_sink ^= ho00[0]; }
        uint64_t e0 = now_ns() - t0;
        if (e0 < h_best_00) h_best_00 = e0;

        t0 = now_ns();
        for (int it = 0; it < 300; it++) { zero_nostd_hex_encode_batch(h7f, 16384, ho7f, 16384, 2048); g_sink ^= ho7f[0]; }
        uint64_t e1 = now_ns() - t0;
        if (e1 < h_best_7f) h_best_7f = e1;
    }
    printf("TIMING %llu %llu %llu %llu\n",
        (unsigned long long)u_best_00, (unsigned long long)u_best_7f,
        (unsigned long long)h_best_00, (unsigned long long)h_best_7f);
    return 0;
}
"#;
    let c_path = dir.join("ks2_timing.c");
    let exe_path = dir.join("ks2_timing");
    fs::write(&c_path, c_src).expect("write ks2_timing.c");
    let cc_out = Command::new("cc")
        .args(["-O3", "-march=native"])
        .arg(&c_path)
        .arg(&utf8_o)
        .arg(&hex_o)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("cc ks2");
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&exe_path).output().expect("run ks2_timing");
    let _ = fs::remove_dir_all(&dir);
    assert!(
        run_out.status.success(),
        "ks2_timing failed: status={:?}",
        run_out.status
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    let parts: Vec<&str> = stdout.split_whitespace().collect();
    assert_eq!(parts.len(), 5, "unexpected timing stdout: {stdout}");
    let u00: f64 = parts[1].parse().expect("u00");
    let u7f: f64 = parts[2].parse().expect("u7f");
    let h00: f64 = parts[3].parse().expect("h00");
    let h7f: f64 = parts[4].parse().expect("h7f");
    let u_ratio = u00.max(u7f) / u00.min(u7f).max(1.0);
    let h_ratio = h00.max(h7f) / h00.min(h7f).max(1.0);
    eprintln!(
        "[KILLSWITCH-2] utf8_00={u00:.0}ns utf8_7f={u7f:.0}ns ratio={u_ratio:.3}x | hex_00={h00:.0}ns hex_7f={h7f:.0}ns ratio={h_ratio:.3}x"
    );
    assert!(
        u_ratio < 1.35 && h_ratio < 1.35,
        "alternating 0x00 vs 0x7F timing skew exceeded 1.35x: utf8={u_ratio:.3}x hex={h_ratio:.3}x"
    );
}

fn resolve_zero_cc_bin() -> Option<PathBuf> {
    if let Some(val) = std::env::var_os("ZERO_CC_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(val);
        if p.exists() {
            return Some(p);
        }
    }
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR")).join("../zero-cc/target/release/zero-cc");
    sibling.exists().then_some(sibling)
}

#[test]
fn killswitch1_sq_space_readiness() {
    let zcc_opt = resolve_zero_cc_bin();

    let rep = execute_zipf_h2h_bench(zcc_opt.as_deref()).expect("execute_zipf_h2h_bench");
    assert_eq!(rep.rows.len(), 10);
    assert_eq!(rep.fiber_metrics.len(), 10);
    assert!(
        rep.summary.geomean_vs_rustc >= 0.85,
        "Kill-Switch #1 Zipf geomean failed: {:.3}x < 0.85x",
        rep.summary.geomean_vs_rustc
    );
    assert!(rep.summary.zero_total_compile_us > 0.0 && rep.summary.rustc_total_compile_us > 0.0);
    if !cfg!(debug_assertions) {
        assert!(
            rep.summary.zero_total_compile_us < rep.summary.rustc_total_compile_us,
            "Kill-Switch #1 setup time failed: S_zero={:.1}us >= S_rustc={:.1}us",
            rep.summary.zero_total_compile_us,
            rep.summary.rustc_total_compile_us
        );
    }
    assert_eq!(rep.summary.total_h_spill, 0);
    for (r, f) in rep.rows.iter().zip(rep.fiber_metrics.iter()) {
        assert_eq!(r.spills, 0, "spills on {}", r.kernel);
        assert_eq!(f.h_spill, 0, "hot_spills on {}", f.kernel);
        assert_eq!(r.proof_tier, ProofTier::BitExactQFBV);
        assert_eq!(f.oracle_type, "bit-exact-qfbv");
        if matches!(
            f.kernel.as_str(),
            "soma_virtio_queue_avail"
                | "soma_cow_dirty_bitmap"
                | "soma_memory_layout_align"
                | "zrans_rans_step"
                | "zproxy_ntt_butterfly"
                | "zproxy_xdp_cksum"
                | "nostd_hex_encode"
                | "nostd_utf8_ascii_scan"
        ) {
            assert_eq!(
                f.b_inner, 0,
                "Kill-Switch #2 inner-loop branch detected on {}",
                f.kernel
            );
        }
    }

    let md = run_zipf_h2h_bench(zcc_opt.as_deref(), H2hFormat::Md).expect("run_zipf_h2h_bench md");
    let json =
        run_zipf_h2h_bench(zcc_opt.as_deref(), H2hFormat::Json).expect("run_zipf_h2h_bench json");
    assert!(md.contains("B_inner") && md.contains("H_spill"));
    assert!(json.contains("\"fiber_metrics\":[") && json.contains("\"b_inner\":"));
    assert!(json.contains("\"h_spill\":0") && json.contains("\"oracle_type\":\"bit-exact-qfbv\""));

    eprintln!(
        "[KILLSWITCH-1] zipf_geomean_vs_rustc={:.3}x S_zero_us={:.1} S_rustc_us={:.1} max_B_inner={} total_H_spill={}",
        rep.summary.geomean_vs_rustc,
        rep.summary.zero_total_compile_us,
        rep.summary.rustc_total_compile_us,
        rep.summary.max_b_inner,
        rep.summary.total_h_spill
    );
}
