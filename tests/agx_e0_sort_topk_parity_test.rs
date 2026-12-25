// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Conservation-law parity tests between Apple M2 Max G14X AGX (`zero::asm::agx::e0_topk`)
//! and the pinned zero-import `blindcore_client_kernel.wasm` (`bc_e0_sort_topk_i64`,
//! SHA-256 `ea3237e2cc6ad2e613e68b0785fb76c80b2e1c8e48cb85bcf79fdc71e8ebf7de`).

use std::path::{Path, PathBuf};
use std::process::Command;

use zero::asm::agx::{
    AgxInsn, BLINDCORE_CLIENT_KERNEL_WASM_SHA256, CPU_SUBTYPE_APPLE_G14X, MH_GPU_BINARCH,
    RRF_DEFAULT_K0, build_agx_e0_sort_topk_i64_kernel, build_agx_i2_compose_swar_kernel,
    build_agx_rrf_fuse_kernel, disassemble_agx_code, eval_agx_e0_sort_topk_i64,
    eval_agx_e0_sort_topk_i64_batch, eval_agx_i2_compose_mod4_bytes, eval_agx_rrf_fuse_trimodal,
    inspect_agx_binarch_envelope, locate_agx_code, reference_e0_sort_topk_i64,
    reference_rrf_score_u32, splitmix64_next, swar_compose_i2_mod4_u32, swar_diff_i2_mod4_u32,
    swar_invert_i2_mod4_u32,
};

fn resolve_blindcore_wasm_path() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("ZERO_BLINDCORE_WASM_PATH") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
        eprintln!(
            "SKIP: ZERO_BLINDCORE_WASM_PATH={} is absent",
            p.display()
        );
        return None;
    }
    let sibling = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("userland")
        .join("blindcore-sdk")
        .join("dist")
        .join("thin-client")
        .join("blindcore_client_kernel.wasm");
    if sibling.is_file() {
        return Some(sibling);
    }
    eprintln!(
        "SKIP: external blindcore_client_kernel.wasm not found (set ZERO_BLINDCORE_WASM_PATH for cross-domain wasm parity)"
    );
    None
}

fn is_fp_insn(insn: &AgxInsn) -> bool {
    matches!(
        insn,
        AgxInsn::FAdd32 { .. }
            | AgxInsn::FSub32 { .. }
            | AgxInsn::FMul32 { .. }
            | AgxInsn::FDiv32 { .. }
            | AgxInsn::FFma32 { .. }
            | AgxInsn::FCvt { .. }
            | AgxInsn::FMin32 { .. }
            | AgxInsn::FMax32 { .. }
            | AgxInsn::FCmp { .. }
    )
}

/// Law 1: Pure-integer G14X ISA audit + `MTLBinaryArchive` (`0xcbfebabe`) driver envelope
/// roundtrip + fail-closed 1-bit archive tamper rejection.
#[test]
fn law1_agx_e0_topk_zero_float_isa_and_binarch_envelope_knockout() {
    let art = build_agx_e0_sort_topk_i64_kernel().expect("build G14X E0_SORT_TOPK kernel");
    assert!(!art.agx_code.is_empty());
    assert!(art.insn_count >= 50, "expected full G14X loop body");

    let decoded = disassemble_agx_code(&art.agx_code);
    assert_eq!(decoded.len(), art.insn_count);
    for (_, _, insn) in &decoded {
        assert!(
            !is_fp_insn(insn),
            "E0_SORT_TOPK G14X kernel must have 0 float instructions, found {insn:?}"
        );
        assert!(
            !matches!(insn, AgxInsn::Raw16 { .. } | AgxInsn::Trap),
            "E0_SORT_TOPK G14X kernel must have 0 unknown/trap opcodes, found {insn:?}"
        );
    }

    let tmp_arch = std::env::temp_dir().join("zero_agx_e0_sort_topk_i64.binarch");
    std::fs::write(&tmp_arch, &art.binarch_bytes).expect("write temp agx binarch");
    eprintln!(
        "AGX_E0_TOPK_RECEIPT insns={} agx_bytes={} binarch_bytes={} path={}",
        art.insn_count,
        art.agx_code.len(),
        art.binarch_bytes.len(),
        tmp_arch.display()
    );

    let env = inspect_agx_binarch_envelope(&art.binarch_bytes).expect("inspect binarch envelope");
    assert_eq!(env.nfat, 2);
    assert!(env.has_air64_slice);
    assert!(env.has_apple_gpu_slice);
    assert_eq!(env.gpu_cpusubtype, CPU_SUBTYPE_APPLE_G14X);
    assert_eq!(env.gpu_filetype, MH_GPU_BINARCH);
    assert!(env.has_reflection && env.has_descriptor && env.has_metallib && env.has_uuid);

    // Negative knockout: 1-bit magic tamper MUST fail closed.
    let mut tampered = art.binarch_bytes.clone();
    tampered[0] ^= 0x01;
    assert!(
        locate_agx_code(&tampered).is_err(),
        "1-bit tampered MTLBinaryArchive must fail closed"
    );
}

/// Law 2: Exact signed 64-bit `(score desc, id asc)` boundary laws (`i64::MIN`, `i64::MAX`,
/// `-1`, `0`, negative/positive equal-score tiebreaks), SplitMix64 fuzzing, batched M2 Max
/// multi-threadgroup dispatch, and counterfactual 1-bit LSB sensitivity.
#[test]
fn law2_agx_e0_topk_signed_i64_boundaries_batch_and_counterfactual() {
    let scores = [
        i64::MIN,
        -1,
        0,
        i64::MAX,
        -1,
        i64::MAX,
        i64::MIN + 1,
        0,
        (1i64 << 32) - 1,
        1i64 << 32,
        -(1i64 << 32),
        -(1i64 << 32) + 1,
    ];
    let ids = [
        10,
        -5,
        0,
        99,
        -100,
        -99,
        i64::MIN,
        i64::MIN,
        42,
        7,
        i64::MAX,
        -1,
    ];

    for k in [1usize, 4, 7, scores.len()] {
        let (got_s, got_i, stats, _) =
            eval_agx_e0_sort_topk_i64(&scores, &ids, k).expect("AGX boundary dispatch");
        let (ref_s, ref_i) = reference_e0_sort_topk_i64(&scores, &ids, k).expect("ref");
        assert_eq!(got_s, ref_s, "score mismatch at k={k}");
        assert_eq!(got_i, ref_i, "id mismatch at k={k}");
        assert_eq!(stats.threadgroups_executed, 1);
    }

    // Counterfactual non-degeneracy: flipping 1 bit in a top tiebreak ID MUST alter output.
    let (base_s, base_i, _, _) = eval_agx_e0_sort_topk_i64(&scores, &ids, 4).expect("base");
    let mut ids_cf = ids;
    ids_cf[3] = i64::MIN; // beats -99 on tied i64::MAX score
    let (cf_s, cf_i, _, _) = eval_agx_e0_sort_topk_i64(&scores, &ids_cf, 4).expect("cf");
    assert_eq!(cf_s, base_s);
    assert_ne!(cf_i, base_i, "counterfactual tiebreak mutation must change top-k IDs");
    assert_eq!(cf_i[0], i64::MIN);

    // SplitMix64 randomized fuzzing + multi-query batched threadgroup dispatch (batch=4).
    let mut rng = 0xE050_70A1_2026_1224u64;
    let n = 32usize;
    let k = 6usize;
    let batch = 4usize;
    let mut batch_s = Vec::with_capacity(batch * n);
    let mut batch_i = Vec::with_capacity(batch * n);
    for _ in 0..batch {
        for idx in 0..n {
            let s = if idx % 5 == 0 {
                // Deliberately force equal-score collisions across negative & positive ranges
                ((splitmix64_next(&mut rng) % 7) as i64) - 3
            } else {
                splitmix64_next(&mut rng) as i64
            };
            let id = splitmix64_next(&mut rng) as i64;
            batch_s.push(s);
            batch_i.push(id);
        }
    }
    let (got_bs, got_bi, bstats, _) =
        eval_agx_e0_sort_topk_i64_batch(&batch_s, &batch_i, n, k, batch).expect("batch dispatch");
    assert_eq!(bstats.threadgroups_executed, batch as u64);
    for q in 0..batch {
        let (ref_s, ref_i) = reference_e0_sort_topk_i64(
            &batch_s[q * n..(q + 1) * n],
            &batch_i[q * n..(q + 1) * n],
            k,
        )
        .expect("batch ref");
        assert_eq!(&got_bs[q * k..(q + 1) * k], ref_s.as_slice(), "batch {q} scores");
        assert_eq!(&got_bi[q * k..(q + 1) * k], ref_i.as_slice(), "batch {q} ids");
    }

    // Fail-closed invalid domain checks.
    assert!(eval_agx_e0_sort_topk_i64(&scores, &ids, 0).is_err());
    assert!(eval_agx_e0_sort_topk_i64(&scores, &ids, scores.len() + 1).is_err());
    assert!(eval_agx_e0_sort_topk_i64(&scores[..4], &ids, 2).is_err());
}

/// Law 3: Real cross-domain bit-exact parity against on-disk `blindcore_client_kernel.wasm`
/// (`ea3237e2cc6ad2e613e68b0785fb76c80b2e1c8e48cb85bcf79fdc71e8ebf7de`, `0` imports,
/// `bc_arena_reset` + `bc_alloc` + `bc_e0_sort_topk_i64`), plus counterfactual 1-bit flip.
#[test]
fn law3_agx_g14x_vs_live_blindcore_client_kernel_wasm_bit_exact_parity() {
    let scores: [i64; 12] = [
        i64::MIN,
        i64::MAX,
        -1,
        0,
        i64::MAX,
        -1,
        42_000_000_000,
        42_000_000_000,
        -(1i64 << 33),
        -(1i64 << 33),
        1,
        -2,
    ];
    let ids: [i64; 12] = [
        5,
        100,
        -7,
        0,
        -100,
        -8,
        i64::MAX,
        i64::MIN,
        9,
        -9,
        1,
        2,
    ];
    let k = 6usize;

    let (agx_s, agx_i, _, _) =
        eval_agx_e0_sort_topk_i64(&scores, &ids, k).expect("AGX G14X parity run");
    let mut scores_cf = scores;
    scores_cf[2] = i64::MAX; // elevate id=-7 into tied i64::MAX top group
    let (agx_cf_s, agx_cf_i, _, _) =
        eval_agx_e0_sort_topk_i64(&scores_cf, &ids, k).expect("AGX G14X counterfactual run");
    assert_ne!(agx_cf_i, agx_i, "AGX counterfactual score edit must change rank order");

    let (ref_s, ref_i) = reference_e0_sort_topk_i64(&scores, &ids, k).expect("ref base");
    let (ref_cf_s, ref_cf_i) = reference_e0_sort_topk_i64(&scores_cf, &ids, k).expect("ref cf");
    assert_eq!(agx_s, ref_s, "AGX base scores must match pure-Rust reference");
    assert_eq!(agx_i, ref_i, "AGX base ids must match pure-Rust reference");
    assert_eq!(agx_cf_s, ref_cf_s, "AGX cf scores must match pure-Rust reference");
    assert_eq!(agx_cf_i, ref_cf_i, "AGX cf ids must match pure-Rust reference");

    let Some(wasm_path) = resolve_blindcore_wasm_path() else {
        return;
    };

    let js = r#"
const fs = require("fs");
const crypto = require("crypto");
const wasmPath = process.argv[1];
const expectedSha = process.argv[2];
const bytes = fs.readFileSync(wasmPath);
const sha = crypto.createHash("sha256").update(bytes).digest("hex");
if (sha !== expectedSha) {
  throw new Error(`WASM SHA mismatch: got=${sha} expected=${expectedSha}`);
}
const mod = new WebAssembly.Module(bytes);
if (WebAssembly.Module.imports(mod).length !== 0) {
  throw new Error("WASM must have 0 imports");
}
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
function runCase(scoresStr, idsStr, k) {
  ex.bc_arena_reset();
  const sArr = scoresStr.map(BigInt);
  const iArr = idsStr.map(BigInt);
  const n = sArr.length;
  const sp = ex.bc_alloc(n * 8);
  const ip = ex.bc_alloc(n * 8);
  const osp = ex.bc_alloc(k * 8);
  const oip = ex.bc_alloc(k * 8);
  new BigInt64Array(ex.memory.buffer, sp, n).set(sArr);
  new BigInt64Array(ex.memory.buffer, ip, n).set(iArr);
  const rc = ex.bc_e0_sort_topk_i64(sp, ip, n, k, osp, oip);
  if (rc !== 0) throw new Error(`bc_e0_sort_topk_i64 rc=${rc}`);
  const outS = Array.from(new BigInt64Array(ex.memory.buffer, osp, k), (v) => v.toString());
  const outI = Array.from(new BigInt64Array(ex.memory.buffer, oip, k), (v) => v.toString());
  return { outS, outI };
}
const payload = JSON.parse(process.argv[3]);
const base = runCase(payload.scores, payload.ids, payload.k);
const cf = runCase(payload.scores_cf, payload.ids, payload.k);
process.stdout.write(JSON.stringify({ sha, base, cf }));
"#;

    let payload = format!(
        "{{\"scores\":[{}],\"scores_cf\":[{}],\"ids\":[{}],\"k\":{}}}",
        scores
            .iter()
            .map(|v| format!("\"{v}\""))
            .collect::<Vec<_>>()
            .join(","),
        scores_cf
            .iter()
            .map(|v| format!("\"{v}\""))
            .collect::<Vec<_>>()
            .join(","),
        ids.iter()
            .map(|v| format!("\"{v}\""))
            .collect::<Vec<_>>()
            .join(","),
        k,
    );

    let out = Command::new("node")
        .arg("-e")
        .arg(js)
        .arg(wasm_path)
        .arg(BLINDCORE_CLIENT_KERNEL_WASM_SHA256)
        .arg(payload)
        .output()
        .expect("invoke node for live blindcore_client_kernel.wasm parity");
    assert!(
        out.status.success(),
        "node wasm parity runner failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    let expected_base_s = agx_s
        .iter()
        .map(|v| format!("\"{v}\""))
        .collect::<Vec<_>>()
        .join(",");
    let expected_base_i = agx_i
        .iter()
        .map(|v| format!("\"{v}\""))
        .collect::<Vec<_>>()
        .join(",");
    let expected_cf_s = agx_cf_s
        .iter()
        .map(|v| format!("\"{v}\""))
        .collect::<Vec<_>>()
        .join(",");
    let expected_cf_i = agx_cf_i
        .iter()
        .map(|v| format!("\"{v}\""))
        .collect::<Vec<_>>()
        .join(",");
    let expected_json = format!(
        "{{\"sha\":\"{}\",\"base\":{{\"outS\":[{}],\"outI\":[{}]}},\"cf\":{{\"outS\":[{}],\"outI\":[{}]}}}}",
        BLINDCORE_CLIENT_KERNEL_WASM_SHA256,
        expected_base_s,
        expected_base_i,
        expected_cf_s,
        expected_cf_i
    );
    assert_eq!(
        stdout, expected_json,
        "AGX G14X and live blindcore_client_kernel.wasm (ea3237e2) MUST match bit-for-bit"
    );
}

/// Law 4: 16-lane SWAR `(Z/4Z)^M` `i2` mod-4 group laws (identity, inverse, associativity,
/// commutativity, diff-roundtrip, 0 float opcodes) + bit-exact parity across 32-lane G14X
/// `AgxDevice` SIMDgroups vs live `blindcore_client_kernel.wasm` (`bc_i2_compose_mod4`).
#[test]
fn law4_agx_i2_swar_group_axioms_and_live_wasm_bit_exact_parity() {
    // Exhaustive all-16-pair scalar proof across every 2-bit lane position (0..16).
    for lane in 0u32..16 {
        let sh = lane * 2;
        for a in 0u32..4 {
            for b in 0u32..4 {
                let wa = a << sh;
                let wb = b << sh;
                let got = (swar_compose_i2_mod4_u32(wa, wb) >> sh) & 3;
                assert_eq!(got, (a + b) & 3, "lane={lane} a={a} b={b}");
                let inv = (swar_invert_i2_mod4_u32(wa) >> sh) & 3;
                assert_eq!((a + inv) & 3, 0, "inverse lane={lane} a={a}");
                let diff = swar_diff_i2_mod4_u32(wb, wa);
                assert_eq!(swar_compose_i2_mod4_u32(wa, diff), wb, "diff roundtrip");
            }
        }
    }

    let art = build_agx_i2_compose_swar_kernel().expect("build i2 SWAR kernel");
    for (_, _, insn) in disassemble_agx_code(&art.agx_code) {
        assert!(!is_fp_insn(&insn), "i2 SWAR must have 0 float instructions");
        assert!(!matches!(insn, AgxInsn::Raw16 { .. } | AgxInsn::Trap));
    }

    // 256 bytes = 64 u32 words = 2 full 32-lane SIMDgroups = 1,024 i2 weights.
    let mut rng = 0x12D3_17A0_4455_6677u64;
    let mut a = vec![0u8; 256];
    let mut b = vec![0u8; 256];
    for i in 0..256 {
        a[i] = (splitmix64_next(&mut rng) & 0xff) as u8;
        b[i] = (splitmix64_next(&mut rng) & 0xff) as u8;
    }
    let (agx_out, stats, _) = eval_agx_i2_compose_mod4_bytes(&a, &b).expect("AGX i2 SWAR dispatch");
    assert_eq!(stats.simdgroups_executed, 2);

    // Counterfactual: flip 1 bit in `b` -> output MUST change.
    let mut b_cf = b.clone();
    b_cf[17] ^= 0x01;
    let (agx_cf, _, _) = eval_agx_i2_compose_mod4_bytes(&a, &b_cf).expect("AGX i2 SWAR cf");
    assert_ne!(agx_cf, agx_out);

    // Cross-domain bit-exact parity against optional on-disk blindcore_client_kernel.wasm (ea3237e2).
    let Some(wasm_path) = resolve_blindcore_wasm_path() else {
        return;
    };
    let js = r#"
const fs = require("fs"), crypto = require("crypto");
const bytes = fs.readFileSync(process.argv[1]);
const sha = crypto.createHash("sha256").update(bytes).digest("hex");
if (sha !== process.argv[2]) throw new Error("wasm sha mismatch");
const ex = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
const p = JSON.parse(process.argv[3]);
ex.bc_arena_reset();
const n = p.a.length;
const pa = ex.bc_alloc(n), pb = ex.bc_alloc(n), po = ex.bc_alloc(n);
new Uint8Array(ex.memory.buffer, pa, n).set(p.a);
new Uint8Array(ex.memory.buffer, pb, n).set(p.b);
if (ex.bc_i2_compose_mod4(pa, pb, po, n) !== 0) throw new Error("bc_i2_compose_mod4 failed");
const got = Array.from(new Uint8Array(ex.memory.buffer, po, n));
process.stdout.write(JSON.stringify(got));
"#;
    let payload = format!("{{\"a\":{a:?},\"b\":{b:?}}}");
    let out = Command::new("node")
        .arg("-e")
        .arg(js)
        .arg(wasm_path)
        .arg(BLINDCORE_CLIENT_KERNEL_WASM_SHA256)
        .arg(payload)
        .output()
        .expect("invoke node for bc_i2_compose_mod4 parity");
    assert!(
        out.status.success(),
        "node i2 parity failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let got_json = String::from_utf8(out.stdout).expect("utf8");
    let expected_json = format!("{agx_out:?}").replace(' ', "");
    assert_eq!(
        got_json, expected_json,
        "AGX G14X 16-lane SWAR i2_compose_mod4 MUST match live blindcore_client_kernel.wasm bit-for-bit"
    );
}

/// Law 5: End-to-end pure-integer Tri-Modal RRF fusion (`rrf_fuse_trimodal_u32`) piped into
/// `E0_SORT_TOPK` (`e0_sort_topk_i64`) on G14X `AgxDevice` (0 float opcodes, branchless
/// stratum-miss handling, counterfactual rank-1 knockout, and bit-exact parity vs live
/// `blindcore_client_kernel.wasm` `ea3237e2`).
#[test]
fn law5_agx_rrf_fuse_to_e0_topk_pipeline_and_live_wasm_parity() {
    let art = build_agx_rrf_fuse_kernel().expect("build RRF fuse kernel");
    for (_, _, insn) in disassemble_agx_code(&art.agx_code) {
        assert!(!is_fp_insn(&insn), "rrf_fuse must have 0 float instructions");
        assert!(!matches!(insn, AgxInsn::Raw16 { .. } | AgxInsn::Trap));
    }

    // 64 documents (2 full 32-lane SIMDgroups), mixing all-miss (0,0,0), partial hits, and ties.
    let n = 64usize;
    let mut rng = 0x5252_4600_2026_1224u64;
    let mut r0 = Vec::with_capacity(n);
    let mut r1 = Vec::with_capacity(n);
    let mut r2 = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    for idx in 0..n {
        if idx == 0 {
            r0.push(0);
            r1.push(0);
            r2.push(0);
        } else if idx == 1 || idx == 2 {
            // Deliberate exact tie across doc 1 and doc 2 to exercise signed ID tiebreak!
            r0.push(3);
            r1.push(5);
            r2.push(0);
        } else {
            let a = (splitmix64_next(&mut rng) % 40) as u32;
            let b = (splitmix64_next(&mut rng) % 40) as u32;
            let c = (splitmix64_next(&mut rng) % 40) as u32;
            r0.push(a);
            r1.push(b);
            r2.push(c);
        }
        ids.push(if idx == 2 { -42i64 } else { (idx as i64) * 7 - 20 });
    }

    let (rrf_u32, rrf_stats, _) =
        eval_agx_rrf_fuse_trimodal(&r0, &r1, &r2, RRF_DEFAULT_K0).expect("AGX RRF fuse");
    assert_eq!(rrf_stats.simdgroups_executed, 2);
    assert_eq!(rrf_u32[0], 0, "all-zero stratum ranks must fuse to exact 0");
    assert_eq!(rrf_u32[1], rrf_u32[2], "identical ranks must fuse to identical RRF score");
    for i in 0..n {
        assert_eq!(rrf_u32[i], reference_rrf_score_u32(r0[i], r1[i], r2[i], RRF_DEFAULT_K0));
    }

    // Pipe AGX-fused RRF scores directly into AGX E0_SORT_TOPK!
    let scores_i64: Vec<i64> = rrf_u32.iter().map(|&s| i64::from(s)).collect();
    let k = 8usize;
    let (agx_top_s, agx_top_i, _, _) =
        eval_agx_e0_sort_topk_i64(&scores_i64, &ids, k).expect("AGX RRF -> E0_SORT_TOPK");
    let (ref_top_s, ref_top_i) = reference_e0_sort_topk_i64(&scores_i64, &ids, k).expect("ref");
    assert_eq!(agx_top_s, ref_top_s);
    assert_eq!(agx_top_i, ref_top_i);

    // Counterfactual: promote doc 0 from (0,0,0) to rank (1,1,1) -> MUST become #1!
    let mut r0_cf = r0.clone();
    let mut r1_cf = r1.clone();
    let mut r2_cf = r2.clone();
    r0_cf[0] = 1;
    r1_cf[0] = 1;
    r2_cf[0] = 1;
    let (rrf_cf, _, _) =
        eval_agx_rrf_fuse_trimodal(&r0_cf, &r1_cf, &r2_cf, RRF_DEFAULT_K0).expect("AGX RRF cf");
    let scores_cf: Vec<i64> = rrf_cf.iter().map(|&s| i64::from(s)).collect();
    let (_, agx_cf_i, _, _) =
        eval_agx_e0_sort_topk_i64(&scores_cf, &ids, k).expect("AGX RRF cf topk");
    assert_ne!(agx_cf_i, agx_top_i);
    assert_eq!(agx_cf_i[0], ids[0], "promoted (1,1,1) doc must take rank #1");

    // Verify exact parity with optional on-disk blindcore_client_kernel.wasm (ea3237e2) on fused RRF scores.
    let Some(wasm_path) = resolve_blindcore_wasm_path() else {
        return;
    };
    let js = r#"
const fs = require("fs"), crypto = require("crypto");
const bytes = fs.readFileSync(process.argv[1]);
if (crypto.createHash("sha256").update(bytes).digest("hex") !== process.argv[2]) throw new Error("sha");
const ex = new WebAssembly.Instance(new WebAssembly.Module(bytes), {}).exports;
const p = JSON.parse(process.argv[3]);
ex.bc_arena_reset();
const n = p.s.length, k = p.k;
const sp = ex.bc_alloc(n * 8), ip = ex.bc_alloc(n * 8), osp = ex.bc_alloc(k * 8), oip = ex.bc_alloc(k * 8);
new BigInt64Array(ex.memory.buffer, sp, n).set(p.s.map(BigInt));
new BigInt64Array(ex.memory.buffer, ip, n).set(p.i.map(BigInt));
if (ex.bc_e0_sort_topk_i64(sp, ip, n, k, osp, oip) !== 0) throw new Error("rc");
process.stdout.write(JSON.stringify({
  s: Array.from(new BigInt64Array(ex.memory.buffer, osp, k), String),
  i: Array.from(new BigInt64Array(ex.memory.buffer, oip, k), String),
}));
"#;
    let payload = format!(
        "{{\"s\":[{}],\"i\":[{}],\"k\":{}}}",
        scores_i64.iter().map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(","),
        ids.iter().map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(","),
        k,
    );
    let out = Command::new("node")
        .arg("-e")
        .arg(js)
        .arg(wasm_path)
        .arg(BLINDCORE_CLIENT_KERNEL_WASM_SHA256)
        .arg(payload)
        .output()
        .expect("node wasm RRF->topk parity");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let expected = format!(
        "{{\"s\":[{}],\"i\":[{}]}}",
        agx_top_s.iter().map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(","),
        agx_top_i.iter().map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(","),
    );
    assert_eq!(String::from_utf8(out.stdout).expect("utf8"), expected);
}
