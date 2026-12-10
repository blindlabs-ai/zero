#![forbid(unsafe_code)]

//! Wave `v0.4.16` Lane W3B (`O_W3B`) Nibble-LUT & Epilogue-Load Scan Laws:
//! - Law 1 (`NibbleLut`): `utf7_ascii_up_to`, `utf7_base64_up_to`, and an unseen synthetic
//!   rank-6 byte-class predicate compile to `Avx2OffloadRecommended`, `VecU8x32` (`lanes=32`),
//!   `spills == 0`, prove `Z3ProofScope::UniversalQFBV` (`TvVerdict::ProvenEquivalent`),
//!   preserve `orig_eval == opt_eval`, and match 0-ULP `ET_EXEC` across
//!   `[0, 1, 15, 31, 32, 33, 63, 64, 65, 137]`.
//! - Law 2 (`find_crlf` Epilogue-Load): hits `Avx2OffloadRecommended`, `packed_info.is_some()`,
//!   `spills == 0`, `UniversalQFBV`, `orig_eval == opt_eval`, and 0-ULP `ET_EXEC` across
//!   boundary and empty/short/31B/32B CRLF vectors.
//! - Law 3 (Counterfactual + Tamper): rank-9 (`> 8` row classes) fails closed (`assert_ne!`),
//!   and 1-byte `.text` tamper yields `TvVerdict::Counterexample` on BOTH `NibbleLut` and `find_crlf`.
//! - Law 4 (Hygiene): every `src/**/*.rs < 40,000 B`, `scan_lut.rs < 30,000 B`, pure 7-bit ASCII,
//!   zero `.clamp(` / suppressions / crate hardcoding / debug probes.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::{Path, PathBuf};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::SelectedClass;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::CertifiedArtifact;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::Op;
use zero::monoid::{
    ByteClassPred, CanonVecAlgebraKind, classify_vec_algebra_raw, extract_byte_class_pred_for_scan,
    factor_nibble_lut,
};
use zero::tv::{TvVerdict, Z3ProofScope, verify_emitted_kernel_bytes};

const Z3_TIMEOUT_MS: u64 = 60_000;
const TEST_LENS: [usize; 10] = [0, 1, 15, 31, 32, 33, 63, 64, 65, 137];

const UTF7_ASCII_SRC: &str = r#"
pub fn utf7_ascii_up_to(bytes: &[u8]) -> usize {
    for (i, &byte) in bytes.into_iter().enumerate() {
        if byte == b'+' || byte >= 0x80 {
            return i;
        }
    }
    bytes.len()
}
"#;

const UTF7_BASE64_SRC: &str = r#"
pub fn utf7_base64_up_to(bytes: &[u8]) -> usize {
    for (i, &byte) in bytes.into_iter().enumerate() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => {
                return i;
            }
        }
    }
    bytes.len()
}
"#;

const SYNTHETIC_RANK6_SRC: &str = r#"
pub fn synthetic_rank6_scan(bytes: &[u8]) -> Option<usize> {
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            0x10..=0x13 | 0x22..=0x27 | 0x31..=0x34 | 0x45..=0x48 | 0x52..=0x55 | 0x61..=0x69 => {
                return Some(i);
            }
            _ => {}
        }
    }
    None
}
"#;

const FIND_CRLF_SRC: &str = r#"
pub fn find_crlf(b: &[u8]) -> Option<usize> {
    let cr = b.iter().position(|c| *c == b'\r')?;
    let maybe_lf = b.get(cr + 1)?;
    if *maybe_lf == b'\n' { Some(cr) } else { None }
}
"#;

const RANK9_COUNTERFACTUAL_SRC: &str = r#"
pub fn rank9_scattered_scan(bytes: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == 0x00
            || b == 0x11
            || b == 0x22
            || b == 0x33
            || b == 0x44
            || b == 0x55
            || b == 0x66
            || b == 0x77
            || b == 0x88
        {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

fn count_vex_ymm_insns(obj: &CompiledX86) -> usize {
    let start = obj.witness.layout.code_offset;
    let end = start + obj.witness.layout.code_len;
    let code = &obj.witness.bytes[start..end];
    let mut n = 0usize;
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            let is_ymm = match *s.first().unwrap_or(&0) {
                0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
                0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
                _ => false,
            };
            if is_ymm {
                n += 1;
            }
            off += len;
        }
    }
    n
}

fn compile_verify_scan(
    tag: &str,
    src: &str,
    expect_nibble_lut: bool,
) -> (
    zero::ir::Function,
    zero::cli::CertifiedFunctionBundle,
    CompiledX86,
) {
    let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
    let func = rmod.functions[rmod.entry].clone();
    func.validate().expect("raw MIR IR valid");

    let (bundle, _elf, assess) =
        compile_and_classify_native_elf(&func).unwrap_or_else(|e| panic!("{tag}: {e}"));
    let ir = bundle.opt.optimized.func.clone();
    ir.validate().expect("optimized IR valid");
    assert_eq!(
        ir.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0,
        "{tag}: expected 0 HostEffect nodes"
    );

    let va = classify_vec_algebra_raw(&ir, None, false)
        .unwrap_or_else(|e| panic!("{tag}: classify_vec_algebra_raw failed: {e:?}"));
    match &va.kind {
        CanonVecAlgebraKind::BytePredScan(plan) => {
            if expect_nibble_lut {
                let ef = plan
                    .early_flag
                    .unwrap_or_else(|| panic!("{tag}: expected early_flag"));
                let pred = extract_byte_class_pred_for_scan(&ir, plan.theta_body, ef, plan.tb_i)
                    .unwrap_or_else(|| panic!("{tag}: expected extractable ByteClassPred"));
                assert!(
                    matches!(pred, ByteClassPred::NibbleLut { .. }),
                    "{tag}: expected ByteClassPred::NibbleLut, got {pred:?}"
                );
            }
        }
        other => panic!("{tag}: expected BytePredScan, got {other:?}"),
    }

    assert_eq!(
        assess.tier,
        OffloadTier::Avx2OffloadRecommended,
        "{tag}: expected Avx2OffloadRecommended, got {:?} ({})",
        assess.tier,
        assess.reason
    );
    let packed = bundle
        .lowered
        .packed_info
        .unwrap_or_else(|| panic!("{tag}: expected packed_info.is_some()"));
    assert_eq!(packed.class, SelectedClass::VecU8x32, "{tag}: VecU8x32");
    assert_eq!(packed.lanes, 32, "{tag}: lanes=32");
    assert_eq!(
        bundle.lowered.reg_map.spills, 0,
        "{tag}: expected 0 spills, got {}",
        bundle.lowered.reg_map.spills
    );
    assert_eq!(
        bundle.lowered.reg_map.hot_spills, 0,
        "{tag}: expected 0 hot_spills"
    );

    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("{tag}: expected X86Object");
    };
    let obj = obj.clone();
    assert!(
        count_vex_ymm_insns(&obj) > 0,
        "{tag}: expected >= 1 genuine 256-bit 0xC4/0xC5 %ymm instruction"
    );

    let rep = verify_emitted_kernel_bytes(&ir, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
        .unwrap_or_else(|e| panic!("{tag}: verify_emitted_kernel_bytes: {e}"));
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected ProvenEquivalent, got {:?}",
        rep.verdict
    );
    assert_eq!(
        rep.proof_scope,
        Z3ProofScope::UniversalQFBV,
        "{tag}: expected UniversalQFBV, got {:?}",
        rep.proof_scope
    );

    (func, bundle, obj)
}

fn eval_usize(func: &zero::ir::Function, input: &[u8]) -> usize {
    let mut bufs = vec![input.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>()];
    let out = func.eval(&[], &mut bufs).expect("IR eval");
    assert_eq!(out.len(), 1, "expected [U64] IR return");
    out[0] as usize
}

fn eval_option_usize(func: &zero::ir::Function, input: &[u8]) -> Option<usize> {
    let mut bufs = vec![input.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>()];
    let out = func.eval(&[], &mut bufs).expect("IR eval");
    assert_eq!(out.len(), 2, "expected [Bool, U64] IR return");
    if (out[0] & 1) != 0 {
        Some(out[1] as usize)
    } else {
        None
    }
}

fn exec_usize(bundle: &zero::cli::CertifiedFunctionBundle, tag: &str, input: &[u8]) -> usize {
    let exec = compile_x86_64_exec(
        &bundle.lowered,
        &ExecSpec {
            buf_inputs: vec![input.to_vec()],
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec: {e}"));
    let out = run_live_elf_exec(tag, &exec.elf_bytes);
    assert_eq!(
        out.len(),
        8,
        "{tag}: expected 8-byte [U64] RAX stdout, got {}",
        out.len()
    );
    u64::from_le_bytes(out[0..8].try_into().unwrap()) as usize
}

fn exec_option_usize(
    bundle: &zero::cli::CertifiedFunctionBundle,
    tag: &str,
    input: &[u8],
) -> Option<usize> {
    let exec = compile_x86_64_exec(
        &bundle.lowered,
        &ExecSpec {
            buf_inputs: vec![input.to_vec()],
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec: {e}"));
    let out = run_live_elf_exec(tag, &exec.elf_bytes);
    assert_eq!(
        out.len(),
        16,
        "{tag}: expected 16-byte [Bool, U64] RAX/RDX stdout, got {}",
        out.len()
    );
    let disc = u64::from_le_bytes(out[0..8].try_into().unwrap());
    let payload = u64::from_le_bytes(out[8..16].try_into().unwrap());
    if (disc & 1) != 0 {
        Some(payload as usize)
    } else {
        None
    }
}

fn verify_usize_scan_parity(
    tag: &str,
    raw_ir: &zero::ir::Function,
    bundle: &zero::cli::CertifiedFunctionBundle,
    pass_pool: &[u8],
    hit_pool: &[u8],
    oracle: fn(&[u8]) -> usize,
) {
    let mut seed = 0x517C_C1B7_2722_0A95_u64;
    for &len in &TEST_LENS {
        let mut clean = vec![0u8; len];
        for b in &mut clean {
            let idx = (splitmix64(&mut seed) as usize) % pass_pool.len();
            *b = pass_pool[idx];
        }
        let exp_clean = oracle(&clean);
        let orig_clean = eval_usize(raw_ir, &clean);
        let opt_clean = eval_usize(&bundle.opt.optimized.func, &clean);
        assert_eq!(
            orig_clean, opt_clean,
            "{tag}: orig_eval != opt_eval len={len}"
        );
        assert_eq!(orig_clean, exp_clean, "{tag}: clean oracle len={len}");
        if len > 0 {
            let got_clean = exec_usize(bundle, tag, &clean);
            assert_eq!(got_clean, exp_clean, "{tag}: clean len={len} ET_EXEC");

            let mut hit_a = clean.clone();
            let pos = (splitmix64(&mut seed) as usize) % len;
            hit_a[pos] = hit_pool[(splitmix64(&mut seed) as usize) % hit_pool.len()];
            let exp_hit = oracle(&hit_a);
            assert_eq!(
                eval_usize(raw_ir, &hit_a),
                eval_usize(&bundle.opt.optimized.func, &hit_a)
            );
            let got_hit = exec_usize(bundle, tag, &hit_a);
            assert_eq!(got_hit, exp_hit, "{tag}: hit len={len} pos={pos} ET_EXEC");
            assert_ne!(
                got_hit, got_clean,
                "{tag}: counterfactual hit vs clean len={len}"
            );

            let mut hit_tail = clean;
            hit_tail[len - 1] = hit_pool[0];
            assert_eq!(
                exec_usize(bundle, tag, &hit_tail),
                oracle(&hit_tail),
                "{tag}: hit_tail len={len} ET_EXEC"
            );
        }
    }
}

fn verify_option_scan_parity(
    tag: &str,
    raw_ir: &zero::ir::Function,
    bundle: &zero::cli::CertifiedFunctionBundle,
    pass_pool: &[u8],
    hit_pool: &[u8],
    oracle: fn(&[u8]) -> Option<usize>,
) {
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    for &len in &TEST_LENS {
        let mut clean = vec![0u8; len];
        for b in &mut clean {
            let idx = (splitmix64(&mut seed) as usize) % pass_pool.len();
            *b = pass_pool[idx];
        }
        let exp_clean = oracle(&clean);
        let orig_clean = eval_option_usize(raw_ir, &clean);
        let opt_clean = eval_option_usize(&bundle.opt.optimized.func, &clean);
        assert_eq!(
            orig_clean, opt_clean,
            "{tag}: orig_eval != opt_eval len={len}"
        );
        assert_eq!(orig_clean, exp_clean, "{tag}: clean oracle len={len}");
        if len > 0 {
            let got_clean = exec_option_usize(bundle, tag, &clean);
            assert_eq!(got_clean, exp_clean, "{tag}: clean len={len} ET_EXEC");

            let mut hit_a = clean.clone();
            let pos = (splitmix64(&mut seed) as usize) % len;
            hit_a[pos] = hit_pool[(splitmix64(&mut seed) as usize) % hit_pool.len()];
            let exp_hit = oracle(&hit_a);
            assert_eq!(
                eval_option_usize(raw_ir, &hit_a),
                eval_option_usize(&bundle.opt.optimized.func, &hit_a)
            );
            let got_hit = exec_option_usize(bundle, tag, &hit_a);
            assert_eq!(got_hit, exp_hit, "{tag}: hit len={len} pos={pos} ET_EXEC");
            assert_ne!(
                got_hit, got_clean,
                "{tag}: counterfactual hit vs clean len={len}"
            );

            let mut hit_tail = clean;
            hit_tail[len - 1] = hit_pool[0];
            assert_eq!(
                exec_option_usize(bundle, tag, &hit_tail),
                oracle(&hit_tail),
                "{tag}: hit_tail len={len} ET_EXEC"
            );
        }
    }
}

#[test]
fn law1_nibble_lut_utf7_and_synthetic_rank6_universal_and_et_exec() {
    let (ascii_raw, ascii_b, _) = compile_verify_scan("utf7_ascii_up_to", UTF7_ASCII_SRC, true);
    let ascii_pass: Vec<u8> = (0u8..0x80).filter(|&b| b != b'+').collect();
    verify_usize_scan_parity(
        "utf7_ascii_up_to",
        &ascii_raw,
        &ascii_b,
        &ascii_pass,
        &[b'+', 0x80, 0xA5, 0xFF],
        |s| {
            s.iter()
                .position(|&b| b == b'+' || b >= 0x80)
                .unwrap_or(s.len())
        },
    );

    let (b64_raw, b64_b, _) = compile_verify_scan("utf7_base64_up_to", UTF7_BASE64_SRC, true);
    let b64_pass: Vec<u8> = (b'a'..=b'z')
        .chain(b'A'..=b'Z')
        .chain(b'0'..=b'9')
        .chain([b'+', b'/'])
        .collect();
    verify_usize_scan_parity(
        "utf7_base64_up_to",
        &b64_raw,
        &b64_b,
        &b64_pass,
        &[b'-', b'=', b' ', 0x00, 0xFF],
        |s| {
            s.iter()
                .position(|&b| !matches!(b, b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/'))
                .unwrap_or(s.len())
        },
    );

    let (r6_raw, r6_b, _) = compile_verify_scan("synthetic_rank6_scan", SYNTHETIC_RANK6_SRC, true);
    let r6_hits = [
        0x10u8, 0x13, 0x22, 0x27, 0x31, 0x34, 0x45, 0x48, 0x52, 0x55, 0x61, 0x69,
    ];
    let r6_pass: Vec<u8> = (0u8..=255)
        .filter(|&b| {
            !matches!(
                b,
                0x10..=0x13 | 0x22..=0x27 | 0x31..=0x34 | 0x45..=0x48 | 0x52..=0x55 | 0x61..=0x69
            )
        })
        .collect();
    verify_option_scan_parity(
        "synthetic_rank6_scan",
        &r6_raw,
        &r6_b,
        &r6_pass,
        &r6_hits,
        |s| {
            s.iter().position(|&b| {
                matches!(
                    b,
                    0x10..=0x13 | 0x22..=0x27 | 0x31..=0x34 | 0x45..=0x48 | 0x52..=0x55 | 0x61..=0x69
                )
            })
        },
    );
}

#[test]
fn law2_find_crlf_epilogue_load_universal_and_et_exec() {
    let (raw_ir, bundle, _) = compile_verify_scan("find_crlf", FIND_CRLF_SRC, false);
    let oracle = |b: &[u8]| -> Option<usize> {
        let cr = b.iter().position(|c| *c == b'\r')?;
        let maybe_lf = b.get(cr + 1)?;
        if *maybe_lf == b'\n' { Some(cr) } else { None }
    };

    let mut vec31_cr = vec![b'a'; 31];
    vec31_cr.push(b'\r');
    let mut vec31_crlf = vec![b'a'; 31];
    vec31_crlf.extend_from_slice(b"\r\n");
    let mut vec32_crlf = vec![b'a'; 32];
    vec32_crlf.extend_from_slice(b"\r\n");
    let mut vec65_crlf = vec![b'a'; 65];
    vec65_crlf.extend_from_slice(b"\r\n");

    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", b"".to_vec()),
        ("abcd", b"abcd".to_vec()),
        ("single_cr", b"\r".to_vec()),
        ("cr_x", b"\rx".to_vec()),
        ("ab_crlf_cd", b"ab\r\ncd".to_vec()),
        ("31a_cr", vec31_cr),
        ("31a_crlf", vec31_crlf),
        ("32a_crlf", vec32_crlf),
        ("65a_crlf", vec65_crlf),
    ];

    for (label, input) in &cases {
        let expected = oracle(input);
        let orig_val = eval_option_usize(&raw_ir, input);
        let opt_val = eval_option_usize(&bundle.opt.optimized.func, input);
        assert_eq!(
            orig_val, opt_val,
            "find_crlf {label}: orig_eval != opt_eval"
        );
        assert_eq!(orig_val, expected, "find_crlf {label}: IR oracle mismatch");
        if !input.is_empty() {
            let got = exec_option_usize(&bundle, &format!("find_crlf_{label}"), input);
            assert_eq!(got, expected, "find_crlf {label}: ET_EXEC 0-ULP mismatch");
        }
    }
}

fn collect_vex_imm_or_opc_positions(obj: &CompiledX86) -> Vec<usize> {
    let mut positions = Vec::new();
    let code_len = obj.witness.layout.code_len.min(obj.code_bytes.len());
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if off + len > code_len {
                break;
            }
            let s = &obj.code_bytes[off..off + len];
            let is_ymm_vex = match *s.first().unwrap_or(&0) {
                0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
                0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
                _ => false,
            };
            if is_ymm_vex {
                positions.push(off + len - 1);
                if len >= 5 {
                    positions.push(off + len - 2);
                }
            }
            off += len;
        }
    }
    positions
}

fn assert_one_byte_text_tamper_kills(
    tag: &str,
    bundle: &zero::cli::CertifiedFunctionBundle,
    obj: &CompiledX86,
) {
    let ir = &bundle.opt.optimized.func;
    let positions = collect_vex_imm_or_opc_positions(obj);
    assert!(
        !positions.is_empty(),
        "{tag}: expected VEX YMM positions for 1-byte tamper"
    );

    let mut killed = false;
    'scan: for pos in positions.into_iter().rev() {
        let orig = obj.code_bytes[pos];
        for mask in [0x01u8, 0x04u8] {
            let mut mutated = obj.code_bytes.clone();
            mutated[pos] = orig ^ mask;
            if let Ok(rep) = verify_emitted_kernel_bytes(ir, &obj.witness, &mutated, None, 5_000)
                && let TvVerdict::Counterexample(m) = rep.verdict
            {
                assert!(!m.is_empty(), "{tag}: empty SAT model");
                assert_ne!(TvVerdict::ProvenEquivalent, TvVerdict::Counterexample(m));
                killed = true;
                break 'scan;
            }
        }
    }
    assert!(
        killed,
        "{tag}: expected 1-byte .text tamper to yield TvVerdict::Counterexample"
    );
}

#[test]
fn law3_rank9_counterfactual_fail_closed_and_text_tamper() {
    let mut rank6_mask = [0u64; 4];
    for b in [0x01u8, 0x03, 0x12, 0x14, 0x25, 0x36, 0x37, 0x48, 0x59, 0x5A] {
        rank6_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    let rank6_pred = factor_nibble_lut(rank6_mask);
    assert!(rank6_pred.is_some(), "rank-6 mask must factor");

    let mut rank9_mask = [0u64; 4];
    for hi in 0u8..9 {
        let b = (hi << 4) | hi;
        rank9_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
    let rank9_pred = factor_nibble_lut(rank9_mask);
    assert_eq!(rank9_pred, None, "rank-9 mask must fail closed");
    assert_ne!(rank9_pred, rank6_pred);

    let rmod = compile_source_via_rustc_mir("rank9_scattered_scan", RANK9_COUNTERFACTUAL_SRC)
        .expect("compile rank9");
    let func = &rmod.functions[rmod.entry];
    let (r9_bundle, _elf, r9_assess) =
        compile_and_classify_native_elf(func).expect("rank9 compile_and_classify");
    let r9_ir = &r9_bundle.opt.optimized.func;
    if let Ok(va) = classify_vec_algebra_raw(r9_ir, None, false) {
        assert!(
            !matches!(va.kind, CanonVecAlgebraKind::BytePredScan(_)),
            "rank-9 counterfactual must NOT classify as BytePredScan, got {:?}",
            va.kind
        );
    }
    assert!(
        r9_bundle.lowered.packed_info.is_none(),
        "rank-9 counterfactual must keep packed_info == None, got tier {:?}",
        r9_assess.tier
    );

    let (_, utf7_b, utf7_obj) = compile_verify_scan("utf7_ascii_up_to", UTF7_ASCII_SRC, true);
    assert_one_byte_text_tamper_kills("utf7_ascii_up_to", &utf7_b, &utf7_obj);

    let (_, b64_b, b64_obj) = compile_verify_scan("utf7_base64_up_to", UTF7_BASE64_SRC, true);
    assert_one_byte_text_tamper_kills("utf7_base64_up_to", &b64_b, &b64_obj);

    let (_, crlf_b, crlf_obj) = compile_verify_scan("find_crlf", FIND_CRLF_SRC, false);
    assert_one_byte_text_tamper_kills("find_crlf", &crlf_b, &crlf_obj);
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read_dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn law4_o_w3b_hygiene_and_size_gate() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut all_src = Vec::new();
    collect_rs_files(&root.join("src"), &mut all_src);
    for path in &all_src {
        let meta = fs::metadata(path).expect("metadata");
        assert!(
            meta.len() < 40_000,
            "{} exceeded 40,000 B ({})",
            path.display(),
            meta.len()
        );
    }

    let scan_lut_path = root.join("src/asm/isle/monoid_avx2/ops/scan_lut.rs");
    let scan_lut_len = fs::metadata(&scan_lut_path)
        .expect("scan_lut metadata")
        .len();
    assert!(
        scan_lut_len < 30_000,
        "scan_lut.rs exceeded 30,000 B ({scan_lut_len})"
    );

    let mut w3b_files = vec![
        root.join("src/opt/struct_soa/byte_scan_norm.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/epilogue_const.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/guard_epilogue.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/mod.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/nibble_lut_scan.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/packed_info.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/scan_lut.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/tail.rs"),
    ];
    collect_rs_files(&root.join("src/monoid"), &mut w3b_files);

    let forbidden_names = [
        "memchr",
        "encoding_rs",
        "simdutf",
        "mail_parser",
        "bstr::",
        "utf7_ascii_up_to",
        "utf7_base64_up_to",
        "find_crlf",
        "crlf",
    ];
    let forbidden_probe = concat!("diag", "_");
    for path in w3b_files {
        let body = fs::read_to_string(&path).expect("read O_W3B file");
        assert!(body.is_ascii(), "{} contains non-ASCII", path.display());
        assert!(
            !body.contains(".clamp("),
            "{} contains .clamp(",
            path.display()
        );
        assert!(
            !body.contains("#[allow(") && !body.contains("#[expect(") && !body.contains("#[ignore"),
            "{} contains lint/test suppression",
            path.display()
        );
        assert!(
            !body.contains(forbidden_probe),
            "{} contains debug probe remnant",
            path.display()
        );
        let lower = body.to_ascii_lowercase();
        for bad in forbidden_names {
            assert!(
                !lower.contains(bad),
                "{} contains forbidden crate/kernel name {bad}",
                path.display()
            );
        }
    }

    let test_body = fs::read_to_string(root.join("tests/v0416_w3b_nibble_lut_scan_laws.rs"))
        .expect("read test");
    assert!(test_body.is_ascii(), "test file contains non-ASCII");
    assert!(
        !test_body.contains(forbidden_probe),
        "test file still contains debug probe remnant"
    );
}
