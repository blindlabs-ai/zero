#![forbid(unsafe_code)]

//! Wave `v0.4.16` Lane W2B (`O_W2B`) Byte-Class Scan Laws:
//! - Law 1 (`ConstSet` + `Option<usize>`): `count_spaces` (`{32, 9}`, `[Bool, U64]` 16-byte
//!   `ET_EXEC` stdout `RAX`/`RDX`), `find_any3` (`{32, 9, 10}`), `find_any4` (`{32, 9, 10, 13}`),
//!   and `is_ws_only` (`{32, 9}` negated `bool`) hit `Avx2OffloadRecommended`, `packed_info.is_some()`,
//!   `spills == 0`, Z3 `TvVerdict::ProvenEquivalent`, and `0-ULP` parity across lengths
//!   `0, 1, 15, 31, 32, 33, 63, 64, 65, 137` (`len=0` via IR + Z3, `len>=1` via live `ET_EXEC`).
//! - Law 2 (`Range`): `is_ascii_bytes` (`[0, 127]`), `first_non_digit` (`[48, 57]` `Option<usize>`),
//!   and `first_non_upper` (`[65, 90]` `Option<usize>`) hit `Avx2OffloadRecommended`,
//!   `packed_info.is_some()`, `spills == 0`, Z3 `TvVerdict::ProvenEquivalent`, and `0-ULP` parity
//!   across lengths `0, 1, 15, 31, 32, 33, 63, 64, 65, 137`.
//! - Law 3 (Counterfactual + Tamper Kill): mutating loop, tautological `[0, 255]`, and non-set
//!   5-byte scattered loop fail closed; 1-byte `.text` mutation kills AVX2 byte-class kernels
//!   (`TvVerdict::Counterexample`, `assert_ne!`).
//! - Law 4 (Hygiene): `src/**/*.rs < 40,000 B`, `scan_lut.rs < 30,000 B`, pure 7-bit ASCII,
//!   zero crate/kernel names in `O_W2B`, zero `.clamp(` / suppressions / probe remnants.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::{Path, PathBuf};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::CertifiedArtifact;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::Op;
use zero::monoid::{CanonVecAlgebraKind, classify_vec_algebra_raw};
use zero::opt::monoid_vec::classify_monoid_theta;
use zero::tv::{TvVerdict, verify_compiled_monoid_online_elf, verify_emitted_kernel_bytes};

const Z3_TIMEOUT_MS: u64 = 60_000;
const TEST_LENS: [usize; 10] = [0, 1, 15, 31, 32, 33, 63, 64, 65, 137];

const COUNT_SPACES_SRC: &str = r#"
pub fn count_spaces(line: &[u8]) -> Option<usize> {
    for (i, ch) in line.iter().enumerate() {
        if *ch != b' ' && *ch != b'\t' {
            return Some(i);
        }
    }
    None
}
"#;

const FIND_ANY3_SRC: &str = r#"
pub fn find_any3(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b == b' ' || b == b'\t' || b == b'\n' {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

const FIND_ANY4_SRC: &str = r#"
pub fn find_any4(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b == b' ' || b == b'\t' || b == b'\n' || b == b'\r' {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

const IS_WS_ONLY_SRC: &str = r#"
pub fn is_ws_only(s: &[u8]) -> bool {
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b != b' ' && b != b'\t' {
            return false;
        }
        i += 1;
    }
    true
}
"#;

const IS_ASCII_SRC: &str = r#"
pub fn is_ascii_bytes(s: &[u8]) -> bool {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] >= 0x80 {
            return false;
        }
        i += 1;
    }
    true
}
"#;

const FIRST_NON_DIGIT_SRC: &str = r#"
pub fn first_non_digit(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b < b'0' || b > b'9' {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

const FIRST_NON_UPPER_SRC: &str = r#"
pub fn first_non_upper(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b < b'A' || b > b'Z' {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

const MUTATING_SCAN_SRC: &str = r#"
pub fn mutating_scan(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    let mut acc = 1u64;
    while i < s.len() {
        acc = acc.wrapping_mul(131).wrapping_add(s[i] as u64);
        if (acc & 0xFF) == 0x5A {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

const TAUTOLOGICAL_RANGE_SRC: &str = r#"
pub fn tautological_range(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b <= 255u8 {
            i += 1;
            continue;
        }
        return Some(i);
    }
    None
}
"#;

const NON_SET_SCATTERED_SRC: &str = r#"
pub fn non_set_scattered(s: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b == 1 || b == 7 || b == 19 || b == 42 || b == 99 {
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

fn compile_verify_byte_scan(
    tag: &str,
    src: &str,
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
    assert!(
        matches!(va.kind, CanonVecAlgebraKind::BytePredScan(_)),
        "{tag}: expected BytePredScan, got {:?}",
        va.kind
    );
    assert_eq!(
        assess.tier,
        OffloadTier::Avx2OffloadRecommended,
        "{tag}: expected Avx2OffloadRecommended, got {:?} ({})",
        assess.tier,
        assess.reason
    );
    assert!(
        bundle.lowered.packed_info.is_some(),
        "{tag}: expected packed_info.is_some()"
    );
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

    if classify_monoid_theta(&ir).is_some() {
        let rep = verify_compiled_monoid_online_elf(&ir, &obj, None, 20_000)
            .unwrap_or_else(|e| panic!("{tag}: verify_compiled_monoid_online_elf: {e}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: expected ProvenEquivalent (UNSAT), got {:?}",
            rep.verdict
        );
    } else {
        let rep =
            verify_emitted_kernel_bytes(&ir, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| panic!("{tag}: verify_emitted_kernel_bytes: {e}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: expected ProvenEquivalent (UNSAT), got {:?}",
            rep.verdict
        );
    }
    (func, bundle, obj)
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

fn eval_bool(func: &zero::ir::Function, input: &[u8]) -> bool {
    let mut bufs = vec![input.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>()];
    let out = func.eval(&[], &mut bufs).expect("IR eval");
    assert_eq!(out.len(), 1, "expected [Bool] IR return");
    (out[0] & 1) != 0
}

fn exec_option_usize(
    bundle: &zero::cli::CertifiedFunctionBundle,
    tag: &str,
    input: &[u8],
    scalar_args: &[i64],
) -> Option<usize> {
    let exec = compile_x86_64_exec(
        &bundle.lowered,
        &ExecSpec {
            buf_inputs: vec![input.to_vec()],
            scalar_args: scalar_args.to_vec(),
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

fn exec_bool(bundle: &zero::cli::CertifiedFunctionBundle, tag: &str, input: &[u8]) -> bool {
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
        "{tag}: expected 8-byte [Bool] RAX stdout, got {}",
        out.len()
    );
    (u64::from_le_bytes(out[0..8].try_into().unwrap()) & 1) != 0
}

fn verify_option_scan_parity(
    tag: &str,
    raw_ir: &zero::ir::Function,
    bundle: &zero::cli::CertifiedFunctionBundle,
    fill_pool: &[u8],
    hit_pool: &[u8],
    oracle: fn(&[u8]) -> Option<usize>,
) {
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    for &len in &TEST_LENS {
        let mut clean = vec![0u8; len];
        for b in &mut clean {
            let idx = (splitmix64(&mut seed) as usize) % fill_pool.len();
            *b = fill_pool[idx];
        }
        let exp_clean = oracle(&clean);
        assert_eq!(
            eval_option_usize(raw_ir, &clean),
            exp_clean,
            "{tag}: raw IR clean len={len}"
        );
        assert_eq!(
            eval_option_usize(&bundle.opt.optimized.func, &clean),
            exp_clean,
            "{tag}: opt IR clean len={len}"
        );
        if len > 0 {
            let got_clean = exec_option_usize(bundle, tag, &clean, &[]);
            assert_eq!(
                got_clean, exp_clean,
                "{tag}: clean len={len} ET_EXEC mismatch"
            );

            let mut hit_a = clean.clone();
            let pos_a = (splitmix64(&mut seed) as usize) % len;
            hit_a[pos_a] = hit_pool[(splitmix64(&mut seed) as usize) % hit_pool.len()];
            let got_a = exec_option_usize(bundle, tag, &hit_a, &[]);
            assert_eq!(
                got_a,
                oracle(&hit_a),
                "{tag}: hit_a len={len} pos={pos_a} ET_EXEC mismatch"
            );
            assert_ne!(
                got_a, got_clean,
                "{tag}: counterfactual hit_a vs clean len={len}"
            );

            let mut hit_tail = clean;
            hit_tail[len - 1] = hit_pool[0];
            assert_eq!(
                exec_option_usize(bundle, tag, &hit_tail, &[]),
                oracle(&hit_tail),
                "{tag}: hit_tail len={len} ET_EXEC mismatch"
            );
        }
    }
}

fn verify_bool_scan_parity(
    tag: &str,
    raw_ir: &zero::ir::Function,
    bundle: &zero::cli::CertifiedFunctionBundle,
    pass_pool: &[u8],
    fail_pool: &[u8],
    oracle: fn(&[u8]) -> bool,
) {
    let mut seed = 0xD1B5_4A32_D192_ED03_u64;
    for &len in &TEST_LENS {
        let mut all_pass = vec![0u8; len];
        for b in &mut all_pass {
            let idx = (splitmix64(&mut seed) as usize) % pass_pool.len();
            *b = pass_pool[idx];
        }
        let exp_pass = oracle(&all_pass);
        assert_eq!(
            eval_bool(raw_ir, &all_pass),
            exp_pass,
            "{tag}: raw IR all_pass len={len}"
        );
        assert_eq!(
            eval_bool(&bundle.opt.optimized.func, &all_pass),
            exp_pass,
            "{tag}: opt IR all_pass len={len}"
        );
        if len > 0 {
            let got_pass = exec_bool(bundle, tag, &all_pass);
            assert_eq!(
                got_pass, exp_pass,
                "{tag}: all_pass len={len} ET_EXEC mismatch"
            );

            let mut has_fail = all_pass;
            let pos = (splitmix64(&mut seed) as usize) % len;
            has_fail[pos] = fail_pool[(splitmix64(&mut seed) as usize) % fail_pool.len()];
            let got_fail = exec_bool(bundle, tag, &has_fail);
            assert_eq!(
                got_fail,
                oracle(&has_fail),
                "{tag}: has_fail len={len} pos={pos} ET_EXEC mismatch"
            );
            assert_ne!(
                got_pass, got_fail,
                "{tag}: counterfactual all_pass vs has_fail len={len}"
            );

            let mut tail_fail = vec![pass_pool[0]; len];
            tail_fail[len - 1] = fail_pool[0];
            assert_eq!(
                exec_bool(bundle, tag, &tail_fail),
                oracle(&tail_fail),
                "{tag}: tail_fail len={len} ET_EXEC mismatch"
            );
        }
    }
}

#[test]
fn law1_const_set_byte_class_scan_avx2_z3_and_et_exec() {
    let (cs_raw, cs_b, _) = compile_verify_byte_scan("count_spaces", COUNT_SPACES_SRC);
    verify_option_scan_parity(
        "count_spaces",
        &cs_raw,
        &cs_b,
        &[b' ', b'\t'],
        &[b'a', b'0', b'\n', 0xFF],
        |line| line.iter().position(|&b| b != b' ' && b != b'\t'),
    );

    let (any3_raw, any3_b, _) = compile_verify_byte_scan("find_any3", FIND_ANY3_SRC);
    verify_option_scan_parity(
        "find_any3",
        &any3_raw,
        &any3_b,
        &[b'a', b'z', b'0', 0x80, 0xFF],
        &[b' ', b'\t', b'\n'],
        |s| {
            s.iter()
                .position(|&b| b == b' ' || b == b'\t' || b == b'\n')
        },
    );

    let (any4_raw, any4_b, _) = compile_verify_byte_scan("find_any4", FIND_ANY4_SRC);
    verify_option_scan_parity(
        "find_any4",
        &any4_raw,
        &any4_b,
        &[b'x', b'1', b'_', 0xFE],
        &[b' ', b'\t', b'\n', b'\r'],
        |s| {
            s.iter()
                .position(|&b| b == b' ' || b == b'\t' || b == b'\n' || b == b'\r')
        },
    );

    let (ws_raw, ws_b, _) = compile_verify_byte_scan("is_ws_only", IS_WS_ONLY_SRC);
    verify_bool_scan_parity(
        "is_ws_only",
        &ws_raw,
        &ws_b,
        &[b' ', b'\t'],
        &[b'a', b'\n', 0, 0xFF],
        |s| s.iter().all(|&b| b == b' ' || b == b'\t'),
    );
}

#[test]
fn law2_range_byte_class_scan_avx2_z3_and_et_exec() {
    let (ascii_raw, ascii_b, _) = compile_verify_byte_scan("is_ascii_bytes", IS_ASCII_SRC);
    verify_bool_scan_parity(
        "is_ascii_bytes",
        &ascii_raw,
        &ascii_b,
        &[0x00, b' ', b'A', b'z', 0x7F],
        &[0x80, 0x81, 0xC0, 0xFF],
        |s| s.iter().all(|&b| b < 0x80),
    );

    let (digit_raw, digit_b, _) = compile_verify_byte_scan("first_non_digit", FIRST_NON_DIGIT_SRC);
    let digits: Vec<u8> = (b'0'..=b'9').collect();
    verify_option_scan_parity(
        "first_non_digit",
        &digit_raw,
        &digit_b,
        &digits,
        &[b'0' - 1, b'9' + 1, b'a', 0x00, 0xFF],
        |s| s.iter().position(|&b| !(b'0'..=b'9').contains(&b)),
    );

    let (upper_raw, upper_b, _) = compile_verify_byte_scan("first_non_upper", FIRST_NON_UPPER_SRC);
    let uppers: Vec<u8> = (b'A'..=b'Z').collect();
    verify_option_scan_parity(
        "first_non_upper",
        &upper_raw,
        &upper_b,
        &uppers,
        &[b'A' - 1, b'Z' + 1, b'a', 0x00, 0xFF],
        |s| s.iter().position(|&b| !(b'A'..=b'Z').contains(&b)),
    );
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
                // Target opcode / ModRM / imm bytes at end of VEX instruction.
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

#[test]
fn law3_counterfactual_fail_closed_and_text_mutation_kill() {
    for (tag, src) in [
        ("mutating_scan", MUTATING_SCAN_SRC),
        ("tautological_range", TAUTOLOGICAL_RANGE_SRC),
        ("non_set_scattered", NON_SET_SCATTERED_SRC),
    ] {
        let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
        let func = &rmod.functions[rmod.entry];
        let (bundle, _elf, assess) =
            compile_and_classify_native_elf(func).unwrap_or_else(|e| panic!("{tag}: {e}"));
        let ir = &bundle.opt.optimized.func;
        if let Ok(va) = classify_vec_algebra_raw(ir, None, false) {
            assert!(
                !matches!(va.kind, CanonVecAlgebraKind::BytePredScan(_)),
                "{tag}: counterfactual must NOT classify as BytePredScan"
            );
        }
        assert!(
            bundle.lowered.packed_info.is_none(),
            "{tag}: counterfactual must keep packed_info == None, got tier {:?}",
            assess.tier
        );
    }

    for (tag, src) in [
        ("count_spaces", COUNT_SPACES_SRC),
        ("is_ascii_bytes", IS_ASCII_SRC),
    ] {
        let (_, bundle, obj) = compile_verify_byte_scan(tag, src);
        let ir = &bundle.opt.optimized.func;
        let positions = collect_vex_imm_or_opc_positions(&obj);
        assert!(
            !positions.is_empty(),
            "{tag}: expected VEX YMM positions for 1-byte mutation kill"
        );

        let mut killed = false;
        'scan: for pos in positions {
            let orig = obj.code_bytes[pos];
            for mask in [0x01u8, 0x04u8] {
                let mut mutated_code = obj.code_bytes.clone();
                mutated_code[pos] = orig ^ mask;
                if let Ok(rep) = verify_emitted_kernel_bytes(
                    ir,
                    &obj.witness,
                    &mutated_code,
                    None,
                    Z3_TIMEOUT_MS,
                ) && let TvVerdict::Counterexample(m) = rep.verdict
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
            "{tag}: expected 1-byte .text mutation to return Counterexample"
        );
    }
}

#[test]
fn law3b_count_spaces_universal_o1_and_dual_epilogue_tamper() {
    let (orig_func, bundle, obj) = compile_verify_byte_scan("count_spaces_o1", COUNT_SPACES_SRC);
    let ir = &bundle.opt.optimized.func;
    for (input, expected) in [
        (b"    ".as_slice(), None),
        (b"".as_slice(), None),
        (b"  \tx".as_slice(), Some(3)),
    ] {
        assert_eq!(eval_option_usize(&orig_func, input), expected);
        assert_eq!(
            eval_option_usize(&orig_func, input),
            eval_option_usize(ir, input)
        );
    }
    let pool = zero::tv::inductive_loop::Z3Pool::new(None, 30_000).expect("Z3Pool");
    let rep = zero::tv::inductive_loop::verify_theta_inductive_o1(
        ir,
        &obj.witness,
        &obj.code_bytes,
        &pool,
    )
    .expect("verify_theta_inductive_o1");
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "count_spaces O(1) verdict: {:?}",
        rep.verdict
    );
    assert!(rep.z3_ms < 2_500, "z3_ms={} >= 2500", rep.z3_ms);

    let code_len = obj.witness.layout.code_len;
    let code = &obj.code_bytes[..code_len];
    let ret_blocks: Vec<(usize, usize)> = obj
        .witness
        .blocks
        .iter()
        .filter_map(|blk| {
            let mut off = blk.byte_offset;
            let mut prev = None;
            for ins in &blk.instrs {
                let len = usize::from(ins.byte_len);
                if code[off..off + len] == [0xC3] {
                    return prev;
                }
                prev = Some((off, len));
                off += len;
            }
            None
        })
        .collect();
    assert!(
        ret_blocks.len() >= 2,
        "expected >= 2 exit epilogue ret blocks, got {}",
        ret_blocks.len()
    );
    for (idx, (blk_off, ins_len)) in ret_blocks.iter().enumerate() {
        let mut killed = false;
        for delta in 0..*ins_len {
            let pos = blk_off + delta;
            if pos >= code_len {
                continue;
            }
            for mask in [0x01u8, 0x04u8] {
                let mut mutated = obj.code_bytes.clone();
                mutated[pos] ^= mask;
                if let Ok(r) = zero::tv::inductive_loop::verify_theta_inductive_o1(
                    ir,
                    &obj.witness,
                    &mutated,
                    &pool,
                ) && let TvVerdict::Counterexample(_) = r.verdict
                {
                    killed = true;
                    break;
                }
            }
            if killed {
                break;
            }
        }
        assert!(
            killed,
            "exit epilogue #{idx} at off={blk_off:#x} not killed"
        );
    }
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
fn law4_o_w2b_hygiene_and_size_gate() {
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

    let mut w2b_files = vec![
        root.join("src/opt/struct_soa/byte_scan_norm.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/scan_lut.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/mod.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/packed_info.rs"),
        root.join("src/asm/isle/monoid_avx2/ops/tail.rs"),
    ];
    collect_rs_files(&root.join("src/monoid"), &mut w2b_files);
    collect_rs_files(&root.join("src/opt/monoid_vec"), &mut w2b_files);

    let forbidden_names = [
        "memchr",
        "daachorse",
        "mail_parser",
        "hmac",
        "urlencoding",
        "cesu8",
        "rapidfuzz",
        "zeno",
        "binascii",
        "zune",
        "minisign",
        "count_spaces",
        "find_any3",
        "find_any4",
        "first_non_digit",
        "first_non_upper",
        "is_ascii_bytes",
        "is_ws_only",
    ];
    let forbidden_probe = concat!("diag", "_");
    for path in w2b_files {
        let body = fs::read_to_string(&path).expect("read O_W2B file");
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

    let test_body = fs::read_to_string(root.join("tests/v0416_w2b_byte_class_scan_laws.rs"))
        .expect("read test");
    assert!(test_body.is_ascii(), "test file contains non-ASCII");
    assert!(
        !test_body.contains(forbidden_probe),
        "test file still contains debug probe remnant"
    );
}
