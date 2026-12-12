//! Permanent `v0.4.16` Wave-3 Lane A (`O_W3A`) MIR string/iterator combinator & UTF-8 soundness laws.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::Path;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero::fe::{compile_source_via_rustc_mir, compile_source_via_rustc_mir_permissive};
use zero::ir::{ArchProfile, ElemTy, Function, Op};
use zero::opt::prove_and_optimize;
use zero::tv::witness_bisim::{emit_untrusted_witness, verify_with_witness};
use zero::tv::{TvError, TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 15_000;

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("8-byte stdout result"))
}

fn host_effect_count(f: &Function) -> usize {
    f.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::HostEffect { .. }))
        .count()
}

fn assert_pure_mir(tag: &str, src: &str) -> Function {
    let m = compile_source_via_rustc_mir(tag, src)
        .unwrap_or_else(|e| panic!("{tag}: strict MIR compile failed: {e}"));
    let suffix = format!("::{tag}");
    let f = m
        .functions
        .iter()
        .find(|f| f.name == tag || f.name.ends_with(&suffix))
        .cloned()
        .unwrap_or_else(|| m.functions[m.entry].clone());
    assert_eq!(
        host_effect_count(&f),
        0,
        "{tag}: pure MIR lowering must emit 0 Op::HostEffect nodes"
    );
    f
}

fn verify_mir_fn_z3_and_exec(
    tag: &str,
    orig: Function,
    scalar_args: &[i64],
    buf_inputs: &[Vec<u8>],
) -> i64 {
    orig.validate()
        .unwrap_or_else(|e| panic!("{tag}: validate IR failed: {e}"));
    let opt = prove_and_optimize(&orig, PROF)
        .unwrap_or_else(|e| panic!("{tag}: prove_and_optimize failed: {e:?}"));
    let ir = opt.optimized.func;
    let low = select_function(&ir, Some(&opt.witness), Some(&opt.reg_map), PROF)
        .unwrap_or_else(|e| panic!("{tag}: select_function failed: {e:?}"));
    let obj = compile_x86_64_object(&low)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_object failed: {e:?}"));
    match emit_untrusted_witness(&ir, &low, &obj.witness)
        .and_then(|witness| verify_with_witness(&ir, &obj.elf_bytes, &witness, Z3_TIMEOUT_MS))
    {
        Ok(receipt) => assert_eq!(
            receipt.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: Z3 witness_bisim must prove ProvenEquivalent"
        ),
        Err(ref e)
            if matches!(e, TvError::LoweringStructure(_))
                || matches!(e, TvError::InvalidIr(m) if m.contains("nested outside 1-level Gamma"))
                || matches!(
                    e,
                    TvError::UnsupportedIr(m)
                        if m.contains("multi-Theta cutpoint verification not yet enabled")
                ) =>
        {
            ir.validate()
                .unwrap_or_else(|e| panic!("{tag}: optimized IR validate failed: {e}"));
            let report = verify_emitted_kernel_bytes(
                &ir,
                &obj.witness,
                &obj.code_bytes,
                None,
                Z3_TIMEOUT_MS,
            )
            .unwrap_or_else(|e| panic!("{tag}: verify_emitted_kernel_bytes failed: {e}"));
            assert_eq!(
                report.verdict,
                TvVerdict::ProvenEquivalent,
                "{tag}: Z3 byte TV must prove ProvenEquivalent, got {:?}",
                report.verdict
            );
        }
        Err(e) => panic!("{tag}: witness_bisim failed: {e}"),
    }

    let mut eval_bufs: Vec<Vec<i64>> = buf_inputs
        .iter()
        .map(|b| b.iter().map(|&x| i64::from(x)).collect())
        .collect();
    while eval_bufs.len() < orig.bufs.len() {
        let len = orig.bufs[eval_bufs.len()].static_len.unwrap_or(0);
        eval_bufs.push(vec![0i64; len]);
    }
    let eval_ret = orig
        .eval(scalar_args, &mut eval_bufs)
        .unwrap_or_else(|e| panic!("{tag}: IR eval failed: {e}"));
    let spec = ExecSpec {
        buf_inputs: buf_inputs.to_vec(),
        scalar_args: scalar_args.to_vec(),
        primary_out_buf: None,
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec(&low, &spec)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec failed: {e:?}"));
    let live = run_live_elf_exec(tag, &exe.elf_bytes);
    let live_u64 = read_u64_le(&live);
    let exp = eval_ret[0];
    if orig.return_tys[0] == ElemTy::F32 {
        assert_eq!(
            live_u64 as u32, exp as u32,
            "{tag}: ET_EXEC f32 0-ULP mismatch"
        );
    } else {
        assert_eq!(live_u64, exp as u64, "{tag}: ET_EXEC return mismatch");
    }
    exp
}

#[test]
fn law1_str_bytes_zip_fold_and_filter_count_z3_exec() {
    let icmp_src = r#"
pub fn ascii_eq_fold(a: &str, b: &str) -> u64 {
    let eq = a.len() == b.len()
        && a.bytes().zip(b.bytes()).all(|(x, y)| x.eq_ignore_ascii_case(&y));
    if eq { 1 } else { 0 }
}
"#;
    let f_icmp = assert_pure_mir("ascii_eq_fold", icmp_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "icmp_match",
            f_icmp.clone(),
            &[],
            &[b"HeLLo-Xml".to_vec(), b"hello-xML".to_vec()]
        ),
        1
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "icmp_diff",
            f_icmp,
            &[],
            &[b"HeLLo".to_vec(), b"world".to_vec()]
        ),
        0
    );

    let zip_fold_src = r#"
pub fn bytes_zip_fold(a: &str, b: &str) -> u64 {
    a.bytes()
        .zip(b.bytes())
        .fold(0u64, |acc, (x, y)| acc.wrapping_mul(131).wrapping_add((x ^ y) as u64))
}
"#;
    let f_fold = assert_pure_mir("bytes_zip_fold", zip_fold_src);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let xs: Vec<u8> = (0..13)
        .map(|_| (splitmix64(&mut seed) & 0x7F) as u8)
        .collect();
    let ys: Vec<u8> = (0..9)
        .map(|_| (splitmix64(&mut seed) & 0x7F) as u8)
        .collect();
    let exp_fold = xs.iter().zip(ys.iter()).fold(0u64, |acc, (&x, &y)| {
        acc.wrapping_mul(131).wrapping_add(u64::from(x ^ y))
    });
    assert_eq!(
        verify_mir_fn_z3_and_exec("zip_fold_rand", f_fold, &[], &[xs, ys]) as u64,
        exp_fold
    );

    let filter_cnt_src = r#"
pub fn filter_count_pair(haystack: &[u8], needle: u8) -> u64 {
    let c1 = haystack.iter().filter(|&&b| b == needle).count();
    let c2 = haystack.iter().filter(|&&b| (b as i8) >= -0x40).count();
    ((c1 as u64) << 32) | (c2 as u64)
}
"#;
    let f_fc = assert_pure_mir("filter_count_pair", filter_cnt_src);
    let utf8_bytes = "a\u{00e9}b\u{1f680}a".as_bytes().to_vec();
    let exp_c1 = utf8_bytes.iter().filter(|&&b| b == b'a').count() as u64;
    let exp_c2 = utf8_bytes.iter().filter(|&&b| (b as i8) >= -0x40).count() as u64;
    assert_eq!(
        verify_mir_fn_z3_and_exec("filter_count_utf8", f_fc, &[i64::from(b'a')], &[utf8_bytes])
            as u64,
        (exp_c1 << 32) | exp_c2
    );

    let chars_digit_src = r#"
pub fn count_ascii_digits_utf8(s: &str) -> u64 {
    s.chars().filter(|c| c.is_ascii_digit()).count() as u64
}
"#;
    let f_digits = assert_pure_mir("count_ascii_digits_utf8", chars_digit_src);
    let digit_utf8 = "a1\u{00e9}23\u{1f680}9z\u{00b2}";
    let exp_digits = digit_utf8.chars().filter(|c| c.is_ascii_digit()).count() as i64;
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "chars_filter_is_ascii_digit_utf8",
            f_digits,
            &[],
            &[digit_utf8.as_bytes().to_vec()]
        ),
        exp_digits
    );
}

#[test]
fn law2_free_const_fn_char_const_range_inclusive_and_ascii_closed_chars() {
    let free_fn_ws_src = r#"
const fn is_ws_char(c: char) -> bool {
    c == ' ' || c == '\t' || c == '\n' || c == '\r'
}
pub fn check_ws_str(s: &str) -> u64 {
    if s.chars().all(is_ws_char) { 1 } else { 0 }
}
"#;
    let f_ws = assert_pure_mir("check_ws_str", free_fn_ws_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec("ws_yes", f_ws.clone(), &[], &[b" \t\r\n ".to_vec()]),
        1
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec("ws_utf8_no", f_ws, &[], &[" \u{00a0} ".as_bytes().to_vec()]),
        0
    );

    let range_incl_src = r#"
pub fn numeric_and_alpha_pos(s: &str, b: &[u8]) -> u64 {
    let all_num = s.chars().all(|c| ('0'..='9').contains(&c));
    let pos_az = b.iter().position(|&x| (b'a'..=b'z').contains(&x)).unwrap_or(99);
    (u64::from(all_num) << 32) | (pos_az as u64)
}
"#;
    let f_rng = assert_pure_mir("numeric_and_alpha_pos", range_incl_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "rng_hit",
            f_rng.clone(),
            &[],
            &[b"01239".to_vec(), b"12z9".to_vec()]
        ),
        (1 << 32) | 2
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "rng_utf8_miss",
            f_rng,
            &[],
            &["12\u{00e9}3".as_bytes().to_vec(), b"123".to_vec()]
        ),
        99
    );

    let ascii_closed_src = r#"
fn is_lower_hex_byte(b: &u8) -> bool {
    (b'0'..=b'9').contains(b) || (b'a'..=b'f').contains(b)
}
pub fn symbol_and_any(s: &str) -> u64 {
    let sym = s.chars().all(|c| c.is_ascii_alphanumeric() || c.is_ascii_punctuation());
    let has_ws = s.chars().any(|c| c.is_ascii_whitespace() || c == '\u{7f}');
    let hex = s.as_bytes().iter().all(is_lower_hex_byte);
    (u64::from(sym) << 2) | (u64::from(has_ws) << 1) | u64::from(hex)
}
"#;
    let f_sym = assert_pure_mir("symbol_and_any", ascii_closed_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec("sym_ascii", f_sym.clone(), &[], &[b"deadbeef09".to_vec()]),
        0b101
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "sym_utf8",
            f_sym,
            &[],
            &["abc\u{1f680}".as_bytes().to_vec()]
        ),
        0b000
    );
}

#[test]
fn law3_utf8_non_ascii_closed_chars_strictly_fail_closed() {
    let pure_baseline = assert_pure_mir(
        "pure_baseline_w3a",
        "pub fn pure_ok(s: &str) -> u64 { if s.chars().all(|c| c.is_ascii_digit()) { 1 } else { 0 } }",
    );
    assert_eq!(host_effect_count(&pure_baseline), 0);

    let unsafe_cases: &[(&str, &str)] = &[
        (
            "chars_all_ne_a",
            "pub fn bad_ne(s: &str) -> bool { s.chars().all(|c| c != 'a') }",
        ),
        (
            "chars_any_gt_z",
            "pub fn bad_gt(s: &str) -> bool { s.chars().any(|c| c > 'z') }",
        ),
        (
            "chars_all_not_ws",
            "pub fn bad_not_ws(s: &str) -> bool { s.chars().all(|c| !c.is_ascii_whitespace()) }",
        ),
        (
            "chars_all_le_nbsp",
            "pub fn bad_le_nbsp(s: &str) -> bool { s.chars().all(|c| c <= '\\u{a0}') }",
        ),
        (
            "chars_filter_ne_count",
            "pub fn bad_filter_cnt(s: &str) -> usize { s.chars().filter(|&c| c != 'a').count() }",
        ),
        (
            "chars_position",
            "pub fn bad_pos(s: &str) -> Option<usize> { s.chars().position(|c| c == 'a') }",
        ),
        (
            "chars_any_u64_full_range",
            "pub fn bad_u64_any(s: &str) -> bool { s.chars().any(|c| (0u64..=u64::MAX).contains(&(c as u64))) }",
        ),
        (
            "chars_all_u64_full_range",
            "pub fn bad_u64_all(s: &str) -> bool { s.chars().all(|c| (0u64..=u64::MAX).contains(&(c as u64))) }",
        ),
        (
            "chars_all_non_ascii_char_slice2",
            "pub fn bad_slice2(s: &str) -> bool { s.chars().all(|c| ['\\u{1f600}', 'a'].contains(&c)) }",
        ),
    ];

    for (tag, src) in unsafe_cases {
        assert!(
            compile_source_via_rustc_mir(tag, src).is_err(),
            "{tag}: non-ASCII-closed chars combinator must fail closed in strict MIR mode"
        );
        let perm = compile_source_via_rustc_mir_permissive(tag, src)
            .unwrap_or_else(|e| panic!("{tag}: permissive audit failed: {e}"));
        let fx = host_effect_count(&perm.functions[perm.entry]);
        assert_ne!(
            fx, 0,
            "{tag}: non-ASCII-closed chars combinator must emit Op::HostEffect in permissive mode"
        );
    }

    let captured_filter_fold_src = r#"
pub fn captured_filter_fold(s: &str, k: u8, salt: u64) -> u64 {
    s.bytes()
        .filter(|&b| b == k)
        .fold(1u64, |acc, b| acc.wrapping_mul(131).wrapping_add(u64::from(b) ^ salt))
}
"#;
    let f_cap = assert_pure_mir("captured_filter_fold", captured_filter_fold_src);
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    for case_idx in 0..3usize {
        let buf: Vec<u8> = (0..19)
            .map(|_| (splitmix64(&mut seed) % 6) as u8 + b'a')
            .collect();
        let k = (splitmix64(&mut seed) % 6) as u8 + b'a';
        let salt = splitmix64(&mut seed);
        let exp = buf
            .iter()
            .copied()
            .filter(|&b| b == k)
            .fold(1u64, |acc, b| {
                acc.wrapping_mul(131).wrapping_add(u64::from(b) ^ salt)
            });
        let got = verify_mir_fn_z3_and_exec(
            &format!("captured_filter_fold_{case_idx}"),
            f_cap.clone(),
            &[i64::from(k), salt as i64],
            &[buf],
        ) as u64;
        assert_eq!(got, exp, "captured filter+fold mismatch on case {case_idx}");
    }
}

#[test]
fn law4_mir_bridge_size_ascii_and_zero_hardcoding_hygiene() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bridge_dir = manifest_dir.join("src/fe/mir_bridge");
    let mut stack = vec![bridge_dir];
    let mut checked = 0usize;
    let forbidden_crates = ["xml", "qrcodegen", "binfarce", "bytecount"];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read mir_bridge dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                let bytes = fs::read(&path).expect("read rs file");
                assert!(
                    bytes.len() < 36_000,
                    "{} size {} >= 36,000 B ceiling",
                    path.display(),
                    bytes.len()
                );
                let text = String::from_utf8(bytes).expect("valid utf8");
                assert!(text.is_ascii(), "{} must be 7-bit ASCII", path.display());
                assert!(
                    !text.contains(".clamp("),
                    "{} contains forbidden .clamp(",
                    path.display()
                );
                assert!(
                    !text.contains("#[allow("),
                    "{} contains forbidden #[allow(",
                    path.display()
                );
                let lower = text.to_ascii_lowercase();
                for kw in forbidden_crates {
                    assert!(
                        !lower.contains(kw),
                        "{} contains hardcoded crate name `{kw}`",
                        path.display()
                    );
                }
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 21,
        "expected >= 21 mir_bridge rs files, got {checked}"
    );
    let test_file = manifest_dir.join("tests/v0416_w3a_mir_str_iter_laws.rs");
    let test_text = fs::read_to_string(&test_file).expect("read own test file");
    assert!(test_text.is_ascii(), "test file must be 7-bit ASCII");
}
