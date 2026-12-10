//! Permanent `v0.4.16` Wave-2 Lane C (`O_W2C`) MIR iterator, slice/str, and closure unlock laws.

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
use zero::ir::{ArchProfile, DangerSignal, ElemTy, Function, Op};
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
    let f = m.functions[m.entry].clone();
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
        Err(TvError::LoweringStructure(_)) => {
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
fn law1_str_as_bytes_len_enumerate_captured_position_and_xor_eq_zip() {
    let ascii_src = r#"
pub fn is_ascii_str(s: &str) -> u64 {
    if s.as_bytes().iter().all(|&b| b < 128) { 1 } else { 0 }
}
"#;
    let f_ascii = assert_pure_mir("is_ascii_str", ascii_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec("is_ascii_yes", f_ascii.clone(), &[], &[b"hello".to_vec()]),
        1
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec("is_ascii_no", f_ascii, &[], &[vec![b'a', 0x80, b'z']]),
        0
    );

    let find_non_ws_src = r#"
pub fn find_non_ws_enc(s: &str) -> u64 {
    if s.is_empty() {
        return 0;
    }
    let len = s.len() as u64;
    let mut acc = len << 32;
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if b != b' ' && b != b'\t' {
            acc = acc.wrapping_add((i as u64).wrapping_mul(16).wrapping_add(b as u64));
        }
    }
    acc
}
"#;
    let f_non_ws = assert_pure_mir("find_non_ws_enc", find_non_ws_src);
    // Check empty &str (`is_empty() == true`) via IR eval + Z3-proven optimization, and non-empty inputs via live ET_EXEC.
    let mut empty_bufs = vec![Vec::<i64>::new()];
    assert_eq!(
        f_non_ws
            .eval(&[], &mut empty_bufs)
            .expect("eval find_non_ws empty"),
        vec![0]
    );
    let mut seed = 0x51A7_0001u64;
    let mut outs = Vec::new();
    for i in 0..3u64 {
        let r = splitmix64(&mut seed);
        let mut buf = Vec::new();
        if i == 0 {
            // Non-empty whitespace-only string (tests `b != b' ' && b != b'\t'` false path on every byte).
            buf.extend_from_slice(b" \t  \t");
        } else {
            let n = ((r & 7) + 3) as usize;
            for k in 0..n {
                let b = match (r >> (k * 5)) & 3 {
                    0 => b' ',
                    1 => b'\t',
                    _ => b'a' + (((r >> (k * 3)) & 7) as u8),
                };
                buf.push(b);
            }
        }
        let expected = {
            let mut acc = (buf.len() as u64) << 32;
            for (idx, &b) in buf.iter().enumerate() {
                if b != b' ' && b != b'\t' {
                    acc = acc.wrapping_add((idx as u64).wrapping_mul(16).wrapping_add(b as u64));
                }
            }
            acc
        };
        let mut eval_bufs = vec![buf.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>()];
        assert_eq!(
            f_non_ws
                .eval(&[], &mut eval_bufs)
                .expect("eval find_non_ws"),
            vec![expected as i64]
        );
        // Early `if s.is_empty() { return 0; }` wraps the loop in an outer Gamma; verify prove_and_optimize + ET_EXEC.
        let opt = prove_and_optimize(&f_non_ws, PROF)
            .unwrap_or_else(|e| panic!("find_non_ws_{i}: prove_and_optimize failed: {e:?}"));
        let ir = opt.optimized.func;
        let low = select_function(&ir, Some(&opt.witness), Some(&opt.reg_map), PROF)
            .expect("select find_non_ws");
        let exe = compile_x86_64_exec(
            &low,
            &ExecSpec {
                buf_inputs: vec![buf],
                ..ExecSpec::default()
            },
        )
        .expect("exec find_non_ws");
        let live = read_u64_le(&run_live_elf_exec(
            &format!("find_non_ws_{i}"),
            &exe.elf_bytes,
        ));
        assert_eq!(live, expected);
        outs.push(live);
    }
    assert_eq!(outs[0], 5u64 << 32);
    assert_ne!(outs[1], outs[2]);

    // Single-loop enumerate + len (no outer Gamma) -> full Z3 witness_bisim ProvenEquivalent + ET_EXEC!
    let enum_pure_src = r#"
pub fn str_enum_hash(s: &str) -> u64 {
    let mut acc = 0u64;
    for (i, &b) in s.as_bytes().iter().enumerate() {
        acc = acc.wrapping_add((i as u64).wrapping_mul(7).wrapping_add(b as u64));
    }
    ((s.len() as u64) << 32) ^ acc
}
"#;
    let f_enum = assert_pure_mir("str_enum_hash", enum_pure_src);
    assert_eq!(
        f_enum
            .eval(&[], &mut [Vec::new()])
            .expect("eval str_enum_hash empty"),
        vec![0]
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec("str_enum_abc", f_enum, &[], &[b"abc".to_vec()]),
        (3i64 << 32) ^ (97 + (7 + 98) + (14 + 99))
    );

    // Captured closure in iter().position(|&b| b == target) -> full Z3 ProvenEquivalent + ET_EXEC!
    let find_pos_src = r#"
pub fn find_pos_enc(s: &str, target: u8) -> i64 {
    match s.as_bytes().iter().position(|&b| b == target) {
        Some(idx) => idx as i64,
        None => -1,
    }
}
"#;
    let f_pos = assert_pure_mir("find_pos_enc", find_pos_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "find_pos_hit",
            f_pos.clone(),
            &[i64::from(b'x')],
            &[b"abxcd".to_vec()],
        ),
        2
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "find_pos_miss",
            f_pos,
            &[i64::from(b'z')],
            &[b"abxcd".to_vec()],
        ),
        -1
    );

    // xor_eq_zip (iter().zip() + <&u8 as BitXor>) -> 0 HostEffect + prove_and_optimize + ET_EXEC
    let zip_src = r#"
pub fn xor_eq_zip(x: &[u8], y: &[u8]) -> u32 {
    if x.len() != y.len() {
        return 1;
    }
    let mut v = 0u32;
    for (a, b) in x.iter().zip(y.iter()) {
        v |= (a ^ b) as u32;
    }
    v
}
"#;
    let f_zip = assert_pure_mir("xor_eq_zip", zip_src);
    assert_eq!(
        f_zip
            .eval(&[], &mut [Vec::new(), Vec::new()])
            .expect("eval xor_eq_zip empty"),
        vec![0]
    );
    for (tag, bx, by, exp) in [
        (
            "xor_eq_zip_eq",
            vec![10, 20, 30, 40],
            vec![10, 20, 30, 40],
            0u32,
        ),
        (
            "xor_eq_zip_ne",
            vec![10, 21, 30, 40],
            vec![10, 20, 30, 44],
            5u32,
        ),
        ("xor_eq_zip_len", vec![1, 2], vec![1, 2, 3], 1u32),
    ] {
        let opt = prove_and_optimize(&f_zip, PROF)
            .unwrap_or_else(|e| panic!("{tag}: prove_and_optimize failed: {e:?}"));
        let ir = opt.optimized.func;
        let low = select_function(&ir, Some(&opt.witness), Some(&opt.reg_map), PROF)
            .unwrap_or_else(|e| panic!("{tag}: select_function failed: {e:?}"));
        let exe = compile_x86_64_exec(
            &low,
            &ExecSpec {
                buf_inputs: vec![bx, by],
                ..ExecSpec::default()
            },
        )
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec failed: {e:?}"));
        let live = read_u64_le(&run_live_elf_exec(tag, &exe.elf_bytes));
        assert_eq!(live as u32, exp);
    }

    // Single-loop zip + <&u8 as BitXor> (sequential Horner fold) -> full Z3 witness_bisim ProvenEquivalent + ET_EXEC!
    let zip_pure_src = r#"
pub fn xor_zip_hash(x: &[u8], y: &[u8]) -> u32 {
    let mut v = 0u32;
    for (a, b) in x.iter().zip(y.iter()) {
        v = v.wrapping_mul(31).wrapping_add((a ^ b) as u32);
    }
    v
}
"#;
    let f_zip_pure = assert_pure_mir("xor_zip_hash", zip_pure_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "xor_zip_hash_eq",
            f_zip_pure.clone(),
            &[],
            &[vec![10, 20, 30], vec![10, 20, 30]],
        ),
        0
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "xor_zip_hash_ne",
            f_zip_pure,
            &[],
            &[vec![10, 21, 30], vec![10, 20, 34, 99]],
        ),
        31 + (30 ^ 34)
    );
}

#[test]
fn law2_checked_subslice_split_at_soundness_and_oob_counterfactual() {
    // 1) Checked &s[start..] with early return -> prove_and_optimize + ET_EXEC
    let checked_tail_src = r#"
pub fn subslice_scan_checked(s: &[u8], start: usize) -> u64 {
    if start > s.len() {
        return 0;
    }
    let tail = &s[start..];
    let mut acc = 0u64;
    for &b in tail.iter() {
        acc = acc.wrapping_add(b as u64);
    }
    acc
}
"#;
    let f_tail = assert_pure_mir("subslice_scan_checked", checked_tail_src);
    let buf = vec![3u8, 5, 7, 11, 13];
    for (tag, st, exp) in [
        ("tail_0", 0i64, 39u64),
        ("tail_2", 2, 31),
        ("tail_end", 5, 0),
        ("tail_oob", 99, 0),
    ] {
        let opt = prove_and_optimize(&f_tail, PROF)
            .unwrap_or_else(|e| panic!("{tag}: prove_and_optimize failed: {e:?}"));
        let ir = opt.optimized.func;
        let low = select_function(&ir, Some(&opt.witness), Some(&opt.reg_map), PROF)
            .expect("select subslice_scan_checked");
        let exe = compile_x86_64_exec(
            &low,
            &ExecSpec {
                buf_inputs: vec![buf.clone()],
                scalar_args: vec![st],
                ..ExecSpec::default()
            },
        )
        .expect("exec subslice_scan_checked");
        let live = read_u64_le(&run_live_elf_exec(tag, &exe.elf_bytes));
        assert_eq!(live, exp);
    }

    // 2) Single-loop checked &s[lo..], &s[..b], and split_at -> full Z3 witness_bisim ProvenEquivalent + ET_EXEC!
    let checked_tail_z3_src = r#"
pub fn subslice_tail_z3(s: &[u8], start: usize) -> u64 {
    let lo = if start <= s.len() { start } else { s.len() };
    let tail = &s[lo..];
    let mut acc = 0u64;
    for &b in tail.iter() {
        acc = acc.wrapping_add(b as u64);
    }
    acc
}
"#;
    let f_tail_z3 = assert_pure_mir("subslice_tail_z3", checked_tail_z3_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec(
            "subslice_tail_z3_2",
            f_tail_z3.clone(),
            &[2],
            &[buf.clone()]
        ),
        31
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec("subslice_tail_z3_oob", f_tail_z3, &[99], &[buf.clone()]),
        0
    );

    // Prefix &s[..b] must NEVER read past b (sentinel bytes 200, 250 after b must not leak into sum).
    let prefix_z3_src = r#"
pub fn prefix_sum_z3(s: &[u8], b: usize) -> u64 {
    let hi = if b <= s.len() { b } else { s.len() };
    let pref = &s[..hi];
    let mut acc = 0u64;
    for &x in pref.iter() {
        acc = acc.wrapping_add(x as u64);
    }
    acc
}
"#;
    let f_pref_z3 = assert_pure_mir("prefix_sum_z3", prefix_z3_src);
    let data = vec![2u8, 4, 6, 200, 250];
    assert_eq!(
        verify_mir_fn_z3_and_exec("prefix_sum_z3_3", f_pref_z3.clone(), &[3], &[data.clone()]),
        12
    );
    assert_eq!(
        verify_mir_fn_z3_and_exec("prefix_sum_z3_0", f_pref_z3, &[0], &[data.clone()]),
        0
    );

    // slice::split_at(mid) left & right iteration + len check -> Z3 witness_bisim ProvenEquivalent + ET_EXEC!
    let split_left_z3_src = r#"
pub fn split_at_left_z3(s: &[u8], mid: usize) -> u64 {
    let m = if mid <= s.len() { mid } else { s.len() };
    let (left, right) = s.split_at(m);
    let mut sum = (left.len() as u64).wrapping_mul(1000).wrapping_add(right.len() as u64);
    for &x in left.iter() {
        sum = sum.wrapping_add((x as u64).wrapping_mul(10_000));
    }
    sum
}
"#;
    let f_split_left = assert_pure_mir("split_at_left_z3", split_left_z3_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec("split_left_2", f_split_left.clone(), &[2], &[data.clone()]),
        6 * 10_000 + 2 * 1000 + 3
    );

    let split_right_z3_src = r#"
pub fn split_at_right_z3(s: &[u8], mid: usize) -> u64 {
    let m = if mid <= s.len() { mid } else { s.len() };
    let (_left, right) = s.split_at(m);
    let mut sum = 0u64;
    for &x in right.iter() {
        sum = sum.wrapping_add(x as u64);
    }
    sum
}
"#;
    let f_split_right = assert_pure_mir("split_at_right_z3", split_right_z3_src);
    assert_eq!(
        verify_mir_fn_z3_and_exec("split_right_2", f_split_right, &[2], &[data]),
        6 + 200 + 250
    );

    // Counterfactuals: unchecked &s[start..], out-of-bounds (&s[..b])[b], and unchecked split_at must fail check_safety.
    let unchecked_tail_src = r#"
pub fn bad_subslice(s: &[u8], start: usize) -> u64 {
    let tail = &s[start..];
    tail.len() as u64
}
"#;
    let f_bad_tail = assert_pure_mir("bad_subslice", unchecked_tail_src);
    let err_tail = prove_and_optimize(&f_bad_tail, PROF)
        .expect_err("unchecked &s[start..] must fail check_safety");
    assert_ne!(format!("{err_tail:?}"), "");
    assert!(
        matches!(err_tail, DangerSignal::FaultOob { .. }),
        "unchecked &s[start..] must fail at FaultOob, got {err_tail:?}"
    );

    let unchecked_prefix_idx_src = r#"
pub fn bad_prefix_idx(s: &[u8], b: usize) -> u8 {
    if b > s.len() {
        return 0;
    }
    let p = &s[..b];
    p[b]
}
"#;
    let f_bad_pref = assert_pure_mir("bad_prefix_idx", unchecked_prefix_idx_src);
    let err_pref =
        prove_and_optimize(&f_bad_pref, PROF).expect_err("(&s[..b])[b] must never read past b");
    assert!(
        matches!(
            err_pref,
            DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. }
        ),
        "(&s[..b])[b] must fail safety verification, got {err_pref:?}"
    );

    let unchecked_split_src = r#"
pub fn bad_split(s: &[u8], mid: usize) -> usize {
    let (a, _b) = s.split_at(mid);
    a.len()
}
"#;
    let f_bad_split = assert_pure_mir("bad_split", unchecked_split_src);
    let err_split = prove_and_optimize(&f_bad_split, PROF)
        .expect_err("unchecked split_at(mid) must fail check_safety");
    assert!(
        matches!(err_split, DangerSignal::FaultOob { .. }),
        "unchecked split_at must fail at FaultOob, got {err_split:?}"
    );
}

#[test]
fn law3_impure_and_utf8_panic_calls_stay_fail_closed() {
    let pure_baseline = assert_pure_mir(
        "pure_baseline",
        "pub fn pure_ok(s: &str) -> usize { s.as_bytes().len() }",
    );
    let pure_fx = host_effect_count(&pure_baseline);
    assert_eq!(pure_fx, 0);

    let fail_closed_cases: &[(&str, &str)] = &[
        (
            "read_volatile",
            "pub fn bad_rv(x: &u32) -> u32 { unsafe { core::ptr::read_volatile(x as *const u32) } }",
        ),
        (
            "vec_with_capacity",
            "pub fn bad_vec(n: usize) -> usize { Vec::<u8>::with_capacity(n).capacity() }",
        ),
        (
            "from_utf8_unchecked",
            "pub fn bad_utf8(b: &[u8]) -> usize { unsafe { core::str::from_utf8_unchecked(b).len() } }",
        ),
        (
            "option_unwrap",
            "pub fn bad_unwrap(x: Option<u32>) -> u32 { x.unwrap() }",
        ),
        (
            "str_range_from",
            "pub fn bad_str_slice(s: &str, i: usize) -> usize { if i <= s.len() { s[i..].len() } else { 0 } }",
        ),
        (
            "str_split_at",
            "pub fn bad_str_split(s: &str, i: usize) -> usize { if i <= s.len() { let (a, _) = s.split_at(i); a.len() } else { 0 } }",
        ),
    ];

    for (tag, src) in fail_closed_cases {
        assert!(
            compile_source_via_rustc_mir(tag, src).is_err(),
            "{tag}: must fail closed in strict MIR mode"
        );
        let perm = compile_source_via_rustc_mir_permissive(tag, src)
            .unwrap_or_else(|e| panic!("{tag}: permissive audit failed: {e}"));
        let fx = host_effect_count(&perm.functions[perm.entry]);
        assert_ne!(
            fx, pure_fx,
            "{tag}: must emit Op::HostEffect in permissive audit (counterfactual vs pure=0)"
        );
    }
}

#[test]
fn law4_mir_bridge_size_ascii_and_hygiene_gates() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let bridge_dir = manifest_dir.join("src/fe/mir_bridge");
    let mut stack = vec![bridge_dir];
    let mut checked = 0usize;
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
                checked += 1;
            }
        }
    }
    assert!(
        checked >= 20,
        "expected >= 20 mir_bridge rs files, got {checked}"
    );

    let test_file = manifest_dir.join("tests/v0416_w2c_mir_iter_unlock_laws.rs");
    let test_text = fs::read_to_string(&test_file).expect("read own test file");
    assert!(test_text.is_ascii(), "test file must be 7-bit ASCII");
}
