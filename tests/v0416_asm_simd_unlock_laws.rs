#![forbid(unsafe_code)]

//! Wave `v0.4.16` Lane C5 (`O_C5`) ASM/SIMD Unlock Laws:
//! - Law 1: `nostd_memchr_u8`, `u8_xor_fold`, and `u32`/`u8` `BitXor`/`BitOr` reductions hit
//!   `OffloadTier::Avx2OffloadRecommended` (`packed_info.is_some()`, genuine `0xC4`/`0xC5` `%ymm`
//!   instructions, `reg_map.spills == 0`) + Z3 `witness_bisim` `UNSAT` + `ET_EXEC` SplitMix64
//!   `0-ULP` parity.
//! - Law 2: Counterfactual Anti-Goodharting `Scalar64` `write_once_latch` keeps
//!   `packed_info.is_none()` (`assert_ne!` vs `nostd_memchr_u8`).
//! - Law 3: Counterfactual 1-byte `.text` mutation kill on `BitXor`/`BitOr` AVX2 reductions
//!   returns `TvVerdict::Counterexample` (`assert_ne!`).
//! - Law 4: `O_C5` hygiene gate (`0` crate/kernel names, `< 40,000 B`, pure 7-bit ASCII,
//!   `0` `.clamp(`, `0` lint/test suppressions).

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::Path;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::CertifiedArtifact;
use zero::cli::cargo_wrap::tv_seam::verify_tv_bounded;
use zero::cli::h2h_zipf::ops::kernels_nostd::NOSTD_MEMCHR_U8_SRC;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::fe::parse_rust_module;
use zero::ir::Function;
use zero::opt::monoid_vec::classify_monoid_theta;
use zero::tv::{TvVerdict, verify_compiled_monoid_online_elf, verify_emitted_kernel_bytes};

const Z3_TIMEOUT_MS: u64 = 20_000;

const U32_XOR_FOLD_BOUNDED_SRC: &str = r#"
/// @domain n: 0..=16
pub fn u32_xor_fold_bounded(words: &[u32], n: usize) -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < n && i < words.len() {
        acc ^= words[i];
        i += 1usize;
    }
    acc
}
"#;

const U32_BITOR_XOR_BOUNDED_SRC: &str = r#"
/// @domain n: 0..=12
pub fn u32_bitor_xor_fold_bounded(x: &[u8], y: &[u8], n: usize) -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < n && i < x.len() && i < y.len() {
        acc |= (x[i] ^ y[i]) as u32;
        i += 1usize;
    }
    acc
}
"#;

const U8_BITOR_XOR_BOUNDED_SRC: &str = r#"
/// @domain n: 0..=16
pub fn u8_bitor_xor_fold_bounded(x: &[u8], y: &[u8], n: usize) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < n && i < x.len() && i < y.len() {
        acc |= x[i] ^ y[i];
        i += 1usize;
    }
    acc
}
"#;

const U8_XOR_FOLD_SRC: &str = r#"
pub fn u8_xor_fold(bytes: &[u8]) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < bytes.len() {
        acc ^= bytes[i];
        i += 1usize;
    }
    acc
}
"#;

const U32_XOR_FOLD_SRC: &str = r#"
pub fn u32_xor_fold(words: &[u32]) -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < words.len() {
        acc ^= words[i];
        i += 1usize;
    }
    acc
}
"#;

const U32_BITOR_XOR_SRC: &str = r#"
pub fn u32_bitor_xor_fold(x: &[u8], y: &[u8]) -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < x.len() && i < y.len() {
        acc |= (x[i] ^ y[i]) as u32;
        i += 1usize;
    }
    acc
}
"#;

const U8_BITOR_XOR_SRC: &str = r#"
pub fn u8_bitor_xor_fold(x: &[u8], y: &[u8]) -> u8 {
    let mut acc = 0u8;
    let mut i = 0usize;
    while i < x.len() && i < y.len() {
        acc |= x[i] ^ y[i];
        i += 1usize;
    }
    acc
}
"#;

const WRITE_ONCE_LATCH_SRC: &str = r#"
pub fn latch_scan(haystack: &[u8], table: &[u8], n: usize, hit_bit: u8) -> usize {
    let mut i = 0usize;
    let mut prev = 0u8;
    let mut state = 255u8;
    let mut found = n;
    while i < n && i < haystack.len() {
        let b = haystack[i];
        let idx = ((prev as usize) << 8) | (b as usize);
        let tv = if idx < table.len() { table[idx] } else { 255u8 };
        if (tv ^ 255u8) == hit_bit && found == n {
            found = i;
        }
        prev = b;
        state = tv;
        i += 1usize;
    }
    if state == 0u8 {
        found
    } else {
        found
    }
}
"#;

fn parse_first_fn(src: &str) -> Function {
    parse_rust_module(src)
        .expect("parse_rust_module")
        .functions
        .into_iter()
        .next()
        .expect("at least one fn")
}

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

fn read_le_u64(bytes: &[u8]) -> u64 {
    assert!(
        bytes.len() >= 8,
        "expected >= 8 output bytes, got {}",
        bytes.len()
    );
    let off = bytes.len() - 8;
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn assert_avx2_packed_only(
    tag: &str,
    src: &str,
) -> (zero::cli::CertifiedFunctionBundle, CompiledX86) {
    let func = parse_first_fn(src);
    let (bundle, _elf, assess) =
        compile_and_classify_native_elf(&func).unwrap_or_else(|e| panic!("{tag}: {e}"));
    assert_eq!(
        assess.tier,
        OffloadTier::Avx2OffloadRecommended,
        "{tag}: expected Avx2OffloadRecommended, got {:?} ({})",
        assess.tier,
        assess.reason
    );
    assert!(
        bundle.lowered.packed_info.is_some(),
        "{tag}: packed_info must be Some"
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
    let ymm_count = count_vex_ymm_insns(&obj);
    assert!(
        ymm_count > 0,
        "{tag}: expected >= 1 genuine 256-bit 0xC4/0xC5 %ymm instruction"
    );
    (bundle, obj)
}

fn assert_avx2_packed_and_bisim(
    tag: &str,
    src: &str,
) -> (zero::cli::CertifiedFunctionBundle, CompiledX86) {
    let (mut bundle, obj) = assert_avx2_packed_only(tag, src);
    let ir = bundle.opt.optimized.func.clone();
    if classify_monoid_theta(&ir).is_some() {
        let rep = verify_compiled_monoid_online_elf(&ir, &obj, None, 20_000)
            .unwrap_or_else(|e| panic!("{tag}: verify_compiled_monoid_online_elf: {e}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: expected online_elf ProvenEquivalent (UNSAT), got {:?}",
            rep.verdict
        );
    } else {
        verify_tv_bounded(&mut bundle).unwrap_or_else(|e| panic!("{tag}: verify_tv_bounded: {e}"));
        let res =
            verify_emitted_kernel_bytes(&ir, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| panic!("{tag}: verify_emitted_kernel_bytes: {e}"));
        assert_eq!(
            res.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: expected Z3 byte TV ProvenEquivalent (UNSAT), got {:?}",
            res.verdict
        );
    }
    (bundle, obj)
}

#[test]
fn law1_avx2_pack_witness_bisim_and_splitmix64_et_exec_parity() {
    // 1. nostd_memchr_u8
    let (memchr_b, _memchr_obj) =
        assert_avx2_packed_and_bisim("nostd_memchr_u8", NOSTD_MEMCHR_U8_SRC);
    let mut s1 = 0x9E37_79B9_7F4A_7C15_u64;
    let mut s2 = 0xD1B5_4A32_D192_ED03_u64;
    let mut memchr_outs = Vec::new();
    for (idx, seed) in [&mut s1, &mut s2].into_iter().enumerate() {
        let mut hay = vec![0u8; 97];
        for b in &mut hay {
            let v = (splitmix64(seed) & 0x7F) as u8;
            *b = if v == 0x5A { 0x5B } else { v };
        }
        let mut pos = (splitmix64(seed) % 70) as usize + 5;
        if idx == 1 && Some(&pos) == memchr_outs.first().map(|&v| v as usize).as_ref() {
            pos = (pos + 13) % 70 + 5;
        }
        hay[pos] = 0x5A;
        let exec = compile_x86_64_exec(
            &memchr_b.lowered,
            &ExecSpec {
                buf_inputs: vec![hay],
                scalar_args: vec![97, 0x5A],
                ..ExecSpec::default()
            },
        )
        .expect("exec memchr");
        let got = read_le_u64(&run_live_elf_exec("c5_memchr", &exec.elf_bytes));
        assert_eq!(got, pos as u64, "nostd_memchr_u8 ET_EXEC mismatch");
        memchr_outs.push(got);
    }
    assert_ne!(memchr_outs[0], memchr_outs[1], "memchr counterfactual");

    // 2. u8_xor_fold
    let (u8xor_b, _u8xor_obj) = assert_avx2_packed_and_bisim("u8_xor_fold", U8_XOR_FOLD_SRC);
    for len in [0usize, 1, 7, 31, 32, 33, 64, 97] {
        let mut outs = Vec::new();
        for seed in [&mut s1, &mut s2] {
            let data: Vec<u8> = (0..len).map(|_| splitmix64(seed) as u8).collect();
            let exp: u8 = data.iter().copied().fold(0u8, |a, b| a ^ b);
            let exec = compile_x86_64_exec(
                &u8xor_b.lowered,
                &ExecSpec {
                    buf_inputs: vec![data],
                    ..ExecSpec::default()
                },
            )
            .expect("exec u8_xor_fold");
            let got = (read_le_u64(&run_live_elf_exec("c5_u8_xor", &exec.elf_bytes)) & 0xFF) as u8;
            assert_eq!(got, exp, "u8_xor_fold len={len} mismatch");
            outs.push(got);
        }
        if len >= 8 {
            assert_ne!(outs[0], outs[1], "u8_xor_fold len={len} counterfactual");
        }
    }

    // 3. u32_xor_fold (unbounded ET_EXEC parity + bounded Z3 UNSAT)
    let (u32xor_b, _u32xor_obj) = assert_avx2_packed_only("u32_xor_fold", U32_XOR_FOLD_SRC);
    let _ = assert_avx2_packed_and_bisim("u32_xor_fold_bounded", U32_XOR_FOLD_BOUNDED_SRC);
    for len in [0usize, 1, 7, 8, 9, 17, 33] {
        let mut outs = Vec::new();
        for seed in [&mut s1, &mut s2] {
            let words: Vec<u32> = (0..len).map(|_| splitmix64(seed) as u32).collect();
            let exp: u32 = words.iter().copied().fold(0u32, |a, b| a ^ b);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let exec = compile_x86_64_exec(
                &u32xor_b.lowered,
                &ExecSpec {
                    buf_inputs: vec![bytes],
                    ..ExecSpec::default()
                },
            )
            .expect("exec u32_xor_fold");
            let got = (read_le_u64(&run_live_elf_exec("c5_u32_xor", &exec.elf_bytes)) & 0xFFFF_FFFF)
                as u32;
            assert_eq!(got, exp, "u32_xor_fold len={len} mismatch");
            outs.push(got);
        }
        if len >= 4 {
            assert_ne!(outs[0], outs[1], "u32_xor_fold len={len} counterfactual");
        }
    }

    // 4. u32_bitor_xor_fold (widened u8 ^ u8 -> u32 BitOr)
    let (u32or_b, _u32or_obj) = assert_avx2_packed_only("u32_bitor_xor_fold", U32_BITOR_XOR_SRC);
    let _ = assert_avx2_packed_and_bisim("u32_bitor_xor_fold_bounded", U32_BITOR_XOR_BOUNDED_SRC);
    for len in [0usize, 1, 15, 32, 33, 67] {
        let mut outs = Vec::new();
        for (idx, seed) in [&mut s1, &mut s2].into_iter().enumerate() {
            let mask = if idx == 0 { 0x0Fu8 } else { 0xF0u8 };
            let x: Vec<u8> = (0..len).map(|_| (splitmix64(seed) as u8) & mask).collect();
            let y: Vec<u8> = (0..len).map(|_| (splitmix64(seed) as u8) & mask).collect();
            let exp: u32 = x
                .iter()
                .zip(y.iter())
                .fold(0u32, |acc, (&a, &b)| acc | u32::from(a ^ b));
            let exec = compile_x86_64_exec(
                &u32or_b.lowered,
                &ExecSpec {
                    buf_inputs: vec![x, y],
                    ..ExecSpec::default()
                },
            )
            .expect("exec u32_bitor_xor_fold");
            let got = (read_le_u64(&run_live_elf_exec("c5_u32_bitor", &exec.elf_bytes))
                & 0xFFFF_FFFF) as u32;
            assert_eq!(got, exp, "u32_bitor_xor_fold len={len} mismatch");
            outs.push(got);
        }
        if len >= 4 {
            assert_ne!(outs[0], outs[1], "u32_bitor_xor_fold counterfactual");
        }
    }

    // 5. u8_bitor_xor_fold (u8 BitOr of u8 ^ u8)
    let (u8or_b, _u8or_obj) = assert_avx2_packed_only("u8_bitor_xor_fold", U8_BITOR_XOR_SRC);
    let _ = assert_avx2_packed_and_bisim("u8_bitor_xor_fold_bounded", U8_BITOR_XOR_BOUNDED_SRC);
    for len in [0usize, 1, 15, 32, 33, 67] {
        let mut outs = Vec::new();
        for (idx, seed) in [&mut s1, &mut s2].into_iter().enumerate() {
            let mask = if idx == 0 { 0x0Fu8 } else { 0xF0u8 };
            let x: Vec<u8> = (0..len).map(|_| (splitmix64(seed) as u8) & mask).collect();
            let y: Vec<u8> = (0..len).map(|_| (splitmix64(seed) as u8) & mask).collect();
            let exp: u8 = x
                .iter()
                .zip(y.iter())
                .fold(0u8, |acc, (&a, &b)| acc | (a ^ b));
            let exec = compile_x86_64_exec(
                &u8or_b.lowered,
                &ExecSpec {
                    buf_inputs: vec![x, y],
                    ..ExecSpec::default()
                },
            )
            .expect("exec u8_bitor_xor_fold");
            let got =
                (read_le_u64(&run_live_elf_exec("c5_u8_bitor", &exec.elf_bytes)) & 0xFF) as u8;
            assert_eq!(got, exp, "u8_bitor_xor_fold len={len} mismatch");
            outs.push(got);
        }
        if len >= 4 {
            assert_ne!(outs[0], outs[1], "u8_bitor_xor_fold counterfactual");
        }
    }
}

#[test]
fn law2_counterfactual_scalar64_write_once_latch_keeps_packed_info_none() {
    let memchr_fn = parse_first_fn(NOSTD_MEMCHR_U8_SRC);
    let (memchr_b, _elf_m, memchr_assess) =
        compile_and_classify_native_elf(&memchr_fn).expect("memchr");

    let latch_fn = parse_first_fn(WRITE_ONCE_LATCH_SRC);
    let (latch_b, _elf_l, latch_assess) =
        compile_and_classify_native_elf(&latch_fn).expect("latch");

    assert!(memchr_b.lowered.packed_info.is_some());
    assert!(
        latch_b.lowered.packed_info.is_none(),
        "Scalar64 write_once_latch must keep packed_info == None"
    );
    assert_ne!(
        latch_b.lowered.packed_info.is_some(),
        memchr_b.lowered.packed_info.is_some(),
        "counterfactual latch vs memchr packed_info must differ"
    );
    assert_eq!(memchr_assess.tier, OffloadTier::Avx2OffloadRecommended);
    assert_ne!(
        latch_assess.tier,
        OffloadTier::Avx2OffloadRecommended,
        "Scalar64 latch must not claim Avx2OffloadRecommended"
    );
}

#[test]
fn law3_counterfactual_one_byte_text_mutation_kills_bitop_avx2_reductions() {
    for (tag, src) in [
        ("u8_xor_fold", U8_XOR_FOLD_SRC),
        ("u32_xor_fold_bounded", U32_XOR_FOLD_BOUNDED_SRC),
        ("u32_bitor_xor_fold_bounded", U32_BITOR_XOR_BOUNDED_SRC),
        ("u8_bitor_xor_fold_bounded", U8_BITOR_XOR_BOUNDED_SRC),
    ] {
        let (bundle, obj) = assert_avx2_packed_and_bisim(tag, src);
        let ir = &bundle.opt.optimized.func;
        let is_monoid = classify_monoid_theta(ir).is_some();

        let mut killed = false;
        let code_len = obj.witness.layout.code_len.min(obj.code_bytes.len());
        'scan: for pos in 0..code_len {
            let orig = obj.code_bytes[pos];
            if (0x40..=0x4f).contains(&orig) {
                continue;
            }
            for mask in [0x04u8, 0x01u8] {
                let mut mutated_code = obj.code_bytes.clone();
                mutated_code[pos] = orig ^ mask;
                if is_monoid {
                    if let Ok(mut_elf) = zero::tv::bisim::ops::patch_elf64_rel_text_byte(
                        &obj.elf_bytes,
                        pos,
                        orig,
                        orig ^ mask,
                    ) {
                        let mut_obj = CompiledX86 {
                            kernel_sym: obj.kernel_sym.clone(),
                            code_bytes: mutated_code,
                            elf_bytes: mut_elf,
                            witness: obj.witness.clone(),
                            direct_insns: obj.direct_insns,
                            uses_avx512: obj.uses_avx512,
                        };
                        if let Ok(rep) =
                            verify_compiled_monoid_online_elf(ir, &mut_obj, None, 20_000)
                        {
                            if let TvVerdict::Counterexample(m) = rep.verdict {
                                assert!(!m.is_empty(), "{tag}: empty SAT model");
                                assert_ne!(
                                    TvVerdict::ProvenEquivalent,
                                    TvVerdict::Counterexample(m),
                                );
                                killed = true;
                                break 'scan;
                            }
                        }
                    }
                } else if let Ok(rep) = verify_emitted_kernel_bytes(
                    ir,
                    &obj.witness,
                    &mutated_code,
                    None,
                    Z3_TIMEOUT_MS,
                ) {
                    if let TvVerdict::Counterexample(m) = rep.verdict {
                        assert!(!m.is_empty(), "{tag}: empty SAT model");
                        assert_ne!(TvVerdict::ProvenEquivalent, TvVerdict::Counterexample(m),);
                        killed = true;
                        break 'scan;
                    }
                }
            }
        }
        assert!(
            killed,
            "{tag}: expected 1-byte .text VEX mutation to return Counterexample"
        );
    }
}

fn collect_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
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
fn law4_o_c5_zero_hardcoding_and_hygiene_gate() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = vec![root.join("src/asm/isle/simd_loop_emit.rs")];
    collect_rs_files(&root.join("src/asm/isle/monoid_avx2"), &mut files);
    collect_rs_files(&root.join("src/asm/isle/simd_loop"), &mut files);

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
        "nostd_",
        "u8_xor_fold",
        "u32_xor_fold",
        "probe_ct_eq",
        "sha256",
        "chacha",
        "blake",
        "crc32",
        "paeth",
        "sog_prefilter",
    ];
    let touched_o_c5 = [
        "monoid_avx2/ops/mod.rs",
        "monoid_avx2/ops/tail.rs",
        "monoid_avx2/ops/packed_info.rs",
        "simd_loop/mod.rs",
        "simd_loop/detect.rs",
        "simd_loop/plan.rs",
        "simd_loop/lcs_emit.rs",
        "simd_loop/reduce_op.rs",
        "simd_loop_emit.rs",
    ];
    for path in files {
        let body = fs::read_to_string(&path).expect("read O_C5 file");
        assert!(
            body.len() < 40_000,
            "{} exceeded 40,000 B ({})",
            path.display(),
            body.len()
        );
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
        let is_touched = touched_o_c5
            .iter()
            .any(|suffix| path.to_string_lossy().ends_with(suffix));
        let scan_text = if is_touched {
            body.to_ascii_lowercase()
        } else {
            body.lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
                .to_ascii_lowercase()
        };
        for bad in forbidden_names {
            assert!(
                !scan_text.contains(bad),
                "{} contains forbidden crate/kernel name {bad}",
                path.display()
            );
        }
    }
}
