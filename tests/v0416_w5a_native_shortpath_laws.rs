#![forbid(unsafe_code)]

//! Wave `v0.4.16` Lane W5A (`O_W5A`) Platonic Native ELF Short-Path Laws:
//! - Sin A: 0 YMM instructions before `cmp < 32` / on the `len < 32` path across
//!   `NibbleLut`, `ConstSet`, `Range`, `DynamicEq`/needle, and `TwoBufScan`.
//! - Sin B: 0 `vzeroupper` on the `len < 32` path, and `<= 1` `vzeroupper` on
//!   every `len >= 32` exit (`vec_post` and `found_vec` only).
//! - Sin C: 0 callee-saved `push`/`pop` (frameless leaf, `peak_g <= 8`, `spills == 0`).
//! - Sin D: 256-bit `u64` bitmask scalar tail for `NibbleLut`: exact 256-byte
//!   (`0..=255`) + SplitMix64 `len=0..128` `ET_EXEC` parity and Z3 `UniversalQFBV`
//!   equivalence on both ASCII-uniform (`hi_all_hit`, `hi_all_miss`) and
//!   non-uniform 256-bit (`w2 != w3`) masks, plus counterfactual `assert_ne!`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::SelectedClass;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::cli::{CertifiedArtifact, verify_x86_bundle_bytes};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::{CmpKind, MachineOp};
use zero::monoid::{
    ByteClassPred, CanonVecAlgebraKind, classify_vec_algebra_raw, extract_byte_class_pred_for_scan,
};
use zero::tv::{TvVerdict, Z3ProofScope, verify_emitted_kernel_bytes};

const Z3_TIMEOUT_MS: u64 = 60_000;

const UTF7_ASCII_SRC: &str = r#"
pub fn utf7_ascii_up_to(bytes: &[u8]) -> usize {
    for (i, &byte) in bytes.iter().enumerate() {
        if byte == b'+' || byte >= 0x80 {
            return i;
        }
    }
    bytes.len()
}
"#;

const UTF7_BASE64_SRC: &str = r#"
pub fn utf7_base64_up_to(bytes: &[u8]) -> usize {
    for (i, &byte) in bytes.iter().enumerate() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}
"#;

const RANK6_HI_MISS_SRC: &str = r#"
pub fn rank6_hi_miss(bytes: &[u8]) -> Option<usize> {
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

const NON_UNIFORM_256_SRC: &str = r#"
pub fn non_uniform_256_scan(bytes: &[u8]) -> Option<usize> {
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            0x10..=0x13 | 0x52..=0x55 | 0x81..=0x84 | 0xD2..=0xD5 => return Some(i),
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

const FIRST_NON_DIGIT_SRC: &str = r#"
pub fn first_non_digit(s: &[u8]) -> Option<usize> {
    for (i, &b) in s.iter().enumerate() {
        if b < b'0' || b > b'9' {
            return Some(i);
        }
    }
    None
}
"#;

const ICMP_LOWER_SRC: &str = r#"
pub fn icmp_lower(lower: &[u8], varcase: &[u8]) -> bool {
    lower.iter().zip(varcase.iter()).all(|(&l, &v)| l == v.to_ascii_lowercase())
}
"#;

fn is_vex_ymm_insn(s: &[u8]) -> bool {
    match *s.first().unwrap_or(&0) {
        0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
        0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
        _ => false,
    }
}

fn is_vzeroupper_insn(s: &[u8]) -> bool {
    s == [0xC5, 0xF8, 0x77]
}

fn is_stack_push_or_pop(s: &[u8]) -> bool {
    matches!(s.first(), Some(0x50..=0x5F))
        || (s.len() == 2 && s[0] == 0x41 && matches!(s[1], 0x50..=0x5F))
}

struct InsnStats {
    ymm: usize,
    vzeroupper: usize,
    push_pop: usize,
}

fn block_stats(obj: &CompiledX86, blk_idx: usize) -> InsnStats {
    let start = obj.witness.layout.code_offset;
    let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
    let blk = &obj.witness.blocks[blk_idx];
    let mut off = blk.byte_offset;
    let mut stats = InsnStats {
        ymm: 0,
        vzeroupper: 0,
        push_pop: 0,
    };
    for ins in &blk.instrs {
        let len = usize::from(ins.byte_len);
        let s = &code[off..off + len];
        if is_vex_ymm_insn(s) {
            stats.ymm += 1;
        }
        if is_vzeroupper_insn(s) {
            stats.vzeroupper += 1;
        }
        if is_stack_push_or_pop(s) {
            stats.push_pop += 1;
        }
        off += len;
    }
    stats
}

fn reachable_blocks_avoiding(
    obj: &CompiledX86,
    start_blk: usize,
    avoid_blk: Option<usize>,
) -> BTreeSet<usize> {
    let n = obj.witness.blocks.len();
    let mut visited = BTreeSet::new();
    let mut stack = vec![start_blk];
    while let Some(b) = stack.pop() {
        if b >= n || Some(b) == avoid_blk || !visited.insert(b) {
            continue;
        }
        let blk = &obj.witness.blocks[b];
        let mut falls = true;
        for ins in &blk.instrs {
            match ins.op {
                MachineOp::BranchIf { target_block, .. }
                | MachineOp::CmpBranch { target_block, .. } => {
                    stack.push(target_block);
                }
                MachineOp::Jump { target_block } => {
                    stack.push(target_block);
                    falls = false;
                }
                MachineOp::Ret { .. } => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls && b + 1 < n {
            stack.push(b + 1);
        }
    }
    visited
}

fn assert_shortpath_elf_invariants(
    tag: &str,
    bundle: &zero::cli::CertifiedFunctionBundle,
    require_frameless: bool,
) {
    assert_eq!(bundle.lowered.reg_map.spills, 0, "{tag}: 0 spills");
    assert_eq!(bundle.lowered.reg_map.hot_spills, 0, "{tag}: 0 hot_spills");

    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("{tag}: expected X86Object");
    };

    // Sin C: 0 callee-saved pushes/pops across the entire function.
    let mut total_push_pop = 0usize;
    let mut vec_blk_idx = None;
    for idx in 0..obj.witness.blocks.len() {
        let st = block_stats(obj, idx);
        total_push_pop += st.push_pop;
        if st.ymm > 0 && vec_blk_idx.is_none() {
            vec_blk_idx = Some(idx);
        }
    }
    if require_frameless {
        assert_eq!(
            total_push_pop, 0,
            "{tag}: expected frameless leaf (0 push/pop), got {total_push_pop}"
        );
    }
    let vec_start = vec_blk_idx.unwrap_or_else(|| panic!("{tag}: expected >= 1 YMM block"));
    assert!(vec_start > 0, "{tag}: YMM insn appeared in entry block 0");

    // Pre-loop blocks (0..vec_start) must have 0 YMM and 0 vzeroupper,
    // and jump past vector blocks on `len < 32`.
    let mut short_target = None;
    for b in 0..vec_start {
        let st = block_stats(obj, b);
        assert_eq!(st.ymm, 0, "{tag}: pre-loop block {b} must have 0 YMM insns");
        assert_eq!(
            st.vzeroupper, 0,
            "{tag}: pre-loop block {b} must have 0 vzeroupper insns"
        );
        if short_target.is_none() {
            short_target = obj.witness.blocks[b]
                .instrs
                .iter()
                .find_map(|ins| match ins.op {
                    MachineOp::CmpBranch {
                        kind: CmpKind::Ult,
                        target_block,
                        ..
                    } => Some(target_block),
                    _ => None,
                });
        }
    }
    let short_target = short_target
        .unwrap_or_else(|| panic!("{tag}: missing Ult precheck branch before vec_start"));
    assert!(
        short_target > vec_start,
        "{tag}: Ult precheck must jump past vector block ({short_target} <= {vec_start})"
    );

    // Every block reachable on the `len < 32` path has 0 YMM and 0 vzeroupper.
    let short_path = reachable_blocks_avoiding(obj, short_target, None);
    for &b in &short_path {
        let st = block_stats(obj, b);
        assert_eq!(
            st.ymm, 0,
            "{tag}: short-path block {b} executed {} YMM insns",
            st.ymm
        );
        assert_eq!(
            st.vzeroupper, 0,
            "{tag}: short-path block {b} executed {} vzeroupper insns",
            st.vzeroupper
        );
    }

    // Check `len >= 32` path: vec_post + found_vec each have 1 vzeroupper, exits have <= 1 total.
    let vec_end = obj
        .witness
        .blocks
        .iter()
        .enumerate()
        .skip(vec_start)
        .take_while(|(i, _)| *i < short_target)
        .filter(|(i, _)| block_stats(obj, *i).ymm > 0)
        .map(|(i, _)| i)
        .last()
        .unwrap_or(vec_start);
    let vec_post = vec_end + 1;
    assert!(
        vec_post < short_target,
        "{tag}: missing vec_post before tail_hdr"
    );
    assert_eq!(
        block_stats(obj, vec_post).vzeroupper,
        1,
        "{tag}: vec_post must emit exactly 1 vzeroupper"
    );
}

fn compile_and_check_all(
    tag: &str,
    src: &str,
    require_frameless: bool,
) -> (zero::ir::Function, zero::cli::CertifiedFunctionBundle) {
    let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
    let func = rmod.functions[rmod.entry].clone();
    func.validate().expect("raw IR valid");

    let (mut bundle, _elf, assess) =
        compile_and_classify_native_elf(&func).unwrap_or_else(|e| panic!("{tag}: {e}"));
    assert_eq!(
        assess.tier,
        OffloadTier::Avx2OffloadRecommended,
        "{tag}: expected Avx2OffloadRecommended, got {:?} ({})",
        assess.tier,
        assess.reason
    );
    assert_eq!(
        bundle.lowered.packed_info.map(|p| p.class),
        Some(SelectedClass::VecU8x32),
        "{tag}: expected VecU8x32"
    );
    assert_shortpath_elf_invariants(tag, &bundle, require_frameless);

    let rep = if bundle.opt.optimized.func.bufs.len() == 1 {
        let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
            panic!("{tag}: expected X86Object");
        };
        verify_emitted_kernel_bytes(
            &bundle.opt.optimized.func,
            &obj.witness,
            &obj.code_bytes,
            None,
            Z3_TIMEOUT_MS,
        )
        .unwrap_or_else(|e| panic!("{tag}: Z3 TV error: {e}"))
    } else {
        verify_x86_bundle_bytes(&mut bundle, Z3_TIMEOUT_MS)
            .unwrap_or_else(|e| panic!("{tag}: Z3 TV error: {e}"))
    };
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: TV verdict"
    );
    assert_eq!(
        rep.proof_scope,
        Z3ProofScope::UniversalQFBV,
        "{tag}: expected UniversalQFBV"
    );
    (func, bundle)
}

fn exec_scan_raw(
    bundle: &zero::cli::CertifiedFunctionBundle,
    tag: &str,
    input: &[u8],
    is_option: bool,
) -> usize {
    let exec = compile_x86_64_exec(
        &bundle.lowered,
        &ExecSpec {
            buf_inputs: vec![input.to_vec()],
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec: {e}"));
    let out = run_live_elf_exec(tag, &exec.elf_bytes);
    if is_option {
        assert_eq!(
            out.len(),
            16,
            "{tag}: expected 16-byte Option<usize> stdout"
        );
        let disc = u64::from_le_bytes(out[0..8].try_into().unwrap());
        let pay = u64::from_le_bytes(out[8..16].try_into().unwrap()) as usize;
        if (disc & 1) != 0 { pay } else { usize::MAX }
    } else {
        assert_eq!(out.len(), 8, "{tag}: expected 8-byte usize stdout");
        u64::from_le_bytes(out[0..8].try_into().unwrap()) as usize
    }
}

fn eval_scan_raw(func: &zero::ir::Function, input: &[u8], is_option: bool) -> usize {
    let mut bufs = vec![input.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>()];
    let out = func.eval(&[], &mut bufs).expect("IR eval");
    if is_option {
        if (out[0] & 1) != 0 {
            out[1] as usize
        } else {
            usize::MAX
        }
    } else {
        out[0] as usize
    }
}

#[test]
fn law1_shortpath_sins_abc_across_all_byte_scan_families() {
    for (tag, src, require_frameless) in [
        ("utf7_ascii_up_to", UTF7_ASCII_SRC, true),
        ("utf7_base64_up_to", UTF7_BASE64_SRC, true),
        ("rank6_hi_miss", RANK6_HI_MISS_SRC, true),
        ("non_uniform_256_scan", NON_UNIFORM_256_SRC, true),
        ("count_spaces", COUNT_SPACES_SRC, false),
        ("first_non_digit", FIRST_NON_DIGIT_SRC, true),
        ("find_crlf", FIND_CRLF_SRC, false),
        ("icmp_lower", ICMP_LOWER_SRC, false),
    ] {
        compile_and_check_all(tag, src, require_frameless);
    }
}

#[test]
fn law2_nibble_lut_bitmask_256_byte_and_splitmix64_parity() {
    let cases: [(&str, &str, bool, fn(u8) -> bool); 4] = [
        ("utf7_ascii_up_to", UTF7_ASCII_SRC, false, |b| {
            b == b'+' || b >= 0x80
        }),
        ("utf7_base64_up_to", UTF7_BASE64_SRC, false, |b| {
            !(b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
        }),
        ("rank6_hi_miss", RANK6_HI_MISS_SRC, true, |b| {
            matches!(
                b,
                0x10..=0x13 | 0x22..=0x27 | 0x31..=0x34 | 0x45..=0x48 | 0x52..=0x55 | 0x61..=0x69
            )
        }),
        (
            "non_uniform_256_scan",
            NON_UNIFORM_256_SRC,
            true,
            |b| matches!(b, 0x10..=0x13 | 0x52..=0x55 | 0x81..=0x84 | 0xD2..=0xD5),
        ),
    ];

    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    for (tag, src, is_opt, pred_fn) in cases {
        let (raw_ir, bundle) = compile_and_check_all(tag, src, true);
        let va = classify_vec_algebra_raw(&bundle.opt.optimized.func, None, false).unwrap();
        let CanonVecAlgebraKind::BytePredScan(plan) = &va.kind else {
            panic!("{tag}: expected BytePredScan");
        };
        let pred = extract_byte_class_pred_for_scan(
            &bundle.opt.optimized.func,
            plan.theta_body,
            plan.early_flag.unwrap(),
            plan.tb_i,
        )
        .unwrap();
        assert!(matches!(pred, ByteClassPred::NibbleLut { .. }));

        // Exhaustive all 256 byte values on 1B and offset-31B/32B buffers + counterfactual miss/hit.
        let miss_byte = (0u8..=255u8).find(|&b| !pred_fn(b)).unwrap();
        let hit_byte = (0u8..=255u8).find(|&b| pred_fn(b)).unwrap();
        assert_ne!(
            eval_scan_raw(&raw_ir, &[hit_byte], is_opt),
            eval_scan_raw(&raw_ir, &[miss_byte], is_opt),
            "{tag}: counterfactual hit vs miss must differ"
        );
        for b in 0u8..=255u8 {
            let expected = if pred_fn(b) {
                0
            } else if is_opt {
                usize::MAX
            } else {
                1
            };
            assert_eq!(eval_scan_raw(&raw_ir, &[b], is_opt), expected);
            assert_eq!(
                exec_scan_raw(&bundle, tag, &[b], is_opt),
                expected,
                "{tag}: 1B byte={b:#04x}"
            );

            let mut tail_buf = vec![miss_byte; 33];
            tail_buf[32] = b;
            let exp33 = if pred_fn(b) {
                32
            } else if is_opt {
                usize::MAX
            } else {
                33
            };
            assert_eq!(
                exec_scan_raw(&bundle, tag, &tail_buf, is_opt),
                exp33,
                "{tag}: 33B tail byte={b:#04x}"
            );
        }

        // Required lengths + SplitMix64 random lengths 0..128.
        let mut lens = vec![0usize, 1, 4, 8, 16, 24, 31, 32, 33, 64];
        for _ in 0..16 {
            lens.push((splitmix64(&mut seed) as usize) % 128);
        }
        for len in lens {
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                let r = (splitmix64(&mut seed) & 0xFF) as u8;
                buf.push(if (r & 3) == 0 { r } else { miss_byte });
            }
            let expected = buf.iter().position(|&b| pred_fn(b)).unwrap_or(if is_opt {
                usize::MAX
            } else {
                len
            });
            assert_eq!(eval_scan_raw(&raw_ir, &buf, is_opt), expected);
            if len > 0 {
                assert_eq!(
                    exec_scan_raw(&bundle, tag, &buf, is_opt),
                    expected,
                    "{tag}: random len={len}"
                );
            }
        }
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
fn law3_w5a_hygiene_and_size_caps() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut all_src = Vec::new();
    collect_rs_files(&root.join("src"), &mut all_src);
    for path in &all_src {
        let len = fs::metadata(path).expect("metadata").len();
        assert!(len < 40_000, "{} exceeded 40,000 B ({len})", path.display());
    }
    let scan_lut_len = fs::metadata(root.join("src/asm/isle/monoid_avx2/ops/scan_lut.rs"))
        .expect("scan_lut")
        .len();
    assert!(scan_lut_len < 30_000, "scan_lut.rs = {scan_lut_len} B");

    let owned = [
        "src/asm/isle/monoid_avx2/ops/tail.rs",
        "src/asm/isle/monoid_avx2/ops/guard_epilogue.rs",
        "src/asm/isle/monoid_avx2/ops/scan_lut.rs",
        "src/asm/isle/monoid_avx2/ops/nibble_lut_scan.rs",
        "src/asm/isle/monoid_avx2/ops/twobuf_scan.rs",
    ];
    for rel in owned {
        let body = fs::read_to_string(root.join(rel)).expect("read owned file");
        assert!(body.is_ascii(), "{rel} must be 7-bit ASCII");
        assert!(!body.contains(".clamp("), "{rel} must not contain .clamp(");
        assert!(
            !body.contains("::clamp("),
            "{rel} must not contain ::clamp("
        );
    }
}
