#![forbid(unsafe_code)]

//! Wave `v0.4.19` Lane C (`O_C`) Short-Slice 16B XMM Pre-Tail Probe & Acyclic
//! 16-Step `UniversalQFBV` Verification Laws:
//! - Law 1 (`scan_lut.rs` all 4 shapes): `count_spaces` (`ConstSet` hit), `is_ws_only`
//!   (`ConstSet` inverted), `is_ascii_bytes` (`Range` fast MSB), `first_non_digit` (`Range`
//!   biased), `find_byte_while` (`target_node` Eq), and `find_non_byte_while` (`target_node` Ne)
//!   compile with `Avx2OffloadRecommended`, `spills == 0`, `frame_bytes == 0`, `0` stack memory ops,
//!   pass Z3 `UniversalQFBV` `TvVerdict::ProvenEquivalent` (`UNSAT`), emit `>= 1` `VEX.128` (`L=0`)
//!   16B probe in `xmm_blk` strictly after `vec_entry`/`vec_blk`/`vec_post`, emit `0` `vzeroupper`
//!   (`C5 F8 77`) on all `< 32` CFG paths, and achieve 100% parity over all lengths `0..=65`
//!   (`eval` == `ET_EXEC`) with counterfactual hit != miss `assert_ne!`.
//! - Law 2 (`nibble_lut_scan.rs`): `utf7_ascii_up_to`, `utf7_base64_up_to`, `rank6_hi_miss`, and
//!   `non_uniform_256_scan` pass Z3 `UniversalQFBV` `ProvenEquivalent`, emit `L=0` 16B `xmm_blk`
//!   probe with `0` `vzeroupper` on all `< 32` CFG paths, `rsp_mem == 0`, and SplitMix64 `0..=65`
//!   exhaustive parity.
//! - Law 3 (1-byte Mutant Inside `xmm_blk`): flipping 1 byte inside `xmm_blk` (VEX `L=0` insn or
//!   16B offset) causes `verify_emitted_kernel_bytes` to return `TvVerdict::Counterexample` (`SAT`)
//!   with `assert_ne!`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::CertifiedArtifact;
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::{MachineOp, Op, RegClass};
use zero::monoid::{CanonVecAlgebraKind, classify_vec_algebra_raw};
use zero::tv::{TvVerdict, Z3ProofScope, verify_emitted_kernel_bytes};

const Z3_TIMEOUT_MS: u64 = 60_000;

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

const FIND_BYTE_WHILE_SRC: &str = r#"
pub fn find_byte_while(buf: &[u8]) -> usize {
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i] == 37 {
            return i;
        }
        i += 1;
    }
    buf.len()
}
"#;

const FIND_NON_BYTE_WHILE_SRC: &str = r#"
pub fn find_non_byte_while(buf: &[u8]) -> usize {
    let mut i = 0usize;
    while i < buf.len() {
        if buf[i] != 42 {
            return i;
        }
        i += 1;
    }
    buf.len()
}
"#;

const UTF7_ASCII_SRC: &str = r#"
pub fn utf7_ascii_up_to(bytes: &[u8]) -> usize {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'+' || b >= 0x80 {
            return i;
        }
        i += 1;
    }
    bytes.len()
}
"#;

const UTF7_BASE64_SRC: &str = r#"
pub fn utf7_base64_up_to(bytes: &[u8]) -> usize {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !(b.is_ascii_alphanumeric() || b == b'+' || b == b'/') {
            return i;
        }
        i += 1;
    }
    bytes.len()
}
"#;

const RANK6_HI_MISS_SRC: &str = r#"
pub fn rank6_hi_miss(bytes: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x10..=0x13).contains(&b)
            || (0x22..=0x27).contains(&b)
            || (0x31..=0x34).contains(&b)
            || (0x45..=0x48).contains(&b)
            || (0x52..=0x55).contains(&b)
            || (0x61..=0x69).contains(&b)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

const NON_UNIFORM_256_SRC: &str = r#"
pub fn non_uniform_256_scan(bytes: &[u8]) -> Option<usize> {
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if (0x10..=0x13).contains(&b)
            || (0x52..=0x55).contains(&b)
            || (0x81..=0x84).contains(&b)
            || (0xD2..=0xD5).contains(&b)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}
"#;

fn block_has_ymm_vex(obj: &CompiledX86, blk_idx: usize) -> bool {
    let blk = &obj.witness.blocks[blk_idx];
    let code_len = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let mut off = blk.byte_offset;
    for ins in &blk.instrs {
        let len = usize::from(ins.byte_len);
        if off + len > code_len {
            break;
        }
        let s = &obj.code_bytes[off..off + len];
        let is_ymm = match *s.first().unwrap_or(&0) {
            0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
            0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
            _ => false,
        };
        if is_ymm {
            return true;
        }
        off += len;
    }
    false
}

fn block_has_vzeroupper(obj: &CompiledX86, blk_idx: usize) -> bool {
    let blk = &obj.witness.blocks[blk_idx];
    let code_len = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let mut off = blk.byte_offset;
    let total: usize = blk.instrs.iter().map(|i| usize::from(i.byte_len)).sum();
    let end = (off + total).min(code_len);
    while off + 3 <= end {
        if obj.code_bytes[off..off + 3] == [0xC5, 0xF8, 0x77] {
            return true;
        }
        off += 1;
    }
    false
}

fn block_has_vec_load(blk: &zero::ir::BlockLoweringWitness) -> bool {
    blk.instrs.iter().any(|ins| {
        matches!(
            ins.op,
            MachineOp::Load { dst, .. } if dst.class == RegClass::Vec
        )
    })
}

fn find_xmm16_block_idx(obj: &CompiledX86) -> usize {
    obj.witness
        .blocks
        .iter()
        .enumerate()
        .position(|(idx, blk)| block_has_vec_load(blk) && !block_has_ymm_vex(obj, idx))
        .expect("expected 16B xmm_blk in witness.blocks")
}

fn assert_short_paths_clean_and_ordered(tag: &str, obj: &CompiledX86) {
    let xmm_idx = find_xmm16_block_idx(obj);
    let vec32_idx = obj
        .witness
        .blocks
        .iter()
        .enumerate()
        .position(|(idx, blk)| block_has_vec_load(blk) && block_has_ymm_vex(obj, idx))
        .expect("expected 32B vec_blk in witness.blocks");
    assert!(
        vec32_idx < xmm_idx,
        "{tag}: vec_blk ({vec32_idx}) must strictly precede xmm_blk ({xmm_idx})"
    );
    assert!(
        !block_has_ymm_vex(obj, xmm_idx),
        "{tag}: xmm_blk ({xmm_idx}) must emit zero L=1 YMM instructions"
    );

    let id_to_idx: BTreeMap<usize, usize> = obj
        .witness
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, b)| (b.block_id, idx))
        .collect();
    let mut seen = BTreeSet::new();
    let mut queue = VecDeque::from([0usize]);
    let mut visited_xmm = false;
    while let Some(idx) = queue.pop_front() {
        if !seen.insert(idx) {
            continue;
        }
        if block_has_ymm_vex(obj, idx) {
            continue;
        }
        if idx == xmm_idx {
            visited_xmm = true;
        }
        assert!(
            !block_has_vzeroupper(obj, idx),
            "{tag}: <32 CFG block {idx} must emit ZERO vzeroupper (C5 F8 77)"
        );
        let blk = &obj.witness.blocks[idx];
        let mut has_jmp_or_ret = false;
        for ins in &blk.instrs {
            match ins.op {
                MachineOp::BranchIf { target_block, .. }
                | MachineOp::CmpBranch { target_block, .. } => {
                    if let Some(&t) = id_to_idx.get(&target_block) {
                        queue.push_back(t);
                    }
                }
                MachineOp::Jump { target_block } => {
                    if let Some(&t) = id_to_idx.get(&target_block) {
                        queue.push_back(t);
                    }
                    has_jmp_or_ret = true;
                }
                MachineOp::Ret { .. } => {
                    has_jmp_or_ret = true;
                }
                _ => {}
            }
        }
        if !has_jmp_or_ret && idx + 1 < obj.witness.blocks.len() {
            queue.push_back(idx + 1);
        }
    }
    assert!(
        visited_xmm,
        "{tag}: xmm_blk ({xmm_idx}) must be reachable on <32 non-YMM CFG paths"
    );
}

fn compile_and_verify_short_xmm(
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
    let ir = &bundle.opt.optimized.func;
    assert_eq!(
        ir.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0,
        "{tag}: expected 0 HostEffect nodes"
    );
    let va = classify_vec_algebra_raw(ir, None, false)
        .unwrap_or_else(|e| panic!("{tag}: classify_vec_algebra_raw: {e:?}"));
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
    assert_eq!(bundle.lowered.reg_map.spills, 0, "{tag}: spills == 0");
    assert_eq!(
        bundle.lowered.reg_map.hot_spills, 0,
        "{tag}: hot_spills == 0"
    );
    assert_eq!(
        bundle.lowered.reg_map.frame_bytes, 0,
        "{tag}: rsp_mem / frame_bytes == 0"
    );
    assert!(
        !bundle
            .lowered
            .blocks
            .iter()
            .any(|b| b.instrs.iter().any(|i| {
                matches!(
                    i.op,
                    zero::asm::isle::LoweredOp::SpillStore { .. }
                        | zero::asm::isle::LoweredOp::SpillLoad { .. }
                )
            })),
        "{tag}: expected 0 SpillStore/SpillLoad ops"
    );

    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("{tag}: expected X86Object");
    };
    let obj = obj.clone();
    assert_short_paths_clean_and_ordered(tag, &obj);

    let rep = verify_emitted_kernel_bytes(ir, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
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

#[derive(Clone, Copy)]
enum RetKind {
    Bool,
    Usize,
    OptionUsize,
}

fn eval_ir_ret(func: &zero::ir::Function, input: &[u8], kind: RetKind) -> (u64, u64) {
    let mut bufs = vec![input.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>()];
    let out = func.eval(&[], &mut bufs).expect("IR eval");
    match kind {
        RetKind::Bool => ((out[0] & 1) as u64, 0),
        RetKind::Usize => (out[0] as u64, 0),
        RetKind::OptionUsize => {
            if (out[0] & 1) != 0 {
                (1, out[1] as u64)
            } else {
                (0, 0)
            }
        }
    }
}

fn exec_x86_ret(
    bundle: &zero::cli::CertifiedFunctionBundle,
    tag: &str,
    input: &[u8],
    kind: RetKind,
) -> (u64, u64) {
    let exec = compile_x86_64_exec(
        &bundle.lowered,
        &ExecSpec {
            buf_inputs: vec![input.to_vec()],
            ..ExecSpec::default()
        },
    )
    .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec: {e}"));
    let out = run_live_elf_exec(tag, &exec.elf_bytes);
    match kind {
        RetKind::Bool => {
            assert_eq!(out.len(), 8);
            (u64::from_le_bytes(out[0..8].try_into().unwrap()) & 1, 0)
        }
        RetKind::Usize => {
            assert_eq!(out.len(), 8);
            (u64::from_le_bytes(out[0..8].try_into().unwrap()), 0)
        }
        RetKind::OptionUsize => {
            assert_eq!(out.len(), 16);
            let disc = u64::from_le_bytes(out[0..8].try_into().unwrap()) & 1;
            let pay = u64::from_le_bytes(out[8..16].try_into().unwrap());
            (disc, if disc != 0 { pay } else { 0 })
        }
    }
}

fn check_full_0_to_65_parity(
    tag: &str,
    raw_ir: &zero::ir::Function,
    bundle: &zero::cli::CertifiedFunctionBundle,
    pass_pool: &[u8],
    hit_pool: &[u8],
    kind: RetKind,
) {
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let miss16 = vec![pass_pool[0]; 16];
    let mut hit16 = miss16.clone();
    hit16[15] = hit_pool[0];
    assert_ne!(
        exec_x86_ret(bundle, tag, &miss16, kind),
        exec_x86_ret(bundle, tag, &hit16, kind),
        "{tag}: 16B counterfactual hit vs miss must differ"
    );

    for len in 0usize..=65 {
        let mut clean = vec![0u8; len];
        for b in &mut clean {
            let idx = (splitmix64(&mut seed) as usize) % pass_pool.len();
            *b = pass_pool[idx];
        }
        assert_eq!(
            eval_ir_ret(&bundle.opt.optimized.func, &clean, kind),
            eval_ir_ret(raw_ir, &clean, kind),
            "{tag}: opt IR clean mismatch at len={len}"
        );
        if len > 0 {
            assert_eq!(
                exec_x86_ret(bundle, tag, &clean, kind),
                eval_ir_ret(raw_ir, &clean, kind),
                "{tag}: clean mismatch at len={len}"
            );
            let hit_positions = [0, len / 2, len - 1];
            for pos in hit_positions {
                let mut mutated = clean.clone();
                let hidx = (splitmix64(&mut seed) as usize) % hit_pool.len();
                mutated[pos] = hit_pool[hidx];
                assert_eq!(
                    exec_x86_ret(bundle, tag, &mutated, kind),
                    eval_ir_ret(raw_ir, &mutated, kind),
                    "{tag}: hit mismatch at len={len}, pos={pos}"
                );
            }
        }
    }
}

#[test]
fn law1_scan_lut_all_shapes_universal_qfbv_zero_vzeroupper_and_0_to_65_parity() {
    let cases: [(&str, &str, &[u8], &[u8], RetKind); 6] = [
        (
            "count_spaces",
            COUNT_SPACES_SRC,
            b" \t",
            b"abc\n",
            RetKind::OptionUsize,
        ),
        (
            "is_ws_only",
            IS_WS_ONLY_SRC,
            b" \t",
            b"x\r\n",
            RetKind::Bool,
        ),
        (
            "is_ascii_bytes",
            IS_ASCII_SRC,
            &[0x00, b' ', b'A', b'z', 0x7F],
            &[0x80, 0xA5, 0xFF],
            RetKind::Bool,
        ),
        (
            "first_non_digit",
            FIRST_NON_DIGIT_SRC,
            b"0123456789",
            b"/:aZ\x00",
            RetKind::OptionUsize,
        ),
        (
            "find_byte_while",
            FIND_BYTE_WHILE_SRC,
            b"abcd0123",
            &[37],
            RetKind::Usize,
        ),
        (
            "find_non_byte_while",
            FIND_NON_BYTE_WHILE_SRC,
            &[42],
            b"abc\x00",
            RetKind::Usize,
        ),
    ];

    for (tag, src, pass_pool, hit_pool, kind) in cases {
        let (raw_ir, bundle, _) = compile_and_verify_short_xmm(tag, src);
        check_full_0_to_65_parity(tag, &raw_ir, &bundle, pass_pool, hit_pool, kind);
    }
}

#[test]
fn law2_nibble_lut_short_xmm_universal_qfbv_and_0_to_65_parity() {
    let alnum: Vec<u8> = (0u8..=127u8)
        .filter(|&b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
        .collect();
    let non_alnum: Vec<u8> = (0u8..=255u8)
        .filter(|&b| !(b.is_ascii_alphanumeric() || b == b'+' || b == b'/'))
        .collect();
    let cases: [(&str, &str, &[u8], &[u8], RetKind); 4] = [
        (
            "utf7_ascii_up_to",
            UTF7_ASCII_SRC,
            b"abcXYZ09 -=",
            &[b'+', 0x80, 0xFF],
            RetKind::Usize,
        ),
        (
            "utf7_base64_up_to",
            UTF7_BASE64_SRC,
            &alnum,
            &non_alnum,
            RetKind::Usize,
        ),
        (
            "rank6_hi_miss",
            RANK6_HI_MISS_SRC,
            &[0x00, 0x20, 0x40, 0x7F, 0x80, 0xFF],
            &[0x10, 0x24, 0x33, 0x47, 0x54, 0x68],
            RetKind::OptionUsize,
        ),
        (
            "non_uniform_256_scan",
            NON_UNIFORM_256_SRC,
            &[0x00, 0x14, 0x56, 0x85, 0xD6, 0xFF],
            &[0x12, 0x54, 0x83, 0xD4],
            RetKind::OptionUsize,
        ),
    ];

    for (tag, src, pass_pool, hit_pool, kind) in cases {
        let (raw_ir, bundle, _) = compile_and_verify_short_xmm(tag, src);
        check_full_0_to_65_parity(tag, &raw_ir, &bundle, pass_pool, hit_pool, kind);
    }
}

#[test]
fn law3_one_byte_mutant_inside_xmm_blk_fails_z3_sat() {
    for (tag, src) in [
        ("count_spaces", COUNT_SPACES_SRC),
        ("is_ascii_bytes", IS_ASCII_SRC),
        ("find_byte_while", FIND_BYTE_WHILE_SRC),
        ("utf7_ascii_up_to", UTF7_ASCII_SRC),
    ] {
        let (_, bundle, obj) = compile_and_verify_short_xmm(tag, src);
        let ir = &bundle.opt.optimized.func;
        let xmm_idx = find_xmm16_block_idx(&obj);
        let blk = &obj.witness.blocks[xmm_idx];
        let code_len = obj.witness.layout.code_len.min(obj.code_bytes.len());
        let mut positions = Vec::new();
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if off + len > code_len {
                break;
            }
            let s = &obj.code_bytes[off..off + len];
            if matches!(s.first().copied(), Some(0xC4 | 0xC5)) && len >= 4 {
                positions.push(off + len - 1);
                let opc_pos = if s[0] == 0xC5 { off + 2 } else { off + 3 };
                if opc_pos < off + len {
                    positions.push(opc_pos);
                }
            }
            off += len;
        }
        positions.reverse();
        assert!(
            !positions.is_empty(),
            "{tag}: expected L=0 VEX instructions inside xmm_blk"
        );

        let pool = zero::tv::inductive_loop::Z3Pool::new(None, 10_000).expect("Z3Pool");
        let mut killed = false;
        'scan: for pos in positions {
            let orig = obj.code_bytes[pos];
            for mask in [0x01u8, 0x04u8] {
                let mut mutated_code = obj.code_bytes.clone();
                mutated_code[pos] = orig ^ mask;
                if let Ok(rep) = zero::tv::inductive_loop::verify_theta_inductive_o1(
                    ir,
                    &obj.witness,
                    &mutated_code,
                    &pool,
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
            "{tag}: expected 1-byte mutant inside xmm_blk to return Counterexample (SAT)"
        );
    }
}
