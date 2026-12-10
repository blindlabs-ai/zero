#![forbid(unsafe_code)]

//! Wave `v0.4.16` Lane C4 (`O_C4`) SIMD-pack unlock laws:
//! - Law 1: Pure-integer 2-level `Op::Gamma` length-guard flattening (`len_guard_flatten.rs`)
//!   on unflattened `probe_u8_xor_mask_map` and `probe_f32_scale_add` across equal lengths
//!   `{0, 1, 7, 31, 32, 33, 64}` AND mismatched lengths (`len_a != len_b`), verifying
//!   `validate()`, `tcb::verify_all`, `OffloadTier::Avx2OffloadRecommended`, `spills == 0`,
//!   Z3 `witness_bisim` `UNSAT`, and `ET_EXEC` `0-ULP` parity.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{ExecSpec, compile_x86_64_exec};
use zero::cli::offload_tier::{OffloadTier, compile_and_classify_native_elf};
use zero::cli::{CertifiedArtifact, verify_x86_bundle_bytes};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::{BufAccess, CmpKind, ElemTy, Function, Op, RvsdgModule, ZeroStubOracle};
use zero::monoid::{CanonVecAlgebraKind, classify_vec_algebra_raw};
use zero::opt::monoid_vec::{BytePredKind, classify_twobuf_byte_scan_raw};
use zero::tcb::verify_all;
use zero::tv::TvVerdict;

const U32_XOR_MASK_MAP_SRC: &str = r#"
pub fn probe_u32_xor_mask_map(src: &[u32], dst: &mut [u32], mask: u32) {
    if dst.len() != src.len() {
        return;
    }
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = src[i] ^ mask;
        i += 1;
    }
}
"#;

const U8_XOR_MASK_MAP_SRC: &str = r#"
pub fn probe_u8_xor_mask_map(src: &[u8], dst: &mut [u8], mask: u8) {
    if dst.len() != src.len() {
        return;
    }
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = src[i] ^ mask;
        i += 1;
    }
}
"#;

const F32_SCALE_ADD_SRC: &str = r#"
pub fn probe_f32_scale_add(src: &[f32], dst: &mut [f32], scale: f32, bias: f32) {
    if dst.len() != src.len() {
        return;
    }
    let mut i = 0usize;
    while i < dst.len() {
        dst[i] = src[i] * scale + bias;
        i += 1;
    }
}
"#;

fn pack_u32s(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn unpack_f32_bits(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "expected 4-byte aligned f32 buffer");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn compile_verify_unflattened_map_probe(
    tag: &str,
    src: &str,
    require_inductive_proven: bool,
) -> (Function, zero::cli::CertifiedFunctionBundle) {
    let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
    let func = rmod.functions[rmod.entry].clone();
    func.validate().expect("raw MIR IR valid");

    // Verify input IR really starts with a 2-level Gamma guard before optimization.
    let root_gammas: Vec<usize> = func.regions[func.root_region]
        .nodes
        .iter()
        .copied()
        .filter(|&nid| matches!(func.nodes[nid].op, Op::Gamma { .. }))
        .collect();
    assert_eq!(
        root_gammas.len(),
        1,
        "{tag}: expected 1 outer Gamma in root"
    );

    let (mut bundle, _elf, assess) =
        compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
    bundle
        .opt
        .optimized
        .func
        .validate()
        .expect("optimized IR valid");
    assert_eq!(
        bundle.opt.reg_map.stack_slots.len(),
        0,
        "{tag}: expected 0 spills in reg_map"
    );
    assert_eq!(
        bundle.lowered.reg_map.hot_spills, 0,
        "{tag}: expected 0 hot_spills"
    );
    assert_eq!(
        assess.tier,
        OffloadTier::Avx2OffloadRecommended,
        "{tag}: expected Avx2OffloadRecommended, got {assess:?}"
    );
    assert!(
        bundle.lowered.packed_info.is_some(),
        "{tag}: expected packed_info.is_some()"
    );
    assert_eq!(
        bundle
            .opt
            .optimized
            .func
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0,
        "{tag}: expected 0 HostEffect nodes"
    );

    {
        let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
            panic!("{tag}: expected X86Object");
        };
        let pool = zero::tv::inductive_loop::Z3Pool::new(None, 15_000).expect("z3 pool");
        let ind = zero::tv::inductive_loop::verify_theta_inductive_o1(
            &bundle.opt.optimized.func,
            &obj.witness,
            &obj.code_bytes,
            &pool,
        )
        .unwrap_or_else(|e| panic!("{tag}: verify_theta_inductive_o1 failed: {e:?}"));
        eprintln!("{tag} inductive_o1={ind:?}");
        assert!(
            !matches!(ind.verdict, TvVerdict::Counterexample(_)),
            "{tag}: unexpected inductive_o1 Counterexample: {:?}",
            ind.verdict
        );
        if require_inductive_proven {
            assert!(
                matches!(ind.verdict, TvVerdict::ProvenEquivalent),
                "{tag}: expected inductive_o1 ProvenEquivalent, got {:?}",
                ind.verdict
            );
        }
        verify_all(
            &RvsdgModule::single(func.clone()),
            &RvsdgModule::single(bundle.opt.optimized.func.clone()),
            &bundle.opt.pre_fixpoint.witness,
            &bundle.opt.trace,
            &obj.witness,
        )
        .unwrap_or_else(|e| panic!("{tag}: tcb::verify_all failed: {e:?}"));
    }

    let tv_res = verify_x86_bundle_bytes(&mut bundle, 30_000);
    eprintln!("{tag} verify_x86_bundle_bytes(30s)={tv_res:?}");
    let rep = tv_res.unwrap_or_else(|e| panic!("{tag}: verify_x86_bundle_bytes failed: {e}"));
    assert!(
        matches!(rep.verdict, TvVerdict::ProvenEquivalent),
        "{tag}: expected verify_x86_bundle_bytes ProvenEquivalent, got {:?}",
        rep.verdict
    );

    (func, bundle)
}

#[test]
fn law1_two_level_len_guard_flatten_u8_u32_and_f32_maps() {
    let mut seed = 0x5A17_0416_C400_0001u64;
    let mut oracle = ZeroStubOracle;
    let equal_lens = [0usize, 1, 7, 31, 32, 33, 64];
    let mismatched_lens = [(0usize, 1usize), (1, 0), (7, 8), (32, 31), (64, 33)];

    // 1. probe_u8_xor_mask_map (equal + mismatched)
    let (u8_fn, u8_bundle) =
        compile_verify_unflattened_map_probe("probe_u8_xor_mask_map", U8_XOR_MASK_MAP_SRC, false);
    for &len in &equal_lens {
        let src: Vec<u8> = (0..len)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let dst_init: Vec<u8> = (0..len)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let mask = (splitmix64(&mut seed) & 0xFF) as u8;

        let mut host_bufs = vec![
            src.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
            dst_init.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
        ];
        u8_fn
            .eval_with_host(&[i64::from(mask)], &mut host_bufs, &mut oracle)
            .expect("eval u8");
        let expected: Vec<u8> = host_bufs[1].iter().map(|&x| x as u8).collect();
        let mut opt_bufs = vec![
            src.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
            dst_init.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
        ];
        u8_bundle
            .opt
            .optimized
            .func
            .eval_with_host(&[i64::from(mask)], &mut opt_bufs, &mut oracle)
            .expect("eval opt u8");
        assert_eq!(
            opt_bufs[1].iter().map(|&x| x as u8).collect::<Vec<u8>>(),
            expected,
            "u8 equal len={len} pre/opt IR mismatch"
        );

        if len > 0 {
            let spec = ExecSpec {
                buf_inputs: vec![src.clone(), dst_init.clone()],
                scalar_args: vec![i64::from(mask)],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&u8_bundle.lowered, &spec).expect("exec u8 equal");
            let got = run_live_elf_exec(&format!("u8_eq_{len}"), &exe.elf_bytes);
            assert_eq!(got, expected, "u8 equal len={len} ET_EXEC mismatch");
        }
    }
    for &(len_src, len_dst) in &mismatched_lens {
        let src: Vec<u8> = (0..len_src)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let dst_init: Vec<u8> = (0..len_dst)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let mask = ((splitmix64(&mut seed) & 0xFF) as u8) | 1;

        let mut host_bufs = vec![
            src.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
            dst_init.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
        ];
        u8_fn
            .eval_with_host(&[i64::from(mask)], &mut host_bufs, &mut oracle)
            .expect("eval u8 mismatch");
        let expected: Vec<u8> = host_bufs[1].iter().map(|&x| x as u8).collect();
        assert_eq!(expected, dst_init, "mismatched u8 must leave dst untouched");
        let mut opt_bufs = vec![
            src.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
            dst_init.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>(),
        ];
        u8_bundle
            .opt
            .optimized
            .func
            .eval_with_host(&[i64::from(mask)], &mut opt_bufs, &mut oracle)
            .expect("eval opt u8 mismatch");
        assert_eq!(
            opt_bufs[1].iter().map(|&x| x as u8).collect::<Vec<u8>>(),
            expected,
            "u8 mismatch ({len_src}, {len_dst}) pre/opt IR mismatch"
        );

        if len_src > 0 && len_dst > 0 {
            let spec = ExecSpec {
                buf_inputs: vec![src, dst_init],
                scalar_args: vec![i64::from(mask)],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&u8_bundle.lowered, &spec).expect("exec u8 mismatch");
            let got = run_live_elf_exec(&format!("u8_ne_{len_src}_{len_dst}"), &exe.elf_bytes);
            assert_eq!(
                got, expected,
                "u8 mismatched ({len_src}, {len_dst}) ET_EXEC mismatch"
            );
        }
    }

    // 2. probe_f32_scale_add (equal + mismatched, 0-ULP bit-exact)
    let (f32_fn, f32_bundle) =
        compile_verify_unflattened_map_probe("probe_f32_scale_add", F32_SCALE_ADD_SRC, true);
    let rand_f32 = |s: &mut u64| -> f32 {
        let raw = ((splitmix64(s) % 2000) as i32 - 1000) as f32 * 0.125f32;
        raw
    };
    for &len in &equal_lens {
        let src: Vec<f32> = (0..len).map(|_| rand_f32(&mut seed)).collect();
        let dst_init: Vec<f32> = (0..len).map(|_| rand_f32(&mut seed)).collect();
        let scale = 1.75f32;
        let bias = -0.375f32;

        let mut host_bufs = vec![
            src.iter()
                .map(|v| i64::from(v.to_bits()))
                .collect::<Vec<i64>>(),
            dst_init
                .iter()
                .map(|v| i64::from(v.to_bits()))
                .collect::<Vec<i64>>(),
        ];
        f32_fn
            .eval_with_host(
                &[i64::from(scale.to_bits()), i64::from(bias.to_bits())],
                &mut host_bufs,
                &mut oracle,
            )
            .expect("eval f32");
        let expected_bits: Vec<u32> = host_bufs[1].iter().map(|&x| x as u32).collect();

        if len > 0 {
            let spec = ExecSpec {
                buf_inputs: vec![pack_f32s(&src), pack_f32s(&dst_init)],
                scalar_args: vec![i64::from(scale.to_bits()), i64::from(bias.to_bits())],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&f32_bundle.lowered, &spec).expect("exec f32 equal");
            let got_bytes = run_live_elf_exec(&format!("f32_eq_{len}"), &exe.elf_bytes);
            let got_bits = unpack_f32_bits(&got_bytes);
            assert_eq!(
                got_bits, expected_bits,
                "f32 equal len={len} ET_EXEC 0-ULP mismatch"
            );
        }
    }
    for &(len_src, len_dst) in &mismatched_lens {
        let src: Vec<f32> = (0..len_src).map(|_| rand_f32(&mut seed)).collect();
        let dst_init: Vec<f32> = (0..len_dst).map(|_| rand_f32(&mut seed)).collect();
        let scale = 2.5f32;
        let bias = 1.25f32;

        let mut host_bufs = vec![
            src.iter()
                .map(|v| i64::from(v.to_bits()))
                .collect::<Vec<i64>>(),
            dst_init
                .iter()
                .map(|v| i64::from(v.to_bits()))
                .collect::<Vec<i64>>(),
        ];
        f32_fn
            .eval_with_host(
                &[i64::from(scale.to_bits()), i64::from(bias.to_bits())],
                &mut host_bufs,
                &mut oracle,
            )
            .expect("eval f32 mismatch");
        let expected_bits: Vec<u32> = host_bufs[1].iter().map(|&x| x as u32).collect();

        if len_src > 0 && len_dst > 0 {
            let spec = ExecSpec {
                buf_inputs: vec![pack_f32s(&src), pack_f32s(&dst_init)],
                scalar_args: vec![i64::from(scale.to_bits()), i64::from(bias.to_bits())],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&f32_bundle.lowered, &spec).expect("exec f32 mismatch");
            let got_bytes =
                run_live_elf_exec(&format!("f32_ne_{len_src}_{len_dst}"), &exe.elf_bytes);
            let got_bits = unpack_f32_bits(&got_bytes);
            assert_eq!(
                got_bits, expected_bits,
                "f32 mismatched ({len_src}, {len_dst}) ET_EXEC 0-ULP mismatch"
            );
        }
    }

    // 3. probe_u32_xor_mask_map (verify_x86_bundle_bytes Z3 ProvenEquivalent + ET_EXEC 0-ULP)
    let (u32_fn, u32_bundle) =
        compile_verify_unflattened_map_probe("probe_u32_xor_mask_map", U32_XOR_MASK_MAP_SRC, false);
    for &len in &equal_lens {
        let src: Vec<u32> = (0..len).map(|_| splitmix64(&mut seed) as u32).collect();
        let dst_init: Vec<u32> = (0..len).map(|_| splitmix64(&mut seed) as u32).collect();
        let mask = (splitmix64(&mut seed) as u32) | 1;

        let mut host_bufs = vec![
            src.iter().map(|&v| i64::from(v)).collect::<Vec<i64>>(),
            dst_init.iter().map(|&v| i64::from(v)).collect::<Vec<i64>>(),
        ];
        u32_fn
            .eval_with_host(&[i64::from(mask)], &mut host_bufs, &mut oracle)
            .expect("eval u32");
        let expected_bits: Vec<u32> = host_bufs[1].iter().map(|&x| x as u32).collect();

        if len > 0 {
            let spec = ExecSpec {
                buf_inputs: vec![pack_u32s(&src), pack_u32s(&dst_init)],
                scalar_args: vec![i64::from(mask)],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&u32_bundle.lowered, &spec).expect("exec u32 equal");
            let got_bytes = run_live_elf_exec(&format!("u32_eq_{len}"), &exe.elf_bytes);
            let got_bits = unpack_f32_bits(&got_bytes);
            assert_eq!(
                got_bits, expected_bits,
                "u32 equal len={len} ET_EXEC 0-ULP mismatch"
            );
        }
    }
    for &(len_src, len_dst) in &mismatched_lens {
        let src: Vec<u32> = (0..len_src).map(|_| splitmix64(&mut seed) as u32).collect();
        let dst_init: Vec<u32> = (0..len_dst).map(|_| splitmix64(&mut seed) as u32).collect();
        let mask = (splitmix64(&mut seed) as u32) | 1;

        let mut host_bufs = vec![
            src.iter().map(|&v| i64::from(v)).collect::<Vec<i64>>(),
            dst_init.iter().map(|&v| i64::from(v)).collect::<Vec<i64>>(),
        ];
        u32_fn
            .eval_with_host(&[i64::from(mask)], &mut host_bufs, &mut oracle)
            .expect("eval u32 mismatch");
        let expected_bits: Vec<u32> = host_bufs[1].iter().map(|&x| x as u32).collect();
        assert_eq!(expected_bits, dst_init);

        if len_src > 0 && len_dst > 0 {
            let spec = ExecSpec {
                buf_inputs: vec![pack_u32s(&src), pack_u32s(&dst_init)],
                scalar_args: vec![i64::from(mask)],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            };
            let exe = compile_x86_64_exec(&u32_bundle.lowered, &spec).expect("exec u32 mismatch");
            let got_bytes =
                run_live_elf_exec(&format!("u32_ne_{len_src}_{len_dst}"), &exe.elf_bytes);
            let got_bits = unpack_f32_bits(&got_bytes);
            assert_eq!(
                got_bits, expected_bits,
                "u32 mismatched ({len_src}, {len_dst}) ET_EXEC 0-ULP mismatch"
            );
        }
    }
}

const FIND_BYTE_WHILE_SRC: &str = r#"
pub fn find_byte_while(s: &[u8]) -> usize {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] == 37 {
            break;
        }
        i += 1;
    }
    i
}
"#;

const FIND_BYTE_EARLY_RET_SRC: &str = r#"
pub fn find_byte_early_ret(s: &[u8]) -> usize {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] == 37 {
            return i;
        }
        i += 1;
    }
    s.len()
}
"#;

const FIND_NON_BYTE_WHILE_SRC: &str = r#"
pub fn find_non_byte_while(s: &[u8], skip: u8) -> usize {
    let mut i = 0usize;
    while i < s.len() {
        if s[i] != skip {
            break;
        }
        i += 1;
    }
    i
}
"#;

const TWOBUF_PREFIX_WHILE_SRC: &str = r#"
pub fn twobuf_prefix_while(a: &[u8], b: &[u8]) -> usize {
    let mut i = 0usize;
    while i < a.len() && i < b.len() {
        if a[i] != b[i] {
            break;
        }
        i += 1;
    }
    i
}
"#;

const TWOBUF_EQ_EARLY_SRC: &str = r#"
pub fn twobuf_eq_early(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
"#;

const TWOBUF_GAMMA2_CONT_SRC: &str = r#"
pub fn twobuf_gamma2_cont(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut ans = n;
    let mut cont = true;
    while i < n && cont {
        if a[i] != b[i] {
            ans = i;
            cont = false;
        }
        i += 1;
    }
    ans
}
"#;

fn compile_verify_avx2_scan(
    tag: &str,
    src: &str,
    expect_twobuf: bool,
) -> (Function, zero::cli::CertifiedFunctionBundle) {
    let rmod = compile_source_via_rustc_mir(tag, src).expect("compile_source_via_rustc_mir");
    let func = rmod.functions[rmod.entry].clone();
    func.validate().expect("raw MIR IR valid");

    let (mut bundle, _elf, _assess) =
        compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
    bundle
        .opt
        .optimized
        .func
        .validate()
        .expect("optimized IR valid");
    assert_eq!(
        bundle.opt.reg_map.stack_slots.len(),
        0,
        "{tag}: expected 0 spills in reg_map"
    );
    assert_eq!(
        bundle.lowered.reg_map.hot_spills, 0,
        "{tag}: expected 0 hot_spills"
    );

    if expect_twobuf {
        let tb = classify_twobuf_byte_scan_raw(&bundle.opt.optimized.func, None)
            .unwrap_or_else(|| panic!("{tag}: expected classify_twobuf_byte_scan_raw Some"));
        assert!(
            matches!(tb.pred, BytePredKind::TwoBufMismatch { .. }),
            "{tag}: expected BytePredKind::TwoBufMismatch, got {:?}",
            tb.pred
        );
    } else {
        assert!(
            classify_twobuf_byte_scan_raw(&bundle.opt.optimized.func, None).is_none(),
            "{tag}: 1-buf scan must NEVER match classify_twobuf_byte_scan_raw"
        );
        let va = classify_vec_algebra_raw(&bundle.opt.optimized.func, None, false)
            .unwrap_or_else(|e| panic!("{tag}: expected BytePredScan VecAlgebraPlan, got {e:?}"));
        assert!(
            matches!(va.kind, CanonVecAlgebraKind::BytePredScan(_)),
            "{tag}: expected BytePredScan, got {:?}",
            va.kind
        );
    }

    {
        let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
            panic!("{tag}: expected X86Object");
        };
        let has_vex = obj.code_bytes.iter().any(|&b| b == 0xC4 || b == 0xC5);
        assert!(
            has_vex && obj.code_bytes.len() > 160,
            "{tag}: expected genuine AVX2 VEX bytes >160 B, got len={} has_vex={has_vex}",
            obj.code_bytes.len()
        );
        verify_all(
            &RvsdgModule::single(func.clone()),
            &RvsdgModule::single(bundle.opt.optimized.func.clone()),
            &bundle.opt.pre_fixpoint.witness,
            &bundle.opt.trace,
            &obj.witness,
        )
        .unwrap_or_else(|e| panic!("{tag}: tcb::verify_all failed: {e:?}"));
    }

    let rep = verify_x86_bundle_bytes(&mut bundle, 60_000)
        .unwrap_or_else(|e| panic!("{tag}: verify_x86_bundle_bytes failed: {e}"));
    assert!(
        matches!(rep.verdict, TvVerdict::ProvenEquivalent),
        "{tag}: expected Z3 ProvenEquivalent, got {:?}",
        rep.verdict
    );
    (func, bundle)
}

#[test]
fn law2_compound_gamma_byte_scans_path_a_and_path_b() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut oracle = ZeroStubOracle;
    let lens = [0usize, 1, 7, 31, 32, 33, 64, 97];

    // Path B: 1-buf EqConst (find_byte_while, find_byte_early_ret) & NeConst (find_non_byte_while)
    for (tag, src, needle, is_ne) in [
        ("find_byte_while", FIND_BYTE_WHILE_SRC, 37u8, false),
        ("find_byte_early_ret", FIND_BYTE_EARLY_RET_SRC, 37u8, false),
        ("find_non_byte_while", FIND_NON_BYTE_WHILE_SRC, 42u8, true),
    ] {
        let (raw_fn, bundle) = compile_verify_avx2_scan(tag, src, false);
        let mut outputs = Vec::new();
        for &len in &lens {
            let mut buf: Vec<u8> = (0..len)
                .map(|_| {
                    let b = (splitmix64(&mut seed) & 0xFF) as u8;
                    if is_ne {
                        needle
                    } else if b == needle {
                        b ^ 1
                    } else {
                        b
                    }
                })
                .collect();
            if len > 0 && len % 2 == 1 {
                let hit_pos = ((splitmix64(&mut seed) as usize) % len).min(len - 1);
                buf[hit_pos] = if is_ne { needle ^ 0x55 } else { needle };
            }
            let scalar_args = if is_ne {
                vec![i64::from(needle)]
            } else {
                vec![]
            };
            let mut h_bufs = vec![buf.iter().map(|&b| i64::from(b)).collect::<Vec<i64>>()];
            let expected = raw_fn
                .eval_with_host(&scalar_args, &mut h_bufs, &mut oracle)
                .expect("eval 1buf")[0] as usize;
            outputs.push(expected);

            if len > 0 {
                let spec = ExecSpec {
                    buf_inputs: vec![buf],
                    scalar_args,
                    primary_out_buf: None,
                    ..ExecSpec::default()
                };
                let exe = compile_x86_64_exec(&bundle.lowered, &spec).expect("exec 1buf");
                let got_bytes = run_live_elf_exec(&format!("{tag}_{len}"), &exe.elf_bytes);
                let got = usize::from_le_bytes(got_bytes[..8].try_into().unwrap());
                assert_eq!(got, expected, "{tag} len={len} ET_EXEC mismatch");
            }
        }
        // Counterfactual SplitMix64 sensitivity: matching vs non-matching buffers produce distinct results.
        let all_miss = vec![if is_ne { needle } else { needle ^ 1 }; 40];
        let early_hit = vec![if is_ne { needle ^ 1 } else { needle }; 40];
        let args = if is_ne {
            vec![i64::from(needle)]
        } else {
            vec![]
        };
        let r_miss = raw_fn
            .eval_with_host(
                &args,
                &mut vec![all_miss.iter().map(|&b| i64::from(b)).collect()],
                &mut oracle,
            )
            .expect("eval miss")[0];
        let r_hit = raw_fn
            .eval_with_host(
                &args,
                &mut vec![early_hit.iter().map(|&b| i64::from(b)).collect()],
                &mut oracle,
            )
            .expect("eval hit")[0];
        assert_ne!(r_miss, r_hit, "{tag}: counterfactual sensitivity failed");
        assert!(outputs.iter().any(|&v| v > 0));
    }

    // Path A: 2-buf TwoBufMismatch (twobuf_prefix_while, twobuf_eq_early, twobuf_gamma2_cont)
    for (tag, src, is_bool_eq) in [
        ("twobuf_prefix_while", TWOBUF_PREFIX_WHILE_SRC, false),
        ("twobuf_eq_early", TWOBUF_EQ_EARLY_SRC, true),
        ("twobuf_gamma2_cont", TWOBUF_GAMMA2_CONT_SRC, false),
    ] {
        let (raw_fn, bundle) = compile_verify_avx2_scan(tag, src, true);
        let pairs = [
            (0usize, 0usize, true),
            (1, 1, true),
            (1, 1, false),
            (7, 8, true),
            (31, 31, true),
            (32, 32, false),
            (64, 64, true),
            (65, 65, false),
        ];
        let mut results = Vec::new();
        for &(la, lb, same) in &pairs {
            let a: Vec<u8> = (0..la)
                .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
                .collect();
            let mut b: Vec<u8> = if same {
                (0..lb)
                    .map(|i| {
                        a.get(i)
                            .copied()
                            .unwrap_or_else(|| (splitmix64(&mut seed) & 0xFF) as u8)
                    })
                    .collect()
            } else {
                a.clone()
            };
            if !same && !b.is_empty() {
                let mut pos = (splitmix64(&mut seed) as usize) % b.len();
                if pos >= a.len() && !a.is_empty() {
                    pos = a.len() - 1;
                }
                b[pos] ^= 0x5A;
            }
            let mut h_bufs = vec![
                a.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>(),
                b.iter().map(|&x| i64::from(x)).collect::<Vec<i64>>(),
            ];
            let expected = raw_fn
                .eval_with_host(&[], &mut h_bufs, &mut oracle)
                .expect("eval 2buf")[0];
            results.push(expected);

            if la > 0 && lb > 0 {
                let spec = ExecSpec {
                    buf_inputs: vec![a, b],
                    scalar_args: vec![],
                    primary_out_buf: None,
                    ..ExecSpec::default()
                };
                let exe = compile_x86_64_exec(&bundle.lowered, &spec).expect("exec 2buf");
                let got_bytes =
                    run_live_elf_exec(&format!("{tag}_{la}_{lb}_{same}"), &exe.elf_bytes);
                let got = i64::from_le_bytes(got_bytes[..8].try_into().unwrap());
                if is_bool_eq {
                    assert_eq!(
                        got & 1,
                        expected & 1,
                        "{tag} ({la},{lb}) ET_EXEC bool mismatch"
                    );
                } else {
                    assert_eq!(got, expected, "{tag} ({la},{lb}) ET_EXEC mismatch");
                }
            }
        }
        assert_ne!(
            results.iter().min(),
            results.iter().max(),
            "{tag}: counterfactual outputs collapsed to constant"
        );
    }
}

#[test]
fn law3_counterfactual_aliasing_and_unproven_safety_rejection() {
    // 1. Loop-carried alias-group collision must fail closed (FaultAlias), while disjoint succeeds.
    let rmod = compile_source_via_rustc_mir("twobuf_prefix_alias", TWOBUF_PREFIX_WHILE_SRC)
        .expect("compile_source_via_rustc_mir");
    let disjoint = rmod.functions[rmod.entry].clone();
    assert!(compile_and_classify_native_elf(&disjoint).is_ok());

    let mut aliased = disjoint.clone();
    aliased.bufs[0].access = BufAccess::MutNoAlias;
    aliased.bufs[0].alias_group = 7;
    aliased.bufs[1].alias_group = 7;
    let alias_res = compile_and_classify_native_elf(&aliased);
    assert!(
        alias_res.is_err(),
        "aliased MutNoAlias/ReadOnly buffers must fail closed"
    );

    // 2. Unproven SafetyAssert inside a read-only u8 scan must NEVER be bypassed by byte_scan_norm.
    let rmod_scan = compile_source_via_rustc_mir("unproven_scan", FIND_BYTE_WHILE_SRC)
        .expect("compile_source_via_rustc_mir");
    let mut bad_scan = rmod_scan.functions[rmod_scan.entry].clone();
    let root = bad_scan.root_region;
    let c_big = bad_scan.push_node(root, ElemTy::U64, Op::ConstInt(1_000_000));
    let mut mutated = false;
    for nid in 0..bad_scan.nodes.len() {
        if let Op::SafetyAssert { cond, .. } = bad_scan.nodes[nid].op
            && let Op::Cmp(CmpKind::Ult, idx, _) = bad_scan.nodes[cond].op
        {
            bad_scan.nodes[cond].op = Op::Cmp(CmpKind::Ult, idx, c_big);
            mutated = true;
            break;
        }
    }
    assert!(
        mutated,
        "expected BufferBounds SafetyAssert in find_byte_while"
    );
    assert!(
        compile_and_classify_native_elf(&bad_scan).is_err(),
        "unproven SafetyAssert must fail closed"
    );
}

#[test]
fn law4_zero_hardcoding_and_o_c4_hygiene() {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let c4_files = [
        "src/opt/struct_soa/byte_scan_norm.rs",
        "src/opt/struct_soa/len_guard_flatten.rs",
        "src/opt/monoid_vec/ops/twobuf_compound.rs",
        "src/opt/monoid_vec/ops/twobuf_scan.rs",
    ];
    let forbidden_tokens = [
        "ahocorasick",
        "aho_corasick",
        "memchr",
        "bstr",
        "flate2",
        "miniz",
        "regex",
        "sha2",
        "sha1",
        "blake3",
        "crc32",
        "probe_u8_xor",
        "probe_u32_xor",
        "probe_f32_scale",
        "find_byte_while",
        "twobuf_eq_early",
    ];
    for rel in c4_files {
        let path = format!("{manifest_dir}/{rel}");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        assert!(text.len() < 40_000, "{rel} size {} >= 40000", text.len());
        assert!(text.is_ascii(), "{rel} contains non-ASCII");
        assert!(!text.contains(".clamp("), "{rel} contains .clamp(");
        assert!(
            !text.contains("#[allow(") && !text.contains("#[expect("),
            "{rel} contains lint suppression"
        );
        assert!(!text.contains("#[ignore]"), "{rel} contains #[ignore]");
        let lower = text.to_ascii_lowercase();
        for tok in forbidden_tokens {
            assert!(!lower.contains(tok), "{rel} contains hardcoded token {tok}");
        }
    }
}
