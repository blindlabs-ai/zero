#![forbid(unsafe_code)]

//! Platonic Untrusted-Witness Local Bisimulation (`+0` TCB) Law Suite (W13_C).

use zero::asm::{CompiledX86, LoweredFunction, compile_x86_64_object, select_function};
use zero::cli::CertifiedArtifact;
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::fe::parse_rust_module;
use zero::ir::{ArchProfile, Function};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra::apply_pre_ra_collapse;
use zero::opt::prove_and_optimize;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;
use zero::tv::TvVerdict;
use zero::tv::bisim::ops::patch_elf64_rel_text_byte;
use zero::tv::witness_bisim::{
    UntrustedWitness, WitnessBisimReceipt, WitnessLoc, emit_untrusted_witness, verify_with_witness,
};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 15_000;

const IMAGE_PIPE_SRC: &str = r#"
pub fn rgba_luma(r: u32, g: u32, b: u32) -> u32 {
    (r.wrapping_mul(77).wrapping_add(g.wrapping_mul(150)).wrapping_add(b.wrapping_mul(29))) >> 8
}

pub fn gamma_mix(a: u32, b: u32, w: u32) -> u32 {
    let inv = 255u32.wrapping_sub(w);
    (a.wrapping_mul(w).wrapping_add(b.wrapping_mul(inv))) >> 8
}

pub fn image_pipe_pass(pixels: &[u32], out: &mut [u32], n: usize) -> u32 {
    let mut acc = 0u32;
    let mut i = 0usize;
    while i < n && i < pixels.len() && i < out.len() {
        let px = pixels[i];
        let r = (px >> 16) & 255u32;
        let g = (px >> 8) & 255u32;
        let b = px & 255u32;
        let y = (r.wrapping_mul(77).wrapping_add(g.wrapping_mul(150)).wrapping_add(b.wrapping_mul(29))) >> 8;
        out[i] = (y << 16) | (y << 8) | y;
        acc = acc.wrapping_add(y);
        i += 1;
    }
    acc
}
"#;

const TORIN_LAYOUT_SRC: &str = r#"
pub fn clamp_bound(x: f32, lo: f32, hi: f32) -> f32 {
    let t = if x < lo { lo } else { x };
    if t > hi { hi } else { t }
}

pub fn resolve_axis(avail: f32, ratio: f32, pad: f32) -> f32 {
    let scaled = avail * ratio + pad;
    let floor_val = 4.0f32;
    let ceil_val = 4096.0f32;
    let t = if scaled < floor_val { floor_val } else { scaled };
    if t > ceil_val { ceil_val } else { t }
}

pub fn torin_abs_mask(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] & 0x7FFF_FFFFu32;
    }
}
"#;

const CHACHA_STREAM_SRC: &str = r#"
pub fn arx_rot16(a: u32, d: u32) -> u32 {
    let x = a ^ d;
    (x << 16) | (x >> 16)
}

pub fn qr_mix_d(a: u32, b: u32, d: u32) -> u32 {
    let a1 = a.wrapping_add(b);
    let x = d ^ a1;
    (x << 16) | (x >> 16)
}

pub fn chacha_word_round(a0: u32, b0: u32, c0: u32, d0: u32) -> u32 {
    let a1 = a0.wrapping_add(b0);
    let x1 = d0 ^ a1;
    let d1 = (x1 << 16) | (x1 >> 16);
    let c1 = c0.wrapping_add(d1);
    let x2 = b0 ^ c1;
    let b1 = (x2 << 12) | (x2 >> 20);
    a1 ^ b1 ^ c1 ^ d1
}
"#;

const DEFLATE_CRC_SRC: &str = r#"
pub fn adler_step(s1: u32, s2: u32, byte: u32) -> u32 {
    let n1 = (s1.wrapping_add(byte)) % 65521u32;
    let n2 = (s2.wrapping_add(n1)) % 65521u32;
    (n2 << 16) | n1
}

pub fn pack_lz_token(dist: u32, len: u32) -> u32 {
    ((dist & 32767u32) << 9) | (len & 511u32)
}

pub fn deflate_crc_acc(bytes: &[u32], n: usize) -> u32 {
    let mut crc = 0x1234_5678u32;
    let mut i = 0usize;
    while i < n && i < bytes.len() {
        crc = (crc ^ bytes[i]).wrapping_mul(0x0100_0193u32);
        i += 1;
    }
    crc
}
"#;

const PACKED_NEWTYPE_SRC: &str = r#"
pub fn extract_packed_channels(raw: u32) -> u32 {
    let r = (raw >> 24) & 255u32;
    let g = (raw >> 16) & 255u32;
    let b = (raw >> 8) & 255u32;
    let a = raw & 255u32;
    (r.wrapping_mul(3).wrapping_add(g.wrapping_mul(5)).wrapping_add(b).wrapping_add(a)) & 1023u32
}
"#;

struct CompiledArtifact {
    ir: Function,
    compiled: CompiledX86,
    witness: UntrustedWitness,
}

fn compile_all(src: &str) -> Vec<CompiledArtifact> {
    let module = parse_rust_module(src).expect("parse embedded kernel module");
    module
        .functions
        .iter()
        .map(|orig| {
            orig.validate().expect("validate IR");
            let opt = prove_and_optimize(orig, PROF).expect("prove_and_optimize");
            let ir = opt.optimized.func;
            let low: LoweredFunction =
                select_function(&ir, Some(&opt.witness), Some(&opt.reg_map), PROF)
                    .expect("select_function");
            let compiled = compile_x86_64_object(&low).expect("compile_x86_64_object");
            let witness = emit_untrusted_witness(&ir, &low, &compiled.witness)
                .expect("emit_untrusted_witness");
            CompiledArtifact {
                ir,
                compiled,
                witness,
            }
        })
        .collect()
}

fn assert_l1_proven(art: &CompiledArtifact) -> WitnessBisimReceipt {
    let receipt = verify_with_witness(
        &art.ir,
        &art.compiled.elf_bytes,
        &art.witness,
        Z3_TIMEOUT_MS,
    )
    .unwrap_or_else(|e| panic!("L1 verify_with_witness failed for {}: {e}", art.ir.name));
    assert_eq!(
        receipt.verdict,
        TvVerdict::ProvenEquivalent,
        "L1 expected ProvenEquivalent for {}",
        art.ir.name
    );
    assert!(
        receipt.verified_steps > 0,
        "L1 expected verified_steps > 0 for {}",
        art.ir.name
    );
    assert!(
        receipt.total_z3_ms < 50,
        "L1 Z3 latency {}ms >= 50ms budget for {}",
        receipt.total_z3_ms,
        art.ir.name
    );
    receipt
}

#[test]
fn l1_real_rvsdg_kernels_proven_equivalent_under_50ms() {
    for src in [
        IMAGE_PIPE_SRC,
        TORIN_LAYOUT_SRC,
        CHACHA_STREAM_SRC,
        DEFLATE_CRC_SRC,
        PACKED_NEWTYPE_SRC,
    ] {
        for art in compile_all(src) {
            let _ = assert_l1_proven(&art);
        }
    }
}

#[test]
fn l2_corrupted_witness_loc_and_pc_bounds_fail_closed() {
    let arts = compile_all(CHACHA_STREAM_SRC);
    let art = &arts[0];

    let mut bad_abi = art.witness.clone();
    bad_abi.abi.returns[0].1 = WitnessLoc::Gpr(11);
    let r_abi = verify_with_witness(&art.ir, &art.compiled.elf_bytes, &bad_abi, Z3_TIMEOUT_MS)
        .map(|r| r.verdict);
    assert_ne!(r_abi, Ok(TvVerdict::ProvenEquivalent));

    let mut bad_pc = art.witness.clone();
    bad_pc.steps[0].pc_end = bad_pc.steps[0].pc_end.saturating_add(1);
    let r_pc = verify_with_witness(&art.ir, &art.compiled.elf_bytes, &bad_pc, Z3_TIMEOUT_MS)
        .map(|r| r.verdict);
    assert_ne!(r_pc, Ok(TvVerdict::ProvenEquivalent));

    let loop_arts = compile_all(DEFLATE_CRC_SRC);
    let loop_art = loop_arts
        .iter()
        .find(|a| !a.witness.loop_cutpoints.is_empty())
        .expect("deflate_crc_acc must emit loop cutpoint");
    let mut bad_slot = loop_art.witness.clone();
    bad_slot.loop_cutpoints[0].carry_slots[0].loc = WitnessLoc::Gpr(15);
    let r_slot = verify_with_witness(
        &loop_art.ir,
        &loop_art.compiled.elf_bytes,
        &bad_slot,
        Z3_TIMEOUT_MS,
    )
    .map(|r| r.verdict);
    assert_ne!(r_slot, Ok(TvVerdict::ProvenEquivalent));
}

#[test]
fn l3_one_byte_elf_text_and_ripconst_pool_mutation_with_intact_witness() {
    // 3a. Mutate an integer instruction byte in ELF .text with 100% intact witness.
    let chacha_arts = compile_all(CHACHA_STREAM_SRC);
    let art = &chacha_arts[1];
    let mut flipped_int = false;
    for pos in 0..art.witness.code_len {
        let orig = art.compiled.code_bytes[pos];
        if (0x40..=0x4f).contains(&orig) {
            continue;
        }
        for delta in [0x01u8, 0x08, 0x10] {
            let Ok(mutated_elf) =
                patch_elf64_rel_text_byte(&art.compiled.elf_bytes, pos, orig, orig ^ delta)
            else {
                continue;
            };
            let res = verify_with_witness(&art.ir, &mutated_elf, &art.witness, Z3_TIMEOUT_MS);
            assert_ne!(
                res.as_ref().map(|r| &r.verdict).ok(),
                Some(&TvVerdict::ProvenEquivalent),
                "L3 integer .text mutation at +{pos} must never return ProvenEquivalent"
            );
            if matches!(
                res,
                Ok(WitnessBisimReceipt {
                    verdict: TvVerdict::Counterexample(_),
                    ..
                })
            ) {
                flipped_int = true;
                break;
            }
        }
        if flipped_int {
            break;
        }
    }
    assert!(
        flipped_int,
        "L3 expected at least one valid 1-byte ELF .text mutation to yield Counterexample"
    );

    // 3b. Mutate an f32 RipConst pool byte in ELF .text after code_len with 100% intact witness.
    let torin_arts = compile_all(TORIN_LAYOUT_SRC);
    let f32_art = torin_arts
        .iter()
        .find(|a| a.compiled.code_bytes.len() > a.witness.code_len)
        .expect("torin_abs_mask must emit RipConst pool bytes past code_len");
    let pool_pos = f32_art.compiled.code_bytes.len() - 1;
    let orig_pool_byte = f32_art.compiled.code_bytes[pool_pos];
    let mutated_f32_elf = patch_elf64_rel_text_byte(
        &f32_art.compiled.elf_bytes,
        pool_pos,
        orig_pool_byte,
        orig_pool_byte ^ 0x01,
    )
    .expect("patch RipConst pool byte");
    let f32_res = verify_with_witness(
        &f32_art.ir,
        &mutated_f32_elf,
        &f32_art.witness,
        Z3_TIMEOUT_MS,
    )
    .expect("verify mutated RipConst ELF");
    assert_ne!(
        f32_res.verdict,
        TvVerdict::ProvenEquivalent,
        "L3 RipConst pool mutation with intact witness must flip away from ProvenEquivalent"
    );
}

#[test]
fn l4_pc_gap_and_uncovered_instruction_fail_closed() {
    let arts = compile_all(CHACHA_STREAM_SRC);
    let art = &arts[2];
    assert!(art.witness.steps.len() >= 2);

    let mut dropped = art.witness.clone();
    dropped.steps.pop();
    let r_drop = verify_with_witness(&art.ir, &art.compiled.elf_bytes, &dropped, Z3_TIMEOUT_MS);
    assert!(r_drop.is_err(), "L4 dropped trailing step must fail closed");

    let mut gapped = art.witness.clone();
    gapped.steps[1].pc_start = gapped.steps[1].pc_start.saturating_add(1);
    let r_gap = verify_with_witness(&art.ir, &art.compiled.elf_bytes, &gapped, Z3_TIMEOUT_MS);
    assert!(r_gap.is_err(), "L4 PC-gap step must fail closed");

    let mut shrunk_blk = art.witness.clone();
    let last_blk = shrunk_blk.blocks.last_mut().expect("blocks");
    last_blk.pc_end = last_blk.pc_end.saturating_sub(1);
    let r_blk = verify_with_witness(&art.ir, &art.compiled.elf_bytes, &shrunk_blk, Z3_TIMEOUT_MS);
    assert!(r_blk.is_err(), "L4 uncovered block tail must fail closed");
}

const TORIN_LAYOUT_PASS_MOD_SRC: &str = r#"
pub fn clamp_bound(val: f32, lo: f32, hi: f32) -> f32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

pub fn resolve_axis(pref: f32, lo: f32, hi: f32, avail: f32, grow: f32) -> f32 {
    let slack = if avail > pref { avail - pref } else { 0.0f32 };
    let target = pref + grow * slack;
    clamp_bound(target, lo, hi)
}

pub fn merge_area(w: f32, h: f32, pad_x: f32, pad_y: f32) -> f32 {
    let eff_w = if w + pad_x > 0.0f32 {
        w + pad_x
    } else {
        0.0f32
    };
    let eff_h = if h + pad_y > 0.0f32 {
        h + pad_y
    } else {
        0.0f32
    };
    eff_w * eff_h
}

/// @zero
/// @domain n: 0..=4096
pub fn torin_layout_pass(rects: &[f32], bounds: &[f32], out_areas: &mut [f32], n: usize) -> f32 {
    let mut limit = n;
    if limit > 4096usize {
        limit = 4096usize;
    }
    let mut total = 0.0f32;
    for i in 0..limit {
        let base = i * 4usize;
        if i < out_areas.len() && base + 3usize < rects.len() && base + 3usize < bounds.len() {
            let min_w = rects[base];
            let max_w = rects[base + 1usize];
            let pref_w = rects[base + 2usize];
            let raw_h = rects[base + 3usize];
            let avail = bounds[base];
            let pad_x = bounds[base + 1usize];
            let pad_y = bounds[base + 2usize];
            let grow = bounds[base + 3usize];
            let w = resolve_axis(pref_w, min_w, max_w, avail, grow);
            let h_cap = if avail > 1.0f32 { avail } else { 1.0f32 };
            let h = clamp_bound(raw_h, 1.0f32, h_cap);
            let area = merge_area(w, h, pad_x, pad_y);
            out_areas[i] = area;
            total += area;
        }
    }
    total
}
"#;

const THETA_PROJECT_SRC: &str = r#"
pub fn theta_gamma_project_kernel(xs: &[u32], out: &mut [u32], n: usize) -> f32 {
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n && i < xs.len() && i < out.len() {
        let v = xs[i];
        if (i & 1usize) == 0usize {
            out[i] = v.wrapping_add(1u32);
            acc = acc + 1.5f32;
        } else {
            out[i] = 0u32;
        }
        i += 1;
    }
    acc
}

pub fn theta_ripconst_mask(src: &[u32; 8], out: &mut [u32; 8]) {
    for k in 0..8usize {
        out[k] = src[k] & 0x7FFF_FFFFu32;
    }
}
"#;

#[test]
fn l5_torin_layout_pass_packed_simd_honest_boundary() {
    let tmp_dir = std::env::temp_dir().join(format!("zero_l5_torin_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
    let rs_p = tmp_dir.join("kernels.rs");
    let mir_p = tmp_dir.join("kernels.mir");
    std::fs::write(&rs_p, TORIN_LAYOUT_PASS_MOD_SRC).expect("write rs");
    let st = std::process::Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            "torin_l5",
            "--edition",
            "2024",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-A",
            "warnings",
            "-o",
        ])
        .arg(&mir_p)
        .arg(&rs_p)
        .status()
        .expect("spawn rustc");
    assert!(st.success(), "rustc --emit=mir failed");
    let mir_text = std::fs::read_to_string(&mir_p).expect("read mir");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let pairs = parse_mir_crate_text(&mir_text).expect("parse_mir_crate_text");
    let mut work_mod = zero::ir::RvsdgModule {
        name: "torin_l5".to_owned(),
        functions: pairs.into_iter().map(|(_, f)| f).collect(),
        entry: 0,
    };
    let fid = work_mod
        .functions
        .iter()
        .position(|f| f.name == "torin_layout_pass")
        .expect("find torin_layout_pass");
    work_mod.entry = fid;
    let budget = InlineBudget {
        max_callee_nodes: 256,
        max_depth: 4,
        ..InlineBudget::default()
    };
    let _ = inline_pure_dag(&mut work_mod, fid, budget).expect("inline_pure_dag");
    apply_pre_ra_collapse(&mut work_mod.functions[fid], None, None);
    let mut func = work_mod.functions[fid].clone();
    collapse_pure_gammas_and_hoist_bounds(&mut func);
    func = elaborate_function_with_config(&func, ElabConfig::default())
        .expect("aegraph_elab")
        .func;
    apply_pre_ra_collapse(&mut func, None, None);

    let (bundle, _elf, _assess) =
        compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("expected X86Object");
    };
    let ir = &bundle.opt.optimized.func;
    // Honest empirical proof: torin_layout_pass (830 B) is VecF32x8 MainAndTail (8 lanes)
    // using packed_base_reg_map, so emit_untrusted_witness fails closed on missing Theta
    // carry-slot register assignments rather than fabricating a 1-step bisimulation witness.
    assert_eq!(obj.witness.layout.code_len, 830);
    let pi = bundle
        .lowered
        .packed_info
        .expect("torin_layout_pass must lower as VecF32x8 packed SIMD");
    assert_eq!(pi.lanes, 8);
    assert!(pi.is_counted_loop);
    let witness_err = emit_untrusted_witness(ir, &bundle.lowered, &obj.witness)
        .expect_err("packed MainAndTail missing Theta carry locs must fail closed");
    assert!(
        matches!(witness_err, zero::tv::TvError::LoweringStructure(_)),
        "expected LoweringStructure fail-closed boundary, got {witness_err:?}"
    );
}

#[test]
fn l6_theta_nested_gamma_project_witness_bisim_and_mutation_kills() {
    let arts = compile_all(THETA_PROJECT_SRC);
    let art = &arts[0];
    let theta_body = art
        .ir
        .nodes
        .iter()
        .find_map(|n| match n.op {
            zero::ir::Op::Theta { body, .. } => Some(body),
            _ => None,
        })
        .expect("expected Op::Theta in theta_gamma_project_kernel");
    let has_project_in_theta = art.ir.regions[theta_body]
        .nodes
        .iter()
        .any(|&nid| matches!(art.ir.nodes[nid].op, zero::ir::Op::Project { .. }));
    assert!(
        has_project_in_theta,
        "theta_gamma_project_kernel must contain Op::Project inside Theta body"
    );

    let receipt = assert_l1_proven(art);
    assert!(
        receipt.total_z3_ms < 50 || receipt.max_step_ms < 50,
        "L6 theta_gamma_project_kernel expected < 50ms, got {}ms",
        receipt.total_z3_ms
    );
    eprintln!(
        "L6 theta_gamma_project_kernel witness_bisim verdict={:?} total_z3_ms={} code_len={} total_bytes={}",
        receipt.verdict,
        receipt.total_z3_ms,
        art.witness.code_len,
        art.compiled.code_bytes.len()
    );

    // Counterfactual 1: 1-byte .text mutation inside loop body with identical witness W must yield Counterexample.
    let mut killed_text = false;
    let hdr_pc = art.witness.loop_cutpoints[0].header_pc;
    for pos in hdr_pc..art.witness.code_len {
        let orig = art.compiled.code_bytes[pos];
        if (0x40..=0x4f).contains(&orig) {
            continue;
        }
        for delta in [0x01u8, 0x08, 0x10] {
            let Ok(mutated_elf) =
                patch_elf64_rel_text_byte(&art.compiled.elf_bytes, pos, orig, orig ^ delta)
            else {
                continue;
            };
            let res = verify_with_witness(&art.ir, &mutated_elf, &art.witness, Z3_TIMEOUT_MS);
            assert_ne!(
                res.as_ref().map(|r| &r.verdict).ok(),
                Some(&TvVerdict::ProvenEquivalent),
                "L6 .text mutation at +{pos} must never return ProvenEquivalent"
            );
            if matches!(
                res,
                Ok(WitnessBisimReceipt {
                    verdict: TvVerdict::Counterexample(_),
                    ..
                })
            ) {
                killed_text = true;
                break;
            }
        }
        if killed_text {
            break;
        }
    }
    assert!(
        killed_text,
        "L6 expected 1-byte .text mutation Counterexample"
    );

    // Counterfactual 2: 1-byte RipConst pool mutation with identical witness W must yield Counterexample.
    let pool_art = &arts[1];
    assert!(
        pool_art.compiled.code_bytes.len() > pool_art.witness.code_len,
        "theta_ripconst_mask must emit RipConst pool bytes past code_len"
    );
    let _ = assert_l1_proven(pool_art);
    let pool_pos = pool_art.compiled.code_bytes.len() - 1;
    let orig_pool_byte = pool_art.compiled.code_bytes[pool_pos];
    let mutated_pool_elf = patch_elf64_rel_text_byte(
        &pool_art.compiled.elf_bytes,
        pool_pos,
        orig_pool_byte,
        orig_pool_byte ^ 0x01,
    )
    .expect("patch RipConst pool byte");
    let pool_res = verify_with_witness(
        &pool_art.ir,
        &mutated_pool_elf,
        &pool_art.witness,
        Z3_TIMEOUT_MS,
    )
    .expect("verify mutated RipConst ELF");
    assert!(
        matches!(pool_res.verdict, TvVerdict::Counterexample(_)),
        "L6 RipConst mutation expected Counterexample, got {:?}",
        pool_res.verdict
    );
}

const KS1_DEFLATE_SRC: &str = r#"
pub fn adler_step(state: u32, byte: u8) -> u32 {
    let s1 = ((state & 65535u32) + (byte as u32)) % 65521u32;
    let s2 = ((state >> 16u32) + s1) % 65521u32;
    (s2 << 16u32) | s1
}

pub fn mix_crc(crc: u32, byte: u8) -> u32 {
    let poly = 0x82F6_3B78u32;
    let mut c = crc ^ (byte as u32);
    let m0 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m0);
    let m1 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m1);
    let m2 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m2);
    let m3 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m3);
    let m4 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m4);
    let m5 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m5);
    let m6 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m6);
    let m7 = 0u32.wrapping_sub(c & 1u32);
    (c >> 1u32) ^ (poly & m7)
}

pub fn pack_lz_token(is_match: u32, val: u32, dist: u32) -> u32 {
    ((is_match & 1u32) << 31u32) | ((val & 32767u32) << 16u32) | (dist & 65535u32)
}

pub fn xor_fold(adler: u32, crc: u32, tok: u32) -> u8 {
    let tag = tok >> 31u32;
    let payload = (tok >> 16u32) & 32767u32;
    let dist = tok & 65535u32;
    let mixed = adler ^ crc ^ payload.wrapping_mul(0x9E37u32) ^ dist ^ tag;
    let folded = mixed ^ (mixed >> 8u32) ^ (mixed >> 16u32) ^ (mixed >> 24u32);
    (folded & 255u32) as u8
}

pub fn deflate_crc_pass(src: &[u8], dst: &mut [u8], n: usize, init_crc: u32) -> u32 {
    let mut limit = n;
    if src.len() < limit {
        limit = src.len();
    }
    if dst.len() < limit {
        limit = dst.len();
    }
    let mut adler = 1u32;
    let mut crc = init_crc;
    for i in 0..limit {
        let b = src[i];
        adler = adler_step(adler, b);
        crc = mix_crc(crc, b);
        let is_match = if (b & 3u8) == 0u8 { 1u32 } else { 0u32 };
        let val = (b as u32) + ((i as u32) & 255u32);
        let dist = (i as u32) & 65535u32;
        let tok = pack_lz_token(is_match, val, dist);
        dst[i] = xor_fold(adler, crc, tok);
    }
    adler ^ crc
}
"#;

const KS1_CHACHA_SRC: &str = r#"
pub fn arx_rot16(x: u32) -> u32 {
    (x << 16u32) | (x >> 16u32)
}

pub fn arx_rot12(x: u32) -> u32 {
    (x << 12u32) | (x >> 20u32)
}

pub fn arx_rot8(x: u32) -> u32 {
    (x << 8u32) | (x >> 24u32)
}

pub fn arx_rot7(x: u32) -> u32 {
    (x << 7u32) | (x >> 25u32)
}

pub fn qr_mix_d(a: u32, b: u32, d: u32) -> u32 {
    arx_rot16(d ^ a.wrapping_add(b))
}

pub fn qr_mix_b(b: u32, c: u32, d1: u32) -> u32 {
    arx_rot12(b ^ c.wrapping_add(d1))
}

pub fn qr_mix_d2(a1: u32, b1: u32, d1: u32) -> u32 {
    arx_rot8(d1 ^ a1.wrapping_add(b1))
}

pub fn qr_mix_b2(b1: u32, c1: u32, d2: u32) -> u32 {
    arx_rot7(b1 ^ c1.wrapping_add(d2))
}

pub fn chacha_word_round(s0: u32, s1: u32, s2: u32, s3: u32) -> u32 {
    let a1 = s0.wrapping_add(s1);
    let d1 = qr_mix_d(s0, s1, s3);
    let c1 = s2.wrapping_add(d1);
    let b1 = qr_mix_b(s1, s2, d1);
    let a2 = a1.wrapping_add(b1);
    let d2 = qr_mix_d2(a1, b1, d1);
    let c2 = c1.wrapping_add(d2);
    let b2 = qr_mix_b2(b1, c1, d2);
    a2 ^ b2 ^ c2 ^ d2
}

pub fn chacha_stream_pass(
    in_words: &[u32],
    key_words: &[u32],
    out_words: &mut [u32],
    n: usize,
    nonce0: u32,
    nonce1: u32,
) -> u32 {
    let mut limit = n;
    if in_words.len() < limit {
        limit = in_words.len();
    }
    if key_words.len() < limit {
        limit = key_words.len();
    }
    if out_words.len() < limit {
        limit = out_words.len();
    }
    let mut chk = 0u32;
    let mut state = 0x6170_7865u32 ^ nonce0;
    for i in 0..limit {
        let kw = key_words[i];
        let s0 = state ^ 0x3320_646Eu32;
        let s1 = kw;
        let s2 = nonce0.wrapping_add(i as u32);
        let s3 = nonce1 ^ (kw >> 1u32);
        let ks = chacha_word_round(s0, s1, s2, s3);
        let cipher = in_words[i] ^ ks;
        out_words[i] = cipher;
        state = ks.wrapping_add(0x7962_2D32u32);
        chk ^= cipher;
    }
    chk
}
"#;

fn compile_inlined_kernel(src: &str, fn_name: &str) -> zero::cli::CertifiedFunctionBundle {
    let mut work_mod = parse_rust_module(src).expect("parse ks1 module");
    let fid = work_mod
        .functions
        .iter()
        .position(|f| f.name == fn_name)
        .expect("find target fn");
    work_mod.entry = fid;
    let budget = InlineBudget {
        max_callee_nodes: 256,
        max_depth: 4,
        ..InlineBudget::default()
    };
    let _ = inline_pure_dag(&mut work_mod, fid, budget).expect("inline_pure_dag");
    apply_pre_ra_collapse(&mut work_mod.functions[fid], None, None);
    let mut func = work_mod.functions[fid].clone();
    collapse_pure_gammas_and_hoist_bounds(&mut func);
    func = elaborate_function_with_config(&func, ElabConfig::default())
        .expect("aegraph_elab")
        .func;
    apply_pre_ra_collapse(&mut func, None, None);
    let (bundle, _elf, _assess) =
        compile_and_classify_native_elf(&func).expect("compile_and_classify_native_elf");
    bundle
}

#[test]
fn l7_ks1_deflate_chacha_witness_bisim_laws() {
    // 1. mix_crc: shr + sbb CF parity MUST prove ProvenEquivalent AND kill 1-byte .text mutation.
    let mix_bundle = compile_inlined_kernel(KS1_DEFLATE_SRC, "mix_crc");
    let CertifiedArtifact::X86Object(mix_c) = &mix_bundle.artifact else {
        panic!("expected X86Object for mix_crc");
    };
    let mix_ir = &mix_bundle.opt.optimized.func;
    let mix_w = emit_untrusted_witness(mix_ir, &mix_bundle.lowered, &mix_c.witness)
        .expect("emit mix_crc witness");
    let mix_res = verify_with_witness(mix_ir, &mix_c.elf_bytes, &mix_w, Z3_TIMEOUT_MS)
        .expect("verify mix_crc");
    assert_eq!(
        mix_res.verdict,
        TvVerdict::ProvenEquivalent,
        "mix_crc must prove ProvenEquivalent (never false Counterexample)"
    );
    let mut mix_killed = false;
    for pos in 0..mix_w.code_len {
        let orig = mix_c.code_bytes[pos];
        if (0x40..=0x4f).contains(&orig) {
            continue;
        }
        if let Ok(mutated) = patch_elf64_rel_text_byte(&mix_c.elf_bytes, pos, orig, orig ^ 0x01) {
            let r = verify_with_witness(mix_ir, &mutated, &mix_w, Z3_TIMEOUT_MS);
            if matches!(
                r,
                Ok(WitnessBisimReceipt {
                    verdict: TvVerdict::Counterexample(_),
                    ..
                })
            ) {
                mix_killed = true;
                break;
            }
        }
    }
    assert!(
        mix_killed,
        "mix_crc 1-byte .text mutation must return Counterexample"
    );

    const WITNESS_TV_MS: u64 = 1_250;
    // 3. chacha_stream_pass: must NOT return InvalidIr or false Counterexample.
    let cha_bundle = compile_inlined_kernel(KS1_CHACHA_SRC, "chacha_stream_pass");
    let CertifiedArtifact::X86Object(cha_c) = &cha_bundle.artifact else {
        panic!("expected X86Object for chacha_stream_pass");
    };
    let cha_ir = &cha_bundle.opt.optimized.func;
    let cha_res = emit_untrusted_witness(cha_ir, &cha_bundle.lowered, &cha_c.witness)
        .and_then(|w| verify_with_witness(cha_ir, &cha_c.elf_bytes, &w, WITNESS_TV_MS));
    eprintln!("L7 chacha_stream_pass witness_bisim={cha_res:?}");
    assert!(
        !matches!(cha_res, Err(zero::tv::TvError::InvalidIr(_))),
        "chacha_stream_pass must never return InvalidIr: {cha_res:?}"
    );
    assert!(
        !matches!(
            cha_res,
            Ok(WitnessBisimReceipt {
                verdict: TvVerdict::Counterexample(_),
                ..
            })
        ),
        "chacha_stream_pass must never return false Counterexample: {cha_res:?}"
    );
    match &cha_res {
        Ok(r) if r.verdict == TvVerdict::ProvenEquivalent => {}
        Ok(r) if matches!(r.verdict, TvVerdict::Unknown(_)) => {}
        Err(zero::tv::TvError::LoweringStructure(_) | zero::tv::TvError::UnsupportedIr(_)) => {}
        other => panic!("chacha_stream_pass unexpected witness_bisim result: {other:?}"),
    }

    // 2. deflate_crc_pass: must NOT return Z3Protocol or false Counterexample.
    let def_bundle = compile_inlined_kernel(KS1_DEFLATE_SRC, "deflate_crc_pass");
    let CertifiedArtifact::X86Object(def_c) = &def_bundle.artifact else {
        panic!("expected X86Object for deflate_crc_pass");
    };
    let def_ir = &def_bundle.opt.optimized.func;
    let def_res = emit_untrusted_witness(def_ir, &def_bundle.lowered, &def_c.witness)
        .and_then(|w| verify_with_witness(def_ir, &def_c.elf_bytes, &w, WITNESS_TV_MS));
    eprintln!("L7 deflate_crc_pass witness_bisim={def_res:?}");
    assert!(
        !matches!(def_res, Err(zero::tv::TvError::Z3Protocol(_))),
        "deflate_crc_pass must never return Z3Protocol: {def_res:?}"
    );
    assert!(
        !matches!(
            def_res,
            Ok(WitnessBisimReceipt {
                verdict: TvVerdict::Counterexample(_),
                ..
            })
        ),
        "deflate_crc_pass must never return false Counterexample: {def_res:?}"
    );
    match &def_res {
        Ok(r) if r.verdict == TvVerdict::ProvenEquivalent => {}
        Ok(r) if matches!(r.verdict, TvVerdict::Unknown(_)) => {}
        Err(zero::tv::TvError::LoweringStructure(_) | zero::tv::TvError::UnsupportedIr(_)) => {}
        other => panic!("deflate_crc_pass unexpected witness_bisim result: {other:?}"),
    }
}
