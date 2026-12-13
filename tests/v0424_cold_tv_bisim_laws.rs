#![forbid(unsafe_code)]

//! Wave v0.4.24 Lane 4: Compositional Cold Z3 Witness-Bisimulation Laws (`+0` TCB).
//! - Law 1: All 7 Qdrant integer/byte kernels (`dot_similarity_bytes_i32`, `dot_similarity_bytes`,
//!   `euclid_similarity_bytes_i32`, `euclid_similarity_bytes`, `cosine_similarity_bytes`,
//!   `xor_popcnt_u64`, `xor_popcnt_u8`) prove `z3_witness_bisim_unsat` (`ProvenEquivalent`)
//!   with `total_z3_ms < 1000` each via both `verify_with_witness` and `verify_tv_bounded`.
//! - Law 2: Two-axis 1-byte ELF `.text` mutation negative knockouts (BOTH inside hot vector loop
//!   AND inside `hred_blk`/`tail_blk`) reject with `Counterexample` / `Err` (never `ProvenEquivalent`),
//!   and `verify_tv_bounded` fails closed without fallback masking.
//! - Law 3: `tv_seam::verify_tv_bounded_with` keeps `Unknown`/timeout strictly fail-closed.

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use zero::cli::CertifiedArtifact;
use zero::cli::cargo_wrap::epilogue::factor_post_epilogue;
use zero::cli::cargo_wrap::tv_seam::{
    WITNESS_TV_DOMAIN, verify_tv_bounded, verify_tv_bounded_with,
};
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::fe::parse_mir_module;
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra::apply_pre_ra_collapse;
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;
use zero::tv::bisim::ops::patch_elf64_rel_text_byte;
use zero::tv::witness_bisim::{WitnessBisimReceipt, emit_untrusted_witness, verify_with_witness};
use zero::tv::x86_decode::decode_x86_stream;
use zero::tv::{TvError, TvVerdict};

static TMP_ID: AtomicU64 = AtomicU64::new(0);
const WITNESS_BUDGET_MS: u64 = 1_000;
const Z3_TIMEOUT_MS: u64 = 5_000;

const QDRANT_INT_BYTE_KERNELS_SRC: &str = r#"
type ScoreType = f32;

pub fn dot_similarity_bytes_i32(v1: &[u8], v2: &[u8]) -> i32 {
    let mut dot_product = 0;
    for (a, b) in v1.iter().zip(v2) {
        dot_product += i32::from(*a) * i32::from(*b);
    }
    dot_product
}

pub fn dot_similarity_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot_product = 0;
    for (a, b) in v1.iter().zip(v2) {
        dot_product += i32::from(*a) * i32::from(*b);
    }
    dot_product as ScoreType
}

pub fn euclid_similarity_bytes_i32(v1: &[u8], v2: &[u8]) -> i32 {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let diff = i32::from(*a) - i32::from(*b);
            diff * diff
        })
        .sum::<i32>()
}

pub fn euclid_similarity_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let diff = i32::from(*a) - i32::from(*b);
            diff * diff
        })
        .sum::<i32>() as ScoreType
}

pub fn cosine_similarity_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot_product = 0;
    let mut norm1 = 0;
    let mut norm2 = 0;
    for (a, b) in v1.iter().zip(v2) {
        dot_product += i32::from(*a) * i32::from(*b);
        norm1 += i32::from(*a) * i32::from(*a);
        norm2 += i32::from(*b) * i32::from(*b);
    }
    if norm1 == 0 || norm2 == 0 {
        return 0.0;
    }
    dot_product as ScoreType / (norm1 as ScoreType * norm2 as ScoreType).sqrt()
}

pub fn xor_popcnt_u64(v1: &[u64], v2: &[u64]) -> usize {
    let mut result = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        result += (b1 ^ b2).count_ones() as usize;
    }
    result
}

pub fn xor_popcnt_u8(v1: &[u8], v2: &[u8]) -> usize {
    let mut result = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        result += (b1 ^ b2).count_ones() as usize;
    }
    result
}
"#;

const KERNEL_NAMES: [&str; 7] = [
    "dot_similarity_bytes_i32",
    "dot_similarity_bytes",
    "euclid_similarity_bytes_i32",
    "euclid_similarity_bytes",
    "cosine_similarity_bytes",
    "xor_popcnt_u64",
    "xor_popcnt_u8",
];

fn emit_mir_overflow_off(tag: &str, src: &str) -> String {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let rs_path = dir.join(format!("zero_v0424_{tag}_{}_{id}.rs", std::process::id()));
    let mir_path = dir.join(format!("zero_v0424_{tag}_{}_{id}.mir", std::process::id()));
    fs::write(&rs_path, src).expect("write temp rust source");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            "qdrant_v0424",
            "--edition",
            "2024",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-A",
            "warnings",
        ])
        .arg("-o")
        .arg(&mir_path)
        .arg(&rs_path)
        .output()
        .expect("spawn rustc");
    assert!(
        out.status.success(),
        "rustc --emit=mir failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mir = fs::read_to_string(&mir_path).expect("read MIR");
    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&mir_path);
    mir
}

fn compile_qdrant_kernels() -> Vec<zero::cli::CertifiedFunctionBundle> {
    let mir = emit_mir_overflow_off("qdrant_7", QDRANT_INT_BYTE_KERNELS_SRC);
    let m = parse_mir_module(&mir).expect("parse MIR Qdrant kernels");
    KERNEL_NAMES
        .iter()
        .map(|name| {
            let mut func = m
                .functions
                .iter()
                .find(|f| f.name == *name)
                .unwrap_or_else(|| panic!("missing function {name}"))
                .clone();
            apply_pre_ra_collapse(&mut func, None, None);
            collapse_pure_gammas_and_hoist_bounds(&mut func);
            func = elaborate_function_with_config(&func, ElabConfig::default())
                .unwrap_or_else(|e| panic!("aegraph({name}) failed: {e}"))
                .func;
            apply_pre_ra_collapse(&mut func, None, None);
            let factored = factor_post_epilogue(&func);
            let work_fn = factored.as_ref().map_or(&func, |f| &f.f_int);
            let (bundle, _elf, _assess) = compile_and_classify_native_elf(work_fn)
                .unwrap_or_else(|e| panic!("compile_and_classify_native_elf({name}) failed: {e}"));
            bundle
        })
        .collect()
}

fn find_hot_loop_and_tail_ranges(
    code_bytes: &[u8],
    code_len: usize,
) -> ((usize, usize), (usize, usize)) {
    let insns = decode_x86_stream(&code_bytes[..code_len]).expect("decode emitted code");
    let mut first_back_loop: Option<(usize, usize)> = None;
    for insn in &insns {
        let s = insn.offset;
        let e = s + insn.len;
        let b0 = code_bytes[s];
        let target_opt = if (0x70..=0x7f).contains(&b0) && insn.len == 2 {
            let rel = code_bytes[s + 1] as i8 as isize;
            Some((e as isize + rel) as usize)
        } else if b0 == 0x0f && insn.len == 6 && (0x80..=0x8f).contains(&code_bytes[s + 1]) {
            let rel =
                i32::from_le_bytes(code_bytes[s + 2..s + 6].try_into().expect("rel32")) as isize;
            Some((e as isize + rel) as usize)
        } else {
            None
        };
        if let Some(target) = target_opt
            && target <= s
        {
            first_back_loop = Some((target, e));
            break;
        }
    }
    let hot = first_back_loop.expect("kernel must contain hot vector loop");
    assert!(
        hot.1 < code_len,
        "kernel must have hred/tail block after hot loop"
    );
    (hot, (hot.1, code_len))
}

fn assert_range_has_1byte_knockout(
    name: &str,
    axis: &str,
    bundle: &zero::cli::CertifiedFunctionBundle,
    range: (usize, usize),
) {
    let CertifiedArtifact::X86Object(c) = &bundle.artifact else {
        panic!("{name}: expected X86Object");
    };
    let ir = &bundle.opt.optimized.func;
    let witness = emit_untrusted_witness(ir, &bundle.lowered, &c.witness)
        .unwrap_or_else(|e| panic!("{name}: emit_untrusted_witness failed: {e}"));

    let mut rejected = false;
    let mut killed_ce = false;
    for pos in range.0..range.1 {
        let orig = c.code_bytes[pos];
        for delta in [0x01u8, 0x08, 0x10] {
            let Ok(mutated_elf) = patch_elf64_rel_text_byte(&c.elf_bytes, pos, orig, orig ^ delta)
            else {
                continue;
            };
            let res = verify_with_witness(ir, &mutated_elf, &witness, Z3_TIMEOUT_MS);
            assert_ne!(
                res.as_ref().map(|r| &r.verdict).ok(),
                Some(&TvVerdict::ProvenEquivalent),
                "{name} ({axis}) 1-byte mutation at +{pos} (0x{orig:02x} -> 0x{:02x}) returned ProvenEquivalent!",
                orig ^ delta
            );
            rejected = true;
            if matches!(
                res,
                Ok(WitnessBisimReceipt {
                    verdict: TvVerdict::Counterexample(_),
                    ..
                }) | Err(_)
            ) {
                killed_ce = true;
                break;
            }
        }
        if killed_ce {
            break;
        }
    }
    assert!(
        rejected && killed_ce,
        "{name} ({axis}) range {range:?} did not trigger Counterexample/Err knockout"
    );
}

#[test]
fn law1_all_7_qdrant_kernels_prove_witness_bisim_under_1000ms() {
    let mut bundles = compile_qdrant_kernels();
    let mut failures = Vec::new();
    for bundle in &mut bundles {
        let name = bundle.opt.optimized.func.name.clone();
        let CertifiedArtifact::X86Object(c) = &bundle.artifact else {
            panic!("{name}: expected X86Object");
        };
        let witness =
            emit_untrusted_witness(&bundle.opt.optimized.func, &bundle.lowered, &c.witness)
                .unwrap_or_else(|e| panic!("{name}: emit_untrusted_witness failed: {e}"));

        let t0 = Instant::now();
        let receipt = verify_with_witness(
            &bundle.opt.optimized.func,
            &c.elf_bytes,
            &witness,
            Z3_TIMEOUT_MS,
        )
        .unwrap_or_else(|e| panic!("{name}: verify_with_witness failed: {e}"));
        let wall_ms = t0.elapsed().as_millis();
        eprintln!(
            "law1 {name}: verdict={:?} total_z3_ms={} max_step_ms={} wall_ms={wall_ms} steps={}",
            receipt.verdict, receipt.total_z3_ms, receipt.max_step_ms, receipt.verified_steps
        );
        if receipt.verdict != TvVerdict::ProvenEquivalent {
            failures.push(format!(
                "{name}: expected ProvenEquivalent, got {:?}",
                receipt.verdict
            ));
            continue;
        }
        if receipt.total_z3_ms >= WITNESS_BUDGET_MS {
            failures.push(format!(
                "{name}: total_z3_ms {} >= {WITNESS_BUDGET_MS}ms",
                receipt.total_z3_ms
            ));
        }

        let seam_ms = verify_tv_bounded(bundle)
            .unwrap_or_else(|e| panic!("{name}: verify_tv_bounded failed: {e}"))
            .unwrap_or_else(|| panic!("{name}: verify_tv_bounded fell back instead of witness TV"));
        assert_eq!(
            bundle.proof.trust_boundary.byte_tv_domain, WITNESS_TV_DOMAIN,
            "{name}: expected {WITNESS_TV_DOMAIN}"
        );
        if seam_ms >= WITNESS_BUDGET_MS {
            failures.push(format!(
                "{name}: verify_tv_bounded z3_ms {seam_ms} >= {WITNESS_BUDGET_MS}ms"
            ));
        }
    }
    assert!(failures.is_empty(), "law1 failures: {failures:#?}");
}

#[test]
fn law2_two_axis_1byte_mutations_hot_loop_and_hred_tail_fail_closed() {
    let bundles = compile_qdrant_kernels();
    for bundle in &bundles {
        let name = &bundle.opt.optimized.func.name;
        let CertifiedArtifact::X86Object(c) = &bundle.artifact else {
            panic!("{name}: expected X86Object");
        };
        let witness =
            emit_untrusted_witness(&bundle.opt.optimized.func, &bundle.lowered, &c.witness)
                .unwrap_or_else(|e| panic!("{name}: emit_untrusted_witness failed: {e}"));
        let (hot_range, tail_range) =
            find_hot_loop_and_tail_ranges(&c.code_bytes, witness.code_len);
        assert_range_has_1byte_knockout(name, "hot_vector_loop", bundle, hot_range);
        assert_range_has_1byte_knockout(name, "hred_or_tail_blk", bundle, tail_range);
    }

    // Verify tv_seam rejects a Counterexample without calling fallback_bytes.
    let mut b0 = bundles[0].clone();
    let CertifiedArtifact::X86Object(ref mut c0) = b0.artifact else {
        panic!("expected X86Object");
    };
    let witness0 = emit_untrusted_witness(&b0.opt.optimized.func, &b0.lowered, &c0.witness)
        .expect("emit witness");
    let (hot_range, _) = find_hot_loop_and_tail_ranges(&c0.code_bytes, witness0.code_len);
    let mut ce_patch = None;
    'find_ce: for pos in hot_range.0..hot_range.1 {
        let orig = c0.code_bytes[pos];
        for delta in [0x01u8, 0x08, 0x10] {
            let Ok(mutated_elf) = patch_elf64_rel_text_byte(&c0.elf_bytes, pos, orig, orig ^ delta)
            else {
                continue;
            };
            if matches!(
                verify_with_witness(
                    &b0.opt.optimized.func,
                    &mutated_elf,
                    &witness0,
                    Z3_TIMEOUT_MS
                ),
                Ok(WitnessBisimReceipt {
                    verdict: TvVerdict::Counterexample(_),
                    ..
                })
            ) {
                ce_patch = Some((pos, orig, orig ^ delta, mutated_elf));
                break 'find_ce;
            }
        }
    }
    let (pos, _orig, new_b, mutated_elf) =
        ce_patch.expect("hot_range must have a 1-byte Counterexample mutation");
    c0.elf_bytes = mutated_elf;
    c0.code_bytes[pos] = new_b;
    let mut fallback_called = false;
    let res = verify_tv_bounded_with(
        &mut b0,
        |bun| {
            let CertifiedArtifact::X86Object(c) = &bun.artifact else {
                unreachable!()
            };
            Ok(verify_with_witness(
                &bun.opt.optimized.func,
                &c.elf_bytes,
                &witness0,
                Z3_TIMEOUT_MS,
            ))
        },
        |_| {
            fallback_called = true;
            Ok(())
        },
    );
    assert!(
        res.is_err(),
        "verify_tv_bounded must fail closed on mutated ELF"
    );
    assert!(
        !fallback_called,
        "fallback_bytes must never be called when witness TV rejects"
    );
}

#[test]
fn law3_tv_seam_unknown_timeout_stays_fail_closed() {
    let mut bundles = compile_qdrant_kernels();
    let b0 = &mut bundles[0];
    let res_unknown = verify_tv_bounded_with(
        b0,
        |_| {
            Ok(Ok(WitnessBisimReceipt {
                verified_steps: 1,
                total_z3_ms: 2500,
                max_step_ms: 2500,
                verdict: TvVerdict::Unknown("timeout".to_owned()),
            }))
        },
        |_| Err("bounded byte TV timeout".to_owned()),
    );
    assert!(
        res_unknown.is_err(),
        "Unknown + failing fallback must fail closed"
    );

    let res_err = verify_tv_bounded_with(
        b0,
        |_| Ok(Err(TvError::Z3Protocol("z3 timeout".to_owned()))),
        |_| Ok(()),
    );
    assert!(
        res_err.is_err(),
        "TvError::Solver must fail closed immediately without calling fallback"
    );
}
