#![forbid(unsafe_code)]

//! Wave `v0.4.23` Lane 13C (`O_13C`) `main_tail.rs` Star-Topology Split Laws:
//! - Law 1 (Size, Star-Topology & ASCII Hygiene): `main_tail.rs` and every new
//!   sibling module under `src/tv/inductive_loop/` (`main_o0_o2.rs`, `o1_base.rs`)
//!   are strictly `< 28,000 B` (`> 12 KiB` headroom under `40,000 B`), `mod.rs`
//!   wires the siblings cleanly, both siblings are strictly acyclic (neither
//!   imports the other or `main_tail`), all `src/**/*.rs < 40,000 B`, and all
//!   split files are pure 7-bit ASCII.
//! - Law 2 (Live `MainAndTail` Inductive TV & 1-Byte Mutant Knockout): A packed
//!   `f32x8` `MainAndTail` loop passes `is_main_and_tail_plan` and
//!   `verify_theta_inductive_o1` with `TvVerdict::ProvenEquivalent`, and a 1-byte
//!   XOR mutation in the emitted `.text` bytes fails closed with
//!   `TvVerdict::Counterexample(m)` (`assert_ne!` against `ProvenEquivalent`).

#[path = "common/workspace.rs"]
mod workspace;

use std::fs;
use std::path::{Path, PathBuf};

use workspace::workspace_root;
use zero::asm::{SelectedClass, compile_x86_64_object, select_function, verify_elf64_object};
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive};
use zero::ir::ArchProfile;
use zero::opt::prove_and_optimize;
use zero::tv::TvVerdict;
use zero::tv::inductive_loop::step_x86::is_main_and_tail_plan;
use zero::tv::inductive_loop::{Z3Pool, verify_theta_inductive_o1};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

fn collect_rs_files(dir: &Path, out: &mut Vec<(PathBuf, u64)>) {
    for entry in fs::read_dir(dir).expect("read_dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let len = fs::metadata(&path).expect("metadata").len();
            out.push((path, len));
        }
    }
}

#[test]
fn law1_main_tail_split_under_28k_acyclic_and_all_src_under_40k() {
    let root = workspace_root();
    let split_rels = [
        "src/tv/inductive_loop/main_tail.rs",
        "src/tv/inductive_loop/main_o0_o2.rs",
        "src/tv/inductive_loop/o1_base.rs",
    ];
    for rel in split_rels {
        let path = root.join(rel);
        let bytes = fs::read(&path).expect("read split file");
        assert!(
            bytes.len() < 28_000,
            "{rel} is {} B >= 28,000 B cap",
            bytes.len()
        );
        let text = String::from_utf8(bytes).expect("utf8 split file");
        assert!(text.is_ascii(), "{rel} must be pure 7-bit ASCII");
    }

    let mod_text =
        fs::read_to_string(root.join("src/tv/inductive_loop/mod.rs")).expect("read mod.rs");
    assert!(mod_text.is_ascii(), "mod.rs must be pure 7-bit ASCII");
    assert!(mod_text.contains("pub mod main_o0_o2;"));
    assert!(mod_text.contains("pub mod main_tail;"));
    assert!(mod_text.contains("pub mod o1_base;"));

    let m02_text = fs::read_to_string(root.join("src/tv/inductive_loop/main_o0_o2.rs"))
        .expect("read main_o0_o2.rs");
    assert!(
        !m02_text.contains("main_tail") && !m02_text.contains("o1_base"),
        "main_o0_o2.rs must stay strictly acyclic"
    );

    let o1_text =
        fs::read_to_string(root.join("src/tv/inductive_loop/o1_base.rs")).expect("read o1_base.rs");
    assert!(
        !o1_text.contains("main_tail") && !o1_text.contains("main_o0_o2"),
        "o1_base.rs must stay strictly acyclic"
    );

    let mut all_src = Vec::new();
    collect_rs_files(&root.join("src"), &mut all_src);
    assert!(!all_src.is_empty());
    for (path, len) in &all_src {
        assert!(
            *len < 40_000,
            "src file {} is {len} B >= 40,000 B cap",
            path.display()
        );
    }
}

#[test]
fn law2_live_main_and_tail_tv_equiv_and_1byte_mutant_counterexample() {
    let packed_src = r#"
pub fn scale_bound_12(
    src: &[f32; 12],
    dst: &mut [f32; 12],
    scale: f32,
    min_v: f32,
    max_v: f32,
) {
    let mut i = 0usize;
    while i < 12usize {
        let mut v = src[i] * scale;
        if v < min_v {
            v = min_v;
        }
        if v > max_v {
            v = max_v;
        }
        dst[i] = v;
        i = i + 1usize;
    }
}
"#;
    let mut func = parse_rust_fn_permissive(packed_src).expect("parse packed f32");
    normalize_counted_loops(&mut func);
    func.validate().expect("validate packed f32");
    let opt = prove_and_optimize(&func, PROF).expect("prove_and_optimize");
    let opt_ir = &opt.optimized.func;
    let lf = select_function(
        opt_ir,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .expect("select_function");
    assert_eq!(lf.primary_class, SelectedClass::VecF32x8);
    assert!(lf.packed_info.is_some() && lf.has_theta);

    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify elf");
    let code_len = if obj.witness.layout.code_len > 0 {
        obj.witness.layout.code_len
    } else {
        obj.code_bytes.len()
    };
    assert!(
        is_main_and_tail_plan(&obj.code_bytes, code_len).expect("discover_x86_loops"),
        "expected MainAndTail plan for packed f32x8"
    );

    let pool = Z3Pool::new(None, 10_000).expect("z3 pool");
    let rep = verify_theta_inductive_o1(opt_ir, &obj.witness, &obj.code_bytes, &pool)
        .expect("verify_theta_inductive_o1(MainAndTail)");
    assert_eq!(rep.verdict, TvVerdict::ProvenEquivalent);

    let mut found_counterexample = false;
    'scan: for blk in obj.witness.blocks.iter().rev() {
        let start = blk.byte_offset;
        let end = (start + blk.byte_len).min(code_len);
        for pos in start..end {
            for mask in [0x01u8, 0x04u8] {
                let mut mutated = obj.code_bytes.clone();
                mutated[pos] ^= mask;
                assert_ne!(mutated, obj.code_bytes);
                pool.refresh_deadline();
                if let Ok(r) = verify_theta_inductive_o1(opt_ir, &obj.witness, &mutated, &pool)
                    && let TvVerdict::Counterexample(m) = r.verdict
                {
                    assert!(!m.is_empty(), "empty SAT counterexample model");
                    assert_ne!(rep.verdict, TvVerdict::Counterexample(m));
                    found_counterexample = true;
                    break 'scan;
                }
            }
        }
    }
    assert!(
        found_counterexample,
        "expected at least one 1-byte .text mutant to produce Counterexample"
    );
}
