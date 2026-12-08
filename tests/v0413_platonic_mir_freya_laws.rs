//! Platonic MIR-First Uniform Architecture & Honest External Offload Laws (v0.4.13 W13_A).

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::cli::offload_tier::audit_crate_offload;
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::fe::flat_abi::FlatStructEnv;
use zero::fe::{compile_crate_via_rustc_mir, compile_source_via_rustc_mir};
use zero::ir::{ArchProfile, ElemTy};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[test]
fn law1_honest_freya_core_native_elf_floor_and_safety() {
    let freya_core = Path::new("/tmp/zero_v043_receipts/freya/crates/freya-core");
    assert!(
        freya_core.exists(),
        "missing external workspace fixture at {}",
        freya_core.display()
    );
    let summary = audit_crate_offload(freya_core).expect("audit_crate_offload freya-core");
    assert!(
        summary.native_elf >= 25,
        "expected genuine native_elf >= 25 on freya-core, got {}",
        summary.native_elf
    );
    assert_eq!(
        summary.safety_errors, 0,
        "expected zero safety errors on freya-core"
    );
    let conserved =
        summary.native_elf + summary.audited_safe + summary.host_shell >= summary.fe_lowered_fns;
    assert!(conserved, "tier conservation check failed: {summary:?}");
}

#[test]
fn law2_mir_tuple_and_flat_struct_z3_tv_and_counterfactual_kills() {
    let mut env = FlatStructEnv::new();
    assert!(
        env.register_tuple_struct("Color".to_owned(), false, false, &[vec!["u32".to_owned()]],)
    );
    let schema = env.get("Color").expect("1-field tuple struct registered");
    assert!(schema.is_tuple);
    assert_eq!(schema.fields.len(), 1);
    assert_eq!(schema.fields[0].ty, ElemTy::U32);

    let src_good = r#"
pub struct Color(pub u32);
impl Color {
    pub fn a(self) -> u8 {
        ((self.0 >> 24) & 0xff) as u8
    }
    pub fn from_argb(a: u8, r: u8, g: u8, b: u8) -> Self {
        Self(((a as u32) << 24) | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32))
    }
    pub fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self::from_argb(255, r, g, b)
    }
}

pub struct Quad {
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub left: f32,
}
impl Quad {
    pub const fn new(top: f32, right: f32, bottom: f32, left: f32) -> Self {
        Self { top, right, bottom, left }
    }
    pub const fn new_all(w: f32) -> Self {
        Self::new(w, w, w, w)
    }
    pub const fn top_val(self) -> f32 {
        self.top
    }
}
"#;
    let m_good = compile_source_via_rustc_mir("w13a_tv_good", src_good)
        .expect("strict MIR compilation of 1-field and 4-field structs");
    let fn_a = m_good
        .functions
        .iter()
        .find(|f| f.name.ends_with("::a"))
        .expect("Color::a");
    let fn_from_rgb = m_good
        .functions
        .iter()
        .find(|f| f.name.ends_with("::from_rgb"))
        .expect("Color::from_rgb");
    assert_eq!(fn_from_rgb.return_tys, vec![ElemTy::U32]);

    let fn_new_all = m_good
        .functions
        .iter()
        .find(|f| f.name.ends_with("::new_all"))
        .expect("Quad::new_all");
    assert_eq!(fn_new_all.return_tys, vec![ElemTy::F32; 4]);

    let fn_top_val = m_good
        .functions
        .iter()
        .find(|f| f.name.ends_with("::top_val"))
        .expect("Quad::top_val");
    assert_eq!(fn_top_val.return_tys, vec![ElemTy::F32]);

    let bundle =
        compile_and_verify_function(fn_a, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify Color::a");
    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("expected X86Object artifact");
    };
    let tv_good = verify_emitted_kernel_bytes(fn_a, &obj.witness, &obj.code_bytes, None, 10_000)
        .expect("Z3 byte TV good");
    assert_eq!(tv_good.verdict, TvVerdict::ProvenEquivalent);

    // Counterfactual source mutation: >> 24 -> >> 16 must produce Counterexample(_).
    let src_mut = src_good.replace("(self.0 >> 24)", "(self.0 >> 16)");
    let m_mut = compile_source_via_rustc_mir("w13a_tv_mut", &src_mut)
        .expect("strict MIR compilation of mutated Color::a");
    let fn_a_mut = m_mut
        .functions
        .iter()
        .find(|f| f.name.ends_with("::a"))
        .expect("mutated Color::a");
    let tv_src_mut =
        verify_emitted_kernel_bytes(fn_a_mut, &obj.witness, &obj.code_bytes, None, 10_000)
            .expect("Z3 byte TV mutated source");
    assert_ne!(tv_src_mut.verdict, tv_good.verdict);
    assert!(
        matches!(tv_src_mut.verdict, TvVerdict::Counterexample(_)),
        "expected Counterexample on shifted source mutation, got {:?}",
        tv_src_mut.verdict
    );

    // Counterfactual 1-byte ELF .text mutation (shift immediate 24 -> 16) must produce Counterexample(_).
    let mut bytes_mut = obj.code_bytes.clone();
    let imm_pos = bytes_mut
        .iter()
        .position(|&b| b == 24)
        .expect("shift immediate 24 present in Color::a machine code");
    bytes_mut[imm_pos] = 16;
    let tv_elf_mut = verify_emitted_kernel_bytes(fn_a, &obj.witness, &bytes_mut, None, 10_000)
        .expect("Z3 byte TV mutated ELF");
    assert_ne!(tv_elf_mut.verdict, tv_good.verdict);
    assert!(
        matches!(tv_elf_mut.verdict, TvVerdict::Counterexample(_)),
        "expected Counterexample on 1-byte ELF mutation, got {:?}",
        tv_elf_mut.verdict
    );
}

#[test]
fn law3_toolchain_fallback_and_fail_closed_missing_deps() {
    let base = std::env::temp_dir().join(format!(
        "zero_w13a_law3_{}_{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));

    // 1) Toolchain 1.99.0 fallback inside freya workspace with standalone leaf crate.
    let freya_probe = Path::new("/tmp/zero_v043_receipts/freya/crates/tiny-notify");
    assert!(freya_probe.exists());
    let tiny_fns = compile_crate_via_rustc_mir(freya_probe)
        .expect("1.99.0 rust-toolchain.toml must fall back cleanly to host 1.91.0");
    assert!(
        !tiny_fns.is_empty(),
        "expected functions from workspace crate under 1.99.0 pin"
    );

    // 2) Fail-closed missing-dependency crate MUST return Err(offline_missing_dep:...).
    let miss = base.join("miss_dep");
    fs::create_dir_all(miss.join("src")).unwrap();
    fs::write(
        miss.join("Cargo.toml"),
        "[package]\nname = \"w13a_miss_dep\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nnonexistent_w13a_crate_xyz = \"0.9.9\"\n",
    )
    .unwrap();
    fs::write(miss.join("src/lib.rs"), "pub fn id(x: u64) -> u64 { x }\n").unwrap();
    let err = compile_crate_via_rustc_mir(&miss)
        .expect_err("compile_crate_via_rustc_mir must fail closed on missing deps");
    assert!(
        err.message.starts_with("offline_missing_dep:"),
        "expected offline_missing_dep error, got: {}",
        err.message
    );
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn law4_anti_sin_hygiene_and_file_size_caps() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut stack = vec![root.join("src")];
    let mut checked = 0usize;
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                checked += 1;
                let meta = fs::metadata(&p).unwrap();
                assert!(
                    meta.len() < 40_000,
                    "file {} exceeds 40,000 B cap ({} B)",
                    p.display(),
                    meta.len()
                );
                let text = fs::read_to_string(&p).unwrap();
                assert!(text.is_ascii(), "non-ASCII bytes found in {}", p.display());
                assert!(
                    !text.contains("freya"),
                    "hardcoded crate name found in {}",
                    p.display()
                );
            }
        }
    }
    assert!(checked > 20, "expected to scan src/**/*.rs, got {checked}");
    assert!(
        !root.join("src/fe/mir_bridge/standalone.rs").exists(),
        "flat standalone.rs must be split into standalone/{{mod,extract}}.rs"
    );
    for rel in [
        "src/fe/mir_bridge/standalone/mod.rs",
        "src/fe/mir_bridge/standalone/extract.rs",
    ] {
        let p = root.join(rel);
        let len = fs::metadata(&p).unwrap().len();
        assert!(len < 18_000, "{rel} exceeds 18,000 B cap ({len} B)");
    }
}
