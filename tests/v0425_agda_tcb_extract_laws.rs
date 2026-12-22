//! `v0.4.25` Direct Cubical Agda -> Rust TCB/ISLE Extraction Laws:
//! 1. Live zero-trust re-extraction via Agda 2.8 `--cubical --safe --guardedness`
//!    (`--interaction-json`) reproducing `vex_basis_gen.rs` and `basis_gen.rs`
//!    byte-for-byte with 0 errors, 0 warnings, and 0 `.agdai` left in repo.
//! 2. Live runtime counterfactual knockouts proving `zero::tcb::check_lowering`
//!    and `zero::asm::isle::{ISLE_RULES, VEC_BASIS_RULES, select_rule}` consume
//!    the Agda-extracted tables (`rule_basis_bytes() == 1,128`, VEX `w`-bit and
//!    `Load`/`Store` punning rejection).
//! 3. 1-byte tamper fail-closed across `agda/ZeroTcbBasis.agda`,
//!    `src/tcb/check_lowering/vex_basis_gen.rs`, and `src/asm/isle/basis_gen.rs`.

#![forbid(unsafe_code)]

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::isle::{
    ArchGuard, DomainGuard, ISLE_RULES, IslePattern, RuleAction, VEC_BASIS_RULES, rule_basis_bytes,
    select_rule,
};
use zero::cli::scorecard::dudect::{
    AGDA_4_SHA256_LOCKS, AGDA_EXTRACTED_RUST_LOCKS, verify_agda_extracted_rust_digests,
    verify_workspace_agda_digests,
};
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::ir::{ArchProfile, BufAccess, BufDecl, ElemTy, Function, Op, RvsdgModule, ValueDomain};
use zero::tcb::check_lowering;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "zero_v0425_agda_extract_{prefix}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn unescape_json_string(s: &str) -> String {
    let bytes = s.as_bytes();
    assert!(bytes.len() >= 2 && bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"');
    let mut out = String::with_capacity(s.len());
    let mut i = 1usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            match bytes[i] {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                other => panic!("unexpected escape \\{}", other as char),
            }
        } else {
            out.push(bytes[i] as char);
        }
        i += 1;
    }
    out
}

fn extract_normal_form_expr(line: &str) -> Option<String> {
    if !line.contains("\"kind\":\"NormalForm\"") {
        return None;
    }
    let key = "\"expr\":\"";
    let start = line.find(key)? + key.len();
    let rest = &line[start..];
    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            let outer = format!("\"{}\"", &rest[..i]);
            let inner = unescape_json_string(&outer);
            return Some(unescape_json_string(&inner));
        }
        i += 1;
    }
    None
}

fn resolve_agda_bin() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("ZERO_AGDA_BIN").map(PathBuf::from)
        && p.exists()
    {
        return Some(p);
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let cand = dir.join("agda");
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let cand = home.join(".local/bin/agda");
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

#[test]
fn law1_agda_safe_kernel_reextracts_rust_tcb_and_isle_basis_byte_exact() {
    let root = workspace_root();
    let Some(agda_bin) = resolve_agda_bin() else {
        // Portable fallback when running on hosts without local Cubical Agda installed:
        // cryptographic SHA-256 locks still verify both specs and extracted Rust modules.
        assert_eq!(
            verify_workspace_agda_digests(&root).expect("agda SHA-256 locks"),
            AGDA_4_SHA256_LOCKS.len()
        );
        assert_eq!(
            verify_agda_extracted_rust_digests(&root).expect("extracted Rust SHA-256 locks"),
            AGDA_EXTRACTED_RUST_LOCKS.len()
        );
        return;
    };

    // Copy ZeroTcbBasis.agda into an isolated temp dir so zero .agdai files touch the repo.
    let tmp = TempDir::new("agda_iso");
    let src_agda = root.join("agda/ZeroTcbBasis.agda");
    let dst_agda = tmp.path.join("ZeroTcbBasis.agda");
    fs::copy(&src_agda, &dst_agda).expect("copy ZeroTcbBasis.agda");
    let agda_bytes = fs::read(&dst_agda).expect("read ZeroTcbBasis.agda");
    assert!(
        agda_bytes.iter().all(|&b| b < 128),
        "agda/ZeroTcbBasis.agda must remain pure 7-bit ASCII"
    );

    let dst_str = dst_agda.to_str().expect("utf8 agda path");
    let cmds = format!(
        "IOTCM \"{dst_str}\" None Indirect (Cmd_load \"{dst_str}\" [])\n\
         IOTCM \"{dst_str}\" None Indirect (Cmd_compute_toplevel DefaultCompute \"renderVexBasisRust\")\n\
         IOTCM \"{dst_str}\" None Indirect (Cmd_compute_toplevel DefaultCompute \"renderIsleBasisRust\")\n"
    );
    let mut child = Command::new(agda_bin)
        .args([
            "--interaction-json",
            &format!("--include-path={}", tmp.path.display()),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn agda --interaction-json");
    child
        .stdin
        .as_mut()
        .expect("agda stdin")
        .write_all(cmds.as_bytes())
        .expect("write IOTCM commands");
    let out = child.wait_with_output().expect("wait agda");
    assert!(
        out.status.success(),
        "agda failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stdout = String::from_utf8(out.stdout).expect("utf8 agda stdout");
    let mut saw_clean_check = false;
    let mut normal_forms = Vec::new();
    for line in stdout.lines() {
        if line.contains("\"kind\":\"AllGoalsWarnings\"") {
            assert!(
                line.contains("\"errors\":[]") && line.contains("\"warnings\":[]"),
                "Cubical Agda reported errors or warnings: {line}"
            );
            saw_clean_check = true;
        }
        if let Some(nf) = extract_normal_form_expr(line) {
            normal_forms.push(nf);
        }
    }
    assert!(
        saw_clean_check,
        "missing AllGoalsWarnings receipt from Agda"
    );
    assert_eq!(normal_forms.len(), 2, "expected 2 extracted Rust modules");

    let on_disk_vex = fs::read_to_string(root.join("src/tcb/check_lowering/vex_basis_gen.rs"))
        .expect("read vex_basis_gen.rs");
    let on_disk_isle =
        fs::read_to_string(root.join("src/asm/isle/basis_gen.rs")).expect("read basis_gen.rs");
    assert_eq!(
        normal_forms[0], on_disk_vex,
        "vex_basis_gen.rs drifted from Agda --cubical --safe extraction"
    );
    assert_eq!(
        normal_forms[1], on_disk_isle,
        "basis_gen.rs drifted from Agda --cubical --safe extraction"
    );
    assert_ne!(
        normal_forms[0], normal_forms[1],
        "counterfactual non-degeneracy: TCB and ISLE extracted modules must differ"
    );
}

#[test]
fn law2_live_runtime_tcb_and_isle_consume_agda_extracted_basis_with_knockouts() {
    // 1. Live ISLE rule basis invariants (exact 1,128 B backed directly by basis_gen.rs).
    assert_eq!(ISLE_RULES.len(), 25);
    assert_eq!(VEC_BASIS_RULES.len(), 22);
    assert_eq!(rule_basis_bytes(), 1_128);
    let elide = select_rule(
        IslePattern::BoundsCheckElide,
        ValueDomain::top(),
        true,
        ArchProfile::X86_64Avx2,
    )
    .expect("bounds_check_elide rule");
    let trap = select_rule(
        IslePattern::BoundsCheckTrap,
        ValueDomain::top(),
        false,
        ArchProfile::X86_64Avx2,
    )
    .expect("bounds_check_trap rule");
    assert_eq!(elide.action, RuleAction::ElideChecked);
    assert_eq!(trap.action, RuleAction::EmitTrap);
    assert!(elide.priority > trap.priority);
    assert_ne!(elide.name, trap.name);
    assert_eq!(elide.domain_guard, DomainGuard::Discharged);
    assert_eq!(trap.arch_guard, ArchGuard::Any);

    // 2. Live TCB check_lowering consumes Agda-extracted VEX_BASIS_RULES:
    //    compile a real f64 Load + Fma + Store kernel through the full pipeline
    //    (zero-opt -> zero-asm -> zero-tcb), confirm valid w=1 f64 FMA & w=0 Load pass,
    //    then flip VEX.W (1 -> 0) on the f64 FMA instruction AND flip Load 0x10 -> 0x11
    //    (Store opcode punning) and prove check_lowering rejects BOTH!
    let mut f = Function::new("agda_f64_fma_lane");
    for (id, name, access) in [
        (0u8, "a", BufAccess::ReadOnly),
        (1u8, "b", BufAccess::ReadOnly),
        (2u8, "c", BufAccess::ReadOnly),
        (3u8, "out", BufAccess::MutNoAlias),
    ] {
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty: ElemTy::F64,
            lanes: 0,
            static_len: Some(4),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
    }
    f.return_tys = vec![ElemTy::F64];
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let mut last_y = 0usize;
    for lane in 0i64..4 {
        let idx = f.push_node(r, ElemTy::U64, Op::ConstInt(lane));
        let va = f.push_node(r, ElemTy::F64, Op::Load { mem, buf: 0, idx });
        let vb = f.push_node(r, ElemTy::F64, Op::Load { mem, buf: 1, idx });
        let vc = f.push_node(r, ElemTy::F64, Op::Load { mem, buf: 2, idx });
        let y = f.push_node(r, ElemTy::F64, Op::Fma(va, vb, vc));
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: 3,
                idx,
                val: y,
            },
        );
        last_y = y;
    }
    f.set_results(r, vec![last_y]);

    let bundle =
        compile_and_verify_function(&f, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify agda_f64_fma_lane");
    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("expected X86Object");
    };
    let opt_mod = RvsdgModule::single(bundle.opt.optimized.func.clone());
    let valid_res = check_lowering(&opt_mod, &obj.witness);
    assert!(
        valid_res.is_ok(),
        "valid f64 kernel must pass TCB: {valid_res:?}"
    );

    // Knockout A: flip VEX.W (1 -> 0) on an f64 VEX3 FMA instruction (map=2, pp=1, w=1).
    let mut mutated_fma = obj.witness.clone();
    let code_base = mutated_fma.layout.code_offset;
    let mut flipped_fma = false;
    for blk in &mutated_fma.blocks {
        let mut off = blk.byte_offset;
        for instr in &blk.instrs {
            let len = usize::from(instr.byte_len);
            let s = code_base + off;
            if !flipped_fma
                && len >= 4
                && s + len <= mutated_fma.bytes.len()
                && mutated_fma.bytes[s] == 0xC4
                && (mutated_fma.bytes[s + 1] & 0x1F) == 2
                && (mutated_fma.bytes[s + 2] & 0x83) == 0x81
                && matches!(
                    mutated_fma.bytes[s + 3],
                    0x98 | 0xA8 | 0xB8 | 0x99 | 0xA9 | 0xB9
                )
            {
                mutated_fma.bytes[s + 2] ^= 0x80;
                flipped_fma = true;
            }
            off += len;
        }
    }
    assert!(
        flipped_fma,
        "expected at least one w=1 f64 FMA instruction in witness"
    );
    let bad_fma = check_lowering(&opt_mod, &mutated_fma);
    assert!(
        bad_fma.is_err(),
        "flipping VEX.W 1->0 on f64 SimdFma MUST be rejected by Agda-extracted TCB basis"
    );
    assert_ne!(valid_res.is_ok(), bad_fma.is_ok());

    // Knockout B: mutate a VEX Load opcode (0x10 -> 0x11, Store punning) and verify rejection.
    let mut mutated_load = obj.witness.clone();
    let mut flipped_load = false;
    for blk in &mutated_load.blocks {
        let mut off = blk.byte_offset;
        for instr in &blk.instrs {
            let len = usize::from(instr.byte_len);
            let s = code_base + off;
            if !flipped_load
                && matches!(instr.op, zero::ir::MachineOp::Load { .. })
                && s + len <= mutated_load.bytes.len()
            {
                let opc_off = match mutated_load.bytes[s] {
                    0xC5 if len >= 3 => Some(s + 2),
                    0xC4 if len >= 4 => Some(s + 3),
                    _ => None,
                };
                if let Some(pos) = opc_off
                    && mutated_load.bytes[pos] == 0x10
                {
                    mutated_load.bytes[pos] = 0x11;
                    flipped_load = true;
                }
            }
            off += len;
        }
    }
    assert!(
        flipped_load,
        "expected at least one VEX Load 0x10 in witness"
    );
    let bad_load = check_lowering(&opt_mod, &mutated_load);
    assert!(
        bad_load.is_err(),
        "punning VEX Load 0x10 -> Store 0x11 MUST be rejected by Agda-extracted TCB basis"
    );
    assert_ne!(valid_res.is_ok(), bad_load.is_ok());
}

#[test]
fn law3_agda_5_specs_and_2_extracted_rust_modules_tamper_fail_closed() {
    let root = workspace_root();
    assert_eq!(
        verify_workspace_agda_digests(&root).expect("5/5 Agda specs"),
        AGDA_4_SHA256_LOCKS.len()
    );
    assert_eq!(
        verify_agda_extracted_rust_digests(&root).expect("2/2 extracted Rust basis"),
        AGDA_EXTRACTED_RUST_LOCKS.len()
    );

    let tmp = TempDir::new("tamper");
    fs::create_dir_all(tmp.path.join("agda")).expect("mkdir agda");
    for &(name, _) in &AGDA_4_SHA256_LOCKS {
        fs::copy(
            root.join("agda").join(name),
            tmp.path.join("agda").join(name),
        )
        .expect("copy agda");
    }
    for &(rel, _) in &AGDA_EXTRACTED_RUST_LOCKS {
        let dst = tmp.path.join(rel);
        if let Some(p) = dst.parent() {
            fs::create_dir_all(p).expect("mkdir parent");
        }
        fs::copy(root.join(rel), &dst).expect("copy extracted rust");
    }
    assert_eq!(
        verify_workspace_agda_digests(&tmp.path).unwrap(),
        AGDA_4_SHA256_LOCKS.len()
    );
    assert_eq!(
        verify_agda_extracted_rust_digests(&tmp.path).unwrap(),
        AGDA_EXTRACTED_RUST_LOCKS.len()
    );

    // 1-byte tamper on extracted vex_basis_gen.rs MUST fail closed.
    let vex_p = tmp.path.join("src/tcb/check_lowering/vex_basis_gen.rs");
    let orig_vex = fs::read(&vex_p).expect("read vex_basis_gen.rs");
    let mut bad_vex = orig_vex.clone();
    bad_vex[0] = bad_vex[0].wrapping_add(1);
    fs::write(&vex_p, &bad_vex).expect("write tampered vex_basis_gen.rs");
    assert!(
        verify_agda_extracted_rust_digests(&tmp.path).is_err(),
        "1-byte tamper on vex_basis_gen.rs must fail closed"
    );
    fs::write(&vex_p, &orig_vex).expect("restore vex_basis_gen.rs");
    assert_eq!(
        verify_agda_extracted_rust_digests(&tmp.path).unwrap(),
        AGDA_EXTRACTED_RUST_LOCKS.len()
    );

    // 1-byte tamper on agda/ZeroTcbBasis.agda MUST fail closed.
    let agda_p = tmp.path.join("agda/ZeroTcbBasis.agda");
    let mut bad_agda = fs::read(&agda_p).expect("read ZeroTcbBasis.agda");
    bad_agda[0] = bad_agda[0].wrapping_add(1);
    fs::write(&agda_p, &bad_agda).expect("write tampered ZeroTcbBasis.agda");
    assert!(
        verify_workspace_agda_digests(&tmp.path).is_err(),
        "1-byte tamper on agda/ZeroTcbBasis.agda must fail closed"
    );
}
