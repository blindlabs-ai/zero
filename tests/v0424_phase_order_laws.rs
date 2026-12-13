//! `v0.4.24` Phase-Order Invariant Laws:
//! 1. Sin #3: Weak-commutative phase ordering (`[T_preRA, T_vec_sel] == 0`) with zero `is_gemm_shape` hack.
//! 2. Sin #2: Agda-TCB cryptographic SHA-256 lock (`4/4`) + 1-byte tamper negative knockout.
//! 3. Sin #1: Honest cold (`ZERO_TV_CACHE=0`) vs warm (`ZERO_TV_CACHE_DIR`) ruler verification.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::isle::selects_structured_vec_or_gemm;
use zero::cli::archive::{
    EmitArchiveConfig, WholeModuleArchiveConfig, emit_whole_module_archive,
    emit_whole_module_archive_from_ir,
};
use zero::cli::scorecard::dudect::{
    AGDA_4_SHA256_LOCKS, LEAN_6_SHA256_LOCKS, verify_workspace_agda_digests,
    verify_workspace_lean_digests,
};
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, RvsdgModule,
    ValueDomain,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "zero_v0424_sin_{prefix}_{}_{seq}",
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

fn count_vex_insns(obj: &zero::asm::CompiledX86) -> usize {
    let mut off = 0usize;
    let mut vex = 0usize;
    for blk in &obj.witness.blocks {
        for instr in &blk.instrs {
            let len = usize::from(instr.byte_len);
            if len > 0 && off < obj.code_bytes.len() && matches!(obj.code_bytes[off], 0xC4 | 0xC5) {
                vex += 1;
            }
            off += len;
        }
    }
    vex
}

fn build_post_aegraph_sgemm_48x4096x1536_ir() -> Function {
    let mut f = Function::new("score_f32_batch_48x4096x1536");
    for (id, name, access, len) in [
        (0u8, "q", BufAccess::ReadOnly, 73_728usize),
        (1u8, "db_t", BufAccess::ReadOnly, 6_291_456usize),
        (2u8, "out", BufAccess::MutNoAlias, 196_608usize),
    ] {
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty: ElemTy::F32,
            lanes: 0,
            static_len: Some(len),
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
    }
    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));
    let c10_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(10));
    let c9_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(9));
    let c12_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(12));
    let c48_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(48));
    let c4096_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(4096));
    let c1536_u64 = f.push_node(r, ElemTy::U64, Op::ConstInt(1536));
    let c0_f32 = f.push_node(r, ElemTy::F32, Op::ConstF32(0.0f32.to_bits()));

    let i_b = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let ib_m = f.add_region_arg(i_b, ElemTy::MemToken, None);
    let ib_i = f.add_region_arg(i_b, ElemTy::U64, Some(ValueDomain::range(0, 48)));

    let j_b = f.new_region(i_b, RegionKind::ThetaBody { theta_node: 0 });
    let jb_m = f.add_region_arg(j_b, ElemTy::MemToken, None);
    let jb_j = f.add_region_arg(j_b, ElemTy::U64, Some(ValueDomain::range(0, 4096)));

    let k_b = f.new_region(j_b, RegionKind::ThetaBody { theta_node: 0 });
    let kb_m = f.add_region_arg(k_b, ElemTy::MemToken, None);
    let kb_k = f.add_region_arg(k_b, ElemTy::U64, Some(ValueDomain::range(0, 1536)));
    let kb_acc = f.add_region_arg(k_b, ElemTy::F32, None);

    // Explicit post-aegraph_elab linear shift form: 1536 = (i << 10) + (i << 9), 4096 = (k << 12).
    let i_sh10 = f.push_node(k_b, ElemTy::U64, Op::Shl(ib_i, c10_u64));
    let i_sh9 = f.push_node(k_b, ElemTy::U64, Op::Shl(ib_i, c9_u64));
    let i_mul_1536 = f.push_node(k_b, ElemTy::U64, Op::Add(i_sh10, i_sh9));
    let a_idx = f.push_node(k_b, ElemTy::U64, Op::Add(i_mul_1536, kb_k));
    let a_val = f.push_node(
        k_b,
        ElemTy::F32,
        Op::Load {
            mem: kb_m,
            buf: 0,
            idx: a_idx,
        },
    );

    let k_mul_4096 = f.push_node(k_b, ElemTy::U64, Op::Shl(kb_k, c12_u64));
    let b_idx = f.push_node(k_b, ElemTy::U64, Op::Add(k_mul_4096, jb_j));
    let b_val = f.push_node(
        k_b,
        ElemTy::F32,
        Op::Load {
            mem: kb_m,
            buf: 1,
            idx: b_idx,
        },
    );

    let fma = f.push_node(k_b, ElemTy::F32, Op::Fma(a_val, b_val, kb_acc));
    let k_next = f.push_node(k_b, ElemTy::U64, Op::Add(kb_k, c1_u64));
    let k_cond = f.push_node(k_b, ElemTy::Bool, Op::Cmp(CmpKind::Ult, k_next, c1536_u64));
    f.set_results(k_b, vec![k_cond, kb_m, k_next, fma]);
    let k_theta = f.push_node(
        j_b,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![jb_m, c0_u64, c0_f32],
            body: k_b,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64, ElemTy::F32],
        },
    );
    let km_out = f.push_node(
        j_b,
        ElemTy::MemToken,
        Op::Project {
            owner: k_theta,
            index: 0,
        },
    );
    let acc_out = f.push_node(
        j_b,
        ElemTy::F32,
        Op::Project {
            owner: k_theta,
            index: 2,
        },
    );
    let i_mul_4096 = f.push_node(j_b, ElemTy::U64, Op::Shl(ib_i, c12_u64));
    let c_idx = f.push_node(j_b, ElemTy::U64, Op::Add(i_mul_4096, jb_j));
    let st = f.push_node(
        j_b,
        ElemTy::MemToken,
        Op::Store {
            mem: km_out,
            buf: 2,
            idx: c_idx,
            val: acc_out,
        },
    );
    let j_next = f.push_node(j_b, ElemTy::U64, Op::Add(jb_j, c1_u64));
    let j_cond = f.push_node(j_b, ElemTy::Bool, Op::Cmp(CmpKind::Ult, j_next, c4096_u64));
    f.set_results(j_b, vec![j_cond, st, j_next]);
    let j_theta = f.push_node(
        i_b,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![ib_m, c0_u64],
            body: j_b,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64],
        },
    );
    let jm_out = f.push_node(
        i_b,
        ElemTy::MemToken,
        Op::Project {
            owner: j_theta,
            index: 0,
        },
    );
    let i_next = f.push_node(i_b, ElemTy::U64, Op::Add(ib_i, c1_u64));
    let i_cond = f.push_node(i_b, ElemTy::Bool, Op::Cmp(CmpKind::Ult, i_next, c48_u64));
    f.set_results(i_b, vec![i_cond, jm_out, i_next]);
    let _i_theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0_u64],
            body: i_b,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64],
        },
    );
    f.set_results(r, Vec::new());
    f.validate().expect("valid post-aegraph SGEMM IR");
    f
}

#[test]
fn law1_sin3_commutator_sgemm_48x4096x1536_without_is_gemm_shape() {
    let root = workspace_root();
    let wm_src = fs::read_to_string(root.join("src/cli/archive/whole_module.rs"))
        .expect("read whole_module.rs");
    assert!(
        !wm_src.contains("is_gemm_shape"),
        "Sin #3 violation: whole_module.rs must contain zero occurrences of is_gemm_shape"
    );

    let sgemm_fn = build_post_aegraph_sgemm_48x4096x1536_ir();
    assert!(
        selects_structured_vec_or_gemm(&sgemm_fn, None, ArchProfile::X86_64Avx2),
        "post-aegraph 48x4096x1536 SGEMM with (1<<10)+(1<<9) stride must select structured Goto SGEMM"
    );

    let bundle = compile_and_verify_function(
        &sgemm_fn,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )
    .expect("compile_and_verify post-aegraph SGEMM IR");
    let CertifiedArtifact::X86Object(obj) = &bundle.artifact else {
        panic!("expected X86Object");
    };
    let vex_ir = count_vex_insns(obj);
    assert!(
        vex_ir >= 200,
        "expected >= 200 VEX insns in Goto SGEMM, got {vex_ir}"
    );

    let tmp_ir = TempDir::new("sgemm_ir");
    let cfg_ir = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: tmp_ir.path.clone(),
        out_dir: tmp_ir.path.join("out"),
        lib_name: "sgemm_post_aegraph".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let mod_ir = RvsdgModule::single(sgemm_fn);
    let rep_ir = emit_whole_module_archive_from_ir(&cfg_ir, &mod_ir, &BTreeMap::new(), "")
        .expect("whole_module archive from post-aegraph SGEMM IR");
    assert_eq!(rep_ir.bundle.kernels.len(), 1);
    let k_ir = &rep_ir.bundle.kernels[0];
    assert!(
        k_ir.code_len > 2000,
        "expected Goto SGEMM > 2000 B, got {} B",
        k_ir.code_len
    );
    assert!(
        k_ir.direct_insns >= 200,
        "expected >= 200 insns in Goto SGEMM, got {}",
        k_ir.direct_insns
    );

    let tmp_rs = TempDir::new("sgemm_rs");
    let rs_path = tmp_rs.path.join("lib.rs");
    let sgemm_src = r#"
pub fn score_f32_batch_48x4096x1536(
    q: &[f32; 73728],
    db_t: &[f32; 6291456],
    out: &mut [f32; 196608],
) {
    let mut i = 0usize;
    while i < 48usize {
        let mut j = 0usize;
        while j < 4096usize {
            let mut acc = 0.0f32;
            let mut k = 0usize;
            while k < 1536usize {
                acc += q[i.wrapping_mul(1536usize).wrapping_add(k)]
                    * db_t[k.wrapping_mul(4096usize).wrapping_add(j)];
                k = k.wrapping_add(1usize);
            }
            out[i.wrapping_mul(4096usize).wrapping_add(j)] = acc;
            j = j.wrapping_add(1usize);
        }
        i = i.wrapping_add(1usize);
    }
}
"#;
    fs::write(&rs_path, sgemm_src).expect("write Rust SGEMM source");
    let tmp_rs_out = TempDir::new("sgemm_rs_out");
    let cfg_rs = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: rs_path.clone(),
        out_dir: tmp_rs_out.path.clone(),
        lib_name: "sgemm_rs".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let rep_rs = emit_whole_module_archive(&cfg_rs).expect("emit_whole_module_archive SGEMM");
    assert_eq!(rep_rs.bundle.kernels.len(), 1);
    let k_rs = &rep_rs.bundle.kernels[0];
    assert_eq!(k_rs.code_len, 4332, "expected exact 4332 B 4x24 Goto SGEMM");
    assert!(
        k_rs.direct_insns >= 200,
        "expected >= 200 insns in Rust SGEMM, got {}",
        k_rs.direct_insns
    );

    let cli_out = TempDir::new("sgemm_cli_out");
    let cli_run = Command::new(env!("CARGO_BIN_EXE_zero-cli"))
        .args([
            "emit-archive",
            "--whole-module",
            "--src",
            tmp_rs.path.to_str().expect("utf8 src"),
            "--out",
            cli_out.path.to_str().expect("utf8 out"),
            "--lib-name",
            "sgemm_cli",
        ])
        .env("ZERO_ALLOW_FP_ASSOC", "1")
        .output()
        .expect("spawn zero-cli emit-archive --whole-module");
    assert!(
        cli_run.status.success(),
        "zero-cli emit-archive --whole-module failed: {}",
        String::from_utf8_lossy(&cli_run.stderr)
    );
    let manifest = fs::read_to_string(cli_out.path.join("sgemm_cli_manifest.json"))
        .expect("read sgemm_cli_manifest.json");
    assert!(
        manifest.contains("\"code_len\":4332"),
        "expected exact 4332 B code_len in manifest: {manifest}"
    );

    let tmp_scalar = TempDir::new("scalar_fallback");
    let scalar_rs = tmp_scalar.path.join("lib.rs");
    let scalar_src = r#"
pub fn scalar_lcg_mix(x0: u64, steps: u64) -> u64 {
    let mut x = x0;
    let mut i = 0u64;
    while i < steps {
        x = x.wrapping_mul(6364136223846793005u64).wrapping_add(1u64);
        x ^= x >> 33usize;
        i = i.wrapping_add(1u64);
    }
    x
}
"#;
    fs::write(&scalar_rs, scalar_src).expect("write scalar fallback source");
    let scalar_mod = zero::fe::parse_rust_module(scalar_src).expect("parse scalar_lcg_mix");
    assert!(
        !selects_structured_vec_or_gemm(&scalar_mod.functions[0], None, ArchProfile::X86_64Avx2),
        "non-vector non-SGEMM loop must decline structured selection and use scalar fallback"
    );
    let cfg_scalar = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: scalar_rs,
        out_dir: tmp_scalar.path.join("out"),
        lib_name: "scalar_fb".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let rep_scalar =
        emit_whole_module_archive(&cfg_scalar).expect("emit_whole_module_archive scalar fallback");
    assert_eq!(rep_scalar.bundle.kernels.len(), 1);
    assert!(rep_scalar.bundle.kernels[0].code_len > 0);
}

#[test]
fn law2_sin2_agda_4_sha256_locks_and_tamper_knockout() {
    let root = workspace_root();
    assert_eq!(
        verify_workspace_lean_digests(&root).expect("8/8 Lean locks"),
        LEAN_6_SHA256_LOCKS.len()
    );
    assert_eq!(
        verify_workspace_agda_digests(&root).expect("4/4 Agda locks"),
        AGDA_4_SHA256_LOCKS.len()
    );

    let tmp = TempDir::new("agda_tamper");
    let tmp_agda = tmp.path.join("agda");
    fs::create_dir_all(&tmp_agda).expect("mkdir tmp agda");
    for &(file_name, _) in &AGDA_4_SHA256_LOCKS {
        fs::copy(root.join("agda").join(file_name), tmp_agda.join(file_name))
            .expect("copy agda spec");
    }
    let clean_ok = verify_workspace_agda_digests(&tmp.path);
    assert_eq!(
        clean_ok
            .as_ref()
            .copied()
            .expect("unmodified temp copy must pass"),
        AGDA_4_SHA256_LOCKS.len()
    );

    let target = tmp_agda.join("ZeroFloatTransport.agda");
    let mut bytes = fs::read(&target).expect("read ZeroFloatTransport.agda");
    assert!(!bytes.is_empty());
    bytes[0] = bytes[0].wrapping_add(1);
    fs::write(&target, &bytes).expect("write tampered agda spec");
    let tampered_ok = verify_workspace_agda_digests(&tmp.path);
    assert!(
        tampered_ok.is_err(),
        "1-byte mutation in ZeroFloatTransport.agda MUST fail closed"
    );
    assert_ne!(clean_ok.is_ok(), tampered_ok.is_ok());
}

#[test]
fn law3_sin1_bench_cubical_full_cold_vs_warm_ruler() {
    let p = Path::new("/mnt/data/e2e_bench/bench_cubical_full.py");
    if !p.exists() {
        return;
    }
    let src = fs::read_to_string(p).expect("read bench_cubical_full.py");
    assert!(
        src.contains("zero_true_cold_no_cache") && src.contains("ZERO_TV_CACHE\"] = \"0\""),
        "bench_cubical_full.py must isolate true cold build with ZERO_TV_CACHE=0"
    );
    assert!(
        src.contains("zero_clean_tv_cached")
            && src.contains("ZERO_TV_CACHE_DIR")
            && src.contains("/tmp/bench_full_tv_cache"),
        "bench_cubical_full.py must isolate warm TV cache in /tmp/bench_full_tv_cache"
    );
    assert!(
        src.contains("drop-in Safe") && src.contains("Cubical Tiled"),
        "bench_cubical_full.py must display 1x1 drop-in Safe and Cubical Tiled side-by-side"
    );
}
