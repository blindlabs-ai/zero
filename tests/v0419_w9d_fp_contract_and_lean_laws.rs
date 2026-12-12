#![forbid(unsafe_code)]

//! Wave `v0.4.19` Lane D (`O_D`) Laws:
//! - Law 1: Init-only `lean/ZeroQdrantFpSpec.lean` hygiene, SHA-256 lock, `0` `.olean`
//!   files in `lean/`, `< 39.5 KiB` size caps, and required Higham/`vpmaddwd`/decoupled theorems.
//! - Law 2: `--fp-contract=tree-fma-bound` & `ZERO_FP_CONTRACT=tree-fma-bound` CLI parsing,
//!   fail-closed unknown-mode rejection, `tree_fma_depth(d)` bounds (`53` vs `1536`, knockout at `4`),
//!   and explicit contract receipt emission (`fp_contract=tree_fma_bound`, `tree_depth_fn=ceil(d/32)+5`,
//!   `nan_inf_d0_preserved=true`, `tcb_loc=9597`).
//! - Law 3: Live `ET_EXEC` IEEE-754 counterfactual preservation of `NaN` (at indices `0`, `7`, `31`,
//!   `32`, `100`), `+Inf`, `-Inf`, `-0.0`, and `d == 0` across `F32FmaDot` & `F32L2Sq` (identity & `NegF32`).
//! - Law 4: End-to-end `zero cargo --fp-contract=tree-fma-bound` & `ZERO_FP_CONTRACT=tree-fma-bound`
//!   counterfactual splice + receipt + runtime `NaN`/`Inf`/`-0.0`/`d==0` preservation on `#![forbid(unsafe_code)]` Rust.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::{LoweredFunction, packed_base_reg_map};
use zero::asm::{ExecSpec, compile_x86_64_exec};
use zero::cli::audit_tcb;
use zero::cli::find_forbidden_lean_tokens;
use zero::cli::fp_contract::{
    FpContractMode, format_fp_contract_receipt, strip_fp_contract_flags, tree_fma_depth,
};
use zero::ir::BufAccess::ReadOnly;
use zero::ir::CmpKind::Ult;
use zero::ir::ElemTy::{Bool, F32, MemToken, Ptr, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, NodeId, Op, ProofTier, RegionId, RegionKind,
    ValueDomain,
};
use zero::monoid::{TwoBufPostEpilogue, TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag};
use zero::tcb::sha256_hex;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const ZERO_QDRANT_FP_SPEC_SHA256: &str =
    "d971a4475c0f1caf08dd5f1757f01175a767223f171bf5047febbde2a65e5d91";
static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("zero_w9d_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn zero_cli_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_zero-cli"))
}

fn ws_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn write_file(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir parent");
    fs::write(path, contents).expect("write file");
}

struct IrB(RefCell<Function>);

impl IrB {
    fn new(name: &str) -> (Self, RegionId) {
        let f = Function::new(name);
        let root = f.root_region;
        (Self(RefCell::new(f)), root)
    }

    fn finish(self, ret_tys: Vec<ElemTy>) -> Function {
        let mut f = self.0.into_inner();
        f.return_tys = ret_tys;
        f.validate().expect("built IR must validate");
        f
    }

    fn ci(&self, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, Op::ConstInt(v))
    }

    fn cf32(&self, r: RegionId, bits: u32) -> NodeId {
        self.0.borrow_mut().push_node(r, F32, Op::ConstF32(bits))
    }

    fn pn(&self, r: RegionId, ty: ElemTy, op: Op) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, op)
    }

    fn res(&self, r: RegionId, out: Vec<NodeId>) {
        self.0.borrow_mut().set_results(r, out);
    }

    fn param(&self, name: &str, ty: ElemTy) -> NodeId {
        self.0.borrow_mut().add_param(name, ty, ValueDomain::top())
    }

    fn buf(&self, name: &str, access: BufAccess, elem_ty: ElemTy) -> u8 {
        let mut f = self.0.borrow_mut();
        let id = f.bufs.len() as u8;
        f.add_buf(BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty,
            lanes: 0,
            static_len: None,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: id as u16,
        });
        let _ = f.add_param(name, Ptr, ValueDomain::top());
        f.params.last_mut().expect("buf param").buf = Some(id);
        id
    }

    fn min_slice_len(&self, r: RegionId, ba: u8, bb: u8) -> NodeId {
        let la = self.pn(r, U64, Op::SliceLen(ba));
        let lb = self.pn(r, U64, Op::SliceLen(bb));
        self.pn(r, U64, Op::Min(la, lb))
    }

    fn guarded_gamma_begin(
        &self,
        p: RegionId,
        tys: &[ElemTy],
    ) -> (RegionId, RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let br_skip = f.new_region(
            p,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 0,
            },
        );
        let skip_args: Vec<NodeId> = tys
            .iter()
            .map(|&t| f.add_region_arg(br_skip, t, None))
            .collect();
        f.set_results(br_skip, skip_args);
        let br_run = f.new_region(
            p,
            RegionKind::GammaBranch {
                gamma_node: 0,
                branch_idx: 1,
            },
        );
        let run_args: Vec<NodeId> = tys
            .iter()
            .map(|&t| f.add_region_arg(br_run, t, None))
            .collect();
        (br_skip, br_run, run_args)
    }

    fn theta(&self, p: RegionId, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let tb = f.new_region(p, RegionKind::ThetaBody { theta_node: 0 });
        let args = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
        (tb, args)
    }

    fn theta_node(
        &self,
        p: RegionId,
        tb: RegionId,
        inputs: Vec<NodeId>,
        tys: &[ElemTy],
    ) -> Vec<NodeId> {
        let th = self.pn(
            p,
            MemToken,
            Op::Theta {
                body: tb,
                inputs,
                output_tys: tys.to_vec(),
            },
        );
        if let Some(r) = self.0.borrow_mut().regions.get_mut(tb) {
            r.kind = RegionKind::ThetaBody { theta_node: th };
        }
        (0..tys.len())
            .map(|i| {
                self.pn(
                    p,
                    tys[i],
                    Op::Project {
                        owner: th,
                        index: i,
                    },
                )
            })
            .collect()
    }

    fn guarded_gamma_end(
        &self,
        p: RegionId,
        pred: NodeId,
        inputs: Vec<NodeId>,
        br_skip: RegionId,
        br_run: RegionId,
        run_results: Vec<NodeId>,
        tys: &[ElemTy],
    ) -> Vec<NodeId> {
        self.res(br_run, run_results);
        let g = self.pn(
            p,
            tys.first().copied().unwrap_or(MemToken),
            Op::Gamma {
                pred,
                inputs,
                branches: vec![br_skip, br_run],
                output_tys: tys.to_vec(),
            },
        );
        (0..tys.len())
            .map(|i| self.pn(p, tys[i], Op::Project { owner: g, index: i }))
            .collect()
    }
}

fn build_f32_reduce_ir(name: &str, is_l2: bool, is_neg: bool) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, F32);
    let bb = b.buf("b", ReadOnly, F32);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_f32 = b.cf32(root, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, F32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let la = b.pn(
        tb,
        F32,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let lb = b.pn(
        tb,
        F32,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let prod = if is_l2 {
        let d = b.pn(tb, F32, Op::Sub(la, lb));
        b.pn(tb, F32, Op::Mul(d, d))
    } else {
        b.pn(tb, F32, Op::Mul(la, lb))
    };
    let next_acc = b.pn(tb, F32, Op::Add(acc, prod));
    let c1 = b.ci(tb, U64, 1);
    let next_i = b.pn(tb, U64, Op::Add(i, c1));
    let cond = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
    b.res(tb, vec![cond, next_i, next_acc, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_u64, c0_f32, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    let acc_out = proj[1];
    let ret = if is_neg {
        b.pn(root, F32, Op::Neg(acc_out))
    } else {
        acc_out
    };
    b.res(root, vec![ret]);
    b.finish(vec![F32])
}

fn pack_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn exec_f32(tag: &str, low: &LoweredFunction, a: &[f32], b: &[f32]) -> f32 {
    let spec = ExecSpec {
        buf_inputs: vec![pack_f32s(a), pack_f32s(b)],
        ..ExecSpec::default()
    };
    let ex = compile_x86_64_exec(low, &spec).expect("compile_x86_64_exec");
    let out = run_live_elf_exec(tag, &ex.elf_bytes);
    assert!(out.len() >= 4, "{tag}: expected >= 4-byte f32 output");
    f32::from_le_bytes([out[0], out[1], out[2], out[3]])
}

fn find_manifests(target: &Path) -> Vec<String> {
    fn walk(dir: &Path, hits: &mut Vec<String>) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, hits);
            } else if p
                .file_name()
                .is_some_and(|n| n == "zero_wrap_manifest.json")
            {
                hits.push(fs::read_to_string(&p).expect("read manifest"));
            }
        }
    }
    let mut hits = Vec::new();
    walk(target, &mut hits);
    hits
}

fn run_zero_cargo_args(
    proj: &Path,
    target: &Path,
    args: &[&str],
    extra: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .args(args)
        .env("CARGO_TARGET_DIR", target)
        .env("ZERO_WRAP", "1")
        .env("ZERO_WRAP_STRICT", "1")
        .env_remove("ZERO_WRAP_ALL_FNS")
        .env_remove("ZERO_WRAP_TV")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .env_remove("ZERO_FP_CONTRACT")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN");
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn zero-cli cargo")
}

#[test]
fn law1_lean_qdrant_fp_spec_hygiene_and_sha256_lock() {
    let root = ws_root();
    let lean_dir = root.join("lean");
    let spec_path = lean_dir.join("ZeroQdrantFpSpec.lean");
    let master_path = lean_dir.join("ZeroPhiMasterSpec.lean");

    let bytes = fs::read(&spec_path).expect("read ZeroQdrantFpSpec.lean");
    assert!(
        bytes.len() < 39_500,
        "ZeroQdrantFpSpec.lean size {} >= 39500",
        bytes.len()
    );
    assert!(
        bytes.iter().all(|b| b.is_ascii()),
        "ZeroQdrantFpSpec.lean must be pure 7-bit ASCII"
    );
    let src = String::from_utf8(bytes.clone()).expect("UTF-8");
    let forbidden = find_forbidden_lean_tokens(&src);
    assert!(
        forbidden.is_empty(),
        "forbidden Lean tokens in ZeroQdrantFpSpec.lean: {forbidden:?}"
    );
    assert_eq!(
        sha256_hex(&bytes),
        ZERO_QDRANT_FP_SPEC_SHA256,
        "ZeroQdrantFpSpec.lean SHA-256 mismatch"
    );
    for sym in [
        "treeFmaDepth",
        "treeFmaDepth_1536",
        "treeFmaDepth_lt_scalar",
        "higham_gamma_strictly_tighter",
        "knockout_treeFmaDepth_d4",
        "fp_contract_tree_fma_safe_and_knockout",
        "vpmaddwd_u8_pair_exact_no_overflow",
        "vpmaddwd_u8_diff_sq_exact_no_overflow",
        "qdrant_d1536_total_i32_exact",
        "knockout_vpmaddubsw_i16_overflow",
        "vpmaddwd_bv32_u8_lane_exact",
        "decoupledCutoffElems",
        "decoupled_cutoff_breakeven_sound",
        "decoupled_admits_1vec_band",
        "knockout_decoupled_below_minvec_and_coupled_band",
    ] {
        assert!(src.contains(sym), "missing Lean theorem/def `{sym}`");
    }

    for entry in fs::read_dir(&lean_dir).expect("read lean/") {
        let p = entry.expect("dir entry").path();
        assert_ne!(
            p.extension().and_then(|s| s.to_str()),
            Some("olean"),
            "unexpected .olean artifact left in lean/: {}",
            p.display()
        );
    }
    let master_len = fs::metadata(&master_path)
        .expect("ZeroPhiMasterSpec.lean")
        .len();
    assert!(
        master_len < 40_448,
        "ZeroPhiMasterSpec.lean size {master_len} >= 39.5 KiB"
    );
}

#[test]
fn law2_fp_contract_cli_parsing_depth_and_receipts() {
    assert_eq!(
        FpContractMode::parse("tree-fma-bound"),
        Ok(FpContractMode::TreeFmaBound)
    );
    assert_eq!(
        FpContractMode::parse("strict"),
        Ok(FpContractMode::StrictIeee)
    );
    assert!(FpContractMode::parse("fast-math").is_err());
    assert!(FpContractMode::parse("").is_err());

    assert_eq!(tree_fma_depth(1536), 53);
    for d in 64..=2048 {
        assert!(tree_fma_depth(d) < d, "expected tree_fma_depth({d}) < {d}");
    }
    assert_eq!(tree_fma_depth(4), 6);
    assert!(tree_fma_depth(4) >= 4, "d=4 negative knockout");

    let args = vec![
        "zero".to_owned(),
        "cargo".to_owned(),
        "--fp-contract=tree-fma-bound".to_owned(),
        "build".to_owned(),
        "--".to_owned(),
        "--fp-contract=ignored-user-arg".to_owned(),
    ];
    let (cleaned, mode) = strip_fp_contract_flags(&args).expect("strip flags");
    assert_eq!(mode, Some(FpContractMode::TreeFmaBound));
    assert_eq!(
        cleaned,
        vec![
            "zero",
            "cargo",
            "build",
            "--",
            "--fp-contract=ignored-user-arg"
        ]
    );

    let tcb_loc = audit_tcb(&ws_root()).expect("audit_tcb").tcb_loc;
    assert_eq!(tcb_loc, 9597);
    let r_tree = format_fp_contract_receipt(FpContractMode::TreeFmaBound, tcb_loc);
    let r_strict = format_fp_contract_receipt(FpContractMode::StrictIeee, tcb_loc);
    assert_ne!(r_tree, r_strict, "counterfactual receipts must differ");
    for needle in [
        "fp_contract=tree_fma_bound",
        "tree_depth_fn=ceil(d/32)+5",
        "nan_inf_d0_preserved=true",
        "tcb_loc=9597",
    ] {
        assert!(
            r_tree.contains(needle),
            "receipt `{r_tree}` missing `{needle}`"
        );
    }

    let bin = zero_cli_bin();
    let out_tree = Command::new(&bin)
        .arg("--fp-contract=tree-fma-bound")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .env_remove("ZERO_FP_CONTRACT")
        .output()
        .expect("spawn zero-cli");
    assert!(out_tree.status.success());
    let stdout_tree = String::from_utf8_lossy(&out_tree.stdout);
    assert!(stdout_tree.contains(&r_tree), "stdout={stdout_tree}");

    let out_strict = Command::new(&bin)
        .arg("--fp-contract=strict")
        .env_remove("ZERO_ALLOW_FP_ASSOC")
        .env_remove("ZERO_FP_CONTRACT")
        .output()
        .expect("spawn zero-cli");
    assert!(out_strict.status.success());
    let stdout_strict = String::from_utf8_lossy(&out_strict.stdout);
    assert!(stdout_strict.contains(&r_strict), "stdout={stdout_strict}");
    assert_ne!(stdout_tree, stdout_strict);

    let out_bad_cli = Command::new(&bin)
        .arg("--fp-contract=fast-math")
        .output()
        .expect("spawn bad cli");
    assert!(
        !out_bad_cli.status.success(),
        "invalid --fp-contract must fail closed"
    );

    let out_bad_env = Command::new(&bin)
        .arg("--version")
        .env("ZERO_FP_CONTRACT", "unsafe-fast")
        .output()
        .expect("spawn bad env");
    assert!(
        !out_bad_env.status.success(),
        "invalid ZERO_FP_CONTRACT must fail closed"
    );
}

#[test]
fn law3_f32_nan_inf_neg_zero_and_d0_preservation_et_exec() {
    let cases = [
        (
            "w9d_dot_f32_id",
            false,
            false,
            TwoBufReduceOp::F32FmaDot,
            TwoBufPostEpilogue::IdentityF32,
        ),
        (
            "w9d_dot_f32_neg",
            false,
            true,
            TwoBufReduceOp::F32FmaDot,
            TwoBufPostEpilogue::NegF32,
        ),
        (
            "w9d_euclid_f32_id",
            true,
            false,
            TwoBufReduceOp::F32L2Sq,
            TwoBufPostEpilogue::IdentityF32,
        ),
        (
            "w9d_euclid_f32_neg",
            true,
            true,
            TwoBufReduceOp::F32L2Sq,
            TwoBufPostEpilogue::NegF32,
        ),
    ];

    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 0x0419_D001u64;
    let d_long = 128usize;
    let base_a: Vec<f32> = (0..d_long)
        .map(|_| 0.25 + ((splitmix64(&mut seed) % 500) as f32) * 0.001)
        .collect();
    let base_b: Vec<f32> = (0..d_long)
        .map(|_| 0.50 + ((splitmix64(&mut seed) % 500) as f32) * 0.001)
        .collect();

    for (name, is_l2, is_neg, exp_op, exp_epi) in cases {
        let f = build_f32_reduce_ir(name, is_l2, is_neg);
        assert!(
            classify_twobuf_reduce_with_fp_flag(&f, None, false).is_none(),
            "{name}: strict mode must reject FloatApproxSafety"
        );
        let spec =
            classify_twobuf_reduce_with_fp_flag(&f, None, true).expect("admit with fp contract");
        assert_eq!(spec.op, exp_op);
        assert_eq!(spec.epilogue, exp_epi);
        assert_eq!(spec.proof_tier, ProofTier::FloatApproxSafety);

        let map = packed_base_reg_map(&f, PROF).expect("packed_base_reg_map");
        let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec).expect("lower");

        // d == 0 preserves +0.0 / -0.0
        let out_d0 = exec_f32(&format!("{name}_d0"), &low, &[], &[]);
        let exp_d0_bits = if is_neg { 0x8000_0000u32 } else { 0u32 };
        assert_eq!(out_d0.to_bits(), exp_d0_bits, "{name}: d==0 signed zero");

        // Finite baseline
        let finite_out = exec_f32(&format!("{name}_finite"), &low, &base_a, &base_b);
        assert!(
            finite_out.is_finite(),
            "{name}: finite baseline must be finite"
        );

        // NaN at indices 0, 7, 31, 32, 100
        for &idx in &[0usize, 7, 31, 32, 100] {
            let mut a_nan = base_a.clone();
            a_nan[idx] = f32::NAN;
            let got = exec_f32(&format!("{name}_nan_{idx}"), &low, &a_nan, &base_b);
            assert!(got.is_nan(), "{name}: NaN at idx={idx} produced {got:?}");
            assert_ne!(
                got.to_bits(),
                finite_out.to_bits(),
                "{name}: NaN counterfactual at idx={idx}"
            );
        }

        // +Inf and -Inf at indices 0, 7, 31, 32, 100
        for &idx in &[0usize, 7, 31, 32, 100] {
            for &inf_val in &[f32::INFINITY, f32::NEG_INFINITY] {
                let mut a_inf = base_a.clone();
                a_inf[idx] = inf_val;
                let got = exec_f32(&format!("{name}_inf_{idx}"), &low, &a_inf, &base_b);
                assert!(
                    got.is_infinite(),
                    "{name}: Inf at idx={idx} produced {got:?}"
                );
                assert_ne!(
                    got.to_bits(),
                    finite_out.to_bits(),
                    "{name}: Inf counterfactual at idx={idx}"
                );
                if is_l2 {
                    let expected_inf = if is_neg {
                        f32::NEG_INFINITY
                    } else {
                        f32::INFINITY
                    };
                    assert_eq!(got, expected_inf, "{name}: L2 Inf sign at idx={idx}");
                } else {
                    let expected_inf = if is_neg { -inf_val } else { inf_val };
                    assert_eq!(got, expected_inf, "{name}: Dot Inf sign at idx={idx}");
                }
            }
        }

        // -0.0 input at d == 1 matches scalar Rust sign-bit semantics
        let neg_z = [-0.0f32];
        let pos_z = [0.0f32];
        let scalar_nz = if is_l2 {
            let d = neg_z[0] - pos_z[0];
            let s = 0.0f32 + d * d;
            if is_neg { -s } else { s }
        } else {
            let s = 0.0f32 + neg_z[0] * pos_z[0];
            if is_neg { -s } else { s }
        };
        let got_nz = exec_f32(&format!("{name}_negzero"), &low, &neg_z, &pos_z);
        assert_eq!(got_nz.to_bits(), scalar_nz.to_bits(), "{name}: -0.0 parity");
    }
}

#[test]
fn law4_zero_cargo_fp_contract_tree_fma_bound_and_env_counterfactual() {
    let tmp = TempDir::new("cargo_fp_contract");
    let proj = &tmp.path;
    write_file(
        &proj.join("Cargo.toml"),
        "[package]\nname = \"w9d_fp_probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    );
    write_file(
        &proj.join("src/main.rs"),
        r#"#![forbid(unsafe_code)]

#[inline(never)]
pub fn dot_f32(v1: &[f32], v2: &[f32]) -> f32 {
    v1.iter().zip(v2).map(|(a, b)| a * b).sum()
}

#[inline(never)]
pub fn euclid_f32(v1: &[f32], v2: &[f32]) -> f32 {
    -v1.iter().zip(v2).map(|(a, b)| (a - b).powi(2)).sum::<f32>()
}

fn main() {
    let a: Vec<f32> = (0..128).map(|i| 0.25 + (i as f32) * 0.01).collect();
    let b: Vec<f32> = (0..128).map(|i| 0.50 + (i as f32) * 0.005).collect();
    let d0_dot = dot_f32(&[], &[]).to_bits();
    let d0_euc = euclid_f32(&[], &[]).to_bits();
    let mut nan_ok = true;
    let mut inf_ok = true;
    for idx in [0usize, 7, 31, 32, 100] {
        let mut an = a.clone();
        an[idx] = f32::NAN;
        nan_ok &= dot_f32(&an, &b).is_nan() && euclid_f32(&an, &b).is_nan();
        let mut ai = a.clone();
        ai[idx] = f32::INFINITY;
        inf_ok &= dot_f32(&ai, &b) == f32::INFINITY
            && euclid_f32(&ai, &b) == f32::NEG_INFINITY;
    }
    println!("{d0_dot:08x}:{d0_euc:08x}:{nan_ok}:{inf_ok}");
}
"#,
    );

    let t_strict = proj.join("tgt_strict");
    let t_cli = proj.join("tgt_cli");
    let t_env = proj.join("tgt_env");

    let out_strict = run_zero_cargo_args(
        proj,
        &t_strict,
        &["cargo", "run", "--release", "--offline"],
        &[],
    );
    assert!(
        out_strict.status.success(),
        "strict failed: {}",
        String::from_utf8_lossy(&out_strict.stderr)
    );
    let out_cli = run_zero_cargo_args(
        proj,
        &t_cli,
        &[
            "cargo",
            "--fp-contract=tree-fma-bound",
            "run",
            "--release",
            "--offline",
        ],
        &[],
    );
    assert!(
        out_cli.status.success(),
        "cli tree-fma-bound failed: {}",
        String::from_utf8_lossy(&out_cli.stderr)
    );
    let out_env = run_zero_cargo_args(
        proj,
        &t_env,
        &["cargo", "run", "--release", "--offline"],
        &[("ZERO_FP_CONTRACT", "tree-fma-bound")],
    );
    assert!(
        out_env.status.success(),
        "env tree-fma-bound failed: {}",
        String::from_utf8_lossy(&out_env.stderr)
    );

    let strict_stdout = String::from_utf8_lossy(&out_strict.stdout);
    let cli_stdout = String::from_utf8_lossy(&out_cli.stdout);
    let env_stdout = String::from_utf8_lossy(&out_env.stdout);
    assert_eq!(cli_stdout, strict_stdout);
    assert_eq!(env_stdout, strict_stdout);
    assert!(
        cli_stdout.trim() == "80000000:00000000:true:true",
        "unexpected runtime special-value output: {cli_stdout}"
    );

    let cli_err = String::from_utf8_lossy(&out_cli.stderr);
    let env_err = String::from_utf8_lossy(&out_env.stderr);
    assert!(
        cli_err.contains("fp_contract=tree_fma_bound"),
        "stderr={cli_err}"
    );
    assert!(
        cli_err.contains("tree_depth_fn=ceil(d/32)+5"),
        "stderr={cli_err}"
    );
    assert!(
        cli_err.contains("nan_inf_d0_preserved=true"),
        "stderr={cli_err}"
    );
    assert!(cli_err.contains("tcb_loc=9597"), "stderr={cli_err}");
    assert!(
        env_err.contains("fp_contract=tree_fma_bound"),
        "stderr={env_err}"
    );

    let man_strict = find_manifests(&t_strict).join("\n");
    let man_cli = find_manifests(&t_cli).join("\n");
    let man_env = find_manifests(&t_env).join("\n");
    assert_ne!(
        man_strict, man_cli,
        "strict vs tree-fma-bound manifests must differ"
    );
    assert!(!man_strict.contains("\"fn_name\":\"dot_f32\""));
    assert!(!man_strict.contains("\"fn_name\":\"euclid_f32\""));
    assert!(
        man_cli.contains("\"fn_name\":\"dot_f32\""),
        "man_cli={man_cli}"
    );
    assert!(
        man_cli.contains("\"fn_name\":\"euclid_f32\""),
        "man_cli={man_cli}"
    );
    assert!(
        man_env.contains("\"fn_name\":\"dot_f32\""),
        "man_env={man_env}"
    );
    assert!(
        man_env.contains("\"fn_name\":\"euclid_f32\""),
        "man_env={man_env}"
    );
    assert!(man_cli.contains("\"byte_tv_domain\":\"fp_assoc_opt_in_tcb_structural\""));
}
