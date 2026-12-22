//! v0.4.10.1 Cone O_A: SysV Vec(0..7) Param Home Pinning & TagIndex-Only
//! Whole-Module FnPurity::Pure SCC Lattice + Fail-Closed Knockouts.

#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rng::splitmix64;
use zero::asm::{compile_x86_64_object, select_function};
use zero::cli::archive::{
    EmitArchiveConfig, WholeModuleArchiveConfig, emit_whole_module_archive,
    emit_whole_module_archive_from_ir,
};
use zero::cli::closed_loop::whole_module::{
    FnPurity, WholeModuleConfig, classify_module_fn_purity, has_unresolved_host_effect_in_module,
    run_whole_module_closed_loop,
};
use zero::fe::parse_mir_module_permissive;
use zero::ir::host_effect::{MIR_DROP, MIR_OPAQUE_TOP_SCALAR, MIR_UNSAFE_OBLIGATION, fnv1a_u16};
use zero::ir::{
    ArchProfile, CmpKind, ElemTy, Function, Op, PhysReg, RegionKind, RvsdgModule, ValueDomain,
    ZeroStubOracle,
};
use zero::opt::{allocate_registers, verify_function};
use zero::tcb::verify_all;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v04101_a_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn build_resolve_axis_ir() -> Function {
    let mut f = Function::new("resolve_axis");
    f.return_tys = vec![ElemTy::F32];
    let root = f.root_region;
    let pref = f.add_param("pref", ElemTy::F32, ValueDomain::top());
    let lo = f.add_param("lo", ElemTy::F32, ValueDomain::top());
    let hi = f.add_param("hi", ElemTy::F32, ValueDomain::top());
    let avail = f.add_param("avail", ElemTy::F32, ValueDomain::top());
    let grow = f.add_param("grow", ElemTy::F32, ValueDomain::top());
    let _m = f.push_node(root, ElemTy::MemToken, Op::MemInit);

    // Outer Gamma for slack = if avail > pref { avail - pref } else { 0.0 }
    let gt_pref = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, avail, pref));
    let br_t = f.new_region(root, RegionKind::Root);
    let ta = f.add_region_arg(br_t, ElemTy::F32, None);
    let tp = f.add_region_arg(br_t, ElemTy::F32, None);
    let diff = f.push_node(br_t, ElemTy::F32, Op::Sub(ta, tp));
    f.set_results(br_t, vec![diff]);

    let br_f = f.new_region(root, RegionKind::Root);
    let _fa = f.add_region_arg(br_f, ElemTy::F32, None);
    let _fp = f.add_region_arg(br_f, ElemTy::F32, None);
    let zero = f.push_node(br_f, ElemTy::F32, Op::ConstF32(0));
    f.set_results(br_f, vec![zero]);

    let g_slack = f.push_node(
        root,
        ElemTy::F32,
        Op::Gamma {
            pred: gt_pref,
            inputs: vec![avail, pref],
            branches: vec![br_f, br_t],
            output_tys: vec![ElemTy::F32],
        },
    );
    let slack = f.push_node(
        root,
        ElemTy::F32,
        Op::Project {
            owner: g_slack,
            index: 0,
        },
    );
    let scaled = f.push_node(root, ElemTy::F32, Op::Mul(grow, slack));
    let target = f.push_node(root, ElemTy::F32, Op::Add(pref, scaled));

    // Inner bound Gamma creating extra Vec pressure across arg_3 (`avail`)
    let lt_lo = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Lt, target, lo));
    let cl0_t = f.new_region(root, RegionKind::Root);
    let cl0_lo = f.add_region_arg(cl0_t, ElemTy::F32, None);
    let _cl0_tgt = f.add_region_arg(cl0_t, ElemTy::F32, None);
    f.set_results(cl0_t, vec![cl0_lo]);

    let cl0_f = f.new_region(root, RegionKind::Root);
    let _cl0f_lo = f.add_region_arg(cl0_f, ElemTy::F32, None);
    let cl0f_tgt = f.add_region_arg(cl0_f, ElemTy::F32, None);
    f.set_results(cl0_f, vec![cl0f_tgt]);

    let g_lo = f.push_node(
        root,
        ElemTy::F32,
        Op::Gamma {
            pred: lt_lo,
            inputs: vec![lo, target],
            branches: vec![cl0_f, cl0_t],
            output_tys: vec![ElemTy::F32],
        },
    );
    let bounded_lo = f.push_node(
        root,
        ElemTy::F32,
        Op::Project {
            owner: g_lo,
            index: 0,
        },
    );

    let gt_hi = f.push_node(root, ElemTy::Bool, Op::Cmp(CmpKind::Gt, bounded_lo, hi));
    let cl1_t = f.new_region(root, RegionKind::Root);
    let cl1_hi = f.add_region_arg(cl1_t, ElemTy::F32, None);
    let _cl1_v = f.add_region_arg(cl1_t, ElemTy::F32, None);
    f.set_results(cl1_t, vec![cl1_hi]);

    let cl1_f = f.new_region(root, RegionKind::Root);
    let _cl1f_hi = f.add_region_arg(cl1_f, ElemTy::F32, None);
    let cl1f_v = f.add_region_arg(cl1_f, ElemTy::F32, None);
    f.set_results(cl1_f, vec![cl1f_v]);

    let g_hi = f.push_node(
        root,
        ElemTy::F32,
        Op::Gamma {
            pred: gt_hi,
            inputs: vec![hi, bounded_lo],
            branches: vec![cl1_f, cl1_t],
            output_tys: vec![ElemTy::F32],
        },
    );
    let res = f.push_node(
        root,
        ElemTy::F32,
        Op::Project {
            owner: g_hi,
            index: 0,
        },
    );
    f.set_results(root, vec![res]);
    f.validate().expect("valid resolve_axis");
    f
}

#[test]
fn resolve_axis_sysv_vec3_pin_and_def_init_knockout() {
    let f = build_resolve_axis_ir();
    let reg_map = allocate_registers(&f, ArchProfile::X86_64Avx2).expect("allocate_registers");
    let root_args = &f.regions[f.root_region].arguments;
    assert_eq!(root_args.len(), 5);
    for (i, &arg_id) in root_args.iter().enumerate() {
        assert_eq!(
            reg_map.assignments.get(&arg_id),
            Some(&PhysReg::vec(i as u8)),
            "arg_{i} must be pinned to SysV Vec({i})"
        );
    }

    let fix = verify_function(&f).expect("verify_function");
    let lf = select_function(
        &f,
        Some(&fix.witness),
        Some(&reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select_function");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");

    let mod_ir = RvsdgModule::single(f.clone());
    let trace = Default::default();
    let good_tcb = verify_all(&mod_ir, &mod_ir, &fix.witness, &trace, &obj.witness);
    assert!(
        good_tcb.is_ok(),
        "GOOD resolve_axis must pass TCB: {good_tcb:?}"
    );

    // Counterfactual knockout: shift arg_3 off Vec(3) while encode.rs expects Vec(3).
    let mut bad_witness = obj.witness.clone();
    let arg_3 = root_args[3];
    bad_witness
        .reg_map
        .assignments
        .insert(arg_3, PhysReg::vec(5));
    let bad_tcb = verify_all(&mod_ir, &mod_ir, &fix.witness, &trace, &bad_witness);
    assert!(
        bad_tcb.is_err(),
        "COUNTERFACTUAL: unpinned Vec(3) must still fail closed in def_init"
    );
    assert_ne!(good_tcb.is_ok(), bad_tcb.is_ok());

    // Live torin_layout resolve_axis emit-archive end-to-end check if bench fixture exists.
    let torin_src = Path::new("/tmp/zero_v048_whole_prog_benches/torin_layout/src/kernels.rs");
    if torin_src.exists() {
        let tmp = TempDir::new("torin_resolve");
        let cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
            src: torin_src.to_path_buf(),
            out_dir: tmp.path().join("out"),
            lib_name: "torin_resolve".to_owned(),
            verify_tv: false,
            cargo_directives: false,
            fn_filter: vec!["resolve_axis".to_owned()],
        });
        let rep = emit_whole_module_archive(&cfg).expect("resolve_axis emit-archive must pass");
        assert_eq!(rep.bundle.kernels.len(), 1);
        assert!(rep.tcb_verified);
    }

    // Dead/unused + 10-param SysV Vec pinning check (0..8 pinned cleanly).
    let mut f10 = Function::new("ten_vec_args");
    f10.return_tys = vec![ElemTy::F32];
    let r10 = f10.root_region;
    let mut ps = Vec::new();
    for i in 0..10 {
        ps.push(f10.add_param(&format!("p{i}"), ElemTy::F32, ValueDomain::top()));
    }
    let _m10 = f10.push_node(r10, ElemTy::MemToken, Op::MemInit);
    let sum = f10.push_node(r10, ElemTy::F32, Op::Add(ps[0], ps[3]));
    let sum2 = f10.push_node(r10, ElemTy::F32, Op::Add(sum, ps[9]));
    f10.set_results(r10, vec![sum2]);
    f10.validate().expect("valid f10");
    let rm10 = allocate_registers(&f10, ArchProfile::X86_64Avx2).expect("alloc f10");
    for i in 0..8 {
        assert_eq!(
            rm10.assignments.get(&f10.regions[r10].arguments[i]),
            Some(&PhysReg::vec(i as u8))
        );
    }
    let fix10 = verify_function(&f10).expect("verify f10");
    let lf10 = select_function(
        &f10,
        Some(&fix10.witness),
        Some(&rm10),
        ArchProfile::X86_64Avx2,
    )
    .expect("select f10");
    let obj10 = compile_x86_64_object(&lf10).expect("compile f10");
    let mod10 = RvsdgModule::single(f10);
    assert!(verify_all(&mod10, &mod10, &fix10.witness, &trace, &obj10.witness).is_ok());
}

fn build_pure_u32_leaf(name: &str, k: i64) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U32];
    let r = f.root_region;
    let x = f.add_param("x", ElemTy::U32, ValueDomain::top());
    let _m = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c = f.push_node(r, ElemTy::U32, Op::ConstInt(k));
    let out = f.push_node(r, ElemTy::U32, Op::BitXor(x, c));
    f.set_results(r, vec![out]);
    f.validate().expect("valid leaf");
    f
}

fn build_u32_caller(name: &str, callee: &str) -> Function {
    let mut f = Function::new(name);
    f.return_tys = vec![ElemTy::U32];
    let r = f.root_region;
    let x = f.add_param("x", ElemTy::U32, ValueDomain::top());
    let m = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let call = f.push_node(
        r,
        ElemTy::U32,
        Op::HostEffect {
            mem: m,
            op_tag: fnv1a_u16(callee),
            args: vec![x],
        },
    );
    let one = f.push_node(r, ElemTy::U32, Op::ConstInt(1));
    let out = f.push_node(r, ElemTy::U32, Op::Add(call, one));
    f.set_results(r, vec![out]);
    f.validate().expect("valid caller");
    f
}

#[test]
fn purity_lattice_tagindex_and_impure_knockouts() {
    let good_mod = RvsdgModule {
        name: "pure_chain".to_owned(),
        functions: vec![
            build_pure_u32_leaf("leaf_rot", 0x9E37_79B9),
            build_u32_caller("mid_mix", "leaf_rot"),
            build_u32_caller("top_round", "mid_mix"),
        ],
        entry: 2,
    };
    let good_purities = classify_module_fn_purity(&good_mod);
    assert_eq!(
        good_purities,
        vec![FnPurity::Pure, FnPurity::Pure, FnPurity::Pure]
    );
    assert!(!has_unresolved_host_effect_in_module(&good_mod, 2));

    // Closed-loop whole-module pipeline on pure 3-deep DAG + SplitMix64 parity.
    let res = run_whole_module_closed_loop(&good_mod, &WholeModuleConfig::default())
        .expect("pure DAG closed-loop must succeed");
    assert!(res.telemetry.calls_eliminated >= 2);
    assert!(res.telemetry.host_effects_dissolved >= 2);
    assert!(res.telemetry.tcb_verified);
    let entry_opt = &res.opt_module.functions[res.opt_module.entry];
    assert!(
        !entry_opt
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }))
    );
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut prev = None;
    for _ in 0..16 {
        let s = (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64;
        let out = entry_opt
            .eval_with_host(&[s], &mut [], &mut ZeroStubOracle)
            .expect("eval opt")[0];
        let expected = i64::from(((s as u32) ^ 0x9E37_79B9u32).wrapping_add(2));
        assert_eq!(out, expected);
        if let Some(p) = prev {
            assert_ne!(p, out, "SplitMix64 sensitivity");
        }
        prev = Some(out);
    }

    // Counterfactual knockouts: MIR_DROP, MIR_UNSAFE_OBLIGATION, UnloweredPure, external FFI, self-recursion.
    for bad_tag in [
        MIR_DROP,
        MIR_UNSAFE_OBLIGATION,
        MIR_OPAQUE_TOP_SCALAR,
        fnv1a_u16("std::io::_print"),
        fnv1a_u16("leaf_rot"),
    ] {
        let mut bad_leaf = Function::new("leaf_rot");
        bad_leaf.return_tys = vec![ElemTy::U32];
        let br = bad_leaf.root_region;
        let bx = bad_leaf.add_param("x", ElemTy::U32, ValueDomain::top());
        let bm = bad_leaf.push_node(br, ElemTy::MemToken, Op::MemInit);
        let bh = bad_leaf.push_node(
            br,
            ElemTy::U32,
            Op::HostEffect {
                mem: bm,
                op_tag: bad_tag,
                args: vec![bx],
            },
        );
        bad_leaf.set_results(br, vec![bh]);
        bad_leaf.validate().expect("valid bad_leaf");
        let bad_mod = RvsdgModule {
            name: "impure_chain".to_owned(),
            functions: vec![
                bad_leaf,
                build_u32_caller("mid_mix", "leaf_rot"),
                build_u32_caller("top_round", "mid_mix"),
            ],
            entry: 2,
        };
        let bad_purities = classify_module_fn_purity(&bad_mod);
        assert_eq!(
            bad_purities,
            vec![
                FnPurity::ImpureHostEffect,
                FnPurity::ImpureHostEffect,
                FnPurity::ImpureHostEffect,
            ],
            "bad_tag 0x{bad_tag:04x} must fail closed across entire SCC closure"
        );
        assert!(has_unresolved_host_effect_in_module(&bad_mod, 2));
        assert_ne!(good_purities, bad_purities);

        let tmp = TempDir::new("impure_ir");
        let cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
            src: tmp.path().to_path_buf(),
            out_dir: tmp.path().join("out"),
            lib_name: "impure_ir".to_owned(),
            verify_tv: false,
            cargo_directives: false,
            fn_filter: vec!["top_round".to_owned()],
        });
        let emit_err = emit_whole_module_archive_from_ir(&cfg, &bad_mod, &BTreeMap::new(), "");
        assert!(
            emit_err.is_err(),
            "impure tag 0x{bad_tag:04x} must fail closed in emit_whole_module_archive_from_ir"
        );
    }
}

#[test]
fn chacha_topology_whole_module_parity_and_impure_rust_knockout() {
    let pure_src = "\
pub fn rot16(x: u32) -> u32 { (x << 16u32) | (x >> 16u32) }\n\
pub fn mix_4(a: u32, b: u32, c: u32, d: u32) -> u32 { rot16((a.wrapping_add(b)) ^ (c.wrapping_add(d))) }\n\
pub fn word_round(s0: u32, s1: u32, s2: u32, s3: u32) -> u32 { mix_4(s0, s1, s2, s3) ^ mix_4(s1, s2, s3, s0) }\n\
/// @zero\n\
pub fn stream_pass(nonce0: u32, nonce1: u32, key: u32) -> u32 {\n\
    let mut acc = 0u32;\n\
    for i in 0..8usize {\n\
        acc ^= word_round(nonce0.wrapping_add(i as u32), nonce1, key, i as u32);\n\
    }\n\
    acc\n\
}\n";

    let tmp_good = TempDir::new("chacha_topo_good");
    let src_good = tmp_good.path().join("lib.rs");
    fs::write(&src_good, pure_src).expect("write pure_src");
    let cfg_good = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_good,
        out_dir: tmp_good.path().join("out"),
        lib_name: "chacha_topo".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let rep_good = emit_whole_module_archive(&cfg_good).expect("4-deep pure DAG must emit cleanly");
    assert!(rep_good.calls_eliminated > 0);
    assert!(rep_good.host_effects_dissolved > 0);
    assert!(rep_good.tcb_verified);

    // Mutate leaf helper to real I/O (`println!`) -> must fail closed (`Err`).
    let impure_src = pure_src.replace(
        "pub fn rot16(x: u32) -> u32 { (x << 16u32) | (x >> 16u32) }",
        "pub fn rot16(x: u32) -> u32 { println!(\"{}\", x); (x << 16u32) | (x >> 16u32) }",
    );
    let tmp_bad = TempDir::new("chacha_topo_bad");
    let src_bad = tmp_bad.path().join("lib.rs");
    fs::write(&src_bad, impure_src).expect("write impure_src");
    let cfg_bad = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_bad,
        out_dir: tmp_bad.path().join("out"),
        lib_name: "chacha_topo_bad".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: vec!["stream_pass".to_owned()],
    });
    let rep_bad = emit_whole_module_archive(&cfg_bad);
    assert!(rep_bad.is_err(), "impure leaf println! must fail closed");
    assert_ne!(rep_good.tcb_verified, rep_bad.is_ok());

    // Live chacha_stream/src/kernels.rs (`chacha_word_round` 4-deep pure DAG) + honest spill check.
    let chacha_src = Path::new("/tmp/zero_v048_whole_prog_benches/chacha_stream/src/kernels.rs");
    if chacha_src.exists() {
        let tmp_cw = TempDir::new("chacha_word_round");
        let cfg_cw = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
            src: chacha_src.to_path_buf(),
            out_dir: tmp_cw.path().join("out"),
            lib_name: "chacha_word".to_owned(),
            verify_tv: false,
            cargo_directives: false,
            fn_filter: vec!["chacha_word_round".to_owned()],
        });
        let rep_cw = emit_whole_module_archive(&cfg_cw).expect("chacha_word_round whole-module");
        assert!(rep_cw.calls_eliminated >= 8);
        assert!(rep_cw.tcb_verified);
    }
    let image_src = Path::new("/tmp/zero_v048_whole_prog_benches/image_pipe/src/kernels.rs");
    if image_src.exists() {
        let tmp_img = TempDir::new("image_pipe_honest");
        let cfg_img = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
            src: image_src.to_path_buf(),
            out_dir: tmp_img.path().join("out"),
            lib_name: "image_pipe_honest".to_owned(),
            verify_tv: false,
            cargo_directives: false,
            fn_filter: Vec::new(),
        });
        match emit_whole_module_archive(&cfg_img) {
            Ok(rep) => assert!(rep.tcb_verified),
            Err(e) => assert!(
                e.contains("register spill") && !e.contains("unresolved HostEffect"),
                "must report honest RegisterSpill instead of HostEffect masking, got: {e}"
            ),
        }
    }
}

#[test]
fn mir_host_effect_call_preserves_four_scalar_tuple_args() {
    let mir_src = "\
fn call_quad(_1: (u32, u32, u32, u32)) -> u32 {\n\
    let mut _0: u32;\n\
    bb0: {\n\
        _0 = qr_mix_4(move _1) -> [return: bb1, unwind continue];\n\
    }\n\
    bb1: {\n\
        return;\n\
    }\n\
}\n";
    let m = parse_mir_module_permissive(mir_src).expect("parse quad HostEffect MIR");
    let fx = m.functions[0]
        .nodes
        .iter()
        .find_map(|n| match &n.op {
            Op::HostEffect { args, .. } => Some(args.clone()),
            _ => None,
        })
        .expect("HostEffect call node");
    assert_eq!(fx.len(), 4, "must preserve all 4 scalar tuple args");
}

#[test]
fn mir_purity_fingerprint_stays_pure_while_print_and_atomic_fail_closed() {
    let host_args_len = |callee: &str, extra_local_name: Option<&str>| -> usize {
        let local_def = if let Some(local_name) = extra_local_name {
            let mut body = String::from(
                "    let mut _0: u32;\n\
                 bb0: {\n\
                     _0 = const 1_u32;\n\
                     goto -> bb1;\n\
                 }\n",
            );
            for idx in 1..25 {
                body.push_str(&format!("bb{idx}: {{\n    goto -> bb{};\n}}\n", idx + 1));
            }
            body.push_str("bb25: {\n    return;\n}\n");
            format!("fn {local_name}(_1: (f64, u32, u32, u32)) -> u32 {{\n{body}}}\n")
        } else {
            String::new()
        };
        let mir_src = format!(
            "{local_def}\
             fn caller(_1: (f64, u32, u32, u32)) -> u32 {{\n\
             let mut _0: u32;\n\
             bb0: {{\n\
                 _0 = {callee}(move _1) -> [return: bb1, unwind continue];\n\
             }}\n\
             bb1: {{\n\
                 return;\n\
             }}\n\
             }}\n"
        );
        let m = parse_mir_module_permissive(&mir_src).expect("parse MIR call");
        let caller = m
            .functions
            .iter()
            .find(|f| f.name == "caller")
            .expect("caller fn");
        caller
            .nodes
            .iter()
            .find_map(|n| match &n.op {
                Op::HostEffect { args, .. } => Some(args.len()),
                _ => None,
            })
            .expect("HostEffect node")
    };

    // Pure helpers containing "print" substring must preserve all 4 args (including f64),
    // both standalone and when indexed as an in-module callee (>24 blocks -> HostEffect path).
    assert_eq!(host_args_len("fingerprint_u32", None), 4);
    assert_eq!(host_args_len("sprint_step", None), 4);
    assert_eq!(
        host_args_len("my_mod::fingerprint_u32", Some("my_mod::fingerprint_u32")),
        4
    );

    // Real host I/O (even if local `_print` exists) and core::sync::atomic must fail closed
    // as ImpureHostEffect (drop f64 + cap <=2).
    assert_eq!(host_args_len("std::io::_print", Some("_print")), 2);
    assert_eq!(
        host_args_len("core::sync::atomic::AtomicU32::load", None),
        2
    );
    assert_eq!(host_args_len("core::sync::atomic::fence", None), 2);

    // End-to-end Rust whole-module counterfactual: fingerprint_u32 + sprint_step stay pure,
    // while println! (std::io::_print) and core::sync::atomic fail closed.
    let pure_src = "\
pub fn sprint_step(x: u32) -> u32 { ((x << 7u32) | (x >> 25u32)) ^ 0x9e3779b9u32 }\n\
pub fn fingerprint_u32(a: u32, b: u32, c: u32, d: u32) -> u32 {\n\
    sprint_step(a.wrapping_add(b)) ^ sprint_step(c.wrapping_add(d))\n\
}\n\
/// @zero\n\
pub fn hash_entry(a: u32, b: u32, c: u32, d: u32) -> u32 {\n\
    fingerprint_u32(a, b, c, d)\n\
}\n";
    let tmp_pure = TempDir::new("fingerprint_pure");
    let src_pure = tmp_pure.path().join("lib.rs");
    fs::write(&src_pure, pure_src).expect("write pure_src");
    let cfg_pure = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_pure,
        out_dir: tmp_pure.path().join("out"),
        lib_name: "fingerprint_pure".to_owned(),
        verify_tv: false,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });
    let rep_pure = emit_whole_module_archive(&cfg_pure).expect("fingerprint_u32 must stay pure");
    assert!(rep_pure.tcb_verified);
    assert!(rep_pure.calls_eliminated > 0);

    for (tag, bad_fn) in [
        (
            "io_print",
            "pub fn sprint_step(x: u32) -> u32 { println!(\"{}\", x); (x << 7u32) | (x >> 25u32) }",
        ),
        (
            "sync_atomic",
            "pub fn sprint_step(x: u32) -> u32 { let a = core::sync::atomic::AtomicU32::new(x); a.load(core::sync::atomic::Ordering::Relaxed) }",
        ),
    ] {
        let bad_src = pure_src.replace(
            "pub fn sprint_step(x: u32) -> u32 { ((x << 7u32) | (x >> 25u32)) ^ 0x9e3779b9u32 }",
            bad_fn,
        );
        let tmp_bad = TempDir::new(tag);
        let src_bad = tmp_bad.path().join("lib.rs");
        fs::write(&src_bad, bad_src).expect("write bad_src");
        let cfg_bad = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
            src: src_bad,
            out_dir: tmp_bad.path().join("out"),
            lib_name: format!("fp_{tag}"),
            verify_tv: false,
            cargo_directives: false,
            fn_filter: vec!["hash_entry".to_owned()],
        });
        let res = emit_whole_module_archive(&cfg_bad);
        assert!(res.is_err(), "{tag} must fail closed as impure");
    }
}
