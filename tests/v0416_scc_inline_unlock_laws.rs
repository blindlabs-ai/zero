#![forbid(unsafe_code)]

//! Gate `v0.4.16` Lane C2 (`scc_inline` Dead/Detached Callee Node Unlock) Laws:
//! 1. Reproduces `scc_inline unmapped callee node 4` with dead/detached/pruned nodes
//!    in `callee.nodes` (including unreachable-region `RegionArg` and `Op::MemInit`),
//!    inlined bottom-up across a depth-2 multi-callee `Theta` loop (`enc`/`dec` style).
//! 2. Verifies `validate()`, TCB `check_rewrites()`, Z3 `witness_bisim` (`UNSAT`),
//!    `ET_EXEC` SplitMix64 `0-ULP` differential parity, and counterfactual 1-byte
//!    `.text` mutation (`Counterexample`, `assert_ne!`).
//! 3. End-to-end MIR multi-callee loop inlining (`enc`/`dec` helpers in a loop).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::ExecSpec;
use zero::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
};
use zero::fe::parse_mir_module_permissive;
use zero::ir::host_effect::fnv1a_u16;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, HostOracle, Op, RegionKind,
    RvsdgModule, ValueDomain, ZeroStubOracle,
};
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::verify_function;
use zero::tcb::check_rewrites;
use zero::tv::TvVerdict;
use zero::tv::bisim::ops::patch_elf64_rel_text_byte;
use zero::tv::witness_bisim::{emit_untrusted_witness, verify_with_witness};

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn add_buf_param(
    f: &mut Function,
    name: &str,
    access: BufAccess,
    elem_ty: ElemTy,
    alias_group: u16,
) -> u8 {
    let bid = f.add_buf(BufDecl {
        id: 0,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: Some(8),
        domain: elem_ty.natural_domain(),
        pre_init: true,
        alias_group,
    });
    let _p = f.add_param(name, ElemTy::Ptr, ValueDomain::top());
    if let Some(last) = f.params.last_mut() {
        last.buf = Some(bid);
    }
    bid
}

/// Depth-0 callee `enc_stage(x: u32) -> u32` with dead/detached nodes at indices >= 4
/// (including a pruned pure node, a detached `MemInit`, and an unreachable subregion arg).
fn build_enc_stage_with_detached_nodes() -> Function {
    let mut f = Function::new("enc_stage");
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let _m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let k1 = f.push_node(root, ElemTy::U32, Op::ConstInt(1));
    let k5 = f.push_node(root, ElemTy::U32, Op::ConstInt(5));

    // Node 4: dead/pruned pure Add removed from `root.nodes`, leaving `nodes[4]` detached.
    let dead_4 = f.push_node(root, ElemTy::U32, Op::Add(x, k1));
    assert_eq!(dead_4, 4);
    f.regions[root].nodes.retain(|&id| id != dead_4);

    // Node 5: detached `MemInit` removed from `root.nodes`.
    let dead_mem = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    f.regions[root].nodes.retain(|&id| id != dead_mem);

    // Unreachable region with an unreachable `RegionArg`.
    let dead_reg = f.new_region(root, RegionKind::Root);
    let _dead_reg_arg = f.add_region_arg(dead_reg, ElemTy::U32, None);

    let live_xor = f.push_node(root, ElemTy::U32, Op::BitXor(x, k5));
    let live_add = f.push_node(root, ElemTy::U32, Op::Add(live_xor, k1));
    f.set_results(root, vec![live_add]);
    f.validate().expect("valid enc_stage with detached nodes");
    f
}

/// Depth-1 callee `dec_stage(x: u32) -> u32` calling `enc_stage`, plus its own detached node.
fn build_dec_stage_with_detached_node() -> Function {
    let mut f = Function::new("dec_stage");
    f.return_tys = vec![ElemTy::U32];
    let root = f.root_region;
    let x = f.add_param(
        "x",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );
    let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let k3 = f.push_node(root, ElemTy::U32, Op::ConstInt(3));
    let dead_node = f.push_node(root, ElemTy::U32, Op::Add(x, k3));
    f.regions[root].nodes.retain(|&id| id != dead_node);

    let call = f.push_node(
        root,
        ElemTy::U32,
        Op::HostEffect {
            mem: m0,
            op_tag: fnv1a_u16("enc_stage"),
            args: vec![x],
        },
    );
    let out = f.push_node(root, ElemTy::U32, Op::Add(call, k3));
    f.set_results(root, vec![out]);
    f.validate().expect("valid dec_stage");
    f
}

/// Multi-callee loop calling both `enc_stage` and `dec_stage` inside a `Theta`.
fn build_multi_callee_loop_caller() -> Function {
    let mut f = Function::new("block_loop_kernel");
    f.return_tys = vec![ElemTy::U32];
    let out_buf = add_buf_param(&mut f, "out", BufAccess::MutNoAlias, ElemTy::U32, 1);
    let in_buf = add_buf_param(&mut f, "inp", BufAccess::ReadOnly, ElemTy::U32, 0);
    let seed = f.add_param(
        "seed",
        ElemTy::U32,
        ValueDomain::range(0, i128::from(u32::MAX)),
    );

    let root = f.root_region;
    let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(root, ElemTy::U64, Op::ConstInt(0));
    let c8 = f.push_node(root, ElemTy::U64, Op::ConstInt(8));

    let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
    let bi = f.add_region_arg(body, ElemTy::U64, None);
    let bn = f.add_region_arg(body, ElemTy::U64, None);
    let bacc = f.add_region_arg(body, ElemTy::U32, None);
    let bmem = f.add_region_arg(body, ElemTy::MemToken, None);

    let ld = f.push_node(
        body,
        ElemTy::U32,
        Op::Load {
            mem: bmem,
            buf: in_buf,
            idx: bi,
        },
    );
    let c_enc = f.push_node(
        body,
        ElemTy::U32,
        Op::HostEffect {
            mem: bmem,
            op_tag: fnv1a_u16("enc_stage"),
            args: vec![ld],
        },
    );
    let c_dec = f.push_node(
        body,
        ElemTy::U32,
        Op::HostEffect {
            mem: bmem,
            op_tag: fnv1a_u16("dec_stage"),
            args: vec![c_enc],
        },
    );
    let sum = f.push_node(body, ElemTy::U32, Op::Add(bacc, c_dec));
    let st = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: bmem,
            buf: out_buf,
            idx: bi,
            val: sum,
        },
    );
    let one = f.push_node(body, ElemTy::U64, Op::ConstInt(1));
    let next_i = f.push_node(body, ElemTy::U64, Op::Add(bi, one));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next_i, bn));
    f.set_results(body, vec![cont, next_i, bn, sum, st]);

    let theta = f.push_node(
        root,
        ElemTy::U64,
        Op::Theta {
            inputs: vec![c0, c8, seed, mem0],
            body,
            output_tys: vec![ElemTy::U64, ElemTy::U64, ElemTy::U32, ElemTy::MemToken],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let res_sum = f.push_node(
        root,
        ElemTy::U32,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    let _res_mem = f.push_node(
        root,
        ElemTy::MemToken,
        Op::Project {
            owner: theta,
            index: 3,
        },
    );
    f.set_results(root, vec![res_sum]);
    f.validate().expect("valid block_loop_kernel");
    f
}

struct StageOracle;

impl HostOracle for StageOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        let x = args[0] as u32;
        if op_tag == fnv1a_u16("enc_stage") {
            i64::from((x ^ 5).wrapping_add(1))
        } else if op_tag == fnv1a_u16("dec_stage") {
            let e = (x ^ 5).wrapping_add(1);
            i64::from(e.wrapping_add(3))
        } else {
            0
        }
    }
}

#[test]
fn law1_dead_detached_callee_node_4_unblocked_and_bisim_et_exec_verified() {
    let in_mod = RvsdgModule {
        name: "c2_detached_node_law".to_owned(),
        functions: vec![
            build_enc_stage_with_detached_nodes(),
            build_dec_stage_with_detached_node(),
            build_multi_callee_loop_caller(),
        ],
        entry: 2,
    };

    let mut opt_mod = in_mod.clone();
    let witness = inline_pure_dag(&mut opt_mod, 2, InlineBudget::default())
        .expect("scc_inline must handle dead/detached callee nodes");
    assert!(witness.calls_eliminated >= 3, "expected all sites inlined");
    assert_eq!(witness.max_depth_used, 2);
    opt_mod.validate().expect("post-inline module valid");

    let entry_opt = &opt_mod.functions[2];
    assert!(
        !entry_opt
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "all HostEffect calls dissolved"
    );

    let pre_fix = verify_function(&in_mod.functions[2]).expect("pre verify_function");
    check_rewrites(&in_mod, &opt_mod, &pre_fix.witness, &witness.trace)
        .expect("TCB check_rewrites must pass on detached-node inline");

    let obj_bundle = compile_and_verify_function(
        entry_opt,
        ArchProfile::X86_64Avx2,
        &CompileTarget::X86Object,
    )
    .expect("compile_and_verify_function X86Object");
    let CertifiedArtifact::X86Object(compiled) = &obj_bundle.artifact else {
        panic!("expected X86Object");
    };
    let w = emit_untrusted_witness(
        &obj_bundle.opt.optimized.func,
        &obj_bundle.lowered,
        &compiled.witness,
    )
    .expect("emit_untrusted_witness");
    let tv = verify_with_witness(
        &obj_bundle.opt.optimized.func,
        &compiled.elf_bytes,
        &w,
        15_000,
    )
    .expect("verify_with_witness");
    assert_eq!(tv.verdict, TvVerdict::ProvenEquivalent);

    // Counterfactual: 1-byte .text mutation must return Counterexample (assert_ne!).
    let mut found_cex = false;
    'scan: for pos in 0..compiled.witness.layout.code_len {
        let orig = compiled.code_bytes[pos];
        if (0x40..=0x4f).contains(&orig) {
            continue;
        }
        for delta in [0x01u8, 0x08, 0x10] {
            let new_byte = orig ^ delta;
            if let Ok(mut_elf) = patch_elf64_rel_text_byte(&compiled.elf_bytes, pos, orig, new_byte)
                && let Ok(mut_tv) =
                    verify_with_witness(&obj_bundle.opt.optimized.func, &mut_elf, &w, 10_000)
                && matches!(mut_tv.verdict, TvVerdict::Counterexample(_))
            {
                assert_ne!(tv.verdict, mut_tv.verdict);
                found_cex = true;
                break 'scan;
            }
        }
    }
    assert!(
        found_cex,
        "1-byte .text mutation must trigger Counterexample"
    );

    // SplitMix64 ET_EXEC 0-ULP differential parity + counterfactual input sensitivity.
    let mut rng = 0xC204_1600_DEAD_BEEFu64;
    let mut prev_exec = None;
    for iter in 0..6 {
        let seed = (splitmix64(&mut rng) & 0xFFFF_FFFF) as i64;
        let in_words: Vec<u32> = (0..8).map(|_| splitmix64(&mut rng) as u32).collect();
        let in_i64: Vec<i64> = in_words.iter().map(|&v| i64::from(v)).collect();
        let mut orig_bufs = vec![vec![0i64; 8], in_i64.clone()];
        let mut opt_bufs = vec![vec![0i64; 8], in_i64];
        let orig_res = in_mod.functions[2]
            .eval_with_host(&[seed], &mut orig_bufs, &mut StageOracle)
            .expect("eval orig");
        let opt_res = entry_opt
            .eval_with_host(&[seed], &mut opt_bufs, &mut ZeroStubOracle)
            .expect("eval opt");
        assert_eq!(orig_res, opt_res);
        assert_eq!(orig_bufs[0], opt_bufs[0]);

        let in_bytes: Vec<u8> = in_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let spec = ExecSpec {
            buf_inputs: vec![vec![0u8; 32], in_bytes],
            scalar_args: vec![seed],
            primary_out_buf: Some(0),
            bench_iters: 1,
            exit_checksum: false,
            batch_blocks: 1,
        };
        let exec_bundle = compile_and_verify_function(
            entry_opt,
            ArchProfile::X86_64Avx2,
            &CompileTarget::X86Exec(spec),
        )
        .expect("compile X86Exec");
        let CertifiedArtifact::X86Exec(exec) = &exec_bundle.artifact else {
            panic!("expected X86Exec");
        };
        let (out_bytes, _) = run_elf_exec_atomic(&format!("c2_detached_{iter}"), &exec.elf_bytes)
            .expect("run_elf_exec_atomic");
        assert!(out_bytes.len() >= 32);
        let exec_words: Vec<i64> = (0..8)
            .map(|k| {
                i64::from(u32::from_le_bytes(
                    out_bytes[k * 4..(k + 1) * 4].try_into().unwrap(),
                ))
            })
            .collect();
        assert_eq!(exec_words, orig_bufs[0], "ET_EXEC 0-ULP buffer parity");
        if let Some(prev) = prev_exec {
            assert_ne!(
                prev, exec_words,
                "SplitMix64 counterfactual input sensitivity"
            );
        }
        prev_exec = Some(exec_words);
    }
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("zero_v0416_c2_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn law2_mir_multi_callee_loop_inline_parity_and_bisim() {
    let src = r#"
pub fn enc_step(x: u32) -> u32 {
    let y = x ^ 0x5Au32;
    let _unused = x.wrapping_add(11);
    y.wrapping_add(3)
}

pub fn dec_step(x: u32) -> u32 {
    enc_step(x).wrapping_mul(3)
}

pub fn codec_loop(src: &[u32], dst: &mut [u32], seed: u32) -> u32 {
    let mut acc = seed;
    let mut i = 0usize;
    while i < src.len() && i < dst.len() {
        let e = enc_step(src[i]);
        let d = dec_step(e);
        acc = acc.wrapping_add(d);
        dst[i] = acc;
        i += 1;
    }
    acc
}
"#;
    let tmp = TempDir::new("mir_codec");
    let rs_path = tmp.path.join("lib.rs");
    let mir_path = tmp.path.join("lib.mir");
    fs::write(&rs_path, src).expect("write lib.rs");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            "c2_mir_codec",
            "--edition",
            "2024",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-A",
            "warnings",
        ])
        .arg("-o")
        .arg(&mir_path)
        .arg(&rs_path)
        .output()
        .expect("spawn rustc");
    assert!(out.status.success(), "rustc --emit=mir failed");
    let mir_text = fs::read_to_string(&mir_path).expect("read lib.mir");
    let mut fns = Vec::new();
    let lines: Vec<&str> = mir_text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        if lines[i].trim_start().starts_with("fn ") {
            let start = i;
            let mut depth = 0isize;
            let mut seen = false;
            while i < lines.len() {
                for b in lines[i].bytes() {
                    if b == b'{' {
                        depth += 1;
                        seen = true;
                    } else if b == b'}' {
                        depth -= 1;
                    }
                }
                i += 1;
                if seen && depth <= 0 {
                    break;
                }
            }
            let chunk = lines[start..i].join("\n");
            let m = parse_mir_module_permissive(&chunk).expect("parse MIR chunk");
            fns.extend(m.functions);
        } else {
            i += 1;
        }
    }
    let loop_fid = fns
        .iter()
        .position(|f| f.name.ends_with("codec_loop"))
        .expect("codec_loop fid");
    let mut rmod = RvsdgModule {
        name: "c2_mir_codec".to_owned(),
        functions: fns,
        entry: loop_fid,
    };
    let orig_mod = rmod.clone();
    let witness = inline_pure_dag(&mut rmod, loop_fid, InlineBudget::default())
        .expect("inline_pure_dag on MIR multi-callee loop");
    let fn_summary: Vec<String> = orig_mod
        .functions
        .iter()
        .map(|f| {
            let hfx = f
                .nodes
                .iter()
                .filter(|n| matches!(n.op, Op::HostEffect { .. }))
                .count();
            format!("{}(nodes={},hfx={hfx})", f.name, f.nodes.len())
        })
        .collect();
    assert!(
        witness.calls_eliminated >= 2,
        "expected >=2 calls_eliminated, got {} (fns={fn_summary:?})",
        witness.calls_eliminated
    );
    let opt_fn = &rmod.functions[loop_fid];
    assert!(
        !opt_fn
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. })),
        "MIR multi-callee loop must dissolve all HostEffect calls"
    );

    let pre_fix = verify_function(&orig_mod.functions[loop_fid]).expect("pre_fix");
    check_rewrites(&orig_mod, &rmod, &pre_fix.witness, &witness.trace)
        .expect("TCB check_rewrites on MIR multi-callee loop");

    let bundle =
        compile_and_verify_function(opt_fn, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)
            .expect("compile_and_verify_function");
    let CertifiedArtifact::X86Object(c) = &bundle.artifact else {
        panic!("expected X86Object");
    };
    let w = emit_untrusted_witness(&bundle.opt.optimized.func, &bundle.lowered, &c.witness)
        .expect("emit witness");
    let tv = verify_with_witness(&bundle.opt.optimized.func, &c.elf_bytes, &w, 15_000)
        .expect("verify_with_witness");
    assert_eq!(tv.verdict, TvVerdict::ProvenEquivalent);
}
