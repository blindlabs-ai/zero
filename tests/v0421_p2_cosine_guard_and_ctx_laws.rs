#![forbid(unsafe_code)]

//! Lane P2 (`v0.4.21`) Cosine Guard Elision & `ctx::patch_branch_target` Laws:
//! - Law 1: Real Qdrant `cosine_similarity_bytes` (`rustc --emit=mir` ->
//!   `prep_like_whole_module` -> `factor_post_epilogue`) unwraps lossless
//!   `I32 -> U32 -> I32` casts around `Project(theta, 0..2)` in `cont_reg_id`,
//!   eliding the 14-insn zero-trip prologue guard (`0 push rbx`, `0 BranchIf` in
//!   `blk 0`), plus negative counterfactuals (`assert_ne!`) for truncating
//!   `I32 -> I16 -> I32` casts and impure `HostEffect` in `cont_reg_id` /
//!   `post_exit_gammas`.
//! - Law 2: End-to-end `LoweredOp` / `MachineOp` branch-target witness parity
//!   across `BranchIf`, `CmpBranch`, and `Jump` (`Cosine3U8I32` standard +
//!   `signed_cmp` + guarded `WidenMulU8I32`).
//! - Law 3: Live `ET_EXEC` 0-ULP parity across `d = 0, 1, 4, 15, 16, 31, 32, 35,
//!   128, 1536`, asymmetric `(0, 5)` / `(5, 0)`, and negative signed len.
//! - Law 4: Real Qdrant Z3 `QF_BV` emitted-byte `ProvenEquivalent` (`< 30s`) +
//!   1-byte `.text` mutant kill (`Counterexample`).

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::packed_base_reg_map;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, LoweredOp, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::cli::cargo_wrap::epilogue::factor_post_epilogue;
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Lt, Ult};
use zero::ir::ElemTy::{Bool, I16, I32, I64, MemToken, Ptr, U8, U32, U64};
use zero::ir::{
    ArchProfile, BufDecl, ElemTy, Function, MachineOp, MachineOperand, NodeId, Op, RegionId,
    RegionKind, RvsdgModule, ValueDomain,
};
use zero::monoid::{TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn prep_like_whole_module(orig_mod: &RvsdgModule, fid: usize) -> Function {
    let budget = InlineBudget {
        max_callee_nodes: 256,
        max_depth: 4,
        max_module_growth: 65536 / 16,
        ..InlineBudget::default()
    };
    let mut work_mod = orig_mod.clone();
    work_mod.entry = fid;
    let _ = inline_pure_dag(&mut work_mod, fid, budget).expect("inline_pure_dag");
    let mut cur_fn = work_mod.functions[fid].clone();
    chordal_ra::apply_pre_ra_collapse(&mut cur_fn, None, None);
    collapse_pure_gammas_and_hoist_bounds(&mut cur_fn);
    let elab = elaborate_function_with_config(&cur_fn, ElabConfig::default()).expect("elab");
    if elab.func != cur_fn {
        cur_fn = elab.func;
    }
    chordal_ra::apply_pre_ra_collapse(&mut cur_fn, None, None);
    cur_fn
}

fn build_real_qdrant_cosine_f_int(tag: &str) -> Function {
    let src = r#"#![forbid(unsafe_code)]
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

    dot_product as f32 / (norm1 as f32 * norm2 as f32).sqrt()
}
"#;
    let root = std::env::temp_dir().join(format!("zero_p2_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("mkdir");
    let _guard = TempDirGuard(root.clone());
    let lib_rs = root.join("lib.rs");
    let mir_path = root.join("lib.mir");
    fs::write(&lib_rs, src).expect("write lib.rs");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            "qdiag",
            "--edition",
            "2021",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-A",
            "warnings",
            "-o",
            mir_path.to_str().expect("mir_path"),
            lib_rs.to_str().expect("lib_rs"),
        ])
        .output()
        .expect("rustc --emit=mir");
    assert!(
        out.status.success(),
        "rustc failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mir_text = fs::read_to_string(&mir_path).expect("read mir");
    let pairs = parse_mir_crate_text(&mir_text).expect("parse mir");
    let fid = pairs
        .iter()
        .position(|(n, _)| n == "cosine_similarity_bytes")
        .expect("find cosine_similarity_bytes");
    let orig_mod = RvsdgModule {
        name: "qdiag".to_owned(),
        functions: pairs.into_iter().map(|(_, f)| f).collect(),
        entry: 0,
    };
    let cur_fn = prep_like_whole_module(&orig_mod, fid);
    let factored = factor_post_epilogue(&cur_fn).expect("factor_post_epilogue");
    factored.f_int
}

fn check_clean_machine_code(tag: &str, low: &LoweredFunction, obj: &CompiledX86) {
    assert!(
        low.reg_map.peak_gprs <= 8,
        "{tag}: peak_gprs={} > 8",
        low.reg_map.peak_gprs
    );
    assert!(
        low.reg_map.callee_saved.is_empty(),
        "{tag}: callee_saved={:?} must be empty",
        low.reg_map.callee_saved
    );
    assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
    assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
    let path = std::env::temp_dir().join(format!("zero_p2_{tag}_{}.o", std::process::id()));
    fs::write(&path, &obj.elf_bytes).expect("write obj");
    let stop_arg = format!("--stop-address=0x{:x}", obj.code_bytes.len());
    let out = Command::new("objdump")
        .args(["-d", "-M", "intel", &stop_arg])
        .arg(&path)
        .output()
        .expect("objdump");
    let _ = fs::remove_file(&path);
    assert!(out.status.success(), "objdump failed on {tag}");
    let dis = String::from_utf8_lossy(&out.stdout);
    assert!(!dis.contains("(bad)"), "objdump (bad) on {tag}:\n{dis}");
    for line in dis.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some((_, insn)) = lower.rsplit_once('\t') {
            let insn = insn.trim();
            assert!(!insn.starts_with("push "), "{tag}: push found: `{insn}`");
            assert!(!insn.starts_with("pop "), "{tag}: pop found: `{insn}`");
            assert!(!insn.contains("rbx"), "{tag}: rbx found: `{insn}`");
            assert!(!insn.contains("rsp"), "{tag}: rsp found: `{insn}`");
            assert!(!insn.contains("[rbp"), "{tag}: rbp mem found: `{insn}`");
            assert!(
                !insn.starts_with("vpmulld"),
                "{tag}: vpmulld found: `{insn}`"
            );
        }
    }
}

fn has_avx2_load_extend(low: &LoweredFunction) -> bool {
    low.blocks.iter().any(|b| {
        b.instrs
            .iter()
            .any(|ins| matches!(ins.op, LoweredOp::LoadExtend { .. }))
    })
}

fn blk0_has_branch_if(low: &LoweredFunction) -> bool {
    low.blocks[0]
        .instrs
        .iter()
        .any(|ins| matches!(ins.op, LoweredOp::BranchIf { .. }))
}

fn assert_branch_witness_lockstep(tag: &str, low: &LoweredFunction) {
    let n_blks = low.blocks.len();
    for (bi, blk) in low.blocks.iter().enumerate() {
        for (ii, ins) in blk.instrs.iter().enumerate() {
            match (&ins.op, &ins.witness_op) {
                (
                    LoweredOp::BranchIf { target_block, .. },
                    MachineOp::BranchIf {
                        target_block: wt, ..
                    },
                )
                | (
                    LoweredOp::CmpBranch { target_block, .. },
                    MachineOp::CmpBranch {
                        target_block: wt, ..
                    },
                )
                | (LoweredOp::Jump { target_block }, MachineOp::Jump { target_block: wt }) => {
                    assert_eq!(
                        target_block, wt,
                        "{tag} blk {bi} ins {ii}: op/witness_op target_block mismatch"
                    );
                    assert!(
                        *target_block < n_blks,
                        "{tag} blk {bi} ins {ii}: target_block {target_block} >= {n_blks}"
                    );
                }
                (LoweredOp::BranchIf { .. }, w)
                | (LoweredOp::CmpBranch { .. }, w)
                | (LoweredOp::Jump { .. }, w) => {
                    panic!("{tag} blk {bi} ins {ii}: branch op has non-branch witness {w:?}");
                }
                _ => {}
            }
        }
    }
}

fn ref_cosine3(a: &[u8], b: &[u8]) -> (i32, i32, i32) {
    let n = a.len().min(b.len());
    let (mut dot, mut n1, mut n2) = (0i32, 0i32, 0i32);
    for k in 0..n {
        let x = i32::from(a[k]);
        let y = i32::from(b[k]);
        dot = dot.wrapping_add(x.wrapping_mul(y));
        n1 = n1.wrapping_add(x.wrapping_mul(x));
        n2 = n2.wrapping_add(y.wrapping_mul(y));
    }
    (dot, n1, n2)
}

fn exec_packed_cos3(tag: &str, low: &LoweredFunction, spec: &ExecSpec) -> (i32, i32, i32) {
    let exe = compile_x86_64_exec(low, spec).unwrap_or_else(|e| panic!("{tag}: exec build: {e:?}"));
    let out = run_live_elf_exec(tag, &exe.elf_bytes);
    let rax = u64::from_le_bytes(out[0..8].try_into().expect("8-byte rax"));
    let rdx = i32::from_le_bytes(out[8..12].try_into().expect("4-byte rdx"));
    ((rax as u32) as i32, ((rax >> 32) as u32) as i32, rdx)
}

fn gen_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| (splitmix64(&mut s) & 0xFF) as u8)
        .collect()
}

fn add_buf(
    f: &mut Function,
    name: &str,
    access: zero::ir::BufAccess,
    elem_ty: ElemTy,
    static_len: Option<usize>,
) -> u8 {
    let id = f.bufs.len() as u8;
    f.add_buf(BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: id as u16,
    });
    let _ = f.add_param(name, Ptr, ValueDomain::top());
    f.params.last_mut().expect("buf param").buf = Some(id);
    id
}

fn build_cosine3_signed_cast_wrapped(name: &str) -> Function {
    let mut f = Function::new(name);
    let root = f.root_region;
    let ba = add_buf(&mut f, "a", ReadOnly, U8, None);
    let bb = add_buf(&mut f, "b", ReadOnly, U8, None);
    let n = f.add_param("n", I64, ValueDomain::top());
    let mem = f.add_param("mem", MemToken, ValueDomain::top());
    let la = f.push_node(root, U64, Op::SliceLen(ba));
    let lb = f.push_node(root, U64, Op::SliceLen(bb));
    let smin = f.push_node(root, U64, Op::Min(la, lb));
    let slim = f.push_node(
        root,
        I64,
        Op::Cast {
            val: smin,
            to: I64,
            signed: false,
        },
    );
    let c0_i64 = f.push_node(root, I64, Op::ConstInt(0));
    let c0_i32 = f.push_node(root, I32, Op::ConstInt(0));
    let cn = f.push_node(root, Bool, Op::Cmp(Lt, c0_i64, n));
    let cs = f.push_node(root, Bool, Op::Cmp(Lt, c0_i64, slim));
    let pred = f.push_node(root, Bool, Op::BitAnd(cn, cs));

    let tys = [I64, I32, I32, I32, MemToken];
    let br_skip = f.new_region(
        root,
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
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let run_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_run, t, None))
        .collect();

    let tb = f.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let targs: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    let (ti, tdot, tn1, tn2, tmem) = (targs[0], targs[1], targs[2], targs[3], targs[4]);
    let xa = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: ba,
            idx: ti,
            mem: tmem,
        },
    );
    let xb = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: bb,
            idx: ti,
            mem: tmem,
        },
    );
    let ca = f.push_node(
        tb,
        I32,
        Op::Cast {
            val: xa,
            to: I32,
            signed: false,
        },
    );
    let cb = f.push_node(
        tb,
        I32,
        Op::Cast {
            val: xb,
            to: I32,
            signed: false,
        },
    );
    let prod = f.push_node(tb, I32, Op::Mul(ca, cb));
    let sqa = f.push_node(tb, I32, Op::Mul(ca, ca));
    let sqb = f.push_node(tb, I32, Op::Mul(cb, cb));
    let ndot = f.push_node(tb, I32, Op::Add(tdot, prod));
    let nn1 = f.push_node(tb, I32, Op::Add(tn1, sqa));
    let nn2 = f.push_node(tb, I32, Op::Add(tn2, sqb));
    let c1 = f.push_node(tb, I64, Op::ConstInt(1));
    let ni = f.push_node(tb, I64, Op::Add(ti, c1));
    let lt_n = f.push_node(tb, Bool, Op::Cmp(Lt, ni, n));
    let lt_s = f.push_node(tb, Bool, Op::Cmp(Lt, ni, slim));
    let cont = f.push_node(tb, Bool, Op::BitAnd(lt_n, lt_s));
    f.set_results(tb, vec![cont, ni, ndot, nn1, nn2, tmem]);

    let th = f.push_node(
        br_run,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: run_args,
            output_tys: tys.to_vec(),
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };

    // Wrap Project(theta, 1..=3) in I32 -> U32 -> I32 like real rustc MIR.
    let mut wrapped = Vec::with_capacity(3);
    for slot in 1..=3 {
        let p = f.push_node(
            br_run,
            I32,
            Op::Project {
                owner: th,
                index: slot,
            },
        );
        let u = f.push_node(
            br_run,
            U32,
            Op::Cast {
                val: p,
                to: U32,
                signed: false,
            },
        );
        let i = f.push_node(
            br_run,
            I32,
            Op::Cast {
                val: u,
                to: I32,
                signed: false,
            },
        );
        wrapped.push(i);
    }
    let th_i = f.push_node(
        br_run,
        I64,
        Op::Project {
            owner: th,
            index: 0,
        },
    );
    let th_m = f.push_node(
        br_run,
        MemToken,
        Op::Project {
            owner: th,
            index: 4,
        },
    );
    f.set_results(br_run, vec![th_i, wrapped[0], wrapped[1], wrapped[2], th_m]);

    let g = f.push_node(
        root,
        I64,
        Op::Gamma {
            pred,
            inputs: vec![c0_i64, c0_i32, c0_i32, c0_i32, mem],
            branches: vec![br_skip, br_run],
            output_tys: tys.to_vec(),
        },
    );
    let p_dot = f.push_node(root, I32, Op::Project { owner: g, index: 1 });
    let p_n1 = f.push_node(root, I32, Op::Project { owner: g, index: 2 });
    let p_n2 = f.push_node(root, I32, Op::Project { owner: g, index: 3 });
    let u_dot = f.push_node(
        root,
        U32,
        Op::Cast {
            val: p_dot,
            to: U32,
            signed: false,
        },
    );
    let u64_dot = f.push_node(
        root,
        U64,
        Op::Cast {
            val: u_dot,
            to: U64,
            signed: false,
        },
    );
    let u_n1 = f.push_node(
        root,
        U32,
        Op::Cast {
            val: p_n1,
            to: U32,
            signed: false,
        },
    );
    let u64_n1 = f.push_node(
        root,
        U64,
        Op::Cast {
            val: u_n1,
            to: U64,
            signed: false,
        },
    );
    let sh = f.push_node(root, U64, Op::ConstInt(32));
    let hi = f.push_node(root, U64, Op::Shl(u64_n1, sh));
    let pack = f.push_node(root, U64, Op::BitOr(u64_dot, hi));
    f.set_results(root, vec![pack, p_n2]);
    f.return_tys = vec![U64, I32];
    f.validate().expect("signed cast-wrapped IR validates");
    f
}

fn build_widen_mul_guarded_ir(name: &str, early_init: i64) -> Function {
    let mut f = Function::new(name);
    let root = f.root_region;
    let ba = add_buf(&mut f, "a", ReadOnly, U8, None);
    let bb = add_buf(&mut f, "b", ReadOnly, U8, None);
    let mem = f.add_param("mem", MemToken, ValueDomain::top());
    let la = f.push_node(root, U64, Op::SliceLen(ba));
    let lb = f.push_node(root, U64, Op::SliceLen(bb));
    let smin = f.push_node(root, U64, Op::Min(la, lb));
    let c0_u64 = f.push_node(root, U64, Op::ConstInt(0));
    let c0_i32 = f.push_node(root, I32, Op::ConstInt(0));
    let pred = f.push_node(root, Bool, Op::Cmp(Ult, c0_u64, smin));

    let tys = [U64, I32, MemToken];
    let br_skip = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let skip_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_skip, t, None))
        .collect();
    let skip_ov = f.push_node(br_skip, I32, Op::ConstInt(early_init));
    f.set_results(br_skip, vec![skip_args[0], skip_ov, skip_args[2]]);

    let br_run = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let run_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_run, t, None))
        .collect();
    let tb = f.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let targs: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    let (ti, tacc, tmem) = (targs[0], targs[1], targs[2]);
    let xa = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: ba,
            idx: ti,
            mem: tmem,
        },
    );
    let xb = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: bb,
            idx: ti,
            mem: tmem,
        },
    );
    let ca = f.push_node(
        tb,
        I32,
        Op::Cast {
            val: xa,
            to: I32,
            signed: false,
        },
    );
    let cb = f.push_node(
        tb,
        I32,
        Op::Cast {
            val: xb,
            to: I32,
            signed: false,
        },
    );
    let prod = f.push_node(tb, I32, Op::Mul(ca, cb));
    let nacc = f.push_node(tb, I32, Op::Add(tacc, prod));
    let c1 = f.push_node(tb, U64, Op::ConstInt(1));
    let ni = f.push_node(tb, U64, Op::Add(ti, c1));
    let cont = f.push_node(tb, Bool, Op::Cmp(Ult, ni, smin));
    f.set_results(tb, vec![cont, ni, nacc, tmem]);

    let th = f.push_node(
        br_run,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: run_args,
            output_tys: tys.to_vec(),
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
    let th_i = f.push_node(
        br_run,
        U64,
        Op::Project {
            owner: th,
            index: 0,
        },
    );
    let th_acc = f.push_node(
        br_run,
        I32,
        Op::Project {
            owner: th,
            index: 1,
        },
    );
    let th_m = f.push_node(
        br_run,
        MemToken,
        Op::Project {
            owner: th,
            index: 2,
        },
    );
    f.set_results(br_run, vec![th_i, th_acc, th_m]);

    let g = f.push_node(
        root,
        U64,
        Op::Gamma {
            pred,
            inputs: vec![c0_u64, c0_i32, mem],
            branches: vec![br_skip, br_run],
            output_tys: tys.to_vec(),
        },
    );
    let out = f.push_node(root, I32, Op::Project { owner: g, index: 1 });
    f.set_results(root, vec![out]);
    f.return_tys = vec![I32];
    f.validate().expect("widen_mul IR validates");
    f
}

fn build_cosine3_with_post_gamma(name: &str, impure_post_gamma: bool) -> Function {
    let mut f = Function::new(name);
    let root = f.root_region;
    let ba = add_buf(&mut f, "a", ReadOnly, U8, None);
    let bb = add_buf(&mut f, "b", ReadOnly, U8, None);
    let out_buf = add_buf(&mut f, "out", MutNoAlias, I32, Some(3));
    let mem = f.add_param("mem", MemToken, ValueDomain::top());
    let la = f.push_node(root, U64, Op::SliceLen(ba));
    let lb = f.push_node(root, U64, Op::SliceLen(bb));
    let smin = f.push_node(root, U64, Op::Min(la, lb));
    let c0_u64 = f.push_node(root, U64, Op::ConstInt(0));
    let c0_i32 = f.push_node(root, I32, Op::ConstInt(0));
    let pred = f.push_node(root, Bool, Op::Cmp(Ult, c0_u64, smin));

    let tys = [U64, I32, I32, I32, MemToken];
    let br_skip = f.new_region(
        root,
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
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let run_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_run, t, None))
        .collect();

    let tb = f.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let targs: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    let (ti, tdot, tn1, tn2, tmem) = (targs[0], targs[1], targs[2], targs[3], targs[4]);
    let xa = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: ba,
            idx: ti,
            mem: tmem,
        },
    );
    let xb = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: bb,
            idx: ti,
            mem: tmem,
        },
    );
    let ca = f.push_node(
        tb,
        I32,
        Op::Cast {
            val: xa,
            to: I32,
            signed: false,
        },
    );
    let cb = f.push_node(
        tb,
        I32,
        Op::Cast {
            val: xb,
            to: I32,
            signed: false,
        },
    );
    let prod = f.push_node(tb, I32, Op::Mul(ca, cb));
    let sqa = f.push_node(tb, I32, Op::Mul(ca, ca));
    let sqb = f.push_node(tb, I32, Op::Mul(cb, cb));
    let ndot = f.push_node(tb, I32, Op::Add(tdot, prod));
    let nn1 = f.push_node(tb, I32, Op::Add(tn1, sqa));
    let nn2 = f.push_node(tb, I32, Op::Add(tn2, sqb));
    let c1 = f.push_node(tb, U64, Op::ConstInt(1));
    let ni = f.push_node(tb, U64, Op::Add(ti, c1));
    let cont = f.push_node(tb, Bool, Op::Cmp(Ult, ni, smin));
    f.set_results(tb, vec![cont, ni, ndot, nn1, nn2, tmem]);

    let th = f.push_node(
        br_run,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: run_args,
            output_tys: tys.to_vec(),
        },
    );
    f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
    let mut th_outs = Vec::with_capacity(5);
    for (idx, &ty) in tys.iter().enumerate() {
        th_outs.push(f.push_node(
            br_run,
            ty,
            Op::Project {
                owner: th,
                index: idx,
            },
        ));
    }
    f.set_results(br_run, th_outs);

    let g = f.push_node(
        root,
        U64,
        Op::Gamma {
            pred,
            inputs: vec![c0_u64, c0_i32, c0_i32, c0_i32, mem],
            branches: vec![br_skip, br_run],
            output_tys: tys.to_vec(),
        },
    );
    let p_dot = f.push_node(root, I32, Op::Project { owner: g, index: 1 });
    let p_n1 = f.push_node(root, I32, Op::Project { owner: g, index: 2 });
    let p_n2 = f.push_node(root, I32, Op::Project { owner: g, index: 3 });
    let p_mem = f.push_node(root, MemToken, Op::Project { owner: g, index: 4 });

    let p0 = f.push_node(root, Bool, Op::Cmp(zero::ir::CmpKind::Eq, p_n1, c0_i32));
    let pb0 = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let pb0_a = f.add_region_arg(pb0, I32, None);
    let pb0_m = f.add_region_arg(pb0, MemToken, None);
    f.set_results(pb0, vec![pb0_a, pb0_m]);
    let pb1 = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let pb1_a = f.add_region_arg(pb1, I32, None);
    let pb1_m = f.add_region_arg(pb1, MemToken, None);
    let post_mem = if impure_post_gamma {
        let eff = f.push_node(
            pb1,
            MemToken,
            Op::HostEffect {
                mem: pb1_m,
                op_tag: 0xAA,
                args: vec![pb1_a],
            },
        );
        f.set_results(pb1, vec![pb1_a, eff]);
        let pg = f.push_node(
            root,
            I32,
            Op::Gamma {
                pred: p0,
                inputs: vec![p_n1, p_mem],
                branches: vec![pb0, pb1],
                output_tys: vec![I32, MemToken],
            },
        );
        f.push_node(
            root,
            MemToken,
            Op::Project {
                owner: pg,
                index: 1,
            },
        )
    } else {
        let c1_i32 = f.push_node(pb1, I32, Op::ConstInt(1));
        let s_val = f.push_node(pb1, I32, Op::Add(pb1_a, c1_i32));
        f.set_results(pb1, vec![s_val, pb1_m]);
        let _pg = f.push_node(
            root,
            I32,
            Op::Gamma {
                pred: p0,
                inputs: vec![p_n1, p_mem],
                branches: vec![pb0, pb1],
                output_tys: vec![I32, MemToken],
            },
        );
        p_mem
    };
    let i0 = f.push_node(root, U64, Op::ConstInt(0));
    let i1 = f.push_node(root, U64, Op::ConstInt(1));
    let i2 = f.push_node(root, U64, Op::ConstInt(2));
    let s0 = f.push_node(
        root,
        MemToken,
        Op::Store {
            buf: out_buf,
            idx: i0,
            val: p_dot,
            mem: post_mem,
        },
    );
    let s1 = f.push_node(
        root,
        MemToken,
        Op::Store {
            buf: out_buf,
            idx: i1,
            val: p_n1,
            mem: s0,
        },
    );
    let _s2 = f.push_node(
        root,
        MemToken,
        Op::Store {
            buf: out_buf,
            idx: i2,
            val: p_n2,
            mem: s1,
        },
    );
    f.set_results(root, Vec::new());
    f.return_tys = Vec::new();
    f.validate().expect("post_gamma IR validates");
    f
}

fn find_theta_and_cont_reg(func: &Function) -> (NodeId, RegionId) {
    let spec = classify_twobuf_reduce_with_fp_flag(func, None, false)
        .expect("classify real Qdrant cosine");
    let (gamma_id, cont_br) = spec.loc.outer_gamma_chain[0];
    let Op::Gamma { branches, .. } = &func.nodes[gamma_id].op else {
        panic!("expected outer gamma");
    };
    (spec.loc.theta_node, branches[cont_br])
}

#[test]
fn law1_real_qdrant_cosine_guard_elision_and_counterfactuals() {
    let f_int = build_real_qdrant_cosine_f_int("law1_real");
    let spec = classify_twobuf_reduce_with_fp_flag(&f_int, None, false)
        .expect("classify real Qdrant cosine");
    assert_eq!(spec.op, TwoBufReduceOp::Cosine3U8I32);
    assert_eq!(spec.acc_slots.len(), 3);

    // Confirm real Qdrant MIR has I32 -> U32 -> I32 wrapping Project(theta, 0..2).
    let (theta_id, cont_reg_id) = find_theta_and_cont_reg(&f_int);
    for &res_id in &f_int.regions[cont_reg_id].results {
        let Op::Cast { val, to: I32, .. } = f_int.nodes[res_id].op else {
            panic!("expected outer I32 cast on real Qdrant cont result {res_id}");
        };
        let Op::Cast {
            val: inner,
            to: U32,
            ..
        } = f_int.nodes[val].op
        else {
            panic!("expected inner U32 cast on real Qdrant cont result {res_id}");
        };
        assert!(
            matches!(f_int.nodes[inner].op, Op::Project { owner, .. } if owner == theta_id),
            "expected Project(theta) under cast chain"
        );
    }

    let low = select_function(&f_int, None, None, PROF).expect("select real Qdrant");
    let obj = compile_x86_64_object(&low).expect("compile real Qdrant");
    check_clean_machine_code("qdrant_elide", &low, &obj);
    assert!(has_avx2_load_extend(&low), "must lower via AVX2");
    assert!(
        !blk0_has_branch_if(&low),
        "real Qdrant cosine blk 0 must have 0 BranchIf"
    );
    assert_eq!(
        low.blocks[0].instrs.len(),
        5,
        "real Qdrant cosine blk 0 must only have 5 instrs (min + mov + mov + CmpBranch(Ult,16) + sub)"
    );

    // Counterfactual A: Truncating I32 -> I16 -> I32 cast on Project(theta, 0)
    // MUST NOT be unwrapped by unwrap_non_narrowing_int_casts, forcing fallback
    // to the outer BranchIf prologue guard.
    let mut f_trunc = f_int.clone();
    let res0 = f_trunc.regions[cont_reg_id].results[0];
    let Op::Cast {
        val: mid_u32,
        to: I32,
        ..
    } = f_trunc.nodes[res0].op
    else {
        panic!("expected cast on res0");
    };
    let Op::Cast {
        val: proj0,
        to: U32,
        ..
    } = f_trunc.nodes[mid_u32].op
    else {
        panic!("expected U32 cast on mid_u32");
    };
    f_trunc.nodes[mid_u32].ty = I16;
    f_trunc.nodes[mid_u32].op = Op::Cast {
        val: proj0,
        to: I16,
        signed: true,
    };
    f_trunc.nodes[res0].op = Op::Cast {
        val: mid_u32,
        to: I32,
        signed: true,
    };
    f_trunc.validate().expect("f_trunc validates");
    let low_trunc = select_function(&f_trunc, None, None, PROF).expect("select trunc");
    let obj_trunc = compile_x86_64_object(&low_trunc).expect("obj trunc");
    assert!(
        has_avx2_load_extend(&low_trunc),
        "truncating counterfactual must still use AVX2 twobuf_reduce"
    );
    assert!(
        blk0_has_branch_if(&low_trunc),
        "truncating I32->I16->I32 cast must NOT elide blk 0 BranchIf guard"
    );
    let ins_elide: usize = low.blocks.iter().map(|b| b.instrs.len()).sum();
    let ins_trunc: usize = low_trunc.blocks.iter().map(|b| b.instrs.len()).sum();
    assert_ne!(
        ins_trunc, ins_elide,
        "truncating counterfactual total insn count must differ"
    );
    assert!(
        ins_trunc >= ins_elide + 5 && low_trunc.blocks.len() > low.blocks.len(),
        "truncating counterfactual must emit extra guard block/insns (elide={ins_elide}/{} vs trunc={ins_trunc}/{})",
        low.blocks.len(),
        low_trunc.blocks.len()
    );
    assert_ne!(
        obj_trunc.code_bytes.len(),
        obj.code_bytes.len(),
        "truncating counterfactual code_len must differ"
    );
    assert!(
        obj_trunc.code_bytes.len() >= obj.code_bytes.len() + 90,
        "expected >= 90 B saved by guard elision (elide={} vs trunc={})",
        obj.code_bytes.len(),
        obj_trunc.code_bytes.len()
    );

    // Counterfactual B1: Impure HostEffect in cont_reg_id must fail closed on elision.
    let mut f_impure_cont = f_int.clone();
    let mem_src = f_impure_cont
        .nodes
        .iter()
        .position(|n| matches!(n.op, Op::MemInit))
        .expect("MemInit");
    let _he = f_impure_cont.push_node(
        cont_reg_id,
        MemToken,
        Op::HostEffect {
            mem: mem_src,
            op_tag: 1,
            args: Vec::new(),
        },
    );
    f_impure_cont.validate().expect("f_impure_cont validates");
    let low_imp_cont = select_function(&f_impure_cont, None, None, PROF).expect("select imp cont");
    let obj_imp_cont = compile_x86_64_object(&low_imp_cont).expect("obj imp cont");
    assert!(
        blk0_has_branch_if(&low_imp_cont) || !has_avx2_load_extend(&low_imp_cont),
        "impure HostEffect in cont_reg_id must not elide zero-trip guard"
    );
    assert_ne!(
        obj_imp_cont.code_bytes.len(),
        obj.code_bytes.len(),
        "impure cont_reg_id counterfactual code_len must differ"
    );

    // Counterfactual B2: Impure HostEffect post-gamma vs pure post-gamma.
    let f_post_pure = build_cosine3_with_post_gamma("cos_post_pure", false);
    let f_post_impure = build_cosine3_with_post_gamma("cos_post_impure", true);
    let low_post_pure = select_function(&f_post_pure, None, None, PROF).expect("select post pure");
    let obj_post_pure = compile_x86_64_object(&low_post_pure).expect("obj post pure");
    check_clean_machine_code("cos_post_pure", &low_post_pure, &obj_post_pure);
    assert!(
        !blk0_has_branch_if(&low_post_pure),
        "pure post-gamma must elide blk 0 BranchIf"
    );
    let spec_imp = classify_twobuf_reduce_with_fp_flag(&f_post_impure, None, false)
        .expect("classify impure post-gamma");
    let map_imp = packed_base_reg_map(&f_post_impure, PROF).expect("regmap impure post-gamma");
    assert!(
        try_lower_twobuf_reduce_spec(&f_post_impure, &map_imp, PROF, &spec_imp).is_none(),
        "impure HostEffect post-gamma must fail closed at try_lower_twobuf_reduce_spec"
    );
    let low_post_imp =
        select_function(&f_post_impure, None, None, PROF).expect("select post impure");
    let obj_post_imp = compile_x86_64_object(&low_post_imp).expect("obj post impure");
    assert_ne!(
        obj_post_imp.code_bytes.len(),
        obj_post_pure.code_bytes.len(),
        "impure HostEffect post-gamma code_len must differ from pure post-gamma"
    );
}

#[test]
fn law2_ctx_patch_branch_target_end_to_end_cfg_and_witness_parity() {
    let f_qdrant = build_real_qdrant_cosine_f_int("law2_qdrant");
    let low_q = select_function(&f_qdrant, None, None, PROF).expect("select qdrant");
    assert_branch_witness_lockstep("qdrant", &low_q);

    let f_signed = build_cosine3_signed_cast_wrapped("law2_signed");
    let low_s = select_function(&f_signed, None, None, PROF).expect("select signed");
    assert_branch_witness_lockstep("signed_cos3", &low_s);
    assert!(
        !blk0_has_branch_if(&low_s),
        "signed cast-wrapped cos3 must elide blk 0 BranchIf"
    );
    let cmp_br_targets: Vec<usize> = low_s.blocks[0]
        .instrs
        .iter()
        .filter_map(|ins| match ins.op {
            LoweredOp::CmpBranch { target_block, .. } => Some(target_block),
            _ => None,
        })
        .collect();
    assert!(
        cmp_br_targets.len() >= 2,
        "signed cos3 pre_blk must patch both neg_zero_blk and short_zero_blk, got {cmp_br_targets:?}"
    );
    for tgt in cmp_br_targets {
        let zero_moves = low_s.blocks[tgt]
            .instrs
            .iter()
            .filter(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::Mov {
                        src: MachineOperand::Imm(0),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            zero_moves, 3,
            "patched zero block {tgt} must clear all 3 cos3 accumulators"
        );
    }

    // Guarded WidenMulU8I32 exercises BranchIf + Jump target patching in guard_epilogue.rs.
    let f_guard = build_widen_mul_guarded_ir("law2_guarded", 7);
    let f_elide = build_widen_mul_guarded_ir("law2_elide", 0);
    let low_g = select_function(&f_guard, None, None, PROF).expect("select guarded");
    let low_e = select_function(&f_elide, None, None, PROF).expect("select elide");
    assert_branch_witness_lockstep("widen_guarded", &low_g);
    assert_branch_witness_lockstep("widen_elide", &low_e);
    assert!(
        blk0_has_branch_if(&low_g),
        "early_init=7 must emit guarded BranchIf in blk 0"
    );
    assert!(
        !blk0_has_branch_if(&low_e),
        "early_init=0 must elide BranchIf in blk 0"
    );
    assert_ne!(
        low_g.blocks[0].instrs.len(),
        low_e.blocks[0].instrs.len(),
        "guarded vs elided blk 0 insn count must differ"
    );
}

#[test]
fn law3_real_qdrant_live_elf_parity_across_all_lengths_and_negative_len() {
    let f_qdrant = build_real_qdrant_cosine_f_int("law3_qdrant");
    let low_q = select_function(&f_qdrant, None, None, PROF).expect("select qdrant");

    for &d in &[0usize, 1, 4, 15, 16, 31, 32, 35, 128, 1536] {
        let a = gen_bytes(0xA100 + d as u64, d);
        let b = gen_bytes(0xB200 + d as u64, d);
        let exp = ref_cosine3(&a, &b);
        let got = exec_packed_cos3(
            &format!("qdrant_d{d}"),
            &low_q,
            &ExecSpec {
                buf_inputs: vec![a.clone(), b.clone()],
                ..ExecSpec::default()
            },
        );
        assert_eq!(got, exp, "real Qdrant cosine mismatch at d={d}");
        if d > 0 {
            let b_alt = gen_bytes(0xC300 + d as u64, d);
            assert_ne!(ref_cosine3(&a, &b_alt), exp, "SplitMix64 counterfactual");
        }
    }

    for (la, lb) in [(0usize, 5usize), (5, 0), (0, 0), (3, 19), (19, 3)] {
        let a = gen_bytes(0xD100 + la as u64, la);
        let b = gen_bytes(0xD200 + lb as u64, lb);
        let exp = ref_cosine3(&a, &b);
        let got = exec_packed_cos3(
            &format!("qdrant_asym_{la}_{lb}"),
            &low_q,
            &ExecSpec {
                buf_inputs: vec![a, b],
                ..ExecSpec::default()
            },
        );
        assert_eq!(got, exp, "asymmetric ({la}, {lb}) mismatch");
    }

    // Signed length with cast-wrapped accumulators: negative len must return (0, 0, 0).
    let f_signed = build_cosine3_signed_cast_wrapped("law3_signed");
    let low_s = select_function(&f_signed, None, None, PROF).expect("select signed");
    let a = gen_bytes(0xE100, 35);
    let b = gen_bytes(0xE200, 35);
    for &n in &[-1i64, -16, i64::MIN] {
        let got = exec_packed_cos3(
            &format!("signed_neg_{n}"),
            &low_s,
            &ExecSpec {
                buf_inputs: vec![a.clone(), b.clone()],
                scalar_args: vec![n],
                ..ExecSpec::default()
            },
        );
        assert_eq!(got, (0, 0, 0), "negative signed len n={n} must return 0");
    }
    for &n in &[0i64, 1, 15, 16, 35, 100] {
        let use_n = (n as usize).min(35);
        let exp = ref_cosine3(&a[..use_n], &b[..use_n]);
        let got = exec_packed_cos3(
            &format!("signed_pos_{n}"),
            &low_s,
            &ExecSpec {
                buf_inputs: vec![a.clone(), b.clone()],
                scalar_args: vec![n],
                ..ExecSpec::default()
            },
        );
        assert_eq!(got, exp, "signed pos n={n} mismatch");
    }
}

fn is_vinserti128_imm_bytes(bytes: &[u8]) -> Option<usize> {
    if bytes.len() >= 6 && bytes[0] == 0xC4 && bytes[3] == 0x38 {
        return Some(bytes.len() - 1);
    }
    None
}

#[test]
fn law4_real_qdrant_z3_tv_proven_equivalent_and_1byte_mutant_kill() {
    let f_qdrant = build_real_qdrant_cosine_f_int("law4_qdrant");
    let low = select_function(&f_qdrant, None, None, PROF).expect("select qdrant");
    let obj = compile_x86_64_object(&low).expect("compile qdrant");
    check_clean_machine_code("law4_qdrant", &low, &obj);

    let t0 = Instant::now();
    let rep = verify_emitted_kernel_bytes(
        &f_qdrant,
        &obj.witness,
        &obj.code_bytes,
        None,
        Z3_TIMEOUT_MS,
    )
    .expect("Z3 TV verify");
    let elapsed = t0.elapsed();
    assert_eq!(
        rep.verdict,
        TvVerdict::ProvenEquivalent,
        "real Qdrant cosine Z3 TV must prove ProvenEquivalent"
    );
    assert!(
        elapsed.as_secs_f64() < 30.0,
        "real Qdrant cosine Z3 TV took {:.2}s >= 30s",
        elapsed.as_secs_f64()
    );

    let start = obj.witness.layout.code_offset;
    let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
    let mut imm_off = None;
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if let Some(rel) = is_vinserti128_imm_bytes(&code[off..off + len]) {
                imm_off = Some(off + rel);
            }
            off += len;
        }
    }
    let off = imm_off.expect("locate vinserti128 imm8");
    assert_eq!(obj.code_bytes[off], 0x01);
    let mut mut_code = obj.code_bytes.clone();
    mut_code[off] = 0x00;
    let mut_rep =
        verify_emitted_kernel_bytes(&f_qdrant, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
            .expect("Z3 TV mutant verify");
    assert!(
        matches!(mut_rep.verdict, TvVerdict::Counterexample { .. }),
        "1-byte mutant must yield Counterexample, got {:?}",
        mut_rep.verdict
    );
}
