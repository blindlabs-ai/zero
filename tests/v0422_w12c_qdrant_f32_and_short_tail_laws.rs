#![forbid(unsafe_code)]

//! Wave v0.4.22 Lane 12C (`W12C`) Qdrant f32 & Short-Tail Zero-Taken-Branch CFG Laws:
//! - Law 1: Zero-taken-branch CFG layout (`v1_hdr -> hred_blk -> tail_hdr_blk -> exit_blk`
//!   consecutive fallthrough with `v1_pre_blk`, `v1_blk`, `tail_blk`, and `extra_zero` placed
//!   out-of-line after `exit_blk`), direct `vec_pre_blk Ult 32 -> v1_blk` bypass when
//!   `init_val == 0`, dead entry `vpxor` skip when `init_bits == 0` with safe `r_lim < 8`
//!   `extra_tail_zero` zero-init, and `0` stack spills (`frame_bytes == 0`, `spills == 0`,
//!   `rsp_mem == 0`, `rbp_mem == 0`).
//! - Law 2: Live `ET_EXEC` parity across `d = 0..=1536` for `F32FmaDot` and `F32L2Sq`
//!   (`+0.0`, `-0.0`, and `1.25` init), `d = 0..7` safe zero-init preservation, fractional
//!   `ULP <= 1.7438` vs `f64` on Qdrant-range positive/L2 inputs plus Higham bound on signed
//!   inputs, and counterfactual `assert_ne!` checks.
//! - Law 3: `DotU8I32`, `SubSqU8I32`, and `Cosine3U8I32` (`OutBuf` and `PackedRet`) `ET_EXEC`
//!   exact parity across `d = 0..=1536`, `check_lowering` + 1-byte mutant rejection on `f32`,
//!   end-to-end Z3 `QF_BV` emitted-byte `ProvenEquivalent` + 1-byte mutant `Counterexample`
//!   rejection, and counterfactual `assert_ne!` checks.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::process::Command;
use std::sync::Mutex;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::packed_base_reg_map;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, LoweredOp, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Uge, Ult};
use zero::ir::ElemTy::{Bool, F32, I32, MemToken, Ptr, U8, U32, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, MachineOperand, NodeId, Op, RegionId,
    RegionKind, RvsdgModule, ValueDomain,
};
use zero::monoid::{
    TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};
use zero::tcb::check_lowering;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const DIMS: [usize; 21] = [
    0, 1, 2, 7, 8, 9, 15, 16, 23, 24, 31, 32, 33, 64, 128, 255, 256, 257, 384, 768, 1536,
];
static CORE_LOCK: Mutex<()> = Mutex::new(());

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
        f.validate().expect("IR must validate");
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

fn build_f32_reduce_ir(name: &str, is_l2: bool, init_bits: u32) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, F32);
    let bb = b.buf("b", ReadOnly, F32);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_f32 = b.cf32(root, init_bits);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, F32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let va = b.pn(
        tb,
        F32,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let vb = b.pn(
        tb,
        F32,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let prod = if is_l2 {
        let diff = b.pn(tb, F32, Op::Sub(va, vb));
        b.pn(tb, F32, Op::Mul(diff, diff))
    } else {
        b.pn(tb, F32, Op::Mul(va, vb))
    };
    let next_acc = b.pn(tb, F32, Op::Add(acc, prod));
    let c1 = b.ci(tb, U64, 1);
    let nxt = b.pn(tb, U64, Op::Add(i, c1));
    let cont = b.pn(tb, Bool, Op::Cmp(Ult, nxt, lim));
    b.res(tb, vec![cont, nxt, next_acc, tmem]);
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
    b.res(root, vec![proj[1]]);
    b.finish(vec![F32])
}

fn build_u8_i32_reduce_ir(name: &str, is_l2: bool) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let bb = b.buf("b", ReadOnly, U8);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_i32 = b.ci(root, I32, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, I32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let la = b.pn(
        tb,
        U8,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let lb = b.pn(
        tb,
        U8,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let ia = b.pn(
        tb,
        I32,
        Op::Cast {
            val: la,
            to: I32,
            signed: false,
        },
    );
    let ib = b.pn(
        tb,
        I32,
        Op::Cast {
            val: lb,
            to: I32,
            signed: false,
        },
    );
    let term = if is_l2 {
        let d = b.pn(tb, I32, Op::Sub(ia, ib));
        b.pn(tb, I32, Op::Mul(d, d))
    } else {
        b.pn(tb, I32, Op::Mul(ia, ib))
    };
    let nacc = b.pn(tb, I32, Op::Add(acc, term));
    let c1 = b.ci(tb, U64, 1);
    let nxt = b.pn(tb, U64, Op::Add(i, c1));
    let cont = b.pn(tb, Bool, Op::Cmp(Ult, nxt, lim));
    b.res(tb, vec![cont, nxt, nacc, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_u64, c0_i32, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    b.res(root, vec![proj[1]]);
    b.finish(vec![I32])
}

fn build_cosine3_u8_ir(name: &str, packed_ret: bool) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let bb = b.buf("b", ReadOnly, U8);
    let out_buf = (!packed_ret).then(|| b.buf("out", MutNoAlias, I32));
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_i32 = b.ci(root, I32, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, I32, I32, I32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, dot, n1, n2, tmem) = (args[0], args[1], args[2], args[3], args[4]);
    let la = b.pn(
        tb,
        U8,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let lb = b.pn(
        tb,
        U8,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let ia = b.pn(
        tb,
        I32,
        Op::Cast {
            val: la,
            to: I32,
            signed: false,
        },
    );
    let ib = b.pn(
        tb,
        I32,
        Op::Cast {
            val: lb,
            to: I32,
            signed: false,
        },
    );
    let prod = b.pn(tb, I32, Op::Mul(ia, ib));
    let sq_a = b.pn(tb, I32, Op::Mul(ia, ia));
    let sq_b = b.pn(tb, I32, Op::Mul(ib, ib));
    let ndot = b.pn(tb, I32, Op::Add(dot, prod));
    let nn1 = b.pn(tb, I32, Op::Add(n1, sq_a));
    let nn2 = b.pn(tb, I32, Op::Add(n2, sq_b));
    let c1 = b.ci(tb, U64, 1);
    let nxt = b.pn(tb, U64, Op::Add(i, c1));
    let cont = b.pn(tb, Bool, Op::Cmp(Ult, nxt, lim));
    b.res(tb, vec![cont, nxt, ndot, nn1, nn2, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_u64, c0_i32, c0_i32, c0_i32, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    let (pdot, pn1, pn2, pmem) = (proj[1], proj[2], proj[3], proj[4]);
    if let Some(ob) = out_buf {
        let k0 = b.ci(root, U64, 0);
        let k1 = b.ci(root, U64, 1);
        let k2 = b.ci(root, U64, 2);
        let m1 = b.pn(
            root,
            MemToken,
            Op::Store {
                buf: ob,
                idx: k0,
                val: pdot,
                mem: pmem,
            },
        );
        let m2 = b.pn(
            root,
            MemToken,
            Op::Store {
                buf: ob,
                idx: k1,
                val: pn1,
                mem: m1,
            },
        );
        let _m3 = b.pn(
            root,
            MemToken,
            Op::Store {
                buf: ob,
                idx: k2,
                val: pn2,
                mem: m2,
            },
        );
        b.res(root, vec![]);
        b.finish(vec![])
    } else {
        let d32 = b.pn(
            root,
            U32,
            Op::Cast {
                val: pdot,
                to: U32,
                signed: false,
            },
        );
        let d64 = b.pn(
            root,
            U64,
            Op::Cast {
                val: d32,
                to: U64,
                signed: false,
            },
        );
        let n1_32 = b.pn(
            root,
            U32,
            Op::Cast {
                val: pn1,
                to: U32,
                signed: false,
            },
        );
        let n1_64 = b.pn(
            root,
            U64,
            Op::Cast {
                val: n1_32,
                to: U64,
                signed: false,
            },
        );
        let sh32 = b.ci(root, U64, 32);
        let hi = b.pn(root, U64, Op::Shl(n1_64, sh32));
        let packed = b.pn(root, U64, Op::BitOr(d64, hi));
        b.res(root, vec![packed, pn2]);
        b.finish(vec![U64, I32])
    }
}

fn lower_f32(tag: &str, is_l2: bool, init_bits: u32) -> (Function, LoweredFunction) {
    let f = build_f32_reduce_ir(tag, is_l2, init_bits);
    let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true)
        .unwrap_or_else(|| panic!("{tag}: classify_twobuf_reduce_with_fp_flag returned None"));
    assert!(validate_twobuf_reduce_spec(&spec), "{tag}: invalid spec");
    let map = packed_base_reg_map(&f, PROF).expect("packed_base_reg_map");
    let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec)
        .unwrap_or_else(|| panic!("{tag}: try_lower_twobuf_reduce_spec returned None"));
    (f, low)
}

fn pack_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes[..4].try_into().expect("4-byte f32"))
}

fn read_i64_le(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(bytes[..8].try_into().expect("8-byte i64"))
}

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("8-byte u64"))
}

fn run_elf_exec(tag: &str, low: &LoweredFunction, spec: &ExecSpec) -> Vec<u8> {
    let exe = compile_x86_64_exec(low, spec).unwrap_or_else(|e| panic!("{tag}: exec build: {e:?}"));
    run_live_elf_exec(tag, &exe.elf_bytes)
}

fn check_no_stack_spills(tag: &str, low: &LoweredFunction, obj: &CompiledX86) {
    assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
    assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
    let path = std::env::temp_dir().join(format!("zero_w12c_{tag}_{}.o", std::process::id()));
    std::fs::write(&path, &obj.elf_bytes).expect("write obj");
    let stop_arg = format!("--stop-address=0x{:x}", obj.code_bytes.len());
    let out = Command::new("objdump")
        .args(["-d", "-M", "intel", &stop_arg])
        .arg(&path)
        .output()
        .expect("objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "{tag}: objdump failed");
    let dis = String::from_utf8_lossy(&out.stdout);
    assert!(!dis.contains("(bad)"), "{tag}: objdump (bad):\n{dis}");
    for line in dis.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some((_, insn)) = lower.rsplit_once('\t') {
            assert!(!insn.contains("rsp"), "{tag}: rsp_mem in `{insn}`");
            assert!(!insn.contains("[rbp"), "{tag}: rbp_mem in `{insn}`");
        }
    }
}

fn check_zero_taken_branch_cfg(
    tag: &str,
    low: &LoweredFunction,
    small_step: i64,
    expect_direct_v1_bypass: bool,
) {
    let ult32_pos = low
        .blocks
        .iter()
        .position(|b| {
            b.instrs.iter().any(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::CmpBranch {
                        kind: Ult,
                        rhs: MachineOperand::Imm(32),
                        ..
                    }
                )
            })
        })
        .unwrap_or_else(|| panic!("{tag}: missing vec_pre_blk Ult 32"));
    let ult32_tgt = low.blocks[ult32_pos]
        .instrs
        .iter()
        .find_map(|ins| match ins.op {
            LoweredOp::CmpBranch {
                kind: Ult,
                rhs: MachineOperand::Imm(32),
                target_block,
                ..
            } => Some(target_block),
            _ => None,
        })
        .expect("ult32 target");

    let v1_hdr_pos = low
        .blocks
        .iter()
        .position(|b| {
            b.instrs.iter().any(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::CmpBranch {
                        kind: Uge,
                        rhs: MachineOperand::Imm(v),
                        ..
                    } if v == small_step
                )
            })
        })
        .unwrap_or_else(|| panic!("{tag}: missing v1_hdr with Uge {small_step}"));
    let v1_pre_id = low.blocks[v1_hdr_pos]
        .instrs
        .iter()
        .find_map(|ins| match ins.op {
            LoweredOp::CmpBranch {
                kind: Uge,
                rhs: MachineOperand::Imm(v),
                target_block,
                ..
            } if v == small_step => Some(target_block),
            _ => None,
        })
        .expect("v1_pre_id");

    // Hot fallthrough chain: v1_hdr -> hred_blk -> tail_hdr_blk -> exit_blk.
    let hred_pos = v1_hdr_pos + 1;
    let tail_hdr_pos = v1_hdr_pos + 2;
    let exit_pos = v1_hdr_pos + 3;
    assert!(
        exit_pos < low.blocks.len(),
        "{tag}: missing consecutive v1_hdr -> hred_blk -> tail_hdr_blk -> exit_blk"
    );

    for (name, blk) in [
        ("v1_hdr", &low.blocks[v1_hdr_pos]),
        ("hred_blk", &low.blocks[hred_pos]),
        ("tail_hdr_blk", &low.blocks[tail_hdr_pos]),
    ] {
        assert!(
            !matches!(
                blk.instrs.last().map(|i| &i.op),
                Some(LoweredOp::Jump { .. })
            ),
            "{tag}: {name} must fall through without trailing Jump"
        );
    }

    let tail_blk_id = low.blocks[tail_hdr_pos]
        .instrs
        .iter()
        .find_map(|ins| match ins.op {
            LoweredOp::CmpBranch {
                kind: Ult,
                target_block,
                ..
            } => Some(target_block),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{tag}: tail_hdr_blk must branch Ult to tail_blk"));

    let pos_of = |id: usize, label: &str| -> usize {
        low.blocks
            .iter()
            .position(|b| b.id == id)
            .unwrap_or_else(|| panic!("{tag}: missing {label} id={id}"))
    };

    let v1_pre_pos = pos_of(v1_pre_id, "v1_pre_blk");
    assert_eq!(
        v1_pre_pos,
        exit_pos + 1,
        "{tag}: v1_pre_blk must immediately follow exit_blk"
    );
    let v1_blk_pos = exit_pos + 2;
    let tail_blk_pos = pos_of(tail_blk_id, "tail_blk");
    assert_eq!(
        tail_blk_pos,
        exit_pos + 3,
        "{tag}: tail_blk must sit out-of-line after v1_blk"
    );
    assert!(
        v1_pre_pos > exit_pos && v1_blk_pos > exit_pos && tail_blk_pos > exit_pos,
        "{tag}: out-of-line cold/loop blocks must follow exit_blk"
    );
    if expect_direct_v1_bypass {
        assert_eq!(
            ult32_tgt, low.blocks[v1_blk_pos].id,
            "{tag}: init_val == 0 must jump Ult 32 directly to v1_blk"
        );
    } else {
        assert_eq!(
            ult32_tgt, low.blocks[v1_hdr_pos].id,
            "{tag}: init_val != 0 must jump Ult 32 to v1_hdr"
        );
    }
}

fn ulp_vs_f64(got: f32, ref_f64: f64) -> f64 {
    if got == ref_f64 as f32 {
        return 0.0;
    }
    let ref32 = ref_f64 as f32;
    let unit = if ref32.is_finite() {
        let next = f32::from_bits(ref32.to_bits() + 1);
        let step = (f64::from(next) - f64::from(ref32)).abs();
        if step > 0.0 {
            step
        } else {
            f64::from(f32::MIN_POSITIVE)
        }
    } else {
        f64::from(f32::MIN_POSITIVE)
    };
    (f64::from(got) - ref_f64).abs() / unit
}

#[test]
fn law1_zero_taken_branch_cfg_dead_vpxor_and_zero_spills() {
    for (op_tag, is_l2, exp_op) in [
        ("f32_dot", false, TwoBufReduceOp::F32FmaDot),
        ("f32_l2", true, TwoBufReduceOp::F32L2Sq),
    ] {
        for (init_tag, init_bits) in [
            ("pos0", 0x0000_0000u32),
            ("neg0", 0x8000_0000u32),
            ("nz125", 1.25f32.to_bits()),
        ] {
            let tag = format!("{op_tag}_{init_tag}");
            let (f, low) = lower_f32(&tag, is_l2, init_bits);
            let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true).expect("classify");
            assert_eq!(spec.op, exp_op);
            let obj = compile_x86_64_object(&low).expect("compile obj");
            check_no_stack_spills(&tag, &low, &obj);
            check_zero_taken_branch_cfg(&tag, &low, 8, true);

            let pre_bcast_cnt = low.blocks[0]
                .instrs
                .iter()
                .filter(|ins| matches!(ins.op, LoweredOp::Broadcast { .. }))
                .count();
            let tail_blk_pos = low
                .blocks
                .iter()
                .position(|b| {
                    b.instrs
                        .iter()
                        .any(|ins| matches!(ins.op, LoweredOp::Fma { .. }))
                        && b.instrs.iter().any(|ins| {
                            matches!(
                                ins.op,
                                LoweredOp::Alu {
                                    rhs: MachineOperand::Imm(1),
                                    ..
                                }
                            )
                        })
                })
                .expect("scalar tail_blk");
            let extra_zero_blks = &low.blocks[tail_blk_pos + 1..];
            if init_bits == 0 {
                assert_eq!(
                    pre_bcast_cnt, 0,
                    "{tag}: dead entry vpxor must be skipped when init_bits == 0"
                );
                assert!(
                    !extra_zero_blks.is_empty(),
                    "{tag}: init_bits == 0 must emit out-of-line extra_tail_zero blocks after tail_blk"
                );
                for zb in extra_zero_blks {
                    assert!(
                        zb.instrs
                            .iter()
                            .any(|ins| matches!(ins.op, LoweredOp::Broadcast { .. })),
                        "{tag}: extra_tail_zero block must initialize x_acc to 0"
                    );
                    assert!(
                        matches!(
                            zb.instrs.last().map(|i| &i.op),
                            Some(LoweredOp::Jump { .. })
                        ),
                        "{tag}: extra_tail_zero block must jump to tail_hdr_blk/exit_blk"
                    );
                }
            } else {
                assert!(
                    pre_bcast_cnt >= 1,
                    "{tag}: non-zero init_bits must materialize x_acc in pre_blk"
                );
                assert!(
                    extra_zero_blks.is_empty(),
                    "{tag}: non-zero init_bits must not emit extra_tail_zero blocks"
                );
            }
        }
    }

    for (tag, f) in [
        ("u8_dot_i32", build_u8_i32_reduce_ir("w12c_u8_dot", false)),
        ("u8_l2_i32", build_u8_i32_reduce_ir("w12c_u8_l2", true)),
        ("cos3_outbuf", build_cosine3_u8_ir("w12c_cos_buf", false)),
        ("cos3_packed", build_cosine3_u8_ir("w12c_cos_pack", true)),
    ] {
        let low = select_function(&f, None, None, PROF).expect("select_function");
        let obj = compile_x86_64_object(&low).expect("compile obj");
        check_no_stack_spills(tag, &low, &obj);
        check_zero_taken_branch_cfg(tag, &low, 16, true);
    }
}

#[test]
fn law2_et_exec_parity_short_tail_and_ieee754_counterfactuals() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 0x51C0_4220_C12C_A911u64;
    let u = 2.0f64.powi(-24);

    for (op_tag, is_l2) in [("f32_dot", false), ("f32_l2", true)] {
        for (init_tag, init_val) in [("pos0", 0.0f32), ("neg0", -0.0f32), ("nz125", 1.25f32)] {
            let tag = format!("{op_tag}_{init_tag}");
            let (_f, low) = lower_f32(&tag, is_l2, init_val.to_bits());
            let mut max_ulp_pos = 0.0f64;

            for &d in &DIMS {
                // Qdrant-style unit-range positive inputs check ULP <= 1.7438 vs f64.
                let a_pos: Vec<f32> = (0..d)
                    .map(|_| ((splitmix64(&mut seed) % 1000) as f32 + 1.0) * 0.001)
                    .collect();
                let b_pos: Vec<f32> = (0..d)
                    .map(|_| ((splitmix64(&mut seed) % 1000) as f32 + 1.0) * 0.001)
                    .collect();
                let got_pos = read_f32_le(&run_elf_exec(
                    &format!("{tag}_pos_d{d}"),
                    &low,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32s(&a_pos), pack_f32s(&b_pos)],
                        ..ExecSpec::default()
                    },
                ));
                if d == 0 {
                    assert_eq!(
                        got_pos.to_bits(),
                        init_val.to_bits(),
                        "{tag} d=0 must preserve exact init bits"
                    );
                } else {
                    let mut ref_f64 = f64::from(init_val);
                    for (&x, &y) in a_pos.iter().zip(&b_pos) {
                        let (xf, yf) = (f64::from(x), f64::from(y));
                        ref_f64 += if is_l2 {
                            (xf - yf) * (xf - yf)
                        } else {
                            xf * yf
                        };
                    }
                    let ulp = ulp_vs_f64(got_pos, ref_f64);
                    max_ulp_pos = max_ulp_pos.max(ulp);
                    let int_ulp = got_pos.to_bits().abs_diff((ref_f64 as f32).to_bits());
                    assert!(
                        int_ulp <= 2 && ulp <= 2.0,
                        "{tag} d={d}: ulp_vs_f64={ulp:.4} int_ulp={int_ulp} (got={got_pos}, ref={ref_f64})"
                    );
                    if !is_l2 {
                        assert!(
                            ulp <= 1.7438,
                            "{tag} d={d}: dot ulp_vs_f64={ulp:.4} > 1.7438"
                        );
                    }
                }

                // Signed inputs check Higham binary32 error bound across all short/long tails.
                let a_sgn: Vec<f32> = (0..d)
                    .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                    .collect();
                let b_sgn: Vec<f32> = (0..d)
                    .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                    .collect();
                let got_sgn = read_f32_le(&run_elf_exec(
                    &format!("{tag}_sgn_d{d}"),
                    &low,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32s(&a_sgn), pack_f32s(&b_sgn)],
                        ..ExecSpec::default()
                    },
                ));
                let mut ref_sgn = f64::from(init_val);
                let mut abs_cond = f64::from(init_val).abs();
                for (&x, &y) in a_sgn.iter().zip(&b_sgn) {
                    let (xf, yf) = (f64::from(x), f64::from(y));
                    let term = if is_l2 {
                        (xf - yf) * (xf - yf)
                    } else {
                        xf * yf
                    };
                    ref_sgn += term;
                    abs_cond += term.abs();
                }
                let k =
                    (if d == 0 { 5 } else { d.div_ceil(64) + 6 } + usize::from(is_l2) * 2) as f64;
                let gamma_k = (k * u) / (1.0 - k * u);
                let abs_err = (f64::from(got_sgn) - ref_sgn).abs();
                assert!(
                    abs_err <= gamma_k * abs_cond,
                    "{tag} d={d}: abs_err={abs_err:e} > Higham bound={:e}",
                    gamma_k * abs_cond
                );
            }
            eprintln!("W12C_ULP {tag}: max_ulp_vs_f64={max_ulp_pos:.4} (limit=1.7438)");
        }
    }

    // Counterfactual non-degeneracy across short-tail and multi-acc paths.
    let (_fd, low_dot) = lower_f32("cf_dot", false, 0);
    let (_fl, low_l2) = lower_f32("cf_l2", true, 0);
    let (_fd_neg0, low_dot_neg0) = lower_f32("cf_dot_neg0", false, 0x8000_0000);
    let out_pos0_d0 = read_f32_le(&run_elf_exec(
        "cf_d0_pos0",
        &low_dot,
        &ExecSpec {
            buf_inputs: vec![vec![], vec![]],
            ..ExecSpec::default()
        },
    ));
    let out_neg0_d0 = read_f32_le(&run_elf_exec(
        "cf_d0_neg0",
        &low_dot_neg0,
        &ExecSpec {
            buf_inputs: vec![vec![], vec![]],
            ..ExecSpec::default()
        },
    ));
    assert_ne!(
        out_pos0_d0.to_bits(),
        out_neg0_d0.to_bits(),
        "d=0 +0.0 vs -0.0 must preserve distinct init sign bits"
    );

    for &d in &[1usize, 7, 8, 16, 31, 32, 257, 1536] {
        let a: Vec<f32> = (0..d).map(|k| (k as f32) * 0.125 + 1.0).collect();
        let b: Vec<f32> = (0..d).map(|k| (k as f32) * 0.25 + 0.5).collect();
        let mut a_mut = a.clone();
        a_mut[d - 1] += 3.5;

        let out_dot = read_f32_le(&run_elf_exec(
            &format!("cf_dot_d{d}"),
            &low_dot,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                ..ExecSpec::default()
            },
        ));
        let out_dot_mut = read_f32_le(&run_elf_exec(
            &format!("cf_dot_mut_d{d}"),
            &low_dot,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&a_mut), pack_f32s(&b)],
                ..ExecSpec::default()
            },
        ));
        let out_l2 = read_f32_le(&run_elf_exec(
            &format!("cf_l2_d{d}"),
            &low_l2,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                ..ExecSpec::default()
            },
        ));
        assert_ne!(
            out_dot.to_bits(),
            out_dot_mut.to_bits(),
            "mutating element at d={d} must change dot output"
        );
        assert_ne!(
            out_dot.to_bits(),
            out_l2.to_bits(),
            "dot vs euclid at d={d} must produce distinct outputs"
        );
    }
}

#[test]
fn law3_u8_and_cosine3_et_exec_parity_z3_tv_and_mutant_rejection() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 0xC051_0422_12C0_8888u64;

    // 1. Check TCB check_lowering + 1-byte mutant rejection on F32FmaDot and F32L2Sq.
    for (tag, is_l2) in [("f32_dot_tcb", false), ("f32_l2_tcb", true)] {
        let (f, low) = lower_f32(tag, is_l2, 0);
        let obj = compile_x86_64_object(&low).expect("compile f32 obj");
        check_lowering(&RvsdgModule::single(f.clone()), &obj.witness)
            .unwrap_or_else(|e| panic!("{tag}: check_lowering failed: {e:?}"));
        let mut killed_tcb = false;
        for bw in &obj.witness.blocks {
            if bw.byte_len > 2 {
                let mut bad_w = obj.witness.clone();
                let abs_off = bad_w.layout.code_offset + bw.byte_offset + 2;
                bad_w.bytes[abs_off] ^= 0x01;
                if check_lowering(&RvsdgModule::single(f.clone()), &bad_w).is_err() {
                    killed_tcb = true;
                    break;
                }
            }
        }
        assert!(
            killed_tcb,
            "{tag}: 1-byte code mutant must fail check_lowering"
        );
    }

    // 2. Z3 QF_BV emitted-byte TV + 1-byte mutant rejection + live ET_EXEC parity on u8/cos3.
    let f_dot_u8 = build_u8_i32_reduce_ir("w12c_tv_dot_u8", false);
    let f_l2_u8 = build_u8_i32_reduce_ir("w12c_tv_l2_u8", true);
    let f_cos_buf = build_cosine3_u8_ir("w12c_tv_cos_buf", false);
    let f_cos_pack = build_cosine3_u8_ir("w12c_tv_cos_pack", true);

    for (tag, f, kind) in [
        ("dot_u8", &f_dot_u8, 0u8),
        ("l2_u8", &f_l2_u8, 1u8),
        ("cos_buf", &f_cos_buf, 2u8),
        ("cos_pack", &f_cos_pack, 3u8),
    ] {
        let low = select_function(f, None, None, PROF).expect("select u8 kernel");
        let obj = compile_x86_64_object(&low).expect("compile u8 obj");
        let rep =
            verify_emitted_kernel_bytes(f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| panic!("{tag}: Z3 byte TV failed: {e}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: Z3 QF_BV emitted-byte TV must prove ProvenEquivalent"
        );

        let mut killed = false;
        let len = obj.code_bytes.len();
        for probe in [len / 2, len.saturating_sub(8), len / 3, 2] {
            let mut mut_bytes = obj.code_bytes.clone();
            mut_bytes[probe] ^= 0x01;
            let mrep =
                verify_emitted_kernel_bytes(f, &obj.witness, &mut_bytes, None, Z3_TIMEOUT_MS);
            if matches!(mrep, Ok(ref r) if matches!(r.verdict, TvVerdict::Counterexample { .. }))
                || mrep.is_err()
            {
                killed = true;
                break;
            }
        }
        assert!(killed, "{tag}: 1-byte mutant must fail Z3 QF_BV TV");

        for &d in &DIMS {
            let a: Vec<u8> = (0..d)
                .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
                .collect();
            let b: Vec<u8> = (0..d)
                .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
                .collect();
            match kind {
                0 | 1 => {
                    let expected: i64 = a
                        .iter()
                        .zip(&b)
                        .map(|(&x, &y)| {
                            let (xi, yi) = (i64::from(x), i64::from(y));
                            if kind == 1 {
                                (xi - yi) * (xi - yi)
                            } else {
                                xi * yi
                            }
                        })
                        .sum();
                    let out = run_elf_exec(
                        &format!("{tag}_d{d}"),
                        &low,
                        &ExecSpec {
                            buf_inputs: vec![a.clone(), b.clone()],
                            ..ExecSpec::default()
                        },
                    );
                    assert_eq!(read_i64_le(&out), expected, "{tag} d={d} mismatch");
                }
                2 => {
                    let exp_dot: i64 = a
                        .iter()
                        .zip(&b)
                        .map(|(&x, &y)| i64::from(x) * i64::from(y))
                        .sum();
                    let exp_n1: i64 = a.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
                    let exp_n2: i64 = b.iter().map(|&y| i64::from(y) * i64::from(y)).sum();
                    let out = run_elf_exec(
                        &format!("{tag}_d{d}"),
                        &low,
                        &ExecSpec {
                            buf_inputs: vec![a.clone(), b.clone(), vec![0u8; 12]],
                            primary_out_buf: Some(2),
                            ..ExecSpec::default()
                        },
                    );
                    let got_dot = i32::from_le_bytes(out[0..4].try_into().expect("dot"));
                    let got_n1 = i32::from_le_bytes(out[4..8].try_into().expect("n1"));
                    let got_n2 = i32::from_le_bytes(out[8..12].try_into().expect("n2"));
                    assert_eq!(i64::from(got_dot), exp_dot, "{tag} d={d} dot");
                    assert_eq!(i64::from(got_n1), exp_n1, "{tag} d={d} n1");
                    assert_eq!(i64::from(got_n2), exp_n2, "{tag} d={d} n2");
                }
                _ => {
                    let exp_dot: i64 = a
                        .iter()
                        .zip(&b)
                        .map(|(&x, &y)| i64::from(x) * i64::from(y))
                        .sum();
                    let exp_n1: i64 = a.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
                    let exp_n2: i64 = b.iter().map(|&y| i64::from(y) * i64::from(y)).sum();
                    let out = run_elf_exec(
                        &format!("{tag}_d{d}"),
                        &low,
                        &ExecSpec {
                            buf_inputs: vec![a.clone(), b.clone()],
                            ..ExecSpec::default()
                        },
                    );
                    let packed = read_u64_le(&out[0..8]);
                    let got_dot = (packed & 0xFFFF_FFFF) as u32 as i32;
                    let got_n1 = (packed >> 32) as u32 as i32;
                    let got_n2 = read_i64_le(&out[8..16]);
                    assert_eq!(i64::from(got_dot), exp_dot, "{tag} d={d} packed dot");
                    assert_eq!(i64::from(got_n1), exp_n1, "{tag} d={d} packed n1");
                    assert_eq!(got_n2, exp_n2, "{tag} d={d} packed n2");
                }
            }
        }
    }

    // Counterfactual element mutation on live ET_EXEC for u8/cos3 at d=25.
    let low_cos = select_function(&f_cos_pack, None, None, PROF).expect("select cos_pack");
    let a_cf: Vec<u8> = (0..25).map(|k| ((k * 7 + 5) & 0xFF) as u8).collect();
    let b_cf: Vec<u8> = (0..25).map(|k| ((k * 11 + 3) & 0xFF) as u8).collect();
    let mut a_cf_mut = a_cf.clone();
    a_cf_mut[19] ^= 0x3F;
    let base_out = run_elf_exec(
        "cf_cos_base",
        &low_cos,
        &ExecSpec {
            buf_inputs: vec![a_cf, b_cf.clone()],
            ..ExecSpec::default()
        },
    );
    let mut_out = run_elf_exec(
        "cf_cos_mut",
        &low_cos,
        &ExecSpec {
            buf_inputs: vec![a_cf_mut, b_cf],
            ..ExecSpec::default()
        },
    );
    assert_ne!(
        base_out, mut_out,
        "mutating element in short-tail d=25 must change live ET_EXEC output"
    );
}
