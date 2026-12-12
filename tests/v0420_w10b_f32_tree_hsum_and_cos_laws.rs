#![forbid(unsafe_code)]

//! Wave v0.4.20 Lane B (`W10B`) F32 Tree-HReduce + Cosine3U8I32 Packed HReduce Laws:
//! - Law 1: `F32FmaDot` and `F32L2Sq` `hred_blk` uses `<= 7` insns for `init == +0.0`
//!   (exact 6-insn 3-level XMM tree + `vzeroupper`) and `<= 8` insns for `init != +0.0`
//!   (`-0.0` or finite non-zero, 7-insn tree + `vzeroupper`), sinks `v_acc1..v_acc3` zero
//!   broadcasts strictly past the `d >= 32` check (`Ult 32 -> v1_hdr`), and keeps `rsp_mem == 0`.
//! - Law 2: `ET_EXEC` live parity across `d in [0, 1, 7, 8, 15, 16, 24, 31, 32, 33, 64, 128, 384, 768, 1536]`
//!   within Lean `treeFmaDepth(d, 32)` Higham binary32 error bound, plus IEEE-754 edge cases
//!   (`NaN` at `0, 7, 31, 32`, `+Inf`, `-Inf`, `-0.0` init, `d = 0` returning `init` untouched,
//!   and mutated-input `assert_ne!` counterfactuals).
//! - Law 3: `Cosine3U8I32` (`OutBuf` and `PackedRet`) exact `0`-ULP `ET_EXEC` parity across
//!   `d = 0..=1537`, end-to-end Z3 `QF_BV` emitted-byte `ProvenEquivalent` (`< 30s`) plus
//!   1-byte `vinserti128` (`imm8: 0x01 -> 0x00`) mutant returning `TvVerdict::Counterexample` (`SAT`)
//!   and live `ET_EXEC` `assert_ne!` (plus mutated-element `assert_ne!`), and `objdump` hygiene
//!   confirming sunk `(v_dot1, v_n1_1, v_n2_1)`, `vpmulld == 0`, `rsp_mem == 0`, and clean
//!   `vpunpcklqdq` + `vinserti128` 3-way horizontal reduction.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::packed_base_reg_map;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredBlock, LoweredFunction, LoweredOp, SelectedClass,
    compile_x86_64_exec, compile_x86_64_object, select_function,
};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::Ult;
use zero::ir::ElemTy::{Bool, F32, I32, MemToken, Ptr, U8, U32, U64};
use zero::ir::{
    AluKind, ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, MachineOperand, NodeId,
    Op, PhysReg, RegionId, RegionKind, ValueDomain,
};
use zero::monoid::{
    TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const DENS_F32: [usize; 15] = [0, 1, 7, 8, 15, 16, 24, 31, 32, 33, 64, 128, 384, 768, 1536];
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
    b.res(root, vec![proj[1]]);
    b.finish(vec![F32])
}

fn build_f32_reduce_n_ir(name: &str, is_l2: bool, init_bits: u32) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, F32);
    let bb = b.buf("b", ReadOnly, F32);
    let n = b.param("n", U64);
    let mem = b.param("mem", MemToken);
    let slice_lim = b.min_slice_len(root, ba, bb);
    let lim = b.pn(root, U64, Op::Min(n, slice_lim));
    let c0_u64 = b.ci(root, U64, 0);
    let c0_f32 = b.cf32(root, init_bits);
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
    b.res(root, vec![proj[1]]);
    b.finish(vec![F32])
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
    let ca = b.pn(
        tb,
        I32,
        Op::Cast {
            val: la,
            to: I32,
            signed: false,
        },
    );
    let cb = b.pn(
        tb,
        I32,
        Op::Cast {
            val: lb,
            to: I32,
            signed: false,
        },
    );
    let md = b.pn(tb, I32, Op::Mul(ca, cb));
    let m1 = b.pn(tb, I32, Op::Mul(ca, ca));
    let m2 = b.pn(tb, I32, Op::Mul(cb, cb));
    let nd = b.pn(tb, I32, Op::Add(dot, md));
    let nn1 = b.pn(tb, I32, Op::Add(n1, m1));
    let nn2 = b.pn(tb, I32, Op::Add(n2, m2));
    let c1 = b.ci(tb, U64, 1);
    let ni = b.pn(tb, U64, Op::Add(i, c1));
    let cond = b.pn(tb, Bool, Op::Cmp(Ult, ni, lim));
    b.res(tb, vec![cond, ni, nd, nn1, nn2, tmem]);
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

fn objdump_intel(tag: &str, obj: &CompiledX86) -> String {
    let path = std::env::temp_dir().join(format!("zero_w10b_obj_{tag}_{}.o", std::process::id()));
    std::fs::write(&path, &obj.elf_bytes).expect("write obj");
    let stop_arg = format!("--stop-address=0x{:x}", obj.code_bytes.len());
    let out = Command::new("objdump")
        .args(["-d", "-M", "intel", &stop_arg])
        .arg(&path)
        .output()
        .expect("objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "objdump failed on {tag}");
    let full = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!full.contains("(bad)"), "objdump (bad) on {tag}:\n{full}");
    full
}

fn check_no_stack_mem(tag: &str, low: &LoweredFunction, obj: &CompiledX86) -> String {
    assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
    assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
    let text = objdump_intel(tag, obj);
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some((_, insn)) = lower.rsplit_once('\t') {
            assert!(!insn.contains("rsp"), "{tag}: rsp_mem in `{insn}`");
            assert!(!insn.contains("[rbp"), "{tag}: rbp_mem in `{insn}`");
        }
    }
    text
}

fn find_vec_pre_and_hred<'a>(
    tag: &str,
    low: &'a LoweredFunction,
    small_step: i64,
) -> (Vec<PhysReg>, Vec<PhysReg>, &'a LoweredBlock) {
    let (ult32_tgt, before_bcast, after_bcast) = low
        .blocks
        .iter()
        .find_map(|blk| {
            let br_idx = blk.instrs.iter().position(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::CmpBranch {
                        kind: CmpKind::Ult,
                        rhs: MachineOperand::Imm(32),
                        ..
                    }
                )
            })?;
            let target = match blk.instrs[br_idx].op {
                LoweredOp::CmpBranch { target_block, .. } => target_block,
                _ => unreachable!(),
            };
            let before_bcast: Vec<PhysReg> = blk.instrs[..br_idx]
                .iter()
                .filter_map(|ins| match ins.op {
                    LoweredOp::Broadcast { dst, .. } => Some(dst),
                    _ => None,
                })
                .collect();
            let after_bcast: Vec<PhysReg> = blk.instrs[br_idx + 1..]
                .iter()
                .filter_map(|ins| match ins.op {
                    LoweredOp::Broadcast { dst, .. } => Some(dst),
                    _ => None,
                })
                .collect();
            Some((target, before_bcast, after_bcast))
        })
        .unwrap_or_else(|| panic!("{tag}: missing vec_pre_blk Ult 32 branch"));

    let v1_hdr_pos = low
        .blocks
        .iter()
        .position(|b| {
            b.id == ult32_tgt
                && b.instrs.iter().any(|ins| {
                    matches!(
                        ins.op,
                        LoweredOp::CmpBranch {
                            kind: CmpKind::Ult | CmpKind::Uge,
                            rhs: MachineOperand::Imm(v),
                            ..
                        } if v == small_step
                    )
                })
        })
        .or_else(|| {
            low.blocks.iter().position(|b| {
                b.instrs.iter().any(|ins| {
                    matches!(
                        ins.op,
                        LoweredOp::CmpBranch {
                            kind: CmpKind::Uge,
                            rhs: MachineOperand::Imm(v),
                            ..
                        } if v == small_step
                    )
                })
            })
        })
        .unwrap_or_else(|| panic!("{tag}: missing v1_hdr"));
    let v1_hdr = &low.blocks[v1_hdr_pos];
    let hred_blk = if let Some(hred_id) = v1_hdr.instrs.iter().find_map(|ins| match ins.op {
        LoweredOp::CmpBranch {
            kind: CmpKind::Ult,
            rhs: MachineOperand::Imm(v),
            target_block,
            ..
        } if v == small_step => Some(target_block),
        _ => None,
    }) {
        low.blocks
            .iter()
            .find(|b| b.id == hred_id)
            .unwrap_or_else(|| panic!("{tag}: missing hred_blk"))
    } else if v1_hdr.instrs.iter().any(|ins| {
        matches!(
            ins.op,
            LoweredOp::CmpBranch {
                kind: CmpKind::Uge,
                rhs: MachineOperand::Imm(v),
                ..
            } if v == small_step
        )
    }) {
        low.blocks
            .get(v1_hdr_pos + 1)
            .unwrap_or_else(|| panic!("{tag}: missing fallthrough hred_blk after v1_hdr"))
    } else {
        panic!("{tag}: missing v1_hdr Ult/Uge {small_step} guard");
    };
    (before_bcast, after_bcast, hred_blk)
}

fn tree_fma_depth(d: usize) -> usize {
    if d == 0 { 5 } else { d.div_ceil(32) + 5 }
}

fn is_vinserti128_imm_bytes(s: &[u8]) -> Option<usize> {
    // 3-byte VEX: C4 [mm=00011] [pp=01] 38 modrm imm8
    if s.len() >= 6 && s[0] == 0xC4 && (s[1] & 0x1F) == 3 && (s[2] & 0x03) == 1 && s[3] == 0x38 {
        return Some(s.len() - 1);
    }
    None
}

#[test]
fn law1_f32_tree_hreduce_insn_count_sunk_acc_and_objdump_hygiene() {
    for (op_tag, is_l2, exp_op) in [
        ("f32_dot", false, TwoBufReduceOp::F32FmaDot),
        ("f32_l2", true, TwoBufReduceOp::F32L2Sq),
    ] {
        for (init_tag, init_bits, max_hred_insns, exp_fadds) in [
            ("pos0", 0x0000_0000u32, 7usize, 3usize),
            ("neg0", 0x8000_0000u32, 8usize, 4usize),
            ("nz125", 1.25f32.to_bits(), 8usize, 4usize),
        ] {
            let tag = format!("{op_tag}_{init_tag}");
            let f = build_f32_reduce_ir(&tag, is_l2, init_bits);
            let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true)
                .unwrap_or_else(|| panic!("{tag}: classify failed"));
            assert_eq!(spec.op, exp_op);
            assert!(validate_twobuf_reduce_spec(&spec));
            let map = packed_base_reg_map(&f, PROF).expect("regmap");
            let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec)
                .unwrap_or_else(|| panic!("{tag}: lower failed"));
            let obj = compile_x86_64_object(&low).expect("compile obj");
            let dis = check_no_stack_mem(&tag, &low, &obj);

            let (before_bcast, after_bcast, hred_blk) = find_vec_pre_and_hred(&tag, &low, 8);
            assert_eq!(
                before_bcast.len(),
                1,
                "{tag}: only v_acc0 must broadcast before Ult 32"
            );
            assert_eq!(
                after_bcast.len(),
                3,
                "{tag}: v_acc1..v_acc3 must sink strictly after Ult 32"
            );
            assert!(
                hred_blk.instrs.len() <= max_hred_insns,
                "{tag}: hred_blk has {} insns > {max_hred_insns}",
                hred_blk.instrs.len()
            );

            let shuf_cnt = hred_blk
                .instrs
                .iter()
                .filter(|ins| matches!(ins.op, LoweredOp::Shuffle { .. }))
                .count();
            let fadd_cnt = hred_blk
                .instrs
                .iter()
                .filter(|ins| {
                    matches!(
                        ins.op,
                        LoweredOp::Alu {
                            kind: AluKind::FAdd,
                            ..
                        }
                    )
                })
                .count();
            let vzero_cnt = hred_blk
                .instrs
                .iter()
                .filter(|ins| matches!(ins.op, LoweredOp::VZeroUpper))
                .count();
            assert_eq!(shuf_cnt, 3, "{tag}: expected 3 shuffles in hred_blk");
            assert_eq!(
                fadd_cnt, exp_fadds,
                "{tag}: expected {exp_fadds} FAdds in hred_blk"
            );
            assert_eq!(vzero_cnt, 1, "{tag}: expected 1 VZeroUpper in hred_blk");
            assert!(
                matches!(
                    hred_blk.instrs[hred_blk.instrs.len() - 2].class,
                    SelectedClass::Scalar32
                ),
                "{tag}: final FAdd before VZeroUpper must be Scalar32 vaddss"
            );

            assert!(dis.contains("vextracti128"), "{tag}: missing vextracti128");
            assert!(dis.contains("vaddps"), "{tag}: missing vaddps");
            assert!(dis.contains("vpshufd"), "{tag}: missing vpshufd");
            assert!(dis.contains("vaddss"), "{tag}: missing vaddss");
            assert!(dis.contains("vzeroupper"), "{tag}: missing vzeroupper");
        }
    }
}

#[test]
fn law2_f32_higham_tree_fma_depth_parity_and_ieee754_counterfactuals() {
    let _guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seed = 0x5A17_C1B7_2722_0A95u64 ^ 0x0420_B002u64;
    let u = 2.0f64.powi(-24);
    assert_eq!(tree_fma_depth(1536), 53);

    for (op_tag, is_l2, exp_op) in [
        ("f32_dot", false, TwoBufReduceOp::F32FmaDot),
        ("f32_l2", true, TwoBufReduceOp::F32L2Sq),
    ] {
        for (init_tag, init_val) in [("pos0", 0.0f32), ("nz125", 1.25f32)] {
            let tag = format!("{op_tag}_{init_tag}");
            let f = build_f32_reduce_ir(&tag, is_l2, init_val.to_bits());
            let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true).expect("classify");
            assert_eq!(spec.op, exp_op);
            let map = packed_base_reg_map(&f, PROF).expect("regmap");
            let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec).expect("lower");

            for &d in &DENS_F32 {
                let a: Vec<f32> = (0..d)
                    .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                    .collect();
                let b: Vec<f32> = (0..d)
                    .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                    .collect();

                let got = read_f32_le(&run_elf_exec(
                    &format!("{tag}_d{d}"),
                    &low,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32s(&a), pack_f32s(&b)],
                        ..ExecSpec::default()
                    },
                ));

                if d == 0 {
                    assert_eq!(
                        got.to_bits(),
                        init_val.to_bits(),
                        "{tag} d=0 must return init untouched"
                    );
                    continue;
                }

                let mut ref_exact = f64::from(init_val);
                let mut abs_cond = f64::from(init_val).abs();
                for (&x, &y) in a.iter().zip(&b) {
                    let (xf, yf) = (f64::from(x), f64::from(y));
                    let term = if is_l2 {
                        let diff = xf - yf;
                        diff * diff
                    } else {
                        xf * yf
                    };
                    ref_exact += term;
                    abs_cond += term.abs();
                }

                let extra_depth = usize::from(is_l2) * 2 + usize::from(init_val.to_bits() != 0);
                let k = (tree_fma_depth(d) + extra_depth) as f64;
                let gamma_k = (k * u) / (1.0 - k * u);
                let abs_err = (f64::from(got) - ref_exact).abs();
                let higham_bound = gamma_k * abs_cond;
                assert!(
                    abs_err <= higham_bound,
                    "{tag} d={d}: abs_err={abs_err:e} > Higham bound={higham_bound:e} (k={k})"
                );
            }
        }

        // IEEE-754 special values and counterfactuals (including true d = 0 via scalar n = 0).
        let f_pos0 = build_f32_reduce_ir(&format!("{op_tag}_ieee_pos0"), is_l2, 0x0000_0000);
        let f_pos0_n = build_f32_reduce_n_ir(&format!("{op_tag}_ieee_pos0_n"), is_l2, 0x0000_0000);
        let f_neg0_n = build_f32_reduce_n_ir(&format!("{op_tag}_ieee_neg0_n"), is_l2, 0x8000_0000);
        let f_nz_n =
            build_f32_reduce_n_ir(&format!("{op_tag}_ieee_nz_n"), is_l2, 1.25f32.to_bits());

        let low_pos0 = {
            let s = classify_twobuf_reduce_with_fp_flag(&f_pos0, None, true).expect("classify");
            let m = packed_base_reg_map(&f_pos0, PROF).expect("regmap");
            try_lower_twobuf_reduce_spec(&f_pos0, &m, PROF, &s).expect("lower")
        };
        let low_pos0_n = {
            let s = classify_twobuf_reduce_with_fp_flag(&f_pos0_n, None, true).expect("classify");
            let m = packed_base_reg_map(&f_pos0_n, PROF).expect("regmap");
            try_lower_twobuf_reduce_spec(&f_pos0_n, &m, PROF, &s).expect("lower")
        };
        let low_neg0_n = {
            let s = classify_twobuf_reduce_with_fp_flag(&f_neg0_n, None, true).expect("classify");
            let m = packed_base_reg_map(&f_neg0_n, PROF).expect("regmap");
            try_lower_twobuf_reduce_spec(&f_neg0_n, &m, PROF, &s).expect("lower")
        };
        let low_nz_n = {
            let s = classify_twobuf_reduce_with_fp_flag(&f_nz_n, None, true).expect("classify");
            let m = packed_base_reg_map(&f_nz_n, PROF).expect("regmap");
            try_lower_twobuf_reduce_spec(&f_nz_n, &m, PROF, &s).expect("lower")
        };

        // True d = 0 (n = 0) returns init untouched (including -0.0 vs +0.0 vs 1.25).
        let dummy_4 = vec![0.0f32];
        let out_d0_pos0 = read_f32_le(&run_elf_exec(
            &format!("{op_tag}_d0_pos0"),
            &low_pos0_n,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&dummy_4), pack_f32s(&dummy_4)],
                scalar_args: vec![0],
                ..ExecSpec::default()
            },
        ));
        let out_d0_neg0 = read_f32_le(&run_elf_exec(
            &format!("{op_tag}_d0_neg0"),
            &low_neg0_n,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&dummy_4), pack_f32s(&dummy_4)],
                scalar_args: vec![0],
                ..ExecSpec::default()
            },
        ));
        let out_d0_nz = read_f32_le(&run_elf_exec(
            &format!("{op_tag}_d0_nz"),
            &low_nz_n,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&dummy_4), pack_f32s(&dummy_4)],
                scalar_args: vec![0],
                ..ExecSpec::default()
            },
        ));
        assert_eq!(out_d0_pos0.to_bits(), 0x0000_0000u32);
        assert_eq!(out_d0_neg0.to_bits(), 0x8000_0000u32);
        assert_eq!(out_d0_nz.to_bits(), 1.25f32.to_bits());
        assert_ne!(out_d0_pos0.to_bits(), out_d0_neg0.to_bits());
        assert_ne!(out_d0_neg0.to_bits(), out_d0_nz.to_bits());

        // -0.0 init at d = 1 with [-0.0] * [0.0] returns -0.0 (preserving init_bits on d < 8).
        let out_d1_neg0_init = read_f32_le(&run_elf_exec(
            &format!("{op_tag}_d1_neg0_init"),
            &low_neg0_n,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&[-0.0f32]), pack_f32s(&[0.0f32])],
                scalar_args: vec![1],
                ..ExecSpec::default()
            },
        ));
        let exp_d1_neg0_init = if is_l2 { 0.0f32 } else { -0.0f32 };
        assert_eq!(out_d1_neg0_init.to_bits(), exp_d1_neg0_init.to_bits());

        // -0.0 input at d = 1 with +0.0 init matches scalar Rust sign bit.
        let got_nz_d1 = read_f32_le(&run_elf_exec(
            &format!("{op_tag}_neg0_d1"),
            &low_pos0,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&[-0.0f32]), pack_f32s(&[0.0f32])],
                ..ExecSpec::default()
            },
        ));
        let ref_nz_d1 = if is_l2 {
            let d = -0.0f32 - 0.0f32;
            0.0f32 + d * d
        } else {
            0.0f32 + (-0.0f32) * 0.0f32
        };
        assert_eq!(got_nz_d1.to_bits(), ref_nz_d1.to_bits());

        // NaN, +Inf, -Inf, and mutated finite counterfactuals at indices 0, 7, 31, 32.
        let d_edge = 64usize;
        let base_a: Vec<f32> = (0..d_edge).map(|k| 0.5 + (k as f32) * 0.03125).collect();
        let base_b: Vec<f32> = (0..d_edge).map(|k| 0.25 + (k as f32) * 0.015625).collect();
        let finite_out = read_f32_le(&run_elf_exec(
            &format!("{op_tag}_base64"),
            &low_pos0,
            &ExecSpec {
                buf_inputs: vec![pack_f32s(&base_a), pack_f32s(&base_b)],
                ..ExecSpec::default()
            },
        ));
        assert!(finite_out.is_finite());

        for &idx in &[0usize, 7, 31, 32] {
            let mut a_nan = base_a.clone();
            a_nan[idx] = f32::NAN;
            let got_nan = read_f32_le(&run_elf_exec(
                &format!("{op_tag}_nan_{idx}"),
                &low_pos0,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&a_nan), pack_f32s(&base_b)],
                    ..ExecSpec::default()
                },
            ));
            assert!(got_nan.is_nan(), "{op_tag} NaN idx={idx}");
            assert_ne!(got_nan.to_bits(), finite_out.to_bits());

            for &inf_val in &[f32::INFINITY, f32::NEG_INFINITY] {
                let mut a_inf = base_a.clone();
                a_inf[idx] = inf_val;
                let got_inf = read_f32_le(&run_elf_exec(
                    &format!("{op_tag}_inf_{idx}"),
                    &low_pos0,
                    &ExecSpec {
                        buf_inputs: vec![pack_f32s(&a_inf), pack_f32s(&base_b)],
                        ..ExecSpec::default()
                    },
                ));
                let exp_inf = if is_l2 { f32::INFINITY } else { inf_val };
                assert_eq!(got_inf, exp_inf, "{op_tag} Inf idx={idx}");
                assert_ne!(got_inf.to_bits(), finite_out.to_bits());
            }

            let mut a_mut = base_a.clone();
            a_mut[idx] += 3.5;
            let got_mut = read_f32_le(&run_elf_exec(
                &format!("{op_tag}_mut_{idx}"),
                &low_pos0,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&a_mut), pack_f32s(&base_b)],
                    ..ExecSpec::default()
                },
            ));
            assert_ne!(
                got_mut.to_bits(),
                finite_out.to_bits(),
                "{op_tag} mutated input counterfactual idx={idx}"
            );
        }
    }
}

#[test]
fn law3_cosine3_u8_sunk_acc_packed_hreduce_tv_mutant_and_parity() {
    let f_buf = build_cosine3_u8_ir("w10b_cos_buf", false);
    let f_pack = build_cosine3_u8_ir("w10b_cos_pack", true);

    let l_buf = select_function(&f_buf, None, None, PROF).expect("select cos_buf");
    let l_pack = select_function(&f_pack, None, None, PROF).expect("select cos_pack");

    for (tag, f, low, is_pack) in [
        ("cos_buf", &f_buf, &l_buf, false),
        ("cos_pack", &f_pack, &l_pack, true),
    ] {
        let obj = compile_x86_64_object(low).expect("compile obj");
        let dis = check_no_stack_mem(tag, low, &obj);

        let (before_bcast, after_bcast, hred_blk) = find_vec_pre_and_hred(tag, low, 16);
        assert_eq!(
            before_bcast.len(),
            3,
            "{tag}: (v_dot0, v_n1_0, v_n2_0) must broadcast before Ult 32"
        );
        assert_eq!(
            after_bcast.len(),
            3,
            "{tag}: (v_dot1, v_n1_1, v_n2_1) must sink strictly after Ult 32"
        );
        assert!(
            !hred_blk
                .instrs
                .iter()
                .any(|ins| matches!(ins.op, LoweredOp::SimdHReduceSum { .. })),
            "{tag}: hred_blk must not fall back to serial SimdHReduceSum"
        );
        assert!(
            hred_blk
                .instrs
                .iter()
                .any(|ins| matches!(ins.op, LoweredOp::Shuffle { mask, .. } if mask[0] == 0x6C && mask[2] == 1)),
            "{tag}: hred_blk must emit Pack(vpunpcklqdq)"
        );
        assert!(
            hred_blk
                .instrs
                .iter()
                .any(|ins| matches!(ins.op, LoweredOp::Shuffle { lanes: 32, .. })),
            "{tag}: hred_blk must emit Insert128(vinserti128)"
        );

        let mut dis_vpmulld = 0usize;
        let mut dis_vpunpcklqdq = 0usize;
        let mut dis_vinserti128 = 0usize;
        for line in dis.lines() {
            let lower = line.to_ascii_lowercase();
            let Some((_, insn)) = lower.rsplit_once('\t') else {
                continue;
            };
            let insn = insn.trim();
            if insn.starts_with("vpmulld") {
                dis_vpmulld += 1;
            }
            if insn.starts_with("vpunpcklqdq") {
                dis_vpunpcklqdq += 1;
            }
            if insn.starts_with("vinserti128") {
                dis_vinserti128 += 1;
            }
        }
        assert_eq!(dis_vpmulld, 0, "{tag}: vpmulld must be 0");
        assert_eq!(
            dis_vpunpcklqdq, 1,
            "{tag}: expected 1 vpunpcklqdq in packed 3-way hreduce"
        );
        assert!(
            dis_vinserti128 >= 1,
            "{tag}: expected vinserti128 in packed 3-way hreduce"
        );

        // End-to-end Z3 QF_BV emitted-byte ProvenEquivalent (< 30s).
        let _z3_guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t0 = Instant::now();
        let rep =
            verify_emitted_kernel_bytes(f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| panic!("{tag}: Z3 byte TV failed: {e}"));
        let z3_elapsed = t0.elapsed();
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: Z3 QF_BV emitted-byte TV must prove ProvenEquivalent"
        );
        assert!(
            z3_elapsed.as_secs_f64() < 30.0,
            "{tag}: Z3 TV took {:.2}s >= 30s",
            z3_elapsed.as_secs_f64()
        );

        // 1-byte mutant negative-knockout on vinserti128 (imm8: 0x01 -> 0x00):
        // must trigger Z3 Counterexample (SAT) AND diverge on live ET_EXEC.
        let start = obj.witness.layout.code_offset;
        let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
        let mut insert_imm_off = None;
        for blk in &obj.witness.blocks {
            let mut off = blk.byte_offset;
            for ins in &blk.instrs {
                let len = usize::from(ins.byte_len);
                if let Some(rel) = is_vinserti128_imm_bytes(&code[off..off + len]) {
                    insert_imm_off = Some(off + rel);
                }
                off += len;
            }
        }
        let imm_off = insert_imm_off.expect("locate vinserti128 imm8 byte");
        assert_eq!(obj.code_bytes[imm_off], 0x01);
        let mut mut_code = obj.code_bytes.clone();
        mut_code[imm_off] = 0x00;
        let mut_rep = verify_emitted_kernel_bytes(f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
            .unwrap_or_else(|e| panic!("{tag}: mutant Z3 TV error: {e}"));
        drop(_z3_guard);
        assert!(
            matches!(mut_rep.verdict, TvVerdict::Counterexample { .. }),
            "{tag}: 1-byte vinserti128 mutant must yield Counterexample (SAT), got {:?}",
            mut_rep.verdict
        );

        let a_mut_test: Vec<u8> = (0..64).map(|k| ((k * 7 + 3) & 0xFF) as u8).collect();
        let b_mut_test: Vec<u8> = (0..64).map(|k| ((k * 11 + 5) & 0xFF) as u8).collect();
        let mut a_elem_flipped = a_mut_test.clone();
        a_elem_flipped[17] ^= 0x1F;

        let spec_base = if is_pack {
            ExecSpec {
                buf_inputs: vec![a_mut_test.clone(), b_mut_test.clone()],
                ..ExecSpec::default()
            }
        } else {
            ExecSpec {
                buf_inputs: vec![a_mut_test.clone(), b_mut_test.clone(), vec![0u8; 12]],
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            }
        };
        let spec_elem_mut = if is_pack {
            ExecSpec {
                buf_inputs: vec![a_elem_flipped, b_mut_test],
                ..ExecSpec::default()
            }
        } else {
            ExecSpec {
                buf_inputs: vec![a_elem_flipped, b_mut_test, vec![0u8; 12]],
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            }
        };

        let exe = compile_x86_64_exec(low, &spec_base).expect("compile base exec");
        let base_bytes = run_live_elf_exec(&format!("{tag}_mut_base"), &exe.elf_bytes);
        let elem_mut_bytes = run_elf_exec(&format!("{tag}_elem_mut"), low, &spec_elem_mut);
        assert_ne!(
            base_bytes, elem_mut_bytes,
            "{tag}: live ET_EXEC must change when input element is mutated"
        );

        let elf_code_off = exe
            .elf_bytes
            .windows(exe.code_bytes.len())
            .position(|w| w == exe.code_bytes.as_slice())
            .expect("locate code_bytes in ET_EXEC");
        assert_eq!(exe.elf_bytes[elf_code_off + imm_off], 0x01);
        let mut mut_elf = exe.elf_bytes.clone();
        mut_elf[elf_code_off + imm_off] = 0x00;
        let code_mut_bytes = run_live_elf_exec(&format!("{tag}_code_mut"), &mut_elf);
        assert_ne!(
            base_bytes, code_mut_bytes,
            "{tag}: live ET_EXEC must diverge under 1-byte vinserti128 mutant"
        );
    }

    // Exact 0-ULP ET_EXEC parity across ALL d = 0..=1537 for both OutBuf and PackedRet.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 0x0420_B003u64;
    for d in 0usize..=1537 {
        let a: Vec<u8> = if d == 1536 || d == 1537 {
            vec![255u8; d]
        } else {
            (0..d)
                .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
                .collect()
        };
        let b: Vec<u8> = if d == 1536 {
            vec![255u8; d]
        } else if d == 1537 {
            vec![1u8; d]
        } else {
            (0..d)
                .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
                .collect()
        };

        let ref_dot: i32 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .sum();
        let ref_n1: i32 = a.iter().map(|&x| i32::from(x) * i32::from(x)).sum();
        let ref_n2: i32 = b.iter().map(|&y| i32::from(y) * i32::from(y)).sum();

        let out_buf = run_elf_exec(
            &format!("cos_buf_d{d}"),
            &l_buf,
            &ExecSpec {
                buf_inputs: vec![a.clone(), b.clone(), vec![0u8; 12]],
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            },
        );
        let b_dot = i32::from_le_bytes(out_buf[0..4].try_into().unwrap());
        let b_n1 = i32::from_le_bytes(out_buf[4..8].try_into().unwrap());
        let b_n2 = i32::from_le_bytes(out_buf[8..12].try_into().unwrap());
        assert_eq!(
            (b_dot, b_n1, b_n2),
            (ref_dot, ref_n1, ref_n2),
            "cos_buf d={d}: 0-ULP parity"
        );

        let out_pack = run_elf_exec(
            &format!("cos_pack_d{d}"),
            &l_pack,
            &ExecSpec {
                buf_inputs: vec![a, b],
                ..ExecSpec::default()
            },
        );
        let rax = read_u64_le(&out_pack[0..8]);
        let rdx = read_i64_le(&out_pack[8..16]);
        let p_dot = (rax & 0xFFFF_FFFF) as u32 as i32;
        let p_n1 = (rax >> 32) as u32 as i32;
        let p_n2 = rdx as i32;
        assert_eq!(
            (p_dot, p_n1, p_n2),
            (ref_dot, ref_n1, ref_n2),
            "cos_pack d={d}: 0-ULP parity"
        );
    }
}
