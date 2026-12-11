#![forbid(unsafe_code)]

//! Wave v0.4.19 Lane A (`W9A`) `vpmaddwd` + 1-`ymm` `F32` tail + `block_is_xmm16_only` laws:
//! - Law 1: `WidenMulU8I32`, `SubSqU8I32`, `Cosine3U8I32` (`OutBuf`, `PackedRet`, `CosineF32`):
//!   exact 0-ULP `ET_EXEC` parity across `u8` `[0, 255]` (`0, 1, 255` + SplitMix64 `d=0..1537`),
//!   Z3 `QF_BV` emitted-byte `UNSAT` (`ProvenEquivalent`), targeted 1-byte `vpmaddwd` (`0xF5`)
//!   mutant returning `TvVerdict::Counterexample` (`SAT`) AND live `ET_EXEC` `assert_ne!` on
//!   BOTH `WidenMulU8I32` and `SubSqU8I32`, plus machine-code hygiene (`vpmulld == 0`,
//!   `vpmaddwd >= 2`, `rsp_mem == 0`, contracted zero-trip prologue).
//! - Law 2: `F32FmaDot` and `F32L2Sq` 1-`ymm` 8-lane `v1_blk` active on `8 <= d < 32`
//!   (`v_acc1..v_acc3` untouched, `rsp_mem == 0`, exact parity vs reference).
//! - Law 3: `block_is_xmm16_only` counterfactual via `zero::asm::block_is_xmm16_only`:
//!   `true` on pure 16B `U8` scan block yielding `0` `vzeroupper` / `used_ymm == false`;
//!   `false` on `hex_encode` 32B store and `twobuf_reduce` `LoadExtend VecI16x16`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::packed_base_reg_map;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass,
    block_is_xmm16_only, compile_x86_64_exec, compile_x86_64_object, select_function,
};
use zero::cli::cargo_wrap::epilogue::factor_post_epilogue;
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Eq, Ult};
use zero::ir::ElemTy::{Bool, F32, I32, MemToken, Ptr, U8, U16, U32, U64};
use zero::ir::{
    AluKind, ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, MachineOp, MachineOperand,
    NodeId, Op, PhysReg, RegMap, RegionId, RegionKind, ValueDomain,
};
use zero::monoid::{
    TwoBufPostEpilogue, TwoBufReduceOp, classify_twobuf_reduce_with_fp_flag,
    validate_twobuf_reduce_spec,
};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const DENS_U8: [usize; 16] = [
    0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 127, 255, 511, 1024, 1537,
];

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

fn build_u8_i32_ir(name: &str, is_subsq: bool, epi: TwoBufPostEpilogue) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let bb = b.buf("b", ReadOnly, U8);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_acc = b.ci(root, I32, 0);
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
    let term = if is_subsq {
        let d = b.pn(tb, I32, Op::Sub(ca, cb));
        b.pn(tb, I32, Op::Mul(d, d))
    } else {
        b.pn(tb, I32, Op::Mul(ca, cb))
    };
    let next_acc = b.pn(tb, I32, Op::Add(acc, term));
    let c1 = b.ci(tb, U64, 1);
    let next_i = b.pn(tb, U64, Op::Add(i, c1));
    let cond = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
    b.res(tb, vec![cond, next_i, next_acc, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_u64, c0_acc, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    let acc_out = proj[1];
    let ret = if epi == TwoBufPostEpilogue::NegI32 {
        b.pn(root, I32, Op::Neg(acc_out))
    } else {
        acc_out
    };
    b.res(root, vec![ret]);
    b.finish(vec![I32])
}

#[derive(Clone, Copy)]
enum CosineForm {
    OutBuf,
    PackedRet,
    CosineF32,
}

fn build_cosine3_u8_ir(name: &str, form: CosineForm) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let bb = b.buf("b", ReadOnly, U8);
    let out_buf = matches!(form, CosineForm::OutBuf).then(|| b.buf("out", MutNoAlias, I32));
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
    match form {
        CosineForm::OutBuf => {
            let ob = out_buf.expect("out_buf");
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
        }
        CosineForm::PackedRet => {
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
        CosineForm::CosineF32 => {
            let df = b.pn(
                root,
                F32,
                Op::Cast {
                    val: pdot,
                    to: F32,
                    signed: true,
                },
            );
            let f1 = b.pn(
                root,
                F32,
                Op::Cast {
                    val: pn1,
                    to: F32,
                    signed: true,
                },
            );
            let f2 = b.pn(
                root,
                F32,
                Op::Cast {
                    val: pn2,
                    to: F32,
                    signed: true,
                },
            );
            let s1 = b.pn(root, F32, Op::FSqrt(f1));
            let s2 = b.pn(root, F32, Op::FSqrt(f2));
            let den = b.pn(root, F32, Op::Mul(s1, s2));
            let cos = b.pn(root, F32, Op::Div(df, den));
            b.res(root, vec![cos]);
            b.finish(vec![F32])
        }
    }
}

fn build_f32_reduce_ir(name: &str, is_l2: bool) -> Function {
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
    b.res(root, vec![proj[1]]);
    b.finish(vec![F32])
}

fn build_hex_encode_1d_ir() -> Function {
    let mut f = Function::new("hex_encode_1d");
    let d8 = ValueDomain::range(0, 255);
    let d16 = ValueDomain::range(0, 65_535);
    f.add_buf(BufDecl {
        id: 0,
        name: "src".to_owned(),
        access: ReadOnly,
        elem_ty: U8,
        lanes: 0,
        static_len: None,
        domain: d8,
        pre_init: true,
        alias_group: 0,
    });
    f.add_buf(BufDecl {
        id: 1,
        name: "out".to_owned(),
        access: MutNoAlias,
        elem_ty: U16,
        lanes: 0,
        static_len: None,
        domain: d16,
        pre_init: false,
        alias_group: 1,
    });
    let root = f.root_region;
    let mem = f.push_node(root, MemToken, Op::MemInit);
    let n = f.add_param("n", U64, ValueDomain::range(0, 4096));
    let l0 = f.push_node(root, U64, Op::SliceLen(0));
    let l1 = f.push_node(root, U64, Op::SliceLen(1));
    let lmin = f.push_node(root, U64, Op::Min(l0, l1));
    let lim_root = f.push_node(root, U64, Op::Min(n, lmin));
    let c0 = f.push_node(root, U64, Op::ConstInt(0));
    let pred = f.push_node(root, Bool, Op::Cmp(CmpKind::Ugt, lim_root, c0));
    let gtys = [MemToken, U64];
    let tys = [MemToken, U64, U64];
    let br_skip = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let skip_args: Vec<NodeId> = gtys
        .iter()
        .map(|&t| f.add_region_arg(br_skip, t, None))
        .collect();
    f.set_results(br_skip, vec![skip_args[0]]);
    let br_run = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let run_args: Vec<NodeId> = gtys
        .iter()
        .map(|&t| f.add_region_arg(br_run, t, None))
        .collect();
    let tb = f.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let args: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    let (tmem, i, lim) = (args[0], args[1], args[2]);
    let byte = f.push_node(
        tb,
        U8,
        Op::Load {
            buf: 0,
            idx: i,
            mem: tmem,
        },
    );
    let c4 = f.push_node(tb, U8, Op::ConstInt(4));
    let c15 = f.push_node(tb, U8, Op::ConstInt(15));
    let c10 = f.push_node(tb, U8, Op::ConstInt(10));
    let c48 = f.push_node(tb, U8, Op::ConstInt(48));
    let c87 = f.push_node(tb, U8, Op::ConstInt(87));
    let hi = f.push_node(tb, U8, Op::Ushr(byte, c4));
    let lo = f.push_node(tb, U8, Op::BitAnd(byte, c15));
    let hi_lt = f.push_node(tb, Bool, Op::Cmp(Ult, hi, c10));
    let lo_lt = f.push_node(tb, Bool, Op::Cmp(Ult, lo, c10));
    let hi_a = f.push_node(tb, U8, Op::Add(hi, c48));
    let hi_b = f.push_node(tb, U8, Op::Add(hi, c87));
    let lo_a = f.push_node(tb, U8, Op::Add(lo, c48));
    let lo_b = f.push_node(tb, U8, Op::Add(lo, c87));
    let hi_c = f.push_node(
        tb,
        U8,
        Op::Select {
            cond: hi_lt,
            t_val: hi_a,
            f_val: hi_b,
        },
    );
    let lo_c = f.push_node(
        tb,
        U8,
        Op::Select {
            cond: lo_lt,
            t_val: lo_a,
            f_val: lo_b,
        },
    );
    let hi16 = f.push_node(
        tb,
        U16,
        Op::Cast {
            val: hi_c,
            to: U16,
            signed: false,
        },
    );
    let lo16 = f.push_node(
        tb,
        U16,
        Op::Cast {
            val: lo_c,
            to: U16,
            signed: false,
        },
    );
    let sh8 = f.push_node(tb, U16, Op::ConstInt(8));
    let lo_sh = f.push_node(tb, U16, Op::Shl(lo16, sh8));
    let pair = f.push_node(tb, U16, Op::BitOr(hi16, lo_sh));
    let nm = f.push_node(
        tb,
        MemToken,
        Op::Store {
            buf: 1,
            idx: i,
            val: pair,
            mem: tmem,
        },
    );
    let c1 = f.push_node(tb, U64, Op::ConstInt(1));
    let ni = f.push_node(tb, U64, Op::Add(i, c1));
    let cond = f.push_node(tb, Bool, Op::Cmp(Ult, ni, lim));
    f.set_results(tb, vec![cond, nm, ni, lim]);
    let th = f.push_node(
        br_run,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: vec![run_args[0], c0, run_args[1]],
            output_tys: tys.to_vec(),
        },
    );
    if let Some(r) = f.regions.get_mut(tb) {
        r.kind = RegionKind::ThetaBody { theta_node: th };
    }
    let th_mem = f.push_node(
        br_run,
        MemToken,
        Op::Project {
            owner: th,
            index: 0,
        },
    );
    f.set_results(br_run, vec![th_mem]);
    let _g = f.push_node(
        root,
        MemToken,
        Op::Gamma {
            pred,
            inputs: vec![mem, lim_root],
            branches: vec![br_skip, br_run],
            output_tys: vec![MemToken],
        },
    );
    f.set_results(root, vec![]);
    f.validate().expect("hex_encode IR must validate");
    f
}

fn read_i64_le(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(bytes[..8].try_into().expect("8-byte i64"))
}

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("8-byte u64"))
}

fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes[..4].try_into().expect("4-byte f32"))
}

fn pack_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn run_elf_exec(tag: &str, low: &LoweredFunction, spec: &ExecSpec) -> Vec<u8> {
    let exe = compile_x86_64_exec(low, spec).unwrap_or_else(|e| panic!("{tag}: exec build: {e:?}"));
    run_live_elf_exec(tag, &exe.elf_bytes)
}

fn objdump_intel(tag: &str, obj: &CompiledX86) -> String {
    let path = std::env::temp_dir().join(format!("zero_w9a_obj_{tag}_{}.o", std::process::id()));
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

fn is_vpmaddwd_bytes(s: &[u8]) -> Option<usize> {
    if s.len() >= 4 && s[0] == 0xC5 && s[2] == 0xF5 {
        return Some(2);
    }
    if s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 1 && s[3] == 0xF5 {
        return Some(3);
    }
    None
}

fn is_vpmulld_bytes(s: &[u8]) -> bool {
    s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 2 && s[3] == 0x40
}

fn is_vzeroupper_bytes(s: &[u8]) -> bool {
    s == [0xC5, 0xF8, 0x77]
}

fn is_vex_ymm_bytes(s: &[u8]) -> bool {
    if s.len() >= 3 && s[0] == 0xC5 {
        (s[1] & 0x04) != 0 && s != [0xC5, 0xF8, 0x77]
    } else if s.len() >= 4 && s[0] == 0xC4 {
        (s[2] & 0x04) != 0
    } else {
        false
    }
}

fn check_u8_vpmaddwd_machine_hygiene(
    tag: &str,
    low: &LoweredFunction,
    obj: &CompiledX86,
    min_vpmaddwd: usize,
) -> Vec<usize> {
    assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
    assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
    assert!(
        !low.blocks[0].instrs.iter().any(|ins| matches!(
            ins.op,
            LoweredOp::CmpBranch {
                rhs: MachineOperand::Imm(0),
                ..
            }
        )),
        "{tag}: blocks[0] must contract outer zero-trip Imm(0) guard"
    );
    assert!(
        low.blocks[0].instrs.iter().any(|ins| matches!(
            ins.op,
            LoweredOp::CmpBranch {
                rhs: MachineOperand::Imm(16),
                ..
            }
        )),
        "{tag}: blocks[0] must enter precheck Imm(16) directly"
    );

    let text = objdump_intel(tag, obj);
    let mut dis_vpmaddwd = 0usize;
    let mut dis_vpmulld = 0usize;
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        let Some((_, insn)) = lower.rsplit_once('\t') else {
            continue;
        };
        let insn = insn.trim();
        assert!(
            !insn.contains("rsp"),
            "{tag}: rsp_mem/stack access in `{insn}`"
        );
        assert!(
            !insn.contains("[rbp"),
            "{tag}: rbp frame access in `{insn}`"
        );
        if insn.starts_with("vpmaddwd") {
            dis_vpmaddwd += 1;
        }
        if insn.starts_with("vpmulld") {
            dis_vpmulld += 1;
        }
    }
    assert_eq!(dis_vpmulld, 0, "{tag}: objdump found vpmulld");
    assert!(
        dis_vpmaddwd >= min_vpmaddwd,
        "{tag}: objdump vpmaddwd={dis_vpmaddwd} < {min_vpmaddwd}"
    );

    let start = obj.witness.layout.code_offset;
    let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
    let mut vpmaddwd_opc_offsets = Vec::new();
    let mut raw_vpmulld = 0usize;
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            if is_vpmulld_bytes(s) {
                raw_vpmulld += 1;
            }
            if let Some(opc_rel) = is_vpmaddwd_bytes(s) {
                vpmaddwd_opc_offsets.push(off + opc_rel);
            }
            off += len;
        }
    }
    assert_eq!(raw_vpmulld, 0, "{tag}: raw VEX vpmulld != 0");
    assert_eq!(
        vpmaddwd_opc_offsets.len(),
        dis_vpmaddwd,
        "{tag}: witness vpmaddwd count mismatch"
    );
    vpmaddwd_opc_offsets
}

#[test]
fn law1_vpmaddwd_u8_i32_parity_tv_1byte_kill_and_hygiene() {
    let f_dot = build_u8_i32_ir("w9a_dot_u8", false, TwoBufPostEpilogue::IdentityI32);
    let f_subsq = build_u8_i32_ir("w9a_subsq_u8", true, TwoBufPostEpilogue::IdentityI32);
    let f_cos_buf = build_cosine3_u8_ir("w9a_cos_buf", CosineForm::OutBuf);
    let f_cos_pack = build_cosine3_u8_ir("w9a_cos_pack", CosineForm::PackedRet);
    let f_cos_f32 = build_cosine3_u8_ir("w9a_cos_f32", CosineForm::CosineF32);
    let factored_cos = factor_post_epilogue(&f_cos_f32).expect("factor Cosine3F32");
    let f_cos_int = factored_cos.f_int;

    let l_dot = select_function(&f_dot, None, None, PROF).expect("select dot");
    let l_subsq = select_function(&f_subsq, None, None, PROF).expect("select subsq");
    let l_cos_buf = select_function(&f_cos_buf, None, None, PROF).expect("select cos_buf");
    let l_cos_pack = select_function(&f_cos_pack, None, None, PROF).expect("select cos_pack");
    let l_cos_int = select_function(&f_cos_int, None, None, PROF).expect("select cos_int");

    let mut vpmaddwd_offs_dot = Vec::new();
    let mut vpmaddwd_offs_subsq = Vec::new();
    for (tag, f, low, min_mad) in [
        ("dot", &f_dot, &l_dot, 2usize),
        ("subsq", &f_subsq, &l_subsq, 2usize),
        ("cos_buf", &f_cos_buf, &l_cos_buf, 6usize),
        ("cos_pack", &f_cos_pack, &l_cos_pack, 6usize),
        ("cos_int", &f_cos_int, &l_cos_int, 6usize),
    ] {
        let obj = compile_x86_64_object(low).expect("compile obj");
        let offs = check_u8_vpmaddwd_machine_hygiene(tag, low, &obj, min_mad);
        if tag == "dot" {
            vpmaddwd_offs_dot = offs;
        } else if tag == "subsq" {
            vpmaddwd_offs_subsq = offs;
        }
        let rep =
            verify_emitted_kernel_bytes(f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| panic!("{tag}: Z3 byte TV failed: {e}"));
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: Z3 QF_BV emitted-byte TV must prove UNSAT"
        );
    }

    // Targeted 1-byte vpmaddwd (0xF5 -> 0xD5 vpmullw) mutant kill: BOTH Z3 SAT and live ET_EXEC assert_ne!
    for (tag, f, low, offs, a_vec, b_vec) in [
        (
            "dot_mutant",
            &f_dot,
            &l_dot,
            &vpmaddwd_offs_dot,
            vec![255u8; 32],
            vec![255u8; 32],
        ),
        (
            "subsq_mutant",
            &f_subsq,
            &l_subsq,
            &vpmaddwd_offs_subsq,
            vec![0u8; 32],
            vec![255u8; 32],
        ),
    ] {
        let obj = compile_x86_64_object(low).expect("compile obj");
        let opc_off = offs[0];
        assert_eq!(
            obj.code_bytes[opc_off], 0xF5,
            "{tag}: expected 0xF5 vpmaddwd"
        );
        let mut mut_code = obj.code_bytes.clone();
        mut_code[opc_off] = 0xD5;
        let mut_rep = verify_emitted_kernel_bytes(f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
            .unwrap_or_else(|e| panic!("{tag}: mutant Z3 TV error: {e}"));
        assert!(
            matches!(mut_rep.verdict, TvVerdict::Counterexample { .. }),
            "{tag}: 1-byte vpmaddwd (0xF5 -> 0xD5) mutant must yield Counterexample (SAT), got {:?}",
            mut_rep.verdict
        );

        let spec = ExecSpec {
            buf_inputs: vec![a_vec, b_vec],
            ..ExecSpec::default()
        };
        let exe = compile_x86_64_exec(low, &spec).expect("compile exec");
        let base_out = read_i64_le(&run_live_elf_exec(&format!("{tag}_base"), &exe.elf_bytes));
        let elf_code_off = exe
            .elf_bytes
            .windows(exe.code_bytes.len())
            .position(|w| w == exe.code_bytes.as_slice())
            .expect("locate code_bytes in ET_EXEC ELF");
        assert_eq!(exe.elf_bytes[elf_code_off + opc_off], 0xF5);
        let mut mut_elf = exe.elf_bytes.clone();
        mut_elf[elf_code_off + opc_off] = 0xD5;
        let mut_out = read_i64_le(&run_live_elf_exec(&format!("{tag}_mut"), &mut_elf));
        assert_ne!(
            base_out, mut_out,
            "{tag}: live ET_EXEC output must diverge under 1-byte vpmaddwd mutant"
        );
    }

    // Exact 0-ULP ET_EXEC parity across boundary [0, 1, 255] and SplitMix64 d=0..=1537.
    let mut seed = 0x5A17_C1B7_2722_0A95u64 ^ 0x0419_A001u64;
    for (b_tag, a_val, b_val) in [
        ("zero", 0u8, 0u8),
        ("one", 1u8, 1u8),
        ("max", 255u8, 255u8),
        ("zero_vs_255", 0u8, 255u8),
    ] {
        for &d in &[0usize, 1, 15, 16, 31, 32, 33, 64, 1537] {
            let a = vec![a_val; d];
            let b = vec![b_val; d];
            verify_u8_parity(
                &format!("bnd_{b_tag}_{d}"),
                &a,
                &b,
                (&l_dot, &l_subsq, &l_cos_buf, &l_cos_pack, &l_cos_int),
            );
        }
    }
    for &d in &DENS_U8 {
        let a: Vec<u8> = (0..d)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let b: Vec<u8> = (0..d)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        verify_u8_parity(
            &format!("rand_{d}"),
            &a,
            &b,
            (&l_dot, &l_subsq, &l_cos_buf, &l_cos_pack, &l_cos_int),
        );
    }
}

fn verify_u8_parity(
    tag: &str,
    a: &[u8],
    b: &[u8],
    lows: (
        &LoweredFunction,
        &LoweredFunction,
        &LoweredFunction,
        &LoweredFunction,
        &LoweredFunction,
    ),
) {
    let (l_dot, l_subsq, l_cos_buf, l_cos_pack, l_cos_int) = lows;
    let ref_dot: i32 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum();
    let ref_subsq: i32 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let diff = i32::from(x) - i32::from(y);
            diff * diff
        })
        .sum();
    let ref_n1: i32 = a.iter().map(|&x| i32::from(x) * i32::from(x)).sum();
    let ref_n2: i32 = b.iter().map(|&y| i32::from(y) * i32::from(y)).sum();

    let spec_u8 = ExecSpec {
        buf_inputs: vec![a.to_vec(), b.to_vec()],
        ..ExecSpec::default()
    };
    assert_eq!(
        read_i64_le(&run_elf_exec(&format!("{tag}_dot"), l_dot, &spec_u8)),
        i64::from(ref_dot),
        "{tag}: dot parity"
    );
    assert_eq!(
        read_i64_le(&run_elf_exec(&format!("{tag}_subsq"), l_subsq, &spec_u8)),
        i64::from(ref_subsq),
        "{tag}: subsq parity"
    );

    let spec_buf = ExecSpec {
        buf_inputs: vec![a.to_vec(), b.to_vec(), vec![0u8; 12]],
        primary_out_buf: Some(2),
        ..ExecSpec::default()
    };
    let out_buf = run_elf_exec(&format!("{tag}_cos_buf"), l_cos_buf, &spec_buf);
    let b_dot = i32::from_le_bytes(out_buf[0..4].try_into().unwrap());
    let b_n1 = i32::from_le_bytes(out_buf[4..8].try_into().unwrap());
    let b_n2 = i32::from_le_bytes(out_buf[8..12].try_into().unwrap());
    assert_eq!(
        (b_dot, b_n1, b_n2),
        (ref_dot, ref_n1, ref_n2),
        "{tag}: cos_buf"
    );

    for (k_tag, low_p) in [("cos_pack", l_cos_pack), ("cos_int", l_cos_int)] {
        let out_p = run_elf_exec(&format!("{tag}_{k_tag}"), low_p, &spec_u8);
        let rax = read_u64_le(&out_p[0..8]);
        let rdx = read_i64_le(&out_p[8..16]);
        let p_dot = (rax & 0xFFFF_FFFF) as u32 as i32;
        let p_n1 = (rax >> 32) as u32 as i32;
        let p_n2 = rdx as i32;
        assert_eq!(
            (p_dot, p_n1, p_n2),
            (ref_dot, ref_n1, ref_n2),
            "{tag}: {k_tag}"
        );
        let ref_cos = TwoBufPostEpilogue::eval_cosine3_f32(ref_dot, ref_n1, ref_n2);
        let got_cos = TwoBufPostEpilogue::eval_cosine3_f32(p_dot, p_n1, p_n2);
        assert_eq!(
            got_cos.to_bits(),
            ref_cos.to_bits(),
            "{tag}: {k_tag} CosineF32 0-ULP"
        );
    }
}

fn check_1vec_f32_v1_blk(tag: &str, low: &LoweredFunction, obj: &CompiledX86) {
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

    // vec_pre_blk must branch on Ult < 32 BEFORE initializing v_acc1..v_acc3.
    let (ult32_tgt, init_bcast_vecs) = low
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
            assert_eq!(
                before_bcast.len(),
                1,
                "{tag}: only v_acc0 initialized before Ult 32"
            );
            assert_eq!(
                after_bcast.len(),
                3,
                "{tag}: v_acc1..v_acc3 initialized after Ult 32"
            );
            Some((target, (before_bcast[0], after_bcast)))
        })
        .expect("missing vec_pre_blk Ult 32 branch");

    let (v_acc0, v_acc_rest) = init_bcast_vecs;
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
                            rhs: MachineOperand::Imm(8),
                            ..
                        }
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
                            rhs: MachineOperand::Imm(8),
                            ..
                        }
                    )
                })
            })
        })
        .expect("v1_hdr pos");
    let v1_hdr = &low.blocks[v1_hdr_pos];
    let v1_blk = if v1_hdr.id == ult32_tgt {
        &low.blocks[v1_hdr_pos + 1]
    } else {
        low.blocks
            .iter()
            .find(|b| b.id == ult32_tgt)
            .expect("v1_blk")
    };
    assert!(
        v1_hdr.instrs.iter().any(|ins| matches!(
            ins.op,
            LoweredOp::CmpBranch {
                kind: CmpKind::Ult | CmpKind::Uge,
                rhs: MachineOperand::Imm(8),
                ..
            }
        )),
        "{tag}: v1_hdr must guard < 8 or >= 8"
    );
    let mut fma_dsts = BTreeSet::new();
    let mut used_vecs = BTreeSet::new();
    for ins in &v1_blk.instrs {
        match ins.op {
            LoweredOp::Load {
                dst, vec_lanes: 8, ..
            } => {
                used_vecs.insert(dst);
            }
            LoweredOp::Fma { dst, a, b, c } => {
                used_vecs.extend([dst, a, b, c]);
                fma_dsts.insert(dst);
            }
            LoweredOp::Alu { dst, lhs, rhs, .. } if ins.class == SelectedClass::VecF32x8 => {
                used_vecs.extend([dst, lhs]);
                if let MachineOperand::Reg(r) = rhs {
                    used_vecs.insert(r);
                }
            }
            _ => {}
        }
    }
    assert_eq!(
        fma_dsts.len(),
        1,
        "{tag}: v1_blk must use only 1 accumulator ymm"
    );
    assert!(
        fma_dsts.contains(&v_acc0),
        "{tag}: v1_blk accumulator must be v_acc0"
    );
    for extra in &v_acc_rest {
        assert!(
            !used_vecs.contains(extra),
            "{tag}: v1_blk touched v_acc1..v_acc3"
        );
    }
    assert!(used_vecs.len() <= 3, "{tag}: v1_blk used > 3 ymm regs");
}

#[test]
fn law2_f32_1vec_8lane_v1_blk_and_parity() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 0x0419_A002u64;
    for (tag, is_l2, exp_op) in [
        ("f32_dot", false, TwoBufReduceOp::F32FmaDot),
        ("f32_l2", true, TwoBufReduceOp::F32L2Sq),
    ] {
        let f = build_f32_reduce_ir(tag, is_l2);
        let spec = classify_twobuf_reduce_with_fp_flag(&f, None, true).expect("classify f32");
        assert_eq!(spec.op, exp_op);
        assert!(validate_twobuf_reduce_spec(&spec));
        let map = packed_base_reg_map(&f, PROF).expect("regmap");
        let low = try_lower_twobuf_reduce_spec(&f, &map, PROF, &spec).expect("lower f32");
        let obj = compile_x86_64_object(&low).expect("compile obj");
        check_1vec_f32_v1_blk(tag, &low, &obj);

        let mut prev_bits = None;
        for &d in &[8usize, 9, 15, 16, 23, 24, 31] {
            // Dyadic exact-f32 check (0-ULP when non-negative products/squares stay exact).
            let a_exact: Vec<f32> = (0..d).map(|k| ((k % 7) as f32) * 0.25).collect();
            let b_exact: Vec<f32> = (0..d).map(|k| ((k % 5) as f32) * 0.5).collect();
            let mut ref_exact = 0.0f32;
            for (&x, &y) in a_exact.iter().zip(&b_exact) {
                ref_exact += if is_l2 { (x - y) * (x - y) } else { x * y };
            }
            let got_exact = read_f32_le(&run_elf_exec(
                &format!("{tag}_dyadic_{d}"),
                &low,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&a_exact), pack_f32s(&b_exact)],
                    ..ExecSpec::default()
                },
            ));
            assert_eq!(
                got_exact.to_bits(),
                ref_exact.to_bits(),
                "{tag} d={d}: dyadic exact 0-ULP parity"
            );

            // SplitMix64 randomized parity over 8 <= d < 32.
            let a_rnd: Vec<f32> = (0..d)
                .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                .collect();
            let b_rnd: Vec<f32> = (0..d)
                .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                .collect();
            let mut ref_sum = 0.0f64;
            for (&x, &y) in a_rnd.iter().zip(&b_rnd) {
                let (xf, yf) = (f64::from(x), f64::from(y));
                ref_sum += if is_l2 {
                    (xf - yf) * (xf - yf)
                } else {
                    xf * yf
                };
            }
            let got_rnd = read_f32_le(&run_elf_exec(
                &format!("{tag}_rnd_{d}"),
                &low,
                &ExecSpec {
                    buf_inputs: vec![pack_f32s(&a_rnd), pack_f32s(&b_rnd)],
                    ..ExecSpec::default()
                },
            ));
            let rel_err = (f64::from(got_rnd) - ref_sum).abs() / ref_sum.abs().max(1.0);
            assert!(rel_err < 1e-5, "{tag} d={d}: rel_err={rel_err}");
            if let Some(pb) = prev_bits {
                assert_ne!(
                    pb,
                    got_rnd.to_bits(),
                    "{tag} d={d}: counterfactual collision"
                );
            }
            prev_bits = Some(got_rnd.to_bits());
        }
    }
}

#[test]
fn law3_block_is_xmm16_only_counterfactual_and_zero_vzeroupper() {
    // 1. Positive case: pure 16B U8 scan block -> block_is_xmm16_only == true, 0 vzeroupper, 0 YMM.
    let mut f_scan = Function::new("xmm16_u8_scan_blk");
    f_scan.add_buf(BufDecl {
        id: 0,
        name: "buf".to_owned(),
        access: ReadOnly,
        elem_ty: U8,
        lanes: 16,
        static_len: Some(16),
        domain: ValueDomain::range(0, 255),
        pre_init: true,
        alias_group: 0,
    });
    let _ = f_scan.add_param("buf", Ptr, ValueDomain::top());
    f_scan.params.last_mut().expect("buf param").buf = Some(0);
    f_scan.set_results(f_scan.root_region, vec![]);

    let v0 = PhysReg::vec(0);
    let v1 = PhysReg::vec(1);
    let rm_scan = RegMap {
        profile: PROF,
        buf_regs: BTreeMap::from([(0u8, PhysReg::gpr(0))]),
        peak_gprs: 1,
        peak_vecs: 2,
        ..RegMap::default()
    };
    let scan_blk = LoweredBlock {
        id: 0,
        region: f_scan.root_region,
        align16: false,
        is_loop_header: false,
        instrs: vec![
            LoweredInstr {
                op: LoweredOp::Load {
                    dst: v0,
                    buf: 0,
                    idx: None,
                    disp: 0,
                    elem_ty: U8,
                    vec_lanes: 16,
                },
                class: SelectedClass::VecU8x32,
                source_node: None,
                witness_op: MachineOp::Load {
                    dst: v0,
                    buf: 0,
                    idx: MachineOperand::Imm(0),
                    elem_ty: U8,
                },
            },
            LoweredInstr {
                op: LoweredOp::Broadcast {
                    dst: v1,
                    src: MachineOperand::Imm(0x2A),
                    elem_ty: U8,
                    lanes: 16,
                },
                class: SelectedClass::VecU8x32,
                source_node: None,
                witness_op: MachineOp::NopMarker,
            },
            LoweredInstr {
                op: LoweredOp::Cmp {
                    kind: Eq,
                    dst: v0,
                    lhs: v0,
                    rhs: MachineOperand::Reg(v1),
                    elem_ty: U8,
                    mask_only: false,
                },
                class: SelectedClass::VecU8x32,
                source_node: None,
                witness_op: MachineOp::NopMarker,
            },
            LoweredInstr {
                op: LoweredOp::Alu {
                    kind: AluKind::And,
                    dst: v0,
                    lhs: v0,
                    rhs: MachineOperand::Reg(v1),
                    elem_ty: U8,
                },
                class: SelectedClass::VecU8x32,
                source_node: None,
                witness_op: MachineOp::NopMarker,
            },
            LoweredInstr {
                op: LoweredOp::Ret { vals: vec![] },
                class: SelectedClass::Scalar64,
                source_node: None,
                witness_op: MachineOp::Ret { vals: vec![] },
            },
        ],
    };
    assert!(
        block_is_xmm16_only(&scan_blk),
        "pure 16B U8 scan block must return block_is_xmm16_only == true"
    );

    let lf_scan = LoweredFunction {
        name: "xmm16_u8_scan_blk".to_owned(),
        profile: PROF,
        primary_class: SelectedClass::VecU8x32,
        reg_map: rm_scan,
        blocks: vec![scan_blk],
        scalar_param_regs: vec![],
        scalar_param_tys: vec![],
        buf_count: 1,
        buf_elems: vec![U8],
        buf_lanes: vec![16],
        buf_block_bytes: vec![16],
        buf_readonly: vec![true],
        buf_dyn_len: vec![false],
        return_tys: vec![],
        packed_info: None,
        has_theta: false,
    };
    let obj_scan = compile_x86_64_object(&lf_scan).expect("compile xmm16 scan");
    let start = obj_scan.witness.layout.code_offset;
    let code = &obj_scan.witness.bytes[start..start + obj_scan.witness.layout.code_len];
    let mut vzeroupper_cnt = 0usize;
    let mut ymm_cnt = 0usize;
    for blk in &obj_scan.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            if is_vzeroupper_bytes(s) {
                vzeroupper_cnt += 1;
            }
            if is_vex_ymm_bytes(s) {
                ymm_cnt += 1;
            }
            off += len;
        }
    }
    assert_eq!(
        vzeroupper_cnt, 0,
        "xmm16 scan block must emit 0 vzeroupper (used_ymm == false)"
    );
    assert_eq!(
        ymm_cnt, 0,
        "xmm16 scan block must emit 0 256-bit YMM VEX insns"
    );

    // 2. Negative counterfactual A: hex_encode 32B store (vec_lanes: 16, elem_ty: U16).
    let f_hex = build_hex_encode_1d_ir();
    let l_hex = select_function(&f_hex, None, None, PROF).expect("select hex_encode");
    let hex_store_blk = l_hex
        .blocks
        .iter()
        .find(|blk| {
            blk.instrs.iter().any(|ins| {
                matches!(
                    ins.op,
                    LoweredOp::Store {
                        vec_lanes: 16,
                        elem_ty: U16,
                        ..
                    }
                )
            })
        })
        .expect("hex_encode 32B store block");
    assert!(
        !block_is_xmm16_only(hex_store_blk),
        "hex_encode 32B store block must return block_is_xmm16_only == false"
    );

    // 3. Negative counterfactual B: twobuf_reduce LoadExtend VecI16x16 block.
    let f_dot = build_u8_i32_ir("w9a_neg_twobuf", false, TwoBufPostEpilogue::IdentityI32);
    let l_dot = select_function(&f_dot, None, None, PROF).expect("select twobuf");
    let twobuf_load_ext_blk = l_dot
        .blocks
        .iter()
        .find(|blk| {
            blk.instrs.iter().any(|ins| {
                matches!(ins.op, LoweredOp::LoadExtend { .. })
                    && ins.class == SelectedClass::VecI16x16
            })
        })
        .expect("twobuf_reduce LoadExtend VecI16x16 block");
    assert!(
        !block_is_xmm16_only(twobuf_load_ext_blk),
        "twobuf_reduce LoadExtend VecI16x16 block must return block_is_xmm16_only == false"
    );
}
