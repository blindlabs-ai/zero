#![forbid(unsafe_code)]

//! Wave `v0.4.17` Lane B2-H3 (`O_W7B2`) Two-Buffer Reduction (`Phi0D` / AVX2 / Popcnt) Laws:
//! - Law 1: Live `ET_EXEC` 0-ULP parity across `d in [0, 1, 7, 8, 15, 16, 24, 31, 32, 33, 64, 128, 384]`
//!   + SplitMix64 counterfactual `assert_ne!` for `WidenMulU8I32`, `SubSqU8I32`, `Cosine3U8I32`,
//!   `XorPopcntU64`, `XorPopcntU8`.
//! - Law 2: Live Z3 `QF_BV` witness-bisimulation (`ProvenEquivalent`) + 1-byte `.text` tamper
//!   counterfactual kill on `WidenMulU8I32`, `SubSqU8I32`, `XorPopcntU64`, `XorPopcntU8`.
//! - Law 3: Counterfactual `allow_fp_assoc` gate on `F32FmaDot` & `F32L2Sq` (rejected when
//!   `false`, admitted & `ET_EXEC` verified <= 4 ULP / rel err < 1e-5 when `true`).
//! - Law 4: Panel Alpha surgical traps: `NegF32(+0.0)` IEEE-754 rejection, zero-tail `n % 16 == 0`
//!   `I32 -> I64` `RAX` sign extension, `[Classify, Lower] == 0` commutator ruling on
//!   `I32ToF32`/`NegI32ToF32`/`Cosine3F32`, and signed `r_lim < 0` guard on `XorPopcnt`.
//! - Law 5: Microarchitectural machine-code laws (`peak_gprs <= 8` & 0 `push`/`pop` on `XorPopcnt`,
//!   0 YMM before short-path check, 0 YMM after `vzeroupper` on `NegF32` `exit_blk`) and live
//!   `rustc` MIR slice roundtrip with `outer_gamma_chain`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::vec_0d::classify_theta_0d;
use zero::asm::isle::{LoweredFunction, packed_base_reg_map};
use zero::asm::{
    ALL_TARGET_CPUS, CompiledX86, ExecSpec, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::cli::{CompileTarget, compile_and_verify_function};
use zero::fe::mir_bridge::compile_source_via_rustc_mir;
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Lt, Ult};
use zero::ir::ElemTy::{Bool, F32, I32, I64, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, LoopSelectorId, NodeId, Op, ProofTier,
    RegionId, RegionKind, ValueDomain, ZeroStubOracle,
};
use zero::monoid::{
    TwoBufPostEpilogue, TwoBufReduceOp, classify_twobuf_reduce_raw,
    classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};
use zero::tv::witness_bisim::verify_with_witness;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const DENS: [usize; 13] = [0, 1, 7, 8, 15, 16, 24, 31, 32, 33, 64, 128, 384];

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

fn build_u8_i32_ir(
    name: &str,
    is_subsq: bool,
    epilogue: TwoBufPostEpilogue,
    init_acc: i32,
) -> Function {
    build_u8_i32_ir_inner(name, is_subsq, epilogue, init_acc, true)
}

fn build_u8_i32_ir_inner(
    name: &str,
    is_subsq: bool,
    epilogue: TwoBufPostEpilogue,
    init_acc: i32,
    guarded: bool,
) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, U8);
    let bb = b.buf("b", ReadOnly, U8);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let c0_acc = b.ci(root, I32, i64::from(init_acc));
    let tys = [U64, I32, MemToken];
    let proj = if guarded {
        let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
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
        b.guarded_gamma_end(
            root,
            pred,
            vec![c0_u64, c0_acc, mem],
            br_skip,
            br_run,
            tproj,
            &tys,
        )
    } else {
        let (tb, args) = b.theta(root, &tys);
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
        b.theta_node(root, tb, vec![c0_u64, c0_acc, mem], &tys)
    };
    let acc_out = proj[1];
    let (ret, ret_ty) = match epilogue {
        TwoBufPostEpilogue::IdentityI32 => (acc_out, I32),
        TwoBufPostEpilogue::NegI32 => (b.pn(root, I32, Op::Neg(acc_out)), I32),
        TwoBufPostEpilogue::I32ToF32 => (
            b.pn(
                root,
                F32,
                Op::Cast {
                    val: acc_out,
                    to: F32,
                    signed: true,
                },
            ),
            F32,
        ),
        TwoBufPostEpilogue::NegI32ToF32 => {
            let neg = b.pn(root, I32, Op::Neg(acc_out));
            (
                b.pn(
                    root,
                    F32,
                    Op::Cast {
                        val: neg,
                        to: F32,
                        signed: true,
                    },
                ),
                F32,
            )
        }
        other => panic!("unexpected u8_i32 epilogue {other:?}"),
    };
    b.res(root, vec![ret]);
    b.finish(vec![ret_ty])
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
            let m3 = b.pn(
                root,
                MemToken,
                Op::Store {
                    buf: ob,
                    idx: k2,
                    val: pn2,
                    mem: m2,
                },
            );
            b.res(root, vec![m3]);
            b.finish(vec![MemToken])
        }
        CosineForm::PackedRet => {
            let d64 = b.pn(
                root,
                U64,
                Op::Cast {
                    val: pdot,
                    to: U64,
                    signed: false,
                },
            );
            let n1_64 = b.pn(
                root,
                U64,
                Op::Cast {
                    val: pn1,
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

fn build_xor_popcnt_ir(name: &str, elem_ty: ElemTy, signed_cmp: bool, init_acc: i64) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf("a", ReadOnly, elem_ty);
    let bb = b.buf("b", ReadOnly, elem_ty);
    let lim_ty = if signed_cmp { I64 } else { U64 };
    let n_opt = signed_cmp.then(|| b.param("n", I64));
    let mem = b.param("mem", MemToken);
    let slice_min = b.min_slice_len(root, ba, bb);
    let slice_lim = if signed_cmp {
        b.pn(
            root,
            I64,
            Op::Cast {
                val: slice_min,
                to: I64,
                signed: false,
            },
        )
    } else {
        slice_min
    };
    let c0_iv = b.ci(root, lim_ty, 0);
    let c0_acc = b.ci(root, U64, init_acc);
    let pred = if let Some(n) = n_opt {
        let c_n = b.pn(root, Bool, Op::Cmp(Lt, c0_iv, n));
        let c_s = b.pn(root, Bool, Op::Cmp(Lt, c0_iv, slice_lim));
        b.pn(root, Bool, Op::BitAnd(c_n, c_s))
    } else {
        b.pn(root, Bool, Op::Cmp(Ult, c0_iv, slice_lim))
    };
    let tys = [lim_ty, U64, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    let (tb, args) = b.theta(br_run, &tys);
    let (i, acc, tmem) = (args[0], args[1], args[2]);
    let la = b.pn(
        tb,
        elem_ty,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let lb = b.pn(
        tb,
        elem_ty,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let xr = b.pn(tb, elem_ty, Op::BitXor(la, lb));
    let xr_u64 = if elem_ty == U64 {
        xr
    } else {
        b.pn(
            tb,
            U64,
            Op::Cast {
                val: xr,
                to: U64,
                signed: false,
            },
        )
    };
    let pc = b.pn(tb, U64, Op::Popcnt(xr_u64));
    let next_acc = b.pn(tb, U64, Op::Add(acc, pc));
    let c1 = b.ci(tb, lim_ty, 1);
    let next_i = b.pn(tb, lim_ty, Op::Add(i, c1));
    let cond = if let Some(n) = n_opt {
        let c_n = b.pn(tb, Bool, Op::Cmp(Lt, next_i, n));
        let c_s = b.pn(tb, Bool, Op::Cmp(Lt, next_i, slice_lim));
        b.pn(tb, Bool, Op::BitAnd(c_n, c_s))
    } else {
        b.pn(tb, Bool, Op::Cmp(Ult, next_i, slice_lim))
    };
    b.res(tb, vec![cond, next_i, next_acc, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_iv, c0_acc, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    b.res(root, vec![proj[1]]);
    b.finish(vec![U64])
}

#[derive(Clone, Copy)]
enum F32SubKind {
    NegNode,
    NegZeroSub,
    PosZeroSub,
    Identity,
}

fn build_f32_reduce_ir(name: &str, is_l2: bool, sub_kind: F32SubKind) -> Function {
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
    let ret = match sub_kind {
        F32SubKind::Identity => acc_out,
        F32SubKind::NegNode => b.pn(root, F32, Op::Neg(acc_out)),
        F32SubKind::NegZeroSub => {
            let nz = b.cf32(root, 0x8000_0000);
            b.pn(root, F32, Op::Sub(nz, acc_out))
        }
        F32SubKind::PosZeroSub => {
            let pz = b.cf32(root, 0x0000_0000);
            b.pn(root, F32, Op::Sub(pz, acc_out))
        }
    };
    b.res(root, vec![ret]);
    b.finish(vec![F32])
}

fn is_vex_ymm(s: &[u8]) -> bool {
    match *s.first().unwrap_or(&0) {
        0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
        0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
        _ => false,
    }
}

fn is_vzeroupper(s: &[u8]) -> bool {
    s == [0xC5, 0xF8, 0x77]
}

fn is_push_or_pop(s: &[u8]) -> bool {
    matches!(s.first(), Some(0x50..=0x5F))
        || (s.len() == 2 && s[0] == 0x41 && matches!(s[1], 0x50..=0x5F))
}

fn is_cvtsi2ss(s: &[u8]) -> bool {
    (s.len() >= 4 && s[0] == 0xC5 && (s[1] & 0x03) == 2 && s[2] == 0x2A)
        || (s.len() >= 5
            && s[0] == 0xC4
            && (s[1] & 0x1F) == 1
            && (s[2] & 0x03) == 2
            && s[3] == 0x2A)
}

fn pack_u64s(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_i64_le(bytes: &[u8]) -> i64 {
    i64::from_le_bytes(bytes[..8].try_into().expect("8B stdout"))
}

fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().expect("8B stdout"))
}

fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes[..4].try_into().expect("4B stdout"))
}

fn run_elf_exec(tag: &str, low: &LoweredFunction, spec: &ExecSpec) -> Vec<u8> {
    let exe = compile_x86_64_exec(low, spec).unwrap_or_else(|e| panic!("{tag}: exec build: {e:?}"));
    run_live_elf_exec(tag, &exe.elf_bytes)
}

fn assert_twobuf_routed(
    func: &Function,
    allow_fp: bool,
    expected_op: TwoBufReduceOp,
    expected_epi: TwoBufPostEpilogue,
) {
    let spec = classify_twobuf_reduce_with_fp_flag(func, None, allow_fp).unwrap_or_else(|| {
        panic!(
            "{}: classify_twobuf_reduce_with_fp_flag returned None",
            func.name
        )
    });
    assert_eq!(spec.op, expected_op, "{}: op mismatch", func.name);
    assert_eq!(
        spec.epilogue, expected_epi,
        "{}: epilogue mismatch",
        func.name
    );
    assert!(
        spec.is_directly_lowerable(),
        "{}: must be directly lowerable",
        func.name
    );
    assert!(
        validate_twobuf_reduce_spec(&spec),
        "{}: spec must validate",
        func.name
    );
    if !allow_fp {
        let plan = classify_theta_0d(func, None, PROF, ALL_TARGET_CPUS[0])
            .unwrap_or_else(|| panic!("{}: classify_theta_0d returned None", func.name));
        assert_eq!(
            plan.primary_selector,
            LoopSelectorId::VecAlgebraAvx2,
            "{}: must route via VecAlgebraAvx2",
            func.name
        );
    }
}

fn check_isa_signature(tag: &str, obj: &CompiledX86, op: TwoBufReduceOp) {
    let start = obj.witness.layout.code_offset;
    let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
    let mut has_vpmovzxbw = false;
    let mut has_popcnt = false;
    let mut has_vfmadd231ps = false;
    let mut has_movsxd = false;
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            if s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 2 && s[3] == 0x30 {
                has_vpmovzxbw = true;
            }
            if s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 2 && s[3] == 0xB8 {
                has_vfmadd231ps = true;
            }
            if s.first() == Some(&0xF3) && s.windows(2).any(|w| w == [0x0F, 0xB8]) {
                has_popcnt = true;
            }
            if s.len() >= 2 && (s[0] & 0xF8) == 0x48 && s[1] == 0x63 {
                has_movsxd = true;
            }
            off += len;
        }
    }
    match op {
        TwoBufReduceOp::WidenMulU8I32 | TwoBufReduceOp::SubSqU8I32 => {
            assert!(has_vpmovzxbw, "{tag}: missing vpmovzxbw (0x30)");
            assert!(has_movsxd, "{tag}: missing movsxd sign-extension");
        }
        TwoBufReduceOp::Cosine3U8I32 => {
            assert!(has_vpmovzxbw, "{tag}: missing vpmovzxbw (0x30)");
        }
        TwoBufReduceOp::XorPopcntU64 | TwoBufReduceOp::XorPopcntU8 => {
            assert!(has_popcnt, "{tag}: missing popcnt (F3 ... 0F B8)");
        }
        TwoBufReduceOp::F32FmaDot
        | TwoBufReduceOp::F32L2Sq
        | TwoBufReduceOp::F64FmaDot
        | TwoBufReduceOp::F64L2Sq
        | TwoBufReduceOp::Bf16FmaDot
        | TwoBufReduceOp::Bf16L2Sq
        | TwoBufReduceOp::F16FmaDot
        | TwoBufReduceOp::F16L2Sq => {
            assert!(has_vfmadd231ps, "{tag}: missing vfmadd231ps/pd (0xB8)");
        }
    }
}

#[test]
fn law1_twobuf_integer_et_exec_parity_and_counterfactual() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 0x0000_0417_B201_0001u64;
    let f_dot = build_u8_i32_ir(
        "widen_mul_u8_i32",
        false,
        TwoBufPostEpilogue::IdentityI32,
        0,
    );
    let f_dot_neg = build_u8_i32_ir("widen_mul_u8_i32_neg", false, TwoBufPostEpilogue::NegI32, 0);
    let f_subsq = build_u8_i32_ir("sub_sq_u8_i32", true, TwoBufPostEpilogue::IdentityI32, 0);
    let f_subsq_neg = build_u8_i32_ir("sub_sq_u8_i32_neg", true, TwoBufPostEpilogue::NegI32, 0);
    let f_cos_buf = build_cosine3_u8_ir("cosine3_u8_outbuf", CosineForm::OutBuf);
    let f_cos_pack = build_cosine3_u8_ir("cosine3_u8_packed", CosineForm::PackedRet);
    let f_pop64 = build_xor_popcnt_ir("xor_popcnt_u64", U64, false, 0);
    let f_pop8 = build_xor_popcnt_ir("xor_popcnt_u8", U8, false, 0);

    for (f, op, epi) in [
        (
            &f_dot,
            TwoBufReduceOp::WidenMulU8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
        (
            &f_dot_neg,
            TwoBufReduceOp::WidenMulU8I32,
            TwoBufPostEpilogue::NegI32,
        ),
        (
            &f_subsq,
            TwoBufReduceOp::SubSqU8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
        (
            &f_subsq_neg,
            TwoBufReduceOp::SubSqU8I32,
            TwoBufPostEpilogue::NegI32,
        ),
        (
            &f_cos_buf,
            TwoBufReduceOp::Cosine3U8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
        (
            &f_cos_pack,
            TwoBufReduceOp::Cosine3U8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
        (
            &f_pop64,
            TwoBufReduceOp::XorPopcntU64,
            TwoBufPostEpilogue::IdentityU64,
        ),
        (
            &f_pop8,
            TwoBufReduceOp::XorPopcntU8,
            TwoBufPostEpilogue::IdentityU64,
        ),
    ] {
        assert_twobuf_routed(f, false, op, epi);
    }

    let l_dot = select_function(&f_dot, None, None, PROF).expect("select dot");
    let l_dot_neg = select_function(&f_dot_neg, None, None, PROF).expect("select dot_neg");
    let l_subsq = select_function(&f_subsq, None, None, PROF).expect("select subsq");
    let l_subsq_neg = select_function(&f_subsq_neg, None, None, PROF).expect("select subsq_neg");
    let l_cos_buf = select_function(&f_cos_buf, None, None, PROF).expect("select cos_buf");
    let l_cos_pack = select_function(&f_cos_pack, None, None, PROF).expect("select cos_pack");
    let l_pop64 = select_function(&f_pop64, None, None, PROF).expect("select pop64");
    let l_pop8 = select_function(&f_pop8, None, None, PROF).expect("select pop8");

    for (low, op) in [
        (&l_dot, TwoBufReduceOp::WidenMulU8I32),
        (&l_dot_neg, TwoBufReduceOp::WidenMulU8I32),
        (&l_subsq, TwoBufReduceOp::SubSqU8I32),
        (&l_subsq_neg, TwoBufReduceOp::SubSqU8I32),
        (&l_cos_buf, TwoBufReduceOp::Cosine3U8I32),
        (&l_cos_pack, TwoBufReduceOp::Cosine3U8I32),
        (&l_pop64, TwoBufReduceOp::XorPopcntU64),
        (&l_pop8, TwoBufReduceOp::XorPopcntU8),
    ] {
        let obj = compile_x86_64_object(low).expect("compile obj");
        check_isa_signature(&low.name, &obj, op);
    }

    let mut dot_outs = Vec::new();
    let mut subsq_outs = Vec::new();
    let mut pop64_outs = Vec::new();
    let mut pop8_outs = Vec::new();

    for &d in &DENS {
        let a_u8: Vec<u8> = (0..d)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();
        let b_u8: Vec<u8> = (0..d)
            .map(|_| (splitmix64(&mut seed) & 0xFF) as u8)
            .collect();

        let ref_dot: i32 = a_u8
            .iter()
            .zip(&b_u8)
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .sum();
        let ref_subsq: i32 = a_u8
            .iter()
            .zip(&b_u8)
            .map(|(&x, &y)| {
                let diff = i32::from(x) - i32::from(y);
                diff * diff
            })
            .sum();
        let ref_n1: i32 = a_u8.iter().map(|&x| i32::from(x) * i32::from(x)).sum();
        let ref_n2: i32 = b_u8.iter().map(|&y| i32::from(y) * i32::from(y)).sum();

        let spec_u8 = ExecSpec {
            buf_inputs: vec![a_u8.clone(), b_u8.clone()],
            ..ExecSpec::default()
        };
        let got_dot = read_i64_le(&run_elf_exec(&format!("dot_{d}"), &l_dot, &spec_u8));
        assert_eq!(got_dot, i64::from(ref_dot), "dot_u8 d={d}");
        let got_dot_neg = read_i64_le(&run_elf_exec(&format!("dot_neg_{d}"), &l_dot_neg, &spec_u8));
        assert_eq!(got_dot_neg, i64::from(-ref_dot), "dot_u8_neg d={d}");
        let got_subsq = read_i64_le(&run_elf_exec(&format!("subsq_{d}"), &l_subsq, &spec_u8));
        assert_eq!(got_subsq, i64::from(ref_subsq), "subsq_u8 d={d}");
        let got_subsq_neg = read_i64_le(&run_elf_exec(
            &format!("subsq_neg_{d}"),
            &l_subsq_neg,
            &spec_u8,
        ));
        assert_eq!(got_subsq_neg, i64::from(-ref_subsq), "subsq_u8_neg d={d}");

        let spec_cos_buf = ExecSpec {
            buf_inputs: vec![a_u8.clone(), b_u8.clone(), vec![0u8; 12]],
            primary_out_buf: Some(2),
            ..ExecSpec::default()
        };
        let out_cos_buf = run_elf_exec(&format!("cos_buf_{d}"), &l_cos_buf, &spec_cos_buf);
        let c_dot = i32::from_le_bytes(out_cos_buf[0..4].try_into().unwrap());
        let c_n1 = i32::from_le_bytes(out_cos_buf[4..8].try_into().unwrap());
        let c_n2 = i32::from_le_bytes(out_cos_buf[8..12].try_into().unwrap());
        assert_eq!(
            (c_dot, c_n1, c_n2),
            (ref_dot, ref_n1, ref_n2),
            "cos_buf d={d}"
        );

        let out_cos_pack = run_elf_exec(&format!("cos_pack_{d}"), &l_cos_pack, &spec_u8);
        let rax = read_u64_le(&out_cos_pack[0..8]);
        let rdx = read_i64_le(&out_cos_pack[8..16]);
        let p_dot = (rax & 0xFFFF_FFFF) as u32 as i32;
        let p_n1 = (rax >> 32) as u32 as i32;
        let p_n2 = rdx as i32;
        assert_eq!(
            (p_dot, p_n1, p_n2),
            (ref_dot, ref_n1, ref_n2),
            "cos_pack d={d}"
        );
        let cos_val = TwoBufPostEpilogue::eval_cosine3_f32(p_dot, p_n1, p_n2);
        assert!(cos_val.is_finite() && (-1.0001..=1.0001).contains(&cos_val));

        let ref_pop8: u64 = a_u8
            .iter()
            .zip(&b_u8)
            .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
            .sum();
        let got_pop8 = read_u64_le(&run_elf_exec(&format!("pop8_{d}"), &l_pop8, &spec_u8));
        assert_eq!(got_pop8, ref_pop8, "xor_popcnt_u8 d={d}");

        let a_u64: Vec<u64> = (0..d).map(|_| splitmix64(&mut seed)).collect();
        let b_u64: Vec<u64> = (0..d).map(|_| splitmix64(&mut seed)).collect();
        let ref_pop64: u64 = a_u64
            .iter()
            .zip(&b_u64)
            .map(|(&x, &y)| u64::from((x ^ y).count_ones()))
            .sum();
        let spec_u64 = ExecSpec {
            buf_inputs: vec![pack_u64s(&a_u64), pack_u64s(&b_u64)],
            ..ExecSpec::default()
        };
        let got_pop64 = read_u64_le(&run_elf_exec(&format!("pop64_{d}"), &l_pop64, &spec_u64));
        assert_eq!(got_pop64, ref_pop64, "xor_popcnt_u64 d={d}");

        if d >= 16 {
            dot_outs.push(got_dot);
            subsq_outs.push(got_subsq);
            pop64_outs.push(got_pop64);
            pop8_outs.push(got_pop8);
        }
    }
    assert_ne!(dot_outs[0], dot_outs[1]);
    assert_ne!(subsq_outs[0], subsq_outs[1]);
    assert_ne!(pop64_outs[0], pop64_outs[1]);
    assert_ne!(pop8_outs[0], pop8_outs[1]);
}

#[test]
fn law2_z3_qfbv_witness_bisim_and_byte_tv_with_1byte_kill() {
    let cases = [
        (
            build_u8_i32_ir(
                "widen_mul_u8_i32_tv",
                false,
                TwoBufPostEpilogue::IdentityI32,
                0,
            ),
            TwoBufReduceOp::WidenMulU8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
        (
            build_u8_i32_ir(
                "widen_mul_u8_i32_neg_tv",
                false,
                TwoBufPostEpilogue::NegI32,
                0,
            ),
            TwoBufReduceOp::WidenMulU8I32,
            TwoBufPostEpilogue::NegI32,
        ),
        (
            build_u8_i32_ir("sub_sq_u8_i32_tv", true, TwoBufPostEpilogue::IdentityI32, 0),
            TwoBufReduceOp::SubSqU8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
        (
            build_xor_popcnt_ir("xor_popcnt_u64_tv", U64, false, 0),
            TwoBufReduceOp::XorPopcntU64,
            TwoBufPostEpilogue::IdentityU64,
        ),
        (
            build_xor_popcnt_ir("xor_popcnt_u8_tv", U8, false, 0),
            TwoBufReduceOp::XorPopcntU8,
            TwoBufPostEpilogue::IdentityU64,
        ),
    ];

    for (func, expected_op, expected_epi) in &cases {
        assert_twobuf_routed(func, false, *expected_op, *expected_epi);
        let low = select_function(func, None, None, PROF)
            .unwrap_or_else(|e| panic!("{}: select_function failed: {e:?}", func.name));
        let obj = compile_x86_64_object(&low)
            .unwrap_or_else(|e| panic!("{}: compile_x86_64_object failed: {e:?}", func.name));
        check_isa_signature(&func.name, &obj, *expected_op);
        let rep =
            verify_emitted_kernel_bytes(func, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| {
                    panic!("{}: verify_emitted_kernel_bytes failed: {e}", func.name)
                });
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{}: Z3 QF_BV byte TV must prove ProvenEquivalent",
            func.name
        );

        let text_len = obj.witness.layout.code_len;
        assert!(text_len > 8, "{}: unexpectedly short .text", func.name);
        let mut killed = false;
        for probe_off in [text_len / 2, text_len - 4, 2] {
            let mut mut_bytes = obj.code_bytes.clone();
            mut_bytes[probe_off] ^= 0x01;
            match verify_emitted_kernel_bytes(func, &obj.witness, &mut_bytes, None, Z3_TIMEOUT_MS) {
                Ok(r) if matches!(r.verdict, TvVerdict::Counterexample { .. }) => {
                    killed = true;
                    break;
                }
                Err(_) => {
                    killed = true;
                    break;
                }
                Ok(_) => {}
            }
        }
        assert!(
            killed,
            "{}: 1-byte .text tamper must fail Z3 QF_BV TV",
            func.name
        );
    }
    let _ = verify_with_witness;
}

#[test]
fn law3_f32_fp_assoc_counterfactual_gate_and_et_exec_parity() {
    let f_dot = build_f32_reduce_ir("f32_fma_dot", false, F32SubKind::Identity);
    let f_dot_neg = build_f32_reduce_ir("f32_fma_dot_neg", false, F32SubKind::NegNode);
    let f_l2 = build_f32_reduce_ir("f32_l2_sq", true, F32SubKind::Identity);
    let f_l2_neg = build_f32_reduce_ir("f32_l2_sq_neg", true, F32SubKind::NegZeroSub);

    // Counterfactual default: fail-closed when allow_fp_assoc == false.
    for f in [&f_dot, &f_dot_neg, &f_l2, &f_l2_neg] {
        assert!(
            classify_twobuf_reduce_with_fp_flag(f, None, false).is_none(),
            "{}: must reject when allow_fp_assoc == false",
            f.name
        );
        assert!(
            classify_twobuf_reduce_raw(f).is_none(),
            "{}: classify_twobuf_reduce_raw must fail-closed by default",
            f.name
        );
    }

    let mut seed = 0x517C_C1B7_2722_0A95u64 ^ 0x0417_F320_0001u64;
    for (f, is_l2, is_neg, exp_op, exp_epi) in [
        (
            &f_dot,
            false,
            false,
            TwoBufReduceOp::F32FmaDot,
            TwoBufPostEpilogue::IdentityF32,
        ),
        (
            &f_dot_neg,
            false,
            true,
            TwoBufReduceOp::F32FmaDot,
            TwoBufPostEpilogue::NegF32,
        ),
        (
            &f_l2,
            true,
            false,
            TwoBufReduceOp::F32L2Sq,
            TwoBufPostEpilogue::IdentityF32,
        ),
        (
            &f_l2_neg,
            true,
            true,
            TwoBufReduceOp::F32L2Sq,
            TwoBufPostEpilogue::NegF32,
        ),
    ] {
        let spec = classify_twobuf_reduce_with_fp_flag(f, None, true)
            .unwrap_or_else(|| panic!("{}: must classify when allow_fp_assoc == true", f.name));
        assert_eq!(spec.op, exp_op);
        assert_eq!(spec.epilogue, exp_epi);
        assert_eq!(spec.proof_tier, ProofTier::FloatApproxSafety);
        assert!(spec.allow_fp_assoc);
        assert!(spec.is_directly_lowerable());
        assert!(validate_twobuf_reduce_spec(&spec));

        let map = packed_base_reg_map(f, PROF).expect("packed_base_reg_map");
        let low = try_lower_twobuf_reduce_spec(f, &map, PROF, &spec)
            .unwrap_or_else(|| panic!("{}: try_lower_twobuf_reduce_spec failed", f.name));
        let obj = compile_x86_64_object(&low).expect("compile f32 obj");
        check_isa_signature(&f.name, &obj, exp_op);
        check_obj_hygiene(&f.name, &obj, false);

        let mut outs = Vec::new();
        for &d in &DENS {
            let a_f32: Vec<f32> = (0..d)
                .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                .collect();
            let b_f32: Vec<f32> = (0..d)
                .map(|_| ((splitmix64(&mut seed) % 2001) as f32 - 1000.0) * 0.01)
                .collect();

            let mut ref_sum = 0.0f64;
            for (&x, &y) in a_f32.iter().zip(&b_f32) {
                let xf = f64::from(x);
                let yf = f64::from(y);
                ref_sum += if is_l2 {
                    (xf - yf) * (xf - yf)
                } else {
                    xf * yf
                };
            }
            if is_neg {
                ref_sum = -ref_sum;
            }
            let expected = ref_sum as f32;

            let exec_spec = ExecSpec {
                buf_inputs: vec![pack_f32s(&a_f32), pack_f32s(&b_f32)],
                ..ExecSpec::default()
            };
            let got = read_f32_le(&run_elf_exec(&format!("{}_{d}", f.name), &low, &exec_spec));
            if d == 0 {
                let exp_bits = if is_neg { 0x8000_0000u32 } else { 0u32 };
                assert_eq!(got.to_bits(), exp_bits, "{} d=0 signed-zero", f.name);
            } else {
                let abs_err = (f64::from(got) - ref_sum).abs();
                let rel_err = abs_err / ref_sum.abs().max(1.0);
                assert!(
                    rel_err < 1e-5,
                    "{} d={d}: got={got} expected={expected} rel_err={rel_err}",
                    f.name
                );
            }
            if d >= 8 {
                outs.push(got.to_bits());
            }
        }
        assert_ne!(
            outs[0], outs[1],
            "{}: counterfactual F32 output collision",
            f.name
        );
    }
}

#[test]
fn law4_panel_alpha_traps_neg_zero_rax_sx_signed_bounds_and_commutator() {
    // 1. NegF32(+0.0) trap: `Op::Sub(+0.0, acc)` MUST NOT classify as `NegF32`.
    let f_pos0_sub = build_f32_reduce_ir("f32_pos0_sub", false, F32SubKind::PosZeroSub);
    assert!(
        classify_twobuf_reduce_with_fp_flag(&f_pos0_sub, None, true).is_none(),
        "Op::Sub(+0.0, acc) must NOT fold to NegF32"
    );
    let f_neg0_sub = build_f32_reduce_ir("f32_neg0_sub", false, F32SubKind::NegZeroSub);
    let s_neg0 = classify_twobuf_reduce_with_fp_flag(&f_neg0_sub, None, true)
        .expect("Op::Sub(-0.0, acc) must classify as NegF32");
    assert_eq!(s_neg0.epilogue, TwoBufPostEpilogue::NegF32);

    // 1b. Fail-closed 0-trip guard: bare unguarded do-while Theta MUST NOT classify.
    let f_unguarded = build_u8_i32_ir_inner(
        "unguarded_dowhile_dot",
        false,
        TwoBufPostEpilogue::IdentityI32,
        0,
        false,
    );
    assert!(
        classify_twobuf_reduce_with_fp_flag(&f_unguarded, None, false).is_none(),
        "bare unguarded do-while Op::Theta must be rejected fail-closed"
    );

    // 2. Zero-tail n % 16 == 0 I32 -> I64 RAX sign extension trap.
    let f_neg_i32 = build_u8_i32_ir("widen_mul_neg_sx", false, TwoBufPostEpilogue::NegI32, 0);
    let f_neg_init = build_u8_i32_ir(
        "widen_mul_init_neg1",
        false,
        TwoBufPostEpilogue::IdentityI32,
        -1,
    );
    assert_twobuf_routed(
        &f_neg_i32,
        false,
        TwoBufReduceOp::WidenMulU8I32,
        TwoBufPostEpilogue::NegI32,
    );
    assert_twobuf_routed(
        &f_neg_init,
        false,
        TwoBufReduceOp::WidenMulU8I32,
        TwoBufPostEpilogue::IdentityI32,
    );
    let l_neg_i32 = select_function(&f_neg_i32, None, None, PROF).expect("select neg_i32");
    let l_neg_init = select_function(&f_neg_init, None, None, PROF).expect("select neg_init");
    check_isa_signature(
        "widen_mul_neg_sx",
        &compile_x86_64_object(&l_neg_i32).expect("obj"),
        TwoBufReduceOp::WidenMulU8I32,
    );
    check_isa_signature(
        "widen_mul_init_neg1",
        &compile_x86_64_object(&l_neg_init).expect("obj"),
        TwoBufReduceOp::WidenMulU8I32,
    );
    for &n in &[16usize, 32, 64] {
        let ones = vec![1u8; n];
        let spec_ones = ExecSpec {
            buf_inputs: vec![ones.clone(), ones],
            ..ExecSpec::default()
        };
        let rax_neg = read_u64_le(&run_elf_exec(
            &format!("rax_sx_neg_{n}"),
            &l_neg_i32,
            &spec_ones,
        ));
        assert_eq!(
            rax_neg,
            (-(n as i32)) as i64 as u64,
            "RAX sign extension n={n}"
        );

        let zeros = vec![0u8; n];
        let spec_zeros = ExecSpec {
            buf_inputs: vec![zeros.clone(), zeros],
            ..ExecSpec::default()
        };
        let rax_m1 = read_u64_le(&run_elf_exec(
            &format!("rax_sx_m1_{n}"),
            &l_neg_init,
            &spec_zeros,
        ));
        assert_eq!(rax_m1, (-1i64) as u64, "RAX sign extension init=-1 n={n}");
    }

    // 3. [Classify, Lower] == 0 commutator ruling on I32ToF32 / NegI32ToF32 / Cosine3F32.
    let f_i2f = build_u8_i32_ir("dot_i32_to_f32", false, TwoBufPostEpilogue::I32ToF32, 0);
    let f_ni2f = build_u8_i32_ir(
        "euclid_neg_i32_to_f32",
        true,
        TwoBufPostEpilogue::NegI32ToF32,
        0,
    );
    let f_cosf = build_cosine3_u8_ir("cosine3_f32", CosineForm::CosineF32);
    for (f, expected_epi) in [
        (&f_i2f, TwoBufPostEpilogue::I32ToF32),
        (&f_ni2f, TwoBufPostEpilogue::NegI32ToF32),
        (
            &f_cosf,
            TwoBufPostEpilogue::Cosine3F32 {
                zero_guard: false,
                fused_sqrt: false,
            },
        ),
    ] {
        let spec = classify_twobuf_reduce_raw(f).expect("epilogue query must stay intact");
        assert_eq!(spec.epilogue, expected_epi);
        assert!(!spec.is_directly_lowerable());
        let map = packed_base_reg_map(f, PROF).expect("regmap");
        assert!(
            try_lower_twobuf_reduce_spec(f, &map, PROF, &spec).is_none(),
            "{}: non-directly-lowerable spec must return None",
            f.name
        );
        if matches!(expected_epi, TwoBufPostEpilogue::Cosine3F32 { .. })
            && let Some(plan) = classify_theta_0d(f, None, PROF, ALL_TARGET_CPUS[0])
        {
            assert_ne!(
                plan.primary_selector,
                LoopSelectorId::VecAlgebraAvx2,
                "{}: must never route unlowerable epilogue to VecAlgebraAvx2",
                f.name
            );
        }
    }

    // 4. Signed r_lim < 0 guard on XorPopcntU64 & XorPopcntU8.
    let f_s64 = build_xor_popcnt_ir("xor_popcnt_u64_signed", U64, true, 7);
    let f_s8 = build_xor_popcnt_ir("xor_popcnt_u8_signed", U8, true, 11);
    assert_twobuf_routed(
        &f_s64,
        false,
        TwoBufReduceOp::XorPopcntU64,
        TwoBufPostEpilogue::IdentityU64,
    );
    assert_twobuf_routed(
        &f_s8,
        false,
        TwoBufReduceOp::XorPopcntU8,
        TwoBufPostEpilogue::IdentityU64,
    );
    let l_s64 = select_function(&f_s64, None, None, PROF).expect("select s64");
    let l_s8 = select_function(&f_s8, None, None, PROF).expect("select s8");
    let spec_neg_lim = ExecSpec {
        buf_inputs: vec![vec![0xAAu8; 64], vec![0x55u8; 64]],
        scalar_args: vec![-5i64],
        ..ExecSpec::default()
    };
    assert_eq!(
        read_u64_le(&run_elf_exec("pop64_neg_lim", &l_s64, &spec_neg_lim)),
        7
    );
    assert_eq!(
        read_u64_le(&run_elf_exec("pop8_neg_lim", &l_s8, &spec_neg_lim)),
        11
    );

    // 5. Adversarial early_reg != init_acc guard soundness (NegI32: early_reg = 42, init_acc = 0).
    let f_adv = {
        let (b, root) = IrB::new("adv_early42_neg_i32");
        let (ba, bb, mem) = (
            b.buf("a", ReadOnly, U8),
            b.buf("b", ReadOnly, U8),
            b.param("mem", MemToken),
        );
        let lim = b.min_slice_len(root, ba, bb);
        let (c0_u64, c0_acc, tys) = (b.ci(root, U64, 0), b.ci(root, I32, 0), [U64, I32, MemToken]);
        let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
        let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
        let c42 = b.ci(br_skip, I32, 42);
        let skip_args = b.0.borrow().regions[br_skip].arguments.clone();
        b.res(br_skip, vec![skip_args[0], c42, skip_args[2]]);
        let (tb, args) = b.theta(br_run, &tys);
        let (la, lb) = (
            b.pn(
                tb,
                U8,
                Op::Load {
                    buf: ba,
                    idx: args[0],
                    mem: args[2],
                },
            ),
            b.pn(
                tb,
                U8,
                Op::Load {
                    buf: bb,
                    idx: args[0],
                    mem: args[2],
                },
            ),
        );
        let (ca, cb) = (
            b.pn(
                tb,
                I32,
                Op::Cast {
                    val: la,
                    to: I32,
                    signed: false,
                },
            ),
            b.pn(
                tb,
                I32,
                Op::Cast {
                    val: lb,
                    to: I32,
                    signed: false,
                },
            ),
        );
        let mul = b.pn(tb, I32, Op::Mul(ca, cb));
        let next_acc = b.pn(tb, I32, Op::Add(args[1], mul));
        let c1 = b.ci(tb, U64, 1);
        let next_i = b.pn(tb, U64, Op::Add(args[0], c1));
        let cond = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
        b.res(tb, vec![cond, next_i, next_acc, args[2]]);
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
        let neg = b.pn(root, I32, Op::Neg(proj[1]));
        b.res(root, vec![neg]);
        b.finish(vec![I32])
    };
    let adv_spec = classify_twobuf_reduce_with_fp_flag(&f_adv, None, false).expect("adv classify");
    let adv_map = packed_base_reg_map(&f_adv, PROF).expect("adv regmap");
    assert!(
        try_lower_twobuf_reduce_spec(&f_adv, &adv_map, PROF, &adv_spec).is_none(),
        "NegI32 with early_reg=42 != init_acc=0 must reject 0-trip Gamma elision"
    );
    assert_eq!(
        f_adv
            .eval_with_host(&[], &mut vec![vec![], vec![]], &mut ZeroStubOracle)
            .expect("eval adv"),
        vec![-42i64],
        "n == 0 must evaluate Neg(42) == -42"
    );

    // 6. Adversarial unrelated flag != 0 outer Gamma guard must reject twobuf lowering.
    let f_flag = {
        let (b, root) = IrB::new("adv_unrelated_flag_guard");
        let (ba, bb) = (b.buf("a", ReadOnly, U8), b.buf("b", ReadOnly, U8));
        let (flag, mem) = (b.param("flag", I64), b.param("mem", MemToken));
        let lim = b.min_slice_len(root, ba, bb);
        let (c0_u64, c0_acc, c0_i64, tys) = (
            b.ci(root, U64, 0),
            b.ci(root, I32, 0),
            b.ci(root, I64, 0),
            [U64, I32, MemToken],
        );
        let cmp_lim = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
        let cmp_flag = b.pn(root, Bool, Op::Cmp(zero::ir::CmpKind::Ne, flag, c0_i64));
        let pred = b.pn(root, Bool, Op::BitAnd(cmp_lim, cmp_flag));
        let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
        let (tb, args) = b.theta(br_run, &tys);
        let (la, lb) = (
            b.pn(
                tb,
                U8,
                Op::Load {
                    buf: ba,
                    idx: args[0],
                    mem: args[2],
                },
            ),
            b.pn(
                tb,
                U8,
                Op::Load {
                    buf: bb,
                    idx: args[0],
                    mem: args[2],
                },
            ),
        );
        let (ca, cb) = (
            b.pn(
                tb,
                I32,
                Op::Cast {
                    val: la,
                    to: I32,
                    signed: false,
                },
            ),
            b.pn(
                tb,
                I32,
                Op::Cast {
                    val: lb,
                    to: I32,
                    signed: false,
                },
            ),
        );
        let mul = b.pn(tb, I32, Op::Mul(ca, cb));
        let next_acc = b.pn(tb, I32, Op::Add(args[1], mul));
        let c1 = b.ci(tb, U64, 1);
        let next_i = b.pn(tb, U64, Op::Add(args[0], c1));
        let cond = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
        b.res(tb, vec![cond, next_i, next_acc, args[2]]);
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
        let neg = b.pn(root, I32, Op::Neg(proj[1]));
        b.res(root, vec![neg]);
        b.finish(vec![I32])
    };
    let flag_spec = classify_twobuf_reduce_with_fp_flag(&f_flag, None, false)
        .expect("flag guard should classify twobuf op");
    let flag_map = packed_base_reg_map(&f_flag, PROF).expect("flag regmap");
    assert!(
        try_lower_twobuf_reduce_spec(&f_flag, &flag_map, PROF, &flag_spec).is_none(),
        "unrelated flag != 0 outer Gamma guard must reject twobuf lowering"
    );
}

fn is_branch_insn(s: &[u8]) -> bool {
    matches!(s.first(), Some(0x70..=0x7F | 0xEB))
        || (s.len() >= 2 && s[0] == 0x0F && matches!(s[1], 0x80..=0x8F))
}

fn decode_branch_target(ins_off: usize, s: &[u8]) -> Option<(usize, bool)> {
    if s.len() == 2 && s[0] == 0xEB {
        let rel = s[1] as i8 as isize;
        let next = (ins_off + s.len()) as isize + rel;
        return usize::try_from(next).ok().map(|t| (t, true));
    }
    if s.len() == 5 && s[0] == 0xE9 {
        let rel = i32::from_le_bytes([s[1], s[2], s[3], s[4]]) as isize;
        let next = (ins_off + s.len()) as isize + rel;
        return usize::try_from(next).ok().map(|t| (t, true));
    }
    if s.len() == 2 && matches!(s[0], 0x70..=0x7F) {
        let rel = s[1] as i8 as isize;
        let next = (ins_off + s.len()) as isize + rel;
        return usize::try_from(next).ok().map(|t| (t, false));
    }
    if s.len() == 6 && s[0] == 0x0F && matches!(s[1], 0x80..=0x8F) {
        let rel = i32::from_le_bytes([s[2], s[3], s[4], s[5]]) as isize;
        let next = (ins_off + s.len()) as isize + rel;
        return usize::try_from(next).ok().map(|t| (t, false));
    }
    None
}

fn check_obj_hygiene(tag: &str, obj: &CompiledX86, expect_no_ymm: bool) {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};

    let start = obj.witness.layout.code_offset;
    let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
    let blocks = &obj.witness.blocks;
    let mut off_to_blk: BTreeMap<usize, usize> = BTreeMap::new();
    for (idx, blk) in blocks.iter().enumerate() {
        off_to_blk.entry(blk.byte_offset).or_insert(idx);
    }

    let mut seen_short_branch = false;
    let mut blk_succs: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
    for (blk_idx, blk) in blocks.iter().enumerate() {
        let mut off = blk.byte_offset;
        let mut succs = BTreeSet::new();
        let mut ends_uncond = false;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            assert!(!is_cvtsi2ss(s), "{tag}: unexpected cvtsi2ss instruction");
            if expect_no_ymm {
                assert!(
                    !is_push_or_pop(s),
                    "{tag}: callee-saved push/pop emitted: {s:02x?}"
                );
                assert!(
                    !is_vex_ymm(s),
                    "{tag}: unexpected YMM instruction in scalar popcnt"
                );
                assert!(
                    !is_vzeroupper(s),
                    "{tag}: unexpected vzeroupper in scalar popcnt"
                );
            } else {
                if blk_idx == 0 && !seen_short_branch && is_vex_ymm(s) {
                    panic!("{tag}: YMM instruction emitted in entry block before short-path check");
                }
                if is_branch_insn(s) {
                    seen_short_branch = true;
                }
            }
            if !ends_uncond {
                if let Some((target_off, is_uncond)) = decode_branch_target(off, s) {
                    if let Some(&target_blk) = off_to_blk.get(&target_off) {
                        succs.insert(target_blk);
                    }
                    if is_uncond {
                        ends_uncond = true;
                    }
                } else if s == [0xC3] {
                    ends_uncond = true;
                }
            }
            off += len;
        }
        if !ends_uncond && blk_idx + 1 < blocks.len() {
            succs.insert(blk_idx + 1);
        }
        blk_succs.push(succs.into_iter().collect());
    }

    if expect_no_ymm || blocks.is_empty() {
        return;
    }

    // Verify along all reachable CFG paths from block 0:
    // (1) no YMM instruction executes after `vzeroupper`, and
    // (2) every path that executes a YMM instruction executes `vzeroupper` before `ret`.
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert((0usize, false, false));
    queue.push_back((0usize, false, false));
    while let Some((blk_idx, mut post_vzu, mut seen_ymm)) = queue.pop_front() {
        let blk = &blocks[blk_idx];
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            if is_vex_ymm(s) {
                assert!(
                    !post_vzu,
                    "{tag}: YMM instruction reachable after vzeroupper in CFG (blk={blk_idx})"
                );
                seen_ymm = true;
                post_vzu = false;
            } else if is_vzeroupper(s) {
                post_vzu = true;
            }
            if s == [0xC3] {
                if seen_ymm {
                    assert!(
                        post_vzu,
                        "{tag}: path with YMM returned without executing vzeroupper (blk={blk_idx})"
                    );
                }
                break;
            }
            if matches!(decode_branch_target(off, s), Some((_, true))) {
                break;
            }
            off += len;
        }
        for &succ in &blk_succs[blk_idx] {
            let st = (succ, post_vzu, seen_ymm);
            if visited.insert(st) {
                queue.push_back(st);
            }
        }
    }
}

#[test]
fn law5_microarch_objdump_and_mir_slice_roundtrip() {
    // 1. Machine-code / peak_g hygiene checks.
    for (f, op, epi) in [
        (
            &build_xor_popcnt_ir("hyg_pop64", U64, false, 0),
            TwoBufReduceOp::XorPopcntU64,
            TwoBufPostEpilogue::IdentityU64,
        ),
        (
            &build_xor_popcnt_ir("hyg_pop8", U8, false, 0),
            TwoBufReduceOp::XorPopcntU8,
            TwoBufPostEpilogue::IdentityU64,
        ),
    ] {
        assert_twobuf_routed(f, false, op, epi);
        let low = select_function(f, None, None, PROF).expect("select popcnt");
        assert!(
            low.reg_map.peak_gprs <= 8,
            "{}: peak_gprs={} > 8",
            f.name,
            low.reg_map.peak_gprs
        );
        assert_eq!(low.reg_map.spills, 0, "{}: spills != 0", f.name);
        let obj = compile_x86_64_object(&low).expect("obj");
        check_isa_signature(&f.name, &obj, op);
        check_obj_hygiene(&f.name, &obj, false);
    }

    for (f, op, epi) in [
        (
            &build_u8_i32_ir("hyg_dot_u8", false, TwoBufPostEpilogue::IdentityI32, 0),
            TwoBufReduceOp::WidenMulU8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
        (
            &build_u8_i32_ir("hyg_subsq_u8", true, TwoBufPostEpilogue::NegI32, 0),
            TwoBufReduceOp::SubSqU8I32,
            TwoBufPostEpilogue::NegI32,
        ),
        (
            &build_cosine3_u8_ir("hyg_cos3_u8", CosineForm::OutBuf),
            TwoBufReduceOp::Cosine3U8I32,
            TwoBufPostEpilogue::IdentityI32,
        ),
    ] {
        assert_twobuf_routed(f, false, op, epi);
        let low = select_function(f, None, None, PROF).expect("select u8");
        let obj = compile_x86_64_object(&low).expect("obj");
        check_isa_signature(&f.name, &obj, op);
        check_obj_hygiene(&f.name, &obj, false);
    }

    let f_f32_neg = build_f32_reduce_ir("hyg_f32_neg", false, F32SubKind::NegNode);
    let s_f32_neg = classify_twobuf_reduce_with_fp_flag(&f_f32_neg, None, true).expect("spec");
    let map = packed_base_reg_map(&f_f32_neg, PROF).expect("map");
    let low_f32 = try_lower_twobuf_reduce_spec(&f_f32_neg, &map, PROF, &s_f32_neg).expect("lower");
    let obj_f32 = compile_x86_64_object(&low_f32).expect("obj f32");
    check_isa_signature(&f_f32_neg.name, &obj_f32, TwoBufReduceOp::F32FmaDot);
    check_obj_hygiene(&f_f32_neg.name, &obj_f32, false);

    // 2. End-to-end rustc MIR slice roundtrip with outer_gamma_chain.
    let mir_src = r#"
pub fn dot_u8_mir(a: &[u8], b: &[u8]) -> i32 {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut acc: i32 = 0;
    let mut i: usize = 0;
    while i < n {
        acc = acc.wrapping_add((a[i] as i32) * (b[i] as i32));
        i += 1;
    }
    acc
}

pub fn xor_popcnt_u64_mir(a: &[u64], b: &[u64]) -> u64 {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    while i < n {
        acc = acc.wrapping_add((a[i] ^ b[i]).count_ones() as u64);
        i += 1;
    }
    acc
}
"#;
    let m = compile_source_via_rustc_mir("w7b2_mir_slices", mir_src).expect("MIR compile");
    for f in &m.functions {
        let bundle = compile_and_verify_function(f, PROF, &CompileTarget::X86Object)
            .unwrap_or_else(|e| panic!("{}: compile_and_verify failed: {e:?}", f.name));
        let mut oracle = ZeroStubOracle;
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        if f.name.contains("dot_u8") {
            for &d in &[0usize, 7, 16, 33, 64] {
                let a: Vec<u8> = (0..d).map(|_| splitmix64(&mut seed) as u8).collect();
                let b: Vec<u8> = (0..d).map(|_| splitmix64(&mut seed) as u8).collect();
                let mut hbufs = vec![
                    a.iter().map(|&x| i64::from(x)).collect(),
                    b.iter().map(|&x| i64::from(x)).collect(),
                ];
                let expected = f
                    .eval_with_host(&[], &mut hbufs, &mut oracle)
                    .expect("eval");
                let exec_spec = ExecSpec {
                    buf_inputs: vec![a, b],
                    ..ExecSpec::default()
                };
                let got = read_i64_le(&run_elf_exec(
                    &format!("mir_dot_{d}"),
                    &bundle.lowered,
                    &exec_spec,
                ));
                assert_eq!(got, expected[0], "mir dot_u8 d={d}");
            }
        } else {
            for &d in &[0usize, 3, 8, 17] {
                let a: Vec<u64> = (0..d).map(|_| splitmix64(&mut seed)).collect();
                let b: Vec<u64> = (0..d).map(|_| splitmix64(&mut seed)).collect();
                let mut hbufs = vec![
                    a.iter().map(|&x| x as i64).collect(),
                    b.iter().map(|&x| x as i64).collect(),
                ];
                let expected = f
                    .eval_with_host(&[], &mut hbufs, &mut oracle)
                    .expect("eval");
                let exec_spec = ExecSpec {
                    buf_inputs: vec![pack_u64s(&a), pack_u64s(&b)],
                    ..ExecSpec::default()
                };
                let got = read_u64_le(&run_elf_exec(
                    &format!("mir_pop64_{d}"),
                    &bundle.lowered,
                    &exec_spec,
                ));
                assert_eq!(got, expected[0] as u64, "mir pop64 d={d}");
            }
        }
    }
}
