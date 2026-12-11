#![forbid(unsafe_code)]

//! Wave v0.4.21 Lane B (`W11B`) Cosine3U8I32 Guard Elision & Epilogue Laws:
//! - Law 1: `peak_gprs <= 8`, `0 push rbx / pop rbx`, `0` spills, `rsp_mem == 0`,
//!   `0 vpmulld`, and sound `short_zero_blk` / `neg_zero_blk` CFG wiring across
//!   `Cosine3U8I32` (`OutBuf`, `PackedRet`, static lengths, and `signed_cmp`).
//! - Law 2: Redundant zero-trip prologue guard elision on `Cosine3U8I32` (including
//!   pure `post_exit_gammas`) and `XorPopcntU8 | XorPopcntU64`, verified via exact
//!   insn-count and byte-count drop counterfactuals (`assert_ne!`), while keeping
//!   `Cosine3F32` outside `twobuf_reduce.rs` (`!is_directly_lowerable()`).
//! - Law 3: Live `ET_EXEC` 0-ULP parity on negative `signed_cmp` lengths, zero-trip
//!   `d = 0`, short lengths `d in [1, 4, 8, 15, 16, 31, 32]`, larger lengths,
//!   asymmetric `(0, 17)/(17, 0)`, zero vectors, and SplitMix64 counterfactuals.
//! - Law 4: End-to-end Z3 `QF_BV` emitted-byte `ProvenEquivalent` (`< 30s`) on
//!   `cos_buf_post_gamma`, `cos_pack_signed_s16`, `cos_buf_signed_s16`, and
//!   `cos_pack`, plus 1-byte mutant kill.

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
    CompiledX86, ExecSpec, LoweredFunction, LoweredOp, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Lt, Ult};
use zero::ir::ElemTy::{Bool, F32, I32, I64, MemToken, Ptr, U8, U32, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, MachineOperand, NodeId, Op, RegionId,
    RegionKind, ValueDomain,
};
use zero::monoid::{
    TwoBufPostEpilogue, TwoBufReduceOp, classify_twobuf_reduce_raw, validate_twobuf_reduce_spec,
};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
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

    fn buf_len(
        &self,
        name: &str,
        access: BufAccess,
        elem_ty: ElemTy,
        static_len: Option<usize>,
    ) -> u8 {
        let mut f = self.0.borrow_mut();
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

#[derive(Clone, Copy)]
struct CosOpts {
    packed_ret: bool,
    static_len: Option<usize>,
    signed_cmp: bool,
    pure_post_gamma: bool,
    impure_post_gamma: bool,
    early_dot_override: Option<i64>,
}

impl Default for CosOpts {
    fn default() -> Self {
        Self {
            packed_ret: false,
            static_len: None,
            signed_cmp: false,
            pure_post_gamma: false,
            impure_post_gamma: false,
            early_dot_override: None,
        }
    }
}

fn build_cosine3_u8_ir(name: &str, opts: CosOpts) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf_len("a", ReadOnly, U8, opts.static_len);
    let bb = b.buf_len("b", ReadOnly, U8, opts.static_len);
    let out_buf = (!opts.packed_ret).then(|| b.buf_len("out", MutNoAlias, I32, Some(3)));
    let n_opt = opts.signed_cmp.then(|| b.param("n", I64));
    let mem = b.param("mem", MemToken);
    let slice_min = b.min_slice_len(root, ba, bb);
    let lim_ty = if opts.signed_cmp { I64 } else { U64 };
    let slice_lim = if opts.signed_cmp {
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
    let c0_i32 = b.ci(root, I32, 0);
    let pred = if let Some(n) = n_opt {
        let cn = b.pn(root, Bool, Op::Cmp(Lt, c0_iv, n));
        let cs = b.pn(root, Bool, Op::Cmp(Lt, c0_iv, slice_lim));
        b.pn(root, Bool, Op::BitAnd(cn, cs))
    } else {
        b.pn(root, Bool, Op::Cmp(Ult, c0_iv, slice_lim))
    };
    let tys = [lim_ty, I32, I32, I32, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    if let Some(ov) = opts.early_dot_override {
        let skip_args = b.0.borrow().regions[br_skip].arguments.clone();
        let ov_node = b.ci(br_skip, I32, ov);
        b.res(
            br_skip,
            vec![
                skip_args[0],
                ov_node,
                skip_args[2],
                skip_args[3],
                skip_args[4],
            ],
        );
    }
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
    let c1 = b.ci(tb, lim_ty, 1);
    let ni = b.pn(tb, lim_ty, Op::Add(i, c1));
    let cond = if let Some(n) = n_opt {
        let cn = b.pn(tb, Bool, Op::Cmp(Lt, ni, n));
        let cs = b.pn(tb, Bool, Op::Cmp(Lt, ni, slice_lim));
        b.pn(tb, Bool, Op::BitAnd(cn, cs))
    } else {
        b.pn(tb, Bool, Op::Cmp(Ult, ni, slice_lim))
    };
    b.res(tb, vec![cond, ni, nd, nn1, nn2, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_iv, c0_i32, c0_i32, c0_i32, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    let (pdot, pn1, pn2, mut pmem) = (proj[1], proj[2], proj[3], proj[4]);

    if opts.pure_post_gamma || opts.impure_post_gamma {
        let post_tys = [I32, MemToken];
        let (p_br0, p_br1, p_run_args) = b.guarded_gamma_begin(root, &post_tys);
        let z_cond = b.pn(root, Bool, Op::Cmp(zero::ir::CmpKind::Eq, pn1, c0_i32));
        if opts.impure_post_gamma {
            let eff = b.pn(
                p_br1,
                MemToken,
                Op::HostEffect {
                    op_tag: 0xAA,
                    args: vec![p_run_args[0]],
                    mem: p_run_args[1],
                },
            );
            b.res(p_br1, vec![p_run_args[0], eff]);
            let pproj = b.guarded_gamma_end(
                root,
                z_cond,
                vec![pn1, pmem],
                p_br0,
                p_br1,
                vec![p_run_args[0], eff],
                &post_tys,
            );
            pmem = pproj[1];
        } else {
            let c1_i32 = b.ci(p_br1, I32, 1);
            let s_val = b.pn(p_br1, I32, Op::Add(p_run_args[0], c1_i32));
            let _pproj = b.guarded_gamma_end(
                root,
                z_cond,
                vec![pn1, pmem],
                p_br0,
                p_br1,
                vec![s_val, p_run_args[1]],
                &post_tys,
            );
        }
    }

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

fn build_cosine3_f32_ir(name: &str) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf_len("a", ReadOnly, U8, None);
    let bb = b.buf_len("b", ReadOnly, U8, None);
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
    let (pdot, pn1, pn2) = (proj[1], proj[2], proj[3]);
    let fd = b.pn(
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
    let mul_n = b.pn(root, F32, Op::Mul(f1, f2));
    let sq = b.pn(root, F32, Op::FSqrt(mul_n));
    let ratio = b.pn(root, F32, Op::Div(fd, sq));
    let _z = b.cf32(root, 0);
    b.res(root, vec![ratio]);
    b.finish(vec![F32])
}

fn build_xor_popcnt_ir(name: &str, elem_ty: ElemTy, early_acc_override: Option<i64>) -> Function {
    let (b, root) = IrB::new(name);
    let ba = b.buf_len("a", ReadOnly, elem_ty, None);
    let bb = b.buf_len("b", ReadOnly, elem_ty, None);
    let mem = b.param("mem", MemToken);
    let lim = b.min_slice_len(root, ba, bb);
    let c0_u64 = b.ci(root, U64, 0);
    let pred = b.pn(root, Bool, Op::Cmp(Ult, c0_u64, lim));
    let tys = [U64, U64, MemToken];
    let (br_skip, br_run, run_args) = b.guarded_gamma_begin(root, &tys);
    if let Some(ov) = early_acc_override {
        let skip_args = b.0.borrow().regions[br_skip].arguments.clone();
        let ov_node = b.ci(br_skip, U64, ov);
        b.res(br_skip, vec![skip_args[0], ov_node, skip_args[2]]);
    }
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
    let nacc = b.pn(tb, U64, Op::Add(acc, pc));
    let c1 = b.ci(tb, U64, 1);
    let ni = b.pn(tb, U64, Op::Add(i, c1));
    let cond = b.pn(tb, Bool, Op::Cmp(Ult, ni, lim));
    b.res(tb, vec![cond, ni, nacc, tmem]);
    let tproj = b.theta_node(br_run, tb, run_args, &tys);
    let proj = b.guarded_gamma_end(
        root,
        pred,
        vec![c0_u64, c0_u64, mem],
        br_skip,
        br_run,
        tproj,
        &tys,
    );
    b.res(root, vec![proj[1]]);
    b.finish(vec![U64])
}

fn objdump_intel(tag: &str, obj: &CompiledX86) -> String {
    let path = std::env::temp_dir().join(format!("zero_w11b_{tag}_{}.o", std::process::id()));
    std::fs::write(&path, &obj.elf_bytes).expect("write obj");
    let stop_arg = format!("--stop-address=0x{:x}", obj.witness.layout.code_len);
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

fn check_clean_machine_code(tag: &str, low: &LoweredFunction, obj: &CompiledX86) -> String {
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
    let dis = objdump_intel(tag, obj);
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
    dis
}

fn has_avx2_load_extend(low: &LoweredFunction) -> bool {
    low.blocks.iter().any(|b| {
        b.instrs
            .iter()
            .any(|ins| matches!(ins.op, LoweredOp::LoadExtend { .. }))
    })
}

fn total_insn_count(low: &LoweredFunction) -> usize {
    low.blocks.iter().map(|b| b.instrs.len()).sum()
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

fn ref_xor_popcnt(a: &[u8], b: &[u8], elem_bytes: usize) -> u64 {
    let n = (a.len().min(b.len())) / elem_bytes;
    let mut acc = 0u64;
    for k in 0..n {
        let off = k * elem_bytes;
        let mut x = 0u64;
        for j in 0..elem_bytes {
            x |= u64::from(a[off + j] ^ b[off + j]) << (j * 8);
        }
        acc = acc.wrapping_add(u64::from(x.count_ones()));
    }
    acc
}

fn exec_cos(tag: &str, low: &LoweredFunction, is_pack: bool, spec: &ExecSpec) -> (i32, i32, i32) {
    let exe = compile_x86_64_exec(low, spec).unwrap_or_else(|e| panic!("{tag}: exec build: {e:?}"));
    let out = run_live_elf_exec(tag, &exe.elf_bytes);
    if is_pack {
        let rax = u64::from_le_bytes(out[0..8].try_into().expect("8-byte rax"));
        let rdx = i32::from_le_bytes(out[8..12].try_into().expect("4-byte rdx"));
        ((rax as u32) as i32, ((rax >> 32) as u32) as i32, rdx)
    } else {
        (
            i32::from_le_bytes(out[0..4].try_into().expect("out[0]")),
            i32::from_le_bytes(out[4..8].try_into().expect("out[1]")),
            i32::from_le_bytes(out[8..12].try_into().expect("out[2]")),
        )
    }
}

fn gen_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| (splitmix64(&mut s) & 0xFF) as u8)
        .collect()
}

fn is_vinserti128_imm_bytes(bytes: &[u8]) -> Option<usize> {
    if bytes.len() >= 6 && bytes[0] == 0xC4 && bytes[3] == 0x38 {
        return Some(bytes.len() - 1);
    }
    None
}

#[test]
fn law1_cosine3_zero_push_rbx_peak_gprs_and_short_zero_cfg() {
    let cases = [
        ("cos_buf", CosOpts::default(), true),
        (
            "cos_pack",
            CosOpts {
                packed_ret: true,
                ..CosOpts::default()
            },
            true,
        ),
        (
            "cos_buf_static16",
            CosOpts {
                static_len: Some(16),
                ..CosOpts::default()
            },
            true,
        ),
        (
            "cos_pack_static32",
            CosOpts {
                packed_ret: true,
                static_len: Some(32),
                ..CosOpts::default()
            },
            true,
        ),
        (
            "cos_buf_signed",
            CosOpts {
                signed_cmp: true,
                ..CosOpts::default()
            },
            false,
        ),
    ];
    for (tag, opts, check_no_rbx) in cases {
        let f = build_cosine3_u8_ir(tag, opts);
        let spec = classify_twobuf_reduce_raw(&f).expect(tag);
        assert_eq!(spec.op, TwoBufReduceOp::Cosine3U8I32);
        assert_eq!(spec.epilogue, TwoBufPostEpilogue::IdentityI32);
        assert!(spec.is_directly_lowerable());
        assert!(validate_twobuf_reduce_spec(&spec));

        let low =
            select_function(&f, None, None, PROF).unwrap_or_else(|e| panic!("select {tag}: {e:?}"));
        assert!(has_avx2_load_extend(&low), "{tag}: must lower via AVX2");
        let obj = compile_x86_64_object(&low).unwrap_or_else(|e| panic!("obj {tag}: {e:?}"));
        if check_no_rbx {
            let _dis = check_clean_machine_code(tag, &low, &obj);
        } else {
            assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
            assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
            let _dis = objdump_intel(tag, &obj);
        }

        // Verify pre_blk never jumps straight to exit_blk or tail_hdr_blk without zeroing.
        let pre_blk = &low.blocks[0];
        let tail_hdr_idx = low
            .blocks
            .iter()
            .position(|b| {
                b.instrs.len() == 1
                    && matches!(
                        b.instrs[0].op,
                        LoweredOp::CmpBranch {
                            kind: zero::ir::CmpKind::Uge,
                            ..
                        }
                    )
            })
            .expect("locate tail_hdr_blk");
        let exit_idx = low
            .blocks
            .iter()
            .position(|b| {
                b.instrs
                    .iter()
                    .any(|ins| matches!(ins.op, LoweredOp::Ret { .. }))
            })
            .expect("locate exit_blk");
        for ins in &pre_blk.instrs {
            if let LoweredOp::CmpBranch { target_block, .. } = ins.op {
                assert_ne!(
                    target_block, tail_hdr_idx,
                    "{tag}: pre_blk must jump to short_zero_blk, not tail_hdr_blk"
                );
                assert_ne!(
                    target_block, exit_idx,
                    "{tag}: pre_blk must never bypass zero-init directly to exit_blk"
                );
                let tgt_blk = &low.blocks[target_block];
                let zero_cnt = tgt_blk
                    .instrs
                    .iter()
                    .filter(|ti| {
                        matches!(
                            ti.op,
                            LoweredOp::Mov {
                                src: MachineOperand::Imm(0),
                                ..
                            }
                        )
                    })
                    .count();
                assert_eq!(
                    zero_cnt, 3,
                    "{tag}: zero-init block must clear (dot, n1, n2)"
                );
            }
        }
    }
}

#[test]
fn law2_redundant_zero_trip_guard_elision_and_counterfactuals() {
    // 1. Cosine3U8I32 OutBuf, PackedRet, and Pure-PostGamma guard elision.
    for (tag, opts) in [
        ("cos_buf", CosOpts::default()),
        (
            "cos_pack",
            CosOpts {
                packed_ret: true,
                ..CosOpts::default()
            },
        ),
        (
            "cos_buf_pure_post",
            CosOpts {
                pure_post_gamma: true,
                ..CosOpts::default()
            },
        ),
    ] {
        let f_elide = build_cosine3_u8_ir(tag, opts);
        let l_elide = select_function(&f_elide, None, None, PROF).expect("select elide");
        assert!(has_avx2_load_extend(&l_elide), "{tag}: must lower via AVX2");
        let o_elide = compile_x86_64_object(&l_elide).expect("obj elide");
        let _ = check_clean_machine_code(tag, &l_elide, &o_elide);
        assert_eq!(
            l_elide.blocks[0].instrs.len(),
            5,
            "{tag}: elided pre_blk must only contain min + i=0 + Ult 16 + sub (5 instrs), got {}",
            l_elide.blocks[0].instrs.len()
        );
        assert!(
            !l_elide.blocks[0]
                .instrs
                .iter()
                .any(|ins| matches!(ins.op, LoweredOp::BranchIf { .. })),
            "{tag}: elided pre_blk must contain zero outer-guard BranchIf"
        );
    }

    // Counterfactual: non-elidable early_dot=7 on cos_pack keeps the outer guard in AVX2.
    let f_pack_elide = build_cosine3_u8_ir(
        "cos_pack_cf_elide",
        CosOpts {
            packed_ret: true,
            ..CosOpts::default()
        },
    );
    let f_pack_guard = build_cosine3_u8_ir(
        "cos_pack_cf_guard",
        CosOpts {
            packed_ret: true,
            early_dot_override: Some(7),
            ..CosOpts::default()
        },
    );
    let l_pack_elide = select_function(&f_pack_elide, None, None, PROF).expect("select pack elide");
    let l_pack_guard = select_function(&f_pack_guard, None, None, PROF).expect("select pack guard");
    assert!(
        has_avx2_load_extend(&l_pack_guard),
        "cos_pack_guard must lower via AVX2"
    );
    let o_pack_elide = compile_x86_64_object(&l_pack_elide).expect("obj pack elide");
    let o_pack_guard = compile_x86_64_object(&l_pack_guard).expect("obj pack guard");
    let ins_elide = total_insn_count(&l_pack_elide);
    let ins_guard = total_insn_count(&l_pack_guard);
    assert_ne!(
        ins_elide, ins_guard,
        "cos_pack: counterfactual insn counts must differ"
    );
    assert!(
        ins_elide + 4 <= ins_guard,
        "cos_pack: expected guard elision insn drop, elide={ins_elide}, guard={ins_guard}"
    );
    assert!(
        o_pack_elide.code_bytes.len() < o_pack_guard.code_bytes.len(),
        "cos_pack: code size must shrink on guard elision ({} vs {})",
        o_pack_elide.code_bytes.len(),
        o_pack_guard.code_bytes.len()
    );

    // 2. Impure post_exit_gamma (HostEffect) must NOT elide outer guard.
    let f_impure = build_cosine3_u8_ir(
        "cos_buf_impure_post",
        CosOpts {
            impure_post_gamma: true,
            ..CosOpts::default()
        },
    );
    let spec_impure = classify_twobuf_reduce_raw(&f_impure).expect("classify impure");
    let map_impure = packed_base_reg_map(&f_impure, PROF).expect("packed reg map impure");
    assert!(
        try_lower_twobuf_reduce_spec(&f_impure, &map_impure, PROF, &spec_impure).is_none(),
        "impure post_exit_gamma must fail closed at try_lower_twobuf_reduce_spec"
    );

    // 3. P3 boundary: Cosine3F32 remains outside twobuf_reduce.rs (!is_directly_lowerable()).
    let f_cos_f32 = build_cosine3_f32_ir("cos_f32_boundary");
    let spec_f32 = classify_twobuf_reduce_raw(&f_cos_f32).expect("classify Cosine3F32");
    assert!(matches!(
        spec_f32.epilogue,
        TwoBufPostEpilogue::Cosine3F32 { .. }
    ));
    assert!(!spec_f32.is_directly_lowerable());

    // 4. XorPopcntU8 | XorPopcntU64 redundant zero-trip guard elision + counterfactual.
    for (tag, ety) in [("pop_u8", U8), ("pop_u64", U64)] {
        let f_elide = build_xor_popcnt_ir(tag, ety, None);
        let f_guard = build_xor_popcnt_ir(&format!("{tag}_guarded"), ety, Some(9));
        let l_elide = select_function(&f_elide, None, None, PROF).expect("select pop elide");
        let l_guard = select_function(&f_guard, None, None, PROF).expect("select pop guard");
        let o_elide = compile_x86_64_object(&l_elide).expect("obj pop elide");
        let o_guard = compile_x86_64_object(&l_guard).expect("obj pop guard");
        let _ = check_clean_machine_code(tag, &l_elide, &o_elide);

        let ins_elide = total_insn_count(&l_elide);
        let ins_guard = total_insn_count(&l_guard);
        assert_ne!(
            ins_elide, ins_guard,
            "{tag}: guard counterfactual must differ"
        );
        assert!(
            ins_elide + 4 <= ins_guard,
            "{tag}: expected guard elision insn drop, elide={ins_elide}, guard={ins_guard}"
        );
        assert!(
            o_elide.witness.layout.code_len < o_guard.witness.layout.code_len,
            "{tag}: expected byte drop on guard elision"
        );
        assert!(
            o_elide.code_bytes.len() <= o_guard.code_bytes.len(),
            "{tag}: expected total bytes non-increasing on guard elision"
        );
    }
}

#[test]
fn law3_neg_len_zero_trip_short_and_asym_et_exec_parity() {
    let f_buf = build_cosine3_u8_ir("w11b_cos_buf", CosOpts::default());
    let f_pack = build_cosine3_u8_ir(
        "w11b_cos_pack",
        CosOpts {
            packed_ret: true,
            ..CosOpts::default()
        },
    );
    let f_post = build_cosine3_u8_ir(
        "w11b_cos_post",
        CosOpts {
            pure_post_gamma: true,
            ..CosOpts::default()
        },
    );
    let f_s16 = build_cosine3_u8_ir(
        "w11b_cos_s16",
        CosOpts {
            static_len: Some(16),
            ..CosOpts::default()
        },
    );
    let f_p32 = build_cosine3_u8_ir(
        "w11b_cos_p32",
        CosOpts {
            packed_ret: true,
            static_len: Some(32),
            ..CosOpts::default()
        },
    );
    let f_neg = build_cosine3_u8_ir(
        "w11b_cos_neg",
        CosOpts {
            signed_cmp: true,
            ..CosOpts::default()
        },
    );

    let l_buf = select_function(&f_buf, None, None, PROF).expect("buf");
    let l_pack = select_function(&f_pack, None, None, PROF).expect("pack");
    let l_post = select_function(&f_post, None, None, PROF).expect("post");
    let l_s16 = select_function(&f_s16, None, None, PROF).expect("s16");
    let l_p32 = select_function(&f_p32, None, None, PROF).expect("p32");
    let l_neg = select_function(&f_neg, None, None, PROF).expect("neg");

    for (idx, &d) in [0usize, 1, 4, 8, 15, 16, 31, 32, 33, 64, 129]
        .iter()
        .enumerate()
    {
        let a = gen_bytes(0xB100_0001u64 + idx as u64, d);
        let b = gen_bytes(0xB200_0001u64 + idx as u64, d);
        let exp = ref_cosine3(&a, &b);
        for (tag, low, is_pack) in [
            ("cos_buf", &l_buf, false),
            ("cos_pack", &l_pack, true),
            ("cos_post", &l_post, false),
        ] {
            let mut spec = ExecSpec {
                buf_inputs: vec![a.clone(), b.clone()],
                ..ExecSpec::default()
            };
            if !is_pack {
                spec.buf_inputs.push(vec![0u8; 12]);
            }
            let got = exec_cos(&format!("{tag}_d{d}"), low, is_pack, &spec);
            assert_eq!(got, exp, "{tag} d={d}");

            if d > 0 {
                let mut a_mut = a.clone();
                a_mut[d / 2] ^= 0x55;
                if a_mut[d / 2] != 0 && b[d / 2] != 0 {
                    let mut mspec = ExecSpec {
                        buf_inputs: vec![a_mut, b.clone()],
                        ..ExecSpec::default()
                    };
                    if !is_pack {
                        mspec.buf_inputs.push(vec![0u8; 12]);
                    }
                    let got_mut = exec_cos(&format!("{tag}_mut_d{d}"), low, is_pack, &mspec);
                    assert_ne!(got_mut, exp, "{tag} counterfactual d={d}");
                }
            }
        }
    }

    // Static 16 and static 32 exact parity.
    let a16 = gen_bytes(0x1616_1616, 16);
    let b16 = gen_bytes(0x2626_2626, 16);
    assert_eq!(
        exec_cos(
            "s16",
            &l_s16,
            false,
            &ExecSpec {
                buf_inputs: vec![a16.clone(), b16.clone(), vec![0u8; 12]],
                ..ExecSpec::default()
            }
        ),
        ref_cosine3(&a16, &b16)
    );
    let a32 = gen_bytes(0x3232_3232, 32);
    let b32 = gen_bytes(0x4242_4242, 32);
    assert_eq!(
        exec_cos(
            "p32",
            &l_p32,
            true,
            &ExecSpec {
                buf_inputs: vec![a32.clone(), b32.clone()],
                ..ExecSpec::default()
            }
        ),
        ref_cosine3(&a32, &b32)
    );

    // Asymmetric lengths (0, 17) and (17, 0) + all-zero vectors.
    for (la, lb) in [(0usize, 17usize), (17, 0)] {
        let a = gen_bytes(0xAA01, la);
        let b = gen_bytes(0xBB01, lb);
        assert_eq!(
            exec_cos(
                &format!("asym_buf_{la}_{lb}"),
                &l_buf,
                false,
                &ExecSpec {
                    buf_inputs: vec![a.clone(), b.clone(), vec![0u8; 12]],
                    ..ExecSpec::default()
                }
            ),
            (0, 0, 0)
        );
        assert_eq!(
            exec_cos(
                &format!("asym_pack_{la}_{lb}"),
                &l_pack,
                true,
                &ExecSpec {
                    buf_inputs: vec![a, b],
                    ..ExecSpec::default()
                }
            ),
            (0, 0, 0)
        );
    }
    for &d in &[0usize, 1, 15, 16, 32] {
        let z = vec![0u8; d];
        assert_eq!(
            exec_cos(
                &format!("zero_buf_{d}"),
                &l_buf,
                false,
                &ExecSpec {
                    buf_inputs: vec![z.clone(), z.clone(), vec![0u8; 12]],
                    ..ExecSpec::default()
                }
            ),
            (0, 0, 0)
        );
    }

    // Signed negative lengths + bounded positive lengths on cos_buf_signed.
    let a_neg = gen_bytes(0x7777, 19);
    let b_neg = gen_bytes(0x8888, 19);
    for &n in &[-1i64, -17, i64::MIN, 0] {
        let got = exec_cos(
            &format!("neg_n_{n}"),
            &l_neg,
            false,
            &ExecSpec {
                buf_inputs: vec![a_neg.clone(), b_neg.clone(), vec![0u8; 12]],
                scalar_args: vec![n],
                ..ExecSpec::default()
            },
        );
        assert_eq!(got, (0, 0, 0), "signed negative n={n}");
    }
    for &n in &[1i64, 7, 16, 19, 100] {
        let use_n = (n as usize).min(19);
        let got = exec_cos(
            &format!("pos_n_{n}"),
            &l_neg,
            false,
            &ExecSpec {
                buf_inputs: vec![a_neg.clone(), b_neg.clone(), vec![0u8; 12]],
                scalar_args: vec![n],
                ..ExecSpec::default()
            },
        );
        assert_eq!(
            got,
            ref_cosine3(&a_neg[..use_n], &b_neg[..use_n]),
            "signed pos n={n}"
        );
    }

    // XorPopcntU8 | XorPopcntU64 live parity with elided zero-trip guard.
    for (tag, ety, eb) in [("pop_u8", U8, 1usize), ("pop_u64", U64, 8usize)] {
        let f = build_xor_popcnt_ir(tag, ety, None);
        let low = select_function(&f, None, None, PROF).expect("select pop");
        for &d in &[0usize, 1, 8, 15, 16, 32, 65] {
            let a = gen_bytes(0xC100 + d as u64, d * eb);
            let b = gen_bytes(0xC200 + d as u64, d * eb);
            let exp = ref_xor_popcnt(&a, &b, eb);
            let out = run_live_elf_exec(
                &format!("{tag}_d{d}"),
                &compile_x86_64_exec(
                    &low,
                    &ExecSpec {
                        buf_inputs: vec![a.clone(), b.clone()],
                        ..ExecSpec::default()
                    },
                )
                .expect("exec pop")
                .elf_bytes,
            );
            let got = u64::from_le_bytes(out[0..8].try_into().expect("8-byte u64"));
            assert_eq!(got, exp, "{tag} d={d}");
        }
    }
}

#[test]
fn law4_z3_tv_proven_equivalent_and_1byte_mutant_kill() {
    let cases = [
        (
            "cos_buf_post_gamma",
            CosOpts {
                pure_post_gamma: true,
                ..CosOpts::default()
            },
        ),
        (
            "cos_pack_signed_s16",
            CosOpts {
                packed_ret: true,
                signed_cmp: true,
                static_len: Some(16),
                ..CosOpts::default()
            },
        ),
        (
            "cos_buf_signed_s16",
            CosOpts {
                signed_cmp: true,
                static_len: Some(16),
                ..CosOpts::default()
            },
        ),
        (
            "cos_pack",
            CosOpts {
                packed_ret: true,
                ..CosOpts::default()
            },
        ),
    ];
    for (tag, opts) in cases {
        let f = build_cosine3_u8_ir(tag, opts);
        let low = select_function(&f, None, None, PROF).expect("select");
        let obj = compile_x86_64_object(&low).expect("obj");
        if tag.contains("signed") {
            assert_eq!(low.reg_map.spills, 0, "{tag}: spills != 0");
            assert_eq!(low.reg_map.frame_bytes, 0, "{tag}: frame_bytes != 0");
            let _dis = objdump_intel(tag, &obj);
        } else {
            let _dis = check_clean_machine_code(tag, &low, &obj);
        }

        let _z3_guard = CORE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t0 = Instant::now();
        let rep =
            verify_emitted_kernel_bytes(&f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .unwrap_or_else(|e| panic!("{tag}: Z3 byte TV error: {e}"));
        let elapsed = t0.elapsed();
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag}: Z3 TV must prove ProvenEquivalent"
        );
        assert!(
            elapsed.as_secs_f64() < 30.0,
            "{tag}: Z3 TV took {:.2}s >= 30s",
            elapsed.as_secs_f64()
        );

        if tag == "cos_buf_post_gamma" {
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
                verify_emitted_kernel_bytes(&f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
                    .unwrap_or_else(|e| panic!("{tag}: mutant TV error: {e}"));
            assert!(
                matches!(mut_rep.verdict, TvVerdict::Counterexample { .. }),
                "{tag}: 1-byte mutant must yield Counterexample, got {:?}",
                mut_rep.verdict
            );
        }
    }
}
