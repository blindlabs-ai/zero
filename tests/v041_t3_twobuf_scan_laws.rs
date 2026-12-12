//! Wave `v0.4.1` Lane T3 laws: 2-Buffer and 1-Slice Two-Offset Early-Exit
//! BytePredScan (`vpcmpeqb + vpmovmskb + [not] + tzcnt`).
//! - Law 1: `zopfli_get_match` + `two_slice_cont` + `two_slice_eq_sentinel` +
//!   `while i < lim && a[i] == b[i]` + `1-slice two-offset` + `I8` -> `VecU8x32`,
//!   0 spills, TCB `verify_all`, and SplitMix64 `ET_EXEC == eval_with_host` across
//!   lengths `{0,1,15,31,32,33,63,64,113,258,1024}` plus `n > min_len` all-equal.
//! - Law 2: Live Z3 `QF_BV` `verify_emitted_kernel_bytes` (`N=32`, `UNSAT`) and
//!   1-bit VEX flip (`vpcmpeqb` / `vpmovmskb`) proving `SAT` (`assert_ne!`).
//! - Law 3: Negative knockouts (missing sentinel, impure `HostEffect`,
//!   mismatched `U8`/`I8`, uncertified offset bounds, reachable sentinel).

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;

use std::cell::RefCell;

use exec::run_live_elf_exec;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::{
    ExecSpec, SelectedClass, compile_function_x86_64, compile_x86_64_exec, select_function,
};
use zero::fe::parse_rust_module;
use zero::ir::BufAccess::ReadOnly;
use zero::ir::CmpKind::{Eq, Ne, Ule, Ult};
use zero::ir::ElemTy::{Bool, I8, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, NodeId, Op, RegionId, RegionKind,
    RvsdgModule, ValueDomain, ZeroStubOracle,
};
use zero::opt::monoid_vec::{BytePredKind, classify_twobuf_byte_scan};
use zero::opt::prove_and_optimize;
use zero::tcb::check_lowering;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const LENS: [usize; 11] = [0, 1, 15, 31, 32, 33, 63, 64, 113, 258, 1024];

const ZOPFLI_SRC: &str = r#"
pub fn zopfli_get_match(scan: &[u8], prev: &[u8], n: usize) -> usize {
    let mut i = 0usize;
    let mut mismatch = n;
    while i < n && i < scan.len() && i < prev.len() {
        if scan[i] != prev[i] && mismatch == n {
            mismatch = i;
        }
        i += 1usize;
    }
    mismatch
}
"#;

const TWO_SLICE_CONT_SRC: &str = r#"
pub fn two_slice_cont(a: &[u8], b: &[u8], n: usize) -> usize {
    let mut i = 0usize;
    let mut mismatch = n;
    let mut cont = true;
    while i < n && i < a.len() && i < b.len() && cont {
        if a[i] != b[i] {
            mismatch = i;
            cont = false;
        }
        i += 1usize;
    }
    mismatch
}
"#;

const WHILE_EQ_SRC: &str = r#"
pub fn while_eq_len(a: &[u8], b: &[u8], n: usize) -> usize {
    let mut i = 0usize;
    while i < n && i < a.len() && i < b.len() && a[i] == b[i] {
        i += 1usize;
    }
    i
}
"#;

const ONE_SLICE_OFF_SRC: &str = r#"
pub fn one_slice_off_scan(buf: &[u8], off_a: usize, off_b: usize, n: usize) -> usize {
    let mut i = 0usize;
    let mut mismatch = n;
    if off_a <= buf.len() && off_b <= buf.len() {
        let lim = (buf.len() - off_a).min(buf.len() - off_b).min(n);
        while i < lim {
            if buf[off_a + i] != buf[off_b + i] && mismatch == n {
                mismatch = i;
            }
            i += 1usize;
        }
    }
    mismatch
}
"#;

struct B(RefCell<Function>);

impl B {
    fn new(name: &str) -> (Self, RegionId) {
        let f = Function::new(name);
        let root = f.root_region;
        (Self(RefCell::new(f)), root)
    }
    fn finish(self) -> Function {
        self.0.into_inner()
    }
    fn ci(&self, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
        self.0.borrow_mut().push_node(r, ty, Op::ConstInt(v))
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
    fn buf(&self, name: &str, access: BufAccess, elem_ty: ElemTy, static_len: Option<usize>) -> u8 {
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
        f.params.last_mut().expect("param").buf = Some(id);
        id
    }
    fn br(&self, p: RegionId, br_idx: usize, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let kind = RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: br_idx,
        };
        let br = f.new_region(p, kind);
        let args = tys.iter().map(|&t| f.add_region_arg(br, t, None)).collect();
        (br, args)
    }
    fn theta(&self, p: RegionId, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
        let mut f = self.0.borrow_mut();
        let tb = f.new_region(p, RegionKind::ThetaBody { theta_node: 0 });
        let args = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
        (tb, args)
    }
    fn projs(&self, p: RegionId, owner: NodeId, out_tys: &[ElemTy]) -> Vec<NodeId> {
        (0..out_tys.len())
            .map(|i| self.pn(p, out_tys[i], Op::Project { owner, index: i }))
            .collect()
    }
    fn w_gamma(
        &self,
        p: RegionId,
        pred: NodeId,
        inputs: Vec<NodeId>,
        branches: Vec<RegionId>,
        out_tys: &[ElemTy],
    ) -> Vec<NodeId> {
        let gn = self.pn(
            p,
            out_tys[0],
            Op::Gamma {
                pred,
                inputs,
                branches: branches.clone(),
                output_tys: out_tys.to_vec(),
            },
        );
        {
            let mut f = self.0.borrow_mut();
            for (idx, br) in branches.into_iter().enumerate() {
                f.regions[br].kind = RegionKind::GammaBranch {
                    gamma_node: gn,
                    branch_idx: idx,
                };
            }
        }
        self.projs(p, gn, out_tys)
    }
    fn w_theta(
        &self,
        p: RegionId,
        inputs: Vec<NodeId>,
        body: RegionId,
        out_tys: &[ElemTy],
    ) -> Vec<NodeId> {
        let th = self.pn(
            p,
            out_tys[0],
            Op::Theta {
                inputs,
                body,
                output_tys: out_tys.to_vec(),
            },
        );
        self.0.borrow_mut().regions[body].kind = RegionKind::ThetaBody { theta_node: th };
        self.projs(p, th, out_tys)
    }
}

fn contains_subseq(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

fn contains_tzcnt(code: &[u8]) -> bool {
    code.windows(3).any(|w| w == [0xF3, 0x0F, 0xBC])
        || code
            .windows(4)
            .any(|w| w[0] == 0xF3 && w[2] == 0x0F && w[3] == 0xBC)
}

fn compile_verify_twobuf_opts(
    func: &Function,
    run_opt: bool,
) -> (Function, zero::asm::LoweredFunction, zero::asm::CompiledX86) {
    let (of, witness, reg_map) = if run_opt {
        let opt = prove_and_optimize(func, ArchProfile::X86_64Avx2)
            .unwrap_or_else(|e| panic!("prove_and_optimize({}): {e:?}", func.name));
        (
            opt.optimized.func,
            Some(opt.post_fixpoint.witness),
            Some(opt.reg_map),
        )
    } else {
        (func.clone(), None, None)
    };
    let raw_plan = zero::opt::monoid_vec::classify_twobuf_byte_scan_raw(&of, None);
    let plan = classify_twobuf_byte_scan(&of).unwrap_or_else(|| {
        panic!(
            "classify_twobuf_byte_scan failed for {}:\n{of:#?}",
            func.name,
        )
    });
    assert!(
        raw_plan.is_some(),
        "raw_plan was None while normalized succeeded for {}",
        func.name
    );
    assert!(matches!(plan.pred, BytePredKind::TwoBufMismatch { .. }));

    let lf = select_function(
        &of,
        witness.as_ref(),
        reg_map.as_ref(),
        ArchProfile::X86_64Avx2,
    )
    .expect("select_function");
    assert_eq!(lf.primary_class, SelectedClass::VecU8x32);

    let obj = compile_function_x86_64(
        &of,
        witness.as_ref(),
        reg_map.as_ref(),
        ArchProfile::X86_64Avx2,
    )
    .expect("compile_function_x86_64");
    check_lowering(&RvsdgModule::single(of.clone()), &obj.witness).expect("TCB check_lowering");
    assert_eq!(
        obj.witness.reg_map.stack_slots.len(),
        0,
        "expected 0 spills"
    );
    assert!(obj.code_bytes.contains(&0x74), "missing vpcmpeqb 0x74");
    assert!(obj.code_bytes.contains(&0xD7), "missing vpmovmskb 0xD7");
    assert!(contains_tzcnt(&obj.code_bytes), "missing tzcnt");
    assert!(
        contains_subseq(&obj.code_bytes, &[0xC5, 0xF8, 0x77]),
        "missing vzeroupper"
    );
    (of, lf, obj)
}

fn compile_verify_twobuf(
    func: &Function,
) -> (Function, zero::asm::LoweredFunction, zero::asm::CompiledX86) {
    compile_verify_twobuf_opts(func, true)
}

fn eval_fn(func: &Function, bufs: &[Vec<u8>], scalar_args: &[i64]) -> u64 {
    let mut bdata: Vec<Vec<i64>> = bufs
        .iter()
        .map(|b| b.iter().map(|&x| i64::from(x)).collect())
        .collect();
    let mut oracle = ZeroStubOracle;
    let res = func
        .eval_with_host(scalar_args, &mut bdata, &mut oracle)
        .expect("eval_with_host");
    res[0] as u64
}

fn exec_fn(
    lf: &zero::asm::LoweredFunction,
    tag: &str,
    bufs: Vec<Vec<u8>>,
    scalar_args: Vec<i64>,
) -> u64 {
    let spec = ExecSpec {
        buf_inputs: bufs,
        scalar_args,
        primary_out_buf: None,
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec(lf, &spec).expect("compile_x86_64_exec");
    let out = run_live_elf_exec(tag, &exe.elf_bytes);
    read_u64(&out)
}

fn fill_bytes(seed: &mut u64, len: usize) -> Vec<u8> {
    (0..len).map(|_| (splitmix64(seed) & 0xFF) as u8).collect()
}

fn build_permuted_sentinel_ir(
    ty: ElemTy,
    ty_b: ElemTy,
    with_sentinel: bool,
    init_acc_const: Option<i64>,
    static_len: Option<usize>,
    impure: bool,
) -> Function {
    let (b, root) = B::new("twobuf_ir_kernel");
    b.0.borrow_mut().return_tys = vec![U64];
    let ba = b.buf("a", ReadOnly, ty, static_len);
    let bb = b.buf("b", ReadOnly, ty_b, static_len);
    let n = b.param("n", U64);
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let z = b.ci(root, U64, 0);
    let la = b.pn(root, U64, Op::SliceLen(ba));
    let lb = b.pn(root, U64, Op::SliceLen(bb));
    let min_ab = b.pn(root, U64, Op::Min(la, lb));
    let lim = b.pn(root, U64, Op::Min(min_ab, n));
    let guard = b.pn(root, Bool, Op::Cmp(Ult, z, lim));

    let init_acc = match init_acc_const {
        Some(c) => b.ci(root, U64, c),
        None => n,
    };

    let (br_fail, fa) = b.br(root, 0, &[U64, MemToken]);
    b.res(br_fail, vec![fa[0], fa[1]]);

    let (br_ok, oa) = b.br(root, 1, &[U64, MemToken]);
    let (tb, ta) = b.theta(br_ok, &[U64, U64, MemToken]);
    // Permuted slots: slot 0 = acc (mismatch), slot 1 = i!
    let tb_acc = ta[0];
    let tb_i = ta[1];
    let tb_m = ta[2];
    let v_a = b.pn(
        tb,
        ty,
        Op::Load {
            mem: tb_m,
            buf: ba,
            idx: tb_i,
        },
    );
    let v_b = b.pn(
        tb,
        ty_b,
        Op::Load {
            mem: tb_m,
            buf: bb,
            idx: tb_i,
        },
    );
    let v_b_cmp = if ty != ty_b {
        b.pn(
            tb,
            ty,
            Op::Cast {
                val: v_b,
                to: ty,
                signed: false,
            },
        )
    } else {
        v_b
    };
    let cmp_ne = b.pn(tb, Bool, Op::Cmp(Ne, v_a, v_b_cmp));
    let cond = if with_sentinel {
        let sent_in = match init_acc_const {
            Some(c) => b.ci(tb, U64, c),
            None => oa[0],
        };
        let sent = b.pn(tb, Bool, Op::Cmp(Eq, tb_acc, sent_in));
        b.pn(tb, Bool, Op::BitAnd(cmp_ne, sent))
    } else {
        cmp_ne
    };
    let next_acc = b.pn(
        tb,
        U64,
        Op::Select {
            cond,
            t_val: tb_i,
            f_val: tb_acc,
        },
    );
    let out_m = if impure {
        b.pn(
            tb,
            MemToken,
            Op::HostEffect {
                mem: tb_m,
                op_tag: 77,
                args: vec![tb_i],
            },
        )
    } else {
        tb_m
    };
    let one = b.ci(tb, U64, 1);
    let next_i = b.pn(tb, U64, Op::Add(tb_i, one));
    let cont = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
    b.res(tb, vec![cont, next_acc, next_i, out_m]);

    let th = b.w_theta(br_ok, vec![oa[0], z, oa[1]], tb, &[U64, U64, MemToken]);
    b.res(br_ok, vec![th[0], th[2]]);

    let g = b.w_gamma(
        root,
        guard,
        vec![init_acc, m0],
        vec![br_fail, br_ok],
        &[U64, MemToken],
    );
    b.res(root, vec![g[0]]);
    b.finish()
}

fn build_fixed32_while_eq_ir() -> Function {
    let (b, root) = B::new("fixed32_while_eq");
    b.0.borrow_mut().return_tys = vec![U64];
    let ba = b.buf("a", ReadOnly, U8, Some(32));
    let bb = b.buf("b", ReadOnly, U8, Some(32));
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let z = b.ci(root, U64, 0);
    let c32 = b.ci(root, U64, 32);

    let (tb, ta) = b.theta(root, &[U64, MemToken]);
    let tb_i = ta[0];
    let tb_m = ta[1];
    let v_a = b.pn(
        tb,
        U8,
        Op::Load {
            mem: tb_m,
            buf: ba,
            idx: tb_i,
        },
    );
    let v_b = b.pn(
        tb,
        U8,
        Op::Load {
            mem: tb_m,
            buf: bb,
            idx: tb_i,
        },
    );
    let cmp_eq = b.pn(tb, Bool, Op::Cmp(Eq, v_a, v_b));
    let one = b.ci(tb, U64, 1);
    let inc_i = b.pn(tb, U64, Op::Add(tb_i, one));
    let next_i = b.pn(
        tb,
        U64,
        Op::Select {
            cond: cmp_eq,
            t_val: inc_i,
            f_val: tb_i,
        },
    );
    let in_bounds = b.pn(tb, Bool, Op::Cmp(Ult, next_i, c32));
    let cont = b.pn(tb, Bool, Op::BitAnd(cmp_eq, in_bounds));
    b.res(tb, vec![cont, next_i, tb_m]);

    let th = b.w_theta(root, vec![z, m0], tb, &[U64, MemToken]);
    b.res(root, vec![th[0]]);
    b.finish()
}

fn build_uncertified_offset_ir() -> Function {
    let (b, root) = B::new("uncertified_off");
    b.0.borrow_mut().return_tys = vec![U64];
    let buf = b.buf("buf", ReadOnly, U8, None);
    let off_a = b.param("off_a", U64);
    let off_b = b.param("off_b", U64);
    let n = b.param("n", U64);
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let z = b.ci(root, U64, 0);
    let guard = b.pn(root, Bool, Op::Cmp(Ult, z, n));

    let (br_fail, fa) = b.br(root, 0, &[U64, MemToken]);
    b.res(br_fail, vec![z, fa[1]]);

    let (br_ok, oa) = b.br(root, 1, &[U64, MemToken]);
    let (tb, ta) = b.theta(br_ok, &[U64, MemToken]);
    let tb_i = ta[0];
    let tb_m = ta[1];
    let ia = b.pn(tb, U64, Op::Add(off_a, tb_i));
    let ib = b.pn(tb, U64, Op::Add(off_b, tb_i));
    let v_a = b.pn(
        tb,
        U8,
        Op::Load {
            mem: tb_m,
            buf,
            idx: ia,
        },
    );
    let v_b = b.pn(
        tb,
        U8,
        Op::Load {
            mem: tb_m,
            buf,
            idx: ib,
        },
    );
    let cmp_eq = b.pn(tb, Bool, Op::Cmp(Eq, v_a, v_b));
    let one = b.ci(tb, U64, 1);
    let inc_i = b.pn(tb, U64, Op::Add(tb_i, one));
    let next_i = b.pn(
        tb,
        U64,
        Op::Select {
            cond: cmp_eq,
            t_val: inc_i,
            f_val: tb_i,
        },
    );
    let lt_n = b.pn(tb, Bool, Op::Cmp(Ult, next_i, n));
    let cont = b.pn(tb, Bool, Op::BitAnd(cmp_eq, lt_n));
    b.res(tb, vec![cont, next_i, tb_m]);

    let th = b.w_theta(br_ok, vec![oa[0], oa[1]], tb, &[U64, MemToken]);
    b.res(br_ok, vec![th[0], th[1]]);
    let g = b.w_gamma(
        root,
        guard,
        vec![z, m0],
        vec![br_fail, br_ok],
        &[U64, MemToken],
    );
    b.res(root, vec![g[0]]);
    b.finish()
}

fn build_bounded_offset_ir() -> Function {
    let (b, root) = B::new("bounded_off");
    b.0.borrow_mut().return_tys = vec![U64];
    let buf = b.buf("buf", ReadOnly, U8, None);
    let off_a = b.param("off_a", U64);
    let off_b = b.param("off_b", U64);
    let n = b.param("n", U64);
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let z = b.ci(root, U64, 0);
    let len = b.pn(root, U64, Op::SliceLen(buf));
    let ca = b.pn(root, Bool, Op::Cmp(Ule, off_a, len));
    let cb = b.pn(root, Bool, Op::Cmp(Ule, off_b, len));
    let g1 = b.pn(root, Bool, Op::BitAnd(ca, cb));
    let rem_a = b.pn(root, U64, Op::Sub(len, off_a));
    let rem_b = b.pn(root, U64, Op::Sub(len, off_b));
    let min_rem = b.pn(root, U64, Op::Min(rem_a, rem_b));
    let lim = b.pn(root, U64, Op::Min(min_rem, n));
    let g2 = b.pn(root, Bool, Op::Cmp(Ult, z, lim));
    let guard = b.pn(root, Bool, Op::BitAnd(g1, g2));

    let (br_fail, fa) = b.br(root, 0, &[U64, MemToken]);
    b.res(br_fail, vec![z, fa[1]]);

    let (br_ok, oa) = b.br(root, 1, &[U64, MemToken]);
    let (tb, ta) = b.theta(br_ok, &[U64, MemToken]);
    let tb_i = ta[0];
    let tb_m = ta[1];
    let ia = b.pn(tb, U64, Op::Add(off_a, tb_i));
    let ib = b.pn(tb, U64, Op::Add(off_b, tb_i));
    let v_a = b.pn(
        tb,
        U8,
        Op::Load {
            mem: tb_m,
            buf,
            idx: ia,
        },
    );
    let v_b = b.pn(
        tb,
        U8,
        Op::Load {
            mem: tb_m,
            buf,
            idx: ib,
        },
    );
    let cmp_eq = b.pn(tb, Bool, Op::Cmp(Eq, v_a, v_b));
    let one = b.ci(tb, U64, 1);
    let inc_i = b.pn(tb, U64, Op::Add(tb_i, one));
    let next_i = b.pn(
        tb,
        U64,
        Op::Select {
            cond: cmp_eq,
            t_val: inc_i,
            f_val: tb_i,
        },
    );
    let lt_lim = b.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
    let cont = b.pn(tb, Bool, Op::BitAnd(cmp_eq, lt_lim));
    b.res(tb, vec![cont, next_i, tb_m]);

    let th = b.w_theta(br_ok, vec![oa[0], oa[1]], tb, &[U64, MemToken]);
    b.res(br_ok, vec![th[0], th[1]]);
    let g = b.w_gamma(
        root,
        guard,
        vec![z, m0],
        vec![br_fail, br_ok],
        &[U64, MemToken],
    );
    b.res(root, vec![g[0]]);
    b.finish()
}

#[test]
fn law1_zopfli_and_variants_splitmix_exec_parity() {
    let mut s1 = 0x5A17_F100_0000_0001u64;
    let mut s2 = 0x5A17_F100_0000_0002u64;
    assert_ne!(s1, s2);

    // 1. Exact zopfli_get_match .rs source
    let zopfli = parse_rust_module(ZOPFLI_SRC)
        .expect("parse zopfli")
        .functions
        .remove(0);
    let (_, z_lf, _) = compile_verify_twobuf(&zopfli);
    for &len in &LENS {
        let a = fill_bytes(&mut s1, len);
        for mismatch_pos in [Some(0usize), len.checked_sub(1), Some(len / 2), None] {
            let mut b = a.clone();
            if let Some(pos) = mismatch_pos
                && pos < len
            {
                b[pos] ^= 0x5A;
            }
            for n in [len, len + 17] {
                let got_eval = eval_fn(&zopfli, &[a.clone(), b.clone()], &[n as i64]);
                let got_exec = exec_fn(&z_lf, "zopfli", vec![a.clone(), b.clone()], vec![n as i64]);
                assert_eq!(
                    got_exec, got_eval,
                    "zopfli len={len} pos={mismatch_pos:?} n={n}"
                );
                if mismatch_pos.is_none() {
                    assert_eq!(got_exec, n as u64, "all-equal zopfli must return n={n}");
                }
            }
        }
    }

    // 2. two_slice_cont (folded Cmp in Theta cont) & while_eq_len
    for (tag, src) in [("cont", TWO_SLICE_CONT_SRC), ("while_eq", WHILE_EQ_SRC)] {
        let f = parse_rust_module(src).expect("parse").functions.remove(0);
        let (_, lf, _) = compile_verify_twobuf(&f);
        for &len in &LENS {
            let a = fill_bytes(&mut s2, len);
            let mut b = a.clone();
            if len > 0 {
                let pos = (splitmix64(&mut s1) as usize) % len;
                b[pos] ^= 0xA5;
            }
            if tag != "while_eq" || len > 0 {
                let e_all = eval_fn(&f, &[a.clone(), a.clone()], &[len as i64 + 9]);
                let x_all = exec_fn(&lf, tag, vec![a.clone(), a.clone()], vec![len as i64 + 9]);
                assert_eq!(x_all, e_all, "{tag} all-eq len={len}");
            }
            let e_mis = eval_fn(&f, &[a.clone(), b.clone()], &[len as i64]);
            let x_mis = exec_fn(&lf, tag, vec![a, b], vec![len as i64]);
            assert_eq!(x_mis, e_mis, "{tag} mismatch len={len}");
        }
    }

    // 3. Permuted slots (slot 0 = acc, slot 1 = i) + I8 elements
    let perm_i8 = build_permuted_sentinel_ir(I8, I8, true, None, None, false);
    let (_, p_lf, _) = compile_verify_twobuf(&perm_i8);
    for &len in &[0usize, 15, 32, 33, 65] {
        let a = fill_bytes(&mut s1, len);
        let mut b = a.clone();
        if len > 5 {
            b[len - 3] ^= 0x80;
        }
        assert_eq!(
            exec_fn(
                &p_lf,
                "perm_i8",
                vec![a.clone(), b.clone()],
                vec![len as i64 + 5]
            ),
            eval_fn(&perm_i8, &[a, b], &[len as i64 + 5])
        );
    }

    // 4. 1-slice two-offset (parsed .rs & bounded IR; fixpoint outside T3 skips Add(off, i) DBM)
    for (tag, f) in [
        (
            "rs_1slice",
            parse_rust_module(ONE_SLICE_OFF_SRC)
                .expect("parse 1slice")
                .functions
                .remove(0),
        ),
        ("ir_1slice", build_bounded_offset_ir()),
    ] {
        let (_, l1, _) = compile_verify_twobuf_opts(&f, false);
        let mut buf = fill_bytes(&mut s2, 160);
        for j in 0..40 {
            buf[20 + j] = buf[90 + j];
        }
        buf[20 + 37] ^= 0x01;
        for (oa, ob, n) in [
            (20i64, 90i64, 40i64),
            (20, 90, 35),
            (150, 155, 20),
            (161, 0, 10),
        ] {
            let e = eval_fn(&f, &[buf.clone()], &[oa, ob, n]);
            let x = exec_fn(&l1, tag, vec![buf.clone()], vec![oa, ob, n]);
            assert_eq!(x, e, "{tag} oa={oa} ob={ob} n={n}");
        }
    }
}

#[test]
fn law2_live_z3_qfbv_n32_unsat_and_1bit_vex_flip_sat() {
    for (tag, func) in [
        (
            "fixed32_sentinel",
            build_permuted_sentinel_ir(U8, U8, true, None, Some(32), false),
        ),
        ("fixed32_while_eq", build_fixed32_while_eq_ir()),
    ] {
        let (opt_func, _, obj) = compile_verify_twobuf(&func);
        let good =
            verify_emitted_kernel_bytes(&opt_func, &obj.witness, &obj.code_bytes, None, 20_000)
                .expect("z3 tv good");
        assert_eq!(
            good.verdict,
            TvVerdict::ProvenEquivalent,
            "{tag} must be UNSAT"
        );

        let mut flipped_sat = false;
        for (pos, &b) in obj.code_bytes.iter().enumerate() {
            if b == 0x74 || b == 0xD7 {
                let mut mutated = obj.code_bytes.clone();
                mutated[pos] ^= 0x01;
                assert_ne!(mutated, obj.code_bytes);
                if let Ok(rep) =
                    verify_emitted_kernel_bytes(&opt_func, &obj.witness, &mutated, None, 20_000)
                    && let TvVerdict::Counterexample(ce) = rep.verdict
                    && !ce.is_empty()
                {
                    flipped_sat = true;
                    break;
                }
            }
        }
        assert!(
            flipped_sat,
            "{tag}: 1-bit VEX flip on vpcmpeqb/vpmovmskb must prove SAT"
        );
    }
}

#[test]
fn law3_negative_knockouts_fail_closed() {
    let no_sentinel = build_permuted_sentinel_ir(U8, U8, false, None, None, false);
    assert!(classify_twobuf_byte_scan(&no_sentinel).is_none());
    let lf_ns = select_function(&no_sentinel, None, None, ArchProfile::X86_64Avx2).expect("scalar");
    assert_ne!(lf_ns.primary_class, SelectedClass::VecU8x32);

    let impure = build_permuted_sentinel_ir(U8, U8, true, None, None, true);
    assert!(classify_twobuf_byte_scan(&impure).is_none());

    let mismatched_ty = build_permuted_sentinel_ir(U8, I8, true, None, None, false);
    assert!(classify_twobuf_byte_scan(&mismatched_ty).is_none());

    let reachable_sent = build_permuted_sentinel_ir(U8, U8, true, Some(5), None, false);
    assert!(classify_twobuf_byte_scan(&reachable_sent).is_none());

    let uncert_off = build_uncertified_offset_ir();
    assert!(classify_twobuf_byte_scan(&uncert_off).is_none());
}
