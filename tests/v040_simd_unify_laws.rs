//! Wave `v0.4.0` Lane 3 SIMD unification laws (EXT-2 + EXT-3):
//! - Law 1: 2-in `u64`/`u32`/`u16`/`u8` XOR/add maps across `{0,1,7,8,15,16,31,32,33,63,64,65}`.
//! - Law 2: Constant fills `dst[i] = val` (const & runtime param) across widths & lengths.
//! - Law 3: Constant trip counts `0..64` / `0..256` across `u64`/`u32`/`u16`/`u8`.
//! - Law 4: Zero-extending `u32 * u64` dot-product + `U8->U32` + `U8->U64` + `U16->U64` widening
//!   in both Reduction & Map modes with live `ET_EXEC == eval_with_host` silicon parity.
//! - Law 5: Pure `Theta` sandwiched between pre-loop & post-loop `HostEffect`s + negative
//!   knockout for `HostEffect` inside `Theta` body.
//! - Law 6: Guarded bailout (`pred == false` preserves `dst` via `0xBA11` vs `pred == true` AVX2).
//! - Law 7: `MutNoAlias` alias-group gating + stride-2 nibble unpack followed by cold `Theta`.
//! - Law 8: Symbolic `lo..hi` underflow skip & root `Op::Shr`.
//! - Law 9: Post-loop `Op::Store` mutates `dst[0]` with exact live parity.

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
use zero::asm::target::TargetCpu;
use zero::asm::{
    ExecHostStub, ExecSpec, LoweredFunction, SelectedClass, compile_function_x86_64,
    compile_x86_64_exec, compile_x86_64_exec_with_hosts, select_function,
};
use zero::cli::closed_loop::compile_module_scc_closed_loop;
use zero::fe::{normalize_counted_loops, parse_rust_fn_permissive};
use zero::ir::BufAccess::{MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{Ne, Ult};
use zero::ir::ElemTy::{Bool, I8, I16, I32, I64, MemToken, Ptr, U8, U16, U32, U64};
use zero::ir::LoopSelectorId::{MonoidAvx2, ThetaSimdLoop, VecAlgebraAvx2};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, ElemTy, Function, HostOracle, LoopSelectorId, NodeId, Op,
    RegionId, RegionKind, RvsdgModule, ValueDomain, ZeroStubOracle,
};
use zero::opt::{GUARDED_BAILOUT_HOST_TAG, prove_and_optimize};
use zero::tcb::check_lowering;

const TEST_LENS: [usize; 12] = [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65];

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

    fn ld(&self, r: RegionId, ty: ElemTy, mem: NodeId, buf: u8, idx: NodeId) -> NodeId {
        self.pn(r, ty, Op::Load { mem, buf, idx })
    }

    fn st(&self, r: RegionId, mem: NodeId, buf: u8, idx: NodeId, val: NodeId) -> NodeId {
        self.pn(r, MemToken, Op::Store { mem, buf, idx, val })
    }

    fn cast(&self, r: RegionId, val: NodeId, to: ElemTy, signed: bool) -> NodeId {
        self.pn(r, to, Op::Cast { val, to, signed })
    }

    fn host(&self, r: RegionId, ty: ElemTy, mem: NodeId, op_tag: u16, args: Vec<NodeId>) -> NodeId {
        self.pn(r, ty, Op::HostEffect { mem, op_tag, args })
    }

    fn step(&self, tb: RegionId, idx: NodeId, lim: NodeId) -> (NodeId, NodeId) {
        let next_i = self.pn(tb, U64, Op::Add(idx, self.ci(tb, U64, 1)));
        let cont = self.pn(tb, Bool, Op::Cmp(Ult, next_i, lim));
        (next_i, cont)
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
            alias_group: u16::from(id),
        });
        let _ = f.add_param(name, Ptr, ValueDomain::top());
        f.params.last_mut().expect("param").buf = Some(id);
        id
    }

    fn ro(&self, name: &str, ty: ElemTy) -> u8 {
        self.buf(name, ReadOnly, ty, None)
    }

    fn rw(&self, name: &str, ty: ElemTy) -> u8 {
        self.buf(name, MutNoAlias, ty, None)
    }

    fn min_lens(&self, reg: RegionId, bufs: &[u8]) -> NodeId {
        let mut cur = self.pn(reg, U64, Op::SliceLen(bufs[0]));
        for &buf in &bufs[1..] {
            let len_b = self.pn(reg, U64, Op::SliceLen(buf));
            cur = self.pn(reg, U64, Op::Min(cur, len_b));
        }
        cur
    }

    fn guarded_theta<F>(
        &self,
        root: RegionId,
        mem0: NodeId,
        lim: NodeId,
        is_static: bool,
        body: F,
    ) -> NodeId
    where
        F: FnOnce(&Self, RegionId, NodeId, NodeId) -> NodeId,
    {
        let c0 = self.ci(root, U64, 0);
        if is_static {
            let (tb, ta) = self.theta(root, &[U64, MemToken]);
            let m1 = body(self, tb, ta[0], ta[1]);
            let (ni, ct) = self.step(tb, ta[0], lim);
            self.res(tb, vec![ct, ni, m1]);
            self.w_theta(root, vec![c0, mem0], tb, &[U64, MemToken])[1]
        } else {
            let pred = self.pn(root, Bool, Op::Cmp(Ult, c0, lim));
            let (br0, ba0) = self.br(root, 0, &[MemToken, U64]);
            self.res(br0, vec![ba0[0]]);
            let (br1, ba1) = self.br(root, 1, &[MemToken, U64]);
            let (tb, ta) = self.theta(br1, &[U64, MemToken]);
            let m1 = body(self, tb, ta[0], ta[1]);
            let (ni, ct) = self.step(tb, ta[0], ba1[1]);
            self.res(tb, vec![ct, ni, m1]);
            let th_out = self.w_theta(
                br1,
                vec![self.ci(br1, U64, 0), ba1[0]],
                tb,
                &[U64, MemToken],
            );
            self.res(br1, vec![th_out[1]]);
            self.w_gamma(root, pred, vec![mem0, lim], vec![br0, br1], &[MemToken])[0]
        }
    }
}

fn check_vec_tcb(f: &Function, use_opt: bool) -> LoweredFunction {
    let (of, witness, reg_map) = if use_opt {
        let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
        (
            opt.optimized.func,
            Some(opt.post_fixpoint.witness),
            Some(opt.reg_map),
        )
    } else {
        (f.clone(), None, None)
    };
    let lf = select_function(
        &of,
        witness.as_ref(),
        reg_map.as_ref(),
        ArchProfile::X86_64Avx2,
    )
    .expect("select_function");
    let expect_straight_line = f.name == "u8_fill_64";
    assert!(
        if expect_straight_line {
            lf.primary_class == SelectedClass::VecU8x32 && !lf.has_theta
        } else {
            lf.primary_class.is_vec() && lf.has_theta
        },
        "expected {} lowering for {}, got {:?} has_theta={}",
        if expect_straight_line {
            "straight-line VecU8x32"
        } else {
            "vector theta"
        },
        f.name,
        lf.primary_class,
        lf.has_theta
    );
    let obj = compile_function_x86_64(
        &of,
        witness.as_ref(),
        reg_map.as_ref(),
        ArchProfile::X86_64Avx2,
    )
    .expect("compile_function_x86_64");
    check_lowering(&RvsdgModule::single(of), &obj.witness)
        .unwrap_or_else(|e| panic!("tcb::check_lowering failed for {}: {e:?}", f.name));
    lf
}

fn compile_and_check_simd(f: &Function, allowed_selectors: &[LoopSelectorId]) -> LoweredFunction {
    let lf = check_vec_tcb(f, true);
    if !allowed_selectors.is_empty() {
        let rep =
            compile_module_scc_closed_loop(&RvsdgModule::single(f.clone()), None, TargetCpu::Zen2)
                .expect("closed_loop");
        assert!(rep.receipts[0].tcb_ok, "closed-loop receipt not tcb_ok");
        assert!(
            allowed_selectors.iter().any(|sel| rep
                .selector_win_counts
                .get(sel)
                .copied()
                .unwrap_or(0)
                >= 1),
            "expected selector in {allowed_selectors:?} for {}, got {:?}",
            f.name,
            rep.selector_win_counts
        );
    }
    lf
}

fn fill_bytes_prng(seed: u64, count: usize, elem_bytes: usize) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(count * elem_bytes);
    for _ in 0..count {
        out.extend_from_slice(&splitmix64(&mut s).to_le_bytes()[..elem_bytes]);
    }
    out
}

fn bytes_to_host_i64(bytes: &[u8], ty: ElemTy) -> Vec<i64> {
    let eb = usize::from(ty.bytes());
    bytes
        .chunks_exact(eb)
        .map(|ch| {
            let mut raw = [0u8; 8];
            raw[..eb].copy_from_slice(ch);
            ty.cast_i64(u64::from_le_bytes(raw) as i64)
        })
        .collect()
}

fn host_i64_to_bytes(vals: &[i64], ty: ElemTy) -> Vec<u8> {
    let eb = usize::from(ty.bytes());
    let mut out = Vec::with_capacity(vals.len() * eb);
    for &v in vals {
        out.extend_from_slice(&(v as u64).to_le_bytes()[..eb]);
    }
    out
}

fn eval_host_bufs(
    f: &Function,
    buf_bytes: &[Vec<u8>],
    buf_tys: &[ElemTy],
    scalars: &[i64],
    oracle: &mut dyn HostOracle,
) -> (Vec<i64>, Vec<Vec<i64>>) {
    let mut host_bufs: Vec<Vec<i64>> = buf_bytes
        .iter()
        .zip(buf_tys.iter())
        .map(|(b, &t)| bytes_to_host_i64(b, t))
        .collect();
    let ret = f
        .eval_with_host(scalars, &mut host_bufs, oracle)
        .expect("eval_with_host");
    (ret, host_bufs)
}

fn assert_map_parity(
    f: &Function,
    lf: &LoweredFunction,
    tag: &str,
    buf_bytes: Vec<Vec<u8>>,
    buf_tys: &[ElemTy],
    scalars: &[i64],
    out_idx: usize,
) -> Vec<u8> {
    let (ret, host_bufs) = eval_host_bufs(f, &buf_bytes, buf_tys, scalars, &mut ZeroStubOracle);
    assert!(ret.is_empty(), "{tag}: expected void map");
    let expected = host_i64_to_bytes(&host_bufs[out_idx], buf_tys[out_idx]);
    if buf_bytes.iter().any(Vec::is_empty) {
        return expected;
    }
    let exe = compile_x86_64_exec(
        lf,
        &ExecSpec {
            buf_inputs: buf_bytes,
            scalar_args: scalars.to_vec(),
            primary_out_buf: Some(out_idx as u8),
            ..ExecSpec::default()
        },
    )
    .expect("compile_x86_64_exec");
    let got = run_live_elf_exec(tag, &exe.elf_bytes);
    assert_eq!(got, expected, "{tag}: ET_EXEC != eval_with_host");
    got
}

fn assert_reduce_parity(
    f: &Function,
    lf: &LoweredFunction,
    tag: &str,
    buf_bytes: Vec<Vec<u8>>,
    buf_tys: &[ElemTy],
    scalars: &[i64],
    ret_ty: ElemTy,
) -> u64 {
    let (ret, _) = eval_host_bufs(f, &buf_bytes, buf_tys, scalars, &mut ZeroStubOracle);
    assert_eq!(ret.len(), 1);
    let mask = if ret_ty.bytes() == 4 {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    };
    let expected = (ret_ty.cast_i64(ret[0]) as u64) & mask;
    if buf_bytes.iter().any(Vec::is_empty) {
        return expected;
    }
    let exe = compile_x86_64_exec(
        lf,
        &ExecSpec {
            buf_inputs: buf_bytes,
            scalar_args: scalars.to_vec(),
            ..ExecSpec::default()
        },
    )
    .expect("compile_x86_64_exec");
    let raw = read_u64(&run_live_elf_exec(tag, &exe.elf_bytes));
    let got = if ret_ty.bytes() == 4 {
        u64::from(raw as u32)
    } else {
        raw
    };
    assert_eq!(got, expected, "{tag}: ET_EXEC != eval_with_host");
    got
}

fn check_map_cf(
    f: &Function,
    lf: &LoweredFunction,
    tag: &str,
    mut bufs: Vec<Vec<u8>>,
    tys: &[ElemTy],
    z_idx: usize,
) {
    let out = assert_map_parity(f, lf, tag, bufs.clone(), tys, &[], 0);
    if !bufs[0].is_empty() {
        bufs[z_idx].fill(0);
        let out_z = assert_map_parity(f, lf, &format!("{tag}_z"), bufs, tys, &[], 0);
        assert_ne!(out, out_z, "counterfactual failed for {tag}");
    }
}

fn check_reduce_cf(
    f: &Function,
    lf: &LoweredFunction,
    tag: &str,
    mut bufs: Vec<Vec<u8>>,
    tys: &[ElemTy],
    ret_ty: ElemTy,
    z_idx: usize,
) {
    let s1 = assert_reduce_parity(f, lf, tag, bufs.clone(), tys, &[], ret_ty);
    if !bufs[0].is_empty() {
        bufs[z_idx].fill(0);
        let s0 = assert_reduce_parity(f, lf, &format!("{tag}_z"), bufs, tys, &[], ret_ty);
        assert_ne!(s1, s0, "counterfactual failed for {tag}");
    }
}

fn run_host_exec(
    lf: &LoweredFunction,
    tag: &str,
    bufs: Vec<Vec<u8>>,
    scalars: &[i64],
    out_buf: Option<u8>,
    stubs: &[ExecHostStub],
) -> Vec<u8> {
    let spec = ExecSpec {
        buf_inputs: bufs,
        scalar_args: scalars.to_vec(),
        primary_out_buf: out_buf,
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec_with_hosts(lf, &spec, stubs).expect("exec_with_hosts");
    run_live_elf_exec(tag, &exe.elf_bytes)
}

fn build_2in_map_ir(name: &str, ty: ElemTy, use_add: bool, static_len: Option<usize>) -> Function {
    let (b, root) = B::new(name);
    let dst = b.buf("dst", MutNoAlias, ty, static_len);
    let ba = b.buf("a", ReadOnly, ty, static_len);
    let bb = b.buf("b", ReadOnly, ty, static_len);
    let mem0 = b.pn(root, MemToken, Op::MemInit);
    let lim = match static_len {
        Some(n) => b.ci(root, U64, n as i64),
        None => b.min_lens(root, &[dst, ba, bb]),
    };
    b.guarded_theta(root, mem0, lim, static_len.is_some(), |b, tb, i, mem| {
        let (va, vb) = (b.ld(tb, ty, mem, ba, i), b.ld(tb, ty, mem, bb, i));
        let comb = b.pn(
            tb,
            ty,
            if use_add {
                Op::Add(va, vb)
            } else {
                Op::BitXor(va, vb)
            },
        );
        b.st(tb, mem, dst, i, comb)
    });
    b.res(root, vec![]);
    b.finish()
}

fn build_const_fill_ir(
    name: &str,
    ty: ElemTy,
    const_val: Option<i64>,
    static_len: Option<usize>,
) -> Function {
    let (b, root) = B::new(name);
    let dst = b.buf("dst", MutNoAlias, ty, static_len);
    let val_param = const_val.is_none().then(|| b.param("val", ty));
    let mem0 = b.pn(root, MemToken, Op::MemInit);
    let lim = match static_len {
        Some(n) => b.ci(root, U64, n as i64),
        None => b.pn(root, U64, Op::SliceLen(dst)),
    };
    let fill_val = const_val
        .map(|c| b.ci(root, ty, c))
        .unwrap_or_else(|| val_param.expect("val"));
    b.guarded_theta(root, mem0, lim, static_len.is_some(), |b, tb, i, mem| {
        b.st(tb, mem, dst, i, fill_val)
    });
    b.res(root, vec![]);
    b.finish()
}

fn build_widened_map_ir(
    name: &str,
    src_ty: ElemTy,
    dst_ty: ElemTy,
    salt: i64,
    signed: bool,
) -> Function {
    let (b, root) = B::new(name);
    let dst = b.rw("dst", dst_ty);
    let src = b.ro("src", src_ty);
    let mem0 = b.pn(root, MemToken, Op::MemInit);
    let lim = b.min_lens(root, &[dst, src]);
    b.guarded_theta(root, mem0, lim, false, |b, tb, i, mem| {
        let wide = b.cast(tb, b.ld(tb, src_ty, mem, src, i), dst_ty, signed);
        let val = b.pn(tb, dst_ty, Op::BitXor(wide, b.ci(tb, dst_ty, salt)));
        b.st(tb, mem, dst, i, val)
    });
    b.res(root, vec![]);
    b.finish()
}

fn build_widened_reduce_ir(
    name: &str,
    a_ty: ElemTy,
    b_ty: Option<ElemTy>,
    acc_ty: ElemTy,
    signed: bool,
) -> Function {
    let (b, root) = B::new(name);
    let ba = b.ro("a", a_ty);
    let bb = b_ty.map(|bt| b.ro("b", bt));
    b.0.borrow_mut().return_tys = vec![acc_ty];
    let mem0 = b.pn(root, MemToken, Op::MemInit);
    let lim = match bb {
        Some(bid) => b.min_lens(root, &[ba, bid]),
        None => b.pn(root, U64, Op::SliceLen(ba)),
    };
    let pred = b.pn(root, Bool, Op::Cmp(Ult, b.ci(root, U64, 0), lim));
    let (br0, ba0) = b.br(root, 0, &[MemToken, U64]);
    b.res(br0, vec![b.ci(br0, acc_ty, 0), ba0[0]]);
    let (br1, ba1) = b.br(root, 1, &[MemToken, U64]);
    let (tb, ta) = b.theta(br1, &[U64, acc_ty, MemToken]);
    let ra = b.ld(tb, a_ty, ta[2], ba, ta[0]);
    let wa = if a_ty != acc_ty {
        b.cast(tb, ra, acc_ty, signed)
    } else {
        ra
    };
    let term = if let (Some(bid), Some(bt)) = (bb, b_ty) {
        let rb = b.ld(tb, bt, ta[2], bid, ta[0]);
        let wb = if bt != acc_ty {
            b.cast(tb, rb, acc_ty, signed)
        } else {
            rb
        };
        b.pn(tb, acc_ty, Op::Mul(wa, wb))
    } else {
        wa
    };
    let next_acc = b.pn(tb, acc_ty, Op::Add(ta[1], term));
    let (ni, ct) = b.step(tb, ta[0], ba1[1]);
    b.res(tb, vec![ct, ni, next_acc, ta[2]]);
    let th = b.w_theta(
        br1,
        vec![b.ci(br1, U64, 0), b.ci(br1, acc_ty, 0), ba1[0]],
        tb,
        &[U64, acc_ty, MemToken],
    );
    b.res(br1, vec![th[1], th[2]]);
    let g = b.w_gamma(
        root,
        pred,
        vec![mem0, lim],
        vec![br0, br1],
        &[acc_ty, MemToken],
    );
    b.res(root, vec![g[0]]);
    b.finish()
}

#[test]
fn law1_2in_xor_and_add_maps_all_widths_and_lengths() {
    for (label, ty, use_add) in [
        ("u64_xor", U64, false),
        ("u32_add", U32, true),
        ("u16_xor", U16, false),
        ("i16_add", I16, true),
        ("u8_xor", U8, false),
        ("u8_add", U8, true),
    ] {
        let f = build_2in_map_ir(label, ty, use_add, None);
        let lf = compile_and_check_simd(&f, &[ThetaSimdLoop]);
        let eb = usize::from(ty.bytes());
        for &n in &TEST_LENS {
            let a = fill_bytes_prng(0x1010_0001 ^ (n as u64), n, eb);
            let b = fill_bytes_prng(0x2020_0002 ^ (n as u64), n, eb);
            check_map_cf(
                &f,
                &lf,
                &format!("law1_{label}_{n}"),
                vec![vec![0xAAu8; n * eb], a, b],
                &[ty, ty, ty],
                2,
            );
        }
    }
    let src = r#"
pub fn vec_add_u32(dst: &mut [u32], a: &[u32], b: &[u32]) {
    let n = core::cmp::min(dst.len(), core::cmp::min(a.len(), b.len()));
    for i in 0..n { dst[i] = a[i].wrapping_add(b[i]); }
}
"#;
    let mut kf = parse_rust_fn_permissive(src).expect("parse vec_add_u32");
    normalize_counted_loops(&mut kf);
    let lf_kf = compile_and_check_simd(&kf, &[ThetaSimdLoop]);
    let (a, b) = (fill_bytes_prng(0x777, 33, 4), fill_bytes_prng(0x888, 33, 4));
    check_map_cf(
        &kf,
        &lf_kf,
        "law1_fe_u32_add_33",
        vec![vec![0u8; 132], a, b],
        &[U32, U32, U32],
        2,
    );
}

#[test]
fn law2_constant_fills_across_widths_and_lengths() {
    for (label, ty, cval) in [
        ("u8_fill_c", U8, Some(0x5A)),
        ("u8_fill_p", U8, None),
        ("u16_fill_c", U16, Some(0x1357)),
        ("u16_fill_p", U16, None),
        ("u32_fill_c", U32, Some(0xDEAD_BEEF_u32 as i64)),
        ("u32_fill_p", U32, None),
        ("u64_fill_c", U64, Some(0x0123_4567_89AB_CDEF_u64 as i64)),
        ("u64_fill_p", U64, None),
    ] {
        let f = build_const_fill_ir(label, ty, cval, None);
        let lf = compile_and_check_simd(&f, &[ThetaSimdLoop]);
        let eb = usize::from(ty.bytes());
        let sc_a: Vec<i64> = if cval.is_none() { vec![0x42] } else { vec![] };
        let sc_b: Vec<i64> = if cval.is_none() { vec![0x19] } else { vec![] };
        for &n in &TEST_LENS {
            let out_a = assert_map_parity(
                &f,
                &lf,
                &format!("law2_{label}_{n}"),
                vec![vec![0xFFu8; n * eb]],
                &[ty],
                &sc_a,
                0,
            );
            if n > 0 {
                if cval.is_none() {
                    let out_b = assert_map_parity(
                        &f,
                        &lf,
                        &format!("law2_{label}_cf_{n}"),
                        vec![vec![0xFFu8; n * eb]],
                        &[ty],
                        &sc_b,
                        0,
                    );
                    assert_ne!(
                        out_a, out_b,
                        "counterfactual param failed for {label} n={n}"
                    );
                } else {
                    assert_ne!(out_a, vec![0xFFu8; n * eb]);
                }
            }
        }
    }
}

#[test]
fn law3_constant_trip_counts_64_and_256() {
    for (label, ty, trip) in [
        ("u64_fill_64", U64, 64usize),
        ("u32_fill_64", U32, 64),
        ("u16_fill_64", U16, 64),
        ("u8_fill_64", U8, 64),
        ("u8_fill_256", U8, 256),
        ("u8_xor_64", U8, 64),
        ("u32_add_64", U32, 64),
    ] {
        let is_2in = label.contains("xor") || label.contains("add");
        let f = if is_2in {
            build_2in_map_ir(label, ty, label.contains("add"), Some(trip))
        } else {
            build_const_fill_ir(label, ty, Some(0x37), Some(trip))
        };
        let lf = compile_and_check_simd(&f, &[ThetaSimdLoop]);
        let eb = usize::from(ty.bytes());
        if is_2in {
            let (a, b) = (
                fill_bytes_prng(0x3030, trip, eb),
                fill_bytes_prng(0x4040, trip, eb),
            );
            check_map_cf(
                &f,
                &lf,
                label,
                vec![vec![0u8; trip * eb], a, b],
                &[ty, ty, ty],
                2,
            );
        } else {
            let out =
                assert_map_parity(&f, &lf, label, vec![vec![0xAAu8; trip * eb]], &[ty], &[], 0);
            assert_ne!(out, vec![0xAAu8; trip * eb]);
        }
    }
}

#[test]
fn law4_widening_u32_u64_dot_and_u8_u16_to_u32_u64_live_parity() {
    let dot_f = build_widened_reduce_ir("u32_u64_dot", U32, Some(U64), U64, false);
    let dot_lf = compile_and_check_simd(&dot_f, &[ThetaSimdLoop, VecAlgebraAvx2]);
    for &n in &TEST_LENS {
        let (a, b) = (
            fill_bytes_prng(0x5050 ^ (n as u64), n, 4),
            fill_bytes_prng(0x6060 ^ (n as u64), n, 8),
        );
        check_reduce_cf(
            &dot_f,
            &dot_lf,
            &format!("law4_dot_{n}"),
            vec![a, b],
            &[U32, U64],
            U64,
            1,
        );
    }
    for (label, src_ty, acc_ty, signed) in [
        ("u8_to_u32_sum", U8, U32, false),
        ("u8_to_i32_sum", U8, I32, true),
        ("u8_to_u64_sum", U8, U64, false),
        ("u8_to_i64_sum", U8, I64, true),
        ("u16_to_u64_sum", U16, U64, false),
        ("u16_to_i64_sum", U16, I64, true),
    ] {
        let f = build_widened_reduce_ir(label, src_ty, None, acc_ty, signed);
        let lf = compile_and_check_simd(&f, &[ThetaSimdLoop, MonoidAvx2, VecAlgebraAvx2]);
        let seb = usize::from(src_ty.bytes());
        for &n in &TEST_LENS {
            let a = fill_bytes_prng(0x7070 ^ (n as u64), n, seb);
            check_reduce_cf(
                &f,
                &lf,
                &format!("law4_{label}_{n}"),
                vec![a],
                &[src_ty],
                acc_ty,
                0,
            );
        }
    }
    for (label, src_ty, dst_ty, salt, signed) in [
        ("u8_to_u32_map", U8, U32, 0x1234_5600, false),
        ("u8_to_u64_map", U8, U64, 0x1122_3344_5566_7700, false),
        ("u16_to_u64_map", U16, U64, 0x00AA_BBCC_DDEE_0000, false),
    ] {
        let f = build_widened_map_ir(label, src_ty, dst_ty, salt, signed);
        let lf = compile_and_check_simd(&f, &[ThetaSimdLoop]);
        let (seb, deb) = (usize::from(src_ty.bytes()), usize::from(dst_ty.bytes()));
        for &n in &TEST_LENS {
            let src = fill_bytes_prng(0x8080 ^ (n as u64), n, seb);
            check_map_cf(
                &f,
                &lf,
                &format!("law4_{label}_{n}"),
                vec![vec![0u8; n * deb], src],
                &[dst_ty, src_ty],
                1,
            );
        }
    }
}

struct SandwichOracle {
    pre_val: i64,
    post_add: i64,
}
impl HostOracle for SandwichOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _: &mut [Vec<u8>]) -> i64 {
        match op_tag {
            0x5011 => self.pre_val,
            0x5012 => args
                .first()
                .copied()
                .unwrap_or(0)
                .wrapping_add(self.post_add),
            _ => 0,
        }
    }
}

fn sandwich_stubs(pre_val: u8, post_add: u8) -> Vec<ExecHostStub> {
    vec![
        ExecHostStub {
            op_tag: 0x5011,
            code: vec![0xB8, pre_val, 0, 0, 0, 0xC3],
        },
        ExecHostStub {
            op_tag: 0x5012,
            code: vec![0x48, 0x89, 0xF8, 0x48, 0x83, 0xC0, post_add, 0xC3],
        },
        ExecHostStub {
            op_tag: 0x5014,
            code: vec![0x48, 0x31, 0xC0, 0xC3],
        },
    ]
}

fn build_sandwiched_u64_sum(host_inside_theta: bool) -> Function {
    let (b, root) = B::new(if host_inside_theta {
        "host_inside_theta_knockout"
    } else {
        "sandwiched_u64_sum"
    });
    let buf = b.ro("arr", U64);
    b.0.borrow_mut().return_tys = vec![U64];
    let mem0 = b.pn(root, MemToken, Op::MemInit);
    let pre_host = b.host(root, U64, mem0, 0x5011, vec![]);
    let lim = b.pn(root, U64, Op::SliceLen(buf));
    let pred = b.pn(root, Bool, Op::Cmp(Ult, b.ci(root, U64, 0), lim));
    let (br0, ba0) = b.br(root, 0, &[MemToken, U64]);
    b.res(br0, vec![b.ci(br0, U64, 0), ba0[0]]);
    let (br1, ba1) = b.br(root, 1, &[MemToken, U64]);
    let (tb, ta) = b.theta(br1, &[U64, U64, MemToken]);
    let tb_mem = if host_inside_theta {
        b.host(tb, MemToken, ta[2], 0x5014, vec![])
    } else {
        ta[2]
    };
    let xored = b.pn(
        tb,
        U64,
        Op::BitXor(b.ld(tb, U64, tb_mem, buf, ta[0]), pre_host),
    );
    let next_acc = b.pn(tb, U64, Op::Add(ta[1], xored));
    let (ni, ct) = b.step(tb, ta[0], ba1[1]);
    b.res(tb, vec![ct, ni, next_acc, tb_mem]);
    let th = b.w_theta(
        br1,
        vec![b.ci(br1, U64, 0), b.ci(br1, U64, 0), ba1[0]],
        tb,
        &[U64, U64, MemToken],
    );
    b.res(br1, vec![th[1], th[2]]);
    let g = b.w_gamma(
        root,
        pred,
        vec![mem0, lim],
        vec![br0, br1],
        &[U64, MemToken],
    );
    let post_host = b.host(root, U64, g[1], 0x5012, vec![g[0]]);
    b.res(root, vec![post_host]);
    b.finish()
}

fn build_sandwiched_u8_map() -> Function {
    let (b, root) = B::new("sandwiched_u8_map");
    let dst = b.rw("dst", U8);
    let src = b.ro("src", U8);
    let mem0 = b.pn(root, MemToken, Op::MemInit);
    let pre_val = b.host(root, U8, mem0, 0x5011, vec![]);
    let lim = b.min_lens(root, &[dst, src]);
    let out_mem = b.guarded_theta(root, mem0, lim, false, |b, tb, i, mem| {
        let xored = b.pn(tb, U8, Op::BitXor(b.ld(tb, U8, mem, src, i), pre_val));
        b.st(tb, mem, dst, i, xored)
    });
    let _post = b.host(root, MemToken, out_mem, 0x5014, vec![]);
    b.res(root, vec![]);
    b.finish()
}

#[test]
fn law5_pure_theta_sandwiched_between_pre_and_post_host_effects() {
    let f_sum = build_sandwiched_u64_sum(false);
    let lf_sum = check_vec_tcb(&f_sum, false);
    for &n in &TEST_LENS {
        let buf = fill_bytes_prng(0x9090 ^ (n as u64), n, 8);
        let mut oracle = SandwichOracle {
            pre_val: 17,
            post_add: 5,
        };
        let (eval, _) = eval_host_bufs(&f_sum, &[buf.clone()], &[U64], &[], &mut oracle);
        if n == 0 {
            assert_eq!(eval[0], 5);
            continue;
        }
        let got = read_u64(&run_host_exec(
            &lf_sum,
            &format!("law5_sum_{n}"),
            vec![buf.clone()],
            &[],
            None,
            &sandwich_stubs(17, 5),
        ));
        assert_eq!(got, eval[0] as u64, "law5_sum_{n}");
        let got_cf = read_u64(&run_host_exec(
            &lf_sum,
            &format!("law5_sum_cf_{n}"),
            vec![buf],
            &[],
            None,
            &sandwich_stubs(29, 11),
        ));
        assert_ne!(got, got_cf, "counterfactual host stub failed for n={n}");
    }
    let f_bad = build_sandwiched_u64_sum(true);
    let lf_bad = select_function(&f_bad, None, None, ArchProfile::X86_64Avx2).expect("select bad");
    assert!(
        !lf_bad.primary_class.is_vec(),
        "host inside theta must not vectorize"
    );

    let f_u8 = build_sandwiched_u8_map();
    let lf_u8 = check_vec_tcb(&f_u8, false);
    for &n in &TEST_LENS {
        let (src, dst) = (fill_bytes_prng(0xA0A0 ^ (n as u64), n, 1), vec![0xFFu8; n]);
        let mut oracle = SandwichOracle {
            pre_val: 0x3C,
            post_add: 0,
        };
        let (_, hbufs) = eval_host_bufs(
            &f_u8,
            &[dst.clone(), src.clone()],
            &[U8, U8],
            &[],
            &mut oracle,
        );
        let expected = host_i64_to_bytes(&hbufs[0], U8);
        if n == 0 {
            assert!(expected.is_empty());
            continue;
        }
        let got = run_host_exec(
            &lf_u8,
            &format!("law5_u8_{n}"),
            vec![dst.clone(), src.clone()],
            &[],
            Some(0),
            &sandwich_stubs(0x3C, 0),
        );
        assert_eq!(got, expected, "law5_u8_{n}");
        let got_cf = run_host_exec(
            &lf_u8,
            &format!("law5_u8_cf_{n}"),
            vec![dst, src],
            &[],
            Some(0),
            &sandwich_stubs(0x71, 0),
        );
        assert_ne!(got, got_cf);
    }
}

#[test]
fn law6_guarded_bailout_pred_false_preserves_dst_vs_true_avx2() {
    let (b, root) = B::new("law6_bail");
    let flag = b.param("flag", U64);
    let (dst, src) = (b.rw("dst", U8), b.ro("src", U8));
    let (mem0, lim, z0) = (
        b.pn(root, MemToken, Op::MemInit),
        b.min_lens(root, &[dst, src]),
        b.ci(root, U64, 0),
    );
    let pred = b.pn(root, Bool, Op::Cmp(Ne, flag, z0));
    let (br0, ba0) = b.br(root, 0, &[MemToken, U64]);
    let bail = b.host(br0, MemToken, ba0[0], GUARDED_BAILOUT_HOST_TAG, vec![]);
    b.res(br0, vec![bail]);
    let (br1, ba1) = b.br(root, 1, &[MemToken, U64]);
    let (tb, ta) = b.theta(br1, &[U64, MemToken]);
    let m1 = b.st(tb, ta[1], dst, ta[0], b.ld(tb, U8, ta[1], src, ta[0]));
    let (ni, ct) = b.step(tb, ta[0], ba1[1]);
    b.res(tb, vec![ct, ni, m1]);
    let th = b.w_theta(br1, vec![z0, ba1[0]], tb, &[U64, MemToken]);
    b.res(br1, vec![th[1]]);
    let _g = b.w_gamma(root, pred, vec![mem0, lim], vec![br0, br1], &[MemToken]);
    b.res(root, vec![]);
    let f = b.finish();
    let lf = check_vec_tcb(&f, false);
    let stubs = [ExecHostStub {
        op_tag: GUARDED_BAILOUT_HOST_TAG,
        code: vec![0x48, 0x31, 0xC0, 0xC3],
    }];
    for &(fl, n) in &[(0i64, 33usize), (1, 1), (1, 33), (1, 65)] {
        let (d0, s0) = (
            fill_bytes_prng(0x6100 ^ (n as u64), n, 1),
            fill_bytes_prng(0x6200 ^ (n as u64), n, 1),
        );
        let (_, hb) = eval_host_bufs(
            &f,
            &[d0.clone(), s0.clone()],
            &[U8, U8],
            &[fl],
            &mut ZeroStubOracle,
        );
        let exp = host_i64_to_bytes(&hb[0], U8);
        if fl == 0 {
            assert_eq!(exp, d0);
        }
        assert_eq!(
            run_host_exec(
                &lf,
                &format!("law6_{fl}_{n}"),
                vec![d0, s0],
                &[fl],
                Some(0),
                &stubs
            ),
            exp
        );
    }
}

#[test]
fn law7_mut_no_alias_gating_and_stride2_unpack() {
    let mut f_same = build_2in_map_ir("law7_same", U64, false, None);
    f_same.bufs[1].access = MutNoAlias;
    f_same.bufs[1].alias_group = 0;
    let lf_same = select_function(&f_same, None, None, ArchProfile::X86_64Avx2).expect("same");
    assert!(
        !lf_same.primary_class.is_vec(),
        "same alias_group must block SIMD"
    );
    let mut f_dist = build_2in_map_ir("law7_dist", U64, false, None);
    f_dist.bufs[1].access = MutNoAlias;
    f_dist.bufs[1].alias_group = 1;
    let lf_dist = compile_and_check_simd(&f_dist, &[]);
    let (d, s, bb) = (
        fill_bytes_prng(0x7001, 17, 8),
        fill_bytes_prng(0x7002, 17, 8),
        fill_bytes_prng(0x7003, 17, 8),
    );
    assert_map_parity(
        &f_dist,
        &lf_dist,
        "law7_dist",
        vec![d, s, bb],
        &[U64, U64, U64],
        &[],
        0,
    );

    let (b, root) = B::new("law7_stride2");
    let (src, dst) = (b.ro("src", U8), b.rw("dst", I8));
    let (m0, n_src, z0) = (
        b.pn(root, MemToken, Op::MemInit),
        b.pn(root, U64, Op::SliceLen(src)),
        b.ci(root, U64, 0),
    );
    let (tb, ta) = b.theta(root, &[U64, MemToken]);
    let bv = b.ld(tb, U8, ta[1], src, ta[0]);
    let (c15, c4, c1) = (b.ci(tb, U8, 15), b.ci(tb, U8, 4), b.ci(tb, I64, 1));
    let i2 = b.pn(tb, I64, Op::Shl(b.cast(tb, ta[0], I64, true), c1));
    let lo = b.cast(tb, b.pn(tb, U8, Op::BitAnd(bv, c15)), I8, true);
    let hi = b.cast(tb, b.pn(tb, U8, Op::Ushr(bv, c4)), I8, true);
    let m1 = b.st(tb, ta[1], dst, b.cast(tb, i2, U64, false), lo);
    let i2p1 = b.pn(tb, I64, Op::Add(i2, c1));
    let m2 = b.st(tb, m1, dst, b.cast(tb, i2p1, U64, false), hi);
    let (ni, ct) = b.step(tb, ta[0], n_src);
    b.res(tb, vec![ct, ni, m2]);
    let th1 = b.w_theta(root, vec![z0, m0], tb, &[U64, MemToken]);
    let lim2 = b.pn(
        root,
        U64,
        Op::Sub(b.pn(root, U64, Op::SliceLen(dst)), b.ci(root, U64, 1)),
    );
    let (tb2, ta2) = b.theta(root, &[U64, MemToken]);
    let nxt_i = b.pn(tb2, U64, Op::Add(ta2[0], b.ci(tb2, U64, 1)));
    let sum = b.pn(
        tb2,
        I8,
        Op::Add(
            b.ld(tb2, I8, ta2[1], dst, ta2[0]),
            b.ld(tb2, I8, ta2[1], dst, nxt_i),
        ),
    );
    let ms = b.st(tb2, ta2[1], dst, nxt_i, sum);
    let ct2 = b.pn(tb2, Bool, Op::Cmp(Ult, nxt_i, lim2));
    b.res(tb2, vec![ct2, nxt_i, ms]);
    let _th2 = b.w_theta(root, vec![z0, th1[1]], tb2, &[U64, MemToken]);
    b.res(root, vec![]);
    let f = b.finish();
    let lf = check_vec_tcb(&f, false);
    for &len in &[32usize, 35] {
        let (sb, db) = (
            fill_bytes_prng(0x7700 ^ (len as u64), len, 1),
            vec![0u8; len * 2],
        );
        assert_map_parity(
            &f,
            &lf,
            &format!("law7_s2_{len}"),
            vec![sb, db],
            &[U8, I8],
            &[],
            1,
        );
    }
}

#[test]
fn law8_symbolic_lo_hi_underflow_skip_and_root_shr() {
    let (b, root) = B::new("law8_sym");
    let (lo, raw_hi) = (b.param("lo", U64), b.param("raw_hi", I64));
    let (dst, src) = (b.rw("dst", U32), b.ro("src", U32));
    let m0 = b.pn(root, MemToken, Op::MemInit);
    let sh = b.pn(root, I64, Op::Shr(raw_hi, b.ci(root, I64, 1)));
    let hi = b.pn(
        root,
        U64,
        Op::Min(b.min_lens(root, &[dst, src]), b.cast(root, sh, U64, false)),
    );
    let pred = b.pn(root, Bool, Op::Cmp(Ult, lo, hi));
    let (br0, ba0) = b.br(root, 0, &[MemToken, U64, U64]);
    b.res(br0, vec![ba0[0]]);
    let (br1, ba1) = b.br(root, 1, &[MemToken, U64, U64]);
    let (tb, ta) = b.theta(br1, &[U64, MemToken]);
    let v = b.pn(
        tb,
        U32,
        Op::BitXor(
            b.ld(tb, U32, ta[1], dst, ta[0]),
            b.ld(tb, U32, ta[1], src, ta[0]),
        ),
    );
    let m1 = b.st(tb, ta[1], dst, ta[0], v);
    let (ni, ct) = b.step(tb, ta[0], ba1[2]);
    b.res(tb, vec![ct, ni, m1]);
    let th = b.w_theta(br1, vec![ba1[1], ba1[0]], tb, &[U64, MemToken]);
    b.res(br1, vec![th[1]]);
    let _g = b.w_gamma(root, pred, vec![m0, lo, hi], vec![br0, br1], &[MemToken]);
    b.res(root, vec![]);
    let f = b.finish();
    let lf = compile_and_check_simd(&f, &[]);
    let (d0, s0) = (
        fill_bytes_prng(0x8100, 40, 4),
        fill_bytes_prng(0x8200, 40, 4),
    );
    assert_map_parity(
        &f,
        &lf,
        "law8_skip",
        vec![d0.clone(), s0.clone()],
        &[U32, U32],
        &[30, 20],
        0,
    );
    assert_map_parity(&f, &lf, "law8_run", vec![d0, s0], &[U32, U32], &[3, 76], 0);
}

#[test]
fn law9_post_loop_store_mutates_dst0_exact() {
    let (b, root) = B::new("law9_post");
    let (dst, src) = (b.rw("dst", U32), b.ro("src", U32));
    let (m0, lim, z0) = (
        b.pn(root, MemToken, Op::MemInit),
        b.min_lens(root, &[dst, src]),
        b.ci(root, U64, 0),
    );
    let th_mem = b.guarded_theta(root, m0, lim, true, |b, tb, i, mem| {
        let x = b.pn(
            tb,
            U32,
            Op::BitXor(b.ld(tb, U32, mem, dst, i), b.ld(tb, U32, mem, src, i)),
        );
        b.st(tb, mem, dst, i, x)
    });
    let d0x = b.pn(
        root,
        U32,
        Op::BitXor(b.ld(root, U32, th_mem, dst, z0), b.ci(root, U32, 0xA5A5)),
    );
    let _ms = b.st(root, th_mem, dst, z0, d0x);
    b.res(root, vec![]);
    let f = b.finish();
    let lf = check_vec_tcb(&f, false);
    for &n in &[1usize, 32, 33] {
        let (d, s) = (
            fill_bytes_prng(0x9100 ^ (n as u64), n, 4),
            fill_bytes_prng(0x9200 ^ (n as u64), n, 4),
        );
        assert_map_parity(
            &f,
            &lf,
            &format!("law9_{n}"),
            vec![d, s],
            &[U32, U32],
            &[],
            0,
        );
    }
}
