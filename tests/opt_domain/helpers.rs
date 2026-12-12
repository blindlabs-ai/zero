use std::ops::{Deref, DerefMut};
use zero::asm::{compile_x86_64_object, select_function};
use zero::ir::BufAccess::{LookupTable, MutNoAlias, ReadOnly};
use zero::ir::CmpKind::{self, Lt, Ult};
use zero::ir::ElemTy::{Bool, I64, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, AxiomId, BufAccess, BufDecl, DangerSignal, ElemTy, Function, HostOracle, NodeId,
    ObligationKind, Op, RegionId, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::fixpoint::audit_fast::prove_audit_fast;
use zero::opt::{
    AlgebraFoldOp, MonoidFoldOp, MonoidVecKind, VecAlgebraKind, VerifiedOptResult,
    prove_and_optimize,
};
use zero::tcb::verify_all;

pub use crate::rng::splitmix64;

pub fn fmf(op: AlgebraFoldOp, eb: u8, ab: u8, map_ops: u8) -> VecAlgebraKind {
    VecAlgebraKind::FusedMapFold {
        op,
        elem_bits: eb,
        acc_bits: ab,
        map_ops,
    }
}
pub fn afold(op: MonoidFoldOp, eb: u8, ab: u8, high_bit_only: bool) -> MonoidVecKind {
    MonoidVecKind::AssocFold {
        op,
        elem_bits: eb,
        acc_bits: ab,
        high_bit_only,
    }
}
pub fn bps8() -> MonoidVecKind {
    MonoidVecKind::BytePredScan { elem_bits: 8 }
}
pub fn is_oob(e: &DangerSignal) -> bool {
    matches!(e, DangerSignal::FaultOob { .. })
}
pub fn is_ovf(e: &DangerSignal) -> bool {
    matches!(e, DangerSignal::FaultOverflow { .. })
}
pub fn is_spill(e: &DangerSignal) -> bool {
    matches!(e, DangerSignal::RegisterSpill { .. })
}
pub fn is_shift(e: &DangerSignal) -> bool {
    matches!(e, DangerSignal::FaultShift { .. })
}
pub fn count_ops(f: &Function, p: impl Fn(&Op) -> bool) -> usize {
    f.nodes.iter().filter(|n| p(&n.op)).count()
}
pub fn has_ax(r: &VerifiedOptResult, ax: AxiomId) -> bool {
    r.trace.steps.iter().any(|s| s.axiom == ax)
}

pub struct Fb {
    pub f: Function,
    pub r: RegionId,
}

impl Fb {
    pub fn new(name: impl Into<String>, ret_tys: &[ElemTy]) -> Self {
        let mut f = Function::new(name);
        f.return_tys = ret_tys.to_vec();
        let r = f.root_region;
        Self { f, r }
    }
    pub fn finish(mut self, res: Vec<NodeId>) -> Function {
        self.f.set_results(self.r, res);
        self.f
    }
    pub fn p(&mut self, name: impl Into<String>, ty: ElemTy, dom: ValueDomain) -> NodeId {
        self.f.add_param(name, ty, dom)
    }
    pub fn pt(&mut self, name: impl Into<String>, ty: ElemTy) -> NodeId {
        self.p(name, ty, ValueDomain::top())
    }
    pub fn pn(&mut self, name: impl Into<String>, ty: ElemTy) -> NodeId {
        self.p(name, ty, ty.natural_domain())
    }
    pub fn pr(&mut self, name: impl Into<String>, ty: ElemTy, lo: i128, hi: i128) -> NodeId {
        self.p(name, ty, ValueDomain::range(lo, hi))
    }
    pub fn buf_ro(&mut self, name: &str, ty: ElemTy, len: Option<usize>) -> u8 {
        self.buf_ex(name, ReadOnly, ty, len, true)
    }
    pub fn buf_mut(&mut self, name: &str, ty: ElemTy, len: Option<usize>) -> u8 {
        self.buf_ex(name, MutNoAlias, ty, len, true)
    }
    pub fn buf_np(&mut self, name: &str, access: BufAccess, ty: ElemTy, len: Option<usize>) -> u8 {
        self.buf_ex(name, access, ty, len, false)
    }
    pub fn buf_ex(
        &mut self,
        name: &str,
        access: BufAccess,
        elem_ty: ElemTy,
        static_len: Option<usize>,
        with_param: bool,
    ) -> u8 {
        let id = self.f.bufs.len() as u8;
        let bid = self.f.add_buf(BufDecl {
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
        if with_param {
            let _ = self.pt(name, Ptr);
            if let Some(p) = self.f.params.last_mut() {
                p.buf = Some(bid);
            }
        }
        bid
    }
    pub fn buf_dom(&mut self, bid: u8, lanes: u16, dom: ValueDomain) {
        let d = &mut self.f.bufs[bid as usize];
        (d.lanes, d.domain) = (lanes, dom);
    }
    pub fn buf_ag(&mut self, bid: u8, ag: u16) {
        self.f.bufs[bid as usize].alias_group = ag;
    }
    pub fn op(&mut self, ty: ElemTy, op: Op) -> NodeId {
        self.f.push_node(self.r, ty, op)
    }
    pub fn chk(&mut self, ty: ElemTy, op: Op) -> NodeId {
        self.f.push_node_checked(self.r, ty, op, true)
    }
    pub fn ci(&mut self, ty: ElemTy, v: i64) -> NodeId {
        self.op(ty, Op::ConstInt(v))
    }
    pub fn u(&mut self, op: Op) -> NodeId {
        self.op(U64, op)
    }
    pub fn i(&mut self, op: Op) -> NodeId {
        self.op(I64, op)
    }
    pub fn b(&mut self, op: Op) -> NodeId {
        self.op(Bool, op)
    }
    pub fn cmp(&mut self, k: CmpKind, l: NodeId, r: NodeId) -> NodeId {
        self.b(Op::Cmp(k, l, r))
    }
    pub fn cmp_c(&mut self, k: CmpKind, l: NodeId, v: i64) -> NodeId {
        let c = self.ci(self.f.nodes[l].ty, v);
        self.cmp(k, l, c)
    }
    pub fn add_c(&mut self, x: NodeId, v: i64) -> NodeId {
        let ty = self.f.nodes[x].ty;
        let c = self.ci(ty, v);
        self.op(ty, Op::Add(x, c))
    }
    pub fn step(&mut self, idx: NodeId, lim: NodeId) -> (NodeId, NodeId) {
        let ty = self.f.nodes[idx].ty;
        let ni = self.add_c(idx, 1);
        let ck = if matches!(ty, I64) { Lt } else { Ult };
        (ni, self.cmp(ck, ni, lim))
    }
    pub fn mem0(&mut self) -> NodeId {
        self.op(MemToken, Op::MemInit)
    }
    pub fn slen(&mut self, buf: u8) -> NodeId {
        self.u(Op::SliceLen(buf))
    }
    pub fn proj(&mut self, ty: ElemTy, owner: NodeId, index: usize) -> NodeId {
        self.op(ty, Op::Project { owner, index })
    }
    pub fn cast(&mut self, val: NodeId, to: ElemTy, signed: bool) -> NodeId {
        self.op(to, Op::Cast { val, to, signed })
    }
    pub fn ld(&mut self, ty: ElemTy, mem: NodeId, buf: u8, idx: NodeId) -> NodeId {
        self.op(ty, Op::Load { mem, buf, idx })
    }
    pub fn st(&mut self, mem: NodeId, buf: u8, idx: NodeId, val: NodeId) -> NodeId {
        self.op(MemToken, Op::Store { mem, buf, idx, val })
    }
    pub fn sel(&mut self, ty: ElemTy, cond: NodeId, t_val: NodeId, f_val: NodeId) -> NodeId {
        self.op(ty, Op::Select { cond, t_val, f_val })
    }
    pub fn bc(&mut self, ty: ElemTy, idx: NodeId, len: NodeId) -> NodeId {
        self.op(ty, Op::BoundsCheck { idx, len })
    }
    pub fn ld_bc(&mut self, ty: ElemTy, mem: NodeId, buf: u8, idx: NodeId, len: NodeId) -> NodeId {
        let chk = self.bc(self.f.nodes[idx].ty, idx, len);
        self.ld(ty, mem, buf, chk)
    }
    pub fn bc_ld(&mut self, ty: ElemTy, mem: NodeId, buf: u8, idx: NodeId, len: NodeId) -> NodeId {
        let chk = self.bc(U64, idx, len);
        let val = self.ld(ty, mem, buf, chk);
        self.guard(val, chk);
        val
    }
    pub fn sa(&mut self, mem: NodeId, cond: NodeId, kind: ObligationKind) -> NodeId {
        self.op(MemToken, Op::SafetyAssert { mem, cond, kind })
    }
    pub fn he(&mut self, ty: ElemTy, mem: NodeId, op_tag: u16, args: Vec<NodeId>) -> NodeId {
        self.op(ty, Op::HostEffect { mem, op_tag, args })
    }
    pub fn guard(&mut self, val: NodeId, g: NodeId) {
        self.f.bind_proof_guard(self.r, val, g);
    }
    pub fn br(
        &mut self,
        idx: usize,
        tys: &[ElemTy],
        body: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
    ) -> RegionId {
        let kind = RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: idx,
        };
        let br = self.f.new_region(self.r, kind);
        let args: Vec<_> = tys
            .iter()
            .map(|&t| self.f.add_region_arg(br, t, None))
            .collect();
        let prev = std::mem::replace(&mut self.r, br);
        let res = body(self, &args);
        self.f.set_results(br, res);
        self.r = prev;
        br
    }
    pub fn gamma_raw(
        &mut self,
        pred: NodeId,
        inputs: &[NodeId],
        brs: Vec<RegionId>,
        out: &[ElemTy],
    ) -> (NodeId, Vec<NodeId>) {
        let op = Op::Gamma {
            pred,
            inputs: inputs.to_vec(),
            branches: brs.clone(),
            output_tys: out.to_vec(),
        };
        let g = self.op(out[0], op);
        for (i, br) in brs.into_iter().enumerate() {
            self.f.regions[br].kind = RegionKind::GammaBranch {
                gamma_node: g,
                branch_idx: i,
            };
        }
        let ps = out
            .iter()
            .enumerate()
            .map(|(i, &t)| self.proj(t, g, i))
            .collect();
        (g, ps)
    }
    pub fn gamma(
        &mut self,
        pred: NodeId,
        inputs: &[NodeId],
        out_tys: &[ElemTy],
        f0: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
        f1: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
    ) -> Vec<NodeId> {
        let tys: Vec<_> = inputs.iter().map(|&id| self.f.nodes[id].ty).collect();
        let (b0, b1) = (self.br(0, &tys, f0), self.br(1, &tys, f1));
        self.gamma_raw(pred, inputs, vec![b0, b1], out_tys).1
    }
    pub fn theta_raw(
        &mut self,
        inputs: &[NodeId],
        body: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
    ) -> (NodeId, RegionId, Vec<NodeId>) {
        let tys: Vec<_> = inputs.iter().map(|&id| self.f.nodes[id].ty).collect();
        let tb = self
            .f
            .new_region(self.r, RegionKind::ThetaBody { theta_node: 0 });
        let args: Vec<_> = tys
            .iter()
            .map(|&t| self.f.add_region_arg(tb, t, None))
            .collect();
        let prev = std::mem::replace(&mut self.r, tb);
        let res = body(self, &args);
        self.f.set_results(tb, res);
        self.r = prev;
        let op = Op::Theta {
            inputs: inputs.to_vec(),
            body: tb,
            output_tys: tys.clone(),
        };
        let th = self.op(tys[0], op);
        self.f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
        let ps = tys
            .iter()
            .enumerate()
            .map(|(i, &t)| self.proj(t, th, i))
            .collect();
        (th, tb, ps)
    }
    pub fn theta(
        &mut self,
        inputs: &[NodeId],
        body: impl FnOnce(&mut Self, &[NodeId]) -> Vec<NodeId>,
    ) -> Vec<NodeId> {
        self.theta_raw(inputs, body).2
    }
    pub fn guarded_load_step(
        &mut self,
        mem: NodeId,
        buf: u8,
        idx: NodeId,
        bnd: NodeId,
    ) -> (NodeId, NodeId, NodeId, NodeId) {
        let pred = self.cmp(Ult, idx, bnd);
        let f0 = |b: &mut Self, a: &[NodeId]| vec![b.ci(U8, 0), a[0]];
        let f1 = |b: &mut Self, a: &[NodeId]| vec![b.ld_bc(U8, a[0], buf, a[1], a[2]), a[0]];
        let gi = [mem, idx, bnd];
        let gp = self.gamma(pred, &gi, &[U8, MemToken], f0, f1);
        let inc = self.add_c(idx, 1);
        (pred, gp[0], gp[1], self.sel(U64, pred, inc, idx))
    }
    pub fn post_cold_host_gamma(
        &mut self,
        pred: NodeId,
        mem: NodeId,
        tag: u16,
    ) -> (NodeId, NodeId) {
        let f0 =
            |b: &mut Self, a: &[NodeId]| vec![b.ci(Bool, 0), b.he(MemToken, a[0], tag, vec![])];
        let f1 = |b: &mut Self, a: &[NodeId]| vec![b.ci(Bool, 1), a[0]];
        let out = self.gamma(pred, &[mem], &[Bool, MemToken], f0, f1);
        (out[0], out[1])
    }
}

pub fn find_thetas(f: &Function) -> Vec<NodeId> {
    f.nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Theta { .. }))
        .map(|n| n.id)
        .collect()
}

pub struct Shell {
    pub b: Fb,
    pub tb: RegionId,
    pub t_mem: NodeId,
    pub t_i: NodeId,
    pub t_accs: Vec<NodeId>,
    pub lens: Vec<NodeId>,
    pub t_n: NodeId,
    pub gamma: NodeId,
}

impl Deref for Shell {
    type Target = Fb;
    fn deref(&self) -> &Fb {
        &self.b
    }
}
impl DerefMut for Shell {
    fn deref_mut(&mut self) -> &mut Fb {
        &mut self.b
    }
}

impl Shell {
    pub fn tb(&mut self, ty: ElemTy, op: Op) -> NodeId {
        self.b.op(ty, op)
    }
    pub fn u(&mut self, op: Op) -> NodeId {
        self.b.u(op)
    }
    pub fn ci(&mut self, ty: ElemTy, v: i64) -> NodeId {
        self.b.ci(ty, v)
    }
    pub fn sel(&mut self, ty: ElemTy, cond: NodeId, t_val: NodeId, f_val: NodeId) -> NodeId {
        self.b.sel(ty, cond, t_val, f_val)
    }
    pub fn cast(&mut self, val: NodeId, to: ElemTy) -> NodeId {
        self.b.cast(val, to, false)
    }
    pub fn ld(&mut self, buf: u8, ty: ElemTy) -> NodeId {
        self.b.ld(ty, self.t_mem, buf, self.t_i)
    }
    pub fn st(&mut self, buf: u8, val: NodeId) -> NodeId {
        self.b.st(self.t_mem, buf, self.t_i, val)
    }
    pub fn close_mem(self, next_accs: &[NodeId]) -> Function {
        let m = self.t_mem;
        self.close(next_accs, m)
    }
    pub fn close(mut self, next_accs: &[NodeId], out_mem: NodeId) -> Function {
        let (next_i, mut cont) = self.b.step(self.t_i, self.t_n);
        for ln in self.lens.clone() {
            let cl = self.b.cmp(Ult, next_i, ln);
            cont = self.b.b(Op::BitAnd(cont, cl));
        }
        let mut res = vec![cont, out_mem, next_i];
        res.extend_from_slice(next_accs);
        res.push(self.t_n);
        self.b.f.set_results(self.tb, res);
        self.b.f
    }
}

pub fn shell(
    name: &str,
    bufs: &[(&str, ElemTy, BufAccess)],
    accs: &[(ElemTy, i64)],
    ret: ElemTy,
) -> Shell {
    let mut b = Fb::new(name, &[ret]);
    for &(bn, ety, acc) in bufs {
        b.buf_ex(bn, acc, ety, None, true);
    }
    let (n, mem0, c0) = (b.pr("n", U64, 0, 4096), b.mem0(), b.ci(U64, 0));
    let lens: Vec<_> = bufs
        .iter()
        .enumerate()
        .filter(|(_, s)| !matches!(s.2, LookupTable(_)))
        .map(|(i, _)| b.slen(i as u8))
        .collect();
    let mut pred = b.cmp(Ult, c0, n);
    for &ln in &lens {
        let p = b.cmp(Ult, c0, ln);
        pred = b.b(Op::BitAnd(pred, p));
    }
    let mut g_in = vec![mem0, c0];
    g_in.extend(accs.iter().map(|&(ty, v)| b.ci(ty, v)));
    g_in.push(n);
    let mut g_tys = vec![MemToken];
    g_tys.extend(accs.iter().map(|a| a.0));
    let t_tys: Vec<_> = g_in.iter().map(|&id| b.f.nodes[id].ty).collect();
    let b0 = b.br(0, &t_tys, |_, a| [&[a[0]], &a[2..2 + accs.len()]].concat());
    let (mut tb_out, mut ta_out) = (0, Vec::new());
    let b1 = b.br(1, &t_tys, |b, a| {
        let tb = b.f.new_region(b.r, RegionKind::ThetaBody { theta_node: 0 });
        let ta: Vec<_> = t_tys
            .iter()
            .map(|&t| b.f.add_region_arg(tb, t, None))
            .collect();
        let op = Op::Theta {
            inputs: a.to_vec(),
            body: tb,
            output_tys: t_tys.clone(),
        };
        let th = b.op(t_tys[0], op);
        b.f.regions[tb].kind = RegionKind::ThetaBody { theta_node: th };
        (tb_out, ta_out) = (tb, ta);
        let mut r1 = vec![b.proj(MemToken, th, 0)];
        r1.extend(
            accs.iter()
                .enumerate()
                .map(|(k, &(ty, _))| b.proj(ty, th, 2 + k)),
        );
        r1
    });
    let (gamma, gp) = b.gamma_raw(pred, &g_in, vec![b0, b1], &g_tys);
    let ret_n = if accs.is_empty() { b.ci(ret, 0) } else { gp[1] };
    let (t_mem, t_i, t_n) = (ta_out[0], ta_out[1], *ta_out.last().unwrap());
    let t_accs = ta_out[2..2 + accs.len()].to_vec();
    let f = b.finish(vec![ret_n]);
    Shell {
        b: Fb { f, r: tb_out },
        tb: tb_out,
        t_mem,
        t_i,
        t_accs,
        lens,
        t_n,
        gamma,
    }
}

pub struct RecordingOracle {
    cfg: (u32, i64, i64, u16),
    pub calls: Vec<(u16, Vec<i64>, i64)>,
}

impl HostOracle for RecordingOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        let sum = args.iter().fold(0i64, |acc, &x| acc.wrapping_add(x));
        let ret = (i64::from(op_tag) << self.cfg.0)
            ^ sum.wrapping_mul(self.cfg.1).wrapping_add(self.cfg.2);
        if let Some(b0) = bufs.first_mut().filter(|b| !b.is_empty()) {
            b0[0] ^= (op_tag & self.cfg.3) as u8;
        }
        self.calls.push((op_tag, args.to_vec(), ret));
        ret
    }
}

pub fn eval_with_oracle(
    func: &Function,
    args: &[i64],
    init_bufs: &[Vec<i64>],
    cfg: (u32, i64, i64, u16),
) -> (Vec<i64>, Vec<Vec<i64>>, Vec<(u16, Vec<i64>, i64)>) {
    let mut bufs = init_bufs.to_vec();
    let mut oracle = RecordingOracle {
        cfg,
        calls: Vec::new(),
    };
    let out = func
        .eval_with_host(args, &mut bufs, &mut oracle)
        .expect("eval_with_host");
    (out, bufs, oracle.calls)
}

pub fn verify_opt_and_tcb(func: &Function, fast: bool) -> VerifiedOptResult {
    let arch = ArchProfile::X86_64Avx2;
    let r = if fast {
        prove_audit_fast(func, arch)
    } else {
        prove_and_optimize(func, arch)
    };
    let opt = r.unwrap_or_else(|e| panic!("opt(fast={fast}) {}: {e:?}", func.name));
    let (of, pw, rm) = (
        &opt.optimized.func,
        &opt.post_fixpoint.witness,
        &opt.reg_map,
    );
    let low = select_function(of, Some(pw), Some(rm), arch).expect("select_function");
    let obj = compile_x86_64_object(&low).expect("compile_x86_64_object");
    let (m0, m1) = (
        RvsdgModule::single(func.clone()),
        RvsdgModule::single(of.clone()),
    );
    let pw0 = &opt.pre_fixpoint.witness;
    let pf = verify_all(&m0, &m1, pw0, &opt.trace, &obj.witness).unwrap();
    assert!(pf.obligations_checked > 0);
    opt
}

pub fn assert_orig_opt_eval(
    func: &Function,
    opt: &VerifiedOptResult,
    args: &[i64],
    bufs: &[Vec<i64>],
) -> Vec<i64> {
    let (mut b0, mut b1) = (bufs.to_vec(), bufs.to_vec());
    let o0 = func.eval(args, &mut b0).expect("orig eval");
    let o1 = opt.optimized.func.eval(args, &mut b1).expect("opt eval");
    assert!(o0 == o1 && b0 == b1, "orig/opt mismatch for {}", func.name);
    o0
}

pub fn assert_eval_parity(func: &Function, args: &[i64], s1: Vec<Vec<i64>>, s2: Vec<Vec<i64>>) {
    let opt = prove_and_optimize(func, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
    let o1 = assert_orig_opt_eval(func, &opt, args, &s1);
    let o2 = assert_orig_opt_eval(func, &opt, args, &s2);
    assert_ne!(o1, o2, "counterfactual S1 vs S2 must differ");
}
