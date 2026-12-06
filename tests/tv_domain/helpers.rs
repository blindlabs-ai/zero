#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::ir::{
    AluKind, ArchProfile, BinaryFormat, BinaryLayout, BlockLoweringWitness, BufAccess, CmpKind,
    ElemTy, EquivWitness, Function, MachineInstr, MachineOp, MachineOperand, NodeId, Op, PhysReg,
    RegMap, RegionId, RegionKind, RvsdgModule, ValueDomain,
};
use zero::opt::{VerifiedOptResult, prove_and_optimize, prove_and_optimize_strip_mined};
use zero::tv::bisim::ops::{
    VecMutationSite, find_live_vec_mutation_site, patch_elf64_exec_text_byte,
    patch_elf64_rel_text_byte,
};
use zero::tv::fuzz_rvsdg::LiveExecPath;
use zero::tv::{
    ByteTvReport, TvError, TvVerdict, validate_ir_refinement, validate_lowering_refinement,
    verify_compiled_monoid_online_elf, verify_emitted_kernel_bytes,
};

use super::buf::dyn_buf;

pub const Z3_MS: u64 = 15_000;
pub const PROF: ArchProfile = ArchProfile::X86_64Avx2;
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const U8: ElemTy = ElemTy::U8;
pub const U16: ElemTy = ElemTy::U16;
pub const U32: ElemTy = ElemTy::U32;
pub const U64: ElemTy = ElemTy::U64;
pub const I8: ElemTy = ElemTy::I8;
pub const I16: ElemTy = ElemTy::I16;
pub const I32: ElemTy = ElemTy::I32;
pub const I64: ElemTy = ElemTy::I64;
pub const F32: ElemTy = ElemTy::F32;
pub const BOOL: ElemTy = ElemTy::Bool;
pub const MEM: ElemTy = ElemTy::MemToken;
pub const RO: BufAccess = BufAccess::ReadOnly;
pub const RW: BufAccess = BufAccess::MutNoAlias;

pub type V2Op = (u8, u8, u8, u8, u8, u8, Option<i8>);
pub struct Built {
    pub opt: VerifiedOptResult,
    pub compiled: CompiledX86,
}
pub struct IrB<'a>(pub &'a mut Function, pub RegionId);

impl IrB<'_> {
    pub fn op(&mut self, t: ElemTy, op: Op) -> NodeId {
        self.0.push_node(self.1, t, op)
    }
    pub fn ci(&mut self, t: ElemTy, v: i64) -> NodeId {
        self.op(t, Op::ConstInt(v))
    }
    pub fn cmp(&mut self, k: CmpKind, l: NodeId, r: NodeId) -> NodeId {
        self.op(BOOL, Op::Cmp(k, l, r))
    }
    pub fn sel(&mut self, t: ElemTy, c: NodeId, tv: NodeId, fv: NodeId) -> NodeId {
        self.op(
            t,
            Op::Select {
                cond: c,
                t_val: tv,
                f_val: fv,
            },
        )
    }
    pub fn cast(&mut self, val: NodeId, to: ElemTy, signed: bool) -> NodeId {
        self.op(to, Op::Cast { val, to, signed })
    }
    pub fn ld(&mut self, t: ElemTy, mem: NodeId, buf: u8, idx: NodeId) -> NodeId {
        self.op(t, Op::Load { mem, buf, idx })
    }
    pub fn st(&mut self, mem: NodeId, buf: u8, idx: NodeId, val: NodeId) -> NodeId {
        self.op(MEM, Op::Store { mem, buf, idx, val })
    }
    pub fn proj(&mut self, t: ElemTy, owner: NodeId, index: usize) -> NodeId {
        self.op(t, Op::Project { owner, index })
    }
}

pub fn hex(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    (0..b.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

pub fn exec_spec(bufs: Vec<Vec<u8>>, args: Vec<i64>) -> ExecSpec {
    ExecSpec {
        buf_inputs: bufs,
        scalar_args: args,
        ..ExecSpec::default()
    }
}

fn sel_obj(
    opt: VerifiedOptResult,
    p: ArchProfile,
) -> (VerifiedOptResult, LoweredFunction, CompiledX86) {
    let f = &opt.optimized.func;
    let low = select_function(f, Some(&opt.witness), Some(&opt.reg_map), p).unwrap();
    let obj = compile_x86_64_object(&low).unwrap();
    (opt, low, obj)
}

pub fn opt_sel(f: &Function) -> (VerifiedOptResult, LoweredFunction, CompiledX86) {
    sel_obj(prove_and_optimize(f, PROF).unwrap(), PROF)
}

pub fn verify_tcb(orig: &Function, opt: &VerifiedOptResult, comp: &CompiledX86) {
    let m0 = RvsdgModule::single(orig.clone());
    let m1 = RvsdgModule::single(opt.optimized.func.clone());
    zero::tcb::verify_all(
        &m0,
        &m1,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &comp.witness,
    )
    .unwrap();
}

pub fn build_ir(f: &Function, strip: Option<usize>) -> Built {
    f.validate().unwrap();
    let o = match strip {
        Some(k) => prove_and_optimize_strip_mined(f, PROF, k).unwrap(),
        None => prove_and_optimize(f, PROF).unwrap(),
    };
    let (opt, _, compiled) = sel_obj(o, PROF);
    verify_tcb(f, &opt, &compiled);
    Built { opt, compiled }
}

pub fn build_src(src: &str) -> (Function, Built) {
    let f = zero::fe::parse_rust_module(src).unwrap().functions[0].clone();
    let b = build_ir(&f, None);
    (f, b)
}

pub fn chk_v(v: &TvVerdict, sat: bool, lbl: &str) {
    if sat {
        match v {
            TvVerdict::Counterexample(m) => assert!(!m.is_empty()),
            o => panic!("{lbl}: {o:?}"),
        }
    } else {
        assert_eq!(*v, TvVerdict::ProvenEquivalent);
    }
}

pub fn chk_ir(s: &Function, t: &Function, sat: bool) {
    chk_v(&validate_ir_refinement(s, t).unwrap(), sat, &s.name);
}

pub fn chk_low(s: &Function, eq: &EquivWitness, sat: bool) {
    chk_v(&validate_lowering_refinement(s, eq).unwrap(), sat, &s.name);
}

pub fn btv(f: &Function, w: &EquivWitness, bs: &[u8], sat: bool) -> ByteTvReport {
    btv_ms(f, w, bs, Z3_MS, sat)
}

pub fn btv_ms(f: &Function, w: &EquivWitness, bs: &[u8], ms: u64, sat: bool) -> ByteTvReport {
    let r = verify_emitted_kernel_bytes(f, w, bs, None, ms).unwrap();
    chk_v(&r.verdict, sat, &f.name);
    r
}

pub fn chk_b(b: &Built, sat: bool) -> ByteTvReport {
    let (f, c) = (&b.opt.optimized.func, &b.compiled);
    btv_ms(f, &c.witness, &c.code_bytes, 20_000, sat)
}

pub fn tv_bytes(b: &Built, bs: &[u8]) -> Result<ByteTvReport, TvError> {
    verify_emitted_kernel_bytes(&b.opt.optimized.func, &b.compiled.witness, bs, None, 20_000)
}

pub fn flip_sat(name: &str, b: &Built, ms: &[(usize, u8)]) {
    assert!(!ms.is_empty());
    let mut sat = false;
    for &(pos, mask) in ms {
        let mut bs = b.compiled.code_bytes.clone();
        bs[pos] ^= mask;
        match tv_bytes(b, &bs).map(|r| r.verdict) {
            Ok(TvVerdict::ProvenEquivalent) => panic!("{name} @{pos} ^{mask:#x}"),
            Ok(TvVerdict::Counterexample(m)) => {
                assert!(!m.is_empty());
                sat = true;
                break;
            }
            Ok(TvVerdict::Unknown(_)) | Err(_) => {}
        }
    }
    assert!(sat);
}

pub fn mut_sat(f: &Function, c: &CompiledX86, exp: Option<(u8, u8)>, ms: u32) -> VecMutationSite {
    let s = find_live_vec_mutation_site(c).unwrap().unwrap();
    if let Some(e) = exp {
        assert_eq!((s.orig_opcode, s.mutated_opcode), e);
    }
    let rel =
        patch_elf64_rel_text_byte(&c.elf_bytes, s.text_offset, s.orig_opcode, s.mutated_opcode)
            .unwrap();
    let mut cm = c.clone();
    cm.elf_bytes = rel;
    cm.code_bytes[s.text_offset] = s.mutated_opcode;
    let r = verify_compiled_monoid_online_elf(f, &cm, None, ms).unwrap();
    chk_v(&r.verdict, true, &f.name);
    s
}

pub fn online_kill(
    bfn: &Function,
    low: &LoweredFunction,
    c: &CompiledX86,
    exe: &LiveExecPath,
    sp: &ExecSpec,
    exp: Option<(u8, u8)>,
    ms: u32,
) {
    let ok = verify_compiled_monoid_online_elf(bfn, c, None, ms).unwrap();
    assert_eq!(ok.verdict, TvVerdict::ProvenEquivalent);
    let s = mut_sat(bfn, c, exp, ms);
    let eo = compile_x86_64_exec(low, sp).unwrap();
    let ep = patch_elf64_exec_text_byte(
        &eo.elf_bytes,
        s.text_offset,
        s.orig_opcode,
        s.mutated_opcode,
    )
    .unwrap();
    assert_ne!(exe.run(&eo.elf_bytes).unwrap(), exe.run(&ep).unwrap());
}

pub fn live_i64(low: &LoweredFunction, args: &[i64], ty: ElemTy) -> (i64, Vec<u8>) {
    let ex = compile_x86_64_exec(low, &exec_spec(Vec::new(), args.to_vec())).unwrap();
    let out = LiveExecPath::new().run(&ex.elf_bytes).unwrap();
    assert!(out.len() >= 8);
    (
        ty.cast_i64(i64::from_le_bytes(out[..8].try_into().unwrap())),
        ex.elf_bytes,
    )
}

pub fn mrm(reg: u8, rm: u8) -> u8 {
    0xC0 | ((reg & 7) << 3) | (rm & 7)
}

pub fn push_disp(c: &mut Vec<u8>, reg: u8, base: u8, disp: i8) {
    if disp == 0 && (base & 7) != 5 {
        c.push(((reg & 7) << 3) | (base & 7));
    } else {
        c.extend_from_slice(&[0x40 | ((reg & 7) << 3) | (base & 7), disp as u8]);
    }
}

pub fn push_v2(c: &mut Vec<u8>, pp: u8, l: u8, v: u8, opc: u8, r: u8, rm: u8, d: Option<i8>) {
    let b1 = 0x80 | ((!v & 0xF) << 3) | ((l & 1) << 2) | (pp & 3);
    c.extend_from_slice(&[0xC5, b1, opc]);
    match d {
        Some(disp) => push_disp(c, r, rm, disp),
        None => c.push(mrm(r, rm)),
    }
}

pub fn emit_v2(c: &mut Vec<u8>, ops: &[V2Op]) {
    for &(pp, l, v, opc, r, rm, d) in ops {
        push_v2(c, pp, l, v, opc, r, rm, d);
    }
}

pub fn push_v3(
    c: &mut Vec<u8>,
    m: u8,
    pp: u8,
    l: u8,
    w: u8,
    v: u8,
    opc: u8,
    r: u8,
    rm: u8,
    d: Option<i8>,
) {
    let b1 = ((!((r >> 3) & 1) & 1) << 7) | 0x40 | ((!((rm >> 3) & 1) & 1) << 5) | (m & 0x1F);
    let b2 = ((w & 1) << 7) | ((!v & 0xF) << 3) | ((l & 1) << 2) | (pp & 3);
    c.extend_from_slice(&[0xC4, b1, b2, opc]);
    match d {
        Some(disp) => push_disp(c, r, rm, disp),
        None => c.push(mrm(r, rm)),
    }
}

pub fn evex4(r: u8, idx: u8, base: u8, v: u8, rr: bool, m: u8, w: u8, pp: u8, ll: u8) -> [u8; 4] {
    let x = if rr { (base >> 4) & 1 } else { (idx >> 3) & 1 };
    let (rb, r2, bb) = ((r >> 3) & 1, (r >> 4) & 1, (base >> 3) & 1);
    let p0 = ((!rb & 1) << 7) | ((!x & 1) << 6) | ((!bb & 1) << 5) | ((!r2 & 1) << 4) | (m & 3);
    let p1 = ((w & 1) << 7) | ((!v & 0xF) << 3) | 0x04 | (pp & 3);
    [0x62, p0, p1, ((ll & 3) << 5) | ((!((v >> 4) & 1) & 1) << 3)]
}

pub fn layout(format: BinaryFormat, code_len: usize) -> BinaryLayout {
    BinaryLayout {
        format,
        entry_offset: 0,
        code_offset: 0,
        code_len,
        const_pool_len: 0,
        stack_nx: true,
        wx_enforced: true,
    }
}

pub fn mk_eq(
    profile: ArchProfile,
    reg_map: RegMap,
    blocks: Vec<BlockLoweringWitness>,
    fmt: BinaryFormat,
    bytes: Vec<u8>,
) -> EquivWitness {
    let n = if fmt == BinaryFormat::Elf64Rel {
        bytes.len()
    } else {
        0
    };
    EquivWitness {
        profile,
        reg_map,
        blocks,
        layout: layout(fmt, n),
        bytes,
    }
}

pub fn mk_rm(profile: ArchProfile, assigns: &[(NodeId, u8)], bufs: &[(u8, u8)]) -> RegMap {
    let assignments: BTreeMap<_, _> = assigns.iter().map(|&(n, g)| (n, PhysReg::gpr(g))).collect();
    let buf_regs = bufs.iter().map(|&(i, g)| (i, PhysReg::gpr(g))).collect();
    RegMap {
        profile,
        assignments,
        buf_regs,
        ..RegMap::default()
    }
}

pub fn avx512_wit(bufs: &[(u8, u8)]) -> EquivWitness {
    let p = ArchProfile::X86_64Avx512;
    mk_eq(
        p,
        mk_rm(p, &[], bufs),
        Vec::new(),
        BinaryFormat::Elf64Exec,
        Vec::new(),
    )
}

pub fn mi(op: MachineOp, source_node: Option<NodeId>, byte_len: u8) -> MachineInstr {
    MachineInstr {
        op,
        source_node,
        byte_len,
    }
}

pub fn mi_alu(
    kind: AluKind,
    d: u8,
    l: u8,
    rhs: MachineOperand,
    w: u8,
    src: Option<NodeId>,
) -> MachineInstr {
    let len = if matches!(rhs, MachineOperand::Imm(_)) {
        4
    } else {
        3
    };
    let op = MachineOp::Alu {
        kind,
        dst: PhysReg::gpr(d),
        lhs: PhysReg::gpr(l),
        rhs,
        width_bits: w,
    };
    mi(op, src, len)
}

pub fn blk_w(
    id: usize,
    region: RegionId,
    off: usize,
    len: usize,
    instrs: Vec<MachineInstr>,
) -> BlockLoweringWitness {
    BlockLoweringWitness {
        block_id: id,
        region,
        byte_offset: off,
        byte_len: len,
        instrs,
    }
}

pub fn one_blk(
    assigns: &[(NodeId, u8)],
    reg: RegionId,
    blen: usize,
    ins: Vec<MachineInstr>,
) -> EquivWitness {
    let bs = vec![blk_w(0, reg, 0, blen, ins)];
    mk_eq(
        PROF,
        mk_rm(PROF, assigns, &[]),
        bs,
        BinaryFormat::Elf64Exec,
        Vec::new(),
    )
}

pub fn mk_fn<F>(name: &str, ps: &[(&str, ElemTy, ValueDomain)], ret: ElemTy, f: F) -> Function
where
    F: FnOnce(&mut IrB<'_>, &[NodeId]) -> NodeId,
{
    let mut fun = Function::new(name);
    let ids: Vec<_> = ps.iter().map(|&(n, t, d)| fun.add_param(n, t, d)).collect();
    let r = fun.root_region;
    fun.return_tys = vec![ret];
    let out = f(&mut IrB(&mut fun, r), &ids);
    fun.set_results(r, vec![out]);
    fun
}

pub struct LoopCtx {
    pub f: Function,
    pub body: RegionId,
    pub mem: NodeId,
    pub i: NodeId,
    pub accs: Vec<NodeId>,
}

impl LoopCtx {
    pub fn ld_u(&mut self, buf: u8, ty: ElemTy) -> NodeId {
        let (m, i) = (self.mem, self.i);
        IrB(&mut self.f, self.body).ld(ty, m, buf, i)
    }
}

pub fn theta_loop<F>(
    name: &str,
    bufs: &[(&str, BufAccess, ElemTy)],
    accs: &[(ElemTy, i64)],
    ret_ty: ElemTy,
    proj: usize,
    build: F,
) -> Function
where
    F: FnOnce(&mut LoopCtx) -> (NodeId, Vec<NodeId>),
{
    let mut f = Function::new(name);
    for (idx, &(bn, acc, ety)) in bufs.iter().enumerate() {
        f.add_buf(dyn_buf(idx as u8, bn, acc, ety, ValueDomain::top()));
    }
    let np = f.add_param("n", U64, ValueDomain::range(0, 4096));
    let r = f.root_region;
    f.return_tys = vec![ret_ty];
    let mut rb = IrB(&mut f, r);
    let (mem0, l0) = (rb.op(MEM, Op::MemInit), rb.op(U64, Op::SliceLen(0)));
    let mut lim = rb.op(U64, Op::Min(np, l0));
    for idx in 1..bufs.len() {
        let li = rb.op(U64, Op::SliceLen(idx as u8));
        lim = rb.op(U64, Op::Min(lim, li));
    }
    let (c0, c1) = (rb.ci(U64, 0), rb.ci(U64, 1));
    let inits: Vec<_> = accs.iter().map(|&(t, v)| rb.ci(t, v)).collect();
    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let mem = f.add_region_arg(body, MEM, None);
    let i = f.add_region_arg(body, U64, None);
    let tb_accs: Vec<_> = accs
        .iter()
        .map(|&(t, _)| f.add_region_arg(body, t, None))
        .collect();
    let tb_lim = f.add_region_arg(body, U64, None);
    let mut ctx = LoopCtx {
        f,
        body,
        mem,
        i,
        accs: tb_accs,
    };
    let (nm, na) = build(&mut ctx);
    let mut bb = IrB(&mut ctx.f, body);
    let ni = bb.op(U64, Op::Add(i, c1));
    let cont = bb.cmp(CmpKind::Ult, ni, tb_lim);
    let mut bres = vec![cont, nm, ni];
    bres.extend(na);
    bres.push(tb_lim);
    ctx.f.set_results(body, bres);
    let mut tin = vec![mem0, c0];
    tin.extend(inits);
    tin.push(lim);
    let mut ttys = vec![MEM, U64];
    ttys.extend(accs.iter().map(|&(t, _)| t));
    ttys.push(U64);
    let mut rb2 = IrB(&mut ctx.f, r);
    let th = rb2.op(
        MEM,
        Op::Theta {
            inputs: tin,
            body,
            output_tys: ttys,
        },
    );
    rb2.0.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let out = rb2.proj(ret_ty, th, proj);
    ctx.f.set_results(r, vec![out]);
    ctx.f
}

pub fn mk_pool_eq(bufs: &[(u8, u8)], code_len: usize, const_pool_len: usize) -> EquivWitness {
    let mut lay = layout(BinaryFormat::Elf64Exec, code_len);
    lay.const_pool_len = const_pool_len;
    EquivWitness {
        profile: PROF,
        reg_map: mk_rm(PROF, &[], bufs),
        blocks: Vec::new(),
        layout: lay,
        bytes: Vec::new(),
    }
}

pub fn push_vex_rip(
    code: &mut Vec<u8>,
    map: u8,
    pp: u8,
    l: u8,
    w: u8,
    opc: u8,
    reg: u8,
    vvvv: u8,
) -> (usize, usize) {
    let off = code.len();
    if map == 1 && w == 0 && (reg & 8) == 0 {
        let b1 = 0x80 | ((!vvvv & 0xF) << 3) | ((l & 1) << 2) | (pp & 3);
        code.extend_from_slice(&[0xC5, b1, opc, ((reg & 7) << 3) | 5, 0, 0, 0, 0]);
    } else {
        let b1 = ((!((reg >> 3) & 1) & 1) << 7) | 0x40 | 0x20 | (map & 0x1F);
        let b2 = ((w & 1) << 7) | ((!vvvv & 0xF) << 3) | ((l & 1) << 2) | (pp & 3);
        code.extend_from_slice(&[0xC4, b1, b2, opc, ((reg & 7) << 3) | 5, 0, 0, 0, 0]);
    }
    (off, code.len())
}

pub fn patch_rip_disp32(code: &mut [u8], insn_end: usize, target_pc: usize) {
    let disp = i32::try_from(target_pc as isize - insn_end as isize).unwrap();
    code[insn_end - 4..insn_end].copy_from_slice(&disp.to_le_bytes());
}

pub fn assert_pool_flips_sat(
    f: &Function,
    eq: &EquivWitness,
    code: &[u8],
    base: usize,
    flips: &[(usize, u8)],
) {
    for &(delta, mask) in flips {
        let mut flipped = code.to_vec();
        flipped[base + delta] ^= mask;
        btv(f, eq, &flipped, true);
    }
}
