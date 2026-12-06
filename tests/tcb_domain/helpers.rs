#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use zero::ir::ElemTy::{Bool, F32, I64, MemToken, U8};
use zero::ir::util::{
    ELF_CLASS_64, ELF_DATA_LSB, ELF_MAGIC, EM_X86_64, ET_EXEC, ET_REL, PF_R, PF_W, PF_X,
    PT_GNU_STACK, PT_LOAD, SHF_ALLOC, SHF_EXECINSTR, SHT_PROGBITS,
};
use zero::ir::{
    AllocState, AluKind, ArchProfile, AxiomId, BinaryFormat, BinaryLayout, BlockLoweringWitness,
    BufAccess, BufDecl, CmpKind, DangerSignal, ElemTy, EquivWitness, Function, MachineInstr,
    MachineOp, MachineOperand, NodeId, ObligationKind, Op, PhysReg, ProofHint, ReducedState,
    RegMap, RegionInvariant, RegionKind, RewriteStep, RewriteTrace, RvsdgModule, SafetyObligation,
    SafetyWitness, SideCondition, ValueDomain, barrett_params,
};
use zero::tcb::{check_lowering, check_rewrites};

use crate::elf_rel::build_elf64_rel_x86;

pub type Inst = (MachineInstr, Vec<u8>);
pub type Blks = Vec<(usize, usize, Vec<Inst>)>;
pub type LowRes = Result<(usize, usize), DangerSignal>;
pub type RwRes = Result<usize, DangerSignal>;
pub type SumIr = (
    RvsdgModule,
    SafetyWitness,
    NodeId,
    NodeId,
    NodeId,
    usize,
    usize,
);
pub type KernelRw = (
    RvsdgModule,
    RvsdgModule,
    SafetyWitness,
    RewriteTrace,
    EquivWitness,
);

pub fn hex(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    assert_eq!(b.len() % 2, 0, "odd hex: {s}");
    let dec = |c: &[u8]| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap();
    b.chunks_exact(2).map(dec).collect()
}

pub trait IntoBytes {
    fn into_bytes(self) -> Vec<u8>;
}
macro_rules! impl_ib {
    ($($t:ty => |$x:ident| $e:expr;)*) => {
        $(impl IntoBytes for $t { fn into_bytes(self) -> Vec<u8> { let $x = self; $e } })*
    };
}
impl_ib! {
    &str => |s| hex(s);
    &[u8] => |b| b.to_vec();
    &Vec<u8> => |v| v.clone();
    Vec<u8> => |v| v;
}

macro_rules! def_h {
    ($($name:ident($($a:ident : $t:ty),*) -> $r:ty { $($body:tt)* })*) => {
        $(pub fn $name($($a : $t),*) -> $r { $($body)* })*
    };
}
def_h! {
    g(i: u8) -> PhysReg { PhysReg::gpr(i) }
    v(i: u8) -> PhysReg { PhysReg::vec(i) }
    reg(i: u8) -> MachineOperand { MachineOperand::Reg(g(i)) }
    vreg(i: u8) -> MachineOperand { MachineOperand::Reg(v(i)) }
    imm(k: i64) -> MachineOperand { MachineOperand::Imm(k) }
    dom(lo: i128, hi: i128) -> ValueDomain { ValueDomain::range(lo, hi) }
    ex(k: i128) -> ValueDomain { ValueDomain::exact(k) }
    lean_path(rel: &str) -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("lean").join(rel) }
    mi(op: MachineOp, b: impl IntoBytes) -> Inst { let bytes = b.into_bytes(); let byte_len = bytes.len() as u8; (MachineInstr { op, source_node: None, byte_len }, bytes) }
    mi_n(op: MachineOp, n: NodeId, b: impl IntoBytes) -> Inst { nd(mi(op, b), n) }
    nop(b: impl IntoBytes) -> Inst { mi(MachineOp::NopMarker, b) }
    ret(vals: &[PhysReg]) -> Inst { mi(MachineOp::Ret { vals: vals.to_vec() }, "C3") }
    mov(dst: PhysReg, src: MachineOperand, b: impl IntoBytes) -> Inst { mi(MachineOp::Mov { dst, src }, b) }
    alu(kind: AluKind, dst: PhysReg, lhs: PhysReg, rhs: MachineOperand, width_bits: u8, b: impl IntoBytes) -> Inst { mi(MachineOp::Alu { kind, dst, lhs, rhs, width_bits }, b) }
    ld(dst: PhysReg, buf: u8, idx: MachineOperand, elem_ty: ElemTy, b: impl IntoBytes) -> Inst { mi(MachineOp::Load { dst, buf, idx, elem_ty }, b) }
    st(buf: u8, idx: MachineOperand, src: PhysReg, elem_ty: ElemTy, b: impl IntoBytes) -> Inst { mi(MachineOp::Store { buf, idx, src, elem_ty }, b) }
    br(kind: CmpKind, lhs: PhysReg, rhs: MachineOperand, target_block: usize, b: impl IntoBytes) -> Inst { mi(MachineOp::CmpBranch { kind, lhs, rhs, target_block }, b) }
    bc(dst: PhysReg, lanes: u8, b: impl IntoBytes) -> Inst { mi(MachineOp::SimdBroadcastConst { dst, lanes }, b) }
    bcr(dst: PhysReg, src: PhysReg, lanes: u8, b: impl IntoBytes) -> Inst { mi(MachineOp::SimdBroadcast { dst, src, lanes }, b) }
    sp_st(slot: u16, src: PhysReg, n: NodeId, b: impl IntoBytes) -> Inst { mi_n(MachineOp::SpillStore { slot, src, elem_ty: I64 }, n, b) }
    sp_ld(dst: PhysReg, slot: u16, n: NodeId, b: impl IntoBytes) -> Inst { mi_n(MachineOp::SpillLoad { dst, slot, elem_ty: I64 }, n, b) }
    m_fma(dst: PhysReg, a: PhysReg, b: PhysReg, c: PhysReg) -> MachineOp { MachineOp::SimdFma { dst, a, b, c, elem_ty: F32, lanes: 8 } }
    m_cmp(kind: CmpKind, dst: PhysReg, lhs: PhysReg, rhs: MachineOperand) -> MachineOp { MachineOp::Cmp { kind, dst, lhs, rhs } }
    m_hb(op_tag: u16, args: Vec<PhysReg>) -> MachineOp { MachineOp::HostBarrier { op_tag, dst: None, args } }
    m_jmp(target_block: usize) -> Inst { mi(MachineOp::Jump { target_block }, "E900000000") }
    m_bif(cond: PhysReg, target_block: usize) -> Inst { mi(MachineOp::BranchIf { cond, target_block }, "0F8500000000") }
    buf_decl(id: u8, name: &str, access: BufAccess, elem_ty: ElemTy, lanes: u16, static_len: Option<usize>, pre_init: bool, alias_group: u16) -> BufDecl { BufDecl { id, name: name.to_owned(), access, elem_ty, lanes, static_len, domain: ValueDomain::top(), pre_init, alias_group } }
    ro_buf(id: u8, name: &str, ty: ElemTy, len: Option<usize>) -> BufDecl { buf_decl(id, name, BufAccess::ReadOnly, ty, 1, len, true, 0) }
    mut_buf(id: u8, name: &str, ty: ElemTy, len: Option<usize>) -> BufDecl { buf_decl(id, name, BufAccess::MutNoAlias, ty, 1, len, true, 0) }
    fn1(name: &str, ty: ElemTy, d: ValueDomain) -> (Function, usize, NodeId) { let mut f = Function::new(name); let x = f.add_param("x", ty, d); f.return_tys = vec![ty]; let r = f.root_region; (f, r, x) }
    p_c(f: &mut Function, r: usize, k: i64) -> NodeId { f.push_node(r, I64, Op::ConstInt(k)) }
    p_add(f: &mut Function, r: usize, a: NodeId, b: NodeId) -> NodeId { f.push_node(r, I64, Op::Add(a, b)) }
    p_cmp(f: &mut Function, r: usize, k: CmpKind, a: NodeId, b: NodeId) -> NodeId { f.push_node(r, Bool, Op::Cmp(k, a, b)) }
    proj(f: &mut Function, r: usize, ty: ElemTy, owner: NodeId, index: usize) -> NodeId { f.push_node(r, ty, Op::Project { owner, index }) }
    p_ld(f: &mut Function, r: usize, t: ElemTy, mem: NodeId, buf: u8, idx: NodeId) -> NodeId { f.push_node(r, t, Op::Load { mem, buf, idx }) }
    p_st(f: &mut Function, r: usize, mem: NodeId, buf: u8, idx: NodeId, val: NodeId) -> NodeId { f.push_node(r, MemToken, Op::Store { mem, buf, idx, val }) }
    p_barrett(f: &mut Function, r: usize, val: NodeId, p: (i64, i64, u8, bool)) -> NodeId { f.push_node(r, I64, Op::BarrettDiv { val, divisor: p.0, mul_const: p.1, shift: p.2, signed: p.3 }) }
    p_cast(f: &mut Function, r: usize, val: NodeId, to: ElemTy, signed: bool) -> NodeId { f.push_node(r, to, Op::Cast { val, to, signed }) }
    p_sel(f: &mut Function, r: usize, ty: ElemTy, cond: NodeId, t_val: NodeId, f_val: NodeId) -> NodeId { f.push_node(r, ty, Op::Select { cond, t_val, f_val }) }
    p_he(f: &mut Function, r: usize, op_tag: u16, mem: NodeId, args: Vec<NodeId>) -> NodeId { f.push_node(r, MemToken, Op::HostEffect { op_tag, mem, args }) }
    p_gm(f: &mut Function, r: usize, pred: NodeId, ins: &[NodeId], brs: &[usize], tys: &[ElemTy]) -> NodeId { f.push_node(r, tys[0], Op::Gamma { pred, inputs: ins.to_vec(), branches: brs.to_vec(), output_tys: tys.to_vec() }) }
    p_th(f: &mut Function, r: usize, body: usize, ins: &[NodeId], tys: &[ElemTy]) -> NodeId { f.push_node(r, tys[0], Op::Theta { inputs: ins.to_vec(), body, output_tys: tys.to_vec() }) }
    rargs(f: &mut Function, r: usize, tys: &[ElemTy]) -> Vec<NodeId> { tys.iter().map(|&t| f.add_region_arg(r, t, None)).collect() }
    gamma_br(f: &mut Function, p: usize, gamma_node: usize, branch_idx: usize) -> usize { f.new_region(p, RegionKind::GammaBranch { gamma_node, branch_idx }) }
    meets(s: &mut ReducedState, ds: &[(NodeId, ValueDomain)]) -> () { for &(n, d) in ds { s.meet_domain(n, d); } }
    mk_st(ds: &[(NodeId, ValueDomain)]) -> ReducedState { let mut s = ReducedState::top(); meets(&mut s, ds); s }
    rinv(region: usize, entry_state: ReducedState, exit_state: ReducedState, loop_invariant: Option<ReducedState>) -> (usize, RegionInvariant) { (region, RegionInvariant { region, entry_state, exit_state, loop_invariant }) }
    safety_wit(name: &str, regs: impl IntoIterator<Item = (usize, RegionInvariant)>, obligations: Vec<SafetyObligation>) -> SafetyWitness { SafetyWitness { function_name: name.to_owned(), regions: BTreeMap::from_iter(regs), obligations } }
    single_safety(name: &str, root: usize, ent: ReducedState, ext: ReducedState) -> SafetyWitness { safety_wit(name, [rinv(root, ent, ext, None)], Vec::new()) }
    sc_bv(divisor: i64, max_x: i64, mul_const: i64, shift: u8) -> SideCondition { SideCondition::BarrettValid { divisor, max_x, mul_const, shift } }
    sc_ir(node: NodeId, lo: i128, hi: i128) -> SideCondition { SideCondition::InRange { node, lo, hi } }
    sc_mv(k: u8, max_x: i128) -> SideCondition { SideCondition::MersenneValid { k, max_x } }
    rw_step(region: usize, before_node: NodeId, after_node: NodeId, axiom: AxiomId, side_conditions: Vec<SideCondition>) -> RewriteStep { RewriteStep { region, before_node, after_node, axiom, side_conditions } }
    rw_trace(steps: Vec<RewriteStep>) -> RewriteTrace { RewriteTrace { steps } }
    rm_avx2(asgn: &[(NodeId, PhysReg)], peak_gprs: usize, peak_vecs: usize) -> RegMap { RegMap { profile: ArchProfile::X86_64Avx2, assignments: BTreeMap::from_iter(asgn.iter().copied()), peak_gprs, peak_vecs, ..Default::default() } }
    empty_reg_map(asgn: &[(NodeId, PhysReg)], peak_gprs: usize) -> RegMap { let mut rm = rm_avx2(asgn, peak_gprs, 0); rm.scratch_gpr = Some(g(7)); rm }
    eq_x86(region: usize, reg_map: RegMap, pairs: Vec<Inst>) -> EquivWitness { eq_blks(reg_map, vec![(0, region, pairs)]) }
    chk(m: &RvsdgModule, r: usize, rm: RegMap, ops: Vec<Inst>) -> LowRes { check_lowering(m, &eq_x86(r, rm, ops)) }
    chkb(m: &RvsdgModule, rm: RegMap, blks: Blks) -> LowRes { check_lowering(m, &eq_blks(rm, blks)) }
    chkr(i: Function, o: Function, s: &SafetyWitness, steps: Vec<RewriteStep>) -> RwRes { check_rewrites(&RvsdgModule::single(i), &RvsdgModule::single(o), s, &rw_trace(steps)) }
    nd(i: Inst, n: NodeId) -> Inst { let mut i = i; i.0.source_node = Some(n); i }
}

pub fn is_ref<T>(r: &Result<T, DangerSignal>) -> bool {
    matches!(r, Err(DangerSignal::TcbRefinementFailure { .. }))
}
pub fn is_mal<T>(r: &Result<T, DangerSignal>) -> bool {
    matches!(r, Err(DangerSignal::MalformedBinary { .. }))
}

pub fn assert_lean_hygiene(rel: &str, require_ascii: bool, required: &[&str]) -> Vec<u8> {
    let bytes = fs::read(lean_path(rel)).expect("read lean spec");
    assert!(
        !require_ascii || bytes.iter().all(|&b| b < 128),
        "{rel} non-ASCII"
    );
    let src = std::str::from_utf8(&bytes).expect("utf8 lean spec");
    let bads = [
        "sorry",
        "axiom ",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
    ];
    bads.iter()
        .for_each(|b| assert!(!src.contains(b), "forbidden '{b}' in {rel}"));
    required
        .iter()
        .for_each(|d| assert!(src.contains(d), "{rel} missing '{d}'"));
    bytes
}

pub fn build_elf64_rel(e_machine: u16, text: &[u8]) -> (Vec<u8>, usize) {
    let (off, shoff) = (64usize, ((64 + text.len() + 7) / 8) * 8);
    let mut out = vec![0u8; shoff + 128];
    out[0..7].copy_from_slice(&[0x7F, b'E', b'L', b'F', ELF_CLASS_64, ELF_DATA_LSB, 1]);
    assert_eq!(&out[0..4], &ELF_MAGIC);
    let h2 = [(16, ET_REL), (18, e_machine), (52, 64), (58, 64), (60, 2)];
    h2.iter()
        .for_each(|&(o, v)| out[o..o + 2].copy_from_slice(&v.to_le_bytes()));
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    out[off..off + text.len()].copy_from_slice(text);
    let sh1 = shoff + 64;
    out[sh1 + 4..sh1 + 8].copy_from_slice(&SHT_PROGBITS.to_le_bytes());
    let s8 = [
        (8, SHF_ALLOC | SHF_EXECINSTR),
        (24, off as u64),
        (32, text.len() as u64),
    ];
    s8.iter()
        .for_each(|&(o, v)| out[sh1 + o..sh1 + o + 8].copy_from_slice(&v.to_le_bytes()));
    (out, off)
}

pub fn build_elf64_exec_x86(code: &[u8], entry_rel: usize) -> (Vec<u8>, usize) {
    let (off, base, end) = (0x100usize, 0x0040_0000u64, 0x100 + code.len());
    let mut out = vec![0u8; end];
    out[0..7].copy_from_slice(&[0x7F, b'E', b'L', b'F', ELF_CLASS_64, ELF_DATA_LSB, 1]);
    let h2 = [(16, ET_EXEC), (18, EM_X86_64), (52, 64), (54, 56), (56, 2)];
    h2.iter()
        .for_each(|&(o, v)| out[o..o + 2].copy_from_slice(&v.to_le_bytes()));
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    let (ent, ce) = (base + (off + entry_rel) as u64, end as u64);
    let p4 = [
        (64, PT_LOAD),
        (68, PF_R | PF_X),
        (120, PT_GNU_STACK),
        (124, PF_R | PF_W),
    ];
    p4.iter()
        .for_each(|&(o, v)| out[o..o + 4].copy_from_slice(&v.to_le_bytes()));
    let p8 = [
        (24, ent),
        (32, 64),
        (80, base),
        (88, base),
        (96, ce),
        (104, ce),
        (112, 0x1000),
        (168, 16),
    ];
    p8.iter()
        .for_each(|&(o, v)| out[o..o + 8].copy_from_slice(&v.to_le_bytes()));
    out[off..end].copy_from_slice(code);
    (out, off)
}

pub fn eq_blks(reg_map: RegMap, block_defs: Blks) -> EquivWitness {
    let (profile, mut code) = (reg_map.profile, Vec::new());
    let mut blocks = Vec::with_capacity(block_defs.len());
    for (block_id, region, entries) in block_defs {
        let byte_offset = code.len();
        let mut instrs = Vec::with_capacity(entries.len());
        for (mut instr, bytes) in entries {
            assert_eq!(usize::from(instr.byte_len), bytes.len());
            instr.byte_len = bytes.len() as u8;
            code.extend_from_slice(&bytes);
            instrs.push(instr);
        }
        let byte_len = code.len() - byte_offset;
        blocks.push(BlockLoweringWitness {
            block_id,
            region,
            byte_offset,
            byte_len,
            instrs,
        });
    }
    let (code_len, (bytes, code_offset)) = (code.len(), build_elf64_rel_x86(&code));
    let layout = BinaryLayout {
        format: BinaryFormat::Elf64Rel,
        entry_offset: 0,
        code_offset,
        code_len,
        const_pool_len: 0,
        stack_nx: true,
        wx_enforced: true,
    };
    EquivWitness {
        profile,
        reg_map,
        blocks,
        layout,
        bytes,
    }
}

pub fn make_sum_slice_theta_ir() -> SumIr {
    let mut f = Function::new("sum_slice_theta");
    let bid = f.add_buf(buf_decl(
        0,
        "xs",
        BufAccess::ReadOnly,
        I64,
        0,
        None,
        true,
        0,
    ));
    f.return_tys = vec![I64];
    let r = f.root_region;
    let mem0 = f.push_node(r, MemToken, Op::MemInit);
    let len = f.push_node(r, I64, Op::SliceLen(bid));
    let (zero, one) = (p_c(&mut f, r, 0), p_c(&mut f, r, 1));
    let has_e = p_cmp(&mut f, r, CmpKind::Lt, zero, len);

    let e_br = gamma_br(&mut f, r, 0, 0);
    let ea = rargs(&mut f, e_br, &[MemToken, I64, I64, I64]);
    let e_zero = p_c(&mut f, e_br, 0);
    f.set_results(e_br, vec![e_zero]);

    let l_br = gamma_br(&mut f, r, 0, 1);
    let la = rargs(&mut f, l_br, &[MemToken, I64, I64, I64]);
    let body = f.new_region(l_br, RegionKind::ThetaBody { theta_node: 0 });
    let ba = rargs(&mut f, body, &[I64, I64, I64, I64, MemToken]);
    let (b_idx, b_acc, b_len, b_one, b_mem) = (ba[0], ba[1], ba[2], ba[3], ba[4]);
    let loaded = p_ld(&mut f, body, I64, b_mem, bid, b_idx);
    let n_acc = p_add(&mut f, body, b_acc, loaded);
    let n_idx = p_add(&mut f, body, b_idx, b_one);
    let cont = p_cmp(&mut f, body, CmpKind::Lt, n_idx, b_len);
    f.set_results(body, vec![cont, n_idx, n_acc, b_len, b_one, b_mem]);

    let ti = [la[1], la[1], la[3], la[2], la[0]];
    let th = p_th(&mut f, l_br, body, &ti, &[I64, I64, I64, I64, MemToken]);
    let sum_out = proj(&mut f, l_br, I64, th, 1);
    f.set_results(l_br, vec![sum_out]);
    let gm = p_gm(
        &mut f,
        r,
        has_e,
        &[mem0, zero, one, len],
        &[e_br, l_br],
        &[I64],
    );
    let fsum = proj(&mut f, r, I64, gm, 0);
    f.set_results(r, vec![fsum]);

    let imax = i128::from(i64::MAX);
    let st_a = |ds: &[(NodeId, ValueDomain)]| {
        let mut s = mk_st(ds);
        s.memory.allocs.insert(0, AllocState::initial(0, true));
        s
    };
    let r_ent = st_a(&[(len, dom(0, imax))]);
    let mut r_ext = r_ent.clone();
    meets(&mut r_ext, &[(zero, ex(0)), (one, ex(1))]);
    let eds = [
        (len, dom(0, imax)),
        (ea[1], ex(0)),
        (ea[2], ex(1)),
        (ea[3], ex(0)),
    ];
    let e_ent = st_a(&eds);
    let mut e_ext = e_ent.clone();
    e_ext.meet_domain(e_zero, ex(0));

    let st_lp = |ds: &[(NodeId, ValueDomain)], il: NodeId, iv: NodeId| {
        let mut s = st_a(ds);
        assert!(s.dbm.assign_offset(il, len, 0) && s.dbm.add_constraint(iv, il, -1));
        s.reduce();
        s
    };
    let (d1, d0) = (dom(1, imax), dom(0, imax - 1));
    let lds = [(len, d1), (la[1], ex(0)), (la[2], ex(1)), (la[3], d1)];
    let l_ent = st_lp(&lds, la[3], la[1]);
    // Opposite DBM var order (`b_len` before `b_idx`) proves semantic `ReducedState::subsumes`.
    let ids = [
        (len, d1),
        (b_len, d1),
        (b_idx, d0),
        (b_one, ex(1)),
        (b_acc, ValueDomain::top()),
    ];
    let l_inv = st_lp(&ids, b_len, b_idx);
    let bds = [(b_idx, d0), (b_len, d1), (len, d1), (b_one, ex(1))];
    let b_ent = st_lp(&bds, b_len, b_idx);
    let mut b_ext = l_inv.clone();
    b_ext.meet_domain(n_idx, d1);
    assert!(b_ext.dbm.assign_offset(n_idx, b_idx, 1));
    b_ext.reduce();

    let kind = ObligationKind::BufferBounds { buf: 0, k: 1 };
    let proof_hint = ProofHint::DbmDiff {
        lhs: b_idx,
        rhs: b_len,
        max_diff: -1,
    };
    let ob = SafetyObligation {
        region: body,
        node: loaded,
        kind,
        proof_hint,
    };
    let regs = [
        rinv(r, r_ent, r_ext, None),
        rinv(e_br, e_ent, e_ext, None),
        rinv(l_br, l_ent.clone(), l_ent, None),
        rinv(body, b_ent, b_ext, Some(l_inv)),
    ];
    let wit = safety_wit("sum_slice_theta", regs, vec![ob]);
    (
        RvsdgModule::single(f),
        wit,
        b_idx,
        b_len,
        loaded,
        l_br,
        body,
    )
}

pub fn make_kernel_with_rewrites() -> KernelRw {
    use AxiomId::{BarrettUnsigned, MersenneRem, VpackuswbSafe};
    let pack = |v| Op::NarrowPack {
        lhs: v,
        rhs: v,
        src_ty: I64,
        dst_ty: U8,
        saturating: true,
    };

    let (mut in_f, r, x) = fn1("barrett_mersenne_pack", I64, dom(0, 255));
    let c10 = p_c(&mut in_f, r, 10);
    let div10 = in_f.push_node(r, I64, Op::Div(x, c10));
    let c8191 = p_c(&mut in_f, r, 8191);
    let rem_m = in_f.push_node(r, I64, Op::Rem(x, c8191));
    let mid = p_add(&mut in_f, r, div10, rem_m);
    let c255 = p_c(&mut in_f, r, 255);
    let mask = in_f.push_node(r, I64, Op::BitAnd(x, c255));
    let clp = in_f.push_node(r, U8, pack(mask));
    let out_n = p_add(&mut in_f, r, mid, clp);
    in_f.set_results(r, vec![out_n]);

    let (mc, sh) = barrett_params(10, 255).expect("barrett params for 10");
    let (mut opt_f, or, ox) = fn1("barrett_mersenne_pack", I64, dom(0, 255));
    let _ = p_c(&mut opt_f, or, 10);
    let o_div = p_barrett(&mut opt_f, or, ox, (10, mc, sh, false));
    let _ = p_c(&mut opt_f, or, 8191);
    let o_rem = opt_f.push_node(or, I64, Op::MersenneRem { val: ox, k: 13 });
    let o_mid = p_add(&mut opt_f, or, o_div, o_rem);
    let oc255 = p_c(&mut opt_f, or, 255);
    let o_msk = opt_f.push_node(or, I64, Op::BitAnd(ox, oc255));
    let o_clp = opt_f.push_node(or, U8, pack(o_msk));
    let o_out = p_add(&mut opt_f, or, o_mid, o_clp);
    opt_f.set_results(or, vec![o_out]);

    let d255 = dom(0, 255);
    let ent = mk_st(&[(x, d255)]);
    let mut ext = ent.clone();
    let d1 = [
        (c10, ex(10)),
        (div10, dom(0, 25)),
        (c8191, ex(8191)),
        (rem_m, d255),
    ];
    let d2 = [
        (mid, dom(0, 280)),
        (c255, ex(255)),
        (mask, d255),
        (clp, d255),
        (out_n, dom(0, 535)),
    ];
    (meets(&mut ext, &d1), meets(&mut ext, &d2));
    let safety = single_safety("barrett_mersenne_pack", r, ent, ext);
    let rewrites = rw_trace(vec![
        rw_step(
            r,
            div10,
            o_div,
            BarrettUnsigned,
            vec![sc_bv(10, 255, mc, sh)],
        ),
        rw_step(r, rem_m, o_rem, MersenneRem, vec![sc_mv(13, 255)]),
        rw_step(r, clp, o_clp, VpackuswbSafe, vec![sc_ir(mask, 0, 255)]),
    ]);
    let asgn = [
        (ox, g(0)),
        (o_div, g(1)),
        (o_rem, g(2)),
        (o_mid, g(1)),
        (o_msk, g(3)),
        (o_clp, g(3)),
        (o_out, g(0)),
    ];
    let reg_map = empty_reg_map(&asgn, 4);
    let code = hex("4889C1 4889C2 4801D1 4889C8 C3 E8EEFFFFFF 0F05");
    let (klen, (bytes, code_offset)) = (13, build_elf64_exec_x86(&code, 13));
    let instrs = vec![
        nd(mov(g(1), reg(0), "4889C1"), o_div).0,
        nd(mov(g(2), reg(0), "4889C2"), o_rem).0,
        nd(alu(AluKind::Add, g(1), g(1), reg(2), 64, "4801D1"), o_mid).0,
        nd(mov(g(0), reg(1), "4889C8"), o_out).0,
        ret(&[g(0)]).0,
    ];
    let blk = BlockLoweringWitness {
        block_id: 0,
        region: or,
        byte_offset: 0,
        byte_len: klen,
        instrs,
    };
    let layout = BinaryLayout {
        format: BinaryFormat::Elf64Exec,
        entry_offset: klen,
        code_offset,
        code_len: klen,
        const_pool_len: 0,
        stack_nx: true,
        wx_enforced: true,
    };
    let equiv = EquivWitness {
        profile: ArchProfile::X86_64Avx2,
        reg_map,
        blocks: vec![blk],
        layout,
        bytes,
    };
    (
        RvsdgModule::single(in_f),
        RvsdgModule::single(opt_f),
        safety,
        rewrites,
        equiv,
    )
}
