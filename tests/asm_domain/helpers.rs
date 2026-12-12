#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::buf::{dyn_buf, static_buf};
use crate::exec::run_live_elf_exec;
use crate::le_bytes::to_le_bytes;
use crate::monoid_sw::build_monoid_sw;
use crate::objdump::objdump_elf;
use crate::read_u64::read_u64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, LoweredOp, compile_function_x86_64,
    compile_x86_64_exec, select_function,
};
use zero::ir::{
    ArchProfile, BufAccess, CmpKind, ElemTy, EquivWitness, Function, NodeId, Op, ReducedState,
    RegionId, RegionInvariant, RegionKind, RewriteTrace, RvsdgModule, SafetyWitness, ValueDomain,
};
use zero::tcb::{check_lowering, verify_all};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn next_seq() -> usize {
    TMP_SEQ.fetch_add(1, Ordering::Relaxed)
}
pub(crate) fn u16_bytes(xs: &[u16]) -> Vec<u8> {
    to_le_bytes(xs, |x, o| o.extend_from_slice(&x.to_le_bytes()))
}
pub(crate) fn i32_bytes(xs: &[i32]) -> Vec<u8> {
    to_le_bytes(xs, |x, o| o.extend_from_slice(&x.to_le_bytes()))
}
pub(crate) fn u32_bytes(xs: &[u32]) -> Vec<u8> {
    to_le_bytes(xs, |x, o| o.extend_from_slice(&x.to_le_bytes()))
}
pub(crate) fn i64_bytes(xs: &[i64]) -> Vec<u8> {
    to_le_bytes(xs, |x, o| o.extend_from_slice(&x.to_le_bytes()))
}
pub(crate) fn u64_bytes(xs: &[u64]) -> Vec<u8> {
    to_le_bytes(xs, |x, o| o.extend_from_slice(&x.to_le_bytes()))
}
pub(crate) fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    to_le_bytes(xs, |x, o| o.extend_from_slice(&x.to_le_bytes()))
}
pub(crate) fn bytes_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
pub(crate) fn bytes_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
pub(crate) fn bytes_i32(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
pub(crate) fn bytes_i64(b: &[u8]) -> Vec<i64> {
    b.chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
pub(crate) fn bytes_u64(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}
pub(crate) fn read_i64(out: &[u8]) -> i64 {
    i64::from_le_bytes(out[..8].try_into().expect("8B"))
}
pub(crate) fn read_u32(out: &[u8]) -> u32 {
    u32::from_le_bytes(out[..4].try_into().expect("4B"))
}
pub(crate) fn read_two_u64(out: &[u8]) -> (u64, u64) {
    assert!(out.len() >= 16, "need >=16B, got {}", out.len());
    (read_u64(&out[..8]), read_u64(&out[8..16]))
}

pub(crate) struct Ir<'a>(pub RefCell<&'a mut Function>, pub RegionId);

pub(crate) fn ir(f: &mut Function, r: RegionId) -> Ir<'_> {
    Ir(RefCell::new(f), r)
}

impl<'a> Ir<'a> {
    pub(crate) fn p(&self, t: ElemTy, op: Op) -> NodeId {
        self.0.borrow_mut().push_node(self.1, t, op)
    }
    pub(crate) fn c(&self, t: ElemTy, v: i64) -> NodeId {
        self.p(t, Op::ConstInt(v))
    }
    pub(crate) fn ld(&self, t: ElemTy, mem: NodeId, buf: u8, idx: NodeId) -> NodeId {
        self.p(t, Op::Load { mem, buf, idx })
    }
    pub(crate) fn st(&self, mem: NodeId, buf: u8, idx: NodeId, val: NodeId) -> NodeId {
        self.p(ElemTy::MemToken, Op::Store { mem, buf, idx, val })
    }
    pub(crate) fn cast(&self, val: NodeId, to: ElemTy, signed: bool) -> NodeId {
        self.p(to, Op::Cast { val, to, signed })
    }
    pub(crate) fn sel(&self, t: ElemTy, cond: NodeId, t_val: NodeId, f_val: NodeId) -> NodeId {
        self.p(t, Op::Select { cond, t_val, f_val })
    }
    pub(crate) fn cmp(&self, k: CmpKind, a: NodeId, b: NodeId) -> NodeId {
        self.p(ElemTy::Bool, Op::Cmp(k, a, b))
    }
    pub(crate) fn add(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Add(a, b))
    }
    pub(crate) fn sub(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Sub(a, b))
    }
    pub(crate) fn mul(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Mul(a, b))
    }
    pub(crate) fn and(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::BitAnd(a, b))
    }
    pub(crate) fn or(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::BitOr(a, b))
    }
    pub(crate) fn xor(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::BitXor(a, b))
    }
    pub(crate) fn shl(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Shl(a, b))
    }
    pub(crate) fn shr(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Shr(a, b))
    }
    pub(crate) fn ushr(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Ushr(a, b))
    }
    pub(crate) fn min(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Min(a, b))
    }
    pub(crate) fn max(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Max(a, b))
    }
    pub(crate) fn rem(&self, t: ElemTy, a: NodeId, b: NodeId) -> NodeId {
        self.p(t, Op::Rem(a, b))
    }
    pub(crate) fn abs(&self, t: ElemTy, a: NodeId) -> NodeId {
        self.p(t, Op::Abs(a))
    }
    pub(crate) fn res(&self, v: Vec<NodeId>) {
        self.0.borrow_mut().set_results(self.1, v);
    }
}

pub(crate) fn pn(f: &mut Function, r: RegionId, t: ElemTy, op: Op) -> NodeId {
    f.push_node(r, t, op)
}
pub(crate) fn ci(f: &mut Function, r: RegionId, t: ElemTy, v: i64) -> NodeId {
    f.push_node(r, t, Op::ConstInt(v))
}
pub(crate) fn ld(
    f: &mut Function,
    r: RegionId,
    t: ElemTy,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
) -> NodeId {
    f.push_node(r, t, Op::Load { mem, buf, idx })
}
pub(crate) fn st(
    f: &mut Function,
    r: RegionId,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
    val: NodeId,
) -> NodeId {
    f.push_node(r, ElemTy::MemToken, Op::Store { mem, buf, idx, val })
}
pub(crate) fn cast(f: &mut Function, r: RegionId, val: NodeId, to: ElemTy, signed: bool) -> NodeId {
    f.push_node(r, to, Op::Cast { val, to, signed })
}
pub(crate) fn sel(
    f: &mut Function,
    r: RegionId,
    t: ElemTy,
    cond: NodeId,
    t_val: NodeId,
    f_val: NodeId,
) -> NodeId {
    f.push_node(r, t, Op::Select { cond, t_val, f_val })
}

fn new_reg(
    f: &mut Function,
    p: RegionId,
    k: RegionKind,
    tys: &[ElemTy],
) -> (RegionId, Vec<NodeId>) {
    let r = f.new_region(p, k);
    let a = tys.iter().map(|&t| f.add_region_arg(r, t, None)).collect();
    (r, a)
}
pub(crate) fn new_br(
    f: &mut Function,
    p: RegionId,
    idx: usize,
    tys: &[ElemTy],
) -> (RegionId, Vec<NodeId>) {
    let k = RegionKind::GammaBranch {
        gamma_node: 0,
        branch_idx: idx,
    };
    new_reg(f, p, k, tys)
}
pub(crate) fn new_theta(f: &mut Function, p: RegionId, tys: &[ElemTy]) -> (RegionId, Vec<NodeId>) {
    new_reg(f, p, RegionKind::ThetaBody { theta_node: 0 }, tys)
}
fn project_all(f: &mut Function, p: RegionId, owner: NodeId, tys: &[ElemTy]) -> Vec<NodeId> {
    tys.iter()
        .enumerate()
        .map(|(index, &ty)| f.push_node(p, ty, Op::Project { owner, index }))
        .collect()
}
pub(crate) fn wire_gamma(
    f: &mut Function,
    p: RegionId,
    pred: NodeId,
    inputs: Vec<NodeId>,
    branches: Vec<RegionId>,
    out_tys: &[ElemTy],
) -> Vec<NodeId> {
    let op = Op::Gamma {
        pred,
        inputs,
        branches: branches.clone(),
        output_tys: out_tys.to_vec(),
    };
    let g = f.push_node(p, out_tys[0], op);
    for (branch_idx, br) in branches.into_iter().enumerate() {
        f.regions[br].kind = RegionKind::GammaBranch {
            gamma_node: g,
            branch_idx,
        };
    }
    project_all(f, p, g, out_tys)
}
pub(crate) fn wire_theta(
    f: &mut Function,
    p: RegionId,
    inputs: Vec<NodeId>,
    body: RegionId,
    out_tys: &[ElemTy],
) -> Vec<NodeId> {
    let op = Op::Theta {
        inputs,
        body,
        output_tys: out_tys.to_vec(),
    };
    let th = f.push_node(p, out_tys[0], op);
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    project_all(f, p, th, out_tys)
}

pub(crate) fn ro_buf(f: &mut Function, id: u8, name: &str, ty: ElemTy) -> u8 {
    let d = ValueDomain::top();
    f.add_buf(dyn_buf(id, name, BufAccess::ReadOnly, ty, d))
}
pub(crate) fn rw_buf(f: &mut Function, id: u8, name: &str, ty: ElemTy) -> u8 {
    let d = ValueDomain::top();
    f.add_buf(dyn_buf(id, name, BufAccess::MutNoAlias, ty, d))
}
pub(crate) fn exec_spec(bufs: Vec<Vec<u8>>, args: Vec<i64>, out_buf: Option<u8>) -> ExecSpec {
    ExecSpec {
        buf_inputs: bufs,
        scalar_args: args,
        primary_out_buf: out_buf,
        ..ExecSpec::default()
    }
}
pub(crate) fn run_exec(
    tag: &str,
    lf: &LoweredFunction,
    bufs: Vec<Vec<u8>>,
    args: Vec<i64>,
) -> Vec<u8> {
    let exec = compile_x86_64_exec(lf, &exec_spec(bufs, args, None)).expect("compile exec");
    run_live_elf_exec(tag, &exec.elf_bytes)
}
pub(crate) fn run_monoid(
    f: &Function,
    bufs: Vec<Vec<u8>>,
    args: Vec<i64>,
    out: Option<u8>,
    tag: &str,
) -> Vec<u8> {
    let sw = build_monoid_sw(f);
    let lf = select_function(f, Some(&sw), None, ArchProfile::X86_64Avx2).expect(tag);
    let exec = compile_x86_64_exec(&lf, &exec_spec(bufs, args, out)).expect("compile exec");
    run_live_elf_exec(tag, &exec.elf_bytes)
}
pub(crate) fn sel_x(f: &Function, sw: Option<&SafetyWitness>) -> LoweredFunction {
    select_function(f, sw, None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("sel {}: {e}", f.name))
}
pub(crate) fn cmp_x(f: &Function, sw: Option<&SafetyWitness>) -> CompiledX86 {
    compile_function_x86_64(f, sw, None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("cmp {}: {e}", f.name))
}
pub(crate) fn ex_run(
    tag: &str,
    lf: &LoweredFunction,
    bufs: Vec<Vec<u8>>,
    args: Vec<i64>,
    out: Option<u8>,
) -> Vec<u8> {
    let sp = exec_spec(bufs, args, out);
    let ex = compile_x86_64_exec(lf, &sp).unwrap_or_else(|e| panic!("exec {tag}: {e}"));
    run_live_elf_exec(tag, &ex.elf_bytes)
}
pub(crate) fn verify_void(
    tag: &str,
    f: &Function,
    sw: Option<&SafetyWitness>,
    bufs: Vec<Vec<u8>>,
    args: Vec<i64>,
    out: u8,
    vex: bool,
) -> Vec<u8> {
    let lf = sel_x(f, sw);
    assert_eq!(lf.reg_map.spills, 0, "{tag} spills");
    assert!(lf.reg_map.stack_slots.is_empty(), "{tag} stack_slots");
    let obj = cmp_x(f, sw);
    if vex {
        assert!(obj.code_bytes.contains(&0xC4), "{tag} missing 0xC4 VEX");
    }
    let mut sp = exec_spec(bufs, args, Some(out));
    sp.bench_iters = 1;
    let ex = compile_x86_64_exec(&lf, &sp).unwrap_or_else(|e| panic!("exec {tag}: {e}"));
    check_lowering(&RvsdgModule::single(f.clone()), &ex.witness)
        .unwrap_or_else(|e| panic!("tcb {tag}: {e}"));
    run_live_elf_exec(tag, &ex.elf_bytes)
}
pub(crate) fn chk_l(f: &Function, w: &EquivWitness) {
    check_lowering(&RvsdgModule::single(f.clone()), w).unwrap();
}
pub(crate) fn check_tcb(f: &Function, sw: &SafetyWitness, w: &EquivWitness) {
    let m = RvsdgModule::single(f.clone());
    verify_all(&m, &m, sw, &RewriteTrace::default(), w)
        .unwrap_or_else(|e| panic!("tcb {}: {e:?}", f.name));
}

pub(crate) fn cc_run_obj(tag: &str, obj_bytes: &[u8], c_src: &str) -> String {
    let dir =
        std::env::temp_dir().join(format!("zero_{tag}_{}_{}", std::process::id(), next_seq()));
    fs::create_dir_all(&dir).expect("mkdir");
    let (obj_p, c_p, bin_p) = (dir.join("k.o"), dir.join("main.c"), dir.join("bin"));
    fs::write(&obj_p, obj_bytes).expect("obj");
    fs::write(&c_p, c_src).expect("c");
    let st = Command::new("cc")
        .args(["-O2", "-o"])
        .arg(&bin_p)
        .arg(&c_p)
        .arg(&obj_p)
        .status()
        .expect("cc");
    assert!(st.success(), "cc failed for {tag}");
    let out = Command::new(&bin_p).output().expect("run");
    let _ = fs::remove_dir_all(&dir);
    let s = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "{tag} failed: {s}");
    s
}

pub(crate) fn objdump_bytes(tag: &str, bytes: &[u8], intel: bool) -> String {
    let p = std::env::temp_dir().join(format!(
        "zero_asm_{tag}_{}_{}.bin",
        std::process::id(),
        next_seq()
    ));
    fs::write(&p, bytes).expect("bin");
    let mut cmd = Command::new("objdump");
    cmd.args(["-D", "-b", "binary", "-m", "i386:x86-64"]);
    if intel {
        cmd.args(["-M", "intel"]);
    }
    let out = cmd.arg(&p).output().expect("objdump");
    let _ = fs::remove_file(&p);
    assert!(out.status.success(), "objdump failed for {tag}");
    let txt = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!txt.contains("(bad)"), "objdump (bad) for {tag}:\n{txt}");
    txt
}

pub(crate) fn empty_witness(f: &Function) -> SafetyWitness {
    let regions = f
        .regions
        .iter()
        .map(|r| {
            let inv = RegionInvariant {
                region: r.id,
                entry_state: ReducedState::top(),
                exit_state: ReducedState::top(),
                loop_invariant: None,
            };
            (r.id, inv)
        })
        .collect();
    SafetyWitness {
        function_name: f.name.clone(),
        obligations: Vec::new(),
        regions,
    }
}

pub(crate) fn collect_insn_slices(compiled: &CompiledX86) -> Vec<&[u8]> {
    let (mut slices, mut cur) = (Vec::new(), 0usize);
    for blk in &compiled.witness.blocks {
        assert_eq!(cur, blk.byte_offset, "block byte_offset");
        for ins in &blk.instrs {
            let n = usize::from(ins.byte_len);
            slices.push(&compiled.code_bytes[cur..cur + n]);
            cur += n;
        }
    }
    assert_eq!(cur, compiled.code_bytes.len(), "total code_len");
    slices
}

pub(crate) fn count_inner_cond_branches(dis: &str) -> u32 {
    let parse_tgt = |arg: &str| {
        let tok = arg.trim().trim_start_matches("0x");
        let end = tok
            .find(|c: char| !c.is_ascii_hexdigit())
            .unwrap_or(tok.len());
        (end > 0)
            .then(|| usize::from_str_radix(&tok[..end], 16).ok())
            .flatten()
    };
    let mut steps = Vec::new();
    for line in dis.lines() {
        let Some((op, rest)) = line.split_once(':') else {
            continue;
        };
        let Ok(off) = usize::from_str_radix(op.trim(), 16) else {
            continue;
        };
        let parts: Vec<&str> = rest.split('\t').collect();
        let Some(mut ws) = parts.get(2).map(|s| s.trim().split_whitespace()) else {
            continue;
        };
        let Some(m) = ws.next() else { continue };
        let br = if m == "jmp" {
            ws.next().and_then(parse_tgt).map(|t| (false, t))
        } else if m.starts_with('j') {
            ws.next().and_then(parse_tgt).map(|t| (true, t))
        } else {
            None
        };
        steps.push((off, br));
    }
    let loops: Vec<_> = steps
        .iter()
        .filter_map(|&(o, b)| match b {
            Some((c, t)) if t <= o => Some((t, o, c)),
            _ => None,
        })
        .collect();
    let mut max_c = 0u32;
    for &(s, e, bc) in &loops {
        if loops
            .iter()
            .any(|&(a, b, _)| s <= a && b <= e && (a, b) != (s, e))
        {
            continue;
        }
        let (mut tot, mut excl) = (0u32, false);
        for &(o, br) in &steps {
            if o < s || o >= e {
                continue;
            }
            if let Some((true, t)) = br {
                if !bc && t > e && !excl {
                    excl = true;
                    continue;
                }
                tot += 1;
            }
        }
        max_c = max_c.max(tot);
    }
    max_c
}

pub(crate) fn build_loop_sw(f: &Function) -> SafetyWitness {
    let (mut lens, mut consts) = (Vec::new(), Vec::new());
    for &nid in &f.regions[f.root_region].nodes {
        match f.nodes[nid].op {
            Op::SliceLen(_) => lens.push(nid),
            Op::ConstInt(c) => consts.push((nid, f.nodes[nid].ty.cast_i64(c) as i128)),
            Op::Gamma { .. } | Op::Theta { .. } => break,
            _ => {}
        }
    }
    let imax = i128::from(i64::MAX);
    let mut regions = BTreeMap::new();
    for reg in &f.regions {
        let (mut entry, mut loop_inv) = (ReducedState::top(), None);
        if reg.id != f.root_region {
            for &(cid, cv) in &consts {
                entry.values.insert(cid, ValueDomain::exact(cv));
            }
            for &ln in &lens {
                let _ = entry.dbm.add_lower(ln, 0);
                let _ = entry.dbm.add_upper(ln, imax);
            }
        }
        match reg.kind {
            RegionKind::GammaBranch { branch_idx: 1, .. }
                if reg.parent == Some(f.root_region) && f.bufs.len() == 1 =>
            {
                if let Some(&lim) = reg.arguments.get(1) {
                    let _ = entry.dbm.add_lower(lim, 1);
                    let _ = entry.dbm.add_upper(lim, imax);
                    for &ln in &lens {
                        let _ = entry.dbm.add_lower(ln, 1);
                        let _ = entry.dbm.add_constraint(lim, ln, 0);
                    }
                }
            }
            RegionKind::GammaBranch { branch_idx: 1, .. }
                if reg.parent != Some(f.root_region) && f.bufs.len() == 2 =>
            {
                if let Some(&slot) = reg.arguments.get(2) {
                    let _ = entry.dbm.add_lower(slot, 0);
                    let _ = entry.dbm.add_upper(slot, 65_535);
                    for &ln in &lens {
                        let _ = entry.dbm.add_lower(ln, 1);
                        let _ = entry.dbm.add_constraint(slot, ln, -1);
                    }
                }
            }
            RegionKind::ThetaBody { .. } => {
                let mut inv = entry.clone();
                if f.bufs.len() == 1
                    && let Some(&ti) = reg.arguments.get(1)
                {
                    let _ = inv.dbm.add_lower(ti, 0);
                    let _ = inv.dbm.add_upper(ti, imax);
                    if let Some(&cid) = reg.results.first()
                        && let Op::Cmp(CmpKind::Ult | CmpKind::Lt, _, tlim) = f.nodes[cid].op
                    {
                        let _ = inv.dbm.add_lower(tlim, 1);
                        let _ = inv.dbm.add_upper(tlim, imax);
                        let _ = inv.dbm.add_constraint(ti, tlim, -1);
                        for &ln in &lens {
                            let _ = inv.dbm.add_lower(ln, 1);
                            let _ = inv.dbm.add_constraint(tlim, ln, 0);
                        }
                    }
                }
                assert!(inv.dbm.close());
                for v in inv.dbm.tracked_vars().to_vec() {
                    inv.reduce_node(v);
                }
                entry = inv.clone();
                loop_inv = Some(inv);
            }
            _ => {}
        }
        assert!(entry.dbm.close());
        for v in entry.dbm.tracked_vars().to_vec() {
            entry.reduce_node(v);
        }
        let inv = RegionInvariant {
            region: reg.id,
            entry_state: entry,
            exit_state: ReducedState::top(),
            loop_invariant: loop_inv,
        };
        regions.insert(reg.id, inv);
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: Vec::new(),
    }
}

pub(crate) fn verify_and_check_objdump(f: &Function, label: &str) -> LoweredFunction {
    let (sw, arch) = (build_loop_sw(f), ArchProfile::X86_64Avx2);
    let lf = select_function(f, Some(&sw), None, arch).expect(label);
    let rm = &lf.reg_map;
    assert_eq!((rm.spills, rm.hot_spills, rm.frame_bytes), (0, 0, 0));
    assert!(lf.primary_class.is_vec() && lf.has_theta);
    for blk in lf.blocks.iter().filter(|b| b.is_loop_header) {
        let cbr = blk
            .instrs
            .iter()
            .filter(|i| matches!(i.op, LoweredOp::CmpBranch { .. }))
            .count();
        assert!(cbr <= 1, "{label} B_inner > 0 in blk {}", blk.id);
    }
    let obj = compile_function_x86_64(f, Some(&sw), None, arch).expect(label);
    check_tcb(f, &sw, &obj.witness);
    let _ = objdump_elf(label, &obj.elf_bytes, false);
    lf
}

fn build_1d_guarded_theta(
    mut f: Function,
    signed_n: bool,
    n_param: NodeId,
    extra_g: &[(ElemTy, NodeId)],
    out_tys: &[ElemTy],
    th_tys: &[ElemTy],
    br0_res: impl FnOnce(&Ir, &[NodeId]) -> Vec<NodeId>,
    th_in: impl FnOnce(&Ir, &[NodeId], NodeId) -> Vec<NodeId>,
    th_body: impl FnOnce(&Ir, &[NodeId], NodeId) -> Vec<NodeId>,
    br1_res: impl FnOnce(&[NodeId]) -> Vec<NodeId>,
) -> (Function, Vec<NodeId>) {
    use ElemTy::{I64, MemToken as M, U64};
    let n_ty = if signed_n { I64 } else { U64 };
    let r = f.root_region;
    let b = ir(&mut f, r);
    let mem0 = b.p(M, Op::MemInit);
    let mut len = b.p(U64, Op::SliceLen(0));
    let nbufs = b.0.borrow().bufs.len() as u8;
    for idx in 1..nbufs {
        let l = b.p(U64, Op::SliceLen(idx));
        len = b.min(U64, len, l);
    }
    let lim = if signed_n {
        let ls = b.cast(len, I64, false);
        b.min(I64, n_param, ls)
    } else {
        b.min(U64, n_param, len)
    };
    let (c0, c1) = (b.c(n_ty, 0), b.c(n_ty, 1));
    let ck = if signed_n { CmpKind::Gt } else { CmpKind::Ugt };
    let guard = b.cmp(ck, lim, c0);
    let (mut gtys, mut gins) = (vec![M, n_ty], vec![mem0, lim]);
    for &(ty, nid) in extra_g {
        gtys.push(ty);
        gins.push(nid);
    }
    let (br0, b0a) = new_br(&mut f, r, 0, &gtys);
    let r0 = br0_res(&ir(&mut f, br0), &b0a);
    f.set_results(br0, r0);
    let (br1, b1a) = new_br(&mut f, r, 1, &gtys);
    let (body, ta) = new_theta(&mut f, br1, th_tys);
    let tb = th_body(&ir(&mut f, body), &ta, c1);
    f.set_results(body, tb);
    let tin = th_in(&ir(&mut f, br1), &b1a, c0);
    let th = wire_theta(&mut f, br1, tin, body, th_tys);
    f.set_results(br1, br1_res(&th));
    let g = wire_gamma(&mut f, r, guard, gins, vec![br0, br1], out_tys);
    (f, g)
}

pub(crate) fn build_1buf_fold(
    name: &str,
    bname: &str,
    elem: ElemTy,
    max_v: i128,
    acc: ElemTy,
    signed_n: bool,
    step: impl FnOnce(&Ir, u8, &[NodeId]) -> NodeId,
) -> (Function, NodeId) {
    use ElemTy::{I64, MemToken as M, U64};
    let mut f = Function::new(name);
    let d = ValueDomain::range(0, max_v);
    let b0 = f.add_buf(dyn_buf(0, bname, BufAccess::ReadOnly, elem, d));
    let n_ty = if signed_n { I64 } else { U64 };
    let np = f.add_param("n", n_ty, ValueDomain::top());
    f.return_tys = vec![acc];
    let r = f.root_region;
    let c0a = ci(&mut f, r, acc, 0);
    let (f, g) = build_1d_guarded_theta(
        f,
        signed_n,
        np,
        &[],
        &[M, acc],
        &[M, n_ty, acc, n_ty],
        |b, a| vec![a[0], b.c(acc, 0)],
        |_, a, c0| vec![a[0], c0, c0a, a[1]],
        |b, t, c1| {
            let (na, ni) = (step(b, b0, t), b.add(n_ty, t[1], c1));
            let ck = if signed_n { CmpKind::Lt } else { CmpKind::Ult };
            vec![b.cmp(ck, ni, t[3]), t[0], ni, na, t[3]]
        },
        |th| vec![th[0], th[2]],
    );
    (f, g[1])
}

pub(crate) fn build_u16_sum_or_cksum(acc: ElemTy, rfc: bool, xor_st: bool, sn: bool) -> Function {
    let nm = if rfc { "xdp_cksum" } else { "sum_u16_u64" };
    let (mut f, sum) = build_1buf_fold(nm, "words", ElemTy::U16, 65_535, acc, sn, |b, b0, t| {
        let v = b.ld(ElemTy::U16, t[0], b0, t[1]);
        b.add(acc, t[2], b.cast(v, acc, false))
    });
    let r = f.root_region;
    let b = ir(&mut f, r);
    if !rfc {
        b.res(vec![sum]);
        return f;
    }
    let (cm, c16) = (b.c(acc, 0xFFFF), b.c(acc, 16));
    let f1 = b.add(acc, b.and(acc, sum, cm), b.ushr(acc, sum, c16));
    let f2 = b.add(acc, b.and(acc, f1, cm), b.ushr(acc, f1, c16));
    let res = if xor_st {
        b.xor(acc, f2, cm)
    } else {
        b.and(acc, b.p(acc, Op::BitNot(f2)), cm)
    };
    b.res(vec![res]);
    f
}

pub(crate) fn build_utf8_scan(inv_sel: bool, sn: bool) -> Function {
    use ElemTy::U8;
    let (mut f, acc) = build_1buf_fold("utf8_ascii_scan", "bytes", U8, 255, U8, sn, |b, b0, t| {
        let v = b.ld(U8, t[0], b0, t[1]);
        b.or(U8, t[2], v)
    });
    let r = f.root_region;
    let b = ir(&mut f, r);
    let (c0, c1, c128) = (b.c(U8, 0), b.c(U8, 1), b.c(U8, 128));
    let hi = b.and(U8, acc, c128);
    let (ck, tv, fv) = if inv_sel {
        (CmpKind::Ne, c0, c1)
    } else {
        (CmpKind::Eq, c1, c0)
    };
    let cond = b.cmp(ck, hi, c0);
    b.res(vec![b.sel(U8, cond, tv, fv)]);
    f
}

pub(crate) fn build_virtio_ring(signed_n: bool) -> Function {
    build_virtio_ring_ex(signed_n, false)
}

pub(crate) fn build_virtio_ring_ex(sn: bool, clamp_n: bool) -> Function {
    use ElemTy::{Bool, I64, MemToken as M, U16, U64};
    let mut f = Function::new("virtio_queue_avail");
    let d = ValueDomain::range(0, 65_535);
    let b0 = f.add_buf(dyn_buf(0, "avail_ring", BufAccess::ReadOnly, U16, d));
    let b1 = f.add_buf(dyn_buf(1, "desc_flags", BufAccess::ReadOnly, U16, d));
    let nt = if sn { I64 } else { U64 };
    let np = f.add_param("n", nt, ValueDomain::top());
    let (ai, rm) = (
        f.add_param("avail_idx", U16, d),
        f.add_param("ring_mask", U16, d),
    );
    f.return_tys = vec![U64];
    let r = f.root_region;
    let b = ir(&mut f, r);
    let (mem0, c0, c1, c0_64) = (b.p(M, Op::MemInit), b.c(nt, 0), b.c(nt, 1), b.c(U64, 0));
    let (arl, dfl) = (b.p(U64, Op::SliceLen(b0)), b.p(U64, Op::SliceLen(b1)));
    let guard = b.cmp(if sn { CmpKind::Gt } else { CmpKind::Ugt }, np, c0);
    let otys = [M, nt, U16, U16, U64, U64];
    let (br0, b0a) = new_br(&mut f, r, 0, &otys);
    let bz = ci(&mut f, br0, U64, 0);
    f.set_results(br0, vec![b0a[0], bz]);
    let (br1, b1a) = new_br(&mut f, r, 1, &otys);
    let ttys = [M, nt, U64, nt, U16, U16, U64, U64];
    let (body, ta) = new_theta(&mut f, br1, &ttys);
    let tb = ir(&mut f, body);
    let s16 = tb.and(U16, tb.add(U16, ta[4], tb.cast(ta[1], U16, false)), ta[5]);
    let slot = tb.cast(s16, U64, false);
    let in_b = tb.and(
        Bool,
        tb.cmp(CmpKind::Ult, slot, arl),
        tb.cmp(CmpKind::Ult, slot, dfl),
    );
    let in_tys = [M, U64, U64];
    let (gb0, g0a) = new_br(&mut f, body, 0, &in_tys);
    f.set_results(gb0, vec![g0a[0], g0a[1]]);
    let (gb1, g1a) = new_br(&mut f, body, 1, &in_tys);
    let ib = ir(&mut f, gb1);
    let d64 = ib.cast(ib.ld(U16, g1a[0], b0, g1a[2]), U64, false);
    let f64 = ib.cast(ib.ld(U16, g1a[0], b1, g1a[2]), U64, false);
    let upd = ib.add(U64, g1a[1], ib.xor(U64, ib.xor(U64, d64, f64), g1a[2]));
    ib.res(vec![g1a[0], upd]);
    let ig = wire_gamma(
        &mut f,
        body,
        in_b,
        vec![ta[0], ta[2], slot],
        vec![gb0, gb1],
        &[M, U64],
    );
    let tb = ir(&mut f, body);
    let ni = tb.add(nt, ta[1], c1);
    let mut ct = tb.cmp(if sn { CmpKind::Lt } else { CmpKind::Ult }, ni, ta[3]);
    if clamp_n {
        let (ca, cd) = (tb.cmp(CmpKind::Ult, ni, arl), tb.cmp(CmpKind::Ult, ni, dfl));
        ct = tb.and(Bool, tb.and(Bool, ct, ca), cd);
    }
    tb.res(vec![
        ct, ig[0], ni, ig[1], ta[3], ta[4], ta[5], ta[6], ta[7],
    ]);
    let tin = vec![b1a[0], c0, c0_64, b1a[1], b1a[2], b1a[3], b1a[4], b1a[5]];
    let th = wire_theta(&mut f, br1, tin, body, &ttys);
    f.set_results(br1, vec![th[0], th[2]]);
    let gins = vec![mem0, np, ai, rm, arl, dfl];
    let og = wire_gamma(&mut f, r, guard, gins, vec![br0, br1], &[M, U64]);
    f.set_results(r, vec![og[1]]);
    f
}

pub(crate) fn k0d(
    name: &str,
    bufs: &[(&str, bool, ElemTy, usize, ValueDomain)],
    lanes: i64,
    mut body: impl FnMut(&Ir<'_>, NodeId, NodeId) -> NodeId,
) -> Function {
    build_0d_lanes(
        name,
        bufs,
        lanes,
        false,
        &[],
        |_, _| (),
        |ir, (), m, _, i| body(ir, m, i),
    )
}

pub(crate) fn build_0d_lanes<C>(
    name: &str,
    bufs: &[(&str, bool, ElemTy, usize, ValueDomain)],
    lanes: i64,
    fe: bool,
    params: &[(&str, ElemTy, ValueDomain)],
    init: impl FnOnce(&Ir, &[NodeId]) -> C,
    mut step: impl FnMut(&Ir, &C, NodeId, i64, NodeId) -> NodeId,
) -> Function {
    let mut f = Function::new(name);
    for (i, &(nm, is_mut, ty, len, dom)) in bufs.iter().enumerate() {
        let acc = if is_mut {
            BufAccess::MutNoAlias
        } else {
            BufAccess::ReadOnly
        };
        let bid = f.add_buf(static_buf(i as u8, nm, acc, ty, len, dom));
        if fe {
            let _ = f.add_param(nm, ElemTy::Ptr, ValueDomain::top());
            if let Some(p) = f.params.last_mut() {
                p.buf = Some(bid);
            }
        }
    }
    let ps: Vec<_> = params
        .iter()
        .map(|&(n, t, d)| f.add_param(n, t, d))
        .collect();
    let r = f.root_region;
    let b = ir(&mut f, r);
    let mut mem = b.p(ElemTy::MemToken, Op::MemInit);
    let ctx = init(&b, &ps);
    for k in 0..lanes {
        let idx = b.c(ElemTy::U64, k);
        mem = step(&b, &ctx, mem, k, idx);
    }
    b.res(vec![]);
    f
}

pub(crate) fn emit_hex_nibble(b: &Ir, x: NodeId) -> NodeId {
    use ElemTy::{U8, U16};
    let (c4, c15, c10) = (b.c(U8, 4), b.c(U8, 15), b.c(U8, 10));
    let (c48, c87, c8) = (b.c(U8, 48), b.c(U8, 87), b.c(U16, 8));
    let (hi, lo) = (b.ushr(U8, x, c4), b.and(U8, x, c15));
    let nib = |n: NodeId| {
        let lt = b.cmp(CmpKind::Ult, n, c10);
        let ch = b.sel(U8, lt, b.add(U8, n, c48), b.add(U8, n, c87));
        b.cast(ch, U16, false)
    };
    let (h16, l16) = (nib(hi), nib(lo));
    b.or(U16, h16, b.shl(U16, l16, c8))
}

pub(crate) fn build_memchr_scan() -> Function {
    use ElemTy::{Bool, MemToken as M, U8, U64};
    let d8 = ValueDomain::range(0, 255);
    let mut f = Function::new("memchr_u8");
    let b0 = f.add_buf(dyn_buf(0, "hay", BufAccess::ReadOnly, U8, d8));
    let n = f.add_param("n", U64, ValueDomain::range(0, 4096));
    let nd = f.add_param("needle", U8, d8);
    f.return_tys = vec![U64];
    let (mut f, g) = build_1d_guarded_theta(
        f,
        false,
        n,
        &[(U64, n), (U8, nd)],
        &[M, U64],
        &[M, U64, U64, U64, U64, U8],
        |_, a| vec![a[0], a[2]],
        |_, a, c0| vec![a[0], c0, a[2], a[1], a[2], a[3]],
        |b, t, c1| {
            let v = b.ld(U8, t[0], b0, t[1]);
            let hit = b.and(
                Bool,
                b.cmp(CmpKind::Eq, v, t[5]),
                b.cmp(CmpKind::Eq, t[2], t[4]),
            );
            let (nf, ni) = (b.sel(U64, hit, t[1], t[2]), b.add(U64, t[1], c1));
            vec![
                b.cmp(CmpKind::Ult, ni, t[3]),
                t[0],
                ni,
                nf,
                t[3],
                t[4],
                t[5],
            ]
        },
        |th| vec![th[0], th[2]],
    );
    f.set_results(f.root_region, vec![g[1]]);
    f
}

pub(crate) fn build_lut16_hex_1d() -> Function {
    use ElemTy::{MemToken as M, U8, U16, U64};
    let mut f = Function::new("hex_encode_1d");
    let (d8, d16) = (ValueDomain::range(0, 255), ValueDomain::range(0, 65_535));
    let b0 = f.add_buf(dyn_buf(0, "src", BufAccess::ReadOnly, U8, d8));
    let b1 = f.add_buf(dyn_buf(1, "out", BufAccess::MutNoAlias, U16, d16));
    let n = f.add_param("n", U64, ValueDomain::range(0, 4096));
    let (mut f, _) = build_1d_guarded_theta(
        f,
        false,
        n,
        &[],
        &[M],
        &[M, U64, U64],
        |_, a| vec![a[0]],
        |_, a, c0| vec![a[0], c0, a[1]],
        |b, t, c1| {
            let pair = emit_hex_nibble(b, b.ld(U8, t[0], b0, t[1]));
            let (nm, ni) = (b.st(t[0], b1, t[1], pair), b.add(U64, t[1], c1));
            vec![b.cmp(CmpKind::Ult, ni, t[2]), nm, ni, t[2]]
        },
        |th| vec![th[0]],
    );
    f.set_results(f.root_region, vec![]);
    f
}

pub(crate) fn build_hex_0d(name: &str) -> Function {
    use ElemTy::{U8, U16};
    let bs = [
        ("src", false, U8, 8, ValueDomain::range(0, 255)),
        ("out", true, U16, 8, ValueDomain::top()),
    ];
    k0d(name, &bs, 8, |b, m, i| {
        let pk = emit_hex_nibble(b, b.ld(U8, m, 0, i));
        b.st(m, 1, i, pk)
    })
}
