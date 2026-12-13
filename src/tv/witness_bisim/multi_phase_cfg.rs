//! Structural CFG, Tarjan SCC topological ordering, and backward liveness for multi-phase Theta TV (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::ir::Function;
use crate::tv::smt2::{SmtBuilder, TvError, smt_and, smt_not, smt_or};
use crate::tv::smt2_fp_mem::VexFpOp;
use crate::tv::x86_decode::decode::decode_insn;
use crate::tv::x86_decode::{DecodedInsn, RAX, RCX, RDX, RSP, RmOperand, X86AluOp, X86Op};

use super::step::step_decoded_insn;
use super::step_mem::{LocalState, StepOutcome};
use super::verify::ExecDagResult;

const MAX_TOPO_DAG_STEPS: usize = 4096;

#[derive(Clone, Debug)]
pub(super) struct LoopPhaseCfg {
    pub header_pc: usize,
    pub exit_pcs: Vec<usize>,
    pub r_i_hw: u8,
    pub hw_step: u64,
    pub bound_reg: u8,
    pub is_ule: bool,
    pub mem_scale: u8,
    pub live_in_gprs: u16,
    pub live_in_ymms: u16,
    pub written_ymms: u16,
    pub scalar_ymms: u16,
}

pub(super) struct DecodedCfg {
    pub insns: BTreeMap<usize, DecodedInsn>,
    pub topo_rank: BTreeMap<usize, usize>,
    pub phases: Vec<LoopPhaseCfg>,
    pub written_gprs_any_phase: u16,
    pub written_ymms_any_loop: u16,
    pub has_cold_back_jump: bool,
}

fn bit(r: u8) -> u16 {
    if usize::from(r) < 16 { 1u16 << r } else { 0 }
}

fn rm_addr_use_gprs(rm: RmOperand) -> u16 {
    match rm {
        RmOperand::Mem(a) => a.base.map_or(0, bit) | a.index.map_or(0, |(ir, _)| bit(ir)),
        RmOperand::Reg(_) | RmOperand::RipConst { .. } => 0,
    }
}

fn rm_scalar_use_gprs(rm: RmOperand) -> u16 {
    match rm {
        RmOperand::Reg(r) => bit(r),
        RmOperand::Mem(_) | RmOperand::RipConst { .. } => rm_addr_use_gprs(rm),
    }
}

fn rm_vec_use_ymms(rm: RmOperand) -> u16 {
    match rm {
        RmOperand::Reg(r) => bit(r),
        RmOperand::Mem(_) | RmOperand::RipConst { .. } => 0,
    }
}

fn vex_fp_def_use(op: &VexFpOp) -> (u16, u16, u16, u16) {
    match *op {
        VexFpOp::MovssLoad { dst, lhs, rm } => (
            0,
            rm_addr_use_gprs(rm),
            bit(dst),
            bit(lhs) | rm_vec_use_ymms(rm),
        ),
        VexFpOp::MovssStore { src, lhs, rm } => match rm {
            RmOperand::Reg(r) => (0, 0, bit(r), bit(src) | bit(lhs)),
            _ => (0, rm_addr_use_gprs(rm), 0, bit(src)),
        },
        VexFpOp::MovVec { dst, rm, .. } => (0, rm_addr_use_gprs(rm), bit(dst), rm_vec_use_ymms(rm)),
        VexFpOp::MovVecStore { src, rm, .. } => match rm {
            RmOperand::Reg(r) => (0, 0, bit(r), bit(src)),
            _ => (0, rm_addr_use_gprs(rm), 0, bit(src)),
        },
        VexFpOp::Unpcklps { dst, lhs, rm, .. }
        | VexFpOp::PackedAlu { dst, lhs, rm, .. }
        | VexFpOp::ScalarAlu { dst, lhs, rm, .. } => (
            0,
            rm_addr_use_gprs(rm),
            bit(dst),
            bit(lhs) | rm_vec_use_ymms(rm),
        ),
        VexFpOp::BitwisePs {
            op, dst, lhs, rm, ..
        } => {
            let self_zero = matches!(op, crate::tv::smt2_fp_mem::ScalarFpBitwise::Xor)
                && matches!(rm, RmOperand::Reg(r) if r == lhs);
            if self_zero {
                (0, 0, bit(dst), 0)
            } else {
                (
                    0,
                    rm_addr_use_gprs(rm),
                    bit(dst),
                    bit(lhs) | rm_vec_use_ymms(rm),
                )
            }
        }
        VexFpOp::ScalarFma { dst, lhs, rm, .. } | VexFpOp::PackedFma { dst, lhs, rm, .. } => (
            0,
            rm_addr_use_gprs(rm),
            bit(dst),
            bit(dst) | bit(lhs) | rm_vec_use_ymms(rm),
        ),
        VexFpOp::Ucomiss { lhs, rm } => {
            (0, rm_addr_use_gprs(rm), 0, bit(lhs) | rm_vec_use_ymms(rm))
        }
        VexFpOp::Cvt {
            dst, lhs, rm, kind, ..
        } => {
            use crate::tv::smt2_fp_mem::ScalarFpCvtKind;
            match kind {
                ScalarFpCvtKind::TtSs2Si | ScalarFpCvtKind::Ss2Si => {
                    (bit(dst), rm_addr_use_gprs(rm), 0, rm_vec_use_ymms(rm))
                }
                ScalarFpCvtKind::Si2Ss => (0, rm_scalar_use_gprs(rm), bit(dst), bit(lhs)),
            }
        }
    }
}

/// Returns `(def_gpr, use_gpr, def_ymm, use_ymm)` for liveness over decoded x86-64 CFG.
fn insn_def_use(op: &X86Op, ret_uses_ymm: bool) -> (u16, u16, u16, u16) {
    match *op {
        X86Op::Nop | X86Op::Vzeroupper { .. } | X86Op::Jmp { .. } | X86Op::Jcc { .. } => {
            (0, 0, 0, 0)
        }
        X86Op::Ret => (
            0,
            bit(RAX) | bit(RDX),
            0,
            if ret_uses_ymm { bit(0) } else { 0 },
        ),
        X86Op::Push(r) => (0, bit(r), 0, 0),
        X86Op::Pop(r) => (bit(r), 0, 0, 0),
        X86Op::Leave => (bit(crate::tv::x86_decode::RBP), 0, 0, 0),
        X86Op::MovImm { dst, .. } => (bit(dst), 0, 0, 0),
        X86Op::MovRmImm32 { rm, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), 0, 0, 0),
            _ => (0, rm_addr_use_gprs(rm), 0, 0),
        },
        X86Op::MovRmReg { rm, reg, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), bit(reg), 0, 0),
            _ => (0, bit(reg) | rm_addr_use_gprs(rm), 0, 0),
        },
        X86Op::MovRegRm { reg, rm, .. } => (bit(reg), rm_scalar_use_gprs(rm), 0, 0),
        X86Op::Lea { reg, addr, .. } => {
            let ug = addr.base.map_or(0, bit) | addr.index.map_or(0, |(ir, _)| bit(ir));
            (bit(reg), ug, 0, 0)
        }
        X86Op::AluRmImm { op, rm, .. } => {
            let is_cmp = matches!(op, X86AluOp::Cmp);
            match rm {
                RmOperand::Reg(r) => (if is_cmp { 0 } else { bit(r) }, bit(r), 0, 0),
                _ => (0, rm_addr_use_gprs(rm), 0, 0),
            }
        }
        X86Op::AluRmReg { op, rm, reg, .. } => {
            let is_cmp = matches!(op, X86AluOp::Cmp);
            let self_zero = matches!(op, X86AluOp::Xor | X86AluOp::Sub)
                && matches!(rm, RmOperand::Reg(r) if r == reg);
            if self_zero {
                (bit(reg), 0, 0, 0)
            } else {
                match rm {
                    RmOperand::Reg(r) => (if is_cmp { 0 } else { bit(r) }, bit(r) | bit(reg), 0, 0),
                    _ => (0, bit(reg) | rm_addr_use_gprs(rm), 0, 0),
                }
            }
        }
        X86Op::AluRegRm { op, reg, rm, .. } => {
            let is_cmp = matches!(op, X86AluOp::Cmp);
            let self_zero = matches!(op, X86AluOp::Xor | X86AluOp::Sub)
                && matches!(rm, RmOperand::Reg(r) if r == reg);
            if self_zero {
                (bit(reg), 0, 0, 0)
            } else {
                (
                    if is_cmp { 0 } else { bit(reg) },
                    bit(reg) | rm_scalar_use_gprs(rm),
                    0,
                    0,
                )
            }
        }
        X86Op::TestRmReg { rm, reg, .. } => (0, bit(reg) | rm_scalar_use_gprs(rm), 0, 0),
        X86Op::TestRmImm { rm, .. } => (0, rm_scalar_use_gprs(rm), 0, 0),
        X86Op::ShiftImm { rm, .. } | X86Op::Not { rm, .. } | X86Op::Neg { rm, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), bit(r), 0, 0),
            _ => (0, rm_addr_use_gprs(rm), 0, 0),
        },
        X86Op::ShiftCl { rm, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), bit(r) | bit(RCX), 0, 0),
            _ => (0, rm_addr_use_gprs(rm) | bit(RCX), 0, 0),
        },
        X86Op::ShrdImm { rm, reg, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), bit(r) | bit(reg), 0, 0),
            _ => (0, bit(reg) | rm_addr_use_gprs(rm), 0, 0),
        },
        X86Op::ShrdCl { rm, reg, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), bit(r) | bit(reg) | bit(RCX), 0, 0),
            _ => (0, bit(reg) | rm_addr_use_gprs(rm) | bit(RCX), 0, 0),
        },
        X86Op::MulU64 { rm }
        | X86Op::ImulI64 { rm }
        | X86Op::DivU64 { rm }
        | X86Op::IdivI64 { rm } => (
            bit(RAX) | bit(RDX),
            bit(RAX) | bit(RDX) | rm_scalar_use_gprs(rm),
            0,
            0,
        ),
        X86Op::Cqo => (bit(RDX), bit(RAX), 0, 0),
        X86Op::Imul2 { reg, rm, .. } => (bit(reg), bit(reg) | rm_scalar_use_gprs(rm), 0, 0),
        X86Op::Imul3 { reg, rm, .. } => (bit(reg), rm_scalar_use_gprs(rm), 0, 0),
        X86Op::Cmovcc { reg, rm, .. } => (bit(reg), bit(reg) | rm_scalar_use_gprs(rm), 0, 0),
        X86Op::Setcc { rm, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), 0, 0, 0),
            _ => (0, rm_addr_use_gprs(rm), 0, 0),
        },
        X86Op::Popcnt { reg, rm, .. }
        | X86Op::Tzcnt { reg, rm, .. }
        | X86Op::Lzcnt { reg, rm, .. } => (bit(reg), rm_scalar_use_gprs(rm), 0, 0),
        X86Op::VexMovGprToXmm { dst, rm, .. } => (0, rm_scalar_use_gprs(rm), bit(dst), 0),
        X86Op::VexMovXmmToGpr { src, rm, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), 0, 0, bit(src)),
            _ => (0, rm_addr_use_gprs(rm), 0, bit(src)),
        },
        X86Op::VexLoad { dst, rm, .. }
        | X86Op::VexBroadcast { dst, rm, .. }
        | X86Op::VexExtend { dst, rm, .. }
        | X86Op::VexVecAbs { dst, rm, .. }
        | X86Op::VexPshufd { dst, rm, .. }
        | X86Op::VexVpermq { dst, rm, .. } => {
            (0, rm_addr_use_gprs(rm), bit(dst), rm_vec_use_ymms(rm))
        }
        X86Op::VexStore { src, rm, .. } => match rm {
            RmOperand::Reg(r) => (0, 0, bit(r), bit(src)),
            _ => (0, rm_addr_use_gprs(rm), 0, bit(src)),
        },
        X86Op::VexVecAlu {
            kind, dst, lhs, rm, ..
        } => {
            let self_zero = matches!(kind, crate::tv::x86_decode::VecAluKind::Xor)
                && matches!(rm, RmOperand::Reg(r) if r == lhs);
            if self_zero {
                (0, 0, bit(dst), 0)
            } else {
                (
                    0,
                    rm_addr_use_gprs(rm),
                    bit(dst),
                    bit(lhs) | rm_vec_use_ymms(rm),
                )
            }
        }
        X86Op::VexVecShiftImm { dst, src, .. } => (0, 0, bit(dst), bit(src)),
        X86Op::VexVecPack { dst, lhs, rm, .. }
        | X86Op::VexUnpack { dst, lhs, rm, .. }
        | X86Op::VexPshufb { dst, lhs, rm, .. }
        | X86Op::VexVarShift { dst, lhs, rm, .. }
        | X86Op::VexPsadbw { dst, lhs, rm, .. }
        | X86Op::VexVpblendd { dst, lhs, rm, .. }
        | X86Op::VexVpblendw { dst, lhs, rm, .. }
        | X86Op::VexInsertI128 { dst, lhs, rm, .. }
        | X86Op::VexPerm2I128 { dst, lhs, rm, .. } => (
            0,
            rm_addr_use_gprs(rm),
            bit(dst),
            bit(lhs) | rm_vec_use_ymms(rm),
        ),
        X86Op::VexVpblendvb {
            dst,
            lhs,
            rm,
            mask_reg,
            ..
        }
        | X86Op::VexVblendvps {
            dst,
            lhs,
            rm,
            mask_reg,
            ..
        } => (
            0,
            rm_addr_use_gprs(rm),
            bit(dst),
            bit(lhs) | bit(mask_reg) | rm_vec_use_ymms(rm),
        ),
        X86Op::VexPextr { src, rm, .. } => match rm {
            RmOperand::Reg(r) => (bit(r), 0, 0, bit(src)),
            _ => (0, rm_addr_use_gprs(rm), 0, bit(src)),
        },
        X86Op::VexPinsr { dst, lhs, rm, .. } => (0, rm_scalar_use_gprs(rm), bit(dst), bit(lhs)),
        X86Op::VexExtractI128 { src, rm, .. } => match rm {
            RmOperand::Reg(r) => (0, 0, bit(r), bit(src)),
            _ => (0, rm_addr_use_gprs(rm), 0, bit(src)),
        },
        X86Op::VexPmovmskb { dst, src, .. } => (bit(dst), 0, 0, bit(src)),
        X86Op::VexFp(ref fp) => vex_fp_def_use(fp),
        X86Op::Evex(_) => (0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF),
    }
}

fn mem_addr_if_read(op: &X86Op) -> Option<crate::tv::x86_decode::MemAddr> {
    match *op {
        X86Op::MovRegRm {
            rm: RmOperand::Mem(a),
            ..
        }
        | X86Op::AluRegRm {
            rm: RmOperand::Mem(a),
            ..
        }
        | X86Op::VexLoad {
            rm: RmOperand::Mem(a),
            ..
        }
        | X86Op::VexBroadcast {
            rm: RmOperand::Mem(a),
            ..
        }
        | X86Op::VexExtend {
            rm: RmOperand::Mem(a),
            ..
        }
        | X86Op::VexVecAlu {
            rm: RmOperand::Mem(a),
            ..
        } => Some(a),
        _ => None,
    }
}

struct TarjanState<'a> {
    succs: &'a BTreeMap<usize, Vec<usize>>,
    next_idx: usize,
    indices: BTreeMap<usize, usize>,
    lowlink: BTreeMap<usize, usize>,
    on_stack: BTreeSet<usize>,
    stack: Vec<usize>,
    sccs: Vec<Vec<usize>>,
}

fn tarjan_visit(v: usize, st: &mut TarjanState<'_>) {
    let v_idx = st.next_idx;
    st.next_idx += 1;
    st.indices.insert(v, v_idx);
    st.lowlink.insert(v, v_idx);
    st.stack.push(v);
    st.on_stack.insert(v);

    if let Some(nbrs) = st.succs.get(&v) {
        for &w in nbrs {
            if !st.indices.contains_key(&w) {
                tarjan_visit(w, st);
                let low_w = st.lowlink[&w];
                let low_v = st.lowlink[&v];
                if low_w < low_v {
                    st.lowlink.insert(v, low_w);
                }
            } else if st.on_stack.contains(&w) {
                let idx_w = st.indices[&w];
                let low_v = st.lowlink[&v];
                if idx_w < low_v {
                    st.lowlink.insert(v, idx_w);
                }
            }
        }
    }

    if st.lowlink[&v] == v_idx {
        let mut scc = Vec::new();
        while let Some(w) = st.stack.pop() {
            st.on_stack.remove(&w);
            scc.push(w);
            if w == v {
                break;
            }
        }
        st.sccs.push(scc);
    }
}

fn intra_scc_topo(
    scc_pcs: &BTreeSet<usize>,
    header_pc: usize,
    succs: &BTreeMap<usize, Vec<usize>>,
) -> Result<Vec<usize>, TvError> {
    let mut indeg: BTreeMap<usize, usize> = scc_pcs.iter().map(|&pc| (pc, 0)).collect();
    let mut dag_succs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in scc_pcs {
        if let Some(nbrs) = succs.get(&u) {
            for &v in nbrs {
                if scc_pcs.contains(&v) && v != header_pc {
                    *indeg.get_mut(&v).expect("in scc") += 1;
                    dag_succs.entry(u).or_default().push(v);
                }
            }
        }
    }
    let mut q: VecDeque<usize> = indeg
        .iter()
        .filter_map(|(&pc, &d)| (d == 0).then_some(pc))
        .collect();
    let mut order = Vec::with_capacity(scc_pcs.len());
    while let Some(u) = q.pop_front() {
        order.push(u);
        if let Some(nbrs) = dag_succs.get(&u) {
            for &v in nbrs {
                let d = indeg.get_mut(&v).expect("in scc");
                *d -= 1;
                if *d == 0 {
                    q.push_back(v);
                }
            }
        }
    }
    if order.len() != scc_pcs.len() {
        return Err(TvError::LoweringStructure(
            "nested cycle inside loop SCC".to_owned(),
        ));
    }
    Ok(order)
}

fn decode_cc_loop_cmp(cc: u8) -> Result<(bool, bool), TvError> {
    match cc & 0xF {
        0x2 => Ok((false, false)),
        0x6 => Ok((true, false)),
        0xC => Ok((false, true)),
        0xE => Ok((true, true)),
        other => Err(TvError::LoweringStructure(format!(
            "unsupported loop back-edge jcc 0x{other:x}"
        ))),
    }
}

fn analyze_phase(
    header_pc: usize,
    scc_pcs: &BTreeSet<usize>,
    insns: &BTreeMap<usize, DecodedInsn>,
    succs: &BTreeMap<usize, Vec<usize>>,
    live_in_gprs: u16,
    live_in_ymms: u16,
) -> Result<LoopPhaseCfg, TvError> {
    let mut exit_set = BTreeSet::new();
    let mut back_srcs = Vec::new();
    let mut written_ymms = 0u16;
    let mut scalar_mov_ymms = 0u16;
    let mut packed_ymms = 0u16;
    for &pc in scc_pcs {
        let (_, _, dy, uy) = insn_def_use(&insns[&pc].op, false);
        written_ymms |= dy;
        match insns[&pc].op {
            X86Op::VexMovGprToXmm { .. } | X86Op::VexMovXmmToGpr { .. } => {
                scalar_mov_ymms |= dy | uy;
            }
            _ => {
                packed_ymms |= dy | uy;
            }
        }
        for &s in &succs[&pc] {
            if !scc_pcs.contains(&s) {
                exit_set.insert(s);
            } else if s == header_pc {
                back_srcs.push(pc);
            }
        }
    }
    if exit_set.is_empty() || back_srcs.is_empty() {
        return Err(TvError::LoweringStructure(format!(
            "phase {header_pc} missing exit or back-edge"
        )));
    }
    let back_pc = back_srcs[0];
    let back_insn = &insns[&back_pc];
    let (is_ule, _is_signed) = match back_insn.op {
        X86Op::Jcc { cc, target } if target == header_pc => decode_cc_loop_cmp(cc)?,
        _ => {
            return Err(TvError::LoweringStructure(format!(
                "phase {header_pc} back-edge at {back_pc} is not Jcc"
            )));
        }
    };
    let mut pcs_sorted: Vec<usize> = scc_pcs.iter().copied().collect();
    pcs_sorted.sort_unstable();
    let pos = pcs_sorted
        .iter()
        .position(|&p| p == back_pc)
        .ok_or_else(|| TvError::LoweringStructure("missing back_pc".to_owned()))?;
    let mut cmp_pair = None;
    for &pc in pcs_sorted[..pos].iter().rev() {
        match insns[&pc].op {
            X86Op::AluRmReg {
                op: X86AluOp::Cmp,
                rm: RmOperand::Reg(lhs),
                reg: rhs,
                width: 64,
            } => {
                cmp_pair = Some((lhs, rhs));
                break;
            }
            X86Op::AluRegRm {
                op: X86AluOp::Cmp,
                reg: lhs,
                rm: RmOperand::Reg(rhs),
                width: 64,
            } => {
                cmp_pair = Some((lhs, rhs));
                break;
            }
            _ => {}
        }
    }
    let (r_i_hw, bound_reg) = cmp_pair.ok_or_else(|| {
        TvError::LoweringStructure(format!("phase {header_pc} missing 64-bit reg cmp"))
    })?;
    let mut hw_step_opt = None;
    for &pc in &pcs_sorted {
        if let X86Op::AluRmImm {
            op: X86AluOp::Add,
            rm: RmOperand::Reg(r),
            imm,
            width: 64,
        } = insns[&pc].op
            && r == r_i_hw
            && imm > 0
        {
            hw_step_opt = Some(imm as u64);
        }
    }
    let hw_step = hw_step_opt.ok_or_else(|| {
        TvError::LoweringStructure(format!("phase {header_pc} missing r_i_hw step"))
    })?;
    let mut mem_scale = 1u8;
    for &pc in &pcs_sorted {
        if let Some(addr) = mem_addr_if_read(&insns[&pc].op)
            && let Some((ir_r, sc)) = addr.index
            && ir_r == r_i_hw
        {
            mem_scale = mem_scale.max(sc);
        }
    }
    Ok(LoopPhaseCfg {
        header_pc,
        exit_pcs: exit_set.into_iter().collect(),
        r_i_hw,
        hw_step,
        bound_reg,
        is_ule,
        mem_scale,
        live_in_gprs: live_in_gprs & !bit(RSP),
        live_in_ymms,
        written_ymms,
        scalar_ymms: scalar_mov_ymms & !packed_ymms,
    })
}

pub(super) fn build_decoded_cfg(
    text: &[u8],
    code_len: usize,
    entry_pc: usize,
    ret_uses_ymm: bool,
) -> Result<DecodedCfg, TvError> {
    let mut insns = BTreeMap::new();
    let mut succs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut queue = VecDeque::new();
    queue.push_back(entry_pc);
    while let Some(pc) = queue.pop_front() {
        if insns.contains_key(&pc) {
            continue;
        }
        if pc >= code_len {
            return Err(TvError::LoweringStructure(format!("pc {pc} >= {code_len}")));
        }
        let insn = decode_insn(text, pc)?;
        let mut s = Vec::new();
        match insn.op {
            X86Op::Jmp { target } => s.push(target),
            X86Op::Jcc { target, .. } => {
                s.push(insn.next_pc);
                if target != insn.next_pc {
                    s.push(target);
                }
            }
            X86Op::Ret => {}
            _ => s.push(insn.next_pc),
        }
        for &t in &s {
            if !insns.contains_key(&t) {
                queue.push_back(t);
            }
        }
        succs.insert(pc, s);
        insns.insert(pc, insn);
    }

    let mut ts = TarjanState {
        succs: &succs,
        next_idx: 0,
        indices: BTreeMap::new(),
        lowlink: BTreeMap::new(),
        on_stack: BTreeSet::new(),
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    let all_pcs: Vec<usize> = insns.keys().copied().collect();
    for pc in all_pcs {
        if !ts.indices.contains_key(&pc) {
            tarjan_visit(pc, &mut ts);
        }
    }
    ts.sccs.reverse();

    let mut preds: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&u, nbrs) in &succs {
        for &v in nbrs {
            preds.entry(v).or_default().push(u);
        }
    }

    let mut topo_rank = BTreeMap::new();
    let mut rank_cursor = 0usize;
    let mut scc_info = Vec::new();
    for scc in &ts.sccs {
        let scc_set: BTreeSet<usize> = scc.iter().copied().collect();
        let is_loop = scc.len() > 1 || succs[&scc[0]].contains(&scc[0]);
        if !is_loop {
            topo_rank.insert(scc[0], rank_cursor);
            rank_cursor += 1;
            continue;
        }
        let entries: Vec<usize> = scc
            .iter()
            .copied()
            .filter(|&pc| {
                pc == entry_pc
                    || preds
                        .get(&pc)
                        .is_some_and(|ps| ps.iter().any(|p| !scc_set.contains(p)))
            })
            .collect();
        if entries.len() != 1 {
            return Err(TvError::LoweringStructure(format!(
                "irreducible loop SCC entries {entries:?}"
            )));
        }
        let header_pc = entries[0];
        let order = intra_scc_topo(&scc_set, header_pc, &succs)?;
        for pc in order {
            topo_rank.insert(pc, rank_cursor);
            rank_cursor += 1;
        }
        scc_info.push((header_pc, scc_set));
    }

    // Backward liveness fixpoint
    let mut live_in: BTreeMap<usize, (u16, u16)> = insns.keys().map(|&pc| (pc, (0, 0))).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for (&pc, insn) in insns.iter().rev() {
            let (mut out_g, mut out_y) = (0u16, 0u16);
            for &s in &succs[&pc] {
                let (sg, sy) = live_in[&s];
                out_g |= sg;
                out_y |= sy;
            }
            let (dg, ug, dy, uy) = insn_def_use(&insn.op, ret_uses_ymm);
            let in_g = ug | (out_g & !dg);
            let in_y = uy | (out_y & !dy);
            let cur = live_in.get_mut(&pc).expect("pc");
            if *cur != (in_g, in_y) {
                *cur = (in_g, in_y);
                changed = true;
            }
        }
    }

    let mut phases = Vec::with_capacity(scc_info.len());
    let mut written_ymms_any_loop = 0u16;
    for (header_pc, scc_set) in &scc_info {
        let (lg, ly) = live_in[header_pc];
        let p = analyze_phase(*header_pc, scc_set, &insns, &succs, lg, ly)?;
        written_ymms_any_loop |= p.written_ymms;
        phases.push(p);
    }

    let bfs_headers = |adj: &BTreeMap<usize, Vec<usize>>| -> BTreeSet<usize> {
        let mut seen = BTreeSet::new();
        let mut q = VecDeque::new();
        for p in &phases {
            if seen.insert(p.header_pc) {
                q.push_back(p.header_pc);
            }
        }
        while let Some(u) = q.pop_front() {
            if let Some(nbrs) = adj.get(&u) {
                for &v in nbrs {
                    if seen.insert(v) {
                        q.push_back(v);
                    }
                }
            }
        }
        seen
    };
    let reach_from_header = bfs_headers(&succs);
    let can_reach_header = bfs_headers(&preds);
    let mut written_gprs_any_phase = 0u16;
    for pc in reach_from_header.intersection(&can_reach_header) {
        let (dg, _, _, _) = insn_def_use(&insns[pc].op, ret_uses_ymm);
        written_gprs_any_phase |= dg;
    }

    let mut has_cold_back_jump = false;
    for (&u, nbrs) in &succs {
        let in_loop = scc_info.iter().any(|(_, s)| s.contains(&u));
        if !in_loop {
            for &v in nbrs {
                if v <= u {
                    has_cold_back_jump = true;
                }
            }
        }
    }

    Ok(DecodedCfg {
        insns,
        topo_rank,
        phases,
        written_gprs_any_phase,
        written_ymms_any_loop,
        has_cold_back_jump,
    })
}

pub(super) struct TopoDagResult {
    pub stopped: BTreeMap<usize, Vec<(String, LocalState, usize)>>,
    pub ret_arms: Vec<(String, LocalState, usize)>,
    pub trap_conds: Vec<String>,
}

/// Executes symbolic x86 DAG in topological order `(topo_rank[pc], pc)`, tracking acyclic `r_i` step deltas.
pub(super) fn exec_dag_topo_with_delta(
    b: &mut SmtBuilder,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    cfg: &DecodedCfg,
    start_pc: usize,
    init: LocalState,
    stop_pcs: &BTreeSet<usize>,
    allowed_back_pc: Option<usize>,
    track_ri: Option<(u8, usize)>,
    prefix: &str,
) -> Result<TopoDagResult, TvError> {
    let start_rank = cfg.topo_rank[&start_pc];
    let mut worklist: BTreeMap<(usize, usize), Vec<(String, LocalState, usize)>> = BTreeMap::new();
    worklist.insert((start_rank, start_pc), vec![("true".to_owned(), init, 0)]);
    let (mut stopped, mut ret_arms, mut trap_conds, mut steps) = (
        BTreeMap::<usize, Vec<(String, LocalState, usize)>>::new(),
        Vec::new(),
        Vec::new(),
        0usize,
    );
    while let Some(((rank, pc), all_arms)) = worklist.pop_first() {
        if stop_pcs.contains(&pc) && (steps > 0 || pc != start_pc) {
            stopped.entry(pc).or_default().extend(all_arms);
            continue;
        }
        let mut by_delta: BTreeMap<usize, Vec<(String, LocalState)>> = BTreeMap::new();
        for (c, s, d) in all_arms {
            by_delta.entry(d).or_default().push((c, s));
        }
        for (arm_delta, arms) in by_delta {
            steps += 1;
            if steps > MAX_TOPO_DAG_STEPS {
                return Err(TvError::LoweringStructure("topo DAG step limit".to_owned()));
            }
            let mut st = LocalState::merge_arms(b, &format!("{prefix}_j{steps}"), &arms)?;
            let pcond = if arms.len() == 1 {
                arms[0].0.clone()
            } else {
                let cs: Vec<String> = arms.iter().map(|(c, _)| c.clone()).collect();
                b.define_bool(&format!("{prefix}_pc{steps}"), &smt_or(&cs))
            };
            let insn = cfg
                .insns
                .get(&pc)
                .ok_or_else(|| TvError::LoweringStructure(format!("unindexed pc {pc}")))?;
            let mut next_delta = arm_delta;
            if let Some((ri_reg, scale)) = track_ri
                && allowed_back_pc.is_none()
                && let X86Op::AluRmImm {
                    op: X86AluOp::Add,
                    rm: RmOperand::Reg(r),
                    imm,
                    width: 64,
                } = insn.op
                && r == ri_reg
                && imm > 0
                && imm <= 128
            {
                next_delta += (imm as usize) * scale;
            }
            let tag = format!("{prefix}_s{steps}");
            let mut push_tgt =
                |tgt: usize, cond: String, state: LocalState, d: usize| -> Result<(), TvError> {
                    if stop_pcs.contains(&tgt) {
                        stopped.entry(tgt).or_default().push((cond, state, d));
                        return Ok(());
                    }
                    let tgt_rank = *cfg
                        .topo_rank
                        .get(&tgt)
                        .ok_or_else(|| TvError::LoweringStructure(format!("unranked tgt {tgt}")))?;
                    if tgt_rank <= rank && allowed_back_pc != Some(tgt) {
                        return Err(TvError::LoweringStructure(format!(
                            "unexpected back-edge {pc}->{tgt}"
                        )));
                    }
                    worklist
                        .entry((tgt_rank, tgt))
                        .or_default()
                        .push((cond, state, d));
                    Ok(())
                };
            match step_decoded_insn(b, &mut st, ir, text, code_len, insn, &tag)? {
                StepOutcome::Next(nxt) | StepOutcome::Jmp(nxt) => {
                    push_tgt(nxt, pcond, st, next_delta)?
                }
                StepOutcome::Ret => ret_arms.push((pcond, st, next_delta)),
                StepOutcome::Trap => trap_conds.push(pcond),
                StepOutcome::Branch { cond, taken, fall } => {
                    let tk = b.define_bool(
                        &format!("{tag}_tk"),
                        &if pcond == "true" {
                            cond.clone()
                        } else {
                            smt_and(&[pcond.clone(), cond.clone()])
                        },
                    );
                    let fl = b.define_bool(
                        &format!("{tag}_fl"),
                        &if pcond == "true" {
                            smt_not(&cond)
                        } else {
                            smt_and(&[pcond, smt_not(&cond)])
                        },
                    );
                    push_tgt(fall, fl, st.clone(), next_delta)?;
                    push_tgt(taken, tk, st, next_delta)?;
                }
            }
        }
    }
    Ok(TopoDagResult {
        stopped,
        ret_arms,
        trap_conds,
    })
}

/// Executes symbolic x86 DAG in topological order `(topo_rank[pc], pc)` up to `stop_pcs` or `Ret`.
pub(super) fn exec_dag_topo(
    b: &mut SmtBuilder,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    cfg: &DecodedCfg,
    start_pc: usize,
    init: LocalState,
    stop_pcs: &BTreeSet<usize>,
    allowed_back_pc: Option<usize>,
    prefix: &str,
) -> Result<ExecDagResult, TvError> {
    let r = exec_dag_topo_with_delta(
        b,
        ir,
        text,
        code_len,
        cfg,
        start_pc,
        init,
        stop_pcs,
        allowed_back_pc,
        None,
        prefix,
    )?;
    Ok(ExecDagResult {
        stopped: r
            .stopped
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().map(|(c, s, _)| (c, s)).collect()))
            .collect(),
        ret_arms: r.ret_arms.into_iter().map(|(c, s, _)| (c, s)).collect(),
        trap_conds: r.trap_conds,
    })
}
