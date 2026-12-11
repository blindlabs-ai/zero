use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, EquivWitness, Function};

use crate::tv::rvsdg_bv::{SharedBvInputs, StoreSlots};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bveq, bvne, extract, smt_and, smt_ite, smt_not, smt_or,
    zero_extend,
};

use super::X86_ABI_ARGS;
use super::decode_evex;

#[derive(Clone, Debug)]
pub(crate) struct RegVal {
    pub bv: String,
    pub concrete: Option<u64>,
    pub ptr: Option<(usize, i64)>,
    pub stack_off: Option<i64>,
}

impl RegVal {
    pub(crate) fn sym(bv: String) -> Self {
        Self {
            bv,
            concrete: None,
            ptr: None,
            stack_off: None,
        }
    }

    pub(crate) fn val(bv: String, concrete: Option<u64>, ptr: Option<(usize, i64)>) -> Self {
        Self {
            bv,
            concrete,
            ptr,
            stack_off: None,
        }
    }

    pub(crate) fn imm(builder: &mut SmtBuilder, tag: &str, v: u64) -> Self {
        Self {
            bv: builder.define_bv(tag, 64, &bv_u64(v, 64)),
            concrete: Some(v),
            ptr: None,
            stack_off: None,
        }
    }

    pub(crate) fn ptr_val(bv: String, buf_id: usize, byte_off: i64, concrete: Option<u64>) -> Self {
        Self {
            bv,
            concrete,
            ptr: Some((buf_id, byte_off)),
            stack_off: None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct FlagsState {
    pub zf: String,
    pub sf: String,
    pub cf: String,
    pub of: String,
    pub conc_zf: Option<bool>,
    pub conc_sf: Option<bool>,
    pub conc_cf: Option<bool>,
    pub conc_of: Option<bool>,
}

impl FlagsState {
    pub(crate) fn initial() -> Self {
        Self {
            zf: "false".to_owned(),
            sf: "false".to_owned(),
            cf: "false".to_owned(),
            of: "false".to_owned(),
            conc_zf: None,
            conc_sf: None,
            conc_cf: None,
            conc_of: None,
        }
    }

    pub(crate) fn eval_cc(&self, cc: u8) -> (String, Option<bool>) {
        let sym = match cc & 0xF {
            0x0 => self.of.clone(),
            0x1 => smt_not(&self.of),
            0x2 => self.cf.clone(),
            0x3 => smt_not(&self.cf),
            0x4 => self.zf.clone(),
            0x5 => smt_not(&self.zf),
            0x6 => smt_or(&[self.cf.clone(), self.zf.clone()]),
            0x7 => smt_not(&smt_or(&[self.cf.clone(), self.zf.clone()])),
            0x8 => self.sf.clone(),
            0x9 => smt_not(&self.sf),
            0xA => smt_and(&[self.zf.clone(), self.cf.clone()]),
            0xB => smt_not(&smt_and(&[self.zf.clone(), self.cf.clone()])),
            0xC => bvne(&self.sf, &self.of),
            0xD => bveq(&self.sf, &self.of),
            0xE => smt_or(&[self.zf.clone(), bvne(&self.sf, &self.of)]),
            _ => smt_and(&[smt_not(&self.zf), bveq(&self.sf, &self.of)]),
        };
        let conc = (|| match cc & 0xF {
            0x0 => self.conc_of,
            0x1 => self.conc_of.map(|v| !v),
            0x2 => self.conc_cf,
            0x3 => self.conc_cf.map(|v| !v),
            0x4 => self.conc_zf,
            0x5 => self.conc_zf.map(|v| !v),
            0x6 => Some(self.conc_cf? || self.conc_zf?),
            0x7 => Some(!(self.conc_cf? || self.conc_zf?)),
            0x8 => self.conc_sf,
            0x9 => self.conc_sf.map(|v| !v),
            0xA => Some(self.conc_zf? && self.conc_cf?),
            0xB => Some(!(self.conc_zf? && self.conc_cf?)),
            0xC => Some(self.conc_sf? != self.conc_of?),
            0xD => Some(self.conc_sf? == self.conc_of?),
            0xE => Some(self.conc_zf? || (self.conc_sf? != self.conc_of?)),
            _ => Some(!self.conc_zf? && (self.conc_sf? == self.conc_of?)),
        })();
        (sym, conc)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ExecState {
    pub regs: [RegVal; 16],
    pub ymms: [String; 16],
    pub zmms: BTreeMap<u8, String>,
    pub flags: FlagsState,
    pub rsp_off: i64,
    pub stack: BTreeMap<i64, RegVal>,
    pub vec_stack: BTreeMap<i64, String>,
    pub mems: Vec<String>,
    pub store_slots: StoreSlots,
    pub back_edge_counts: BTreeMap<usize, usize>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MemAddr {
    pub base: Option<u8>,
    pub index: Option<(u8, u8)>,
    pub disp: i32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum RmOperand {
    Reg(u8),
    Mem(MemAddr),
    RipConst { target_pc: usize },
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum X86AluOp {
    Add,
    Or,
    And,
    Sub,
    Sbb,
    Xor,
    Cmp,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ShiftOp {
    Shl,
    Shr,
    Ushr,
}

/// Vector ALU operation kind decoded from VEX instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecAluKind {
    Add,
    Sub,
    MulLow,
    MulUdq,
    MulAddWd,
    And,
    AndNot,
    Or,
    Xor,
    MinSigned,
    MaxSigned,
    MinUnsigned,
    MaxUnsigned,
    CmpEq,
    CmpGtSigned,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum X86Op {
    Nop,
    Vzeroupper {
        zero_all: bool,
    },
    Ret,
    Push(u8),
    Pop(u8),
    MovImm {
        dst: u8,
        imm: i64,
        width64: bool,
    },
    MovRmImm32 {
        rm: RmOperand,
        imm: i32,
        width64: bool,
    },
    MovRmReg {
        rm: RmOperand,
        reg: u8,
        bytes: u8,
    },
    MovRegRm {
        reg: u8,
        rm: RmOperand,
        bytes: u8,
        signed: bool,
    },
    Lea {
        reg: u8,
        addr: MemAddr,
        width: u16,
    },
    AluRmReg {
        op: X86AluOp,
        rm: RmOperand,
        reg: u8,
        width: u16,
    },
    AluRegRm {
        op: X86AluOp,
        reg: u8,
        rm: RmOperand,
        width: u16,
    },
    AluRmImm {
        op: X86AluOp,
        rm: RmOperand,
        imm: i64,
        width: u16,
    },
    TestRmReg {
        rm: RmOperand,
        reg: u8,
        width: u16,
    },
    TestRmImm {
        rm: RmOperand,
        imm: i32,
        width: u16,
    },
    ShiftImm {
        op: ShiftOp,
        rm: RmOperand,
        imm: u8,
        width: u16,
    },
    ShiftCl {
        op: ShiftOp,
        rm: RmOperand,
        width: u16,
    },
    ShrdImm {
        rm: RmOperand,
        reg: u8,
        imm: u8,
        width: u16,
    },
    ShrdCl {
        rm: RmOperand,
        reg: u8,
        width: u16,
    },
    Leave,
    Not {
        rm: RmOperand,
        width: u16,
    },
    Neg {
        rm: RmOperand,
        width: u16,
    },
    MulU64 {
        rm: RmOperand,
    },
    ImulI64 {
        rm: RmOperand,
    },
    DivU64 {
        rm: RmOperand,
    },
    IdivI64 {
        rm: RmOperand,
    },
    Cqo,
    Imul2 {
        reg: u8,
        rm: RmOperand,
        width: u16,
    },
    Imul3 {
        reg: u8,
        rm: RmOperand,
        imm: i32,
        width: u16,
    },
    Cmovcc {
        cc: u8,
        reg: u8,
        rm: RmOperand,
        width: u16,
    },
    Setcc {
        cc: u8,
        rm: RmOperand,
    },
    Popcnt {
        reg: u8,
        rm: RmOperand,
        width: u16,
    },
    Tzcnt {
        reg: u8,
        rm: RmOperand,
        width: u16,
    },
    Lzcnt {
        reg: u8,
        rm: RmOperand,
        width: u16,
    },
    Jmp {
        target: usize,
    },
    Jcc {
        cc: u8,
        target: usize,
    },
    VexMovGprToXmm {
        dst: u8,
        rm: RmOperand,
        bytes: u8,
    },
    VexMovXmmToGpr {
        src: u8,
        rm: RmOperand,
        bytes: u8,
    },
    VexLoad {
        dst: u8,
        rm: RmOperand,
        bytes: u8,
    },
    VexStore {
        src: u8,
        rm: RmOperand,
        bytes: u8,
    },
    VexBroadcast {
        dst: u8,
        rm: RmOperand,
        lane_bits: u8,
        l: u8,
    },
    VexExtend {
        dst: u8,
        rm: RmOperand,
        src_bits: u8,
        dst_bits: u8,
        signed: bool,
        l: u8,
    },
    VexVecAlu {
        kind: VecAluKind,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        lane_bits: u8,
        l: u8,
    },
    VexVecAbs {
        dst: u8,
        rm: RmOperand,
        lane_bits: u8,
        l: u8,
    },
    VexVecShiftImm {
        op: ShiftOp,
        dst: u8,
        src: u8,
        lane_bits: u8,
        imm: u8,
        l: u8,
    },
    VexVecPack {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        src_ty: ElemTy,
        dst_ty: ElemTy,
        saturating: bool,
        l: u8,
    },
    VexPshufd {
        dst: u8,
        rm: RmOperand,
        imm: u8,
        l: u8,
    },
    VexVpermq {
        dst: u8,
        rm: RmOperand,
        imm: u8,
    },
    VexVpblendvb {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        mask_reg: u8,
        l: u8,
    },
    VexVblendvps {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        mask_reg: u8,
        l: u8,
    },
    VexVpblendd {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        imm: u8,
        l: u8,
    },
    VexVpblendw {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        imm: u8,
        l: u8,
    },
    VexUnpack {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        lane_bits: u8,
        high: bool,
        l: u8,
    },
    VexPshufb {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        l: u8,
    },
    VexVarShift {
        op: ShiftOp,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        lane_bits: u8,
        l: u8,
    },
    VexPextr {
        src: u8,
        rm: RmOperand,
        imm: u8,
        bytes: u8,
    },
    VexPinsr {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        imm: u8,
        bytes: u8,
    },
    VexInsertI128 {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        imm: u8,
    },
    VexExtractI128 {
        src: u8,
        rm: RmOperand,
        imm: u8,
    },
    VexPerm2I128 {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        imm: u8,
    },
    VexPmovmskb {
        dst: u8,
        src: u8,
        l: u8,
    },
    VexPsadbw {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        l: u8,
    },
    VexFp(crate::tv::smt2_fp_mem::VexFpOp),
    Evex(decode_evex::EvexOp),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VexPrefix {
    pub r: u8,
    pub x: u8,
    pub b: u8,
    pub map: u8,
    pub w: u8,
    pub vvvv: u8,
    pub l: u8,
    pub pp: u8,
}

pub(crate) struct DecodedInsn {
    pub op: X86Op,
    pub next_pc: usize,
}

pub(crate) struct StepCtx<'a> {
    pub builder: &'a mut SmtBuilder,
    pub ir: &'a Function,
    pub inputs: &'a SharedBvInputs,
    pub worklist: &'a mut BTreeMap<usize, Vec<(String, ExecState)>>,
    pub trap_conds: &'a mut Vec<String>,
    pub path_cond: String,
    pub next_pc: usize,
    pub code_bytes: &'a [u8],
    pub code_len: usize,
    pub tag: String,
}

impl StepCtx<'_> {
    pub(crate) fn push_next(&mut self, state: ExecState) {
        self.worklist
            .entry(self.next_pc)
            .or_default()
            .push((self.path_cond.clone(), state));
    }

    pub(crate) fn push_trap(&mut self) {
        self.trap_conds.push(self.path_cond.clone());
    }
}

fn merge_ite(arms: &[(String, ExecState)], get: impl Fn(&ExecState) -> String) -> Option<String> {
    let base = get(&arms[0].1);
    if arms[1..].iter().all(|(_, s)| get(s) == base) {
        return None;
    }
    let mut expr = get(&arms.last().unwrap().1);
    for (cond, st) in arms[..arms.len() - 1].iter().rev() {
        expr = smt_ite(cond, &get(st), &expr);
    }
    Some(expr)
}

fn merge_opt<T: Copy + PartialEq>(
    arms: &[(String, ExecState)],
    get: impl Fn(&ExecState) -> Option<T>,
) -> Option<T> {
    let base = get(&arms[0].1);
    arms[1..]
        .iter()
        .all(|(_, s)| get(s) == base)
        .then_some(base)
        .flatten()
}

fn merge_reg_val(
    builder: &mut SmtBuilder,
    arms: &[(String, ExecState)],
    tag: &str,
    get: impl Fn(&ExecState) -> &RegVal,
) -> RegVal {
    let base = get(&arms[0].1);
    let bv = match merge_ite(arms, |s| get(s).bv.clone()) {
        Some(expr) => builder.define_bv(tag, 64, &expr),
        None => base.bv.clone(),
    };
    RegVal {
        bv,
        concrete: merge_opt(arms, |s| get(s).concrete),
        ptr: merge_opt(arms, |s| get(s).ptr),
        stack_off: merge_opt(arms, |s| get(s).stack_off),
    }
}

fn off_tag(off: i64) -> String {
    if off < 0 {
        format!("n{}", -off)
    } else {
        format!("p{off}")
    }
}

pub(crate) fn merge_exec_states(
    builder: &mut SmtBuilder,
    prefix: &str,
    arms: &[(String, ExecState)],
) -> Result<ExecState, TvError> {
    if arms.len() == 1 {
        return Ok(arms[0].1.clone());
    }
    let first = &arms[0].1;
    if !arms.iter().all(|(_, s)| s.rsp_off == first.rsp_off) {
        return Err(TvError::LoweringStructure(format!(
            "inconsistent rsp_off across control-flow join (base={})",
            first.rsp_off
        )));
    }
    let regs = std::array::from_fn(|r| {
        merge_reg_val(builder, arms, &format!("{prefix}_mg_r{r}"), |s| &s.regs[r])
    });
    let mb = |g: fn(&FlagsState) -> &str| {
        merge_ite(arms, |s| g(&s.flags).to_owned()).unwrap_or_else(|| g(&first.flags).to_owned())
    };
    let flags = FlagsState {
        zf: mb(|f| &f.zf),
        sf: mb(|f| &f.sf),
        cf: mb(|f| &f.cf),
        of: mb(|f| &f.of),
        conc_zf: merge_opt(arms, |s| s.flags.conc_zf),
        conc_sf: merge_opt(arms, |s| s.flags.conc_sf),
        conc_cf: merge_opt(arms, |s| s.flags.conc_cf),
        conc_of: merge_opt(arms, |s| s.flags.conc_of),
    };
    let mems = (0..first.mems.len())
        .map(|i| match merge_ite(arms, |s| s.mems[i].clone()) {
            Some(e) => builder.define_array(&format!("{prefix}_mg_m{i}"), &e),
            None => first.mems[i].clone(),
        })
        .collect();
    let mut store_slots = first.store_slots.clone();
    for (_, st) in &arms[1..] {
        store_slots.merge_from(&st.store_slots);
    }
    let ymms = std::array::from_fn(|r| match merge_ite(arms, |s| s.ymms[r].clone()) {
        Some(e) => builder.define_bv(&format!("{prefix}_mg_ymm{r}"), 256, &e),
        None => first.ymms[r].clone(),
    });
    let mut stack = BTreeMap::new();
    for &off in first.stack.keys() {
        if arms.iter().all(|(_, s)| s.stack.contains_key(&off)) {
            let tag = format!("{prefix}_mg_stk_{}", off_tag(off));
            stack.insert(off, merge_reg_val(builder, arms, &tag, |s| &s.stack[&off]));
        }
    }
    let mut vec_stack = BTreeMap::new();
    for (&off, first_ymm) in &first.vec_stack {
        if arms.iter().all(|(_, s)| s.vec_stack.contains_key(&off)) {
            let bv = match merge_ite(arms, |s| s.vec_stack[&off].clone()) {
                Some(e) => {
                    builder.define_bv(&format!("{prefix}_mg_vstk_{}", off_tag(off)), 256, &e)
                }
                None => first_ymm.clone(),
            };
            vec_stack.insert(off, bv);
        }
    }
    let all_zmms: BTreeSet<u8> = arms
        .iter()
        .flat_map(|(_, s)| s.zmms.keys().copied())
        .collect();
    let mut zmms = BTreeMap::new();
    for zreg in all_zmms {
        let zv = |st: &ExecState| {
            st.zmms.get(&zreg).cloned().unwrap_or_else(|| {
                if zreg < 16 {
                    zero_extend(256, &st.ymms[usize::from(zreg)])
                } else {
                    bv_u64(0, 512)
                }
            })
        };
        let v = match merge_ite(arms, zv) {
            Some(e) => builder.define_bv(&format!("{prefix}_mg_zmm{zreg}"), 512, &e),
            None => zv(first),
        };
        zmms.insert(zreg, v);
    }
    let mut back_edge_counts = first.back_edge_counts.clone();
    for (_, st) in &arms[1..] {
        for (&target, &cnt) in &st.back_edge_counts {
            let entry = back_edge_counts.entry(target).or_insert(0);
            if cnt > *entry {
                *entry = cnt;
            }
        }
    }
    Ok(ExecState {
        regs,
        ymms,
        zmms,
        flags,
        rsp_off: first.rsp_off,
        stack,
        vec_stack,
        mems,
        store_slots,
        back_edge_counts,
    })
}

pub(crate) fn init_exec_state(
    builder: &mut SmtBuilder,
    ir: &Function,
    equiv: &EquivWitness,
    inputs: &SharedBvInputs,
) -> Result<ExecState, TvError> {
    if ir.nodes.iter().any(|n| n.ty == ElemTy::F32) || ir.return_tys.contains(&ElemTy::F32) {
        builder.mark_uses_fp();
    }
    let mut regs_vec = Vec::with_capacity(16);
    for r in 0..16 {
        let sym = builder.declare_bv(&format!("byte_init_r{r}"), 64);
        regs_vec.push(RegVal::sym(sym));
    }

    let mut stack: BTreeMap<i64, RegVal> = BTreeMap::new();
    let place_abi_arg =
        |abi_idx: usize, rv: RegVal, regs_vec: &mut [RegVal], stack: &mut BTreeMap<i64, RegVal>| {
            if let Some(&abi_r) = X86_ABI_ARGS.get(abi_idx) {
                regs_vec[usize::from(abi_r)] = rv;
            } else {
                let off = 8 + 8 * i64::try_from(abi_idx - X86_ABI_ARGS.len()).unwrap_or(0);
                stack.insert(off, rv);
            }
        };

    let mut abi_idx = 0usize;
    for b_id in 0..ir.bufs.len() {
        let uses_buf =
            equiv.reg_map.buf_regs.is_empty() || equiv.reg_map.buf_regs.contains_key(&(b_id as u8));
        if uses_buf {
            let base_addr = 0x0000_0000_0040_1000u64 + (b_id as u64) * 0x10000u64;
            let ptr_bv =
                builder.define_bv(&format!("byte_buf_ptr_{b_id}"), 64, &bv_u64(base_addr, 64));
            place_abi_arg(
                abi_idx,
                RegVal::ptr_val(ptr_bv, b_id, 0, Some(base_addr)),
                &mut regs_vec,
                &mut stack,
            );
            abi_idx += 1;
        }
        if ir.bufs[b_id].known_len().is_none() {
            let len_bv =
                inputs.buf_lens.get(b_id).cloned().ok_or_else(|| {
                    TvError::InvalidIr(format!("missing buf_len for buffer {b_id}"))
                })?;
            place_abi_arg(abi_idx, RegVal::sym(len_bv), &mut regs_vec, &mut stack);
            abi_idx += 1;
        }
    }

    let mut ymms: [String; 16] =
        std::array::from_fn(|r| builder.declare_bv(&format!("byte_init_ymm{r}"), 256));
    let root = &ir.regions[ir.root_region];
    let (mut s_idx, mut xmm_idx) = (0usize, 0usize);
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &ir.nodes[arg_id];
        let is_buf = ir.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
        if is_buf {
            continue;
        }
        let sym = inputs
            .scalar_args
            .get(s_idx)
            .cloned()
            .ok_or_else(|| TvError::InvalidIr("missing scalar input".to_owned()))?;
        if node.ty == ElemTy::F32 {
            if xmm_idx >= 8 {
                return Err(TvError::UnsupportedIr(
                    "more than 8 scalar f32 arguments unsupported".to_owned(),
                ));
            }
            ymms[xmm_idx] = builder.define_bv(
                &format!("byte_init_xmm{xmm_idx}"),
                256,
                &zero_extend(224, &extract(31, 0, &sym)),
            );
            xmm_idx += 1;
            s_idx += 1;
            continue;
        }
        let mut dom = node.ty.natural_domain();
        if let Some(p) = ir.params.get(idx) {
            dom = dom.meet(p.domain);
        }
        if let Some(hint) = node.domain_hint {
            dom = dom.meet(hint);
        }
        let conc = if dom.lo == dom.hi && !dom.is_empty() {
            Some(dom.lo as u64)
        } else {
            None
        };
        place_abi_arg(
            abi_idx,
            RegVal::val(sym, conc, None),
            &mut regs_vec,
            &mut stack,
        );
        abi_idx += 1;
        s_idx += 1;
    }

    let regs: [RegVal; 16] = regs_vec.try_into().expect("16 GPRs");
    Ok(ExecState {
        regs,
        ymms,
        zmms: BTreeMap::new(),
        flags: FlagsState::initial(),
        rsp_off: 0,
        stack,
        vec_stack: BTreeMap::new(),
        mems: inputs.initial_mems.clone(),
        store_slots: StoreSlots::new(ir.bufs.len()),
        back_edge_counts: BTreeMap::new(),
    })
}

pub(crate) fn step_non_cf_op(
    ctx: &mut StepCtx<'_>,
    state: ExecState,
    op: X86Op,
) -> Result<(), TvError> {
    if let X86Op::Evex(evex_op) = op {
        decode_evex::step_evex(evex_op, state, ctx)?;
    } else if let X86Op::VexFp(fp_op) = op {
        decode_vex::exec_vex_fp_op(ctx, state, fp_op)?;
    } else if super::vex::is_vex_op(&op) {
        let prev_ymms = state.ymms.clone();
        let next_pc = ctx.next_pc;
        let prev_len = ctx.worklist.get(&next_pc).map_or(0, Vec::len);
        let written_zmm = super::vex::vex_written_reg(&op);
        let is_vzero = matches!(op, X86Op::Vzeroupper { .. });
        super::vex::exec_vex_op(ctx, state, op)?;
        if let Some(entries) = ctx.worklist.get_mut(&next_pc) {
            for (_, st) in &mut entries[prev_len..] {
                if is_vzero {
                    st.zmms.retain(|&reg, _| reg >= 16);
                } else {
                    for r in 0u8..16 {
                        if st.ymms[usize::from(r)] != prev_ymms[usize::from(r)]
                            || written_zmm == Some(r)
                        {
                            st.zmms.remove(&r);
                        }
                    }
                }
            }
        }
    } else {
        super::scalar::exec_scalar_op(ctx, state, op)?;
    }
    Ok(())
}

use super::decode_vex;
