//! Pure-`QF_BV` state, buffer/register addressing, and scalar ALU helpers for step bisimulation.

use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvadd, bvand, bvashr, bveq, bvlshr, bvne, bvor, bvshl, bvsub,
    bvule, bvult, bvxor, concat, extract, sign_extend, smt_and, smt_ite, smt_not, smt_or,
    zero_extend,
};
use crate::tv::x86_decode::mem::{concat_le_lanes, extend_to_ymm256, extract_w, zext_to_64};
use crate::tv::x86_decode::{MemAddr, RmOperand, ShiftOp, X86AluOp};

/// Symbolic pointer provenance inside a single straight-line loop step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtrRegion {
    InBuf(i64),
    ExtraInBuf(usize, i64),
    OutBuf(i64),
    ConstBuf(usize, i64),
}

/// Pure-`QF_BV` machine state for symbolic 1-step bisimulation (zero arrays).
#[derive(Clone, Debug)]
pub struct BisimState {
    pub regs: [String; 16],
    pub conc_regs: [Option<u64>; 16],
    pub ptrs: [Option<PtrRegion>; 16],
    pub ymms: [String; 16],
    pub zf: String,
    pub sf: String,
    pub cf: String,
    pub of: String,
    pub in_bytes: Vec<String>,
    pub extra_in_bytes: Vec<Vec<String>>,
    pub out_bytes: Vec<Option<String>>,
    pub const_bufs: Vec<Vec<u8>>,
}

impl BisimState {
    /// Creates an initial symbolic `QF_BV` state with unconstrained GPRs/YMMs.
    pub fn new(
        builder: &mut SmtBuilder,
        in_bytes: Vec<String>,
        out_bytes_len: usize,
        const_bufs: Vec<Vec<u8>>,
    ) -> Self {
        let regs = std::array::from_fn(|r| builder.declare_bv(&format!("bs_r{r}"), 64));
        let ymms = std::array::from_fn(|r| builder.declare_bv(&format!("bs_ymm{r}"), 256));
        Self {
            regs,
            conc_regs: [None; 16],
            ptrs: [None; 16],
            ymms,
            zf: "false".to_owned(),
            sf: "false".to_owned(),
            cf: "false".to_owned(),
            of: "false".to_owned(),
            in_bytes,
            extra_in_bytes: Vec::new(),
            out_bytes: vec![None; out_bytes_len],
            const_bufs,
        }
    }
}

pub(crate) fn width_bytes(width: u16) -> u8 {
    match width {
        8 => 1,
        16 => 2,
        32 => 4,
        _ => 8,
    }
}

pub(crate) fn shift_ptr(ptr: PtrRegion, delta: i64) -> PtrRegion {
    match ptr {
        PtrRegion::InBuf(off) => PtrRegion::InBuf(off + delta),
        PtrRegion::ExtraInBuf(id, off) => PtrRegion::ExtraInBuf(id, off + delta),
        PtrRegion::OutBuf(off) => PtrRegion::OutBuf(off + delta),
        PtrRegion::ConstBuf(id, off) => PtrRegion::ConstBuf(id, off + delta),
    }
}

fn resolve_mem_region(state: &BisimState, addr: MemAddr) -> Result<PtrRegion, TvError> {
    let base_r = addr.base.ok_or_else(|| {
        TvError::LoweringStructure("memory operand missing base register in bisim".to_owned())
    })?;
    let base_ptr = state.ptrs[usize::from(base_r)].ok_or_else(|| {
        TvError::LoweringStructure(format!("memory access through non-buffer GPR r{base_r}"))
    })?;
    let idx_off = if let Some((idx_r, scale)) = addr.index {
        let idx_val = state.conc_regs[usize::from(idx_r)].ok_or_else(|| {
            TvError::UnsupportedIr(format!(
                "symbolic SIB index register r{idx_r} disallowed in straight-line step bisimulation"
            ))
        })?;
        i64::try_from(idx_val)
            .ok()
            .and_then(|v| v.checked_mul(i64::from(scale)))
            .ok_or_else(|| TvError::LoweringStructure("SIB index offset overflow".to_owned()))?
    } else {
        0
    };
    let total_disp = i64::from(addr.disp)
        .checked_add(idx_off)
        .ok_or_else(|| TvError::LoweringStructure("SIB total displacement overflow".to_owned()))?;
    Ok(shift_ptr(base_ptr, total_disp))
}

fn check_slice_bounds(off: i64, len: usize, limit: usize, label: &str) -> Result<usize, TvError> {
    let start = usize::try_from(off)
        .map_err(|_| TvError::LoweringStructure(format!("negative {label} offset {off}")))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| TvError::LoweringStructure(format!("{label} offset overflow")))?;
    if end > limit {
        return Err(TvError::LoweringStructure(format!(
            "OOB {label} access [{start}..{end}) beyond {limit} bytes"
        )));
    }
    Ok(start)
}

pub(crate) fn read_buf_bytes(
    state: &BisimState,
    addr: MemAddr,
    len: usize,
) -> Result<Vec<String>, TvError> {
    match resolve_mem_region(state, addr)? {
        PtrRegion::InBuf(off) => {
            let start = check_slice_bounds(off, len, state.in_bytes.len(), "in-buf")?;
            Ok(state.in_bytes[start..start + len].to_vec())
        }
        PtrRegion::ExtraInBuf(id, off) => {
            let buf = state.extra_in_bytes.get(id).ok_or_else(|| {
                TvError::LoweringStructure(format!("invalid extra in-buf id {id}"))
            })?;
            let start = check_slice_bounds(off, len, buf.len(), "extra-in-buf")?;
            Ok(buf[start..start + len].to_vec())
        }
        PtrRegion::ConstBuf(id, off) => {
            let buf = state.const_bufs.get(id).ok_or_else(|| {
                TvError::LoweringStructure(format!("invalid const buffer id {id}"))
            })?;
            let start = check_slice_bounds(off, len, buf.len(), "const-buf")?;
            Ok(buf[start..start + len]
                .iter()
                .map(|&b| bv_u64(u64::from(b), 8))
                .collect())
        }
        PtrRegion::OutBuf(off) => Err(TvError::LoweringStructure(format!(
            "read from write-only out-buf at offset {off}"
        ))),
    }
}

pub(crate) fn write_buf_bytes(
    state: &mut BisimState,
    addr: MemAddr,
    val_bv: &str,
    len: usize,
) -> Result<(), TvError> {
    let PtrRegion::OutBuf(off) = resolve_mem_region(state, addr)? else {
        return Err(TvError::LoweringStructure(
            "store to non-output buffer disallowed in step bisimulation".to_owned(),
        ));
    };
    let start = check_slice_bounds(off, len, state.out_bytes.len(), "out-buf")?;
    for k in 0..len {
        let lo = u16::try_from(k * 8).expect("byte bit offset fits u16");
        state.out_bytes[start + k] = Some(extract(lo + 7, lo, val_bv));
    }
    Ok(())
}

pub(crate) fn read_vec_rm(
    builder: &mut SmtBuilder,
    state: &BisimState,
    rm: RmOperand,
    bytes: u8,
    tag: &str,
) -> Result<String, TvError> {
    let bits = u16::from(bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            let ymm = &state.ymms[usize::from(r)];
            Ok(if bits >= 256 {
                ymm.clone()
            } else {
                extract(bits - 1, 0, ymm)
            })
        }
        RmOperand::Mem(addr) => {
            let lanes = read_buf_bytes(state, addr, usize::from(bytes))?;
            let packed = concat_le_lanes(&lanes);
            Ok(builder.define_bv(&format!("{tag}_mld"), bits, &packed))
        }
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP-relative constant operand unsupported in 1-step bisimulation".to_owned(),
        )),
    }
}

pub(crate) fn write_vec_rm(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    rm: RmOperand,
    val_bv: &str,
    bytes: u8,
    tag: &str,
) -> Result<(), TvError> {
    let bits = u16::from(bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            let ymm = extend_to_ymm256(val_bv, bits);
            state.ymms[usize::from(r)] = builder.define_bv(&format!("{tag}_vreg"), 256, &ymm);
            Ok(())
        }
        RmOperand::Mem(addr) => write_buf_bytes(state, addr, val_bv, usize::from(bytes)),
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP-relative constant operand is read-only".to_owned(),
        )),
    }
}

pub(crate) fn read_scalar_rm(
    builder: &mut SmtBuilder,
    state: &BisimState,
    rm: RmOperand,
    bytes: u8,
    signed: bool,
    tag: &str,
) -> Result<String, TvError> {
    let bits = u16::from(bytes) * 8;
    let raw = match rm {
        RmOperand::Reg(r) => extract_w(&state.regs[usize::from(r)], bits),
        RmOperand::Mem(addr) => {
            let lanes = read_buf_bytes(state, addr, usize::from(bytes))?;
            concat_le_lanes(&lanes)
        }
        RmOperand::RipConst { .. } => {
            return Err(TvError::UnsupportedIr(
                "RIP-relative constant operand unsupported in scalar bisimulation".to_owned(),
            ));
        }
    };
    let ext = if bits >= 64 {
        raw
    } else if signed {
        sign_extend(64 - bits, &raw)
    } else {
        zero_extend(64 - bits, &raw)
    };
    Ok(builder.define_bv(&format!("{tag}_srd"), 64, &ext))
}

pub(crate) fn set_concrete_gpr(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    reg: u8,
    val: u64,
    tag: &str,
) {
    let idx = usize::from(reg);
    state.ptrs[idx] = None;
    state.conc_regs[idx] = Some(val);
    state.regs[idx] = builder.define_bv(&format!("{tag}_cgpr{reg}"), 64, &bv_u64(val, 64));
}

pub(crate) fn write_gpr(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    reg: u8,
    val_bv: &str,
    bytes: u8,
    tag: &str,
) {
    let idx = usize::from(reg);
    state.ptrs[idx] = None;
    state.conc_regs[idx] = None;
    let next = if bytes >= 8 {
        val_bv.to_owned()
    } else if bytes == 4 {
        zero_extend(32, &extract(31, 0, val_bv))
    } else {
        let bits = u16::from(bytes) * 8;
        concat(
            &extract(63, bits, &state.regs[idx]),
            &extract(bits - 1, 0, val_bv),
        )
    };
    state.regs[idx] = builder.define_bv(&format!("{tag}_gpr{reg}"), 64, &next);
}

pub(crate) fn write_scalar_rm(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    rm: RmOperand,
    val_bv: &str,
    bytes: u8,
    tag: &str,
) -> Result<(), TvError> {
    match rm {
        RmOperand::Reg(r) => {
            write_gpr(builder, state, r, val_bv, bytes, tag);
            Ok(())
        }
        RmOperand::Mem(addr) => write_buf_bytes(state, addr, val_bv, usize::from(bytes)),
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP-relative constant operand is read-only".to_owned(),
        )),
    }
}

pub(crate) fn eval_lea_bv(
    builder: &mut SmtBuilder,
    state: &BisimState,
    addr: MemAddr,
    width: u16,
    tag: &str,
) -> String {
    let mut sum = match addr.base {
        Some(b) => state.regs[usize::from(b)].clone(),
        None => bv_u64(0, 64),
    };
    if let Some((idx, scale)) = addr.index {
        let scaled = if scale == 1 {
            state.regs[usize::from(idx)].clone()
        } else {
            format!(
                "(bvmul {} {})",
                state.regs[usize::from(idx)],
                bv_u64(u64::from(scale), 64)
            )
        };
        sum = bvadd(&sum, &scaled);
    }
    if addr.disp != 0 {
        sum = bvadd(&sum, &bv_u64(i64::from(addr.disp) as u64, 64));
    }
    let out = zext_to_64(&extract_w(&sum, width), width);
    builder.define_bv(&format!("{tag}_lea"), 64, &out)
}

pub(crate) fn apply_alu_flags(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    op: X86AluOp,
    lhs: &str,
    rhs: &str,
    width: u16,
    tag: &str,
) -> String {
    let a = extract_w(lhs, width);
    let b = extract_w(rhs, width);
    let cf_in = state.cf.clone();
    let res_w = match op {
        X86AluOp::Add => bvadd(&a, &b),
        X86AluOp::Or => bvor(&a, &b),
        X86AluOp::And => bvand(&a, &b),
        X86AluOp::Xor => bvxor(&a, &b),
        X86AluOp::Sub | X86AluOp::Cmp => bvsub(&a, &b),
        X86AluOp::Sbb => {
            let cf_bv = smt_ite(&cf_in, &bv_u64(1, width), &bv_u64(0, width));
            bvsub(&bvsub(&a, &b), &cf_bv)
        }
    };
    let res_sym = builder.define_bv(&format!("{tag}_alu"), width, &res_w);
    state.zf = bveq(&res_sym, &bv_u64(0, width));
    state.sf = bveq(&extract(width - 1, width - 1, &res_sym), "#b1");
    state.cf = match op {
        X86AluOp::Add => bvult(&res_sym, &a),
        X86AluOp::Sub | X86AluOp::Cmp => bvult(&a, &b),
        X86AluOp::Sbb => smt_ite(&cf_in, &bvule(&a, &b), &bvult(&a, &b)),
        _ => "false".to_owned(),
    };
    state.of = match op {
        X86AluOp::Add | X86AluOp::Sub | X86AluOp::Cmp => {
            let sa = extract(width - 1, width - 1, &a);
            let sb = extract(width - 1, width - 1, &b);
            let sr = extract(width - 1, width - 1, &res_sym);
            let same_or_diff = if matches!(op, X86AluOp::Add) {
                bveq(&sa, &sb)
            } else {
                bvne(&sa, &sb)
            };
            smt_and(&[same_or_diff, bvne(&sa, &sr)])
        }
        X86AluOp::Sbb => {
            let cf_ext = smt_ite(&cf_in, &bv_u64(1, width + 1), &bv_u64(0, width + 1));
            let diff_ext = bvsub(&bvsub(&sign_extend(1, &a), &sign_extend(1, &b)), &cf_ext);
            bvne(
                &extract(width, width, &diff_ext),
                &extract(width - 1, width - 1, &res_sym),
            )
        }
        _ => "false".to_owned(),
    };
    let out64 = zext_to_64(&res_sym, width);
    builder.define_bv(&format!("{tag}_alu64"), 64, &out64)
}

pub(crate) fn apply_shift_imm_flags(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    op: ShiftOp,
    lw: &str,
    res_w: &str,
    amt: u16,
    width: u16,
    tag: &str,
) -> String {
    let res_sym = builder.define_bv(&format!("{tag}_sh"), width, res_w);
    if amt > 0 {
        state.zf = bveq(&res_sym, &bv_u64(0, width));
        state.sf = bveq(&extract(width - 1, width - 1, &res_sym), "#b1");
        let cf_bit = match op {
            ShiftOp::Shl => extract(width - amt, width - amt, lw),
            ShiftOp::Ushr | ShiftOp::Shr => extract(amt - 1, amt - 1, lw),
        };
        state.cf = bveq(&cf_bit, "#b1");
        state.of = if amt == 1 {
            match op {
                ShiftOp::Shl => bvne(
                    &extract(width - 1, width - 1, &res_sym),
                    &extract(width - 1, width - 1, lw),
                ),
                ShiftOp::Ushr => bveq(&extract(width - 1, width - 1, lw), "#b1"),
                ShiftOp::Shr => "false".to_owned(),
            }
        } else {
            "false".to_owned()
        };
    }
    res_sym
}

pub(crate) fn apply_shift_cl_flags(
    builder: &mut SmtBuilder,
    state: &mut BisimState,
    op: ShiftOp,
    lw: &str,
    cw: &str,
    res_w: &str,
    width: u16,
    tag: &str,
) -> String {
    let res_sym = builder.define_bv(&format!("{tag}_shcl"), width, res_w);
    let zero_w = bv_u64(0, width);
    let one_w = bv_u64(1, width);
    let nz = bvne(cw, &zero_w);
    let cw_m1 = bvsub(cw, &one_w);
    let new_cf = match op {
        ShiftOp::Shl => bveq(&extract(width - 1, width - 1, &bvshl(lw, &cw_m1)), "#b1"),
        ShiftOp::Ushr => bveq(&extract(0, 0, &bvlshr(lw, &cw_m1)), "#b1"),
        ShiftOp::Shr => bveq(&extract(0, 0, &bvashr(lw, &cw_m1)), "#b1"),
    };
    let of_1 = match op {
        ShiftOp::Shl => bvne(
            &extract(width - 1, width - 1, &res_sym),
            &extract(width - 1, width - 1, lw),
        ),
        ShiftOp::Ushr => bveq(&extract(width - 1, width - 1, lw), "#b1"),
        ShiftOp::Shr => "false".to_owned(),
    };
    let new_of = smt_ite(&bveq(cw, &one_w), &of_1, "false");
    state.zf = smt_ite(&nz, &bveq(&res_sym, &zero_w), &state.zf);
    state.sf = smt_ite(
        &nz,
        &bveq(&extract(width - 1, width - 1, &res_sym), "#b1"),
        &state.sf,
    );
    state.cf = smt_ite(&nz, &new_cf, &state.cf);
    state.of = smt_ite(&nz, &new_of, &state.of);
    res_sym
}

pub(crate) fn eval_cc(state: &BisimState, cc: u8) -> String {
    match cc & 0xF {
        0x0 => state.of.clone(),
        0x1 => smt_not(&state.of),
        0x2 => state.cf.clone(),
        0x3 => smt_not(&state.cf),
        0x4 => state.zf.clone(),
        0x5 => smt_not(&state.zf),
        0x6 => smt_or(&[state.cf.clone(), state.zf.clone()]),
        0x7 => smt_not(&smt_or(&[state.cf.clone(), state.zf.clone()])),
        0x8 => state.sf.clone(),
        0x9 => smt_not(&state.sf),
        0xA => "false".to_owned(),
        0xB => "true".to_owned(),
        0xC => bvne(&state.sf, &state.of),
        0xD => bveq(&state.sf, &state.of),
        0xE => smt_or(&[state.zf.clone(), bvne(&state.sf, &state.of)]),
        _ => smt_and(&[smt_not(&state.zf), bveq(&state.sf, &state.of)]),
    }
}
