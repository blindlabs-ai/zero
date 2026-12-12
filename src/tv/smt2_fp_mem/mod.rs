//! IEEE-754 `binary32` (`QF_BVFP` / `QF_ABVFP`) SMT-LIB2 helpers, little-endian
//! byte-array `(Array (_ BitVec 64) (_ BitVec 8))` load/store primitives, and
//! standalone bounded-`Theta` equivalence bridge for scalar `f32` VEX lowering.

pub mod equiv;
pub mod fp_cse;
pub mod fp_ops;
pub mod mem_ops;

pub use equiv::{
    DecodedX86Func, Smt2Query, emit_qf_abvfp_equivalence, verify_qf_abvfp_equivalence,
};
pub use fp_cse::define_fp32;
pub(crate) use fp_ops::Z3SessionIo;
pub use fp_ops::{
    PackedF32LaneOp, build_vex_packed_f32_ymm, build_vex_scalar_alu_bv32,
    build_vex_scalar_fma_bv32, build_vucomiss_flags, bv32_to_fp32, declare_fp32, encode_ir_f32_cmp,
    encode_ir_f32_op, fp_minmax_bv32, fp32_to_ieee_bv,
};
pub use mem_ops::{
    declare_byte_array, define_byte_array, load_f32_le_bv32, load_le_bytes_bv64, store_f32_le_bv32,
    store_le_bytes_bv64,
};

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use crate::ir::{ElemTy, EquivWitness, Function};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_i64, bv_u64, bvadd, bvand, bveq, bvmul, bvne,
    bvor, bvsub, bvult, bvxor, check_sat_cmd_for_body, extract, interpret_z3_status_in_session,
    sign_extend, smt_and, smt_ite, smt_not, smt_or, zero_extend,
};
use crate::tv::x86_decode::{MemAddr, RSP, RmOperand, X86_ABI_ARGS, X86AluOp};

/// Scalar `f32` VEX arithmetic / min / max / sqrt operation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarFpAlu {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Sqrt,
}

/// Scalar `f32` VEX FMA variant (`VEX.LIG.66.0F38.W0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarFpFmaKind {
    Fmadd132,
    Fmadd213,
    Fmadd231,
    Fmsub132,
    Fmsub213,
    Fmsub231,
    Fnmadd132,
    Fnmadd213,
    Fnmadd231,
    Fnmsub132,
    Fnmsub213,
    Fnmsub231,
}

/// Packed bitwise floating-point VEX operation (`vandps`, `vorps`, `vxorps`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarFpBitwise {
    And,
    Or,
    Xor,
}

/// Scalar integer/float VEX conversion operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarFpCvtKind {
    Si2Ss,
    TtSs2Si,
    Ss2Si,
}

/// Decoded scalar/bitwise VEX `f32` instruction executed over `BitVec 32` carriers.
#[derive(Clone, Copy, Debug)]
pub(crate) enum VexFpOp {
    MovssLoad {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
    },
    MovssStore {
        src: u8,
        lhs: u8,
        rm: RmOperand,
    },
    MovVec {
        dst: u8,
        rm: RmOperand,
        l: u8,
    },
    MovVecStore {
        src: u8,
        rm: RmOperand,
        l: u8,
    },
    Unpcklps {
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        l: u8,
    },
    ScalarAlu {
        op: ScalarFpAlu,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
    },
    PackedAlu {
        op: ScalarFpAlu,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        l: u8,
    },
    ScalarFma {
        kind: ScalarFpFmaKind,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
    },
    PackedFma {
        kind: ScalarFpFmaKind,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        l: u8,
    },
    Ucomiss {
        lhs: u8,
        rm: RmOperand,
    },
    BitwisePs {
        op: ScalarFpBitwise,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        l: u8,
    },
    Cvt {
        kind: ScalarFpCvtKind,
        dst: u8,
        lhs: u8,
        rm: RmOperand,
        is_64: bool,
    },
}

#[derive(Clone)]
pub(super) struct ByteX86State {
    pub regs: [String; 16],
    pub reg_buf: [Option<usize>; 16],
    pub ymms: [String; 16],
    pub zf: String,
    pub sf: String,
    pub cf: String,
    pub of: String,
    pub rsp_off: i64,
    pub stack: BTreeMap<i64, String>,
    pub mems: Vec<String>,
}

pub(super) fn buf_base_addr(b_idx: usize) -> u64 {
    0x0000_0000_0040_1000u64 + (b_idx as u64) * 0x10000u64
}

pub(super) fn eval_byte_x86_cc(st: &ByteX86State, cc: u8) -> String {
    let base = match (cc & 0xF) >> 1 {
        0 => st.of.clone(),
        1 => st.cf.clone(),
        2 => st.zf.clone(),
        3 => smt_or(&[st.cf.clone(), st.zf.clone()]),
        4 => st.sf.clone(),
        5 => smt_and(&[st.zf.clone(), st.cf.clone()]),
        6 => bvne(&st.sf, &st.of),
        _ => smt_or(&[st.zf.clone(), bvne(&st.sf, &st.of)]),
    };
    if (cc & 1) != 0 { smt_not(&base) } else { base }
}

pub(super) fn byte_x86_addr(st: &ByteX86State, addr: MemAddr) -> (String, Option<usize>) {
    let mut expr = addr
        .base
        .map_or_else(|| bv_u64(0, 64), |b| st.regs[usize::from(b)].clone());
    let buf_hint = addr.base.and_then(|b| st.reg_buf[usize::from(b)]);
    if let Some((idx, scale)) = addr.index {
        let ir = st.regs[usize::from(idx)].clone();
        let term = if scale == 1 {
            ir
        } else {
            bvmul(&ir, &bv_u64(u64::from(scale), 64))
        };
        expr = bvadd(&expr, &term);
    }
    if addr.disp != 0 {
        expr = bvadd(&expr, &bv_i64(i64::from(addr.disp), 64));
    }
    (expr, buf_hint)
}

pub(super) fn merge_byte_x86_states(
    b: &mut SmtBuilder,
    tag: &str,
    arms: &[(String, ByteX86State)],
) -> Result<ByteX86State, TvError> {
    if arms.len() == 1 {
        return Ok(arms[0].1.clone());
    }
    let first = &arms[0].1;
    let merge_str = |get: fn(&ByteX86State) -> &str| -> String {
        let last = get(&arms.last().unwrap().1).to_owned();
        if arms.iter().all(|(_, s)| get(s) == last) {
            return last;
        }
        let mut acc = last;
        for (c, s) in arms[..arms.len() - 1].iter().rev() {
            acc = smt_ite(c, get(s), &acc);
        }
        acc
    };
    let regs = std::array::from_fn(|r| {
        let last = arms.last().unwrap().1.regs[r].clone();
        if arms.iter().all(|(_, s)| s.regs[r] == last) {
            last
        } else {
            let mut acc = last;
            for (c, s) in arms[..arms.len() - 1].iter().rev() {
                acc = smt_ite(c, &s.regs[r], &acc);
            }
            b.define_bv(&format!("{tag}_mr{r}"), 64, &acc)
        }
    });
    let ymms = std::array::from_fn(|r| {
        let last = arms.last().unwrap().1.ymms[r].clone();
        if arms.iter().all(|(_, s)| s.ymms[r] == last) {
            last
        } else {
            let mut acc = last;
            for (c, s) in arms[..arms.len() - 1].iter().rev() {
                acc = smt_ite(c, &s.ymms[r], &acc);
            }
            b.define_bv(&format!("{tag}_my{r}"), 256, &acc)
        }
    });
    let reg_buf = std::array::from_fn(|r| {
        let v = first.reg_buf[r];
        if arms.iter().all(|(_, s)| s.reg_buf[r] == v) {
            v
        } else {
            None
        }
    });
    let mems = (0..first.mems.len())
        .map(|mi| {
            let last = arms.last().unwrap().1.mems[mi].clone();
            if arms.iter().all(|(_, s)| s.mems[mi] == last) {
                last
            } else {
                let mut acc = last;
                for (c, s) in arms[..arms.len() - 1].iter().rev() {
                    acc = smt_ite(c, &s.mems[mi], &acc);
                }
                define_byte_array(b, &format!("{tag}_mm{mi}"), &acc)
            }
        })
        .collect();
    let mut stack = BTreeMap::new();
    for (&off, fv) in &first.stack {
        if arms.iter().all(|(_, s)| s.stack.contains_key(&off)) {
            let mut acc = arms.last().unwrap().1.stack[&off].clone();
            if !arms.iter().all(|(_, s)| s.stack[&off] == acc) {
                for (c, s) in arms[..arms.len() - 1].iter().rev() {
                    acc = smt_ite(c, &s.stack[&off], &acc);
                }
                acc = b.define_bv(&format!("{tag}_ms_{}", off.unsigned_abs()), 64, &acc);
            } else {
                let _ = fv;
            }
            stack.insert(off, acc);
        }
    }
    Ok(ByteX86State {
        regs,
        reg_buf,
        ymms,
        zf: merge_str(|s| &s.zf),
        sf: merge_str(|s| &s.sf),
        cf: merge_str(|s| &s.cf),
        of: merge_str(|s| &s.of),
        rsp_off: first.rsp_off,
        stack,
        mems,
    })
}

pub(super) fn step_byte_x86_rm_read(
    b: &mut SmtBuilder,
    st: &ByteX86State,
    rm: RmOperand,
    bytes: u8,
    signed: bool,
    tag: &str,
) -> Result<String, TvError> {
    let bits = u16::from(bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            let v = &st.regs[usize::from(r)];
            let w = if bits == 64 {
                v.clone()
            } else {
                extract(bits - 1, 0, v)
            };
            Ok(if bits == 64 {
                w
            } else if signed {
                sign_extend(64 - bits, &w)
            } else {
                zero_extend(64 - bits, &w)
            })
        }
        RmOperand::Mem(addr) => {
            if addr.base == Some(RSP) && addr.index.is_none() {
                let off = st.rsp_off + i64::from(addr.disp);
                let v = st
                    .stack
                    .get(&off)
                    .ok_or_else(|| TvError::LoweringStructure(format!("uninit stack {off}")))?;
                return Ok(v.clone());
            }
            let (addr_bv, b_hint) = byte_x86_addr(st, addr);
            let bi = b_hint.unwrap_or(0);
            let ty = match (bytes, signed) {
                (1, true) => ElemTy::I8,
                (1, false) => ElemTy::U8,
                (2, true) => ElemTy::I16,
                (2, false) => ElemTy::U16,
                (4, true) => ElemTy::I32,
                (4, false) => ElemTy::U32,
                _ => ElemTy::U64,
            };
            Ok(b.define_bv(
                tag,
                64,
                &load_le_bytes_bv64(&st.mems[bi], &addr_bv, bytes, ty),
            ))
        }
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP const read unsupported in standalone QF_ABVFP bridge".to_owned(),
        )),
    }
}

pub(super) fn step_byte_x86_rm_write(
    b: &mut SmtBuilder,
    st: &mut ByteX86State,
    rm: RmOperand,
    val64: &str,
    bytes: u8,
    buf_hint: Option<usize>,
    tag: &str,
) -> Result<(), TvError> {
    let bits = u16::from(bytes) * 8;
    match rm {
        RmOperand::Reg(r) => {
            let ri = usize::from(r);
            st.regs[ri] = if bits < 64 {
                b.define_bv(
                    tag,
                    64,
                    &zero_extend(64 - bits, &extract(bits - 1, 0, val64)),
                )
            } else {
                b.define_bv(tag, 64, val64)
            };
            st.reg_buf[ri] = buf_hint;
            Ok(())
        }
        RmOperand::Mem(addr) => {
            let (addr_bv, b_hint) = byte_x86_addr(st, addr);
            let bi = b_hint.unwrap_or(0);
            let next = store_le_bytes_bv64(&st.mems[bi], &addr_bv, val64, bytes);
            st.mems[bi] = define_byte_array(b, &format!("{tag}_st"), &next);
            Ok(())
        }
        RmOperand::RipConst { .. } => Err(TvError::UnsupportedIr(
            "RIP const write disallowed".to_owned(),
        )),
    }
}

pub(super) fn apply_byte_x86_alu(
    b: &mut SmtBuilder,
    st: &mut ByteX86State,
    op: X86AluOp,
    l: &str,
    r: &str,
    width: u16,
    dst: Option<RmOperand>,
    tag: &str,
) -> Result<(), TvError> {
    let res_expr = match op {
        X86AluOp::Add => bvadd(l, r),
        X86AluOp::Sub | X86AluOp::Cmp => bvsub(l, r),
        X86AluOp::And => bvand(l, r),
        X86AluOp::Or => bvor(l, r),
        X86AluOp::Xor => bvxor(l, r),
        X86AluOp::Sbb => bvsub(
            &bvsub(l, r),
            &smt_ite(&st.cf, &bv_u64(1, width), &bv_u64(0, width)),
        ),
    };
    let res = b.define_bv(&format!("{tag}_ares"), width, &res_expr);
    st.zf = bveq(&res, &bv_u64(0, width));
    st.sf = bveq(&extract(width - 1, width - 1, &res), "#b1");
    st.cf = match op {
        X86AluOp::Add => bvult(&res, l),
        X86AluOp::Sub | X86AluOp::Cmp => bvult(l, r),
        _ => "false".to_owned(),
    };
    st.of = match op {
        X86AluOp::Add => smt_and(&[
            bveq(
                &extract(width - 1, width - 1, l),
                &extract(width - 1, width - 1, r),
            ),
            bvne(
                &extract(width - 1, width - 1, l),
                &extract(width - 1, width - 1, &res),
            ),
        ]),
        X86AluOp::Sub | X86AluOp::Cmp => smt_and(&[
            bvne(
                &extract(width - 1, width - 1, l),
                &extract(width - 1, width - 1, r),
            ),
            bvne(
                &extract(width - 1, width - 1, l),
                &extract(width - 1, width - 1, &res),
            ),
        ]),
        _ => "false".to_owned(),
    };
    if let Some(rm) = dst {
        let w64 = if width < 64 {
            zero_extend(64 - width, &res)
        } else {
            res
        };
        step_byte_x86_rm_write(b, st, rm, &w64, (width / 8) as u8, None, tag)?;
    }
    Ok(())
}

pub(super) fn init_byte_x86_state(
    b: &mut SmtBuilder,
    ir: &Function,
    equiv: &EquivWitness,
    scalar_args: &[String],
    buf_lens: &[String],
    init_mems: &[String],
) -> ByteX86State {
    let mut regs: [String; 16] =
        std::array::from_fn(|r| b.declare_bv(&format!("x86_init_r{r}"), 64));
    let mut reg_buf = [None; 16];
    let mut stack = BTreeMap::new();
    let mut ymms: [String; 16] =
        std::array::from_fn(|r| b.declare_bv(&format!("x86_init_y{r}"), 256));
    let mut abi_idx = 0usize;
    let set_arg = |idx: usize,
                   val: String,
                   b_id: Option<usize>,
                   regs: &mut [String; 16],
                   reg_buf: &mut [Option<usize>; 16],
                   stack: &mut BTreeMap<i64, String>| {
        if let Some(&r) = X86_ABI_ARGS.get(idx) {
            regs[usize::from(r)] = val;
            reg_buf[usize::from(r)] = b_id;
        } else {
            let off = 8 + 8 * i64::try_from(idx - X86_ABI_ARGS.len()).unwrap_or(0);
            stack.insert(off, val);
        }
    };
    for bi in 0..ir.bufs.len() {
        let uses_b =
            equiv.reg_map.buf_regs.is_empty() || equiv.reg_map.buf_regs.contains_key(&(bi as u8));
        if uses_b {
            let ptr = b.define_bv(&format!("x86_ptr_{bi}"), 64, &bv_u64(buf_base_addr(bi), 64));
            set_arg(abi_idx, ptr, Some(bi), &mut regs, &mut reg_buf, &mut stack);
            abi_idx += 1;
        }
        if ir.bufs[bi].known_len().is_none() {
            set_arg(
                abi_idx,
                buf_lens[bi].clone(),
                None,
                &mut regs,
                &mut reg_buf,
                &mut stack,
            );
            abi_idx += 1;
        }
    }
    let root = &ir.regions[ir.root_region];
    let (mut s_idx, mut xmm_idx) = (0usize, 0usize);
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &ir.nodes[arg_id];
        let is_buf = ir.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token();
        if is_buf {
            continue;
        }
        let sym = scalar_args[s_idx].clone();
        s_idx += 1;
        if node.ty == ElemTy::F32 && xmm_idx < 8 {
            ymms[xmm_idx] = b.define_bv(
                &format!("x86_xmm{xmm_idx}"),
                256,
                &zero_extend(224, &extract(31, 0, &sym)),
            );
            xmm_idx += 1;
        } else {
            set_arg(abi_idx, sym, None, &mut regs, &mut reg_buf, &mut stack);
            abi_idx += 1;
        }
    }
    ByteX86State {
        regs,
        reg_buf,
        ymms,
        zf: "false".to_owned(),
        sf: "false".to_owned(),
        cf: "false".to_owned(),
        of: "false".to_owned(),
        rsp_off: 0,
        stack,
        mems: init_mems.to_vec(),
    }
}

/// Upgrades `(set-logic QF_BV)` / `(set-logic QF_ABV)` to `QF_BVFP` / `ALL`
/// when a query contains `FloatingPoint` sorts or `(fp.*)` terms.
pub(crate) fn upgrade_fp_logic(script: &str) -> Cow<'_, str> {
    if !(script.contains("(_ FloatingPoint") || script.contains("(fp.")) {
        return Cow::Borrowed(script);
    }
    if script.contains("(set-logic QF_ABV)") {
        return Cow::Owned(script.replacen("(set-logic QF_ABV)", "(set-logic ALL)", 1));
    }
    if script.contains("(set-logic QF_BV)") {
        let tgt = if script.contains("Array")
            || script.contains("(select ")
            || script.contains("(store ")
        {
            "(set-logic ALL)"
        } else {
            "(set-logic QF_BVFP)"
        };
        return Cow::Owned(script.replacen("(set-logic QF_BV)", tgt, 1));
    }
    Cow::Borrowed(script)
}

/// Spawns a one-shot Z3 process writing `stdin` on a scoped thread so large
/// scripts and stdout/stderr output never pipe-deadlock.
pub(crate) fn invoke_z3_io(
    z3_bin: &str,
    script: &str,
) -> Result<(ExitStatus, String, String), TvError> {
    let eff = upgrade_fp_logic(script);
    let mut child = Command::new(z3_bin)
        .args(["-smt2", "-in"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| TvError::Z3Unavailable(format!("failed to spawn `{z3_bin}`: {e}")))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| TvError::Z3Protocol("missing stdin pipe".to_owned()))?;
    let eff_bytes = eff.as_bytes();
    let (write_res, wait_res) = std::thread::scope(|s| {
        let w = s.spawn(move || {
            let r = stdin.write_all(eff_bytes);
            drop(stdin);
            r
        });
        let out = child.wait_with_output();
        let wr = w
            .join()
            .unwrap_or_else(|_| Err(std::io::Error::other("Z3 stdin writer panicked")));
        (wr, out)
    });
    write_res.map_err(|e| TvError::Z3Protocol(format!("failed writing SMT-LIB2 script: {e}")))?;
    let output = wait_res.map_err(|e| TvError::Z3Protocol(format!("failed waiting on Z3: {e}")))?;
    Ok((
        output.status,
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    ))
}

/// Checks normalized SMT-LIB2 predicate slices via work-stealing across up to
/// `min(3, norm_slices.len(), available_parallelism)` persistent `Z3Session`s sharing
/// a single monotonic `deadline`, with template rendering hoisted once and early-exit.
pub(crate) fn run_z3_slices_monotone(
    z3_bin: &str,
    template: &str,
    deadline: Instant,
    norm_slices: &[String],
    simd_bv: bool,
) -> Result<TvVerdict, TvError> {
    if norm_slices.is_empty() {
        return Ok(TvVerdict::ProvenEquivalent);
    }
    let rem_ms = || -> u32 {
        u32::try_from(
            deadline
                .saturating_duration_since(Instant::now())
                .as_millis(),
        )
        .unwrap_or(u32::MAX)
    };
    if rem_ms() <= 5 {
        return Ok(TvVerdict::Unknown("timeout".to_owned()));
    }
    let (prefix, suffix) = template
        .split_once("(set-option :timeout 0)\n")
        .unwrap_or((template, ""));
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min(norm_slices.len());
    let mut sessions = Vec::with_capacity(workers);
    for _ in 0..workers {
        sessions.push(Z3Session::spawn(z3_bin)?);
    }
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let run_worker = |sess: &mut Z3Session| -> Result<Option<(usize, TvVerdict)>, TvError> {
        while !stop.load(Ordering::Relaxed) {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= norm_slices.len() {
                break;
            }
            let rem = rem_ms();
            if rem <= 5 {
                stop.store(true, Ordering::Relaxed);
                return Ok(Some((idx, TvVerdict::Unknown("timeout".to_owned()))));
            }
            let norm = &norm_slices[idx];
            let mut raw = String::with_capacity(prefix.len() + 32 + suffix.len() + norm.len() + 16);
            raw.push_str(prefix);
            let _ = writeln!(raw, "(set-option :timeout {rem})");
            raw.push_str(suffix);
            raw.push_str("(assert ");
            raw.push_str(norm);
            raw.push_str(")\n");
            let prep = crate::tv::smt2_prune::prune_and_ackermannize(&raw);
            let cmd = check_sat_cmd_for_body(&prep, simd_bv);
            let out = sess.run_query(&format!("{prep}{cmd}"))?;
            let verdict = interpret_z3_status_in_session(sess, &out)?;
            if verdict != TvVerdict::ProvenEquivalent {
                stop.store(true, Ordering::Relaxed);
                return Ok(Some((idx, verdict)));
            }
        }
        Ok(None)
    };
    let results: Vec<Result<Option<(usize, TvVerdict)>, TvError>> = if sessions.len() <= 1 {
        vec![run_worker(&mut sessions[0])]
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = sessions
                .iter_mut()
                .map(|sess| scope.spawn(|| run_worker(sess)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(TvError::Z3Protocol("Z3 slice worker panicked".to_owned()))
                    })
                })
                .collect()
        })
    };
    let mut first_unknown: Option<(usize, String)> = None;
    let mut first_cex: Option<(usize, String)> = None;
    for res in results {
        if let Some((idx, verdict)) = res? {
            match verdict {
                TvVerdict::ProvenEquivalent => {}
                TvVerdict::Counterexample(m) => {
                    if first_cex.as_ref().is_none_or(|(best, _)| idx < *best) {
                        first_cex = Some((idx, m));
                    }
                }
                TvVerdict::Unknown(u) => {
                    if first_unknown.as_ref().is_none_or(|(best, _)| idx < *best) {
                        first_unknown = Some((idx, u));
                    }
                }
            }
        }
    }
    if let Some((_, m)) = first_cex {
        return Ok(TvVerdict::Counterexample(m));
    }
    if let Some((_, u)) = first_unknown {
        return Ok(TvVerdict::Unknown(u));
    }
    Ok(TvVerdict::ProvenEquivalent)
}
