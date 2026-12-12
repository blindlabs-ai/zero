//! IEEE-754 `binary32` (`QF_BVFP` / `QF_ABVFP`) bitvector-float bridge helpers,
//! exact x86 `vminss`/`vmaxss`/`vfmadd*ss`/`vucomiss` SMT-LIB2 encoders, and
//! standalone byte-array `VexFpOp` step semantics.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use crate::ir::{CmpKind, NodeId, Op};
use crate::tv::smt2::{
    SmtBuilder, TvError, bv_u64, bvand, bvor, bvxor, concat, extract, smt_ite, zero_extend,
};
use crate::tv::smt2_fp::{FP32_RNE, FP32_SORT};
use crate::tv::x86_decode::RmOperand;
use crate::tv::x86_decode::mem::{concat_le_lanes, extend_to_ymm256};

use super::fp_cse::{define_fp32, resolve_lo32};
use super::{
    ByteX86State, ScalarFpAlu, ScalarFpBitwise, ScalarFpFmaKind, VexFpOp, byte_x86_addr,
    define_byte_array, load_f32_le_bv32, store_f32_le_bv32,
};

/// Converts a 32-bit IEEE-754 bitvector expression to SMT-LIB2 `FP32`.
#[must_use]
pub fn bv32_to_fp32(bv32: &str) -> String {
    format!("((_ to_fp 8 24) {bv32})")
}

/// Converts an SMT-LIB2 `FP32` expression to its 32-bit IEEE-754 bitvector.
#[must_use]
pub fn fp32_to_ieee_bv(fp: &str) -> String {
    format!("(fp.to_ieee_bv {fp})")
}

/// Declares an unconstrained symbolic `(_ FloatingPoint 8 24)` constant.
pub fn declare_fp32(builder: &mut SmtBuilder, prefix: &str) -> String {
    builder.mark_uses_fp();
    let name = builder.fresh_name(prefix);
    builder
        .declarations
        .push(format!("(declare-const {name} {FP32_SORT})"));
    name
}

/// Exact x86 `vminss` / `vmaxss` semantics on raw `BitVec 32` carriers.
///
/// Never uses SMT-LIB `fp.min`/`fp.max` because x86 returns the second operand
/// (`b32`) on unordered NaN or `-0.0 == +0.0`.
#[must_use]
pub fn fp_minmax_bv32(is_max: bool, a32: &str, b32: &str) -> String {
    let fa = bv32_to_fp32(a32);
    let fb = bv32_to_fp32(b32);
    let cmp = if is_max { "fp.gt" } else { "fp.lt" };
    smt_ite(&format!("({cmp} {fa} {fb})"), a32, b32)
}

/// Encodes an RVSDG scalar `ElemTy::F32` operation on 64-bit zero-extended carriers.
pub fn encode_ir_f32_op(
    builder: &mut SmtBuilder,
    prefix: &str,
    nid: NodeId,
    op: &Op,
    a64: &str,
    b64: Option<&str>,
    c64: Option<&str>,
) -> Result<String, TvError> {
    let a32 = resolve_lo32(builder, a64);
    let b32 = b64.map(|v| resolve_lo32(builder, v));
    let c32 = c64.map(|v| resolve_lo32(builder, v));
    let bv32 = match op {
        Op::Neg(_) => bvxor(&a32, "#x80000000"),
        Op::Abs(_) => bvand(&a32, "#x7fffffff"),
        Op::Min(..) => {
            builder.mark_uses_fp();
            fp_minmax_bv32(false, &a32, b32.as_deref().unwrap_or("#x00000000"))
        }
        Op::Max(..) => {
            builder.mark_uses_fp();
            fp_minmax_bv32(true, &a32, b32.as_deref().unwrap_or("#x00000000"))
        }
        Op::Add(..) | Op::Sub(..) | Op::Mul(..) | Op::Div(..) | Op::Fma(..) | Op::FSqrt(_) => {
            let fa = bv32_to_fp32(&a32);
            let fp_expr = match op {
                Op::Add(..) => {
                    let fb = bv32_to_fp32(b32.as_deref().unwrap_or("#x00000000"));
                    format!("(fp.add {FP32_RNE} {fa} {fb})")
                }
                Op::Sub(..) => {
                    let fb = bv32_to_fp32(b32.as_deref().unwrap_or("#x00000000"));
                    format!("(fp.sub {FP32_RNE} {fa} {fb})")
                }
                Op::Mul(..) => {
                    let fb = bv32_to_fp32(b32.as_deref().unwrap_or("#x00000000"));
                    format!("(fp.mul {FP32_RNE} {fa} {fb})")
                }
                Op::Div(..) => {
                    let fb = bv32_to_fp32(b32.as_deref().unwrap_or("#x00000000"));
                    format!("(fp.div {FP32_RNE} {fa} {fb})")
                }
                Op::Fma(..) => {
                    let fb = bv32_to_fp32(b32.as_deref().unwrap_or("#x00000000"));
                    let fc = bv32_to_fp32(c32.as_deref().unwrap_or("#x00000000"));
                    format!("(fp.fma {FP32_RNE} {fa} {fb} {fc})")
                }
                Op::FSqrt(_) => format!("(fp.sqrt {FP32_RNE} {fa})"),
                _ => unreachable!(),
            };
            let fp_sym = define_fp32(builder, &format!("{prefix}_fp_{nid}"), &fp_expr);
            fp32_to_ieee_bv(&fp_sym)
        }
        _ => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported floating-point IR op at node {nid}: {op:?}"
            )));
        }
    };
    let bv32_sym = builder.define_bv(&format!("{prefix}_bv32_{nid}"), 32, &bv32);
    Ok(zero_extend(32, &bv32_sym))
}

/// Encodes an RVSDG `Op::Cmp` over `ElemTy::F32` operands as a `0/1` `BitVec 64`.
pub fn encode_ir_f32_cmp(builder: &mut SmtBuilder, kind: CmpKind, a64: &str, b64: &str) -> String {
    builder.mark_uses_fp();
    let fa = bv32_to_fp32(&resolve_lo32(builder, a64));
    let fb = bv32_to_fp32(&resolve_lo32(builder, b64));
    let pred = match kind {
        CmpKind::Eq => format!("(fp.eq {fa} {fb})"),
        CmpKind::Ne => format!("(not (fp.eq {fa} {fb}))"),
        CmpKind::Lt | CmpKind::Ult => format!("(fp.lt {fa} {fb})"),
        CmpKind::Le | CmpKind::Ule => format!("(fp.leq {fa} {fb})"),
        CmpKind::Gt | CmpKind::Ugt => format!("(fp.gt {fa} {fb})"),
        CmpKind::Ge | CmpKind::Uge => format!("(fp.geq {fa} {fb})"),
    };
    smt_ite(&pred, &bv_u64(1, 64), &bv_u64(0, 64))
}

/// Builds the 32-bit IEEE result expression for a VEX scalar `f32` ALU/sqrt op.
pub fn build_vex_scalar_alu_bv32(
    builder: &mut SmtBuilder,
    tag: &str,
    op: ScalarFpAlu,
    a32: &str,
    b32: &str,
) -> String {
    match op {
        ScalarFpAlu::Min => {
            builder.mark_uses_fp();
            fp_minmax_bv32(false, a32, b32)
        }
        ScalarFpAlu::Max => {
            builder.mark_uses_fp();
            fp_minmax_bv32(true, a32, b32)
        }
        ScalarFpAlu::Add
        | ScalarFpAlu::Sub
        | ScalarFpAlu::Mul
        | ScalarFpAlu::Div
        | ScalarFpAlu::Sqrt => {
            let fa = bv32_to_fp32(a32);
            let fb = bv32_to_fp32(b32);
            let fp_expr = match op {
                ScalarFpAlu::Add => format!("(fp.add {FP32_RNE} {fa} {fb})"),
                ScalarFpAlu::Sub => format!("(fp.sub {FP32_RNE} {fa} {fb})"),
                ScalarFpAlu::Mul => format!("(fp.mul {FP32_RNE} {fa} {fb})"),
                ScalarFpAlu::Div => format!("(fp.div {FP32_RNE} {fa} {fb})"),
                ScalarFpAlu::Sqrt => format!("(fp.sqrt {FP32_RNE} {fb})"),
                ScalarFpAlu::Min | ScalarFpAlu::Max => unreachable!(),
            };
            let fp_sym = define_fp32(builder, &format!("{tag}_fp"), &fp_expr);
            fp32_to_ieee_bv(&fp_sym)
        }
    }
}

/// Builds the 32-bit IEEE result expression for a VEX scalar `f32` FMA op.
pub fn build_vex_scalar_fma_bv32(
    builder: &mut SmtBuilder,
    tag: &str,
    kind: ScalarFpFmaKind,
    dst32: &str,
    lhs32: &str,
    rm32: &str,
) -> String {
    let (fd, fl, fr) = (bv32_to_fp32(dst32), bv32_to_fp32(lhs32), bv32_to_fp32(rm32));
    let (mul_a, mul_b, add_c) = match kind {
        ScalarFpFmaKind::Fmadd132
        | ScalarFpFmaKind::Fmsub132
        | ScalarFpFmaKind::Fnmadd132
        | ScalarFpFmaKind::Fnmsub132 => (fd, fr, fl),
        ScalarFpFmaKind::Fmadd213
        | ScalarFpFmaKind::Fmsub213
        | ScalarFpFmaKind::Fnmadd213
        | ScalarFpFmaKind::Fnmsub213 => (fl, fd, fr),
        ScalarFpFmaKind::Fmadd231
        | ScalarFpFmaKind::Fmsub231
        | ScalarFpFmaKind::Fnmadd231
        | ScalarFpFmaKind::Fnmsub231 => (fl, fr, fd),
    };
    let neg_prod = matches!(
        kind,
        ScalarFpFmaKind::Fnmadd132
            | ScalarFpFmaKind::Fnmadd213
            | ScalarFpFmaKind::Fnmadd231
            | ScalarFpFmaKind::Fnmsub132
            | ScalarFpFmaKind::Fnmsub213
            | ScalarFpFmaKind::Fnmsub231
    );
    let neg_add = matches!(
        kind,
        ScalarFpFmaKind::Fmsub132
            | ScalarFpFmaKind::Fmsub213
            | ScalarFpFmaKind::Fmsub231
            | ScalarFpFmaKind::Fnmsub132
            | ScalarFpFmaKind::Fnmsub213
            | ScalarFpFmaKind::Fnmsub231
    );
    let eff_a = if neg_prod {
        format!("(fp.neg {mul_a})")
    } else {
        mul_a
    };
    let eff_c = if neg_add {
        format!("(fp.neg {add_c})")
    } else {
        add_c
    };
    let fp_sym = define_fp32(
        builder,
        &format!("{tag}_fp"),
        &format!("(fp.fma {FP32_RNE} {eff_a} {mul_b} {eff_c})"),
    );
    fp32_to_ieee_bv(&fp_sym)
}

/// Packed 32-bit float VEX lane operation (`ALU` or `FMA`).
#[derive(Clone, Copy, Debug)]
pub enum PackedF32LaneOp {
    Alu(ScalarFpAlu),
    Fma(ScalarFpFmaKind),
}

/// Builds a 256-bit YMM value for a packed `f32x4` (`l == 0`) or `f32x8` (`l != 0`) VEX op.
pub fn build_vex_packed_f32_ymm(
    builder: &mut SmtBuilder,
    tag: &str,
    op: PackedF32LaneOp,
    dbv: Option<&str>,
    lbv: &str,
    rbv: &str,
    l: u8,
) -> String {
    let total_bits = if l != 0 { 256u16 } else { 128u16 };
    let num_lanes = usize::from(total_bits / 32);
    let mut lanes = Vec::with_capacity(num_lanes);
    for lane in 0..num_lanes {
        let lo = (lane as u16) * 32;
        let hi = lo + 31;
        let l32 = builder.normalize_term(&extract(hi, lo, lbv), Some(32));
        let r32 = builder.normalize_term(&extract(hi, lo, rbv), Some(32));
        let lane_tag = format!("{tag}_l{lane}");
        let res32 = match op {
            PackedF32LaneOp::Alu(alu) => {
                build_vex_scalar_alu_bv32(builder, &lane_tag, alu, &l32, &r32)
            }
            PackedF32LaneOp::Fma(kind) => {
                let d32 = builder.normalize_term(&extract(hi, lo, dbv.unwrap_or(lbv)), Some(32));
                build_vex_scalar_fma_bv32(builder, &lane_tag, kind, &d32, &l32, &r32)
            }
        };
        lanes.push(res32);
    }
    let packed = concat_le_lanes(&lanes);
    let ymm = extend_to_ymm256(&packed, total_bits);
    builder.define_bv(tag, 256, &ymm)
}

/// Builds `(zf, cf)` for `vucomiss` / `vcomiss` (`pf == zf && cf == nan`).
pub fn build_vucomiss_flags(
    builder: &mut SmtBuilder,
    tag: &str,
    a32: &str,
    b32: &str,
) -> (String, String) {
    builder.mark_uses_fp();
    let fa = bv32_to_fp32(a32);
    let fb = bv32_to_fp32(b32);
    let nan = builder.define_bool(
        &format!("{tag}_nan"),
        &format!("(or (fp.isNaN {fa}) (fp.isNaN {fb}))"),
    );
    let zf = builder.define_bool(
        &format!("{tag}_zf"),
        &format!("(or {nan} (fp.eq {fa} {fb}))"),
    );
    let cf = builder.define_bool(
        &format!("{tag}_cf"),
        &format!("(or {nan} (fp.lt {fa} {fb}))"),
    );
    builder
        .fp
        .ucomiss_flags
        .insert(zf.clone(), (fa.clone(), fb.clone(), true));
    builder.fp.ucomiss_flags.insert(cf.clone(), (fa, fb, false));
    (zf, cf)
}

pub(super) fn step_byte_x86_vex_fp(
    b: &mut SmtBuilder,
    st: &mut ByteX86State,
    op: VexFpOp,
    tag: &str,
) -> Result<(), TvError> {
    let read_f32 = |b: &mut SmtBuilder,
                    st: &ByteX86State,
                    rm: RmOperand,
                    t: &str|
     -> Result<String, TvError> {
        match rm {
            RmOperand::Reg(r) => Ok(resolve_lo32(b, &st.ymms[usize::from(r)])),
            RmOperand::Mem(addr) => {
                let (abv, bh) = byte_x86_addr(st, addr);
                let bi = bh.unwrap_or(0);
                Ok(b.define_bv(t, 32, &load_f32_le_bv32(&st.mems[bi], &abv)))
            }
            RmOperand::RipConst { .. } => {
                Err(TvError::UnsupportedIr("RIP const in byte_x86".to_owned()))
            }
        }
    };
    match op {
        VexFpOp::MovssLoad { dst, lhs, rm } => {
            let v32 = read_f32(b, st, rm, &format!("{tag}_f32"))?;
            let f32_sym = b.define_bv(&format!("{tag}_f32s"), 32, &v32);
            let ymm = if matches!(rm, RmOperand::Reg(_)) {
                concat(
                    &bv_u64(0, 128),
                    &concat(&extract(127, 32, &st.ymms[usize::from(lhs)]), &f32_sym),
                )
            } else {
                zero_extend(224, &f32_sym)
            };
            st.ymms[usize::from(dst)] = b.define_bv(tag, 256, &ymm);
        }
        VexFpOp::MovssStore { src, rm, .. } => {
            let v32 = resolve_lo32(b, &st.ymms[usize::from(src)]);
            match rm {
                RmOperand::Mem(addr) => {
                    let (abv, bh) = byte_x86_addr(st, addr);
                    let bi = bh.unwrap_or(0);
                    let next = store_f32_le_bv32(&st.mems[bi], &abv, &v32);
                    st.mems[bi] = define_byte_array(b, &format!("{tag}_st"), &next);
                }
                RmOperand::Reg(r) => {
                    let ymm = concat(
                        &bv_u64(0, 128),
                        &concat(&extract(127, 32, &st.ymms[usize::from(r)]), &v32),
                    );
                    st.ymms[usize::from(r)] = b.define_bv(tag, 256, &ymm);
                }
                RmOperand::RipConst { .. } => {
                    return Err(TvError::UnsupportedIr(
                        "RIP const store disallowed in byte_x86".to_owned(),
                    ));
                }
            }
        }
        VexFpOp::ScalarAlu { op, dst, lhs, rm } => {
            let a32 = resolve_lo32(b, &st.ymms[usize::from(lhs)]);
            let b32 = read_f32(b, st, rm, &format!("{tag}_rm"))?;
            let r32 = build_vex_scalar_alu_bv32(b, tag, op, &a32, &b32);
            let r32_sym = b.define_bv(&format!("{tag}_f32"), 32, &r32);
            let ymm = concat(
                &bv_u64(0, 128),
                &concat(&extract(127, 32, &st.ymms[usize::from(lhs)]), &r32_sym),
            );
            st.ymms[usize::from(dst)] = b.define_bv(tag, 256, &ymm);
        }
        VexFpOp::ScalarFma { kind, dst, lhs, rm } => {
            let d32 = resolve_lo32(b, &st.ymms[usize::from(dst)]);
            let l32 = resolve_lo32(b, &st.ymms[usize::from(lhs)]);
            let r32 = read_f32(b, st, rm, &format!("{tag}_rm"))?;
            let res32 = build_vex_scalar_fma_bv32(b, tag, kind, &d32, &l32, &r32);
            let res32_sym = b.define_bv(&format!("{tag}_f32"), 32, &res32);
            let ymm = concat(
                &bv_u64(0, 128),
                &concat(&extract(127, 32, &st.ymms[usize::from(dst)]), &res32_sym),
            );
            st.ymms[usize::from(dst)] = b.define_bv(tag, 256, &ymm);
        }
        VexFpOp::Ucomiss { lhs, rm } => {
            let a32 = resolve_lo32(b, &st.ymms[usize::from(lhs)]);
            let b32 = read_f32(b, st, rm, &format!("{tag}_rm"))?;
            let (zf, cf) = build_vucomiss_flags(b, tag, &a32, &b32);
            st.zf = zf;
            st.cf = cf;
            st.sf = "false".to_owned();
            st.of = "false".to_owned();
        }
        VexFpOp::BitwisePs {
            op,
            dst,
            lhs,
            rm,
            l,
        } => {
            let bits = if l != 0 { 256 } else { 128 };
            let r_bv = match rm {
                RmOperand::Reg(r) => extract(bits - 1, 0, &st.ymms[usize::from(r)]),
                _ => {
                    return Err(TvError::UnsupportedIr(
                        "mem bitwise ps in byte_x86".to_owned(),
                    ));
                }
            };
            let l_bv = extract(bits - 1, 0, &st.ymms[usize::from(lhs)]);
            let res = match op {
                ScalarFpBitwise::And => bvand(&l_bv, &r_bv),
                ScalarFpBitwise::Or => bvor(&l_bv, &r_bv),
                ScalarFpBitwise::Xor => bvxor(&l_bv, &r_bv),
            };
            let y = if bits == 128 {
                zero_extend(128, &res)
            } else {
                res
            };
            st.ymms[usize::from(dst)] = b.define_bv(tag, 256, &y);
        }
        other => {
            return Err(TvError::UnsupportedIr(format!(
                "unsupported VexFpOp in standalone byte_x86: {other:?}"
            )));
        }
    }
    Ok(())
}

fn spawn_z3_child(z3_bin: &str) -> Result<(Child, ChildStdin, BufReader<ChildStdout>), TvError> {
    let mut child = Command::new(z3_bin)
        .args(["-smt2", "-in"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| TvError::Z3Unavailable(format!("failed to spawn `{z3_bin}`: {e}")))?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| TvError::Z3Protocol("missing stdin pipe".to_owned()))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| TvError::Z3Protocol("missing stdout pipe".to_owned()))?;
    Ok((child, stdin, BufReader::new(stdout)))
}

/// Persistent `z3 -smt2 -in` process I/O with concurrent pipe draining and wall-clock guard.
pub(crate) struct Z3SessionIo {
    z3_bin: String,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Option<BufReader<ChildStdout>>,
    queries: usize,
    active_timeout_ms: Option<u32>,
}

impl Z3SessionIo {
    pub(crate) fn spawn(z3_bin: &str) -> Result<Self, TvError> {
        let (child, stdin, stdout) = spawn_z3_child(z3_bin)?;
        Ok(Self {
            z3_bin: z3_bin.to_owned(),
            child,
            stdin: Some(stdin),
            stdout: Some(stdout),
            queries: 0,
            active_timeout_ms: None,
        })
    }

    pub(crate) fn kill_and_wait(&mut self) {
        drop(self.stdin.take());
        drop(self.stdout.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    pub(crate) fn exec(
        &mut self,
        script: &str,
        reset: bool,
        done_marker: &str,
    ) -> Result<String, TvError> {
        self.exec_with_wall(script, reset, done_marker, None, true)
    }

    pub(crate) fn exec_with_wall(
        &mut self,
        script: &str,
        reset: bool,
        done_marker: &str,
        wall_override_ms: Option<u64>,
        respawn_on_timeout: bool,
    ) -> Result<String, TvError> {
        if reset && self.queries > 0 {
            self.active_timeout_ms = None;
        }
        if let Some(ms) = crate::tv::smt2::extract_timeout_ms(script) {
            self.active_timeout_ms = Some(ms);
        }
        let eff = super::upgrade_fp_logic(script);
        let need_reset = reset && self.queries > 0;
        let rearm = (!reset
            && !eff.contains("(set-option :timeout")
            && (eff.contains("(push ") || eff.contains("(check-sat")))
        .then_some(self.active_timeout_ms)
        .flatten()
        .map(|ms| format!("(set-option :timeout {ms})\n"));
        let had_prior_state = !reset && self.queries > 0;
        self.queries += 1;
        let wall_ms = wall_override_ms.unwrap_or_else(|| {
            self.active_timeout_ms
                .map(|ms| u64::from(ms).saturating_mul(4).saturating_add(5_000))
                .unwrap_or(30_000)
        });
        let mut stdin = self
            .stdin
            .take()
            .ok_or_else(|| TvError::Z3Protocol("Z3 session closed".to_owned()))?;
        let mut stdout = self
            .stdout
            .take()
            .ok_or_else(|| TvError::Z3Protocol("Z3 stdout closed".to_owned()))?;
        let eff_str = eff.as_ref();
        let io_res = std::thread::scope(|s| {
            let (tx, rx) = mpsc::sync_channel::<Result<String, TvError>>(1);
            let w = s.spawn(move || -> Result<ChildStdin, TvError> {
                if need_reset {
                    stdin
                        .write_all(b"(reset)\n")
                        .map_err(|e| TvError::Z3Protocol(format!("Z3 reset write: {e}")))?;
                }
                if let Some(ref line) = rearm {
                    stdin
                        .write_all(line.as_bytes())
                        .map_err(|e| TvError::Z3Protocol(format!("Z3 timeout write: {e}")))?;
                }
                stdin
                    .write_all(eff_str.as_bytes())
                    .and_then(|()| {
                        if !eff_str.ends_with('\n') {
                            stdin.write_all(b"\n")?;
                        }
                        stdin.write_all(format!("(echo \"{done_marker}\")\n").as_bytes())?;
                        stdin.flush()
                    })
                    .map_err(|e| TvError::Z3Protocol(format!("Z3 query write: {e}")))?;
                Ok(stdin)
            });
            let r = s.spawn(move || -> BufReader<ChildStdout> {
                let (mut out, mut line) = (String::new(), String::new());
                let res = loop {
                    line.clear();
                    match stdout.read_line(&mut line) {
                        Ok(0) => {
                            break Err(TvError::Z3Protocol(format!(
                                "Z3 exited unexpectedly (`{}`)",
                                out.trim()
                            )));
                        }
                        Ok(_) if line.trim() == done_marker => break Ok(out),
                        Ok(_) => out.push_str(&line),
                        Err(e) => break Err(TvError::Z3Protocol(format!("Z3 stdout read: {e}"))),
                    }
                };
                let _ = tx.send(res);
                stdout
            });
            match rx.recv_timeout(Duration::from_millis(wall_ms)) {
                Ok(res) => {
                    if let Ok(Ok(si)) = w.join() {
                        self.stdin = Some(si);
                    }
                    if let Ok(so) = r.join() {
                        self.stdout = Some(so);
                    }
                    Some(res)
                }
                Err(_) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    None
                }
            }
        });
        if let Some(res) = io_res {
            return res;
        }
        if !respawn_on_timeout {
            return Err(TvError::Z3Protocol("Z3 session query timed out".to_owned()));
        }
        let (nc, ni, no) = spawn_z3_child(&self.z3_bin)?;
        self.child = nc;
        self.stdin = Some(ni);
        self.stdout = Some(no);
        self.queries = 0;
        self.active_timeout_ms = None;
        if !had_prior_state && eff_str.contains("(check-sat") {
            Ok("unknown\n".to_owned())
        } else {
            Err(TvError::Z3Protocol("Z3 session query timed out".to_owned()))
        }
    }
}

impl Drop for Z3SessionIo {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Ok(None) = self.child.try_wait() {
            let _ = self.child.wait();
        }
    }
}
