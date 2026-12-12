//! Standalone `QF_ABVFP` equivalence emitter and Z3 verifier over byte-array
//! memory, `Gamma` branches, and bounded `Theta` loops.

use std::collections::BTreeMap;
use std::path::Path;

use crate::ir::{ElemTy, EquivWitness, Function};
use crate::tv::rvsdg_bv::{DEFAULT_MAX_THETA_UNROLL, return_values_equal};
use crate::tv::smt2::{
    DEFAULT_Z3_TIMEOUT_MS, SmtBuilder, TvError, TvVerdict, bv_i64, bv_u64, bvand, bveq, bvne,
    bvxor, extract, resolve_z3_executable, run_z3_query_with, smt_and, smt_ite, smt_not, smt_or,
    zero_extend,
};
use crate::tv::x86_decode::{
    DEFAULT_BYTE_MAX_UNROLL, RAX, RDX, RmOperand, X86AluOp, X86Op, decode_one_insn,
};

use super::fp_ops::step_byte_x86_vex_fp;
use super::mem_ops::{ByteMemIrCtx, declare_byte_array, define_byte_array};
use super::{
    ByteX86State, apply_byte_x86_alu, byte_x86_addr, eval_byte_x86_cc, init_byte_x86_state,
    merge_byte_x86_states, step_byte_x86_rm_read, step_byte_x86_rm_write,
};

/// Decoded `x86_64` function artifact for standalone `QF_ABVFP` byte-array verification.
#[derive(Clone, Debug)]
pub struct DecodedX86Func {
    pub code_bytes: Vec<u8>,
    pub equiv: EquivWitness,
    pub max_unroll: usize,
}

impl DecodedX86Func {
    /// Constructs a decoded function wrapper with `DEFAULT_BYTE_MAX_UNROLL`.
    #[must_use]
    pub fn new(equiv: EquivWitness, code_bytes: Vec<u8>) -> Self {
        Self {
            code_bytes,
            equiv,
            max_unroll: DEFAULT_BYTE_MAX_UNROLL,
        }
    }

    /// Overrides the bounded loop unroll limit for standalone `QF_ABVFP` checking.
    #[must_use]
    pub fn with_max_unroll(mut self, max_unroll: usize) -> Self {
        self.max_unroll = max_unroll;
        self
    }
}

/// Materialized SMT-LIB2 `QF_ABVFP` equivalence query emitted by [`emit_qf_abvfp_equivalence`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Smt2Query {
    pub logic: &'static str,
    pub script: String,
    pub partition: Vec<String>,
    pub goal: String,
}

fn run_byte_x86(
    b: &mut SmtBuilder,
    ir: &Function,
    x86: &DecodedX86Func,
    scalar_args: &[String],
    buf_lens: &[String],
    init_mems: &[String],
) -> Result<(Vec<String>, Vec<String>, Vec<String>, Vec<String>), TvError> {
    let init = init_byte_x86_state(b, ir, &x86.equiv, scalar_args, buf_lens, init_mems);
    let mut worklist: BTreeMap<usize, Vec<(String, ByteX86State)>> = BTreeMap::new();
    worklist.insert(0, vec![("true".to_owned(), init)]);
    let mut back_cnt: BTreeMap<usize, usize> = BTreeMap::new();
    let mut rets: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
    let mut overflow_conds: Vec<String> = Vec::new();
    let mut steps = 0usize;
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();

    while let Some((pc, arms)) = worklist.pop_first() {
        let pcond = if arms.len() == 1 {
            arms[0].0.clone()
        } else {
            let cs: Vec<String> = arms.iter().map(|(c, _)| c.clone()).collect();
            b.define_bool(&format!("x86_pc{pc}_{steps}"), &smt_or(&cs))
        };
        let mut st = merge_byte_x86_states(b, &format!("x86_m{pc}_{steps}"), &arms)?;
        let insn = decode_one_insn(&x86.code_bytes, pc)?;
        steps += 1;
        if steps > 4096 {
            return Err(TvError::UnsupportedIr(
                "byte_x86 exceeded 4096 steps".to_owned(),
            ));
        }
        let tag = format!("xb_{steps}_p{pc}");
        match insn.op {
            X86Op::Nop | X86Op::Vzeroupper { .. } => {
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::Push(r) => {
                st.rsp_off -= 8;
                st.stack.insert(st.rsp_off, st.regs[usize::from(r)].clone());
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::Pop(r) => {
                let v = st
                    .stack
                    .remove(&st.rsp_off)
                    .unwrap_or_else(|| bv_u64(0, 64));
                st.regs[usize::from(r)] = v;
                st.rsp_off += 8;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::Ret => {
                let mut rv = Vec::new();
                for (i, &rty) in ret_tys.iter().take(2).enumerate() {
                    if rty == ElemTy::F32 {
                        let lo = if i == 1 && ret_tys[0] == ElemTy::F32 {
                            32
                        } else {
                            0
                        };
                        rv.push(b.define_bv(
                            &format!("{tag}_ret{i}"),
                            64,
                            &zero_extend(32, &extract(lo + 31, lo, &st.ymms[0])),
                        ));
                    } else {
                        let g = if i == 0 || ret_tys[0] == ElemTy::F32 {
                            RAX
                        } else {
                            RDX
                        };
                        rv.push(st.regs[usize::from(g)].clone());
                    }
                }
                rets.push((pcond, rv, st.mems));
            }
            X86Op::Jmp { target } => {
                if target <= pc {
                    let c = back_cnt.entry(target).or_insert(0);
                    *c += 1;
                    if *c >= x86.max_unroll {
                        overflow_conds.push(pcond);
                        continue;
                    }
                }
                worklist.entry(target).or_default().push((pcond, st));
            }
            X86Op::Jcc { cc, target } => {
                let csym = eval_byte_x86_cc(&st, cc);
                let tk = if pcond == "true" {
                    csym.clone()
                } else {
                    smt_and(&[pcond.clone(), csym.clone()])
                };
                let fl = if pcond == "true" {
                    smt_not(&csym)
                } else {
                    smt_and(&[pcond, smt_not(&csym)])
                };
                worklist
                    .entry(insn.next_pc)
                    .or_default()
                    .push((fl, st.clone()));
                if target <= pc {
                    let c = back_cnt.entry(target).or_insert(0);
                    *c += 1;
                    if *c >= x86.max_unroll {
                        overflow_conds.push(tk);
                    } else {
                        worklist.entry(target).or_default().push((tk, st));
                    }
                } else {
                    worklist.entry(target).or_default().push((tk, st));
                }
            }
            X86Op::MovImm { dst, imm, width64 } => {
                let v = if width64 {
                    bv_i64(imm, 64)
                } else {
                    bv_u64(u64::from(imm as u32), 64)
                };
                st.regs[usize::from(dst)] = b.define_bv(&tag, 64, &v);
                st.reg_buf[usize::from(dst)] = None;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::MovRegRm {
                reg,
                rm,
                bytes,
                signed,
            } => {
                let bh = match rm {
                    RmOperand::Reg(r) => st.reg_buf[usize::from(r)],
                    _ => None,
                };
                let v = step_byte_x86_rm_read(b, &st, rm, bytes, signed, &format!("{tag}_rd"))?;
                st.regs[usize::from(reg)] = v;
                st.reg_buf[usize::from(reg)] = bh;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::MovRmReg { rm, reg, bytes } => {
                let v = st.regs[usize::from(reg)].clone();
                let bh = st.reg_buf[usize::from(reg)];
                step_byte_x86_rm_write(b, &mut st, rm, &v, bytes, bh, &tag)?;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::Lea { reg, addr, width } => {
                let (ea, bh) = byte_x86_addr(&st, addr);
                let val = if width < 64 {
                    zero_extend(32, &extract(31, 0, &ea))
                } else {
                    ea
                };
                st.regs[usize::from(reg)] = b.define_bv(&tag, 64, &val);
                st.reg_buf[usize::from(reg)] = bh;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::AluRmReg { op, rm, reg, width } => {
                let l64 = step_byte_x86_rm_read(
                    b,
                    &st,
                    rm,
                    (width / 8) as u8,
                    false,
                    &format!("{tag}_rm"),
                )?;
                let l = extract(width - 1, 0, &l64);
                let r = extract(width - 1, 0, &st.regs[usize::from(reg)]);
                let dst = if matches!(op, X86AluOp::Cmp) {
                    None
                } else {
                    Some(rm)
                };
                apply_byte_x86_alu(b, &mut st, op, &l, &r, width, dst, &tag)?;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::AluRegRm { op, reg, rm, width } => {
                let l = extract(width - 1, 0, &st.regs[usize::from(reg)]);
                let r64 = step_byte_x86_rm_read(
                    b,
                    &st,
                    rm,
                    (width / 8) as u8,
                    false,
                    &format!("{tag}_rm"),
                )?;
                let r = extract(width - 1, 0, &r64);
                apply_byte_x86_alu(
                    b,
                    &mut st,
                    op,
                    &l,
                    &r,
                    width,
                    Some(RmOperand::Reg(reg)),
                    &tag,
                )?;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::AluRmImm { op, rm, imm, width } => {
                let l64 = step_byte_x86_rm_read(
                    b,
                    &st,
                    rm,
                    (width / 8) as u8,
                    false,
                    &format!("{tag}_rm"),
                )?;
                let l = extract(width - 1, 0, &l64);
                let r = bv_i64(imm, width);
                let dst = if matches!(op, X86AluOp::Cmp) {
                    None
                } else {
                    Some(rm)
                };
                apply_byte_x86_alu(b, &mut st, op, &l, &r, width, dst, &tag)?;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::TestRmReg { rm, reg, width } => {
                let l64 = step_byte_x86_rm_read(
                    b,
                    &st,
                    rm,
                    (width / 8) as u8,
                    false,
                    &format!("{tag}_tl"),
                )?;
                let l = extract(width - 1, 0, &l64);
                let r = extract(width - 1, 0, &st.regs[usize::from(reg)]);
                let res = b.define_bv(&format!("{tag}_tst"), width, &bvand(&l, &r));
                st.zf = bveq(&res, &bv_u64(0, width));
                st.sf = bveq(&extract(width - 1, width - 1, &res), "#b1");
                st.cf = "false".to_owned();
                st.of = "false".to_owned();
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::Setcc { cc, rm } => {
                let c = eval_byte_x86_cc(&st, cc);
                let v = smt_ite(&c, &bv_u64(1, 64), &bv_u64(0, 64));
                step_byte_x86_rm_write(b, &mut st, rm, &v, 1, None, &tag)?;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::VexMovGprToXmm { dst, rm, bytes } => {
                let v = step_byte_x86_rm_read(b, &st, rm, bytes, false, &format!("{tag}_g2x"))?;
                let bits = u16::from(bytes) * 8;
                let expr = zero_extend(256 - bits, &extract(bits - 1, 0, &v));
                st.ymms[usize::from(dst)] = b.define_bv(&tag, 256, &expr);
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::VexVecAlu {
                kind: crate::tv::x86_decode::VecAluKind::Xor,
                dst,
                lhs,
                rm,
                l,
                ..
            } => {
                let bits = if l != 0 { 256 } else { 128 };
                let r_bv = match rm {
                    RmOperand::Reg(r) => extract(bits - 1, 0, &st.ymms[usize::from(r)]),
                    _ => return Err(TvError::UnsupportedIr("mem xor in byte_x86".to_owned())),
                };
                let l_bv = extract(bits - 1, 0, &st.ymms[usize::from(lhs)]);
                let x = bvxor(&l_bv, &r_bv);
                let y = if bits == 128 { zero_extend(128, &x) } else { x };
                st.ymms[usize::from(dst)] = b.define_bv(&tag, 256, &y);
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            X86Op::VexFp(fp_op) => {
                step_byte_x86_vex_fp(b, &mut st, fp_op, &tag)?;
                worklist.entry(insn.next_pc).or_default().push((pcond, st));
            }
            other => {
                return Err(TvError::UnsupportedIr(format!(
                    "unsupported op in standalone QF_ABVFP bridge: {other:?}"
                )));
            }
        }
    }

    if rets.is_empty() {
        return Err(TvError::LoweringStructure(
            "no reachable ret in byte_x86".to_owned(),
        ));
    }
    let mut final_rets = Vec::with_capacity(ret_tys.len());
    for slot in 0..ret_tys.len() {
        let mut acc = rets.last().unwrap().1[slot].clone();
        for (c, vs, _) in rets[..rets.len() - 1].iter().rev() {
            acc = smt_ite(c, &vs[slot], &acc);
        }
        final_rets.push(b.define_bv(&format!("x86_ret_{slot}"), 64, &acc));
    }
    let mut final_mems = Vec::with_capacity(init_mems.len());
    for mi in 0..init_mems.len() {
        let mut acc = rets.last().unwrap().2[mi].clone();
        for (c, _, ms) in rets[..rets.len() - 1].iter().rev() {
            acc = smt_ite(c, &ms[mi], &acc);
        }
        final_mems.push(define_byte_array(b, &format!("x86_mem_{mi}"), &acc));
    }
    Ok((final_rets, final_mems, Vec::new(), overflow_conds))
}

/// Emits a complete standalone `QF_ABVFP` equivalence query over byte-addressed
/// `(Array (_ BitVec 64) (_ BitVec 8))` memory, `Gamma`, and bounded `Theta`.
pub fn emit_qf_abvfp_equivalence(
    ir: &Function,
    x86: &DecodedX86Func,
) -> Result<Smt2Query, TvError> {
    ir.validate()
        .map_err(|sig| TvError::InvalidIr(sig.to_string()))?;
    let mut b = SmtBuilder::new();
    b.mark_uses_fp();
    let root = &ir.regions[ir.root_region];
    let mut scalar_args = Vec::new();
    let mut env = BTreeMap::new();
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &ir.nodes[arg_id];
        if ir.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token() {
            env.insert(arg_id, bv_u64(0, 64));
            continue;
        }
        let sym = if node.ty == ElemTy::F32 {
            b.mark_uses_fp();
            let fp32 = b.declare_bv(&format!("in_arg_{}", scalar_args.len()), 32);
            b.define_bv(
                &format!("in_arg_{}_z64", scalar_args.len()),
                64,
                &zero_extend(32, &fp32),
            )
        } else {
            let s = b.declare_bv(&format!("in_arg_{}", scalar_args.len()), 64);
            let mut dom = node.ty.natural_domain();
            if let Some(p) = ir.params.get(idx) {
                dom = dom.meet(p.domain);
            }
            if let Some(h) = node.domain_hint {
                dom = dom.meet(h);
            }
            b.assert_value_domain(&s, node.ty, dom);
            s
        };
        env.insert(arg_id, sym.clone());
        scalar_args.push(sym);
    }
    let mut buf_lens = Vec::with_capacity(ir.bufs.len());
    let mut init_mems = Vec::with_capacity(ir.bufs.len());
    for decl in &ir.bufs {
        let l = b.declare_bv(&format!("buf_len_{}", decl.id), 64);
        if let Some(k) = decl.known_len() {
            b.assert(&bveq(&l, &bv_u64(k as u64, 64)));
        } else {
            b.assert_value_domain(
                &l,
                ElemTy::U64,
                crate::ir::ValueDomain::range(0, i128::from(i64::MAX)),
            );
        }
        buf_lens.push(l);
        init_mems.push(declare_byte_array(&mut b, &format!("byte_mem_{}", decl.id)));
    }
    let max_u = x86.max_unroll.min(DEFAULT_MAX_THETA_UNROLL).max(1);
    let mut ir_ctx = ByteMemIrCtx {
        builder: &mut b,
        func: ir,
        buf_lens: &buf_lens,
        mems: init_mems.clone(),
        env,
        concrete: BTreeMap::new(),
        tuple_outs: BTreeMap::new(),
        tuple_conc: BTreeMap::new(),
        bound_preconds: Vec::new(),
        partition: Vec::new(),
        theta_depth: 0,
        max_unroll: max_u,
    };
    let raw_ir_rets = ir_ctx.encode_region(ir.root_region)?;
    let ir_rets: Vec<String> = ir
        .return_tys
        .iter()
        .enumerate()
        .filter(|(_, ty)| !ty.is_mem_token())
        .map(|(i, _)| raw_ir_rets[i].clone())
        .collect();
    let ir_mems = ir_ctx.mems;
    let ir_bounds = ir_ctx.bound_preconds;
    let partition = ir_ctx.partition;
    for p in ir_bounds {
        b.assert(&p);
    }
    let (x86_rets, x86_mems, traps, overflows) =
        run_byte_x86(&mut b, ir, x86, &scalar_args, &buf_lens, &init_mems)?;
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    let mut mismatch_terms = Vec::new();
    mismatch_terms.extend(traps);
    mismatch_terms.extend(overflows);
    let mut ret_eq = Vec::new();
    for ((ir_r, x86_r), &ty) in ir_rets.iter().zip(x86_rets.iter()).zip(ret_tys.iter()) {
        ret_eq.push(return_values_equal(ir_r, x86_r, ty));
    }
    if !ret_eq.is_empty() {
        mismatch_terms.push(smt_not(&smt_and(&ret_eq)));
    }
    for (im, xm) in ir_mems.iter().zip(x86_mems.iter()) {
        if im != xm {
            mismatch_terms.push(bvne(im, xm));
        }
    }
    let goal = if mismatch_terms.is_empty() {
        "false".to_owned()
    } else {
        smt_or(&mismatch_terms)
    };
    let mut script = b.render_body(DEFAULT_Z3_TIMEOUT_MS);
    script.push_str(&format!("(assert {goal})\n"));
    let logic = if script.contains("(set-logic ALL)") || script.contains("(set-logic QF_ABVFP)") {
        "QF_ABVFP"
    } else if script.contains("(set-logic QF_BVFP)") {
        "QF_BVFP"
    } else if script.contains("(set-logic QF_ABV)") {
        "QF_ABV"
    } else {
        "QF_BV"
    };
    Ok(Smt2Query {
        logic,
        script,
        partition,
        goal,
    })
}

/// Verifies a standalone `QF_ABVFP` query emitted by [`emit_qf_abvfp_equivalence`].
pub fn verify_qf_abvfp_equivalence(
    ir: &Function,
    x86: &DecodedX86Func,
    z3_path: Option<&Path>,
    timeout_ms: u64,
) -> Result<TvVerdict, TvError> {
    let q = emit_qf_abvfp_equivalence(ir, x86)?;
    let eff_ms = if timeout_ms == 0 {
        DEFAULT_Z3_TIMEOUT_MS
    } else {
        u32::try_from(timeout_ms).unwrap_or(u32::MAX)
    };
    let timeout_line = format!("(set-option :timeout {eff_ms})");
    let default_line = format!("(set-option :timeout {DEFAULT_Z3_TIMEOUT_MS})");
    let script = q.script.replacen(&default_line, &timeout_line, 1);
    let z3_bin = match z3_path {
        Some(p) => p
            .to_str()
            .ok_or_else(|| TvError::Z3Unavailable("non-UTF8 z3 path".to_owned()))?
            .to_owned(),
        None => std::env::var("ZERO_TV_Z3")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| resolve_z3_executable().to_owned()),
    };
    if q.partition.len() > 1 && eff_ms > 50 {
        let base = script
            .strip_suffix(&format!("(assert {})\n", q.goal))
            .unwrap_or(&script);
        let exhaust = format!("{base}(assert {})\n", smt_not(&smt_or(&q.partition)));
        if run_z3_query_with(&z3_bin, &exhaust)? == TvVerdict::ProvenEquivalent {
            for cell in &q.partition {
                let slice = format!(
                    "{base}(assert {})\n",
                    smt_and(&[cell.clone(), q.goal.clone()])
                );
                match run_z3_query_with(&z3_bin, &slice)? {
                    TvVerdict::ProvenEquivalent => {}
                    other => return Ok(other),
                }
            }
            return Ok(TvVerdict::ProvenEquivalent);
        }
    }
    run_z3_query_with(&z3_bin, &script)
}
