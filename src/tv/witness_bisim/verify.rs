//! Untrusted-witness local bisimulation verifier (`+0` TCB).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::ir::{BufAccess, ElemTy, Function};
use crate::tv::rvsdg_bv::{
    SharedBvInputs, allocate_shared_inputs, encode_function_bv, return_values_equal,
};
use crate::tv::smt2::{
    SmtBuilder, TvError, TvVerdict, Z3Session, bv_u64, bveq, check_sat_cmd_for_body, extract,
    interpret_z3_status_in_session, resolve_z3_bin, smt_and, smt_ite, smt_not, smt_or, zero_extend,
};
use crate::tv::smt2_fp_mem::{fp_cse::resolve_lo32, upgrade_fp_logic};
use crate::tv::x86_decode::decode::decode_insn;
use crate::tv::x86_decode::{RAX, RDX, X86_ABI_ARGS};

use super::schema::{UntrustedWitness, WitnessBisimReceipt, WitnessLoc};
use super::step::step_decoded_insn;
use super::step_alu::LocalFlags;
use super::step_mem::{LocalState, LocalVal, StepOutcome};
use super::theta::verify_single_theta;
use super::validate::{extract_elf_text, validate_abi_against_ir, validate_coverage_and_decode};

const MAX_LOCAL_DAG_STEPS: usize = 4096;

pub(super) fn init_local_state(
    b: &mut SmtBuilder,
    ir: &Function,
    w: &UntrustedWitness,
    inputs: &SharedBvInputs,
) -> Result<LocalState, TvError> {
    let mut regs: [LocalVal; 16] =
        std::array::from_fn(|r| LocalVal::sym(b.declare_bv(&format!("wb_ir{r}"), 64)));
    let mut stack = BTreeMap::new();
    let put = |loc: WitnessLoc,
               val: LocalVal,
               regs: &mut [LocalVal; 16],
               stk: &mut BTreeMap<i64, LocalVal>| {
        match loc {
            WitnessLoc::Gpr(r) => regs[usize::from(r)] = val,
            WitnessLoc::StackSlot(s) => {
                stk.insert(i64::from(s), val);
            }
            _ => {}
        }
    };
    for &(bi, loc) in &w.abi.buf_ptrs {
        let base = 0x0040_1000u64 + u64::from(bi) * 0x10000u64;
        let bv = b.define_bv(&format!("wb_bp{bi}"), 64, &bv_u64(base, 64));
        put(
            loc,
            LocalVal::ptr_val(bv, usize::from(bi), 0, Some(base)),
            &mut regs,
            &mut stack,
        );
    }
    for &(bi, loc) in &w.abi.buf_lens {
        let lbv = inputs
            .buf_lens
            .get(usize::from(bi))
            .cloned()
            .ok_or_else(|| TvError::InvalidIr(format!("missing buf_len {bi}")))?;
        put(loc, LocalVal::sym(lbv), &mut regs, &mut stack);
    }
    let mut ymms: [String; 16] = std::array::from_fn(|r| b.declare_bv(&format!("wb_iy{r}"), 256));
    let mut s_idx = 0usize;
    for (idx, &arg_id) in ir.regions[ir.root_region].arguments.iter().enumerate() {
        let node = &ir.nodes[arg_id];
        if ir.params.get(idx).and_then(|p| p.buf).is_some() || node.ty.is_mem_token() {
            continue;
        }
        let sym = inputs
            .scalar_args
            .get(s_idx)
            .cloned()
            .ok_or_else(|| TvError::InvalidIr("missing scalar arg".to_owned()))?;
        let loc = w.abi.scalar_params[s_idx].2;
        if let WitnessLoc::Xmm(xr) = loc {
            ymms[usize::from(xr)] = b.define_bv(
                &format!("wb_ix{xr}"),
                256,
                &zero_extend(224, &resolve_lo32(b, &sym)),
            );
        } else {
            let mut dom = node.ty.natural_domain();
            if let Some(p) = ir.params.get(idx) {
                dom = dom.meet(p.domain);
            }
            if let Some(h) = node.domain_hint {
                dom = dom.meet(h);
            }
            let conc = (dom.lo == dom.hi && !dom.is_empty()).then_some(dom.lo as u64);
            put(
                loc,
                LocalVal {
                    bv: sym,
                    concrete: conc,
                    ptr: None,
                    stack_off: None,
                },
                &mut regs,
                &mut stack,
            );
        }
        s_idx += 1;
    }
    let _ = X86_ABI_ARGS;
    Ok(LocalState {
        regs,
        ymms,
        flags: LocalFlags::initial(),
        rsp_off: 0,
        stack,
        vec_stack: BTreeMap::new(),
        mems: inputs.initial_mems.clone(),
    })
}

pub(super) struct ExecDagResult {
    pub stopped: BTreeMap<usize, Vec<(String, LocalState)>>,
    pub ret_arms: Vec<(String, LocalState)>,
    pub trap_conds: Vec<String>,
}

pub(super) fn exec_dag_to_stops(
    b: &mut SmtBuilder,
    ir: &Function,
    text: &[u8],
    code_len: usize,
    start_pc: usize,
    init: LocalState,
    stop_pcs: &BTreeSet<usize>,
    allowed_back_pc: Option<usize>,
    prefix: &str,
) -> Result<ExecDagResult, TvError> {
    let mut worklist: BTreeMap<usize, Vec<(String, LocalState)>> = BTreeMap::new();
    worklist.insert(start_pc, vec![("true".to_owned(), init)]);
    let (mut stopped, mut ret_arms, mut trap_conds, mut steps) = (
        BTreeMap::<usize, Vec<(String, LocalState)>>::new(),
        Vec::new(),
        Vec::new(),
        0usize,
    );
    while let Some((pc, arms)) = worklist.pop_first() {
        if stop_pcs.contains(&pc) && (steps > 0 || pc != start_pc) {
            stopped.entry(pc).or_default().extend(arms);
            continue;
        }
        if pc >= code_len {
            return Err(TvError::LoweringStructure(format!("pc {pc} >= {code_len}")));
        }
        steps += 1;
        if steps > MAX_LOCAL_DAG_STEPS {
            return Err(TvError::LoweringStructure("DAG step limit".to_owned()));
        }
        let mut st = LocalState::merge_arms(b, &format!("{prefix}_j{steps}"), &arms)?;
        let pcond = if arms.len() == 1 {
            arms[0].0.clone()
        } else {
            let cs: Vec<String> = arms.iter().map(|(c, _)| c.clone()).collect();
            b.define_bool(&format!("{prefix}_pc{steps}"), &smt_or(&cs))
        };
        let insn = decode_insn(text, pc)?;
        let tag = format!("{prefix}_s{steps}");
        let mut push_tgt = |tgt: usize, cond: String, state: LocalState| -> Result<(), TvError> {
            if stop_pcs.contains(&tgt) {
                stopped.entry(tgt).or_default().push((cond, state));
            } else if tgt <= pc && allowed_back_pc != Some(tgt) {
                return Err(TvError::LoweringStructure(format!(
                    "unexpected back-edge {pc}->{tgt}"
                )));
            } else {
                worklist.entry(tgt).or_default().push((cond, state));
            }
            Ok(())
        };
        match step_decoded_insn(b, &mut st, ir, text, code_len, &insn, &tag)? {
            StepOutcome::Next(nxt) | StepOutcome::Jmp(nxt) => push_tgt(nxt, pcond, st)?,
            StepOutcome::Ret => ret_arms.push((pcond, st)),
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
                push_tgt(fall, fl, st.clone())?;
                push_tgt(taken, tk, st)?;
            }
        }
    }
    Ok(ExecDagResult {
        stopped,
        ret_arms,
        trap_conds,
    })
}

/// Extracts x86-64 ABI return bitvectors (`XMM0` / `RAX` / `RDX`) for `ret_tys`.
pub(crate) fn extract_hw_return_slots(
    b: &mut SmtBuilder,
    ret_tys: &[ElemTy],
    rax_bv: &str,
    rdx_bv: &str,
    ymm0_bv: &str,
    tag: &str,
) -> Vec<String> {
    if ret_tys.len() >= 2 && ret_tys[0] == ElemTy::F32 && ret_tys[1] == ElemTy::F32 {
        return vec![
            b.define_bv(
                &format!("{tag}_r0"),
                64,
                &zero_extend(32, &extract(31, 0, ymm0_bv)),
            ),
            b.define_bv(
                &format!("{tag}_r1"),
                64,
                &zero_extend(32, &extract(63, 32, ymm0_bv)),
            ),
        ];
    }
    ret_tys
        .iter()
        .take(2)
        .enumerate()
        .map(|(slot, &rty)| {
            if rty == ElemTy::F32 {
                b.define_bv(
                    &format!("{tag}_r{slot}"),
                    64,
                    &zero_extend(32, &resolve_lo32(b, ymm0_bv)),
                )
            } else if slot == 0 || ret_tys[0] == ElemTy::F32 {
                rax_bv.to_owned()
            } else {
                rdx_bv.to_owned()
            }
        })
        .collect()
}

pub(super) fn extract_hw_returns(
    b: &mut SmtBuilder,
    ir: &Function,
    st: &LocalState,
    tag: &str,
) -> Vec<String> {
    let ret_tys: Vec<ElemTy> = ir
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    extract_hw_return_slots(
        b,
        &ret_tys,
        &st.regs[usize::from(RAX)].bv,
        &st.regs[usize::from(RDX)].bv,
        &st.ymms[0],
        tag,
    )
}

pub(super) fn run_negated_check(
    sess: &mut Z3Session,
    b: &mut SmtBuilder,
    neg_prop: &str,
    timeout_ms: u32,
    uses_fp: bool,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<TvVerdict, TvError> {
    b.assert(neg_prop);
    let body = crate::tv::smt2_prune::prune_and_ackermannize(&b.render_body(timeout_ms));
    let body_has_fp = uses_fp && (body.contains("(_ FloatingPoint") || body.contains("(fp."));
    let eff_body = if uses_fp && !body_has_fp {
        let bv_logic =
            if body.contains("Array") || body.contains("(select ") || body.contains("(store ") {
                "(set-logic QF_ABV)"
            } else {
                "(set-logic QF_BV)"
            };
        Cow::Owned(body.replacen("(set-logic ALL)", bv_logic, 1).replacen(
            "(set-logic QF_BVFP)",
            bv_logic,
            1,
        ))
    } else {
        Cow::Borrowed(body.as_str())
    };
    let cmd = if body_has_fp {
        if body.len() <= 8_192 {
            "(check-sat-using (or-else (try-for (then simplify solve-eqs ackermannize_bv fpa2bv aig bit-blast (if is-propositional sat smt)) 150) (then simplify solve-eqs smt)))\n".to_owned()
        } else {
            "(check-sat-using (then simplify solve-eqs smt))\n".to_owned()
        }
    } else if uses_fp && eff_body.len() <= 2_500 {
        "(check-sat)\n".to_owned()
    } else {
        check_sat_cmd_for_body(&eff_body, false)
    };
    let raw = format!("{eff_body}\n{cmd}");
    let script = if body_has_fp {
        upgrade_fp_logic(&raw)
    } else {
        Cow::Borrowed(raw.as_str())
    };
    let t0 = Instant::now();
    let out = sess.run_query(&script)?;
    let ms = t0.elapsed().as_millis() as u64;
    *total_ms += ms;
    *max_ms = (*max_ms).max(ms);
    interpret_z3_status_in_session(sess, &out)
}

pub(super) fn val_eq_for_ty(a: &str, b: &str, ty: ElemTy) -> String {
    let bits = ty.bits();
    if ty == ElemTy::F32 || ty == ElemTy::Bool || bits == 0 || bits >= 64 {
        return_values_equal(a, b, ty)
    } else {
        bveq(
            &extract(u16::from(bits) - 1, 0, a),
            &extract(u16::from(bits) - 1, 0, b),
        )
    }
}

fn verify_acyclic(
    ir: &Function,
    text: &[u8],
    w: &UntrustedWitness,
    sess: &mut Z3Session,
    timeout_ms: u32,
    uses_fp: bool,
    total_ms: &mut u64,
    max_ms: &mut u64,
) -> Result<WitnessBisimReceipt, TvError> {
    let mut b = SmtBuilder::new();
    if uses_fp {
        b.mark_uses_fp();
    }
    let inputs = allocate_shared_inputs(&mut b, ir)?;
    let ir_res = encode_function_bv(&mut b, ir, "ir", &inputs)?;
    let init = init_local_state(&mut b, ir, w, &inputs)?;
    let dag = exec_dag_to_stops(
        &mut b,
        ir,
        text,
        w.code_len,
        w.entry_pc,
        init,
        &BTreeSet::new(),
        None,
        "hw",
    )?;
    if dag.ret_arms.is_empty() {
        return Err(TvError::LoweringStructure(
            "acyclic function reached no Ret".to_owned(),
        ));
    }
    let mut eq_arms = Vec::with_capacity(dag.ret_arms.len());
    for (idx, (cond, st)) in dag.ret_arms.iter().enumerate() {
        if st.rsp_off != 0 {
            return Err(TvError::LoweringStructure(format!(
                "rsp_off {} at Ret",
                st.rsp_off
            )));
        }
        let hw_rets = extract_hw_returns(&mut b, ir, st, &format!("hw_ret{idx}"));
        if hw_rets.len() != ir_res.returns.len() {
            return Err(TvError::LoweringStructure("ret arity mismatch".to_owned()));
        }
        let mut conj = Vec::new();
        for (k, (ir_r, hw_r)) in ir_res.returns.iter().zip(&hw_rets).enumerate() {
            let rty = ir
                .return_tys
                .iter()
                .copied()
                .filter(|t| !t.is_mem_token())
                .nth(k)
                .unwrap_or(ElemTy::I64);
            conj.push(val_eq_for_ty(ir_r, hw_r, rty));
        }
        for (bi, decl) in ir.bufs.iter().enumerate() {
            if matches!(decl.access, BufAccess::MutNoAlias) {
                conj.push(bveq(&st.mems[bi], &ir_res.final_mems[bi]));
            }
        }
        eq_arms.push(smt_ite(
            cond,
            &if conj.is_empty() {
                "true".to_owned()
            } else {
                smt_and(&conj)
            },
            "true",
        ));
    }
    let no_traps = if dag.trap_conds.is_empty() {
        "true".to_owned()
    } else {
        smt_not(&smt_or(&dag.trap_conds))
    };
    let verdict = run_negated_check(
        sess,
        &mut b,
        &smt_not(&smt_and(&[no_traps, smt_and(&eq_arms)])),
        timeout_ms,
        uses_fp,
        total_ms,
        max_ms,
    )?;
    Ok(WitnessBisimReceipt {
        verified_steps: w.steps.len(),
        total_z3_ms: *total_ms,
        max_step_ms: *max_ms,
        verdict,
    })
}

/// Verify an ELF64 artifact against `ir` using an untrusted `UntrustedWitness`.
pub fn verify_with_witness(
    ir: &Function,
    elf: &[u8],
    witness: &UntrustedWitness,
    timeout_ms: u64,
) -> Result<WitnessBisimReceipt, TvError> {
    let text = extract_elf_text(elf)?;
    validate_abi_against_ir(ir, witness)?;
    let blk_map = validate_coverage_and_decode(ir, text, witness)?;
    let uses_fp =
        ir.nodes.iter().any(|n| n.ty == ElemTy::F32) || ir.return_tys.contains(&ElemTy::F32);
    let z3_bin = resolve_z3_bin(None)?;
    let mut sess = Z3Session::spawn(&z3_bin)?;
    let timeout_u32 = u32::try_from(timeout_ms.max(1)).unwrap_or(u32::MAX);
    let (mut total_ms, mut max_ms) = (0u64, 0u64);
    match witness.loop_cutpoints.as_slice() {
        [] => verify_acyclic(
            ir,
            text,
            witness,
            &mut sess,
            timeout_u32,
            uses_fp,
            &mut total_ms,
            &mut max_ms,
        ),
        [cp] => verify_single_theta(
            ir,
            text,
            witness,
            cp,
            &blk_map,
            &mut sess,
            timeout_u32,
            uses_fp,
            &mut total_ms,
            &mut max_ms,
        ),
        _ => Err(TvError::UnsupportedIr(
            "multi-Theta cutpoint verification not yet enabled".to_owned(),
        )),
    }
}
