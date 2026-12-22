//! Live End-to-End Unmodified SOMA Native Loop Execution & Real Monoid Vectorization
//! Harness (`--soma-exec <dir>`).
//!
//! Composes `zero-fe` MIR/permissive lowering + `classify_hot_path_theta`,
//! `zero-opt` `split_pure_hot_path_cold_exit_thetas` + `prove_and_optimize` +
//! `classify_monoid_theta` / `classify_vec_algebra`, `zero-asm` `select_function` +
//! `compile_x86_64_object` + `compile_x86_64_exec_with_hosts`, `zero-tcb`
//! `verify_all`, and `zero-ir` `Function::eval_with_host` + `HostEffectReplayTable`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::asm::target::TargetCpu;
use crate::asm::{ExecHostStub, ExecSpec, LoweredFunction, compile_x86_64_exec_with_hosts};
use crate::audit::scanner::{load_crate_sources, scan_module_items};
use crate::cli::closed_loop::{ClosedLoopAuditReport, audit_crate_dir_closed_loop};
use crate::fe::loop_norm::{HotPathThetaClass, classify_hot_path_theta};
use crate::ir::LoopSelectorId;
use crate::ir::{ElemTy, Function, HostOracle, NodeId, Op, RecordingOracle, RvsdgModule};
use crate::opt::VerifiedOptResult;
use crate::opt::hot_path_split::split_pure_hot_path_cold_exit_thetas;
use crate::opt::monoid_vec::{classify_monoid_theta, classify_vec_algebra};
use crate::tcb::verify_all;

use crate::cli::bench_h2h::H2hFormat;
use crate::cli::h2h_soma::ops::branch_scan::has_vex_compute_insn;
use crate::cli::h2h_soma::ops::replay::{build_inputs_for_attempt, ret_mask};
use crate::cli::h2h_zipf::splitmix64;
use crate::cli::run_elf_exec_with_timeout;
use crate::cli::scorecard::funnel::{
    build_mir_lookup_verbose, bump_rejection, lower_fn_for_funnel, verify_tcb_bundle_for_corpus,
};

const SOMA_EXEC_SEED: u64 = 0x50AA_E8EC_2026_0303;
const MAX_SAMPLE_ROWS: usize = 32;
const EXEC_WATCHDOG: Duration = Duration::from_millis(250);
const MAX_HOST_CALLS_FUEL: usize = 65_536;
const MAX_FULL_OPT_NODES: usize = 320;
const MAX_FULL_OPT_REGIONS: usize = 32;

/// Ranked blocker histogram entry for non-executed or non-vectorized loops.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaExecBlocker {
    pub reason: String,
    pub count: usize,
}

/// Summary row for a natively executed SOMA loop passing `ET_EXEC == eval_with_host`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaExecSample {
    pub fn_name: String,
    pub source_file: String,
    pub hot_class: &'static str,
    pub hot_splits: usize,
    pub host_calls: usize,
    pub monoid_vex: bool,
    pub s1_out: u64,
    pub s2_out: u64,
}

/// Full report emitted by `--soma-exec <dir>` and `run_soma_native_exec`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomaExecReport {
    pub source_dir: String,
    pub total_fns: usize,
    pub fe_lowered_fns: usize,
    pub theta_fns: usize,
    pub pure_whole_thetas: usize,
    pub pure_hot_cold_exit_thetas: usize,
    pub impure_hot_path_thetas: usize,
    pub hot_split_count: usize,
    pub tcb_verified_loops: usize,
    pub native_exec_loops: usize,
    pub real_monoid_hits: usize,
    pub parity_mismatches: usize,
    pub worker_panics: usize,
    pub elapsed_ms: u64,
    pub top_blockers: Vec<SomaExecBlocker>,
    pub executed_samples: Vec<SomaExecSample>,
}

/// Outcome of compiling and natively executing one loop against `Function::eval_with_host`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoopParityOutcome {
    Matched {
        s1_out: u64,
        s2_out: u64,
        host_calls: usize,
        counterfactual_diff: bool,
    },
    Mismatch {
        detail: String,
    },
    Skipped {
        reason: &'static str,
    },
}

/// Deterministic `op_tag`-keyed host stub model matching x86-64 `ExecHostStub` bytes
/// with Rust `HostOracle::invoke`.
#[derive(Clone, Debug)]
pub struct SomaHostStubSpec {
    pub op_tag: u16,
    pub mix_rdi: bool,
    pub bool_ret: bool,
    pub xor_mask: u32,
    pub add_imm: i32,
    pub tag_const: i64,
}

impl SomaHostStubSpec {
    /// Emits native x86-64 machine bytes preserving all callee-saved registers.
    #[must_use]
    pub fn to_x86_stub(&self) -> ExecHostStub {
        let mut code = Vec::with_capacity(28);
        if self.mix_rdi {
            // mov rax, rdi; and rax, 0x1F; xor rax, xor_mask; add rax, add_imm; [and rax, 1;] ret
            code.extend_from_slice(&[0x48, 0x89, 0xF8]);
            code.extend_from_slice(&[0x48, 0x25, 0x1F, 0x00, 0x00, 0x00]);
            code.push(0x48);
            code.push(0x35);
            code.extend_from_slice(&self.xor_mask.to_le_bytes());
            code.push(0x48);
            code.push(0x05);
            code.extend_from_slice(&self.add_imm.to_le_bytes());
            if self.bool_ret {
                code.extend_from_slice(&[0x48, 0x83, 0xE0, 0x01]);
            }
            code.push(0xC3);
        } else {
            // movabs rax, tag_const; ret
            let c = if self.bool_ret {
                self.tag_const & 1
            } else {
                self.tag_const
            };
            code.extend_from_slice(&[0x48, 0xB8]);
            code.extend_from_slice(&c.to_le_bytes());
            code.push(0xC3);
        }
        ExecHostStub {
            op_tag: self.op_tag,
            code,
        }
    }

    /// Evaluates the exact same deterministic function in Rust for `HostOracle`.
    #[must_use]
    pub fn eval_rust(&self, args: &[i64]) -> i64 {
        let raw = if self.mix_rdi {
            let a0 = args.first().copied().unwrap_or(0) & 0x1F;
            (a0 ^ i64::from(self.xor_mask)).wrapping_add(i64::from(self.add_imm))
        } else {
            self.tag_const
        };
        if self.bool_ret { raw & 1 } else { raw }
    }
}

/// Deterministic `HostOracle` backed by `BTreeMap<u16, SomaHostStubSpec>`.
#[derive(Clone, Debug, Default)]
pub struct DeterministicHostOracle {
    pub specs: BTreeMap<u16, SomaHostStubSpec>,
}

impl DeterministicHostOracle {
    /// Builds matching `ExecHostStub` trampolines for `compile_x86_64_exec_with_hosts`.
    #[must_use]
    pub fn to_exec_stubs(&self) -> Vec<ExecHostStub> {
        self.specs
            .values()
            .map(SomaHostStubSpec::to_x86_stub)
            .collect()
    }
}

impl HostOracle for DeterministicHostOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        self.specs
            .get(&op_tag)
            .map_or(0, |spec| spec.eval_rust(args))
    }
}

struct OracleRef<'a> {
    inner: &'a mut dyn HostOracle,
    calls: usize,
    fuel_exhausted: bool,
}

impl HostOracle for OracleRef<'_> {
    fn invoke(&mut self, op_tag: u16, args: &[i64], bufs: &mut [Vec<u8>]) -> i64 {
        if self.calls >= MAX_HOST_CALLS_FUEL {
            self.fuel_exhausted = true;
            return 0;
        }
        self.calls += 1;
        self.inner.invoke(op_tag, args, bufs)
    }
}

fn eval_with_host_direct(
    opt_fn: &Function,
    scalars: &[i64],
    init_bufs: &[Vec<i64>],
    host_oracle: &mut dyn HostOracle,
) -> Result<
    (
        Vec<i64>,
        Vec<Vec<i64>>,
        crate::ir::HostEffectReplayTable,
        usize,
    ),
    &'static str,
> {
    let mut bufs_eval = init_bufs.to_vec();
    let mut rec = RecordingOracle::new(OracleRef {
        inner: host_oracle,
        calls: 0,
        fuel_exhausted: false,
    });
    let eval_raw = opt_fn
        .eval_with_host(scalars, &mut bufs_eval, &mut rec)
        .map_err(|_| "eval_fuel_or_fault")?;
    if rec.inner().fuel_exhausted {
        return Err("eval_fuel_exhausted");
    }
    let host_calls = rec.recorded().len();
    let replay = rec.into_replay_table();
    Ok((eval_raw, bufs_eval, replay, host_calls))
}

fn eval_with_host_guarded(
    opt_fn: &Function,
    scalars: &[i64],
    init_bufs: &[Vec<i64>],
    det_oracle: Option<&DeterministicHostOracle>,
    host_oracle: &mut dyn HostOracle,
) -> Result<
    (
        Vec<i64>,
        Vec<Vec<i64>>,
        crate::ir::HostEffectReplayTable,
        usize,
    ),
    &'static str,
> {
    let Some(oracle_owned) = det_oracle.cloned() else {
        return eval_with_host_direct(opt_fn, scalars, init_bufs, host_oracle);
    };
    let func_owned = opt_fn.clone();
    let scalars_owned = scalars.to_vec();
    let bufs_owned = init_bufs.to_vec();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut oracle_mut = oracle_owned;
        let res = eval_with_host_direct(&func_owned, &scalars_owned, &bufs_owned, &mut oracle_mut);
        let _ = tx.send(res);
    });
    match rx.recv_timeout(EXEC_WATCHDOG) {
        Ok(res) => res,
        Err(mpsc::RecvTimeoutError::Timeout) => Err("eval_fuel_exhausted"),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err("eval_worker_panic"),
    }
}

/// Builds a deterministic host oracle and matching x86-64 `ExecHostStub`s for every
/// `Op::HostEffect` present in `func`.
pub fn build_host_oracle_for_fn(func: &Function) -> Result<DeterministicHostOracle, &'static str> {
    let mut mix_ok: BTreeMap<u16, bool> = BTreeMap::new();
    let mut bool_ret: BTreeMap<u16, bool> = BTreeMap::new();
    for node in &func.nodes {
        if let Op::HostEffect { op_tag, args, .. } = &node.op {
            if args.len() > 6 {
                return Err("host_call_gt6_args");
            }
            if args.iter().any(|&a| func.nodes[a].ty.is_float()) {
                return Err("host_call_float_arg");
            }
            let can_mix = args.first().is_some_and(|&a| {
                !matches!(func.nodes[a].op, Op::BufPtr(_))
                    && matches!(func.nodes[a].ty, ElemTy::I64 | ElemTy::U64)
            });
            let entry = mix_ok.entry(*op_tag).or_insert(can_mix);
            *entry &= can_mix;
            let b_entry = bool_ret.entry(*op_tag).or_insert(false);
            *b_entry |= node.ty == ElemTy::Bool;
        }
    }
    let mut specs = BTreeMap::new();
    for (op_tag, mix_rdi) in mix_ok {
        let is_bool = bool_ret.get(&op_tag).copied().unwrap_or(false);
        let mut s = SOMA_EXEC_SEED ^ u64::from(op_tag).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let xor_mask = (splitmix64(&mut s) & 0x0F) as u32;
        let add_imm = ((splitmix64(&mut s) & 0x0F) + 3) as i32;
        let tag_const = if is_bool {
            (splitmix64(&mut s) & 1) as i64
        } else {
            ((splitmix64(&mut s) & 0x1F) + 3) as i64
        };
        specs.insert(
            op_tag,
            SomaHostStubSpec {
                op_tag,
                mix_rdi,
                bool_ret: is_bool,
                xor_mask,
                add_imm,
                tag_const,
            },
        );
    }
    Ok(DeterministicHostOracle { specs })
}

#[derive(Clone)]
struct LoopInputCase {
    scalars: Vec<i64>,
    bufs_i64: Vec<Vec<i64>>,
    bufs_u8: Vec<Vec<u8>>,
}

fn has_ptr_value_escape(func: &Function) -> bool {
    let is_ptr = |nid: NodeId| {
        func.nodes
            .get(nid)
            .is_some_and(|n| n.ty == ElemTy::Ptr || matches!(n.op, Op::BufPtr(_)))
    };
    if func.regions[func.root_region]
        .results
        .iter()
        .any(|&nid| is_ptr(nid))
    {
        return true;
    }
    let mut ops = Vec::new();
    for node in &func.nodes {
        match &node.op {
            Op::Cast { val, .. } => {
                if is_ptr(*val) {
                    return true;
                }
            }
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                if is_ptr(*pred) {
                    return true;
                }
                for &br in branches {
                    if let Some(reg) = func.regions.get(br) {
                        if reg.results.iter().enumerate().any(|(i, &res_id)| {
                            is_ptr(res_id) && output_tys.get(i).copied() != Some(ElemTy::Ptr)
                        }) {
                            return true;
                        }
                        if inputs.iter().enumerate().any(|(i, &inp_id)| {
                            is_ptr(inp_id) && reg.arguments.get(i).is_some_and(|&arg| !is_ptr(arg))
                        }) {
                            return true;
                        }
                    }
                }
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                if let Some(reg) = func.regions.get(*body) {
                    if reg.results.first().is_some_and(|&p| is_ptr(p)) {
                        return true;
                    }
                    if reg.results.iter().skip(1).enumerate().any(|(i, &res_id)| {
                        is_ptr(res_id) && output_tys.get(i).copied() != Some(ElemTy::Ptr)
                    }) {
                        return true;
                    }
                    if inputs.iter().enumerate().any(|(i, &inp_id)| {
                        is_ptr(inp_id) && reg.arguments.get(i).is_some_and(|&arg| !is_ptr(arg))
                    }) {
                        return true;
                    }
                }
            }
            Op::Project { owner, index } => {
                let out_ty = func.nodes.get(*owner).and_then(|o| match &o.op {
                    Op::Gamma { output_tys, .. } | Op::Theta { output_tys, .. } => {
                        output_tys.get(*index).copied()
                    }
                    _ => None,
                });
                if out_ty == Some(ElemTy::Ptr) && node.ty != ElemTy::Ptr {
                    return true;
                }
            }
            Op::HostEffect { args, .. } => {
                // `DeterministicHostOracle` reads `args[0]` only for `I64 | U64` nodes;
                // reject `BufPtr` nodes masquerading with non-`Ptr` scalar types.
                if args
                    .iter()
                    .any(|&a| is_ptr(a) && func.nodes[a].ty != ElemTy::Ptr)
                {
                    return true;
                }
            }
            Op::RegionArg { .. }
            | Op::ConstInt(_)
            | Op::ConstF32(_)
            | Op::MemInit
            | Op::BufPtr(_)
            | Op::SliceLen(_) => {}
            _ => {
                ops.clear();
                node.op.operands(&mut ops);
                if ops.iter().any(|&op_id| is_ptr(op_id)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Validates that `func` and `lowered` have a supported native execution signature
/// without pointer-value escapes into scalar operations or return slots.
pub fn check_exec_signature(
    func: &Function,
    lowered: &LoweredFunction,
) -> Result<(), &'static str> {
    if lowered.return_tys.len() > 2 {
        return Err("exec_gt2_returns");
    }
    if lowered.return_tys.is_empty() && lowered.buf_count == 0 {
        return Err("exec_void_no_buf");
    }
    for &rt in &lowered.return_tys {
        if rt.is_float() || rt == ElemTy::Ptr || (!rt.is_int() && rt != ElemTy::Bool) {
            return Err("exec_unsupported_ret_ty");
        }
    }
    for p in &func.params {
        if let Some(bid) = p.buf {
            let Some(b) = func.bufs.get(usize::from(bid)) else {
                return Err("exec_invalid_buf_param");
            };
            if !b.elem_ty.is_int() && b.elem_ty != ElemTy::Bool {
                return Err("exec_unsupported_buf_elem");
            }
        } else if !p.ty.is_mem_token() && !p.ty.is_int() && p.ty != ElemTy::Bool {
            return Err("exec_unsupported_scalar_param");
        }
    }
    if has_ptr_value_escape(func) {
        return Err("exec_ptr_value_escape");
    }
    Ok(())
}

fn build_loop_input_case(func: &Function, rng: &mut u64, attempt: usize) -> Option<LoopInputCase> {
    let (scalars, bufs_i64, bufs_u8) = build_inputs_for_attempt(func, rng, attempt)?;
    Some(LoopInputCase {
        scalars,
        bufs_i64,
        bufs_u8,
    })
}

fn encode_buf_le(func: &Function, buf_idx: usize, vals: &[i64]) -> Vec<u8> {
    let eb = func
        .bufs
        .get(buf_idx)
        .map_or(8, |b| usize::from(b.elem_ty.bytes().max(1)));
    vals.iter()
        .flat_map(|&v| (v as u64).to_le_bytes().into_iter().take(eb))
        .collect()
}

fn extract_non_mem_outputs(func: &Function, eval_raw: &[i64]) -> Vec<u64> {
    let root = &func.regions[func.root_region];
    let mut out = Vec::new();
    for (idx, &nid) in root.results.iter().enumerate() {
        let ty = func.nodes[nid].ty;
        if !ty.is_mem_token()
            && let Some(&val) = eval_raw.get(idx)
        {
            out.push((val as u64) & ret_mask(ty));
        }
    }
    out
}

fn run_one_input_parity(
    tag: &str,
    orig_func: &Function,
    opt: &VerifiedOptResult,
    lowered: &LoweredFunction,
    det_oracle: Option<&DeterministicHostOracle>,
    host_oracle: &mut dyn HostOracle,
    host_stubs: &[ExecHostStub],
    case: &LoopInputCase,
) -> Result<Result<(u64, usize), String>, &'static str> {
    let opt_fn = &opt.optimized.func;
    let (eval_raw, bufs_eval, mut replay, host_calls) = eval_with_host_guarded(
        opt_fn,
        &case.scalars,
        &case.bufs_i64,
        det_oracle,
        host_oracle,
    )?;
    let mut bufs_replay = case.bufs_i64.clone();
    let Ok(replay_raw) = opt_fn.eval_with_host(&case.scalars, &mut bufs_replay, &mut replay) else {
        return Ok(Err("replay_table_eval_failed".to_owned()));
    };
    if replay.desync_count() != 0 || replay.remaining() != 0 || replay_raw != eval_raw {
        return Ok(Err(format!(
            "HostEffectReplayTable desync={} remaining={}",
            replay.desync_count(),
            replay.remaining()
        )));
    }

    let spec = ExecSpec {
        buf_inputs: case.bufs_u8.clone(),
        scalar_args: case.scalars.clone(),
        bench_iters: 1,
        batch_blocks: 1,
        ..ExecSpec::default()
    };
    let Ok(exec) = compile_x86_64_exec_with_hosts(lowered, &spec, host_stubs) else {
        return Err("exec_compile_rejected");
    };
    let in_mod = RvsdgModule::single(orig_func.clone());
    let opt_mod = RvsdgModule::single(opt_fn.clone());
    if verify_all(
        &in_mod,
        &opt_mod,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &exec.witness,
    )
    .is_err()
    {
        return Err("exec_tcb_verify_rejected");
    }

    let stdout = match run_elf_exec_with_timeout(tag, &exec.elf_bytes, EXEC_WATCHDOG) {
        Ok((out, _)) => out,
        Err(e) if e.starts_with("exec_timeout:") => return Err("exec_timeout"),
        Err(_) => return Ok(Err("native_exec_runtime_fault".to_owned())),
    };

    if lowered.return_tys.is_empty() && lowered.buf_count > 0 {
        let last = lowered.buf_count - 1;
        let Some(last_buf) = bufs_eval.get(last) else {
            return Err("exec_non_param_buf");
        };
        let expected_bytes = encode_buf_le(opt_fn, last, last_buf);
        if stdout.len() < expected_bytes.len() || stdout[..expected_bytes.len()] != expected_bytes {
            return Ok(Err(format!(
                "buf[{last}] parity mismatch (stdout_len={}, exp_len={})",
                stdout.len(),
                expected_bytes.len()
            )));
        }
        let mut digest = 0u64;
        for &b in &expected_bytes {
            digest = digest.wrapping_mul(131).wrapping_add(u64::from(b));
        }
        return Ok(Ok((digest, host_calls)));
    }

    let expected = extract_non_mem_outputs(opt_fn, &eval_raw);
    if expected.is_empty() || stdout.len() < expected.len() * 8 {
        return Ok(Err(format!(
            "stdout length {} < {} bytes",
            stdout.len(),
            expected.len() * 8
        )));
    }
    for (idx, &exp_val) in expected.iter().enumerate() {
        let ty = lowered.return_tys[idx];
        let raw = u64::from_le_bytes(
            stdout[idx * 8..(idx + 1) * 8]
                .try_into()
                .map_err(|_| "exec_stdout_slice")?,
        );
        let live_val = raw & ret_mask(ty);
        if live_val != exp_val {
            return Ok(Err(format!(
                "ret[{idx}] parity mismatch: live={live_val:#x} eval_with_host={exp_val:#x}"
            )));
        }
    }
    Ok(Ok((expected[0], host_calls)))
}

fn check_loop_parity_impl(
    tag_prefix: &str,
    orig_func: &Function,
    opt: &VerifiedOptResult,
    lowered: &LoweredFunction,
    det_oracle: Option<&DeterministicHostOracle>,
    host_oracle: &mut dyn HostOracle,
    host_stubs: &[ExecHostStub],
    idx_seed: u64,
) -> LoopParityOutcome {
    if let Err(reason) = check_exec_signature(&opt.optimized.func, lowered) {
        return LoopParityOutcome::Skipped { reason };
    }
    let mut rng = SOMA_EXEC_SEED ^ idx_seed.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let mut first_ok: Option<(u64, usize)> = None;
    let mut second_ok: Option<(u64, usize)> = None;
    let mut last_skip_reason = "eval_fuel_or_fault";

    let attempts: Vec<usize> = (16..20).chain(1..5).collect();
    for (step_idx, attempt) in attempts.into_iter().enumerate() {
        let Some(case) = build_loop_input_case(&opt.optimized.func, &mut rng, attempt) else {
            last_skip_reason = "exec_input_gen_failed";
            continue;
        };
        let tag = format!("{tag_prefix}_s{step_idx}");
        match run_one_input_parity(
            &tag,
            orig_func,
            opt,
            lowered,
            det_oracle,
            host_oracle,
            host_stubs,
            &case,
        ) {
            Err(reason) => {
                last_skip_reason = reason;
                if reason == "exec_timeout" || reason == "eval_fuel_exhausted" {
                    break;
                }
            }
            Ok(Err(detail)) => {
                return LoopParityOutcome::Mismatch { detail };
            }
            Ok(Ok((out, calls))) => match first_ok {
                None => first_ok = Some((out, calls)),
                Some((o1, _)) if out != o1 => {
                    second_ok = Some((out, calls));
                    break;
                }
                Some(_) if second_ok.is_none() => {
                    second_ok = Some((out, calls));
                }
                Some(_) => {}
            },
        }
    }

    match (first_ok, second_ok) {
        (Some((s1_out, c1)), Some((s2_out, c2))) => LoopParityOutcome::Matched {
            s1_out,
            s2_out,
            host_calls: c1 + c2,
            counterfactual_diff: s1_out != s2_out,
        },
        _ => LoopParityOutcome::Skipped {
            reason: last_skip_reason,
        },
    }
}

/// Compiles `ET_EXEC` via `compile_x86_64_exec_with_hosts` and checks bit-exact parity
/// against `Function::eval_with_host` across two distinct SplitMix64 inputs (`S1 != S2`).
pub fn execute_and_check_loop_parity(
    tag_prefix: &str,
    orig_func: &Function,
    opt: &VerifiedOptResult,
    lowered: &LoweredFunction,
    host_oracle: &mut dyn HostOracle,
    host_stubs: &[ExecHostStub],
    idx_seed: u64,
) -> LoopParityOutcome {
    check_loop_parity_impl(
        tag_prefix,
        orig_func,
        opt,
        lowered,
        None,
        host_oracle,
        host_stubs,
        idx_seed,
    )
}

fn classify_all_thetas(func: &Function) -> (usize, usize, usize, &'static str) {
    let mut pure_whole = 0usize;
    let mut pure_hot_cold = 0usize;
    let mut impure = 0usize;
    for nid in 0..func.nodes.len() {
        if matches!(func.nodes[nid].op, Op::Theta { .. }) {
            match classify_hot_path_theta(func, nid) {
                HotPathThetaClass::PureWholeTheta => pure_whole += 1,
                HotPathThetaClass::PureHotPathColdExit => pure_hot_cold += 1,
                HotPathThetaClass::ImpureHotPath => impure += 1,
            }
        }
    }
    let label = if impure > 0 {
        "ImpureHotPath"
    } else if pure_hot_cold > 0 {
        "PureHotPathColdExit"
    } else {
        "PureWholeTheta"
    };
    (pure_whole, pure_hot_cold, impure, label)
}

/// Executes the end-to-end SOMA native loop verification and execution pipeline on `dir`.
pub fn run_soma_native_exec(dir: &Path) -> Result<SomaExecReport, String> {
    if !dir.exists() {
        return Err(format!(
            "corpus directory does not exist: {}",
            dir.display()
        ));
    }
    let t0 = Instant::now();
    eprintln!("[soma-exec] scanning sources under {}", dir.display());
    let sources = load_crate_sources(dir, &[], true)?;
    eprintln!(
        "[soma-exec] loaded {} source files, building MIR lookup...",
        sources.len()
    );
    let mir_map = build_mir_lookup_verbose(&sources, true);
    eprintln!(
        "[soma-exec] MIR lookup ready ({} fns), executing loops...",
        mir_map.mir_fn_count()
    );

    let mut report = SomaExecReport {
        source_dir: dir.display().to_string(),
        total_fns: 0,
        fe_lowered_fns: 0,
        theta_fns: 0,
        pure_whole_thetas: 0,
        pure_hot_cold_exit_thetas: 0,
        impure_hot_path_thetas: 0,
        hot_split_count: 0,
        tcb_verified_loops: 0,
        native_exec_loops: 0,
        real_monoid_hits: 0,
        parity_mismatches: 0,
        worker_panics: 0,
        elapsed_ms: 0,
        top_blockers: Vec::new(),
        executed_samples: Vec::new(),
    };
    let mut blockers: BTreeMap<String, usize> = BTreeMap::new();
    let mut next_theta_progress = 25usize;

    for (file, src) in &sources {
        let (canon, mir, masked) = mir_map.file_context(file, src);
        let masked_lines: Vec<&str> = masked.lines().collect();
        let lines: Vec<&str> = src.lines().collect();
        let scan = scan_module_items(src, true);
        for f in scan.fns {
            report.total_fns += 1;
            let start = f.doc_start_line.saturating_sub(1).min(lines.len());
            let end = f.end_line.min(lines.len());
            let fn_src = if start < end {
                lines[start..end].join("\n")
            } else {
                String::new()
            };
            let Some(func) = lower_fn_for_funnel(&fn_src, &f, &canon, &masked_lines, mir) else {
                continue;
            };
            report.fe_lowered_fns += 1;
            if !func.nodes.iter().any(|n| matches!(n.op, Op::Theta { .. })) {
                continue;
            }
            report.theta_fns += 1;
            if report.theta_fns == next_theta_progress {
                next_theta_progress += 25;
                eprintln!(
                    "[soma-exec] progress theta_fns={} tcb={} exec={} monoid={} mismatches={} elapsed_ms={}",
                    report.theta_fns,
                    report.tcb_verified_loops,
                    report.native_exec_loops,
                    report.real_monoid_hits,
                    report.parity_mismatches,
                    t0.elapsed().as_millis(),
                );
            }

            let (pw, phc, imp, hot_label) = classify_all_thetas(&func);
            report.pure_whole_thetas += pw;
            report.pure_hot_cold_exit_thetas += phc;
            report.impure_hot_path_thetas += imp;

            let mut split_probe = func.clone();
            let split_rep = split_pure_hot_path_cold_exit_thetas(&mut split_probe);
            report.hot_split_count += split_rep.split_hot_cold;

            let force_full = split_rep.split_hot_cold > 0
                && func.nodes.len() <= MAX_FULL_OPT_NODES
                && func.regions.len() <= MAX_FULL_OPT_REGIONS;
            let bundle = match verify_tcb_bundle_for_corpus(&func, force_full) {
                Ok(b) => b,
                Err(why) => {
                    bump_rejection(&mut blockers, why);
                    continue;
                }
            };
            let (opt, lowered, compiled_obj) = bundle;
            report.tcb_verified_loops += 1;

            let klen = compiled_obj
                .witness
                .layout
                .code_len
                .min(compiled_obj.code_bytes.len());
            let is_monoid = classify_monoid_theta(&opt.optimized.func).is_some()
                || classify_vec_algebra(&opt.optimized.func).is_ok();
            let has_vex = has_vex_compute_insn(&compiled_obj.code_bytes[..klen]);
            let monoid_vex = is_monoid && has_vex;
            if monoid_vex {
                report.real_monoid_hits += 1;
            }

            let oracle = match build_host_oracle_for_fn(&opt.optimized.func) {
                Ok(o) => o,
                Err(why) => {
                    bump_rejection(&mut blockers, why);
                    continue;
                }
            };
            let stubs = oracle.to_exec_stubs();
            let mut oracle_mut = oracle.clone();
            let tag = format!("soma_loop_{}", report.theta_fns);
            match check_loop_parity_impl(
                &tag,
                &func,
                &opt,
                &lowered,
                Some(&oracle),
                &mut oracle_mut,
                &stubs,
                report.theta_fns as u64,
            ) {
                LoopParityOutcome::Matched {
                    s1_out,
                    s2_out,
                    host_calls,
                    ..
                } => {
                    report.native_exec_loops += 1;
                    if report.executed_samples.len() < MAX_SAMPLE_ROWS {
                        report.executed_samples.push(SomaExecSample {
                            fn_name: f.full_name.clone(),
                            source_file: file.clone(),
                            hot_class: hot_label,
                            hot_splits: split_rep.split_hot_cold,
                            host_calls,
                            monoid_vex,
                            s1_out,
                            s2_out,
                        });
                    }
                }
                LoopParityOutcome::Mismatch { detail } => {
                    eprintln!("[soma-exec] mismatch fn={} ({file}): {detail}", f.full_name);
                    report.parity_mismatches += 1;
                    bump_rejection(&mut blockers, &format!("parity_mismatch:{detail}"));
                }
                LoopParityOutcome::Skipped { reason } => {
                    if reason == "eval_worker_panic" {
                        report.worker_panics += 1;
                    }
                    bump_rejection(&mut blockers, reason);
                }
            }
        }
    }

    let mut ranked: Vec<SomaExecBlocker> = blockers
        .into_iter()
        .map(|(reason, count)| SomaExecBlocker { reason, count })
        .collect();
    ranked.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.reason.cmp(&b.reason)));
    ranked.truncate(10);
    report.top_blockers = ranked;
    report.elapsed_ms = t0.elapsed().as_millis() as u64;
    Ok(report)
}

/// Runs the closed-loop SCC + Brenner apoptosis + advisory CT audit over `dir`.
pub fn run_soma_closed_loop_audit(dir: &Path) -> Result<ClosedLoopAuditReport, String> {
    audit_crate_dir_closed_loop(dir, TargetCpu::Zen2)
}

fn write_sel_json(s: &mut String, map: &BTreeMap<LoopSelectorId, usize>) {
    s.push('{');
    for (i, (sel, cnt)) in map.iter().enumerate() {
        let _ = write!(
            s,
            "{}\"{}\":{cnt}",
            if i > 0 { "," } else { "" },
            sel.as_str()
        );
    }
    s.push('}');
}

/// Formats `ClosedLoopAuditReport` as `text`, `md`, or `json`.
#[must_use]
pub fn format_closed_loop_audit_report(rep: &ClosedLoopAuditReport, format: H2hFormat) -> String {
    let kv: [(&str, usize); 8] = [
        ("total_fns", rep.total_fns),
        ("fe_lowered_fns", rep.fe_lowered_fns),
        ("compiled_fns", rep.compiled_fns),
        ("rejected_fns", rep.rejected_fns),
        ("recursive_sccs", rep.recursive_sccs),
        ("total_multi_version_bytes", rep.total_multi_version_bytes),
        ("ct_auto_audited", rep.ct_auto_audited),
        ("ct_auto_audit_pass", rep.ct_auto_audit_pass),
    ];
    let mut s = String::new();
    match format {
        H2hFormat::Json => {
            let esc = rep.source_dir.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = write!(s, "{{\"source_dir\":\"{esc}\"");
            for &(k, v) in &kv {
                let _ = write!(s, ",\"{k}\":{v}");
            }
            let _ = write!(s, ",\"l1i_cap_respected\":{}", rep.l1i_cap_respected);
            s.push_str(",\"selector_win_counts\":");
            write_sel_json(&mut s, &rep.selector_win_counts);
            s.push_str(",\"selector_unique_wins\":");
            write_sel_json(&mut s, &rep.selector_unique_wins);
            s.push_str(",\"apoptosis_eligible\":[");
            for (i, sel) in rep.apoptosis_eligible.iter().enumerate() {
                let _ = write!(s, "{}\"{}\"", if i > 0 { "," } else { "" }, sel.as_str());
            }
            s.push_str("]}");
        }
        H2hFormat::Md => {
            let _ = writeln!(
                s,
                "# Closed-Loop Audit ({})\n\n| Metric | Value |\n| --- | ---: |",
                rep.source_dir
            );
            for &(k, v) in &kv {
                let _ = writeln!(s, "| {k} | {v} |");
            }
            let _ = writeln!(s, "| l1i_cap_respected | {} |", rep.l1i_cap_respected);
        }
        H2hFormat::Text => {
            let _ = write!(s, "[CLOSED-LOOP-AUDIT] dir={}", rep.source_dir);
            for &(k, v) in &kv {
                let _ = write!(s, " {k}={v}");
            }
            let _ = writeln!(s, " l1i_cap={}", rep.l1i_cap_respected);
            for (sel, cnt) in &rep.selector_win_counts {
                let u = rep.selector_unique_wins.get(sel).copied().unwrap_or(0);
                let _ = writeln!(s, "  selector={} wins={cnt} unique_wins={u}", sel.as_str());
            }
            if !rep.apoptosis_eligible.is_empty() {
                let ns: Vec<&str> = rep.apoptosis_eligible.iter().map(|x| x.as_str()).collect();
                let _ = writeln!(s, "  apoptosis_eligible={}", ns.join(","));
            }
            for f in &rep.ct_auto_audit_findings {
                let _ = writeln!(s, "  ct_finding={f}");
            }
        }
    }
    s
}

/// Formats `SomaExecReport` as `text`, `md`, or `json`.
#[must_use]
pub fn format_soma_exec_report(rep: &SomaExecReport, format: H2hFormat) -> String {
    let metrics: [(&str, usize); 12] = [
        ("total_fns", rep.total_fns),
        ("fe_lowered_fns", rep.fe_lowered_fns),
        ("theta_fns", rep.theta_fns),
        ("pure_whole_thetas", rep.pure_whole_thetas),
        ("pure_hot_cold_exit_thetas", rep.pure_hot_cold_exit_thetas),
        ("impure_hot_path_thetas", rep.impure_hot_path_thetas),
        ("hot_split_count", rep.hot_split_count),
        ("tcb_verified_loops", rep.tcb_verified_loops),
        ("native_exec_loops", rep.native_exec_loops),
        ("real_monoid_hits", rep.real_monoid_hits),
        ("parity_mismatches", rep.parity_mismatches),
        ("worker_panics", rep.worker_panics),
    ];
    let mut s = String::new();
    match format {
        H2hFormat::Json => {
            let escaped = rep.source_dir.replace('\\', "\\\\").replace('"', "\\\"");
            let _ = write!(s, "{{\"source_dir\":\"{escaped}\"");
            for &(k, v) in &metrics {
                let _ = write!(s, ",\"{k}\":{v}");
            }
            let _ = write!(s, ",\"elapsed_ms\":{},\"top_blockers\":[", rep.elapsed_ms);
            for (i, b) in rep.top_blockers.iter().enumerate() {
                let comma = if i > 0 { "," } else { "" };
                let r = b.reason.replace('"', "\\\"");
                let _ = write!(s, "{comma}{{\"reason\":\"{r}\",\"count\":{}}}", b.count);
            }
            s.push_str("]}");
        }
        H2hFormat::Md => {
            let _ = writeln!(
                s,
                "# SOMA Live Native Loop Execution ({})\n",
                rep.source_dir
            );
            let _ = writeln!(s, "| Metric | Value |\n| --- | ---: |");
            for &(k, v) in &metrics {
                let _ = writeln!(s, "| {k} | {v} |");
            }
            let _ = writeln!(s, "| elapsed_ms | {} |\n", rep.elapsed_ms);
            if !rep.top_blockers.is_empty() {
                let _ = writeln!(
                    s,
                    "## Top Blockers\n\n| Rank | Reason | Count |\n| ---: | --- | ---: |"
                );
                for (i, b) in rep.top_blockers.iter().enumerate() {
                    let _ = writeln!(s, "| {} | `{}` | {} |", i + 1, b.reason, b.count);
                }
            }
        }
        H2hFormat::Text => {
            let _ = write!(s, "[SOMA-EXEC] dir={}", rep.source_dir);
            for &(k, v) in &metrics {
                let _ = write!(s, " {k}={v}");
            }
            let _ = writeln!(s, " elapsed_ms={}", rep.elapsed_ms);
            for (i, row) in rep.executed_samples.iter().take(10).enumerate() {
                let _ = writeln!(
                    s,
                    "  exec[{i}]: {} class={} splits={} host_calls={} vex={} s1={:#x} s2={:#x}",
                    row.fn_name,
                    row.hot_class,
                    row.hot_splits,
                    row.host_calls,
                    row.monoid_vex,
                    row.s1_out,
                    row.s2_out,
                );
            }
            for (i, b) in rep.top_blockers.iter().enumerate() {
                let _ = writeln!(s, "  blocker[{}]: {} = {}", i + 1, b.reason, b.count);
            }
        }
    }
    s
}
