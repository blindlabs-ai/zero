//! Campaign runner: generates seeded RVSDG cases and drives each one through
//! `zero-opt` -> `zero-asm` -> `zero-tcb::verify_all` -> real-byte Z3 `QF_BV`
//! (`verify_emitted_kernel_bytes`) and live `ET_EXEC` parity versus `Function::eval`.

use std::fs;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use zero_asm::{ExecSpec, compile_x86_64_exec, compile_x86_64_object, select_function};
use zero_ir::{ArchProfile, ElemTy, Function, RvsdgModule};

use super::r#gen::{GeneratedCase, generate_fuzz_cases};
use crate::smt2::TvVerdict;
use crate::x86_decode::verify_emitted_kernel_bytes;

/// Per-kernel Z3 solver budget used by [`run_fuzz_tv_campaign`].
pub const DEFAULT_FUZZ_Z3_TIMEOUT_MS: u64 = 4_000;

/// Maximum `ETXTBSY` retries while exec'ing the reused temp executable.
const MAX_EXEC_BUSY_RETRIES: usize = 2_000;

/// Wall-clock watchdog for one live kernel execution (bounded loops finish in microseconds).
const LIVE_EXEC_TIMEOUT_MS: u64 = 2_000;

static LIVE_EXEC_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Aggregate outcome of one blind fuzz translation-validation campaign.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FuzzTvReport {
    pub seed: u64,
    pub generated: usize,
    pub compiled_ok: usize,
    pub tcb_verified: usize,
    pub z3_unsat: usize,
    pub z3_unknown: usize,
    pub z3_decode_errors: usize,
    pub exec_parity_ok: usize,
    pub sound_outliers: usize,
    pub rejected_fail_closed: usize,
    pub elapsed_ms: u64,
}

/// One thread/worker-scoped temp executable path reused for live runs and
/// unlinked on drop, so long campaigns never leak ELF files.
#[derive(Debug)]
pub struct LiveExecPath {
    path: PathBuf,
    staging: PathBuf,
}

impl LiveExecPath {
    /// Allocates a fresh PID- and thread-scoped path under `temp_dir()`.
    #[must_use]
    pub fn new() -> Self {
        let pid = std::process::id();
        let tid: String = format!("{:?}", std::thread::current().id())
            .chars()
            .filter(char::is_ascii_digit)
            .collect();
        let id = LIVE_EXEC_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir();
        Self {
            path: dir.join(format!("zero_tv_fuzz_{pid}_t{tid}_{id}")),
            staging: dir.join(format!("zero_tv_fuzz_{pid}_t{tid}_{id}.stage")),
        }
    }

    /// Path of the reused executable.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Writes `elf_bytes`, executes it, and returns stdout (fails on non-zero exit).
    pub fn run(&self, elf_bytes: &[u8]) -> Result<Vec<u8>, String> {
        fs::write(&self.staging, elf_bytes).map_err(|e| format!("write ELF: {e}"))?;
        fs::set_permissions(&self.staging, fs::Permissions::from_mode(0o700))
            .map_err(|e| format!("chmod ELF: {e}"))?;
        fs::rename(&self.staging, &self.path).map_err(|e| format!("rename ELF: {e}"))?;
        let mut retries = 0usize;
        let mut child = loop {
            match Command::new(&self.path)
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
            {
                Ok(c) => break c,
                Err(e)
                    if e.kind() == std::io::ErrorKind::ExecutableFileBusy
                        && retries < MAX_EXEC_BUSY_RETRIES =>
                {
                    retries += 1;
                    std::thread::sleep(Duration::from_micros(200));
                }
                Err(e) => return Err(format!("exec ELF: {e}")),
            }
        };
        let deadline = Instant::now() + Duration::from_millis(LIVE_EXEC_TIMEOUT_MS);
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_micros(250));
                }
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!(
                        "live ELF exceeded {LIVE_EXEC_TIMEOUT_MS} ms watchdog"
                    ));
                }
                Err(e) => return Err(format!("wait ELF: {e}")),
            }
        };
        let mut stdout = Vec::new();
        if let Some(mut pipe) = child.stdout.take() {
            pipe.read_to_end(&mut stdout)
                .map_err(|e| format!("read ELF stdout: {e}"))?;
        }
        if !status.success() {
            return Err(format!("live ELF exited with {status:?}"));
        }
        Ok(stdout)
    }
}

impl Default for LiveExecPath {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for LiveExecPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_file(&self.staging);
    }
}

/// Runs a seeded campaign with the default per-kernel Z3 budget.
#[must_use]
pub fn run_fuzz_tv_campaign(seed: u64, count: usize, profile: ArchProfile) -> FuzzTvReport {
    run_fuzz_tv_campaign_with_timeout(seed, count, profile, DEFAULT_FUZZ_Z3_TIMEOUT_MS)
}

#[derive(Default)]
struct CaseOutcome {
    index: usize,
    compiled_ok: bool,
    tcb_verified: bool,
    z3_unsat: bool,
    z3_unknown: bool,
    z3_decode_error: bool,
    exec_parity_ok: bool,
    sound_outliers: usize,
    rejected_fail_closed: bool,
}

/// Runs a seeded campaign with an explicit per-kernel Z3 budget (`z3_timeout_ms`).
#[must_use]
pub fn run_fuzz_tv_campaign_with_timeout(
    seed: u64,
    count: usize,
    profile: ArchProfile,
    z3_timeout_ms: u64,
) -> FuzzTvReport {
    let t0 = Instant::now();
    let cases = generate_fuzz_cases(seed, count);
    let generated = cases.len();
    let mut report = FuzzTvReport {
        seed,
        generated,
        ..FuzzTvReport::default()
    };
    let is_x86 = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512);
    if !is_x86 {
        report.rejected_fail_closed = generated;
        report.elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        return report;
    }

    let num_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .min(generated.max(1));
    let next_idx = AtomicUsize::new(0);
    let mut outcomes: Vec<CaseOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..num_threads)
            .map(|_| {
                scope.spawn(|| {
                    let exe = LiveExecPath::new();
                    let mut local = Vec::new();
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= cases.len() {
                            break;
                        }
                        local.push(run_case(&cases[idx], profile, z3_timeout_ms, &exe));
                    }
                    local
                })
            })
            .collect();
        let mut all = Vec::with_capacity(generated);
        for h in handles {
            let mut batch = h.join().expect("fuzz-tv worker panicked");
            all.append(&mut batch);
        }
        all
    });
    outcomes.sort_unstable_by_key(|o| o.index);

    for o in outcomes {
        report.compiled_ok += usize::from(o.compiled_ok);
        report.tcb_verified += usize::from(o.tcb_verified);
        report.z3_unsat += usize::from(o.z3_unsat);
        report.z3_unknown += usize::from(o.z3_unknown);
        report.z3_decode_errors += usize::from(o.z3_decode_error);
        report.exec_parity_ok += usize::from(o.exec_parity_ok);
        report.sound_outliers += o.sound_outliers;
        report.rejected_fail_closed += usize::from(o.rejected_fail_closed);
    }
    report.elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    report
}

fn run_case(
    case: &GeneratedCase,
    profile: ArchProfile,
    z3_timeout_ms: u64,
    exe: &LiveExecPath,
) -> CaseOutcome {
    let mut out = CaseOutcome {
        index: case.index,
        ..CaseOutcome::default()
    };
    let tag = format!(
        "#{} {} {}",
        case.index,
        case.family.as_str(),
        case.func.name
    );
    if case.func.validate().is_err() {
        out.rejected_fail_closed = true;
        return out;
    }
    let Ok(opt) = zero_opt::prove_and_optimize(&case.func, profile) else {
        out.rejected_fail_closed = true;
        return out;
    };
    let opt_func = &opt.optimized.func;
    let Ok(lowered) = select_function(opt_func, Some(&opt.witness), Some(&opt.reg_map), profile)
    else {
        out.rejected_fail_closed = true;
        return out;
    };
    let Ok(compiled) = compile_x86_64_object(&lowered) else {
        out.rejected_fail_closed = true;
        return out;
    };
    out.compiled_ok = true;

    let in_mod = RvsdgModule::single(case.func.clone());
    let opt_mod = RvsdgModule::single(opt_func.clone());
    if zero_tcb::verify_all(
        &in_mod,
        &opt_mod,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &compiled.witness,
    )
    .is_err()
    {
        out.rejected_fail_closed = true;
        return out;
    }
    out.tcb_verified = true;

    // Real-byte Z3 QF_BV equivalence of emitted kernel bytes against ORIGINAL IR.
    match verify_emitted_kernel_bytes(
        &case.func,
        &compiled.witness,
        &compiled.code_bytes,
        None,
        z3_timeout_ms,
    ) {
        Ok(r) => match r.verdict {
            TvVerdict::ProvenEquivalent => out.z3_unsat = true,
            TvVerdict::Counterexample(model) => {
                out.sound_outliers += 1;
                eprintln!(
                    "[fuzz-tv] SOUND OUTLIER {tag}: Z3 SAT ({} B model)",
                    model.len()
                );
            }
            TvVerdict::Unknown(reason) => {
                out.z3_unknown = true;
                eprintln!("[fuzz-tv] Z3 UNKNOWN {tag}: {reason}");
            }
        },
        Err(e) => {
            out.z3_decode_error = true;
            eprintln!("[fuzz-tv] Z3 DECODE/SMT ERR {tag}: {e}");
        }
    }

    // Live ET_EXEC parity versus the reference interpreter on the ORIGINAL IR.
    match exec_parity(case, &lowered, exe) {
        Ok(true) => out.exec_parity_ok = true,
        Ok(false) => {
            out.sound_outliers += 1;
            eprintln!("[fuzz-tv] SOUND OUTLIER {tag}: live exec != Function::eval");
        }
        Err(msg) => {
            out.sound_outliers += 1;
            eprintln!("[fuzz-tv] SOUND OUTLIER {tag}: {msg}");
        }
    }
    out
}

/// Encodes concrete `i64` lanes into little-endian `elem_ty` bytes.
fn encode_buf_bytes(vals: &[i64], elem_ty: ElemTy) -> Vec<u8> {
    let width = usize::from(elem_ty.bytes()).max(1);
    let mut out = Vec::with_capacity(vals.len() * width);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes()[..width]);
    }
    out
}

fn reference_bufs(func: &Function, inputs: &[Vec<i64>]) -> Vec<Vec<i64>> {
    func.bufs
        .iter()
        .enumerate()
        .map(|(idx, decl)| {
            let len = decl.known_len().unwrap_or(usize::from(decl.lanes)).max(1);
            let mut v: Vec<i64> = inputs
                .get(idx)
                .map(|raw| raw.iter().map(|&x| decl.elem_ty.cast_i64(x)).collect())
                .unwrap_or_default();
            v.resize(len, 0);
            v
        })
        .collect()
}

fn exec_parity(
    case: &GeneratedCase,
    lowered: &zero_asm::LoweredFunction,
    exe: &LiveExecPath,
) -> Result<bool, String> {
    let func = &case.func;
    let mut ref_bufs = reference_bufs(func, &case.buf_inputs);
    let buf_bytes: Vec<Vec<u8>> = func
        .bufs
        .iter()
        .zip(ref_bufs.iter())
        .map(|(decl, vals)| encode_buf_bytes(vals, decl.elem_ty))
        .collect();
    let expected = func
        .eval(&case.scalar_args, &mut ref_bufs)
        .map_err(|sig| format!("certified kernel faults in Function::eval: {sig}"))?;
    let spec = ExecSpec {
        buf_inputs: buf_bytes,
        scalar_args: case.scalar_args.clone(),
        ..ExecSpec::default()
    };
    let exec = compile_x86_64_exec(lowered, &spec).map_err(|sig| format!("ET_EXEC emit: {sig}"))?;
    let stdout = exe.run(&exec.elf_bytes)?;
    let rets: Vec<ElemTy> = func
        .return_tys
        .iter()
        .copied()
        .filter(|t| !t.is_mem_token())
        .collect();
    if rets.is_empty() || rets.len() > 2 {
        return Err(format!("unsupported live return arity {}", rets.len()));
    }
    for (k, ty) in rets.iter().enumerate() {
        let chunk = stdout
            .get(k * 8..k * 8 + 8)
            .ok_or_else(|| format!("live stdout truncated ({} B)", stdout.len()))?;
        let mut word = [0u8; 8];
        word.copy_from_slice(chunk);
        let got = ty.cast_i64(i64::from_le_bytes(word));
        let want = ty.cast_i64(expected.get(k).copied().unwrap_or(0));
        if got != want {
            return Ok(false);
        }
    }
    Ok(true)
}
