// Copyright 2026 BlindLabs
//! Standalone `rattle run <file.rt|file.rs>` compiler, fail-closed Z3-TV verifier,
//! and direct AGX `.binarch` / x86-64 ELF64 executor (zero Rust or ObjC host wrapper).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

use super::rattle_cli::{
    RATTLE_USAGE, TargetChoice, json_esc, parse_rs_or_rt_module, parse_target_choice,
    read_rs_or_rt, take_flag_val, write_agx_by_ext,
};
use super::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, run_elf_exec_atomic,
    verify_x86_bundle_bytes,
};
use crate::asm::ExecSpec;
use crate::asm::agx::device::build_seatbelt_agx_worker_argv;
use crate::asm::agx::{
    AGX_DEFAULT_FUEL, AGX_GRID_DEFAULT_SEED, AgxBuffer, AgxDevice, AgxDispatchConfig,
    compile_grid_rvsdg_to_agx_g14x_opt, verify_agx_grid_full,
};
use crate::fe::rattle::module_uses_gpu_hardware;
use crate::ir::util::sha256_hex;
use crate::ir::{ArchProfile, BufAccess, ElemTy, Function};
use crate::opt::symplectic_color::{IsaId, optimize_function_via_color_waist};
use crate::opt::try_auto_lift_plain_loop_to_gpu;
use crate::tv::smt2::TvVerdict;

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);

struct ScratchGuard(PathBuf);

impl ScratchGuard {
    fn create(prefix: &str) -> Result<Self, String> {
        let seq = RUN_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("{prefix}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct RunArgs {
    path: PathBuf,
    target: TargetChoice,
    allow_fma: bool,
    json: bool,
    live_metal: bool,
    dispatch_bin: Option<PathBuf>,
    emit_agx: Option<PathBuf>,
    grid_req: u32,
    tg_req: u32,
    inputs: Vec<String>,
    uniforms: BTreeMap<String, String>,
}

fn parse_run_fp(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "strict" | "strict-ieee" | "ieee" => Ok(false),
        "fast-fma" | "fast-approx" | "tree-fma-bound" | "tree_fma_bound" => Ok(true),
        other => Err(format!(
            "unknown `--fp-contract` `{other}` (strict|fast-fma|fast-approx|tree-fma-bound)"
        )),
    }
}

fn parse_uniform_map(csv: &str) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    for entry in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (k, v) = entry
            .split_once('=')
            .ok_or_else(|| format!("bad `--uniforms` entry `{entry}` (expected name=val)"))?;
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() || val.is_empty() {
            return Err(format!("empty key or value in `--uniforms` entry `{entry}`"));
        }
        map.insert(key.to_owned(), val.to_owned());
    }
    Ok(map)
}

fn parse_run_args(tail: &[String]) -> Result<Option<RunArgs>, String> {
    if tail.is_empty() {
        return Ok(None);
    }
    let (mut path, mut target, mut allow_fma, mut json, mut live_metal) =
        (None::<PathBuf>, TargetChoice::Auto, false, false, false);
    let (mut dispatch_bin, mut emit_agx) = (None::<PathBuf>, None::<PathBuf>);
    let (mut grid_req, mut tg_req) = (64u32, 32u32);
    let (mut inputs, mut uniforms) = (Vec::<String>::new(), BTreeMap::<String, String>::new());
    let (mut i, mut pos_only) = (0usize, false);

    while i < tail.len() {
        let a = tail[i].as_str();
        if !pos_only {
            match a {
                "-h" | "--help" | "help" => return Ok(None),
                "--json" => { json = true; i += 1; continue; }
                "--live-metal" => { live_metal = true; i += 1; continue; }
                "--" => { pos_only = true; i += 1; continue; }
                _ => {}
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--target")? {
                target = parse_target_choice(&v)?;
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--fp-contract")? {
                allow_fma = parse_run_fp(&v)?;
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--dispatch-bin")? {
                dispatch_bin = Some(PathBuf::from(v));
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--emit-agx")? {
                emit_agx = Some(PathBuf::from(v));
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--grid")? {
                grid_req = v.parse::<u32>().map_err(|e| format!("bad `--grid`: {e}"))?;
                if grid_req == 0 {
                    return Err("`--grid` must be >= 1".to_owned());
                }
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--tg")? {
                tg_req = v.parse::<u32>().map_err(|e| format!("bad `--tg`: {e}"))?;
                if tg_req == 0 {
                    return Err("`--tg` must be >= 1".to_owned());
                }
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--inputs")? {
                inputs = v
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                continue;
            }
            if let Some(v) = take_flag_val(tail, &mut i, "--uniforms")? {
                for (k, val) in parse_uniform_map(&v)? {
                    uniforms.insert(k, val);
                }
                continue;
            }
            if a.starts_with('-') {
                return Err(format!("unknown `rattle run` flag `{a}`\n{RATTLE_USAGE}"));
            }
        }
        if path.is_some() {
            return Err(format!("unexpected extra positional argument `{a}`\n{RATTLE_USAGE}"));
        }
        path = Some(PathBuf::from(a));
        i += 1;
    }
    let path = path.ok_or_else(|| format!("missing <file.rt|file.rs> for `rattle run`\n{RATTLE_USAGE}"))?;
    Ok(Some(RunArgs {
        path,
        target,
        allow_fma,
        json,
        live_metal,
        dispatch_bin,
        emit_agx,
        grid_req,
        tg_req,
        inputs,
        uniforms,
    }))
}

fn parse_bool_str(s: &str) -> Result<bool, String> {
    match s {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => Err(format!("bad bool `{other}`")),
    }
}

fn parse_uniform_u32(name: &str, ty: ElemTy, raw: &str) -> Result<u32, String> {
    match ty {
        ElemTy::F32 => raw
            .parse::<f32>()
            .map(f32::to_bits)
            .map_err(|e| format!("bad f32 uniform `{name}={raw}`: {e}")),
        ElemTy::F64 => Err(format!("f64 scalar uniform `{name}` does not fit one u32 AGX slot")),
        ElemTy::I32 => raw
            .parse::<i32>()
            .map(|v| v as u32)
            .map_err(|e| format!("bad i32 uniform `{name}={raw}`: {e}")),
        ElemTy::I16 => raw
            .parse::<i16>()
            .map(|v| v as i32 as u32)
            .map_err(|e| format!("bad i16 uniform `{name}={raw}`: {e}")),
        ElemTy::I8 => raw
            .parse::<i8>()
            .map(|v| v as i32 as u32)
            .map_err(|e| format!("bad i8 uniform `{name}={raw}`: {e}")),
        ElemTy::U16 => raw
            .parse::<u16>()
            .map(u32::from)
            .map_err(|e| format!("bad u16 uniform `{name}={raw}`: {e}")),
        ElemTy::U8 => raw
            .parse::<u8>()
            .map(u32::from)
            .map_err(|e| format!("bad u8 uniform `{name}={raw}`: {e}")),
        ElemTy::Bool => parse_bool_str(raw).map(u32::from),
        _ => raw
            .parse::<u32>()
            .map_err(|e| format!("bad u32 uniform `{name}={raw}`: {e}")),
    }
}

fn build_uniform_slots(
    func: &Function,
    uniform_params: &[String],
    total_lanes: u32,
    provided: &BTreeMap<String, String>,
) -> Result<Vec<u32>, String> {
    let mut slots = Vec::with_capacity(uniform_params.len());
    for name in uniform_params {
        if let Some(rest) = name.strip_prefix("len_buf") {
            let is_digits = !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
            if is_digits {
                slots.push(total_lanes);
                continue;
            }
        }
        let param_ty = func
            .params
            .iter()
            .find(|p| &p.name == name)
            .map(|p| p.ty)
            .ok_or_else(|| format!("unknown AGX uniform `{name}` in `{}`", func.name))?;
        let raw = provided.get(name).ok_or_else(|| {
            format!(
                "missing required scalar uniform `{name}` ({param_ty:?}); pass `--uniforms {name}=<val>`"
            )
        })?;
        slots.push(parse_uniform_u32(name, param_ty, raw)?);
    }
    Ok(slots)
}

fn fill_agx_input_buf(ty: ElemTy, lanes: usize, inputs: &[String]) -> Result<AgxBuffer, String> {
    let stride = usize::from(ty.bytes()).max(1);
    let mut bytes = Vec::with_capacity(lanes.saturating_mul(stride));
    let mut k = 0usize;
    let next_s = |kk: &mut usize| -> &str {
        let s = inputs[*kk].as_str();
        *kk += 1;
        if *kk == inputs.len() {
            *kk = 0;
        }
        s
    };
    for i in 0..lanes {
        match ty {
            ElemTy::U8 => {
                let v = if inputs.is_empty() {
                    i as u8
                } else {
                    next_s(&mut k).parse::<u8>().map_err(|e| format!("bad u8: {e}"))?
                };
                bytes.push(v);
            }
            ElemTy::I8 => {
                let v = if inputs.is_empty() {
                    i as i8
                } else {
                    next_s(&mut k).parse::<i8>().map_err(|e| format!("bad i8: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ElemTy::Bool => {
                let v = if inputs.is_empty() {
                    (i & 1) as u8
                } else {
                    u8::from(parse_bool_str(next_s(&mut k))?)
                };
                bytes.push(v);
            }
            ElemTy::U16 => {
                let v = if inputs.is_empty() {
                    i as u16
                } else {
                    next_s(&mut k).parse::<u16>().map_err(|e| format!("bad u16: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ElemTy::I16 => {
                let v = if inputs.is_empty() {
                    i as i16
                } else {
                    next_s(&mut k).parse::<i16>().map_err(|e| format!("bad i16: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ElemTy::F32 => {
                let v = if inputs.is_empty() {
                    i as f32
                } else {
                    next_s(&mut k).parse::<f32>().map_err(|e| format!("bad f32: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ElemTy::I32 => {
                let v = if inputs.is_empty() {
                    i as i32
                } else {
                    next_s(&mut k).parse::<i32>().map_err(|e| format!("bad i32: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ElemTy::U64 => {
                let v = if inputs.is_empty() {
                    i as u64
                } else {
                    next_s(&mut k).parse::<u64>().map_err(|e| format!("bad u64: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ElemTy::I64 => {
                let v = if inputs.is_empty() {
                    i as i64
                } else {
                    next_s(&mut k).parse::<i64>().map_err(|e| format!("bad i64: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            ElemTy::F64 => {
                let v = if inputs.is_empty() {
                    i as f64
                } else {
                    next_s(&mut k).parse::<f64>().map_err(|e| format!("bad f64: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            _ => {
                let v = if inputs.is_empty() {
                    i as u32
                } else {
                    next_s(&mut k).parse::<u32>().map_err(|e| format!("bad u32: {e}"))?
                };
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok(AgxBuffer { bytes })
}

fn push_sep(out: &mut String, idx: usize) {
    if idx > 0 {
        out.push(',');
    }
}

pub(crate) fn format_agx_outputs(buf: &AgxBuffer, ty: ElemTy, limit: usize, json: bool) -> String {
    let mut out = String::new();
    match ty {
        ElemTy::U8 | ElemTy::Bool => {
            for (idx, &v) in buf.bytes.iter().take(limit).enumerate() {
                push_sep(&mut out, idx);
                let _ = write!(out, "{v}");
            }
        }
        ElemTy::I8 => {
            for (idx, &v) in buf.bytes.iter().take(limit).enumerate() {
                push_sep(&mut out, idx);
                let _ = write!(out, "{}", v as i8);
            }
        }
        ElemTy::U16 => {
            for (idx, c) in buf.bytes.chunks_exact(2).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let _ = write!(out, "{}", u16::from_le_bytes([c[0], c[1]]));
            }
        }
        ElemTy::I16 => {
            for (idx, c) in buf.bytes.chunks_exact(2).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let _ = write!(out, "{}", i16::from_le_bytes([c[0], c[1]]));
            }
        }
        ElemTy::F32 => {
            for (idx, c) in buf.bytes.chunks_exact(4).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if json && !v.is_finite() {
                    out.push_str("null");
                } else {
                    let _ = write!(out, "{v}");
                }
            }
        }
        ElemTy::I32 => {
            for (idx, c) in buf.bytes.chunks_exact(4).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let _ = write!(out, "{}", i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        ElemTy::U64 => {
            for (idx, c) in buf.bytes.chunks_exact(8).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let _ = write!(out, "{v}");
            }
        }
        ElemTy::I64 => {
            for (idx, c) in buf.bytes.chunks_exact(8).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let v = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let _ = write!(out, "{v}");
            }
        }
        ElemTy::F64 => {
            for (idx, c) in buf.bytes.chunks_exact(8).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let v = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                if json && !v.is_finite() {
                    out.push_str("null");
                } else {
                    let _ = write!(out, "{v}");
                }
            }
        }
        _ => {
            for (idx, c) in buf.bytes.chunks_exact(4).take(limit).enumerate() {
                push_sep(&mut out, idx);
                let _ = write!(out, "{}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
    }
    out
}

fn resolve_pinned_dispatch_bin(explicit: Option<&Path>) -> Result<PathBuf, String> {
    let raw = match explicit {
        Some(p) => p.to_path_buf(),
        None => {
            let v = env::var("ZERO_AGX_DISPATCH_BIN").map_err(|_| {
                "--live-metal requires pinned `--dispatch-bin <abs_path>` or `ZERO_AGX_DISPATCH_BIN`".to_owned()
            })?;
            let t = v.trim();
            if t.is_empty() {
                return Err("`ZERO_AGX_DISPATCH_BIN` is empty".to_owned());
            }
            PathBuf::from(t)
        }
    };
    if !raw.is_absolute() {
        return Err(format!("`--dispatch-bin` must be an absolute path, got `{}`", raw.display()));
    }
    Ok(raw)
}

fn run_live_metal_seatbelt(
    dispatch_bin: &Path,
    entry: &str,
    msl: &str,
    binarch_bytes: &[u8],
    cfg: AgxDispatchConfig,
) -> Result<String, String> {
    let scratch = ScratchGuard::create("zero_rattle_live")?;
    let metal_path = scratch.path().join("kernel.metal");
    let binarch_path = scratch.path().join("kernel.binarch");
    fs::write(&metal_path, msl.as_bytes()).map_err(|e| format!("write metal scratch: {e}"))?;
    fs::write(&binarch_path, binarch_bytes).map_err(|e| format!("write binarch scratch: {e}"))?;
    let sha_hex = sha256_hex(binarch_bytes);
    let argv = build_seatbelt_agx_worker_argv(
        scratch.path().to_str().ok_or("non-UTF8 scratch dir")?,
        dispatch_bin.to_str().ok_or("non-UTF8 dispatch_bin")?,
        metal_path.to_str().ok_or("non-UTF8 metal_path")?,
        entry,
        binarch_path.to_str().ok_or("non-UTF8 binarch_path")?,
        &sha_hex,
        cfg,
    )?;
    let out = Command::new(&argv[0])
        .args(&argv[1..])
        .output()
        .map_err(|e| format!("--live-metal failed to exec {}: {e}", argv[0]))?;
    if !out.status.success() {
        return Err(format!(
            "seatbelt AGX dispatch exited {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn run_gpu_standalone(
    cfg: &RunArgs,
    func: &Function,
    raw_bytes: &[u8],
) -> Result<(), String> {
    let auto_lift = try_auto_lift_plain_loop_to_gpu(func);
    let target_f = auto_lift.as_ref().map_or(func, |lift| &lift.lifted);
    let (art, plan) = compile_grid_rvsdg_to_agx_g14x_opt(target_f, cfg.allow_fma)?;
    if art.peak_live_gprs > 30 {
        return Err(format!("{}: peak_live_gprs {} > 30", func.name, art.peak_live_gprs));
    }
    // Compositional Z3-TV: prove integer BranchlessSelect/TreeReduce directly against unmodified
    // `target_f`; under FMA or uniform-only BarrierPrune (uninterpreted barrier_epoch), certify `plan.opt_func`.
    let tv_target = if cfg.allow_fma || plan.barriers_pruned > 0 {
        &plan.opt_func
    } else {
        target_f
    };
    let rec = verify_agx_grid_full(tv_target, &art, raw_bytes, AGX_GRID_DEFAULT_SEED, true)?;
    if !rec.z3_icf {
        return Err(format!("{}: fail-closed Z3-TV returned false", func.name));
    }
    if rec.parity_lanes < 64 {
        return Err(format!("{}: parity_lanes {} < 64", func.name, rec.parity_lanes));
    }
    let emitted_path = match cfg.emit_agx {
        Some(ref p) => write_agx_by_ext(p, &art, true)?,
        None => "none".to_owned(),
    };
    let tg = cfg.tg_req.max(1);
    let grid_tgs_x = cfg.grid_req.max(tg).saturating_add(tg - 1) / tg;
    let total_lanes = grid_tgs_x.saturating_mul(tg);
    let dispatch_cfg = AgxDispatchConfig {
        grid_tgs: [grid_tgs_x, 1, 1],
        tg_threads: [tg, 1, 1],
        grid_threads: [total_lanes, 1, 1],
        tg_sram_bytes: 8192,
        fuel_per_simdgroup: AGX_DEFAULT_FUEL,
    };
    if cfg.live_metal {
        let bin = resolve_pinned_dispatch_bin(cfg.dispatch_bin.as_deref())?;
        let live_out = run_live_metal_seatbelt(&bin, &func.name, &art.msl, &art.binarch_bytes, dispatch_cfg)?;
        let zicf = rec.zicf_sha256_hex();
        if cfg.json {
            println!(
                "{{\"fn\":\"{}\",\"target\":\"agx\",\"live_metal\":true,\"z3_icf\":true,\"zicf_sha256\":\"{zicf}\",\"proof_tier\":\"{}\",\"grid_threads\":{total_lanes},\"tg_threads\":{tg},\"fma_fusions\":{},\"dce_pruned\":{},\"gammas_flattened\":{},\"barriers_pruned\":{},\"trees_balanced\":{},\"chosen_tile_width\":{},\"live_stdout\":\"{}\",\"emitted_path\":\"{}\"}}",
                json_esc(&func.name), rec.proof_tier(), plan.fma_fusions, plan.dce_pruned, plan.gammas_flattened, plan.barriers_pruned, plan.trees_balanced, plan.chosen_tile_width, json_esc(&live_out), json_esc(&emitted_path)
            );
        } else {
            println!(
                "RATTLE_RUN fn={} target=agx live_metal=true z3_icf=true grid={total_lanes} tg={tg} fma_fusions={} dce_pruned={} gammas_flattened={} barriers_pruned={} trees_balanced={} chosen_tile_width={} proof_tier={} zicf_sha256={zicf} emitted_path={emitted_path} stdout={live_out}",
                func.name, plan.fma_fusions, plan.dce_pruned, plan.gammas_flattened, plan.barriers_pruned, plan.trees_balanced, plan.chosen_tile_width, rec.proof_tier()
            );
        }
        return Ok(());
    }
    let bound_lanes = if auto_lift.is_some() { cfg.grid_req } else { total_lanes };
    let uniforms = build_uniform_slots(&plan.opt_func, &art.uniform_params, bound_lanes, &cfg.uniforms)?;
    let mut dev = AgxDevice::new();
    if !uniforms.is_empty() {
        dev.set_uniforms(&uniforms)?;
    }
    let mut out_slot: Option<(u8, ElemTy)> = None;
    for b in &plan.opt_func.bufs {
        let buf = match b.access {
            BufAccess::MutNoAlias => {
                out_slot = Some((b.id, b.elem_ty));
                AgxBuffer::zeroed((total_lanes as usize).saturating_mul(usize::from(b.elem_ty.bytes()).max(1)))
            }
            _ => fill_agx_input_buf(b.elem_ty, total_lanes as usize, &cfg.inputs)?,
        };
        dev.bind_buffer(b.id, buf);
    }
    if out_slot.is_none() {
        if let Some(last) = plan.opt_func.bufs.last() {
            out_slot = Some((last.id, last.elem_ty));
        }
    }
    let stats = dev.dispatch_binarch(&art.binarch_bytes, dispatch_cfg)?;
    let lanes_executed = stats.simdgroups_executed.saturating_mul(32);
    let out_csv = match out_slot {
        Some((id, ty)) => dev
            .buffers
            .get(&id)
            .map_or_else(String::new, |b| format_agx_outputs(b, ty, (total_lanes as usize).min(64), cfg.json)),
        None => String::new(),
    };
    let zicf = rec.zicf_sha256_hex();
    if cfg.json {
        println!(
            "{{\"fn\":\"{}\",\"target\":\"agx\",\"z3_icf\":true,\"zicf_sha256\":\"{zicf}\",\"proof_tier\":\"{}\",\"lanes_executed\":{lanes_executed},\"grid_threads\":{total_lanes},\"tg_threads\":{tg},\"uniforms_bound\":{},\"fma_fusions\":{},\"dce_pruned\":{},\"gammas_flattened\":{},\"barriers_pruned\":{},\"trees_balanced\":{},\"chosen_tile_width\":{},\"outputs\":[{out_csv}],\"emitted_path\":\"{}\"}}",
            json_esc(&func.name), rec.proof_tier(), uniforms.len(), plan.fma_fusions, plan.dce_pruned, plan.gammas_flattened, plan.barriers_pruned, plan.trees_balanced, plan.chosen_tile_width, json_esc(&emitted_path)
        );
    } else {
        println!(
            "RATTLE_RUN fn={} target=agx z3_icf=true lanes={lanes_executed} grid={total_lanes} tg={tg} uniforms={} fma_fusions={} dce_pruned={} gammas_flattened={} barriers_pruned={} trees_balanced={} chosen_tile_width={} proof_tier={} zicf_sha256={zicf} emitted_path={emitted_path} outputs=[{out_csv}]",
            func.name, uniforms.len(), plan.fma_fusions, plan.dce_pruned, plan.gammas_flattened, plan.barriers_pruned, plan.trees_balanced, plan.chosen_tile_width, rec.proof_tier()
        );
    }
    Ok(())
}

fn run_cpu_standalone(cfg: &RunArgs, func: &Function) -> Result<(), String> {
    let plan = optimize_function_via_color_waist(func, IsaId::X86_64Avx2, cfg.allow_fma)?;
    let mut scalar_args = vec![0i64; plan.opt_func.params.len()];
    for (idx, val) in cfg.inputs.iter().enumerate() {
        if idx >= scalar_args.len() {
            break;
        }
        scalar_args[idx] = val.parse::<i64>().map_err(|e| format!("bad integer input `{val}`: {e}"))?;
    }
    let spec = ExecSpec {
        scalar_args,
        bench_iters: 1,
        exit_checksum: false,
        ..ExecSpec::default()
    };
    let mut b = compile_and_verify_function(&plan.opt_func, ArchProfile::X86_64Avx2, &CompileTarget::X86Exec(spec))?;
    if b.opt.reg_map.spills > 0 {
        return Err(format!("{}: spilled {} slot(s)", func.name, b.opt.reg_map.spills));
    }
    let rep = verify_x86_bundle_bytes(&mut b, 15_000)?;
    if !matches!(rep.verdict, TvVerdict::ProvenEquivalent) {
        return Err(format!("{}: fail-closed Z3 TV {:?}", func.name, rep.verdict));
    }
    let elf = match &b.artifact {
        CertifiedArtifact::X86Exec(c) => c.elf_bytes.as_slice(),
        _ => return Err("expected x86_64 executable ELF".to_owned()),
    };
    let (out_bytes, elapsed) = run_elf_exec_atomic(&func.name, elf)?;
    let out_val = if out_bytes.len() >= 8 {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&out_bytes[..8]);
        u64::from_le_bytes(arr)
    } else {
        0u64
    };
    let us = elapsed.as_micros();
    let tier = b.proof.trust_boundary.proof_tier.as_str();
    if cfg.json {
        println!(
            "{{\"fn\":\"{}\",\"target\":\"x86_64\",\"z3_icf\":true,\"proof_tier\":\"{tier}\",\"elapsed_us\":{us},\"fma_fusions\":{},\"dce_pruned\":{},\"gammas_flattened\":{},\"barriers_pruned\":{},\"trees_balanced\":{},\"chosen_tile_width\":{},\"outputs\":[{out_val}],\"out_bytes\":{}}}",
            json_esc(&func.name), plan.fma_fusions, plan.dce_pruned, plan.gammas_flattened, plan.barriers_pruned, plan.trees_balanced, plan.chosen_tile_width, out_bytes.len()
        );
    } else {
        println!(
            "RATTLE_RUN fn={} target=x86_64 z3_icf=true proof_tier={tier} elapsed_us={us} fma_fusions={} dce_pruned={} gammas_flattened={} barriers_pruned={} trees_balanced={} chosen_tile_width={} outputs=[{out_val}]",
            func.name, plan.fma_fusions, plan.dce_pruned, plan.gammas_flattened, plan.barriers_pruned, plan.trees_balanced, plan.chosen_tile_width
        );
    }
    Ok(())
}

/// Runs `rattle run` end-to-end on a standalone `.rt` or `.rs` source file.
pub fn run_rattle_standalone(tail: &[String]) -> i32 {
    let parsed = match parse_run_args(tail) {
        Ok(Some(p)) => p,
        Ok(None) => {
            println!("{RATTLE_USAGE}");
            return 0;
        }
        Err(e) => {
            eprintln!("rattle run failed: {e}");
            return 1;
        }
    };
    let res = (|| -> Result<(), String> {
        let (raw_bytes, src) = read_rs_or_rt(&parsed.path)?;
        let module = parse_rs_or_rt_module(&parsed.path, &src)?;
        module.validate().map_err(|e| format!("RVSDG validation failed: {e}"))?;
        let func = module.functions.first().ok_or("module contains no functions")?;
        let target_isa = match parsed.target {
            TargetChoice::Auto => {
                if module_uses_gpu_hardware(&module) {
                    IsaId::AppleAgxG14x
                } else {
                    IsaId::X86_64Avx2
                }
            }
            TargetChoice::X86_64 => IsaId::X86_64Avx2,
            TargetChoice::Agx => IsaId::AppleAgxG14x,
        };
        if target_isa == IsaId::AppleAgxG14x {
            run_gpu_standalone(&parsed, func, &raw_bytes)
        } else {
            run_cpu_standalone(&parsed, func)
        }
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("rattle run failed: {e}");
            1
        }
    }
}

pub(crate) fn dispatch_rattle_run(tail: &[String]) -> Result<ExitCode, String> {
    let code = run_rattle_standalone(tail);
    if code == 0 {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(code as u8))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_strides_and_json_non_finite_floats() {
        let u8b = fill_agx_input_buf(ElemTy::U8, 4, &["1".into(), "255".into()]).expect("u8");
        assert_eq!(u8b.bytes, vec![1, 255, 1, 255]);
        assert_eq!(format_agx_outputs(&u8b, ElemTy::U8, 4, true), "1,255,1,255");

        let i16b = fill_agx_input_buf(ElemTy::I16, 2, &["-7".into(), "300".into()]).expect("i16");
        assert_eq!(i16b.bytes.len(), 4);
        assert_eq!(format_agx_outputs(&i16b, ElemTy::I16, 2, true), "-7,300");

        let mut f32_bytes = Vec::new();
        for v in [1.5f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let fb = AgxBuffer { bytes: f32_bytes };
        assert_eq!(format_agx_outputs(&fb, ElemTy::F32, 4, true), "1.5,null,null,null");

        let mut f64_bytes = Vec::new();
        for v in [2.25f64, f64::NAN] {
            f64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let db = AgxBuffer { bytes: f64_bytes };
        assert_eq!(format_agx_outputs(&db, ElemTy::F64, 2, true), "2.25,null");
    }

    #[test]
    fn flags_allowed_before_and_after_path_and_dispatch_bin_pinned() {
        let tail = vec![
            "--target".into(), "agx".into(),
            "--uniforms".into(), "alpha=2.5".into(),
            "prog.rt".into(),
            "--json".into(),
        ];
        let parsed = parse_run_args(&tail).expect("parse ok").expect("some");
        assert_eq!(parsed.path, PathBuf::from("prog.rt"));
        assert_eq!(parsed.uniforms.get("alpha").map(String::as_str), Some("2.5"));
        assert!(parsed.json);
        assert!(resolve_pinned_dispatch_bin(Some(Path::new("zero-agx-dispatch"))).is_err());
    }
}
