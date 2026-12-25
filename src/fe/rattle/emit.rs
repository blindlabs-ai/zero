// Copyright 2026 BlindLabs
//! Cross-target and Apple M2 Max G14X AGX emission helpers for `.rt` Rattle sources.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use crate::fe::FrontendError;
use crate::ir::util::sha256_hex;

use super::parse::{
    STAGE_TMP_SEQ, sanitize_ident, stage_rattle_source_in, stage_rattle_source_mode_in,
    write_atomic_if_changed,
};
use super::{
    RATTLE_SUPPORTED_TARGETS, RattleAgxArtifact, RattleTargetArtifact, default_rattle_stage_dir,
    is_supported_rattle_target,
};

struct TempDirCleanup(PathBuf);

impl Drop for TempDirCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Compiles a `.rt` (or `.rs`) source file natively for one of [`RATTLE_SUPPORTED_TARGETS`].
///
/// Selects `--crate-type=cdylib` for `.wasm` outputs, `--crate-type=lib --emit=obj` for
/// `.o`/`.obj` outputs, and `--crate-type=rlib` otherwise.
pub fn compile_rattle_for_target(
    src_path: &Path,
    target_triple: &str,
    out_path: Option<&Path>,
    edition: &str,
) -> Result<RattleTargetArtifact, FrontendError> {
    if !is_supported_rattle_target(target_triple) {
        return Err(FrontendError::new(format!(
            "unsupported rattle target `{target_triple}` (expected one of: {})",
            RATTLE_SUPPORTED_TARGETS.join(", ")
        )));
    }
    let staged = stage_rattle_source_mode_in(
        src_path,
        &default_rattle_stage_dir(),
        target_triple.ends_with("-none"),
    )?;
    let stem = sanitize_ident(
        src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("rattle_crate"),
    );
    let output_path = match out_path {
        Some(p) => p.to_path_buf(),
        None => default_rattle_stage_dir()
            .join("out")
            .join(format!("{stem}_{}_{target_triple}.rlib", &staged.orig_sha256[..16])),
    };
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("rlib");
    let (crate_type, emit_kind, emit_flag) = match ext {
        "wasm" => {
            if target_triple != "wasm32-unknown-unknown" {
                return Err(FrontendError::new(format!(
                    ".wasm output requires target wasm32-unknown-unknown, got `{target_triple}`"
                )));
            }
            ("cdylib", "wasm", None)
        }
        "o" | "obj" => ("lib", "obj", Some("--emit=obj")),
        _ => ("rlib", "rlib", None),
    };
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| FrontendError::new(format!("mkdir {}: {e}", parent.display())))?;
    }
    let work_dir = src_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(env::temp_dir);
    let tmp_dir_guard = {
        let parent = output_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let mut created = None;
        for _ in 0..64 {
            let seq = STAGE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_dir = parent.join(format!(".tmp.{}.{seq}", std::process::id()));
            let mut dir_builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                dir_builder.mode(0o700);
            }
            match dir_builder.create(&tmp_dir) {
                Ok(()) => {
                    created = Some(TempDirCleanup(tmp_dir));
                    break;
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(FrontendError::new(format!(
                        "mkdir {}: {e}",
                        tmp_dir.display()
                    )));
                }
            }
        }
        created.ok_or_else(|| {
            FrontendError::new("failed to allocate unique rattle temp dir after retries")
        })?
    };
    let compile_out_path = tmp_dir_guard.0.join(
        output_path
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("out.rlib")),
    );
    let mut cmd = crate::fe::mir_bridge::tool_command_for_dir(false, &work_dir);
    cmd.args([
        "--edition",
        edition,
        "--target",
        target_triple,
        "--crate-type",
        crate_type,
        "--crate-name",
        &stem,
        "-C",
        "opt-level=3",
    ]);
    if let Some(ef) = emit_flag {
        cmd.arg(ef);
    }
    cmd.arg("-o").arg(&compile_out_path).arg(&staged.staged_path);
    let out = cmd
        .output()
        .map_err(|e| FrontendError::new(format!("spawn rustc for {target_triple}: {e}")))?;
    if !out.status.success() {
        return Err(FrontendError::new(format!(
            "rustc --target {target_triple} failed for {}: {}",
            src_path.display(),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let bytes = fs::read(&compile_out_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", compile_out_path.display())))?;
    if let Err(e) = fs::rename(&compile_out_path, &output_path) {
        return Err(FrontendError::new(format!(
            "rename {} -> {}: {e}",
            compile_out_path.display(),
            output_path.display()
        )));
    }
    drop(tmp_dir_guard);
    let output_sha256 = sha256_hex(&bytes);
    Ok(RattleTargetArtifact {
        staged,
        target_triple: target_triple.to_owned(),
        output_path,
        crate_type: crate_type.to_owned(),
        emit_kind: emit_kind.to_owned(),
        output_bytes: bytes.len(),
        output_sha256,
    })
}

/// Compile a `.rt` Rattle source file through RVSDG -> `ZMTL0001` (+ optional Z3 `ZICF0001`)
/// -> raw Apple M2 Max G14X AGX machine code, verify Single Axiom Law parity, and optionally
/// write raw `.agx` or `.binarch` bytes to `out_path`.
pub fn compile_rattle_to_agx(
    src_path: &Path,
    out_path: Option<&Path>,
    certify_z3: bool,
) -> Result<RattleAgxArtifact, FrontendError> {
    let staged = stage_rattle_source_in(src_path, &default_rattle_stage_dir())?;
    let staged_src = fs::read_to_string(&staged.staged_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", staged.staged_path.display())))?;
    let raw_orig = fs::read(src_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", src_path.display())))?;
    let module = crate::fe::parse_rust_module(&staged_src)
        .map_err(|e| FrontendError::new(format!("parse rattle module: {e}")))?;
    module
        .validate()
        .map_err(|e| FrontendError::new(format!("RVSDG validation failed: {e}")))?;
    let func = module
        .functions
        .first()
        .ok_or_else(|| FrontendError::new("rattle module contains no functions"))?;
    let auto_lift = crate::opt::try_auto_lift_plain_loop_to_gpu(func);
    let (agx, parity_samples) = if auto_lift.is_some()
        || super::e2e_audit::uses_gpu_hardware(func)
        || crate::fe::agda::emit_rattle_grid::is_grid_rvsdg_fn(func)
    {
        let target_f = auto_lift.as_ref().map_or(func, |lift| &lift.lifted);
        let (grid, _cw_plan) =
            crate::asm::agx::compile_grid_rvsdg_to_agx_g14x_opt(target_f, false)
                .map_err(FrontendError::new)?;
        let rec = crate::asm::agx::verify_agx_grid_full(
            target_f,
            &grid,
            &raw_orig,
            crate::asm::agx::AGX_GRID_DEFAULT_SEED,
            certify_z3,
        )
        .map_err(FrontendError::new)?;
        let art = crate::asm::agx::CompiledAgxArtifact {
            fn_name: grid.fn_name,
            arity: target_f.params.len(),
            agx_code: grid.agx_code,
            binarch_bytes: grid.binarch_bytes,
            zmtl_bytes: Vec::new(),
            zmtl_bundled: Vec::new(),
            msl: grid.msl,
            z3_certified: rec.z3_icf,
            agx_insn_count: grid.agx_insn_count,
        };
        (art, rec.parity_lanes)
    } else {
        let agx = crate::asm::agx::compile_rvsdg_to_agx_g14x(func, &raw_orig, certify_z3)
            .map_err(FrontendError::new)?;

        let mut rng = 0x5254_4147_5830_0001u64;
        let arity = func.params.len();
        let sample_count = 32usize;
        let mut samples = Vec::with_capacity(sample_count);
        for idx in 0..sample_count {
            let mut row = Vec::with_capacity(arity);
            for _ in 0..arity {
                let v = match idx {
                    0 => 0u32,
                    1 => 1u32,
                    2 => u32::MAX,
                    _ => crate::asm::agx::splitmix64_next(&mut rng) as u32,
                };
                row.push(v);
            }
            samples.push(row);
        }
        crate::asm::agx::verify_agx_single_axiom_parity(
            func,
            &agx.agx_code,
            &agx.zmtl_bytes,
            &samples,
        )
        .map_err(FrontendError::new)?;
        (agx, samples.len())
    };

    let (output_path, payload): (Option<PathBuf>, &[u8]) = match out_path {
        Some(p) => {
            if let Some(parent) = p.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| FrontendError::new(format!("mkdir {}: {e}", parent.display())))?;
            }
            let bytes = match p.extension().and_then(|e| e.to_str()) {
                Some("binarch") => agx.binarch_bytes.as_slice(),
                Some("metal") => agx.msl.as_bytes(),
                _ => agx.agx_code.as_slice(),
            };
            write_atomic_if_changed(p, bytes)?;
            (Some(p.to_path_buf()), bytes)
        }
        None => (None, agx.agx_code.as_slice()),
    };
    let output_bytes = payload.len();
    let output_sha256 = sha256_hex(payload);
    Ok(RattleAgxArtifact {
        staged,
        agx,
        output_path,
        output_bytes,
        output_sha256,
        parity_samples,
    })
}

/// Compile a `.rt` Rattle source file to native Apple M2 Max G14X AGX machine code,
/// verify Single Axiom Law parity against RVSDG and `MetalGpuMachine`, and interpret
/// the decoded raw G14X instructions on `args`.
pub fn eval_rattle_on_agx(src_path: &Path, args: &[u32]) -> Result<u32, FrontendError> {
    let art = compile_rattle_to_agx(src_path, None, false)?;
    let staged_src = fs::read_to_string(&art.staged.staged_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", art.staged.staged_path.display())))?;
    let module = crate::fe::parse_rust_module(&staged_src)
        .map_err(|e| FrontendError::new(format!("parse rattle module: {e}")))?;
    let func = module
        .functions
        .first()
        .ok_or_else(|| FrontendError::new("rattle module contains no functions"))?;
    let sample = vec![args.to_vec()];
    crate::asm::agx::verify_agx_single_axiom_parity(
        func,
        &art.agx.agx_code,
        &art.agx.zmtl_bytes,
        &sample,
    )
    .map_err(FrontendError::new)?;
    crate::asm::agx::eval_agx_g14x(&art.agx.agx_code, args).map_err(FrontendError::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_rattle_to_agx_auto_lifts_plain_loop_with_z3_parity() {
        let seq = STAGE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("zero_rt_agx_lift_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        let _cleanup = TempDirCleanup(dir.clone());

        let add_path = dir.join("vadd_plain.rt");
        let sub_path = dir.join("vsub_plain.rt");
        let add_src = "pub fn vadd(a: &[f32], b: &[f32], out: &mut [f32]) {\n    for i in 0..out.len() {\n        out[i] = a[i] + b[i];\n    }\n}\n";
        let sub_src = "pub fn vsub(a: &[f32], b: &[f32], out: &mut [f32]) {\n    for i in 0..out.len() {\n        out[i] = a[i] - b[i];\n    }\n}\n";
        fs::write(&add_path, add_src).expect("write vadd_plain.rt");
        fs::write(&sub_path, sub_src).expect("write vsub_plain.rt");

        let add_art = compile_rattle_to_agx(&add_path, None, true).expect("compile vadd");
        let sub_art = compile_rattle_to_agx(&sub_path, None, true).expect("compile vsub");

        assert!(add_art.agx.z3_certified, "vadd must be z3_certified");
        assert!(sub_art.agx.z3_certified, "vsub must be z3_certified");
        assert!(
            add_art.parity_samples >= 64,
            "expected >= 64 parity samples, got {}",
            add_art.parity_samples
        );
        assert!(
            sub_art.parity_samples >= 64,
            "expected >= 64 parity samples, got {}",
            sub_art.parity_samples
        );
        assert!(add_art.agx.agx_insn_count > 0);
        assert!(!add_art.agx.agx_code.is_empty());
        assert_ne!(add_art.agx.agx_code, sub_art.agx.agx_code);
    }
}
