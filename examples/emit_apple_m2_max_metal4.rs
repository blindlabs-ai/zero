//! Emits `zero`'s Cubical-Agda-certified Apple M2 Max Metal 4 `i16` MSL kernel suite.
//!
//! Usage: `cargo run --release --example emit_apple_m2_max_metal4 -- [output.metal]`

use std::env;
use std::fs;
use std::process::ExitCode;

use zero::asm::target::{
    APPLE_M2_MAX_DISTILL, APPLE_M2_MAX_METAL4_I4, APPLE_M2_MAX_METAL4_T158, APPLE_M2_MAX_NEON,
    distill_spec_admissible, emit_metal4_i16_kernel_suite, emit_metal4_plasma_distill_suite,
    metal4_spec_admissible, neon_spec_admissible,
};

fn main() -> ExitCode {
    if !neon_spec_admissible(&APPLE_M2_MAX_NEON) {
        eprintln!("FAIL: APPLE_M2_MAX_NEON violated ZeroAppleM2MaxSubspace");
        return ExitCode::FAILURE;
    }
    if !metal4_spec_admissible(&APPLE_M2_MAX_METAL4_T158)
        || !metal4_spec_admissible(&APPLE_M2_MAX_METAL4_I4)
        || !distill_spec_admissible(&APPLE_M2_MAX_DISTILL)
    {
        eprintln!("FAIL: APPLE_M2_MAX_METAL4 violated ZeroAppleM2MaxSubspace");
        return ExitCode::FAILURE;
    }
    let msl = match emit_metal4_i16_kernel_suite(&APPLE_M2_MAX_METAL4_T158, &APPLE_M2_MAX_METAL4_I4)
    {
        Ok(s) => s,
        Err(e) => {
            eprintln!("FAIL: {e}");
            return ExitCode::FAILURE;
        }
    };
    let distill_msl = match emit_metal4_plasma_distill_suite(&APPLE_M2_MAX_DISTILL) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("FAIL: {e}");
            return ExitCode::FAILURE;
        }
    };
    let args: Vec<String> = env::args().collect();
    if let Some(out_path) = args.get(1) {
        if let Err(e) = fs::write(out_path, &msl) {
            eprintln!("FAIL writing {out_path}: {e}");
            return ExitCode::FAILURE;
        }
        if let Some(distill_path) = args.get(2) {
            if let Err(e) = fs::write(distill_path, &distill_msl) {
                eprintln!("FAIL writing {distill_path}: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "ZERO_EMIT_METAL4_OK i16={out_path} ({}B) distill={distill_path} ({}B) zero_pytorch={}",
                msl.len(),
                distill_msl.len(),
                APPLE_M2_MAX_DISTILL.zero_pytorch
            );
        } else {
            println!(
                "ZERO_EMIT_METAL4_OK path={out_path} bytes={} neon={} cores={} simd={} i16_2x={}",
                msl.len(),
                APPLE_M2_MAX_NEON.name,
                APPLE_M2_MAX_METAL4_I4.gpu_cores,
                APPLE_M2_MAX_METAL4_I4.simd_width,
                APPLE_M2_MAX_METAL4_I4.native_i16_rate_2x
            );
        }
    } else {
        print!("{msl}");
    }
    ExitCode::SUCCESS
}
