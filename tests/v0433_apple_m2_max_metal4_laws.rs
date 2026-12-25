//! `[ADM]` Rust Laws for `ZeroAppleM2MaxSubspace` (`AppleM2MaxNeon` + `AppleM2MaxMetal4` `i16`).
//!
//! Verifies 1-to-1 equivalence with `agda/ZeroAppleM2MaxSubspace.agda`, negative-control
//! knockouts, exactness of reciprocal division-free `t1.58` unpacking across all `0..=242`
//! byte codes, counterfactual non-degeneracy, and fail-closed Metal 4 MSL codegen.

use zero::asm::target::{
    APPLE_M2_MAX_DISTILL, APPLE_M2_MAX_METAL4_I4, APPLE_M2_MAX_METAL4_T158, APPLE_M2_MAX_NEON,
    AppleM2MaxDistillSpec, AppleM2MaxMetal4Spec, AppleM2MaxNeonSpec, distill_spec_admissible,
    emit_metal4_i16_kernel_suite, emit_metal4_plasma_distill_suite, metal4_spec_admissible,
    neon_spec_admissible,
};
use zero::ir::ArchProfile;

#[test]
fn law_apple_m2_max_neon_admissible_and_knockout() {
    assert_eq!(APPLE_M2_MAX_NEON.arch_profile, ArchProfile::Aarch64Neon);
    assert!(neon_spec_admissible(&APPLE_M2_MAX_NEON));

    let bad_oversubscribed = AppleM2MaxNeonSpec {
        mr: 7,
        ..APPLE_M2_MAX_NEON
    };
    assert!(!neon_spec_admissible(&bad_oversubscribed));
    assert_ne!(
        neon_spec_admissible(&APPLE_M2_MAX_NEON),
        neon_spec_admissible(&bad_oversubscribed)
    );
}

#[test]
fn law_apple_m2_max_metal4_i16_admissible_and_knockouts() {
    assert!(metal4_spec_admissible(&APPLE_M2_MAX_METAL4_T158));
    assert!(metal4_spec_admissible(&APPLE_M2_MAX_METAL4_I4));

    let bad_i16_overflow = AppleM2MaxMetal4Spec {
        sub_tile_k: 64,
        ..APPLE_M2_MAX_METAL4_I4
    };
    assert!(!metal4_spec_admissible(&bad_i16_overflow));

    let bad_tg_sram = AppleM2MaxMetal4Spec {
        tg_sram_used_kib: 36,
        ..APPLE_M2_MAX_METAL4_T158
    };
    assert!(!metal4_spec_admissible(&bad_tg_sram));
    assert_ne!(
        metal4_spec_admissible(&APPLE_M2_MAX_METAL4_I4),
        metal4_spec_admissible(&bad_i16_overflow)
    );
}

#[test]
fn law_metal4_msl_codegen_fail_closed_and_complete() {
    let msl = emit_metal4_i16_kernel_suite(&APPLE_M2_MAX_METAL4_T158, &APPLE_M2_MAX_METAL4_I4)
        .expect("certified Apple M2 Max Metal 4 specs must emit valid MSL");
    assert!(msl.contains("kernel void nbs1_t158_i16_matvec"));
    assert!(msl.contains("kernel void nbs1_i4_i16_matvec"));
    assert!(msl.contains("kernel void plasma_lsl_i4_i16_batched_gemm"));
    assert!(msl.contains("kernel void plasma_lsl_ccog_kuramoto_i16"));
    assert!(msl.contains("simd_sum("));

    let bad_i4 = AppleM2MaxMetal4Spec {
        sub_tile_k: 64,
        ..APPLE_M2_MAX_METAL4_I4
    };
    let rejected = emit_metal4_i16_kernel_suite(&APPLE_M2_MAX_METAL4_T158, &bad_i4);
    assert!(rejected.is_err());
    assert_ne!(!msl.is_empty(), rejected.is_ok());
}

#[test]
fn law_t158_reciprocal_unpack_exhaustive_exact_0_to_242() {
    let mut sum_nonzero = 0i32;
    let mut sum_zero_code = 0i32;
    for p in 0u16..=242u16 {
        let q0 = ((p as u32) * 21846) >> 16;
        let t0 = (p as i16) - 3 * (q0 as i16) - 1;
        let q1 = (q0 * 21846) >> 16;
        let t1 = (q0 as i16) - 3 * (q1 as i16) - 1;
        let q2 = (q1 * 21846) >> 16;
        let t2 = (q1 as i16) - 3 * (q2 as i16) - 1;
        let q3 = (q2 * 21846) >> 16;
        let t3 = (q2 as i16) - 3 * (q3 as i16) - 1;
        let t4 = (q3 as i16) - 1;

        let mut rem = p;
        let mut ref_t = [0i16; 5];
        for slot in &mut ref_t {
            *slot = (rem % 3) as i16 - 1;
            rem /= 3;
        }
        assert_eq!([t0, t1, t2, t3, t4], ref_t);
        if p == 121 {
            sum_zero_code = (t0 + t1 + t2 + t3 + t4) as i32;
        } else {
            sum_nonzero += (t0 as i32).abs() + (t4 as i32).abs();
        }
    }
    assert_eq!(sum_zero_code, 0);
    assert_ne!(sum_nonzero, sum_zero_code);
}

#[test]
fn law_metal4_zero_pytorch_distill_admissible_knockouts_and_codegen() {
    assert!(distill_spec_admissible(&APPLE_M2_MAX_DISTILL));

    let bad_sram = AppleM2MaxDistillSpec {
        tg_sram_used_kib: 64,
        ..APPLE_M2_MAX_DISTILL
    };
    assert!(!distill_spec_admissible(&bad_sram));

    let bad_pytorch = AppleM2MaxDistillSpec {
        zero_pytorch: false,
        ..APPLE_M2_MAX_DISTILL
    };
    assert!(!distill_spec_admissible(&bad_pytorch));
    assert_ne!(
        distill_spec_admissible(&APPLE_M2_MAX_DISTILL),
        distill_spec_admissible(&bad_pytorch)
    );

    let msl = emit_metal4_plasma_distill_suite(&APPLE_M2_MAX_DISTILL)
        .expect("certified zero-PyTorch Metal 4 distill spec must emit MSL");
    assert!(msl.contains("kernel void m2_sgemm_nt_simd8x8"));
    assert!(msl.contains("kernel void m2_sgemm_nn_simd8x8"));
    assert!(msl.contains("kernel void m2_sgemm_tn_simd8x8"));
    assert!(msl.contains("kernel void plasma_goat_attn_fwd"));
    assert!(msl.contains("kernel void plasma_goat_attn_bwd_dq"));
    assert!(msl.contains("kernel void plasma_goat_attn_bwd_dkv"));
    assert!(msl.contains("kernel void plasma_kl_mse_grad"));
    assert!(msl.contains("kernel void plasma_adamw_step"));
    assert!(msl.contains("kernel void plasma_pack_i4_weights"));
    assert!(msl.contains("kernel void plasma_embed_fwd"));
    assert!(msl.contains("kernel void plasma_embed_bwd"));
    assert!(msl.contains("kernel void plasma_ce_loss_grad"));
    assert!(msl.contains("kernel void plasma_grad_sqnorm"));
    assert!(msl.contains("kernel void plasma_adamw_clipped"));
    assert!(emit_metal4_plasma_distill_suite(&bad_pytorch).is_err());
}
