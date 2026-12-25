//! Cubical-Agda-certified Zero-PyTorch Apple M2 Max Metal 4 `simdgroup_float8x8`
//! Distillation, Analytical Backward, Continual OPIN, and On-GPU `i4` Pack Codegen for `zero`.
//!
//! Formally mirrored 1-to-1 with Section 4 of `agda/ZeroAppleM2MaxSubspace.agda`
//! (`--cubical --safe --guardedness`, zero postulates, exact bilinear adjoint commutation).

#![forbid(unsafe_code)]

/// Apple M2 Max Metal 4 zero-PyTorch distillation specification (`32x32` tiled `simdgroup_float8x8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AppleM2MaxDistillSpec {
    pub name: &'static str,
    pub tile_m: u16,
    pub tile_n: u16,
    pub tile_k: u16,
    pub simd_mat: u16,
    pub tg_sram_used_kib: u16,
    pub tg_sram_budget_kib: u16,
    pub zero_pytorch: bool,
    pub zero_python: bool,
    pub zero_std_core: bool,
}

/// Authoritative Apple M2 Max Metal 4 zero-PyTorch distillation spec (`8 KiB <= 32 KiB`).
pub const APPLE_M2_MAX_DISTILL: AppleM2MaxDistillSpec = AppleM2MaxDistillSpec {
    name: "apple-m2-max-metal4-distill-simd8x8",
    tile_m: 32,
    tile_n: 32,
    tile_k: 32,
    simd_mat: 8,
    tg_sram_used_kib: 8,
    tg_sram_budget_kib: 32,
    zero_pytorch: true,
    zero_python: true,
    zero_std_core: true,
};

/// Checks the Cubical Agda `distillAdmissible` predicate fail-closed.
#[must_use]
pub const fn distill_spec_admissible(d: &AppleM2MaxDistillSpec) -> bool {
    d.simd_mat == 8
        && d.tile_m == 32
        && d.tile_n == 32
        && d.tile_k == 32
        && d.tg_sram_used_kib <= d.tg_sram_budget_kib
        && d.zero_pytorch
        && d.zero_python
        && d.zero_std_core
}

/// Emits `zero`'s deterministic Apple M2 Max Metal 4 `simdgroup_float8x8` zero-PyTorch
/// forward + analytical backward + `CCOG` + `Plasma-GOAT` + `SwiGLU` + `KL/MSE` + `AdamW` +
/// on-GPU `i4` weight packer Shading Language (`MSL`) kernel suite.
pub fn emit_metal4_plasma_distill_suite(
    spec: &AppleM2MaxDistillSpec,
) -> Result<String, &'static str> {
    if !distill_spec_admissible(spec) {
        return Err("Metal 4 distill spec violates ZeroAppleM2MaxSubspace admissibility");
    }
    Ok(METAL4_DISTILL_MSL.to_string())
}

const METAL4_DISTILL_MSL: &str = r#"// Auto-emitted by BlindLabs zero (ZeroAppleM2MaxSubspace.agda Section 4 certified).
// Zero-PyTorch Apple M2 Max Metal 4 simdgroup_float8x8 Distillation + i4 Pack Engine.
#include <metal_stdlib>
using namespace metal;

// 1A. Hardware simdgroup_float8x8 SGEMM NT: C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C
// 128 threads (4 SIMDgroups -> 32x32 output tile, 8 KiB TG SRAM <= 32 KiB budget).
kernel void m2_sgemm_nt_simd8x8(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint4&     dims [[buffer(3)]],   // (M, N, K, flags: bit0=accum)
    uint2               tg_pos [[threadgroup_position_in_grid]],
    uint                tid [[thread_index_in_threadgroup]],
    uint                sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];
    uint M = dims.x, N = dims.y, K = dims.z, accum = dims.w & 1u;
    uint m0 = tg_pos.y * 32u, n0 = tg_pos.x * 32u;
    uint sg_r = (sg_id >> 1u) * 16u, sg_c = (sg_id & 1u) * 16u;

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        for (uint s = 0u; s < 8u; ++s) {
            uint idx = s * 128u + tid;
            uint lr = idx >> 5u, lk = idx & 31u;
            uint gm = m0 + lr, gn = n0 + lr, gk = k0 + lk;
            As[idx] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
            Bs[idx] = (gn < N && gk < K) ? B[gn * K + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kt = 0u; kt < 32u; kt += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[(sg_r + 0u) * 32u + kt], 32);
            simdgroup_load(ma1, &As[(sg_r + 8u) * 32u + kt], 32);
            simdgroup_load(mb0, &Bs[(sg_c + 0u) * 32u + kt], 32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[(sg_c + 8u) * 32u + kt], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(mc00, &As[(sg_r + 0u) * 32u + (sg_c + 0u)], 32);
    simdgroup_store(mc01, &As[(sg_r + 0u) * 32u + (sg_c + 8u)], 32);
    simdgroup_store(mc10, &As[(sg_r + 8u) * 32u + (sg_c + 0u)], 32);
    simdgroup_store(mc11, &As[(sg_r + 8u) * 32u + (sg_c + 8u)], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < 8u; ++s) {
        uint idx = s * 128u + tid;
        uint lr = idx >> 5u, lc = idx & 31u;
        uint gm = m0 + lr, gn = n0 + lc;
        if (gm < M && gn < N) {
            float v = As[idx];
            C[gm * N + gn] = accum ? (C[gm * N + gn] + v) : v;
        }
    }
}

// 1B. Hardware simdgroup_float8x8 SGEMM NN: C[M, K] = A[M, N] * B[N, K] (+ C if accum)
kernel void m2_sgemm_nn_simd8x8(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint4&     dims [[buffer(3)]],   // (M, K_out, N_red, flags)
    uint2               tg_pos [[threadgroup_position_in_grid]],
    uint                tid [[thread_index_in_threadgroup]],
    uint                sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];
    uint M = dims.x, K = dims.y, N = dims.z, accum = dims.w & 1u;
    uint m0 = tg_pos.y * 32u, k0 = tg_pos.x * 32u;
    uint sg_r = (sg_id >> 1u) * 16u, sg_c = (sg_id & 1u) * 16u;

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint n0 = 0u; n0 < N; n0 += 32u) {
        for (uint s = 0u; s < 8u; ++s) {
            uint idx = s * 128u + tid;
            uint lr = idx >> 5u, lc = idx & 31u;
            uint gm = m0 + lr, gn_a = n0 + lc;
            uint gn_b = n0 + lr, gk = k0 + lc;
            As[idx] = (gm < M && gn_a < N) ? A[gm * N + gn_a] : 0.0f;
            Bs[idx] = (gn_b < N && gk < K) ? B[gn_b * K + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint nt = 0u; nt < 32u; nt += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[(sg_r + 0u) * 32u + nt], 32);
            simdgroup_load(ma1, &As[(sg_r + 8u) * 32u + nt], 32);
            simdgroup_load(mb0, &Bs[nt * 32u + (sg_c + 0u)], 32);
            simdgroup_load(mb1, &Bs[nt * 32u + (sg_c + 8u)], 32);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(mc00, &As[(sg_r + 0u) * 32u + (sg_c + 0u)], 32);
    simdgroup_store(mc01, &As[(sg_r + 0u) * 32u + (sg_c + 8u)], 32);
    simdgroup_store(mc10, &As[(sg_r + 8u) * 32u + (sg_c + 0u)], 32);
    simdgroup_store(mc11, &As[(sg_r + 8u) * 32u + (sg_c + 8u)], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < 8u; ++s) {
        uint idx = s * 128u + tid;
        uint lr = idx >> 5u, lc = idx & 31u;
        uint gm = m0 + lr, gk = k0 + lc;
        if (gm < M && gk < K) {
            float v = As[idx];
            C[gm * K + gk] = accum ? (C[gm * K + gk] + v) : v;
        }
    }
}

// 1C. Hardware simdgroup_float8x8 SGEMM TN: C[N, K] = A[M, N]^T * B[M, K] (+ C if accum)
kernel void m2_sgemm_tn_simd8x8(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float*       C [[buffer(2)]],
    constant uint4&     dims [[buffer(3)]],   // (N_out, K_out, M_red, flags)
    uint2               tg_pos [[threadgroup_position_in_grid]],
    uint                tid [[thread_index_in_threadgroup]],
    uint                sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[32 * 32];
    threadgroup float Bs[32 * 32];
    uint N = dims.x, K = dims.y, M = dims.z, accum = dims.w & 1u;
    uint n0 = tg_pos.y * 32u, k0 = tg_pos.x * 32u;
    uint sg_r = (sg_id >> 1u) * 16u, sg_c = (sg_id & 1u) * 16u;

    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint m0 = 0u; m0 < M; m0 += 32u) {
        for (uint s = 0u; s < 8u; ++s) {
            uint idx = s * 128u + tid;
            uint lr = idx >> 5u, lc = idx & 31u;
            uint gm = m0 + lc;
            uint gn = n0 + lr, gk = k0 + lr;
            As[idx] = (gm < M && gn < N) ? A[gm * N + gn] : 0.0f;
            Bs[idx] = (gm < M && gk < K) ? B[gm * K + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint mt = 0u; mt < 32u; mt += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &As[(sg_r + 0u) * 32u + mt], 32);
            simdgroup_load(ma1, &As[(sg_r + 8u) * 32u + mt], 32);
            simdgroup_load(mb0, &Bs[(sg_c + 0u) * 32u + mt], 32, ulong2(0, 0), true);
            simdgroup_load(mb1, &Bs[(sg_c + 8u) * 32u + mt], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc00, ma0, mb0, mc00);
            simdgroup_multiply_accumulate(mc01, ma0, mb1, mc01);
            simdgroup_multiply_accumulate(mc10, ma1, mb0, mc10);
            simdgroup_multiply_accumulate(mc11, ma1, mb1, mc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(mc00, &As[(sg_r + 0u) * 32u + (sg_c + 0u)], 32);
    simdgroup_store(mc01, &As[(sg_r + 0u) * 32u + (sg_c + 8u)], 32);
    simdgroup_store(mc10, &As[(sg_r + 8u) * 32u + (sg_c + 0u)], 32);
    simdgroup_store(mc11, &As[(sg_r + 8u) * 32u + (sg_c + 8u)], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < 8u; ++s) {
        uint idx = s * 128u + tid;
        uint lr = idx >> 5u, lc = idx & 31u;
        uint gn = n0 + lr, gk = k0 + lc;
        if (gn < N && gk < K) {
            float v = As[idx];
            C[gn * K + gk] = accum ? (C[gn * K + gk] + v) : v;
        }
    }
}

// 2. Unit-RMS Wave Normalization Forward & Exact Analytical Backward.
kernel void plasma_rmsnorm_fwd(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device float*       y [[buffer(2)]],
    device float*       r [[buffer(3)]],
    constant uint2&     nd [[buffer(4)]], // (N_rows, D)
    uint                row [[threadgroup_position_in_grid]],
    uint                lane [[thread_index_in_simdgroup]]
) {
    uint N = nd.x, D = nd.y;
    if (row >= N) return;
    float s = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        float v = x[row * D + d];
        s += v * v;
    }
    float inv_r = rsqrt(simd_sum(s) / float(D) + 1e-6f);
    if (lane == 0u) r[row] = inv_r;
    for (uint d = lane; d < D; d += 32u) {
        y[row * D + d] = x[row * D + d] * inv_r * g[d];
    }
}

kernel void plasma_rmsnorm_bwd_dx(
    device const float* x [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* r [[buffer(2)]],
    device const float* dy [[buffer(3)]],
    device float*       dx [[buffer(4)]],
    constant uint2&     nd [[buffer(5)]],
    uint                row [[threadgroup_position_in_grid]],
    uint                lane [[thread_index_in_simdgroup]]
) {
    uint N = nd.x, D = nd.y;
    if (row >= N) return;
    float inv_r = r[row];
    float dot = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        dot += dy[row * D + d] * g[d] * x[row * D + d];
    }
    float c = simd_sum(dot) * (inv_r * inv_r) / float(D);
    for (uint d = lane; d < D; d += 32u) {
        dx[row * D + d] = inv_r * (dy[row * D + d] * g[d] - x[row * D + d] * c);
    }
}

kernel void plasma_rmsnorm_bwd_dg(
    device const float* x [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float*       dg [[buffer(3)]],
    constant uint2&     nd [[buffer(4)]],
    uint                d [[thread_position_in_grid]]
) {
    uint N = nd.x, D = nd.y;
    if (d >= D) return;
    float s = 0.0f;
    for (uint row = 0u; row < N; ++row) {
        s += dy[row * D + d] * x[row * D + d] * r[row];
    }
    dg[d] += s;
}

// 3. Plasma-GOAT Rational Chebyshev-I CCOG + Soft-RCD Attention Forward & Analytical Backward.
// Layout: Q, K, V, Out are [B, T, H * Dh] row-major; P is [B, H, T, T].
// alpha is [H * 4] (Chebyshev T0..T3 weights), sink is [H]. rcd_tail_len > 0 enables bidirectional tail!
kernel void plasma_goat_attn_fwd(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* alpha [[buffer(3)]],
    device const float* sink [[buffer(4)]],
    device float*       Out [[buffer(5)]],
    device float*       P [[buffer(6)]],
    constant uint4&     cfg [[buffer(7)]], // (B, T, H, Dh)
    constant uint&      rcd_tail [[buffer(8)]],
    uint3               gid [[thread_position_in_grid]] // (q, h, b)
) {
    uint q = gid.x, h = gid.y, b = gid.z;
    uint B = cfg.x, T = cfg.y, H = cfg.z, Dh = cfg.w;
    if (b >= B || h >= H || q >= T) return;
    uint D = H * Dh;
    uint k_lim = (rcd_tail > 0u && q >= T - rcd_tail) ? T : (q + 1u);
    float scale = rsqrt(float(Dh));
    float a0 = alpha[h * 4u + 0u], a1 = alpha[h * 4u + 1u];
    float a2 = alpha[h * 4u + 2u], a3 = alpha[h * 4u + 3u];
    float sk = sink[h];
    device const float* qp = Q + (b * T + q) * D + h * Dh;
    device float* prow = P + ((b * H + h) * T + q) * T;

    float mx = -1e30f;
    for (uint k = 0u; k < k_lim; ++k) {
        device const float* kp = K + (b * T + k) * D + h * Dh;
        float dot = 0.0f;
        for (uint d = 0u; d < Dh; ++d) dot += qp[d] * kp[d];
        // Scale-invariant rational Cayley coordinate rel(d) = d / (|d| + 32) in (-1, 1):
        // 100% invariant between T=128 training, T=256 eval, and len=12..256 AR generation!
        float dist = float(int(k) - int(q));
        float rel = dist / (fabs(dist) + 32.0f);
        float t2 = 2.0f * rel * rel - 1.0f;
        float t3 = 4.0f * rel * rel * rel - 3.0f * rel;
        float sc = dot * scale + a0 + a1 * rel + a2 * t2 + a3 * t3 + sk;
        prow[k] = sc;
        if (sc > mx) mx = sc;
    }
    float se = 0.0f;
    for (uint k = 0u; k < k_lim; ++k) {
        float e = exp(prow[k] - mx);
        prow[k] = e;
        se += e;
    }
    float inv_se = 1.0f / max(se, 1e-12f);
    for (uint k = 0u; k < k_lim; ++k) prow[k] *= inv_se;
    for (uint k = k_lim; k < T; ++k) prow[k] = 0.0f;

    device float* op = Out + (b * T + q) * D + h * Dh;
    for (uint d = 0u; d < Dh; ++d) {
        float acc = 0.0f;
        for (uint k = 0u; k < k_lim; ++k) {
            acc += prow[k] * V[(b * T + k) * D + h * Dh + d];
        }
        op[d] = acc;
    }
}

kernel void plasma_goat_attn_bwd_dq(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* Out [[buffer(3)]],
    device const float* P [[buffer(4)]],
    device const float* dOut [[buffer(5)]],
    device float*       dQ [[buffer(6)]],
    device float*       dS [[buffer(7)]],
    constant uint4&     cfg [[buffer(8)]],
    constant uint&      rcd_tail [[buffer(9)]],
    uint3               gid [[thread_position_in_grid]]
) {
    uint q = gid.x, h = gid.y, b = gid.z;
    uint B = cfg.x, T = cfg.y, H = cfg.z, Dh = cfg.w;
    if (b >= B || h >= H || q >= T) return;
    uint D = H * Dh;
    uint k_lim = (rcd_tail > 0u && q >= T - rcd_tail) ? T : (q + 1u);
    float scale = rsqrt(float(Dh));
    device const float* op = Out + (b * T + q) * D + h * Dh;
    device const float* dop = dOut + (b * T + q) * D + h * Dh;
    device const float* prow = P + ((b * H + h) * T + q) * T;
    device float* dsrow = dS + ((b * H + h) * T + q) * T;

    float Dq = 0.0f;
    for (uint d = 0u; d < Dh; ++d) Dq += dop[d] * op[d];

    for (uint k = 0u; k < k_lim; ++k) {
        device const float* vp = V + (b * T + k) * D + h * Dh;
        float dv = 0.0f;
        for (uint d = 0u; d < Dh; ++d) dv += dop[d] * vp[d];
        dsrow[k] = prow[k] * (dv - Dq);
    }
    for (uint k = k_lim; k < T; ++k) dsrow[k] = 0.0f;

    device float* dqp = dQ + (b * T + q) * D + h * Dh;
    for (uint d = 0u; d < Dh; ++d) {
        float acc = 0.0f;
        for (uint k = 0u; k < k_lim; ++k) {
            acc += dsrow[k] * K[(b * T + k) * D + h * Dh + d];
        }
        dqp[d] = acc * scale;
    }
}

kernel void plasma_goat_attn_bwd_dkv(
    device const float* Q [[buffer(0)]],
    device const float* P [[buffer(1)]],
    device const float* dOut [[buffer(2)]],
    device const float* dS [[buffer(3)]],
    device float*       dK [[buffer(4)]],
    device float*       dV [[buffer(5)]],
    constant uint4&     cfg [[buffer(6)]],
    constant uint&      rcd_tail [[buffer(7)]],
    uint3               gid [[thread_position_in_grid]] // (k, h, b)
) {
    uint k = gid.x, h = gid.y, b = gid.z;
    uint B = cfg.x, T = cfg.y, H = cfg.z, Dh = cfg.w;
    if (b >= B || h >= H || k >= T) return;
    uint D = H * Dh;
    float scale = rsqrt(float(Dh));
    // Exact causal lower-triangle skip: queries q < k only attend to k when both are in rcd_tail!
    uint q_start = (rcd_tail > 0u && k >= T - rcd_tail) ? (T - rcd_tail) : k;
    device float* dkp = dK + (b * T + k) * D + h * Dh;
    device float* dvp = dV + (b * T + k) * D + h * Dh;
    for (uint d = 0u; d < Dh; ++d) {
        float ak = 0.0f, av = 0.0f;
        for (uint q = q_start; q < T; ++q) {
            uint idx = ((b * H + h) * T + q) * T + k;
            ak += dS[idx] * Q[(b * T + q) * D + h * Dh + d];
            av += P[idx] * dOut[(b * T + q) * D + h * Dh + d];
        }
        dkp[d] = ak * scale;
        dvp[d] = av;
    }
}

kernel void plasma_goat_attn_bwd_alpha(
    device const float* dS [[buffer(0)]],
    device float*       dAlpha [[buffer(1)]],
    device float*       dSink [[buffer(2)]],
    constant uint4&     cfg [[buffer(3)]],
    uint                h [[threadgroup_position_in_grid]],
    uint                tid [[thread_index_in_threadgroup]],
    uint                sg_id [[simdgroup_index_in_threadgroup]],
    uint                lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_buf[4][4];
    uint B = cfg.x, T = cfg.y, H = cfg.z;
    if (h >= H) return;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    uint total_bq = B * T;
    for (uint bq = tid; bq < total_bq; bq += 128u) {
        uint b = bq / T;
        uint q = bq - b * T;
        device const float* row = dS + ((b * H + h) * T + q) * T;
        for (uint k = 0u; k < T; ++k) {
            float ds = row[k];
            if (ds == 0.0f) continue;
            float dist = float(int(k) - int(q));
            float rel = dist / (fabs(dist) + 32.0f);
            float t2 = 2.0f * rel * rel - 1.0f;
            float t3 = 4.0f * rel * rel * rel - 3.0f * rel;
            g0 += ds;
            g1 += ds * rel;
            g2 += ds * t2;
            g3 += ds * t3;
        }
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1); g2 = simd_sum(g2); g3 = simd_sum(g3);
    if (lane == 0u) {
        s_buf[sg_id][0] = g0; s_buf[sg_id][1] = g1;
        s_buf[sg_id][2] = g2; s_buf[sg_id][3] = g3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t0 = s_buf[0][0] + s_buf[1][0] + s_buf[2][0] + s_buf[3][0];
        float t1 = s_buf[0][1] + s_buf[1][1] + s_buf[2][1] + s_buf[3][1];
        float t2 = s_buf[0][2] + s_buf[1][2] + s_buf[2][2] + s_buf[3][2];
        float t3 = s_buf[0][3] + s_buf[1][3] + s_buf[2][3] + s_buf[3][3];
        dAlpha[h * 4u + 0u] += t0;
        dAlpha[h * 4u + 1u] += t1;
        dAlpha[h * 4u + 2u] += t2;
        dAlpha[h * 4u + 3u] += t3;
        dSink[h] += t0;
    }
}

// 4. Fused SwiGLU Forward & Backward + Residual Add + Kuramoto Radial Gate.
kernel void plasma_swiglu_fwd(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device float*       y [[buffer(2)]],
    constant uint&      N [[buffer(3)]],
    uint                i [[thread_position_in_grid]]
) {
    if (i >= N) return;
    float gv = g[i];
    float s = 1.0f / (1.0f + exp(-gv));
    y[i] = (gv * s) * u[i];
}

kernel void plasma_swiglu_bwd(
    device const float* g [[buffer(0)]],
    device const float* u [[buffer(1)]],
    device const float* dy [[buffer(2)]],
    device float*       dg [[buffer(3)]],
    device float*       du [[buffer(4)]],
    constant uint&      N [[buffer(5)]],
    uint                i [[thread_position_in_grid]]
) {
    if (i >= N) return;
    float gv = g[i], uv = u[i], dyv = dy[i];
    float s = 1.0f / (1.0f + exp(-gv));
    float silu = gv * s;
    du[i] = dyv * silu;
    dg[i] = dyv * uv * s * (1.0f + gv * (1.0f - s));
}

kernel void plasma_add_inplace(
    device float*       dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint&      N [[buffer(2)]],
    uint                i [[thread_position_in_grid]]
) {
    if (i < N) dst[i] += src[i];
}

// 5. Fused Online-Softmax Teacher-Student KL + MSE Loss & Exact Gradient.
kernel void plasma_kl_mse_grad(
    device const float* Ls [[buffer(0)]],     // [N, V] student logits
    device const float* Lt [[buffer(1)]],     // [N, V] teacher logits
    device const float* bias [[buffer(2)]],   // [V] lm_b
    device const float* Ys [[buffer(3)]],     // [N, D]
    device const float* Yt [[buffer(4)]],     // [N, D]
    device float*       dLs [[buffer(5)]],    // [N, V]
    device float*       dYs [[buffer(6)]],    // [N, D]
    device float*       metrics [[buffer(7)]],// [N * 4]: kl, mse, top1, cos
    constant uint4&     cfg [[buffer(8)]],    // (N, V, D, flags)
    constant float2&    wts [[buffer(9)]],    // (w_kl, w_mse)
    uint                row [[threadgroup_position_in_grid]],
    uint                lane [[thread_index_in_simdgroup]]
) {
    uint N = cfg.x, V = cfg.y, D = cfg.z;
    if (row >= N) return;
    float ms = -1e30f, mt = -1e30f;
    uint best_s = 0u, best_t = 0u;
    for (uint v = lane; v < V; v += 32u) {
        float b = bias[v];
        float vs = Ls[row * V + v] + b;
        float vt = Lt[row * V + v] + b;
        if (vs > ms) { ms = vs; best_s = v; }
        if (vt > mt) { mt = vt; best_t = v; }
    }
    float gms = simd_max(ms), gmt = simd_max(mt);
    uint win_s = simd_min((ms == gms) ? best_s : 0xFFFFFFFFu);
    uint win_t = simd_min((mt == gmt) ? best_t : 0xFFFFFFFFu);

    float ss = 0.0f, st = 0.0f;
    for (uint v = lane; v < V; v += 32u) {
        float b = bias[v];
        ss += exp(Ls[row * V + v] + b - gms);
        st += exp(Lt[row * V + v] + b - gmt);
    }
    float gss = simd_sum(ss), gst = simd_sum(st);
    float lzs = gms + log(max(gss, 1e-20f));
    float lzt = gmt + log(max(gst, 1e-20f));

    float kl = 0.0f;
    float inv_n = 1.0f / float(N);
    for (uint v = lane; v < V; v += 32u) {
        float b = bias[v];
        float vs = Ls[row * V + v] + b;
        float vt = Lt[row * V + v] + b;
        float ps = exp(vs - lzs);
        float pt = exp(vt - lzt);
        kl += pt * ((vt - lzt) - (vs - lzs));
        dLs[row * V + v] = wts.x * inv_n * (ps - pt);
    }
    float gkl = simd_sum(kl);

    float mse = 0.0f, dot = 0.0f, ns = 0.0f, nt = 0.0f;
    float gscale = 2.0f * wts.y / float(N * D);
    for (uint d = lane; d < D; d += 32u) {
        float ys = Ys[row * D + d], yt = Yt[row * D + d];
        float diff = ys - yt;
        mse += diff * diff;
        dot += ys * yt;
        ns += ys * ys;
        nt += yt * yt;
        dYs[row * D + d] = gscale * diff;
    }
    float gmse = simd_sum(mse) / float(D);
    float gcos = simd_sum(dot) * rsqrt(max(simd_sum(ns) * simd_sum(nt), 1e-12f));
    if (lane == 0u) {
        metrics[row * 4u + 0u] = gkl;
        metrics[row * 4u + 1u] = gmse;
        metrics[row * 4u + 2u] = (win_s == win_t) ? 1.0f : 0.0f;
        metrics[row * 4u + 3u] = gcos;
    }
}

// 6. Fused Zero-Allocation AdamW Optimizer Step + Direct On-GPU Symmetric i4 Weight Packer.
kernel void plasma_adamw_step(
    device float*       param [[buffer(0)]],
    device float*       grad [[buffer(1)]],
    device float*       m [[buffer(2)]],
    device float*       v [[buffer(3)]],
    constant float4&    hp [[buffer(4)]], // (lr, wd, bc1_inv, bc2_inv)
    constant uint&      N [[buffer(5)]],
    uint                i [[thread_position_in_grid]]
) {
    if (i >= N) return;
    float g = grad[i];
    if (!isfinite(g)) g = 0.0f;
    float mi = 0.9f * m[i] + 0.1f * g;
    float vi = 0.999f * v[i] + 0.001f * g * g;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi * hp.z;
    float vhat = vi * hp.w;
    float p = param[i];
    p -= hp.x * (hp.y * p + mhat * rsqrt(vhat + 1e-8f));
    param[i] = p;
    grad[i] = 0.0f;
}

kernel void plasma_pack_i4_weights(
    device const float* W [[buffer(0)]],        // [M, K] (K multiple of 128)
    device uchar*       W_i4 [[buffer(1)]],     // [M, K/2]
    device float*       W_scales [[buffer(2)]], // [M, K/128]
    constant uint2&     mk [[buffer(3)]],       // (M, K)
    uint2               gid [[thread_position_in_grid]] // (blk, row)
) {
    uint blk = gid.x, row = gid.y;
    uint M = mk.x, K = mk.y, n_blk = K / 128u;
    if (row >= M || blk >= n_blk) return;
    device const float* src = W + row * K + blk * 128u;
    float amax = 0.0f;
    for (uint j = 0u; j < 128u; ++j) {
        float a = fabs(src[j]);
        if (a > amax) amax = a;
    }
    float sc = max(amax / 7.0f, 1e-8f);
    float inv_sc = 1.0f / sc;
    W_scales[row * n_blk + blk] = sc;
    device uchar* dst = W_i4 + row * (K / 2u) + blk * 64u;
    for (uint j = 0u; j < 64u; ++j) {
        int q0 = int(rint(src[2u * j + 0u] * inv_sc));
        int q1 = int(rint(src[2u * j + 1u] * inv_sc));
        if (q0 > 7) q0 = 7;
        if (q0 < -7) q0 = -7;
        if (q1 > 7) q1 = 7;
        if (q1 < -7) q1 = -7;
        dst[j] = uchar((q0 + 8) | ((q1 + 8) << 4));
    }
}

// 7. End-to-End Coding Token Embedding Forward & Hardware atomic_float Backward.
kernel void plasma_embed_fwd(
    device const float*  E [[buffer(0)]],      // [V, D]
    device const ushort* tok_in [[buffer(1)]], // [NT]
    device float*        X [[buffer(2)]],      // [NT, D]
    constant uint2&      nd [[buffer(3)]],     // (NT, D)
    uint2                gid [[thread_position_in_grid]] // (d, n)
) {
    uint d = gid.x, n = gid.y;
    uint NT = nd.x, D = nd.y;
    if (n >= NT || d >= D) return;
    uint tid = uint(tok_in[n]);
    X[n * D + d] = E[tid * D + d];
}

kernel void plasma_embed_bwd(
    device const float*  dX [[buffer(0)]],     // [NT, D]
    device const ushort* tok_in [[buffer(1)]], // [NT]
    device atomic_float* dE [[buffer(2)]],     // [V, D]
    constant uint2&      nd [[buffer(3)]],     // (NT, D)
    uint2                gid [[thread_position_in_grid]] // (d, n)
) {
    uint d = gid.x, n = gid.y;
    uint NT = nd.x, D = nd.y;
    if (n >= NT || d >= D) return;
    uint tid = uint(tok_in[n]);
    atomic_fetch_add_explicit(&dE[tid * D + d], dX[n * D + d], memory_order_relaxed);
}

// 8. Fused Online-Softmax Cross-Entropy Loss + Exact Gradient + Live Top-1 / Top-5 Accuracy.
// Ignores target == 0xFFFFu cleanly so masked/pad tokens emit 0 gradient.
kernel void plasma_ce_loss_grad(
    device const float*  Logits [[buffer(0)]],  // [NT, V]
    device const ushort* tgt [[buffer(1)]],     // [NT]
    device float*        dLogits [[buffer(2)]], // [NT, V]
    device float*        metrics [[buffer(3)]], // [NT * 4]: ce, top1, top5, valid
    constant uint4&      cfg [[buffer(4)]],     // (NT, V, n_valid, flags)
    uint                 row [[threadgroup_position_in_grid]],
    uint                 lane [[thread_index_in_simdgroup]]
) {
    uint NT = cfg.x, V = cfg.y, n_valid = max(cfg.z, 1u);
    if (row >= NT) return;
    uint y = uint(tgt[row]);
    if (y >= V) {
        for (uint v = lane; v < V; v += 32u) dLogits[row * V + v] = 0.0f;
        if (lane == 0u) {
            metrics[row * 4u + 0u] = 0.0f;
            metrics[row * 4u + 1u] = 0.0f;
            metrics[row * 4u + 2u] = 0.0f;
            metrics[row * 4u + 3u] = 0.0f;
        }
        return;
    }
    device const float* lrow = Logits + row * V;
    float mx = -1e30f;
    for (uint v = lane; v < V; v += 32u) {
        float lv = lrow[v];
        if (lv > mx) mx = lv;
    }
    float gmx = simd_max(mx);
    float yt = lrow[y];
    float se = 0.0f;
    uint greater_cnt = 0u;
    for (uint v = lane; v < V; v += 32u) {
        float lv = lrow[v];
        se += exp(lv - gmx);
        if (lv > yt || (lv == yt && v < y)) greater_cnt++;
    }
    float gse = simd_sum(se);
    uint rank = simd_sum(greater_cnt);
    float lz = gmx + log(max(gse, 1e-20f));
    float inv_n = 1.0f / float(n_valid);
    for (uint v = lane; v < V; v += 32u) {
        float p = exp(lrow[v] - lz);
        dLogits[row * V + v] = (p - ((v == y) ? 1.0f : 0.0f)) * inv_n;
    }
    if (lane == 0u) {
        metrics[row * 4u + 0u] = lz - yt;
        metrics[row * 4u + 1u] = (rank == 0u) ? 1.0f : 0.0f;
        metrics[row * 4u + 2u] = (rank < 5u) ? 1.0f : 0.0f;
        metrics[row * 4u + 3u] = 1.0f;
    }
}

// 9. Exact Global Gradient L2 Norm Accumulation & Scaling (Zero NaNs, Zero Host Stalls).
kernel void plasma_grad_sqnorm(
    device const float*  grad [[buffer(0)]],
    device atomic_float* sq_out [[buffer(1)]],
    constant uint&       N [[buffer(2)]],
    uint                 gid [[thread_position_in_grid]],
    uint                 lane [[thread_index_in_simdgroup]]
) {
    float v = (gid < N) ? grad[gid] : 0.0f;
    float s = simd_sum(isfinite(v) ? (v * v) : 0.0f);
    if (lane == 0u && s > 0.0f) {
        atomic_fetch_add_explicit(sq_out, s, memory_order_relaxed);
    }
}

kernel void plasma_adamw_clipped(
    device float*       param [[buffer(0)]],
    device float*       grad [[buffer(1)]],
    device float*       m [[buffer(2)]],
    device float*       v [[buffer(3)]],
    device const float* sq_norm [[buffer(4)]],
    constant float4&    hp [[buffer(5)]], // (lr, wd, bc1_inv, bc2_inv)
    constant uint&      N [[buffer(6)]],
    uint                i [[thread_position_in_grid]]
) {
    if (i >= N) return;
    float gnorm = sqrt(max(sq_norm[0], 1e-12f));
    float gscale = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;
    float g = grad[i];
    g = isfinite(g) ? (g * gscale) : 0.0f;
    float mi = 0.9f * m[i] + 0.1f * g;
    float vi = 0.999f * v[i] + 0.001f * g * g;
    m[i] = mi;
    v[i] = vi;
    float p = param[i];
    p -= hp.x * (hp.y * p + (mi * hp.z) * rsqrt(vi * hp.w + 1e-8f));
    param[i] = p;
    grad[i] = 0.0f;
}
"#;
