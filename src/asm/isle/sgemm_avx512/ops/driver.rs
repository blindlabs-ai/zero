//! Entry validation and cache-tiled `8x32` driver for AVX-512 EVEX SGEMM.

use crate::asm::target::TargetCpu;
use crate::ir::{Function, RegMap, SafetyWitness};

use super::super::super::patterns::LoweredFunction;
use super::super::super::sgemm_common::{
    ARCH_AVX512_8X32, lower_sgemm_2col_panel, validate_sgemm_entry,
};
use super::super::consts::frame_bytes;

/// Attempts to lower a triple-nested `ElemTy::F32` SGEMM kernel to 512-bit EVEX AVX-512.
pub(in crate::asm::isle) fn try_select_sgemm_avx512(
    func: &Function,
    safety: Option<&SafetyWitness>,
    map: &RegMap,
    target_cpu: TargetCpu,
) -> Option<LoweredFunction> {
    if !target_cpu.spec().evex_512 {
        return None;
    }
    let spec = validate_sgemm_entry(func, safety, map)?;
    let kc = target_cpu.spec().sgemm_kc;
    lower_sgemm_2col_panel(
        func,
        map,
        target_cpu.arch_profile(),
        &spec,
        ARCH_AVX512_8X32,
        kc,
        frame_bytes(kc),
        8,
    )
}
