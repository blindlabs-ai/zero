//! Verified 512-bit `0x62` EVEX encoder, compressed `disp8*N` scaling,
//! decoder, and `ELF64` object emitter for AVX-512 `zmm0..zmm31` kernels.

mod emit;
mod encode;

pub use emit::compile_evex_object;
pub(crate) use encode::encode_evex_rr_w;
pub use encode::{
    EvexDecoded, EvexMem, decode_evex_insn, encode_evex_mem_compressed, encode_evex_mem_exact_disp,
    encode_evex_vbroadcastss_mem, encode_evex_vfmadd231ps, encode_evex_vmovss_load,
    encode_evex_vmovss_store, encode_evex_vmovups_load, encode_evex_vmovups_rr,
    encode_evex_vmovups_store, encode_evex_vxorps, encode_vzeroupper, evex_tuple_scale,
};
