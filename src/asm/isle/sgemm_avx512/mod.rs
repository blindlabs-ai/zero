//! Cache-tiled `B`-packed `MR=8 x NR=32` (`k_unroll=8`) AVX-512 EVEX SGEMM lowering.
//!
//! Lowers triple-nested `ElemTy::F32` `Op::Theta` (`i, j, k`) kernels onto
//! `SelectedClass::VecF32x16` using `zmm0..zmm7` + `zmm16..zmm23` accumulators,
//! `zmm24..zmm25` `B_pack` loads from the aligned stack scratch panel,
//! `zmm26..zmm27` `A` broadcasts via `vbroadcastss`, `MR=8/4/2/1` `M`-tails,
//! `NR=16/8/1` `N`-tails, and `KC` parameterized by `TargetCpu`.

pub(super) mod consts;
pub(super) mod ops;

pub(in crate::asm::isle) use ops::driver::try_select_sgemm_avx512;
