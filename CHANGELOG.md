# Changelog

Added release notes covering x86-64 AVX2/AVX-512 codegen updates, Lean 4 and Z3 checks, and Zen 2 benchmark numbers for `zero`.

## [0.4.23] - Public Release

### Cargo Wrapper & x86-64 Codegen
- **Drop-In `zero cargo` (`RUSTC_WRAPPER`, no `build.rs`):** Added automatic Cargo wrapping for `bin`, `lib`, `rlib`, `cdylib`, and `dylib` crates, compiling hot `rustc` MIR loops into static `ELF64` archives (`ET_REL`) checked by `src/tcb/` and Z3 and linked with `5`-byte direct `rel32` calls (zero GOT overhead, Full RELRO `BIND_NOW`).
- **2-Byte `0xC5` VEX & Low-Register Scheduling (`src/asm/`):** Added a 2-byte `0xC5` VEX fast path in `X86Builder::emit_vex_alu_mem_op` using low scratch registers (`ymm1..ymm5`) and batched `4 Load -> 4 FSub [mem] -> 4 Fma` scheduling, shrinking `euclid_similarity_f32` and `dot_similarity_f32` hot loops to `149 B`.
- **AVX2+FMA & AVX-512 Loop Codegen (`src/asm/`):** Shipped zero-taken-branch AVX2 loop layouts, `8x` `disp8` FMA unrolling, `Direct4x32` byte and bit loops, fused `vpxor [mem]`, 16B XMM short-slice paths with no `vzeroupper`, shrink-wrapped `__zw_slow` tails (`PostEpilogueKind`), 6-instruction XMM tree horizontal `f32` sums, 3-way packed `vpmaddwd` `cosine_bytes` (`d=32` cutoff), `4x24` AVX2+FMA3 SGEMM, and 512-bit `0x62` EVEX SGEMM.
- **Opt-In Tree-FMA Mode:** Added `--fp-contract=tree-fma-bound` (`max_ulp = 1.7438` vs exact `f64` on `d=1536` `f32` vector kernels) while keeping exact `0`-ULP IEEE-754 output as the default.

### Verification, Lean 4 Specs & Z3 Byte Checks
- **Pure Safe Rust Codebase:** Built the entire compiler with `#![forbid(unsafe_code)]`, keeping `src/tcb/` at `9,597` lines across `22` files, every source file under `40 KB`, and zero compiler warnings.
- **Lean `4.36.0` Specs (`lean/`):** Added `10` standalone Init-only Lean `4.36.0` files checked by `leanchecker --fresh` with zero `sorry`, `axiom`, `admit`, or `native_decide`, and pinned `8` core specs by SHA-256 inside `zero check-tcb --full-chain`.
- **Z3 `4.15.x` Emitted-Byte Checks (`src/tv/`):** Added an `x86-64` / `0xC5` / `0xC4` VEX / `0x62` EVEX binary decoder wired to Z3 `QF_BV` / `QF_ABV` / `QF_FP` that checks one SIMD loop step against `W` scalar steps (`tv_domain_laws` `49/49` passing, `5/5` live ELF checks, plus `dudect` Welch `|t| < 4.5` constant-time checks).

### Zen 2 Hardware Benchmarks
- **Whole-Project Benchmarks (5 Domains, 11 SVG Flamegraphs):** Timed `qrcodegen-1.8.0` at `88.667x`, `ureq-proto-0.7.2` at `4.738x` (`-288 B` stripped ELF), `Qdrant v1.20.3` at `4.056x` vs safe `rustc` (`1.026x` vs `unsafe` AVX2+FMA), `charset` + `encoding_rs` at `1.064x` (`-12.1%` p99), and `xml` + `binfarce` at `1.067x` (`-9.2%` p99).
- **Qdrant `v1.20.3` Kernel Benchmarks (`d=1536`, 0 source edits):** Beat hand-written `unsafe` AVX2+FMA on `9/9` kernels on both isolated Core 11 (`1.002x..1.841x`) and Core 0 (`1.006x..1.842x`), and `4.4x..40.4x` vs safe `rustc -O3` (`333/333` output checks passing).
- **Crates.io Sweep & SGEMM:** Passed `9/9` real crates from the top 5,000 on crates.io with `0`-ULP parity (`1.0628x..51.6977x` on `len >= 32`), and hit `126.57 GF/s` on `512x512` 2D SGEMM (`94.7%` of Zen 2 peak, `1.015x` OpenBLAS 1T, `0.00e0` max error).
