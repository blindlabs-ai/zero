# Changelog

Added release notes covering Cargo-free native builds, zero-transpose `Q * DB^T` tiling, Agda table extraction, x86-64 AVX2/AVX-512 codegen, Lean 4 and Z3 checks, and Zen 2 benchmark numbers for `zero`.

## [0.4.29] - Pipelined `.rmeta` Native Builds, Isolated-Stub MIR & Faster Clean Compilation

- **Pipelined Ready-Queue Kahn DAG Scheduler (`src/cli/native_build/compile_waves.rs`, `compile_tests.rs`, `compile.rs`):** Replaced lockstep wave barriers with a `Mutex`/`Condvar` ready-queue scheduler streaming `rustc --emit=metadata,link --error-format=json --json=artifacts` so downstream library builds and binary MIR passes overlap upstream LLVM codegen immediately on `.rmeta` emission.
- **Zero Child Forks, `-C embed-bitcode=no` & Global `rustc -vV` Cache (`src/cli/fp_contract.rs`, `src/cli/native_build/`):** Added a safe `#![forbid(unsafe_code)]` scoped `AtomicU8` `FpContractGuard` so `zero build` runs wrapping in-process without forking child `zero-cli` processes, enabled `-C embed-bitcode=no` when LTO is disabled, respected `[profile.release] codegen-units`, and cached `rustc -vV` globally by toolchain binary signature.
- **Isolated-Stub MIR, `alive_slice` Receipt Cache & Filtered MIR Lowering (`src/cli/cargo_wrap/stub_mir.rs`, `tv_cache.rs`, `src/fe/mir_bridge/mod.rs`):** Added zero-dependency isolated-stub MIR extraction (`stub_mir.rs`) with automatic fallback to full-crate MIR, cached verified `alive_slice` UNSAT receipts in `tv_cache.rs` (bypassed when `ZERO_TV_CACHE=0`), and skipped lowering `main`, closures, and derive trait impls during crate MIR ingestion.
- **Measured Clean Compile Speedups (3-Round Medians, Clean Target Dir):** Qdrant Batched clean `zero build` dropped to `504.4 ms` (`1.12x` faster than `cargo --release` at `566.9 ms` while running `3.62x` faster than Qdrant `unsafe` AVX2+FMA), `Qdrant 1x1` dropped to `565.1 ms` (`-22.5%`), `ureq-proto-0.7.2` dropped from `5,939.5 ms` to `3,716.9 ms` (`-37.4%`), and `qrcodegen-1.8.0` dropped to `1,009.6 ms` (`90.0x` runtime).

## [0.4.28] - Zero Wrapper Trampolines, Full-Stack Flamegraphs & Top-10 Rust Scaling

### Direct `#[cold] extern "C"` Dispatch & Full-Stack Flamegraphs
- **Removed `__zw_cold` Wrapper Trampolines (`src/cli/cargo_wrap/bridge_emit.rs`):** Moved `#[cold]` directly onto `extern "C"` declarations in the bridge crate and inline emitters, removing `100%` of `__zw_cold` jump stubs while keeping `0` short-path register spills (`v0422_w12a` + `v0423_w13a`).
- **Renamed Compiled Kernel Symbols (`src/cli/cargo_wrap/wrap_compile.rs`):** Renamed emitted ELF64 symbols from `__zero_wrap_*` to `__zero_kernel_*` and refreshed full-stack `997 Hz` SVG flamegraphs (including `assets/flamegraphs/qdrant_zero_nt.svg` at `75` samples vs `208` samples for Qdrant `unsafe` AVX2+FMA and `1,122` for safe `rustc`).
- **Updated Zen 2 Core 11 Medians (`0` Flags, `0` `unsafe`):** Qdrant batched search reached `47.84 ms` online (`3.6235x`) and `49.40 ms` one-shot cold (`3.5097x` vs `173.36 ms` Qdrant `unsafe` AVX2+FMA), Qdrant `1x1` reached `158.43 ms` (`1.0942x`), `qrcodegen-1.8.0` reached `72.09 ms` (`90.0x`), and `ureq-proto-0.7.2` reached `61.89 ms` (`4.82x`).

### Top-10 GitHub Rust Scaling & 8th `--safe` Cubical Agda Module
- **Full System V AMD64 `HostBarrier` ABI (`src/asm/x86_64/host_call.rs`):** Added `XMM` float arguments (`0..8`), `Vec` return values (`xmm0`), and stack-passed GPR arguments (`6..12`, `16`-byte aligned), cutting `HostBarrier` rejections across six top Rust repositories (`ripgrep`, `alacritty`, `tauri`, `meilisearch`, `typst`, `uv`) from `82` to `0` (`+0` TCB LOC).
- **Parallel-Move Dead-Slot Pruning & Sibling-Clique Coloring (`src/asm/isle/lower/`, `src/opt/chordal_ra/`):** Skipped unused `Gamma`/`Theta` region arguments during parallel moves and added interference edges among active sibling `Project` outputs, cutting duplicate-destination parallel-move errors across those six repositories from `31` to `4`.
- **Exact Unsigned `u64 -> f32/f64` & Float-Cast Safety (`src/asm/x86_64/fp_ext.rs`, `src/fe/mir_bridge/`, `src/asm/isle/lower/zerod_coalesce.rs`):** Added bit-exact IEEE-754 unsigned `u64` to `f32`/`f64` conversion using sticky-bit half-shifting, fixed `zerod_coalesce` float-cast recoloring, added a fail-closed GPR float-cast guard in `scalar.rs`, and tightened `multi_phase_probe.rs` so early-exit `BytePredScan` loops (`qrcodegen::is_alphanumeric`) verify `UNSAT` via `verify_function_bisim`.
- **8th `--safe` Agda Module (`agda/ZeroSysvAbiSubspace.agda`):** Added `ZeroSysvAbiSubspace.agda` (`--cubical --safe --guardedness`, zero postulates) and `tests/v0428_zero_trampoline_top10_abi_laws.rs`, SHA-256 pinned in `zero check-tcb --full-chain` (`8/8` Agda locks, `8/8` Lean locks) and `zero agda-sync --check`.

## [0.4.27] - Row-Major `Q * DB^T` Batched SGEMM & Multi-Target Agda Checks

### Row-Major `Q * DB^T` (`NT`) Batched SGEMM (`+0` TCB LOC)
- **Row-Major `NT` Pattern Matching (`src/asm/isle/sgemm_detect/`):** Split `sgemm_detect.rs` into three files (`mod.rs`, `matchers.rs`, `ir_build.rs`) and added row-major B indexing (`j * K + k`) matching alongside `NN` (`k * N + j`), including `rustc` MIR hoisted stride expressions.
- **On-the-Fly Row Packing in SGEMM Loops (`src/asm/isle/sgemm_avx2/`, `src/asm/isle/sgemm_common/`):** Added row-major B loading (`vmovss` `k8`/`k1` packing and unit-stride residual tails) to the `4x24` AVX2, `6x16` AVX2, and `8x32` AVX-512 EVEX SGEMM loops with zero new TCB opcodes (`src/tcb/` unchanged at `9,927` LOC) and `0`-ULP exact output matching against transposed `NN`.
- **One-Shot Cold Qdrant Speedup (`3.46x` Cold / `3.57x` Online, `0` Flags, `0` `unsafe`):** Removed the `33.5 ms` matrix-transpose copy and `24 MiB` extra buffer on Qdrant `v1.20.3` batched search (`4,096 x 1,536`), running in `48.23 ms` online (`3.5748x` vs `172.43 ms` Qdrant `unsafe` AVX2+FMA) and `49.79 ms` one-shot cold (`3.4631x` including `1.58 ms` doc norms, `40,260 KiB` Peak RSS) with exact checksums (`03b4a76e37b0bd93` / `1e04bd4104fb64ba`).

### Multi-Target Cubical Agda Specs & Verification
- **7th `--safe` Agda Module (`agda/ZeroHardwareSubspace.agda`):** Added `ZeroHardwareSubspace.agda` (`--cubical --safe --guardedness`, zero postulates) checking `NN`/`NT` layout matching and register counts for `11` Zen/Xeon x86-64 CPUs, `AArch64` NEON, and `WASM32` SIMD128, SHA-256 pinned in `zero check-tcb --full-chain` (`7/7` Agda locks, `8/8` Lean locks) and `zero agda-sync --check`.
- **Multi-Target Test Suite (`tests/v0427_hardware_subspace_nt_laws.rs`):** Added Zen 2 live `ET_EXEC` `0`-ULP tests matching row-major `NT` against transposed `NN` across Goto, tail, `6x16`, and `rustc` MIR inputs, plus zero-spill TCB checks across `11` x86-64 CPUs (`VEX` + `512`-bit `EVEX`), `AArch64` (`EM_AARCH64`), and `WASM32`.

## [0.4.26] - Cargo-Free Peak-Perf Default, Cubical Agda Extraction & Sub-Second Z3 TV

### Cargo-Free Native Build Driver & Zero-Flag Peak Performance
- **Cargo-Free Native Builds (`src/cli/native_build/`):** Added `zero build`, `zero run`, `zero test`, and bare `zero` to compile Rust workspaces directly with `rustc` without needing Cargo, while keeping `zero cargo` available for existing Cargo projects.
- **Peak-Performance Defaults with Explicit Opt-Outs:** Defaulted native builds to `-C opt-level=3 -C codegen-units=1 -C target-cpu=native -C overflow-checks=off` and Higham-bounded `FpContractMode::TreeFmaBound` (`ceil(d/32)+5`, `FP_CONTRACT` receipt on `stderr`), with `--dev`/`--debug`, `--portable` (`ZERO_TARGET_CPU=portable`), and `--fp-contract=strict` opt-outs while keeping `zero verify`/`compile`/`cargo` fail-closed strict IEEE-754.
- **Floating-Point Vectorization (`f64`, `f32`, `bf16`, `f16`):** Added 256-bit AVX2+FMA `f64` loops (`10.24x` over scalar on `d=2048` dot product), `bf16` and `F16C` (`vcvtph2ps`) half-precision support tested across all `65,536` 16-bit encodings, and stock `rustc` fallback for unsupported float widths.

### Cubical Agda Extraction & Automated Proof/Fuzzer Sync
- **6 `--safe` Cubical Agda Modules (`agda/`):** Added `ZeroTcbBasis.agda`, `ZeroProofFuzzer.agda`, `ZeroHarleySealCSA.agda`, `ZeroLoopTileUnivalence.agda`, `ZeroFloatTransport.agda`, and `ZeroCompileQuotient.agda` (`--cubical --safe --guardedness`, zero postulates).
- **Live Basis Extraction & `zero agda-sync [--check]` (`src/cli/agda_sync.rs`):** Extracted the live TCB VEX table (`src/tcb/check_lowering/vex_basis_gen.rs`), `1,128 B` ISLE rule basis (`src/asm/isle/basis_gen.rs`), and a `130`-vector adversarial VEX fuzzer (`31` accepted + `99` rejected mutations in `src/cli/agda_fuzzer_gen.rs`, running in `< 10 us`) straight from Agda, pinned by SHA-256 inside `zero check-tcb --full-chain` (`9,927` LOC across `23` files in `src/tcb/`, `8/8` Lean locks + `6/6` Agda locks).

### Harley-Seal `8x32` CSA & Sub-Second Compositional Z3 Binary Verification
- **Stateless `HarleySeal8x32` (`256 B`) `3:2` CSA Bit-Compressor (`src/asm/isle/monoid_avx2/ops/xor_popcnt.rs`):** Halved `vpshufb`/`vpsrlw` and `vpsadbw`/`vpaddq` pressure per byte in `xor_popcnt_{u8,u64}` with `11` YMM registers and zero loop-carried CSA state.
- **Faster Per-Phase and Bit-Slice Z3 Checks (`src/tv/witness_bisim/multi_phase*.rs`):** Split monolithic loop queries into smaller per-phase and bit-slice Z3 checks, cutting true cold (`ZERO_TV_CACHE=0`) compile time on Qdrant from `39,834.1 ms` (`v0.4.23`) to `2,841.5-2,867.1 ms` (`13.9x` faster; `7/7` Qdrant kernels `< 1,000 ms` Z3 time; `656-727 ms` warm cache).
- **Cargo-Free Qdrant Benchmarks (Core 11):** Timed `zero build` (`0` flags, no `cargo` in `$PATH`) on `Qdrant v1.20.3` at `156.38 ms` for Safe (`1.0868x` vs `169.96 ms` `unsafe` AVX2+FMA) and `47.47 ms` online for Tiled (`3.5800x` vs `unsafe` AVX2+FMA, `80.97 ms` with prep) with `0`-ULP integer and byte parity.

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
