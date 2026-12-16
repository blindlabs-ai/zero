# `zero` (`v0.4.31`) - Cargo-Free Rust-to-AVX2 Compiler with Cubical Agda, Lean 4, and Z3 Checks

### Personal Preface
I am looking for friends ! 
My X: https://x.com/blindlabsai
My discord: ` wanshang_hao ` 
My email: ` founder@blindlabs.ai `

## Project

`zero` is a pure-Rust (`#![forbid(unsafe_code)]`) compiler that builds Rust workspaces directly with `rustc`, turns hot Rust loops into x86-64 AVX2+FMA3 and AVX-512 machine code, and checks every generated binary with Agda, Lean 4, and Z3 before linking.

Run `zero build`, `zero run`, `zero test`, bare `zero`, or `zero cargo build --release` in any Rust project with no Cargo binary required, no `build.rs` scripts, and no source edits. Default builds enable `-C opt-level=3 -C codegen-units=1 -C target-cpu=native -C overflow-checks=off`, bounded tree-FMA reductions, row-major batched SGEMM, sub-function AVX2 loop lifting, and direct `#[cold] extern "C"` dispatch with zero wrapper trampolines, with `--dev`, `--portable`, and `--fp-contract=strict` flags when you want debug, portable, or strict IEEE-754 output. Matching hot loops compile straight to `ELF64` object files (`src/asm/`), pass a 9,927-line checker (`src/tcb/`, 23 files) backed by 10 Lean `4.36.0` specs (`lean/`) and 13 `--safe` Agda `2.8.0` modules (`agda/`) with extracted VEX and `1,128 B` ISLE tables, and clear Z3 `4.15.x` byte checks (`src/tv/`) before linking. When a loop is outside our supported subset or fails a check, `zero` hands it back to stock `rustc` so the build still finishes cleanly.

---

## Quickstart

Requirements: Linux x86-64 with AVX2+FMA, `rustc` (`edition = "2024"`), Z3 `4.15.x` (`z3` in `$PATH` or `ZERO_TV_Z3`), and `binutils` (`objdump`). Optional: Lean `4.36.0` with `leanchecker` and Agda `2.8.0` if you want to re-run `lean/*.lean` or `agda/*.agda` locally.

```bash
# 1. Build zero-cli once (0 warnings, #![forbid(unsafe_code)])
cargo build --release --bin zero-cli

# 2. Cargo-free peak-performance build/run/test (0 flags, no cargo binary needed)
./target/release/zero-cli build
./target/release/zero-cli run
./target/release/zero-cli test

# 3. Explicit opt-outs (dev profile, portable CPU target, strict IEEE-754 order)
./target/release/zero-cli build --dev --portable --fp-contract=strict

# 4. Sync and verify all 13 Cubical Agda modules + 130-vector adversarial VEX fuzzer
./target/release/zero-cli agda-sync --check

# 5. Run full TCB checks: 8/8 Lean locks, 13/13 Agda locks, 5/5 ELF checks, dudect timing
taskset -c 11 ./target/release/zero-cli check-tcb --full-chain --format md

# 6. Legacy Cargo drop-in wrapper (0 source edits, strict 0-ULP default)
./target/release/zero-cli cargo build --release

# 7. Standalone ET_REL ELF64 compilation with live Z3 byte verification
./target/release/zero-cli compile path/to/kernel.rs --frontend fast --emit-elf out.o --tv
```

---

## Zen 2 Hardware Benchmarks (`v0.4.31`)

All benchmarks below ran on an **AMD Ryzen 9 3900X** (Zen 2, `AVX2 + FMA3 + BMI1/BMI2`, Linux `x86_64`) pinned to isolated Core `11` (`taskset -c 11`), with direct `#[cold] extern "C"` tail calls (`0` `__zw_cold` wrapper trampolines, `5`-byte direct `rel32`, Full RELRO `BIND_NOW`) and zero hot-loop register spills.

### 0. Top-10 Rust App Benchmarks & Cargo-Free Workspace Builds (`v0.4.31`)

![zero v0.4.31: Unmodified Top-10 Rust Speedups and Cargo-Free Monorepo Builds](assets/charts/top10_e2e_and_cargofree_v0431.svg)

- **Zed `streaming_diff`:** We ran `zero` on unmodified Zed `streaming_diff` and cut wall time by `4.39x` to `5.14x` across all 4 Criterion benchmarks on Core 11 (`9.52` down to `1.85 ms`, `47.15` down to `9.80 ms`, `106.98` down to `24.05 ms`, and `100.09` down to `22.81 ms`), shrank `.text` by `194 KiB`, and passed `ITERATIONS=500` randomized diff tests ([stock SVG](assets/flamegraphs/zed_sdiff_rustc.svg) vs [`zero` SVG](assets/flamegraphs/zed_sdiff_zero.svg)).
- **Meilisearch `arroy v0.9.0`:** We ran `zero` on unmodified Meilisearch `arroy` LMDB ANN builds and cut `384d` index build time from `1,203.3` down to `652.1 ms` (`1.845x`, exact Recall@10 `0.4125`) and `1536d` index build time from `2,129.7` down to `1,381.9 ms` (`1.541x`, exact Recall@10 `0.9900`) ([stock SVG](assets/flamegraphs/meilisearch_arroy_rustc.svg) vs [`zero` SVG](assets/flamegraphs/meilisearch_arroy_zero.svg)).
- **Syscall and C++ Benchmarks:** On `ripgrep 16.0.0` (`75.5%` Linux VFS syscalls) and `freya` with `freya-skia-safe` (`~80%` C++ `libskia.a`, `91/91` tests passing), `zero` matched stock `rustc -O3` at `0.988x..1.012x` with zero regressions.
- **Cargo-Free Multi-Crate Workspace Builds:** We expanded `zero build` and `zero test` to handle workspace member globs (`crates/*`, `**`), `exclude`, `default-members`, `[[bin]]`/`[[test]]` headers, dotted dependency keys (`foo.workspace = true`), `[lib] name` crate aliases, host `cfg(...)` pruning of uncached target dependencies (`wasm32` `js-sys`), cached `~/.cargo/git/checkouts` workspace inheritance, `links` `DEP_*` build-script environment variables, `CARGO_TARGET_DIR`, and `--offline`/`--frozen` flags. We compiled **`typst 0.15.1`** (`361` crates, `20` git deps, `openssl-sys` -> runnable `61 MiB` `typst` binary), **`zed`** (`200` crates, `2/2` tests), **`uv`** (`117` crates), **`freya-engine`** (`52` crates), and **`ripgrep 16.0.0`** (`39` crates -> runnable `11 MiB` `rg` binary in `9.75 s`) without `cargo`, with full tables in [docs/CARGO_FREE_AND_TOP10.md](docs/CARGO_FREE_AND_TOP10.md).

### 1. Default `zero build` (`0` Flags, `0` `unsafe`) vs Stock Qdrant `v1.20.3` `unsafe` AVX2+FMA

We stripped `cargo` from `$PATH` and compiled unmodified safe Rust (`#![forbid(unsafe_code)]`) Qdrant `v1.20.3` workloads using bare `zero build` with zero flags. We enable `-C target-cpu=native`, tree-FMA, `HarleySeal8x32` `3:2` CSA, direct `#[cold] extern "C"` calls (`0` wrapper trampolines), and row-major `4x24` batched SGEMM by default without copying or transposing Qdrant's `[4096, 1536]` buffer. We report 5-round interleaved Core 11 medians alongside true cold (`ZERO_TV_CACHE=0`) and warm-TV compile times:

| Target (`4,096` docs x `d = 1536`, `0` `unsafe` in `zero`) | Cold Compile (`ZERO_TV_CACHE=0`) | Warm-TV Compile | Core 11 Wall (ms) | Speedup vs `unsafe` AVX2 | Parity (`int` / `fp_top`) |
|---|---:|---:|---:|---:|---|
| **Stock Qdrant `unsafe` AVX2+FMA** (`cargo --release`) | `566.9 ms` | -- | `173.36 ms` | `1.0000x` | ref (`03b4a76e37b0bd93` / `1e04bd4104fb64ba`) |
| **`zero build` Batched Search** (`0` flags, zero-transpose `Q * DB^T`) | `2,745.0 ms` | **`504.4 ms`** (`1.12x` faster than `cargo`) | **`47.84 ms`** (`49.40 ms` cold `+1.55 ms` norms) | **`3.6235x`** (**`3.5097x`** one-shot cold) | Exact match (`f32=8.55, u8=16.14, bq=23.21 ms`, `40.3 MiB` RSS) |
| **`zero build` 1-by-1 Query Loop** (`0` flags, DDR4-bound `1x1`) | `2,777.3 ms` | **`565.1 ms`** | **`158.43 ms`** | **`1.0942x`** (`4.06x` vs safe `rustc`) | Exact match (`0`-ULP int/byte) |

- **Direct `extern "C"` Calls & Updated Flamegraphs:** Moving `#[cold]` onto `extern "C"` declarations removes `__zw_cold` jump stubs while keeping zero stack spills on short slices, and compiled ELF64 symbols now use the `__zero_kernel_*` prefix. Full-stack `997 Hz` flamegraphs below place `[zero AVX2]` kernels directly under `main` (`75` samples on batched Qdrant vs `208` samples on Qdrant `unsafe` AVX2+FMA and `1,122` on safe `rustc`).
- **Row-Major Batched SGEMM (`NT`, `+0` TCB LOC):** Added row-major B loading to the `4x24` AVX2, `6x16` AVX2, and `8x32` AVX-512 SGEMM loops with zero new TCB opcodes so `zero` packs database rows directly from Qdrant's `[4096, 1536]` buffer and matches transposed `NN` output at `0`-ULP. Removing the `33.5 ms` transpose copy and `24 MiB` buffer lifted one-shot cold Qdrant speedup from `2.10x` to **`3.5097x`** (`49.40 ms` total including `1.55 ms` doc norms, `3.6235x` online at `47.84 ms`) at `40,268 KiB` Peak RSS.
- **Broader Rust Crate Support & Bug Findings:** We ran `zero` on `48,287` functions (`1.63M` lines of Rust) across `ripgrep`, `alacritty`, `tauri`, `meilisearch`, `typst`, `uv`, `deno`, `rustdesk`, and `zed`. Adding full System V AMD64 `HostBarrier` calling conventions (`GPR[0..6]`, stack arguments, `XMM[0..8]`, `Vec` returns), dead-arg parallel-move pruning, unsigned `u64` to `f32`/`f64` conversion, and `agda/ZeroSysvAbiSubspace.agda` dropped `HostBarrier` rejections from `82` to `0`, cut duplicate-destination register errors from `31` to `4`, and compiled `+89` more functions across six repos (`4,196` to `4,285`) while finding reproducible bugs in `rustdesk`, `typst`, and `deno`.
- **Cargo-Free Workspace Feature Unification, `as_chunks` 64B AVX2 Zero-Scan & Bit-Parallel DP (`v0.4.30`):** Upgraded `zero build` and `zero test` with a monotone fixed-point feature unifier (`default-features = false`, `dep:`, weak `d?/g` vs strong `d/g`), host `rustc --print cfg` target filtering (`[target.'cfg(...)'.*]`), `-p`/`--package`, `--lib`, `--locked`, `[build-dependencies]`, `[workspace.dependencies]`, `[workspace.lints.rust]`, `"2015"` edition fallback, and `-C metadata` for multi-version crates. Added MIR lowering for `slice::as_chunks::<N>()` and bitwise-OR `fold` zero-scans into a Z3-verified `64 B` dual-pipe AVX2 `vpor` loop (`352 B`, `0` spills), fixed `-C embed-bitcode=yes` bridge linking for `lto = "thin"` workspaces, added bit-parallel edit-distance lowering (`delta_transport.rs`, `delta_bitpar.rs`), and pinned three new `--safe` Agda modules (`11/11` Agda locks).
- **Pipelined `.rmeta` Builds & Faster Compilation (`v0.4.29`):** Replaced lockstep build waves with a ready-queue Kahn DAG scheduler streaming `rustc --emit=metadata,link --json=artifacts` `.rmeta` events, added in-process `FpContractGuard` (zero child `zero-cli` forks), `-C embed-bitcode=no`, respected `[profile.release] codegen-units`, global `rustc -vV` caching, content-addressed `alive_slice` Z3 receipts, and isolated-stub MIR extraction (`stub_mir.rs`). Clean `zero build` on Qdrant Batched dropped to **`504.4 ms`** (`1.12x` faster than `cargo --release` at `566.9 ms`), `ureq-proto-0.7.2` dropped by `37.4%` (`5,939.5 ms` down to `3,716.9 ms`), and `Qdrant 1x1` dropped by `22.5%` (`729.2 ms` down to `565.1 ms`).
- **Faster Cold Z3 Checks & Full Float Coverage:** Splitting loop queries by phase and bit-slice cut true cold (`ZERO_TV_CACHE=0`) compile time on Qdrant from `39,834.1 ms` in `v0.4.23` down to `2,745-2,777 ms` (`14.3x` faster), with early-exit `BytePredScan` TV restored (`qrcodegen` at `72.09 ms` = `90.0x` vs `rustc -O3`, `ureq-proto` at `61.89 ms` = `4.82x`). Native `f64`, `f32`, `bf16`, `f16` (F16C), and unsigned `u64->f32/f64` conversions all run bit-exact on Zen 2.

### 2. Whole-Project Benchmarks Across 5 Real Rust Domains (5 Metrics + Flamegraphs)

![zero v0.4.29 vs rustc -O3: End-to-End Program Speedup and Compilation Time](assets/charts/e2e_zero_vs_rustc.svg)

We timed 5 interleaved unprofiled rounds on Core 11 using `/usr/bin/time -v` and per-op latency histograms, then ran a separate `997 Hz` `SIGPROF` sampling pass to generate 11 interactive SVG flamegraphs (`ZERO_WRAP_ALL=1 zero cargo build --release`, zero upstream edits, bit-exact output parity). Added full per-mode latency tables and all 11 interactive SVG flamegraphs in [docs/E2E_BENCHMARKS.md](docs/E2E_BENCHMARKS.md).

| Domain & Project | Build | Wall (ms) | Speedup | Latency `p50 / p95 / p99` (`us`) | Throughput | Peak RSS (`KiB`) | Stripped ELF / `.text` (`B`) | CPU% (`user/sys`) | Flamegraph |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| **QR Code Batch** (`qrcodegen-1.8.0`) | Stock `rustc -O3` | `6,487.8` | `1.000x` | `2549.2 / 2598.5 / 3681.9` | `400.1 ops/s` (`277.0 MiB/s`) | `2,560` | `445,512 / 324,272` | `99%` (`6.48/0.00`) | [SVG](assets/flamegraphs/qrcode_rustc.svg) |
| **QR Code Batch** (`qrcodegen-1.8.0`) | **`zero` (`0`-ULP)** | **`73.2`** | **`88.667x`** | **`15.0 / 18.2 / 447.2`** | **`35,479.0 ops/s`** (`24.0 GiB/s`) | **`2,528`** | `446,304 / 325,120` | `100%` (`0.07/0.00`) | [SVG](assets/flamegraphs/qrcode_zero.svg) |
| **HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | Stock `rustc -O3` | `298.5` | `1.000x` | `77.4 / 81.3 / 83.1` | `12,863.2 req/s` (`1.03 GiB/s`) | `3,568` | `574,152 / 400,528` | `99%` (`0.29/0.00`) | [SVG](assets/flamegraphs/ureq_http_rustc.svg) |
| **HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | **`zero` (`0`-ULP)** | **`63.0`** | **`4.738x`** | **`16.4 / 17.2 / 20.3`** | **`60,948.5 req/s`** (`4.89 GiB/s`) | **`3,536`** | **`573,864`** `/ 401,072` | `98%` (`0.06/0.00`) | [SVG](assets/flamegraphs/ureq_http_zero.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | Safe `rustc -O3` | `631.8` | `1.000x` | `614.2 / 4584.4 / 4600.8` | `658.4 QPS` (`6.53 GiB/s`) | `39,372` | `435,416 / 320,704` | `100%` (`0.64/0.01`) | [SVG](assets/flamegraphs/qdrant_safe_rustc.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | `unsafe` AVX2+FMA | `159.8` | `3.954x` | `236.6 / 904.3 / 925.9` | `2,603.4 QPS` (`25.81 GiB/s`) | `39,424` | `437,816 / 323,072` | `99%` (`0.17/0.01`) | [SVG](assets/flamegraphs/qdrant_unsafe_avx2.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | **`zero` Safe** | **`155.8`** | **`4.056x`** (`1.026x` vs AVX2) | **`192.8`** `/ 915.4 / 936.5` | **`2,670.7 QPS`** (`26.48 GiB/s`) | **`39,296`** | `439,208 / 324,272` | `99%` (`0.16/0.01`) | [SVG](assets/flamegraphs/qdrant_zero_safe.svg) |
| **Text Transcoding** (`charset` + `encoding_rs`) | Stock `rustc -O3` | `350.9` | `1.000x` | `24.5 / 35.3 / 38.8` | `35,016.4 docs/s` (`576.1 MiB/s`) | `4,376` | `620,664 / 346,096` | `100%` (`0.35/0.00`) | [SVG](assets/flamegraphs/charset_encoding_rs_rustc.svg) |
| **Text Transcoding** (`charset` + `encoding_rs`) | **`zero` (`0`-ULP)** | **`329.9`** | **`1.064x`** | `26.1 /` **`29.8 / 34.1`** | **`37,242.7 docs/s`** (`612.7 MiB/s`) | `4,488` | `621,544 / 347,152` | `100%` (`0.33/0.00`) | [SVG](assets/flamegraphs/charset_encoding_rs_zero.svg) |
| **XML + Demangle** (`xml` + `binfarce`) | Stock `rustc -O3` | `328.5` | `1.000x` | `321.3 / 331.8 / 337.7` | `3,312.4 ops/s` (`180.6 MiB/s`) | `4,920` | `580,808 / 429,520` | `99%` (`0.33/0.00`) | [SVG](assets/flamegraphs/xml_demangle_rustc.svg) |
| **XML + Demangle** (`xml` + `binfarce`) | **`zero` (`0`-ULP)** | **`307.9`** | **`1.067x`** | **`291.9 / 300.2 / 306.7`** | **`3,533.2 ops/s`** (`192.6 MiB/s`) | `5,012` | **`580,616`** `/ 429,840` | `100%` (`0.30/0.00`) | [SVG](assets/flamegraphs/xml_demangle_zero.svg) |

![Qdrant Stock unsafe AVX2+FMA Flamegraph](assets/flamegraphs/qdrant_unsafe_avx2.svg)

![Qdrant zero Batched Q*DB^T Flamegraph](assets/flamegraphs/qdrant_zero_nt.svg)

![ureq-proto HTTP/1.1 Stock rustc Flamegraph](assets/flamegraphs/ureq_http_rustc.svg)

![ureq-proto HTTP/1.1 zero Flamegraph](assets/flamegraphs/ureq_http_zero.svg)

### 3. Qdrant `v1.20.3` 3-Way Kernel Benchmarks (`d = 1536`, 9 Rounds) & SGEMM

On verbatim safe Qdrant `v1.20.3` kernels at `d = 1536`, `zero` beats Qdrant's hand-written `unsafe` AVX2+FMA code on **`9/9` kernels** on both Core 11 (`1.002x..1.841x`) and Core 0 (`1.006x..1.842x`), with `4.436x..40.436x` speedup over safe `rustc -O3` (`333/333` output checks passing, `max_ulp = 1.7438` matching `unsafe` AVX2 vs `20.8610` scalar `rustc`, 9 symbols, zero `push`/`pop`/GOT). On `--h2h-bench` Core 11, `zero` reaches a `3.010x` geometric mean over `rustc -O3` (`9` wins, `1` tie, `0` losses) and `126.57 GF/s` on `512x512` `f32` SGEMM (`94.7%` of Zen 2 peak, `1.015x` OpenBLAS 1T, `0.00e0` max error).

| Kernel (`d = 1536`) | Core 11 ISO vs Safe `rustc` | Core 11 ISO vs Qdrant `unsafe` AVX2 | Core 0 vs Qdrant `unsafe` AVX2 |
|---|---:|---:|---:|
| `dot_similarity_f32` | `17.251x` | **`1.008x`** | **`1.010x`** |
| `euclid_similarity_f32` | `17.063x` | **`1.002x`** | **`1.006x`** |
| `cosine_similarity_bytes` | `4.781x` | **`1.018x`** | **`1.017x`** |
| `dot_similarity_bytes_i32` | `5.459x` | **`1.141x`** | **`1.146x`** |
| `dot_similarity_bytes` | `5.087x` | **`1.094x`** | **`1.095x`** |
| `euclid_similarity_bytes_i32` | `8.708x` | **`1.115x`** | **`1.115x`** |
| `euclid_similarity_bytes` | `8.279x` | **`1.088x`** | **`1.090x`** |
| `xor_popcnt_u64` | `4.436x` | **`1.841x`** | **`1.842x`** |
| `xor_popcnt_u8` | `40.436x` | **`1.207x`** | **`1.212x`** |

---

## Scope & Known Limits

| Area | How `zero` Checks It | Known Limit |
|---|---|---|
| **Cargo-Free & Cargo Builds** | Native `zero build`/`run`/`test` DAG driver (`src/cli/native_build/`) plus legacy `zero cargo` (`RUSTC_WRAPPER`) | Not a full `rustc` replacement; generics, async state machines, proc-macros, and trait-heavy code compile untouched via `rustc`. |
| **Short Slices (`len < 32`)** | Break-even dispatch cutoff (`DispatchCost`, `ZeroPhiMasterSpec.lean`) | Source-level Rust bridging still costs about 1 cycle on `len = 1..8` (`charset` `0.9455x`, `xml-no-std` `0.9790x`, Qdrant `dot_bytes_i32 d=1` `0.902x`). Removing that last cycle requires hooking directly inside `rustc`/LLVM MIR. |
| **TCB, Lean `4.36.0` & Cubical Agda `2.8.0`** | `9,927` LOC across `23` files (`src/tcb/`), `10` standalone Lean specs (`8` SHA-256 locked), `13` `--safe` Cubical Agda modules (`13` SHA-256 locked) covering 13 hardware targets, System V ABI, workspace feature unification, tropical Kogge-Stone DP, unaligned FMA streams, plus extracted VEX (`vex_basis_gen.rs`), `1,128 B` ISLE basis (`basis_gen.rs`), and `130`-vector adversarial fuzzer (`agda_fuzzer_gen.rs`) | Core checker modules beyond the extracted VEX/ISLE tables are verified against Lean specs via tests rather than full code extraction from Lean. |
| **Machine Code Checks** | Phase-split Z3 `4.15.x` `QF_BV`/`QF_ABV`/`QF_FP` binary checks decoding `x86_64`, `0xC5`/`0xC4` VEX, and `0x62` EVEX bytes (`7/7` Qdrant `< 1,000 ms`, `5/5` live ELF checks) | `AArch64` and `WASM32` emitters are verified through `src/tcb/` and ISA/WASM checks rather than Z3 byte decoding; `ZeroQdrantFpSpec.lean` models Higham FMA rounding bounds rather than bit-level machine-code FMA rounding. |
| **Memory, Timing & Hardware** | Bounds, initialization, and alias checks plus `dudect` Welch `|t| < 4.5` constant-time probes | Assumes caller honors `&mut` non-aliasing and covers architectural UB and timing checks, not speculative execution (`Spectre` v1/v4). Physical benchmarks are from Linux `x86_64` AMD Zen 2 (`AVX2+FMA+BMI2`); `AVX-512` is checked via TCB, Z3, and our ISA test suite. |

Added a module walkthrough in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), Cargo-free monorepo and Top-10 Rust benchmarks in [docs/CARGO_FREE_AND_TOP10.md](docs/CARGO_FREE_AND_TOP10.md), and local build, test, and issue steps in [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

`zero` is available under the PolyForm Noncommercial License 1.0.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), and commercial licenses are available from Blind Labs (https://blindlabs.ai).
Copyright 2026 Blind Labs (https://blindlabs.ai).
