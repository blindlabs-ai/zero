# `zero` (`v0.4.26`) - Cargo-Free Rust-to-AVX2 Compiler with Cubical Agda, Lean 4, and Z3 Checks

`zero` is a pure-Rust (`#![forbid(unsafe_code)]`) compiler that builds Rust workspaces directly with `rustc`, turns hot Rust loops into x86-64 AVX2+FMA3 and AVX-512 machine code, and checks every generated binary with Agda, Lean 4, and Z3 before linking.

Run `zero build`, `zero run`, `zero test`, bare `zero`, or `zero cargo build --release` in any Rust project with no Cargo binary required, no `build.rs` scripts, and no source edits. Default builds enable `-C opt-level=3 -C codegen-units=1 -C target-cpu=native -C overflow-checks=off` and bounded tree-FMA reductions, with `--dev`, `--portable`, and `--fp-contract=strict` flags when you want debug, portable, or strict IEEE-754 output. Matching hot loops compile straight to `ELF64` object files (`src/asm/`), pass a 9,927-line checker (`src/tcb/`, 23 files) backed by 10 Lean `4.36.0` specs (`lean/`) and 6 `--safe` Agda `2.8.0` modules (`agda/`) with extracted VEX and `1,128 B` ISLE tables, and clear Z3 `4.15.x` byte checks (`src/tv/`) before linking. When a loop is outside our supported subset or fails a check, `zero` hands it back to stock `rustc` so the build still finishes cleanly.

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

# 4. Sync and verify all 6 Cubical Agda modules + 130-vector adversarial VEX fuzzer
./target/release/zero-cli agda-sync --check

# 5. Run full TCB checks: 8/8 Lean locks, 6/6 Agda locks, 5/5 ELF checks, dudect timing
taskset -c 11 ./target/release/zero-cli check-tcb --full-chain --format md

# 6. Legacy Cargo drop-in wrapper (0 source edits, strict 0-ULP default)
./target/release/zero-cli cargo build --release

# 7. Standalone ET_REL ELF64 compilation with live Z3 byte verification
./target/release/zero-cli compile path/to/kernel.rs --frontend fast --emit-elf out.o --tv
```

---

## Zen 2 Hardware Benchmarks (`v0.4.26`)

All benchmarks below ran on an **AMD Ryzen 9 3900X** (Zen 2, `AVX2 + FMA3 + BMI1/BMI2`, Linux `x86_64`) pinned to isolated Core `11` (`taskset -c 11`), with zero GOT-indirect calls (`5`-byte direct `rel32` + Full RELRO `BIND_NOW`) and zero hot-loop register spills.

### 1. Bare Zero-Flag Cargo-Free `zero build` vs Stock Qdrant `v1.20.3` `unsafe` AVX2+FMA

We stripped `cargo` from `$PATH` and compiled unmodified safe Rust Qdrant `v1.20.3` workloads with bare `zero build` (zero performance flags, automatic `-C target-cpu=native` + tree-FMA + `HarleySeal8x32` 3:2 CSA bit-compression + `4x24` tiled SGEMM). We report 5-round interleaved Core 11 medians alongside both true cold (`ZERO_TV_CACHE=0`) and clean warm-TV compile times:

| Target (`4,096` docs x `d = 1536`) | True Cold Compile (`ZERO_TV_CACHE=0`) | Clean Warm-TV Compile | Core 11 Wall (ms) | Speedup vs `unsafe` AVX2 | Parity (`int` / `fp_top`) |
|---|---:|---:|---:|---:|---|
| **Stock Qdrant `unsafe` AVX2+FMA** (`cargo --release`) | `561.4 ms` | -- | `169.96 ms` | `1.0000x` | ref (`03b4a76e37b0bd93` / `1e04bd4104fb64ba`) |
| **Bare Cargo-free `zero build` Safe** (`0` flags, `7/7` wrapped) | `2,841.5 ms` | `726.9 ms` | **`156.38 ms`** | **`1.0868x`** | Exact match (`0`-ULP int/byte) |
| **Bare Cargo-free `zero build` Tiled** (`0` flags, `native`, `5/5` wrapped) | `2,801.7 ms` | -- | **`47.47 ms`** (`+prep: 80.97 ms`) | **`3.5800x`** (`+prep: 2.099x`) | Exact match (`f32=8.57, u8=15.85, bq=23.05 ms`) |
| **Cargo-free `zero build --portable` Tiled** (`5/5` wrapped) | -- | `656.2 ms` | **`47.52 ms`** (`+prep: 80.56 ms`) | **`3.5763x`** (`+prep: 2.110x`) | Exact match (`f32=8.55, u8=15.91, bq=22.79 ms`) |

- **Faster Cold Z3 Checks:** Splitting loop queries by phase and bit-slice cut true cold (`ZERO_TV_CACHE=0`) compile time on Qdrant Safe from `39,834.1 ms` in `v0.4.23` down to `2,841.5 ms` (`13.9x` faster), with all `7/7` Qdrant kernels checking in `605-918 ms` of Z3 time and warm-cache builds finishing in `656-727 ms` (`55.9x` faster).
- **Harley-Seal `8x32` (`256 B`) `3:2` CSA Binary Quantization:** Halved `vpshufb`/`vpsrlw` and `vpsadbw`/`vpaddq` pressure in `xor_popcnt_{u8,u64}` with zero loop-carried CSA state, cutting `bq_ms` from `23.20 ms` to `22.19 ms` (`47.12 ms` tiled online = `3.5394x` vs `166.77 ms` `unsafe` AVX2 on `bench_cubical_full.py`).
- **Full Floating-Point Type Coverage (`f64`, `f32`, `bf16`, `f16` F16C):** Native `VecF64x4` `256`-bit `f64` AVX2+FMA reaches `10.24x` over scalar on `d = 2048` dot product (`2.436 ms` vs `24.961 ms`), alongside `bf16` and `F16C` (`vcvtph2ps`) `f16` kernels verified across all `65,536` `f16` bit patterns, with fail-closed rejection for `f128`.

### 2. Whole-Project Benchmarks Across 5 Real Rust Domains (5 Metrics + Flamegraphs)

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

![ureq-proto HTTP/1.1 Stock rustc Flamegraph](assets/flamegraphs/ureq_http_rustc.svg)

![ureq-proto HTTP/1.1 zero Flamegraph](assets/flamegraphs/ureq_http_zero.svg)

![Qdrant Safe rustc Flamegraph](assets/flamegraphs/qdrant_safe_rustc.svg)

![Qdrant zero Safe Rust Flamegraph](assets/flamegraphs/qdrant_zero_safe.svg)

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
| **TCB, Lean `4.36.0` & Cubical Agda `2.8.0`** | `9,927` LOC across `23` files (`src/tcb/`), `10` standalone Lean specs (`8` SHA-256 locked), `6` `--safe` Cubical Agda modules (`6` SHA-256 locked) with live extracted VEX (`vex_basis_gen.rs`), `1,128 B` ISLE basis (`basis_gen.rs`), and `130`-vector adversarial fuzzer (`agda_fuzzer_gen.rs`) | Core checker modules beyond the extracted VEX/ISLE tables are verified against Lean specs via tests rather than full code extraction from Lean. |
| **Machine Code Checks** | Compositional Z3 `4.15.x` `QF_BV`/`QF_ABV`/`QF_FP` and bit-slice congruence Ackermannization decoding `x86_64`, `0xC5`/`0xC4` VEX, and `0x62` EVEX bytes (`7/7` Qdrant `< 1,000 ms`, `5/5` live ELF checks) | `AArch64` and `WASM32` emitters are not yet wired into Z3 byte decoding; `ZeroQdrantFpSpec.lean` models Higham FMA rounding bounds rather than bit-level machine-code FMA rounding. |
| **Memory, Timing & Hardware** | Bounds, initialization, and alias checks plus `dudect` Welch `|t| < 4.5` constant-time probes | Assumes caller honors `&mut` non-aliasing and covers architectural UB and timing checks, not speculative execution (`Spectre` v1/v4). Physical benchmarks are from Linux `x86_64` AMD Zen 2 (`AVX2+FMA+BMI2`); `AVX-512` is checked via TCB, Z3, and our ISA test suite. |

Added a module walkthrough in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and local build, test, and issue steps in [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

`zero` is available under the PolyForm Noncommercial License 1.0.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), and commercial licenses are available from Blind Labs (https://blindlabs.ai).
Copyright 2026 Blind Labs (https://blindlabs.ai).
