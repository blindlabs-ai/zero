# `zero` (`v0.4.23`) - Rust-to-AVX2 Cargo Co-Compiler with Z3 and Lean 4 Checks

`zero` is a pure-Rust (`#![forbid(unsafe_code)]`) Cargo co-compiler that turns hot Rust loops into native x86-64 AVX2+FMA3 and AVX-512 machine code and checks every generated binary with Z3 and Lean 4 before linking.

Run `zero cargo build --release` on an existing Cargo project with no `build.rs` scripts and no source edits. During compilation, `zero` plugs into `RUSTC_WRAPPER`, compiles matching hot loops straight to `ELF64` object files (`src/asm/`), checks each loop through a 9,597-line checker (`src/tcb/`, 22 files, matched against 10 Lean `4.36.0` specs in `lean/`), and decodes the emitted x86-64 bytes in Z3 `4.15.x` (`src/tv/`) before linking. When a loop is outside our supported subset or fails a check, `zero` hands it back to stock `rustc` so the build still finishes cleanly.

---

## Quickstart

Requirements: Linux x86-64 with AVX2+FMA, Rust (`edition = "2024"`), Z3 `4.15.x` (`z3` in `$PATH` or `ZERO_TV_Z3`), and `binutils` (`objdump`). Optional: Lean `4.36.0` and `leanchecker` if you want to re-run `lean/*.lean` locally.

```bash
# 1. Build zero-cli (0 warnings, #![forbid(unsafe_code)])
cargo build --release --bin zero-cli

# 2. Drop-in acceleration on any Rust crate (0 source edits, exact 0-ULP default)
./target/release/zero-cli cargo build --release

# 3. Wrap all dependency crates + opt-in bounded tree-FMA for f32 reductions
ZERO_WRAP_ALL=1 ./target/release/zero-cli cargo --fp-contract=tree-fma-bound build --release

# 4. Standalone ET_REL ELF64 compilation with live Z3 byte verification
./target/release/zero-cli compile path/to/kernel.rs --frontend fast --emit-elf out.o --tv

# 5. Run full TCB checks: 8/8 Lean SHA-256 locks, 5/5 online ELF checks, dudect timing probes
taskset -c 11 ./target/release/zero-cli check-tcb --full-chain --format md

# 6. Head-to-head CPU benchmark (vs rustc -O3 and OpenBLAS 1T SGEMM)
OPENBLAS_NUM_THREADS=1 taskset -c 11 ./target/release/zero-cli --h2h-bench --format md
```

---

## Zen 2 Hardware Benchmarks (`v0.4.23`)

We ran all benchmarks below on an **AMD Ryzen 9 3900X** (Zen 2, `AVX2 + FMA3 + BMI1/BMI2`) pinned to isolated cores (`taskset -c 11` and `taskset -c 0`), with zero edits to upstream crates, zero GOT-indirect calls (`5`-byte direct `rel32` + Full RELRO `BIND_NOW`), and zero hot-loop register spills.

### 1. Whole-Project Benchmarks Across 5 Real Rust Domains (5 Metrics + Flamegraphs)

We timed 5 interleaved unprofiled rounds on Core 11 using `/usr/bin/time -v` and per-op latency histograms, then ran a separate `997 Hz` `SIGPROF` sampling pass to generate interactive SVG flamegraphs (`ZERO_WRAP_ALL=1 zero cargo build --release`, zero upstream edits, bit-exact output parity). Added full per-mode latency tables and all 11 interactive SVG flamegraphs in [docs/E2E_BENCHMARKS.md](docs/E2E_BENCHMARKS.md).

| Domain & Project | Build | Wall (ms) | Speedup | Latency `p50 / p95 / p99` (`us`) | Throughput | Peak RSS (`KiB`) | Stripped ELF / `.text` (`B`) | CPU% (`user/sys`) | Flamegraph |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| **QR Code Batch** (`qrcodegen-1.8.0`) | Stock `rustc -O3` | `6,487.8` | `1.000x` | `2549.2 / 2598.5 / 3681.9` | `400.1 ops/s` (`277.0 MiB/s`) | `2,560` | `445,512 / 324,272` | `99%` (`6.48/0.00`) | [SVG](assets/flamegraphs/qrcode_rustc.svg) |
| **QR Code Batch** (`qrcodegen-1.8.0`) | **`zero cargo` (`0`-ULP)** | **`73.2`** | **`88.667x`** | **`15.0 / 18.2 / 447.2`** | **`35,479.0 ops/s`** (`24.0 GiB/s`) | **`2,528`** | `446,304 / 325,120` | `100%` (`0.07/0.00`) | [SVG](assets/flamegraphs/qrcode_zero.svg) |
| **HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | Stock `rustc -O3` | `298.5` | `1.000x` | `77.4 / 81.3 / 83.1` | `12,863.2 req/s` (`1.03 GiB/s`) | `3,568` | `574,152 / 400,528` | `99%` (`0.29/0.00`) | [SVG](assets/flamegraphs/ureq_http_rustc.svg) |
| **HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | **`zero cargo` (`0`-ULP)** | **`63.0`** | **`4.738x`** | **`16.4 / 17.2 / 20.3`** | **`60,948.5 req/s`** (`4.89 GiB/s`) | **`3,536`** | **`573,864`** `/ 401,072` | `98%` (`0.06/0.00`) | [SVG](assets/flamegraphs/ureq_http_zero.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | Safe `rustc -O3` | `631.8` | `1.000x` | `614.2 / 4584.4 / 4600.8` | `658.4 QPS` (`6.53 GiB/s`) | `39,372` | `435,416 / 320,704` | `100%` (`0.64/0.01`) | [SVG](assets/flamegraphs/qdrant_safe_rustc.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | `unsafe` AVX2+FMA | `159.8` | `3.954x` | `236.6 / 904.3 / 925.9` | `2,603.4 QPS` (`25.81 GiB/s`) | `39,424` | `437,816 / 323,072` | `99%` (`0.17/0.01`) | [SVG](assets/flamegraphs/qdrant_unsafe_avx2.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | **`zero cargo` Safe** | **`155.8`** | **`4.056x`** (`1.026x` vs AVX2) | **`192.8`** `/ 915.4 / 936.5` | **`2,670.7 QPS`** (`26.48 GiB/s`) | **`39,296`** | `439,208 / 324,272` | `99%` (`0.16/0.01`) | [SVG](assets/flamegraphs/qdrant_zero_safe.svg) |
| **Text Transcoding** (`charset` + `encoding_rs`) | Stock `rustc -O3` | `350.9` | `1.000x` | `24.5 / 35.3 / 38.8` | `35,016.4 docs/s` (`576.1 MiB/s`) | `4,376` | `620,664 / 346,096` | `100%` (`0.35/0.00`) | [SVG](assets/flamegraphs/charset_encoding_rs_rustc.svg) |
| **Text Transcoding** (`charset` + `encoding_rs`) | **`zero cargo` (`0`-ULP)** | **`329.9`** | **`1.064x`** | `26.1 /` **`29.8 / 34.1`** | **`37,242.7 docs/s`** (`612.7 MiB/s`) | `4,488` | `621,544 / 347,152` | `100%` (`0.33/0.00`) | [SVG](assets/flamegraphs/charset_encoding_rs_zero.svg) |
| **XML + Demangle** (`xml` + `binfarce`) | Stock `rustc -O3` | `328.5` | `1.000x` | `321.3 / 331.8 / 337.7` | `3,312.4 ops/s` (`180.6 MiB/s`) | `4,920` | `580,808 / 429,520` | `99%` (`0.33/0.00`) | [SVG](assets/flamegraphs/xml_demangle_rustc.svg) |
| **XML + Demangle** (`xml` + `binfarce`) | **`zero cargo` (`0`-ULP)** | **`307.9`** | **`1.067x`** | **`291.9 / 300.2 / 306.7`** | **`3,533.2 ops/s`** (`192.6 MiB/s`) | `5,012` | **`580,616`** `/ 429,840` | `100%` (`0.30/0.00`) | [SVG](assets/flamegraphs/xml_demangle_zero.svg) |

![ureq-proto HTTP/1.1 Stock rustc Flamegraph](assets/flamegraphs/ureq_http_rustc.svg)

![ureq-proto HTTP/1.1 zero cargo Flamegraph](assets/flamegraphs/ureq_http_zero.svg)

![Qdrant Safe rustc Flamegraph](assets/flamegraphs/qdrant_safe_rustc.svg)

![Qdrant zero cargo Safe Rust Flamegraph](assets/flamegraphs/qdrant_zero_safe.svg)

### 2. Qdrant `v1.20.3` 3-Way Kernel Benchmarks (`d = 1536`, 9 Rounds)

When we built verbatim safe Qdrant `v1.20.3` kernels with `zero cargo --fp-contract=tree-fma-bound`, `zero` beat Qdrant's hand-written `unsafe` AVX2+FMA code on **`9/9` kernels** at `d = 1536` on both Core 11 and Core 0 (`333/333` output checks passed, `max_ulp = 1.7438`, matching `unsafe` AVX2 vs `20.8610` scalar `rustc`, 9 symbols, 1,096 instructions, zero `push`/`pop`/GOT). In default exact `0`-ULP mode (`7` byte and integer kernels), all `7/7` kernels match `rustc -O3` bit for bit at `4.47x` to `40.37x` speedup.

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

### 3. Crates.io Sweep & `--h2h-bench` (`SGEMM` vs OpenBLAS 1T)

- Benchmarked `zero cargo` across 9 popular crates from crates.io, hitting `9/9` clean builds, `0`-ULP output parity, and `8/13` accelerated loops. On slices of 32 bytes or longer, speedups run from `1.0628x` (`charset::utf7_base64_up_to`) up to `51.6977x` (`qrcodegen::is_alphanumeric`), with `ureq-proto::find_crlf` at `1.0300x` short / `1.3196x` long, `structmeta::is_snake_case` at `1.0541x` / `6.9340x`, `xml::is_whitespace_str` at `1.0213x` / `4.9343x`, and `binfarce::is_symbol_like` at `0.9939x` / `1.5551x`.
- We also benchmarked `--h2h-bench` on Core 11 and hit a `3.010x` geometric mean over `rustc -O3` (`9` wins, `1` tie, `0` losses, `1.013x` minimum ratio, `0` loop spills), while `512x512` `f32` SGEMM reached **`126.57 GF/s`** (`94.7%` of Zen 2 peak, `1.015x` OpenBLAS 1T, `0.00e0` max error).

---

## Scope & Known Limits

Added a summary table below covering what `v0.4.23` accelerates and where builds fall back to stock `rustc`:

| Area | How `zero` Checks It | Known Limit |
|---|---|---|
| **Cargo Integration** | `zero cargo` (`RUSTC_WRAPPER`) compiles qualifying counted, reduction, and SIMD loops | Not a full `rustc` replacement; generics, async state machines, and trait-heavy code compile untouched via `rustc`. |
| **Short Slices (`len < 32`)** | Break-even dispatch cutoff (`DispatchCost`, `ZeroPhiMasterSpec.lean`) | Source-level Rust bridging still costs about 1 cycle on `len = 1..8` (`charset` `0.9455x`, `xml-no-std` `0.9790x`, Qdrant `dot_bytes_i32 d=1` `0.902x`). Removing that last cycle requires hooking directly inside `rustc`/LLVM MIR. |
| **TCB & Lean `4.36.0`** | `10` standalone Lean specs (`leanchecker --fresh` clean, zero `sorry`/`axiom`), `8` SHA-256 pinned in `src/tcb/` (`9,597` lines, `22` files) | Rust `src/tcb/` is tested against the Lean specs rather than auto-extracted from Lean. |
| **Machine Code Checks** | Z3 `4.15.x` decodes emitted `x86_64`, `0xC5`/`0xC4` VEX, and `0x62` EVEX bytes (`tv_domain_laws 49/49`, `5/5` live ELF tests) | `AArch64` and `WASM32` emitters are not yet wired into Z3 byte decoding; `ZeroQdrantFpSpec.lean` models Higham FMA rounding error bounds with correspondence tests instead of bit-level machine-code FMA rounding. |
| **Memory, Timing & Hardware** | Bounds, initialization, and alias checks plus `dudect` Welch `|t| < 4.5` constant-time checks | Assumes caller honors `&mut` non-aliasing and covers architectural UB and timing checks, not speculative execution (`Spectre` v1/v4). Physical hardware numbers are from Linux `x86_64` AMD Zen 2 (`AVX2+FMA+BMI2`); `AVX-512` is checked via TCB, Z3, and our ISA test suite. |

Added a module walkthrough in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and local build, test, and issue steps in [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

`zero` is available under the PolyForm Noncommercial License 1.0.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), and commercial licenses are available from Blind Labs (https://blindlabs.ai).
Copyright 2026 Blind Labs (https://blindlabs.ai).
