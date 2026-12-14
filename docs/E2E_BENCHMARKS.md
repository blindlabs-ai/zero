# Whole-Project Benchmarks & Flamegraphs (`zero v0.4.31`)

We benchmarked `zero` on an **AMD Ryzen 9 3900X** (Zen 2, `AVX2 + FMA3 + BMI1/BMI2`, Linux `x86_64`), pinned to isolated Core `11` (`taskset -c 11`). We report the median of `5` interleaved unprofiled A/B rounds timed with `/usr/bin/time -v` and per-op histograms, then run a separate `997 Hz` `SIGPROF` pass (`-C force-frame-pointers=yes -C debuginfo=1`) with frame-pointer unwinding to build interactive SVG flamegraphs showing `[zero AVX2]` kernels directly under `main` (`0` `__zw_cold` trampolines).

## 0A. `v0.4.31` Loop-Span AVX2 Benchmarks on Unmodified Zed & Meilisearch `arroy`

![Sub-Function AVX2 Loop Lifting on Unmodified Zed streaming_diff and Meilisearch arroy](../assets/charts/zed_meilisearch_e2e_v0431.svg)

- **Zed `streaming_diff` (`4.39x` to `5.14x`):** We ran `zero` on unmodified Zed `streaming_diff` and cut wall time across all 4 Criterion benchmarks (`9.516` down to `1.850 ms`, `47.151` down to `9.801 ms`, `106.98` down to `24.05 ms`, `100.09` down to `22.81 ms`), shrank `.text` by `194 KiB`, and passed `ITERATIONS=500` randomized diff tests (`2/2`).
  - Flamegraphs: [stock `rustc -O3` SVG](../assets/flamegraphs/zed_sdiff_rustc.svg) and [`zero v0.4.31` SVG](../assets/flamegraphs/zed_sdiff_zero.svg).
- **Meilisearch `arroy` Vector Index (`1.845x` / `1.541x`):** Added AVX2 FMA vectorization (`vmovups` + `vfmadd231ps`) for `f32` loops in `arroy`, cutting `384d` index build wall time from `1,203.31` to `652.08 ms` (`1.845x`, Recall@10 `0.4125`) and `1536d` build time from `2,129.65` to `1,381.94 ms` (`1.541x`, Recall@10 `0.9900`).
  - Flamegraphs: [stock `rustc -O3` SVG](../assets/flamegraphs/meilisearch_arroy_rustc.svg) and [`zero v0.4.31` SVG](../assets/flamegraphs/meilisearch_arroy_zero.svg).
- Full Cargo-free workspace build results (`typst` `361` crates, `zed` `200` crates, `uv` `117` crates, `freya-engine` `52` crates, `ripgrep` `39` crates) and I/O or C++ baseline controls are documented in [CARGO_FREE_AND_TOP10.md](CARGO_FREE_AND_TOP10.md).

## 0. `v0.4.28` Zero-Trampoline `zero build` (`0` Flags, `0` `unsafe`) & Top-10 Rust Corpus Scaling

With `cargo` removed from `$PATH` and zero performance flags passed, bare `zero build` compiles unmodified safe Rust Qdrant `v1.20.3` workloads with direct `#[cold] extern "C"` dispatch (`0` `__zw_cold` jump stubs, `__zero_kernel_*` symbols), tree-FMA bounds, `HarleySeal8x32` (`256 B`) `3:2` CSA binary quantization, and row-major `4x24` batched SGEMM directly over Qdrant's `[4096, 1536]` buffer, checked with sub-second Z3 binary queries (`< 1,000 ms` Z3 time):

| Target (`4,096` docs x `d = 1536`, `0` `unsafe` in `zero`) | Cold Compile (`ZERO_TV_CACHE=0`) | Warm-TV Compile | Core 11 Wall (ms) | Speedup vs `unsafe` AVX2 | Parity (`int` / `fp_top`) |
|---|---:|---:|---:|---:|---|
| Stock Qdrant `unsafe` AVX2+FMA (`cargo --release`) | `566.9 ms` | -- | `173.36 ms` | `1.0000x` | ref (`03b4a76e37b0bd93` / `1e04bd4104fb64ba`) |
| Bare `zero build` Batched Search (`0` flags, zero-transpose `Q * DB^T`, `5/5` kernels) | `2,745.0 ms` | **`504.4 ms`** (`1.12x` faster than `cargo`) | **`47.84 ms`** (`49.40 ms` cold `+1.55 ms` norms) | **`3.6235x`** (**`3.5097x`** one-shot cold) | Exact match (`f32=8.55, u8=16.14, bq=23.21 ms`, `40,268 KiB` RSS) |
| Bare `zero build` 1-by-1 Query Loop (`0` flags, DDR4-bound `1x1`, `7/7` kernels) | `2,777.3 ms` | **`565.1 ms`** | **`158.43 ms`** | **`1.0942x`** | Exact match (`0`-ULP int/byte) |

- We removed `__zw_cold` jump trampolines across all kernels (`__zw_cold = 0` in `nm`), cutting Qdrant batched wall time to **`47.84 ms`** online (`3.6235x`) and **`49.40 ms`** one-shot cold (`3.5097x`, `1.55 ms` doc norms, `40,268 KiB` Peak RSS), `qrcodegen-1.8.0` to **`72.09 ms`** (`90.0x` vs `rustc -O3`, `70` samples), and `ureq-proto-0.7.2` to **`61.89 ms`** (`4.82x`, `61` samples).
- We audited six top GitHub Rust repositories (`ripgrep`, `alacritty`, `tauri`, `meilisearch`, `typst`, `uv`) before and after adding System V AMD64 `HostBarrier` ABI (`XMM` + stack args), dead-arg parallel-move pruning, and exact unsigned `u64` to `f32`/`f64` conversion: `HostBarrier` rejections dropped from `82` to `0`, parallel-move duplicate-destination errors dropped from `31` to `4`, unsigned float cast errors dropped from `9` to `1`, and TCB-compiled functions rose from `4,196` to `4,285` (`+89` real functions, `+0` TCB LOC).
- On `1x1` streaming queries (each query scanning `24 MiB` of `f32` vectors across DDR4 above the `16 MiB` Zen 2 L3 cache), bare `zero build` reaches `158.43 ms` (`1.0942x` vs Qdrant `unsafe` AVX2+FMA and `4.06x` vs safe `rustc`) at single-core DDR4 bandwidth (`~26.9 GiB/s`). Batching queries in the same pure-safe Rust code lets `zero` reuse loaded database vectors in L1/L2 cache for `3.6235x` online / `3.5097x` one-shot cold speedup without transposing the database.

![zero v0.4.29 vs rustc -O3: End-to-End Program Speedup and Compilation Time](../assets/charts/e2e_zero_vs_rustc.svg)

---

Added 5 whole-project benchmarks compiled with `ZERO_WRAP_ALL=1 zero cargo build --release` and verified bit-exact against stock `rustc -O3`:
- **QR Code Batch (`qrcodegen-1.8.0`):** Cut wall time by `88.667x` (`6,487.8 ms` down to `73.2 ms`) with exact `0`-ULP output.
- **HTTP/1.1 Chunked Framing & Trailers (`ureq-proto-0.7.2`):** `4.738x` faster wall time with exact `0`-ULP parity and a `288 B` smaller stripped binary.
- **Vector Search Engine (`Qdrant v1.20.3`):** `4.056x` faster than safe `rustc -O3` and `1.026x` faster than Qdrant's hand-written `unsafe` AVX2+FMA code.
- **Browser & Email Text Transcoding (`charset-0.1.5` + Mozilla `encoding_rs`):** `1.064x` faster wall time and `12.1%` lower `p99` latency across both crates with exact `0`-ULP parity.
- **Streaming XML Parser + ELF Demangler (`xml-1.4.0` + `binfarce-0.2.2`):** `1.067x` faster wall time and `9.2%` lower `p99` latency as an honest Amdahl control where parser dispatch dominates.

---

## 1. Whole-Project 5-Metric Summary

| Domain & Project | Build | Wall (ms) | Speedup | Latency `p50 / p95 / p99` (`us`) | Throughput | Peak RSS (`KiB`) | Stripped ELF / `.text` (`B`) | `__zero_wrap_*` (`B`) | CPU% (`user/sys`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **1. QR Code Batch** (`qrcodegen-1.8.0`) | Stock `rustc -O3` | `6,487.8` | `1.000x` | `2549.2 / 2598.5 / 3681.9` | `400.1 ops/s` (`277.0 MiB/s`) | `2,560` | `445,512 / 324,272` | `0` (`0 B`) | `99%` (`6.48/0.00`) |
| **1. QR Code Batch** (`qrcodegen-1.8.0`) | **`zero cargo` (`0`-ULP)** | **`73.2`** | **`88.667x`** | **`15.0 / 18.2 / 447.2`** | **`35,479.0 ops/s`** (`24.0 GiB/s`) | **`2,528`** | `446,304 / 325,120` | `2` (`940 B`) | `100%` (`0.07/0.00`) |
| **2. HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | Stock `rustc -O3` | `298.5` | `1.000x` | `77.4 / 81.3 / 83.1` | `12,863.2 req/s` (`1,057.3 MiB/s`) | `3,568` | `574,152 / 400,528` | `0` (`0 B`) | `99%` (`0.29/0.00`) |
| **2. HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | **`zero cargo` (`0`-ULP)** | **`63.0`** | **`4.738x`** | **`16.4 / 17.2 / 20.3`** | **`60,948.5 req/s`** (`5,009.7 MiB/s`) | **`3,536`** | **`573,864`** `/ 401,072` | `1` (`442 B`) | `98%` (`0.06/0.00`) |
| **3. Vector Search** (`Qdrant v1.20.3`) | Safe `rustc -O3` | `631.8` | `1.000x` | `614.2 / 4584.4 / 4600.8` | `658.4 QPS` (`6,685.6 MiB/s`) | `39,372` | `435,416 / 320,704` | `0` (`0 B`) | `100%` (`0.64/0.01`) |
| **3. Vector Search** (`Qdrant v1.20.3`) | `unsafe` AVX2+FMA | `159.8` | `3.954x` | `236.6 / 904.3 / 925.9` | `2,603.4 QPS` (`26,434.4 MiB/s`) | `39,424` | `437,816 / 323,072` | `0` (`0 B`) | `99%` (`0.17/0.01`) |
| **3. Vector Search** (`Qdrant v1.20.3`) | **`zero cargo` Safe** | **`155.8`** | **`4.056x`** (`1.026x` vs AVX2) | **`192.8`** `/ 915.4 / 936.5` | **`2,670.7 QPS`** (`27,117.6 MiB/s`) | **`39,296`** | `439,208 / 324,272` | `7` (`3,740 B`) | `99%` (`0.16/0.01`) |
| **4. Email/Web Transcoding** (`charset` + `encoding_rs`) | Stock `rustc -O3` | `350.9` | `1.000x` | `24.5 / 35.3 / 38.8` | `35,016.4 docs/s` (`576.1 MiB/s`) | `4,376` | `620,664 / 346,096` | `0` (`0 B`) | `100%` (`0.35/0.00`) |
| **4. Email/Web Transcoding** (`charset` + `encoding_rs`) | **`zero cargo` (`0`-ULP)** | **`329.9`** | **`1.064x`** | `26.1 /` **`29.8 / 34.1`** | **`37,242.7 docs/s`** (`612.7 MiB/s`) | `4,488` | `621,544 / 347,152` | `2` (`1,211 B`) | `100%` (`0.33/0.00`) |
| **5. XML + ELF Demangle** (`xml` + `binfarce`) | Stock `rustc -O3` | `328.5` | `1.000x` | `321.3 / 331.8 / 337.7` | `3,312.4 ops/s` (`180.6 MiB/s`) | `4,920` | `580,808 / 429,520` | `0` (`0 B`) | `99%` (`0.33/0.00`) |
| **5. XML + ELF Demangle** (`xml` + `binfarce`) | **`zero cargo` (`0`-ULP)** | **`307.9`** | **`1.067x`** | **`291.9 / 300.2 / 306.7`** | **`3,533.2 ops/s`** (`192.6 MiB/s`) | `5,012` | **`580,616`** `/ 429,840` | `2` (`882 B`) | `100%` (`0.30/0.00`) |

---

## 2. Qdrant `v1.20.3` Per-Modality Tail Latency (`p50 / p95 / p99`)

In the pooled run above, `Qdrant zero Safe` cuts median latency `p50` by `18.5%` (`236.6` down to `192.8 us`), while pooled `p95`/`p99` (`915.4 / 936.5 us` vs `904.3 / 925.9 us`) land on the `24 MiB` `f32` vector queries (`4,096 x 1,536 x 4 B = 24.0 MiB`, larger than the `16 MiB` Zen 2 per-CCX L3 cache), where both builds saturate single-core DDR4 bandwidth at `26.9 GiB/s`. When we timed each of the `7` Qdrant distance modes separately on warm Core `11`, `zero` beat hand-written `unsafe` AVX2+FMA at **`p50` and `p95` across all `7/7` modes** and cut `f32` `p99` by `1.24x` to `1.54x`:

| Qdrant Mode (`4,096` docs x `d=1536`) | Qdrant `unsafe` AVX2 `p50 / p95 / p99` (`us`) | `zero cargo` Safe `p50 / p95 / p99` (`us`) | `p50` Speedup | `p95` Speedup |
|---|---:|---:|---:|---:|
| `dot_f32` (`24 MiB`, DRAM-bound) | `915.8 / 1248.6 / 1489.0` | **`892.1 / 954.0 / 1203.7`** | `1.027x` | `1.309x` |
| `euclid_f32` (`24 MiB`, DRAM-bound) | `918.8 / 1013.4 / 1474.4` | **`901.4 / 932.6 / 960.8`** | `1.019x` | `1.087x` |
| `dot_bytes` (`6 MiB`, L3-resident) | `174.1 / 179.5 / 327.1` | **`151.7 / 157.3 /`** `334.2` | `1.148x` | `1.141x` |
| `euclid_bytes` (`6 MiB`, L3-resident) | `178.8 / 188.1 / 194.0` | **`176.0 / 180.8 / 185.5`** | `1.016x` | `1.040x` |
| `cosine_bytes` (`6 MiB`, L3-resident) | `347.7 / 357.0 / 357.4` | **`342.6 / 350.6 / 352.3`** | `1.015x` | `1.018x` |
| `xor_popcnt_u64` (`6 MiB`, L3-resident) | `232.6 / 242.3 / 349.5` | **`173.8 / 181.9 / 329.7`** | `1.338x` | `1.332x` |
| `xor_popcnt_u8` (`6 MiB`, L3-resident) | `188.0 / 197.2 / 211.1` | **`174.8 / 180.9 / 184.0`** | `1.076x` | `1.090x` |

---

## 3. Flamegraph Profiles (`997 Hz` `SIGPROF`, Blue = `__zero_wrap_*` AVX2)

1. **QR Code Batch (`qrcodegen-1.8.0`, `5,730` down to `72` samples, `88.667x`):** Input checks in `is_alphanumeric` and `is_numeric` dropped from `5,680` samples under stock `rustc` down to `34` samples with `zero cargo` (`167x` faster), while `QrCode::encode_codewords` stayed at `30` samples (`41.7%`).
   - Flamegraphs: [stock `rustc -O3` SVG](../assets/flamegraphs/qrcode_rustc.svg) and [`zero cargo` SVG](../assets/flamegraphs/qrcode_zero.svg).
2. **`ureq-proto-0.7.2` HTTP/1.1 Chunked + Trailers (`290` -> `63` samples, `4.738x`):** Stock `rustc` spent `97.6%` (`283` samples) in `BodyReader::read` scanning for CRLF markers. Building with `zero cargo` dropped total samples `4.6x` using the `442 B` `__zero_wrap_1959088f_find_crlf` helper (`42` samples) plus `BodyReader::read` (`15` samples), while shrinking the stripped binary by `288 B`.
   - Flamegraphs: [stock `rustc -O3` SVG](../assets/flamegraphs/ureq_http_rustc.svg) and [`zero cargo` SVG](../assets/flamegraphs/ureq_http_zero.svg).
3. **Qdrant `v1.20.3` Vector Search (`659` -> `191` -> `183` samples, `4.056x` vs Safe, `1.026x` vs `unsafe` AVX2):** We saw `dot_f32` drop from `219` to `43` (`unsafe` AVX2) to `40` (`zero`), `euclid_f32` drop from `217` to `45` to `42`, and `xor_popcnt_u8` drop from `101` to `12`, while the `main` top-10 search loop stayed at `31..35` samples.
   - Flamegraphs: [safe `rustc -O3` SVG](../assets/flamegraphs/qdrant_safe_rustc.svg), [`unsafe` AVX2+FMA SVG](../assets/flamegraphs/qdrant_unsafe_avx2.svg), and [`zero cargo` safe SVG](../assets/flamegraphs/qdrant_zero_safe.svg).
4. **Email & Web Transcoding (`encoding_rs` + `charset-0.1.5`, `336` down to `335` samples, `1.064x`, `-12.1%` p99):** Compiled both crates (`iso_2022_jp_ascii_valid_up_to` and `utf7_base64_up_to`) with `ZERO_WRAP_ALL=1` and cut `charset::decode_utf7` from `50` samples (`14.9%`) down to `13` samples (`3.9%`).
   - Flamegraphs: [stock `rustc -O3` SVG](../assets/flamegraphs/charset_encoding_rs_rustc.svg) and [`zero cargo` SVG](../assets/flamegraphs/charset_encoding_rs_zero.svg).
5. **`xml-1.4.0` + `binfarce-0.2.2` (`301` -> `295` samples, `1.067x`, `-9.2%` p99):** In this parser-heavy control workload, pull-parser token dispatch (`20.7%`), lexing (`19.7%`), and `malloc`/`free` dominate runtime, while `zero cargo` still shaved `20.6 ms` off wall time and `192 B` off the stripped binary.
   - Flamegraphs: [stock `rustc -O3` SVG](../assets/flamegraphs/xml_demangle_rustc.svg) and [`zero cargo` SVG](../assets/flamegraphs/xml_demangle_zero.svg).

![Qdrant Stock unsafe AVX2+FMA Flamegraph](../assets/flamegraphs/qdrant_unsafe_avx2.svg)

![Qdrant zero Batched Q*DB^T Flamegraph](../assets/flamegraphs/qdrant_zero_nt.svg)

![ureq-proto HTTP/1.1 Stock rustc Flamegraph](../assets/flamegraphs/ureq_http_rustc.svg)

![ureq-proto HTTP/1.1 zero Flamegraph](../assets/flamegraphs/ureq_http_zero.svg)
