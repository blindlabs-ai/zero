# Cargo-Free Monorepo Builds & Unmodified Top-10 Rust Benchmarks (`zero v0.4.31`)

This guide documents how `zero build` / `zero run` / `zero test` compiles real multi-crate Rust workspaces directly via `rustc` without invoking `cargo`, and reports end-to-end Zen 2 benchmarks and `997 Hz` `SIGPROF` flamegraphs across unmodified upstream GitHub Rust repositories.

![zero v0.4.31: Unmodified Top-10 Rust Speedups and Cargo-Free Monorepo Builds](../assets/charts/top10_e2e_and_cargofree_v0431.svg)

---

## 1. Cargo-Free Native Build Architecture (`src/cli/native_build/`, `src/audit/dep_graph/`)

`zero build`, `zero run`, and `zero test` parse `Cargo.toml` and `Cargo.lock` directly in pure Rust (`#![forbid(unsafe_code)]`), unify workspace features and target predicates, run `build.rs` scripts with deterministic caching, and schedule parallel `.rmeta`-pipelined `rustc` compilations without a `cargo` binary on `$PATH`:

1. **Workspace Globs, `exclude`, and `default-members` (`src/audit/dep_graph/workspace.rs`):**
   - Expands `[workspace] members` globs (`crates/*`, `packages/**`, `?`) in deterministic sorted order with linear-time segment matching.
   - Enforces `[workspace] exclude` (including nested subdirectories such as `uv`'s `crates/uv-trampoline`), honors `[workspace] default-members` (such as `typst`'s `crates/typst-cli`) and root `[package]` defaults (`ripgrep`), and tolerates non-locked auxiliary members during whole-workspace scans while failing closed on explicit `-p` requests or zero locked members.
2. **TOML Isolation, Dotted Dependency Keys, and `[lib] name` Aliases (`manifest.rs`, `plan_targets.rs`, `unify.rs`):**
   - Isolates `[[bin]]`, `[[test]]`, `[[bench]]`, and `[[example]]` array-of-tables headers and `"""..."""` / `'''...'''` multiline strings so target metadata never overwrites `[package]` fields.
   - Parses and merges dotted dependency keys (`ordered-float.workspace = true`, `foo.features = [...]`, `foo.optional = true`, and `[target.'cfg(...)'.dependencies]` dotted entries).
   - Resolves `--extern` aliases to the target crate's `[lib] name` (for example `freya-skia-safe` -> `skia_safe`) unless explicitly renamed via `package = "..."`.
3. **Lazy Host `cfg(...)` Pruning & RFC 3143 Feature Unification (`plan.rs`, `unify.rs`, `agda/ZeroNativeBuildUnification.agda`):**
   - Computes the monotone least fixed point of active crates, `default-features`, `dep:`, `d/g`, `d?/g`, explicit-feature + `d/g` activation, and host `rustc --print cfg` predicates *before* requiring on-disk registry sources.
   - Unreachable target-gated crates (such as `wasm32` `js-sys`, Windows `windows-sys`, or macOS crates absent from `~/.cargo/registry/src`) are pruned cleanly, while any host-reachable missing crate fails closed.
4. **Cached Git Checkouts & External Workspace Inheritance (`workspace.rs`, `plan_local.rs`):**
   - Resolves `git+...#<sha>` lockfile entries inside `~/.cargo/git/checkouts/*/<rev>` (both root crates and nested workspace members) and materializes each external checkout's own `[workspace.dependencies]` and `[workspace.package].edition` (such as `vello` and `hayro` inside `typst`).
5. **`links = "..."` `DEP_*` Build-Script Metadata & Transitive Link Search (`build_script.rs`, `cache.rs`, `compile_waves.rs`, `compile_tests.rs`):**
   - Propagates `CARGO_PKG_*` (including `CARGO_PKG_AUTHORS`, `CARGO_PKG_DESCRIPTION`, `CARGO_PKG_HOMEPAGE`, `CARGO_PKG_REPOSITORY`, `CARGO_PKG_LICENSE`) and `CARGO_MANIFEST_LINKS` during both `build.rs` compilation and execution.
   - Captures both `cargo::metadata=KEY=VALUE` and legacy `cargo:KEY=VALUE` outputs from `links = "..."` crates (`openssl-sys`, `libz-sys`, etc.) and forwards `DEP_<LINKS>_<KEY>` environment variables to direct dependents' `build.rs` scripts, plus transitive `rustc-link-search` (`-L`) paths to final binary and test links.
   - Respects `--target-dir` > `CARGO_TARGET_DIR` > `<workspace_root>/target` (writing under `<target_dir>/zero-native/{release,debug}/`) and standard flags `--locked`, `--frozen`, `--offline`, `-p`/`--package`, `--features`, `--no-default-features`, `--lib`, `--bin`, `--portable`, and `--fp-contract=strict|tree-fma-bound`.

### Live Cold-Cache Cargo-Free Monorepo Builds (`0` `cargo` binary)

| Upstream Repository | Cargo-Free Command (`--release --locked --offline`) | Crates | Output & Notes |
|---|---|---:|---|
| **`typst 0.15.1`** | `zero build` (`default-members = ["crates/typst-cli"]`) | `361` | Runnable `61 MiB` `typst` CLI (`20` git deps, `openssl-sys` `links = "openssl"`, `zerotrie`) |
| **`zed`** (`streaming_diff`) | `zero test -p streaming_diff` | `200` | `34.99 s` cold, `zero_wrapped=2`, `2/2` Zed tests pass |
| **`uv`** (`uv-pep508`) | `zero build -p uv-pep508` | `117` | `28.71 s` cold (`crates/*` glob + `exclude = ["crates/uv-trampoline"]`) |
| **`freya`** (`freya-engine`) | `zero build -p freya-engine` | `52` | `17.70 s` cold (`freya-skia-safe` -> `skia_safe`, `wasm32` `js-sys` pruned) |
| **`uv`** (`uv-pep440`) | `zero build -p uv-pep440` | `48` | `14.16 s` cold |
| **`ripgrep 16.0.0`** | `zero build` (root package default) | `39` | `9.75 s` cold -> runnable `11 MiB` `rg` binary (`+SSE2,+SSSE3,+AVX2`) |
| **`alacritty_terminal`** | `zero build -p alacritty_terminal` | `33` | `9.70 s` cold |
| **`typst-syntax`** | `zero build -p typst-syntax` | `26` | `19.72 s` cold |
| **`meilisearch`** (`filter-parser`) | `zero build -p filter-parser` | `24` | `12.03 s` cold |

---

## 2. Sub-Function AVX2 Loop Lifting on Unmodified Top-10 Apps

Whole-function wrapping misses hot loops embedded inside `&mut self` methods or `crates.io` dependencies. In `v0.4.31`, `zero` adds `SpanSplice` sub-function loop lifting (`src/opt/tropical_transport.rs`, `src/cli/cargo_wrap/transport_wrap.rs`) paired with sub-millisecond dependency hinting and two new `--cubical --safe --guardedness` Agda modules (`13/13` SHA-256 locks):

![Sub-Function AVX2 Loop Lifting on Unmodified Zed streaming_diff and Meilisearch arroy](../assets/charts/zed_meilisearch_e2e_v0431.svg)

1. **Tropical Max-Plus Kogge-Stone Prefix Scan DP (`agda/ZeroTropicalDpTransport.agda`, `src/asm/x86_64/tropical_dp.rs`):**
   - Recognizes dynamic-programming column recurrences combining shifted prefix runs with `f64::max` and decay penalties.
   - Emits direct x86-64 AVX2 ELF64 machine code using 4-lane Kogge-Stone prefix scans (`vperm2f128` + `vshufpd` + `vaddpd` + `vmaxpd` + `vpermq`), pure-register lane packing (zero Zen 2 store-to-load forwarding stalls), `vpcmpeqd` sparse-block fast-skipping, fused zero-fill elision, and hoisted decay LUTs.
   - **Unmodified Zed `streaming_diff` (all 4 Criterion benchmarks, Zen 2 Core 11):**
     - `tiny_function_rewrite/1510`: `9.516 ms -> 1.850 ms` (**`5.144x`**)
     - `small_function_rewrite/3353`: `47.151 ms -> 9.801 ms` (**`4.811x`**)
     - `medium_many_small_changes/5074`: `106.98 ms -> 24.05 ms` (**`4.449x`**)
     - `medium_insertions/5077`: `100.09 ms -> 22.81 ms` (**`4.387x`**)
     - Binary `.text` shrank by `-194 KiB` (`3,375,277 B -> 3,181,153 B`), and Zed's randomized diff suite (`ITERATIONS=500 OLD_TEXT_LEN=150`) passed `2/2`.
   - Flamegraphs: [stock `rustc -O3`](../assets/flamegraphs/zed_sdiff_rustc.svg) vs [`zero v0.4.31`](../assets/flamegraphs/zed_sdiff_zero.svg).
2. **Unaligned Affine FMA Stream Fusion (`agda/ZeroUnalignedAffineTransport.agda`, `src/asm/x86_64/affine_stream.rs`):**
   - Recognizes byte-chunked unaligned `f32` affine update loops (`from_ne_bytes` / `to_ne_bytes`) inside library dependencies and emits zero-frame 2x16-lane AVX2+FMA (`vmovups` + `vmulps` + `vfmadd231ps` + `vmovups`).
   - **Unmodified Meilisearch `arroy v0.9.0` LMDB ANN (`crates.io` dep, zero flags, exact Recall@10 parity):**
     - `384d` (`6,000` vectors, `200` queries): index build `1,203.31 ms -> 652.08 ms` (**`1.845x`**), total `1,332.61 ms -> 779.17 ms` (`1.710x`), Recall@10 `0.4125 == 0.4125`.
     - `1536d` (`3,000` OpenAI vectors, `200` queries): index build `2,129.65 ms -> 1,381.94 ms` (**`1.541x`**), total `2,578.53 ms -> 1,823.55 ms` (`1.414x`), Recall@10 `0.9900 == 0.9900`.
   - Flamegraphs: [stock `rustc -O3`](../assets/flamegraphs/meilisearch_arroy_rustc.svg) vs [`zero v0.4.31`](../assets/flamegraphs/meilisearch_arroy_zero.svg).

---

## 3. Honest Amdahl Controls (I/O, C++ FFI, & Allocator-Bound Apps)

Where Rust compute is less than 50% of total wall time, Amdahl's Law caps any Rust compiler well below `2x`. `zero` preserves bit-identical output and `1.00x` zero-regression parity across these full-system workloads:

| Workload | Dominant Flamegraph Share | `zero` vs Stock `rustc -O3` | Verification |
|---|---|---|---|
| **`ripgrep 16.0.0`** | `75.5%` Linux VFS syscalls (`read`, `open64`, `getdents64`) | `0.988x..1.008x` | SHA-256 exact match, identical `.text = 5,019,074 B` |
| **`freya` + `freya-skia-safe`** | `~75-85%` C++ `libskia.a` / ICU / HarfBuzz / zlib | `0.989x..1.012x` | `91/91` `torin` + `freya-testing` tests pass, identical `.text` |
| **`arewelayoutyet` (`torin`)** | Tree/hash/allocator layout pass | `1.00x` across 6 benches | Identical `.text = 3,180,644 B` |
| **`typst 0.15.1` PDF compile** | Allocator (`_int_malloc`) + flat layout graph | `1.003x` (`763.7 -> 761.4 ms`) | Byte-exact `1,258,741 B` PDF |
| **`alacritty_terminal` VTE** | State machine + cell reset (`17.68 MiB` stream) | `0.997x` | Exact grid hash `5f985aa21d376889` |
| **`tauri-utils` HTML + Brotli** | `html5ever` tokenizer + Brotli match finder | `1.009x` | Exact output hash `fff3df70f96fc6e5` |
