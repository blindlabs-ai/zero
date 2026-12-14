# `zero` (`v0.4.31`) Architecture Guide

`zero` is a pure-Rust (`#![forbid(unsafe_code)]`) compiler targeting x86-64 CPUs (scalar GPR, 128-bit XMM, 256-bit AVX2+FMA3+F16C, and 512-bit AVX-512 EVEX), with `AArch64` and `WASM32` backends. We split the compiler into an untrusted frontend, optimizer, and machine-code emitter (`src/fe/`, `src/opt/`, `src/asm/`) followed by a 9,927-line checker (`src/tcb/`, 23 files) backed by Lean `4.36.0` specs (`lean/`), `13` `--safe` Agda `2.8.0` modules (`agda/`) with extracted Rust tables, and a live Z3 `4.15.x` binary decoder (`src/tv/`).

---

## 1. Repository Layout

```text
zero/
|-- agda/                   13 --safe Cubical Agda 2.8.0 modules (VEX/ISLE, CSA, tiling, 13-HW, SysV ABI, unification, tropical DP, affine FMA, fuzzer)
|-- lean/                   10 Init-only Lean 4.36.0 formal specifications (0 sorry/axiom)
|-- src/
|   |-- fe/                 Fast Rust kernel frontend, counted-loop normalization, MIR bridge
|   |-- ir/                 Structured loop/branch IR, linear memory tokens, i128 ranges, f64/f32/bf16/f16
|   |-- opt/                Range solver, acyclic e-graphs, SIMD vectorizer, register allocator
|   |-- asm/                11-CPU Zen/Xeon cost tables, AVX2/F16C/EVEX/ELF64 emitters, Agda ISLE basis
|   |-- tcb/                9,927-LOC checker (bounds, rewrites, register maps, Agda-extracted VEX/EVEX)
|   |-- tv/                 Compositional multi-phase & bit-slice x86-64/VEX/EVEX decoder for Z3
|   |-- audit/              Crate-wide static scan (--catalyze), Cargo.lock DAG (--deps), lints
|   `-- cli/                Cargo-free native build driver, `zero agda-sync`, legacy `zero cargo`, benches
`-- tests/                  Unit, Lean/Agda conformance, Z3 binary check, and hardware parity suites
```

---

## 2. Compilation & Checking Pipeline

### Stage 1: Cargo-Free Native Build Driver & MIR Parsing (`src/cli/native_build/`, `src/fe/`)
- **Cargo-Free `zero build` / `zero run` / `zero test`:** Parses `Cargo.toml` and `Cargo.lock` workspace graphs directly (supporting member globs `crates/*`/`**`, `exclude`, `default-members`, `[[bin]]`/`[[test]]` isolation, dotted dependency keys, `[lib] name` aliases, lazy Knaster-Tarski host `cfg(...)` pruning of uncached target deps, `~/.cargo/git/checkouts` external workspace inheritance, and `links = "..."` `DEP_<LINKS>_<KEY>` + transitive `-L` forwarding), compiles crates in `.rmeta`-pipelined topological queues via `rustc` without a `cargo` binary, and defaults to `-C opt-level=3 -C codegen-units=1 -C target-cpu=native -C overflow-checks=off` plus `FpContractMode::TreeFmaBound`. Matching hot functions and sub-function loop spans (`SpanSplice`) compile into static `ET_REL` ELF64 objects, pass `src/tcb/` and Z3 checks, and link with `5`-byte PC-relative `rel32` calls (`0` GOT/PLT overhead, Full RELRO `BIND_NOW`). Legacy `zero cargo` (`RUSTC_WRAPPER`) remains available in `src/cli/cargo_wrap/`.
- **MIR & Fast Frontends (`src/fe/`):** Parses Rust source or `rustc --emit=mir -C opt-level=0` into structured IR with explicit `Op::HostEffect` boundaries separating pure numeric loops from host calls and I/O, covering `u8`/`i8`/`u16`/`i16`/`u32`/`i32`/`u64`/`i64`/`f32`/`f64`/`bf16`/`f16` (fail-closed rejection for `f128`).

### Stage 2: Structured IR & Range Analysis (`src/ir/`, `src/opt/fixpoint/`)
- **Loops, Branches & Slices:** Parses Rust `if`/`else` blocks, counted loops, memory tokens (`MemToken`), and read-only vs mutable slice tags (`AliasZoneMap` with `ReadOnly`, `MutNoAlias`, and `LookupTable`) into structured IR.
- **128-Bit Range & Bounds Analysis:** Tracks integer intervals, bit congruences, and difference-bound matrices in `i128` arithmetic to verify array indices, shift counts, non-zero divisors, and definite initialization without overflow.

### Stage 3: Optimization, Vectorization & Register Allocation (`src/opt/`)
- **Acyclic E-Graphs (`aegraph/`):** Runs integer division-by-constant (Barrett), bit-mask folding, and dead-branch cleanup while recording a step-by-step `RewriteTrace` for the checker.
- **Dataflow SIMD Vectorizer (`monoid_vec/`):** Recognizes reductions, byte-predicate scans, 16-entry LUT maps, and two-slice kernels (`dot`, `euclid`, `cosine`, `xor_popcnt`) for integers and floats (`f64`, `f32`, `bf16`, `f16`) strictly from IR dataflow rather than function or crate names.
- **4-Tier Register Allocator (`storage_lattice/`, `chordal_ra/`):** Allocates physical GPR and YMM/ZMM registers directly on SSA interference graphs with zero hot-loop spills (`H_spill == 0`) and keeps scratch vectors in `ymm0..ymm7` for 2-byte `0xC5` VEX encodings.

### Stage 4: CPU-Tuned Machine Code Emission (`src/asm/`)
- **x86-64 CPU Tables & Agda ISLE Basis:** Includes cost tables for AMD Zen 1..5 and Intel Skylake..Granite Rapids covering decode width, L1I cache size, load/FMA ports, `32`-byte loop alignment, and `disp8` offsets, alongside the `1,128 B` ISLE rule table (`basis_gen.rs`) extracted from `agda/ZeroTcbBasis.agda`.
- **Direct ELF64 Emitters (`x86_64/`):** Emits `ELF64` AVX2, F16C, and AVX-512 machine bytes directly in Rust without LLVM or `gas`, including `149 B` batched load/sub/FMA loops, stateless `HarleySeal8x32` (`256 B`) `3:2` CSA bit-compression (`xor_popcnt_{u8,u64}`), `VecF64x4` `f64` AVX2+FMA, `F16C` `vcvtph2ps` decoding, 16B XMM short-slice fast paths, shrink-wrapped cold tails, and `4x24` AVX2 / `6x16` AVX2 / `8x32` 512-bit EVEX SGEMM with row-major `NT` loading.
- **Float Rounding Modes:** Native `zero build`/`run`/`test` defaults to Higham-bounded `tree-fma-bound` (`ceil(d/32)+5`, `NaN`/`Inf`/`-0.0`/`d=0` preserved, checked against `lean/ZeroQdrantFpSpec.lean`); `--fp-contract=strict` (and default `zero verify`/`compile`/`cargo`) enforces exact `0`-ULP IEEE-754 order.

### Stage 5: Independent Checker, Cubical Agda, Lean 4 & Compositional Z3 (`src/tcb/`, `src/tv/`, `agda/`, `lean/`)
- **Independent Checker (`src/tcb/`, `9,927` LOC, `23` files):** Re-checks bounds, rewrite traces, register assignments, definite initialization, stack sizes, VEX/EVEX instruction bytes (using `vex_basis_gen.rs` extracted from `agda/ZeroTcbBasis.agda`), and ELF layout. If anything fails, `zero` rejects the kernel and compiles the original function with `rustc`.
- **Agda `2.8.0` Tables (`agda/`):** We write `13` `--safe` Agda modules (`0` postulates) to generate `vex_basis_gen.rs`, the `1,128 B` `basis_gen.rs` table, and the `130`-vector VEX fuzzer (`src/cli/agda_fuzzer_gen.rs`). We added modules to check register counts, `NN`/`NT` layouts, System V ABI bounds, Cargo workspace features, and AVX2 kernels across `11` x86-64 CPUs, `AArch64`, and `WASM32`. Running `zero agda-sync --check` type-checks all `13` modules, confirms the `3` generated Rust tables match byte-for-byte, and runs all `130` VEX probes in under `5 s`.
- **Lean `4.36.0` Specs (`lean/`, `10` files):** Standalone Init-only Lean files checked with `leanchecker --fresh` (zero `sorry`/`axiom`), with `8` core specs SHA-256 pinned alongside all `13` Agda modules inside `zero check-tcb --full-chain`.
- **Z3 `4.15.x` Binary Checker (`src/tv/`):** Reads the generated `ELF64` machine bytes back into Z3 `QF_BV` / `QF_ABV` / `QF_FP` queries split by loop phase and bit-slice (`+0` TCB), checking all `7/7` Qdrant kernels in under `1,000 ms` cold while catching 1-byte mutations in both hot loops and epilogues.

---

## 3. Scope & Known Limits

| Layer | How It Is Checked | Known Limit |
|---|---|---|
| **Checker, Agda & Lean** | `9,927` LOC (`23` files), `10` Init-only Lean files (`8` SHA-256 locked), `13` `--safe` Cubical Agda modules (`13` SHA-256 locked) covering 13 hardware targets, System V ABI, workspace unification, tropical DP, unaligned affine FMA, plus live VEX/ISLE basis tables and `130`-vector fuzzer | Core checker passes outside the extracted VEX/ISLE tables are tested against Lean specs rather than fully code-extracted from Lean. |
| **Emitted Machine Code** | Phase-split Z3 `4.15.x` `QF_BV`/`QF_FP` and bit-slice binary decode (`7/7` Qdrant `< 1,000 ms`) | Covers x86-64 scalar, `0xC5`/`0xC4` VEX, `F16C`, and `0x62` EVEX; `AArch64` and `WASM32` emitters are verified via `src/tcb/` and ISA/WASM checks rather than Z3 byte decoding. |
| **Float Contraction** | Native `tree-fma-bound` default (`--fp-contract=strict` opt-out) + Higham model in `ZeroQdrantFpSpec.lean` | `ZeroQdrantFpSpec.lean` models Higham FMA rounding bounds with correspondence tests rather than bit-level machine-code FMA rounding. |
| **Memory & Timing** | Bounds, initialization, and alias checks plus `dudect` Welch `|t| < 4.5` constant-time probes | Assumes caller honors `&mut` non-aliasing and covers architectural UB and timing checks, not speculative execution (`Spectre` v1/v4). |
| **Hardware Tested** | Physical Linux x86-64 AMD Zen 2 (`AVX2+FMA+F16C+BMI2`) benchmarks | `AVX-512` output is checked via TCB, Z3 `QF_FP`, and our ISA interpreter rather than physical AVX-512 silicon. |
