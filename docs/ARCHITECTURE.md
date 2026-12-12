# `zero` (`v0.4.23`) Architecture Guide

`zero` is a pure-Rust (`#![forbid(unsafe_code)]`) Cargo co-compiler targeting x86-64 CPUs (scalar GPR, 128-bit XMM, 256-bit AVX2+FMA3, and 512-bit AVX-512 EVEX). We split the compiler into an untrusted frontend, optimizer, and machine-code emitter (`src/fe/`, `src/opt/`, `src/asm/`) followed by a 9,597-line checker (`src/tcb/`, 22 files) backed by Lean `4.36.0` specs (`lean/`) and a live Z3 `4.15.x` binary decoder (`src/tv/`).

---

## 1. Repository Layout

```text
zero/
|-- lean/                   10 Init-only Lean 4.36.0 formal specifications (0 sorry/axiom)
|-- src/
|   |-- fe/                 Fast Rust kernel frontend, counted-loop normalization, MIR bridge
|   |-- ir/                 Structured loop/branch IR, linear memory tokens, i128 ranges
|   |-- opt/                Range solver, acyclic e-graphs, SIMD vectorizer, register allocator
|   |-- asm/                11-CPU Zen/Xeon cost tables, AVX2/EVEX/ELF64/AArch64/WASM32 emitters
|   |-- tcb/                9,597-LOC checker (bounds, rewrites, register maps, VEX/EVEX)
|   |-- tv/                 Emitted-byte x86-64/VEX/EVEX decoder and Z3 QF_BV/QF_FP verifier
|   |-- audit/              Crate-wide static scan (--catalyze), Cargo.lock DAG (--deps), lints
|   `-- cli/                Unified CLI, drop-in `zero cargo` RUSTC_WRAPPER, benchmarks
`-- tests/                  Unit, Lean conformance, Z3 binary check, and hardware parity suites
```

---

## 2. Compilation & Checking Pipeline

### Stage 1: Cargo Wrapping & MIR Parsing (`src/fe/`, `src/cli/cargo_wrap/`)
- **Drop-In `zero cargo` (`RUSTC_WRAPPER`):** Intercepts `rustc` calls for `bin`, `lib`, `rlib`, `cdylib`, and `dylib` crates with no `build.rs` scripts or source edits. Matching hot loops compile into static `ET_REL` ELF64 objects, pass all `src/tcb/` and Z3 checks, and link with `5`-byte PC-relative `rel32` calls (`0` GOT/PLT overhead, Full RELRO `BIND_NOW`).
- **MIR & Fast Frontends (`src/fe/`):** Parses Rust source or `rustc --emit=mir -C opt-level=0` into a structured IR with explicit `Op::HostEffect` boundaries separating pure numeric loops from host calls and I/O.

### Stage 2: Structured IR & Range Analysis (`src/ir/`, `src/opt/fixpoint/`)
- **Loops, Branches & Slices:** Parses Rust `if`/`else` blocks, counted loops, memory tokens (`MemToken`), and read-only vs mutable slice tags (`AliasZoneMap` with `ReadOnly`, `MutNoAlias`, and `LookupTable`) into structured IR.
- **128-Bit Range & Bounds Analysis:** Tracks integer intervals, bit congruences, and difference-bound matrices in `i128` arithmetic to verify array indices, shift counts, non-zero divisors, and definite initialization without overflow.

### Stage 3: Optimization, Vectorization & Register Allocation (`src/opt/`)
- **Acyclic E-Graphs (`aegraph/`):** Runs integer division-by-constant (Barrett), bit-mask folding, and dead-branch cleanup while recording a step-by-step `RewriteTrace` for the checker.
- **Dataflow SIMD Vectorizer (`monoid_vec/`):** Recognizes reductions, byte-predicate scans, 16-entry LUT maps, and two-slice kernels (`dot`, `euclid`, `cosine`, `xor_popcnt`) strictly from IR dataflow rather than function or crate names.
- **4-Tier Register Allocator (`storage_lattice/`, `chordal_ra/`):** Allocates physical GPR and YMM/ZMM registers directly on SSA interference graphs with zero hot-loop spills (`H_spill == 0`) and keeps scratch vectors in `ymm0..ymm7` to use shorter 2-byte `0xC5` VEX encodings.

### Stage 4: CPU-Tuned Machine Code Emission (`src/asm/`)
- **x86-64 CPU Tables:** Added cost tables for AMD Zen 1..5 and Intel Skylake..Granite Rapids covering decode width, L1I cache size, load/FMA ports, `32`-byte loop alignment, and 1-byte `disp8` offsets.
- **Direct ELF64 Emitters (`x86_64/`):** Emits `ELF64` AVX2 and AVX-512 machine bytes directly in Rust without LLVM or `gas`, including `149 B` batched load/sub/FMA loops, `Direct4x32` byte loops, 16B XMM short-slice fast paths, shrink-wrapped cold tails, and `4x24` AVX2 / 512-bit EVEX SGEMM.
- **Float Rounding Modes:** Default builds keep exact `0`-ULP IEEE-754 order; passing `--fp-contract=tree-fma-bound` enables `8`-accumulator tree-FMA reductions checked against `lean/ZeroQdrantFpSpec.lean`.

### Stage 5: Independent Checker, Lean 4 Specs & Z3 Byte Verification (`src/tcb/`, `src/tv/`, `lean/`)
- **Independent Checker (`src/tcb/`, `9,597` LOC):** Re-checks bounds, rewrite traces, register assignments, definite initialization, stack sizes, VEX/EVEX instruction bytes, and ELF layout. If anything fails, `zero` rejects the kernel and `zero cargo` compiles the original function with `rustc`.
- **Lean `4.36.0` Specs (`lean/`):** Contains `10` standalone Init-only Lean files checked with `leanchecker --fresh` covering rewrite rules, checker logic, `HostEffect` barriers, VEX memory operands, bailout guards, spill bounds, 4-tier register allocation, short-slice cutoffs, and Higham tree-FMA bounds. We pin `8` core Lean files by SHA-256 inside `src/tcb/` and re-check them on every `zero check-tcb --full-chain` run.
- **Z3 `4.15.x` Binary Checker (`src/tv/`):** Reads the generated `ELF64` machine bytes back into Z3 `QF_BV` / `QF_ABV` / `QF_FP` queries and checks that one SIMD loop step matches `W` scalar steps to catch single-bit encoding bugs.

---

## 3. Scope & Known Limits

| Layer | How It Is Checked | Known Limit |
|---|---|---|
| **Checker & Lean Specs** | `10` Init-only Lean `4.36.0` files (`leanchecker --fresh`), `8` SHA-256 pinned in `src/tcb/` (`9,597` LOC) | Rust `src/tcb/` is tested against the Lean files rather than auto-extracted from Lean. |
| **Emitted Machine Code** | Z3 `4.15.x` `QF_BV`/`QF_FP` binary decode and loop-step check | Covers x86-64 scalar, `0xC5`/`0xC4` VEX, and `0x62` EVEX; `AArch64` and `WASM32` emitters are not yet wired into Z3 byte decoding. |
| **Float Contraction** | Exact `0`-ULP default; opt-in `--fp-contract=tree-fma-bound` + Higham model in `ZeroQdrantFpSpec.lean` | `ZeroQdrantFpSpec.lean` models Higham FMA rounding bounds with correspondence tests rather than bit-level machine-code FMA rounding. |
| **Memory & Timing** | Bounds, initialization, and alias checks plus `dudect` Welch `|t| < 4.5` constant-time probes | Assumes caller honors `&mut` non-aliasing and covers architectural UB and timing checks, not speculative execution (`Spectre` v1/v4). |
| **Hardware Tested** | Physical Linux x86-64 AMD Zen 2 (`AVX2+FMA+BMI2`) benchmarks | `AVX-512` output is checked via TCB, Z3 `QF_FP`, and our ISA interpreter rather than physical AVX-512 silicon. |
