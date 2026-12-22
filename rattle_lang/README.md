# BlindLabs Rattle Language Core (`zero/rattle_lang`)

Copyright 2026 BlindLabs. All Rights Reserved.

Anthropic's upstream `rattle` repository is explicitly archived/unmaintained. BlindLabs maintains and evolves the `.rt` (`#![dialect(Rust)]`) proof-carrying language dialect directly inside `blindlabs-ai/zero` with **zero external crates**, **zero Bazel/JVM dependency**, and **6 native hardware targets**.

## Zero-Dependency Replacement Matrix (Replacing 100% of Upstream Rattle's Dependencies)

| Upstream Rattle Dependency | BlindLabs `zero` Replacement | Capability Gain |
| --- | --- | --- |
| **Bazel 9.x (JVM + Starlark)** | `zero build` native Kahn+LPT DAG (`src/cli/native_build/`) | Zero JVM/Starlark; natively stages multi-file `.rt` trees (`src/fe/rattle.rs`) and builds across 6 targets. |
| **`mimalloc` (C allocator)** | Pure zero-dep Rust/Rattle slab/arena (`exec_core::SlabScheduler`) | Zero `musl-gcc` / C FFI dependency; `#![forbid(unsafe_code)]`. |
| **`serde_json`** | Zero-dep manifest/JSON parser (`zero/src/cli`) | Zero external crates; `513.9 KiB` `static-pie` CLI footprint. |
| **`num-bigint`** | Exact modular `u64`/`u128` + Z3 `4.15.1` `QF_BV` TV + Cubical Agda (`--cubical --safe`) | Proves actual emitted x86-64 AVX2/FMA, ARM64 NEON, Mach-O, Wasm32, and sBPF machine code. |
| **`x86_64-linux-musl` only** | 6 native targets in `zero compile --target ...` | `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl`, `aarch64-apple-darwin` (Mach-O), `wasm32-unknown-unknown`, `x86_64-unknown-none`, `aarch64-unknown-none` (auto `#![no_std]` swap). |
| **Serial `bootstrap/steps.sh`** | `tools/rattle_symplectic_bootstrap.py` (Fused `--codegen-output *.rtc` + Kahn + LPT) | `3.91x` faster 209-crate `-O3` stage (`115.44 s -> 29.52 s`), `94.76 s` 2-stage `111.87 MB` Ouroboros fixed point (`209/209` bit-identical). |

## Unified `.rt` Workflow (Inside Any BlindLabs Rust / `#![no_std]` / BlindOS Repo)

- Write pure, `#![forbid(unsafe_code)]` cores in `.rt` (`#![dialect(Rust)]` on line 1, `< 40,960 B` per file).
- Set `[lib] path = "src/lib.rt"` in `Cargo.toml`.
- Compile natively with `zero`:
  - Host + Z3-verified AVX2 lifting: `zero build --release`
  - Static perf & safety audit on `.rt` trees: `zero --perf src/`
  - Cross-target / Wasm32 / macOS / BlindOS bare-metal:
    - `zero compile src/lib.rt --target aarch64-apple-darwin --emit-elf out.o`
    - `zero compile src/lib.rt --target wasm32-unknown-unknown --emit-wasm out.wasm`
    - `zero compile src/lib.rt --target aarch64-unknown-none --emit-elf out.o`
- Prove algebraic/memory laws in Cubical Agda (`--cubical --safe` under `agda/`) and pure `std.*` AnTT (`specs/*.antt`, `proofs/*.antt`).
