# `zero` (`v0.4.47`) Usage, Best Practices & Core Engineering Ideology

This guide covers daily CLI workflows, production best practices for Rust / `.rt` / Cubical Agda codebases, and the architectural ideology behind `zero` that transfers directly to building full-stack verified web applications and white-label SaaS factories.

---

## 1. Quick Command Reference (`zero 0.4.47`)

| Workflow | Command | What It Does |
|---|---|---|
| **Cargo-Free Release Build** | `zero build --release --locked --offline` | Compiles workspaces directly with `rustc`, trim-paths by default (`--no-trim-paths` opt-out), `audit_binary_path_leaks` post-audit, Rust 1.101.0 `-C embed-metadata=no` auto-probe, Two-Key SVH early cutoff (`19.5%` faster than `cargo` on private library edits), automatic `agda.lock` check, live cyclic E-Graph + AVX2 splicing. |
| **Hardened Native Git CLI Fetch (`v0.4.42`)** | `src/cli/native_build/trim_meta.rs` | Validates native `git` fetch URLs fail-closed (blocking `ext::`, `fd::`, and leading `-` in URL authority/host before and after `@` and in SCP `user@host:rhs`). |
| **Proof-Carrying `#[optimize(...)]` (`v0.4.42`)** | `#[optimize(speed\|size\|none)]` | Enforces fail-closed optimization mode contracts (`src/fe/kernel_fe/opt_attr.rs`, `src/opt/`) with Z3 `QF_BV` `UNSAT` across all 3 modes, `rewrites(none) == 0`, and `code_len(size) <= code_len(speed)`. |
| **Wasm `wide-arithmetic` TV (`v0.4.42`)** | `src/asm/wasm32/wide_arith.rs` | Emits and validates `0xFC 0x13..=0x16` (`i64.add128`, `i64.sub128`, `i64.mul_wide_s`, `i64.mul_wide_u`) via raw-byte Z3 128-bit `QF_BV` + 146-byte `ZICF0001` (`Wasm32`) sealing. |
| **Allocation Capacity Auditor (`v0.4.42`)** | `src/audit/lint/alloc_audit.rs` | Static zero-reallocation and `Vec::into_boxed_slice()` capacity-discipline checks plus fail-closed `try_into_boxed_slice_no_realloc`. |
| **Cargo-Free Run / Test** | `zero run --release --bin <name> -- <args>` / `zero test --release -p <pkg>` | Runs binaries/tests with isolated `<target_dir>/zero-native/` output and zero Cargo lock contention. |
| **Strict / Portable Opt-Outs** | `zero build --dev --portable --fp-contract=strict` | Switches to debug mode, portable x86-64 ISA, or strict 0-ULP IEEE-754 floating-point order. |
| **First-Class Cubical Agda** | `zero agda <check\|eval\|extract\|lock\|compile\|saturate> <file.agda>` | Type-checks `--cubical --safe` Agda (`16.09 ms` warm cache), saturates expressions via the SSOT cyclic E-Graph, and compiles verified kernels directly to native targets (with mandatory 32-lane `verify_agx_single_axiom_parity` on `compile`/`saturate`). |
| **Executable ISA-Parametric Narrow Waist & Grid Fusion (`v0.4.47`)** | `rattle run --target agx <file.rs\|file.rt> --json` / `zero::opt::fuse_adjacent_grid_kernels` | Driven by one compile-time `IsaHwSpec` table across all 6 ISAs, executes `BranchlessSelect`, `TreeReduce`, and uniform-only `BarrierPrune` live on RVSDG (surfacing `gammas_flattened`, `barriers_pruned`, `trees_balanced`, `chosen_tile_width`), fuses 1-to-1 producer-consumer grid kernels (`2 -> 1` dispatch), and proves plain `.rs` 1-bit `popcnt` and 0.5-bit rank-2 factored `8 x 8` spinor kernels with `z3_icf == true` + 64-lane parity. |
| **Plain-Rust Auto-GPU Lift & Iterator Compilation (`v0.4.46`)** | `rattle run --target agx --uniforms alpha=2.5 --inputs 1,2,3,4 plain_saxpy.rs --json` / `rattle compile plain_iter.rs --target x86_64 --json` | Automatically proves unmodified plain-Rust data-parallel loops (`for i in 0..out.len()`, zero `gid_x` / zero `#![dialect(Rust)]`) safe via `AliasZoneMap`, lifts and runs them as Z3-proven AGX `.binarch` kernels (`--grid 37 --tg 32` safe tail masking), and lowers plain-Rust `.iter().zip(...).map(...).sum()`/`.fold()` + scientific `f32`/`f64` literals + `from_bits`/`to_bits`/`recip` with zero `HostEffect`. |
| **Standalone Rattle GPU Binary & Generic `.rs` Compiler (`v0.4.45`)** | `rattle compile <file.rs\|file.rt\|dir> [--target auto\|x86_64\|metal\|agx] [--fp-contract=strict\|tree-fma-bound] [--emit-elf\|--emit-agx]` / `rattle run <file.rt> [--target agx\|x86_64] [--uniforms k=v,...] [--inputs csv] [--json]` / `rattle build <crate_dir>` | Runs the live color-waist pass (strict bit-exact by default, opt-in FMA fusion, dead `SliceLen` `_zero_u` elimination, 31 GPU intrinsics including `floor_f32`/`ldexp_f32`/dynamic `simd_shuffle`) to compile generic plain `.rs` or standalone `.rt` programs to Z3-proven `x86-64` ELF64 or `MTLBinaryArchive` (`ZICF0001`) and execute GPU `.binarch` directly with zero Rust/ObjC host glue. |
| **8-Color Symplectic SIMD Optimality (`v0.4.44`)** | `rattle simd-opt <file.rt\|dir> [--isa all\|x86_64\|avx512\|arm64\|agx\|wasm32\|sbpf] [--emit-basin-agda <out.agda>] [--emit-basin-rattle <out.rt>] [--json]` | Runs 8-color RVSDG typing, exact skew-symmetric $\omega_{\mathcal{I}}$ + `AliasZoneMap` 4-level fractal-room vacuum Pareto search coupled to live multi-ISA Z3 oracles, certifies 16-word (`8 x 2`) SPACE basins with `512`-scaled Strang `8/7` + exact `i128` Householder/BRST repulsion, and emits inhabited `Agda 2.8.0 --cubical --safe --guardedness` proofs (`Basin16Cert` with `ballLeBase`). |
| **Seamless Rattle E2E Prove & Audit (`v0.4.43`)** | `zero rattle <file.rt\|file.agda\|dir>` (or `rattle <path>`) / `zero audit <file.rt>` / `zero verify <gpu.rt>` | Automatically proves and audits `.rt` (CPU x86-64 AVX2 or GPU AGX/Metal auto-detected) and `--cubical --safe --guardedness` `.agda` commuting squares E2E with live Z3-TV, `ZICF0001`, 64-lane multi-TG parity, `#![dialect(Rust)]`, zero `unsafe`, and `#![no_std]` lint checks. |
| **Full Cubical Agda <-> `.rt` <-> Metal (`v0.4.43`)** | `zero agda compile <file.agda> --target metal --emit-rattle out.rt --emit-agx out.agx --tv` | Lowers `--cubical --safe --guardedness` Agda (`BufR`/`BufRW`, `F32`, `if`, descending `foldN` / ascending `forLoop`, all 28 `GPU_TAG_*` intrinsics), emits strict `#![dialect(Rust)]` `.rt`, and proves `Path A == Path B` (`z3_icf == true` + 64-lane multi-TG `AgxDevice` parity). |
| **Full-Machine Raw AGX / Metal (`v0.4.43`)** | `zero compile\|verify <file.rt> --target agx\|metal\|metal-agx\|apple-m2-max-agx --emit-agx <out.agx\|.binarch\|.metal> --tv` | Compiles mixed scalar + buffer-backed grid/loop/branching/GPU-intrinsic `.rt` units (region-scoped liveness GPR recycling, all 18 `AGX_SR_*` SRs, all 28 `GPU_TAG_*` intrinsics) with raw-byte Z3 TV (`qf_abv` / `qf_aufbv_gpu_uf` / `qf_aufbv_fp_uf`), 146-byte `ZICF0001` sealing, and 64-lane multi-TG `AgxDevice::dispatch_binarch` parity. |
| **Agda Lock Verification** | `zero agda-sync --check` | Verifies all `23/23` locked Cubical Agda modules (`agda.lock`) + `130`-vector VEX fuzzer (`0` `.agdai` files left in repo). |
| **SOC 2 CC6/CC7/CC8 & Debt Gate** | `zero audit --soc2 [--maat-lint-js] [--emit-soc2-sql] [--publish-soc2]` / `--emit-debt-baseline` / `--no-ledger` | Runs symlink-safe SOC 2 CC6/CC7/CC8 compliance checks and debt-baseline ratcheting. |
| **Proof-Carrying Binary Audit** | `zero verify-icf <binary> [--source <src>] --json` | Verifies `146 B` `ZICF0001` certs across `ELF64`, `Wasm32`, `Mach-O ARM64`, `Metal ZMTL`, and AGX with exact target bijection. |
| **Full TCB & Constant-Time Audit** | `taskset -c 11 zero check-tcb --full-chain --format md` | Verifies frozen `src/tcb/` (`tcb_loc == 9,927`, `23` files, max `36,225 B < 40 KiB`), `lean_locks=8/8`, `agda_locks=23/23`, `online_elf_bisim=5/5`, and `dudect_ct_pass=true`. Standalone `zero-cli` verifies compile-time embedded Lean/TCB provenance strictly when `lean/` or `src/` report `ErrorKind::NotFound`. |
| **Whole-Repo Perf & Safety Lint** | `zero --perf src` / `zero --deps .` | Audits inner-loop `div`/`mod`, safety bounds, and lockfile dependency DAGs in milliseconds. |
| **Standalone Kernel Compile + Z3 TV** | `zero compile kernel.rs --frontend fast --emit-elf out.o --tv` | Emits `ET_REL` ELF64 (or `--emit-wasm`, `--emit-sbpf`, `--emit-agx`, `--emit-exec`) and validates raw emitted machine bytes with live Z3 `4.15.1`. |
| **Legacy Cargo Wrapper** | `zero cargo build --release` | Drop-in `RUSTC_WRAPPER` for `cargo bench` or custom Cargo subcommands. |

---

## 2. Production Best Practices

1. **Write Clean, Slice-Oriented Pure Kernels (Let `zero` Do the SIMD / GPU Lowering):**
   - Keep hot loops `#![forbid(unsafe_code)]`, operating over `&[T]` / `&mut [T]` slices with simple counted loops (`0..len` or `chunks_exact`).
   - Avoid runtime non-power-of-two `div`/`mod`, `Vec` allocations, or dynamic trait dispatch inside inner loops; run `zero --perf src` in CI to catch regressions in `< 50 ms`.
   - Do not hand-factor or micro-obfuscate pure `i64`/`u64` arithmetic inside `Theta` loops: `zero` runs its region-local cyclic Cubical E-Graph (`src/opt/egraph/region_pass.rs`) ahead of `aegraph` to collapse distributive/associative/bitwise trees automatically (`-40.0%` instructions and `1.868x` speedup on Zen 2).
   - For Apple M2 Max AGX kernels, keep scalar and buffer-backed `.rt` functions in one unit and validate with `--target agx --emit-agx <out.binarch> --tv`; on macOS hosts, dispatch emitted `.binarch` files via `tools/zero_agx_dispatch.m`.
2. **Isolate Build Artifacts & Enforce Zero Warnings:**
   - Always pass `CARGO_TARGET_DIR=/tmp/<lane>` (or `--target-dir`) when running parallel build/test lanes.
   - Compile with `RUSTFLAGS="-D warnings"` and keep every `.rs` module strictly `< 40,000` bytes (`OVER_40000_RS == 0`) so both humans and AI agents can inspect any module in one bounded read.
3. **Never Bypass Fail-Closed Verification in Shipping Builds:**
   - Keep `ZERO_WRAP_TV=strict` (default). If Z3 or the TCB rejects an optimization, `zero` falls back cleanly to stock `rustc` rather than emitting unverified bytes.
   - Treat `src/tcb/**` as read-only unless accompanied by updated Lean `4.36.0` + `lean4checker --fresh` proofs. Standalone embedded Lean/TCB fallback triggers only on `ErrorKind::NotFound`; never ignore tamper, partial-delete, broken-symlink, or `EACCES` failures.
4. **Verify Counterfactually, Never Synthetically:**
   - Every optimization, verifier, or security gate must carry an executable counterfactual test (`ON != OFF`, valid `UNSAT` vs 1-bit mutant `SAT`, clean input `Ok` vs tampered input `Err`, SplitMix64 `s1 != s2`).
   - Benchmark on pinned silicon (`taskset -c 11`, interleaved rounds, unmodified baseline `J_legacy` reported alongside `J_post`).

---

## 3. Core Engineering Ideology (Why `zero` Works -- and How It Generalizes to Full-Stack Apps)

Every speedup and security guarantee in `zero` comes from **five universal systems principles** that apply equally to compilers, databases, and full-stack web application platforms:

1. **Separate Immutable Non-Negotiables From the Composable Surface:**
   - In `zero`, the `9,927`-LOC TCB (`src/tcb/`) is frozen and non-negotiable; optimizers (`src/opt/`) and targets (`src/asm/`) are freely composable because they cannot bypass the TCB.
   - In a web/app platform, **security, auth, encryption, CSP, XSS immunity, SEO, accessibility, backups, and static byte budgets** belong in the frozen non-negotiable floor (inherited by default, impossible to weaken), while **UI components, brand tokens, content schemas, and workflows** live in a thin composable layer above it.
2. **Compile From One Declarative Spec (Narrow Waist -> Many Targets):**
   - `zero` lowers Rust, `.rt`, and Cubical Agda into one typed RVSDG intermediate representation and targets `x86-64`, `AArch64`, `Apple Metal 4`, `Wasm32`, and `sBPF v2` through one `FormalTargetIsa` waist.
   - Similarly, a web/app factory should compile one declarative implementation spec into BOTH a native Rust backend AND a minimal Safe-DOM frontend + white-label brand kit -- eliminating drift between backend routes, frontend types, and security policies.
3. **Zero Dependencies Equals Structural Economics:**
   - Zero external runtime dependencies eliminates supply-chain CVEs, `node_modules`/plugin bloat, cold-start latency, and per-tenant RAM waste.
   - A `~514 KiB` to `2 MiB` native binary + `28 KB` Safe-DOM UI runs at `10x-40x` higher density per bare-metal server than a `256 MiB` PHP-FPM/WordPress or Node/Next.js container.
4. **Quotient Caching Beats Brute-Force Rebuilding:**
   - Hashing semantic interfaces separately from private bodies (`Two-Key SVH early cutoff`) and pinning proofs by content hash (`agda.lock`) turns hour-scale pipelines into sub-second feedback loops (`4h -> 94.76 s` bootstrap, `7.9 s -> 16 ms` proof checks).
5. **Prove Harm Away (Hard Gate), Measure Taste Softly (Non-Blocking Mirror):**
   - Hard gates block only real invariants (memory safety, auth/XSS/CRIME security, byte ceilings, `0` warnings). Aesthetic and UX guidance runs as a fast, non-blocking mirror so teams iterate rapidly without bureaucratic friction.
