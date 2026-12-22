# `zero` (`v0.4.39`) Usage, Best Practices & Core Engineering Ideology

This guide covers daily CLI workflows, production best practices for Rust / `.rt` / Cubical Agda codebases, and the architectural ideology behind `zero` that transfers directly to building full-stack verified web applications and white-label SaaS factories.

---

## 1. Quick Command Reference (`zero 0.4.39`)

| Workflow | Command | What It Does |
|---|---|---|
| **Cargo-Free Release Build** | `zero build --release --locked --offline` | Compiles workspaces directly with `rustc`, Two-Key SVH early cutoff (`19.5%` faster than `cargo` on private library edits), automatic `agda.lock` check, live cyclic E-Graph + AVX2 splicing. |
| **Cargo-Free Run / Test** | `zero run --release --bin <name> -- <args>` / `zero test --release -p <pkg>` | Runs binaries/tests with isolated `<target_dir>/zero-native/` output and zero Cargo lock contention. |
| **Strict / Portable Opt-Outs** | `zero build --dev --portable --fp-contract=strict` | Switches to debug mode, portable x86-64 ISA, or strict 0-ULP IEEE-754 floating-point order. |
| **First-Class Cubical Agda** | `zero agda <check\|eval\|extract\|lock\|compile\|saturate> <file.agda>` | Type-checks `--cubical --safe` Agda (`16.09 ms` warm cache), saturates expressions via the SSOT cyclic E-Graph, and compiles verified kernels directly to native targets. |
| **Agda Lock Verification** | `zero agda-sync --check` | Verifies all `22/22` locked Cubical Agda modules (`agda.lock`) + `130`-vector VEX fuzzer (`0` `.agdai` files left in repo). |
| **Proof-Carrying Binary Audit** | `zero verify-icf <binary> [--source <src>] --json` | Verifies `146 B` `ZICF0001` certs across `ELF64`, `Wasm32`, `Mach-O ARM64`, and `Metal ZMTL` with exact target bijection. |
| **Full TCB & Constant-Time Audit** | `taskset -c 11 zero check-tcb --full-chain --format md` | Verifies frozen `src/tcb/` (`L_tcb == 9,927`), `8/8` Lean locks, `22/22` Agda locks, `5/5` online ELF bisimulation, and `dudect` Welch `|t| < 4.5`. |
| **Whole-Repo Perf & Safety Lint** | `zero --perf src` / `zero --deps .` | Audits inner-loop `div`/`mod`, safety bounds, and lockfile dependency DAGs in milliseconds (`0/0` findings on `zero`'s own `293,623` LOC). |
| **Standalone Kernel Compile + Z3 TV** | `zero compile kernel.rs --frontend fast --emit-elf out.o --tv` | Emits `ET_REL` ELF64 (or `--emit-wasm`, `--emit-sbpf`, `--emit-exec`) and validates raw emitted machine bytes with live Z3 `4.15.1`. |
| **Legacy Cargo Wrapper** | `zero cargo build --release` | Drop-in `RUSTC_WRAPPER` for `cargo bench` or custom Cargo subcommands. |

---

## 2. Production Best Practices

1. **Write Clean, Slice-Oriented Pure Kernels (Let `zero` Do the SIMD):**
   - Keep hot loops `#![forbid(unsafe_code)]`, operating over `&[T]` / `&mut [T]` slices with simple counted loops (`0..len` or `chunks_exact`).
   - Avoid runtime non-power-of-two `div`/`mod`, `Vec` allocations, or dynamic trait dispatch inside inner loops; run `zero --perf src` in CI to catch regressions in `< 50 ms`.
   - Do not hand-factor or micro-obfuscate pure `i64`/`u64` arithmetic inside `Theta` loops: `zero v0.4.39` runs its region-local cyclic Cubical E-Graph (`src/opt/egraph/region_pass.rs`) ahead of `aegraph` to collapse distributive/associative/bitwise trees automatically (`-40.0%` instructions and `1.868x` speedup on Zen 2).
2. **Isolate Build Artifacts & Enforce Zero Warnings:**
   - Always pass `CARGO_TARGET_DIR=/tmp/<lane>` (or `--target-dir`) when running parallel build/test lanes.
   - Compile with `RUSTFLAGS="-D warnings"` and keep every `.rs` module strictly `< 40,000` bytes (`OVER_40000_RS == 0`) so both humans and AI agents can inspect any module in one bounded read.
3. **Never Bypass Fail-Closed Verification in Shipping Builds:**
   - Keep `ZERO_WRAP_TV=strict` (default). If Z3 or the TCB rejects an optimization, `zero` falls back cleanly to stock `rustc` rather than emitting unverified bytes.
   - Treat `src/tcb/**` as read-only unless accompanied by updated Lean `4.36.0` + `lean4checker --fresh` proofs.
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
