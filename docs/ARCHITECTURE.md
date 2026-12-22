# `zero` (`v0.4.39`) Architecture Guide (Engineering Walkthrough)

`zero v0.4.39` is a unified single-crate (`#![forbid(unsafe_code)]`, `edition = "2024"`) proof-carrying compiler, first-class Cubical Agda toolchain, Beyond-DAG Cargo-free native builder, and multi-target translation validator. Every source file in `src/` stays strictly under `40,000` bytes (`OVER_40000_RS = 0`), compiles with `0` warnings under `RUSTFLAGS="-D warnings"`, and passes `zero --perf src` with `0` safety errors and `0` performance findings across `630` files (`293,623` LOC). All compiler stages exchange typed in-memory Rust structures (`RvsdgModule`, `SafetyWitness`, `RewriteTrace`, `RegMap`, `EquivWitness`, `TrustBoundary`, `ProofTier`, `ZicfCert`) without intermediate text serialization.

## Repository Map (`v0.4.39`)

| Path | Role | Key Modules |
|---|---|---|
| `src/fe/` | Rust MIR bridge (`rustc --emit=mir -C opt-level=0`), counted-loop normalization (`loop_norm/`), fast kernel frontend (`kernel_fe/`), and **First-Class Cubical Agda** (`agda/`) | `src/fe/agda/{mod,hygiene,driver,manifest,lower,quotient,saturate}.rs`, `src/fe/mir_bridge/`, `src/fe/{kernel_fe,loop_norm}/` |
| `src/ir/` | Typed RVSDG IR (`Gamma`, `Theta`, linear `MemToken`), `i128` reduced-product `ValueDomain`, `PackedDbm`, `AliasZoneMap`, `TrustBoundary`, `ProofTier` | `src/ir/{lib,witness,util}.rs`, `src/ir/{rvsdg,lattice,packed_dbm}/` |
| `src/opt/` | Fixpoint abstract interpreter (`fixpoint/`), **Live Region-Local Cyclic Cubical Path-Law E-Graph** (`egraph/{mod,rules,extract,region_pass}.rs`, wired live before `aegraph` in `src/opt/mod.rs`), acyclic e-graph (`aegraph/`), structural `monoid_vec/`, `commutator/`, `batch_lift.rs`, and `chordal_ra/` | `src/opt/egraph/{mod,rules,extract,region_pass}.rs`, `src/opt/{mod.rs,fixpoint,unroll,monoid_vec,commutator,aegraph,chordal_ra}/` |
| `src/asm/` | 11-CPU `TargetCpu` profiles, typed ISLE lowering (`1,128 B` basis), `0xC5`/`0xC4` VEX AVX2 + `0x62` EVEX AVX-512 SGEMM/monoids, and `ELF64`, `AArch64`, `Apple Metal 4`, `Wasm32`, and `sBPF v2` emitters | `src/asm/{target,isle,x86_64,aarch64,wasm32,sbpf}/` |
| `src/tcb/` | **Frozen fail-closed Trusted Computing Base** (`23` files, `L_tcb == 9,927` LOC, `+0` drift in `v0.4.38`): witness, def-init CFG, spill/frame bounds, zero-waiver VEX/EVEX (`vex.rs`), and ELF checks | `src/tcb/{mod.rs,check_safety/,check_lowering/,check_rewrites/}` |
| `src/tv/` | **Unified 4-ISA `FormalTargetIsa` narrow waist** (`formal_isa/`), live Z3 `4.15.1` `QF_BV`/`QF_ABV`/`QF_FP` byte-decoded TV (`x86_64`, `AArch64`, `Apple Metal 4`, `Wasm32`, `sBPF v2`), `146 B` `ZICF0001` certs (`icf_pipeline.rs`), `1`-vec == `W`-scalar bisimulation (`bisim/`), and `monoid_fuzz/` | `src/tv/formal_isa/{mod,adapters,x86_eval}.rs`, `src/tv/{icf_pipeline,aarch64_tv,wasm32_tv,sbpf_tv}.rs`, `src/tv/{bisim,monoid_fuzz,x86_decode,x86_bv}/` |
| `src/audit/` | 7-way evidence-partitioned crate prover (`catalyze/`), Kahn topological workspace resolver (`dep_graph/`), bit-width + perf linter (`lint/`), async Mealy checker (`poll_mealy.rs`), and Zipf profiler (`zipf/`) | `src/audit/{catalyze,dep_graph,lint,zipf}/`, `src/audit/{scanner,tissue,poll_mealy}.rs` |
| `src/cli/` | Unified CLI (`build`/`run`/`test` with **Two-Key SVH-Sound Early Cutoff**, `agda <check\|eval\|extract\|lock\|compile\|saturate>`, `agda-sync --check`, `verify-icf`, `check-tcb --full-chain`, `cargo`, `compile`, `--perf`, `--scorecard`, `--h2h-bench`) | `src/cli/native_build/{iface_lex,iface_quotient,cache,compile_waves,plan,unify}.rs`, `src/cli/{agda_cli,agda_sync,cargo_wrap,closed_loop,scorecard}/` |
| `rattle_lang/` | Maintained native `.rt` compiler core with Kahn + LPT critical-path scheduler (`4h -> 94.76 s` 2-stage fixed-point bootstrap, `29.52 s` per 209-crate stage, `513.9 KiB` static-PIE binary, 6 targets) | `rattle_lang/` |
| `agda/` & `agda.lock` | **`22/22` `--cubical --safe` Cubical Agda `2.8.0` modules** pinned by declarative `agda.lock` + constant-time `ct_eq_bytes` SHA-256 (`17 ms` warm cache = `465x`, `0` `.agdai` left in tree) | `agda/ZeroAgdaFirstClassQuotient.agda`, `agda/ZeroBeyondDagFlywheel.agda`, `agda/ZeroMultiTargetIsCompiledFrom.agda`, `agda/ZeroArm64MetalMachine.agda`, `agda/ZeroWasm32Machine.agda`, `agda.lock` |
| `lean/` | Init-only Lean `4.36.0` specifications (`0` `sorry`/`axiom`/`admit`/`native_decide`, `8/8` SHA-256 locked in `src/tcb/`, `lean4checker --fresh` exit `0`) | `lean/ZeroAxioms.lean`, `lean/ZeroTcbSpec.lean`, `lean/ZeroPhiMasterSpec.lean`, `lean/ZeroQdrantFpSpec.lean` |

---

## Core Architectural Invariants (`v0.4.38`)

1. **First-Class Cubical Agda & Fail-Closed Extraction (`src/fe/agda/`, `agda.lock`):**
   - `zero agda check|eval|extract|lock|compile|saturate` executes `--cubical --safe` Agda modules with content-addressed warm caching (`7,897 ms -> 17 ms` = `465x`), leaving `0` `.agdai` files in the repository.
   - Declarative `# zero-agda-extract v1` manifests enforce canonical symlink root containment (`resolve_contained_existing` / `resolve_contained_output`, closing `DOM-PATH-TRAV-01`) and constant-time SHA-256 verification (`ct_eq_bytes`), tested in `tests/agda_self_lock_test.rs` (`4/4` PASS).
2. **Beyond-DAG Two-Key SVH-Sound Early Cutoff (`src/cli/native_build/`):**
   - `iface_lex.rs` and `iface_quotient.rs` hash the public Rust item interface separately from private function bodies (`dep_mode` + `dep_svh_key` + `compute_svh_link_needed`).
   - Private body changes skip downstream library recompilation (`early_cutoff_hits = 1`), while binary dependents still relink cleanly whenever the upstream crate SVH changes (`0` `E0460` mismatch), tested in `tests/native_build_early_cutoff_test.rs` (`2/2` PASS).
3. **Cyclic Cubical Path-Law E-Graph (`src/opt/egraph/`):**
   - Saturates `23` modular `u64` ($\mathbb{Z}/2^{64}\mathbb{Z}$) algebraic identities concurrently with branch-safe `Select(cond != 0)` rewrites and CSE DAG extraction with cycle rejection.
   - Reduces `agdaUnoptPoly` AST cost from `16` to `6` (`-62.5%`, `6,085` merges) while remaining strictly untrusted until cleared by `src/tcb/` and live Z3 `QF_BV` (`tests/opt_cubical_egraph_test.rs`, `4/4` PASS).
4. **Unified 4-ISA `FormalTargetIsa` Narrow Waist (`src/tv/formal_isa/`):**
   - `X86_64Avx2Isa`, `Arm64NeonIsa`, `AppleMetal4Isa`, and `Wasm32SimdIsa` implement one `FormalTargetIsa` trait driven by `certify_function_on_isa<T>`, emitting live Z3 `4.15.1` `QF_BV` `unsat` witnesses and `146 B` `ZICF0001` certificates with tamper, single-bit mutation, and cross-ISA knockouts (`tests/formal_target_isa_test.rs`, `2/2` PASS).
5. **Immutable Trusted Computing Base (`src/tcb/`):**
   - `src/tcb/` remains frozen at `23` files / `9,927` LOC (`+0` drift), verified by `zero check-tcb --full-chain` (`8/8` Lean locks, `22/22` Agda locks, `5/5` online ELF bisimulation, `dudect_ct_pass = true`).
