# AGENTS.md -- `zero` Repository Engineering Guide

## Workspace Overview

`zero` (`v0.3.0`) is an 8-crate `#![forbid(unsafe_code)]` Rust workspace paired with Init-only Lean 4.36.0 proofs (`lean/`) and Z3 4.15.1 bitvector/floating-point/bisimulation translation validation (`crates/zero-tv`):

- `crates/zero-ir`: Typed RVSDG IR, `i128` reduced-product `ValueDomain` (`Interval x Congruence x PackedDbm x ShadowEpoch`), `AliasZoneMap`, `TrustBoundary`, `ProofTier`.
- `crates/zero-fe`: Fast kernel parser (`kernel_fe/`), canonical counted-loop quotient normalization + `WhyNotFe` diagnostics (`loop_norm/`), and `rustc --emit=mir` Galois-sound MIR bridge (`mir_bridge/`).
- `crates/zero-opt`: `PackedDbm` fixpoint solver (`fixpoint/`, incl. `audit_fast.rs` and sound `h0 <= h_final` initial-iteration fail-fast + nested-`Theta` cap in `widen.rs`), acyclic e-graph rewriting (`aegraph/`), unroll/strip-mine (`unroll/`), `0D -> 1D` `batch_lift_0d_to_1d`, pure structural monoid `Theta` classifier/strip-miner + `VecAlgebraKind` OOS algebra classification (`monoid_vec/`), executable `[opt_passes, classify]` commutator & OOS-algebra audit (`commutator/`), modular chordal SSA RA (`chordal_ra/`), `cold_spill.rs`, and `poc_synth.rs`.
- `crates/zero-asm`: 11-CPU `TargetCpu` profiles (`target/`), typed ISLE (`isle/`, `rule_basis_bytes() = 1128`, `CpuCostModel`), `batch_0d1d`, branchless monoid AVX2 lowering (`isle/monoid_avx2/`, 2-output-buffer `x86_64/simd.rs`), Goto `4x24` AVX2+FMA3 `SGEMM` (`isle/sgemm_avx2/`), 512-bit `0x62` EVEX `SGEMM` (`isle/sgemm_avx512/`, `x86_64/evex/`), and `x86_64` / `AArch64` / `WASM32` encoders.
- `crates/zero-tcb`: Fail-closed TCB (`13` source files, `7,774` LOC <= `8,500` budget) checking safety witnesses (`check_safety/`), SHA-256 Lean-locked rewrite axioms (`check_rewrites/`), and `RegMap` / `def_init` / VEX-EVEX (`vex.rs` incl. `vpor`/`vpmovmskb`/`vpshufb`/`vpaddd`/`popcnt` and `v.md == 3` at line `596`) / `scratch_bounds` / `scratch_frame` / ELF invariants (`check_lowering/`).
- `crates/zero-tv`: Real-byte x86-64 scalar, `0xC4` VEX AVX2, and `0x62` EVEX AVX-512 decoder + Z3 `QF_BV` / `QF_ABV` / `QF_FP` TV, symbolic `1`-vector-step == `W`-scalar-steps loop bisimulation (`bisim/`), frozen legacy differential fuzzer (`fuzz_rvsdg/`), and sibling pass-aware monoid fuzzer with online emitted-ELF bisimulation & 1-byte VEX-opcode mutation kills (`monoid_fuzz/`).
- `crates/zero-audit`: 7-way evidence-partitioned crate prover (`catalyze/`), RFC 6234 `.crate` + Kahn DAG auditor (`dep_graph/`), Zipf profiler (`zipf/`), async Mealy checker (`poll_mealy.rs`), and `PERF-04/05` + `u128`/`i128` fixed-point bit-width lint scanner (`lint/{mod,perf,width,width_eval,width_types}.rs`).
- `crates/zero-cli`: Unified CLI (`verify`, `compile`, `mir`, `check-tcb [--full-chain]`, `--scorecard`, `--corpus-funnel`, `--fuzz-monoid-tv`, `--commutator-audit`, `--catalyze`, `--deps`, `--audit-external`, `--zipf-profile`, `--perf`, `--fuzz-tv`, `--h2h-bench`, `--h2h-zipf [--strict-simd]`, `--h2h-soma-replay`, `--version`).

## Hard Engineering & Governance Invariants

1. **Zero Unsafe & Zero Warnings**: Every crate enforces `#![forbid(unsafe_code)]`, `RUSTFLAGS="-D warnings"`, `cargo fmt --all -- --check`, zero `#[allow(`, zero `.clamp(`, and pure 7-bit ASCII source and doc files.
2. **Modular Star-Topology Hygiene**: Keep `crates/*/src/**/*.rs < 40,960` bytes with `ripwire --clones = 0/0/0` (`dup_pct="0.0"`) across all `17` refactored/new module trees (`zero-opt/src/{aegraph,fixpoint,chordal_ra,monoid_vec,commutator}`, `zero-asm/src/{target,x86_64/evex,isle/sgemm_avx512,isle/monoid_avx2}`, `zero-fe/src/loop_norm`, `zero-tv/src/{bisim,monoid_fuzz}`, `zero-audit/src/{zipf,lint}`, `zero-cli/src/{h2h_zipf,h2h_soma,scorecard}`).
3. **Immutable Frozen Baseline & Sealed OOS Discipline**: Never modify `docs/BASELINE_V1_0.md` (`09edaba7...`), `crates/zero-tv/src/fuzz_rvsdg/{gen.rs,runner.rs}` (`ddcbf754...`, `0646b5fd...`), or `crates/zero-tcb/src/check_lowering/scratch_frame.rs` (`d0a3358d...`). Disqualify all `T_0` artifacts plus retired `Holdout_7`, `BLIND_OOS_SEED_7` (`0x8392BA970BBD060D`), `Holdout_8` (`ed25519-dalek-3.0.0`, `httparse-1.10.1`, `ipnet-2.12.2`, `ryu-1.0.23`, `smallvec-1.16.6`), `BLIND_OOS_SEED_8` (`0x815D78A6D147EBFF`), and `MONOID_OOS_SEED_1` (`0x23A8DBE596AF3B96`) as future OOS evidence; evaluate future rounds strictly on fresh unseen holdouts and OS CSPRNG seeds.
4. **Lean 4 Digest Lock & Hygiene**: `lean/ZeroAxioms.lean` (`91` pub / `99` tot, `a47509e8...`) and `lean/ZeroTcbSpec.lean` (`43` pub / `54` tot, `71aa249c...`) are Init-only (`lean4checker --fresh` exit `0`, zero `sorry`/`axiom`/`admit`/`native_decide`) and SHA-256 pinned in `crates/zero-tcb`. Run `cargo run -p zero-cli -- check-tcb` after any Lean or TCB edit.
5. **No Bypass Paths & Fail-Closed Scope**: All compilation flows through `zero_cli::compile_and_verify_function` (or `compile_and_verify_strip_mined`) and `zero_tcb::verify_all`. `zero` proves architectural memory/UB safety, NOT speculative-execution confidentiality (`Spectre` v1/v4 per `arXiv:1902.05178`: `B_inner == 0` / `H_spill == 0` reduce inner-loop Variant 1/stack Variant 4 surface, while cross-tenant confidentiality stays an OS/SOMA microVM boundary).
6. **Hardware, Anti-Goodhart & Boundary Honesty**: Run `--scorecard`, `--h2h-bench`, `--h2h-zipf [--strict-simd]`, and `--h2h-soma-replay` in `--release` on idle cores (`OPENBLAS_NUM_THREADS=1 taskset -c 0`). Always report both `raw_geomean_vs_rustc` and `winsorized_geomean_4x` (`cap = 4.0x`), `min_kernel_ratio`, fair early-exit SIMD `memchr_vs_simd_peer`, full-denominator SOMA corpus funnel (`8,422 -> 8,316 -> 7,345 -> 420 -> 0 -> 0`), the Zen 2 `vex.rs:596` `v.md == 3` physical ceiling (`0.876x` max on 1024B `nostd_utf8_ascii_scan`), and the OOS algebra boundary (`zero-opt` classifies `5/5` extended monoids while `zero-asm` currently lowers only the 4 AVX2 drawers; `is_avx2_lowerable() == false` for the 5 extended drawers, planned for `v0.4.0`). Native silicon measurements are Zen 2 (`avx2`) only.
7. **Proprietary IP Boundary**: Never add permissive `LICENSE` files or mix external compiler sources into this repository.

## Standard Verification Commands

```bash
lean lean/ZeroAxioms.lean && lean lean/ZeroTcbSpec.lean
cargo fmt --all -- --check
RUSTFLAGS="-D warnings" cargo check --workspace --tests
RUSTFLAGS="-D warnings" cargo test -p zero-tcb --test lean_spec_conformance
RUSTFLAGS="-D warnings" cargo test --release -p zero-cli --test w8_h2h_laws
cargo run -p zero-cli -- --version
cargo run -p zero-cli -- --deps . --format md
cargo run -p zero-cli -- check-tcb --full-chain --format md
OPENBLAS_NUM_THREADS=1 taskset -c 0 cargo run --release -p zero-cli -- --scorecard --corpus /tmp/soma-audit/crates --seed 0x5EED00305AFE0001 --count 40 --format json
OPENBLAS_NUM_THREADS=1 taskset -c 0 cargo run --release -p zero-cli -- --h2h-bench --format md
OPENBLAS_NUM_THREADS=1 taskset -c 0 cargo run --release -p zero-cli -- --h2h-zipf --strict-simd --format md
OPENBLAS_NUM_THREADS=1 taskset -c 0 cargo run --release -p zero-cli -- --h2h-soma-replay --format md
```

## Verified `v0.3.0` Snapshot (`[V030-FINAL-JUDGE-PASS]`, `AMD Ryzen 9 3900X`, Zen 2 CPU 0)

- **Gates 1 & 2**: `6/6` Gates PASS, `0` waivers, `339/339` workspace tests (`0` warnings), `17/17` dirs `0/0/0` clones, Lean `91/99` + `43/54` + `lean4checker --fresh` exit `0`; `zero 0.3.0`, `Crates: 8`, `Uncached Crates: 0`, `tcb_files=13 tcb_loc=7774/8500 bench_kernels=9 rule_basis_bytes=1128 forbidden=0 vex_opcode_checked=true`.
- `--scorecard --corpus /tmp/soma-audit/crates --seed 0x5EED00305AFE0001 --count 40 --format json`: `overall_pass=true`, `VERIFIED_MONOID_SUPPORT`:
  - `sq_bench`: `raw=2.7685x`, `winsorized_4x=1.6515x`, `memchr_vs_simd_peer=1.9098x`, `setup_ratio=0.4385` (`--h2h-zipf` / `--strict-simd`: `raw=2.781x`, `winsorized_4x=1.772x`, `strict-simd=1.6559x`, `memchr_vs_simd_peer=1.9476x`, `S_zero/S_rustc=0.4485`, `10/10 bit-exact-qfbv`, `0` spills, `B_inner==0` on 8/10 branchless kernels, `total_h_spill=0`).
  - `corpus_funnel`: `8422 -> 8316 -> 7345 -> 420 -> 0 -> 0` (`monotonic=true`).
  - `monoid_fuzz`: `26/26` online ELF bisim `UNSAT`, `26/26` VEX mutation kills; `commutator`: `0/21` defects, `5/5` OOS algebra, `4/4` non-assoc rejected.
  - `full_chain_tcb`: `structural_tcb_pass=true`, `5/5` TCB bisim, `dudect_constant_time_pass=true` (`|t|=0.0931/0.0682/0.6423 < 4.5` vs `memchr 347.0141`).
- `--h2h-bench` & `--h2h-soma-replay`: `29/29`, `0` spills, `max_err=0.00e0`, `4/4` OpenBLAS 1T wins (`126.31..128.93 GF/s`, `91.8%-94.0%` Peak, `1.033x-1.206x`); SOMA replay `8/8` (`706.7 us` `S_zero`, `210.5 us` TCB, `0` spills, `X86Exec == Function::eval`, `8/8` `S1 != S2`).
- **Gate 4 (`vex.rs` & `dnssec-prover-0.6.10`)**: `vex.rs --catalyze` `17.2-18.4 ms` (`<< 250 ms`, `conserved=true`, `0` spills); `dnssec-prover-0.6.10` `312/312` conserved, `0` `ShiftOverflow` FPs.
- **Gates 5A & 5B (now permanently retired)**: `Holdout_8` (`ed25519-dalek-3.0.0`, `httparse-1.10.1`, `ipnet-2.12.2`, `ryu-1.0.23`, `smallvec-1.16.6`) `5/5` exit `0`, `609/609` fns conserved (`510+99`), `334` TCB-compiled (`30` `native_elf`), `0` spills/panics/safety errors; `BLIND_OOS_SEED_8` (`0x815D78A6D147EBFF`, `N=1,000`): `compiled_ok=999`, `tcb_verified=934`, `z3_unsat=842` (`84.28%`/`90.15%`), `0` decode errors, `exec_parity_ok=934==tcb_verified`, `0` outliers, `25.8s`; `MONOID_OOS_SEED_1` (`0x23A8DBE596AF3B96`, `N=60`): `VERIFIED_MONOID_SUPPORT`, `39/60` (`p_sup=0.650000`), `39/39` ELF bisim `UNSAT`, `39/39` VEX mutation kills, `0` commutator defects, `0` outliers, `exec_parity_ok=57==compiled_ok`.
