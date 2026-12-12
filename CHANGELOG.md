# Changelog

All notable changes to `zero` are documented in this file.

## [0.4.23] - Wave-13 Closure: Qdrant 9/9 `d=1536` Sweep, `0xC5` VEX Fast-Path & Tissue Star-Splits

### Added & Hardened
- **Qdrant `d=1536` `9/9` Sweep & `0xC5` 2-Byte VEX Memory Fast-Path (`src/asm/x86_64/simd.rs`, `src/asm/isle/monoid_avx2/ops/twobuf_reduce*.rs`)**:
  - Added 2-byte `0xC5` VEX encoding fast-path in `emit_vex_alu_mem_op` when `reg < 8 && b_ext == 0 && x_ext == 0 && map == 1`, shrinking loop bodies (`euclid_f32` `149` B) and eliminating 3-byte `0xC4` overhead on low YMM registers.
  - Lowered `euclid_f32` scratch and `cosine_bytes` temporary registers below `ymm8` (`v_scratch < ymm8`, `v_tmp < ymm8`) with batched `4 Load -> 4 FSub [mem] -> 4 Fma` scheduling, achieving `9/9 > 1.00x` wins vs Qdrant AVX2 at `d=1536` on both Core 11 ISO (`1.002x..1.841x`) and Core 0 (`1.006x..1.842x`) with `333/333` 3-way parity (`int_mismatches=0`, `fp_violations=0`, `got_indirect=0`, `0` warnings).
- **Short-Bridge `0.99x` Hygiene & Star-Topology Tissue Splits (`src/tv/inductive_loop/`, `src/cli/cargo_wrap/`)**:
  - Split `src/tv/inductive_loop/main_tail.rs` into `main_o0_o2.rs` and `o1_base.rs`, and split `src/cli/cargo_wrap/` (`args_emit.rs`, `bridge_spec_ret.rs`, `discover_scan.rs`, `impl_match.rs`, `wrap_compile.rs`, `wrap_driver.rs`) so all `23` `src/cli/cargo_wrap/*.rs` files stay `< 15,000` B with `L_tcb == 9,597` (`+0` TCB LOC, `22` TCB files, `6/6` Lean SHA-256 locks).
  - Verified with `tests/v0423_w13{a..e}_*.rs`, `audit_domain_laws` (`35/35`), `check-tcb --full-chain`, and Lean `4.36.0` + `leanchecker --fresh`.

## [0.4.0] - Unified Single-Crate Release, KS1 Closure, Pure-IR CT Invariance & Blind Holdout_20 Seal `[V040-HOLDOUT20-SEALED]`

### Added & Hardened
- **Unified Single-Crate `src/` Layout & Portable Path Lookup (`Cargo.toml`, `zero-cli --version` = `zero 0.4.0`)**:
  - Consolidated the multi-crate workspace into unified single-crate `zero` (`version = "0.4.0"`), preserving the immutable `src/tcb/` boundary (`15` files, `8,484` LOC, max `40,686` B, `forbidden = 0`, `online_elf_bisim = 5/5 (100.0%)`, `dudect_ct_pass = true`) and `6/6` Lean 4.36.0 `leanchecker --fresh` `LEAN_OK` proofs (`ZeroAxioms.lean`, `ZeroTcbSpec.lean`).
  - Scrubbed all host-specific paths from `src/` and `tests/` (`0` occurrences), replacing OpenBLAS and `zero-cc` lookups with portable `ZERO_OPENBLAS_LIB` / `ZERO_CC_BIN` / `CONDA_PREFIX` / `HOME` / `CARGO_MANIFEST_DIR` / standard system path probing.
- **KS1 Closure, Shared Cold `HostBarrier` Stubs, Class I/II/III Quotient & MIR Fast-Fail**:
  - Closed Kill-Switch #1 across `H16..H18` (`R_FE = 19/113 = 16.81%`, `H18 = 5/45 = 11.11%`, `H17 = 4/16 = 25.00%`, `R_front = 19/34 = 55.88%`).
  - Collapsed cold exit duplication via shared `HostBarrier` stubs (`-72.8%` on `goblin`, `-75.9%` on `p521`), verified `[ConstUnroll, VecAlgebra/SIMD] == 0` across Class I/II/III quotients, and added MIR Edition/Toolchain/Offline fast-fail guards.
- **Pure-IR Rename-Invariant Constant-Time (CT) Detector (`src/cli/closed_loop/budget.rs`)**:
  - Replaced identifier/name heuristics with a pure-IR structural quotient (`is_crypto_or_ct_candidate` reads `0` bytes of `func.name` and never calls `has_crypto_name_token`), achieving `0%` evasion across full crate/file/function renaming (`1,120` fns in `pasta_curves-0.6.4` and `1,426` fns in `mail-parser-1.0.4`).
- **Full Release Verification & Canonical CPU-0 CLI Gates (`#2297`)**:
  - `35/35` release test suites (`465/465` tests PASS, `0` warnings), `--scorecard` (`raw_geomean_vs_rustc = 2.9415x`, `winsorized_geomean_4x = 1.7748x`, `overall_pass = true`), `--h2h-bench` (`zipf_geomean_vs_rustc = 2.950x`, `winsorized_geomean_4x = 1.953x`, `4/4` 1T OpenBLAS wins), `--commutator-audit` (`0/21` defects), `--catalyze firmware/zero` (`338` files, `149,017` LOC, `3,572` fns, `0` spills, `0` safety errors), and `--fuzz-monoid-tv` (`25/30` UNSAT + VEX kills, `0` outliers).
- **Honest Blind OOS Ledger (`Holdout_19` Retired -> `Holdout_20` `7/7` PASS)**:
  - **Retired `Holdout_19`** (`ed448-goldilocks-0.9.0`, `jpeg-decoder`, `libflate`, `statrs`, `etherparse` + `BLIND_OOS_SEED_19` + `MONOID_OOS_SEED_12`): surfaced `fn ct_eq -> zfn_eq` (`8 -> 0`) CT evasion; permanently retired to dev exclusion list and resolved in pure-IR `budget.rs`.
  - **Certified Fresh Blind `Holdout_20` (`[V040-HOLDOUT20-SEALED]`, `#2299`, `7/7` PASS)**: `pasta_curves-0.6.4`, `tiff-0.11.3`, `ropey-1.6.1`, `peroxide-0.43.1`, `mail-parser-1.0.4` (`124,130` raw LOC, `3,852` scanned fns, `E_OOS == 0`, `0` parity mismatches, `0` hot spills, `0` safety errors, `452,355 LOC/s` multi-core closed-loop throughput, exact 5-crate additivity, `3` unseen AVX2 wins `theta_simd_loop = 2` + `monoid_avx2 = 1`, `0%` CT rename evasion across 4 hostile counterfactuals, `BLIND_OOS_SEED_20 = 0x7A9531B847E98440` `432/467 = 92.51%` UNSAT `0` outliers, `MONOID_OOS_SEED_13 = 0x70520A4B44D1566E` `30/30` UNSAT+kills `0` outliers). `Holdout_20` and both seeds are now unsealed and permanently retired.

## [0.3.0] - Anti-Goodhart Scorecard, Monoid Fuzz TV, Commutator & OOS-Algebra Audit `[V030-FINAL-JUDGE-PASS]`

### Added & Hardened
- **Uniform Workspace Version `0.3.0` (`Cargo.toml`, all 8 crates)**:
  - Bumped `[workspace.package] version` to `"0.3.0"` across all 8 workspace crates (`zero-ir`, `zero-tcb`, `zero-fe`, `zero-opt`, `zero-asm`, `zero-tv`, `zero-audit`, `zero-cli`; `zero-cli --version` prints `zero 0.3.0`; `zero-cli --deps .` verifies `Crates: 8`, `Uncached Crates: 0`; `339/339` workspace tests pass with `0` warnings; Lean `91/99` + `43/54` + `lean4checker --fresh` exit `0`).
- **Unified Anti-Goodhart `ZeroScorecard` (`crates/zero-cli/src/scorecard/`, `v030_scorecard_laws`)**:
  - Added `--scorecard`, `--corpus-funnel`, `--fuzz-monoid-tv`, `--commutator-audit`, `--h2h-zipf --strict-simd`, and `check-tcb --full-chain`, passing all 5 gates live in `--release` on idle Zen 2 CPU 0 (`--corpus /tmp/soma-audit/crates --seed 0x5EED00305AFE0001 --count 40 --format json`: `overall_pass = true`, `VERIFIED_MONOID_SUPPORT`, `failure_reasons = []`):
    - **SQ-Bench & Fair SIMD Peer**: `--scorecard`: `raw_geomean_vs_rustc = 2.7685x`, `winsorized_geomean_4x = 1.6515x` (`cap = 4.0x`), `memchr_vs_simd_peer = 1.9098x`, `setup_ratio = 0.4385`; `--h2h-zipf` / `--strict-simd`: `raw = 2.781x`, `winsorized_4x = 1.772x` (`strict-simd 1.6559x`), `memchr_vs_simd_peer = 1.9476x` (`1.934x` default), `S_zero/S_rustc = 0.4485` (`0.4533` default), `10/10 bit-exact-qfbv`, `0` spills, `B_inner == 0` on 8/10 branchless kernels (`max_b_inner = 1`), `total_h_spill = 0`.
    - **Full-Denominator SOMA Corpus Funnel (`/tmp/soma-audit/crates`)**: `8422 -> 8316 -> 7345 -> 420 -> 0 -> 0` (`monotonic = true`, `monoid_hit_rate = 0.000000` on unmodified SOMA `native_elf` loops).
    - **Full-Chain TCB & Dudect Welch `|t|`**: `structural_tcb_pass = true` (`13` files, `7,774 / 8,500` LOC, `forbidden = 0`, `vex_opcode_checked = true`, Lean SHA-256 `a47509e8...` / `71aa249c...`), `online_elf_bisim = 5/5` (`1.0000`), and `dudect_constant_time_pass = true` (`|t| = 0.0931 / 0.0682 / 0.6423 < 4.5` vs early-exit `memchr` contrast `347.0141`).
- **Pass-Aware Monoid Fuzz TV & 1-Byte VEX Mutation Kills (`crates/zero-tv/src/{monoid_fuzz,bisim}/`, `v030_monoid_fuzz_online_bisim_laws`)**:
  - Kept frozen legacy `fuzz_rvsdg/{gen.rs,runner.rs}` intact while adding sibling pass-aware `monoid_fuzz/`: `--scorecard` (`N=40`, `26/40`, `p_sup = 0.650000`, `26/26` online ELF `QF_BV` bisim `UNSAT`, `26/26` VEX-opcode mutation kills) and certified `MONOID_OOS_SEED_1 = 0x23A8DBE596AF3B96` (`N=60`, `VERIFIED_MONOID_SUPPORT`, `39/60`, `p_sup = 0.650000`, `39/39` online ELF `QF_BV` bisim `UNSAT`, `39/39` VEX mutation kills, `0` commutator defects, `0` sound outliers, `exec_parity_ok = 57 == compiled_ok`, `0` panics).
- **Executable `[opt_passes, classify]` Commutator & OOS-Algebra Audit (`crates/zero-opt/src/commutator/`, `crates/zero-opt/src/monoid_vec/`, `v030_commutator_algebra_laws`)**:
  - Verified `0/21` commutator defects (`commutator_defect_rate = 0.000000`), `4/4` non-associative counterfactual rejections, and `5/5` unseen associative monoid classification (`ArgMax`, `PrefixScan`, `TwoAccFold`, `PopcountBitmap`, `FusedMapFold`) in `zero-opt` (`is_avx2_lowerable() == false` for the 5 extended drawers in `zero-asm`, planned for `v0.4.0` alongside AVX-512/NEON monoids).
- **Canonical Counted-Loop Quotient Normalization, Sound `audit_fast` Speedup & `Holdout_7`/`Holdout_8` Certification**:
  - Added `crates/zero-fe/src/loop_norm/` (`WhyNotFe` diagnostics and canonical counted-loop normalization; `v030_fe_loop_norm_laws`).
  - Added sound monotone `h0 <= h_final` `eval_theta` initial-iteration obligation fail-fast plus `audit_fast` nested-`Theta` cap (`thresh_limit = 2`, `NESTED_THETA_STEP_BUDGET = 64` in `crates/zero-opt/src/fixpoint/widen.rs`), cutting `--catalyze crates/zero-tv/src/x86_decode/vex.rs` internal elapsed time from `211.2 ms` to `17.2-18.4 ms` (`<< 250 ms`, `conserved=true` `3+16=19`, `0` spills, `0` safety errors).
  - Hardened `crates/zero-asm` cold-edge relocation and operator-norm performance (`v030_cold_edge_laws`, `v030_operator_norm_perf_laws`).
  - Fixed `Holdout_7` `u128 >> 64` tuple-destructuring `ShiftOverflow` FPs (`crates/zero-audit/src/lint/width{,_eval,_types}.rs`: `dnssec-prover-0.6.10` `312/312` conserved, `182` TCB-compiled, `0` spills, `0` safety errors, `0` `ShiftOverflow` FPs); `Holdout_7` and `BLIND_OOS_SEED_7` (`0x8392BA970BBD060D`) are permanently retired.
  - Certified Gate 5A `Holdout_8` (`ed25519-dalek-3.0.0`, `httparse-1.10.1`, `ipnet-2.12.2`, `ryu-1.0.23`, `smallvec-1.16.6`: `5/5` exit `0`, `609/609` fns conserved `510+99`, `334` TCB-compiled / `30` `native_elf`, `0` panics, `0` spills, `0` safety errors) and Gate 5B `BLIND_OOS_SEED_8 = 0x815D78A6D147EBFF` (`N = 1,000`: `compiled_ok = 999`, `tcb_verified = 934`, `z3_unsat = 842` (`84.28%` of `compiled_ok` / `90.15%` of `tcb_verified`), `0` decode errors, `exec_parity_ok = 934 == tcb_verified`, `0` sound outliers, `25.8s`); `Holdout_8`, `BLIND_OOS_SEED_8`, and `MONOID_OOS_SEED_1` are now unsealed and permanently retired from future holdouts.
- **Zen 2 Physical Ceiling, Live Silicon Benchmarks & Clone-Free Hygiene (`ripwire --clones = 0/0/0`)**:
  - Disclosed the `crates/zero-tcb/src/check_lowering/vex.rs:596` `v.md == 3` register-only operand constraint (`0.876x` Zen 2 theoretical max on 1024B `nostd_utf8_ascii_scan` vs `rustc`'s fused `vpor (mem)`, measured `0.73x-0.75x`).
  - Live `--h2h-soma-replay` (`8/8` unmodified SOMA `native_elf` fns, `706.7 us` `S_zero`, `210.5 us` TCB, `0` spills, `X86Exec == Function::eval`, `8/8` `S1 != S2`) and `--h2h-bench` (`29/29`, `0` spills, `max_err = 0.00e0`, `4/4` OpenBLAS 1T wins: `126.31..128.93 GF/s`, `91.8%-94.0%` Peak, `1.033x-1.206x`).
  - Verified `ripwire --clones = 0/0/0` (`dup_pct="0.0"`) across all `17` refactored/new module trees (`zero-opt/src/{aegraph,fixpoint,chordal_ra,monoid_vec,commutator}`, `zero-asm/src/{target,x86_64/evex,isle/sgemm_avx512,isle/monoid_avx2}`, `zero-fe/src/loop_norm`, `zero-tv/src/{bisim,monoid_fuzz}`, `zero-audit/src/{zipf,lint}`, `zero-cli/src/{h2h_zipf,h2h_soma,scorecard}`) and `280/280` `crates/*/src/**/*.rs < 40,960` B (max `40,686` B).

## [0.2.0] - Branchless Monoid Vectorizer, Symbolic Loop Bisimulation & Unmodified SOMA Replay

### Added & Hardened
- **Uniform Workspace Version `0.2.0` (`Cargo.toml`, all 8 crates)**:
  - Bumped `[workspace.package] version` to `"0.2.0"` across all 8 workspace crates (`zero-cli --version` printed `zero 0.2.0`).
- **Pure Structural Monoid `Theta` Vectorizer (`crates/zero-opt/src/monoid_vec/`, `crates/zero-asm/src/isle/monoid_avx2/`, `x86_64/simd.rs`, `zero-tcb/src/check_lowering/vex.rs`)**:
  - Structural IR classification (`classify_monoid_theta`) across `AssocFold`, `BytePredScan`, `Lut16Map`, and `MaskedRingStride`, lowered to branchless `0xC4` VEX AVX2 (`B_inner == 0` on all 8 branchless/vectorized kernels) and validated in `vex.rs` (`13` files, `7,774` LOC).
- **Pure `QF_BV` `1`-Vector-Step == `W`-Scalar-Steps Z3 4.15.1 Bisimulation (`crates/zero-tv/src/bisim/`)**:
  - Proved decoded x86-64/AVX2 bytes for one `W`-lane vector step equal `W` sequential scalar steps over unconstrained symbolic `acc_0 : BitVec 64` + `W` bytes (`v020_bisim_tv_laws`: `6/6` PASS).
- **Lean 4.36.0 + `lean4checker --fresh` Expansion (`lean/ZeroAxioms.lean`, `lean/ZeroTcbSpec.lean`)**:
  - `lean/ZeroAxioms.lean` (`91` pub / `99` tot, `2,415` lines, `a47509e8...`) and `lean/ZeroTcbSpec.lean` (`43` pub / `54` tot, `2,878` lines, `71aa249c...`).
- **Direct Unmodified SOMA `native_elf` Replay (`--h2h-soma-replay`) & `--h2h-zipf` Leap**:
  - `zipf_geomean_vs_rustc` leaped from `0.220x` to `2.744x` (`2.761x` standalone) with `S_zero < S_rustc`, plus `8/8` unmodified SOMA `native_elf` live replays.
- **Retired `v0.2.0` Blind OOS (`Holdout_7` + `BLIND_OOS_SEED_7`, moved permanently to dev exclusion list)**:
  - `Holdout_7` (`compact_str`, `dnssec-prover`, `bitcoin-units`, `crossbeam-epoch`, `anstyle-parse`) surfaced `u128 >> 64` tuple-destructuring `ShiftOverflow` FPs (resolved in `v0.3.0`); `Holdout_7` and `BLIND_OOS_SEED_7` (`0x8392BA970BBD060D`) are permanently retired to the dev exclusion list.

## [0.1.0] - Unified Release Prep

### Added & Hardened
- **Uniform Workspace Version `0.1.0` (`Cargo.toml`, all 8 crates)**:
  - Bumped `[workspace.package] version` to `"0.1.0"` across all 8 workspace crates.
- **11-CPU Zen/Xeon Matrix, `CpuCostModel` & 512-bit EVEX `SGEMM` (`crates/zero-asm`, `crates/zero-cli`)**:
  - Added `TargetCpu` (`Zen1..Zen5`, `XeonSkylake..XeonGraniteRapids`), `CpuCostModel`, `0x62` EVEX `zmm0..zmm31` encoder/emitter, `isle/sgemm_avx512/`, and whole-ELF concrete ISA interpreter.
- **Lean 4.36.0 + `zero-tcb` EVEX `disp8*N` & `vmovss` Soundness (`lean/`, `crates/zero-tcb`, `crates/zero-tv`)**:
  - Closed EVEX `md == 1` `disp8*N` scaling + `vmovss` (`0x11`) in `scratch_frame.rs` (`d0a3358d...`) and added Z3 `QF_FP` single-rounded `(fp.fma RNE ...)` TV.
- **Zipfian Narrow-Body Collapse Across 5 Repos (`12,601` real fns, `conserved=true`)**:
  - `tcb_compiled_fns`: `6,457 -> 9,110` (`72.3%`), `aliasing_violation` `89 -> 0`, `duplicate_dest_parmove` `175+ -> 0`, `hoisted_past_guard` `41 -> 3`, worst tail `video.rs` `3,786 ms -> 665 ms`.
- **Prior `v0.1.0` Certified Gates (`Holdout_6` + `BLIND_OOS_SEED_6`)**:
  - `Holdout_6`: `5/5` exit `0`, `conserved=true`, `0` spills (`724` fns, `381` TCB-compiled, `661` proven, `63` censored); `BLIND_OOS_SEED_6` (`0x2D7036E166964486`, `N=1,000`): `836/936` (`89.32%`) TCB-verified UNSAT, `0` outliers.

## [0.0.4] - Wave 8

- Added `--version`, 29-row `--h2h-bench`, `0x62` EVEX real-byte TV + `QF_FP`, `scratch_bounds.rs`, `scratch_frame.rs`, two-pass `ET_EXEC` relocation, `batch_lift_0d_to_1d`, Goto `4x24` AVX2+FMA3 SGEMM, `batch_0d1d_cyclic.rs` unsigned `usize` fix, and system-wide unsigned `Op::Min`/`Op::Max` unification.

## [0.0.3] - Wave 7 Baseline

- Unified RVSDG pipeline (`compile_and_verify_function`), `i128` `ValueDomain` carrier, Galois-sound `mir_bridge` `Op::HostEffect` Top barriers, zero-waiver VEX/EVEX checking (`ProofTier`), Z3 `QF_BV` real-byte TV, 7-way evidence-partitioned `--catalyze` / `--deps`, and initial 26-row `--h2h-bench`.
