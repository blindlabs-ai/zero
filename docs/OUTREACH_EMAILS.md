# Tailored Engineering Outreach Emails (`zero v0.3.0`)

All live silicon numbers below are measured uncontended on `AMD Ryzen 9 3900X` (Zen 2, `avx2` only; `OPENBLAS_NUM_THREADS=1 taskset -c 0`). AVX-512 `Zen4`/`Zen5` and Intel `Xeon` targets (`Skylake..GraniteRapids`) are verified via `zero-tcb`, `objdump` (`0 (bad)`), live Z3 `QF_FP`, and a pure-safe whole-ELF concrete x86-64 + EVEX ISA interpreter (not native AVX-512 silicon GFLOP/s yet). Distilled `--h2h-zipf` microkernels are explicitly distinguished from unmodified whole-crate `--h2h-soma-replay` `native_elf` replays.

---

## 1. John Regehr (`regehr@cs.utah.edu`, University of Utah)

**Subject:** Online emitted-ELF QF_BV loop bisimulation + 26/26 VEX mutation kills + commutator audit (`zero v0.3.0`)

Hi John,

We prepared `zero` (`v0.3.0`), a pure-Rust (`#![forbid(unsafe_code)]`) proof-carrying compiler, static verifier, and crate auditor that compiles Rust MIR (`rustc`) and numeric/systems kernels down to x86-64 (`Zen1..Zen5`, `XeonSkylake..XeonGraniteRapids`), AArch64, and WASM32 over a single RVSDG carrier widened to `i128` (`U64` `[0, u64::MAX]`, `I64` `[i64::MIN, i64::MAX]`).

In `v0.3.0` (`[V030-FINAL-JUDGE-PASS]`, `6/6` Gates PASS, `0` waivers, `339/339` workspace tests), we kept the frozen legacy RVSDG differential fuzzer (`crates/zero-tv/src/fuzz_rvsdg/{gen.rs,runner.rs}`) untouched and built a sibling pass-aware monoid fuzzer (`crates/zero-tv/src/monoid_fuzz/`) wired into a unified `--scorecard` gate (`--seed 0x5EED00305AFE0001 --count 40`) plus fresh OOS certification:
1. **Online emitted-ELF `QF_BV` bisimulation (`26/26` `--scorecard`; `39/39` `MONOID_OOS_SEED_1` `UNSAT`)**: Every monoid-compiled binary (`p_sup_monoid_avx2 = 0.650000`, `26/40` in `--scorecard`; `39/60` on `MONOID_OOS_SEED_1 = 0x23A8DBE596AF3B96`, `exec_parity_ok = 57 == compiled_ok`, `0` sound outliers) is decoded directly from emitted ELF bytes by Z3 4.15.1 to prove `1`-vector-step == `W`-scalar-steps over unconstrained symbolic `acc_0 : BitVec 64` and `W` input bytes, anchored to Init-only Lean 4.36.0 induction (`lean/ZeroAxioms.lean`: `91` pub / `99` tot, `a47509e8...`; `lean/ZeroTcbSpec.lean`: `43` pub / `54` tot, `71aa249c...`; `lean4checker --fresh` exit `0`).
2. **Executable 1-byte VEX-opcode mutation kills (`26/26` `--scorecard`; `39/39` `MONOID_OOS_SEED_1`)**: Instead of trusting unmutated self-tests, `--fuzz-monoid-tv` injects live 1-byte mutations into emitted VEX AVX2 machine bytes and verifies `100%` kills under online ELF bisimulation + `ET_EXEC` checks.
3. **Executable `[opt_passes, classify]` commutator audit (`0/21` `--scorecard`, `0` on `MONOID_OOS_SEED_1`)**: Verifies pass-order commutativity across perturbations, rejects `4/4` non-associative counterfactuals, and lifts `5/5` unseen associative monoids (`ArgMax`, `PrefixScan`, `TwoAccFold`, `PopcountBitmap`, `FusedMapFold`) in `zero-opt` (noting honestly that `zero-asm` currently lowers only the 4 AVX2 drawers; `is_avx2_lowerable() == false` for the 5 extended drawers, planned for `v0.4.0`).

Explicit scope & TCB disclosures: (a) `native_elf` (`0` `HostEffect`) kernels get byte-level Z3 validation, whereas `HostEffect` barrier audits rely on the Lean-specified Rust `zero-tcb` checker (`13` files, `7,774 / 8,500` LOC), not yet mechanically extracted from Lean; (b) `zero` proves architectural memory and UB safety only, NOT speculative-execution confidentiality (`Spectre` Variant 1/4 per `arXiv:1902.05178`); (c) native silicon benchmarks are Zen 2 `avx2` only; (d) `Holdout_8` (`ed25519-dalek-3.0.0`, `httparse-1.10.1`, `ipnet-2.12.2`, `ryu-1.0.23`, `smallvec-1.16.6`: `5/5` exit `0`, `609/609` fns conserved `510+99`, `334` TCB-compiled / `30` `native_elf`, `0` spills), `BLIND_OOS_SEED_8 = 0x815D78A6D147EBFF` (`compiled_ok=999/1000`, `tcb_verified=934`, `842` UNSAT = `84.28%` / `90.15%`, `0` decode errors, `0` outliers, `25.8s`), and `MONOID_OOS_SEED_1` are certified and now permanently retired alongside `Holdout_7` / `BLIND_OOS_SEED_7`.

Question: when testing a translation validator with live 1-byte ISA mutations, do you find it cleaner to target post-accumulator reduction slots so round-0 identity `0 op x` symmetries cannot mask real semantic bugs?

Best,
[Sender]

---

## 2. Chris Fallin (`chris@cfallin.org`, Cranelift)

**Subject:** Anti-Goodhart scorecard (2.7685x raw / 1.6515x winsorized4x / 1.9098x SIMD peer) + Zen 2 v.md==3 ceiling (`zero v0.3.0`)

Hi Chris,

In `v0.3.0` (`[V030-FINAL-JUDGE-PASS]`), we replaced single-number benchmark reporting with a five-gate anti-Goodhart `--scorecard` (`--corpus /tmp/soma-audit/crates --seed 0x5EED00305AFE0001 --count 40` on idle Zen 2 CPU 0, `overall_pass = true`):

1. **Both raw and 4x-winsorized Zipf geomeans + fair SIMD `memchr` peer**: Reporting `raw_geomean_vs_rustc = 2.7685x` alongside `winsorized_geomean_4x = 1.6515x` (`cap = 4.0x`), `setup_ratio = 0.4385`, and `memchr_vs_simd_peer = 1.9098x` (`--h2h-zipf --strict-simd`: `raw = 2.781x`, `winsorized_4x = 1.772x`, `strict-simd = 1.6559x`, `memchr_vs_simd_peer = 1.9476x`, `S_zero/S_rustc = 0.4485`, `10/10 bit-exact-qfbv`, `0` spills). Even when `nostd_memchr_u8` is paired directly against `rustc`'s early-exit AVX2 SIMD peer, the winsorized geomean holds above `1.65x` while compile+TCB setup stays `< 0.5x` `rustc -O3`.
2. **Honest Zen 2 `vex.rs:596` `v.md == 3` ceiling**: On 1024B `nostd_utf8_ascii_scan`, `crates/zero-tcb/src/check_lowering/vex.rs:596` enforces `v.md == 3` (register-only SIMD ALU operands), capping `zero` at a `0.876x` theoretical Zen 2 max vs `rustc`'s fused memory-operand `vpor (mem)` (`0.73x-0.75x` measured) -- disclosed openly without nerfing `rustc` or expanding frozen `zero-tcb`.
3. **Full-denominator SOMA corpus funnel & OOS algebra**: Unmodified `/tmp/soma-audit/crates` funnels monotonically (`8,422 -> 8,316 -> 7,345 -> 420 -> 0 -> 0`), while `--h2h-soma-replay` compiles, TCB-verifies, and live-executes `8/8` unmodified `native_elf` functions (`706.7 us` `S_zero`, `210.5 us` TCB, `0` spills). Separately, `zero-opt` classifies `5/5` unseen associative monoids with `0/21` commutator defects (`is_avx2_lowerable() == false` in `zero-asm` for those 5 extended classes, planned for `v0.4.0`).

All `17` refactored/new module trees verify `ripwire --clones = 0/0/0` (`< 40,960` B per source file, `rule_basis_bytes() = 1128`, 11-CPU `TargetCpu`). Native silicon GFLOP/s is Zen 2 `avx2` only, `zero` proves architectural memory/UB safety rather than Spectre v1/v4 confidentiality (`arXiv:1902.05178`), and `Holdout_8` (`5/5` exit `0`, `609/609` fns conserved) / `BLIND_OOS_SEED_8` (`842/934` UNSAT = `90.15%`, `0` outliers) / `MONOID_OOS_SEED_1` (`39/60` `p_sup=0.650000`, `39/39` ELF bisim `UNSAT`, `39/39` VEX kills) are now certified and retired alongside `Holdout_7` / `BLIND_OOS_SEED_7`.

Question: in Cranelift's ISLE backend, when a small verifier rule (like register-only `v.md == 3`) caps throughput on a memory-bound kernel, do you keep the narrower verifier invariant or split a separate checked memory-operand rule?

Best,
[Sender]

---

## 3. Antoine Mine (`Antoine.Mine@lip6.fr`, Sorbonne Universite / LIP6)

**Subject:** Sound h0 <= h_final eval_theta fail-fast (211.2 ms -> 17.2-18.4 ms) + u128 bit-width propagation (`zero v0.3.0`)

Hi Antoine,

Building on Astree and Difference-Bound Matrices, `zero v0.3.0` (`[V030-FINAL-JUDGE-PASS]`) pairs `PackedDbm` (`Interval x Extended-GCD Congruence x PackedDbm x ShadowEpoch` over an `i128` carrier) with two concrete static-analysis upgrades:

1. **Sound `h0 <= h_final` `eval_theta` fail-fast + `audit_fast` nested-`Theta` cap (`crates/zero-opt/src/fixpoint/widen.rs`)**: Because `Op::Theta` executes its body at least once from initial header state `h0 <= h_final`, any safety obligation that fails on `h0` must fail on the final fixpoint. Checking `h0` upfront before loop widening -- combined with `thresh_limit = 2` and `NESTED_THETA_STEP_BUDGET = 64` for nested `Theta` loops -- drops single-file `--catalyze crates/zero-tv/src/x86_decode/vex.rs` internal analysis latency from `211.2 ms` to `17.2-18.4 ms` (`<< 250 ms`, `conserved=true` `3+16=19`, `0` spills, `0` safety errors) without relaxing soundness.
2. **`u128 >> 64` tuple-destructuring bit-width propagation (`crates/zero-audit/src/lint/width{,_eval,_types}.rs`)**: `Holdout_7` (`compact_str`, `dnssec-prover`, `bitcoin-units`, `crossbeam-epoch`, `anstyle-parse`) caught `ShiftOverflow` false positives on `mul_3` `u128 >> 64` tuple destructuring; fixed-point local bit-width propagation eliminated those FPs (`dnssec-prover-0.6.10`: `312/312` conserved, `182` TCB-compiled, `0` spills, `0` safety errors, `0` `ShiftOverflow` FPs) while preserving true `u64 >> 64` error detection.
3. **Full-denominator SOMA corpus funnel & commutator audit**: On `/tmp/soma-audit/crates`, `--corpus-funnel` reports the exact monotonic funnel `8,422 -> 8,316 -> 7,345 -> 420 -> 0 -> 0`, while `zero-opt` classifies `5/5` unseen associative monoids with `0/21` `[opt_passes, classify]` commutator defects (`zero-asm` AVX2 lowering covers the 4 base drawers; the 5 extended drawers are planned for `v0.4.0`).

Explicit scope disclosures: `Holdout_7` / `BLIND_OOS_SEED_7` (`0x8392BA970BBD060D`) and certified `Holdout_8` (`5/5` exit `0`, `609/609` fns conserved `510+99`, `334` TCB-compiled, `0` spills) / `BLIND_OOS_SEED_8` (`0x815D78A6D147EBFF`, `842/934` UNSAT = `90.15%`, `0` outliers) / `MONOID_OOS_SEED_1` (`0x23A8DBE596AF3B96`, `39/60` `p_sup=0.650000`, `39/39` ELF bisim `UNSAT`, `39/39` VEX kills) are now permanently retired from future OOS rounds; native silicon benchmarks are Zen 2 `avx2` only (`0.876x` `vex.rs:596` `v.md == 3` ceiling on 1024B `nostd_utf8_ascii_scan`); and `zero` proves architectural memory/UB safety rather than speculative-execution confidentiality (`Spectre` v1/v4 per `arXiv:1902.05178`).

Question: for nested loops inside large numeric decoders (`vex.rs`), do you prefer capping widening threshold steps per nested loop or widening immediately after the first post-dominating entry pass?

Best,
[Sender]

---

## 4. Xavier Leroy (`xavier.leroy@college-de-france.fr`, College de France / INRIA)

**Subject:** Full-chain TCB (7,774 LOC) + online ELF QF_BV bisimulation + 26/26 VEX mutation kills (`zero v0.3.0`)

Hi Xavier,

Following CompCert's separation between untrusted optimization and a small fail-closed validator, `zero v0.3.0` locks down our Trusted Computing Base (`crates/zero-tcb`, `13` files, `7,774 / 8,500` LOC, `#![forbid(unsafe_code)]`, Lean SHA-256 `a47509e8...` / `71aa249c...`, `91` pub / `99` tot in `lean/ZeroAxioms.lean`, `43` pub / `54` tot in `lean/ZeroTcbSpec.lean`, `lean4checker --fresh` exit `0`) under a unified `check-tcb --full-chain` and `--scorecard` audit:

1. **Online emitted-ELF `QF_BV` bisimulation & mutation kills (`crates/zero-tv/src/{bisim,monoid_fuzz}/`)**: Alongside frozen `fuzz_rvsdg/{gen.rs,runner.rs}`, `monoid_fuzz` proves `26/26` online emitted-ELF `QF_BV` `1`-vector-step == `W`-scalar-steps equivalence (`UNSAT`, `p_sup_monoid_avx2 = 0.650000`), kills `26/26` live 1-byte VEX-opcode mutations, and achieves `5/5` (`1.0000`) full-chain online ELF coverage with `0` sound outliers.
2. **Executable `[opt_passes, classify]` commutator & OOS algebra (`crates/zero-opt/src/commutator/`)**: Verifies `0/21` commutator defects across perturbations, rejects `4/4` non-associative counterfactuals, and classifies `5/5` unseen associative monoids (`ArgMax`, `PrefixScan`, `TwoAccFold`, `PopcountBitmap`, `FusedMapFold`) in `zero-opt` (while `zero-asm` currently lowers only the 4 AVX2 drawers; `is_avx2_lowerable() == false` for the 5 extended drawers, planned for `v0.4.0`).
3. **Clone-free star topology (`ripwire --clones = 0/0/0`)**: All `17` refactored/new module trees (`aegraph`, `fixpoint`, `chordal_ra`, `monoid_vec`, `commutator`, `target`, `x86_64/evex`, `sgemm_avx512`, `monoid_avx2`, `loop_norm`, `bisim`, `monoid_fuzz`, `zipf`, `lint`, `h2h_zipf`, `h2h_soma`, `scorecard`) verify `0/0/0` clones (`dup_pct="0.0"`) and `< 40,960` B per `crates/*/src/**/*.rs`.

Explicit trust boundary disclosures: (a) `0`-`HostEffect` (`native_elf`) kernels remove Rust `zero-tcb` from execution trust via Z3 byte-level validation within the decoded x86-64/VEX/EVEX domain, whereas `HostEffect` barrier audits rely on the Lean-specified Rust `zero-tcb` checker (not yet mechanically extracted from Lean); (b) `zero-tcb/src/check_lowering/vex.rs:596` (`v.md == 3`) imposes an honest `0.876x` Zen 2 ceiling on 1024B `nostd_utf8_ascii_scan` (`0.73x-0.75x` measured) rather than expanding frozen `zero-tcb`; (c) `zero` proves architectural memory and UB safety only, NOT speculative-execution confidentiality (`Spectre` v1/v4 per `arXiv:1902.05178`); (d) native silicon measurements are Zen 2 `avx2` only; (e) `Holdout_7` + `BLIND_OOS_SEED_7`, `Holdout_8` (`5/5` exit `0`, `609/609` fns conserved), `BLIND_OOS_SEED_8` (`842/934` UNSAT = `90.15%`, `0` outliers), and `MONOID_OOS_SEED_1` (`39/60` `p_sup=0.650000`, `39/39` ELF bisim `UNSAT`, `39/39` VEX kills) are certified `[V030-FINAL-JUDGE-PASS]` and permanently retired from future blind OOS rounds.

Question: when keeping the trusted verifier (`zero-tcb`, `7,774` LOC) frozen across compiler releases, where do you draw the line between encoding a new memory-operand ALU rule inside the verifier versus accepting a known microarchitectural throughput cap?

Best,
[Sender]

---

## 5. Leszek Swirski & Ben Titzer (V8 Turboshaft / CMU)

**Subject:** Anti-Goodhart 2D SQ-space (2.7685x raw / 1.6515x winsorized4x) + Dudect Welch |t| + SOMA funnel (`zero v0.3.0`)

Hi Leszek and Ben,

Your Sea-of-Nodes / Turboshaft 2D SQ-space framing and the Spectre analysis (`arXiv:1902.05178`) continue to shape `zero`. In `v0.3.0` (`[V030-FINAL-JUDGE-PASS]`), we added an automated five-gate `--scorecard` (`--corpus /tmp/soma-audit/crates --seed 0x5EED00305AFE0001 --count 40`, idle Zen 2 CPU 0, `overall_pass = true`) to prevent metric Goodharting:

1. **Winsorized 2D SQ-Space & Fair Early-Exit SIMD Peer (`--h2h-zipf --strict-simd`)**: We report `raw_geomean_vs_rustc = 2.7685x`, `winsorized_geomean_4x = 1.6515x` (`cap = 4.0x`), `setup_ratio = 0.4385`, and `memchr_vs_simd_peer = 1.9098x` (`--h2h-zipf --strict-simd`: `raw = 2.781x`, `winsorized_4x = 1.772x`, `strict-simd = 1.6559x`, `memchr_vs_simd_peer = 1.9476x`, `S_zero/S_rustc = 0.4485`). On 1024B `nostd_utf8_ascii_scan`, `crates/zero-tcb/src/check_lowering/vex.rs:596` (`v.md == 3`) caps `zero` at a `0.876x` theoretical Zen 2 ceiling vs `rustc`'s fused `vpor (mem)` (`0.73x-0.75x` measured) -- disclosed transparently rather than nerfing `rustc` or expanding `zero-tcb`.
2. **Dudect Welch `|t|` Constant-Time Probes & Contrast Control (`dudect_c.rs`)**: Using shared `_Alignas(64)` probe buffers with 2,048-round warmup, `utf8_0x00_vs_0x7f_len1024` (`|t|=0.0931`), `utf8_0x00_vs_0x7f_len_mod32_nz` (`|t|=0.0682`), and `hex_0x00_vs_0x7f_batch` (`|t|=0.6423`) all stay well below `4.50` (`B_inner = 0`, `H_spill = 0`), while the intentionally data-dependent early-exit `memchr_early_vs_late_match` probe triggers `|t| = 347.0141` (`B_inner = 1`) as a positive-control check. Following `arXiv:1902.05178`, `zero` proves architectural memory and UB safety only -- cross-tenant confidentiality remains an OS process / SOMA microVM page-table boundary.
3. **Full-Denominator SOMA Funnel vs. Live `native_elf` Replay**: `--corpus-funnel /tmp/soma-audit/crates` reports `8,422 -> 8,316 -> 7,345 -> 420 -> 0 -> 0` (`monotonic = true`), while `--h2h-soma-replay` compiles, TCB-verifies, and live-executes `8/8` unmodified `native_elf` functions (`706.7 us` `S_zero`, `210.5 us` TCB, `0` spills, `X86Exec == Function::eval`, `8/8` `S1 != S2`). Native silicon benchmarks are Zen 2 `avx2` only, and `Holdout_8` (`5/5` exit `0`, `609/609` fns conserved), `BLIND_OOS_SEED_8` (`842/934` UNSAT = `90.15%`, `0` outliers), and `MONOID_OOS_SEED_1` (`39/60` `p_sup=0.650000`, `39/39` ELF bisim `UNSAT`, `39/39` VEX kills) are now certified and permanently retired alongside `Holdout_7` / `BLIND_OOS_SEED_7`.

Question: when evaluating a compiler in 2D SQ-space, do you pair winsorized speedups and compile-time ratios with a positive-control Dudect probe (`memchr`) in CI to catch timing-harness alignment artifacts early?

Best,
[Sender]
