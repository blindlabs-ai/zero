# `zero` (`v0.4.36`) -- Proof-Carrying Multi-Target Compiler, Native `.rt` Builder, and Real-Byte Z3 `IsCompiledFrom` Verifier

![zero v0.4.23 Rattle and Ouroboros Benchmarks](assets/zero_rattle_ouroboros_bench.svg)

## `v0.4.36` Highlights -- End-to-End Multi-Target `IsCompiledFrom`, `zero verify-icf`, and `17/17` Cubical Agda Locks

| Metric | Verified Receipt | Notes |
|---|---|---|
| **Multi-Target Byte-Decoded Z3 `QF_BV` TV** | `x86_64`, `AArch64`, `Wasm32`, `sBPF v2` | Live Z3 `4.15.1` `unsat` (valid) + `sat` (1-bit mutant) across `aarch64_tv`, `wasm32_tv` (130-local `PROD_LOCALS` + Node `v22` parity), and `sbpf_tv` (`LDXDW`/`STXDW` frame + Agave shift bounds) |
| **Proof-Carrying `ZICF0001` Containers** | `146 B` cert (`ELF64` + `Wasm32`) | Bit-exact `strip(append(raw, cert)) == raw` for `.note.zero.icf` (`SHT_NOTE`) and `"zero.icf"` custom section; LCF `VerifiedZ3Witness` + strict `e_machine`/target bijection |
| **Mechanical RVSDG -> `IsCompiledFrom` CLI** | `zero verify-icf` (`48/48` tests, `0` warnings) | Linear $O(\|V\|)$ `let`-bound RVSDG lowering (`icf_pipeline.rs`), ELF64 `.text` SHT verification (Trojan-ELF proof), and fail-closed `zero verify-icf <bin> [--source <src>] [--json]` |
| **Cubical Agda `2.8.0.2` `--cubical --safe`** | **`17 / 17` modules** (`36` new theorems) | `ZeroMultiTargetIsCompiledFrom.agda` locked in `AGDA_4_SHA256_LOCKS`; `zero agda-sync --check` `fuzz_pos=31/31`, `fuzz_adv=99/99` |
| **Native `.rt` Multi-Target & Bare-Metal** | `6 / 6` targets (`_nostd.rs` isolated) | `x86_64`/`aarch64` musl, `aarch64-apple-darwin` Mach-O, `wasm32-unknown-unknown`, `x86_64`/`aarch64-unknown-none` with 8-thread race-free staging |
| **Tissue Ceiling & Symplectic Ouroboros** | **`0` files `>= 40 KiB`** / **`3.91x`** Rattle | `src/cli/bin_main.rs` split (`37.3 KiB`); 209-crate Rattle stage `115.44s -> 29.52s`; 2-stage Ouroboros fixed point `94.76s` (`111.87 MB` bit-exact) |
| **AVX2 Kernel Peak Throughput** | **`109.4 GB/s`** | Verified `0xC4`/`0xC5` VEX AVX2 codegen; `513.9 KiB` static-PIE runtime binary |

*(Detailed `v0.4.23` Wave-13 Qdrant `d=1536` `9/9` sweep and tissue star-split notes appear in [CHANGELOG.md](CHANGELOG.md). Historical `v0.4.0` baseline tables are preserved below.)*

`zero` is a `#![forbid(unsafe_code)]` proof-carrying compiler, static safety prover, and real-byte translation validator for performance-critical Rust kernels. It lowers Rust source and `rustc --emit=mir` into a typed Regionalized Value State Dependence Graph (RVSDG) IR (`src/ir/`), optimizes and vectorizes pure counted loops into `0xC4`/`0xC5` VEX AVX2 (and `0x62` EVEX AVX-512) machine code (`src/opt/`, `src/asm/`), checks every emitted function through a fail-closed Trusted Computing Base (`src/tcb/`) specified in Lean 4.36.0 (`lean/`), and validates the actual emitted x86-64 machine bytes with Z3 4.15.1 `QF_BV` / `QF_FP` and symbolic loop bisimulation (`src/tv/`).

---

## 30-Second Quickstart (Build, Falsify a 1-Bit VEX Flip, and Audit)

Requires Rust (edition 2024), Z3 (`4.15.1` recommended), and `objdump` (binutils). Optional: Lean `4.36.0` + `lean4checker` (`lean4checker --fresh`) to re-verify the 6 formal specs from scratch.

```bash
# 1. Build the unified compiler, TCB, and CLI (0 warnings)
cargo build --release

# 2. Compile a kernel to ET_REL ELF64 and verify emitted bytes with live Z3 QF_BV
./target/release/zero-cli compile path/to/kernel.rs --frontend fast --emit-elf out.o --tv
objdump -d -M intel out.o

# 3. Verify the full TCB chain: 6/6 Lean SHA-256 locks, 5/5 online ELF bisim, Dudect CT
OPENBLAS_NUM_THREADS=1 taskset -c 0 ./target/release/zero-cli check-tcb --full-chain --format md

# 4. Run the head-to-head benchmark vs rustc -O3 and OpenBLAS 1T
OPENBLAS_NUM_THREADS=1 taskset -c 0 ./target/release/zero-cli --h2h-bench --format md

# 5. Run the 5-gate anti-goodhart scorecard (winsorized geomean, SIMD peer, monoid fuzz, commutator, Dudect)
OPENBLAS_NUM_THREADS=1 taskset -c 0 ./target/release/zero-cli --scorecard --seed 0x5EED00305AFE0001 --count 40 --format json
```

### Live Z3 Falsifier Excerpt (`UNSAT -> 1-Bit VEX Flip -> SAT` in `3.83s`)

`zero-tv` does not trust compiler IR annotations at codegen time: it decodes the raw emitted ELF64 machine bytes (`x86_64`, `0xC4` VEX AVX2, `0x62` EVEX AVX-512) back into bitvector semantics and asks Z3 whether any input exists where the machine bytes diverge from the input specification. Below is a verbatim `3,829 ms` live run on an 8-lane Paeth predictor kernel (`zcc_paeth_pred8`), flipping bit 7 (`VEX.R`, `0xe1 -> 0x61`) inside the first `0xC4` VEX instruction:

```text
$ bash demo_zero_30s.sh
  zero 0.4.0 -- 30-Second Proof-Carrying AVX2 + Live Z3 Bit-Flip Demo
COMPILED_ELF fn=zcc_paeth_pred8 path=/tmp/zero_launch/demo/out/cli_paeth.o insns=18 bytes=680 tcb_ns=355868 proof_tier=bit-exact-qfbv
TV_BYTES fn=zcc_paeth_pred8 verdict=ProvenEquivalent scope=UniversalQFBV decoded_insns=18 loop_unrolls=0 z3_ms=1591
DEMO_COMPILE fn=zcc_paeth_pred8 compile_us=10189.0 tcb_us=266.9 direct_insns=18 elf_bytes=680
DEMO_Z3_ORIG verdict=UNSAT decoded_insns=18 z3_ms=1579 scope=UniversalQFBV domain=z3_qf_bv_emitted_bytes_unsat
DEMO_VEX_MUTATE vex_insn_text_off=0x0 text_byte_off=0x1 elf_byte_off=0x41 bit_pos=7 orig=0xe1 mut=0x61
DEMO_Z3_MUT verdict=SAT z3_ms=603
  (define-fun b_2_p5_vld_273 () BitVec #x0000000000000000000000000000000000000000000000000000000000000040)
  (define-fun b_3_p10_vld_274 () BitVec #x0000000000000000000000000000000000000000000000000000000000000022)
-   0:	c4 e1 7e 6f 02       	vmovdqu ymm0,YMMWORD PTR [rdx]
+   0:	c4 61 7e 6f 02       	vmovdqu ymm8,YMMWORD PTR [rdx]
  DEMO_PASS elapsed_ms=3829 (orig=UNSAT, 1-bit VEX flip=SAT)
```

---

## Trust Boundary (What Is Proved vs. What Is Not)

Every compiled bundle records its active assumptions in `zero::ir::TrustBoundary`. We separate machine-checked proofs from unproved heuristics in one table:

| Layer / Surface | Proof Mechanism | Verified Artifact / Scope | What Is NOT Proved (Explicit Limit) |
|---|---|---|---|
| **TCB & Rewrite Axioms** | Lean `4.36.0` + `lean4checker --fresh` (Init-only, `0` `sorry`/`axiom`/`admit`/`native_decide`) | `6/6` Lean specs (`7,900` lines, `216` theorems) SHA-256 pinned in `src/tcb/` (`15` files, `8,484` LOC `<= 8,500` budget); `check-tcb --full-chain` | Rust `src/tcb/` is specified and conformance-tested (`lean_spec_conformance`), not mechanically extracted from Lean; `HostEffect` barrier soundness stops at host-call boundary |
| **Emitted Multi-Target Machine Bytes** | Live Z3 `4.15.1` `QF_BV` / `QF_ABV` / `QF_FP` + `1`-vec-step == `W`-scalar-steps loop bisimulation + `ZICF0001` container certs | Decodes raw emitted `x86_64` (`0xC4` VEX AVX2 / `0x62` EVEX AVX-512), `AArch64` (`MOVZ`/`MOVK`/`SP` frame), `Wasm32` (`130`-local `PROD_LOCALS`), and `sBPF v2` (`LDXDW`/`STXDW` frame) bytes (`z3_decode_errors = 0`); verified by `zero verify-icf` | `f32` SGEMM uses `FloatApproxSafety` (`(fp.fma RNE ...)`), not arbitrary-reassociation bit-exactness; Mach-O Arm64 container note bundling is planned next |
| **Optimizer & Loop Governor** | Untrusted optimization + fail-closed TCB re-check + closed-loop SCC/L1i budget | `aegraph`, `monoid_vec`, `chordal_ra`, `cold_spill`, and closed-loop L1i cap (`tier0_baseline_evictions = 0`) | Optimizer heuristics and e-graph search are untrusted; if an optimization breaks an invariant, `src/tcb/` rejects it fail-closed |
| **Memory, Aliasing & Side Channels** | `PackedDbm` + `ShadowEpoch` + `AliasZoneMap` + `B_inner == 0` / `H_spill == 0` + Dudect Welch `\|t\| < 4.5` | Architectural bounds/def-init/spill safety (`0` spills in hot loops); live Dudect timing checks on CT probes | Assumes caller honors `&mut` non-aliasing (`requires_caller_noalias`); proves architectural UB/bounds safety only, NOT speculative execution (`Spectre` v1/v4; no `lfence` barriers) |
| **Silicon & Host Hardware** | Physical execution on idle `AMD Ryzen 9 3900X` (Zen 2 `avx2`, `taskset -c 0`) | Live `X86Exec == Function::eval` parity + `s1 != s2` counterfactuals | Hardware microcode, silicon errata, and OS kernel/hypervisor isolation are trusted; AVX-512 `Zen4`/`Zen5`/`Xeon` targets are verified via TCB + Z3 `QF_FP` + whole-ELF ISA oracle, not measured on AVX-512 silicon |

---

## Architecture & Pipeline (`src/`)

`zero` (`v0.4.0` single-crate edition 2024 release) passes typed in-memory Rust structures (`RvsdgModule`, `SafetyWitness`, `RewriteTrace`, `RegMap`, `EquivWitness`, `TrustBoundary`) across modules under `#![forbid(unsafe_code)]`, with every source file kept under `40,960` bytes (`max 40,686 B` in `src/tcb/`), `0` compiler warnings (`RUSTFLAGS="-D warnings"`), `0` non-ASCII bytes, and `ripwire src --clones` (`groups=0, type3=8, total=8`):

- **`src/fe/`**: Fast kernel parser (`kernel_fe/`), canonical counted-loop normalization (`loop_norm/`), and `rustc --emit=mir -C opt-level=0` bridge (`mir_bridge/`) with Galois-sound `Op::HostEffect` barriers.
- **`src/ir/`**: Typed RVSDG IR (`Gamma`, `Theta`, linear `MemToken`), `i128` reduced-product `ValueDomain` (`Interval x Congruence x PackedDbm x ShadowEpoch`), `AliasZoneMap`, and `ProofTier`.
- **`src/opt/`**: Fixpoint solver (`fixpoint/`), acyclic e-graph rewrites (`aegraph/`), structural monoid `Theta` classifier and strip-miner (`monoid_vec/`), `[opt, classify]` commutator audit (`commutator/`), `0D -> 1D` batch lifting (`batch_lift.rs`), and modular chordal SSA register allocator (`chordal_ra/`, `H_spill == 0` inside hot loops).
- **`src/asm/`**: 11-CPU `TargetCpu` profiles (`Zen1..Zen5`, `XeonSkylake..XeonGraniteRapids`), typed ISLE lowering (`isle/`), branchless monoid AVX2 (`isle/monoid_avx2/`), `4x24` AVX2+FMA3 SGEMM (`isle/sgemm_avx2/`), 512-bit `0x62` EVEX SGEMM (`isle/sgemm_avx512/`), and `ELF64` (`ET_REL` / `ET_EXEC`), `AArch64`, and `WASM32` emitters.
- **`src/tcb/`**: Fail-closed `8,484`-LOC (`15`-file) witness and binary verifier (`check_safety/`, `check_rewrites/`, `check_lowering/`), pinned to the `6/6` Lean `4.36.0` specs.
- **`src/tv/`**: Z3 `4.15.1` real-byte decoder and TV (`x86_decode/`, `x86_bv/`, `smt2*.rs`), `1`-vector-step == `W`-scalar-steps bisimulation (`bisim/`), and pass-aware monoid fuzzer (`monoid_fuzz/`).
- **`src/audit/`**: Static crate prover (`catalyze/`), `.crate` + Kahn topological DAG auditor (`dep_graph/`), `u128`/`i128` bit-width linter (`lint/`), async Mealy checker (`poll_mealy.rs`), and Zipf head-mass profiler (`zipf/`).
- **`src/cli/`**: Unified CLI (`verify`, `compile`, `check-tcb`, `--scorecard`, `--h2h-bench`, `--h2h-zipf`, `--h2h-soma-replay`, `--closed-loop-audit`, `--catalyze`, `--deps`, `--fuzz-tv`, `--fuzz-monoid-tv`, `--commutator-audit`), including the rename-invariant pure-IR constant-time detector in `closed_loop/budget.rs`.

---

## Verified `v0.4.0` Benchmarks, Blind OOS Ledger & Real-Crate Audit Summary

Canonical release binary: `target/release/zero-cli` (`zero 0.4.0`, `sha256=ac9da5658927c62ce9de3cfa935fc74938f10f2322168224a2694f2d52885791`).

### 1. Sealed Formal, Law & Canonical CLI Gates (Zen 2 `AMD Ryzen 9 3900X`, CPU 0)

- **Lean `4.36.0` + `lean4checker --fresh`:** `6/6` specs pass `LEAN_OK` (exit `0`, `0` forbidden tokens, `7,900` lines, `216` theorems).
- **Full Test Suite Closure:** `35/35` release suites (`465/465` tests PASS, `0` warnings).
- **Full-Chain TCB & Dudect (`check-tcb --full-chain`):** `structural_pass = true` (`15` files, `8,484` LOC, `forbidden = 0`, `all_6_lean_locks_ok = true`), `online_elf_bisim = 5/5 (100.0%)`, `dudect_ct_pass = true`.
- **Self-Audit (`--catalyze firmware/zero`):** `338` files, `149,017` LOC, `3,572` functions scanned, `2,339` proven, `2,008` compiled kernels, `0` spills, `0` hot spills, `0` safety errors.
- **Commutator & Online Monoid Fuzz TV:** `--commutator-audit`: `0/21` defects, `5/5` unseen associative monoids classified, `4/4` non-associative rejected. `--fuzz-monoid-tv --seed 0x04000002 --count 30`: `VERIFIED_MONOID_SUPPORT`, `25/30` monoid compiled, `25/25` online emitted-ELF `QF_BV` bisimulation `UNSAT`, `25/25` 1-byte VEX-opcode mutation kills (`SAT`), `0` sound outliers.
- **Anti-Goodhart Scorecard (`--scorecard --seed 0x5EED00305AFE0001 --count 40 --format json`):** `overall_pass = true`, `raw_geomean_vs_rustc = 2.9415x`, `winsorized_geomean_4x = 1.7748x`, `min_kernel_ratio = 0.8687x`, `p10_kernel_ratio = 0.8957x`, `memchr_vs_simd_peer = 1.4305x`, `nostd_utf8_ascii_scan_ratio = 1.0001x`, `soma_exec.parity_mismatches = 0`.
- **Head-to-Head Silicon Benchmark (`--h2h-bench` on idle Zen 2 CPU 0):** `zipf_geomean_vs_rustc = 2.970x`, `winsorized_geomean_4x = 1.951x`, `min_kernel_ratio = 0.899x`, `p10_kernel_ratio = 0.966x`, `memchr_vs_simd_peer = 1.491x`, `strict_simd_geomean = 2.195x`, `max_b_inner = 1`, `total_h_spill = 0`, `max_err = 0.00e0`.
  - **Typed RVSDG IR-Builder SGEMM (`--h2h-bench`, distinct from raw-`.rs` compilation below):** `4/4` wins vs OpenBLAS 1T at `125.09..125.93 GF/s` (`1.216x / 1.087x / 1.030x / 1.034x`).

### 2. Unseen Public Crate Loop Audits & Honest Blind Out-of-Sample Ledger

- **3 Public Crate Loop Corpora (`113` counted loops total):** `19/113` (`16.81%`) of total counted loops vectorized (`10/52` = `19.23%`, `4/16` = `25.00%`, `5/45` = `11.11%`), representing `19/34` (`55.88%`) of frontend-lowerable counted loops, with `l1i_cap_respected = true` and `tier0_baseline_evictions = 0` (`daachorse-5.1.0` at `118,546 LOC/s` / `486,832 LOC/s` multi-core) and `0` live execution parity mismatches across 4 corpora (`Miosa-osa/SOMA` + the 3 public crate suites).
- **Retired `Holdout_19` (19th rotating unseen crates.io blind holdout):** `ed448-goldilocks-0.9.0`, `jpeg-decoder`, `libflate`, `statrs`, `etherparse` (`134,675` LOC) caught `8 -> 0` constant-time rename evasion (`fn ct_eq -> fn zfn_eq`) and `0` SIMD captures. We permanently retired `Holdout_19` to the dev exclusion list, replaced name heuristics with a mathematically rename-invariant pure-IR CT detector (`is_crypto_or_ct_candidate` in `src/cli/closed_loop/budget.rs` reads `0` bytes of `func.name`), and re-certified on a fresh unseen cohort.
- **Certified `Holdout_20` (20th rotating unseen crates.io blind holdout, `7/7` hostile gates PASS):** `pasta_curves-0.6.4`, `tiff-0.11.3`, `ropey-1.6.1`, `peroxide-0.43.1`, `mail-parser-1.0.4` (`124,130` raw LOC, `0/905` overlap against prior cohorts):
  - `0` parity mismatches and `0` panics across `3,852` scanned functions (`2,856` compiled fns, `0` safety errors, `0` hot spills).
  - Closed-loop multi-core throughput `452,355 LOC/s` (`l1i_cap_respected = true`, `tier0_baseline_evictions = 0`) with exact 5-crate sum additivity across all individual crate runs.
  - `3` genuine unseen AVX2 wins across 3 distinct crates (`pasta_curves`, `peroxide`, `mail-parser`).
  - `0%` CT rename evasion across 4 hostile renaming counterfactuals (`1,120` renamed functions in `pasta_curves-0.6.4`, `1,426` renamed functions in `mail-parser-1.0.4`).
  - Fresh blind seeds: `BLIND_OOS_SEED_20 = 0x7A9531B847E98440` (`432/467 = 92.51%` Z3 `UNSAT`, `0` decode errors, `exec_parity_ok = 467 == tcb_verified`, `0` sound outliers) and `MONOID_OOS_SEED_13 = 0x70520A4B44D1566E` (`30/30` online ELF bisim `UNSAT`, `30/30` 1-byte VEX kills, `0` sound outliers). `Holdout_20` and both seeds are now unsealed and permanently retired from future blind rounds.

### 3. 13-Crate Real-World Linked A/B Showcase (vs `rustc -C opt-level=3 -C target-cpu=native`)

Each row links a real `zero-cli`-emitted `ET_REL` `.o` object (compiled directly from raw `.rs` source) into a Rust crate via `build.rs` static archives (`ar rcs` + `cargo:rustc-link-lib=static=...`), checks SplitMix64 bit-exact parity (`f_zero == f_rustc`) and counterfactual non-degeneracy (`s1 != s2`), and measures interleaved A/B medians on idle Zen 2 CPU 0 against `rustc` compiled with `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `-C target-cpu=native`, and `std::hint::black_box`:

- **Totals across 13 distinct real-world Rust crates / 15 linked kernels:** `15/15 parity_ok = true`, `15/15 s1_ne_s2 = true`, `11/15` live Z3 `ProvenEquivalent` (`+Z3_QFBV_UNSAT`), **`11 WIN / 0 TIE / 4 honest LOSS`**:

| crate | kernel | zero_compile_us | tcb_status | parity_ok | s1_ne_s2 | rustc_ns | zero_ns | speedup_x | honest_verdict |
|---|---|---:|---|---|---|---|---:|---:|---|
| `mail-parser` | `mail_parser_non_ascii_count` | 5006.6 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 1573.71 | 794.34 | 1.98x | WIN |
| `zero-rans` | `zrans_rans_step` | 13712.7 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 6.05 | 3.49 | 1.74x | WIN |
| `wtx` | `wtx_mask_xor8_u32` | 5041.9 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 1.63 | 1.43 | 1.15x | WIN |
| `SOMA` | `soma_cow_dirty_bitmap` | 4639.3 | `TCB(bit-exact-qfbv)` | true | true | 640.32 | 138.31 | 4.63x | WIN |
| `dryoc` | `dryoc_clamp_hash` | 4844.6 | `TCB(bit-exact-qfbv)` | true | true | 4.56 | 9.81 | 0.47x | LOSS |
| `bls12_381` | `bls12_381_unpack_compressed_g1` | 4606.0 | `TCB(bit-exact-qfbv)` | true | true | 2.44 | 6.59 | 0.37x | LOSS |
| `dashu-int` | `dashu_word_from_be_bytes_partial` | 5522.0 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 7.74 | 7.37 | 1.05x | WIN |
| `raptorq` | `raptorq_add_assign_u64` | 4682.4 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 96.07 | 44.38 | 2.16x | WIN |
| `zopfli` | `zopfli_get_match` | 5152.3 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 6.19 | 543.36 | 0.01x | LOSS |
| `exr` | `exr_fill_slice_u32` | 4601.4 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 66.56 | 31.32 | 2.13x | WIN |
| `pco` | `pco_toggle_center_u32` | 4661.8 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 67.23 | 31.42 | 2.14x | WIN |
| `codec_micro` | `zcc_paeth_pred8` | 14446.1 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 5.66 | 2.41 | 2.35x | WIN |
| `codec_micro` | `zcc_zigzag_u8_8` | 5351.6 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 1.65 | 1.43 | 1.15x | WIN |
| `codec_micro` | `idct8_1d_combine` | 8168.7 | `TCB(bit-exact-qfbv)+Z3_QFBV_UNSAT` | true | true | 6.40 | 4.17 | 1.54x | WIN |
| `daachorse` | `daachorse_sog_prefilter` | 9549.0 | `TCB(bit-exact-qfbv)` | true | true | 448.92 | 1213.26 | 0.37x | LOSS |

*(Note on `mail-parser`: `mail_parser_non_ascii_count` comes directly from unseen `Holdout_20` crate `mail-parser-1.0.4` (`src/decoders/charsets/ascii.rs:44-46`), lowering to a 4-accumulator AVX2 strip-mined loop at `1.98x` over `rustc -O3 -C target-cpu=native`. Note on SGEMM: `--h2h-bench` achieves `125.09..125.93 GF/s` via the Typed RVSDG IR-Builder SGEMM path, whereas compiling triple-loop SGEMM from raw `.rs` source currently hits the `theta_depth >= 3` widening cap in `src/opt/fixpoint/widen.rs:547`.)*

---

## Where We Lose to `rustc`/LLVM (and Why)

`zero` does NOT beat `rustc`/LLVM everywhere. In the 13-crate linked showcase above, `zero` lost on 4 kernels (`zopfli` `0.01x`, `bls12_381` `0.37x`, `daachorse` `0.37x`, `dryoc` `0.47x`), and in `--h2h-zipf --strict-simd` (`v0.3.0`), `zero` lost on scalar/memory-bound microkernels such as `zproxy_ntt_butterfly` (`0.39x`), `nostd_utf8_ascii_scan` (`0.75x`), `zrans_crc32c_sw` (`0.82x`), and `soma_memory_layout_align` (`0.89x`). Every loss traces to concrete architectural causes:

1. **`-C opt-level=0` MIR ingestion without leaf inlining (`src/fe/mir_bridge/mod.rs:97-98`):** `mir_bridge` invokes `rustc --emit=mir -C opt-level=0` so `zero` does not silently inherit unverified LLVM/MIR passes. Because small helper functions are not yet inlined across SCC boundaries, `rustc -O3` flattens leaf helpers while `zero` pays call/barrier boundaries (`Op::HostEffect`).
2. **TCB `v.md == 3` register-only SIMD ALU constraint (`src/tcb/check_lowering/vex.rs:604`):** `check_alu_vex` enforces ModR/M `md == 3` (register-register operands) on VEX/EVEX SIMD ALU instructions and rejects fused memory-operand ALU instructions such as `vpor ymm, ymm, [mem]`. On `1024 B` `nostd_utf8_ascii_scan`, this imposes a hard `0.876x` theoretical Zen 2 ceiling against `rustc`'s fused `vpor (mem)` (`0.75x` measured: `6.977 ns` vs `5.217 ns`). We keep the TCB small and audited rather than widening the decoder rules in `v0.4.0`.
3. **Tiny-slice memory ops vs. `glibc` `memcpy` (`dryoc` `0.47x`, `bls12_381` `0.37x`, `soma_memory_layout_align` `0.89x`):** For `32-64 B` or sub-cacheline slice copies and clamps, `rustc` inline-unrolls scalar word moves or dispatches to `glibc`'s tuned AVX2/ERMS `memcpy`, beating `zero`'s standalone compiled function prologue/epilogue overhead.
4. **No `bmi2` / `adx` carry chains, hardware `crc32`, or fast `tzcnt` bit-scan exits (`zopfli` `0.01x`, `zrans_crc32c_sw` `0.82x`):** `zopfli_get_match` lets `rustc` compare `16` bytes at a time via `u128::trailing_zeros` (`tzcnt`/`bsf` early exit in `6.19 ns`), while `zero` walks byte-by-byte without early-exit SIMD or `bmi2`/`adx`/`crc32` hardware instructions (`543.36 ns`).
5. **Scalar loop transforms & `theta_depth >= 3` widening limit (`daachorse` `0.37x`, `zproxy_ntt_butterfly` `0.39x`, `src/opt/fixpoint/widen.rs:547`):** For scalar loops with tight carried dependencies, Shift-Or bitmask lookups (`daachorse_sog_prefilter`), or triple-nested raw-`.rs` loops hitting the `theta_depth >= 3` widening cap (`widen.rs:547`), LLVM's mature scalar GVN, loop strength reduction, and instruction scheduler outperform `zero`'s simpler `aegraph` + `chordal_ra` pipeline.

**`v0.4.1` Roadmap (Leaf Inlining + Raw-`.rs` Triple-Loop Widening Without Expanding the TCB):** Because `zero` already computes bottom-up SCC order and `CalleeSummary` records in `src/cli/closed_loop/`, `v0.4.1` adds bounded pure-callee leaf inlining and unblocked triple-loop widening inside `src/opt/` (untrusted optimizer) prior to `src/tcb/` verification. The inlined/widened RVSDG body is then checked end-to-end by the exact same `8,484`-LOC Lean-specified `src/tcb/` with zero TCB expansion.

---

## Copyright

Copyright 2026 BlindLabs. All Rights Reserved.
