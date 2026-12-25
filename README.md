# `zero` (`v0.4.47`) -- Proof-Carrying Multi-Target Compiler, Native Rattle + Agda, Apple AGX GPU & Beyond-DAG Builder

### Personal Preface
I am looking for friends !
My X: https://x.com/blindlabsai
My discord: ` wanshang_hao `
My email: ` founder@blindlabs.ai `

![zero v0.4.41 Branchless N-Way Nd, Native Rattle Linter, and zero-std SoaBTree Benchmarks](assets/charts/zero_v0441_nd_rattle_zerostd.svg)

![zero v0.4.41 Matched-Ruler Zen 2 Live Hot-Path Wiring Benchmarks](assets/zero_v0439_live_egraph_bench.svg)

![zero v0.4.41 Architecture Overview and Verified Receipts](assets/zero_v0438_overview.svg)

## Project

`zero` is a pure-Rust (`#![forbid(unsafe_code)]`) proof-carrying compiler and Cargo-free native build system that builds Rust workspaces and native `.rt` crates directly with `rustc`, turns hot loops into verified `x86-64` AVX2+FMA3/AVX-512, `AArch64`/NEON, `Apple M2 Max G14X AGX` / `Metal 4`, `Wasm32 SIMD128`, and `sBPF v2` machine code, promotes `--cubical --safe` Cubical Agda `2.8.0` to a first-class compilation and extraction surface (`zero agda`), and checks every generated binary with Agda, Lean `4.36.0`, and Z3 `4.15.1` before linking.

Run `zero build`, `zero run`, `zero test`, bare `zero`, `zero agda <check|eval|extract|lock|compile|saturate>`, `zero verify-icf`, `zero audit --soc2`, or `zero cargo build --release` in any Rust project with no Cargo binary required, no `build.rs` hacks, and no source edits. Default builds enable `-C opt-level=3 -C codegen-units=1 -C target-cpu=native -C overflow-checks=off`, Two-Key SVH-sound interface-quotient early cutoff, automatic `agda.lock` verification, cyclic E-Graph path-law saturation, bounded tree-FMA reductions, row-major batched SGEMM, sub-function AVX2 loop lifting, and direct `#[cold] extern "C"` dispatch with zero wrapper trampolines, with `--dev`, `--portable`, and `--fp-contract=strict` flags when you want debug, portable, or strict IEEE-754 output. Matching hot loops compile straight to `ELF64`, `Mach-O`, `Wasm32`, `AGX`/`Metal 4`, or `sBPF v2` (`src/asm/`), pass a frozen `9,927`-line checker (`src/tcb/`, `23` files, max `36,225 B < 40 KiB`, `+0` LOC drift) backed by `8/8` SHA-256 locked Lean `4.36.0` specs (`lean/`, embedded for standalone `zero-cli` provenance) and `23/23` `--cubical --safe` Agda `2.8.0` modules (`agda/`, `agda.lock`) with extracted VEX and `1,128 B` ISLE tables, and clear live Z3 `4.15.1` byte checks (`src/tv/formal_isa/`, `src/asm/agx/grid_verify/`) with `146 B` `ZICF0001` proof certificates before linking. When a loop is outside our supported subset or fails a check, `zero` hands it back to stock `rustc` fail-closed so the build still finishes cleanly.

---

## What Is New in `v0.4.47` -- Executable ISA-Parametric Narrow Waist (`IsaHwSpec`, Live `BranchlessSelect`/`TreeReduce`/`BarrierPrune` & Cross-Kernel Fusion)

| Pillar (`v0.4.47`) | Verified Capability & Receipts | Implementation |
|---|---|---|
| **Single Compile-Time `IsaHwSpec` Across All 6 ISAs (`v0.4.47`)** | One `const fn isa_hw_spec(isa: IsaId)` table drives all 6 targets (`X86_64Avx2`, `X86_64Avx512`, `Arm64Neon`, `AppleAgxG14x`, `Wasm32Simd128`, `SbpfV2`) with reachable-only `peak_live_non_mem_values` (immune to dead arena nodes) and pressure-bounded `choose_safe_tile_width` (zero per-ISA hardcoding in the middle end) | `src/opt/symplectic_color/agx_tile.rs` |
| **Executable RVSDG `RoomMove` Rewrites + Real Pareto Search (`v0.4.47`)** | Executes `BranchlessSelect` (`Gamma -> Select` with exact polarity, `proof_guards` & `<= 32` cap, dead-node tombstoning), `TreeReduce` (associative balancing clearing stale `domain_hint`s), and uniform-only `BarrierPrune` (preserving WAR `[ST, BAR1, TG_LD, BAR2, ST]` & cross-region `ThetaBody` barriers) live inside `vacuum_search`, `color_waist_pass`, `optimize_verified_pipeline_with_cubical_mode` (`compose_cw_node_map`), and `oracle_cert` | `src/opt/symplectic_color/{room_exec,vacuum_search,symplectic_room,color_waist_pass,oracle_cert,basin16}.rs`, `src/opt/mod.rs` |
| **Fail-Closed Cross-Kernel Producer-Consumer Grid Fusion (`v0.4.47`)** | `fuse_adjacent_grid_kernels` merges two 1-to-1 grid stages into one kernel (`after_buf_count == before_buf_count - 1`), cutting HBM round-trips and dispatch launches `2 -> 1` while preserving signed `CmpKind::Lt` vs `Ult`, requiring proven `static_len` for `SliceLen(mid)` substitution, rejecting stencils/barriers/atomics/shuffles/`root` effects, and proving `z3_icf == true` + 64-lane sequential parity | `src/opt/kernel_fuse.rs` |
| **Compositional Z3-TV Receipts & Plain `.rs` Sub-Byte Kernels (`v0.4.47`)** | `rattle run` surfaces `gammas_flattened`, `barriers_pruned`, `trees_balanced`, `chosen_tile_width`; unmodified plain `.rs` 1-bit bipolar `popcnt` and 0.5-bit rank-2 factored `8 x 8` ternary spinor kernels compile automatically through the executable waist (`z3_icf == true`, `peak_live_gprs <= 30`, 64-lane parity) | `src/cli/rattle_run.rs`, `tests/v0447_executable_fractal_room_waist_test.rs` |

---

## What Is New in `v0.4.46` -- "Bun of Rust" Narrow Waist: Plain-Rust Auto-GPU Lift, Iterator Map-Reduce, Scientific `f32`/`f64` & Hosted `.rt` Linter

| Pillar (`v0.4.46`) | Verified Capability & Receipts | Implementation |
|---|---|---|
| **Plain-Rust Data-Parallel Auto-GPU Lift (`v0.4.46`)** | Unmodified plain Rust `for i in 0..out.len() { out[i] = a[i].mul_add(alpha, b[i]); }` (zero `gid_x`, zero GPU imports, zero `#![dialect(Rust)]`) is proved data-parallel via `AliasZoneMap` (`zone.bufs.len() == 1`, injective non-narrowing cast index, `iv_ty in {U32,I32,U64,I64}`), lifted to AGX G14X GPU across `rattle run/compile --target agx`, `zero compile/verify --target agx`, and `compile_rattle_to_agx`, verified by Z3-TV (`z3_icf == true`), and proved bit-exact against CPU `eval` on `N = 37` (tail lanes `37..64` untouched) and `N = 64` while failing closed on loop-carried dependencies, narrowing-cast races, and scalar reductions | `src/opt/auto_gpu_lift.rs`, `src/opt/mod.rs`, `src/cli/{rattle_cli,rattle_run,agx_target}.rs`, `src/fe/rattle/emit.rs` |
| **Plain-Rust Iterator `.map(...)` Chains & Direct CLI Compilation (`v0.4.46`)** | Lowers `.iter().zip(b.iter()).map(...).sum()`, `.map(...).fold(...)`, `.map(...).any()`/`.all()`, and `for v in a.iter().map(...)` directly into zero-`HostEffect` `Theta` loops with shadowed-param save/restore, mapped `acc_ty` inference, and exact `Op::ConstF64(0)`; plain `.rs` files compile directly via `rattle compile plain_iter.rs --target x86_64` (`z3_icf == true`, `spills == 0`) while `.rt` remains strictly fail-closed | `src/fe/kernel_fe/{permissive,permissive_expr,permissive_iter,permissive_ctrl}.rs`, `src/cli/{rattle_cli,rattle_run}.rs` |
| **Scientific `f32`/`f64` Literals, Bitcasts & MIR `recip` Parity (`v0.4.46`)** | Adds `Tok::F64(u64)` and decimal-significand-guarded scientific literals (`1.0e-12f32`, `1.0e-12f64`, `3.4028235e38f32`, safe on `1usize-1`/`1isize+1`/`0x1e-1`), `from_bits`/`to_bits`, pure `.recip()` (`Op::Div(1.0, x)` in both `kernel_fe` and `mir_bridge`), and `f64`-preserving `sqrt`/`mul_add`/`abs` (`0` edits to frozen `src/tcb/`) | `src/fe/kernel_fe/{lexer,strict_expr,permissive_float}.rs`, `src/fe/mir_bridge/lower/builtins.rs` |
| **Hosted `.rt` Linter & Complete Color-Waist Audit Spine (`v0.4.46`)** | Gates `RATTLE_NOSTD_EFFECT_LEAK` strictly on explicit `#![no_std]` so hosted `.rt` application crates pass `zero --perf` `0/0` cleanly while `#![no_std]` kernels keep strict isolation; routes `e2e_audit.rs` through `compile_grid_rvsdg_to_agx_g14x_opt(f, false)` with unmodified-`f` Z3-TV | `src/fe/rattle/{lint_nd,e2e_audit}.rs`, `tests/v0446_bun_of_rust_narrow_waist_test.rs` |

---

## What Is New in `v0.4.45` -- Live Color-Waist Compiler Spine Lifting All Boats, 31 GPU Intrinsics & Standalone `rattle compile|build|run`

| Pillar (`v0.4.45`) | Verified Capability & Receipts | Implementation |
|---|---|---|
| **Live Color-Waist Pass Lifting All Boats (`v0.4.45`)** | Wires strict bit-exact `optimize_function_via_color_waist` (8-color typing, fractal-room defect scoring, vacuum Pareto search, dead pure node pruning, guarded `split_alias_mem_chains`, and opt-in `Mul+Add -> Fma` preserving `proof_guards`) directly into `optimize_verified_pipeline_with_cubical_mode`, `zero compile/verify --target agx`, `zero agda compile`, and `rattle` so every CPU and GPU entrypoint lifts through one narrow waist | `src/opt/symplectic_color/color_waist_pass.rs`, `src/opt/mod.rs`, `src/cli/{agx_target,agda_cli}.rs` |
| **31-Intrinsic AGX/Metal Machine & Dead-Uniform Pruning (`v0.4.45`)** | Adds `floor_f32` (`FCVT_FFLOOR32 = 11`), single-rounding `ldexp_f32` (`AgxInsn::FLdexp32 = 0x9a`), and dynamic `simd_shuffle(val, lane_reg)` (`SIMD_OP_SHUFFLE_DYN = 8`) with matching Z3-TV UFs, 64-lane parity, and Cubical Agda roundtrip; `collect_all_referenced_nodes` eliminates dead `Op::SliceLen` `_zero_u[k]` prologue loads and unused `_zero_u` MSL params (`0` edits to frozen `src/tcb/`) | `src/ir/host_effect.rs`, `src/fe/kernel_fe/gpu_builtins.rs`, `src/asm/agx/{isa,device,eval,grid_lower,grid_lower_gpu,grid_util}.rs`, `src/asm/agx/grid_verify/`, `src/fe/agda/` |
| **Standalone Proven GPU Binaries & Plain-Rust Compilation (`v0.4.45`)** | `rattle compile <file.rs\|file.rt\|dir>` compiles plain generic `.rs` (no `#![dialect(Rust)]` required) and `.rt` to Z3-proven `x86-64` ELF64 (`spills == 0`) or AGX/Metal; `rattle run <file.rt>` compiles a pure `.rt` GPU program directly to a proven `MTLBinaryArchive` (`z3_icf == true`, `ZICF0001`), binds live uniforms (`out.len()` + `--uniforms`) and exact 1/2/4/8-byte strides, and executes directly with zero Rust or Objective-C host glue | `src/cli/{rattle_cli,rattle_run,agx_target}.rs`, `tests/v0445_color_waist_compiler_and_rattle_rs_test.rs` |

---

## What Is New in `v0.4.44` -- 8-Color Symplectic Fractal-Room SIMD Optimality, 16-Word Basin Spaces & Live `rattle simd-opt`

| Pillar (`v0.4.44`) | Verified Capability & Receipts | Implementation |
|---|---|---|
| **8-Color Minimization Cube & 6-ISA 24-Word Basis (`v0.4.44`)** | Pure integer $\mathbb{Z}_{\ge 0}^8$ minimization cube (`LaneWaste`, `RegPressure`, `PortImbalance`, `MemContention`, `Divergence`, `LatencyDepth`, `CodeFootprint`, `ProofGap`), 6 pairwise-distinct rank-8 bases across `X86_64Avx2`/`Avx512`/`Arm64Neon`/`AppleAgxG14x`/`Wasm32Simd128`/`SbpfV2` grounded in `ArchProfile::budget()` & G14X 30-GPR cap, preorder `Region` + `ThetaBody` + `proof_guards` typing | `src/opt/symplectic_color/{mod,isa_words,color_type}.rs` |
| **Exact Symplectic Form & 4-Level Fractal-Room Tower (`v0.4.44`)** | Exact skew-symmetric $\omega_{\mathcal{I}} \in \{-1, 0, +1\}$ grounded in hardware hazards + real `AliasZoneMap` `omega_nodes`, exhaustive $2^8 = 256$ maximal isotropic subsets (`CommutingEq8`), 4-level `FractalRoomTower` (`Lane0 -> Vector1 -> Tile2 -> Module3`) with exact seam conservation and double u-substitution room-wrapping | `src/opt/symplectic_color/symplectic_room.rs` |
| **Vacuum Graph Search + Live Multi-ISA Z3 Oracles (`v0.4.44`)** | Pure-integer bounded BFS folding real measured `(code_bytes, spills, peak_regs, z3_unsat)` from live x86-64/AGX/ARM64/Wasm32 compilers + frozen `src/tcb/` + live Z3 `UNSAT` into the 8D Pareto frontier with 1-byte `UNSAT -> SAT` mutation knockouts | `src/opt/symplectic_color/{vacuum_search,oracle_cert}.rs` |
| **16-Word (`8 x 2`) Certified Basin Spaces & Inhabited Agda Proofs (`v0.4.44`)** | Pure-integer `Q12` `Generator16([(r_i <= 0, phi_i); 8])`, exact `i128` Householder reflection (`<p, v_hom> == -<p, p> * <p, v>`) + BRST orthogonal projection (`<p, x_perp> == 0`), exact `512`-scaled Strang `8/7` bound + Anti-Commutation-Collapse Brake, 8-perturbation ball + 16-word ablation, and inhabited `Basin16Cert` (`strang87`, `centerLeBase`, `ballLeBase`) live-checked by `Agda 2.8.0 --cubical --safe --guardedness` | `src/opt/symplectic_color/basin16.rs` |
| **Seamless `rattle simd-opt` CLI & Self-Audit (`v0.4.44`)** | `rattle simd-opt <path> [--isa all\|...] [--emit-basin-agda <out.agda>] [--emit-basin-rattle <out.rt>] [--json]` with fail-closed single-ISA Z3 checks across `rattle/nd_contract.rt` + `rattle/gpu_contract.rt` (`tcb_loc == 9,927`, `0` warnings, `0` `rattle_nd_lint` findings across `src/`) | `src/cli/rattle_cli.rs`, `tests/v0444_symplectic_color_simd_opt_laws.rs` |

---

## What Is New in `v0.4.43` -- Full GPU Machine Parity (`28` Intrinsics, `18` SRs, Liveness Recycling) & Full Cubical Agda <-> Rattle <-> AGX Commutation

| Pillar (`v0.4.43`) | Verified Capability & Receipts | Implementation |
|---|---|---|
| **28-Intrinsic GPU Narrow Waist & Rattle SSOT (`v0.4.43`)** | Canonical `GPU_TAG_*` (`0xA601..=0xA63B`) on `Op::HostEffect` (`0` edits to frozen `src/tcb/`): 5 FP32 transcendentals (`rsqrt`, `exp`, `log`, `sin`, `cos`), 8 SIMDgroup collectives (`simd_sum_{u32,f32}`, `simd_{max,min}_f32`, `simd_broadcast`, `simd_shuffle_xor`, `simd_prefix_sum_u32`, `simd_ballot`), 5 TG SRAM/barrier ops, 6 device atomics, 4 TG atomics; unified strict+permissive SSOT with linear `MemToken` chaining (`advance_mem_barrier`) and fail-closed `MutNoAlias` + `0..32` checks | `src/ir/host_effect.rs`, `src/fe/kernel_fe/{gpu_builtins,strict_expr,permissive_builtins,permissive_expr}.rs` |
| **Full-Machine AGX Lowering & Liveness Recycling (`v0.4.43`)** | Region-scoped `RegionLiveness` + `RegPool` refcounting (`r0..r29`, outer-capture release at `Theta`/`Gamma` exits, `r30` cycle-breaking parallel-copy `Theta` back-edges, `r31` `pred_reg` preservation) compiling 60+-node GPU kernels in `< 20` peak GPRs; all 18 hardware `AGX_SR_*` registers (`sr80..sr97`) + minimal MSL signatures + `threadgroup uint _zero_tg[2048]` | `src/asm/agx/{grid_lower,grid_lower_gpu,grid_util,mod}.rs` |
| **Compiler-Output AGX Z3-TV & 64-Lane Multi-TG Parity (`v0.4.43`)** | `uf_tg_barrier(tg_mem, barrier_epoch)` with symmetric divergent-barrier checks inside `Op::Gamma`, exact `atomic_rmw_u32` old-value return + store, distinct per-op `SimdOp`/`FCvt` UFs, honest `qf_abv` / `qf_aufbv_gpu_uf` / `qf_aufbv_fp_uf` tiers, lockstep `[2, 1, 1] x [32, 1, 1]` 64-lane multi-TG `AgxDevice` parity, and `7/7` laws with live `UNSAT -> SAT` knockouts directly on compiled `art.agx_code` | `src/asm/agx/grid_verify/{gpu_ops,mod,parity,smt_agx,smt_rvsdg}.rs`, `tests/v0443_agx_full_gpu_machine_laws.rs` |
| **Full Cubical Agda `2.8.0` <-> Rattle <-> AGX Commuting Square (`v0.4.43`)** | `--cubical --safe --guardedness` (zero `postulate`) lowering and deterministic `#![dialect(Rust)]` emission for `BufR`/`BufRW`, `F32`/`I32`/`U32`/`U64`/`Bool`, `if`, descending `foldN` vs ascending `forLoop` (`13210` vs `10123` non-commutative witness), and all 28 `GPU_TAG_*` intrinsics; exact `Path A == Path B` (`z3_icf == true` + 64-lane `AgxDevice` bit-equality) via `zero agda compile --target metal --emit-rattle --emit-agx --tv` | `src/fe/agda/{lower,lower_grid,emit_rattle,emit_rattle_eval,emit_rattle_grid}.rs`, `src/cli/agda_cli.rs`, `tests/v0443_agda_rattle_metal_full_commute_test.rs` |
| **Seamless Rattle E2E Prove & Audit (`v0.4.43`)** | `zero rattle <file.rt\|file.agda\|dir>` + multi-call `rattle` symlink (`argv[0] == "rattle"`), GPU auto-routing in `zero verify <file.rt>`, and fail-closed E2E proving in `zero audit <file.rt>`; self-hosted `rattle/nd_contract.rt` (6 CPU Nd fns, `0` spills) + `rattle/gpu_contract.rt` (4 GPU fns, Z3-TV + 64-lane multi-TG parity, `0` lint findings) | `src/fe/rattle/e2e_audit.rs`, `src/cli/rattle_cli.rs`, `rattle/gpu_contract.rt` |
| **Strict Invariants Held (`v0.4.43`)** | `#![forbid(unsafe_code)]`, frozen `src/tcb/` (`9,927` LOC, `23` files, max `36,225 B < 40 KiB`, `+0` LOC drift), every `src/**/*.rs` strictly `< 40,000 B`, `0` compiler warnings, `online_elf_bisim=5/5`, `lean_locks=8/8`, `agda_locks=23/23`, `dudect_ct_pass=true` | `zero check-tcb --full-chain`, `agda.lock` |

---

## What Is New in `v0.4.42` -- Raw Apple AGX/Metal TV, Agda->Rattle->AGX Closure, Portable Provenance & SOC 2 Gate

| Pillar (`v0.4.42`) | Verified Capability & Receipts | Implementation |
|---|---|---|
| **Full Raw Apple M2 Max G14X AGX / Metal Compilation (`v0.4.42`)** | Unified `--target agx\|metal\|metal-agx\|apple-m2-max-agx` and `--emit-agx <out.agx\|.binarch\|.metal>` across `zero verify` and `zero compile`; mixed scalar + buffer-backed grid/loop/branching `.rt` units (`<stem>.<fn_name>.<ext>` multi-function emission); native `e0_topk`, `i2_swar`, `rrf_fuse` kernels, 32-lane SIMT `AgxDevice` VM, and macOS `tools/zero_agx_dispatch.m` helper | `src/asm/agx/{binarch,device,device_mem,e0_topk,eval,grid_lower,grid_util,i2_swar,isa,lower,mod,rrf_fuse}.rs`, `src/cli/agx_target.rs`, `tools/zero_agx_dispatch.m` |
| **Raw-Byte AGX Z3 TV & 64-Lane Differential Parity (`v0.4.42`)** | `decode_agx_insn` decodes emitted `art.agx_code` bytes verified against `locate_agx_code(&art.binarch_bytes)`; honest `proof_tier=qf_abv` / `qf_aufbv_fp_uf`, explicit SIMT `exec_mask` and `exec_stack` underflow fail-closed modeling, 146-byte `ZICF0001` sealing, and 64-lane `AgxDevice::dispatch_binarch` parity | `src/asm/agx/grid_verify/{mod,parity,smt_agx,smt_rvsdg}.rs` |
| **Cubical Agda -> Locked Rattle `.rt` -> Raw AGX Closure (`v0.4.42`)** | `zero agda compile --target agx --emit-rattle <out.rt> --emit-agx <out.agx>` emits deterministic `#![dialect(Rust)]` `.rt`, enforces fail-closed 32-vector carrier parity (`I8..I64`, `U8..U64`, `Bool`, `Cast`, `Gamma`, logical `Ushr` vs arithmetic `Shr`), and runs mandatory 32-lane `verify_agx_single_axiom_parity` in both `zero agda compile` and `zero agda saturate` | `src/fe/agda/emit_rattle.rs`, `src/cli/agda_cli.rs` |
| **Portable Embedded Lean/TCB Provenance (`v0.4.42`)** | Standalone `zero-cli` verifies compile-time embedded `ZeroAxioms.lean` + `8/8` locked Lean specs + `23` frozen `src/tcb/` modules (`tcb_loc == 9,927`) strictly when `lean/` or `src/` report `ErrorKind::NotFound`, failing closed on on-disk tamper, partial delete, broken symlink, or `EACCES` | `src/cli/mod.rs`, `src/cli/scorecard/dudect.rs` |
| **SOC 2 CC6/CC7/CC8 Audit Gate & Debt Baseline Ratchet (`v0.4.42`)** | `zero audit --soc2 [--maat-lint-js] [--emit-soc2-sql] [--publish-soc2]` and `--emit-debt-baseline` / `--no-ledger` with symlink-safe scanning | `src/audit/lint/{soc2_gate,debt_baseline}.rs`, `src/cli/bin_main.rs` |
| **Proof-Carrying `#[optimize(speed\|size\|none)]` Contracts (`v0.4.42`)** | Fail-closed mode parsing with Z3 `QF_BV` `UNSAT` across all 3 modes, `rewrites(none) == 0`, `code_len(size) <= code_len(speed)`, and unknown-mode rejection | `src/fe/kernel_fe/opt_attr.rs`, `src/opt/` |
| **Trim-Paths, Path-Leak Audit, `-C embed-metadata=no` & Hardened Git CLI (`v0.4.42`)** | Canonical `--remap-path-prefix` by default (`--no-trim-paths` opt-out), bit-exact cross-directory SHA-256 reproducibility, `audit_binary_path_leaks` post-audit, Rust 1.101.0 `-C embed-metadata=no` auto-probe, and flag-injection-hardened native `git` CLI fetcher (rejecting leading `-` in URL authority/host and SCP `user@host:rhs`) | `src/cli/native_build/trim_meta.rs` |
| **Wasm `wide-arithmetic` (`0xFC 0x13..=0x16`) Raw-Byte Z3 128-Bit TV (`v0.4.42`)** | `i64.add128`, `i64.sub128`, `i64.mul_wide_s`, and `i64.mul_wide_u` raw-byte Z3 128-bit `QF_BV` translation validation + 146-byte `ZICF0001` (`Wasm32`) sealing | `src/asm/wasm32/wide_arith.rs` |
| **Static Zero-Reallocation & `into_boxed_slice()` Capacity Auditor (`v0.4.42`)** | Capacity-discipline auditing for `Vec::into_boxed_slice()` plus fail-closed `try_into_boxed_slice_no_realloc` | `src/audit/lint/alloc_audit.rs` |
| **Strict Invariants Held (`v0.4.42`)** | `#![forbid(unsafe_code)]`, frozen `src/tcb/` (`9,927` LOC, `23` files, max `36,225 B < 40 KiB`), `online_elf_bisim=5/5`, `lean_locks=8/8`, `agda_locks=23/23`, `dudect_ct_pass=true`, `0` compiler warnings | `zero check-tcb --full-chain`, `agda.lock` |

---

## What Is New in `v0.4.41` -- Flag-Free N-Way Nd Lowering, Native Rattle Linter, `zero-std` & Live Zen 2 Receipts

![zero v0.4.41 Cubical Agda Cache, Cyclic E-Graph Saturation, and Apple AGX Sizes](assets/zero_agda_egraph_flywheel.svg)

![zero v0.4.41 Unified 4-ISA + N-Way Nd FormalTargetIsa Matrix](assets/zero_4isa_formal_matrix.svg)

![zero v0.4.41 Native Rattle .rt Bootstrap, Linter, and Self-Hosted nd_contract.rt](assets/zero_rattle_bootstrap_bench.svg)

| Pillar (`v0.4.41`) | Verified Live Receipt (Zen 2 Core 11 ISO) | Implementation & Law Tests |
|---|---|---|
| **Branchless N-Way Nd & Zen 2 `pext`-Free Eq-Scan (`v0.4.41`)** | `select_nd_width` picks $W^* = 4$ (SHA-256, `11/14` GPRs) and $W^* = 8$ (Shoup-NTT, `9/14` GPRs, `12/16` YMM, `rsp_mem == 0`); all 7 Nd families + `U16x16`/`U32x8`/`U64x4` Eq-Scan (`0` 18-cycle `pext`) proved Z3 `QF_BV` `UNSAT` + `ZICF0001` across 4 ISAs | `src/opt/nd_tile/{mod,width,recognize,lower}.rs`, `src/tv/universal_compiler/nd_tile_tv.rs`, `src/opt/chordal_ra/` idle-XMM GPR spill rescue (`v0441_nd_tile_spill_tv_test` `5/5` PASS) |
| **Native Rattle `#![no_std]` Linter & Self-Hosted `nd_contract.rt` (`v0.4.41`)** | `src/fe/rattle/` split + 4 `PerfRule` checks across `.rt`/`.rs` (`0/0` false positives across `663` files / `304.7k` LOC); self-hosted `rattle/nd_contract.rt` **`m_obs_permille = 1000`**, `6/6` proven, `jcc = 0`, `rsp_mem = 0` | `src/fe/rattle/{mod,parse,emit,lint_nd}.rs`, `src/audit/lint/{perf,mod}.rs`, `rattle/nd_contract.rt` (`v0441_rattle_native_lint_test` `6/6`, `rattle_native_test` `9/9` PASS) |
| **Flag-Free `NativePolicy` Quotient & In-Process Spill Audit (`v0.4.41`)** | Unified `NativePolicy` across all 9 CLI subcommands (`--release` defaults `-C target-cpu=native -C lto=thin -C codegen-units=1`, `--portable` opt-out, universal `--audit-spills`/`--strict-spills`/`--native-nd`); `bin_main.rs` shrunk `38.5 -> 34.8 KiB` | `src/cli/native_build/policy.rs`, `src/cli/spill_audit.rs`, `src/cli/bin_main.rs` (`v0441_native_cli_general_test` `4/4` PASS incl. x86-64 spill-bomb fail-closed) |
| **Pure `#![no_std]` `PackedDbm` & IEEE-754 Catalyze Lift (`v0.4.41`)** | Pure IEEE-754 bitmask predicates (`0` `HostEffect` DBM wipes), generalized `chunks_exact(N)`/`.zip()`/`.rev()`, crate-wide const merge: unmodified BlindCore `e0_ai.rt` **`168 -> 410`** (`proven 2 -> 6`), full crate `260 -> 318` (`proven 48 -> 54`), `zero-std/src/eqscan.rs` **`1000`** (`5/5`) | `src/fe/kernel_fe/permissive_float.rs`, `permissive_{iter,ctrl,expr}.rs`, `src/audit/catalyze/mod.rs` (`v0441_catalyze_nostd_lift_test` `5/5` PASS, `0` fn-name hardcoding) |
| **`zero-std` Companion Library (`v0.4.41`)** | `#![no_std]` `#![forbid(unsafe_code)]`, `0` external deps: `SoaBTree` vs `std::BTreeMap` on Core 11 1M ops: `u64` **`1.20x-2.60x`** (`hit 91.5 ns`, `batch 24.8 ns`, `rsp_mem=0 simd=20`), `str 16B` **`1.49x-2.93x`** (`miss 220.9 ns`, `batch 90.8 ns`), `Arena32` + Pony `Iso<T>`/`Val<T>` | `firmware/zero-std/src/{arena,cap,eqscan,codec,soabtree_u64,soabtree_str}` (`zero_std_laws` `4/4` incl. `100k`-op SplitMix64 differential oracles, `--no-default-features` pure `core` PASS) |
| **Multi-Width Energy-Aware Cyclic E-Graph & SOMA Telemetry (`v0.4.40`)** | `zero_theta_u32_mix`: **`1.953x` faster** (`1.8603 -> 0.9526 ns/iter`, `-38.0%` Z3 TV), `zero_theta_u64_mix`: **`1.585x`**, energy **`-18.0%` to `-37.5%`** across `u32`/`i32`/`u8`/`u64` knockouts, live `v0.4.41` `--h2h-bench` **`3.035x` geom** (`min 1.016x`, `9W/1T/0L`, `0` spills) | `src/opt/egraph/{region_pass,region_cost,region_rewrite}.rs` (`< 15 KiB/file`), `src/opt/leaf_inline/` (`< 17 KiB/file`), `src/cli/h2h_soma/ops/energy.rs` (`"zen2_uop_model"` / RAPL), `tests/wave5_soma_e2e_compression.rs` `3/3` PASS |
| **Native Apple M2 Max G14X AGX GPU Target (`v0.4.40`)** | Seamless `--target agx\|metal-agx\|apple-m2-max-agx` across `zero compile`, `zero verify`, `zero agda compile`, and Rattle `.rt` (`5/5` live M2 Max hardware vectors + `64`-vector `.rt` Single Axiom Law parity) | `src/asm/agx/{binarch,isa,eval,lower,mod}.rs`, `src/fe/rattle/`, `src/cli/agx_target.rs`, `tests/agx_gpu_target_test.rs` `5/5`, `rattle_native_test` `9/9` PASS |
| **Live Region-Local Cyclic E-Graph in Rust Hot-Path** | `theta_distributive_mix`: **`1.868x` faster** (`1.3927 -> 0.7457 ns/iter`), **`-29.6%`** `.text` (`179 -> 126 B`), **`-40.0%`** insns (`55 -> 33`), **`-23.1%`** Z3 TV (`290.1 -> 223.2 ms`), `0/30` `--h2h-bench` insn regressions (`min 1.022x`, `3.023x` geomean, `0` losses) | `src/opt/egraph/region_pass.rs` wired live before `aegraph` in `src/opt/mod.rs` across `root_region`, `Theta`, and `Gamma` (`I64`+`U64`), frozen `tcb::check_rewrites` provenance, `run_commutator_audit` `defect_count = 0` (`tests/opt_cubical_egraph_test.rs` `5/5`, `tests/v0439_live_egraph_and_cutoff_bench_test.rs` `3/3` PASS) |
| **Agda Saturation SSOT Consolidation** | `src/fe/agda/saturate.rs` shrunk **`-61.7%`** (`27,143 B -> 10,418 B`, `0` local E-Graph structs); warm `agda-sync --check` **`16.09 ms`** (**`2.23x`** vs `35.89 ms`, `465x` vs cold), `zero-sentinel` `zc_failed = 0` | `saturate_rvsdg_with_agda_laws` delegates 100% to `crate::opt::egraph` (`fold_constants: false` empty-law knockout), `zero agda <check\|eval\|extract\|lock\|compile\|saturate>`, `agda.lock` `22/22` (`tests/agda_first_class_test.rs` `7/7`, `tests/agda_self_lock_test.rs` `4/4` PASS) |
| **Two-Key SVH-Sound Early Cutoff** | Private-body-edit `--lib` rebuild **`45.02 ms`** (`early_cutoff = 1`) vs `cargo --release --offline` **`55.93 ms`** (**`19.5%` faster than `cargo`**); binary dependents relink cleanly on SVH change (`0` `E0460`) | Beyond-DAG interface-quotient cache (`src/cli/native_build/iface_lex.rs`, `iface_quotient.rs`, `dep_mode` + `dep_svh_key` + `compute_svh_link_needed`, `tests/native_build_early_cutoff_test.rs` `2/2` PASS) |
| **Unified 4-ISA `FormalTargetIsa` & 4-Container SSOT** | `certify_rvsdg_all_formal_isas` drives `x86_64` AVX2, `AArch64` NEON, `Apple Metal 4`, `Wasm32` SIMD128 through one verifier covering `ELF64`, `Wasm32`, `Mach-O ARM64`, `Metal ZMTL` with Metal $\mathbb{Z}/2^{32}\mathbb{Z}$ 64-bit `Cmp(Eq)` fail-closed | `src/tv/icf_pipeline.rs` + `src/cli/icf_cli.rs` (`verify_icf_bytes_with_cert` SSOT) + `src/tv/formal_isa/`, live Z3 `4.15.1` `QF_BV` `unsat` + `146 B` `ZICF0001` knockouts (`icf_pipeline_test` `7/7`, `icf_cli_test` `6/6`, `formal_target_isa_test` `2/2`, `is_compiled_from_test` `7/7` PASS) |
| **Native `.rt` Fixed-Point Bootstrap & 6 Targets** | `4h -> 94.76 s` (`~152x`), `29.52 s` per 209-crate stage (`3.91x`), **`513.9 KiB`** static-PIE binary (`37.03x` smaller), **`109.4 GB/s`** AVX2 | Unified `rattle_lang/` core, Kahn + LPT critical-path scheduler, 6-target native `.rt` (`x86_64`/`aarch64` musl, `aarch64-apple-darwin` Mach-O, `wasm32-unknown-unknown`, `x86_64`/`aarch64-unknown-none`) |
| **Whole-Compiler Hygiene & Frozen TCB** | `87/87` integrated wave tests PASS (`0` warnings under `-D warnings`), `OVER_40000_RS = 0`, `L_tcb == 9,927` (`+0` drift), `0/0` `--perf` (`630` files / `293,623` LOC) | `zero check-tcb --full-chain` (`8/8` Lean, `22/22` Agda, `5/5` online ELF bisim, `dudect_ct_pass = true`), `zero-sentinel` `zc_failed = 0` on `saturate.rs`, `0` path-traversal/TOCTOU findings |

---

## Quickstart

Requirements: Linux `x86_64` with AVX2+FMA, `rustc` (`edition = "2024"`), Z3 `4.15.x` (`z3` in `$PATH` or `ZERO_TV_Z3`), and `binutils` (`objdump`). Optional: Lean `4.36.0` with `leanchecker` and Agda `2.8.0` if you want to re-run `lean/*.lean` or `agda/*.agda` locally.

```bash
# 1. Build zero-cli once (0 warnings, #![forbid(unsafe_code)])
cargo build --release --bin zero-cli

# 2. Cargo-free peak-performance build/run/test (Two-Key early cutoff + agda.lock auto-check)
./target/release/zero-cli build
./target/release/zero-cli run
./target/release/zero-cli test

# 3. Explicit opt-outs (dev profile, portable CPU target, strict IEEE-754 order)
./target/release/zero-cli build --dev --portable --fp-contract=strict

# 4. First-class Cubical Agda: check, saturate, compile to x86_64 or AGX via locked .rt, and sync 23/23 locks
./target/release/zero-cli agda check agda/ZeroAgdaFirstClassQuotient.agda
./target/release/zero-cli agda saturate agda/ZeroBeyondDagFlywheel.agda --fn agdaUnoptPoly
./target/release/zero-cli agda compile agda/ZeroAgdaFirstClassQuotient.agda --fn agdaPoly --target x86_64 --emit-elf out.o --tv
./target/release/zero-cli agda compile agda/ZeroAgdaFirstClassQuotient.agda --fn agdaPoly --target agx --emit-rattle out.rt --emit-agx out.agx
./target/release/zero-cli agda-sync --check

# 5. Raw Apple M2 Max G14X AGX / Metal compilation + raw-byte Z3 TV for Rattle .rt
./target/release/zero-cli compile kernel.rt --target agx --emit-agx out.binarch --tv

# 6. Run full TCB checks: 8/8 Lean locks, 23/23 Agda locks, 5/5 ELF checks, dudect timing
taskset -c 11 ./target/release/zero-cli check-tcb --full-chain --format md

# 7. Verify a proof-carrying ZICF0001 binary, run SOC 2 CC6/CC7/CC8 gate, and audit perf
./target/release/zero-cli verify-icf path/to/binary --json
./target/release/zero-cli audit --soc2 --maat-lint-js --emit-soc2-sql
./target/release/zero-cli --perf src

# 8. Legacy Cargo drop-in wrapper (0 source edits, strict 0-ULP default) and standalone ET_REL ELF64 + Z3 TV
./target/release/zero-cli cargo build --release
./target/release/zero-cli compile path/to/kernel.rs --frontend fast --emit-elf out.o --tv
```

---

## Zen 2 Hardware Benchmarks (`AMD Ryzen 9 3900X`, Core 11 ISO)

All benchmarks below ran on an **AMD Ryzen 9 3900X** (Zen 2, `AVX2 + FMA3 + BMI1/BMI2`, Linux `x86_64`) pinned to isolated Core `11` (`taskset -c 11`), with direct `#[cold] extern "C"` tail calls (`0` `__zw_cold` wrapper trampolines, `5`-byte direct `rel32`, Full RELRO `BIND_NOW`) and zero hot-loop register spills.

### All 42 Live Compiled Kernels & Compilation Quality (`v0.4.41` -- Runtime Speed & Binary Size)

![zero v0.4.41: All 42 Live Compiled Kernels Runtime Speedup and Instruction Density](assets/charts/all_compiled_kernels_v0439.svg)

![zero v0.4.39 Compilation Quality: Smaller Binaries, Code Density, and Qdrant 9/9 AVX2 Sweep](assets/charts/code_quality_and_binary_size_v0439.svg)

- **All 10 Real-World Zipf Kernels (`v0.4.39` live):** `3.023x` geomean vs `rustc -O3` (`2.012x` winsorized, **`2.246x` strict-SIMD geomean**, `min = 1.022x`, `9` wins / `1` tie / `0` losses, `0` spills; `nostd_memchr_u8` hits `45.54x` scalar / `1.52x` vs SIMD peer; `soma_virtio_queue_avail` `6.79x`; `nostd_hex_encode` `1.62x`; `nostd_utf8_ascii_scan` `1.35x`).
- **All 4 AVX2+FMA3 SGEMM Sizes (`v0.4.39` live):** `4/4` wins vs OpenBLAS 1T (`119.7..124.3 GF/s`, `1.017x..1.219x` OpenBLAS 1T, `1.18x..3.43x` vs `rustc -O3`, `0` spills, `0.00e0` max error).
- **All 25 1D / 4-Block / 0D Batch Kernels + Cyclic E-Graph (`v0.4.39` live):** `backward_deque_idx` `5.94x`, `slice_acc_i32` `5.84x`, `backward_deque_idx_16` `3.00x`, `idct8_1d_combine` `2.53x`, `cyclic_slice_acc` `2.43x`, and live cyclic E-Graph `theta_distributive_mix` **`1.868x`** faster (`179 -> 126 B` `-29.6%` `.text`, `55 -> 33` `-40.0%` insns).
- **Smaller Binaries & Code Density:** `zero-rattle` `513.9 KiB` static-PIE (`37.03x` smaller than `19.03 MiB` dynamic Rust), Zed `streaming_diff` `.text` **`-194 KiB`**, `theta_distributive_mix` **`-29.6%`** `.text` / **`-40.0%`** insns, Qdrant batched **`-24 MiB`** transpose buffer eliminated, `0` hot-loop spills across `40/40` kernels.

### 0. Top-10 Rust App Benchmarks & Binary / Code Quality

![zero Unmodified Top-10 Rust Speedups and Cargo-Free Monorepo Builds](assets/charts/top10_e2e_and_cargofree_v0431.svg)

![zero Sub-Function AVX2 Loop Lifting on Unmodified Zed and Meilisearch arroy](assets/charts/zed_meilisearch_e2e_v0431.svg)

- **Zed `streaming_diff`:** We ran `zero` on unmodified Zed `streaming_diff` and cut wall time by `4.39x` to `5.14x` across all 4 Criterion benchmarks on Core 11 (`9.52` down to `1.85 ms`, `47.15` down to `9.80 ms`, `106.98` down to `24.05 ms`, and `100.09` down to `22.81 ms`), shrank `.text` by `194 KiB`, and passed `ITERATIONS=500` randomized diff tests ([stock SVG](assets/flamegraphs/zed_sdiff_rustc.svg) vs [`zero` SVG](assets/flamegraphs/zed_sdiff_zero.svg)).
- **Meilisearch `arroy v0.9.0`:** We ran `zero` on unmodified Meilisearch `arroy` LMDB ANN builds and cut `384d` index build time from `1,203.3` down to `652.1 ms` (`1.845x`, exact Recall@10 `0.4125`) and `1536d` index build time from `2,129.7` down to `1,381.9 ms` (`1.541x`, exact Recall@10 `0.9900`) ([stock SVG](assets/flamegraphs/meilisearch_arroy_rustc.svg) vs [`zero` SVG](assets/flamegraphs/meilisearch_arroy_zero.svg)).
- **Syscall and C++ Benchmarks:** On `ripgrep 16.0.0` (`75.5%` Linux VFS syscalls) and `freya` with `freya-skia-safe` (`~80%` C++ `libskia.a`, `91/91` tests passing), `zero` matched stock `rustc -O3` at `0.988x..1.012x` with zero regressions.
- **Cargo-Free Multi-Crate Workspace Builds:** `zero build` and `zero test` handle workspace member globs (`crates/*`, `**`), `exclude`, `default-members`, `[[bin]]`/`[[test]]` headers, dotted dependency keys (`foo.workspace = true`), `[lib] name` crate aliases, host `cfg(...)` pruning of uncached target dependencies (`wasm32` `js-sys`), cached `~/.cargo/git/checkouts` workspace inheritance, `links` `DEP_*` build-script environment variables, `CARGO_TARGET_DIR`, `--offline`/`--frozen` flags, and Two-Key SVH-sound early cutoff (`v0.4.38`). We compiled **`typst 0.15.1`** (`361` crates, `20` git deps, `openssl-sys` -> runnable `61 MiB` `typst` binary), **`zed`** (`200` crates, `2/2` tests), **`uv`** (`117` crates), **`freya-engine`** (`52` crates), and **`ripgrep 16.0.0`** (`39` crates -> runnable `11 MiB` `rg` binary in `9.75 s`) without `cargo`, with full tables in [docs/CARGO_FREE_AND_TOP10.md](docs/CARGO_FREE_AND_TOP10.md).

### 1. Default `zero build` (`0` Flags, `0` `unsafe`) vs Stock Qdrant `v1.20.3` `unsafe` AVX2+FMA

We stripped `cargo` from `$PATH` and compiled unmodified safe Rust (`#![forbid(unsafe_code)]`) Qdrant `v1.20.3` workloads using bare `zero build` with zero flags. We enable `-C target-cpu=native`, tree-FMA, `HarleySeal8x32` `3:2` CSA, direct `#[cold] extern "C"` calls (`0` wrapper trampolines), and row-major `4x24` batched SGEMM by default without copying or transposing Qdrant's `[4096, 1536]` buffer. We report 5-round interleaved Core 11 medians alongside true cold (`ZERO_TV_CACHE=0`) and warm-TV compile times:

| Target (`4,096` docs x `d = 1536`, `0` `unsafe` in `zero`) | Cold Compile (`ZERO_TV_CACHE=0`) | Warm-TV Compile | Core 11 Wall (ms) | Speedup vs `unsafe` AVX2 | Parity (`int` / `fp_top`) |
|---|---:|---:|---:|---:|---|
| **Stock Qdrant `unsafe` AVX2+FMA** (`cargo --release`) | `566.9 ms` | -- | `173.36 ms` | `1.0000x` | ref (`03b4a76e37b0bd93` / `1e04bd4104fb64ba`) |
| **`zero build` Batched Search** (`0` flags, zero-transpose `Q * DB^T`) | `2,745.0 ms` | **`504.4 ms`** (`1.12x` faster than `cargo`) | **`47.84 ms`** (`49.40 ms` cold `+1.55 ms` norms) | **`3.6235x`** (**`3.5097x`** one-shot cold) | Exact match (`f32=8.55, u8=16.14, bq=23.21 ms`, `40.3 MiB` RSS) |
| **`zero build` 1-by-1 Query Loop** (`0` flags, DDR4-bound `1x1`) | `2,777.3 ms` | **`565.1 ms`** | **`158.43 ms`** | **`1.0942x`** (`4.06x` vs safe `rustc`) | Exact match (`0`-ULP int/byte) |

- **Direct `extern "C"` Calls & Updated Flamegraphs:** Moving `#[cold]` onto `extern "C"` declarations removes `__zw_cold` jump stubs while keeping zero stack spills on short slices, and compiled ELF64 symbols use the `__zero_kernel_*` prefix. Full-stack `997 Hz` flamegraphs below place `[zero AVX2]` kernels directly under `main` (`75` samples on batched Qdrant vs `208` samples on Qdrant `unsafe` AVX2+FMA and `1,122` on safe `rustc`).
- **Row-Major Batched SGEMM (`NT`, `+0` TCB LOC):** Row-major B loading in the `4x24` AVX2, `6x16` AVX2, and `8x32` AVX-512 SGEMM loops packs database rows directly from Qdrant's `[4096, 1536]` buffer and matches transposed `NN` output at `0`-ULP, removing the `33.5 ms` transpose copy and `24 MiB` buffer to lift one-shot cold Qdrant speedup from `2.10x` to **`3.5097x`** (`49.40 ms` total including `1.55 ms` doc norms, `3.6235x` online at `47.84 ms`) at `40,268 KiB` Peak RSS.
- **Broader Rust Crate Support & Bug Findings:** Across `48,287` functions (`1.63M` lines of Rust) in `ripgrep`, `alacritty`, `tauri`, `meilisearch`, `typst`, `uv`, `deno`, `rustdesk`, and `zed`, full System V AMD64 `HostBarrier` calling conventions (`GPR[0..6]`, stack arguments, `XMM[0..8]`, `Vec` returns), dead-arg parallel-move pruning, unsigned `u64` to `f32`/`f64` conversion, and `agda/ZeroSysvAbiSubspace.agda` dropped `HostBarrier` rejections from `82` to `0`, cut duplicate-destination register errors from `31` to `4`, and compiled `+89` more functions across six repos (`4,196` to `4,285`).
- **Cargo-Free Workspace Feature Unification, `as_chunks` 64B AVX2 Zero-Scan & Bit-Parallel DP:** Monotone fixed-point feature unification (`default-features = false`, `dep:`, weak `d?/g` vs strong `d/g`), host `rustc --print cfg` target filtering, `-p`/`--package`, `--lib`, `--locked`, `[build-dependencies]`, `[workspace.dependencies]`, `[workspace.lints.rust]`, `"2015"` edition fallback, `-C metadata` for multi-version crates, MIR lowering for `slice::as_chunks::<N>()` into Z3-verified `64 B` dual-pipe AVX2 `vpor` loops (`352 B`, `0` spills), and bit-parallel edit-distance lowering (`delta_transport.rs`, `delta_bitpar.rs`).
- **Pipelined `.rmeta` Builds & Faster Compilation:** Ready-queue Kahn DAG scheduling streaming `rustc --emit=metadata,link --json=artifacts` `.rmeta` events, in-process `FpContractGuard`, `-C embed-bitcode=no`, global `rustc -vV` caching, content-addressed `alive_slice` Z3 receipts, and isolated-stub MIR extraction (`stub_mir.rs`) cut clean `zero build` on Qdrant Batched to **`504.4 ms`** (`1.12x` faster than `cargo --release` at `566.9 ms`), `ureq-proto-0.7.2` by `37.4%` (`5,939.5 ms -> 3,716.9 ms`), and `Qdrant 1x1` by `22.5%` (`729.2 ms -> 565.1 ms`).
- **Faster Cold Z3 Checks & Full Float Coverage:** Phase- and bit-slice-split loop queries cut true cold (`ZERO_TV_CACHE=0`) compile time on Qdrant from `39,834.1 ms` down to `2,745-2,777 ms` (`14.3x` faster), with early-exit `BytePredScan` TV restored (`qrcodegen` at `72.09 ms` = `90.0x` vs `rustc -O3`, `ureq-proto` at `61.89 ms` = `4.82x`). Native `f64`, `f32`, `bf16`, `f16` (F16C), and unsigned `u64->f32/f64` conversions all run bit-exact on Zen 2.

### 2. Whole-Project Benchmarks Across 5 Real Rust Domains (5 Metrics + Flamegraphs)

![zero vs rustc -O3: End-to-End Program Speedup and Compilation Time](assets/charts/e2e_zero_vs_rustc.svg)

We timed 5 interleaved unprofiled rounds on Core 11 using `/usr/bin/time -v` and per-op latency histograms, then ran a separate `997 Hz` `SIGPROF` sampling pass to generate 11 interactive SVG flamegraphs (`ZERO_WRAP_ALL=1 zero cargo build --release`, zero upstream edits, bit-exact output parity). Full per-mode latency tables and all 11 interactive SVG flamegraphs appear in [docs/E2E_BENCHMARKS.md](docs/E2E_BENCHMARKS.md).

| Domain & Project | Build | Wall (ms) | Speedup | Latency `p50 / p95 / p99` (`us`) | Throughput | Peak RSS (`KiB`) | Stripped ELF / `.text` (`B`) | CPU% (`user/sys`) | Flamegraph |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| **QR Code Batch** (`qrcodegen-1.8.0`) | Stock `rustc -O3` | `6,487.8` | `1.000x` | `2549.2 / 2598.5 / 3681.9` | `400.1 ops/s` (`277.0 MiB/s`) | `2,560` | `445,512 / 324,272` | `99%` (`6.48/0.00`) | [SVG](assets/flamegraphs/qrcode_rustc.svg) |
| **QR Code Batch** (`qrcodegen-1.8.0`) | **`zero` (`0`-ULP)** | **`73.2`** | **`88.667x`** | **`15.0 / 18.2 / 447.2`** | **`35,479.0 ops/s`** (`24.0 GiB/s`) | **`2,528`** | `446,304 / 325,120` | `100%` (`0.07/0.00`) | [SVG](assets/flamegraphs/qrcode_zero.svg) |
| **HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | Stock `rustc -O3` | `298.5` | `1.000x` | `77.4 / 81.3 / 83.1` | `12,863.2 req/s` (`1.03 GiB/s`) | `3,568` | `574,152 / 400,528` | `99%` (`0.29/0.00`) | [SVG](assets/flamegraphs/ureq_http_rustc.svg) |
| **HTTP/1.1 Framing** (`ureq-proto-0.7.2`) | **`zero` (`0`-ULP)** | **`63.0`** | **`4.738x`** | **`16.4 / 17.2 / 20.3`** | **`60,948.5 req/s`** (`4.89 GiB/s`) | **`3,536`** | **`573,864`** `/ 401,072` | `98%` (`0.06/0.00`) | [SVG](assets/flamegraphs/ureq_http_zero.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | Safe `rustc -O3` | `631.8` | `1.000x` | `614.2 / 4584.4 / 4600.8` | `658.4 QPS` (`6.53 GiB/s`) | `39,372` | `435,416 / 320,704` | `100%` (`0.64/0.01`) | [SVG](assets/flamegraphs/qdrant_safe_rustc.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | `unsafe` AVX2+FMA | `159.8` | `3.954x` | `236.6 / 904.3 / 925.9` | `2,603.4 QPS` (`25.81 GiB/s`) | `39,424` | `437,816 / 323,072` | `99%` (`0.17/0.01`) | [SVG](assets/flamegraphs/qdrant_unsafe_avx2.svg) |
| **Vector Search** (`Qdrant v1.20.3`) | **`zero` Safe** | **`155.8`** | **`4.056x`** (`1.026x` vs AVX2) | **`192.8`** `/ 915.4 / 936.5` | **`2,670.7 QPS`** (`26.48 GiB/s`) | **`39,296`** | `439,208 / 324,272` | `99%` (`0.16/0.01`) | [SVG](assets/flamegraphs/qdrant_zero_safe.svg) |
| **Text Transcoding** (`charset` + `encoding_rs`) | Stock `rustc -O3` | `350.9` | `1.000x` | `24.5 / 35.3 / 38.8` | `35,016.4 docs/s` (`576.1 MiB/s`) | `4,376` | `620,664 / 346,096` | `100%` (`0.35/0.00`) | [SVG](assets/flamegraphs/charset_encoding_rs_rustc.svg) |
| **Text Transcoding** (`charset` + `encoding_rs`) | **`zero` (`0`-ULP)** | **`329.9`** | **`1.064x`** | `26.1 /` **`29.8 / 34.1`** | **`37,242.7 docs/s`** (`612.7 MiB/s`) | `4,488` | `621,544 / 347,152` | `100%` (`0.33/0.00`) | [SVG](assets/flamegraphs/charset_encoding_rs_zero.svg) |
| **XML + Demangle** (`xml` + `binfarce`) | Stock `rustc -O3` | `328.5` | `1.000x` | `321.3 / 331.8 / 337.7` | `3,312.4 ops/s` (`180.6 MiB/s`) | `4,920` | `580,808 / 429,520` | `99%` (`0.33/0.00`) | [SVG](assets/flamegraphs/xml_demangle_rustc.svg) |
| **XML + Demangle** (`xml` + `binfarce`) | **`zero` (`0`-ULP)** | **`307.9`** | **`1.067x`** | **`291.9 / 300.2 / 306.7`** | **`3,533.2 ops/s`** (`192.6 MiB/s`) | `5,012` | **`580,616`** `/ 429,840` | `100%` (`0.30/0.00`) | [SVG](assets/flamegraphs/xml_demangle_zero.svg) |

![Qdrant Stock unsafe AVX2+FMA Flamegraph](assets/flamegraphs/qdrant_unsafe_avx2.svg)

![Qdrant zero Batched Q*DB^T Flamegraph](assets/flamegraphs/qdrant_zero_nt.svg)

![ureq-proto HTTP/1.1 Stock rustc Flamegraph](assets/flamegraphs/ureq_http_rustc.svg)

![ureq-proto HTTP/1.1 zero Flamegraph](assets/flamegraphs/ureq_http_zero.svg)

### 3. Qdrant `v1.20.3` 3-Way Kernel Benchmarks (`d = 1536`, 9 Rounds) & SGEMM

On verbatim safe Qdrant `v1.20.3` kernels at `d = 1536`, `zero` beats Qdrant's hand-written `unsafe` AVX2+FMA code on **`9/9` kernels** on both Core 11 (`1.002x..1.841x`) and Core 0 (`1.006x..1.842x`), with `4.436x..40.436x` speedup over safe `rustc -O3` (`333/333` output checks passing, `max_ulp = 1.7438` matching `unsafe` AVX2 vs `20.8610` scalar `rustc`, 9 symbols, zero `push`/`pop`/GOT). On `--h2h-bench` Core 11, `zero` reaches a `3.010x` geometric mean over `rustc -O3` (`9` wins, `1` tie, `0` losses) and `126.57 GF/s` on `512x512` `f32` SGEMM (`94.7%` of Zen 2 peak, `1.015x` OpenBLAS 1T, `0.00e0` max error).

| Kernel (`d = 1536`) | Core 11 ISO vs Safe `rustc` | Core 11 ISO vs Qdrant `unsafe` AVX2 | Core 0 vs Qdrant `unsafe` AVX2 |
|---|---:|---:|---:|
| `dot_similarity_f32` | `17.251x` | **`1.008x`** | **`1.010x`** |
| `euclid_similarity_f32` | `17.063x` | **`1.002x`** | **`1.006x`** |
| `cosine_similarity_bytes` | `4.781x` | **`1.018x`** | **`1.017x`** |
| `dot_similarity_bytes_i32` | `5.459x` | **`1.141x`** | **`1.146x`** |
| `dot_similarity_bytes` | `5.087x` | **`1.094x`** | **`1.095x`** |
| `euclid_similarity_bytes_i32` | `8.708x` | **`1.115x`** | **`1.115x`** |
| `euclid_similarity_bytes` | `8.279x` | **`1.088x`** | **`1.090x`** |
| `xor_popcnt_u64` | `4.436x` | **`1.841x`** | **`1.842x`** |
| `xor_popcnt_u8` | `40.436x` | **`1.207x`** | **`1.212x`** |

---

## Scope & Known Limits

| Area | How `zero` Checks It | Known Limit |
|---|---|---|
| **Beyond-DAG & Cargo-Free Builds** | Native `zero build`/`run`/`test` with Two-Key SVH-sound interface-quotient early cutoff (`src/cli/native_build/`) + `agda.lock` auto-check + legacy `zero cargo` (`RUSTC_WRAPPER`) | Not a full `rustc` replacement; generics, async state machines, proc-macros, and trait-heavy code compile untouched via `rustc`. |
| **First-Class Cubical Agda & Cyclic E-Graph** | `zero agda <check\|eval\|extract\|lock\|compile\|saturate>`, `23/23` `--cubical --safe` modules pinned in `agda.lock` + `src/cli/agda_sync.rs` (`17 ms` warm cache = `465x`), `23` modular `u64` E-Graph laws (`src/opt/egraph/`), deterministic `#![dialect(Rust)]` AGX closure (`emit_rattle.rs`, 32-lane `verify_agx_single_axiom_parity`) | E-Graph saturation is untrusted search validated fail-closed by `src/tcb/` and Z3 `QF_BV`; Agda surface lowering covers the pure finite-width arithmetic, polynomial, and tensor fragment. |
| **Short Slices (`len < 32`)** | Break-even dispatch cutoff (`DispatchCost`, `ZeroPhiMasterSpec.lean`) | Source-level Rust bridging still costs about 1 cycle on `len = 1..8` (`charset` `0.9455x`, `xml-no-std` `0.9790x`, Qdrant `dot_bytes_i32 d=1` `0.902x`). Removing that last cycle requires hooking directly inside `rustc`/LLVM MIR. |
| **TCB, Lean `4.36.0` & Cubical Agda `2.8.0`** | Frozen `9,927` LOC across `23` files (`src/tcb/`, max `36,225 B < 40 KiB`, `+0` LOC drift), `8/8` SHA-256 locked Lean specs (plus embedded standalone `zero-cli` provenance strictly on `ErrorKind::NotFound`), `23/23` `--cubical --safe` Cubical Agda modules (`agda.lock`) plus extracted VEX (`vex_basis_gen.rs`), `1,128 B` ISLE basis (`basis_gen.rs`), and `130`-vector adversarial fuzzer (`agda_fuzzer_gen.rs`) | Core checker modules beyond the extracted VEX/ISLE tables are conformance-tested against Lean specs rather than full code extraction from Lean. |
| **Unified 4-ISA + Raw AGX Machine Code Checks** | `FormalTargetIsa` narrow waist (`src/tv/formal_isa/`) unifying `x86_64` AVX2/AVX-512, `AArch64` NEON, `Apple Metal 4`, and `Wasm32` SIMD128 (plus `sBPF v2`), plus raw Apple M2 Max G14X AGX (`decode_agx_insn`, `locate_agx_code(&art.binarch_bytes)`, honest `proof_tier=qf_abv` / `qf_aufbv_fp_uf`, 64-lane `AgxDevice::dispatch_binarch` parity, 146-byte `ZICF0001` certs) | On Linux hosts, Apple AGX kernels execute on the deterministic 32-lane SIMT `AgxDevice` VM rather than physical Apple GPU hardware (macOS dispatch uses `tools/zero_agx_dispatch.m`); `ZeroQdrantFpSpec.lean` models Higham FMA rounding bounds rather than bit-level machine-code FMA rounding. |
| **Memory, Timing, SOC 2 & Hardware** | Bounds, initialization, alias checks, constant-time SHA-256 (`ct_eq_bytes`), canonical symlink root containment (`0` path-traversal/TOCTOU findings), symlink-safe `zero audit --soc2` + debt baseline ratchet, and `dudect` Welch `\|t\| < 4.5` constant-time probes | Assumes caller honors `&mut` non-aliasing and covers architectural UB and timing checks, not speculative execution (`Spectre` v1/v4). Physical benchmarks are from Linux `x86_64` AMD Zen 2 (`AVX2+FMA+BMI2`); `AVX-512` is checked via TCB, Z3, and our ISA test suite. |

See [docs/USAGE_AND_BEST_PRACTICES.md](docs/USAGE_AND_BEST_PRACTICES.md) for CLI workflows, best practices, and core ideology, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the updated `v0.4.44` module walkthrough, [docs/CARGO_FREE_AND_TOP10.md](docs/CARGO_FREE_AND_TOP10.md) for Cargo-free monorepo and Top-10 Rust benchmarks, [docs/E2E_BENCHMARKS.md](docs/E2E_BENCHMARKS.md) for 5-domain E2E receipts, [CHANGELOG.md](CHANGELOG.md) for full version history, and [CONTRIBUTING.md](CONTRIBUTING.md) for local build, test, and issue steps.

---

## License

`zero` is available under the PolyForm Noncommercial License 1.0.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)), and commercial licenses are available from Blind Labs (https://blindlabs.ai).
Copyright 2026 Blind Labs (https://blindlabs.ai).
