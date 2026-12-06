# RFC v2.0: Intrinsic IIA Closed-Loop Lowering & SCC-Coupled IR Selection

- **Status:** Hardened Architecture Specification (`v2.0`, superseding `v1.0` after full-rank Sovereign Fugue audit)
- **Scope:** `firmware/zero/src/{fe,opt,asm/isle,cli}` (zero changes to hermetic `src/tcb/` soundness boundary)
- **Target:** Close every remaining architectural sin across intra-backend selection ($[S_i, S_j] = 0$), cross-stage IR/lowering phase ordering ($[\mathrm{Opt}_{\mathrm{IR}}, \mathrm{Sel}_{\mathrm{ASM}}] = 0$), and interprocedural call-graph coupling ($[\mathrm{Lower}(\mathrm{caller}), \mathrm{Lower}(\mathrm{callee})] = 0$) while preserving Arrow IIA, taint-tracked constant-time security, and Zen 2 L1i/uop-cache capacity.

---

## 1. Story of the Six Sins Closed by `v2.0`

`zero` `v0.3.1` unified `8` crates into one zero-dependency `#![forbid(unsafe_code)]` crate (`0/0/0` global unlocked clones, `6/6` Lean 4.36.0 `leanchecker --fresh`, `8/8` locked SHA-256 digests, `13` live SOMA monoid hits with `0` parity mismatches, and `Holdout_9`/`Holdout_10` soundness). Yet our live silicon forensics (`#1846`-`#1856`) and full-rank `14`-master audit uncovered **six architectural sins** -- two inside `v0.3.1` and four subtle flaws hidden inside our own initial `RFC v1.0` draft -- that `v2.0` closes permanently:

1. **Sin 1 -- Intra-Backend Precedence Waterfall (`src/asm/isle/simd.rs:32-61`):**
   Chaining `6` overlapping SIMD/loop selectors (`sgemm_avx2`, `monoid_avx2`, `simd_loop`, `vec_algebra_avx2`, `u8x32_batch`, `lower_unrolled_simd`) via `if let Some(...)` made output depend on declaration order ($[S_i, S_j] \neq 0$). In `#1856`, `vec_algebra_avx2` (1x-unrolled, `vpmuludq`) intercepted `1d:cyclic_slice_acc_4096` four lines ahead of `simd_loop` (4x-unrolled, ring-hoisted `hoisted_mul` + `hoisted_add`), causing a silent `2.5x` cliff (`0.470 c/e`). Meanwhile `src/asm/isle/cost.rs` already had an 11-CPU `CpuCostModel` that `select_function` erased down to `ArchProfile`.
   - **Closure:** Replace the waterfall with an order-independent tournament parameterized by real `TargetCpu` over actual compiled machine paths.

2. **Sin 2 -- Open-Loop, Context-Blind IR Generation (`src/opt/mod.rs:66-240` & `src/fe/`):**
   `prove_and_optimize`, `prove_and_optimize_strip_mined(..., vec_lanes)`, and `batch_lift_0d_to_1d` committed destructively to ONE RVSDG topology before backend lowering (`#1850`-`#1853`), while `kernel_fe` (`0.1 ms` Tier-A parser) and `mir_bridge` (`rustc --emit=mir`) duplicated RVSDG construction idioms.
   - **Closure:** Keep BOTH orthogonal frontends while unifying RVSDG emission behind `src/fe/builder.rs` (`RvsdgBuilder`), and replace destructive single-path optimization with a Danger-gated bounded IR frontier $\mathcal{G}(f, \Gamma)$ ($|\mathcal{G}| \le 4$ on hot loops; `1` path on cold straight-line functions).

3. **Sin 3 -- Arrow IIA Violation in `RFC v1.0`'s Relative Regret Formula (`Kenneth Arrow`, `S4a`):**
   `RFC v1.0` proposed scoring $J(p; \mu_{\Gamma}) = \sum_b w_b C(p, N_b) + \lambda \max_b (C(p, N_b) - \tau C_{\mathrm{best}}(N_b))$. Because $C_{\mathrm{best}}(N_b)$ depends on the candidate menu, injecting a third candidate $d$ that looks fast at $N = 4$ in Tier-A and then dies in TCB shifts $C_{\mathrm{best}}(4)$ and flips the winner between two valid plans $a$ and $b$!
   - **Closure:** Delete extrinsic $C_{\mathrm{best}}(N_b)$ completely! Rank exclusively by **purely intrinsic coordinates** of $(p, \mu_{\Gamma})$ (`expected_mc_zipf` + `worst_bucket_mc`), guaranteeing exact **Independence of Irrelevant Alternatives (IIA)** alongside $S_k$ permutation invariance.

4. **Sin 4 -- Blind Tier-A Eviction Before Encoding & TCB (`Agner Fog`, `S0a` + `Rolf Landauer`, `S*1`):**
   `RFC v1.0`'s `Tier-A Top-2 -> Tier-B` pruned Rank #3 before exact `x86_64` byte-length and `32 B` Zen 2 uop-cache window accounting -- missing the exact `disp32` / `push rbx` silicon cliffs seen in `#1846` while violating IIA if Rank #1/#2 later fail TCB.
   - **Closure:** Use **Exact Verified Pareto Dominance Pruning**: discard candidate $q$ ONLY when an *already-TCB-verified* candidate $p$ strictly dominates $q$ on every intrinsic coordinate. Cold/unique-basin functions (`~95%` of real crates) still compile `1` path in `< 20 us`, while overlapping hot loops encode and TCB-verify every non-dominated Pareto candidate (`<= 2..3` plans).

5. **Sin 5 -- Caller-Callee Deadlock & Global L1i Pollution (`Cliff Click`, `S1a` + `Ulrich Drepper`, `S0b` + `Polly Matzinger`, `S*2`):**
   Computing `caller_live_vecs` once top-down before lowering creates $[\mathrm{Lower}(\mathrm{caller}), \mathrm{Lower}(\mathrm{callee})] \neq 0$, and per-function 2-way multi-versioning without a module cap thrashes Zen 2's `32 KiB` L1i cache and BTB.
   - **Closure:** Compile in **bottom-up call-graph SCC topological order** (`callees -> callers`), exporting immutable `CalleeSummary` contracts, and enforce a **hard module-wide L1i multi-versioning governor** (`multi_version_budget_bytes <= 8_192 B`, `25%` of `32 KiB` L1i) triggered strictly by Danger Signals (overlapping selectors, hot spills, caller-loop nesting, or Regime I bailout).

6. **Sin 6 -- Constant-Time Branch Theater & Noisy Wall-Clock Profile Drift (`Daniel J. Bernstein`, `S4b` + `Xavier Leroy`/`Nuno P. Lopes`, `S2` + `Chris Fallin`, `S3a`):**
   Checking `B_inner == 0` alone misses secret-indexed `LookupTable` loads, variable-latency `div`/`idiv`, and secret-dependent trip counts; assuming caller preconditions without proof breaks modular TCB soundness; and feeding noisy wall-clock `ns` profiles breaks build determinism.
   - **Closure:** Enforce **taint-tracked CT non-interference** (`secret_param_mask: u64` -> zero secret-tainted branches, memory addresses, `Div`/`Rem`, or loop bounds), require explicit **TCB-verified contract edges** (`CallerWitness -> CalleePrecondition`) for any specialization, tie-break on canonical physical normal form rather than opaque hash first, and ingest ONLY deterministic bucketed hardware counters (`retired_uops`, `trip_buckets`) -- never noisy wall-clock `ns`.

---

## 2. Architecture Diagram & Cross-Scale Transport ($\mu \to \nu$)

```text
RvsdgModule Call Graph (Reverse Topological SCC Order: Callees -> Callers)
        + Optional Deterministic Hardware-Counter PathProfile (Hints Only)
                            |
                            v
   [1] Bottom-Up SCC Context SccCallContext Gamma(f) + Immutable CalleeSummaries
       (caller_loop_depth, verified_arg_domains, trip_dist, secret_param_mask)
                            |
                            v
   [2] Danger-Gated Bounded IR Frontier G(f, Gamma)
       Cold / unique-basin -> [g_base] (1 path, < 20 us)
       Danger-flagged hot  -> <= 4 orthogonal verified RVSDG shapes:
       { Direct, HotPathSplit, StripMined, BatchLifted / GuardedBailout }
                            |
                            v
   [3] S_6-Commutative Backend Candidates -> Machine Encode + src/tcb/ Verify
       Exact Verified Pareto Pruning (discard q ONLY if verified p dominates q)
       Hard Vetoes: TCB == OK, hot_spills == 0, ct_taint_veto == false
       Global Safety Brake: sum(multi_version_delta_bytes) <= 8_192 B (L1i cap)
                            |
                            v
   [4] Intrinsic IIA argmin over CompiledPlanRank(p, Gamma, TargetCpu)
       -> CompiledKernel + CalleeSummary + CompiledPathReceipt
```

**Conjugate Architectures at the Curvature Bottleneck:**
- **Conjugate A (`zero` Native AOT Proof-Carrying Quotient):** Spends `~150 us`/hot SCC node at compile time using intrinsic IIA scoring over $\mu_{\mathrm{Zipf}}$ (plus optional deterministic offline counters) + `8_192 B` L1i governor -> `100%` deterministic, zero-JIT-runtime, TCB-certified binaries.
- **Conjugate B (Adaptive Tiered JIT, e.g. HotSpot/V8):** Defers specialization to runtime LBR histograms and deopt traps -> narrower dynamic variance at the cost of mutable code caches and runtime deoptimization.

---

## 3. Formal Structural Invariant & Typed Rust Contracts

### 3.1 Universal Intrinsic IIA Quotient Law ($S_0 \leftrightarrow S_5$)

For each function $f$ in bottom-up SCC order with verified callee summaries $\Sigma_{\mathrm{callees}}(f)$ and 5-bucket trip-count distribution $\mu_{\Gamma} = \{(N_b, w_b)\}_{b=0}^{4}$ ($N_b \in \{4, 24, 96, 512, 4096\} \subset \mathbb{N}$, $\sum_{b=0}^{4} w_b = 1000 \in \mathbb{N}$), define the verified compiled set:
$$\mathcal{P}_{\mathrm{TCB}}(f, \Gamma) = \{ p \in \mathrm{Encode}(\mathcal{G}(f, \Gamma)) : \mathrm{TCB}(p) = \mathrm{ok} \land \mathrm{CT\_Taint}(p, \Gamma) = \mathrm{ok} \}$$
Let $E_{\mathrm{iter}}(p) \in \mathbb{N}_{>0}$ be elements retired per back-edge iteration inferred strictly from the back-edge induction-variable update (`Alu::Add(iv, Imm(step))` feeding the back-edge `CmpBranch`, normalized by `Load`/`Store` element scale and cross-checked against `max_loads_per_buf * vec_lanes`), and let $C_{\mathrm{cpu}}(p, N_b) = C_{\mathrm{iter}}(p, \mathrm{cpu}) / E_{\mathrm{iter}}(p) + (C_{\mathrm{pro}}(p, \mathrm{cpu}) + C_{\mathrm{epi}}(p, \mathrm{cpu})) / N_b \in \mathbb{N}$. Define the **purely intrinsic** ranking tuple $\rho(p; \mu_{\Gamma}, \mathrm{cpu})$:
$$\rho(p; \mu_{\Gamma}, \mathrm{cpu}) = (\mathrm{hot\_spills} > 0, \mathrm{spills}, \sum_{b=0}^{4} w_b C_{\mathrm{cpu}}(p, N_b), \max_{b: w_b > 0} C_{\mathrm{cpu}}(p, N_b), \mathrm{uop\_crossings}, \mathrm{bytes}, \mathrm{peak\_vecs}, \mathrm{peak\_gprs}, \mathrm{op\_digest})$$
Because $\rho(p; \mu_{\Gamma}, \mathrm{cpu})$ has **zero dependence** on selector order $\pi \in S_k$ and **zero dependence** on extrinsic menu statistics ($C_{\mathrm{best}}$), it satisfies BOTH exact permutation invariance AND Arrow IIA:
$$\forall \pi \in S_k, \forall D \in \mathcal{D}_{\mathrm{dom}}, \arg\min_{p \in \pi(\mathcal{P}_{\mathrm{TCB}})} \rho(p; \mu_{\Gamma}) = \arg\min_{p \in \mathcal{P}_{\mathrm{TCB}} \cup D_{\mathrm{valid}}} \rho(p; \mu_{\Gamma})$$

### 3.2 Core Typed Rust Signatures

```rust
pub const MODULE_MULTI_VERSION_L1I_CAP_BYTES: usize = 8_192; // 25% of Zen 2 32 KiB L1i

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalleeSummary {
    pub clobbered_gprs: u16,
    pub clobbered_vecs: u16,
    pub encoded_bytes: usize,
    pub leaf_pure: bool,
    pub verified_preconds: Vec<ValueDomain>, // TCB-checked entry contract
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SccCallContext {
    pub caller_loop_depth: u8,
    pub trip_dist: [(u32, u16); 5],          // [(N_b, weight_permille); 5], sum == 1000
    pub verified_arg_domains: Vec<ValueDomain>,
    pub verified_buf_min_lens: Vec<Option<usize>>,
    pub secret_param_mask: u64,              // bit i => param/buf i is secret-tainted
    pub danger_flags: u8,                    // overlap | spill | caller_loop | regime1_fail
    pub remaining_l1i_mv_bytes: usize,       // module-level L1i safety brake
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CompiledPlanRank {
    pub has_hot_spill: bool,
    pub spills: usize,
    pub expected_mc_zipf: u64,               // intrinsic sum w_b * C_cpu(p, N_b)
    pub worst_bucket_mc: u64,                // intrinsic max_{w_b > 0} C_cpu(p, N_b)
    pub uop_window_crossings: u16,           // 32 B Zen 2 uop-cache boundary crossings
    pub encoded_bytes: usize,
    pub peak_vecs: u8,
    pub peak_gprs: u8,
    pub canonical_op_digest: u64,            // last-resort deterministic structural tie-break
}

pub fn check_ct_taint_non_interference(lf: &LoweredFunction, secret_mask: u64) -> bool;
pub fn score_compiled_plan(
    lf: &LoweredFunction,
    encoded_bytes: usize,
    uop_crossings: u16,
    ctx: &SccCallContext,
    model: CpuCostModel,
) -> CompiledPlanRank;
pub fn select_iia_compiled_path<'a>(
    verified: &'a [VerifiedCompiledPath],
    ctx: &SccCallContext,
    cpu: TargetCpu,
) -> Option<&'a VerifiedCompiledPath>;
pub fn compile_module_scc_closed_loop(
    m: &RvsdgModule,
    prof: Option<&DeterministicCounterProfile>,
    cpu: TargetCpu,
) -> Result<CompiledModuleReport, DangerSignal>;
```

---

## 4. Safety Brakes & Catastrophic Autoimmune Failure Modes

- **Self-Limiting Safety Brake:**
  1. **Module L1i Governor (`MODULE_MULTI_VERSION_L1I_CAP_BYTES = 8_192`):** 2-way multi-versioning (`Gamma(n >= N*, Vec, Compact)`) is admitted ONLY when `delta_bytes <= remaining_l1i_mv_bytes` AND absolute cycle savings exceed the BTB + L1i displacement tax.
  2. **Thermodynamic Energy Cap:** Cold straight-line functions (`danger_flags == 0`) compile `1` direct path (`< 20 us`); Danger-flagged hot loops cap IR frontier at `<= 4` shapes (`<= 200 us`/hot fn) using exact verified Pareto pruning.
  3. **Hint/Truth Firewall:** `DeterministicCounterProfile` accepts ONLY discrete hardware counter buckets (`retired_uops`, `trip_buckets`), rejecting noisy wall-clock `ns` inputs; default compilation (`prof = None`) MUST pass every silicon, TCB, and OOS gate standalone.
- **Catastrophic Autoimmune Bug (What Breaks If Usurped):**
  1. **Unverified Caller Trust:** Dropping a bounds/zero check in callee $f$ from `caller` hints without discharging `CallerWitness -> CalleePrecondition` inside `src/tcb/` silently destroys memory safety.
  2. **Uncapped Multi-Versioning:** Removing the `8_192 B` L1i governor causes bimodal real-world crates to double hot code footprint (`> 32 KiB` L1i), degrading end-to-end whole-program throughput below `-O2` while isolated microbenchmarks still read green.
  3. **Extrinsic Menu Leakage:** Re-introducing any menu-relative term (`C_best`) into `CompiledPlanRank` silently breaks Arrow IIA and re-opens rank reversals whenever selectors are added or pruned.

---

## 5. Phased Implementation Ratchet & Falsification Kill-Switches

1. **Phase A -- Intrinsic IIA Backend Tournament (`src/asm/isle/{cost,simd,mod}.rs`):**
   Propagate `TargetCpu` into `try_select_packed_simd`; implement `CompiledPlanRank`, `check_ct_taint_non_interference`, and exact verified Pareto selection replacing the `if let Some(...)` waterfall; emit `CompiledPathReceipt` selector win-counts.
2. **Phase B -- Danger-Gated IR Frontier & Shared Frontend Waist (`src/opt/mod.rs`, `src/fe/builder.rs`):**
   Unify `prove_and_optimize`, `prove_and_optimize_strip_mined`, and `batch_lift_0d_to_1d` behind `generate_ir_frontier(f, ctx, cpu)` + `compile_with_context`; factor shared `RvsdgBuilder` helpers across `kernel_fe` and `mir_bridge`.
3. **Phase C -- Bottom-Up SCC Pass, Deterministic Counter Profiles & Stage-2 Deletion:**
   Implement `compile_module_scc_closed_loop` exporting `CalleeSummary` contracts with the `8_192 B` L1i governor; use `CompiledPathReceipt` win-counts across `SOMA` + holdout corpora to collapse overlapping loop emitters (`simd_loop` + `vec_algebra` + `batch_0d1d_cyclic`) into ONE affine `LoopPlan` IR and delete `0`-win legacy paths.

### Two Ruthless Empirical Falsification Kill-Switches
Every phase MUST pass `cargo fmt -- --check`, `ripwire firmware/zero/src --clones == 0/0/0` unlocked, `0` warnings, `6/6` Lean `leanchecker --fresh`, `check-tcb --full-chain`, `--soma-exec` (`real_monoid_hits >= 13`, `parity_mismatches = 0`, `worker_panics = 0`), AND survive both kill-switches (failure of either falsifies the model immediately):

1. **IIA & $S_k$ Commutativity Kill-Switch (`tests/asm_domain_laws.rs`, `tests/opt_domain_laws.rs`):**
   On overlapping real kernels (`1d:cyclic_slice_acc_4096`, `nostd_utf8_ascii_scan`, `zproxy_xdp_cksum`, `soma_virtio_queue_avail`, OOS `VecAlgebra`), assert counterfactual overlap (`candidates.len() >= 2` with `assert_ne!` on `CompiledPlanRank`), exact $S_k$ permutation invariance (`assert_eq!` on compiled bytes), AND exact Arrow IIA: injecting ANY dominated, slower, or TCB-invalid candidate $d$ NEVER flips the winner between two valid plans $a$ and $b$ (`select(S) == a` and `select(S U {d}) == b` with `b != d` is an immediate hard fail).
2. **Whole-Module L1i & Taint-CT Kill-Switch (`tests/v031_scorecard_laws.rs`):**
   On a multi-function call-graph workload (`16+` hot kernels invoked from a caller loop) and real crates (`SOMA` / `Holdout_9` / `Holdout_10`), enabling `compile_module_scc_closed_loop` MUST NEVER degrade end-to-end caller wall-time or exceed `MODULE_MULTI_VERSION_L1I_CAP_BYTES`, MUST produce distinct TCB-verified paths under distinct `SccCallContext`s (`assert_ne!`), and MUST achieve `dudect |t| < 4.5` on every `secret_param_mask != 0` kernel with `check_ct_taint_non_interference == true`.

---

## 6. Post-Decision Reflection Discourse (`S0..S5 + S*`)

*With the `v2.0` contracts locked, the cast steps back from the whiteboard to audit what this specification genuinely solved -- and what residual tension remains alive when implementation begins.*

- **Kenneth Arrow (`S4a`) & Ramon van Handel (`S5a`):**
  Deleting $C_{\mathrm{best}}(N_b)$ was the decisive structural turn. Every coordinate in `CompiledPlanRank` is now purely intrinsic to $(p, \mu_{\Gamma}, \mathrm{cpu})$, so IIA and $S_k$ permutation invariance hold as mathematical identities rather than empirical hopes. **Residual tension to watch:** intrinsic lexicographic ranking buys total determinism, yet puts real weight on the calibration between `expected_mc_zipf` and `worst_bucket_mc` -- if the bucket weights $\mu_{\mathrm{Zipf}}$ drift far from real crates, the compiler stays strictly commutative while converging to a suboptimal fixed point. Keep the calibration empirical, never hardcoded to one benchmark!

- **Agner Fog (`S0a`) & Ulrich Drepper (`S0b`):**
  Measuring `uop_window_crossings` and exact `encoded_bytes` on verified machine code closes the blind spot that broke `nostd_utf8_ascii_scan`, and capping module multi-versioning at `8_192 B` (`25%` of Zen 2's `32 KiB` L1i) stops local wins from poisoning caller working sets. **Residual tension to watch:** the `8_192 B` cap is a static budget, so a greedy allocation order across sibling SCCs could let an earlier moderately-hot function consume L1i budget before a much hotter caller arrives. In Phase C, allocate the `8_192 B` multi-versioning budget by descending `hot_call_weight` (knapsack over SCC receipts), NEVER by arbitrary `FuncId` declaration order -- otherwise L1i budgeting re-introduces a module-level commutator!

- **Cliff Click (`S1a`) & Ben L. Titzer (`S1b`):**
  Bottom-up SCC order plus immutable `CalleeSummary` breaks the caller-callee deadlock cleanly for acyclic call graphs, and the Landauer cold gate keeps `~95%` of functions at single-path speed (`< 20 us`). **Residual tension to watch:** mutually recursive SCCs (`|SCC| > 1`) cannot be ordered bottom-up strictly. For any multi-function cycle, fail closed to a single conservative ABI summary (`all_caller_saved_clobbered`, `leaf_pure = false`, `multi_version = false`) rather than inventing an iterative fixed-point loop that risks non-termination or non-commutativity.

- **Xavier Leroy (`S2a`), Nuno P. Lopes (`S2b`) & Daniel J. Bernstein (`S4b`):**
  The TCB stayed at zero new trusted lines (`8,484` LOC untouched), every candidate in the frontier must be total and panic-free (`Result<..., DangerSignal>`), and replacing `B_inner == 0` with `check_ct_taint_non_interference(lf, secret_param_mask)` upgrades constant-time from a syntactic proxy to a real data-flow non-interference guard. **Residual tension to watch:** taint analysis is only as honest as the caller supplying `secret_param_mask` -- default `secret_param_mask = 0` is safe for public kernels, while crypto/constant-time APIs MUST annotate secret buffers explicitly AND remain audited end-to-end by live `dudect` (`|t| < 4.5`) so no microarchitectural leak (e.g., silent store-forwarding or subnormal/denormal timing) ever slips past static taint.

- **Albert Cohen (`S3b`) & Chris Fallin (`S3a`):**
  Phase A's tournament + `CompiledPathReceipt` win-counts are the cleanest possible bridge toward Phase C's unified affine `LoopPlan` IR: we earn exact commutativity today without a high-risk big-bang rewrite, and we only delete legacy emitters once live corpus receipts prove `0` unique wins. **Residual tension to watch:** beware treating Phase A as the permanent resting state! If `simd_loop`, `vec_algebra`, and `batch_0d1d_cyclic` remain separate forever, Phase A merely arbitrates between redundant implementations instead of shrinking the compiler's true semantic surface.

- **Rolf Landauer (`S*1`), Polly Matzinger (`S*2`) & Butler Lampson (`S5b`):**
  Separating **Truth** (SCC summaries, TCB verification, CT taint, exact verified Pareto dominance) from **Hints** (deterministic hardware-counter `trip_dist`, `CompiledPathReceipt` win-counts) leaves the compiler antifragile: if every hint is deleted tomorrow, `zero` still compiles deterministically, soundly, and commutatively. **Final consensus watch-item:** keep the `v2.0` ratchet honest by enforcing BOTH kill-switches (`IIA + S_k` and `Whole-Module L1i + Taint-CT`) in CI before Phase A merges -- the moment a future commit weakens either kill-switch, the entire architecture has drifted back into polite consensus.

