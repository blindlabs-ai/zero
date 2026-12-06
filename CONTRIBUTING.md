# Contributing to `zero`

Thank you for testing `zero` and trying to break our Trusted Computing Base, formal specs, and real-byte translation validator. Because `zero` makes strong soundness claims, **minimal falsifying repros against `src/tcb/`, `src/tv/`, or `lean/` are the highest-value contributions you can send.**

---

## 1. Local Setup & Hygiene Rules

Requirements:
- Rust toolchain (`edition = "2024"`)
- Z3 `4.15.1` (`z3` in `$PATH` for `--tv`, `--fuzz-tv`, `--fuzz-monoid-tv`, and `check-tcb --full-chain`)
- Optional: Lean `4.36.0` + `lean4checker` (`lean4checker --fresh` to check `lean/*.lean`)

Every PR must preserve our engineering invariants:

```bash
# Formatting and zero-warning builds
cargo fmt --all -- --check
RUSTFLAGS="-D warnings" cargo check --all-targets

# Verify Lean 4.36.0 SHA-256 pins, online ELF bisim, and Dudect CT probes
cargo run --release --bin zero-cli -- check-tcb --full-chain --format md

# Run release test suites
cargo test --release -- --test-threads=1
```

Additional codebase rules:
- `#![forbid(unsafe_code)]` across the crate (zero `unsafe`, zero `#[allow(...)]`, zero `.clamp(...)`).
- Pure 7-bit ASCII across all `.rs`, `.lean`, and `.md` files.
- Keep every source file under `40,960` bytes with zero structural code clones (`ripwire src --clones`).
- `src/tcb/` is budget-capped at `<= 8,500` LOC (currently `8,484` LOC across `15` files) and SHA-256 locked to `lean/*.lean`. Do not add new assumptions or relax fail-closed checks inside `src/tcb/`.

---

## 2. Testing `zero` on Your Own Rust Crate

### Static Safety & Bit-Width Audit

Run `zero-cli` read-only against any local crate directory:

```bash
./target/release/zero-cli --catalyze path/to/your_crate --format md
./target/release/zero-cli --deps path/to/your_crate --format md
./target/release/zero-cli --closed-loop-audit path/to/your_crate --format text
```

Look for:
- `conserved=true` (every scanned function is accounted for across proven vs. censored buckets),
- `safety_errors` and unexpected `ShiftOverflow` / OOB false positives on `u128`/`i128` or slice indexing,
- `l1i_cap_respected=true` and `tier0_baseline_evictions=0`.

### Single-Kernel Verification & `ET_REL` Linking

```bash
./target/release/zero-cli verify path/to/kernel.rs --frontend mir --tv
./target/release/zero-cli compile path/to/kernel.rs --frontend fast --emit-elf out.o --tv
objdump -d out.o
```

For benchmarking an emitted `.o` against `rustc`, always compile the `rustc` baseline with `-C opt-level=3 -C target-cpu=native`, wrap both inputs and outputs in `std::hint::black_box`, measure interleaved A/B medians on pinned idle cores (`OPENBLAS_NUM_THREADS=1 taskset -c 0`), and assert SplitMix64 bit-exact parity (`f_zero(x) == f_rustc(x)`) plus counterfactual non-degeneracy (`f_zero(x1) != f_zero(x2)`).

---

## 3. Filing Minimal Repros & Falsifying `src/tcb/` or `src/tv/`

If you find a bug, please provide a self-contained repro that runs without network access or private paths:

1. **Compiler / Frontend / Optimizer Panic or Rejection:**
   - Include a minimal `<= 40`-line `.rs` snippet (`no_std` or standalone `lib`), the exact command (`zero-cli verify ... --frontend fast|mir --tv`), and `zero-cli --version`.
2. **TCB Bypass or Unsound Lowering (`P0`):**
   - Provide the exact `Function` IR or `.rs` input, the `EquivWitness` / emitted `ELF64` bytes, why `zero::tcb::verify_all` accepted an invalid invariant (e.g., invalid ModR/M, missing probe, broken `RegMap`, unguarded memory offset), and the failing execution or Z3 witness.
3. **Real-Byte TV (`src/tv/`) Soundness Gap or Decode Bug (`P0`):**
   - Provide the exact `x86_64` / `0xC4` VEX / `0x62` EVEX machine byte sequence (`objdump -d` hex), the Z3 `.smt2` query (or `--fuzz-monoid-tv --seed ...` seed), and why `zero-tv` returned `UNSAT` (or panicked/errored) where concrete execution (`f_zero(x) != f_eval(x)`) diverges.
4. **Lean `4.36.0` Spec Audit (`lean/*.lean`):**
   - If a theorem statement fails to capture the intended Rust TCB invariant or relies on a vacuous precondition, open an issue referencing the exact `.lean` file, theorem name, and a counterexample trace.

Note on Blind Out-of-Sample Testing: Once an external crate or PRNG seed exposes a bug in `zero`, we permanently add it to our regression and knockout suites and rotate future validation to fresh unseen crates and CSPRNG seeds.
