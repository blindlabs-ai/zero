# Contributing to `zero`

If you find a loop that `zero` miscompiles, a missing check in `src/tcb/` or `src/tv/`, or a mismatch with `lean/`, a short standalone `.rs` reproducer is the most helpful contribution you can send.

---

## 1. Local Setup & Test Commands

You will need Rust (`edition = "2024"`), Z3 `4.15.x` (`z3` in `$PATH` or set `ZERO_TV_Z3` for `--tv`, `--fuzz-tv`, `--fuzz-monoid-tv`, `zero cargo`, and `check-tcb --full-chain`), and optionally Lean `4.36.0` plus `leanchecker` if you edit any file under `lean/`.

Run these checks locally before opening a PR:

```bash
# Formatting and zero-warning builds
cargo fmt --all -- --check
RUSTFLAGS="-D warnings" cargo check --all-targets

# Verify Lean 4.36.0 SHA-256 locks, live ELF checks, and constant-time probes
cargo run --release --bin zero-cli -- check-tcb --full-chain --format md

# Run release test suites
cargo test --release -- --test-threads=1
```

We run CI checks for four repo rules on every PR:
- Checked the whole crate with `#![forbid(unsafe_code)]`, zero `unsafe` blocks, zero `#[allow(...)]` attributes, and zero warning skips or value clamping.
- Checked all `.rs`, `.lean`, and `.md` files for plain 7-bit ASCII text with no smart quotes or non-ASCII bytes.
- Split larger Rust source files under `40 KB` (`src/cli/cargo_wrap/*.rs` under `15 KB`) so diffs stay short and easy to review.
- Pinned `src/tcb/` (`9,597` lines across `22` files) to `lean/*.lean` by SHA-256 checksum so any rejected loop falls back cleanly to `rustc`.

---

## 2. Testing `zero` on Your Own Rust Crate

### Drop-In `zero cargo` Build (`RUSTC_WRAPPER`)

```bash
# Exact IEEE-754 / 0-ULP integer & byte-kernel acceleration (default)
zero cargo build --release

# Opt-in bounded tree-FMA floating-point contraction for f32 reductions
ZERO_FP_CONTRACT=tree-fma-bound zero cargo build --release

# Diagnostic trace showing lowered, verified, and skipped kernels
ZERO_WRAP_TRACE=1 ZERO_WRAP_DIAG=1 zero cargo build --release
```

### Crate Audit & Single-File Kernel Compile

```bash
zero --catalyze path/to/your_crate --format md
zero --deps path/to/your_crate --format md
zero verify path/to/kernel.rs --frontend mir --tv
zero compile path/to/kernel.rs --frontend fast --emit-elf out.o --tv
```

When benchmarking against stock `rustc`, compile the baseline with `-C opt-level=3 -C target-cpu=native`, pin runs to one core (`taskset -c <core>`), alternate A/B rounds, check bit-exact (or bounded-ULP) output parity, and verify the function actually varies across distinct inputs (`f(x1) != f(x2)`).

---

## 3. Filing a Bug Report or Reproducer

When opening an issue, attach a short offline `.rs` reproducer so we can run it locally right away:

1. **Parser or Optimizer Crash (`src/fe/`, `src/opt/`):** Include a short `.rs` snippet (40 lines or fewer), the exact `zero` CLI command you ran, and `zero --version`.
2. **Checker Bug or Bad Codegen (`src/tcb/`, `src/asm/`):** Include the input `.rs` file or IR, the emitted `ELF64` bytes or witness dump, which x86-64 check failed (ModR/M, register map, stack slot, or VEX/EVEX encoding), and the failing test output.
3. **Z3 Binary Decoder Bug (`src/tv/`):** Include the raw `x86_64` / `0xC5` / `0xC4` VEX / `0x62` EVEX bytes, the Z3 `.smt2` query (or `--fuzz-monoid-tv --seed <n>` command), and an input where the compiled binary disagrees with scalar Rust even though Z3 returned `UNSAT`.
4. **Lean `4.36.0` Spec Mismatch (`lean/*.lean`):** Include the `.lean` file name, theorem name, and concrete example where a theorem precondition is vacuous or differs from `src/tcb/`.
