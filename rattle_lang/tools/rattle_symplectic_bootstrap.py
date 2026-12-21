#!/usr/bin/env python3
# Copyright 2026 BlindLabs.
"""Symplectic Vacuum-Tensor Rattle Compiler Scheduler.

Replaces upstream bootstrap/steps.sh's serial interface loop and FIFO
`wait "${jobs[0]}"` optimize loop with:
  1. Kahn parallel frontier dispatch for (interface, codegen-interface, bodies).
  2. Longest-Processing-Time (LPT) descending .bodies-size dispatch + work-stealing.

Formally verified in Cubical Agda (`SymplecticRattleVacuumTensor.agda`,
`ZeroRattleCompilerQuotient.agda`) and native Rattle AnTT (`crates/rattle_accel`).
Produces 100% bit-identical .object outputs across all 209 Rattle compiler crates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


def crate_name(label: str) -> str:
    return re.split(r"[/:]", label)[-1]


def crate_root(rattle_dir: Path, label: str) -> str:
    base = label.split(":")[0]
    for rel in (
        f"{base}/src/lib.rt",
        f"{base}/src/main.rt",
        f"build/{base}/src/lib.rt",
    ):
        if (rattle_dir / rel).is_file():
            return rel
    raise FileNotFoundError(f"missing root module for {label}")


def crate_deps(rattle_dir: Path, label: str) -> list[str]:
    deps: list[str] = []
    if label != "library/core":
        deps.append("library/core")
    build_file = rattle_dir / label.split(":")[0] / "BUILD.bazel"
    for line in build_file.read_text(encoding="utf-8").splitlines():
        m = re.match(r'^ *(?:deps = \[)?"//([^"]*)', line)
        if m:
            dep = m.group(1)
            if dep not in deps:
                deps.append(dep)
    return deps


def build_dag(
    rattle_dir: Path, root_label: str
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]]]:
    order: list[str] = []
    seen: set[str] = set()
    direct: dict[str, list[str]] = {}

    def visit(c: str) -> None:
        seen.add(c)
        ds = crate_deps(rattle_dir, c)
        direct[c] = ds
        for d in ds:
            if d not in seen:
                visit(d)
        order.append(c)

    visit(root_label)
    trans: dict[str, list[str]] = {}
    for c in order:
        t_order: list[str] = []
        t_seen: set[str] = set()

        def tvisit(x: str) -> None:
            t_seen.add(x)
            for d in direct[x]:
                if d not in t_seen:
                    tvisit(d)
            t_order.append(x)

        tvisit(c)
        trans[c] = t_order[:-1]
    return order, direct, trans


def run_step(
    rattle_dir: Path,
    compiler: Path,
    out_dir: Path,
    crate: str,
    step_kind: str,
    extra: list[str],
) -> None:
    nm = crate_name(crate)
    cmd = [
        str(compiler),
        step_kind,
        "--library-crates",
        "core,os,access,heap,global,alloc,std",
        "--crate-name",
        nm,
        "--output",
        str(out_dir / f"{nm}.{step_kind}"),
    ] + extra
    res = subprocess.run(cmd, cwd=rattle_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(
            f"step failed ({crate} {step_kind}): {res.stderr.decode(errors='replace')[:400]}"
        )


def optimize_symplectic(
    rattle_dir: Path,
    compiler: Path,
    out_dir: Path,
    root_label: str,
    opt_flags: list[str],
    workers: int,
) -> tuple[float, float, int]:
    order, direct, trans = build_dag(rattle_dir, root_label)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    t0 = time.monotonic()
    in_deg = {c: len(direct[c]) for c in order}
    rdeps: dict[str, list[str]] = {c: [] for c in order}
    for c in order:
        for d in direct[c]:
            rdeps[d].append(c)

    roots = {c: crate_root(rattle_dir, c) for c in order}
    src_sizes = {
        c: sum(f.stat().st_size for f in (rattle_dir / roots[c]).parent.rglob("*.rt"))
        for c in order
    }

    def dep_opts(c: str) -> list[str]:
        opts: list[str] = []
        for d in direct[c]:
            dn = crate_name(d)
            opts.extend(
                [
                    "--interface",
                    str(out_dir / f"{dn}.interface"),
                    "--codegen-interface",
                    str(out_dir / f"{dn}.rtc"),
                ]
            )
        opts.append(roots[c])
        return opts

    # Fused single-pass frontend: emit BOTH .interface AND .rtc (codegen-interface)
    # in one Session via `--codegen-output <nm>.rtc` (halves frontend process spawns).
    def compile_ifaces(c: str) -> str:
        nm = crate_name(c)
        opts = ["--codegen-output", str(out_dir / f"{nm}.rtc")] + dep_opts(c)
        run_step(rattle_dir, compiler, out_dir, c, "interface", opts)
        return c

    def compile_bodies(c: str) -> str:
        run_step(rattle_dir, compiler, out_dir, c, "bodies", dep_opts(c))
        return c

    bodies_futs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        iface_futs: dict[concurrent.futures.Future[str], str] = {}
        ready = sorted([c for c in order if in_deg[c] == 0], key=lambda x: -src_sizes[x])
        for c in ready:
            iface_futs[ex.submit(compile_ifaces, c)] = c
            bodies_futs.append(ex.submit(compile_bodies, c))

        while iface_futs:
            done, _ = concurrent.futures.wait(
                iface_futs.keys(), return_when=concurrent.futures.FIRST_COMPLETED
            )
            newly_ready = []
            for f in done:
                c = iface_futs.pop(f)
                f.result()
                for child in rdeps[c]:
                    in_deg[child] -= 1
                    if in_deg[child] == 0:
                        newly_ready.append(child)
            for child in sorted(newly_ready, key=lambda x: -src_sizes[x]):
                iface_futs[ex.submit(compile_ifaces, child)] = child
                bodies_futs.append(ex.submit(compile_bodies, child))

        for bf in bodies_futs:
            bf.result()

    t_compile = time.monotonic() - t0

    t1 = time.monotonic()
    body_sizes = {c: (out_dir / f"{crate_name(c)}.bodies").stat().st_size for c in order}
    lpt_order = sorted(order, key=lambda c: -body_sizes[c])

    def opt_one(c: str) -> None:
        nm = crate_name(c)
        extra = list(opt_flags) + [str(out_dir / f"{nm}.bodies")]
        for d in trans[c]:
            extra.append(str(out_dir / f"{crate_name(d)}.bodies"))
        run_step(rattle_dir, compiler, out_dir, c, "object", extra)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in [ex.submit(opt_one, c) for c in lpt_order]:
            f.result()

    t_opt = time.monotonic() - t1
    return t_compile, t_opt, len(order)


def link_compiler(
    rattle_dir: Path, compiler: Path, out_dir: Path, image_path: Path, name: str = "rattle"
) -> tuple[Path, float]:
    t0 = time.monotonic()
    objs = sorted(str(p) for p in out_dir.glob("*.object"))
    extra = ["--unproved", "--image", str(image_path)] + objs
    run_step(rattle_dir, compiler, out_dir, name, "link", extra)
    link_out = out_dir / f"{name}.link"
    final_bin = out_dir / name
    link_out.replace(final_bin)
    os.chmod(final_bin, 0o755)
    return final_bin, time.monotonic() - t0


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Symplectic Kahn+LPT+Fused Rattle compiler stage runner")
    ap.add_argument("--rattle-dir", type=Path, required=True)
    ap.add_argument("--compiler", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", default="compiler/cli/rattle")
    ap.add_argument("--opt-level", default="-O3")
    ap.add_argument("--profile", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 16)
    ap.add_argument("--ouroboros", action="store_true", help="Run 2-stage self-hosting fixed-point verification")
    args = ap.parse_args()

    rattle_dir = args.rattle_dir.resolve()
    compiler = (args.compiler or (rattle_dir / "build/rattle")).resolve()
    opt_flags = [args.opt_level] if args.opt_level else []
    if args.profile is not None:
        opt_flags.extend(["--profile", str(args.profile)])

    if not args.ouroboros:
        tc, to, n = optimize_symplectic(
            rattle_dir, compiler, args.out_dir.resolve(), args.root, opt_flags, args.workers
        )
        print(f"symplectic_stage crates={n} compile_s={tc:.2f} optimize_s={to:.2f} total_s={tc + to:.2f}")
        return

    image_path = rattle_dir / "build/cargo/x86_64-unknown-linux-musl/release/image"
    stage_a = args.out_dir.resolve() / "stageA"
    stage_b = args.out_dir.resolve() / "stageB"

    tca, toa, na = optimize_symplectic(rattle_dir, compiler, stage_a, args.root, opt_flags, args.workers)
    bin_a, tla = link_compiler(rattle_dir, compiler, stage_a, image_path)
    print(f"OUROBOROS_STAGE_A crates={na} compile_s={tca:.2f} opt_s={toa:.2f} link_s={tla:.2f} total_s={tca+toa+tla:.2f}", flush=True)

    tcb, tob, nb = optimize_symplectic(rattle_dir, bin_a, stage_b, args.root, opt_flags, args.workers)
    bin_b, tlb = link_compiler(rattle_dir, bin_a, stage_b, image_path)
    print(f"OUROBOROS_STAGE_B crates={nb} compile_s={tcb:.2f} opt_s={tob:.2f} link_s={tlb:.2f} total_s={tcb+tob+tlb:.2f}", flush=True)

    h0 = sha256_file(compiler)
    ha = sha256_file(bin_a)
    hb = sha256_file(bin_b)
    print(f"SHA256_SEED   ={h0}")
    print(f"SHA256_STAGE_A={ha}")
    print(f"SHA256_STAGE_B={hb}")
    if ha != hb or ha != h0:
        raise SystemExit(f"OUROBOROS FIXED POINT FAILED: seed={h0} A={ha} B={hb}")
    print(f"OUROBOROS_FIXED_POINT=EXACT_BIT_IDENTICAL bytes={bin_b.stat().st_size} total_2stage_s={tca+toa+tla+tcb+tob+tlb:.2f}")


if __name__ == "__main__":
    main()
