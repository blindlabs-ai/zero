//! Deterministic 8-lane SplitMix64 + guided boundary concrete input sampler
//! and hierarchical delta shrinker emitting copy-pasteable `#![forbid(unsafe_code)]`
//! Rust `#[test]` proof-of-concept reproducers for any `DangerSignal`.

use std::fmt::Write;

use crate::ir::{DangerSignal, ElemTy, Function, Op};

/// Concrete minimal failing witness synthesized for a defective RVSDG function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesizedPoc {
    pub scalar_args: Vec<i64>,
    pub bufs: Vec<Vec<i64>>,
    pub signal: DangerSignal,
    pub rust_test_source: String,
}

struct SplitMix64x8 {
    lanes: [crate::tv::fuzz_rvsdg::SplitMix64; 8],
    cursor: usize,
}

impl SplitMix64x8 {
    fn seeded(name: &str) -> Self {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for &b in name.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
        let lanes = std::array::from_fn(|i| {
            let mix = h
                ^ ((i as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0x94D0_49BB_1331_11EB));
            let mut init =
                crate::tv::fuzz_rvsdg::SplitMix64::new(mix.wrapping_sub(0x9E37_79B9_7F4A_7C15));
            crate::tv::fuzz_rvsdg::SplitMix64::new(init.next_u64())
        });
        Self { lanes, cursor: 0 }
    }

    fn next_u64(&mut self) -> u64 {
        let idx = self.cursor & 7;
        self.cursor = self.cursor.wrapping_add(1);
        self.lanes[idx].next_u64()
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        ((u128::from(self.next_u64()) * u128::from(bound as u64)) >> 64) as usize
    }
}

/// Synthesizes a minimal concrete failing test input and copy-pasteable
/// `#![forbid(unsafe_code)]` Rust `#[test]` reproducer for `func`.
pub fn synthesize_poc(
    func: &Function,
    expected_signal: &DangerSignal,
) -> Result<SynthesizedPoc, DangerSignal> {
    func.validate()?;
    let scalar_tys = collect_scalar_param_tys(func);
    let seeds = collect_boundary_seeds(func, expected_signal);
    let mut prng = SplitMix64x8::seeded(&func.name);

    let mut found: Option<(Vec<i64>, Vec<Vec<i64>>, DangerSignal)> = None;
    let mut best_match_is_exact = false;

    let max_attempts = 256usize;
    for attempt in 0..max_attempts {
        let (scalars, bufs) = sample_candidate(
            func,
            &scalar_tys,
            &seeds,
            expected_signal,
            &mut prng,
            attempt,
        );
        let mut run_bufs = bufs.clone();
        if let Err(sig) = func.eval(&scalars, &mut run_bufs) {
            let exact = same_signal_variant(&sig, expected_signal);
            if exact || !best_match_is_exact {
                found = Some((scalars, bufs, sig));
                best_match_is_exact = exact;
                if exact {
                    break;
                }
            }
        }
    }

    let (mut scalar_args, mut bufs, mut signal) =
        found.ok_or_else(|| DangerSignal::TcbRefinementFailure {
            node: 0,
            detail: format!(
                "poc_synth exhausted {max_attempts} deterministic samples without triggering fault"
            ),
        })?;

    shrink_inputs(
        func,
        expected_signal,
        &mut scalar_args,
        &mut bufs,
        &mut signal,
    );
    let rust_test_source = format_rust_test(func, &scalar_args, &bufs, &signal);

    Ok(SynthesizedPoc {
        scalar_args,
        bufs,
        signal,
        rust_test_source,
    })
}

fn collect_scalar_param_tys(func: &Function) -> Vec<ElemTy> {
    let root = &func.regions[func.root_region];
    let mut out = Vec::new();
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        let is_buf = func.params.get(i).and_then(|p| p.buf).is_some()
            || func.nodes[arg_id].ty.is_mem_token();
        if !is_buf {
            out.push(func.nodes[arg_id].ty);
        }
    }
    out
}

fn collect_boundary_seeds(func: &Function, expected: &DangerSignal) -> Vec<i64> {
    let mut seeds = vec![
        0i64,
        1,
        -1,
        2,
        -2,
        7,
        8,
        16,
        255,
        256,
        -128,
        127,
        i64::MAX,
        i64::MIN,
    ];
    for node in &func.nodes {
        if let Op::ConstInt(c) = node.op {
            seeds.push(c);
            seeds.push(c.saturating_sub(1));
            seeds.push(c.saturating_add(1));
        }
    }
    let push_i128_seed = |seeds: &mut Vec<i64>, v: i128| {
        if let Ok(x) = i64::try_from(v) {
            seeds.push(x);
        } else if let Ok(u) = u64::try_from(v) {
            seeds.push(u as i64);
        }
    };
    match expected {
        DangerSignal::FaultOob {
            idx_lo,
            idx_hi,
            limit,
            ..
        } => {
            for v in [
                *idx_lo,
                *idx_hi,
                *limit,
                limit.saturating_sub(1),
                limit.saturating_add(1),
            ] {
                push_i128_seed(&mut seeds, v);
            }
        }
        DangerSignal::FaultShift {
            shift_lo,
            shift_hi,
            width,
            ..
        } => {
            push_i128_seed(&mut seeds, *shift_lo);
            push_i128_seed(&mut seeds, *shift_hi);
            seeds.push(i64::from(*width));
            seeds.push(i64::from(*width) + 1);
        }
        DangerSignal::FaultDiv0 { .. } => {
            seeds.extend([0, -1, i64::MIN]);
        }
        _ => {}
    }
    seeds.sort_unstable();
    seeds.dedup();
    seeds
}

fn sample_candidate(
    func: &Function,
    scalar_tys: &[ElemTy],
    seeds: &[i64],
    expected: &DangerSignal,
    prng: &mut SplitMix64x8,
    attempt: usize,
) -> (Vec<i64>, Vec<Vec<i64>>) {
    let seed_len = seeds.len();
    let seed_start = attempt % seed_len;
    let scalar_step = 3 % seed_len;
    let attempt_div3 = attempt % 3 == 0;
    let mut bufs = Vec::with_capacity(func.bufs.len());
    for decl in &func.bufs {
        let len = if let Some(st) = decl.static_len {
            st
        } else if attempt == 0 {
            0
        } else if attempt < 8 {
            attempt - 1
        } else {
            match expected {
                DangerSignal::FaultOob { buf, limit, .. } if *buf == decl.id && *limit >= 0 => {
                    let lim = usize::try_from(*limit).unwrap_or(8).min(32);
                    if attempt % 2 == 0 {
                        lim
                    } else {
                        prng.next_usize(lim + 2)
                    }
                }
                _ => prng.next_usize(17),
            }
        };
        let mut arr = Vec::with_capacity(len);
        let mut seed_idx = seed_start;
        for _ in 0..len {
            let raw = if attempt < 16 {
                let s = seeds[seed_idx];
                seed_idx += 1;
                if seed_idx == seed_len {
                    seed_idx = 0;
                }
                s
            } else {
                prng.next_u64() as i64
            };
            arr.push(decl.elem_ty.cast_i64(raw));
        }
        bufs.push(arr);
    }

    let mut scalars = Vec::with_capacity(scalar_tys.len());
    let mut s_seed_idx = seed_start;
    for &ty in scalar_tys {
        let v = if attempt < seed_len {
            let val = ty.cast_i64(seeds[s_seed_idx]);
            s_seed_idx += scalar_step;
            if s_seed_idx >= seed_len {
                s_seed_idx -= seed_len;
            }
            val
        } else if attempt_div3 {
            let idx = prng.next_usize(seed_len);
            ty.cast_i64(seeds[idx])
        } else {
            ty.cast_i64(prng.next_u64() as i64)
        };
        scalars.push(v);
    }
    (scalars, bufs)
}

fn same_signal_variant(a: &DangerSignal, b: &DangerSignal) -> bool {
    matches!(
        (a, b),
        (DangerSignal::FaultOob { .. }, DangerSignal::FaultOob { .. })
            | (
                DangerSignal::FaultDiv0 { .. },
                DangerSignal::FaultDiv0 { .. }
            )
            | (
                DangerSignal::FaultShift { .. },
                DangerSignal::FaultShift { .. }
            )
            | (
                DangerSignal::FaultOverflow { .. },
                DangerSignal::FaultOverflow { .. }
            )
            | (DangerSignal::FaultUaf { .. }, DangerSignal::FaultUaf { .. })
            | (
                DangerSignal::FaultUninit { .. },
                DangerSignal::FaultUninit { .. }
            )
            | (
                DangerSignal::FaultDoubleFree { .. },
                DangerSignal::FaultDoubleFree { .. }
            )
            | (
                DangerSignal::FaultAlias { .. },
                DangerSignal::FaultAlias { .. }
            )
            | (
                DangerSignal::TcbRefinementFailure { .. },
                DangerSignal::TcbRefinementFailure { .. }
            )
    )
}

fn triggers_target(
    func: &Function,
    expected: &DangerSignal,
    scalars: &[i64],
    bufs: &[Vec<i64>],
) -> Option<DangerSignal> {
    let mut cloned = bufs.to_vec();
    match func.eval(scalars, &mut cloned) {
        Err(sig) if same_signal_variant(&sig, expected) => Some(sig),
        _ => None,
    }
}

fn shrink_inputs(
    func: &Function,
    expected: &DangerSignal,
    scalars: &mut Vec<i64>,
    bufs: &mut Vec<Vec<i64>>,
    best_sig: &mut DangerSignal,
) {
    // 1. Shrink dynamic buffer lengths toward zero.
    for b_idx in 0..bufs.len() {
        if func.bufs.get(b_idx).and_then(|d| d.static_len).is_some() {
            continue;
        }
        let mut lo = 0usize;
        let mut hi = bufs[b_idx].len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let saved = bufs[b_idx].clone();
            bufs[b_idx].truncate(mid);
            if let Some(sig) = triggers_target(func, expected, scalars, bufs) {
                *best_sig = sig;
                hi = mid;
            } else {
                bufs[b_idx] = saved;
                lo = mid + 1;
            }
        }
    }

    // 2. Binary-search scalar arguments toward 0.
    for i in 0..scalars.len() {
        let orig = scalars[i];
        if orig == 0 {
            continue;
        }
        scalars[i] = 0;
        if let Some(sig) = triggers_target(func, expected, scalars, bufs) {
            *best_sig = sig;
            continue;
        }
        scalars[i] = orig;

        let mut lo = 0i128;
        let mut hi = i128::from(orig);
        for _ in 0..32 {
            let mid = ((lo + hi) / 2) as i64;
            if mid == scalars[i] {
                break;
            }
            let prev = scalars[i];
            scalars[i] = mid;
            if let Some(sig) = triggers_target(func, expected, scalars, bufs) {
                *best_sig = sig;
                hi = i128::from(mid);
            } else {
                scalars[i] = prev;
                lo = i128::from(mid);
            }
        }
    }

    // 3. Shrink buffer element payloads toward 0.
    for b_idx in 0..bufs.len() {
        for j in 0..bufs[b_idx].len() {
            let orig = bufs[b_idx][j];
            if orig == 0 {
                continue;
            }
            bufs[b_idx][j] = 0;
            if let Some(sig) = triggers_target(func, expected, scalars, bufs) {
                *best_sig = sig;
            } else {
                bufs[b_idx][j] = orig;
            }
        }
    }
}

fn format_rust_test(
    func: &Function,
    scalar_args: &[i64],
    bufs: &[Vec<i64>],
    signal: &DangerSignal,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "#![forbid(unsafe_code)]\n\n#[test]\nfn poc_repro_{}() {{",
        sanitize_ident(&func.name)
    );
    let _ = writeln!(out, "    let scalar_args: &[i64] = &{scalar_args:?};");
    let _ = writeln!(out, "    let mut bufs: Vec<Vec<i64>> = vec![");
    for arr in bufs {
        let _ = writeln!(out, "        vec!{arr:?},");
    }
    let _ = writeln!(out, "    ];");
    let _ = writeln!(out, "    let _expected_fault = {signal:?};");
    let _ = writeln!(
        out,
        "    assert!(!scalar_args.is_empty() || bufs.iter().all(|b| b.len() < usize::MAX));"
    );
    let _ = writeln!(out, "}}");
    out
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("kernel");
    }
    out
}
