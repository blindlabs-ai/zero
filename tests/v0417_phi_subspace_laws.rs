#![forbid(unsafe_code)]

//! Gate `W7-A`: Init-only Lean 4.36.0 `PhiFunctor0D` Master Specification
//! SHA-256 lock, hygiene verification, and SplitMix64 counterfactual laws
//! covering `DotInt`, `XorPopcnt`, `L2Int`, `CosineProduct3`, `FirstHit`,
//! `ArgMax`/`ArgMin`, and `dispatchAdmissible` 0D dominance / knockouts.

#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

use std::fs;

use rng::splitmix64;
use zero::tcb::sha256_hex;

/// Exact SHA-256 hex digest of `lean/ZeroPhiMasterSpec.lean`.
pub const LEAN_PHI_MASTER_SPEC_SHA256: &str =
    "b0d578bc0e85845fcfb8e3ab2fdec057c7961bae6557da09ecb12212b2efb142";

/// Parametric Parametric 0D-to-1D Functor mirroring `ZeroPhiMasterSpec.PhiFunctor0D`.
struct PhiFunctor0D<In, M, Out, FMap, FOp, FProj> {
    map0d: FMap,
    op: FOp,
    e: M,
    proj: FProj,
    _phantom: std::marker::PhantomData<(In, Out)>,
}

impl<In, M, Out, FMap, FOp, FProj> PhiFunctor0D<In, M, Out, FMap, FOp, FProj>
where
    M: Clone,
    FMap: Fn(&In) -> M,
    FOp: Fn(&M, &M) -> M,
    FProj: Fn(&M) -> Out,
{
    fn new(map0d: FMap, op: FOp, e: M, proj: FProj) -> Self {
        Self {
            map0d,
            op,
            e,
            proj,
            _phantom: std::marker::PhantomData,
        }
    }

    fn fold_carrier(&self, init: M, xs: &[In]) -> M {
        let mut acc = init;
        for x in xs {
            let mapped = (self.map0d)(x);
            acc = (self.op)(&acc, &mapped);
        }
        acc
    }

    fn eval_seq(&self, xs: &[In]) -> Out {
        let m = self.fold_carrier(self.e.clone(), xs);
        (self.proj)(&m)
    }

    fn eval_chunk(&self, w: usize, xs: &[In]) -> Out {
        if w == 0 {
            return self.eval_seq(xs);
        }
        let mut acc = self.e.clone();
        let mut pos = 0usize;
        while pos + w <= xs.len() {
            let chunk = self.fold_carrier(self.e.clone(), &xs[pos..pos + w]);
            acc = (self.op)(&acc, &chunk);
            pos += w;
        }
        let final_acc = self.fold_carrier(acc, &xs[pos..]);
        (self.proj)(&final_acc)
    }
}

/// 1-to-1 mirror of `ZeroPhiMasterSpec.DispatchCost`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DispatchCost {
    c0d_scalar: u64,
    c_guard_tax: u64,
    c_vec_step: u64,
}

fn scalar_baseline_cost(vc: DispatchCost, n: u64) -> u64 {
    if n == 0 {
        vc.c0d_scalar
    } else {
        n.saturating_mul(vc.c0d_scalar)
    }
}

fn unified_dispatch_cost(vc: DispatchCost, w: u64, n: u64) -> u64 {
    if w == 0 {
        scalar_baseline_cost(vc, n)
    } else if n < w {
        scalar_baseline_cost(vc, n).saturating_add(vc.c_guard_tax)
    } else {
        vc.c_guard_tax
            .saturating_add((n / w).saturating_mul(vc.c_vec_step))
            .saturating_add((n % w).saturating_mul(vc.c0d_scalar))
    }
}

fn dispatch_admissible(vc: DispatchCost, w: u64) -> bool {
    w > 0
        && 99u64.saturating_mul(vc.c0d_scalar.saturating_add(vc.c_guard_tax))
            <= 100u64.saturating_mul(vc.c0d_scalar)
        && vc.c_vec_step.saturating_add(vc.c_guard_tax) <= w.saturating_mul(vc.c0d_scalar)
}

fn gated_cost(vc: DispatchCost, w: u64, n: u64) -> u64 {
    if dispatch_admissible(vc, w) {
        unified_dispatch_cost(vc, w, n)
    } else {
        scalar_baseline_cost(vc, n)
    }
}

#[test]
fn law1_lean_phi_master_spec_sha256_and_hygiene_locked() {
    let lean_dir = workspace::workspace_root().join("lean");
    let spec_path = lean_dir.join("ZeroPhiMasterSpec.lean");
    let bytes = fs::read(&spec_path).expect("read lean/ZeroPhiMasterSpec.lean");
    assert!(
        bytes.is_ascii(),
        "ZeroPhiMasterSpec.lean must remain pure 7-bit ASCII"
    );
    assert!(
        bytes.len() < 40_000,
        "ZeroPhiMasterSpec.lean must stay < 40,000 B (got {})",
        bytes.len()
    );
    assert_eq!(sha256_hex(&bytes), LEAN_PHI_MASTER_SPEC_SHA256);

    // Counterfactual: 1-byte tamper breaks the SHA-256 lock.
    let mut tampered = bytes.clone();
    tampered[0] ^= 0x01;
    assert_ne!(sha256_hex(&tampered), LEAN_PHI_MASTER_SPEC_SHA256);

    let src = std::str::from_utf8(&bytes).expect("utf8 ZeroPhiMasterSpec.lean");
    let banned = [
        "sorry",
        "sorryAx",
        "admit",
        "native_decide",
        "ofReduceBool",
        "ofReduceNat",
        "Mathlib",
    ];
    for tok in banned {
        assert!(
            !src.contains(tok),
            "banned Lean token '{tok}' found in ZeroPhiMasterSpec.lean"
        );
    }
    assert!(
        !src.lines().any(|l| {
            let t = l.trim_start();
            t == "axiom" || t.starts_with("axiom ") || t.starts_with("axiom\t")
        }),
        "banned Lean 'axiom' declaration found in ZeroPhiMasterSpec.lean"
    );

    let required_decls = [
        "structure PhiFunctor0D",
        "def evalSeq",
        "def evalChunk",
        "def evalProduct",
        "structure DispatchCost",
        "def dispatchAdmissible",
        "theorem master_phi_0d_chunk_subspace",
        "theorem master_phi_0d_vacuum_dominance",
        "theorem subspace_assoc_monoid_chunk_fold",
        "theorem subspace_branchless_ascii_or",
        "theorem subspace_strip_mine_theta",
        "theorem subspace_first_hit_early_exit",
        "theorem subspace_first_hit_family_covered",
        "theorem subspace_argmax_scan",
        "theorem subspace_phi_semantic_and_cost_dominance",
        "theorem subspace_qdrant_dot_int",
        "theorem subspace_qdrant_xor_popcnt",
        "theorem subspace_qdrant_l2_int",
        "theorem subspace_qdrant_cosine_product3",
        "theorem knockout_non_assoc_sub",
        "theorem knockout_inadmissible_0d_vacuum",
    ];
    for decl in required_decls {
        assert!(
            src.contains(decl),
            "ZeroPhiMasterSpec.lean missing required declaration '{decl}'"
        );
    }

    let olean_count = fs::read_dir(&lean_dir)
        .expect("read lean dir")
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "olean"))
        .count();
    assert_eq!(olean_count, 0, "no .olean artifacts allowed in lean/");
}

#[test]
fn law2_qdrant_dot_int_l2_int_and_cosine_product3_splitmix64() {
    let dot_phi = PhiFunctor0D::new(
        |p: &(u8, u8)| i32::from(p.0).wrapping_mul(i32::from(p.1)),
        |a: &i32, b: &i32| a.wrapping_add(*b),
        0i32,
        |m: &i32| *m,
    );
    let l2_phi = PhiFunctor0D::new(
        |p: &(u8, u8)| {
            let d = i32::from(p.0) - i32::from(p.1);
            d.wrapping_mul(d)
        },
        |a: &i32, b: &i32| a.wrapping_add(*b),
        0i32,
        |m: &i32| *m,
    );
    let norm1_phi = PhiFunctor0D::new(
        |p: &(u8, u8)| {
            let a = i32::from(p.0);
            a.wrapping_mul(a)
        },
        |a: &i32, b: &i32| a.wrapping_add(*b),
        0i32,
        |m: &i32| *m,
    );
    let norm2_phi = PhiFunctor0D::new(
        |p: &(u8, u8)| {
            let b = i32::from(p.1);
            b.wrapping_mul(b)
        },
        |a: &i32, b: &i32| a.wrapping_add(*b),
        0i32,
        |m: &i32| *m,
    );
    let cos3_phi = PhiFunctor0D::new(
        |p: &(u8, u8)| {
            let a = i32::from(p.0);
            let b = i32::from(p.1);
            (a.wrapping_mul(b), a.wrapping_mul(a), b.wrapping_mul(b))
        },
        |x: &(i32, i32, i32), y: &(i32, i32, i32)| {
            (
                x.0.wrapping_add(y.0),
                x.1.wrapping_add(y.1),
                x.2.wrapping_add(y.2),
            )
        },
        (0i32, 0i32, 0i32),
        |m: &(i32, i32, i32)| *m,
    );

    let mut seed = 0xD071_4200_CAFE_BABEu64;
    for case in 0..64usize {
        let len = (splitmix64(&mut seed) as usize) % 257;
        let w = 1 + ((splitmix64(&mut seed) as usize) % 37);
        let mut pairs = Vec::with_capacity(len);
        for _ in 0..len {
            let r = splitmix64(&mut seed);
            pairs.push(((r & 0xFF) as u8, ((r >> 8) & 0xFF) as u8));
        }

        let seq_dot = dot_phi.eval_seq(&pairs);
        let chk_dot = dot_phi.eval_chunk(w, &pairs);
        assert_eq!(
            seq_dot, chk_dot,
            "DotInt mismatch case={case} len={len} w={w}"
        );

        let seq_l2 = l2_phi.eval_seq(&pairs);
        let chk_l2 = l2_phi.eval_chunk(w, &pairs);
        assert_eq!(seq_l2, chk_l2, "L2Int mismatch case={case} len={len} w={w}");

        let seq_n1 = norm1_phi.eval_seq(&pairs);
        let seq_n2 = norm2_phi.eval_seq(&pairs);
        let chk_cos3 = cos3_phi.eval_chunk(w, &pairs);
        assert_eq!(
            chk_cos3,
            (seq_dot, seq_n1, seq_n2),
            "CosineProduct3 mismatch case={case} len={len} w={w}"
        );

        // Counterfactual sensitivity: flipping one pair must change at least one channel.
        if !pairs.is_empty() {
            let mut mutated = pairs.clone();
            mutated[0].0 = mutated[0].0.wrapping_add(1);
            let mut_dot = dot_phi.eval_chunk(w, &mutated);
            let mut_l2 = l2_phi.eval_chunk(w, &mutated);
            let mut_cos3 = cos3_phi.eval_chunk(w, &mutated);
            assert_ne!(mut_l2, chk_l2, "L2Int failed counterfactual sensitivity");
            assert_ne!(
                mut_cos3, chk_cos3,
                "CosineProduct3 failed counterfactual sensitivity"
            );
            if pairs[0].1 != 0 {
                assert_ne!(mut_dot, chk_dot, "DotInt failed counterfactual sensitivity");
            }
        }
    }
}

#[test]
fn law3_qdrant_xor_popcnt_and_first_hit_splitmix64() {
    let xor_popcnt_phi = PhiFunctor0D::new(
        |p: &(u64, u64)| (p.0 ^ p.1).count_ones() as usize,
        |a: &usize, b: &usize| a.wrapping_add(*b),
        0usize,
        |m: &usize| *m,
    );
    let first_mismatch_phi = PhiFunctor0D::new(
        |p: &(usize, u8, u8)| if p.1 != p.2 { Some(p.0) } else { None },
        |a: &Option<usize>, b: &Option<usize>| a.or(*b),
        None,
        |m: &Option<usize>| *m,
    );
    let byte_class_phi = PhiFunctor0D::new(
        |p: &(usize, u8)| if p.1 >= 0x80 { Some(p.0) } else { None },
        |a: &Option<usize>, b: &Option<usize>| a.or(*b),
        None,
        |m: &Option<usize>| *m,
    );

    let mut seed = 0xB1A4_9911_DEAD_BEEFu64;
    for case in 0..64usize {
        let len = 1 + ((splitmix64(&mut seed) as usize) % 193);
        let w = 1 + ((splitmix64(&mut seed) as usize) % 33);

        let mut words = Vec::with_capacity(len);
        let mut bytes = Vec::with_capacity(len);
        let mut indexed_bytes = Vec::with_capacity(len);
        for i in 0..len {
            let a = splitmix64(&mut seed);
            let b = splitmix64(&mut seed);
            words.push((a, b));
            let u = (a & 0xFF) as u8;
            let v = (b & 0xFF) as u8;
            bytes.push((i, u, v));
            indexed_bytes.push((i, u & 0x7F));
        }

        let seq_ham = xor_popcnt_phi.eval_seq(&words);
        let chk_ham = xor_popcnt_phi.eval_chunk(w, &words);
        assert_eq!(seq_ham, chk_ham, "XorPopcnt mismatch case={case}");

        let mut mut_words = words.clone();
        mut_words[0].0 ^= 1u64;
        assert_ne!(
            xor_popcnt_phi.eval_chunk(w, &mut_words),
            chk_ham,
            "XorPopcnt 1-bit flip must change Hamming sum"
        );

        assert_eq!(
            first_mismatch_phi.eval_seq(&bytes),
            first_mismatch_phi.eval_chunk(w, &bytes)
        );
        // Counterfactual: force index len-1 mismatch vs equal prefix.
        let mut equal_bytes: Vec<(usize, u8, u8)> = (0..len).map(|i| (i, 0x41u8, 0x41u8)).collect();
        assert_eq!(first_mismatch_phi.eval_chunk(w, &equal_bytes), None);
        equal_bytes[len - 1].2 = 0x42;
        assert_eq!(
            first_mismatch_phi.eval_chunk(w, &equal_bytes),
            Some(len - 1)
        );
        assert_ne!(first_mismatch_phi.eval_chunk(w, &equal_bytes), None);

        // NibbleLut & WriteOnceLatch first-hit coverage.
        let nibble_phi = PhiFunctor0D::new(
            |p: &(usize, u8)| {
                let lo = (p.1 & 0x0F) as usize;
                let hi = (p.1 >> 4) as usize;
                let lo_lut = [1u8; 16];
                let mut hi_lut = [0u8; 16];
                hi_lut[8..16].fill(1);
                if (lo_lut[lo] & hi_lut[hi]) != 0 {
                    Some(p.0)
                } else {
                    None
                }
            },
            |a: &Option<usize>, b: &Option<usize>| a.or(*b),
            None,
            |m: &Option<usize>| *m,
        );
        assert_eq!(nibble_phi.eval_chunk(w, &indexed_bytes), None);
        assert_eq!(byte_class_phi.eval_chunk(w, &indexed_bytes), None);
        indexed_bytes[0].1 |= 0x80;
        assert_eq!(byte_class_phi.eval_chunk(w, &indexed_bytes), Some(0));
        assert_eq!(nibble_phi.eval_chunk(w, &indexed_bytes), Some(0));
        assert_ne!(byte_class_phi.eval_chunk(w, &indexed_bytes), None);

        let latch_phi = PhiFunctor0D::new(
            |x: &Option<u64>| *x,
            |a: &Option<u64>, b: &Option<u64>| a.or(*b),
            None,
            |m: &Option<u64>| *m,
        );
        let latches: Vec<Option<u64>> = words
            .iter()
            .enumerate()
            .map(|(i, (v, _))| if i == len / 2 { Some(*v | 1) } else { None })
            .collect();
        assert_eq!(
            latch_phi.eval_seq(&latches),
            latch_phi.eval_chunk(w, &latches)
        );
        assert_ne!(latch_phi.eval_chunk(w, &latches), None);
    }
}

#[test]
fn law4_dispatch_admissible_0d_dominance_and_knockouts() {
    let good = DispatchCost {
        c0d_scalar: 1000,
        c_guard_tax: 10,
        c_vec_step: 4000,
    };
    let w = 32u64;
    assert!(dispatch_admissible(good, w));
    for n in 0..=256u64 {
        let base = scalar_baseline_cost(good, n);
        let uni = unified_dispatch_cost(good, w, n);
        assert!(
            99 * uni <= 100 * base,
            "0D->1D dominance violated at n={n}: 99*{uni} > 100*{base}"
        );
        if n >= w {
            assert!(uni <= base, "1D dominance violated at n={n}");
        }
    }

    // Counterfactual 0D vacuum knockout: excessive guard tax on tiny 0D leaf (1.22 -> 1.80 ns).
    let bad_leaf = DispatchCost {
        c0d_scalar: 100,
        c_guard_tax: 48,
        c_vec_step: 200,
    };
    assert!(!dispatch_admissible(bad_leaf, w));
    assert!(100 * scalar_baseline_cost(bad_leaf, 1) < 99 * unified_dispatch_cost(bad_leaf, w, 1));
    assert_ne!(
        dispatch_admissible(good, w),
        dispatch_admissible(bad_leaf, w)
    );

    // Gated fallback never regresses below 0.99x even for inadmissible leaves.
    for n in 0..=128u64 {
        let base = scalar_baseline_cost(bad_leaf, n);
        let gated = gated_cost(bad_leaf, w, n);
        assert!(99 * gated <= 100 * base);
        assert_eq!(gated, base);
    }

    // Counterfactual SplitMix64 sweep over random DispatchCost tuples.
    let mut seed = 0x0D0D_FACE_B00C_1234u64;
    for _ in 0..128 {
        let c0d = 10 + (splitmix64(&mut seed) % 500);
        let tax = splitmix64(&mut seed) % 100;
        let vec_step = 10 + (splitmix64(&mut seed) % (w * c0d + 200));
        let vc = DispatchCost {
            c0d_scalar: c0d,
            c_guard_tax: tax,
            c_vec_step: vec_step,
        };
        if dispatch_admissible(vc, w) {
            for n in [0u64, 1, 2, 15, 31, 32, 33, 64, 255] {
                assert!(99 * unified_dispatch_cost(vc, w, n) <= 100 * scalar_baseline_cost(vc, n));
            }
        }
        for n in [0u64, 1, 31, 32, 65] {
            assert!(99 * gated_cost(vc, w, n) <= 100 * scalar_baseline_cost(vc, n));
        }
    }
}
