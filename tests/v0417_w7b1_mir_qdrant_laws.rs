//! Permanent `v0.4.17` Wave-7 Lane B1 (`O_W7B1`) MIR lowering laws for all 9 verbatim Qdrant kernels.

#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use rng::splitmix64;
use zero::fe::{parse_mir_crate_text, parse_mir_module};
use zero::ir::{ElemTy, Function, Op};

static TMP_ID: AtomicU64 = AtomicU64::new(0);

const QDRANT_VERBATIM_SRC: &str = r#"#![forbid(unsafe_code)]

type ScoreType = f32;

pub fn dot_similarity_bytes_i32(v1: &[u8], v2: &[u8]) -> i32 {
    let mut dot_product = 0;

    for (a, b) in v1.iter().zip(v2) {
        dot_product += i32::from(*a) * i32::from(*b);
    }

    dot_product
}

pub fn dot_similarity_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot_product = 0;

    for (a, b) in v1.iter().zip(v2) {
        dot_product += i32::from(*a) * i32::from(*b);
    }

    dot_product as ScoreType
}

pub fn euclid_similarity_bytes_i32(v1: &[u8], v2: &[u8]) -> i32 {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let diff = i32::from(*a) - i32::from(*b);
            diff * diff
        })
        .sum::<i32>()
}

pub fn euclid_similarity_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let diff = i32::from(*a) - i32::from(*b);
            diff * diff
        })
        .sum::<i32>() as ScoreType
}

pub fn cosine_similarity_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot_product = 0;
    let mut norm1 = 0;
    let mut norm2 = 0;

    for (a, b) in v1.iter().zip(v2) {
        dot_product += i32::from(*a) * i32::from(*b);
        norm1 += i32::from(*a) * i32::from(*a);
        norm2 += i32::from(*b) * i32::from(*b);
    }

    if norm1 == 0 || norm2 == 0 {
        return 0.0;
    }

    dot_product as ScoreType / (norm1 as ScoreType * norm2 as ScoreType).sqrt()
}

pub fn xor_popcnt_u64(v1: &[u64], v2: &[u64]) -> usize {
    let mut result = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        result += (b1 ^ b2).count_ones() as usize;
    }
    result
}

pub fn xor_popcnt_u8(v1: &[u8], v2: &[u8]) -> usize {
    let mut result = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        result += (b1 ^ b2).count_ones() as usize;
    }
    result
}

pub fn dot_similarity_f32(v1: &[f32], v2: &[f32]) -> f32 {
    v1.iter().zip(v2).map(|(a, b)| a * b).sum()
}

pub fn euclid_similarity_f32(v1: &[f32], v2: &[f32]) -> f32 {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<ScoreType>()
}
"#;

fn emit_mir_overflow_off(tag: &str, src: &str) -> String {
    let id = TMP_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir();
    let rs_path = dir.join(format!("zero_w7b1_{tag}_{}_{id}.rs", std::process::id()));
    let mir_path = dir.join(format!("zero_w7b1_{tag}_{}_{id}.mir", std::process::id()));
    fs::write(&rs_path, src).expect("write temp rust source");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            "qdrant_bench",
            "--edition",
            "2024",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-A",
            "warnings",
        ])
        .arg("-o")
        .arg(&mir_path)
        .arg(&rs_path)
        .output()
        .expect("spawn rustc");
    assert!(
        out.status.success(),
        "rustc --emit=mir failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mir = fs::read_to_string(&mir_path).expect("read MIR");
    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&mir_path);
    mir
}

fn theta_and_host_stats(f: &Function) -> (usize, usize, usize) {
    let mut theta_count = 0usize;
    let mut host_total = 0usize;
    let mut host_in_theta = 0usize;
    for node in &f.nodes {
        if matches!(node.op, Op::Theta { .. }) {
            theta_count += 1;
        }
        if matches!(node.op, Op::HostEffect { .. }) {
            host_total += 1;
            let mut cur = node.region;
            while let Some(reg) = f.regions.get(cur) {
                if matches!(reg.kind, zero::ir::RegionKind::ThetaBody { .. }) {
                    host_in_theta += 1;
                    break;
                }
                let Some(p) = reg.parent else { break };
                cur = p;
            }
        }
    }
    (theta_count, host_total, host_in_theta)
}

fn ref_dot_u8_i32(v1: &[u8], v2: &[u8]) -> i32 {
    let mut dot = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
    }
    dot
}

fn ref_dot_u8_f32(v1: &[u8], v2: &[u8]) -> f32 {
    ref_dot_u8_i32(v1, v2) as f32
}

fn ref_euclid_u8_i32(v1: &[u8], v2: &[u8]) -> i32 {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let d = i32::from(*a) - i32::from(*b);
            d * d
        })
        .sum::<i32>()
}

fn ref_euclid_u8_f32(v1: &[u8], v2: &[u8]) -> f32 {
    ref_euclid_u8_i32(v1, v2) as f32
}

fn ref_cosine_u8_f32(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot = 0i32;
    let mut n1 = 0i32;
    let mut n2 = 0i32;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
        n1 += i32::from(*a) * i32::from(*a);
        n2 += i32::from(*b) * i32::from(*b);
    }
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }
    dot as f32 / (n1 as f32 * n2 as f32).sqrt()
}

fn ref_xor_popcnt_u64(v1: &[u64], v2: &[u64]) -> usize {
    v1.iter()
        .zip(v2.iter())
        .map(|(&a, &b)| (a ^ b).count_ones() as usize)
        .sum()
}

fn ref_xor_popcnt_u8(v1: &[u8], v2: &[u8]) -> usize {
    v1.iter()
        .zip(v2.iter())
        .map(|(&a, &b)| (a ^ b).count_ones() as usize)
        .sum()
}

fn ref_dot_f32(v1: &[f32], v2: &[f32]) -> f32 {
    v1.iter().zip(v2).map(|(a, b)| a * b).sum()
}

fn ref_euclid_f32(v1: &[f32], v2: &[f32]) -> f32 {
    -v1.iter().zip(v2).map(|(a, b)| (a - b).powi(2)).sum::<f32>()
}

fn find_fn<'a>(fns: &'a [Function], name: &str) -> &'a Function {
    fns.iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("missing lowered function `{name}`"))
}

fn eval_u8_pair(f: &Function, a: &[u8], b: &[u8]) -> i64 {
    let mut bufs = vec![
        a.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(),
        b.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(),
    ];
    f.eval(&[], &mut bufs)
        .unwrap_or_else(|e| panic!("{}: eval failed: {e}", f.name))[0]
}

fn eval_u64_pair(f: &Function, a: &[u64], b: &[u64]) -> i64 {
    let mut bufs = vec![
        a.iter().map(|&x| x as i64).collect::<Vec<_>>(),
        b.iter().map(|&x| x as i64).collect::<Vec<_>>(),
    ];
    f.eval(&[], &mut bufs)
        .unwrap_or_else(|e| panic!("{}: eval failed: {e}", f.name))[0]
}

fn eval_f32_pair(f: &Function, a: &[f32], b: &[f32]) -> u32 {
    let mut bufs = vec![
        a.iter()
            .map(|&x| i64::from(x.to_bits()))
            .collect::<Vec<_>>(),
        b.iter()
            .map(|&x| i64::from(x.to_bits()))
            .collect::<Vec<_>>(),
    ];
    f.eval(&[], &mut bufs)
        .unwrap_or_else(|e| panic!("{}: eval failed: {e}", f.name))[0] as u32
}

#[test]
fn law1_all_9_qdrant_verbatim_kernels_strict_mir_theta_and_splitmix_parity() {
    let mir_text = emit_mir_overflow_off("qdrant_9", QDRANT_VERBATIM_SRC);
    let strict_mod = parse_mir_module(&mir_text).expect("strict MIR parse of all 9 Qdrant kernels");
    let crate_fns: Vec<Function> = parse_mir_crate_text(&mir_text)
        .expect("crate MIR parse of all 9 Qdrant kernels")
        .into_iter()
        .map(|(_, f)| f)
        .collect();

    let expected_names = [
        "dot_similarity_bytes_i32",
        "dot_similarity_bytes",
        "euclid_similarity_bytes_i32",
        "euclid_similarity_bytes",
        "cosine_similarity_bytes",
        "xor_popcnt_u64",
        "xor_popcnt_u8",
        "dot_similarity_f32",
        "euclid_similarity_f32",
    ];
    for name in expected_names {
        for funcs in [&strict_mod.functions, &crate_fns] {
            let f = find_fn(funcs, name);
            f.validate()
                .unwrap_or_else(|e| panic!("{name}: validate failed: {e}"));
            let (thetas, host_total, host_in_theta) = theta_and_host_stats(f);
            assert!(thetas >= 1, "{name}: expected Op::Theta >= 1, got {thetas}");
            assert_eq!(host_total, 0, "{name}: expected 0 Op::HostEffect nodes");
            assert_eq!(
                host_in_theta, 0,
                "{name}: expected 0 Op::HostEffect inside Theta"
            );
        }
    }

    let f_dot_i32 = find_fn(&strict_mod.functions, "dot_similarity_bytes_i32");
    let f_dot_f32 = find_fn(&strict_mod.functions, "dot_similarity_bytes");
    let f_euc_i32 = find_fn(&strict_mod.functions, "euclid_similarity_bytes_i32");
    let f_euc_f32 = find_fn(&strict_mod.functions, "euclid_similarity_bytes");
    let f_cos_u8 = find_fn(&strict_mod.functions, "cosine_similarity_bytes");
    let f_pop_u64 = find_fn(&strict_mod.functions, "xor_popcnt_u64");
    let f_pop_u8 = find_fn(&strict_mod.functions, "xor_popcnt_u8");
    let f_dot_fp = find_fn(&strict_mod.functions, "dot_similarity_f32");
    let f_euc_fp = find_fn(&strict_mod.functions, "euclid_similarity_f32");

    assert_eq!(f_dot_f32.return_tys, vec![ElemTy::F32]);
    assert_eq!(f_euc_f32.return_tys, vec![ElemTy::F32]);
    assert_eq!(f_cos_u8.return_tys, vec![ElemTy::F32]);
    assert_eq!(f_dot_fp.return_tys, vec![ElemTy::F32]);
    assert_eq!(f_euc_fp.return_tys, vec![ElemTy::F32]);

    // Empty and zero-norm edge cases.
    assert_eq!(eval_u8_pair(f_dot_i32, &[], &[]), 0);
    assert_eq!(eval_u8_pair(f_dot_f32, &[], &[]) as u32, 0.0f32.to_bits());
    assert_eq!(eval_u8_pair(f_euc_i32, &[], &[]), 0);
    assert_eq!(eval_u8_pair(f_euc_f32, &[], &[]) as u32, 0.0f32.to_bits());
    assert_eq!(eval_u8_pair(f_cos_u8, &[], &[]) as u32, 0.0f32.to_bits());
    assert_eq!(
        eval_u8_pair(f_cos_u8, &[0; 16], &[1; 16]) as u32,
        0.0f32.to_bits()
    );
    assert_eq!(eval_u64_pair(f_pop_u64, &[], &[]), 0);
    assert_eq!(eval_u8_pair(f_pop_u8, &[], &[]), 0);
    assert_eq!(eval_f32_pair(f_dot_fp, &[], &[]), 0.0f32.to_bits());
    assert_eq!(eval_f32_pair(f_euc_fp, &[], &[]), (-0.0f32).to_bits());

    // SplitMix64 differential parity across varied lengths + counterfactual checks.
    let mut rng_a = 0xD1B5_4A32_D192_ED03u64;
    let mut rng_b = 0x94D0_49BB_1331_11EBu64;
    for len in [1usize, 3, 7, 16, 31, 32, 33, 64] {
        let mut a_u8 = Vec::with_capacity(len);
        let mut b_u8 = Vec::with_capacity(len);
        let mut a_u64 = Vec::with_capacity(len);
        let mut b_u64 = Vec::with_capacity(len);
        let mut a_f32 = Vec::with_capacity(len);
        let mut b_f32 = Vec::with_capacity(len);
        let mut c_f32 = Vec::with_capacity(len);

        for _ in 0..len {
            let x = splitmix64(&mut rng_a);
            let y = splitmix64(&mut rng_b);
            let z = splitmix64(&mut rng_b);
            a_u8.push((x & 0xFF) as u8);
            b_u8.push((y & 0xFF) as u8);
            a_u64.push(x);
            b_u64.push(y);
            let fa = ((x & 0xFFFF) as i16 as f32) * 0.015_625;
            let fb = ((y & 0xFFFF) as i16 as f32) * 0.015_625;
            let fc = ((z & 0xFFFF) as i16 as f32) * 0.015_625 + 0.5;
            a_f32.push(fa);
            b_f32.push(fb);
            c_f32.push(fc);
        }
        // Guarantee at least one non-zero entry and single-bit counterfactual perturbation.
        a_u8[0] |= 1;
        b_u8[0] |= 1;
        let mut c_u8 = b_u8.clone();
        c_u8[0] ^= 1;
        let mut c_u64 = b_u64.clone();
        c_u64[0] ^= 1;

        assert_eq!(
            eval_u8_pair(f_dot_i32, &a_u8, &b_u8) as i32,
            ref_dot_u8_i32(&a_u8, &b_u8),
            "dot_u8_i32 parity len={len}"
        );
        assert_ne!(
            eval_u8_pair(f_dot_i32, &a_u8, &b_u8),
            eval_u8_pair(f_dot_i32, &a_u8, &c_u8)
        );

        assert_eq!(
            eval_u8_pair(f_dot_f32, &a_u8, &b_u8) as u32,
            ref_dot_u8_f32(&a_u8, &b_u8).to_bits(),
            "dot_u8_f32 IntToFloat parity len={len}"
        );
        assert_ne!(
            eval_u8_pair(f_dot_f32, &a_u8, &b_u8),
            eval_u8_pair(f_dot_f32, &a_u8, &c_u8)
        );

        assert_eq!(
            eval_u8_pair(f_euc_i32, &a_u8, &b_u8) as i32,
            ref_euclid_u8_i32(&a_u8, &b_u8),
            "euclid_u8_i32 parity len={len}"
        );
        assert_ne!(
            eval_u8_pair(f_euc_i32, &a_u8, &b_u8),
            eval_u8_pair(f_euc_i32, &a_u8, &c_u8)
        );

        assert_eq!(
            eval_u8_pair(f_euc_f32, &a_u8, &b_u8) as u32,
            ref_euclid_u8_f32(&a_u8, &b_u8).to_bits(),
            "euclid_u8_f32 IntToFloat parity len={len}"
        );
        assert_ne!(
            eval_u8_pair(f_euc_f32, &a_u8, &b_u8),
            eval_u8_pair(f_euc_f32, &a_u8, &c_u8)
        );

        assert_eq!(
            eval_u8_pair(f_cos_u8, &a_u8, &b_u8) as u32,
            ref_cosine_u8_f32(&a_u8, &b_u8).to_bits(),
            "cosine_u8_f32 parity len={len}"
        );
        if len >= 2 {
            let mut cos_c = b_u8.clone();
            cos_c[1] ^= 0x7F;
            assert_ne!(
                eval_u8_pair(f_cos_u8, &a_u8, &b_u8),
                eval_u8_pair(f_cos_u8, &a_u8, &cos_c)
            );
        }

        assert_eq!(
            eval_u64_pair(f_pop_u64, &a_u64, &b_u64) as usize,
            ref_xor_popcnt_u64(&a_u64, &b_u64),
            "xor_popcnt_u64 parity len={len}"
        );
        assert_ne!(
            eval_u64_pair(f_pop_u64, &a_u64, &b_u64),
            eval_u64_pair(f_pop_u64, &a_u64, &c_u64)
        );

        assert_eq!(
            eval_u8_pair(f_pop_u8, &a_u8, &b_u8) as usize,
            ref_xor_popcnt_u8(&a_u8, &b_u8),
            "xor_popcnt_u8 parity len={len}"
        );
        assert_ne!(
            eval_u8_pair(f_pop_u8, &a_u8, &b_u8),
            eval_u8_pair(f_pop_u8, &a_u8, &c_u8)
        );

        assert_eq!(
            eval_f32_pair(f_dot_fp, &a_f32, &b_f32),
            ref_dot_f32(&a_f32, &b_f32).to_bits(),
            "dot_f32 parity len={len}"
        );
        assert_ne!(
            eval_f32_pair(f_dot_fp, &a_f32, &b_f32),
            eval_f32_pair(f_dot_fp, &a_f32, &c_f32)
        );

        assert_eq!(
            eval_f32_pair(f_euc_fp, &a_f32, &b_f32),
            ref_euclid_f32(&a_f32, &b_f32).to_bits(),
            "euclid_f32 parity len={len}"
        );
        assert_ne!(
            eval_f32_pair(f_euc_fp, &a_f32, &b_f32),
            eval_f32_pair(f_euc_fp, &a_f32, &c_f32)
        );
    }
}

#[test]
fn law2_int_to_float_signed_unsigned_and_map_sum_variants() {
    let src = r#"
pub fn i32_to_f32_neg(x: i32) -> f32 {
    x as f32
}

pub fn u32_to_f32_hi(x: u32) -> f32 {
    x as f32
}

pub fn filter_map_sum_u32(v1: &[u32], v2: &[u32]) -> u32 {
    v1.iter()
        .zip(v2)
        .filter(|&(a, b)| *a > *b)
        .map(|(a, b)| a - b)
        .sum::<u32>()
}

pub fn map_sum_usize(v1: &[u8], v2: &[u8]) -> usize {
    v1.iter().zip(v2).map(|(a, b)| (*a ^ *b) as usize).sum::<usize>()
}
"#;
    let mir_text = emit_mir_overflow_off("int_to_float_variants", src);
    let m = parse_mir_module(&mir_text).expect("strict MIR parse");

    let fi = find_fn(&m.functions, "i32_to_f32_neg");
    for x in [0i32, -1, -287, 123_456, i32::MIN, i32::MAX] {
        let got = fi.eval(&[i64::from(x)], &mut []).expect("eval i32->f32")[0] as u32;
        assert_eq!(got, (x as f32).to_bits());
    }
    assert_ne!(
        fi.eval(&[-5], &mut []).unwrap()[0],
        fi.eval(&[5], &mut []).unwrap()[0]
    );

    let fu = find_fn(&m.functions, "u32_to_f32_hi");
    for x in [0u32, 1, 0x8000_0001, u32::MAX] {
        let got = fu.eval(&[i64::from(x)], &mut []).expect("eval u32->f32")[0] as u32;
        assert_eq!(got, (x as f32).to_bits());
    }

    let fms = find_fn(&m.functions, "filter_map_sum_u32");
    let (th1, ht1, hit1) = theta_and_host_stats(fms);
    assert!(th1 >= 1 && ht1 == 0 && hit1 == 0);
    let mut b1 = vec![vec![10, 2, 30, 4], vec![3, 9, 12, 4]];
    let got_fms = fms.eval(&[], &mut b1).expect("eval filter_map_sum_u32")[0] as u32;
    assert_eq!(got_fms, (10 - 3) + (30 - 12));

    let msu = find_fn(&m.functions, "map_sum_usize");
    let (th2, ht2, hit2) = theta_and_host_stats(msu);
    assert!(th2 >= 1 && ht2 == 0 && hit2 == 0);
    let got_msu = eval_u8_pair(msu, &[0xAA, 0x0F], &[0x55, 0x0F]) as usize;
    assert_eq!(got_msu, 0xFF);
}
