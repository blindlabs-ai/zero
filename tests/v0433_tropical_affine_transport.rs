//! End-to-end ELF64 disassembly, SplitMix64 differential execution, and structural
//! recognizer verification for Cubical-Agda-certified Tropical `(max, +)` DP and
//! Unaligned Affine Stream Fusion transports (`v0.4.33`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use zero::asm::x86_64::affine_stream::emit_unaligned_affine_f32_elf64;
use zero::asm::x86_64::tropical_dp::emit_tropical_max_plus_dp_elf64;
use zero::cli::cargo_wrap::discover::discover_crate_tree;
use zero::opt::tropical_transport::{find_tropical_dp_loops, find_unaligned_affine_streams};

fn tmp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("zero_v0433_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("mkdir tmp");
    p
}

#[test]
fn tropical_dp_and_affine_elf64_disassemble_and_match_scalar_differential() {
    let dir = tmp_dir("exec");
    let (trop_elf, trop_len) =
        emit_tropical_max_plus_dp_elf64("zero_trop_probe").expect("emit tropical elf64");
    let (aff_elf, aff_len) =
        emit_unaligned_affine_f32_elf64("zero_aff_probe").expect("emit affine elf64");
    assert!(trop_len > 120 && aff_len > 60);

    let trop_o = dir.join("trop.o");
    let aff_o = dir.join("aff.o");
    fs::write(&trop_o, &trop_elf).unwrap();
    fs::write(&aff_o, &aff_elf).unwrap();

    // 1. Disassembly audit: zero `(bad)` instructions, required AVX2 instructions present.
    let dis_t = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&trop_o)
        .output()
        .expect("objdump trop.o");
    assert!(dis_t.status.success());
    let dis_t_s = String::from_utf8_lossy(&dis_t.stdout);
    assert!(!dis_t_s.contains("(bad)"), "bad insn in trop.o:\n{dis_t_s}");
    assert!(dis_t_s.contains("vmaxpd"), "missing vmaxpd:\n{dis_t_s}");
    assert!(dis_t_s.contains("vperm2f128"), "missing vperm2f128:\n{dis_t_s}");
    assert!(dis_t_s.contains("vpermq"), "missing vpermq:\n{dis_t_s}");
    assert!(dis_t_s.contains("vpcmpeqd"), "missing vpcmpeqd:\n{dis_t_s}");
    assert!(dis_t_s.contains("vzeroupper"), "missing vzeroupper:\n{dis_t_s}");

    let dis_a = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&aff_o)
        .output()
        .expect("objdump aff.o");
    assert!(dis_a.status.success());
    let dis_a_s = String::from_utf8_lossy(&dis_a.stdout);
    assert!(!dis_a_s.contains("(bad)"), "bad insn in aff.o:\n{dis_a_s}");
    assert!(dis_a_s.contains("vfmadd231ps"), "missing vfmadd231ps:\n{dis_a_s}");
    assert!(dis_a_s.contains("vzeroupper"), "missing vzeroupper:\n{dis_a_s}");

    // 2. Link & execute live SplitMix64 differential + counterfactual knockout probe.
    let probe_rs = dir.join("probe.rs");
    let probe_bin = dir.join("probe");
    fs::write(
        &probe_rs,
        r#"
#[repr(C)]
struct Params {
    prev_runs: *const u32,
    cur_runs: *mut u32,
    lut: *const f64,
    c_ins: f64,
    c_del: f64,
    key: u32,
    max_exp: u32,
    shift: u32,
    pad: u32,
}
unsafe extern "C" {
    fn zero_trop_probe(old: *const u32, prev: *const f64, cur: *mut f64, n: usize, p: *const Params);
    fn zero_aff_probe(dst: *mut u8, a: *const u8, b: *const u8, n: usize, alpha: f32, beta: f32);
}
fn sm64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
fn main() {
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let c_ins = -1.0f64;
    let c_del = -20.0f64;
    let base = 1.8f64;
    let max_exp = 16i32;
    let mut lut = [0.0f64; 17];
    for k in 0..=16 { lut[k] = base.powi(k as i32); }

    for &n in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257] {
        for &alphabet in &[2u32, 8, 32] {
            let old: Vec<u32> = (0..n).map(|_| (sm64(&mut seed) as u32) % alphabet).collect();
            let prev_scores: Vec<f64> = (0..=n).map(|i| -((i as f64) * 3.5) + ((sm64(&mut seed) % 1000) as f64) * 0.25).collect();
            let prev_runs: Vec<u32> = (0..=n).map(|_| (sm64(&mut seed) as u32) % 70).collect();
            let key = (sm64(&mut seed) as u32) % alphabet;
            let init0 = -12.0f64;

            // Scalar reference
            let mut ref_scores = vec![0.0f64; n + 1];
            let mut ref_runs = vec![99u32; n + 1];
            ref_runs.fill(0);
            ref_scores[0] = init0;
            for i in 1..=n {
                let ins = prev_scores[i] + c_ins;
                let del = ref_scores[i - 1] + c_del;
                let eq = if old[i - 1] == key {
                    let run = prev_runs[i - 1] + 1;
                    ref_runs[i] = run;
                    let exp = std::cmp::min(run as i32 / 4, max_exp);
                    prev_scores[i - 1] + base.powi(exp)
                } else {
                    f64::NEG_INFINITY
                };
                ref_scores[i] = ins.max(del).max(eq);
            }

            // AVX2 ELF64 kernel (with pre-dirtied cur_runs to prove zero-fill fusion!)
            let mut z_scores = vec![-999.0f64; n + 1];
            let mut z_runs = vec![77u32; n + 1];
            z_scores[0] = init0;
            let p = Params {
                prev_runs: prev_runs.as_ptr(),
                cur_runs: z_runs.as_mut_ptr(),
                lut: lut.as_ptr(),
                c_ins,
                c_del,
                key,
                max_exp: max_exp as u32,
                shift: 2,
                pad: 0,
            };
            unsafe { zero_trop_probe(old.as_ptr(), prev_scores.as_ptr(), z_scores.as_mut_ptr(), n, &p); }

            assert_eq!(z_runs, ref_runs, "runs mismatch n={n} alpha={alphabet}");
            for i in 0..=n {
                let diff = (z_scores[i] - ref_scores[i]).abs();
                let tol = 1e-11 * (1.0 + ref_scores[i].abs());
                assert!(diff <= tol, "score mismatch n={n} i={i}: got={} ref={} diff={diff}", z_scores[i], ref_scores[i]);
            }
        }
    }

    // Counterfactual knockout on tropical kernel: changing key changes output!
    {
        let old = vec![5u32; 32];
        let prev_scores = vec![10.0f64; 33];
        let prev_runs = vec![12u32; 33];
        let mut s1 = vec![0.0f64; 33];
        let mut s2 = vec![0.0f64; 33];
        let mut r1 = vec![0u32; 33];
        let mut r2 = vec![0u32; 33];
        let p1 = Params { prev_runs: prev_runs.as_ptr(), cur_runs: r1.as_mut_ptr(), lut: lut.as_ptr(), c_ins, c_del, key: 5, max_exp: 16, shift: 2, pad: 0 };
        let p2 = Params { prev_runs: prev_runs.as_ptr(), cur_runs: r2.as_mut_ptr(), lut: lut.as_ptr(), c_ins, c_del, key: 9, max_exp: 16, shift: 2, pad: 0 };
        unsafe {
            zero_trop_probe(old.as_ptr(), prev_scores.as_ptr(), s1.as_mut_ptr(), 32, &p1);
            zero_trop_probe(old.as_ptr(), prev_scores.as_ptr(), s2.as_mut_ptr(), 32, &p2);
        }
        assert_ne!(s1[16], s2[16], "counterfactual knockout failed on tropical key");
        assert_ne!(r1[16], r2[16], "counterfactual knockout failed on tropical runs");
    }

    // Differential + unaligned + in-place test for affine FMA kernel
    for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 384] {
        let mut a_f = vec![0.0f32; n];
        let mut b_f = vec![0.0f32; n];
        for i in 0..n {
            a_f[i] = ((sm64(&mut seed) % 2000) as f32 - 1000.0) * 0.01;
            b_f[i] = ((sm64(&mut seed) % 2000) as f32 - 1000.0) * 0.01;
        }
        let c = 7.0f32;
        let norm = 2.5f32;
        let alpha = c / (c + 1.0);
        let beta = 1.0 / (norm * (c + 1.0));
        // Deliberately test 1-byte unaligned slices!
        let mut a_bytes = vec![0xAAu8; 1 + n * 4];
        let mut b_bytes = vec![0xBBu8; 1 + n * 4];
        for i in 0..n {
            a_bytes[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&a_f[i].to_le_bytes());
            b_bytes[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&b_f[i].to_le_bytes());
        }
        let mut dst_bytes = a_bytes.clone();
        unsafe {
            zero_aff_probe(
                dst_bytes[1..].as_mut_ptr(),
                dst_bytes[1..].as_ptr(),
                b_bytes[1..].as_ptr(),
                n,
                alpha,
                beta,
            );
        }
        for i in 0..n {
            let got = f32::from_le_bytes(dst_bytes[1 + i * 4..1 + (i + 1) * 4].try_into().unwrap());
            let expected = (a_f[i] * c + b_f[i] / norm) / (c + 1.0);
            let diff = (got - expected).abs();
            assert!(diff <= 1e-5 * (1.0 + expected.abs()), "affine mismatch n={n} i={i} got={got} exp={expected}");
        }
        if n >= 16 {
            let mut dst2 = vec![0u8; n * 4];
            unsafe { zero_aff_probe(dst2.as_mut_ptr(), a_bytes[1..].as_ptr(), b_bytes[1..].as_ptr(), n, 1.0, -1.0); }
            assert_ne!(&dst_bytes[1..], &dst2[..], "counterfactual knockout failed on affine coeffs");
        }
    }
    println!("V0433_DIFFERENTIAL_OK");
}
"#,
    )
    .unwrap();

    let comp = Command::new("rustc")
        .args(["--edition=2024", "-O", "-o"])
        .arg(&probe_bin)
        .arg(&probe_rs)
        .args(["-C", &format!("link-arg={}", trop_o.display())])
        .args(["-C", &format!("link-arg={}", aff_o.display())])
        .output()
        .expect("rustc probe");
    assert!(
        comp.status.success(),
        "rustc probe failed:\n{}",
        String::from_utf8_lossy(&comp.stderr)
    );
    let run = Command::new(&probe_bin).output().expect("run probe");
    assert!(
        run.status.success(),
        "probe failed:\n{}\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("V0433_DIFFERENTIAL_OK"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn structural_recognizers_are_name_oblivious_and_fail_closed() {
    let dir = tmp_dir("recog");
    let lib_rs = dir.join("lib.rs");
    fs::write(
        &lib_rs,
        r#"
pub fn custom_dp_step(
    seq: &[char],
    prev_s: &[f64],
    cur_s: &mut [f64],
    prev_r: &[u32],
    cur_r: &mut [u32],
    ch: char,
) {
    for row in 1..=seq.len() {
        let a_ins = prev_s[row] + -2.0;
        let b_del = cur_s[row - 1] + -15.0;
        let c_eq = if seq[row - 1] == ch {
            let streak = prev_r[row - 1] + 1;
            cur_r[row] = streak;
            let pwr = std::cmp::min(streak as i32 / 8, 12);
            prev_s[row - 1] + 1.5_f64.powi(pwr)
        } else {
            f64::NEG_INFINITY
        };
        cur_s[row] = b_del.max(a_ins).max(c_eq);
    }
}

pub fn rejected_non_pow2_div(
    seq: &[char],
    prev_s: &[f64],
    cur_s: &mut [f64],
    prev_r: &[u32],
    cur_r: &mut [u32],
    ch: char,
) {
    for row in 1..=seq.len() {
        let a_ins = prev_s[row] + -2.0;
        let b_del = cur_s[row - 1] + -15.0;
        let c_eq = if seq[row - 1] == ch {
            let streak = prev_r[row - 1] + 1;
            cur_r[row] = streak;
            let pwr = std::cmp::min(streak as i32 / 3, 12);
            prev_s[row - 1] + 1.5_f64.powi(pwr)
        } else {
            f64::NEG_INFINITY
        };
        cur_s[row] = a_ins.max(b_del).max(c_eq);
    }
}
"#,
    )
    .unwrap();
    let tree = discover_crate_tree(&lib_rs).expect("discover");
    let matches = find_tropical_dp_loops(&tree);
    assert_eq!(matches.len(), 1, "expected 1 valid tropical match, got {matches:?}");
    assert_eq!(matches[0].run_shift, 3);
    assert_eq!(matches[0].old_expr, "seq");
    assert_ne!(matches[0].run_shift, 2, "must not hardcode shift=2");

    let aff_rs = dir.join("aff.rs");
    fs::write(
        &aff_rs,
        r#"
fn blend_helper(lhs: &mut Node, rhs: &Node, scale: f32, cnt: f32) {
    let tmp: Vec<_> = lhs.data.iter().zip(rhs.data.iter()).map(|(u, v)| (u * cnt + v / scale) / (cnt + 1.0)).collect();
    lhs.data = UnalignedVector::from_vec(tmp);
}
"#,
    )
    .unwrap();
    let atree = discover_crate_tree(&aff_rs).expect("discover aff");
    let amatches = find_unaligned_affine_streams(&atree);
    assert_eq!(amatches.len(), 1, "expected 1 affine match, got {amatches:?}");
    assert_eq!(amatches[0].a_expr, "lhs.data");
    assert_eq!(amatches[0].b_expr, "rhs.data");
    assert_ne!(amatches[0].a_expr, "mean.vector", "must not hardcode arroy names");
    let _ = fs::remove_dir_all(&dir);
}
