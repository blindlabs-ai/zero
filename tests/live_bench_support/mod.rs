#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use zero::asm::ExecSpec;
use zero::cli::bench_kernels::{
    ref_backward_deque_idx, ref_byte_cmp_ct, ref_cyclic_slice_acc, ref_idct8_1d_combine,
    ref_rans_refill_branchless, ref_wtx_mask_xor8_u32, ref_zcc_paeth_pred8, ref_zcc_zigzag_u8_8,
};

static RUSTC_BENCH_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Debug)]
pub struct RustcTiming {
    pub single_ns: f64,
    pub batch_ns: f64,
    pub out_hex: String,
}

pub fn to_i32_le(vals: &[i32]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn to_u32_le(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn to_i64_le(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn to_u64_le(vals: &[u64]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

pub fn kernel_exec_spec(name: &str, bench_iters: u64, batch_blocks: usize) -> (ExecSpec, Vec<u8>) {
    match name {
        "backward_deque_idx" => {
            let idx = [10u64, 500, 1, 999_999, 42, 777, 100, 0];
            let last = [100u64, 200, 1, 0, 40, 800, 100, 5];
            let mut out = [0u64; 8];
            ref_backward_deque_idx(&idx, &last, &mut out);
            (
                ExecSpec {
                    buf_inputs: vec![to_u64_le(&idx), to_u64_le(&last), vec![0u8; 64]],
                    primary_out_buf: Some(2),
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                to_u64_le(&out),
            )
        }
        "byte_cmp_ct" => {
            let lhs = [0u8, 127, 255, 42, 10, 200, 1, 99];
            let rhs = [0u8, 128, 255, 42, 11, 199, 1, 0];
            let mut out = [0u8; 8];
            ref_byte_cmp_ct(&lhs, &rhs, &mut out);
            (
                ExecSpec {
                    buf_inputs: vec![lhs.to_vec(), rhs.to_vec(), vec![0u8; 8]],
                    primary_out_buf: Some(2),
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                out.to_vec(),
            )
        }
        "idct8_1d_combine" => {
            let even = [100_000i64, -50_000, 3_000_000_000, -10];
            let odd = [30_000i64, 20_000, 1_000_000_000, 20];
            let mut out = [0i32; 8];
            ref_idct8_1d_combine(&even, &odd, &mut out);
            (
                ExecSpec {
                    buf_inputs: vec![to_i64_le(&even), to_i64_le(&odd), vec![0u8; 32]],
                    primary_out_buf: Some(2),
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                to_i32_le(&out),
            )
        }
        "rans_refill_branchless" => {
            let (st, adv) = ref_rans_refill_branchless(10_000, 0xABCD);
            let mut expected = Vec::with_capacity(16);
            expected.extend_from_slice(&st.to_le_bytes());
            expected.extend_from_slice(&[0u8; 4]);
            expected.extend_from_slice(&(adv as u64).to_le_bytes());
            (
                ExecSpec {
                    scalar_args: vec![10_000, 0xABCD],
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                expected,
            )
        }
        "zcc_paeth_pred8" => {
            let w = [10i32, 200, 50, 128, 0, 255, 77, 19];
            let n = [15i32, 190, 60, 128, 255, 0, 80, 21];
            let nw = [12i32, 210, 40, 128, 128, 128, 70, 20];
            let mut out = [0i32; 8];
            ref_zcc_paeth_pred8(&w, &n, &nw, &mut out);
            (
                ExecSpec {
                    buf_inputs: vec![to_i32_le(&w), to_i32_le(&n), to_i32_le(&nw), vec![0u8; 32]],
                    primary_out_buf: Some(3),
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                to_i32_le(&out),
            )
        }
        "zcc_zigzag_u8_8" => {
            let err = [0i32, -1, 1, -2, 2, -128, 127, -42];
            let mut out = [0i32; 8];
            ref_zcc_zigzag_u8_8(&err, &mut out);
            (
                ExecSpec {
                    buf_inputs: vec![to_i32_le(&err), vec![0u8; 32]],
                    primary_out_buf: Some(1),
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                to_i32_le(&out),
            )
        }
        "wtx_mask_xor8_u32" => {
            let src = [
                0x1122_3344u32,
                0xDEAD_BEEF,
                0x0000_0001,
                0x8000_0000,
                0xCAFE_BABE,
                0x1234_5678,
                0xFFFF_FFFF,
                0x0,
            ];
            let mask = 0xA5A5_5A5Au32;
            let mut out = [0u32; 8];
            ref_wtx_mask_xor8_u32(&src, &mut out, mask);
            (
                ExecSpec {
                    buf_inputs: vec![to_u32_le(&src), vec![0u8; 32]],
                    scalar_args: vec![i64::from(mask)],
                    primary_out_buf: Some(1),
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                to_u32_le(&out),
            )
        }
        "cyclic_slice_acc" => {
            let xs = [10i64, -4, 7, 100, -25, 13, 0, -9];
            let acc = ref_cyclic_slice_acc(&xs, 8);
            (
                ExecSpec {
                    buf_inputs: vec![to_i64_le(&xs)],
                    scalar_args: vec![8],
                    bench_iters,
                    batch_blocks,
                    ..ExecSpec::default()
                },
                acc.to_le_bytes().to_vec(),
            )
        }
        other => panic!("unknown kernel {other}"),
    }
}

fn compile_and_run_rustc_o3(tag: &str, harness: &str) -> String {
    let id = RUSTC_BENCH_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let rs_path = dir.join(format!("zero_rustc_{tag}_{pid}_{id}.rs"));
    let bin_path = dir.join(format!("zero_rustc_{tag}_{pid}_{id}"));
    fs::write(&rs_path, harness).expect("write rustc bench harness");
    let comp = Command::new("rustc")
        .args([
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            rs_path.to_str().expect("utf8 path"),
            "-o",
            bin_path.to_str().expect("utf8 bin"),
        ])
        .output()
        .expect("run rustc -O3");
    let _ = fs::remove_file(&rs_path);
    assert!(
        comp.status.success(),
        "rustc -O3 {tag} failed: {}",
        String::from_utf8_lossy(&comp.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run rustc bench");
    let _ = fs::remove_file(&bin_path);
    assert!(run.status.success(), "rustc {tag} exec failed");
    String::from_utf8_lossy(&run.stdout).into_owned()
}

pub fn measure_rustc_o3_baselines() -> BTreeMap<String, RustcTiming> {
    let harness = r#"
#![forbid(unsafe_code)]
use std::hint::black_box;
use std::time::Instant;

#[inline(never)]
pub fn backward_deque_idx(elem_idx: &[u64; 8], elem_idx_last: &[u64; 8], out: &mut [u64; 8]) {
    for k in 0..8usize {
        out[k] = elem_idx_last[k].wrapping_sub(elem_idx[k]) % 9223372036854775807u64;
    }
}
#[inline(never)]
pub fn byte_cmp_ct(lhs: &[u8; 8], rhs: &[u8; 8], out: &mut [u8; 8]) {
    for k in 0..8usize {
        let diff = lhs[k] ^ rhs[k];
        out[k] = if diff < 1 { 1u8 } else { 0u8 };
    }
}
#[inline(never)]
pub fn idct8_1d_combine(even: &[i64; 4], odd: &[i64; 4], out: &mut [i32; 8]) {
    for k in 0..4usize {
        let a = even[k];
        let b = odd[k];
        if (-70_000_000_000..=70_000_000_000).contains(&a) && (-70_000_000_000..=70_000_000_000).contains(&b) {
            let s = a + b;
            let d = a - b;
            out[k] = if s > 2_147_483_647 { 2_147_483_647 } else if s < -2_147_483_648 { -2_147_483_648 } else { s as i32 };
            out[7 - k] = if d > 2_147_483_647 { 2_147_483_647 } else if d < -2_147_483_648 { -2_147_483_648 } else { d as i32 };
        } else {
            out[k] = 0;
            out[7 - k] = 0;
        }
    }
}
#[inline(never)]
pub fn rans_refill_branchless(next: u32, word: u16) -> (u32, usize) {
    let need = if next < 32_768 { 1u32 } else { 0u32 };
    let mask = 0u32.wrapping_sub(need);
    let refill = (next << 16) | (word as u32);
    let state = next ^ ((refill ^ next) & mask);
    (state, (need as usize) << 1)
}
#[inline(never)]
pub fn zcc_paeth_pred8(w: &[i32; 8], n: &[i32; 8], nw: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        let d_n = n[k] - nw[k];
        let pa = d_n.max(-d_n);
        let d_w = w[k] - nw[k];
        let pb = d_w.max(-d_w);
        let d_c = d_w + d_n;
        let pc = d_c.max(-d_c);
        let m_ab = (pa - pb - 1) >> 31;
        let m_ac = (pa - pc - 1) >> 31;
        let m_bc = (pb - pc - 1) >> 31;
        let sel_w = m_ab & m_ac;
        let n_or_nw = nw[k] ^ ((n[k] ^ nw[k]) & m_bc);
        out[k] = n_or_nw ^ ((w[k] ^ n_or_nw) & sel_w);
    }
}
#[inline(never)]
pub fn zcc_zigzag_u8_8(err: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255;
    }
}
#[inline(never)]
pub fn wtx_mask_xor8_u32(src: &[u32; 8], out: &mut [u32; 8], mask: u32) {
    for k in 0..8usize {
        out[k] = src[k] ^ mask;
    }
}
#[inline(never)]
pub fn cyclic_slice_acc(xs: &[i64], n: usize) -> i64 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < n && i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}

fn bench(calls: u64, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 { f(); }
    let mut s = [0.0f64; 9];
    for slot in &mut s {
        let t0 = Instant::now();
        f();
        *slot = t0.elapsed().as_nanos() as f64 / calls as f64;
    }
    s.sort_by(|a, b| a.total_cmp(b));
    s[4]
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::new();
    for b in bytes { s.push_str(&format!("{b:02x}")); }
    s
}

fn main() {
    let iters = 2_000_000u64;

    let idx = [10u64, 500, 1, 999_999, 42, 777, 100, 0];
    let last = [100u64, 200, 1, 0, 40, 800, 100, 5];
    let mut o64 = [0u64; 8];
    let t_bwd = bench(iters, || {
        for _ in 0..iters { backward_deque_idx(black_box(&idx), black_box(&last), black_box(&mut o64)); }
    });
    let idx_v = vec![idx; 85];
    let last_v = vec![last; 85];
    let mut o64_v = vec![[0u64; 8]; 85];
    let tb_bwd = bench(85 * 24_576, || {
        for _ in 0..24_576 {
            for b in 0..85 { backward_deque_idx(&idx_v[b], &last_v[b], &mut o64_v[b]); }
            black_box(&o64_v);
        }
    });
    let b_bwd: Vec<u8> = o64.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!("RUSTC backward_deque_idx {t_bwd:.4} {tb_bwd:.4} {}", hex(&b_bwd));

    let lhs = [0u8, 127, 255, 42, 10, 200, 1, 99];
    let rhs = [0u8, 128, 255, 42, 11, 199, 1, 0];
    let mut o8 = [0u8; 8];
    let t_cmp = bench(iters, || {
        for _ in 0..iters { byte_cmp_ct(black_box(&lhs), black_box(&rhs), black_box(&mut o8)); }
    });
    let lhs_v = vec![lhs; 512];
    let rhs_v = vec![rhs; 512];
    let mut o8_v = vec![[0u8; 8]; 512];
    let tb_cmp = bench(512 * 4_096, || {
        for _ in 0..4_096 {
            for b in 0..512 { byte_cmp_ct(&lhs_v[b], &rhs_v[b], &mut o8_v[b]); }
            black_box(&o8_v);
        }
    });
    println!("RUSTC byte_cmp_ct {t_cmp:.4} {tb_cmp:.4} {}", hex(&o8));

    let even = [100_000i64, -50_000, 3_000_000_000, -10];
    let odd = [30_000i64, 20_000, 1_000_000_000, 20];
    let mut o32 = [0i32; 8];
    let t_idct = bench(iters, || {
        for _ in 0..iters { idct8_1d_combine(black_box(&even), black_box(&odd), black_box(&mut o32)); }
    });
    let even_v = vec![even; 170];
    let odd_v = vec![odd; 170];
    let mut o32_idct_v = vec![[0i32; 8]; 170];
    let tb_idct = bench(170 * 16_384, || {
        for _ in 0..16_384 {
            for b in 0..170 { idct8_1d_combine(&even_v[b], &odd_v[b], &mut o32_idct_v[b]); }
            black_box(&o32_idct_v);
        }
    });
    let b_idct: Vec<u8> = o32.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!("RUSTC idct8_1d_combine {t_idct:.4} {tb_idct:.4} {}", hex(&b_idct));

    let mut rans_out = (0u32, 0usize);
    let t_rans = bench(iters, || {
        for _ in 0..iters { rans_out = rans_refill_branchless(black_box(10_000), black_box(0xABCD)); }
    });
    let tb_rans = bench(256 * 8_192, || {
        for _ in 0..8_192 {
            for _ in 0..256 { black_box(rans_refill_branchless(black_box(10_000), black_box(0xABCD))); }
        }
    });
    let mut b_rans = Vec::new();
    b_rans.extend_from_slice(&rans_out.0.to_le_bytes());
    b_rans.extend_from_slice(&[0u8; 4]);
    b_rans.extend_from_slice(&(rans_out.1 as u64).to_le_bytes());
    println!("RUSTC rans_refill_branchless {t_rans:.4} {tb_rans:.4} {}", hex(&b_rans));

    let w = [10i32, 200, 50, 128, 0, 255, 77, 19];
    let n = [15i32, 190, 60, 128, 255, 0, 80, 21];
    let nw = [12i32, 210, 40, 128, 128, 128, 70, 20];
    let t_paeth = bench(iters, || {
        for _ in 0..iters { zcc_paeth_pred8(black_box(&w), black_box(&n), black_box(&nw), black_box(&mut o32)); }
    });
    let w_v = vec![w; 128];
    let n_v = vec![n; 128];
    let nw_v = vec![nw; 128];
    let mut o32_paeth_v = vec![[0i32; 8]; 128];
    let tb_paeth = bench(128 * 16_384, || {
        for _ in 0..16_384 {
            for b in 0..128 { zcc_paeth_pred8(&w_v[b], &n_v[b], &nw_v[b], &mut o32_paeth_v[b]); }
            black_box(&o32_paeth_v);
        }
    });
    let b_paeth: Vec<u8> = o32.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!("RUSTC zcc_paeth_pred8 {t_paeth:.4} {tb_paeth:.4} {}", hex(&b_paeth));

    let err = [0i32, -1, 1, -2, 2, -128, 127, -42];
    let t_zz = bench(iters, || {
        for _ in 0..iters { zcc_zigzag_u8_8(black_box(&err), black_box(&mut o32)); }
    });
    let err_v = vec![err; 256];
    let mut o32_zz_v = vec![[0i32; 8]; 256];
    let tb_zz = bench(256 * 8_192, || {
        for _ in 0..8_192 {
            for b in 0..256 { zcc_zigzag_u8_8(&err_v[b], &mut o32_zz_v[b]); }
            black_box(&o32_zz_v);
        }
    });
    let b_zz: Vec<u8> = o32.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!("RUSTC zcc_zigzag_u8_8 {t_zz:.4} {tb_zz:.4} {}", hex(&b_zz));

    let wtx_src = [0x1122_3344u32, 0xDEAD_BEEF, 0x0000_0001, 0x8000_0000, 0xCAFE_BABE, 0x1234_5678, 0xFFFF_FFFF, 0x0];
    let mut o_u32 = [0u32; 8];
    let t_wtx = bench(iters, || {
        for _ in 0..iters { wtx_mask_xor8_u32(black_box(&wtx_src), black_box(&mut o_u32), black_box(0xA5A5_5A5A)); }
    });
    let wtx_v = vec![wtx_src; 256];
    let mut o_u32_v = vec![[0u32; 8]; 256];
    let tb_wtx = bench(256 * 8_192, || {
        for _ in 0..8_192 {
            for b in 0..256 { wtx_mask_xor8_u32(&wtx_v[b], &mut o_u32_v[b], 0xA5A5_5A5A); }
            black_box(&o_u32_v);
        }
    });
    let b_wtx: Vec<u8> = o_u32.iter().flat_map(|x| x.to_le_bytes()).collect();
    println!("RUSTC wtx_mask_xor8_u32 {t_wtx:.4} {tb_wtx:.4} {}", hex(&b_wtx));

    let xs = [10i64, -4, 7, 100, -25, 13, 0, -9];
    let mut acc_out = 0i64;
    let t_cyc = bench(500_000, || {
        for _ in 0..500_000 { acc_out = cyclic_slice_acc(black_box(&xs), black_box(8)); }
    });
    let xs_v = vec![xs; 256];
    let tb_cyc = bench(256 * 2_048, || {
        for _ in 0..2_048 {
            for b in 0..256 { black_box(cyclic_slice_acc(&xs_v[b], 8)); }
        }
    });
    println!("RUSTC cyclic_slice_acc {t_cyc:.4} {tb_cyc:.4} {}", hex(&acc_out.to_le_bytes()));
}
"#;

    let stdout = compile_and_run_rustc_o3("o3_bench", harness);
    let mut out = BTreeMap::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() == 5 && parts[0] == "RUSTC" {
            let single_ns: f64 = parts[2].parse().expect("parse single ns");
            let batch_ns: f64 = parts[3].parse().expect("parse batch ns");
            out.insert(
                parts[1].to_owned(),
                RustcTiming {
                    single_ns,
                    batch_ns,
                    out_hex: parts[4].to_owned(),
                },
            );
        }
    }
    out
}

pub fn measure_rustc_o3_multiblock() -> BTreeMap<(String, usize), f64> {
    let harness = r#"
#![forbid(unsafe_code)]
use std::hint::black_box;
use std::time::Instant;

#[inline(never)]
pub fn cyclic_slice_acc(xs: &[i64], n: usize) -> i64 {
    let mut acc = 0i64;
    let mut i = 0usize;
    while i < n && i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}
#[inline(never)]
pub fn slice_acc_i32(xs: &[i32], n: usize) -> i32 {
    let mut acc = 0i32;
    let mut i = 0usize;
    while i < n && i < xs.len() {
        acc = acc.wrapping_add(xs[i].wrapping_mul(3).wrapping_add(1));
        i += 1;
    }
    acc
}
#[inline(never)]
pub fn slice_xor_map_u32(src: &[u32], out: &mut [u32], n: usize, mask: u32) -> usize {
    let mut i = 0usize;
    while i < n && i < src.len() && i < out.len() {
        out[i] = src[i] ^ mask;
        i += 1;
    }
    i
}
fn bench(calls: u64, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 { f(); }
    let mut s = [0.0f64; 9];
    for slot in &mut s {
        let t0 = Instant::now();
        f();
        *slot = t0.elapsed().as_nanos() as f64 / calls as f64;
    }
    s.sort_by(|a, b| a.total_cmp(b));
    s[4]
}
fn main() {
    for (n, iters) in [(64usize, 200_000u64), (256, 100_000), (1024, 25_000), (4096, 10_000)] {
        let xs64: Vec<i64> = (0..n).map(|k| ((k as i64).wrapping_mul(17) ^ 0x55) - 19).collect();
        let t_c = bench(iters, || {
            for _ in 0..iters { black_box(cyclic_slice_acc(black_box(&xs64), black_box(n))); }
        });
        println!("RUSTC_MB cyclic_slice_acc {n} {t_c:.4}");

        let xs32: Vec<i32> = (0..n).map(|k| ((k as i32).wrapping_mul(13) ^ 0x2B) - 7).collect();
        let t_a = bench(iters, || {
            for _ in 0..iters { black_box(slice_acc_i32(black_box(&xs32), black_box(n))); }
        });
        println!("RUSTC_MB slice_acc_i32 {n} {t_a:.4}");

        let src: Vec<u32> = (0..n).map(|k| (k as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A).collect();
        let mut dst = vec![0u32; n];
        let t_x = bench(iters, || {
            for _ in 0..iters {
                black_box(slice_xor_map_u32(black_box(&src), black_box(&mut dst), black_box(n), black_box(0xA5A5_5A5Au32)));
            }
        });
        println!("RUSTC_MB slice_xor_map_u32 {n} {t_x:.4}");
    }
}
"#;
    let stdout = compile_and_run_rustc_o3("mb", harness);
    let mut out = BTreeMap::new();
    for line in stdout.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 4 && p[0] == "RUSTC_MB" {
            let n: usize = p[2].parse().expect("parse n");
            let ns: f64 = p[3].parse().expect("parse ns");
            out.insert((p[1].to_owned(), n), ns);
        }
    }
    out
}
