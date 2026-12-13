#![forbid(unsafe_code)]

//! Wave `v0.4.24` All-FP Carrier (`f64`, `f32`, `bf16`, `f16`, fail-closed `f128`) Laws:
//! - Law 1: `f64` dot/L2/neg + `f32` dot/L2 + `bf16` (`&[u16]`) dot/L2 + `f16` (`&[u16]`) dot/L2
//!   compile end-to-end from Rust source via `rustc` MIR -> RVSDG -> AVX2+FMA/F16C ELF
//!   with `allow_fp_assoc == false` fail-closed counterfactual rejection.
//! - Law 2: Emitted machine-code ISA signatures (`vfmadd231pd` `w=1, opc=0xB8`,
//!   `vpmovzxwd` `0x33` + `vpslld 16`, `vcvtph2ps` `0x13`) + exhaustive `match_f16_load`
//!   negative counterfactuals (off-by-one subnormal/exponent perturbations rejected).
//! - Law 3: SplitMix64 random non-zero `a1 != a2` counterfactual `assert_ne!` and Higham
//!   parity vs exact `f64` reference on live `ET_EXEC` across
//!   `d in [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 129, 257]`.
//! - Law 4: `f128` fails closed in MIR parser and `rustc` MIR bridge.
//! - Law 5: Core-11 (`taskset -c 11`) live `ET_EXEC` benchmark proving `f64`, `bf16`, and
//!   `f16` AVX2+FMA/F16C kernels beat the scalar baseline.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::process::Command;
use std::time::Instant;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::isle::monoid_avx2::try_lower_twobuf_reduce_spec;
use zero::asm::isle::{LoweredFunction, packed_base_reg_map};
use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec, compile_x86_64_object};
use zero::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use zero::fe::mir_bridge::{compile_source_via_rustc_mir, parse_mir_module};
use zero::ir::{ArchProfile, Function, ProofTier};
use zero::monoid::{
    TwoBufPostEpilogue, TwoBufReduceOp, classify_twobuf_reduce_raw,
    classify_twobuf_reduce_with_fp_flag, validate_twobuf_reduce_spec,
};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const DENS: [usize; 15] = [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 64, 129, 257];

fn compile_mir_entry(tag: &str, src: &str, fn_name: &str) -> Function {
    let m = compile_source_via_rustc_mir(tag, src)
        .unwrap_or_else(|e| panic!("{tag}: compile_source_via_rustc_mir failed: {e}"));
    m.functions
        .iter()
        .find(|f| f.name == fn_name || f.name.ends_with(&format!("::{fn_name}")))
        .cloned()
        .unwrap_or_else(|| m.functions[m.entry].clone())
}

fn lower_fp_kernel(
    func: &Function,
    expected_op: TwoBufReduceOp,
    expected_epi: TwoBufPostEpilogue,
) -> (LoweredFunction, CompiledX86) {
    assert!(
        classify_twobuf_reduce_with_fp_flag(func, None, false).is_none(),
        "{}: must fail closed when allow_fp_assoc == false",
        func.name
    );
    assert!(
        classify_twobuf_reduce_raw(func).is_none(),
        "{}: classify_twobuf_reduce_raw must fail closed by default",
        func.name
    );
    let spec = classify_twobuf_reduce_with_fp_flag(func, None, true)
        .unwrap_or_else(|| panic!("{}: failed to classify with allow_fp_assoc=true", func.name));
    assert_eq!(spec.op, expected_op, "{}: op mismatch", func.name);
    assert_eq!(
        spec.epilogue, expected_epi,
        "{}: epilogue mismatch",
        func.name
    );
    assert_eq!(spec.proof_tier, ProofTier::FloatApproxSafety);
    assert!(spec.allow_fp_assoc);
    assert!(spec.is_directly_lowerable());
    assert!(validate_twobuf_reduce_spec(&spec));

    let map = packed_base_reg_map(func, PROF).expect("packed_base_reg_map");
    let low = try_lower_twobuf_reduce_spec(func, &map, PROF, &spec)
        .unwrap_or_else(|| panic!("{}: try_lower_twobuf_reduce_spec returned None", func.name));
    let obj = compile_x86_64_object(&low)
        .unwrap_or_else(|e| panic!("{}: compile_x86_64_object failed: {e:?}", func.name));
    (low, obj)
}

fn pack_f64s(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_f32s(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_u16s(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_f64_le(bytes: &[u8]) -> f64 {
    f64::from_le_bytes(bytes[..8].try_into().expect("8B f64 stdout"))
}

fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes(bytes[..4].try_into().expect("4B f32 stdout"))
}

fn run_elf(tag: &str, low: &LoweredFunction, buf_a: Vec<u8>, buf_b: Vec<u8>) -> Vec<u8> {
    let spec = ExecSpec {
        buf_inputs: vec![buf_a, buf_b],
        ..ExecSpec::default()
    };
    let exe = compile_x86_64_exec(low, &spec)
        .unwrap_or_else(|e| panic!("{tag}: compile_x86_64_exec failed: {e:?}"));
    run_live_elf_exec(tag, &exe.elf_bytes)
}

fn f32_to_bf16_u16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

fn bf16_u16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

fn f16_u16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let norm_exp = 113 - shift;
            sign | (norm_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_u16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if exp == 0xFF {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00
        };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7BFF;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - half_exp);
        return sign | (m as u16);
    }
    sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
}

#[derive(Default)]
struct IsaSig {
    has_vfmadd231pd: bool,
    has_vfmadd231ps: bool,
    has_vpmovzxwd: bool,
    has_vpslld_16: bool,
    has_vcvtph2ps: bool,
}

fn scan_isa_sig(obj: &CompiledX86) -> IsaSig {
    let start = obj.witness.layout.code_offset;
    let code = &obj.witness.bytes[start..start + obj.witness.layout.code_len];
    let mut sig = IsaSig::default();
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            if s.len() >= 5 && s[0] == 0xC4 && (s[1] & 0x1F) == 2 {
                let w = (s[2] & 0x80) != 0;
                let pp = s[2] & 0x03;
                let opc = s[3];
                if opc == 0xB8 && w && pp == 1 {
                    sig.has_vfmadd231pd = true;
                }
                if opc == 0xB8 && !w && pp == 1 {
                    sig.has_vfmadd231ps = true;
                }
                if opc == 0x33 && pp == 1 {
                    sig.has_vpmovzxwd = true;
                }
                if opc == 0x13 && !w && pp == 1 {
                    sig.has_vcvtph2ps = true;
                }
            }
            // VEX vpslld reg, rm, 16: C5/C4(map=1) pp=1 opc=0x72 modrm(/6) imm8=16
            if s.len() >= 5
                && s[0] == 0xC5
                && (s[1] & 0x03) == 1
                && s[2] == 0x72
                && ((s[3] >> 3) & 7) == 6
                && s[4] == 16
            {
                sig.has_vpslld_16 = true;
            }
            if s.len() >= 6
                && s[0] == 0xC4
                && (s[1] & 0x1F) == 1
                && (s[2] & 0x03) == 1
                && s[3] == 0x72
                && ((s[4] >> 3) & 7) == 6
                && s[5] == 16
            {
                sig.has_vpslld_16 = true;
            }
            off += len;
        }
    }
    sig
}

fn nonzero_f64_pair(seed: &mut u64) -> (f64, f64) {
    let r1 = ((splitmix64(seed) % 1999) as i64 - 999) as f64 * 0.0125;
    let d1 = if r1 == 0.0 { 0.375 } else { r1 };
    let delta = ((splitmix64(seed) % 17) as f64 + 1.0) * 0.0625;
    let d2 = if d1 > 0.0 { d1 + delta } else { d1 - delta };
    (d1, d2)
}

fn rand_f64_b(seed: &mut u64, d: usize) -> Vec<f64> {
    (0..d)
        .map(|_| {
            let v = ((splitmix64(seed) % 1999) as i64 - 999) as f64 * 0.0125;
            if v == 0.0 { 0.625 } else { v }
        })
        .collect()
}

fn rand_f64_pair_vecs(seed: &mut u64, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a1 = Vec::with_capacity(d);
    let mut a2 = Vec::with_capacity(d);
    for _ in 0..d {
        let (x1, x2) = nonzero_f64_pair(seed);
        a1.push(x1);
        a2.push(x2);
    }
    (a1, a2)
}

const F64_DOT_SRC: &str = r#"
pub fn f64_dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f64;
    let mut i = 0usize;
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}
"#;

const F64_DOT_NEG_SRC: &str = r#"
pub fn f64_dot_neg(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f64;
    let mut i = 0usize;
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    -acc
}
"#;

const F64_L2_SRC: &str = r#"
pub fn f64_l2(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f64;
    let mut i = 0usize;
    while i < n {
        let d = a[i] - b[i];
        acc += d * d;
        i += 1;
    }
    acc
}
"#;

const F32_DOT_SRC: &str = r#"
pub fn f32_dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}
"#;

const F32_L2_SRC: &str = r#"
pub fn f32_l2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        let d = a[i] - b[i];
        acc += d * d;
        i += 1;
    }
    acc
}
"#;

const BF16_DOT_SRC: &str = r#"
pub fn bf16_dot(a: &[u16], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        let xa = f32::from_bits((a[i] as u32) << 16);
        let xb = f32::from_bits((b[i] as u32) << 16);
        acc += xa * xb;
        i += 1;
    }
    acc
}
"#;

const BF16_L2_SRC: &str = r#"
pub fn bf16_l2(a: &[u16], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        let xa = f32::from_bits((a[i] as u32) << 16);
        let xb = f32::from_bits((b[i] as u32) << 16);
        let d = xa - xb;
        acc += d * d;
        i += 1;
    }
    acc
}
"#;

const F16_DOT_SRC: &str = r#"
#[inline(always)]
fn f16_decode(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = ((mant as u64).leading_zeros() as u32).wrapping_sub(53) & 15;
            let nm = (mant << shift) & 0x03FF;
            let ne = 113u32.wrapping_sub(shift);
            sign | (ne << 23) | (nm << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | (exp.wrapping_add(112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

pub fn f16_dot(a: &[u16], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        let xa = f16_decode(a[i]);
        let xb = f16_decode(b[i]);
        acc += xa * xb;
        i += 1;
    }
    acc
}
"#;

const F16_L2_SRC: &str = r#"
#[inline(always)]
fn f16_decode(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = ((mant as u64).leading_zeros() as u32).wrapping_sub(53) & 15;
            let nm = (mant << shift) & 0x03FF;
            let ne = 113u32.wrapping_sub(shift);
            sign | (ne << 23) | (nm << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | (exp.wrapping_add(112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

pub fn f16_l2(a: &[u16], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        let xa = f16_decode(a[i]);
        let xb = f16_decode(b[i]);
        let d = xa - xb;
        acc += d * d;
        i += 1;
    }
    acc
}
"#;

#[test]
fn law1_f64_f32_native_et_exec_parity_isa_and_counterfactuals() {
    let f64_dot_fn = compile_mir_entry("f64_dot", F64_DOT_SRC, "f64_dot");
    let f64_neg_fn = compile_mir_entry("f64_dot_neg", F64_DOT_NEG_SRC, "f64_dot_neg");
    let f64_l2_fn = compile_mir_entry("f64_l2", F64_L2_SRC, "f64_l2");
    let f32_dot_fn = compile_mir_entry("f32_dot", F32_DOT_SRC, "f32_dot");
    let f32_l2_fn = compile_mir_entry("f32_l2", F32_L2_SRC, "f32_l2");

    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ 0x0424_F640_0001u64;

    for (func, is_l2, is_neg, op, epi) in [
        (
            &f64_dot_fn,
            false,
            false,
            TwoBufReduceOp::F64FmaDot,
            TwoBufPostEpilogue::IdentityF64,
        ),
        (
            &f64_neg_fn,
            false,
            true,
            TwoBufReduceOp::F64FmaDot,
            TwoBufPostEpilogue::NegF64,
        ),
        (
            &f64_l2_fn,
            true,
            false,
            TwoBufReduceOp::F64L2Sq,
            TwoBufPostEpilogue::IdentityF64,
        ),
    ] {
        let (low, obj) = lower_fp_kernel(func, op, epi);
        let sig = scan_isa_sig(&obj);
        assert!(
            sig.has_vfmadd231pd,
            "{}: missing vfmadd231pd (w=1, opc=0xB8)",
            func.name
        );

        for &d in &DENS {
            let (a1, a2) = rand_f64_pair_vecs(&mut seed, d);
            let b = rand_f64_b(&mut seed, d);
            let out1 = read_f64_le(&run_elf(
                &format!("{}_a1_{d}", func.name),
                &low,
                pack_f64s(&a1),
                pack_f64s(&b),
            ));
            if d == 0 {
                let exp_bits = if is_neg {
                    0x8000_0000_0000_0000u64
                } else {
                    0u64
                };
                assert_eq!(out1.to_bits(), exp_bits, "{} d=0 signed-zero", func.name);
                continue;
            }
            let out2 = read_f64_le(&run_elf(
                &format!("{}_a2_{d}", func.name),
                &low,
                pack_f64s(&a2),
                pack_f64s(&b),
            ));
            assert_ne!(
                out1.to_bits(),
                out2.to_bits(),
                "{} d={d}: SplitMix64 counterfactual a1!=a2 collided",
                func.name
            );
            for (vals, got) in [(&a1, out1), (&a2, out2)] {
                let mut ref_sum = 0.0f64;
                let mut abs_sum = 0.0f64;
                for (&x, &y) in vals.iter().zip(&b) {
                    let term = if is_l2 { (x - y) * (x - y) } else { x * y };
                    ref_sum += term;
                    abs_sum += term.abs();
                }
                if is_neg {
                    ref_sum = -ref_sum;
                }
                let higham_bound = (d.max(4) as f64) * 8.0 * f64::EPSILON * abs_sum + 1e-13;
                let err = (got - ref_sum).abs();
                assert!(
                    err <= higham_bound,
                    "{} d={d}: got={got} ref={ref_sum} err={err} > higham={higham_bound}",
                    func.name
                );
            }
        }
    }

    for (func, is_l2, op) in [
        (&f32_dot_fn, false, TwoBufReduceOp::F32FmaDot),
        (&f32_l2_fn, true, TwoBufReduceOp::F32L2Sq),
    ] {
        let (low, obj) = lower_fp_kernel(func, op, TwoBufPostEpilogue::IdentityF32);
        let sig = scan_isa_sig(&obj);
        assert!(
            sig.has_vfmadd231ps,
            "{}: missing vfmadd231ps (w=0, opc=0xB8)",
            func.name
        );

        for &d in &DENS {
            let (a1_64, a2_64) = rand_f64_pair_vecs(&mut seed, d);
            let b_64 = rand_f64_b(&mut seed, d);
            let a1: Vec<f32> = a1_64.iter().map(|&v| v as f32).collect();
            let a2: Vec<f32> = a2_64.iter().map(|&v| v as f32).collect();
            let b: Vec<f32> = b_64.iter().map(|&v| v as f32).collect();
            let out1 = read_f32_le(&run_elf(
                &format!("{}_a1_{d}", func.name),
                &low,
                pack_f32s(&a1),
                pack_f32s(&b),
            ));
            if d == 0 {
                assert_eq!(out1.to_bits(), 0);
                continue;
            }
            let out2 = read_f32_le(&run_elf(
                &format!("{}_a2_{d}", func.name),
                &low,
                pack_f32s(&a2),
                pack_f32s(&b),
            ));
            assert_ne!(
                out1.to_bits(),
                out2.to_bits(),
                "{} d={d}: counterfactual collision",
                func.name
            );
            for (vals, got) in [(&a1, out1), (&a2, out2)] {
                let mut ref_sum = 0.0f64;
                let mut abs_sum = 0.0f64;
                for (&x, &y) in vals.iter().zip(&b) {
                    let xf = f64::from(x);
                    let yf = f64::from(y);
                    let term = if is_l2 {
                        (xf - yf) * (xf - yf)
                    } else {
                        xf * yf
                    };
                    ref_sum += term;
                    abs_sum += term.abs();
                }
                let higham_bound =
                    (d.max(4) as f64) * 8.0 * f64::from(f32::EPSILON) * abs_sum + 1e-6;
                let err = (f64::from(got) - ref_sum).abs();
                assert!(
                    err <= higham_bound,
                    "{} d={d}: got={got} ref={ref_sum} err={err} > higham={higham_bound}",
                    func.name
                );
            }
        }
    }
}

#[test]
fn law2_bf16_and_f16_exhaustive_decode_et_exec_parity_and_isa() {
    let bf16_dot_fn = compile_mir_entry("bf16_dot", BF16_DOT_SRC, "bf16_dot");
    let bf16_l2_fn = compile_mir_entry("bf16_l2", BF16_L2_SRC, "bf16_l2");
    let f16_dot_fn = compile_mir_entry("f16_dot", F16_DOT_SRC, "f16_dot");
    let f16_l2_fn = compile_mir_entry("f16_l2", F16_L2_SRC, "f16_l2");

    // Exhaustive 65,536-input counterfactual: mutating one bit in the f16 subnormal constant
    // (113 -> 112) must be rejected by match_f16_load even though normals/zero/inf still match!
    let bad_f16_src =
        F16_DOT_SRC.replace("113u32.wrapping_sub(shift)", "112u32.wrapping_sub(shift)");
    let bad_f16_fn = compile_mir_entry("bad_f16_dot", &bad_f16_src, "f16_dot");
    assert!(
        classify_twobuf_reduce_with_fp_flag(&bad_f16_fn, None, true).is_none(),
        "perturbed f16 subnormal exponent (112 vs 113) must fail exhaustive 65,536-input proof"
    );

    let mut seed = 0xD1B5_4A32_D192_ED03u64 ^ 0x0424_BF16_F16C;

    for (func, is_l2, is_f16, op) in [
        (&bf16_dot_fn, false, false, TwoBufReduceOp::Bf16FmaDot),
        (&bf16_l2_fn, true, false, TwoBufReduceOp::Bf16L2Sq),
        (&f16_dot_fn, false, true, TwoBufReduceOp::F16FmaDot),
        (&f16_l2_fn, true, true, TwoBufReduceOp::F16L2Sq),
    ] {
        let (low, obj) = lower_fp_kernel(func, op, TwoBufPostEpilogue::IdentityF32);
        let sig = scan_isa_sig(&obj);
        assert!(
            sig.has_vfmadd231ps,
            "{}: missing vfmadd231ps (opc=0xB8)",
            func.name
        );
        if is_f16 {
            assert!(
                sig.has_vcvtph2ps,
                "{}: missing F16C vcvtph2ps (0x13)",
                func.name
            );
        } else {
            assert!(
                sig.has_vpmovzxwd,
                "{}: missing bf16 vpmovzxwd (0x33)",
                func.name
            );
            assert!(sig.has_vpslld_16, "{}: missing bf16 vpslld 16", func.name);
        }

        for &d in &DENS {
            let (a1_64, a2_64) = rand_f64_pair_vecs(&mut seed, d);
            let b_64 = rand_f64_b(&mut seed, d);
            let (a1_u16, a2_u16, b_u16): (Vec<u16>, Vec<u16>, Vec<u16>) = if is_f16 {
                (
                    a1_64.iter().map(|&v| f32_to_f16_u16(v as f32)).collect(),
                    a2_64.iter().map(|&v| f32_to_f16_u16(v as f32)).collect(),
                    b_64.iter().map(|&v| f32_to_f16_u16(v as f32)).collect(),
                )
            } else {
                (
                    a1_64.iter().map(|&v| f32_to_bf16_u16(v as f32)).collect(),
                    a2_64.iter().map(|&v| f32_to_bf16_u16(v as f32)).collect(),
                    b_64.iter().map(|&v| f32_to_bf16_u16(v as f32)).collect(),
                )
            };

            let out1 = read_f32_le(&run_elf(
                &format!("{}_a1_{d}", func.name),
                &low,
                pack_u16s(&a1_u16),
                pack_u16s(&b_u16),
            ));
            if d == 0 {
                assert_eq!(out1.to_bits(), 0);
                continue;
            }
            let out2 = read_f32_le(&run_elf(
                &format!("{}_a2_{d}", func.name),
                &low,
                pack_u16s(&a2_u16),
                pack_u16s(&b_u16),
            ));
            assert_ne!(
                out1.to_bits(),
                out2.to_bits(),
                "{} d={d}: SplitMix64 counterfactual a1!=a2 collided",
                func.name
            );
            for (vals, got) in [(&a1_u16, out1), (&a2_u16, out2)] {
                let mut ref_sum = 0.0f64;
                let mut abs_sum = 0.0f64;
                for (&hx, &hy) in vals.iter().zip(&b_u16) {
                    let xf = f64::from(if is_f16 {
                        f16_u16_to_f32(hx)
                    } else {
                        bf16_u16_to_f32(hx)
                    });
                    let yf = f64::from(if is_f16 {
                        f16_u16_to_f32(hy)
                    } else {
                        bf16_u16_to_f32(hy)
                    });
                    let term = if is_l2 {
                        (xf - yf) * (xf - yf)
                    } else {
                        xf * yf
                    };
                    ref_sum += term;
                    abs_sum += term.abs();
                }
                let higham_bound =
                    (d.max(4) as f64) * 8.0 * f64::from(f32::EPSILON) * abs_sum + 1e-6;
                let err = (f64::from(got) - ref_sum).abs();
                assert!(
                    err <= higham_bound,
                    "{} d={d}: got={got} ref={ref_sum} err={err} > higham={higham_bound}",
                    func.name
                );
            }
        }
    }
}

#[test]
fn law3_f128_fails_closed() {
    let f128_src = "pub fn bad_f128_fn(a: f128, b: f128) -> f128 { a + b }";
    assert!(
        compile_source_via_rustc_mir("bad_f128_src", f128_src).is_err(),
        "f128 Rust source must fail closed"
    );
    let f128_mir = r#"
fn bad_f128(_1: f128, _2: f128) -> f128 {
    let mut _0: f128;
    bb0: {
        _0 = Add(copy _1, copy _2);
        return;
    }
}
"#;
    assert!(
        parse_mir_module(f128_mir).is_err(),
        "f128 MIR must fail closed"
    );
}

fn compile_rustc_scalar_bench_bin(
    tag: &str,
    body_fn: &str,
    bufs: (&[u16], &[u16]),
    iters: u64,
) -> Vec<u8> {
    let dir = std::env::temp_dir();
    let rs = dir.join(format!("zero_sca_{tag}_{}.rs", std::process::id()));
    let bin = dir.join(format!("zero_sca_{tag}_{}", std::process::id()));
    let a_lit: String = bufs.0.iter().map(|v| format!("{v}u16,")).collect();
    let b_lit: String = bufs.1.iter().map(|v| format!("{v}u16,")).collect();
    let src = format!(
        r#"
use std::hint::black_box;
use std::io::Write;
static A: [u16; {len}] = [{a_lit}];
static B: [u16; {len}] = [{b_lit}];
{body_fn}
fn main() {{
    let mut out = 0.0f32;
    for _ in 0..{iters}u64 {{
        out = black_box(kernel(black_box(&A), black_box(&B)));
    }}
    let _ = std::io::stdout().write_all(&out.to_bits().to_le_bytes());
}}
"#,
        len = bufs.0.len(),
    );
    fs::write(&rs, src).expect("write scalar bench .rs");
    let status = Command::new("rustc")
        .args(["-O", "-C", "target-cpu=x86-64", "-o"])
        .arg(&bin)
        .arg(&rs)
        .status()
        .expect("invoke rustc scalar bench");
    let _ = fs::remove_file(&rs);
    assert!(status.success(), "{tag}: rustc scalar bench compile failed");
    let bytes = fs::read(&bin).expect("read scalar bench bin");
    let _ = fs::remove_file(&bin);
    bytes
}

fn run_bin_bytes(tag: &str, bin_bytes: &[u8]) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!("zero_sca_run_{tag}_{}", std::process::id()));
    fs::write(&path, bin_bytes).expect("write scalar bin");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod +x");
    }
    let out = Command::new(&path).output().expect("run scalar bin");
    let _ = fs::remove_file(&path);
    assert!(out.status.success(), "{tag}: scalar bench failed");
    out.stdout
}

#[test]
fn law4_core11_benchmark_f64_bf16_f16_beat_scalar() {
    let d = 2048usize;
    let iters = 15_000u64;
    let mut seed = 0xA24B_ED49_6CD3_1029u64;
    let (a64, _) = rand_f64_pair_vecs(&mut seed, d);
    let b64 = rand_f64_b(&mut seed, d);
    let a_bf16: Vec<u16> = a64.iter().map(|&v| f32_to_bf16_u16(v as f32)).collect();
    let b_bf16: Vec<u16> = b64.iter().map(|&v| f32_to_bf16_u16(v as f32)).collect();
    let a_f16: Vec<u16> = a64.iter().map(|&v| f32_to_f16_u16(v as f32)).collect();
    let b_f16: Vec<u16> = b64.iter().map(|&v| f32_to_f16_u16(v as f32)).collect();

    // 1. f64 AVX2+FMA vs zero scalar backend.
    {
        let tag = "bench_f64_dot";
        let func = compile_mir_entry(tag, F64_DOT_SRC, "f64_dot");
        let (avx_low, _) = lower_fp_kernel(
            &func,
            TwoBufReduceOp::F64FmaDot,
            TwoBufPostEpilogue::IdentityF64,
        );
        let spec = ExecSpec {
            buf_inputs: vec![pack_f64s(&a64), pack_f64s(&b64)],
            bench_iters: iters,
            ..ExecSpec::default()
        };
        let avx_exe = compile_x86_64_exec(&avx_low, &spec).expect("avx f64 exec");
        let scalar_bundle = compile_and_verify_function(&func, PROF, &CompileTarget::X86Exec(spec))
            .unwrap_or_else(|e| panic!("{tag}: scalar compile_and_verify_function failed: {e}"));
        let CertifiedArtifact::X86Exec(scalar_exe) = scalar_bundle.artifact else {
            panic!("{tag}: expected X86Exec artifact");
        };
        let avx_v = read_f64_le(&run_live_elf_exec("f64_warm_avx", &avx_exe.elf_bytes));
        let sca_v = read_f64_le(&run_live_elf_exec("f64_warm_sca", &scalar_exe.elf_bytes));
        assert!(
            (avx_v - sca_v).abs() <= 1e-10 * sca_v.abs().max(1.0),
            "{tag}: avx={avx_v} vs scalar={sca_v}"
        );

        let t0 = Instant::now();
        let _ = run_live_elf_exec("f64_a1", &avx_exe.elf_bytes);
        let t_a1 = t0.elapsed();
        let t1 = Instant::now();
        let _ = run_live_elf_exec("f64_s1", &scalar_exe.elf_bytes);
        let t_s1 = t1.elapsed();
        let t2 = Instant::now();
        let _ = run_live_elf_exec("f64_s2", &scalar_exe.elf_bytes);
        let t_s2 = t2.elapsed();
        let t3 = Instant::now();
        let _ = run_live_elf_exec("f64_a2", &avx_exe.elf_bytes);
        let t_a2 = t3.elapsed();

        let avx_ms = (t_a1 + t_a2).as_secs_f64() * 500.0;
        let sca_ms = (t_s1 + t_s2).as_secs_f64() * 500.0;
        let speedup = sca_ms / avx_ms;
        eprintln!(
            "[CORE11-BENCH] {tag}: d={d} iters={iters} scalar_ms={sca_ms:.3} avx_ms={avx_ms:.3} speedup={speedup:.2}x"
        );
        assert!(
            speedup > 1.2,
            "{tag}: expected speedup > 1.2x, got {speedup:.2}x"
        );
    }

    // 2. bf16 & f16 AVX2+FMA/F16C vs rustc -O -C target-cpu=x86-64 scalar baseline.
    let bf16_sca_body = r#"
#[inline(never)]
pub fn kernel(a: &[u16], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        let xa = f32::from_bits((a[i] as u32) << 16);
        let xb = f32::from_bits((b[i] as u32) << 16);
        acc += xa * xb;
        i += 1;
    }
    acc
}
"#;
    let f16_sca_body = r#"
#[inline(always)]
fn f16_decode(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = ((mant as u64).leading_zeros() as u32).wrapping_sub(53) & 15;
            let nm = (mant << shift) & 0x03FF;
            let ne = 113u32.wrapping_sub(shift);
            sign | (ne << 23) | (nm << 13)
        }
    } else if exp == 31 {
        if mant == 0 { sign | 0x7F80_0000 } else { sign | 0x7FC0_0000 | (mant << 13) }
    } else {
        sign | (exp.wrapping_add(112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}
#[inline(never)]
pub fn kernel(a: &[u16], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < n {
        acc += f16_decode(a[i]) * f16_decode(b[i]);
        i += 1;
    }
    acc
}
"#;

    for (tag, src, fn_name, op, ua, ub, sca_body) in [
        (
            "bench_bf16_dot",
            BF16_DOT_SRC,
            "bf16_dot",
            TwoBufReduceOp::Bf16FmaDot,
            a_bf16.as_slice(),
            b_bf16.as_slice(),
            bf16_sca_body,
        ),
        (
            "bench_f16_dot",
            F16_DOT_SRC,
            "f16_dot",
            TwoBufReduceOp::F16FmaDot,
            a_f16.as_slice(),
            b_f16.as_slice(),
            f16_sca_body,
        ),
    ] {
        let func = compile_mir_entry(tag, src, fn_name);
        let (avx_low, _) = lower_fp_kernel(&func, op, TwoBufPostEpilogue::IdentityF32);
        let spec = ExecSpec {
            buf_inputs: vec![pack_u16s(ua), pack_u16s(ub)],
            bench_iters: iters,
            ..ExecSpec::default()
        };
        let avx_exe = compile_x86_64_exec(&avx_low, &spec).expect("avx exec");
        let sca_bin = compile_rustc_scalar_bench_bin(tag, sca_body, (ua, ub), iters);

        let avx_v = read_f32_le(&run_live_elf_exec(
            &format!("{tag}_warm_avx"),
            &avx_exe.elf_bytes,
        ));
        let sca_v = read_f32_le(&run_bin_bytes(&format!("{tag}_warm_sca"), &sca_bin));
        assert!(
            (avx_v - sca_v).abs() <= 1e-4 * sca_v.abs().max(1.0),
            "{tag}: avx={avx_v} vs scalar={sca_v}"
        );

        let t0 = Instant::now();
        let _ = run_live_elf_exec(&format!("{tag}_a1"), &avx_exe.elf_bytes);
        let t_a1 = t0.elapsed();
        let t1 = Instant::now();
        let _ = run_bin_bytes(&format!("{tag}_s1"), &sca_bin);
        let t_s1 = t1.elapsed();
        let t2 = Instant::now();
        let _ = run_bin_bytes(&format!("{tag}_s2"), &sca_bin);
        let t_s2 = t2.elapsed();
        let t3 = Instant::now();
        let _ = run_live_elf_exec(&format!("{tag}_a2"), &avx_exe.elf_bytes);
        let t_a2 = t3.elapsed();

        let avx_ms = (t_a1 + t_a2).as_secs_f64() * 500.0;
        let sca_ms = (t_s1 + t_s2).as_secs_f64() * 500.0;
        let speedup = sca_ms / avx_ms;
        eprintln!(
            "[CORE11-BENCH] {tag}: d={d} iters={iters} scalar_ms={sca_ms:.3} avx_ms={avx_ms:.3} speedup={speedup:.2}x"
        );
        assert!(
            speedup > 1.2,
            "{tag}: expected AVX2+FMA/F16C speedup > 1.2x, got {speedup:.2}x (scalar={sca_ms:.3}ms avx={avx_ms:.3}ms)"
        );
    }
}
