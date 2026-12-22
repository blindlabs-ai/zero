#![forbid(unsafe_code)]

//! Ben L. Titzer General SplitMix64 Differential Fuzzer (`v0.4.14` Lane A2).
//!
//! Deterministically generates `>= 40` randomized multi-feature Rust kernels per
//! batch covering integer/shift/bitwise/wrapping/div-by-const, `f32`/`f64` pure
//! math + `min`/`max`/abs/select, bounded `Theta` loops, nested `Gamma` +
//! `Op::Project` tuple returns, pure DAG helper calls (`scc_inline`), slice
//! read/write loops, struct/AoS field loops, and `4..=8` ABI params (including
//! stack-passed `> 6` GPR args), and runs a 3-way differential oracle:
//!   1. Reference `rustc -O3` execution on 32 SplitMix64 + boundary vectors.
//!   2. `zero` fail-closed `witness_bisim` + `verify_x86_bundle_bytes` + `ET_EXEC`
//!      AND end-to-end zero-`build.rs` `zero cargo run --release --offline`.
//!   3. Counterfactual `.text` 1-byte mutation kill + input-sensitivity check.

use std::collections::BTreeSet;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::{CompiledX86, ExecSpec, compile_x86_64_exec};
use zero::cli::{
    CertifiedArtifact, CertifiedFunctionBundle, CompileTarget, compile_and_verify_function,
    run_elf_exec_atomic, verify_x86_bundle_bytes,
};
use zero::fe::compile_source_via_rustc_mir_permissive;
use zero::ir::{ArchProfile, Function, RvsdgModule};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra::{allocate_registers, apply_pre_ra_collapse};
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;
use zero::tv::bisim::ops::patch_elf64_rel_text_byte;
use zero::tv::witness_bisim::{emit_untrusted_witness, verify_with_witness};
use zero::tv::{TvError, TvVerdict};

const BATCH_SEED: u64 = 0x517C_C1B7_2722_0A95;
const KERNELS_PER_FAMILY: usize = 6;
const NUM_FAMILIES: usize = 8;
const INPUT_VECTORS: usize = 32;
const Z3_TIMEOUT_MS: u64 = 10_000;
const REPRO_DIR: &str = "/tmp/zero_fuzz_repros";

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            env::temp_dir().join(format!("zero_v0414_fuzz_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    fn gen_f32_finite(&mut self) -> f32 {
        let mant = ((self.next_u32() % 2000) as f32) - 1000.0f32;
        let frac = ((self.next_u32() & 0xFF) as f32) / 256.0f32;
        mant + frac
    }

    fn gen_f64_finite(&mut self) -> f64 {
        let mant = ((self.next_u32() % 2000) as f64) - 1000.0f64;
        let frac = ((self.next_u32() & 0xFF) as f64) / 256.0f64;
        mant + frac
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum KernelFamily {
    IntShiftBitOps,
    FloatPureSelect,
    BoundedLoopTheta,
    NestedGammaTuple,
    SccDagHelpers,
    SliceReadWriteLoop,
    StructAosLoop,
    WideAbiStackParams,
}

impl KernelFamily {
    const ALL: [Self; NUM_FAMILIES] = [
        Self::IntShiftBitOps,
        Self::FloatPureSelect,
        Self::BoundedLoopTheta,
        Self::NestedGammaTuple,
        Self::SccDagHelpers,
        Self::SliceReadWriteLoop,
        Self::StructAosLoop,
        Self::WideAbiStackParams,
    ];

    fn tag(self) -> &'static str {
        match self {
            Self::IntShiftBitOps => "int_shift",
            Self::FloatPureSelect => "float_sel",
            Self::BoundedLoopTheta => "loop_theta",
            Self::NestedGammaTuple => "gamma_tup",
            Self::SccDagHelpers => "scc_dag",
            Self::SliceReadWriteLoop => "slice_rw",
            Self::StructAosLoop => "struct_aos",
            Self::WideAbiStackParams => "wide_abi",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamTy {
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    SliceU32,
    MutSliceU32,
    SliceF32,
    MutSliceF32,
    StructPairU32,
    StructVec2F32,
}

impl ParamTy {
    fn is_slice(self) -> bool {
        matches!(
            self,
            Self::SliceU32 | Self::MutSliceU32 | Self::SliceF32 | Self::MutSliceF32
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetTy {
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    TupleU32,
    TupleU64,
    TupleF32,
}

#[derive(Clone, Debug)]
struct KernelSpec {
    idx: usize,
    family: KernelFamily,
    fn_name: String,
    helpers_src: String,
    fn_src: String,
    params: Vec<(String, ParamTy)>,
    ret_ty: RetTy,
}

#[derive(Clone, Debug)]
enum ArgVal {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    SliceU32(Vec<u32>),
    SliceF32(Vec<f32>),
    PairU32(u32, u32),
    Vec2F32(f32, f32),
}

const SHARED_STRUCTS_SRC: &str = r#"#[repr(C)]
#[derive(Clone, Copy)]
pub struct PairU32 {
    pub a: u32,
    pub b: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vec2F32 {
    pub x: f32,
    pub y: f32,
}
"#;

fn gen_int_shift_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_int_shift_{idx}");
    let sh1 = (rng.gen_range(29) + 1) as u32;
    let sh2 = (rng.gen_range(29) + 1) as u32;
    let div_consts = [3u32, 5, 7, 11, 13, 65521];
    let dc = div_consts[rng.gen_range(div_consts.len())];
    let k1 = rng.next_u32() | 1;
    let k2 = (rng.next_u32() & 0xFFFF) | 3;

    match sub % 3 {
        0 => {
            let params = vec![
                ("a".to_owned(), ParamTy::U32),
                ("b".to_owned(), ParamTy::U32),
                ("s".to_owned(), ParamTy::U32),
                ("c".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(a: u32, b: u32, s: u32, c: u32) -> u32 {{
    let sh = s & 31u32;
    let mask = 0u32.wrapping_sub(c & 1u32) & 0x{k1:08X}u32;
    let v1 = ((a << sh) ^ (b >> (31u32 - sh))).wrapping_add(a.checked_add({k2}u32).unwrap_or(b ^ 0x{k1:08X}u32));
    let v2 = v1.wrapping_mul(0x{k2:08X}u32).wrapping_sub(c.wrapping_neg());
    let q = (v2 >> {sh1}u32) / {dc}u32;
    (v2 ^ mask ^ (q << {sh2}u32)).overflowing_add(a ^ b).0
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::IntShiftBitOps,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
        1 => {
            let params = vec![
                ("a".to_owned(), ParamTy::I32),
                ("b".to_owned(), ParamTy::I32),
                ("s".to_owned(), ParamTy::U32),
                ("d".to_owned(), ParamTy::I32),
            ];
            let dc_i = [3i32, 5, 7, 11][rng.gen_range(4)];
            let fn_src = format!(
                r#"pub fn {fn_name}(a: i32, b: i32, s: u32, d: i32) -> i32 {{
    let sh = s & 31u32;
    let sar_c = a >> {sh1}u32;
    let sar_v = b >> sh;
    let shl_v = d.wrapping_shl(sh);
    let mix = sar_c.wrapping_add(sar_v).wrapping_sub(shl_v.wrapping_neg());
    let q = mix / {dc_i}i32;
    let r = mix % {dc_i}i32;
    q.wrapping_mul({dc_i}i32).wrapping_add(r) ^ (a.wrapping_add(b))
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::IntShiftBitOps,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::I32,
            }
        }
        _ => {
            let params = vec![
                ("a".to_owned(), ParamTy::U64),
                ("b".to_owned(), ParamTy::I64),
                ("s".to_owned(), ParamTy::U64),
                ("c".to_owned(), ParamTy::U64),
            ];
            let sh64 = (rng.gen_range(59) + 1) as u32;
            let dc64 = [3u64, 7, 13, 257][rng.gen_range(4)];
            let k64 = rng.next_u64() | 1;
            let fn_src = format!(
                r#"pub fn {fn_name}(a: u64, b: i64, s: u64, c: u64) -> u64 {{
    let sh = (s & 63u64) as u32;
    let sar = (b >> (sh & 31u32)) as u64;
    let rot = (a << sh) | (a >> (63u32 - sh));
    let t = rot.wrapping_add(sar).wrapping_mul(0x{k64:016X}u64);
    let q = (c ^ (t >> {sh64}u32)) / {dc64}u64;
    t ^ q ^ (0u64.wrapping_sub(c & 1u64) & a)
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::IntShiftBitOps,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U64,
            }
        }
    }
}

fn gen_float_select_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_float_sel_{idx}");
    let c1 = ((rng.gen_range(90) + 10) as f32) * 0.25f32;
    let c2 = ((rng.gen_range(50) + 5) as f32) * 0.5f32;
    if sub < 4 {
        let params = vec![
            ("a".to_owned(), ParamTy::F32),
            ("b".to_owned(), ParamTy::F32),
            ("c".to_owned(), ParamTy::F32),
            ("flag".to_owned(), ParamTy::U32),
        ];
        let fn_src = match sub % 4 {
            0 => format!(
                r#"pub fn {fn_name}(a: f32, b: f32, c: f32, flag: u32) -> f32 {{
    let ab = a.abs().min(1000.0f32);
    let bb = b.abs().min(1000.0f32) + 1.0f32;
    let d = (a - b) / bb;
    let m = (ab + {c1:.2}f32).max(c);
    if (flag & 1u32) != 0u32 {{
        m + d
    }} else {{
        -m + c * {c2:.2}f32
    }}
}}"#
            ),
            1 => format!(
                r#"pub fn {fn_name}(a: f32, b: f32, c: f32, flag: u32) -> f32 {{
    let s = a + b;
    let p = a.mul_add(b, c);
    let lo = s.min(p);
    let hi = s.max(p);
    if a < b {{
        if (flag & 2u32) != 0u32 {{ hi - {c2:.2}f32 }} else {{ lo + {c1:.2}f32 }}
    }} else {{
        (hi - lo).abs()
    }}
}}"#
            ),
            2 => format!(
                r#"pub fn {fn_name}(a: f32, b: f32, c: f32, flag: u32) -> f32 {{
    let neg_a = -a;
    let abs_b = b.abs();
    let sel = if (flag & 1u32) != 0u32 {{ neg_a + abs_b }} else {{ a - c }};
    sel * {c1:.2}f32 + c.min(abs_b)
}}"#
            ),
            _ => format!(
                r#"pub fn {fn_name}(a: f32, b: f32, c: f32, flag: u32) -> f32 {{
    let x = a + 0.0f32;
    let y = b.abs() + {c1:.2}f32;
    let z = if flag != 0u32 {{ x.max(c) }} else {{ x.min(c) }};
    (z * y) - (a * {c2:.2}f32)
}}"#
            ),
        };
        KernelSpec {
            idx,
            family: KernelFamily::FloatPureSelect,
            fn_name,
            helpers_src: String::new(),
            fn_src,
            params,
            ret_ty: RetTy::F32,
        }
    } else {
        let params = vec![
            ("a".to_owned(), ParamTy::F64),
            ("b".to_owned(), ParamTy::F64),
            ("c".to_owned(), ParamTy::F64),
            ("flag".to_owned(), ParamTy::U32),
        ];
        let c1_64 = f64::from(c1);
        let c2_64 = f64::from(c2);
        let fn_src = format!(
            r#"pub fn {fn_name}(a: f64, b: f64, c: f64, flag: u32) -> f64 {{
    let p = (a * {c1_64:.2}f64) + b;
    let q = (a - c).abs();
    let r = if (flag & 1u32) != 0u32 {{ p.max(q) }} else {{ p.min(q) }};
    r - (b * {c2_64:.2}f64)
}}"#
        );
        KernelSpec {
            idx,
            family: KernelFamily::FloatPureSelect,
            fn_name,
            helpers_src: String::new(),
            fn_src,
            params,
            ret_ty: RetTy::F64,
        }
    }
}

fn gen_bounded_loop_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_loop_theta_{idx}");
    let k1 = (rng.next_u32() & 0xFFFF) | 1;
    let k2 = (rng.next_u32() & 0xFFFF) | 3;
    let sh = (rng.gen_range(15) + 1) as u32;
    match sub % 3 {
        0 => {
            let params = vec![
                ("seed".to_owned(), ParamTy::U32),
                ("step".to_owned(), ParamTy::U32),
                ("n".to_owned(), ParamTy::U32),
                ("mask".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(seed: u32, step: u32, n: u32, mask: u32) -> u32 {{
    let lim = n & 63u32;
    let mut acc = seed ^ 0x{k1:08X}u32;
    let mut aux = step.wrapping_add(1u32);
    let mut i = 0u32;
    while i < lim {{
        if ((acc ^ i) & 1u32) != 0u32 {{
            acc = acc.wrapping_mul(0x{k2:08X}u32).wrapping_add(aux ^ mask);
        }} else {{
            acc = (acc << {sh}u32) ^ (acc >> (32u32 - {sh}u32)) ^ i;
        }}
        aux = aux.wrapping_add(step ^ i);
        i += 1u32;
    }}
    acc ^ aux
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::BoundedLoopTheta,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
        1 => {
            let params = vec![
                ("init".to_owned(), ParamTy::I64),
                ("delta".to_owned(), ParamTy::I64),
                ("n".to_owned(), ParamTy::U32),
                ("gate".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(init: i64, delta: i64, n: u32, gate: u32) -> i64 {{
    let lim = (n & 63u32) as usize;
    let mut sum = init;
    let mut prod = 1i64;
    for i in 0usize..lim {{
        let iv = i as i64;
        if (gate & 1u32) != 0u32 {{
            sum = sum.wrapping_add(delta.wrapping_mul(iv.wrapping_add(1i64)));
        }} else {{
            sum = sum.wrapping_sub(delta ^ iv);
        }}
        prod = prod.wrapping_add((sum >> 3) ^ {k1}i64);
    }}
    sum.wrapping_add(prod)
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::BoundedLoopTheta,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::I64,
            }
        }
        _ => {
            let params = vec![
                ("x".to_owned(), ParamTy::U64),
                ("y".to_owned(), ParamTy::U64),
                ("n".to_owned(), ParamTy::U32),
                ("ctrl".to_owned(), ParamTy::U64),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(x: u64, y: u64, n: u32, ctrl: u64) -> u64 {{
    let lim = n & 63u32;
    let mut a = x;
    let mut b = y;
    let mut c = ctrl;
    let mut i = 0u32;
    while i < lim {{
        let t = a.wrapping_add(b ^ (i as u64));
        a = b ^ (t >> {sh}u32);
        b = c.wrapping_mul({k2}u64).wrapping_add(t);
        c = c ^ (a << 3u32);
        i += 1u32;
    }}
    a ^ b ^ c
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::BoundedLoopTheta,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U64,
            }
        }
    }
}

fn gen_nested_gamma_tuple_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_gamma_tup_{idx}");
    let k1 = rng.next_u32() | 1;
    let k2 = (rng.next_u32() & 0xFFFF) | 5;
    match sub % 3 {
        0 => {
            let params = vec![
                ("a".to_owned(), ParamTy::U32),
                ("b".to_owned(), ParamTy::U32),
                ("c".to_owned(), ParamTy::U32),
                ("sel".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(a: u32, b: u32, c: u32, sel: u32) -> (u32, u32) {{
    if (sel & 1u32) != 0u32 {{
        if a < b {{
            (a.wrapping_add(b), c ^ 0x{k1:08X}u32)
        }} else {{
            (a.wrapping_sub(b), c.wrapping_mul({k2}u32))
        }}
    }} else {{
        if (sel & 2u32) != 0u32 {{
            (b ^ c, a.wrapping_add({k2}u32))
        }} else {{
            (a ^ b ^ c, (b >> 3u32).wrapping_add(1u32))
        }}
    }}
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::NestedGammaTuple,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::TupleU32,
            }
        }
        1 => {
            let params = vec![
                ("a".to_owned(), ParamTy::U64),
                ("b".to_owned(), ParamTy::U64),
                ("c".to_owned(), ParamTy::U64),
                ("sel".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(a: u64, b: u64, c: u64, sel: u32) -> (u64, u64) {{
    let (p, q) = if (sel & 1u32) != 0u32 {{
        if (sel & 4u32) != 0u32 {{
            (a.wrapping_add(c), b ^ {k1}u64)
        }} else {{
            (a ^ b, c.wrapping_mul({k2}u64))
        }}
    }} else if b > c {{
        (b.wrapping_sub(c), a.wrapping_add({k2}u64))
    }} else {{
        (c.wrapping_sub(b), a ^ b ^ c)
    }};
    (p.wrapping_add(q), p ^ (q >> 5u32))
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::NestedGammaTuple,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::TupleU64,
            }
        }
        _ => {
            let params = vec![
                ("a".to_owned(), ParamTy::F32),
                ("b".to_owned(), ParamTy::F32),
                ("c".to_owned(), ParamTy::F32),
                ("sel".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(a: f32, b: f32, c: f32, sel: u32) -> (f32, f32) {{
    if (sel & 1u32) != 0u32 {{
        if a < b {{
            (a + b, c.abs())
        }} else {{
            (a - b, c * 2.0f32)
        }}
    }} else {{
        if b < c {{
            (b + c, -a)
        }} else {{
            (a * 0.5f32 + c, b - a)
        }}
    }}
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::NestedGammaTuple,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::TupleF32,
            }
        }
    }
}

fn gen_scc_dag_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_scc_dag_{idx}");
    let h_a = format!("fuzz_helper_a_{idx}");
    let h_b = format!("fuzz_helper_b_{idx}");
    let k1 = (rng.next_u32() & 0xFFFF) | 1;
    let k2 = (rng.next_u32() & 0xFFFF) | 7;
    if sub % 2 == 0 {
        let helpers_src = format!(
            r#"fn {h_a}(x: u32, y: u32) -> u32 {{
    let t = (x ^ 0x{k1:08X}u32).wrapping_add(y.wrapping_mul(3u32));
    (t << 7u32) | (t >> 25u32)
}}

fn {h_b}(x: u32, y: u32, z: u32) -> u32 {{
    let u = {h_a}(x, y);
    let v = {h_a}(y ^ z, x);
    (u ^ v).wrapping_add(0x{k2:08X}u32)
}}"#
        );
        let params = vec![
            ("a".to_owned(), ParamTy::U32),
            ("b".to_owned(), ParamTy::U32),
            ("c".to_owned(), ParamTy::U32),
            ("n".to_owned(), ParamTy::U32),
        ];
        let fn_src = format!(
            r#"pub fn {fn_name}(a: u32, b: u32, c: u32, n: u32) -> u32 {{
    let mut acc = {h_b}(a, b, c);
    let lim = n & 15u32;
    let mut i = 0u32;
    while i < lim {{
        acc = {h_b}(acc, a ^ i, b.wrapping_add(i));
        i += 1u32;
    }}
    acc
}}"#
        );
        KernelSpec {
            idx,
            family: KernelFamily::SccDagHelpers,
            fn_name,
            helpers_src,
            fn_src,
            params,
            ret_ty: RetTy::U32,
        }
    } else {
        let helpers_src = format!(
            r#"fn {h_a}(x: f32, y: f32) -> f32 {{
    let s = x + y;
    s.abs() + 1.0f32
}}

fn {h_b}(x: f32, y: f32, z: f32) -> f32 {{
    let u = {h_a}(x, y);
    let v = {h_a}(y, z);
    u.min(v) + (x * 0.25f32)
}}"#
        );
        let params = vec![
            ("a".to_owned(), ParamTy::F32),
            ("b".to_owned(), ParamTy::F32),
            ("c".to_owned(), ParamTy::F32),
            ("flag".to_owned(), ParamTy::U32),
        ];
        let fn_src = format!(
            r#"pub fn {fn_name}(a: f32, b: f32, c: f32, flag: u32) -> f32 {{
    let x = {h_b}(a, b, c);
    let y = {h_b}(c, a, b);
    if (flag & 1u32) != 0u32 {{ x + y }} else {{ x - y }}
}}"#
        );
        KernelSpec {
            idx,
            family: KernelFamily::SccDagHelpers,
            fn_name,
            helpers_src,
            fn_src,
            params,
            ret_ty: RetTy::F32,
        }
    }
}

fn gen_slice_rw_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_slice_rw_{idx}");
    let k1 = (rng.next_u32() & 0xFFFF) | 1;
    let k2 = (rng.next_u32() & 0xFFFF) | 5;
    match sub % 3 {
        0 => {
            let params = vec![
                ("src".to_owned(), ParamTy::SliceU32),
                ("dst".to_owned(), ParamTy::MutSliceU32),
                ("n".to_owned(), ParamTy::U32),
                ("bias".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(src: &[u32], dst: &mut [u32], n: u32, bias: u32) -> u32 {{
    let mut acc = bias ^ 0x{k1:08X}u32;
    let lim = n as usize;
    let mut i = 0usize;
    while i < lim && i < src.len() && i < dst.len() {{
        let v = src[i];
        let out = (v ^ acc).wrapping_add(bias.wrapping_mul({k2}u32));
        dst[i] = out;
        acc = acc.wrapping_add(out ^ (i as u32));
        i += 1usize;
    }}
    acc
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::SliceReadWriteLoop,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
        1 => {
            let params = vec![
                ("src".to_owned(), ParamTy::SliceU32),
                ("dst".to_owned(), ParamTy::MutSliceU32),
                ("k".to_owned(), ParamTy::U32),
                ("sh".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(src: &[u32], dst: &mut [u32], k: u32, sh: u32) -> u32 {{
    let m = src.len().min(dst.len());
    let amt = sh & 31u32;
    let mut acc = k;
    for i in 0usize..m {{
        let x = src[i];
        let y = ((x << amt) | (x >> (31u32 - amt))).wrapping_add(k ^ 0x{k2:08X}u32);
        dst[i] = y;
        acc ^= y.wrapping_mul(3u32);
    }}
    acc
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::SliceReadWriteLoop,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
        _ => {
            let params = vec![
                ("src".to_owned(), ParamTy::SliceF32),
                ("dst".to_owned(), ParamTy::MutSliceF32),
                ("scale".to_owned(), ParamTy::F32),
                ("bias".to_owned(), ParamTy::F32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(src: &[f32], dst: &mut [f32], scale: f32, bias: f32) -> f32 {{
    let m = src.len().min(dst.len());
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i < m {{
        let x = src[i];
        let y = x * scale + bias;
        dst[i] = y;
        acc = acc + y.abs();
        i += 1usize;
    }}
    acc
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::SliceReadWriteLoop,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::F32,
            }
        }
    }
}

fn gen_struct_aos_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_struct_aos_{idx}");
    let k1 = (rng.next_u32() & 0xFFFF) | 1;
    match sub % 3 {
        0 => {
            let params = vec![
                ("p".to_owned(), ParamTy::StructPairU32),
                ("q".to_owned(), ParamTy::StructPairU32),
                ("k".to_owned(), ParamTy::U32),
                ("flag".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(p: PairU32, q: PairU32, k: u32, flag: u32) -> u32 {{
    let sum = PairU32 {{
        a: p.a.wrapping_add(q.b),
        b: p.b ^ q.a ^ k,
    }};
    if (flag & 1u32) != 0u32 {{
        sum.a.wrapping_mul({k1}u32).wrapping_add(sum.b)
    }} else {{
        sum.a ^ sum.b.wrapping_add(0x{k1:08X}u32)
    }}
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::StructAosLoop,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
        1 => {
            let params = vec![
                ("aos".to_owned(), ParamTy::SliceU32),
                ("out".to_owned(), ParamTy::MutSliceU32),
                ("n".to_owned(), ParamTy::U32),
                ("bias".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(aos: &[u32], out: &mut [u32], n: u32, bias: u32) -> u32 {{
    let max_recs = (aos.len() / 4usize).min(out.len()).min(n as usize);
    let mut acc = bias;
    let mut i = 0usize;
    while i < max_recs {{
        let base = i * 4usize;
        if base + 3usize < aos.len() {{
            let f0 = aos[base];
            let f2 = aos[base + 2usize];
            let f3 = aos[base + 3usize];
            let v = f0.wrapping_add(f2 ^ 0x{k1:08X}u32).wrapping_sub(f3);
            out[i] = v;
            acc = acc ^ v;
        }}
        i += 1usize;
    }}
    acc
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::StructAosLoop,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
        _ => {
            let params = vec![
                ("v0".to_owned(), ParamTy::StructVec2F32),
                ("v1".to_owned(), ParamTy::StructVec2F32),
                ("aos".to_owned(), ParamTy::SliceF32),
                ("out".to_owned(), ParamTy::MutSliceF32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(v0: Vec2F32, v1: Vec2F32, aos: &[f32], out: &mut [f32]) -> f32 {{
    let lim = (aos.len() / 2usize).min(out.len());
    let mut acc = (v0.x * v1.y) + (v0.y - v1.x);
    for i in 0usize..lim {{
        let base = i * 2usize;
        if base + 1usize < aos.len() {{
            let cur = Vec2F32 {{ x: aos[base], y: aos[base + 1usize] }};
            let val = cur.x.min(v0.x) + cur.y.max(v1.y);
            out[i] = val;
            acc = acc + val;
        }}
    }}
    acc
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::StructAosLoop,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::F32,
            }
        }
    }
}

fn gen_wide_abi_kernel(rng: &mut SplitMix64, idx: usize, sub: usize) -> KernelSpec {
    let fn_name = format!("fuzz_wide_abi_{idx}");
    let k1 = (rng.next_u32() & 0xFFFF) | 3;
    match sub % 3 {
        0 => {
            let params = vec![
                ("p0".to_owned(), ParamTy::U32),
                ("p1".to_owned(), ParamTy::U32),
                ("p2".to_owned(), ParamTy::U32),
                ("p3".to_owned(), ParamTy::U32),
                ("p4".to_owned(), ParamTy::U32),
                ("p5".to_owned(), ParamTy::U32),
                ("p6".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(p0: u32, p1: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32) -> u32 {{
    let a = p0.wrapping_add(p1 ^ p2);
    let b = p3.wrapping_mul({k1}u32).wrapping_sub(p4);
    let c = (p5 ^ p6).wrapping_add(p6 >> 3u32);
    (a ^ b).wrapping_add(c)
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::WideAbiStackParams,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
        1 => {
            let params = vec![
                ("p0".to_owned(), ParamTy::U64),
                ("p1".to_owned(), ParamTy::I64),
                ("p2".to_owned(), ParamTy::U64),
                ("p3".to_owned(), ParamTy::I64),
                ("p4".to_owned(), ParamTy::U64),
                ("p5".to_owned(), ParamTy::U64),
                ("p6".to_owned(), ParamTy::U64),
                ("p7".to_owned(), ParamTy::U64),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(p0: u64, p1: i64, p2: u64, p3: i64, p4: u64, p5: u64, p6: u64, p7: u64) -> u64 {{
    let s1 = p0.wrapping_add(p1 as u64).wrapping_add(p2);
    let s2 = (p3 as u64) ^ p4.wrapping_mul({k1}u64);
    let s3 = p5.wrapping_sub(p6) ^ (p7.wrapping_add(p7 << 5u32));
    (s1 ^ s2).wrapping_add(s3)
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::WideAbiStackParams,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U64,
            }
        }
        _ => {
            let params = vec![
                ("src".to_owned(), ParamTy::SliceU32),
                ("dst".to_owned(), ParamTy::MutSliceU32),
                ("p0".to_owned(), ParamTy::U32),
                ("p1".to_owned(), ParamTy::U32),
                ("p2".to_owned(), ParamTy::U32),
                ("p3".to_owned(), ParamTy::U32),
            ];
            let fn_src = format!(
                r#"pub fn {fn_name}(src: &[u32], dst: &mut [u32], p0: u32, p1: u32, p2: u32, p3: u32) -> u32 {{
    let lim = src.len().min(dst.len());
    let mut acc = p0 ^ p1 ^ p2 ^ p3;
    let mut i = 0usize;
    while i < lim {{
        let v = src[i].wrapping_add(p2).wrapping_sub(p3);
        dst[i] = v ^ p0;
        acc = acc.wrapping_add(v ^ p1);
        i += 1usize;
    }}
    acc
}}"#
            );
            KernelSpec {
                idx,
                family: KernelFamily::WideAbiStackParams,
                fn_name,
                helpers_src: String::new(),
                fn_src,
                params,
                ret_ty: RetTy::U32,
            }
        }
    }
}

fn generate_kernel_batch(seed: u64) -> Vec<KernelSpec> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::with_capacity(NUM_FAMILIES * KERNELS_PER_FAMILY);
    for (f_idx, &fam) in KernelFamily::ALL.iter().enumerate() {
        for sub in 0..KERNELS_PER_FAMILY {
            let idx = f_idx * KERNELS_PER_FAMILY + sub;
            let k = match fam {
                KernelFamily::IntShiftBitOps => gen_int_shift_kernel(&mut rng, idx, sub),
                KernelFamily::FloatPureSelect => gen_float_select_kernel(&mut rng, idx, sub),
                KernelFamily::BoundedLoopTheta => gen_bounded_loop_kernel(&mut rng, idx, sub),
                KernelFamily::NestedGammaTuple => gen_nested_gamma_tuple_kernel(&mut rng, idx, sub),
                KernelFamily::SccDagHelpers => gen_scc_dag_kernel(&mut rng, idx, sub),
                KernelFamily::SliceReadWriteLoop => gen_slice_rw_kernel(&mut rng, idx, sub),
                KernelFamily::StructAosLoop => gen_struct_aos_kernel(&mut rng, idx, sub),
                KernelFamily::WideAbiStackParams => gen_wide_abi_kernel(&mut rng, idx, sub),
            };
            out.push(k);
        }
    }
    out
}

fn gen_adversarial_vectors(
    rng: &mut SplitMix64,
    kernel: &KernelSpec,
    allow_empty_slice: bool,
) -> Vec<Vec<ArgVal>> {
    let u32_corners: &[u32] = &[0, 1, u32::MAX, 0x8000_0000, i32::MAX as u32, 7, 17, 33];
    let i32_corners: &[i32] = &[0, 1, -1, i32::MIN, i32::MAX, 7, -17, 33];
    let u64_corners: &[u64] = &[
        0,
        1,
        u64::MAX,
        u32::MAX as u64,
        0x8000_0000,
        i64::MIN as u64,
        i64::MAX as u64,
        33,
    ];
    let i64_corners: &[i64] = &[0, 1, -1, i64::MIN, i64::MAX, 0x8000_0000, -17, 33];
    let f32_corners: &[f32] = &[
        0.0f32,
        f32::from_bits(0x8000_0000),
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007F_FFFF),
        1.0f32,
        -1.0f32,
        42.5f32,
    ];
    let f64_corners: &[f64] = &[
        0.0f64,
        f64::from_bits(0x8000_0000_0000_0000),
        f64::from_bits(1),
        f64::from_bits(0x8000_0000_0000_0001),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        1.0f64,
        -1.0f64,
        42.5f64,
    ];
    let lens_with_empty: &[usize] = &[0, 1, 7, 17, 33, 5, 13, 24];
    let lens_non_empty: &[usize] = &[1, 1, 7, 17, 33, 5, 13, 24];
    let slice_lens = if allow_empty_slice {
        lens_with_empty
    } else {
        lens_non_empty
    };

    let mut vectors = Vec::with_capacity(INPUT_VECTORS);
    for v_idx in 0..INPUT_VECTORS {
        let mut row = Vec::with_capacity(kernel.params.len());
        let len_for_row = if v_idx < slice_lens.len() {
            slice_lens[v_idx]
        } else {
            let min_l = if allow_empty_slice { 0 } else { 1 };
            min_l + rng.gen_range(34 - min_l)
        };
        for (p_idx, (_, pty)) in kernel.params.iter().enumerate() {
            let corner_i = (v_idx + p_idx) % 8;
            let val = match pty {
                ParamTy::U32 => {
                    if v_idx < 8 {
                        ArgVal::U32(u32_corners[corner_i])
                    } else {
                        ArgVal::U32(rng.next_u32())
                    }
                }
                ParamTy::I32 => {
                    if v_idx < 8 {
                        ArgVal::I32(i32_corners[corner_i])
                    } else {
                        ArgVal::I32(rng.next_u32() as i32)
                    }
                }
                ParamTy::U64 => {
                    if v_idx < 8 {
                        ArgVal::U64(u64_corners[corner_i])
                    } else {
                        ArgVal::U64(rng.next_u64())
                    }
                }
                ParamTy::I64 => {
                    if v_idx < 8 {
                        ArgVal::I64(i64_corners[corner_i])
                    } else {
                        ArgVal::I64(rng.next_u64() as i64)
                    }
                }
                ParamTy::F32 => {
                    if v_idx < 8 {
                        ArgVal::F32(f32_corners[corner_i])
                    } else {
                        ArgVal::F32(rng.gen_f32_finite())
                    }
                }
                ParamTy::F64 => {
                    if v_idx < 8 {
                        ArgVal::F64(f64_corners[corner_i])
                    } else {
                        ArgVal::F64(rng.gen_f64_finite())
                    }
                }
                ParamTy::SliceU32 | ParamTy::MutSliceU32 => {
                    let cur_len = if pty == &ParamTy::MutSliceU32 && v_idx % 5 == 3 {
                        len_for_row.saturating_add(3)
                    } else {
                        len_for_row
                    };
                    let mut buf = Vec::with_capacity(cur_len);
                    for j in 0..cur_len {
                        if v_idx < 8 && j < 4 {
                            buf.push(u32_corners[(corner_i + j) % u32_corners.len()]);
                        } else {
                            buf.push(rng.next_u32());
                        }
                    }
                    ArgVal::SliceU32(buf)
                }
                ParamTy::SliceF32 | ParamTy::MutSliceF32 => {
                    let cur_len = if pty == &ParamTy::MutSliceF32 && v_idx % 5 == 3 {
                        len_for_row.saturating_add(2)
                    } else {
                        len_for_row
                    };
                    let mut buf = Vec::with_capacity(cur_len);
                    for j in 0..cur_len {
                        if v_idx < 8 && j < 4 {
                            buf.push(f32_corners[(corner_i + j) % f32_corners.len()]);
                        } else {
                            buf.push(rng.gen_f32_finite());
                        }
                    }
                    ArgVal::SliceF32(buf)
                }
                ParamTy::StructPairU32 => {
                    if v_idx < 8 {
                        ArgVal::PairU32(
                            u32_corners[corner_i],
                            u32_corners[(corner_i + 3) % u32_corners.len()],
                        )
                    } else {
                        ArgVal::PairU32(rng.next_u32(), rng.next_u32())
                    }
                }
                ParamTy::StructVec2F32 => {
                    if v_idx < 8 {
                        ArgVal::Vec2F32(
                            f32_corners[corner_i],
                            f32_corners[(corner_i + 3) % f32_corners.len()],
                        )
                    } else {
                        ArgVal::Vec2F32(rng.gen_f32_finite(), rng.gen_f32_finite())
                    }
                }
            };
            row.push(val);
        }
        vectors.push(row);
    }
    vectors
}

fn format_standalone_kernel_src(k: &KernelSpec) -> String {
    let mut s = String::new();
    if k.params
        .iter()
        .any(|(_, t)| matches!(t, ParamTy::StructPairU32 | ParamTy::StructVec2F32))
        || k.family == KernelFamily::StructAosLoop
    {
        s.push_str(SHARED_STRUCTS_SRC);
        s.push('\n');
    }
    if !k.helpers_src.is_empty() {
        s.push_str(&k.helpers_src);
        s.push('\n');
    }
    s.push_str(&k.fn_src);
    s.push('\n');
    s
}

fn dump_repro(tag: &str, k: &KernelSpec, detail: &str) -> PathBuf {
    let _ = fs::create_dir_all(REPRO_DIR);
    let path = PathBuf::from(REPRO_DIR).join(format!("bug_{tag}_{}.rs", k.fn_name));
    let mut body = format!("// Repro: {tag} for {}\n", k.fn_name);
    for line in detail.lines() {
        let _ = writeln!(body, "// {line}");
    }
    body.push_str(&format_standalone_kernel_src(k));
    let _ = fs::write(&path, body);
    path
}

fn zero_cli_bin() -> PathBuf {
    if let Some(p) = env::var_os("ZERO_CLI_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_zero-cli") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    let exe = env::current_exe().expect("current_exe");
    let prof_dir = exe
        .parent()
        .and_then(Path::parent)
        .expect("profile dir")
        .to_path_buf();
    let same_prof = prof_dir.join("zero-cli");
    if same_prof.is_file() {
        return same_prof;
    }
    let rel = prof_dir
        .parent()
        .expect("target dir")
        .join("release/zero-cli");
    assert!(
        rel.is_file(),
        "could not locate zero-cli near {}",
        exe.display()
    );
    rel
}

fn run_zero_cargo_cmd(
    proj: &Path,
    target: &Path,
    wrap: &str,
    cargo_args: &[&str],
    extra: &[(&str, &str)],
) -> Output {
    let mut cmd = Command::new(zero_cli_bin());
    cmd.current_dir(proj)
        .arg("cargo")
        .args(cargo_args)
        .env("CARGO_TARGET_DIR", target)
        .env("ZERO_WRAP", wrap)
        .env_remove("ZERO_WRAP_TV")
        .env_remove("ZERO_TV_Z3")
        .env_remove("ZERO_WRAP_STRICT")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .env_remove("RUSTUP_TOOLCHAIN");
    for (k, v) in extra {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn zero-cli cargo")
}

fn emit_crate_harness_main(kernels: &[KernelSpec], all_vecs: &[Vec<Vec<ArgVal>>]) -> String {
    let mut out = String::from(
        "mod kernels;\nuse std::fmt::Write;\nuse std::hint::black_box;\nuse kernels::*;\n\n",
    );
    for (k, vecs) in kernels.iter().zip(all_vecs.iter()) {
        let _ = writeln!(out, "#[inline(never)]\nfn run_k_{}() {{", k.idx);
        out.push_str("    let mut buf = String::with_capacity(2048);\n");
        for (vi, row) in vecs.iter().enumerate() {
            let mut call_args = Vec::with_capacity(row.len());
            let mut mut_bufs = Vec::new();
            for (pi, ((pname, pty), val)) in k.params.iter().zip(row.iter()).enumerate() {
                let var = format!("v_{pi}");
                match (pty, val) {
                    (ParamTy::U32, ArgVal::U32(x)) => {
                        let _ = writeln!(out, "    let {var}: u32 = black_box({x}u32);");
                        call_args.push(var);
                    }
                    (ParamTy::I32, ArgVal::I32(x)) => {
                        let _ = writeln!(out, "    let {var}: i32 = black_box({x}i32);");
                        call_args.push(var);
                    }
                    (ParamTy::U64, ArgVal::U64(x)) => {
                        let _ = writeln!(out, "    let {var}: u64 = black_box({x}u64);");
                        call_args.push(var);
                    }
                    (ParamTy::I64, ArgVal::I64(x)) => {
                        let _ = writeln!(out, "    let {var}: i64 = black_box({x}i64);");
                        call_args.push(var);
                    }
                    (ParamTy::F32, ArgVal::F32(x)) => {
                        let bits = x.to_bits();
                        let _ = writeln!(
                            out,
                            "    let {var}: f32 = black_box(f32::from_bits(0x{bits:08X}u32));"
                        );
                        call_args.push(var);
                    }
                    (ParamTy::F64, ArgVal::F64(x)) => {
                        let bits = x.to_bits();
                        let _ = writeln!(
                            out,
                            "    let {var}: f64 = black_box(f64::from_bits(0x{bits:016X}u64));"
                        );
                        call_args.push(var);
                    }
                    (ParamTy::SliceU32, ArgVal::SliceU32(vals)) => {
                        let elems: Vec<String> = vals.iter().map(|x| format!("{x}u32")).collect();
                        let _ = writeln!(
                            out,
                            "    let {var}: Vec<u32> = black_box(vec![{}]);",
                            elems.join(", ")
                        );
                        call_args.push(format!("&{var}"));
                    }
                    (ParamTy::MutSliceU32, ArgVal::SliceU32(vals)) => {
                        let elems: Vec<String> = vals.iter().map(|x| format!("{x}u32")).collect();
                        let _ = writeln!(
                            out,
                            "    let mut {var}: Vec<u32> = black_box(vec![{}]);",
                            elems.join(", ")
                        );
                        call_args.push(format!("&mut {var}"));
                        mut_bufs.push((var, false, pname.clone()));
                    }
                    (ParamTy::SliceF32, ArgVal::SliceF32(vals)) => {
                        let elems: Vec<String> = vals
                            .iter()
                            .map(|x| format!("f32::from_bits(0x{:08X}u32)", x.to_bits()))
                            .collect();
                        let _ = writeln!(
                            out,
                            "    let {var}: Vec<f32> = black_box(vec![{}]);",
                            elems.join(", ")
                        );
                        call_args.push(format!("&{var}"));
                    }
                    (ParamTy::MutSliceF32, ArgVal::SliceF32(vals)) => {
                        let elems: Vec<String> = vals
                            .iter()
                            .map(|x| format!("f32::from_bits(0x{:08X}u32)", x.to_bits()))
                            .collect();
                        let _ = writeln!(
                            out,
                            "    let mut {var}: Vec<f32> = black_box(vec![{}]);",
                            elems.join(", ")
                        );
                        call_args.push(format!("&mut {var}"));
                        mut_bufs.push((var, true, pname.clone()));
                    }
                    (ParamTy::StructPairU32, ArgVal::PairU32(a, b)) => {
                        let _ = writeln!(
                            out,
                            "    let {var} = black_box(PairU32 {{ a: {a}u32, b: {b}u32 }});"
                        );
                        call_args.push(var);
                    }
                    (ParamTy::StructVec2F32, ArgVal::Vec2F32(x, y)) => {
                        let _ = writeln!(
                            out,
                            "    let {var} = black_box(Vec2F32 {{ x: f32::from_bits(0x{:08X}u32), y: f32::from_bits(0x{:08X}u32) }});",
                            x.to_bits(),
                            y.to_bits()
                        );
                        call_args.push(var);
                    }
                    _ => unreachable!("mismatched arg type"),
                }
            }
            let _ = writeln!(
                out,
                "    let res = {fn_name}({});",
                call_args.join(", "),
                fn_name = k.fn_name
            );
            let _ = write!(out, "    let _ = write!(buf, \"K|{}|{vi}|", k.fn_name);
            match k.ret_ty {
                RetTy::U32 => out.push_str("{:08x}\", res);\n"),
                RetTy::I32 => out.push_str("{:08x}\", res as u32);\n"),
                RetTy::U64 => out.push_str("{:016x}\", res);\n"),
                RetTy::I64 => out.push_str("{:016x}\", res as u64);\n"),
                RetTy::F32 => out.push_str("{:08x}\", res.to_bits());\n"),
                RetTy::F64 => out.push_str("{:016x}\", res.to_bits());\n"),
                RetTy::TupleU32 => out.push_str("{:08x}:{:08x}\", res.0, res.1);\n"),
                RetTy::TupleU64 => out.push_str("{:016x}:{:016x}\", res.0, res.1);\n"),
                RetTy::TupleF32 => {
                    out.push_str("{:08x}:{:08x}\", res.0.to_bits(), res.1.to_bits());\n")
                }
            }
            if let Some((bvar, is_f32, _)) = mut_bufs.first() {
                out.push_str("    buf.push('|');\n    for (bi, x) in ");
                out.push_str(bvar);
                out.push_str(".iter().enumerate() {\n        if bi > 0 { buf.push(','); }\n");
                if *is_f32 {
                    out.push_str("        let _ = write!(buf, \"{:08x}\", x.to_bits());\n    }\n");
                } else {
                    out.push_str("        let _ = write!(buf, \"{:08x}\", x);\n    }\n");
                }
            }
            out.push_str("    buf.push('\\n');\n");
        }
        out.push_str("    print!(\"{buf}\");\n}\n\n");
    }
    out.push_str("fn main() {\n");
    for k in kernels {
        let _ = writeln!(out, "    run_k_{}();", k.idx);
    }
    out.push_str("}\n");
    out
}

fn find_manifests(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().and_then(|s| s.to_str()) == Some("zero_wrap_manifest.json") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn parse_manifest_kernels(json: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let Some(start) = json.find("\"kernels\":[") else {
        return out;
    };
    let rest = &json[start + "\"kernels\":[".len()..];
    for chunk in rest.split("{\"fn_name\":\"") {
        let Some(fn_end) = chunk.find('"') else {
            continue;
        };
        let fn_name = chunk[..fn_end].to_owned();
        let sym = extract_json_str(chunk, "\"symbol_name\":\"").unwrap_or_default();
        let dom = extract_json_str(chunk, "\"byte_tv_domain\":\"").unwrap_or_default();
        if !fn_name.is_empty() {
            out.push((fn_name, sym, dom));
        }
    }
    out
}

fn extract_json_str(hay: &str, key: &str) -> Option<String> {
    let idx = hay.find(key)?;
    let rest = &hay[idx + key.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

fn nm_symbols(bin: &Path) -> String {
    let out = Command::new("nm").arg(bin).output().expect("spawn nm");
    assert!(out.status.success(), "nm failed on {}", bin.display());
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn check_rustc_o3_direct(proj: &Path, target_bin: &Path) -> String {
    let out = Command::new("rustc")
        .args([
            "--edition",
            "2024",
            "-C",
            "opt-level=3",
            "-A",
            "warnings",
            "-o",
        ])
        .arg(target_bin)
        .arg(proj.join("src/main.rs"))
        .output()
        .expect("spawn rustc -O3");
    assert!(
        out.status.success(),
        "rustc -O3 compile failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let run = Command::new(target_bin)
        .output()
        .expect("run rustc -O3 bin");
    assert!(
        run.status.success(),
        "rustc -O3 binary exited {:?}",
        run.status
    );
    String::from_utf8_lossy(&run.stdout).into_owned()
}

fn parse_outputs_by_kernel(stdout: &str) -> Vec<(String, Vec<String>)> {
    let mut map: std::collections::BTreeMap<String, Vec<(usize, String)>> =
        std::collections::BTreeMap::new();
    for line in stdout.lines() {
        let mut parts = line.splitn(4, '|');
        if parts.next() != Some("K") {
            continue;
        }
        let Some(fname) = parts.next() else { continue };
        let Some(vi_s) = parts.next() else { continue };
        let Some(val) = parts.next() else { continue };
        if let Ok(vi) = vi_s.parse::<usize>() {
            map.entry(fname.to_owned())
                .or_default()
                .push((vi, val.to_owned()));
        }
    }
    map.into_iter()
        .map(|(k, mut v)| {
            v.sort_by_key(|(vi, _)| *vi);
            (k, v.into_iter().map(|(_, s)| s).collect())
        })
        .collect()
}

#[test]
fn law1_splitmix64_batched_zero_cargo_3way_differential_fuzz() {
    assert!(
        env::var("ZERO_WRAP_TV").is_err(),
        "ZERO_WRAP_TV must be unset for fail-closed differential fuzzing"
    );
    let kernels = generate_kernel_batch(BATCH_SEED);
    assert!(kernels.len() >= 40, "expected >= 40 kernels");

    let mut input_rng = SplitMix64::new(BATCH_SEED ^ 0xA5A5_5A5A_1234_5678);
    let all_vecs: Vec<Vec<Vec<ArgVal>>> = kernels
        .iter()
        .map(|k| gen_adversarial_vectors(&mut input_rng, k, true))
        .collect();

    let tmp = TempDir::new("batched");
    let proj = tmp.path();
    fs::write(
        proj.join("Cargo.toml"),
        "[package]\nname = \"zero_fuzz_batch\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .expect("write Cargo.toml");

    let mut kernels_rs = String::from(SHARED_STRUCTS_SRC);
    kernels_rs.push('\n');
    for k in &kernels {
        if !k.helpers_src.is_empty() {
            kernels_rs.push_str(&k.helpers_src);
            kernels_rs.push('\n');
        }
        kernels_rs.push_str(&k.fn_src);
        kernels_rs.push_str("\n\n");
    }
    let main_rs = emit_crate_harness_main(&kernels, &all_vecs);
    fs::create_dir_all(proj.join("src")).expect("mkdir src");
    fs::write(proj.join("src/kernels.rs"), &kernels_rs).expect("write kernels.rs");
    fs::write(proj.join("src/main.rs"), &main_rs).expect("write main.rs");

    // Oracle 1: Direct rustc -O3 + Cargo ZERO_WRAP=0
    let direct_bin = proj.join("ref_o3_bin");
    let ref_stdout = check_rustc_o3_direct(proj, &direct_bin);

    let tb = proj.join("target_base");
    let base_out = run_zero_cargo_cmd(proj, &tb, "0", &["run", "--release", "--offline"], &[]);
    assert!(
        base_out.status.success(),
        "base zero cargo failed: {}",
        String::from_utf8_lossy(&base_out.stderr)
    );
    let base_stdout = String::from_utf8_lossy(&base_out.stdout).into_owned();
    assert_eq!(base_stdout, ref_stdout, "base cargo vs direct rustc -O3");

    // Non-degeneracy check: every generated kernel must be input-sensitive
    let parsed_ref = parse_outputs_by_kernel(&ref_stdout);
    assert_eq!(parsed_ref.len(), kernels.len(), "missing kernel outputs");
    for (fname, outs) in &parsed_ref {
        assert_eq!(outs.len(), INPUT_VECTORS, "vector count for {fname}");
        assert!(
            outs.windows(2).any(|w| w[0] != w[1]),
            "degenerate constant kernel detected: {fname}"
        );
    }

    // Oracle 2: Fail-closed zero cargo run --release --offline (ZERO_WRAP_TV unset!)
    let tw = proj.join("target_wrap");
    let wrap_out = run_zero_cargo_cmd(
        proj,
        &tw,
        "1",
        &["run", "--release", "--offline"],
        &[("ZERO_WRAP_ALL_FNS", "1"), ("ZERO_WRAP_TRACE", "1")],
    );
    assert!(
        wrap_out.status.success(),
        "zero cargo wrap failed: {}",
        String::from_utf8_lossy(&wrap_out.stderr)
    );
    let wrap_stdout = String::from_utf8_lossy(&wrap_out.stdout).into_owned();
    let wrap_stderr = String::from_utf8_lossy(&wrap_out.stderr).into_owned();

    // Check stderr trace for any TV / IR / Z3 protocol bugs
    let mut trace_bugs = Vec::new();
    for line in wrap_stderr.lines() {
        if line.contains("Z3 protocol")
            || line.contains("Z3Protocol")
            || line.contains("invalid RVSDG IR")
            || line.contains("InvalidIr")
            || line.contains("witness_bisim counterexample")
            || line.contains("panicked at")
        {
            trace_bugs.push(line.to_owned());
            if let Some(k) = kernels.iter().find(|k| line.contains(&k.fn_name)) {
                let path = dump_repro("cargo_trace", k, line);
                trace_bugs.push(format!("repro_dumped={}", path.display()));
            }
        }
    }

    // Verify 0-ULP parity across every kernel and every input vector
    let parsed_wrap = parse_outputs_by_kernel(&wrap_stdout);
    let mut parity_bugs = Vec::new();
    for ((fname, r_outs), (w_fname, w_outs)) in parsed_ref.iter().zip(parsed_wrap.iter()) {
        assert_eq!(fname, w_fname);
        for (vi, (ro, wo)) in r_outs.iter().zip(w_outs.iter()).enumerate() {
            if ro != wo {
                if let Some(k) = kernels.iter().find(|k| &k.fn_name == fname) {
                    let path = dump_repro(
                        "cargo_parity",
                        k,
                        &format!("vec={vi} rustc_o3={ro} zero_cargo={wo}"),
                    );
                    parity_bugs.push(format!(
                        "0-ULP parity mismatch on {fname} vec={vi}: ref={ro} wrap={wo} (repro={})",
                        path.display()
                    ));
                } else {
                    parity_bugs.push(format!(
                        "0-ULP parity mismatch on {fname} vec={vi}: ref={ro} wrap={wo}"
                    ));
                }
                break;
            }
        }
    }

    // Check manifest & spliced ELF symbols in the release binary
    let manifests = find_manifests(&tw);
    assert!(
        !manifests.is_empty(),
        "zero_wrap_manifest.json missing under {}",
        tw.display()
    );
    let mut proven_kernels = BTreeSet::new();
    let mut witness_count = 0usize;
    let mut byte_count = 0usize;
    let mut missing_pub_syms = Vec::new();
    let mut missing_priv_syms = 0usize;
    let wrap_bin = tw.join("release/zero_fuzz_batch");
    let wrap_nm = nm_symbols(&wrap_bin);

    for mpath in &manifests {
        let json = fs::read_to_string(mpath).expect("read manifest");
        assert!(json.contains("\"receipt\":\"ZERO_WRAP_RECEIPT\""));
        for (fn_name, sym, dom) in parse_manifest_kernels(&json) {
            assert!(
                dom == "z3_witness_bisim_unsat" || dom == "z3_qf_bv_emitted_bytes_unsat",
                "unexpected tv domain `{dom}` for `{fn_name}`"
            );
            let is_pub_kernel = kernels.iter().any(|k| k.fn_name == fn_name);
            if !wrap_nm.contains(&sym) {
                if is_pub_kernel {
                    missing_pub_syms.push(format!("{fn_name}:{sym}"));
                } else {
                    missing_priv_syms += 1;
                }
            }
            if dom == "z3_witness_bisim_unsat" {
                witness_count += 1;
            } else {
                byte_count += 1;
            }
            proven_kernels.insert(fn_name);
        }
    }

    eprintln!(
        "[A2-CARGO-FUZZ] total_kernels={} proven_spliced={} witness_bisim={} byte_tv={} trace_bugs={} parity_bugs={} missing_pub_syms={} missing_priv_syms={}",
        kernels.len(),
        proven_kernels.len(),
        witness_count,
        byte_count,
        trace_bugs.len(),
        parity_bugs.len(),
        missing_pub_syms.len(),
        missing_priv_syms
    );
    assert!(
        missing_pub_syms.is_empty(),
        "manifest pub kernel symbols missing from release binary nm: {}",
        missing_pub_syms.join(", ")
    );
    assert!(
        trace_bugs.is_empty() && parity_bugs.is_empty(),
        "real compiler/TV errors caught in zero cargo:\ntrace_bugs:\n{}\nparity_bugs:\n{}",
        trace_bugs.join("\n"),
        parity_bugs.join("\n")
    );
    assert!(
        proven_kernels.len() >= 15,
        "expected >= 15 spliced & proven kernels in zero cargo, got {} (witness={witness_count}, byte={byte_count})",
        proven_kernels.len()
    );
}

fn prepare_whole_module_equivalent(
    orig_mod: &RvsdgModule,
    fid: usize,
) -> Result<Option<Function>, String> {
    let mut work_mod = orig_mod.clone();
    work_mod.entry = fid;
    let budget = InlineBudget::default();
    let _witness = inline_pure_dag(&mut work_mod, fid, budget)
        .map_err(|s| format!("scc_inline failed: {s}"))?;
    apply_pre_ra_collapse(&mut work_mod.functions[fid], None, None);
    let mut cur_fn = work_mod.functions[fid].clone();
    if zero::cli::offload_tier::function_has_host_effects(&cur_fn) {
        return Ok(None);
    }
    collapse_pure_gammas_and_hoist_bounds(&mut cur_fn);
    let elab = elaborate_function_with_config(&cur_fn, ElabConfig::default())
        .map_err(|s| format!("aegraph_elab failed: {s}"))?;
    if elab.func != cur_fn {
        cur_fn = elab.func;
    }
    apply_pre_ra_collapse(&mut cur_fn, None, None);
    let _ = allocate_registers(&cur_fn, ArchProfile::X86_64Avx2);
    Ok(Some(cur_fn))
}

fn encode_buf_u32(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_buf_f32(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn build_exec_spec_for_row(k: &KernelSpec, row: &[ArgVal]) -> Option<(ExecSpec, Option<usize>)> {
    let mut buf_inputs = Vec::new();
    let mut scalar_args = Vec::new();
    let mut mut_buf_idx = None;
    for ((_, pty), val) in k.params.iter().zip(row.iter()) {
        match (pty, val) {
            (ParamTy::U32, ArgVal::U32(x)) => scalar_args.push(i64::from(*x)),
            (ParamTy::I32, ArgVal::I32(x)) => scalar_args.push(i64::from(*x)),
            (ParamTy::U64, ArgVal::U64(x)) => scalar_args.push(*x as i64),
            (ParamTy::I64, ArgVal::I64(x)) => scalar_args.push(*x),
            (ParamTy::F32, ArgVal::F32(x)) => scalar_args.push(i64::from(x.to_bits())),
            (ParamTy::F64, ArgVal::F64(_)) => return None,
            (ParamTy::SliceU32, ArgVal::SliceU32(v)) => {
                if v.is_empty() {
                    return None;
                }
                buf_inputs.push(encode_buf_u32(v));
            }
            (ParamTy::MutSliceU32, ArgVal::SliceU32(v)) => {
                if v.is_empty() {
                    return None;
                }
                mut_buf_idx = Some(buf_inputs.len());
                buf_inputs.push(encode_buf_u32(v));
            }
            (ParamTy::SliceF32, ArgVal::SliceF32(v)) => {
                if v.is_empty() {
                    return None;
                }
                buf_inputs.push(encode_buf_f32(v));
            }
            (ParamTy::MutSliceF32, ArgVal::SliceF32(v)) => {
                if v.is_empty() {
                    return None;
                }
                mut_buf_idx = Some(buf_inputs.len());
                buf_inputs.push(encode_buf_f32(v));
            }
            (ParamTy::StructPairU32, ArgVal::PairU32(a, b)) => {
                scalar_args.push(i64::from(*a));
                scalar_args.push(i64::from(*b));
            }
            (ParamTy::StructVec2F32, ArgVal::Vec2F32(x, y)) => {
                scalar_args.push(i64::from(x.to_bits()));
                scalar_args.push(i64::from(y.to_bits()));
            }
            _ => return None,
        }
    }
    Some((
        ExecSpec {
            buf_inputs,
            scalar_args,
            ..ExecSpec::default()
        },
        mut_buf_idx,
    ))
}

fn format_exec_stdout(ret_ty: RetTy, stdout: &[u8]) -> Option<String> {
    let read_u64 = |off: usize| -> Option<u64> {
        let bytes = stdout.get(off..off + 8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(bytes);
        Some(u64::from_le_bytes(arr))
    };
    match ret_ty {
        RetTy::U32 | RetTy::I32 | RetTy::F32 => {
            let w = read_u64(0)?;
            Some(format!("{:08x}", w as u32))
        }
        RetTy::U64 | RetTy::I64 => {
            let w = read_u64(0)?;
            Some(format!("{w:016x}"))
        }
        RetTy::TupleU32 | RetTy::TupleF32 => {
            let w0 = read_u64(0)? as u32;
            let w1 = read_u64(8)? as u32;
            Some(format!("{w0:08x}:{w1:08x}"))
        }
        RetTy::TupleU64 => {
            let w0 = read_u64(0)?;
            let w1 = read_u64(8)?;
            Some(format!("{w0:016x}:{w1:016x}"))
        }
        RetTy::F64 => None,
    }
}

fn x86_obj(b: &CertifiedFunctionBundle) -> &CompiledX86 {
    let (CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c)) = &b.artifact else {
        panic!("expected x86 artifact");
    };
    c
}

fn build_eval_args_for_row(k: &KernelSpec, row: &[ArgVal]) -> Option<(Vec<i64>, Vec<Vec<i64>>)> {
    let mut scalar_args = Vec::new();
    let mut buf_data = Vec::new();
    for ((_, pty), val) in k.params.iter().zip(row.iter()) {
        match (pty, val) {
            (ParamTy::U32, ArgVal::U32(x)) => scalar_args.push(i64::from(*x)),
            (ParamTy::I32, ArgVal::I32(x)) => scalar_args.push(i64::from(*x)),
            (ParamTy::U64, ArgVal::U64(x)) => scalar_args.push(*x as i64),
            (ParamTy::I64, ArgVal::I64(x)) => scalar_args.push(*x),
            (ParamTy::F32, ArgVal::F32(x)) => scalar_args.push(i64::from(x.to_bits())),
            (ParamTy::F64, ArgVal::F64(_)) => return None,
            (ParamTy::SliceU32 | ParamTy::MutSliceU32, ArgVal::SliceU32(v)) => {
                buf_data.push(v.iter().map(|&x| i64::from(x)).collect());
            }
            (ParamTy::SliceF32 | ParamTy::MutSliceF32, ArgVal::SliceF32(v)) => {
                buf_data.push(v.iter().map(|&x| i64::from(x.to_bits())).collect());
            }
            (ParamTy::StructPairU32, ArgVal::PairU32(a, b)) => {
                scalar_args.push(i64::from(*a));
                scalar_args.push(i64::from(*b));
            }
            (ParamTy::StructVec2F32, ArgVal::Vec2F32(x, y)) => {
                scalar_args.push(i64::from(x.to_bits()));
                scalar_args.push(i64::from(y.to_bits()));
            }
            _ => return None,
        }
    }
    Some((scalar_args, buf_data))
}

fn format_eval_output(ret_ty: RetTy, res: &[i64]) -> Option<String> {
    match ret_ty {
        RetTy::U32 | RetTy::I32 | RetTy::F32 => Some(format!("{:08x}", (*res.first()? as u32))),
        RetTy::U64 | RetTy::I64 => Some(format!("{:016x}", (*res.first()? as u64))),
        RetTy::TupleU32 | RetTy::TupleF32 => Some(format!(
            "{:08x}:{:08x}",
            (*res.first()? as u32),
            (*res.get(1)? as u32)
        )),
        RetTy::TupleU64 => Some(format!(
            "{:016x}:{:016x}",
            (*res.first()? as u64),
            (*res.get(1)? as u64)
        )),
        RetTy::F64 => None,
    }
}

fn summarize_witness_trace(w: &zero::tv::witness_bisim::UntrustedWitness) -> String {
    let mut s = format!(
        "code_len={} entry_pc={} blocks={} steps={} cutpoints={} scalar_abi={} ret_abi={}",
        w.code_len,
        w.entry_pc,
        w.blocks.len(),
        w.steps.len(),
        w.loop_cutpoints.len(),
        w.abi.scalar_params.len(),
        w.abi.returns.len()
    );
    for (ci, cp) in w.loop_cutpoints.iter().enumerate() {
        let carries: Vec<String> = cp
            .carry_slots
            .iter()
            .map(|cs| {
                format!(
                    "slot{}(init=n{},arg=n{},res=n{},{:?},{:?})",
                    cs.slot_idx, cs.init_node, cs.arg_node, cs.result_node, cs.elem_ty, cs.loc
                )
            })
            .collect();
        let _ = write!(
            s,
            " | cp{ci}:theta=n{} reg=r{} hdr_blk={} exit_blk={} pc=0x{:x}..0x{:x} cont=n{} carries=[{}]",
            cp.theta_node,
            cp.body_region,
            cp.header_block_id,
            cp.exit_block_id,
            cp.header_pc,
            cp.latch_pc_end,
            cp.cont_pred_node,
            carries.join(", ")
        );
    }
    s
}

#[test]
fn law2_per_kernel_witness_vs_byte_tv_and_et_exec_parity() {
    let kernels = generate_kernel_batch(BATCH_SEED);
    let mut input_rng = SplitMix64::new(BATCH_SEED ^ 0xDEAD_BEEF_CAFE_BABE);
    let all_vecs: Vec<Vec<Vec<ArgVal>>> = kernels
        .iter()
        .map(|k| gen_adversarial_vectors(&mut input_rng, k, false))
        .collect();

    // Oracle 1: Direct rustc -O3 reference outputs for non-empty ET_EXEC vectors
    let tmp = TempDir::new("per_kernel_o3");
    let proj = tmp.path();
    let mut kernels_rs = String::from(SHARED_STRUCTS_SRC);
    kernels_rs.push('\n');
    for k in &kernels {
        if !k.helpers_src.is_empty() {
            kernels_rs.push_str(&k.helpers_src);
            kernels_rs.push('\n');
        }
        kernels_rs.push_str(&k.fn_src);
        kernels_rs.push_str("\n\n");
    }
    fs::create_dir_all(proj.join("src")).expect("mkdir src");
    fs::write(proj.join("src/kernels.rs"), &kernels_rs).expect("write kernels.rs");
    fs::write(
        proj.join("src/main.rs"),
        emit_crate_harness_main(&kernels, &all_vecs),
    )
    .expect("write main.rs");
    let ref_stdout = check_rustc_o3_direct(proj, &proj.join("ref_o3"));
    let ref_map: std::collections::BTreeMap<String, Vec<String>> =
        parse_outputs_by_kernel(&ref_stdout).into_iter().collect();

    let mir_mod = compile_source_via_rustc_mir_permissive("fuzz_batch", &kernels_rs)
        .expect("compile_source_via_rustc_mir_permissive batch");

    let mut proven_bundles: Vec<(KernelSpec, CertifiedFunctionBundle, bool)> = Vec::new();
    let mut compiled_count = 0usize;
    let mut skipped_host = 0usize;
    let mut skipped_mir_or_opt = 0usize;
    let mut skipped_compile_err = 0usize;
    let mut skipped_hot_spills = 0usize;
    let mut et_exec_checked_count = 0usize;
    let mut et_exec_passed_count = 0usize;
    let mut witness_proven = 0usize;
    let mut byte_proven = 0usize;
    let mut bugs = Vec::new();

    for (k, vecs) in kernels.iter().zip(all_vecs.iter()) {
        let res = catch_unwind(AssertUnwindSafe(|| {
            let Some(fid) = mir_mod.functions.iter().position(|f| f.name == k.fn_name) else {
                skipped_mir_or_opt += 1;
                eprintln!(
                    "[A2-K5WAY] {} ({}) stage=mir_missing",
                    k.fn_name,
                    k.family.tag()
                );
                return;
            };
            let cur_fn = match prepare_whole_module_equivalent(&mir_mod, fid) {
                Ok(Some(f)) => f,
                Ok(None) => {
                    skipped_host += 1;
                    eprintln!(
                        "[A2-K5WAY] {} ({}) stage=host_effects_skipped",
                        k.fn_name,
                        k.family.tag()
                    );
                    return;
                }
                Err(e) => {
                    skipped_mir_or_opt += 1;
                    eprintln!(
                        "[A2-K5WAY] {} ({}) stage=prep_err err={e}",
                        k.fn_name,
                        k.family.tag()
                    );
                    return;
                }
            };
            let bundle = match compile_and_verify_function(
                &cur_fn,
                ArchProfile::X86_64Avx2,
                &CompileTarget::X86Object,
            ) {
                Ok(b) => b,
                Err(e) => {
                    skipped_compile_err += 1;
                    if e.contains("TCB") {
                        let p = dump_repro("tcb_verify", k, &e);
                        bugs.push(format!(
                            "TCB verify_all failed on {}: {e} repro={}",
                            k.fn_name,
                            p.display()
                        ));
                    }
                    eprintln!(
                        "[A2-K5WAY] {} ({}) stage=compile_err err={e}",
                        k.fn_name,
                        k.family.tag()
                    );
                    return;
                }
            };
            if bundle.lowered.reg_map.hot_spills > 0 {
                skipped_hot_spills += 1;
                eprintln!(
                    "[A2-K5WAY] {} ({}) stage=hot_spills count={}",
                    k.fn_name,
                    k.family.tag(),
                    bundle.lowered.reg_map.hot_spills
                );
                return;
            }
            compiled_count += 1;

            let has_mut_slice = k
                .params
                .iter()
                .any(|(_, t)| matches!(t, ParamTy::MutSliceU32 | ParamTy::MutSliceF32));

            // 5-Way Way 1 & Way 2: orig_eval and opt_eval vs rustc -O3
            let mut orig_eval_status = "skip";
            let mut opt_eval_status = "skip";
            let mut orig_eval_ok = true;
            let mut opt_eval_ok = true;
            if !has_mut_slice && k.ret_ty != RetTy::F64 {
                if let Some(ref_outs) = ref_map.get(&k.fn_name) {
                    let mut orig_checked = false;
                    let mut opt_checked = false;
                    for (vi, row) in vecs.iter().enumerate() {
                        let Some((s_args, mut bufs_orig)) = build_eval_args_for_row(k, row) else {
                            continue;
                        };
                        let want = ref_outs[vi].split('|').next().unwrap_or("");
                        let mut bufs_opt = bufs_orig.clone();
                        if orig_eval_ok {
                            match cur_fn.eval(&s_args, &mut bufs_orig) {
                                Ok(out) => {
                                    if let Some(got) = format_eval_output(k.ret_ty, &out) {
                                        orig_checked = true;
                                        if got != want {
                                            orig_eval_ok = false;
                                            orig_eval_status = "mismatch";
                                            let p = dump_repro(
                                                "orig_eval_parity",
                                                k,
                                                &format!(
                                                    "vec={vi} rustc_o3={want} orig_eval={got}"
                                                ),
                                            );
                                            bugs.push(format!(
                                                "orig_eval 0-ULP mismatch on {} vec={vi}: want={want} got={got} repro={}",
                                                k.fn_name,
                                                p.display()
                                            ));
                                        }
                                    }
                                }
                                Err(_) => {
                                    orig_eval_ok = false;
                                    orig_eval_status = "eval_err";
                                }
                            }
                        }
                        if opt_eval_ok {
                            match bundle.opt.optimized.func.eval(&s_args, &mut bufs_opt) {
                                Ok(out) => {
                                    if let Some(got) = format_eval_output(k.ret_ty, &out) {
                                        opt_checked = true;
                                        if got != want {
                                            opt_eval_ok = false;
                                            opt_eval_status = "mismatch";
                                            let p = dump_repro(
                                                "opt_eval_parity",
                                                k,
                                                &format!("vec={vi} rustc_o3={want} opt_eval={got}"),
                                            );
                                            bugs.push(format!(
                                                "opt_eval 0-ULP mismatch on {} vec={vi}: want={want} got={got} repro={}",
                                                k.fn_name,
                                                p.display()
                                            ));
                                        }
                                    }
                                }
                                Err(_) => {
                                    opt_eval_ok = false;
                                    opt_eval_status = "eval_err";
                                }
                            }
                        }
                    }
                    if orig_checked && orig_eval_ok {
                        orig_eval_status = "pass";
                    }
                    if opt_checked && opt_eval_ok {
                        opt_eval_status = "pass";
                    }
                }
            }

            // 5-Way Way 3: ET_EXEC parity vs rustc -O3 on all 32 vectors when supported
            let mut exec_ok = true;
            let mut exec_checked = false;
            if !has_mut_slice && k.ret_ty != RetTy::F64 {
                if let Some(ref_outs) = ref_map.get(&k.fn_name) {
                    for (vi, row) in vecs.iter().enumerate() {
                        let Some((spec, _)) = build_exec_spec_for_row(k, row) else {
                            continue;
                        };
                        let Ok(exec) = compile_x86_64_exec(&bundle.lowered, &spec) else {
                            exec_ok = false;
                            break;
                        };
                        let Ok((stdout, _)) =
                            run_elf_exec_atomic(&format!("fuzz_{}_{vi}", k.idx), &exec.elf_bytes)
                        else {
                            exec_ok = false;
                            break;
                        };
                        if let Some(got) = format_exec_stdout(k.ret_ty, &stdout) {
                            exec_checked = true;
                            let want = ref_outs[vi].split('|').next().unwrap_or("");
                            if got != want {
                                let p = dump_repro(
                                    "et_exec_parity",
                                    k,
                                    &format!("vec={vi} rustc_o3={want} zero_et_exec={got}"),
                                );
                                bugs.push(format!(
                                    "ET_EXEC 0-ULP mismatch on {} vec={vi}: want={want} got={got} repro={}",
                                    k.fn_name,
                                    p.display()
                                ));
                                exec_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if exec_checked {
                et_exec_checked_count += 1;
                if exec_ok {
                    et_exec_passed_count += 1;
                }
            }

            // 5-Way Way 4 & Way 5: Witness Bisimulation AND Byte TV
            let c = x86_obj(&bundle).clone();
            let ir = &bundle.opt.optimized.func;
            let witness_built = emit_untrusted_witness(ir, &bundle.lowered, &c.witness);
            let witness_trace = witness_built
                .as_ref()
                .map(summarize_witness_trace)
                .unwrap_or_else(|e| format!("emit_err:{e}"));
            let w_res = witness_built
                .and_then(|w| verify_with_witness(ir, &c.elf_bytes, &w, Z3_TIMEOUT_MS));
            let mut byte_bundle = bundle.clone();
            let byte_res = verify_x86_bundle_bytes(&mut byte_bundle, Z3_TIMEOUT_MS);

            let byte_label = match &byte_res {
                Ok(_) => "UNSAT".to_owned(),
                Err(e) => format!("ERR({e})"),
            };
            let w_label = match &w_res {
                Ok(r) => match &r.verdict {
                    TvVerdict::ProvenEquivalent => "UNSAT".to_owned(),
                    TvVerdict::Counterexample(_) => "COUNTEREXAMPLE".to_owned(),
                    TvVerdict::Unknown(u) => format!("UNKNOWN({u})"),
                },
                Err(e) => format!("ERR({e})"),
            };
            let interesting = matches!(w_res, Ok(ref r) if !matches!(r.verdict, TvVerdict::ProvenEquivalent))
                || !exec_ok
                || !orig_eval_ok
                || !opt_eval_ok
                || k.fn_name.contains("loop_theta_14")
                || k.fn_name.contains("loop_theta_17")
                || k.fn_name.contains("gamma_tup_18")
                || k.fn_name.contains("gamma_tup_21");
            if interesting {
                eprintln!(
                    "[A2-K5WAY] {} ({}) orig_eval={} opt_eval={} et_exec={}:{} witness_bisim={} byte_tv={}",
                    k.fn_name,
                    k.family.tag(),
                    orig_eval_status,
                    opt_eval_status,
                    if exec_checked { "checked" } else { "skip" },
                    exec_ok,
                    w_label,
                    byte_label
                );
            }

            match &w_res {
                Ok(rec) => match &rec.verdict {
                    TvVerdict::ProvenEquivalent => {
                        witness_proven += 1;
                        proven_bundles.push((k.clone(), bundle, true));
                    }
                    TvVerdict::Counterexample(model) => {
                        let byte_cex = matches!(&byte_res, Err(e) if e.contains("counterexample"));
                        let class = if !exec_ok || !opt_eval_ok || byte_cex {
                            "H1_REAL_CODEGEN_OR_OPT_BUG"
                        } else if byte_res.is_ok() {
                            "H2_FALSE_WITNESS_CUTPOINT_CEX_BYTE_UNSAT"
                        } else {
                            "H2_FALSE_WITNESS_CUTPOINT_CEX_BYTE_UNSUPPORTED"
                        };
                        let p = dump_repro(
                            "witness_cex",
                            k,
                            &format!(
                                "class={class} orig_eval={orig_eval_status} opt_eval={opt_eval_status} exec_checked={exec_checked} exec_ok={exec_ok} byte_tv={byte_label}\nwitness={witness_trace}\nmodel={model}"
                            ),
                        );
                        eprintln!(
                            "[A2-CEX-DETAIL] {} class={} repro={}\n  witness: {}\n  model: {}",
                            k.fn_name,
                            class,
                            p.display(),
                            witness_trace,
                            model.replace('\n', " | ")
                        );
                        bugs.push(format!(
                            "witness_bisim Counterexample ({class}) on {} (byte_tv={byte_label}, exec_ok={exec_ok}) repro={}",
                            k.fn_name,
                            p.display()
                        ));
                    }
                    TvVerdict::Unknown(_) => {
                        if byte_res.is_ok() {
                            byte_proven += 1;
                            proven_bundles.push((k.clone(), bundle, false));
                        }
                    }
                },
                Err(TvError::Z3Protocol(msg)) => {
                    let p = dump_repro("z3_protocol", k, msg);
                    bugs.push(format!(
                        "Z3Protocol in witness_bisim on {}: {msg} repro={}",
                        k.fn_name,
                        p.display()
                    ));
                }
                Err(TvError::InvalidIr(msg)) => {
                    let p = dump_repro("invalid_ir", k, msg);
                    bugs.push(format!(
                        "InvalidIr in witness_bisim on {}: {msg} repro={}",
                        k.fn_name,
                        p.display()
                    ));
                }
                Err(TvError::UnsupportedIr(_) | TvError::LoweringStructure(_)) => {
                    if byte_res.is_ok() {
                        byte_proven += 1;
                        proven_bundles.push((k.clone(), bundle, false));
                    }
                }
                Err(TvError::Z3Unavailable(msg)) => {
                    bugs.push(format!("Z3Unavailable on {}: {msg}", k.fn_name));
                }
            }
        }));

        if let Err(payload) = res {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".to_owned());
            let p = dump_repro("panic", k, &msg);
            bugs.push(format!(
                "PANIC compiling/verifying {}: {msg} repro={}",
                k.fn_name,
                p.display()
            ));
        }
    }

    eprintln!(
        "[A2-PER-KERNEL] total={} compiled={} skipped_host={} skipped_prep={} skipped_compile={} skipped_spill={} et_exec_checked={} et_exec_passed={} proven={} witness_bisim={} byte_tv={} bugs={}",
        kernels.len(),
        compiled_count,
        skipped_host,
        skipped_mir_or_opt,
        skipped_compile_err,
        skipped_hot_spills,
        et_exec_checked_count,
        et_exec_passed_count,
        proven_bundles.len(),
        witness_proven,
        byte_proven,
        bugs.len()
    );

    // Counterfactual mutation kill: pick a random proven kernel via SplitMix64,
    // flip 1 byte of .text, and verify TvVerdict::Counterexample is triggered.
    let mut mut_rng = SplitMix64::new(BATCH_SEED ^ 0x1337_BEEF);
    let start_idx = mut_rng.gen_range(proven_bundles.len().max(1));
    let mut mutation_killed = false;
    let mut mut_info = String::new();
    for off in 0..proven_bundles.len() {
        let (k, bundle, used_witness) = &proven_bundles[(start_idx + off) % proven_bundles.len()];
        let c = x86_obj(bundle);
        let ir = &bundle.opt.optimized.func;
        for pos in 0..c.witness.layout.code_len.min(c.code_bytes.len()) {
            let orig = c.code_bytes[pos];
            if (0x40..=0x4f).contains(&orig) {
                continue;
            }
            for delta in [0x01u8, 0x08, 0x10] {
                let Ok(mut_elf) = patch_elf64_rel_text_byte(&c.elf_bytes, pos, orig, orig ^ delta)
                else {
                    continue;
                };
                if *used_witness {
                    let Ok(w) = emit_untrusted_witness(ir, &bundle.lowered, &c.witness) else {
                        continue;
                    };
                    if let Ok(rec) = verify_with_witness(ir, &mut_elf, &w, Z3_TIMEOUT_MS) {
                        assert_ne!(
                            rec.verdict,
                            TvVerdict::ProvenEquivalent,
                            "mutated .text must not prove on {}",
                            k.fn_name
                        );
                        if matches!(rec.verdict, TvVerdict::Counterexample(_)) {
                            mutation_killed = true;
                            mut_info = format!(
                                "kernel={} mode=witness_bisim pos=0x{pos:x} orig=0x{orig:02x} delta=0x{delta:02x}",
                                k.fn_name
                            );
                            break;
                        }
                    }
                } else {
                    let mut mb = bundle.clone();
                    if let CertifiedArtifact::X86Object(mc) = &mut mb.artifact {
                        mc.code_bytes[pos] = orig ^ delta;
                        mc.elf_bytes = mut_elf;
                    }
                    if let Err(err) = verify_x86_bundle_bytes(&mut mb, Z3_TIMEOUT_MS)
                        && err.contains("counterexample")
                    {
                        mutation_killed = true;
                        mut_info = format!(
                            "kernel={} mode=byte_tv pos=0x{pos:x} orig=0x{orig:02x} delta=0x{delta:02x}",
                            k.fn_name
                        );
                        break;
                    }
                }
            }
            if mutation_killed {
                break;
            }
        }
        if mutation_killed {
            break;
        }
    }
    eprintln!("[A2-MUTATION-KILL] killed={mutation_killed} {mut_info}");
    assert!(
        mutation_killed,
        "1-byte .text mutation must trigger TvVerdict::Counterexample"
    );
    assert!(
        proven_bundles.len() >= 15,
        "expected >= 15 proven kernels, got {} (witness={witness_proven}, byte={byte_proven})",
        proven_bundles.len()
    );
    assert!(
        bugs.is_empty(),
        "real compiler/TV bugs found:\n{}",
        bugs.join("\n")
    );
}

#[test]
fn law3_fuzzer_batch_coverage_and_hygiene() {
    let kernels = generate_kernel_batch(BATCH_SEED);
    assert!(kernels.len() >= 40);
    let families: BTreeSet<KernelFamily> = kernels.iter().map(|k| k.family).collect();
    assert_eq!(families.len(), NUM_FAMILIES, "all 8 families covered");
    assert!(
        kernels
            .iter()
            .any(|k| { k.params.iter().filter(|(_, t)| !t.is_slice()).count() > 6 }),
        "must cover > 6 GPR stack-passed params"
    );
    assert!(
        kernels
            .iter()
            .any(|k| k.params.iter().any(|(_, t)| *t == ParamTy::F32))
            && kernels
                .iter()
                .any(|k| k.params.iter().any(|(_, t)| *t == ParamTy::F64)),
        "must cover both f32 and f64"
    );
    for k in &kernels {
        let src = format_standalone_kernel_src(k);
        assert!(src.is_ascii(), "generated source must be 7-bit ASCII");
        assert!(
            !src.contains(".clamp("),
            "generated source must not contain .clamp("
        );
    }
}
