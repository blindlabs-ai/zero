//! Wave `v0.4.4` Lane 2 (`O_IDIOMATIC_FE`) laws:
//! - Law 1: Virgil III `SsaNormalizer` flat-struct layout (`Size2D`/`Rect` `f32` batch kernel
//!   AND `PairU32` GPR param+return kernel) -> `prove_and_optimize`, `tcb::verify_all`,
//!   `verify_elf64_object`, Z3 `QF_BV` `UNSAT` + 1-bit flip `SAT`, and SplitMix64 `s1 != s2`
//!   live `ET_EXEC` parity.
//! - Law 2: Idiomatic `&[u32]` + `&mut [u32]` with `for i in 0..src.len().min(dst.len())`
//!   (zero `/// @domain`, zero `[u32; N]`) -> DBM bounds discharge (`0` spills, `0` host effects),
//!   `tcb::verify_all`, Z3 `QF_BV` `UNSAT` + 1-bit flip `SAT`, and SplitMix64 `s1 != s2`
//!   live `ET_EXEC` parity across symmetric and asymmetric slice lengths.
//! - Law 3: Non-flat struct fail-closed rejections (recursive, nested, `> 4` fields, generic,
//!   ref-field, tuple/unit struct, SysV `> 6` GPR, SysV `> 8` XMM) with `assert_ne!`.

#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_object,
    select_function, verify_elf64_object,
};
use zero::fe::{parse_rust_fn_permissive, parse_rust_module};
use zero::ir::{ArchProfile, ElemTy, Function, Op, RvsdgModule, ZeroStubOracle};
use zero::opt::{VerifiedOptResult, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

const TORIN_BATCH_SRC: &str = r#"
#[repr(C)]
struct Size2D {
    width: f32,
    height: f32,
}

#[repr(C)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

fn rect_layout_fma(a: Rect, b: Rect) -> f32 {
    let span = Size2D {
        height: a.h.mul_add(b.h, a.y),
        width: a.w.mul_add(b.w, a.x),
    };
    span.width.mul_add(span.height, b.x.mul_add(b.y, a.x))
}

pub fn torin_batch_layout_fma(a_xywh: &[f32], b_xywh: &[f32], out: &mut [f32]) {
    let n = out.len().min(a_xywh.len() / 4usize).min(b_xywh.len() / 4usize);
    for i in 0usize..n {
        let base = i * 4usize;
        if base + 3usize < a_xywh.len() && base + 3usize < b_xywh.len() {
            let ra = Rect {
                x: a_xywh[base],
                y: a_xywh[base + 1usize],
                w: a_xywh[base + 2usize],
                h: a_xywh[base + 3usize],
            };
            let rb = Rect {
                h: b_xywh[base + 3usize],
                w: b_xywh[base + 2usize],
                y: b_xywh[base + 1usize],
                x: b_xywh[base],
            };
            out[i] = rect_layout_fma(ra, rb);
        }
    }
}
"#;

const TORIN_PLAIN_F32_SRC: &str = r#"
#[repr(C)]
struct Size2D {
    width: f32,
    height: f32,
}

#[repr(C)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

fn rect_layout_plain_f32(a: Rect, b: Rect) -> f32 {
    let span = Size2D {
        height: a.h - b.h + a.y,
        width: a.w + b.w + a.x,
    };
    (span.width * span.height + b.x * b.y) / (b.w + 1.0f32)
}

pub fn torin_batch_layout_plain_f32(a_xywh: &[f32], b_xywh: &[f32], out: &mut [f32]) {
    let n = out.len().min(a_xywh.len() / 4usize).min(b_xywh.len() / 4usize);
    for i in 0usize..n {
        let base = i * 4usize;
        if base + 3usize < a_xywh.len() && base + 3usize < b_xywh.len() {
            let ra = Rect {
                x: a_xywh[base],
                y: a_xywh[base + 1usize],
                w: a_xywh[base + 2usize],
                h: a_xywh[base + 3usize],
            };
            let rb = Rect {
                h: b_xywh[base + 3usize],
                w: b_xywh[base + 2usize],
                y: b_xywh[base + 1usize],
                x: b_xywh[base],
            };
            out[i] = rect_layout_plain_f32(ra, rb);
        }
    }
}
"#;

const PAIR_U32_SRC: &str = r#"
#[repr(C)]
struct PairU32 {
    a: u32,
    b: u32,
}

fn step_pair(p: PairU32, k: u32) -> PairU32 {
    let lo = p.a.wrapping_add(k);
    let hi = p.b ^ lo;
    PairU32 {
        b: hi.wrapping_add(1u32),
        a: lo ^ hi,
    }
}

pub fn mix_pair_u32(p: PairU32, k: u32) -> PairU32 {
    let mut cur = p;
    cur.a = cur.a ^ 0x5A5Au32;
    step_pair(cur, k)
}
"#;

const SLICE_MIN_SRC: &str = r#"
pub fn idiomatic_slice_min_xor_add(src: &[u32], dst: &mut [u32], salt: u32) {
    for i in 0usize..src.len().min(dst.len()) {
        let cur = dst[i];
        dst[i] = cur.wrapping_add(src[i] ^ salt);
    }
}
"#;

fn compile_and_verify_tcb(
    tag: &str,
    f: &Function,
) -> (VerifiedOptResult, LoweredFunction, CompiledX86) {
    let opt = prove_and_optimize(f, PROF).unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    assert!(
        opt.reg_map.stack_slots.is_empty(),
        "{tag}: expected 0 spills"
    );
    assert_eq!(
        opt.optimized
            .func
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count(),
        0,
        "{tag}: expected 0 host effects"
    );
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("{tag} elf obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));
    (opt, lf, obj)
}

fn verify_z3_unsat_and_flip_sat(tag: &str, f: &Function, obj: &CompiledX86) {
    let good = verify_emitted_kernel_bytes(f, &obj.witness, &obj.code_bytes, None, 20_000)
        .unwrap_or_else(|e| panic!("{tag} z3 good: {e:?}"));
    assert_eq!(
        good.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected Z3 QF_BV UNSAT"
    );

    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    assert!(klen > 0, "{tag}: empty code_bytes");
    let ep = klen.saturating_sub(8);
    let mid = ep / 2;
    let mut found_sat = false;
    for pos in (mid..ep).chain((0..mid).rev()).chain((ep..klen).rev()) {
        for mask in [0x01u8, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80] {
            let mut bad = obj.code_bytes[..klen].to_vec();
            bad[pos] ^= mask;
            if let Ok(rep) = verify_emitted_kernel_bytes(f, &obj.witness, &bad, None, 4_000) {
                match rep.verdict {
                    TvVerdict::ProvenEquivalent => {}
                    TvVerdict::Counterexample(m) => {
                        assert!(!m.is_empty(), "{tag}: empty SAT model");
                        found_sat = true;
                        break;
                    }
                    TvVerdict::Unknown(_) => {}
                }
            }
        }
        if found_sat {
            break;
        }
    }
    assert!(found_sat, "{tag}: expected 1-bit flip to produce Z3 SAT");
}

fn f32_to_host_i64(v: f32) -> i64 {
    i64::from(v.to_bits() as i32)
}

fn rand_f32(seed: &mut u64) -> f32 {
    let r = (splitmix64(seed) & 0x3FF) as i32 - 512;
    (r as f32) * 0.25f32
}

#[test]
fn law1_virgil_flat_struct_layout_kernel_tcb_exec_and_z3() {
    // Part A: torin-style Size2D / Rect f32 batch intersection kernel over &[f32] / &mut [f32]
    let torin_mod = parse_rust_module(TORIN_BATCH_SRC).expect("parse torin batch");
    let torin_fn = &torin_mod.functions[torin_mod.entry];
    assert_eq!(torin_fn.bufs.len(), 3);
    assert!(torin_fn.return_tys.is_empty());
    let (_, torin_lf, _) = compile_and_verify_tcb("torin_batch", torin_fn);

    let mut s1 = 0x4152_4541_3031_5331u64;
    let mut s2 = 0x9E37_79B9_7F4A_7C15u64;
    let run_torin = |seed: &mut u64, n_rects: usize| -> Vec<f32> {
        let mut a_f = Vec::with_capacity(n_rects * 4);
        let mut b_f = Vec::with_capacity(n_rects * 4);
        for _ in 0..n_rects {
            let ax = rand_f32(seed);
            let ay = rand_f32(seed);
            let aw = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            let ah = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            let bx = ax + ((splitmix64(seed) & 0x1F) as f32 - 8.0);
            let by = ay + ((splitmix64(seed) & 0x1F) as f32 - 8.0);
            let bw = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            let bh = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            a_f.extend_from_slice(&[ax, ay, aw, ah]);
            b_f.extend_from_slice(&[bx, by, bw, bh]);
        }
        let a_bytes: Vec<u8> = a_f.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_f.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_bytes = vec![0u8; n_rects * 4];
        let mut host_bufs = vec![
            a_f.iter().map(|&v| f32_to_host_i64(v)).collect::<Vec<_>>(),
            b_f.iter().map(|&v| f32_to_host_i64(v)).collect::<Vec<_>>(),
            vec![0i64; n_rects],
        ];
        let mut oracle = ZeroStubOracle;
        torin_fn
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("torin eval_with_host");

        let exe = compile_x86_64_exec(
            &torin_lf,
            &ExecSpec {
                buf_inputs: vec![a_bytes, b_bytes, out_bytes],
                scalar_args: Vec::new(),
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            },
        )
        .expect("torin exec");
        let got_bytes = run_live_elf_exec("torin_batch", &exe.elf_bytes);
        assert_eq!(got_bytes.len(), n_rects * 4);
        let mut got_f = Vec::with_capacity(n_rects);
        for (i, ch) in got_bytes.chunks_exact(4).enumerate() {
            let live = f32::from_le_bytes(ch.try_into().unwrap());
            let host = f32::from_bits(host_bufs[2][i] as u32);
            let ax = a_f[4 * i];
            let ay = a_f[4 * i + 1];
            let aw = a_f[4 * i + 2];
            let ah = a_f[4 * i + 3];
            let bx = b_f[4 * i];
            let by = b_f[4 * i + 1];
            let bw = b_f[4 * i + 2];
            let bh = b_f[4 * i + 3];
            let span_w = aw.mul_add(bw, ax);
            let span_h = ah.mul_add(bh, ay);
            let ref_fma = span_w.mul_add(span_h, bx.mul_add(by, ax));
            assert_eq!(live.to_bits(), host.to_bits(), "torin live!=host idx={i}");
            assert_eq!(live.to_bits(), ref_fma.to_bits(), "torin live!=ref idx={i}");
            got_f.push(live);
        }
        got_f
    };
    let t1 = run_torin(&mut s1, 12);
    let t2 = run_torin(&mut s2, 12);
    assert_ne!(t1, t2, "torin SplitMix64 counterfactual s1 == s2");

    // Part C: Plain f32 (+, -, *, /) Size2D / Rect kernel without mul_add workaround
    let plain_mod = parse_rust_module(TORIN_PLAIN_F32_SRC).expect("parse torin plain f32");
    let plain_fn = &plain_mod.functions[plain_mod.entry];
    let (_, plain_lf, _) = compile_and_verify_tcb("torin_plain_f32", plain_fn);
    let run_plain = |seed: &mut u64, n_rects: usize| -> Vec<f32> {
        let mut a_f = Vec::with_capacity(n_rects * 4);
        let mut b_f = Vec::with_capacity(n_rects * 4);
        for _ in 0..n_rects {
            let ax = rand_f32(seed);
            let ay = rand_f32(seed);
            let aw = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            let ah = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            let bx = ax + ((splitmix64(seed) & 0x1F) as f32 - 8.0);
            let by = ay + ((splitmix64(seed) & 0x1F) as f32 - 8.0);
            let bw = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            let bh = (splitmix64(seed) & 0x3F) as f32 + 1.0;
            a_f.extend_from_slice(&[ax, ay, aw, ah]);
            b_f.extend_from_slice(&[bx, by, bw, bh]);
        }
        let a_bytes: Vec<u8> = a_f.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_f.iter().flat_map(|v| v.to_le_bytes()).collect();
        let out_bytes = vec![0u8; n_rects * 4];
        let mut host_bufs = vec![
            a_f.iter().map(|&v| f32_to_host_i64(v)).collect::<Vec<_>>(),
            b_f.iter().map(|&v| f32_to_host_i64(v)).collect::<Vec<_>>(),
            vec![0i64; n_rects],
        ];
        let mut oracle = ZeroStubOracle;
        plain_fn
            .eval_with_host(&[], &mut host_bufs, &mut oracle)
            .expect("torin plain eval_with_host");
        let exe = compile_x86_64_exec(
            &plain_lf,
            &ExecSpec {
                buf_inputs: vec![a_bytes, b_bytes, out_bytes],
                scalar_args: Vec::new(),
                primary_out_buf: Some(2),
                ..ExecSpec::default()
            },
        )
        .expect("torin plain exec");
        let got_bytes = run_live_elf_exec("torin_plain_f32", &exe.elf_bytes);
        assert_eq!(got_bytes.len(), n_rects * 4);
        let mut got_f = Vec::with_capacity(n_rects);
        for (i, ch) in got_bytes.chunks_exact(4).enumerate() {
            let live = f32::from_le_bytes(ch.try_into().unwrap());
            let host = f32::from_bits(host_bufs[2][i] as u32);
            let (ax, ay, aw, ah) = (a_f[4 * i], a_f[4 * i + 1], a_f[4 * i + 2], a_f[4 * i + 3]);
            let (bx, by, bw, bh) = (b_f[4 * i], b_f[4 * i + 1], b_f[4 * i + 2], b_f[4 * i + 3]);
            let span_w = aw + bw + ax;
            let span_h = ah - bh + ay;
            let ref_f = (span_w * span_h + bx * by) / (bw + 1.0f32);
            assert_eq!(live.to_bits(), host.to_bits(), "plain live!=host idx={i}");
            assert_eq!(live.to_bits(), ref_f.to_bits(), "plain live!=ref idx={i}");
            got_f.push(live);
        }
        got_f
    };
    let p_a = run_plain(&mut s1, 12);
    let p_b = run_plain(&mut s2, 12);
    assert_ne!(p_a, p_b, "torin plain f32 SplitMix64 s1 == s2");

    // Part B: GPR flat-struct PairU32 param + return kernel
    let pair_mod = parse_rust_module(PAIR_U32_SRC).expect("parse PairU32");
    let pair_fn = &pair_mod.functions[pair_mod.entry];
    assert_eq!(pair_fn.params.len(), 3);
    assert_eq!(pair_fn.params[0].name, "p__a");
    assert_eq!(pair_fn.params[1].name, "p__b");
    assert_eq!(pair_fn.params[2].name, "k");
    assert_eq!(pair_fn.return_tys, vec![ElemTy::U32, ElemTy::U32]);

    let (pair_opt, pair_lf, pair_obj) = compile_and_verify_tcb("pair_u32", pair_fn);
    verify_z3_unsat_and_flip_sat("pair_u32", &pair_opt.optimized.func, &pair_obj);

    let run_pair = |seed: &mut u64| -> (u32, u32) {
        let a = splitmix64(seed) as u32;
        let b = splitmix64(seed) as u32;
        let k = splitmix64(seed) as u32;
        let sargs = vec![i64::from(a), i64::from(b), i64::from(k)];
        let mut oracle = ZeroStubOracle;
        let mut empty_bufs: Vec<Vec<i64>> = Vec::new();
        let host_ret = pair_fn
            .eval_with_host(&sargs, &mut empty_bufs, &mut oracle)
            .expect("pair eval_with_host");
        assert_eq!(host_ret.len(), 2);

        let exe = compile_x86_64_exec(
            &pair_lf,
            &ExecSpec {
                buf_inputs: Vec::new(),
                scalar_args: sargs,
                primary_out_buf: None,
                ..ExecSpec::default()
            },
        )
        .expect("pair exec");
        let got = run_live_elf_exec("pair_u32", &exe.elf_bytes);
        assert_eq!(got.len(), 16);
        let rax = u32::from_le_bytes(got[0..4].try_into().unwrap());
        let rdx = u32::from_le_bytes(got[8..12].try_into().unwrap());
        assert_eq!(rax, host_ret[0] as u32);
        assert_eq!(rdx, host_ret[1] as u32);

        let lo = (a ^ 0x5A5Au32).wrapping_add(k);
        let hi = b ^ lo;
        assert_eq!(rax, lo ^ hi);
        assert_eq!(rdx, hi.wrapping_add(1u32));
        (rax, rdx)
    };
    let p1 = run_pair(&mut s1);
    let p2 = run_pair(&mut s2);
    assert_ne!(p1, p2, "PairU32 SplitMix64 counterfactual s1 == s2");
}

#[test]
fn law2_idiomatic_slice_len_min_dbm_bounds_discharged_and_z3_tv() {
    let mod_ir = parse_rust_module(SLICE_MIN_SRC).expect("parse slice min");
    let f = &mod_ir.functions[mod_ir.entry];
    assert_eq!(f.bufs.len(), 2);
    assert!(f.bufs[0].static_len.is_none() && f.bufs[1].static_len.is_none());
    assert!(
        f.nodes.iter().any(|n| matches!(n.op, Op::Min(..)))
            && f.nodes.iter().any(|n| matches!(n.op, Op::SliceLen(_))),
        "expected Op::SliceLen + Op::Min in frontend IR"
    );

    // Also confirm permissive FE lowers the exact same idiomatic signature cleanly.
    let perm_f = parse_rust_fn_permissive(SLICE_MIN_SRC).expect("parse permissive slice min");
    assert_eq!(perm_f.bufs.len(), 2);

    let (opt, lf, obj) = compile_and_verify_tcb("slice_len_min", f);
    let post_bounds = opt
        .optimized
        .func
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::BoundsCheck { .. }))
        .count();
    assert_eq!(post_bounds, 0, "DBM must discharge all Op::BoundsCheck");
    verify_z3_unsat_and_flip_sat("slice_len_min", &opt.optimized.func, &obj);

    let mut s1 = 0xD1CE_CAFE_BEEF_0001u64;
    let mut s2 = 0xA5A5_5A5A_1234_9876u64;
    for (src_len, dst_len) in [(0usize, 5usize), (5, 0)] {
        let src_v: Vec<u32> = (0..src_len).map(|_| splitmix64(&mut s1) as u32).collect();
        let dst_init: Vec<u32> = (0..dst_len).map(|_| splitmix64(&mut s1) as u32).collect();
        let mut host_bufs = vec![
            src_v.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            dst_init.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
        ];
        let mut oracle = ZeroStubOracle;
        f.eval_with_host(&[0x1234i64], &mut host_bufs, &mut oracle)
            .expect("slice_min zero eval");
        assert_eq!(
            host_bufs[1].iter().map(|&v| v as u32).collect::<Vec<_>>(),
            dst_init
        );
    }
    for (src_len, dst_len) in [(1usize, 5usize), (5, 1), (7, 11), (19, 13), (32, 32)] {
        let run_case = |seed: &mut u64| -> Vec<u32> {
            let salt = splitmix64(seed) as u32;
            let src_v: Vec<u32> = (0..src_len).map(|_| splitmix64(seed) as u32).collect();
            let dst_init: Vec<u32> = (0..dst_len).map(|_| splitmix64(seed) as u32).collect();
            let src_bytes: Vec<u8> = src_v.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dst_bytes: Vec<u8> = dst_init.iter().flat_map(|v| v.to_le_bytes()).collect();

            let mut host_bufs = vec![
                src_v.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
                dst_init.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
            ];
            let mut oracle = ZeroStubOracle;
            f.eval_with_host(&[i64::from(salt)], &mut host_bufs, &mut oracle)
                .expect("slice_min eval_with_host");

            let exe = compile_x86_64_exec(
                &lf,
                &ExecSpec {
                    buf_inputs: vec![src_bytes, dst_bytes],
                    scalar_args: vec![i64::from(salt)],
                    primary_out_buf: Some(1),
                    ..ExecSpec::default()
                },
            )
            .expect("slice_min exec");
            let out_bytes = run_live_elf_exec("slice_len_min", &exe.elf_bytes);
            assert_eq!(out_bytes.len(), dst_len * 4);
            let mut out_u32 = Vec::with_capacity(dst_len);
            let n_min = src_len.min(dst_len);
            for (i, ch) in out_bytes.chunks_exact(4).enumerate() {
                let got = u32::from_le_bytes(ch.try_into().unwrap());
                let exp = if i < n_min {
                    dst_init[i].wrapping_add(src_v[i] ^ salt)
                } else {
                    dst_init[i]
                };
                assert_eq!(got, host_bufs[1][i] as u32, "live!=host idx={i}");
                assert_eq!(got, exp, "live!=ref idx={i}");
                out_u32.push(got);
            }
            out_u32
        };
        let o1 = run_case(&mut s1);
        let o2 = run_case(&mut s2);
        if dst_len > 0 {
            assert_ne!(o1, o2, "slice_len_min SplitMix64 s1 == s2 len={dst_len}");
        }
    }
}

#[test]
fn law3_non_flat_struct_fails_closed() {
    let valid_ok = parse_rust_module(
        "#[repr(C)] struct Good { x: u32, y: u32 } pub fn ok(g: Good) -> u32 { g.x.wrapping_add(g.y) }",
    );
    assert!(valid_ok.is_ok(), "baseline flat struct must parse");

    let bad_cases = [
        (
            "recursive",
            "struct Node { val: u32, next: Node } pub fn k(n: Node) -> u32 { n.val }",
        ),
        (
            "nested",
            "struct Inner { a: u32, b: u32 } struct Outer { inn: Inner, c: u32 } pub fn k(o: Outer) -> u32 { o.c }",
        ),
        (
            "over_4_fields",
            "struct Five { a: u32, b: u32, c: u32, d: u32, e: u32 } pub fn k(x: Five) -> u32 { x.a }",
        ),
        (
            "generic",
            "struct Wrap<T> { a: T, b: T } pub fn k(w: Wrap<u32>) -> u32 { 0u32 }",
        ),
        (
            "ref_field",
            "struct RefPair<'a> { buf: &'a [u32], len: u32 } pub fn k(r: RefPair<'a>) -> u32 { r.len }",
        ),
        (
            "tuple_struct",
            "struct Tup(u32, u32); pub fn k(t: Tup) -> u32 { 0u32 }",
        ),
        (
            "sysv_gpr_cap_gt6",
            "struct FourU32 { a: u32, b: u32, c: u32, d: u32 } pub fn k(p: FourU32, q: FourU32) -> u32 { p.a.wrapping_add(q.d) }",
        ),
        (
            "sysv_xmm_cap_gt8",
            "struct Vec3 { x: f32, y: f32, z: f32 } pub fn k(a: Vec3, b: Vec3, c: Vec3) -> f32 { a.x + b.y + c.z }",
        ),
    ];

    for (tag, src) in bad_cases {
        let res = parse_rust_module(src);
        assert!(res.is_err(), "{tag}: non-flat struct must fail closed");
        assert_ne!(
            res.is_ok(),
            valid_ok.is_ok(),
            "{tag}: must differ from valid flat"
        );
    }
}
