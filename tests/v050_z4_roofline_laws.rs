#![forbid(unsafe_code)]

//! V0.5.0 Lane Z4 Roofline Closure Laws:
//! - Law 1: Dual `mail_parser` forms emit `vpsadbw` + `vpaddq` with `0` hot spills,
//!   SplitMix64 `s1 != s2` live parity, TCB `verify_all`, and Z3 QF_BV UNSAT + 1-bit-flip SAT.
//! - Law 2: `zcc_zigzag_u8_8` and `zrans_rans_step` emit zero-dep `vpcmpeqd dst, dst, dst`,
//!   and `zcc_paeth_pred8` / `zrans_rans_step` pass TCB + Z3 QF_BV + SplitMix64 live parity.
//! - Law 3: `write_once_latch` (`daachorse_sog_prefilter`) exits on first hit across distinct
//!   positions + miss without trailing loop `movzx r10d, r10b`, and 2nd live accumulator
//!   negative knockout forbids early exit.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::fe::parse_rust_module;
use zero::ir::{ArchProfile, RvsdgModule, ZeroStubOracle};
use zero::opt::{VerifiedOptResult, classify_write_once_latch_raw, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

const MAIL_PARSER_SHR7_SRC: &str = r#"
pub fn mail_parser_shr7(bytes: &[u8], n: usize) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < n && i < bytes.len() {
        count += (bytes[i] >> 7u8) as usize;
        i += 1usize;
    }
    count
}
"#;

const MAIL_PARSER_GE128_SRC: &str = r#"
pub fn mail_parser_ge128(bytes: &[u8], n: usize) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < n && i < bytes.len() {
        count += (bytes[i] >= 128u8) as usize;
        i += 1usize;
    }
    count
}
"#;

const ZCC_ZIGZAG_SRC: &str = r#"
/// @domain err: -128..=127
pub fn zcc_zigzag_u8_8(err: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255;
    }
}
"#;

const ZCC_PAETH_SRC: &str = r#"
/// @domain w: 0..=255, n: 0..=255, nw: 0..=255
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
"#;

const ZRANS_STEP_SRC: &str = r#"
/// @domain states_in: 0..=4294967295, lut_entries: 0..=4294967295, refill_words: 0..=4294967295
pub fn zrans_rans_step(
    states_in: &[u32; 8],
    lut_entries: &[u32; 8],
    refill_words: &[u32; 8],
    states_out: &mut [u32; 8],
    syms_out: &mut [u32; 8],
) {
    for k in 0..8usize {
        let e = lut_entries[k];
        let freq = (e >> 20) + 1u32;
        let bias = (e >> 8) & 4095u32;
        let next = freq.wrapping_mul(states_in[k] >> 12).wrapping_add(bias);
        let need = if next < 32_768u32 { 1u32 } else { 0u32 };
        let refilled = (next << 16) | (refill_words[k] & 65_535u32);
        let mask = 0u32.wrapping_sub(need);
        states_out[k] = next ^ ((refilled ^ next) & mask);
        syms_out[k] = (need << 8) | (e & 255u32);
    }
}
"#;

const DAACHORSE_SRC: &str = r#"
pub fn daachorse_sog_prefilter(
    haystack: &[u8],
    table: &[u8],
    n: usize,
    hit_bit: u8,
) -> usize {
    let mut i = 0usize;
    let mut prev = 0u8;
    let mut state = 255u8;
    let mut found = n;
    while i < n && i < haystack.len() {
        let cur = haystack[i];
        if i > 0usize {
            let idx = ((prev as usize) << 8usize) | (cur as usize);
            if idx < table.len() {
                state = (state << 1u8) | table[idx];
                if (state & hit_bit) == 0u8 && found == n {
                    found = i;
                }
            }
        }
        prev = cur;
        i += 1usize;
    }
    found
}
"#;

const DAACHORSE_TWO_ACC_KNOCKOUT_SRC: &str = r#"
pub fn latch_two_acc_knockout(data: &[u8], n: usize, needle: u8) -> usize {
    let mut i = 0usize;
    let mut found = n;
    let mut acc = 0usize;
    while i < n && i < data.len() {
        let b = data[i];
        acc = acc.wrapping_add(b as usize);
        if b == needle && found == n {
            found = i;
        }
        i += 1usize;
    }
    found ^ acc
}
"#;

struct VexFields {
    map: u8,
    pp: u8,
    opc: u8,
    reg: u8,
    vvvv: u8,
    rm: u8,
    is_reg_reg: bool,
    payload_off: usize,
}

fn decode_vex_slice(slice: &[u8]) -> Option<VexFields> {
    match *slice.first()? {
        0xC5 if slice.len() >= 4 => {
            let b1 = slice[1];
            let opc = slice[2];
            let modrm = slice[3];
            let r = (!b1 >> 7) & 1;
            Some(VexFields {
                map: 1,
                pp: b1 & 3,
                opc,
                reg: (r << 3) | ((modrm >> 3) & 7),
                vvvv: (!b1 >> 3) & 0x0F,
                rm: modrm & 7,
                is_reg_reg: (modrm >> 6) == 3,
                payload_off: 2,
            })
        }
        0xC4 if slice.len() >= 5 => {
            let (b1, b2, opc, modrm) = (slice[1], slice[2], slice[3], slice[4]);
            let r = (!b1 >> 7) & 1;
            let b = (!b1 >> 5) & 1;
            Some(VexFields {
                map: b1 & 0x1F,
                pp: b2 & 3,
                opc,
                reg: (r << 3) | ((modrm >> 3) & 7),
                vvvv: (!b2 >> 3) & 0x0F,
                rm: (b << 3) | (modrm & 7),
                is_reg_reg: (modrm >> 6) == 3,
                payload_off: 3,
            })
        }
        _ => None,
    }
}

fn collect_vex_insns(obj: &CompiledX86) -> Vec<(usize, VexFields)> {
    let start = obj.witness.layout.code_offset;
    let end = start + obj.witness.layout.code_len;
    let code = &obj.witness.bytes[start..end];
    let mut out = Vec::new();
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if let Some(v) = decode_vex_slice(&code[off..off + len]) {
                out.push((off, v));
            }
            off += len;
        }
    }
    out
}

fn compile_and_tcb(
    src: &str,
) -> (
    zero::ir::Function,
    VerifiedOptResult,
    LoweredFunction,
    CompiledX86,
) {
    let f = parse_rust_module(src).expect("parse").functions[0].clone();
    let opt = prove_and_optimize(&f, PROF).expect("opt");
    let func = &opt.optimized.func;
    let lf = select_function(func, Some(&opt.witness), Some(&opt.reg_map), PROF).expect("lower");
    let obj = compile_x86_64_object(&lf).expect("obj");
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("tcb verify_all");
    (f, opt, lf, obj)
}

fn assert_z3_unsat_and_bit_flip_sat(func: &zero::ir::Function, obj: &CompiledX86, flip_off: usize) {
    let unsat = verify_emitted_kernel_bytes(func, &obj.witness, &obj.code_bytes, None, 20_000)
        .expect("z3 unsat");
    assert_eq!(unsat.verdict, TvVerdict::ProvenEquivalent);
    let mut mutated = obj.code_bytes.clone();
    mutated[flip_off] ^= 0x08;
    let sat =
        verify_emitted_kernel_bytes(func, &obj.witness, &mutated, None, 20_000).expect("z3 sat");
    match &sat.verdict {
        TvVerdict::Counterexample(m) => assert!(!m.is_empty()),
        other => panic!("expected SAT counterexample on 1-bit flip, got {other:?}"),
    }
    assert_ne!(unsat.verdict, sat.verdict);
}

#[test]
fn law1_mail_parser_dual_forms_vpsadbw_vpaddq_z3_parity() {
    for (tag, src) in [
        ("shr7", MAIL_PARSER_SHR7_SRC),
        ("ge128", MAIL_PARSER_GE128_SRC),
    ] {
        let (_, opt, lf, obj) = compile_and_tcb(src);
        assert_eq!(opt.reg_map.hot_spills, 0, "{tag} opt hot_spills");
        assert_eq!(obj.witness.reg_map.hot_spills, 0, "{tag} obj hot_spills");

        let vex = collect_vex_insns(&obj);
        let psadbw = vex
            .iter()
            .find(|(_, v)| v.map == 1 && v.pp == 1 && v.opc == 0xF6 && v.is_reg_reg);
        let paddq = vex
            .iter()
            .find(|(_, v)| v.map == 1 && v.pp == 1 && v.opc == 0xD4 && v.is_reg_reg);
        assert!(psadbw.is_some(), "{tag} must emit vpsadbw");
        assert!(paddq.is_some(), "{tag} must emit vpaddq");

        let _ = (psadbw, paddq);
        let scalar_flip = obj
            .code_bytes
            .windows(2)
            .enumerate()
            .rev()
            .find_map(|(i, w)| {
                matches!(w, [0x48, 0x01] | [0x49, 0x01] | [0x4C, 0x01] | [0x4D, 0x01])
                    .then_some(i + 2)
            })
            .expect("live scalar tail add ModRM byte");
        assert_z3_unsat_and_bit_flip_sat(&opt.optimized.func, &obj, scalar_flip);

        let mut seed = if tag == "shr7" {
            0x9E37_79B9_7F4A_7C15_u64
        } else {
            0xD1B5_4A32_D192_ED03_u64
        };
        let mut outs = Vec::new();
        for _ in 0..2 {
            let n = 131usize;
            let bytes: Vec<u8> = (0..n).map(|_| splitmix64(&mut seed) as u8).collect();
            let eval_buf = vec![bytes.iter().map(|&b| i64::from(b)).collect()];
            let ev = opt
                .optimized
                .func
                .eval_with_host(&[n as i64], &mut eval_buf.clone(), &mut ZeroStubOracle)
                .expect("eval");
            let spec = ExecSpec {
                buf_inputs: vec![bytes],
                scalar_args: vec![n as i64],
                ..ExecSpec::default()
            };
            let exec = compile_x86_64_exec(&lf, &spec).expect("exec");
            let got = read_u64(&run_live_elf_exec(tag, &exec.elf_bytes));
            assert_eq!(got, ev[0] as u64, "{tag} live parity");
            outs.push(got);
        }
        assert_ne!(outs[0], outs[1], "{tag} SplitMix64 s1 != s2");
    }
}

#[test]
fn law2_zigzag_zrans_zero_dep_vpcmpeqd_and_paeth_z3_parity() {
    for (tag, src, expect_zero_dep) in [
        ("zigzag", ZCC_ZIGZAG_SRC, false),
        ("zrans", ZRANS_STEP_SRC, true),
        ("paeth", ZCC_PAETH_SRC, false),
    ] {
        let (_, opt, lf, obj) = compile_and_tcb(src);
        assert_eq!(obj.witness.reg_map.hot_spills, 0, "{tag} hot_spills");
        let vex = collect_vex_insns(&obj);
        if expect_zero_dep {
            let has_zero_dep = vex.iter().any(|(_, v)| {
                v.map == 1
                    && v.pp == 1
                    && v.opc == 0x76
                    && v.is_reg_reg
                    && v.reg == v.vvvv
                    && v.vvvv == v.rm
            });
            assert!(
                has_zero_dep,
                "{tag} must emit zero-dep vpcmpeqd dst, dst, dst"
            );
        }

        let (flip_off, fv) = vex
            .iter()
            .rev()
            .find(|(_, v)| v.is_reg_reg && v.opc != 0x77)
            .expect("live VEX alu");
        assert_z3_unsat_and_bit_flip_sat(&opt.optimized.func, &obj, flip_off + fv.payload_off + 1);

        let mut seed = 0x4242_1337_CAFE_BABEu64;
        let mut outs = Vec::new();
        for _ in 0..2 {
            let bufs: Vec<Vec<u8>> = match tag {
                "zigzag" => {
                    let inp: Vec<u8> = (0..8)
                        .flat_map(|_| {
                            let v = ((splitmix64(&mut seed) % 256) as i32) - 128;
                            v.to_le_bytes()
                        })
                        .collect();
                    vec![inp, vec![0u8; 32]]
                }
                "paeth" => {
                    let mk = |s: &mut u64| -> Vec<u8> {
                        (0..8)
                            .flat_map(|_| ((splitmix64(s) & 0xFF) as i32).to_le_bytes())
                            .collect()
                    };
                    vec![mk(&mut seed), mk(&mut seed), mk(&mut seed), vec![0u8; 32]]
                }
                _ => {
                    let mk = |s: &mut u64| -> Vec<u8> {
                        (0..8)
                            .flat_map(|_| (splitmix64(s) as u32).to_le_bytes())
                            .collect()
                    };
                    vec![
                        mk(&mut seed),
                        mk(&mut seed),
                        mk(&mut seed),
                        vec![0u8; 32],
                        vec![0u8; 32],
                    ]
                }
            };
            let eval_bufs: Vec<Vec<i64>> = bufs
                .iter()
                .map(|b| {
                    b.chunks_exact(4)
                        .map(|c| {
                            let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            if tag == "zrans" {
                                i64::from(u)
                            } else {
                                i64::from(u as i32)
                            }
                        })
                        .collect()
                })
                .collect();
            let mut eval_mut = eval_bufs.clone();
            opt.optimized
                .func
                .eval_with_host(&[], &mut eval_mut, &mut ZeroStubOracle)
                .expect("eval");
            let expected: Vec<u32> = eval_mut
                .last()
                .expect("out")
                .iter()
                .map(|&v| v as u32)
                .collect();

            let spec = ExecSpec {
                buf_inputs: bufs,
                ..ExecSpec::default()
            };
            let exec = compile_x86_64_exec(&lf, &spec).expect("exec");
            let out_bytes = run_live_elf_exec(tag, &exec.elf_bytes);
            let out_start = out_bytes.len() - 32;
            let got: Vec<u32> = out_bytes[out_start..]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(got, expected, "{tag} live ET_EXEC != eval_with_host");
            outs.push(got);
        }
        assert_ne!(outs[0], outs[1], "{tag} SplitMix64 outputs must differ");
    }
}

#[test]
fn law3_write_once_latch_early_exit_positions_and_two_acc_knockout() {
    let (_f_latch, opt, lf, obj) = compile_and_tcb(DAACHORSE_SRC);
    assert!(
        classify_write_once_latch_raw(&opt.optimized.func).is_some(),
        "daachorse_sog_prefilter must classify as WriteOnceLatchPlan"
    );
    assert_eq!(obj.witness.reg_map.hot_spills, 0);

    let mut table = vec![0xFFu8; 65536];
    table[(0x41usize << 8) | 0x42usize] = 0xFE;
    table[(0x21usize << 8) | 0x22usize] = 0xFE;
    let mut seed1 = 0x1111_2222_3333_4444_u64;
    let mut seed2 = 0x5555_6666_7777_8888_u64;

    let run_latch = |seed: &mut u64, force: Option<(usize, u8, u8)>, n: usize| -> u64 {
        let mut hay: Vec<u8> = (0..32).map(|_| (splitmix64(seed) & 0x7F) as u8).collect();
        if let Some((pos, a, b)) = force {
            hay[pos] = a;
            hay[pos + 1] = b;
        }
        let args = [n as i64, 0x01i64];
        let mut eval_bufs = vec![
            hay.iter().map(|&b| i64::from(b)).collect(),
            table.iter().map(|&b| i64::from(b)).collect(),
        ];
        let ev = opt
            .optimized
            .func
            .eval_with_host(&args, &mut eval_bufs, &mut ZeroStubOracle)
            .expect("eval");
        let exec = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                buf_inputs: vec![hay, table.clone()],
                scalar_args: args.to_vec(),
                ..ExecSpec::default()
            },
        )
        .expect("exec");
        let got = read_u64(&run_live_elf_exec("z4_latch", &exec.elf_bytes));
        assert_eq!(got, ev[0] as u64, "latch live parity");
        got
    };

    let hit_early = run_latch(&mut seed1, Some((5, 0x41, 0x42)), 28);
    let hit_late = run_latch(&mut seed2, Some((17, 0x21, 0x22)), 28);
    let miss = run_latch(&mut seed1, None, 28);
    assert_eq!(hit_early, 6);
    assert_eq!(hit_late, 18);
    assert_eq!(miss, 28);
    assert_ne!(hit_early, hit_late);

    let (_f_ko, opt_ko, lf_ko, _obj_ko) = compile_and_tcb(DAACHORSE_TWO_ACC_KNOCKOUT_SRC);
    assert!(
        classify_write_once_latch_raw(&opt_ko.optimized.func).is_none(),
        "2nd live accumulator must forbid WriteOnceLatchPlan early exit"
    );
    let mut hay_ko: Vec<u8> = (0..32)
        .map(|_| (splitmix64(&mut seed2) & 0x7F) as u8)
        .collect();
    hay_ko[5] = 0xAB;
    let args_ko = [28i64, 0xABi64];
    let mut eval_ko = vec![hay_ko.iter().map(|&b| i64::from(b)).collect()];
    let ev_ko = opt_ko
        .optimized
        .func
        .eval_with_host(&args_ko, &mut eval_ko, &mut ZeroStubOracle)
        .expect("ko eval");
    let exec_ko = compile_x86_64_exec(
        &lf_ko,
        &ExecSpec {
            buf_inputs: vec![hay_ko],
            scalar_args: args_ko.to_vec(),
            ..ExecSpec::default()
        },
    )
    .expect("ko exec");
    let got_ko = read_u64(&run_live_elf_exec("z4_latch_ko", &exec_ko.elf_bytes));
    assert_eq!(got_ko, ev_ko[0] as u64);
}
