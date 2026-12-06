#![forbid(unsafe_code)]

//! V0.5.0 Path A Lane PA2b SIMD Codegen Laws:
//! - `zcc_paeth_pred8`: emits `vblendvps (0x4A)` (`0` `vpblendvb`), passes TCB `verify_all`,
//!   `verify_elf64_object`, SplitMix64 `s1 != s2` live parity, and Z3 `QF_BV` `UNSAT` + 1-bit-flip `SAT`.
//! - `zcc_zigzag_u8_8`: emits `vpand [rip+disp32]` (`const_pool_len > 0`), passes TCB `verify_all`,
//!   `verify_elf64_object`, SplitMix64 `s1 != s2` live parity, and Z3 `QF_BV` `UNSAT` + 1-bit-flip `SAT`
//!   including flipping 1 bit inside the trailing constant pool.
//! - `zrans_rans_step`: emits `vblendvps (0x4A)`, `vpblendw [rdx], 0x55 (0x0E)`, and
//!   `vpand [rip+disp32]` (`const_pool_len > 0`, `0` `vpbroadcast*`), passes TCB `verify_all`,
//!   `verify_elf64_object`, SplitMix64 `s1 != s2` live parity, and Z3 `QF_BV` `UNSAT` + 1-bit-flip `SAT`
//!   including flipping 1 bit inside the trailing constant pool.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use std::process::Command;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredFunction, LoweredOp, compile_x86_64_exec, compile_x86_64_object,
    select_function, verify_elf64_object,
};
use zero::fe::parse_rust_module;
use zero::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOp, MachineOperand, RvsdgModule,
    ZeroStubOracle,
};
use zero::opt::{VerifiedOptResult, prove_and_optimize};
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 20_000;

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

const ZCC_ZIGZAG_SRC: &str = r#"
/// @domain err: -128..=127
pub fn zcc_zigzag_u8_8(err: &[i32; 8], out: &mut [i32; 8]) {
    for k in 0..8usize {
        out[k] = ((err[k] << 1) ^ (err[k] >> 7)) & 255;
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

struct VexInfo {
    off: usize,
    len: usize,
    map: u8,
    pp: u8,
    opc: u8,
    modrm: u8,
    b_bit: u8,
    payload_off: usize,
    raw: Vec<u8>,
}

fn collect_vex(obj: &CompiledX86) -> Vec<VexInfo> {
    let start = obj.witness.layout.code_offset;
    let end = start + obj.witness.layout.code_len;
    let code = &obj.witness.bytes[start..end];
    let mut out = Vec::new();
    for blk in &obj.witness.blocks {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            if s.first() == Some(&0xC5) && s.len() >= 4 {
                out.push(VexInfo {
                    off,
                    len,
                    map: 1,
                    pp: s[1] & 3,
                    opc: s[2],
                    modrm: s[3],
                    b_bit: 0,
                    payload_off: 2,
                    raw: s.to_vec(),
                });
            } else if s.first() == Some(&0xC4) && s.len() >= 5 {
                out.push(VexInfo {
                    off,
                    len,
                    map: s[1] & 0x1F,
                    pp: s[2] & 3,
                    opc: s[3],
                    modrm: s[4],
                    b_bit: (!s[1] >> 5) & 1,
                    payload_off: 3,
                    raw: s.to_vec(),
                });
            }
            off += len;
        }
    }
    out
}

fn compile_and_verify(
    tag: &str,
    src: &str,
) -> (Function, VerifiedOptResult, LoweredFunction, CompiledX86) {
    let f = parse_rust_module(src)
        .unwrap_or_else(|e| panic!("{tag} parse: {e}"))
        .functions[0]
        .clone();
    let opt = prove_and_optimize(&f, PROF).unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    let func = &opt.optimized.func;
    let lf = select_function(func, Some(&opt.witness), Some(&opt.reg_map), PROF)
        .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} compile_obj: {e:?}"));
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));
    let elf_sum = verify_elf64_object(&obj.elf_bytes)
        .unwrap_or_else(|e| panic!("{tag} verify_elf64_object: {e:?}"));
    assert!(elf_sum.text_size >= obj.witness.layout.code_len as u64);
    assert_eq!(obj.witness.reg_map.hot_spills, 0, "{tag} hot_spills");
    (f, opt, lf, obj)
}

fn disasm_code_section(tag: &str, obj: &CompiledX86) -> String {
    let code_only = &obj.code_bytes[..obj.witness.layout.code_len];
    let path = std::env::temp_dir().join(format!("zero_pa2b_{tag}_{}.bin", std::process::id()));
    std::fs::write(&path, code_only).expect("write bin");
    let out = Command::new("objdump")
        .args(["-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel"])
        .arg(&path)
        .output()
        .expect("objdump");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "{tag} objdump failed");
    let txt = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(!txt.contains("(bad)"), "{tag} objdump (bad):\n{txt}");
    txt
}

fn assert_z3_unsat_and_flips_sat(
    tag: &str,
    ir: &Function,
    obj: &CompiledX86,
    flip_offsets: &[(&str, usize, u8)],
) {
    let unsat = verify_emitted_kernel_bytes(ir, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
        .unwrap_or_else(|e| panic!("{tag} Z3 UNSAT err: {e:?}"));
    assert_eq!(
        unsat.verdict,
        TvVerdict::ProvenEquivalent,
        "{tag}: expected UNSAT, got {:?}",
        unsat.verdict
    );
    for &(label, off, mask) in flip_offsets {
        let mut mutated = obj.code_bytes.clone();
        mutated[off] ^= mask;
        let sat = verify_emitted_kernel_bytes(ir, &obj.witness, &mutated, None, Z3_TIMEOUT_MS)
            .unwrap_or_else(|e| panic!("{tag} {label} Z3 flip err: {e:?}"));
        match sat.verdict {
            TvVerdict::Counterexample(m) => {
                assert!(!m.is_empty(), "{tag} {label}: empty SAT counterexample")
            }
            other => panic!("{tag} {label}: expected SAT counterexample, got {other:?}"),
        }
    }
}

fn rip_const_targets(obj: &CompiledX86, vex: &[VexInfo]) -> Vec<usize> {
    let code_len = obj.witness.layout.code_len;
    let mut targets = Vec::new();
    for v in vex {
        if v.map == 1 && v.pp == 1 && v.opc == 0xDB && (v.modrm & 0xC7) == 0x05 {
            assert_eq!(v.b_bit, 0, "RIP-relative vpand must have VEX.B == 0");
            assert!(v.len >= 9, "expected disp32 in RIP-relative vpand");
            let disp_off = v.off + v.len - 4;
            let disp = i32::from_le_bytes(
                obj.code_bytes[disp_off..disp_off + 4]
                    .try_into()
                    .expect("disp32"),
            );
            let target = (v.off + v.len) as isize + disp as isize;
            let t = usize::try_from(target).expect("positive rip target");
            assert!(
                t >= code_len && t + 32 <= obj.code_bytes.len(),
                "rip target {t} outside trailing pool [{code_len}..{})",
                obj.code_bytes.len()
            );
            assert_eq!(t % 32, 0, "pool entry must be 32-byte aligned");
            targets.push(t);
        }
    }
    targets
}

fn eval_and_run_u32_exec(
    tag: &str,
    opt: &VerifiedOptResult,
    lf: &LoweredFunction,
    bufs: Vec<Vec<u8>>,
    signed_eval: bool,
    out_idx: usize,
) -> Vec<u32> {
    let mut eval_bufs: Vec<Vec<i64>> = bufs
        .iter()
        .map(|b| {
            b.chunks_exact(4)
                .map(|c| {
                    let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if signed_eval {
                        i64::from(u as i32)
                    } else {
                        i64::from(u)
                    }
                })
                .collect()
        })
        .collect();
    opt.optimized
        .func
        .eval_with_host(&[], &mut eval_bufs, &mut ZeroStubOracle)
        .expect("eval_with_host");
    let expected: Vec<u32> = eval_bufs[out_idx].iter().map(|&v| v as u32).collect();

    let exec = compile_x86_64_exec(
        lf,
        &ExecSpec {
            buf_inputs: bufs,
            primary_out_buf: Some(out_idx as u8),
            ..ExecSpec::default()
        },
    )
    .expect("compile_x86_64_exec");
    let out_bytes = run_live_elf_exec(tag, &exec.elf_bytes);
    let n_outs = expected.len() * 4;
    let slice_start = out_bytes.len() - n_outs;
    let got: Vec<u32> = out_bytes[slice_start..slice_start + n_outs]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got, expected, "{tag} live ET_EXEC != eval_with_host");
    got
}

#[test]
fn law1_paeth_vblendvps_tcb_elf64_z3_and_splitmix64_parity() {
    let (_, opt, lf, obj) = compile_and_verify("zcc_paeth_pred8", ZCC_PAETH_SRC);
    let dis = disasm_code_section("paeth", &obj);
    assert!(
        dis.contains("vblendvps"),
        "paeth must emit vblendvps:\n{dis}"
    );
    assert!(
        !dis.contains("vpblendvb"),
        "paeth must emit 0 vpblendvb:\n{dis}"
    );
    assert!(
        !dis.contains("vpcmpgtd"),
        "paeth must emit 0 vpcmpgtd after Cut 3:\n{dis}"
    );
    assert!(
        dis.matches("vpsubd").count() >= 5,
        "paeth must emit >= 5 vpsubd (including 3 Cut 3 sign-blend subs):\n{dis}"
    );

    let vex = collect_vex(&obj);
    let blend_ps: Vec<&VexInfo> = vex
        .iter()
        .filter(|v| v.map == 3 && v.pp == 1 && v.opc == 0x4A)
        .collect();
    assert!(
        blend_ps.len() >= 2,
        "expected >= 2 vblendvps (0x4A) insns in paeth, got {}",
        blend_ps.len()
    );
    assert!(
        !vex.iter().any(|v| v.map == 3 && v.pp == 1 && v.opc == 0x4C),
        "paeth must emit 0 vpblendvb (0x4C)"
    );

    let flip_imm = blend_ps[1].off + blend_ps[1].len - 1;
    let flip_modrm = blend_ps[0].off + blend_ps[0].payload_off + 1;
    assert_z3_unsat_and_flips_sat(
        "zcc_paeth_pred8",
        &opt.optimized.func,
        &obj,
        &[
            ("vblendvps_modrm", flip_modrm, 0x01),
            ("vblendvps_imm8_maskreg", flip_imm, 0x10),
        ],
    );

    let mut seed = 0x1111_2222_3333_4444_u64;
    let mk = |s: &mut u64| -> Vec<u8> {
        (0..8)
            .flat_map(|_| ((splitmix64(s) & 0xFF) as i32).to_le_bytes())
            .collect()
    };
    let o1 = eval_and_run_u32_exec(
        "paeth_s1",
        &opt,
        &lf,
        vec![mk(&mut seed), mk(&mut seed), mk(&mut seed), vec![0u8; 32]],
        true,
        3,
    );
    let o2 = eval_and_run_u32_exec(
        "paeth_s2",
        &opt,
        &lf,
        vec![mk(&mut seed), mk(&mut seed), mk(&mut seed), vec![0u8; 32]],
        true,
        3,
    );
    assert_ne!(o1, o2, "paeth SplitMix64 s1 != s2");
}

#[test]
fn law2_zigzag_rip_const_pool_tcb_elf64_z3_pool_flip_and_splitmix64_parity() {
    let (_, opt, lf, obj) = compile_and_verify("zcc_zigzag_u8_8", ZCC_ZIGZAG_SRC);
    assert!(
        obj.witness.layout.const_pool_len > 0,
        "zcc_zigzag_u8_8 must emit trailing const pool"
    );
    let dis = disasm_code_section("zigzag", &obj);
    assert!(
        dis.contains("vpand") && dis.contains("[rip+"),
        "zigzag must emit vpand [rip+disp32]:\n{dis}"
    );
    assert!(
        !dis.contains("vpbroadcast"),
        "zigzag must emit 0 vpbroadcast:\n{dis}"
    );

    let vex = collect_vex(&obj);
    let targets = rip_const_targets(&obj, &vex);
    assert_eq!(targets.len(), 1, "zigzag expected 1 vpand [rip+disp32]");
    let pool_off = targets[0];
    assert_eq!(pool_off % 64, 0, "const pool starts on 64B line");
    let code_flip = vex
        .iter()
        .find(|v| v.map == 1 && v.pp == 1 && v.opc == 0xDB)
        .map(|v| v.off + v.payload_off + 1)
        .expect("vpand ModRM");

    assert_z3_unsat_and_flips_sat(
        "zcc_zigzag_u8_8",
        &opt.optimized.func,
        &obj,
        &[
            ("vpand_modrm_reg", code_flip, 0x08),
            ("const_pool_lane0_byte0", pool_off, 0x01),
            ("const_pool_lane7_byte28", pool_off + 28, 0x01),
        ],
    );

    let mut seed = 0x5555_6666_7777_8888_u64;
    let mk = |s: &mut u64| -> Vec<u8> {
        (0..8)
            .flat_map(|_| (((splitmix64(s) % 256) as i32) - 128).to_le_bytes())
            .collect()
    };
    let o1 = eval_and_run_u32_exec(
        "zigzag_s1",
        &opt,
        &lf,
        vec![mk(&mut seed), vec![0u8; 32]],
        true,
        1,
    );
    let o2 = eval_and_run_u32_exec(
        "zigzag_s2",
        &opt,
        &lf,
        vec![mk(&mut seed), vec![0u8; 32]],
        true,
        1,
    );
    assert_ne!(o1, o2, "zigzag SplitMix64 s1 != s2");
}

#[test]
fn law3_zrans_vblendvps_vpblendw_rip_const_pool_zero_vpbroadcast_z3_and_parity() {
    let (_, opt, lf, obj) = compile_and_verify("zrans_rans_step", ZRANS_STEP_SRC);
    assert!(
        obj.witness.layout.const_pool_len > 0,
        "zrans_rans_step must emit trailing const pool"
    );

    let dis = disasm_code_section("zrans", &obj);
    assert!(
        dis.contains("vblendvps"),
        "zrans must emit vblendvps:\n{dis}"
    );
    assert!(
        dis.contains("vpblendw") && dis.contains("[rdx],0x55"),
        "zrans must emit vpblendw [rdx], 0x55:\n{dis}"
    );
    assert!(
        dis.contains("vpand") && dis.contains("[rip+"),
        "zrans must emit vpand [rip+disp32]:\n{dis}"
    );
    assert!(
        !dis.contains("vpblendvb"),
        "zrans must emit 0 vpblendvb:\n{dis}"
    );
    assert!(
        !dis.contains("vpbroadcast"),
        "zrans must emit 0 vpbroadcast:\n{dis}"
    );

    let vex = collect_vex(&obj);
    assert!(
        vex.iter().any(|v| v.map == 3 && v.pp == 1 && v.opc == 0x4A),
        "missing vblendvps (0x4A)"
    );
    let blendw = vex
        .iter()
        .find(|v| v.map == 3 && v.pp == 1 && v.opc == 0x0E)
        .expect("missing vpblendw (0x0E)");
    assert_eq!(blendw.modrm & 0xC7, 0x02, "vpblendw must use [rdx] mem");
    assert_eq!(
        blendw.raw[blendw.len - 1],
        0x55,
        "vpblendw imm8 must be 0x55"
    );
    assert!(
        !vex.iter()
            .any(|v| v.map == 2 && matches!(v.opc, 0x58 | 0x59 | 0x78 | 0x79)),
        "zrans must emit 0 vpbroadcast"
    );

    let targets = rip_const_targets(&obj, &vex);
    assert_eq!(
        targets.len(),
        3,
        "zrans expected 3 vpand [rip+disp32] loads (4095, 32768-mask/etc, 255)"
    );

    let code_flip = blendw.off + blendw.len - 1;
    let mut flips: Vec<(&str, usize, u8)> = vec![("vpblendw_imm8", code_flip, 0x01)];
    for (idx, &t) in targets.iter().enumerate() {
        let lbl = match idx {
            0 => "pool_entry_0",
            1 => "pool_entry_1",
            _ => "pool_entry_2",
        };
        flips.push((lbl, t, 0x01));
    }
    assert_z3_unsat_and_flips_sat("zrans_rans_step", &opt.optimized.func, &obj, &flips);

    let mut seed = 0x2222_3333_4444_5555_u64;
    let mk = |s: &mut u64| -> Vec<u8> {
        (0..8)
            .flat_map(|_| (splitmix64(s) as u32).to_le_bytes())
            .collect()
    };
    let b1 = vec![
        mk(&mut seed),
        mk(&mut seed),
        mk(&mut seed),
        vec![0u8; 32],
        vec![0u8; 32],
    ];
    let b2 = vec![
        mk(&mut seed),
        mk(&mut seed),
        mk(&mut seed),
        vec![0u8; 32],
        vec![0u8; 32],
    ];
    let st1 = eval_and_run_u32_exec("zrans_st1", &opt, &lf, b1.clone(), false, 3);
    let sy1 = eval_and_run_u32_exec("zrans_sy1", &opt, &lf, b1, false, 4);
    let st2 = eval_and_run_u32_exec("zrans_st2", &opt, &lf, b2.clone(), false, 3);
    let sy2 = eval_and_run_u32_exec("zrans_sy2", &opt, &lf, b2, false, 4);
    assert_ne!((st1, sy1), (st2, sy2), "zrans SplitMix64 s1 != s2");
}

#[test]
fn law4_cut3_bounded_vpsubd_and_unbounded_i32_negative_knockout() {
    let bounded_src = r#"
/// @domain a: 0..=1073741824, b: 0..=1073741824, x: -2147483648..=2147483647, y: -2147483648..=2147483647
pub fn zcc_bounded_sign_blend8(
    a: &[i32; 8],
    b: &[i32; 8],
    x: &[i32; 8],
    y: &[i32; 8],
    out: &mut [i32; 8],
) {
    for k in 0..8usize {
        let m = if a[k] > b[k] { -1i32 } else { 0i32 };
        out[k] = y[k] ^ ((x[k] ^ y[k]) & m);
    }
}
"#;
    let (_, opt_b, lf_b, obj_b) = compile_and_verify("zcc_bounded_sign_blend8", bounded_src);
    let dis_b = disasm_code_section("cut3_bounded", &obj_b);
    assert!(
        dis_b.contains("vpsubd") && !dis_b.contains("vpcmpgtd"),
        "bounded [0, 2^30] must rewrite vpcmpgtd to vpsubd:\n{dis_b}"
    );
    assert!(
        dis_b.contains("vblendvps"),
        "bounded [0, 2^30] must emit vblendvps:\n{dis_b}"
    );
    let vex_b = collect_vex(&obj_b);
    let sub_b = vex_b
        .iter()
        .find(|v| v.map == 1 && v.pp == 1 && v.opc == 0xFA)
        .expect("bounded vpsubd");
    assert_z3_unsat_and_flips_sat(
        "zcc_bounded_sign_blend8",
        &opt_b.optimized.func,
        &obj_b,
        &[("vpsubd_modrm", sub_b.off + sub_b.payload_off + 1, 0x01)],
    );
    let edge = |vals: [i32; 8]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let a_edge = edge([0, 1 << 30, 1 << 30, 0, 1, (1 << 30) - 1, 42, 42]);
    let b_edge = edge([0, 0, 1 << 30, 1 << 30, 0, 1 << 30, 41, 43]);
    let x_edge = edge([10, 20, 30, 40, 50, 60, 70, 80]);
    let y_edge = edge([-10, -20, -30, -40, -50, -60, -70, -80]);
    let out_b1 = eval_and_run_u32_exec(
        "cut3_b_edge",
        &opt_b,
        &lf_b,
        vec![
            a_edge.clone(),
            b_edge.clone(),
            x_edge.clone(),
            y_edge.clone(),
            vec![0u8; 32],
        ],
        true,
        4,
    );
    let out_b2 = eval_and_run_u32_exec(
        "cut3_b_swap",
        &opt_b,
        &lf_b,
        vec![b_edge, a_edge, x_edge, y_edge, vec![0u8; 32]],
        true,
        4,
    );
    assert_ne!(out_b1, out_b2, "bounded sign-blend counterfactual parity");

    let unbounded_src = r#"
/// @domain a: -2147483648..=2147483647, b: -2147483648..=2147483647, x: -2147483648..=2147483647, y: -2147483648..=2147483647
pub fn zcc_unbounded_sign_blend8(
    a: &[i32; 8],
    b: &[i32; 8],
    x: &[i32; 8],
    y: &[i32; 8],
    out: &mut [i32; 8],
) {
    for k in 0..8usize {
        let m = if a[k] > b[k] { -1i32 } else { 0i32 };
        out[k] = y[k] ^ ((x[k] ^ y[k]) & m);
    }
}
"#;
    let (_, opt_u, mut lf_u, obj_u) =
        compile_and_verify("zcc_unbounded_sign_blend8", unbounded_src);
    let dis_u = disasm_code_section("cut3_unbounded", &obj_u);
    assert!(
        dis_u.contains("vpcmpgtd") && !dis_u.contains("vpsubd"),
        "unbounded i32 must keep vpcmpgtd and emit 0 vpsubd:\n{dis_u}"
    );
    let vex_u = collect_vex(&obj_u);
    let cmp_u = vex_u
        .iter()
        .find(|v| v.map == 1 && v.pp == 1 && v.opc == 0x66)
        .expect("unbounded vpcmpgtd");
    assert_z3_unsat_and_flips_sat(
        "zcc_unbounded_sign_blend8",
        &opt_u.optimized.func,
        &obj_u,
        &[("vpcmpgtd_modrm", cmp_u.off + cmp_u.payload_off + 1, 0x01)],
    );

    // Negative knockout: forcing vpsubd on unbounded i32 must produce Z3 SAT counterexample.
    let mut forced_sub = false;
    for ins in &mut lf_u.blocks[0].instrs {
        if let LoweredOp::Cmp {
            kind: kind @ (CmpKind::Gt | CmpKind::Lt),
            dst,
            lhs,
            rhs: MachineOperand::Reg(r),
            elem_ty: ElemTy::I32,
            ..
        } = ins.op
        {
            let (sub_l, sub_r) = if kind == CmpKind::Gt {
                (r, lhs)
            } else {
                (lhs, r)
            };
            ins.op = LoweredOp::Alu {
                kind: AluKind::Sub,
                dst,
                lhs: sub_l,
                rhs: MachineOperand::Reg(sub_r),
                elem_ty: ElemTy::I32,
            };
            ins.witness_op = MachineOp::Alu {
                kind: AluKind::Sub,
                dst,
                lhs: sub_l,
                rhs: MachineOperand::Reg(sub_r),
                width_bits: 32,
            };
            forced_sub = true;
        }
    }
    assert!(
        forced_sub,
        "expected Cmp(Gt|Lt, I32) in unbounded lowered fn"
    );
    let forced_obj = compile_x86_64_object(&lf_u).expect("compile forced vpsubd");
    let sat = verify_emitted_kernel_bytes(
        &opt_u.optimized.func,
        &forced_obj.witness,
        &forced_obj.code_bytes,
        None,
        Z3_TIMEOUT_MS,
    )
    .expect("Z3 forced vpsubd check");
    match sat.verdict {
        TvVerdict::Counterexample(m) => {
            assert!(
                !m.is_empty(),
                "forced vpsubd on unbounded i32 gave empty SAT"
            )
        }
        other => {
            panic!("forced vpsubd on unbounded i32 must yield SAT Counterexample, got {other:?}")
        }
    }
}
