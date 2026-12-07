#![forbid(unsafe_code)]

//! Wave `v0.4.10.1` Cone `O_E` (`v04101_harvest_sigill_roofline_laws`):
//! - Law 1: `Op::FSqrt` `Scalar32` (`vsqrtss`) + `VecF32x8` (`vsqrtps`) native execution +
//!   `tcb::verify_all` + BOTH 1-byte `vvvv` mutation fail-closed TCB rejections.
//! - Law 2: `b'...'` and escaped byte/char literals (`const-hex`/`asn1`/`iref`) SplitMix64
//!   counterfactual parity (`s1 != s2`) via `parse_rust_fn_permissive` + live `ET_EXEC`.
//! - Law 3: `[e0, e1, ...][idx]` local array `Op::Select` parity (`anchor-lang`) with `0` bogus
//!   `MutNoAlias` ABI `BufDecl` + SplitMix64 `s1 != s2` live `ET_EXEC` parity.
//! - Law 4: Bit-exact IEEE-754 `f32` `min`, `max`, and `clamp` parity vs `rustc` across
//!   `(+0.0, -0.0)`, `(-0.0, +0.0)`, quiet `NaN1`/`NaN2`, and `+/-Inf` across BOTH strict and
//!   permissive frontends, plus `0` `.clamp(` calls in `src/`.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::Path;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    CompiledX86, ExecSpec, LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, SelectedClass,
    UnaryKind, compile_x86_64_exec, compile_x86_64_object, select_function, verify_elf64_object,
};
use zero::fe::{parse_rust_fn_permissive, parse_rust_module};
use zero::ir::{
    AluKind, ArchProfile, BufAccess, BufDecl, ElemTy, EquivWitness, Function, MachineOp,
    MachineOperand, PhysReg, ReducedState, RegMap, RegionInvariant, RewriteTrace, RvsdgModule,
    SafetyWitness, ValueDomain,
};
use zero::opt::{VerifiedOptResult, prove_and_optimize};
use zero::tcb::verify_all;

const PROF: ArchProfile = ArchProfile::X86_64Avx2;

fn empty_witness(f: &Function) -> SafetyWitness {
    let regions = f
        .regions
        .iter()
        .map(|r| {
            (
                r.id,
                RegionInvariant {
                    region: r.id,
                    entry_state: ReducedState::top(),
                    exit_state: ReducedState::top(),
                    loop_invariant: None,
                },
            )
        })
        .collect();
    SafetyWitness {
        function_name: f.name.clone(),
        obligations: Vec::new(),
        regions,
    }
}

fn compile_and_verify_fn(
    tag: &str,
    func: &Function,
) -> (VerifiedOptResult, zero::asm::LoweredFunction, CompiledX86) {
    func.validate()
        .unwrap_or_else(|e| panic!("{tag} validate: {e:?}"));
    let opt = prove_and_optimize(func, PROF).unwrap_or_else(|e| panic!("{tag} opt: {e:?}"));
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        PROF,
    )
    .unwrap_or_else(|e| panic!("{tag} select: {e:?}"));
    let obj = compile_x86_64_object(&lf).unwrap_or_else(|e| panic!("{tag} obj: {e:?}"));
    verify_elf64_object(&obj.elf_bytes).unwrap_or_else(|e| panic!("{tag} elf: {e:?}"));
    verify_all(
        &RvsdgModule::single(func.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .unwrap_or_else(|e| panic!("{tag} verify_all: {e:?}"));
    (opt, lf, obj)
}

fn find_fsqrt_vex_vvvv_byte_offset(witness: &EquivWitness) -> usize {
    let code_base = witness.layout.code_offset;
    for blk in &witness.blocks {
        let mut off = code_base + blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            if matches!(
                &ins.op,
                MachineOp::Alu {
                    kind: AluKind::Xor,
                    dst,
                    lhs,
                    rhs: MachineOperand::Reg(r),
                    width_bits: 32,
                } if dst.class == zero::ir::RegClass::Vec && lhs == r
            ) {
                let slice = &witness.bytes[off..off + len];
                if slice.len() >= 4 && slice[0] == 0xC5 && slice[2] == 0x51 {
                    return off + 1;
                }
                if slice.len() >= 5 && slice[0] == 0xC4 && slice[3] == 0x51 {
                    return off + 2;
                }
            }
            off += len;
        }
    }
    panic!("no VEX vsqrtss/vsqrtps instruction found in witness");
}

#[test]
fn law1_fsqrt_scalar32_vecf32x8_native_exec_and_both_vvvv_tcb_kills() {
    let mod_s =
        parse_rust_module("pub fn s_sqrt(x: f32) -> f32 { x.sqrt() }").expect("parse scalar sqrt");
    let f_s = &mod_s.functions[0];
    let (opt_s, lf_s, obj_s) = compile_and_verify_fn("fsqrt_scalar32", f_s);
    assert!(
        lf_s.blocks
            .iter()
            .flat_map(|b| &b.instrs)
            .any(|i| i.class == SelectedClass::Scalar32
                && matches!(
                    i.op,
                    LoweredOp::Unary {
                        op: UnaryKind::FSqrt,
                        ..
                    }
                )),
        "expected Scalar32 UnaryKind::FSqrt in lowered scalar_sqrt"
    );

    let samples: [f32; 8] = [
        0.0,
        -0.0,
        1.0,
        2.0,
        9.0,
        0.25,
        f32::INFINITY,
        f32::from_bits(0x7fc0_0001),
    ];
    let mut scalar_outs = Vec::with_capacity(samples.len());
    for &x in &samples {
        let ex = compile_x86_64_exec(
            &lf_s,
            &ExecSpec {
                scalar_args: vec![i64::from(x.to_bits())],
                ..ExecSpec::default()
            },
        )
        .expect("exec scalar fsqrt");
        let out = run_live_elf_exec("fsqrt_scalar32", &ex.elf_bytes);
        let got = u32::from_le_bytes(out[0..4].try_into().unwrap());
        let want = black_box(x).sqrt().to_bits();
        assert_eq!(
            got,
            want,
            "scalar fsqrt parity for x={x:?} ({:#x})",
            x.to_bits()
        );
        scalar_outs.push(got);
    }
    assert_ne!(scalar_outs[2], scalar_outs[4]);

    let mut bad_s = obj_s.witness.clone();
    let voff_s = find_fsqrt_vex_vvvv_byte_offset(&bad_s);
    bad_s.bytes[voff_s] ^= 0x08;
    let err_s = verify_all(
        &RvsdgModule::single(f_s.clone()),
        &RvsdgModule::single(opt_s.optimized.func.clone()),
        &opt_s.pre_fixpoint.witness,
        &opt_s.trace,
        &bad_s,
    )
    .expect_err("wrong-vvvv vsqrtss 1-byte mutation must fail closed in TCB");
    assert!(
        !format!("{err_s:?}").is_empty(),
        "expected non-empty TCB error for mutated vsqrtss"
    );

    let mut f_v = Function::new("fsqrt_vec_f32x8");
    f_v.bufs.push(BufDecl {
        id: 0,
        name: "src".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::F32,
        lanes: 8,
        static_len: Some(8),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    f_v.bufs.push(BufDecl {
        id: 1,
        name: "dst".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::F32,
        lanes: 8,
        static_len: Some(8),
        domain: ValueDomain::top(),
        pre_init: false,
        alias_group: 1,
    });
    let root_v = f_v.root_region;
    f_v.set_results(root_v, vec![]);

    let mut rm_v = RegMap {
        profile: PROF,
        buf_regs: BTreeMap::from([(0u8, PhysReg::gpr(0)), (1u8, PhysReg::gpr(1))]),
        peak_gprs: 2,
        peak_vecs: 1,
        ..RegMap::default()
    };
    rm_v.assignments.clear();

    let v0 = PhysReg::vec(0);
    let instrs_v = vec![
        LoweredInstr {
            op: LoweredOp::Load {
                dst: v0,
                buf: 0,
                idx: None,
                disp: 0,
                elem_ty: ElemTy::F32,
                vec_lanes: 8,
            },
            class: SelectedClass::VecF32x8,
            source_node: None,
            witness_op: MachineOp::Load {
                dst: v0,
                buf: 0,
                idx: MachineOperand::Imm(0),
                elem_ty: ElemTy::F32,
            },
        },
        LoweredInstr {
            op: LoweredOp::Unary {
                op: UnaryKind::FSqrt,
                dst: v0,
                src: v0,
                elem_ty: ElemTy::F32,
            },
            class: SelectedClass::VecF32x8,
            source_node: None,
            witness_op: MachineOp::Alu {
                kind: AluKind::Xor,
                dst: v0,
                lhs: v0,
                rhs: MachineOperand::Reg(v0),
                width_bits: 32,
            },
        },
        LoweredInstr {
            op: LoweredOp::Store {
                buf: 1,
                idx: None,
                disp: 0,
                src: v0,
                elem_ty: ElemTy::F32,
                vec_lanes: 8,
            },
            class: SelectedClass::VecF32x8,
            source_node: None,
            witness_op: MachineOp::Store {
                buf: 1,
                idx: MachineOperand::Imm(0),
                src: v0,
                elem_ty: ElemTy::F32,
            },
        },
        LoweredInstr {
            op: LoweredOp::VZeroUpper,
            class: SelectedClass::Scalar64,
            source_node: None,
            witness_op: MachineOp::NopMarker,
        },
        LoweredInstr {
            op: LoweredOp::Ret { vals: vec![] },
            class: SelectedClass::Scalar64,
            source_node: None,
            witness_op: MachineOp::Ret { vals: vec![] },
        },
    ];
    let lf_v = LoweredFunction {
        name: "fsqrt_vec_f32x8".to_owned(),
        profile: PROF,
        primary_class: SelectedClass::VecF32x8,
        reg_map: rm_v,
        blocks: vec![LoweredBlock {
            id: 0,
            region: root_v,
            align16: false,
            is_loop_header: false,
            instrs: instrs_v,
        }],
        scalar_param_regs: vec![],
        scalar_param_tys: vec![],
        buf_count: 2,
        buf_elems: vec![ElemTy::F32, ElemTy::F32],
        buf_lanes: vec![8, 8],
        buf_block_bytes: vec![32, 32],
        buf_readonly: vec![true, false],
        buf_dyn_len: vec![false, false],
        return_tys: vec![],
        packed_info: None,
        has_theta: false,
    };
    let obj_v = compile_x86_64_object(&lf_v).expect("obj vec fsqrt");
    verify_elf64_object(&obj_v.elf_bytes).expect("elf vec fsqrt");
    let safety_v = empty_witness(&f_v);
    verify_all(
        &RvsdgModule::single(f_v.clone()),
        &RvsdgModule::single(f_v.clone()),
        &safety_v,
        &RewriteTrace::default(),
        &obj_v.witness,
    )
    .expect("verify_all vec fsqrt");

    let mut seed1 = 0xF507_0001_0002_0003u64;
    let mut seed2 = 0xF507_AAAA_BBBB_CCCCu64;
    let mut vec_runs = Vec::new();
    for (tag, s) in [("s1", &mut seed1), ("s2", &mut seed2)] {
        let mut in_f32 = samples;
        for slot in &mut in_f32[2..6] {
            let r = (splitmix64(s) & 0xFFFF) as f32;
            *slot = r * 0.125 + 1.0;
        }
        let mut in_bytes = Vec::with_capacity(32);
        for &v in &in_f32 {
            in_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ex = compile_x86_64_exec(
            &lf_v,
            &ExecSpec {
                buf_inputs: vec![in_bytes, vec![0u8; 32]],
                primary_out_buf: Some(1),
                ..ExecSpec::default()
            },
        )
        .expect("exec vec fsqrt");
        let out = run_live_elf_exec("fsqrt_vecf32x8", &ex.elf_bytes);
        let mut lane_bits = [0u32; 8];
        for (i, &x) in in_f32.iter().enumerate() {
            let got = u32::from_le_bytes(out[i * 4..(i + 1) * 4].try_into().unwrap());
            let want = black_box(x).sqrt().to_bits();
            assert_eq!(got, want, "vec fsqrt {tag} lane={i} x={x:?}");
            lane_bits[i] = got;
        }
        vec_runs.push(lane_bits);
    }
    assert_ne!(vec_runs[0], vec_runs[1]);

    let mut bad_v = obj_v.witness.clone();
    let voff_v = find_fsqrt_vex_vvvv_byte_offset(&bad_v);
    bad_v.bytes[voff_v] ^= 0x08;
    let err_v = verify_all(
        &RvsdgModule::single(f_v.clone()),
        &RvsdgModule::single(f_v),
        &safety_v,
        &RewriteTrace::default(),
        &bad_v,
    )
    .expect_err("non-zero-vvvv vsqrtps 1-byte mutation must fail closed in TCB");
    assert!(
        !format!("{err_v:?}").is_empty(),
        "expected non-empty TCB error for mutated vsqrtps"
    );
}

#[test]
fn law2_byte_and_escaped_char_literals_counterfactual_parity() {
    let src = r#"
pub fn hex_nibble_and_esc(b: u8, ch: u32) -> u32 {
    let mut nib = 255u32;
    if b >= b'0' && b <= b'9' {
        nib = (b - b'0') as u32;
    } else if b >= b'a' && b <= b'f' {
        nib = (b - b'a' + 10u8) as u32;
    } else if b == b'\n' || b == b'\r' || b == b'\t' || b == b'\\' || b == b'\'' || b == b'\x7f' {
        nib = (b as u32) + 100u32;
    }
    let mut c_tag = ch & 0xffu32;
    if ch == ('\u{03A9}' as u32) {
        c_tag = 1000u32;
    } else if ch == ('\n' as u32) || ch == ('\x41' as u32) {
        c_tag = 2000u32;
    }
    nib ^ (c_tag << 8)
}
"#;
    let ref_fn = |b: u8, ch: u32| -> u32 {
        let nib = if (b'0'..=b'9').contains(&b) {
            u32::from(b - b'0')
        } else if (b'a'..=b'f').contains(&b) {
            u32::from(b - b'a' + 10)
        } else if matches!(b, b'\n' | b'\r' | b'\t' | b'\\' | b'\'' | b'\x7f') {
            u32::from(b) + 100
        } else {
            255
        };
        let c_tag = if ch == u32::from('\u{03A9}') {
            1000
        } else if ch == u32::from('\n') || ch == u32::from('\x41') {
            2000
        } else {
            ch & 0xff
        };
        nib ^ (c_tag << 8)
    };

    let func = parse_rust_fn_permissive(src).expect("parse permissive char/byte literals");
    let (_, lf, _) = compile_and_verify_fn("byte_char_lit", &func);

    let fixed_cases = [
        (b'0', u32::from('\u{03A9}')),
        (b'9', u32::from('\n')),
        (b'a', u32::from('\x41')),
        (b'f', 0x55),
        (b'\n', 0x11),
        (b'\r', 0x22),
        (b'\t', 0x33),
        (b'\\', 0x44),
        (b'\'', 0x66),
        (b'\x7f', 0x77),
        (b'Z', 0x88),
    ];
    let mut seed1 = 0xBEEF_0001_0002_0003u64;
    let mut seed2 = 0xCAFE_AAAA_BBBB_CCCCu64;
    let mut s1_res = Vec::new();
    let mut s2_res = Vec::new();
    for &(b, ch) in &fixed_cases {
        let ex = compile_x86_64_exec(
            &lf,
            &ExecSpec {
                scalar_args: vec![i64::from(b), i64::from(ch)],
                ..ExecSpec::default()
            },
        )
        .expect("exec fixed char/byte lit");
        let out = run_live_elf_exec("byte_char_lit_fixed", &ex.elf_bytes);
        let got = u32::from_le_bytes(out[0..4].try_into().unwrap());
        assert_eq!(got, ref_fn(b, ch), "fixed b={b} ch={ch}");
    }
    for (tag, s, acc) in [
        ("s1", &mut seed1, &mut s1_res),
        ("s2", &mut seed2, &mut s2_res),
    ] {
        for k in 0..8 {
            let b = (splitmix64(s) & 0xff) as u8;
            let ch = (splitmix64(s) & 0xffff) as u32;
            let ex = compile_x86_64_exec(
                &lf,
                &ExecSpec {
                    scalar_args: vec![i64::from(b), i64::from(ch)],
                    ..ExecSpec::default()
                },
            )
            .expect("exec prng char/byte lit");
            let out = run_live_elf_exec("byte_char_lit_prng", &ex.elf_bytes);
            let got = u32::from_le_bytes(out[0..4].try_into().unwrap());
            assert_eq!(got, ref_fn(b, ch), "{tag} k={k} b={b} ch={ch}");
            acc.push(got);
        }
    }
    assert_ne!(s1_res, s2_res);
}

#[test]
fn law3_local_array_indexing_select_zero_mutnoalias_bufdecl_parity() {
    let src = r#"
pub fn anchor_local_arr_pick(a: u64, b: u64, c: u64, d: u64, idx: usize) -> u64 {
    [
        a ^ 0x1111_2222_3333_4444u64,
        b.wrapping_add(0x5555_6666_7777_8888u64),
        c.wrapping_mul(3u64),
        d ^ 0x9999_AAAA_BBBB_CCCCu64,
    ][idx & 3usize]
}
"#;
    let ref_fn = |a: u64, b: u64, c: u64, d: u64, idx: usize| -> u64 {
        [
            a ^ 0x1111_2222_3333_4444u64,
            b.wrapping_add(0x5555_6666_7777_8888u64),
            c.wrapping_mul(3u64),
            d ^ 0x9999_AAAA_BBBB_CCCCu64,
        ][idx & 3]
    };
    let func = parse_rust_fn_permissive(src).expect("parse local array index");
    assert_eq!(
        func.bufs
            .iter()
            .filter(|b| b.access == BufAccess::MutNoAlias)
            .count(),
        0,
        "local array [e0, e1, ...][idx] must emit 0 MutNoAlias ABI BufDecls, got {:?}",
        func.bufs
    );
    assert!(
        func.bufs.is_empty(),
        "local array [e0..][idx] should have 0 BufDecls, got {:?}",
        func.bufs
    );
    let (_, lf, _) = compile_and_verify_fn("local_arr_select", &func);

    let mut seed1 = 0xA4C4_0001_0002_0003u64;
    let mut seed2 = 0xA4C4_DDDD_EEEE_FFFFu64;
    let mut r1 = Vec::new();
    let mut r2 = Vec::new();
    for (tag, s, acc) in [("s1", &mut seed1, &mut r1), ("s2", &mut seed2, &mut r2)] {
        for idx in 0..8usize {
            let (a, b, c, d) = (splitmix64(s), splitmix64(s), splitmix64(s), splitmix64(s));
            let ex = compile_x86_64_exec(
                &lf,
                &ExecSpec {
                    scalar_args: vec![a as i64, b as i64, c as i64, d as i64, idx as i64],
                    ..ExecSpec::default()
                },
            )
            .expect("exec local_arr_select");
            let out = run_live_elf_exec("local_arr_select", &ex.elf_bytes);
            let got = u64::from_le_bytes(out[0..8].try_into().unwrap());
            assert_eq!(got, ref_fn(a, b, c, d, idx), "{tag} idx={idx}");
            acc.push(got);
        }
    }
    assert_ne!(r1, r2);
}

#[test]
fn law4_f32_min_max_clamp_bit_exact_strict_and_permissive_parity() {
    let min_src = "pub fn f_min(a: f32, b: f32) -> f32 { a.min(b) }";
    let max_src = "pub fn f_max(a: f32, b: f32) -> f32 { a.max(b) }";
    let clamp_src = "pub fn f_clamp(x: f32, lo: f32, hi: f32) -> f32 { x.clamp(lo, hi) }";

    let strict_min = parse_rust_module(min_src)
        .expect("strict min")
        .functions
        .remove(0);
    let strict_max = parse_rust_module(max_src)
        .expect("strict max")
        .functions
        .remove(0);
    let strict_clamp = parse_rust_module(clamp_src)
        .expect("strict clamp")
        .functions
        .remove(0);
    let perm_min = parse_rust_fn_permissive(min_src).expect("perm min");
    let perm_max = parse_rust_fn_permissive(max_src).expect("perm max");
    let perm_clamp = parse_rust_fn_permissive(clamp_src).expect("perm clamp");

    let (_, lf_s_min, _) = compile_and_verify_fn("strict_min", &strict_min);
    let (_, lf_s_max, _) = compile_and_verify_fn("strict_max", &strict_max);
    let (_, lf_s_clamp, _) = compile_and_verify_fn("strict_clamp", &strict_clamp);
    let (_, lf_p_min, _) = compile_and_verify_fn("perm_min", &perm_min);
    let (_, lf_p_max, _) = compile_and_verify_fn("perm_max", &perm_max);
    let (_, lf_p_clamp, _) = compile_and_verify_fn("perm_clamp", &perm_clamp);

    let nan1 = f32::from_bits(0x7fc0_0001);
    let nan2 = f32::from_bits(0x7fc0_1234);
    let edge_vals = [
        0.0f32,
        -0.0f32,
        1.0f32,
        -1.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        nan1,
        nan2,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
    ];

    for &a in &edge_vals {
        for &b in &edge_vals {
            let want_min = black_box(a).min(black_box(b)).to_bits();
            let want_max = black_box(a).max(black_box(b)).to_bits();
            for (tag, lf, want) in [
                ("strict_min", &lf_s_min, want_min),
                ("perm_min", &lf_p_min, want_min),
                ("strict_max", &lf_s_max, want_max),
                ("perm_max", &lf_p_max, want_max),
            ] {
                let ex = compile_x86_64_exec(
                    lf,
                    &ExecSpec {
                        scalar_args: vec![i64::from(a.to_bits()), i64::from(b.to_bits())],
                        ..ExecSpec::default()
                    },
                )
                .expect("exec min/max");
                let out = run_live_elf_exec(tag, &ex.elf_bytes);
                let got = u32::from_le_bytes(out[0..4].try_into().unwrap());
                assert_eq!(
                    got,
                    want,
                    "{tag} mismatch a={:#x} b={:#x}: got={got:#x} want={want:#x}",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
    }

    let clamp_bounds = [
        (-0.0f32, 0.0f32),
        (-1.0f32, 1.0f32),
        (0.0f32, 10.0f32),
        (f32::NEG_INFINITY, f32::INFINITY),
    ];
    let clamp_xs = [
        0.0f32,
        -0.0f32,
        -2.5f32,
        0.5f32,
        12.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        nan1,
        nan2,
    ];
    for &(lo, hi) in &clamp_bounds {
        for &x in &clamp_xs {
            let want = black_box(x).clamp(black_box(lo), black_box(hi)).to_bits();
            for (tag, lf) in [("strict_clamp", &lf_s_clamp), ("perm_clamp", &lf_p_clamp)] {
                let ex = compile_x86_64_exec(
                    lf,
                    &ExecSpec {
                        scalar_args: vec![
                            i64::from(x.to_bits()),
                            i64::from(lo.to_bits()),
                            i64::from(hi.to_bits()),
                        ],
                        ..ExecSpec::default()
                    },
                )
                .expect("exec clamp");
                let out = run_live_elf_exec(tag, &ex.elf_bytes);
                let got = u32::from_le_bytes(out[0..4].try_into().unwrap());
                assert_eq!(
                    got,
                    want,
                    "{tag} mismatch x={:#x} lo={:#x} hi={:#x}: got={got:#x} want={want:#x}",
                    x.to_bits(),
                    lo.to_bits(),
                    hi.to_bits()
                );
            }
        }
    }

    fn count_forbidden_clamp(dir: &Path, root: &Path) -> Vec<String> {
        let mut hits = Vec::new();
        for entry in fs::read_dir(dir).expect("read_dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                hits.extend(count_forbidden_clamp(&path, root));
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = fs::read_to_string(&path).expect("read rs");
                let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
                for hit in zero::cli::find_forbidden_rust_tokens(&text, &rel) {
                    if hit.contains(".clamp(") {
                        hits.push(hit);
                    }
                }
            }
        }
        hits
    }
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let clamp_hits = count_forbidden_clamp(&src_dir, &src_dir);
    assert!(
        clamp_hits.is_empty(),
        "expected 0 .clamp( calls in src/, got {clamp_hits:?}"
    );
}
