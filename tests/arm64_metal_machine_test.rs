// Copyright 2026 BlindLabs
//! `[ADM]` Rust Laws for BlindLabs Formal Whole-Computer Models:
//! - `Arm64Machine` (AArch64 CPU + NZCV flags + branches + 128-bit NEON + Darwin/Linux UserMachine SVC + Mach-O ARM64)
//! - `MetalGpuMachine` (Apple Silicon Metal 4 32-lane SIMDgroup + 32 KiB TG SRAM + 2x-rate i16 ALU + barrier + MSL 4.0 + ZMTL0001)
//! - Live Z3 `4.15.1` `QF_BV` byte-decoded translation validation + `ZICF0001` `verify_icf_bytes` E2E + counterfactual knockouts.

use zero::cli::icf_cli::{IcfContainer, verify_icf_bytes};
use zero::tv::arm64_machine::{
    Arm64Machine, Arm64Op, build_minimal_macho_arm64, decode_arm64_word, encode_arm64_op,
    verify_arm64_machine_z3,
};
use zero::tv::is_compiled_from::{
    IcfTarget, IsCompiledFromCert, VerifiedZ3Witness, append_macho_icf_trailer,
    append_wasm_icf_section, append_zmtl_icf_trailer,
};
use zero::tv::metal_machine::{
    MetalGpuMachine, MetalOp, SIMD_LANES, TG_SRAM_BYTES, build_zmtl_container,
    decode_zmtl_container, emit_metal4_msl, verify_metal_bytes_z3,
};
use zero::tv::wasm32_machine::{
    WASM_PAGE_BYTES, Wasm32Machine, WasmExecOp, WasmVal, build_wasm32_module, decode_wasm_ops,
    encode_wasm_op, verify_wasm32_machine_z3,
};

fn assemble_arm64(ops: &[Arm64Op]) -> Vec<u8> {
    let mut code = Vec::with_capacity(ops.len() * 4);
    for &op in ops {
        let w = encode_arm64_op(op).expect("encode arm64 op");
        let dec = decode_arm64_word(u32::from_le_bytes(w)).expect("decode arm64 word");
        assert_eq!(dec, op, "ARM64 encode/decode bijection must hold");
        code.extend_from_slice(&w);
    }
    code
}

#[test]
fn law_arm64_machine_loop_neon_flags_and_darwin_user_machine() {
    // 1. Factorial loop in real ARM64 machine code: X0 = n! (using SUBS + B.NE + MUL + RET)
    let fact_ops = [
        Arm64Op::Movz { rd: 1, imm16: 1, hw: 0 },        // 0:  X1 = 1 (acc)
        Arm64Op::Cbz { rt: 0, off_bytes: 16 },           // 4:  if X0 == 0 goto 20
        Arm64Op::Mul { rd: 1, rn: 1, rm: 0 },            // 8:  X1 = X1 * X0
        Arm64Op::SubImm { rd: 0, rn: 0, imm12: 1 },      // 12: X0 = X0 - 1
        Arm64Op::Cbnz { rt: 0, off_bytes: -8 },          // 16: if X0 != 0 goto 8
        Arm64Op::Add { rd: 0, rn: 1, rm: 31, set_flags: false }, // 20: X0 = X1
        Arm64Op::Ret,                                    // 24: RET
    ];
    let code = assemble_arm64(&fact_ops);
    let mut m1 = Arm64Machine::new(0x1000, 0x0010_0000);
    m1.load_code(0x1000, &code);
    m1.x[0] = 7;
    let steps = m1.run(128).expect("factorial must halt");
    assert!(steps > 5 && m1.halted);
    assert_eq!(m1.x[0], 5040);

    // Counterfactual different input -> different result
    let mut m2 = Arm64Machine::new(0x1000, 0x0010_0000);
    m2.load_code(0x1000, &code);
    m2.x[0] = 6;
    m2.run(128).expect("factorial 6 must halt");
    assert_eq!(m2.x[0], 720);
    assert_ne!(m1.x[0], m2.x[0]);

    // 2. 128-bit NEON 8x i16 vector MAC (MLA.8H) + LDR/STR Q128 memory roundtrip
    let neon_ops = [
        Arm64Op::LdrQ128 { rt: 0, rn: 0, imm12_scaled: 0 }, // V0 = [X0 + 0]
        Arm64Op::LdrQ128 { rt: 1, rn: 0, imm12_scaled: 1 }, // V1 = [X0 + 16]
        Arm64Op::LdrQ128 { rt: 2, rn: 0, imm12_scaled: 2 }, // V2 = [X0 + 32]
        Arm64Op::NeonMla8H { vd: 0, vn: 1, vm: 2 },         // V0.8H += V1.8H * V2.8H
        Arm64Op::StrQ128 { rt: 0, rn: 0, imm12_scaled: 3 }, // [X0 + 48] = V0
        Arm64Op::Ret,
    ];
    let neon_code = assemble_arm64(&neon_ops);
    let mut nm = Arm64Machine::new(0x2000, 0x0010_0000);
    nm.load_code(0x2000, &neon_code);
    let base = 0x8000u64;
    nm.x[0] = base;
    let acc_in: [i16; 8] = [10, 20, 30, 40, -5, -10, 100, 200];
    let a_in: [i16; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    let b_in: [i16; 8] = [10, -2, 3, -4, 5, 6, -7, 8];
    for (slot, arr) in [(0u64, acc_in), (16, a_in), (32, b_in)] {
        let mut raw = [0u8; 16];
        for (i, v) in arr.iter().enumerate() {
            raw[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
        nm.write_bytes(base + slot, &raw);
    }
    nm.run(32).expect("NEON MLA.8H must halt");
    let got_q = nm.read_q128(base + 48);
    for i in 0..8 {
        let word = if i < 4 { got_q[0] >> (i * 16) } else { got_q[1] >> ((i - 4) * 16) };
        let got = (word & 0xFFFF) as u16 as i16;
        let exp = acc_in[i].wrapping_add(a_in[i].wrapping_mul(b_in[i]));
        assert_eq!(got, exp, "NEON lane {i} mismatch");
    }

    // 3. Darwin ARM64 UserMachine syscall (`SVC #0x80`: write(1, msg, 5) + exit(42))
    let msg = b"HELLO";
    let svc_ops = [
        Arm64Op::Movz { rd: 16, imm16: 4, hw: 0 }, // SYS_write
        Arm64Op::Movz { rd: 0, imm16: 1, hw: 0 },  // fd = stdout
        Arm64Op::Movz { rd: 1, imm16: 0x9000, hw: 0 },
        Arm64Op::Movz { rd: 2, imm16: 5, hw: 0 },
        Arm64Op::Svc { imm16: 0x80 },
        Arm64Op::Movz { rd: 16, imm16: 1, hw: 0 }, // SYS_exit
        Arm64Op::Movz { rd: 0, imm16: 42, hw: 0 },
        Arm64Op::Svc { imm16: 0x80 },
    ];
    let svc_code = assemble_arm64(&svc_ops);
    let mut um = Arm64Machine::new(0x3000, 0x0010_0000);
    um.load_code(0x3000, &svc_code);
    um.write_bytes(0x9000, msg);
    um.run(32).expect("Darwin UserMachine must halt");
    assert_eq!(um.stdout, msg);
    assert_eq!(um.exit_code, Some(42));
}

#[test]
fn law_metal_gpu_machine_simdgroup_i16_mac_sram_and_msl() {
    // 32-lane Metal 4 SIMDgroup dot-product: sum_{l=0..31} (buf1[l] * buf2[l]) -> buf0[0]
    // Plus TG SRAM store/load + threadgroup_barrier monotonicity + MSL 4.0 codegen.
    let ops = [
        MetalOp::LaneId { rd: 1 },                            // r1 = lid (0..31)
        MetalOp::ConstI16 { rd: 0, imm: 0 },                  // h0 = 0
        MetalOp::LdDeviceI16 { rd: 1, buf: 1, idx_reg: 1 },   // h1 = buf1[lid]
        MetalOp::LdDeviceI16 { rd: 2, buf: 2, idx_reg: 1 },   // h2 = buf2[lid]
        MetalOp::MacI16 { rd: 0, ra: 1, rb: 2 },              // h0 += h1 * h2
        MetalOp::SimdSumI16 { rd: 3, rs: 0 },                 // h3 = simd_sum(h0)
        MetalOp::WidenI16ToI32 { rd: 4, rs: 3 },              // r4 = (int)h3
        MetalOp::ConstI32 { rd: 5, imm: 2 },                  // r5 = 2 (shift by 2 -> byte off = lid * 4)
        MetalOp::ShlI32 { rd: 6, ra: 1, rb: 5 },              // r6 = lid * 4
        MetalOp::StTgI32 { rs: 4, byte_off_reg: 6 },          // tg_sram[lid] = r4
        MetalOp::TgBarrier,                                   // barrier_epoch += 1
        MetalOp::ConstI32 { rd: 7, imm: 0 },                  // r7 = 0
        MetalOp::LdTgI32 { rd: 8, byte_off_reg: 7 },          // r8 = tg_sram[0]
        MetalOp::PredMaskEqZero { rs: 1 },                    // if (lid == 0)
        MetalOp::StDeviceI32 { rs: 8, buf: 0, idx_reg: 7 },   // buf0[0] = r8
        MetalOp::ResetMask,
        MetalOp::Ret,
    ];
    let zmtl = build_zmtl_container(4096, &ops).expect("build ZMTL0001");
    let (tg_budget, decoded) = decode_zmtl_container(&zmtl).expect("decode ZMTL0001");
    assert_eq!(tg_budget, 4096);
    assert_eq!(decoded, ops);

    let mut gpu = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("init Metal GPU");
    let mut a = [0i16; SIMD_LANES];
    let mut b = [0i16; SIMD_LANES];
    let mut expected_dot = 0i16;
    for l in 0..SIMD_LANES {
        a[l] = (l as i16) - 10;
        b[l] = if (l & 1) == 0 { 3 } else { -2 };
        expected_dot = expected_dot.wrapping_add(a[l].wrapping_mul(b[l]));
    }
    gpu.bind_device_i32(0, &[0i32; 4]);
    gpu.bind_device_i16(1, &a);
    gpu.bind_device_i16(2, &b);
    gpu.run(&decoded, 64).expect("Metal GPU program must halt");
    assert_eq!(gpu.barrier_epoch, 1);
    let out = gpu.read_device_i32(0).expect("read buf0");
    assert_eq!(out[0], i32::from(expected_dot));

    // Counterfactual: mutate buf1[0] -> output changes
    let mut gpu2 = MetalGpuMachine::new(0, TG_SRAM_BYTES).expect("init Metal GPU 2");
    a[0] += 5;
    gpu2.bind_device_i32(0, &[0i32; 4]);
    gpu2.bind_device_i16(1, &a);
    gpu2.bind_device_i16(2, &b);
    gpu2.run(&decoded, 64).expect("Metal GPU 2 halt");
    assert_ne!(out[0], gpu2.read_device_i32(0).expect("read buf0 2")[0]);

    // Negative knockout: TG SRAM > 32 KiB rejected fail-closed
    assert!(MetalGpuMachine::new(0, TG_SRAM_BYTES + 1).is_err());
    assert!(build_zmtl_container((TG_SRAM_BYTES + 4) as u32, &ops).is_err());

    // MSL 4.0 emission check
    let msl = emit_metal4_msl("zero_simd_i16_dot", &decoded);
    assert!(msl.contains("kernel void zero_simd_i16_dot"));
    assert!(msl.contains("simd_sum("));
    assert!(msl.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"));
}

#[test]
fn law_live_z3_tv_and_verify_icf_for_macho_arm64_and_metal_zmtl() {
    // 1. Live Z3 QF_BV byte-decoded TV for ARM64 (`SUBS` + `CSEL` + `LSLV`) + Mach-O ARM64 `verify-icf`
    let arm_ops = [
        Arm64Op::Sub { rd: 2, rn: 0, rm: 1, set_flags: true }, // X2 = p0 - p1, Z=(p0==p1)
        Arm64Op::Add { rd: 3, rn: 0, rm: 1, set_flags: false },
        Arm64Op::Lslv { rd: 4, rn: 3, rm: 2 },
        Arm64Op::Csel { rd: 0, rn: 3, rm: 4, cond: 0 }, // EQ -> X3 else X4
        Arm64Op::Ret,
    ];
    let arm_code = assemble_arm64(&arm_ops);
    let expected_arm_smt = "(ite (= (bvsub p0 p1) #x0000000000000000) (bvadd p0 p1) (bvshl (bvadd p0 p1) (bvand (bvsub p0 p1) #x000000000000003f)))";
    let (arm_unsat, arm_smt) = verify_arm64_machine_z3(&arm_code, expected_arm_smt).expect("live Z3 ARM64 TV");
    assert!(arm_unsat, "ARM64 machine TV must be unsat");

    // Negative counterfactual: wrong spec must be sat (arm_bad == false)
    let (arm_bad, _) = verify_arm64_machine_z3(&arm_code, "(bvadd p0 p1)").expect("live Z3 ARM64 knockout");
    assert!(!arm_bad, "wrong ARM64 spec must fail TV");
    assert_ne!(arm_unsat, arm_bad);

    // Seal into Mach-O ARM64 + ZICF0001 and verify via verify_icf_bytes
    let src_arm = b"fn arm_csel(p0: u64, p1: u64) -> u64";
    let macho = build_minimal_macho_arm64(&arm_code);
    let arm_wit = VerifiedZ3Witness::from_live_verdict(arm_smt.as_bytes(), arm_unsat).expect("arm witness");
    let arm_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::MachoArm64, src_arm, &macho, &arm_wit).expect("arm cert");
    let bundled_macho = append_macho_icf_trailer(&macho, &arm_cert).expect("bundle macho");
    let sum_arm = verify_icf_bytes(&bundled_macho, Some(src_arm)).expect("verify_icf macho-arm64");
    assert_eq!(sum_arm.container, IcfContainer::MachoArm64);
    assert_eq!(sum_arm.target, IcfTarget::MachoArm64);
    assert!(sum_arm.z3_unsat && sum_arm.source_checked);

    // 1-bit tamper on Mach-O code fails closed
    let mut bad_macho = bundled_macho.clone();
    bad_macho[32] ^= 0x01;
    assert!(verify_icf_bytes(&bad_macho, Some(src_arm)).is_err());

    // 2. Live Z3 QF_BV byte-decoded TV for Apple Metal `ZMTL0001` (`MacI16` + `WidenI16ToI32`) + `verify-icf`
    let mtl_ops = [
        MetalOp::MacI16 { rd: 0, ra: 1, rb: 2 },
        MetalOp::WidenI16ToI32 { rd: 0, rs: 0 },
        MetalOp::TgBarrier,
        MetalOp::Ret,
    ];
    let zmtl = build_zmtl_container(2048, &mtl_ops).expect("build ZMTL");
    let expected_mtl_smt = "((_ sign_extend 16) (bvadd ((_ extract 15 0) p0) (bvmul ((_ extract 15 0) p1) ((_ extract 15 0) p2))))";
    let (mtl_unsat, mtl_smt) = verify_metal_bytes_z3(&zmtl, expected_mtl_smt).expect("live Z3 Metal TV");
    assert!(mtl_unsat, "Metal ZMTL TV must be unsat");

    // Negative counterfactual: wrong Metal spec must fail TV
    let (mtl_bad, _) = verify_metal_bytes_z3(&zmtl, "(bvadd p0 p1)").expect("live Z3 Metal knockout");
    assert!(!mtl_bad, "wrong Metal spec must fail TV");
    assert_ne!(mtl_unsat, mtl_bad);

    let src_mtl = b"kernel void metal_mac_i16(short p0, short p1, short p2)";
    let mtl_wit = VerifiedZ3Witness::from_live_verdict(mtl_smt.as_bytes(), mtl_unsat).expect("mtl witness");
    let mtl_cert = IsCompiledFromCert::seal_with_witness(IcfTarget::MetalAir, src_mtl, &zmtl, &mtl_wit).expect("mtl cert");
    let bundled_zmtl = append_zmtl_icf_trailer(&zmtl, &mtl_cert).expect("bundle zmtl");
    let sum_mtl = verify_icf_bytes(&bundled_zmtl, Some(src_mtl)).expect("verify_icf metal-zmtl");
    assert_eq!(sum_mtl.container, IcfContainer::MetalZmtl);
    assert_eq!(sum_mtl.target, IcfTarget::MetalAir);
    assert!(sum_mtl.z3_unsat && sum_mtl.source_checked);

    // 1-bit tamper on ZMTL bytecode fails closed
    let mut bad_zmtl = bundled_zmtl.clone();
    bad_zmtl[16] ^= 0x01;
    assert!(verify_icf_bytes(&bad_zmtl, Some(src_mtl)).is_err());
}

#[test]
fn law_wasm32_machine_loop_simd128_z3_tv_icf_and_node_v8_parity() {
    // 1. Factorial loop in real W3C Wasm32 bytecode: (param i64) (result i64) (local i64)
    let fact_ops = [
        WasmExecOp::I64Const(1),
        WasmExecOp::LocalSet(1), // acc = 1
        WasmExecOp::Block,
        WasmExecOp::Loop,
        WasmExecOp::LocalGet(0),
        WasmExecOp::I64Eqz,
        WasmExecOp::BrIf(1), // break if n == 0
        WasmExecOp::LocalGet(1),
        WasmExecOp::LocalGet(0),
        WasmExecOp::I64Mul,
        WasmExecOp::LocalSet(1),
        WasmExecOp::LocalGet(0),
        WasmExecOp::I64Const(1),
        WasmExecOp::I64Sub,
        WasmExecOp::LocalSet(0),
        WasmExecOp::Br(0),
        WasmExecOp::End,
        WasmExecOp::End,
        WasmExecOp::LocalGet(1),
        WasmExecOp::End,
    ];
    let mut raw_ops = Vec::new();
    for &op in &fact_ops { encode_wasm_op(op, &mut raw_ops); }
    assert_eq!(decode_wasm_ops(&raw_ops).expect("decode wasm ops"), fact_ops);

    let mut wm = Wasm32Machine::new(1, 16, vec![WasmVal::I64(7), WasmVal::I64(0)]).expect("init wasm");
    let (_, res7) = wm.run(&fact_ops, 256).expect("wasm fact 7");
    assert_eq!(res7, Some(WasmVal::I64(5040)));

    let mut wm6 = Wasm32Machine::new(1, 16, vec![WasmVal::I64(6), WasmVal::I64(0)]).expect("init wasm 6");
    let (_, res6) = wm6.run(&fact_ops, 256).expect("wasm fact 6");
    assert_eq!(res6, Some(WasmVal::I64(720)));
    assert_ne!(res7, res6);

    // 2. W3C SIMD128 (i16x8.mul + i16x8.add + v128.load/store) + linear memory OOB trap knockout
    let simd_ops = [
        WasmExecOp::I32Const(32), // dst addr
        WasmExecOp::I32Const(0),
        WasmExecOp::V128Load { align: 4, offset: 0 },
        WasmExecOp::I32Const(16),
        WasmExecOp::V128Load { align: 4, offset: 0 },
        WasmExecOp::I16x8Mul,
        WasmExecOp::V128Const([0x0001_0001_0001_0001, 0x0001_0001_0001_0001]),
        WasmExecOp::I16x8Add,
        WasmExecOp::V128Store { align: 4, offset: 0 },
        WasmExecOp::I32Const(32),
        WasmExecOp::I64Load { align: 3, offset: 0 },
        WasmExecOp::End,
    ];
    let mut simd_raw = Vec::new();
    for &op in &simd_ops { encode_wasm_op(op, &mut simd_raw); }
    assert_eq!(decode_wasm_ops(&simd_raw).expect("decode simd128"), simd_ops);

    let mut sm = Wasm32Machine::new(1, 16, vec![]).expect("init simd wasm");
    let a: [i16; 8] = [2, -3, 4, -5, 6, 7, 8, -9];
    let b: [i16; 8] = [10, 20, -3, 4, 5, -6, 7, 8];
    for i in 0..8 {
        sm.memory[i * 2..i * 2 + 2].copy_from_slice(&a[i].to_le_bytes());
        sm.memory[16 + i * 2..16 + i * 2 + 2].copy_from_slice(&b[i].to_le_bytes());
    }
    let (_, simd_lo_val) = sm.run(&simd_ops, 64).expect("simd128 run");
    for i in 0..8 {
        let got = i16::from_le_bytes([sm.memory[32 + i * 2], sm.memory[32 + i * 2 + 1]]);
        assert_eq!(got, a[i].wrapping_mul(b[i]).wrapping_add(1), "SIMD128 lane {i}");
    }
    assert!(simd_lo_val.is_some());

    // Negative knockout: linear memory OOB read at 65536 traps fail-closed
    let oob_ops = [
        WasmExecOp::I32Const(WASM_PAGE_BYTES as i32),
        WasmExecOp::I32Load { align: 2, offset: 0 },
        WasmExecOp::End,
    ];
    let mut om = Wasm32Machine::new(1, 1, vec![]).expect("init oob");
    assert!(om.run(&oob_ops, 16).is_err(), "OOB linear memory must trap");

    // 3. Live Z3 QF_BV byte-decoded TV for Wasm32 (`i64.eq` + `select` + `i64.shl`) + `zero.icf`
    let tv_ops = [
        WasmExecOp::LocalGet(0),
        WasmExecOp::LocalGet(1),
        WasmExecOp::I64Add, // v1 = p0 + p1
        WasmExecOp::LocalGet(0),
        WasmExecOp::LocalGet(1),
        WasmExecOp::I64Xor, // v2 = p0 ^ p1
        WasmExecOp::LocalGet(0),
        WasmExecOp::LocalGet(1),
        WasmExecOp::I64Eq,  // cond = (p0 == p1)
        WasmExecOp::Select, // (p0 == p1) ? (p0 + p1) : (p0 ^ p1)
        WasmExecOp::End,
    ];
    let mut tv_raw = Vec::new();
    for &op in &tv_ops { encode_wasm_op(op, &mut tv_raw); }
    let exp_smt = "(ite (= p0 p1) (bvadd p0 p1) (bvxor p0 p1))";
    let (w_unsat, w_smt) = verify_wasm32_machine_z3(&tv_raw, 2, exp_smt).expect("live Z3 Wasm32 TV");
    assert!(w_unsat, "Wasm32 machine TV must be unsat");
    let (w_bad, _) = verify_wasm32_machine_z3(&tv_raw, 2, "(bvadd p0 p1)").expect("live Z3 Wasm32 knockout");
    assert!(!w_bad && w_unsat != w_bad);

    let wasm_mod = build_wasm32_module(&[0x7E, 0x7E], &[0x7E], &[], &tv_ops);
    let src_w = b"fn wasm_sel(p0: i64, p1: i64) -> i64";
    let wit = VerifiedZ3Witness::from_live_verdict(w_smt.as_bytes(), w_unsat).expect("wasm witness");
    let cert = IsCompiledFromCert::seal_with_witness(IcfTarget::Wasm32Simd128, src_w, &wasm_mod, &wit).expect("wasm cert");
    let bundled = append_wasm_icf_section(&wasm_mod, &cert).expect("append zero.icf");
    let sum = verify_icf_bytes(&bundled, Some(src_w)).expect("verify_icf wasm32");
    assert_eq!(sum.container, IcfContainer::Wasm32);
    assert_eq!(sum.target, IcfTarget::Wasm32Simd128);
    assert!(sum.z3_unsat && sum.source_checked);

    // 4. Live differential parity check against real Node/V8 WebAssembly.Instance (if `node` present)
    let fact_mod = build_wasm32_module(&[0x7E], &[0x7E], &[(1, 0x7E)], &fact_ops);
    let hex_fact: String = fact_mod.iter().map(|b| format!("{b:02x}")).collect();
    if let Ok(out) = std::process::Command::new("node")
        .args([
            "-e",
            &format!(
                "const b=Buffer.from('{hex_fact}','hex');const m=new WebAssembly.Instance(new WebAssembly.Module(b));console.log(m.exports.run(7n).toString()+','+m.exports.run(6n).toString());"
            ),
        ])
        .output()
    {
        assert!(out.status.success(), "Node V8 WebAssembly.Instance failed: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(txt, "5040,720", "Wasm32Machine must match real Node V8 WebAssembly.Instance bit-for-bit");
    }
}
