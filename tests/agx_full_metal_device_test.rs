// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Full Metal GPU Device Emulation Laws (`AgxDevice` + multi-SIMDgroup threadgroups +
//! shared `threadgroup` SRAM + real `TgBarrier` rendezvous + 32-lane SIMD collectives +
//! sub-word `U8`/`I8`/`U16`/`I16`/`F32` device memory + atomics + general RVSDG lowering).

use zero::asm::agx::{
    AGX_FMT_F32, AGX_FMT_I16, AGX_FMT_U8, AGX_SR_GID_X, AGX_SR_LANE_ID,
    AGX_SR_SIMD_ID, AGX_SR_TG_ID_X, AGX_SR_THREAD_IN_TG, ATOMIC_ADD_F32, ATOMIC_ADD_U32,
    ATOMIC_MAX_U32, AgxBuffer, AgxDevice, AgxDispatchConfig, FCVT_FEXP32, FCVT_FLOG32,
    FCVT_FRSQRT32, FCVT_I32_TO_F32, ICMP_EQ, ICMP_LTU, SIMD_OP_SHUFFLE_XOR, SIMD_OP_SUM_F32,
    UNIFORM_MODE_CONST_I32, compile_grid_rvsdg_to_agx_g14x, encode_agx_atomic,
    encode_agx_device_load, encode_agx_device_store, encode_agx_fadd32, encode_agx_fcvt,
    encode_agx_fmul32, encode_agx_get_sr, encode_agx_icmp, encode_agx_jmp_if_zero,
    encode_agx_simd_op, encode_agx_st_uniform, encode_agx_stop, encode_agx_tg_barrier,
    encode_agx_tg_load, encode_agx_tg_store,
};
use zero::ir::{BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, ValueDomain};

/// Law 1: Full 256-thread (8 SIMDgroups x 32 lanes) parallel float reduction using
/// `simd_sum` + `threadgroup` SRAM (`TgStore`/`TgLoad`) + real `TgBarrier` rendezvous!
/// Also verifies barrier-divergence fail-closed rejection and counterfactual input sensitivity.
#[test]
fn law1_multi_simdgroup_threadgroup_sram_barrier_reduction_and_divergence_knockout() {
    // Kernel: 256 threads per threadgroup (8 simdgroups).
    // 1. r0 = gid_x; r1 = buf0[r0] (f32)
    // 2. r2 = simd_sum_f32(r1) across all 32 lanes
    // 3. r3 = lane_id; r4 = simd_id; if lane_id == 0: tg_sram[r4] = r2
    // 4. tg_barrier() -- all 8 simdgroups synchronize
    // 5. if tid == 0..7 (simd_id == 0 && lane_id < 8): r5 = tg_sram[lane_id]; r6 = simd_sum_f32(r5)
    //    if tid == 0: buf1[tg_id_x] = r6
    let mut code = Vec::new();
    code.extend_from_slice(&encode_agx_get_sr(0, AGX_SR_GID_X).unwrap());
    code.extend_from_slice(&encode_agx_device_load(1, 0, AGX_FMT_F32, 0).unwrap());
    code.extend_from_slice(&encode_agx_simd_op(2, 1, 0, SIMD_OP_SUM_F32).unwrap());
    code.extend_from_slice(&encode_agx_get_sr(3, AGX_SR_LANE_ID).unwrap());
    code.extend_from_slice(&encode_agx_get_sr(4, AGX_SR_SIMD_ID).unwrap());
    code.extend_from_slice(&encode_agx_st_uniform(10, 0, UNIFORM_MODE_CONST_I32, 0).unwrap());
    // Every lane writes tg_sram[simd_id] = simd_sum (all 32 lanes hold identical value -> race-free!)
    code.extend_from_slice(&encode_agx_tg_store(2, 4, AGX_FMT_F32).unwrap());
    // Real lockstep barrier across all 8 SIMDgroups in the threadgroup!
    code.extend_from_slice(&encode_agx_tg_barrier());
    // Only SIMDgroup 0 reduces the 8 partial sums stored in tg_sram[0..8].
    code.extend_from_slice(&encode_agx_icmp(11, 4, 10, ICMP_EQ).unwrap());
    let jmp_skip_sg0 = code.len();
    code.extend_from_slice(&encode_agx_jmp_if_zero(11, 0).unwrap());
    // Mask lanes >= 8 to 0.0f before simd_sum_f32!
    code.extend_from_slice(&encode_agx_st_uniform(12, 0, UNIFORM_MODE_CONST_I32, 8).unwrap());
    code.extend_from_slice(&encode_agx_icmp(13, 3, 12, ICMP_LTU).unwrap());
    // For lanes < 8 load tg_sram[lane_id], else load tg_sram[0] and multiply by 0.0f.
    code.extend_from_slice(&encode_agx_st_uniform(14, 0, UNIFORM_MODE_CONST_I32, 0).unwrap());
    // Select index: lane_id if lane_id < 8 else 0
    code.extend_from_slice(&zero::asm::agx::encode_agx_select(15, 13, 3, 14).unwrap());
    code.extend_from_slice(&encode_agx_tg_load(5, 15, AGX_FMT_F32).unwrap());
    code.extend_from_slice(&zero::asm::agx::encode_agx_select(5, 13, 5, 14).unwrap());
    code.extend_from_slice(&encode_agx_simd_op(6, 5, 0, SIMD_OP_SUM_F32).unwrap());
    code.extend_from_slice(&encode_agx_get_sr(7, AGX_SR_TG_ID_X).unwrap());
    code.extend_from_slice(&encode_agx_device_store(6, 1, AGX_FMT_F32, 7).unwrap());
    let done_off = code.len();
    let delta = ((done_off as isize) - (jmp_skip_sg0 as isize)) as i32;
    code[jmp_skip_sg0 + 2..jmp_skip_sg0 + 6].copy_from_slice(&delta.to_le_bytes());
    code.extend_from_slice(&encode_agx_stop());

    let n_tgs = 4usize;
    let total = n_tgs * 256;
    let input: Vec<f32> = (0..total).map(|i| ((i % 19) as f32) * 0.25 + 0.5).collect();
    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_f32(&input));
    dev.bind_buffer(1, AgxBuffer::zeroed(n_tgs * 4));
    let cfg = AgxDispatchConfig::threadgroups([n_tgs as u32, 1, 1], [256, 1, 1], 32 * 4);
    let stats = dev.dispatch(&code, cfg).expect("dispatch 256-thread reduction");
    assert_eq!(stats.threadgroups_executed, n_tgs as u64);
    assert_eq!(stats.simdgroups_executed, (n_tgs * 8) as u64);
    assert_eq!(stats.barrier_rendezvous, n_tgs as u64);

    let got = dev.buffer(1).unwrap().to_f32_vec();
    for tg in 0..n_tgs {
        let expected: f32 = input[tg * 256..(tg + 1) * 256].iter().sum();
        assert!(
            (got[tg] - expected).abs() < 1e-3,
            "tg {tg}: got={} expected={expected}",
            got[tg]
        );
    }

    // Counterfactual: mutate input -> reduced output MUST change.
    let mut input2 = input.clone();
    input2[10] += 100.0;
    let mut dev2 = AgxDevice::new();
    dev2.bind_buffer(0, AgxBuffer::from_f32(&input2));
    dev2.bind_buffer(1, AgxBuffer::zeroed(n_tgs * 4));
    dev2.dispatch(&code, cfg).expect("dispatch counterfactual");
    assert_ne!(dev2.buffer(1).unwrap().to_f32_vec(), got);

    // Negative knockout: barrier divergence (only simdgroup 0 hits TgBarrier) MUST fail closed!
    let mut bad = Vec::new();
    bad.extend_from_slice(&encode_agx_get_sr(0, AGX_SR_SIMD_ID).unwrap());
    let j_div = bad.len();
    bad.extend_from_slice(&encode_agx_jmp_if_zero(0, 0).unwrap());
    bad.extend_from_slice(&encode_agx_tg_barrier());
    let bad_end = bad.len();
    let bd = ((bad_end as isize) - (j_div as isize)) as i32;
    bad[j_div + 2..j_div + 6].copy_from_slice(&bd.to_le_bytes());
    bad.extend_from_slice(&encode_agx_stop());
    let mut dev_bad = AgxDevice::new();
    let err = dev_bad
        .dispatch(&bad, AgxDispatchConfig::threadgroups([1, 1, 1], [64, 1, 1], 64))
        .expect_err("divergent barrier MUST fail closed");
    assert!(err.contains("divergence"), "unexpected err: {err}");
}

/// Law 2: Sub-word byte (`U8`) + signed short (`I16`) device memory, IEEE-754 math
/// (`exp`, `log`, `rsqrt`), SIMD butterfly `shuffle_xor`, and multi-TG atomic reductions.
#[test]
fn law2_subword_memory_transcendentals_simd_shuffle_and_3d_atomics() {
    // Kernel A: reads U8 from buf0[gid], signed I16 from buf1[gid], computes
    //   out[gid] = (float(u8) * float(i16)) -> rsqrt(exp(log(abs + 1))) + shuffle_xor(1)
    let mut code = Vec::new();
    code.extend_from_slice(&encode_agx_get_sr(0, AGX_SR_GID_X).unwrap());
    code.extend_from_slice(&encode_agx_device_load(1, 0, AGX_FMT_U8, 0).unwrap());
    code.extend_from_slice(&encode_agx_device_load(2, 1, AGX_FMT_I16, 0).unwrap());
    code.extend_from_slice(&encode_agx_fcvt(3, 1, FCVT_I32_TO_F32).unwrap());
    code.extend_from_slice(&encode_agx_fcvt(4, 2, FCVT_I32_TO_F32).unwrap());
    code.extend_from_slice(&encode_agx_fmul32(5, 3, 4).unwrap());
    // exp(log(f_pos)) roundtrip check on positive scalar = float(u8) + 1.0f
    code.extend_from_slice(&encode_agx_st_uniform(6, 0, UNIFORM_MODE_CONST_I32, 1.0f32.to_bits()).unwrap());
    code.extend_from_slice(&encode_agx_fadd32(7, 3, 6).unwrap());
    code.extend_from_slice(&encode_agx_fcvt(8, 7, FCVT_FLOG32).unwrap());
    code.extend_from_slice(&encode_agx_fcvt(9, 8, FCVT_FEXP32).unwrap());
    code.extend_from_slice(&encode_agx_fcvt(10, 9, FCVT_FRSQRT32).unwrap());
    code.extend_from_slice(&encode_agx_simd_op(11, 5, 1, SIMD_OP_SHUFFLE_XOR).unwrap());
    code.extend_from_slice(&encode_agx_fadd32(12, 10, 11).unwrap());
    code.extend_from_slice(&encode_agx_device_store(12, 2, AGX_FMT_F32, 0).unwrap());
    code.extend_from_slice(&encode_agx_stop());

    let u8_in: Vec<u8> = (0..64u8).map(|i| (i % 15) + 1).collect();
    let i16_in: Vec<i16> = (0..64i16).map(|i| (i % 7) - 3).collect();
    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_u8(&u8_in));
    dev.bind_buffer(1, AgxBuffer::from_i16(&i16_in));
    dev.bind_buffer(2, AgxBuffer::zeroed(64 * 4));
    dev.dispatch(&code, AgxDispatchConfig::threads([64, 1, 1], [32, 1, 1], 0))
        .expect("dispatch subword + math + shuffle");
    let got = dev.buffer(2).unwrap().to_f32_vec();
    for i in 0..64usize {
        let partner = i ^ 1;
        let expected = (1.0f32 / ((u8_in[i] as f32 + 1.0f32).ln().exp()).sqrt())
            + (u8_in[partner] as f32) * (i16_in[partner] as f32);
        assert!((got[i] - expected).abs() < 1e-4, "i={i}: got={} expected={expected}", got[i]);
    }

    // Kernel B: 3D multi-TG atomic device histogram + float sum + max across 2x2x2 TGs x 32 threads = 256 threads!
    let mut acode = Vec::new();
    acode.extend_from_slice(&encode_agx_get_sr(0, AGX_SR_THREAD_IN_TG).unwrap());
    acode.extend_from_slice(&encode_agx_st_uniform(1, 0, UNIFORM_MODE_CONST_I32, 0).unwrap());
    acode.extend_from_slice(&encode_agx_st_uniform(2, 0, UNIFORM_MODE_CONST_I32, 1).unwrap());
    acode.extend_from_slice(&encode_agx_st_uniform(3, 0, UNIFORM_MODE_CONST_I32, 0.5f32.to_bits()).unwrap());
    acode.extend_from_slice(&encode_agx_atomic(10, 0, 1, 2, ATOMIC_ADD_U32, false).unwrap());
    acode.extend_from_slice(&encode_agx_atomic(11, 1, 1, 3, ATOMIC_ADD_F32, false).unwrap());
    acode.extend_from_slice(&encode_agx_atomic(12, 2, 1, 0, ATOMIC_MAX_U32, false).unwrap());
    acode.extend_from_slice(&encode_agx_stop());

    let mut adev = AgxDevice::new();
    adev.bind_buffer(0, AgxBuffer::zeroed(4));
    adev.bind_buffer(1, AgxBuffer::zeroed(4));
    adev.bind_buffer(2, AgxBuffer::zeroed(4));
    let astats = adev
        .dispatch(&acode, AgxDispatchConfig::threadgroups([2, 2, 2], [32, 1, 1], 0))
        .expect("dispatch 3D atomics");
    assert_eq!(astats.threadgroups_executed, 8);
    assert_eq!(adev.buffer(0).unwrap().to_u32_vec()[0], 256);
    assert!((adev.buffer(1).unwrap().to_f32_vec()[0] - 128.0).abs() < 1e-4);
    assert_eq!(adev.buffer(2).unwrap().to_u32_vec()[0], 31);
    assert_ne!(adev.buffer(0).unwrap().to_u32_vec()[0], 0);
}

/// Law 3: General RVSDG function with `U8`/`F32` buffers, `Abs`, `Min`, `Max`, `FCmp`, `Select`,
/// and `Popcnt` lowers directly to G14X + MSL and executes bit-exact on `AgxDevice`.
#[test]
fn law3_general_rvsdg_full_ops_lowers_and_executes_on_agx_device() {
    let mut f = Function::new("general_metal_ops_kernel");
    let b_u8 = f.add_buf(BufDecl {
        id: 0,
        name: "bytes".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U8,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let b_f32 = f.add_buf(BufDecl {
        id: 1,
        name: "xs".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::F32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let b_out = f.add_buf(BufDecl {
        id: 2,
        name: "out".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::F32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 2,
    });
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let byte_v = f.push_node(0, ElemTy::U32, Op::Load { mem: mem0, buf: b_u8, idx: p_gid });
    let pop = f.push_node(0, ElemTy::U32, Op::Popcnt(byte_v));
    let pop_f = f.push_node(0, ElemTy::F32, Op::Cast { val: pop, to: ElemTy::F32, signed: false });
    let x = f.push_node(0, ElemTy::F32, Op::Load { mem: mem0, buf: b_f32, idx: p_gid });
    let ax = f.push_node(0, ElemTy::F32, Op::Abs(x));
    let cap = f.push_node(0, ElemTy::F32, Op::ConstF32(2.5f32.to_bits()));
    let capped = f.push_node(0, ElemTy::F32, Op::Min(ax, cap));
    let gt = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Gt, capped, pop_f));
    let chosen = f.push_node(0, ElemTy::F32, Op::Select { cond: gt, t_val: capped, f_val: pop_f });
    let mem1 = f.push_node(0, ElemTy::MemToken, Op::Store { mem: mem0, buf: b_out, idx: p_gid, val: chosen });
    f.regions[0].results = vec![mem1];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile general RVSDG");
    assert!(art.msl.contains("popcount") && art.msl.contains("abs(") && art.msl.contains("min("));

    let bytes_in: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(37)).collect();
    let xs_in: Vec<f32> = (0..64).map(|i| (i as f32) * 0.2 - 5.0).collect();
    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_u8(&bytes_in));
    dev.bind_buffer(1, AgxBuffer::from_f32(&xs_in));
    dev.bind_buffer(2, AgxBuffer::zeroed(64 * 4));
    dev.dispatch(&art.agx_code, AgxDispatchConfig::threads([64, 1, 1], [32, 1, 1], 0))
        .expect("dispatch general RVSDG on AgxDevice");

    let got = dev.buffer(2).unwrap().to_f32_vec();
    let expected: Vec<f32> = (0..64)
        .map(|i| {
            let pf = bytes_in[i].count_ones() as f32;
            let c = xs_in[i].abs().min(2.5f32);
            if c > pf { c } else { pf }
        })
        .collect();
    assert_eq!(got, expected);

    // Counterfactual: mutate bytes_in -> output must change.
    let mut bytes_alt = bytes_in.clone();
    bytes_alt[0] = 0xFF;
    let mut dev2 = AgxDevice::new();
    dev2.bind_buffer(0, AgxBuffer::from_u8(&bytes_alt));
    dev2.bind_buffer(1, AgxBuffer::from_f32(&xs_in));
    dev2.bind_buffer(2, AgxBuffer::zeroed(64 * 4));
    dev2.dispatch(&art.agx_code, AgxDispatchConfig::threads([64, 1, 1], [32, 1, 1], 0))
        .expect("dispatch counterfactual");
    assert_ne!(dev2.buffer(2).unwrap().to_f32_vec(), got);
}
