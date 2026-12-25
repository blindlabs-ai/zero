// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! End-to-end and counterfactual verification laws for the extended Apple M2 Max G14X AGX
//! backend (`isa`, `eval`, `binarch`, `grid_lower`):
//! 1. Exact encode/decode roundtrip for loops, branches, comparisons, float conversions, 2D SRs.
//! 2. Multi-buffer 1D residual add (`Gamma` bounds guard) + 2D matrix multiply (`Theta` loop)
//!    compiled from RVSDG -> G14X machine code + MSL + multi-slice driver `MTLBinaryArchive`.
//! 3. Full 2D-grid software interpreter parity vs exact CPU reference + counterfactual knockouts.
//! 4. Driver metadata envelope inspection (`AIR64` + `APPLE_GPU` `cpusub=0x1b2` `filetype=13`)
//!    and fail-closed `inject_agx_code_in_place` overflow rejection.

use std::collections::BTreeMap;

use zero::asm::agx::{
    AGX_DEFAULT_FUEL, AGX_SR_GID_Y, AGX_SR_GID_Z, AGX_SR_TG_ID_Y, AGX_SR_THREAD_IN_TG,
    AgxBuffer, AgxDevice, AgxDispatchConfig, AgxGridSpec, AgxInsn, CPU_SUBTYPE_APPLE_G14X,
    FCVT_F32_TO_I32, FCVT_FNEG32, FCVT_FRSQRT32, FCVT_FSQRT32, FCVT_I32_TO_F32, FCVT_U32_TO_F32,
    ICMP_EQ, ICMP_LTU, MH_GPU_BINARCH, SHIFT_MODE_REG_ASHR, compile_grid_rvsdg_to_agx_g14x,
    decode_agx_insn, encode_agx_fcvt, encode_agx_fdiv32, encode_agx_fsub32, encode_agx_get_sr,
    encode_agx_icmp, encode_agx_ishl, encode_agx_jmp_if_nz, encode_agx_jmp_if_zero,
    encode_agx_jmp_rel, encode_agx_mov, encode_agx_select, eval_agx_g14x_grid,
    inject_agx_code_in_place, inspect_agx_binarch_envelope, locate_agx_code,
};
use zero::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain,
};

#[test]
fn law1_extended_agx_isa_encode_decode_roundtrip_and_counterfactual() {
    let cases: Vec<(Vec<u8>, AgxInsn)> = vec![
        (
            encode_agx_get_sr(3, AGX_SR_GID_Y).unwrap().to_vec(),
            AgxInsn::GetSr { dst: 3, sr: AGX_SR_GID_Y },
        ),
        (
            encode_agx_get_sr(4, AGX_SR_GID_Z).unwrap().to_vec(),
            AgxInsn::GetSr { dst: 4, sr: AGX_SR_GID_Z },
        ),
        (
            encode_agx_get_sr(5, AGX_SR_TG_ID_Y).unwrap().to_vec(),
            AgxInsn::GetSr { dst: 5, sr: AGX_SR_TG_ID_Y },
        ),
        (
            encode_agx_get_sr(6, AGX_SR_THREAD_IN_TG).unwrap().to_vec(),
            AgxInsn::GetSr { dst: 6, sr: AGX_SR_THREAD_IN_TG },
        ),
        (
            encode_agx_mov(7, 2).unwrap().to_vec(),
            AgxInsn::Mov { dst: 7, src: 2 },
        ),
        (
            encode_agx_jmp_rel(-24).to_vec(),
            AgxInsn::JmpRel { delta_bytes: -24 },
        ),
        (
            encode_agx_jmp_if_zero(5, 48).unwrap().to_vec(),
            AgxInsn::JmpIfZero { cond: 5, delta_bytes: 48 },
        ),
        (
            encode_agx_jmp_if_nz(6, -32).unwrap().to_vec(),
            AgxInsn::JmpIfNonZero { cond: 6, delta_bytes: -32 },
        ),
    ];
    for (bytes, expected) in &cases {
        let (len, got) = decode_agx_insn(bytes, 0);
        assert_eq!(len, bytes.len());
        assert_eq!(&got, expected);
    }

    let icmp_b = encode_agx_icmp(9, 1, 2, ICMP_LTU).unwrap();
    let (l_cmp, d_cmp) = decode_agx_insn(&icmp_b, 0);
    assert_eq!(l_cmp, 8);
    assert!(matches!(d_cmp, AgxInsn::ICmp { dst: 9, src_a: 1, src_b: 2, cond: ICMP_LTU, .. }));

    let sel_b = encode_agx_select(10, 9, 3, 4).unwrap();
    let (l_sel, d_sel) = decode_agx_insn(&sel_b, 0);
    assert_eq!(l_sel, 8);
    assert!(matches!(d_sel, AgxInsn::Select { dst: 10, cond: 9, t_val: 3, f_val: 4, .. }));

    let fsub_b = encode_agx_fsub32(11, 1, 2).unwrap();
    assert!(matches!(decode_agx_insn(&fsub_b, 0).1, AgxInsn::FSub32 { dst: 11, src_a: 1, src_b: 2, .. }));
    let fdiv_b = encode_agx_fdiv32(12, 1, 2).unwrap();
    assert!(matches!(decode_agx_insn(&fdiv_b, 0).1, AgxInsn::FDiv32 { dst: 12, src_a: 1, src_b: 2, .. }));

    for mode in [
        FCVT_I32_TO_F32,
        FCVT_U32_TO_F32,
        FCVT_F32_TO_I32,
        FCVT_FRSQRT32,
        FCVT_FSQRT32,
        FCVT_FNEG32,
    ] {
        let b = encode_agx_fcvt(13, 2, mode).unwrap();
        assert_eq!(decode_agx_insn(&b, 0), (4, AgxInsn::FCvt { dst: 13, src: 2, mode }));
    }

    let ashr_b = encode_agx_ishl(14, 1, 2, SHIFT_MODE_REG_ASHR, 0).unwrap();
    assert!(matches!(
        decode_agx_insn(&ashr_b, 0).1,
        AgxInsn::IShl { dst: 14, mode: SHIFT_MODE_REG_ASHR, .. }
    ));

    // Counterfactual: different condition codes produce distinct encodings.
    assert_ne!(
        encode_agx_icmp(9, 1, 2, ICMP_LTU).unwrap(),
        encode_agx_icmp(9, 1, 2, ICMP_EQ).unwrap()
    );
}

/// Build an RVSDG 2D matrix multiply kernel `C[gy * N + gx] = sum_{k=0..K-1} A[gy * K + k] * B[gx * K + k]`
/// with 3 device buffers (`A`, `B`, `C`), 2D grid coordinates (`gx`, `gy`), uniform dims `(M, N, K)`,
/// and a `Theta` accumulation loop.
fn build_2d_matmul_rvsdg() -> Function {
    let mut f = Function::new("agx_i32_matmul_2d");
    let buf_a = f.add_buf(BufDecl {
        id: 0,
        name: "a".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let buf_b = f.add_buf(BufDecl {
        id: 1,
        name: "b".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::I32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let buf_c = f.add_buf(BufDecl {
        id: 2,
        name: "c".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 2,
    });

    // Params: gx, gy, n_cols, k_dim
    let p_gx = f.add_param("gx", ElemTy::U32, ValueDomain::top());
    let p_gy = f.add_param("gy", ElemTy::U32, ValueDomain::top());
    let p_n = f.add_param("n_cols", ElemTy::U32, ValueDomain::top());
    let p_k = f.add_param("k_dim", ElemTy::U32, ValueDomain::top());

    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let zero_u = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
    let zero_i = f.push_node(0, ElemTy::I32, Op::ConstInt(0));
    let row_a = f.push_node(0, ElemTy::U32, Op::Mul(p_gy, p_k));
    let row_b = f.push_node(0, ElemTy::U32, Op::Mul(p_gx, p_k));

    // Theta loop carrying (k_idx, acc, row_a, row_b, k_dim)
    let body_rid = f.new_region(0, RegionKind::ThetaBody { theta_node: 0 });
    let b_k = f.add_region_arg(body_rid, ElemTy::U32, None);
    let b_acc = f.add_region_arg(body_rid, ElemTy::I32, None);
    let b_ra = f.add_region_arg(body_rid, ElemTy::U32, None);
    let b_rb = f.add_region_arg(body_rid, ElemTy::U32, None);
    let b_kdim = f.add_region_arg(body_rid, ElemTy::U32, None);

    let idx_a = f.push_node(body_rid, ElemTy::U32, Op::Add(b_ra, b_k));
    let idx_b = f.push_node(body_rid, ElemTy::U32, Op::Add(b_rb, b_k));
    let va = f.push_node(body_rid, ElemTy::I32, Op::Load { mem: mem0, buf: buf_a, idx: idx_a });
    let vb = f.push_node(body_rid, ElemTy::I32, Op::Load { mem: mem0, buf: buf_b, idx: idx_b });
    let prod = f.push_node(body_rid, ElemTy::I32, Op::Mul(va, vb));
    let next_acc = f.push_node(body_rid, ElemTy::I32, Op::Add(b_acc, prod));
    let one_u = f.push_node(body_rid, ElemTy::U32, Op::ConstInt(1));
    let next_k = f.push_node(body_rid, ElemTy::U32, Op::Add(b_k, one_u));
    let cont = f.push_node(body_rid, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_k, b_kdim));
    f.regions[body_rid].results = vec![cont, next_k, next_acc, b_ra, b_rb, b_kdim];

    let theta = f.push_node(
        0,
        ElemTy::I32,
        Op::Theta {
            inputs: vec![zero_u, zero_i, row_a, row_b, p_k],
            body: body_rid,
            output_tys: vec![ElemTy::U32, ElemTy::I32, ElemTy::U32, ElemTy::U32, ElemTy::U32],
        },
    );
    f.regions[body_rid].kind = RegionKind::ThetaBody { theta_node: theta };
    let final_acc = f.push_node(0, ElemTy::I32, Op::Project { owner: theta, index: 1 });
    let c_row = f.push_node(0, ElemTy::U32, Op::Mul(p_gy, p_n));
    let c_idx = f.push_node(0, ElemTy::U32, Op::Add(c_row, p_gx));
    let mem1 = f.push_node(0, ElemTy::MemToken, Op::Store { mem: mem0, buf: buf_c, idx: c_idx, val: final_acc });
    f.regions[0].results = vec![mem1];
    f.return_tys = vec![ElemTy::MemToken];
    f
}

#[test]
fn law2_2d_matmul_theta_loop_compiles_and_executes_bit_exact_with_driver_envelope() {
    let f = build_2d_matmul_rvsdg();
    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile 2D matmul grid");

    assert_eq!(art.fn_name, "agx_i32_matmul_2d");
    assert_eq!(art.buffer_count, 3);
    assert_eq!(art.loop_count, 1);
    assert!(art.uses_gid_x && art.uses_gid_y);
    assert!(art.msl.contains("kernel void agx_i32_matmul_2d"));
    assert!(art.msl.contains("for (;;)"));
    assert!(art.msl.contains("_gid.x") && art.msl.contains("_gid.y"));

    // Verify full M2 Max driver metadata envelope (`nfat=2`, AIR64 + APPLE_GPU G14X filetype=13).
    let env = inspect_agx_binarch_envelope(&art.binarch_bytes).expect("inspect driver envelope");
    assert_eq!(env.nfat, 2);
    assert!(env.has_air64_slice && env.has_apple_gpu_slice);
    assert_eq!(env.gpu_cpusubtype, CPU_SUBTYPE_APPLE_G14X);
    assert_eq!(env.gpu_filetype, MH_GPU_BINARCH);
    assert!(env.has_reflection && env.has_descriptor && env.has_metallib && env.has_uuid);

    // Execute across a 4x3 2D grid (M=3 rows, N=4 cols, K=5 inner dim) and verify bit-exact matmul.
    let (m, n, k) = (3usize, 4usize, 5usize);
    let a_vals: Vec<i32> = (0..m * k).map(|i| ((i as i32) * 3) - 7).collect();
    let b_vals: Vec<i32> = (0..n * k).map(|i| ((i as i32) * 5) - 11).collect();
    let mut bufs = BTreeMap::new();
    bufs.insert(0u8, a_vals.iter().map(|&v| v as u32).collect());
    bufs.insert(1u8, b_vals.iter().map(|&v| v as u32).collect());
    bufs.insert(2u8, vec![0u32; m * n]);

    let steps = eval_agx_g14x_grid(
        &art.agx_code,
        &mut bufs,
        &[n as u32, k as u32],
        AgxGridSpec::grid_2d(n as u32, m as u32, 4, 3),
        AGX_DEFAULT_FUEL,
    )
    .expect("eval 2D matmul grid");
    assert!(steps > (m * n * k) as u64);

    let got_c: Vec<i32> = bufs[&2u8].iter().map(|&u| u as i32).collect();
    let mut expected_c = vec![0i32; m * n];
    for gy in 0..m {
        for gx in 0..n {
            let mut acc = 0i32;
            for kk in 0..k {
                acc = acc.wrapping_add(a_vals[gy * k + kk].wrapping_mul(b_vals[gx * k + kk]));
            }
            expected_c[gy * n + gx] = acc;
        }
    }
    assert_eq!(got_c, expected_c);

    // Counterfactual knockout: mutate 1 element of A -> C must change.
    let mut a_mut = a_vals.clone();
    a_mut[0] = a_mut[0].wrapping_add(17);
    let mut bufs2 = BTreeMap::new();
    bufs2.insert(0u8, a_mut.iter().map(|&v| v as u32).collect());
    bufs2.insert(1u8, b_vals.iter().map(|&v| v as u32).collect());
    bufs2.insert(2u8, vec![0u32; m * n]);
    eval_agx_g14x_grid(
        &art.agx_code,
        &mut bufs2,
        &[n as u32, k as u32],
        AgxGridSpec::grid_2d(n as u32, m as u32, 4, 3),
        AGX_DEFAULT_FUEL,
    )
    .expect("eval counterfactual matmul");
    assert_ne!(bufs2[&2u8], bufs[&2u8]);

    // In-place template injection + fail-closed oversize knockout.
    let smaller_code = vec![0x88u8, 0x00u8];
    let injected = inject_agx_code_in_place(&art.binarch_bytes, &smaller_code)
        .expect("inject smaller code");
    let span = locate_agx_code(&injected).expect("locate injected");
    assert_eq!(&injected[span.file_off + span.main_rel..span.file_off + span.main_rel + 2], &[0x88, 0x00]);
    let oversized = vec![0x88u8; art.agx_code.len() + 64];
    assert!(inject_agx_code_in_place(&art.binarch_bytes, &oversized).is_err());

    // Direct MTLBinaryArchive dispatch on full AgxDevice emulator matches CPU reference bit-exact.
    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_u32(&a_vals.iter().map(|&v| v as u32).collect::<Vec<_>>()));
    dev.bind_buffer(1, AgxBuffer::from_u32(&b_vals.iter().map(|&v| v as u32).collect::<Vec<_>>()));
    dev.bind_buffer(2, AgxBuffer::zeroed(m * n * 4));
    dev.set_uniforms(&[n as u32, k as u32]).unwrap();
    let dstats = dev
        .dispatch_binarch(
            &art.binarch_bytes,
            AgxDispatchConfig::threads([n as u32, m as u32, 1], [4, 3, 1], 0),
        )
        .expect("AgxDevice::dispatch_binarch 2D matmul");
    assert_eq!(dstats.threadgroups_executed, 1);
    let dev_c: Vec<i32> = dev.buffer(2).unwrap().to_u32_vec().into_iter().map(|u| u as i32).collect();
    assert_eq!(dev_c, expected_c);
}

#[test]
fn law3_gamma_branch_compiles_and_dispatches_via_binarch_with_counterfactual() {
    let mut f = Function::new("agx_gamma_threshold");
    let buf_in = f.add_buf(BufDecl {
        id: 0,
        name: "src".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let buf_out = f.add_buf(BufDecl {
        id: 1,
        name: "dst".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let p_thresh = f.add_param("thresh", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let x = f.push_node(0, ElemTy::U32, Op::Load { mem: mem0, buf: buf_in, idx: p_gid });
    let is_hi = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Gt, x, p_thresh));

    let r_false = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
    let rf_x = f.add_region_arg(r_false, ElemTy::U32, None);
    let c1 = f.push_node(r_false, ElemTy::U32, Op::ConstInt(1));
    let rf_res = f.push_node(r_false, ElemTy::U32, Op::Add(rf_x, c1));
    f.regions[r_false].results = vec![rf_res];

    let r_true = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
    let rt_x = f.add_region_arg(r_true, ElemTy::U32, None);
    let c2 = f.push_node(r_true, ElemTy::U32, Op::ConstInt(2));
    let rt_res = f.push_node(r_true, ElemTy::U32, Op::Mul(rt_x, c2));
    f.regions[r_true].results = vec![rt_res];

    let gamma = f.push_node(
        0,
        ElemTy::U32,
        Op::Gamma {
            pred: is_hi,
            inputs: vec![x],
            branches: vec![r_false, r_true],
            output_tys: vec![ElemTy::U32],
        },
    );
    f.regions[r_false].kind = RegionKind::GammaBranch { gamma_node: gamma, branch_idx: 0 };
    f.regions[r_true].kind = RegionKind::GammaBranch { gamma_node: gamma, branch_idx: 1 };
    let y = f.push_node(0, ElemTy::U32, Op::Project { owner: gamma, index: 0 });
    let mem1 = f.push_node(0, ElemTy::MemToken, Op::Store { mem: mem0, buf: buf_out, idx: p_gid, val: y });
    f.regions[0].results = vec![mem1];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile gamma kernel");
    assert_eq!(art.branch_count, 1);

    let input: Vec<u32> = vec![1, 5, 10, 15, 20, 3, 9, 100];
    let run_once = |thresh: u32| -> Vec<u32> {
        let mut dev = AgxDevice::new();
        dev.bind_buffer(0, AgxBuffer::from_u32(&input));
        dev.bind_buffer(1, AgxBuffer::zeroed(input.len() * 4));
        dev.set_uniforms(&[thresh]).unwrap();
        dev.dispatch_binarch(
            &art.binarch_bytes,
            AgxDispatchConfig::threads([input.len() as u32, 1, 1], [8, 1, 1], 0),
        )
        .expect("dispatch_binarch gamma");
        dev.buffer(1).unwrap().to_u32_vec()
    };

    let out_t10 = run_once(10);
    let expected: Vec<u32> = input.iter().map(|&v| if v > 10 { v * 2 } else { v + 1 }).collect();
    assert_eq!(out_t10, expected);
    // Counterfactual: raising threshold changes output.
    assert_ne!(run_once(10), run_once(100));
}

#[test]
fn law4_divergent_theta_loop_per_lane_trip_counts_exact() {
    // Lane `gid` runs a divergent number of loop iterations `n = trips[gid]` (1..=8),
    // computing `out[gid] = sum_{k=0..n-1} (k + 1) = n * (n + 1) / 2` inside ONE SIMDgroup.
    let mut f = Function::new("agx_divergent_triangle_sum");
    let buf_n = f.add_buf(BufDecl {
        id: 0,
        name: "trips".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let buf_out = f.add_buf(BufDecl {
        id: 1,
        name: "out".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let limit = f.push_node(0, ElemTy::U32, Op::Load { mem: mem0, buf: buf_n, idx: p_gid });
    let zero = f.push_node(0, ElemTy::U32, Op::ConstInt(0));

    let body = f.new_region(0, RegionKind::ThetaBody { theta_node: 0 });
    let bk = f.add_region_arg(body, ElemTy::U32, None);
    let bacc = f.add_region_arg(body, ElemTy::U32, None);
    let blim = f.add_region_arg(body, ElemTy::U32, None);
    let one = f.push_node(body, ElemTy::U32, Op::ConstInt(1));
    let k1 = f.push_node(body, ElemTy::U32, Op::Add(bk, one));
    let next_acc = f.push_node(body, ElemTy::U32, Op::Add(bacc, k1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, k1, blim));
    f.regions[body].results = vec![cont, k1, next_acc, blim];

    let theta = f.push_node(
        0,
        ElemTy::U32,
        Op::Theta {
            inputs: vec![zero, zero, limit],
            body,
            output_tys: vec![ElemTy::U32, ElemTy::U32, ElemTy::U32],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let res = f.push_node(0, ElemTy::U32, Op::Project { owner: theta, index: 1 });
    let mem1 = f.push_node(0, ElemTy::MemToken, Op::Store { mem: mem0, buf: buf_out, idx: p_gid, val: res });
    f.regions[0].results = vec![mem1];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile divergent theta");
    let trips: Vec<u32> = vec![1, 5, 2, 8, 3, 7, 4, 6];
    let mut dev = AgxDevice::new();
    dev.bind_buffer(0, AgxBuffer::from_u32(&trips));
    dev.bind_buffer(1, AgxBuffer::zeroed(trips.len() * 4));
    dev.dispatch_binarch(
        &art.binarch_bytes,
        AgxDispatchConfig::threads([trips.len() as u32, 1, 1], [8, 1, 1], 0),
    )
    .expect("dispatch divergent theta");
    let got = dev.buffer(1).unwrap().to_u32_vec();
    let expected: Vec<u32> = trips.iter().map(|&n| n * (n + 1) / 2).collect();
    assert_eq!(got, expected);

    // Counterfactual: changing lane 0 trip count changes lane 0 output without disturbing lane 3.
    let mut trips2 = trips.clone();
    trips2[0] = 9;
    let mut dev2 = AgxDevice::new();
    dev2.bind_buffer(0, AgxBuffer::from_u32(&trips2));
    dev2.bind_buffer(1, AgxBuffer::zeroed(trips2.len() * 4));
    dev2.dispatch_binarch(
        &art.binarch_bytes,
        AgxDispatchConfig::threads([trips2.len() as u32, 1, 1], [8, 1, 1], 0),
    )
    .unwrap();
    let got2 = dev2.buffer(1).unwrap().to_u32_vec();
    assert_ne!(got2, got);
    assert_eq!(got2[0], 45);
    assert_eq!(got2[3], got[3]);
}
