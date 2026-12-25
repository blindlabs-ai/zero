// Copyright 2026 BlindLabs
#![forbid(unsafe_code)]

//! Lane M_3 Round-2 laws: 100% real `compile_grid_rvsdg_to_agx_g14x(&f)` lowering ->
//! Z3 raw-byte translation validation (`z3_icf == true`) -> 64-lane multi-threadgroup
//! `AgxDevice::dispatch_binarch` differential parity + in-place mutation knockouts on
//! ACTUAL compiler-emitted `art.agx_code` bytes (zero hand-assembled kernel theater!).

use zero::asm::agx::{
    AGX_GRID_DEFAULT_SEED, AGX_SR_GID_X, AGX_SR_GRID_SIZE_Y, AGX_SR_GRID_SIZE_Z, AGX_SR_LID_X,
    ATOMIC_ADD_F32, ATOMIC_ADD_U32, ATOMIC_MAX_U32, AgxBuffer, AgxDevice, AgxDispatchConfig,
    AgxInsn, CompiledAgxGridArtifact, FCVT_FCOS32, FCVT_FEXP32, FCVT_FLOG32, FCVT_FRSQRT32,
    FCVT_FSIN32, FCVT_FSQRT32, SIMD_OP_MAX_F32, SIMD_OP_SHUFFLE_XOR, SIMD_OP_SUM_F32,
    UNIFORM_MODE_POP_MASK, UNIFORM_MODE_PUSH_MASK_NZ, build_agx_driver_binarch,
    compile_grid_rvsdg_to_agx_g14x, decode_agx_insn, encode_agx_get_sr, encode_agx_st_uniform,
    encode_agx_tg_barrier, encode_agx_wait, verify_agx_grid_full, verify_agx_grid_z3_tv,
};
use zero::ir::host_effect::{
    GPU_TAG_ATOMIC_ADD_F32, GPU_TAG_ATOMIC_ADD_U32, GPU_TAG_ATOMIC_MAX_U32,
    GPU_TAG_ATOMIC_MIN_U32, GPU_TAG_ATOMIC_SUB_U32, GPU_TAG_ATOMIC_XCHG_U32, GPU_TAG_FCOS32,
    GPU_TAG_FEXP32, GPU_TAG_FLOG32, GPU_TAG_FRSQRT32, GPU_TAG_FSIN32, GPU_TAG_SIMD_BALLOT,
    GPU_TAG_SIMD_BROADCAST, GPU_TAG_SIMD_MAX_F32, GPU_TAG_SIMD_MIN_F32,
    GPU_TAG_SIMD_PREFIX_SUM_U32, GPU_TAG_SIMD_SHUFFLE_XOR, GPU_TAG_SIMD_SUM_F32,
    GPU_TAG_SIMD_SUM_U32, GPU_TAG_TG_ATOMIC_ADD_F32, GPU_TAG_TG_ATOMIC_ADD_U32,
    GPU_TAG_TG_ATOMIC_MAX_U32, GPU_TAG_TG_ATOMIC_MIN_U32, GPU_TAG_TG_BARRIER,
    GPU_TAG_TG_LOAD_F32, GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_F32, GPU_TAG_TG_STORE_U32,
};
use zero::ir::{BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, ValueDomain};

fn decl_buf(f: &mut Function, id: u8, name: &str, access: BufAccess, elem_ty: ElemTy) {
    f.add_buf(BufDecl {
        id,
        name: name.to_owned(),
        access,
        elem_ty,
        lanes: 0,
        static_len: None,
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: u16::from(id),
    });
}

fn with_patched_code(art: &CompiledAgxGridArtifact, code: Vec<u8>) -> CompiledAgxGridArtifact {
    assert_ne!(code, art.agx_code, "mutation must modify compiled AGX bytes");
    let binarch_bytes =
        build_agx_driver_binarch(&code, &art.fn_name, art.buffer_count as u32, &art.msl);
    let mut out = art.clone();
    out.agx_code = code;
    out.binarch_bytes = binarch_bytes;
    out
}

fn find_insn<P>(code: &[u8], pred: P) -> (usize, usize, AgxInsn)
where
    P: Fn(&AgxInsn) -> bool,
{
    let mut off = 0usize;
    while off < code.len() {
        let (len, insn) = decode_agx_insn(code, off);
        assert!(len > 0, "zero-length AGX decode at offset 0x{off:x}");
        if pred(&insn) {
            return (off, len, insn);
        }
        off += len;
    }
    panic!("expected instruction not found in compiled art.agx_code");
}

fn mutate_byte_at(art: &CompiledAgxGridArtifact, off: usize, val: u8) -> CompiledAgxGridArtifact {
    let mut code = art.agx_code.clone();
    assert_ne!(code[off], val, "byte mutation at 0x{off:x} must change value");
    code[off] = val;
    with_patched_code(art, code)
}

fn replace_at(art: &CompiledAgxGridArtifact, off: usize, repl: &[u8]) -> CompiledAgxGridArtifact {
    let mut code = art.agx_code.clone();
    assert_ne!(&code[off..off + repl.len()], repl, "replacement must change bytes");
    code[off..off + repl.len()].copy_from_slice(repl);
    with_patched_code(art, code)
}

fn assert_z3_sat(func: &Function, mutated: &CompiledAgxGridArtifact, tag: &str) {
    let err = match verify_agx_grid_z3_tv(func, mutated, tag.as_bytes()) {
        Ok(_) => panic!("{tag}: mutated compiled code unexpectedly verified UNSAT"),
        Err(e) => e,
    };
    assert!(err.contains("SAT"), "{tag}: expected Z3 SAT counterexample, got: {err}");
}

/// (a) RMSNorm / Walsh-Born kernel compiled via `compile_grid_rvsdg_to_agx_g14x`,
/// verified with Z3-TV + 64-lane parity + 2-SIMDgroup barrier rendezvous + 5 real-byte knockouts.
#[test]
fn law_a_rmsnorm_tg_barrier_simd_rsqrt_and_knockouts() {
    let mut f = Function::new("rmsnorm_wb");
    decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::F32);
    decl_buf(&mut f, 1, "out", BufAccess::MutNoAlias, ElemTy::F32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let p_lid = f.add_param("lid_x", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let x = f.push_node(0, ElemTy::F32, Op::Load { buf: 0, idx: p_gid, mem: mem0 });
    let sq = f.push_node(0, ElemTy::F32, Op::Mul(x, x));
    let sum = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_SUM_F32, args: vec![sq] });
    let _st_tg = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_STORE_F32, args: vec![p_lid, sum] });
    let _bar = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_BARRIER, args: vec![] });
    let t = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_LOAD_F32, args: vec![p_lid] });
    let inv = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_FRSQRT32, args: vec![t] });
    let y = f.push_node(0, ElemTy::F32, Op::Mul(x, inv));
    let _st = f.push_node(0, ElemTy::MemToken, Op::Store { buf: 1, idx: p_gid, val: y, mem: mem0 });
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile rmsnorm_wb");
    assert!(art.uses_tg_mem && art.uses_simd && art.peak_live_gprs < 30);
    let receipt = verify_agx_grid_full(&f, &art, b"rmsnorm_wb", AGX_GRID_DEFAULT_SEED, true)
        .expect("RMSNorm compiled full verify must pass");
    assert_eq!(receipt.parity_lanes, 64);
    assert!(receipt.z3_icf && receipt.uses_float_uf && receipt.uses_gpu_uf);
    assert_eq!(receipt.proof_tier(), "qf_aufbv_fp_uf");
    assert!(receipt.zicf_cert.is_some());

    // Multi-SIMDgroup threadgroup rendezvous check (1 tg x 2 simdgroups x 32 lanes = 64 lanes).
    let mut dev = AgxDevice::new();
    let inp_vals: Vec<f32> = (0..64).map(|i| ((i % 8) as f32) * 0.5 + 0.25).collect();
    dev.bind_buffer(0, AgxBuffer::from_f32(&inp_vals));
    dev.bind_buffer(1, AgxBuffer::zeroed(64 * 4));
    let stats = dev
        .dispatch_binarch(&art.binarch_bytes, AgxDispatchConfig::threads([64, 1, 1], [64, 1, 1], 8192))
        .expect("2-simdgroup threadgroup dispatch");
    assert_eq!(stats.threadgroups_executed, 1);
    assert_eq!(stats.simdgroups_executed, 2);
    assert_eq!(stats.barrier_rendezvous, 1);

    // Knockout 1: FRSQRT32 -> FSQRT32 in compiled art.agx_code.
    let (off_rsq, _, _) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::FCvt { mode: FCVT_FRSQRT32, .. }));
    assert_z3_sat(&f, &mutate_byte_at(&art, off_rsq + 3, FCVT_FSQRT32), "FRSQRT32->FSQRT32");

    // Knockout 2: SIMD_OP_SUM_F32 -> SIMD_OP_MAX_F32 in compiled art.agx_code.
    let (off_simd, _, insn_simd) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::SimdOp { op: SIMD_OP_SUM_F32, .. }));
    let src_r = match insn_simd { AgxInsn::SimdOp { src, .. } => src, _ => unreachable!() };
    assert_z3_sat(&f, &mutate_byte_at(&art, off_simd + 2, src_r | (SIMD_OP_MAX_F32 << 5)), "SUM_F32->MAX_F32");

    // Knockout 3: delete TgBarrier (replace 2-byte barrier with Wait no-op) in compiled art.agx_code.
    let (off_bar, len_bar, _) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::TgBarrier));
    assert_eq!(len_bar, 2);
    assert_z3_sat(&f, &replace_at(&art, off_bar, &encode_agx_wait(0)), "deleted_TgBarrier");

    // Knockout 4: reorder TgBarrier before TgStore in compiled art.agx_code.
    let (off_ts, len_ts, _) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::TgStore { .. }));
    assert_eq!(off_ts + len_ts, off_bar, "TgBarrier must immediately follow TgStore");
    let mut reordered = art.agx_code.clone();
    let ts_bytes = reordered[off_ts..off_ts + len_ts].to_vec();
    let br_bytes = reordered[off_bar..off_bar + len_bar].to_vec();
    reordered[off_ts..off_ts + len_bar].copy_from_slice(&br_bytes);
    reordered[off_ts + len_bar..off_ts + len_bar + len_ts].copy_from_slice(&ts_bytes);
    assert_z3_sat(&f, &with_patched_code(&art, reordered), "reordered_TgBarrier");

    // Knockout 5: AGX_SR_GID_X -> AGX_SR_LID_X in compiled art.agx_code.
    let (off_gid, _, insn_gid) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::GetSr { sr: AGX_SR_GID_X, .. }));
    let dst_r = match insn_gid { AgxInsn::GetSr { dst, .. } => dst, _ => unreachable!() };
    assert_z3_sat(&f, &replace_at(&art, off_gid, &encode_agx_get_sr(dst_r, AGX_SR_LID_X).expect("sr")), "GID_X->LID_X");
}

/// (b) Softmax / Exp-Log + all 5 transcendentals + all 8 `simd_*` ops compiled via
/// `compile_grid_rvsdg_to_agx_g14x`, verified + real-byte knockouts.
#[test]
fn law_b_softmax_all_transcendentals_all_simd_and_knockouts() {
    let mut f = Function::new("softmax_all_simd");
    decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::F32);
    decl_buf(&mut f, 1, "out_f", BufAccess::MutNoAlias, ElemTy::F32);
    decl_buf(&mut f, 2, "out_u", BufAccess::MutNoAlias, ElemTy::U32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let c1 = f.push_node(0, ElemTy::U32, Op::ConstInt(1));
    let c0 = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
    let x = f.push_node(0, ElemTy::F32, Op::Load { buf: 0, idx: p_gid, mem: mem0 });
    let e = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_FEXP32, args: vec![x] });
    let lg = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_FLOG32, args: vec![e] });
    let sn = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_FSIN32, args: vec![x] });
    let cs = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_FCOS32, args: vec![x] });
    let rs = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_FRSQRT32, args: vec![e] });
    let mx = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_MAX_F32, args: vec![e] });
    let mn = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_MIN_F32, args: vec![lg] });
    let sm = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_SUM_F32, args: vec![mx] });
    let br = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_BROADCAST, args: vec![sn, c0] });
    let sx = f.push_node(0, ElemTy::F32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_SHUFFLE_XOR, args: vec![cs, c1] });
    let a1 = f.push_node(0, ElemTy::F32, Op::Add(sm, mn));
    let a2 = f.push_node(0, ElemTy::F32, Op::Add(br, sx));
    let a3 = f.push_node(0, ElemTy::F32, Op::Add(a1, a2));
    let af = f.push_node(0, ElemTy::F32, Op::Add(a3, rs));
    let _stf = f.push_node(0, ElemTy::MemToken, Op::Store { buf: 1, idx: p_gid, val: af, mem: mem0 });

    let ps = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_PREFIX_SUM_U32, args: vec![p_gid] });
    let bl = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_BALLOT, args: vec![p_gid] });
    let su = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_SIMD_SUM_U32, args: vec![ps] });
    let ua = f.push_node(0, ElemTy::U32, Op::Add(su, bl));
    let _stu = f.push_node(0, ElemTy::MemToken, Op::Store { buf: 2, idx: p_gid, val: ua, mem: mem0 });
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile softmax_all_simd");
    assert!(art.uses_simd && art.peak_live_gprs < 30);
    let receipt = verify_agx_grid_full(&f, &art, b"softmax_all_simd", AGX_GRID_DEFAULT_SEED, true)
        .expect("Softmax compiled full verify must pass");
    assert_eq!(receipt.parity_lanes, 64);
    assert!(receipt.z3_icf && receipt.uses_float_uf && receipt.uses_gpu_uf);
    assert_eq!(receipt.proof_tier(), "qf_aufbv_fp_uf");

    // Knockouts on compiled art.agx_code.
    let (off_exp, _, _) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::FCvt { mode: FCVT_FEXP32, .. }));
    assert_z3_sat(&f, &mutate_byte_at(&art, off_exp + 3, FCVT_FLOG32), "FEXP32->FLOG32");

    let (off_sin, _, _) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::FCvt { mode: FCVT_FSIN32, .. }));
    assert_z3_sat(&f, &mutate_byte_at(&art, off_sin + 3, FCVT_FCOS32), "FSIN32->FCOS32");

    let (off_shfl, _, _) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::SimdOp { op: SIMD_OP_SHUFFLE_XOR, .. }));
    assert_z3_sat(&f, &mutate_byte_at(&art, off_shfl + 3, 2), "SHUFFLE_XOR_mask_1->2");
}

/// (c) Pure integer device + threadgroup atomics (`qf_abv`!) and `f32` atomics (`qf_aufbv_fp_uf`)
/// compiled via `compile_grid_rvsdg_to_agx_g14x`, verified + real-byte knockouts.
#[test]
fn law_c_atomics_int_qfabv_and_f32_and_knockouts() {
    let mut f = Function::new("atomic_hist_u32");
    decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::U32);
    decl_buf(&mut f, 1, "hist", BufAccess::MutNoAlias, ElemTy::U32);
    decl_buf(&mut f, 2, "out", BufAccess::MutNoAlias, ElemTy::U32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let p_lid = f.add_param("lid_x", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let b1 = f.push_node(0, ElemTy::U32, Op::ConstInt(1));
    let c0 = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
    let c7 = f.push_node(0, ElemTy::U32, Op::ConstInt(7));
    let v = f.push_node(0, ElemTy::U32, Op::Load { buf: 0, idx: p_gid, mem: mem0 });
    let o1 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_ATOMIC_ADD_U32, args: vec![b1, c0, v] });
    let o2 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_ATOMIC_SUB_U32, args: vec![b1, b1, v] });
    let o3 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_ATOMIC_MAX_U32, args: vec![b1, c7, v] });
    let o4 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_ATOMIC_MIN_U32, args: vec![b1, p_lid, v] });
    let o5 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_ATOMIC_XCHG_U32, args: vec![b1, p_gid, v] });
    let _ts = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_STORE_U32, args: vec![p_lid, v] });
    let t1 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_ATOMIC_ADD_U32, args: vec![c0, v] });
    let t2 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_ATOMIC_MAX_U32, args: vec![c0, v] });
    let t3 = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_ATOMIC_MIN_U32, args: vec![c0, v] });
    let tl = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_LOAD_U32, args: vec![p_lid] });
    let s1 = f.push_node(0, ElemTy::U32, Op::Add(o1, o2));
    let s2 = f.push_node(0, ElemTy::U32, Op::Add(o3, o4));
    let s3 = f.push_node(0, ElemTy::U32, Op::Add(o5, t1));
    let s4 = f.push_node(0, ElemTy::U32, Op::Add(t2, t3));
    let s5 = f.push_node(0, ElemTy::U32, Op::Add(s1, s2));
    let s6 = f.push_node(0, ElemTy::U32, Op::Add(s3, s4));
    let s7 = f.push_node(0, ElemTy::U32, Op::Add(s5, s6));
    let sf = f.push_node(0, ElemTy::U32, Op::Add(s7, tl));
    let _st = f.push_node(0, ElemTy::MemToken, Op::Store { buf: 2, idx: p_gid, val: sf, mem: mem0 });
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile atomic_hist_u32");
    assert!(art.uses_atomics && art.uses_tg_mem && art.peak_live_gprs < 30);
    let receipt = verify_agx_grid_full(&f, &art, b"atomic_hist_u32", AGX_GRID_DEFAULT_SEED, true)
        .expect("pure int atomic kernel must verify in QF_ABV");
    assert_eq!(receipt.parity_lanes, 64);
    assert_eq!(receipt.proof_tier(), "qf_abv");
    assert!(!receipt.uses_float_uf && !receipt.uses_gpu_uf);

    let (off_dev_add, _, _) = find_insn(&art.agx_code, |i| {
        matches!(i, AgxInsn::AtomicOp { op: ATOMIC_ADD_U32, is_tg: false, .. })
    });
    assert_z3_sat(&f, &mutate_byte_at(&art, off_dev_add + 5, ATOMIC_MAX_U32), "ATOMIC_ADD->MAX");

    let (off_tg_add, _, _) = find_insn(&art.agx_code, |i| {
        matches!(i, AgxInsn::AtomicOp { op: ATOMIC_ADD_U32, is_tg: true, .. })
    });
    assert_z3_sat(&f, &mutate_byte_at(&art, off_tg_add + 5, ATOMIC_ADD_U32), "tg->device_atomic");

    // Also verify f32 device + tg atomics (`qf_aufbv_fp_uf`) compiled via `compile_grid_rvsdg_to_agx_g14x`.
    let mut ff = Function::new("atomic_add_f32_k");
    decl_buf(&mut ff, 0, "inp", BufAccess::ReadOnly, ElemTy::F32);
    decl_buf(&mut ff, 1, "acc", BufAccess::MutNoAlias, ElemTy::F32);
    decl_buf(&mut ff, 2, "out", BufAccess::MutNoAlias, ElemTy::F32);
    let fgid = ff.add_param("gid", ElemTy::U32, ValueDomain::top());
    let fm0 = ff.push_node(0, ElemTy::MemToken, Op::MemInit);
    let fb1 = ff.push_node(0, ElemTy::U32, Op::ConstInt(1));
    let fc0 = ff.push_node(0, ElemTy::U32, Op::ConstInt(0));
    let fv = ff.push_node(0, ElemTy::F32, Op::Load { buf: 0, idx: fgid, mem: fm0 });
    let fo = ff.push_node(0, ElemTy::F32, Op::HostEffect { mem: fm0, op_tag: GPU_TAG_ATOMIC_ADD_F32, args: vec![fb1, fc0, fv] });
    let ft = ff.push_node(0, ElemTy::F32, Op::HostEffect { mem: fm0, op_tag: GPU_TAG_TG_ATOMIC_ADD_F32, args: vec![fc0, fv] });
    let fs = ff.push_node(0, ElemTy::F32, Op::Add(fo, ft));
    let _fst = ff.push_node(0, ElemTy::MemToken, Op::Store { buf: 2, idx: fgid, val: fs, mem: fm0 });
    ff.regions[0].results = vec![fm0];
    ff.return_tys = vec![ElemTy::MemToken];

    let fart = compile_grid_rvsdg_to_agx_g14x(&ff).expect("compile atomic_add_f32_k");
    let frec = verify_agx_grid_full(&ff, &fart, b"atomic_add_f32_k", AGX_GRID_DEFAULT_SEED, true)
        .expect("f32 device+tg atomic kernel must verify");
    assert_eq!(frec.proof_tier(), "qf_aufbv_fp_uf");
    assert_eq!(frec.parity_lanes, 64);
    let (off_af, _, _) = find_insn(&fart.agx_code, |i| {
        matches!(i, AgxInsn::AtomicOp { op: ATOMIC_ADD_F32, is_tg: false, .. })
    });
    assert_z3_sat(&ff, &mutate_byte_at(&fart, off_af + 5, ATOMIC_ADD_U32), "ATOMIC_ADD_F32->U32");
}

/// (d) All 18 GPU special registers compiled via `compile_grid_rvsdg_to_agx_g14x`,
/// verified bit-for-bit across 64 lanes + Z3 UNSAT (`qf_abv`) + real-byte SR mutation knockout.
#[test]
fn law_d_all_18_special_registers_and_knockout() {
    let sr_names: [&str; 18] = [
        "gid_x", "gid_y", "gid_z", "lid_x", "lid_y", "lid_z", "tg_id_x", "tg_id_y", "tg_id_z",
        "lane_id", "simd_id", "thread_in_tg", "tg_size_x", "tg_size_y", "tg_size_z",
        "grid_size_x", "grid_size_y", "grid_size_z",
    ];
    let mut f = Function::new("all_18_srs");
    decl_buf(&mut f, 0, "out", BufAccess::MutNoAlias, ElemTy::U32);
    let pids: Vec<_> = sr_names
        .iter()
        .map(|&name| f.add_param(name, ElemTy::U32, ValueDomain::top()))
        .collect();
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let mut acc = pids[0];
    for &p in &pids[1..] {
        acc = f.push_node(0, ElemTy::U32, Op::Add(acc, p));
    }
    let c8 = f.push_node(0, ElemTy::U32, Op::ConstInt(8));
    let gy_off = f.push_node(0, ElemTy::U32, Op::Mul(pids[1], c8));
    let idx = f.push_node(0, ElemTy::U32, Op::Add(gy_off, pids[0]));
    let _st = f.push_node(0, ElemTy::MemToken, Op::Store { buf: 0, idx, val: acc, mem: mem0 });
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile all_18_srs");
    assert!(art.peak_live_gprs < 30);
    let receipt = verify_agx_grid_full(&f, &art, b"all_18_srs", AGX_GRID_DEFAULT_SEED, true)
        .expect("all 18 special registers must verify");
    assert_eq!(receipt.parity_lanes, 64);
    assert_eq!(receipt.proof_tier(), "qf_abv");
    assert!(!receipt.uses_float_uf && !receipt.uses_gpu_uf);

    let (off_gsy, _, insn_gsy) =
        find_insn(&art.agx_code, |i| matches!(i, AgxInsn::GetSr { sr: AGX_SR_GRID_SIZE_Y, .. }));
    let dst_r = match insn_gsy { AgxInsn::GetSr { dst, .. } => dst, _ => unreachable!() };
    assert_z3_sat(
        &f,
        &replace_at(&art, off_gsy, &encode_agx_get_sr(dst_r, AGX_SR_GRID_SIZE_Z).expect("sr_z")),
        "GRID_SIZE_Y->Z",
    );
}

/// (e) High-pressure > 45 SSA-node kernel compiling cleanly < 30 GPRs + Z3 UNSAT + 64-lane parity.
#[test]
fn law_e_high_pressure_50_ssa_nodes_recycles_gprs() {
    let mut f = Function::new("high_pressure_50");
    decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::U32);
    decl_buf(&mut f, 1, "out", BufAccess::MutNoAlias, ElemTy::U32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let mut cur = f.push_node(0, ElemTy::U32, Op::Load { buf: 0, idx: p_gid, mem: mem0 });
    for step in 1i64..=48 {
        let k = f.push_node(0, ElemTy::U32, Op::ConstInt(step.wrapping_mul(3) + 1));
        cur = if step % 2 == 0 {
            f.push_node(0, ElemTy::U32, Op::BitXor(cur, k))
        } else {
            f.push_node(0, ElemTy::U32, Op::Add(cur, k))
        };
    }
    let _st = f.push_node(0, ElemTy::MemToken, Op::Store { buf: 1, idx: p_gid, val: cur, mem: mem0 });
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];

    assert!(f.nodes.len() > 45, "kernel must exceed 45 SSA nodes");
    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("high-pressure >45 node kernel must recycle <30 GPRs");
    assert!(art.peak_live_gprs < 30, "peak_live_gprs={} must be < 30", art.peak_live_gprs);
    let receipt = verify_agx_grid_full(&f, &art, b"high_pressure_50", AGX_GRID_DEFAULT_SEED, true)
        .expect("high-pressure kernel must pass Z3 UNSAT + 64-lane parity");
    assert_eq!(receipt.parity_lanes, 64);
    assert!(receipt.z3_icf);
    assert_eq!(receipt.proof_tier(), "qf_abv");
}

/// (f) Multi-TG tiled reversal compiled via `compile_grid_rvsdg_to_agx_g14x`:
/// verifies honest `qf_aufbv_gpu_uf` tier (NO float UFs!), TG0/TG1 SRAM isolation,
/// deleted-barrier SAT knockout, and divergent-barrier SAT knockout.
#[test]
fn law_f_tiled_reversal_multi_tg_isolation_and_divergent_barrier() {
    let mut f = Function::new("tiled_rev_tg");
    decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::U32);
    decl_buf(&mut f, 1, "out", BufAccess::MutNoAlias, ElemTy::U32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let p_lid = f.add_param("lid_x", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let c31 = f.push_node(0, ElemTy::U32, Op::ConstInt(31));
    let x = f.push_node(0, ElemTy::U32, Op::Load { buf: 0, idx: p_gid, mem: mem0 });
    let _ts = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_STORE_U32, args: vec![p_lid, x] });
    let _bar = f.push_node(0, ElemTy::MemToken, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_BARRIER, args: vec![] });
    let rev = f.push_node(0, ElemTy::U32, Op::Sub(c31, p_lid));
    let y = f.push_node(0, ElemTy::U32, Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_LOAD_U32, args: vec![rev] });
    let _st = f.push_node(0, ElemTy::MemToken, Op::Store { buf: 1, idx: p_gid, val: y, mem: mem0 });
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile tiled_rev_tg");
    assert!(art.uses_tg_mem && art.peak_live_gprs < 30);
    let receipt = verify_agx_grid_full(&f, &art, b"tiled_rev_tg", AGX_GRID_DEFAULT_SEED, true)
        .expect("tiled reversal must verify");
    assert_eq!(receipt.parity_lanes, 64);
    assert!(!receipt.uses_float_uf && receipt.uses_gpu_uf);
    assert_eq!(receipt.proof_tier(), "qf_aufbv_gpu_uf");

    // Verify independent TG0/TG1 SRAM isolation directly on AgxDevice.
    let mut dev = AgxDevice::new();
    let inp: Vec<u32> = (0..64).map(|i| 1000 + i * 7).collect();
    dev.bind_buffer(0, AgxBuffer::from_u32(&inp));
    dev.bind_buffer(1, AgxBuffer::zeroed(64 * 4));
    let stats = dev
        .dispatch_binarch(&art.binarch_bytes, AgxDispatchConfig::threadgroups([2, 1, 1], [32, 1, 1], 8192))
        .expect("2-TG tiled reversal dispatch");
    assert_eq!(stats.threadgroups_executed, 2);
    assert_eq!(stats.barrier_rendezvous, 2);
    let out = dev.buffer(1).expect("out buf").to_u32_vec();
    for tg in 0..2usize {
        for l in 0..32usize {
            assert_eq!(out[tg * 32 + l], inp[tg * 32 + (31 - l)]);
        }
    }

    // Knockout 1: deleted TgBarrier in compiled art.agx_code -> Z3 SAT.
    let (off_bar, len_bar, _) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::TgBarrier));
    assert_eq!(len_bar, 2);
    assert_z3_sat(&f, &replace_at(&art, off_bar, &encode_agx_wait(0)), "deleted_barrier");

    // Knockout 2: divergent TgBarrier wrapped inside PUSH_MASK_NZ -> Z3 SAT.
    let (_, _, insn_lid) = find_insn(&art.agx_code, |i| matches!(i, AgxInsn::GetSr { sr: AGX_SR_LID_X, .. }));
    let lid_r = match insn_lid { AgxInsn::GetSr { dst, .. } => dst, _ => unreachable!() };
    let mut div_code = Vec::new();
    div_code.extend_from_slice(&art.agx_code[..off_bar]);
    div_code.extend_from_slice(&encode_agx_st_uniform(lid_r, 0, UNIFORM_MODE_PUSH_MASK_NZ, 0).expect("push"));
    div_code.extend_from_slice(&encode_agx_tg_barrier());
    div_code.extend_from_slice(&encode_agx_st_uniform(0, 0, UNIFORM_MODE_POP_MASK, 0).expect("pop"));
    div_code.extend_from_slice(&art.agx_code[off_bar + len_bar..]);
    assert_z3_sat(&f, &with_patched_code(&art, div_code), "divergent_barrier_agx");
}

/// (g) Divergent `TgBarrier` inside RVSDG `Op::Gamma` is flagged by `RvsdgSymExec`
/// (`barrier_divergent`) and rejected with Z3 `SAT`, matching `AgxSymExec` symmetrically!
#[test]
fn law_g_divergent_tg_barrier_in_rvsdg_gamma_rejected_sat() {
    let mut f = Function::new("divergent_gamma_barrier");
    decl_buf(&mut f, 0, "inp", BufAccess::ReadOnly, ElemTy::U32);
    decl_buf(&mut f, 1, "out", BufAccess::MutNoAlias, ElemTy::U32);
    let p_gid = f.add_param("gid", ElemTy::U32, ValueDomain::top());
    let p_lid = f.add_param("lid_x", ElemTy::U32, ValueDomain::top());
    let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(0, ElemTy::U32, Op::ConstInt(0));
    let pred = f.push_node(0, ElemTy::Bool, Op::Cmp(CmpKind::Gt, p_lid, c0));

    let g_else = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
    let g_then = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
    let e_mem = f.add_region_arg(g_else, ElemTy::MemToken, None);
    let _ = f.add_region_arg(g_else, ElemTy::U32, None);
    let _ = f.add_region_arg(g_else, ElemTy::U32, None);
    let t_mem = f.add_region_arg(g_then, ElemTy::MemToken, None);
    let t_gid = f.add_region_arg(g_then, ElemTy::U32, None);
    let t_lid = f.add_region_arg(g_then, ElemTy::U32, None);
    let x = f.push_node(g_then, ElemTy::U32, Op::Load { buf: 0, idx: t_gid, mem: t_mem });
    let _ts = f.push_node(g_then, ElemTy::MemToken, Op::HostEffect { mem: t_mem, op_tag: GPU_TAG_TG_STORE_U32, args: vec![t_lid, x] });
    let _bar = f.push_node(g_then, ElemTy::MemToken, Op::HostEffect { mem: t_mem, op_tag: GPU_TAG_TG_BARRIER, args: vec![] });
    let y = f.push_node(g_then, ElemTy::U32, Op::HostEffect { mem: t_mem, op_tag: GPU_TAG_TG_LOAD_U32, args: vec![t_lid] });
    let st = f.push_node(g_then, ElemTy::MemToken, Op::Store { buf: 1, idx: t_gid, val: y, mem: t_mem });
    f.regions[g_then].results = vec![st];
    f.regions[g_else].results = vec![e_mem];

    let g = f.push_node(
        0,
        ElemTy::MemToken,
        Op::Gamma { pred, inputs: vec![mem0, p_gid, p_lid], branches: vec![g_else, g_then], output_tys: vec![ElemTy::MemToken] },
    );
    f.regions[g_else].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 0 };
    f.regions[g_then].kind = RegionKind::GammaBranch { gamma_node: g, branch_idx: 1 };
    f.regions[0].results = vec![mem0];
    f.return_tys = vec![ElemTy::MemToken];

    let art = compile_grid_rvsdg_to_agx_g14x(&f).expect("compile divergent_gamma_barrier");
    let err = verify_agx_grid_z3_tv(&f, &art, b"divergent_gamma_barrier")
        .expect_err("divergent TgBarrier inside Op::Gamma MUST be rejected SAT");
    assert!(err.contains("SAT"), "expected Z3 SAT for divergent Gamma barrier, got: {err}");
}
