#![forbid(unsafe_code)]

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    ExecHostStub, ExecSpec, HostTableReg, compile_x86_64_exec_with_hosts, compile_x86_64_object,
    emit_host_call_trampoline, select_function, verify_elf64_object,
};
use zero::ir::{
    ArchProfile, ElemTy, Function, HostOracle, Op, PhysReg, RegMap, RvsdgModule, ValueDomain,
};
use zero::opt::{allocate_registers, prove_and_optimize};
use zero::tcb::verify_all;

struct ClobberCheckOracle;

impl HostOracle for ClobberCheckOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        let a0 = args.first().copied().unwrap_or(0);
        let a1 = args.get(1).copied().unwrap_or(0);
        let a2 = args.get(2).copied().unwrap_or(0);
        match op_tag {
            1 => a0.wrapping_add(0x1234),
            2 => (a0 ^ a1).wrapping_add(0x5678),
            3 => a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(0x9ABC),
            _ => 0,
        }
    }
}

/// Host stub that traps (`ud2`) if RSP at `call` entry was not 16-byte aligned,
/// computes the exact `ClobberCheckOracle` return value in `RAX`, and clobbers
/// `RCX`, `RDX`, `RSI`, `RDI`, `R8`, `R9`, `R10` with poison patterns.
fn make_poison_clobber_stub(op_tag: u16) -> ExecHostStub {
    let mut code = vec![
        // lea rax, [rsp + 8]; test al, 0x0f; jz +2; ud2
        0x48, 0x8D, 0x44, 0x24, 0x08, 0xA8, 0x0F, 0x74, 0x02, 0x0F, 0x0B,
    ];
    match op_tag {
        1 => {
            // lea rax, [rdi + 0x1234]
            code.extend_from_slice(&[0x48, 0x8D, 0x87, 0x34, 0x12, 0x00, 0x00]);
        }
        2 => {
            // mov rax, rdi; xor rax, rsi; add rax, 0x5678
            code.extend_from_slice(&[
                0x48, 0x89, 0xF8, 0x48, 0x31, 0xF0, 0x48, 0x05, 0x78, 0x56, 0x00, 0x00,
            ]);
        }
        3 => {
            // lea rax, [rdi + rsi]; add rax, rdx; add rax, 0x9ABC
            code.extend_from_slice(&[
                0x48, 0x8D, 0x04, 0x37, 0x48, 0x01, 0xD0, 0x48, 0x05, 0xBC, 0x9A, 0x00, 0x00,
            ]);
        }
        _ => {
            code.extend_from_slice(&[0x31, 0xC0]);
        }
    }
    // Clobber all caller-saved GPRs except RAX (return value):
    // mov ecx/edx/esi/edi/r8d/r9d/r10d, poison
    code.extend_from_slice(&[
        0xB9, 0xEF, 0xBE, 0xAD, 0xDE, // mov ecx, 0xdeadbeef
        0xBA, 0xFE, 0xCA, 0xFE, 0xCA, // mov edx, 0xcafecafe
        0xBE, 0x11, 0x22, 0x33, 0x44, // mov esi, 0x44332211
        0xBF, 0x55, 0x66, 0x77, 0x88, // mov edi, 0x88776655
        0x41, 0xB8, 0xAA, 0xBB, 0xCC, 0xDD, // mov r8d, 0xddccbbaa
        0x41, 0xB9, 0x12, 0x34, 0x56, 0x78, // mov r9d, 0x78563412
        0x41, 0xBA, 0x9A, 0xBC, 0xDE, 0xF0, // mov r10d, 0xf0debc9a
        0xC3, // ret
    ]);
    ExecHostStub { op_tag, code }
}

fn build_multi_barrier_canary_fn(barriers: usize) -> Function {
    let mut f = Function::new("sinc_multi_barrier_canary");
    f.return_tys = vec![ElemTy::I64];
    let p0 = f.add_param("p0", ElemTy::I64, ValueDomain::top());
    let p1 = f.add_param("p1", ElemTy::I64, ValueDomain::top());
    let p2 = f.add_param("p2", ElemTy::I64, ValueDomain::top());
    let p3 = f.add_param("p3", ElemTy::I64, ValueDomain::top());
    let r = f.root_region;
    let mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);

    // Keep multiple derived caller-saved values live across ALL barriers.
    let c11 = f.push_node(r, ElemTy::I64, Op::ConstInt(11));
    let c29 = f.push_node(r, ElemTy::I64, Op::ConstInt(29));
    let k0 = f.push_node(r, ElemTy::I64, Op::Add(p0, c11));
    let k1 = f.push_node(r, ElemTy::I64, Op::BitXor(p1, c29));
    let k2 = f.push_node(r, ElemTy::I64, Op::Add(p2, p3));
    let k3 = f.push_node(r, ElemTy::I64, Op::Sub(p0, p2));

    let mut acc = k0;
    for i in 0..barriers {
        let h = match i % 3 {
            0 => f.push_node(
                r,
                ElemTy::I64,
                Op::HostEffect {
                    mem,
                    op_tag: 1,
                    args: vec![acc],
                },
            ),
            1 => f.push_node(
                r,
                ElemTy::I64,
                Op::HostEffect {
                    mem,
                    op_tag: 2,
                    args: vec![acc, k1],
                },
            ),
            _ => f.push_node(
                r,
                ElemTy::I64,
                Op::HostEffect {
                    mem,
                    op_tag: 3,
                    args: vec![acc, k2, k3],
                },
            ),
        };
        acc = f.push_node(r, ElemTy::I64, Op::Add(acc, h));
    }

    // Re-read all live canary values AFTER every HostBarrier has returned.
    let s0 = f.push_node(r, ElemTy::I64, Op::BitXor(acc, k0));
    let s1 = f.push_node(r, ElemTy::I64, Op::Add(s0, k1));
    let s2 = f.push_node(r, ElemTy::I64, Op::BitXor(s1, k2));
    let out = f.push_node(r, ElemTy::I64, Op::Add(s2, k3));
    f.set_results(r, vec![out]);
    f
}

fn check_parity_and_tcb(tag: &str, f: &Function, custom_rm: Option<&RegMap>, iters: usize) {
    let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2).expect("prove_and_optimize");
    let rm_ref = custom_rm.unwrap_or(&opt.reg_map);
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(rm_ref),
        ArchProfile::X86_64Avx2,
    )
    .expect("select_function");

    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    if custom_rm.is_none() {
        verify_all(
            &RvsdgModule::single(f.clone()),
            &RvsdgModule::single(opt.optimized.func.clone()),
            &opt.pre_fixpoint.witness,
            &opt.trace,
            &obj.witness,
        )
        .expect("verify_all");
    }

    let stubs = vec![
        make_poison_clobber_stub(1),
        make_poison_clobber_stub(2),
        make_poison_clobber_stub(3),
    ];
    let mut rng = 0x51C0_4040_CAFE_BABEu64;
    let mut oracle = ClobberCheckOracle;
    let mut outs = Vec::with_capacity(iters);
    for idx in 0..iters {
        let args: Vec<i64> = (0..4)
            .map(|_| ((splitmix64(&mut rng) & 0x0FFF_FFFF) as i64).wrapping_sub(0x0400_0000))
            .collect();
        let expected = f
            .eval_with_host(&args, &mut [], &mut oracle)
            .expect("eval_with_host")[0];
        let exec = compile_x86_64_exec_with_hosts(
            &lf,
            &ExecSpec {
                buf_inputs: vec![],
                scalar_args: args,
                primary_out_buf: None,
                ..ExecSpec::default()
            },
            &stubs,
        )
        .expect("compile_x86_64_exec_with_hosts");
        let stdout = run_live_elf_exec(&format!("{tag}_{idx}"), &exec.elf_bytes);
        let live = i64::from_le_bytes(stdout[..8].try_into().expect("8B i64"));
        assert_eq!(live, expected, "{tag} iter {idx}: live != eval_with_host");
        outs.push(live);
    }
    assert!(
        outs.windows(2).any(|w| w[0] != w[1]),
        "{tag}: counterfactual SplitMix64 outputs must not collapse"
    );
}

#[test]
fn law1_multi_host_barrier_live_gpr_canary_and_abi_alignment_parity() {
    let f = build_multi_barrier_canary_fn(6);
    // Default allocator path (verified end-to-end by zero_tcb::verify_all).
    check_parity_and_tcb("sinc_default", &f, None, 12);

    // Explicitly exercise both aligned (callee_used odd count -> rsp % 16 == 0)
    // and unaligned (callee_used even count, frame_bytes == 0 -> rsp % 16 == 8)
    // plus callee-saved HostBarrier dst (`PhysReg::gpr(8)` = RBX).
    let base_rm = allocate_registers(&f, ArchProfile::X86_64Avx2).expect("alloc");
    let mut aligned_rm = base_rm.clone();
    if aligned_rm.callee_saved.len().is_multiple_of(2) {
        let extra = PhysReg::gpr(10);
        if !aligned_rm.callee_saved.contains(&extra) {
            aligned_rm.callee_saved.push(extra);
        }
    }
    aligned_rm.frame_bytes = 0;
    check_parity_and_tcb("sinc_aligned", &f, Some(&aligned_rm), 6);

    let mut unaligned_rm = base_rm;
    if !unaligned_rm.callee_saved.len().is_multiple_of(2) {
        let extra = PhysReg::gpr(10);
        if !unaligned_rm.callee_saved.contains(&extra) {
            unaligned_rm.callee_saved.push(extra);
        }
    }
    unaligned_rm.frame_bytes = 0;
    check_parity_and_tcb("sinc_unaligned", &f, Some(&unaligned_rm), 6);
}

#[test]
fn law2_host_barrier_cold_stub_compression_beats_inline_floor() {
    let barriers = 32usize;
    let f = build_multi_barrier_canary_fn(barriers);
    let opt = prove_and_optimize(&f, ArchProfile::X86_64Avx2).expect("opt");
    let lf = select_function(
        &opt.optimized.func,
        Some(&opt.post_fixpoint.witness),
        Some(&opt.reg_map),
        ArchProfile::X86_64Avx2,
    )
    .expect("select");
    let obj = compile_x86_64_object(&lf).expect("compile");
    verify_elf64_object(&obj.elf_bytes).expect("elf64");
    verify_all(
        &RvsdgModule::single(f.clone()),
        &RvsdgModule::single(opt.optimized.func.clone()),
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &obj.witness,
    )
    .expect("verify_all");

    // Baseline inline expansion emitted ~21-24 insns per HostBarrier (>= 672 insns for 32).
    // Shared cold save/restore stubs compress 32 barriers well below 320 total insns.
    assert!(
        obj.direct_insns < 320,
        "expected < 320 insns for 32 HostBarriers via cold stubs, got {}",
        obj.direct_insns
    );
    check_parity_and_tcb("sinc_32bar", &f, None, 4);
}

#[test]
fn law3_host_call_trampoline_negative_knockouts() {
    for tbl in [HostTableReg::Rbx, HostTableReg::R14, HostTableReg::R15] {
        let ok = emit_host_call_trampoline(2, 8, 64, &[3, 12], false, tbl).expect("valid");
        assert!(!ok.is_empty());
    }
    assert!(emit_host_call_trampoline(8, 8, 64, &[3], false, HostTableReg::R15).is_err());
    assert!(emit_host_call_trampoline(1, 8, 72, &[3], false, HostTableReg::R15).is_err());
    assert!(emit_host_call_trampoline(1, 8, 64, &[0], false, HostTableReg::R15).is_err());
}
