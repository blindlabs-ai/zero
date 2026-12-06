#![forbid(unsafe_code)]

use crate::buf::static_buf;
use crate::exec::run_live_elf_exec;
use crate::helpers::{
    build_loop_sw, build_u16_sum_or_cksum, build_utf8_scan, build_virtio_ring, cc_run_obj,
    check_tcb, chk_l, ci, cmp_x, empty_witness, exec_spec, new_br, pn, read_i64, read_u32,
    run_exec, st, u16_bytes, verify_and_check_objdump, wire_gamma,
};
use crate::read_u64::read_u64;
use crate::rng::splitmix64;
use zero::asm::{
    ExecHostStub, HostTableReg, compile_x86_64_exec, compile_x86_64_exec_with_hosts,
    compile_x86_64_object, default_reg_map, emit_host_call_trampoline, select_function,
    verify_elf64_object,
};
use zero::ir::{
    ArchProfile, BufAccess, CmpKind, DangerSignal, ElemTy, Function, HostOracle, MachineOp, NodeId,
    Op, PhysReg, RegMap, ValueDomain,
};
use zero::tcb::check_lowering::host_call::{
    CalleeSavedReg, HostCallTrampolineSpec, HostTblReg, check_host_call_trampoline_bytes,
    expected_trampoline_bytes,
};

const EDGE_LENS: &[usize] = &[
    0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 65_537,
];

#[test]
fn law_v030_cold_edge_fold_u16_65537_and_max_carry() {
    let f_u64 = build_u16_sum_or_cksum(ElemTy::U64, false, false, false);
    let f_cksum = build_u16_sum_or_cksum(ElemTy::U32, true, true, false);
    let f_signed = build_u16_sum_or_cksum(ElemTy::U64, false, false, true);
    let l_u64 = verify_and_check_objdump(&f_u64, "u16_sum_u64");
    let l_cksum = verify_and_check_objdump(&f_cksum, "xdp_cksum_xor");
    let l_signed = verify_and_check_objdump(&f_signed, "u16_sum_signed");
    for &len in EDGE_LENS {
        let mut rng = 0xCAFE_0000 ^ (len as u64);
        let words: Vec<u16> = (0..len)
            .map(|i| {
                if i % 7 == 0 {
                    0xFFFF
                } else {
                    splitmix64(&mut rng) as u16
                }
            })
            .collect();
        let buf_i64: Vec<i64> = words.iter().map(|&w| i64::from(w)).collect();
        let bytes = u16_bytes(&words);
        let ev_u64 = f_u64.eval(&[len as i64], &mut [buf_i64.clone()]).unwrap()[0] as u64;
        assert_eq!(
            read_u64(&run_exec(
                "sum64",
                &l_u64,
                vec![bytes.clone()],
                vec![len as i64]
            )),
            ev_u64
        );
        let ev_ck = f_cksum.eval(&[len as i64], &mut [buf_i64]).unwrap()[0] as u32;
        assert_eq!(
            read_u32(&run_exec("ck", &l_cksum, vec![bytes], vec![len as i64])),
            ev_ck
        );
    }
    let ev_max = f_u64
        .eval(&[65_537], &mut [vec![0xFFFFi64; 65_537]])
        .unwrap()[0] as u64;
    let ex_max = read_u64(&run_exec(
        "max65537",
        &l_u64,
        vec![vec![0xFFu8; 65_537 * 2]],
        vec![65_537],
    ));
    assert_eq!((ex_max, ex_max), (65_537u64 * 0xFFFFu64, ev_max));
    let ex_zero = read_u64(&run_exec(
        "zero65537",
        &l_u64,
        vec![vec![0u8; 65_537 * 2]],
        vec![65_537],
    ));
    assert_ne!(ex_max, ex_zero);
    for neg in [-1i64, -1024] {
        assert_eq!(
            read_u64(&run_exec(
                "neg_u16",
                &l_signed,
                vec![vec![0xFFu8; 64]],
                vec![neg]
            )),
            0
        );
    }
}

#[test]
fn law_v030_cold_edge_utf8_and_ring_empty_slices() {
    let (f_utf, f_utf_s) = (build_utf8_scan(true, false), build_utf8_scan(false, true));
    let l_utf = verify_and_check_objdump(&f_utf, "utf8_inv");
    let l_utf_s = verify_and_check_objdump(&f_utf_s, "utf8_signed");
    for &len in EDGE_LENS {
        let mut pure = vec![0x7Fu8; len];
        let to_i64 = |b: &[u8]| b.iter().map(|&x| i64::from(x)).collect::<Vec<_>>();
        let ev1 = f_utf.eval(&[len as i64], &mut [to_i64(&pure)]).unwrap()[0] as u8;
        let ex1 = run_exec("utf_p", &l_utf, vec![pure.clone()], vec![len as i64])[0];
        assert_eq!((ex1, ex1), (ev1, 1));
        if len > 0 {
            pure[len - 1] = 0x80;
            let ev0 = f_utf.eval(&[len as i64], &mut [to_i64(&pure)]).unwrap()[0] as u8;
            let ex0 = run_exec("utf_d", &l_utf, vec![pure], vec![len as i64])[0];
            assert_eq!((ex0, ex0), (ev0, 0));
            assert_ne!(ex1, ex0);
        }
    }
    assert_eq!(
        run_exec("utf_neg", &l_utf_s, vec![vec![0x80u8; 32]], vec![-5])[0],
        1
    );
    let (f_ring, f_ring_s) = (build_virtio_ring(false), build_virtio_ring(true));
    let l_ring = verify_and_check_objdump(&f_ring, "ring");
    let l_ring_s = verify_and_check_objdump(&f_ring_s, "ring_signed");
    for (arl, dfl, n, mask) in [
        (0usize, 16usize, 17usize, 0u16),
        (16, 0, 17, 0xFF),
        (0, 0, 257, 0x55),
    ] {
        let ev = f_ring
            .eval(
                &[n as i64, 0, i64::from(mask)],
                &mut [vec![1i64; arl], vec![2i64; dfl]],
            )
            .unwrap()[0] as u64;
        assert_eq!(ev, 0);
    }
    let sw = build_loop_sw(&f_ring);
    let obj = cmp_x(&f_ring, Some(&sw));
    let _ = cc_run_obj(
        "v030_ring_empty",
        &obj.elf_bytes,
        concat!(
            "#include <stdint.h>\n#include <stdio.h>\n",
            "extern uint64_t zero_virtio_queue_avail(const uint16_t*,uint64_t,const uint16_t*,uint64_t,uint64_t,uint16_t,uint16_t);\n",
            "int main(void){static _Alignas(32) uint16_t raw_ar[20],raw_df[20];",
            "for(int i=0;i<16;i++){raw_ar[4+i]=1;raw_df[4+i]=2;}",
            "const uint16_t *ar=raw_ar+4,*df=raw_df+4;",
            "uint64_t *arl=(uint64_t*)raw_ar,*dfl=(uint64_t*)raw_df;",
            "uint64_t c[3][4]={{0,16,17,0},{16,0,17,0xFF},{0,0,257,0x55}};",
            "for(int k=0;k<3;k++){arl[0]=c[k][0];dfl[0]=c[k][1];",
            "uint64_t got=zero_virtio_queue_avail(ar,c[k][0],df,c[k][1],c[k][2],0,(uint16_t)c[k][3]);",
            "if(got!=0){printf(\"case %d got=%llu\\n\",k,(unsigned long long)got);return 2+k;}}return 0;}\n",
        ),
    );
    let mut rng = 0x5150_9999u64;
    for &len in &EDGE_LENS[..EDGE_LENS.len() - 1] {
        for &mask in &[0u16, 1, 15, 0x55, 0xFF, 0x1FF] {
            let (ar_len, df_len) = ((len / 2).max(16), len.max(16));
            let ar_w: Vec<u16> = (0..ar_len).map(|_| splitmix64(&mut rng) as u16).collect();
            let df_w: Vec<u16> = (0..df_len).map(|_| splitmix64(&mut rng) as u16).collect();
            let ev = f_ring
                .eval(
                    &[len as i64, 65_530, i64::from(mask)],
                    &mut [
                        ar_w.iter().map(|&x| i64::from(x)).collect(),
                        df_w.iter().map(|&x| i64::from(x)).collect(),
                    ],
                )
                .unwrap()[0] as u64;
            let got = read_u64(&run_exec(
                "ring_edge",
                &l_ring,
                vec![u16_bytes(&ar_w), u16_bytes(&df_w)],
                vec![len as i64, 65_530, i64::from(mask)],
            ));
            assert_eq!(got, ev, "ring len={len} mask={mask:#x}");
        }
    }
    assert_eq!(
        read_u64(&run_exec(
            "ring_neg",
            &l_ring_s,
            vec![vec![7u8; 32], vec![9u8; 32]],
            vec![-9, 0, 15]
        )),
        0
    );
}

struct SteeredHostOracle;
impl HostOracle for SteeredHostOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        assert_eq!(op_tag, 1, "unexpected op_tag {op_tag}");
        (args[0].wrapping_mul(5) ^ args[1]).wrapping_add(0x1234)
    }
}

#[test]
fn law_v0302_host_call_trampoline_matches_zero_tcb_byte_for_byte() {
    let to_saved = |regs: &[u8]| -> Vec<CalleeSavedReg> {
        regs.iter()
            .map(|&hw| match hw {
                3 => CalleeSavedReg::Rbx,
                5 => CalleeSavedReg::Rbp,
                12 => CalleeSavedReg::R12,
                13 => CalleeSavedReg::R13,
                14 => CalleeSavedReg::R14,
                15 => CalleeSavedReg::R15,
                other => panic!("unexpected hw GPR {other}"),
            })
            .collect()
    };
    let saved_sets: [&[u8]; 3] = [&[3], &[3, 12], &[3, 5, 12, 13, 14, 15]];
    for &(tbl_reg, tcb_tbl) in &[
        (HostTableReg::Rbx, HostTblReg::Rbx),
        (HostTableReg::R14, HostTblReg::R14),
        (HostTableReg::R15, HostTblReg::R15),
    ] {
        for &used_ymm in &[false, true] {
            for &op_tag in &[0usize, 1, 3, 15] {
                for &saved in &saved_sets {
                    let bytes = emit_host_call_trampoline(op_tag, 16, 64, saved, used_ymm, tbl_reg)
                        .expect("emit");
                    let spec = HostCallTrampolineSpec {
                        op_tag,
                        host_table_len: 16,
                        rsp_at_call: 64,
                        saved_regs: to_saved(saved),
                        used_ymm,
                        tbl_reg: tcb_tbl,
                    };
                    assert_eq!(bytes, expected_trampoline_bytes(&spec).expect("expected"));
                    assert!(check_host_call_trampoline_bytes(&spec, &bytes).is_ok());
                    assert_ne!(bytes[0], 0x90);
                    if used_ymm {
                        assert!(bytes.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]));
                    }
                    if tbl_reg == HostTableReg::R15 {
                        let d = ((op_tag * 8) as u32).to_le_bytes();
                        assert!(
                            bytes
                                .windows(7)
                                .any(|w| w == [0x41, 0xFF, 0x97, d[0], d[1], d[2], d[3]])
                        );
                    }
                }
            }
        }
    }
    for (op, len, rsp, saved) in [
        (16usize, 16usize, 64usize, &[3u8][..]),
        (1, 16, 72, &[3]),
        (1, 16, 64, &[0]),
        (1usize << 28, (1usize << 28) + 1, 64, &[3]),
    ] {
        assert!(emit_host_call_trampoline(op, len, rsp, saved, false, HostTableReg::R15).is_err());
    }
}

#[test]
fn law_v0302_host_call_tcb_lowering_and_live_eval_with_host_parity() {
    let mut f = Function::new("host_steered_gamma");
    f.return_tys = vec![ElemTy::I64];
    let r_mem = f.add_param("mem", ElemTy::MemToken, ElemTy::MemToken.natural_domain());
    let r_a = f.add_param("a", ElemTy::I64, ValueDomain::top());
    let (r_b, r) = (
        f.add_param("b", ElemTy::I64, ValueDomain::top()),
        f.root_region,
    );
    let (c7, c13) = (
        ci(&mut f, r, ElemTy::I64, 7),
        ci(&mut f, r, ElemTy::I64, 13),
    );
    let pre_a = pn(&mut f, r, ElemTy::I64, Op::Add(r_a, c7));
    let pre_b = pn(&mut f, r, ElemTy::I64, Op::BitXor(r_b, c13));
    let hret = pn(
        &mut f,
        r,
        ElemTy::I64,
        Op::HostEffect {
            mem: r_mem,
            op_tag: 1,
            args: vec![pre_a, pre_b],
        },
    );
    let (c1, c0) = (ci(&mut f, r, ElemTy::I64, 1), ci(&mut f, r, ElemTy::I64, 0));
    let lsb = pn(&mut f, r, ElemTy::I64, Op::BitAnd(hret, c1));
    let is_even = pn(&mut f, r, ElemTy::Bool, Op::Cmp(CmpKind::Eq, lsb, c0));
    let (er, ea) = new_br(&mut f, r, 0, &[ElemTy::I64; 3]);
    let ex = pn(&mut f, er, ElemTy::I64, Op::BitXor(ea[0], ea[2]));
    let eo = pn(&mut f, er, ElemTy::I64, Op::Add(ex, ea[1]));
    f.set_results(er, vec![eo]);
    let (tr, ta) = new_br(&mut f, r, 1, &[ElemTy::I64; 3]);
    let c3 = ci(&mut f, tr, ElemTy::I64, 3);
    let tm = pn(&mut f, tr, ElemTy::I64, Op::Mul(ta[2], c3));
    let ts = pn(&mut f, tr, ElemTy::I64, Op::Add(ta[0], tm));
    let to = pn(&mut f, tr, ElemTy::I64, Op::Add(ts, ta[1]));
    f.set_results(tr, vec![to]);
    let g = wire_gamma(
        &mut f,
        r,
        is_even,
        vec![pre_a, pre_b, hret],
        vec![er, tr],
        &[ElemTy::I64],
    );
    f.set_results(r, vec![g[0]]);
    f.validate().expect("valid host_steered_gamma IR");
    let rm = default_reg_map(&f, ArchProfile::X86_64Avx2).expect("default_reg_map");
    let lf = select_function(&f, None, Some(&rm), ArchProfile::X86_64Avx2).expect("select");
    let obj = compile_x86_64_object(&lf).expect("compile_x86_64_object");
    verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    chk_l(&f, &obj.witness);
    assert!(
        obj.witness
            .blocks
            .iter()
            .flat_map(|b| &b.instrs)
            .any(|i| matches!(i.op, MachineOp::HostBarrier { .. }))
    );
    assert!(
        obj.code_bytes
            .windows(7)
            .any(|w| w == [0x41u8, 0xFF, 0x97, 0x08, 0x00, 0x00, 0x00])
    );
    let stub = ExecHostStub {
        op_tag: 1,
        code: vec![
            0x48, 0x8D, 0x44, 0x24, 0x08, 0xA8, 0x0F, 0x74, 0x02, 0x0F, 0x0B, 0x48, 0x8D, 0x04,
            0xBF, 0x48, 0x31, 0xF0, 0x48, 0x05, 0x34, 0x12, 0x00, 0x00, 0x48, 0xC7, 0xC1, 0xEF,
            0xBE, 0xAD, 0xDE, 0x48, 0xC7, 0xC2, 0xFE, 0xCA, 0xFE, 0xCA, 0x49, 0xC7, 0xC0, 0x11,
            0x22, 0x33, 0x44, 0x49, 0xC7, 0xC1, 0x55, 0x66, 0x77, 0x11, 0x49, 0xC7, 0xC2, 0x99,
            0x88, 0x77, 0x22, 0xC3,
        ],
    };
    let (mut oracle, mut rng, mut even_h, mut odd_h, mut outs) = (
        SteeredHostOracle,
        0xD00D_F00D_1234_5678u64,
        0usize,
        0usize,
        Vec::new(),
    );
    for i in 0..24 {
        let a = (splitmix64(&mut rng) as i64) & 0x0FFF_FFFF;
        let mut b = (splitmix64(&mut rng) as i64) & 0x0FFF_FFFF;
        if i % 2 == 0 {
            b &= !1;
        } else {
            b |= 1;
        }
        if (oracle.invoke(1, &[a.wrapping_add(7), b ^ 13], &mut []) & 1) == 0 {
            even_h += 1;
        } else {
            odd_h += 1;
        }
        let ev = f
            .eval_with_host(&[a, b], &mut [], &mut oracle)
            .expect("eval_with_host")[0];
        let exec = compile_x86_64_exec_with_hosts(
            &lf,
            &exec_spec(vec![], vec![a, b], None),
            &[stub.clone()],
        )
        .expect("exec");
        let live = read_i64(&run_live_elf_exec(&format!("hc_s{i}"), &exec.elf_bytes));
        assert_eq!(live, ev, "SplitMix64 iter {i}");
        outs.push(live);
    }
    assert!(even_h > 0 && odd_h > 0 && outs[0] != outs[1]);
}

fn add_i64_out_buf(f: &mut Function) -> (u8, NodeId) {
    let b = f.add_buf(static_buf(
        0,
        "out",
        BufAccess::MutNoAlias,
        ElemTy::I64,
        1,
        ValueDomain::range(i128::from(i64::MIN), i128::from(i64::MAX)),
    ));
    (b, pn(f, f.root_region, ElemTy::MemToken, Op::MemInit))
}

fn build_dead_and_live_gamma_fixture(
    dead_reg: PhysReg,
    live_reg: PhysReg,
    live_uses: bool,
) -> (Function, RegMap) {
    let mut f = Function::new("gamma_dead_live_proj");
    let r = f.root_region;
    let (out_buf, mem0) = add_i64_out_buf(&mut f);
    let sel = f.add_param("sel", ElemTy::I64, ValueDomain::top());
    let v_dead = f.add_param("v_dead", ElemTy::I64, ValueDomain::top());
    let v_live = f.add_param("v_live", ElemTy::I64, ValueDomain::top());
    let zero = ci(&mut f, r, ElemTy::I64, 0);
    let pred = pn(&mut f, r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, zero, sel));
    let (br0, b0a) = new_br(&mut f, r, 0, &[ElemTy::I64; 2]);
    let b0r = ci(&mut f, br0, ElemTy::I64, 88);
    f.set_results(br0, vec![b0r, b0a[1]]);
    let (br1, b1a) = new_br(&mut f, r, 1, &[ElemTy::I64; 2]);
    let b1r = ci(&mut f, br1, ElemTy::I64, 99);
    f.set_results(br1, vec![b1r, b1a[1]]);
    let g = wire_gamma(
        &mut f,
        r,
        pred,
        vec![v_dead, v_live],
        vec![br0, br1],
        &[ElemTy::I64; 2],
    );
    let sval = if live_uses {
        pn(&mut f, r, ElemTy::I64, Op::Add(g[0], g[1]))
    } else {
        g[1]
    };
    let _ = st(&mut f, r, mem0, out_buf, zero, sval);
    f.set_results(r, Vec::new());
    let mut rm = RegMap {
        profile: ArchProfile::X86_64Avx2,
        scratch_gpr: Some(PhysReg::gpr(13)),
        peak_gprs: 8,
        ..RegMap::default()
    };
    rm.buf_regs.insert(out_buf, PhysReg::gpr(4));
    for (n, rg) in [
        (sel, PhysReg::gpr(3)),
        (v_dead, PhysReg::gpr(2)),
        (v_live, PhysReg::gpr(1)),
        (zero, PhysReg::gpr(5)),
        (pred, PhysReg::gpr(6)),
        (b0a[0], PhysReg::gpr(7)),
        (b0a[1], PhysReg::gpr(8)),
        (b1a[0], PhysReg::gpr(7)),
        (b1a[1], PhysReg::gpr(8)),
        (g[0], dead_reg),
        (g[1], live_reg),
    ] {
        rm.assignments.insert(n, rg);
    }
    if live_uses {
        rm.assignments.insert(sval, PhysReg::gpr(9));
    }
    (f, rm)
}

#[test]
fn law_dead_gamma_project_colliding_with_live_project_passes_tcb_and_live_parity() {
    let (func, rm) = build_dead_and_live_gamma_fixture(PhysReg::gpr(0), PhysReg::gpr(0), false);
    let sw = empty_witness(&func);
    let lf = select_function(&func, Some(&sw), Some(&rm), ArchProfile::X86_64Avx2).expect("lower");
    for &(sel, exp, decoy) in &[(1_i64, 42_i64, 99_i64), (0_i64, 7_i64, 88_i64)] {
        let exec = compile_x86_64_exec(
            &lf,
            &exec_spec(vec![vec![0u8; 8]], vec![sel, 999, exp], Some(0)),
        )
        .expect("exec");
        check_tcb(&func, &sw, &exec.witness);
        let mut bufs = vec![vec![0i64; 1]];
        func.eval(&[sel, 999, exp], &mut bufs).expect("eval");
        assert_eq!(bufs[0][0], exp);
        let live = read_i64(&run_live_elf_exec("dead_live_gamma", &exec.elf_bytes));
        assert!(live == exp && live != decoy);
    }
}

#[test]
fn law_idempotent_duplicate_parallel_move_dedups_and_passes_tcb() {
    let mut f = Function::new("gamma_idempotent_parmove");
    let r = f.root_region;
    let (out_buf, mem0) = add_i64_out_buf(&mut f);
    let sel = f.add_param("sel", ElemTy::I64, ValueDomain::top());
    let x = f.add_param("x", ElemTy::I64, ValueDomain::top());
    let zero = ci(&mut f, r, ElemTy::I64, 0);
    let pred = pn(&mut f, r, ElemTy::Bool, Op::Cmp(CmpKind::Lt, zero, sel));
    let (br0, b0a) = new_br(&mut f, r, 0, &[ElemTy::I64]);
    let b0_y = pn(&mut f, br0, ElemTy::I64, Op::Add(b0a[0], b0a[0]));
    f.set_results(br0, vec![b0_y, b0_y]);
    let (br1, b1a) = new_br(&mut f, r, 1, &[ElemTy::I64]);
    f.set_results(br1, vec![b1a[0], b1a[0]]);
    let gamma = pn(
        &mut f,
        r,
        ElemTy::I64,
        Op::Gamma {
            pred,
            inputs: vec![x],
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::I64; 2],
        },
    );
    f.regions[br0].kind = zero::ir::RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[br1].kind = zero::ir::RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    let proj0 = pn(
        &mut f,
        r,
        ElemTy::I64,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    let saved = pn(&mut f, r, ElemTy::I64, Op::Add(proj0, zero));
    let proj1 = pn(
        &mut f,
        r,
        ElemTy::I64,
        Op::Project {
            owner: gamma,
            index: 1,
        },
    );
    let total = pn(&mut f, r, ElemTy::I64, Op::Add(saved, proj1));
    let _ = st(&mut f, r, mem0, out_buf, zero, total);
    f.set_results(r, Vec::new());
    let mut rm = RegMap {
        profile: ArchProfile::X86_64Avx2,
        scratch_gpr: Some(PhysReg::gpr(13)),
        peak_gprs: 9,
        ..RegMap::default()
    };
    rm.buf_regs.insert(out_buf, PhysReg::gpr(4));
    for (n, rg) in [
        (sel, 3),
        (x, 1),
        (zero, 5),
        (pred, 6),
        (b0a[0], 7),
        (b0_y, 8),
        (b1a[0], 8),
        (proj0, 0),
        (saved, 9),
        (proj1, 0),
        (total, 10),
    ] {
        rm.assignments.insert(n, PhysReg::gpr(rg));
    }
    let sw = empty_witness(&f);
    let lf = select_function(&f, Some(&sw), Some(&rm), ArchProfile::X86_64Avx2).expect("dedup");
    for &(sv, xv, exp) in &[(1_i64, 21_i64, 42_i64), (0_i64, 15_i64, 60_i64)] {
        let exec = compile_x86_64_exec(&lf, &exec_spec(vec![vec![0u8; 8]], vec![sv, xv], Some(0)))
            .expect("exec");
        check_tcb(&f, &sw, &exec.witness);
        assert_eq!(
            read_i64(&run_live_elf_exec("idempotent_parmove", &exec.elf_bytes)),
            exp
        );
    }
}

#[test]
fn law_conflicting_duplicate_and_reg_vs_nonreg_destination_fail_closed() {
    for reg_vs_reg in [true, false] {
        let (mut func, rm) =
            build_dead_and_live_gamma_fixture(PhysReg::gpr(0), PhysReg::gpr(0), true);
        if reg_vs_reg {
            let gn = func
                .nodes
                .iter()
                .find(|n| matches!(n.op, Op::Gamma { .. }))
                .unwrap()
                .id;
            let br0 = match &func.nodes[gn].op {
                Op::Gamma { branches, .. } => branches[0],
                _ => unreachable!(),
            };
            let args = func.regions[br0].arguments.clone();
            func.set_results(br0, vec![args[0], args[1]]);
        }
        let sw = empty_witness(&func);
        match select_function(&func, Some(&sw), Some(&rm), ArchProfile::X86_64Avx2) {
            Err(DangerSignal::MalformedBinary { detail }) => {
                assert!(detail.contains("duplicate destination") && detail.contains("conflicting"));
            }
            other => panic!("conflicting parallel moves (reg_vs_reg={reg_vs_reg}) got {other:?}"),
        }
    }
}
