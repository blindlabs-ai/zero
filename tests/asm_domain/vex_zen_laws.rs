#![forbid(unsafe_code)]

use crate::helpers::{
    build_loop_sw, build_u16_sum_or_cksum, build_utf8_scan, build_virtio_ring, cc_run_obj,
    check_tcb, cmp_x, collect_insn_slices, count_inner_cond_branches, objdump_bytes, read_u32,
    run_exec, sel_x, u16_bytes, verify_and_check_objdump,
};
use crate::objdump::objdump_elf;
use crate::rng::splitmix64;
use crate::sgemm::{build_const_sgemm_ir, make_const_sgemm_witness};
use zero::asm::isle::IslePattern;
use zero::asm::x86_64::EvexMem;
use zero::asm::{
    CpuCostModel, LoweredInstr, LoweredOp, SelectedClass, TargetCpu, all_target_cpus,
    compile_function_for_target_cpu, compile_x86_64_object, decode_evex_insn, emit_vex_alu_mem,
    encode_evex_mem_compressed, encode_evex_mem_exact_disp, encode_evex_vbroadcastss_mem,
    encode_evex_vfmadd231ps, encode_evex_vmovss_load, encode_evex_vmovss_store,
    encode_evex_vmovups_load, encode_evex_vmovups_store, encode_evex_vxorps, encode_vzeroupper,
    evex_tuple_scale, evex4_bytes, parse_target_cpu, select_function_for_target_cpu,
    sgemm_tile_schedule, verify_elf64_object,
};
use zero::ir::{AluKind, ArchProfile, DangerSignal, ElemTy, MachineOp, MachineOperand, PhysReg};

fn emem(base: u8, disp: i32) -> EvexMem {
    EvexMem {
        base,
        index: None,
        disp,
    }
}

fn dudect_trimmed_welch_t(a: &[f64], b: &[f64]) -> f64 {
    let trim_mv = |vals: &[f64]| -> Option<(f64, f64, usize)> {
        let mut s: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
        s.sort_by(|x, y| x.total_cmp(y));
        if s.len() >= 20 {
            s.truncate(((s.len() * 19) / 20).max(2));
        }
        if s.len() < 2 {
            return None;
        }
        let m = s.iter().sum::<f64>() / (s.len() as f64);
        let v = s.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / ((s.len() - 1) as f64);
        Some((m, v, s.len()))
    };
    let (Some((ma, va, na)), Some((mb, vb, nb))) = (trim_mv(a), trim_mv(b)) else {
        return 0.0;
    };
    let (diff, se_sq) = ((ma - mb).abs(), va / (na as f64) + vb / (nb as f64));
    if se_sq <= 1e-18 {
        if diff <= 1e-12 { 0.0 } else { 1_000_000.0 }
    } else {
        diff / se_sq.sqrt()
    }
}

fn ref_xdp_cksum(words: &[u16], n: usize) -> u32 {
    let s = words
        .iter()
        .take(n)
        .fold(0u32, |a, &w| a.wrapping_add(u32::from(w)));
    let f1 = (s & 0xFFFF) + (s >> 16);
    let f2 = (f1 & 0xFFFF) + (f1 >> 16);
    (!f2) & 0xFFFF
}

#[test]
fn law1_emit_vex_alu_mem_all_5_opcodes_vex2_vex3_r12_r13() {
    let opcodes = [
        (0xEB, "vpor"),
        (0xEF, "vpxor"),
        (0xDB, "vpand"),
        (0xFE, "vpaddd"),
        (0x74, "vpcmpeqb"),
    ];
    let addrs: &[(u8, Option<u8>, i32, bool, &str)] = &[
        (7, None, 0, true, "[rdi]"),
        (7, Some(0), 64, true, "[rdi+rax*1+0x40]"),
        (4, None, 32, true, "[rsp+0x20]"),
        (5, None, 0, true, "[rbp+0x0]"),
        (12, None, 0, false, "[r12]"),
        (7, Some(12), 64, false, "[rdi+r12*1+0x40]"),
        (13, None, 0, false, "[r13+0x0]"),
        (13, Some(12), 0, false, "[r13+r12*1+0x0]"),
        (8, Some(9), 256, false, "[r8+r9*1+0x100]"),
        (6, Some(10), -32, false, "[rsi+r10*1-0x20]"),
    ];
    for (opc, mnem) in opcodes {
        for l256 in [false, true] {
            let (vreg, ptr) = if l256 {
                ("ymm", "YMMWORD PTR")
            } else {
                ("xmm", "XMMWORD PTR")
            };
            for &(base, idx, disp, vex2, frag) in addrs {
                let (dst, vvvv) = if vex2 { (2, 3) } else { (10, 11) };
                let mut buf = Vec::new();
                emit_vex_alu_mem(&mut buf, opc, dst, vvvv, base, idx, disp, l256);
                if vex2 {
                    assert_eq!((buf[0], buf[2]), (0xC5, opc));
                } else {
                    assert_eq!((buf[0], buf[3]), (0xC4, opc));
                }
                if base == 13 && idx.is_none() && disp == 0 {
                    assert_eq!(
                        (buf[3], buf[4] >> 6, buf.last().copied()),
                        (opc, 1, Some(0))
                    );
                }
                if base == 12 && idx.is_none() && disp == 0 {
                    assert_eq!((buf[4] & 7, buf[5] & 7), (4, 4));
                }
                let dis = objdump_bytes("vex_mem", &buf, true);
                let lines: Vec<&str> = dis.lines().filter(|l| l.contains(mnem)).collect();
                assert_eq!(lines.len(), 1, "expected 1 `{mnem}`:\n{dis}");
                assert!(
                    lines[0].contains(&format!("{vreg}{dst}"))
                        && lines[0].contains(&format!("{vreg}{vvvv}"))
                        && lines[0].contains(ptr)
                        && lines[0].contains(frag)
                );
            }
        }
    }
}

#[test]
fn law2_nostd_utf8_ascii_scan_fused_vpor_disasm_live_parity_and_dudect() {
    for invert_sel in [true, false] {
        let mut f = build_utf8_scan(invert_sel, false);
        f.name = "nostd_utf8_ascii_scan".to_owned();
        let lf = verify_and_check_objdump(&f, "nostd_utf8_ascii_scan");
        let sw = build_loop_sw(&f);
        let obj = cmp_x(&f, Some(&sw));
        let dis = objdump_elf("nostd_utf8_ascii_scan", &obj.elf_bytes, true);
        assert_eq!(count_inner_cond_branches(&dis), 0, "B_inner != 0:\n{dis}");
        assert!(!dis.contains("vmovdqu"), "unexpected vmovdqu:\n{dis}");
        assert!(
            dis.lines()
                .filter(|l| l.contains("vpor") && l.contains("ymm") && l.contains("YMMWORD PTR ["))
                .count()
                >= 9
        );
        let mut stats = (0usize, 0usize);
        for blk in &obj.witness.blocks {
            let (s, e) = (blk.byte_offset, blk.byte_offset + blk.byte_len);
            if e <= obj.code_bytes.len() && e > s {
                let bdis = objdump_bytes("blk", &obj.code_bytes[s..e], true);
                let vp = bdis
                    .lines()
                    .filter(|l| {
                        l.contains("vpor") && l.contains("ymm") && l.contains("YMMWORD PTR [")
                    })
                    .count();
                if vp >= 8 {
                    stats = (vp, bdis.lines().filter(|l| l.contains("vmovdqu")).count());
                    break;
                }
            }
        }
        assert_eq!(stats, (8, 0));
        let run_case = |bytes: &[u8], n: usize| -> u8 {
            let exp = u8::from(bytes[..n].iter().all(|&b| (b & 0x80) == 0));
            let got = run_exec("utf8_mem", &lf, vec![bytes.to_vec()], vec![n as i64])[0];
            assert_eq!(got, exp, "utf8 mismatch n={n}");
            got
        };
        for n in [
            0usize, 1, 15, 31, 32, 33, 63, 64, 127, 128, 255, 256, 257, 287, 288, 289, 512,
        ] {
            let mut rng = 0x51A0_0000_u64 + n as u64;
            let pure: Vec<u8> = (0..n.max(1))
                .map(|_| (splitmix64(&mut rng) & 0x7F) as u8)
                .collect();
            let rp = run_case(&pure, n);
            if n > 0 {
                let mut dirty = pure.clone();
                for pos in [0, n / 2, n - 1] {
                    dirty[pos] |= 0x80;
                    assert_ne!(rp, run_case(&dirty, n));
                    dirty[pos] &= 0x7F;
                }
            }
        }
        if invert_sel {
            let out = cc_run_obj(
                "v0301_dudect",
                &obj.elf_bytes,
                concat!(
                    "#define _POSIX_C_SOURCE 199309L\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n#include <time.h>\n",
                    "extern uint8_t zero_nostd_utf8_ascii_scan(const uint8_t*,uint64_t,uint64_t);\n",
                    "static inline uint64_t now_ns(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC_RAW,&ts);return (uint64_t)ts.tv_sec*1000000000ULL+(uint64_t)ts.tv_nsec;}\n",
                    "static volatile uint64_t sink=0;\n",
                    "__attribute__((noinline)) static uint64_t time_batch(uint8_t *buf,uint8_t fill){memset(buf,fill,1024);for(int w=0;w<64;w++)sink^=zero_nostd_utf8_ascii_scan(buf,1024,1024);uint64_t t0=now_ns();for(int i=0;i<2000;i++)sink^=zero_nostd_utf8_ascii_scan(buf,1024,1024);return now_ns()-t0;}\n",
                    "int main(void){static _Alignas(64) uint8_t raw[64+1024];uint8_t *buf=raw+64;*(uint64_t*)(raw+56)=1024;for(int w=0;w<8;w++)sink^=time_batch(buf,(w&1)?0x7F:0x00);",
                    "for(int r=0;r<128;r++){uint64_t d0,d7;if((r&1)==0){d0=time_batch(buf,0x00);d7=time_batch(buf,0x7F);}else{d7=time_batch(buf,0x7F);d0=time_batch(buf,0x00);}printf(\"%llu %llu\\n\",(unsigned long long)d0,(unsigned long long)d7);}return sink==0xDEAD?1:0;}\n",
                ),
            );
            let (mut c0, mut c7) = (Vec::with_capacity(128), Vec::with_capacity(128));
            for line in out.lines() {
                let mut ws = line.split_whitespace();
                if let (Some(a), Some(b)) = (ws.next(), ws.next()) {
                    c0.push(a.parse::<f64>().unwrap());
                    c7.push(b.parse::<f64>().unwrap());
                }
            }
            assert_eq!(c0.len(), 128);
            let t_abs = dudect_trimmed_welch_t(&c0, &c7);
            assert!(t_abs < 4.5, "dudect |t| = {t_abs:.3} >= 4.5");
        }
    }
}

#[test]
fn law3_xdp_cksum_zero_regression_and_fail_closed_mem_guards() {
    let mut f_ck = build_u16_sum_or_cksum(ElemTy::U32, true, false, false);
    f_ck.name = "xdp_cksum".to_owned();
    let lf = verify_and_check_objdump(&f_ck, "xdp_cksum");
    let run_ck = |n: usize, mut rng: u64| -> u32 {
        let words: Vec<u16> = (0..n.max(1)).map(|_| splitmix64(&mut rng) as u16).collect();
        let got = read_u32(&run_exec(
            "xdp_mem",
            &lf,
            vec![u16_bytes(&words)],
            vec![n as i64],
        ));
        assert_eq!(got, ref_xdp_cksum(&words, n));
        got
    };
    for n in [0usize, 1, 15, 16, 31, 32, 64, 127, 128, 129, 255, 256, 300] {
        run_ck(n, 0xA5A5_0000 + n as u64);
    }
    assert_ne!(
        run_ck(256, 0x1111_2222_3333_4444),
        run_ck(256, 0x9999_8888_7777_6666)
    );
    let _ = verify_and_check_objdump(&build_virtio_ring(false), "virtio_ring");
    let f_utf = build_utf8_scan(true, false);
    let sw = build_loop_sw(&f_utf);
    let base_lf = sel_x(&f_utf, Some(&sw));
    for (kind, buf, elem_bytes) in [
        (AluKind::Or, u8::MAX, 1),
        (AluKind::Or, 0, 3),
        (AluKind::Sub, 0, 1),
    ] {
        let mut mutated = base_lf.clone();
        mutated.blocks[0].instrs.insert(
            0,
            LoweredInstr {
                op: LoweredOp::Alu {
                    kind,
                    dst: PhysReg::vec(0),
                    lhs: PhysReg::vec(0),
                    rhs: MachineOperand::Mem {
                        buf,
                        index: None,
                        disp: 0,
                        elem_bytes,
                    },
                    elem_ty: ElemTy::U8,
                },
                class: SelectedClass::VecU8x32,
                source_node: None,
                witness_op: MachineOp::NopMarker,
            },
        );
        assert!(matches!(
            compile_x86_64_object(&mutated).unwrap_err(),
            DangerSignal::MalformedBinary { .. }
        ));
    }
}

#[test]
fn law1_all_11_target_cpus_compile_zero_spills_and_verify_tcb() {
    let cpus = all_target_cpus();
    assert_eq!(cpus.len(), 11);
    for (s, exp) in [
        ("znver2", TargetCpu::Zen2),
        ("zen5", TargetCpu::Zen5),
        ("xeon-sapphirerapids", TargetCpu::XeonSapphireRapids),
        ("gnr", TargetCpu::XeonGraniteRapids),
    ] {
        assert_eq!(parse_target_cpu(s), Some(exp));
    }
    for (m, n, k) in [(64, 64, 64), (19, 57, 25)] {
        let (f, sw) = {
            let f = build_const_sgemm_ir(m, n, k);
            let sw = make_const_sgemm_witness(&f, m, n, k);
            (f, sw)
        };
        for &cpu in cpus {
            let lf = select_function_for_target_cpu(&f, Some(&sw), None, cpu).unwrap();
            assert_eq!((lf.reg_map.hot_spills, lf.reg_map.spills), (0, 0));
            assert!(lf.reg_map.stack_slots.is_empty());
            let compiled = compile_function_for_target_cpu(&f, Some(&sw), None, cpu).unwrap();
            verify_elf64_object(&compiled.elf_bytes).unwrap();
            check_tcb(&f, &sw, &compiled.witness);
            if cpu.spec().evex_512 {
                assert!(
                    compiled.uses_avx512
                        && lf.profile == ArchProfile::X86_64Avx512
                        && lf.reg_map.peak_vecs == 28
                );
            } else {
                assert!(!compiled.uses_avx512 && lf.profile == ArchProfile::X86_64Avx2);
            }
        }
    }
}

#[test]
fn law2_counterfactual_zen2_vex_bit_identical_vs_zen5_xeon_evex_zmm31() {
    for (m, n, k) in [(64, 64, 64), (19, 57, 25)] {
        let f = build_const_sgemm_ir(m, n, k);
        let sw = make_const_sgemm_witness(&f, m, n, k);
        let avx2 = cmp_x(&f, Some(&sw));
        let zen2 = compile_function_for_target_cpu(&f, Some(&sw), None, TargetCpu::Zen2).unwrap();
        let zen5 = compile_function_for_target_cpu(&f, Some(&sw), None, TargetCpu::Zen5).unwrap();
        let spr =
            compile_function_for_target_cpu(&f, Some(&sw), None, TargetCpu::XeonSapphireRapids)
                .unwrap();
        assert_eq!(
            (&zen2.code_bytes, &zen2.elf_bytes),
            (&avx2.code_bytes, &avx2.elf_bytes)
        );
        assert!(!zen2.uses_avx512 && zen2.code_bytes.contains(&0xC4));
        assert!(
            collect_insn_slices(&zen2)
                .into_iter()
                .all(|b| b.first() != Some(&0x62))
        );
        assert!(
            !objdump_bytes(&format!("zen2_{m}_{n}_{k}"), &zen2.code_bytes, false).contains("zmm")
        );
        for (label, c) in [("zen5", &zen5), ("spr", &spr)] {
            assert!(zen2.code_bytes != c.code_bytes && c.uses_avx512);
            let evex: Vec<&[u8]> = collect_insn_slices(c)
                .into_iter()
                .filter(|b| b.first() == Some(&0x62))
                .collect();
            assert!(!evex.is_empty());
            for b in evex {
                assert_eq!(decode_evex_insn(b).unwrap().len, b.len());
            }
            let dis = objdump_bytes(&format!("{label}_{m}_{n}_{k}"), &c.code_bytes, false);
            for r in 16..=27 {
                assert!(dis.contains(&format!("zmm{r}")), "{label} missing zmm{r}");
            }
        }
    }
}

#[test]
fn law3_counterfactual_cpu_cost_model_schedules_distinct() {
    let (z1, z2, z4, z5, gnr) = (
        CpuCostModel::new(TargetCpu::Zen1),
        CpuCostModel::new(TargetCpu::Zen2),
        CpuCostModel::new(TargetCpu::Zen4),
        CpuCostModel::new(TargetCpu::Zen5),
        CpuCostModel::new(TargetCpu::XeonGraniteRapids),
    );
    assert_ne!(z2.sgemm_schedule(), z5.sgemm_schedule());
    assert_ne!(z5.sgemm_schedule(), gnr.sgemm_schedule());
    assert_ne!(z1.sgemm_schedule(), gnr.sgemm_schedule());
    assert_eq!(z2.sgemm_schedule(), sgemm_tile_schedule(TargetCpu::Zen2));
    assert_eq!((z2.sgemm_schedule().mr, z2.sgemm_schedule().nr), (4, 24));
    assert_eq!((z5.sgemm_schedule().mr, z5.sgemm_schedule().nr), (8, 32));
    assert_eq!(gnr.spec.l1d_bytes, 48 * 1024);
    assert!(
        z1.op_cost(SelectedClass::VecI32x8, IslePattern::Fma)
            .rtp_tenths
            > z2.op_cost(SelectedClass::VecI32x8, IslePattern::Fma)
                .rtp_tenths
    );
    assert!(
        z4.op_cost(SelectedClass::VecF32x16, IslePattern::Fma)
            .rtp_tenths
            > z5.op_cost(SelectedClass::VecF32x16, IslePattern::Fma)
                .rtp_tenths
    );
    assert_ne!(
        z5.op_cost(SelectedClass::VecF32x16, IslePattern::Load),
        CpuCostModel::new(TargetCpu::XeonSkylake)
            .op_cost(SelectedClass::VecF32x16, IslePattern::Load)
    );
}

#[test]
fn law4_objdump_roundtrip_compressed_disp8_and_exact_disp32() {
    assert_eq!(
        (
            evex_tuple_scale(1, 0, 0x10, 2),
            evex_tuple_scale(2, 1, 0x18, 2),
            evex_tuple_scale(1, 2, 0x10, 0)
        ),
        (64, 4, 4)
    );
    let mut stream = Vec::new();
    let cases = [
        (encode_evex_vmovups_load(20, emem(12, 256), 2), 4, 256),
        (encode_evex_vmovups_store(emem(13, -128), 21, 2), -2, -128),
        (encode_evex_vbroadcastss_mem(27, emem(14, 32), 2), 8, 32),
        (encode_evex_vmovss_load(18, emem(7, 16)), 4, 16),
        (encode_evex_vmovss_store(emem(7, 20), 19), 5, 20),
    ];
    for (bytes, raw, scaled) in cases {
        let dec = decode_evex_insn(&bytes).unwrap();
        assert_eq!((dec.md, dec.disp_raw, dec.disp_scaled), (1, raw, scaled));
        stream.extend_from_slice(&bytes);
    }
    let raw_comp = encode_evex_mem_compressed(
        evex4_bytes(22, 0, 10, 0, false, 1, 0, 0, 2),
        0x10,
        22,
        emem(10, 64),
        64,
    );
    assert_eq!(decode_evex_insn(&raw_comp).unwrap().disp_scaled, 64);
    stream.extend_from_slice(&raw_comp);
    stream.extend_from_slice(&encode_evex_vxorps(19, 19, 19, 2));
    stream.extend_from_slice(&encode_evex_vfmadd231ps(22, 26, 24, 2));
    stream.extend_from_slice(&encode_vzeroupper());
    let comp_dis = objdump_bytes("evex_disp8_compressed", &stream, false);
    for pat in [
        "vmovups 0x100(%r12),%zmm20",
        "vmovups %zmm21,-0x80(%r13)",
        "vbroadcastss 0x20(%r14),%zmm27",
        "vmovss 0x10(%rdi),%xmm18",
        "vmovss %xmm19,0x14(%rdi)",
        "vfmadd231ps %zmm24,%zmm26,%zmm22",
        "vzeroupper",
    ] {
        assert!(comp_dis.contains(pat), "missing `{pat}` in:\n{comp_dis}");
    }
    let exact = encode_evex_mem_exact_disp(
        evex4_bytes(24, 0, 4, 0, false, 1, 0, 0, 2),
        0x10,
        24,
        emem(4, 128),
    );
    let dec = decode_evex_insn(&exact).unwrap();
    assert_eq!((dec.md, dec.disp_raw, dec.disp_scaled), (2, 128, 128));
    assert!(
        objdump_bytes("evex_disp32_exact", &exact, false).contains("vmovups 0x80(%rsp),%zmm24")
    );
    let f = build_const_sgemm_ir(64, 64, 64);
    let sw = make_const_sgemm_witness(&f, 64, 64, 64);
    let zen5 = compile_function_for_target_cpu(&f, Some(&sw), None, TargetCpu::Zen5).unwrap();
    let mut saw_disp32 = false;
    for b in collect_insn_slices(&zen5)
        .into_iter()
        .filter(|b| b.first() == Some(&0x62))
    {
        let d = decode_evex_insn(b).unwrap();
        assert!(!(d.md == 1 && d.disp_raw != 0));
        if d.md == 2 {
            saw_disp32 = true;
            assert_eq!(d.disp_raw, d.disp_scaled);
        }
    }
    assert!(saw_disp32);
    let zdis = objdump_bytes("zen5_sgemm_exact_disp32", &zen5.code_bytes, false);
    assert!(zdis.contains("0x40(%rsp,%r10,1)") && zdis.contains("0x80(%rsp,%r10,1)"));
}
