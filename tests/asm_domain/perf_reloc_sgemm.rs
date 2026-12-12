#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;

use crate::buf::static_buf;
use crate::exec::{run_live_elf_exec, run_live_elf_output};
use crate::helpers::{
    build_hex_0d, build_lut16_hex_1d, build_memchr_scan, build_u16_sum_or_cksum, build_utf8_scan,
    build_virtio_ring, ci, cmp_x, exec_spec, f32_bytes, new_theta, next_seq, pn, read_i64, sel_x,
    verify_and_check_objdump, wire_theta,
};
use crate::sgemm::{build_const_sgemm_ir, make_const_sgemm_witness};
use zero::asm::{
    EM_X86_64, ExecSpec, LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, MonoidAsmSummary,
    SelectedClass, classify_monoid_avx2_summary, compile_x86_64_exec, elf64_exec_data_vaddr,
    has_zero_d_lut8, verify_elf64_executable, verify_elf64_object,
};
use zero::ir::{
    AluKind, ArchProfile, BufAccess, CmpKind, ElemTy, Function, MachineOp, MachineOperand, Op,
    PhysReg, ProofTier, ReducedState, RegMap, RegionInvariant, RewriteTrace, RvsdgModule,
    SafetyWitness, ValueDomain,
};
use zero::tcb::{check_lowering, verify_all};

const XOR_MASK: u64 = 0x1357_2468;
const DEAD_ZONE_SIZES: [usize; 7] = [2944, 3200, 3708, 3756, 3855, 7040, 7500];

#[test]
fn law_v030_monoid_asm_summary_all_classes() {
    let mk = |k: &str, e: &str, sc: usize, bl: bool| {
        Some(MonoidAsmSummary {
            kind_tag: k.to_owned(),
            epilogue_tag: e.to_owned(),
            iv_stride: 1,
            slice_count: sc,
            branchless_inner: bl,
        })
    };
    let f_utf = build_utf8_scan(true, false);
    assert_eq!(
        classify_monoid_avx2_summary(&f_utf),
        mk("AssocFold(BitOr,e8,a8,hb=true)", "HighBitZeroBool", 1, true)
    );
    let ck = mk("AssocFold(Add,e16,a32,hb=false)", "Rfc1071Fold16", 1, true);
    assert_eq!(
        classify_monoid_avx2_summary(&build_u16_sum_or_cksum(ElemTy::U32, true, true, false)),
        ck
    );
    assert_eq!(
        classify_monoid_avx2_summary(&build_u16_sum_or_cksum(ElemTy::U32, true, false, false)),
        ck
    );
    assert_eq!(
        classify_monoid_avx2_summary(&build_virtio_ring(false)),
        mk("MaskedRingStride(Add,e16,a64)", "Identity", 2, true)
    );
    assert_eq!(
        classify_monoid_avx2_summary(&build_memchr_scan()),
        mk("BytePredScan(e8)", "FirstMatchIndexOrBound", 1, false)
    );
    assert_eq!(
        classify_monoid_avx2_summary(&build_lut16_hex_1d()),
        mk("Lut16Map(in8,out16)", "None", 2, true)
    );
    assert!(!has_zero_d_lut8(&f_utf));
    let f0 = build_hex_0d("hex0d");
    assert!(has_zero_d_lut8(&f0) && classify_monoid_avx2_summary(&f0).is_none());
    let mut f_inv = Function::new("invalid_empty");
    f_inv.return_tys = vec![ElemTy::U64];
    assert!(classify_monoid_avx2_summary(&f_inv).is_none());
    let mut f_sc = Function::new("scalar_const");
    f_sc.return_tys = vec![ElemTy::U64];
    let rr = f_sc.root_region;
    let c7 = ci(&mut f_sc, rr, ElemTy::U64, 7);
    f_sc.set_results(rr, vec![c7]);
    assert!(classify_monoid_avx2_summary(&f_sc).is_none());
}

#[test]
fn law_v030_zen2_operator_norm_floor_and_dudect() {
    let mut f_utf = build_utf8_scan(false, false);
    f_utf.name = "utf8_ascii_scan".to_owned();
    let mut f_ck = build_u16_sum_or_cksum(ElemTy::U32, true, false, false);
    f_ck.name = "xdp_cksum".to_owned();
    let _ = verify_and_check_objdump(&f_utf, "bench_utf8");
    let _ = verify_and_check_objdump(&f_ck, "bench_xdp");
    let obj_utf = cmp_x(&f_utf, None);
    let obj_ck = cmp_x(&f_ck, None);
    let dir = std::env::temp_dir().join(format!(
        "zero_v030_h2h_{}_{}",
        std::process::id(),
        next_seq()
    ));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("utf8.o"), &obj_utf.elf_bytes).unwrap();
    fs::write(dir.join("ck.o"), &obj_ck.elf_bytes).unwrap();
    fs::write(
        dir.join("peer.rs"),
        concat!(
            "#[no_mangle] #[inline(never)] pub extern \"C\" fn rustc_xdp_cksum(w: &[u16; 256], n: usize) -> u32 {\n",
            "  let mut s = 0u32; for &x in &w[..n.min(256)] { s = s.wrapping_add(u32::from(x)); }\n",
            "  let f1 = (s & 0xFFFF) + (s >> 16); let f2 = (f1 & 0xFFFF) + (f1 >> 16); (!f2) & 0xFFFF\n}\n",
            "#[no_mangle] #[inline(never)] pub extern \"C\" fn rustc_utf8_ascii_scan(b: &[u8; 1024], n: usize) -> u8 {\n",
            "  let mut a = 0u8; for &x in &b[..n.min(1024)] { a |= x; } u8::from((a & 0x80) == 0)\n}\n",
        ),
    )
    .unwrap();
    fs::write(
        dir.join("bench.c"),
        concat!(
            "#define _GNU_SOURCE\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n",
            "extern uint8_t zero_utf8_ascii_scan(const uint8_t*,uint64_t,uint64_t);\n",
            "extern uint32_t zero_xdp_cksum(const uint16_t*,uint64_t,uint64_t);\n",
            "extern uint8_t rustc_utf8_ascii_scan(const uint8_t*,uint64_t);\n",
            "extern uint32_t rustc_xdp_cksum(const uint16_t*,uint64_t);\n",
            "static inline uint64_t now_ns(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC_RAW,&ts);return (uint64_t)ts.tv_sec*1000000000ULL+(uint64_t)ts.tv_nsec;}\n",
            "static int cmp_d(const void *a,const void *b){double da=*(const double*)a,db=*(const double*)b;return (da>db)-(da<db);}\n",
            "static volatile uint64_t sink=0;\n",
            "int main(void){static _Alignas(32) uint8_t u0[1056],u7[1056],wr[544];\n",
            "uint8_t *b0=u0+32,*b7=u7+32;uint16_t *w=(uint16_t*)(wr+32);\n",
            "*(uint64_t*)(u0+24)=1024;*(uint64_t*)(u7+24)=1024;*(uint64_t*)(wr+24)=256;\n",
            "for(int i=0;i<1024;i++){b0[i]=0;b7[i]=0x7F;} for(int i=0;i<256;i++)w[i]=(uint16_t)(i*257+13);\n",
            "if(zero_utf8_ascii_scan(b7,1024,1024)!=rustc_utf8_ascii_scan(b7,1024))return 2;\n",
            "if(zero_xdp_cksum(w,256,256)!=rustc_xdp_cksum(w,256))return 3;\n",
            "double zu[5],ru[5],zc[5],rc[5],t00[5],t7f[5];\n",
            "for(int k=0;k<5;k++){uint64_t s=now_ns();for(int i=0;i<200000;i++)sink^=zero_utf8_ascii_scan(b7,1024,1024);zu[k]=(now_ns()-s)/200000.0;\n",
            "s=now_ns();for(int i=0;i<200000;i++)sink^=rustc_utf8_ascii_scan(b7,1024);ru[k]=(now_ns()-s)/200000.0;\n",
            "s=now_ns();for(int i=0;i<400000;i++)sink^=zero_xdp_cksum(w,256,256);zc[k]=(now_ns()-s)/400000.0;\n",
            "s=now_ns();for(int i=0;i<400000;i++)sink^=rustc_xdp_cksum(w,256);rc[k]=(now_ns()-s)/400000.0;\n",
            "s=now_ns();for(int i=0;i<200000;i++)sink^=zero_utf8_ascii_scan(b0,1024,1024);t00[k]=(now_ns()-s)/200000.0;\n",
            "s=now_ns();for(int i=0;i<200000;i++)sink^=zero_utf8_ascii_scan(b7,1024,1024);t7f[k]=(now_ns()-s)/200000.0;}\n",
            "qsort(zu,5,8,cmp_d);qsort(ru,5,8,cmp_d);qsort(zc,5,8,cmp_d);qsort(rc,5,8,cmp_d);qsort(t00,5,8,cmp_d);qsort(t7f,5,8,cmp_d);\n",
            "printf(\"%.4f %.4f %.4f %.4f %.4f %.4f\\n\",zu[2],ru[2],zc[2],rc[2],t00[2],t7f[2]);return sink==0xDEAD?1:0;}\n",
        ),
    )
    .unwrap();
    assert!(
        Command::new("rustc")
            .args([
                "--crate-type=staticlib",
                "-C",
                "opt-level=3",
                "-C",
                "target-cpu=native",
                "-o"
            ])
            .arg(dir.join("libpeer.a"))
            .arg(dir.join("peer.rs"))
            .status()
            .expect("rustc")
            .success()
    );
    assert!(
        Command::new("cc")
            .args(["-O3", "-march=native", "-o"])
            .arg(dir.join("bench"))
            .arg(dir.join("bench.c"))
            .arg(dir.join("utf8.o"))
            .arg(dir.join("ck.o"))
            .arg(dir.join("libpeer.a"))
            .status()
            .expect("cc")
            .success()
    );
    let out = Command::new(dir.join("bench")).output().expect("bench");
    let _ = fs::remove_dir_all(&dir);
    assert!(out.status.success(), "bench status {:?}", out.status);
    let v: Vec<f64> = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .map(|x| x.parse().unwrap())
        .collect();
    let (utf_ratio, xdp_ratio, dudect_ratio) =
        (v[1] / v[0], v[3] / v[2], (v[4] / v[5]).max(v[5] / v[4]));
    assert!(utf_ratio >= 0.72, "utf8 ratio {utf_ratio:.3}x < 0.72x");
    assert!(xdp_ratio >= 0.85, "xdp ratio {xdp_ratio:.3}x < 0.85x");
    assert!(dudect_ratio < 1.05);
}

fn li(op: LoweredOp, w: MachineOp) -> LoweredInstr {
    LoweredInstr {
        op,
        class: SelectedClass::Scalar64,
        source_node: None,
        witness_op: w,
    }
}

fn li_mov(dst: PhysReg, src: MachineOperand) -> LoweredInstr {
    li(LoweredOp::Mov { dst, src }, MachineOp::Mov { dst, src })
}

fn li_alu(k: AluKind, d: PhysReg, l: PhysReg, r: MachineOperand, t: ElemTy) -> LoweredInstr {
    li(
        LoweredOp::Alu {
            kind: k,
            dst: d,
            lhs: l,
            rhs: r,
            elem_ty: t,
        },
        MachineOp::Alu {
            kind: k,
            dst: d,
            lhs: l,
            rhs: r,
            width_bits: 64,
        },
    )
}

fn li_ld(dst: PhysReg, buf: u8, idx: Option<PhysReg>, disp: i32, elem_ty: ElemTy) -> LoweredInstr {
    let w_idx = idx.map_or(MachineOperand::Imm(i64::from(disp)), MachineOperand::Reg);
    li(
        LoweredOp::Load {
            dst,
            buf,
            idx,
            disp,
            elem_ty,
            vec_lanes: 1,
        },
        MachineOp::Load {
            dst,
            buf,
            idx: w_idx,
            elem_ty,
        },
    )
}

fn li_cbr(
    k: CmpKind,
    l: PhysReg,
    r: MachineOperand,
    inv: bool,
    wk: CmpKind,
    tgt: usize,
) -> LoweredInstr {
    let lo = LoweredOp::CmpBranch {
        kind: k,
        lhs: l,
        rhs: r,
        invert: inv,
        target_block: tgt,
    };
    let mo = MachineOp::CmpBranch {
        kind: wk,
        lhs: l,
        rhs: r,
        target_block: tgt,
    };
    li(lo, mo)
}

fn build_padded_xor_kernel(pad_bytes: usize) -> LoweredFunction {
    let mut rm = RegMap::default();
    rm.buf_regs.insert(0, PhysReg::gpr(4));
    rm.buf_regs.insert(1, PhysReg::gpr(3));
    let mut ins = Vec::new();
    let mut rem = pad_bytes;
    assert_ne!(rem, 1);
    if rem % 2 == 1 {
        ins.push(li_mov(
            PhysReg::gpr(2),
            MachineOperand::Reg(PhysReg::gpr(1)),
        ));
        rem -= 3;
    }
    for _ in 0..(rem / 2) {
        ins.push(li_mov(PhysReg::gpr(0), MachineOperand::Imm(0)));
    }
    let r0 = PhysReg::gpr(0);
    ins.push(li_ld(r0, 0, None, 0, ElemTy::U64));
    ins.push(li_alu(
        AluKind::Xor,
        r0,
        r0,
        MachineOperand::Imm(XOR_MASK as i64),
        ElemTy::U64,
    ));
    ins.push(li(
        LoweredOp::Store {
            buf: 1,
            idx: None,
            disp: 0,
            src: r0,
            elem_ty: ElemTy::U64,
            vec_lanes: 1,
        },
        MachineOp::Store {
            buf: 1,
            idx: MachineOperand::Imm(0),
            src: r0,
            elem_ty: ElemTy::U64,
        },
    ));
    ins.push(li(
        LoweredOp::Ret { vals: vec![] },
        MachineOp::Ret { vals: vec![] },
    ));
    LoweredFunction {
        name: format!("w8_reloc_pad_{pad_bytes}"),
        profile: ArchProfile::X86_64Avx2,
        primary_class: SelectedClass::Scalar64,
        reg_map: rm,
        blocks: vec![LoweredBlock {
            id: 0,
            region: 0,
            align16: false,
            is_loop_header: false,
            instrs: ins,
        }],
        scalar_param_regs: vec![],
        scalar_param_tys: vec![],
        buf_count: 2,
        buf_elems: vec![ElemTy::U64; 2],
        buf_lanes: vec![1, 1],
        buf_block_bytes: vec![8, 8],
        buf_readonly: vec![true, false],
        buf_dyn_len: vec![false, false],
        return_tys: vec![],
        packed_info: None,
        has_theta: false,
    }
}

fn verify_and_run_reloc(tag: &str, lf: &LoweredFunction, spec: &ExecSpec) -> (usize, Vec<u8>) {
    let exec = compile_x86_64_exec(lf, spec).unwrap_or_else(|e| panic!("compile {tag}: {e}"));
    let sum = verify_elf64_executable(&exec.elf_bytes).unwrap();
    assert!(sum.machine == EM_X86_64 && sum.has_nonexec_gnu_stack && sum.wx_enforced);
    assert_eq!(sum.data_vaddr, elf64_exec_data_vaddr(exec.code_bytes.len()));
    let out = run_live_elf_output(tag, &exec.elf_bytes);
    assert_eq!(out.status.code(), Some(0), "{tag} exit {:?}", out.status);
    (exec.witness.layout.code_len, out.stdout)
}

#[test]
fn w8_exec_dead_zone_sizes_live_and_counterfactual() {
    let base_lf = build_padded_xor_kernel(0);
    let (in_a, in_b): (u64, u64) = (0xCAFE_BABE_DEAD_BEEF, 0x0123_4567_89AB_CDEF);
    let run_u64 = |tag: &str, lf: &LoweredFunction, v: u64| {
        verify_and_run_reloc(
            tag,
            lf,
            &exec_spec(
                vec![v.to_le_bytes().to_vec(), vec![0u8; 8]],
                vec![],
                Some(1),
            ),
        )
    };
    let (base_len, base_out) = run_u64("base0", &base_lf, in_a);
    assert!(base_len < 256 && base_out == (in_a ^ XOR_MASK).to_le_bytes());
    for target in DEAD_ZONE_SIZES {
        let lf = build_padded_xor_kernel(target - base_len);
        let (la, oa) = run_u64(&format!("dz_{target}_a"), &lf, in_a);
        let (lb, ob) = run_u64(&format!("dz_{target}_b"), &lf, in_b);
        assert_eq!((la, lb), (target, target));
        assert_eq!(
            (oa.as_slice(), ob.as_slice()),
            (
                (in_a ^ XOR_MASK).to_le_bytes().as_slice(),
                (in_b ^ XOR_MASK).to_le_bytes().as_slice()
            )
        );
        assert!(oa != ob && oa != [0u8; 8]);
    }
}

#[test]
fn w8_exec_exact_data_vaddr_across_loops_returns_and_stack_args() {
    let base_lf = build_padded_xor_kernel(0);
    let base_len = compile_x86_64_exec(&base_lf, &ExecSpec::default())
        .unwrap()
        .witness
        .layout
        .code_len;
    for target in [3200usize, 7500usize] {
        let lf = build_padded_xor_kernel(target - base_len);
        let in0: u64 = 0x1122_3344_5566_7788;
        let mut sp = exec_spec(
            vec![in0.to_le_bytes().to_vec(), vec![0u8; 8]],
            vec![],
            Some(1),
        );
        (sp.bench_iters, sp.batch_blocks) = (3, 2);
        let (cl, out) = verify_and_run_reloc(&format!("loop_{target}"), &lf, &sp);
        assert!(cl == target && out == (in0 ^ XOR_MASK).to_le_bytes());
    }
    let mut lf = build_padded_xor_kernel(3756 - base_len);
    lf.name = "w8_reloc_ret_stack".to_owned();
    lf.return_tys = vec![ElemTy::U64];
    lf.scalar_param_regs = [5, 6, 7, 8, 10, 11].map(PhysReg::gpr).to_vec();
    lf.reg_map.callee_saved = [8, 10, 11].map(PhysReg::gpr).to_vec();
    *lf.blocks[0].instrs.last_mut().unwrap() = li(
        LoweredOp::Ret {
            vals: vec![PhysReg::gpr(0)],
        },
        MachineOp::Ret {
            vals: vec![PhysReg::gpr(0)],
        },
    );
    let in_ret: u64 = 0xDEAD_C0DE_1234_5678;
    let (_, out) = verify_and_run_reloc(
        "ret_stack_3756",
        &lf,
        &exec_spec(
            vec![in_ret.to_le_bytes().to_vec(), vec![0u8; 8]],
            vec![1, 2, 3, 4, 5, 6],
            None,
        ),
    );
    assert_eq!(out, (in_ret ^ XOR_MASK).to_le_bytes());
}

#[test]
fn w8_exec_dyn_len_multiblock_preserves_minus8_header() {
    use AluKind as A;
    use CmpKind as C;
    use ElemTy::{I64, U64};
    let (imm, reg) = (MachineOperand::Imm, MachineOperand::Reg);
    let g = PhysReg::gpr;
    let (acc, idx, n_arg, ptr, hdr, aln, elem) = (g(0), g(1), g(2), g(4), g(5), g(6), g(7));
    let mut rm = RegMap::default();
    rm.buf_regs.insert(0, ptr);
    let blk = |id, lh, instrs| LoweredBlock {
        id,
        region: 0,
        align16: false,
        is_loop_header: lh,
        instrs,
    };
    let b0 = blk(
        0,
        false,
        vec![
            li_mov(acc, imm(0)),
            li_mov(idx, imm(0)),
            li_alu(A::And, aln, ptr, imm(31), U64),
            li_cbr(C::Ne, aln, imm(0), false, C::Ne, 2),
            li_ld(hdr, 0, None, -8, I64),
            li_cbr(C::Le, hdr, imm(0), false, C::Le, 2),
        ],
    );
    let b1 = blk(
        1,
        true,
        vec![
            li_cbr(C::Lt, idx, reg(hdr), true, C::Ge, 2),
            li_cbr(C::Lt, idx, reg(n_arg), true, C::Ge, 2),
            li_ld(elem, 0, Some(idx), 0, I64),
            li_alu(A::Mul, elem, elem, imm(3), I64),
            li_alu(A::Add, elem, elem, imm(1), I64),
            li_alu(A::Add, acc, acc, reg(elem), I64),
            li_alu(A::Add, idx, idx, imm(1), I64),
            li(
                LoweredOp::Jump { target_block: 1 },
                MachineOp::Jump { target_block: 1 },
            ),
        ],
    );
    let b2 = blk(
        2,
        false,
        vec![li(
            LoweredOp::Ret { vals: vec![acc] },
            MachineOp::Ret { vals: vec![acc] },
        )],
    );
    let lf = LoweredFunction {
        name: "w8_dyn_len_minus8_acc".to_owned(),
        profile: ArchProfile::X86_64Avx2,
        primary_class: SelectedClass::Scalar64,
        reg_map: rm,
        blocks: vec![b0, b1, b2],
        scalar_param_regs: vec![n_arg],
        scalar_param_tys: vec![I64],
        buf_count: 1,
        buf_elems: vec![I64],
        buf_lanes: vec![8],
        buf_block_bytes: vec![64],
        buf_readonly: vec![true],
        buf_dyn_len: vec![true],
        return_tys: vec![I64],
        packed_info: None,
        has_theta: false,
    };
    let xs_full: [i64; 8] = [10, -4, 7, 100, -25, 13, 0, -9];
    let xs_odd: [i64; 5] = [10, -4, 7, 100, -9];
    for (tag, xs, batch_blocks, bench_iters) in [
        ("dyn8_b256_i1", xs_full.as_slice(), 256usize, 1u64),
        ("dyn8_b256_i3", xs_full.as_slice(), 256, 3),
        ("dyn5_b64_i2", xs_odd.as_slice(), 64, 2),
    ] {
        let exp: i64 = xs.iter().fold(0i64, |a, &v| {
            a.wrapping_add(v.wrapping_mul(3).wrapping_add(1))
        });
        let raw: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut sp = exec_spec(vec![raw], vec![xs.len() as i64], None);
        (sp.bench_iters, sp.batch_blocks) = (bench_iters, batch_blocks);
        let (_, out) = verify_and_run_reloc(tag, &lf, &sp);
        assert_eq!(out.len(), 8);
        let got = read_i64(&out);
        assert!(got != 0 && got == exp, "{tag} got={got} exp={exp}");
    }
}

pub(crate) fn build_param_sgemm_ir(max_dim: usize) -> (Function, SafetyWitness) {
    use ElemTy::{F32 as F, MemToken as M, U64 as U};
    let mut f = Function::new("sgemm_f32_param");
    for (id, nm, acc) in [
        (0, "a", BufAccess::ReadOnly),
        (1, "b", BufAccess::ReadOnly),
        (2, "c", BufAccess::MutNoAlias),
    ] {
        f.add_buf(static_buf(
            id,
            nm,
            acc,
            F,
            max_dim * max_dim,
            ValueDomain::top(),
        ));
    }
    let dm = ValueDomain::range(0, max_dim as i128);
    let (md, nd, kd) = (
        f.add_param("m", U, dm),
        f.add_param("n", U, dm),
        f.add_param("k", U, dm),
    );
    let r = f.root_region;
    let (mem0, c0) = (pn(&mut f, r, M, Op::MemInit), ci(&mut f, r, U, 0));
    let (ib, ia) = new_theta(&mut f, r, &[M, U]);
    let (ij0, ic1) = (ci(&mut f, ib, U, 0), ci(&mut f, ib, U, 1));
    let (jb, ja) = new_theta(&mut f, ib, &[M, U]);
    let (jk0, jacc0, jc1) = (
        ci(&mut f, jb, U, 0),
        pn(&mut f, jb, F, Op::ConstF32(0)),
        ci(&mut f, jb, U, 1),
    );
    let (kb, ka) = new_theta(&mut f, jb, &[M, U, F]);
    {
        let b = crate::helpers::ir(&mut f, kb);
        let kc1 = b.c(U, 1);
        let (ar, br) = (b.mul(U, ia[1], kd), b.mul(U, ka[1], nd));
        let (ai, bi) = (b.add(U, ar, ka[1]), b.add(U, br, ja[1]));
        let (av, bv) = (b.ld(F, ka[0], 0, ai), b.ld(F, ka[0], 1, bi));
        let (nacc, nkk) = (b.p(F, Op::Fma(av, bv, ka[2])), b.add(U, ka[1], kc1));
        let kc = b.cmp(CmpKind::Ult, nkk, kd);
        b.res(vec![kc, ka[0], nkk, nacc]);
    }
    let kt = wire_theta(&mut f, jb, vec![ja[0], jk0, jacc0], kb, &[M, U, F]);
    {
        let b = crate::helpers::ir(&mut f, jb);
        let cr = b.mul(U, ia[1], nd);
        let ci_ = b.add(U, cr, ja[1]);
        let (cs, nj) = (b.st(kt[0], 2, ci_, kt[2]), b.add(U, ja[1], jc1));
        let jc = b.cmp(CmpKind::Ult, nj, nd);
        b.res(vec![jc, cs, nj]);
    }
    let jt = wire_theta(&mut f, ib, vec![ia[0], ij0], jb, &[M, U]);
    {
        let b = crate::helpers::ir(&mut f, ib);
        let ni = b.add(U, ia[1], ic1);
        let ic = b.cmp(CmpKind::Ult, ni, md);
        b.res(vec![ic, jt[0], ni]);
    }
    let _ = wire_theta(&mut f, r, vec![mem0, c0], ib, &[M, U]);
    f.set_results(r, vec![]);
    let idx_dom = ValueDomain::range(0, max_dim.saturating_sub(1) as i128);
    let mut vals: Vec<BTreeMap<_, _>> = vec![[(md, dm), (nd, dm), (kd, dm)].into_iter().collect()];
    for node in [ia[1], ja[1], ka[1]] {
        let mut nxt = vals.last().unwrap().clone();
        nxt.insert(node, idx_dom);
        vals.push(nxt);
    }
    let regions = f
        .regions
        .iter()
        .map(|rg| {
            let st = vals
                .get(rg.id)
                .map_or_else(ReducedState::top, |v| ReducedState {
                    values: v.clone(),
                    ..ReducedState::top()
                });
            (
                rg.id,
                RegionInvariant {
                    region: rg.id,
                    entry_state: st.clone(),
                    exit_state: st,
                    loop_invariant: None,
                },
            )
        })
        .collect();
    (
        f,
        SafetyWitness {
            function_name: "sgemm_f32_param".to_owned(),
            regions,
            obligations: vec![],
        },
    )
}

fn check_sgemm_and_parity(
    tag: &str,
    f: &Function,
    sw: &SafetyWitness,
    dims: (usize, usize, usize),
    args: Vec<i64>,
) -> (LoweredFunction, Vec<u8>) {
    let lf = sel_x(f, Some(sw));
    assert!(
        (lf.reg_map.spills, lf.reg_map.hot_spills) == (0, 0)
            && lf.reg_map.frame_bytes >= 4160
            && lf.reg_map.frame_bytes % 32 == 0
    );
    assert!(lf.blocks.iter().any(|b| b.instrs.iter().any(|i| matches!(
        i.op,
        LoweredOp::Load { buf: u8::MAX, .. } | LoweredOp::Store { buf: u8::MAX, .. }
    ))));
    let obj = cmp_x(f, Some(sw));
    assert!(obj.code_bytes.contains(&0xC4));
    assert!(
        obj.code_bytes
            .windows(4)
            .any(|w| w[0] == 0xC4 && w[3] == 0xB8)
    );
    assert!(obj.code_bytes.windows(2).any(|w| w == [0x0F, 0x18]));
    assert!(verify_elf64_object(&obj.elf_bytes).unwrap().text_size > 0);
    let m_mod = RvsdgModule::single(f.clone());
    let rep = verify_all(&m_mod, &m_mod, sw, &RewriteTrace::default(), &obj.witness).unwrap();
    assert_eq!(rep.proof_tier, ProofTier::FloatApproxSafety);
    let (m, n, k) = dims;
    let a: Vec<f32> = (0..m * k)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.0625)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.0625)
        .collect();
    let mut rc = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            for j in 0..n {
                rc[i * n + j] = av.mul_add(b[p * n + j], rc[i * n + j]);
            }
        }
    }
    let exec = compile_x86_64_exec(
        &lf,
        &exec_spec(
            vec![f32_bytes(&a), f32_bytes(&b), vec![0u8; m * n * 4]],
            args,
            Some(2),
        ),
    )
    .unwrap();
    check_lowering(&m_mod, &exec.witness).unwrap();
    let out = run_live_elf_exec(tag, &exec.elf_bytes);
    assert_eq!(out.len(), m * n * 4);
    let max_err = out.chunks_exact(4).enumerate().fold(0.0f32, |mx, (i, ch)| {
        mx.max((f32::from_le_bytes(ch.try_into().unwrap()) - rc[i]).abs())
    });
    assert!(max_err <= 1e-4, "{tag} max_abs_err={max_err} > 1e-4");
    (lf, obj.code_bytes)
}

#[test]
fn w8_sgemm_const_param_tails_and_fresh_thread_stack_safety() {
    for d in [64usize, 128, 256, 512] {
        let f = build_const_sgemm_ir(d, d, d);
        let sw = make_const_sgemm_witness(&f, d, d, d);
        let _ = check_sgemm_and_parity(&format!("c_{d}"), &f, &sw, (d, d, d), vec![]);
    }
    let (fp, swp) = build_param_sgemm_ir(256);
    for (m, n, k) in [(7, 19, 13), (13, 35, 67), (65, 65, 65)] {
        let _ = check_sgemm_and_parity(
            &format!("p_{m}_{n}_{k}"),
            &fp,
            &swp,
            (m, n, k),
            vec![m as i64, n as i64, k as i64],
        );
        let fc = build_const_sgemm_ir(m, n, k);
        let swc = make_const_sgemm_witness(&fc, m, n, k);
        let _ = check_sgemm_and_parity(&format!("c_{m}_{n}_{k}"), &fc, &swc, (m, n, k), vec![]);
    }
    let h128 = std::thread::spawn(|| {
        let f = build_const_sgemm_ir(128, 128, 128);
        let sw = make_const_sgemm_witness(&f, 128, 128, 128);
        let _ = check_sgemm_and_parity("thr128", &f, &sw, (128, 128, 128), vec![]);
    });
    let h512 = std::thread::spawn(|| {
        let f = build_const_sgemm_ir(512, 512, 512);
        let sw = make_const_sgemm_witness(&f, 512, 512, 512);
        let (lf, code) = check_sgemm_and_parity("thr512", &f, &sw, (512, 512, 512), vec![]);
        assert_eq!(lf.reg_map.frame_bytes, 98_368);
        assert!(code.windows(4).any(|w| w == [0x48, 0x89, 0x2C, 0x24]));
    });
    h128.join().unwrap();
    h512.join().unwrap();
}
