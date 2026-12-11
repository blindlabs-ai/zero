#![forbid(unsafe_code)]

//! Wave-11 Lane D (`v0.4.21`) laws: fused `vpxor [mem]` encoding + `static_len`
//! fallback counterfactual, zero duplicate `vpxor` setup, `d=8` `tail8_blk`
//! zero-`vzeroupper` routing, Z3 equivalence, `simplify_extract` canonicalization
//! (including straddling `bvlshr` negative guard), and `+0` TCB diff.

#[path = "common/exec.rs"]
mod exec;
#[path = "common/objdump.rs"]
mod objdump;
#[path = "common/rng.rs"]
mod rng;
#[path = "common/workspace.rs"]
mod workspace;

use std::collections::HashSet;
use std::process::Command;
use std::time::Instant;

use exec::run_live_elf_exec;
use objdump::objdump_elf;
use rng::splitmix64;
use workspace::workspace_root;
use zero::asm::{
    ExecSpec, LoweredFunction, LoweredOp, UnaryKind, compile_x86_64_exec, compile_x86_64_object,
    select_function,
};
use zero::cli::audit_tcb;
use zero::ir::AluKind::Xor;
use zero::ir::BufAccess::ReadOnly;
use zero::ir::CmpKind::{Lt, Ult};
use zero::ir::ElemTy::{Bool, I64, MemToken, Ptr, U8, U64};
use zero::ir::{
    ArchProfile, BufDecl, ElemTy, EquivWitness, Function, MachineOperand, NodeId, Op, PhysReg,
    RegClass, RegionKind, ValueDomain,
};
use zero::tv::smt2::{bv_u64, bv_u128, bvand, bveq, bvlshr, concat, extract, smt_not};
use zero::tv::{SmtBuilder, TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 30_000;
const BASE_COMMIT: &str = "210aa61b634c9092a969783bf1df7cf66eb435cd";
const POPCNT_LUT_LO: u64 = 0x0302_0201_0201_0100;
const POPCNT_LUT_HI: u64 = 0x0403_0302_0302_0201;
const MUTATED_LUT_HI: u64 = 0x0303_0302_0302_0201;

fn build_xor_popcnt_ir(
    name: &str,
    elem_ty: ElemTy,
    signed_cmp: bool,
    init_acc: i64,
    static_len: Option<usize>,
) -> Function {
    let mut f = Function::new(name);
    let root = f.root_region;
    let mut add_buf = |bname: &str| -> u8 {
        let id = f.bufs.len() as u8;
        f.add_buf(BufDecl {
            id,
            name: bname.to_owned(),
            access: ReadOnly,
            elem_ty,
            lanes: 0,
            static_len,
            domain: ValueDomain::top(),
            pre_init: true,
            alias_group: u16::from(id),
        });
        let _ = f.add_param(bname, Ptr, ValueDomain::top());
        f.params.last_mut().expect("buf param").buf = Some(id);
        id
    };
    let ba = add_buf("a");
    let bb = add_buf("b");
    let lim_ty = if signed_cmp { I64 } else { U64 };
    let n_opt = signed_cmp.then(|| f.add_param("n", I64, ValueDomain::top()));
    let mem = f.add_param("mem", MemToken, ValueDomain::top());

    let la = f.push_node(root, U64, Op::SliceLen(ba));
    let lb = f.push_node(root, U64, Op::SliceLen(bb));
    let slice_min = f.push_node(root, U64, Op::Min(la, lb));
    let slice_lim = if signed_cmp {
        f.push_node(
            root,
            I64,
            Op::Cast {
                val: slice_min,
                to: I64,
                signed: false,
            },
        )
    } else {
        slice_min
    };
    let c0_iv = f.push_node(root, lim_ty, Op::ConstInt(0));
    let c0_acc = f.push_node(root, U64, Op::ConstInt(init_acc));
    let pred = if let Some(n) = n_opt {
        let c_n = f.push_node(root, Bool, Op::Cmp(Lt, c0_iv, n));
        let c_s = f.push_node(root, Bool, Op::Cmp(Lt, c0_iv, slice_lim));
        f.push_node(root, Bool, Op::BitAnd(c_n, c_s))
    } else {
        f.push_node(root, Bool, Op::Cmp(Ult, c0_iv, slice_lim))
    };

    let tys = [lim_ty, U64, MemToken];
    let br_skip = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let skip_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_skip, t, None))
        .collect();
    f.set_results(br_skip, skip_args);

    let br_run = f.new_region(
        root,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let run_args: Vec<NodeId> = tys
        .iter()
        .map(|&t| f.add_region_arg(br_run, t, None))
        .collect();

    let tb = f.new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let t_args: Vec<NodeId> = tys.iter().map(|&t| f.add_region_arg(tb, t, None)).collect();
    let (i, acc, tmem) = (t_args[0], t_args[1], t_args[2]);
    let va = f.push_node(
        tb,
        elem_ty,
        Op::Load {
            buf: ba,
            idx: i,
            mem: tmem,
        },
    );
    let vb = f.push_node(
        tb,
        elem_ty,
        Op::Load {
            buf: bb,
            idx: i,
            mem: tmem,
        },
    );
    let xr = f.push_node(tb, elem_ty, Op::BitXor(va, vb));
    let xr_u64 = if elem_ty == U64 {
        xr
    } else {
        f.push_node(
            tb,
            U64,
            Op::Cast {
                val: xr,
                to: U64,
                signed: false,
            },
        )
    };
    let pc = f.push_node(tb, U64, Op::Popcnt(xr_u64));
    let next_acc = f.push_node(tb, U64, Op::Add(acc, pc));
    let c1 = f.push_node(tb, lim_ty, Op::ConstInt(1));
    let next_i = f.push_node(tb, lim_ty, Op::Add(i, c1));
    let cond = if let Some(n) = n_opt {
        let c_n = f.push_node(tb, Bool, Op::Cmp(Lt, next_i, n));
        let c_s = f.push_node(tb, Bool, Op::Cmp(Lt, next_i, slice_lim));
        f.push_node(tb, Bool, Op::BitAnd(c_n, c_s))
    } else {
        f.push_node(tb, Bool, Op::Cmp(Ult, next_i, slice_lim))
    };
    f.set_results(tb, vec![cond, next_i, next_acc, tmem]);

    let th = f.push_node(
        br_run,
        MemToken,
        Op::Theta {
            body: tb,
            inputs: run_args,
            output_tys: tys.to_vec(),
        },
    );
    if let Some(r) = f.regions.get_mut(tb) {
        r.kind = RegionKind::ThetaBody { theta_node: th };
    }
    let tproj: Vec<NodeId> = (0..tys.len())
        .map(|idx| {
            f.push_node(
                br_run,
                tys[idx],
                Op::Project {
                    owner: th,
                    index: idx,
                },
            )
        })
        .collect();
    f.set_results(br_run, tproj);

    let g = f.push_node(
        root,
        tys[0],
        Op::Gamma {
            pred,
            inputs: vec![c0_iv, c0_acc, mem],
            branches: vec![br_skip, br_run],
            output_tys: tys.to_vec(),
        },
    );
    let g_acc = f.push_node(root, U64, Op::Project { owner: g, index: 1 });
    f.set_results(root, vec![g_acc]);
    f.return_tys = vec![U64];
    f.validate().expect("built xor_popcnt IR must validate");
    f
}

fn ref_xor_popcnt_u8(a: &[u8], b: &[u8]) -> u64 {
    a.iter()
        .zip(b.iter())
        .fold(0u64, |acc, (&x, &y)| acc + u64::from((x ^ y).count_ones()))
}

fn ref_xor_popcnt_u64(a: &[u8], b: &[u8]) -> u64 {
    a.chunks_exact(8)
        .zip(b.chunks_exact(8))
        .fold(0u64, |acc, (ca, cb)| {
            let va = u64::from_le_bytes(ca.try_into().unwrap());
            let vb = u64::from_le_bytes(cb.try_into().unwrap());
            acc + u64::from((va ^ vb).count_ones())
        })
}

fn count_lowered_vpxor_mem(low: &LoweredFunction) -> usize {
    low.blocks
        .iter()
        .flat_map(|b| &b.instrs)
        .filter(|ins| {
            matches!(
                ins.op,
                LoweredOp::Alu {
                    kind: Xor,
                    rhs: MachineOperand::Mem { .. },
                    ..
                }
            )
        })
        .count()
}

fn count_lowered_insns(low: &LoweredFunction) -> usize {
    low.blocks.iter().map(|b| b.instrs.len()).sum()
}

fn witness_exec_bytes(w: &EquivWitness) -> usize {
    w.blocks
        .iter()
        .flat_map(|b| &b.instrs)
        .map(|i| usize::from(i.byte_len))
        .sum()
}

fn witness_block_exec_bytes(w: &EquivWitness, block_id: usize) -> usize {
    w.blocks
        .iter()
        .find(|b| b.block_id == block_id)
        .map_or(0, |b| {
            b.instrs.iter().map(|i| usize::from(i.byte_len)).sum()
        })
}

fn count_objdump_vpxor_mem(dis: &str) -> usize {
    dis.lines()
        .filter_map(|line| line.rsplit_once('\t').map(|(_, insn)| insn.trim()))
        .filter(|insn| insn.starts_with("vpxor") && insn.contains('['))
        .count()
}

fn is_vex_ymm(s: &[u8]) -> bool {
    match *s.first().unwrap_or(&0) {
        0xC5 if s.len() >= 4 => (s[1] & 0x04) != 0,
        0xC4 if s.len() >= 5 => (s[2] & 0x04) != 0,
        _ => false,
    }
}

fn is_vzeroupper(s: &[u8]) -> bool {
    s == [0xC5, 0xF8, 0x77]
}

fn is_popcnt(s: &[u8]) -> bool {
    s.first() == Some(&0xF3) && s.windows(2).any(|w| w == [0x0F, 0xB8])
}

fn patch_lut_hi_1byte(code: &[u8], pick_last: bool) -> Vec<u8> {
    let needle = POPCNT_LUT_HI.to_le_bytes();
    let repl = MUTATED_LUT_HI.to_le_bytes();
    let mut out = code.to_vec();
    let pos = if pick_last {
        out.windows(8)
            .rposition(|w| w == needle)
            .expect("POPCNT_LUT_HI immediate in code")
    } else {
        out.windows(8)
            .position(|w| w == needle)
            .expect("POPCNT_LUT_HI immediate in code")
    };
    out[pos + 7] = repl[7];
    assert_ne!(out[pos + 7], needle[7]);
    out
}

fn patch_tail_add_to_sub_1byte(code: &[u8], witness: &zero::ir::EquivWitness) -> Vec<u8> {
    let mut out = code.to_vec();
    for blk in witness.blocks.iter().rev() {
        let mut off = blk.byte_offset;
        let mut saw_popcnt = false;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &out[off..off + len];
            if saw_popcnt && len >= 2 && (s[0] & 0xF0) == 0x40 && matches!(s[1], 0x01 | 0x03) {
                out[off + 1] = if s[1] == 0x01 { 0x29 } else { 0x2B };
                return out;
            }
            if is_popcnt(s) {
                saw_popcnt = true;
            }
            off += len;
        }
    }
    panic!("tail scalar add after popcnt not found in witness blocks");
}

#[test]
fn law1_fused_vpxor_mem_encoding_and_static_len_fallback_counterfactual() {
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let bytes_a: Vec<u8> = (0..256)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();
    let bytes_b: Vec<u8> = (0..256)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();

    let u8_cases = [
        ("w11d_u8_dyn", None, 6usize, 137usize),
        ("w11d_u8_s128", Some(128), 6usize, 128usize),
        ("w11d_u8_s40", Some(40), 3usize, 40usize),
        ("w11d_u8_s16", Some(16), 1usize, 16usize),
        ("w11d_u8_s8", Some(8), 0usize, 8usize),
    ];
    let mut u8_objs = Vec::new();
    for (name, slen, exp_mem, live_len) in u8_cases {
        let f = build_xor_popcnt_ir(name, U8, false, 0, slen);
        let low = select_function(&f, None, None, PROF).expect("select u8");
        assert_eq!(
            count_lowered_vpxor_mem(&low),
            exp_mem,
            "{name}: lowered vpxor [mem] count mismatch"
        );
        let obj = compile_x86_64_object(&low).expect("compile obj u8");
        let dis = objdump_elf(name, &obj.elf_bytes, true);
        assert!(!dis.contains("(bad)"), "{name}: objdump contains (bad)");
        assert_eq!(
            count_objdump_vpxor_mem(&dis),
            exp_mem,
            "{name}: objdump vpxor [mem] count mismatch:\n{dis}"
        );

        let spec = ExecSpec {
            buf_inputs: vec![bytes_a[..live_len].to_vec(), bytes_b[..live_len].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low, &spec).expect("exec u8");
        let out = run_live_elf_exec(name, &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp = ref_xor_popcnt_u8(&bytes_a[..live_len], &bytes_b[..live_len]);
        assert_eq!(got, exp, "{name}: live ELF parity mismatch");

        let exec_bytes = witness_exec_bytes(&obj.witness);
        u8_objs.push((name, obj, count_lowered_insns(&low), exec_bytes));
    }

    let (_, ref obj_u8_fused, insns_u8_fused, exec_bytes_u8_fused) = u8_objs[0];
    let (_, ref obj_u8_fallback, insns_u8_fallback, exec_bytes_u8_fallback) = u8_objs[4];
    assert_ne!(
        obj_u8_fused.code_bytes, obj_u8_fallback.code_bytes,
        "u8 fused vs static_len=8 fallback must emit distinct machine code"
    );
    assert!(
        exec_bytes_u8_fused < exec_bytes_u8_fallback,
        "u8 fused exec bytes ({exec_bytes_u8_fused}) must be strictly smaller than fallback ({exec_bytes_u8_fallback})"
    );
    assert!(
        obj_u8_fused.code_bytes.len() <= obj_u8_fallback.code_bytes.len(),
        "u8 fused padded code ({}) must not exceed fallback ({})",
        obj_u8_fused.code_bytes.len(),
        obj_u8_fallback.code_bytes.len()
    );
    assert!(
        insns_u8_fused < insns_u8_fallback,
        "u8 fused insn count ({insns_u8_fused}) must be strictly less than fallback ({insns_u8_fallback})"
    );

    let u64_cases = [
        ("w11d_u64_dyn", None, 4usize, 20usize),
        ("w11d_u64_s16", Some(16), 4usize, 16usize),
        ("w11d_u64_s2", Some(2), 0usize, 2usize),
    ];
    let mut u64_objs = Vec::new();
    for (name, slen, exp_mem, live_u64s) in u64_cases {
        let f = build_xor_popcnt_ir(name, U64, false, 0, slen);
        let low = select_function(&f, None, None, PROF).expect("select u64");
        assert_eq!(
            count_lowered_vpxor_mem(&low),
            exp_mem,
            "{name}: lowered vpxor [mem] count mismatch"
        );
        let obj = compile_x86_64_object(&low).expect("compile obj u64");
        let dis = objdump_elf(name, &obj.elf_bytes, true);
        assert!(!dis.contains("(bad)"), "{name}: objdump contains (bad)");
        assert_eq!(
            count_objdump_vpxor_mem(&dis),
            exp_mem,
            "{name}: objdump vpxor [mem] count mismatch:\n{dis}"
        );

        let nbytes = live_u64s * 8;
        let spec = ExecSpec {
            buf_inputs: vec![bytes_a[..nbytes].to_vec(), bytes_b[..nbytes].to_vec()],
            ..ExecSpec::default()
        };
        let ex = compile_x86_64_exec(&low, &spec).expect("exec u64");
        let out = run_live_elf_exec(name, &ex.elf_bytes);
        let got = u64::from_le_bytes(out[..8].try_into().unwrap());
        let exp = ref_xor_popcnt_u64(&bytes_a[..nbytes], &bytes_b[..nbytes]);
        assert_eq!(got, exp, "{name}: live ELF parity mismatch");

        let exec_bytes = witness_exec_bytes(&obj.witness);
        u64_objs.push((name, obj, count_lowered_insns(&low), exec_bytes));
    }

    let (_, ref obj_u64_fused, insns_u64_fused, exec_bytes_u64_fused) = u64_objs[0];
    let (_, ref obj_u64_fallback, insns_u64_fallback, exec_bytes_u64_fallback) = u64_objs[2];
    let vec_main_u64_fused = witness_block_exec_bytes(&obj_u64_fused.witness, 2);
    let vec_main_u64_fallback = witness_block_exec_bytes(&obj_u64_fallback.witness, 2);
    assert_ne!(
        obj_u64_fused.code_bytes, obj_u64_fallback.code_bytes,
        "u64 fused vs static_len=2 fallback must emit distinct machine code"
    );
    assert!(
        vec_main_u64_fused < vec_main_u64_fallback,
        "u64 fused hot-loop exec bytes ({vec_main_u64_fused}) must be strictly smaller than fallback ({vec_main_u64_fallback})"
    );
    assert!(
        exec_bytes_u64_fused <= exec_bytes_u64_fallback,
        "u64 fused total exec bytes ({exec_bytes_u64_fused}) must not exceed fallback ({exec_bytes_u64_fallback})"
    );
    assert!(
        obj_u64_fused.code_bytes.len() <= obj_u64_fallback.code_bytes.len(),
        "u64 fused padded code ({}) must not exceed fallback ({})",
        obj_u64_fused.code_bytes.len(),
        obj_u64_fallback.code_bytes.len()
    );
    assert!(
        insns_u64_fused < insns_u64_fallback,
        "u64 fused insn count ({insns_u64_fused}) must be strictly less than fallback ({insns_u64_fallback})"
    );
}

#[test]
fn law2_zero_duplicate_vpxor_setup_and_objdump_clean() {
    for (name, ty, signed) in [
        ("setup_u8", U8, false),
        ("setup_u8_n", U8, true),
        ("setup_u64", U64, false),
        ("setup_u64_n", U64, true),
    ] {
        let f = build_xor_popcnt_ir(name, ty, signed, 0, None);
        let low = select_function(&f, None, None, PROF).expect("select");
        let obj = compile_x86_64_object(&low).expect("compile obj");
        let dis = objdump_elf(name, &obj.elf_bytes, true);
        assert!(!dis.contains("(bad)"), "{name}: objdump contains (bad)");

        // No block may zero the same vector register twice (nor duplicate vpxor ymm1/xmm1).
        for blk in &low.blocks {
            let mut zeroed_regs: HashSet<PhysReg> = HashSet::new();
            for ins in &blk.instrs {
                let zero_dst = match ins.op {
                    LoweredOp::Broadcast {
                        dst,
                        src: MachineOperand::Imm(0),
                        ..
                    } if dst.class == RegClass::Vec => Some(dst),
                    LoweredOp::Alu {
                        kind: Xor,
                        dst,
                        lhs,
                        rhs: MachineOperand::Reg(r),
                        ..
                    } if dst.class == RegClass::Vec && lhs == r && dst == lhs => Some(dst),
                    _ => None,
                };
                if let Some(reg) = zero_dst {
                    assert!(
                        zeroed_regs.insert(reg),
                        "{name}: block {} zeroed vector reg {reg:?} more than once",
                        blk.id
                    );
                }
            }
        }

        // Disassembly check: zero duplicate self-vpxor (e.g. `vpxor ymm1,ymm1,ymm1`)
        // in any basic block, and zero consecutive identical vpxor lines anywhere.
        let mut prev_vpxor: Option<&str> = None;
        let mut vpxor_zero_in_blk: HashSet<String> = HashSet::new();
        for line in dis.lines() {
            let Some((_, insn)) = line.rsplit_once('\t') else {
                continue;
            };
            let insn = insn.trim();
            let is_ctrl = insn.starts_with('j') || insn.starts_with("ret");
            if is_ctrl {
                vpxor_zero_in_blk.clear();
            }
            if let Some(rest) = insn.strip_prefix("vpxor") {
                assert_ne!(
                    prev_vpxor,
                    Some(insn),
                    "{name}: consecutive duplicate vpxor `{insn}` in objdump:\n{dis}"
                );
                prev_vpxor = Some(insn);
                let ops: Vec<&str> = rest.trim().split(',').map(str::trim).collect();
                if ops.len() == 3 && ops[0] == ops[1] && ops[1] == ops[2] {
                    assert!(
                        vpxor_zero_in_blk.insert(ops[0].to_owned()),
                        "{name}: duplicate zeroing vpxor for {} in same block:\n{dis}",
                        ops[0]
                    );
                }
            } else {
                prev_vpxor = None;
            }
        }
    }
}

#[test]
fn law3_d8_hits_tail8_blk_cleanly_with_zero_vzeroupper() {
    let f_u8 = build_xor_popcnt_ir("d8_tail8_u8", U8, false, 0, None);
    let low_u8 = select_function(&f_u8, None, None, PROF).expect("select u8");
    let obj_u8 = compile_x86_64_object(&low_u8).expect("obj u8");
    let dis = objdump_elf("d8_tail8_u8", &obj_u8.elf_bytes, true);
    assert!(!dis.contains("(bad)"));

    // Identify the two scalar popcnt loop blocks in `low_u8`:
    // `tail8_blk` loads U64 (8B) and `tail1_blk` loads U8 (1B).
    let popcnt_blks: Vec<usize> = low_u8
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(idx, b)| {
            b.instrs
                .iter()
                .any(|i| {
                    matches!(
                        i.op,
                        LoweredOp::Unary {
                            op: UnaryKind::Popcnt,
                            ..
                        }
                    )
                })
                .then_some(idx)
        })
        .collect();
    assert_eq!(
        popcnt_blks.len(),
        2,
        "u8 kernel must have exactly 2 scalar popcnt blocks (tail8_blk + tail1_blk)"
    );
    let tail8_blk_idx = popcnt_blks[0];
    let tail1_blk_idx = popcnt_blks[1];
    assert!(
        low_u8.blocks[tail8_blk_idx].instrs.iter().any(|i| matches!(
            i.op,
            LoweredOp::Load {
                elem_ty: U64,
                vec_lanes: 1,
                ..
            }
        )),
        "tail8_blk must load 8-byte U64"
    );
    assert!(
        low_u8.blocks[tail1_blk_idx].instrs.iter().any(|i| matches!(
            i.op,
            LoweredOp::Load {
                elem_ty: U8,
                vec_lanes: 1,
                ..
            }
        )),
        "tail1_blk must load 1-byte U8"
    );

    // `vzeroupper` must appear ONLY in `hred_blk`, strictly before `xmm16`/`tail8_blk`.
    let start = obj_u8.witness.layout.code_offset;
    let code = &obj_u8.witness.bytes[start..start + obj_u8.witness.layout.code_len];
    let mut vz_blocks = Vec::new();
    for (bidx, blk) in obj_u8.witness.blocks.iter().enumerate() {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            if is_vzeroupper(s) {
                vz_blocks.push(bidx);
            }
            off += len;
        }
    }
    assert_eq!(
        vz_blocks.len(),
        1,
        "expected single vzeroupper in hred_blk, got {vz_blocks:?}"
    );
    let hred_blk_idx = vz_blocks[0];
    assert!(
        hred_blk_idx < tail8_blk_idx,
        "hred_blk ({hred_blk_idx}) must precede tail8_blk ({tail8_blk_idx})"
    );
    for (bidx, blk) in obj_u8
        .witness
        .blocks
        .iter()
        .enumerate()
        .skip(hred_blk_idx + 1)
    {
        let mut off = blk.byte_offset;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &code[off..off + len];
            assert!(
                !is_vzeroupper(s) && !is_vex_ymm(s),
                "short-path / tail8 block {bidx} must emit 0 vzeroupper and 0 YMM"
            );
            off += len;
        }
    }

    // Live execution parity at d=8 + counterfactual 1-bit flip + runtime tail8_blk witness!
    let mut seed = 0xD8D8_1234_5678_9ABCu64;
    let mut a8: Vec<u8> = (0..8)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();
    let b8: Vec<u8> = (0..8)
        .map(|_| (splitmix64(&mut seed) & 0xff) as u8)
        .collect();
    let exp8 = ref_xor_popcnt_u8(&a8, &b8);
    assert!(exp8 > 0, "SplitMix64 d=8 sample must have non-zero popcnt");

    let spec8 = ExecSpec {
        buf_inputs: vec![a8.clone(), b8.clone()],
        ..ExecSpec::default()
    };
    let ex8 = compile_x86_64_exec(&low_u8, &spec8).expect("exec d=8");
    let got8 = u64::from_le_bytes(
        run_live_elf_exec("d8_live", &ex8.elf_bytes)[..8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(got8, exp8, "d=8 live parity mismatch");

    let spec7 = ExecSpec {
        buf_inputs: vec![a8[..7].to_vec(), b8[..7].to_vec()],
        ..ExecSpec::default()
    };
    let ex7 = compile_x86_64_exec(&low_u8, &spec7).expect("exec d=7");
    let got7 = u64::from_le_bytes(
        run_live_elf_exec("d7_live", &ex7.elf_bytes)[..8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(got7, ref_xor_popcnt_u8(&a8[..7], &b8[..7]));

    // Locate `tail8_blk`'s `add acc, popcnt` in `ex8.elf_bytes` and flip `add` -> `sub`:
    // `d=8` MUST change (proving `tail8_blk` actually executed), whereas `d=7` MUST NOT change!
    let patch_tail8_in_exec = |ex: &zero::asm::CompiledX86| -> Vec<u8> {
        let mut elf = ex.elf_bytes.clone();
        let k_off = elf
            .windows(ex.code_bytes.len())
            .position(|w| w == ex.code_bytes.as_slice())
            .expect("kernel code_bytes embedded verbatim in exec ELF");
        let wstart = ex.witness.layout.code_offset;
        let blk = &ex.witness.blocks[tail8_blk_idx];
        let mut off = blk.byte_offset;
        let mut saw_popcnt = false;
        for ins in &blk.instrs {
            let len = usize::from(ins.byte_len);
            let s = &ex.witness.bytes[wstart + off..wstart + off + len];
            if saw_popcnt && len >= 2 && (s[0] & 0xF0) == 0x40 && matches!(s[1], 0x01 | 0x03) {
                elf[k_off + off + 1] = if s[1] == 0x01 { 0x29 } else { 0x2B };
                return elf;
            }
            if is_popcnt(s) {
                saw_popcnt = true;
            }
            off += len;
        }
        panic!("tail8_blk add after popcnt not found");
    };

    let mut_elf8 = patch_tail8_in_exec(&ex8);
    let mut_got8 = u64::from_le_bytes(
        run_live_elf_exec("d8_tail8_mut", &mut_elf8)[..8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        mut_got8,
        0u64.wrapping_sub(exp8),
        "mutating tail8_blk add->sub must negate d=8 result (proves d=8 hit tail8_blk)"
    );
    assert_ne!(mut_got8, got8);

    let mut_elf7 = patch_tail8_in_exec(&ex7);
    let mut_got7 = u64::from_le_bytes(
        run_live_elf_exec("d7_tail8_mut", &mut_elf7)[..8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(
        mut_got7, got7,
        "mutating tail8_blk must NOT affect d=7 (routes through tail1_blk)"
    );

    a8[7] ^= 0x80;
    let spec8_flip = ExecSpec {
        buf_inputs: vec![a8, b8],
        ..ExecSpec::default()
    };
    let ex8_flip = compile_x86_64_exec(&low_u8, &spec8_flip).expect("exec d=8 flip");
    let got8_flip = u64::from_le_bytes(
        run_live_elf_exec("d8_flip", &ex8_flip.elf_bytes)[..8]
            .try_into()
            .unwrap(),
    );
    assert_ne!(
        got8_flip, got8,
        "1-bit flip in byte 7 must change d=8 popcnt"
    );
}

#[test]
fn law4_z3_tv_proven_equivalent_and_mutant_kill() {
    for (name, ty, slen, pick_last_lut) in [
        ("w11d_u8_tv", U8, None, true),
        ("w11d_u8_s16_tv", U8, Some(16), true),
        ("w11d_u64_tv", U64, None, false),
        ("w11d_u64_s16_tv", U64, Some(16), false),
    ] {
        let f = build_xor_popcnt_ir(name, ty, false, 0, slen);
        let low = select_function(&f, None, None, PROF).expect("select");
        let obj = compile_x86_64_object(&low).expect("obj");
        let t0 = Instant::now();
        let rep =
            verify_emitted_kernel_bytes(&f, &obj.witness, &obj.code_bytes, None, Z3_TIMEOUT_MS)
                .expect("tv");
        let ms = t0.elapsed().as_millis();
        eprintln!(
            "W11D_Z3_TV {name}: {:?} in {ms}ms (code_bytes={})",
            rep.verdict,
            obj.code_bytes.len()
        );
        assert_eq!(
            rep.verdict,
            TvVerdict::ProvenEquivalent,
            "{name} Z3 TV failed: {rep:?}"
        );
        assert!(
            ms < Z3_TIMEOUT_MS as u128,
            "{name} exceeded Z3 budget: {ms}ms"
        );

        let mut_code = if slen.is_none() {
            patch_tail_add_to_sub_1byte(&obj.code_bytes, &obj.witness)
        } else {
            patch_lut_hi_1byte(&obj.code_bytes, pick_last_lut)
        };
        let t_mut = Instant::now();
        let rep_mut = verify_emitted_kernel_bytes(&f, &obj.witness, &mut_code, None, Z3_TIMEOUT_MS)
            .expect("mut tv");
        eprintln!(
            "W11D_Z3_MUTANT {name}: {:?} in {}ms",
            rep_mut.verdict,
            t_mut.elapsed().as_millis()
        );
        assert!(
            matches!(rep_mut.verdict, TvVerdict::Counterexample(_)),
            "{name} 1-byte mutant must return Counterexample, got {:?}",
            rep_mut.verdict
        );
    }
}

fn check_z3_bv_equiv(b: &mut SmtBuilder, lhs: &str, rhs: &str, label: &str) {
    b.assert(&smt_not(&bveq(lhs, rhs)));
    assert_eq!(
        b.check_sat().expect(label),
        TvVerdict::ProvenEquivalent,
        "{label}: Z3 must prove equivalence"
    );
}

fn check_z3_bv_counterexample(b: &mut SmtBuilder, lhs: &str, rhs: &str, label: &str) {
    b.assert(&smt_not(&bveq(lhs, rhs)));
    assert!(
        matches!(b.check_sat().expect(label), TvVerdict::Counterexample(_)),
        "{label}: counterfactual mismatch must return Counterexample"
    );
}

#[test]
fn law5_simplify_extract_wide_lit_bvand_ones_and_bvlshr_laws() {
    // 1. `extract_wide_bv_lit`: 256-bit #x and #b literals, including >128-bit slice
    // and cross-128-bit-boundary slice, plus safe >128-bit output non-fold guard.
    let b = SmtBuilder::new();
    let wide_hex = format!(
        "#x{POPCNT_LUT_HI:016x}{POPCNT_LUT_LO:016x}{POPCNT_LUT_HI:016x}{POPCNT_LUT_LO:016x}"
    );
    assert_eq!(b.normalize_term(&extract(7, 0, &wide_hex), Some(8)), "#x00");
    assert_eq!(
        b.normalize_term(&extract(135, 128, &wide_hex), Some(8)),
        "#x00"
    );
    assert_eq!(
        b.normalize_term(&extract(255, 248, &wide_hex), Some(8)),
        "#x04"
    );
    assert_eq!(
        b.normalize_term(&extract(135, 72, &wide_hex), Some(64)),
        "#x0004030302030202"
    );

    let mut bits_256 = String::from("#b");
    for idx in (0..256).rev() {
        let ch = if matches!(idx, 0 | 5 | 130 | 255) {
            '1'
        } else {
            '0'
        };
        bits_256.push(ch);
    }
    assert_eq!(b.normalize_term(&extract(7, 0, &bits_256), Some(8)), "#x21");
    assert_eq!(
        b.normalize_term(&extract(135, 128, &bits_256), Some(8)),
        "#x04"
    );
    assert_eq!(
        b.normalize_term(&extract(255, 248, &bits_256), Some(8)),
        "#x80"
    );
    // Out-width > 128 must NOT fold into a 128-bit integer literal.
    let over_128 = b.normalize_term(&extract(128, 0, &wide_hex), Some(129));
    assert!(
        over_128.contains("extract 128 0"),
        "out_w=129 must stay un-folded, got {over_128}"
    );

    // 2. `bvand` all-ones extract passthrough + non-ones counterfactual.
    let mut b_and = SmtBuilder::new();
    let x32 = b_and.declare_bv("x", 32);
    let y256 = b_and.declare_bv("y", 256);
    let lo_ones = b_and.normalize_term(&extract(7, 0, &bvand(&x32, "#xffff00ff")), Some(8));
    assert_eq!(lo_ones, format!("((_ extract 7 0) {x32})"));
    let hi_ones = b_and.normalize_term(&extract(31, 24, &bvand("#xff00ff00", &x32)), Some(8));
    assert_eq!(hi_ones, format!("((_ extract 31 24) {x32})"));

    let mask_0f_256 = format!("#x{}", "0f".repeat(32));
    let nib_ones = b_and.normalize_term(&extract(3, 0, &bvand(&y256, &mask_0f_256)), Some(4));
    assert_eq!(nib_ones, format!("((_ extract 3 0) {y256})"));

    // Counterfactual: mask [7:0] = #xfe is NOT all-ones -> must NOT drop bvand.
    let not_ones = b_and.normalize_term(&extract(7, 0, &bvand(&x32, "#xffff00fe")), Some(8));
    assert!(
        not_ones.contains("bvand"),
        "non-all-ones bvand must NOT passthrough, got {not_ones}"
    );
    let mut b_eq = b_and.clone();
    check_z3_bv_equiv(
        &mut b_eq,
        &extract(7, 0, &bvand(&x32, "#xffff00ff")),
        &lo_ones,
        "bvand all-ones passthrough",
    );
    let mut b_cf = b_and;
    check_z3_bv_counterexample(
        &mut b_cf,
        &extract(7, 0, &bvand(&x32, "#xffff00fe")),
        &extract(7, 0, &x32),
        "bvand non-ones counterfactual",
    );

    // 3. `bvlshr` constant-shift fold + negative straddling boundary cases (`lo + k < w <= hi + k`).
    let mut b_shr = SmtBuilder::new();
    let x16 = b_shr.declare_bv("x16", 16);

    // Case A: strictly in-bounds (`lo=0, hi=7, k=4, hi+k=11 < 16`).
    let orig_in = extract(7, 0, &bvlshr(&x16, &bv_u64(4, 16)));
    let norm_in = b_shr.normalize_term(&orig_in, Some(8));
    assert_eq!(norm_in, format!("((_ extract 11 4) {x16})"));
    check_z3_bv_equiv(&mut b_shr.clone(), &orig_in, &norm_in, "bvlshr in-bounds");

    // Case B: completely shifted out (`lo=8, hi=15, k=8, lo+k=16 >= 16`).
    let orig_zero = extract(15, 8, &bvlshr(&x16, &bv_u64(8, 16)));
    let norm_zero = b_shr.normalize_term(&orig_zero, Some(8));
    assert_eq!(norm_zero, "#x00");
    check_z3_bv_equiv(
        &mut b_shr.clone(),
        &orig_zero,
        &norm_zero,
        "bvlshr zero-out",
    );

    // Case C (NEGATIVE straddling boundary): `lo=0, hi=7, k=12, w=16` (`lo+k=12 < 16 <= 19=hi+k`).
    // Must NOT fold to `#x00` and must NOT mis-fold to an extract!
    let orig_straddle = extract(7, 0, &bvlshr(&x16, &bv_u64(12, 16)));
    let norm_straddle = b_shr.normalize_term(&orig_straddle, Some(8));
    assert!(
        norm_straddle.contains("bvlshr"),
        "straddling bvlshr (lo+k < w <= hi+k) must NOT mis-fold, got {norm_straddle}"
    );
    assert_ne!(norm_straddle, "#x00");
    let truth_straddle = concat("#x0", &extract(15, 12, &x16));
    check_z3_bv_equiv(
        &mut b_shr.clone(),
        &orig_straddle,
        &truth_straddle,
        "bvlshr straddle k=12 truth",
    );
    check_z3_bv_counterexample(
        &mut b_shr.clone(),
        &orig_straddle,
        "#x00",
        "bvlshr straddle k=12 != 0",
    );

    // Case D (NEGATIVE exact boundary `hi + k == w`): `lo=0, hi=7, k=9, w=16` (`9 < 16 == 16`).
    let orig_edge = extract(7, 0, &bvlshr(&x16, &bv_u64(9, 16)));
    let norm_edge = b_shr.normalize_term(&orig_edge, Some(8));
    assert!(
        norm_edge.contains("bvlshr"),
        "exact boundary bvlshr (hi+k == w) must NOT mis-fold, got {norm_edge}"
    );
    let truth_edge = concat("#b0", &extract(15, 9, &x16));
    check_z3_bv_equiv(
        &mut b_shr.clone(),
        &orig_edge,
        &truth_edge,
        "bvlshr exact boundary k=9 truth",
    );

    // Direct Z3 check of the combined `nibble_lut` pattern normalized through SmtBuilder.
    let mut b_nl = SmtBuilder::new();
    let lane16 = b_nl.declare_bv("lane16", 16);
    let shifted_byte = extract(7, 0, &bvlshr(&lane16, &bv_u64(4, 16)));
    let masked_lo = extract(3, 0, &bvand(&shifted_byte, "#x0f"));
    let norm_nl = b_nl.normalize_term(&masked_lo, Some(4));
    assert_eq!(norm_nl, format!("((_ extract 7 4) {lane16})"));
    check_z3_bv_equiv(&mut b_nl, &masked_lo, &norm_nl, "nibble_lut cascade");

    // Suppress unused helper warning cleanly by exercising wide 128-bit literal check.
    assert_eq!(bv_u128(0, 8), "#x00");
}

#[test]
fn law6_zero_tcb_diff_and_firewall() {
    let root = workspace_root();
    let rep = audit_tcb(root).expect("audit_tcb");
    assert!(rep.pass, "live audit_tcb must pass: {rep:?}");
    assert!(
        rep.tcb_forbidden_imports.is_empty(),
        "forbidden TCB imports: {:?}",
        rep.tcb_forbidden_imports
    );
    assert!(
        rep.tcb_loc <= 9_600,
        "TCB LoC {} exceeds soft cap 9,600",
        rep.tcb_loc
    );

    let status_out = Command::new("git")
        .current_dir(root)
        .args(["status", "--porcelain", "--", "src/tcb"])
        .output()
        .expect("git status src/tcb");
    assert!(status_out.status.success(), "git status src/tcb failed");
    let status_txt = String::from_utf8_lossy(&status_out.stdout);
    for line in status_txt.lines().filter(|l| !l.trim().is_empty()) {
        assert_eq!(
            line.trim(),
            "M src/tcb/check_lowering/vex_mem.rs",
            "unexpected src/tcb change outside Lane C allowlist: {status_txt}"
        );
    }

    let head_out = Command::new("git")
        .current_dir(root)
        .args(["rev-parse", "HEAD"])
        .output()
        .expect("git rev-parse HEAD");
    if head_out.status.success() && String::from_utf8_lossy(&head_out.stdout).trim() == BASE_COMMIT
    {
        let diff_out = Command::new("git")
            .current_dir(root)
            .args(["diff", "--name-only", BASE_COMMIT, "--", "src/tcb"])
            .output()
            .expect("git diff src/tcb");
        assert!(diff_out.status.success(), "git diff src/tcb failed");
        let diff_txt = String::from_utf8_lossy(&diff_out.stdout);
        for line in diff_txt.lines().filter(|l| !l.trim().is_empty()) {
            assert_eq!(
                line.trim(),
                "src/tcb/check_lowering/vex_mem.rs",
                "git diff {BASE_COMMIT} -- src/tcb outside Lane C allowlist: {diff_txt}"
            );
        }
    }
}
