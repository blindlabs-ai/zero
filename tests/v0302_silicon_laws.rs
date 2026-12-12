#![forbid(unsafe_code)]

#[path = "common/buf.rs"]
mod buf;
#[path = "common/exec.rs"]
mod exec;
#[path = "common/le_bytes.rs"]
mod le_bytes;
#[path = "common/monoid_sw.rs"]
mod monoid_sw;
#[path = "common/objdump.rs"]
mod objdump;
#[path = "common/read_u64.rs"]
mod read_u64_mod;
#[path = "common/rng.rs"]
mod rng;

use buf::{dyn_buf as common_dyn_buf, static_buf as common_static_buf};
use exec::run_live_elf_exec;
use le_bytes::u32_bytes;
use monoid_sw::{build_monoid_sw, verify_and_disasm, wrap_outer_len_guard};
use objdump::objdump_elf as common_objdump_elf;
use read_u64_mod::read_u64;
use rng::splitmix64;
use zero::asm::{
    ExecSpec, classify_monoid_avx2_summary, compile_function_x86_64, compile_x86_64_exec,
    select_function,
};
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, RewriteTrace,
    RvsdgModule, ValueDomain,
};
use zero::tcb::verify_all;

fn dyn_buf(id: u8, name: &str, access: BufAccess, elem_ty: ElemTy) -> BufDecl {
    common_dyn_buf(id, name, access, elem_ty, ValueDomain::top())
}

fn static_buf(id: u8, name: &str, access: BufAccess, elem_ty: ElemTy, lanes: u16) -> BufDecl {
    common_static_buf(
        id,
        name,
        access,
        elem_ty,
        usize::from(lanes),
        ValueDomain::top(),
    )
}

fn objdump_elf(tag: &str, elf_bytes: &[u8]) -> String {
    common_objdump_elf(tag, elf_bytes, true)
}

fn run_elf_exec(f: &Function, spec: &ExecSpec, tag: &str) -> Vec<u8> {
    let sw = build_monoid_sw(f);
    let lf = select_function(f, Some(&sw), None, ArchProfile::X86_64Avx2)
        .unwrap_or_else(|e| panic!("select_function {tag}: {e:?}"));
    let compiled = compile_x86_64_exec(&lf, spec).unwrap_or_else(|e| panic!("exec {tag}: {e:?}"));
    run_live_elf_exec(tag, &compiled.elf_bytes)
}

fn bytes_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn build_zrans_rans_step_ir() -> Function {
    let mut f = Function::new("zrans_rans_step");
    let b_si = f.add_buf(static_buf(
        0,
        "states_in",
        BufAccess::ReadOnly,
        ElemTy::U32,
        8,
    ));
    let b_lu = f.add_buf(static_buf(
        1,
        "lut_entries",
        BufAccess::ReadOnly,
        ElemTy::U32,
        8,
    ));
    let b_rw = f.add_buf(static_buf(
        2,
        "refill_words",
        BufAccess::ReadOnly,
        ElemTy::U32,
        8,
    ));
    let b_so = f.add_buf(static_buf(
        3,
        "states_out",
        BufAccess::MutNoAlias,
        ElemTy::U32,
        8,
    ));
    let b_sy = f.add_buf(static_buf(
        4,
        "syms_out",
        BufAccess::MutNoAlias,
        ElemTy::U32,
        8,
    ));
    let r = f.root_region;
    let mut mem = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::U32, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U32, Op::ConstInt(1));
    let c8 = f.push_node(r, ElemTy::U32, Op::ConstInt(8));
    let c12 = f.push_node(r, ElemTy::U32, Op::ConstInt(12));
    let c16 = f.push_node(r, ElemTy::U32, Op::ConstInt(16));
    let c20 = f.push_node(r, ElemTy::U32, Op::ConstInt(20));
    let c255 = f.push_node(r, ElemTy::U32, Op::ConstInt(255));
    let c4095 = f.push_node(r, ElemTy::U32, Op::ConstInt(4095));
    let c32768 = f.push_node(r, ElemTy::U32, Op::ConstInt(32_768));
    let c65535 = f.push_node(r, ElemTy::U32, Op::ConstInt(65_535));
    for k in 0..8i64 {
        let idx = f.push_node(r, ElemTy::U64, Op::ConstInt(k));
        let st = f.push_node(
            r,
            ElemTy::U32,
            Op::Load {
                mem,
                buf: b_si,
                idx,
            },
        );
        let e = f.push_node(
            r,
            ElemTy::U32,
            Op::Load {
                mem,
                buf: b_lu,
                idx,
            },
        );
        let rw = f.push_node(
            r,
            ElemTy::U32,
            Op::Load {
                mem,
                buf: b_rw,
                idx,
            },
        );
        let e_sh20 = f.push_node(r, ElemTy::U32, Op::Ushr(e, c20));
        let freq = f.push_node(r, ElemTy::U32, Op::Add(e_sh20, c1));
        let e_sh8 = f.push_node(r, ElemTy::U32, Op::Ushr(e, c8));
        let bias = f.push_node(r, ElemTy::U32, Op::BitAnd(e_sh8, c4095));
        let st_sh12 = f.push_node(r, ElemTy::U32, Op::Ushr(st, c12));
        let prod = f.push_node(r, ElemTy::U32, Op::Mul(freq, st_sh12));
        let next = f.push_node(r, ElemTy::U32, Op::Add(prod, bias));
        let cond = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ult, next, c32768));
        let need = f.push_node(
            r,
            ElemTy::U32,
            Op::Select {
                cond,
                t_val: c1,
                f_val: c0,
            },
        );
        let n_sh16 = f.push_node(r, ElemTy::U32, Op::Shl(next, c16));
        let rw_lo = f.push_node(r, ElemTy::U32, Op::BitAnd(rw, c65535));
        let refilled = f.push_node(r, ElemTy::U32, Op::BitOr(n_sh16, rw_lo));
        let mask = f.push_node(r, ElemTy::U32, Op::Sub(c0, need));
        let diff = f.push_node(r, ElemTy::U32, Op::BitXor(refilled, next));
        let masked = f.push_node(r, ElemTy::U32, Op::BitAnd(diff, mask));
        let sout = f.push_node(r, ElemTy::U32, Op::BitXor(next, masked));
        let need_sh8 = f.push_node(r, ElemTy::U32, Op::Shl(need, c8));
        let e_lo = f.push_node(r, ElemTy::U32, Op::BitAnd(e, c255));
        let sym = f.push_node(r, ElemTy::U32, Op::BitOr(need_sh8, e_lo));
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: b_so,
                idx,
                val: sout,
            },
        );
        mem = f.push_node(
            r,
            ElemTy::MemToken,
            Op::Store {
                mem,
                buf: b_sy,
                idx,
                val: sym,
            },
        );
    }
    f.set_results(r, vec![]);
    f
}

fn ref_rans_step(si: &[u32; 8], lu: &[u32; 8], rw: &[u32; 8]) -> ([u32; 8], [u32; 8]) {
    let (mut so, mut sy) = ([0u32; 8], [0u32; 8]);
    for k in 0..8 {
        let e = lu[k];
        let freq = (e >> 20) + 1;
        let bias = (e >> 8) & 4095;
        let next = freq.wrapping_mul(si[k] >> 12).wrapping_add(bias);
        let need = u32::from(next < 32_768);
        let refilled = (next << 16) | (rw[k] & 65_535);
        let mask = 0u32.wrapping_sub(need);
        so[k] = next ^ ((refilled ^ next) & mask);
        sy[k] = (need << 8) | (e & 255);
    }
    (so, sy)
}

#[test]
fn law_zrans_rans_step_ymm_imm_and_live_elf() {
    let f = build_zrans_rans_step_ir();
    let (_, dis) = verify_and_disasm(&f, false);
    assert!(
        !dis.contains("vpbroadcast"),
        "unexpected vpbroadcast:\n{dis}"
    );
    let mut rng = 0x517C_C1B7_2722_0A95u64;
    let mut prev_so = None;
    for tag in ["s1", "s2"] {
        let mut si = [0u32; 8];
        let mut lu = [0u32; 8];
        let mut rw = [0u32; 8];
        for i in 0..8 {
            si[i] = splitmix64(&mut rng) as u32;
            lu[i] = splitmix64(&mut rng) as u32;
            rw[i] = splitmix64(&mut rng) as u32;
        }
        let (exp_so, exp_sy) = ref_rans_step(&si, &lu, &rw);
        let inputs = vec![
            u32_bytes(&si),
            u32_bytes(&lu),
            u32_bytes(&rw),
            vec![0u8; 32],
            vec![0u8; 32],
        ];
        let got_so = bytes_u32(&run_elf_exec(
            &f,
            &ExecSpec {
                buf_inputs: inputs.clone(),
                primary_out_buf: Some(3),
                ..ExecSpec::default()
            },
            &format!("rans_so_{tag}"),
        ));
        let got_sy = bytes_u32(&run_elf_exec(
            &f,
            &ExecSpec {
                buf_inputs: inputs,
                primary_out_buf: Some(4),
                ..ExecSpec::default()
            },
            &format!("rans_sy_{tag}"),
        ));
        assert_eq!(got_so.as_slice(), &exp_so);
        assert_eq!(got_sy.as_slice(), &exp_sy);
        if let Some(p) = prev_so {
            assert_ne!(p, got_so);
        }
        prev_so = Some(got_so);
    }
}

fn build_zrans_crc32c_sw_ir() -> Function {
    let mut f = Function::new("zrans_crc32c_sw");
    f.return_tys = vec![ElemTy::U32];
    let b_data = f.add_buf(dyn_buf(0, "data", BufAccess::ReadOnly, ElemTy::U8));
    let n_param = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let r = f.root_region;
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b_data));
    let init_crc = f.push_node(r, ElemTy::U32, Op::ConstInt(0xFFFF_FFFF_u32 as i64));
    let proj = wrap_outer_len_guard(
        &mut f,
        &[len0],
        n_param,
        &[(init_crc, ElemTy::U32)],
        |func, tb_i, args| {
            let (tb_mem, tb_crc) = (args[0], args[1]);
            let body = func.nodes[tb_mem].region;
            let byte = func.push_node(
                body,
                ElemTy::U8,
                Op::Load {
                    mem: tb_mem,
                    buf: b_data,
                    idx: tb_i,
                },
            );
            let byte32 = func.push_node(
                body,
                ElemTy::U32,
                Op::Cast {
                    val: byte,
                    to: ElemTy::U32,
                    signed: false,
                },
            );
            let mut crc = func.push_node(body, ElemTy::U32, Op::BitXor(tb_crc, byte32));
            let c0 = func.push_node(body, ElemTy::U32, Op::ConstInt(0));
            let c1 = func.push_node(body, ElemTy::U32, Op::ConstInt(1));
            let poly = func.push_node(body, ElemTy::U32, Op::ConstInt(0x82F6_3B78_u32 as i64));
            for _ in 0..8 {
                let lsb = func.push_node(body, ElemTy::U32, Op::BitAnd(crc, c1));
                let mask = func.push_node(body, ElemTy::U32, Op::Sub(c0, lsb));
                let shr = func.push_node(body, ElemTy::U32, Op::Ushr(crc, c1));
                let masked = func.push_node(body, ElemTy::U32, Op::BitAnd(poly, mask));
                crc = func.push_node(body, ElemTy::U32, Op::BitXor(shr, masked));
            }
            (tb_mem, vec![crc])
        },
    );
    let out = f.push_node(r, ElemTy::U32, Op::BitNot(proj[1]));
    f.set_results(r, vec![out]);
    f
}

fn ref_crc32c_sw(data: &[u8], n: usize) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in &data[..n.min(data.len())] {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let m = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0x82F6_3B78u32 & m);
        }
    }
    !crc
}

#[test]
fn law_zrans_crc32c_sw_cmovc_and_live_elf() {
    let f = build_zrans_crc32c_sw_ir();
    let sw = build_monoid_sw(&f);
    let lowered = select_function(&f, Some(&sw), None, ArchProfile::X86_64Avx2).expect("select");
    assert_eq!(lowered.reg_map.spills, 0);
    let obj =
        compile_function_x86_64(&f, Some(&sw), None, ArchProfile::X86_64Avx2).expect("compile");
    let m = RvsdgModule::single(f.clone());
    verify_all(&m, &m, &sw, &RewriteTrace::default(), &obj.witness).expect("verify_all");
    let dis = objdump_elf("zrans_crc32c_sw", &obj.elf_bytes);
    let cmov_n = dis
        .lines()
        .filter(|l| l.contains("cmovb") || l.contains("cmovc"))
        .count();
    assert!(
        cmov_n >= 8,
        "expected >= 8 cmovc/cmovb, got {cmov_n}:\n{dis}"
    );

    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let s1: Vec<u8> = (0..257).map(|_| splitmix64(&mut rng) as u8).collect();
    let s2: Vec<u8> = (0..257).map(|_| splitmix64(&mut rng) as u8).collect();
    for n in [0usize, 1, 7, 64, 257] {
        let g1 = read_u64(&run_elf_exec(
            &f,
            &ExecSpec {
                buf_inputs: vec![s1.clone()],
                scalar_args: vec![n as i64],
                ..ExecSpec::default()
            },
            &format!("crc_s1_{n}"),
        )) as u32;
        let g2 = read_u64(&run_elf_exec(
            &f,
            &ExecSpec {
                buf_inputs: vec![s2.clone()],
                scalar_args: vec![n as i64],
                ..ExecSpec::default()
            },
            &format!("crc_s2_{n}"),
        )) as u32;
        assert_eq!(g1, ref_crc32c_sw(&s1, n));
        assert_eq!(g2, ref_crc32c_sw(&s2, n));
        if n > 0 {
            assert_ne!(g1, g2);
        }
    }
}

fn count_inner_loop_branches_and_insns(dis: &str) -> (u32, usize, usize) {
    let mut steps: Vec<(usize, Option<(bool, usize)>, bool)> = Vec::new();
    for line in dis.lines() {
        let Some((off_part, rest)) = line.split_once(':') else {
            continue;
        };
        let Ok(off) = usize::from_str_radix(off_part.trim(), 16) else {
            continue;
        };
        let parts: Vec<&str> = rest.split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        let body = parts[2].trim();
        let is_spill = body.contains("[rsp") || body.contains("[rbp");
        let mut ws = body.split_whitespace();
        let Some(mnemonic) = ws.next() else {
            continue;
        };
        let branch = if mnemonic == "jmp" {
            ws.next()
                .and_then(|a| {
                    let t = a.trim().trim_start_matches("0x");
                    let e = t.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(t.len());
                    (e > 0)
                        .then(|| usize::from_str_radix(&t[..e], 16).ok())
                        .flatten()
                })
                .map(|t| (false, t))
        } else if mnemonic.starts_with('j') {
            ws.next()
                .and_then(|a| {
                    let t = a.trim().trim_start_matches("0x");
                    let e = t.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(t.len());
                    (e > 0)
                        .then(|| usize::from_str_radix(&t[..e], 16).ok())
                        .flatten()
                })
                .map(|t| (true, t))
        } else {
            None
        };
        steps.push((off, branch, is_spill));
    }
    let mut loops = Vec::new();
    for &(off, br, _) in &steps {
        if let Some((is_cond, target)) = br
            && target <= off
        {
            loops.push((target, off, is_cond));
        }
    }
    let mut best_b = 0u32;
    let mut best_len = 0usize;
    let mut spills = 0usize;
    for &(loop_start, back_off, back_is_cond) in &loops {
        let has_nested = loops
            .iter()
            .any(|&(s, e, _)| loop_start <= s && e <= back_off && (s, e) != (loop_start, back_off));
        if has_nested {
            continue;
        }
        let mut inner_cond = 0u32;
        let mut excluded_exit = false;
        let mut len = 0usize;
        for &(s_off, s_br, s_sp) in &steps {
            if s_off < loop_start || s_off > back_off {
                continue;
            }
            len += 1;
            if s_sp {
                spills += 1;
            }
            if s_off < back_off
                && let Some((true, target)) = s_br
            {
                if !back_is_cond && target > back_off && !excluded_exit {
                    excluded_exit = true;
                    continue;
                }
                inner_cond += 1;
            }
        }
        best_b = best_b.max(inner_cond);
        best_len = best_len.max(len);
    }
    (best_b, best_len, spills)
}

fn build_masked_ring_select_exit_ir() -> Function {
    let mut f = Function::new("masked_ring_select_exit");
    let b0 = f.add_buf(dyn_buf(0, "ar", BufAccess::ReadOnly, ElemTy::U16));
    let b1 = f.add_buf(dyn_buf(1, "df", BufAccess::ReadOnly, ElemTy::U16));
    let n_p = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let avail = f.add_param("avail", ElemTy::U16, ValueDomain::range(0, 65_535));
    let mask = f.add_param("mask", ElemTy::U16, ValueDomain::range(0, 255));
    f.return_tys = vec![ElemTy::U64];

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let len1 = f.push_node(r, ElemTy::U64, Op::SliceLen(b1));
    let c0 = f.push_node(r, ElemTy::U64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::U64, Op::ConstInt(1));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let tb_i = f.add_region_arg(body, ElemTy::U64, None);
    let tb_acc = f.add_region_arg(body, ElemTy::U64, None);

    let i16 = f.push_node(
        body,
        ElemTy::U16,
        Op::Cast {
            val: tb_i,
            to: ElemTy::U16,
            signed: false,
        },
    );
    let sum16 = f.push_node(body, ElemTy::U16, Op::Add(avail, i16));
    let slot16 = f.push_node(body, ElemTy::U16, Op::BitAnd(sum16, mask));
    let slot = f.push_node(
        body,
        ElemTy::U64,
        Op::Cast {
            val: slot16,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let c_ar = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, slot, len0));
    let c_df = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, slot, len1));
    let in_b = f.push_node(body, ElemTy::Bool, Op::BitAnd(c_ar, c_df));

    let br_f = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let bf_mem = f.add_region_arg(br_f, ElemTy::MemToken, None);
    let bf_acc = f.add_region_arg(br_f, ElemTy::U64, None);
    let _bf_slot = f.add_region_arg(br_f, ElemTy::U64, None);
    f.set_results(br_f, vec![bf_mem, bf_acc]);

    let br_t = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let bt_mem = f.add_region_arg(br_t, ElemTy::MemToken, None);
    let bt_acc = f.add_region_arg(br_t, ElemTy::U64, None);
    let bt_slot = f.add_region_arg(br_t, ElemTy::U64, None);
    let s16 = f.push_node(
        br_t,
        ElemTy::U16,
        Op::Cast {
            val: bt_slot,
            to: ElemTy::U16,
            signed: false,
        },
    );
    let v_ar = f.push_node(
        br_t,
        ElemTy::U16,
        Op::Load {
            mem: bt_mem,
            buf: b0,
            idx: bt_slot,
        },
    );
    let v_df = f.push_node(
        br_t,
        ElemTy::U16,
        Op::Load {
            mem: bt_mem,
            buf: b1,
            idx: bt_slot,
        },
    );
    let x0 = f.push_node(br_t, ElemTy::U16, Op::BitXor(v_ar, v_df));
    let x1 = f.push_node(br_t, ElemTy::U16, Op::BitXor(x0, s16));
    let x64 = f.push_node(
        br_t,
        ElemTy::U64,
        Op::Cast {
            val: x1,
            to: ElemTy::U64,
            signed: false,
        },
    );
    let next = f.push_node(br_t, ElemTy::U64, Op::Add(bt_acc, x64));
    f.set_results(br_t, vec![bt_mem, next]);

    let gamma = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Gamma {
            pred: in_b,
            inputs: vec![tb_mem, tb_acc, slot],
            branches: vec![br_f, br_t],
            output_tys: vec![ElemTy::MemToken, ElemTy::U64],
        },
    );
    f.regions[br_f].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[br_t].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 1,
    };
    let g_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Project {
            owner: gamma,
            index: 0,
        },
    );
    let g_acc = f.push_node(
        body,
        ElemTy::U64,
        Op::Project {
            owner: gamma,
            index: 1,
        },
    );
    let ni = f.push_node(body, ElemTy::U64, Op::Add(tb_i, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, n_p));
    f.set_results(body, vec![cont, g_mem, ni, g_acc]);

    let th = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0, c0],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::U64, ElemTy::U64],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
    let th_acc = f.push_node(
        r,
        ElemTy::U64,
        Op::Project {
            owner: th,
            index: 2,
        },
    );
    let guard = f.push_node(r, ElemTy::Bool, Op::Cmp(CmpKind::Ugt, n_p, c0));
    let out = f.push_node(
        r,
        ElemTy::U64,
        Op::Select {
            cond: guard,
            t_val: th_acc,
            f_val: c0,
        },
    );
    f.set_results(r, vec![out]);
    f
}

fn ref_masked_ring(ar: &[u16], df: &[u16], n: usize, avail: u16, mask: u16) -> u64 {
    let mut acc = 0u64;
    for i in 0..n {
        let slot = usize::from(avail.wrapping_add(i as u16) & mask);
        if slot < ar.len() && slot < df.len() {
            acc = acc.wrapping_add(u64::from(ar[slot] ^ df[slot] ^ (slot as u16)));
        }
    }
    acc
}

#[test]
fn law_masked_ring_select_exit_scalar_param_branchless_avx2() {
    let f = build_masked_ring_select_exit_ir();
    let sum = classify_monoid_avx2_summary(&f).expect("MaskedRingStride summary");
    assert!(
        sum.kind_tag.starts_with("MaskedRingStride("),
        "unexpected kind_tag: {}",
        sum.kind_tag
    );
    assert!(sum.branchless_inner);

    let sw = build_monoid_sw(&f);
    let lowered = select_function(&f, Some(&sw), None, ArchProfile::X86_64Avx2).expect("select");
    assert!(
        lowered.primary_class.is_vec(),
        "{:?}",
        lowered.primary_class
    );
    assert!(lowered.has_theta);
    assert_eq!(lowered.reg_map.spills, 0);
    assert_eq!(lowered.reg_map.hot_spills, 0);
    assert_eq!(lowered.reg_map.frame_bytes, 0);
    let obj =
        compile_function_x86_64(&f, Some(&sw), None, ArchProfile::X86_64Avx2).expect("compile");
    let dis = objdump_elf(&f.name, &obj.elf_bytes);
    assert!(obj.elf_bytes.contains(&0xC4), "expected 0xC4 VEX prefix");
    assert!(
        dis.contains("vpaddd") && dis.contains("vpxor"),
        "missing VEX insns:\n{dis}"
    );
    let (b_inner, _inner_len, inner_spills) = count_inner_loop_branches_and_insns(&dis);
    assert_eq!(b_inner, 0, "expected B_inner == 0:\n{dis}");
    assert_eq!(inner_spills, 0, "expected 0 inner spills:\n{dis}");

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let ar1: Vec<u16> = (0..64).map(|_| splitmix64(&mut rng) as u16).collect();
    let df1: Vec<u16> = (0..64).map(|_| splitmix64(&mut rng) as u16).collect();
    let ar2: Vec<u16> = (0..64).map(|_| splitmix64(&mut rng) as u16).collect();
    let df2: Vec<u16> = (0..64).map(|_| splitmix64(&mut rng) as u16).collect();
    let to_bytes = |xs: &[u16]| -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() };

    for (len, mask, avail) in [(64usize, 63u16, 7u16), (40, 127, 19)] {
        for n in [0usize, 1, 15, 16, 32, 64] {
            let g1 = read_u64(&run_elf_exec(
                &f,
                &ExecSpec {
                    buf_inputs: vec![to_bytes(&ar1[..len]), to_bytes(&df1[..len])],
                    scalar_args: vec![n as i64, i64::from(avail), i64::from(mask)],
                    ..ExecSpec::default()
                },
                &format!("ring_sel_1_{len}_{n}"),
            ));
            let g2 = read_u64(&run_elf_exec(
                &f,
                &ExecSpec {
                    buf_inputs: vec![to_bytes(&ar2[..len]), to_bytes(&df2[..len])],
                    scalar_args: vec![n as i64, i64::from(avail), i64::from(mask)],
                    ..ExecSpec::default()
                },
                &format!("ring_sel_2_{len}_{n}"),
            ));
            assert_eq!(
                g1,
                ref_masked_ring(&ar1[..len], &df1[..len], n, avail, mask)
            );
            assert_eq!(
                g2,
                ref_masked_ring(&ar2[..len], &df2[..len], n, avail, mask)
            );
            if n > 0 {
                assert_ne!(g1, g2);
            }
        }
    }
}

fn build_cyclic_slice_acc_4096_ir() -> Function {
    let mut f = Function::new("cyclic_slice_acc_4096");
    f.return_tys = vec![ElemTy::I64];
    let b0 = f.add_buf(dyn_buf(0, "xs", BufAccess::ReadOnly, ElemTy::I64));
    let n_p = f.add_param("n", ElemTy::U64, ValueDomain::range(0, 4096));
    let r = f.root_region;
    let len0 = f.push_node(r, ElemTy::U64, Op::SliceLen(b0));
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let proj = wrap_outer_len_guard(
        &mut f,
        &[len0],
        n_p,
        &[(c0, ElemTy::I64)],
        |func, tb_i, args| {
            let (tb_mem, tb_acc) = (args[0], args[1]);
            let body = func.nodes[tb_mem].region;
            let c1 = func.push_node(body, ElemTy::I64, Op::ConstInt(1));
            let c3 = func.push_node(body, ElemTy::I64, Op::ConstInt(3));
            let x = func.push_node(
                body,
                ElemTy::I64,
                Op::Load {
                    mem: tb_mem,
                    buf: b0,
                    idx: tb_i,
                },
            );
            let m = func.push_node(body, ElemTy::I64, Op::Mul(x, c3));
            let p = func.push_node(body, ElemTy::I64, Op::Add(m, c1));
            let next = func.push_node(body, ElemTy::I64, Op::Add(tb_acc, p));
            (tb_mem, vec![next])
        },
    );
    f.set_results(r, vec![proj[1]]);
    f
}

#[test]
fn law_cyclic_slice_acc_4096_objdump_zero_spills() {
    let f = build_cyclic_slice_acc_4096_ir();
    let (lowered, dis) = verify_and_disasm(&f, true);
    assert_eq!(lowered.reg_map.spills, 0);
    assert_eq!(lowered.reg_map.hot_spills, 0);
    assert_eq!(lowered.reg_map.frame_bytes, 0);
    assert!(dis.contains("vpaddq"), "expected vpaddq:\n{dis}");
    let (b_inner, inner_insns, inner_spills) = count_inner_loop_branches_and_insns(&dis);
    assert_eq!(b_inner, 0, "expected B_inner == 0:\n{dis}");
    assert_eq!(inner_spills, 0, "expected 0 spills in inner loop:\n{dis}");
    assert!(
        inner_insns > 0 && inner_insns <= 32,
        "unexpected inner_insns={inner_insns}:\n{dis}"
    );
    println!(
        "CYCLIC_SLICE_ACC_4096 inner_insns={inner_insns} spills={} b_inner={b_inner}",
        lowered.reg_map.spills
    );

    let mut rng = 0x243F_6A88_85A3_08D3u64;
    let xs1: Vec<i64> = (0..4096)
        .map(|_| (splitmix64(&mut rng) as i64) >> 40)
        .collect();
    let xs2: Vec<i64> = (0..4096)
        .map(|_| (splitmix64(&mut rng) as i64) >> 40)
        .collect();
    let to_bytes = |xs: &[i64]| -> Vec<u8> { xs.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let ref_acc = |xs: &[i64]| -> i64 {
        xs.iter().fold(0i64, |a, &x| {
            a.wrapping_add(x.wrapping_mul(3).wrapping_add(1))
        })
    };
    let g1 = read_u64(&run_elf_exec(
        &f,
        &ExecSpec {
            buf_inputs: vec![to_bytes(&xs1)],
            scalar_args: vec![4096],
            ..ExecSpec::default()
        },
        "cyclic_4096_1",
    )) as i64;
    let g2 = read_u64(&run_elf_exec(
        &f,
        &ExecSpec {
            buf_inputs: vec![to_bytes(&xs2)],
            scalar_args: vec![4096],
            ..ExecSpec::default()
        },
        "cyclic_4096_2",
    )) as i64;
    assert_eq!(g1, ref_acc(&xs1));
    assert_eq!(g2, ref_acc(&xs2));
    assert_ne!(g1, g2);
}
