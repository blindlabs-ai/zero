#![forbid(unsafe_code)]

//! Gate `v0.4.12` Cone `W12_D`: `torin_layout_pass` `VecF32x8` + IEEE-754 `0-ULP` parity
//! across `lo > hi` / `-0.0` / `+0.0` / `NaN` (main loop + scalar epilogue),
//! `f32_gamma_hoist_safety` + `SparseDbm` fail-closed knockouts, `slice_xor_map_u32`
//! `8x` unroll vs small-trip `assert_ne!` + `tcb::verify_all`, and `64`-seed
//! Church-Rosser confluence (`defect_count == 0`, `commutator_defect_rate == 0.0`).

#[path = "common/exec.rs"]
mod exec;
#[path = "common/rng.rs"]
mod rng;

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use exec::run_live_elf_exec;
use rng::splitmix64;
use zero::asm::{
    ExecSpec, LoweredOp, SelectedClass, compile_x86_64_exec, compile_x86_64_object,
    default_reg_map, select_function, verify_elf64_object,
};
use zero::cli::bench_multiblock::{build_strip_mined_slice_xor_map_u32_ir, ref_slice_xor_map_u32};
use zero::fe::compile_source_via_rustc_mir;
use zero::ir::{
    ArchProfile, BufAccess, BufDecl, CmpKind, ElemTy, Function, Op, RegionKind, RvsdgModule,
    SparseDbm, ValueDomain, ZeroStubOracle,
};
use zero::opt::aegraph::{ExtraAegraphRule, ExtraRulePattern, ExtraRuleRhs};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra::apply_pre_ra_collapse;
use zero::opt::commutator::{
    CONFLUENCE_SEED_COUNT, ConfluenceError, check_confluence_with_extra_rules,
    run_commutator_audit, run_confluence_audit_64,
};
use zero::opt::prove_and_optimize;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;
use zero::tcb::verify_all;
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

const PROF: ArchProfile = ArchProfile::X86_64Avx2;
const Z3_TIMEOUT_MS: u64 = 20_000;
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v0412_w12d_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn ref_bound_select(val: f32, lo: f32, hi: f32) -> f32 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

fn ref_torin_layout_pass(rects: &[f32], bounds: &[f32], out_areas: &mut [f32], n: usize) -> f32 {
    let limit = if n > 4096 { 4096 } else { n };
    let mut total = 0.0f32;
    for i in 0..limit {
        let base = i * 4;
        if i < out_areas.len() && base + 3 < rects.len() && base + 3 < bounds.len() {
            let min_w = rects[base];
            let max_w = rects[base + 1];
            let pref_w = rects[base + 2];
            let raw_h = rects[base + 3];
            let avail = bounds[base];
            let pad_x = bounds[base + 1];
            let pad_y = bounds[base + 2];
            let grow = bounds[base + 3];
            let slack = if avail > pref_w {
                avail - pref_w
            } else {
                0.0f32
            };
            let target = pref_w + grow * slack;
            let w = ref_bound_select(target, min_w, max_w);
            let h_cap = if avail > 1.0f32 { avail } else { 1.0f32 };
            let h = ref_bound_select(raw_h, 1.0f32, h_cap);
            let eff_w = if w + pad_x > 0.0f32 {
                w + pad_x
            } else {
                0.0f32
            };
            let eff_h = if h + pad_y > 0.0f32 {
                h + pad_y
            } else {
                0.0f32
            };
            let area = eff_w * eff_h;
            out_areas[i] = area;
            total += area;
        }
    }
    total
}

fn build_torin_after_inline() -> Option<Function> {
    let path = Path::new("/tmp/zero_v048_whole_prog_benches/torin_layout/src/kernels.rs");
    if !path.exists() {
        return None;
    }
    let src = fs::read_to_string(path).expect("read torin_layout kernels.rs");
    let mut m = compile_source_via_rustc_mir("torin_layout_kernels", &src)
        .expect("compile torin_layout via mir_bridge");
    let fid = m
        .functions
        .iter()
        .position(|f| f.name == "torin_layout_pass")
        .expect("find torin_layout_pass");
    m.entry = fid;
    let _ = inline_pure_dag(&mut m, fid, InlineBudget::default()).expect("inline_pure_dag");
    Some(m.functions[fid].clone())
}

fn write_f32_array_c(out: &mut String, name: &str, vals: &[f32]) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "static const uint32_t {name}_bits[{}] = {{",
        vals.len()
    );
    for (i, v) in vals.iter().enumerate() {
        let sep = if i + 1 == vals.len() { "" } else { "," };
        let _ = writeln!(out, "  0x{:08x}u{sep}", v.to_bits());
    }
    let _ = writeln!(out, "}};");
}

fn run_torin_elf_harness(
    obj_bytes: &[u8],
    sym_name: &str,
    rects: &[f32],
    bounds: &[f32],
    n: usize,
) -> (Vec<u32>, u32) {
    let tmp = TempDir::new("torin_c");
    let obj_path = tmp.path.join("torin.o");
    let c_path = tmp.path.join("driver.c");
    let bin_path = tmp.path.join("driver");
    fs::write(&obj_path, obj_bytes).expect("write torin.o");

    let mut c_src = String::from(
        "#include <stdint.h>\n\
         #include <stdio.h>\n\
         #include <string.h>\n",
    );
    write_f32_array_c(&mut c_src, "rects", rects);
    write_f32_array_c(&mut c_src, "bounds", bounds);
    c_src.push_str(&format!(
        "extern float {sym_name}(const float* rects, uint64_t rlen, const float* bounds, uint64_t blen, float* out, uint64_t olen, uint64_t n);\n\
         int main(void) {{\n\
           float r[{n4}], b[{n4}], o[{n}];\n\
           memcpy(r, rects_bits, sizeof(r));\n\
           memcpy(b, bounds_bits, sizeof(b));\n\
           memset(o, 0, sizeof(o));\n\
           float total = {sym_name}(r, {n4}ULL, b, {n4}ULL, o, {n}ULL, {n}ULL);\n\
           uint32_t tbits = 0;\n\
           memcpy(&tbits, &total, 4);\n\
           printf(\"T %08x\\n\", tbits);\n\
           for (int i = 0; i < {n}; i++) {{\n\
             uint32_t ob = 0;\n\
             memcpy(&ob, &o[i], 4);\n\
             printf(\"O %d %08x\\n\", i, ob);\n\
           }}\n\
           return 0;\n\
         }}\n",
        n = n,
        n4 = n * 4
    ));
    fs::write(&c_path, c_src).expect("write driver.c");

    let cc_out = Command::new("cc")
        .args(["-O3", "-march=native", "-o"])
        .arg(&bin_path)
        .arg(&c_path)
        .arg(&obj_path)
        .output()
        .expect("invoke cc");
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&bin_path).output().expect("run driver");
    assert!(run_out.status.success(), "driver failed");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    let mut got_out = vec![0u32; n];
    let mut got_tot = None;
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["T", hex] => got_tot = Some(u32::from_str_radix(hex, 16).expect("parse T")),
            ["O", idx, hex] => {
                let i: usize = idx.parse().expect("parse idx");
                got_out[i] = u32::from_str_radix(hex, 16).expect("parse O");
            }
            _ => {}
        }
    }
    (got_out, got_tot.expect("missing T line"))
}

fn set_case(rects: &mut [f32], bounds: &mut [f32], idx: usize, r: [f32; 4], b: [f32; 4]) {
    let base = idx * 4;
    rects[base..base + 4].copy_from_slice(&r);
    bounds[base..base + 4].copy_from_slice(&b);
}

#[test]
fn law1_torin_layout_vec_f32x8_tcb_and_0ulp_parity_with_corner_cases() {
    let Some(mut func) = build_torin_after_inline() else {
        return;
    };
    let changed = collapse_pure_gammas_and_hoist_bounds(&mut func);
    assert!(
        changed,
        "torin_layout_pass must collapse gammas and hoist bounds"
    );
    let elab = elaborate_function_with_config(&func, ElabConfig::default()).expect("elaborate");
    func = elab.func;
    apply_pre_ra_collapse(&mut func, None, None);

    let res = prove_and_optimize(&func, PROF).expect("prove_and_optimize");
    let opt_fn = &res.optimized.func;
    let reg_map = default_reg_map(opt_fn, PROF).expect("default_reg_map");
    let lfn =
        select_function(opt_fn, Some(&res.witness), Some(&reg_map), PROF).expect("select_function");
    assert!(
        lfn.blocks.iter().any(|b| {
            b.instrs
                .iter()
                .any(|ins| ins.class == SelectedClass::VecF32x8)
        }),
        "torin_layout_pass must select VecF32x8 instructions"
    );

    let obj = compile_x86_64_object(&lfn).expect("compile_x86_64_object");
    assert_eq!(
        obj.witness.reg_map.hot_spills, 0,
        "torin must have 0 hot spills"
    );
    let in_mod = RvsdgModule::single(func);
    let opt_mod = RvsdgModule::single(opt_fn.clone());
    verify_all(
        &in_mod,
        &opt_mod,
        &res.pre_fixpoint.witness,
        &res.trace,
        &obj.witness,
    )
    .expect("tcb::verify_all");
    let elf_sum = verify_elf64_object(&obj.elf_bytes).expect("verify_elf64_object");
    let sym = elf_sum.symbols.first().expect("ELF symbol").name.clone();

    let obj_tmp = TempDir::new("torin_dis");
    let obj_file = obj_tmp.path.join("torin.o");
    fs::write(&obj_file, &obj.elf_bytes).expect("write torin.o");
    let dis = Command::new("objdump")
        .args(["-d", "-M", "intel"])
        .arg(&obj_file)
        .output()
        .expect("objdump");
    assert!(dis.status.success());
    let dis_txt = String::from_utf8_lossy(&dis.stdout);
    assert!(!dis_txt.contains("(bad)"), "torin objdump contains (bad)");
    assert!(
        !dis_txt.contains("[rsp") && !dis_txt.contains("(%rsp)"),
        "torin objdump must have 0 rsp stack memory traffic:\n{dis_txt}"
    );

    // n = 21 exercises 2x8 main VecF32x8 iterations (0..16) plus 5 scalar epilogue lanes (16..21).
    const N: usize = 21;
    let mut seed = 0x1357_9BDF_2468_ACE0u64;
    let mut rects_finite = vec![0.0f32; N * 4];
    let mut bounds_finite = vec![0.0f32; N * 4];
    for i in 0..N {
        let r = |s: &mut u64, lo: f32, span: f32| {
            lo + ((splitmix64(s) & 0xFFFF) as f32 / 65535.0f32) * span
        };
        let min_w = r(&mut seed, 4.0, 32.0);
        let max_w = min_w + r(&mut seed, 16.0, 128.0);
        set_case(
            &mut rects_finite,
            &mut bounds_finite,
            i,
            [
                min_w,
                max_w,
                min_w + r(&mut seed, 0.0, 64.0),
                r(&mut seed, 2.0, 96.0),
            ],
            [
                r(&mut seed, 16.0, 256.0),
                r(&mut seed, 0.0, 8.0),
                r(&mut seed, 0.0, 8.0),
                r(&mut seed, 0.0, 1.0),
            ],
        );
    }
    // Inject lo > hi, -0.0, +0.0 into BOTH main loop (idx 1, 2, 3) and scalar epilogue (idx 17, 18, 19).
    for idx in [1usize, 17] {
        // lo > hi: pref_w = 5.0 < min_w = 50.0 while max_w = 10.0 -> must pick lo = 50.0.
        set_case(
            &mut rects_finite,
            &mut bounds_finite,
            idx,
            [50.0f32, 10.0f32, 5.0f32, 20.0f32],
            [4.0f32, 0.0f32, 0.0f32, 0.5f32],
        );
    }
    for idx in [2usize, 18] {
        // -0.0 and +0.0 handling in bound clamping and pad addition.
        set_case(
            &mut rects_finite,
            &mut bounds_finite,
            idx,
            [-0.0f32, 0.0f32, -0.0f32, -0.0f32],
            [-0.0f32, -0.0f32, 0.0f32, 0.0f32],
        );
    }
    for idx in [3usize, 19] {
        // lo > hi with target > hi and negative pad clamping to +0.0.
        set_case(
            &mut rects_finite,
            &mut bounds_finite,
            idx,
            [30.0f32, 12.0f32, 40.0f32, 15.0f32],
            [25.0f32, -40.0f32, 2.0f32, 0.25f32],
        );
    }

    let mut ref_out_f = vec![0.0f32; N];
    let ref_tot_f = ref_torin_layout_pass(&rects_finite, &bounds_finite, &mut ref_out_f, N);
    let (got_out_f, got_tot_f) =
        run_torin_elf_harness(&obj.elf_bytes, &sym, &rects_finite, &bounds_finite, N);
    for i in 0..N {
        assert_eq!(
            got_out_f[i].to_le_bytes(),
            ref_out_f[i].to_bits().to_le_bytes(),
            "0-ULP finite corner mismatch at lane {i}"
        );
    }
    assert_eq!(
        got_tot_f,
        ref_tot_f.to_bits(),
        "0-ULP finite total mismatch"
    );

    // NaN corner cases in BOTH main loop (idx 4, 5) and scalar epilogue (idx 16, 20).
    let mut rects_nan = rects_finite.clone();
    let mut bounds_nan = bounds_finite.clone();
    let qnan = f32::from_bits(0x7FC0_0000);
    for idx in [4usize, 16] {
        set_case(
            &mut rects_nan,
            &mut bounds_nan,
            idx,
            [10.0f32, 20.0f32, qnan, 5.0f32],
            [12.0f32, 1.0f32, 1.0f32, 0.5f32],
        );
    }
    for idx in [5usize, 20] {
        set_case(
            &mut rects_nan,
            &mut bounds_nan,
            idx,
            [10.0f32, 20.0f32, 15.0f32, qnan],
            [qnan, 0.0f32, 0.0f32, 0.5f32],
        );
    }
    let mut ref_out_nan = vec![0.0f32; N];
    let ref_tot_nan = ref_torin_layout_pass(&rects_nan, &bounds_nan, &mut ref_out_nan, N);
    let (got_out_nan, got_tot_nan) =
        run_torin_elf_harness(&obj.elf_bytes, &sym, &rects_nan, &bounds_nan, N);
    for i in 0..N {
        if ref_out_nan[i].is_nan() {
            assert!(
                f32::from_bits(got_out_nan[i]).is_nan(),
                "expected NaN at lane {i}, got 0x{:08x}",
                got_out_nan[i]
            );
        } else {
            assert_eq!(
                got_out_nan[i],
                ref_out_nan[i].to_bits(),
                "0-ULP NaN-adjacent mismatch at lane {i}"
            );
        }
    }
    assert_eq!(
        got_tot_nan,
        ref_tot_nan.to_bits(),
        "0-ULP NaN-adjacent total mismatch"
    );

    // Counterfactual mutation knockout: corrupting a lowered F32 op must fail TCB and alter output.
    let mut bad_lfn = lfn.clone();
    let mut flipped = false;
    for blk in &mut bad_lfn.blocks {
        for ins in &mut blk.instrs {
            match &mut ins.op {
                LoweredOp::Alu {
                    kind,
                    elem_ty: ElemTy::F32,
                    ..
                } => {
                    *kind = match *kind {
                        zero::ir::AluKind::Mul => zero::ir::AluKind::Add,
                        zero::ir::AluKind::Add => zero::ir::AluKind::Sub,
                        zero::ir::AluKind::Sub => zero::ir::AluKind::Add,
                        zero::ir::AluKind::Max => zero::ir::AluKind::Min,
                        zero::ir::AluKind::Min => zero::ir::AluKind::Max,
                        _ => zero::ir::AluKind::Mul,
                    };
                    flipped = true;
                    break;
                }
                LoweredOp::Fma { dst, a, b, .. } => {
                    ins.op = LoweredOp::Alu {
                        kind: zero::ir::AluKind::Add,
                        dst: *dst,
                        lhs: *a,
                        rhs: zero::ir::MachineOperand::Reg(*b),
                        elem_ty: ElemTy::F32,
                    };
                    flipped = true;
                    break;
                }
                _ => {}
            }
        }
        if flipped {
            break;
        }
    }
    assert!(flipped, "expected F32 Mul op in lowered torin_layout");
    let bad_obj = compile_x86_64_object(&bad_lfn).expect("compile mutated lfn");
    let bad_tcb = verify_all(
        &in_mod,
        &opt_mod,
        &res.pre_fixpoint.witness,
        &res.trace,
        &bad_obj.witness,
    );
    assert!(
        bad_tcb.is_err(),
        "mutated lowered code must fail tcb::verify_all"
    );
    let (mut_out, mut_tot) =
        run_torin_elf_harness(&bad_obj.elf_bytes, &sym, &rects_finite, &bounds_finite, N);
    assert_ne!(
        (mut_out, mut_tot),
        (got_out_f, got_tot_f),
        "mutated ELF must diverge from 0-ULP reference"
    );
}

fn build_unsafe_aliased_gamma_theta() -> Function {
    let mut f = Function::new("unsafe_aliased_gamma_theta");
    f.return_tys = vec![ElemTy::I64];
    let b0 = f.add_buf(BufDecl {
        id: 0,
        name: "buf_a".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::I64,
        lanes: 0,
        static_len: Some(64),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let n_param = f.add_param("n", ElemTy::I64, ValueDomain::range(0, 64));

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let c0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let c1 = f.push_node(r, ElemTy::I64, Op::ConstInt(1));
    let c7 = f.push_node(r, ElemTy::I64, Op::ConstInt(7));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let arg_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let arg_k = f.add_region_arg(body, ElemTy::I64, None);
    let arg_acc = f.add_region_arg(body, ElemTy::I64, None);
    let arg_lim = f.add_region_arg(body, ElemTy::I64, None);

    let ld = f.push_node(
        body,
        ElemTy::I64,
        Op::Load {
            mem: arg_mem,
            buf: b0,
            idx: arg_k,
        },
    );
    let pred = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, ld, c7));

    let br_false = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let bf_mem = f.add_region_arg(br_false, ElemTy::MemToken, None);
    let bf_k = f.add_region_arg(br_false, ElemTy::I64, None);
    let bf_ld = f.add_region_arg(br_false, ElemTy::I64, None);
    let bf_st = f.push_node(
        br_false,
        ElemTy::MemToken,
        Op::Store {
            mem: bf_mem,
            buf: b0,
            idx: bf_k,
            val: bf_ld,
        },
    );
    f.set_results(br_false, vec![bf_st, bf_ld]);

    let br_true = f.new_region(
        body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let bt_mem = f.add_region_arg(br_true, ElemTy::MemToken, None);
    let _bt_k = f.add_region_arg(br_true, ElemTy::I64, None);
    let bt_ld = f.add_region_arg(br_true, ElemTy::I64, None);
    let bt_he = f.push_node(
        br_true,
        ElemTy::MemToken,
        Op::HostEffect {
            mem: bt_mem,
            op_tag: 0x2002,
            args: vec![bt_ld],
        },
    );
    f.set_results(br_true, vec![bt_he, bt_ld]);

    let gamma = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Gamma {
            pred,
            inputs: vec![ld, arg_k, ld],
            branches: vec![br_false, br_true],
            output_tys: vec![ElemTy::MemToken, ElemTy::I64],
        },
    );
    f.regions[br_false].kind = RegionKind::GammaBranch {
        gamma_node: gamma,
        branch_idx: 0,
    };
    f.regions[br_true].kind = RegionKind::GammaBranch {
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
    let g_val = f.push_node(
        body,
        ElemTy::I64,
        Op::Project {
            owner: gamma,
            index: 1,
        },
    );
    let next_acc = f.push_node(body, ElemTy::I64, Op::Add(arg_acc, g_val));
    let next_k = f.push_node(body, ElemTy::I64, Op::Add(arg_k, c1));
    let cont = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_k, arg_lim));
    f.set_results(body, vec![cont, g_mem, next_k, next_acc, arg_lim]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, c0, c0, n_param],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64, ElemTy::I64],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    let out_acc = f.push_node(
        r,
        ElemTy::I64,
        Op::Project {
            owner: theta,
            index: 2,
        },
    );
    f.set_results(r, vec![out_acc]);
    f.validate().expect("valid unsafe gamma test function");
    f
}

#[test]
fn law2_f32_gamma_hoist_safety_and_sparse_dbm_negative_knockouts() {
    if let Some(mut safe_fn) = build_torin_after_inline() {
        let safe_changed = collapse_pure_gammas_and_hoist_bounds(&mut safe_fn);
        assert!(safe_changed, "safe torin_layout_pass must hoist bounds");
    }

    let unsafe_orig = build_unsafe_aliased_gamma_theta();
    let mut unsafe_fn = unsafe_orig.clone();
    let unsafe_changed = collapse_pure_gammas_and_hoist_bounds(&mut unsafe_fn);
    assert!(!unsafe_changed, "unsafe/aliased gamma must be rejected");
    assert_eq!(
        unsafe_fn, unsafe_orig,
        "rejected function must stay unchanged"
    );
    assert_ne!(safe_changed, unsafe_changed);

    // SparseDbm: consistent bounds remain feasible; conflicting difference fails closed.
    let mut consistent = SparseDbm::top();
    assert!(consistent.add_upper(1, 10));
    assert!(consistent.add_constraint(2, 1, 5));
    assert!(!consistent.is_bottom());

    let mut conflicting = consistent.clone();
    let ok = conflicting.add_constraint(1, 2, -6);
    assert!(!ok, "conflicting SparseDbm constraint must fail closed");
    assert!(conflicting.is_bottom());
    assert_ne!(consistent.is_bottom(), conflicting.is_bottom());
}

fn max_vec_stores_in_block(lfn: &zero::asm::LoweredFunction) -> usize {
    lfn.blocks
        .iter()
        .map(|b| {
            b.instrs
                .iter()
                .filter(|ins| matches!(ins.op, LoweredOp::Store { vec_lanes, .. } if vec_lanes > 1))
                .count()
        })
        .max()
        .unwrap_or(0)
}

fn build_const_trip_slice_xor_map_u32(trip: i64) -> Function {
    let mut f = Function::new("slice_xor_map_u32_const");
    let b_src = f.add_buf(BufDecl {
        id: 0,
        name: "src".to_owned(),
        access: BufAccess::ReadOnly,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: Some(trip as usize),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 0,
    });
    let b_out = f.add_buf(BufDecl {
        id: 1,
        name: "out".to_owned(),
        access: BufAccess::MutNoAlias,
        elem_ty: ElemTy::U32,
        lanes: 0,
        static_len: Some(trip as usize),
        domain: ValueDomain::top(),
        pre_init: true,
        alias_group: 1,
    });
    let mask_param = f.add_param("mask", ElemTy::U32, ValueDomain::top());
    f.return_tys = Vec::new();

    let r = f.root_region;
    let mem0 = f.push_node(r, ElemTy::MemToken, Op::MemInit);
    let i0 = f.push_node(r, ElemTy::I64, Op::ConstInt(0));
    let lim = f.push_node(r, ElemTy::I64, Op::ConstInt(trip));

    let body = f.new_region(r, RegionKind::ThetaBody { theta_node: 0 });
    let tb_mem = f.add_region_arg(body, ElemTy::MemToken, None);
    let tb_i = f.add_region_arg(body, ElemTy::I64, None);
    let tb_lim = f.add_region_arg(body, ElemTy::I64, None);
    let tb_mask = f.add_region_arg(body, ElemTy::U32, None);
    let bc1_u = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
    let val = f.push_node(
        body,
        ElemTy::U32,
        Op::Load {
            mem: tb_mem,
            buf: b_src,
            idx: tb_i,
        },
    );
    let xored = f.push_node(body, ElemTy::U32, Op::BitXor(val, tb_mask));
    let next_mem = f.push_node(
        body,
        ElemTy::MemToken,
        Op::Store {
            mem: val,
            buf: b_out,
            idx: tb_i,
            val: xored,
        },
    );
    let next_i = f.push_node(body, ElemTy::I64, Op::Add(tb_i, bc1_u));
    let cond = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, tb_lim));
    f.set_results(body, vec![cond, next_mem, next_i, tb_lim, tb_mask]);

    let theta = f.push_node(
        r,
        ElemTy::MemToken,
        Op::Theta {
            inputs: vec![mem0, i0, lim, mask_param],
            body,
            output_tys: vec![ElemTy::MemToken, ElemTy::I64, ElemTy::I64, ElemTy::U32],
        },
    );
    f.regions[body].kind = RegionKind::ThetaBody { theta_node: theta };
    f.set_results(r, Vec::new());
    f.validate().expect("valid const_trip slice_xor_map_u32");
    f
}

#[test]
fn law3_slice_xor_map_u32_unroll8_vs_small_trip_and_tcb_parity() {
    let f_big = build_strip_mined_slice_xor_map_u32_ir(Some(4096));
    let res_big = prove_and_optimize(&f_big, PROF).expect("opt slice_xor_map_u32 4096");
    let map_big = default_reg_map(&res_big.optimized.func, PROF).expect("reg_map 4096");
    let lfn_big = select_function(
        &res_big.optimized.func,
        Some(&res_big.witness),
        Some(&map_big),
        PROF,
    )
    .expect("select 4096");
    let unroll_big = max_vec_stores_in_block(&lfn_big);
    assert_eq!(
        unroll_big, 8,
        "single-store narrow Map N=4096 must unroll 8x"
    );

    let f_small = build_const_trip_slice_xor_map_u32(48);
    let res_small = prove_and_optimize(&f_small, PROF).expect("opt slice_xor_map_u32 48");
    let map_small = default_reg_map(&res_small.optimized.func, PROF).expect("reg_map 48");
    let lfn_small = select_function(
        &res_small.optimized.func,
        Some(&res_small.witness),
        Some(&map_small),
        PROF,
    )
    .expect("select 48");
    let unroll_small = max_vec_stores_in_block(&lfn_small);
    assert!(
        unroll_small < 8,
        "small const_trip=48 < 8*ymm_lanes must cap unroll below 8 (got {unroll_small})"
    );
    assert_ne!(unroll_big, unroll_small);

    let obj_big = compile_x86_64_object(&lfn_big).expect("compile big obj");
    assert_eq!(obj_big.witness.reg_map.hot_spills, 0);
    let in_mod = RvsdgModule::single(f_big.clone());
    let opt_mod = RvsdgModule::single(res_big.optimized.func.clone());
    verify_all(
        &in_mod,
        &opt_mod,
        &res_big.pre_fixpoint.witness,
        &res_big.trace,
        &obj_big.witness,
    )
    .expect("slice_xor_map_u32 tcb::verify_all");
    verify_elf64_object(&obj_big.elf_bytes).expect("verify_elf64_object");

    // Bit-exact live ET_EXEC parity across SplitMix64 inputs (exercise both main 8x loop and tail).
    let mut seed = 0x9988_7766_5544_3322u64;
    let n = 4096usize;
    let mask = (splitmix64(&mut seed) as u32) | 1;
    let src_u32: Vec<u32> = (0..n).map(|_| splitmix64(&mut seed) as u32).collect();
    let mut ref_out = vec![0u32; n];
    let ref_ret = ref_slice_xor_map_u32(&src_u32, &mut ref_out, n, mask);

    let src_bytes: Vec<u8> = src_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out_bytes = vec![0u8; n * 4];
    let mut eval_bufs = vec![
        src_u32.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
        vec![0i64; n],
    ];
    let eval_ret = res_big
        .optimized
        .func
        .eval_with_host(
            &[n as i64, i64::from(mask)],
            &mut eval_bufs,
            &mut ZeroStubOracle,
        )
        .expect("eval slice_xor_map_u32");
    assert!(eval_ret.is_empty());
    assert_eq!(ref_ret, n);
    let eval_out: Vec<u32> = eval_bufs[1].iter().map(|&v| v as u32).collect();
    assert_eq!(eval_out, ref_out);

    let exec = compile_x86_64_exec(
        &lfn_big,
        &ExecSpec {
            scalar_args: vec![n as i64, i64::from(mask)],
            buf_inputs: vec![src_bytes, out_bytes],
            primary_out_buf: Some(1),
            ..ExecSpec::default()
        },
    )
    .expect("compile_x86_64_exec");
    let live_out = run_live_elf_exec("slice_xor_map_u32", &exec.elf_bytes);
    let tail_start = live_out.len() - (n * 4);
    let got_u32: Vec<u32> = live_out[tail_start..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(got_u32, ref_out, "live ELF parity mismatch");

    let z3_ok = verify_emitted_kernel_bytes(
        &res_big.optimized.func,
        &obj_big.witness,
        &obj_big.code_bytes,
        None,
        Z3_TIMEOUT_MS,
    )
    .expect("z3 unsat");
    assert_eq!(z3_ok.verdict, TvVerdict::ProvenEquivalent);

    let mut bad_lfn = lfn_big.clone();
    let mut flipped = false;
    for blk in &mut bad_lfn.blocks {
        for ins in &mut blk.instrs {
            if let LoweredOp::Alu {
                kind,
                elem_ty: ElemTy::U32,
                ..
            } = &mut ins.op
                && *kind == zero::ir::AluKind::Xor
            {
                *kind = zero::ir::AluKind::Add;
                flipped = true;
                break;
            }
        }
        if flipped {
            break;
        }
    }
    assert!(flipped, "expected U32 Xor op in slice_xor_map_u32");
    let bad_obj = compile_x86_64_object(&bad_lfn).expect("compile mutated slice_xor_map_u32");
    assert!(
        verify_all(
            &in_mod,
            &opt_mod,
            &res_big.pre_fixpoint.witness,
            &res_big.trace,
            &bad_obj.witness,
        )
        .is_err(),
        "mutated slice_xor_map_u32 must fail tcb::verify_all"
    );
    let bad_exec = compile_x86_64_exec(
        &bad_lfn,
        &ExecSpec {
            scalar_args: vec![n as i64, i64::from(mask)],
            buf_inputs: vec![
                src_u32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                vec![0u8; n * 4],
            ],
            primary_out_buf: Some(1),
            ..ExecSpec::default()
        },
    )
    .expect("compile bad_exec");
    let bad_live = run_live_elf_exec("slice_xor_map_u32_bad", &bad_exec.elf_bytes);
    let bad_tail = bad_live.len() - (n * 4);
    let bad_u32: Vec<u32> = bad_live[bad_tail..]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_ne!(got_u32, bad_u32, "mutated slice_xor_map_u32 must diverge");
    let _ = z3_ok;
}

#[test]
fn law4_64_seed_church_rosser_confluence_and_critical_pair_knockout() {
    let conf_rep =
        run_confluence_audit_64(0x5A17_0412_C0DF_0001).expect("64-seed Church-Rosser confluence");
    assert_eq!(conf_rep.num_seeds, CONFLUENCE_SEED_COUNT);
    assert_eq!(conf_rep.num_seeds, 64);
    assert!(conf_rep.kernels_checked >= 11);
    assert!(conf_rep.all_hashes_equal);
    assert!(conf_rep.all_evals_equal);

    let comm_rep = run_commutator_audit(0x5A17_0412_C0DF_0002);
    assert_eq!(comm_rep.defect_count, 0);
    assert_eq!(comm_rep.commutator_defect_rate, 0.0);
    assert!(comm_rep.pass);

    let mut f = Function::new("mul2_add3");
    let x = f.add_param("x", ElemTy::I64, ValueDomain::range(0, 1024));
    f.return_tys = vec![ElemTy::I64];
    let r = f.root_region;
    let c2 = f.push_node(r, ElemTy::I64, Op::ConstInt(2));
    let c3 = f.push_node(r, ElemTy::I64, Op::ConstInt(3));
    let mul = f.push_node(r, ElemTy::I64, Op::Mul(x, c2));
    let add = f.push_node(r, ElemTy::I64, Op::Add(mul, c3));
    f.set_results(r, vec![add]);

    let ok_res = check_confluence_with_extra_rules(&f, &[5], &[], 0x412_0001, &[]);
    let critical_pair = [
        ExtraAegraphRule {
            pattern: ExtraRulePattern::MulConst(2),
            rhs: ExtraRuleRhs::ShiftLeftConst(1),
            subsume: true,
        },
        ExtraAegraphRule {
            pattern: ExtraRulePattern::AddOfMulConst(2),
            rhs: ExtraRuleRhs::ConstInt(99),
            subsume: true,
        },
    ];
    let bad_res = check_confluence_with_extra_rules(&f, &[5], &[], 0x412_0001, &critical_pair);
    assert_ne!(ok_res.is_ok(), bad_res.is_ok());
    assert!(matches!(bad_res, Err(ConfluenceError::Divergence(_))));
}
