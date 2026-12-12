#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use zero::asm::{
    LoweredBlock, LoweredFunction, LoweredInstr, LoweredOp, PackedSimdInfo, SelectedClass,
};
use zero::cli::cargo_wrap::epilogue::factor_post_epilogue;
use zero::cli::offload_tier::{
    compile_and_classify_native_elf, compute_0d_dispatch_cost, compute_hybrid_cutoff_elems,
    hybrid_cutoff_elems_decoupled,
};
use zero::fe::mir_bridge::parse_mir_crate_text;
use zero::ir::{
    AluKind, ArchProfile, ElemTy, Function, MachineOp, MachineOperand, PhysReg, RegMap, RvsdgModule,
};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::chordal_ra;
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::opt::struct_soa::collapse_pure_gammas_and_hoist_bounds;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn compile_crate_mir(name: &str, src: &str) -> RvsdgModule {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let root = std::env::temp_dir().join(format!("zero_w12b_{n}_{}", std::process::id()));
    fs::create_dir_all(&root).expect("mkdir");
    let rs = root.join("lib.rs");
    let mir = root.join("out.mir");
    fs::write(&rs, src).expect("write rs");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            name,
            "--edition",
            "2021",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-C",
            "overflow-checks=off",
            "-A",
            "warnings",
            "-o",
            mir.to_str().unwrap(),
            rs.to_str().unwrap(),
        ])
        .output()
        .expect("run rustc");
    assert!(
        out.status.success(),
        "rustc failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mir_text = fs::read_to_string(&mir).expect("read mir");
    let _ = fs::remove_dir_all(&root);
    let pairs = parse_mir_crate_text(&mir_text).expect("parse mir");
    RvsdgModule {
        name: name.to_owned(),
        functions: pairs.into_iter().map(|(_, f)| f).collect(),
        entry: 0,
    }
}

fn prep(orig_mod: &RvsdgModule, fid: usize) -> Function {
    let budget = InlineBudget {
        max_callee_nodes: 256,
        max_depth: 4,
        max_module_growth: 65536 / 16,
        ..InlineBudget::default()
    };
    let mut work_mod = orig_mod.clone();
    work_mod.entry = fid;
    let _ = inline_pure_dag(&mut work_mod, fid, budget).expect("inline_pure_dag");
    let mut cur = work_mod.functions[fid].clone();
    chordal_ra::apply_pre_ra_collapse(&mut cur, None, None);
    collapse_pure_gammas_and_hoist_bounds(&mut cur);
    let elab = elaborate_function_with_config(&cur, ElabConfig::default()).expect("elaborate");
    if elab.func != cur {
        cur = elab.func;
    }
    chordal_ra::apply_pre_ra_collapse(&mut cur, None, None);
    cur
}

fn mk_instr(op: LoweredOp, class: SelectedClass) -> LoweredInstr {
    LoweredInstr {
        op,
        class,
        source_node: None,
        witness_op: MachineOp::NopMarker,
    }
}

#[test]
fn law1_cosine_vpmaddwd_calibration_d32_break_even_and_vpmulld_counterfactual() {
    let src = r#"
pub fn dot_bytes_i32(v1: &[u8], v2: &[u8]) -> i32 {
    let mut dot = 0;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
    }
    dot
}

pub fn dot_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let mut dot = 0;
    for (a, b) in v1.iter().zip(v2) {
        dot += i32::from(*a) * i32::from(*b);
    }
    dot as f32
}

pub fn euclid_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    -v1.iter()
        .zip(v2)
        .map(|(a, b)| {
            let d = i32::from(*a) - i32::from(*b);
            d * d
        })
        .sum::<i32>() as f32
}

pub fn cosine_bytes(v1: &[u8], v2: &[u8]) -> f32 {
    let (mut d, mut n1, mut n2) = (0, 0, 0);
    for (a, b) in v1.iter().zip(v2) {
        d += i32::from(*a) * i32::from(*b);
        n1 += i32::from(*a) * i32::from(*a);
        n2 += i32::from(*b) * i32::from(*b);
    }
    if n1 == 0 || n2 == 0 {
        return 0.0;
    }
    d as f32 / (n1 as f32 * n2 as f32).sqrt()
}

pub fn xor_popcnt_u8(v1: &[u8], v2: &[u8]) -> usize {
    let mut r = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        r += (b1 ^ b2).count_ones() as usize;
    }
    r
}

pub fn xor_popcnt_u64(v1: &[u64], v2: &[u64]) -> usize {
    let mut r = 0;
    for (&b1, &b2) in v1.iter().zip(v2.iter()) {
        r += (b1 ^ b2).count_ones() as usize;
    }
    r
}
"#;
    let rmod = compile_crate_mir("w12b_qdrant_cutoffs", src);
    let cutoff_of = |name: &str| -> (Function, usize) {
        let fid = rmod
            .functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        let raw = prep(&rmod, fid);
        let factored = factor_post_epilogue(&raw);
        let has_epi = factored.is_some();
        let f = factored.map_or(raw, |x| x.f_int);
        let (b, _, _) = compile_and_classify_native_elf(&f).expect(name);
        let c = compute_hybrid_cutoff_elems(&f, &b.lowered, has_epi);
        (f, c)
    };

    let (_, dot_i32_c) = cutoff_of("dot_bytes_i32");
    let (_, dot_f32_c) = cutoff_of("dot_bytes");
    let (_, euclid_c) = cutoff_of("euclid_bytes");
    let (cos_f_int, cosine_c) = cutoff_of("cosine_bytes");
    let (_, xp_u8_c) = cutoff_of("xor_popcnt_u8");
    let (_, xp_u64_c) = cutoff_of("xor_popcnt_u64");

    assert_eq!(dot_i32_c, 32, "dot_bytes_i32 cutoff={dot_i32_c}");
    assert_eq!(dot_f32_c, 32, "dot_bytes cutoff={dot_f32_c}");
    assert_eq!(euclid_c, 32, "euclid_bytes cutoff={euclid_c}");
    assert!(
        (25..=32).contains(&cosine_c),
        "cosine_bytes cutoff={cosine_c} must enter AVX2 at d=32 while keeping d<=24 scalar"
    );
    assert_eq!(cosine_c, 32);
    assert_eq!(xp_u8_c, 8, "xor_popcnt_u8 cutoff={xp_u8_c}");
    assert_eq!(xp_u64_c, 8, "xor_popcnt_u64 cutoff={xp_u64_c}");

    // Counterfactual: vpmaddwd (has_vpmaddwd=true) strictly undercuts vpmulld (has_vpmaddwd=false)
    // on identical multi-ret tree-hreduce cosine geometry.
    let mk_cos_lf = |use_vpmaddwd: bool| {
        let mut mask = [0u8; 32];
        mask[1] = 0xF0;
        LoweredFunction {
            name: "cosine_bytes".to_owned(),
            profile: ArchProfile::X86_64Avx2,
            primary_class: SelectedClass::VecI32x8,
            reg_map: RegMap::default(),
            blocks: vec![
                LoweredBlock {
                    id: 0,
                    region: 0,
                    instrs: vec![
                        mk_instr(
                            LoweredOp::LoadExtend {
                                dst: PhysReg::vec(0),
                                buf: 0,
                                idx: None,
                                disp: 0,
                                src_ty: ElemTy::U8,
                                dst_ty: ElemTy::U16,
                                lanes: 16,
                            },
                            SelectedClass::VecI16x16,
                        ),
                        mk_instr(
                            LoweredOp::Alu {
                                kind: AluKind::Mul,
                                dst: PhysReg::vec(2),
                                lhs: PhysReg::vec(0),
                                rhs: MachineOperand::Reg(PhysReg::vec(1)),
                                elem_ty: ElemTy::I32,
                            },
                            if use_vpmaddwd {
                                SelectedClass::VecI16x16
                            } else {
                                SelectedClass::VecI32x8
                            },
                        ),
                    ],
                    align16: false,
                    is_loop_header: false,
                },
                LoweredBlock {
                    id: 1,
                    region: 0,
                    instrs: vec![
                        mk_instr(
                            LoweredOp::SimdHReduceSum {
                                dst: PhysReg::gpr(0),
                                src: PhysReg::vec(2),
                                tmp: PhysReg::vec(3),
                                tmp2: PhysReg::vec(4),
                                elem_ty: ElemTy::I32,
                            },
                            SelectedClass::VecI32x8,
                        ),
                        mk_instr(
                            LoweredOp::Shuffle {
                                dst: PhysReg::vec(2),
                                lhs: PhysReg::vec(2),
                                rhs: PhysReg::vec(2),
                                mask,
                                lanes: 8,
                            },
                            SelectedClass::VecI32x8,
                        ),
                        mk_instr(LoweredOp::VZeroUpper, SelectedClass::Scalar64),
                    ],
                    align16: false,
                    is_loop_header: false,
                },
            ],
            scalar_param_regs: Vec::new(),
            scalar_param_tys: Vec::new(),
            buf_count: 2,
            buf_elems: vec![ElemTy::U8, ElemTy::U8],
            buf_lanes: vec![16, 16],
            buf_block_bytes: vec![16, 16],
            buf_readonly: vec![true, true],
            buf_dyn_len: vec![true, true],
            return_tys: vec![ElemTy::I32; 3],
            packed_info: Some(PackedSimdInfo {
                class: SelectedClass::VecI32x8,
                lanes: 16,
                block_bytes: 16,
                is_counted_loop: false,
            }),
            has_theta: true,
        }
    };
    let c_vpmaddwd = compute_hybrid_cutoff_elems(&cos_f_int, &mk_cos_lf(true), true);
    let c_vpmulld = compute_hybrid_cutoff_elems(&cos_f_int, &mk_cos_lf(false), true);
    assert_ne!(c_vpmaddwd, c_vpmulld);
    assert!(
        c_vpmaddwd <= 32 && c_vpmaddwd < c_vpmulld,
        "vpmaddwd={c_vpmaddwd} must be <= 32 and strictly < vpmulld={c_vpmulld}"
    );
}

#[test]
fn law2_16b_xmm_short_floor_and_counterfactual_separation() {
    let src = r#"
static ALPHANUMERIC_CHARSET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

pub fn is_alphanumeric(text: &str) -> bool {
    text.chars().all(|c| ALPHANUMERIC_CHARSET.contains(c))
}

pub fn is_numeric(text: &str) -> bool {
    text.chars().all(|c| ('0'..='9').contains(&c))
}

pub fn is_whitespace_str(s: &str) -> bool {
    s.chars().all(|c| matches!(c, ' ' | '\t' | '\n' | '\r'))
}

pub fn is_snake_case(s: &str) -> bool {
    s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

pub fn utf7_base64_up_to(bytes: &[u8]) -> usize {
    for (i, &byte) in bytes.iter().enumerate() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'+' | b'/' => {}
            _ => return i,
        }
    }
    bytes.len()
}
"#;
    let rmod = compile_crate_mir("w12b_xmm16_cutoffs", src);
    let inspect = |name: &str| -> (u64, usize) {
        let fid = rmod
            .functions
            .iter()
            .position(|f| f.name.ends_with(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        let f = prep(&rmod, fid);
        let vc = compute_0d_dispatch_cost(&f, false, true);
        let (b, _, _) = compile_and_classify_native_elf(&f).expect(name);
        let cutoff = compute_hybrid_cutoff_elems(&f, &b.lowered, false);
        (vc.c0d_scalar, cutoff)
    };

    let (alpha_c0d, alpha_c) = inspect("is_alphanumeric");
    let (_, num_c) = inspect("is_numeric");
    let (_, ws_c) = inspect("is_whitespace_str");
    let (_, snake_c) = inspect("is_snake_case");
    let (_, utf7_c) = inspect("utf7_base64_up_to");

    // Heavy nibble Bool scan stays at 4, while empirical 16B XMM Bool/U64 scans lock at 16
    // (empirically falsifying 8 on Bool 0.49x-0.86x and 32 on U64 0.9575x at len=16).
    assert!(alpha_c0d >= 450 && alpha_c == 4, "alpha={alpha_c}");
    assert_eq!(num_c, 16, "is_numeric 16B XMM floor={num_c}");
    assert_eq!(ws_c, 16, "is_whitespace_str 16B XMM floor={ws_c}");
    assert_eq!(snake_c, 16, "is_snake_case 16B XMM floor={snake_c}");
    assert_eq!(utf7_c, 16, "utf7_base64_up_to 16B XMM floor={utf7_c}");
    assert_ne!(alpha_c, num_c);
    assert_ne!(alpha_c, utf7_c);

    // SplitMix64 counterfactual: decoupled cutoff responds strictly to min_vec_elems and c_call.
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    for _ in 0..64 {
        let vec_w = 16;
        let c_scalar = 450 + (splitmix64(&mut seed) % 300);
        let c_vec = 100 + (splitmix64(&mut seed) % 600);
        let c_call_lo = 19_500;
        let c_call_hi = 25_000;
        let c_madd = hybrid_cutoff_elems_decoupled(c_scalar, c_vec, c_call_lo, 32, vec_w);
        let c_muld = hybrid_cutoff_elems_decoupled(c_scalar, c_vec * 4, c_call_hi, 32, vec_w);
        assert!(c_madd <= c_muld);
        let c_4 = hybrid_cutoff_elems_decoupled(c_scalar, c_vec, 800, 4, 32);
        let c_16 = hybrid_cutoff_elems_decoupled(c_scalar, c_vec, 800, 16, 32);
        assert!(c_4 < c_16);
        assert_ne!(c_4, c_16);
    }
}

#[test]
fn law3_lane_b_file_caps_ascii_no_clamp_and_zero_hardcoding() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let offload_tier = root.join("src/cli/offload_tier.rs");
    let test_file = root.join("tests/v0422_w12b_top5000_short_cutoff_laws.rs");

    let ot_bytes = fs::metadata(&offload_tier)
        .expect("stat offload_tier")
        .len();
    assert!(
        ot_bytes < 40_000,
        "offload_tier.rs={ot_bytes} B must stay < 40,000 B"
    );

    for path in [&offload_tier, &test_file] {
        let txt = fs::read_to_string(path).expect("read file");
        assert!(txt.is_ascii(), "non-ASCII byte in {}", path.display());
        assert!(
            !txt.contains(concat!(".cla", "mp(")),
            "forbidden clamp in {}",
            path.display()
        );
        assert!(
            !txt.contains(concat!("#[ig", "nore")),
            "forbidden ignore attr in {}",
            path.display()
        );
    }

    let ot_txt = fs::read_to_string(&offload_tier).expect("read offload_tier");
    let ot_code: String = ot_txt
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
        .to_ascii_lowercase();
    let forbidden_names = [
        "qdrant",
        "qrcodegen",
        "binfarce",
        "structmeta",
        "ureq",
        "charset",
        "is_numeric",
        "is_alphanumeric",
        "is_snake_case",
        "is_whitespace",
        "is_symbol_like",
        "utf7_base64",
        "find_crlf",
        "cosine_similarity",
        "dot_similarity",
        "euclid_similarity",
        "xor_popcnt",
    ];
    for needle in forbidden_names {
        assert!(
            !ot_code.contains(needle),
            "crate/fn hardcoding `{needle}` found in src/cli/offload_tier.rs"
        );
    }
}
