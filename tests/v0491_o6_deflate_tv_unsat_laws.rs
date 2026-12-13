#![forbid(unsafe_code)]

//! Gate `G-O6` (`v0.4.9.1` Cone O_6): Bounded-loop cut-point Z3 `UNSAT` byte-level
//! translation validation for `--whole-module --tv` on `deflate_crc_pass` (`< 5,000 ms`),
//! plus non-vacuous `GOOD vs. SIN` counterfactual `.text` mutation and `1 ms` timeout laws.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use zero::cli::archive::{EmitArchiveConfig, WholeModuleArchiveConfig, emit_whole_module_archive};
use zero::cli::offload_tier::compile_and_classify_native_elf;
use zero::cli::{CertifiedArtifact, CertifiedFunctionBundle, verify_x86_bundle_bytes};
use zero::fe::{
    compile_source_via_rustc_mir_permissive, parse_domain_annotations, parse_mir_module_permissive,
};
use zero::ir::{Function, NodeId, Op, RegionKind, RvsdgModule};
use zero::opt::aegraph_elab::{ElabConfig, elaborate_function_with_config};
use zero::opt::scc_inline::{InlineBudget, inline_pure_dag};
use zero::tv::{TvVerdict, verify_emitted_kernel_bytes};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

const ARCHIVE_TV_MS: u64 = 2_500;

const DEFLATE_CRC_SRC: &str = r#"
pub fn adler_step(state: u32, byte: u8) -> u32 {
    let s1 = ((state & 65535u32) + (byte as u32)) % 65521u32;
    let s2 = ((state >> 16u32) + s1) % 65521u32;
    (s2 << 16u32) | s1
}

pub fn mix_crc(crc: u32, byte: u8) -> u32 {
    let poly = 0x82F6_3B78u32;
    let mut c = crc ^ (byte as u32);
    let m0 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m0);
    let m1 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m1);
    let m2 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m2);
    let m3 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m3);
    let m4 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m4);
    let m5 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m5);
    let m6 = 0u32.wrapping_sub(c & 1u32);
    c = (c >> 1u32) ^ (poly & m6);
    let m7 = 0u32.wrapping_sub(c & 1u32);
    (c >> 1u32) ^ (poly & m7)
}

pub fn pack_lz_token(is_match: u32, val: u32, dist: u32) -> u32 {
    ((is_match & 1u32) << 31u32) | ((val & 32767u32) << 16u32) | (dist & 65535u32)
}

pub fn xor_fold(adler: u32, crc: u32, tok: u32) -> u8 {
    let tag = tok >> 31u32;
    let payload = (tok >> 16u32) & 32767u32;
    let dist = tok & 65535u32;
    let mixed = adler ^ crc ^ payload.wrapping_mul(0x9E37u32) ^ dist ^ tag;
    let folded = mixed ^ (mixed >> 8u32) ^ (mixed >> 16u32) ^ (mixed >> 24u32);
    (folded & 255u32) as u8
}

/// @zero
/// @domain n: 0..=4096
pub fn deflate_crc_pass(src: &[u8], dst: &mut [u8], n: usize, init_crc: u32) -> u32 {
    let mut limit = n;
    if src.len() < limit {
        limit = src.len();
    }
    if dst.len() < limit {
        limit = dst.len();
    }
    let mut adler = 1u32;
    let mut crc = init_crc;
    for i in 0..limit {
        let b = src[i];
        adler = adler_step(adler, b);
        crc = mix_crc(crc, b);
        let is_match = if (b & 3u8) == 0u8 { 1u32 } else { 0u32 };
        let val = (b as u32) + ((i as u32) & 255u32);
        let dist = (i as u32) & 65535u32;
        let tok = pack_lz_token(is_match, val, dist);
        dst[i] = xor_fold(adler, crc, tok);
    }
    adler ^ crc
}
"#;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zero_v0491_o6_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn split_mir_fn_chunks(mir_text: &str) -> Vec<String> {
    let lines: Vec<&str> = mir_text.lines().collect();
    let mut chunks = Vec::new();
    let mut allocs = String::new();
    let mut i = 0usize;
    let mut skip_ctfe = false;
    let brace_end = |start: usize| -> usize {
        let mut depth = 0isize;
        let mut seen = false;
        let mut k = start;
        while k < lines.len() {
            for b in lines[k].bytes() {
                if b == b'{' {
                    depth += 1;
                    seen = true;
                } else if b == b'}' {
                    depth -= 1;
                }
            }
            k += 1;
            if seen && depth <= 0 {
                break;
            }
        }
        k
    };
    while i < lines.len() {
        let t = lines[i].trim();
        if t == "// MIR FOR CTFE" {
            skip_ctfe = true;
            i += 1;
        } else if lines[i].starts_with("const ") && t.ends_with('{') {
            skip_ctfe = false;
            i = brace_end(i);
        } else if t.starts_with("fn ") {
            let ed = brace_end(i);
            if !skip_ctfe {
                chunks.push(lines[i..ed].join("\n"));
            }
            skip_ctfe = false;
            i = ed;
        } else if t.starts_with("alloc") {
            let mut j = i + 1;
            while j < lines.len() && lines[j].starts_with([' ', '\t']) {
                j += 1;
            }
            for l in &lines[i..j] {
                allocs.push_str(l);
                allocs.push('\n');
            }
            skip_ctfe = false;
            i = j;
        } else {
            if !t.is_empty() && !t.starts_with("//") {
                skip_ctfe = false;
            }
            i += 1;
        }
    }
    if !allocs.is_empty() {
        for c in &mut chunks {
            c.push('\n');
            c.push_str(&allocs);
        }
    }
    chunks
}

fn remap_op_ids(op: &mut Op, remap: impl Fn(NodeId) -> NodeId) {
    match op {
        Op::RegionArg { .. }
        | Op::ConstInt(_)
        | Op::ConstF32(_)
        | Op::ConstF64(_)
        | Op::MemInit
        | Op::BufPtr(_)
        | Op::SliceLen(_) => {}
        Op::Gamma { pred, inputs, .. } => {
            *pred = remap(*pred);
            for x in inputs {
                *x = remap(*x);
            }
        }
        Op::Theta { inputs, .. } => {
            for x in inputs {
                *x = remap(*x);
            }
        }
        Op::Project { owner, .. } => *owner = remap(*owner),
        Op::Alloc { mem, len, .. } => {
            *mem = remap(*mem);
            *len = remap(*len);
        }
        Op::Free { mem, .. } | Op::CheckGen { mem, .. } => *mem = remap(*mem),
        Op::Init { mem, idx, .. } | Op::Load { mem, idx, .. } => {
            *mem = remap(*mem);
            *idx = remap(*idx);
        }
        Op::Store { mem, idx, val, .. } => {
            *mem = remap(*mem);
            *idx = remap(*idx);
            *val = remap(*val);
        }
        Op::BoundsCheck { idx, len } => {
            *idx = remap(*idx);
            *len = remap(*len);
        }
        Op::SafetyAssert { mem, cond, .. } => {
            *mem = remap(*mem);
            *cond = remap(*cond);
        }
        Op::HostEffect { mem, args, .. } => {
            *mem = remap(*mem);
            for x in args {
                *x = remap(*x);
            }
        }
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Div(a, b)
        | Op::Rem(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Ushr(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Cmp(_, a, b)
        | Op::Min(a, b)
        | Op::Max(a, b)
        | Op::Shuffle { lhs: a, rhs: b, .. }
        | Op::NarrowPack { lhs: a, rhs: b, .. } => {
            *a = remap(*a);
            *b = remap(*b);
        }
        Op::BitNot(a)
        | Op::Neg(a)
        | Op::Popcnt(a)
        | Op::Tzcnt(a)
        | Op::Lzcnt(a)
        | Op::Cast { val: a, .. }
        | Op::Abs(a)
        | Op::FSqrt(a)
        | Op::Broadcast { val: a, .. }
        | Op::BarrettDiv { val: a, .. }
        | Op::MersenneRem { val: a, .. } => *a = remap(*a),
        Op::Select { cond, t_val, f_val } => {
            *cond = remap(*cond);
            *t_val = remap(*t_val);
            *f_val = remap(*f_val);
        }
        Op::Fma(a, b, c) => {
            *a = remap(*a);
            *b = remap(*b);
            *c = remap(*c);
        }
    }
}

fn prune_unscheduled_nodes(func: &mut Function) {
    let mut live = vec![false; func.nodes.len()];
    for r in &func.regions {
        for &id in r.arguments.iter().chain(&r.nodes) {
            if let Some(s) = live.get_mut(id) {
                *s = true;
            }
        }
    }
    if live.iter().all(|&b| b) {
        return;
    }
    let mut map = vec![None; func.nodes.len()];
    let mut new_nodes = Vec::with_capacity(func.nodes.len());
    for (old, node) in func.nodes.iter().enumerate() {
        if live[old] {
            let nid = new_nodes.len();
            map[old] = Some(nid);
            let mut cloned = node.clone();
            cloned.id = nid;
            new_nodes.push(cloned);
        }
    }
    let remap = |id: NodeId| map.get(id).copied().flatten().unwrap_or(id);
    for n in &mut new_nodes {
        remap_op_ids(&mut n.op, remap);
    }
    for r in &mut func.regions {
        match &mut r.kind {
            RegionKind::GammaBranch { gamma_node, .. } => *gamma_node = remap(*gamma_node),
            RegionKind::ThetaBody { theta_node } => *theta_node = remap(*theta_node),
            RegionKind::Root => {}
        }
        for id in r
            .arguments
            .iter_mut()
            .chain(&mut r.nodes)
            .chain(&mut r.results)
        {
            *id = remap(*id);
        }
        if !r.proof_guards.is_empty() {
            r.proof_guards = std::mem::take(&mut r.proof_guards)
                .into_iter()
                .filter_map(|(k, v)| Some((map.get(k).copied()??, map.get(v).copied()??)))
                .collect();
        }
    }
    func.nodes = new_nodes;
}

fn compile_deflate_crc_bundle() -> CertifiedFunctionBundle {
    let tmp = TempDir::new("bundle");
    let rs_path = tmp.path().join("kernels.rs");
    let mir_path = tmp.path().join("kernels.mir");
    fs::write(&rs_path, DEFLATE_CRC_SRC).expect("write kernels.rs");
    let out = Command::new("rustc")
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            "zero_o6_deflate_crc",
            "--edition",
            "2024",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-A",
            "warnings",
        ])
        .arg("-o")
        .arg(&mir_path)
        .arg(&rs_path)
        .output()
        .expect("spawn rustc");
    assert!(
        out.status.success(),
        "rustc --emit=mir failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mir_text = fs::read_to_string(&mir_path).expect("read kernels.mir");
    let domains = parse_domain_annotations(DEFLATE_CRC_SRC);
    let mut fns: Vec<Function> = Vec::new();
    for chunk in &split_mir_fn_chunks(&mir_text) {
        let m = parse_mir_module_permissive(chunk).expect("parse MIR chunk");
        for mut f in m.functions {
            if let Some(dmap) = domains.get(&f.name) {
                for p in &mut f.params {
                    if let Some(dom) = dmap.get(&p.name) {
                        p.domain = p.ty.natural_domain().meet(*dom);
                    }
                }
            }
            fns.push(f);
        }
    }
    if fns.is_empty() {
        let m = compile_source_via_rustc_mir_permissive("deflate_crc", DEFLATE_CRC_SRC)
            .expect("fallback MIR compile");
        fns = m.functions;
    }
    fns.iter_mut().for_each(prune_unscheduled_nodes);
    let entry = fns
        .iter()
        .position(|f| f.name == "deflate_crc_pass")
        .expect("deflate_crc_pass in module");
    let mut module = RvsdgModule {
        name: "deflate_crc_pass".to_owned(),
        functions: fns,
        entry,
    };
    let witness = inline_pure_dag(&mut module, entry, InlineBudget::default())
        .expect("inline_pure_dag on deflate_crc_pass");
    assert_eq!(witness.calls_eliminated, 4);
    let elab = elaborate_function_with_config(&module.functions[entry], ElabConfig::default())
        .expect("elaborate_function_with_config");
    let (bundle, _elf, _assess) =
        compile_and_classify_native_elf(&elab.func).expect("compile_and_classify_native_elf");
    bundle
}

#[test]
fn law1_deflate_crc_whole_module_tv_proves_unsat_under_5s() {
    let tmp = TempDir::new("law1");
    let src_path = tmp.path().join("kernels.rs");
    let out_dir = tmp.path().join("out");
    fs::write(&src_path, DEFLATE_CRC_SRC).expect("write kernels.rs");

    let cfg = WholeModuleArchiveConfig::from_base(EmitArchiveConfig {
        src: src_path,
        out_dir,
        lib_name: "deflate_crc_o6".to_owned(),
        verify_tv: true,
        cargo_directives: false,
        fn_filter: Vec::new(),
    });

    let t0 = Instant::now();
    let rep = emit_whole_module_archive(&cfg).expect("deflate_crc --whole-module --tv must pass");
    let elapsed_ms = t0.elapsed().as_millis();

    assert!(
        elapsed_ms < 5_000,
        "deflate_crc --whole-module --tv exceeded 5,000ms wall cap: {elapsed_ms}ms"
    );
    assert_eq!(rep.calls_eliminated, 4);
    assert_eq!(rep.bundle.kernels.len(), 1);
    assert_eq!(rep.bundle.kernels[0].fn_name, "deflate_crc_pass");
    assert_eq!(
        rep.bundle.kernels[0].byte_tv_domain,
        "z3_qf_bv_emitted_bytes_unsat"
    );
    assert!(rep.bundle.kernels[0].z3_ms.is_some());
}

#[test]
fn law2_deflate_crc_single_byte_text_mutation_returns_counterexample() {
    let mut clean_bundle = compile_deflate_crc_bundle();
    let clean_tv = verify_x86_bundle_bytes(&mut clean_bundle, ARCHIVE_TV_MS);
    assert!(
        clean_tv.is_ok(),
        "clean deflate_crc_pass bundle must prove UNSAT: {clean_tv:?}"
    );

    let compiled = match &clean_bundle.artifact {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => c,
        other => panic!("expected X86 artifact, got {other:?}"),
    };
    let code_len = compiled
        .witness
        .layout
        .code_len
        .min(compiled.code_bytes.len());
    let mut mutated = compiled.code_bytes[..code_len].to_vec();

    // Flip 1 byte in the CRC32C polynomial immediate (0x82F6_3B78). Note that
    // flipping bit 0 of the 65521 Adler modulus -> 65520 is bounded-TV invariant
    // for <= 8 bytes because s1 <= 2041 and s2 <= 9188 (< 65520).
    let poly_le = 0x82F6_3B78u32.to_le_bytes();
    let site = mutated
        .windows(4)
        .position(|w| w == poly_le)
        .expect("0x82F6_3B78 CRC polynomial immediate present in .text");
    mutated[site] ^= 0x01;

    let mut_report = verify_emitted_kernel_bytes(
        &clean_bundle.opt.optimized.func,
        &compiled.witness,
        &mutated,
        None,
        ARCHIVE_TV_MS,
    )
    .expect("mutated .text should decode and reach Z3");

    let mutated_ok = matches!(mut_report.verdict, TvVerdict::ProvenEquivalent);
    assert_ne!(
        clean_tv.is_ok(),
        mutated_ok,
        "GOOD vs. SIN violated: clean vs 1-byte mutated .text agreed"
    );
    assert!(
        matches!(mut_report.verdict, TvVerdict::Counterexample(_)),
        "expected TvVerdict::Counterexample on 1-byte .text flip, got {:?}",
        mut_report.verdict
    );
}

#[test]
fn law3_deflate_crc_forced_1ms_timeout_fails_closed_without_hanging() {
    let clean_bundle = compile_deflate_crc_bundle();

    let mut ok_bundle = clean_bundle.clone();
    let clean_res = verify_x86_bundle_bytes(&mut ok_bundle, ARCHIVE_TV_MS);
    assert!(clean_res.is_ok(), "clean TV must pass: {clean_res:?}");

    let mut timeout_bundle = clean_bundle;
    let t0 = Instant::now();
    let timeout_res = verify_x86_bundle_bytes(&mut timeout_bundle, 1);
    let elapsed_ms = t0.elapsed().as_millis();

    assert_ne!(
        clean_res.is_ok(),
        timeout_res.is_ok(),
        "GOOD vs. SIN violated: 1ms forced timeout must fail closed"
    );
    assert!(
        timeout_res.is_err(),
        "1ms forced Z3 timeout must fail closed: {timeout_res:?}"
    );
    assert!(
        elapsed_ms < 2_000,
        "1ms forced Z3 timeout hung for {elapsed_ms}ms"
    );
}
