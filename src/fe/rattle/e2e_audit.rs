// Copyright 2026 BlindLabs
//! End-to-end Rattle `.rt` and Agda->Rattle->AGX proof, lint, and parity auditor.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::asm::agx::device::{AgxDevice, AgxDispatchConfig};
use crate::asm::agx::device_mem::AgxBuffer;
use crate::asm::agx::eval::{AGX_DEFAULT_FUEL, AgxMachine};
use crate::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x_opt;
use crate::asm::agx::grid_verify::{
    AGX_GRID_DEFAULT_SEED, gpu_sr_for_param_name, verify_agx_grid_full,
};
use crate::asm::agx::{
    compile_rvsdg_to_agx_g14x, eval_agx_g14x, splitmix64_next, verify_agx_single_axiom_parity,
};
use crate::audit::scanner::mask_rust_source;
use crate::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes,
};
use crate::fe::agda::emit_rattle_grid::{emit_module_to_rattle, is_grid_rvsdg_fn};
use crate::fe::agda::{AgdaCheckOptions, check_agda_path, lower_agda_file_to_rvsdg};
use crate::ir::host_effect::is_gpu_intrinsic_tag;
use crate::ir::util::sha256_hex;
use crate::ir::{ArchProfile, Function, Op, RvsdgModule};
use crate::tv::smt2::TvVerdict;

use super::lint_nd::lint_rattle_nd_source;
use super::parse::{rewrite_rattle_source, stage_rattle_source_in};
use super::{default_rattle_stage_dir, is_rattle_file};

/// Per-function proof and audit receipt produced for a `.rt` or `.agda` kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleFnProof {
    pub fn_name: String,
    pub target: String,
    pub proof_tier: String,
    pub z3_icf: bool,
    pub parity_lanes: usize,
    pub peak_live_gprs: u8,
    pub code_bytes: usize,
    pub msl_bytes: usize,
    pub spills: usize,
    pub zicf_sha256: String,
}

/// Complete E2E audit receipt for one `.rt` Rattle source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleE2eReport {
    pub path: PathBuf,
    pub dialect_verified: bool,
    pub unsafe_count: usize,
    pub lint_findings: usize,
    pub lint_messages: Vec<String>,
    pub fn_proofs: Vec<RattleFnProof>,
    pub errors: Vec<String>,
}

impl RattleE2eReport {
    /// Returns `true` iff dialect, zero-unsafe, zero-lint, zero-error, and non-empty proofs hold.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.dialect_verified
            && self.unsafe_count == 0
            && self.lint_findings == 0
            && self.errors.is_empty()
            && !self.fn_proofs.is_empty()
    }
}

/// Commutation receipt verifying Agda -> RVSDG -> AGX matches Agda -> Rattle -> RVSDG -> AGX.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleAgdaCommuteReport {
    pub agda_path: PathBuf,
    pub agda_verified: bool,
    pub emitted_rattle_src: String,
    pub fn_proofs: Vec<RattleFnProof>,
    pub parity_lanes: usize,
    pub errors: Vec<String>,
}

impl RattleAgdaCommuteReport {
    /// Returns `true` iff Agda verified, zero errors occurred, and proofs are non-empty.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.agda_verified && self.errors.is_empty() && !self.fn_proofs.is_empty()
    }
}

/// Returns `true` iff `func` uses any `0xA600..=0xA6FF` GPU intrinsic or G14X SR param name.
#[must_use]
pub fn uses_gpu_hardware(func: &Function) -> bool {
    func.params
        .iter()
        .any(|p| gpu_sr_for_param_name(&p.name).is_some())
        || func.nodes.iter().any(|n| {
            matches!(n.op, Op::HostEffect { op_tag, .. } if is_gpu_intrinsic_tag(op_tag))
        })
}

/// Returns `true` iff any function in `module` uses GPU hardware intrinsics or SR parameters.
#[must_use]
pub fn module_uses_gpu_hardware(module: &RvsdgModule) -> bool {
    module.functions.iter().any(uses_gpu_hardware)
}

fn count_unsafe_tokens(raw_bytes: &[u8]) -> usize {
    let m = mask_rust_source(raw_bytes);
    let (mut n, mut i) = (0usize, 0usize);
    while i < m.len() {
        if m[i].is_ascii_alphabetic() || m[i] == b'_' {
            let s = i;
            i += 1;
            while i < m.len() && (m[i].is_ascii_alphanumeric() || m[i] == b'_') { i += 1; }
            if &m[s..i] == b"unsafe" { n += 1; }
        } else {
            i += 1;
        }
    }
    n
}

fn mk_gpu_proof(name: &str, tier: &str, z3: bool, lanes: usize, gprs: u8, code: usize, msl: usize, sha: String) -> RattleFnProof {
    RattleFnProof {
        fn_name: name.to_owned(), target: "agx".to_owned(), proof_tier: tier.to_owned(),
        z3_icf: z3, parity_lanes: lanes, peak_live_gprs: gprs, code_bytes: code, msl_bytes: msl,
        spills: 0, zicf_sha256: sha,
    }
}

fn verify_gpu_fn(f: &Function, raw: &[u8], z3: bool) -> Result<RattleFnProof, String> {
    let (art, _) = compile_grid_rvsdg_to_agx_g14x_opt(f, false)?;
    check_grid_gpr_cap(&f.name, art.peak_live_gprs)?;
    let rec = verify_agx_grid_full(f, &art, raw, AGX_GRID_DEFAULT_SEED, z3)?;
    if z3 && !rec.z3_icf { return Err(format!("{}: Z3 raw-byte ICF false", f.name)); }
    if rec.parity_lanes < 64 { return Err(format!("{}: parity_lanes {} < 64", f.name, rec.parity_lanes)); }
    Ok(mk_gpu_proof(&f.name, rec.proof_tier(), rec.z3_icf, rec.parity_lanes, art.peak_live_gprs, art.agx_code.len(), art.msl.len(), rec.zicf_sha256_hex()))
}

fn verify_cpu_fn(f: &Function, z3: bool) -> Result<RattleFnProof, String> {
    let mut b = compile_and_verify_function(f, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
    let spills = b.opt.reg_map.spills;
    if spills > 0 { return Err(format!("{}: spilled {spills} slot(s)", f.name)); }
    let z3_icf = if z3 {
        let rep = verify_x86_bundle_bytes(&mut b, 15_000)?;
        if !matches!(rep.verdict, TvVerdict::ProvenEquivalent) {
            return Err(format!("{}: Z3 x86-64 TV {:?}", f.name, rep.verdict));
        }
        true
    } else { false };
    let (code_bytes, code_slice): (usize, &[u8]) = match &b.artifact {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => (c.witness.layout.code_len, c.code_bytes.as_slice()),
        _ => (0, &[]),
    };
    Ok(RattleFnProof {
        fn_name: f.name.clone(), target: "x86_64".to_owned(),
        proof_tier: b.proof.trust_boundary.proof_tier.as_str().to_owned(),
        z3_icf, parity_lanes: 0, peak_live_gprs: 0, code_bytes, msl_bytes: 0, spills,
        zicf_sha256: sha256_hex(code_slice),
    })
}

/// Stages, lints, checks `#![dialect(Rust)]` and zero-`unsafe`, strictly parses, and
/// formally proves every function in a single `.rt` Rattle source file.
pub fn prove_and_audit_rattle_file(path: &Path, verify_z3: bool) -> Result<RattleE2eReport, String> {
    let raw_bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let staged = stage_rattle_source_in(path, &default_rattle_stage_dir())
        .map_err(|e| format!("stage {}: {e}", path.display()))?;
    let staged_src = fs::read_to_string(&staged.staged_path)
        .map_err(|e| format!("read staged {}: {e}", staged.staged_path.display()))?;
    let mut errors = Vec::new();
    let dialect_verified = staged.directive_stripped;
    if !dialect_verified { errors.push(format!("{}: missing `#![dialect(Rust)]` on line 1", path.display())); }
    let unsafe_count = count_unsafe_tokens(&raw_bytes);
    if unsafe_count > 0 { errors.push(format!("{}: forbidden `unsafe` count={unsafe_count}", path.display())); }
    let findings = lint_rattle_nd_source(&path.to_string_lossy(), &staged_src);
    let lint_findings = findings.len();
    let lint_messages: Vec<String> = findings.iter()
        .map(|f| format!("{}:{} [{}] {}", f.line, f.fn_name, f.rule.code(), f.summary)).collect();
    let mut fn_proofs = Vec::new();
    match crate::fe::parse_rust_module(&staged_src) {
        Ok(module) => {
            if let Err(e) = module.validate() { errors.push(format!("RVSDG validate: {e}")); }
            else {
                for f in &module.functions {
                    let res = if uses_gpu_hardware(f) { verify_gpu_fn(f, &raw_bytes, verify_z3) } else { verify_cpu_fn(f, verify_z3) };
                    match res { Ok(p) => fn_proofs.push(p), Err(e) => errors.push(e) }
                }
            }
        }
        Err(e) => errors.push(format!("strict parse: {e}")),
    }
    Ok(RattleE2eReport {
        path: path.to_path_buf(), dialect_verified, unsafe_count, lint_findings, lint_messages, fn_proofs, errors,
    })
}

fn collect_rt_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut paths = Vec::new();
    for ent in fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))? {
        let p = ent.map_err(|e| format!("dir entry {}: {e}", dir.display()))?.path();
        if p.is_dir() {
            let ns = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !ns.starts_with('.') && !matches!(ns, "target" | "node_modules") { paths.push(p); }
        } else if is_rattle_file(&p) {
            paths.push(p);
        }
    }
    paths.sort();
    for p in paths { if p.is_dir() { collect_rt_files(&p, out)?; } else { out.push(p); } }
    Ok(())
}

/// Proves and audits one `.rt` file or deterministically walks every `.rt` file in a directory.
pub fn prove_and_audit_rattle_path(path: &Path, verify_z3: bool) -> Result<Vec<RattleE2eReport>, String> {
    if path.is_file() { return Ok(vec![prove_and_audit_rattle_file(path, verify_z3)?]); }
    if !path.is_dir() { return Err(format!("rattle path missing: {}", path.display())); }
    let mut files = Vec::new();
    collect_rt_files(path, &mut files)?;
    if files.is_empty() { return Err(format!("no `.rt` files under {}", path.display())); }
    files.into_iter().map(|f| prove_and_audit_rattle_file(&f, verify_z3)).collect()
}

fn check_grid_gpr_cap(name: &str, gprs: u8) -> Result<(), String> {
    if gprs > 30 {
        return Err(format!("{name}: peak_live_gprs {gprs} > 30"));
    }
    Ok(())
}

fn verify_grid_commute_pair(
    f_a: &Function, f_b: &Function, art_a: crate::asm::agx::CompiledAgxGridArtifact,
    raw_agda: &[u8], rt_src: &[u8], verify_z3: bool,
) -> Result<RattleFnProof, String> {
    if f_a.bufs.len() != f_b.bufs.len() { return Err(format!("{}: buf count mismatch", f_a.name)); }
    let (art_b, _) = compile_grid_rvsdg_to_agx_g14x_opt(f_b, false)?;
    check_grid_gpr_cap(&f_a.name, art_a.peak_live_gprs)?;
    check_grid_gpr_cap(&f_b.name, art_b.peak_live_gprs)?;
    let rec_a = verify_agx_grid_full(f_a, &art_a, raw_agda, AGX_GRID_DEFAULT_SEED, verify_z3)?;
    let rec_b = verify_agx_grid_full(f_b, &art_b, rt_src, AGX_GRID_DEFAULT_SEED, verify_z3)?;
    if verify_z3 && (!rec_a.z3_icf || !rec_b.z3_icf) { return Err(format!("{}: Z3 grid ICF failed", f_a.name)); }
    if rec_a.parity_lanes < 64 || rec_b.parity_lanes < 64 {
        return Err(format!("{}: parity_lanes < 64 ({}, {})", f_a.name, rec_a.parity_lanes, rec_b.parity_lanes));
    }
    if !f_a.bufs.is_empty() {
        let uses_tg = f_a.nodes.iter().any(|n| matches!(n.op, Op::HostEffect { op_tag, .. } if (0xA620..=0xA624).contains(&op_tag) || (0xA638..=0xA63B).contains(&op_tag)));
        let (mut rng, mut dev_a, mut dev_b) = (AGX_GRID_DEFAULT_SEED, AgxDevice::new(), AgxDevice::new());
        for b in &f_a.bufs {
            let vals: Vec<u32> = (0..64).map(|_| {
                let r = splitmix64_next(&mut rng);
                if b.elem_ty.is_float() { (((r & 0xFF) as f32) * 0.0625 + 0.5).to_bits() } else { (r & 0x3FFF) as u32 }
            }).collect();
            let ab = AgxBuffer::from_u32(&vals);
            dev_a.bind_buffer(b.id, ab.clone());
            dev_b.bind_buffer(b.id, ab);
        }
        let u = vec![64u32; art_a.uniform_params.len().max(art_b.uniform_params.len()).max(f_a.bufs.len())];
        dev_a.set_uniforms(&u)?; dev_b.set_uniforms(&u)?;
        let cfg = AgxDispatchConfig::threadgroups([2, 1, 1], [32, 1, 1], if uses_tg { 4096 } else { 0 });
        dev_a.dispatch_binarch(&art_a.binarch_bytes, cfg)?; dev_b.dispatch_binarch(&art_b.binarch_bytes, cfg)?;
        for b in &f_a.bufs {
            if dev_a.buffer(b.id).map(|x| &x.bytes) != dev_b.buffer(b.id).map(|x| &x.bytes) {
                return Err(format!("{}: 64-lane buf{} mismatch", f_a.name, b.id));
            }
        }
    } else {
        let mut rng = AGX_GRID_DEFAULT_SEED;
        for lane in 0..64u32 {
            let mut umap: BTreeMap<&str, u32> = BTreeMap::new();
            for un in &art_a.uniform_params {
                let is_f = f_a.params.iter().find(|p| &p.name == un).is_some_and(|p| p.ty.is_float());
                let mag = ((splitmix64_next(&mut rng) & 31) + 1) as u32;
                umap.insert(un.as_str(), if is_f { ((mag as f32) * 0.25).to_bits() } else { mag });
            }
            let (mut ma, mut mb) = (AgxMachine::new(0, lane), AgxMachine::new(0, lane));
            for (s, un) in art_a.uniform_params.iter().enumerate() { if s < ma.uniforms.len() { ma.uniforms[s] = umap[un.as_str()]; } }
            for (s, un) in art_b.uniform_params.iter().enumerate() {
                if s < mb.uniforms.len() { mb.uniforms[s] = *umap.get(un.as_str()).ok_or_else(|| format!("{}: missing `{un}`", f_b.name))?; }
            }
            ma.run(&art_a.agx_code, AGX_DEFAULT_FUEL)?; mb.run(&art_b.agx_code, AGX_DEFAULT_FUEL)?;
            if ma.r[0][0] != mb.r[0][0] {
                return Err(format!("{}: bufferless lane={lane} mismatch 0x{:08x}!=0x{:08x}", f_a.name, ma.r[0][0], mb.r[0][0]));
            }
        }
    }
    Ok(mk_gpu_proof(&f_a.name, rec_b.proof_tier(), rec_a.z3_icf && rec_b.z3_icf, rec_a.parity_lanes.min(rec_b.parity_lanes), art_a.peak_live_gprs.max(art_b.peak_live_gprs), art_b.agx_code.len(), art_b.msl.len(), rec_b.zicf_sha256_hex()))
}

fn verify_scalar_commute_pair(
    f_a: &Function, f_b: &Function, art_a: crate::asm::agx::CompiledAgxArtifact,
    rt_src: &[u8], verify_z3: bool,
) -> Result<RattleFnProof, String> {
    let art_b = compile_rvsdg_to_agx_g14x(f_b, rt_src, verify_z3)?;
    let (mut rng, arity) = (0xA614_0000_0000_0005u64, f_a.params.len());
    let samples: Vec<Vec<u32>> = (0..32usize).map(|idx| (0..arity).map(|_| match idx {
        0 => 0, 1 => 1, 2 => u32::MAX, _ => splitmix64_next(&mut rng) as u32,
    }).collect()).collect();
    verify_agx_single_axiom_parity(f_a, &art_a.agx_code, &art_a.zmtl_bytes, &samples)?;
    verify_agx_single_axiom_parity(f_b, &art_b.agx_code, &art_b.zmtl_bytes, &samples)?;
    for (idx, row) in samples.iter().enumerate() {
        let (va, vb) = (eval_agx_g14x(&art_a.agx_code, row)?, eval_agx_g14x(&art_b.agx_code, row)?);
        if va != vb { return Err(format!("{}: scalar mismatch[{idx}] {va}!={vb}", f_a.name)); }
    }
    let tier = if verify_z3 { "zmtl_z3_icf" } else { "zmtl_parity" };
    Ok(mk_gpu_proof(&f_a.name, tier, art_a.z3_certified && art_b.z3_certified, samples.len(), 0, art_b.agx_code.len(), art_b.msl.len(), sha256_hex(&art_b.agx_code)))
}

enum PrecompiledPathA {
    Grid(crate::asm::agx::CompiledAgxGridArtifact),
    Scalar(crate::asm::agx::CompiledAgxArtifact),
}

fn empty_commute(agda_path: &Path, agda_verified: bool, err: String) -> RattleAgdaCommuteReport {
    RattleAgdaCommuteReport {
        agda_path: agda_path.to_path_buf(), agda_verified, emitted_rattle_src: String::new(),
        fn_proofs: Vec::new(), parity_lanes: 0, errors: vec![err],
    }
}

/// Checks an `.agda` file, emits strict `#![dialect(Rust)]` `.rt`, re-parses it,
/// and proves Path A (`Agda -> AGX`) equals Path B (`Agda -> Rattle -> AGX`).
pub fn prove_and_audit_agda_rattle_commute(agda_path: &Path, verify_z3: bool) -> Result<RattleAgdaCommuteReport, String> {
    let raw_agda = fs::read(agda_path).map_err(|e| format!("read {}: {e}", agda_path.display()))?;
    let (agda_sha, opts) = (sha256_hex(&raw_agda), AgdaCheckOptions::default());
    if let Err(e) = check_agda_path(agda_path, &opts) {
        return Ok(empty_commute(agda_path, false, format!("agda check failed: {e}")));
    }
    let (agda_mod, _) = lower_agda_file_to_rvsdg(agda_path, None, &opts)?;
    if agda_mod.functions.is_empty() {
        return Ok(empty_commute(agda_path, true, "agda module contains zero lowerable functions".to_owned()));
    }
    let (mut path_a_arts, mut combined_agx) = (Vec::with_capacity(agda_mod.functions.len()), Vec::new());
    for f_a in &agda_mod.functions {
        if is_grid_rvsdg_fn(f_a) || uses_gpu_hardware(f_a) {
            let (art, _) = compile_grid_rvsdg_to_agx_g14x_opt(f_a, false)?;
            combined_agx.extend_from_slice(&art.agx_code);
            path_a_arts.push(PrecompiledPathA::Grid(art));
        } else {
            let art = compile_rvsdg_to_agx_g14x(f_a, &raw_agda, verify_z3)?;
            combined_agx.extend_from_slice(&art.agx_code);
            path_a_arts.push(PrecompiledPathA::Scalar(art));
        }
    }
    let emitted_rattle_src = emit_module_to_rattle(&agda_mod, &agda_sha, &sha256_hex(&combined_agx))?;
    let mut errors = Vec::new();
    let unsafe_n = count_unsafe_tokens(emitted_rattle_src.as_bytes());
    if unsafe_n > 0 { errors.push(format!("emitted .rt unsafe count={unsafe_n}")); }
    let (lint_src, _) = rewrite_rattle_source(&emitted_rattle_src);
    let rt_lint_path = agda_path.with_extension("rt");
    for h in lint_rattle_nd_source(&rt_lint_path.to_string_lossy(), &lint_src) {
        errors.push(format!("emitted .rt lint {}:{} [{}] {}", h.line, h.fn_name, h.rule.code(), h.summary));
    }
    let rt_mod = crate::fe::parse_rust_module(&emitted_rattle_src).map_err(|e| format!("emitted .rt parse: {e}"))?;
    rt_mod.validate().map_err(|e| format!("emitted .rt validate: {e}"))?;
    if agda_mod.functions.len() != rt_mod.functions.len() {
        errors.push(format!("fn count mismatch: {}!={}", agda_mod.functions.len(), rt_mod.functions.len()));
    }
    let (mut fn_proofs, mut min_lanes) = (Vec::new(), usize::MAX);
    for ((f_a, art_a), f_b) in agda_mod.functions.iter().zip(path_a_arts).zip(rt_mod.functions.iter()) {
        if f_a.name != f_b.name {
            errors.push(format!("fn name mismatch: `{}`!=`{}`", f_a.name, f_b.name));
            continue;
        }
        let res = match art_a {
            PrecompiledPathA::Grid(ga) => verify_grid_commute_pair(f_a, f_b, ga, &raw_agda, emitted_rattle_src.as_bytes(), verify_z3),
            PrecompiledPathA::Scalar(sa) => verify_scalar_commute_pair(f_a, f_b, sa, emitted_rattle_src.as_bytes(), verify_z3),
        };
        match res {
            Ok(p) => { min_lanes = min_lanes.min(p.parity_lanes); fn_proofs.push(p); }
            Err(e) => errors.push(e),
        }
    }
    let parity_lanes = if fn_proofs.is_empty() { 0 } else { min_lanes };
    Ok(RattleAgdaCommuteReport {
        agda_path: agda_path.to_path_buf(), agda_verified: true, emitted_rattle_src, fn_proofs, parity_lanes, errors,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"), '\t' => out.push_str("\\t"),
            c if c.is_ascii_control() => { let _ = write!(&mut out, "\\u{:04x}", c as u32); }
            c => out.push(c),
        }
    }
    out
}

fn fmt_proofs_json(ps: &[RattleFnProof]) -> String {
    ps.iter().map(|p| format!(
        "{{\"fn\":\"{}\",\"target\":\"{}\",\"proof_tier\":\"{}\",\"z3_icf\":{},\"parity_lanes\":{},\"peak_live_gprs\":{},\"code_bytes\":{},\"msl_bytes\":{},\"spills\":{},\"zicf_sha256\":\"{}\"}}",
        json_escape(&p.fn_name), json_escape(&p.target), json_escape(&p.proof_tier),
        p.z3_icf, p.parity_lanes, p.peak_live_gprs, p.code_bytes, p.msl_bytes, p.spills, json_escape(&p.zicf_sha256),
    )).collect::<Vec<_>>().join(",")
}

fn push_proofs_text(out: &mut String, ps: &[RattleFnProof]) {
    for p in ps {
        let _ = writeln!(out, "  FN {} target={} tier={} z3_icf={} lanes={} gprs={} code={}B msl={}B spills={} sha={}",
            p.fn_name, p.target, p.proof_tier, p.z3_icf, p.parity_lanes, p.peak_live_gprs, p.code_bytes, p.msl_bytes, p.spills, p.zicf_sha256);
    }
}

fn json_str_list(items: &[String]) -> String {
    items.iter().map(|s| format!("\"{}\"", json_escape(s))).collect::<Vec<_>>().join(",")
}

/// Formats [`RattleE2eReport`] receipts as plain ASCII or compact JSON.
#[must_use]
pub fn format_rattle_e2e_reports(reports: &[RattleE2eReport], json: bool) -> String {
    if json {
        let items: Vec<String> = reports.iter().map(|r| format!(
            "{{\"path\":\"{}\",\"all_passed\":{},\"dialect_verified\":{},\"unsafe_count\":{},\"lint_findings\":{},\"lint_messages\":[{}],\"fn_proofs\":[{}],\"errors\":[{}]}}",
            json_escape(&r.path.to_string_lossy()), r.all_passed(), r.dialect_verified, r.unsafe_count,
            r.lint_findings, json_str_list(&r.lint_messages), fmt_proofs_json(&r.fn_proofs), json_str_list(&r.errors),
        )).collect();
        return format!("[{}]", items.join(","));
    }
    let mut out = String::new();
    for r in reports {
        let st = if r.all_passed() { "PASS" } else { "FAIL" };
        let _ = writeln!(&mut out, "RATTLE_AUDIT status={st} path={} dialect={} unsafe={} lint={} fns={} errors={}", r.path.display(), r.dialect_verified, r.unsafe_count, r.lint_findings, r.fn_proofs.len(), r.errors.len());
        push_proofs_text(&mut out, &r.fn_proofs);
        for m in &r.lint_messages { let _ = writeln!(&mut out, "  LINT {m}"); }
        for e in &r.errors { let _ = writeln!(&mut out, "  ERROR {e}"); }
    }
    out
}

/// Formats a [`RattleAgdaCommuteReport`] receipt as plain ASCII or compact JSON.
#[must_use]
pub fn format_agda_commute_report(rep: &RattleAgdaCommuteReport, json: bool) -> String {
    let ok = rep.all_passed();
    if json {
        return format!(
            "{{\"agda_path\":\"{}\",\"commute_passed\":{},\"agda_verified\":{},\"parity_lanes\":{},\"emitted_rattle_bytes\":{},\"fn_proofs\":[{}],\"errors\":[{}]}}",
            json_escape(&rep.agda_path.to_string_lossy()), ok, rep.agda_verified, rep.parity_lanes,
            rep.emitted_rattle_src.len(), fmt_proofs_json(&rep.fn_proofs), json_str_list(&rep.errors),
        );
    }
    let st = if ok { "PASS" } else { "FAIL" };
    let mut out = String::new();
    let _ = writeln!(&mut out, "AGDA_RATTLE_COMMUTE status={st} path={} agda_verified={} lanes={} rt_bytes={} fns={} errors={}", rep.agda_path.display(), rep.agda_verified, rep.parity_lanes, rep.emitted_rattle_src.len(), rep.fn_proofs.len(), rep.errors.len());
    push_proofs_text(&mut out, &rep.fn_proofs);
    for e in &rep.errors { let _ = writeln!(&mut out, "  ERROR {e}"); }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn write_tmp_rt(tag: &str, content: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("zero_rattle_e2e_{}_{id}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join(format!("{tag}.rt"));
        fs::write(&p, content).expect("write temp .rt");
        p
    }

    #[test]
    fn self_hosted_rattle_dir_passes_full_z3_and_64_lane_audit() {
        let reports = prove_and_audit_rattle_path(Path::new("rattle"), true).expect("audit rattle");
        assert!(reports.len() >= 2);
        assert!(format_rattle_e2e_reports(&reports, false).is_ascii());
        let json = format_rattle_e2e_reports(&reports, true);
        assert!(json.starts_with('[') && json.ends_with(']'));
        let (mut saw_nd, mut saw_gpu) = (false, false);
        for r in &reports {
            assert!(r.all_passed(), "{:?}: {:?} {:?}", r.path, r.errors, r.lint_messages);
            assert!(r.dialect_verified && r.unsafe_count == 0 && r.lint_findings == 0);
            if r.path.ends_with("nd_contract.rt") {
                saw_nd = true;
                assert_eq!(r.fn_proofs.len(), 6);
                for p in &r.fn_proofs {
                    assert!(p.target == "x86_64" && p.spills == 0 && p.z3_icf);
                }
            }
            if r.path.ends_with("gpu_contract.rt") {
                saw_gpu = true;
                assert_eq!(r.fn_proofs.len(), 4);
                for p in &r.fn_proofs {
                    assert!(p.target == "agx" && p.z3_icf && p.parity_lanes >= 64);
                    assert!(p.peak_live_gprs <= 30 && p.code_bytes > 0 && p.msl_bytes > 0);
                }
            }
        }
        assert!(saw_nd && saw_gpu);
    }

    #[test]
    fn knockout_divergent_tg_barrier_inside_if_fails_closed() {
        let bad = "#![dialect(Rust)]\n#![no_std]\npub fn div_bar(inp: &[u32], out: &mut [u32], tid_x: u32, gid_x: u32) -> u32 { let x = inp[gid_x]; tg_store_u32(tid_x, x); if (tid_x & 1u32) == 0u32 { tg_barrier(); } let y = tg_load_u32(tid_x); out[gid_x] = y; y }\n";
        let p = write_tmp_rt("div_bar", bad);
        let rep = prove_and_audit_rattle_file(&p, true).expect("report");
        let _ = fs::remove_dir_all(p.parent().unwrap());
        assert_ne!(rep.all_passed(), true);
        assert!(!rep.errors.is_empty());
    }

    #[test]
    fn knockout_readonly_buffer_atomic_fails_closed() {
        let bad = "#![dialect(Rust)]\n#![no_std]\npub fn ro_at(inp: &[u32], gid_x: u32) -> u32 { atomic_add_u32(inp, gid_x, 1u32) }\n";
        let p = write_tmp_rt("ro_at", bad);
        let rep = prove_and_audit_rattle_file(&p, false).expect("report");
        let _ = fs::remove_dir_all(p.parent().unwrap());
        assert_ne!(rep.all_passed(), true);
        assert!(!rep.errors.is_empty());
    }

    #[test]
    fn knockout_unsafe_block_and_missing_dialect_fail_closed() {
        let bad = "#![no_std]\npub fn u_blk(x: u64) -> u64 { unsafe { x.wrapping_add(1u64) } }\n";
        let p = write_tmp_rt("u_blk", bad);
        let rep = prove_and_audit_rattle_file(&p, false).expect("report");
        let _ = fs::remove_dir_all(p.parent().unwrap());
        assert_ne!(rep.all_passed(), true);
        assert!(!rep.dialect_verified && rep.unsafe_count == 1 && rep.errors.len() >= 2);
    }

    #[test]
    fn forbid_unsafe_code_attr_does_not_false_positive() {
        let ok = b"#![forbid(unsafe_code)]\n// unsafe\nlet s = \"unsafe\";\npub fn f(x: u64) -> u64 { x }\n";
        let bad = b"#![forbid(unsafe_code)]\npub fn f(x: u64) -> u64 { unsafe { x } }\n";
        assert_eq!(count_unsafe_tokens(ok), 0);
        assert_ne!(count_unsafe_tokens(ok), count_unsafe_tokens(bad));
        assert_eq!(count_unsafe_tokens(bad), 1);
    }

    #[test]
    fn commute_report_all_passed_and_bufferless_grid_knockout() {
        let mut r = RattleAgdaCommuteReport {
            agda_path: PathBuf::from("empty.agda"), agda_verified: true,
            emitted_rattle_src: String::new(), fn_proofs: Vec::new(), parity_lanes: 0, errors: Vec::new(),
        };
        assert_ne!(r.all_passed(), true, "empty fn_proofs must fail");
        assert!(format_agda_commute_report(&r, true).contains("\"commute_passed\":false"));
        let src_a = "pub fn bl(x: f32, y: f32) -> f32 { fma(x, y, 1.0f32) }\n";
        let src_b = "pub fn bl(x: f32, y: f32) -> f32 { fma(x, y, 2.0f32) }\n";
        let fa = &crate::fe::parse_rust_module(src_a).unwrap().functions[0];
        let fb = &crate::fe::parse_rust_module(src_b).unwrap().functions[0];
        let (ga_ok, _) = compile_grid_rvsdg_to_agx_g14x_opt(fa, false).unwrap();
        let proof = verify_grid_commute_pair(fa, fa, ga_ok, src_a.as_bytes(), src_a.as_bytes(), true).expect("same pass");
        assert!(proof.z3_icf && proof.parity_lanes >= 64);
        let (ga_ko, _) = compile_grid_rvsdg_to_agx_g14x_opt(fa, false).unwrap();
        let ko = verify_grid_commute_pair(fa, fb, ga_ko, src_a.as_bytes(), src_b.as_bytes(), false);
        assert_ne!(ko.is_ok(), true, "bufferless grid mutation must fail closed");
        r.fn_proofs.push(proof);
        assert!(r.all_passed());
        assert!(format_agda_commute_report(&r, true).contains("\"commute_passed\":true"));
        let body = "pub fn f(x: u64) -> u64 { let v: Vec<u64> = Vec::new(); let s = String::new(); println!(\"{}\", s.len()); v.len() as u64 ^ x }\n";
        let leaked = format!("#![dialect(Rust)]\n#![no_std]\n{body}");
        let hosted = format!("#![dialect(Rust)]\n{body}");
        let clean = "#![dialect(Rust)]\n#![no_std]\npub fn f(x: u64) -> u64 { x.wrapping_add(1u64) }\n";
        let rt_p = Path::new("x.agda").with_extension("rt");
        let rt_name = rt_p.to_string_lossy();
        let f_bad = lint_rattle_nd_source(&rt_name, &rewrite_rattle_source(&leaked).0);
        let f_hosted = lint_rattle_nd_source(&rt_name, &rewrite_rattle_source(&hosted).0);
        let f_ok = lint_rattle_nd_source(&rt_name, &rewrite_rattle_source(clean).0);
        let leak_rule = crate::fe::rattle::RattleNdRule::NostdEffectLeak;
        let bad_leaks = f_bad.iter().filter(|h| h.rule == leak_rule).count();
        let hosted_leaks = f_hosted.iter().filter(|h| h.rule == leak_rule).count();
        assert!(bad_leaks >= 1, "expected NostdEffectLeak on #![no_std] .rt");
        assert_eq!(hosted_leaks, 0, "hosted .rt without #![no_std] must allow Vec/String/println!");
        assert_ne!(bad_leaks, hosted_leaks);
        assert_ne!(f_bad.len(), f_ok.len());
        assert!(f_ok.is_empty());
    }
}
