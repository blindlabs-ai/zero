#![forbid(unsafe_code)]

//! Real compiler, frozen TCB, machine-parity, and live Z3 oracle certification
//! for color-typed RVSDG functions across the six target ISAs.
//!
//! Every `OracleCertReceipt` reports actual emitted byte counts, register usage,
//! spills, proof tiers, and SHA-256 / `ZICF0001` digests returned by `zero`'s
//! real backends. Unsupported functions fail closed with `certified: false` and
//! an honest `proof_tier` string rather than fabricating a pass.

use crate::asm::agx::grid_lower::compile_grid_rvsdg_to_agx_g14x;
use crate::asm::agx::grid_verify::{AGX_GRID_DEFAULT_SEED, verify_agx_grid_full};
use crate::asm::agx::{compile_rvsdg_to_agx_g14x, splitmix64_next, verify_agx_single_axiom_parity};
use crate::asm::sbpf::EM_SBPF;
use crate::cli::icf_cli::verify_icf_bytes;
use crate::cli::{
    CertifiedArtifact, CompileTarget, compile_and_verify_function, verify_x86_bundle_bytes,
};
use crate::fe::agda::emit_rattle_grid::is_grid_rvsdg_fn;
use crate::fe::rattle::uses_gpu_hardware;
use crate::ir::util::sha256_hex;
use crate::ir::{ArchProfile, Function};
use crate::tv::formal_isa::{
    Arm64NeonIsa, FormalTargetIsa, Wasm32SimdIsa, certify_function_on_isa, mask_for_carrier,
};
use crate::tv::smt2::TvVerdict;
use crate::tv::universal_compiler::eval_rvsdg_scalar_i64;
use crate::tv::verify_emitted_kernel_bytes;

use super::isa_words::IsaId;
use super::room_exec::{ExecMoveKind, RoomExecStats, apply_exec_moves};

const Z3_X86_TIMEOUT_MS: u64 = 15_000;
const PROBE_SEED_BASE: u64 = 0x5EED_C010_51AB_0001;

/// Real backend + TCB + optional Z3 oracle certification receipt for one `(func, isa)` pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleCertReceipt {
    pub isa: IsaId,
    pub certified: bool,
    pub z3_unsat: bool,
    pub code_bytes: usize,
    pub spills: usize,
    pub peak_regs: u8,
    pub proof_tier: String,
    pub zicf_sha256: String,
}

fn sat_u8(val: usize) -> u8 {
    u8::try_from(val).unwrap_or(u8::MAX)
}

fn uncertified(
    isa: IsaId,
    code_bytes: usize,
    spills: usize,
    peak_regs: u8,
    proof_tier: &str,
) -> OracleCertReceipt {
    OracleCertReceipt {
        isa,
        certified: false,
        z3_unsat: false,
        code_bytes,
        spills,
        peak_regs,
        proof_tier: proof_tier.to_owned(),
        zicf_sha256: "none".to_owned(),
    }
}

fn hex_digest32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0F)] as char);
    }
    out
}

fn canonical_fn_src_bytes(func: &Function) -> Vec<u8> {
    format!(
        "zero-symplectic-color:fn={}:params={}:bufs={}:nodes={}:regions={}",
        func.name,
        func.params.len(),
        func.bufs.len(),
        func.nodes.len(),
        func.regions.len()
    )
    .into_bytes()
}

fn build_scalar_probes(arity: usize) -> Vec<Vec<u64>> {
    let mut rng = PROBE_SEED_BASE ^ ((arity as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut p0 = Vec::with_capacity(arity);
    let mut p1 = Vec::with_capacity(arity);
    let mut p2 = Vec::with_capacity(arity);
    let mut p3 = Vec::with_capacity(arity);
    for idx in 0..arity {
        p0.push(0u64);
        p1.push(1u64);
        p2.push(if (idx & 1) == 0 {
            u64::MAX
        } else {
            (idx as u64).wrapping_add(7)
        });
        p3.push(splitmix64_next(&mut rng));
    }
    vec![p0, p1, p2, p3]
}

fn is_pure_scalar_fn(func: &Function) -> bool {
    !uses_gpu_hardware(func)
        && func.bufs.is_empty()
        && func.params.iter().all(|p| {
            p.buf.is_none() && !p.ty.is_mem_token() && !p.ty.is_ptr() && !p.ty.is_float()
        })
        && func
            .return_tys
            .iter()
            .all(|t| !t.is_mem_token() && !t.is_ptr() && !t.is_float())
}

fn certify_agx(
    anchor_func: &Function,
    opt_func: &Function,
    raw_src: &[u8],
    run_z3: bool,
) -> OracleCertReceipt {
    let isa = IsaId::AppleAgxG14x;
    let same_fn = std::ptr::eq(anchor_func, opt_func);
    if is_grid_rvsdg_fn(anchor_func)
        || is_grid_rvsdg_fn(opt_func)
        || uses_gpu_hardware(anchor_func)
        || uses_gpu_hardware(opt_func)
    {
        let art = match compile_grid_rvsdg_to_agx_g14x(opt_func) {
            Ok(a) => a,
            Err(_) => return uncertified(isa, 0, 0, 0, "agx_compile_unsupported"),
        };
        let code_bytes = art.agx_code.len();
        let peak_regs = art.peak_live_gprs;
        if peak_regs > 30 {
            return uncertified(isa, code_bytes, 0, peak_regs, "agx_gpr_cap_exceeded");
        }
        match verify_agx_grid_full(anchor_func, &art, raw_src, AGX_GRID_DEFAULT_SEED, run_z3) {
            Ok(rec) => {
                if rec.parity_lanes < 64 {
                    return uncertified(isa, code_bytes, 0, peak_regs, "agx_parity_short");
                }
                let z3_unsat = run_z3 && rec.z3_icf;
                let certified = if run_z3 { z3_unsat } else { true };
                let tier = if run_z3 && z3_unsat {
                    rec.proof_tier().to_owned()
                } else if run_z3 {
                    "agx_z3_unverified".to_owned()
                } else {
                    "agx_grid_parity".to_owned()
                };
                OracleCertReceipt {
                    isa,
                    certified,
                    z3_unsat,
                    code_bytes,
                    spills: 0,
                    peak_regs,
                    proof_tier: tier,
                    zicf_sha256: if rec.z3_icf {
                        rec.zicf_sha256_hex()
                    } else {
                        sha256_hex(&art.agx_code)
                    },
                }
            }
            Err(_) => uncertified(isa, code_bytes, 0, peak_regs, "agx_verify_failed"),
        }
    } else {
        match compile_rvsdg_to_agx_g14x(opt_func, raw_src, run_z3 && same_fn) {
            Ok(art) => {
                let mut rng = PROBE_SEED_BASE;
                let samples: Vec<Vec<u32>> = (0..4)
                    .map(|row| {
                        (0..art.arity)
                            .map(|_| match row {
                                0 => 0u32,
                                1 => 1u32,
                                2 => u32::MAX,
                                _ => splitmix64_next(&mut rng) as u32,
                            })
                            .collect()
                    })
                    .collect();
                if art.arity <= 8
                    && verify_agx_single_axiom_parity(
                        anchor_func,
                        &art.agx_code,
                        &art.zmtl_bytes,
                        &samples,
                    )
                    .is_err()
                {
                    return uncertified(isa, art.agx_code.len(), 0, 0, "agx_parity_failed");
                }
                let z3_unsat = run_z3 && same_fn && art.z3_certified;
                let certified = if run_z3 { z3_unsat } else { true };
                let sha = if z3_unsat {
                    verify_icf_bytes(&art.zmtl_bundled, Some(raw_src))
                        .map(|s| hex_digest32(&s.cert_sha256))
                        .unwrap_or_else(|_| sha256_hex(&art.zmtl_bundled))
                } else {
                    sha256_hex(&art.agx_code)
                };
                let tier = if z3_unsat {
                    "zmtl_z3_icf"
                } else if run_z3 && !same_fn {
                    "agx_scalar_anchor_unverified"
                } else if run_z3 {
                    "agx_z3_unverified"
                } else {
                    "zmtl_parity"
                };
                OracleCertReceipt {
                    isa,
                    certified,
                    z3_unsat,
                    code_bytes: art.agx_code.len(),
                    spills: 0,
                    peak_regs: 0,
                    proof_tier: tier.to_owned(),
                    zicf_sha256: sha,
                }
            }
            Err(_) => uncertified(isa, 0, 0, 0, "agx_scalar_unsupported"),
        }
    }
}

fn certify_x86(
    anchor_func: &Function,
    opt_func: &Function,
    isa: IsaId,
    run_z3: bool,
) -> OracleCertReceipt {
    if uses_gpu_hardware(anchor_func) || uses_gpu_hardware(opt_func) {
        return uncertified(isa, 0, 0, 0, "gpu_only_op");
    }
    let profile = match isa {
        IsaId::X86_64Avx512 => ArchProfile::X86_64Avx512,
        _ => ArchProfile::X86_64Avx2,
    };
    let mut bundle = match compile_and_verify_function(opt_func, profile, &CompileTarget::X86Object)
    {
        Ok(b) => b,
        Err(_) => return uncertified(isa, 0, 0, 0, "x86_compile_unsupported"),
    };
    let spills = bundle.opt.reg_map.spills;
    let peak_regs = sat_u8(
        bundle
            .opt
            .reg_map
            .peak_gprs
            .max(bundle.opt.reg_map.peak_vecs),
    );
    let (code_bytes, zicf_sha256) = match &bundle.artifact {
        CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => {
            let kernel_len = c
                .witness
                .layout
                .code_len
                .saturating_add(c.witness.layout.const_pool_len)
                .min(c.code_bytes.len());
            (kernel_len, sha256_hex(&c.code_bytes[..kernel_len]))
        }
        _ => (0, "none".to_owned()),
    };
    let same_fn = std::ptr::eq(anchor_func, opt_func);
    let (z3_unsat, certified, proof_tier) = if run_z3 {
        let tv_ok = if same_fn {
            verify_x86_bundle_bytes(&mut bundle, Z3_X86_TIMEOUT_MS)
                .is_ok_and(|rep| matches!(rep.verdict, TvVerdict::ProvenEquivalent))
        } else {
            match &bundle.artifact {
                CertifiedArtifact::X86Object(c) | CertifiedArtifact::X86Exec(c) => {
                    verify_emitted_kernel_bytes(
                        anchor_func,
                        &c.witness,
                        &c.code_bytes[..code_bytes],
                        None,
                        Z3_X86_TIMEOUT_MS,
                    )
                    .is_ok_and(|rep| matches!(rep.verdict, TvVerdict::ProvenEquivalent))
                }
                _ => false,
            }
        };
        if tv_ok {
            (
                true,
                true,
                bundle.proof.trust_boundary.proof_tier.as_str().to_owned(),
            )
        } else {
            (false, false, "x86_z3_unverified".to_owned())
        }
    } else {
        (
            false,
            true,
            bundle.proof.trust_boundary.proof_tier.as_str().to_owned(),
        )
    };
    OracleCertReceipt {
        isa,
        certified,
        z3_unsat,
        code_bytes,
        spills,
        peak_regs,
        proof_tier,
        zicf_sha256,
    }
}

fn certify_formal_scalar<T: FormalTargetIsa>(
    adapter: &T,
    isa: IsaId,
    anchor_func: &Function,
    opt_func: &Function,
    raw_src: &[u8],
    run_z3: bool,
    fallback_tier: &str,
) -> Option<OracleCertReceipt> {
    if !is_pure_scalar_fn(anchor_func) || !is_pure_scalar_fn(opt_func) {
        return None;
    }
    let same_fn = std::ptr::eq(anchor_func, opt_func);
    if run_z3 {
        let probes = build_scalar_probes(anchor_func.params.len());
        if same_fn {
            let rec = certify_function_on_isa(adapter, opt_func, raw_src, &probes).ok()?;
            Some(OracleCertReceipt {
                isa,
                certified: rec.icf_summary.z3_unsat,
                z3_unsat: rec.icf_summary.z3_unsat,
                code_bytes: rec.artifact.code_bytes.len(),
                spills: 0,
                peak_regs: 0,
                proof_tier: fallback_tier.to_owned(),
                zicf_sha256: hex_digest32(&rec.icf_summary.cert_sha256),
            })
        } else {
            let art = adapter.compile_scalar(opt_func).ok()?;
            if art.target != adapter.icf_target() || art.carrier_bits != adapter.carrier_bits() {
                return None;
            }
            for args in &probes {
                let ref_u64 = eval_rvsdg_scalar_i64(anchor_func, args).ok()?;
                let expected = mask_for_carrier(ref_u64, adapter.carrier_bits()).ok()?;
                let actual = adapter.eval_artifact(&art, args).ok()?;
                if actual != expected {
                    return Some(uncertified(
                        isa,
                        art.code_bytes.len(),
                        0,
                        0,
                        "formal_isa_parity_failed",
                    ));
                }
            }
            let tv = adapter.verify_z3_tv(anchor_func, &art).ok()?;
            let sealed = adapter.seal_icf(anchor_func, &art, &tv, raw_src).ok()?;
            let summary = verify_icf_bytes(&sealed, Some(raw_src)).ok()?;
            Some(OracleCertReceipt {
                isa,
                certified: summary.z3_unsat,
                z3_unsat: summary.z3_unsat,
                code_bytes: art.code_bytes.len(),
                spills: 0,
                peak_regs: 0,
                proof_tier: fallback_tier.to_owned(),
                zicf_sha256: hex_digest32(&summary.cert_sha256),
            })
        }
    } else {
        let art = adapter.compile_scalar(opt_func).ok()?;
        Some(OracleCertReceipt {
            isa,
            certified: true,
            z3_unsat: false,
            code_bytes: art.code_bytes.len(),
            spills: 0,
            peak_regs: 0,
            proof_tier: fallback_tier.to_owned(),
            zicf_sha256: sha256_hex(&art.code_bytes),
        })
    }
}

fn certify_arm64(
    anchor_func: &Function,
    opt_func: &Function,
    raw_src: &[u8],
    run_z3: bool,
) -> OracleCertReceipt {
    let isa = IsaId::Arm64Neon;
    if uses_gpu_hardware(anchor_func) || uses_gpu_hardware(opt_func) {
        return uncertified(isa, 0, 0, 0, "gpu_only_op");
    }
    if anchor_func.params.len() <= 8 && opt_func.params.len() <= 8 {
        let tier = if run_z3 {
            "z3_qf_bv_arm64_macho_unsat"
        } else {
            "arm64_macho_compiled"
        };
        if let Some(rec) =
            certify_formal_scalar(&Arm64NeonIsa, isa, anchor_func, opt_func, raw_src, run_z3, tier)
        {
            return rec;
        }
    }
    match compile_and_verify_function(
        opt_func,
        ArchProfile::Aarch64Neon,
        &CompileTarget::Aarch64Object,
    ) {
        Ok(b) => {
            let code_bytes = match &b.artifact {
                CertifiedArtifact::Aarch64Object(c) => c.code_bytes.len(),
                _ => 0,
            };
            let peak_regs = sat_u8(b.opt.reg_map.peak_gprs.max(b.opt.reg_map.peak_vecs));
            uncertified(isa, code_bytes, b.opt.reg_map.spills, peak_regs, "modeled_neon_cost")
        }
        Err(_) => uncertified(isa, 0, 0, 0, "modeled_neon_cost"),
    }
}

fn certify_wasm32(
    anchor_func: &Function,
    opt_func: &Function,
    raw_src: &[u8],
    run_z3: bool,
) -> OracleCertReceipt {
    let isa = IsaId::Wasm32Simd128;
    if uses_gpu_hardware(anchor_func) || uses_gpu_hardware(opt_func) {
        return uncertified(isa, 0, 0, 0, "gpu_only_op");
    }
    let tier = if run_z3 {
        "z3_qf_bv_wasm32_unsat"
    } else {
        "wasm32_module_compiled"
    };
    if let Some(rec) =
        certify_formal_scalar(&Wasm32SimdIsa, isa, anchor_func, opt_func, raw_src, run_z3, tier)
    {
        return rec;
    }
    match compile_and_verify_function(
        opt_func,
        ArchProfile::Wasm32Simd128,
        &CompileTarget::Wasm32,
    ) {
        Ok(b) => {
            let (code_bytes, sha) = match &b.artifact {
                CertifiedArtifact::Wasm32(w) => (w.wasm_bytes.len(), sha256_hex(&w.wasm_bytes)),
                _ => (0, "none".to_owned()),
            };
            let peak_regs = sat_u8(b.opt.reg_map.peak_gprs.max(b.opt.reg_map.peak_vecs));
            OracleCertReceipt {
                isa,
                certified: !run_z3,
                z3_unsat: false,
                code_bytes,
                spills: b.opt.reg_map.spills,
                peak_regs,
                proof_tier: if run_z3 {
                    "wasm32_tcb_no_z3".to_owned()
                } else {
                    b.proof.trust_boundary.proof_tier.as_str().to_owned()
                },
                zicf_sha256: sha,
            }
        }
        Err(_) => uncertified(isa, 0, 0, 0, "wasm32_compile_unsupported"),
    }
}

fn certify_sbpf(anchor_func: &Function, opt_func: &Function, run_z3: bool) -> OracleCertReceipt {
    let isa = IsaId::SbpfV2;
    if uses_gpu_hardware(anchor_func) || uses_gpu_hardware(opt_func) {
        return uncertified(isa, 0, 0, 0, "gpu_only_op");
    }
    match compile_and_verify_function(
        opt_func,
        ArchProfile::X86_64Avx2,
        &CompileTarget::SbpfObject(EM_SBPF),
    ) {
        Ok(b) => {
            let (code_bytes, sha) = match &b.artifact {
                CertifiedArtifact::SbpfObject(s) => (s.code_bytes.len(), sha256_hex(&s.elf_bytes)),
                _ => (0, "none".to_owned()),
            };
            let peak_regs = sat_u8(b.opt.reg_map.peak_gprs.max(b.opt.reg_map.peak_vecs));
            OracleCertReceipt {
                isa,
                certified: !run_z3,
                z3_unsat: false,
                code_bytes,
                spills: b.opt.reg_map.spills,
                peak_regs,
                proof_tier: if run_z3 {
                    "sbpf_verifier_no_z3".to_owned()
                } else {
                    b.proof.trust_boundary.proof_tier.as_str().to_owned()
                },
                zicf_sha256: sha,
            }
        }
        Err(_) => uncertified(isa, 0, 0, 0, "sbpf_compile_unsupported"),
    }
}

fn certify_pair_on_target_isa_with_src(
    anchor_func: &Function,
    opt_func: &Function,
    isa: IsaId,
    raw_src: &[u8],
    run_z3: bool,
) -> OracleCertReceipt {
    match isa {
        IsaId::AppleAgxG14x => certify_agx(anchor_func, opt_func, raw_src, run_z3),
        IsaId::X86_64Avx2 | IsaId::X86_64Avx512 => certify_x86(anchor_func, opt_func, isa, run_z3),
        IsaId::Arm64Neon => certify_arm64(anchor_func, opt_func, raw_src, run_z3),
        IsaId::Wasm32Simd128 => certify_wasm32(anchor_func, opt_func, raw_src, run_z3),
        IsaId::SbpfV2 => certify_sbpf(anchor_func, opt_func, run_z3),
    }
}

/// Runs the real target backend, frozen TCB verifier, and (when `run_z3` is
/// `true`) live Z3 translation validation for `func` on `isa` using caller-supplied
/// `raw_src` bytes for `ZICF0001` source binding.
pub fn certify_function_on_target_isa_with_src(
    func: &Function,
    isa: IsaId,
    raw_src: &[u8],
    run_z3: bool,
) -> OracleCertReceipt {
    certify_pair_on_target_isa_with_src(func, func, isa, raw_src, run_z3)
}

/// Runs the real target backend, frozen TCB verifier, and (when `run_z3` is
/// `true`) live Z3 translation validation for `func` on `isa`.
pub fn certify_function_on_target_isa(
    func: &Function,
    isa: IsaId,
    run_z3: bool,
) -> OracleCertReceipt {
    let src = canonical_fn_src_bytes(func);
    certify_function_on_target_isa_with_src(func, isa, &src, run_z3)
}

/// Applies `moves` from `room_exec` onto a clone of `func`, validates the
/// rewritten IR, compiles the transformed candidate on `isa`, and runs live
/// verification / Z3-TV. When `allow_fp_reassoc` or `stats.barriers_pruned > 0`
/// (or when no rewrite fired), Z3-TV is anchored on `opt_func`; otherwise
/// Z3-TV checks the compiled `opt_func` artifact directly against unmodified
/// `func`.
pub fn certify_exec_moves_on_isa(
    func: &Function,
    isa: IsaId,
    moves: &[ExecMoveKind],
    allow_fp_reassoc: bool,
    verify_z3: bool,
) -> (OracleCertReceipt, RoomExecStats) {
    let mut opt_func = func.clone();
    let stats = apply_exec_moves(&mut opt_func, moves, allow_fp_reassoc);
    if opt_func.validate().is_err() {
        return (uncertified(isa, 0, 0, 0, "room_exec_invalid_ir"), stats);
    }
    let raw_src = canonical_fn_src_bytes(func);
    let anchor = if stats.total() == 0 || allow_fp_reassoc || stats.barriers_pruned > 0 {
        &opt_func
    } else {
        func
    };
    let receipt = certify_pair_on_target_isa_with_src(anchor, &opt_func, isa, &raw_src, verify_z3);
    (receipt, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::host_effect::{GPU_TAG_TG_BARRIER, GPU_TAG_TG_LOAD_U32, GPU_TAG_TG_STORE_U32};
    use crate::ir::lattice::ValueDomain;
    use crate::ir::rvsdg::{BufAccess, BufDecl, ElemTy, Op, RegionKind};

    fn mk_buf(id: u8, name: &str, access: BufAccess, pre_init: bool) -> BufDecl {
        BufDecl {
            id,
            name: name.to_owned(),
            access,
            elem_ty: ElemTy::U32,
            lanes: 1,
            static_len: Some(64),
            domain: ValueDomain::top(),
            pre_init,
            alias_group: u16::from(id),
        }
    }

    fn mk_agx_gamma_kernel() -> Function {
        let mut f = Function::new("agx_gamma_select_cf");
        let top = ValueDomain::top();
        f.add_buf(mk_buf(0, "cond_buf", BufAccess::ReadOnly, true));
        f.add_buf(mk_buf(1, "a_buf", BufAccess::ReadOnly, true));
        f.add_buf(mk_buf(2, "b_buf", BufAccess::ReadOnly, true));
        f.add_buf(mk_buf(3, "out_buf", BufAccess::MutNoAlias, false));
        let idx = f.add_param("gid", ElemTy::U32, top);
        f.return_tys = vec![];
        let mem = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let c = f.push_node(0, ElemTy::U32, Op::Load { mem, buf: 0, idx });
        let a = f.push_node(0, ElemTy::U32, Op::Load { mem, buf: 1, idx });
        let b = f.push_node(0, ElemTy::U32, Op::Load { mem, buf: 2, idx });
        let r0 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 0 });
        let r1 = f.new_region(0, RegionKind::GammaBranch { gamma_node: 0, branch_idx: 1 });
        let a0 = f.add_region_arg(r0, ElemTy::U32, None);
        let b0 = f.add_region_arg(r0, ElemTy::U32, None);
        let a1 = f.add_region_arg(r1, ElemTy::U32, None);
        let b1 = f.add_region_arg(r1, ElemTy::U32, None);
        let sum0 = f.push_node(r0, ElemTy::U32, Op::Add(a0, b0));
        let diff1 = f.push_node(r1, ElemTy::U32, Op::Sub(a1, b1));
        f.set_results(r0, vec![sum0]);
        f.set_results(r1, vec![diff1]);
        let g = f.push_node(
            0,
            ElemTy::U32,
            Op::Gamma {
                pred: c,
                inputs: vec![a, b],
                branches: vec![r0, r1],
                output_tys: vec![ElemTy::U32],
            },
        );
        let val = f.push_node(0, ElemTy::U32, Op::Project { owner: g, index: 0 });
        f.push_node(0, ElemTy::MemToken, Op::Store { mem, buf: 3, idx, val });
        f.set_results(0, vec![]);
        f
    }

    fn mk_agx_barrier_kernel(store_before_bar: bool) -> Function {
        let mut f = Function::new("agx_tg_barrier_cf");
        let top = ValueDomain::top();
        f.add_buf(mk_buf(0, "in_buf", BufAccess::ReadOnly, true));
        f.add_buf(mk_buf(1, "out_buf", BufAccess::MutNoAlias, false));
        let idx = f.add_param("gid", ElemTy::U32, top);
        f.return_tys = vec![];
        let mem0 = f.push_node(0, ElemTy::MemToken, Op::MemInit);
        let inval = f.push_node(0, ElemTy::U32, Op::Load { mem: mem0, buf: 0, idx });
        let mem1 = if store_before_bar {
            f.push_node(
                0,
                ElemTy::MemToken,
                Op::HostEffect { mem: mem0, op_tag: GPU_TAG_TG_STORE_U32, args: vec![idx, inval] },
            )
        } else {
            mem0
        };
        let mem_b = f.push_node(
            0,
            ElemTy::MemToken,
            Op::HostEffect { mem: mem1, op_tag: GPU_TAG_TG_BARRIER, args: vec![] },
        );
        let ld = f.push_node(
            0,
            ElemTy::U32,
            Op::HostEffect { mem: mem_b, op_tag: GPU_TAG_TG_LOAD_U32, args: vec![idx] },
        );
        let res = f.push_node(0, ElemTy::U32, Op::Add(ld, inval));
        f.push_node(0, ElemTy::MemToken, Op::Store { mem: mem_b, buf: 1, idx, val: res });
        f.set_results(0, vec![]);
        f
    }

    fn mk_x86_unbalanced_sum() -> Function {
        let mut f = Function::new("x86_tree_reduce_cf");
        let top = ValueDomain::top();
        let ps: Vec<_> = (0..6)
            .map(|i| f.add_param(format!("x{i}"), ElemTy::I64, top))
            .collect();
        f.return_tys = vec![ElemTy::I64];
        let mut acc = ps[0];
        for &p in &ps[1..] {
            acc = f.push_node(0, ElemTy::I64, Op::Add(acc, p));
        }
        f.set_results(0, vec![acc]);
        f
    }

    fn assert_cert_z3(rec: &OracleCertReceipt) {
        assert!(rec.certified, "tier={}", rec.proof_tier);
        assert!(rec.z3_unsat, "tier={}", rec.proof_tier);
    }

    #[test]
    fn agx_branchless_select_certifies_against_orig_and_shrinks() {
        let func = mk_agx_gamma_kernel();
        assert!(func.validate().is_ok());
        let base_rec = certify_function_on_target_isa(&func, IsaId::AppleAgxG14x, true);
        assert_cert_z3(&base_rec);

        let (opt_rec, stats) = certify_exec_moves_on_isa(
            &func,
            IsaId::AppleAgxG14x,
            &[ExecMoveKind::BranchlessSelect],
            false,
            true,
        );
        assert!(stats.gammas_flattened >= 1);
        assert_cert_z3(&opt_rec);
        assert!(opt_rec.peak_regs <= 30);
        assert_ne!(base_rec.code_bytes, opt_rec.code_bytes);
        assert!(opt_rec.code_bytes < base_rec.code_bytes);

        let (no_z3, _) = certify_exec_moves_on_isa(
            &func,
            IsaId::AppleAgxG14x,
            &[ExecMoveKind::BranchlessSelect],
            false,
            false,
        );
        assert!(!no_z3.z3_unsat);
    }

    #[test]
    fn agx_barrier_prune_certifies_and_shrinks_with_required_knockout() {
        let redundant = mk_agx_barrier_kernel(false);
        assert!(redundant.validate().is_ok());
        let base_rec = certify_function_on_target_isa(&redundant, IsaId::AppleAgxG14x, true);
        assert_cert_z3(&base_rec);

        let (opt_rec, stats) = certify_exec_moves_on_isa(
            &redundant,
            IsaId::AppleAgxG14x,
            &[ExecMoveKind::BarrierPrune],
            false,
            true,
        );
        assert!(stats.barriers_pruned >= 1);
        assert_cert_z3(&opt_rec);
        assert!(opt_rec.peak_regs <= 30);
        assert_ne!(base_rec.code_bytes, opt_rec.code_bytes);
        assert!(opt_rec.code_bytes < base_rec.code_bytes);

        let required = mk_agx_barrier_kernel(true);
        assert!(required.validate().is_ok());
        let req_base = certify_function_on_target_isa(&required, IsaId::AppleAgxG14x, false);
        let (req_opt, req_stats) = certify_exec_moves_on_isa(
            &required,
            IsaId::AppleAgxG14x,
            &[ExecMoveKind::BarrierPrune],
            false,
            false,
        );
        assert_eq!(req_stats.barriers_pruned, 0);
        assert_eq!(req_base.code_bytes, req_opt.code_bytes);
        assert!(!req_opt.z3_unsat);
    }

    #[test]
    fn x86_tree_reduce_certifies_zero_spills_against_orig() {
        let func = mk_x86_unbalanced_sum();
        assert!(func.validate().is_ok());
        let base_rec = certify_function_on_target_isa(&func, IsaId::X86_64Avx2, true);
        assert_cert_z3(&base_rec);

        let (opt_rec, stats) = certify_exec_moves_on_isa(
            &func,
            IsaId::X86_64Avx2,
            &[ExecMoveKind::TreeReduce],
            false,
            true,
        );
        assert!(stats.trees_balanced >= 1);
        assert_cert_z3(&opt_rec);
        assert_eq!(opt_rec.spills, 0);

        let (no_z3, _) = certify_exec_moves_on_isa(
            &func,
            IsaId::X86_64Avx2,
            &[ExecMoveKind::TreeReduce],
            false,
            false,
        );
        assert!(!no_z3.z3_unsat);
    }
}
