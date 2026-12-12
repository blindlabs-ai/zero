use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::le_bytes::{to_le_bytes, u32_bytes};
use crate::rng::splitmix64;
use zero::asm::ExecSpec;
use zero::audit::{
    CatalyzeReport, LintKind, LintOptions, Severity, ZipfProfileReport, scan_rust_source_with_opts,
};
use zero::cli::h2h_zipf::ops::{
    ref_nostd_hex_encode, ref_nostd_memchr_u8, ref_nostd_utf8_ascii_scan,
    ref_soma_cow_dirty_bitmap, ref_soma_memory_layout_align, ref_soma_virtio_queue_avail,
    ref_zproxy_ntt_butterfly, ref_zproxy_xdp_cksum, ref_zrans_crc32c_sw, ref_zrans_rans_step,
};
use zero::cli::{CertifiedArtifact, CertifiedFunctionBundle};
use zero::ir::{ElemTy, Function, NodeId, Op, ProofTier, RegionId};

pub fn pn(f: &mut Function, r: RegionId, ty: ElemTy, op: Op) -> NodeId {
    f.push_node(r, ty, op)
}

pub fn ci(f: &mut Function, r: RegionId, ty: ElemTy, v: i64) -> NodeId {
    f.push_node(r, ty, Op::ConstInt(v))
}

pub fn host_eff(
    f: &mut Function,
    r: RegionId,
    ty: ElemTy,
    mem: NodeId,
    op_tag: u16,
    args: Vec<NodeId>,
) -> NodeId {
    f.push_node(r, ty, Op::HostEffect { mem, op_tag, args })
}

pub fn ld_op(
    f: &mut Function,
    r: RegionId,
    ty: ElemTy,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
) -> NodeId {
    f.push_node(r, ty, Op::Load { mem, buf, idx })
}

pub fn st_op(
    f: &mut Function,
    r: RegionId,
    mem: NodeId,
    buf: u8,
    idx: NodeId,
    val: NodeId,
) -> NodeId {
    f.push_node(r, ElemTy::MemToken, Op::Store { mem, buf, idx, val })
}

pub fn proj_op(f: &mut Function, r: RegionId, ty: ElemTy, owner: NodeId, index: usize) -> NodeId {
    f.push_node(r, ty, Op::Project { owner, index })
}

pub struct TempDirGuard(pub PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn make_temp_corpus(tag: &str) -> TempDirGuard {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("zero_v041_zipf_{tag}_{nanos}"));
    fs::create_dir_all(dir.join("src")).unwrap();
    TempDirGuard(dir)
}

pub fn write_src(dir: &Path, name: &str, body: &str) {
    fs::write(dir.join("src").join(name), body).unwrap();
}

pub fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries {
        let p = entry.unwrap().path();
        if p.is_dir() {
            if p.file_name().is_none_or(|n| n != "target") {
                collect_rs_files(&p, out);
            }
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

pub fn assert_no_blank_md_cells(md: &str) {
    for (_idx, line) in md.lines().enumerate() {
        let t = line.trim();
        if t.starts_with('|') && t.ends_with('|') {
            for cell in t.trim_matches('|').split('|').map(str::trim) {
                assert!(!cell.is_empty());
            }
        }
    }
}

pub fn assert_5tier_conservation(_label: &str, rep: &CatalyzeReport) {
    let proven_sum =
        rep.tcb_compiled_fns + rep.static_prover_fns + rep.async_mealy_fns + rep.host_shell_fns;
    assert_eq!(proven_sum, rep.proven_fns);
    assert_eq!(rep.proven_fns + rep.censored_fns, rep.fns_scanned);
    assert_eq!(rep.tcb_compiled_fns, rep.compiled_kernels);
    assert_eq!(
        rep.native_elf_fns + rep.mir_barrier_tcb_fns + rep.fe_fallback_tcb_fns,
        rep.tcb_compiled_fns
    );
    assert_eq!(rep.spill_count, rep.hot_spills);
    for cert in &rep.certs {
        assert_eq!(cert.spill_count, cert.hot_spills);
    }
    assert_eq!(
        rep.tissue_host_shell_fns
            + rep.tissue_async_fns
            + rep.numeric_kernel_fns
            + rep.cyclic_slice_fns,
        rep.fns_scanned
    );
    assert!(rep.tiers_conserved());
}

pub fn assert_7way_conserved(rep: &ZipfProfileReport) {
    assert!(rep.conserved);
    let proven_sum =
        rep.tcb_compiled_fns + rep.static_prover_fns + rep.async_mealy_fns + rep.host_shell_fns;
    assert_eq!(proven_sum, rep.proven_fns);
    assert_eq!(rep.proven_fns + rep.censored_fns, rep.total_fns);
    assert_eq!(
        rep.native_elf_fns + rep.mir_barrier_tcb_fns + rep.fe_fallback_tcb_fns,
        rep.tcb_compiled_fns
    );
}

pub fn shift_overflow_lines(src: &str) -> Vec<usize> {
    let rep = scan_rust_source_with_opts("test_width.rs", src, LintOptions::default());
    rep.findings
        .iter()
        .filter(|f| f.severity == Severity::Error && f.kind == LintKind::ShiftOverflow)
        .map(|f| f.line)
        .collect()
}

pub fn find_cached_dnssec_prover_src() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let entries = std::fs::read_dir(PathBuf::from(home).join(".cargo/registry/src")).ok()?;
    for reg in entries.flatten() {
        let candidate = reg.path().join("dnssec-prover-0.6.10/src");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    None
}

pub fn assert_x86_obj_bundle(
    bundle: &CertifiedFunctionBundle,
    tier: ProofTier,
    check_fma: bool,
) -> &[u8] {
    assert_eq!(bundle.opt.reg_map.spills, 0);
    assert_eq!(bundle.proof.proof_tier, tier);
    assert_eq!(bundle.proof.trust_boundary.proof_tier, tier);
    assert!(bundle.proof.trust_boundary.vex_opcode_checked);
    let obj = match &bundle.artifact {
        CertifiedArtifact::X86Object(c) => c,
        other => panic!("expected X86Object, got {other:?}"),
    };
    let klen = obj.witness.layout.code_len.min(obj.code_bytes.len());
    let code = &obj.code_bytes[..klen];
    assert!(code.contains(&0xC4));
    if check_fma {
        assert!(code.windows(4).any(|w| w[0] == 0xC4 && w[3] == 0xB8));
    }
    code
}

fn make_exec_spec(
    buf_inputs: Vec<Vec<u8>>,
    scalar_args: Vec<i64>,
    primary_out_buf: Option<u8>,
) -> ExecSpec {
    ExecSpec {
        buf_inputs,
        scalar_args,
        primary_out_buf,
        bench_iters: 1,
        batch_blocks: 1,
        ..ExecSpec::default()
    }
}

pub fn build_zipf_exec_spec(name: &str, seed: u64) -> (ExecSpec, Vec<u8>) {
    let mut rng = seed;
    let u16_le = |xs: &[u16]| to_le_bytes(xs, |v, o| o.extend_from_slice(&v.to_le_bytes()));
    let u64_le = |xs: &[u64]| to_le_bytes(xs, |v, o| o.extend_from_slice(&v.to_le_bytes()));
    let i64_le = |xs: &[i64]| to_le_bytes(xs, |v, o| o.extend_from_slice(&v.to_le_bytes()));
    match name {
        "soma_virtio_queue_avail" => {
            let mut ar = [0u16; 256];
            let mut df = [0u16; 256];
            for k in 0..256 {
                ar[k] = splitmix64(&mut rng) as u16;
                df[k] = splitmix64(&mut rng) as u16;
            }
            let avail_idx = (splitmix64(&mut rng) & 255) as u16;
            let mask = if (seed & 1) == 0 { 255u16 } else { 127u16 };
            let exp = ref_soma_virtio_queue_avail(&ar, &df, 256, avail_idx, mask);
            (
                make_exec_spec(
                    vec![u16_le(&ar), u16_le(&df)],
                    vec![256, i64::from(avail_idx), i64::from(mask)],
                    None,
                ),
                exp.to_le_bytes().to_vec(),
            )
        }
        "soma_cow_dirty_bitmap" => {
            let mut bm = [0u64; 64];
            bm.iter_mut().for_each(|w| *w = splitmix64(&mut rng));
            let exp = ref_soma_cow_dirty_bitmap(&bm, 64);
            (
                make_exec_spec(vec![u64_le(&bm)], vec![64], None),
                exp.to_le_bytes().to_vec(),
            )
        }
        "soma_memory_layout_align" => {
            let mut req = [0u64; 8];
            req.iter_mut()
                .for_each(|r| *r = (splitmix64(&mut rng) % 0x10_0000_0000) + 1);
            let mut out = [0u64; 8];
            ref_soma_memory_layout_align(&req, &mut out);
            (
                make_exec_spec(vec![u64_le(&req), vec![0u8; 64]], vec![], Some(1)),
                u64_le(&out),
            )
        }
        "zrans_crc32c_sw" => {
            let mut data = [0u8; 64];
            data.iter_mut()
                .for_each(|b| *b = splitmix64(&mut rng) as u8);
            let exp = ref_zrans_crc32c_sw(&data, 64);
            (
                make_exec_spec(vec![data.to_vec()], vec![64], None),
                exp.to_le_bytes().to_vec(),
            )
        }
        "zrans_rans_step" => {
            let (mut si, mut lu, mut rw) = ([0u32; 8], [0u32; 8], [0u32; 8]);
            for k in 0..8 {
                let r = splitmix64(&mut rng);
                si[k] = (r as u32) | 0x8000;
                lu[k] = (((r >> 32) as u32) & 0x00FF_FFFF) | (((k as u32) & 7) << 20);
                rw[k] = (r >> 16) as u32;
            }
            let (mut so, mut sy) = ([0u32; 8], [0u32; 8]);
            ref_zrans_rans_step(&si, &lu, &rw, &mut so, &mut sy);
            (
                make_exec_spec(
                    vec![
                        u32_bytes(&si),
                        u32_bytes(&lu),
                        u32_bytes(&rw),
                        vec![0u8; 32],
                        vec![0u8; 32],
                    ],
                    vec![],
                    Some(3),
                ),
                u32_bytes(&so),
            )
        }
        "zproxy_ntt_butterfly" => {
            const Q: u64 = 8_380_417;
            let (mut u, mut v, mut z) = ([0i64; 8], [0i64; 8], [0i64; 8]);
            for k in 0..8 {
                u[k] = (splitmix64(&mut rng) % Q) as i64;
                v[k] = (splitmix64(&mut rng) % Q) as i64;
                z[k] = (splitmix64(&mut rng) % Q) as i64;
            }
            let (mut oe, mut oo) = ([0i64; 8], [0i64; 8]);
            ref_zproxy_ntt_butterfly(&u, &v, &z, &mut oe, &mut oo);
            (
                make_exec_spec(
                    vec![
                        i64_le(&u),
                        i64_le(&v),
                        i64_le(&z),
                        vec![0u8; 64],
                        vec![0u8; 64],
                    ],
                    vec![],
                    Some(3),
                ),
                i64_le(&oe),
            )
        }
        "zproxy_xdp_cksum" => {
            let mut words = [0u16; 64];
            words
                .iter_mut()
                .for_each(|w| *w = splitmix64(&mut rng) as u16);
            let exp = ref_zproxy_xdp_cksum(&words, 64);
            (
                make_exec_spec(vec![u16_le(&words)], vec![64], None),
                exp.to_le_bytes().to_vec(),
            )
        }
        "nostd_memchr_u8" => {
            let mut hay = [0u8; 64];
            for b in &mut hay {
                let v = (splitmix64(&mut rng) & 0x7F) as u8;
                *b = if v == 0x5A { 0x5B } else { v };
            }
            hay[(splitmix64(&mut rng) % 50) as usize + 5] = 0x5A;
            let exp = ref_nostd_memchr_u8(&hay, 64, 0x5A) as u64;
            (
                make_exec_spec(vec![hay.to_vec()], vec![64, 0x5A], None),
                exp.to_le_bytes().to_vec(),
            )
        }
        "nostd_hex_encode" => {
            let mut src = [0u8; 8];
            src.iter_mut().for_each(|b| *b = splitmix64(&mut rng) as u8);
            let mut out = [0u16; 8];
            ref_nostd_hex_encode(&src, &mut out);
            (
                make_exec_spec(vec![src.to_vec(), vec![0u8; 16]], vec![], Some(1)),
                u16_le(&out),
            )
        }
        "nostd_utf8_ascii_scan" => {
            let mut bytes = [0u8; 64];
            bytes
                .iter_mut()
                .for_each(|b| *b = (splitmix64(&mut rng) & 0x7F) as u8);
            if (seed & 1) == 1 {
                bytes[17] |= 0x80;
            }
            let exp = ref_nostd_utf8_ascii_scan(&bytes, 64);
            (
                make_exec_spec(vec![bytes.to_vec()], vec![64], None),
                vec![exp],
            )
        }
        other => panic!("unexpected zipf kernel {other}"),
    }
}
