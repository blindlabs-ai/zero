//! Head-to-head Zen 2 benchmark harness comparing `zero`, `rustc -O3`, optional `zero-cc`,
//! and 1T `scipy_cblas_sgemm` (`CLOCK_MONOTONIC_RAW`).

#![forbid(unsafe_code)]

#[path = "bench_h2h_driver_c.rs"]
mod bench_h2h_driver_c;

use self::bench_h2h_driver_c::build_c_driver_source;
use crate::cli::bench_h2h_driver::RUSTC_H2H_LIB_SRC;
use crate::cli::bench_kernels::{BENCH_KERNELS, BenchKernelSpec, H2H_BENCH_KERNELS};
use crate::cli::bench_multiblock::{
    build_backward_deque_idx_16_ir, build_byte_cmp_ct_128_ir, build_sgemm_f32_const_ir,
    build_strip_mined_slice_acc_ir, build_strip_mined_slice_xor_map_u32_ir,
    build_u8_theta_map_xor_ir, build_wtx_mask_xor_32_u32_ir, detect_zen2_ghz,
};
use crate::cli::h2h_soma::count_inner_loop_cond_branches;
use crate::cli::{CertifiedArtifact, CompileTarget, compile_and_verify_function};
use crate::ir::{ArchProfile, ElemTy, Function, ProofTier};
use crate::opt::batch_lift_0d_to_1d;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{env, fs};

static H2H_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H2hFormat {
    Text,
    Md,
    Json,
}

impl H2hFormat {
    pub fn parse(val: &str) -> Result<Self, String> {
        match val {
            "text" => Ok(Self::Text),
            "md" | "markdown" => Ok(Self::Md),
            "json" => Ok(Self::Json),
            other => Err(format!("unknown format `{other}` (expected md|json|text)")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct H2hRow {
    pub category: String,
    pub kernel: String,
    pub key: String,
    pub elems: usize,
    pub zero_ns: f64,
    pub rustc_ns: f64,
    pub zero_cc_ns: Option<f64>,
    pub zero_cc_note: String,
    pub tcb_us: f64,
    pub insns: usize,
    pub vex_c4: bool,
    pub spills: usize,
    pub proof_tier: ProofTier,
    pub zero_best_ns: Option<f64>,
    pub openblas_ns: Option<f64>,
    pub openblas_best_ns: Option<f64>,
    pub f_meas_ghz: Option<f64>,
    pub max_err: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct H2hReport {
    pub nominal_ghz: f64,
    pub zero_cc_available: bool,
    pub openblas_available: bool,
    pub rows: Vec<H2hRow>,
}

pub(crate) struct TempDirGuard(pub(crate) PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) struct CompiledZeroObj {
    pub(crate) path: PathBuf,
    pub(crate) tcb_us: f64,
    pub(crate) insns: usize,
    pub(crate) vex_c4: bool,
    pub(crate) has_fma: bool,
    pub(crate) spills: usize,
    pub(crate) hot_spills: usize,
    pub(crate) b_inner: u32,
    pub(crate) proof_tier: ProofTier,
    pub(crate) optimized_func: Function,
}

#[derive(Clone, Copy)]
struct SgemmExtra {
    zero_best_ns: f64,
    openblas_ns: Option<f64>,
    openblas_best_ns: Option<f64>,
    f_meas_ghz: Option<f64>,
    max_err: f64,
}

type Meta = (f64, usize, bool, usize, ProofTier);

struct KernelMeta {
    cat: &'static str,
    kernel: &'static str,
    key: &'static str,
    elems: usize,
    meta: Meta,
    zcc_note: &'static str,
}

fn meta_of(c: &CompiledZeroObj) -> Meta {
    (c.tcb_us, c.insns, c.vex_c4, c.spills, c.proof_tier)
}

fn mk_row(
    cat: &str,
    kernel: &str,
    key: String,
    elems: usize,
    t: (f64, f64, Option<f64>),
    note: String,
    m: Meta,
    ex: Option<SgemmExtra>,
) -> H2hRow {
    H2hRow {
        category: cat.to_owned(),
        kernel: kernel.to_owned(),
        key,
        elems,
        zero_ns: t.0,
        rustc_ns: t.1,
        zero_cc_ns: t.2,
        zero_cc_note: note,
        tcb_us: m.0,
        insns: m.1,
        vex_c4: m.2,
        spills: m.3,
        proof_tier: m.4,
        zero_best_ns: ex.map(|e| e.zero_best_ns),
        openblas_ns: ex.and_then(|e| e.openblas_ns),
        openblas_best_ns: ex.and_then(|e| e.openblas_best_ns),
        f_meas_ghz: ex.and_then(|e| e.f_meas_ghz),
        max_err: ex.map(|e| e.max_err),
    }
}

fn probe_conda_openblas_in(prefix: &Path) -> Option<String> {
    let lib_dir = prefix.join("lib");
    let direct = lib_dir.join("libopenblas.so");
    if direct.exists() {
        return Some(direct.to_string_lossy().into_owned());
    }
    let Ok(entries) = fs::read_dir(&lib_dir) else {
        return None;
    };
    let mut py_dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("python"))
        })
        .collect();
    py_dirs.sort();
    for py_dir in py_dirs.into_iter().rev() {
        let cand = py_dir.join("site-packages/scipy_openblas32/lib/libscipy_openblas.so");
        if cand.exists() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }
    None
}

fn resolve_openblas_lib_path() -> Option<String> {
    if let Some(val) = env::var_os("ZERO_OPENBLAS_LIB").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(val);
        if p.exists() {
            return Some(p.to_string_lossy().into_owned());
        }
    }
    if let Some(prefix) = env::var_os("CONDA_PREFIX").filter(|v| !v.is_empty())
        && let Some(found) = probe_conda_openblas_in(Path::new(&prefix))
    {
        return Some(found);
    }
    if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
        let home_dir = Path::new(&home);
        for env_name in ["miniconda3", "anaconda3"] {
            if let Some(found) = probe_conda_openblas_in(&home_dir.join(env_name)) {
                return Some(found);
            }
        }
    }
    for sys_path in [
        "/usr/lib/x86_64-linux-gnu/libopenblas.so",
        "/usr/lib/x86_64-linux-gnu/libopenblas.so.0",
        "/usr/lib/libopenblas.so",
        "/usr/local/lib/libopenblas.so",
    ] {
        if Path::new(sys_path).exists() {
            return Some(sys_path.to_owned());
        }
    }
    None
}

pub(crate) fn compile_zero_obj(
    work_dir: &Path,
    tag: &str,
    func: &Function,
) -> Result<CompiledZeroObj, String> {
    let b = compile_and_verify_function(func, ArchProfile::X86_64Avx2, &CompileTarget::X86Object)?;
    let (spills, hot_spills) = (b.opt.reg_map.spills, b.opt.reg_map.hot_spills);
    if spills != 0 {
        return Err(format!("non-zero spills ({spills}) on {}", func.name));
    }
    let obj = match b.artifact {
        CertifiedArtifact::X86Object(c) => c,
        _ => return Err(format!("expected X86Object for {}", func.name)),
    };
    let code = &obj.code_bytes[..obj.witness.layout.code_len.min(obj.code_bytes.len())];
    let path = work_dir.join(format!("zero_{tag}.o"));
    fs::write(&path, &obj.elf_bytes).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(CompiledZeroObj {
        path,
        tcb_us: b.tcb_check_ns as f64 / 1_000.0,
        insns: obj.witness.blocks.iter().map(|bl| bl.instrs.len()).sum(),
        vex_c4: code.contains(&0xC4),
        has_fma: code.windows(4).any(|w| w[0] == 0xC4 && w[3] == 0xB8),
        spills,
        hot_spills,
        b_inner: count_inner_loop_cond_branches(code),
        proof_tier: b.proof.trust_boundary.proof_tier,
        optimized_func: b.opt.optimized.func,
    })
}

pub(crate) fn compile_rustc_src_to_staticlib(
    dir: &Path,
    rs_name: &str,
    lib_name: &str,
    src: &str,
) -> Result<PathBuf, String> {
    let (rs, lib) = (dir.join(rs_name), dir.join(lib_name));
    fs::write(&rs, src).map_err(|e| format!("write rustc src: {e}"))?;
    let args = [
        "--edition",
        "2021",
        "-C",
        "opt-level=3",
        "-C",
        "target-cpu=native",
        "--crate-type",
        "staticlib",
    ];
    let out = Command::new("rustc")
        .args(args)
        .arg(&rs)
        .arg("-o")
        .arg(&lib)
        .output()
        .map_err(|e| format!("spawn rustc: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "rustc staticlib failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(lib)
}

fn compile_zero_cc_objects(
    dir: &Path,
    zcc: &Path,
    kernels: &[BenchKernelSpec],
) -> Result<(Vec<PathBuf>, BTreeMap<String, String>), String> {
    let (mut objs, mut notes) = (Vec::new(), BTreeMap::new());
    for sp in kernels {
        if sp.is_cyclic {
            notes.insert(
                sp.name.to_owned(),
                "unsupported (no pure kernels found)".to_owned(),
            );
            continue;
        }
        let (rs, obj) = (
            dir.join(format!("zcc_{}.rs", sp.name)),
            dir.join(format!("zcc_{}.o", sp.name)),
        );
        fs::write(&rs, sp.source).map_err(|e| format!("write zcc src: {e}"))?;
        let out = Command::new(zcc)
            .arg(&rs)
            .arg("--emit-elf")
            .arg(&obj)
            .output()
            .map_err(|e| format!("spawn zero-cc {}: {e}", zcc.display()))?;
        let note = if out.status.success() && obj.exists() {
            objs.push(obj);
            "zen2_rome"
        } else {
            "unsupported"
        };
        notes.insert(sp.name.to_owned(), note.to_owned());
    }
    Ok((objs, notes))
}

fn parse_f64(s: &str, lbl: &str) -> Result<f64, String> {
    s.parse().map_err(|e| format!("parse {lbl}: {e}"))
}

fn execute_h2h_bench_with_mode(zero_cc_bin: Option<&Path>, w8: bool) -> Result<H2hReport, String> {
    let seq = H2H_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("zero_h2h_{}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let _guard = TempDirGuard(dir.clone());
    let kernels = if w8 { H2H_BENCH_KERNELS } else { BENCH_KERNELS };
    let (mut objs, mut z0, mut z0b) = (Vec::new(), BTreeMap::new(), BTreeMap::new());
    for sp in kernels {
        let m = if sp.is_cyclic {
            crate::fe::compile_source_via_rustc_mir(sp.name, sp.source)
                .map_err(|e| format!("mir {}: {e}", sp.name))?
        } else {
            crate::fe::parse_rust_module(sp.source).map_err(|e| format!("fast {}: {e}", sp.name))?
        };
        let c = compile_zero_obj(&dir, sp.name, &m.functions[0])?;
        if !sp.is_cyclic
            && !matches!(sp.name, "rans_refill_branchless" | "day_of_year_bits")
            && !c.vex_c4
        {
            return Err(format!("{} missing 0xC4 VEX AVX2 prefix", sp.name));
        }
        let mt = meta_of(&c);
        objs.push(c.path);
        z0.insert(sp.name.to_owned(), mt);
        if sp.is_cyclic {
            z0b.insert(sp.name.to_owned(), mt);
        } else {
            let lifted = batch_lift_0d_to_1d(&c.optimized_func)
                .map_err(|e| format!("batch_lift {}: {e}", sp.name))?;
            let bc = compile_zero_obj(&dir, &format!("{}_batch", sp.name), &lifted)?;
            if !bc.vex_c4 {
                return Err(format!("{}_batch missing 0xC4 VEX AVX2 prefix", sp.name));
            }
            let bm = meta_of(&bc);
            objs.push(bc.path);
            z0b.insert(sp.name.to_owned(), bm);
        }
    }
    let k1d = [
        (
            "1D",
            "cyclic_slice_acc (N=4096)",
            "1d:cyclic_slice_acc_4096",
            4096,
            build_strip_mined_slice_acc_ir("cyclic_slice_acc_1d", ElemTy::I64),
        ),
        (
            "1D",
            "slice_acc_i32 (N=4096)",
            "1d:slice_acc_i32_4096",
            4096,
            build_strip_mined_slice_acc_ir("slice_acc_i32", ElemTy::I32),
        ),
        (
            "1D",
            "slice_xor_map_u32 (N=4096)",
            "1d:slice_xor_map_u32_4096",
            4096,
            build_strip_mined_slice_xor_map_u32_ir(Some(4096)),
        ),
        (
            "1D",
            "u8_theta_map_xor (N=4096)",
            "1d:u8_theta_map_xor_4096",
            4096,
            build_u8_theta_map_xor_ir(Some(4096)),
        ),
        (
            "1D_4BLK",
            "byte_cmp_ct_128 (u8x32 x4)",
            "1d_batch:byte_cmp_ct_128",
            128,
            build_byte_cmp_ct_128_ir(),
        ),
        (
            "1D_4BLK",
            "backward_deque_idx_16 (i64x4 x4)",
            "1d_batch:backward_deque_idx_16",
            16,
            build_backward_deque_idx_16_ir(),
        ),
        (
            "1D_4BLK",
            "wtx_mask_xor_32_u32 (u32x8 x4)",
            "1d_batch:wtx_mask_xor_32_u32",
            32,
            build_wtx_mask_xor_32_u32_ir(),
        ),
    ];
    let mut extra = Vec::new();
    for (cat, kernel, key, elems, func) in &k1d {
        let c = compile_zero_obj(&dir, &key.replace(':', "_"), func)?;
        if !c.vex_c4 {
            return Err(format!("{kernel} missing 0xC4 VEX AVX2 prefix"));
        }
        let meta = meta_of(&c);
        objs.push(c.path);
        extra.push(KernelMeta {
            cat,
            kernel,
            key,
            elems: *elems,
            meta,
            zcc_note: "unsupported (no pure kernels found)",
        });
    }
    let mut k2d = vec![
        ("sgemm_f32 (64x64x64)", "2d:sgemm_f32_64x64x64", 64, 4096),
        (
            "sgemm_f32 (128x128x128)",
            "2d:sgemm_f32_128x128x128",
            128,
            16_384,
        ),
        (
            "sgemm_f32 (256x256x256)",
            "2d:sgemm_f32_256x256x256",
            256,
            65_536,
        ),
    ];
    if w8 {
        k2d.push((
            "sgemm_f32 (512x512x512)",
            "2d:sgemm_f32_512x512x512",
            512,
            262_144,
        ));
    }
    for (kernel, key, dim, elems) in k2d {
        let c = compile_zero_obj(
            &dir,
            &format!("sgemm_{dim}"),
            &build_sgemm_f32_const_ir(dim, dim, dim),
        )?;
        if !c.vex_c4 || !c.has_fma || c.insns < 40 {
            return Err(format!(
                "{kernel} failed AVX2+FMA3 SGEMM micro-kernel guard (vex_c4={}, has_fma={}, insns={})",
                c.vex_c4, c.has_fma, c.insns
            ));
        }
        let meta = meta_of(&c);
        objs.push(c.path);
        extra.push(KernelMeta {
            cat: "2D",
            kernel,
            key,
            elems,
            meta,
            zcc_note: "AVX-512 only (unsupported on Zen 2)",
        });
    }
    let rlib =
        compile_rustc_src_to_staticlib(&dir, "rustc_h2h.rs", "librustc_h2h.a", RUSTC_H2H_LIB_SRC)?;
    let (zobjs, znotes) = match zero_cc_bin.filter(|p| p.exists()) {
        Some(bin) => compile_zero_cc_objects(&dir, bin, kernels)?,
        None => (Vec::new(), BTreeMap::new()),
    };
    let (has_zcc, ob_path) = (!zobjs.is_empty(), resolve_openblas_lib_path());
    let (c_path, exe) = (dir.join("h2h_driver.c"), dir.join("h2h_driver"));
    let c_src = build_c_driver_source(has_zcc, ob_path.as_deref(), w8);
    let c_tmp = dir.join(format!(
        "h2h_driver.c.tmp.{}.{}",
        std::process::id(),
        H2H_TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let mut c_opts = fs::OpenOptions::new();
    c_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        c_opts.mode(0o600);
    }
    let mut c_file = c_opts
        .open(&c_tmp)
        .map_err(|e| format!("create c temp: {e}"))?;
    if let Err(e) = c_file.write_all(c_src.as_bytes()) {
        drop(c_file);
        let _ = fs::remove_file(&c_tmp);
        return Err(format!("write c: {e}"));
    }
    drop(c_file);
    if let Err(e) = fs::rename(&c_tmp, &c_path) {
        let _ = fs::remove_file(&c_tmp);
        return Err(format!("commit c driver: {e}"));
    }
    let cc = Command::new("cc")
        .args(["-O3", "-march=native"])
        .arg(&c_path)
        .args(&objs)
        .args(&zobjs)
        .arg(&rlib)
        .args(["-lm", "-ldl", "-o"])
        .arg(&exe)
        .output()
        .map_err(|e| format!("spawn cc: {e}"))?;
    if !cc.status.success() {
        return Err(format!(
            "cc link failed: {}",
            String::from_utf8_lossy(&cc.stderr)
        ));
    }
    let run = Command::new(&exe)
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()
        .map_err(|e| format!("exec h2h_driver: {e}"))?;
    if !run.status.success() {
        return Err(format!(
            "h2h_driver failed: {}",
            String::from_utf8_lossy(&run.stderr)
        ));
    }
    let (mut timings, mut sgemm) = (BTreeMap::new(), BTreeMap::new());
    for line in String::from_utf8_lossy(&run.stdout).lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 5 && p[0] == "H2H" {
            let (z, r, c) = (
                parse_f64(p[2], "zero_ns")?,
                parse_f64(p[3], "rustc_ns")?,
                parse_f64(p[4], "zcc_ns")?,
            );
            timings.insert(p[1].to_owned(), (z, r, (c >= 0.0).then_some(c)));
        } else if p.len() == 9 && p[0] == "H2H2D" {
            let (zb, om, ob, fm, me) = (
                parse_f64(p[3], "z_best")?,
                parse_f64(p[5], "o_med")?,
                parse_f64(p[6], "o_best")?,
                parse_f64(p[7], "f_meas")?,
                parse_f64(p[8], "max_err")?,
            );
            sgemm.insert(
                p[1].to_owned(),
                SgemmExtra {
                    zero_best_ns: zb,
                    openblas_ns: (om >= 0.0).then_some(om),
                    openblas_best_ns: (ob >= 0.0).then_some(ob),
                    f_meas_ghz: (fm > 0.0).then_some(fm),
                    max_err: me,
                },
            );
        }
    }
    let mut rows = Vec::new();
    for (mode, cat, map) in [("0d_1", "0D_1CALL", &z0), ("0d_16k", "0D_16K", &z0b)] {
        for sp in kernels {
            let key = format!("{mode}:{}", sp.name);
            let &t = timings
                .get(&key)
                .ok_or_else(|| format!("missing timing row for {key}"))?;
            let note = znotes
                .get(sp.name)
                .cloned()
                .unwrap_or_else(|| "not invoked".to_owned());
            rows.push(mk_row(cat, sp.name, key, 8, t, note, map[sp.name], None));
        }
    }
    for m in extra {
        let &t = timings
            .get(m.key)
            .ok_or_else(|| format!("missing timing row for {}", m.key))?;
        let note = if has_zcc { m.zcc_note } else { "not invoked" }.to_owned();
        rows.push(mk_row(
            m.cat,
            m.kernel,
            m.key.to_owned(),
            m.elems,
            t,
            note,
            m.meta,
            sgemm.get(m.key).copied(),
        ));
    }
    Ok(H2hReport {
        nominal_ghz: detect_zen2_ghz(),
        zero_cc_available: has_zcc,
        openblas_available: ob_path.is_some() && sgemm.values().any(|e| e.openblas_ns.is_some()),
        rows,
    })
}

pub fn execute_h2h_bench(zero_cc_bin: Option<&Path>) -> Result<H2hReport, String> {
    execute_h2h_bench_with_mode(zero_cc_bin, false)
}

pub fn execute_h2h_bench_v4(zero_cc_bin: Option<&Path>) -> Result<H2hReport, String> {
    execute_h2h_bench_with_mode(zero_cc_bin, true)
}

pub fn run_h2h_bench(zero_cc_bin: Option<&Path>, format: H2hFormat) -> Result<String, String> {
    let rep = execute_h2h_bench_v4(zero_cc_bin)?;
    let zipf = crate::cli::h2h_zipf::execute_zipf_h2h_bench(zero_cc_bin)?;
    let mut base = format_h2h_report(&rep, format);
    let frag =
        crate::cli::h2h_zipf::format_zipf_h2h_section(&zipf, matches!(format, H2hFormat::Json));
    if matches!(format, H2hFormat::Json) && base.ends_with('}') {
        base.pop();
        let _ = write!(base, ",{frag}}}");
    } else if !matches!(format, H2hFormat::Json) {
        base.push_str(&frag);
    }
    Ok(base)
}

#[must_use]
pub fn build_h2h_driver_sources_for_test(
    zcc: bool,
    ob: Option<&str>,
    w8: bool,
) -> (String, String) {
    (
        RUSTC_H2H_LIB_SRC.to_owned(),
        build_c_driver_source(zcc, ob, w8),
    )
}

pub(crate) fn opt_f64_json(v: Option<f64>, prec: usize) -> String {
    v.map_or_else(|| "null".to_owned(), |x| format!("{x:.prec$}"))
}

#[must_use]
pub fn format_h2h_report(rep: &H2hReport, format: H2hFormat) -> String {
    let (ng, za, oa) = (
        rep.nominal_ghz,
        rep.zero_cc_available,
        rep.openblas_available,
    );
    if matches!(format, H2hFormat::Json) {
        let mut s = format!(
            "{{\"nominal_ghz\":{ng:.2},\"zero_cc_available\":{za},\"openblas_available\":{oa},\"rows\":["
        );
        for (i, r) in rep.rows.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let (zc, zb, ob, obb, fm) = (
                opt_f64_json(r.zero_cc_ns, 4),
                opt_f64_json(r.zero_best_ns, 4),
                opt_f64_json(r.openblas_ns, 4),
                opt_f64_json(r.openblas_best_ns, 4),
                opt_f64_json(r.f_meas_ghz, 4),
            );
            let me = r
                .max_err
                .map_or_else(|| "null".to_owned(), |e| format!("{e:.6e}"));
            let (ct, kn, el, zn, rn, note, tu, ins, vx, sp, pt) = (
                &r.category,
                &r.kernel,
                r.elems,
                r.zero_ns,
                r.rustc_ns,
                &r.zero_cc_note,
                r.tcb_us,
                r.insns,
                r.vex_c4,
                r.spills,
                r.proof_tier.as_str(),
            );
            let _ = write!(
                s,
                "{{\"category\":\"{ct}\",\"kernel\":\"{kn}\",\"elems\":{el},\"zero_ns\":{zn:.4},\"rustc_ns\":{rn:.4},\"zero_cc_ns\":{zc},\"zero_cc_note\":\"{note}\",\"tcb_us\":{tu:.2},\"insns\":{ins},\"vex_c4\":{vx},\"spills\":{sp},\"proof_tier\":\"{pt}\",\"zero_best_ns\":{zb},\"openblas_ns\":{ob},\"openblas_best_ns\":{obb},\"f_meas_ghz\":{fm},\"max_err\":{me}}}"
            );
        }
        s.push_str("]}");
        return s;
    }
    let mut s = format!(
        "# Zero Zen 2 Head-to-Head Benchmark (nominal_ghz={ng:.2}, zero_cc={za}, openblas_1t={oa})\n\n\
         | Category | Kernel | rustc -O3 (ns) | zero (ns) | zero vs rustc | zero-cc (ns) | Metric | Proof Tier | TCB (us) | Insns | 0xC4 VEX | Spills |\n\
         |---|---|---:|---:|---:|---:|---|---|---:|---:|:---:|---:|\n"
    );
    for r in &rep.rows {
        let spd = r.rustc_ns * r.zero_ns.max(0.001).recip();
        let zcs = r
            .zero_cc_ns
            .map_or_else(|| r.zero_cc_note.clone(), |v| format!("{v:.3}"));
        let met = if r.category == "2D" {
            let d = (r.elems as f64).sqrt().round();
            let fl = 2.0 * d * d * d;
            let inv_z = r.zero_ns.max(1.0).recip();
            let inv_r = r.rustc_ns.max(1.0).recip();
            let (gz, gr) = (fl * inv_z, fl * inv_r);
            if let (Some(ob), Some(fg)) = (r.openblas_ns, r.f_meas_ghz) {
                let (pk, vo) = ((100.0 * gz) * (32.0 * fg).max(1.0).recip(), ob * inv_z);
                format!("{gz:.2} vs {gr:.2} GF/s ({vo:.3}x OB, {pk:.1}% Peak)")
            } else {
                format!("{gz:.2} vs {gr:.2} GF/s")
            }
        } else if r.category.starts_with("1D") {
            let inv_e = (r.elems as f64).recip();
            let (zc, rc) = ((r.zero_ns * ng) * inv_e, (r.rustc_ns * ng) * inv_e);
            format!("{zc:.3} vs {rc:.3} c/e")
        } else {
            "BIT-EXACT".to_owned()
        };
        let (ct, kn, rn, zn, pt, tu, ins, vx, sp) = (
            &r.category,
            &r.kernel,
            r.rustc_ns,
            r.zero_ns,
            r.proof_tier.as_str(),
            r.tcb_us,
            r.insns,
            if r.vex_c4 { "YES" } else { "NO" },
            r.spills,
        );
        let _ = writeln!(
            s,
            "| {ct} | `{kn}` | {rn:.3} | {zn:.3} | {spd:.2}x | {zcs} | {met} | `{pt}` | {tu:.1} | {ins} | {vx} | {sp} |"
        );
    }
    let sg: Vec<_> = rep
        .rows
        .iter()
        .filter(|r| r.category == "2D" && r.openblas_ns.is_some())
        .collect();
    if !sg.is_empty() {
        s.push_str("\n## 2D SGEMM vs 1T OpenBLAS (scipy_cblas_sgemm, 7-Round Interleaved)\n\n\
         | Dim | zero med (GF/s) | OB 1T med (GF/s) | med vs OB | zero best (GF/s) | OB 1T best (GF/s) | best vs OB | rustc ikj (GF/s) | F_meas (GHz) | Peak_meas (32*F) | % Peak_meas | max_err |\n\
         |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for r in sg {
            let d = (r.elems as f64).sqrt().round();
            let fl = 2.0 * d * d * d;
            let inv_z = r.zero_ns.max(1.0).recip();
            let inv_zb = match r.zero_best_ns {
                Some(v) => v.max(1.0).recip(),
                None => inv_z,
            };
            let inv_om = match r.openblas_ns {
                Some(v) => v.max(1.0).recip(),
                None => inv_z,
            };
            let inv_ob = match r.openblas_best_ns {
                Some(v) => v.max(1.0).recip(),
                None => inv_z,
            };
            let inv_r = r.rustc_ns.max(1.0).recip();
            let (zm, zb) = (fl * inv_z, fl * inv_zb);
            let (om, ob) = (fl * inv_om, fl * inv_ob);
            let (rm, fg) = (fl * inv_r, r.f_meas_ghz.unwrap_or(ng));
            let (pk, me) = (32.0 * fg, r.max_err.unwrap_or(0.0));
            let (pc, mo, bo, di) = (
                (100.0 * zm) * pk.max(1.0).recip(),
                zm * om.max(0.001).recip(),
                zb * ob.max(0.001).recip(),
                d as usize,
            );
            let _ = writeln!(
                s,
                "| {di} | {zm:.2} | {om:.2} | {mo:.3}x | {zb:.2} | {ob:.2} | {bo:.3}x | {rm:.2} | {fg:.3} | {pk:.2} | {pc:.1}% | {me:.2e} |"
            );
        }
    }
    s
}
