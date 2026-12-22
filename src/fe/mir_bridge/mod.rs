//! Real `rustc --emit=mir` ingestion bridge lowering basic-block MIR CFGs into `zero_ir::RvsdgModule`.

mod batch;
mod cfg;
mod consts;
mod consts_prim;
mod lower;
mod parse;
mod parse_place;
mod resolve;
mod standalone;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::fe::{FrontendError, parse_domain_annotations};
use crate::ir::{ElemTy, Function, RvsdgModule};

pub use batch::{cached_mir_crate_count, compile_crate_via_rustc_mir};
pub(crate) use resolve::tool_command_for_dir;
pub use standalone::compile_standalone_pure_mir;
pub(crate) use standalone::crate_rel_mod_segs;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn compile_via_rustc_mir(rs_path: &Path) -> Result<RvsdgModule, FrontendError> {
    let staged = crate::fe::rattle::stage_rattle_source(rs_path)?;
    let rs_src = fs::read_to_string(&staged.staged_path)
        .map_err(|e| FrontendError::new(format!("read {}: {e}", staged.staged_path.display())))?;
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mir_text = emit_rs_mir_to_temp(
        &staged.staged_path,
        &format!("zero_fe_{}_{id}", std::process::id()),
    )?;
    parse_mir_module_with_source(&mir_text, Some(&rs_src))
}

pub fn compile_source_via_rustc_mir(name: &str, src: &str) -> Result<RvsdgModule, FrontendError> {
    compile_source_impl(name, src, false)
}

pub fn compile_source_via_rustc_mir_permissive(
    name: &str,
    src: &str,
) -> Result<RvsdgModule, FrontendError> {
    compile_source_impl(name, src, true)
}

fn compile_source_impl(
    name: &str,
    src: &str,
    permissive: bool,
) -> Result<RvsdgModule, FrontendError> {
    let stem = format!(
        "zero_fe_src_{}_{}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let dir = std::env::temp_dir();
    let (rs_path, mir_path) = (
        dir.join(format!("{stem}.rs")),
        dir.join(format!("{stem}.mir")),
    );
    fs::write(&rs_path, src)
        .map_err(|e| FrontendError::new(format!("write {}: {e}", rs_path.display())))?;
    let res = run_rustc_emit_mir(&rs_path, &mir_path).and_then(|()| {
        let mir_text = fs::read_to_string(&mir_path)
            .map_err(|e| FrontendError::new(format!("read MIR output: {e}")))?;
        let mut module = parse_mir_module_impl(&mir_text, Some(src), permissive)?;
        if !name.is_empty() {
            module.name = name.to_owned();
        }
        Ok(module)
    });
    let _ = fs::remove_file(&rs_path);
    let _ = fs::remove_file(&mir_path);
    res
}

pub(super) fn emit_rs_mir_to_temp(
    rs_path: &Path,
    temp_stem: &str,
) -> Result<String, FrontendError> {
    let mir_path = std::env::temp_dir().join(format!("{temp_stem}.mir"));
    run_rustc_emit_mir(rs_path, &mir_path)?;
    let mir_text = fs::read_to_string(&mir_path);
    let _ = fs::remove_file(&mir_path);
    mir_text.map_err(|e| FrontendError::new(format!("read MIR output: {e}")))
}

pub(super) fn run_rustc_emit_mir(rs_path: &Path, mir_path: &Path) -> Result<(), FrontendError> {
    let cname = format!("zero_mir_{}", TEMP_COUNTER.fetch_add(1, Ordering::Relaxed));
    let dir = rs_path
        .parent()
        .filter(|p| p.is_dir())
        .map(Path::to_path_buf)
        .unwrap_or_else(std::env::temp_dir);
    let out = resolve::tool_command_for_dir(false, &dir)
        .args([
            "--crate-type",
            "lib",
            "--crate-name",
            &cname,
            "--edition",
            "2024",
            "--emit=mir",
            "-C",
            "opt-level=0",
            "-A",
            "warnings",
        ])
        .arg("-o")
        .arg(mir_path)
        .arg(rs_path)
        .output()
        .map_err(|e| FrontendError::new(format!("spawn rustc: {e}")))?;
    if !out.status.success() {
        return Err(FrontendError::new(format!(
            "rustc --emit=mir failed: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(())
}

pub fn parse_mir_module(mir_text: &str) -> Result<RvsdgModule, FrontendError> {
    parse_mir_module_impl(mir_text, None, false)
}

pub fn parse_mir_module_with_source(
    mir_text: &str,
    rs_src: Option<&str>,
) -> Result<RvsdgModule, FrontendError> {
    parse_mir_module_impl(mir_text, rs_src, false)
}

pub fn parse_mir_module_permissive(mir_text: &str) -> Result<RvsdgModule, FrontendError> {
    parse_mir_module_impl(mir_text, None, true)
}

pub fn parse_mir_module_permissive_with_source(
    mir_text: &str,
    rs_src: Option<&str>,
) -> Result<RvsdgModule, FrontendError> {
    parse_mir_module_impl(mir_text, rs_src, true)
}

fn skip_unwrappable_crate_mir_fn(name: &str) -> bool {
    if name == "main" || name.contains("::{closure#") || name.contains("::{promoted#") {
        return true;
    }
    if name.starts_with("<impl at ") {
        let tail = name.rsplit("::").next().unwrap_or("");
        if matches!(
            tail,
            "clone"
                | "clone_from"
                | "eq"
                | "ne"
                | "assert_receiver_is_total_eq"
                | "partial_cmp"
                | "cmp"
                | "fmt"
                | "hash"
                | "default"
                | "drop"
        ) {
            return true;
        }
    }
    false
}

pub fn parse_mir_crate_text(mir_text: &str) -> Result<Vec<(String, Function)>, FrontendError> {
    let mir_fns = parse::parse_all_mir_functions(mir_text, true)?;
    if mir_fns.is_empty() {
        return Err(FrontendError::new("no functions found in MIR crate dump"));
    }
    let fn_index = lower::MirFnIndex::new(&mir_fns);
    let n = mir_fns.len();
    let diag = std::env::var("ZERO_WRAP_DIAG").as_deref() == Ok("1");
    let lower_one = |idx: usize| -> Option<(String, Function)> {
        let mf = &mir_fns[idx];
        if skip_unwrappable_crate_mir_fn(&mf.name) {
            return None;
        }
        let f = match lower::lower_mir_function(mf, &mir_fns, &fn_index, None, true) {
            Ok(f) => f,
            Err(e) => {
                if diag {
                    eprintln!("zero-wrap-diag: lower {} failed: {e}", mf.name);
                }
                return None;
            }
        };
        match f.validate() {
            Ok(()) => Some((mf.name.clone(), f)),
            Err(e) => {
                if diag {
                    eprintln!("zero-wrap-diag: validate {} failed: {e}", mf.name);
                }
                None
            }
        }
    };
    let out: Vec<(String, Function)> = if n < 8 {
        (0..n).filter_map(lower_one).collect()
    } else {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .min(8)
            .min(n);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut chunks: Vec<Vec<(usize, (String, Function))>> = vec![Vec::new(); workers];
        std::thread::scope(|s| {
            for slot in &mut chunks {
                let next = &next;
                s.spawn(move || {
                    while let idx = next.fetch_add(1, Ordering::Relaxed)
                        && idx < n
                    {
                        if let Some(pair) = lower_one(idx) {
                            slot.push((idx, pair));
                        }
                    }
                });
            }
        });
        let mut indexed: Vec<_> = chunks.into_iter().flatten().collect();
        indexed.sort_by_key(|(idx, _)| *idx);
        indexed.into_iter().map(|(_, pair)| pair).collect()
    };
    if out.is_empty() {
        return Err(FrontendError::new(
            "no functions lowered successfully from MIR crate dump",
        ));
    }
    Ok(out)
}

fn parse_mir_module_impl(
    mir_text: &str,
    rs_src: Option<&str>,
    permissive: bool,
) -> Result<RvsdgModule, FrontendError> {
    let domain_map = rs_src.map(parse_domain_annotations).unwrap_or_default();
    let mir_fns = parse::parse_all_mir_functions(mir_text, permissive)?;
    if mir_fns.is_empty() {
        return Err(FrontendError::new("no functions found in MIR output"));
    }
    let fn_index = lower::MirFnIndex::new(&mir_fns);
    let mut functions = Vec::with_capacity(mir_fns.len());
    for mf in &mir_fns {
        match lower::lower_mir_function(
            mf,
            &mir_fns,
            &fn_index,
            domain_map.get(&mf.name),
            permissive,
        ) {
            Ok(f) => functions.push(f),
            Err(e) if !permissive => return Err(e),
            Err(_) => {}
        }
    }
    if functions.is_empty() {
        return Err(FrontendError::new("all functions failed MIR lowering"));
    }
    let entry = functions
        .iter()
        .position(|f| !f.name.contains("helper") && f.params.iter().all(|p| !p.ty.is_mem_token()))
        .unwrap_or(0);
    let module = RvsdgModule {
        name: functions[entry].name.clone(),
        functions,
        entry,
    };
    module
        .validate()
        .map_err(|e| FrontendError::new(format!("RVSDG validation failed: {e}")))?;
    Ok(module)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum MirTy {
    Scalar(ElemTy),
    NonZero(ElemTy),
    Ref(bool, ElemTy, Option<usize>, bool),
    NonScalarRef(bool, Option<usize>, bool),
    PtrTo(bool, Box<MirTy>),
    Tuple(Vec<MirTy>),
    Range(ElemTy),
    OptionTy(Box<MirTy>),
    Either(Box<MirTy>, Box<MirTy>),
    SliceIter(ElemTy, bool),
    Unit,
    Opaque,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum MirProj {
    Deref,
    Field(usize),
    Downcast(String),
    Index(usize),
    ConstIndex(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct MirPlace {
    pub(super) local: usize,
    pub(super) projs: Vec<MirProj>,
}

#[derive(Clone, Debug)]
pub(super) enum MirOperand {
    Copy(MirPlace),
    Move(MirPlace),
    ConstInt(i64, ElemTy),
    ConstF32(u32),
    ConstF64(u64),
    ConstUnit,
    ConstNone,
    ConstRange(i64, i64, ElemTy),
    ConstAlloc(usize, MirTy),
    ConstTable(ElemTy, usize, Vec<u8>),
    ConstOpaque,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MirBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    AddOv,
    SubOv,
    MulOv,
}

#[derive(Clone, Debug)]
pub(super) enum MirRvalue {
    Use(MirOperand),
    Binary(MirBinOp, MirOperand, MirOperand),
    UnaryNeg(MirOperand),
    UnaryNot(MirOperand),
    Cast(MirOperand, ElemTy),
    Transmute(MirOperand, ElemTy),
    PtrMetadata(MirOperand),
    Discriminant(MirPlace),
    Ref(MirPlace),
    TupleAgg(Vec<MirOperand>),
    AdtAgg(String, Vec<MirOperand>, bool),
    RangeAgg(MirOperand, MirOperand, ElemTy),
    RangeToAgg(MirOperand, ElemTy),
    RangeFromAgg(MirOperand, ElemTy),
    RepeatAgg(MirOperand, usize),
}

#[derive(Clone, Debug)]
pub(super) enum MirStmt {
    Assign(MirPlace, MirRvalue),
    StorageLive(usize),
    StorageDead(usize),
}

#[derive(Clone, Debug)]
pub(super) enum MirTerm {
    Goto(usize),
    Return,
    Unreachable,
    Assert(MirOperand, bool, String, usize),
    SwitchInt(MirOperand, Vec<(i64, usize)>, usize),
    Call(String, Vec<MirOperand>, MirPlace, usize),
    CallDiverge(String, Vec<MirOperand>, MirPlace),
    Drop(MirPlace, usize),
}

#[derive(Clone, Debug)]
pub(super) struct MirBlock {
    pub(super) id: usize,
    pub(super) is_cleanup: bool,
    pub(super) stmts: Vec<MirStmt>,
    pub(super) term: MirTerm,
}

#[derive(Clone, Debug)]
pub(super) struct MirFieldHint {
    pub(super) place: MirPlace,
    pub(super) ty: MirTy,
}

#[derive(Clone, Debug)]
pub(super) struct MirLocalDecl {
    pub(super) ty: MirTy,
    pub(super) raw_ty: String,
    pub(super) debug_name: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) struct MirFn {
    pub(super) name: String,
    pub(super) arg_count: usize,
    pub(super) locals: Vec<MirLocalDecl>,
    pub(super) blocks: Vec<MirBlock>,
    pub(super) field_hints: Vec<MirFieldHint>,
    pub(super) allocs: BTreeMap<usize, Vec<u8>>,
}
