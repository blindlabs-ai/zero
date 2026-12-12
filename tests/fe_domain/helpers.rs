#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use zero::fe::{
    FrontendError, compile_source_via_rustc_mir, compile_source_via_rustc_mir_permissive,
    parse_mir_crate_text, parse_mir_module, parse_mir_module_permissive, parse_rust_fn_permissive,
};
use zero::ir::host_effect::is_unlowered_pure_tag;
use zero::ir::{
    ArchProfile, ElemTy, Function, HostOracle, NodeId, Op, ProofTier, ReducedState, RegionId,
    RegionInvariant, RvsdgModule, SafetyWitness, ValueDomain,
};

pub use super::rng::splitmix64;
pub use super::workspace::workspace_root;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!("zero_fe_v0303_{tag}_{}_{id}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn write_crate_file(root: &Path, rel: &str, body: &str) {
    let full = root.join(rel);
    if let Some(p) = full.parent() {
        fs::create_dir_all(p).unwrap();
    }
    fs::write(full, body).unwrap();
}

fn matches_fn_name(cand: &str, name: &str) -> bool {
    cand == name || cand.strip_suffix(name).is_some_and(|p| p.ends_with("::"))
}

pub fn find_fn<'a>(m: &'a RvsdgModule, name: &str) -> &'a Function {
    m.functions
        .iter()
        .find(|f| matches_fn_name(&f.name, name))
        .expect(name)
}

pub fn find_fn_suffix<'a>(fns: &'a [(String, Function)], suf: &str) -> &'a Function {
    fns.iter()
        .find(|(n, _)| matches_fn_name(n, suf))
        .map(|(_, f)| f)
        .expect(suf)
}

pub fn count_ops<F: Fn(&Op) -> bool>(f: &Function, pred: F) -> usize {
    f.nodes.iter().filter(|n| pred(&n.op)).count()
}

pub fn host_tags(f: &Function) -> Vec<u16> {
    f.nodes
        .iter()
        .filter_map(|n| match n.op {
            Op::HostEffect { op_tag, .. } => Some(op_tag),
            _ => None,
        })
        .collect()
}

pub fn unlowered_pure_tags(f: &Function) -> Vec<u16> {
    host_tags(f)
        .into_iter()
        .filter(|&t| is_unlowered_pure_tag(t))
        .collect()
}

pub fn host_effect_count(f: &Function) -> usize {
    count_ops(f, |op| matches!(op, Op::HostEffect { .. }))
}

pub fn find_thetas(f: &Function) -> Vec<usize> {
    f.nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| matches!(n.op, Op::Theta { .. }).then_some(i))
        .collect()
}

pub fn unguarded_ops(f: &Function, shifts_only: bool) -> (usize, usize) {
    let (mut tot, mut ung) = (0usize, 0usize);
    for reg in &f.regions {
        for &nid in &reg.nodes {
            let is_hit = match f.nodes[nid].op {
                Op::Shl(..) | Op::Shr(..) | Op::Ushr(..) => true,
                Op::Div(..) | Op::Rem(..) => !shifts_only,
                _ => false,
            };
            if is_hit {
                tot += 1;
                ung += usize::from(!reg.proof_guards.contains_key(&nid));
            }
        }
    }
    (tot, ung)
}

pub fn top_safety_witness(f: &Function) -> SafetyWitness {
    let mut regions = BTreeMap::new();
    for reg in &f.regions {
        let inv = RegionInvariant {
            region: reg.id,
            entry_state: ReducedState::top(),
            exit_state: ReducedState::top(),
            loop_invariant: None,
        };
        regions.insert(reg.id, inv);
    }
    SafetyWitness {
        function_name: f.name.clone(),
        regions,
        obligations: Vec::new(),
    }
}

pub fn effect_density_permille(f: &Function) -> u32 {
    let n = f.nodes.len();
    if n == 0 {
        0
    } else {
        ((host_effect_count(f) as u128 * 1000) / n as u128) as u32
    }
}

pub fn verify_mir_barrier(f: &Function, arch: ArchProfile) {
    let opt = zero::opt::prove_and_optimize(f, arch).unwrap();
    let of = &opt.optimized.func;
    let pw = Some(&opt.post_fixpoint.witness);
    let rm = Some(&opt.reg_map);
    let low = zero::asm::select_function(of, pw, rm, arch).unwrap();
    let comp = zero::asm::compile_x86_64_object(&low).unwrap();
    let m0 = RvsdgModule::single(f.clone());
    let m1 = RvsdgModule::single(opt.optimized.func);
    let pr = zero::tcb::verify_all(
        &m0,
        &m1,
        &opt.pre_fixpoint.witness,
        &opt.trace,
        &comp.witness,
    )
    .unwrap();
    assert_eq!(pr.trust_boundary.proof_tier, ProofTier::MirBarrierSafety);
    assert_ne!(pr.trust_boundary.proof_tier, ProofTier::BitExactQFBV);
    assert!(pr.trust_boundary.host_effect_count > 0 && pr.obligations_checked > 0);
}

pub fn eval_entry_domains(f: &Function, arg_doms: &[ValueDomain]) -> ReducedState {
    let mut st = ReducedState::top();
    let reg = &f.regions[f.root_region];
    for (i, &aid) in reg.arguments.iter().enumerate() {
        let d = arg_doms
            .get(i)
            .copied()
            .unwrap_or_else(|| f.nodes[aid].ty.natural_domain());
        st.values.insert(aid, d);
    }
    for &nid in &reg.nodes {
        let node = &f.nodes[nid];
        let d = match node.op {
            Op::Select { cond, t_val, f_val } => {
                if let Some(tr) = f.eval_rel_bool(&st, cond) {
                    let ch = if tr { t_val } else { f_val };
                    zero::ir::wrap_domain_to_ty(st.domain(ch), node.ty)
                } else {
                    let (mut ts, mut fs) = (st.clone(), st.clone());
                    f.refine_pred_state(&mut ts, cond, true);
                    f.refine_pred_state(&mut fs, cond, false);
                    let j = match (ts.is_bottom(), fs.is_bottom()) {
                        (false, false) => ts.domain(t_val).join(fs.domain(f_val)),
                        (false, true) => ts.domain(t_val),
                        (true, false) => fs.domain(f_val),
                        (true, true) => ValueDomain::empty(),
                    };
                    zero::ir::wrap_domain_to_ty(j, node.ty)
                }
            }
            _ => zero::ir::eval_op_domain(&node.op, node.ty, &st, &f.bufs),
        };
        st.values.insert(nid, d);
    }
    st
}

pub fn push_host(f: &mut Function, r: RegionId, mem: NodeId, tag: u16) -> NodeId {
    let op = Op::HostEffect {
        mem,
        op_tag: tag,
        args: Vec::new(),
    };
    f.push_node(r, ElemTy::MemToken, op)
}

pub fn push_proj(f: &mut Function, r: RegionId, ty: ElemTy, owner: NodeId, index: usize) -> NodeId {
    f.push_node(r, ty, Op::Project { owner, index })
}

pub fn mir_fmt(src: &str) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    let cs: Vec<char> = src.chars().collect();
    let (mut i, mut in_str, mut brk) = (0usize, false, 0usize);
    while i < cs.len() {
        let c = cs[i];
        if in_str {
            out.push(c);
            if c == '\\' && i + 1 < cs.len() {
                i += 1;
                out.push(cs[i]);
            } else if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if c == '[' {
            brk += 1;
        } else if c == ']' && brk > 0 {
            brk -= 1;
        }
        if brk == 0 && i + 1 < cs.len() {
            match (c, cs[i + 1]) {
                (';', ' ') => {
                    out.push_str(";\n");
                    i += 2;
                    continue;
                }
                ('{', ' ') => {
                    out.push_str("{\n");
                    i += 2;
                    continue;
                }
                (' ', '}') => {
                    out.push_str("\n}");
                    i += 2;
                    continue;
                }
                ('}', ' ') => {
                    out.push_str("}\n");
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

pub fn pmir(src: &str) -> Result<RvsdgModule, FrontendError> {
    parse_mir_module(&mir_fmt(src))
}
pub fn pmirp(src: &str) -> Result<RvsdgModule, FrontendError> {
    parse_mir_module_permissive(&mir_fmt(src))
}
pub fn pmir_crate(src: &str) -> Result<Vec<(String, Function)>, FrontendError> {
    parse_mir_crate_text(&mir_fmt(src))
}
pub fn cmir(n: &str, s: &str) -> RvsdgModule {
    compile_source_via_rustc_mir(n, s).expect(n)
}
pub fn cmirp(n: &str, s: &str) -> RvsdgModule {
    compile_source_via_rustc_mir_permissive(n, s).expect(n)
}
pub fn prp(s: &str) -> Function {
    parse_rust_fn_permissive(s).unwrap()
}
pub fn ev(f: &Function, a: &[i64]) -> Vec<i64> {
    f.eval(a, &mut []).unwrap()
}
pub fn ev1(f: &Function, a: &[i64], b: &mut Vec<i64>) -> Vec<i64> {
    f.eval(a, std::slice::from_mut(b)).unwrap()
}
pub fn evh(f: &Function, a: &[i64], b: &mut [Vec<i64>], o: &mut dyn HostOracle) -> Vec<i64> {
    f.eval_with_host(a, b, o).unwrap()
}

pub struct PanicOracle;
impl HostOracle for PanicOracle {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        panic!("unexpected HostEffect 0x{op_tag:04X}")
    }
}

pub struct CountingOracle {
    pub calls: usize,
    pub seed: u64,
}
impl HostOracle for CountingOracle {
    fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        self.calls += 1;
        let mix = args.iter().fold(u64::from(op_tag) ^ self.seed, |a, &v| {
            a.wrapping_mul(0x9E37_79B9).wrapping_add(v as u64)
        });
        (mix & 0x7FFF_FFFF) as i64
    }
}

pub struct TagCaptureOracle {
    pub tags: Vec<u16>,
    pub ret: i64,
}
impl HostOracle for TagCaptureOracle {
    fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
        self.tags.push(op_tag);
        self.ret
    }
}
