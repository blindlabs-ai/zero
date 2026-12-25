//! Lean standalone Pratt parser and RVSDG lowerer for pure Rust kernels.

mod gpu_builtins;
mod lexer;
mod opt_attr;
mod permissive;
pub(crate) mod shared;
mod strict_ctrl;
mod strict_expr;
mod strict_helpers;

use std::collections::BTreeMap;

use crate::fe::flat_abi::{FlatStructEnv, FlatStructSchema, SsaNormalizer};
use crate::fe::{FrontendError, parse_domain_annotations};
use crate::ir::{ElemTy, Function, NodeId, Op, OptHint, RvsdgModule, ValueDomain};
use lexer::{
    Cur, Tok, TyAst, check_flat_sysv_caps, lex_source, parse_const_decl, parse_fn_decl,
    parse_struct_decl, peek_repr_c,
};
pub use permissive::{parse_rust_fn_permissive, parse_rust_fn_permissive_with_consts};
use shared::{Binding, ExprVal, add_buf_param};
/// Parses a Rust module containing pure kernel functions into `RvsdgModule`.
pub fn parse_rust_module(src: &str) -> Result<RvsdgModule, FrontendError> {
    let domains = parse_domain_annotations(src);
    let toks = lex_source(src, true)?;
    let mut p = Cur::new(&toks);
    let mut consts = BTreeMap::new();
    let mut flat_env = FlatStructEnv::new();
    let mut helpers: BTreeMap<String, (Vec<(String, TyAst)>, TyAst, Vec<Tok>)> = BTreeMap::new();
    let mut functions = Vec::new();
    while p.pos < p.toks.len() {
        let is_repr_c = peek_repr_c(&p);
        let opt_hint = opt_attr::parse_attrs_and_vis_with_opt(&mut p)?;
        if p.at_k("struct") {
            if opt_hint != OptHint::Default {
                return Err(p.err("`#[optimize(...)]` is only supported on `fn` items"));
            }
            parse_struct_decl(&mut p, is_repr_c, &mut flat_env)?;
            continue;
        }
        if p.eat_k("const") && !p.at_k("fn") {
            if opt_hint != OptHint::Default {
                return Err(p.err("`#[optimize(...)]` is only supported on `fn` items"));
            }
            parse_const_decl(&mut p, &mut consts)?;
            continue;
        }
        let _ = p.eat_k("const");
        if !p.eat_k("fn") {
            return Err(p.err("expected `fn`"));
        }
        let (fname, params, ret, body) = parse_fn_decl(&mut p, &flat_env)?;
        let env = LowerEnv {
            consts: &consts,
            flat_env: &flat_env,
            helpers: &helpers,
        };
        let mut func = lower_fn(&fname, &params, &ret, &body, domains.get(&fname), &env)?;
        func.opt_hint = opt_hint;
        helpers.insert(fname, (params, ret, body));
        functions.push(func);
    }
    if functions.is_empty() {
        return Err(FrontendError::new("no functions found"));
    }
    let entry = functions.len() - 1;
    let m = RvsdgModule {
        name: functions[entry].name.clone(),
        functions,
        entry,
    };
    m.validate()
        .map_err(|e| FrontendError::new(format!("RVSDG validation: {e}")))?;
    Ok(m)
}

/// Parses a single Rust kernel function (the entry function of `src`) into `Function`.
pub fn parse_rust_kernel(src: &str) -> Result<Function, FrontendError> {
    let mut m = parse_rust_module(src)?;
    let idx = m.entry;
    Ok(m.functions.swap_remove(idx))
}

type HelperMap = BTreeMap<String, (Vec<(String, TyAst)>, TyAst, Vec<Tok>)>;

struct LowerEnv<'a> {
    consts: &'a BTreeMap<String, (i64, ElemTy)>,
    flat_env: &'a FlatStructEnv,
    helpers: &'a HelperMap,
}

struct Lowerer<'a> {
    func: &'a mut Function,
    env: &'a LowerEnv<'a>,
    vars: BTreeMap<String, Binding>,
    mem: NodeId,
    ret_vals: Option<Vec<(NodeId, ElemTy)>>,
    guard: Option<NodeId>,
}

fn flat_schema<'a>(
    env: &'a FlatStructEnv,
    sname: &str,
) -> Result<&'a FlatStructSchema, FrontendError> {
    env.get(sname)
        .ok_or_else(|| FrontendError::new(format!("non-flat or unknown struct `{sname}`")))
}

fn lower_fn(
    name: &str,
    params: &[(String, TyAst)],
    ret: &TyAst,
    body: &[Tok],
    domains: Option<&BTreeMap<String, ValueDomain>>,
    env: &LowerEnv<'_>,
) -> Result<Function, FrontendError> {
    check_flat_sysv_caps(env.flat_env, params, ret)?;
    let mut func = Function::new(name);
    let root = func.root_region;
    let mut vars = BTreeMap::new();
    for (pn, pt) in params {
        let ov = domains.and_then(|d| d.get(pn)).copied();
        match pt {
            TyAst::Scalar(ty) => {
                let n = func.add_param(pn, *ty, ov.unwrap_or_else(|| ty.natural_domain()));
                vars.insert(pn.clone(), Binding::Scalar(n, *ty));
            }
            TyAst::RefBuf(m, elem, len) => {
                let bid = add_buf_param(&mut func, pn, *m, *elem, *len, ov);
                vars.insert(pn.clone(), Binding::Buf(bid, *elem, *len));
            }
            TyAst::Struct(sname) => {
                let schema = flat_schema(env.flat_env, sname)?;
                let fields = SsaNormalizer::normalize_struct_param(&mut func, schema, pn, ov);
                vars.insert(pn.clone(), Binding::Struct(sname.clone(), fields));
            }
            _ => return Err(FrontendError::new("unsupported param type")),
        }
    }
    func.return_tys = match ret {
        TyAst::Unit => Vec::new(),
        TyAst::Scalar(e) => vec![*e],
        TyAst::Tuple(v) => v.clone(),
        TyAst::Struct(sname) => {
            SsaNormalizer::normalize_struct_return_tys(flat_schema(env.flat_env, sname)?)
        }
        TyAst::RefBuf(..) => return Err(FrontendError::new("cannot return buffer ref")),
    };
    let mem = func.push_node(root, ElemTy::MemToken, Op::MemInit);
    let mut lw = Lowerer {
        func: &mut func,
        env,
        vars,
        mem,
        ret_vals: None,
        guard: None,
    };
    let tail = lw.lower_block(root, &mut Cur::new(body), true)?;
    let results = lw
        .ret_vals
        .take()
        .unwrap_or_else(|| expr_ret_vals(tail))
        .into_iter()
        .map(|x| x.0)
        .collect();
    lw.func.set_results(root, results);
    let _ = crate::fe::normalize_counted_loops(&mut func);
    Ok(func)
}

fn expr_ret_vals(v: ExprVal) -> Vec<(NodeId, ElemTy)> {
    match v {
        ExprVal::Unit => Vec::new(),
        ExprVal::Scalar(n, t) => vec![(n, t)],
        ExprVal::Tuple(t) => t,
        ExprVal::Struct(_, fields) => fields.into_iter().map(|(_, n, t)| (n, t)).collect(),
    }
}
