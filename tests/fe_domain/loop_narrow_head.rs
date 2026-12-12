#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use super::helpers::{
    cmir, cmirp, count_ops, ev, ev1, find_fn, pmir, pmirp, prp, splitmix64, unguarded_ops,
};
use zero::fe::{
    FeRejectionReason, compile_source_via_rustc_mir, diagnose_fe_function, diagnose_fe_source,
    normalize_counted_loops, parse_rust_kernel, parse_rust_module,
};
use zero::ir::{
    BufAccess, CmpKind, DangerSignal, ElemTy, Function, NodeId, ObligationKind, Op, RegionId,
    RegionKind,
};

const LOOP_CORPUS_SRC: &str = "\npub fn f_for_slice_full(s:&[u8])->u8{let mut a=0u8;for &b in s{a|=b;}a}\npub fn f_for_subslice(s:&[u8],n:usize)->u8{let l=n.min(s.len());let mut a=0u8;for &b in &s[..l]{a|=b;}a}\npub fn f_for_range_lim(s:&[u8],n:usize)->u8{let l=n.min(s.len());let mut a=0u8;for i in 0..l{a|=s[i];}a}\npub fn f_while_lim(s:&[u8],n:usize)->u8{let l=n.min(s.len());let(mut i,mut a)=(0usize,0u8);while i<l{a|=s[i];i+=1;}a}\npub fn f_iter_enum_early(h:&[u8],n:usize,nd:u8)->usize{let l=n.min(h.len());for(i,&b)in h[..l].iter().enumerate(){if b==nd{return i;}}n}\npub fn f_iter_enum_stateful(h:&[u8],n:usize,nd:u8)->usize{let l=n.min(h.len());let mut f=n;for(i,&b)in h[..l].iter().enumerate(){if b==nd&&f==n{f=i;}}f}";

const FN_NAMES: [&str; 6] = [
    "f_for_slice_full",
    "f_for_subslice",
    "f_for_range_lim",
    "f_while_lim",
    "f_iter_enum_early",
    "f_iter_enum_stateful",
];
const LENS: [usize; 7] = [0, 1, 31, 32, 33, 128, 257];

fn gen_bytes(len: usize, seed: u64) -> Vec<i64> {
    let mut st = seed ^ (len as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    (0..len)
        .map(|_| i64::from((splitmix64(&mut st) & 0xFF) as u8))
        .collect()
}

fn split_top_fns(src: &str) -> Vec<String> {
    let mk = |s: &str| {
        let t = s.trim_start();
        if t.starts_with("pub fn ") {
            t.to_owned()
        } else {
            format!("pub fn {t}")
        }
    };
    src.split("\npub fn ")
        .filter(|s| !s.trim().is_empty())
        .map(mk)
        .collect()
}

fn const_i64(f: &Function, nid: NodeId) -> Option<i64> {
    match f.nodes.get(nid)?.op {
        Op::ConstInt(c) => Some(c),
        Op::Cast { val, to, .. } => match f.nodes.get(val)?.op {
            Op::ConstInt(c) => Some(to.cast_i64(c)),
            _ => None,
        },
        _ => None,
    }
}

fn resolve_entry_const(f: &Function, tb: RegionId, slot: usize) -> Option<i64> {
    let RegionKind::ThetaBody { theta_node } = f.regions[tb].kind else {
        return None;
    };
    let Op::Theta { inputs, .. } = &f.nodes[theta_node].op else {
        return None;
    };
    let mut cur = inputs[slot];
    for _ in 0..8 {
        if let Some(c) = const_i64(f, cur) {
            return Some(c);
        }
        if let Op::RegionArg { region, index } = f.nodes[cur].op
            && let RegionKind::GammaBranch { gamma_node, .. } = f.regions[region].kind
            && let Op::Gamma { inputs: gin, .. } = &f.nodes[gamma_node].op
        {
            cur = gin[index];
            continue;
        }
        if let Op::Select { t_val, .. } = f.nodes[cur].op {
            cur = t_val;
            continue;
        }
        break;
    }
    None
}

fn assert_canonical_theta_shape(_tag: &str, f: &Function) {
    let mut ths = Vec::new();
    for reg in &f.regions {
        for &nid in &reg.nodes {
            if let Op::Theta {
                inputs,
                body,
                output_tys,
            } = &f.nodes[nid].op
            {
                ths.push((*body, inputs.len(), output_tys.len()));
            }
        }
    }
    assert_eq!(ths.len(), 1);
    let (tb, ilen, olen) = ths[0];
    assert_eq!((ilen, olen), (3, 3));
    let breg = &f.regions[tb];
    let (mut ig, mut isa, mut gl) = (0usize, 0usize, 0usize);
    for &nid in &breg.nodes {
        match f.nodes[nid].op {
            Op::Gamma { .. } => ig += 1,
            Op::SafetyAssert { .. } => isa += 1,
            Op::Load { idx, .. } => {
                assert!(matches!(f.nodes[idx].op, Op::BoundsCheck { .. }));
                assert_eq!(breg.proof_guards.get(&nid).copied(), Some(idx));
                gl += 1;
            }
            _ => {}
        }
    }
    assert!(ig == 0 && isa == 0 && gl >= 1);
    let cont = breg.results[0];
    let mut ivs = 0usize;
    for slot in 0..3 {
        let (arg, res) = (breg.arguments[slot], breg.results[slot + 1]);
        if f.nodes[arg].ty == ElemTy::U64
            && resolve_entry_const(f, tb, slot) == Some(0)
            && let Op::Add(a, b) = f.nodes[res].op
            && ((a == arg && const_i64(f, b) == Some(1))
                || (b == arg && const_i64(f, a) == Some(1)))
        {
            let ok = matches!(f.nodes[cont].op, Op::Cmp(CmpKind::Ult, l, _) if l == res);
            assert!(ok);
            ivs += 1;
        }
    }
    assert_eq!(ivs, 1);
}

fn assert_clean_compact(tag: &str, f: &Function) {
    f.validate().expect(tag);
    let (mut vis, mut live, mut st) = (BTreeSet::new(), BTreeSet::new(), vec![f.root_region]);
    while let Some(rid) = st.pop() {
        if vis.insert(rid) {
            let reg = &f.regions[rid];
            live.extend(reg.arguments.iter().chain(&reg.nodes).copied());
            for &nid in &reg.nodes {
                match &f.nodes[nid].op {
                    Op::Gamma { branches, .. } => st.extend(branches),
                    Op::Theta { body, .. } => st.push(*body),
                    _ => {}
                }
            }
        }
    }
    assert_eq!(f.regions.len(), vis.len());
    for (nid, n) in f.nodes.iter().enumerate() {
        let bad = matches!(
            n.op,
            Op::Project { .. }
                | Op::SliceLen(_)
                | Op::Gamma { .. }
                | Op::Theta { .. }
                | Op::RegionArg { .. }
        );
        assert!(live.contains(&nid) || !bad);
    }
}

#[test]
fn v030_loop_norm_canonical_shape_eval_and_idempotence() {
    let mm = cmir("v030_ln", LOOP_CORPUS_SRC);
    mm.validate().unwrap();
    let pf: Vec<Function> = split_top_fns(LOOP_CORPUS_SRC)
        .into_iter()
        .map(|s| prp(&s))
        .collect();
    let get_p = |nm: &str| pf.iter().find(|f| f.name == nm).unwrap();
    for nm in FN_NAMES {
        let (mf, p) = (find_fn(&mm, nm), get_p(nm));
        mf.validate().unwrap();
        p.validate().unwrap();
        assert_canonical_theta_shape("mir", mf);
        assert_canonical_theta_shape("perm", p);
        assert_eq!(normalize_counted_loops(&mut mf.clone()), 0);
        assert_eq!(normalize_counted_loops(&mut p.clone()), 0);
    }
    for &len in &LENS {
        let buf = gen_bytes(len, 0xA5A5_5A5A_1234_5678);
        let ef = buf.iter().fold(0u8, |a, &b| a | (b as u8)) as i64;
        for f in [find_fn(&mm, "f_for_slice_full"), get_p("f_for_slice_full")] {
            assert_eq!(ev1(f, &[], &mut buf.clone()), vec![ef]);
        }
        for n in [0usize, len / 2, len, len + 7] {
            let exp = buf[..n.min(len)].iter().fold(0u8, |a, &b| a | (b as u8)) as i64;
            for nm in ["f_for_subslice", "f_for_range_lim", "f_while_lim"] {
                for f in [find_fn(&mm, nm), get_p(nm)] {
                    assert_eq!(ev1(f, &[n as i64], &mut buf.clone()), vec![exp]);
                }
            }
        }
        let base: Vec<i64> = (0..len).map(|i| ((i * 37 + 11) % 250) as i64).collect();
        let mut cases = vec![(base.clone(), 0usize, 11u8, 0usize)];
        if len == 0 {
            cases.push((base.clone(), 5, 0xFF, 5));
        } else {
            let (mid, last) = (len / 2, len - 1);
            let (mut b0, mut bm, mut bl) = (base.clone(), base.clone(), base.clone());
            (b0[0], bm[mid], bl[last]) = (0xFA, 0xFB, 0xFC);
            cases.extend([
                (b0, len, 0xFA, 0),
                (bm, len, 0xFB, mid),
                (bl, len, 0xFC, last),
                (base.clone(), len + 3, 0xFF, len + 3),
            ]);
            if len >= 3 {
                let mut bd = base.clone();
                (bd[1], bd[last]) = (0xFD, 0xFD);
                cases.push((bd, len, 0xFD, 1));
            }
        }
        for (hay, n, ndl, exp) in cases {
            for nm in ["f_iter_enum_early", "f_iter_enum_stateful"] {
                for f in [find_fn(&mm, nm), get_p(nm)] {
                    let a = [n as i64, i64::from(ndl)];
                    assert_eq!(ev1(f, &a, &mut hay.clone()), vec![exp as i64]);
                }
            }
        }
    }
}

#[test]
fn v030_unguarded_oob_retains_safety_and_faults() {
    let src = "pub fn oob_range(s:&[u8],n:usize)->u8{let mut a=0u8;for i in 0..n{a|=s[i];}a}";
    let (mm, pf) = (cmir("v030_oob", src), prp(src));
    let mf = &mm.functions[0];
    let is_bb = |n: &usize| {
        matches!(
            mf.nodes[*n].op,
            Op::SafetyAssert {
                kind: ObligationKind::BufferBounds { .. },
                ..
            }
        )
    };
    let has_sa = mf
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::ThetaBody { .. }) && r.nodes.iter().any(is_bb));
    assert!(has_sa);
    for f in [mf, &pf] {
        let mut ok_b = vec![1i64, 2, 4, 8];
        assert_eq!(ev1(f, &[4], &mut ok_b), vec![15]);
        assert!(f.eval(&[5], &mut [vec![1i64, 2, 4, 8]]).is_err());
        assert!(f.eval(&[1], &mut [Vec::new()]).is_err());
        assert_eq!(normalize_counted_loops(&mut f.clone()), 0);
    }
}

#[test]
fn v030_diagnose_fe_source_and_function_coverage() {
    let all = [
        FeRejectionReason::SupportedNative,
        FeRejectionReason::HasCountedLoop,
        FeRejectionReason::UnsupportedTraitDispatch,
        FeRejectionReason::UnsupportedClosure,
        FeRejectionReason::UnsupportedEnumMatch,
        FeRejectionReason::UnsupportedHeapAlloc,
        FeRejectionReason::UnsupportedAsyncOrUnsafe,
        FeRejectionReason::UnsupportedGenericOrType,
        FeRejectionReason::UnsupportedControlFlow,
        FeRejectionReason::UnsupportedForeignCall,
        FeRejectionReason::ParseOrSyntaxError,
    ];
    let uniq: BTreeSet<&str> = all.iter().map(FeRejectionReason::as_str).collect();
    assert_eq!(uniq.len(), all.len());
    let corpus = "pub fn ok_native(s:&[u8])->u8{let mut a=0u8;for &b in s{a|=b;}a}\npub fn has_counted(s:&[u8])->u64{let mut a=0u64;for i in 0..s.len(){a=a.wrapping_add(ext_call(s[i]));}a}\npub fn bad_trait(x:impl Copy)->u64{x.into()}\npub fn bad_closure(s:&[u8])->usize{s.iter().map(|&b|b).count()}\npub fn bad_match(x:Option<u64>)->u64{match x{Some(v)=>v,None=>0}}\npub fn bad_heap()->Vec<u8>{Vec::new()}\npub unsafe fn bad_unsafe(p:*const u8)->u8{core::ptr::read_volatile(p)}\npub fn bad_generic<T>(x:T)->u64{ext_generic(x)}\npub fn bad_loop(n:u64)->u64{let mut k=n;while cond_fn(k){k=ext_step(k);}k}\npub fn bad_foreign(x:u64)->u64{external_call(x)}";
    let ds = diagnose_fe_source(corpus);
    assert_eq!(ds.len(), 10);
    assert!(ds[0].is_native && ds[0].host_effect_count == 0 && ds[0].counted_loop_count == 1);
    for (i, &r) in all[..10].iter().enumerate() {
        assert_eq!(ds[i].reason, r);
    }
    let pe = diagnose_fe_source("pub fn broken( {");
    assert!(pe.len() == 1 && pe[0].reason == FeRejectionReason::ParseOrSyntaxError);
    let fok = prp("pub fn ok(s:&[u8])->u8{let mut a=0u8;for &b in s{a|=b;}a}");
    let dok = diagnose_fe_function(&fok);
    assert!(dok.reason == FeRejectionReason::SupportedNative && dok.is_native);
    let fc = prp(
        "pub fn c(s:&[u8])->u64{let mut a=0u64;for i in 0..s.len(){a=a.wrapping_add(ext_call(s[i]));}a}",
    );
    let dc = diagnose_fe_function(&fc);
    assert!(
        dc.reason == FeRejectionReason::HasCountedLoop
            && !dc.is_native
            && dc.host_effect_count >= 1
    );
    let mut inv = Function::new("invalid");
    inv.regions[0].results.push(999);
    assert_eq!(
        diagnose_fe_function(&inv).reason,
        FeRejectionReason::ParseOrSyntaxError
    );
}

#[test]
fn v030_compacted_no_orphans_or_dead_projs() {
    let cs = "pub fn byte_cmp_ct(l:&[u8;8],r:&[u8;8],o:&mut [u8;8]){for k in 0..8usize{let d=l[k]^r[k];o[k]=if d<1{1u8}else{0u8};}}";
    let (cp, cm) = (parse_rust_module(cs).unwrap(), cmir("cm", cs));
    for (t, f) in [("p", &cp.functions[0]), ("m", &cm.functions[0])] {
        assert_clean_compact(t, f);
        let th: Vec<_> = f
            .regions
            .iter()
            .filter(|r| matches!(r.kind, RegionKind::ThetaBody { .. }))
            .collect();
        let no_g = th.iter().all(|r| {
            !r.nodes
                .iter()
                .any(|&n| matches!(f.nodes[n].op, Op::Gamma { .. }))
        });
        let has_s = th.iter().any(|r| {
            r.nodes
                .iter()
                .any(|&n| matches!(f.nodes[n].op, Op::Select { .. }))
        });
        assert!(no_g && has_s);
        let mut b = vec![
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            vec![1, 9, 3, 4, 0, 6, 7, 8],
            vec![0; 8],
        ];
        f.eval(&[], &mut b).unwrap();
        assert_eq!(b[2], vec![1, 0, 1, 1, 0, 1, 1, 1]);
        assert_eq!(normalize_counted_loops(&mut f.clone()), 0);
    }
    let us = "pub fn utf8(b:&[u8],n:usize)->u8{let mut i=0usize;let mut a=0u8;while i<n&&i<b.len(){a|=b[i];i+=1usize;}if (a&128u8)==0u8{1u8}else{0u8}}";
    let (up, um) = (parse_rust_module(us).unwrap(), cmir("um", us));
    for (t, f) in [("up", &up.functions[0]), ("um", &um.functions[0])] {
        assert_clean_compact(t, f);
        assert_eq!(ev1(f, &[4], &mut vec![1, 2, 3, 4]), vec![1]);
        assert_eq!(ev1(f, &[4], &mut vec![1, 128, 3, 4]), vec![0]);
        assert_eq!(normalize_counted_loops(&mut f.clone()), 0);
    }
}

#[test]
fn v042_alias_groups_disjoint_vs_subslice_inheritance() {
    let tsrc = "pub fn multi_param_alias(r0:&[u8],r1:&[u8],r2:&[u8],r3:&[u8],t:u64,oa:&mut [u16],ob:&mut [u8])->u64{let lh=[0u32;256];let _=(r0,r1,r2,r3,t,lh);let mut a=0u64;for ch in oa.chunks_exact_mut(4){a=a.wrapping_add(ch[0] as u64);}ob[0]=1;a}";
    let tf = prp(tsrc);
    tf.validate().unwrap();
    let ro: Vec<u16> = tf
        .bufs
        .iter()
        .filter(|b| b.access == BufAccess::ReadOnly)
        .map(|b| b.alias_group)
        .collect();
    assert_eq!(ro, vec![0, 0, 0, 0]);
    let mut_nc: Vec<u16> = tf
        .bufs
        .iter()
        .filter(|b| b.access == BufAccess::MutNoAlias && !b.name.starts_with("chunk_"))
        .map(|b| b.alias_group)
        .collect();
    let uniq: BTreeSet<u16> = mut_nc.iter().copied().collect();
    assert!(mut_nc.len() >= 3 && uniq.len() == mut_nc.len() && uniq.iter().all(|&g| g >= 1));
    let msrc = "pub fn mir_alias_and_chunks(r0:&[u8],r1:&[u8],r2:&[u8],r3:&[u8],s:usize,out_a:&mut [u16],out_b:&mut [u8])->usize{let mut la=[0u32;8];la[0]=1;let mut a=s;for ch in out_a.chunks_exact_mut(2){a=a.wrapping_add(ch[0] as usize);}out_b[0]=r0[0].wrapping_add(r1[0]).wrapping_add(r2[0]).wrapping_add(r3[0]);a.wrapping_add(la[0] as usize)}";
    let mm = cmirp("v042_am", msrc);
    mm.validate().unwrap();
    let mf = find_fn(&mm, "mir_alias_and_chunks");
    let grp = |p: fn(&str) -> bool| mf.bufs.iter().find(|b| p(&b.name)).unwrap().alias_group;
    let (ga, gb) = (grp(|n| n == "out_a"), grp(|n| n == "out_b"));
    let gl = grp(|n| n.starts_with("arr_"));
    let gc = grp(|n| n.starts_with("chunk_"));
    assert!(ga != 0 && gb != 0 && ga != gb && gb != gl && gc == ga);
    let ksrc = "pub fn strict_alias(r0:&[u8],oa:&mut [u64],ob:&mut [u64])->u64{oa[0]=r0[0] as u64;ob[0]=1u64;oa[0]}";
    let kf = parse_rust_kernel(ksrc).unwrap();
    let gs = (
        kf.bufs[0].alias_group,
        kf.bufs[1].alias_group,
        kf.bufs[2].alias_group,
    );
    assert_eq!(gs, (0, 1, 2));
}

#[test]
fn v042_tuple_buf_destructuring_and_range_start_typing() {
    let tsrc = "pub fn tuple_bufs(i:usize)->u32{let(mut bc,mut ht)=([0u32;256],[0u32;16]);bc[i]=42;ht[0]=7;bc[i].wrapping_add(ht[0])}";
    let tf = prp(tsrc);
    tf.validate().unwrap();
    let lens: Vec<Option<usize>> = tf.bufs.iter().map(|b| b.static_len).collect();
    assert!(lens.contains(&Some(256)) && lens.contains(&Some(16)) && tf.bufs.len() == 2);
    let mut bufs = vec![vec![0i64; 256], vec![0i64; 16]];
    assert_eq!(tf.eval(&[255], &mut bufs).unwrap(), vec![49]);
    assert!(tf.eval(&[256], &mut bufs).is_err());
    let rsrc = "pub fn sum_u64_range(xs:&[i64])->i64{let mut a=0i64;for i in 0..xs.len(){a=a.wrapping_add(xs[i]);}a}";
    let (kf, pf) = (parse_rust_kernel(rsrc).unwrap(), prp(rsrc));
    for f in [&kf, &pf] {
        let has_ult = f.nodes.iter().any(|n| {
            matches!(n.op, Op::Cmp(CmpKind::Ult, a, b)
                if f.nodes[a].ty == ElemTy::U64 && f.nodes[b].ty == ElemTy::U64)
        });
        let has_cast = f.nodes.iter().any(
            |n| matches!(n.op, Op::Cast { val, .. } if matches!(f.nodes[val].op, Op::SliceLen(_))),
        );
        assert!(has_ult && !has_cast);
        assert_eq!(ev1(f, &[], &mut vec![3i64, -5, 11, 20]), vec![29]);
    }
}

#[test]
fn v042_multi_arm_or_patterns() {
    let src = "pub fn classify_mb(x:u32)->i64{match x{4..=7|13..=16=>10,1|2=>20,_=>0}}";
    let tf = prp(src);
    tf.validate().unwrap();
    assert!(count_ops(&tf, |o| matches!(o, Op::BitOr(..))) >= 1);
    assert_eq!(count_ops(&tf, |o| matches!(o, Op::HostEffect { .. })), 0);
    for x in 0..=20i64 {
        let exp = match x {
            4..=7 | 13..=16 => 10,
            1 | 2 => 20,
            _ => 0,
        };
        assert_eq!(ev(&tf, &[x]), vec![exp]);
    }
}

#[test]
fn v042_mir_slice_get_copied_cloned_unwrap_or_default_and_deref() {
    let src = "pub fn get_copied_or(xs:&[u32],i:usize)->u32{xs.get(i).copied().unwrap_or(77)} pub fn get_cloned_default(xs:&[u32],i:usize)->u32{xs.get(i).cloned().unwrap_or_default()} pub fn get_match_deref(xs:&[u32],i:usize)->u32{match xs.get(i){Some(v)=>*v,None=>99}} pub fn iter_first_deref(xs:&[i64])->i64{if let Some(v)=xs.iter().next(){*v}else{0}}";
    let mm = cmir("v042_sg", src);
    mm.validate().unwrap();
    let mut xs = vec![10i64, 25, 42];
    let fc = find_fn(&mm, "get_copied_or");
    let fl = find_fn(&mm, "get_cloned_default");
    let fm = find_fn(&mm, "get_match_deref");
    let fi = find_fn(&mm, "iter_first_deref");
    for idx in 0..=5usize {
        let v = xs.get(idx).copied();
        assert_eq!(ev1(fc, &[idx as i64], &mut xs), vec![v.unwrap_or(77)]);
        assert_eq!(ev1(fl, &[idx as i64], &mut xs), vec![v.unwrap_or(0)]);
        assert_eq!(ev1(fm, &[idx as i64], &mut xs), vec![v.unwrap_or(99)]);
    }
    assert_eq!(ev1(fi, &[], &mut vec![5i64, -2, 19, 8]), vec![5]);
    assert_eq!(ev1(fi, &[], &mut Vec::new()), vec![0]);
    let br = "pub fn bad_range_get(xs:&[u32])->usize{match xs.get(0..2){Some(s)=>s.len(),None=>0}}";
    assert!(compile_source_via_rustc_mir("br", br).is_err());
    let bs = "fn bad_signed_get(_1: &[u32], _2: i64) -> u32 { let mut _0: u32; let mut _3: std::option::Option<&u32>; bb0: { _3 = core::slice::<impl [u32]>::get::<i64>(copy _1, copy _2) -> [return: bb1, unwind continue]; } bb1: { _0 = const 0_u32; return; } }";
    assert!(pmir(bs).is_err());
    let bm =
        "pub fn bad_get_mut(xs:&mut [u32],i:usize)->u32{match xs.get_mut(i){Some(v)=>*v,None=>0}}";
    assert!(compile_source_via_rustc_mir("bm", bm).is_err());
}

#[test]
fn v042_bitmask_and_unsigned_rem_shift_guard_counterfactuals() {
    let vsrc = "pub fn valid_shifts(u:u64,s:u32)->u64{let a=1u64<<(63&s);let b=1u64<<((s&63) as u32);let c=1u64<<(u%64);let d=(1u32<<((s%32) as u8)) as u64;a.wrapping_add(b).wrapping_add(c).wrapping_add(d)}";
    let tf = prp(vsrc);
    tf.validate().unwrap();
    assert_eq!(unguarded_ops(&tf, true), (4, 0));
    let is_sb = |o: &Op| {
        matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::ShiftBounds { .. },
                ..
            }
        )
    };
    assert!(count_ops(&tf, is_sb) >= 4);
    let exp = (1u64 << 3)
        .wrapping_add(1u64 << 3)
        .wrapping_add(1u64 << 2)
        .wrapping_add(1u64 << 3);
    assert_eq!(ev(&tf, &[130, 67]), vec![exp as i64]);
    let rmir = "fn mir_valid_rem_shift(_1: u64, _2: u32) -> u64 { let mut _0: u64; let mut _3: u64; let mut _4: u32; let mut _5: u32; let mut _6: u64; let mut _7: u64; bb0: { _3 = Rem(copy _1, const 64_u64); _4 = BitAnd(const 63_u32, copy _2); _5 = copy _4 as u32 (IntToInt); _6 = Shl(const 1_u64, move _3); _7 = Shl(const 1_u64, move _5); _0 = Add(move _6, move _7); return; } }";
    let mm = pmir(rmir).unwrap();
    assert_eq!(unguarded_ops(&mm.functions[0], true), (2, 0));
    assert_eq!(ev(&mm.functions[0], &[65, 3]), vec![10]);
    let btf = prp("pub fn bad_signed_rem_shift(s:i64)->u64{1u64<<(s%64)}");
    assert_eq!(unguarded_ops(&btf, true), (1, 1));
    assert!(btf.eval(&[-1], &mut []).is_err());
    let wtf = prp("pub fn bad_overwide_rem(u:u64)->u64{1u64<<(u%65)}");
    assert_eq!(unguarded_ops(&wtf, true), (1, 1));
    assert!(wtf.eval(&[64], &mut []).is_err());
}

#[test]
fn law_a_deref_copy_and_unsize_strict_parity_and_fail_closed() {
    let src = "pub fn sum_for_ref(xs:&[i64])->i64{let mut a=0i64;for &x in xs.iter(){a=a.wrapping_add(x);}a} pub fn sum_arr4_ref(xs:&[i64;4])->i64{let mut a=0i64;for &x in xs.iter(){a=a.wrapping_add(x);}a}";
    let m = cmir("v045_dc", src);
    m.validate().unwrap();
    let (fs, fa) = (find_fn(&m, "sum_for_ref"), find_fn(&m, "sum_arr4_ref"));
    let is_he = |o: &Op| matches!(o, Op::HostEffect { .. });
    assert_eq!((count_ops(fs, is_he), count_ops(fa, is_he)), (0, 0));
    let (mut rng, mut ss, mut sa) = (0xD3AF_C091_55AA_1234u64, BTreeSet::new(), BTreeSet::new());
    for t in 0..8 {
        let mut xs: Vec<i64> = (0..(t % 5) + 1)
            .map(|_| splitmix64(&mut rng) as i64)
            .collect();
        let rs = xs.iter().copied().fold(0i64, i64::wrapping_add);
        let gs = ev1(fs, &[], &mut xs);
        assert_eq!(gs, vec![rs]);
        ss.insert(gs[0]);
        let mut a4: Vec<i64> = (0..4).map(|_| splitmix64(&mut rng) as i64).collect();
        let ra = a4.iter().copied().fold(0i64, i64::wrapping_add);
        let ga = ev1(fa, &[], &mut a4);
        assert_eq!(ga, vec![ra]);
        sa.insert(ga[0]);
    }
    assert!(ss.len() >= 6 && sa.len() >= 6);
    for bt in ["&mut i64", "&'a mut i64", "*const i64", "*mut i64"] {
        let bm = format!(
            "fn bad_deref(_1: &i64) -> i64 {{ let mut _0: i64; let mut _2: {bt}; bb0: {{ _2 = deref_copy (_1: {bt}); _0 = copy (*_2); return; }} }}"
        );
        assert!(pmir(&bm).is_err());
    }
    let bad_u = "fn bad_unsize(_1: &[i64; 4]) -> usize { let mut _0: usize; let mut _2: *const [i64]; bb0: { _2 = move _1 as *const [i64] (PointerCoercion(Unsize, Implicit)); _0 = const 0_usize; return; } }";
    assert!(pmir(bad_u).is_err());
    let bm_p = "fn bad_mut_perm(_1: &mut i64) -> i64 { let mut _0: i64; let mut _2: &mut i64; bb0: { _2 = deref_copy (_1: &mut i64); _0 = const 1_i64; return; } }";
    let pm = pmirp(bm_p).unwrap();
    assert!(count_ops(&pm.functions[0], is_he) >= 1);
}

#[test]
fn law_b_gamma_theta_shape_unification_and_strict_fail_closed() {
    let src = "pub fn opt_branch(f:bool,x:i64,y:i64)->i64{let o=if f{Some(x)}else{None};match o{Some(v)=>v.wrapping_add(y),None=>y}} pub fn range_theta_branch(n:usize,f:bool,k:i64)->i64{let mut a=0i64;for i in 0..n{if f{a=a.wrapping_add(i as i64);}else{a=a.wrapping_add(k);}}a} pub fn slice_iter_branch(xs:&[i64],t:i64)->i64{let mut a=0i64;for &x in xs.iter(){if x>t{a=a.wrapping_add(x);}}a} pub fn idx_checked(xs:&[i64],k:usize)->i64{xs[k]}";
    let m = cmir("v045_gt", src);
    m.validate().unwrap();
    let (fo, fr) = (find_fn(&m, "opt_branch"), find_fn(&m, "range_theta_branch"));
    let (fi, fx) = (find_fn(&m, "slice_iter_branch"), find_fn(&m, "idx_checked"));
    let is_he = |o: &Op| matches!(o, Op::HostEffect { .. });
    for f in [fo, fr, fi] {
        assert_eq!(count_ops(f, is_he), 0);
    }
    let mut rng = 0xA11C_E551_0045_7788u64;
    for t in 0..6 {
        let (x, y) = (splitmix64(&mut rng) as i64, splitmix64(&mut rng) as i64);
        let (ot, of) = (ev(fo, &[1, x, y]), ev(fo, &[0, x, y]));
        assert!(ot == vec![x.wrapping_add(y)] && of == vec![y] && ot != of);
        let (n, k) = (((t % 4) + 1) as i64, splitmix64(&mut rng) as i64);
        let (rt, rf) = (ev(fr, &[n, 1, k]), ev(fr, &[n, 0, k]));
        let et = (0..n).fold(0i64, i64::wrapping_add);
        let ef = (0..n).fold(0i64, |a, _| a.wrapping_add(k));
        assert!(rt == vec![et] && rf == vec![ef] && rt != rf);
        let mut xs: Vec<i64> = (0..5)
            .map(|_| (splitmix64(&mut rng) % 100) as i64)
            .collect();
        let ei = xs
            .iter()
            .copied()
            .filter(|&v| v > 45)
            .fold(0i64, i64::wrapping_add);
        assert_eq!(ev1(fi, &[45], &mut xs), vec![ei]);
    }
    let mut xb = vec![10i64, 20, 30];
    let oe = fx
        .eval(&[3], std::slice::from_mut(&mut xb))
        .expect_err("oob");
    assert!(matches!(
        oe,
        DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. }
    ));
    let ov = ev1(fx, &[2], &mut xb);
    assert!(ov == vec![30] && ov != vec![10]);
    let rmir = "fn new_uniform_like(_1: bool, _2: i64) -> core::result::Result<i64, i64> { let mut _0: core::result::Result<i64, i64>; let mut _3: i64; let mut _4: i64; bb0: { switchInt(copy _1) -> [0: bb2, otherwise: bb1]; } bb1: { _3 = Add(copy _2, const 1_i64); _4 = copy _3; _0 = core::result::Result::<i64, i64>::Ok(move _4); goto -> bb3; } bb2: { _0 = from_residual(copy _2) -> [return: bb3, unwind continue]; } bb3: { return; } }";
    pmirp(rmir).unwrap().validate().unwrap();
    let smis = "fn mismatched_types(_1: bool, _2: i64) -> i64 { let mut _0: i64; let mut _3: i64; bb0: { _3 = const 0_i64; switchInt(copy _1) -> [0: bb2, otherwise: bb1]; } bb1: { _3 = (copy _2, const 1_i64); goto -> bb3; } bb2: { _3 = copy _2; goto -> bb3; } bb3: { _0 = copy _3; return; } }";
    assert!(pmir(smis).is_err());
}

#[test]
fn law_c_emit_mir_assert_buffer_bounds_vs_explicit_and_shift_width() {
    let src = "pub fn local_arr_lookup(xs:&[u32],i:usize,a:u32,b:u32)->u32{let mut r=[0u32;2];r[0]=a;r[1]=b;let _=xs.len();r[i]} pub fn slice_lookup(xs:&[u32],i:usize)->u32{xs[i]} pub fn shift_widths(a:u8,b:u16,c:u32,d:u64,s:u32)->u64{((a<<s) as u64).wrapping_add((b<<s) as u64).wrapping_add((c<<s) as u64).wrapping_add(d<<s)}";
    let m = cmir("v045_ak", src);
    m.validate().unwrap();
    let fa = find_fn(&m, "local_arr_lookup");
    let is_bb0 = |o: &Op| {
        matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::BufferBounds { buf: 0, .. },
                ..
            }
        )
    };
    let is_exp = |o: &Op| {
        matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::ExplicitAssert,
                ..
            }
        )
    };
    assert!(count_ops(fa, is_bb0) == 0 && count_ops(fa, is_exp) >= 3 && fa.bufs.len() == 2);
    let o0 = fa
        .eval(&[0, 111, 222], &mut [vec![99], vec![0; 2]])
        .unwrap();
    let o1 = fa
        .eval(&[1, 111, 222], &mut [vec![99], vec![0; 2]])
        .unwrap();
    assert!(o0 == vec![111] && o1 == vec![222] && o0 != o1);
    assert!(
        fa.eval(&[2, 111, 222], &mut [vec![99], vec![0; 2]])
            .is_err()
    );
    let fs = find_fn(&m, "slice_lookup");
    let is_b00 = |o: &Op| {
        matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::BufferBounds { buf: 0, k: 0 },
                ..
            }
        )
    };
    assert!(count_ops(fs, is_b00) >= 1);
    let e = fs.eval(&[3], &mut [vec![10i64, 20, 30]]);
    assert!(matches!(
        e,
        Err(DangerSignal::FaultOob { .. } | DangerSignal::TcbRefinementFailure { .. })
    ));
    let fsh = find_fn(&m, "shift_widths");
    let sw = |n: &zero::ir::Node| match n.op {
        Op::SafetyAssert {
            kind: ObligationKind::ShiftBounds { width },
            ..
        } => Some(width),
        _ => None,
    };
    let ws: BTreeSet<u8> = fsh.nodes.iter().filter_map(sw).collect();
    assert_eq!(ws, BTreeSet::from([8u8, 16, 32, 64]));
    let exp = ((3u8 << 2) as u64 + (5u16 << 2) as u64 + (7u32 << 2) as u64 + (11u64 << 2)) as i64;
    assert_eq!(ev(fsh, &[3, 5, 7, 11, 2]), vec![exp]);
    assert!(fsh.eval(&[3, 5, 7, 11, 8], &mut []).is_err());
}

#[test]
fn law_d_from_cast_const_opaque_enumerate_and_shift_guard_order() {
    let src = "pub fn from_shift(x:u64,s:u8,b:bool)->u64{let sh=u32::from(s&7);(x<<sh).wrapping_add(x.wrapping_shl(sh)).wrapping_add(u64::from(b))} pub fn enum_sum(xs:&[i64])->i64{let mut a=0i64;for(i,&x)in xs.iter().enumerate(){a=a.wrapping_add((i as i64).wrapping_mul(x));}a} pub fn enum_range(n:usize)->i64{let mut a=0i64;for(i,v)in(2..n).enumerate(){a=a.wrapping_add((i as i64).wrapping_mul(v as i64));}a}";
    let m = cmir("v045_fe", src);
    m.validate().unwrap();
    let (ff, fe) = (find_fn(&m, "from_shift"), find_fn(&m, "enum_sum"));
    let fr = find_fn(&m, "enum_range");
    let is_he = |o: &Op| matches!(o, Op::HostEffect { .. });
    for f in [ff, fe, fr] {
        assert_eq!(count_ops(f, is_he), 0);
    }
    assert!(count_ops(ff, |o| matches!(o, Op::Cast { .. })) >= 2);
    for reg in &ff.regions {
        let pos: BTreeMap<NodeId, usize> = reg
            .nodes
            .iter()
            .enumerate()
            .map(|(p, &id)| (id, p))
            .collect();
        for (p, &nid) in reg.nodes.iter().enumerate() {
            if matches!(ff.nodes[nid].op, Op::Shl(..) | Op::Shr(..) | Op::Ushr(..)) {
                let g = *reg.proof_guards.get(&nid).unwrap();
                let gp = *pos.get(&g).unwrap();
                assert!(gp < p && g < nid);
            }
        }
    }
    let (mut rng, mut sf, mut se) = (0x045D_FEED_CAFE_BEEFu64, BTreeSet::new(), BTreeSet::new());
    for t in 0..6 {
        let x = splitmix64(&mut rng);
        let s = (splitmix64(&mut rng) & 0xFF) as u8;
        let b = (t & 1) == 1;
        let sh = u32::from(s & 7);
        let exp = (x << sh)
            .wrapping_add(x.wrapping_shl(sh))
            .wrapping_add(u64::from(b));
        let gf = ev(ff, &[x as i64, i64::from(s), i64::from(b)]);
        assert_eq!(gf, vec![exp as i64]);
        sf.insert(gf[0]);
        let mut xs: Vec<i64> = (0..4).map(|_| splitmix64(&mut rng) as i64).collect();
        let ee = xs.iter().enumerate().fold(0i64, |a, (i, &v)| {
            a.wrapping_add((i as i64).wrapping_mul(v))
        });
        let ge = ev1(fe, &[], &mut xs);
        assert_eq!(ge, vec![ee]);
        se.insert(ge[0]);
    }
    assert!(sf.len() >= 5 && se.len() >= 5);
    let (e5, e6) = (ev(fr, &[5]), ev(fr, &[6]));
    assert!(e5 == vec![11] && e6 == vec![26] && e5 != e6);
    let cmir_s = "fn cmp_opaque_u32(_1: u32) -> bool { let mut _0: bool; bb0: { _0 = Lt(const MISSING_CONST, copy _1); return; } }";
    let mc = pmirp(cmir_s).unwrap();
    mc.validate().unwrap();
    assert!(count_ops(&mc.functions[0], |o| matches!(o, Op::Cmp(CmpKind::Ult, ..))) >= 1);
    assert_eq!(
        count_ops(&mc.functions[0], |o| matches!(o, Op::Cmp(CmpKind::Lt, ..))),
        0
    );
}
