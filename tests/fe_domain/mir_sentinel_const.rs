#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use super::helpers::{
    PanicOracle, TagCaptureOracle, cmir, cmirp, count_ops, ev, ev1, eval_entry_domains, evh,
    find_fn, host_tags, pmir, pmir_crate, pmirp, splitmix64, unlowered_pure_tags,
};
use zero::fe::compile_source_via_rustc_mir;
use zero::ir::host_effect::{
    EffectClass, MIR_DROP, MIR_OPAQUE_CONST, MIR_OPAQUE_DEREF, MIR_OPAQUE_FIELD, MIR_OPAQUE_INDEX,
    MIR_OPAQUE_OPERAND, MIR_OPAQUE_OVERFLOW, MIR_OPAQUE_PTR_META, MIR_OPAQUE_TOP_ADT,
    classify_host_effect_tag,
};
use zero::ir::{CmpKind, DangerSignal, ElemTy, Function, ObligationKind, Op, ValueDomain};

fn assert_all_divs_guarded(f: &Function) {
    for reg in &f.regions {
        for &nid in &reg.nodes {
            if matches!(f.nodes[nid].op, Op::Div(..)) {
                let g = *reg.proof_guards.get(&nid).unwrap();
                assert!(f.guard_dominates(reg.id, g, nid));
            }
        }
    }
}

fn div_rhs_dom(f: &Function) -> ValueDomain {
    let st = eval_entry_domains(f, &[]);
    for n in &f.nodes {
        if let Op::Div(_, rhs) = n.op {
            return st.domain(rhs);
        }
    }
    panic!("no Div in {}", f.name);
}

fn has_const(f: &Function, ty: ElemTy, v: i64) -> bool {
    let ok = |n: &zero::ir::Node| n.ty == ty && matches!(n.op, Op::ConstInt(x) if x == v);
    f.nodes.iter().any(ok)
}

#[test]
fn law_a_result_and_control_flow_try_loops_pure_parity() {
    let src = "use std::ops::ControlFlow;\n#[inline(never)] fn step_checked(a:u64,x:u64,l:u64)->Result<u64,u64>{let n=a.wrapping_add(x);if n>l{Err(n)}else{Ok(n)}}\npub fn sum_checked_result(xs:&[u64],l:u64)->Result<u64,u64>{let mut a=0u64;for &x in xs.iter(){a=step_checked(a,x,l)?;}Ok(a)}\n#[inline(never)] fn step_cf(a:u64,i:u64,s:u64)->ControlFlow<u64,u64>{if i>=s{ControlFlow::Break(a.wrapping_add(100))}else{ControlFlow::Continue(a.wrapping_add(i))}}\npub fn walk_control_flow(n:u64,s:u64)->ControlFlow<u64,u64>{let mut a=0u64;for i in 0..n{a=step_cf(a,i,s)?;}ControlFlow::Continue(a)}";
    let m = cmirp("v0302_try", src);
    m.validate().unwrap();
    let f_res = find_fn(&m, "sum_checked_result");
    assert!(unlowered_pure_tags(f_res).is_empty());
    let (mut rng, mut sr) = (0x1234_5678_9ABC_DEF0u64, BTreeSet::new());
    for tr in 0..12 {
        let len = (tr % 5) + 1;
        let mut xs: Vec<i64> = (0..len)
            .map(|_| (splitmix64(&mut rng) & 0xFF) as i64)
            .collect();
        let lim = if tr % 2 == 0 { 10_000 } else { 150 };
        let (mut acc, mut exp) = (0u64, Ok(0u64));
        for &x in &xs {
            acc = acc.wrapping_add(x as u64);
            if acc > lim {
                exp = Err(acc);
                break;
            }
            exp = Ok(acc);
        }
        let got = ev1(f_res, &[lim as i64], &mut xs);
        let ev_v = match exp {
            Ok(v) => vec![0i64, v as i64, 0],
            Err(e) => vec![1i64, 0, e as i64],
        };
        assert_eq!(got, ev_v);
        sr.insert(got);
    }
    assert!(sr.len() >= 4);
    let f_cf = find_fn(&m, "walk_control_flow");
    assert!(unlowered_pure_tags(f_cf).is_empty());
    let mut sc = BTreeSet::new();
    for (n, stop) in [(4u64, 10u64), (8, 3), (6, 2), (5, 9)] {
        let got = ev(f_cf, &[n as i64, stop as i64]);
        let (mut acc, mut brk) = (0u64, None);
        for i in 0..n {
            if i >= stop {
                brk = Some(acc.wrapping_add(100));
                break;
            }
            acc = acc.wrapping_add(i);
        }
        let exp = match brk {
            None => vec![0i64, acc as i64, 0],
            Some(b) => vec![1i64, 0, b as i64],
        };
        assert_eq!(got, exp);
        sc.insert(got);
    }
    assert!(sc.len() >= 3);
}

#[test]
fn law_b_adt_agg_structs_and_borrowed_scalar_parity() {
    let src = "pub struct GuestAddress(pub u64); pub struct Descriptor { pub addr: GuestAddress, pub len: u64, pub flags: u64 } pub fn eval_desc(b: &u64, len: u64, flags: u64) -> u64 { let d = Descriptor { addr: GuestAddress((*b).wrapping_add(16)), len, flags }; d.addr.0.wrapping_add(d.len).wrapping_add(d.flags & 7) }";
    let m = cmirp("v0302_adt", src);
    m.validate().unwrap();
    let f = find_fn(&m, "eval_desc");
    assert!(unlowered_pure_tags(f).is_empty());
    let (mut rng, mut outs) = (0xCAFE_BABE_1122_3344u64, BTreeSet::new());
    for _ in 0..8 {
        let b = splitmix64(&mut rng) & 0xFFFF;
        let l = splitmix64(&mut rng) & 0xFFFF;
        let fl = splitmix64(&mut rng);
        let exp = b.wrapping_add(16).wrapping_add(l).wrapping_add(fl & 7) as i64;
        let got = ev(f, &[b as i64, l as i64, fl as i64]);
        assert_eq!(got, vec![exp]);
        outs.insert(got[0]);
    }
    assert!(outs.len() >= 4);
}

#[test]
fn law_c_consts_bitor_dup_leaf_zerosized_ordering() {
    let src = "use std::cmp::Ordering; pub struct Marker; pub const FLAG_A:u64=1<<0; pub const FLAG_B:u64=1<<3; pub const KNOWN_FLAGS:u64=FLAG_A|FLAG_B|0x40; mod m1{pub const DUP_VAL:u64=0x55AA;} mod m2{pub const DUP_VAL:u64=0x55AA;} pub fn mix_consts(x:u64)->u64{let _m=Marker;let o=if x<10{Ordering::Less}else if x==10{Ordering::Equal}else{Ordering::Greater};let d=match o{Ordering::Less=>1u64,Ordering::Equal=>2,Ordering::Greater=>3};(x&KNOWN_FLAGS).wrapping_add(m1::DUP_VAL).wrapping_add(m2::DUP_VAL).wrapping_add(d)}";
    let m = cmirp("v0302_c", src);
    m.validate().unwrap();
    let f = find_fn(&m, "mix_consts");
    assert!(!host_tags(f).contains(&MIR_OPAQUE_CONST));
    assert!(unlowered_pure_tags(f).is_empty());
    let (kf, mut outs) = (1u64 | (1 << 3) | 0x40, BTreeSet::new());
    for x in [0u64, 9, 10, 11, 0xFF] {
        let d = if x < 10 {
            1
        } else if x == 10 {
            2
        } else {
            3
        };
        let exp = (x & kf).wrapping_add(0xAB54).wrapping_add(d) as i64;
        let got = ev(f, &[x as i64]);
        assert_eq!(got, vec![exp]);
        outs.insert(got[0]);
    }
    assert!(outs.len() >= 3);
    let dm = "const MIXED: u64 = 1_u64;\nconst MIXED: u64 = 2_u64;\nfn read_mixed(_1: u64) -> u64 { let mut _0: u64; let mut _2: u64; bb0: { _2 = const crate::a::MIXED; _0 = Add(copy _1, move _2); return; } }";
    let cm = pmirp(dm).unwrap();
    let dt = host_tags(find_fn(&cm, "read_mixed"));
    assert!(dt.contains(&MIR_OPAQUE_CONST));
}

#[test]
fn law_d_pure_option_none_and_helpers_in_loop() {
    let src = "pub fn find_first_gt(xs:&[u64],t:u64)->u64{let mut f:Option<u64>=None;for &x in xs.iter(){if f.is_none()&&x>t{f=Some(x);}}f.unwrap_or(0)}";
    let m = cmirp("v0302_opt", src);
    m.validate().unwrap();
    let f = find_fn(&m, "find_first_gt");
    let pt = unlowered_pure_tags(f);
    assert!(!pt.contains(&MIR_OPAQUE_TOP_ADT) && pt.is_empty());
    let (mut x1, mut x2) = (vec![1i64, 5, 12, 99], vec![1i64, 2, 3, 4]);
    let (r1, r2) = (ev1(f, &[10], &mut x1), ev1(f, &[10], &mut x2));
    assert!(r1 == vec![12] && r2 == vec![0] && r1 != r2);
}

#[test]
fn law_e_negative_knockouts_mir_drop_and_external_ref_struct() {
    let src = "pub struct DropGuard{pub val:u64} impl Drop for DropGuard{fn drop(&mut self){let _=self.val;}} pub struct ExtState{pub inner:[u8;3],pub code:u64} pub fn drop_and_ext(x:u64,e:&ExtState)->u64{let g=DropGuard{val:x};g.val.wrapping_add(e.code)}";
    let m = cmirp("v0302_ko", src);
    m.validate().unwrap();
    let tags = host_tags(find_fn(&m, "drop_and_ext"));
    assert!(tags.contains(&MIR_DROP));
    let cls = classify_host_effect_tag(MIR_DROP);
    assert_eq!(cls, EffectClass::CapabilityCall);
    let no_op = !tags.contains(&MIR_OPAQUE_DEREF) && !tags.contains(&MIR_OPAQUE_FIELD);
    assert!(no_op);
    let emir = "fn ext_ref_call(_1: &ExtState) -> u64 { let mut _0: u64; let mut _2: u64; let mut _3: OpaqueStruct; let mut _4: u64; bb0: { _2 = ext_crate::read_ext(copy _1) -> [return: bb1, unwind continue]; } bb1: { _3 = ext_crate::make_opaque(copy _2) -> [return: bb2, unwind continue]; } bb2: { _4 = copy (_3.35: u64); _0 = Add(copy _2, copy _4); return; } }";
    let em = pmirp(emir).unwrap();
    let et = host_tags(find_fn(&em, "ext_ref_call"));
    let has_cap = et
        .iter()
        .any(|&t| classify_host_effect_tag(t) == EffectClass::CapabilityCall);
    assert!(has_cap && et.contains(&MIR_OPAQUE_FIELD));
}

#[test]
fn law_0f10_mul_ov_u64_i64_pure_and_parity() {
    let src = "pub fn mul_ov_u64(a:u64,b:u64)->u64{let(p,o)=a.overflowing_mul(b);if o{u64::MAX}else{p}} pub fn mul_ov_i64(a:i64,b:i64)->i64{let(p,o)=a.overflowing_mul(b);if o{-1}else{p}} pub fn mul_ov_u32(a:u32,b:u32)->u32{let(p,o)=a.overflowing_mul(b);if o{0}else{p}} pub fn mul_ov_i32(a:i32,b:i32)->i32{let(p,o)=a.overflowing_mul(b);if o{0}else{p}}";
    let (sm, pm) = (cmir("mul_ov_s", src), cmirp("mul_ov_p", src));
    for nm in ["mul_ov_u64", "mul_ov_i64", "mul_ov_u32", "mul_ov_i32"] {
        let (fs, fp) = (find_fn(&sm, nm), find_fn(&pm, nm));
        assert!(host_tags(fs).is_empty() && host_tags(fp).is_empty());
        assert_all_divs_guarded(fs);
    }
    let (fu, fi) = (find_fn(&sm, "mul_ov_u64"), find_fn(&sm, "mul_ov_i64"));
    let any_m = fu
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::Mul(..)) && !n.checked_overflow);
    let all_m = fu
        .nodes
        .iter()
        .all(|n| !matches!(n.op, Op::Mul(..)) || !n.checked_overflow);
    let has_ugt = fu.nodes.iter().any(|n| {
        matches!(n.op, Op::SafetyAssert { cond, kind: ObligationKind::DivZero, .. }
            if matches!(fu.nodes[cond].op, Op::Cmp(CmpKind::Ugt, _, _)))
    });
    assert!(any_m && all_m && has_ugt);
    let (mut orc, mut seed) = (PanicOracle, 0x517C_C1B7_2722_0A95u64);
    let mut uc = vec![
        (0u64, 0u64),
        (u64::MAX, 0),
        (u64::MAX, 1),
        (u64::MAX, 2),
        (1 << 32, 1 << 32),
        ((1 << 32) - 1, (1 << 32) + 1),
        (u64::MAX / 3, 3),
        (u64::MAX / 3 + 1, 3),
    ];
    for _ in 0..24 {
        let (a, b) = (splitmix64(&mut seed), splitmix64(&mut seed));
        let sv = (splitmix64(&mut seed) & 0xFFFF_FFFF).max(1);
        uc.extend([
            (a, b),
            (u64::MAX / sv, sv),
            ((u64::MAX / sv).saturating_add(1), sv),
        ]);
    }
    let mut uo = Vec::new();
    for &(a, b) in &uc {
        let (p, ov) = a.overflowing_mul(b);
        let exp = if ov { u64::MAX } else { p } as i64;
        let out = evh(fu, &[a as i64, b as i64], &mut [], &mut orc);
        assert_eq!(out[0], exp);
        uo.push(out[0]);
    }
    assert!(uo.windows(2).any(|w| w[0] != w[1]));
    let mut ic = vec![
        (0i64, 0i64),
        (i64::MIN, -1),
        (-1, i64::MIN),
        (1, i64::MIN),
        (i64::MIN, 0),
        (i64::MIN, 1),
        (i64::MIN, 2),
        (i64::MAX, -1),
        (i64::MAX, 0),
        (i64::MAX, 1),
        (i64::MAX, 2),
        (i64::MIN / 3, 3),
        (i64::MIN / 3 - 1, 3),
        (i64::MAX / -3, -3),
        (i64::MAX / -3 - 1, -3),
        (i64::MIN / -3, -3),
        (i64::MIN / -3 + 1, -3),
    ];
    for _ in 0..24 {
        let (a, b) = (splitmix64(&mut seed) as i64, splitmix64(&mut seed) as i64);
        let d = ((splitmix64(&mut seed) & 0xFFFF) as i64).max(2);
        ic.extend([(a, b), (i64::MAX / d, d), (i64::MAX / d + 1, d)]);
        ic.extend([(i64::MIN / -d, -d), (i64::MIN / -d + 1, -d)]);
    }
    let mut io = Vec::new();
    for &(a, b) in &ic {
        let (p, ov) = a.overflowing_mul(b);
        let exp = if ov { -1 } else { p };
        let out = evh(fi, &[a, b], &mut [], &mut orc);
        assert_eq!(out[0], exp);
        io.push(out[0]);
    }
    assert!(io.windows(2).any(|w| w[0] != w[1]));
    assert!(!host_tags(fi).contains(&MIR_OPAQUE_OVERFLOW));
}

#[test]
fn law_c090_and_97a0_consts_layout_raw_ptr_and_nonscalar_array() {
    let mir = "fn assoc_and_layout(_1: u32) -> u64 { let mut _0: u64; let _2: usize; let _3: u32; let _4: u32; let _5: usize; let _6: usize; let _7: u64; let _8: u64; let _9: u64; bb0: { _2 = const core::usize::MAX; _3 = const core::num::<impl u32>::BITS; _4 = const core::net::Ipv6Addr::BITS; _5 = SizeOf([u32; 4]); _6 = AlignOf(&mut [std::mem::MaybeUninit<u64>]); _7 = copy _1 as u64 (IntToInt); _8 = copy _3 as u64 (IntToInt); _9 = copy _4 as u64 (IntToInt); _0 = Add(copy _7, copy _5); _0 = Add(copy _0, copy _6); _0 = Add(copy _0, copy _8); _0 = Add(copy _0, copy _9); return; } }\nfn raw_ptr_deref(_1: (*const u8, *const [u8])) -> u8 { let mut _0: u8; let _2: *const u8; let _3: *const [u8]; let _4: usize; bb0: { _2 = deref_copy ((*_1).0: *const u8); _3 = copy (_1.1: *const [u8]); _4 = PtrMetadata(copy _3); _0 = copy _4 as u8 (IntToInt); return; } }\nfn nonscalar_array_len() -> usize { let mut _0: usize; let _1: &[(u64, u64); 8]; bb0: { _1 = const {alloc1: &[(u64, u64); 8]}; _0 = PtrMetadata(copy _1); return; } }\nalloc1 (size: 128, align: 8) {\n00 00 00 00 00 00 00 00 01 00 00 00 00 00 00 00\n02 00 00 00 00 00 00 00 03 00 00 00 00 00 00 00\n04 00 00 00 00 00 00 00 05 00 00 00 00 00 00 00\n06 00 00 00 00 00 00 00 07 00 00 00 00 00 00 00\n08 00 00 00 00 00 00 00 09 00 00 00 00 00 00 00\n0a 00 00 00 00 00 00 00 0b 00 00 00 00 00 00 00\n0c 00 00 00 00 00 00 00 0d 00 00 00 00 00 00 00\n0e 00 00 00 00 00 00 00 0f 00 00 00 00 00 00 00\n}";
    let m = pmirp(mir).unwrap();
    let fa = find_fn(&m, "assoc_and_layout");
    assert!(host_tags(fa).is_empty());
    let (mut orc, mut seed) = (PanicOracle, 0x1234_5678_9ABC_DEF0u64);
    let s1 = (splitmix64(&mut seed) & 0xFFFF) as i64;
    let s2 = (splitmix64(&mut seed) & 0xFFFF) as i64;
    let o1 = evh(fa, &[s1], &mut [], &mut orc);
    let o2 = evh(fa, &[s2], &mut [], &mut orc);
    assert!(o1[0] != o2[0] && (o1[0], o2[0]) == (s1 + 184, s2 + 184));
    let rt = host_tags(find_fn(&m, "raw_ptr_deref"));
    assert!(!rt.contains(&MIR_OPAQUE_CONST));
    let fns = find_fn(&m, "nonscalar_array_len");
    assert!(host_tags(fns).is_empty());
    assert_eq!(evh(fns, &[], &mut [], &mut orc)[0], 8);
}

#[test]
fn law_97a0_host_slice_len_propagates_without_sentinel() {
    let mir = "fn host_slice_meta(_1: u64) -> usize { let mut _0: usize; let _2: &[u8]; bb0: { _2 = external_slice(copy _1) -> [return: bb1, unwind continue]; } bb1: { _0 = PtrMetadata(copy _2); return; } }";
    let m = pmirp(mir).unwrap();
    let f = find_fn(&m, "host_slice_meta");
    let tags = host_tags(f);
    assert!(!tags.contains(&MIR_OPAQUE_PTR_META) && !tags.contains(&MIR_OPAQUE_CONST));
    let mut cap = TagCaptureOracle {
        tags: Vec::new(),
        ret: 77,
    };
    assert_eq!(evh(f, &[5], &mut [], &mut cap)[0], 77);
}

#[test]
fn law_09ad_opaque_operand_bufptr_cast_and_ref_unwrap() {
    let mir = "fn ptr_cast_and_meta(_1: &mut [u8], _2: &u64) -> u64 { let mut _0: u64; let _3: *const u8; let _4: usize; let _5: usize; let _6: u64; let _7: &u64; let _8: u64; bb0: { _3 = &raw const (*_1); _4 = copy _3 as usize (PointerExposeProvenance); _5 = PtrMetadata(copy _1); _6 = Add(copy _4, copy _5); _7 = &(*_2); _8 = copy (*_7); _0 = Add(copy _6, copy _8); return; } }\nfn meta_and_ref(_1: &mut [u8], _2: &u64) -> u64 { let mut _0: u64; let _3: usize; let _4: &u64; let _5: u64; bb0: { _3 = PtrMetadata(copy _1); _4 = &(*_2); _5 = copy (*_4); _0 = Add(copy _3, copy _5); return; } }";
    let m = pmirp(mir).unwrap();
    let f = find_fn(&m, "ptr_cast_and_meta");
    let tags = host_tags(f);
    let no_s = !tags.contains(&MIR_OPAQUE_OPERAND) && !tags.contains(&MIR_OPAQUE_PTR_META);
    assert!(no_s && tags.is_empty());
    let (mut orc, mut seed) = (PanicOracle, 0xCAFE_BABE_1234_5678u64);
    let v1 = (splitmix64(&mut seed) & 0xFFFF) as i64;
    let v2 = (splitmix64(&mut seed) & 0xFFFF) as i64;
    let trap = f.eval_with_host(&[v1], &mut [vec![0i64; 5]], &mut orc);
    assert!(matches!(
        trap,
        Err(DangerSignal::TcbRefinementFailure { ref detail, .. })
            if detail == "eval_ptr_to_int_cast"
    ));

    let clean = find_fn(&m, "meta_and_ref");
    let ctags = host_tags(clean);
    assert!(
        !ctags.contains(&MIR_OPAQUE_OPERAND)
            && !ctags.contains(&MIR_OPAQUE_PTR_META)
            && ctags.is_empty()
    );
    let o1 = evh(clean, &[v1], &mut [vec![0i64; 5]], &mut orc);
    let o2 = evh(clean, &[v2], &mut [vec![0i64; 11]], &mut orc);
    assert!(o1[0] != o2[0] && (o1[0], o2[0]) == (5 + v1, 11 + v2));
}

#[test]
fn law_negative_knockouts_opaque_call_nonscalar_load_and_real_drop() {
    let mir = "fn opaque_external_call(_1: u64) -> u64 { let mut _0: u64; bb0: { _0 = crate::unmodeled_ffi_hook(copy _1) -> [return: bb1, unwind continue]; } bb1: { return; } }\nfn nonscalar_load_fail_closed(_1: usize) -> u64 { let mut _0: u64; let _2: &[(u64, u64); 2]; bb0: { _2 = const {alloc1: &[(u64, u64); 2]}; _0 = copy ((*_2)[_1]).0; return; } }\nalloc1 (size: 32, align: 8) {\n01 00 00 00 00 00 00 00 02 00 00 00 00 00 00 00\n03 00 00 00 00 00 00 00 04 00 00 00 00 00 00 00\n}";
    let m = pmirp(mir).unwrap();
    assert!(!host_tags(find_fn(&m, "opaque_external_call")).is_empty());
    let fl = find_fn(&m, "nonscalar_load_fail_closed");
    assert!(host_tags(fl).contains(&MIR_OPAQUE_INDEX));
    let mut cap = TagCaptureOracle {
        tags: Vec::new(),
        ret: 999,
    };
    assert_eq!(evh(fl, &[0], &mut [], &mut cap)[0], 999);
    let dsrc = "pub struct Guard(u64); impl Drop for Guard { fn drop(&mut self) { self.0 = 0; } } pub fn real_drop_fn(x: u64) -> u64 { let _g = Guard(x); x.wrapping_add(1) }";
    let md = cmirp("real_drop", dsrc);
    assert!(host_tags(find_fn(&md, "real_drop_fn")).contains(&MIR_DROP));
}

#[test]
fn v041_const_div_vs_zero_div_and_opaque_counterfactuals() {
    let safe_src = "pub const DIV: u64 = 4; pub fn f_div(x: u64) -> u64 { x / DIV }";
    let zero_mir = "const ZERO_DIV: u64 = const 0_u64;\nfn g_zero_div(_1: u64) -> u64 { let mut _0: u64; let mut _2: bool; bb0: { _2 = Eq(const ZERO_DIV, const 0_u64); assert(!move _2, \"attempt to divide `{}` by zero\", copy _1) -> [success: bb1, unwind continue]; } bb1: { _0 = Div(copy _1, const ZERO_DIV); return; } }";
    let opq_src = "pub const fn external_const_fn(n:u64)->u64{let(mut s,mut i)=(0,0);while i<n{s+=i;i+=1;}s} pub const OPAQUE:u64=external_const_fn(4); pub fn h_opaque(x:u64)->u64{x/OPAQUE}";
    let sm = cmir("safe_div", safe_src);
    let fd = find_fn(&sm, "f_div");
    let is_he = |o: &Op| matches!(o, Op::HostEffect { .. });
    assert_eq!(count_ops(fd, is_he), 0);
    assert!(has_const(fd, ElemTy::U64, 4));
    let sd = div_rhs_dom(fd);
    assert!(sd == ValueDomain::range(4, 4) && !sd.contains(0));
    assert_eq!(ev(fd, &[40]), vec![10]);
    let zm = pmir(zero_mir).unwrap();
    let gz = find_fn(&zm, "g_zero_div");
    assert!(has_const(gz, ElemTy::U64, 0));
    let zd = div_rhs_dom(gz);
    assert!(zd == ValueDomain::range(0, 0) && zd.contains(0));
    let ze = gz.eval(&[40], &mut []);
    let zf = matches!(
        ze,
        Err(DangerSignal::FaultDiv0 { .. } | DangerSignal::TcbRefinementFailure { .. })
    );
    assert!(zf && sd != zd && fd.eval(&[40], &mut []).is_ok() != ze.is_ok());
    assert!(compile_source_via_rustc_mir("opq_s", opq_src).is_err());
    let om = cmirp("opq_p", opq_src);
    let ho = find_fn(&om, "h_opaque");
    assert!(count_ops(ho, is_he) >= 1);
    let od = div_rhs_dom(ho);
    assert!(od.contains(0) && sd != od);
}

#[test]
fn v041_pure_const_arithmetic_widths_and_module_paths() {
    let src = "pub const GIB:u64=1024*1024*1024; pub const MIB:u64=GIB/1024; pub const MASK_U8:u8=!0_u8; pub const SHIFT_U64:u64=1_u64<<25; pub const SHR_U64:u64=0x8000_0000_0000_0000_u64>>1; pub const NEG_I32:i32=-7; pub const U64_MAX_C:u64=u64::MAX; pub const FLAG:bool=!false&&(MIB>100); pub mod m_a{pub const LIMIT:u64=4;pub fn div_a(x:u64)->u64{x/LIMIT}} pub mod m_b{pub const LIMIT:u64=8;pub fn div_b(x:u64)->u64{x/LIMIT}} pub mod uniq_mod{pub const STEP:u64=3;pub fn div_step(x:u64)->u64{x/STEP}} pub fn probe_flag()->bool{FLAG} pub fn probe_scalars(x:u64)->u64{let b=(x/MIB)+u64::from(MASK_U8)+SHIFT_U64+(SHR_U64&1)+(U64_MAX_C&1);b.wrapping_add((NEG_I32 as i64).unsigned_abs())}";
    let m = cmirp("const_arith", src);
    m.validate().unwrap();
    let (da, db) = (find_fn(&m, "div_a"), find_fn(&m, "div_b"));
    let ds = find_fn(&m, "div_step");
    let (ra, rb, rs) = (div_rhs_dom(da), div_rhs_dom(db), div_rhs_dom(ds));
    assert!(ra == ValueDomain::range(4, 4) && rb == ValueDomain::range(8, 8));
    assert!(rs == ValueDomain::range(3, 3) && ra != rb);
    assert_eq!(
        (ev(da, &[32]), ev(db, &[32]), ev(ds, &[21])),
        (vec![8], vec![4], vec![7])
    );
    let pr = find_fn(&m, "probe_scalars");
    assert!(has_const(pr, ElemTy::U8, 255) && has_const(pr, ElemTy::U64, 1_048_576));
    assert!(has_const(pr, ElemTy::U64, 33_554_432) && has_const(pr, ElemTy::I32, -7));
    assert!(has_const(pr, ElemTy::U64, 0x4000_0000_0000_0000_u64 as i64));
    assert!(has_const(pr, ElemTy::U64, u64::MAX as i64));
    let pf = find_fn(&m, "probe_flag");
    assert!(has_const(pf, ElemTy::Bool, 1) && ev(pf, &[]) == vec![1]);
}

#[test]
fn v041_adversarial_const_failures_always_fail_closed() {
    let cases = [
        (
            "overflowing_add_assert",
            "const BAD_OV: u64 = { let mut _0: u64; let mut _1: (u64, bool); bb0: { _1 = AddWithOverflow(const u64::MAX, const 1_u64); assert(!move (_1.1: bool), \"overflow\") -> [success: bb1, unwind continue]; } bb1: { _0 = move (_1.0: u64); return; } }\nfn f(_1: u64) -> u64 { let mut _0: u64; bb0: { _0 = Div(copy _1, const BAD_OV); return; } }",
        ),
        (
            "shift_oob",
            "const BAD_SHL: u64 = { let mut _0: u64; bb0: { _0 = Shl(const 1_u64, const 64_u32); return; } }\nfn f(_1: u64) -> u64 { let mut _0: u64; bb0: { _0 = Div(copy _1, const BAD_SHL); return; } }",
        ),
        (
            "signed_min_div_neg_one",
            "const BAD_DIV: i64 = { let mut _0: i64; bb0: { _0 = Div(const i64::MIN, const -1_i64); return; } }\nfn f(_1: i64) -> i64 { let mut _0: i64; bb0: { _0 = Div(copy _1, const BAD_DIV); return; } }",
        ),
        (
            "cyclic_const",
            "const CYC_A: u64 = const CYC_B;\nconst CYC_B: u64 = const CYC_A;\nfn f(_1: u64) -> u64 { let mut _0: u64; bb0: { _0 = Div(copy _1, const CYC_A); return; } }",
        ),
        (
            "ambiguous_suffix",
            "const mod_a::LIMIT: u64 = const 4_u64;\nconst mod_b::LIMIT: u64 = const 8_u64;\nfn f(_1: u64) -> u64 { let mut _0: u64; bb0: { _0 = Div(copy _1, const other::LIMIT); return; } }",
        ),
        (
            "duplicate_header",
            "const DUP: u64 = const 4_u64;\nconst DUP: u64 = const 0_u64;\nfn f(_1: u64) -> u64 { let mut _0: u64; bb0: { _0 = Div(copy _1, const DUP); return; } }",
        ),
        (
            "external_prefix_blocked",
            "const O_NONBLOCK: i32 = const 9_i32;\nfn f(_1: i32) -> i32 { let mut _0: i32; bb0: { _0 = Div(copy _1, const libc::O_NONBLOCK); return; } }",
        ),
    ];
    let is_he = |o: &Op| matches!(o, Op::HostEffect { .. });
    for (lbl, src) in cases {
        assert!(pmir(src).is_err());
        let p = pmirp(src).expect(lbl);
        p.validate().unwrap();
        let f = &p.functions[0];
        assert!(count_ops(f, is_he) >= 1 && div_rhs_dom(f).contains(0));
    }
    let cf = pmir_crate(cases[4].1).unwrap();
    assert!(cf.len() == 1 && count_ops(&cf[0].1, is_he) >= 1);
}

#[test]
fn v041_tuning_shape_clears_div_and_preserves_nominal_ram_overflow() {
    let src = "const DIRTY_CAP_CEILING_BYTES:u64=4*1024*1024*1024; const DIRTY_CAP_DIVISOR:u64=4; const ZRAM_DIVISOR:u64=4; const GIB:u64=1024*1024*1024; pub fn nominal_ram_bytes(t:u64)->u64{t.div_ceil(GIB)*GIB} pub fn dirty_cap(t:u64)->u64{let q=t/DIRTY_CAP_DIVISOR;if q<DIRTY_CAP_CEILING_BYTES{q}else{DIRTY_CAP_CEILING_BYTES}} pub fn zram_bytes(t:u64)->u64{t/ZRAM_DIVISOR}";
    let m = cmirp("tuning", src);
    m.validate().unwrap();
    let (dc, zb) = (find_fn(&m, "dirty_cap"), find_fn(&m, "zram_bytes"));
    let nr = find_fn(&m, "nominal_ram_bytes");
    let is_c = |o: &Op| matches!(o, Op::HostEffect { op_tag: 0xC090, .. });
    assert_eq!((count_ops(dc, is_c), count_ops(zb, is_c)), (0, 0));
    assert!(has_const(dc, ElemTy::U64, 4_294_967_296));
    let r4 = ValueDomain::range(4, 4);
    assert!(div_rhs_dom(dc) == r4 && div_rhs_dom(zb) == r4);
    let gib = 1024_i64 * 1024 * 1024;
    assert_eq!(
        (ev(dc, &[16 * gib]), ev(zb, &[16 * gib])),
        (vec![4 * gib], vec![4 * gib])
    );
    let is_ov = |o: &Op| {
        matches!(
            o,
            Op::SafetyAssert {
                kind: ObligationKind::IntegerOverflow { .. },
                ..
            }
        )
    };
    assert!(count_ops(nr, is_ov) >= 1);
}
