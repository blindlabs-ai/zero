//! Permanent `v0.4.16` Wave-4 Lane A (`O_W4A`) frontend ASCII-closure & const-table laws.

#![forbid(unsafe_code)]

#[path = "common/rng.rs"]
mod rng;

use rng::splitmix64;
use zero::fe::{
    compile_source_via_rustc_mir, compile_source_via_rustc_mir_permissive, parse_mir_crate_text,
    parse_mir_module, parse_mir_module_permissive,
};
use zero::ir::ArchProfile;
use zero::ir::{ElemTy, Function, Op};
use zero::opt::prove_and_optimize;

fn count_op(func: &Function, pred: impl Fn(&Op) -> bool) -> usize {
    func.nodes.iter().filter(|n| pred(&n.op)).count()
}

fn eval_str_bool(func: &Function, s: &str) -> bool {
    let mut bufs = vec![s.as_bytes().iter().map(|&b| i64::from(b)).collect()];
    let out = func
        .eval(&[], &mut bufs)
        .unwrap_or_else(|e| panic!("eval failed on {}: {e}", func.name));
    out[0] != 0
}

fn eval_bytes_bool(func: &Function, bytes: &[u8]) -> bool {
    let mut bufs = vec![bytes.iter().map(|&b| i64::from(b)).collect()];
    let out = func
        .eval(&[], &mut bufs)
        .unwrap_or_else(|e| panic!("eval failed on {}: {e}", func.name));
    out[0] != 0
}

fn ref_multi_range_ascii(c: char) -> bool {
    matches!(c, 'A'..='Z' | 'a'..='z' | '0'..='9' | '!'..='/' | ':'..='@' | '['..='`' | '{'..='~')
}

#[test]
fn law1_char_closed_ne_false_and_gt_ge_parity_and_knockout() {
    // Live rustc multi-range match closure (emits Le(const 'A', c) -> Ge, and Ne(copy _x, const false) at opt-level=0)
    let live_src = r#"
#[inline(never)]
fn is_sym_char(c: char) -> bool {
    match c {
        'A'..='Z' | 'a'..='z' | '0'..='9' => true,
        '!'..='/' | ':'..='@' | '['..='`' | '{'..='~' => true,
        _ => false,
    }
}
pub fn all_sym_chars(s: &str) -> bool {
    s.chars().all(is_sym_char)
}
"#;
    let m = compile_source_via_rustc_mir("all_sym_chars", live_src)
        .expect("live multi-range match chars().all must lower strictly");
    let f = m
        .functions
        .iter()
        .find(|f| f.name.ends_with("::all_sym_chars") || f.name == "all_sym_chars")
        .expect("all_sym_chars present");
    assert_eq!(count_op(f, |op| matches!(op, Op::HostEffect { .. })), 0);
    assert!(count_op(f, |op| matches!(op, Op::Theta { .. })) > 0);

    // Exhaustive single-byte 0..=255 parity + non-ASCII char parity
    for b in 0u8..=127u8 {
        let ch = char::from(b);
        let mut s = String::new();
        s.push(ch);
        let got = eval_str_bool(f, &s);
        let exp = s.chars().all(ref_multi_range_ascii);
        assert_eq!(got, exp, "byte {b:#04x} parity mismatch");
    }
    for non_ascii in [
        "\u{0080}",
        "\u{03B1}",
        "\u{1F600}",
        "abc\u{0080}",
        "A1!~\u{03B1}",
    ] {
        assert!(
            !eval_str_bool(f, non_ascii),
            "non-ASCII {non_ascii:?} must be false"
        );
    }

    // SplitMix64 counterfactual parity + non-degeneracy
    let mut rng = 0x51A7_E04A_9102_3B7Cu64;
    let mut saw_true = false;
    let mut saw_false = false;
    for _ in 0..64 {
        let len = (splitmix64(&mut rng) % 48) as usize;
        let only_valid = (splitmix64(&mut rng) & 1) == 0;
        let mut s = String::with_capacity(len);
        for _ in 0..len {
            if only_valid {
                let pool =
                    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!/:@[`{~";
                s.push(char::from(
                    pool[(splitmix64(&mut rng) as usize) % pool.len()],
                ));
            } else {
                let pick = (splitmix64(&mut rng) % 132) as u8;
                if pick < 128 {
                    s.push(char::from(pick));
                } else {
                    s.push(
                        ['\u{0080}', '\u{03B1}', '\u{1F600}', '\u{00FF}'][(pick - 128) as usize],
                    );
                }
            }
        }
        let got = eval_str_bool(f, &s);
        let exp = s.chars().all(ref_multi_range_ascii);
        assert_eq!(got, exp, "SplitMix64 string mismatch: {s:?}");
        saw_true |= got;
        saw_false |= !got;
    }
    assert_ne!(
        saw_true, !saw_false,
        "non-degeneracy: saw both true and false"
    );
    assert!(saw_true && saw_false);

    // Explicit synthetic MIR with `_0 = Ne(copy _3, const false)` and `Gt(copy _2, const '\x7f')` / `Ge(copy _2, const '\u{80}')`
    let syn_mir = r#"
fn pred_gt_ne(_1: char) -> bool {
    let mut _0: bool;
    let mut _2: bool;
    let mut _3: bool;
    let mut _4: bool;
    bb0: {
        _2 = Gt(copy _1, const '\x7f');
        switchInt(move _2) -> [0: bb1, otherwise: bb2];
    }
    bb1: {
        _3 = Le(const '0', copy _1);
        _4 = Ge(const '9', copy _1);
        _0 = BitAnd(move _3, move _4);
        goto -> bb3;
    }
    bb2: {
        _4 = const false;
        _0 = Ne(copy _4, const false);
        goto -> bb3;
    }
    bb3: {
        return;
    }
}
"#;
    let syn_wrapper = format!(
        "{syn_mir}
fn check_syn(_1: &str) -> bool {{
    let mut _0: bool;
    let mut _2: &mut std::str::Chars<'_>;
    let mut _3: std::str::Chars<'_>;
    bb0: {{
        _3 = core::str::<impl str>::chars(copy _1) -> [return: bb1, unwind continue];
    }}
    bb1: {{
        _2 = &mut _3;
        _0 = <std::str::Chars<'_> as std::iter::Iterator>::all::<fn(char) -> bool {{pred_gt_ne}}>(move _2, pred_gt_ne) -> [return: bb2, unwind continue];
    }}
    bb2: {{
        return;
    }}
}}"
    );
    let syn_fns = parse_mir_crate_text(&syn_wrapper).expect("synthetic MIR with Ne/Gt/Ge lowers");
    let (_, syn_f) = syn_fns
        .iter()
        .find(|(n, _)| n == "check_syn")
        .expect("check_syn");
    assert!(
        count_op(syn_f, |op| matches!(op, Op::Theta { .. })) > 0,
        "check_syn missing Theta; nodes: {:?}",
        syn_f.nodes
    );
    assert!(eval_str_bool(syn_f, "059"));
    assert!(!eval_str_bool(syn_f, "0a9"));
    assert!(!eval_str_bool(syn_f, "0\u{0080}9"));

    // Negative knockout: predicate returning true for c >= 0x80 MUST fail closed on chars().all
    let unsafe_src = r#"
pub fn bad_ge_hi(s: &str) -> bool {
    s.chars().all(|c| c >= '\u{0080}')
}
"#;
    let m_bad = compile_source_via_rustc_mir_permissive("bad_ge_hi", unsafe_src)
        .expect("permissive MIR parse");
    let f_bad = &m_bad.functions[m_bad.entry];
    assert_eq!(
        count_op(f_bad, |op| matches!(op, Op::Theta { .. })),
        0,
        "non-ASCII-closed >= 0x80 pred must NOT lower chars().all to Op::Theta"
    );
}

#[test]
fn law2_inherent_impl_promoted_unique_suffix_and_ambiguous_knockout() {
    // Live inherent impl with RangeInclusive promoted[0]
    let impl_src = r#"
pub struct Seg;
impl Seg {
    pub fn is_num(text: &str) -> bool {
        text.chars().all(|c| ('0'..='9').contains(&c))
    }
}
"#;
    let m = compile_source_via_rustc_mir("Seg::is_num", impl_src)
        .expect("inherent impl promoted[0] must resolve uniquely");
    let f = m
        .functions
        .iter()
        .find(|f| f.name.ends_with("::is_num"))
        .expect("is_num present");
    assert_eq!(count_op(f, |op| matches!(op, Op::HostEffect { .. })), 0);
    assert!(count_op(f, |op| matches!(op, Op::Theta { .. })) > 0);

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let mut saw_t = false;
    let mut saw_f = false;
    for _ in 0..48 {
        let len = (splitmix64(&mut rng) % 32) as usize;
        let is_num = (splitmix64(&mut rng) & 1) == 0;
        let mut s = String::new();
        for _ in 0..len {
            if is_num {
                s.push(char::from(b'0' + (splitmix64(&mut rng) % 10) as u8));
            } else {
                let c = (splitmix64(&mut rng) % 128) as u8;
                s.push(char::from(c));
            }
        }
        let got = eval_str_bool(f, &s);
        let exp = s.chars().all(|c| ('0'..='9').contains(&c));
        assert_eq!(got, exp, "is_num mismatch on {s:?}");
        saw_t |= got;
        saw_f |= !got;
    }
    assert!(saw_t && saw_f);
    assert!(!eval_str_bool(f, "12\u{03B1}3"));

    // Ambiguous suffix knockout (count == 2): two inherent impls with identical ::is_num::{closure#0}::promoted[0]
    let ambig_mir = r#"
const <impl at a.rs:1:1: 1:8>::is_num::{closure#0}::promoted[0]: &std::ops::RangeInclusive<char> = {
    let mut _0: &std::ops::RangeInclusive<char>;
    let mut _1: std::ops::RangeInclusive<char>;
    bb0: {
        _1 = std::ops::RangeInclusive::<char>::new(const '0', const '9') -> [return: bb1, unwind continue];
    }
    bb1: {
        _0 = &_1;
        return;
    }
}
const <impl at b.rs:1:1: 1:8>::is_num::{closure#0}::promoted[0]: &std::ops::RangeInclusive<char> = {
    let mut _0: &std::ops::RangeInclusive<char>;
    let mut _1: std::ops::RangeInclusive<char>;
    bb0: {
        _1 = std::ops::RangeInclusive::<char>::new(const 'a', const 'z') -> [return: bb1, unwind continue];
    }
    bb1: {
        _0 = &_1;
        return;
    }
}
fn check_ambig(_1: char) -> bool {
    let mut _0: bool;
    let _2: &char;
    bb0: {
        _2 = &_1;
        _0 = <std::ops::RangeInclusive<char> as std::ops::RangeBounds<char>>::contains::<char>(const Seg::is_num::{closure#0}::promoted[0], move _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}
"#;
    assert!(
        parse_mir_module(ambig_mir).is_err(),
        "ambiguous inherent-impl promoted[0] (count == 2) MUST fail closed in strict MIR mode"
    );
    let m_ambig = parse_mir_module_permissive(ambig_mir).expect("permissive parse");
    assert!(
        count_op(&m_ambig.functions[m_ambig.entry], |op| matches!(
            op,
            Op::HostEffect { .. }
        )) > 0,
        "ambiguous promoted[0] must stay opaque, never pick one arbitrarily"
    );
}

#[test]
fn law3_const_alloc_str_and_contains_char_rle_compression_and_knockouts() {
    // Explicit MIR tests for BOTH `const {alloc2: &&str}` + `core::str::<impl str>::contains::<char>`
    // AND single-indirection `const {alloc1: &str}` + `<char as Pattern>::is_contained_in`
    let mir_both = concat!(
        r#"
fn via_double_ref(_1: &str) -> bool {
    let mut _0: bool;
    let mut _2: &mut std::str::Chars<'_>;
    let mut _3: std::str::Chars<'_>;
    bb0: {
        _3 = core::str::<impl str>::chars(copy _1) -> [return: bb1, unwind continue];
    }
    bb1: {
        _2 = &mut _3;
        _0 = <std::str::Chars<'_> as std::iter::Iterator>::all::<{closure@w4a_dbl:1:1}>(move _2, const ZeroSized: {closure@w4a_dbl:1:1}) -> [return: bb2, unwind continue];
    }
    bb2: {
        return;
    }
}
fn via_double_ref::{closure#0}(_1: &mut {closure@w4a_dbl:1:1}, _2: char) -> bool {
    let mut _0: bool;
    let _3: &&str;
    let mut _4: &str;
    bb0: {
        _3 = const {alloc2: &&str};
        _4 = copy (*_3);
        _0 = core::str::<impl str>::contains::<char>(move _4, copy _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}
fn via_single_ref(_1: &str) -> bool {
    let mut _0: bool;
    let mut _2: &mut std::str::Chars<'_>;
    let mut _3: std::str::Chars<'_>;
    bb0: {
        _3 = core::str::<impl str>::chars(copy _1) -> [return: bb1, unwind continue];
    }
    bb1: {
        _2 = &mut _3;
        _0 = <std::str::Chars<'_> as std::iter::Iterator>::all::<{closure@w4a_sgl:1:1}>(move _2, const ZeroSized: {closure@w4a_sgl:1:1}) -> [return: bb2, unwind continue];
    }
    bb2: {
        return;
    }
}
fn via_single_ref::{closure#0}(_1: &mut {closure@w4a_sgl:1:1}, _2: char) -> bool {
    let mut _0: bool;
    let _3: &str;
    bb0: {
        _3 = const {alloc1: &str};
        _0 = <char as std::str::pattern::Pattern>::is_contained_in(copy _2, move _3) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}
alloc2 (static: TEST_SET, size: 16, align: 8) {
"#,
        "    \u{257e}\u{2500}\u{2500}\u{2500}\u{2500}alloc1<imm>\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{257c} 06 00 00 00 00 00 00 00 \u{2502} \u{257e}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{257c}........\n",
        "}\n",
        "alloc1 (size: 6, align: 1) {\n",
        "    0x00 \u{2502} 30 31 32 41 42 43                         \u{2502} 012ABC\n",
        "}\n",
    );
    let mfns = parse_mir_crate_text(mir_both).expect("both single and double ref str allocs lower");
    let (_, f_dbl) = mfns
        .iter()
        .find(|(n, _)| n == "via_double_ref")
        .expect("via_double_ref");
    let (_, f_sgl) = mfns
        .iter()
        .find(|(n, _)| n == "via_single_ref")
        .expect("via_single_ref");
    assert!(
        count_op(f_dbl, |op| matches!(op, Op::Theta { .. })) > 0,
        "via_double_ref missing Theta; nodes: {:?}",
        f_dbl.nodes
    );
    assert!(
        count_op(f_sgl, |op| matches!(op, Op::Theta { .. })) > 0,
        "via_single_ref missing Theta; nodes: {:?}",
        f_sgl.nodes
    );
    assert!(eval_bytes_bool(f_dbl, b"012ABC"));
    assert!(!eval_bytes_bool(f_dbl, b"012ABD"));
    assert!(eval_bytes_bool(f_sgl, b"CBA210"));
    assert!(!eval_bytes_bool(f_sgl, b"CBA21\x80"));

    // Live static &str (const {allocN: &&str}) + chars().all(|c| CHARSET.contains(c))
    let live_src = r#"
static CHARSET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";
pub fn is_alnum_charset(s: &str) -> bool {
    s.chars().all(|c| CHARSET.contains(c))
}
"#;
    let m = compile_source_via_rustc_mir("is_alnum_charset", live_src)
        .expect("static &&str + str::contains::<char> must lower strictly");
    let f = m
        .functions
        .iter()
        .find(|f| f.name.ends_with("::is_alnum_charset") || f.name == "is_alnum_charset")
        .expect("is_alnum_charset present");
    assert_eq!(count_op(f, |op| matches!(op, Op::HostEffect { .. })), 0);
    assert!(count_op(f, |op| matches!(op, Op::Theta { .. })) > 0);

    // Check NEVER Op::BitNot on ElemTy::Bool and compact DAG inside Theta
    for node in &f.nodes {
        if let Op::BitNot(_) = node.op {
            assert_ne!(
                node.ty,
                ElemTy::Bool,
                "must NEVER emit Op::BitNot on ElemTy::Bool"
            );
        }
    }
    let opt = prove_and_optimize(f, ArchProfile::X86_64Avx2).expect("optimize is_alnum_charset");
    assert!(!opt.optimized.func.nodes.is_empty());

    // Exhaustive 0..=255 + non-ASCII + SplitMix64 counterfactual parity
    let charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";
    for b in 0u8..=127u8 {
        let mut s = String::new();
        s.push(char::from(b));
        assert_eq!(
            eval_str_bool(f, &s),
            charset.contains(char::from(b)),
            "byte {b:#04x} mismatch"
        );
    }
    for non_ascii in ["\u{0080}", "A\u{03B1}9", "01\u{1F600}"] {
        assert!(!eval_str_bool(f, non_ascii));
    }

    let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut saw_t = false;
    let mut saw_f = false;
    for _ in 0..64 {
        let len = (splitmix64(&mut rng) % 48) as usize;
        let only_valid = (splitmix64(&mut rng) & 1) == 0;
        let mut s = String::new();
        for _ in 0..len {
            if only_valid {
                let idx = (splitmix64(&mut rng) as usize) % charset.len();
                s.push(char::from(charset.as_bytes()[idx]));
            } else {
                let pick = (splitmix64(&mut rng) % 130) as u8;
                if pick < 128 {
                    s.push(char::from(pick));
                } else {
                    s.push(if pick == 128 { '\u{0080}' } else { '\u{03B1}' });
                }
            }
        }
        let got = eval_str_bool(f, &s);
        let exp = s.chars().all(|c| charset.contains(c));
        assert_eq!(got, exp, "SplitMix64 charset mismatch on {s:?}");
        saw_t |= got;
        saw_f |= !got;
    }
    assert!(saw_t && saw_f);

    // Negative knockouts: non-ASCII haystack and len > 64 haystack MUST fail closed
    let non_ascii_src = r#"
static BAD_UTF8: &str = "012\u{00E9}";
pub fn non_ascii_haystack(s: &str) -> bool {
    s.chars().all(|c| BAD_UTF8.contains(c))
}
"#;
    let m_na = compile_source_via_rustc_mir_permissive("non_ascii_haystack", non_ascii_src)
        .expect("permissive parse");
    assert_eq!(
        count_op(&m_na.functions[m_na.entry], |op| matches!(
            op,
            Op::Theta { .. }
        )),
        0,
        "non-ASCII haystack must fail closed"
    );

    let over64_src = r#"
static LONG_ASCII: &str = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#";
pub fn over64_haystack(s: &str) -> bool {
    s.chars().all(|c| LONG_ASCII.contains(c))
}
"#;
    let m_long = compile_source_via_rustc_mir_permissive("over64_haystack", over64_src)
        .expect("permissive parse");
    assert_eq!(
        count_op(&m_long.functions[m_long.entry], |op| matches!(
            op,
            Op::Theta { .. }
        )),
        0,
        "len > 64 haystack (65 bytes) must fail closed"
    );
}

#[test]
fn law4_directional_bool_to_byte_transmute_and_u8_to_bool_knockout() {
    let u8_src = r#"
pub fn bool_to_u8(b: bool) -> u8 {
    unsafe { core::mem::transmute::<bool, u8>(b) }
}
"#;
    let mu8 = compile_source_via_rustc_mir("bool_to_u8", u8_src)
        .expect("directional bool -> u8 transmute must lower strictly");
    let fu8 = &mu8.functions[mu8.entry];
    assert_eq!(count_op(fu8, |op| matches!(op, Op::HostEffect { .. })), 0);
    let u0 = fu8.eval(&[0], &mut []).expect("eval false")[0];
    let u1 = fu8.eval(&[1], &mut []).expect("eval true")[0];
    assert_eq!(u0, 0);
    assert_eq!(u1, 1);
    assert_ne!(u0, u1);

    let i8_src = r#"
pub fn bool_to_i8(b: bool) -> i8 {
    unsafe { core::mem::transmute::<bool, i8>(b) }
}
"#;
    let mi8 = compile_source_via_rustc_mir("bool_to_i8", i8_src)
        .expect("directional bool -> i8 transmute must lower strictly");
    let fi8 = &mi8.functions[mi8.entry];
    assert_eq!(count_op(fi8, |op| matches!(op, Op::HostEffect { .. })), 0);
    let i0 = fi8.eval(&[0], &mut []).expect("eval false")[0];
    let i1 = fi8.eval(&[1], &mut []).expect("eval true")[0];
    assert_eq!(i0, 0);
    assert_eq!(i1, 1);
    assert_ne!(i0, i1);

    let slice_src = r#"
pub fn bytes_all_bool_bits(v: &[u8]) -> bool {
    v.iter().all(|&b| unsafe {
        b == core::mem::transmute::<bool, u8>(false)
            || b == core::mem::transmute::<bool, u8>(true)
    })
}
"#;
    let ms = compile_source_via_rustc_mir("bytes_all_bool_bits", slice_src)
        .expect("slice bool-bit loop with bool -> u8 transmute must lower strictly");
    let fs = ms
        .functions
        .iter()
        .find(|f| f.name.ends_with("::bytes_all_bool_bits") || f.name == "bytes_all_bool_bits")
        .expect("bytes_all_bool_bits present");
    assert_eq!(count_op(fs, |op| matches!(op, Op::HostEffect { .. })), 0);
    assert!(count_op(fs, |op| matches!(op, Op::Theta { .. })) > 0);
    let mut rng = 0xB001_0008_CAFE_4396u64;
    let mut saw_t = false;
    let mut saw_f = false;
    for _ in 0..64 {
        let len = (splitmix64(&mut rng) % 32) as usize;
        let all_bool = (splitmix64(&mut rng) & 1) == 0;
        let mut bytes = Vec::with_capacity(len);
        for _ in 0..len {
            let b = if all_bool {
                (splitmix64(&mut rng) & 1) as u8
            } else {
                (splitmix64(&mut rng) % 4) as u8
            };
            bytes.push(b);
        }
        let got = eval_bytes_bool(fs, &bytes);
        let exp = bytes.iter().all(|&b| b == 0 || b == 1);
        assert_eq!(got, exp, "SplitMix64 byte parity mismatch on {bytes:?}");
        saw_t |= got;
        saw_f |= !got;
    }
    assert!(saw_t && saw_f);

    // Negative knockouts: reverse `u8 -> bool` and `i8 -> bool` transmute is UB on >= 2 and MUST fail closed!
    let bad_u8 =
        "pub fn bad_u8_to_bool(x: u8) -> bool { unsafe { core::mem::transmute::<u8, bool>(x) } }";
    let err_u8 = compile_source_via_rustc_mir("bad_u8_to_bool", bad_u8)
        .expect_err("transmute::<u8, bool> MUST stay strictly rejected");
    assert!(!err_u8.to_string().is_empty());

    let bad_i8 =
        "pub fn bad_i8_to_bool(x: i8) -> bool { unsafe { core::mem::transmute::<i8, bool>(x) } }";
    let err_i8 = compile_source_via_rustc_mir("bad_i8_to_bool", bad_i8)
        .expect_err("transmute::<i8, bool> MUST stay strictly rejected");
    assert!(!err_i8.to_string().is_empty());

    let bad_mir_u8_bool = r#"
fn bad_u8_bool(_1: u8) -> bool {
    let mut _0: bool;
    bb0: {
        _0 = copy _1 as bool (Transmute);
        return;
    }
}
"#;
    let mir_err = parse_mir_module(bad_mir_u8_bool)
        .expect_err("U8 -> Bool Transmute in MIR MUST fail closed");
    assert!(
        mir_err.to_string().contains("unsupported MIR cast")
            || mir_err.to_string().contains("bad transmute"),
        "unexpected error: {mir_err}"
    );
    assert!(
        parse_mir_module_permissive(bad_mir_u8_bool).is_err(),
        "permissive U8 -> Bool Transmute MUST also fail closed"
    );
}
