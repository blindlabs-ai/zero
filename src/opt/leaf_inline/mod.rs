//! Titzer `makePure` progressive relaxation + `arXiv:2609.40127` L1I utility-per-byte
//! bottom-up SCC pure-leaf RVSDG substitution (`inline_pure_leaf_calls`).
//!
//! Dissolves intra-crate `Op::HostEffect` call barriers to pure acyclic scalar leaf
//! helpers directly inside caller RVSDG regions (including `Op::Theta` bodies) while
//! failing closed on recursion, ambiguity, side-effects, type mismatches, or budgets.

#![forbid(unsafe_code)]

mod elig;
mod scc;
mod splice;

pub use elig::{is_eligible_pure_leaf, strip_dedup_suffix};
pub use scc::{inline_module_pure_leaves_scc, inline_module_pure_leaves_scc_budgeted};
pub use splice::inline_pure_leaf_calls;

/// Maximum node count for an eligible pure scalar leaf callee.
pub const MAX_LEAF_NODES: usize = 48;

/// Maximum nested inlining depth across bottom-up SCC levels.
pub const MAX_INLINE_DEPTH: usize = 2;

/// Maximum nodes added to a single caller by pure-leaf substitution.
pub const MAX_CALLER_INLINED_NODES: usize = 128;

pub(crate) const UTILITY_BASE_DELTA_C: u64 = 16;
pub(crate) const UTILITY_LAMBDA_SIMD: u64 = 256;
pub(crate) const UTILITY_BARRIER_DISSOLVE_BONUS: u64 = 128;

/// Telemetry returned by [`inline_pure_leaf_calls`] and [`inline_module_pure_leaves_scc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeafInlineStats {
    pub calls_inlined: usize,
    pub host_effects_dissolved: usize,
    pub nodes_added: usize,
    pub inlined_inside_theta: usize,
    pub skipped_ambiguous: usize,
    pub skipped_impure_or_theta: usize,
    pub skipped_signature_mismatch: usize,
    pub skipped_budget: usize,
    pub skipped_depth: usize,
}

impl LeafInlineStats {
    /// Accumulates all counters from `other` into `self`.
    pub fn accumulate_from(&mut self, other: Self) {
        self.calls_inlined += other.calls_inlined;
        self.host_effects_dissolved += other.host_effects_dissolved;
        self.nodes_added += other.nodes_added;
        self.inlined_inside_theta += other.inlined_inside_theta;
        self.skipped_ambiguous += other.skipped_ambiguous;
        self.skipped_impure_or_theta += other.skipped_impure_or_theta;
        self.skipped_signature_mismatch += other.skipped_signature_mismatch;
        self.skipped_budget += other.skipped_budget;
        self.skipped_depth += other.skipped_depth;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::host_effect::fnv1a_u16;
    use crate::ir::{
        CmpKind, ElemTy, Function, HostOracle, Op, RegionKind, SccGroup, ValueDomain,
    };

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn count_host_effects(func: &Function) -> usize {
        func.nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count()
    }

    struct WidthLeafOracle {
        leaf0_tag: u16,
        leaf1_tag: u16,
        ty: ElemTy,
        calls: usize,
    }

    impl HostOracle for WidthLeafOracle {
        fn invoke(&mut self, op_tag: u16, args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
            self.calls += 1;
            let x = args[0];
            if op_tag == self.leaf0_tag {
                let s = self.ty.cast_i64(x.wrapping_add(7));
                let t = self.ty.cast_i64(x.wrapping_add(x));
                self.ty.cast_i64(s ^ t)
            } else if op_tag == self.leaf1_tag {
                let s = self.ty.cast_i64(x.wrapping_add(7));
                let t = self.ty.cast_i64(x.wrapping_add(x));
                let l0 = self.ty.cast_i64(s ^ t);
                self.ty.cast_i64(l0.wrapping_add(3))
            } else {
                panic!("unexpected host effect tag {op_tag}");
            }
        }
    }

    struct PanicIfCalledOracle;

    impl HostOracle for PanicIfCalledOracle {
        fn invoke(&mut self, op_tag: u16, _args: &[i64], _bufs: &mut [Vec<u8>]) -> i64 {
            panic!("inlined pure function must not invoke host tag {op_tag}");
        }
    }

    fn make_width_leaf0(name: &str, ty: ElemTy) -> Function {
        let mut f = Function::new(name);
        f.return_tys = vec![ty];
        let root = f.root_region;
        let x = f.add_param("x", ty, ValueDomain::top());
        let c7 = f.push_node(root, ty, Op::ConstInt(7));
        let s = f.push_node(root, ty, Op::Add(x, c7));
        let t = f.push_node(root, ty, Op::Add(x, x));
        let r = f.push_node(root, ty, Op::BitXor(s, t));
        f.set_results(root, vec![r]);
        f.validate().expect("leaf0 valid");
        f
    }

    fn make_width_caller(name: &str, callee: &str, ty: ElemTy, tail_add: i64) -> Function {
        let mut f = Function::new(name);
        f.return_tys = vec![ty];
        let root = f.root_region;
        let x = f.add_param("x", ty, ValueDomain::top());
        let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
        let call_v = f.push_node(
            root,
            ty,
            Op::HostEffect {
                mem: mem0,
                op_tag: fnv1a_u16(callee),
                args: vec![x],
            },
        );
        let ck = f.push_node(root, ty, Op::ConstInt(tail_add));
        let r = f.push_node(root, ty, Op::Add(call_v, ck));
        f.set_results(root, vec![r]);
        f.validate().expect("caller valid");
        f
    }

    fn make_width_top_caller(name: &str, callee: &str, ty: ElemTy) -> Function {
        let mut f = Function::new(name);
        f.return_tys = vec![ty];
        let root = f.root_region;
        let x = f.add_param("x", ty, ValueDomain::top());
        let mem0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
        let call_v = f.push_node(
            root,
            ty,
            Op::HostEffect {
                mem: mem0,
                op_tag: fnv1a_u16(callee),
                args: vec![x],
            },
        );
        let c5 = f.push_node(root, ty, Op::ConstInt(5));
        let r = f.push_node(root, ty, Op::Mul(call_v, c5));
        f.set_results(root, vec![r]);
        f.validate().expect("top caller valid");
        f
    }

    fn linear_sccs(n: usize) -> Vec<SccGroup> {
        (0..n)
            .map(|i| SccGroup {
                func_ids: vec![i],
                is_recursive: false,
            })
            .collect()
    }

    #[test]
    fn two_level_scc_inline_and_eval_with_host_parity_all_int_widths() {
        let widths = [
            ElemTy::U64,
            ElemTy::I64,
            ElemTy::U32,
            ElemTy::I32,
            ElemTy::U8,
        ];
        let mut rng = 0x51C0_2026_1223_0001u64;
        for (idx, ty) in widths.into_iter().enumerate() {
            let l0_name = format!("w{idx}_leaf0");
            let l1_name = format!("w{idx}_leaf1");
            let c_name = format!("w{idx}_caller");
            let leaf0 = make_width_leaf0(&l0_name, ty);
            let leaf1 = make_width_caller(&l1_name, &l0_name, ty, 3);
            let orig_caller = make_width_top_caller(&c_name, &l1_name, ty);

            let orig_hfx = count_host_effects(&orig_caller);
            assert!(orig_hfx > 0);

            let mut samples = Vec::new();
            let mut expected = Vec::new();
            for _ in 0..8 {
                let raw = splitmix64(&mut rng) as i64;
                let sample = ty.cast_i64(raw);
                let mut oracle = WidthLeafOracle {
                    leaf0_tag: fnv1a_u16(&l0_name),
                    leaf1_tag: fnv1a_u16(&l1_name),
                    ty,
                    calls: 0,
                };
                let out = orig_caller
                    .eval_with_host(&[sample], &mut [], &mut oracle)
                    .expect("orig eval_with_host");
                assert_eq!(oracle.calls, 1);
                samples.push(sample);
                expected.push(out);
            }

            let mut funcs = vec![leaf0, leaf1, orig_caller];
            let sccs = linear_sccs(funcs.len());
            let stats = inline_module_pure_leaves_scc_budgeted(
                &mut funcs,
                &sccs,
                MAX_CALLER_INLINED_NODES,
                2_048,
                None,
            );
            assert!(stats.calls_inlined >= 2, "width {ty:?}: {stats:?}");
            assert!(stats.host_effects_dissolved >= 2, "width {ty:?}: {stats:?}");

            let inlined_hfx = count_host_effects(&funcs[2]);
            assert_eq!(inlined_hfx, 0, "width {ty:?} must dissolve all HostEffect");
            assert_ne!(inlined_hfx, orig_hfx);

            let mut no_host = PanicIfCalledOracle;
            for (sample, want) in samples.into_iter().zip(expected) {
                let got = funcs[2]
                    .eval_with_host(&[sample], &mut [], &mut no_host)
                    .expect("inlined eval_with_host");
                assert_eq!(got, want, "bit-exact parity failed for {ty:?}");
            }
        }
    }

    #[test]
    fn global_utility_prioritizes_last_barrier_dissolution() {
        let leaf = make_width_leaf0("mix_leaf", ElemTy::U32);
        let caller_last = make_width_caller("caller_last", "mix_leaf", ElemTy::U32, 1);

        let mut caller_partial = Function::new("caller_partial");
        caller_partial.return_tys = vec![ElemTy::U32];
        let root = caller_partial.root_region;
        let x = caller_partial.add_param("x", ElemTy::U32, ValueDomain::top());
        let mem0 = caller_partial.push_node(root, ElemTy::MemToken, Op::MemInit);
        let h_ext = caller_partial.push_node(
            root,
            ElemTy::U32,
            Op::HostEffect {
                mem: mem0,
                op_tag: fnv1a_u16("external_io_unresolvable"),
                args: vec![x],
            },
        );
        let h_mix = caller_partial.push_node(
            root,
            ElemTy::U32,
            Op::HostEffect {
                mem: mem0,
                op_tag: fnv1a_u16("mix_leaf"),
                args: vec![h_ext],
            },
        );
        caller_partial.set_results(root, vec![h_mix]);
        caller_partial.validate().expect("partial caller valid");

        let mut funcs = vec![leaf, caller_partial, caller_last];
        let sccs = linear_sccs(funcs.len());
        let stats = inline_module_pure_leaves_scc_budgeted(&mut funcs, &sccs, 128, 4, None);
        assert_eq!(stats.calls_inlined, 1);
        assert_eq!(count_host_effects(&funcs[2]), 0);
        assert_eq!(count_host_effects(&funcs[1]), 2);
        assert_ne!(count_host_effects(&funcs[2]), count_host_effects(&funcs[1]));
    }

    #[test]
    fn global_utility_prioritizes_theta_loop_over_non_loop() {
        let leaf = make_width_leaf0("theta_mix", ElemTy::U32);
        let caller_flat = make_width_caller("caller_flat", "theta_mix", ElemTy::U32, 1);

        let mut caller_theta = Function::new("caller_theta");
        caller_theta.return_tys = vec![ElemTy::U32];
        let root = caller_theta.root_region;
        let x = caller_theta.add_param("x", ElemTy::U32, ValueDomain::top());
        let mem0 = caller_theta.push_node(root, ElemTy::MemToken, Op::MemInit);
        let c0 = caller_theta.push_node(root, ElemTy::U64, Op::ConstInt(0));
        let c4 = caller_theta.push_node(root, ElemTy::U64, Op::ConstInt(4));

        let body = caller_theta.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
        let bi = caller_theta.add_region_arg(body, ElemTy::U64, None);
        let ba = caller_theta.add_region_arg(body, ElemTy::U32, None);
        let bm = caller_theta.add_region_arg(body, ElemTy::MemToken, None);
        let na = caller_theta.push_node(
            body,
            ElemTy::U32,
            Op::HostEffect {
                mem: bm,
                op_tag: fnv1a_u16("theta_mix"),
                args: vec![ba],
            },
        );
        let one = caller_theta.push_node(body, ElemTy::U64, Op::ConstInt(1));
        let ni = caller_theta.push_node(body, ElemTy::U64, Op::Add(bi, one));
        let cont = caller_theta.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Ult, ni, c4));
        caller_theta.set_results(body, vec![cont, ni, na, bm]);

        let th = caller_theta.push_node(
            root,
            ElemTy::U32,
            Op::Theta {
                inputs: vec![c0, x, mem0],
                body,
                output_tys: vec![ElemTy::U64, ElemTy::U32, ElemTy::MemToken],
            },
        );
        caller_theta.regions[body].kind = RegionKind::ThetaBody { theta_node: th };
        let res = caller_theta.push_node(
            root,
            ElemTy::U32,
            Op::Project {
                owner: th,
                index: 1,
            },
        );
        caller_theta.set_results(root, vec![res]);
        caller_theta.validate().expect("theta caller valid");

        let mut funcs = vec![leaf, caller_flat, caller_theta];
        let sccs = linear_sccs(funcs.len());
        let stats = inline_module_pure_leaves_scc_budgeted(&mut funcs, &sccs, 128, 4, None);
        assert_eq!(stats.calls_inlined, 1);
        assert_eq!(stats.inlined_inside_theta, 1);
        assert_eq!(count_host_effects(&funcs[2]), 0);
        assert_eq!(count_host_effects(&funcs[1]), 1);
    }
}
