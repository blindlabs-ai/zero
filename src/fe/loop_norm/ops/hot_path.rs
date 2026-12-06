//! Classifies `Op::Theta` loops into whole-pure, hot-path-pure with cold-exit
//! effects, or hot-path-impure for hot-path/cold-exit splitting by delegating
//! directly to `crate::opt::hot_path_split::classify_theta_hot_path` (SSOT).

use crate::ir::{Function, NodeId};
use crate::opt::hot_path_split::{ThetaHotPathClass, classify_theta_hot_path};

/// Purity classification of an `Op::Theta` node with respect to its continuing back-edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotPathThetaClass {
    /// Entire `Op::Theta` body (including all nested regions) has no `Op::HostEffect`.
    PureWholeTheta,
    /// `Op::HostEffect` appears strictly inside `Op::Gamma` arms that force loop exit (`cont == 0`).
    PureHotPathColdExit,
    /// `Op::HostEffect` occurs on the continuing back-edge (or `theta_node` is not a splittable `Op::Theta`).
    ImpureHotPath,
}

/// Classifies `theta_node` in `func` into `PureWholeTheta`, `PureHotPathColdExit`, or `ImpureHotPath`.
#[must_use]
pub fn classify_hot_path_theta(func: &Function, theta_node: NodeId) -> HotPathThetaClass {
    match classify_theta_hot_path(func, theta_node) {
        ThetaHotPathClass::PureWhole => HotPathThetaClass::PureWholeTheta,
        ThetaHotPathClass::PureHotPathColdExit { .. } => HotPathThetaClass::PureHotPathColdExit,
        ThetaHotPathClass::ImpureHotPath => HotPathThetaClass::ImpureHotPath,
    }
}

#[cfg(test)]
mod tests {
    use super::{HotPathThetaClass, classify_hot_path_theta};
    use crate::ir::{CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionKind};

    fn build_theta_with_mode(mode: u8) -> (Function, NodeId) {
        let mut f = Function::new("hot_path_cls");
        f.return_tys = vec![ElemTy::I64];
        let root = f.root_region;
        let x0 = f.add_region_arg(root, ElemTy::I64, None);
        let m0 = f.push_node(root, ElemTy::MemToken, Op::MemInit);
        let body = f.new_region(root, RegionKind::ThetaBody { theta_node: 0 });
        let bi = f.add_region_arg(body, ElemTy::I64, None);
        let bm = f.add_region_arg(body, ElemTy::MemToken, None);
        let one = f.push_node(body, ElemTy::I64, Op::ConstInt(1));
        let next_i = f.push_node(body, ElemTy::I64, Op::Add(bi, one));
        let limit = f.push_node(body, ElemTy::I64, Op::ConstInt(8));
        let in_bounds = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Lt, next_i, limit));
        let z_i64 = f.push_node(body, ElemTy::I64, Op::ConstInt(0));
        let is_err = f.push_node(body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, bi, z_i64));
        let hot_bm = if mode == 4 {
            f.push_node(
                body,
                ElemTy::MemToken,
                Op::SafetyAssert {
                    mem: bm,
                    cond: in_bounds,
                    kind: ObligationKind::ExplicitAssert,
                },
            )
        } else {
            bm
        };

        let (cont, out_m) = match mode {
            0 => (in_bounds, hot_bm),
            1 | 2 | 4 => {
                let br0 = f.new_region(
                    body,
                    RegionKind::GammaBranch {
                        gamma_node: 0,
                        branch_idx: 0,
                    },
                );
                let br1 = f.new_region(
                    body,
                    RegionKind::GammaBranch {
                        gamma_node: 0,
                        branch_idx: 1,
                    },
                );
                let m_hot = f.add_region_arg(br0, ElemTy::MemToken, None);
                let c_hot = f.push_node(br0, ElemTy::Bool, Op::ConstInt(1));
                f.set_results(br0, vec![c_hot, m_hot]);

                let m_cold = f.add_region_arg(br1, ElemTy::MemToken, None);
                let fx = f.push_node(
                    br1,
                    ElemTy::MemToken,
                    Op::HostEffect {
                        mem: m_cold,
                        op_tag: 0xD20F,
                        args: Vec::new(),
                    },
                );
                let c_cold = f.push_node(
                    br1,
                    ElemTy::Bool,
                    Op::ConstInt(if mode == 2 { 1 } else { 0 }),
                );
                f.set_results(br1, vec![c_cold, fx]);

                let g = f.push_node(
                    body,
                    ElemTy::Bool,
                    Op::Gamma {
                        pred: is_err,
                        inputs: vec![hot_bm],
                        branches: vec![br0, br1],
                        output_tys: vec![ElemTy::Bool, ElemTy::MemToken],
                    },
                );
                let not_exited =
                    f.push_node(body, ElemTy::Bool, Op::Project { owner: g, index: 0 });
                let gm = f.push_node(body, ElemTy::MemToken, Op::Project { owner: g, index: 1 });
                let cont = f.push_node(body, ElemTy::Bool, Op::BitAnd(not_exited, in_bounds));
                (cont, gm)
            }
            _ => {
                let fx = f.push_node(
                    body,
                    ElemTy::MemToken,
                    Op::HostEffect {
                        mem: hot_bm,
                        op_tag: 0xDEAD,
                        args: Vec::new(),
                    },
                );
                (in_bounds, fx)
            }
        };
        f.set_results(body, vec![cont, next_i, out_m]);
        let theta = f.push_node(
            root,
            ElemTy::I64,
            Op::Theta {
                inputs: vec![x0, m0],
                body,
                output_tys: vec![ElemTy::I64, ElemTy::MemToken],
            },
        );
        let res = f.push_node(
            root,
            ElemTy::I64,
            Op::Project {
                owner: theta,
                index: 0,
            },
        );
        f.set_results(root, vec![res]);
        (f, theta)
    }

    #[test]
    fn classifies_pure_cold_exit_and_impure_thetas() {
        let (f_pure, t_pure) = build_theta_with_mode(0);
        assert_eq!(
            classify_hot_path_theta(&f_pure, t_pure),
            HotPathThetaClass::PureWholeTheta
        );

        let (f_split, t_split) = build_theta_with_mode(1);
        assert_eq!(
            classify_hot_path_theta(&f_split, t_split),
            HotPathThetaClass::PureHotPathColdExit
        );

        let (f_safety_split, t_safety_split) = build_theta_with_mode(4);
        assert_eq!(
            classify_hot_path_theta(&f_safety_split, t_safety_split),
            HotPathThetaClass::PureHotPathColdExit
        );

        let (f_cont_arm, t_cont_arm) = build_theta_with_mode(2);
        assert_eq!(
            classify_hot_path_theta(&f_cont_arm, t_cont_arm),
            HotPathThetaClass::ImpureHotPath
        );

        let (f_impure, t_impure) = build_theta_with_mode(3);
        assert_eq!(
            classify_hot_path_theta(&f_impure, t_impure),
            HotPathThetaClass::ImpureHotPath
        );
    }
}
