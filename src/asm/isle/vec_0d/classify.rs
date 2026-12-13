//! Single-pass `O(N)` `classify_theta_0d` classifier unifying all 6 packed-SIMD selectors
//! onto the 2-axis `VecPlan = TripMode x DataFlow` algebra.

use crate::asm::target::TargetCpu;
use crate::ir::{ArchProfile, ElemTy, Function, LoopSelectorId, Op, SafetyWitness};
use crate::monoid::{classify_monoid_theta_raw, classify_vec_algebra_raw, detect_0d_lut8};
use crate::opt::monoid_vec::{
    BytePredKind, classify_twobuf_byte_scan_raw, classify_write_once_latch_raw,
};

use super::super::monoid_avx2::classify_monoid_avx2_summary;
use super::super::sgemm_common::detect_sgemm_or_canon;
use super::const_unroll::classify_const_unroll;
use super::types::{
    CountedBoundKind, DataFlow, EarlyExitPredKind, FnShapeSummary, TripMode, VecPlan, VecRoute,
};

fn summarize_fn_shape(func: &Function) -> FnShapeSummary {
    let mut s = FnShapeSummary::default();
    for b in &func.bufs {
        if b.elem_ty == ElemTy::F32 {
            s.f32_buf_count += 1;
        }
        if matches!(b.elem_ty, ElemTy::U8 | ElemTy::I8) {
            s.has_u8_or_i8_buf = true;
        }
    }
    s.has_non_mem_ret = func.return_tys.iter().any(|t| !t.is_mem_token());
    for node in &func.nodes {
        match node.op {
            Op::Theta { .. } => s.theta_count += 1,
            Op::Gamma { .. } => s.gamma_count += 1,
            Op::Load { .. } => s.has_loads = true,
            Op::Store { .. } => s.has_stores = true,
            Op::Mul(..) | Op::Add(..) | Op::Fma(..) if node.ty == ElemTy::F32 => {
                s.has_f32_mul_add = true;
            }
            _ => {}
        }
    }
    s
}

/// Performs a single `O(N)` classification pass over `func`, producing a unified
/// [`VecPlan`] across `(TripMode, DataFlow)` and all eligible `LoopSelectorId` cells.
#[must_use]
pub fn classify_theta_0d(
    func: &Function,
    _safety: Option<&SafetyWitness>,
    profile: ArchProfile,
    cpu: TargetCpu,
) -> Option<VecPlan> {
    if func.validate().is_err() {
        return None;
    }
    if matches!(profile, ArchProfile::Wasm32Simd128) && func.bufs.is_empty() {
        return None;
    }

    let shape = summarize_fn_shape(func);
    let mut routes: Vec<VecRoute> = Vec::with_capacity(4);
    let is_x86_avx = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512);

    // 1. Straight-line 0D constant-trip copy/fill & lane transforms (`16..=128 B`).
    let const_unroll =
        if profile == ArchProfile::X86_64Avx2 && shape.theta_count >= 1 && shape.has_stores {
            classify_const_unroll(func)
        } else {
            None
        };
    let delegate_const_copy = const_unroll
        .as_ref()
        .is_some_and(|cu| cu.all_legacy_copy_fill_le64 && !cu.has_post_ops);
    if let Some(ref cu) = const_unroll {
        let max_bytes = cu.steps.iter().map(|s| s.total_bytes).max().unwrap_or(32);
        let unroll_width = if max_bytes >= 32 { 32 } else { 16 };
        let bound_mode = TripMode::ConstSmall {
            bytes: max_bytes,
            unroll_width,
        };
        routes.push(VecRoute {
            selector: LoopSelectorId::ThetaSimdLoop,
            trip_mode: bound_mode,
            data_flow: DataFlow::LaneMap,
        });
    }

    // 2. GemmTile (`SgemmAvx512` / `SgemmAvx2`): requires >= 3 nested Thetas & >= 3 F32 bufs.
    if shape.theta_count >= 3 && shape.f32_buf_count >= 3 && shape.has_f32_mul_add {
        let sgemm_ok = detect_sgemm_or_canon(func).is_some();
        if sgemm_ok {
            let tm = TripMode::Counted {
                bound_kind: CountedBoundKind::MatrixTile,
            };
            if cpu.spec().evex_512 && profile == ArchProfile::X86_64Avx512 {
                routes.push(VecRoute {
                    selector: LoopSelectorId::SgemmAvx512,
                    trip_mode: tm,
                    data_flow: DataFlow::GemmTile,
                });
            }
            if profile == ArchProfile::X86_64Avx2 {
                routes.push(VecRoute {
                    selector: LoopSelectorId::SgemmAvx2,
                    trip_mode: tm,
                    data_flow: DataFlow::GemmTile,
                });
            }
        }
    }

    // 3. MonoidFold & EarlyExit (`MonoidAvx2` + `VecAlgebraAvx2`), sharing guard structure.
    let mut legacy_monoid_covered = false;
    if is_x86_avx && !func.bufs.is_empty() {
        if shape.theta_count >= 1 {
            if let Some(mplan) = classify_monoid_theta_raw(func, None) {
                let kind_tag = classify_monoid_avx2_summary(func).map(|s| s.kind_tag);
                let is_early_scan = kind_tag.as_deref() == Some("byte_pred_scan");
                let (tm, df) = if is_early_scan {
                    (
                        TripMode::EarlyExit {
                            pred_kind: EarlyExitPredKind::SingleBufBytePred,
                        },
                        DataFlow::ByteScan2Buf,
                    )
                } else {
                    (
                        TripMode::Counted {
                            bound_kind: if shape.gamma_count > 0 {
                                CountedBoundKind::GuardedBailout
                            } else {
                                CountedBoundKind::Symbolic
                            },
                        },
                        DataFlow::MonoidFold,
                    )
                };
                if !is_early_scan || !mplan.slice_args.is_empty() {
                    legacy_monoid_covered = true;
                    routes.push(VecRoute {
                        selector: LoopSelectorId::MonoidAvx2,
                        trip_mode: tm,
                        data_flow: df,
                    });
                }
            }
        } else if detect_0d_lut8(func).is_some() {
            routes.push(VecRoute {
                selector: LoopSelectorId::MonoidAvx2,
                trip_mode: TripMode::ConstSmall {
                    bytes: 8,
                    unroll_width: 16,
                },
                data_flow: DataFlow::MonoidFold,
            });
        }

        if shape.theta_count >= 1 && !legacy_monoid_covered {
            if let Some(twobuf) = classify_twobuf_byte_scan_raw(func, None) {
                let pred_kind = match twobuf.pred {
                    BytePredKind::TwoBufMismatch { buf_a, buf_b, .. } if buf_a == buf_b => {
                        EarlyExitPredKind::OneSliceTwoOffset
                    }
                    _ => EarlyExitPredKind::TwoBufMismatch,
                };
                routes.push(VecRoute {
                    selector: LoopSelectorId::VecAlgebraAvx2,
                    trip_mode: TripMode::EarlyExit { pred_kind },
                    data_flow: DataFlow::ByteScan2Buf,
                });
            } else if let Ok(va) = classify_vec_algebra_raw(func, None, false) {
                let is_scan =
                    matches!(va.kind, crate::monoid::CanonVecAlgebraKind::BytePredScan(_));
                routes.push(VecRoute {
                    selector: LoopSelectorId::VecAlgebraAvx2,
                    trip_mode: if is_scan {
                        TripMode::EarlyExit {
                            pred_kind: EarlyExitPredKind::SingleBufBytePred,
                        }
                    } else {
                        TripMode::Counted {
                            bound_kind: if shape.gamma_count > 0 {
                                CountedBoundKind::StripMined
                            } else {
                                CountedBoundKind::Symbolic
                            },
                        }
                    },
                    data_flow: if is_scan {
                        DataFlow::ByteScan2Buf
                    } else {
                        DataFlow::MonoidFold
                    },
                });
            } else if classify_write_once_latch_raw(func).is_some() {
                routes.push(VecRoute {
                    selector: LoopSelectorId::VecAlgebraAvx2,
                    trip_mode: TripMode::EarlyExit {
                        pred_kind: EarlyExitPredKind::SingleBufBytePred,
                    },
                    data_flow: DataFlow::ByteScan2Buf,
                });
            } else if crate::monoid::classify_twobuf_reduce_raw(func)
                .is_some_and(|spec| spec.is_directly_lowerable())
            {
                routes.push(VecRoute {
                    selector: LoopSelectorId::VecAlgebraAvx2,
                    trip_mode: TripMode::Counted {
                        bound_kind: if shape.gamma_count > 0 {
                            CountedBoundKind::StripMined
                        } else {
                            CountedBoundKind::Symbolic
                        },
                    },
                    data_flow: DataFlow::MonoidFold,
                });
            }
        }
    }

    // 4. Counted `ThetaSimdLoop` (`u8_theta_map`, `simd_loop`, `batch_0d1d`).
    if profile == ArchProfile::X86_64Avx2
        && shape.theta_count >= 1
        && !func.bufs.is_empty()
        && !routes
            .iter()
            .any(|r| r.selector == LoopSelectorId::ThetaSimdLoop)
    {
        let bound_kind = if shape.gamma_count >= 2 {
            CountedBoundKind::StripMined
        } else if shape.gamma_count == 1 {
            CountedBoundKind::GuardedBailout
        } else {
            CountedBoundKind::Symbolic
        };
        let df = if shape.has_stores {
            DataFlow::LaneMap
        } else {
            DataFlow::MonoidFold
        };
        routes.push(VecRoute {
            selector: LoopSelectorId::ThetaSimdLoop,
            trip_mode: TripMode::Counted { bound_kind },
            data_flow: df,
        });
    }

    // 5. Straight-line 0D/1D batches (`U8x32Batch` and `UnrolledLane`), only when no Theta/Gamma.
    if shape.theta_count == 0 && shape.gamma_count == 0 {
        if profile == ArchProfile::X86_64Avx2 {
            routes.push(VecRoute {
                selector: LoopSelectorId::U8x32Batch,
                trip_mode: TripMode::Counted {
                    bound_kind: CountedBoundKind::StaticConst,
                },
                data_flow: DataFlow::LaneMap,
            });
        }
        if !func.bufs.is_empty() {
            let block_bytes = func.bufs.first().map_or(16, |b| b.block_bytes()) as u16;
            routes.push(VecRoute {
                selector: LoopSelectorId::UnrolledLane,
                trip_mode: TripMode::ConstSmall {
                    bytes: block_bytes.max(8),
                    unroll_width: 32,
                },
                data_flow: DataFlow::LaneMap,
            });
        }
    }

    let first = *routes.first()?;
    Some(VecPlan {
        trip_mode: first.trip_mode,
        data_flow: first.data_flow,
        primary_selector: first.selector,
        routes,
        const_unroll,
        delegate_const_copy,
    })
}
