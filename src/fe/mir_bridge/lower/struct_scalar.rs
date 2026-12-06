//! Struct scalarization from MIR `field_hints`, braced `AdtAgg` sites, and `raw_ty` equivalence.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::ElemTy;

use super::super::{MirFn, MirOperand, MirPlace, MirProj, MirRvalue, MirStmt, MirTerm, MirTy};

const MAX_SCALARIZED_FIELDS: usize = 32;

pub(super) fn is_braced_struct_variant(variant: &str) -> bool {
    let segs: Vec<&str> = variant
        .split("::")
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('<'))
        .collect();
    if segs.len() <= 1 {
        return true;
    }
    let prev = segs[segs.len() - 2];
    prev.starts_with(|c: char| c.is_ascii_lowercase()) || matches!(prev, "crate" | "super" | "self")
}

#[derive(Clone, Default)]
struct FieldSchema {
    fields: BTreeMap<usize, Option<MirTy>>,
    nested: BTreeMap<usize, BTreeMap<usize, Option<MirTy>>>,
    max_field: Option<usize>,
}

impl FieldSchema {
    fn merge_field(&mut self, idx: usize, ty: &MirTy) {
        if idx >= MAX_SCALARIZED_FIELDS {
            return;
        }
        self.max_field = Some(self.max_field.map_or(idx, |m| m.max(idx)));
        merge_slot(&mut self.fields, idx, ty);
    }

    fn merge_nested(&mut self, idx: usize, sub_idx: usize, ty: &MirTy) {
        if idx >= MAX_SCALARIZED_FIELDS || sub_idx >= MAX_SCALARIZED_FIELDS {
            return;
        }
        self.max_field = Some(self.max_field.map_or(idx, |m| m.max(idx)));
        self.fields.entry(idx).or_insert(Some(MirTy::Opaque));
        let sub_map = self.nested.entry(idx).or_default();
        merge_slot(sub_map, sub_idx, ty);
    }

    fn merge_from(&mut self, other: &FieldSchema) {
        if let Some(m) = other.max_field {
            self.max_field = Some(self.max_field.map_or(m, |cur| cur.max(m)));
        }
        for (&idx, slot) in &other.fields {
            if let Some(ty) = slot {
                merge_slot(&mut self.fields, idx, ty);
            } else {
                self.fields.insert(idx, None);
            }
        }
        for (&idx, sub_map) in &other.nested {
            let dst = self.nested.entry(idx).or_default();
            for (&sub_idx, slot) in sub_map {
                if let Some(ty) = slot {
                    merge_slot(dst, sub_idx, ty);
                } else {
                    dst.insert(sub_idx, None);
                }
            }
        }
    }

    fn build_tuple_ty(&self) -> Option<MirTy> {
        let max_f = self.max_field?;
        if max_f >= MAX_SCALARIZED_FIELDS {
            return None;
        }
        let mut out = Vec::with_capacity(max_f + 1);
        for idx in 0..=max_f {
            let base = match self.fields.get(&idx) {
                Some(Some(ty)) => ty.clone(),
                Some(None) => MirTy::Opaque,
                None => MirTy::Unit,
            };
            if matches!(base, MirTy::Opaque)
                && let Some(sub_map) = self.nested.get(&idx)
                && let Some(&sub_max) = sub_map.keys().max()
                && sub_max < MAX_SCALARIZED_FIELDS
            {
                let mut sub_fields = Vec::with_capacity(sub_max + 1);
                for sidx in 0..=sub_max {
                    let sty = match sub_map.get(&sidx) {
                        Some(Some(t)) => t.clone(),
                        Some(None) => MirTy::Opaque,
                        None => MirTy::Unit,
                    };
                    sub_fields.push(sty);
                }
                out.push(MirTy::Tuple(sub_fields));
            } else {
                out.push(base);
            }
        }
        Some(MirTy::Tuple(out))
    }
}

fn merge_slot(map: &mut BTreeMap<usize, Option<MirTy>>, idx: usize, ty: &MirTy) {
    match map.get_mut(&idx) {
        None => {
            map.insert(idx, Some(ty.clone()));
        }
        Some(slot @ Some(MirTy::Opaque)) if !matches!(ty, MirTy::Opaque) => {
            *slot = Some(ty.clone());
        }
        Some(slot) => {
            if let Some(cur) = slot
                && *cur != *ty
                && !matches!(ty, MirTy::Opaque)
            {
                *slot = None;
            }
        }
    }
}

pub(in crate::fe::mir_bridge) fn scalarize_mir_fn_locals(mir_fn: &mut MirFn) {
    let excluded = collect_excluded_locals(mir_fn);
    let mut raw_schemas: BTreeMap<String, FieldSchema> = BTreeMap::new();
    let mut local_schemas: BTreeMap<usize, FieldSchema> = BTreeMap::new();

    for hint in &mir_fn.field_hints {
        let local = hint.place.local;
        if local >= mir_fn.locals.len() || excluded.contains(&local) {
            continue;
        }
        let Some((expect_deref, base_raw)) =
            eligible_struct_local(&mir_fn.locals[local].ty, &mir_fn.locals[local].raw_ty)
        else {
            continue;
        };
        let rest = match hint.place.projs.first() {
            Some(MirProj::Deref) if expect_deref => &hint.place.projs[1..],
            _ if !expect_deref => &hint.place.projs[..],
            _ => continue,
        };
        match rest {
            [MirProj::Field(f)] => {
                local_schemas
                    .entry(local)
                    .or_default()
                    .merge_field(*f, &hint.ty);
                if let Some(raw_key) = base_raw {
                    raw_schemas
                        .entry(raw_key.to_owned())
                        .or_default()
                        .merge_field(*f, &hint.ty);
                }
            }
            [MirProj::Field(f0), MirProj::Field(f1)] => {
                local_schemas
                    .entry(local)
                    .or_default()
                    .merge_nested(*f0, *f1, &hint.ty);
                if let Some(raw_key) = base_raw {
                    raw_schemas
                        .entry(raw_key.to_owned())
                        .or_default()
                        .merge_nested(*f0, *f1, &hint.ty);
                }
            }
            _ => {}
        }
    }

    for block in &mir_fn.blocks {
        for stmt in &block.stmts {
            if let MirStmt::Assign(dest, MirRvalue::AdtAgg(variant, ops, true)) = stmt
                && dest.projs.is_empty()
                && dest.local < mir_fn.locals.len()
                && !excluded.contains(&dest.local)
                && is_braced_struct_variant(variant)
                && !ops.is_empty()
                && ops.len() <= MAX_SCALARIZED_FIELDS
                && let Some((false, base_raw)) = eligible_struct_local(
                    &mir_fn.locals[dest.local].ty,
                    &mir_fn.locals[dest.local].raw_ty,
                )
            {
                for (idx, op) in ops.iter().enumerate() {
                    let op_ty = infer_operand_mir_ty(op, mir_fn);
                    local_schemas
                        .entry(dest.local)
                        .or_default()
                        .merge_field(idx, &op_ty);
                    if let Some(raw_key) = base_raw {
                        raw_schemas
                            .entry(raw_key.to_owned())
                            .or_default()
                            .merge_field(idx, &op_ty);
                    }
                }
            }
        }
    }

    for (idx, decl) in mir_fn.locals.iter_mut().enumerate() {
        if idx == 0 || excluded.contains(&idx) {
            continue;
        }
        let Some((is_ptr, base_raw)) = eligible_struct_local(&decl.ty, &decl.raw_ty) else {
            continue;
        };
        let mut combined = FieldSchema::default();
        if let Some(raw_key) = base_raw
            && let Some(rs) = raw_schemas.get(raw_key)
        {
            combined.merge_from(rs);
        }
        if let Some(ls) = local_schemas.get(&idx) {
            combined.merge_from(ls);
        }
        let Some(tuple_ty) = combined.build_tuple_ty() else {
            continue;
        };
        if is_ptr {
            if let MirTy::PtrTo(mutable, _) = decl.ty {
                decl.ty = MirTy::PtrTo(mutable, Box::new(tuple_ty));
            }
        } else {
            decl.ty = tuple_ty;
        }
    }
}

fn eligible_struct_local<'a>(ty: &MirTy, raw_ty: &'a str) -> Option<(bool, Option<&'a str>)> {
    match ty {
        MirTy::Opaque => {
            let base = unwrap_ref_raw_ty(raw_ty, false);
            Some((false, base))
        }
        MirTy::PtrTo(_, inner) if matches!(**inner, MirTy::Opaque) => {
            let base = unwrap_ref_raw_ty(raw_ty, true);
            Some((true, base))
        }
        _ => None,
    }
}

fn unwrap_ref_raw_ty(raw: &str, expect_ref: bool) -> Option<&str> {
    let t = raw.trim();
    if t.is_empty() {
        return None;
    }
    let inner = if expect_ref {
        let after_amp = t
            .strip_prefix("&mut ")
            .or_else(|| t.strip_prefix('&'))?
            .trim();
        if let Some(after_lt) = after_amp.strip_prefix('\'') {
            let (_, tail) = after_lt.split_once(char::is_whitespace)?;
            tail.trim()
        } else {
            after_amp
        }
    } else {
        t
    };
    if inner.is_empty()
        || inner.starts_with('&')
        || inner.starts_with('*')
        || inner.starts_with('[')
        || inner.starts_with('(')
        || inner.starts_with("fn(")
    {
        return None;
    }
    Some(inner)
}

fn infer_operand_mir_ty(op: &MirOperand, mir_fn: &MirFn) -> MirTy {
    match op {
        MirOperand::ConstInt(_, e) => MirTy::Scalar(*e),
        MirOperand::ConstF32(_) => MirTy::Scalar(ElemTy::F32),
        MirOperand::ConstUnit => MirTy::Unit,
        MirOperand::ConstNone => MirTy::OptionTy(Box::new(MirTy::Opaque)),
        MirOperand::ConstRange(_, _, ty) => MirTy::Range(*ty),
        MirOperand::ConstAlloc(_, ty) => ty.clone(),
        MirOperand::ConstTable(elem, len, _) => MirTy::Ref(false, *elem, Some(*len), false),
        MirOperand::Copy(p) | MirOperand::Move(p) if p.projs.is_empty() => mir_fn
            .locals
            .get(p.local)
            .map_or(MirTy::Opaque, |d| d.ty.clone()),
        _ => MirTy::Opaque,
    }
}

fn collect_excluded_locals(mir_fn: &MirFn) -> BTreeSet<usize> {
    let mut excluded = BTreeSet::new();
    for block in &mir_fn.blocks {
        for stmt in &block.stmts {
            if let MirStmt::Assign(dest, rval) = stmt {
                mark_place_downcast(dest, &mut excluded);
                match rval {
                    MirRvalue::Discriminant(p) => {
                        if p.projs.is_empty() || p.projs == [MirProj::Deref] {
                            excluded.insert(p.local);
                        }
                        mark_place_downcast(p, &mut excluded);
                    }
                    MirRvalue::Ref(place) => mark_place_downcast(place, &mut excluded),
                    MirRvalue::Use(op)
                    | MirRvalue::UnaryNeg(op)
                    | MirRvalue::UnaryNot(op)
                    | MirRvalue::Cast(op, _)
                    | MirRvalue::PtrMetadata(op)
                    | MirRvalue::RepeatAgg(op, _) => {
                        mark_operand_downcast(op, &mut excluded);
                    }
                    MirRvalue::Binary(_, a, b) => {
                        mark_operand_downcast(a, &mut excluded);
                        mark_operand_downcast(b, &mut excluded);
                    }
                    MirRvalue::TupleAgg(ops) | MirRvalue::AdtAgg(_, ops, _) => {
                        for op in ops {
                            mark_operand_downcast(op, &mut excluded);
                        }
                    }
                    MirRvalue::RangeAgg(start, end, _) => {
                        mark_operand_downcast(start, &mut excluded);
                        mark_operand_downcast(end, &mut excluded);
                    }
                    MirRvalue::RangeToAgg(end, _) => {
                        mark_operand_downcast(end, &mut excluded);
                    }
                    MirRvalue::RangeFromAgg(start, _) => {
                        mark_operand_downcast(start, &mut excluded);
                    }
                }
            }
        }
        match &block.term {
            MirTerm::Assert(cond, _, _, _) => mark_operand_downcast(cond, &mut excluded),
            MirTerm::SwitchInt(disc, _, _) => mark_operand_downcast(disc, &mut excluded),
            MirTerm::Call(_, args, dest, _) | MirTerm::CallDiverge(_, args, dest) => {
                mark_place_downcast(dest, &mut excluded);
                for op in args {
                    mark_operand_downcast(op, &mut excluded);
                }
            }
            MirTerm::Drop(place, _) => mark_place_downcast(place, &mut excluded),
            MirTerm::Goto(_) | MirTerm::Return | MirTerm::Unreachable => {}
        }
    }
    excluded
}

fn mark_place_downcast(place: &MirPlace, excluded: &mut BTreeSet<usize>) {
    if place
        .projs
        .iter()
        .any(|p| matches!(p, MirProj::Downcast(_)))
    {
        excluded.insert(place.local);
    }
}

fn mark_operand_downcast(op: &MirOperand, excluded: &mut BTreeSet<usize>) {
    if let MirOperand::Copy(p) | MirOperand::Move(p) = op {
        mark_place_downcast(p, excluded);
    }
}
