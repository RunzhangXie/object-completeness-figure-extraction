"""World state, ownership invariants, operation application and hashing.

``RevisionContext`` is the immutable-by-convention container passed to the E0
engine: visible owner masks (one boolean mask per primitive owner), object
specs/constraints, known foreign masks, per-object target-ink support masks,
and optionally the source image for colour semantics.

Ownership invariant: a visible pixel has at most one primitive owner.  Data
trajectories never duplicate pixels: a shared stroke is one object record whose
``references`` list contains several trajectory reference ids.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

import numpy as np

from .masks import bbox_from_mask, mask_sha256
from .occlusion import occlusion_violations, relation_edges
from .schema import (
    CandidateState,
    ObjectSpec,
    PixelOperation,
    canonical_json,
    sha256_json,
)


class OperationError(ValueError):
    """Raised when an operation is structurally invalid for a concrete state."""


class StateValidationError(ValueError):
    """Raised when an initial context violates state invariants."""

    def __init__(self, violations):
        self.violations = list(violations)
        super().__init__(f"invalid initial RevisionContext: {self.violations}")


# ---------------------------------------------------------------------------
# mask coercion helpers
# ---------------------------------------------------------------------------
def _coerce_mask(value, shape: tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != shape:
        raise ValueError(f"{name}: shape {arr.shape} != expected {shape}")
    if arr.dtype == bool:
        return arr.astype(bool, copy=True)
    if arr.dtype.kind in "iu":
        if not np.isin(arr, [0, 1]).all():
            raise ValueError(f"{name}: integer mask values must be 0/1")
        return arr.astype(bool, copy=True)
    raise ValueError(f"{name}: mask must be boolean or 0/1 integer, got {arr.dtype}")


def union_masks(masks: Mapping[str, np.ndarray], exclude: str | None = None) -> np.ndarray:
    out = None
    for oid in sorted(masks):
        if oid == exclude:
            continue
        out = masks[oid].copy() if out is None else (out | masks[oid])
    if out is None:
        raise ValueError("no masks to union")
    return out


# ---------------------------------------------------------------------------
# RevisionContext
# ---------------------------------------------------------------------------
@dataclass
class RevisionContext:
    case_id: str
    shape: tuple[int, int]
    masks: dict[str, np.ndarray]
    specs: dict[str, ObjectSpec]
    foreign_masks: dict[str, np.ndarray] = field(default_factory=dict)
    support_masks: dict[str, np.ndarray] = field(default_factory=dict)
    observed_ink_mask: np.ndarray | None = None
    image: np.ndarray | None = None
    reference_registry: dict[str, str] | None = None
    mask_paths: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    background_rgb: tuple[int, int, int] = (255, 255, 255)

    # -- construction / normalisation -------------------------------------
    def __post_init__(self):
        if not self.case_id:
            raise ValueError("case_id must be non-empty")
        if len(self.shape) != 2:
            raise ValueError("shape must be (H, W)")
        h, w = int(self.shape[0]), int(self.shape[1])
        if h <= 0 or w <= 0:
            raise ValueError("shape dimensions must be positive")
        self.shape = (h, w)
        self.masks = dict(self.masks)
        self.specs = dict(self.specs)
        if set(self.masks) != set(self.specs):
            raise ValueError(
                f"masks/specs keys differ: {sorted(set(self.masks) ^ set(self.specs))}"
            )
        for oid in sorted(self.masks):
            self.masks[oid] = _coerce_mask(self.masks[oid], self.shape, f"mask[{oid}]")
        self.foreign_masks = {
            str(k): _coerce_mask(v, self.shape, f"foreign[{k}]")
            for k, v in sorted(self.foreign_masks.items(), key=lambda kv: str(kv[0]))
        }
        self.support_masks = {
            str(k): _coerce_mask(v, self.shape, f"support[{k}]")
            for k, v in sorted(self.support_masks.items(), key=lambda kv: str(kv[0]))
        }
        if self.observed_ink_mask is not None:
            self.observed_ink_mask = _coerce_mask(
                self.observed_ink_mask, self.shape, "observed_ink_mask"
            )
        if self.image is not None:
            img = np.asarray(self.image)
            if img.shape != (h, w, 3):
                raise ValueError(f"image shape {img.shape} != {(h, w, 3)}")
            if img.dtype != np.uint8:
                img = np.clip(np.rint(img.astype(np.float64)), 0, 255).astype(np.uint8)
            self.image = img.copy()
            if self.observed_ink_mask is None:
                bg = np.asarray(self.background_rgb, dtype=np.int16)
                diff = np.abs(self.image.astype(np.int16) - bg)
                self.observed_ink_mask = np.any(diff > 8, axis=2)
        if self.reference_registry is None:
            registry: dict[str, str] = {}
            for oid in sorted(self.specs):
                spec = self.specs[oid]
                for ref in spec.references:
                    target = spec.effective_primitive_id
                    if ref in registry and registry[ref] != target:
                        raise ValueError(
                            f"reference {ref!r} maps to two primitives: "
                            f"{registry[ref]!r} vs {target!r}"
                        )
                    registry[ref] = target
            self.reference_registry = registry
        else:
            self.reference_registry = {str(k): str(v) for k, v in self.reference_registry.items()}
        self.mask_paths = {str(k): str(v) for k, v in self.mask_paths.items()}
        self.metadata = dict(self.metadata)
        self.background_rgb = tuple(int(v) for v in self.background_rgb)

    # -- views ------------------------------------------------------------
    @property
    def object_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.specs))

    def copy(self) -> "RevisionContext":
        return RevisionContext(
            case_id=self.case_id,
            shape=self.shape,
            masks={k: v.copy() for k, v in self.masks.items()},
            specs=dict(self.specs),
            foreign_masks={k: v.copy() for k, v in self.foreign_masks.items()},
            support_masks={k: v.copy() for k, v in self.support_masks.items()},
            observed_ink_mask=(
                None if self.observed_ink_mask is None else self.observed_ink_mask.copy()
            ),
            image=None if self.image is None else self.image.copy(),
            reference_registry=dict(self.reference_registry or {}),
            mask_paths=dict(self.mask_paths),
            metadata=dict(self.metadata),
            background_rgb=self.background_rgb,
        )

    def with_masks(self, new_masks: Mapping[str, np.ndarray]) -> "RevisionContext":
        """New context with replaced masks; other arrays are shared read-only."""
        return RevisionContext(
            case_id=self.case_id,
            shape=self.shape,
            masks={k: v for k, v in new_masks.items()},
            specs=self.specs,
            foreign_masks=self.foreign_masks,
            support_masks=self.support_masks,
            observed_ink_mask=self.observed_ink_mask,
            image=self.image,
            reference_registry=self.reference_registry,
            mask_paths=self.mask_paths,
            metadata=self.metadata,
            background_rgb=self.background_rgb,
        )

    def total_pixels(self) -> int:
        return int(sum(int(m.sum()) for m in self.masks.values()))

    def pixel_owner_counts(self) -> np.ndarray:
        counts = np.zeros(self.shape, dtype=np.int16)
        for oid in sorted(self.masks):
            counts += self.masks[oid].astype(np.int16)
        return counts

    def owner_map(self) -> np.ndarray:
        """Integer owner index per pixel (-1 unowned); duplicated pixels keep
        the last owner in sorted order but are detectable via counts."""
        owner = np.full(self.shape, -1, dtype=np.int32)
        for idx, oid in enumerate(self.object_ids):
            owner[self.masks[oid]] = idx
        return owner

    def owner_ids_map(self) -> np.ndarray:
        """Object-id strings for duplicated/unowned diagnostics (object dtype)."""
        out = np.full(self.shape, "", dtype=object)
        for oid in self.object_ids:
            out[self.masks[oid]] = oid
        return out

    def owner_conflict_pixels(self) -> list[tuple[int, int]]:
        counts = self.pixel_owner_counts()
        ys, xs = np.nonzero(counts > 1)
        return [(int(y), int(x)) for y, x in zip(ys, xs)]

    # -- validation --------------------------------------------------------
    def validate(self) -> list[dict]:
        """Return a list of invariant violations (empty == valid)."""
        violations: list[dict] = []
        counts = self.pixel_owner_counts()
        conflict = np.argwhere(counts > 1)
        if conflict.size:
            violations.append(
                {
                    "code": "VISIBLE_OWNER_DUPLICATE",
                    "n_pixels": int(conflict.shape[0]),
                    "pixels": [[int(y), int(x)] for y, x in conflict[:20]],
                }
            )
        prim_owners: dict[str, list[str]] = {}
        for oid in self.object_ids:
            prim = self.specs[oid].effective_primitive_id
            prim_owners.setdefault(prim, []).append(oid)
        for prim, owners in sorted(prim_owners.items()):
            if len(owners) > 1:
                violations.append(
                    {"code": "PRIMITIVE_OWNER_DUPLICATE", "primitive_id": prim, "owners": owners}
                )
        registry = self.reference_registry or {}
        for oid in self.object_ids:
            spec = self.specs[oid]
            prim = spec.effective_primitive_id
            for ref in spec.references:
                if ref not in registry:
                    violations.append(
                        {"code": "REFERENCE_NOT_REGISTERED", "object_id": oid, "reference": ref}
                    )
                elif registry[ref] != prim:
                    violations.append(
                        {
                            "code": "REFERENCE_TARGET_CONFLICT",
                            "object_id": oid,
                            "reference": ref,
                            "registered_primitive": registry[ref],
                            "object_primitive": prim,
                        }
                    )
            if spec.references and not self.masks[oid].any():
                violations.append(
                    {
                        "code": "EMPTY_OBJECT_WITH_REFERENCES",
                        "object_id": oid,
                        "references": list(spec.references),
                    }
                )
        violations.extend(occlusion_violations(self.specs))
        return violations

    # -- hashing / candidate records --------------------------------------
    def state_hash(self) -> str:
        objects = []
        for oid in self.object_ids:
            spec = self.specs[oid]
            m = self.masks[oid]
            objects.append(
                {
                    "object_id": oid,
                    "spec": spec.to_dict(),
                    "mask_sha256": mask_sha256(m),
                    "n_pixels": int(m.sum()),
                    "bbox": list(bbox_from_mask(m)) if m.any() else None,
                }
            )
        payload = {
            "case_id": self.case_id,
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "objects": objects,
            "foreign_masks": {k: mask_sha256(v) for k, v in sorted(self.foreign_masks.items())},
            "support_masks": {k: mask_sha256(v) for k, v in sorted(self.support_masks.items())},
            "observed_ink_sha256": (
                None if self.observed_ink_mask is None else mask_sha256(self.observed_ink_mask)
            ),
            "reference_registry": dict(sorted((self.reference_registry or {}).items())),
            "occlusion_edges": [[h, t] for h, t in relation_edges(self.specs)],
        }
        return sha256_json(payload)

    def candidate_state(self, object_id: str) -> CandidateState:
        if object_id not in self.specs:
            raise KeyError(object_id)
        spec = self.specs[object_id]
        m = self.masks[object_id]
        bbox = bbox_from_mask(m)
        return CandidateState(
            case_id=self.case_id,
            object_id=object_id,
            primitive_id=spec.effective_primitive_id,
            mask_path=self.mask_paths.get(object_id, f"memory://{self.case_id}/{object_id}.npy"),
            mask_sha256=mask_sha256(m),
            references=spec.references,
            constraints=spec.constraints,
            kind=spec.kind,
            color_rgb=spec.color_rgb,
            linestyle=spec.linestyle,
            panel=spec.panel,
            n_pixels=int(m.sum()),
            bbox=bbox,
            state_hash=self.state_hash(),
            z_order=spec.z_order,
            occluded_by=spec.occluded_by,
            occludes=spec.occludes,
        )

    def to_summary(self) -> dict:
        """Compact JSON summary of the state (no pixel arrays)."""
        objects = {}
        for oid in self.object_ids:
            spec = self.specs[oid]
            m = self.masks[oid]
            objects[oid] = {
                "primitive_id": spec.effective_primitive_id,
                "kind": spec.kind,
                "n_pixels": int(m.sum()),
                "bbox": list(bbox_from_mask(m)) if m.any() else None,
                "mask_sha256": mask_sha256(m),
                "references": list(spec.references),
                "z_order": int(spec.z_order),
                "occluded_by": list(spec.occluded_by),
                "occludes": list(spec.occludes),
            }
        counts = self.pixel_owner_counts()
        return {
            "case_id": self.case_id,
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "n_pixels_total": int(counts.sum()),
            "owner_unique": bool(int(counts.max()) <= 1) if counts.size else True,
            "objects": objects,
            "occlusion_edges": [[h, t] for h, t in relation_edges(self.specs)],
            "state_hash": self.state_hash(),
        }


# ---------------------------------------------------------------------------
# operation validation / application
# ---------------------------------------------------------------------------
def _pixels_mask(shape: tuple[int, int], op: PixelOperation) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    ys = [p[0] for p in op.pixel_indices]
    xs = [p[1] for p in op.pixel_indices]
    m[ys, xs] = True
    return m


def validate_operation(context: RevisionContext, op: PixelOperation) -> list[str]:
    """Structural validity of ``op`` against ``context`` (list of codes)."""
    codes: list[str] = []
    if op.target_object_id not in context.specs:
        codes.append("UNKNOWN_TARGET_OBJECT")
    if op.operation_type == "transfer":
        if op.source_object_id not in context.specs:
            codes.append("UNKNOWN_SOURCE_OBJECT")
        elif op.source_object_id == op.target_object_id:
            codes.append("SELF_TRANSFER")
    if codes:
        return codes
    h, w = context.shape
    out_of_bounds = [p for p in op.pixel_indices if not (0 <= p[0] < h and 0 <= p[1] < w)]
    if out_of_bounds:
        codes.append("PIXEL_OUT_OF_BOUNDS")
        return codes
    pm = _pixels_mask(context.shape, op)
    target_mask = context.masks[op.target_object_id]
    if op.operation_type == "add":
        if (pm & target_mask).any():
            codes.append("PIXELS_ALREADY_OWNED_BY_TARGET")
    elif op.operation_type == "remove":
        if (pm & ~target_mask).any():
            codes.append("PIXEL_NOT_IN_TARGET_MASK")
    elif op.operation_type == "transfer":
        source_mask = context.masks[op.source_object_id]
        if (pm & ~source_mask).any():
            codes.append("PIXEL_NOT_IN_SOURCE_MASK")
        if (pm & target_mask).any():
            codes.append("PIXEL_ALREADY_OWNED_BY_TARGET")
    return codes


@dataclass
class AppliedOperation:
    operation: PixelOperation
    before_context: RevisionContext
    after_context: RevisionContext
    changed_pixels: tuple[tuple[int, int], ...]
    owner_conflict_px: int
    state_violations: tuple[dict, ...]
    ledger: dict

    def to_dict(self) -> dict:
        return {
            "operation_id": self.operation.operation_id,
            "operation_type": self.operation.operation_type,
            "changed_pixels": [list(p) for p in self.changed_pixels],
            "owner_conflict_px": int(self.owner_conflict_px),
            "state_violations": list(self.state_violations),
            "ledger": self.ledger,
            "before_state_hash": self.before_context.state_hash(),
            "after_state_hash": self.after_context.state_hash(),
        }


def apply_operation(context: RevisionContext, op: PixelOperation) -> AppliedOperation:
    """Apply one structurally valid operation, returning the candidate state.

    The returned after-context may violate owner uniqueness (e.g. an ``add``
    whose pixels are owned by another object); callers must check
    ``state_violations``.  This is deliberate: the evidence for such a
    candidate must still be computable before it is rejected.
    """
    codes = validate_operation(context, op)
    if codes:
        raise OperationError(f"invalid operation {op.operation_id}: {codes}")
    h, w = context.shape
    pm = _pixels_mask(context.shape, op)
    new_masks = {k: v for k, v in context.masks.items()}
    target = context.masks[op.target_object_id]
    owner_conflict_px = 0
    if op.operation_type == "add":
        other = np.zeros(context.shape, dtype=bool)
        for oid in context.object_ids:
            if oid != op.target_object_id:
                other = other | context.masks[oid]
        owner_conflict_px = int((pm & other).sum())
        new_masks[op.target_object_id] = target | pm
    elif op.operation_type == "remove":
        new_masks[op.target_object_id] = target & ~pm
    elif op.operation_type == "transfer":
        source_mask = context.masks[op.source_object_id]
        new_masks[op.source_object_id] = source_mask & ~pm
        new_masks[op.target_object_id] = target | pm
    after = context.with_masks(new_masks)
    violations = tuple(after.validate())
    n_before = context.total_pixels()
    n_after = after.total_pixels()
    added = op.n_pixels if op.operation_type == "add" else 0
    removed = op.n_pixels if op.operation_type == "remove" else 0
    transferred = op.n_pixels if op.operation_type == "transfer" else 0
    ledger = {
        "operation_id": op.operation_id,
        "operation_type": op.operation_type,
        "changed_px": op.n_pixels,
        "added_px": added,
        "removed_px": removed,
        "transferred_px": transferred,
        "n_pixels_before": n_before,
        "n_pixels_after": n_after,
        "expected_after_px": n_before + added - removed,
        "conserved": bool(n_after == n_before + added - removed),
    }
    return AppliedOperation(
        operation=op,
        before_context=context,
        after_context=after,
        changed_pixels=op.pixel_indices,
        owner_conflict_px=owner_conflict_px,
        state_violations=violations,
        ledger=ledger,
    )


@dataclass
class BatchApplication:
    context: RevisionContext
    operations: tuple[PixelOperation, ...]
    ledger: dict
    ok: bool
    errors: tuple[str, ...] = ()
    per_operation: tuple[dict, ...] = ()

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "operation_ids": [op.operation_id for op in self.operations],
            "ledger": self.ledger,
            "per_operation": list(self.per_operation),
            "state_summary": self.context.to_summary(),
        }


def apply_operations_batch(
    context: RevisionContext, operations: Iterable[PixelOperation]
) -> BatchApplication:
    """Apply several accepted operations against the same base state.

    Operations must have pairwise-disjoint changed pixel sets (an operation
    that would re-touch a pixel already changed by another accepted operation
    in the same round is deferred by the engine, never silently merged).
    """
    ops = tuple(operations)
    errors: list[str] = []
    seen: set[tuple[int, int]] = set()
    for op in ops:
        overlap = seen.intersection(op.pixel_indices)
        if overlap:
            errors.append(f"OVERLAPPING_CHANGED_PIXELS:{op.operation_id}")
        seen.update(op.pixel_indices)
    if errors:
        return BatchApplication(
            context=context,
            operations=ops,
            ledger={"ok": False, "errors": list(errors)},
            ok=False,
            errors=tuple(errors),
        )
    current = context
    per_operation: list[dict] = []
    transfer_conserved = True
    for op in ops:
        try:
            applied = apply_operation(current, op)
        except OperationError as exc:
            errors.append(f"OPERATION_NOT_APPLICABLE_AFTER_PREVIOUS:{op.operation_id}:{exc}")
            break
        per_operation.append(applied.ledger | {"state_violations": list(applied.state_violations)})
        if op.operation_type == "transfer":
            b = applied.before_context
            a = applied.after_context
            sb = int(b.masks[op.source_object_id].sum())
            tb = int(b.masks[op.target_object_id].sum())
            sa = int(a.masks[op.source_object_id].sum())
            ta = int(a.masks[op.target_object_id].sum())
            transfer_conserved = transfer_conserved and (sb + tb == sa + ta)
        current = applied.after_context
    if errors:
        return BatchApplication(
            context=context,
            operations=ops,
            ledger={"ok": False, "errors": list(errors)},
            ok=False,
            errors=tuple(errors),
            per_operation=tuple(per_operation),
        )
    violations = current.validate()
    counts = current.pixel_owner_counts()
    owner_unique = bool(int(counts.max()) <= 1) if counts.size else True
    n_before = context.total_pixels()
    n_after = current.total_pixels()
    added = sum(op.n_pixels for op in ops if op.operation_type == "add")
    removed = sum(op.n_pixels for op in ops if op.operation_type == "remove")
    transferred = sum(op.n_pixels for op in ops if op.operation_type == "transfer")
    conserved = bool(n_after == n_before + added - removed)
    state_valid = len(violations) == 0
    ledger = {
        "n_ops": len(ops),
        "n_pixels_before": n_before,
        "n_pixels_after": n_after,
        "added_px": int(added),
        "removed_px": int(removed),
        "transferred_px": int(transferred),
        "expected_after_px": int(n_before + added - removed),
        "conserved": conserved,
        "owner_unique": owner_unique,
        "transfer_conserved": bool(transfer_conserved),
        "pixel_sets_disjoint": True,
        "state_valid": state_valid,
        "state_violations": violations,
    }
    ok = bool(conserved and owner_unique and transfer_conserved and state_valid and not errors)
    return BatchApplication(
        context=current,
        operations=ops,
        ledger=ledger,
        ok=ok,
        errors=tuple(errors),
        per_operation=tuple(per_operation),
    )
