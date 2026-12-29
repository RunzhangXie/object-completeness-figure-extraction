"""Schema for the standalone v22 E0 object-completeness revision layer.

All schema objects are dataclasses with JSON-friendly ``to_dict`` methods.
Pixel indices are always Python ``int`` pairs in ``(y, x)`` order, sorted in
strictly increasing lexicographic order.  Masks are boolean ``(H, W)`` numpy
arrays handled by :mod:`validation_v22.e0.state` and
:mod:`validation_v22.e0.masks`; this module has no heavy dependencies.

See ``README.md`` for the calling contract used by E2/E3.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

from .prompts import prompt_template_hash

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
OP_TYPES = ("add", "remove", "transfer")
GRANULARITIES = (
    "single_pixel",
    "connected_component",
    "edge_band",
    "gap_fragment",
    "arbitrary_pixel_set",
)
PROPOSAL_SOURCES = (
    "residual",
    "contamination",
    "branch",
    "abs",
    "manual_unit_test",
    "revision",
    "other",
)
DECISION_STATUSES = ("accept", "reject", "revise", "alternatives", "unresolved")
VLM_STATUSES = ("not_called", "ok", "unclear", "parse_error", "timeout", "error")

VLM_FIELDS = {
    "extent": ("improved", "unchanged", "worse", "unclear"),
    "identity": ("target", "foreign", "mixed", "unclear"),
    "topology": ("improved", "unchanged", "worse", "unclear"),
    "morphology": ("improved", "unchanged", "worse", "unclear"),
    "contamination": ("decreased", "unchanged", "increased", "unclear"),
    "collateral": ("none", "acceptable", "unacceptable", "unclear"),
    "preferred_candidate": ("before", "after", "tie", "unclear"),
}


# ---------------------------------------------------------------------------
# canonical JSON / hashing helpers
# ---------------------------------------------------------------------------
def jsonable(obj: Any) -> Any:
    """Recursively convert tuples / numpy scalars to plain JSON values."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # numpy scalars (np.int64 / np.float64 / np.bool_)
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return jsonable(item())
        except Exception:  # pragma: no cover - defensive
            pass
    raise TypeError(f"not JSON-serializable: {type(obj)!r}")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text (sorted keys, no whitespace, UTF-8)."""
    return json.dumps(
        jsonable(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# ---------------------------------------------------------------------------
# object constraints / spec / candidate state
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ObjectConstraints:
    """Declared (config/LLM-supplied) structural constraints for one object.

    ``None`` means "not declared": the corresponding check is not enforced and
    is reported as ``not_declared`` in the evidence.  ``min_extent_px`` is
    always enforced (default 1: the object may not vanish).
    """

    required_components: int | None = None
    required_closed_loops: int | None = None
    required_endpoints: int | None = None
    max_branch_points: int | None = None
    min_extent_px: int = 1
    min_line_width_px: float | None = None
    max_line_width_px: float | None = None
    forbidden_foreign_classes: tuple[str, ...] = (
        "legend",
        "text",
        "axis",
        "marker",
        "other_object",
    )
    max_contamination_px: int = 0
    max_collateral_px: int | None = None
    protected_pixels: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        object.__setattr__(
            self,
            "forbidden_foreign_classes",
            tuple(str(c) for c in self.forbidden_foreign_classes),
        )
        protected = []
        for p in self.protected_pixels:
            if len(p) != 2 or not all(_is_int(v) for v in p):
                raise ValueError(f"protected_pixels must be (y, x) int pairs: {p!r}")
            protected.append((int(p[0]), int(p[1])))
        object.__setattr__(self, "protected_pixels", tuple(protected))
        if self.min_extent_px < 0:
            raise ValueError("min_extent_px must be >= 0")
        for name in ("required_components", "required_closed_loops", "required_endpoints", "max_branch_points"):
            value = getattr(self, name)
            if value is not None and (not _is_int(value) or value < 0):
                raise ValueError(f"{name} must be None or a non-negative int")

    def to_dict(self) -> dict:
        return {
            "required_components": self.required_components,
            "required_closed_loops": self.required_closed_loops,
            "required_endpoints": self.required_endpoints,
            "max_branch_points": self.max_branch_points,
            "min_extent_px": self.min_extent_px,
            "min_line_width_px": self.min_line_width_px,
            "max_line_width_px": self.max_line_width_px,
            "forbidden_foreign_classes": list(self.forbidden_foreign_classes),
            "max_contamination_px": self.max_contamination_px,
            "max_collateral_px": self.max_collateral_px,
            "protected_pixels": [list(p) for p in self.protected_pixels],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ObjectConstraints":
        d = dict(data)
        d["forbidden_foreign_classes"] = tuple(d.get("forbidden_foreign_classes", ()))
        d["protected_pixels"] = tuple(tuple(p) for p in d.get("protected_pixels", ()))
        return cls(**d)


@dataclass(frozen=True)
class ObjectSpec:
    """Static identity / constraints metadata of one visible primitive owner.

    ``z_order`` (E0 v1.1) is the explicit occlusion layer: larger = closer to
    the viewer / occluder.  The default 0 for every object declares no
    hierarchy and leaves E0 v1.0 behaviour unchanged.  ``occluded_by`` /
    ``occludes`` are optional explicit occlusion relations for cases that
    cannot be derived from ``z_order`` (e.g. equal z); they must not contradict
    ``z_order`` (validated by :func:`validation_v22.e0.occlusion.occlusion_violations`).
    """

    object_id: str
    kind: str = "data_curve"
    primitive_id: str | None = None
    references: tuple[str, ...] = ()
    color_rgb: tuple[int, int, int] | None = None
    linestyle: str = "solid"
    panel: str = "main"
    constraints: ObjectConstraints = field(default_factory=ObjectConstraints)
    z_order: int = 0
    occluded_by: tuple[str, ...] = ()
    occludes: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.object_id:
            raise ValueError("object_id must be non-empty")
        object.__setattr__(self, "references", tuple(str(r) for r in self.references))
        if self.primitive_id is not None and not self.primitive_id:
            raise ValueError("primitive_id must be non-empty when given")
        if self.color_rgb is not None:
            c = tuple(self.color_rgb)
            if len(c) != 3 or not all(_is_int(v) and 0 <= v <= 255 for v in c):
                raise ValueError(f"color_rgb must be 3 ints in 0..255: {self.color_rgb!r}")
            object.__setattr__(self, "color_rgb", (int(c[0]), int(c[1]), int(c[2])))
        if len(set(self.references)) != len(self.references):
            raise ValueError(f"duplicate references in object {self.object_id}: {self.references}")
        if not _is_int(self.z_order):
            raise ValueError(f"z_order must be an int (not bool): {self.z_order!r}")
        object.__setattr__(self, "z_order", int(self.z_order))
        for name in ("occluded_by", "occludes"):
            refs = tuple(str(r) for r in getattr(self, name))
            if not all(refs):
                raise ValueError(f"{name} entries must be non-empty object ids: {refs!r}")
            if len(set(refs)) != len(refs):
                raise ValueError(f"duplicate {name} entries in object {self.object_id}: {refs}")
            if self.object_id in refs:
                raise ValueError(f"object {self.object_id} cannot be in its own {name}")
            object.__setattr__(self, name, refs)

    @property
    def effective_primitive_id(self) -> str:
        return self.primitive_id or self.object_id

    def to_dict(self) -> dict:
        return {
            "object_id": self.object_id,
            "kind": self.kind,
            "primitive_id": self.effective_primitive_id,
            "references": list(self.references),
            "color_rgb": list(self.color_rgb) if self.color_rgb is not None else None,
            "linestyle": self.linestyle,
            "panel": self.panel,
            "constraints": self.constraints.to_dict(),
            "z_order": int(self.z_order),
            "occluded_by": list(self.occluded_by),
            "occludes": list(self.occludes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ObjectSpec":
        d = dict(data)
        d["references"] = tuple(d.get("references", ()))
        c = d.get("constraints")
        d["constraints"] = ObjectConstraints.from_dict(c) if isinstance(c, Mapping) else ObjectConstraints()
        if d.get("color_rgb") is not None:
            d["color_rgb"] = tuple(d["color_rgb"])
        d["occluded_by"] = tuple(d.get("occluded_by", ()))
        d["occludes"] = tuple(d.get("occludes", ()))
        return cls(**d)


@dataclass(frozen=True)
class CandidateState:
    """Serializable state record of one candidate object (protocol 5.3).

    The actual mask array is stored in :class:`RevisionContext.masks`; this
    record is what gets written to logs and hashed.  ``mask_path`` is a
    virtual/relative locator supplied by the caller (or ``memory://...``).
    """

    case_id: str
    object_id: str
    primitive_id: str
    mask_path: str
    mask_sha256: str
    references: tuple[str, ...] = ()
    constraints: ObjectConstraints = field(default_factory=ObjectConstraints)
    kind: str = "data_curve"
    color_rgb: tuple[int, int, int] | None = None
    linestyle: str = "solid"
    panel: str = "main"
    n_pixels: int = 0
    bbox: tuple[int, int, int, int] | None = None
    state_hash: str = ""
    z_order: int = 0
    occluded_by: tuple[str, ...] = ()
    occludes: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "references", tuple(str(r) for r in self.references))
        if self.color_rgb is not None:
            object.__setattr__(self, "color_rgb", tuple(self.color_rgb))
        if self.bbox is not None:
            object.__setattr__(self, "bbox", tuple(int(v) for v in self.bbox))
        object.__setattr__(self, "occluded_by", tuple(str(r) for r in self.occluded_by))
        object.__setattr__(self, "occludes", tuple(str(r) for r in self.occludes))

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "object_id": self.object_id,
            "primitive_id": self.primitive_id,
            "mask_path": self.mask_path,
            "mask_sha256": self.mask_sha256,
            "references": list(self.references),
            "constraints": self.constraints.to_dict(),
            "kind": self.kind,
            "color_rgb": list(self.color_rgb) if self.color_rgb is not None else None,
            "linestyle": self.linestyle,
            "panel": self.panel,
            "n_pixels": self.n_pixels,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "state_hash": self.state_hash,
            "z_order": int(self.z_order),
            "occluded_by": list(self.occluded_by),
            "occludes": list(self.occludes),
        }


# ---------------------------------------------------------------------------
# pixel operation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PixelOperation:
    """A candidate counterfactual pixel edit.

    ``add``: target mask becomes M | P (P must be currently unowned and not
    already in the target).  ``remove``: M & ~P (P must be inside M).
    ``transfer``: source loses P and target gains P (P inside source, disjoint
    from target).  Validation against a concrete context happens in
    :func:`validation_v22.e0.state.validate_operation`.
    """

    operation_id: str
    operation_type: str
    target_object_id: str
    pixel_indices: tuple[tuple[int, int], ...]
    bounding_box: tuple[int, int, int, int] | None = None
    source_object_id: str | None = None
    granularity: str = "arbitrary_pixel_set"
    proposal_source: str = "manual_unit_test"
    proposal_evidence: tuple[str, ...] = ()
    priority: int = 0
    revision_of: str | None = None

    def __post_init__(self):
        if not self.operation_id:
            raise ValueError("operation_id must be non-empty")
        if self.operation_type not in OP_TYPES:
            raise ValueError(f"operation_type must be one of {OP_TYPES}, got {self.operation_type!r}")
        if not self.target_object_id:
            raise ValueError("target_object_id must be non-empty")
        if self.operation_type == "transfer":
            if not self.source_object_id:
                raise ValueError("transfer requires source_object_id")
            if self.source_object_id == self.target_object_id:
                raise ValueError("transfer source and target must differ")
        else:
            if self.source_object_id is not None:
                raise ValueError(f"{self.operation_type} must not have source_object_id")
        if self.granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}")
        if self.proposal_source not in PROPOSAL_SOURCES:
            raise ValueError(f"proposal_source must be one of {PROPOSAL_SOURCES}")
        if not _is_int(self.priority):
            raise ValueError("priority must be int")
        if not self.pixel_indices:
            raise ValueError("pixel_indices must be non-empty")

        normalized = []
        prev = None
        for p in self.pixel_indices:
            if not isinstance(p, (tuple, list)) or len(p) != 2:
                raise ValueError(f"pixel index must be a (y, x) pair: {p!r}")
            y, x = p
            if not (_is_int(y) and _is_int(x)):
                raise ValueError(f"pixel indices must be fixed-width ints (not bool): {p!r}")
            y, x = int(y), int(x)
            if y < 0 or x < 0:
                raise ValueError(f"pixel indices must be non-negative: {(y, x)}")
            if prev is not None and (y, x) <= prev:
                raise ValueError(
                    "pixel_indices must be strictly increasing in (y, x) order; "
                    "use PixelOperation.from_pixels() to sort"
                )
            prev = (y, x)
            normalized.append((y, x))
        object.__setattr__(self, "pixel_indices", tuple(normalized))
        object.__setattr__(self, "proposal_evidence", tuple(str(e) for e in self.proposal_evidence))

        ys = [p[0] for p in normalized]
        xs = [p[1] for p in normalized]
        computed_bbox = (min(ys), min(xs), max(ys), max(xs))
        if self.bounding_box is None:
            object.__setattr__(self, "bounding_box", computed_bbox)
        else:
            if not all(_is_int(v) for v in self.bounding_box) or len(self.bounding_box) != 4:
                raise ValueError("bounding_box must be (y0, x0, y1, x1) ints")
            given = tuple(int(v) for v in self.bounding_box)
            if given != computed_bbox:
                raise ValueError(
                    f"bounding_box {given} does not match pixel_indices {computed_bbox}"
                )
            object.__setattr__(self, "bounding_box", given)
        if self.revision_of is not None and not str(self.revision_of):
            raise ValueError("revision_of must be non-empty when given")

    # -- constructors ------------------------------------------------------
    @classmethod
    def from_pixels(
        cls,
        operation_id: str,
        operation_type: str,
        target_object_id: str,
        pixels: Iterable[Sequence[int]],
        *,
        source_object_id: str | None = None,
        granularity: str = "arbitrary_pixel_set",
        proposal_source: str = "manual_unit_test",
        proposal_evidence: Iterable[str] = (),
        priority: int = 0,
        revision_of: str | None = None,
    ) -> "PixelOperation":
        """Build an operation from an arbitrary iterable of (y, x) indices.

        Pixels are sorted in lexicographic (y, x) order; duplicate pixels
        raise ``ValueError`` (no silent de-duplication).
        """
        pts = []
        for p in pixels:
            if not isinstance(p, (tuple, list)) or len(p) != 2:
                raise ValueError(f"pixel index must be a (y, x) pair: {p!r}")
            y, x = p
            if not (_is_int(y) and _is_int(x)):
                raise ValueError(f"pixel indices must be ints (not bool): {p!r}")
            pts.append((int(y), int(x)))
        if not pts:
            raise ValueError("pixels must be non-empty")
        if len(set(pts)) != len(pts):
            raise ValueError("duplicate pixel indices")
        pts.sort()
        return cls(
            operation_id=operation_id,
            operation_type=operation_type,
            target_object_id=target_object_id,
            pixel_indices=tuple(pts),
            source_object_id=source_object_id,
            granularity=granularity,
            proposal_source=proposal_source,
            proposal_evidence=tuple(proposal_evidence),
            priority=priority,
            revision_of=revision_of,
        )

    @classmethod
    def from_mask(
        cls,
        mask,
        operation_id: str,
        operation_type: str,
        target_object_id: str,
        **kwargs,
    ) -> "PixelOperation":
        import numpy as np

        arr = np.asarray(mask)
        if arr.ndim != 2:
            raise ValueError("mask must be 2-D")
        pixels = [(int(y), int(x)) for y, x in np.argwhere(arr.astype(bool))]
        return cls.from_pixels(
            operation_id, operation_type, target_object_id, pixels, **kwargs
        )

    # -- hashing / serialization ------------------------------------------
    @property
    def n_pixels(self) -> int:
        return len(self.pixel_indices)

    @property
    def pixel_set(self) -> frozenset:
        return frozenset(self.pixel_indices)

    def semantic_key(self) -> tuple:
        """Identity of the edit independent of operation_id / provenance."""
        return (
            self.operation_type,
            self.target_object_id,
            self.source_object_id,
            self.pixel_indices,
        )

    def to_dict(self) -> dict:
        return {
            "operation_id": self.operation_id,
            "operation_type": self.operation_type,
            "target_object_id": self.target_object_id,
            "source_object_id": self.source_object_id,
            "pixel_indices": [list(p) for p in self.pixel_indices],
            "bounding_box": list(self.bounding_box) if self.bounding_box is not None else None,
            "granularity": self.granularity,
            "proposal_source": self.proposal_source,
            "proposal_evidence": list(self.proposal_evidence),
            "priority": int(self.priority),
            "revision_of": self.revision_of,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PixelOperation":
        d = dict(data)
        d["pixel_indices"] = tuple(tuple(p) for p in d["pixel_indices"])
        d["proposal_evidence"] = tuple(d.get("proposal_evidence", ()))
        if "bounding_box" in d and d["bounding_box"] is not None:
            d["bounding_box"] = tuple(d["bounding_box"])
        return cls(**d)

    def operation_hash(self) -> str:
        return sha256_json(self.to_dict())


# ---------------------------------------------------------------------------
# VLM evidence
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VLMEvidence:
    """Result of a (possibly absent / failed) VLM audit call.

    ``judgment`` is only populated for ``status in ("ok", "unclear")``.
    Parse errors, timeouts and client errors never fabricate a judgment; the
    raw text / error text is retained instead.
    """

    status: str = "not_called"
    judgment: dict | None = None
    raw_text: str | None = None
    parse_error: str | None = None
    errors: tuple[str, ...] = ()
    response_id: str | None = None
    prompt_hash: str = ""
    model: str | None = None
    request_id: str | None = None
    attempts: int = 0

    def __post_init__(self):
        if self.status not in VLM_STATUSES:
            raise ValueError(f"unknown VLM status {self.status!r}")
        object.__setattr__(self, "errors", tuple(str(e) for e in self.errors))
        if self.status in ("not_called", "parse_error", "timeout", "error") and self.judgment is not None:
            raise ValueError(f"VLMEvidence status {self.status!r} must not carry a judgment")

    @property
    def is_usable(self) -> bool:
        return self.status == "ok" and isinstance(self.judgment, dict)

    @property
    def is_unclear(self) -> bool:
        return self.status == "unclear"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "judgment": jsonable(self.judgment) if self.judgment is not None else None,
            "raw_text": self.raw_text,
            "parse_error": self.parse_error,
            "errors": list(self.errors),
            "response_id": self.response_id,
            "prompt_hash": self.prompt_hash,
            "model": self.model,
            "request_id": self.request_id,
            "attempts": int(self.attempts),
        }


# ---------------------------------------------------------------------------
# structured evidence
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StructuredEvidence:
    """Six structured evidence sections + occlusion section + raw measurements.

    Section ``status`` vocabulary used by the CV layer:
      * extent / topology / morphology: improved | worsened | unchanged | mixed
      * contamination: decreased | increased | unchanged
      * identity: consistent | conflict | unverified
      * collateral: none | acceptable | unacceptable
    Every section also carries a ``flags`` dict of booleans and its own
    before/after/delta values.  ``cv_measurements`` retains the raw,
    position-resolved measurements for traceability.
    """

    extent: dict = field(default_factory=dict)
    identity: dict = field(default_factory=dict)
    topology: dict = field(default_factory=dict)
    morphology: dict = field(default_factory=dict)
    contamination: dict = field(default_factory=dict)
    collateral: dict = field(default_factory=dict)
    occlusion: dict = field(default_factory=dict)
    cv_measurements: dict = field(default_factory=dict)
    vlm_judgment: dict = field(default_factory=dict)
    unresolved_reasons: tuple[str, ...] = ()
    tie_signature: str = ""
    geometry_sha256: str = ""

    def __post_init__(self):
        object.__setattr__(self, "unresolved_reasons", tuple(str(r) for r in self.unresolved_reasons))

    def to_dict(self) -> dict:
        return {
            "extent": jsonable(self.extent),
            "identity": jsonable(self.identity),
            "topology": jsonable(self.topology),
            "morphology": jsonable(self.morphology),
            "contamination": jsonable(self.contamination),
            "collateral": jsonable(self.collateral),
            "occlusion": jsonable(self.occlusion),
            "cv_measurements": jsonable(self.cv_measurements),
            "vlm_judgment": jsonable(self.vlm_judgment),
            "unresolved_reasons": list(self.unresolved_reasons),
            "tie_signature": self.tie_signature,
            "geometry_sha256": self.geometry_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StructuredEvidence":
        d = dict(data)
        d["unresolved_reasons"] = tuple(d.get("unresolved_reasons", ()))
        return cls(**d)

    def section_statuses(self) -> dict:
        return {
            "extent": self.extent.get("status"),
            "identity": self.identity.get("status"),
            "topology": self.topology.get("status"),
            "morphology": self.morphology.get("status"),
            "contamination": self.contamination.get("status"),
            "collateral": self.collateral.get("status"),
            "occlusion": self.occlusion.get("status"),
            "vlm": self.vlm_judgment.get("status", "not_called"),
        }

    def vlm_status(self) -> str:
        return str(self.vlm_judgment.get("status", "not_called"))


# ---------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Decision:
    """A traceable decision for one candidate operation (protocol 5.3)."""

    decision_id: str
    case_id: str
    operation_id: str
    operation_type: str
    status: str
    reason_codes: tuple[str, ...]
    before_state_hash: str
    after_state_hash: str
    operation_hash: str
    config_hash: str
    prompt_hash: str
    model_response_id: str | None
    evidence: StructuredEvidence
    iteration: int = 0
    before_mask_hash: str = ""
    after_mask_hash: str = ""
    target_object_id: str = ""
    source_object_id: str | None = None
    proposal_source: str = ""
    improvements: tuple[str, ...] = ()
    regressions: tuple[str, ...] = ()
    alternative_operation_ids: tuple[str, ...] = ()
    revised_operation: dict | None = None
    selected: bool = False
    vlm_called: bool = False
    operation: dict | None = None
    decision_hash: str = ""

    def __post_init__(self):
        if self.status not in DECISION_STATUSES:
            raise ValueError(f"unknown decision status {self.status!r}")
        object.__setattr__(self, "reason_codes", tuple(str(c) for c in self.reason_codes))
        object.__setattr__(self, "improvements", tuple(str(c) for c in self.improvements))
        object.__setattr__(self, "regressions", tuple(str(c) for c in self.regressions))
        object.__setattr__(
            self, "alternative_operation_ids", tuple(str(c) for c in self.alternative_operation_ids)
        )

    def to_dict(self, include_evidence: bool = True) -> dict:
        d = {
            "decision_id": self.decision_id,
            "case_id": self.case_id,
            "operation_id": self.operation_id,
            "operation_type": self.operation_type,
            "target_object_id": self.target_object_id,
            "source_object_id": self.source_object_id,
            "proposal_source": self.proposal_source,
            "status": self.status,
            "reason_codes": list(self.reason_codes),
            "improvements": list(self.improvements),
            "regressions": list(self.regressions),
            "before_state_hash": self.before_state_hash,
            "after_state_hash": self.after_state_hash,
            "before_mask_hash": self.before_mask_hash,
            "after_mask_hash": self.after_mask_hash,
            "operation_hash": self.operation_hash,
            "config_hash": self.config_hash,
            "prompt_hash": self.prompt_hash,
            "model_response_id": self.model_response_id,
            "iteration": int(self.iteration),
            "selected": bool(self.selected),
            "vlm_called": bool(self.vlm_called),
            "alternative_operation_ids": list(self.alternative_operation_ids),
            "revised_operation": jsonable(self.revised_operation) if self.revised_operation is not None else None,
            "operation": jsonable(self.operation) if self.operation is not None else None,
            "unresolved_reasons": list(self.evidence.unresolved_reasons),
            "evidence": self.evidence.to_dict() if include_evidence else None,
            "decision_hash": self.decision_hash,
        }
        return d

    def payload(self) -> dict:
        d = self.to_dict(include_evidence=True)
        d.pop("decision_hash", None)
        return d

    def finalize(self) -> "Decision":
        """Return a copy with deterministic ``decision_hash`` computed."""
        return replace(self, decision_hash=sha256_json(self.payload()))

    def with_updates(self, **kwargs) -> "Decision":
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RevisionConfig:
    """Locked parameters of the E0 policy (hashed into every decision)."""

    max_iterations: int = 8
    max_ops_per_iteration: int = 1
    vlm_mode: str = "off"  # off | always | ambiguous
    vlm_max_retries: int = 0
    vlm_min_confidence: float = 0.0
    channel_order: str = "rgb"  # rgb | bgr
    color_semantics: str = "ignore"  # ignore | use
    color_tolerance: float = 40.0
    min_coverage_gain: float = 1e-9
    min_candidate_attachment_ratio: float = 0.5
    min_observed_ink_fraction: float = 0.5
    gap_max_px: float = 6.0
    min_gap_px: int = 1
    allow_revision_suggestions: bool = True
    allow_ties: bool = True
    tie_round_decimals: int = 6
    prompt_hash: str = field(default_factory=prompt_template_hash)

    def __post_init__(self):
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if self.max_ops_per_iteration < 1:
            raise ValueError("max_ops_per_iteration must be >= 1")
        if self.vlm_mode not in ("off", "always", "ambiguous"):
            raise ValueError("vlm_mode must be off | always | ambiguous")
        if self.channel_order not in ("rgb", "bgr"):
            raise ValueError("channel_order must be rgb | bgr")
        if self.color_semantics not in ("ignore", "use"):
            raise ValueError("color_semantics must be ignore | use")
        if self.vlm_max_retries < 0:
            raise ValueError("vlm_max_retries must be >= 0")
        if self.min_gap_px < 1:
            raise ValueError("min_gap_px must be >= 1")

    def to_dict(self) -> dict:
        return {
            "max_iterations": self.max_iterations,
            "max_ops_per_iteration": self.max_ops_per_iteration,
            "vlm_mode": self.vlm_mode,
            "vlm_max_retries": self.vlm_max_retries,
            "vlm_min_confidence": self.vlm_min_confidence,
            "channel_order": self.channel_order,
            "color_semantics": self.color_semantics,
            "color_tolerance": self.color_tolerance,
            "min_coverage_gain": self.min_coverage_gain,
            "min_candidate_attachment_ratio": self.min_candidate_attachment_ratio,
            "min_observed_ink_fraction": self.min_observed_ink_fraction,
            "gap_max_px": self.gap_max_px,
            "min_gap_px": self.min_gap_px,
            "allow_revision_suggestions": self.allow_revision_suggestions,
            "allow_ties": self.allow_ties,
            "tie_round_decimals": self.tie_round_decimals,
            "prompt_hash": self.prompt_hash,
        }

    def config_hash(self) -> str:
        return sha256_json(self.to_dict())
