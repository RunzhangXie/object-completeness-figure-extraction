"""Occlusion / z-order priority for the revision revision layer (revision v1.1).

Semantics
---------
* ``ObjectSpec.z_order``: integer, **larger = closer to the viewer / occluder**.
  All-zero (the default) declares no hierarchy and leaves the revision v1.0 rules
  untouched.
* Optional explicit relations: ``A.occludes = (B,)`` is equivalent to
  ``B.occluded_by = (A,)``.  They exist for cases that cannot be derived from
  ``z_order`` (e.g. two objects with the same z).  An explicit relation must not
  contradict ``z_order`` (``H occludes T`` requires ``z_H >= z_T``); otherwise
  ``RevisionContext.validate()`` reports ``OCCLUSION_Z_ORDER_CONFLICT``.
* ``occluder_footprint(H) = masks[H] | support_masks[H]`` -- the current owner
  ink and, when present, the target-ink support of the higher object.
* Target-side acquisition (``add``; also the target side of ``transfer``) may
  only use pixels outside the footprint of every object that occludes the
  target.  For transfer the source itself is excluded from this test because
  source priority is handled separately (see below).
* Transfer source priority: an occluder may not donate its visible pixels to an
  object it occludes (source occluder -> target occluded is rejected with
  ``OCCLUDER_PRIORITY_VIOLATION``).  Transfer from an occluded object to its
  occluder (``occluded -> occluder``) is *allowed by the occlusion layer* and
  still has to pass the ordinary target-gain / collateral / conservation rules.
* ``remove`` is unchanged.  If removing pixels from an occluder would expose
  support of a lower object, the evidence records ``exposes_lower_object``
  (``EXPOSES_LOWER_OBJECT`` reason code); it is neutral information and never
  by itself accepts the removal.
* Same-pixel competition between accepted candidates of different z: the
  higher-z candidate wins (engine ``_arbitrate_occlusion``); the lower-z
  candidate is rejected with ``OCCLUSION_PRIORITY_LOST``.

This module only depends on numpy and the ``ObjectSpec`` schema.  It never
mutates a context.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .schema import ObjectSpec


# ---------------------------------------------------------------------------
# relation graph
# ---------------------------------------------------------------------------
def relation_edges(specs: Mapping[str, ObjectSpec]) -> list[tuple[str, str]]:
    """Return sorted ``(occluder, occluded)`` pairs.

    Edges come from ``z_order`` (higher occludes lower) and from the explicit
    ``occluded_by`` / ``occludes`` fields.  Unknown references are ignored here
    and reported by :func:`occlusion_violations`.
    """
    edges: set[tuple[str, str]] = set()
    ids = sorted(specs)
    for h in ids:
        for t in ids:
            if h != t and specs[h].z_order > specs[t].z_order:
                edges.add((h, t))
    for t in ids:
        for h in specs[t].occluded_by:
            if h in specs and h != t:
                edges.add((h, t))
    for h in ids:
        for t in specs[h].occludes:
            if t in specs and t != h:
                edges.add((h, t))
    return sorted(edges)


def edge_provenance(specs: Mapping[str, ObjectSpec]) -> dict[tuple[str, str], tuple[str, ...]]:
    """Map each ``(occluder, occluded)`` edge to the fields that imply it."""
    prov: dict[tuple[str, str], list[str]] = {}
    ids = sorted(specs)
    for h in ids:
        for t in ids:
            if h != t and specs[h].z_order > specs[t].z_order:
                prov.setdefault((h, t), []).append("z_order")
    for t in ids:
        for h in specs[t].occluded_by:
            if h in specs and h != t:
                prov.setdefault((h, t), []).append("occluded_by")
    for h in ids:
        for t in specs[h].occludes:
            if t in specs and t != h:
                prov.setdefault((h, t), []).append("occludes")
    return {key: tuple(sorted(set(vals))) for key, vals in sorted(prov.items())}


def hierarchy_declared(specs: Mapping[str, ObjectSpec]) -> bool:
    """True if any z_order is non-zero or any explicit relation is present."""
    return any(
        int(sp.z_order) != 0 or bool(sp.occluded_by) or bool(sp.occludes)
        for sp in specs.values()
    )


def is_occluder(specs: Mapping[str, ObjectSpec], occluder: str, occluded: str) -> bool:
    """True iff ``occluder`` occludes ``occluded`` (z_order or explicit edge)."""
    if occluder == occluded or occluder not in specs or occluded not in specs:
        return False
    if int(specs[occluder].z_order) > int(specs[occluded].z_order):
        return True
    return occluder in specs[occluded].occluded_by or occluded in specs[occluder].occludes


def occluders_of(specs: Mapping[str, ObjectSpec], object_id: str) -> tuple[str, ...]:
    """Sorted objects that occlude ``object_id``."""
    return tuple(sorted(h for (h, t) in relation_edges(specs) if t == object_id))


def occluded_objects(specs: Mapping[str, ObjectSpec], object_id: str) -> tuple[str, ...]:
    """Sorted objects occluded by ``object_id`` (its lower layers)."""
    return tuple(sorted(t for (h, t) in relation_edges(specs) if h == object_id))


def occlusion_violations(specs: Mapping[str, ObjectSpec]) -> list[dict]:
    """Relation references that are unknown, contradict z_order or form a cycle."""
    out: list[dict] = []
    for oid in sorted(specs):
        sp = specs[oid]
        for field in ("occluded_by", "occludes"):
            for ref in getattr(sp, field):
                if ref == oid:
                    out.append(
                        {"code": "OCCLUSION_SELF_RELATION", "object_id": oid, "field": field, "ref": ref}
                    )
                elif ref not in specs:
                    out.append(
                        {
                            "code": "OCCLUSION_RELATION_UNKNOWN_OBJECT",
                            "object_id": oid,
                            "field": field,
                            "ref": ref,
                        }
                    )
        for h in sp.occluded_by:
            if h in specs and int(specs[h].z_order) < int(sp.z_order):
                out.append(
                    {
                        "code": "OCCLUSION_Z_ORDER_CONFLICT",
                        "occluder": h,
                        "occluded": oid,
                        "occluder_z": int(specs[h].z_order),
                        "occluded_z": int(sp.z_order),
                        "field": "occluded_by",
                    }
                )
        for t in sp.occludes:
            if t in specs and int(sp.z_order) < int(specs[t].z_order):
                out.append(
                    {
                        "code": "OCCLUSION_Z_ORDER_CONFLICT",
                        "occluder": oid,
                        "occluded": t,
                        "occluder_z": int(sp.z_order),
                        "occluded_z": int(specs[t].z_order),
                        "field": "occludes",
                    }
                )
    # A cycle can only come from explicit equal-z relations (strict z edges are
    # acyclic).  It makes "who occludes whom" ambiguous, so reject the config.
    for cyc in relation_cycles(specs):
        out.append({"code": "OCCLUSION_RELATION_CYCLE", "cycle": tuple(cyc)})
    # deterministic de-duplication (the same conflicting edge can be declared twice)
    seen: set[tuple] = set()
    deduped: list[dict] = []
    for v in out:
        key = tuple(sorted(v.items()))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(v)
    return deduped


def relation_cycles(specs: Mapping[str, ObjectSpec]) -> list[tuple[str, ...]]:
    """Directed cycles of the occlusion graph (normalised, sorted).

    Strict ``z_order`` edges cannot cycle; only explicit equal-z relations can.
    """
    adj: dict[str, list[str]] = {oid: [] for oid in sorted(specs)}
    for h, t in relation_edges(specs):
        adj[h].append(t)
    found: set[tuple[str, ...]] = set()

    def walk(node: str, path: list[str], on_path: set[str]) -> None:
        for nxt in adj.get(node, []):
            if nxt in on_path:
                idx = path.index(nxt)
                cyc = tuple(path[idx:])
                k = min(range(len(cyc)), key=lambda i: cyc[i])
                found.add(cyc[k:] + cyc[:k])
            elif nxt not in path:
                path.append(nxt)
                on_path.add(nxt)
                walk(nxt, path, on_path)
                on_path.discard(nxt)
                path.pop()

    for start in sorted(specs):
        walk(start, [start], {start})
    return sorted(found)


# ---------------------------------------------------------------------------
# footprints
# ---------------------------------------------------------------------------
def object_footprint(context, object_id: str) -> np.ndarray:
    """Current owner mask of an object union its support mask (if declared)."""
    m = context.masks[object_id]
    sup = context.support_masks.get(object_id)
    if sup is None:
        return m
    return m | sup


def occluder_footprint(context, object_id: str, *, exclude=()) -> np.ndarray:
    """Union of footprints of every object that occludes ``object_id``."""
    shape = context.shape
    out = np.zeros(shape, dtype=bool)
    for h in occluders_of(context.specs, object_id):
        if h == object_id or h in exclude:
            continue
        out |= object_footprint(context, h)
    return out


def lower_footprint(context, object_id: str) -> np.ndarray:
    """Union of footprints of every object occluded by ``object_id``."""
    out = np.zeros(context.shape, dtype=bool)
    for low in occluded_objects(context.specs, object_id):
        if low == object_id:
            continue
        out |= object_footprint(context, low)
    return out


# ---------------------------------------------------------------------------
# per-operation occlusion evidence
# ---------------------------------------------------------------------------
_GAP_KEYS = (
    "occluded_gap_px",
    "visible_gap_px",
    "occluded_gap_count",
    "visible_gap_count",
    "occluded_gap_lengths",
    "visible_gap_lengths",
    "visible_support_px",
    "occluded_support_px",
    "covered_visible_support_px",
    "coverage_of_support",
    "coverage_of_visible_support",
    "unexplained_residual_px",
    "gap_count",
    "gap_lengths",
    "gap_total_length",
)


def _gap_view(measured: Mapping[str, Any] | None) -> dict | None:
    if not measured:
        return None
    return {k: measured.get(k) for k in _GAP_KEYS}


def _pixels_mask(shape: tuple[int, int], pixels) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    ys = [int(p[0]) for p in pixels]
    xs = [int(p[1]) for p in pixels]
    m[ys, xs] = True
    return m


def build_occlusion_evidence(
    context,
    op,
    target_before: Mapping[str, Any] | None = None,
    target_after: Mapping[str, Any] | None = None,
) -> dict:
    """Occlusion section of the structured evidence for one candidate op.

    All geometry is measured on the *base* context (before the operation),
    exactly like the candidate-pixel statistics of the other sections.
    ``target_before`` / ``target_after`` are raw ``measure_object`` dicts used
    only to carry the gap-occlusion split into the evidence.
    """
    specs = context.specs
    target = op.target_object_id
    source = op.source_object_id if op.operation_type == "transfer" else None
    target_z = int(specs[target].z_order)
    source_z = int(specs[source].z_order) if source is not None else None
    definition = hierarchy_declared(specs)
    prov = edge_provenance(specs)
    edges = relation_edges(specs)
    occ_target = list(occluders_of(specs, target))
    pm = _pixels_mask(context.shape, op.pixel_indices)
    n = int(op.n_pixels)

    # --- candidate pixels vs higher-z footprints --------------------------
    exclude = {source} if source is not None else set()
    cand_by: dict[str, int] = {}
    for h in occ_target:
        if h in exclude:
            continue
        cov = int((pm & object_footprint(context, h)).sum())
        if cov:
            cand_by[h] = cov
    cand_occ = int(sum(cand_by.values()))
    source_excluded_px = 0
    if source is not None:
        source_excluded_px = int((pm & object_footprint(context, source)).sum())

    details: list[dict] = []
    for h in occ_target:
        sup = context.support_masks.get(h)
        fp = object_footprint(context, h)
        details.append(
            {
                "object_id": h,
                "z_order": int(specs[h].z_order),
                "via": list(prov.get((h, target), ())),
                "owner_mask_px": int(context.masks[h].sum()),
                "support_px": int(sup.sum()) if sup is not None else None,
                "footprint_px": int(fp.sum()),
                "candidate_overlap_px": int(cand_by.get(h, 0)),
            }
        )

    # --- transfer direction / priority ------------------------------------
    transfer = None
    direction = None
    source_is_occluder = False
    target_is_occluder = False
    relation_via: list[str] = []
    relation = None
    if op.operation_type == "transfer":
        source_is_occluder = bool(is_occluder(specs, source, target))
        target_is_occluder = bool(is_occluder(specs, target, source))
        if source_is_occluder:
            direction = "occluder_to_occluded"
            relation = "source_occludes_target"
            relation_via = list(prov.get((source, target), ()))
        elif target_is_occluder:
            direction = "occluded_to_occluder"
            relation = "target_occludes_source"
            relation_via = list(prov.get((target, source), ()))
        elif target_z == source_z:
            direction = "same_layer"
        else:
            direction = "unrelated"
        transfer = {
            "source_object_id": source,
            "source_z_order": source_z,
            "target_z_order": target_z,
            "source_is_occluder_of_target": source_is_occluder,
            "target_is_occluder_of_source": target_is_occluder,
            "direction": direction,
            "relation": relation,
            "relation_via": relation_via,
            "priority_violation": source_is_occluder,
            "source_mask_overlap_px": int((pm & context.masks[source]).sum()),
            "source_footprint_overlap_px": int((pm & object_footprint(context, source)).sum()),
            "source_priority_excluded_px": source_excluded_px,
        }

    # --- remove: would this expose a lower object? ------------------------
    exposed: dict[str, dict] = {}
    exposed_px = 0
    exposed_observed_ink_px = None
    if op.operation_type == "remove":
        exposed_union = np.zeros(context.shape, dtype=bool)
        for low in occluded_objects(specs, target):
            sup = context.support_masks.get(low)
            low_mask = context.masks[low]
            sup_overlap = int((pm & sup).sum()) if sup is not None else None
            mask_overlap = int((pm & low_mask).sum())
            low_fp = object_footprint(context, low)
            overlap = int((pm & low_fp).sum())
            if overlap > 0:
                exposed[low] = {
                    "z_order": int(specs[low].z_order),
                    "via": list(prov.get((target, low), ())),
                    "current_owner_overlap_px": mask_overlap,
                    "support_overlap_px": sup_overlap,
                    "exposed_px": overlap,
                }
                exposed_union |= pm & low_fp
        exposed_px = int(exposed_union.sum())
        if context.observed_ink_mask is not None:
            exposed_observed_ink_px = int((exposed_union & context.observed_ink_mask).sum())

    # --- gap occlusion split ----------------------------------------------
    gap_before = _gap_view(target_before)
    gap_after = _gap_view(target_after)
    gap_occ_before = gap_before.get("occluded_gap_px") if gap_before else None
    gap_vis_before = gap_before.get("visible_gap_px") if gap_before else None
    gap_occ_after = gap_after.get("occluded_gap_px") if gap_after else None
    gap_vis_after = gap_after.get("visible_gap_px") if gap_after else None

    flags = {
        "hierarchy_declared": bool(definition),
        "target_has_occluders": bool(occ_target),
        "candidate_occluded_by_higher_z": bool(cand_occ > 0),
        "add_occluded_by_higher_z": bool(op.operation_type == "add" and cand_occ > 0),
        "acquisition_occluded_by_higher_z": bool(
            op.operation_type in ("add", "transfer") and cand_occ > 0
        ),
        "add_respects_higher_z": bool(
            op.operation_type == "add" and occ_target and cand_occ == 0
        ),
        "transfer_source_is_occluder": bool(source_is_occluder),
        "transfer_priority_violation": bool(source_is_occluder),
        "transfer_occluded_to_occluder": bool(direction == "occluded_to_occluder"),
        "exposes_lower_object": bool(exposed),
        "gap_occluded_before": (
            None if gap_occ_before is None else bool(gap_occ_before > 0)
        ),
        "gap_fully_occluded_before": (
            None
            if gap_occ_before is None
            else bool(gap_occ_before > 0 and not (gap_vis_before or 0))
        ),
        "gap_occluded_after": None if gap_occ_after is None else bool(gap_occ_after > 0),
        "gap_fully_occluded_after": (
            None
            if gap_occ_after is None
            else bool(gap_occ_after > 0 and not (gap_vis_after or 0))
        ),
        "competition_lost": False,
    }

    if source_is_occluder:
        status = "occluder_priority_violation"
    elif op.operation_type in ("add", "transfer") and cand_occ > 0:
        status = "occluded_by_higher_z"
    elif exposed:
        status = "exposes_lower_object"
    elif direction == "occluded_to_occluder":
        status = "occluded_to_occluder"
    elif not definition:
        status = "not_declared"
    else:
        status = "clear"

    reasons: list[str] = []
    if flags["add_occluded_by_higher_z"]:
        reasons.append("OCCLUDED_BY_HIGHER_Z")
    if flags["transfer_priority_violation"]:
        reasons.append("OCCLUDER_PRIORITY_VIOLATION")
    if flags["transfer_occluded_to_occluder"]:
        reasons.append("OCCLUDED_TO_OCCLUDER_TRANSFER")
    if flags["exposes_lower_object"]:
        reasons.append("EXPOSES_LOWER_OBJECT")

    return {
        "status": status,
        "hierarchy_declared": bool(definition),
        "target_object_id": target,
        "target_z_order": target_z,
        "source_object_id": source,
        "source_z_order": source_z,
        "occlusion_edges": [[h, t] for h, t in edges],
        "target_occluders": occ_target,
        "target_occluder_details": details,
        "candidate": {
            "n_pixels": n,
            "occluded_by_higher_z_px": cand_occ,
            "occluded_by": cand_by,
            "visible_px": int(n - cand_occ),
            "source_priority_excluded_px": source_excluded_px,
        },
        "gap": {"before": gap_before, "after": gap_after},
        "transfer": transfer,
        "exposes_lower_object": bool(exposed),
        "exposed_lower_objects": exposed,
        "exposed_px": exposed_px,
        "exposed_observed_ink_px": exposed_observed_ink_px,
        "flags": flags,
        "reasons": reasons,
    }


__all__ = [
    "relation_edges",
    "edge_provenance",
    "hierarchy_declared",
    "is_occluder",
    "occluders_of",
    "occluded_objects",
    "occlusion_violations",
    "relation_cycles",
    "object_footprint",
    "occluder_footprint",
    "lower_footprint",
    "build_occlusion_evidence",
]
