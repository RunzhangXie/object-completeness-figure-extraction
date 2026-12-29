"""Structured CV evidence for revision: extent / identity / topology / morphology /
contamination / collateral, plus tie/geometry signatures.

Everything here is deterministic (sorted keys, rounded floats, no set/dict
iteration-order dependence) and JSON-friendly.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from scipy import ndimage

from .masks import (
    bbox_from_pixels,
    bbox_from_mask,
    count_components,
    count_holes,
    gap_stats,
    mask_sha256,
    pair_endpoints,
    skeleton_stats,
)
from .occlusion import build_occlusion_evidence, occluder_footprint
from .schema import (
    PixelOperation,
    StructuredEvidence,
    VLMEvidence,
    canonical_json,
    jsonable,
    sha256_json,
)

STRUCT8 = np.ones((3, 3), dtype=bool)


def _r(x, nd: int = 6):
    if x is None:
        return None
    return round(float(x), nd)


def pixels_to_mask(shape: tuple[int, int], pixels) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    ys = [int(p[0]) for p in pixels]
    xs = [int(p[1]) for p in pixels]
    m[ys, xs] = True
    return m


def _mask_component_lengths(mask: np.ndarray, min_px: int = 1) -> list[int]:
    """8-connected component sizes of a boolean mask, descending (>= min_px)."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    lbl, n = ndimage.label(m, structure=STRUCT8)
    if not n:
        return []
    counts = np.bincount(lbl.reshape(-1))[1:]
    return sorted((int(c) for c in counts if int(c) >= int(min_px)), reverse=True)


# ---------------------------------------------------------------------------
# colour (semantics are config-controlled; geometry never depends on it)
# ---------------------------------------------------------------------------
def _canonical_rgb(image: np.ndarray, channel_order: str) -> np.ndarray:
    if channel_order == "bgr":
        return image[..., ::-1]
    return image


def _color_stats(context, spec, mask: np.ndarray, config) -> dict:
    if config.color_semantics != "use":
        return {"status": "not_evaluated", "reason": "color_semantics=ignore"}
    if context.image is None:
        return {"status": "not_available", "reason": "no_image"}
    if spec.color_rgb is None:
        return {"status": "not_available", "reason": "no_expected_color"}
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return {"status": "not_available", "reason": "empty_mask"}
    img = _canonical_rgb(context.image, config.channel_order)
    pix = img[m].astype(np.float64)
    expected = np.asarray(spec.color_rgb, dtype=np.float64)
    dist = np.linalg.norm(pix - expected, axis=1)
    mean_d = float(dist.mean())
    consistent = bool(mean_d <= float(config.color_tolerance))
    return {
        "status": "consistent" if consistent else "inconsistent",
        "expected_rgb": [int(v) for v in spec.color_rgb],
        "mean_rgb": [_r(v, 2) for v in pix.mean(axis=0)],
        "mean_distance": _r(mean_d, 4),
        "max_distance": _r(float(dist.max()), 4),
        "consistent_fraction": _r(float((dist <= config.color_tolerance).mean())),
        "tolerance": _r(config.color_tolerance, 4),
    }


# ---------------------------------------------------------------------------
# single-mask measurement
# ---------------------------------------------------------------------------
def measure_object(context, object_id: str, config, mask: np.ndarray | None = None) -> dict:
    """Compute all raw CV measurements for one object mask."""
    spec = context.specs[object_id]
    if mask is None:
        mask = context.masks[object_id]
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    bbox = bbox_from_mask(mask)
    sk = skeleton_stats(mask)
    comps = count_components(mask)
    pair_info = pair_endpoints(sk["endpoint_points"], config.gap_max_px)
    support = context.support_masks.get(object_id)
    gaps = gap_stats(mask, support, pair_info, min_gap_px=config.min_gap_px)
    loops = count_holes(mask)
    higher_fp = occluder_footprint(context, object_id)
    higher_fp_px = int(higher_fp.sum())
    if support is not None:
        gap_mask = support & ~mask
        occluded_gap_mask = gap_mask & higher_fp
        visible_gap_mask = gap_mask & ~higher_fp
        occluded_gap_lengths = _mask_component_lengths(occluded_gap_mask, config.min_gap_px)
        visible_gap_lengths = _mask_component_lengths(visible_gap_mask, config.min_gap_px)
        visible_support_mask = support & ~higher_fp
        visible_support_px = int(visible_support_mask.sum())
        occluded_support_px = int((support & higher_fp).sum())
        covered_visible_support_px = int((mask & visible_support_mask).sum())
        coverage_of_visible_support = (
            _r(covered_visible_support_px / visible_support_px)
            if visible_support_px > 0
            else None
        )
        gap_occlusion = {
            "occluded_gap_px": int(occluded_gap_mask.sum()),
            "visible_gap_px": int(visible_gap_mask.sum()),
            "occluded_gap_count": len(occluded_gap_lengths),
            "visible_gap_count": len(visible_gap_lengths),
            "occluded_gap_lengths": occluded_gap_lengths,
            "visible_gap_lengths": visible_gap_lengths,
            "visible_support_px": visible_support_px,
            "occluded_support_px": occluded_support_px,
            "covered_visible_support_px": covered_visible_support_px,
            "coverage_of_visible_support": coverage_of_visible_support,
        }
    else:
        gap_occlusion = {
            "occluded_gap_px": None,
            "visible_gap_px": None,
            "occluded_gap_count": None,
            "visible_gap_count": None,
            "occluded_gap_lengths": None,
            "visible_gap_lengths": None,
            "visible_support_px": None,
            "occluded_support_px": None,
            "covered_visible_support_px": None,
            "coverage_of_visible_support": None,
        }

    # contamination: explicit foreign masks + other object owners
    other_union = None
    for oid in context.object_ids:
        if oid == object_id:
            continue
        other_union = context.masks[oid].copy() if other_union is None else (other_union | context.masks[oid])
    by_class: dict[str, int] = {}
    for cls in sorted(context.foreign_masks):
        by_class[cls] = int((mask & context.foreign_masks[cls]).sum())
    other_overlap = 0 if other_union is None else int((mask & other_union).sum())
    by_class["other_object"] = int(by_class.get("other_object", 0) + other_overlap)
    forbidden = set(spec.constraints.forbidden_foreign_classes)
    contamination_px = int(sum(v for k, v in by_class.items() if k in forbidden))
    contamination_ratio = _r(contamination_px / max(1, n))

    if support is not None:
        support_px = int(support.sum())
        covered_support_px = int((mask & support).sum())
        coverage = _r(covered_support_px / support_px) if support_px > 0 else None
        residual = int((support & ~mask).sum())
    else:
        support_px = covered_support_px = coverage = residual = None

    registry = context.reference_registry or {}
    prim = spec.effective_primitive_id
    refs_valid = all(registry.get(ref) == prim for ref in spec.references)

    return {
        "object_id": object_id,
        "mask_sha256": mask_sha256(mask),
        "n_pixels": n,
        "bbox": list(bbox) if bbox is not None else None,
        "x_range": [bbox[1], bbox[3]] if bbox is not None else None,
        "y_range": [bbox[0], bbox[2]] if bbox is not None else None,
        "components": int(comps),
        "loops": int(loops),
        "skeleton_px": int(sk["skeleton_px"]),
        "skeleton_components": int(sk["skeleton_components"]),
        "endpoints": int(sk["endpoints"]),
        "endpoint_points": sk["endpoint_points"],
        "isolated_pixels": int(sk["isolated_pixels"]),
        "junction_count": int(sk["junction_count"]),
        "branch_point_count": int(sk["branch_point_count"]),
        "branch_pixel_count": int(sk["branch_pixel_count"]),
        "crossing_count": int(sk["crossing_count"]),
        "incident_branch_counts": sk["incident_branch_counts"],
        "turn_abs_mean_deg": sk["turn_abs_mean_deg"],
        "turn_abs_p90_deg": sk["turn_abs_p90_deg"],
        "turn_abs_max_deg": sk["turn_abs_max_deg"],
        "bend_count": int(sk["bend_count"]),
        "sharp_turn_count": int(sk["sharp_turn_count"]),
        "width_mean_px": sk["width_mean_px"],
        "width_median_px": sk["width_median_px"],
        "width_p90_px": sk["width_p90_px"],
        "width_min_px": sk["width_min_px"],
        "width_max_px": sk["width_max_px"],
        "support_px": support_px,
        "covered_support_px": covered_support_px,
        "coverage_of_support": coverage,
        "unexplained_residual_px": residual,
        "gap_count": int(gaps["gap_count"]),
        "gap_lengths": list(gaps["gap_lengths"]),
        "gap_total_length": int(gaps["gap_total_length"]),
        "gap_source": gaps["source"],
        "residual_component_count": gaps["residual_component_count"],
        "nearby_endpoint_pairs": int(pair_info["nearby_endpoint_pairs"]),
        "gap_endpoint_count": int(pair_info["gap_endpoint_count"]),
        "unconnected_endpoints": int(pair_info["unconnected_endpoints"]),
        "endpoint_pairs": pair_info["pairs"],
        "higher_z_footprint_px": higher_fp_px,
        **gap_occlusion,
        "contamination_by_class": by_class,
        "contamination_px": contamination_px,
        "contamination_ratio": contamination_ratio,
        "color": _color_stats(context, spec, mask, config),
        "references": list(spec.references),
        "reference_count": len(spec.references),
        "primitive_id": prim,
        "references_valid": bool(refs_valid),
    }


# ---------------------------------------------------------------------------
# candidate-pixel statistics
# ---------------------------------------------------------------------------
def candidate_stats(context, op: PixelOperation, config) -> dict:
    pm = pixels_to_mask(context.shape, op.pixel_indices)
    n = op.n_pixels
    target = context.masks[op.target_object_id]
    base_target = target & ~pm
    dilated = ndimage.binary_dilation(base_target, structure=STRUCT8)
    attached = int((pm & dilated).sum())
    attachment_ratio = _r(attached / n) if n else None

    observed = context.observed_ink_mask
    if observed is not None:
        observed_px = int((pm & observed).sum())
        observed_frac = _r(observed_px / n) if n else None
    else:
        observed_px = None
        observed_frac = None

    foreign_by_class = {
        cls: int((pm & context.foreign_masks[cls]).sum()) for cls in sorted(context.foreign_masks)
    }
    other_union = None
    for oid in context.object_ids:
        if oid == op.target_object_id:
            continue
        other_union = context.masks[oid].copy() if other_union is None else (other_union | context.masks[oid])
    other_overlap = 0 if other_union is None else int((pm & other_union).sum())

    spec = context.specs[op.target_object_id]
    return {
        "n_pixels": n,
        "bbox": list(bbox_from_pixels(op.pixel_indices)),
        "attached_px": attached,
        "attachment_ratio": attachment_ratio,
        "observed_ink_px": observed_px,
        "observed_ink_fraction": observed_frac,
        "foreign_by_class": foreign_by_class,
        "foreign_px_total": int(sum(foreign_by_class.values())),
        "other_object_overlap_px": other_overlap,
        "color": _color_stats(context, spec, pm, config),
    }


# ---------------------------------------------------------------------------
# declared-topology constraint checks
# ---------------------------------------------------------------------------
def _topology_checks(m: dict, c) -> tuple[dict, list[dict]]:
    checks: dict[str, dict] = {}
    violations: list[dict] = []

    def add(name: str, expected: int, actual: int, rule: str):
        satisfied = (actual == expected) if rule == "eq" else (actual <= expected)
        checks[name] = {
            "expected": int(expected),
            "actual": int(actual),
            "rule": rule,
            "satisfied": bool(satisfied),
        }
        if not satisfied:
            violations.append(
                {"constraint": name, "expected": int(expected), "actual": int(actual), "rule": rule}
            )

    if c.required_components is not None:
        add("required_components", c.required_components, m["components"], "eq")
    if c.required_closed_loops is not None:
        add("required_closed_loops", c.required_closed_loops, m["loops"], "eq")
    if c.required_endpoints is not None:
        add("required_endpoints", c.required_endpoints, m["endpoints"], "eq")
    if c.max_branch_points is not None:
        add("max_branch_points", c.max_branch_points, m["junction_count"], "max")
    return checks, violations


def _violation_deviation(v: dict) -> int:
    if v["rule"] == "eq":
        return abs(int(v["actual"]) - int(v["expected"]))
    return max(0, int(v["actual"]) - int(v["expected"]))


def _compare_violations(vb: list[dict], va: list[dict]) -> dict:
    bm = {v["constraint"]: v for v in vb}
    am = {v["constraint"]: v for v in va}
    introduced = [v for v in va if v["constraint"] not in bm]
    fixed = [v for v in vb if v["constraint"] not in am]
    improved, worsened, unchanged = [], [], []
    for key in sorted(set(bm) & set(am)):
        db, da = _violation_deviation(bm[key]), _violation_deviation(am[key])
        if da < db:
            improved.append(am[key])
        elif da > db:
            worsened.append(am[key])
        else:
            unchanged.append(am[key])
    return {
        "introduced": introduced,
        "fixed": fixed,
        "improved": improved,
        "worsened": worsened,
        "unchanged": unchanged,
        "n_before": len(vb),
        "n_after": len(va),
    }


# ---------------------------------------------------------------------------
# loss assessment for another object (collateral)
# ---------------------------------------------------------------------------
def _assess_loss(
    before_m: dict,
    after_m: dict,
    spec,
    *,
    removed_px_count: int,
    protected_removed: int,
    role: str,
) -> dict:
    c = spec.constraints
    _, vb = _topology_checks(before_m, c)
    _, va = _topology_checks(after_m, c)
    cmp = _compare_violations(vb, va)

    cov_b, cov_a = before_m["coverage_of_support"], after_m["coverage_of_support"]
    cov_delta = _r(cov_a - cov_b) if (cov_b is not None and cov_a is not None) else None
    res_b, res_a = before_m["unexplained_residual_px"], after_m["unexplained_residual_px"]
    res_delta = (res_a - res_b) if (res_b is not None and res_a is not None) else None
    gap_count_delta = int(after_m["gap_count"] - before_m["gap_count"])
    gap_total_delta = int(after_m["gap_total_length"] - before_m["gap_total_length"])
    comp_delta = int(after_m["components"] - before_m["components"])
    endp_delta = int(after_m["endpoints"] - before_m["endpoints"])
    loops_delta = int(after_m["loops"] - before_m["loops"])
    junction_delta = int(after_m["junction_count"] - before_m["junction_count"])
    loss = int(before_m["n_pixels"] - after_m["n_pixels"])
    below_min = bool(after_m["n_pixels"] < c.min_extent_px)
    refs_preserved = bool(
        before_m["references"] == after_m["references"]
        and after_m["references_valid"]
        and (len(after_m["references"]) == 0 or after_m["n_pixels"] > 0)
    )

    reasons: list[str] = []
    if cmp["introduced"]:
        reasons.append("REQUIRED_TOPOLOGY_BROKEN")
    if below_min:
        reasons.append("EXTENT_BELOW_MINIMUM")
    if cov_delta is not None and cov_delta < -1e-9:
        reasons.append("SUPPORT_COVERAGE_DECREASED")
    if res_delta is not None and res_delta > 0:
        reasons.append("RESIDUAL_INCREASED")
    if gap_count_delta > 0 or gap_total_delta > 0:
        reasons.append("GAP_INTRODUCED")
    if comp_delta > 0:
        reasons.append("COMPONENTS_INCREASED")
    if endp_delta > 0:
        reasons.append("ENDPOINTS_INCREASED")
    if not refs_preserved:
        reasons.append("REFERENCES_ORPHANED")
    if protected_removed > 0:
        reasons.append("PROTECTED_PIXELS_REMOVED")
    if c.max_collateral_px is not None and loss > c.max_collateral_px:
        reasons.append("COLLATERAL_LIMIT_EXCEEDED")
    if loss <= 0 and not reasons:
        reasons.append("NO_LOSS")

    acceptable = len(reasons) == 0
    return {
        "object_id": spec.object_id,
        "role": role,
        "extent_loss_px": loss,
        "extent_loss_ratio": _r(loss / max(1, before_m["n_pixels"])),
        "coverage_before": cov_b,
        "coverage_after": cov_a,
        "coverage_delta": cov_delta,
        "residual_delta": res_delta,
        "gap_count_delta": gap_count_delta,
        "gap_total_length_delta": gap_total_delta,
        "components_delta": comp_delta,
        "endpoints_delta": endp_delta,
        "loops_delta": loops_delta,
        "junction_count_delta": junction_delta,
        "violations_before": vb,
        "violations_after": va,
        "introduced_violations": cmp["introduced"],
        "fixed_violations": cmp["fixed"],
        "n_pixels_after": int(after_m["n_pixels"]),
        "min_extent_px": int(c.min_extent_px),
        "below_min_extent": below_min,
        "protected_pixels_removed": int(protected_removed),
        "references_after": list(after_m["references"]),
        "references_preserved": refs_preserved,
        "topology_broken": bool(cmp["introduced"]),
        "acceptable": acceptable,
        "reasons": reasons,
    }


def _loss_entry(context, after_context, other_id: str, op: PixelOperation, config, *, role: str, budget_ctx=None) -> dict:
    spec = context.specs[other_id]
    b = measure_object(context, other_id, config)
    a = measure_object(after_context, other_id, config)
    protected = set(spec.constraints.protected_pixels)
    protected_removed = sum(1 for p in op.pixel_indices if p in protected)
    return _assess_loss(
        b, a, spec, removed_px_count=op.n_pixels, protected_removed=protected_removed, role=role
    )


# ---------------------------------------------------------------------------
# section views
# ---------------------------------------------------------------------------
def _extent_view(m: dict) -> dict:
    return {
        "n_pixels": m["n_pixels"],
        "bbox": m["bbox"],
        "x_range": m["x_range"],
        "y_range": m["y_range"],
        "support_px": m["support_px"],
        "covered_support_px": m["covered_support_px"],
        "coverage_of_support": m["coverage_of_support"],
        "unexplained_residual_px": m["unexplained_residual_px"],
        "gap_count": m["gap_count"],
        "gap_lengths": m["gap_lengths"],
        "gap_total_length": m["gap_total_length"],
        "gap_source": m["gap_source"],
        "residual_component_count": m["residual_component_count"],
        "endpoints": m["endpoints"],
        "gap_endpoint_count": m["gap_endpoint_count"],
        "unconnected_endpoints": m["unconnected_endpoints"],
        "nearby_endpoint_pairs": m["nearby_endpoint_pairs"],
        "higher_z_footprint_px": m["higher_z_footprint_px"],
        "occluded_support_px": m["occluded_support_px"],
        "visible_support_px": m["visible_support_px"],
        "covered_visible_support_px": m["covered_visible_support_px"],
        "coverage_of_visible_support": m["coverage_of_visible_support"],
        "occluded_gap_px": m["occluded_gap_px"],
        "visible_gap_px": m["visible_gap_px"],
        "occluded_gap_count": m["occluded_gap_count"],
        "occluded_gap_lengths": m["occluded_gap_lengths"],
        "visible_gap_count": m["visible_gap_count"],
        "visible_gap_lengths": m["visible_gap_lengths"],
    }


def _topology_view(m: dict) -> dict:
    keys = (
        "components",
        "endpoints",
        "gap_endpoint_count",
        "unconnected_endpoints",
        "nearby_endpoint_pairs",
        "junction_count",
        "branch_point_count",
        "branch_pixel_count",
        "crossing_count",
        "incident_branch_counts",
        "loops",
        "skeleton_px",
        "skeleton_components",
        "isolated_pixels",
    )
    return {k: m[k] for k in keys}


def _morphology_view(m: dict) -> dict:
    keys = (
        "width_mean_px",
        "width_median_px",
        "width_p90_px",
        "width_min_px",
        "width_max_px",
        "turn_abs_mean_deg",
        "turn_abs_p90_deg",
        "turn_abs_max_deg",
        "bend_count",
        "sharp_turn_count",
        "isolated_pixels",
        "skeleton_components",
        "skeleton_px",
    )
    return {k: m[k] for k in keys}


def _width_ok(m: dict, c) -> bool | None:
    if c.min_line_width_px is None and c.max_line_width_px is None:
        return None
    if m["width_mean_px"] is None:
        return None
    lo = -float("inf") if c.min_line_width_px is None else float(c.min_line_width_px)
    hi = float("inf") if c.max_line_width_px is None else float(c.max_line_width_px)
    return bool(lo <= m["width_mean_px"] <= hi)


# ---------------------------------------------------------------------------
# main evidence builder
# ---------------------------------------------------------------------------
def build_evidence(
    context,
    op: PixelOperation,
    applied,
    config,
    vlm_evidence: VLMEvidence | None = None,
) -> StructuredEvidence:
    """Build the six-section structured evidence for one valid candidate."""
    obj = op.target_object_id
    spec = context.specs[obj]
    c = spec.constraints
    before = measure_object(context, obj, config)
    after = measure_object(applied.after_context, obj, config)
    cand = candidate_stats(context, op, config)
    vlm_ev = vlm_evidence if vlm_evidence is not None else VLMEvidence()

    # ---------------- extent ----------------
    cov_b, cov_a = before["coverage_of_support"], after["coverage_of_support"]
    cov_gain = (cov_a - cov_b) if (cov_b is not None and cov_a is not None) else None
    coverage_improved = cov_gain is not None and cov_gain > config.min_coverage_gain
    coverage_decreased = cov_gain is not None and cov_gain < -config.min_coverage_gain
    residual_decreased = (
        before["unexplained_residual_px"] is not None
        and after["unexplained_residual_px"] is not None
        and after["unexplained_residual_px"] < before["unexplained_residual_px"]
    )
    residual_increased = (
        before["unexplained_residual_px"] is not None
        and after["unexplained_residual_px"] is not None
        and after["unexplained_residual_px"] > before["unexplained_residual_px"]
    )
    gap_count_decreased = after["gap_count"] < before["gap_count"]
    gap_count_increased = after["gap_count"] > before["gap_count"]
    gap_total_decreased = after["gap_total_length"] < before["gap_total_length"]
    gap_total_increased = after["gap_total_length"] > before["gap_total_length"]
    gap_ep_decreased = after["gap_endpoint_count"] < before["gap_endpoint_count"]
    gap_ep_increased = after["gap_endpoint_count"] > before["gap_endpoint_count"]
    support_available = before["support_px"] is not None
    x_range_changed = before["x_range"] != after["x_range"]
    y_range_changed = before["y_range"] != after["y_range"]
    extent_range_extended = False
    if before["x_range"] is not None and after["x_range"] is not None:
        extent_range_extended = extent_range_extended or (
            after["x_range"][0] < before["x_range"][0] or after["x_range"][1] > before["x_range"][1]
        )
    if before["y_range"] is not None and after["y_range"] is not None:
        extent_range_extended = extent_range_extended or (
            after["y_range"][0] < before["y_range"][0] or after["y_range"][1] > before["y_range"][1]
        )

    if support_available:
        extent_improved = bool(
            coverage_improved
            or residual_decreased
            or gap_count_decreased
            or gap_total_decreased
            or gap_ep_decreased
        )
        extent_worsened = bool(
            coverage_decreased or residual_increased or gap_count_increased or gap_total_increased
        )
    else:
        attach_ok = cand["attachment_ratio"] is not None and cand["attachment_ratio"] >= config.min_candidate_attachment_ratio
        ink_ok = cand["observed_ink_fraction"] is None or cand["observed_ink_fraction"] >= config.min_observed_ink_fraction
        gained_unsupported = after["n_pixels"] > before["n_pixels"] and attach_ok and ink_ok
        extent_improved = bool(gap_ep_decreased or gap_total_decreased or gained_unsupported)
        extent_worsened = bool(gap_count_increased or gap_total_increased)

    if extent_improved and extent_worsened:
        extent_status = "mixed"
    elif extent_improved:
        extent_status = "improved"
    elif extent_worsened:
        extent_status = "worsened"
    else:
        extent_status = "unchanged"

    gap_occ_b = before["occluded_gap_px"]
    gap_vis_b = before["visible_gap_px"]
    gap_occ_a = after["occluded_gap_px"]
    gap_vis_a = after["visible_gap_px"]
    extent_flags = {
        "support_available": support_available,
        "coverage_improved": coverage_improved,
        "coverage_decreased": coverage_decreased,
        "residual_decreased": residual_decreased,
        "residual_increased": residual_increased,
        "gap_count_decreased": gap_count_decreased,
        "gap_count_increased": gap_count_increased,
        "gap_total_decreased": gap_total_decreased,
        "gap_total_increased": gap_total_increased,
        "gap_endpoint_count_decreased": gap_ep_decreased,
        "gap_endpoint_count_increased": gap_ep_increased,
        "x_range_changed": x_range_changed,
        "y_range_changed": y_range_changed,
        "extent_range_extended": extent_range_extended,
        "extent_improved": extent_improved,
        "extent_worsened": extent_worsened,
        "gap_occluded_before": None if gap_occ_b is None else bool(gap_occ_b > 0),
        "gap_fully_occluded_before": (
            None if gap_occ_b is None else bool(gap_occ_b > 0 and not (gap_vis_b or 0))
        ),
        "visible_gap_present_before": None if gap_vis_b is None else bool(gap_vis_b > 0),
        "gap_occluded_after": None if gap_occ_a is None else bool(gap_occ_a > 0),
        "gap_fully_occluded_after": (
            None if gap_occ_a is None else bool(gap_occ_a > 0 and not (gap_vis_a or 0))
        ),
        "visible_gap_present_after": None if gap_vis_a is None else bool(gap_vis_a > 0),
    }
    extent_delta = {
        "n_pixels": int(after["n_pixels"] - before["n_pixels"]),
        "covered_support_px": (
            int(after["covered_support_px"] - before["covered_support_px"])
            if before["covered_support_px"] is not None
            else None
        ),
        "unexplained_residual_px": (
            int(after["unexplained_residual_px"] - before["unexplained_residual_px"])
            if before["unexplained_residual_px"] is not None
            else None
        ),
        "coverage_of_support": _r(cov_gain) if cov_gain is not None else None,
        "gap_count": int(after["gap_count"] - before["gap_count"]),
        "gap_total_length": int(after["gap_total_length"] - before["gap_total_length"]),
        "endpoints": int(after["endpoints"] - before["endpoints"]),
        "gap_endpoint_count": int(after["gap_endpoint_count"] - before["gap_endpoint_count"]),
        "unconnected_endpoints": int(after["unconnected_endpoints"] - before["unconnected_endpoints"]),
        "occluded_gap_px": (
            int(after["occluded_gap_px"] - before["occluded_gap_px"])
            if before["occluded_gap_px"] is not None and after["occluded_gap_px"] is not None
            else None
        ),
        "visible_gap_px": (
            int(after["visible_gap_px"] - before["visible_gap_px"])
            if before["visible_gap_px"] is not None and after["visible_gap_px"] is not None
            else None
        ),
        "coverage_of_visible_support": (
            _r(after["coverage_of_visible_support"] - before["coverage_of_visible_support"])
            if before["coverage_of_visible_support"] is not None
            and after["coverage_of_visible_support"] is not None
            else None
        ),
    }
    extent = {
        "status": extent_status,
        "before": _extent_view(before),
        "after": _extent_view(after),
        "delta": extent_delta,
        "flags": extent_flags,
    }

    # ---------------- topology ----------------
    topo_b = _topology_view(before)
    topo_a = _topology_view(after)
    chk_b, viol_b = _topology_checks(before, c)
    chk_a, viol_a = _topology_checks(after, c)
    vcmp = _compare_violations(viol_b, viol_a)
    introduced = vcmp["introduced"]
    fixed = vcmp["fixed"]
    improved_v = vcmp["improved"]
    worsened_v = vcmp["worsened"]
    necessary_topology_broken = bool(introduced)
    topology_improved = bool(
        len(fixed) + len(improved_v) > 0
        or gap_count_decreased
        or gap_total_decreased
        or after["components"] < before["components"]
        or after["endpoints"] < before["endpoints"]
    )
    loop_increase_is_violation = bool(
        after["loops"] > before["loops"]
        and (c.required_closed_loops is None or after["loops"] > c.required_closed_loops)
    )
    topology_worsened = bool(
        len(introduced) + len(worsened_v) > 0
        or gap_count_increased
        or gap_total_increased
        or after["components"] > before["components"]
        or after["endpoints"] > before["endpoints"]
        or loop_increase_is_violation
    )
    if topology_improved and topology_worsened:
        topo_status = "mixed"
    elif topology_improved:
        topo_status = "improved"
    elif topology_worsened:
        topo_status = "worsened"
    else:
        topo_status = "unchanged"

    owner_unique_after = not any(
        v.get("code") == "VISIBLE_OWNER_DUPLICATE" for v in applied.state_violations
    )
    visible_ink_conserved = None
    if op.operation_type == "transfer":
        bctx, actx = context, applied.after_context
        src, tgt = op.source_object_id, op.target_object_id
        sb = int(bctx.masks[src].sum())
        tb = int(bctx.masks[tgt].sum())
        sa = int(actx.masks[src].sum())
        ta = int(actx.masks[tgt].sum())
        visible_ink_conserved = bool(
            sb + tb == sa + ta
            and int(bctx.total_pixels()) == int(actx.total_pixels())
            and not (actx.masks[src] & actx.masks[tgt]).any()
        )

    declared = {
        "required_components": c.required_components,
        "required_closed_loops": c.required_closed_loops,
        "required_endpoints": c.required_endpoints,
        "max_branch_points": c.max_branch_points,
        "min_extent_px": c.min_extent_px,
    }
    declared_any = any(
        v is not None
        for v in (
            c.required_components,
            c.required_closed_loops,
            c.required_endpoints,
            c.max_branch_points,
        )
    )
    topology_flags = {
        "declared_any": declared_any,
        "necessary_topology_broken": necessary_topology_broken,
        "topology_improved": topology_improved,
        "topology_worsened": topology_worsened,
        "visible_ink_conserved": visible_ink_conserved,
        "owner_unique_after": owner_unique_after,
        "introduced_violation_count": len(introduced),
        "fixed_violation_count": len(fixed),
        "improved_violation_count": len(improved_v),
        "worsened_violation_count": len(worsened_v),
    }
    topology_delta = {
        "components": int(after["components"] - before["components"]),
        "endpoints": int(after["endpoints"] - before["endpoints"]),
        "junction_count": int(after["junction_count"] - before["junction_count"]),
        "crossing_count": int(after["crossing_count"] - before["crossing_count"]),
        "loops": int(after["loops"] - before["loops"]),
        "gap_count": int(after["gap_count"] - before["gap_count"]),
        "gap_total_length": int(after["gap_total_length"] - before["gap_total_length"]),
        "skeleton_px": int(after["skeleton_px"] - before["skeleton_px"]),
    }
    topology = {
        "status": topo_status,
        "before": topo_b,
        "after": topo_a,
        "delta": topology_delta,
        "declared": declared,
        "satisfied_before": chk_b,
        "satisfied_after": chk_a,
        "violations_before": viol_b,
        "violations_after": viol_a,
        "introduced_violations": introduced,
        "fixed_violations": fixed,
        "improved_violations": improved_v,
        "worsened_violations": worsened_v,
        "flags": topology_flags,
    }

    # ---------------- morphology ----------------
    width_before_ok = _width_ok(before, c)
    width_after_ok = _width_ok(after, c)
    width_range_fixed = bool(width_before_ok is False and width_after_ok is True)
    width_range_broken = bool(width_before_ok is True and width_after_ok is False)
    isolated_increased = bool(after["isolated_pixels"] > before["isolated_pixels"])
    isolated_decreased = bool(after["isolated_pixels"] < before["isolated_pixels"])
    obs_frac = cand["observed_ink_fraction"]
    obs_ok = True if obs_frac is None else (obs_frac >= config.min_observed_ink_fraction)
    att_ratio = cand["attachment_ratio"]
    att_ok = True if att_ratio is None else (att_ratio >= config.min_candidate_attachment_ratio)
    target_side_op = op.operation_type in ("add", "transfer")
    candidate_supported = bool(obs_ok and att_ok and not width_range_broken and width_after_ok is not False)
    morphology_improved = bool(
        width_range_fixed
        or isolated_decreased
        or (target_side_op and candidate_supported)
    )
    morphology_worsened = bool(
        width_range_broken
        or isolated_increased
        or (target_side_op and not candidate_supported and not width_range_fixed)
    )
    if morphology_improved and morphology_worsened:
        morph_status = "mixed"
    elif morphology_improved:
        morph_status = "improved"
    elif morphology_worsened:
        morph_status = "worsened"
    else:
        morph_status = "unchanged"
    morph_before = _morphology_view(before)
    morph_after = _morphology_view(after)
    morph_delta = {
        "width_mean_px": (
            _r(after["width_mean_px"] - before["width_mean_px"])
            if before["width_mean_px"] is not None and after["width_mean_px"] is not None
            else None
        ),
        "width_p90_px": (
            _r(after["width_p90_px"] - before["width_p90_px"])
            if before["width_p90_px"] is not None and after["width_p90_px"] is not None
            else None
        ),
        "turn_abs_mean_deg": (
            _r(after["turn_abs_mean_deg"] - before["turn_abs_mean_deg"])
            if before["turn_abs_mean_deg"] is not None and after["turn_abs_mean_deg"] is not None
            else None
        ),
        "bend_count": int(after["bend_count"] - before["bend_count"]),
        "isolated_pixels": int(after["isolated_pixels"] - before["isolated_pixels"]),
        "skeleton_components": int(after["skeleton_components"] - before["skeleton_components"]),
    }
    morphology = {
        "status": morph_status,
        "before": morph_before,
        "after": morph_after,
        "delta": morph_delta,
        "candidate": {
            "n_pixels": cand["n_pixels"],
            "attachment_ratio": att_ratio,
            "attached_px": cand["attached_px"],
            "observed_ink_fraction": obs_frac,
        },
        "width_range": {
            "min_line_width_px": c.min_line_width_px,
            "max_line_width_px": c.max_line_width_px,
            "within_before": width_before_ok,
            "within_after": width_after_ok,
        },
        "flags": {
            "width_range_declared": bool(c.min_line_width_px is not None or c.max_line_width_px is not None),
            "width_within_range_before": width_before_ok,
            "width_within_range_after": width_after_ok,
            "width_range_fixed": width_range_fixed,
            "width_range_broken": width_range_broken,
            "isolated_pixels_increased": isolated_increased,
            "isolated_pixels_decreased": isolated_decreased,
            "candidate_observed_ink_supported": obs_ok,
            "candidate_attachment_supported": att_ok,
            "candidate_supported": candidate_supported,
            "morphology_improved": morphology_improved,
            "morphology_worsened": morphology_worsened,
        },
    }

    # ---------------- contamination ----------------
    cont_b = {
        "by_class": dict(before["contamination_by_class"]),
        "total_px": before["contamination_px"],
        "ratio": before["contamination_ratio"],
    }
    cont_a = {
        "by_class": dict(after["contamination_by_class"]),
        "total_px": after["contamination_px"],
        "ratio": after["contamination_ratio"],
    }
    cont_increased = bool(cont_a["total_px"] > cont_b["total_px"])
    cont_decreased = bool(cont_a["total_px"] < cont_b["total_px"])
    contamination = {
        "status": "increased" if cont_increased else ("decreased" if cont_decreased else "unchanged"),
        "before": cont_b,
        "after": cont_a,
        "delta": {
            "total_px": int(cont_a["total_px"] - cont_b["total_px"]),
            "ratio": _r((cont_a["ratio"] or 0.0) - (cont_b["ratio"] or 0.0)),
            "by_class": {
                k: int(after["contamination_by_class"].get(k, 0) - before["contamination_by_class"].get(k, 0))
                for k in sorted(set(after["contamination_by_class"]) | set(before["contamination_by_class"]))
            },
        },
        "candidate": {
            "foreign_by_class": cand["foreign_by_class"],
            "foreign_px_total": cand["foreign_px_total"],
        },
        "forbidden_foreign_classes": list(c.forbidden_foreign_classes),
        "max_contamination_px": int(c.max_contamination_px),
        "flags": {
            "increased": cont_increased,
            "decreased": cont_decreased,
            "not_increased": not cont_increased,
            "within_declared_max_after": bool(after["contamination_px"] <= c.max_contamination_px),
            "candidate_foreign_px": cand["foreign_px_total"],
        },
    }

    # ---------------- collateral ----------------
    other_objects: dict[str, dict] = {}
    if op.operation_type == "transfer":
        src = op.source_object_id
        other_objects[src] = _loss_entry(context, applied.after_context, src, op, config, role="transfer_source")
    elif op.operation_type == "add":
        # adding pixels owned by another object would create duplicate ownership;
        # assess the hypothetical loss to that object if it were reassigned
        for oid in context.object_ids:
            if oid == obj:
                continue
            overlap = int((pixels_to_mask(context.shape, op.pixel_indices) & context.masks[oid]).sum())
            if overlap > 0:
                hyp = context.with_masks(
                    {k: (v & ~pixels_to_mask(context.shape, op.pixel_indices) if k == oid else v) for k, v in context.masks.items()}
                )
                other_objects[oid] = _loss_entry(context, hyp, oid, op, config, role="overlapping_other")
                other_objects[oid]["owner_conflict_px"] = overlap

    all_acceptable = all(v["acceptable"] for v in other_objects.values())
    if not other_objects:
        coll_status = "none"
    elif all_acceptable:
        coll_status = "acceptable"
    else:
        coll_status = "unacceptable"
    coll_reasons: list[str] = []
    for oid in sorted(other_objects):
        for reason in other_objects[oid]["reasons"]:
            coll_reasons.append(f"{oid}:{reason}")
    collateral = {
        "status": coll_status,
        "applicable": bool(other_objects),
        "other_objects": other_objects,
        "total_extent_loss_px": int(sum(v["extent_loss_px"] for v in other_objects.values())),
        "reasons": coll_reasons,
        "flags": {
            "any_other_object_affected": bool(other_objects),
            "any_unacceptable": not all_acceptable,
        },
    }

    # ---------------- identity ----------------
    foreign_px = cand["foreign_px_total"]
    target_side = op.operation_type in ("add", "transfer")
    identity_foreign_conflict = bool(target_side and foreign_px > 0)
    color_b = before["color"]
    color_a = after["color"]
    color_c = cand["color"]
    color_checked = color_c.get("status") in ("consistent", "inconsistent")
    color_mismatch = bool(color_checked and target_side and color_c.get("status") == "inconsistent")
    color_improved = bool(
        color_checked and color_b.get("status") == "inconsistent" and color_a.get("status") == "consistent"
    )
    owner_conflict = bool(applied.owner_conflict_px > 0)
    references_preserved = bool(
        before["references"] == after["references"]
        and after["references_valid"]
        and before["reference_count"] == after["reference_count"]
        and (after["n_pixels"] > 0 or after["reference_count"] == 0)
    )
    identity_improved = bool(
        (not before["references_valid"] and after["references_valid"]) or color_improved
    )
    identity_conflict = bool(
        identity_foreign_conflict or color_mismatch or owner_conflict or not references_preserved
    )
    if identity_conflict:
        identity_status = "conflict"
    elif color_checked:
        identity_status = "consistent"
    else:
        identity_status = "unverified"
    identity = {
        "status": identity_status,
        "operation_type": op.operation_type,
        "target_object_id": op.target_object_id,
        "source_object_id": op.source_object_id,
        "before": {
            "primitive_id": before["primitive_id"],
            "references": before["references"],
            "reference_count": before["reference_count"],
            "references_valid": before["references_valid"],
            "color": color_b,
            "n_pixels": before["n_pixels"],
        },
        "after": {
            "primitive_id": after["primitive_id"],
            "references": after["references"],
            "reference_count": after["reference_count"],
            "references_valid": after["references_valid"],
            "color": color_a,
            "n_pixels": after["n_pixels"],
        },
        "candidate": {
            "foreign_by_class": cand["foreign_by_class"],
            "foreign_px_total": foreign_px,
            "other_object_overlap_px": cand["other_object_overlap_px"],
            "color": color_c,
        },
        "delta": {
            "color_mean_distance": (
                _r(after["color"].get("mean_distance") - before["color"].get("mean_distance"))
                if isinstance(before["color"].get("mean_distance"), (int, float))
                and isinstance(after["color"].get("mean_distance"), (int, float))
                else None
            ),
            "reference_count": int(after["reference_count"] - before["reference_count"]),
            "n_pixels": int(after["n_pixels"] - before["n_pixels"]),
        },
        "flags": {
            "identity_foreign_conflict": identity_foreign_conflict,
            "color_checked": color_checked,
            "color_mismatch": color_mismatch,
            "color_improved": color_improved,
            "references_preserved": references_preserved,
            "references_broken": not references_preserved,
            "references_valid_before": before["references_valid"],
            "references_valid_after": after["references_valid"],
            "owner_conflict": owner_conflict,
            "candidate_foreign_px": foreign_px,
            "candidate_other_object_overlap_px": cand["other_object_overlap_px"],
            "identity_improved": identity_improved,
            "identity_conflict": identity_conflict,
            "primitive_id_before": before["primitive_id"],
            "primitive_id_after": after["primitive_id"],
            "reference_count_before": before["reference_count"],
            "reference_count_after": after["reference_count"],
        },
    }

    # ---------------- anchors / raw measurements ----------------
    declared_any = any(
        v is not None
        for v in (c.required_components, c.required_closed_loops, c.required_endpoints, c.max_branch_points)
    )
    anchors = {
        "support_mask": support_available,
        "observed_ink": context.observed_ink_mask is not None,
        "topology_constraints": declared_any,
        "foreign_masks": len(context.foreign_masks) > 0,
        "color_semantics": bool(config.color_semantics == "use" and context.image is not None),
    }
    src_b = src_a = None
    if op.operation_type == "transfer":
        src_b = measure_object(context, op.source_object_id, config)
        src_a = measure_object(applied.after_context, op.source_object_id, config)

    cv_measurements = {
        "target_before": before,
        "target_after": after,
        "candidate": cand,
        "source_before": src_b,
        "source_after": src_a,
        "anchors": anchors,
        "owner_conflict_px": int(applied.owner_conflict_px),
        "after_state_violations": list(applied.state_violations),
        "hashes": {
            "before_state": context.state_hash(),
            "after_state": applied.after_context.state_hash(),
            "target_mask_before": before["mask_sha256"],
            "target_mask_after": after["mask_sha256"],
            "operation": op.operation_hash(),
            "config": config.config_hash(),
        },
        "config_view": {
            "channel_order": config.channel_order,
            "color_semantics": config.color_semantics,
            "color_tolerance": config.color_tolerance,
            "gap_max_px": config.gap_max_px,
            "min_gap_px": config.min_gap_px,
            "min_candidate_attachment_ratio": config.min_candidate_attachment_ratio,
            "min_observed_ink_fraction": config.min_observed_ink_fraction,
        },
    }

    occlusion_evidence = build_occlusion_evidence(context, op, before, after)

    evidence = StructuredEvidence(
        extent=extent,
        identity=identity,
        topology=topology,
        morphology=morphology,
        contamination=contamination,
        collateral=collateral,
        occlusion=occlusion_evidence,
        cv_measurements=cv_measurements,
        vlm_judgment=vlm_ev.to_dict(),
        unresolved_reasons=(),
    )
    evidence = replace(evidence, geometry_sha256=geometry_signature(evidence))
    evidence = replace(evidence, tie_signature=tie_signature(evidence))
    return evidence


def build_invalid_evidence(context, op: PixelOperation, config, codes) -> StructuredEvidence:
    """Minimal evidence for a structurally invalid operation (always rejected)."""
    empty = {"status": "invalid", "flags": {}, "before": None, "after": None, "delta": {}}
    cv = {
        "anchors": {},
        "invalid_operation_codes": list(codes),
        "hashes": {
            "before_state": context.state_hash(),
            "after_state": context.state_hash(),
            "operation": op.operation_hash(),
            "config": config.config_hash(),
        },
    }
    ev = StructuredEvidence(
        extent=dict(empty),
        identity=dict(empty),
        topology=dict(empty),
        morphology=dict(empty),
        contamination=dict(empty),
        collateral={"status": "none", "applicable": False, "other_objects": {}, "flags": {"any_unacceptable": False, "any_other_object_affected": False}},
        occlusion={"status": "invalid", "flags": {}, "reasons": []},
        cv_measurements=cv,
        vlm_judgment=VLMEvidence(status="not_called", prompt_hash=config.prompt_hash).to_dict(),
    )
    ev = replace(ev, geometry_sha256=geometry_signature(ev))
    ev = replace(ev, tie_signature=tie_signature(ev))
    return ev


# ---------------------------------------------------------------------------
# signatures
# ---------------------------------------------------------------------------
TIE_SECTIONS = (
    "extent",
    "topology",
    "morphology",
    "contamination",
    "collateral",
    "identity",
    "occlusion",
)


def geometry_projection(ev: StructuredEvidence) -> dict:
    """Position/identity-free geometric projection (colour-independent).

    Used by U12 to show that a colour-channel swap leaves geometric criteria
    stable.  Deliberately excludes the identity section (colour, references)
    and the VLM judgment.
    """
    return {
        "extent": ev.extent,
        "topology": ev.topology,
        "morphology": ev.morphology,
        "contamination": ev.contamination,
        "collateral": ev.collateral,
        "occlusion": ev.occlusion,
    }


def geometry_signature(ev: StructuredEvidence) -> str:
    return sha256_json(geometry_projection(ev))


def tie_projection(ev: StructuredEvidence) -> dict:
    """Decision-relevant evidence compared to detect exact ties (U10).

    Contains operation type/target/source plus all six section values and the
    VLM judgment; excludes absolute pixel indices, global coordinates and
    operation ids.  Two arrangements with the same projection are
    indistinguishable to the decision policy.
    """
    out = {
        "operation_type": ev.identity.get("operation_type"),
        "target_object_id": ev.identity.get("target_object_id"),
        "source_object_id": ev.identity.get("source_object_id"),
        "vlm_status": ev.vlm_judgment.get("status", "not_called"),
        "vlm_judgment": ev.vlm_judgment.get("judgment"),
    }
    for sec in TIE_SECTIONS:
        out[sec] = getattr(ev, sec)
    return out


def tie_signature(ev: StructuredEvidence) -> str:
    return sha256_json(tie_projection(ev))


def with_vlm(ev: StructuredEvidence, vlm_ev: VLMEvidence, unresolved_reasons=()) -> StructuredEvidence:
    """Attach a VLM evidence record and recompute the tie signature."""
    new = replace(
        ev,
        vlm_judgment=vlm_ev.to_dict(),
        unresolved_reasons=tuple(unresolved_reasons),
    )
    return replace(new, tie_signature=tie_signature(new))


def with_identity_scope(ev: StructuredEvidence, op: PixelOperation) -> StructuredEvidence:
    """Store operation scope in the identity section for tie projection.

    Kept separate so the six evidence sections remain purely measurement
    based; the tie projection needs the target/source semantics.
    """
    ident = dict(ev.identity)
    ident["operation_type"] = op.operation_type
    ident["target_object_id"] = op.target_object_id
    ident["source_object_id"] = op.source_object_id
    new = replace(ev, identity=ident)
    new = replace(new, geometry_sha256=geometry_signature(new))
    return replace(new, tie_signature=tie_signature(new))


def with_occlusion_competition(ev: StructuredEvidence, info: dict) -> StructuredEvidence:
    """Record a lost same-pixel occlusion competition and refresh signatures.

    Called by the engine only for an accepted lower-z candidate that competes
    with an accepted higher-z candidate for the same pixel(s).  The decision
    then becomes ``reject`` with ``OCCLUSION_PRIORITY_LOST``.
    """
    occ = dict(ev.occlusion or {})
    flags = dict(occ.get("flags", {}) or {})
    flags["competition_lost"] = True
    occ["flags"] = flags
    occ["competition"] = info
    occ["status"] = "competition_lost"
    new = replace(ev, occlusion=occ)
    new = replace(new, geometry_sha256=geometry_signature(new))
    return replace(new, tie_signature=tie_signature(new))


def n_improved_sections(ev: StructuredEvidence) -> int:
    count = 0
    for sec in ("extent", "topology", "morphology", "identity"):
        if getattr(ev, sec).get("status") in ("improved", "consistent") and getattr(ev, sec).get("flags", {}).get(
            f"{'identity' if sec == 'identity' else sec}_improved", False
        ):
            count += 1
    return count
