"""Deterministic, CV-first acceptance rules for pixel revision.

Order of checks for every candidate:
  1. structural validity of the operation and post-state invariants;
  2. hard constraints (identity conflict, necessary-topology break, duplicate
     visible ownership, unacceptable collateral / orphaned references);
  3. add: explicit extent/identity/topology/morphology improvement, no
     contamination increase, no structural regression, and *not* merely a
     coverage/ink-area gain (candidate must be morphologically supported unless
     a width constraint is fixed);
  4. remove: reject as CORE_INTEGRITY_LOSS whenever removal harms target
     completeness or breaks declared topology; accept only when contamination
     strictly decreases and integrity is preserved;
  5. transfer: target gains, source loss acceptable (collateral), visible
     owner unique, pixel count conserved;
  6. ambiguity / insufficient evidence is surfaced as unresolved/alternatives
     by the engine, never silently accepted.

No arbitrary weighted total score is formed: every rule is a constraint or an
explicit set of names improvements/regressions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .schema import PixelOperation, StructuredEvidence


def dedupe(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class CvOutcome:
    status: str  # accept | reject | unresolved
    reason_codes: tuple[str, ...] = ()
    improvements: tuple[str, ...] = ()
    regressions: tuple[str, ...] = ()
    unresolved_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason_codes": list(self.reason_codes),
            "improvements": list(self.improvements),
            "regressions": list(self.regressions),
            "unresolved_reasons": list(self.unresolved_reasons),
        }


def _flags(ev: StructuredEvidence, section: str) -> dict:
    return getattr(ev, section).get("flags", {}) or {}


def _anchors(ev: StructuredEvidence) -> dict:
    return ev.cv_measurements.get("anchors", {}) or {}


def _has_anchor(ev: StructuredEvidence) -> bool:
    return any(bool(v) for v in _anchors(ev).values())


# ---------------------------------------------------------------------------
# hard constraints (evaluated before any accept rule)
# ---------------------------------------------------------------------------
INVALID_OPERATION_CODES = (
    "INVALID_OPERATION",
    "UNKNOWN_TARGET_OBJECT",
    "UNKNOWN_SOURCE_OBJECT",
    "SELF_TRANSFER",
    "PIXEL_OUT_OF_BOUNDS",
    "PIXELS_ALREADY_OWNED_BY_TARGET",
    "PIXEL_NOT_IN_TARGET_MASK",
    "PIXEL_NOT_IN_SOURCE_MASK",
)


def hard_constraint_codes(op: PixelOperation, applied, ev: StructuredEvidence) -> list[str]:
    """Hard-constraint codes derived from the post-state and evidence flags."""
    codes: list[str] = []
    after_codes = [v.get("code") for v in applied.state_violations]
    if applied.owner_conflict_px > 0 or "VISIBLE_OWNER_DUPLICATE" in after_codes:
        codes.append("VISIBLE_OWNER_CONFLICT")
    if "EMPTY_OBJECT_WITH_REFERENCES" in after_codes:
        codes.append("REFERENCES_ORPHANED")
    if after_codes:
        codes.append("STATE_INVALID_AFTER")
    idf = _flags(ev, "identity")
    if idf.get("identity_foreign_conflict"):
        codes.append("IDENTITY_FOREIGN")
    if idf.get("color_mismatch"):
        codes.append("IDENTITY_COLOR_MISMATCH")
    if _flags(ev, "topology").get("necessary_topology_broken"):
        codes.append("TOPOLOGY_VIOLATION")
    if _flags(ev, "collateral").get("any_unacceptable"):
        codes.append("COLLATERAL_UNACCEPTABLE")
        if op.operation_type == "transfer":
            codes.append("SOURCE_LOSS_UNACCEPTABLE")
    occf = (ev.occlusion or {}).get("flags", {}) or {}
    if occf.get("acquisition_occluded_by_higher_z"):
        codes.append("OCCLUDED_BY_HIGHER_Z")
    if occf.get("transfer_priority_violation"):
        codes.append("OCCLUDER_PRIORITY_VIOLATION")
    return list(dedupe(codes))


# ---------------------------------------------------------------------------
# shared helper: improvements / regressions for add-like (target gains) edits
# ---------------------------------------------------------------------------
def _target_gain_flags(ev: StructuredEvidence) -> tuple[list[str], list[str]]:
    ef = _flags(ev, "extent")
    tf = _flags(ev, "topology")
    mf = _flags(ev, "morphology")
    iff = _flags(ev, "identity")
    improvements: list[str] = []
    if ef.get("extent_improved"):
        improvements.append("extent")
    if tf.get("topology_improved"):
        improvements.append("topology")
    if mf.get("morphology_improved"):
        improvements.append("morphology")
    if iff.get("identity_improved"):
        improvements.append("identity")
    regressions: list[str] = []
    if ef.get("extent_worsened"):
        regressions.append("EXTENT_WORSENED")
    if tf.get("topology_worsened"):
        regressions.append("TOPOLOGY_WORSENED")
    if mf.get("morphology_worsened"):
        regressions.append("MORPHOLOGY_WORSENED")
    if iff.get("identity_conflict"):
        regressions.append("IDENTITY_CONFLICT")
    return improvements, regressions


def _coverage_only(ev: StructuredEvidence, improvements: list[str]) -> bool:
    """True when the only gain is ink coverage without morphological support.

    Even a coverage gain that also closes a support gap is rejected when the
    added pixels are unattached or have no observed-ink/width support: that is
    the operational meaning of "coverage alone is not sufficient".
    """
    ef = _flags(ev, "extent")
    mf = _flags(ev, "morphology")
    iff = _flags(ev, "identity")
    if not ef.get("extent_improved"):
        return False
    if mf.get("candidate_supported") or mf.get("width_range_fixed"):
        return False
    if iff.get("identity_improved"):
        return False
    return True


def _add_gain_reason_codes(ev: StructuredEvidence) -> list[str]:
    ef = _flags(ev, "extent")
    tf = _flags(ev, "topology")
    mf = _flags(ev, "morphology")
    iff = _flags(ev, "identity")
    codes: list[str] = []
    if ef.get("gap_count_decreased"):
        codes.append("GAP_REDUCED")
    if ef.get("gap_total_decreased"):
        codes.append("GAP_LENGTH_REDUCED")
    if ef.get("coverage_improved"):
        codes.append("INK_COVERAGE_IMPROVED")
    if ef.get("residual_decreased"):
        codes.append("RESIDUAL_REDUCED")
    if ev.topology.get("delta", {}).get("loops", 0) > 0:
        codes.append("CLOSED_LOOP_FORMED")
    if tf.get("topology_improved"):
        codes.append("TOPOLOGY_IMPROVED")
    if tf.get("fixed_violation_count", 0) > 0 or tf.get("improved_violation_count", 0) > 0:
        codes.append("DECLARED_TOPOLOGY_ADVANCED")
    if mf.get("morphology_improved"):
        codes.append("MORPHOLOGY_SUPPORTED")
    if iff.get("identity_improved"):
        codes.append("IDENTITY_IMPROVED")
    return codes


def _target_gain_reject_suffix(ev: StructuredEvidence, regressions: list[str]) -> list[str]:
    codes: list[str] = []
    if not regressions:
        return codes
    codes.append("STRUCTURAL_REGRESSION")
    codes.extend(regressions)
    return codes


# ---------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------
def _add_review(op: PixelOperation, ev: StructuredEvidence, hard: list[str]) -> CvOutcome:
    ef = _flags(ev, "extent")
    tf = _flags(ev, "topology")
    mf = _flags(ev, "morphology")
    cf = _flags(ev, "contamination")
    improvements, regressions = _target_gain_flags(ev)

    # invalid operation -> plain rejection (no evidence anchor exists)
    if any(code in hard for code in INVALID_OPERATION_CODES):
        return CvOutcome("reject", dedupe(hard), (), ())

    soft_extra: list[str] = []
    if cf.get("increased"):
        soft_extra.append("CONTAMINATION_INCREASED")
    if tf.get("topology_worsened"):
        soft_extra.append("TOPOLOGY_WORSENED")
    if mf.get("morphology_worsened"):
        soft_extra.append("MORPHOLOGY_WORSENED")
    if not improvements:
        soft_extra.append("NO_STRUCTURAL_IMPROVEMENT")

    if hard:
        return CvOutcome("reject", dedupe(list(hard) + soft_extra), tuple(improvements), tuple(regressions))

    if not _has_anchor(ev):
        return CvOutcome(
            "unresolved",
            ("INSUFFICIENT_EVIDENCE",),
            tuple(improvements),
            tuple(regressions),
            ("INSUFFICIENT_EVIDENCE",),
        )

    # coverage / ink-area gain without morphological support is not enough
    if _coverage_only(ev, improvements):
        reasons = ["COVERAGE_ONLY_NOT_SUFFICIENT", "CANDIDATE_MORPHOLOGY_UNSUPPORTED"]
        reasons += _target_gain_reject_suffix(ev, regressions)
        return CvOutcome("reject", dedupe(reasons), tuple(improvements), tuple(regressions))

    if cf.get("increased"):
        return CvOutcome(
            "reject",
            dedupe(["CONTAMINATION_INCREASED"] + soft_extra + _target_gain_reject_suffix(ev, regressions)),
            tuple(improvements),
            tuple(regressions),
        )

    if not improvements:
        reasons = ["NO_STRUCTURAL_IMPROVEMENT"] + _target_gain_reject_suffix(ev, regressions)
        return CvOutcome("reject", dedupe(reasons), tuple(improvements), tuple(regressions))

    if regressions:
        return CvOutcome(
            "reject",
            dedupe(_target_gain_reject_suffix(ev, regressions)),
            tuple(improvements),
            tuple(regressions),
        )

    ## accept
    reasons = ["ADD_ACCEPTED"] + _add_gain_reason_codes(ev)
    if not cf.get("increased"):
        reasons.append("CONTAMINATION_NOT_INCREASED")
    if (ev.occlusion or {}).get("flags", {}).get("add_respects_higher_z"):
        reasons.append("OCCLUSION_PRIORITY_RESPECTED")
    return CvOutcome("accept", dedupe(reasons), tuple(improvements), tuple(regressions))


# ---------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------
def _remove_review(op: PixelOperation, ev: StructuredEvidence, hard: list[str], spec) -> CvOutcome:
    ef = _flags(ev, "extent")
    tf = _flags(ev, "topology")
    mf = _flags(ev, "morphology")
    cf = _flags(ev, "contamination")
    iff = _flags(ev, "identity")

    if any(code in hard for code in INVALID_OPERATION_CODES):
        return CvOutcome("reject", dedupe(hard), (), ())

    if not _has_anchor(ev):
        return CvOutcome(
            "unresolved",
            ("INSUFFICIENT_EVIDENCE",),
            (),
            (),
            ("INSUFFICIENT_EVIDENCE",),
        )

    protected = set(spec.constraints.protected_pixels)
    protected_removed = sum(1 for p in op.pixel_indices if p in protected)
    min_extent = int(spec.constraints.min_extent_px)
    after_n = int(ev.extent.get("after", {}).get("n_pixels", 0))

    losses: list[str] = []
    if ef.get("coverage_decreased") or ef.get("residual_increased"):
        losses.append("EXTENT_LOSS")
    if ef.get("gap_count_increased") or ef.get("gap_total_increased"):
        losses.append("GAP_INTRODUCED")
    if tf.get("introduced_violation_count", 0) > 0:
        losses.append("REQUIRED_TOPOLOGY_BROKEN")
    if tf.get("topology_worsened"):
        losses.append("TOPOLOGY_WORSENED")
    if mf.get("width_range_broken") or mf.get("isolated_pixels_increased"):
        losses.append("MORPHOLOGY_WORSENED")
    if after_n < min_extent:
        losses.append("EXTENT_BELOW_MINIMUM")
    if protected_removed > 0:
        losses.append("PROTECTED_CORE_REMOVED")
    if iff.get("references_broken"):
        losses.append("REFERENCES_BROKEN")

    non_collateral_hard = [
        c
        for c in hard
        if c not in ("COLLATERAL_UNACCEPTABLE", "SOURCE_LOSS_UNACCEPTABLE")
    ]
    if non_collateral_hard:
        losses.extend(non_collateral_hard)

    if losses:
        return CvOutcome(
            "reject",
            dedupe(["CORE_INTEGRITY_LOSS"] + losses),
            (),
            tuple(dedupe(losses)),
        )

    if cf.get("decreased"):
        reasons = ["REMOVE_ACCEPTED", "CONTAMINATION_DECREASED", "TARGET_INTEGRITY_PRESERVED"]
        if tf.get("topology_improved"):
            reasons.append("TOPOLOGY_IMPROVED")
        if tf.get("fixed_violation_count", 0) > 0 or tf.get("improved_violation_count", 0) > 0:
            reasons.append("DECLARED_TOPOLOGY_ADVANCED")
        if ef.get("gap_count_decreased"):
            reasons.append("GAP_REDUCED")
        return CvOutcome("accept", dedupe(reasons), (), ())

    return CvOutcome(
        "reject",
        ("NO_CONTAMINATION_REDUCTION", "REMOVE_NOT_JUSTIFIED"),
        (),
        (),
    )


# ---------------------------------------------------------------------------
# transfer
# ---------------------------------------------------------------------------
def _transfer_review(op: PixelOperation, ev: StructuredEvidence, hard: list[str]) -> CvOutcome:
    cf = _flags(ev, "contamination")
    tf = _flags(ev, "topology")
    colf = _flags(ev, "collateral")
    coll = ev.collateral
    improvements, regressions = _target_gain_flags(ev)

    if any(code in hard for code in INVALID_OPERATION_CODES):
        return CvOutcome("reject", dedupe(hard), (), ())

    if not _has_anchor(ev):
        return CvOutcome(
            "unresolved",
            ("INSUFFICIENT_EVIDENCE",),
            tuple(improvements),
            tuple(regressions),
            ("INSUFFICIENT_EVIDENCE",),
        )

    collateral_reasons: list[str] = []
    for oid in sorted(coll.get("other_objects", {})):
        entry = coll["other_objects"][oid]
        for reason in entry.get("reasons", []):
            collateral_reasons.append(f"SOURCE_{reason}" if reason != "NO_LOSS" else reason)
    source_loss_acceptable = not bool(colf.get("any_unacceptable"))

    if tf.get("visible_ink_conserved") is False:
        return CvOutcome(
            "reject",
            ("PIXEL_CONSERVATION_VIOLATION",),
            tuple(improvements),
            tuple(regressions),
        )
    if not tf.get("owner_unique_after", False):
        return CvOutcome(
            "reject",
            ("VISIBLE_OWNER_CONFLICT",),
            tuple(improvements),
            tuple(regressions),
        )

    # collateral is evaluated before target-side gains: a target gain never
    # justifies an unacceptable loss to another object (U15).
    hard_non_collateral = [
        c
        for c in hard
        if c not in ("COLLATERAL_UNACCEPTABLE", "SOURCE_LOSS_UNACCEPTABLE")
    ]

    if not source_loss_acceptable:
        reasons = ["COLLATERAL_UNACCEPTABLE", "SOURCE_LOSS_UNACCEPTABLE"] + collateral_reasons
        reasons += [c for c in hard_non_collateral if c not in ("REFERENCES_ORPHANED", "STATE_INVALID_AFTER")]
        reasons += _target_gain_reject_suffix(ev, regressions)
        return CvOutcome("reject", dedupe(reasons), tuple(improvements), tuple(regressions))

    if hard_non_collateral:
        reasons = list(hard_non_collateral)
        if cf.get("increased"):
            reasons.append("CONTAMINATION_INCREASED")
        reasons += _target_gain_reject_suffix(ev, regressions)
        return CvOutcome("reject", dedupe(reasons), tuple(improvements), tuple(regressions))

    if _coverage_only(ev, improvements):
        reasons = ["COVERAGE_ONLY_NOT_SUFFICIENT", "CANDIDATE_MORPHOLOGY_UNSUPPORTED"]
        reasons += _target_gain_reject_suffix(ev, regressions)
        return CvOutcome("reject", dedupe(reasons), tuple(improvements), tuple(regressions))

    if cf.get("increased"):
        return CvOutcome(
            "reject",
            ("CONTAMINATION_INCREASED",),
            tuple(improvements),
            tuple(regressions),
        )

    if not improvements:
        return CvOutcome(
            "reject",
            dedupe(["TARGET_NO_STRUCTURAL_IMPROVEMENT"] + _target_gain_reject_suffix(ev, regressions)),
            tuple(improvements),
            tuple(regressions),
        )

    if regressions:
        return CvOutcome(
            "reject",
            dedupe(_target_gain_reject_suffix(ev, regressions)),
            tuple(improvements),
            tuple(regressions),
        )

    reasons = [
        "TRANSFER_ACCEPTED",
        "PIXEL_CONSERVED",
        "VISIBLE_OWNER_UNIQUE",
        "SOURCE_LOSS_ACCEPTABLE",
        "COLLATERAL_ASSESSED",
    ] + _add_gain_reason_codes(ev)
    if not cf.get("increased"):
        reasons.append("CONTAMINATION_NOT_INCREASED")
    if (ev.occlusion or {}).get("flags", {}).get("transfer_occluded_to_occluder"):
        reasons.append("OCCLUDED_TO_OCCLUDER_TRANSFER")
    return CvOutcome("accept", dedupe(reasons), tuple(improvements), tuple(regressions))


# ---------------------------------------------------------------------------
# public CV review
# ---------------------------------------------------------------------------
def cv_review(op: PixelOperation, ev: StructuredEvidence, hard_codes, spec) -> CvOutcome:
    hard = list(hard_codes)
    if op.operation_type == "add":
        return _add_review(op, ev, hard)
    if op.operation_type == "remove":
        out = _remove_review(op, ev, hard, spec)
        # "removal exposes a lower object" is neutral evidence: it never
        # accepts a removal by itself, but it is always recorded in the codes.
        if (ev.occlusion or {}).get("flags", {}).get("exposes_lower_object"):
            out = CvOutcome(
                out.status,
                dedupe(list(out.reason_codes) + ["EXPOSES_LOWER_OBJECT"]),
                out.improvements,
                out.regressions,
                out.unresolved_reasons,
            )
        return out
    if op.operation_type == "transfer":
        return _transfer_review(op, ev, hard)
    # schema prevents this, but keep a defensive branch
    return CvOutcome("reject", ("UNKNOWN_OPERATION_TYPE",))


# ---------------------------------------------------------------------------
# VLM combination (VLM can veto or confirm, never silently accept on failure)
# ---------------------------------------------------------------------------
VLM_VETO_SECTIONS = ("extent", "topology", "morphology")


def combine_vlm(cv: CvOutcome, ev: StructuredEvidence, config) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Return (final_status, reason_codes, unresolved_reasons).

    Failure modes (parse_error / timeout / error / unclear) never produce an
    accept when the VLM audit was required.  A clear, usable judgment can
    confirm a CV accept or veto it; it cannot overturn a hard CV rejection.
    """
    v = ev.vlm_judgment or {}
    status = v.get("status", "not_called")
    if status == "not_called":
        return cv.status, cv.reason_codes, cv.unresolved_reasons

    if status in ("parse_error", "timeout", "error"):
        code = "VLM_" + status.upper()
        if cv.status in ("accept", "revise"):
            reasons = dedupe(["VLM_REQUIRED_UNRESOLVED", code])
            return "unresolved", reasons, dedupe([code, "VLM_REQUIRED_UNRESOLVED"])
        return cv.status, dedupe(list(cv.reason_codes) + [code]), cv.unresolved_reasons

    if status == "unclear":
        if cv.status in ("accept", "revise"):
            reasons = dedupe(["VLM_UNCLEAR", "VLM_REQUIRED_UNRESOLVED"])
            return "unresolved", reasons, dedupe(["VLM_UNCLEAR"])
        return cv.status, dedupe(list(cv.reason_codes) + ["VLM_UNCLEAR"]), cv.unresolved_reasons

    if status != "ok" or not isinstance(v.get("judgment"), dict):
        if cv.status in ("accept", "revise"):
            return "unresolved", ("VLM_REQUIRED_UNRESOLVED", "VLM_INVALID_STATE"), ("VLM_INVALID_STATE",)
        return cv.status, dedupe(list(cv.reason_codes) + ["VLM_INVALID_STATE"]), cv.unresolved_reasons

    j = v["judgment"]
    confidence = float(j.get("confidence", 0.0))
    if confidence < float(config.vlm_min_confidence) and cv.status in ("accept", "revise"):
        return "unresolved", ("VLM_LOW_CONFIDENCE",), ("VLM_LOW_CONFIDENCE",)

    veto: list[str] = []
    if j.get("identity") in ("foreign", "mixed"):
        veto.append("VLM_IDENTITY_FOREIGN")
    if j.get("collateral") == "unacceptable":
        veto.append("VLM_COLLATERAL_UNACCEPTABLE")
    if j.get("contamination") == "increased":
        veto.append("VLM_CONTAMINATION_INCREASED")
    if j.get("preferred_candidate") == "before":
        veto.append("VLM_PREFERS_BEFORE")
    for sec in VLM_VETO_SECTIONS:
        if j.get(sec) == "worse":
            veto.append(f"VLM_{sec.upper()}_WORSE")
    if veto and cv.status in ("accept", "revise"):
        return "reject", dedupe(veto + ["VLM_VETO"]), ()

    if cv.status == "accept":
        if j.get("preferred_candidate") == "tie":
            return "unresolved", ("VLM_TIE",), ("VLM_TIE",)
        if j.get("preferred_candidate") == "after":
            return "accept", dedupe(list(cv.reason_codes) + ["VLM_SUPPORTS_ACCEPT", "VLM_PREFERRED_AFTER"]), ()
        return "unresolved", ("VLM_PREFERRED_UNSURE",), ("VLM_PREFERRED_UNSURE",)

    # CV reject / unresolved: VLM is recorded but does not override it
    return cv.status, dedupe(list(cv.reason_codes) + ["VLM_REVIEWED_NOT_OVERRIDING"]), cv.unresolved_reasons
