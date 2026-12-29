"""Canonical synthetic scenarios for U01–U16 and the extra rule tests.

Each builder returns a :class:`Scenario` (context + proposals + config +
optional fake VLM client).  The same builders feed the unit tests and the
evidence-artifact script ``e0/make_evidence.py``.

All images are tiny synthetic RGB canvases (white background, coloured 1-px
ink).  Masks / support masks / foreign masks are explicit; observed ink is the
union of drawn ink.  No real figure, model, or GT file is used.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .schema import ObjectConstraints, ObjectSpec, PixelOperation, RevisionConfig
from .state import RevisionContext
from .vlm import FakeVlmClient


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def hline(y: int, x0: int, x1: int) -> list[tuple[int, int]]:
    return [(y, x) for x in range(x0, x1 + 1)]


def vline(x: int, y0: int, y1: int) -> list[tuple[int, int]]:
    return [(y, x) for y in range(y0, y1 + 1)]


def pts_mask(shape, points) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    for y, x in points:
        m[y, x] = True
    return m


@dataclass
class Scenario:
    unit_id: str
    title: str
    case_id: str
    context: RevisionContext
    proposals: list[PixelOperation] = field(default_factory=list)
    config: RevisionConfig = field(default_factory=RevisionConfig)
    vlm_client: Any = None
    proposer: Any = None
    notes: tuple[str, ...] = ()
    expectation: str = ""


def _build_context(
    case_id: str,
    shape: tuple[int, int],
    layers: list[dict],
    foreign: dict[str, dict] | None = None,
) -> RevisionContext:
    """Compose a synthetic RGB context from layer point lists.

    layer = {"spec": ObjectSpec, "mask": pts, "support": pts|None,
             "ink": pts|None (default mask ∪ support)}
    foreign = {class: {"points": pts, "color": (r, g, b)}}
    """
    h, w = shape
    image = np.full((h, w, 3), 255, dtype=np.uint8)
    drawn = np.zeros(shape, dtype=bool)
    masks: dict[str, np.ndarray] = {}
    specs: dict[str, ObjectSpec] = {}
    supports: dict[str, np.ndarray] = {}
    for layer in layers:
        spec: ObjectSpec = layer["spec"]
        oid = spec.object_id
        mask_pts = list(layer["mask"])
        masks[oid] = pts_mask(shape, mask_pts)
        specs[oid] = spec
        support_pts = layer.get("support")
        if support_pts is not None:
            supports[oid] = pts_mask(shape, support_pts)
        ink_pts = layer.get("ink")
        if ink_pts is None:
            ink_set = set(mask_pts)
            if support_pts is not None:
                ink_set |= set(support_pts)
            ink_pts = sorted(ink_set)
        color = layer.get("ink_color") or spec.color_rgb or (40, 40, 40)
        for y, x in ink_pts:
            image[y, x] = np.asarray(color, dtype=np.uint8)
            drawn[y, x] = True
    foreign_masks: dict[str, np.ndarray] = {}
    for name in sorted(foreign or {}):
        f = foreign[name]
        fm = pts_mask(shape, f["points"])
        foreign_masks[str(name)] = fm
        color = f.get("color", (140, 140, 140))
        for y, x in f["points"]:
            image[y, x] = np.asarray(color, dtype=np.uint8)
            drawn[y, x] = True
    return RevisionContext(
        case_id=case_id,
        shape=shape,
        masks=masks,
        specs=specs,
        foreign_masks=foreign_masks,
        support_masks=supports,
        observed_ink_mask=drawn.copy(),
        image=image,
    )


def _constraints(**kw) -> ObjectConstraints:
    return ObjectConstraints(**kw)


def _vlm_json(**overrides) -> str:
    payload = {
        "extent": "improved",
        "identity": "target",
        "topology": "improved",
        "morphology": "improved",
        "contamination": "unchanged",
        "collateral": "none",
        "preferred_candidate": "after",
        "fault_types": [],
        "confidence": 0.9,
        "reason": "the after mask restores the missing segment without adding foreign ink",
    }
    payload.update(overrides)
    return json.dumps(payload, ensure_ascii=False)


# ---------------------------------------------------------------------------
# U01 — add missing ink accepted
# ---------------------------------------------------------------------------
def build_u01(case_id: str = "U01", config: RevisionConfig | None = None) -> Scenario:
    shape = (24, 32)
    full = hline(10, 4, 23)               # 20 px
    gap = [(10, x) for x in (12, 13, 14)]
    mask_pts = [p for p in full if p not in set(gap)]
    spec = ObjectSpec(
        "curve_a",
        kind="data_curve",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    ctx = _build_context(
        case_id,
        shape,
        [{"spec": spec, "mask": mask_pts, "support": full}],
    )
    op = PixelOperation.from_pixels(
        "u01-add-gap",
        "add",
        "curve_a",
        gap,
        granularity="gap_fragment",
        proposal_source="residual",
        proposal_evidence=("synthetic: deleted solid-line segment",),
    )
    return Scenario(
        unit_id="U01",
        title="add missing ink accepted (gap reduced)",
        case_id=case_id,
        context=ctx,
        proposals=[op],
        config=config or RevisionConfig(),
        expectation="accept; gap_count 1->0, gap length 3->0, components 2->1, endpoints 4->2",
    )


# ---------------------------------------------------------------------------
# U02 — blank-area add rejected
# ---------------------------------------------------------------------------
def build_u02() -> Scenario:
    shape = (24, 40)
    line = hline(8, 3, 18)
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    ctx = _build_context("U02", shape, [{"spec": spec, "mask": line, "support": line}])
    blank = [(17, 30), (17, 31), (17, 32)]
    op = PixelOperation.from_pixels(
        "u02-add-blank", "add", "curve_a", blank, granularity="gap_fragment", proposal_source="residual"
    )
    return Scenario(
        unit_id="U02",
        title="add pixels in far blank area rejected",
        case_id="U02",
        context=ctx,
        proposals=[op],
        expectation="reject; coverage unchanged, components 1->3, isolated/unobserved candidate",
    )


# ---------------------------------------------------------------------------
# U03 — same-colour legend add rejected / contamination
# ---------------------------------------------------------------------------
def build_u03() -> Scenario:
    shape = (24, 44)
    curve = hline(6, 3, 20)
    legend = hline(15, 24, 29)
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    ctx = _build_context(
        "U03",
        shape,
        [{"spec": spec, "mask": curve, "support": curve}],
        foreign={"legend": {"points": legend, "color": (20, 60, 200)}},
    )
    op = PixelOperation.from_pixels(
        "u03-add-legend",
        "add",
        "curve_a",
        legend,
        granularity="connected_component",
        proposal_source="residual",
    )
    return Scenario(
        unit_id="U03",
        title="adding same-colour legend short line rejected as foreign/contamination",
        case_id="U03",
        context=ctx,
        proposals=[op],
        expectation="reject; contamination 0->6 (legend), IDENTITY_FOREIGN",
    )


# ---------------------------------------------------------------------------
# U04 — remove correct core rejected, pixels retained
# ---------------------------------------------------------------------------
def build_u04() -> Scenario:
    shape = (24, 32)
    line = hline(10, 2, 25)
    core = [(10, 12), (10, 13), (10, 14)]
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
            protected_pixels=tuple(core),
        ),
    )
    ctx = _build_context("U04", shape, [{"spec": spec, "mask": line, "support": line}])
    op = PixelOperation.from_pixels(
        "u04-remove-core", "remove", "curve_a", core, granularity="gap_fragment", proposal_source="contamination"
    )
    return Scenario(
        unit_id="U04",
        title="removing correct solid-line core rejected and pixels retained",
        case_id="U04",
        context=ctx,
        proposals=[op],
        expectation="reject CORE_INTEGRITY_LOSS; coverage 1.0->0.875, gap 0->1, state unchanged",
    )


# ---------------------------------------------------------------------------
# U05 — remove wrongly included legend accepted
# ---------------------------------------------------------------------------
def build_u05() -> Scenario:
    shape = (24, 44)
    true_curve = hline(8, 3, 24)          # 22 px
    legend = hline(8, 26, 31)             # 6 px, 1-px gap at x=25 before removal
    mask_pts = true_curve + legend
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    ctx = _build_context(
        "U05",
        shape,
        [{"spec": spec, "mask": mask_pts, "support": true_curve}],
        foreign={"legend": {"points": legend, "color": (20, 60, 200)}},
    )
    op = PixelOperation.from_pixels(
        "u05-remove-legend", "remove", "curve_a", legend, granularity="connected_component", proposal_source="contamination"
    )
    return Scenario(
        unit_id="U05",
        title="removing erroneously included legend accepted",
        case_id="U05",
        context=ctx,
        proposals=[op],
        expectation="accept REMOVE_ACCEPTED; contamination 6->0, components 2->1, coverage stays 1.0",
    )


# ---------------------------------------------------------------------------
# U06 — transfer contested segment to the correct owner
# ---------------------------------------------------------------------------
def build_u06() -> Scenario:
    shape = (24, 36)
    # target B: horizontal line y=6, x=3..14 with gap at x=8,9
    b_full = hline(6, 3, 14)
    p = [(6, 8), (6, 9)]
    b_mask = [q for q in b_full if q not in set(p)]
    # source A: vertical x=8 y=6..20 plus hook pixel (6,9); P are its top two
    a_mask = vline(8, 6, 20) + [(6, 9)]
    a_support = vline(8, 7, 20)
    spec_a = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    spec_b = ObjectSpec(
        "curve_b",
        references=("traj:B",),
        color_rgb=(210, 70, 20),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    ctx = _build_context(
        "U06",
        shape,
        [
            {"spec": spec_a, "mask": a_mask, "support": a_support},
            {"spec": spec_b, "mask": b_mask, "support": b_full},
        ],
    )
    op = PixelOperation.from_pixels(
        "u06-transfer-to-b",
        "transfer",
        "curve_b",
        p,
        source_object_id="curve_a",
        granularity="gap_fragment",
        proposal_source="branch",
        proposal_evidence=("synthetic: contested segment belongs to B; A has an extra hook",),
    )
    return Scenario(
        unit_id="U06",
        title="transfer contested segment to correct owner",
        case_id="U06",
        context=ctx,
        proposals=[op],
        expectation="accept TRANSFER_ACCEPTED; B gap 1->0, A loses 2 px hook without integrity loss, total conserved",
    )


# ---------------------------------------------------------------------------
# U07 — shared stroke: one visible owner, multiple data references
# ---------------------------------------------------------------------------
def build_u07() -> Scenario:
    shape = (24, 32)
    full = hline(10, 2, 19)               # 18 px
    gap = [(10, 10), (10, 11)]
    mask_pts = [q for q in full if q not in set(gap)]
    spec = ObjectSpec(
        "stroke_shared",
        kind="data_curve",
        primitive_id="primitive_shared",
        references=("traj:A", "traj:B"),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    ctx = _build_context("U07", shape, [{"spec": spec, "mask": mask_pts, "support": full}])
    op = PixelOperation.from_pixels(
        "u07-add-shared-gap", "add", "stroke_shared", gap, granularity="gap_fragment", proposal_source="residual"
    )
    return Scenario(
        unit_id="U07",
        title="shared stroke supports multiple data trajectories (owner unique, references kept)",
        case_id="U07",
        context=ctx,
        proposals=[op],
        expectation="accept; primitive_shared owns pixels once; references (traj:A, traj:B) preserved; 18 visible px not 36",
    )


# ---------------------------------------------------------------------------
# U08 — candidate loop closure accepted
# ---------------------------------------------------------------------------
def build_u08() -> Scenario:
    shape = (26, 34)
    top = hline(5, 5, 22)
    bottom = hline(15, 5, 22)
    left = vline(5, 5, 15)
    right = vline(22, 5, 15)
    full = sorted(set(top + bottom + left + right))
    gap = [(5, 12), (5, 13)]
    mask_pts = [q for q in full if q not in set(gap)]
    spec = ObjectSpec(
        "loop_a",
        references=("traj:L",),
        color_rgb=(20, 120, 80),
        constraints=_constraints(
            required_components=1,
            required_closed_loops=1,
            required_endpoints=0,
            max_branch_points=0,
            min_extent_px=20,
        ),
    )
    ctx = _build_context("U08", shape, [{"spec": spec, "mask": mask_pts, "support": full}])
    op = PixelOperation.from_pixels(
        "u08-add-closes-loop", "add", "loop_a", gap, granularity="gap_fragment", proposal_source="residual"
    )
    return Scenario(
        unit_id="U08",
        title="candidate loop closure fills the correct gap",
        case_id="U08",
        context=ctx,
        proposals=[op],
        expectation="accept; closed loops 0->1, endpoints 2->0, required loop satisfied",
    )


# ---------------------------------------------------------------------------
# U09 — wrong loop / extra branch rejected
# ---------------------------------------------------------------------------
def build_u09() -> Scenario:
    shape = (24, 34)
    line = hline(10, 3, 20)
    # a chord two rows above the line, attached at both ends -> loop + 2 T junctions
    chord = [(9, 8), (8, 8), (8, 9), (8, 10), (8, 11), (8, 12), (8, 13), (8, 14), (9, 14)]
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    ctx = _build_context("U09", shape, [{"spec": spec, "mask": line, "support": line}])
    op = PixelOperation.from_pixels(
        "u09-add-chord", "add", "curve_a", chord, granularity="gap_fragment", proposal_source="branch"
    )
    return Scenario(
        unit_id="U09",
        title="adding pixels that create a wrong loop / extra branches rejected",
        case_id="U09",
        context=ctx,
        proposals=[op],
        expectation="reject TOPOLOGY_VIOLATION; loops 0->1 (max 0), junctions 0->2 (max 0)",
    )


# ---------------------------------------------------------------------------
# U10 — exact tie -> alternatives
# ---------------------------------------------------------------------------
def build_u10() -> Scenario:
    shape = (26, 34)
    full = hline(10, 2, 13)               # 12 px
    gaps = {(10, 5), (10, 10)}
    mask_pts = [q for q in full if q not in gaps]
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=6,
        ),
    )
    ctx = _build_context("U10", shape, [{"spec": spec, "mask": mask_pts, "support": full}])
    op_left = PixelOperation.from_pixels(
        "u10-fill-left", "add", "curve_a", [(10, 5)], granularity="single_pixel", proposal_source="residual"
    )
    op_right = PixelOperation.from_pixels(
        "u10-fill-right", "add", "curve_a", [(10, 10)], granularity="single_pixel", proposal_source="residual"
    )
    return Scenario(
        unit_id="U10",
        title="two symmetric fillings with identical evidence -> alternatives, no forced choice",
        case_id="U10",
        context=ctx,
        proposals=[op_left, op_right],
        expectation="both CV-accept with equal tie signature -> status alternatives, state unchanged",
    )


# ---------------------------------------------------------------------------
# U12 — colour channel swap, geometry stable, colour semantics config-driven
# ---------------------------------------------------------------------------
def build_u12(case_id: str = "U12") -> Scenario:
    sc = build_u01(case_id=case_id, config=RevisionConfig(color_semantics="use", channel_order="rgb"))
    return Scenario(
        unit_id="U12",
        title="swap image colour channels without changing geometry; colour semantics by config",
        case_id=case_id,
        context=sc.context,
        proposals=sc.proposals,
        config=sc.config,
        expectation="geometry signature identical; channel_order='bgr' restores colour evidence; rgb+use on swapped image flags colour mismatch",
    )


def swapped_channel_context(context: RevisionContext) -> RevisionContext:
    """Return a copy of context with RGB channels reversed (geometry unchanged)."""
    swapped = context.copy()
    if context.image is None:
        raise ValueError("context has no image to swap")
    swapped.image = context.image[..., ::-1].copy()
    return swapped


# ---------------------------------------------------------------------------
# U13 / U14 — VLM parse error / unclear
# ---------------------------------------------------------------------------
def build_u13() -> Scenario:
    sc = build_u01(case_id="U13")
    client = FakeVlmClient(
        response_text="Looks good to me: the after panel closes the gap nicely, so accept it.",
        response_id="stub-u13-001",
    )
    return Scenario(
        unit_id="U13",
        title="VLM returns unparsable text -> parse error recorded, no fabricated judgment, no accept",
        case_id="U13",
        context=sc.context,
        proposals=sc.proposals,
        config=RevisionConfig(vlm_mode="always"),
        vlm_client=client,
        expectation="CV would accept, but VLM parse_error -> unresolved; judgment=None; raw text retained",
    )


def build_u14() -> Scenario:
    sc = build_u01(case_id="U14")
    text = _vlm_json(
        extent="unclear",
        identity="target",
        topology="unclear",
        morphology="unchanged",
        contamination="unchanged",
        collateral="none",
        preferred_candidate="unclear",
        fault_types=["vlm_uncertain"],
        confidence=0.4,
        reason="gap is small; overlay contrast is insufficient to decide",
    )
    client = FakeVlmClient(response_text=text, response_id="stub-u14-001")
    return Scenario(
        unit_id="U14",
        title="VLM returns unclear -> unresolved, no auto-accept, no retry into a definite answer",
        case_id="U14",
        context=sc.context,
        proposals=sc.proposals,
        config=RevisionConfig(vlm_mode="always"),
        vlm_client=client,
        expectation="CV would accept, VLM unclear -> unresolved; VLM_UNCLEAR; state unchanged; exactly 1 VLM call",
    )


# ---------------------------------------------------------------------------
# U15 — collateral: operation affects another curve
# ---------------------------------------------------------------------------
def build_u15() -> Scenario:
    shape = (24, 40)
    a_full = hline(6, 2, 13)               # 12 px
    p = [(6, 6), (6, 7), (6, 8)]           # owned by B (a small curve) and exactly fills A's gap
    a_mask = [q for q in a_full if q not in set(p)]
    b_mask = list(p)
    spec_a = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    spec_b = ObjectSpec(
        "curve_b",
        references=("traj:B",),
        color_rgb=(210, 70, 20),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=2,
        ),
    )
    ctx = _build_context(
        "U15",
        shape,
        [
            {"spec": spec_a, "mask": a_mask, "support": a_full},
            {"spec": spec_b, "mask": b_mask, "support": b_mask},
        ],
    )
    op = PixelOperation.from_pixels(
        "u15-transfer-from-b",
        "transfer",
        "curve_a",
        p,
        source_object_id="curve_b",
        granularity="gap_fragment",
        proposal_source="branch",
    )
    return Scenario(
        unit_id="U15",
        title="transfer would destroy a different curve: collateral computed and blocks decision",
        case_id="U15",
        context=ctx,
        proposals=[op],
        expectation="target A would gain, but collateral curve_b loses 3/3 px and breaks topology -> reject COLLATERAL_UNACCEPTABLE",
    )


# ---------------------------------------------------------------------------
# U16 — combined add + remove + transfer, pixel-conserved, unique owners
# ---------------------------------------------------------------------------
def build_u16(case_id: str = "U16", config: RevisionConfig | None = None) -> Scenario:
    shape = (30, 44)
    # --- region 1: A with a gap (add) ---
    a_full = hline(5, 2, 17)               # 16 px
    p_add = [(5, 8), (5, 9), (5, 10)]
    a_mask = [q for q in a_full if q not in set(p_add)]
    spec_a = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    # --- region 2: D with wrongly included legend strip (remove) ---
    d_curve = hline(13, 3, 22)             # 20 px
    d_legend = hline(13, 24, 28)           # 5 px, gap at x=23
    d_mask = d_curve + d_legend
    spec_d = ObjectSpec(
        "curve_d",
        references=("traj:D",),
        color_rgb=(30, 130, 70),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    # --- region 3: B target and S source with contested segment (transfer) ---
    b_full = hline(21, 24, 35)             # 12 px
    p_tr = [(21, 29), (21, 30)]
    b_mask = [q for q in b_full if q not in set(p_tr)]
    s_mask = vline(29, 21, 29) + [(21, 30)]  # vertical x=29 y=21..29 + hook (21,30): 10 px
    s_support = vline(29, 22, 29)            # 8 px
    spec_b = ObjectSpec(
        "curve_b",
        primitive_id="primitive_B",
        references=("traj:B1", "traj:B2"),
        color_rgb=(210, 70, 20),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    spec_s = ObjectSpec(
        "curve_s",
        references=("traj:S",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=4,
        ),
    )
    ctx = _build_context(
        case_id,
        shape,
        [
            {"spec": spec_a, "mask": a_mask, "support": a_full},
            {"spec": spec_d, "mask": d_mask, "support": d_curve},
            {"spec": spec_b, "mask": b_mask, "support": b_full},
            {"spec": spec_s, "mask": s_mask, "support": s_support},
        ],
        foreign={"legend": {"points": d_legend, "color": (20, 60, 200)}},
    )
    op_add = PixelOperation.from_pixels(
        "u16-add-gap-a", "add", "curve_a", p_add, granularity="gap_fragment", proposal_source="residual"
    )
    op_remove = PixelOperation.from_pixels(
        "u16-remove-legend-d", "remove", "curve_d", d_legend, granularity="connected_component", proposal_source="contamination"
    )
    op_transfer = PixelOperation.from_pixels(
        "u16-transfer-s-to-b",
        "transfer",
        "curve_b",
        p_tr,
        source_object_id="curve_s",
        granularity="gap_fragment",
        proposal_source="branch",
    )
    return Scenario(
        unit_id="U16",
        title="combined add + remove + transfer: pixels conserved, owners unique",
        case_id=case_id,
        context=ctx,
        proposals=[op_add, op_remove, op_transfer],
        config=config or RevisionConfig(max_ops_per_iteration=3),
        expectation="all 3 accepted in one round; n_before 58, +3 add, -5 remove, 2 transferred -> 56; owner map unique; refs preserved",
    )


# ---------------------------------------------------------------------------
# U17–U24 — E0 v1.1 occlusion priority / object logic (all synthetic, CV-only)
# ---------------------------------------------------------------------------
def build_u17(case_id: str = "U17", config: RevisionConfig | None = None) -> Scenario:
    """Low-z add of gap pixels that are all covered by a higher-z opaque patch."""
    shape = (26, 40)
    full = hline(12, 3, 20)                 # 18 px
    gap = [(12, 10), (12, 11), (12, 12)]
    mask_pts = [p for p in full if p not in set(gap)]
    spec_low = ObjectSpec(
        "curve_low",
        kind="data_curve",
        references=("traj:L",),
        color_rgb=(20, 60, 200),
        z_order=1,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    # opaque 3x3 patch over the gap; it has NO support mask (owner mask only)
    patch = [(y, x) for y in (11, 12, 13) for x in (10, 11, 12)]
    spec_high = ObjectSpec(
        "patch_high",
        kind="overlay_patch",
        references=("ann:patch",),
        color_rgb=(120, 120, 120),
        z_order=2,
        constraints=_constraints(min_extent_px=4),
    )
    ctx = _build_context(
        case_id,
        shape,
        [
            {"spec": spec_low, "mask": mask_pts, "support": full},
            {"spec": spec_high, "mask": patch},           # no support mask: mask still occludes
        ],
    )
    op = PixelOperation.from_pixels(
        "u17-add-occluded-gap",
        "add",
        "curve_low",
        gap,
        granularity="gap_fragment",
        proposal_source="residual",
        proposal_evidence=("synthetic: gap is fully hidden behind the z=2 opaque patch",),
    )
    return Scenario(
        unit_id="U17",
        title="low-z add blocked by higher-z owner mask (no support needed)",
        case_id=case_id,
        context=ctx,
        proposals=[op],
        config=config or RevisionConfig(),
        expectation="reject OCCLUDED_BY_HIGHER_Z even though coverage would become 1.0; occluded_gap_px=3, visible_gap_px=0; state unchanged",
    )


def build_u18(case_id: str = "U18", config: RevisionConfig | None = None) -> Scenario:
    """Controlled U17: same target/candidate, but the higher-z patch is elsewhere."""
    shape = (26, 40)
    full = hline(12, 3, 20)
    gap = [(12, 10), (12, 11), (12, 12)]
    mask_pts = [p for p in full if p not in set(gap)]
    spec_low = ObjectSpec(
        "curve_low",
        kind="data_curve",
        references=("traj:L",),
        color_rgb=(20, 60, 200),
        z_order=1,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    patch = [(y, x) for y in (3, 4, 5) for x in (10, 11, 12)]   # moved away from y=12
    spec_high = ObjectSpec(
        "patch_high",
        kind="overlay_patch",
        references=("ann:patch",),
        color_rgb=(120, 120, 120),
        z_order=2,
        constraints=_constraints(min_extent_px=4),
    )
    ctx = _build_context(
        case_id,
        shape,
        [
            {"spec": spec_low, "mask": mask_pts, "support": full},
            {"spec": spec_high, "mask": patch},
        ],
    )
    op = PixelOperation.from_pixels(
        "u18-add-visible-gap",
        "add",
        "curve_low",
        gap,
        granularity="gap_fragment",
        proposal_source="residual",
        proposal_evidence=("synthetic: same gap, but the higher-z patch does not cover it",),
    )
    return Scenario(
        unit_id="U18",
        title="controlled: same low-z add accepted when the gap is not occluded",
        case_id=case_id,
        context=ctx,
        proposals=[op],
        config=config or RevisionConfig(),
        expectation="accept ADD_ACCEPTED + OCCLUSION_PRIORITY_RESPECTED; candidate occluded px=0; gap 1->0; higher-z patch unchanged",
    )


def _u06_like_context(case_id: str, *, source_z: int, target_z: int):
    """U06 geometry with configurable source/target z_order (U19/U20)."""
    shape = (24, 36)
    b_full = hline(6, 3, 14)
    p = [(6, 8), (6, 9)]
    b_mask = [q for q in b_full if q not in set(p)]
    a_mask = vline(8, 6, 20) + [(6, 9)]
    a_support = vline(8, 7, 20)
    spec_a = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        z_order=source_z,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    spec_b = ObjectSpec(
        "curve_b",
        references=("traj:B",),
        color_rgb=(210, 70, 20),
        z_order=target_z,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    ctx = _build_context(
        case_id,
        shape,
        [
            {"spec": spec_a, "mask": a_mask, "support": a_support},
            {"spec": spec_b, "mask": b_mask, "support": b_full},
        ],
    )
    return ctx, p


def build_u19(case_id: str = "U19", config: RevisionConfig | None = None) -> Scenario:
    """Transfer from the occluder (z=2) to the occluded target (z=1) is rejected."""
    ctx, p = _u06_like_context(case_id, source_z=2, target_z=1)
    op = PixelOperation.from_pixels(
        "u19-transfer-from-occluder",
        "transfer",
        "curve_b",
        p,
        source_object_id="curve_a",
        granularity="gap_fragment",
        proposal_source="branch",
        proposal_evidence=("synthetic: same contested segment as U06 but source is the occluder",),
    )
    return Scenario(
        unit_id="U19",
        title="occluder (z=2) -> occluded target (z=1) transfer rejected by priority",
        case_id=case_id,
        context=ctx,
        proposals=[op],
        config=config or RevisionConfig(),
        expectation="reject OCCLUDER_PRIORITY_VIOLATION even though target gap would close and source collateral is acceptable; state unchanged",
    )


def build_u20(case_id: str = "U20", config: RevisionConfig | None = None) -> Scenario:
    """Transfer from the occluded source (z=1) to its occluder target (z=2) is allowed."""
    ctx, p = _u06_like_context(case_id, source_z=1, target_z=2)
    op = PixelOperation.from_pixels(
        "u20-transfer-to-occluder",
        "transfer",
        "curve_b",
        p,
        source_object_id="curve_a",
        granularity="gap_fragment",
        proposal_source="branch",
        proposal_evidence=("synthetic: occluded curve hands the contested hook to its occluder",),
    )
    return Scenario(
        unit_id="U20",
        title="occluded source (z=1) -> occluder target (z=2) transfer accepted",
        case_id=case_id,
        context=ctx,
        proposals=[op],
        config=config or RevisionConfig(),
        expectation="accept TRANSFER_ACCEPTED + OCCLUDED_TO_OCCLUDER_TRANSFER; target gap closes, source hook loss acceptable, pixels conserved",
    )


def build_u21(case_id: str = "U21", config: RevisionConfig | None = None, *, swap_z: bool = False) -> Scenario:
    """Two accepted adds compete for the same crossing pixel; higher z wins.

    No support masks are declared; both curves have a one-pixel gap at the
    crossing (10, 12) and P is drawn ink.  The vertical candidate gets the
    better user priority (0 vs 1) to show that z is evaluated before priority.
    """
    shape = (25, 36)
    p = (10, 12)
    h_full = hline(10, 4, 22)               # 19 px horizontal
    v_full = vline(12, 3, 21)               # 19 px vertical
    h_mask = [q for q in h_full if q != p]
    v_mask = [q for q in v_full if q != p]
    z_h = 1 if swap_z else 2
    z_v = 2 if swap_z else 1
    spec_h = ObjectSpec(
        "curve_h",
        references=("traj:H",),
        color_rgb=(20, 60, 200),
        z_order=z_h,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    spec_v = ObjectSpec(
        "curve_v",
        references=("traj:V",),
        color_rgb=(210, 70, 20),
        z_order=z_v,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    ctx = _build_context(
        case_id,
        shape,
        [
            {"spec": spec_h, "mask": h_mask, "ink": h_mask + [p]},
            {"spec": spec_v, "mask": v_mask, "ink": v_mask + [p]},
        ],
    )
    op_h = PixelOperation.from_pixels(
        "u21-add-horizontal",
        "add",
        "curve_h",
        [p],
        granularity="single_pixel",
        proposal_source="residual",
        priority=1,                          # worse user priority
    )
    op_v = PixelOperation.from_pixels(
        "u21-add-vertical",
        "add",
        "curve_v",
        [p],
        granularity="single_pixel",
        proposal_source="residual",
        priority=0,                          # better user priority
    )
    return Scenario(
        unit_id="U21",
        title="same-pixel competition: higher z wins even with worse proposal priority",
        case_id=case_id,
        context=ctx,
        proposals=[op_h, op_v],
        config=config or RevisionConfig(),
        expectation="both CV-accept; higher-z target gets P; lower-z candidate reject OCCLUSION_PRIORITY_LOST; state has one new owner pixel",
    )


def build_u22(case_id: str = "U22", config: RevisionConfig | None = None) -> Scenario:
    """A low-z gap is half hidden by a higher-z bar (one px in mask, one px only in support)."""
    shape = (26, 40)
    full = hline(12, 3, 20)                 # 18 px
    gap = [(12, 10), (12, 11), (12, 12), (12, 13)]
    mask_pts = [q for q in full if q not in set(gap)]
    spec_low = ObjectSpec(
        "curve_low",
        kind="data_curve",
        references=("traj:L",),
        color_rgb=(20, 60, 200),
        z_order=1,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    bar_mask = vline(11, 5, 20)             # 16 px: covers (12,11) only
    bar_support = bar_mask + [(12, 12)]     # support adds (12,12) (not an owner)
    spec_high = ObjectSpec(
        "bar_high",
        kind="overlay_bar",
        references=("ann:bar",),
        color_rgb=(120, 120, 120),
        z_order=2,
        constraints=_constraints(min_extent_px=4),
    )
    ctx = _build_context(
        case_id,
        shape,
        [
            {"spec": spec_low, "mask": mask_pts, "support": full},
            {"spec": spec_high, "mask": bar_mask, "support": bar_support},
        ],
    )
    op = PixelOperation.from_pixels(
        "u22-add-whole-gap",
        "add",
        "curve_low",
        gap,
        granularity="gap_fragment",
        proposal_source="residual",
        proposal_evidence=("synthetic: residual gap includes 2 hidden px and 2 visible px",),
    )
    return Scenario(
        unit_id="U22",
        title="occluded gap pixels are not fillable; revision keeps only the visible gap",
        case_id=case_id,
        context=ctx,
        proposals=[op],
        config=config or RevisionConfig(),
        expectation="iteration 1: reject OCCLUDED_BY_HIGHER_Z (2 occluded px) -> revise to the 2 visible px; iteration 2: visible add accepted; occluded_gap_px stays 2",
    )


def build_u23(case_id: str = "U23", config: RevisionConfig | None = None) -> Scenario:
    """All z_order=0: the E0 v1.0 add path is unchanged."""
    base = build_u01(case_id=case_id, config=config)
    return Scenario(
        unit_id="U23",
        title="no declared hierarchy (all z=0) keeps old add behaviour",
        case_id=case_id,
        context=base.context,
        proposals=base.proposals,
        config=base.config,
        expectation="accept ADD_ACCEPTED as U01; occlusion status=not_declared, hierarchy_declared=False, occluded_gap_px=0, visible_gap_px=3",
    )


def build_u24(case_id: str = "U24", config: RevisionConfig | None = None) -> Scenario:
    """Shared-reference occluder: visible gap fillable, occluded gap / shared-pixel transfer not."""
    shape = (27, 42)
    full = hline(12, 3, 28)                 # 26 px
    vis_gap = [(12, 7), (12, 8), (12, 9)]
    occ_gap = [(12, 15), (12, 16), (12, 17)]
    mask_pts = [q for q in full if q not in set(vis_gap) | set(occ_gap)]   # 20 px
    shared_mask = [(y, x) for y in range(4, 21) for x in range(15, 18)]    # 3x17 = 51 px bar
    spec_shared = ObjectSpec(
        "stroke_shared",
        kind="data_curve",
        primitive_id="primitive_shared",
        references=("traj:A", "traj:B"),
        color_rgb=(20, 60, 200),
        z_order=2,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    spec_low = ObjectSpec(
        "curve_low",
        kind="data_curve",
        references=("traj:L",),
        color_rgb=(210, 70, 20),
        z_order=1,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    ctx = _build_context(
        case_id,
        shape,
        [
            {"spec": spec_shared, "mask": shared_mask, "support": shared_mask},
            {"spec": spec_low, "mask": mask_pts, "support": full},
        ],
    )
    op_visible = PixelOperation.from_pixels(
        "u24-add-visible-gap",
        "add",
        "curve_low",
        vis_gap,
        granularity="gap_fragment",
        proposal_source="residual",
    )
    op_occluded = PixelOperation.from_pixels(
        "u24-add-occluded-gap",
        "add",
        "curve_low",
        occ_gap,
        granularity="gap_fragment",
        proposal_source="residual",
    )
    op_transfer = PixelOperation.from_pixels(
        "u24-transfer-shared-to-low",
        "transfer",
        "curve_low",
        [(12, 16)],
        source_object_id="stroke_shared",
        granularity="single_pixel",
        proposal_source="branch",
    )
    return Scenario(
        unit_id="U24",
        title="shared-reference occluder: no steal/split; visible gap still repaired, refs kept",
        case_id=case_id,
        context=ctx,
        proposals=[op_visible, op_occluded, op_transfer],
        config=config or RevisionConfig(),
        expectation="visible add accepted; occluded add reject OCCLUDED_BY_HIGHER_Z; shared->low transfer reject OCCLUDER_PRIORITY_VIOLATION; traj:A/traj:B refs and primitive_shared owner intact",
    )


# ---------------------------------------------------------------------------
# extra rule tests (not part of U01–U16, used by test_e0_unit.py)
# ---------------------------------------------------------------------------
def build_extra_coverage_only() -> Scenario:
    """Coverage raises but candidate ink is not observed in the image."""
    shape = (24, 36)
    line = hline(8, 3, 15)                 # 13 px
    support = line + [(8, 16), (8, 17), (8, 18)]
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    ctx = _build_context(
        "X-coverage-only",
        shape,
        [{"spec": spec, "mask": line, "support": support, "ink": line}],  # blank extension not drawn
    )
    op = PixelOperation.from_pixels(
        "x-cover-add", "add", "curve_a", [(8, 16), (8, 17), (8, 18)], granularity="gap_fragment", proposal_source="residual"
    )
    return Scenario(
        unit_id="X-COVERAGE-ONLY",
        title="coverage gain alone (unobserved ink) rejected",
        case_id="X-coverage-only",
        context=ctx,
        proposals=[op],
        expectation="reject COVERAGE_ONLY_NOT_SUFFICIENT; coverage 13/16->16/16 but observed-ink support 0",
    )


def build_extra_insufficient() -> Scenario:
    """No support / observed ink / declared topology / foreign mask -> unresolved."""
    shape = (20, 20)
    line = hline(10, 4, 15)
    spec = ObjectSpec("curve", references=("traj:X",))
    ctx = RevisionContext(
        case_id="X-insufficient",
        shape=shape,
        masks={"curve": pts_mask(shape, line)},
        specs={"curve": spec},
    )
    op = PixelOperation.from_pixels(
        "x-add-unanchored", "add", "curve", [(9, 10)], granularity="single_pixel", proposal_source="residual"
    )
    return Scenario(
        unit_id="X-INSUFFICIENT",
        title="no evidence anchor -> unresolved, not a forced reject/accept",
        case_id="X-insufficient",
        context=ctx,
        proposals=[op],
        expectation="status unresolved; reason INSUFFICIENT_EVIDENCE",
    )


def build_extra_revise() -> Scenario:
    """Partial contamination: original add rejected, trimmed add proposed and accepted next round."""
    shape = (24, 36)
    full = hline(10, 4, 23)                # 20 px
    gap = [(10, 12), (10, 13), (10, 14)]
    mask_pts = [q for q in full if q not in set(gap)]
    legend = hline(15, 20, 24)             # foreign strip; candidate includes only (15,20)
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=10,
        ),
    )
    ctx = _build_context(
        "X-revise",
        shape,
        [{"spec": spec, "mask": mask_pts, "support": full}],
        foreign={"legend": {"points": legend, "color": (20, 60, 200)}},
    )
    bad_pixel = (15, 20)
    op = PixelOperation.from_pixels(
        "x-add-gap-plus-foreign",
        "add",
        "curve_a",
        gap + [bad_pixel],
        granularity="gap_fragment",
        proposal_source="residual",
    )
    return Scenario(
        unit_id="X-REVISE",
        title="revise: rejected mixed candidate trimmed to clean gap-fill, accepted in next iteration",
        case_id="X-revise",
        context=ctx,
        proposals=[op],
        expectation="decision 1 status revise (REVISION_SUGGESTED), decision 2 accept; final gap closed, contamination 0",
    )


def build_extra_iteration() -> Scenario:
    """Three separate single-pixel gaps filled by a proposer; max_iterations=2 caps the loop."""
    shape = (24, 32)
    full = hline(10, 2, 15)                # 14 px
    gaps = [(10, 5), (10, 8), (10, 11)]
    mask_pts = [q for q in full if q not in set(gaps)]
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=6,
        ),
    )
    ctx = _build_context("X-iteration", shape, [{"spec": spec, "mask": mask_pts, "support": full}])

    def proposer(state, iteration):
        residual = state.support_masks["curve_a"] & ~state.masks["curve_a"]
        ys, xs = np.nonzero(residual)
        if len(ys) == 0:
            return []
        p = (int(ys[0]), int(xs[0]))
        return [
            PixelOperation.from_pixels(
                f"x-iter-fill-{iteration}",
                "add",
                "curve_a",
                [p],
                granularity="single_pixel",
                proposal_source="residual",
            )
        ]

    return Scenario(
        unit_id="X-ITERATION",
        title="max_iterations caps iterative proposer loop",
        case_id="X-iteration",
        context=ctx,
        config=RevisionConfig(max_iterations=2),
        proposer=proposer,
        expectation="2 iterations, 2 gaps filled, status accepted, stopped_reason max_iterations_reached, 1 gap left",
    )


def build_extra_vlm_ok() -> Scenario:
    sc = build_u01(case_id="X-vlm-ok")
    client = FakeVlmClient(
        response_text=_vlm_json(preferred_candidate="after", confidence=0.92),
        response_id="stub-vlm-ok",
    )
    return Scenario(
        unit_id="X-VLM-OK",
        title="usable, clear VLM judgment confirms CV accept",
        case_id="X-vlm-ok",
        context=sc.context,
        proposals=sc.proposals,
        config=RevisionConfig(vlm_mode="always"),
        vlm_client=client,
        expectation="accept with VLM_SUPPORTS_ACCEPT; vlm_called True; prompt hash recorded",
    )


def build_extra_vlm_veto() -> Scenario:
    sc = build_u01(case_id="X-vlm-veto")
    client = FakeVlmClient(
        response_text=_vlm_json(preferred_candidate="before", fault_types=["false_gap_fill"], confidence=0.8),
        response_id="stub-vlm-veto",
    )
    return Scenario(
        unit_id="X-VLM-VETO",
        title="clear VLM veto (prefers before) blocks CV accept",
        case_id="X-vlm-veto",
        context=sc.context,
        proposals=sc.proposals,
        config=RevisionConfig(vlm_mode="always"),
        vlm_client=client,
        expectation="reject with VLM_PREFERS_BEFORE; state unchanged",
    )


def build_extra_priority() -> Scenario:
    """Same U10 tie evidence but explicit priority breaks the tie; max_iterations=1."""
    base = build_u10()
    left, right = base.proposals
    right = PixelOperation.from_pixels(
        right.operation_id,
        "add",
        right.target_object_id,
        right.pixel_indices,
        granularity=right.granularity,
        proposal_source=right.proposal_source,
        priority=1,
    )
    return Scenario(
        unit_id="X-PRIORITY",
        title="proposal priority breaks an otherwise exact evidence tie",
        case_id="X-priority",
        context=base.context,
        proposals=[left, right],
        config=RevisionConfig(max_iterations=1),
        expectation="status accepted; left (priority 0) selected, right (priority 1) deferred/not applied",
    )


def build_extra_owner_conflict() -> Scenario:
    """Add candidate overlaps pixels owned by another object -> owner conflict + collateral."""
    shape = (24, 36)
    a_full = hline(6, 2, 13)               # 12 px
    p = [(6, 6), (6, 7), (6, 8)]
    a_mask = [q for q in a_full if q not in set(p)]   # gap exactly where B is
    b_mask = list(p)
    spec_a = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(required_components=1, required_endpoints=2, min_extent_px=8),
    )
    spec_b = ObjectSpec(
        "curve_b",
        references=("traj:B",),
        color_rgb=(210, 70, 20),
        constraints=_constraints(required_components=1, required_endpoints=2, min_extent_px=2),
    )
    ctx = _build_context(
        "X-owner-conflict",
        shape,
        [
            {"spec": spec_a, "mask": a_mask, "support": a_full},
            {"spec": spec_b, "mask": b_mask, "support": b_mask},
        ],
    )
    op = PixelOperation.from_pixels(
        "x-add-steals-b", "add", "curve_a", p, granularity="gap_fragment", proposal_source="residual"
    )
    return Scenario(
        unit_id="X-OWNER-CONFLICT",
        title="add overlapping another owner -> visible owner conflict rejected",
        case_id="X-owner-conflict",
        context=ctx,
        proposals=[op],
        expectation="reject VISIBLE_OWNER_CONFLICT; collateral loss recorded for curve_b",
    )


def build_extra_remove_spur() -> Scenario:
    """Removing an attached spur that is not in any foreign mask: integrity OK
    and topology improves, but contamination does not decrease -> keep pixels."""
    shape = (24, 34)
    line = hline(10, 2, 16)
    spur = vline(8, 11, 13)
    mask_pts = line + spur
    spec = ObjectSpec(
        "curve_a",
        references=("traj:A",),
        color_rgb=(20, 60, 200),
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=1,
            min_extent_px=8,
        ),
    )
    ctx = _build_context("X-remove-spur", shape, [{"spec": spec, "mask": mask_pts, "support": line}])
    op = PixelOperation.from_pixels(
        "x-remove-spur", "remove", "curve_a", spur, granularity="gap_fragment", proposal_source="contamination"
    )
    return Scenario(
        unit_id="X-REMOVE-SPUR",
        title="remove criterion requires contamination decrease: non-foreign spur is retained",
        case_id="X-remove-spur",
        context=ctx,
        proposals=[op],
        expectation="reject NO_CONTAMINATION_REDUCTION; topology would improve (endpoints 3->2) but contamination stays 0",
    )


def build_extra_occlusion_explicit(use_inverse: bool = False) -> Scenario:
    """Explicit A occludes B relation with equal z_order=0 (no z-derived edge)."""
    shape = (26, 40)
    full = hline(12, 3, 20)
    gap = [(12, 10), (12, 11), (12, 12)]
    mask_pts = [q for q in full if q not in set(gap)]
    if use_inverse:
        low_occluded_by = ()
        high_occludes = ("curve_low",)
    else:
        low_occluded_by = ("occluder_a",)
        high_occludes = ()
    spec_low = ObjectSpec(
        "curve_low",
        references=("traj:L",),
        color_rgb=(20, 60, 200),
        z_order=0,
        occluded_by=low_occluded_by,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    bar_mask = vline(11, 4, 19)                      # 16 px, covers (12,11)
    bar_support = bar_mask + [(12, 10), (12, 12)]    # hidden gap pixels only in support
    spec_occ = ObjectSpec(
        "occluder_a",
        kind="overlay_bar",
        references=("ann:A",),
        color_rgb=(120, 120, 120),
        z_order=0,
        occludes=high_occludes,
        constraints=_constraints(min_extent_px=4),
    )
    ctx = _build_context(
        "X-occlusion-explicit",
        shape,
        [
            {"spec": spec_low, "mask": mask_pts, "support": full},
            {"spec": spec_occ, "mask": bar_mask, "support": bar_support},
        ],
    )
    op_add = PixelOperation.from_pixels(
        "x-explicit-add-gap",
        "add",
        "curve_low",
        gap,
        granularity="gap_fragment",
        proposal_source="residual",
    )
    op_tr = PixelOperation.from_pixels(
        "x-explicit-transfer",
        "transfer",
        "curve_low",
        [(12, 11)],
        source_object_id="occluder_a",
        granularity="single_pixel",
        proposal_source="branch",
    )
    return Scenario(
        unit_id="X-OCCLUSION-EXPLICIT",
        title="explicit occluded_by / occludes relation works with equal z=0",
        case_id="X-occlusion-explicit",
        context=ctx,
        proposals=[op_add, op_tr],
        expectation="add reject OCCLUDED_BY_HIGHER_Z (via occluded_by/occludes); transfer reject OCCLUDER_PRIORITY_VIOLATION; relation_via recorded",
    )


def build_extra_occlusion_remove_exposes() -> Scenario:
    """Remove a core pixel from the occluder: rejected, and exposure of the lower object is recorded."""
    shape = (24, 36)
    low_full = hline(10, 3, 20)                     # 18 px
    low_gap = [(10, 14), (10, 15), (10, 16)]
    low_mask = [q for q in low_full if q not in set(low_gap)]
    spec_low = ObjectSpec(
        "curve_low",
        references=("traj:L",),
        color_rgb=(210, 70, 20),
        z_order=1,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    bar_mask = vline(15, 5, 18)                      # 14 px, covers lower gap px (10,15)
    spec_high = ObjectSpec(
        "bar_high",
        kind="overlay_bar",
        references=("ann:bar",),
        color_rgb=(120, 120, 120),
        z_order=2,
        constraints=_constraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=4,
        ),
    )
    ctx = _build_context(
        "X-occlusion-remove-exposes",
        shape,
        [
            {"spec": spec_low, "mask": low_mask, "support": low_full},
            {"spec": spec_high, "mask": bar_mask, "support": bar_mask},
        ],
    )
    op = PixelOperation.from_pixels(
        "x-remove-occluder-core",
        "remove",
        "bar_high",
        [(10, 15)],
        granularity="single_pixel",
        proposal_source="contamination",
    )
    return Scenario(
        unit_id="X-OCCLUSION-REMOVE-EXPOSES",
        title="removing an occluder core stays rejected; exposing a lower object is recorded only as evidence",
        case_id="X-occlusion-remove-exposes",
        context=ctx,
        proposals=[op],
        expectation="reject CORE_INTEGRITY_LOSS + EXPOSES_LOWER_OBJECT; exposes_lower_object evidence for curve_low (1 px); occluder pixels retained; lower gap before: occluded_gap_px=1, visible_gap_px=2",
    )


ALL_UNIT_BUILDERS = {
    "U01": build_u01,
    "U02": build_u02,
    "U03": build_u03,
    "U04": build_u04,
    "U05": build_u05,
    "U06": build_u06,
    "U07": build_u07,
    "U08": build_u08,
    "U09": build_u09,
    "U10": build_u10,
    "U12": build_u12,
    "U13": build_u13,
    "U14": build_u14,
    "U15": build_u15,
    "U16": build_u16,
}

OCCLUSION_UNIT_BUILDERS = {
    "U17": build_u17,
    "U18": build_u18,
    "U19": build_u19,
    "U20": build_u20,
    "U21": build_u21,
    "U22": build_u22,
    "U23": build_u23,
    "U24": build_u24,
}

EXTRA_BUILDERS = {
    "X-COVERAGE-ONLY": build_extra_coverage_only,
    "X-INSUFFICIENT": build_extra_insufficient,
    "X-REVISE": build_extra_revise,
    "X-ITERATION": build_extra_iteration,
    "X-VLM-OK": build_extra_vlm_ok,
    "X-VLM-VETO": build_extra_vlm_veto,
    "X-PRIORITY": build_extra_priority,
    "X-OWNER-CONFLICT": build_extra_owner_conflict,
    "X-REMOVE-SPUR": build_extra_remove_spur,
}

OCCLUSION_EXTRA_BUILDERS = {
    "X-OCCLUSION-EXPLICIT": build_extra_occlusion_explicit,
    "X-OCCLUSION-REMOVE-EXPOSES": build_extra_occlusion_remove_exposes,
}
