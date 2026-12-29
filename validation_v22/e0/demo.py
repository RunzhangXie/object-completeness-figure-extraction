"""Small standalone E0 demo: add the missing segment of a solid line.

Run from the project root::

    python -m validation_v22.e0.demo
    python validation_v22/e0/demo.py

It writes ``validation_v22/evidence/e0/demo/decisions.jsonl``, per-decision
``masks/*.npz`` and ``demo_summary.json``.  This is the smallest end-to-end
call pattern an E2/E3 script can copy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from validation_v22.e0 import (  # noqa: E402
    DecisionLogger,
    ObjectConstraints,
    ObjectSpec,
    PixelOperation,
    RevisionConfig,
    RevisionContext,
    RevisionEngine,
    mask_sha256,
)

OUT_DIR = PROJECT_ROOT / "validation_v22" / "evidence" / "e0" / "demo"


def main() -> int:
    h, w = 20, 30
    full = [(8, x) for x in range(3, 23)]      # 20-px horizontal line
    gap = [(8, 11), (8, 12), (8, 13)]
    mask = np.zeros((h, w), dtype=bool)
    for y, x in full:
        mask[y, x] = True
    for y, x in gap:
        mask[y, x] = False

    image = np.full((h, w, 3), 255, dtype=np.uint8)
    for y, x in full:  # ink is visible in the image even where the mask is missing
        image[y, x] = (20, 60, 200)
    observed_ink = np.zeros((h, w), dtype=bool)
    for y, x in full:
        observed_ink[y, x] = True

    support = observed_ink.copy()

    spec = ObjectSpec(
        "curve_a",
        kind="data_curve",
        references=("traj:demo-1",),
        color_rgb=(20, 60, 200),
        constraints=ObjectConstraints(
            required_components=1,
            required_endpoints=2,
            required_closed_loops=0,
            max_branch_points=0,
            min_extent_px=8,
        ),
    )
    ctx = RevisionContext(
        case_id="demo-gap-fill",
        shape=(h, w),
        masks={"curve_a": mask},
        specs={"curve_a": spec},
        support_masks={"curve_a": support},
        observed_ink_mask=observed_ink,
        image=image,
    )
    op = PixelOperation.from_pixels(
        "demo-add-gap",
        "add",
        "curve_a",
        gap,
        granularity="gap_fragment",
        proposal_source="residual",
        proposal_evidence=("demo: deleted solid-line segment",),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with DecisionLogger(OUT_DIR / "decisions.jsonl", mask_dir=OUT_DIR / "masks", save_masks=True) as log:
        result = RevisionEngine(RevisionConfig(), logger=log).run(ctx, proposals=[op])

    d = result.decisions[0]
    ev = d.evidence
    summary = {
        "demo": "gap fill on a synthetic solid line (CV-only, VLM not called)",
        "case_id": ctx.case_id,
        "status": result.status,
        "decision_status": d.status,
        "reason_codes": list(d.reason_codes),
        "improvements": list(d.improvements),
        "extent_before": {
            "n_pixels": ev.extent["before"]["n_pixels"],
            "coverage_of_support": ev.extent["before"]["coverage_of_support"],
            "gap_count": ev.extent["before"]["gap_count"],
            "gap_lengths": ev.extent["before"]["gap_lengths"],
        },
        "extent_after": {
            "n_pixels": ev.extent["after"]["n_pixels"],
            "coverage_of_support": ev.extent["after"]["coverage_of_support"],
            "gap_count": ev.extent["after"]["gap_count"],
            "gap_lengths": ev.extent["after"]["gap_lengths"],
        },
        "topology_before": {
            "components": ev.topology["before"]["components"],
            "endpoints": ev.topology["before"]["endpoints"],
            "loops": ev.topology["before"]["loops"],
        },
        "topology_after": {
            "components": ev.topology["after"]["components"],
            "endpoints": ev.topology["after"]["endpoints"],
            "loops": ev.topology["after"]["loops"],
        },
        "ledger": result.ledger,
        "before_state_hash": result.before_state_hash,
        "after_state_hash": result.after_state_hash,
        "before_mask_sha256": mask_sha256(ctx.masks["curve_a"]),
        "after_mask_sha256": mask_sha256(result.final_context.masks["curve_a"]),
        "decision_hash": d.decision_hash,
        "decision_id": d.decision_id,
        "decisions_log": "decisions.jsonl",
        "mask_artifacts": sorted(p.name for p in (OUT_DIR / "masks").glob("*.npz")),
    }
    (OUT_DIR / "demo_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"status         : {result.status}")
    print(f"decision       : {d.status}  reasons={list(d.reason_codes)}")
    print(f"improvements   : {list(d.improvements)}")
    print(f"coverage       : {ev.extent['before']['coverage_of_support']} -> {ev.extent['after']['coverage_of_support']}")
    print(f"gaps           : {ev.extent['before']['gap_lengths']} -> {ev.extent['after']['gap_lengths']}")
    print(f"components     : {ev.topology['before']['components']} -> {ev.topology['after']['components']}")
    print(f"ledger         : {result.ledger}")
    print(f"wrote          : {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
