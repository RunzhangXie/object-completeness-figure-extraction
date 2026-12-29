"""Repair a three-pixel gap in one curve; no model service is required."""
from __future__ import annotations

import json

import numpy as np

from object_completeness import (
    ObjectConstraints,
    ObjectSpec,
    PixelOperation,
    RevisionConfig,
    RevisionContext,
    RevisionEngine,
)


def main() -> None:
    shape = (20, 30)
    full_line = [(8, x) for x in range(3, 23)]
    gap = [(8, 11), (8, 12), (8, 13)]

    image = np.full((*shape, 3), 255, dtype=np.uint8)
    observed_ink = np.zeros(shape, dtype=bool)
    for y, x in full_line:
        image[y, x] = (20, 60, 200)
        observed_ink[y, x] = True

    current_mask = observed_ink.copy()
    for y, x in gap:
        current_mask[y, x] = False

    context = RevisionContext(
        case_id="gap-repair-example",
        shape=shape,
        masks={"curve_a": current_mask},
        specs={
            "curve_a": ObjectSpec(
                "curve_a",
                kind="data_curve",
                references=("trajectory:curve_a",),
                color_rgb=(20, 60, 200),
                constraints=ObjectConstraints(
                    required_components=1,
                    required_endpoints=2,
                    required_closed_loops=0,
                    max_branch_points=0,
                    min_extent_px=8,
                ),
            )
        },
        support_masks={"curve_a": observed_ink},
        observed_ink_mask=observed_ink,
        image=image,
    )
    proposal = PixelOperation.from_pixels(
        "add-missing-segment",
        "add",
        "curve_a",
        gap,
        granularity="gap_fragment",
        proposal_source="residual",
    )

    result = RevisionEngine(RevisionConfig(vlm_mode="off")).run(
        context,
        proposals=[proposal],
    )
    decision = result.decisions[0]
    output = {
        "status": result.status,
        "decision": decision.status,
        "coverage_before": decision.evidence.extent["before"]["coverage_of_support"],
        "coverage_after": decision.evidence.extent["after"]["coverage_of_support"],
        "gaps_before": decision.evidence.extent["before"]["gap_lengths"],
        "gaps_after": decision.evidence.extent["after"]["gap_lengths"],
        "final_pixel_count": int(result.final_context.masks["curve_a"].sum()),
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
