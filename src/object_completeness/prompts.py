"""Fixed, ground-truth-free VLM audit prompt for candidate revision.

The prompt never contains the expected answer, the proposal verdict, or any
GT field.  Left/right and before/after labels are fixed for algorithmic
auditing; a separate blinded copy may swap A/B for accuracy evaluation.
"""
from __future__ import annotations

import hashlib

PROMPT_TEMPLATE = """You are auditing ONE pixel-level counterfactual edit of a scientific-figure extraction mask.
You see a local crop of the source image, the BEFORE owner mask and the AFTER owner mask overlaid in the same single contrast colour and identical coordinates, plus a side-by-side zoom of BEFORE and AFTER.
The edit is: {operation_type} on {n_pixels} pixel(s) of object "{object_id}" (kind: {kind}); panel: {panel}.
Labels: BEFORE is the current visible primitive owner mask; AFTER is the candidate mask after the edit. BEFORE is on the left and AFTER is on the right in both the overlay and the zoom.
Judge only the visible structural evidence and the object definition. Do NOT assume that AFTER must be better; do NOT infer hidden ground truth.
Return ONLY a JSON object (no prose, no markdown fence) with exactly these fields:
extent: "improved" | "unchanged" | "worse" | "unclear"
identity: "target" | "foreign" | "mixed" | "unclear"
topology: "improved" | "unchanged" | "worse" | "unclear"
morphology: "improved" | "unchanged" | "worse" | "unclear"
contamination: "decreased" | "unchanged" | "increased" | "unclear"
collateral: "none" | "acceptable" | "unacceptable" | "unclear"
preferred_candidate: "before" | "after" | "tie" | "unclear"
fault_types: []   // list of short strings, or an empty list
confidence: 0.0   // number in [0, 1]
reason: ""        // short free-text justification
If the images or masks do not let you decide a field, use "unclear" for that field instead of guessing."""


def build_prompt(
    *,
    operation_type: str,
    n_pixels: int,
    object_id: str,
    kind: str = "data_curve",
    panel: str = "main",
) -> str:
    """Render the fixed audit prompt; contains no GT / expected-answer text."""
    return PROMPT_TEMPLATE.format(
        operation_type=operation_type,
        n_pixels=int(n_pixels),
        object_id=object_id,
        kind=kind,
        panel=panel,
    )


def prompt_template_hash() -> str:
    return hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()
