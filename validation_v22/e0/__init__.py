"""v22 E0 — object-completeness guided pixel counterfactual revision layer.

Standalone, CV-only capable, deterministic.  See ``README.md`` and
``reports/02_E0_unit_tests.md``.

Typical usage for E2/E3::

    from validation_v22.e0 import (
        RevisionContext, ObjectSpec, ObjectConstraints, PixelOperation,
        RevisionConfig, RevisionEngine, DecisionLogger,
    )

    ctx = RevisionContext(case_id="case-001", shape=mask.shape, masks={"curve": mask},
                          specs={"curve": ObjectSpec("curve", references=("traj:1",),
                                                     constraints=ObjectConstraints(required_components=1))},
                          support_masks={"curve": target_ink_support},
                          foreign_masks={"legend": legend_mask},
                          image=rgb_image)
    op = PixelOperation.from_mask(candidate_mask, "op-add-1", "add", "curve",
                                  granularity="gap_fragment", proposal_source="residual")
    with DecisionLogger("logs/case-001.jsonl", save_masks=True) as log:
        result = RevisionEngine(RevisionConfig(vlm_mode="off"), logger=log).run(ctx, proposals=[op])
    assert result.ledger["owner_unique_final"]
"""
from .schema import (
    CandidateState,
    Decision,
    ObjectConstraints,
    ObjectSpec,
    PixelOperation,
    RevisionConfig,
    StructuredEvidence,
    VLMEvidence,
    canonical_json,
    sha256_json,
    sha256_text,
)
from .masks import mask_sha256, skeletonize, skeleton_stats
from .state import (
    AppliedOperation,
    BatchApplication,
    OperationError,
    RevisionContext,
    StateValidationError,
    apply_operation,
    apply_operations_batch,
    validate_operation,
)
from .evidence import (
    build_evidence,
    candidate_stats,
    geometry_projection,
    geometry_signature,
    measure_object,
    tie_projection,
    tie_signature,
)
from .occlusion import (
    build_occlusion_evidence,
    edge_provenance,
    hierarchy_declared,
    is_occluder,
    occluded_objects,
    occlusion_violations,
    occluder_footprint,
    occluders_of,
    relation_cycles,
    relation_edges,
)
from .rules import CvOutcome, combine_vlm, cv_review, hard_constraint_codes
from .vlm import (
    FakeVlmClient,
    VlmRawResponse,
    VlmRequest,
    call_vlm,
    make_request,
    parse_vlm_response,
    prompt_template_hash,
)
from .decision_log import DecisionLogger, read_jsonl
from .engine import RevisionEngine, RevisionResult

__all__ = [
    "CandidateState",
    "Decision",
    "ObjectConstraints",
    "ObjectSpec",
    "PixelOperation",
    "RevisionConfig",
    "StructuredEvidence",
    "VLMEvidence",
    "canonical_json",
    "sha256_json",
    "sha256_text",
    "mask_sha256",
    "skeletonize",
    "skeleton_stats",
    "AppliedOperation",
    "BatchApplication",
    "OperationError",
    "RevisionContext",
    "StateValidationError",
    "apply_operation",
    "apply_operations_batch",
    "validate_operation",
    "build_evidence",
    "candidate_stats",
    "geometry_projection",
    "geometry_signature",
    "measure_object",
    "tie_projection",
    "tie_signature",
    "build_occlusion_evidence",
    "edge_provenance",
    "hierarchy_declared",
    "is_occluder",
    "occluded_objects",
    "occlusion_violations",
    "occluder_footprint",
    "occluders_of",
    "relation_cycles",
    "relation_edges",
    "CvOutcome",
    "combine_vlm",
    "cv_review",
    "hard_constraint_codes",
    "FakeVlmClient",
    "VlmRawResponse",
    "VlmRequest",
    "call_vlm",
    "make_request",
    "parse_vlm_response",
    "prompt_template_hash",
    "DecisionLogger",
    "read_jsonl",
    "RevisionEngine",
    "RevisionResult",
]
