"""Object-completeness-guided iterative pixel revision for scientific figures.

The package accepts object masks and candidate pixel additions, removals, or
transfers. It measures before/after completeness, applies structural and
occlusion constraints, optionally requests vision-model review, and returns a
new state with an auditable decision record.

See ``examples/repair_gap.py`` for a complete minimal call.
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
from .backends import ChatResponse, ModelConfig, OpenAICompatibleClient, load_model_clients

__version__ = "0.1.0"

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
    "ChatResponse",
    "ModelConfig",
    "OpenAICompatibleClient",
    "load_model_clients",
]
