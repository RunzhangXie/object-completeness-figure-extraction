"""Optional vision-language-model audit hook for pixel revision.

The CV-only path never imports a model.  When ``RevisionConfig.vlm_mode`` is
``"always"`` (or ``"ambiguous"`` and the CV outcome is accept/unresolved), the
engine calls ``vlm_client.review(VlmRequest)``.  A client returns a
``VlmRawResponse`` (raw text + response id); parsing happens here.  The tests
use :class:`FakeVlmClient` only -- **no real VLM was called anywhere**.

Parsing policy:
  * unparsable text -> ``status="parse_error"``, ``judgment=None``, raw text and
    parse error retained; never fabricate a judgment.
  * any ``unclear`` field (including ``preferred_candidate``) -> ``status="unclear"``
    with the parsed judgment retained; the engine maps it to ``unresolved``.
  * ``unclear`` is never retried into a definite answer (only parse errors /
    timeouts / transport errors may be retried up to ``vlm_max_retries``).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .prompts import build_prompt, prompt_template_hash
from .schema import VLM_FIELDS, VLMEvidence, sha256_text

__all__ = [
    "VlmRequest",
    "VlmRawResponse",
    "FakeVlmClient",
    "parse_vlm_response",
    "call_vlm",
    "make_request",
    "vlm_required",
    "prompt_template_hash",
    "build_prompt",
]


@dataclass(frozen=True)
class VlmRequest:
    """Everything sent to the VLM hook.  Contains no GT / expected verdict."""

    request_id: str
    case_id: str
    object_id: str
    kind: str
    panel: str
    operation_id: str
    operation_type: str
    iteration: int
    prompt: str
    prompt_hash: str
    before_mask: np.ndarray
    after_mask: np.ndarray
    before_overlay: np.ndarray | None = None
    after_overlay: np.ndarray | None = None
    side_by_side: np.ndarray | None = None
    patch_bbox: tuple[int, int, int, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict:
        return {
            "request_id": self.request_id,
            "case_id": self.case_id,
            "object_id": self.object_id,
            "operation_id": self.operation_id,
            "operation_type": self.operation_type,
            "iteration": self.iteration,
            "prompt_hash": self.prompt_hash,
            "patch_bbox": list(self.patch_bbox) if self.patch_bbox is not None else None,
            "before_mask_sha256": _mask_sha(self.before_mask),
            "after_mask_sha256": _mask_sha(self.after_mask),
        }


@dataclass(frozen=True)
class VlmRawResponse:
    text: str | None = None
    response_id: str | None = None
    error: str | None = None
    timed_out: bool = False


def _mask_sha(m) -> str:
    from .masks import mask_sha256

    return mask_sha256(np.asarray(m, dtype=bool))


class FakeVlmClient:
    """Deterministic stub / fake VLM client for unit tests (NOT a real model).

    ``response_text`` may be a raw string, a JSON string, or an iterable of
    raw strings (one per call).  ``calls`` records every request received.
    """

    def __init__(
        self,
        response_text: str | None = None,
        response_id: str | None = "fake-vlm-001",
        *,
        timed_out: bool = False,
        error: str | None = None,
        responses: list[str] | None = None,
        model: str = "fake-vlm-stub",
    ):
        self._single = response_text
        self._responses = list(responses) if responses is not None else None
        self.response_id = response_id
        self.timed_out = timed_out
        self.error = error
        self.model = model
        self.calls: list[VlmRequest] = []

    def review(self, request: VlmRequest) -> VlmRawResponse:  # noqa: D401 - protocol
        self.calls.append(request)
        if self._responses is not None:
            if not self._responses:
                return VlmRawResponse(None, response_id=self.response_id, error="no_scripted_response")
            text = self._responses.pop(0)
        else:
            text = self._single
        return VlmRawResponse(
            text=text,
            response_id=self.response_id,
            error=self.error,
            timed_out=self.timed_out,
        )


def _extract_json_object(text: str) -> dict:
    """Best-effort extraction of one JSON object from a VLM text reply."""
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    for block in re.findall(r"```(?:json)?\s*(.*?)```", stripped, flags=re.S | re.I):
        try:
            obj = json.loads(block.strip())
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    decoder = json.JSONDecoder()
    for i, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(stripped[i:])
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("no_json_object_found")


def parse_vlm_response(
    text: str | None,
    *,
    response_id: str | None = None,
    prompt_hash: str = "",
    model: str | None = None,
    request_id: str | None = None,
    attempts: int = 1,
) -> VLMEvidence:
    """Strictly parse one raw VLM reply into :class:`VLMEvidence`."""
    if text is None or not isinstance(text, str) or not text.strip():
        return VLMEvidence(
            status="parse_error",
            judgment=None,
            raw_text=text,
            parse_error="empty_response",
            response_id=response_id,
            prompt_hash=prompt_hash,
            model=model,
            request_id=request_id,
            attempts=attempts,
        )
    try:
        obj = _extract_json_object(text)
    except Exception as exc:
        return VLMEvidence(
            status="parse_error",
            judgment=None,
            raw_text=text,
            parse_error=f"json_error:{exc}",
            response_id=response_id,
            prompt_hash=prompt_hash,
            model=model,
            request_id=request_id,
            attempts=attempts,
        )

    def fail(msg: str) -> VLMEvidence:
        return VLMEvidence(
            status="parse_error",
            judgment=None,
            raw_text=text,
            parse_error=msg,
            response_id=response_id,
            prompt_hash=prompt_hash,
            model=model,
            request_id=request_id,
            attempts=attempts,
        )

    required = list(VLM_FIELDS) + ["fault_types", "confidence", "reason"]
    missing = [k for k in required if k not in obj]
    if missing:
        return fail("missing_fields:" + ",".join(missing))

    judgment: dict[str, Any] = {}
    for field_name, allowed in VLM_FIELDS.items():
        value = obj[field_name]
        if not isinstance(value, str):
            return fail(f"invalid_type:{field_name}")
        value = value.strip().lower()
        if value not in allowed:
            return fail(f"invalid_value:{field_name}:{value}")
        judgment[field_name] = value

    fault_types = obj["fault_types"]
    if not isinstance(fault_types, list) or not all(isinstance(v, str) for v in fault_types):
        return fail("invalid_type:fault_types")
    judgment["fault_types"] = [v.strip() for v in fault_types if v.strip()]

    conf = obj["confidence"]
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return fail("invalid_type:confidence")
    conf = float(conf)
    if 1.0 < conf <= 100.0:
        conf = conf / 100.0
    if not (0.0 <= conf <= 1.0):
        return fail("invalid_value:confidence")
    judgment["confidence"] = round(conf, 6)

    reason = obj["reason"]
    if not isinstance(reason, str):
        return fail("invalid_type:reason")
    judgment["reason"] = reason

    is_unclear = any(judgment[f] == "unclear" for f in VLM_FIELDS)
    return VLMEvidence(
        status="unclear" if is_unclear else "ok",
        judgment=judgment,
        raw_text=text,
        parse_error=None,
        response_id=response_id,
        prompt_hash=prompt_hash,
        model=model,
        request_id=request_id,
        attempts=attempts,
    )


def call_vlm(client, request: VlmRequest, config, *, model_hint: str | None = None) -> VLMEvidence:
    """Call the hook with retries limited to parse/timeout/transport errors."""
    attempts = 0
    last: VLMEvidence | None = None
    max_attempts = 1 + int(config.vlm_max_retries)
    for _ in range(max_attempts):
        attempts += 1
        try:
            raw = client.review(request)
        except Exception as exc:  # noqa: BLE001 - record, never invent a judgment
            raw = VlmRawResponse(text=None, response_id=None, error=f"{type(exc).__name__}: {exc}")
        if raw is None:
            raw = VlmRawResponse(text=None, error="client_returned_none")
        if raw.timed_out:
            last = VLMEvidence(
                status="timeout",
                raw_text=raw.text,
                errors=("vlm_timeout",),
                response_id=raw.response_id,
                prompt_hash=request.prompt_hash,
                model=model_hint,
                request_id=request.request_id,
                attempts=attempts,
            )
        elif raw.error:
            last = VLMEvidence(
                status="error",
                raw_text=raw.text,
                errors=(str(raw.error),),
                response_id=raw.response_id,
                prompt_hash=request.prompt_hash,
                model=model_hint,
                request_id=request.request_id,
                attempts=attempts,
            )
        else:
            last = parse_vlm_response(
                raw.text,
                response_id=raw.response_id,
                prompt_hash=request.prompt_hash,
                model=model_hint,
                request_id=request.request_id,
                attempts=attempts,
            )
        if last.status not in ("parse_error", "timeout", "error"):
            break
    assert last is not None
    return last


def vlm_required(config, cv_status: str) -> bool:
    """Whether the VLM hook must be consulted for a CV outcome."""
    if config.vlm_mode == "off":
        return False
    if config.vlm_mode == "always":
        return True
    return cv_status in ("accept", "unresolved")


def _overlay(image: np.ndarray, mask: np.ndarray, color=(255, 0, 255)) -> np.ndarray:
    out = np.asarray(image).copy()
    out[np.asarray(mask, dtype=bool)] = np.asarray(color, dtype=out.dtype)
    return out


def make_request(
    *,
    context,
    operation,
    applied,
    iteration: int,
    model_hint: str | None = None,
) -> VlmRequest:
    """Build the VLM audit package (prompt + before/after masks + overlays)."""
    spec = context.specs[operation.target_object_id]
    prompt = build_prompt(
        operation_type=operation.operation_type,
        n_pixels=operation.n_pixels,
        object_id=operation.target_object_id,
        kind=spec.kind,
        panel=spec.panel,
    )
    before_mask = context.masks[operation.target_object_id].copy()
    after_mask = applied.after_context.masks[operation.target_object_id].copy()
    h, w = context.shape
    ys = [p[0] for p in operation.pixel_indices]
    xs = [p[1] for p in operation.pixel_indices]
    pad = 4
    bbox = (
        max(0, min(ys) - pad),
        max(0, min(xs) - pad),
        min(h - 1, max(ys) + pad),
        min(w - 1, max(xs) + pad),
    )
    before_overlay = after_overlay = side_by_side = None
    if context.image is not None:
        before_overlay = _overlay(context.image, before_mask)
        after_overlay = _overlay(context.image, after_mask)
        side_by_side = np.concatenate(
            [before_overlay[bbox[0] : bbox[2] + 1, bbox[1] : bbox[3] + 1],
             np.full((bbox[2] - bbox[0] + 1, 2, 3), 255, dtype=np.uint8),
             after_overlay[bbox[0] : bbox[2] + 1, bbox[1] : bbox[3] + 1]],
            axis=1,
        )
    request_id = f"vlm-{context.case_id}-{operation.operation_id}-it{iteration}"
    return VlmRequest(
        request_id=request_id,
        case_id=context.case_id,
        object_id=operation.target_object_id,
        kind=spec.kind,
        panel=spec.panel,
        operation_id=operation.operation_id,
        operation_type=operation.operation_type,
        iteration=iteration,
        prompt=prompt,
        prompt_hash=sha256_text(prompt),
        before_mask=before_mask,
        after_mask=after_mask,
        before_overlay=before_overlay,
        after_overlay=after_overlay,
        side_by_side=side_by_side,
        patch_bbox=bbox,
        metadata={
            "model_hint": model_hint,
            "before_state_hash": context.state_hash(),
            "after_state_hash": applied.after_context.state_hash(),
            "operation_hash": operation.operation_hash(),
            "prompt_template_hash": prompt_template_hash(),
        },
    )
