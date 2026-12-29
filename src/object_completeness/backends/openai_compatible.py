"""OpenAI-compatible text and vision clients for local or hosted models.

The client uses only the Python standard library. It accepts a service root, a
/v1 root, or a full /chat/completions URL. API keys are read from environment
variables or an ignored local configuration file and are never written to logs.
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ModelConfig:
    """Connection settings for one text or vision model."""

    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 300.0
    headers: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url is required")
        if not self.model.strip():
            raise ValueError("model is required")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")

    @property
    def chat_completions_url(self) -> str:
        base = self.base_url.strip().rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return base + "/chat/completions"
        return base + "/v1/chat/completions"

    @classmethod
    def from_env(cls, prefix: str, *, timeout_s: float = 300.0) -> "ModelConfig":
        """Create a configuration from PREFIX_BASE_URL, PREFIX_MODEL and PREFIX_API_KEY."""
        prefix = prefix.upper().rstrip("_")
        return cls(
            base_url=os.environ[f"{prefix}_BASE_URL"],
            model=os.environ[f"{prefix}_MODEL"],
            api_key=os.environ.get(f"{prefix}_API_KEY") or None,
            timeout_s=timeout_s,
        )

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ModelConfig":
        """Read JSON settings; api_key_env takes precedence over api_key."""
        data = dict(values)
        key_env = data.pop("api_key_env", None)
        if key_env:
            data["api_key"] = os.environ.get(str(key_env)) or None
        allowed = {"base_url", "model", "api_key", "timeout_s", "headers"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown model settings: {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class ChatResponse:
    """Normalized response plus the provider's original JSON object."""

    text: str
    response_id: str | None
    model: str | None
    raw: Mapping[str, Any]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return "" if content is None else str(content)


class OpenAICompatibleClient:
    """One immutable, thread-safe client for text and image chat requests."""

    def __init__(self, config: ModelConfig):
        self.config = config

    @property
    def endpoint(self) -> str:
        return self.config.chat_completions_url

    def public_description(self) -> dict[str, Any]:
        """Safe metadata for run manifests; excludes credentials and custom headers."""
        return {
            "interface": "openai-compatible",
            "base_url": self.config.base_url,
            "chat_completions_url": self.endpoint,
            "model": self.config.model,
            "timeout_s": self.config.timeout_s,
        }

    def _headers(self) -> dict[str, str]:
        result = {"Content-Type": "application/json", "Accept": "application/json"}
        result.update({str(k): str(v) for k, v in self.config.headers.items()})
        if self.config.api_key:
            result["Authorization"] = f"Bearer {self.config.api_key}"
        return result

    def post_chat_raw(self, payload: Mapping[str, Any]) -> str:
        """POST one chat payload and return the unmodified response body."""
        body = dict(payload)
        body.setdefault("model", self.config.model)
        body.setdefault("stream", False)
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                return response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code}: {detail}") from exc

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 800,
        seed: int | None = None,
        top_p: float | None = None,
        response_format: Mapping[str, Any] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = seed
        if top_p is not None:
            payload["top_p"] = top_p
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        if extra_body:
            payload.update(extra_body)
        raw = json.loads(self.post_chat_raw(payload))
        choices = raw.get("choices") or []
        if not choices:
            raise ValueError("Model response contains no choices")
        text = _message_text((choices[0].get("message") or {}).get("content"))
        return ChatResponse(text=text, response_id=raw.get("id"), model=raw.get("model"), raw=raw)

    def chat_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs)

    def chat_with_image(
        self,
        prompt: str,
        image: str | Path | bytes,
        *,
        mime_type: str = "image/png",
        **kwargs: Any,
    ) -> ChatResponse:
        """Send one local image as a data URL in an image_url message part."""
        data = image if isinstance(image, bytes) else Path(image).read_bytes()
        encoded = base64.b64encode(data).decode("ascii")
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
            ],
        }]
        return self.chat(messages, **kwargs)

    def review(self, request: Any):
        """Adapt a revision VlmRequest to the common image-chat interface."""
        from object_completeness.vlm import VlmRawResponse

        array = request.side_by_side
        if array is None:
            array = request.after_overlay
        if array is None:
            raise ValueError("The review request contains no image overlay")
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="PNG")
        response = self.chat_with_image(
            request.prompt,
            buffer.getvalue(),
            temperature=0.0,
            max_tokens=500,
        )
        return VlmRawResponse(text=response.text, response_id=response.response_id)


def load_model_clients(path: str | Path) -> dict[str, OpenAICompatibleClient]:
    """Load named clients from a JSON file with top-level llm and vlm sections."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        name: OpenAICompatibleClient(ModelConfig.from_dict(data[name]))
        for name in ("llm", "vlm")
        if name in data
    }
