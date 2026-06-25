from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional


DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
VLM_MODEL = os.getenv("VLM_MODEL", "")
VLM_MODEL_STRONG = os.getenv("VLM_MODEL_STRONG", "qwen3-vl-32b-thinking")
LLM_MODEL = os.getenv("LLM_MODEL", "")


class LLMClientError(RuntimeError):
    """Raised when a configured model backend cannot return a valid result."""


class LLMClient:
    def __init__(
        self,
        backend: str,
        metadata_path: Path | str,
        local_handlers: Optional[Mapping[str, Callable[..., Any]]] = None,
    ) -> None:
        if backend not in {"api", "local"}:
            raise ValueError(f"backend must be 'api' or 'local', got {backend!r}")
        self.backend = backend
        self.metadata_path = Path(metadata_path)
        self._local_handlers = dict(local_handlers or {})
        self._counts: Counter[str] = Counter()
        self._client: Any = None

    @property
    def call_counts(self) -> Dict[str, int]:
        return dict(self._counts)

    def _api_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise LLMClientError("DASHSCOPE_API_KEY is required for --backend api")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMClientError("openai package is required for --backend api") from exc
        self._client = OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)
        return self._client

    def request_json(
        self,
        task: str,
        model: str,
        messages: list[dict[str, Any]],
        local_payload: Optional[Mapping[str, Any]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self.backend == "local":
            handler = self._local_handlers.get(task)
            if handler is None:
                raise LLMClientError(f"local handler is not registered for task {task!r}")
            result = handler(messages=messages, **dict(local_payload or {}))
            if not isinstance(result, dict):
                raise LLMClientError(f"local handler {task!r} must return a JSON object")
            result = dict(result)
            result["_backend"] = "local"
            return result

        if not model:
            raise LLMClientError(f"model identifier is not configured for task {task!r}")
        try:
            api_client = self._api_client()
            self._counts[model] += 1
            response = api_client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                **kwargs,
            )
            content = response.choices[0].message.content
            result = json.loads(content)
        except LLMClientError:
            raise
        except (AttributeError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMClientError(f"model {model!r} returned invalid JSON") from exc
        finally:
            self.write_metadata()
        if not isinstance(result, dict):
            raise LLMClientError(f"model {model!r} must return a JSON object")
        result["_backend"] = "api"
        return result

    def write_metadata(self, extra: Optional[Mapping[str, Any]] = None) -> None:
        payload: dict[str, Any] = {
            "backend": self.backend,
            "api_call_counts": self.call_counts,
        }
        if extra:
            payload.update(extra)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
