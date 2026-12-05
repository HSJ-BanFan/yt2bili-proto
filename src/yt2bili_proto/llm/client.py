"""OpenAI-compatible LLM transport seam, thinking-tag cleanup, retries, and truncation handling."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import fields
from typing import Any, Protocol, runtime_checkable

from ..config import (
    INDEX_API_URL,
    INDEX_CALL_DEFAULTS,
    INDEX_USER_AGENT,
    LLMConfig,
    LLMRequestRejectedError,
    StageLLMParams,
    _is_index_endpoint,
    _model_supports_temperature,
    _normalize_chat_url,
    resolve_llm_config,
    resolve_thinking_payload,
    sanitize_llm_config_for_report,
    sanitize_llm_error,
    stage_call_kwargs,
    validate_extra_body,
)
from ..utils import sha256_obj
from .tracker import LLMCallTracker

_THOUGHT_TAG_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE)

_CONTEXT_LENGTH_ERROR_MARKERS = (
    "context length",
    "maximum context",
    "too many tokens",
    "prompt is too long",
    "input is too long",
    "token limit",
)


class LLMOutputTruncatedError(RuntimeError):
    """Raised when the provider finishes with finish_reason='length' before completing the response."""


def _strip_thought_tags(text: str) -> str:
    """Defensively strip leaked <thought>...</thought> or <think>...</think> blocks (e.g. Gemma-4 / R1)."""
    if not text:
        return ""
    cleaned = _THOUGHT_TAG_RE.sub("", text)
    cleaned = re.sub(r"<(?:thought|think)>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _is_context_length_error(detail: str) -> bool:
    low = detail.lower()
    return any(marker in low for marker in _CONTEXT_LENGTH_ERROR_MARKERS)


def _llm_cache_settings(cfg: LLMConfig) -> dict[str, str]:
    safe = sanitize_llm_config_for_report(cfg)
    safe.pop("max_concurrency", None)
    for params in safe["stages"].values():
        params.pop("max_concurrency", None)
    safe["stages"] = {
        name: params
        for name, params in safe["stages"].items()
        if any(value is not None for value in params.values())
    }
    configured = (
        safe["stages"]
        or cfg.extra_body
        or any(getattr(cfg, f.name) is not None for f in fields(StageLLMParams) if f.name != "max_concurrency")
        or cfg.base_url != safe["base_url"]
        or cfg.supports_temperature != _model_supports_temperature(cfg.model)
        or cfg.enable_thinking_false != _is_index_endpoint(cfg.base_url)
        or cfg.thinking_protocol != "auto"
    )
    if configured:
        return {"llm_settings": sha256_obj({"config": safe, "base_url": cfg.base_url, "extra_body": cfg.extra_body})}
    return {}


def _parse_json_lenient(raw: str) -> Any:
    text = _strip_thought_tags(raw).strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for open_c, close_c in (("{", "}"), ("[", "]")):
            i = text.find(open_c)
            j = text.rfind(close_c)
            if i != -1 and j > i:
                try:
                    return json.loads(text[i : j + 1])
                except json.JSONDecodeError:
                    pass
        raise


@runtime_checkable
class LLMTransport(Protocol):
    """Explicit transport seam for OpenAI-compatible chat completions."""

    def complete(
        self,
        prompt: str,
        *,
        llm_config: LLMConfig | None = None,
        model_override: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int | None = None,
        timeout: float | None = None,
        retry_on_timeout: bool = True,
        tracker: LLMCallTracker | None = None,
        tier: str = "tier1",
        stage: str = "translate",
        cue_count: int = 1,
        system_prompt: str | None = None,
    ) -> str: ...


class UrllibLLMClient:
    """Default stdlib urllib transport supporting retries, thinking payloads, and secret redaction."""

    def complete(
        self,
        prompt: str,
        *,
        llm_config: LLMConfig | None = None,
        model_override: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        retries: int | None = None,
        timeout: float | None = None,
        retry_on_timeout: bool = True,
        tracker: LLMCallTracker | None = None,
        tier: str = "tier1",
        stage: str = "translate",
        cue_count: int = 1,
        system_prompt: str | None = None,
    ) -> str:
        cfg = llm_config or resolve_llm_config()
        endpoint = _normalize_chat_url(cfg.base_url)
        model_name = model_override or cfg.model
        allow_temp = cfg.supports_temperature
        if model_override is not None:
            allow_temp = allow_temp and _model_supports_temperature(model_name)
        params = stage_call_kwargs(cfg, stage, cue_count)
        temperature = temperature if temperature is not None else params["temperature"]
        max_tokens = max_tokens if max_tokens is not None else params["max_tokens"]
        retries = retries if retries is not None else params["retries"]
        timeout = timeout if timeout is not None else params["timeout"]
        validate_extra_body(cfg.extra_body)
        thinking_payload = resolve_thinking_payload(cfg, stage)

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        payload.update(cfg.extra_body)
        if system_prompt is not None:
            payload["messages"].insert(0, {"role": "system", "content": system_prompt})
        if allow_temp:
            payload["temperature"] = temperature
        payload.update(thinking_payload)

        headers = {
            "Content-Type": "application/json",
            "User-Agent": cfg.user_agent or "yt2bili-proto/1.0",
        }
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        last_err: Exception | None = None
        non_recoverable_http = False
        t0 = time.time()
        for attempt in range(retries):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    choice = data["choices"][0]
                    finish_reason = str(choice.get("finish_reason") or "").strip().lower()
                    raw_content = ((choice.get("message") or {}).get("content") or "").strip()
                    if finish_reason == "length":
                        trunc_err = LLMOutputTruncatedError(
                            sanitize_llm_error(
                                f"LLM response truncated (finish_reason=length, stage={stage}, "
                                f"max_tokens={max_tokens}, content_chars={len(raw_content)})",
                                cfg,
                            )
                        )
                        if tracker is not None:
                            tracker.record(
                                tier=tier,
                                stage=stage,
                                model=sanitize_llm_error(model_name, cfg),
                                cue_count=cue_count,
                                latency_s=time.time() - t0,
                                prompt_chars=len(prompt),
                                response_chars=len(raw_content),
                                ok=False,
                            )
                        raise trunc_err
                    content = _strip_thought_tags(raw_content)
                    if tracker is not None:
                        tracker.record(
                            tier=tier,
                            stage=stage,
                            model=sanitize_llm_error(model_name, cfg),
                            cue_count=cue_count,
                            latency_s=time.time() - t0,
                            prompt_chars=len(prompt),
                            response_chars=len(content),
                            ok=True,
                        )
                    return content
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:350]
                except Exception:
                    pass
                if exc.code == 400 and "temperature" in detail.lower() and "temperature" in payload:
                    payload.pop("temperature", None)
                    continue
                last_err = RuntimeError(f"HTTP {exc.code}: {detail}" if detail else str(exc))
                if exc.code in (400, 422):
                    non_recoverable_http = not _is_context_length_error(detail)
                    break
                if exc.code in (408, 504) and not retry_on_timeout:
                    break
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
            except TimeoutError as exc:
                last_err = exc
                if not retry_on_timeout:
                    break
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
            except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
                last_err = exc
                if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError) and not retry_on_timeout:
                    break
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))

        if tracker is not None:
            tracker.record(
                tier=tier,
                stage=stage,
                model=sanitize_llm_error(model_name, cfg),
                cue_count=cue_count,
                latency_s=time.time() - t0,
                prompt_chars=len(prompt),
                response_chars=0,
                ok=False,
            )
        safe_endpoint = sanitize_llm_config_for_report(cfg)["base_url"]
        message = f"LLM API call failed ({model_name} @ {safe_endpoint}): {last_err}"
        safe_message = sanitize_llm_error(message, cfg)
        if non_recoverable_http:
            raise LLMRequestRejectedError(safe_message) from None
        raise RuntimeError(safe_message) from None

    def __call__(self, prompt: str, **kwargs: Any) -> str:
        return self.complete(prompt, **kwargs)


DEFAULT_LLM_CLIENT = UrllibLLMClient()


def invoke_llm_transport(
    transport: LLMTransport | Callable[..., str] | None,
    prompt: str,
    **kwargs: Any,
) -> str:
    """Invoke either an injected LLMTransport, a legacy callable hook, or DEFAULT_LLM_CLIENT."""
    if transport is None:
        return DEFAULT_LLM_CLIENT.complete(prompt, **kwargs)
    if callable(transport):
        return transport(prompt, **kwargs)
    return transport.complete(prompt, **kwargs)


def call_llm_api(
    prompt: str,
    *,
    llm_config: LLMConfig | None = None,
    model_override: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    retries: int | None = None,
    timeout: float | None = None,
    retry_on_timeout: bool = True,
    tracker: LLMCallTracker | None = None,
    tier: str = "tier1",
    stage: str = "translate",
    cue_count: int = 1,
    system_prompt: str | None = None,
) -> str:
    return DEFAULT_LLM_CLIENT.complete(
        prompt,
        llm_config=llm_config,
        model_override=model_override,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        retry_on_timeout=retry_on_timeout,
        timeout=timeout,
        tracker=tracker,
        tier=tier,
        stage=stage,
        cue_count=cue_count,
        system_prompt=system_prompt,
    )


def call_index_api(
    model: str,
    prompt: str,
    *,
    temperature: float = INDEX_CALL_DEFAULTS.temperature,
    max_tokens: int = INDEX_CALL_DEFAULTS.max_tokens,
    retries: int = INDEX_CALL_DEFAULTS.retries,
    timeout: float = LLMConfig.timeout,
    tracker: LLMCallTracker | None = None,
    stage: str = "homura",
    cue_count: int = 1,
    system_prompt: str | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
) -> str:
    """Direct call to Bilibili free Index endpoint (used for free Homura-9B fallback)."""
    cfg = LLMConfig(
        base_url=INDEX_API_URL,
        api_key="",
        model=model,
        user_agent=INDEX_USER_AGENT,
        enable_thinking_false=True,
        supports_temperature=True,
        timeout=timeout,
    )
    return invoke_llm_transport(
        llm_client,
        prompt,
        llm_config=cfg,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        tracker=tracker,
        tier="tier2-free",
        stage=stage,
        cue_count=cue_count,
        system_prompt=system_prompt,
    )
