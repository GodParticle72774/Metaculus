# SPDX-License-Identifier: MIT
"""U.S.-only tiered LLM fallback router with paid OpenAI isolation."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import functools
import json
import os
from typing import Any, Callable
from urllib.parse import urlparse
from weakref import WeakKeyDictionary

import requests

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
OLLAMA_OPENAI_BASE_URL = "http://127.0.0.1:11434/v1"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

GEMINI_REST_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_MIN_MAX_TOKENS = 4096
OLLAMA_DEFAULT_NUM_CTX = 32768
DEFAULT_ALLOWED_TRIES = 3

TIER1A_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
)
TIER1A_GEMINI_FALLBACK_POOL = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
)
TIER1B_GROQ_MODELS = ("openai/gpt-oss-120b",)
TIER2_OLLAMA_MODELS = (
    "huihui_ai/gpt-oss-abliterated:20b",
    "gemma4:12b",
)

APPROVED_US_GEMINI_MODELS = frozenset(
    {
        *TIER1A_GEMINI_MODELS,
        *TIER1A_GEMINI_FALLBACK_POOL,
        "gemini-3.7-flash",
        "gemini-3.1-flash-lite",
    }
)
APPROVED_US_DIRECT_MODELS = frozenset(
    {
        *APPROVED_US_GEMINI_MODELS,
        *TIER1B_GROQ_MODELS,
        *TIER2_OLLAMA_MODELS,
    }
)
APPROVED_OPENROUTER_US_PREFIXES = (
    "openai/",
    "anthropic/",
    "google/",
    "x-ai/",
)
_OPENAI_ENV_PREFIX = "OPENAI_"
_PAID_OPENAI_HOST = "api." + "openai.com"
PAID_OPENAI_ENV_KEYS = (
    _OPENAI_ENV_PREFIX + "API_KEY",
    _OPENAI_ENV_PREFIX + "ORG_ID",
    _OPENAI_ENV_PREFIX + "ORGANIZATION",
    _OPENAI_ENV_PREFIX + "PROJECT",
    _OPENAI_ENV_PREFIX + "API_BASE",
    _OPENAI_ENV_PREFIX + "BASE_URL",
)

_LOOP_SEMAPHORES: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    WeakKeyDictionary()
)
_HTTP_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="metaculus-io")


async def run_in_thread(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Execute blocking I/O in a dedicated pool without touching loop._default_executor (Python 3.14 + nest_asyncio safe)."""
    loop = asyncio.get_running_loop()
    bound = functools.partial(func, *args, **kwargs)
    return await loop.run_in_executor(_HTTP_EXECUTOR, bound)


@dataclass(frozen=True)
class RouteCandidate:
    """Single U.S.-origin provider/model endpoint in the fallback chain."""

    tier: str
    provider: str
    model: str
    endpoint: str
    api_key: str
    serialize: bool


def scrub_paid_openai_env(environ: dict[str, str] | None = None) -> list[str]:
    """Remove paid direct OpenAI environment variables without reading or logging values."""
    target = os.environ if environ is None else environ
    removed: list[str] = []
    for key in PAID_OPENAI_ENV_KEYS:
        if key in target:
            del target[key]
            removed.append(key)
    return sorted(removed)


def assert_no_paid_openai_url(url: str) -> None:
    """Refuse any HTTP request targeting paid direct OpenAI endpoints."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host == _PAID_OPENAI_HOST or host.endswith(".openai.com"):
        raise ValueError(
            "Refusing direct paid OpenAI endpoint; use approved U.S. tiers"
        )


def sanitize_groq_reasoning_effort(effort: str | None) -> str:
    """Force valid Groq Harmony reasoning_effort ('low' default; never 'none')."""
    if effort is None:
        return "low"
    normalized = str(effort).strip().lower()
    if normalized in {"", "none"}:
        return "low"
    if normalized in {"low", "medium", "high"}:
        return normalized
    return "low"


def enforce_gemini_max_tokens(max_tokens: int | None) -> int:
    """Guarantee >= 4096 output/thinking token headroom for Gemini 3.x/4.x models."""
    if max_tokens is None:
        return GEMINI_MIN_MAX_TOKENS
    return max(GEMINI_MIN_MAX_TOKENS, int(max_tokens))


def discover_active_gemini_models(
    api_key: str, *, timeout: float = 12.0
) -> list[str]:
    """Query Gemini /v1beta/models and return approved active U.S. Flash/Hydrogen IDs in priority order."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        return []
    try:
        response = requests.get(
            GEMINI_REST_MODELS_URL,
            headers={"x-goog-api-key": cleaned_key},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:  # noqa: BLE001
        return []

    available: set[str] = set()
    for item in payload.get("models") or []:
        if not isinstance(item, dict):
            continue
        methods = item.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(item.get("name") or "").strip()
        model_id = raw_name[len("models/") :] if raw_name.startswith("models/") else raw_name
        if model_id in APPROVED_US_GEMINI_MODELS:
            available.add(model_id)

    return [model for model in TIER1A_GEMINI_FALLBACK_POOL if model in available]


def validate_us_model(model_name: str, *, tier: str = "direct") -> str:
    """Ensure model is an active Dec 2026 U.S.-origin model and not retired or foreign."""
    cleaned = model_name.strip()
    if not cleaned:
        raise ValueError("Model name cannot be empty")
    if tier == "tier0_openrouter":
        normalized = (
            cleaned[len("openrouter/") :]
            if cleaned.startswith("openrouter/")
            else cleaned
        )
        base_model = normalized.split(":", 1)[0].lower()
        if not any(base_model.startswith(p) for p in APPROVED_OPENROUTER_US_PREFIXES):
            raise ValueError(f"Unapproved non-U.S. OpenRouter vendor for model: {cleaned}")
        if base_model in {
            "google/gemini-2.5-flash",
            "google/gemini-2.5-flash-lite",
            "google/gemini-2.5-pro",
        } or "llama-3.3" in base_model:
            raise ValueError(f"Retired model rejected: {cleaned}")
        return normalized
    if cleaned not in APPROVED_US_DIRECT_MODELS:
        raise ValueError(f"Unapproved or retired model rejected: {cleaned}")
    return cleaned


def get_serial_llm_semaphore() -> asyncio.Semaphore:
    """Return an event-loop-scoped Semaphore(1) for local Ollama and Groq 8K TPM calls."""
    loop = asyncio.get_running_loop()
    semaphore = _LOOP_SEMAPHORES.get(loop)
    if semaphore is None:
        semaphore = asyncio.Semaphore(1)
        _LOOP_SEMAPHORES[loop] = semaphore
    return semaphore


def _parse_retry_after(response: requests.Response | None, *, fallback: float) -> float:
    if response is None:
        return fallback
    header = (response.headers or {}).get("Retry-After")
    if not header:
        return fallback
    try:
        delay = float(header)
    except (TypeError, ValueError):
        return fallback
    if delay < 0:
        return fallback
    return min(delay, 30.0)


def _extract_completion_text(data: dict[str, Any], *, provider: str) -> str:
    if provider == "ollama" and "message" in data:
        if data.get("done_reason") == "length":
            raise ValueError("LLM output was truncated; refusing incomplete forecast")
        content = (data.get("message") or {}).get("content")
        if not content:
            raise ValueError("LLM returned no answer content")
        return str(content)

    choices = data.get("choices") or []
    if not choices:
        raise ValueError("LLM returned no completion choices")
    completion = choices[0]
    if completion.get("finish_reason") == "length":
        raise ValueError("LLM output was truncated; refusing incomplete forecast")
    message = completion.get("message") or {}
    content = message.get("content")
    if not content:
        raise ValueError("LLM returned no answer content")
    text = str(content)
    if message.get("annotations"):
        text += "\nSource annotations: " + json.dumps(message["annotations"])
    return text


class FallbackRouter:
    """Tiered U.S.-only LLM router: Tier 0 OpenRouter -> Tier 1A Gemini -> Tier 1B Groq -> Tier 2 Ollama."""

    def __init__(
        self,
        *,
        profile: str = "local",
        allowed_tries: int = DEFAULT_ALLOWED_TRIES,
        base_backoff: float = 1.0,
        local_only: bool = False,
        timeout: float = 600.0,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        if allowed_tries < 1:
            raise ValueError("allowed_tries must be >= 1")
        self.profile = profile
        self.allowed_tries = int(allowed_tries)
        self.base_backoff = float(base_backoff)
        self.local_only = bool(local_only)
        self.timeout = float(timeout)
        self.sleep_fn = sleep_fn or asyncio.sleep

    def build_candidates(
        self, *, environ: dict[str, str] | None = None
    ) -> list[RouteCandidate]:
        """Construct ordered failover candidates strictly ignoring ambient paid OpenAI env keys."""
        env = os.environ if environ is None else environ
        candidates: list[RouteCandidate] = []

        if not self.local_only:
            openrouter_key = env.get("OPENROUTER_API_KEY", "").strip()
            if self.profile == "tournament" and openrouter_key:
                raw_model = env.get(
                    "TOURNAMENT_MODEL", "openrouter/openai/gpt-5:online"
                ).strip()
                or_model = validate_us_model(raw_model, tier="tier0_openrouter")
                candidates.append(
                    RouteCandidate(
                        tier="tier0_openrouter",
                        provider="openrouter",
                        model=or_model,
                        endpoint=f"{OPENROUTER_BASE_URL}/chat/completions",
                        api_key=openrouter_key,
                        serialize=False,
                    )
                )

            gemini_key = env.get("GEMINI_API_KEY", "").strip()
            if gemini_key:
                for gem_model in TIER1A_GEMINI_MODELS:
                    validated = validate_us_model(gem_model, tier="tier1a_gemini")
                    candidates.append(
                        RouteCandidate(
                            tier="tier1a_gemini",
                            provider="gemini",
                            model=validated,
                            endpoint=f"{GEMINI_OPENAI_BASE_URL}/chat/completions",
                            api_key=gemini_key,
                            serialize=False,
                        )
                    )

            groq_key = env.get("GROQ_API_KEY", "").strip()
            if groq_key:
                for groq_model in TIER1B_GROQ_MODELS:
                    validated = validate_us_model(groq_model, tier="tier1b_groq")
                    candidates.append(
                        RouteCandidate(
                            tier="tier1b_groq",
                            provider="groq",
                            model=validated,
                            endpoint=f"{GROQ_OPENAI_BASE_URL}/chat/completions",
                            api_key=groq_key,
                            serialize=True,
                        )
                    )

        for ollama_model in TIER2_OLLAMA_MODELS:
            validated = validate_us_model(ollama_model, tier="tier2_ollama")
            candidates.append(
                RouteCandidate(
                    tier="tier2_ollama",
                    provider="ollama",
                    model=validated,
                    endpoint=OLLAMA_CHAT_URL,
                    api_key="ollama",
                    serialize=True,
                )
            )

        return candidates

    def build_request_payload(
        self,
        candidate: RouteCandidate,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.5,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build provider-safe JSON payload enforcing num_ctx=32768, Gemini >=4096, and Groq 'low'."""
        assert_no_paid_openai_url(candidate.endpoint)
        validate_us_model(candidate.model, tier=candidate.tier)
        extra = dict(extra_body or {})

        if candidate.provider == "ollama":
            raw_options = dict(extra.pop("options", None) or {})
            num_ctx = max(
                OLLAMA_DEFAULT_NUM_CTX,
                int(raw_options.get("num_ctx", OLLAMA_DEFAULT_NUM_CTX)),
            )
            options: dict[str, Any] = {
                **raw_options,
                "num_ctx": num_ctx,
                "temperature": temperature,
            }
            if max_tokens is not None:
                options.setdefault("num_predict", int(max_tokens))
            payload: dict[str, Any] = {
                "model": candidate.model,
                "messages": messages,
                "stream": False,
                "think": bool(extra.get("think", False)),
                "options": options,
            }
            if response_format and response_format.get("type") == "json_object":
                payload["format"] = "json"
            return payload

        extra.pop("think", None)
        extra.pop("options", None)
        requested_effort = extra.pop("reasoning_effort", None)

        payload = {
            "model": candidate.model,
            "messages": messages,
            "temperature": temperature,
            **extra,
        }

        if candidate.provider == "gemini":
            payload["max_tokens"] = enforce_gemini_max_tokens(max_tokens)
        elif max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)

        if response_format:
            payload["response_format"] = response_format

        if candidate.provider == "groq" or "gpt-oss-120b" in candidate.model:
            payload["reasoning_effort"] = sanitize_groq_reasoning_effort(
                requested_effort
            )
        elif requested_effort is not None:
            payload["reasoning_effort"] = requested_effort

        return payload

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.5,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        environ: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute chat completion with 429/5xx exponential backoff and tier failover."""
        candidates = self.build_candidates(environ=environ)
        if not candidates:
            raise RuntimeError("No U.S. fallback model candidates available")

        failures: list[str] = []
        total_attempts = 0
        tried_gemini_models: set[str] = set()
        dynamic_gemini_checked = False
        queue = list(candidates)
        idx = 0

        while idx < len(queue):
            candidate = queue[idx]
            idx += 1
            if candidate.provider == "gemini":
                tried_gemini_models.add(candidate.model)
            assert_no_paid_openai_url(candidate.endpoint)
            payload = self.build_request_payload(
                candidate,
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                extra_body=extra_body,
            )
            headers: dict[str, str] = {"Content-Type": "application/json"}
            if candidate.provider != "ollama":
                headers["Authorization"] = "Bearer " + candidate.api_key

            guard = get_serial_llm_semaphore() if candidate.serialize else nullcontext()
            async with guard:
                for attempt in range(self.allowed_tries):
                    total_attempts += 1
                    response: requests.Response | None = None
                    try:
                        response = await run_in_thread(
                            requests.post,
                            candidate.endpoint,
                            json=payload,
                            headers=headers,
                            timeout=self.timeout,
                        )
                    except (requests.Timeout, requests.ConnectionError) as net_err:
                        if attempt + 1 < self.allowed_tries:
                            delay = self.base_backoff * (2**attempt)
                            await self.sleep_fn(delay)
                            continue
                        failures.append(
                            f"{candidate.tier}:{candidate.model} ({type(net_err).__name__})"
                        )
                        break

                    status = response.status_code
                    if 200 <= status < 300:
                        try:
                            text = _extract_completion_text(
                                response.json(), provider=candidate.provider
                            )
                        except (ValueError, KeyError, TypeError) as parse_err:
                            failures.append(
                                f"{candidate.tier}:{candidate.model} ({type(parse_err).__name__})"
                            )
                            break
                        return {
                            "content": text,
                            "tier": candidate.tier,
                            "provider": candidate.provider,
                            "model": candidate.model,
                            "attempts": total_attempts,
                        }

                    if status == 429 or 500 <= status < 600:
                        if attempt + 1 < self.allowed_tries:
                            fallback_delay = self.base_backoff * (2**attempt)
                            delay = _parse_retry_after(
                                response, fallback=fallback_delay
                            )
                            await self.sleep_fn(delay)
                            continue
                        failures.append(
                            f"{candidate.tier}:{candidate.model} (HTTP {status} after {self.allowed_tries} tries)"
                        )
                        break

                    failures.append(f"{candidate.tier}:{candidate.model} (HTTP {status})")
                    if (
                        candidate.provider == "gemini"
                        and status == 404
                        and not dynamic_gemini_checked
                    ):
                        dynamic_gemini_checked = True
                        discovered = await run_in_thread(
                            discover_active_gemini_models, candidate.api_key
                        )
                        extra_candidates = [
                            RouteCandidate(
                                tier="tier1a_gemini",
                                provider="gemini",
                                model=validate_us_model(m, tier="tier1a_gemini"),
                                endpoint=candidate.endpoint,
                                api_key=candidate.api_key,
                                serialize=False,
                            )
                            for m in discovered
                            if m not in tried_gemini_models
                            and all(
                                q.model != m for q in queue[idx:] if q.provider == "gemini"
                            )
                        ]
                        if extra_candidates:
                            queue[idx:idx] = extra_candidates
                    break

        raise RuntimeError(
            "All U.S. fallback tiers failed: " + "; ".join(failures)
        )

    async def invoke_text(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.5,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        environ: dict[str, str] | None = None,
    ) -> str:
        """Convenience wrapper returning completion content string."""
        result = await self.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            extra_body=extra_body,
            environ=environ,
        )
        return str(result["content"])
