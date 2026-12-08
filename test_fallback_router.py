# SPDX-License-Identifier: MIT
"""Offline unit tests for U.S.-only tiered model routing and paid OpenAI isolation."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import requests

from fallback_router import (
    GEMINI_MIN_MAX_TOKENS,
    OLLAMA_CHAT_URL,
    OLLAMA_DEFAULT_NUM_CTX,
    FallbackRouter,
    assert_no_paid_openai_url,
    enforce_gemini_max_tokens,
    sanitize_groq_reasoning_effort,
    scrub_paid_openai_env,
    validate_us_model,
)


def _mock_response(status_code=200, body=None, headers=None):
    return SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        json=lambda: body if body is not None else {},
    )


class FallbackRouterTests(unittest.IsolatedAsyncioTestCase):
    def test_scrub_paid_openai_env_removes_keys_without_exposing_values(self):
        env = {
            "OPENAI_API_KEY": "sk-do-not-touch",
            "OPENAI_ORG_ID": "org-123",
            "OPENAI_BASE_URL": "https://api.openai.com/v1",
            "GEMINI_API_KEY": "gem-free",
        }
        removed = scrub_paid_openai_env(env)
        self.assertEqual(
            removed, ["OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID"]
        )
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertEqual(env["GEMINI_API_KEY"], "gem-free")

    def test_paid_openai_url_is_refused(self):
        for bad_url in [
            "https://api.openai.com/v1/chat/completions",
            "https://us.api.openai.com/v1",
        ]:
            with self.assertRaises(ValueError):
                assert_no_paid_openai_url(bad_url)
        assert_no_paid_openai_url("https://api.groq.com/openai/v1/chat/completions")
        assert_no_paid_openai_url(OLLAMA_CHAT_URL)

    def test_groq_reasoning_effort_never_allows_none(self):
        for raw in [None, "", "none", "NONE", "invalid"]:
            self.assertEqual(sanitize_groq_reasoning_effort(raw), "low")
        self.assertEqual(sanitize_groq_reasoning_effort("medium"), "medium")
        self.assertEqual(sanitize_groq_reasoning_effort("high"), "high")

    def test_gemini_max_tokens_enforces_4096_headroom(self):
        self.assertEqual(enforce_gemini_max_tokens(None), GEMINI_MIN_MAX_TOKENS)
        self.assertEqual(enforce_gemini_max_tokens(512), 4096)
        self.assertEqual(enforce_gemini_max_tokens(8192), 8192)

    def test_validate_us_model_blocks_foreign_and_retired_models(self):
        for approved in [
            "huihui_ai/gpt-oss-abliterated:20b",
            "gemma4:12b",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "openai/gpt-oss-120b",
        ]:
            self.assertEqual(validate_us_model(approved), approved)

        self.assertEqual(
            validate_us_model(
                "openrouter/openai/gpt-5:online", tier="tier0_openrouter"
            ),
            "openai/gpt-5:online",
        )
        for rejected in [
            "deepseek-r1",
            "qwen3-235b",
            "moonshot-k2",
            "gemini-2.5-pro",
            "gemini-2.5-flash-lite",
        ]:
            with self.assertRaises(ValueError):
                validate_us_model(rejected)
        with self.assertRaises(ValueError):
            validate_us_model(
                "openrouter/deepseek/deepseek-chat", tier="tier0_openrouter"
            )

    def test_tier0_openrouter_only_included_for_tournament_profile(self):
        env = {
            "OPENAI_API_KEY": "sk-ambient-windows-key",
            "OPENROUTER_API_KEY": "or-key",
            "GEMINI_API_KEY": "gem-key",
            "GROQ_API_KEY": "groq-key",
        }
        free_candidates = FallbackRouter(profile="free").build_candidates(environ=env)
        self.assertEqual(
            [c.tier for c in free_candidates],
            [
                "tier1a_gemini",
                "tier1a_gemini",
                "tier1a_gemini",
                "tier1b_groq",
                "tier2_ollama",
                "tier2_ollama",
            ],
        )
        # Ensure ambient OPENAI_API_KEY was completely ignored across all candidates
        self.assertTrue(
            all(c.api_key != "sk-ambient-windows-key" for c in free_candidates)
        )

        tourn_candidates = FallbackRouter(profile="tournament").build_candidates(
            environ=env
        )
        self.assertEqual(tourn_candidates[0].tier, "tier0_openrouter")
        self.assertEqual(tourn_candidates[0].api_key, "or-key")

    def test_payload_builders_enforce_tier_specific_guards(self):
        router = FallbackRouter(profile="free")
        env = {"GEMINI_API_KEY": "gem-key", "GROQ_API_KEY": "groq-key"}
        candidates = router.build_candidates(environ=env)
        gem_cand = next(c for c in candidates if c.provider == "gemini")
        groq_cand = next(c for c in candidates if c.provider == "groq")
        ollama_cand = next(c for c in candidates if c.provider == "ollama")

        messages = [{"role": "user", "content": "Forecast JSON"}]

        gem_payload = router.build_request_payload(
            gem_cand, messages, max_tokens=1024
        )
        self.assertEqual(gem_payload["max_tokens"], 4096)

        groq_payload = router.build_request_payload(
            groq_cand,
            messages,
            extra_body={"reasoning_effort": "none", "think": False},
        )
        self.assertEqual(groq_payload["reasoning_effort"], "low")
        self.assertNotIn("think", groq_payload)

        ollama_payload = router.build_request_payload(
            ollama_cand,
            messages,
            max_tokens=2048,
            response_format={"type": "json_object"},
            extra_body={"think": False, "options": {"num_ctx": 4096}},
        )
        self.assertEqual(
            ollama_payload["options"]["num_ctx"], OLLAMA_DEFAULT_NUM_CTX
        )
        self.assertEqual(ollama_payload["options"]["num_predict"], 2048)
        self.assertEqual(ollama_payload["format"], "json")
        self.assertIs(ollama_payload["stream"], False)

    async def test_exponential_backoff_and_clean_tier_failover(self):
        sleeps = []

        async def fake_sleep(delay):
            sleeps.append(delay)

        router = FallbackRouter(
            profile="free", allowed_tries=3, base_backoff=0.5, sleep_fn=fake_sleep
        )
        env = {
            "OPENAI_API_KEY": "sk-must-ignore",
            "GROQ_API_KEY": "groq-key",
        }
        # Groq fails 3 times with 429, then fails over to local Ollama primary which succeeds
        responses = [
            _mock_response(429, headers={"Retry-After": "1.5"}),
            _mock_response(503),
            _mock_response(503),
            _mock_response(
                200,
                body={
                    "done_reason": "stop",
                    "message": {
                        "content": '{"reasoning":"Local fallback ok","probability":0.42}'
                    },
                },
            ),
        ]
        calls = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append((url, json, headers))
            return responses[len(calls) - 1]

        with patch("fallback_router.requests.post", side_effect=fake_post):
            result = await router.complete(
                [{"role": "user", "content": "Test"}],
                extra_body={"reasoning_effort": "none"},
                environ=env,
            )

        self.assertEqual(result["tier"], "tier2_ollama")
        self.assertEqual(result["model"], "huihui_ai/gpt-oss-abliterated:20b")
        self.assertEqual(result["attempts"], 4)
        self.assertEqual(sleeps, [1.5, 1.0])
        # Verify Groq attempts forced reasoning_effort="low" and Ollama passed num_ctx=32768
        self.assertEqual(calls[0][1]["reasoning_effort"], "low")
        self.assertEqual(calls[3][0], OLLAMA_CHAT_URL)
        self.assertEqual(calls[3][1]["options"]["num_ctx"], 32768)

    async def test_semaphore_serializes_concurrent_ollama_calls(self):
        router = FallbackRouter(
            profile="local", allowed_tries=1, local_only=True, sleep_fn=AsyncMock()
        )
        active = 0
        peak_active = 0

        async def fake_to_thread(fn, *args, **kwargs):
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            await asyncio.sleep(0.01)
            active -= 1
            return _mock_response(
                200,
                body={"done_reason": "stop", "message": {"content": '{"ok":true}'}},
            )

        with patch("fallback_router.run_in_thread", side_effect=fake_to_thread):
            outputs = await asyncio.gather(
                router.invoke_text([{"role": "user", "content": "s1"}]),
                router.invoke_text([{"role": "user", "content": "s2"}]),
                router.invoke_text([{"role": "user", "content": "s3"}]),
            )
        self.assertEqual(len(outputs), 3)
        self.assertEqual(peak_active, 1)

    async def test_connection_errors_retry_and_failover(self):
        sleeps = []
        router = FallbackRouter(
            profile="local",
            allowed_tries=2,
            base_backoff=0.25,
            local_only=True,
            sleep_fn=lambda d: sleeps.append(d) or asyncio.sleep(0),
        )
        attempt_counter = {"n": 0}

        def fake_post(url, **kwargs):
            attempt_counter["n"] += 1
            if attempt_counter["n"] <= 2:
                raise requests.ConnectionError("primary model loading")
            return _mock_response(
                200,
                body={
                    "done_reason": "stop",
                    "message": {"content": '{"reasoning":"gemma secondary","probability":0.5}'},
                },
            )

        with patch("fallback_router.requests.post", side_effect=fake_post):
            res = await router.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(res["model"], "gemma4:12b")
        self.assertEqual(sleeps, [0.25])

    async def test_gemini_404_triggers_dynamic_model_list_fallback(self):
        router = FallbackRouter(
            profile="cloud", allowed_tries=1, base_backoff=0.0, sleep_fn=AsyncMock()
        )
        env = {"GEMINI_API_KEY": "gem-key"}
        seen_models = []

        def fake_post(url, *, json=None, headers=None, timeout=None):
            seen_models.append(json["model"])
            if json["model"] == "gemini-3.5-flash-lite":
                return _mock_response(404)
            if json["model"] == "gemini-3.6-flash":
                return _mock_response(
                    200,
                    body={
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": '{"reasoning":"Dynamic fallback","probability":0.55}'
                                },
                            }
                        ]
                    },
                )
            return _mock_response(503)

        models_resp = SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {
                "models": [
                    {
                        "name": "models/gemini-3.6-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    }
                ]
            },
        )
        with patch("fallback_router.requests.post", side_effect=fake_post), patch(
            "fallback_router.requests.get", return_value=models_resp
        ) as get_mock:
            result = await router.complete(
                [{"role": "user", "content": "Forecast"}], environ=env
            )
        self.assertEqual(result["tier"], "tier1a_gemini")
        self.assertEqual(result["model"], "gemini-3.6-flash")
        self.assertEqual(seen_models[:2], ["gemini-3.5-flash-lite", "gemini-3.6-flash"])
        get_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
