# SPDX-License-Identifier: MIT
"""Offline safety, research cascade, throttling, and HOLD_MINIBENCH tests for bot.py."""

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from forecasting_tools import BinaryQuestion, NumericQuestion

from bot import (
    BASE_RATE_INSTRUCTION,
    HOLD_MINIBENCH,
    MAX_RESEARCH_CHARS,
    CompatibleLlm,
    GodParticleBot,
    GuardedClient,
    api_get,
    approved_post,
    asknews_credentials,
    calibrated_probability,
    enforce_minibench_hold,
    main,
    parse_binary_probability,
    parse_tournaments_arg,
    question_from_post,
    reset_api_get_throttle,
    run_forecasts,
    search_asknews,
    select_questions,
)


class SafetyTests(unittest.TestCase):
    def test_asknews_api_key_precedes_oauth(self):
        with patch.dict(
            "os.environ",
            {
                "ASKNEWS_API_KEY": " test-key ",
                "ASKNEWS_CLIENT_ID": "id",
                "ASKNEWS_SECRET": "secret",
            },
            clear=True,
        ):
            self.assertEqual(asknews_credentials(), {"api_key": "test-key"})

    def test_asknews_oauth_requires_both_fields(self):
        for values, expected in [
            (
                {
                    "ASKNEWS_API_KEY": " ",
                    "ASKNEWS_CLIENT_ID": "id",
                    "ASKNEWS_SECRET": "secret",
                },
                {"client_id": "id", "client_secret": "secret"},
            ),
            ({"ASKNEWS_CLIENT_ID": "id"}, {}),
            ({"ASKNEWS_SECRET": "secret"}, {}),
        ]:
            with patch.dict("os.environ", values, clear=True):
                self.assertEqual(asknews_credentials(), expected)

    def test_asknews_retries_and_archive_omits_hours_back(self):
        articles = [
            SimpleNamespace(article_url=url, source_id="source")
            for url in ["https://a.test/1", "https://a.test/2", "https://b.test/3"]
        ]
        response = SimpleNamespace(
            as_dicts=articles,
            usage=SimpleNamespace(credits=1),
            model_dump_json=lambda: '{"as_dicts": []}',
        )
        with patch.dict(
            "os.environ", {"ASKNEWS_API_KEY": "test-key"}, clear=True
        ), patch("asknews_sdk.AskNewsSDK") as sdk:
            search = sdk.return_value.__enter__.return_value.news.search_news
            search.return_value = response
            _, metadata = search_asknews("test query", n_articles=3)
            self.assertEqual(metadata["article_count"], 3)
            self.assertEqual(metadata["source_count"], 2)
            sdk.assert_called_once_with(
                api_key="test-key", scopes={"news"}, retries=2, timeout=60
            )
            search.assert_called_once_with(
                query="test query",
                n_articles=3,
                return_type="both",
                strategy="latest news",
                hours_back=48,
                diversify_sources=True,
            )

            search.reset_mock()
            search_asknews("archive query", n_articles=3, archive=True)
            search.assert_called_once_with(
                query="archive query",
                n_articles=3,
                return_type="both",
                strategy="news knowledge",
                diversify_sources=True,
            )

    def test_asknews_errors_do_not_expose_credentials(self):
        with patch.dict(
            "os.environ", {"ASKNEWS_API_KEY": "private-key"}, clear=True
        ), patch("asknews_sdk.AskNewsSDK", side_effect=RuntimeError("private-key")):
            with self.assertRaisesRegex(
                RuntimeError, r"^AskNews request failed \(HTTP unknown\)$"
            ) as ctx:
                search_asknews("test")
            self.assertNotIn("private-key", repr(ctx.exception.__cause__))

    def test_dry_run_client_blocks_forecasts_and_comments(self):
        client = GuardedClient(read_only=True)
        with patch("bot.MetaculusClient._post_question_prediction") as forecast, patch(
            "bot.MetaculusClient.post_question_comment"
        ) as comment:
            with self.assertRaises(ValueError):
                client.post_binary_question_prediction(123, 0.5)
            with self.assertRaises(ValueError):
                client.post_question_comment(123, "rationale")
            forecast.assert_not_called()
            comment.assert_not_called()

    def test_probability_parser_handles_markdown_and_unicode_spaces(self):
        self.assertAlmostEqual(
            parse_binary_probability("**Probability:** 30\u202f%"), 0.3
        )
        self.assertAlmostEqual(
            parse_binary_probability("Probability: 15%.\nProbability: 45%"), 0.45
        )
        with self.assertRaises(ValueError):
            parse_binary_probability("The base rate is 45%; no final forecast.")

    def test_group_readback_selects_correct_subquestion(self):
        post = {
            "group_of_questions": {
                "questions": [
                    {"id": 1, "my_forecasts": {}},
                    {"id": 2, "my_forecasts": {"latest": {}}},
                ]
            }
        }
        self.assertEqual(question_from_post(post, 2)["id"], 2)
        self.assertEqual(question_from_post(post, 3), {})

    def test_public_default_project_is_rejected_even_with_bot_tag(self):
        post = {
            "projects": {
                "default_project": {"id": 144, "slug": "site_main"},
                "tournament": [{"id": 33121}],
            }
        }
        self.assertFalse(approved_post(post))

    def test_explicit_bot_projects_including_spring_2027_are_approved(self):
        for project in [
            {"id": 32977, "slug": "bot-testing-area"},
            {"id": 33121, "slug": "fall-futureeval-2026"},
            {"id": 33999, "slug": "spring-futureeval-2027"},
            {"id": 33204, "slug": "minibench"},
            {"id": 99999, "slug": "minibench-2026-12"},
        ]:
            project["bot_leaderboard_status"] = "exclude_and_show"
            self.assertTrue(
                approved_post({"projects": {"default_project": project}})
            )
        self.assertFalse(approved_post({}))

    def test_hold_minibench_blocks_live_minibench_and_33204_unless_unlocked(self):
        self.assertTrue(HOLD_MINIBENCH)
        for target in ["minibench", "minibench-2026-12", 33204, "33204"]:
            with self.assertRaisesRegex(ValueError, "HOLD_MINIBENCH"):
                enforce_minibench_hold(targets=[target], publish=True)
            # Dry-run allowed
            enforce_minibench_hold(targets=[target], publish=False)
            # Explicit grant-burn flag unlocks
            enforce_minibench_hold(
                targets=[target], publish=True, allow_minibench_grant_burn=True
            )

        # Live 33121 and spring-futureeval-2027 allowed without unlock flag
        enforce_minibench_hold(
            targets=[33121, "spring-futureeval-2027"], publish=True
        )

        # Post-level check blocks live minibench post
        mini_post = {
            "projects": {
                "default_project": {
                    "id": 33204,
                    "slug": "minibench",
                    "bot_leaderboard_status": "bots_only",
                }
            }
        }
        with self.assertRaisesRegex(ValueError, "HOLD_MINIBENCH"):
            enforce_minibench_hold(post=mini_post, publish=True)
        self.assertFalse(approved_post(mini_post, allow_minibench=False))
        self.assertTrue(approved_post(mini_post, allow_minibench=True))

    def test_cli_requires_explicit_profile_and_blocks_live_minibench(self):
        # Missing --profile fails closed even when OPENROUTER_API_KEY is present
        with patch.dict(
            "os.environ", {"OPENROUTER_API_KEY": "or-key"}, clear=True
        ), patch("sys.argv", ["bot.py", "--mode", "test"]), patch(
            "bot.load_dotenv"
        ), patch("bot.api_get") as get_mock:
            with self.assertRaises(SystemExit):
                main()
            get_mock.assert_not_called()

        # Live publish targeting 33204 / minibench without --allow-minibench-grant-burn fails before network
        for target in ["minibench", "33204"]:
            with patch(
                "sys.argv",
                [
                    "bot.py",
                    "--profile",
                    "free",
                    "--mode",
                    "tournament",
                    "--publish",
                    "--tournaments",
                    target,
                ],
            ), patch("bot.load_dotenv"), patch("bot.api_get") as get_mock:
                with self.assertRaises(SystemExit):
                    main()
                get_mock.assert_not_called()

    def test_parse_tournaments_arg_normalizes_ids_and_slugs(self):
        self.assertEqual(
            parse_tournaments_arg("33121, spring-futureeval-2027"),
            [33121, "spring-futureeval-2027"],
        )
        self.assertIsNone(parse_tournaments_arg(None))

    def test_guard_blocks_comment_before_any_write(self):
        with patch("bot.api_get", return_value={}), patch(
            "bot.MetaculusClient.post_question_comment"
        ) as post:
            with self.assertRaises(ValueError):
                GuardedClient().post_question_comment(123, "AI rationale")
            post.assert_not_called()

    def test_probability_clamping_and_recalibration(self):
        self.assertAlmostEqual(calibrated_probability(0), 0.01)
        self.assertEqual(calibrated_probability(1), 0.99)
        self.assertAlmostEqual(calibrated_probability(0.7), 0.7)
        self.assertAlmostEqual(
            calibrated_probability(0.5, intercept=math.log(3)), 0.75
        )
        for invalid in [float("nan"), float("inf"), -0.01, 1.1]:
            with self.assertRaises(ValueError):
                calibrated_probability(invalid)

    def test_local_profile_has_no_cloud_model_fallback_and_raises_default_credits(
        self,
    ):
        with patch.dict("os.environ", {}, clear=True):
            bot = GodParticleBot(publish=False)
        self.assertEqual(bot.spend_guard.limit, 40)
        self.assertAlmostEqual(bot.required_successful_predictions, 0.66)
        for purpose in ["default", "summarizer", "parser"]:
            model = bot.get_llm(purpose, "llm")
            self.assertEqual(
                model.litellm_kwargs["base_url"], "http://127.0.0.1:11434/v1"
            )
            self.assertFalse(model.litellm_kwargs["extra_body"]["think"])

    def test_run_forecasts_isolates_per_question_exceptions(self):
        good_report = SimpleNamespace(question=SimpleNamespace(id_of_question=1))

        class FakeBot:
            async def forecast_questions(self, questions, *, return_exceptions):
                if not return_exceptions:
                    raise AssertionError("Must pass return_exceptions=True")
                return [ValueError("single question glitch"), good_report]

        bot = FakeBot()
        self.assertEqual(asyncio.run(run_forecasts(bot, [])), [good_report])

    def test_api_get_throttles_spacing_and_retries_429(self):
        reset_api_get_throttle()
        resp_429 = SimpleNamespace(
            status_code=429,
            headers={"Retry-After": "1.25"},
            raise_for_status=Mock(side_effect=RuntimeError("429")),
            json=lambda: {},
        )
        resp_ok = SimpleNamespace(
            status_code=200,
            headers={},
            raise_for_status=lambda: None,
            json=lambda: {"username": "GodParticle-bot", "is_bot": True, "id": 7},
        )
        clock = [100.0, 100.1, 101.0, 101.2, 102.0]

        def fake_monotonic():
            return clock.pop(0) if clock else 200.0

        with patch.dict(
            "os.environ", {"METACULUS_TOKEN": "tok"}, clear=True
        ), patch(
            "bot.requests.get", side_effect=[resp_429, resp_ok, resp_ok]
        ) as get_mock, patch("bot.time.sleep") as sleep_mock, patch(
            "bot.time.monotonic", side_effect=fake_monotonic
        ):
            first = api_get("/users/me/")
            second = api_get("/posts/1/")
            self.assertEqual(first["username"], "GodParticle-bot")
            self.assertEqual(second["username"], "GodParticle-bot")
            self.assertEqual(get_mock.call_count, 3)
            # Slept on 429 Retry-After (1.25s) and on <0.5s GET throttle spacing
            sleep_durations = [c.args[0] for c in sleep_mock.call_args_list]
            self.assertIn(1.25, sleep_durations)
            self.assertTrue(any(0 < d <= 0.5 for d in sleep_durations))
        reset_api_get_throttle()

    def test_github_workflow_forecast_yml_invariants(self):
        wf_path = Path(__file__).resolve().parent / ".github/workflows/forecast.yml"
        self.assertTrue(wf_path.exists())
        text = wf_path.read_text(encoding="utf-8")
        self.assertIn('cron: "*/30 * * * *"', text)
        self.assertIn("group: metaculus-bot-publish", text)
        self.assertIn("cancel-in-progress: false", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn('--dry-run', text)
        self.assertIn('default: "33121"', text)


class AsyncLandmineTests(unittest.IsolatedAsyncioTestCase):
    async def test_research_cascade_falls_back_to_gemini_then_no_news_prior_and_caps_8000(
        self,
    ):
        question = BinaryQuestion(
            question_text="Will Fed cut rates?", id_of_question=501
        )
        empty_meta = {
            "article_count": 0,
            "source_count": 0,
            "sources": [],
            "requests": 1,
            "credits": 1,
        }
        long_grounded = "G" * 9500
        with patch.dict(
            "os.environ",
            {"ASKNEWS_API_KEY": "ask-key", "GEMINI_API_KEY": "gem-key"},
            clear=True,
        ), patch(
            "bot.search_asknews", return_value=('{"as_string": ""}', empty_meta)
        ) as ask_mock, patch(
            "bot.gemini_grounded_search",
            return_value={
                "ok": True,
                "model": "gemini-3.5-flash-lite",
                "text": long_grounded,
                "sources": [{"uri": "https://bls.gov/1", "title": "BLS"}],
                "source_count": 1,
                "queries": ["Fed rates"],
                "error": None,
            },
        ) as gem_mock:
            bot = GodParticleBot(publish=False, mode="tournament", profile="free")
            research = await bot.run_research(question)

        # Cascaded 48h -> 168h -> archive -> Gemini grounded search
        self.assertEqual(ask_mock.call_count, 3)
        self.assertEqual(
            [c.kwargs.get("hours_back") for c in ask_mock.call_args_list],
            [48, 168, None],
        )
        self.assertEqual(
            [c.kwargs.get("archive") for c in ask_mock.call_args_list],
            [False, False, True],
        )
        gem_mock.assert_called_once()
        # Strictly capped to <= 8000 chars and does NOT duplicate BASE_RATE_INSTRUCTION
        self.assertLessEqual(len(research), MAX_RESEARCH_CHARS)
        self.assertNotIn(BASE_RATE_INSTRUCTION.strip(), research)

        # Even if both AskNews and Gemini return 0 results in tournament mode, never crashes!
        with patch.dict("os.environ", {}, clear=True), patch(
            "bot.gemini_grounded_search",
            return_value={"ok": False, "text": "", "error": "no key"},
        ):
            bot2 = GodParticleBot(
                publish=False,
                mode="tournament",
                profile="local",
                require_research=True,
            )
            fallback_research = await bot2.run_research(question)
            self.assertIn("reference-class base-rate prior", fallback_research)
            self.assertEqual(
                bot2.research_metadata[501]["cascade_stage"],
                "no_news_base_rate_prior",
            )

    async def test_log_scaled_prompt_includes_zero_point_and_single_base_rate_instruction(
        self,
    ):
        question = NumericQuestion(
            question_text="Log scaled metric",
            id_of_question=601,
            lower_bound=10.0,
            upper_bound=1000.0,
            open_lower_bound=False,
            open_upper_bound=False,
            zero_point=1.0,
            cdf_size=201,
        )
        captured_prompts = []

        async def fake_invoke(prompt):
            captured_prompts.append(prompt)
            return '{"reasoning":"Log prior","percentiles":[{"percentile":10,"value":20},{"percentile":50,"value":100},{"percentile":90,"value":500}]}'

        with patch.dict("os.environ", {}, clear=True):
            bot = GodParticleBot(publish=False)
            bot.get_llm = Mock(return_value=SimpleNamespace(invoke=fake_invoke))
            pred = await bot._run_forecast_on_numeric(question, "Evidence snippet")

        self.assertEqual(len(captured_prompts), 1)
        prompt = captured_prompts[0]
        self.assertIn("zero_point=1.0", prompt)
        self.assertEqual(prompt.count("State an explicit numerical base rate"), 1)
        self.assertEqual(len(pred.prediction_value.get_cdf()), 201)

    async def test_compatible_llm_direct_groq_clamps_none_and_blocks_paid_openai(
        self,
    ):
        paid_llm = CompatibleLlm(
            model="openai/gpt-5",
            base_url="https://api.openai.com/v1",
            api_key="sk-test",
        )
        with self.assertRaises(ValueError):
            await paid_llm.invoke("hello")

        groq_llm = CompatibleLlm(
            model="openai/openai/gpt-oss-120b",
            base_url="https://api.groq.com/openai/v1",
            api_key="groq-test",
            allowed_tries=3,
            extra_body={"reasoning_effort": "none"},
        )
        resp_503 = SimpleNamespace(
            status_code=503,
            raise_for_status=Mock(side_effect=RuntimeError("503")),
            json=lambda: {},
        )
        resp_200 = SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"reasoning":"ok","probability":0.5}'},
                    }
                ]
            },
        )
        with patch(
            "bot.requests.post", side_effect=[resp_503, resp_200]
        ) as post_mock, patch("bot.asyncio.sleep", new=AsyncMock()):
            out = await groq_llm.invoke("forecast")
            self.assertIn('"probability":0.5', out)
            self.assertEqual(post_mock.call_count, 2)
            self.assertEqual(
                post_mock.call_args.kwargs["json"]["reasoning_effort"], "low"
            )

    def test_select_questions_excludes_minibench_live_by_default(self):
        q33121 = BinaryQuestion(
            question_text="Fall FE",
            id_of_question=901,
            already_forecasted=False,
            default_project_id=33121,
            api_json={
                "projects": {
                    "default_project": {
                        "id": 33121,
                        "slug": "fall-futureeval-2026",
                        "bot_leaderboard_status": "bots_only",
                    }
                }
            },
        )
        with patch("bot.GuardedClient") as client_cls:
            client_cls.return_value.get_all_open_questions_from_tournament.return_value = [
                q33121
            ]
            selected = select_questions("tournament", 5, dry_run=False)
            self.assertEqual(selected, [q33121])
            # Default tournament list under HOLD_MINIBENCH queried ONLY 33121, never minibench!
            client_cls.return_value.get_all_open_questions_from_tournament.assert_called_once_with(
                33121
            )

            with self.assertRaisesRegex(ValueError, "HOLD_MINIBENCH"):
                select_questions(
                    "tournament",
                    5,
                    dry_run=False,
                    tournaments=["minibench"],
                )

    def test_cloud_profile_uses_cloud_first_critic_and_gemini_primary(self):
        from pipeline import CloudFirstCritic

        with patch.dict("os.environ", {"GEMINI_API_KEY": "gem-key"}, clear=True):
            cloud_bot = GodParticleBot(publish=False, profile="cloud")
        self.assertIsInstance(cloud_bot.critic, CloudFirstCritic)
        for purpose in ["default", "summarizer", "parser"]:
            llm = cloud_bot.get_llm(purpose, "llm")
            self.assertIn(
                "generativelanguage.googleapis.com", llm.litellm_kwargs["base_url"]
            )


if __name__ == "__main__":
    unittest.main()
