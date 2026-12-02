import asyncio
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bot import (
    GodParticleBot, GuardedClient, approved_post, calibrated_probability,
    run_forecasts, question_from_post, parse_binary_probability,
    asknews_credentials, search_asknews,
)


class SafetyTests(unittest.TestCase):
    def test_asknews_api_key_precedes_oauth(self):
        with patch.dict("os.environ", {"ASKNEWS_API_KEY": " test-key ",
                        "ASKNEWS_CLIENT_ID": "id", "ASKNEWS_SECRET": "secret"}, clear=True):
            self.assertEqual(asknews_credentials(), {"api_key": "test-key"})

    def test_asknews_oauth_requires_both_fields(self):
        for values, expected in [
            ({"ASKNEWS_API_KEY": " ", "ASKNEWS_CLIENT_ID": "id", "ASKNEWS_SECRET": "secret"},
             {"client_id": "id", "client_secret": "secret"}),
            ({"ASKNEWS_CLIENT_ID": "id"}, {}), ({"ASKNEWS_SECRET": "secret"}, {}),
        ]:
            with patch.dict("os.environ", values, clear=True):
                self.assertEqual(asknews_credentials(), expected)

    def test_asknews_single_bounded_request_and_source_counts(self):
        articles = [SimpleNamespace(article_url=url, source_id="source") for url in
                    ["https://a.test/1", "https://a.test/2", "https://b.test/3"]]
        response = SimpleNamespace(as_dicts=articles, usage=SimpleNamespace(credits=1),
                                   model_dump_json=lambda: '{"as_dicts": []}')
        with patch.dict("os.environ", {"ASKNEWS_API_KEY": "test-key"}, clear=True), patch(
            "asknews_sdk.AskNewsSDK"
        ) as sdk:
            search = sdk.return_value.__enter__.return_value.news.search_news
            search.return_value = response
            _, metadata = search_asknews("test query", n_articles=3)
            self.assertEqual(metadata["article_count"], 3)
            self.assertEqual(metadata["source_count"], 2)
            sdk.assert_called_once_with(api_key="test-key", scopes={"news"}, retries=0, timeout=60)
            search.assert_called_once_with(query="test query", n_articles=3, return_type="both",
                strategy="latest news", hours_back=48, diversify_sources=True)

    def test_asknews_errors_do_not_expose_credentials(self):
        with patch.dict("os.environ", {"ASKNEWS_API_KEY": "private-key"}, clear=True), patch(
            "asknews_sdk.AskNewsSDK", side_effect=RuntimeError("private-key")
        ):
            with self.assertRaisesRegex(RuntimeError, r"^AskNews request failed \(HTTP unknown\)$"):
                search_asknews("test")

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
        self.assertAlmostEqual(parse_binary_probability("**Probability:** 30\u202f%"), 0.3)
        self.assertAlmostEqual(parse_binary_probability("Probability: 15%.\nProbability: 45%"), 0.45)
        with self.assertRaises(ValueError):
            parse_binary_probability("The base rate is 45%; no final forecast.")

    def test_group_readback_selects_correct_subquestion(self):
        post = {"group_of_questions": {"questions": [
            {"id": 1, "my_forecasts": {}}, {"id": 2, "my_forecasts": {"latest": {}}},
        ]}}
        self.assertEqual(question_from_post(post, 2)["id"], 2)
        self.assertEqual(question_from_post(post, 3), {})

    def test_public_default_project_is_rejected_even_with_bot_tag(self):
        post = {"projects": {"default_project": {"id": 144, "slug": "site_main"},
                             "tournament": [{"id": 33121}]}}
        self.assertFalse(approved_post(post))

    def test_only_explicit_bot_projects_are_approved(self):
        for project in [
            {"id": 32977, "slug": "bot-testing-area"},
            {"id": 33121, "slug": "fall-futureeval-2026"},
            {"id": 99999, "slug": "minibench-2026-12"},
        ]:
            project["bot_leaderboard_status"] = "exclude_and_show"
            self.assertTrue(approved_post({"projects": {"default_project": project}}))
        self.assertFalse(approved_post({}))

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
        self.assertAlmostEqual(calibrated_probability(0.5, intercept=math.log(3)), 0.75)
        for invalid in [float("nan"), float("inf"), -0.01, 1.1]:
            with self.assertRaises(ValueError):
                calibrated_probability(invalid)

    def test_local_profile_has_no_cloud_model_fallback(self):
        with patch.dict("os.environ", {}, clear=True):
            bot = GodParticleBot(publish=False)
        for purpose in ["default", "summarizer", "parser"]:
            model = bot.get_llm(purpose, "llm")
            self.assertEqual(model.litellm_kwargs["base_url"], "http://127.0.0.1:11434/v1")
            self.assertFalse(model.litellm_kwargs["extra_body"]["think"])

    def test_forecasts_preserve_exception_propagation(self):
        class FakeBot:
            async def forecast_questions(self, questions, *, return_exceptions):
                if return_exceptions:
                    raise AssertionError("Failures must propagate")
                return []

        bot = FakeBot()
        self.assertEqual(asyncio.run(run_forecasts(bot, [])), [])


if __name__ == "__main__":
    unittest.main()
