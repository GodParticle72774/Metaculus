import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from forecasting_tools import BinaryQuestion, ReasonedPrediction
from forecasting_tools.data_models.questions import QuestionState

from bot import GodParticleBot, GuardedClient, main, select_questions
from compliance import has_server_forecast, private_reasoning_exists, require_development_question
from pipeline import CriticAudit, save_json


def fixture_question(*, closed=False, testing=True):
    return BinaryQuestion(question_text="Synthetic validation event", id_of_question=100,
        id_of_post=101, default_project_id=32977 if testing else 999,
        state=QuestionState.CLOSED if closed else QuestionState.OPEN)


def fixture_post(*, exists=False, testing=True):
    latest = {"forecast_values": [0.2, 0.8]} if exists else None
    return {"projects": {"default_project": {"id": 32977 if testing else 33121,
                "bot_leaderboard_status": "bots_only"}}, "question": {"id": 100, "status": "open",
            "my_forecasts": {"latest": latest, "history": [latest] if latest else []}}}


class ComplianceTests(unittest.TestCase):
    def test_development_allows_testing_and_closed_only(self):
        require_development_question(fixture_question())
        require_development_question(fixture_question(closed=True, testing=False))
        with self.assertRaises(ValueError):
            require_development_question(fixture_question(testing=False))

    def test_tournament_preview_rejected_before_fetch(self):
        with patch("bot.GuardedClient") as client:
            with self.assertRaises(ValueError):
                select_questions("tournament", 1, dry_run=True)
            client.assert_not_called()

    def test_cli_tournament_preview_rejected_before_any_network(self):
        with patch("sys.argv", ["bot.py", "--mode", "tournament", "--dry-run"]), patch(
            "bot.api_get"
        ) as get, patch("bot.GodParticleBot") as bot, patch("bot.load_dotenv"):
            with self.assertRaises(SystemExit):
                main()
            get.assert_not_called()
            bot.assert_not_called()

    def test_missing_server_forecasts_fails_closed(self):
        for data in [{}, {"my_forecasts": {}}, {"my_forecasts": {"history": []}}]:
            with self.assertRaises(ValueError):
                has_server_forecast(data)
        self.assertTrue(has_server_forecast(fixture_post(exists=True)["question"]))

    def test_private_comment_lookup_matches_owner_and_group_question(self):
        get = Mock(side_effect=[{"results": [{"author": {"id": 7}, "is_private": False,
            "text": "public"}], "next": "next-page"}, {"results": [
                {"author": {"id": 7}, "is_private": True, "text": "[GodParticle-bot question_id=100] Reasoning"}], "next": None}])
        self.assertTrue(private_reasoning_exists(get=get, post_id=101, question_id=100,
                                                author_id=7, grouped=True))
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.kwargs["params"]["is_private"], "true")

    def test_public_comment_is_rejected_before_request(self):
        with patch("bot.requests.post") as post:
            with self.assertRaises(ValueError):
                GuardedClient(read_only=False).post_question_comment(101, "text", is_private=False)
            post.assert_not_called()

    def test_private_comment_payload_is_explicit(self):
        with patch("bot.api_get", return_value=fixture_post()), patch("bot.requests.post") as post:
            GuardedClient(read_only=False).post_question_comment(101, "text", is_private=True)
            self.assertIs(post.call_args.kwargs["json"]["is_private"], True)

    def test_forecast_transport_never_automatically_retries(self):
        client = GuardedClient(read_only=False)
        client.before_forecast = Mock()
        with patch("bot.requests.post", side_effect=TimeoutError("ambiguous delivery")) as post:
            with self.assertRaises(TimeoutError):
                client.post_binary_question_prediction(100, 0.7)
            self.assertEqual(post.call_count, 1)
            client.before_forecast.assert_called_once_with(100)


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def test_simulated_publication_keeps_unresolved_findings_in_comment(self):
        state = {"forecast": False, "comment": False}
        def get(path, **kwargs):
            post = fixture_post(exists=state["forecast"], testing=False)
            if state["forecast"]:
                values = [0.32, 0.68]
                post["question"]["my_forecasts"] = {"latest": {"forecast_values": values},
                                                       "history": [{"forecast_values": values}]}
            return post
        with tempfile.TemporaryDirectory() as folder, patch("bot.ROOT", Path(folder)), patch("bot.api_get", side_effect=get):
            bot = GodParticleBot(publish=False, mode="tournament")
            bot.publish_reports_to_metaculus = True  # in-memory simulation only
            bot.run_research = AsyncMock(return_value="Synthetic fixture evidence")
            bot.get_llm = Mock(return_value=SimpleNamespace(invoke=AsyncMock(return_value=json.dumps(
                {"probability": 0.68, "reasoning": "Subjective synthetic prior"}))))
            bot.critic.audit = AsyncMock(return_value=CriticAudit(status="block", findings=["Unresolved uncertainty"], summary="Unresolved"))
            bot.metaculus_client.post_binary_question_prediction = Mock(
                side_effect=lambda *args, **kwargs: state.update(forecast=True))
            bot.metaculus_client.post_question_comment = Mock(
                side_effect=lambda *args, **kwargs: state.update(comment=True))
            bot._private_comment_exists = Mock(side_effect=lambda *args: state["comment"])
            reports = await bot.forecast_questions([fixture_question(testing=False)])
            self.assertAlmostEqual(reports[0].prediction, 0.68)
            self.assertEqual(bot.metaculus_client.post_binary_question_prediction.call_count, 1)
            self.assertIn("Unresolved uncertainty", bot.metaculus_client.post_question_comment.call_args.args[1])
            self.assertTrue(bot.history.submitted(100))

    async def test_mismatched_original_never_repairs_with_wrong_reasoning(self):
        with tempfile.TemporaryDirectory() as folder, patch("bot.ROOT", Path(folder)), patch(
            "bot.api_get", return_value=fixture_post(exists=True, testing=False)
        ):
            bot = GodParticleBot(publish=False, mode="tournament")
            bot.publish_reports_to_metaculus = True
            bot._private_comment_exists = Mock(return_value=False)
            bot.metaculus_client.post_question_comment = Mock()
            save_json(Path(folder)/"reports/submission_outbox/100.json", {"question_id": 100,
                       "forecast_values": [0.6, 0.4], "comment": "A different forecast"})
            await bot.forecast_questions([fixture_question(testing=False)])
            bot.metaculus_client.post_question_comment.assert_not_called()
            self.assertIn("mismatch", bot.skipped[0]["comment_status"])

    async def test_server_existing_skips_inference_with_empty_local_ledger(self):
        with tempfile.TemporaryDirectory() as folder, patch("bot.ROOT", Path(folder)), patch(
            "bot.api_get", return_value=fixture_post(exists=True)
        ):
            bot = GodParticleBot(publish=False)
            bot.run_research = AsyncMock()
            self.assertEqual(await bot.forecast_questions([fixture_question()]), [])
            bot.run_research.assert_not_called()
            self.assertEqual(bot.skipped[0]["reason"], "server_already_submitted")

    async def test_existing_forecast_repairs_only_comment(self):
        with tempfile.TemporaryDirectory() as folder, patch("bot.ROOT", Path(folder)), patch(
            "bot.api_get", return_value=fixture_post(exists=True, testing=False)
        ):
            bot = GodParticleBot(publish=False, mode="tournament")
            bot.publish_reports_to_metaculus = True  # simulated branch; all writes mocked
            bot._private_comment_exists = Mock(side_effect=[False, True])
            bot.metaculus_client.post_question_comment = Mock()
            bot.metaculus_client.post_binary_question_prediction = Mock()
            bot.run_research = AsyncMock()
            save_json(Path(folder)/"reports/submission_outbox/100.json", {"question_id": 100,
                       "forecast_values": [0.2, 0.8],
                       "comment": "Original rationale; unresolved findings retained"})
            self.assertEqual(await bot.forecast_questions([fixture_question(testing=False)]), [])
            bot.metaculus_client.post_question_comment.assert_called_once_with(post_id=101,
                comment_text="Original rationale; unresolved findings retained", is_private=True, included_forecast=True)
            bot.metaculus_client.post_binary_question_prediction.assert_not_called()
            bot.run_research.assert_not_called()

    async def test_missing_original_comment_never_triggers_reforecast(self):
        with tempfile.TemporaryDirectory() as folder, patch("bot.ROOT", Path(folder)), patch(
            "bot.api_get", return_value=fixture_post(exists=True, testing=False)
        ):
            bot = GodParticleBot(publish=False, mode="tournament")
            bot.publish_reports_to_metaculus = True
            bot._private_comment_exists = Mock(return_value=False)
            bot.run_research = AsyncMock()
            self.assertEqual(await bot.forecast_questions([fixture_question(testing=False)]), [])
            self.assertIn("missing_original", bot.skipped[0]["comment_status"])
            bot.run_research.assert_not_called()

    async def test_test_mode_cannot_call_asknews(self):
        with patch("bot.search_asknews") as search:
            bot = GodParticleBot(publish=False, mode="test")
            await bot.run_research(fixture_question())
            search.assert_not_called()
            self.assertEqual(bot.research_metadata[100]["credits"], 0)

    async def test_open_preview_blocked_before_post_read_or_models(self):
        bot = GodParticleBot(publish=False, mode="tournament")
        with patch("bot.api_get") as get:
            with self.assertRaises(ValueError):
                await bot.forecast_questions([fixture_question(testing=False)])
            get.assert_not_called()

    async def test_fresh_server_metadata_cannot_bypass_development_boundary(self):
        with tempfile.TemporaryDirectory() as folder, patch("bot.ROOT", Path(folder)), patch(
            "bot.api_get", return_value=fixture_post(testing=False)
        ):
            bot = GodParticleBot(publish=False)
            bot.run_research = AsyncMock()
            with self.assertRaises(ValueError):
                await bot.forecast_questions([fixture_question()])
            bot.run_research.assert_not_called()

    async def test_unresolved_critic_emits_original_median_not_neutral_fallback(self):
        bot = GodParticleBot(publish=False, mode="tournament")
        collection = SimpleNamespace(research_report="synthetic evidence", predictions=[
            ReasonedPrediction(prediction_value=p, reasoning="Subjective assumption") for p in [0.65, 0.7, 0.8]])
        bot.critic.audit = AsyncMock(return_value=CriticAudit(status="block", findings=["Uncertainty"], summary="Unresolved"))
        with patch("bot.TemplateBot._research_and_make_predictions", new=AsyncMock(return_value=collection)), patch("bot.save_json"):
            result = await bot._research_and_make_predictions(fixture_question())
        value = await bot._aggregate_predictions([p.prediction_value for p in result.predictions], fixture_question())
        self.assertAlmostEqual(value, 0.7)

    async def test_at_most_one_revision_even_when_still_flagged(self):
        bot = GodParticleBot(publish=False)
        collection = SimpleNamespace(research_report="synthetic evidence", predictions=[
            ReasonedPrediction(prediction_value=0.7, reasoning="Subjective assumption")])
        bot.critic.audit = AsyncMock(return_value=CriticAudit(status="revise", findings=["Label uncertainty"], summary="Unresolved"))
        bot._make_prediction = AsyncMock(return_value=ReasonedPrediction(prediction_value=0.75, reasoning="Revised"))
        with patch("bot.TemplateBot._research_and_make_predictions", new=AsyncMock(return_value=collection)), patch("bot.save_json"):
            await bot._research_and_make_predictions(fixture_question())
        self.assertEqual(bot._make_prediction.await_count, 1)
        self.assertEqual(bot.critic.audit.await_count, 2)

    async def test_invalid_revision_preserves_original_sample(self):
        bot = GodParticleBot(publish=False)
        original = ReasonedPrediction(prediction_value=0.73, reasoning="Synthetic prior")
        collection = SimpleNamespace(research_report="synthetic evidence", predictions=[original])
        bot.critic.audit = AsyncMock(return_value=CriticAudit(status="revise", findings=["Label prior"], summary="Unresolved"))
        bot._make_prediction = AsyncMock(side_effect=ValueError("Invalid JSON"))
        with patch("bot.TemplateBot._research_and_make_predictions", new=AsyncMock(return_value=collection)), patch("bot.save_json"):
            result = await bot._research_and_make_predictions(fixture_question())
        self.assertEqual(result.predictions[0].prediction_value, 0.73)
        self.assertEqual(bot.audits[100][0]["revision_failures"][0]["action"], "retained_original_valid_sample")

    async def test_critic_failure_does_not_create_neutral_forecast(self):
        bot = GodParticleBot(publish=False)
        collection = SimpleNamespace(research_report="synthetic evidence", predictions=[
            ReasonedPrediction(prediction_value=0.69, reasoning="Synthetic prior")])
        bot.critic.audit = AsyncMock(side_effect=ValueError("Invalid critic output"))
        with patch("bot.TemplateBot._research_and_make_predictions", new=AsyncMock(return_value=collection)), patch("bot.save_json"):
            result = await bot._research_and_make_predictions(fixture_question())
        self.assertEqual(result.predictions[0].prediction_value, 0.69)
        self.assertEqual(bot.audits[100][-1]["status"], "block")


if __name__ == "__main__":
    unittest.main()
