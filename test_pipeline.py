# SPDX-License-Identifier: MIT
"""Offline format, numeric distribution, JSON parser, budget guard, and critic tests."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from forecasting_tools import (
    BinaryQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    ReasonedPrediction,
)
from forecasting_tools.data_models.questions import DiscreteQuestion

from bot import GodParticleBot, search_asknews, select_questions
from pipeline import (
    AskNewsSpendGuard,
    CriticAudit,
    ForecastHistory,
    LocalCritic,
    MetaculusReadOnly,
    aggregate_numeric_cdfs,
    check_openrouter_budget,
    extract_json,
    normalize_options,
    numeric_distribution,
    trimmed_median,
    validate_cdf,
)


def number_question(*, discrete=False, **kwargs):
    cls = DiscreteQuestion if discrete else NumericQuestion
    return cls(
        question_text="Test number",
        lower_bound=0,
        upper_bound=100,
        open_lower_bound=False,
        open_upper_bound=False,
        zero_point=None,
        cdf_size=11 if discrete else 201,
        **kwargs,
    )


class FormatTests(unittest.TestCase):
    def test_trimmed_median_rejects_nonfinite_and_empty(self):
        self.assertEqual(trimmed_median([0, 0.2, 0.4, 0.6, 1]), 0.4)
        for values in [[], [float("nan")], [float("inf")]]:
            with self.assertRaises(ValueError):
                trimmed_median(values)

    def test_multiple_choice_normalization_and_safe_bounds(self):
        for weights in [{"a": 0, "b": 100}, {"a": 7, "b": 3}]:
            result = normalize_options(weights, ["a", "b"])
            values = [p.probability for p in result.predicted_options]
            self.assertAlmostEqual(sum(values), 1)
            self.assertTrue(all(0.001 <= p <= 0.999 for p in values))

    def test_multiple_choice_rejects_missing_extra_negative_and_nan(self):
        for weights in [
            {"a": 1},
            {"a": 1, "b": 1, "c": 1},
            {"a": -1, "b": 2},
            {"a": float("nan"), "b": 1},
            {"a": 0, "b": 0},
        ]:
            with self.assertRaises(ValueError):
                normalize_options(weights, ["a", "b"])

    def test_numeric_and_discrete_cdf_limits(self):
        for discrete in [False, True]:
            question = number_question(discrete=discrete)
            result = numeric_distribution(
                [
                    {"percentile": 0.1, "value": 10},
                    {"percentile": 0.5, "value": 50},
                    {"percentile": 0.9, "value": 90},
                ],
                question,
            )
            cdf = validate_cdf(result, question)
            self.assertEqual(len(cdf), 11 if discrete else 201)
            self.assertEqual(cdf[0].percentile, 0)
            self.assertEqual(cdf[-1].percentile, 1)

    def test_numeric_auto_normalizes_0_100_clamps_bounds_zero_point_and_rejects_nonfinite(
        self,
    ):
        question = number_question()
        # 0-100 list and dict schemas auto-normalize cleanly
        dist_list = numeric_distribution(
            [
                {"percentile": 10, "value": 15},
                {"percentile": 50, "value": 50},
                {"percentile": 90, "value": 85},
            ],
            question,
        )
        validate_cdf(dist_list, question)

        dist_dict = numeric_distribution({10: 20, 50: 50, 90: 80}, question)
        validate_cdf(dist_dict, question)

        # Out-of-bounds, reversed, and flat values are clamped & made strictly monotonic
        for recoverable in [
            [10, 5, 90],
            [-10, 50, 90],
            [10, 50, 110],
            [50, 50, 50],
        ]:
            clamped = numeric_distribution(
                [
                    {"percentile": p, "value": v}
                    for p, v in zip([0.1, 0.5, 0.9], recoverable)
                ],
                question,
            )
            validate_cdf(clamped, question)

        # Log-scaled question with zero_point=5 clamps values strictly above zero_point
        log_q = NumericQuestion(
            question_text="Log metric",
            lower_bound=10.0,
            upper_bound=1000.0,
            open_lower_bound=True,
            open_upper_bound=True,
            zero_point=5.0,
            cdf_size=201,
        )
        log_dist = numeric_distribution(
            [
                {"percentile": 10, "value": -2.0},
                {"percentile": 50, "value": 100.0},
                {"percentile": 90, "value": 600.0},
            ],
            log_q,
        )
        self.assertTrue(
            all(p.value > 5.0 for p in log_dist.declared_percentiles)
        )
        validate_cdf(log_dist, log_q)

        # Non-finite values still fail closed
        for invalid in [[10, float("inf"), 90], [10, float("nan"), 90]]:
            with self.assertRaises(ValueError):
                numeric_distribution(
                    [
                        {"percentile": p, "value": v}
                        for p, v in zip([0.1, 0.5, 0.9], invalid)
                    ],
                    question,
                )

    def test_cdf_aggregation_uses_standardize_cdf_false_without_drift(self):
        question = number_question()
        sample_dist = numeric_distribution(
            [
                {"percentile": 0.1, "value": 20},
                {"percentile": 0.5, "value": 50},
                {"percentile": 0.9, "value": 80},
            ],
            question,
        )
        single_cdf = validate_cdf(sample_dist, question)
        aggregated = aggregate_numeric_cdfs(
            [single_cdf, single_cdf, single_cdf], question
        )
        self.assertIs(aggregated.standardize_cdf, False)
        self.assertIsInstance(aggregated, NumericDistribution)
        agg_cdf = validate_cdf(aggregated, question)
        # Zero double-standardization drift on identical sample CDFs
        for a, b in zip(single_cdf, agg_cdf):
            self.assertAlmostEqual(a.percentile, b.percentile, places=12)

    def test_numeric_open_tail_is_preserved(self):
        question = number_question()
        question.open_upper_bound = True
        result = numeric_distribution(
            [
                {"percentile": p, "value": v}
                for p, v in zip([0.1, 0.5, 0.9], [10, 50, 120])
            ],
            question,
        )
        self.assertLess(validate_cdf(result, question)[-1].percentile, 1)

    def test_extract_json_prefers_reasoning_object_over_earlier_braces(self):
        self.assertEqual(extract_json('```json\n{"a":1}\n```'), {"a": 1})
        noisy = (
            'Thought: checking {"scratch": 123} and schema {"reasoning":"concise rationale","probability":0.5}.\n'
            'Final output:\n{"reasoning":"Explicit 25% base rate from 2020-2026 series","probability":0.31}'
        )
        extracted = extract_json(noisy)
        self.assertAlmostEqual(extracted["probability"], 0.31)
        self.assertIn("25% base rate", extracted["reasoning"])
        with self.assertRaises(ValueError):
            extract_json("not json")

    def test_critic_audit_ignores_extra_llm_fields(self):
        audit = CriticAudit.model_validate(
            {
                "status": "pass",
                "findings": [],
                "summary": "Clean",
                "confidence": 0.92,
                "extra_notes": "ignored",
            }
        )
        self.assertEqual(audit.status, "pass")


class SafeguardTests(unittest.TestCase):
    def test_default_asknews_spend_guard_limit_is_40(self):
        self.assertEqual(AskNewsSpendGuard().limit, 40)

    def test_history_only_deduplicates_verified_live_submissions(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = ForecastHistory(Path(folder) / "history.json")
            ledger.append(
                {"question_id": 1, "dry_run": True, "submission_verified": False}
            )
            ledger.append(
                {"question_id": 2, "dry_run": False, "submission_verified": True}
            )
            self.assertFalse(ledger.submitted(1))
            self.assertTrue(ledger.submitted(2))
            self.assertEqual(len(ledger.read()["observations"]), 2)

    def test_history_corruption_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                ForecastHistory(path).append({"question_id": 1})
            self.assertEqual(path.read_text(), "{}")

    def test_spend_reserves_recent_and_archive_before_request(self):
        guard = AskNewsSpendGuard(5)
        ticket = guard.reserve()
        guard.settle(ticket, 1)
        with self.assertRaises(ValueError):
            guard.reserve(archive=True)
        self.assertEqual(guard.charged, 1)
        archive = AskNewsSpendGuard(5)
        archive.settle(archive.reserve(archive=True), 5)
        with self.assertRaises(ValueError):
            archive.reserve()

    def test_spend_unknown_usage_and_failures_remain_reserved(self):
        guard = AskNewsSpendGuard(1)
        guard.settle(guard.reserve(), None)
        self.assertEqual(guard.charged, 1)
        with self.assertRaises(ValueError):
            guard.reserve()

    def test_spend_overreported_usage_stops(self):
        guard = AskNewsSpendGuard(1)
        with self.assertRaises(ValueError):
            guard.settle(guard.reserve(), 5)
        self.assertEqual(guard.summary()["reported_credits"], 5)

    def test_spend_cap_prevents_sdk_request(self):
        with patch.dict("os.environ", {"ASKNEWS_API_KEY": "test"}), patch(
            "asknews_sdk.AskNewsSDK"
        ) as sdk:
            with self.assertRaises(ValueError):
                search_asknews("query", spend_guard=AskNewsSpendGuard(0))
            sdk.assert_not_called()

    def test_openrouter_guard_handles_none_unlimited_and_rejects_below_floor(self):
        with patch.dict(
            "os.environ", {"OPENROUTER_API_KEY": "private-key"}
        ), patch("pipeline.requests.get") as get:
            for remaining in [4.99, True, float("nan")]:
                get.return_value.json.return_value = {
                    "data": {"limit_remaining": remaining}
                }
                with self.assertRaises(ValueError):
                    check_openrouter_budget()

            # Unlimited / prepaid OpenRouter keys return limit_remaining=None
            get.return_value.json.return_value = {
                "data": {"limit_remaining": None}
            }
            unlimited = check_openrouter_budget()
            self.assertIsNone(unlimited["limit_remaining"])
            self.assertTrue(unlimited["unlimited"])

            get.return_value.json.return_value = {"data": {"limit_remaining": 5}}
            self.assertEqual(check_openrouter_budget()["limit_remaining"], 5)
            self.assertEqual(check_openrouter_budget(floor=4)["floor"], 4)

    def test_openrouter_errors_are_sanitized(self):
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "secret"}), patch(
            "pipeline.requests.get", side_effect=RuntimeError("secret")
        ):
            with self.assertRaisesRegex(
                RuntimeError, "^Could not verify OpenRouter budget$"
            ) as ctx:
                check_openrouter_budget()
            self.assertNotIn("secret", repr(ctx.exception.__cause__))

    def test_tournament_budget_checked_only_when_tier0_openrouter_is_active(self):
        with patch.dict(
            "os.environ", {"OPENROUTER_API_KEY": "or-key"}, clear=True
        ), patch(
            "bot.check_openrouter_budget", side_effect=ValueError("Below floor")
        ) as check_mock, patch("bot.build_llms") as build:
            with self.assertRaisesRegex(ValueError, "Below floor"):
                GodParticleBot(profile="tournament", publish=False)
            check_mock.assert_called_once()
            build.assert_not_called()

        # Free profile or tournament fallback without OPENROUTER_API_KEY skips OpenRouter budget check
        with patch.dict(
            "os.environ", {"GEMINI_API_KEY": "gem-key"}, clear=True
        ), patch("bot.check_openrouter_budget") as check_mock:
            bot = GodParticleBot(profile="tournament", publish=False)
            self.assertIsNone(bot.openrouter_budget)
            check_mock.assert_not_called()

    def test_history_concurrent_appends_preserve_observations(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.json"

            def append(index):
                ForecastHistory(path).append(
                    {"question_id": index, "dry_run": True}
                )

            with ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(append, range(12)))
            self.assertEqual(
                len(ForecastHistory(path).read()["observations"]), 12
            )

    def test_network_guard_blocks_metaculus_writes(self):
        import requests

        with MetaculusReadOnly() as guard:
            with self.assertRaises(ValueError):
                requests.post("https://www.metaculus.com/api/comments/create/")
            self.assertEqual(guard.write_attempts, 1)

    def test_selection_skips_submissions_and_force_overrides(self):
        question = BinaryQuestion(
            question_text="Test",
            id_of_question=123,
            already_forecasted=True,
            default_project_id=32977,
            api_json={
                "projects": {
                    "default_project": {
                        "id": 32977,
                        "bot_leaderboard_status": "bots_only",
                    }
                }
            },
        )
        with patch("bot.GuardedClient") as client:
            client.return_value.get_all_open_questions_from_tournament.return_value = [
                question
            ]
            self.assertEqual(select_questions("test", 1), [])
            self.assertEqual(
                select_questions("test", 1, force_reforecast=True), [question]
            )


class CriticTests(unittest.IsolatedAsyncioTestCase):
    async def test_framework_multiple_choice_pipeline_end_to_end(self):
        question = MultipleChoiceQuestion(
            question_text="Choose outcome",
            options=["a", "b"],
            id_of_question=10002,
            id_of_post=10002,
            page_url="https://example.test/10002",
        )
        report = await self._fixture_pipeline(
            question,
            {
                "reasoning": "Subjective prior, not an empirical rate",
                "probabilities": {"a": 7, "b": 3},
            },
        )
        self.assertAlmostEqual(
            sum(o.probability for o in report.prediction.predicted_options), 1
        )

    async def test_framework_numeric_and_discrete_pipeline_end_to_end(self):
        for discrete in [False, True]:
            question = number_question(
                discrete=discrete,
                id_of_question=10003,
                id_of_post=10003,
                page_url="https://example.test/10003",
            )
            report = await self._fixture_pipeline(
                question,
                {
                    "reasoning": "Subjective prior",
                    "percentiles": [
                        {"percentile": p, "value": v}
                        for p, v in zip([0.1, 0.5, 0.9], [10, 50, 90])
                    ],
                },
            )
            validate_cdf(report.prediction, question)

    async def _fixture_pipeline(self, question, output):
        question.default_project_id = 32977
        server = {
            "projects": {"default_project": {"id": 32977}},
            "question": {
                "id": question.id_of_question,
                "status": "open",
                "my_forecasts": {"latest": None, "history": []},
            },
        }
        with tempfile.TemporaryDirectory() as folder, patch(
            "bot.ROOT", Path(folder)
        ), patch("bot.api_get", return_value=server):
            bot = GodParticleBot(
                publish=False, history_path=Path(folder) / "history.json"
            )
            bot.run_research = AsyncMock(
                return_value="Fixture evidence; no measured base rate"
            )
            bot.get_llm = Mock(
                return_value=SimpleNamespace(
                    invoke=AsyncMock(return_value=json.dumps(output))
                )
            )
            bot.critic.audit = AsyncMock(
                return_value=CriticAudit(
                    status="pass", findings=[], summary="Assumptions labeled"
                )
            )
            reports = await bot.forecast_questions(
                [question], return_exceptions=False
            )
            self.assertEqual(bot.critic.audit.await_count, 1)
            self.assertFalse(bot.history.submitted(question.id_of_question))
            return reports[0]

    async def test_critic_is_local_and_structured(self):
        model = SimpleNamespace(
            litellm_kwargs={"base_url": "http://127.0.0.1:11434/v1"},
            invoke=AsyncMock(
                return_value=json.dumps(
                    {
                        "status": "revise",
                        "findings": ["Unverified numerical base rate"],
                        "summary": "Label the prior",
                    }
                )
            ),
        )
        audit = await LocalCritic(model).audit(
            question={}, research="saved only", traces=["30% historical rate"]
        )
        self.assertEqual(audit.status, "revise")
        self.assertIn("anchoring", model.invoke.call_args.args[0])
        with self.assertRaises(ValueError):
            LocalCritic(SimpleNamespace(litellm_kwargs={"base_url": "https://cloud"}))

    async def test_preaggregation_critic_reaudits_after_revision_and_clears_strict_quarantine(
        self,
    ):
        bot = GodParticleBot(publish=False, strict_quarantine=True)
        collection = SimpleNamespace(
            research_report="evidence",
            predictions=[
                ReasonedPrediction(
                    prediction_value=0.3, reasoning="unverified historic rate"
                )
            ],
        )
        bot.critic.audit = AsyncMock(
            side_effect=[
                CriticAudit(
                    status="revise",
                    findings=["Label prior subjective"],
                    summary="revise",
                ),
                CriticAudit(
                    status="pass",
                    findings=[],
                    summary="subjective assumption labeled",
                ),
            ]
        )
        bot._make_prediction = AsyncMock(
            return_value=ReasonedPrediction(
                prediction_value=0.4, reasoning="Subjective prior"
            )
        )
        question = BinaryQuestion(question_text="Test", id_of_question=123)
        with patch(
            "bot.TemplateBot._research_and_make_predictions",
            new=AsyncMock(return_value=collection),
        ), patch("bot.save_json"):
            result = await bot._research_and_make_predictions(question)
        self.assertEqual(result.predictions[0].prediction_value, 0.4)
        self.assertEqual(bot.critic.audit.await_count, 2)
        self.assertEqual(bot.audits[123][-1]["status"], "pass")
        self.assertTrue(
            bot.audits[question.id_of_question][0]["revision"][
                "unverified_findings"
            ]
        )

    async def test_no_revise_option_skips_revision_and_clears_revise_trap(self):
        bot = GodParticleBot(
            publish=False, strict_quarantine=True, enable_revision=False
        )
        collection = SimpleNamespace(
            research_report="evidence",
            predictions=[
                ReasonedPrediction(
                    prediction_value=0.35, reasoning="initial sample"
                )
            ],
        )
        bot.critic.audit = AsyncMock(
            return_value=CriticAudit(
                status="revise", findings=["Minor wording"], summary="revise"
            )
        )
        bot._make_prediction = AsyncMock()
        question = BinaryQuestion(question_text="Test", id_of_question=124)
        with patch(
            "bot.TemplateBot._research_and_make_predictions",
            new=AsyncMock(return_value=collection),
        ), patch("bot.save_json"):
            result = await bot._research_and_make_predictions(question)
        self.assertEqual(result.predictions[0].prediction_value, 0.35)
        bot._make_prediction.assert_not_called()
        self.assertEqual(bot.audits[124][-1]["status"], "pass")
        self.assertTrue(bot.audits[124][0]["revision_skipped"])

    async def test_blocking_critic_stops_forecast(self):
        bot = GodParticleBot(publish=False, strict_quarantine=True)
        bot.publish_reports_to_metaculus = True
        bot.critic.audit = AsyncMock(
            return_value=CriticAudit(
                status="block", findings=["Contradiction"], summary="block"
            )
        )
        collection = SimpleNamespace(research_report="evidence", predictions=[])
        with patch(
            "bot.TemplateBot._research_and_make_predictions",
            new=AsyncMock(return_value=collection),
        ), patch("bot.save_json"):
            with self.assertRaises(ValueError):
                await bot._research_and_make_predictions(
                    BinaryQuestion(question_text="Test", id_of_question=123)
                )

    async def test_dry_run_retains_flagged_forecast_for_inspection(self):
        bot = GodParticleBot(publish=False)
        bot.critic.audit = AsyncMock(
            return_value=CriticAudit(
                status="block", findings=["Contradiction"], summary="block"
            )
        )
        collection = SimpleNamespace(research_report="evidence", predictions=[])
        with patch(
            "bot.TemplateBot._research_and_make_predictions",
            new=AsyncMock(return_value=collection),
        ), patch("bot.save_json"):
            result = await bot._research_and_make_predictions(
                BinaryQuestion(question_text="Test", id_of_question=123)
            )
        self.assertIs(result, collection)
        self.assertEqual(bot.audits[123][-1]["status"], "block")


if __name__ == "__main__":
    unittest.main()
