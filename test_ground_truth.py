# SPDX-License-Identifier: MIT
"""Offline unit tests for zero-cost public ground-truth retrievers and Gemini grounding."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ground_truth import (
    compute_lognormal_prob,
    fetch_fred_series,
    fetch_yahoo_chart,
    gemini_grounded_search,
    parse_fred_csv,
    parse_kalshi_markets,
    parse_polymarket_markets,
    parse_yahoo_chart,
    search_kalshi,
    search_polymarket,
)


class GroundTruthTests(unittest.TestCase):
    def test_fred_csv_parser_handles_missing_dots_and_trailing_deltas(self):
        sample_csv = (
            "observation_date,UNRATE\n"
            "2026-08-01,4.0\n"
            "2026-09-01,.\n"
            "2026-10-01,4.1\n"
            "2026-11-01,4.3\n"
        )
        parsed = parse_fred_csv(sample_csv, tail=3)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["series_id"], "UNRATE")
        self.assertEqual(parsed["latest_date"], "2026-11-01")
        self.assertAlmostEqual(parsed["latest_value"], 4.3)
        self.assertAlmostEqual(parsed["previous_value"], 4.1)
        self.assertAlmostEqual(parsed["change_1"], 0.2)
        self.assertAlmostEqual(parsed["trailing_change"], 0.3)

    def test_fetch_fred_series_offline_mock_and_error_fallback(self):
        csv_body = "DATE,CPIAUCSL\n2026-10-01,315.0\n2026-11-01,316.5\n"
        resp = SimpleNamespace(
            status_code=200, text=csv_body, raise_for_status=lambda: None
        )
        with patch("ground_truth.requests.get", return_value=resp) as get_mock:
            res = fetch_fred_series("cpiaucsl")
            self.assertTrue(res["ok"])
            self.assertEqual(res["series_id"], "CPIAUCSL")
            self.assertAlmostEqual(res["change_1"], 1.5)
            self.assertIn("id=CPIAUCSL", get_mock.call_args.args[0])

        with patch(
            "ground_truth.requests.get", side_effect= RuntimeError("network down")
        ):
            failed = fetch_fred_series("GDP")
            self.assertFalse(failed["ok"])
            self.assertIn("FRED fetch failed", failed["error"])

    def test_compute_lognormal_prob_math_and_directions(self):
        # Zero horizon deterministic boundary
        self.assertEqual(compute_lognormal_prob(105.0, 100.0, 0.25, 0.0), 1.0)
        self.assertEqual(compute_lognormal_prob(95.0, 100.0, 0.25, 0.0), 0.0)
        self.assertEqual(
            compute_lognormal_prob(95.0, 100.0, 0.25, 0.0, direction="below"), 1.0
        )

        # Above + below probabilities sum to 1.0
        p_above = compute_lognormal_prob(100.0, 110.0, 0.30, 60.0)
        p_below = compute_lognormal_prob(
            100.0, 110.0, 0.30, 60.0, direction="below"
        )
        self.assertAlmostEqual(p_above + p_below, 1.0, places=12)
        self.assertTrue(0.15 < p_above < 0.40)

        # With drift == 0.5 * sigma^2 and spot == threshold, d2 == 0 -> prob == 0.5
        sigma = 0.20
        exact_half = compute_lognormal_prob(
            100.0, 100.0, sigma, 90.0, drift=0.5 * (sigma**2)
        )
        self.assertAlmostEqual(exact_half, 0.5, places=12)

        for bad_args in [(-10.0, 100.0, 0.2, 30.0), (100.0, 0.0, 0.2, 30.0)]:
            with self.assertRaises(ValueError):
                compute_lognormal_prob(*bad_args)

    def test_yahoo_finance_chart_parser_and_threshold_prior(self):
        # Alternate +1% and -1% log steps so volatility is well-defined
        closes = [100.0 * math.exp(0.01 if i % 2 == 0 else -0.01) for i in range(20)]
        payload = {
            "chart": {
                "result": [
                    {
                        "meta": {"symbol": "SPY", "currency": "USD"},
                        "indicators": {"quote": [{"close": closes}]},
                    }
                ]
            }
        }
        parsed = parse_yahoo_chart(payload)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["symbol"], "SPY")
        self.assertGreater(parsed["annualized_vol"], 0.10)

        resp = SimpleNamespace(
            status_code=200, json=lambda: payload, raise_for_status=lambda: None
        )
        with patch("ground_truth.requests.get", return_value=resp):
            enriched = fetch_yahoo_chart(
                "SPY", threshold=100.0, days_to_horizon=45.0
            )
            self.assertTrue(enriched["ok"])
            self.assertTrue(0.0 < enriched["threshold_prob"] < 1.0)

    def test_polymarket_and_kalshi_parsers_and_searchers(self):
        poly_payload = [
            {
                "question": "Will the Federal Reserve cut interest rates in December 2026?",
                "slug": "fed-rate-cut-dec-2026",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.73", "0.27"]',
                "volume": "1250000",
            },
            {
                "question": "Unrelated sports championship",
                "slug": "sports-2026",
                "outcomes": ["Yes", "No"],
                "outcomePrices": [0.5, 0.5],
                "volume": 100,
            },
        ]
        poly_matches = parse_polymarket_markets(
            poly_payload, query="Federal Reserve interest rates"
        )
        self.assertEqual(len(poly_matches), 1)
        self.assertAlmostEqual(poly_matches[0]["yes_probability"], 0.73)

        kalshi_payload = {
            "markets": [
                {
                    "ticker": "KXFED-26DEC",
                    "title": "Federal Reserve December rate cut",
                    "subtitle": "25 bps or more",
                    "yes_bid": 60,
                    "yes_ask": 64,
                    "volume": 8800,
                },
                {
                    "ticker": "KXCPI-26DEC",
                    "title": "December CPI above 3.0%",
                    "yes_bid_dollars": "0.31",
                    "yes_ask_dollars": "0.35",
                    "volume": 2400,
                },
            ]
        }
        kalshi_fed = parse_kalshi_markets(
            kalshi_payload, query="Federal Reserve rate cut"
        )
        self.assertEqual(len(kalshi_fed), 1)
        self.assertAlmostEqual(kalshi_fed[0]["yes_probability"], 0.62)

        kalshi_cpi = parse_kalshi_markets(
            kalshi_payload, query="December CPI", limit=1
        )
        self.assertEqual(len(kalshi_cpi), 1)
        self.assertEqual(kalshi_cpi[0]["ticker"], "KXCPI-26DEC")
        self.assertAlmostEqual(kalshi_cpi[0]["yes_probability"], 0.33)

        poly_resp = SimpleNamespace(
            status_code=200,
            json=lambda: poly_payload,
            raise_for_status=lambda: None,
        )
        kalshi_resp = SimpleNamespace(
            status_code=200,
            json=lambda: kalshi_payload,
            raise_for_status=lambda: None,
        )
        with patch("ground_truth.requests.get", return_value=poly_resp):
            self.assertEqual(
                search_polymarket("Federal Reserve")["count"], 1
            )
        with patch("ground_truth.requests.get", return_value=kalshi_resp):
            self.assertEqual(search_kalshi("Federal Reserve")["count"], 1)

    def test_gemini_grounded_search_uses_flash_lite_and_google_search_tool(self):
        gemini_body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": "BLS reported November 2026 unemployment at 4.2%."
                            }
                        ]
                    },
                    "groundingMetadata": {
                        "webSearchQueries": ["US unemployment rate November 2026"],
                        "groundingChunks": [
                            {
                                "web": {
                                    "uri": "https://www.bls.gov/news.release/empsit.nr0.htm",
                                    "title": "BLS Employment Situation",
                                }
                            }
                        ],
                    },
                }
            ]
        }
        resp = SimpleNamespace(
            status_code=200,
            json=lambda: gemini_body,
            raise_for_status=lambda: None,
        )
        with patch.dict(
            "os.environ", {"GEMINI_API_KEY": "secret-gem-key"}, clear=True
        ), patch("ground_truth.requests.post", return_value=resp) as post_mock:
            result = gemini_grounded_search("What is US unemployment?")
            self.assertTrue(result["ok"])
            self.assertEqual(result["model"], "gemini-3.5-flash-lite")
            self.assertEqual(result["source_count"], 1)
            self.assertIn("4.2%", result["text"])
            sent_url = post_mock.call_args.args[0]
            sent_payload = post_mock.call_args.kwargs["json"]
            sent_headers = post_mock.call_args.kwargs["headers"]
            self.assertIn("gemini-3.5-flash-lite:generateContent", sent_url)
            self.assertNotIn("secret-gem-key", sent_url)
            self.assertEqual(sent_headers["x-goog-api-key"], "secret-gem-key")
            self.assertEqual(sent_payload["tools"], [{"google_search": {}}])
            self.assertGreaterEqual(
                sent_payload["generationConfig"]["maxOutputTokens"], 4096
            )

        # Missing key returns clean structured fallback without raising
        with patch.dict("os.environ", {}, clear=True):
            missing = gemini_grounded_search("What is US unemployment?")
            self.assertFalse(missing["ok"])
            self.assertEqual(missing["text"], "")

        # Error path never exposes secret key
        with patch.dict(
            "os.environ", {"GEMINI_API_KEY": "private-gem-secret"}, clear=True
        ), patch(
            "ground_truth.requests.post",
            side_effect=RuntimeError("private-gem-secret"),
        ):
            errored = gemini_grounded_search("Query")
            self.assertFalse(errored["ok"])
            self.assertNotIn("private-gem-secret", errored["error"])


if __name__ == "__main__":
    unittest.main()
