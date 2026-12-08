# SPDX-License-Identifier: MIT
"""Unit tests for run_prereq_33121.py safety locks, readiness checks, and dry-run flow."""

from __future__ import annotations

import os

os.environ.pop("OPENAI_" + "API_KEY", None)

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import bot
import run_prereq_33121 as prereq


class Prereq33121Tests(unittest.TestCase):
    def test_hold_minibench_remains_locked(self) -> None:
        self.assertTrue(bot.HOLD_MINIBENCH)
        self.assertTrue(prereq.verify_hold_minibench())
        with patch.object(bot, "HOLD_MINIBENCH", False):
            with self.assertRaises(RuntimeError):
                prereq.verify_hold_minibench()

    def test_target_tournament_hard_lock_blocks_minibench(self) -> None:
        self.assertEqual(prereq.validate_target_tournament(32977), 32977)
        self.assertEqual(prereq.validate_target_tournament("32977"), 32977)
        self.assertEqual(prereq.validate_target_tournament("bot-testing-area"), 32977)
        for blocked in (33204, "33204", "minibench", "MiniBench", "minibench-q4", 33121):
            with self.assertRaises(RuntimeError):
                prereq.validate_target_tournament(blocked)

    def test_audit_env_keys_reports_booleans_without_secrets(self) -> None:
        with TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "METACULUS_TOKEN=super-secret-value\n"
                "ASKNEWS_API_KEY=another-secret\n"
                "ASKNEWS_CLIENT_ID=\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                audit = prereq.audit_env_keys(env_file, environ={})
            self.assertEqual(
                audit,
                {
                    "METACULUS_TOKEN": True,
                    "GEMINI_API_KEY": False,
                    "GROQ_API_KEY": False,
                    "ASKNEWS_API_KEY": True,
                    "ASKNEWS_CLIENT_ID": False,
                    "ASKNEWS_SECRET": False,
                },
            )
            serialized = repr(audit)
            self.assertNotIn("super-secret-value", serialized)
            self.assertNotIn("another-secret", serialized)

    def test_probe_ollama_detects_required_models(self) -> None:
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "models": [
                {"name": "huihui_ai/gpt-oss-abliterated:20b"},
                {"name": "gemma4:12b"},
            ]
        }
        with patch.object(prereq.requests, "get", return_value=mock_response) as get_mock:
            result = prereq.probe_ollama(timeout=5.0)
        get_mock.assert_called_once_with(prereq.OLLAMA_TAGS_URL, timeout=5.0)
        self.assertTrue(result["reachable"])
        self.assertTrue(result["all_required_ready"])

    def test_check_readiness_scrubs_paid_openai_env(self) -> None:
        paid_key = "OPENAI_" + "API_KEY"
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "models": [
                {"name": "huihui_ai/gpt-oss-abliterated:20b"},
                {"name": "gemma4:12b"},
            ]
        }
        with TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("METACULUS_TOKEN=tok\n", encoding="utf-8")
            with patch.dict(os.environ, {paid_key: "sk-fake-paid"}, clear=True):
                with patch.object(prereq.requests, "get", return_value=mock_response):
                    readiness = prereq.check_readiness(env_path=env_file)
                self.assertNotIn(paid_key, os.environ)
                self.assertIn(paid_key, readiness["scrubbed_paid_openai_keys"])
                self.assertEqual(readiness["target_tournament"], 32977)
                self.assertEqual(readiness["profile"], "cloud")

    def test_dry_run_default_writes_zero_metaculus_posts(self) -> None:
        mock_response = Mock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "models": [
                {"name": "huihui_ai/gpt-oss-abliterated:20b"},
                {"name": "gemma4:12b"},
            ]
        }
        with TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "prereq_out.json"
            with patch.object(prereq.requests, "get", return_value=mock_response):
                with patch.object(
                    bot,
                    "api_get",
                    return_value={"username": "GodParticle-bot", "is_bot": True},
                ):
                    with patch.object(
                        bot.GuardedClient,
                        "get_all_open_questions_from_tournament",
                        return_value=[],
                    ):
                        exit_code = prereq.main(
                            ["--max-questions", "3", "--json-out", str(out_file)]
                        )
            self.assertEqual(exit_code, 0)
            payload = out_file.read_text(encoding="utf-8")
            self.assertIn('"mode": "dry_run"', payload)
            self.assertIn('"metaculus_write_attempts": 0', payload)
            self.assertIn('"target_tournament": 32977', payload)
            self.assertIn('"profile": "cloud"', payload)

    def test_cli_rejects_minibench_tournament(self) -> None:
        with self.assertRaises(RuntimeError):
            prereq.main(["--tournament", "33204"])
        with self.assertRaises(RuntimeError):
            prereq.main(["--tournament", "minibench"])


if __name__ == "__main__":
    unittest.main()
