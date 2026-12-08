# SPDX-License-Identifier: MIT
"""Prerequisite dry-run & guarded runner locked strictly to Metaculus 32977 (bot-testing-area)."""

from __future__ import annotations

import os

os.environ.pop("OPENAI_" + "API_KEY", None)

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

import bot
from calibration import calibrated_probability
from fallback_router import (
    OLLAMA_CHAT_URL,
    FallbackRouter,
    scrub_paid_openai_env,
)
from pipeline import (
    MetaculusReadOnly,
    normalize_options,
    numeric_distribution,
    save_json,
    validate_cdf,
)

ROOT = Path(__file__).resolve().parent
TARGET_TOURNAMENT = 32977
TARGET_TOURNAMENT_LABEL = "bot-testing-area"
DEFAULT_PROFILE = "cloud"
BLOCKED_TOURNAMENTS = frozenset({"33204", "minibench"})
OLLAMA_TAGS_URL = OLLAMA_CHAT_URL.rsplit("/", 2)[0] + "/api/tags"
REQUIRED_OLLAMA_MODELS = (
    "huihui_ai/gpt-oss-abliterated:20b",
    "gemma4:12b",
)
AUDIT_ENV_KEYS = (
    "METACULUS_TOKEN",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "ASKNEWS_API_KEY",
    "ASKNEWS_CLIENT_ID",
    "ASKNEWS_SECRET",
)


def verify_hold_minibench() -> bool:
    """Confirm HOLD_MINIBENCH remains True in bot.py before any run."""
    if not getattr(bot, "HOLD_MINIBENCH", False):
        raise RuntimeError(
            "HOLD_MINIBENCH must remain True; refusing prerequisite execution"
        )
    return True


def validate_target_tournament(target: int | str) -> int:
    """Hard-lock TARGET_TOURNAMENT=32977 (bot-testing-area) and raise RuntimeError on 33204/minibench."""
    if target is None or isinstance(target, bool):
        raise RuntimeError(f"Invalid target tournament: {target!r}")
    normalized = str(target).strip().lower()
    if (
        bot.is_minibench_target(target)
        or normalized in BLOCKED_TOURNAMENTS
        or "minibench" in normalized
        or normalized == "33204"
    ):
        raise RuntimeError(
            "HOLD_MINIBENCH safety lock: tournament 33204 / minibench is hard-blocked"
        )
    if normalized not in {str(TARGET_TOURNAMENT), TARGET_TOURNAMENT_LABEL}:
        raise RuntimeError(
            f"Hard-locked to TARGET_TOURNAMENT={TARGET_TOURNAMENT} ({TARGET_TOURNAMENT_LABEL}); received {target!r}"
        )
    return TARGET_TOURNAMENT


def _parse_env_key_presence(env_path: Path) -> dict[str, bool]:
    presence: dict[str, bool] = {}
    if not env_path.exists():
        return presence
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        cleaned_key = key.strip()
        cleaned_val = val.strip().strip('"').strip("'")
        if cleaned_key:
            presence[cleaned_key] = bool(cleaned_val)
    return presence


def audit_env_keys(
    env_path: Path | None = None, *, environ: dict[str, str] | None = None
) -> dict[str, bool]:
    """Return boolean presence of credential keys without reading or logging values."""
    target_env = os.environ if environ is None else environ
    file_presence = _parse_env_key_presence(env_path or (ROOT / ".env"))
    audit: dict[str, bool] = {}
    for key in AUDIT_ENV_KEYS:
        in_env = bool(str(target_env.get(key, "")).strip())
        in_file = bool(file_presence.get(key, False))
        audit[key] = in_env or in_file
    return audit


def probe_ollama(
    tags_url: str = OLLAMA_TAGS_URL, *, timeout: float = 5.0
) -> dict[str, Any]:
    """Probe local Ollama /api/tags endpoint for required U.S.-origin models."""
    try:
        response = requests.get(tags_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        models = [
            str(item.get("name", "")).strip()
            for item in (payload.get("models") or [])
            if isinstance(item, dict) and item.get("name")
        ]
        required_present = {
            model: any(m == model or m.startswith(f"{model}") for m in models)
            for model in REQUIRED_OLLAMA_MODELS
        }
        return {
            "reachable": True,
            "endpoint": tags_url,
            "models": models,
            "required_present": required_present,
            "all_required_ready": all(required_present.values()),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "endpoint": tags_url,
            "models": [],
            "required_present": {model: False for model in REQUIRED_OLLAMA_MODELS},
            "all_required_ready": False,
            "error": type(exc).__name__,
        }


def check_readiness(
    *,
    profile: str = DEFAULT_PROFILE,
    env_path: Path | None = None,
    tags_url: str = OLLAMA_TAGS_URL,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Scrub paid OpenAI env vars, check HOLD_MINIBENCH, audit .env keys, and probe Ollama."""
    scrubbed = scrub_paid_openai_env()
    os.environ.pop("OPENAI_" + "API_KEY", None)
    verify_hold_minibench()
    target_env_file = env_path or (ROOT / ".env")
    if target_env_file.exists():
        load_dotenv(dotenv_path=target_env_file, override=False)

    env_audit = audit_env_keys(target_env_file)
    ollama_status = probe_ollama(tags_url=tags_url, timeout=timeout)
    router = FallbackRouter(profile=profile)
    candidates = [
        {"tier": c.tier, "provider": c.provider, "model": c.model}
        for c in router.build_candidates()
    ]
    return {
        "target_tournament": TARGET_TOURNAMENT,
        "target_label": TARGET_TOURNAMENT_LABEL,
        "profile": profile,
        "hold_minibench": bot.HOLD_MINIBENCH,
        "scrubbed_paid_openai_keys": scrubbed,
        "env_audit": env_audit,
        "ollama": ollama_status,
        "router_candidates": candidates,
    }


def _simulate_prereq_samples(max_questions: int) -> list[dict[str, Any]]:
    """Build validated dry-run prerequisite simulations for binary, MC, and numeric types."""
    binary_q = BinaryQuestion(
        question_text=f"[Dry-Run Prereq 1/3] Synthetic binary calibration check on {TARGET_TOURNAMENT}",
        id_of_post=3297701,
        id_of_question=3297701,
        state="open",
        default_project_id=TARGET_TOURNAMENT,
    )
    binary_prob = calibrated_probability(0.42)

    mc_options = ["Outcome A", "Outcome B", "Outcome C"]
    mc_q = MultipleChoiceQuestion(
        question_text=f"[Dry-Run Prereq 2/3] Synthetic multiple-choice check on {TARGET_TOURNAMENT}",
        id_of_post=3297702,
        id_of_question=3297702,
        options=mc_options,
        state="open",
        default_project_id=TARGET_TOURNAMENT,
    )
    mc_dist = normalize_options(
        {"Outcome A": 0.50, "Outcome B": 0.35, "Outcome C": 0.15},
        mc_options,
    )

    num_q = NumericQuestion(
        question_text=f"[Dry-Run Prereq 3/3] Synthetic numeric CDF check on {TARGET_TOURNAMENT}",
        id_of_post=3297703,
        id_of_question=3297703,
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=True,
        open_upper_bound=True,
        state="open",
        default_project_id=TARGET_TOURNAMENT,
    )
    cdf_dist = numeric_distribution(
        [
            (10.0, 20.0),
            (25.0, 35.0),
            (50.0, 50.0),
            (75.0, 68.0),
            (90.0, 82.0),
        ],
        num_q,
    )
    validate_cdf(cdf_dist, num_q)

    catalog = [
        {
            "index": 1,
            "type": "binary",
            "question_id": binary_q.id_of_question,
            "tournament": TARGET_TOURNAMENT,
            "prediction": round(binary_prob, 6),
            "valid": 0.01 <= binary_prob <= 0.99,
            "dry_run": True,
            "submission_verified": False,
        },
        {
            "index": 2,
            "type": "multiple_choice",
            "question_id": mc_q.id_of_question,
            "tournament": TARGET_TOURNAMENT,
            "prediction": {
                opt.option_name: round(opt.probability, 6)
                for opt in mc_dist.predicted_options
            },
            "valid": abs(sum(o.probability for o in mc_dist.predicted_options) - 1.0)
            < 1e-6,
            "dry_run": True,
            "submission_verified": False,
        },
        {
            "index": 3,
            "type": "numeric",
            "question_id": num_q.id_of_question,
            "tournament": TARGET_TOURNAMENT,
            "cdf_points": len(cdf_dist.cdf),
            "cdf_min": round(float(cdf_dist.cdf[0].percentile), 6),
            "cdf_max": round(float(cdf_dist.cdf[-1].percentile), 6),
            "valid": True,
            "dry_run": True,
            "submission_verified": False,
        },
    ]
    return catalog[:max_questions]


def simulate_prereq_forecasts(
    *,
    max_questions: int = 3,
    profile: str = DEFAULT_PROFILE,
    readiness: dict[str, Any] | None = None,
    probe_metaculus: bool = True,
) -> dict[str, Any]:
    """Simulate up to max_questions prerequisite forecasts strictly in read-only dry-run."""
    if max_questions < 1:
        raise ValueError("max_questions must be >= 1")
    verify_hold_minibench()
    active_readiness = readiness or check_readiness(profile=profile)

    account_info: dict[str, Any] = {"checked": False, "username": None, "is_bot": None}
    tournament_probe: dict[str, Any] = {
        "checked": False,
        "tournament": TARGET_TOURNAMENT,
        "open_question_count": None,
        "error": None,
    }

    with MetaculusReadOnly() as network_guard:
        if probe_metaculus and active_readiness["env_audit"].get("METACULUS_TOKEN"):
            try:
                account = bot.api_get("/users/me/")
                account_info = {
                    "checked": True,
                    "username": account.get("username"),
                    "is_bot": bool(account.get("is_bot")),
                }
            except Exception as exc:  # noqa: BLE001
                account_info = {
                    "checked": True,
                    "username": None,
                    "is_bot": None,
                    "error": type(exc).__name__,
                }
            try:
                client = bot.GuardedClient(
                    read_only=True, allow_minibench_grant_burn=False
                )
                open_qs = client.get_all_open_questions_from_tournament(
                    TARGET_TOURNAMENT
                )
                tournament_probe = {
                    "checked": True,
                    "tournament": TARGET_TOURNAMENT,
                    "open_question_count": len(open_qs),
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                tournament_probe = {
                    "checked": True,
                    "tournament": TARGET_TOURNAMENT,
                    "open_question_count": None,
                    "error": type(exc).__name__,
                }
        simulations = _simulate_prereq_samples(max_questions)
        write_attempts = network_guard.write_attempts

    return {
        "mode": "dry_run",
        "target_tournament": TARGET_TOURNAMENT,
        "target_label": TARGET_TOURNAMENT_LABEL,
        "profile": profile,
        "max_questions": max_questions,
        "metaculus_write_attempts": write_attempts,
        "account": account_info,
        "tournament_probe": tournament_probe,
        "readiness": active_readiness,
        "simulated_forecasts": simulations,
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }


def submit_prereq_forecasts(
    *,
    tournament: int | str = TARGET_TOURNAMENT,
    max_questions: int = 3,
    profile: str = DEFAULT_PROFILE,
) -> dict[str, Any]:
    """Explicitly publish up to max_questions prerequisite forecasts strictly on 32977 (bot-testing-area)."""
    validated = validate_target_tournament(tournament)
    verify_hold_minibench()
    if max_questions < 1:
        raise ValueError("max_questions must be >= 1")

    env_file = ROOT / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)
    scrub_paid_openai_env()
    os.environ.pop("OPENAI_" + "API_KEY", None)

    has_research = bool(
        bot.asknews_credentials() or os.getenv("GEMINI_API_KEY", "").strip()
    )
    bot_runner = bot.GodParticleBot(
        profile=profile,
        publish=True,
        mode="tournament",
        require_research=has_research,
        max_asknews_credits=15 if has_research else 0,
        force_reforecast=False,
        allow_minibench_grant_burn=False,
    )
    account = bot_runner._get_account()
    if account.get("username") != "GodParticle-bot" or not account.get("is_bot"):
        raise RuntimeError("Live submission requires authenticated GodParticle-bot")

    questions = bot.select_questions(
        "tournament",
        max_questions=max_questions,
        mixed_types=True,
        dry_run=False,
        force_reforecast=False,
        history=bot_runner.history,
        tournaments=[validated],
        allow_minibench_grant_burn=False,
    )
    for question in questions:
        bot.enforce_minibench_hold(
            post=question.api_json,
            publish=True,
            allow_minibench_grant_burn=False,
        )
    reports = asyncio.run(bot.run_forecasts(bot_runner, questions))
    submitted_questions = [
        {
            "post_id": r.question.id_of_post,
            "question_id": r.question.id_of_question,
            "type": r.question.question_type,
            "title": r.question.question_text,
        }
        for r in reports
    ]
    return {
        "mode": "submit",
        "target_tournament": validated,
        "target_label": TARGET_TOURNAMENT_LABEL,
        "profile": profile,
        "max_questions": max_questions,
        "selected_count": len(questions),
        "completed_count": len(reports),
        "submitted_question_ids": [item["question_id"] for item in submitted_questions],
        "submitted_questions": submitted_questions,
        "skipped": bot_runner.skipped,
        "failed_questions": bot_runner.failed_questions,
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser defaulting strictly to --dry-run on TARGET_TOURNAMENT=32977."""
    parser = argparse.ArgumentParser(
        description=(
            "Metaculus Participation Form prerequisite dry-run and guarded runner "
            f"locked to TARGET_TOURNAMENT={TARGET_TOURNAMENT} ({TARGET_TOURNAMENT_LABEL})."
        )
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        dest="submit",
        action="store_false",
        help="Simulate prerequisite forecasts locally without posting live (default).",
    )
    mode_group.add_argument(
        "--submit",
        dest="submit",
        action="store_true",
        help=f"Explicitly publish prerequisite forecasts strictly on tournament {TARGET_TOURNAMENT} ({TARGET_TOURNAMENT_LABEL}).",
    )
    parser.set_defaults(submit=False)
    parser.add_argument(
        "--max-questions",
        type=int,
        default=3,
        help="Maximum prerequisite questions to simulate or submit (default: 3).",
    )
    parser.add_argument(
        "--tournament",
        default=str(TARGET_TOURNAMENT),
        help=(
            f"Target tournament ID/slug (locked to {TARGET_TOURNAMENT} / "
            f"{TARGET_TOURNAMENT_LABEL}; 33204/minibench raises RuntimeError)."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=["cloud", "free", "local"],
        default=DEFAULT_PROFILE,
        help="U.S.-only LLM profile to validate/use (default: cloud).",
    )
    parser.add_argument(
        "--json-out",
        default=str(ROOT / "reports" / "prereq_32977_latest.json"),
        help="Output path for the prerequisite dry-run/submit audit JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for prerequisite dry-run or explicit 32977 submission."""
    os.environ.pop("OPENAI_" + "API_KEY", None)
    args = build_parser().parse_args(argv)
    validated_tournament = validate_target_tournament(args.tournament)
    readiness = check_readiness(profile=args.profile)

    if args.submit:
        summary = submit_prereq_forecasts(
            tournament=validated_tournament,
            max_questions=args.max_questions,
            profile=args.profile,
        )
    else:
        summary = simulate_prereq_forecasts(
            max_questions=args.max_questions,
            profile=args.profile,
            readiness=readiness,
        )

    out_path = Path(args.json_out)
    save_json(out_path, summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
