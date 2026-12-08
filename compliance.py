# SPDX-License-Identifier: MIT
"""Development boundaries, 3.0-hour window gates, and server submission state."""

from datetime import datetime, timezone


def is_testing_or_closed(question):
    state = getattr(question.state, "value", question.state)
    project = question.api_json.get("projects", {}).get("default_project", {})
    return (
        question.default_project_id == 32977
        or project.get("id") == 32977
        or state in {"closed", "resolved"}
    )


def require_development_question(question):
    if not is_testing_or_closed(question):
        raise ValueError(
            "Development forecasts require bot-testing-area or an already-closed question"
        )


def hours_until_close(question, *, now=None):
    """Return remaining open hours until scheduled question close, or None if unset."""
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    close_dt = getattr(question, "close_time", None)
    if close_dt is None:
        api_json = getattr(question, "api_json", None) or {}
        q_json = api_json.get("question") or api_json
        raw_close = q_json.get("scheduled_close_time") or q_json.get("close_time")
        if isinstance(raw_close, str) and raw_close.strip():
            normalized = raw_close.strip().replace("Z", "+00:00")
            try:
                close_dt = datetime.fromisoformat(normalized)
            except ValueError:
                close_dt = None

    if close_dt is None:
        return None
    if close_dt.tzinfo is None:
        close_dt = close_dt.replace(tzinfo=timezone.utc)
    return (close_dt - ref_now).total_seconds() / 3600.0


def within_close_window(question, *, min_hours=0.0, max_hours=None, now=None):
    """Gate questions by remaining hours until close (e.g., 3.0-hour MiniBench windows)."""
    remaining = hours_until_close(question, now=now)
    if remaining is None:
        return max_hours is None
    if remaining <= min_hours:
        return False
    if max_hours is not None and remaining > max_hours:
        return False
    return True


def minibench_window_open(
    question, *, backup_runner=False, heartbeat_age_minutes=None, now=None
):
    """Evaluate 3.0-hour primary window or 0.08..0.75h dual-host backup window."""
    if getattr(question, "already_forecasted", False):
        return False
    api_json = getattr(question, "api_json", None) or {}
    q_json = api_json.get("question") or {}
    my_forecasts = q_json.get("my_forecasts")
    if isinstance(my_forecasts, dict) and (
        my_forecasts.get("latest") or my_forecasts.get("history")
    ):
        return False

    if backup_runner:
        if heartbeat_age_minutes is None or heartbeat_age_minutes <= 45.0:
            return False
        return within_close_window(question, min_hours=0.08, max_hours=0.75, now=now)
    return within_close_window(question, min_hours=0.08, max_hours=3.0, now=now)


def server_forecasts(question_json):
    forecasts = question_json.get("my_forecasts")
    if (
        not isinstance(forecasts, dict)
        or not isinstance(forecasts.get("history"), list)
        or "latest" not in forecasts
    ):
        raise ValueError(
            "Server my_forecasts is unavailable; refusing inference or publication"
        )
    return forecasts


def has_server_forecast(question_json):
    forecasts = server_forecasts(question_json)
    return bool(forecasts["history"] or forecasts["latest"])


def comment_marker(question_id):
    return f"[GodParticle-bot question_id={question_id}]"


def private_reasoning_exists(*, get, post_id, question_id, author_id, grouped):
    """Read only this bot's private comments; fail closed on unreadable pagination."""
    for page in range(50):
        data = get(
            "/comments/",
            params={
                "post": post_id,
                "author": author_id,
                "is_private": "true",
                "include_deleted": "false",
                "limit": 100,
                "offset": page * 100,
            },
        )
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ValueError("Cannot verify private comment state")
        for comment in data["results"]:
            author = comment.get("author") or {}
            own = (
                author.get("id") == author_id
                if isinstance(author, dict)
                else author == author_id
            )
            if (
                not own
                or not comment.get("is_private")
                or comment.get("is_soft_deleted")
            ):
                continue
            text = comment.get("text") or ""
            included = comment.get("included_forecast") or {}
            matches = (
                comment_marker(question_id) in text
                or included.get("question_id", included.get("question")) == question_id
            )
            if text.strip() and (matches or not grouped):
                return True
        if not data.get("next"):
            return False
    raise ValueError("Private comment pagination exceeded safety bound")


def already_submitted_record(question, *, comment_status):
    return {
        "question_id": question.id_of_question,
        "question_url": question.page_url,
        "dry_run": False,
        "submission_verified": True,
        "source": "server_my_forecasts",
        "comment_status": comment_status,
        "observed_at": datetime.now(timezone.utc).isoformat(),
    }
