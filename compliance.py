"""Development boundaries and server-authoritative submission state."""

from datetime import datetime, timezone


def is_testing_or_closed(question):
    state = getattr(question.state, "value", question.state)
    project = question.api_json.get("projects", {}).get("default_project", {})
    return (question.default_project_id == 32977 or project.get("id") == 32977
            or state in {"closed", "resolved"})


def require_development_question(question):
    if not is_testing_or_closed(question):
        raise ValueError("Development forecasts require bot-testing-area or an already-closed question")


def server_forecasts(question_json):
    forecasts = question_json.get("my_forecasts")
    if (not isinstance(forecasts, dict) or not isinstance(forecasts.get("history"), list)
            or "latest" not in forecasts):
        raise ValueError("Server my_forecasts is unavailable; refusing inference or publication")
    return forecasts


def has_server_forecast(question_json):
    forecasts = server_forecasts(question_json)
    return bool(forecasts["history"] or forecasts["latest"])


def comment_marker(question_id):
    return f"[GodParticle-bot question_id={question_id}]"


def private_reasoning_exists(*, get, post_id, question_id, author_id, grouped):
    """Read only this bot's private comments; fail closed on unreadable pagination."""
    for page in range(50):
        data = get("/comments/", params={"post": post_id, "author": author_id,
                   "is_private": "true", "include_deleted": "false", "limit": 100,
                   "offset": page * 100})
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ValueError("Cannot verify private comment state")
        for comment in data["results"]:
            author = comment.get("author") or {}
            own = author.get("id") == author_id if isinstance(author, dict) else author == author_id
            if not own or not comment.get("is_private") or comment.get("is_soft_deleted"):
                continue
            text = comment.get("text") or ""
            included = comment.get("included_forecast") or {}
            matches = (comment_marker(question_id) in text or
                       included.get("question_id", included.get("question")) == question_id)
            if text.strip() and (matches or not grouped):
                return True
        if not data.get("next"):
            return False
    raise ValueError("Private comment pagination exceeded safety bound")


def already_submitted_record(question, *, comment_status):
    return {"question_id": question.id_of_question, "question_url": question.page_url,
            "dry_run": False, "submission_verified": True, "source": "server_my_forecasts",
            "comment_status": comment_status, "observed_at": datetime.now(timezone.utc).isoformat()}
