# SPDX-License-Identifier: MIT
"""Zero-cost deterministic public ground-truth data retrievers and Gemini grounded search."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from typing import Any
from urllib.parse import quote

import requests

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
YAHOO_CHART_BASE_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
POLYMARKET_GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
KALSHI_PUBLIC_MARKETS_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
GEMINI_REST_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

DEFAULT_GROUNDING_GEMINI_MODEL = "gemini-3.5-flash-lite"
GROUNDING_GEMINI_FALLBACK_ORDER = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-flash-lite-latest",
)

APPROVED_GROUNDING_GEMINI_MODELS = frozenset(GROUNDING_GEMINI_FALLBACK_ORDER)

_PUBLIC_HEADERS = {
    "User-Agent": "GodParticle-MetaculusBot/2.0 (MIT; +https://github.com/GodParticle72774/Metaculus)",
    "Accept": "application/json, text/csv, text/plain, */*",
}


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _query_tokens(query: str) -> list[str]:
    stop_words = {
        "the",
        "and",
        "for",
        "will",
        "what",
        "when",
        "before",
        "after",
        "with",
        "from",
        "that",
        "this",
        "than",
        "into",
        "over",
        "under",
    }
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]+", query.lower())
        if len(tok) >= 2 and tok not in stop_words
    ]
    return tokens


def parse_fred_csv(
    csv_text: str, *, series_id: str = "", tail: int = 12
) -> dict[str, Any]:
    """Parse FRED CSV observations and compute 1-step and trailing deltas."""
    if tail < 1:
        tail = 1
    reader = csv.reader(io.StringIO(csv_text or ""))
    rows = list(reader)
    if len(rows) < 2:
        return {
            "ok": False,
            "source": "fred",
            "series_id": series_id,
            "observations": [],
            "latest_date": None,
            "latest_value": None,
            "previous_date": None,
            "previous_value": None,
            "change_1": None,
            "pct_change_1": None,
            "trailing_change": None,
            "trailing_pct_change": None,
            "error": "No FRED CSV observation rows found",
        }

    header = rows[0]
    inferred_id = series_id or (header[1].strip() if len(header) > 1 else "")
    observations: list[dict[str, Any]] = []
    for row in rows[1:]:
        if len(row) < 2:
            continue
        obs_date = row[0].strip()
        raw_val = row[1].strip()
        if not obs_date or raw_val in {"", ".", "NA", "NaN", "null"}:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            observations.append({"date": obs_date, "value": val})

    if not observations:
        return {
            "ok": False,
            "source": "fred",
            "series_id": inferred_id,
            "observations": [],
            "latest_date": None,
            "latest_value": None,
            "previous_date": None,
            "previous_value": None,
            "change_1": None,
            "pct_change_1": None,
            "trailing_change": None,
            "trailing_pct_change": None,
            "error": "No finite FRED numeric observations found",
        }

    recent = observations[-tail:]
    latest = observations[-1]
    prev = observations[-2] if len(observations) >= 2 else None
    anchor = recent[0] if len(recent) >= 2 else None

    change_1 = (latest["value"] - prev["value"]) if prev else None
    pct_change_1 = (
        (change_1 / abs(prev["value"]))
        if (prev and change_1 is not None and prev["value"] != 0.0)
        else None
    )
    trailing_change = (latest["value"] - anchor["value"]) if anchor else None
    trailing_pct_change = (
        (trailing_change / abs(anchor["value"]))
        if (anchor and trailing_change is not None and anchor["value"] != 0.0)
        else None
    )

    return {
        "ok": True,
        "source": "fred",
        "series_id": inferred_id,
        "observations": recent,
        "observation_count": len(observations),
        "latest_date": latest["date"],
        "latest_value": latest["value"],
        "previous_date": prev["date"] if prev else None,
        "previous_value": prev["value"] if prev else None,
        "change_1": change_1,
        "pct_change_1": pct_change_1,
        "trailing_anchor_date": anchor["date"] if anchor else latest["date"],
        "trailing_change": trailing_change,
        "trailing_pct_change": trailing_pct_change,
        "error": None,
    }


def fetch_fred_series(
    series_id: str, *, tail: int = 12, timeout: float = 10.0
) -> dict[str, Any]:
    """Fetch public FRED CSV series without an API key."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", (series_id or "").strip()).upper()
    if not cleaned:
        return {
            "ok": False,
            "source": "fred",
            "series_id": series_id,
            "observations": [],
            "latest_date": None,
            "latest_value": None,
            "error": "Invalid FRED series_id",
        }
    url = f"{FRED_CSV_URL}?id={cleaned}"
    try:
        response = requests.get(url, headers=_PUBLIC_HEADERS, timeout=timeout)
        response.raise_for_status()
        parsed = parse_fred_csv(response.text, series_id=cleaned, tail=tail)
        parsed["url"] = url
        return parsed
    except Exception as err:
        status = getattr(getattr(err, "response", None), "status_code", None)
        return {
            "ok": False,
            "source": "fred",
            "series_id": cleaned,
            "url": url,
            "observations": [],
            "latest_date": None,
            "latest_value": None,
            "error": f"FRED fetch failed ({type(err).__name__}, HTTP {status or 'n/a'})",
        }


def compute_lognormal_prob(
    spot: float,
    threshold: float,
    annualized_vol: float,
    days_to_horizon: float = 30.0,
    *,
    drift: float = 0.0,
    direction: str = "above",
    days_per_year: float = 365.0,
) -> float:
    """Compute geometric Brownian motion terminal probability P(S_T >= threshold) or <= threshold."""
    if not all(
        math.isfinite(x)
        for x in (spot, threshold, annualized_vol, days_to_horizon, drift, days_per_year)
    ):
        raise ValueError("Log-normal parameters must be finite")
    if spot <= 0.0 or threshold <= 0.0:
        raise ValueError("Spot and threshold prices must be strictly positive")
    if days_per_year <= 0.0:
        raise ValueError("days_per_year must be strictly positive")
    if direction not in {"above", "below"}:
        raise ValueError("direction must be 'above' or 'below'")

    if days_to_horizon <= 0.0 or annualized_vol <= 0.0:
        prob_above = 1.0 if spot >= threshold else 0.0
        return prob_above if direction == "above" else (1.0 - prob_above)

    horizon_years = days_to_horizon / days_per_year
    sigma_t = annualized_vol * math.sqrt(horizon_years)
    d2 = (
        math.log(spot / threshold)
        + (drift - 0.5 * (annualized_vol**2)) * horizon_years
    ) / sigma_t
    prob_above = _normal_cdf(d2)
    result = prob_above if direction == "above" else (1.0 - prob_above)
    return min(1.0, max(0.0, result))


def parse_yahoo_chart(
    payload: dict[str, Any], *, symbol: str = "", trading_days: int = 252
) -> dict[str, Any]:
    """Extract spot price and annualized log-return volatility from Yahoo Finance v8 chart JSON."""
    results = ((payload or {}).get("chart") or {}).get("result") or []
    if not results:
        return {
            "ok": False,
            "source": "yahoo_finance",
            "symbol": symbol,
            "spot": None,
            "annualized_vol": None,
            "closes": [],
            "error": "Empty Yahoo Finance chart result",
        }
    first = results[0] or {}
    meta = first.get("meta") or {}
    resolved_symbol = symbol or str(meta.get("symbol") or "")
    quotes = ((first.get("indicators") or {}).get("quote") or [{}])[0] or {}
    raw_closes = quotes.get("close") or []
    closes = [
        float(c)
        for c in raw_closes
        if c is not None and isinstance(c, (int, float)) and math.isfinite(c) and c > 0
    ]
    if not closes:
        reg_price = meta.get("regularMarketPrice")
        if isinstance(reg_price, (int, float)) and math.isfinite(reg_price) and reg_price > 0:
            closes = [float(reg_price)]

    if not closes:
        return {
            "ok": False,
            "source": "yahoo_finance",
            "symbol": resolved_symbol,
            "spot": None,
            "annualized_vol": None,
            "closes": [],
            "error": "No valid positive close prices in Yahoo Finance payload",
        }

    spot = closes[-1]
    log_returns = [
        math.log(curr / prev) for prev, curr in zip(closes, closes[1:]) if prev > 0
    ]
    if len(log_returns) >= 2:
        mean_ret = sum(log_returns) / len(log_returns)
        variance = sum((r - mean_ret) ** 2 for r in log_returns) / (
            len(log_returns) - 1
        )
        daily_vol = math.sqrt(max(0.0, variance))
        annualized_vol: float | None = daily_vol * math.sqrt(max(1, trading_days))
    else:
        annualized_vol = None

    return {
        "ok": True,
        "source": "yahoo_finance",
        "symbol": resolved_symbol,
        "currency": meta.get("currency"),
        "spot": spot,
        "sample_closes": len(closes),
        "annualized_vol": annualized_vol,
        "error": None,
    }


def fetch_yahoo_chart(
    symbol: str,
    *,
    range_str: str = "3mo",
    interval: str = "1d",
    threshold: float | None = None,
    days_to_horizon: float | None = None,
    direction: str = "above",
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Fetch Yahoo Finance v8 chart JSON and optionally compute log-normal threshold prior."""
    cleaned = (symbol or "").strip()
    if not cleaned:
        return {
            "ok": False,
            "source": "yahoo_finance",
            "symbol": symbol,
            "spot": None,
            "annualized_vol": None,
            "error": "Empty ticker symbol",
        }
    url = f"{YAHOO_CHART_BASE_URL}/{quote(cleaned, safe='')}"
    try:
        response = requests.get(
            url,
            params={"range": range_str, "interval": interval},
            headers=_PUBLIC_HEADERS,
            timeout=timeout,
        )
        response.raise_for_status()
        parsed = parse_yahoo_chart(response.json(), symbol=cleaned)
        if (
            parsed.get("ok")
            and threshold is not None
            and days_to_horizon is not None
            and parsed.get("spot")
            and parsed.get("annualized_vol") is not None
        ):
            parsed["threshold"] = float(threshold)
            parsed["days_to_horizon"] = float(days_to_horizon)
            parsed["direction"] = direction
            parsed["threshold_prob"] = compute_lognormal_prob(
                float(parsed["spot"]),
                float(threshold),
                float(parsed["annualized_vol"]),
                float(days_to_horizon),
                direction=direction,
            )
        return parsed
    except Exception as err:
        status = getattr(getattr(err, "response", None), "status_code", None)
        return {
            "ok": False,
            "source": "yahoo_finance",
            "symbol": cleaned,
            "spot": None,
            "annualized_vol": None,
            "error": f"Yahoo Finance fetch failed ({type(err).__name__}, HTTP {status or 'n/a'})",
        }


def _extract_polymarket_yes_prob(item: dict[str, Any]) -> float | None:
    raw_outcomes = item.get("outcomes")
    outcomes: list[str] = []
    if isinstance(raw_outcomes, str):
        try:
            decoded = json.loads(raw_outcomes)
            if isinstance(decoded, list):
                outcomes = [str(o) for o in decoded]
        except ValueError:
            outcomes = []
    elif isinstance(raw_outcomes, list):
        outcomes = [str(o) for o in raw_outcomes]

    raw_prices = item.get("outcomePrices")
    prices: list[float] = []
    if isinstance(raw_prices, str):
        try:
            decoded_p = json.loads(raw_prices)
            if isinstance(decoded_p, list):
                prices = [float(p) for p in decoded_p]
        except (ValueError, TypeError):
            prices = []
    elif isinstance(raw_prices, list):
        try:
            prices = [float(p) for p in raw_prices]
        except (ValueError, TypeError):
            prices = []

    if prices:
        yes_idx = next(
            (i for i, label in enumerate(outcomes) if label.strip().lower() == "yes"),
            0,
        )
        if 0 <= yes_idx < len(prices) and math.isfinite(prices[yes_idx]):
            val = prices[yes_idx]
            return val / 100.0 if val > 1.0 else min(1.0, max(0.0, val))

    for fallback_key in ("lastTradePrice", "probability"):
        raw = item.get(fallback_key)
        if raw is not None:
            try:
                val = float(raw)
                if math.isfinite(val):
                    return val / 100.0 if val > 1.0 else min(1.0, max(0.0, val))
            except (ValueError, TypeError):
                continue
    return None


def parse_polymarket_markets(
    payload: Any, *, query: str = "", limit: int = 5
) -> list[dict[str, Any]]:
    """Parse and rank Polymarket Gamma markets response."""
    items = (
        payload
        if isinstance(payload, list)
        else (payload.get("data") or payload.get("markets") or [])
        if isinstance(payload, dict)
        else []
    )
    tokens = _query_tokens(query)
    scored: list[tuple[int, float, dict[str, Any]]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        yes_prob = _extract_polymarket_yes_prob(item)
        if yes_prob is None:
            continue
        title = str(item.get("question") or item.get("title") or "").strip()
        slug = str(item.get("slug") or "").strip()
        haystack = f"{title} {slug} {item.get('description', '')}".lower()
        overlap = sum(1 for tok in tokens if tok in haystack) if tokens else 1
        if tokens and overlap == 0:
            continue
        try:
            volume = float(item.get("volume") or 0.0)
        except (TypeError, ValueError):
            volume = 0.0
        scored.append(
            (
                overlap,
                volume,
                {
                    "question": title,
                    "slug": slug,
                    "yes_probability": round(yes_prob, 6),
                    "volume": volume,
                },
            )
        )
    scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [entry[2] for entry in scored[: max(1, limit)]]


def search_polymarket(
    query: str, *, limit: int = 5, timeout: float = 10.0
) -> dict[str, Any]:
    """Query Polymarket public Gamma API for active market-implied probabilities."""
    cleaned = (query or "").strip()
    if not cleaned:
        return {
            "ok": False,
            "source": "polymarket",
            "query": query,
            "markets": [],
            "error": "Empty search query",
        }
    try:
        response = requests.get(
            POLYMARKET_GAMMA_MARKETS_URL,
            params={"closed": "false", "limit": max(20, limit * 5)},
            headers=_PUBLIC_HEADERS,
            timeout=timeout,
        )
        response.raise_for_status()
        markets = parse_polymarket_markets(
            response.json(), query=cleaned, limit=limit
        )
        return {
            "ok": True,
            "source": "polymarket",
            "query": cleaned,
            "markets": markets,
            "count": len(markets),
            "error": None,
        }
    except Exception as err:
        status = getattr(getattr(err, "response", None), "status_code", None)
        return {
            "ok": False,
            "source": "polymarket",
            "query": cleaned,
            "markets": [],
            "count": 0,
            "error": f"Polymarket search failed ({type(err).__name__}, HTTP {status or 'n/a'})",
        }


def _normalize_kalshi_price(raw_value: Any, *, is_dollar_field: bool = False) -> float | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0.0:
        return None
    if is_dollar_field:
        return min(1.0, max(0.0, numeric))
    if isinstance(raw_value, int) or numeric > 1.0:
        return min(1.0, max(0.0, numeric / 100.0))
    return min(1.0, max(0.0, numeric))


def _extract_kalshi_yes_prob(item: dict[str, Any]) -> float | None:
    bid_d = _normalize_kalshi_price(
        item.get("yes_bid_dollars"), is_dollar_field=True
    )
    ask_d = _normalize_kalshi_price(
        item.get("yes_ask_dollars"), is_dollar_field=True
    )
    if bid_d is not None and ask_d is not None and ask_d >= bid_d and ask_d > 0.0:
        return 0.5 * (bid_d + ask_d)

    last_d = _normalize_kalshi_price(
        item.get("last_price_dollars"), is_dollar_field=True
    )
    if last_d is not None and last_d > 0.0:
        return last_d

    bid = _normalize_kalshi_price(item.get("yes_bid"))
    ask = _normalize_kalshi_price(item.get("yes_ask"))
    if bid is not None and ask is not None and ask >= bid and ask > 0.0:
        return 0.5 * (bid + ask)

    last_p = _normalize_kalshi_price(item.get("last_price"))
    if last_p is not None:
        return last_p
    return bid if bid is not None else ask


def parse_kalshi_markets(
    payload: Any, *, query: str = "", limit: int = 5
) -> list[dict[str, Any]]:
    """Parse and rank Kalshi public v2 markets response."""
    items = (
        payload.get("markets")
        if isinstance(payload, dict) and isinstance(payload.get("markets"), list)
        else payload
        if isinstance(payload, list)
        else []
    )
    tokens = _query_tokens(query)
    scored: list[tuple[int, float, dict[str, Any]]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        yes_prob = _extract_kalshi_yes_prob(item)
        if yes_prob is None:
            continue
        ticker = str(item.get("ticker") or "").strip()
        title = str(item.get("title") or "").strip()
        subtitle = str(item.get("subtitle") or "").strip()
        haystack = f"{ticker} {title} {subtitle} {item.get('event_ticker', '')}".lower()
        overlap = sum(1 for tok in tokens if tok in haystack) if tokens else 1
        if tokens and overlap == 0:
            continue
        try:
            volume = float(item.get("volume") or 0.0)
        except (TypeError, ValueError):
            volume = 0.0
        scored.append(
            (
                overlap,
                volume,
                {
                    "ticker": ticker,
                    "title": title,
                    "subtitle": subtitle,
                    "yes_probability": round(yes_prob, 6),
                    "volume": volume,
                },
            )
        )
    scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [entry[2] for entry in scored[: max(1, limit)]]


def search_kalshi(
    query: str, *, limit: int = 5, timeout: float = 10.0
) -> dict[str, Any]:
    """Query Kalshi public v2 markets API for market-implied probabilities."""
    cleaned = (query or "").strip()
    if not cleaned:
        return {
            "ok": False,
            "source": "kalshi",
            "query": query,
            "markets": [],
            "error": "Empty search query",
        }
    try:
        response = requests.get(
            KALSHI_PUBLIC_MARKETS_URL,
            params={"status": "open", "limit": 100},
            headers=_PUBLIC_HEADERS,
            timeout=timeout,
        )
        response.raise_for_status()
        markets = parse_kalshi_markets(
            response.json(), query=cleaned, limit=limit
        )
        return {
            "ok": True,
            "source": "kalshi",
            "query": cleaned,
            "markets": markets,
            "count": len(markets),
            "error": None,
        }
    except Exception as err:
        status = getattr(getattr(err, "response", None), "status_code", None)
        return {
            "ok": False,
            "source": "kalshi",
            "query": cleaned,
            "markets": [],
            "count": 0,
            "error": f"Kalshi search failed ({type(err).__name__}, HTTP {status or 'n/a'})",
        }


def _discover_active_grounding_models(
    api_key: str, *, timeout: float = 12.0
) -> list[str]:
    """Query /v1beta/models to dynamically discover active approved grounding models."""
    try:
        response = requests.get(
            GEMINI_REST_BASE_URL,
            headers={"x-goog-api-key": api_key},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:  # noqa: BLE001
        return []
    available: set[str] = set()
    for item in payload.get("models") or []:
        if not isinstance(item, dict):
            continue
        if "generateContent" not in (item.get("supportedGenerationMethods") or []):
            continue
        raw_name = str(item.get("name") or "").strip()
        model_id = raw_name[len("models/") :] if raw_name.startswith("models/") else raw_name
        if model_id in APPROVED_GROUNDING_GEMINI_MODELS:
            available.add(model_id)
    return [m for m in GROUNDING_GEMINI_FALLBACK_ORDER if m in available]


def gemini_grounded_search(
    query: str,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GROUNDING_GEMINI_MODEL,
    timeout: float = 25.0,
) -> dict[str, Any]:
    """Run $0 Gemini Free Google Search Grounding via gemini-3.5-flash-lite with /v1beta/models fallback."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {
            "ok": False,
            "source": "gemini_grounded_search",
            "model": model,
            "text": "",
            "sources": [],
            "source_count": 0,
            "queries": [],
            "error": "Empty grounded search query",
        }
    if model not in APPROVED_GROUNDING_GEMINI_MODELS:
        return {
            "ok": False,
            "source": "gemini_grounded_search",
            "model": model,
            "text": "",
            "sources": [],
            "source_count": 0,
            "queries": [],
            "error": f"Unapproved grounding model: {model}",
        }
    resolved_key = (
        api_key.strip()
        if isinstance(api_key, str) and api_key.strip()
        else os.getenv("GEMINI_API_KEY", "").strip()
    )
    if not resolved_key:
        return {
            "ok": False,
            "source": "gemini_grounded_search",
            "model": model,
            "text": "",
            "sources": [],
            "source_count": 0,
            "queries": [],
            "error": "GEMINI_API_KEY is not configured",
        }

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Retrieve factual, dated, primary-source evidence relevant to this "
                            "forecasting question. Summarize verified facts, dates, numbers, and "
                            "cite sources without speculation:\n"
                            + cleaned_query
                        )
                    }
                ],
            }
        ],
        "tools": [{"google_search": {}}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 4096,
        },
    }
    headers = {
        "x-goog-api-key": resolved_key,
        "Content-Type": "application/json",
    }

    candidate_models = [model]
    active_model = model
    body: dict[str, Any] | None = None
    last_error = ""
    idx = 0
    discovered_checked = False
    while idx < len(candidate_models):
        active_model = candidate_models[idx]
        idx += 1
        url = f"{GEMINI_REST_BASE_URL}/{active_model}:generateContent"
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=timeout)
            response.raise_for_status()
            body = response.json()
            break
        except Exception as err:
            status = getattr(getattr(err, "response", None), "status_code", None)
            last_error = (
                f"Gemini grounded search failed ({type(err).__name__}, HTTP {status or 'n/a'})"
            )
            if status == 404 and not discovered_checked:
                discovered_checked = True
                for discovered in _discover_active_grounding_models(
                    resolved_key, timeout=min(12.0, timeout)
                ):
                    if discovered not in candidate_models:
                        candidate_models.append(discovered)
                continue
            break

    if body is None:
        return {
            "ok": False,
            "source": "gemini_grounded_search",
            "model": active_model,
            "text": "",
            "sources": [],
            "source_count": 0,
            "queries": [],
            "error": last_error,
        }
    model = active_model

    candidates = body.get("candidates") or []
    if not candidates:
        return {
            "ok": False,
            "source": "gemini_grounded_search",
            "model": model,
            "text": "",
            "sources": [],
            "source_count": 0,
            "queries": [],
            "error": "Gemini grounded search returned no candidates",
        }

    first = candidates[0] or {}
    parts = ((first.get("content") or {}).get("parts")) or []
    text_chunks = [
        str(part.get("text"))
        for part in parts
        if isinstance(part, dict) and part.get("text")
    ]
    summary_text = "\n".join(text_chunks).strip()

    grounding_meta = first.get("groundingMetadata") or {}
    chunks = grounding_meta.get("groundingChunks") or []
    sources: list[dict[str, str]] = []
    seen_uris: set[str] = set()
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        web = chunk.get("web") or {}
        uri = str(web.get("uri") or "").strip()
        title = str(web.get("title") or "").strip()
        if uri and uri not in seen_uris:
            seen_uris.add(uri)
            sources.append({"uri": uri, "title": title})

    raw_queries = grounding_meta.get("webSearchQueries") or []
    queries = [str(q) for q in raw_queries if q]

    if not summary_text:
        return {
            "ok": False,
            "source": "gemini_grounded_search",
            "model": model,
            "text": "",
            "sources": sources,
            "source_count": len(sources),
            "queries": queries,
            "error": "Gemini grounded search returned empty content",
        }

    return {
        "ok": True,
        "source": "gemini_grounded_search",
        "model": model,
        "text": summary_text,
        "sources": sources,
        "source_count": len(sources),
        "queries": queries,
        "error": None,
    }
