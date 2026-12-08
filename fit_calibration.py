"""Fit Platt coefficients to a local JSONL export of pre-resolution forecasts."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from calibration import log_odds


def fit(rows, *, kind):
    features, targets = [], []
    seen = set()
    now = datetime.now(timezone.utc)
    for row in rows:
        if row["status"] != "resolved" or row["type"] != kind:
            raise ValueError("Every record must be resolved and match the selected type")
        forecasted, resolved = (datetime.fromisoformat(row[key]) for key in ("forecasted_at", "resolved_at"))
        if not forecasted.tzinfo or not resolved.tzinfo or not forecasted < resolved <= now:
            raise ValueError("Expected a forecast preceding a completed resolution")
        identifier = row["question_id"]
        if type(identifier) is not int or identifier in seen:
            raise ValueError("Expected one integer question ID per resolved forecast")
        seen.add(identifier)
        prediction, outcome = row["prediction"], row["outcome"]
        if kind == "binary":
            if type(outcome) is not int or outcome not in (0, 1):
                raise ValueError("Binary outcomes must be zero or one")
            features.append(log_odds(prediction, floor=0.01))
            targets.append(outcome)
        else:
            if not isinstance(prediction, dict) or len(prediction) < 2 or outcome not in prediction:
                raise ValueError("Expected option probabilities and a resolved option")
            # Independent per-option medians may sum to something other than one.
            for option, value in prediction.items():
                features.append(log_odds(value, floor=0.001))
                targets.append(int(option == outcome))
    if len(seen) < 2 or len(set(targets)) != 2:
        raise ValueError("Need multiple resolved questions and both outcome classes")
    design = np.column_stack((np.ones(len(features)), features))
    prior = np.array([0., 1.])
    beta = prior.copy()

    def loss(b):
        scores = design @ b
        return np.logaddexp(0, (1 - 2 * np.asarray(targets)) * scores).sum() + sum((b - prior)**2) / 2

    for _ in range(100):
        scores = design @ beta
        p = np.exp(-np.logaddexp(0, -scores))
        gradient = design.T @ (p - targets) + beta - prior
        hessian = design.T @ ((p * (1 - p))[:, None] * design) + np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        if np.max(np.abs(step)) < 1e-8:
            return dict(intercept=float(beta[0]), slope=float(beta[1]))
        while loss(beta - step) > loss(beta):
            step *= 0.5
            if np.max(np.abs(step)) < math.ulp(1.0):
                raise ValueError("Calibration line search stalled")
        beta -= step
    raise ValueError("Calibration did not converge")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--kind", choices=["binary", "multiple_choice"], required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as stream:
        print(json.dumps(fit((json.loads(line) for line in stream), kind=args.kind), allow_nan=False))
