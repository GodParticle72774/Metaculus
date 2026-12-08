"""Aggregate independent forecasts and recalibrate their pooled log odds."""

import math
import statistics


def log_odds(value, *, floor):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Probability must be finite and in [0, 1]")
    if not 0 < floor < 0.5:
        raise ValueError("Invalid probability floor")
    p = min(1 - floor, max(floor, value))
    return math.log(p) - math.log1p(-p)


def pooled_probability(samples, *, intercept=0.0, slope=1.0, floor=0.01):
    if not all(map(math.isfinite, (intercept, slope))):
        raise ValueError("Platt coefficients must be finite")
    pooled = statistics.median(log_odds(value, floor=floor) for value in samples)
    score = intercept + slope * pooled
    tail = math.exp(-abs(score))
    probability = 1 / (1 + tail) if score >= 0 else tail / (1 + tail)
    return min(1 - floor, max(floor, probability))


def calibrated_probability(value, *, intercept=0.0, slope=1.0):
    return pooled_probability([value], intercept=intercept, slope=slope)
