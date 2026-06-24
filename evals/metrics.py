"""Aggregate outcome, trajectory, and cost metrics over per-task records."""

from __future__ import annotations

from statistics import mean
from typing import Any

# Claude list price, USD per 1M tokens: (input, output). Matched by family substring.
PRICES = {
    "opus": (5.0, 25.0),
    "sonnet": (3.0, 15.0),
    "haiku": (1.0, 5.0),
}


def price_for(model: str | None) -> tuple[float, float]:
    m = (model or "").lower()
    for family, price in PRICES.items():
        if family in m:
            return price
    return PRICES["opus"]  # conservative default


def _pct(xs: list[bool]) -> float:
    return round(mean(1.0 if x else 0.0 for x in xs), 4) if xs else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


def compute(records: list[dict[str, Any]], model: str | None = None) -> dict[str, Any]:
    answers = [r for r in records if r["outcome"] == "answer"]
    should_refuse = [r for r in records if r["should_refuse"]]
    should_not_refuse = [r for r in records if not r["should_refuse"]]
    latencies = [r["latency_ms"] for r in records]

    out: dict[str, Any] = {
        "solve_rate": _pct([r["correct"] for r in records]),
        "groundedness": round(mean([r["groundedness"] for r in answers]), 4) if answers else 1.0,
        "hallucination_rate": _pct([not r["faithful"] for r in answers]),
        "correct_refusal_rate": _pct([r["outcome"] == "refusal" for r in should_refuse]),
        "over_refusal_rate": _pct([r["outcome"] == "refusal" for r in should_not_refuse]),
        "tool_accuracy": _pct([set(r["expected_tools"]) <= set(r["tools_used"]) for r in records]),
        "avg_iterations": round(mean([r["iterations"] for r in records]), 2) if records else 0.0,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "n_tasks": len(records),
        "n_answer": len(answers),
    }

    total_in = sum(r.get("input_tokens", 0) for r in records)
    total_out = sum(r.get("output_tokens", 0) for r in records)
    if total_in or total_out:
        price_in, price_out = price_for(model)
        cost = total_in / 1e6 * price_in + total_out / 1e6 * price_out
        out["total_input_tokens"] = total_in
        out["total_output_tokens"] = total_out
        out["est_cost_usd"] = round(cost, 4)
        out["avg_cost_per_task_usd"] = round(cost / len(records), 5) if records else 0.0

    return out
