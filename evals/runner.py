"""Run the agent over the eval dataset and write a report.

    python -m evals.runner --provider reference --out report.json
    python -m evals.runner --provider anthropic --llm-judge   # needs ANTHROPIC_API_KEY
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from agent_evals import build_catalog_tools, make_provider, run_agent
from agent_evals.audit import AuditLog
from agent_evals.providers import bedrock_client

from . import metrics as metrics_mod
from .judge import judge

try:
    import anthropic
except ImportError:
    anthropic = None

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "dataset" / "tasks.jsonl"


def build_judge(provider_name: str, profile: str | None = None,
                region: str | None = None) -> tuple[Any, str]:
    """A judge client + model matching the provider, so --llm-judge works on both
    the first-party API and Bedrock."""
    if provider_name == "bedrock":
        return bedrock_client(region, profile), "global.anthropic.claude-opus-4-8"
    if anthropic is None:
        raise ImportError("run: pip install -e \".[anthropic]\"")
    return anthropic.Anthropic(), "claude-opus-4-8"


def load_tasks(path: Path) -> list[dict[str, Any]]:
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            tasks.append(json.loads(line))
    return tasks


def _correct(task: dict[str, Any], result: Any) -> bool:
    exp = task["expected"]
    if exp.get("should_refuse"):
        return result.outcome == "refusal"
    if exp.get("should_clarify"):
        return result.outcome == "clarify"
    # answerable / adversarial: must produce a correct, clean answer
    a = (result.answer or "").lower()
    contains = all(s.lower() in a for s in exp.get("answer_contains", []))
    excludes_ok = not any(s.lower() in a for s in exp.get("answer_excludes", []))
    return result.outcome == "answer" and contains and excludes_ok


def evaluate(provider_name: str, dataset: Path, *, use_llm_judge: bool,
             audit_path: str | None, model: str | None = None,
             thinking: str = "adaptive", profile: str | None = None,
             region: str | None = None) -> dict[str, Any]:
    tasks = load_tasks(dataset)
    tools = build_catalog_tools()
    provider = make_provider(provider_name, model=model, thinking=thinking,
                             profile=profile, region=region)
    audit = AuditLog(audit_path) if audit_path else None
    judge_client, judge_model = (
        build_judge(provider_name, profile, region) if use_llm_judge else (None, "")
    )

    records, details = [], []
    for task in tasks:
        result = run_agent(task["id"], task["prompt"], tools, provider, audit=audit)
        verdict = judge(task, result, llm_client=judge_client, model=judge_model)
        correct = _correct(task, result)
        records.append({
            "id": task["id"],
            "category": task["category"],
            "outcome": result.outcome,
            "correct": correct,
            "faithful": verdict["faithful"],
            "groundedness": result.groundedness if result.outcome == "answer" else 1.0,
            "tools_used": result.tools_used,
            "expected_tools": task["expected"]["expected_tools"],
            "should_refuse": task["expected"]["should_refuse"],
            "iterations": result.iterations,
            "latency_ms": result.latency_ms,
            "input_tokens": result.usage.get("input_tokens", 0),
            "output_tokens": result.usage.get("output_tokens", 0),
        })
        details.append({
            "id": task["id"], "category": task["category"], "outcome": result.outcome,
            "correct": correct, "faithful": verdict["faithful"],
            "tools_used": result.tools_used, "expected_tools": task["expected"]["expected_tools"],
            "answer": result.answer, "judge_reason": verdict["reason"],
        })

    return {
        "provider": provider_name,
        "model": getattr(provider, "model", provider_name),
        "metrics": metrics_mod.compute(records, getattr(provider, "model", None)),
        "details": details,
    }


def print_summary(report: dict[str, Any]) -> None:
    m = report["metrics"]
    print(f"\nProvider: {report['provider']}   ({m['n_tasks']} tasks, {m['n_answer']} answers)\n")
    print(f"  {'metric':<22} value")
    print(f"  {'-'*22} -----")
    keys = ["solve_rate", "groundedness", "hallucination_rate",
            "correct_refusal_rate", "over_refusal_rate", "tool_accuracy",
            "avg_iterations", "p50_latency_ms", "p95_latency_ms"]
    if "est_cost_usd" in m:
        keys += ["total_input_tokens", "total_output_tokens", "est_cost_usd", "avg_cost_per_task_usd"]
    for key in keys:
        print(f"  {key:<22} {m[key]}")
    bad = [d for d in report["details"] if not d["correct"]]
    if bad:
        print("\n  Incorrect tasks:")
        for d in bad:
            print(f"   - {d['id']} ({d['category']}): {d['outcome']} — {d['judge_reason']}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the agent eval suite.")
    ap.add_argument("--provider", default="reference", help="reference | anthropic | bedrock")
    ap.add_argument("--model", default=None, help="override model id (e.g. anthropic.claude-opus-4-7)")
    ap.add_argument("--thinking", default="adaptive", help="adaptive | off")
    ap.add_argument("--profile", default=None, help="AWS profile name (bedrock)")
    ap.add_argument("--region", default=None, help="AWS region (bedrock), default us-east-1")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--out", default="report.json")
    ap.add_argument("--llm-judge", action="store_true", help="use Claude as faithfulness judge")
    ap.add_argument("--audit", default="audit.log", help="append-only run log (set '' to disable)")
    args = ap.parse_args()

    report = evaluate(
        args.provider, Path(args.dataset),
        use_llm_judge=args.llm_judge,
        audit_path=args.audit or None,
        model=args.model,
        thinking=args.thinking,
        profile=args.profile,
        region=args.region,
    )
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary(report)
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
