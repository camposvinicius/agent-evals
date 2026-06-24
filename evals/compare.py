"""Run the eval suite against several models in parallel and gate each.

    python -m evals.compare                  # opus-4.8, opus-4.7, sonnet-4.6, haiku-4.5 + reference
    python -m evals.compare --models opus-4.7,haiku-4.5 --llm-judge

Models run concurrently (the work is I/O-bound on the model API). A model that
errors — e.g. Bedrock model access not enabled — is reported as UNAVAILABLE instead
of crashing the run. Exits non-zero if any model fails its gate or is unavailable.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import gate as gate_mod
from .runner import DEFAULT_DATASET, evaluate

ROOT = Path(__file__).resolve().parent.parent
LIVE_THRESHOLDS = ROOT / "eval_thresholds.live.json"

REGISTRY: dict[str, dict[str, Any]] = {
    "reference": {"provider": "reference", "model": None, "thinking": "adaptive"},
    "opus-4.8": {"provider": "bedrock", "model": "global.anthropic.claude-opus-4-8", "thinking": "adaptive"},
    "opus-4.7": {"provider": "bedrock", "model": "global.anthropic.claude-opus-4-7", "thinking": "adaptive"},
    "sonnet-4.6": {"provider": "bedrock", "model": "global.anthropic.claude-sonnet-4-6", "thinking": "adaptive"},
    "haiku-4.5": {"provider": "bedrock", "model": "global.anthropic.claude-haiku-4-5-20251001-v1:0", "thinking": "off"},
}
DEFAULT_LABELS = ["reference", "opus-4.8", "opus-4.7", "sonnet-4.6", "haiku-4.5"]

ROWS = [
    "solve_rate", "groundedness", "hallucination_rate", "correct_refusal_rate",
    "over_refusal_rate", "tool_accuracy", "avg_iterations",
    "p50_latency_ms", "p95_latency_ms", "est_cost_usd", "avg_cost_per_task_usd",
]


def _run_one(label: str, dataset: Path, use_llm_judge: bool,
             profile: str | None, region: str | None) -> dict[str, Any]:
    spec = REGISTRY[label]
    try:
        report = evaluate(
            spec["provider"], dataset,
            use_llm_judge=use_llm_judge, audit_path=None,
            model=spec["model"], thinking=spec["thinking"],
            profile=profile, region=region,
        )
        return {"label": label, "status": "ok", "report": report}
    except Exception as exc:
        return {"label": label, "status": "unavailable", "error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}" if value < 100 else f"{value:.0f}"
    return str(value)


def print_table(results: list[dict[str, Any]], thresholds: dict[str, Any]) -> list[str]:
    labels = [r["label"] for r in results]
    width = max(22, *(len(l) + 2 for l in labels))
    header = "metric".ljust(22) + "".join(l.ljust(width) for l in labels)
    print("\n" + header)
    print("-" * len(header))

    for row in ROWS:
        cells = []
        for r in results:
            if r["status"] != "ok":
                cells.append("n/a")
            else:
                cells.append(_fmt(r["report"]["metrics"].get(row)))
        if any(c != "-" for c in cells):
            print(row.ljust(22) + "".join(c.ljust(width) for c in cells))

    print("-" * len(header))
    failed = []
    gate_cells = []
    for r in results:
        if r["status"] != "ok":
            gate_cells.append("UNAVAILABLE")
            failed.append(r["label"])
            continue
        rows = gate_mod.check(r["report"]["metrics"], thresholds)
        passed = all(x["pass"] for x in rows)
        gate_cells.append("PASS" if passed else "FAIL")
        if not passed:
            failed.append(r["label"])
    print("GATE".ljust(22) + "".join(c.ljust(width) for c in gate_cells))

    for r in results:
        if r["status"] != "ok":
            print(f"\n  ! {r['label']}: {r['error']}")
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare and gate multiple models in parallel.")
    ap.add_argument("--models", default=",".join(DEFAULT_LABELS),
                    help=f"comma-separated labels or 'all' ({', '.join(REGISTRY)})")
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--thresholds", default=str(LIVE_THRESHOLDS))
    ap.add_argument("--llm-judge", action="store_true")
    ap.add_argument("--profile", default=None, help="AWS profile name (bedrock)")
    ap.add_argument("--region", default=None, help="AWS region (bedrock), default us-east-1")
    ap.add_argument("--no-fail", action="store_true",
                    help="print results but exit 0 even if a model misses its gate (comparison mode)")
    ap.add_argument("--out", default="report.compare.json")
    ap.add_argument("--max-workers", type=int, default=6)
    args = ap.parse_args()

    labels = list(REGISTRY) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [l for l in labels if l not in REGISTRY]
    if unknown:
        sys.exit(f"unknown model label(s): {unknown}. Known: {list(REGISTRY)}")

    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    dataset = Path(args.dataset)

    print(f"Running {len(labels)} model(s) in parallel: {', '.join(labels)}")
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        by_label = {
            r["label"]: r
            for r in ex.map(
                lambda l: _run_one(l, dataset, args.llm_judge, args.profile, args.region), labels
            )
        }
    results = [by_label[l] for l in labels]

    failed = print_table(results, thresholds)

    Path(args.out).write_text(json.dumps(
        {"models": labels, "thresholds": thresholds, "results": results}, indent=2,
    ), encoding="utf-8")
    print(f"\nWritten to {args.out}")

    if failed:
        print(f"\n✗ gate failed / unavailable: {', '.join(failed)}\n")
        if not args.no_fail:
            sys.exit(1)
    else:
        print("\n✓ all models passed\n")


if __name__ == "__main__":
    main()
