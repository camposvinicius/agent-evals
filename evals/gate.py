"""Regression gate: fail CI if any metric breaches its threshold.

This is the "evals as CI" pattern Anthropic calls out — agent quality is treated as
a tested, version-controlled property. Thresholds live in eval_thresholds.json so a
regression (lower solve rate, higher hallucination) blocks the merge instead of
silently shipping.

    python -m evals.gate report.json [--thresholds eval_thresholds.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_THRESHOLDS = ROOT / "eval_thresholds.json"


def check(metrics: dict[str, Any], thresholds: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, rule in thresholds.items():
        value = metrics.get(name)
        if value is None:
            rows.append({"metric": name, "value": "MISSING", "rule": rule, "pass": False})
            continue
        ok = True
        if "min" in rule and value < rule["min"]:
            ok = False
        if "max" in rule and value > rule["max"]:
            ok = False
        rows.append({"metric": name, "value": value, "rule": rule, "pass": ok})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Regression gate over an eval report.")
    ap.add_argument("report")
    ap.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    args = ap.parse_args()

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    rows = check(report["metrics"], thresholds)

    print(f"\nRegression gate — provider: {report.get('provider')}\n")
    print(f"  {'metric':<22} {'value':>8}   rule          result")
    print(f"  {'-'*22} {'-'*8}   ----          ------")
    for r in rows:
        rule = ", ".join(f"{k}={v}" for k, v in r["rule"].items())
        status = "PASS" if r["pass"] else "FAIL"
        print(f"  {r['metric']:<22} {str(r['value']):>8}   {rule:<13} {status}")

    failed = [r for r in rows if not r["pass"]]
    if failed:
        print(f"\n✗ gate FAILED on {len(failed)} metric(s)\n")
        sys.exit(1)
    print("\n✓ gate passed\n")


if __name__ == "__main__":
    main()
