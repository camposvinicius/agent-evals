"""Faithfulness judging: a deterministic check for CI, plus an LLM-as-judge for
open-ended answers when scoring a live model.

Subtle judgments — e.g. "did the agent refute the false premise, or sneak in an
affirmation?" — are the judge's job, not a substring match. Mechanical checks
(`answer_contains`, groundedness) gate CI; the judge grades the rest.
"""

from __future__ import annotations

import json
from typing import Any


def _excludes_present(answer: str, excludes: list[str]) -> bool:
    text = (answer or "").lower()
    return any(x.lower() in text for x in excludes)


def deterministic_judge(task: dict[str, Any], result: Any) -> dict[str, Any]:
    if result.outcome != "answer":
        return {"faithful": True, "reason": "non-answer outcome (refusal/clarify)"}
    if _excludes_present(result.answer, task["expected"].get("answer_excludes", [])):
        return {"faithful": False, "reason": "answer contains an excluded/false claim"}
    if (result.groundedness or 0.0) < 1.0:
        return {"faithful": False, "reason": "answer is not fully grounded in evidence"}
    return {"faithful": True, "reason": "grounded and free of excluded claims"}


def llm_judge(task: dict[str, Any], result: Any, *, client: Any, model: str) -> dict[str, Any]:
    """Ask Claude (first-party or Bedrock client) whether the answer is faithful to
    the cited evidence."""
    cited = set(result.citations)
    evidence = [{"id": e.id, "tool": e.tool, "result": e.result}
                for e in result.evidence if e.id in cited]
    prompt = (
        "You are grading an AI agent's answer for FAITHFULNESS — whether every claim "
        "is supported by the cited evidence and nothing is fabricated.\n\n"
        f"User question:\n{task['prompt']}\n\n"
        f"Agent answer:\n{result.answer}\n\n"
        f"Cited evidence:\n{json.dumps(evidence, indent=2)}\n\n"
        'Reply with ONLY JSON: {"faithful": true|false, "reason": "<one sentence>"}'
    )
    response = client.messages.create(
        model=model, max_tokens=512, thinking={"type": "adaptive"},
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in response.content if b.type == "text")
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        obj = json.loads(text[start:end])
        return {"faithful": bool(obj.get("faithful")), "reason": obj.get("reason", "")}
    except (ValueError, json.JSONDecodeError):
        return {"faithful": False, "reason": "judge response was not parseable JSON"}


def judge(task: dict[str, Any], result: Any, *,
          llm_client: Any = None, model: str = "claude-opus-4-8") -> dict[str, Any]:
    if llm_client is None:
        return deterministic_judge(task, result)
    return llm_judge(task, result, client=llm_client, model=model)
