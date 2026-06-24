"""Citation / grounding verifier."""

from __future__ import annotations

from typing import Optional


def verify_grounding(
    outcome: str,
    citations: list[str],
    evidence_ids: set[str],
) -> dict[str, Optional[float]]:
    """Groundedness for a final answer: supported_citations / total_citations.

    An answer that cites nothing scores 0.0 (an uncited assertion is ungrounded).
    Refusals and clarifications are N/A (``None``) — the agent is not asserting facts.
    """
    if outcome != "answer":
        return {"groundedness": None, "supported": 0, "total": 0}
    total = len(citations)
    supported = sum(1 for c in citations if c in evidence_ids)
    return {
        "groundedness": (supported / total) if total else 0.0,
        "supported": supported,
        "total": total,
    }
