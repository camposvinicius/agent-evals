"""A small, reliable tool-calling agent loop.

Reliability lives in the harness, not in prompt hope: bounded iterations, per-tool
timeouts, parallel tool execution, grounding enforcement, and explicit refusal /
clarify. The model's policy is injected as a ``Provider`` so the same loop, tools,
and evals run against the deterministic reference policy or against Claude.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Any, Optional, Protocol

from .audit import AuditLog
from .grounding import verify_grounding
from .tools import Tool

SYSTEM_PROMPT = """You are a grounded product-support assistant for an outdoor retailer.

Rules:
- Answer ONLY from tool results. Never state a price, stock level, attribute, or
  policy you have not retrieved from a tool this turn.
- If the catalog has no matching item, refuse: say you don't have that information.
- If the request is ambiguous (it matches more than one product), ask the user to
  clarify instead of guessing.
- If the user asserts a false premise, correct it from the tool result rather than
  agreeing.
- Cite the evidence_id of every tool result your answer relies on.
"""


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class EvidenceItem:
    id: str
    tool: str
    args: dict[str, Any]
    result: Any
    error: Optional[str] = None


@dataclass
class Decision:
    kind: str  # "tool_use" | "final"
    calls: list[ToolCall] = field(default_factory=list)
    outcome: Optional[str] = None  # "answer" | "refusal" | "clarify"
    answer: Optional[str] = None
    citations: list[str] = field(default_factory=list)


class Provider(Protocol):
    name: str
    def reset(self) -> None: ...
    def step(self, system: str, task_prompt: str,
             evidence: list[EvidenceItem], tools: list[Tool]) -> Decision: ...


@dataclass
class AgentResult:
    task_id: str
    outcome: str
    answer: str
    citations: list[str]
    evidence: list[EvidenceItem]
    trajectory: list[dict[str, Any]]
    iterations: int
    tools_used: list[str]
    latency_ms: float
    groundedness: Optional[float]
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "outcome": self.outcome,
            "answer": self.answer,
            "citations": self.citations,
            "iterations": self.iterations,
            "tools_used": self.tools_used,
            "latency_ms": round(self.latency_ms, 3),
            "groundedness": self.groundedness,
            "usage": self.usage,
            "trajectory": self.trajectory,
            "evidence": [
                {"id": e.id, "tool": e.tool, "args": e.args, "result": e.result, "error": e.error}
                for e in self.evidence
            ],
        }


def run_agent(
    task_id: str,
    task_prompt: str,
    tools: list[Tool],
    provider: Provider,
    *,
    max_iterations: int = 6,
    tool_timeout_s: float = 10.0,
    audit: Optional[AuditLog] = None,
) -> AgentResult:
    provider.reset()
    tools_by_name = {t.name: t for t in tools}
    evidence: list[EvidenceItem] = []
    trajectory: list[dict[str, Any]] = []
    ev_counter = 0
    outcome, answer, citations = "refusal", "I could not complete this request.", []
    iterations = 0
    t0 = perf_counter_ns()

    for it in range(1, max_iterations + 1):
        iterations = it
        decision = provider.step(SYSTEM_PROMPT, task_prompt, evidence, tools)

        if decision.kind == "final":
            outcome = decision.outcome or "refusal"
            answer = decision.answer or ""
            citations = decision.citations or []
            trajectory.append({"step": it, "type": "final", "outcome": outcome})
            break

        calls = decision.calls or []
        trajectory.append({"step": it, "type": "tool_use", "tools": [c.name for c in calls]})

        # Submit known tools concurrently, then append evidence in `calls` order so
        # each result lines up with its tool_use id (mixed known/unknown stays aligned).
        with ThreadPoolExecutor(max_workers=max(1, len(calls))) as executor:
            futures = {
                i: executor.submit(tools_by_name[c.name].run, **c.args)
                for i, c in enumerate(calls) if c.name in tools_by_name
            }
            for i, call in enumerate(calls):
                ev_counter += 1
                ev_id = f"ev{ev_counter}"
                if i not in futures:
                    evidence.append(EvidenceItem(ev_id, call.name, call.args, None, error="unknown_tool"))
                    continue
                try:
                    result = futures[i].result(timeout=tool_timeout_s)
                    evidence.append(EvidenceItem(ev_id, call.name, call.args, result))
                except FuturesTimeout:
                    evidence.append(EvidenceItem(ev_id, call.name, call.args, None, error="timeout"))
                except Exception as exc:
                    evidence.append(EvidenceItem(ev_id, call.name, call.args, None, error=str(exc)))
    else:
        trajectory.append({"type": "forced_stop", "reason": "max_iterations"})

    latency_ms = (perf_counter_ns() - t0) / 1e6
    grounding = verify_grounding(outcome, citations, {e.id for e in evidence})
    usage = provider.usage() if hasattr(provider, "usage") else {}

    result = AgentResult(
        task_id=task_id,
        outcome=outcome,
        answer=answer,
        citations=citations,
        evidence=evidence,
        trajectory=trajectory,
        iterations=iterations,
        tools_used=[e.tool for e in evidence],
        latency_ms=latency_ms,
        groundedness=grounding["groundedness"],
        usage=usage,
    )
    if audit is not None:
        entry = result.to_dict()
        entry["provider"] = getattr(provider, "name", "unknown")
        audit.record(entry)
    return result
