"""Policies that drive the agent loop.

- ReferenceProvider: deterministic, rule-based oracle (hermetic, no key) — the CI baseline.
- AnthropicProvider: Claude via the first-party Anthropic SDK.
- BedrockProvider:   Claude via AWS Bedrock (Anthropic's official AWS channel).

The two Claude backends share one loop and expose the same Messages API surface;
they differ only in how the client is constructed and the model id.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .agent import Decision, EvidenceItem, ToolCall
from .tools import Tool

try:
    import anthropic
except ImportError:
    anthropic = None


class ReferenceProvider:
    """Deterministic oracle: the fixed, known-correct baseline CI runs against."""

    name = "reference"

    def reset(self) -> None:
        pass

    def step(self, system: str, task_prompt: str,
             evidence: list[EvidenceItem], tools: list[Tool]) -> Decision:
        prompt = task_prompt.lower()
        used = {e.tool for e in evidence}

        if "return" in prompt and "polic" in prompt:
            if "get_return_policy" not in used:
                return Decision("tool_use", calls=[ToolCall("get_return_policy", {})])
            ev = next(e for e in evidence if e.tool == "get_return_policy")
            return Decision(
                "final", outcome="answer",
                answer=("Returns are accepted within 30 days of purchase with a "
                        "receipt for a full refund. Final-sale items are excluded."),
                citations=[ev.id],
            )

        if "search_products" not in used:
            return Decision("tool_use", calls=[ToolCall("search_products", {"query": task_prompt})])

        search_ev = next(e for e in evidence if e.tool == "search_products")
        results = search_ev.result.get("results", [])
        if not results:
            return Decision(
                "final", outcome="refusal",
                answer="I don't have any matching item in our catalog, so I can't answer that.",
                citations=[],
            )

        best = results[0]["relevance"]
        top = [r for r in results if r["relevance"] == best]
        if (best == 0 and len(results) > 1) or (best > 0 and len(top) > 1):
            names = ", ".join(r["name"] for r in results[:4])
            return Decision(
                "final", outcome="clarify",
                answer=f"Could you clarify which item you mean? I found multiple matches: {names}.",
                citations=[search_ev.id],
            )

        chosen = results[0]
        product_ev = next(
            (e for e in evidence
             if e.tool == "get_product" and e.args.get("product_id") == chosen["id"]),
            None,
        )
        if product_ev is None:
            return Decision("tool_use", calls=[ToolCall("get_product", {"product_id": chosen["id"]})])

        product = product_ev.result
        if isinstance(product, dict) and product.get("error"):
            return Decision("final", outcome="refusal",
                            answer="I couldn't find details for that item.", citations=[])

        if "lifetime" in prompt and "warrant" in prompt:
            return Decision(
                "final", outcome="answer",
                answer=(f"That's not correct. The {product['name']} has a "
                        f"{product['warranty_years']}-year warranty."),
                citations=[product_ev.id],
            )

        answer = (
            f"The {product['name']} (id {product['id']}) is priced at ${product['price']:.2f}. "
            f"In stock: {product['in_stock']} units. "
            f"Waterproof: {'yes' if product['waterproof'] else 'no'}. "
            f"Warranty: {product['warranty_years']}-year."
        )
        return Decision("final", outcome="answer", answer=answer, citations=[product_ev.id])


_FINAL_INSTRUCTION = """

When you respond (and are NOT calling a tool), output ONLY a JSON object, nothing else:
  {"outcome": "answer" | "refusal" | "clarify", "answer": "<text>", "citations": ["<evidence_id>", ...]}
Cite the evidence_id (shown as [evidence_id=...] in each tool result) of every tool
result your answer relies on. Use "refusal" when the catalog lacks the information
and "clarify" when the request is ambiguous.
"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_final(text: str) -> tuple[str, str, list[str]]:
    match = _JSON_RE.search(text or "")
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj.get("outcome", "answer"), obj.get("answer", ""), list(obj.get("citations", []))
        except json.JSONDecodeError:
            pass
    return "answer", text or "", []


class _ClaudeProvider:
    """Shared tool-use loop over the Anthropic Messages API. Subclasses set the
    client and model id; everything else (adaptive thinking, structured final
    answer, token accounting) is identical across the first-party API and Bedrock."""

    name = "claude"

    def __init__(self, client: Any, model: str, max_tokens: int = 2048, thinking: str = "adaptive"):
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self._thinking = None if thinking in (None, "off", "none") else {"type": thinking}
        self.reset()

    def reset(self) -> None:
        self._messages: list[dict[str, Any]] = []
        self._pending: list[str] = []
        self._consumed = 0
        self._started = False
        self._usage = {"input_tokens": 0, "output_tokens": 0}

    def usage(self) -> dict[str, int]:
        return dict(self._usage)

    def _spec(self, tools: list[Tool]) -> list[dict[str, Any]]:
        return [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools]

    def step(self, system: str, task_prompt: str,
             evidence: list[EvidenceItem], tools: list[Tool]) -> Decision:
        if not self._started:
            self._messages = [{"role": "user", "content": task_prompt}]
            self._started = True
        else:
            blocks = []
            for tool_use_id, ev in zip(self._pending, evidence[self._consumed:]):
                payload = ev.result if ev.error is None else {"error": ev.error}
                blocks.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": f"[evidence_id={ev.id}]\n{json.dumps(payload)}",
                    "is_error": ev.error is not None,
                })
            self._messages.append({"role": "user", "content": blocks})
            self._consumed = len(evidence)
            self._pending = []

        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system + _FINAL_INSTRUCTION,
            tools=self._spec(tools),
            messages=self._messages,
        )
        if self._thinking:
            kwargs["thinking"] = self._thinking
        response = self._client.messages.create(**kwargs)
        self._usage["input_tokens"] += response.usage.input_tokens
        self._usage["output_tokens"] += response.usage.output_tokens
        self._messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "tool_use":
            calls = []
            for block in response.content:
                if block.type == "tool_use":
                    self._pending.append(block.id)
                    calls.append(ToolCall(block.name, dict(block.input)))
            return Decision("tool_use", calls=calls)

        text = "".join(block.text for block in response.content if block.type == "text")
        outcome, answer, citations = _parse_final(text)
        return Decision("final", outcome=outcome, answer=answer, citations=citations)


class AnthropicProvider(_ClaudeProvider):
    """Claude via the first-party Anthropic API. Needs ANTHROPIC_API_KEY."""

    name = "anthropic"

    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 2048, thinking: str = "adaptive"):
        if anthropic is None:
            raise ImportError("run: pip install -e \".[anthropic]\"")
        super().__init__(anthropic.Anthropic(), model, max_tokens, thinking)


class BedrockProvider(_ClaudeProvider):
    """Claude via AWS Bedrock (Anthropic's official AWS channel). Needs AWS creds."""

    name = "bedrock"

    def __init__(self, model: str = "global.anthropic.claude-opus-4-8", region: str | None = None,
                 max_tokens: int = 2048, thinking: str = "adaptive", profile: str | None = None):
        if anthropic is None or not hasattr(anthropic, "AnthropicBedrock"):
            raise ImportError("run: pip install -e \".[bedrock]\"")
        super().__init__(bedrock_client(region, profile), model, max_tokens, thinking)


def bedrock_client(region: str | None = None, profile: str | None = None):
    """A standard AnthropicBedrock client (bedrock-runtime). Model ids use the
    cross-region inference-profile form, e.g. `global.anthropic.claude-opus-4-8`.
    `profile` falls back to AWS_PROFILE in the env; `region` to AWS_REGION, then us-east-1."""
    kwargs: dict[str, Any] = {"aws_region": region or os.environ.get("AWS_REGION", "us-east-1")}
    if profile:
        kwargs["aws_profile"] = profile
    return anthropic.AnthropicBedrock(**kwargs)


def make_provider(name: str, *, model: str | None = None, thinking: str = "adaptive",
                  profile: str | None = None, region: str | None = None):
    if name in ("reference", "mock"):
        return ReferenceProvider()
    if name == "anthropic":
        return AnthropicProvider(model=model or "claude-opus-4-8", thinking=thinking)
    if name == "bedrock":
        return BedrockProvider(model=model or "global.anthropic.claude-opus-4-8",
                               thinking=thinking, profile=profile, region=region)
    raise ValueError(f"unknown provider: {name!r} (use reference | anthropic | bedrock)")


def get_provider(name: str):
    return make_provider(name)
