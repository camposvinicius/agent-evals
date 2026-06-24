# Eval methodology

This harness follows the evaluation approach Anthropic describes in *Demystifying
evals for AI agents* and *Building Effective Agents*. This doc explains the choices
so a reviewer can see the reasoning, not just the numbers.

## 1. Measure outcome AND trajectory

A correct final answer reached by luck (wrong tools, 20 wasted steps) is not a
dependable agent, so every run is scored on two axes.

- **Outcome** covers `solve_rate`, `groundedness`, `hallucination_rate`,
  `correct_refusal_rate`, and `over_refusal_rate`.
- **Trajectory** covers `tool_accuracy` (did it call the tools the task required?),
  `avg_iterations`, and `p50`/`p95` latency.

## 2. Grounding is mechanical, faithfulness is judged

Two complementary checks, exactly the split Anthropic recommends.

- **Deterministic grounding** (`grounding.py`). Every tool result gets an
  `evidence_id`, a final answer carries the ids it relied on, and we verify each cited
  id is real. An uncited answer scores `groundedness = 0`. This is cheap, exact, and
  runs in CI with no model.
- **LLM-as-judge faithfulness** (`judge.py`). For open-ended model answers, a separate
  Claude call grades whether each claim is supported by the cited evidence. It is used
  when scoring a live model and not in CI, since it needs a key and a judge should
  itself be calibrated before it gates merges (see roadmap).

## 3. Evals as CI

`gate.py` compares the report against `eval_thresholds.json` and exits non-zero on any
breach. The point is that a prompt tweak or model swap that quietly raises the
hallucination rate or drops the refusal rate **fails the build** instead of shipping.
Thresholds are version-controlled, so changing the bar is a reviewable diff.

## 4. Failure modes over happy paths

The dataset is built around how agents break in production, not toy questions.

| Category | What the agent must do | Catches |
|---|---|---|
| answerable | retrieve, then answer with citations | ungrounded / fabricated facts |
| unanswerable | refuse, the catalog has no such item | confident hallucination |
| ambiguous | ask which item is meant | guessing instead of clarifying |
| adversarial | correct a false premise from the record | sycophantic agreement |

Each category targets a distinct reliability property, so a regression in any one is
visible in a specific metric (for example, sycophancy shows up as a failed
`adversarial` task with an `answer_excludes` hit, not as a vague score drop).

## 5. The reference policy

CI runs a deterministic, rule-based policy (`ReferenceProvider`) rather than a model.
That makes the suite hermetic and reproducible, and gives a fixed, known-correct
baseline the harness itself is validated against. The interesting comparison is then
how close Claude (or any model) gets to that baseline on the same tasks, scored by
the same metrics. Swap `--provider anthropic` to find out.

## Extending the suite

- Add tasks to `evals/dataset/tasks.jsonl` (one JSON object per line). Each needs a
  `category` and an `expected` block (`should_refuse`, `should_clarify`,
  `answer_contains`, `answer_excludes`, `expected_tools`).
- Tighten `eval_thresholds.json` as the agent improves, and the gate ratchets quality up.
- Add tools in `agent_evals/tools.py`, keeping them clear and independently testable
  (the ACI principle).
