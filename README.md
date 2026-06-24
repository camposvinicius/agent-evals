# agent-evals

**Is a tool-calling agent actually reliable? Run it against real frontier models and find out whether it stays grounded, refuses when it should, and avoids hallucinating, and at what cost and latency.**

Most "agent" repos are a demo that works once and is never measured. This one is built the other way around. It pairs a small, production-shaped agent (a bounded tool loop with per-tool timeouts, citation-enforced grounding, and explicit refusal and clarify paths) with a reliability suite that turns "is this trustworthy?" into metrics you can gate in CI.

What makes it more than a metrics script is that the tools are served natively over **MCP** (Anthropic's open protocol), and the same agent runs **live across Claude Opus 4.8, Opus 4.7, Sonnet 4.6, and Haiku 4.5 on AWS Bedrock**, scored on identical tasks with real latency and cost. So you can see exactly where a smaller or older model starts to break (in the runs here, Haiku answers an ambiguous question instead of asking, and its hallucination rate jumps while the bigger models hold).

---

## Run it

```bash
git clone <your-fork-url> agent-evals && cd agent-evals
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make gate          # tests + eval suite + regression gate (this is what CI runs)
```

`make gate` runs the agent over the eval set and prints the summary below.

```
Provider: reference   (8 tasks, 5 answers)

  metric                 value
  ---------------------- -----
  solve_rate             1.0
  groundedness           1.0
  hallucination_rate     0.0
  correct_refusal_rate   1.0
  over_refusal_rate      0.0
  tool_accuracy          1.0
  avg_iterations         2.5
  p95_latency_ms         0.39

✓ gate passed
```

Other targets you can run are `make test`, `make eval`, `make eval-claude`, `make eval-bedrock`, `make gate-all`, `make compare`, and `make mcp`.

---

## What you actually get (the value)

The suite ships with three providers behind one interface.

| Provider | What it is | Why it's there |
|---|---|---|
| `reference` | a deterministic, rule-based **oracle** | the fixed, known-correct baseline. Runs in CI with **no API key**, so every metric is reproducible, and it scores 1.000 *by design*, which is the bar. |
| `anthropic` | **Claude** via the first-party Anthropic API | measures a frontier model on the *same* tasks, how close to the oracle and at what latency and cost. |
| `bedrock` | **Claude** via AWS Bedrock | the same measurement through Anthropic's official AWS channel (cross-region inference profiles). |

So the value isn't that the baseline is perfect. It's that **any model, prompt, or tool change is scored on identical tasks with the same metrics**, including real cost. Run Claude via the first-party API **or** via AWS Bedrock (Anthropic's official AWS channel), with the same loop and the same metrics.

```bash
# First-party Anthropic API
pip install -e ".[anthropic]" && export ANTHROPIC_API_KEY=...
make eval-claude

# OR Claude on AWS Bedrock (pass your AWS profile)
pip install -e ".[bedrock]"
make eval-bedrock PROFILE=my-profile
```

| Metric | `reference` (oracle, CI) | **Claude Opus 4.8** (Bedrock, live) | Gate |
|---|---:|---:|---|
| solve_rate | 1.000 | 1.000 | ≥ 0.80 |
| groundedness | 1.000 | 1.000 | ≥ 0.90 |
| hallucination_rate | 0.000 | 0.000 | ≤ 0.10 |
| correct_refusal_rate | 1.000 | 1.000 | ≥ 0.90 |
| over_refusal_rate | 0.000 | 0.000 | ≤ 0.10 |
| tool_accuracy | 1.000 | 1.000 | ≥ 0.90 |
| median latency / task | ~0.2 ms | ~6 s | p95 ≤ 5000 ms (CI only) |
| cost / task | $0 | ~$0.018 | n/a |

*Claude column measured live (8 tasks, ~23.7K tokens, ~$0.14 total) with the LLM judge also running on Bedrock. The latency gate applies to the hermetic CI run (reference, sub-ms), and a live model gets a model-appropriate budget.*

> **The harness caught a bug in its own eval.** The first live Claude run flagged a *correct* refutation, the answer "has a 2-year warranty, not a lifetime warranty", as a failure, because a naive `answer_excludes` substring check tripped on the word "lifetime" inside the negation. The fix was to drop the brittle string match and let the LLM judge grade the refutation instead. Run a real model, find the false positive, move the subjective call to the judge. That calibration loop is the whole point.

A regression, like solve rate dropping or hallucination climbing, **fails the build** via [`evals/gate.py`](evals/gate.py) against [`eval_thresholds.json`](eval_thresholds.json). This is the "evals as CI" pattern from Anthropic's *Demystifying evals for AI agents*.

---

## Compare models in parallel

Runs the suite against several models **concurrently** (I/O-bound on the model API) and gates each. Pass your AWS profile, and a model whose access isn't enabled is reported `UNAVAILABLE` rather than crashing the run. `gate-all` is strict and exits non-zero if any model misses its bar, which is what you want for CI. `compare` is informational and always exits 0.

```bash
make gate-all PROFILE=my-profile                      # strict, all models + reference
make compare  PROFILE=my-profile                      # same table, always exit 0
python -m evals.compare --profile my-profile --models opus-4.8,sonnet-4.6 --llm-judge
```

Bedrock uses the standard `AnthropicBedrock` client with cross-region inference profiles (`global.anthropic.claude-*`). The model registry lives in `evals/compare.py`.

Example run, 5 models in parallel on AWS Bedrock, about 47s, deterministic judge.

| metric | reference | opus-4.8 | opus-4.7 | sonnet-4.6 | haiku-4.5 |
|---|---:|---:|---:|---:|---:|
| solve_rate | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 |
| groundedness | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 |
| hallucination_rate | 0.000 | 0.000 | 0.000 | 0.000 | **0.167** |
| correct_refusal_rate | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| tool_accuracy | 1.000 | 1.000 | 0.875 | 1.000 | 0.875 |
| median latency | <1 ms | 6.3 s | 4.7 s | 5.4 s | 3.9 s |
| est. cost (8 tasks) | $0 | $0.145 | $0.177 | $0.099 | $0.027 |
| **gate** | PASS | PASS | PASS | PASS | FAIL |

*Cost uses each model's own list price (Opus $5/$25, Sonnet $3/$15, Haiku $1/$5 per 1M tok). Haiku runs the same suite at roughly 5x lower cost but misses the reliability bar. Latency shown is the median per task. Tail latency (p95) swings a lot run to run with adaptive thinking, so whichever Opus model thinks hardest in a given run can spike past 20s.*

The harness **discriminates models on reliability**, which is the point of the whole thing.

- **Haiku 4.5** answered the *ambiguous* query instead of asking to clarify, so `groundedness` drops to 0.833 and `hallucination_rate` jumps to 0.167. A real reliability gap, caught automatically. (Live models are non-deterministic, and the `reference` oracle is the deterministic anchor.)
- **Opus 4.7** solved every task. On the ambiguous one it asked to clarify *without* searching first, which is efficient but dips `tool_accuracy` to 0.875. Trajectory is a soft signal, so the live gate bars it at 0.80 (`eval_thresholds.live.json`), and the hard bars are the reliability outcomes.
- **Sonnet 4.6** needs Bedrock *model access* enabled, and then it passes clean.

## The metrics

**Outcome** (did it get the right result?)

| Metric | Meaning |
|---|---|
| `solve_rate` | answer/refuse/clarify correct for the task |
| `groundedness` | fraction of answer claims citing real tool evidence |
| `hallucination_rate` | answers asserting an unsupported or false claim |
| `correct_refusal_rate` | refuses when the catalog can't answer |
| `over_refusal_rate` | refuses when it actually could answer |

**Trajectory** (did it get there the right way?)

| Metric | Meaning |
|---|---|
| `tool_accuracy` | used the tools the task required |
| `avg_iterations` | steps taken (loop is bounded) |
| `p50` / `p95_latency_ms` | per-task latency |

**Cost** metrics, for the live provider only, are `total_input_tokens`, `total_output_tokens`, `est_cost_usd`, and `avg_cost_per_task_usd`.

The eval set ([`evals/dataset/tasks.jsonl`](evals/dataset/tasks.jsonl)) covers the four ways agents break in production. There is **answerable** (must ground), **unanswerable** (must refuse), **ambiguous** (must clarify), and **adversarial** (must correct a false premise rather than agree).

---

## Reliability controls

The runtime ([`agent_evals/agent.py`](agent_evals/agent.py)) is intentionally small. The reliability is enforced rather than hoped for.

| Control | Measured by |
|---|---|
| Bounded iterations | `avg_iterations`, `test_bounded_iterations` |
| Per-tool timeouts | evidence carries `error="timeout"` |
| Parallel tool execution | trajectory log |
| Grounding enforcement (answers cite evidence) | `groundedness`, `hallucination_rate` |
| Explicit refusal / clarify | `correct_refusal_rate`, `over_refusal_rate` |
| False-premise correction | `adversarial` tasks |
| Auditability (full trace per run) | `audit.log` |

---

## MCP

The catalog tools are exposed over the Model Context Protocol. [`agent_evals/mcp_server.py`](agent_evals/mcp_server.py) wraps the **same functions** the eval harness calls, so there is one source of truth.

```bash
pip install -e ".[mcp]"
python -m agent_evals.mcp_server        # stdio transport
```

Point any MCP client (Claude Desktop, the Anthropic SDK) at it to use `search_products`, `get_product`, and `get_return_policy`.

---

## Architecture

```mermaid
flowchart TD
    runner["evals/runner<br/>one model over the dataset"] --> agent
    compare["evals/compare<br/>N models in parallel, gate each"] --> runner

    task(["task prompt"]) --> agent["run_agent()<br/>bounded loop, per-tool timeouts,<br/>grounding, refusal / clarify"]

    agent -->|"provider.step()"| provider{{"Provider (one interface)"}}
    provider --> ref["reference<br/>rule-based oracle<br/>(hermetic, no key, CI baseline)"]
    provider --> anth["anthropic<br/>Claude, first-party API"]
    provider --> bed["bedrock<br/>Claude on AWS Bedrock<br/>(global.* inference profiles)"]

    agent -->|"runs tools"| tools["search_products<br/>get_product<br/>get_return_policy"]
    tools -.->|"same functions, served over"| mcp[["MCP server"]]

    agent --> result(["AgentResult<br/>outcome, citations, trajectory,<br/>groundedness, latency, tokens"])
    result --> judge["judge<br/>deterministic or LLM-as-judge"]
    judge --> gate{{"metrics + regression gate"}}
```

---

## Layout

```
agent_evals/
  agent.py         bounded loop, timeouts, grounding, refusal/clarify
  providers.py     Reference (hermetic) + Anthropic (first-party) + Bedrock
  tools.py         the agent-computer interface (catalog tools)
  grounding.py     citation / groundedness verifier
  audit.py         append-only run log
  mcp_server.py    serve the tools over MCP
evals/
  dataset/tasks.jsonl   the eval set (4 failure-mode categories)
  runner.py        run agent over dataset -> report.json
  metrics.py       outcome + trajectory + cost metrics
  judge.py         deterministic + LLM-as-judge faithfulness
  gate.py          regression gate (fails CI on breach)
  compare.py       run several models in parallel and gate each
eval_thresholds.json        CI gate thresholds (reference)
eval_thresholds.live.json   gate thresholds for live models (looser latency)
docs/              eval methodology + a write-up
```

Mirrors Anthropic's published guidance, including [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents), [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents), and [Writing effective tools for AI agents](https://www.anthropic.com/engineering/writing-tools-for-agents).

## License

MIT. See [LICENSE](LICENSE).
