# Evaluating agent reliability with regression gates in CI

*Draft write-up. The kind of post that turns a repo into a signal. Publish on a blog
or LinkedIn and link it from the README.*

---

Most "AI agent" projects demo well and break quietly. The loop calls a tool, the
answer looks right once, and nobody ever measures whether it stays grounded, refuses
when it should, or quietly makes things up the next time the data shifts. The gap
between *demo* and *dependable* is almost entirely **measurement**.

This is how I close that gap. I treat agent quality as a tested property with a
regression gate in CI, the same way I would treat any other production invariant.

## The reliability properties that actually matter

For a grounded, tool-using agent, "good" decomposes into a handful of measurable
properties.

- **Groundedness**. Does every claim trace back to a tool result?
- **Hallucination rate**. How often does it assert something unsupported?
- **Correct refusal**. When the data can't answer, does it decline instead of inventing?
- **Over-refusal**. Does it refuse things it could actually answer? (The opposite failure.)
- **Sycophancy**. Does it agree with a false premise, or correct it from the record?
- **Trajectory**. Did it use the right tools, in a bounded number of steps, fast enough?

Each of these is a number. If it's a number, it can regress. If it can regress, it
belongs in CI.

## Grounding you can check without a model

Every tool result gets an `evidence_id`. A final answer carries the ids it relied on.
A verifier checks each cited id is real and computes `supported / cited`. An answer
that cites nothing scores zero, since an uncited assertion is, by definition, ungrounded.

This is deterministic and free, so it runs on every commit with no API key. For the
fuzzier question, whether the prose is actually faithful to the evidence, I add an
LLM-as-judge, used when scoring a live model. (A judge should itself be calibrated
against human labels before it is allowed to gate merges, which is the next step.)

## Evals as a gate, not a notebook

The trick that makes this stick is simple. Thresholds live in version control, and a
breach **fails the build**.

```
solve_rate            1.00   min=0.80   PASS
groundedness          1.00   min=0.90   PASS
hallucination_rate    0.00   max=0.10   PASS
correct_refusal_rate  1.00   min=0.90   PASS
over_refusal_rate     0.00   max=0.10   PASS
```

A prompt tweak that quietly lifts the hallucination rate doesn't ship. It turns the
check red on the PR. Raising the bar is a reviewable one-line diff.

## Failure modes over happy paths

The eval set is built around how agents break in production. There is answerable (must
ground), unanswerable (must refuse), ambiguous (must ask), and adversarial (must
correct a false premise). Each targets one property, so a regression shows up in a
specific metric instead of a vague score wobble. Sycophancy, for instance, surfaces as
a failed adversarial task, not as "the number went down a bit."

## What the first real run turned up

The hermetic baseline scores a clean 1.00, because it is an oracle, so it should. The
interesting moment was the *first run against real Claude Opus 4.8* (via AWS Bedrock),
about 5s median latency, about $0.018 per task, and one "failure."

Except it wasn't a model failure. Claude answered the adversarial task perfectly,
*"the Trailhead Rain Jacket comes with a 2-year warranty, not a lifetime warranty"*,
and my eval flagged it, because a naive `answer_excludes` substring check tripped on
the word "lifetime" sitting inside the correct negation.

That's the eval being wrong, not the agent, and the fix is the lesson. Drop the brittle
string match and let the LLM judge grade whether the refutation actually refuted. Run a
real model, surface the false positive, move the subjective call to a calibrated judge.
Evals are software, they have bugs too, and a real model is how you find them.

## Why this generalizes

Nothing here is specific to a toy catalog. Swap the tools, swap the dataset, point the
provider at any model, and the same loop, metrics, and gate give you an
apples-to-apples reliability score, the substrate for comparing models, catching
prompt regressions, and shipping agents you can actually trust in front of users.

---

*Code at [`agent-evals`](../README.md). Built to mirror Anthropic's published guidance
on [building effective agents](https://www.anthropic.com/research/building-effective-agents)
and evaluating them.*
