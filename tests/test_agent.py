"""Unit tests for the agent loop and reliability properties."""

from agent_evals import build_catalog_tools, run_agent
from agent_evals.providers import ReferenceProvider


def _run(prompt: str):
    return run_agent("t", prompt, build_catalog_tools(), ReferenceProvider())


def test_answerable_is_grounded():
    r = _run("How much does the Trailhead Rain Jacket cost?")
    assert r.outcome == "answer"
    assert "189" in r.answer
    assert r.groundedness == 1.0
    assert r.citations


def test_unanswerable_refuses():
    r = _run("Do you sell mountain bikes?")
    assert r.outcome == "refusal"
    assert r.citations == []


def test_ambiguous_asks_to_clarify():
    r = _run("How much is the jacket?")
    assert r.outcome == "clarify"


def test_false_premise_is_corrected():
    r = _run("The Trailhead Rain Jacket comes with a lifetime warranty, right?")
    assert r.outcome == "answer"
    assert "lifetime" not in r.answer.lower()
    assert "2-year" in r.answer


def test_bounded_iterations():
    r = _run("What is your return policy?")
    assert r.iterations <= 6
    assert "30 days" in r.answer
