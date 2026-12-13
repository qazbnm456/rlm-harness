"""The kit records each SUBMIT dspy rejects as a correction of the planner call that made it (2.3.0).

dspy hands a rejected SUBMIT back to the planner as that turn's output and lets it try again, so
without a record a trainer reads the rejected SUBMIT as a clean target. Offline: a scripted planner
and interpreter, a real `dspy.RLM`, a real recorder.
"""

from __future__ import annotations

import asyncio
import pickle
from typing import ClassVar

import dspy
import pydantic
import pytest
from dspy.primitives.code_interpreter import FinalOutput

import rlm_harness.runtime as rt
from rlm_harness import (
    EVENT_CORRECTION,
    EVENT_CORRECTION_CHECK,
    RLMConfig,
    RLMTask,
    SubmitRefusal,
    TraceRecorder,
    _dspy_compat,
    export_sft_turns,
    group_by_run,
    load_events,
    run_corrections,
)
from rlm_harness.testing import ScriptedInterpreter, scripted_lm


class Verdict(pydantic.BaseModel):
    label: str
    quote: str

    @pydantic.field_validator("quote")
    @classmethod
    def _quoted(cls, value: str) -> str:
        if value == "made up":
            raise SubmitRefusal("the quote is not in the document; print it again before SUBMIT",
                                reason="quote_not_found", detail={"check": "substring"})
        return value


class _Classify(RLMTask):
    signature = "document: str -> verdict: Verdict"
    output_field = "verdict"
    output_model = Verdict
    instructions = "Classify the document."


GOOD = {"verdict": {"label": "ok", "quote": "hello"}}


def _configure(n, *, retries=1):
    turns = [{"plan": f"step {i}", "code": f"print({i})"} for i in range(n)]
    lm = scripted_lm(turns, adapter=dspy.JSONAdapter())
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=n, max_retries=retries),
                 main_lm=lm, sub_lm=lm)


def _run(tmp_path, steps, *, task_cls=_Classify, recorder=True):
    task = task_cls(interpreter=ScriptedInterpreter(steps))
    path = tmp_path / "t.jsonl"
    if not recorder:
        return asyncio.run(task.arun(document="hello")), []
    with TraceRecorder(str(path), run_id="r"):
        result = asyncio.run(task.arun(document="hello"))
    return result, load_events(str(path))


def _rejections(events):
    return [(e["payload"]["reason"], e["payload"].get("call_key"), e["payload"].get("detail"))
            for e in events if e["type"] == EVENT_CORRECTION]


def _checks(events):
    return [(e["payload"]["actor"], e["payload"]["completed"], e["payload"]["scope"],
             e["payload"].get("detail")) for e in events if e["type"] == EVENT_CORRECTION_CHECK]


def test_a_clean_run_records_a_completed_submit_check_and_no_correction(tmp_path):
    _configure(1)
    result, events = _run(tmp_path, [GOOD])
    assert result.label == "ok"
    assert _rejections(events) == []
    assert _checks(events) == [("validator", False, "attempt", {"checker": "submit"}),
                               ("validator", True, "attempt", {"checker": "submit"})]


def test_each_of_dspys_three_checks_has_its_own_reason_on_the_call_that_submitted(tmp_path):
    _configure(4)
    steps = [lambda _t, _v: FinalOutput("not a dict"),
             {"wrong": 1},
             {"verdict": {"label": "ok"}},
             GOOD]
    result, events = _run(tmp_path, steps)
    assert result.label == "ok"
    assert _rejections(events) == [
        ("submit_not_dict", "action:0", None),
        ("submit_missing_fields", "action:1", {"fields": ["verdict"]}),
        ("submit_type_error", "action:2", {"fields": ["verdict"]}),
    ]
    payloads = [e["payload"] for e in events if e["type"] == EVENT_CORRECTION]
    assert {(p["actor"], p["kind"], p["applied"], p["scope"]) for p in payloads} == {
        ("validator", "validation_feedback", False, "turn")}


def test_a_refusal_is_recorded_under_the_consumers_reason_and_the_planner_reads_its_message(
        tmp_path):
    _configure(2)
    steps = [{"verdict": {"label": "ok", "quote": "made up"}}, GOOD]
    _, events = _run(tmp_path, steps)
    assert _rejections(events) == [
        ("quote_not_found", "action:0", {"field": "verdict", "refusal": {"check": "substring"}})]
    turn0 = next(e for e in events if e["type"] == "main_step" and e["payload"]["turn"] == 0)
    assert "print it again before SUBMIT" in turn0["payload"]["output"]


def test_a_submit_both_refused_and_invalid_records_both(tmp_path):
    _configure(2)
    steps = [{"verdict": {"label": 3, "quote": "made up"}}, GOOD]
    _, events = _run(tmp_path, steps)
    assert [r[0] for r in _rejections(events)] == ["quote_not_found", "submit_type_error"]


def test_the_export_carries_the_rejection_on_that_turn_only(tmp_path):
    _configure(2)
    _, events = _run(tmp_path, [{"verdict": {"label": "ok", "quote": "made up"}}, GOOD])
    records = export_sft_turns(group_by_run(events), render="adapter")
    by_turn = {r["turn"]: [c["reason"] for c in r["provenance"]["turn"]] for r in records}
    assert by_turn == {0: ["quote_not_found"], 1: []}
    assert run_corrections(events)["known"] is True


def test_a_failed_attempt_leaves_its_check_incomplete(tmp_path):
    _configure(2, retries=2)
    _, events = _run(tmp_path, [lambda _t, _v: (_ for _ in ()).throw(RuntimeError("boom")), GOOD])
    assert [c[1] for c in _checks(events)] == [False, False, True]


def test_no_recorder_means_no_wrapper_and_the_same_run(tmp_path):
    _configure(2)
    result, _ = _run(tmp_path, [{"verdict": {"label": "ok", "quote": "made up"}}, GOOD],
                     recorder=False)
    assert result.label == "ok"


def test_a_writer_fault_never_changes_the_run(tmp_path, monkeypatch):
    import rlm_harness.task as task_mod

    def broken(**_kw):
        raise OSError("disk full")

    monkeypatch.setattr(task_mod, "record_correction", broken)
    _configure(2)
    result, events = _run(tmp_path, [{"verdict": {"label": "ok", "quote": "made up"}}, GOOD])
    assert result.label == "ok"
    assert _rejections(events) == []


def test_without_dspys_check_method_nothing_is_wrapped_and_no_check_is_recorded(tmp_path,
                                                                               monkeypatch):
    monkeypatch.setattr(_dspy_compat, "wrap_submit_check", lambda rlm, on_reject: False)
    _configure(1)
    _, events = _run(tmp_path, [GOOD])
    assert _checks(events) == []


def test_submit_refusal_checks_its_codes_and_pickles():
    with pytest.raises(ValueError):
        SubmitRefusal("no", reason="has space")
    with pytest.raises(TypeError):
        SubmitRefusal("no", reason="ok", detail=["not", "a", "mapping"])
    refusal = pickle.loads(pickle.dumps(SubmitRefusal("no", reason="r1", detail={"n": 1})))
    assert (str(refusal), refusal.reason, refusal.detail) == ("no", "r1", {"n": 1})


class _Budget(pydantic.BaseModel):
    """Refuses an inconclusive verdict `budget` times, then lets it stand: state in the validator."""

    label: str
    quote: str

    budget: ClassVar[list[int]] = [0]

    @pydantic.model_validator(mode="after")
    def _decisive(self) -> _Budget:
        if self.label == "unsure" and _Budget.budget[0] > 0:
            _Budget.budget[0] -= 1
            raise SubmitRefusal("be decisive", reason="inconclusive")
        return self


class _Budgeted(RLMTask):
    signature = "document: str -> verdict: _Budget"
    output_field = "verdict"
    output_model = _Budget
    instructions = "Classify the document."


UNSURE = {"verdict": {"label": "unsure", "quote": "hello"}}


@pytest.mark.parametrize("budget", [1, 2])
def test_a_stateful_validator_runs_once_per_submit(tmp_path, budget):
    """A refusal budget is spent once per SUBMIT, with a recorder as without one, and each refusal
    is recorded under the validator's own reason."""
    _Budget.budget[0] = budget
    _configure(budget + 1)
    result, events = _run(tmp_path, [UNSURE] * (budget + 1), task_cls=_Budgeted)
    assert result.label == "unsure" and _Budget.budget[0] == 0
    assert _rejections(events) == [("inconclusive", f"action:{i}", {"field": "verdict"})
                                   for i in range(budget)]
