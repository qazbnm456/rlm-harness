"""`turn_output`: each finished iteration is in the trace while the run is still going.

Every test drives the real `dspy.RLM.aforward` loop offline. `main_step` is written only after
`aforward` returns, so a reader tailing the trace (a watchdog, a progress display) saw nothing of a
run in flight. These tests read the trace FILE from inside the run, through the interpreter, and
check the live events against the `main_step` the same run writes at the end.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

dspy = pytest.importorskip("dspy")

import rlm_harness.runtime as rt
from rlm_harness import EVENT_TURN_OUTPUT, KeepLatest, RLMConfig, RLMTask
from rlm_harness.dataset import export_sft_turns
from rlm_harness.testing import ScriptedInterpreter, scripted_lm
from rlm_harness.trace import (
    EVENT_MAIN_STEP,
    EVENT_RUN_END,
    TURN_OUTPUT_HEAD_CHARS,
    TraceRecorder,
    group_by_run,
    load_events,
)


class _Plain(RLMTask):
    signature = "document: str -> answer: str"
    output_field = "answer"
    instructions = "Answer from the document."


class _Watching(ScriptedInterpreter):
    """A scripted interpreter that reads the trace file each time it executes a cell."""

    def __init__(self, steps, path):
        super().__init__(steps)
        self.path = path
        self.seen: list[list[int]] = []

    def execute(self, code, variables=None):
        try:
            with open(self.path, encoding="utf-8") as fh:
                events = [json.loads(line) for line in fh if line.strip()]
        except FileNotFoundError:
            events = []
        self.seen.append([e["payload"]["turn"] for e in events if e["type"] == EVENT_TURN_OUTPUT])
        return super().execute(code, variables)


def _turns(n, *, submit_last=False):
    turns = [{"reasoning": f"step {i}", "code": f"print({i})"} for i in range(1, n + 1)]
    if submit_last:
        turns[-1] = {"reasoning": "done", "code": 'SUBMIT(answer="42")'}
    return turns


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run(tmp_path, outputs, turns, *, policy=None, answers=(), max_iterations=None, retries=1):
    path = str(tmp_path / "t.jsonl")
    lm = scripted_lm([*turns, *answers], adapter=dspy.JSONAdapter())
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=max_iterations or len(turns),
                           max_retries=retries), main_lm=lm, sub_lm=lm)
    interp = _Watching(outputs, path)
    task = _Plain(interpreter=interp, history_policy=policy)
    with TraceRecorder(path, run_id="r"):
        asyncio.run(task.arun(document="hello world"))
    return load_events(path), interp


def _live(events):
    return [e for e in events if e["type"] == EVENT_TURN_OUTPUT]


def test_each_iteration_is_in_the_trace_before_the_run_returns(tmp_path):
    """A dead sandbox answers every cell with the same error. A reader tailing the trace sees
    each one while the run goes on, not in one block after it."""
    error = "[Error] RuntimeError: the sandbox is gone"
    events, interp = _run(tmp_path, [error] * 5, _turns(5), answers=[{"answer": "42"}])

    # When the cell of iteration k runs, iterations 0..k-1 are already in the file.
    assert interp.seen[-5:] == [[], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]
    live = _live(events)
    assert [e["payload"]["turn"] for e in live] == [0, 1, 2, 3, 4]
    assert all(e["payload"]["output_head"].startswith("[Error]") for e in live)
    assert len({e["payload"]["output_sha256"] for e in live}) == 1
    # All of them precede every main_step, which still comes in one block at the end.
    first_main = min(e["step_id"] for e in events if e["type"] == EVENT_MAIN_STEP)
    assert all(e["step_id"] < first_main for e in live)
    run_end = next(e for e in events if e["type"] == EVENT_RUN_END)
    assert all(e["step_id"] < run_end["step_id"] for e in live)


def test_a_turn_output_hashes_exactly_what_its_main_step_carries(tmp_path):
    long = "x" * 450 + "\n" + "é" * 30
    events, _ = _run(tmp_path, ["a", long, "c"], _turns(3), answers=[{"answer": "42"}])
    mains = {e["payload"]["turn"]: e["payload"] for e in events if e["type"] == EVENT_MAIN_STEP}
    for e in _live(events):
        p, main = e["payload"], mains[e["payload"]["turn"]]
        assert p["output_sha256"] == _sha(main["output"])
        assert p["output_chars"] == len(main["output"])
        assert p["output_head"] == main["output"][:TURN_OUTPUT_HEAD_CHARS]
        assert p["code_sha256"] == _sha(main["code"])
        assert p["call_key"] == main["call_key"]
        assert p["attempt"] == 0
    assert sorted(_live(events)[1]["payload"]) == [
        "attempt", "call_key", "code_sha256", "output_chars", "output_head", "output_sha256", "turn"]


def test_a_compacted_iteration_is_reported_in_full(tmp_path):
    """The history policy changes what each call is SENT. `turn_output` reads dspy's own history
    before the kit's transform, so an iteration the view compacted still hashes as its main_step."""
    outputs = [f"output {i} " + "o" * 300 for i in range(6)]
    events, _ = _run(tmp_path, outputs, _turns(6), policy=KeepLatest(keep=1, block=1),
                     answers=[{"answer": "42"}])
    assert any("view" in e["payload"] for e in events if e["type"] == EVENT_MAIN_STEP)
    mains = {e["payload"]["turn"]: e["payload"]["output"]
             for e in events if e["type"] == EVENT_MAIN_STEP}
    assert [e["payload"]["output_sha256"] for e in _live(events)] == [
        _sha(mains[t]) for t in range(6)]


def test_the_last_iteration_comes_from_the_extract_call_and_not_after_a_submit(tmp_path):
    """The extract call holds every iteration, so the last one is reported when it starts. A
    SUBMIT iteration has no later call in its attempt: its record is its main_step alone."""
    events, _ = _run(tmp_path, ["a", "b", "c"], _turns(3), answers=[{"answer": "42"}])
    assert [e["payload"]["turn"] for e in _live(events)] == [0, 1, 2]

    events, _ = _run(tmp_path / "s", ["a", "b", {"answer": "42"}], _turns(3, submit_last=True),
                     max_iterations=5)
    assert [e["payload"]["turn"] for e in _live(events)] == [0, 1]
    assert [e["payload"]["turn"] for e in events if e["type"] == EVENT_MAIN_STEP] == [0, 1, 2]


def test_a_retried_attempt_counts_its_iterations_from_zero(tmp_path, monkeypatch):
    """`main_step` keeps only the attempt that reached the trace; `turn_output` keeps both, each
    under its own `attempt`, which is one reason it is never the record."""
    turns = _turns(2, submit_last=True)
    lm = scripted_lm([*turns, *turns], adapter=dspy.JSONAdapter())
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=4, max_retries=2), main_lm=lm, sub_lm=lm)
    calls = {"n": 0}
    original = dspy.RLM.aforward

    async def fails_once(self, **kw):
        calls["n"] += 1
        result = await original(self, **kw)
        if calls["n"] == 1:
            raise RuntimeError("transient failure after the run")
        return result

    monkeypatch.setattr(dspy.RLM, "aforward", fails_once)
    path = str(tmp_path / "t.jsonl")
    with TraceRecorder(path, run_id="r"):
        asyncio.run(_Plain(interpreter=ScriptedInterpreter(["a", {"answer": "42"}] * 2)).arun(document="hello world"))
    events = load_events(path)
    assert calls["n"] == 2
    assert [(e["payload"]["attempt"], e["payload"]["turn"]) for e in _live(events)] == [
        (0, 0), (1, 0)]


def test_the_exports_ignore_it_and_still_verify(tmp_path):
    events, _ = _run(tmp_path, ["a", "b", "c"], _turns(3), answers=[{"answer": "42"}])
    assert _live(events)
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert [r["kind"] for r in records] == ["action"] * 3 + ["extract"]
    assert all(r["verified"] is True for r in records)


def test_a_recorder_that_fails_on_it_thins_the_trace_and_never_fails_the_run(tmp_path, monkeypatch):
    original = TraceRecorder.record

    def refusing(self, event_type, payload, **kw):
        if event_type == EVENT_TURN_OUTPUT:
            raise OSError("disk full")
        return original(self, event_type, payload, **kw)

    monkeypatch.setattr(TraceRecorder, "record", refusing)
    events, _ = _run(tmp_path, ["a", "b", "c"], _turns(3), answers=[{"answer": "42"}])
    assert not _live(events)
    assert [e["payload"]["turn"] for e in events if e["type"] == EVENT_MAIN_STEP] == [0, 1, 2]


def test_a_callers_earlier_history_is_not_reported_as_this_runs_iterations(tmp_path):
    """dspy puts a caller's `history=` before this run's iterations. Those are another run's, so
    they are not reported, and this run's turns still number from 0 and match their main_step."""
    from dspy.primitives.repl_types import REPLEntry, build_repl_event

    prior = dspy.History(messages=[
        build_repl_event({"variables_info": [], "iteration": "1/3"},
                         REPLEntry(reasoning="old", code="old()", output="PRIOR OUTPUT")),
        {"note": "an application's own history message"},
    ])
    path = str(tmp_path / "t.jsonl")
    lm = scripted_lm([*_turns(3), {"answer": "42"}], adapter=dspy.JSONAdapter())
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=3, max_retries=1), main_lm=lm, sub_lm=lm)
    with TraceRecorder(path, run_id="r"):
        asyncio.run(_Plain(interpreter=ScriptedInterpreter(["a", "b", "c"])).arun(
            document="hello world", history=prior))
    events = load_events(path)
    mains = {e["payload"]["turn"]: e["payload"]["output"]
             for e in events if e["type"] == EVENT_MAIN_STEP}
    live = _live(events)
    assert [e["payload"]["turn"] for e in live] == [0, 1, 2]
    assert [e["payload"]["output_sha256"] for e in live] == [_sha(mains[t]) for t in range(3)]
