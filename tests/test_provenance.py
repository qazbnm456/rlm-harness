"""Correction provenance: who changed, repaired, judged or rejected a run's model output, and where.

The end-to-end tests drive the real `dspy.RLM.aforward` loop offline with a scripted LM and a
scripted interpreter whose steps call real tools, and read back the trace and the export. The
location of a correction is the kit's: a test asserts it against the call that was running, never
against an order the test arranged.
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

dspy = pytest.importorskip("dspy")

from dspy.utils.callback import BaseCallback

import rlm_harness.runtime as rt
from rlm_harness import (
    EVENT_CORRECTION,
    EVENT_CORRECTION_CHECK,
    RLMConfig,
    RLMTask,
    TraceRecorder,
    export_actions,
    export_sft_turns,
    group_by_run,
    load_events,
    record_correction,
    record_correction_check,
    run_corrections,
    run_corrections_by_run,
)
from rlm_harness.testing import ScriptedInterpreter, call, scripted_lm
from rlm_harness.trace import EVENT_EXTRACT, EVENT_MAIN_STEP, EVENT_RUN_START


class _Sent(BaseCallback):
    def __init__(self) -> None:
        self.requests: list[list[dict]] = []

    def on_lm_start(self, call_id, instance, inputs):
        from dspy.clients.lm15_boundary import request_kwargs

        request = inputs.get("prompt")
        if isinstance(request, dspy.lm15.Request):
            self.requests.append(json.loads(json.dumps(request_kwargs(request, "chat")["messages"])))


def validate(text: str) -> str:
    """Check a draft. Returns a verdict."""
    record_correction(actor="validator", kind="validation_feedback", reason="quote_mismatch",
                      applied=False)
    return "Validation failed: quote_mismatch"


class _Validated(RLMTask):
    signature = "document: str -> answer: str"
    output_field = "answer"
    instructions = "Answer from the document."
    tools = (validate,)


class _Engine:
    """Answers each call with the next scripted reply text, verbatim, as an lm15 `Response`."""

    def __init__(self, replies):
        self.replies = replies

    def complete(self, request):
        from dspy.lm15 import Message, Response, TextPart, Usage

        return Response(id="r", model=request.model,
                        message=Message(role="assistant", parts=(TextPart(self.replies.pop(0)),)),
                        finish_reason="stop", usage=Usage(input_tokens=1, output_tokens=1,
                                                          total_tokens=2))


class _AsyncEngine:
    def __init__(self, engine):
        self.engine = engine

    async def complete(self, request):
        return self.engine.complete(request)


def _engine_lm(replies):
    engine = _Engine(list(replies))
    return dspy.LM("engine-dummy", engine=engine, async_engine=_AsyncEngine(engine), cache=False)


def _turns(n):
    return [{"plan": f"step {i}", "code": f"print({i})"} for i in range(n)]


def _configure(turns, *, iterations=4, retries=1, answers=()):
    lm = scripted_lm([*turns, *answers], adapter=dspy.JSONAdapter())
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=iterations, max_retries=retries),
                 main_lm=lm, sub_lm=lm)


def _run(path, task, *, after=None):
    """Run `task` under a recorder at `path`; `after(result)` runs inside the recorder's life."""
    sent = _Sent()
    with TraceRecorder(str(path), run_id="r"), dspy.context(callbacks=[sent]):
        result = asyncio.run(task.arun(document="hello world"))
        if after is not None:
            after(result)
    return load_events(str(path)), sent.requests


def _recorded(events, type_=EVENT_CORRECTION):
    return [e["payload"] for e in events if e["type"] == type_]


# ---- the writer, offline ----------------------------------------------------------------------


def test_without_a_recorder_nothing_is_written_and_strict_says_so(tmp_path):
    assert record_correction(actor="application", kind="content_change", reason="x",
                             applied=True) is None
    with pytest.raises(RuntimeError, match="no active recorder"):
        record_correction(actor="application", kind="content_change", reason="x", applied=True,
                          strict=True)
    rec = TraceRecorder(str(tmp_path / "t.jsonl"), run_id="r")
    with rec:
        pass
    assert record_correction(actor="human", kind="content_change", reason="x", applied=True,
                             recorder=rec) is None, "a closed recorder writes nothing"
    with pytest.raises(RuntimeError, match="closed"):
        record_correction_check(actor="application", completed=True, recorder=rec, strict=True)


def test_arguments_are_checked_and_detail_stays_metadata(tmp_path):
    with TraceRecorder(str(tmp_path / "t.jsonl"), run_id="r"):
        with pytest.raises(ValueError, match="reason"):
            record_correction(actor="validator", kind="validation_feedback", reason="has space",
                              applied=False)
        with pytest.raises(TypeError, match="applied"):
            record_correction(actor="validator", kind="k", reason="r", applied=1)
        with pytest.raises(ValueError, match="artifact="):
            record_correction(actor="application", kind="k", reason="r", applied=True,
                              scope="artifact")
        with pytest.raises(ValueError, match="scope="):
            record_correction(actor="application", kind="k", reason="r", applied=True,
                              artifact="answer")
        with pytest.raises(ValueError, match="not the text it changed"):
            record_correction(actor="application", kind="k", reason="r", applied=True,
                              detail={"text": "x" * 5000})
        event = record_correction(actor="application", kind="k", reason="r", applied=True,
                                  detail={"stage": "display_projection", "would_change": True})
    assert event["payload"]["detail"] == {"stage": "display_projection", "would_change": True}
    assert event["payload"]["scope"] == "run", "outside a task run nothing narrower is known"


def test_a_requested_scope_the_kit_cannot_establish_is_kept_beside_the_one_it_can(tmp_path):
    with TraceRecorder(str(tmp_path / "t.jsonl"), run_id="r"):
        event = record_correction(actor="human", kind="content_change", reason="manual",
                                  applied=True, scope="turn")
    assert event["payload"]["scope"] == "run"
    assert event["payload"]["requested_scope"] == "turn"


def test_every_run_start_says_the_kit_records_corrections(tmp_path):
    with TraceRecorder(str(tmp_path / "t.jsonl"), run_id="r"):
        pass
    events = load_events(str(tmp_path / "t.jsonl"))
    assert events[0]["type"] == EVENT_RUN_START and events[0]["payload"]["provenance"] == 1
    assert run_corrections(events) == {"known": True, "corrections": [], "checks": []}
    with pytest.raises(ValueError, match="run_corrections_by_run"):
        run_corrections([*events, {**events[0], "run_id": "other"}])


# ---- a run ------------------------------------------------------------------------------------


def test_an_uncorrected_run_exports_known_and_empty(tmp_path):
    _configure(_turns(1))
    events, _ = _run(tmp_path / "t.jsonl",
                            _Validated(interpreter=ScriptedInterpreter([{"answer": "42"}])))
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert len(records) == 1 and records[0]["verified"] is True
    prov = records[0]["provenance"]
    assert prov["known"] is True
    assert all(prov[k] == [] for k in ("turn", "attempt", "other_attempts", "artifact", "run"))
    # 2.3.0: the kit's own SUBMIT check, opened and completed, is the only check.
    assert [(c["actor"], c["completed"], c["detail"]) for c in prov["checks"]] == [
        ("validator", False, {"checker": "submit"}), ("validator", True, {"checker": "submit"})]
    assert records[0]["call_key"] == "action:0"


def test_validator_feedback_belongs_to_the_turn_that_ran_it_not_the_turn_that_read_it(tmp_path):
    """Turn 1 calls the validator; turn 2 reads the verdict and fixes the draft. The feedback is
    turn 1's. Turn 2 sees it as a fact of its attempt, so a trainer can keep it as self-correction."""
    _configure(_turns(3))
    steps = ["draft", call("validate", text="draft"), {"answer": "fixed"}]
    events, _ = _run(tmp_path / "t.jsonl", _Validated(interpreter=ScriptedInterpreter(steps)))

    [fb] = _recorded(events)
    assert fb["scope"] == "turn" and fb["attempt"] == 0 and fb["call_key"] == "action:1"
    keys = [e["payload"]["call_key"] for e in events if e["type"] == EVENT_MAIN_STEP]
    assert keys == ["action:0", "action:1", "action:2"]

    records = export_sft_turns(group_by_run(events), render="adapter")
    assert [r["call_key"] for r in records] == keys
    assert [len(r["provenance"]["turn"]) for r in records] == [0, 1, 0]
    assert records[2]["provenance"]["attempt"] == records[1]["provenance"]["turn"]
    assert records[1]["provenance"]["turn"][0]["source"] == "recorded"

    actions = [a for a in export_actions(group_by_run(events)) if a["kind"] == "planner"]
    assert [len(a.get("corrections", [])) for a in actions] == [0, 1, 0]


def test_artifact_and_run_corrections_after_the_run_are_never_pinned_to_the_last_call(tmp_path):
    """The application cleans the returned answer after `arun`, inside the recorder's life."""
    _configure(_turns(2))

    def after(result):
        record_correction(actor="application", kind="content_change", reason="follow_ups",
                          applied=True, scope="artifact", artifact="answer.follow_ups")
        record_correction(actor="application", kind="format_repair", reason="nonstandard_json",
                          applied=True)
        record_correction(actor="human", kind="content_change", reason="manual", applied=True,
                          scope="artifact", artifact="answer.text")
        record_correction_check(actor="application", completed=True, scope="artifact",
                                artifact="answer")

    events, _ = _run(tmp_path / "t.jsonl",
                     _Validated(interpreter=ScriptedInterpreter(["x", {"answer": "42"}])),
                     after=after)
    scopes = [(c["scope"], c.get("artifact"), "call_key" in c) for c in _recorded(events)]
    assert scopes == [("artifact", "answer.follow_ups", False), ("run", None, False),
                      ("artifact", "answer.text", False)]
    [check] = [c for c in _recorded(events, EVENT_CORRECTION_CHECK) if c["actor"] == "application"]
    assert check == {"actor": "application", "completed": True, "scope": "artifact",
                     "artifact": "answer"}

    for rec in export_sft_turns(group_by_run(events), render="adapter"):
        prov = rec["provenance"]
        assert prov["turn"] == [] and prov["attempt"] == []
        assert [c["reason"] for c in prov["artifact"]] == ["follow_ups", "manual"]
        assert [c["reason"] for c in prov["run"]] == ["nonstandard_json"]
        assert [c for c in prov["checks"] if c["actor"] == "application"] == [check]


def test_a_brace_wrapped_reply_is_a_derived_correction_of_that_call_only(tmp_path):
    replies = ['"plan": "look", "code": "print(1)"',
               json.dumps({"plan": "done", "code": "SUBMIT('42')"})]
    lm = _engine_lm(replies)
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=2, max_retries=1), main_lm=lm, sub_lm=lm)
    events, _ = _run(tmp_path / "t.jsonl",
                     _Validated(interpreter=ScriptedInterpreter(["1", {"answer": "42"}])))
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert [r.get("parse_wrapped") for r in records] == [True, None]
    [derived] = records[0]["provenance"]["turn"]
    assert derived == {"actor": "adapter", "kind": "format_repair", "reason": "brace_wrap",
                       "applied": True, "scope": "turn", "attempt": 0, "role": "action",
                       "call_key": "action:0", "turn": 0, "source": "derived",
                       "derived_from": "parse_wrapped"}
    assert records[1]["provenance"]["turn"] == []
    assert records[1]["provenance"]["attempt"] == [derived]


def test_a_rendered_target_is_reported_by_its_own_field_not_as_a_correction(tmp_path):
    _configure(_turns(1))
    events, _ = _run(tmp_path / "t.jsonl",
                     _Validated(interpreter=ScriptedInterpreter([{"answer": "42"}])))
    for e in events:
        if e["type"] == EVENT_MAIN_STEP:
            e["payload"].pop("completion")
    [rec] = export_sft_turns(group_by_run(events), render="adapter")
    assert rec["assistant_source"] == "rendered"
    assert rec["provenance"]["turn"] == []


def test_a_failed_attempts_corrections_stay_with_that_attempt(tmp_path):
    """Attempt 0 runs the validator, then its sandbox fails; attempt 1 succeeds. The feedback is
    attempt 0's and never lands on attempt 1's turn of the same number."""

    def broken(_tools, _variables):
        raise RuntimeError("sandbox died")

    _configure(_turns(4), retries=2)
    steps = [call("validate", text="d"), broken, "again", {"answer": "42"}]
    events, _ = _run(tmp_path / "t.jsonl", _Validated(interpreter=ScriptedInterpreter(steps)))
    [fb] = _recorded(events)
    assert (fb["attempt"], fb["call_key"]) == (0, "action:0")
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert {r["attempt"] for r in records} == {1}
    assert records[0]["call_key"] == "action:0", "the same key, in another attempt"
    assert records[0]["provenance"]["turn"] == []
    assert records[0]["provenance"]["other_attempts"] == [{**fb, "source": "recorded"}]


def test_the_extract_fallback_has_its_own_key_and_does_not_inherit_the_last_turns(tmp_path):
    _configure(_turns(2), iterations=2, answers=[{"answer": "42"}])
    steps = ["a", call("validate", text="d")]
    events, _ = _run(tmp_path / "t.jsonl", _Validated(interpreter=ScriptedInterpreter(steps)))
    extract = next(e["payload"] for e in events if e["type"] == EVENT_EXTRACT)
    assert extract["call_key"] == "extract:0"
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert [r["kind"] for r in records] == ["action", "action", "extract"]
    assert [len(r["provenance"]["turn"]) for r in records] == [0, 1, 0]
    assert all(r["verified"] is True for r in records)


def test_concurrent_runs_keep_their_own_corrections(tmp_path):
    """Two runs at once, each under its own recorder. Each trace holds only its own feedback, on its
    own call."""
    _configure(_turns(8), iterations=4)

    async def one(name, steps):
        with TraceRecorder(str(tmp_path / f"{name}.jsonl"), run_id=name):
            await _Validated(interpreter=ScriptedInterpreter(steps)).arun(document=name)

    async def both():
        await asyncio.gather(
            one("a", [call("validate", text="a"), {"answer": "a"}]),
            one("b", ["x", "y", call("validate", text="b"), {"answer": "b"}]),
        )

    asyncio.run(both())
    a = load_events(str(tmp_path / "a.jsonl"))
    b = load_events(str(tmp_path / "b.jsonl"))
    assert [c["call_key"] for c in _recorded(a)] == ["action:0"]
    assert [c["call_key"] for c in _recorded(b)] == ["action:2"]
    assert {e["run_id"] for e in a} == {"a"} and {e["run_id"] for e in b} == {"b"}


def test_a_bare_thread_reaches_the_run_only_through_an_explicit_recorder(tmp_path):
    """A thread started by hand inherits no context: no recorder, no position. Given the recorder,
    it records at run scope rather than borrowing the call that happens to be running."""
    seen = {}

    def threaded(text: str) -> str:
        """Check in a thread."""
        from rlm_harness import current_recorder

        rec = current_recorder()

        def work():
            seen["implicit"] = record_correction(actor="validator", kind="k", reason="r",
                                                 applied=False)
            seen["explicit"] = record_correction(actor="validator", kind="k", reason="r",
                                                 applied=False, recorder=rec)

        t = threading.Thread(target=work)
        t.start()
        t.join()
        return "ok"

    class _Threaded(_Validated):
        tools = (threaded,)

    _configure(_turns(2))
    events, _ = _run(tmp_path / "t.jsonl",
                     _Threaded(interpreter=ScriptedInterpreter([call("threaded", text="x"),
                                                                {"answer": "42"}])))
    assert seen["implicit"] is None
    assert seen["explicit"]["payload"]["scope"] == "run"
    assert [c["scope"] for c in _recorded(events)] == ["run"]


def test_a_trace_from_before_provenance_is_unknown_but_keeps_its_known_repairs(tmp_path):
    _configure(_turns(3))
    steps = ["draft", call("validate", text="d"), {"answer": "42"}]
    events, _ = _run(tmp_path / "t.jsonl", _Validated(interpreter=ScriptedInterpreter(steps)))
    old = []
    for e in events:
        if e["type"] == EVENT_CORRECTION:
            continue
        p = dict(e["payload"])
        p.pop("provenance", None)
        p.pop("call_key", None)
        if e["type"] == EVENT_MAIN_STEP and p.get("turn") == 0:
            p["parse_wrapped"] = True
        old.append({**e, "payload": p})
    records = export_sft_turns(group_by_run(old), render="adapter")
    assert all(r["provenance"]["known"] is False for r in records)
    assert all("call_key" not in r for r in records)
    assert [len(r["provenance"]["turn"]) for r in records] == [1, 0, 0]
    assert records[0]["provenance"]["turn"][0]["reason"] == "brace_wrap"
    assert all(r["verified"] is True for r in records)


def test_filtering_targets_after_the_export_leaves_every_other_request_verified(tmp_path):
    _configure(_turns(3))
    steps = ["draft", call("validate", text="d"), {"answer": "42"}]
    events, requests = _run(tmp_path / "t.jsonl", _Validated(interpreter=ScriptedInterpreter(steps)))
    records = export_sft_turns(group_by_run(events), render="adapter")
    kept = [r for r in records if not r["provenance"]["turn"]]
    assert [r["turn"] for r in kept] == [0, 2]
    assert [r["messages"] for r in kept] == [requests[0], requests[2]]
    assert all(r["verified"] is True for r in kept)
    assert "Validation failed" in json.dumps(kept[1]["messages"]), "turn 2 still saw the feedback"


def test_a_correction_changes_nothing_the_model_sent_or_received(tmp_path):
    """The same script with and without the validator recording: identical completions, hashes and
    outputs on every call."""

    def quiet(text: str) -> str:
        """Check a draft. Returns a verdict."""
        return "Validation failed: quote_mismatch"

    quiet.__name__ = "validate"

    class _Quiet(_Validated):
        tools = (quiet,)

    steps = lambda: ["draft", call("validate", text="d"), {"answer": "42"}]
    fields = ("reasoning", "code", "output", "completion", "messages_sha256")

    _configure(_turns(3))
    loud, _ = _run(tmp_path / "loud.jsonl", _Validated(interpreter=ScriptedInterpreter(steps())))
    _configure(_turns(3))
    calm, _ = _run(tmp_path / "calm.jsonl", _Quiet(interpreter=ScriptedInterpreter(steps())))

    def view(events):
        return [{k: e["payload"].get(k) for k in fields}
                for e in events if e["type"] == EVENT_MAIN_STEP]

    assert _recorded(loud) and not _recorded(calm)
    assert view(loud) == view(calm)


def test_run_corrections_by_run_reads_each_run_on_its_own(tmp_path):
    path = tmp_path / "t.jsonl"
    for rid in ("a", "b"):
        with TraceRecorder(str(path), run_id=rid):
            record_correction(actor="application", kind="output_rejection", reason=f"r{rid}",
                              applied=False)
    found = run_corrections_by_run(load_events(str(path)))
    assert {rid: [c["reason"] for c in v["corrections"]] for rid, v in found.items()} == {
        "a": ["ra"], "b": ["rb"]}
    from rlm_harness import run_label_bundle

    bundle = run_label_bundle(group_by_run(load_events(str(path))), corrections=run_corrections)
    assert bundle == {"corrections": found}


def test_a_correction_after_super_arun_in_the_same_task_is_run_scope(tmp_path):
    """The shape a consumer uses: override `arun`, await the kit's, then check the result in the same
    coroutine. The attempt's position must be gone by then, or the check lands on the last call."""

    class _Checked(_Validated):
        async def arun(self, **inputs):
            result = await super().arun(**inputs)
            record_correction(actor="application", kind="content_change", reason="follow_ups",
                              applied=True)
            return result

    _configure(_turns(2))
    events, _ = _run(tmp_path / "t.jsonl",
                     _Checked(interpreter=ScriptedInterpreter(["x", {"answer": "42"}])))
    [c] = _recorded(events)
    assert c["scope"] == "run" and "call_key" not in c


def test_a_sub_lm_postprocessor_on_dspys_worker_threads_keeps_the_turn(tmp_path):
    """`llm_query_batched` runs the sub-LM on worker threads that copy the context, so a correction
    a postprocessor records there belongs to the turn whose code made the query."""
    from rlm_harness import intercept_sub_lm

    def tidy(text: str) -> str:
        record_correction(actor="application", kind="content_change", reason="tidy",
                          applied=True)
        return text.strip()

    sub = intercept_sub_lm(_engine_lm([" one ", " two "]), postprocessors=[tidy])
    _configure(_turns(3))
    steps = ["x", call("llm_query_batched", prompts=["a", "b"]), {"answer": "42"}]
    events, _ = _run(tmp_path / "t.jsonl",
                     _Validated(interpreter=ScriptedInterpreter(steps), sub_lm=sub))
    assert [(c["scope"], c.get("call_key")) for c in _recorded(events)] == [
        ("turn", "action:1"), ("turn", "action:1")]


def test_the_guides_filter_keeps_feedback_and_the_models_own_fix(tmp_path):
    """The `keep` policy from the guide's "Filtering a dataset", run as written."""

    def keep(rec):
        p = rec["provenance"]
        if not p["known"] or rec["verified"] is not True or rec["assistant_source"] != "completion":
            return False
        if any(c["kind"] == "format_repair" for c in p["turn"]):
            return False
        return not any(c["applied"] and c["actor"] in ("application", "human") for c in p["turn"])

    _configure(_turns(3))
    steps = ["draft", call("validate", text="d"), {"answer": "42"}]
    events, _ = _run(tmp_path / "t.jsonl", _Validated(interpreter=ScriptedInterpreter(steps)))
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert [r["turn"] for r in records if keep(r)] == [0, 1, 2], (
        "feedback is applied=False, so the guide's policy keeps every turn of this run")


def _derived_code(raw: str) -> list[tuple[str, str]]:
    """The derived code repair for a turn whose `code` is what dspy itself runs for `raw`."""
    from dspy.predict.rlm import _strip_code_fences

    from rlm_harness.provenance import _derived

    p = {"attempt": 0, "turn": 0, "call_key": "action:0", "code_raw": raw,
         "code": _strip_code_fences(raw)}
    return [(c["kind"], c["reason"]) for c in _derived("action", p)]


@pytest.mark.parametrize("raw", ["x = 1\n", "\n  x = 1\ny = 2\n\n", "x = 1"])
def test_a_whitespace_only_code_raw_is_no_repair(raw):
    """dspy strips surrounding whitespace first, so a trailing newline is in most `code_raw`."""
    assert _derived_code(raw) == []


@pytest.mark.parametrize("raw", ["```python\nx = 1\n```", "```\nx = 1\ny = 2\n```\n",
                                 "```\n```py\nx = 1\n```\n```"])
def test_an_outer_fence_is_a_code_fence_strip(raw):
    assert _derived_code(raw) == [("format_repair", "code_fence_strip")]


@pytest.mark.parametrize("raw", [
    'body = """see\n```py\ndef pair(): ...\n```\n"""\nscan(body)',  # a fence inside a string
    "Here is the code:\n```python\nx = 1\n```",                     # text before the fence
    "```python\nx = 1\n```\n```python\ny = 2\n```",                 # a second block dropped
])
def test_a_fence_taken_out_of_longer_text_is_a_content_change(raw):
    """What ran is not what the model wrote, so it must not read as a cosmetic repair."""
    assert _derived_code(raw) == [("content_change", "code_fence_extract")]
