"""A history policy shapes what each planner call is shown, and the export rebuilds what was sent.

The end-to-end tests drive the real `dspy.RLM.aforward` loop offline and compare the export's
re-render with the requests the LM really received (captured by the test's own callback, as in
`test_sft_render.py`), so a capture and a render that are wrong the same way cannot pass.
"""

from __future__ import annotations

import asyncio
import json

import pytest

dspy = pytest.importorskip("dspy")

from dspy.utils.callback import BaseCallback

import rlm_harness.runtime as rt
from rlm_harness import RLMConfig, RLMTask
from rlm_harness.dataset import export_sft_turns
from rlm_harness.history_view import (
    HistoryPolicy,
    HistoryViewError,
    Keep,
    KeepLatest,
    Replace,
    Synthetic,
    TokenBudget,
    Turn,
    ViewCall,
    decode_view,
    encode_view,
    validate_view,
)
from rlm_harness.testing import ScriptedInterpreter, scripted_lm
from rlm_harness.trace import (
    EVENT_EXTRACT,
    EVENT_MAIN_STEP,
    EVENT_RLM_SETUP,
    EVENT_VIEW_ERROR,
    TraceRecorder,
    group_by_run,
    load_events,
)


class _Sent(BaseCallback):
    def __init__(self) -> None:
        self.requests: list[list[dict]] = []

    def on_lm_start(self, call_id, instance, inputs):
        from dspy.clients.lm15_boundary import request_kwargs

        request = inputs.get("prompt")
        if isinstance(request, dspy.lm15.Request):
            self.requests.append(json.loads(json.dumps(request_kwargs(request, "chat")["messages"])))


class _Plain(RLMTask):
    signature = "document: str -> answer: str"
    output_field = "answer"
    instructions = "Answer from the document."


def _turns(n):
    return [{"reasoning": f"step {i}", "code": f"print({i})\nprint('x' * {i})"} for i in range(1, n + 1)]


def _run(tmp_path, make_task, *, iterations, adapter="json", answers=None):
    """Run `make_task()` for `iterations` action turns and the extract; return (events, requests).

    The task is built after `configure`, because a task reads the configuration when it is built."""
    fmt = dspy.JSONAdapter() if adapter == "json" else dspy.ChatAdapter()
    lm = scripted_lm([*_turns(iterations), *(answers or [{"answer": "42"}])], adapter=fmt)
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter=adapter, max_iterations=iterations, max_retries=2),
                 main_lm=lm, sub_lm=lm)
    task = make_task()
    sent = _Sent()
    path = str(tmp_path / "t.jsonl")
    with TraceRecorder(path, run_id="r"), dspy.context(callbacks=[sent]):
        asyncio.run(task.arun(document="hello world"))
    return load_events(path), sent.requests


def _assert_parity(events, requests):
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert len(records) == len(requests)
    for rec, real in zip(records, requests, strict=True):
        assert rec["messages"] == real, f"{rec['kind']} turn {rec['turn']} differs from the request"
        assert rec["verified"] is True
    return records


def _call(role="action", recall=True, measure=lambda items: 0):
    return ViewCall(role=role, iteration=None, max_iterations=20, recall=recall, measure=measure)


# ---- the policies, offline ------------------------------------------------------------------


@pytest.mark.parametrize(("finished", "compacted"), [(0, 0), (4, 0), (8, 0), (9, 5), (13, 5), (14, 10)])
def test_keep_latest_compacts_whole_blocks_and_leaves_at_least_keep(finished, compacted):
    """K=4, B=5: the first compaction is on the call for iteration 10 (9 finished), and it takes
    iterations 1 to 5 at once; the tail always holds K to K+B-1 iterations."""
    turns = [Turn(i, "r", "c", "o") for i in range(1, finished + 1)]
    items = KeepLatest(keep=4, block=5).view(turns, _call())
    assert [type(i).__name__ for i in items] == ["Replace"] * compacted + ["Keep"] * (finished - compacted)
    assert 4 <= finished - compacted <= 8 or finished < 4


def test_a_compacted_note_carries_its_number_and_offers_recall_only_where_it_exists():
    turn = Turn(3, "why", "a\nb", "out" * 10)
    action = KeepLatest(keep=0).view([Turn(1, "", "", ""), Turn(2, "", "", ""), turn], _call())[2]
    assert action.code == "# iteration 3: code hidden (2 lines). read_iteration(3) returns it."
    assert action.output == "[iteration 3: output hidden (30 chars). read_iteration(3) returns it.]"
    assert action.reasoning is None
    extract = KeepLatest(keep=0).view([turn], _call("extract", recall=False))[0]
    assert "read_iteration" not in extract.code + extract.output


def test_the_view_is_validated_before_it_is_sent():
    turns = [Turn(i, "", "", "") for i in (1, 2, 3)]
    with pytest.raises(HistoryViewError, match="not a finished"):
        validate_view([Keep(4)], turns, "action")
    with pytest.raises(HistoryViewError, match="out of order"):
        validate_view([Keep(2), Keep(1)], turns, "action")
    with pytest.raises(HistoryViewError, match="action calls only"):
        validate_view([Synthetic("s"), Keep(1), Keep(2), Keep(3)], turns, "extract")
    with pytest.raises(HistoryViewError, match="every iteration"):
        validate_view([Keep(1), Keep(3)], turns, "extract")
    assert validate_view([Synthetic("s"), Keep(3)], turns, "action") == [Synthetic("s"), Keep(3)]


def test_the_trace_form_round_trips_and_stores_each_text_once():
    patches: list = []
    index: dict = {}
    items = [Replace(1, code="c1"), Replace(2, code="c1"), Keep(3), Keep(4), Synthetic("s", "r"), Keep(6)]
    first = encode_view(items, patches, index)
    second = encode_view(items, patches, index)
    assert first == second == [{"turn": 1, "patch": 0}, {"turn": 2, "patch": 0}, {"keep": [3, 4]},
                               {"patch": 1}, {"keep": [6, 6]}]
    assert len(patches) == 2
    assert decode_view(first, patches) == [Replace(1, code="c1"), Replace(2, code="c1"), Keep(3),
                                           Keep(4), Synthetic("s", "r", "", ""), Keep(6)]


def test_token_budget_compacts_then_drops_by_blocks_and_never_drops_on_extract():
    turns = [Turn(i, "", "c", "o") for i in range(1, 7)]

    def measure(items):   # 10 per whole iteration, 1 per compacted one
        return sum(10 if isinstance(i, Keep) else 1 for i in items)

    policy = TokenBudget(30, keep=1, block=2)
    assert [type(i).__name__ for i in policy.view(turns, _call(measure=measure))] == (
        ["Replace"] * 4 + ["Keep"] * 2)
    tight = TokenBudget(22, keep=1, block=2).view(turns, _call(measure=measure))
    assert [i.iteration for i in tight] == [3, 4, 5, 6] and isinstance(tight[0], Replace)
    extract = TokenBudget(1, keep=1, block=2).view(turns, _call("extract", False, measure))
    assert [i.iteration for i in extract] == [1, 2, 3, 4, 5, 6]


# ---- end to end: what was sent, and what the export rebuilds ---------------------------------


@pytest.mark.parametrize("adapter", ["json", "chat"])
def test_a_compacted_history_is_sent_recorded_and_rebuilt_byte_for_byte(tmp_path, adapter):
    task = lambda: _Plain(interpreter=ScriptedInterpreter([f"out {i}" for i in range(1, 6)]),
                  history_policy=KeepLatest(keep=1, block=2))
    events, requests = _run(tmp_path, task, iterations=5, adapter=adapter)

    # Iteration 4 (3 finished) is the first call shown compacted iterations: 1 and 2.
    assert not any("code hidden" in json.dumps(r) for r in requests[:3])
    assert "# iteration 2: code hidden (2 lines). read_iteration(2) returns it." in json.dumps(requests[3])
    assert "iteration 3: code hidden" not in json.dumps(requests[3])
    # The extract call is compacted too, and its notes offer no recall.
    extract_user = requests[5][-1]["content"]
    assert "# iteration 4: code hidden (2 lines).\n```" in extract_user
    assert "read_iteration(" not in extract_user

    steps = [e["payload"] for e in events if e["type"] == EVENT_MAIN_STEP]
    assert "view" not in steps[2] and steps[3]["view"][0] == {"turn": 1, "patch": 0}
    assert steps[3]["turns_finished"] == 3 and steps[3]["history_len"] == 3
    setup = next(e for e in events if e["type"] == EVENT_RLM_SETUP)["payload"]
    assert setup["history_view"]["name"] == "keep_latest"
    assert setup["history_view"]["params"] == {"keep": 1, "block": 2}
    assert "read_iteration" in [t["name"] for t in setup["tools"]]
    records = _assert_parity(events, requests)
    assert [r["kind"] for r in records] == ["action"] * 5 + ["extract"]


class _DropAndSummarise(HistoryPolicy):
    name = "drop_and_summarise"

    def view(self, turns, call):
        if call.role != "action" or len(turns) < 3:
            return [Keep(t.iteration) for t in turns]
        return [Synthetic("summary", "earlier work", "", f"{len(turns) - 1} iterations done"),
                Keep(turns[-1].iteration)]


def test_dropped_iterations_and_a_synthetic_event_are_rebuilt_and_still_readable(tmp_path):
    read = []
    steps = ["a", "b", "c", lambda tools, v: read.append(tools["read_iteration"](n=1)) or "read"]
    task = lambda: _Plain(interpreter=ScriptedInterpreter(steps), history_policy=_DropAndSummarise())
    events, requests = _run(tmp_path, task, iterations=4)

    assert "2 iterations done" in json.dumps(requests[3])
    assert "step 1" not in json.dumps(requests[3])
    # Iteration 1 was dropped from that call's view, and the tool still returns it in full.
    assert read == ["Iteration 1\nReasoning: step 1\nCode:\nprint(1)\nprint('x' * 1)\nOutput:\na"]
    _assert_parity(events, requests)


class _Noted(_Plain):
    def turn_note(self, call, turns):
        return "the previous planner already fetched the page" if call.iteration == 2 else None


def test_a_turn_note_reaches_only_its_own_call_and_is_rebuilt(tmp_path):
    task = lambda: _Noted(interpreter=ScriptedInterpreter(["a", "b", "c"]))
    events, requests = _run(tmp_path, task, iterations=3)

    hits = [i for i, r in enumerate(requests) if "already fetched the page" in json.dumps(r)]
    assert hits == [1]
    steps = [e["payload"] for e in events if e["type"] == EVENT_MAIN_STEP]
    assert steps[1]["turn_note"] == "the previous planner already fetched the page"
    assert "turn_note" not in steps[0] and "turn_note" not in steps[2]
    # No policy: no recall tool, no view.
    setup = next(e for e in events if e["type"] == EVENT_RLM_SETUP)["payload"]
    assert "read_iteration" not in [t["name"] for t in setup["tools"]]
    _assert_parity(events, requests)


def test_a_turn_note_changes_the_system_message_of_its_call(tmp_path):
    """The note's field is declared in the signature, which the system message lists, so a call
    with a note and a call without one start differently and do not share a cached prefix."""
    task = lambda: _Noted(interpreter=ScriptedInterpreter(["a", "b", "c"]))
    _, requests = _run(tmp_path, task, iterations=3)

    system = [r[0] for r in requests[:3]]
    assert all(m["role"] == "system" for m in system)
    assert system[0] == system[2]
    assert system[1] != system[0]
    assert "turn_note" in system[1]["content"] and "turn_note" not in system[0]["content"]


def test_token_budget_measures_the_whole_request_it_sends(tmp_path):
    seen = []

    class _Watching(TokenBudget):
        def view(self, turns, call):
            items = super().view(turns, call)
            seen.append(call.measure(items))
            return items

    task = lambda: _Plain(interpreter=ScriptedInterpreter(["o" * 400] * 4),
                  history_policy=_Watching(1600, keep=1, block=1))
    events, requests = _run(tmp_path, task, iterations=4)

    from rlm_harness.history_view import estimate_tokens

    # The estimate is of the request really sent, system message included.
    assert seen[:4] == [estimate_tokens(r) for r in requests[:4]]
    assert all(n <= 1600 for n in seen[:4])
    # Iteration 4 shown in full would not fit, so the oldest were compacted to make it fit.
    assert "iteration 1: output hidden (400 chars)" in json.dumps(requests[3])
    _assert_parity(events, requests)


class _Broken(HistoryPolicy):
    name = "broken"

    def view(self, turns, call):
        if len(turns) == 2:
            raise RuntimeError("no")
        return [Keep(t.iteration) for t in turns]


def test_a_policy_that_raises_ends_the_run_once_and_is_recorded(tmp_path):
    task = lambda: _Plain(interpreter=ScriptedInterpreter(["a", "b", "c", "d"]), history_policy=_Broken())
    with pytest.raises(HistoryViewError, match="iteration 3.*RuntimeError: no"):
        _run(tmp_path, task, iterations=4)
    events = load_events(str(tmp_path / "t.jsonl"))
    errors = [e["payload"] for e in events if e["type"] == EVENT_VIEW_ERROR]
    assert errors == [{"hook": "policy", "policy": "broken", "version": "1", "role": "action",
                       "iteration": 3, "error": "RuntimeError: no"}]   # one attempt: no retry


def test_an_identity_view_records_nothing_and_an_extract_drop_is_refused(tmp_path):
    class _ExtractDrop(HistoryPolicy):
        def view(self, turns, call):
            return [Keep(t.iteration) for t in turns][1:] if call.role == "extract" else [
                Keep(t.iteration) for t in turns]

    task = lambda: _Plain(interpreter=ScriptedInterpreter(["a", "b"]), history_policy=_ExtractDrop())
    with pytest.raises(HistoryViewError, match="extract call must show every iteration"):
        _run(tmp_path, task, iterations=2)


def test_a_task_input_named_turn_note_is_refused_when_notes_are_declared(tmp_path):
    class _Clash(_Noted):
        signature = "turn_note: str -> answer: str"

    with pytest.raises(ValueError, match="turn_note"):
        _run(tmp_path, lambda: _Clash(interpreter=ScriptedInterpreter([])), iterations=1)


def test_the_extract_event_records_its_view(tmp_path):
    task = lambda: _Plain(interpreter=ScriptedInterpreter(["a", "b", "c"]),
                  history_policy=KeepLatest(keep=1))
    events, _ = _run(tmp_path, task, iterations=3)
    setup = next(e for e in events if e["type"] == EVENT_RLM_SETUP)["payload"]
    extract = next(e for e in events if e["type"] == EVENT_EXTRACT)["payload"]
    items = decode_view(extract["view"], setup["history_view"]["patches"])
    assert [type(i).__name__ for i in items] == ["Replace", "Replace", "Keep"]
    assert items[0].code == "# iteration 1: code hidden (2 lines)."
    assert extract["turns_finished"] == 3


class _BadNote(_Plain):
    def turn_note(self, call, turns):
        return 7 if call.iteration == 2 else None


def test_a_turn_note_that_fails_ends_the_run_once_and_is_recorded(tmp_path):
    task = lambda: _BadNote(interpreter=ScriptedInterpreter(["a", "b", "c"]))
    with pytest.raises(HistoryViewError, match="turn_note failed on the action call for iteration 2"):
        _run(tmp_path, task, iterations=3)
    events = load_events(str(tmp_path / "t.jsonl"))
    errors = [e["payload"] for e in events if e["type"] == EVENT_VIEW_ERROR]
    assert len(errors) == 1 and errors[0]["hook"] == "turn_note" and errors[0]["policy"] is None


class _Summarising(HistoryPolicy):
    """Summarises with a dspy module of its own, inside the planner call it shapes."""

    name = "summarising"

    def view(self, turns, call):
        if call.role != "action" or len(turns) < 2:
            return [Keep(t.iteration) for t in turns]
        summary = dspy.Predict("notes -> summary")(notes="...").summary
        return [Synthetic("summary", "", "", summary), Keep(turns[-1].iteration)]


class _NotedSummary(_Plain):
    def turn_note(self, call, turns):
        return "keep going" if call.iteration == 3 else None


def test_a_policy_that_calls_its_own_lm_leaves_the_planner_call_recorded(tmp_path):
    """The policy's own module call runs inside the planner call's capture window; its format and
    its reply must not replace the planner's, or the call drops out of the export."""
    from dspy.utils.dummies import DummyLM

    summariser = DummyLM([{"summary": "it went well"}] * 5)

    class _OwnLM(_Summarising):
        def view(self, turns, call):
            with dspy.context(lm=summariser, adapter=dspy.ChatAdapter()):
                return super().view(turns, call)

    task = lambda: _NotedSummary(interpreter=ScriptedInterpreter(["a", "b", "c", "d"]),
                                 history_policy=_OwnLM())
    events, sent = _run(tmp_path, task, iterations=4)
    # The caller's own callbacks still see the policy's LM call; the planner's are the rest.
    requests = [r for r in sent if "`notes`" not in r[0]["content"]]
    assert len(sent) - len(requests) == 2
    assert "it went well" in json.dumps(requests[2])
    assert "keep going" in json.dumps(requests[2])   # a synthetic event and a note on one call
    records = _assert_parity(events, requests)
    assert len(records) == 5


def test_counterfactual_extracts_skip_a_run_under_a_history_policy(tmp_path):
    from rlm_harness.dataset import export_counterfactual_extracts
    from rlm_harness.testing import submit

    fmt = dspy.JSONAdapter()
    lm = scripted_lm([*_turns(3), {"reasoning": "done", "code": "SUBMIT(answer='x')"}], adapter=fmt)
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           max_iterations=5, max_retries=1), main_lm=lm, sub_lm=lm)
    task = _Plain(interpreter=ScriptedInterpreter(["a", "b", "c", submit({"answer": "x"})]),
                  history_policy=KeepLatest(keep=1))
    path = str(tmp_path / "t.jsonl")
    with TraceRecorder(path, run_id="r"):
        asyncio.run(task.arun(document="d"))
    assert export_counterfactual_extracts(group_by_run(load_events(path)), cut_back=(0, 1)) == []


# ---- earlier turns carry no variables_info (2.4.0) ------------------------------------------

_VARS = "[[ ## variables_info ## ]]"


def _vars_per_call(requests):
    return [json.dumps(r).count(_VARS) for r in requests]


@pytest.mark.parametrize("policy", [None, KeepLatest(keep=1, block=1)], ids=["no_policy", "keep_latest"])
def test_earlier_turns_carry_no_variables_info_so_a_request_stops_growing_by_them(tmp_path, policy):
    """dspy 3.5 gives every earlier turn the variables_info its step was shown, so each step's
    request grew by the variable previews again, under a history policy too. Every action call now
    carries them as often as the first call does, on its own step only, and still renders exactly."""
    task = lambda: _Plain(interpreter=ScriptedInterpreter(["o"] * 6), history_policy=policy)
    events, requests = _run(tmp_path, task, iterations=6)

    action = requests[:6]
    counts = _vars_per_call(action)
    assert counts[0] >= 1
    assert counts == [counts[0]] * 6
    # Each earlier turn is still replayed under its own iteration label.
    assert "1/6" in json.dumps(action[5])
    _assert_parity(events, requests)


def test_rlm_setup_records_what_an_earlier_turn_carries(tmp_path):
    events, _ = _run(tmp_path, lambda: _Plain(interpreter=ScriptedInterpreter(["o"] * 2)), iterations=2)
    setup = next(e for e in events if e["type"] == EVENT_RLM_SETUP)["payload"]
    assert setup["history_inputs"] == ["iteration"]


@pytest.mark.parametrize("policy", [None, KeepLatest(keep=1, block=1)], ids=["no_policy", "keep_latest"])
def test_a_trace_without_history_inputs_renders_the_variables_info_it_was_sent(tmp_path, policy):
    """A trace recorded before 2.4.0 has no `history_inputs`: each of its earlier turns was sent
    with its variables_info, so the render puts them back rather than rendering the new layout."""
    task = lambda: _Plain(interpreter=ScriptedInterpreter(["o"] * 4), history_policy=policy)
    events, requests = _run(tmp_path, task, iterations=4)
    for e in events:
        if e["type"] == EVENT_RLM_SETUP:
            del e["payload"]["history_inputs"]

    records = export_sft_turns(group_by_run(events), render="adapter")
    action = [r for r in records if r["kind"] == "action"]
    first = _vars_per_call(requests[:1])[0]
    assert _vars_per_call([r["messages"] for r in action]) == [first + k for k in range(4)]
    # The first call has no history, so it is the same request either way.
    assert action[0]["verified"] is True


@pytest.mark.parametrize("value", ["iteration", ["iteration", 1], {"iteration": True},
                                   ["iteration", "turn_summary"], ["variables_info"], []])
def test_a_malformed_history_inputs_is_a_render_error(value):
    from rlm_harness.prompt_record import RenderError, _history_inputs

    with pytest.raises(RenderError, match="history_inputs"):
        _history_inputs({"history_inputs": value})
    assert _history_inputs({}) == ("variables_info", "iteration")
    assert _history_inputs({"history_inputs": ["iteration"]}) == ("iteration",)


@pytest.mark.parametrize("name", ["trace-2.3.1-no-policy.jsonl", "trace-2.3.1-keep-latest.jsonl"])
def test_a_trace_recorded_by_2_3_1_still_verifies(name):
    """Recorded by rlm-harness 2.3.1 (five action calls and the extract, the second with
    `KeepLatest(keep=1, block=1)`), when every earlier turn still carried its variables_info."""
    import pathlib

    events = load_events(str(pathlib.Path(__file__).parent / "data" / name))
    setup = next(e for e in events if e["type"] == EVENT_RLM_SETUP)["payload"]
    assert "history_inputs" not in setup
    records = export_sft_turns(group_by_run(events), render="adapter")
    assert [r["kind"] for r in records] == ["action"] * 5 + ["extract"]
    assert all(r["verified"] is True for r in records)
    assert _vars_per_call([r["messages"] for r in records[:5]]) == [2, 3, 4, 5, 6]


def test_the_program_compile_task_hands_gepa_sends_what_arun_sends_even_as_a_copy():
    """GEPA rolls out `program.deepcopy()`. The copy must still leave `variables_info` off earlier
    turns, and must run as the copy: with its own `lm` here, which an instance-level `forward`
    copied from the original would bypass by calling the original predictor."""
    from rlm_harness import _dspy_compat

    nothing = scripted_lm([], adapter=dspy.JSONAdapter())
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=4), main_lm=nothing, sub_lm=nothing)
    program = _Plain(interpreter=ScriptedInterpreter(["o"] * 4))._build_rlm()
    assert _dspy_compat.replay_without_history_variables(program)
    assert _dspy_compat.replay_without_history_variables(program), "a second call is a no-op"

    copy = program.deepcopy()
    roles = _dspy_compat.rlm_predictor_roles(copy)
    roles["action"].lm = scripted_lm(_turns(4), adapter=dspy.JSONAdapter())
    roles["extract"].lm = scripted_lm([{"answer": "42"}], adapter=dspy.JSONAdapter())
    sent = _Sent()
    with dspy.context(callbacks=[sent]):
        asyncio.run(copy.acall(document="hello world"))

    counts = _vars_per_call(sent.requests[:4])
    assert counts == [counts[0]] * 4
    assert type(roles["action"]).__name__ == "Predict"


def test_a_trace_in_a_later_kits_history_layout_is_skipped_by_name_not_rendered_wrong(tmp_path, caplog):
    """An older kit renders a 2.4.0 trace in its own layout without a word, and most calls come out
    unverified. From 2.4.0 a layout this version cannot rebuild is skipped and counted instead, and
    the other runs of the corpus still export."""
    events, _ = _run(tmp_path, lambda: _Plain(interpreter=ScriptedInterpreter(["o"] * 3)), iterations=3)
    later = json.loads(json.dumps(events))
    for e in later:
        e["run_id"] = "later"
        if e["type"] == EVENT_RLM_SETUP:
            e["payload"]["history_inputs"] = ["iteration", "turn_summary"]

    runs = {**group_by_run(events), **group_by_run(later)}
    with caplog.at_level("WARNING", logger="rlm_harness.dataset"):
        records = export_sft_turns(runs, render="adapter")
    assert {r["run_id"] for r in records} == {"r"}
    assert all(r["verified"] is True for r in records)
    assert "skipped 4 call(s) recorded by a later rlm-harness" in caplog.text


def test_arun_refuses_a_callers_history(tmp_path):
    """dspy puts a caller's `history=` before the run's own iterations, and the trace does not
    record it, so none of such a run's requests could be re-rendered. `arun` refuses it, as it
    refuses `history_processor`, and says to pass an earlier conversation as an input field."""
    from dspy.primitives.repl_types import REPLEntry, build_repl_event

    lm = scripted_lm(_turns(1), adapter=dspy.JSONAdapter())
    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                           adapter="json", max_iterations=1, max_retries=1), main_lm=lm, sub_lm=lm)
    prior = dspy.History(messages=[build_repl_event(
        {"variables_info": [], "iteration": "1/1"}, REPLEntry(reasoning="r", code="c", output="o"))])
    path = tmp_path / "t.jsonl"
    with TraceRecorder(str(path), run_id="r"), pytest.raises(ValueError, match="'history'.*input field"):
        asyncio.run(_Plain(interpreter=ScriptedInterpreter(["o"])).arun(
            document="hello world", history=prior))
    # Refused before anything runs: no planner call, nothing recorded for the run.
    events = load_events(str(path)) if path.exists() else []
    assert not [e for e in events if e["type"] in (EVENT_MAIN_STEP, EVENT_RLM_SETUP)]


def test_compile_task_refuses_a_history_in_an_examples_inputs():
    """GEPA calls the program with each example's inputs, which dspy reads `history` out of, so
    `compile_task` refuses it as `arun` does, before any rollout."""
    from rlm_harness import optimize

    rt.configure(RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False))
    example = dspy.Example(document="d", history="h", answer="a").with_inputs("document", "history")
    with pytest.raises(ValueError, match="'history'.*input field"):
        optimize.compile_task(_Plain(interpreter=ScriptedInterpreter([])), [example],
                              lambda *a, **k: 1.0, reflection_lm=object())
