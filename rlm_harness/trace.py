"""Unified, replayable trajectory recording.

Two sources must be merged to get a complete picture of an RLM-as-harness run:

1. The main LM's REPL trajectory, which ``dspy.RLM`` already returns on the
   ``Prediction`` object as ``trajectory`` (a list of ``{reasoning, code,
   output}`` dicts) plus ``final_reasoning``.
2. The intercepted sub-LM pipeline and any LM-decided tool calls, which live
   *inside* the intercepted ``sub_lm`` / tool wrappers and are therefore invisible
   to the RLM trajectory. These are exactly the steps most valuable for Agentic RL.

``TraceRecorder`` collects both into a single append-only JSONL event stream,
keyed by ``run_id`` + a monotonically increasing ``step_id``. The active recorder
is published via a ``contextvar`` so the intercepted ``sub_lm`` and tools find it without
threading it through every call. An optional Langfuse sink mirrors events for
observability; the JSONL is the source of truth for the RL dataset (it must not
depend on Langfuse's export format).

This module is dependency-light: stdlib ``json`` only. No dspy import.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar, Token
from typing import Any, Self

#: The wire-format version. **v2 since 1.17.0; v1 for every release before it.** The ONE
#: difference: a `run_end.payload.usage` call entry no longer carries an `api_rounds` key. It moved
#: to its own event (:data:`EVENT_API_ROUNDS`, which has the mechanism that forced it). Nothing
#: else was removed, renamed or re-typed, so a reader of any other field changes nothing.
#:
#: Why a bump rather than a quiet removal inside v1: the key shipped in 1.11.0 as an ANNOUNCED
#: field that the kit set itself, so v1's additive-only rule covered it, and taking it out is a
#: break however forced the mechanism was. `docs/CONVENTIONS.md` settles what that costs: "a break
#: there is a `v2` migration, not a SemVer major on its own", which is why this lands in a minor
#: release.
#:
#: The kit never reads this string back. It is written here and validated nowhere, so a v1 corpus
#: loads through `load_events` and every exporter unchanged (pinned in `tests/test_trace.py` and
#: `tests/test_contract.py` by hand-built v1 events, which are deliberately NOT swept to v2). A
#: consumer that does validate it should accept both. For "which kit wrote this file", the field
#: is `run_start.payload.rlm_harness`, not this one.
SCHEMA = "rlm-harness/trace/v2"

# Event types written to the stream.
EVENT_RUN_START = "run_start"
EVENT_MAIN_STEP = "main_step"
#: An optimizer's text was loaded over the shipped instructions for this run (1.19.0). Recorded
#: because every later reading of the trace is otherwise on a false premise: the prompt the model
#: saw was not the one this version of the kit ships, and nothing else in the file would say so.
EVENT_COMPILED_INSTRUCTIONS = "compiled_instructions"
EVENT_SUB_CALL = "sub_call"
EVENT_TOOL_CALL = "tool_call"
EVENT_FINAL = "final"
EVENT_RESULT = "result"
EVENT_RUN_END = "run_end"
#: One LM call's provider-reported per-iteration breakdown, recorded LIVE. Additive in v1 (1.17.0).
#: It carries what `run_end.payload.usage[...]["api_rounds"]` carried until 1.16.0, and the move was
#: forced rather than chosen: an engine-based LM's usage reaches dspy's tracker through
#: `dspy.clients.call_result.usage_dict`, which REBUILDS a fixed key set off the typed `lm15.Usage`
#: and passes nothing else through, so the breakdown cannot ride along. Nor could the kit
#: put it back beside the right entry afterwards: a tracker entry carries no per-call identity, so
#: only position could match it, and position is unsound once dspy owns retries and
#: `llm_query_batched` fans calls across threads. As its own event it needs no correlation, and
#: `step_id` answers the question the field exists for ("the LAST breakdown") on its own.
#:
#: **The old location is gone, and THAT half is a removal, not an addition.** The key shipped in
#: 1.11.0 and the kit owned it (it set `api_rounds` on its own usage object), so v1's additive-only
#: rule covered it, and the new event alone is the additive half. The removal is what bumped
#: :data:`SCHEMA` to `rlm-harness/trace/v2` in this same release, which is the migration the
#: additive-only rule asks for instead of a removal carried quietly inside v1. A reader that used
#: the key takes the last `api_rounds` event instead; its `rounds` payload is identical to what the
#: key held, which is why the nesting was kept.
#:
#: **Ordering caveat.** The breakdown is recorded DURING the call, so its `step_id` precedes the
#: `main_step` or `sub_call` for that same call rather than following it. "Take the last one" is
#: unaffected, which is the question this answers; attaching a breakdown to one specific call by
#: adjacency is not available, and was not available from the usage entry either.
EVENT_API_ROUNDS = "api_rounds"
#: What the planner's calls were shown, once per recorded trajectory, before its `main_step` events
#: (1.25.0, additive in v2). It holds what every call shares: the adapter, the dspy version, the
#: budgets read back from the built program, `variables_info` as passed to the model, the task's input
#: and output fields, `inputs_sha256`, the LM settings (`lm`), the documented tools, and both
#: predictors' signatures with the instructions they used. The guide's "Re-rendering what the model
#: was sent" lists every field. Absent when nothing was captured: no recorder, a dspy whose predictors
#: the kit cannot find, a capture error the kit logged, or a trace written before 1.25.0. Its absence
#: does not mean the model was shown nothing.
EVENT_RLM_SETUP = "rlm_setup"
#: dspy's `extract` fallback ran: the one extra call, when the iteration budget is spent, that asks
#: the model for the task's output fields (1.25.0, additive in v2). Written after the trajectory's
#: last `main_step` and before `final`, with a `main_step`'s per-call fields except `iteration`, plus
#: `outputs`, the parsed output fields as JSON in signature order. `final.payload.extract` says
#: whether the fallback ran, so this event's absence only means something beside it.
EVENT_EXTRACT = "extract"
#: The task's history policy or turn note raised, or the policy returned a view the kit cannot send
#: (2.1.0, additive in v2). Written when it happens, before the run ends with `HistoryViewError`:
#: `hook` (`policy` or `turn_note`), `policy`, `version`, `role`, `iteration` (the action call's
#: number, `None` on extract) and `error`. The run is not retried.
EVENT_VIEW_ERROR = "view_error"
#: Something other than the model changed, repaired, judged or rejected what a run produced, or
#: decided to (2.2.0, additive in v2). Written by :func:`record_correction`: `actor`, `kind`,
#: `reason`, `applied`, `scope` (`turn`, `attempt`, `run` or `artifact`), and the location the kit
#: resolved for it (`attempt`, `role`, `call_key`) or the caller's `artifact`. Never a copy of what
#: was corrected. `rlm_harness.provenance.run_corrections` reads it.
EVENT_CORRECTION = "correction"
#: An actor finished, or began, checking a scope for corrections (2.2.0, additive in v2). Written by
#: :func:`record_correction_check`, so "checked, nothing to correct" differs from "never checked".
EVENT_CORRECTION_CHECK = "correction_check"
#: One finished iteration, written LIVE when the next predictor call of its attempt starts (2.5.0,
#: additive in v2): `attempt`, `turn` (0-based, as on `main_step`), `call_key` (the planner call
#: whose code ran), `output_sha256`, `output_chars`, `output_head` (the first
#: :data:`TURN_OUTPUT_HEAD_CHARS` characters) and `code_sha256`. A progress signal, never the
#: record: it holds no full text, a retried attempt keeps its own, and an iteration with no later
#: call in its attempt (usually a SUBMIT) has none. `main_step` is the record of an iteration.
EVENT_TURN_OUTPUT = "turn_output"
#: How much of an iteration's output :data:`EVENT_TURN_OUTPUT` carries as `output_head`.
TURN_OUTPUT_HEAD_CHARS = 200

#: Written on every `run_start` from 2.2.0: this kit records `correction` events and the per-call
#: `call_key` they are matched on. A trace without it predates both, so its provenance is unknown,
#: never clean.
PROVENANCE_VERSION = 1

#: Where a correction can point. `turn` is one planner call and the REPL execution of its code,
#: `attempt` one `run_with_retry` attempt, `run` the whole run, `artifact` something the application
#: produced from the run, named by the caller.
CORRECTION_SCOPES = ("turn", "attempt", "run", "artifact")

_active: ContextVar[TraceRecorder | None] = ContextVar("rlm_harness_recorder", default=None)


class _CallPosition:
    """Which attempt, and which planner call within it, the current code runs under.

    One object per attempt, put in :data:`_position` by ``RLMTask.arun`` and updated in place by the
    step capture when each predictor call starts. A planner call's REPL execution runs after the call
    returns and before the next one starts, so the position still names that call while its code
    runs. Updated in place rather than re-set, so a context copied earlier (dspy's sub-LM worker
    threads) sees the call that is current when it records. The variable is reset when the attempt
    ends, so nothing recorded after the run returns is pinned to its last call.
    """

    __slots__ = ("attempt", "call_key", "role")

    def __init__(self, attempt: int) -> None:
        self.attempt = attempt
        self.role: str | None = None
        self.call_key: str | None = None


_position: ContextVar[_CallPosition | None] = ContextVar("rlm_harness_call_position", default=None)


def current_recorder() -> TraceRecorder | None:
    """Return the recorder active in the current context, or ``None``."""
    return _active.get()


_tool_started: ContextVar[tuple[str, float] | None] = ContextVar(
    "rlm_harness_tool_started", default=None
)

# ONE clock, named once, because the two ends of this measurement live in different functions.
# `perf_counter` and `monotonic` happen to share an epoch on macOS and Linux (both `CLOCK_MONOTONIC`
# / `mach_absolute_time`), so publishing with one and subtracting with the other is invisible here
# and meaningless on Windows, where they are QPC and GetTickCount64. `pyproject.toml` advertises
# `Operating System :: OS Independent`, so the pairing is made structural rather than tested for.
_tool_clock = time.perf_counter


def _ensure_tool_timing(tool: Any) -> Any:
    """Wrap ``tool`` so :func:`record_tool_call` can fill ``duration_s`` without being asked.

    **Why this is not each tool's job.** ``duration_s`` used to exist only where its author
    remembered to measure: six of the kit's own tool sources did, and the filesystem and knowledge tools
    (27 ``record_tool_call`` sites) did not, so ``metrics.compute_tool_waste``'s ``*_seconds`` read
    ``None`` for them everywhere. That is the same shape as the ``sub_call`` event before 1.7.0: a
    field that depends on every author remembering is missing for someone, and `None` then reads as
    "nothing measured" when the truth is "nobody wired it". A consumer could not fix it either:
    one whose tools are pure delegation to these factories has no seam of its own, and wrapping the
    callable to add a duration would emit a SECOND ``tool_call`` and double every count derived
    from it.

    So the timing is applied once, at ``RLMTask._build_rlm``, to whatever the task hands the model,
    the kit's tools and the consumer's alike. **This wrapper never calls ``record_tool_call``**;
    it only publishes a start time, which is what keeps it from double-recording.

    Three properties it must keep:

    * **A ``ContextVar``, not a module global.** Two ``RLMTask``s driven from two threads each own
      an interpreter and can call tools concurrently; a global start time would interleave. A
      context variable is per-thread by construction. (Within ONE interpreter they cannot: dspy's
      ``PythonInterpreter`` raises if touched from a second thread, and the container kind is
      serialised by its own request/response loop.)
    * **Token-based reset**, matching ``recorder_scope`` and ``TraceRecorder.__enter__``. A tool
      that calls another traced tool must restore the OUTER start on the way out, not clear it.
    * **``functools.wraps``**, and applied AFTER the factory has stamped ``__name__``. dspy builds
      the sandbox proxy from ``inspect.signature(tool.func)`` and its ``Tool`` metadata from
      ``typing.get_type_hints``; both follow ``__wrapped__``, the latter to reach the original
      module's globals, which matters because every ``tools/*.py`` uses
      ``from __future__ import annotations``, so the annotations ``wraps`` copies are STRINGS that
      only resolve there.

    One capability this costs, latent rather than observed: a wrapped module-level tool stops being
    PICKLABLE. ``wraps`` copies ``__qualname__``, so ``pickle``'s ``save_global`` identity check
    finds the wrapper is not the object that name resolves to. ``deepcopy`` still works and nothing
    in the kit pickles a tool today -- dspy fans out on threads, not processes -- but a consumer
    that did could pickle one before 1.8.3.
    """
    # Only a plain function or a bound method is wrappable. `mcp._make_tool` returns a `dspy.Tool` -- a pydantic
    # model with no `__name__` -- and `functools.wraps` then leaves the wrapper called `timed` while
    # copying the model's field dict onto it: TWO MCP tools abort the whole task with "Duplicate
    # tool name 'timed'", and ONE registers as `timed` with its args collapsed to `{"kwargs": {}}`,
    # the exact `**kwargs` proxy bug `assert_repl_safe` exists to prevent (which cannot see it here,
    # because it reads the pydantic fields `wraps` copied over). Everything skipped either records
    # its own duration already (MCP does) or is not a shape this can time. A coroutine function is
    # skipped too: dspy branches on `inspect.iscoroutinefunction(tool.func)`, which does NOT follow
    # `__wrapped__`, so wrapping one turns a working async tool into "calling __call__ on an async
    # tool". (docs/INVARIANTS.md forbids async tools anyway; this keeps the wrapper from making it worse. An ASYNC
    # GENERATOR function is neither, so it IS wrapped and, like a plain generator function, records
    # nothing -- same forbidden category, same already-documented degradation.)
    if not (inspect.isfunction(tool) or inspect.ismethod(tool)):
        return tool
    if inspect.iscoroutinefunction(tool):
        return tool

    name = getattr(tool, "__name__", None)

    @functools.wraps(tool)
    def timed(*args: Any, **kwargs: Any):
        token = _tool_started.set((name, _tool_clock()))
        try:
            return tool(*args, **kwargs)
        finally:
            _tool_started.reset(token)

    # An EXPLICIT mark, read by `_toolname.with_model_facing_description` to decide whether the
    # object it was handed is the kit's to rewrite. Sniffing for `__wrapped__` instead would also
    # match a tool the CONSUMER had already decorated, and rewriting that one's docstring mutates
    # an object they own.
    timed.__rlm_timed__ = True
    return timed


_ERROR_CHAIN_CAP = 5


def _error_chain(exc: BaseException, cap: int = _ERROR_CHAIN_CAP) -> list[str]:
    """The causes BELOW ``exc``, innermost last, rendered with ``short_error``.

    ``_retry.py`` raises ``RLMTaskError(...) from last_error``, so a failed run's real cause is
    chained on the exception object -- and ``repr(exc)``, which is all ``run_end`` recorded until
    1.8.4, drops it. ``RLMTaskError``'s message is deliberately generic, so the trace said only
    that the run failed. Across a nine-consumer fleet that was 15 of 15 recorded failures carrying
    no recoverable cause, on the one artifact that outlives an intermittent failure.

    The outer exception is NOT included: ``payload["error"]`` already holds it, and a second
    rendering of the same object would spend a slot saying nothing new.

    * **``__cause__``, else ``__context__`` unless ``__suppress_context__``.** What sets
      ``__context__`` is raising a NEW exception inside an ``except`` without ``from`` -- a BARE
      ``raise`` re-raises the same object and sets nothing. A ``finally`` or a function called from
      an ``except`` does it too. The kit has 12 bare re-raises and zero new-raises-without-``from``
      (AST-verified), so its own frames only ever carry ``__cause__`` -- but ``last_error`` is
      whatever dspy / litellm / httpx raised, and those do raise new exceptions that way.
    * **The ``seen`` set is what guarantees TERMINATION**, not the cap: ``__context__`` can form a
      cycle, and each frame is visited at most once. The cap then decides how much is KEPT.
    * **Truncation drops the OUTER end.** The innermost frame is the root cause and the reason this
      exists; keeping the outer end would lose it exactly on the deep chains that need it most.
    * Frames are collected before rendering, so a pathological chain costs one ``short_error`` per
      SURVIVING frame rather than per frame walked.
    """
    # Deferred: `_retry` imports pydantic, and this module's docstring promises a stdlib-only
    # top level. Same posture as the `config` and `metrics` imports elsewhere in this file.
    from ._retry import short_error

    frames: list[BaseException] = []
    seen = {id(exc)}
    cur: BaseException = exc
    while True:
        nxt = cur.__cause__
        if nxt is None and not cur.__suppress_context__:
            nxt = cur.__context__
        if nxt is None or id(nxt) in seen:
            break
        seen.add(id(nxt))
        frames.append(nxt)
        cur = nxt
    return [short_error(f) for f in frames[-cap:]]


@contextlib.contextmanager
def recorder_scope(recorder: TraceRecorder | None) -> Iterator[None]:
    """Make ``recorder`` the active recorder for the CURRENT context (thread), restoring on exit.

    A ``ContextVar`` is NOT inherited by a thread a ``ThreadPoolExecutor`` spawns unless the caller
    copies the context across, and re-establishing the recorder per call inside the worker is what
    makes the binding independent of whether it does. **dspy does copy it**:
    ``llm_query_batched`` submits with ``contextvars.copy_context().run``, so its workers DO see the
    recorder today, which is why a batched escalation's usage reaches the trace (CHANGELOG 1.13.0).
    What this still buys is the case with no copying at all: ``tools/_async.py``'s ``run_isolated``
    always runs its coroutine on a dedicated bare thread, and a dspy that stopped copying would
    silently under-count the lifeline again. Used by the per-run sub-LM binding in
    ``rlm_harness.sub_lm`` (kept here because ``_active`` is module-private)."""
    token = _active.set(recorder)
    try:
        yield
    finally:
        _active.reset(token)


#: What produced a model-backed tool's outcome. `ok=False` means THREE different things and they
#: are not interchangeable, see `payload_cause`. Defined HERE, in the lowest layer, because the
#: same four names have to mean the same thing for a live `ModelToolResult` (which re-exports them)
#: and for a recorded payload a dataset/replay reader gets back off disk. Two vocabularies for one
#: distinction is how it gets collapsed again.
CAUSE_OK = "ok"                          # the validator ran and accepted
CAUSE_INVALID = "invalid"                # the validator ran and rejected
CAUSE_ENDPOINT = "endpoint"              # the model call failed after retries; the validator never ran
CAUSE_CIRCUIT_BROKEN = "circuit_broken"  # short-circuited; no model call, no validator
CAUSE_UNKNOWN = "unknown"                # the writer declared no outcome; nothing can be inferred


def payload_cause(payload: dict) -> str:
    """Which of the four outcomes a recorded ``tool_call`` payload is: the read-side mirror of
    :attr:`rlm_harness.tools.ModelToolResult.cause`.

    A consumer reading a trace has only the payload, and ``ok`` alone cannot tell a validator
    rejection from an endpoint failure or a circuit break. Reading it as one thing has shipped in
    four separate consumers, into training labels, a scored rubric criterion, and delivered report
    text: in the worst measured case a run whose validator ran ZERO times was reported as 113
    format-quality failures, and scored against the planner's spec quality for them.

    Reads three keys, in the order that cannot disagree with itself: ``circuit_broken`` (nothing was
    called), then the endpoint string (the model call failed, so nothing was validated), then
    ``ok``. The endpoint string is looked up under BOTH ``endpoint_error`` and ``error`` because the
    consumer convention has used each.

    **A payload with no ``ok`` at all is :data:`CAUSE_UNKNOWN`, the fifth value, added in 1.24.0.**
    It used to be ``CAUSE_INVALID``, because ``payload.get("ok")`` returns ``None`` and ``None`` is
    falsy, so a writer that forgot the field did not produce an unknown: it produced a confident
    wrong answer, counted in ``metrics.compute_run_facts``'s ``tool_declines``. Three kit writers
    had forgotten it, and a consumer measured its own declines at 60 where the truth was 12. The
    writers are fixed and gated, but a consumer writes its own ``record_tool_call`` calls too, and
    this is the only place that can make their version of the omission loud rather than plausible.
    An absent field is not a measurement, which is already why ``metrics`` reports
    ``budget_exhausted`` as ``None`` when the answer is unknown and never as ``False``.

    Reading an OLD corpus therefore moves numbers: a payload that read as a decline now reads as
    unknown, which is the correction, so split a corpus by kit version before comparing any rate
    across one. ``cause`` is NOT read here: the recorded convention is the three fields above, and
    a writer with a ``ModelToolResult`` records its ``ok`` / ``circuit_broken`` / endpoint string
    rather than the derived string.

    **The endpoint keys are tested for PRESENCE, not truthiness**, which is what makes this an actual
    mirror of :attr:`rlm_harness.tools.ModelToolResult.cause` rather than a near-copy that disagrees on
    one case. The write side has always been ``self.endpoint_error is not None``; this side shipped
    as ``payload.get("endpoint_error") or ...``, and the two differ on the EMPTY STRING, which is
    not a corner case but the COMMON one, because the field is filled with ``str(exc)`` and that is
    ``''`` for ``httpx.ConnectTimeout`` / ``ReadTimeout`` / ``ConnectError``, ``TimeoutError``,
    ``OSError`` and ``http.client.RemoteDisconnected``. Under truthiness every one of those fell
    through to ``CAUSE_INVALID``: a dropped connection labelled a content decline, which is exactly
    the misclassification this function exists to prevent. Found by a downstream consumer that
    declined to adopt this function for that reason and pinned the divergence in its own tests.
    """
    if payload.get("circuit_broken"):
        return CAUSE_CIRCUIT_BROKEN
    if payload.get("endpoint_error") is not None or payload.get("error") is not None:
        return CAUSE_ENDPOINT
    if "ok" not in payload:
        return CAUSE_UNKNOWN
    return CAUSE_OK if payload["ok"] else CAUSE_INVALID


def record_tool_call(
    tool: str, *, args: dict | None = None, duration_s: float | None = None, **fields: Any
) -> dict | None:
    """Record a ``tool_call`` event on the active recorder; return it, or ``None``.

    Every tool wrapper otherwise repeats the same three lines: look up the active
    recorder, guard against ``None``, then ``record("tool_call", {...})``, and in
    doing so re-derives by hand the canonical payload shape the replay/dataset
    readers consume (``payload["tool"]`` to match a call, ``payload.get("args")``,
    ``payload.get("result")`` / ``"ok"`` / ``"raw"`` / ``"reasoning"`` / ``"errors"``
    as the outcome). Centralising emission here keeps that format: the replay/RL
    source of truth: owned in ONE place instead of copied across every tool.

    ``args`` (when given) and any extra keyword fields are merged into the payload
    verbatim, so a caller stays free to attach tool-specific fields (``note``,
    ``bytes``, ``results``, ``template_id`` …). No-ops and returns ``None`` when no
    recorder is active, so a tool can call it unconditionally.

    **For a model-backed tool, record the outcome ONCE, AFTER the branch, and record all three
    fields.** ``ok=False`` has three causes (see :func:`payload_cause`) and a reader can only split
    them if the payload carries ``circuit_broken`` and the endpoint string alongside ``ok``. Two
    hazards, both observed in shipped consumers:

    - Recording BEFORE the endpoint check destroys the distinction at write time, and no read-side
      fix can recover it. One consumer emits its delegation event with a bare ``ok=`` and then
      raises on the endpoint error two lines later; 226 events in its corpus are indistinguishable
      between "the harness was unreachable" and "the harness returned nothing usable".
    - Omitting ``ok`` on the endpoint path (recording only ``error=``) is worse than it looks:
      ``payload.get("ok")`` then returns ``None``, which is falsy, so every ``not payload.get("ok")``
      counter downstream silently absorbs infrastructure failures as content declines.

    Passing ``cause=result.cause`` explicitly is the cheapest way to be sure. The derivation is
    then done once, by the code that knows, rather than re-derived by every reader.

    **``duration_s``: how long the tool actually took, in seconds.** An explicit parameter rather
    than one more ``**fields`` entry so the name and the unit are documented in ONE place. Since
    1.8.3 it is also FILLED FOR YOU when you pass none, the call came through a tool a task wrapped
    (:func:`_ensure_tool_timing`), AND the ``tool`` name here matches that wrapped function's
    ``__name__``, so a tool that does not measure is no longer silently unmeasured, while a call
    made INSIDE another tool is not charged that tool's window. Passing your own value still wins, and is worth doing whenever you can scope the
    window more tightly than the whole call: measure with a MONOTONIC clock around the work itself,
    ``time.perf_counter()``, or ``time.monotonic()`` as ``make_command_tool`` already uses:
    never with wall-clock.

    ``0.0`` is a MEASUREMENT and is written as one; only ``None`` means "not measured". That is
    why the fill below tests ``is None`` rather than falsiness: the same distinction
    ``ToolWaste``'s ``*_seconds`` rests on, and the one this release exists to stop losing.

    **PRECONDITION for anything that reads these as an INTERVAL:** the envelope ``ts`` must be the
    END of the window ``duration_s`` measures, because :mod:`rlm_harness.metrics` reconstructs
    ``[ts - duration_s, ts]`` from the pair to stop a nested call being counted twice. Every tool
    here records immediately after its window closes, so the kit satisfies it, but the tighter
    scoping invited above puts it in your hands: work
    done between the window's end and this call shifts the interval later, and enough of it stops
    an outer interval containing its inner one. Note ``record`` stamps ``ts`` inside its own lock,
    so a call contending with the batched sub-LM fan-out is stamped after the wait, not at window
    end.

    Worth the two lines at every call site: without it a trace's only clock is the envelope ``ts``,
    stamped when the event is RECORDED, so the sole way to attribute wall-clock is the gap between
    consecutive events, which charges a whole turn's model generation to that turn's first tool
    call. Every attribution made against this kit's own corpus before 1.6.0 had that error in it.
    """
    recorder = current_recorder()
    if recorder is None:
        return None
    payload: dict[str, Any] = {"tool": tool}
    if args is not None:
        payload["args"] = args
    if duration_s is None:
        # Filled from the task-seam wrapper when the tool did not measure itself; an explicit
        # value always wins, because a tool that times itself scopes the window more precisely
        # than this wrapper can (`make_command_tool` keeps a runner-reported figure alongside).
        #
        # MATCHED ON THE TOOL'S NAME, and that is load-bearing rather than defensive. Only the
        # tools a task hands the model are wrapped, so a COMPOSITE tool -- a consumer's tool that
        # calls a kit tool inside itself -- would otherwise charge the outer tool's whole window to
        # every event recorded beneath it. Measured before the check existed: two zero-cost
        # `read_file` calls inside a 0.25s tool each reported 0.25s, tripling
        # `compute_tool_waste.total_seconds`. That is WORSE than the `None` it replaced -- `None` is
        # an honest unknown, this was a confident wrong answer. On a mismatch we fill nothing,
        # which fails back to that honest unknown.
        started = _tool_started.get()
        if started is not None and started[0] == tool:
            duration_s = _tool_clock() - started[1]
    if duration_s is not None:
        payload["duration_s"] = round(float(duration_s), 6)
    payload.update(fields)
    return recorder.record(EVENT_TOOL_CALL, payload)


_CODE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
#: The largest `detail` a correction may carry, as JSON. Metadata, never a copy of the output.
DETAIL_MAX_CHARS = 2048


def _code(name: str, value: Any) -> str:
    if not isinstance(value, str) or not _CODE.fullmatch(value):
        raise ValueError(f"{name} must be 1 to 64 characters of letters, digits, '_', '.', ':' or "
                         f"'-', not {value!r}")
    return value


def _detail(detail: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if detail is None:
        return None
    if not isinstance(detail, Mapping):
        raise TypeError(f"detail must be a mapping, not {type(detail).__name__}")
    out = dict(detail)
    try:
        text = json.dumps(out, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"detail must be plain JSON values: {exc}") from exc
    if len(text) > DETAIL_MAX_CHARS:
        raise ValueError(f"detail is {len(text)} characters as JSON, more than {DETAIL_MAX_CHARS}: "
                         "record metadata about the correction, not the text it changed")
    return json.loads(text)


def _locate(scope: str | None, artifact: str | None) -> dict[str, Any]:
    """The scope a record gets and the location fields that go with it.

    ``None`` asks for the most specific scope the kit can establish. A requested ``turn`` or
    ``attempt`` the kit cannot establish falls back to what it can, and ``requested_scope`` keeps
    what was asked, so a reader never takes a guess for a location.
    """
    if scope is not None and scope not in CORRECTION_SCOPES:
        raise ValueError(f"scope must be one of {CORRECTION_SCOPES} or None, not {scope!r}")
    if scope == "artifact":
        if not isinstance(artifact, str) or not artifact.strip() or len(artifact) > 200:
            raise ValueError("scope='artifact' needs artifact=, a name of 1 to 200 characters")
        return {"scope": "artifact", "artifact": artifact}
    if artifact is not None:
        raise ValueError("artifact= goes with scope='artifact' only")
    if scope == "run":
        return {"scope": "run"}
    position = _position.get()
    out: dict[str, Any] = {}
    if position is not None and position.call_key is not None and scope in (None, "turn"):
        out = {"scope": "turn", "attempt": position.attempt, "role": position.role,
               "call_key": position.call_key}
    elif position is not None:
        out = {"scope": "attempt", "attempt": position.attempt}
    else:
        out = {"scope": "run"}
    if scope is not None and out["scope"] != scope:
        out["requested_scope"] = scope
    return out


def _writable(recorder: TraceRecorder | None, strict: bool, what: str) -> TraceRecorder | None:
    recorder = recorder if recorder is not None else current_recorder()
    if recorder is None or recorder._fh is None:
        if strict:
            state = "no active recorder" if recorder is None else "the recorder is closed"
            raise RuntimeError(f"{what} was not recorded: {state}")
        return None
    return recorder


def record_correction(
    *,
    actor: str,
    kind: str,
    reason: str,
    applied: bool,
    scope: str | None = None,
    artifact: str | None = None,
    detail: Mapping[str, Any] | None = None,
    recorder: TraceRecorder | None = None,
    strict: bool = False,
) -> dict | None:
    """Record that something other than the model changed, repaired, judged or rejected its output.

    ``actor`` says who (``model``, ``adapter``, ``validator``, ``application``, ``human``), ``kind``
    what sort of correction (``format_repair``, ``content_change``, ``validation_feedback``,
    ``display_normalization``, ``output_rejection``) and ``reason`` the stable code a program filters
    on. All three are open: any code of letters, digits and ``_.:-`` is accepted. ``applied`` is
    ``True`` when a value carried forward (into the next request, the executed code, the returned
    output or the artifact) differs from what the model produced, and ``False`` when nothing the
    model produced was replaced: feedback, a rejection, or a projection that would change a value.

    The location is the kit's, never the caller's guess. With ``scope=None`` a correction recorded
    during a planner call or the REPL execution of its code is ``turn`` scope, carrying that call's
    ``attempt`` and ``call_key``; one recorded elsewhere inside an attempt is ``attempt`` scope, and
    one recorded after the run returned is ``run`` scope. Pass ``scope="artifact"`` with ``artifact=``
    for something the application made from the run, which is never pinned to a turn. A requested
    scope the kit cannot establish is recorded at the scope it can, with ``requested_scope``.

    ``detail`` is optional JSON metadata, at most :data:`DETAIL_MAX_CHARS` characters. Never put the
    corrected text in it; the trace already holds what the model wrote.

    Returns the event, or ``None`` when nothing was written: no active recorder (or ``recorder=``
    given), or a closed one. ``strict=True`` raises ``RuntimeError`` instead. Invalid arguments raise
    ``ValueError`` or ``TypeError`` either way.
    """
    payload: dict[str, Any] = {"actor": _code("actor", actor), "kind": _code("kind", kind),
                               "reason": _code("reason", reason)}
    if not isinstance(applied, bool):
        raise TypeError(f"applied must be a bool, not {type(applied).__name__}")
    payload["applied"] = applied
    payload.update(_locate(scope, artifact))
    details = _detail(detail)
    if details is not None:
        payload["detail"] = details
    target = _writable(recorder, strict, "the correction")
    return None if target is None else target.record(EVENT_CORRECTION, payload)


class SubmitRefusal(ValueError):
    """Refuse a SUBMIT under your own reason code: raise it from a validator on the output model.

    dspy returns a refused SUBMIT to the planner as that turn's output, and the kit records it as a
    ``validator`` / ``validation_feedback`` correction on the planner call that made it. A plain
    error is recorded as ``submit_type_error``; this one is recorded under ``reason``, with
    ``detail`` (small JSON metadata, never the model's values) beside the output field's name.
    The planner reads ``message`` as pydantic words it (``Value error, <message>``).

    ``reason`` and ``detail`` are checked here, so a bad code fails the consumer's own tests rather
    than reaching a trace.
    """

    def __init__(self, message: str, *, reason: str, detail: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.reason = _code("reason", reason)
        self.detail = _detail(detail)

    def __reduce__(self) -> tuple:
        # Exception pickles as `cls(*args)`, which would drop the keyword-only reason.
        return (_rebuild_refusal, (str(self), self.reason, self.detail))


def _rebuild_refusal(message: str, reason: str, detail: dict | None) -> SubmitRefusal:
    return SubmitRefusal(message, reason=reason, detail=detail)


def record_correction_check(
    *,
    actor: str,
    completed: bool,
    scope: str | None = "run",
    artifact: str | None = None,
    detail: Mapping[str, Any] | None = None,
    recorder: TraceRecorder | None = None,
    strict: bool = False,
) -> dict | None:
    """Record that ``actor`` checked a scope for corrections (``completed=True``), or began to.

    Without it a run with no ``correction`` event cannot be told apart from a run nobody checked.
    Record ``completed=False`` when the check starts and ``completed=True`` when it finishes, so an
    interrupted check reads as incomplete; a single ``completed=True`` at the end is enough when an
    interruption does not need telling apart from a missing check. Scope and location resolve as in
    :func:`record_correction`. Returns the event or ``None``, with ``strict`` as there.
    """
    payload: dict[str, Any] = {"actor": _code("actor", actor)}
    if not isinstance(completed, bool):
        raise TypeError(f"completed must be a bool, not {type(completed).__name__}")
    payload["completed"] = completed
    payload.update(_locate(scope, artifact))
    details = _detail(detail)
    if details is not None:
        payload["detail"] = details
    target = _writable(recorder, strict, "the correction check")
    return None if target is None else target.record(EVENT_CORRECTION_CHECK, payload)


class TraceRecorder:
    """Append-only JSONL recorder for one or more runs.

    Use as a context manager so it becomes the active recorder for the duration
    of a run::

        with TraceRecorder("trace.jsonl", run_id="r1") as rec:
            result = await task.arun(...)   # main_step/sub_call/tool_call land here

    ``record_metrics`` (default from ``RLM_TRACE_METRICS``, **OFF**) folds
    :func:`rlm_harness.metrics.compute_run_facts` into the ``run_end`` payload at teardown,
    computed by re-reading this run's own events out of the file just written. Off by default
    because it changes what a trace CONTAINS; `compute_run_facts(events)` is the authority in every
    case and the snapshot is a convenience for a reader that will not call it.
    """

    def __init__(
        self,
        path: str,
        run_id: str,
        *,
        langfuse: Any = None,
        meta: dict | None = None,
        clock=time.time,
        on_event: Callable[[dict], None] | None = None,
        record_metrics: bool | None = None,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self._langfuse = langfuse
        self._meta = meta or {}
        self._clock = clock
        # Optional LIVE observer: every recorded event is also handed to this callback as it happens
        # (best-effort). Lets a consumer stream the trajectory in real time: a streaming UI uses
        # it for tool_calls/sub_calls, which the planner's REPL invokes INSIDE the sandbox (so dspy's
        # on_tool callback never sees them, but the recorder does). Never mutates the persisted trace.
        self._on_event = on_event
        # Opt-in (`record_metrics=True`, or `RLM_TRACE_METRICS=1`; OFF by default): fold
        # `metrics.compute_run_facts` into the `run_end` payload at teardown. Named
        # `record_metrics` rather than `metrics` because that word is already the payload key and
        # the module. Resolved HERE, not at `__exit__`, so the value is fixed for the recorder's
        # life and a mid-run environment change cannot half-apply. `config` owns env PARSING, so
        # "no other module reads os.environ" still holds.
        if record_metrics is None:
            from .config import _env_bool

            record_metrics = _env_bool("RLM_TRACE_METRICS", False)
        self._record_metrics = bool(record_metrics)
        # Staged by the task via note_budgets / note_usage; folded into run_end. Empty means
        # "nothing staged", and the fields are then ABSENT rather than empty -- see __exit__.
        self._budgets: dict = {}
        # Staged the same way and for the same reason as `_budgets`, under its own key because it
        # means something else: `budgets` is generation CAPS, this is the two dspy process defaults
        # the kit turns off. Overloading `budgets` would repeat what 1.12.0 refused for
        # `budgets.thinking`, where a reader's `budgets["main"]["cap"]` assumption was the thing
        # protected. Empty means nothing staged.
        self._dspy_settings: dict = {}
        self._usage: list = []
        # Staged the same way again, for a question no trace could answer before: did this run
        # spend money past a subscription's included limit. See `note_rate_limit`.
        self._rate_limits: list = []
        self._rate_limits_dropped = 0
        self._abs_path: str | None = None
        self._step = 0
        self._token: Token | None = None
        self._fh = None
        # LIVE per-turn timestamps for the main LM's REPL turns. dspy.RLM only exposes its trajectory
        # on the FINAL Prediction, so record_main_trajectory() would otherwise stamp every main_step
        # at finalize time (all identical). A per-turn callback (rlm_harness.task) feeds note_main_step()
        # AS each turn is parsed; record_main_trajectory() then matches by reasoning and backfills the
        # real ts: keeping the full {reasoning,code,output} payload, only correcting the timestamp.
        # Empty (no callback wired, or replay) → record_main_trajectory falls back to clock().
        self._main_ts: list[tuple[Any, float]] = []
        # Sandbox execute() durations, staged by the interpreter wrappers the kit owns and matched
        # onto turns in `record_main_trajectory`. Same lifecycle as `_main_ts`: reset per attempt.
        self._exec_s: list[tuple[Any, float]] = []
        # llm_query_batched fans sub_lm calls across threads; a wrapped sub_lm
        # records a sub_call per thread. Serialise step assignment + the JSONL
        # write so concurrent escalations can't race step_ids or interleave lines
        # (the JSONL is the replay/RL source of truth. It must stay intact).
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> Self:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        # Stashed HERE, where `open()` resolves the relative path: a caller that constructs, then
        # `chdir`s, then enters would otherwise have the teardown re-read aimed at a different file
        # than the one written. PRIVATE: the public `self.path` stays exactly what the caller passed.
        self._abs_path = os.path.abspath(self.path)
        # `errors="backslashreplace"`, not the default STRICT. A LONE SURROGATE anywhere in any
        # payload otherwise raises `UnicodeEncodeError` out of `record()` and LOSES the event --
        # reproduced on shipped code with nothing exotic:
        #
        #     rec.record("main_step", {"code": "x = '/data/caf\udce9'"})   -> UnicodeEncodeError
        #
        # `os.fsdecode`, `bytes.decode(errors="surrogateescape")` and a model completion embedded in
        # a dspy adapter error all produce them. `json.dumps(..., ensure_ascii=False)` passes them
        # through untouched, so the encoder is the only place to catch it. Losing an event is worst
        # on the FAILURE path, where the trace is the only surviving account of what happened.
        #
        # It round-trips: backslashreplace writes the six characters `\udce9`, which JSON then
        # re-reads as that same escape, so `load_events` returns the original string. That is a
        # property this relies on, not a coincidence -- pinned by a test. ONE shape does not
        # round-trip exactly: an ADJACENT high+low surrogate pair is recombined by the JSON reader
        # into the astral character it encodes. Not a regression -- that payload used to raise and
        # lose the event outright -- but the recovered string is the composed form, not the input. Ordinary text is
        # untouched (CJK, emoji, newlines, quotes all verified byte-exact), because the handler
        # fires only on characters that cannot be encoded at all.
        self._fh = open(self.path, "a", encoding="utf-8", errors="backslashreplace")
        self._token = _active.set(self)
        # `rlm_harness` sits BESIDE `meta`, never inside it: `meta` is the caller's namespace
        # (`rubric_to_meta` writes there) and the kit must not squat in it. Deferred import
        # because `trace.py` is imported BY `__init__.py`: at module top this is circular, and
        # by the time a recorder is entered the package is fully imported.
        #
        # Why at all: `schema` is the FORMAT version, which says nothing about which
        # kit wrote the file. A corpus spanning several releases is then un-attributable: you
        # cannot tell a behaviour change from a version change, which is exactly the wall this
        # release's own measurement work hit.
        from . import __version__

        self.record(EVENT_RUN_START, {"meta": self._meta, "rlm_harness": __version__,
                                      "provenance": PROVENANCE_VERSION})
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        payload = {"ok": exc_type is None, "error": repr(exc) if exc else None}
        try:
            if exc is not None:
                # INSIDE this `try`, so the `finally` below still records `run_end`, resets the
                # contextvar and closes the handle even on the one escape `suppress(Exception)`
                # cannot catch: a `BaseException` out of a frame's `__str__`, which `short_error`
                # propagates by design. Placed before the `try` this leaked all three.
                #
                # SUPPRESSED for the reason the metrics snapshot below is: `__exit__` runs during
                # exception propagation, and a subclass whose `__cause__` is a property that RAISES
                # would otherwise replace the run's own exception with a bookkeeping bug.
                with contextlib.suppress(Exception):
                    chain = _error_chain(exc)
                    if chain:                   # absent, never empty: a reader must be able to tell
                        payload["error_chain"] = chain  # "none" from "one we failed to build"
            # Staged by `RLMTask` through `note_budgets` / `note_usage`; absent when nothing
            # staged them, never an empty dict -- a reader must be able to tell "no budgets
            # recorded" from "recorded, and there were none".
            if self._budgets:
                payload["budgets"] = self._budgets
            if self._dspy_settings:
                payload["dspy_settings"] = self._dspy_settings
            if self._usage:
                payload["usage"] = self._usage
            if self._rate_limits:
                payload["rate_limits"] = self._rate_limits
                if self._rate_limits_dropped:
                    payload["rate_limits_dropped"] = self._rate_limits_dropped
            if self._record_metrics:
                # SUPPRESSED and computed into a LOCAL, with `run_end` recorded from the `finally`
                # below. `__exit__` runs during exception propagation: a raise here would both lose
                # the run_end event and REPLACE the run's real exception with a metrics bug. The
                # same posture `sandbox.py` takes for its own observability.
                with contextlib.suppress(Exception):
                    facts = self._snapshot_facts()
                    if facts is not None:
                        payload["metrics"] = facts
        finally:
            try:
                self.record(EVENT_RUN_END, payload)
            finally:
                if self._token is not None:
                    _active.reset(self._token)
                    self._token = None
                if self._fh is not None:
                    self._fh.close()
                    self._fh = None

    def _snapshot_facts(self) -> dict | None:
        """The run's generic facts, computed FROM THE FILE just written, or ``None`` to emit nothing.

        Re-reads rather than accumulating: the recorder retains no events, and computing from the
        file is what makes the snapshot consistent-by-construction with the bytes it sits beside.
        Filtered by ``run_id`` because the handle is opened in append mode and the file may hold
        several runs.

        **Returns ``None``, emitting NOTHING, unless the re-read contains this run's own
        ``run_start``.** ``load_events`` returns ``[]`` for a rotated file, a ``/dev/null`` path, or
        a mismatched id, and `compute_run_facts([])` would then produce ``main_steps: 0`` and the
        rest: indistinguishable from a measured zero, and streamed live to every consumer's
        ``on_event``. An absent event is not a measurement, one layer over. A torn line from a
        concurrent appender raises ``JSONDecodeError`` (a ``ValueError``) and degrades to absent
        too, which is the right direction.

        The ``metrics`` import is function-level and must stay so: `metrics.py` imports THIS module.
        """
        from . import metrics

        events = load_events(self._abs_path or self.path, self.run_id)
        if not any(e.get("type") == EVENT_RUN_START for e in events):
            return None
        return metrics.compute_run_facts(events)

    # -- recording ---------------------------------------------------------

    def record(self, event_type: str, payload: dict, *, ts: float | None = None) -> dict:
        """Append one event and return it. Steps are assigned monotonically.

        ``ts`` overrides the event timestamp; default ``None`` stamps ``clock()`` (now). The override
        exists so ``record_main_trajectory`` can backfill a main_step's LIVE per-turn time (captured
        while the run was in flight) instead of the finalize time it would otherwise get.

        Thread-safe: the step-assignment + file write run under a lock so
        concurrent ``sub_call`` records (e.g. from ``llm_query_batched`` fanning
        the wrapped sub_lm across threads) can't race ``step_id`` or interleave
        JSONL lines. The optional Langfuse mirror runs outside the lock (best
        effort, never blocks the source-of-truth write on the network).
        """
        with self._lock:
            event = {
                "schema": SCHEMA,
                "run_id": self.run_id,
                "step_id": self._step,
                "ts": self._clock() if ts is None else ts,
                "type": event_type,
                "payload": payload,
            }
            self._step += 1
            if self._fh is not None:
                self._fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
                self._fh.flush()
        self._mirror_langfuse(event)
        if self._on_event is not None:
            try:
                self._on_event(event)   # live observer (best-effort, outside the lock)
            except Exception:
                pass
        return event

    # -- live per-turn timing (fed by a dspy parse callback; see rlm_harness.task) -------------

    def begin_main_capture(self) -> None:
        """Reset the live per-turn timestamp buffer at the start of a run attempt.

        ``run_with_retry`` may re-run the RLM; only the FINAL attempt's turns end up in the recorded
        trajectory, so the buffer is cleared per attempt to keep it aligned with what will be recorded.
        """
        with self._lock:
            self._main_ts = []
            self._exec_s = []

    def note_dspy_settings(self, settings: dict) -> None:
        """Stage the dspy process defaults the kit turned off, for `run_end.payload.dspy_settings`.

        Additive: a new optional payload field on an existing event, no new event type and no
        envelope key.

        It exists because "was the cache live for this run" is exactly the question that becomes
        unanswerable once the process is gone, and because the answer is not derivable from the
        config a consumer recorded in `run_start.meta`: an injected LM keeps its own `cache`, and a
        non-kit caller that configured dspy first keeps its own `disable_history`. So this records
        what was READ BACK off the LMs and off dspy's settings, which is the same distinction
        `note_budgets` exists for.

        Plain dicts in; this module stays dspy-free.
        """
        self._dspy_settings = dict(settings)

    def note_budgets(self, budgets: dict) -> None:
        """Stage the generation caps the LMs CARRY, for `run_end.payload.budgets`.

        Not "were applied" -- `_dspy_compat.applied_lm_budget` has the distinction and the one
        shipped LM for which the two differ.

        Pushed in by the task rather than passed to `__init__`, because `run_start` is written by
        `__enter__` -- before the caller's task ever runs -- and the task does not own the recorder.
        And pushed AUTOMATICALLY rather than asked of the consumer: a field that exists only when
        someone remembers to pass it is the `sub_call` failure, which four of nine consumers proved
        they do not remember.

        Plain dicts in; this module stays dspy-free.
        """
        self._budgets = dict(budgets)

    def note_usage(self, usage: list) -> None:
        """Stage PER-ATTEMPT token usage for `run_end.payload.usage`.

        A LIST, one entry per attempt, because `run_with_retry` re-runs the whole trajectory and
        the attempt whose turns reach the trace is NOT always the last one -- `captured["prediction"]`
        is last-writer-wins, so a run whose final attempt RAISES keeps an earlier attempt's turns.
        Scoping usage to "the attempt with the turns" would therefore discard the fatal call's
        usage, which is the one number this exists to capture.
        """
        self._usage = list(usage)

    #: How many rate-limit observations one run keeps. A provider that reports one per call would
    #: otherwise grow the trace without bound on a long run, and the question these answer ("did
    #: this run go into overage, and when") is settled by the first few plus a count of the rest.
    MAX_RATE_LIMITS = 50

    def note_rate_limit(self, info: dict) -> None:
        """Stage one rate-limit observation for `run_end.payload.rate_limits`.

        **What this is for.** A subscription run whose account has usage credits enabled switches
        to paid usage past the included limit with no prompt, and until this existed a trace could
        not say afterwards whether that had happened: the host had no record, so a bill was the
        first notice. These entries are that record.

        It is an OBSERVATION, not a guard. Nothing here stops a run or refuses a call. Reading
        them after the fact is the only thing they do.

        A plain dict, because this module is dspy-free and SDK-free: the caller names the fields,
        and `community.claude_agent_lm` is where an SDK event becomes one. Kept in arrival order, capped at
        :data:`MAX_RATE_LIMITS` with the overflow counted rather than silently dropped, since
        "how many times was this reported" is itself one of the things a reader wants.
        """
        if not info:
            return
        if len(self._rate_limits) >= self.MAX_RATE_LIMITS:
            self._rate_limits_dropped += 1
            return
        self._rate_limits.append(dict(info))

    def record_api_rounds(self, model: Any, rounds: dict) -> dict | None:
        """Record ONE LM call's provider-reported per-iteration breakdown, as it happens.

        ``rounds`` is the already-wrapped ``{"rounds": [...]}`` shape, kept verbatim and kept
        NESTED even though nothing merges these events: the nesting was load-bearing against
        dspy's ``UsageTracker`` until 1.16.0, and keeping it means a reader that already parsed
        ``api_rounds["rounds"]`` out of the usage entry parses this payload unchanged. Entries stay
        in the provider's own vocabulary; see ``community.claude_agent_lm._api_rounds`` for what one is and,
        more importantly, for what it is NOT (not a decomposition of the call's token totals).

        Returns the event, or ``None`` when there is nothing to record. Recorded live rather than
        staged, so the stream's own ``step_id`` orders the breakdowns: that ordering is the whole
        reason this is an event (see :data:`EVENT_API_ROUNDS`), since the question it answers is
        "what did the LAST one say".
        """
        if not rounds:
            return None
        return self.record(EVENT_API_ROUNDS, {"model": str(model), **rounds})

    def note_main_step(self, reasoning: Any, ts: float | None = None) -> None:
        """Buffer that a ROOT planner turn was parsed LIVE at ``ts`` (default: now).

        Matched back to the post-hoc trajectory (by ``reasoning``) in ``record_main_trajectory`` to
        backfill the event ts. Thread-safe (a dspy callback may fire from a worker thread). Never
        touches the JSONL: it only stages a timestamp for later reconciliation.

        **Callers must stage exactly ONE entry per turn.** The match is by ``reasoning``, and a
        model that repeats a reasoning string across turns (a retry loop does) makes any surplus
        entry claimable by the wrong turn. ``task.py:_MainStepTimer`` is the in-kit caller and
        deduplicates dspy's nested parse callbacks for precisely this reason; see its docstring for
        why there were two, and what a -338.7s rendered duration looked like when there were.
        """
        stamp = self._clock() if ts is None else ts
        with self._lock:
            self._main_ts.append((reasoning, stamp))

    def note_exec_duration(self, seconds: float, code: Any = None) -> None:
        """Buffer how long ONE sandbox ``execute()`` took, keyed by the CODE it ran.

        The gap before a ``main_step`` is the single biggest bucket in a real trace, and it mixes
        two things with completely different fixes: the root LM GENERATING the turn, and the
        sandbox EXECUTING it. Nothing in ``trace/v1`` separated them, so "99.8% of wall-clock is
        the root LM turn" was as far as any analysis could get. Measured on a real consumer once
        this existed: **execution is ~1% of a turn's wall-clock**, the rest is generation.

        **What this measures is ``execute()`` WALL-CLOCK, which is not the same as time the sandbox
        spent running Python.** dspy's interpreter dispatches a tool call synchronously from inside
        ``execute()`` (``PythonInterpreter._handle_tool_call``), and ``llm_query`` / the sub-LM are
        injected as tools, so a cell whose code calls one BLOCKS here for the whole round trip:
        host-side network time, a subprocess, another model's generation, and every second of it
        lands in ``exec_duration_s``. There is no hook to subtract it (the same limitation
        ``RLMConfig.sandbox_turn_timeout_s`` carries, and for the same reason). A one-line cell that
        calls one slow tool is therefore indistinguishable here from four minutes of real compute.
        **Read a large outlier as "the turn blocked", not as "the sandbox was busy".** Observed in the
        wild and confirmed: a 235.5s value on a 143-character single-line cell that was
        ``print(llm_query(...))``: the whole of it a sub-LM round trip, with the generated text
        recorded as the turn's ``output``.

        Cross-checking it against the same run's ``tool_call`` / ``sub_call`` events is worth trying
        but **often will not resolve it, and a reader must not take the absence as the field lying**:

        * a ``sub_call`` gives you the escalation but not a duration. It records what was asked
          and answered, not how long it took. **Since 1.7.0 the event is always there**: ``RLMTask``
          wraps a plain ``sub_lm`` for tracing automatically. On a trace written BEFORE 1.7.0 by a
          consumer that never called :func:`~rlm_harness.sub_lm.intercept_sub_lm` itself, there is
          no ``sub_call`` at all and the largest block of time in the run has no event of its own:
          check ``run_start.rlm_harness`` before reading a zero as a measurement.
        * a ``tool_call``'s ``duration_s`` is OPTIONAL and is set only by the tools whose cost is a
          wait outside this process. The local read/grep/edit tools record the call with no duration
          at all, so a slow local tool is invisible here too.

        When neither is available the honest read is "this turn blocked on something unrecorded",
        not a number to reconcile.

        Called by the interpreter wrappers the kit owns (``sandbox.py``'s guarded ``execute`` and
        ``ContainerInterpreter.execute``). An interpreter a caller injects directly is NOT wrapped,
        so its turns carry no ``exec_duration_s`` at all: absent, rather than a wrong zero.

        **Matched by ``code``, never by position.** A turn does NOT always reach the sandbox: dspy
        raises ``SyntaxError`` out of ``_strip_code_fences`` for an explicitly non-Python fence
        (```` ```json ````, ```` ```bash ````) and records that turn from the *unstripped* text
        without calling ``execute()`` at all. Zipping positionally therefore shifts every later
        turn's duration by one and silently drops the last: a confidently WRONG attribution with
        nothing to signal it, which is worse than having no attribution. Matching on the code that
        actually ran makes the skipped turn match nothing, so its key is simply absent. Same
        earliest-unused-at-or-after-the-cursor rule ``note_main_step``'s ``reasoning`` match uses.

        Unlike ``note_main_step`` this stages ONE entry per ``execute()`` call from dspy's strictly
        sequential loop, so the staged list is already 1:1 with the turns that ran and in their
        order: a duplicated code cell is NOT a defect here. The cursor is symmetry plus one real
        if unlikely guard: dspy runs a setup ``execute()`` before the loop, whose staged entry a
        turn with a colliding code string could otherwise claim.

        Thread-safe and never touches the JSONL; like ``note_main_step`` it only stages a value for
        reconciliation in ``record_main_trajectory``.
        """
        with self._lock:
            self._exec_s.append((code, float(seconds)))

    def record_main_trajectory(self, prediction: Any, *, capture: dict | None = None) -> None:
        """Extract the RLM ``Prediction`` trajectory into ``main_step`` events.

        ``capture`` comes from ``task._compose_capture`` as plain dicts, so this module stays
        dspy-free. It adds an :data:`EVENT_RLM_SETUP` before the turns, per-call fields merged into
        each ``main_step`` (``iteration``, ``history_len``, ``messages_sha256``, ``completion``,
        ``usage`` and the rest, listed in the guide's "Re-rendering what the model was sent"), an
        :data:`EVENT_EXTRACT` after the turns when the fallback ran, and ``extract`` and ``outputs`` on
        ``final``. A turn the capture could not be matched to (checked on ``reasoning``) gets none of
        the per-call fields.

        Each turn's ``ts`` is the LIVE time it was parsed (from ``note_main_step``), matched by
        ``reasoning``, so a re-rendered trace reflects when turns actually happened, not when the
        trajectory was flushed. The match consumes the earliest unused live stamp with the same
        reasoning AT OR AFTER the previous match (see the cursor comment below); a turn with no live
        stamp (no callback wired, or replay) falls back to ``clock()``: unchanged from before.
        Payload shape, ``step_id`` and file order are identical either way; only the ts value
        of a main_step improves, which leaves step_id-ordered readers (RL dataset, replay) and the
        ``max(ts)-min(ts)`` elapsed metric untouched.

        **How a reader must order these events**: a downstream consumer got this wrong, so it is
        written down here rather than left to be inferred:

        * ``main_step`` events are emitted in ONE BLOCK once ``aforward()`` has returned, so a
          ``tool_call`` recorded mid-run precedes them in FILE order while being chronologically
          LATER. Measured at 70 of 76 real traces. This is by design, not a defect.
        * ``payload["turn"]`` is AUTHORITATIVE for ordering, and file order among ``main_step``
          events already matches it (72 of 72 traces). **Never sort main_steps by ``ts`` to
          "recover" their order**: that reorders turns.
        * ``ts`` is for placing a turn against the tool calls around it, and nothing else.

        Tolerant of shape drift: a missing/oddly-typed ``trajectory`` is recorded
        as empty rather than raising, so a dspy minor-version change degrades to a
        thinner trace instead of a crash.
        """
        trajectory = getattr(prediction, "trajectory", None) or []
        if not isinstance(trajectory, Iterable) or isinstance(trajectory, (str, bytes)):
            trajectory = []
        with self._lock:
            live = list(self._main_ts)
            execs = list(self._exec_s)
        # Both matches scan FORWARD ONLY, from a cursor parked just past the previous match.
        # The cursor alone is what makes each entry single-use: it only ever advances to `i + 1`
        # after consuming index `i`, and every scan starts AT the cursor, so no index can be
        # revisited. (A separate `used` flag list lived here until 1.6.1 and became provably dead
        # the moment the cursor arrived: every index the loop can reach is, by construction,
        # past everything already consumed.)
        # Trajectory order IS chronological order, so consuming staged entries in non-decreasing
        # index order is true by construction, and enforcing it means a later turn can never be
        # handed a stamp/duration that belongs to an earlier one. Each cursor is a single-element
        # list so the closures can advance it. Note the cursor advances ONLY on a match: a turn
        # that matches nothing must not push the cursor past a LATER turn's entry (that would
        # break `test_a_turn_dspy_never_executed_does_not_steal_the_next_turns_duration`).
        #
        # This is defence in depth, NOT the fix for the ts inversions. Those are fixed at source
        # by `task.py:_MainStepTimer` staging one entry per turn instead of two. A cursor alone
        # cannot repair ADJACENT duplicate keys (turn 1 would still take turn 0's spare entry),
        # which merely hides the symptom while leaving the value wrong.
        ts_cursor = [0]
        exec_cursor = [0]

        def _match_exec(code: Any) -> float | None:
            """The earliest unused duration staged for exactly this code AT OR AFTER the cursor."""
            if not isinstance(code, str):
                return None
            for i in range(exec_cursor[0], len(execs)):
                ran, secs = execs[i]
                if ran == code:
                    exec_cursor[0] = i + 1
                    return secs
            return None

        def _match_ts(reasoning: Any) -> float | None:
            for i in range(ts_cursor[0], len(live)):
                r, t = live[i]
                if r == reasoning:
                    ts_cursor[0] = i + 1
                    return t
            return None

        capture = capture if isinstance(capture, dict) else {}
        steps = capture.get("steps") or []
        if capture.get("setup"):
            self.record(EVENT_RLM_SETUP, capture["setup"])
        for turn, entry in enumerate(trajectory):
            entry = entry if isinstance(entry, dict) else {"raw": entry}
            reasoning = entry.get("reasoning")
            payload = {
                "turn": turn,
                "reasoning": reasoning,
                "code": entry.get("code"),
                "output": entry.get("output"),
            }
            # Matched on the CODE that ran, never on position: see `note_exec_duration`. A turn
            # dspy recorded without executing (a non-Python fence tag) matches nothing and the key
            # is ABSENT, instead of stealing the next turn's duration and shifting every one after
            # it. Conditional for the same reason `args` is: an unconditional null would land on
            # every main_step of every trace forever.
            ran_for = _match_exec(entry.get("code"))
            if ran_for is not None:
                payload["exec_duration_s"] = round(ran_for, 6)
            extra = steps[turn] if turn < len(steps) else None
            if isinstance(extra, dict):
                payload.update({k: v for k, v in extra.items() if k not in payload})
            self.record(
                EVENT_MAIN_STEP,
                payload,
                ts=_match_ts(reasoning),   # live per-turn ts, or None → clock() fallback
            )
        if isinstance(capture.get("extract"), dict):
            self.record(EVENT_EXTRACT, capture["extract"])
        final = {"final_reasoning": getattr(prediction, "final_reasoning", None)}
        if "extract_ran" in capture:
            # Written only when a capture ran. Without one the kit cannot tell, and the key is absent.
            final["extract"] = bool(capture["extract_ran"])
        if isinstance(capture.get("outputs"), dict):
            final["outputs"] = capture["outputs"]
        self.record(EVENT_FINAL, final)

    def record_result(self, output: Any) -> None:
        """Record the task's final validated output (after coercion)."""
        try:
            serialised = (
                output.model_dump() if hasattr(output, "model_dump") else output
            )
        except Exception:
            serialised = repr(output)
        self.record(EVENT_RESULT, {"output": serialised})

    # -- optional observability sink --------------------------------------

    def _mirror_langfuse(self, event: dict) -> None:
        if self._langfuse is None:
            return
        try:  # pragma: no cover - exercised only with a real client
            self._langfuse.event(
                name=event["type"],
                metadata={"run_id": event["run_id"], "step_id": event["step_id"]},
                input=event["payload"],
            )
        except Exception:
            # Observability must never break the run or the JSONL source of truth.
            pass


def load_events(path: str, run_id: str | None = None) -> list[dict]:
    """Read a JSONL trace file, optionally filtering to one ``run_id``.

    Events are returned in file order (which is also step order per run).
    """
    events: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            if run_id is None or event.get("run_id") == run_id:
                events.append(event)
    return events


def group_by_run(events: Iterable[dict]) -> dict[str, list[dict]]:
    """Group a flat event list into ``{run_id: [events...]}`` preserving order."""
    runs: dict[str, list[dict]] = {}
    for event in events:
        runs.setdefault(event.get("run_id"), []).append(event)
    return runs
