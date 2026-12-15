"""The ``RLMTask`` base class: the one abstraction this scaffold exists for.

A task is declared by subclassing ``RLMTask`` and filling its declaration fields:

    class Summarize(RLMTask):
        signature = "document: str -> article: Article"
        output_field = "article"
        output_model = Article                 # a pydantic BaseModel
        instructions = "Summarize the document into a title and a paragraph."
        tools = [make_schema_validator(Article)]

Everything else: building ``dspy.RLM``, choosing the sandbox, budget caps,
retrying on validation failure, observability. Is inherited. A consumer's
near-identical RLM call sites collapse to a few lines each (see
``examples/harness_run.py``).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, NoReturn

import dspy
from pydantic import BaseModel

from . import _dspy_compat
from ._retry import run_with_retry
from ._toolname import with_model_facing_description
from .config import RLMConfig
from .history_view import (
    RECALL_TOOL,
    ROLE_ACTION,
    TURN_NOTE_FIELD,
    HistoryPolicy,
    HistoryViewError,
    Turn,
    ViewCall,
    encode_view,
    estimate_tokens,
    is_identity,
    recall_text,
    validate_view,
)
from .optimize import FINGERPRINT_KEY as _FINGERPRINT_KEY
from .runtime import _PARSE_WRAPPED, get_config, get_sub_lm
from .sandbox import SandboxCancelled, build_interpreter, caller_owned
from .sub_lm import _ensure_sub_call_recording, bind_recorder_to_sub_lm
from .trace import (
    EVENT_COMPILED_INSTRUCTIONS,
    EVENT_TURN_OUTPUT,
    EVENT_VIEW_ERROR,
    TURN_OUTPUT_HEAD_CHARS,
    SubmitRefusal,
    _CallPosition,
    _ensure_tool_timing,
    _position,
    current_recorder,
    record_correction,
    record_correction_check,
    record_tool_call,
)

logger = logging.getLogger(__name__)


def _sha256_text(text: str) -> str:
    """Hex sha256 of ``text`` as UTF-8, a lone surrogate kept as ``inputs_sha256`` keeps one."""
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()

# The kit's own reason codes for a SUBMIT dspy rejected, one per check it makes.
SUBMIT_NOT_DICT = "submit_not_dict"
SUBMIT_MISSING_FIELDS = "submit_missing_fields"
SUBMIT_TYPE_ERROR = "submit_type_error"
# `detail.checker` on the kit's own validator check, so it never reads as a consumer's.
SUBMIT_CHECKER = "submit"


def _refusals_in(exc: BaseException) -> tuple[list[SubmitRefusal], bool]:
    """The consumer refusals in one field's parse error, and whether any other error is there too."""
    if isinstance(exc, SubmitRefusal):
        return [exc], False
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return [], True
    try:
        entries = errors()
    except Exception:
        return [], True
    found: list[SubmitRefusal] = []
    other = False
    for entry in entries:
        cause = (entry.get("ctx") or {}).get("error") if isinstance(entry, dict) else None
        if isinstance(cause, SubmitRefusal):
            found.append(cause)
        else:
            other = True
    return found, other or not entries


def _record_rejection(reason: str, detail: dict[str, Any] | None) -> None:
    try:
        record_correction(actor="validator", kind="validation_feedback", reason=reason,
                          applied=False, scope="turn", detail=detail)
    except (TypeError, ValueError):
        # A detail that does not fit is metadata lost, never the rejection itself.
        record_correction(actor="validator", kind="validation_feedback", reason=reason,
                          applied=False, scope="turn")


def _record_submit_rejection(result: Any, names: list[str],
                             parses: list[BaseException | None] | None) -> None:
    """Record why dspy rejected this SUBMIT, as corrections of the planner call that made it.

    dspy reports a rejection only as the text it hands the planner, so the kit classifies it the way
    dspy checked: not a dict, a missing output field, or a value that failed to parse. For a parse
    failure it reads the exception dspy's own parse raised for each field (``parses``, one entry
    per output field in order) and finds any :class:`SubmitRefusal` among its errors. It never
    parses again, so an output model's validators run once per SUBMIT, as they would without a
    recorder. ``detail`` holds field names, never the values, which can quote the model.
    """
    try:
        raw = _dspy_compat.submit_values(result)
        if not isinstance(raw, dict):
            _record_rejection(SUBMIT_NOT_DICT, None)
            return
        missing = sorted(set(names) - set(raw))
        if missing:
            _record_rejection(SUBMIT_MISSING_FIELDS, {"fields": missing})
            return
        refused: list[tuple[str, SubmitRefusal]] = []
        failed: list[str] = []
        # One outcome per output field, in field order, is what dspy's check produces. Anything
        # else means its loop changed, and the fields cannot be named.
        if parses is None or len(parses) != len(names):
            logger.warning("could not read which fields of a rejected SUBMIT failed (%s parse "
                           "outcomes for %d fields); recorded as %s without them",
                           "no" if parses is None else len(parses), len(names), SUBMIT_TYPE_ERROR)
        else:
            for name, exc in zip(names, parses, strict=True):
                if exc is None:
                    continue
                found, other = _refusals_in(exc)
                refused.extend((name, refusal) for refusal in found)
                if other:
                    failed.append(name)
        for name, refusal in refused:
            detail: dict[str, Any] = {"field": name}
            if refusal.detail:
                detail["refusal"] = refusal.detail
            _record_rejection(refusal.reason, detail)
        if failed or not refused:
            _record_rejection(SUBMIT_TYPE_ERROR, {"fields": failed} if failed else None)
    except Exception:
        logger.warning("could not record a rejected SUBMIT", exc_info=True)


def _record_submit_check(completed: bool) -> None:
    try:
        record_correction_check(actor="validator", completed=completed, scope="attempt",
                                detail={"checker": SUBMIT_CHECKER})
    except Exception:
        logger.warning("could not record the SUBMIT check", exc_info=True)


def _both_sides(theirs: Any, ours: Any) -> tuple[list[str] | None, list[str] | None]:
    """Split two mappings into (keys that MOVED, keys only one side has).

    A key one side lacks has not changed, it is unknown, and reporting it as changed is the
    one-sided derivation this module has now got wrong twice. ``(None, None)`` when either side is
    not a mapping, because then neither question has an answer.
    """
    if not isinstance(theirs, dict) or not isinstance(ours, dict):
        return None, None
    both = set(theirs) & set(ours)
    return (
        sorted(k for k in both if theirs[k] != ours[k]),
        sorted(set(theirs) ^ set(ours)),
    )


def _dig(obj: Any, *keys: str) -> Any:
    """Walk nested mappings, answering ``None`` the moment the shape is not one.

    For reading JSON nobody validated: a chain of ``.get`` raises ``AttributeError`` on the first
    value that is a string where a dict was assumed, and this one is reading dspy's own metadata
    block from a file a caller supplied.
    """
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj

try:
    from dspy.utils.callback import BaseCallback
except Exception:
    BaseCallback = object  # type: ignore


class _MainStepTimer(BaseCallback):  # type: ignore[misc, valid-type]
    """dspy parse callback that timestamps each ROOT planner turn LIVE, so the ``TraceRecorder`` can
    backfill main_step ts. dspy.RLM only exposes its trajectory post-hoc (on the final ``Prediction``),
    so without this the recorder stamps every main_step at finalize time.

    A ROOT-planner turn is the only adapter parse carrying ``code`` and the planner's reasoning field,
    under the name the adapter parsed it as: ``plan`` on the wire, ``reasoning`` where dspy handles it
    natively (a lifeline parse lacks ``code``; the extract-fallback parse carries the output fields,
    not these): the same filter a streaming consumer's callback uses. Holds a DIRECT recorder reference (not the
    contextvar) so it works regardless of which thread dspy parses on; the recorder's note_main_step
    is itself thread-safe.

    **Stages the OUTERMOST parse only, and that is load-bearing.** ``Adapter.__init_subclass__``
    wraps ``parse`` with ``with_callbacks`` for each subclass that defines it, so each
    ``super().parse(...)`` in an adapter hierarchy adds a callback fire. Measured, one root turn:

        stock ``JSONAdapter``                     1 fire
        ``runtime._LenientJSONAdapter`` (DEFAULT) 2   (it calls ``super().parse``)
        a consumer subclass overriding NOTHING    2
        ...one that also calls ``super().parse``  3

    So this is not a fixed double to divide by two: the depth is a property of the caller's adapter
    hierarchy, which is why the fix counts nesting rather than assuming a count. A consumer
    subclassing the kit's adapter, a plausible thing to do, was affected before this and needed
    no change to be covered by it. Two stamps per turn made ``record_main_trajectory``'s
    earliest-unused match order-unsafe: when a model repeats a ``reasoning`` string across turns
    (a retry loop emitting ``"Retrying tool call - …"`` does exactly this), a later turn consumed
    an earlier turn's spare stamp and inherited a time from several turns back. Measured on 85 real
    traces: every trace with a ts inversion had a duplicated reasoning, none of the 58 with unique
    reasoning inverted, and 2.1% of per-turn deltas came out NEGATIVE: one of them -338.7s, which
    a consumer rendered. Deduplicating HERE keeps the staged list 1:1 with turns, which is what
    makes the match an identity map; fixing it in the matcher instead cannot repair the case where
    the duplicate turns are ADJACENT (it merely stops the delta going negative while the stamp
    stays wrong, trading a loud failure for a silent one).

    The nesting depth is per-THREAD (dspy may parse on a worker thread) and read BEFORE the
    decrement, so ``n == 1`` is the outermost frame. ``n <= 1`` rather than ``n == 1`` is the
    deliberate degrade path: if a future dspy stops firing ``on_adapter_parse_start`` the counter
    never rises, every fire is treated as outermost, and behaviour falls back to exactly what it
    was before this change: not to staging NOTHING, which would silently return every main_step ts
    to the flush-time fallback with no test going red.
    """

    def __init__(self, recorder: Any) -> None:
        self._recorder = recorder
        self._depth = threading.local()

    def on_adapter_parse_start(self, call_id, instance=None, inputs=None):
        self._depth.n = getattr(self._depth, "n", 0) + 1

    def on_adapter_parse_end(self, call_id, outputs, exception=None):
        depth = getattr(self._depth, "n", 0)
        self._depth.n = max(0, depth - 1)
        if depth > 1:
            return  # a nested parse (the kit's own adapter calling super()): the outer one stages
        if not isinstance(outputs, dict) or "code" not in outputs:
            return
        for name in (_dspy_compat.action_reasoning_wire_name(), "reasoning"):
            if name in outputs:
                self._recorder.note_main_step(outputs.get(name))
                return


def _bind_format_inputs(inputs: Any) -> tuple[Any, Any, Any] | None:
    """``(signature, demos, inputs)`` out of an ``on_adapter_format_start`` payload, or ``None``.

    dspy passes the callback ``inspect.getcallargs`` of whichever wrapper fired, and
    ``Adapter.__init_subclass__`` wraps ``format`` again at every subclass level (see
    :class:`_MainStepTimer`). The outer fires therefore carry ``{"args": (...), "kwargs": {...}}`` and
    only the innermost has named keys; the kit's default adapter fires three times per format, the
    first two positional. Both shapes are accepted and the result is type-checked, so a payload this
    cannot read is skipped rather than misread.
    """
    if not isinstance(inputs, dict):
        return None
    names = ("signature", "demos", "inputs")
    if "signature" in inputs:
        bound = {n: inputs.get(n) for n in names}
    else:
        bound = dict(zip(names, tuple(inputs.get("args") or ())))
        kwargs = inputs.get("kwargs") or {}
        if isinstance(kwargs, dict):
            bound.update({n: kwargs[n] for n in names if n in kwargs})
    signature, demos, values = (bound.get(n) for n in names)
    if not (isinstance(signature, type) and hasattr(signature, "fields")) or not isinstance(values, dict):
        return None
    return signature, list(demos or []), values


class _StepCapture(BaseCallback):  # type: ignore[misc, valid-type]
    """Records what each ``generate_action`` / ``extract`` call was shown and what it returned.

    One instance per run attempt. A call is the window between ``on_module_start`` and
    ``on_module_end`` of one of the RLM's two predictors, matched by identity, and every adapter-format
    and LM event inside the window belongs to that call: the predictor's calls are sequential, and the
    sub-LM and tool calls a turn's code makes run during execution, after the window closes. dspy logs
    and swallows a callback that raises, and every hook here is guarded as well, so capture can thin a
    trace but never fail a run.

    Per call it keeps the signature, demos, adapter and input values given to the window's last
    format (a ChatAdapter that falls back to JSON formats twice, and the second is the one answered),
    the sha256 of the OpenAI-style messages of the ``Prompt`` that format produced, the reply's text
    and reasoning channel as the engine returned them, the parsed outputs, the usage the tracker gained during the window, and
    whether ``_LenientJSONAdapter.parse`` needed its brace-wrap retry to parse the reply.
    :func:`_compose_capture` turns these into JSON once, for the attempt that reaches the trace.
    """

    def __init__(self, roles: dict[str, Any], tracker: Any, view_state: Any = None,
                 position: _CallPosition | None = None, recorder: Any = None) -> None:
        self._roles = [(role, predictor) for role, predictor in roles.items()]
        self._tracker = tracker
        self._view_state = view_state
        self._position = position
        self._recorder = recorder
        #: Finished iterations of this attempt already written as `turn_output`.
        self._reported = 0
        #: How many iterations the first planner call's history already held: a caller's `history=`
        #: from an earlier conversation, which dspy puts before this run's iterations.
        self._prior: int | None = None
        #: Calls started per role in this attempt. A call's `call_key` is its role and that count,
        #: taken when it STARTS, so a call that later fails still holds its key and never hands it on.
        self._started: dict[str, int] = {}
        self._open: dict[str, Any] | None = None
        self.calls: list[dict[str, Any]] = []

    def _role_of(self, instance: Any) -> str | None:
        return next((role for role, p in self._roles if p is instance), None)

    def on_module_start(self, call_id, instance, inputs):
        role = self._role_of(instance)
        if role is None:
            return
        if self._recorder is not None:
            try:
                self._report_turns(role, inputs)
            except Exception:
                logger.warning("could not record turn_output; the trace has no live iteration "
                               "events for this call", exc_info=True)
        baseline = (
            _dspy_compat.usage_baseline(self._tracker) if self._tracker is not None else None
        )
        wrapped: list[bool] = []
        try:
            token = _PARSE_WRAPPED.set(wrapped)
        except Exception:
            token = None
        index = self._started.get(role, 0)
        self._started[role] = index + 1
        call_key = f"{role}:{index}"
        if self._position is not None:
            # From here until the next predictor call starts, a correction is this call's: its
            # REPL execution runs after it returns and before the next call.
            self._position.role = role
            self._position.call_key = call_key
        self._open = {"role": role, "call_id": call_id, "baseline": baseline,
                      "wrapped": wrapped, "token": token, "call_key": call_key}

    def _report_turns(self, role: str, inputs: Mapping[str, Any]) -> None:
        """Write a `turn_output` for each iteration this call's history holds that is not written yet.

        Read from dspy's own history as this predictor call receives it, before the kit's history
        transform shapes what is sent, so a compacted iteration is reported in full. The output is
        the string the iteration's `main_step` will carry, so their hashes agree.
        """
        kwargs = inputs.get("kwargs") if isinstance(inputs.get("kwargs"), Mapping) else inputs
        entries = _dspy_compat.history_entries(role, kwargs)
        if role == ROLE_ACTION:
            # The first planner call of an attempt has no iteration of its own yet, so whatever its
            # history holds came from the caller and is not this run's.
            if self._prior is None:
                self._prior = len(entries)
            entries = entries[self._prior:]
        # The extract call's history holds this run's iterations only.
        attempt = self._position.attempt if self._position is not None else None
        for turn in range(self._reported, len(entries)):
            code, output = entries[turn]
            self._recorder.record(EVENT_TURN_OUTPUT, {
                "attempt": attempt,
                "turn": turn,
                "call_key": f"{ROLE_ACTION}:{turn}",
                "output_sha256": _sha256_text(output),
                "output_chars": len(output),
                "output_head": output[:TURN_OUTPUT_HEAD_CHARS],
                "code_sha256": _sha256_text(code),
            })
        self._reported = max(self._reported, len(entries))

    def on_adapter_format_start(self, call_id, instance, inputs):
        if self._open is None:
            return
        bound = _bind_format_inputs(inputs)
        if bound is not None:
            self._open["format"] = (instance, *bound)
            # What the history view sent on this call, staged by the call's transform just before.
            staged = getattr(self._view_state, "pending", None)
            if staged is not None:
                self._view_state.pending = None
                self._open.update({k: v for k, v in staged.items() if v is not None})
            # Counted now: dspy keeps appending to the same `dspy.History` object after this call.
            self._open["history_events"] = _dspy_compat.repl_events_in(bound[2].get("history"))

    def on_adapter_format_end(self, call_id, outputs, exception=None):
        if self._open is None or exception is not None:
            return
        messages = _dspy_compat.prompt_messages(outputs)
        if messages is None:
            return
        from .prompt_record import messages_sha256

        self._open["messages_sha256"] = messages_sha256(messages)

    def on_lm_end(self, call_id, outputs, exception=None):
        if self._open is None or exception is not None:
            return
        reply = _dspy_compat.lm_reply(outputs)
        if reply is None:
            return
        self._open["completion"], reasoning = reply
        if reasoning is not None:
            self._open["reasoning_content"] = reasoning
        else:
            self._open.pop("reasoning_content", None)

    def on_module_end(self, call_id, outputs, exception=None):
        if self._open is not None and self._open["call_id"] != call_id:
            return   # a module called inside this one ended, not this call
        call, self._open = self._open, None
        if call is None:
            return
        if call["token"] is not None:
            # Defensive: a reset from a context other than the start's raises, and the list is read
            # either way. dspy runs both hooks of a predictor call in one context.
            with contextlib.suppress(ValueError):
                _PARSE_WRAPPED.reset(call["token"])
        if call["call_id"] != call_id or exception is not None:
            return
        if call["wrapped"]:
            call["parse_wrapped"] = True
        if call.get("baseline") is not None:
            call["usage"] = _dspy_compat.usage_since(self._tracker, call["baseline"])
        call["prediction"] = outputs
        self.calls.append(call)


@contextlib.contextmanager
def _live_main_timing(recorder: Any, extra: Sequence[Any] = ()):
    """Install :class:`_MainStepTimer` into dspy's callback list for the duration, MERGING with any
    callbacks the consumer already set (dspy gathers ``settings.callbacks + instance.callbacks``, so
    appending coexists with e.g. a consumer's SSE callback). A no-op when there is no recorder, or when
    dspy's callback context can't be entered. The trace then keeps post-hoc main_step ts, no worse
    than before. ``extra`` callbacks (the per-attempt :class:`_StepCapture`) ride in the same context.
    """
    if recorder is None or not hasattr(recorder, "note_main_step"):
        yield
        return
    try:
        existing = list(dspy.settings.get("callbacks") or [])
        cm = dspy.context(callbacks=existing + [_MainStepTimer(recorder), *extra])
        cm.__enter__()
    except Exception:
        logger.debug("live main-step timing unavailable; main_step ts stays post-hoc", exc_info=True)
        yield
        return
    try:
        yield
    finally:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            logger.debug("main-step timing context exit failed", exc_info=True)


def _demos_as_json(demos: Sequence[Any]) -> list[dict[str, Any]]:
    out = []
    for demo in demos:
        as_dict = demo.toDict() if hasattr(demo, "toDict") else dict(demo)
        out.append(json.loads(json.dumps(as_dict, ensure_ascii=False, default=str)))
    return out


def _compose_capture(
    rlm: Any, calls: list[dict[str, Any]], trajectory: Sequence[Any], *, attempt: int,
    run_tag: str | None, inputs_sha256: dict[str, str] | None = None,
    lms: dict[str, Any] | None = None, prediction: Any = None,
    history_view: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """One attempt's captured calls as trace payloads: ``rlm_setup``, per-turn fields, the extract.

    ``steps`` is aligned to ``trajectory``: entry ``i`` holds the fields to add to turn ``i``'s
    ``main_step``, or ``None``. Every action call appends exactly one REPL entry in dspy's loop, so the
    i-th action call is turn i, and the alignment is still checked on ``reasoning``: a mismatch drops
    that turn's fields instead of attaching another turn's prompt, because a missing field can be
    skipped and a wrong one ends up in a training set.

    Facts every call shares (adapter, ``variables_info``, ``max_output_chars``, demos, each predictor's
    signature) are written once in ``setup``, and a call repeats one only when its value differs.
    """
    from .prompt_record import (
        ROLE_ACTION,
        ROLE_EXTRACT,
        adapter_identity,
        describe_signature,
        outputs_as_json,
        spec_sha256,
    )

    if not calls:
        return None
    predictors: dict[str, Any] = {}
    # The signature as `Adapter.format` received it, which is what a render must format with: the
    # adapter's preprocessing renames the planner's reasoning field to its wire name. A predictor
    # whose call was not captured falls back to its declared signature.
    formatted = {}
    for c in calls:
        if "format" in c:
            formatted.setdefault(c["role"], c["format"][1])
    for role, predictor in _dspy_compat.rlm_predictor_roles(rlm).items():
        spec = describe_signature(formatted.get(role, predictor.signature))
        demos = _demos_as_json(getattr(predictor, "demos", None) or [])
        if demos:
            spec["demos"] = demos
        predictors[role] = {**spec, "sha256": spec_sha256(
            {k: spec[k] for k in ("instructions", "fields")})}

    first_fmt = next((c["format"] for c in calls if "format" in c), None)
    first_values = first_fmt[3] if first_fmt else {}
    first_history = next((c["format"][3].get("repl_history") for c in calls
                          if "format" in c and c["format"][3].get("repl_history") is not None), None)
    budgets = _dspy_compat.rlm_budget_values(rlm)
    adapter = first_fmt[0] if first_fmt else dspy.settings.adapter
    setup: dict[str, Any] = {
        **adapter_identity(adapter),
        # Whether dspy handled the planner's reasoning field natively (`RLMConfig.native_reasoning`):
        # the two modes send different requests, so a dataset filters on this to keep one.
        "native_reasoning": _dspy_compat.adapter_uses_native_reasoning(adapter),
        "dspy": getattr(dspy, "__version__", None),
        "max_iterations": budgets.get("max_iterations"),
        "max_llm_calls": budgets.get("max_llm_calls"),
        "max_output_chars": getattr(first_history, "max_output_chars",
                                    budgets.get("max_output_chars")),
        "variables_info": list(first_values.get("variables_info") or []),
        # The action inputs each earlier turn carries in the planner's history (2.4.0). A trace
        # without this key replayed `variables_info` on every earlier turn, as dspy does.
        "history_inputs": list(_dspy_compat.HISTORY_INPUTS),
        "input_fields": list(rlm.signature.input_fields),
        "output_fields": list(rlm.signature.output_fields),
        "tools": [
            {"name": name, "desc": getattr(tool, "desc", None),
             "args": json.loads(json.dumps(getattr(tool, "args", None) or {}, default=str))}
            for name, tool in _dspy_compat.rlm_user_tools(rlm).items()
        ],
        "predictors": predictors,
        "attempt": attempt,
    }
    if inputs_sha256:
        # In the task signature's input order, like `input_fields`.
        order = [n for n in setup["input_fields"] if n in inputs_sha256]
        order += [n for n in inputs_sha256 if n not in order]
        setup["inputs_sha256"] = {n: inputs_sha256[n] for n in order}
    try:
        lm_block = _lm_block(lms or {})
    except Exception:
        # A setting this cannot serialise loses the `lm` block, never the rest of the capture.
        logger.warning("could not record the LM settings; rlm_setup omits lm", exc_info=True)
        lm_block = {}
    if lm_block:
        setup["lm"] = lm_block
    if run_tag is not None:
        setup["run_tag"] = run_tag
    # The policy that shaped the requests, and the text its views put in place of an iteration's,
    # each distinct text once: the calls refer to it by index (`history_view.encode_view`).
    patches: list[dict[str, Any]] = []
    patch_index: dict[str, int] = {}
    if history_view is not None:
        setup["history_view"] = {**history_view, "patches": patches}

    def _fields(call: dict[str, Any]) -> dict[str, Any]:
        role = call["role"]
        out: dict[str, Any] = {}
        if "format" in call:
            adapter, signature, demos, values = call["format"]
            spec = describe_signature(signature)
            sha = spec_sha256(spec)
            out["signature_sha256"] = sha
            if sha != predictors.get(role, {}).get("sha256"):
                out["signature"] = spec
            ident = adapter_identity(adapter)
            for key, value in ident.items():
                if value != setup.get(key):
                    out[key] = value
            # Earlier REPL turns this call was shown: the events of the action's `dspy.History`, the
            # entries of the extract's `REPLHistory`.
            history = values.get("repl_history")
            if role == ROLE_ACTION:
                out["history_len"] = call.get("history_events") or 0
                out["iteration"] = values.get("iteration")
            else:
                out["history_len"] = len(history) if history is not None else 0
            variables = list(values.get("variables_info") or [])
            if variables != setup["variables_info"]:
                out["variables_info"] = variables
            chars = getattr(history, "max_output_chars", None)
            if chars is not None and chars != setup["max_output_chars"]:
                out["max_output_chars"] = chars
            if demos:
                as_json = _demos_as_json(demos)
                if as_json != predictors.get(role, {}).get("demos"):
                    out["demos"] = as_json
        if "view_items" in call:
            # What this call was shown instead of every finished iteration in full. The render
            # rebuilds the request from it; `history_len` counts the events actually sent.
            out["view"] = encode_view(call["view_items"], patches, patch_index)
            out["turns_finished"] = call["turns_finished"]
        if "turn_note" in call:
            out["turn_note"] = call["turn_note"]
        if "call_key" in call:
            # What a `correction` recorded during this call or its REPL execution names, so the
            # export joins the two on an identity rather than on order or time.
            out["call_key"] = call["call_key"]
        if "messages_sha256" in call:
            out["messages_sha256"] = call["messages_sha256"]
        if "completion" in call:
            out["completion"] = call["completion"]
        if "reasoning_content" in call:
            out["reasoning_content"] = call["reasoning_content"]
        if call.get("parse_wrapped"):
            # The reply had no outer braces and parsed only after the adapter added them. The reply is
            # `completion`, or `reasoning_content` when the content was empty and the adapter parsed
            # the reasoning channel instead. Absent when the reply parsed as written. With n > 1 the
            # flag covers every completion the call parsed; the RLM's predictors request one.
            out["parse_wrapped"] = True
        if "usage" in call:
            out["usage"] = json.loads(json.dumps(call["usage"], default=str))
        out["attempt"] = attempt
        if run_tag is not None:
            out["run_tag"] = run_tag
        return out

    actions = [c for c in calls if c["role"] == ROLE_ACTION]
    steps: list[dict[str, Any] | None] = []
    for turn, entry in enumerate(trajectory):
        call = actions[turn] if turn < len(actions) else None
        reasoning = entry.get("reasoning") if isinstance(entry, dict) else None
        said = getattr(call["prediction"], "reasoning", None) if call else None
        if call is None or said != reasoning:
            steps.append(None)
            continue
        fields = _fields(call)
        code = getattr(call["prediction"], "code", None)
        if isinstance(code, str) and code != entry.get("code"):
            fields["code_raw"] = code   # as the model wrote it; the turn's `code` is fence-stripped
        # The cap dspy applied to this turn's output when later turns were shown it.
        chars = entry.get("max_output_chars")
        if isinstance(chars, int) and chars != setup["max_output_chars"]:
            fields["max_output_chars"] = chars
        steps.append(fields)

    extract_call = next((c for c in calls if c["role"] == ROLE_EXTRACT), None)
    extract = None
    if extract_call is not None:
        extract = _fields(extract_call)
        sig = extract_call["format"][1] if "format" in extract_call else rlm.signature
        extract["outputs"] = outputs_as_json(sig, extract_call["prediction"])
    composed = {"setup": setup, "steps": steps, "extract": extract,
                "extract_ran": extract_call is not None}
    if prediction is not None:
        try:
            # What the program returned, by SUBMIT or by extract: the target a counterfactual
            # extract record trains on (`dataset.export_counterfactual_extracts`).
            composed["outputs"] = outputs_as_json(rlm.signature, prediction)
        except Exception:
            logger.warning("could not record the returned outputs; final omits outputs",
                           exc_info=True)
    return composed


def _lm_block(lms: dict[str, Any]) -> dict[str, Any]:
    """``rlm_setup.lm``: the main LM's settings, and the sub-LM's when they differ.

    ``sub_same_as_main`` says which, so an absent ``sub`` is never ambiguous between "identical"
    and "could not be read".
    """
    main = _dspy_compat.lm_settings(lms.get("main"))
    sub = _dspy_compat.lm_settings(lms.get("sub"))
    out: dict[str, Any] = {}
    if main is not None:
        out["main"] = main
    if sub is not None:
        if sub == main:
            out["sub_same_as_main"] = True
        else:
            out["sub"] = sub
            out["sub_same_as_main"] = False
    return out


def _inputs_sha256(inputs: dict[str, Any]) -> dict[str, str]:
    """``{field: digest}`` over the values as bound; :func:`_compose_capture` orders them.

    Per value: one that cannot be serialised loses its own digest, not every input's.
    """
    from .prompt_record import input_sha256

    out: dict[str, str] = {}
    for name, value in inputs.items():
        try:
            out[name] = input_sha256(value)
        except Exception:
            logger.warning("could not hash input %r; inputs_sha256 omits it", name, exc_info=True)
    return out


def _applied_dspy_settings(sub_lm: Any) -> dict[str, Any]:
    """The two dspy process defaults the kit turns off, READ BACK rather than echoed from config.

    Same reason `_applied_budgets` reads the LM instead of `RLMConfig`: an injected `main_lm`/`sub_lm`
    is used verbatim, so the config's `lm_cache` says nothing about a role `configure()` did not
    build, and a non-kit caller that configured dspy first keeps its own `disable_history`.

    `cache` is per-role because the two roles can differ, which is exactly what happens when one is
    injected and the other is built. `disable_history` is one value because dspy's is one setting.
    Absent keys rather than guessed ones: an LM with no `cache` attribute contributes nothing.

    The main LM comes off `dspy.settings.lm`, which is the LM dspy will actually use. `RLMTask` holds
    only `_sub_lm`, so there is no task-side attribute to read for the other role, and the staging
    call is wrapped in `contextlib.suppress`: reaching for one that does not exist loses the field
    silently rather than loudly.
    """
    import dspy

    out: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        out["disable_history"] = bool(dspy.settings.disable_history)
    main_lm = getattr(dspy.settings, "lm", None)
    cache: dict[str, Any] = {}
    for role, lm in (("main", main_lm), ("sub", sub_lm)):
        if lm is None:
            continue
        # `_dspy_compat.lm_cache_is_live`, not `lm.cache`: dspy also skips the cache for an LM that
        # opted out through `_cache_responses` (a `DummyLM`), which the raw attribute misses.
        with contextlib.suppress(Exception):
            cache[role] = _dspy_compat.lm_cache_is_live(lm)
    if cache:
        out["cache"] = cache
    return out


def _applied_budgets(sub_lm: Any, config: Any, caps_dropped: bool) -> dict[str, Any]:
    """The generation caps each LM CARRIES, per role, for `run_end.payload.budgets`.

    "Carries", not "applied": see `_dspy_compat.applied_lm_budget`, which explains why the two
    coincide for every LM that honours its own kwargs and names the shipped exception that does
    not. The two words were used interchangeably here until 1.11.1.

    Read off the LMs rather than from `RLMConfig`: `runtime` builds an LM from config only for a
    role still `None`, so an injected `main_lm`/`sub_lm` is used VERBATIM and the configured cap can
    be one the call never used -- exactly the consumer whose run died of a truncation. The MAIN LM
    is `dspy.settings.lm` (the task holds no reference to it); the sub-LM is the task's own.

    Named keys only -- `_dspy_compat.applied_lm_budget` never serialises `lm.kwargs`, which carries
    `api_key` for every LM the kit builds, and a trace is a shipped artifact. That rule binds the
    THINKING half doubly: a per-role passthrough (`RLMConfig.main_lm_kwargs`) is caller-supplied
    and may carry anything at all, so `applied_thinking_budget` reads named keys out of it rather
    than recording the dict.
    """
    out: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        main = _dspy_compat.applied_lm_budget(dspy.settings.lm)
        if main is not None:
            out["main"] = main
    with contextlib.suppress(Exception):
        sub = _dspy_compat.applied_lm_budget(sub_lm)
        if sub is not None:
            out["sub"] = sub
    # THINKING ceilings, under their OWN key rather than inside `budgets.main`/`.sub`. Those two
    # are established trace shapes whose PRESENCE means "this role carried a token cap" -- the
    # guide states that in as many words ("an absent main/sub means no cap was set on that role"),
    # so emitting a `main` that held only a thinking budget would change what an existing reader's
    # `budgets["main"]["cap"]` is allowed to assume. A new optional key is additive; a re-typed one
    # is not. `budgets.thinking.main` still sits beside `budgets.main`, which is what a reader
    # wanted from it.
    #
    # Best-effort by construction: the kit owns no vocabulary on the wire, so an unrecognised key
    # is SENT and simply not annotated here -- absent means "not recognised", never "no budget".
    thinking: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        found = _dspy_compat.applied_thinking_budget(dspy.settings.lm)
        if found is not None:
            thinking["main"] = found
    with contextlib.suppress(Exception):
        found = _dspy_compat.applied_thinking_budget(sub_lm)
        if found is not None:
            thinking["sub"] = found
    if thinking:
        out["thinking"] = thinking
    # The ITERATION caps, which are a DIFFERENT exhaustion from the token cap above -- and
    # `max_output_chars` is a THIRD, independent truncation mechanism (dspy head+tail-caps each
    # REPL output), which a reader diagnosing "truncation" has to be able to rule out.
    with contextlib.suppress(Exception):
        out["iterations"] = {
            "max_iterations": config.max_iterations,
            "max_llm_calls": config.max_llm_calls,
            "max_output_chars": config.max_output_chars,
            # TRUE when `_build_rlm`'s `except TypeError` fired: dspy rejected the budget kwargs and
            # every cap above reverted to dspy's own default. Without this the three numbers read as
            # applied when they were not.
            "dropped": bool(caps_dropped),
        }
    return out


@contextlib.contextmanager
def _outside_capture():
    """Run a task hook with the kit's own capture callbacks off, and the caller's kept.

    A history policy or a turn note may call a dspy module or an LM itself, inside the planner
    call's capture window; its format, its reply and its parse must not be taken for the planner's.
    """
    existing = list(dspy.settings.get("callbacks") or [])
    kept = [c for c in existing if not isinstance(c, _MainStepTimer | _StepCapture)]
    if len(kept) == len(existing):
        yield
        return
    with dspy.context(callbacks=kept):
        yield


class _ViewState:
    """One run's history view: the policy, the note hook, and what the latest call was handed.

    ``turns`` is every finished iteration as the latest action call received them, which is what
    ``read_iteration`` answers from. ``pending`` is what the current call's transform sent, staged for
    :class:`_StepCapture` to attach to that call when the adapter formats it.
    """

    def __init__(self, policy: HistoryPolicy | None, note: Callable[..., Any] | None,
                 max_iterations: int, default_chars: int) -> None:
        self.policy = policy
        self.note = note
        self.max_iterations = max_iterations
        self.default_chars = default_chars
        self.turns: list[Turn] = []
        self.pending: dict[str, Any] | None = None
        self.described: dict[str, Any] | None = None

    def transform(self, role: str, predictor: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def apply(kwargs: dict[str, Any]) -> dict[str, Any]:
            raw = _dspy_compat.call_history_turns(role, kwargs)
            if role == ROLE_ACTION:
                # Every action call, with or without a policy: earlier turns lose the
                # `variables_info` dspy gives each of them (`_dspy_compat.HISTORY_INPUTS`), also
                # when a caller's `history=` holds messages a policy could not shape.
                kwargs = _dspy_compat.without_history_variables(kwargs)
            if raw is None:
                if self.policy is not None:
                    self._fail("policy", role, None, "the call's history holds messages that are "
                               "not RLM iterations, which a history policy cannot shape")
                return kwargs
            turns = [Turn(i, t["reasoning"], t["code"], t["output"]) for i, t in enumerate(raw, 1)]
            iteration = _dspy_compat.call_iteration(kwargs) if role == ROLE_ACTION else None
            if role == ROLE_ACTION:
                self.turns = turns
            # `sent` is read when `measure` runs: the note hook measures the call without its
            # note, the policy measures it with the note it will carry.
            sent = dict(kwargs)
            staged: dict[str, Any] = {}
            counter = getattr(self.policy, "counter", None) or estimate_tokens
            variables = _dspy_compat.call_variables_info(kwargs)
            chars = _dspy_compat.call_history_chars(role, kwargs) or self.default_chars

            def viewed(items: Any) -> dict[str, Any]:
                return _dspy_compat.with_call_history(role, sent, _dspy_compat.view_history(
                    role, raw, items, variables_info=variables, default_chars=chars))

            def measure(items: Any) -> int:
                checked = validate_view(items, turns, role)
                return int(counter(_dspy_compat.format_call_messages(predictor, viewed(checked))))

            call = ViewCall(role=role, iteration=iteration, max_iterations=self.max_iterations,
                            recall=role == ROLE_ACTION and self.policy is not None, measure=measure)
            if self.note is not None:
                try:
                    with _outside_capture():
                        note = self.note(call, turns)
                    if note is not None and not isinstance(note, str):
                        raise TypeError(f"turn_note returned {type(note).__name__}, not a str or None")
                except Exception as exc:
                    self._fail("turn_note", role, iteration, f"{type(exc).__name__}: {exc}", exc)
                if note:
                    sent["signature"] = _dspy_compat.with_turn_note(
                        _dspy_compat.call_signature(predictor, kwargs))
                    sent[TURN_NOTE_FIELD] = note
                    staged["turn_note"] = note
            if self.policy is not None:
                try:
                    with _outside_capture():
                        items = validate_view(self.policy.view(turns, call), turns, role)
                except Exception as exc:
                    self._fail("policy", role, iteration, f"{type(exc).__name__}: {exc}", exc)
                if not is_identity(items, len(turns)):
                    sent = viewed(items)
                    staged["view_items"] = items
                    staged["turns_finished"] = len(turns)
            self.pending = staged or None
            return sent

        return apply

    def _fail(self, hook: str, role: str, iteration: int | None, message: str,
              cause: BaseException | None = None) -> NoReturn:
        policy = self.policy
        payload = {"hook": hook, "policy": getattr(policy, "name", None),
                   "version": getattr(policy, "version", None),
                   "role": role, "iteration": iteration, "error": message}
        recorder = current_recorder()
        if recorder is not None:
            with contextlib.suppress(Exception):
                recorder.record(EVENT_VIEW_ERROR, payload)
        what = "turn_note" if hook == "turn_note" else f"history policy {payload['policy']!r}"
        raise HistoryViewError(
            f"{what} failed on the {role} call"
            + (f" for iteration {iteration}" if iteration is not None else "") + f": {message}"
        ) from cause

    def read_iteration(self, n: int) -> str:
        try:
            n = int(n)
        except (TypeError, ValueError):
            n = 0
        turns = self.turns
        if not 1 <= n <= len(turns):
            span = f"1..{len(turns)}" if turns else "none yet"
            return f"[read_iteration] no finished iteration {n}; finished iterations: {span}."
        return recall_text(turns[n - 1])



class RLMTask:
    """Base class for a single RLM-backed task. Subclass and set the class vars."""

    #: DSPy signature string, e.g. "context: str -> answer: AnswerModel".
    signature: ClassVar[str] = ""
    #: Name of the output field in the signature (the part after "->").
    output_field: ClassVar[str] = ""
    #: Optional pydantic model the output is validated/coerced into.
    output_model: ClassVar[type[BaseModel] | None] = None
    #: Natural-language instructions attached to the signature.
    instructions: ClassVar[str] = ""
    #: Path to a dspy program state file, as :func:`rlm_harness.optimize.save_program` writes,
    #: whose OPTIMIZED TEXT this task should run with. ``None`` (the default) ships the
    #: instructions this version of the kit builds, and ``""`` says so explicitly, which is how a
    #: subclass that declares an artifact gets back to the baseline to compare against.
    #:
    #: Only the TEXT is taken, read out of the state file rather than loaded by dspy. The program
    #: is still built by :meth:`_build_rlm`, so the sandbox guard, the per-pass interpreter
    #: factory, tool timing and description normalisation all still apply: accepting a caller's
    #: whole program instead would route every one of those around the kit, which is the same hole
    #: ``RLMTask(interpreter=…)`` is careful not to open.
    #:
    #: The state must carry the fingerprint :func:`rlm_harness.optimize.save_program` writes when
    #: it is given the task, and one compiled against a different signature or different tool
    #: documentation is refused. See :meth:`_apply_compiled_instructions` for why that cannot be
    #: decided by reading the artifact.
    compiled_instructions: ClassVar[str | None] = None

    #: Tools (plain callables) the RLM may invoke inside the REPL.
    #: NOT a ``ClassVar``: since 1.1.0 an instance may carry its own tool list (declare it in the
    #: class body, set ``self.tools`` in a subclass ``__init__``, or pass ``tools=``, see below).
    #: The annotation said ``ClassVar`` while ``examples/harness_run.py`` was already assigning
    #: per instance, so it was describing a rule the kit itself did not follow; the package ships
    #: ``py.typed``, so that lie reached consumers' type checkers.
    tools: Sequence[Callable[..., Any]] = ()

    #: Class-level default so `resolved_tools` still answers for a subclass that forgets to call
    #: `super().__init__()`. It would otherwise raise AttributeError from a read-only property.
    _tools_override: Sequence[Callable[..., Any]] | None = None

    #: What each planner call is shown of the finished iterations (``rlm_harness.history_view``).
    #: ``None`` (the default) shows every iteration in full, as dspy does. A policy also adds the
    #: ``read_iteration`` tool, so the model can read back what the view hid. Like ``tools``, a
    #: class-body declaration or the ``history_policy=`` kwarg, which wins.
    history_policy: HistoryPolicy | None = None
    _policy_override: HistoryPolicy | None = None

    def __init__(
        self,
        *,
        config: RLMConfig | None = None,
        sub_lm: dspy.LM | None = None,
        max_retries: int | None = None,
        interpreter: Any | None = None,
        cancel_event: threading.Event | None = None,
        tools: Sequence[Callable[..., Any]] | None = None,
        compiled_instructions: str | None = None,
        run_tag: str | None = None,
        history_policy: HistoryPolicy | None = None,
    ) -> None:
        if not self.signature:
            raise ValueError(f"{type(self).__name__} must define `signature`")
        if not self.output_field:
            raise ValueError(f"{type(self).__name__} must define `output_field`")

        self._config = config or get_config()
        self._sub_lm = sub_lm or get_sub_lm()
        self._max_retries = (
            max_retries if max_retries is not None else self._config.max_retries
        )
        # An explicit interpreter OBJECT overrides `config.interpreter` (the string that
        # `sandbox.build_interpreter` maps to a sandbox). This is a TEST/advanced seam: mainly
        # `rlm_harness.testing.ScriptedInterpreter`, to drive the forward path offline, and it bypasses
        # `build_interpreter` (and its insecure-interpreter guard) exactly like an injected `sub_lm`
        # bypasses the real model: the caller supplies and owns the double. The default (None) keeps the
        # string path and the guard.
        self._interpreter = interpreter
        # An "advanced seam" kwarg exactly like `interpreter=` above, placed on __init__ rather than
        # `arun()` for the same reason: every real consumer already constructs a fresh RLMTask
        # instance per run, so per-instance placement loses nothing versus per-call. Threaded into
        # `build_interpreter(...)` in `_build_rlm()`; has NO effect when `interpreter=` (above)
        # bypasses `build_interpreter` entirely: a caller supplying their own interpreter object
        # owns its cancellation behavior too, exactly like `ScriptedInterpreter` owns its own.
        self._cancel_event = cancel_event

        # `tools=` is stashed and resolved in `_build_rlm`, NOT written to `self.tools` here.
        # That is what makes it ORDER-INDEPENDENT. Assigning `self.tools` in `__init__` would
        # make the winner depend on where the subclass calls `super().__init__()`:
        #     self.tools = [...]  ; super().__init__(**kw)   -> the kwarg wins
        #     super().__init__(**kw) ; self.tools = [...]    -> the kwarg is SILENTLY LOST
        # and the second is the more idiomatic ordering. Resolving at build time means the
        # explicit kwarg always wins, whichever way the subclass is written.
        #
        # This is NOT an injection seam like `interpreter=` / `sub_lm=` above: those bypass a
        # guard (the sandbox builder, the real model) and the caller owns the double. This
        # bypasses nothing; it is a per-instance override of a declaration field. Keep the two
        # ideas apart: conflating them dilutes a distinction the sandbox guard depends on.
        self._tools_override: Sequence[Callable[..., Any]] | None = (
            None if tools is None else list(tools)
        )
        #: Same order-independence as `tools=`: the explicit kwarg wins over the class field,
        #: resolved at build time rather than written onto the class here.
        self._compiled_override = compiled_instructions
        #: A caller's label for this run, stamped on `rlm_setup`, every `main_step` and `extract`, for
        #: grouping a corpus by model, budget or experiment arm. The kit never reads it, and `None`
        #: writes no key.
        self._run_tag = None if run_tag is None else str(run_tag)
        self._policy_override = history_policy

    @property
    def resolved_tools(self) -> Sequence[Callable[..., Any]]:
        """The tools this task will actually hand the model: the ONE derivation.

        An explicit ``tools=`` kwarg REPLACES the class-body / ``self.tools`` declaration; it
        never merges, because merging would make the effective list depend on inheritance depth.
        ``tools=[]`` is therefore a deliberate "no tools", distinct from the ``None`` default,
        which leaves the declaration path completely untouched.

        Exposed rather than inlined into :meth:`_build_rlm` because the answer to "what will
        this task give the model?" is otherwise unanswerable from outside: ``self.tools`` stops
        being the whole truth once ``tools=`` is in play, and anything that needs the real list
        (``rlm_harness.testing.assert_task_repl_safe``, a consumer's own introspection, a
        debugger) would have to re-derive the rule: the two-derivations-of-one-value hazard.
        """
        if self._tools_override is not None:
            return self._tools_override
        return self.tools

    @property
    def resolved_history_policy(self) -> HistoryPolicy | None:
        """The history policy this task runs with: the ``history_policy=`` kwarg, else the declaration."""
        if self._policy_override is not None:
            return self._policy_override
        return self.history_policy

    def turn_note(self, call: ViewCall, turns: Sequence[Turn]) -> str | None:
        """A note for this planner call only, or ``None`` for none. Override to send one.

        The note is sent in the call's ``turn_note`` input field, described to the model as
        information rather than instruction, and recorded on the call's trace event. Later calls do
        not see it: each call gets only the note this method returns for it. ``call`` says which
        call this is (``call.role``, ``call.iteration``); ``turns`` holds every finished iteration.
        """
        return None

    def _notes_declared(self) -> bool:
        return type(self).turn_note is not RLMTask.turn_note

    def _recall_tool(self) -> Callable[..., Any]:
        task = self

        def read_iteration(n: int) -> str:
            """Return iteration n in full (reasoning, code and output), also when your history shows it compacted or leaves it out. n is the number in that iteration's `iteration` field."""
            state = getattr(task, "_view_state", None)
            text = state.read_iteration(n) if state is not None else (
                "[read_iteration] no finished iteration yet.")
            record_tool_call(RECALL_TOOL, args={"n": n}, ok=not text.startswith("[read_iteration]"))
            return text

        return read_iteration

    def _build_rlm(self) -> dspy.RLM:
        # Reads `self._staged`, set by `arun` for this run: the input fields whose value is a
        # `LargeText`, so the sandbox is granted those files and the model is told the variable
        # holds a path. Read off the instance rather than taken as an ARGUMENT because this method
        # is an override point, and the kit's own tests already subclass it with a zero-argument
        # signature: adding a parameter broke every one of them with a `TypeError` that a
        # surrounding `suppress(Exception)` then hid. Absent means nothing was staged, which is
        # every run before this existed.
        # Resolve a custom output type (e.g. "-> finding: Finding") explicitly via
        # dspy's custom_types. Otherwise dspy.Signature resolves the type *name* by
        # walking the call stack's globals/locals, which works only while a caller
        # frame happens to hold the name, and raises "Unknown name" for
        # dynamically-built types or runner-driven call paths. (See CHANGELOG.md.)
        sig_kwargs: dict[str, Any] = {}
        instructions = self.instructions or None
        if self.output_model is not None:
            sig_kwargs["custom_types"] = {self.output_model.__name__: self.output_model}
            # "" rather than None for instructions costs nothing and keeps dspy on the path that
            # applies custom_types. The invariant this protects is that a dynamic output type must
            # not rely on call-stack resolution: without custom_types, a type created in one function
            # and passed to another (so no frame holds its NAME) raises `ValueError: Unknown name`.
            if instructions is None:
                instructions = ""
        staged = getattr(self, "_staged", None) or {}
        if staged:
            from .large_text import staged_instructions

            extra = staged_instructions(staged)
            # Appended, never substituted: the task's own instructions are the consumer's and a
            # per-run note about where an input lives does not get to displace them.
            instructions = f"{instructions}\n\n{extra}" if instructions else extra
        signature = dspy.Signature(
            self.signature, instructions=instructions, **sig_kwargs
        )
        injected = self._interpreter

        read_paths = tuple(value.host_path for value in staged.values())

        def _make_interpreter() -> Any:
            return build_interpreter(
                self._config.interpreter,
                allow_insecure=self._config.allow_insecure_sandbox,
                container=self._config.container,
                turn_timeout_s=self._config.sandbox_turn_timeout_s,
                cancel_event=self._cancel_event,
                sandbox_sub_agents=self._config.sandbox_sub_agents,
                read_paths=read_paths,
            )

        # BUILD ONE EAGERLY EVEN THOUGH DSPY WILL CALL THE FACTORY ITSELF. Two reasons, both
        # load-bearing. It keeps `build_interpreter`'s `SandboxSecurityError` (the `local`
        # refusal) and its wrong-kind `cancel_event` `ValueError` at BUILD time, instead of
        # inside a forward pass that `run_with_retry` would then retry and wrap in
        # `RLMTaskError`. And it is the only way to read `execution_instructions`, which on
        # `ContainerInterpreter` is a config-derived INSTANCE property, without writing a second
        # derivation of that text that could drift. Both `PythonInterpreter.__init__` and
        # `ContainerInterpreter.__init__` are lazy (no Deno subprocess, no container), so it costs
        # nothing.
        interpreter = injected if injected is not None else _make_interpreter()
        # Stash it for `_teardown_interpreter`. On the injected path this stays our single
        # shutdown, because `caller_owned` below is what dspy shuts down instead. On the string
        # path dspy shuts down each pass's own interpreter and this one is re-shut-down
        # redundantly at teardown, which is harmless: both kinds' `shutdown()` are idempotent.
        self._built_interpreter = interpreter

        # Tools go in TIMED. `_ensure_tool_timing` publishes a start time that
        # `record_tool_call` reads when the tool did not measure itself; it never records an event
        # of its own, so it cannot double-count. Applied HERE rather than in each factory for the
        # reason 1.7.0 made `sub_call` automatic: a field every author must remember is missing for
        # someone -- and a consumer whose tools are pure delegation to our factories has no seam of
        # its own to add one. This covers the consumer's own tools too. See `_ensure_tool_timing`.
        # `with_model_facing_description` runs AFTER the timing wrapper, and depends on it: a
        # plain function's normalised docstring is written on the `functools.wraps` wrapper, so
        # the consumer's own function is never mutated. See `_toolname.py`'s section on what the
        # model reads about a tool: the block was 63.6% of one real task's instruction string.
        kwargs: dict[str, Any] = {
            "sub_lm": self._sub_lm,
            "tools": self._model_facing_tools(),
        }

        # THE SEAM. dspy takes the interpreter ONLY through this factory, which it
        # calls once per forward pass and whose return value it shuts down. So CREATION is ours
        # (the guard runs on every pass) and shutdown is dspy's, EXCEPT for a caller-supplied
        # double: that one goes out through `caller_owned`, whose `shutdown()` is a no-op, so the
        # caller keeps owning its own object exactly as `RLMTask(interpreter=…)` promises.
        #
        # A retry therefore gets a FRESH sandbox on the string path, which fixes a bug that
        # predates this: `_build_rlm` ran once, so every `run_with_retry` attempt re-entered the
        # SAME interpreter while dspy rebuilt its `REPLHistory` empty. The model was shown a blank
        # history over a namespace still dirty from the previous attempt.
        first = [interpreter]

        def _interpreter_factory() -> Any:
            if injected is not None:
                return caller_owned(injected)
            # Hand out the eagerly-built one first so a single-pass run builds exactly one
            # interpreter, then build fresh per pass. `try/pop` rather than `if first: pop()`:
            # dspy documents that the factory "may be invoked concurrently", and a
            # check-then-act would let two threads both pass the check and the loser raise
            # `IndexError`. Unreachable on today's single-`aforward` path, but `optimize.compile_task`
            # is exactly the caller that would run passes in parallel once enabled.
            try:
                return first.pop()
            except IndexError:
                return _make_interpreter()

        # dspy reads the prompt's "Execution environment:" text off this same object. Without it
        # every run is described to the model as Pyodide, including a `container` run that can
        # genuinely spawn subprocesses.
        kwargs.update(_dspy_compat.interpreter_kwargs(
            _interpreter_factory,
            execution_instructions=str(getattr(interpreter, "execution_instructions", "") or ""),
        ))

        # Budget caps are mapped onto the names the installed dspy accepts (`max_iterations` is
        # dspy's `max_iters`). The `except TypeError` below is only a
        # backstop for an unknown future signature, and it is a LOSSY one, so the
        # mapping has to be right: it drops every cap to dspy's defaults, silently.
        # RESET per build, not just set on failure: without this the flag survives into a later
        # run of the SAME task instance and claims caps were dropped when they were not.
        self._budget_caps_dropped = False
        budget = _dspy_compat.rlm_budget_kwargs(
            max_iterations=self._config.max_iterations,
            max_llm_calls=self._config.max_llm_calls,
            max_output_chars=self._config.max_output_chars,
        )
        # The compiled-instructions load is OUTSIDE this `try`. It raises `TypeError` of its own
        # when the installed dspy exposes no instruction seam, and inside the try that TypeError
        # read as "dspy rejected the budget kwargs": the handler logged a warning naming the wrong
        # cause and flagged caps as dropped that dspy had accepted. The flag went nowhere, because
        # it is read after this method returns and this path raises instead, so what was wrong was
        # the diagnosis a reader acts on. An exception type that means "the installed dspy is
        # wrong" must not sit inside a handler for a different instance of the same type.
        try:
            rlm = dspy.RLM(signature, **kwargs, **budget)
        except TypeError:
            # Recorded, not just logged: this path drops all three budget caps to dspy's own
            # defaults, so a trace carrying the CONFIGURED values here would be a fiction. A log
            # line rotates; the trace is what outlives the run.
            self._budget_caps_dropped = True
            logger.warning(
                "dspy.RLM rejected the budget kwargs %s: building WITHOUT budget caps "
                "(max_iterations/max_llm_calls/max_output_chars fall back to dspy's own "
                "defaults). This usually means dspy renamed them again; update "
                "rlm_harness._dspy_compat._BUDGET_ALIASES.",
                sorted(budget),
            )
            rlm = dspy.RLM(signature, **kwargs)
        return self._apply_compiled_instructions(rlm)

    def _model_facing_tools(self) -> list[Any]:
        """The tools as the MODEL gets them: timed, then normalised. The one derivation.

        Both the build and :meth:`compiled_fingerprint` need this list, and a fingerprint taken
        over anything else would be over text the model never reads.
        """
        tools = list(self.resolved_tools)
        if self.resolved_history_policy is not None:
            tools.append(self._recall_tool())
        return [with_model_facing_description(_ensure_tool_timing(t)) for t in tools]

    #: The fingerprint keys an artifact is REFUSED over. The rest of the block is recorded for a
    #: reader and deliberately not compared, which each one's entry in
    #: :meth:`compiled_fingerprint` explains. Compared key-wise and only where both sides carry
    #: the key, so adding one in a later release does not retroactively refuse today's artifacts.
    _CHECKED_FINGERPRINT_KEYS: ClassVar[tuple[str, ...]] = (
        "signature", "tools", "output_schema", "execution_instructions",
    )

    def compiled_fingerprint(self, program: Any) -> dict[str, Any]:
        """What a compiled artifact of THIS task was compiled against.

        :func:`rlm_harness.optimize.save_program` writes this into the state file and
        :attr:`compiled_instructions` checks it on the way back in. Everything is in cleartext
        rather than hashed, so a refusal can name what moved instead of reporting that something
        did.

        **The content set is the model-facing OWNERS of the string an optimizer replaces**, which
        is the whole of ``generate_action.signature.instructions``. `docs/PROMPT.md` measures
        those owners on real tasks, and leaving one out is a staleness this cannot see:

        - ``signature`` and ``tools`` (every tool's name and its model-facing docstring, taken
          over the same timed-and-normalised list the build hands dspy).
        - ``output_schema``, the output model's JSON schema. It is interpolated into the prompt,
          measured at 36.9% of one real task's instruction, and a reworded ``Field(description=…)``
          moves the model's output contract while the signature string stays identical.
        - ``execution_instructions``, what the model is told its REPL can do, read off the built
          ``program`` because reading it is the only way and building an interpreter to find out
          would start a container. An artifact compiled under one sandbox otherwise describes that
          sandbox to a run under another.

        ``program`` is REQUIRED for that reason. It defaulted to ``None`` for one round, and since
        the load skips a key the record does not carry, the shortest call wrote the record that
        skipped the sandbox check. A caller writing the record by hand has just compiled a
        program, so asking for it costs nothing.

        **Four things are recorded and NOT compared.** The kit version, because refusing on a
        version bump alone would reject an artifact that is still exactly right. The task's dotted
        name, which is for the refusal message. The task's own ``instructions``: a typo fix there
        should not invalidate every artifact, and a caller who GENERATES that prose, a skills
        manifest being the case the kit itself ships, is the one for whom the difference matters.
        And ``budget``: an operator raising a cap must not invalidate an artifact, but an artifact
        compiled at fifty sub-LM calls and run under five tells the model a budget the kit will cut
        off. All three caps are recorded and only ``max_llm_calls`` reaches the string, as "You
        have max N sub-LLM calls", which is why the trace reports WHICH cap moved rather than that
        one did.

        Both of the last two are reported into the trace instead of refusing, because the one
        thing that must not happen is a difference nobody can see.

        **One owner of the string is in neither list**: dspy's own fixed protocol text. It changes
        between dspy minors, so an artifact compiled under another minor is refused on load from
        the dspy version dspy's own ``save`` records, and the event records that version too.
        """
        # Imported here, not at module scope: `__version__` lives in the package `__init__`,
        # which imports this module lazily to keep `import rlm_harness` dspy-free.
        from . import __version__

        fp: dict[str, Any] = {
            "kit": __version__,
            "task": f"{type(self).__module__}.{type(self).__qualname__}",
            "signature": self.signature,
            "instructions": self.instructions,
            "tools": {t.__name__: (t.__doc__ or "") for t in self._model_facing_tools()},
            "output_schema": self._output_schema(),
            # The kit's own names, not the ones the installed dspy accepts: those come out of
            # `_dspy_compat.rlm_budget_kwargs`, which resolves each cap onto the current spelling,
            # so a dspy that renames one would read here as a changed budget with all three
            # numbers identical.
            "budget": {
                "max_iterations": self._config.max_iterations,
                "max_llm_calls": self._config.max_llm_calls,
                "max_output_chars": self._config.max_output_chars,
            },
        }
        # Recorded only when the read actually yields the text. An object that carries no
        # interpreter factory, a MODULE WRAPPING the RLM being the one a caller reaches for, reads
        # as "" -- and writing that down as the sandbox description would record an absence as a
        # measurement, then refuse the artifact for a sandbox that changed from nothing to
        # something. The key-wise check skips what is absent, so such a state is refused by the
        # predictor-name check instead, which is the mistake that was actually made.
        execution = _dspy_compat.execution_instructions_of(program)
        if execution:
            fp["execution_instructions"] = execution
        return fp

    def _output_schema(self) -> Any:
        """The output model's JSON schema, or a stable marker when pydantic cannot render it.

        ``arbitrary_types_allowed`` with a field pydantic has no schema for raises
        ``PydanticInvalidForJsonSchema``, and such a task builds and RUNS today: raising here
        would mean setting `compiled_instructions` breaks a working task, with a pydantic internal
        that names neither the task nor the field nor the declaration field that reached for it.
        The marker compares equal to itself and never to ``None``, so the pair is still checked;
        what is lost is noticing a change INSIDE an unrenderable model, which is stated here
        rather than left as an absent assertion.
        """
        if self.output_model is None:
            return None
        try:
            return self.output_model.model_json_schema()
        # Broad on purpose: pydantic raises several types here and all of them mean the same
        # thing, that this model has no JSON schema to compare.
        except Exception:
            return {"unrenderable": self.output_model.__name__}


    def _apply_compiled_instructions(self, rlm: Any) -> Any:
        """Apply an optimizer's instruction TEXT to a program the kit just built.

        Only the text, and the kit reads it out of the state file itself rather than calling
        ``rlm.load``. dspy's loader restores the whole predictor: demos, the saved signature's
        field prefixes and descriptions, and any per-predictor ``lm``. So a state file could put
        few-shot examples the kit never built in front of the model and swap the planner's model
        and sampling parameters out from under :class:`~rlm_harness.config.RLMConfig`. "Only the
        TEXT is taken" has to be what the code does, not what the docstring says.

        **A state without a fingerprint is refused.** An optimizer rewrites an instruction
        wholesale, and the string it rewrites ends with dspy's rendered tool documentation, so the
        artifact carries the optimizer's paraphrase of the tools as they were and nothing that
        says which tools those were. Loading it into a build whose tools have moved tells the
        model about behaviour the code no longer has, and the artifact cannot be read to detect
        it: paraphrase defeats every substring check, which is the same trap that made a
        guardrail audit report five deletions when one had happened. The answer is to record the
        question's answer at save time, which :func:`rlm_harness.optimize.save_program` does when
        it is given the task.

        **A load that changes no predictor is refused**, because a silent no-op runs the shipped
        instructions while the caller believes otherwise. A load that changes ONE of them is
        fine: dspy's GEPA selects components round-robin by default, so a winning candidate that
        improved only ``extract`` is an ordinary outcome, not a corner case.
        """
        # `is not None`, so `compiled_instructions=""` is a deliberate "run the shipped prompt",
        # the way `tools=[]` is a deliberate "no tools". A subclass that declares the field needs
        # a kwarg route back to the baseline: that A/B is how anyone decides to keep an artifact.
        path = (
            self._compiled_override
            if self._compiled_override is not None
            else self.compiled_instructions
        )
        if not path:
            return rlm

        state = self._read_compiled_state(path)
        self._check_compiled_dspy(path, state)
        mine = self._check_compiled_fingerprint(path, state, rlm)

        predictors = dict(rlm.named_predictors())
        if not any(
            isinstance(getattr(getattr(p, "signature", None), "instructions", None), str)
            for p in predictors.values()
        ):
            # TypeError, not ValueError: the argument is fine and the INSTALLED dspy is not what
            # this path needs. Same reading as the budget-kwargs TypeError above.
            raise TypeError(
                "compiled_instructions was given, but no predictor of this dspy's RLM exposes a "
                "`signature.instructions` to apply text to. Remove it, or pin a dspy whose RLM "
                "still has that seam."
            )

        applied: dict[str, dict[str, int]] = {}
        for name, predictor in predictors.items():
            saved = state.get(name, {})
            if not isinstance(saved, dict):
                continue
            sig = saved.get("signature")
            text = sig.get("instructions") if isinstance(sig, dict) else None
            if not isinstance(text, str):
                continue
            if not text.strip():
                raise ValueError(
                    f"{path!r} holds an empty instruction for the {name!r} predictor. An empty "
                    "prompt is not a prompt, and applying it would hand the model nothing while "
                    "the caller believes it is running an optimized instruction."
                )
            shipped = predictor.signature.instructions
            if text == shipped:
                continue
            predictor.signature = predictor.signature.with_instructions(text)
            applied[name] = {"shipped_chars": len(shipped), "loaded_chars": len(text)}

        if not applied and not (set(predictors) & set(state)):
            raise ValueError(
                f"{path!r} names none of this build's predictors. It holds "
                f"{sorted(k for k in state if k != 'metadata' and k != _FINGERPRINT_KEY)} and "
                f"this program has {sorted(predictors)}, which is what a state saved from a "
                "MODULE WRAPPING the RLM looks like: dspy prefixes each predictor with the "
                "attribute it hangs off. Save the RLM itself."
            )
        if not applied:
            raise ValueError(
                f"loading {path!r} changed nothing: every predictor's saved instruction is "
                "already what this build ships. A silent no-op would run the shipped "
                "instructions while the caller believes otherwise."
            )

        recorder = current_recorder()
        if recorder is not None:
            fp = state[_FINGERPRINT_KEY]
            caps_moved, caps_unknown = _both_sides(fp.get("budget"), mine.get("budget"))
            # `_dig`, not a chain of `.get`: nothing validates dspy's own `metadata` block, and a
            # truthy non-dict made a chain crash AFTER the text was applied and ONLY when a
            # recorder was active, so a traced run died on a file an untraced run accepted.
            recorder.record(EVENT_COMPILED_INSTRUCTIONS, {
                "source": str(path),
                "compiled_by": fp.get("kit"),
                "compiled_with_dspy": _dig(state, "metadata", "dependency_versions", "dspy"),
                # NOT refusals (see `compiled_fingerprint`), so they have to be legible here: a
                # reader asking what the model was shown needs to know the baseline prose or the
                # budget moved, and a generated instruction such as a skills manifest moves
                # without anyone editing a string. `None` when the record predates the key, which
                # is not the same answer as "unchanged".
                "task_instructions_changed": (
                    None if "instructions" not in fp else fp["instructions"] != self.instructions
                ),
                # The NAMES that moved, not a boolean: only `max_llm_calls` reaches the
                # replaced string ("You have max N sub-LLM calls"), so a boolean here would fire
                # for two caps the model is never told about while every other flag beside it
                # answers "did what the model saw move". Compared per cap and only where BOTH
                # sides carry it, the same rule as `unchecked`: a cap one side lacks has not
                # moved, it is unknown, and `budget_unrecorded` is where that belongs.
                "budget_changed": caps_moved,
                "budget_unrecorded": caps_unknown,
                # Which checked keys were not compared, so a skipped gate is visible rather
                # than silent. Derived from BOTH sides, because the skip is: a caller-supplied
                # interpreter double carries no `execution_instructions`, so the build omits the
                # key and the sandbox gate does not run even though the record carried it.
                "unchecked": sorted(
                    k for k in self._CHECKED_FINGERPRINT_KEYS if k not in fp or k not in mine
                ),
                "applied": applied,
                # Absence from `applied` has three causes a reader cannot separate: the file had
                # no text for that predictor, the text was identical, or the file names a
                # predictor this build does not have. This separates the third.
                "unused_predictors": sorted(
                    k for k in state
                    if k not in predictors and k not in ("metadata", _FINGERPRINT_KEY)
                ),
                # The compile-time dspy is read off the file above; this is the one running now.
                # `trace.py` is dspy-free by invariant and cannot add it, but this module already
                # imports dspy, so the premise is readable rather than inferred from the bound.
                "running_dspy": getattr(dspy, "__version__", None),
            })
        return rlm

    @staticmethod
    def _read_compiled_state(path: str) -> dict:
        """Read the state file, restating both failures in terms of the field that asked for it.

        A bare ``FileNotFoundError`` or ``JSONDecodeError`` out of a build is a puzzle: nothing in
        it says which declaration field reached for a file.
        """
        import json

        try:
            with open(path, encoding="utf-8") as fh:
                state = json.load(fh)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"compiled_instructions={path!r} does not exist. It should be the path "
                "`rlm_harness.optimize.save_program` wrote."
            ) from None
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            # One branch for all three, because the one a reader needs to be told about is the
            # pickle, and a pickle dies on the utf-8 decode rather than on the JSON parse.
            raise ValueError(
                f"compiled_instructions={path!r} is not readable as a dspy JSON state file: "
                f"{type(exc).__name__}: {exc}. `save_program` writes JSON; a `.pkl` state and a "
                "directory are both refused here."
            ) from exc
        if not isinstance(state, dict):
            # ValueError, not the TypeError ruff suggests: the kit's split is that a TypeError
            # means the installed dspy is wrong and a ValueError means the artifact is.
            raise ValueError(  # noqa: TRY004
                f"compiled_instructions={path!r} holds {type(state).__name__}, not a dspy state "
                "object. It should be the path `rlm_harness.optimize.save_program` wrote."
            )
        return state

    @staticmethod
    def _check_compiled_dspy(path: str, state: dict) -> None:
        """Refuse an artifact compiled under another dspy minor.

        An optimizer's text replaces the planner's whole instruction, and that instruction carries
        dspy's own fixed protocol text, which changes between minors (3.5 rewrote it). Loading it
        under another minor would splice that minor's template into this one's prompt. There is no
        override: recompiling is the only way to get text that describes this dspy. A state that
        records no dspy version, or one that cannot be read, passes: the check refuses a known
        mismatch and never guesses one.
        """
        compiled = _dig(state, "metadata", "dependency_versions", "dspy")
        theirs, ours = _dspy_compat.dspy_minor(compiled), _dspy_compat.dspy_minor()
        if theirs is None or ours is None or theirs == ours:
            return
        raise ValueError(
            f"{path!r} was compiled under dspy {compiled}, and this run uses dspy "
            f"{ours[0]}.{ours[1]}. Its text replaces the planner's whole instruction, including the "
            "protocol text dspy writes into it, which differs between dspy minors, so loading it "
            "would describe the other version's protocol to the model. Recompile it under this dspy."
        )

    def _check_compiled_fingerprint(self, path: str, state: dict, program: Any) -> dict[str, Any]:
        """Refuse an artifact compiled against anything the model would be told differently.

        Compared key-wise over :attr:`_CHECKED_FINGERPRINT_KEYS`, and only where both sides carry
        the key: a key added in a later release would otherwise retroactively refuse every
        artifact saved before it, which is a release invalidating work rather than protecting it.
        """
        saved = state.get(_FINGERPRINT_KEY)
        if not isinstance(saved, dict):
            raise ValueError(  # noqa: TRY004  (the artifact is wrong, not the installed dspy)
                f"{path!r} carries no record of what it was compiled against, so there is no way "
                "to tell whether its text describes this task and these tools or an older set. "
                "Re-save it with `save_program(program, path, task=<the task you compiled>)`, "
                "which writes that record, and compiled_instructions will accept it."
            )
        mine = self.compiled_fingerprint(program=program)
        for key in self._CHECKED_FINGERPRINT_KEYS:
            if key not in saved or key not in mine or saved[key] == mine[key]:
                continue
            raise ValueError(f"{path!r} {self._fingerprint_mismatch(key, saved, mine)}")
        return mine

    def _fingerprint_mismatch(self, key: str, saved: dict, mine: dict) -> str:
        """The sentence a refusal needs: what moved, and why the model would be misled by it."""
        if key == "signature":
            return (
                f"was compiled for the signature {saved['signature']!r} (task "
                f"{saved.get('task')!r}), and this task's is {mine['signature']!r}. Its text "
                "describes another task's inputs and outputs, and the tools it was given for "
                "them. Recompile against this task."
            )
        if key == "tools":
            theirs, ours = saved["tools"], mine["tools"]
            if not isinstance(theirs, dict):
                return (
                    "records its tools as "
                    f"{type(theirs).__name__}, not an object of name to description, so what it "
                    "was compiled against cannot be read. Re-save it with `save_program(program, "
                    "path, task=…)`."
                )
            gone = sorted(set(theirs) - set(ours))
            added = sorted(set(ours) - set(theirs))
            moved = sorted(n for n in set(theirs) & set(ours) if theirs[n] != ours[n])
            return (
                f"was compiled against different tool documentation: removed={gone or '[]'}, "
                f"added={added or '[]'}, description changed={moved or '[]'}. The artifact holds "
                "the optimizer's own account of the tools as they were, and it REPLACES the "
                "rendered documentation rather than sitting beside it, so loading it tells the "
                "model about behaviour this code no longer has. A tool description is an "
                "instruction to the model (see docs/PROMPT.md). Recompile against this build."
            )
        if key == "output_schema":
            theirs, ours = saved["output_schema"], mine["output_schema"]
            keys = sorted(
                set(theirs or {}) ^ set(ours or {})
                | {k for k in set(theirs or {}) & set(ours or {}) if theirs[k] != ours[k]}
            ) if isinstance(theirs, dict) and isinstance(ours, dict) else []
            where = f" (differing at {keys})" if keys else ""
            return (
                f"was compiled against a different output schema{where}, so its text describes an "
                "output shape this task no longer asks for. A reworded field description counts, "
                "because the description is what the model reads. Recompile against this build."
            )
        return (
            "was compiled under a sandbox described differently to the model "
            f"({saved[key]!r} then, {mine[key]!r} now), so its text tells the model this REPL can "
            "do what the other one could. Recompile under the sandbox you will run."
        )

    async def arun(self, **inputs: Any) -> Any:
        """Run the task asynchronously, returning the validated output.

        If a :class:`rlm_harness.trace.TraceRecorder` is active in the current
        context, the main LM trajectory and the final result are recorded after
        the run (sub-LM and tool events are recorded live during it).
        """
        # BEFORE `_build_rlm`, because the grant and the instruction note both derive from which
        # inputs were staged, and before anything else sees `inputs`, so no later step can hand
        # dspy a `LargeText` it would try to serialise.
        from .large_text import stage_inputs

        refused = {k: why for k, why in _dspy_compat.RLM_RUNTIME_OPTIONS_REFUSED.items() if k in inputs}
        if refused:
            raise ValueError(
                "RLMTask does not pass these dspy.RLM options: "
                + "; ".join(f"{k!r}: {why}" for k, why in refused.items())
            )
        # Hashed before staging, because staging replaces a `LargeText` with its sandbox path and
        # the digest must be of the text. A value that cannot be hashed loses its digest, not the run.
        bound_digests: dict[str, str] | None = None
        if current_recorder() is not None:
            try:
                bound_digests = _inputs_sha256(inputs)
            except Exception:
                logger.warning("could not hash the task inputs; rlm_setup omits inputs_sha256",
                               exc_info=True)
        inputs, self._staged = stage_inputs(inputs)
        self._view_state = None
        rlm = self._build_rlm()
        view_state = self._install_history_view(rlm)
        # Every SUBMIT dspy rejects becomes a correction of the call that made it. Only with a
        # recorder, and only where dspy's check could be wrapped: without it no check is recorded,
        # so the trace reads as unchecked rather than clean.
        submit_checked = current_recorder() is not None and _dspy_compat.wrap_submit_check(
            rlm, _record_submit_rejection)
        # Two wrappers, and the ORDER is load-bearing.
        #
        # INNER (`_ensure_sub_call_recording`, 1.7.0): make the escalation record itself even when
        # the caller never asked. Without it a plain `dspy.LM` sub_lm emits NO sub_call at all, and
        # a corpus of zeros is indistinguishable from "the model never escalated": an ambiguity
        # that reached a design decision in this repo before it was caught. A caller who wrapped
        # its own sub-LM (for a validate/post-process pipeline) declares `records_sub_call` and is
        # left untouched, so the customisation tier is unaffected.
        #
        # OUTER (`bind_recorder_to_sub_lm`): re-establish the recorder in the CALLING thread, since
        # dspy's llm_query_batched fans the sub-LM across workers. It must stay outermost: its
        # __call__ enters `recorder_scope` and only then calls inward, while the interceptor reads
        # `current_recorder()` at call time. Reversed, the interceptor sees None and SILENTLY skips
        # the record: no error, no event, which is the failure mode hardest to notice.
        #
        # Per-run (this rlm is fresh), so concurrent runs sharing the base sub-LM don't
        # cross-contaminate. Both are skipped entirely when there is no recorder.
        _rec = current_recorder()
        if _rec is not None and getattr(rlm, "sub_lm", None) is not None:
            rlm.sub_lm = bind_recorder_to_sub_lm(_ensure_sub_call_recording(rlm.sub_lm), _rec)
        captured: dict[str, Any] = {}
        # Opened around the whole retry loop, and REUSING a tracker the caller already installed:
        # dspy creates one only when none is set, so installing unconditionally would shadow a
        # consumer's own `with dspy.track_usage(): await task.arun(...)` and hand them zero entries
        # for everything inside -- this kit writing a structural zero into someone else's
        # measurement. Closed in the same `finally` as the interpreter teardown.
        #
        # **Installing it BEFORE `aforward` is also what keeps this run off dspy's own
        # `get_total_tokens()`.** `dspy.Module.__call__`/`acall` auto-total a run when
        # `settings.track_usage` is set AND no tracker is installed yet; entering the scope here
        # means `Predict.acall` inside RLM sees a non-`None` tracker and never takes that branch,
        # and `RLMTask` calls `aforward` DIRECTLY rather than `acall`. That matters because dspy's
        # aggregator merges usage entries with `(current or 0) + (v or 0)`, which raises on a
        # value it cannot add -- so a refactor to `rlm.acall(...)`, or to install this later,
        # would arm a crash that lands AFTER a completed run and discards its result.
        _usage_stack = contextlib.ExitStack()
        tracker = _usage_stack.enter_context(_dspy_compat.usage_tracking())
        # One entry per ATTEMPT. `run_with_retry` re-runs the whole trajectory, and the attempt
        # whose turns reach the trace is NOT always the last: `captured["prediction"]` is
        # last-writer-wins, so a run whose FINAL attempt raises keeps an EARLIER attempt's turns.
        # Scoping usage to "the attempt with the turns" would discard the fatal call's usage --
        # the one number this records at all.
        attempt_usage: list[dict[str, Any]] = []
        # What each attempt's planner calls were shown, keyed by attempt index. Staged per attempt
        # because the attempt whose turns reach the trace (`captured["attempt"]`) is not always the
        # last, and one attempt's prompt beside another attempt's turns is a wrong training record.
        attempt_calls: dict[int, list[dict[str, Any]]] = {}
        roles = _dspy_compat.rlm_predictor_roles(rlm)
        # Counted on its own rather than as `len(attempt_usage)`, which grows only when a usage
        # tracker exists: without one every attempt would be 0 and overwrite the recorded one.
        attempts_started = [0]

        async def runner() -> Any:
            # Capture each turn's LIVE timestamp as dspy parses it, so the post-hoc
            # record_main_trajectory can backfill real per-turn ts. begin_main_capture resets the
            # buffer per attempt (a retry re-runs the RLM; only the final attempt is recorded).
            recorder = current_recorder()
            if recorder is not None and hasattr(recorder, "begin_main_capture"):
                recorder.begin_main_capture()
            index = attempts_started[0]
            attempts_started[0] += 1
            baseline = _dspy_compat.usage_baseline(tracker) if tracker is not None else {}
            # Where a `record_correction` made during this attempt points. Reset when the attempt
            # ends, so a correction made after the run returns is never pinned to its last call.
            position = _CallPosition(index)
            position_token = _position.set(position)
            capture = (_StepCapture(roles, tracker, view_state, position, recorder)
                       if recorder is not None and roles else None)
            if capture is not None:
                attempt_calls[index] = capture.calls
            if submit_checked:
                _record_submit_check(False)
            try:
                with _live_main_timing(recorder, (capture,) if capture is not None else ()):
                    # Inputs ONLY: the interpreter reaches dspy through the constructor factory
                    # `_build_rlm` passes, and `aforward` takes its options by keyword.
                    prediction = await rlm.aforward(**inputs)
                if submit_checked:
                    # Completed only when the attempt returns: a raising attempt stays incomplete.
                    _record_submit_check(True)
                captured["prediction"] = prediction
                captured["attempt"] = index
                return prediction
            finally:
                with contextlib.suppress(ValueError):
                    _position.reset(position_token)
                # In a `finally`, because the RAISING attempt is the entire point -- read after
                # the call returns and its slice is lost with the exception.
                if tracker is not None:
                    # Appended UNCONDITIONALLY: `index` is `len(attempt_usage)`, so skipping an
                    # attempt that recorded no calls would hand the NEXT attempt the same index.
                    # An attempt with no calls is also a fact worth keeping -- it failed before
                    # reaching the LM.
                    attempt_usage.append(
                        {"attempt": index, "calls": _dspy_compat.usage_since(tracker, baseline)}
                    )

        def _composed() -> dict[str, Any] | None:
            """The recorded attempt's capture as payloads, or `None` (a thinner trace) on any error.

            Errors are logged, never raised: this also runs on the failure path, where a bookkeeping
            error must neither lose the trajectory nor replace the run's own exception.
            """
            index = captured.get("attempt")
            calls = attempt_calls.get(index) if index is not None else None
            if not calls:
                return None
            try:
                trajectory = getattr(captured["prediction"], "trajectory", None) or []
                return _compose_capture(
                    rlm, calls, list(trajectory), attempt=index, run_tag=self._run_tag,
                    inputs_sha256=bound_digests,
                    lms={"main": dspy.settings.lm, "sub": self._sub_lm},
                    prediction=captured["prediction"],
                    history_view=view_state.described if view_state is not None else None,
                )
            except Exception:
                logger.warning("could not compose the step capture; the trace keeps turns only",
                               exc_info=True)
                return None

        def _stage_budgets_and_usage() -> None:
            """Fold the applied caps and the per-attempt usage into `run_end`.

            Called on the success AND failure paths: the failure path is the one this exists for.
            Which attempt's turns reached the trace is resolvable only HERE, after the loop --
            `captured["prediction"]` is last-writer-wins, so an attempt that produced a prediction
            may still have had its turns overwritten by a later one. A flag stamped per attempt
            would mark BOTH, telling a reader the usage and the turns agree when they do not.
            """
            rec = current_recorder()
            if rec is None:
                return
            with contextlib.suppress(Exception):
                budgets = _applied_budgets(
                    self._sub_lm, self._config, getattr(self, "_budget_caps_dropped", False)
                )
                if budgets and hasattr(rec, "note_budgets"):
                    rec.note_budgets(budgets)
                applied = _applied_dspy_settings(self._sub_lm)
                if applied and hasattr(rec, "note_dspy_settings"):
                    rec.note_dspy_settings(applied)
                if attempt_usage and hasattr(rec, "note_usage"):
                    recorded = captured.get("attempt")
                    for entry in attempt_usage:
                        entry["turns_recorded"] = entry["attempt"] == recorded
                    rec.note_usage(attempt_usage)

        try:
            try:
                result = await run_with_retry(
                    runner,
                    output_field=self.output_field,
                    output_model=self.output_model,
                    max_retries=self._max_retries,
                    logger=logger,
                    # A SandboxCancelled means a caller explicitly asked for this run to
                    # STOP: retrying would transparently respawn the sandbox and restart
                    # the whole trajectory from scratch, silently absorbing the cancel.
                    # A HistoryViewError is deterministic: the same history gives the same
                    # failure, so a retry would only spend the budget again.
                    non_retryable=(SandboxCancelled, HistoryViewError),
                    # An LM error dspy itself calls non-retryable (auth/billing/config/
                    # invalid-request/unsupported-model) burns the whole retry budget
                    # re-running the same doomed trajectory for nothing. Fails fast instead,
                    # except ContextWindowExceededError: see is_fast_fail_lm_error's docstring
                    # for why that one keeps retrying.
                    is_fast_fail=_dspy_compat.is_fast_fail_lm_error,
                )
            except Exception:
                # The run FAILED (e.g. the result never coerced into output_model after the retry
                # budget). Still record the LAST attempt's trajectory so the failed run is
                # navigable/debuggable: recording only on success left a failed run with ZERO
                # main_steps, blind on the planner side (exactly when you most need to see what it
                # did). We do NOT record a result (there is none); run_end already carries the error,
                # and every reader keys success off the RESULT event, so the run stays correctly
                # "failed" and the SFT keep-filter (complete+valid) still excludes it. Then re-raise.
                recorder = current_recorder()
                if recorder is not None and "prediction" in captured:
                    recorder.record_main_trajectory(
                        captured["prediction"], capture=_composed())
                _stage_budgets_and_usage()
                raise

            recorder = current_recorder()
            if recorder is not None:
                if "prediction" in captured:
                    recorder.record_main_trajectory(
                        captured["prediction"], capture=_composed())
                recorder.record_result(result)
            _stage_budgets_and_usage()
            return result
        finally:
            self._teardown_interpreter()
            _usage_stack.close()

    def _install_history_view(self, rlm: Any) -> _ViewState:
        """Route both predictors' calls through this run's history view.

        Installed for every task: even without a policy or a ``turn_note`` override, the planner's
        earlier turns are sent without their ``variables_info`` (``_dspy_compat.HISTORY_INPUTS``).
        Such a task otherwise sends what dspy builds.
        """
        policy = self.resolved_history_policy
        notes = self._notes_declared()
        if notes and TURN_NOTE_FIELD in rlm.signature.input_fields:
            raise ValueError(
                f"{type(self).__name__} declares an input field named {TURN_NOTE_FIELD!r}, which is "
                "the field the kit sends turn notes in; rename the input field")
        described = None
        if policy is not None:
            try:
                described = json.loads(json.dumps(policy.describe()))
            except Exception as exc:
                raise HistoryViewError(
                    f"history policy {getattr(policy, 'name', None)!r} cannot describe itself as JSON "
                    f"for the trace: {type(exc).__name__}: {exc}") from exc
        budgets = _dspy_compat.rlm_budget_values(rlm)
        state = _ViewState(policy, self.turn_note if notes else None,
                           int(budgets.get("max_iterations") or 0),
                           int(budgets.get("max_output_chars") or 10_000))
        state.described = described
        for role, predictor in _dspy_compat.rlm_predictor_roles(rlm).items():
            _dspy_compat.install_call_transform(predictor, state.transform(role, predictor))
        self._view_state = state
        return state

    def _teardown_interpreter(self) -> None:
        """Shut down the sandbox interpreter built for this run, if any.

        dspy shuts down whatever ``interpreter_factory`` returns, once per forward pass, so what
        this method owns depends on the path.

        So on the STRING path dspy is the shutdown point and this method re-shuts the eagerly built
        one, which is harmless because both kinds' ``shutdown()`` are idempotent (``PythonInterpreter``
        nulls ``deno_process``; ``ContainerInterpreter`` nulls ``_sandbox`` and returns early) and
        because the ``except Exception`` below would absorb it anyway. On the INJECTED path this stays the
        SINGLE shutdown: dspy is handed ``sandbox.caller_owned(…)``, whose ``shutdown()`` is a
        no-op, so the caller's own object reaches here intact.

        Best-effort either way: a mock interpreter's ``shutdown`` is a no-op, and a teardown failure
        must never mask the run's result or exception.
        """
        interp = getattr(self, "_built_interpreter", None)
        if interp is None:
            return
        self._built_interpreter = None
        shutdown = getattr(interp, "shutdown", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                logger.debug("interpreter shutdown raised; ignoring", exc_info=True)

    def run(self, **inputs: Any) -> Any:
        """Synchronous convenience wrapper around :meth:`arun` for scripts.

        Do not call this from inside a running event loop; use ``arun`` there.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(**inputs))
        raise RuntimeError(
            "RLMTask.run() cannot be called from a running event loop; "
            "await RLMTask.arun() instead."
        )
