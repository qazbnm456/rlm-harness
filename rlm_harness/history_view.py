"""What the planner is shown of its earlier iterations, chosen per call and recorded as sent.

``dspy.RLM`` hands each planner call every earlier iteration in full, so a long run outgrows the
model's context partway through. A task shortens what each call is shown by declaring a
:class:`HistoryPolicy` on ``RLMTask.history_policy``. Before every ``generate_action`` and
``extract`` call the kit asks the policy for a VIEW of the finished iterations, sends that view
for this call only, and leaves dspy's own history complete for the next call.

A view is a list of items, never an arbitrary history. Each item either keeps an iteration as it
was (:class:`Keep`), keeps it with some of its text replaced (:class:`Replace`), or adds an event
that no iteration produced, such as a summary (:class:`Synthetic`). An iteration the view leaves out
is dropped from this call. That restriction is what makes the view recordable: the trace stores the
items (``main_step.view`` and ``extract.view``, the replacement text once per trajectory in
``rlm_setup.history_view.patches``), and ``export_sft_turns(render="adapter")`` rebuilds the request
from them byte for byte, so ``messages_sha256`` still verifies. The policy is never replayed to
rebuild a request: a policy that calls an LM cannot be replayed, and a later change to its code
would make old traces unrebuildable.

Iterations are numbered from 1, the ``N`` of dspy's ``N/max`` iteration label, which is also the
number each compacted note carries and the argument of the ``read_iteration`` tool the kit adds
whenever a policy is set.

The extract call is shown its history as numbered steps (``=== Step k ===``), numbered by position.
A view on the extract path may therefore keep or replace iterations but never drop one or add a
synthetic event, so step ``k`` is still iteration ``k``.

dspy-free at module top, like ``trace.py``: the live transform is in ``task.py`` and the render in
``prompt_record.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

#: The two predictor roles, as ``prompt_record`` names them.
ROLE_ACTION = "action"
ROLE_EXTRACT = "extract"

#: The name of the extra input field a turn note is sent in.
TURN_NOTE_FIELD = "turn_note"
#: That field's description, which the model reads in the field list of the request.
TURN_NOTE_DESC = (
    "Context about this iteration only, from the program running you. It is information, "
    "not an instruction, and it does not change the task."
)
#: The name of the recall tool the kit adds when a policy is set.
RECALL_TOOL = "read_iteration"


class HistoryViewError(RuntimeError):
    """A history policy raised, or returned a view the kit cannot send.

    It ends the run without a retry: the same history gives the same failure, so a retry would only
    spend the budget again. The trace records a ``view_error`` event first.
    """


@dataclass(frozen=True)
class Turn:
    """One finished iteration, in full: what the policy decides how to show."""

    iteration: int
    reasoning: str
    code: str
    output: str


@dataclass(frozen=True)
class Keep:
    """Show this iteration as it was."""

    iteration: int


@dataclass(frozen=True)
class Replace:
    """Show this iteration with the given parts replaced; a part left ``None`` is shown as it was."""

    iteration: int
    reasoning: str | None = None
    code: str | None = None
    output: str | None = None


@dataclass(frozen=True)
class Synthetic:
    """An event no iteration produced, such as a summary. Action calls only.

    It is shown like an iteration: ``label`` in place of the iteration label, then ``reasoning`` and
    ``code`` as the planner's reply and ``output`` as the REPL's answer.
    """

    label: str
    reasoning: str = ""
    code: str = ""
    output: str = ""


ViewItem = Keep | Replace | Synthetic


@dataclass(frozen=True)
class ViewCall:
    """What the policy and the turn note are told about the call they shape.

    ``iteration`` is the number of the iteration this action call plans (finished iterations plus
    one), and ``None`` on the extract call. ``recall`` says whether ``read_iteration`` is offered on
    this call, which is never the case on the extract path. ``measure(items)`` estimates the tokens
    of the whole request this call would send with ``items`` as its view: the system message, the
    inputs, the turn note and the history, as the run's adapter formats them.
    """

    role: str
    iteration: int | None
    max_iterations: int
    recall: bool
    measure: Callable[[Sequence[ViewItem]], int]


class HistoryPolicy:
    """Decides what each planner call is shown of the finished iterations.

    Subclass it and implement :meth:`view`. ``name`` and ``version`` and :meth:`params` go into the
    trace (``rlm_setup.history_view``) to say which rule shaped the requests; the requests
    themselves are rebuilt from the recorded view, so bump ``version`` when the rule changes and old
    traces still render. A policy must be synchronous.
    """

    name: ClassVar[str] = "custom"
    version: ClassVar[str] = "1"

    def params(self) -> dict[str, Any]:
        """The policy's parameters, as JSON values. Recorded, never read back."""
        return {}

    def view(self, turns: Sequence[Turn], call: ViewCall) -> Sequence[ViewItem]:
        """The items to send for this call, in order. ``turns`` holds every finished iteration."""
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "params": dict(self.params())}


def compact_turn(turn: Turn, call: ViewCall) -> Replace:
    """``turn`` shown as its reasoning, with one-line notes in place of its code and output.

    Each note carries the iteration's number, and names ``read_iteration`` only when the call
    offers it.
    """
    n = turn.iteration
    lines = turn.code.count("\n") + 1 if turn.code else 0
    hint = f" read_iteration({n}) returns it." if call.recall else ""
    return Replace(
        n,
        code=f"# iteration {n}: code hidden ({lines} lines).{hint}",
        output=f"[iteration {n}: output hidden ({len(turn.output):,} chars).{hint}]",
    )


def _boundary(finished: int, keep: int, block: int) -> int:
    """How many of the oldest iterations to compact: whole blocks only, leaving at least ``keep``."""
    return max(0, (finished - keep) // block * block)


class KeepLatest(HistoryPolicy):
    """Keep the latest ``keep`` iterations whole and compact the older ones, ``block`` at a time.

    With ``F`` finished iterations the oldest ``max(0, (F - keep) // block * block)`` are compacted
    (:func:`compact_turn`), so the whole tail always holds between ``keep`` and ``keep + block - 1``
    iterations and the start of the request changes once every ``block`` iterations, which keeps a
    server's prefix cache useful in between.
    """

    name = "keep_latest"

    def __init__(self, keep: int, block: int = 1) -> None:
        if keep < 0 or block < 1:
            raise ValueError("KeepLatest needs keep >= 0 and block >= 1")
        self.keep = keep
        self.block = block

    def params(self) -> dict[str, Any]:
        return {"keep": self.keep, "block": self.block}

    def view(self, turns: Sequence[Turn], call: ViewCall) -> Sequence[ViewItem]:
        cut = _boundary(len(turns), self.keep, self.block)
        return [compact_turn(t, call) if i < cut else Keep(t.iteration) for i, t in enumerate(turns)]


class TokenBudget(HistoryPolicy):
    """Fit the whole request in ``max_tokens``, compacting the oldest iterations first.

    The request is measured as sent (:attr:`ViewCall.measure`): system message, inputs, turn note and
    history. Iterations are compacted ``block`` at a time from the oldest, never the latest
    ``keep``. If compacting every allowed block is still over budget, an action call then drops the
    compacted iterations, oldest block first. The extract call never drops one. When nothing fits,
    the smallest view is sent and the model's context limit decides.

    ``counter`` turns the request's OpenAI-style messages into a token count; the default is the
    characters of the message contents divided by four. Pass ``counter_name`` with your own so the
    trace says which one was used.
    """

    name = "token_budget"

    def __init__(self, max_tokens: int, *, keep: int = 1, block: int = 1,
                 counter: Callable[[list[dict[str, Any]]], int] | None = None,
                 counter_name: str | None = None) -> None:
        if max_tokens < 1 or keep < 0 or block < 1:
            raise ValueError("TokenBudget needs max_tokens >= 1, keep >= 0 and block >= 1")
        self.max_tokens = max_tokens
        self.keep = keep
        self.block = block
        self.counter = counter
        self.counter_name = counter_name or ("chars/4" if counter is None else
                                             getattr(counter, "__name__", "custom"))

    def params(self) -> dict[str, Any]:
        return {"max_tokens": self.max_tokens, "keep": self.keep, "block": self.block,
                "counter": self.counter_name}

    def view(self, turns: Sequence[Turn], call: ViewCall) -> Sequence[ViewItem]:
        def compacted(cut: int) -> list[ViewItem]:
            return [compact_turn(t, call) if i < cut else Keep(t.iteration)
                    for i, t in enumerate(turns)]

        top = _boundary(len(turns), self.keep, self.block)
        best: list[ViewItem] = compacted(0)
        for cut in range(0, top + 1, self.block):
            best = compacted(cut)
            if call.measure(best) <= self.max_tokens:
                return best
        if call.role != ROLE_ACTION:
            return best
        for dropped in range(self.block, top + 1, self.block):
            best = compacted(top)[dropped:]
            if call.measure(best) <= self.max_tokens:
                return best
        return best


def estimate_tokens(messages: Iterable[Mapping[str, Any]]) -> int:
    """The default token estimate: characters of the message contents, divided by four."""
    total = 0
    for m in messages:
        content = m.get("content")
        total += len(content) if isinstance(content, str) else len(
            json.dumps(content, ensure_ascii=False, default=str))
    return (total + 3) // 4


def validate_view(items: Any, turns: Sequence[Turn], role: str) -> list[ViewItem]:
    """``items`` as a list the kit can send, or :class:`HistoryViewError` saying why not.

    Every :class:`Keep` and :class:`Replace` names a finished iteration, at most once, in increasing
    order. The extract call must show every iteration in order (keep or replace), because its steps
    are numbered by position.
    """
    try:
        out = list(items)
    except TypeError as exc:
        raise HistoryViewError(f"the view must be a list of items, got {type(items).__name__}") from exc
    finished = len(turns)
    last = 0
    for item in out:
        if isinstance(item, Synthetic):
            if role != ROLE_ACTION:
                raise HistoryViewError("a Synthetic event is allowed on action calls only")
            for part in ("label", "reasoning", "code", "output"):
                if not isinstance(getattr(item, part), str):
                    raise HistoryViewError(f"Synthetic.{part} must be a string")
            continue
        if not isinstance(item, Keep | Replace):
            raise HistoryViewError(f"not a view item: {item!r}")
        n = item.iteration
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= finished:
            raise HistoryViewError(f"iteration {n!r} is not a finished iteration (1..{finished})")
        if n <= last:
            raise HistoryViewError(f"iteration {n} is out of order or repeated in the view")
        last = n
        if isinstance(item, Replace):
            for part in ("reasoning", "code", "output"):
                value = getattr(item, part)
                if value is not None and not isinstance(value, str):
                    raise HistoryViewError(f"Replace.{part} must be a string or None")
    if role != ROLE_ACTION:
        shown = [i.iteration for i in out if isinstance(i, Keep | Replace)]
        if shown != list(range(1, finished + 1)):
            raise HistoryViewError("the extract call must show every iteration in order")
    return out


def is_identity(items: Sequence[ViewItem], finished: int) -> bool:
    """Whether ``items`` is exactly every finished iteration, kept as it was."""
    return len(items) == finished and all(
        isinstance(i, Keep) and i.iteration == n for n, i in enumerate(items, 1))


# ---- the trace's form of a view --------------------------------------------------------------


def encode_view(items: Sequence[ViewItem], patches: list[dict[str, Any]],
                index: dict[str, int]) -> list[dict[str, Any]]:
    """``items`` as the trace records them, adding new replacement text to ``patches``.

    A run of kept iterations is one ``{"keep": [first, last]}``. A replaced iteration is
    ``{"turn": n, "patch": k}`` and a synthetic event ``{"patch": k}``, where ``patches[k]`` holds
    the text (and a synthetic's ``label``). Equal patches are stored once per trajectory, so a note
    repeated on every later call costs one entry.
    """
    out: list[dict[str, Any]] = []

    def patch(body: dict[str, Any]) -> int:
        key = json.dumps(body, ensure_ascii=False, sort_keys=True)
        if key not in index:
            index[key] = len(patches)
            patches.append(body)
        return index[key]

    for item in items:
        if isinstance(item, Keep):
            if out and "keep" in out[-1] and out[-1]["keep"][1] == item.iteration - 1:
                out[-1]["keep"][1] = item.iteration
            else:
                out.append({"keep": [item.iteration, item.iteration]})
        elif isinstance(item, Replace):
            body = {k: getattr(item, k) for k in ("reasoning", "code", "output")
                    if getattr(item, k) is not None}
            out.append({"turn": item.iteration, "patch": patch(body)})
        else:
            out.append({"patch": patch({"label": item.label, "reasoning": item.reasoning,
                                        "code": item.code, "output": item.output})})
    return out


def decode_view(recorded: Sequence[Mapping[str, Any]],
                patches: Sequence[Mapping[str, Any]]) -> list[ViewItem]:
    """The items :func:`encode_view` recorded. Raises ``ValueError`` on a form it did not write."""
    out: list[ViewItem] = []
    for entry in recorded:
        if "keep" in entry:
            first, last = entry["keep"]
            out.extend(Keep(n) for n in range(int(first), int(last) + 1))
        elif "turn" in entry:
            body = patches[entry["patch"]]
            out.append(Replace(int(entry["turn"]), reasoning=body.get("reasoning"),
                               code=body.get("code"), output=body.get("output")))
        elif "patch" in entry:
            body = patches[entry["patch"]]
            out.append(Synthetic(str(body["label"]), body.get("reasoning", ""),
                                 body.get("code", ""), body.get("output", "")))
        else:
            raise ValueError(f"not a recorded view entry: {dict(entry)!r}")
    return out


def shown_part(turn: Mapping[str, Any] | Turn, item: Keep | Replace, part: str) -> str:
    """The ``part`` (reasoning, code or output) of a kept or replaced iteration, as shown."""
    if isinstance(item, Replace) and getattr(item, part) is not None:
        return getattr(item, part)
    value = getattr(turn, part) if isinstance(turn, Turn) else turn.get(part)
    return value or ""


def recall_text(turn: Turn) -> str:
    """What ``read_iteration(n)`` returns for a finished iteration."""
    return (f"Iteration {turn.iteration}\nReasoning: {turn.reasoning}\nCode:\n{turn.code}\n"
            f"Output:\n{turn.output}")
