"""What changed, repaired, judged or rejected a run's model output, read back from its trace.

The writers are :func:`rlm_harness.trace.record_correction` and
:func:`rlm_harness.trace.record_correction_check`. This module reads what they wrote, adds the two
repairs the kit already records on every call (``parse_wrapped``, and ``code_raw`` beside a turn
whose code dspy stripped of its fences), and groups the result for one exported record. It records
facts and applies no policy: which corrections disqualify a training target is the trainer's
decision.

A trace written before 2.2.0 has no ``run_start.provenance``, so ``known`` is ``False``: nothing
there says whether a correction happened. The repairs derived from per-call fields are still listed,
because those fields are facts whatever version wrote them.

dspy-free, like ``trace.py``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .trace import (
    EVENT_CORRECTION,
    EVENT_CORRECTION_CHECK,
    EVENT_EXTRACT,
    EVENT_MAIN_STEP,
    EVENT_RUN_START,
    group_by_run,
)

#: How a correction entered the list: written by an actor, or derived from a per-call field.
SOURCE_RECORDED = "recorded"
SOURCE_DERIVED = "derived"


def _derived(role: str, p: dict) -> list[dict]:
    """The repairs a call's own fields record, as corrections of that call."""
    where: dict[str, Any] = {"scope": "turn", "attempt": p.get("attempt"), "role": role}
    if p.get("call_key") is not None:
        where["call_key"] = p["call_key"]
    if role == "action":
        where["turn"] = p.get("turn")
    out = []
    if p.get("parse_wrapped"):
        out.append({"actor": "adapter", "kind": "format_repair", "reason": "brace_wrap",
                    "applied": True, **where, "source": SOURCE_DERIVED,
                    "derived_from": "parse_wrapped"})
    if role == "action":
        repair = _code_repair(p.get("code_raw"), p.get("code"))
        if repair is not None:
            kind, reason = repair
            out.append({"actor": "adapter", "kind": kind, "reason": reason, "applied": True,
                        **where, "source": SOURCE_DERIVED, "derived_from": "code_raw"})
    return out


def _code_repair(raw: Any, code: Any) -> tuple[str, str] | None:
    """What dspy's fence extraction did to the code the model wrote, if it changed anything.

    The kit records ``code_raw`` whenever the executed ``code`` differs from it, and dspy strips
    surrounding whitespace before anything else, so most ``code_raw`` values differ only by a
    trailing newline: no repair. A reply whose code is exactly what its outer fence lines enclose
    had only those fences removed (``code_fence_strip``). Any other difference means dspy took the
    first fenced block out of a longer text, which can sit inside the model's own string literal,
    so what ran is not what the model wrote (``content_change`` / ``code_fence_extract``).
    """
    if not isinstance(raw, str) or not isinstance(code, str):
        return None
    raw = raw.strip()
    if raw == code.strip():
        return None
    lines = raw.splitlines()
    while len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        lines = lines[1:-1]
    if lines != raw.splitlines() and "\n".join(lines).strip() == code.strip():
        return "format_repair", "code_fence_strip"
    return "content_change", "code_fence_extract"


def run_corrections(events: Iterable[dict]) -> dict:
    """One run's corrections and correction checks, in the order they were written.

    Returns ``{"known", "corrections", "checks"}``. ``known`` is whether the kit that wrote the run
    records corrections at all (``run_start.provenance``). Each correction is its event payload plus
    ``source``: ``recorded``, or ``derived`` with ``derived_from`` naming the per-call field it came
    from. A ``known`` run with no corrections and no completed check was not checked by any actor
    that records one, which is a different fact from a clean check.

    **Single-run**: pass one run's events, or use :func:`run_corrections_by_run`. Events of more
    than one run raise ``ValueError``, because merging them would attribute one run's correction to
    another.
    """
    events = list(events)
    runs = {e.get("run_id") for e in events}
    if len(runs) > 1:
        raise ValueError(f"run_corrections reads one run, and these events hold {len(runs)}; "
                         "use run_corrections_by_run")
    return _collect(events)


def _collect(events: list[dict]) -> dict:
    """:func:`run_corrections` without the single-run check.

    The exporters take a run's events as the caller grouped them, and they have always accepted a
    group that holds another run's events too; they read corrections the same way.
    """
    known = any(e.get("type") == EVENT_RUN_START
                and (e.get("payload") or {}).get("provenance") is not None for e in events)
    corrections: list[dict] = []
    checks: list[dict] = []
    for e in events:
        t, p = e.get("type"), e.get("payload") or {}
        if t == EVENT_CORRECTION:
            corrections.append({**p, "source": SOURCE_RECORDED})
        elif t == EVENT_CORRECTION_CHECK:
            checks.append(dict(p))
        elif t == EVENT_MAIN_STEP:
            corrections.extend(_derived("action", p))
        elif t == EVENT_EXTRACT:
            corrections.extend(_derived("extract", p))
    return {"known": known, "corrections": corrections, "checks": checks}


def run_corrections_by_run(events: Iterable[dict]) -> dict[str, dict]:
    """:func:`run_corrections` per ``run_id``."""
    return {rid: run_corrections(evs) for rid, evs in group_by_run(events).items()}


def _is_call(c: dict, *, attempt: Any, role: str | None, call_key: str | None,
             turn: Any) -> bool:
    """Whether a turn-scope correction names this call.

    On ``call_key`` when both sides carry one. A derived correction of a trace written before
    ``call_key`` existed came from the call's own payload, so it is matched on that payload's role
    and turn instead; nothing is matched on order or time.
    """
    if c.get("scope") != "turn" or c.get("attempt") != attempt or role is None:
        return False
    if c.get("call_key") is not None and call_key is not None:
        return c["call_key"] == call_key
    if c.get("source") != SOURCE_DERIVED or c.get("role") != role:
        return False
    return role == "extract" or c.get("turn") == turn


def provenance_of(record_corrections: dict, *, attempt: Any, role: str | None = None,
                  call_key: str | None = None, turn: Any = None) -> dict:
    """``record_corrections`` (from :func:`run_corrections`) grouped for one call of one attempt.

    ``turn`` holds the corrections of this call, ``attempt`` the rest of this attempt's (other calls'
    and attempt scope), ``other_attempts`` those of attempts whose turns did not reach the export,
    and ``artifact`` and ``run`` the run's corrections at those scopes. ``checks`` and ``known`` are
    the run's. With ``role=None`` nothing is this call's, which is the grouping for a record no call
    produced.
    """
    groups: dict[str, list[dict]] = {"turn": [], "attempt": [], "other_attempts": [],
                                     "artifact": [], "run": []}
    for c in record_corrections["corrections"]:
        scope = c.get("scope")
        if scope in ("artifact", "run"):
            groups[scope].append(c)
        elif c.get("attempt") != attempt:
            groups["other_attempts"].append(c)
        elif _is_call(c, attempt=attempt, role=role, call_key=call_key, turn=turn):
            groups["turn"].append(c)
        else:
            groups["attempt"].append(c)
    return {"known": record_corrections["known"], **groups,
            "checks": list(record_corrections["checks"])}
