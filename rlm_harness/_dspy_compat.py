"""Shims for ``dspy``'s ``RLM``, interpreter and LM APIs, resolved by introspection in ONE place.

PRIVATE (``_``-prefixed): not part of the public surface, may change without notice.

**Why this module exists.** The kit supports one dspy minor at a time (``dspy>=3.5.0,<3.6.0``), and
each dspy minor so far has renamed or removed something the kit uses, often silently: a kwarg that
moves, a recoverable error class that becomes terminal, a predictor whose fields change. So every
dspy fact the kit depends on lives here, at ONE introspected call site, and
``tests/test_dspy_compat.py`` asserts each shim's contract against the installed dspy, so the next
rename is a one-line change here plus a red test instead of a silent behaviour change in someone's
rollout. Do not collapse a shim into its call site just because it currently resolves one answer.

The interpreter seam is the FACTORY, passed to the ``RLM(...)`` constructor
(:func:`interpreter_kwargs`); ``task.py`` calls ``await rlm.aforward(**inputs)`` with nothing
positional. A dspy that moved the seam again fails LOUDLY (a ``TypeError`` from the constructor)
rather than auto-adapting, and ``.github/workflows/dspy-latest.yml`` is what catches it.

This module must stay importable without dspy (its module top is dspy-free); every lookup imports
dspy lazily and is cached, since the installed dspy cannot change mid-process.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import inspect
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from typing import Any

# Canonical kit name -> the dspy kwarg names that have carried it, NEWEST FIRST.
# Probing in this order means a future rename only needs a new entry at the front.
_BUDGET_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("max_iterations", ("max_iters",)),
    ("max_llm_calls", ("max_llm_calls",)),
    ("max_output_chars", ("max_output_chars",)),
)


@lru_cache(maxsize=1)
def _rlm_init_signature() -> inspect.Signature | None:
    """``dspy.RLM.__init__``'s signature, or ``None`` if it cannot be read."""
    try:
        import dspy

        return inspect.signature(dspy.RLM.__init__)
    except Exception:  # pragma: no cover - defensive: a future dspy may not introspect
        return None


@lru_cache(maxsize=1)
def _rlm_init_params() -> frozenset[str]:
    sig = _rlm_init_signature()
    return frozenset(sig.parameters) if sig is not None else frozenset()


@lru_cache(maxsize=1)
def _rlm_init_takes_var_keyword() -> bool:
    """True if ``RLM.__init__`` has a ``**kwargs``, i.e. name probing proves nothing."""
    sig = _rlm_init_signature()
    if sig is None:
        return False
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


#: The ``RLM(...)`` kwarg that SUPPLIES the interpreter, NEWEST FIRST. Same probing shape as
#: ``_BUDGET_ALIASES``: the next rename is one entry here plus a red test.
_INTERPRETER_FACTORY_ALIASES: tuple[str, ...] = ("interpreter_factory",)


@lru_cache(maxsize=1)
def _interpreter_factory_param() -> str | None:
    params = _rlm_init_params()
    for name in _INTERPRETER_FACTORY_ALIASES:
        if name in params:
            return name
    if _rlm_init_takes_var_keyword() or not params:
        return _INTERPRETER_FACTORY_ALIASES[0]
    return None


def interpreter_kwargs(factory: Any, *, execution_instructions: str = "") -> dict[str, Any]:
    """``RLM(...)`` kwargs that SUPPLY the kit's interpreter and describe it to the model.

    The factory is dspy's only seam for an interpreter: ``forward``/``aforward`` take none.

    **Ownership.** dspy calls this factory once per forward pass and shuts down whatever it returns
    (``RLM._interpreter_context``: ``factory()``, then ``interpreter.shutdown()`` in a ``finally``).
    So CREATION stays the kit's, which is what keeps ``sandbox.build_interpreter``'s guard on every
    pass, and dspy is the SHUTDOWN point for an interpreter it was handed. A CALLER-SUPPLIED double is
    the exception: it goes out through ``sandbox.caller_owned``, whose ``shutdown()`` is a no-op, so
    ``RLMTask._teardown_interpreter`` stays its single shutdown.

    The same object carries ``execution_instructions``, which dspy reads off the factory and renders
    into the action prompt; without it every run is described to the model as Pyodide. dspy invokes
    the factory unconditionally, so it must be a real factory, never a metadata carrier.

    **Raises rather than returning ``{}``.** A silently dropped factory means dspy builds its own bare
    ``PythonInterpreter`` and the run continues with no watchdog, no JSON-literal aliases, no
    container boundary and no insecure-interpreter guard: exactly the silent degradation this module
    exists to prevent.
    """
    name = _interpreter_factory_param()
    if name is None:
        raise RuntimeError(
            "the installed dspy accepts no interpreter_factory on RLM(...), so rlm-harness "
            "cannot supply its own sandbox and would silently run without its guard. Update "
            "rlm_harness._dspy_compat._INTERPRETER_FACTORY_ALIASES."
        )
    if execution_instructions.strip():
        factory.execution_instructions = execution_instructions
    return {name: factory}


def execution_instructions_of(program: Any) -> str:
    """Read back what :func:`interpreter_kwargs` wrote onto the program's interpreter factory.

    The attribute dspy keeps the factory under is private and has had several names, which is
    exactly the difference this module exists to absorb: the same alias list that found the
    parameter name finds it again here. Returns ``""`` when the installed dspy does not render
    execution instructions at all, so a caller cannot tell "not rendered" from "empty" and does
    not need to.

    The text matters to a caller because it is prompt: it is what the model is told its REPL can
    do, and an optimized instruction that replaces the whole string carries a copy of it.
    """
    for alias in _INTERPRETER_FACTORY_ALIASES:
        factory = getattr(program, f"_{alias}", None) or getattr(program, alias, None)
        if factory is not None:
            return str(getattr(factory, "execution_instructions", "") or "")
    return ""


def rlm_budget_kwargs(
    *, max_iterations: int, max_llm_calls: int, max_output_chars: int
) -> dict[str, int]:
    """Map the kit's budget caps onto the names the installed dspy actually accepts.

    Silently dropping a cap is the failure mode to avoid here: a single renamed cap passed under
    its old name makes dspy reject the call, and an all-or-nothing fallback would then drop ALL
    THREE caps back to dspy's defaults, unbounded relative to what ``RLMConfig`` asked for. So each
    cap is resolved on its own (``max_iterations`` is ``max_iters`` in dspy).
    """
    values = {
        "max_iterations": max_iterations,
        "max_llm_calls": max_llm_calls,
        "max_output_chars": max_output_chars,
    }
    params = _rlm_init_params()
    permissive = _rlm_init_takes_var_keyword() or not params

    resolved: dict[str, int] = {}
    for canonical, candidates in _BUDGET_ALIASES:
        if permissive:
            # Can't probe: send the name this kit currently targets (the last candidate).
            resolved[candidates[-1]] = values[canonical]
            continue
        for name in candidates:
            if name in params:
                resolved[name] = values[canonical]
                break
    return resolved


def rlm_budget_values(rlm: Any) -> dict[str, int]:
    """The three caps a built ``dspy.RLM`` will enforce, under the kit's names.

    Read back from the program rather than from ``RLMConfig``, because ``_build_rlm``'s ``except
    TypeError`` fallback can drop all three to dspy's defaults, and a trace recording the configured
    numbers would then describe a prompt (``iteration: "3/20"``) the model never saw. dspy stores each
    cap under its constructor spelling, so the same alias table resolves it. A cap the installed dspy
    does not expose is absent, never guessed.
    """
    out: dict[str, int] = {}
    for canonical, candidates in _BUDGET_ALIASES:
        for name in candidates:
            value = getattr(rlm, name, None)
            if isinstance(value, int) and not isinstance(value, bool):
                out[canonical] = value
                break
    return out


#: Where a ``dspy.RLM`` keeps its two predictors, by the role the trace records them under.
#: Newest spelling first, the same shape as ``_BUDGET_ALIASES``: the next rename is one entry here.
_PREDICTOR_ROLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("action", ("generate_action",)),
    ("extract", ("extract",)),
)


def rlm_predictor_roles(rlm: Any) -> dict[str, Any]:
    """``{"action": predictor, "extract": predictor}`` for a built ``dspy.RLM``.

    The trace records each call under its role because the attribute names belong to dspy. A role the
    installed dspy does not expose is absent and its calls are not captured, which thins the trace
    without misattributing anything.
    """
    out: dict[str, Any] = {}
    for role, candidates in _PREDICTOR_ROLES:
        for name in candidates:
            predictor = getattr(rlm, name, None)
            if predictor is not None and hasattr(predictor, "signature"):
                out[role] = predictor
                break
    return out


def rlm_user_tools(rlm: Any) -> dict[str, Any]:
    """The caller's tools as dspy will document them to the model: ``{name: dspy.Tool}``.

    ``RLM.tools`` is dspy's public property for this set, which excludes ``llm_query`` and
    ``llm_query_batched``. ``{}`` when the installed dspy has no such property.
    """
    try:
        tools = rlm.tools
    except Exception:
        return {}
    return dict(tools) if isinstance(tools, Mapping) else {}


#: Names dspy owns inside the sandbox. The hardcoded floor for
#: :func:`reserved_tool_names`; unioned with whatever the installed dspy exposes.
_RESERVED_FALLBACK = frozenset({"llm_query", "llm_query_batched", "SUBMIT", "print"})

#: dspy's attribute for that set, NEWEST FIRST, a tuple, not a constant, so the next rename
#: is one entry here. Same probing shape as `_BUDGET_ALIASES` above.
_RESERVED_ATTRS = ("_RESERVED_SANDBOX_NAMES",)

#: Names dspy's sandbox session owns, which :func:`reserved_tool_names` structurally cannot
#: carry: dspy states half its rule as a PREDICATE over prefixes
#: (``facade.is_reserved_sandbox_name``) rather than as a member of the set that attribute holds,
#: so a union of sets silently under-rejects: a tool named ``dspy`` would pass
#: ``sanitize_tool_name`` and ``assert_repl_safe`` unchanged and then die at ``RLM(...)`` with
#: ``ValueError: Tool name 'dspy' conflicts with built-in sandbox function``: the precise
#: direction :func:`reserved_tool_names` documents as the expensive one. Mirrored here rather
#: than only asked of dspy so the rule survives the predicate being renamed or moved.
_FACADE_RESERVED_EXACT = frozenset({"dspy"})
_FACADE_RESERVED_PREFIXES = ("_dspy", "__dspy")


@lru_cache(maxsize=1)
def reserved_tool_names() -> frozenset[str]:
    """Tool names dspy refuses because it owns them inside the sandbox.

    Returns the UNION of what the installed dspy exposes and `_RESERVED_FALLBACK`, not
    one or the other. The asymmetry is deliberate: a stale fallback that over-rejects
    fails LOUDLY and locally (the kit renames a tool nobody had a problem with), while
    one that under-rejects passes here and resurfaces as a dspy ``ValueError`` in a
    consumer's rollout. Over-rejecting is the cheap direction.

    These are ``_``-private dspy attributes, so a rename or removal must be a non-event:
    anything unreadable falls through to the fallback rather than raising.
    """
    names = set(_RESERVED_FALLBACK)
    try:
        import dspy

        for attr in _RESERVED_ATTRS:
            found = getattr(dspy.RLM, attr, None)
            if found:
                names |= {str(n) for n in found}
                break
    except Exception:  # pragma: no cover - defensive: never let this raise
        pass
    return frozenset(names)


@lru_cache(maxsize=1)
def _dspy_reserved_predicate() -> Any:
    """dspy's own "does the sandbox own this name" callable, or ``None`` on a dspy without one."""
    try:
        from dspy.primitives.facade import is_reserved_sandbox_name

        return is_reserved_sandbox_name
    except Exception:
        return None


def is_reserved_tool_name(name: object) -> bool:
    """True if the installed dspy would refuse ``name`` as a tool name because it owns it.

    **The set from :func:`reserved_tool_names` is no longer the whole rule**, which is why this
    exists beside it rather than inside it. dspy's sandbox session owns the ``dspy`` names and states
    the names it owns as a PREDICATE over prefixes, not as entries in the attribute
    ``reserved_tool_names`` unions. Keeping that function set-valued and adding a predicate was
    deliberate: a set-like object whose ``in`` accepted more than its iteration yields would be a
    container that lies, and ``testing.py`` prints ``sorted(reserved_tool_names())`` at a human.

    Asks dspy first, then applies the kit's own mirror of the rule, so the answer is still right
    on a dspy that renames or relocates the predicate. **Over-rejecting is the cheap direction**
    (the kit renames a tool nobody minded) and under-rejecting resurfaces as a ``ValueError`` from
    ``RLM(...)`` in a consumer's rollout: the same asymmetry :func:`reserved_tool_names` argues,
    reached here by a different mechanism.
    """
    if not isinstance(name, str):
        return False
    if name in reserved_tool_names():
        return True
    predicate = _dspy_reserved_predicate()
    if predicate is not None:
        try:
            if predicate(name):
                return True
        except Exception:  # pragma: no cover - defensive: a private seam may change shape
            pass
    return name in _FACADE_RESERVED_EXACT or name.startswith(_FACADE_RESERVED_PREFIXES)


#: Output-field names dspy's RLM owns on its own Prediction. Hardcoded floor for
#: :func:`reserved_result_names`, unioned with whatever the installed dspy exposes.
_RESERVED_RESULT_FALLBACK = frozenset({"trajectory", "final_reasoning"})


@lru_cache(maxsize=1)
def reserved_result_names() -> frozenset[str]:
    """Output-field names dspy refuses because its own Prediction already carries them.

    Union with the fallback, like :func:`reserved_tool_names`, but for a DIFFERENT reason, so
    don't read the two rationales as one. Over-rejecting a *tool* name is cheap: the kit renames
    a tool nobody minded. Over-rejecting an *output field* is not auto-fixable. The field is the
    consumer's signature, and a false positive fails a task that runs fine on their dspy. The
    union is still right, because the failure mode it prevents (a task that constructs here and
    raises in their rollout) is worse than a loud, local, one-line-to-fix rename.
    """
    names = set(_RESERVED_RESULT_FALLBACK)
    try:
        import dspy

        found = getattr(dspy.RLM, "_RESERVED_RESULT_NAMES", None)
        if found:
            names |= {str(n) for n in found}
    except Exception:  # pragma: no cover - defensive: never let this raise
        pass
    return frozenset(names)


@lru_cache(maxsize=1)
def reserved_input_names() -> frozenset[str]:
    """Input-field names dspy's RLM refuses because it writes them onto each history event.

    ``history``, ``variables_info``, ``iteration`` and the event's REPL-entry key on 3.5. Read off
    ``dspy.RLM`` rather than written down; empty when the installed dspy declares none.
    """
    try:
        import dspy

        return frozenset(str(n) for n in getattr(dspy.RLM, "_RESERVED_INPUT_NAMES", ()) or ())
    except Exception:  # pragma: no cover - defensive: never let this raise
        return frozenset()


@lru_cache(maxsize=1)
def runtime_option_names() -> frozenset[str]:
    """The keyword options ``RLM.forward``/``aforward`` take beside the inputs, which no input may
    be named: ``interpreter_factory`` and ``history_processor`` on 3.5. Read off ``dspy.RLM``."""
    try:
        import dspy

        return frozenset(str(n) for n in getattr(dspy.RLM, "_RUNTIME_OPTION_NAMES", ()) or ())
    except Exception:  # pragma: no cover - defensive: never let this raise
        return frozenset()


@lru_cache(maxsize=1)
def recoverable_interpreter_error() -> type[Exception]:
    """The interpreter-error class dspy's RLM loop CATCHES and feeds back to the model.

    Load-bearing, and the reason it is resolved rather than hardcoded at the raise sites: the
    recoverable class is the ``CodeExecutionError`` SUBCLASS, and the base ``CodeInterpreterError``
    is TERMINAL. Raising the base from a sandbox turn-timeout would end the whole run instead of
    handing the model another turn, with no test failure to reveal it. dspy has inverted this pair
    once already, which is why every raise site asks here instead of naming a class (see ``sandbox.py``'s watchdog and ``container_interpreter.py``'s execute path).
    """
    from dspy.primitives.code_interpreter import CodeExecutionError

    return CodeExecutionError


@lru_cache(maxsize=1)
def terminal_interpreter_error() -> type[Exception]:
    """The interpreter-error class dspy's RLM loop does NOT catch: a run-ending failure.

    ``CodeInterpreterError``: terminal by design, since the recoverable role belongs to its
    ``CodeExecutionError`` subclass. A condition that must end the run REGARDLESS
    of dspy's handling should still use an exception outside dspy's hierarchy entirely: that is
    what ``SandboxCancelled`` is, and why it needs no shim.
    """
    from dspy.primitives.code_interpreter import CodeInterpreterError

    return CodeInterpreterError


@lru_cache(maxsize=1)
def _lm_error_classes() -> tuple[type[Exception] | None, type[Exception] | None]:
    """``(dspy.LMError, dspy.ContextWindowExceededError)``, or ``None`` for either that a
    future dspy no longer exposes under that name. Split out of :func:`is_fast_fail_lm_error`
    so the two lookups are cached once instead of on every classified exception."""
    import dspy

    return getattr(dspy, "LMError", None), getattr(dspy, "ContextWindowExceededError", None)


def is_fast_fail_lm_error(exc: BaseException) -> bool:
    """True for an LM failure worth failing the whole task on immediately, not retrying.

    dspy's own ``is_retryable_lm_error`` classifies an auth/billing/configuration failure, an
    invalid request, or an unsupported model/feature as NOT retryable: a raw retry re-sends the
    exact same doomed call ``max_retries`` times for no benefit. ``run_with_retry`` did not honor
    that classification before this; every LM error consumed the full retry budget and was then
    wrapped in ``RLMTaskError``, indistinguishable from a genuine validation failure. This mirrors
    dspy's classification, with ONE deliberate carve-out.

    **The carve-out:** ``ContextWindowExceededError`` is a ``LMInvalidRequestError`` and dspy
    calls it non-retryable: correct for dspy's own LM-level retry, which resends the identical
    request. It is NOT correct here: ``run_with_retry`` retries by re-running the WHOLE
    trajectory, which can genuinely produce a shorter prompt on the next attempt (a different
    turn sequence, a truncated tool result). So it is excluded and keeps retrying like any other
    exception. The decision is resolved HERE, not left to whoever reads the CHANGELOG next.

    Deliberately reached through the PUBLIC ``dspy.is_retryable_lm_error`` rather than the
    private ``dspy.utils.exceptions._RETRYABLE_LM_ERRORS`` tuple it is built from: the same
    "introspect the public seam, never a private one" rule as every other shim here. Returns
    ``False`` (never fast-fails) for anything that is not a ``dspy.LMError`` at all, and for
    every case where the installed dspy is missing the classes/helper this needs: conservative
    by construction, so a future dspy renaming these degrades to "always retry", the behaviour
    before this existed, rather than to over-eager fast-failing.
    """
    lm_error, context_window_exceeded = _lm_error_classes()
    if lm_error is None or not isinstance(exc, lm_error):
        return False
    if context_window_exceeded is not None and isinstance(exc, context_window_exceeded):
        return False
    import dspy

    is_retryable = getattr(dspy, "is_retryable_lm_error", None)
    if is_retryable is None:
        return False
    return not is_retryable(exc)


def sub_lm_response_text(response: Any) -> str | None:
    """The completion TEXT out of whatever shape a sub-LM returned, or ``None``.

    dspy's ``RLM._query_lm`` accepts TWO shapes from ``sub_lm`` and this mirrors that read: an lm15
    ``Response`` (take ``.text``), or the ``list[str | dict]`` a string call returns (take the first
    element, and its ``"text"`` key when it is a dict). Anything else yields ``None``.

    A shim rather than three lines at the call site, because wrapping a typed response in a list
    (``[response]``) makes dspy raise ``Sub-LM response must contain text``: the shape is dspy's.
    """
    from dspy.lm15 import Response

    if isinstance(response, Response):
        text = getattr(response, "text", None)
        return text if isinstance(text, str) else None
    if isinstance(response, (list, tuple)) and response:
        first = response[0]
        text = first.get("text") if isinstance(first, dict) else first
        return text if isinstance(text, str) else None
    return None


def sub_lm_response_with_text(response: Any, text: str) -> Any:
    """``response`` with its completion text replaced by ``text``, in the SAME shape.

    Shape preservation is the point: a sub-LM wrapper must hand dspy back what dspy handed it, or it
    silently narrows what the installed dspy supports. For an lm15 ``Response`` the first text part
    of its message is replaced and **every LATER text part is dropped**, because ``Response.text``
    JOINS them, so replacing only the first would leave the rest appended to the substituted text
    (``"AB"`` round-tripping to ``"ABB"``). A provider returning a content array produces several.
    Thinking, tool-call, citation and refusal parts, and every response-level field (``model``,
    ``usage``, ...) survive untouched, through ``dataclasses.replace``, so the ORIGINAL is not
    mutated. For a list only element 0 is replaced, a ``{"text", "reasoning_content"}`` dict keeping
    its other keys; additional completions pass through.

    Falls back to a one-element list for a shape it does not recognise, which dspy can read, rather
    than crashing.
    """
    from dspy.lm15 import Response

    if isinstance(response, Response):
        parts = list(response.message.parts)
        replaced = False
        new_parts = []
        for part in parts:
            # NOT `hasattr(part, "text")`: a citation part carries a `.text` field too and
            # `Response.text` does not include it. The `type` tag is the discriminator.
            if getattr(part, "type", None) != "text":
                new_parts.append(part)          # thinking / tool_call / citation / refusal
            elif not replaced:
                new_parts.append(dataclasses.replace(part, text=text))
                replaced = True
            # ...and every LATER text part is DROPPED: the response's `.text` JOINS them, so
            # keeping one would append the old tail to the substituted text.
        if not replaced:
            return [text]
        # `replaced` guarantees at least one part, which `Message` requires.
        message = dataclasses.replace(response.message, parts=tuple(new_parts))
        return dataclasses.replace(response, message=message)
    if isinstance(response, (list, tuple)) and response:
        first, rest = response[0], list(response[1:])
        # A string call that carried reasoning returns `{"text", "reasoning_content"}`: keep the dict.
        if isinstance(first, dict):
            return [{**first, "text": text}, *rest]
        return [text, *rest]
    return [text]


def copy_lm(lm: Any, **updates: Any) -> Any:
    """A VARIANT of an LM (dspy's documented ``lm.copy(rollout_id=…)``), for a base the kit only
    duck-types.

    Resolved here because WHICH instance state an LM's ``copy()`` needs is dspy's: ``dspy.LM.copy``
    reads ``self._engine_spec``, so a duck-typed base must copy itself.

    **Never stamp ``_engine_spec`` on to satisfy it.** Ask the object that HAS the state to copy
    itself instead. A copy that LOSES its engine is a silent reroute of every call it makes, which
    ``tests/test_dspy_compat.py`` pins for the kit's own engine-backed LMs.

    **The probe is on the TYPE, called unbound.** An instance ``getattr`` is exactly what a
    ``unittest.mock`` double manufactures for any name, and a mock sub-LM is a base the kit
    supports wrapping, so ``getattr(lm, "copy")`` would return a fresh unconfigured child mock and
    call it a copy. This is the same trap ``sub_lm._ensure_sub_call_recording`` documents for its
    ``records_sub_call`` probe.

    A base with no ``copy`` at all gets a shallow copy with the updates merged into ``kwargs``,
    mirroring ``BaseLM.copy``'s own rule.
    """
    copier = getattr(type(lm), "copy", None)
    if callable(copier):
        return copier(lm, **updates)
    duplicate = copy.copy(lm)
    if updates:
        merged = dict(getattr(duplicate, "kwargs", {}) or {})
        merged.update(updates)
        with contextlib.suppress(Exception):
            duplicate.kwargs = merged
    return duplicate


@lru_cache(maxsize=1)
def python_fence_langs() -> frozenset[str]:
    """The markdown fence tags dspy's ``_strip_code_fences`` accepts as Python.

    Introspected from ``dspy.predict.rlm._PYTHON_FENCE_LANGS``, with a hardcoded fallback so a
    consumer computing metrics in a dspy-free report renderer never hits an ``ImportError``. The
    fallback makes a RENAME silent, which is why ``tests/test_dspy_compat.py`` asserts the
    INTROSPECTION PATH resolves rather than merely that the value equals the fallback, and it is
    not silent in a safe direction either: a stale set counts executed turns as refused ones the
    day dspy adds a lang.
    """
    try:
        from dspy.predict.rlm import _PYTHON_FENCE_LANGS

        return frozenset(_PYTHON_FENCE_LANGS)
    except Exception:
        return frozenset({"", "python", "py", "python3", "py3"})


@lru_cache(maxsize=1)
def forced_final_marker() -> str:
    """The ``final_reasoning`` dspy writes when its turn loop falls through without a ``FINAL``.

    **NOT introspectable**: unlike :func:`python_fence_langs`, this is a bare string literal at two
    sites in dspy (``rlm.py``'s ``_extract_fallback`` / ``_aextract_fallback``) with no constant
    behind it, so there is nothing to look up. Asserting this function's return value against the
    same literal in a test would assert the kit against itself and stay green through any dspy
    rename: the exact failure this module exists to prevent. Its test therefore DRIVES a real
    forced-final run and compares the resulting ``Prediction.final_reasoning`` to this value.

    Reached only by the iteration budget running out; ``max_llm_calls`` exhaustion raises inside the
    sandbox and comes back as a turn instead, so a reader of this marker is measuring the ITERATION
    cap specifically.
    """
    return "Extract forced final output"


def dspy_refuses_fence(code: Any) -> bool:
    """Would dspy refuse to execute this cell because of a markdown fence tag?

    **A VERBATIM MIRROR of the `_`-private ``dspy.predict.rlm._strip_code_fences``**: the same
    declared exception ``testing.py``'s ``_signature_field_names`` carries. The accepted-tag SET is
    introspectable (:func:`python_fence_langs`) but the DECISION is not: it lives in that function's
    prelude, and every step below is load-bearing.

    A shortcut does not work, measured against the real function over tens of thousands of cells:
    a ``re.search(r"```([^\\n`]*)")`` + ``split()[0]`` form produced **1,764 disagreements and 3,855
    IndexError crashes**, crashing on a BARE ``` fence: the commonest shape. A prose paraphrase
    that drops the ``.strip()``, the empty-tag guard, or either early return still crashed 673
    times. This port was verified at **0 disagreements and 0 crashes** over tens of thousands of real and
    fuzzed cells across several independent runs, including
    CRLF, ``\\r``-only, tabs, four and five backticks, ``~~~``, unbalanced decorative pairs, unicode
    whitespace in tags, and the ``\\x85``/``\\x0b``/``\\x0c`` characters ``splitlines()`` splits on
    but ``partition("\\n")`` does not: it survives those only BECAUSE it is verbatim.

    Deliberately NOT ``lru_cache``d. That is this module's norm for an argument-taking shim (only
    the nullary ones are cached); here the key would be an unbounded set of full code cells.

    A non-``str`` ``code`` (shape drift, a hand-built event, a future dspy) counts as NOT refused,
    so a caller's count stays an ``int`` rather than becoming unmeasurable.
    """
    if not isinstance(code, str):
        return False
    code = code.strip()
    if "```" not in code:
        return False
    lines = code.splitlines()          # dspy pops DECORATIVE outer ``` / ``` line pairs
    while len(lines) >= 2 and lines[0].strip() == "```" and lines[-1].strip() == "```":
        lines.pop(0)
        lines.pop()
    code = "\n".join(lines).strip()
    if "```" not in code:
        return False
    lang_line, sep, _rest = code[code.find("```") + 3:].partition("\n")
    if not sep:
        # dspy RETURNS the code and RUNS it. This is the ONLY accept path whose recorded `code`
        # still contains a fence, and its output is a fixpoint (re-parsing re-accepts).
        return False
    stripped = lang_line.strip()
    lang = (stripped.split(maxsplit=1)[0] if stripped else "").lower()
    return lang not in python_fence_langs()


# --- token budgets and usage ---------------------------------------------------------------
#
# Why this lives here at all: a truncated completion and a malformed one raise the SAME exception
# type, so a consumer diagnosing `AdapterParseError` cannot tell which it had. dspy DOES detect
# truncation -- `LM._check_truncation` tests `finish_reason == "length"` -- and then only
# `logger.warning`s it, discarding the datum before any caller can see it. What survives is the
# token COUNT, and `completion_tokens == max_tokens` is the same fact with an extra property: it
# also shows a turn APPROACHING the cap, where a boolean fires only after death.
#
# MEASURED SINCE, and the approaching half is CONDITIONAL on the cap: on the first production corpus
# (one model, cap 32768; 385 runs reaching run_end, of which 379 succeeded) the ratio distribution
# has a HOLE. The BINS are the 379 successes -- 363 below 0.6, ZERO between 0.6 and 1.0, 16 at the
# cap; adding the 6 failures gives 364 / 0 / 21 across all 385. But transposing those bins onto a
# 16384 cap moves 64 of 379 runs
# (16.9%) into the empty band, so the hole is an artifact of a cap set at ~2x what the model needs,
# not a property of the model. Do not promise early warning unconditionally, and do not deny it
# either -- it depends on the caller's cap. What holds regardless: the count separates a truncation
# from a malformed reply, and 76% of truncations self-heal, because a truncated CODE cell comes back
# as a SyntaxError turn the model can retry while a truncated FINAL answer has no handler at all.
# NOT because the diagnostic says anything: on the pyodide/deno path that message is measurably
# EMPTY every time (see the guide's "Read `completion_tokens == cap`" section), so the recovery is
# the model re-reading its own cut-off code.

_LM_BUDGET_KEYS = ("max_tokens", "max_completion_tokens")


def applied_lm_budget(lm: Any) -> dict[str, Any] | None:
    """The generation cap ``lm`` CARRIES, as ``{"cap": int, "key": str}`` or ``None``.

    PUBLIC since 1.13.0, re-exported as ``rlm_harness.applied_lm_budget``. A consumer needs it to
    record the budget somewhere DURABLE: the kit writes ``budgets`` into ``run_end``, which a run
    killed by a signal never reaches, and a runaway is exactly the kind of run that gets killed.
    Reading it here and putting it in the ``run_start`` meta closes that, with no second copy of
    the key list to drift. The return SHAPE was already frozen before this became public, since it
    is what ``budgets.main`` publishes in the trace.

    Read off the LM, never from ``RLMConfig``: ``runtime`` builds an LM from config ONLY for a role
    that is still ``None``, and an injected ``main_lm``/``sub_lm`` is used verbatim -- so the
    configured cap can be one the call never used, which is exactly the consumer whose run died.
    This mirrors dspy's own ``_check_truncation``, which reads ``self.kwargs['max_tokens']``.

    **"Carries", not "applied", and the difference is not pedantry.** Reading ``lm.kwargs`` is
    right because dspy's own truncation check reads the same dict -- which is to say this rests on
    the assumption that an LM's kwargs ARE what it applied. The community adapters
    (``ClaudeAgentLM``, ``AntigravityLM``, ``CodexLM``) accept ``max_tokens=`` without applying a cap.
    The budget reported here can therefore be lower than ``completion_tokens``. This function cannot detect
    that -- an LM exposes no attestation of what it honoured -- so the honest contract is the one stated: this is what the
    LM carries, and it equals what was applied for every LM that honours its own kwargs. A READER
    of the finished trace is better placed, with one attribution trap: ``completion_tokens`` above
    the largest of the per-role token caps falsifies the equality (it can never confirm it), but
    above ONE role's cap it proves nothing: ``budgets`` records no model name and ``usage`` is
    keyed by model, so the trace alone maps no usage entry to a role -- differing model strings do
    not rescue that, they only make it less obvious. Each community adapter is recognisable by
    its route prefix on the model key (see ``community.ROUTES``). See each class's docstring,
    which names itself as the exception at the point a caller would pass the kwarg.

    **Both key names, and the found one is reported.** dspy rewrites ``max_tokens`` to
    ``max_completion_tokens`` in ``LM._get_initial_kwargs`` for OpenAI reasoning models, so
    ``dspy.LM("openai/o3", max_tokens=16384).kwargs`` carries ONLY the latter. Reading the former
    alone returns ``None`` for precisely the thinking-model case this exists to explain.

    **NAMED KEYS ONLY -- never serialise ``lm.kwargs``.** It carries ``api_key`` for every LM the
    kit builds, and a trace is a shipped artifact that reaches replay, the dataset exporters and
    every consumer's corpus. One dict-dump here is a credential in every file.

    ``None`` when no cap is set. Note the key is PRESENT with value ``None`` in that case, so this
    cannot distinguish "never set" from "explicitly None" -- both are absent, which is the honest
    reading either way.
    """
    kwargs = getattr(lm, "kwargs", None)
    if not isinstance(kwargs, dict):
        return None
    for key in _LM_BUDGET_KEYS:
        cap = kwargs.get(key)
        if isinstance(cap, int) and not isinstance(cap, bool):
            return {"cap": cap, "key": key}
    return None


# Names a server may use for a THINKING/REASONING token ceiling, searched in this order at the
# top level of ``lm.kwargs`` and again inside ``extra_body``. ``("thinking", "budget_tokens")``
# is the nested Anthropic shape.
#
# **This table is on the READ path ONLY, and that asymmetry is the whole design.** The kit sends
# whatever the caller wrote (``RLMConfig.main_lm_kwargs``) and owns no vocabulary on the wire. These
# names are server-specific, so they travel on dspy's litellm engine (``configure()`` refuses them on
# the native one), and a name missing from this list still REACHES the server unchanged -- it just
# is not annotated in the trace. A stale write-path table would cost a broken request; a stale
# read-path table costs one optional trace field. Absent therefore means NOT RECOGNISED HERE, never
# "no budget was set".
_THINKING_BUDGET_KEYS = (
    "thinking_token_budget",      # vLLM -- the one measured to work on qwen3-class models
    "max_thinking_tokens",
    "thinking_budget",
    "reasoning_budget",
)
_THINKING_NESTED = (("thinking", "budget_tokens"),)   # Anthropic: {"thinking": {"budget_tokens": N}}


def _int_or_none(value: Any) -> int | None:
    """``value`` as an int, excluding ``bool`` (an int in Python that would read as 1)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def applied_thinking_budget(lm: Any) -> dict[str, Any] | None:
    """The THINKING-token ceiling ``lm`` carries, as ``{"value": int, "key": str}`` or ``None``.

    PUBLIC since 1.13.0, re-exported as ``rlm_harness.applied_thinking_budget``, for the same
    reason as :func:`applied_lm_budget`: a consumer recording this in its ``run_start`` meta keeps
    the budget on a run that dies before ``run_end`` is written. Call it on
    ``dspy.settings.lm`` for the main role and on ``get_sub_lm()`` for the sub role, which is the
    LM a task uses unless it was given an explicit ``sub_lm=``.

    ``key`` is the dotted path the value was found at (``"extra_body.thinking_token_budget"``), so
    a trace reader can tell a top-level litellm parameter from a raw ``extra_body`` key without
    guessing -- those are different mechanisms, and only the second reaches a server-specific name.

    Read off the LM for the same reason as :func:`applied_lm_budget`: an injected
    ``main_lm``/``sub_lm`` is used verbatim, so ``RLMConfig`` can hold a value the call never used.

    **This is best-effort recognition, not a contract with any server.** The kit does not own this
    vocabulary (see ``_THINKING_BUDGET_KEYS``): a name it does not know still goes out on the wire,
    it simply is not recorded. So ``None`` means "no key I recognise", never "no budget" -- and
    even a recognised key proves only what was SENT. Whether the server honoured it is answerable
    only against ``run_end.payload.usage``'s ``reasoning_tokens`` after the fact, which is what
    makes recording this worth doing at all.

    NAMED KEYS ONLY, like :func:`applied_lm_budget` -- ``lm.kwargs`` carries ``api_key`` for every
    LM the kit builds, and a passthrough dict is caller-supplied and may carry anything else. One
    dict-dump here would put both in every trace file.
    """
    kwargs = getattr(lm, "kwargs", None)
    if not isinstance(kwargs, dict):
        return None
    extra = kwargs.get("extra_body")
    scopes: tuple[tuple[str, Any], ...] = (("", kwargs),)
    if isinstance(extra, dict):
        scopes += (("extra_body.", extra),)
    for prefix, scope in scopes:
        for key in _THINKING_BUDGET_KEYS:
            found = _int_or_none(scope.get(key))
            if found is not None:
                return {"value": found, "key": f"{prefix}{key}"}
        for outer, inner in _THINKING_NESTED:
            nested = scope.get(outer)
            if isinstance(nested, dict):
                found = _int_or_none(nested.get(inner))
                if found is not None:
                    return {"value": found, "key": f"{prefix}{outer}.{inner}"}
    return None


#: The ``lm.kwargs`` keys :func:`lm_settings` records, at the top level and inside ``extra_body``. An
#: allowlist and never a denylist, because ``lm.kwargs`` carries ``api_key`` for every LM the kit builds
#: and a passthrough dict can hold headers, a base URL or a token under any name. A key outside the
#: list is still sent to the provider; the trace names it in ``unrecorded_keys`` without its value.
_LM_SETTING_KEYS = frozenset({
    "temperature", "top_p", "top_k", "min_p", "n", "seed", "stop",
    "max_tokens", "max_completion_tokens",
    "presence_penalty", "frequency_penalty", "repetition_penalty",
    "logprobs", "top_logprobs", "rollout_id", "verbosity", "max_output_tokens",
    "reasoning_effort", "reasoning", "thinking",
    *_THINKING_BUDGET_KEYS,
})
#: Read inside ``extra_body`` only: server-side knobs vLLM and similar servers take there, sent raw in
#: the request body by dspy's litellm engine.
_LM_EXTRA_BODY_KEYS = _LM_SETTING_KEYS | {"chat_template_kwargs", "enable_thinking",
                                          "include_reasoning"}
#: The allowlist applies at every depth. An allowlisted key whose value is a mapping keeps only these
#: inner keys, and anything else inside it is named in ``unrecorded_keys``, because an allowlisted
#: name says nothing about what a caller nested under it.
_LM_NESTED_KEYS: dict[str, frozenset[str]] = {
    "thinking": frozenset({"type", "budget_tokens"}),
    "reasoning": frozenset({"effort", "max_tokens", "summary", "enabled", "exclude"}),
    "chat_template_kwargs": frozenset({"enable_thinking", "thinking", "reasoning_effort",
                                       *_THINKING_BUDGET_KEYS}),
}


def _setting_value(path: str, key: str, value: Any, unrecorded: list[str]) -> Any:
    """``value`` with the nested allowlist applied, or ``_DROP`` when nothing of it may be kept."""
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        if all(isinstance(v, (str, int, float, bool)) for v in value):
            return list(value)
        unrecorded.append(path)
        return _DROP
    if isinstance(value, dict):
        allowed = _LM_NESTED_KEYS.get(key, frozenset())
        kept = {}
        for inner, inner_value in value.items():
            inner_path = f"{path}.{inner}"
            if inner_value is None:
                continue
            if inner not in allowed:
                unrecorded.append(inner_path)
                continue
            got = _setting_value(inner_path, str(inner), inner_value, unrecorded)
            if got is not _DROP:
                kept[inner] = got
        return kept if kept else _DROP
    unrecorded.append(path)
    return _DROP


_DROP = object()


def lm_settings(lm: Any) -> dict[str, Any] | None:
    """``{"model", "kwargs", "unrecorded_keys"}``: the model and sampling settings ``lm`` carries.

    Recorded as ``rlm_setup.lm``, so a corpus sampled from one teacher at several temperatures or
    budgets says which setting produced each trace. Read from the LM rather than ``RLMConfig`` for the
    reason :func:`applied_lm_budget` gives, with the same caveat: an LM that ignores a kwarg
    still reports it, as the community adapters do with sampling controls.

    ``kwargs`` holds only :data:`_LM_SETTING_KEYS` (and :data:`_LM_EXTRA_BODY_KEYS` under
    ``extra_body``) whose value is not ``None``, and the allowlist applies at every depth: inside an
    allowlisted mapping only :data:`_LM_NESTED_KEYS` survive, and a list survives only when every
    item is a scalar. ``unrecorded_keys`` names every other key that was set, as ``"api_key"``,
    ``"extra_body.foo"`` or ``"thinking.foo"``, so a reader can tell "not recorded" from "not set".
    The ``model`` string is recorded as given, as ``sub_call.model`` already is. ``None`` when
    ``lm`` is ``None``.

    ``engine``, ``api_family`` and ``dialect`` are the route :func:`lm_route` works out for the LM. A
    setting the native engine leaves out of the request is moved from ``kwargs`` to ``dropped_keys``,
    so ``kwargs`` holds only what the request carried.
    """
    if lm is None:
        return None
    raw = getattr(lm, "kwargs", None)
    raw = raw if isinstance(raw, dict) else {}
    kept: dict[str, Any] = {}
    unrecorded: list[str] = []
    for key, value in raw.items():
        if value is None:
            continue
        if key == "extra_body" and isinstance(value, dict):
            body = {}
            for inner, inner_value in value.items():
                if inner_value is None:
                    continue
                if inner in _LM_EXTRA_BODY_KEYS:
                    got = _setting_value(f"extra_body.{inner}", inner, inner_value, unrecorded)
                    if got is not _DROP:
                        body[inner] = got
                else:
                    unrecorded.append(f"extra_body.{inner}")
            if body:
                kept["extra_body"] = body
        elif key in _LM_SETTING_KEYS:
            got = _setting_value(key, key, value, unrecorded)
            if got is not _DROP:
                kept[key] = got
        else:
            unrecorded.append(key)
    model = getattr(lm, "model", None)
    out: dict[str, Any] = {"model": None if model is None else str(model)}
    try:
        route = lm_route(lm)
    except Exception:
        route = None
    if route is not None:
        out.update(engine=route.engine, api_family=route.api_family, dialect=route.dialect)
        # The request leaves these out, so recording them would claim a setting the call never had.
        for key in route.dropped:
            if kept.pop(key, None) is not None:
                out.setdefault("dropped_keys", []).append(key)
    out["kwargs"] = json.loads(json.dumps(kept, ensure_ascii=False, default=str))
    out["unrecorded_keys"] = sorted(unrecorded)
    return out


def lm_cache_is_live(lm: Any) -> bool:
    """Is dspy's response cache reachable for ``lm``? A dspy fact, so it lives here.

    dspy 3.5 gates it in ``clients/execution.py`` as ``lm.cache and getattr(lm, "_cache_responses",
    True)``: the LM's own flag, and the attribute a test double such as ``DummyLM`` sets to opt out.
    An LM without an engine cannot be called at all on 3.5, so there is no unmanaged case left to
    rule out.
    """
    if not getattr(lm, "_cache_responses", True):
        return False
    return bool(getattr(lm, "cache", False))


def adapter_native_response_types(native_reasoning: bool) -> list[Any]:
    """The ``native_response_types`` the kit sets on every adapter it builds.

    dspy's defaults include ``dspy.Reasoning``, which on a model its catalog marks as reasoning-capable
    removes the planner's reasoning field from the prompt and sends a reasoning effort instead. With
    ``native_reasoning`` off the kit drops that one type, so every model gets the same explicit field.
    The list must stay non-empty: dspy reads an empty one as "use the defaults".
    """
    import dspy
    from dspy.adapters import base

    defaults = list(base._DEFAULT_NATIVE_RESPONSE_TYPES)
    if native_reasoning:
        return defaults
    kept = [t for t in defaults if t is not dspy.Reasoning]
    if not kept:
        raise RuntimeError("dspy's default native response types are only dspy.Reasoning; the kit "
                           "has no non-empty list to set that leaves it out")
    return kept


def adapter_uses_native_reasoning(adapter: Any) -> bool:
    """Does ``adapter`` let dspy handle ``dspy.Reasoning`` fields natively? ``None`` is dspy's default."""
    import dspy
    from dspy.adapters import base

    types = getattr(adapter, "native_response_types", None) if adapter is not None else None
    return dspy.Reasoning in (types or base._DEFAULT_NATIVE_RESPONSE_TYPES)


def default_adapter() -> Any:
    """A new instance of the adapter dspy uses when none is configured."""
    from dspy.adapters.xml_adapter import XMLAdapter

    return XMLAdapter(use_native_function_calling=True)


def structured_output_format(signature: Any, use_native_function_calling: bool) -> dict[str, Any]:
    """The ``json_schema`` response format dspy's ``JSONAdapter`` builds for ``signature``."""
    from dspy.adapters.json_adapter import _get_structured_outputs_response_format

    return _get_structured_outputs_response_format(signature, use_native_function_calling)


# ---- The LM boundary: how the kit builds an LM and what dspy's engines carry ---------------------

#: ``RLMConfig.endpoint_dialect`` -> the model-string prefix that selects that server's preset in
#: dspy's native engine. ``openai`` is the plain Chat Completions wire; the others are lm15's own
#: server presets, which differ from it in details such as the token-cap field. A test resolves each
#: prefix against the installed dspy, so a renamed preset goes red there.
ENDPOINT_DIALECT_PREFIXES: dict[str, str] = {
    "openai": "openai/",
    "vllm": "hosted_vllm/",
    "ollama": "ollama_chat/",
    "openrouter": "openrouter/",
    "groq": "groq/",
    "together_ai": "together_ai/",
}

#: The prefix a configured model may carry that ``endpoint_model`` removes once.
_OPENAI_PREFIX = "openai/"


def endpoint_model(dialect: str, model: str) -> str:
    """The ``dspy.LM`` model string for ``model`` served at a ``base_url`` that speaks ``dialect``.

    One leading ``openai/`` is removed and the dialect's prefix is added, so ``qwen/qwen3-next``,
    ``openai/qwen/qwen3-next`` and a bare name all reach the server as the id written after it. A
    served name that itself starts with ``openai/`` is therefore written with the prefix twice.
    """
    served = model.removeprefix(_OPENAI_PREFIX)
    return ENDPOINT_DIALECT_PREFIXES[dialect] + served


def endpoint_lm_kwargs() -> dict[str, Any]:
    """The ``dspy.LM`` kwargs the kit sets on every LM it builds for a ``base_url``.

    ``model_type="chat"``: an OpenAI-compatible server or recording proxy serves Chat Completions, and
    dspy's ``auto`` would pick the Responses API for an ``openai/`` model. ``engine="lm15"``: an
    option the native engine cannot carry raises instead of moving the call to another engine.
    """
    return {"model_type": "chat", "engine": "lm15"}


def litellm_installed() -> bool:
    """Is the optional ``litellm`` package importable? Checked without importing it."""
    import importlib.util

    return importlib.util.find_spec("litellm") is not None


@dataclasses.dataclass(frozen=True)
class LMRoute:
    """What dspy would do with a call to one LM, worked out offline (no network, no credential).

    ``engine`` is ``"lm15"``, ``"litellm"`` or ``"custom"``; ``api_family`` the API dspy selects
    (``"chat"``, ``"responses"``, ``"text"``); ``dialect`` the native provider id the model string
    resolves to (``"openai-chat"``, ``"vllm"``, ...), ``None`` where none resolves. ``refused`` holds
    dspy's reason when its native engine would raise for the LM's options, and ``dropped`` the
    options it would leave out of the request with only a note (an lm15 ``Adaptation``).
    """

    engine: str
    api_family: str | None = None
    dialect: str | None = None
    refused: str | None = None
    dropped: tuple[str, ...] = ()


def _unsupported_errors() -> tuple[type[Exception], ...]:
    from dspy.lm15 import UnknownModelError, UnsupportedFeatureError
    from dspy.utils.exceptions import LMUnsupportedFeatureError

    return (UnsupportedFeatureError, UnknownModelError, LMUnsupportedFeatureError)


def lm_route(lm: Any) -> LMRoute:
    """The route dspy picks for ``lm``'s calls, and what its native engine would refuse or drop.

    Mirrors ``dspy.clients.execution._select_engine`` with the same offline pieces dspy uses there:
    ``build_request`` with the LM's own options, ``select_backend``, and the native engine's ``plan``,
    which reports every option the wire would not carry as asked. A custom engine owns its own
    protocol and is reported as ``"custom"`` with nothing refused.
    """
    spec = getattr(lm, "engine", None)
    if not isinstance(spec, str):
        return LMRoute(engine="custom")
    from dspy.clients.backend_selection import select_backend
    from dspy.clients.engines.lm15_engine import LM15Engine
    from dspy.clients.requests import build_request
    from dspy.lm15 import RouterConfig, _definitions

    errors = _unsupported_errors()
    family = getattr(lm, "model_type", None)
    try:
        request = build_request(lm, "x", None)
        selection = select_backend(lm, None, request=request)
    except errors as exc:
        if spec == "litellm":
            return LMRoute(engine="litellm", api_family=family)
        return LMRoute(engine="lm15", api_family=family, refused=str(exc))
    resolution = selection.resolution
    dialect = getattr(resolution, "provider", None)
    if not selection.native:
        return LMRoute(engine="litellm", api_family=selection.model_type, dialect=dialect)
    engine = LM15Engine(RouterConfig(env={}, providers=_definitions(getattr(lm, "_providers", ()))),
                        model_type=lm.model_type)
    try:
        plan = engine.plan(request)
    except errors as exc:
        if spec == "auto":
            return LMRoute(engine="litellm", api_family=selection.model_type, dialect=dialect)
        return LMRoute(engine="lm15", api_family=selection.model_type, dialect=dialect,
                       refused=str(exc))
    finally:
        engine.close()
    dropped = tuple(sorted({
        a.field.removeprefix("config.").split(".", 1)[0]
        for a in getattr(plan, "adaptations", plan) or () if getattr(a, "action", None) == "dropped"
    }))
    return LMRoute(engine="lm15", api_family=selection.model_type, dialect=dialect, dropped=dropped)


def current_usage_tracker() -> Any:
    """dspy's active ``UsageTracker``, or ``None`` -- through the PUBLIC ``dspy.settings``.

    Never `module.py`'s ``thread_local_overrides.get().get("usage_tracker")``: that private read is
    the EVIDENCE for the behaviour below, not the API to code against. Verified equivalent with no
    tracker, inside one, and inside a ``copy_context()`` worker.
    """
    try:
        import dspy

        return getattr(dspy.settings, "usage_tracker", None)
    except Exception:
        return None


@contextlib.contextmanager
def usage_tracking() -> Any:
    """Yield a ``UsageTracker`` for the enclosed block, REUSING one already installed.

    Installing unconditionally would SHADOW a consumer's own tracker: ``dspy.Module`` creates one
    only when none is set, so a consumer's ``with dspy.track_usage(): await task.arun(...)`` would
    collect ZERO entries for everything inside -- this kit writing a structural zero into someone
    else's measurement. Reuse instead, and read a SLICE (see :func:`usage_since`) so the
    consumer's own calls are not counted as ours.

    Yields ``None`` when the installed dspy has no usage tracking at all.
    """
    existing = current_usage_tracker()
    if existing is not None:
        yield existing
        return
    try:
        from dspy.utils.usage_tracker import track_usage
    except Exception:
        yield None
        return
    with track_usage() as tracker:
        yield tracker


def usage_baseline(tracker: Any) -> dict[str, int]:
    """Per-model call counts to slice from. ``add_usage`` only ever APPENDS, which is what makes a
    length snapshot a valid cursor."""
    data = getattr(tracker, "usage_data", None)
    return {k: len(v) for k, v in data.items()} if isinstance(data, dict) else {}


def usage_since(tracker: Any, baseline: dict[str, int]) -> dict[str, list]:
    """The calls recorded on ``tracker`` since ``baseline`` -- keyed by the MODEL-NAME STRING.

    ``usage_data`` is keyed by ``lm.model`` (a string) and is a ``defaultdict(list)``, so indexing
    it with an LM OBJECT returns ``[]`` silently AND inserts a bogus key. ``base.get(k, 0)``, never
    ``base[k]``: a model that first appears mid-scope (a tool-LM on another model) has no baseline.
    """
    data = getattr(tracker, "usage_data", None)
    if not isinstance(data, dict):
        return {}
    out = {}
    for model, entries in data.items():
        fresh = list(entries[baseline.get(model, 0):])
        if fresh:
            out[str(model)] = fresh
    return out


# ---- the sandbox runner's error and SUBMIT encoding -----------------------------------------

#: The exact text dspy's ``runner.js`` defines the error-args helper with. ``execute`` reports a
#: failed cell by calling it, and a plain ``json.dumps`` RAISES on any argument it cannot encode
#: (``KeyError(slice(None, 500, None))``, a ``UnicodeDecodeError``'s bytes, a ``set``). The raise
#: happens inside the error-reporting path, escapes as an unhandled rejection, and Deno exits:
#: no error reaches the model and the session is gone. ``nan`` fails differently but just as
#: fatally, since Python emits a bare ``NaN`` and the JS side's ``JSON.parse`` refuses it.
_RUNNER_ERROR_ARGS = (
    "def last_exception_args():\n"
    "    return json.dumps(sys.last_exc.args) if sys.last_exc else None\n"
)

# DSPy 3.5.1 handles unprintable objects and cycles, but the first encoder still emits
# NaN/Infinity and turns non-JSON SUBMIT values into strings. Match just this known prefix
# and keep the upstream fallback for ordinary exceptions.
_RUNNER_REPR_PREFIX = (
    "def last_exception_args():\n"
    "    if not sys.last_exc:\n"
    "        return None\n"
    "    args = sys.last_exc.args\n"
    "    # Raising here would crash the sandbox, so fall back until encoding succeeds.\n"
    "    try:\n"
    "        return json.dumps(args, default=repr)\n"
)

#: The replacement. Same JSON array the JS side already parses. ``allow_nan=False`` turns ``nan``
#: into a ``ValueError`` here, where it can be answered, and a circular reference lands in the
#: same branch.
#:
#: The two callers get different answers ON PURPOSE. A failed cell's args are only there to be
#: READ, so an argument JSON cannot carry is sent as its ``repr``. A ``SUBMIT`` payload is the
#: run's ANSWER, and a ``repr`` there would be accepted as data: ``{1, 2}`` in a ``str`` field
#: would come back as the string ``'{1, 2}'`` and dspy would take it. So a payload that does not
#: serialize is sent as a one-line explanation instead of a dict; dspy's RLM loop refuses any
#: non-dict ``SUBMIT`` with a recoverable "FINAL returned str" error and the model tries again.
_RUNNER_STRICT_PREFIX = (
    "def last_exception_args():\n"
    "    if not sys.last_exc:\n"
    "        return None\n"
    "    args = sys.last_exc.args\n"
    "    if type(sys.last_exc).__name__ == '_DSPyFinalOutput':\n"
    "        try:\n"
    "            return json.dumps(args, allow_nan=False)\n"
    "        except (TypeError, ValueError) as e:\n"
    "            return json.dumps(['SUBMIT payload is not JSON-serializable: ' + str(e)])\n"
    "    try:\n"
    "        return json.dumps(args, default=repr, allow_nan=False)\n"
)
_RUNNER_ERROR_ARGS_SAFE = _RUNNER_STRICT_PREFIX + (
    "    except (TypeError, ValueError):\n"
    "        return json.dumps([repr(a) for a in args])\n"
)

#: Patched copies this process wrote, keyed by the stock path, so ``atexit`` can remove them.
_patched_runners: dict[str, str] = {}
_runner_lock = threading.Lock()


def _remove_patched_runners() -> None:
    with _runner_lock:
        for path in _patched_runners.values():
            _remove_patched_runners_dir(path)
        _patched_runners.clear()


def runner_path_with_safe_error_args(stock_path: str) -> str:
    """A copy of dspy's ``runner.js`` whose error-args helper cannot kill the sandbox.

    Returns ``stock_path`` itself whenever the copy cannot be made: the stock file is
    unreadable, the temp directory is unwritable, or neither known helper matches.
    A changed helper needs its behavior checked. ``tests/test_sandbox_real_deno.py`` asserts
    the BEHAVIOUR (a dict slice is a recoverable error) rather than that the patch applied, so a
    dspy that changed the text WITHOUT fixing it goes red there instead of silently losing the
    protection.

    The copy lives in a private ``mkdtemp`` directory (a read-only package directory is the
    normal case for a deployment, and the file must not be one another local user could swap),
    is reused while it EXISTS and rewritten when it does not (a tmp reaper may delete it under a
    long-lived process, and dspy builds every interpreter's Deno command from this path), and is
    removed at interpreter exit. Only a success is remembered, so one failed write does not drop
    the protection for the rest of the process. dspy grants Deno read access to whatever path
    ``_get_runner_path`` returns; it also refuses ``enable_write_paths`` overlapping that path,
    so a caller mounting the whole temp directory writable would be refused where the stock
    runner was not.
    """
    # Concurrent first calls must agree on one copy. Otherwise the second cache
    # assignment loses the only reference the exit hook has to the first directory.
    with _runner_lock:
        return _patched_runner_path(stock_path)


def _patched_runner_path(stock_path: str) -> str:
    import atexit
    import logging
    import os
    import tempfile

    cached = _patched_runners.get(stock_path)
    if cached is not None and os.path.isfile(cached):
        return cached
    log = logging.getLogger(__name__)
    try:
        with open(stock_path, encoding="utf-8") as f:
            source = f.read()
    except OSError:
        return stock_path
    if source.count(_RUNNER_ERROR_ARGS) == 1:
        patched = source.replace(_RUNNER_ERROR_ARGS, _RUNNER_ERROR_ARGS_SAFE)
    elif source.count(_RUNNER_REPR_PREFIX) == 1:
        patched = source.replace(_RUNNER_REPR_PREFIX, _RUNNER_STRICT_PREFIX)
    else:
        log.debug("dspy runner.js no longer carries the known error-args helper; using it as is")
        return stock_path
    path = None
    try:
        directory = tempfile.mkdtemp(prefix="rlm-harness-runner-")
        path = os.path.join(directory, "runner.js")
        with open(path, "w", encoding="utf-8") as f:
            f.write(patched)
        if not _patched_runners:
            atexit.register(_remove_patched_runners)
        _patched_runners[stock_path] = path
    except BaseException as exc:
        if path is not None:
            _remove_patched_runners_dir(path)
        if not isinstance(exc, OSError):
            raise
        log.warning("could not write a patched dspy runner.js; using the stock one")
        return stock_path
    if cached is not None:
        _remove_patched_runners_dir(cached)
    return path


def _remove_patched_runners_dir(path: str) -> None:
    import os
    import shutil

    shutil.rmtree(os.path.dirname(path), ignore_errors=True)


# ---- restarting a PythonInterpreter after the kit killed its Deno -----------------------------

#: The per-session fields ``PythonInterpreter.__init__`` sets, at the values it sets them to.
#: dspy has no public "restart" and marks a session ENDED the moment its Deno dies,
#: so every later ``execute`` raises ``PythonInterpreter session has ended``. Resetting exactly
#: what a fresh instance starts with is what makes the next call spawn a new Deno, mount files
#: again and register tools again. ``tests/test_dspy_compat.py`` checks each name still exists
#: on a fresh instance, so a dspy rename is a red test rather than a reset that quietly misses.
_INTERPRETER_SESSION_FIELDS: tuple[tuple[str, Any], ...] = (
    ("deno_process", None),
    ("_mounted_files", False),
    ("_tools_registered", False),
    ("_last_diagnostic", None),
    ("_owner_thread", None),
    ("_handling_tool_call", False),
    ("_session_ended", False),
)


def reset_interpreter_session(interp: Any) -> None:
    """Put a killed ``PythonInterpreter`` back in the state of a fresh one.

    The caller has already killed the process. ``_pending_large_vars`` is reset to a NEW dict
    rather than shared, since dspy fills it per ``execute``. Best-effort on the reap: a process
    that is somehow still alive is terminated and waited for, so no Deno outlives its handle.
    """
    proc = getattr(interp, "deno_process", None)
    if proc is not None:
        with contextlib.suppress(Exception):
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
        for stream in (getattr(proc, n, None) for n in ("stdin", "stdout", "stderr")):
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()
    for name, value in _INTERPRETER_SESSION_FIELDS:
        setattr(interp, name, value)
    interp._pending_large_vars = {}


# ---- What an RLM planner call is shown and returns (capture and render) -----------------------


@lru_cache(maxsize=1)
def action_reasoning_wire_name() -> str:
    """The name the planner's reasoning field goes out under when dspy does not handle it natively.

    dspy's RLM declares its action output ``reasoning: dspy.Reasoning`` and, outside native mode,
    renames it on the wire to the fallback stored on the field (``plan`` on 3.5) so a model reads an
    explicit plan field. Read off a real RLM's action signature, not written down.
    """
    import dspy
    from dspy.adapters.types.reasoning import Reasoning

    signature = rlm_predictor_roles(dspy.RLM("q -> a"))["action"].signature
    name = next(n for n, f in signature.output_fields.items() if f.annotation is Reasoning)
    return Reasoning._fallback_field_name(signature, name)


def action_turn_on_the_wire(turn: Mapping[str, Any]) -> dict[str, Any]:
    """A scripted planner turn with its reasoning under the name the wire uses.

    A turn is a planner turn when it carries ``code``; its ``reasoning`` or ``plan`` key is renamed
    to :func:`action_reasoning_wire_name`. Any other answer (an extract's output fields, a sub-LM
    reply) is returned unchanged.
    """
    turn = dict(turn)
    if "code" not in turn:
        return turn
    wire = action_reasoning_wire_name()
    for name in ("reasoning", "plan"):
        if name in turn and name != wire:
            turn = {(wire if k == name else k): v for k, v in turn.items()}
            break
    return turn


def prompt_messages(prompt: Any) -> list[dict[str, Any]] | None:
    """The OpenAI-style chat messages for what ``Adapter.format`` returned, or ``None``.

    dspy 3.5's ``format`` returns a ``Prompt`` (system text plus lm15 messages); its own
    ``prompt_to_openai_messages`` writes it the way the Chat Completions wire carries it. The capture
    hashes this and the render compares with it, so both sides use the one writer.
    """
    from dspy.adapters.base import Prompt, prompt_to_openai_messages

    if isinstance(prompt, Prompt):
        return prompt_to_openai_messages(prompt)
    if isinstance(prompt, list):
        return prompt
    return None


def lm_reply(outputs: Any) -> tuple[str | None, str | None] | None:
    """``(completion, reasoning_content)`` from what an LM call returned, or ``None`` if unreadable.

    A call through an adapter returns an lm15 ``Response``: the completion is its visible text (dspy's
    ``response_text``) and the reasoning its thinking parts. A string call returns dspy's list of
    ``{"text", "reasoning_content"}`` dicts or strings, read from its first element.
    """
    from dspy.lm15 import Response, ThinkingPart

    if isinstance(outputs, Response):
        from dspy.clients.call_result import response_text

        thinking = "".join(p.text for p in outputs.message.parts if isinstance(p, ThinkingPart))
        return response_text(outputs), thinking or None
    first = outputs[0] if isinstance(outputs, list) and outputs else None
    if isinstance(first, dict):
        text = first.get("text")
        reasoning = first.get("reasoning_content")
        return (text if isinstance(text, str) or text is None else str(text),
                None if reasoning is None else str(reasoning))
    if isinstance(first, str):
        return first, None
    return None


def repl_events_in(history: Any) -> int | None:
    """How many earlier REPL turns a planner call's ``history`` input holds, or ``None``.

    dspy 3.5 hands the action predictor a ``dspy.History`` with one event per earlier iteration; a
    message that is not an RLM event (a caller's own history) is not a turn.
    """
    from dspy.primitives.repl_types import is_repl_event

    messages = getattr(history, "messages", None)
    if not isinstance(messages, list):
        return None
    return sum(1 for m in messages if isinstance(m, dict) and is_repl_event(m))


def repl_entry(turn: Mapping[str, Any], max_output_chars: int) -> Any:
    """dspy's ``REPLEntry`` for one recorded turn (its reasoning, the code that ran, its output)."""
    from dspy.primitives.repl_types import REPLEntry

    return REPLEntry(reasoning=turn.get("reasoning") or "", code=turn.get("code") or "",
                     output=turn.get("output") or "", max_output_chars=max_output_chars)


#: The action-signature inputs an earlier turn's event carries in the planner's history (2.4.0).
#: dspy 3.5 gives every event the ``variables_info`` its step was shown as well, so the same
#: variable previews are sent once per earlier turn and a request grows by them every step, under
#: a history policy too. The kit sends them on the current step only. ``rlm_setup.history_inputs``
#: records this tuple; a trace without it was sent :data:`LEGACY_HISTORY_INPUTS`.
HISTORY_INPUTS: tuple[str, ...] = ("iteration",)
LEGACY_HISTORY_INPUTS: tuple[str, ...] = ("variables_info", "iteration")


def _event_inputs(variables_info: list[str] | None, label: Any,
                  kept: Sequence[str]) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    if "variables_info" in kept:
        inputs["variables_info"] = list(variables_info or [])
    inputs["iteration"] = label
    return inputs


def action_history(turns: list[Mapping[str, Any]], variables_info: list[str], max_iters: int,
                   max_output_chars: list[int], *, kept: Sequence[str] = HISTORY_INPUTS) -> Any:
    """The ``dspy.History`` the kit hands its action predictor after ``turns``.

    One ``build_repl_event`` per earlier turn, laid out as ``RLM._repl_entry_event`` builds it, with
    the ``iteration`` label that turn was shown and, only when ``kept`` names it (a trace recorded
    before 2.4.0), its ``variables_info``. The task's own inputs, which dspy adds to the first event
    for callers and history processors, are left out: no adapter renders them.
    """
    import dspy
    from dspy.primitives.repl_types import build_repl_event

    events = [
        build_repl_event(_event_inputs(variables_info, f"{j + 1}/{max_iters}", kept),
                         repl_entry(turn, chars))
        for j, (turn, chars) in enumerate(zip(turns, max_output_chars, strict=True))
    ]
    return dspy.History(messages=events)


_REPLAY_CLASSES: dict[type, type] = {}


def replay_without_history_variables(rlm: Any) -> bool:
    """Make ``rlm``'s planner send its earlier turns as :func:`without_history_variables` says.

    For a program the kit runs outside ``arun``, which ``compile_task`` hands GEPA: its rollouts and
    holdout scores must measure the request ``arun`` sends. The planner's CLASS is swapped for a
    subclass rather than its ``forward`` replaced on the instance, because GEPA works on
    ``program.deepcopy()``, and a copied instance method still calls the original predictor. The
    instructions would survive that, since dspy passes the signature on each call, but the copy's
    own ``lm`` and demos would not. ``False`` when the planner is not a ``dspy.Predict``.
    """
    import dspy

    predictor = rlm_predictor_roles(rlm).get("action")
    if not isinstance(predictor, dspy.Predict):
        return False
    base = type(predictor)
    if base in _REPLAY_CLASSES.values():
        return True
    sub = _REPLAY_CLASSES.get(base)
    if sub is None:
        def forward(self: Any, **kwargs: Any) -> Any:
            return base.forward(self, **without_history_variables(kwargs))

        async def aforward(self: Any, **kwargs: Any) -> Any:
            return await base.aforward(self, **without_history_variables(kwargs))

        sub = type(base.__name__, (base,), {"forward": forward, "aforward": aforward,
                                            "__module__": base.__module__,
                                            "__qualname__": base.__qualname__})
        _REPLAY_CLASSES[base] = sub
    predictor.__class__ = sub
    return True


def without_history_variables(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """An action call's ``kwargs`` with ``variables_info`` taken off every earlier turn's event.

    The call keeps its own ``variables_info``; only the replayed turns lose theirs, as
    :data:`HISTORY_INPUTS` says. A message that is not an RLM event is left as it is. Every event is
    the run's own, because ``arun`` refuses a caller's ``history=`` (``RLM_CALL_TIME_ARGS_REFUSED``).
    """
    import dspy
    from dspy.primitives.repl_types import is_repl_event

    history = kwargs.get(_HISTORY_KWARG["action"])
    messages = getattr(history, "messages", None)
    if not isinstance(messages, list):
        return dict(kwargs)
    def own(m: Any) -> bool:
        return isinstance(m, dict) and is_repl_event(m) and "variables_info" in m

    if not any(own(m) for m in messages):
        return dict(kwargs)
    events = [{k: v for k, v in m.items() if k != "variables_info"} if own(m) else m
              for m in messages]
    return {**kwargs, _HISTORY_KWARG["action"]: dspy.History(messages=events)}


def extract_history(turns: list[Mapping[str, Any]], max_output_chars: list[int], default: int) -> Any:
    """The ``REPLHistory`` dspy's RLM hands its extract fallback after ``turns``."""
    from dspy.primitives.repl_types import REPLHistory

    entries = [repl_entry(turn, chars) for turn, chars in zip(turns, max_output_chars, strict=True)]
    return REPLHistory(entries=entries, max_output_chars=default)


# ---- a per-call view of the planner's history (history_view.py) ---------------------------------

#: The keyword each RLM predictor is handed its earlier iterations under, by role.
_HISTORY_KWARG = {"action": "history", "extract": "repl_history"}


def history_entries(role: str, kwargs: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``(code, output)`` of every finished iteration a predictor call's history holds, oldest first.

    Unlike :func:`call_history_turns`, a message that is not an executed iteration (dspy's
    extract-fallback event) is skipped rather than voiding the whole list, because a progress report
    should still see the iterations around it.
    """
    from dspy.primitives.repl_types import REPLEntry, is_repl_event, split_repl_event

    history = kwargs.get(_HISTORY_KWARG[role])
    if role == "action":
        out = []
        for m in getattr(history, "messages", None) or []:
            if isinstance(m, dict) and is_repl_event(m):
                entry = split_repl_event(m)[1]
                if isinstance(entry, REPLEntry):
                    out.append((entry.code or "", entry.output or ""))
        return out
    return [(e.code or "", e.output or "") for e in getattr(history, "entries", None) or []
            if isinstance(e, REPLEntry)]


def call_history_turns(role: str, kwargs: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """The finished iterations one predictor call was handed, oldest first, or ``None``.

    Each is ``{reasoning, code, output, max_output_chars, variables_info, label}``; the last two
    are what the action call's event carried and ``None`` on the extract path. ``None`` overall when
    the history is missing or holds a message that is not an RLM event, which a view cannot shape.
    """
    from dspy.primitives.repl_types import REPLEntry, is_repl_event, split_repl_event

    history = kwargs.get(_HISTORY_KWARG[role])
    turns: list[dict[str, Any]] = []
    if role == "action":
        messages = getattr(history, "messages", None)
        if not isinstance(messages, list):
            return None
        for m in messages:
            if not (isinstance(m, dict) and is_repl_event(m)):
                return None
            inputs, entry, _ = split_repl_event(m)
            if not isinstance(entry, REPLEntry):
                return None
            turns.append({"reasoning": entry.reasoning, "code": entry.code, "output": entry.output,
                          "max_output_chars": entry.max_output_chars,
                          "variables_info": inputs.get("variables_info"),
                          "label": inputs.get("iteration")})
        return turns
    entries = getattr(history, "entries", None)
    if not isinstance(entries, list):
        return None
    return [{"reasoning": e.reasoning, "code": e.code, "output": e.output,
             "max_output_chars": e.max_output_chars, "variables_info": None, "label": None}
            for e in entries]


def view_history(role: str, turns: list[Mapping[str, Any]], items: Sequence[Any], *,
                 variables_info: list[str], default_chars: int,
                 kept: Sequence[str] = HISTORY_INPUTS) -> Any:
    """The history object a predictor call is handed under ``items``, for the live call and the render.

    One builder for both sides is what makes the render equal the request that was sent. ``turns``
    holds every finished iteration as :func:`call_history_turns` returns them; a synthetic event is
    labelled with its own label. An action event carries the action inputs ``kept`` names, as
    :func:`action_history` does: under a trace recorded before 2.4.0, a kept turn its own
    ``variables_info`` and a synthetic one the call's.
    """
    import dspy
    from dspy.primitives.repl_types import REPLEntry, REPLHistory, build_repl_event

    from .history_view import Keep, Replace, shown_part

    def entry(turn: Mapping[str, Any], item: Keep | Replace) -> Any:
        return REPLEntry(reasoning=shown_part(turn, item, "reasoning"),
                         code=shown_part(turn, item, "code"),
                         output=shown_part(turn, item, "output"),
                         max_output_chars=turn["max_output_chars"])

    if role == "action":
        events = []
        for item in items:
            if isinstance(item, Keep | Replace):
                turn = turns[item.iteration - 1]
                events.append(build_repl_event(
                    _event_inputs(turn["variables_info"], turn["label"], kept),
                    entry(turn, item)))
            else:
                events.append(build_repl_event(
                    _event_inputs(variables_info, item.label, kept),
                    REPLEntry(reasoning=item.reasoning, code=item.code, output=item.output,
                              max_output_chars=default_chars)))
        return dspy.History(messages=events)
    return REPLHistory(entries=[entry(turns[i.iteration - 1], i) for i in items],
                       max_output_chars=default_chars)


def with_turn_note(signature: Any) -> Any:
    """``signature`` with the turn-note input field appended (``history_view.TURN_NOTE_FIELD``)."""
    import dspy

    from .history_view import TURN_NOTE_DESC, TURN_NOTE_FIELD

    return signature.append(TURN_NOTE_FIELD, dspy.InputField(desc=TURN_NOTE_DESC), type_=str)


def call_signature(predictor: Any, kwargs: Mapping[str, Any]) -> Any:
    """The signature a predictor call formats with: the per-call one dspy passes, else its own."""
    return kwargs.get("signature") or predictor.signature


def with_call_history(role: str, kwargs: Mapping[str, Any], history: Any) -> dict[str, Any]:
    """``kwargs`` with the call's history replaced by ``history``."""
    return {**kwargs, _HISTORY_KWARG[role]: history}


def call_history_chars(role: str, kwargs: Mapping[str, Any]) -> int | None:
    """The output cap the call's history object applies to every entry, or ``None`` (the action call)."""
    return getattr(kwargs.get(_HISTORY_KWARG[role]), "max_output_chars", None) if role == "extract" else None


def call_variables_info(kwargs: Mapping[str, Any]) -> list[str]:
    return list(kwargs.get("variables_info") or [])


def call_iteration(kwargs: Mapping[str, Any]) -> int | None:
    """The 1-based number in an action call's ``N/max`` iteration label, or ``None``."""
    label = kwargs.get("iteration")
    try:
        return int(str(label).split("/", 1)[0])
    except (TypeError, ValueError):
        return None


def format_call_messages(predictor: Any, kwargs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The OpenAI-style messages this predictor call would send, formatted without callbacks.

    Used to measure a candidate view. It takes the path ``Predict.forward`` and ``Adapter.__call__``
    take up to the format: the predictor's own preprocessing, the adapter it would resolve, and that
    adapter's ``_call_preprocess``, which renames the planner's reasoning field to ``plan``. Callbacks
    are off so a measurement never reaches the kit's step capture, which records the call's real format.
    """
    import dspy
    from dspy.clients.capabilities import planning_scope

    with dspy.context(callbacks=[]):
        preprocess = predictor._forward_preprocess
        inputs = dict(kwargs)
        # 3.5.0 accepts **kwargs and returns the remaining inputs. 3.5.1 consumes a
        # mutable dict in place and resolves the adapter itself. Never mutate the actual call.
        params = inspect.signature(preprocess).parameters.values()
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
            from dspy.adapters.decision import resolve_adapter
            from dspy.adapters.utils import _get_adapter

            lm, config, signature, demos, inputs = preprocess(**inputs)
            adapter = resolve_adapter(lm, _get_adapter(), signature, predictor.fields, predictor.signature)
        else:
            adapter, lm, config, signature, demos = preprocess(inputs)
        lm_kwargs = dict(config)
        with planning_scope(lm, lm_kwargs):
            processed = adapter._call_preprocess(lm, lm_kwargs, signature, inputs)
            prompt = adapter.format(processed, demos, inputs)
    return prompt_messages(prompt) or []


def install_call_transform(predictor: Any, transform: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    """Make every call of ``predictor`` go through ``transform(kwargs)`` first.

    Set on the instance, under ``forward`` and ``aforward``, which ``Module.__call__`` and ``acall``
    look up after the callbacks fire. The predictor keeps its identity, so the trace's role lookup
    still finds it, and the adapter, the step capture and the LM see the transformed call.
    """
    cls = type(predictor)

    def forward(**kwargs: Any) -> Any:
        return cls.forward(predictor, **transform(kwargs))

    async def aforward(**kwargs: Any) -> Any:
        return await cls.aforward(predictor, **transform(kwargs))

    predictor.forward = forward
    predictor.aforward = aforward


#: Options ``dspy.RLM`` takes per call beside the task's inputs that the kit refuses, each with why.
#: ``tests/test_dspy_compat.py`` keeps this equal to :func:`runtime_option_names`, so an option a
#: newer dspy adds goes red there until it is given a reason here.
RLM_RUNTIME_OPTIONS_REFUSED: dict[str, str] = {
    "history_processor": "it rewrites the planner's history before each turn, and the trace rebuilds "
                         "that history from the recorded turns, so the requests would not verify",
    "interpreter_factory": "it replaces the interpreter the kit builds, and with it the sandbox guard, "
                           "the turn watchdog and the JSON-literal aliases; choose the interpreter "
                           "with RLMConfig.interpreter or RLMTask(interpreter=...)",
}

#: Arguments ``dspy.RLM`` takes per call as if they were inputs, that the kit refuses, each with
#: why. ``tests/test_dspy_compat.py`` keeps this equal to :func:`call_time_arg_names`.
RLM_CALL_TIME_ARGS_REFUSED: dict[str, str] = {
    "history": "an earlier conversation's events go before the run's own iterations, and the trace "
               "does not record them, so the requests would not verify (every call of such a run "
               "rendered verified: false); pass an earlier conversation as an input field instead",
}


def call_time_arg_names() -> frozenset[str]:
    """The arguments ``RLM.forward``/``aforward`` read out of the inputs: ``history`` on 3.5."""
    try:
        import dspy

        return frozenset(str(n) for n in getattr(dspy.RLM, "_CALL_TIME_ARGS", ()) or ())
    except Exception:  # pragma: no cover - defensive: never let this raise
        return frozenset()


def sub_lm_prompt_text(prompt: Any) -> str | None:
    """The text of a sub-LM call's prompt: the string itself, or a ``Request``'s user text parts.

    dspy's ``llm_query`` sends a string, or an lm15 ``Request`` when the prompt carries media; a
    media part is named by its type, so the trace says what was sent without the bytes.
    """
    if isinstance(prompt, str):
        return prompt
    from dspy.lm15 import Request, TextPart

    if not isinstance(prompt, Request):
        return None
    pieces = []
    for message in prompt.messages:
        for part in message.parts:
            pieces.append(part.text if isinstance(part, TextPart) else f"[{getattr(part, 'type', 'part')}]")
    return "".join(pieces)


# ---- dspy's own executions in the sandbox, which are not model turns -----------------------------

#: What ``RLM._prepare_serializable_vars`` prefixes the variable carrying an input it injects with,
#: and the statement ``SandboxSession.install`` runs to import dspy in the sandbox. Both are literals
#: in dspy's source; ``tests/test_dspy_compat.py`` reads that source so a change goes red there.
SETUP_INJECT_PREFIX = "_raw_"
SETUP_IMPORT_DSPY = "import dspy"


@lru_cache(maxsize=1)
def _bootstrap_source() -> str | None:
    try:
        from dspy.primitives.facade import BOOTSTRAP

        return str(BOOTSTRAP)
    except Exception:
        return None


def setup_execution(code: Any, variables: Any) -> str | None:
    """Which of dspy's own setup executions ``execute(code, variables)`` is, or ``None`` for a turn.

    Before the first turn dspy 3.5's ``RLM`` runs, in order: ``"bootstrap"``, its sandbox-session
    bootstrap (``SandboxSession.install``, variables ``{"__dspy_spec": ...}``); ``"import"``, a bare
    ``import dspy`` with no variables, when a typed value may cross into the sandbox; and ``"inject"``,
    one ``<name> = ...`` per input the interpreter's JSON cannot carry, with the value in a single
    ``_raw_<name>`` variable. A model turn always comes with the task's inputs as variables and, once
    the bootstrap ran, with dspy's rebind prelude in front, so it matches none of these.
    """
    variables = variables if isinstance(variables, dict) else {}
    if isinstance(code, str) and code == _bootstrap_source():
        return "bootstrap"
    if not variables and isinstance(code, str) and code.strip() == SETUP_IMPORT_DSPY:
        return "import"
    if len(variables) == 1 and isinstance(code, str):
        (key,) = variables
        if isinstance(key, str) and key.startswith(SETUP_INJECT_PREFIX):
            name = key[len(SETUP_INJECT_PREFIX):]
            if name and code.startswith(f"{name} = "):
                return "inject"
    return None


@lru_cache(maxsize=1)
def rebind_prelude() -> str:
    """The prelude dspy puts in front of every model turn once its sandbox session is installed.

    ``RLM`` runs ``_with_prelude(_REBIND, code)`` so a turn that imported dspy is bound to the session.
    The kit strips it wherever a turn's code is compared with the trajectory's, which records the code
    without it. Empty when the installed dspy has none.
    """
    try:
        from dspy.predict import rlm

        return str(getattr(rlm, "_REBIND", "") or "")
    except Exception:
        return ""


def strip_rebind_prelude(code: Any) -> Any:
    """``code`` as the model wrote it: dspy's rebind prelude removed, wherever dspy placed it."""
    prelude = rebind_prelude()
    if not prelude or not isinstance(code, str) or prelude not in code:
        return code
    return code.replace(prelude, "", 1)


def dspy_minor(version: Any = None) -> tuple[int, int] | None:
    """``(major, minor)`` of ``version``, or of the installed dspy when ``version`` is ``None``.

    ``None`` when the string has no readable major and minor.
    """
    if version is None:
        import dspy

        version = getattr(dspy, "__version__", None)
    if not isinstance(version, str):
        return None
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


# The outcome of each `parse_value` call dspy makes while one `_process_final_output` runs:
# `None` for a value that parsed, the exception for one that did not. Set only inside the kit's
# wrapper, so concurrent runs and anything else calling `parse_value` never see each other's.
_SUBMIT_PARSES: contextvars.ContextVar[list[BaseException | None] | None] = contextvars.ContextVar(
    "rlm_harness_submit_parses", default=None)
_PARSE_SHIM_LOCK = threading.Lock()


def _install_parse_shim() -> bool:
    """Put a recording wrapper around the ``parse_value`` dspy's RLM module calls, once.

    dspy parses each submitted value with the ``parse_value`` it imported into ``dspy.predict.rlm``,
    once per output field, in field order, and keeps only the text of a failure. The shim lets the
    kit read the exception dspy's own parse raised instead of parsing again, which would run the
    output model's validators a second time and spend a stateful validator's budget twice. It
    calls the original unchanged and re-raises what it raises; outside the kit's wrapper it records
    nothing.
    """
    try:
        import dspy.predict.rlm as rlm_mod
    except ImportError:
        return False
    with _PARSE_SHIM_LOCK:
        current = getattr(rlm_mod, "parse_value", None)
        if getattr(current, "_rlm_harness_shim", False):
            return True
        if not callable(current):
            return False
        original = current

        def parse_value(*args: Any, **kwargs: Any) -> Any:
            parses = _SUBMIT_PARSES.get()
            try:
                value = original(*args, **kwargs)
            except BaseException as exc:
                if parses is not None:
                    parses.append(exc)
                raise
            if parses is not None:
                parses.append(None)
            return value

        parse_value._rlm_harness_shim = True  # type: ignore[attr-defined]
        parse_value.__wrapped__ = original  # type: ignore[attr-defined]
        rlm_mod.parse_value = parse_value
        return True


def wrap_submit_check(
    rlm: Any, on_reject: Callable[[Any, list[str], list[BaseException | None] | None], None],
) -> bool:
    """Call ``on_reject(result, output_field_names, parses)`` each time this RLM rejects a SUBMIT.

    dspy checks a SUBMIT in ``RLM._process_final_output(result, output_field_names)``, which returns
    ``(parsed_outputs, None)`` or ``(None, error)``, and hands the error back to the planner as that
    turn's whole output. The kit wraps that method on this one instance, so concurrent runs never
    share it; the planner gets exactly the message it would without the wrapper, and an exception out
    of ``on_reject`` is swallowed. ``parses`` holds the outcome of each value dspy parsed during
    that check, in order (see :func:`_install_parse_shim`), or is ``None`` when the shim could not
    be installed. Returns ``False``, wrapping nothing, when the method is missing, which a later
    dspy may do: the caller then records no submit check, so the trace reads as not checked rather
    than as checked and clean.
    """
    original = getattr(rlm, "_process_final_output", None)
    if not callable(original):
        return False
    try:
        params = list(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        return False
    if params[:2] != ["result", "output_field_names"]:
        return False
    shimmed = _install_parse_shim()

    def checked(result: Any, output_field_names: list[str]) -> Any:
        token = _SUBMIT_PARSES.set([] if shimmed else None)
        try:
            outcome = original(result, output_field_names)
            parses = _SUBMIT_PARSES.get()
        finally:
            _SUBMIT_PARSES.reset(token)
        try:
            rejected = outcome[1] is not None
        except (TypeError, IndexError):
            rejected = False
        if rejected:
            with contextlib.suppress(Exception):
                on_reject(result, list(output_field_names), parses)
        return outcome

    rlm._process_final_output = checked
    return True


def submit_values(result: Any) -> Any:
    """A SUBMIT's values as ``_process_final_output`` validates them.

    Inside dspy's sandbox session a value can arrive as a REPL handle, which dspy converts with its
    private ``_from_repl`` before checking; this does the same, and returns the raw output when the
    installed dspy has no such conversion.
    """
    raw = getattr(result, "output", None)
    try:
        import dspy.predict.rlm as rlm_mod
    except ImportError:
        return raw
    session_var = getattr(rlm_mod, "_repl_session", None)
    convert = getattr(rlm_mod, "_from_repl", None)
    if session_var is None or convert is None or not isinstance(raw, dict):
        return raw
    if session_var.get() is None:
        return raw
    return {name: convert(value) for name, value in raw.items()}
