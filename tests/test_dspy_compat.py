"""``_dspy_compat``: the shims that hold every dspy fact the kit depends on.

WHY THIS FILE EXISTS. A dspy minor once renamed three things at once and every one of them failed
in a way the previous suite could not see:

1. The caller-owned interpreter moved to a positional argument of ``forward()`` → a HARD
   ``TypeError`` on every run, including the default pyodide path. Loud, at least.
2. ``max_iterations`` → ``max_iters`` → the old all-or-nothing ``try`` around the budget kwargs
   swallowed it and dropped ALL THREE caps to dspy's defaults. Silent.
3. ``CodeInterpreterError`` stopped being the recoverable interpreter error (the
   ``CodeExecutionError`` subclass took that role) → a per-turn sandbox timeout, and any exception
   the model's own code raised in the container, went from "retry next turn" to "kill the run".
   Silent, and only visible under load.

The kit supports one dspy minor (``>=3.5.0,<3.6.0``) while consumers pin the KIT. The cap stops a
fresh install silently resolving the NEXT breaking dspy; within the allowed range these shims are
still the only thing standing between a rename and a consumer's rollout. These tests assert each
shim's CONTRACT against the installed dspy, so the next rename lands here as a red test instead of
in someone's rollout.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from types import SimpleNamespace

import pytest

dspy = pytest.importorskip("dspy", reason="dspy not installed")

from rlm_harness import _dspy_compat


@pytest.fixture(autouse=True)
def _clear_caches():
    """Every shim is ``lru_cache``d (the installed dspy can't change mid-process), so a
    test that monkeypatches dspy must not leak its answer into the next one."""
    for fn in (
        _dspy_compat._rlm_init_signature,
        _dspy_compat._rlm_init_params,
        _dspy_compat._rlm_init_takes_var_keyword,
        _dspy_compat._interpreter_factory_param,
        _dspy_compat.reserved_tool_names,
        _dspy_compat.reserved_result_names,
        _dspy_compat.recoverable_interpreter_error,
        _dspy_compat.terminal_interpreter_error,
        _dspy_compat._lm_error_classes,
        _dspy_compat.python_fence_langs,
        _dspy_compat.forced_final_marker,
    ):
        fn.cache_clear()
    yield
    for fn in (
        _dspy_compat._rlm_init_signature,
        _dspy_compat._rlm_init_params,
        _dspy_compat._rlm_init_takes_var_keyword,
        _dspy_compat._interpreter_factory_param,
        _dspy_compat.reserved_tool_names,
        _dspy_compat.reserved_result_names,
        _dspy_compat.recoverable_interpreter_error,
        _dspy_compat.terminal_interpreter_error,
        _dspy_compat._lm_error_classes,
    ):
        fn.cache_clear()


# ---- budget caps ---------------------------------------------------------------


def test_budget_kwargs_are_all_accepted_by_the_installed_dspy():
    """THE regression for silent cap loss: every name the shim emits must be a real
    parameter of the installed ``dspy.RLM.__init__``, or the constructor raises and
    `_build_rlm`'s fallback quietly drops the caller's budget entirely."""
    resolved = _dspy_compat.rlm_budget_kwargs(
        max_iterations=7, max_llm_calls=11, max_output_chars=13
    )
    accepted = set(inspect.signature(dspy.RLM.__init__).parameters)
    assert set(resolved) <= accepted, (
        f"{sorted(set(resolved) - accepted)} is not a dspy.RLM kwarg on dspy "
        f"{dspy.__version__}; update _BUDGET_ALIASES"
    )


def test_all_three_budget_caps_are_mapped():
    """No cap may be silently dropped. The values must survive the renaming."""
    resolved = _dspy_compat.rlm_budget_kwargs(
        max_iterations=7, max_llm_calls=11, max_output_chars=13
    )
    assert len(resolved) == 3, f"a cap went missing: {resolved}"
    assert sorted(resolved.values()) == [7, 11, 13]


def test_iteration_cap_uses_whichever_name_this_dspy_has():
    resolved = _dspy_compat.rlm_budget_kwargs(
        max_iterations=7, max_llm_calls=11, max_output_chars=13
    )
    name = "max_iters" if "max_iters" in resolved else "max_iterations"
    assert resolved[name] == 7


def test_budget_prefers_the_newest_alias(monkeypatch):
    """When a dspy accepts BOTH spellings, send the newer one. The older is on its way out
    and a deprecation shim can vanish in a patch release.

    `_BUDGET_ALIASES` is monkeypatched to hold two names. Without that this test would be a
    TAUTOLOGY after 1.2.0 dropped the legacy spellings: the shim would have only one name to
    choose from, so the assertion could not fail however the preference logic behaved. What is
    under test is the ORDERING RULE, which has to outlive any particular alias list."""

    def _both(self, signature, max_iters=20, max_iterations=20,
              max_llm_calls=50, max_output_chars=10_000):
        ...

    monkeypatch.setattr(dspy.RLM, "__init__", _both, raising=True)
    monkeypatch.setattr(
        _dspy_compat, "_BUDGET_ALIASES",
        (("max_iterations", ("max_iters", "max_iterations")),
         ("max_llm_calls", ("max_llm_calls",)),
         ("max_output_chars", ("max_output_chars",))),
        raising=True,
    )
    for fn in (_dspy_compat._rlm_init_signature, _dspy_compat._rlm_init_params,
               _dspy_compat._rlm_init_takes_var_keyword):
        fn.cache_clear()

    resolved = _dspy_compat.rlm_budget_kwargs(
        max_iterations=7, max_llm_calls=11, max_output_chars=13
    )
    assert "max_iters" in resolved and "max_iterations" not in resolved


# ---- the interpreter seam ---------------------------------------------------------


def test_the_interpreter_seam_still_exists_on_this_dspy():
    """THE tripwire for the seam, which dspy has moved before.

    `interpreter_factory=` on the constructor is the only way in: `forward`/`aforward` take no
    interpreter. This asserts the CURRENT seam unconditionally: making it mirror the shim would
    make it a tautology and the seam would be untestable by construction.
    """
    name = _dspy_compat._interpreter_factory_param()
    assert name is not None, "this dspy accepts no interpreter factory at all"
    assert name in inspect.signature(dspy.RLM.__init__).parameters, (
        f"RLM.__init__ has no {name!r}: dspy moved the seam; update "
        f"`_dspy_compat._INTERPRETER_FACTORY_ALIASES`."
    )
    for method in (dspy.RLM.forward, dspy.RLM.aforward):
        params = inspect.signature(method).parameters
        assert name in params, f"{method.__name__} cannot override the interpreter any more"
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_dspy_ACTUALLY_INVOKES_the_factory_it_is_given():
    """The assertion the previous design lacked, which is why its break was silent.

    An earlier design passed an `interpreter_factory` purely as a metadata carrier that raised if
    called, on the premise that dspy never would. dspy calls it unconditionally, and nothing
    asserted the premise, so the guard fired in production instead of in CI. The factory really
    supplies the interpreter, so "dspy calls it" is the contract, not a hazard.
    """
    calls = []

    class _Fake:
        tools: dict = {}
        execution_instructions = "Test runtime."

        def start(self): ...
        def execute(self, code, variables=None): return ""
        def shutdown(self): calls.append("shutdown")

    def factory():
        calls.append("factory")
        return _Fake()

    rlm = dspy.RLM(dspy.Signature("doc: str -> answer: str"),
                   **_dspy_compat.interpreter_kwargs(factory, execution_instructions="Test runtime."))
    with rlm._interpreter_context({}, factory):
        pass
    assert calls[0] == "factory", "dspy did not invoke the factory; the seam moved again"
    # The OTHER half of the premise, and the half `sandbox.caller_owned` exists because of: dspy
    # shuts down what the factory returned. If this stops holding, the view is dead weight.
    assert "shutdown" in calls, "dspy no longer shuts down the interpreter it was handed"


def test_the_shim_RAISES_rather_than_silently_dropping_the_interpreter(monkeypatch):
    """A silently dropped factory means dspy builds its own bare `PythonInterpreter`: no watchdog,
    no JSON-literal aliases, no container boundary, no insecure-interpreter guard. That is the
    silent degradation `_dspy_compat` exists to prevent, so it must be loud."""
    def _init(self, signature, sub_lm=None, tools=None):   # no factory kwarg, no **kwargs
        ...

    monkeypatch.setattr(dspy.RLM, "__init__", _init)
    for fn in (_dspy_compat._rlm_init_signature, _dspy_compat._rlm_init_params,
               _dspy_compat._rlm_init_takes_var_keyword, _dspy_compat._interpreter_factory_param):
        fn.cache_clear()
    with pytest.raises(RuntimeError, match="cannot supply its own sandbox"):
        _dspy_compat.interpreter_kwargs(lambda: None)


# ---- recoverable vs terminal interpreter errors ----------------------------------


def test_recoverable_error_is_the_one_dspy_actually_catches():
    """The heart of failure mode 3. dspy's RLM catches its recoverable interpreter
    error and hands the model another turn; anything else ends the run. The shim must
    name the class that is on the CAUGHT side for the installed dspy."""
    from dspy.primitives import code_interpreter

    assert _dspy_compat.recoverable_interpreter_error() is code_interpreter.CodeExecutionError


def test_recoverable_error_is_catchable_as_the_base_class():
    """Consumers and the kit's own `except CodeInterpreterError` sites must keep
    working: the recoverable class has to remain a SUBCLASS of the base, not a sibling."""
    from dspy.primitives.code_interpreter import CodeInterpreterError

    assert issubclass(_dspy_compat.recoverable_interpreter_error(), CodeInterpreterError)


def test_sandbox_cancelled_is_never_caught_as_an_interpreter_error():
    """The `SandboxCancelled` invariant (docs/INVARIANTS.md), asserted against the REAL classes
    rather than by reading the code: a caller-driven cancel must not be absorbed by
    dspy's recoverable-error handling on ANY supported dspy, or it degrades into a
    retried turn and the cancel is silently ignored."""
    from dspy.primitives.code_interpreter import CodeInterpreterError

    from rlm_harness import SandboxCancelled

    assert not issubclass(SandboxCancelled, CodeInterpreterError)
    assert not issubclass(SandboxCancelled, _dspy_compat.recoverable_interpreter_error())
    assert not issubclass(SandboxCancelled, _dspy_compat.terminal_interpreter_error())
    # CodeInterpreterError sits under DSPyError. `SandboxCancelled` stands OUTSIDE dspy's hierarchy
    # entirely, and that is what makes it non-recoverable whatever dspy catches, so pin the root
    # too, not just the leaf.
    assert not issubclass(SandboxCancelled, dspy.DSPyError)


def test_terminal_error_is_not_the_recoverable_one_when_dspy_splits_them():
    from dspy.primitives import code_interpreter

    terminal = _dspy_compat.terminal_interpreter_error()
    assert terminal is code_interpreter.CodeInterpreterError
    assert terminal is not _dspy_compat.recoverable_interpreter_error()


# ---- the interpreter's execution instructions -------------------------------------


class _Descriptive:
    """A caller-owned interpreter that describes its own runtime, like the kit's own do."""

    execution_instructions = "Runs in a container. Subprocesses ARE available."
    tools: dict = {}

    def start(self): ...
    def execute(self, code, variables=None): return ""
    def shutdown(self): ...


def _kwargs_for(interp):
    return _dspy_compat.interpreter_kwargs(
        lambda: interp,
        execution_instructions=str(getattr(interp, "execution_instructions", "") or ""),
    )


def test_our_text_reaches_the_prompt_not_dspys_pyodide_default():
    """THE regression. Without this the action prompt tells a container run that subprocesses are
    unavailable, because dspy reads the text off the factory and its default is PythonInterpreter
    no matter what actually executes the code."""
    kwargs = _kwargs_for(_Descriptive())
    rlm = dspy.RLM(dspy.Signature("doc: str -> answer: str"), **kwargs)
    instructions = rlm.generate_action.signature.instructions
    assert "Subprocesses ARE available" in instructions
    assert "Pyodide" not in instructions


def test_a_module_carrying_the_factory_still_copies_and_serialises():
    """dspy copies and dumps modules (optimizers do it constantly). A factory object that broke
    `deepcopy` or `dump_state` would turn this shim into a landmine far from its call site."""
    import copy

    rlm = dspy.RLM(dspy.Signature("doc: str -> answer: str"), **_kwargs_for(_Descriptive()))
    assert copy.deepcopy(rlm) is not rlm
    assert isinstance(rlm.dump_state(), dict)


def test_an_interpreter_that_describes_nothing_stamps_nothing():
    """The factory is still passed, because it is the only way in; what a silent interpreter
    changes is only whether any text is stamped on it.

    And with nothing stamped there is NO "Execution environment:" section at all, not dspy's
    Pyodide default: dspy reads the attribute off the factory the kit supplies, and the kit always
    supplies one now. That is a prompt change from 1.13.0 for an undescribed custom interpreter,
    and an improvement, since the old behaviour asserted Pyodide about a runtime that was not it.
    The default `pyodide` path is unaffected, because there the kit stamps `PythonInterpreter`'s
    own text back."""
    for interp in (object(), None):
        kwargs = _kwargs_for(interp)
        assert len(kwargs) == 1
        factory = next(iter(kwargs.values()))
        assert not getattr(factory, "execution_instructions", "")


def test_blank_instructions_are_treated_as_absent():
    class _Blank:
        execution_instructions = "   "

    factory = next(iter(_kwargs_for(_Blank()).values()))
    assert not getattr(factory, "execution_instructions", "")


def test_every_interpreter_the_kit_ships_describes_itself():
    """A sweep, so a NEW kit interpreter cannot silently inherit dspy's Pyodide description, and
    so deleting one of these attributes goes red. `_JsonLiteralInterpreter` is deliberately
    absent: it subclasses PythonInterpreter, whose own text is already correct."""
    from rlm_harness.sandbox import build_interpreter
    from rlm_harness.testing import ScriptedInterpreter

    for interp in (build_interpreter("mock"), ScriptedInterpreter()):
        text = getattr(interp, "execution_instructions", "")
        assert isinstance(text, str) and text.strip(), f"{type(interp).__name__} describes nothing"
        assert "Pyodide" not in text
        # ...and the shim actually carries it, rather than the attribute being decorative.
        factory = next(iter(_kwargs_for(interp).values()))
        assert factory.execution_instructions == text


# ---- fast-failing non-retryable LM errors -----------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        dspy.LMAuthError("bad key"),
        dspy.LMBillingError("out of credit"),
        dspy.LMConfigurationError("no model configured"),
        dspy.LMUnsupportedModelError("unknown model"),
        dspy.LMUnsupportedFeatureError("no such feature"),
    ],
)
def test_lm_errors_dspy_calls_non_retryable_fail_fast(exc):
    """The core contract: an LM error dspy's OWN `is_retryable_lm_error` says not to retry
    must not burn the retry budget re-running the same doomed trajectory."""
    assert _dspy_compat.is_fast_fail_lm_error(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        dspy.LMRateLimitError("slow down"),
        dspy.LMTimeoutError("timed out"),
        dspy.LMServerError("500"),
        dspy.LMTransportError("connection reset"),
    ],
)
def test_lm_errors_dspy_calls_retryable_keep_retrying(exc):
    """The mirror: anything dspy's own helper calls retryable must not fast-fail here, this
    predicate must never be STRICTER than dspy's own classification."""
    assert _dspy_compat.is_fast_fail_lm_error(exc) is False


def test_context_window_exceeded_is_the_one_carve_out():
    """THE regression for the contested part of the design (CHANGELOG 1.2.0).
    `ContextWindowExceededError` is a non-retryable `LMInvalidRequestError` by dspy's own
    classification, but `run_with_retry` re-runs the WHOLE trajectory rather than resending the
    identical request. A later attempt can genuinely produce a shorter prompt that fits. It must
    keep retrying here even though dspy calls it non-retryable."""
    exc = dspy.ContextWindowExceededError()
    assert dspy.is_retryable_lm_error(exc) is False  # confirms the premise: dspy says no
    assert _dspy_compat.is_fast_fail_lm_error(exc) is False  # this shim disagrees, on purpose


def test_non_lm_exception_never_fast_fails():
    assert _dspy_compat.is_fast_fail_lm_error(ValueError("not an LM error at all")) is False


def test_unclassifiable_lm_error_still_gets_a_verdict():
    """`LMUnexpectedError` is dspy's own catch-all bucket for a failure it could not classify
    more precisely. It is still an `LMError` that `is_retryable_lm_error` calls non-retryable, so
    it fast-fails too: trusting dspy's classification rather than second-guessing it here."""
    assert _dspy_compat.is_fast_fail_lm_error(dspy.LMUnexpectedError("???")) is True


def test_missing_is_retryable_helper_degrades_to_never_fast_fail(monkeypatch):
    """A future/older dspy without `is_retryable_lm_error` must not be treated as
    'everything fast-fails': that would be MORE aggressive than today's behavior with no
    classification to back it. Degrade to the pre-existing behavior: always retry."""
    # DSPy 3.5.1 resolves a deleted attribute again on lookup. Use a module substitute
    # that genuinely lacks the attribute and keep the real error hierarchy.
    monkeypatch.setitem(sys.modules, "dspy", SimpleNamespace(
        LMError=dspy.LMError, ContextWindowExceededError=dspy.ContextWindowExceededError,
    ))
    assert _dspy_compat.is_fast_fail_lm_error(dspy.LMAuthError("bad key")) is False


def test_missing_lm_error_class_degrades_to_never_fast_fail(monkeypatch):
    """A dspy without `LMError` at all can't be classified: never fast-fail rather than guess."""
    monkeypatch.setitem(sys.modules, "dspy", SimpleNamespace(
        is_retryable_lm_error=dspy.is_retryable_lm_error,
    ))
    assert _dspy_compat.is_fast_fail_lm_error(dspy.LMAuthError("bad key")) is False


# ---- import hygiene --------------------------------------------------------------


def test_module_top_is_dspy_free():
    """`_dspy_compat` is on the dspy-free list (docs/INVARIANTS.md): importing it must NOT drag
    dspy in. It is imported at `task.py`'s module top and from inside `sandbox.py`, so a
    stray top-level `import dspy` here would quietly make `sandbox.py` dspy-bearing.
    Checked in a SUBPROCESS because this test session has already imported dspy."""
    import sys

    code = (
        "import sys; import rlm_harness._dspy_compat as m; "
        "assert 'dspy' not in sys.modules, 'importing _dspy_compat pulled in dspy'; "
        "assert callable(m.recoverable_interpreter_error); print('ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_importing_the_package_still_does_not_import_dspy():
    """The companion invariant: `import rlm_harness` stays cheap. `task.py` imports
    `_dspy_compat` at ITS module top, which is fine only because `task.py` itself is a
    lazy `__getattr__` re-export: this pins that it stayed that way."""
    import sys

    code = (
        "import sys, rlm_harness; "
        "assert 'dspy' not in sys.modules, 'import rlm_harness pulled in dspy'; print('ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_every_lazy_name_is_declared_for_type_checkers():
    """The lazy re-exports reach a type checker as their real types only through the
    `if TYPE_CHECKING:` block in `__init__.py`. Without it, pyright types every lazy name as one
    union of everything `__getattr__` returns, with `Any` as just one member, so a consumer's
    `class T(RLMTask)` fails with "Argument to class must be a base class" (the package ships
    `py.typed`) and an IDE cannot jump to the definition. Nothing at runtime reads that block, so a
    name added to `__getattr__` alone passes every other test: this pins the two lists together.
    The lazy set is read from a fresh interpreter, where nothing has been bound onto the module yet."""
    import ast
    import json

    import rlm_harness

    code = (
        "import json, rlm_harness; "
        "print(json.dumps([n for n in rlm_harness.__all__ if n not in vars(rlm_harness)]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    lazy = set(json.loads(proc.stdout))
    assert {"RLMTask", "configure"} <= lazy  # the probe sees the lazy names at all

    tree = ast.parse(inspect.getsource(rlm_harness))
    blocks = [
        node for node in tree.body
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
    ]
    assert len(blocks) == 1, "expected one top-level `if TYPE_CHECKING:` block in rlm_harness/__init__.py"
    declared = {
        alias.asname or alias.name
        for stmt in blocks[0].body if isinstance(stmt, ast.ImportFrom)
        for alias in stmt.names
    }
    assert declared == lazy, (
        f"lazy but not declared: {sorted(lazy - declared)}; declared but not lazy: {sorted(declared - lazy)}"
    )
    for name in sorted(lazy):  # and each one still resolves through `__getattr__`
        getattr(rlm_harness, name)


# ---- degraded introspection ------------------------------------------------------


def test_var_keyword_signature_falls_back_to_the_current_names(monkeypatch):
    """A dspy whose ``RLM.__init__`` is ``(*args, **kwargs)`` tells us nothing: probing names
    proves nothing, so send the names this kit currently targets and let the constructor judge.

    This branch is live (`_rlm_init_takes_var_keyword` has a real caller), and it reads
    `candidates[-1]`, so changing `_BUDGET_ALIASES` changes what it sends. This test is the only
    coverage of that."""

    def _opaque(self, *args, **kwargs):
        ...

    monkeypatch.setattr(dspy.RLM, "__init__", _opaque, raising=True)
    for fn in (_dspy_compat._rlm_init_signature, _dspy_compat._rlm_init_params,
               _dspy_compat._rlm_init_takes_var_keyword):
        fn.cache_clear()

    resolved = _dspy_compat.rlm_budget_kwargs(
        max_iterations=7, max_llm_calls=11, max_output_chars=13
    )
    assert resolved == {"max_iters": 7, "max_llm_calls": 11, "max_output_chars": 13}


# ---- copying an LM the kit only duck-types ------------------------------------------------


def test_copy_lm_asks_the_TYPE_not_the_instance():
    """An instance `getattr` is what a `unittest.mock` double manufactures for ANY name, and a mock
    sub-LM is a base the kit supports wrapping, so `getattr(lm, "copy")` would return a child mock
    and call it a copy. This is the same trap `_ensure_sub_call_recording`'s `records_sub_call`
    probe is `is True` for."""
    from unittest.mock import MagicMock

    m = MagicMock()
    assert getattr(type(m), "copy", None) is None       # the class has none...
    assert m.copy is not None               # ...the instance manufactures one
    out = _dspy_compat.copy_lm(m, rollout_id=1)
    assert out is not m
    assert out.kwargs["rollout_id"] == 1, "the updates were lost to a manufactured copy()"


def test_copy_lm_delegates_to_dspys_own_copy_for_a_real_LM():
    """A real `dspy.LM` knows how to copy itself, including the private state `LM.copy` reads; the shim must defer to it rather than shallow-copying around it."""
    lm = dspy.LM("openai/gpt-4o-mini", api_key="x")
    assert _dspy_compat.copy_lm(lm, rollout_id=7).kwargs["rollout_id"] == 7
    assert lm.kwargs.get("rollout_id") is None, "the original was mutated"


def test_a_copied_subscription_lm_still_routes_through_its_own_engine():
    """`copy_lm` must not quietly lose a subscription LM's engine.

    `copy_lm` is used for a `rollout_id` variant, and a copy that lost its engine would send every
    later call somewhere else, silently.
    """
    import os
    import types

    import rlm_harness

    mod = types.ModuleType("claude_agent_sdk")
    mod.ClaudeAgentOptions = object
    mod.ResultMessage = object
    mod.query = lambda **kwargs: None
    sys.modules["claude_agent_sdk"] = mod
    had_key = os.environ.pop("ANTHROPIC_API_KEY", None)
    try:
        from rlm_harness.community.claude_agent_lm import _AsyncClaudeAgentEngine, _ClaudeAgentEngine

        lm = rlm_harness.ClaudeAgentLM("sonnet")
        dup = _dspy_compat.copy_lm(lm, rollout_id=1)
        assert type(dup) is type(lm)
        assert isinstance(dup.engine, _ClaudeAgentEngine), "a copied LM would call litellm"
        assert isinstance(dup._async_engine_spec, _AsyncClaudeAgentEngine)
        assert dup.kwargs.get("rollout_id") == 1, "the variant lost what it was copied for"
        # And the cache default survives the copy: see `claude_agent_lm`'s `setdefault("cache")`.
        assert _dspy_compat.lm_cache_is_live(dup) is False
    finally:
        sys.modules.pop("claude_agent_sdk", None)
        if had_key is not None:
            os.environ["ANTHROPIC_API_KEY"] = had_key


def test_copy_lm_merges_updates_into_kwargs_when_the_base_has_no_copy():
    """The fallback mirrors `BaseLM.copy`'s own rule, for a duck-typed base that has no `copy`."""
    class _Bare:
        def __init__(self):
            self.model = "bare/lm"
            self.kwargs = {"temperature": 0}

    base = _Bare()
    dup = _dspy_compat.copy_lm(base, rollout_id=3)
    assert dup is not base
    assert dup.kwargs == {"temperature": 0, "rollout_id": 3}
    assert base.kwargs == {"temperature": 0}, "the original was mutated"


def _typed_response(*texts):
    """dspy's typed sub-LM response carrying `texts` as separate text parts, built from dspy's own
    types rather than a stub, because the point is to pin the shim against the real shape."""
    from dspy.lm15 import Message, Response, TextPart, Usage

    return Response(id=None, model="m", finish_reason="stop", usage=Usage(),
                    message=Message(role="assistant", parts=tuple(TextPart(text=t) for t in texts)))


# ---- the sub-LM response contract --------------------------------------------------------------


def test_sub_lm_response_shims_round_trip_both_shapes_dspy_accepts():
    """`RLM._query_lm` accepts an lm15 `Response` OR the `list[str | dict]` a string call returns.
    Both shims must read and rebuild each without changing the type or touching the original.
    Wrapping a typed response in a list makes dspy raise, so the shape is pinned here."""
    typed = _typed_response("hello")
    for original, expected in ((typed, "hello"), (["hello"], "hello"), ([{"text": "hello"}], "hello")):
        assert _dspy_compat.sub_lm_response_text(original) == expected
        rebuilt = _dspy_compat.sub_lm_response_with_text(original, "REPLACED")
        assert _dspy_compat.sub_lm_response_text(rebuilt) == "REPLACED"
        assert _dspy_compat.sub_lm_response_text(original) == expected, "the original was mutated"
    assert type(_dspy_compat.sub_lm_response_with_text(typed, "R")) is dspy.lm15.Response


def test_a_typed_responses_text_JOINS_its_text_parts():
    """The fact the substitution shim is built on: because `.text` joins every text part, replacing
    only the first would leave the rest appended to the substituted text. If a dspy release made
    it return only the FIRST part, dropping the later ones would become wrong and this is where
    that surfaces. The alternative is a silently truncated sub-LM answer.

    The SEPARATOR is not asserted, only the joining: the shim is correct for any separator. What
    must stay true is that more than one part contributes."""
    joined = _typed_response("A", "B").text
    assert "A" in joined and "B" in joined
    assert joined != "A", "only the first text part reached `.text`; the shim now truncates"


def test_an_unrecognised_sub_lm_shape_reads_as_None_rather_than_a_guess():
    """`None` is what tells the caller to hand the object back untouched so dspy can raise its own
    error. Guessing a string here would convert a loud failure into a silent empty completion."""
    for junk in (None, [], "a bare string", object(), 42):
        assert _dspy_compat.sub_lm_response_text(junk) is None


# ---- the sub-LM-adjacent dspy facts a rubric's generic surface needs ---------------------------


def test_python_fence_langs_resolves_through_INTROSPECTION_not_the_fallback(monkeypatch):
    """The shim keeps a hardcoded fallback so a dspy-free report renderer never `ImportError`s,
    which is exactly why a value-equality assertion proves nothing: the fallback satisfies it by
    construction. Replacing the lookup body with `raise ImportError` passed the entire suite in the
    first version of this test.

    So: perturb dspy's constant and require the shim to FOLLOW it. If it does not, the shim is
    serving its fallback and a dspy rename is silent, and not in a safe direction, since a stale
    set counts EXECUTED turns as refused ones the day dspy adds a lang."""
    import dspy.predict.rlm as rlm_mod

    assert hasattr(rlm_mod, "_PYTHON_FENCE_LANGS"), "dspy renamed the constant the shim reads"
    monkeypatch.setattr(rlm_mod, "_PYTHON_FENCE_LANGS", {"zzz-not-a-real-lang"})
    _dspy_compat.python_fence_langs.cache_clear()   # the autouse fixture clears it again after
    assert _dspy_compat.python_fence_langs() == frozenset({"zzz-not-a-real-lang"}), (
        "python_fence_langs() is serving its fallback, not introspecting dspy"
    )


def _dspy_would_refuse(code: str) -> bool:
    """The oracle: dspy's OWN private stripper, imported unguarded on purpose.

    A `try/except ImportError: skip` here would make a rename leave the mirror unverified and
    silent: the 1.0.1 failure this module exists to prevent. The module-level `importorskip`
    already covers a dspy-free environment."""
    from dspy.predict.rlm import _strip_code_fences

    try:
        _strip_code_fences(code)
        return False
    except SyntaxError:
        return True


_FENCE_TABLE = [
    "Here is my plan:\n```json\n{}\n```",          # prose before the fence
    "```\n```json\n{}\n```\n```",                  # decorative outer pair
    "```\n```\n```go\nx\n```\n```\n```",           # multi-level decorative
    "```\n```json\n{}\n```",                       # UNBALANCED decorative (open only)
    'md = """\n```bash\nx\n```\n"""',              # fence buried in a string literal
    "\n\n   ```json\n{}\n```",                     # leading whitespace
    "\t```rust\nx\n```",                           # leading tab
    "```json",                                     # no trailing newline -> dspy RUNS it
    's = "```json"',                               # trailing-quote tag
    "```JSON\n{}\n```",                            # uppercase tag
    '```json title="x"\n{}\n```',                  # tag with an attribute
    "```   json   \nbody\n```",                    # whitespace-padded tag
    "```\nx=1\n```",                               # BARE fence: crashes every shortcut
    "````python\nx=1\n````",                       # four backticks
    "`````python\nx\n`````",                       # five backticks
    "~~~json\nx\n~~~",                             # not a fence at all
    "```python\r\nx=1\r\n```",                     # CRLF
    "x=1\r\n```bash",                              # CRLF, fence at EOF
    "```　json\nx\n```",                            # ideographic space in the tag
    "```python\nx\n```\n```bash\ny\n```",          # python first, then other
    "```bash\nx\n```\n```python\ny\n```",          # other first, then python
    'print("```")',                                # a fence inside a string on an ACCEPTED cell
    "x = 1",                                       # no fence
    "",
    "   ",
    # Three rows added after a check found the corresponding mirror lines uncovered. Each is the
    # ONLY entry that distinguishes a correct port from dropping one specific step.
    "```PYTHON\nx=1\n```",                          # `.lower()`: dspy ACCEPTS this; a mutant refuses
    "x = 1\n```\ny = 2",                            # the empty-tag guard: dropping it IndexErrors
    "\n```\n```json\n{}\n```\n```",                 # the leading `.strip()`, with a decorative pair
    # The SECOND `"```" not in code` return, at the only input that reaches it: after the
    # decorative pop this cell has no fence left, so without that return `code[find+3:]` slices
    # from -1 and parses "o" as the tag. dspy accepts it; the mutant refuses. A fuzz of 36,882
    # cells found 81 such disagreements, all of this shape.
    "```\nfoo\nbar\n```",
    # Seven more, one per mirror line successive checks found unpinned. Each is the ONLY row that separates the
    # shipped port from dropping that one step: verified individually, and each mutation was
    # measured against dspy over 70k cells first, so none of these is an equivalent mutant.
    "```\rfoo\nbar\r```",                           # `splitlines()`, not `split("\n")`  (5,355 diffs)
    '```\nmd = """\n```bash\nz\n```\n"""',           # the decorative loop's LAST-line condition (15)
    "``` \n```json\nx\n```\n```",                    # `lines[0].strip()`, not `lines[0]`      (49)
    " ```\n```json\nx\n```\n ```",                   # `lines[-1].strip()`                     (24)
    "```",                                         # `len(lines) >= 2`, since `>= 1` IndexErrors  (1,290)
    "``` \nx=1",                                    # `lang_line.strip()`: dropping it IndexErrors (281)
    # A seventh, for the `.strip()` AFTER the join: the decorative pop can leave a trailing "",
    # so the join ends in "\n" and `partition` then finds a separator where dspy finds none.
    # dspy RUNS this cell; without that strip the mirror refuses it. (25 diffs over 200k cells.)
    "```\n```json\n\n```",
]

# The FIRST `"```" not in code` return (before the decorative pop) is a PROVABLY EQUIVALENT MUTANT:
# `splitlines()`/`"\n".join()` cannot introduce a backtick, so the second return catches everything
# it would. Recorded rather than chased: no test can redden it, and it is a fast path, not a guard.


def test_dspy_refuses_fence_mirrors_dspys_own_stripper():
    """The shim is a VERBATIM mirror of the `_`-private `_strip_code_fences`, so the test is a
    cross-check against that function itself rather than against a table of expected answers.

    Every line of the port is load-bearing. Measured against tens of thousands of real and fuzzed
    cells, a `re.search(r"```([^\\n`]*)")` + `split()[0]` shortcut produced 1,764 disagreements and
    3,855 IndexError CRASHES (it dies on a BARE ``` fence, the commonest shape) and a prose
    paraphrase that drops the `.strip()` or either early return still crashed 673 times. Both are
    the mutations this test exists to redden."""
    for code in _FENCE_TABLE:
        assert _dspy_compat.dspy_refuses_fence(code) == _dspy_would_refuse(code), repr(code)


def test_dspy_refuses_fence_never_raises_on_a_non_string():
    """Shape drift, a hand-built event, or a future dspy renaming the payload key. Counting it as
    NOT refused keeps a caller's total an `int` rather than making it unmeasurable, and keeps a
    consumer's dspy-free report renderer from getting an exception out of a metric."""
    for junk in (None, 42, 3.5, b"x", [], {}, object(), True):
        assert _dspy_compat.dspy_refuses_fence(junk) is False


def test_forced_final_marker_matches_a_REAL_forced_final_run(tmp_path):
    """The marker is a bare literal in dspy with no constant behind it, so asserting the shim's
    return value against the same literal would assert the kit against itself and stay green
    through any rename. This drives dspy's actual fall-through branch instead: a
    `ScriptedInterpreter` with no steps never SUBMITs, so the turn loop runs to `max_iterations`
    and dspy forces an extract."""
    import asyncio

    from pydantic import BaseModel

    import rlm_harness.runtime as rt
    from rlm_harness import RLMConfig, RLMTask
    from rlm_harness.testing import ScriptedInterpreter, scripted_lm, submit
    from rlm_harness.trace import EVENT_FINAL, TraceRecorder, load_events

    class _Out(BaseModel):
        x: int

    class T(RLMTask):
        signature = "q: str -> answer: _Out"
        output_field = "answer"
        output_model = _Out

    # One planner turn per iteration, then the shape `_extract_fallback`'s own `extract` call needs:
    # the SIGNATURE's output fields, not {reasoning, code}.
    turns = [{"reasoning": "no submit", "code": "print(1)"}] * 2 + [{"answer": {"x": 7}}]
    rt.configure(
        RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                  max_iterations=2),
        main_lm=scripted_lm(turns), sub_lm=scripted_lm(turns),
    )
    path = str(tmp_path / "t.jsonl")
    with TraceRecorder(path, run_id="r"):
        asyncio.run(T(interpreter=ScriptedInterpreter([])).arun(q="hi"))
    final = [e for e in load_events(path) if e["type"] == EVENT_FINAL][0]
    assert final["payload"]["final_reasoning"] == _dspy_compat.forced_final_marker(), (
        "dspy changed its forced-final marker; every budget_exhausted in the fleet now reads False"
    )

    # THE CONTROL RUN. Without it the assertion above is not a measurement: a dspy that wrote this
    # string on EVERY run would produce exactly that output. A run that SUBMITs must not match.
    submitted = str(tmp_path / "submitted.jsonl")
    rt.configure(
        RLMConfig(main_model="x", sub_model="x", interpreter="mock", observe=False,
                  max_iterations=6),
        main_lm=scripted_lm([{"reasoning": "submit", "code": "SUBMIT(answer={'x': 1})"}]),
        sub_lm=scripted_lm([{"reasoning": "submit", "code": "SUBMIT(answer={'x': 1})"}]),
    )
    with TraceRecorder(submitted, run_id="r2"):
        asyncio.run(T(interpreter=ScriptedInterpreter([submit({"answer": {"x": 1}})])).arun(q="hi"))
    control = [e for e in load_events(submitted) if e["type"] == EVENT_FINAL][0]
    assert control["payload"]["final_reasoning"] != _dspy_compat.forced_final_marker(), (
        "a run that SUBMITted also carries the forced-final marker: the field discriminates nothing"
    )


def test_the_fence_lang_FALLBACK_matches_what_dspy_actually_says(monkeypatch):
    """The fallback's own contents, pinned against the introspected value as the oracle.

    They must be equal, and only forcing the fallback path can check that, with dspy installed the
    shim returns the introspection, so a bogus entry in the fallback set is invisible. Those two
    lines were the only new production lines in this release with no coverage at all, and the
    hazard is named in the shim's own docstring: a stale set counts EXECUTED turns as refused ones
    the day dspy adds a lang, for every dspy-free reader."""
    import dspy.predict.rlm as rlm_mod

    truth = frozenset(rlm_mod._PYTHON_FENCE_LANGS)
    monkeypatch.delattr(rlm_mod, "_PYTHON_FENCE_LANGS")     # force the ImportError branch
    _dspy_compat.python_fence_langs.cache_clear()   # the autouse fixture clears it again after
    assert _dspy_compat.python_fence_langs() == truth, (
        "the hardcoded fallback has drifted from what dspy actually accepts"
    )


# --- 1.10.0 token-budget shims -------------------------------------------------------------
#
# The behavioural cases live in `tests/test_token_budget.py`; these are the RENAME TRIPWIRES the
# `_dspy_compat` invariant asks for -- each asserts the shim's contract against the INSTALLED dspy,
# so a rename goes red HERE rather than silently degrading a trace to "no budget recorded".

def test_applied_lm_budget_finds_the_cap_under_dspys_current_key():
    """dspy rewrites `max_tokens` to `max_completion_tokens` for reasoning models. If it renames
    either, or stops rewriting, this is where it surfaces."""
    import dspy

    from rlm_harness._dspy_compat import applied_lm_budget

    assert applied_lm_budget(dspy.LM("openai/gpt-4o-mini", max_tokens=4096)) == {
        "cap": 4096, "key": "max_tokens",
    }
    assert applied_lm_budget(dspy.LM("openai/o3", max_tokens=16384)) == {
        "cap": 16384, "key": "max_completion_tokens",
    }


def test_the_usage_tracker_is_reachable_through_public_dspy_settings():
    """`dspy.settings.usage_tracker` is the PUBLIC read; `module.py`'s `thread_local_overrides` is
    the evidence for the behaviour, never the API. If dspy moves it, this goes red."""
    from dspy.utils.usage_tracker import track_usage

    from rlm_harness._dspy_compat import current_usage_tracker, usage_tracking

    assert current_usage_tracker() is None
    with track_usage() as outer:
        assert current_usage_tracker() is outer
        with usage_tracking() as reused:
            assert reused is outer, "the shim shadowed the caller's tracker"


def test_usage_data_is_keyed_by_the_model_name_string():
    """A real dspy call, asserting the tracker's SHAPE: model-name string keys, one appended entry
    per call, carrying `completion_tokens`."""
    import dspy
    from dspy.utils.dummies import DummyLM
    from dspy.utils.usage_tracker import track_usage

    from rlm_harness._dspy_compat import usage_baseline, usage_since

    lm = DummyLM([{"answer": "x"}])
    with track_usage() as tracker, dspy.context(lm=lm):
        base = usage_baseline(tracker)
        lm("hi")                    # the LM call itself is what reaches `add_usage`
        fresh = usage_since(tracker, base)
    assert list(fresh) and all(isinstance(k, str) for k in fresh)
    assert all("completion_tokens" in c for calls in fresh.values() for c in calls)


def test_usage_since_returns_raw_per_call_entries_with_unknown_keys_intact():
    """An LM may report facts dspy has no field for. `usage_since` must hand them back UNCHANGED,
    one entry per call and in call order: because it reads `usage_data` rather than dspy's
    aggregator, and the kit's whole per-call usage record rests on that.

    Deliberately vendor-neutral: an arbitrary extra key, not any adapter's. The shim's contract is
    with dspy, and it should not carry a caller's shape."""
    from dspy.utils.usage_tracker import track_usage

    from rlm_harness._dspy_compat import usage_baseline, usage_since

    extra = {"anything": {"nested": [{"a": 1}]}}
    with track_usage() as tracker:
        base = usage_baseline(tracker)
        tracker.add_usage("m", {"prompt_tokens": 1, **extra})
        tracker.add_usage("m", {"prompt_tokens": 2})
        fresh = usage_since(tracker, base)
    assert [c["prompt_tokens"] for c in fresh["m"]] == [1, 2], "call order or count was lost"
    assert fresh["m"][0]["anything"] == extra["anything"], "an unknown key was reshaped"
    assert "anything" not in fresh["m"][1], "a key leaked between calls"


def test_the_aggregator_survives_a_nested_value_on_this_dspy():
    """WHY a caller putting structured data in a usage entry nests it one level.

    `get_total_tokens()` merges a model's entries, and dspy calls it ITSELF from `Module.__call__`
    whenever `dspy.configure(track_usage=True)` is set, so whatever it does with a value that is
    not a count happens inside a caller who never wrote `get_total_tokens`. WHAT it does with a bare
    list has changed between dspy versions (one raised `TypeError: int + list`, one keeps the FIRST
    value and drops later ones silently) and is deliberately NOT asserted here: pinning either
    arithmetic asserts something the kit does not depend on, and reddens on the next upstream
    tidy-up.

    **A merged entry CAN reach the trace, so "the kit never reads a merge" would be too strong.**
    The kit reads `tracker.usage_data` per call, but dspy merges for it in one place:
    `call_result.combine()` folds usage when a single LM call yields several results, and
    `finalize` records the MERGED dict. Nesting is what keeps such an entry readable rather than
    arithmetic, and the trace format freezes the shape regardless: see
    `claude_agent_lm._api_rounds`.

    The kit's contract is therefore narrow: a dict-nested value REACHES the merged result, in
    either call order, and the merge does not raise. A BARE list is what has no defined outcome
    across versions, which is the whole reason the payload nests.
    """
    from dspy.utils.usage_tracker import track_usage

    def totals(first, second):
        with track_usage() as tracker:
            tracker.add_usage("m", {"prompt_tokens": 1, **first})
            tracker.add_usage("m", {"prompt_tokens": 1, **second})
            return tracker.get_total_tokens()

    nested = {"x": {"rounds": [{"a": 1}]}}
    for merged in (
        totals(nested, {}),                              # WITH then WITHOUT: the order that raised
        totals({}, nested),
        totals(nested, {"x": {"rounds": [{"a": 2}]}}),    # both carry one
    ):
        assert merged["m"]["prompt_tokens"] == 2, "the counts stopped adding"
        rounds = merged["m"]["x"]["rounds"]
        assert isinstance(rounds, list) and {"a": 1} in rounds, "the nested value was dropped"

    # THE NEGATIVE HALF, which is the entire reason `_api_rounds` nests rather than a nicety. A
    # BARE list does not survive intact, and dspy versions have failed it differently (a reversed
    # concatenation, a `TypeError` on the mixed shape, or keeping only the FIRST), which is why the
    # assertion is written as "does not survive" rather than naming an outcome; the `except` covers
    # the version that raised.
    bare_survived = False
    try:
        flat = totals({"x": [{"a": 1}]}, {"x": [{"a": 2}]})
        bare_survived = flat["m"]["x"] == [{"a": 1}, {"a": 2}]
    except TypeError:
        pass                                              # only reachable for the MIXED shape
    assert not bare_survived, (
        "a bare list now merges cleanly, so the nesting in `_api_rounds` may no longer be needed; "
        "re-read that docstring before simplifying it"
    )




def test_lm_cache_is_live_reads_the_flag_dspy_gates_the_cache_on():
    """dspy 3.5 consults its response cache when `lm.cache` is true and the LM has not opted out
    through `_cache_responses` (what `DummyLM` sets). Asserted against the real classes."""
    dspy = pytest.importorskip("dspy")
    from dspy.utils.dummies import DummyLM

    assert _dspy_compat.lm_cache_is_live(dspy.LM("openai/gpt-4o", api_key="k")) is True
    assert _dspy_compat.lm_cache_is_live(dspy.LM("openai/gpt-4o", api_key="k", cache=False)) is False
    dummy = DummyLM([{"answer": "x"}])
    assert dummy.cache is True, "the premise: a DummyLM keeps dspy's default flag"
    assert _dspy_compat.lm_cache_is_live(dummy) is False


# ---- runner.js error-args patch, and the interpreter session reset ---------------------------


def _stock_runner(tmp_path, body: str) -> str:
    path = tmp_path / "runner.js"
    path.write_text(body, encoding="utf-8")
    return str(path)


def test_the_runner_patch_replaces_exactly_the_error_args_helper(tmp_path):
    stock = _stock_runner(tmp_path, "// head\n" + _dspy_compat._RUNNER_ERROR_ARGS + "// tail\n")
    _dspy_compat._remove_patched_runners()
    patched = _dspy_compat.runner_path_with_safe_error_args(stock)
    assert patched != stock
    with open(patched, encoding="utf-8") as f:
        text = f.read()
    assert text == "// head\n" + _dspy_compat._RUNNER_ERROR_ARGS_SAFE + "// tail\n"
    with open(stock, encoding="utf-8") as f:
        assert f.read().count(_dspy_compat._RUNNER_ERROR_ARGS) == 1


def test_the_runner_patch_retires_itself_when_dspy_changed_the_helper(tmp_path):
    """The upstream fix changes this text, and then the stock runner is the right one."""
    stock = _stock_runner(tmp_path, "def last_exception_args():\n    return json.dumps(x, default=repr)\n")
    _dspy_compat._remove_patched_runners()
    assert _dspy_compat.runner_path_with_safe_error_args(stock) == stock


def test_the_runner_patch_falls_back_to_stock_when_unreadable(tmp_path):
    _dspy_compat._remove_patched_runners()
    missing = str(tmp_path / "no-such-runner.js")
    assert _dspy_compat.runner_path_with_safe_error_args(missing) == missing


def test_failed_runner_write_discards_the_partial_copy_and_can_retry(tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path

    stock = _stock_runner(tmp_path, _dspy_compat._RUNNER_ERROR_ARGS)

    def fail_write(path, mode="r", **kwargs):
        if mode == "w":
            Path(path).write_text("partial", encoding="utf-8")
            raise OSError("disk full")
        return open(path, mode, **kwargs)

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(_dspy_compat, "open", fail_write, raising=False)
        assert _dspy_compat.runner_path_with_safe_error_args(stock) == stock
    assert list(tmp_path.iterdir()) == [Path(stock)]
    try:
        copy = _dspy_compat.runner_path_with_safe_error_args(stock)
        assert copy != stock and Path(copy).is_file()
        assert _dspy_compat.runner_path_with_safe_error_args(stock) == copy
    finally:
        _dspy_compat._remove_patched_runners()
    assert list(tmp_path.iterdir()) == [Path(stock)]


def test_concurrent_first_calls_share_one_runner_directory(tmp_path, monkeypatch):
    import tempfile
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    stock = _stock_runner(tmp_path, _dspy_compat._RUNNER_ERROR_ARGS)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    start = threading.Barrier(4, timeout=5)

    def get_path():
        start.wait()
        return _dspy_compat.runner_path_with_safe_error_args(stock)

    try:
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(get_path) for _ in range(4)]
            paths = {job.result() for job in futures}
        assert len(paths) == 1 and stock not in paths
        assert len(list(tmp_path.glob("rlm-harness-runner-*"))) == 1
    finally:
        _dspy_compat._remove_patched_runners()
    assert list(tmp_path.iterdir()) == [Path(stock)]


def test_installed_runner_preserves_json_errors_and_strict_submit_without_deno():
    """CI can check the embedded Python helper on each DSPy patch even without Deno."""
    import json
    from pathlib import Path

    from dspy.primitives.python_interpreter import PythonInterpreter

    stock = PythonInterpreter()._get_runner_path()
    path = _dspy_compat.runner_path_with_safe_error_args(stock)
    source = Path(path).read_text(encoding="utf-8")
    header = "def last_exception_args():"
    assert source.count(header) == 1
    helper = source[source.index(header):].split("\n\n", 1)[0]
    state = SimpleNamespace(last_exc=ValueError(float("nan")))
    namespace = {"sys": state, "json": json}
    exec(helper, namespace)  # noqa: S102 - the installed runner's Python helper
    encode = namespace["last_exception_args"]
    assert json.loads(encode()) == ["nan"]

    class _DSPyFinalOutput(BaseException):
        pass

    for bad in (float("inf"), {1, 2}, b"raw"):
        state.last_exc = _DSPyFinalOutput({"answer": bad})
        assert "not JSON-serializable" in json.loads(encode())[0]
    state.last_exc = _DSPyFinalOutput({"answer": "ok"})
    assert json.loads(encode()) == [{"answer": "ok"}]


def test_the_safe_helper_answers_where_the_stock_one_raises():
    """Run both helpers as Python, against the exceptions that killed real sessions."""
    import json
    import math
    import types

    def helper(src: str):
        ns = {"json": json, "sys": types.SimpleNamespace(last_exc=None)}
        exec(src, ns)  # noqa: S102 - our own constant
        return ns

    stock, safe = helper(_dspy_compat._RUNNER_ERROR_ARGS), helper(_dspy_compat._RUNNER_ERROR_ARGS_SAFE)
    loop: list = []
    loop.append(loop)
    cases = [KeyError(slice(None, 500, None)), ValueError(object()), KeyError(frozenset({1})),
             KeyError(b"x"), ValueError(math.nan), ValueError(math.inf), ValueError(loop)]
    try:
        b"\xff".decode()
    except UnicodeDecodeError as e:
        cases.append(e)
    for exc in cases:
        for ns in (stock, safe):
            ns["sys"].last_exc = exc
        try:
            out = stock["last_exception_args"]()
            # nan/inf do not raise in Python; they emit a literal JSON.parse refuses.
            assert "NaN" in out or "Infinity" in out, exc
        except (TypeError, ValueError):
            pass
        out = safe["last_exception_args"]()
        decoded = json.loads(out)  # strict enough: Python accepts NaN, so check the text too
        assert "NaN" not in out and "Infinity" not in out and isinstance(decoded, list) and len(decoded) == len(exc.args), exc
    # Ordinary exceptions report byte-identically to before.
    for ns in (stock, safe):
        ns["sys"].last_exc = ZeroDivisionError("division by zero")
    assert safe["last_exception_args"]() == stock["last_exception_args"]()


def test_every_session_field_the_reset_writes_exists_on_a_fresh_interpreter():
    """A dspy rename must be a red test here, not a reset that silently misses a field."""
    from dspy.primitives.python_interpreter import PythonInterpreter

    fresh = PythonInterpreter()
    for name, value in _dspy_compat._INTERPRETER_SESSION_FIELDS:
        assert hasattr(fresh, name), name
        assert getattr(fresh, name) == value, name
    assert fresh._pending_large_vars == {}


def test_the_reset_reopens_an_ended_session():
    from dspy.primitives.python_interpreter import PythonInterpreter

    interp = PythonInterpreter()
    interp._session_ended = True
    interp._tools_registered = True
    interp._mounted_files = True
    interp._pending_large_vars = {"x": 1}
    _dspy_compat.reset_interpreter_session(interp)
    interp._check_session_active()  # raises if still ended
    assert interp._tools_registered is False and interp._mounted_files is False
    assert interp._pending_large_vars == {}


def test_a_mixed_args_error_keeps_its_readable_arguments_unquoted():
    """Only the argument JSON cannot carry becomes a repr; the message beside it stays as is."""
    import json
    import types

    ns = {"json": json, "sys": types.SimpleNamespace(last_exc=ValueError("bad key", slice(1, 2)))}
    exec(_dspy_compat._RUNNER_ERROR_ARGS_SAFE, ns)  # noqa: S102 - our own constant
    assert json.loads(ns["last_exception_args"]()) == ["bad key", "slice(1, 2, None)"]


def test_an_engine_less_LM_is_refused_and_the_kits_own_LMs_are_engines(tmp_path, monkeypatch):
    """dspy 3.5 calls an LM only through an engine (`complete(Request) -> Response`): a custom LM that
    implements `forward()`/`aforward()` instead is refused on every call. So the kit's own LMs must be
    engines, and this drives each of them in BOTH directions, because the planner takes the async
    route and the sub-LM the sync one.

    **The control is the first half, and without it this test is worthless.** If dspy stopped
    refusing an engine-less LM, the second half would prove nothing about the kit's LMs. And the
    `DeprecationWarning` filter stays, so an LM that slid back onto a deprecated interface still
    goes red here rather than only warning.
    """
    import asyncio
    import warnings

    from dspy.utils.exceptions import LMUnsupportedFeatureError

    class _Legacy(dspy.BaseLM):
        def forward(self, prompt=None, messages=None, **kwargs):  # pragma: no cover
            raise AssertionError("dspy must refuse before calling forward()")

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(LMUnsupportedFeatureError, match="engine"):
            _Legacy(model="legacy/x")("hi")
        with pytest.raises(LMUnsupportedFeatureError, match="engine"):
            asyncio.run(_Legacy(model="legacy/x").acall("hi"))

        # `intercept_sub_lm`'s wrapper overrides `__call__` and hands the call to its base.
        from dspy.utils.dummies import DummyLM

        from rlm_harness import intercept_sub_lm

        wrapped = intercept_sub_lm(DummyLM([{"answer": "hi"}], adapter=dspy.JSONAdapter()))
        wrapped("hi")

        # `ClaudeAgentLM`, through a fake SDK: an engine.
        import os
        import sys
        import types

        mod = types.ModuleType("claude_agent_sdk")

        class _Result:
            usage = {"input_tokens": 1, "output_tokens": 1}
            total_cost_usd = None
            is_error = False
            subtype = "success"
            result = "ok"
            structured_output = None

        async def _query(*, prompt, options):
            yield _Result()

        mod.ClaudeAgentOptions = lambda **kwargs: types.SimpleNamespace(kwargs=kwargs)
        mod.ResultMessage = _Result
        mod.query = _query
        sys.modules["claude_agent_sdk"] = mod
        had_key = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            import rlm_harness

            lm = rlm_harness.ClaudeAgentLM("sonnet")
            lm("hi")                              # the sub-LM seat: the sync engine
            asyncio.run(lm.acall(prompt="hi"))    # the planner seat: the async engine
        finally:
            sys.modules.pop("claude_agent_sdk", None)
            if had_key is not None:
                os.environ["ANTHROPIC_API_KEY"] = had_key

        # `AntigravityLM`, through a fake `agy` that answers one result event: also an engine.
        fake = tmp_path / "fake_agy.py"
        fake.write_text(
            "import json, sys\n"
            "sys.stdin.read()\n"
            "print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', "
            "'response': 'ok', 'usage': {'input_tokens': 1, 'output_tokens': 1}}}))\n",
            encoding="utf-8",
        )
        from rlm_harness.community import antigravity_lm

        monkeypatch.setattr(antigravity_lm, "_resolve_executable", lambda _: [sys.executable, str(fake)])
        lm = rlm_harness.community.AntigravityLM("m")
        assert lm("hi") == ["ok"]
        assert asyncio.run(lm.acall(prompt="hi")) == ["ok"]


def test_dspy_canonicalises_a_response_format_class_into_the_flat_shape_the_adapter_reads():
    """`ClaudeAgentLM._translate_response_format` reads `response_format["schema"]`, which is a
    DSPY fact, and it was pinned only by a hand-written literal in the adapter's own tests.

    That literal asserts what the author believed dspy produces. dspy builds the nested OpenAI
    form (`{"type": "json_schema", "json_schema": {...}}`) in `execution.py:_canonical` and only
    `request_from_openai_chat` flattens it into `Config.response_format`; if that flattening ever
    moves, the adapter's reader returns `None` again, `output_format` is dropped and `max_turns`
    falls back to 1. That IS the 1.17.0 regression, and the test that caught it would stay green
    through a repeat, because it asserts the belief rather than dspy.

    So this derives the shape from the installed dspy and hands it to the kit's reader. It belongs
    here for the same reason every other case in this file does: the next upstream rename goes red
    HERE, next to the fact, rather than in a downstream consumer's structured output.
    """
    import dspy
    from pydantic import BaseModel

    from rlm_harness.community.claude_agent_lm import _translate_response_format

    class _Out(BaseModel):
        headline: str

    T = dspy.lm15
    captured: dict = {}

    class _Capture:
        """The smallest thing `dspy.LM(engine=...)` accepts: this test is about what dspy puts in
        the Request, so the SDK (and `ClaudeAgentLM` itself) are not needed to see it."""

        def complete(self, request):
            captured["request"] = request
            return T.Response(
                id="canonical", model=request.model,
                message=T.Message(role="assistant", parts=[T.TextPart(text="{}")]),
                finish_reason="stop", usage=T.Usage(),
            )

    dspy.LM("capture/x", engine=_Capture(), cache=False)(prompt="hi", response_format=_Out)
    response_format = captured["request"].config.response_format

    assert isinstance(response_format, dict), (
        "dspy stopped canonicalising a pydantic class: the adapter's dict branch is now dead and "
        "its class branch is live, which is the opposite of what its docstring says"
    )
    assert response_format["type"] == "json_schema"
    assert "schema" in response_format, (
        "the schema is no longer at a FLAT `schema` key, so `_translate_response_format` is about "
        "to return None and every structured subscription call loses its output_format"
    )
    # ...and the kit's reader actually finds it there, which is the half a shape assertion alone
    # would leave unproven.
    assert _translate_response_format(response_format) == {
        "type": "json_schema", "schema": response_format["schema"],
    }
    assert response_format["schema"]["properties"]["headline"]["type"] == "string"


def test_the_interpreter_factory_the_kit_supplies_is_the_one_it_can_read_back():
    """`interpreter_kwargs` WRITES `execution_instructions` onto the factory and
    `execution_instructions_of` reads it back off the built program. Two different accesses to a
    private dspy attribute, and a dspy that kept the constructor keyword while storing the factory
    somewhere else would make the reader answer `""` on both sides, which is a fingerprint key
    silently absent rather than a loud failure. `docs/INVARIANTS.md` names this file for exactly
    that: the next rename goes red here.
    """
    import rlm_harness
    from rlm_harness import _dspy_compat
    from rlm_harness.testing import ScriptedInterpreter

    class _T(rlm_harness.RLMTask):
        signature = "q: str -> a: str"
        output_field = "a"
        instructions = "Answer."

    rlm_harness.configure(rlm_harness.RLMConfig(
        main_model="openai/x", sub_model="openai/x", api_key="k", interpreter="mock",
        max_retries=1,
    ))
    rlm = _T(interpreter=ScriptedInterpreter([]))._build_rlm()

    read_back = _dspy_compat.execution_instructions_of(rlm)
    assert read_back, (
        "the kit can no longer read back the execution instructions it wrote onto dspy's "
        "interpreter factory, so `RLMTask.compiled_fingerprint` would omit the sandbox key and "
        "every compiled artifact would load without that check. Update "
        "rlm_harness._dspy_compat._INTERPRETER_FACTORY_ALIASES."
    )
    assert read_back == ScriptedInterpreter([]).execution_instructions
    assert read_back in rlm.generate_action.signature.instructions, (
        "dspy no longer renders the factory's execution_instructions into the action prompt, so "
        "fingerprinting it guards text the model never sees"
    )


@pytest.mark.skipif(__import__("importlib.util").util.find_spec("litellm") is None,
                    reason="configure sets litellm's transport only when the litellm extra is installed")
def test_configure_reaches_litellm_after_dspy_with_numpy_loaded():
    """`configure` sets litellm's transport inside a try that swallows every failure, so only a test
    of the outcome would notice the import breaking. It has broken before: a dspy whose lazy proxy for
    openai made `import litellm` after `import dspy` fail when numpy was installed. litellm's default
    is False, so True here means `configure` set it."""
    code = (
        "import numpy, dspy\n"
        "from dspy.utils.dummies import DummyLM\n"
        "from rlm_harness import RLMConfig, configure\n"
        "lm = DummyLM([])\n"
        "configure(RLMConfig(main_model='x', sub_model='x', interpreter='mock', observe=False),"
        " main_lm=lm, sub_lm=lm)\n"
        "import litellm\n"
        "assert litellm.disable_aiohttp_transport is True, litellm.disable_aiohttp_transport\n"
        "print('ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr[-2000:]


def _built_rlm(**budget):
    def lookup(key: str) -> str:
        """Look a key up."""
        return key

    sig = dspy.Signature("document: str -> answer: str", "Answer.")
    return dspy.RLM(sig, tools=[lookup], **_dspy_compat.rlm_budget_kwargs(
        max_iterations=budget.get("max_iterations", 7), max_llm_calls=budget.get("max_llm_calls", 3),
        max_output_chars=budget.get("max_output_chars", 123)))


def test_rlm_budget_values_reads_back_what_the_program_will_enforce():
    """The trace's `rlm_setup.max_iterations` comes from here, and the model is shown it as the
    `N` in `iteration: "k/N"`, so a rename must go red here rather than record a configured number."""
    assert _dspy_compat.rlm_budget_values(_built_rlm()) == {
        "max_iterations": 7, "max_llm_calls": 3, "max_output_chars": 123}


def test_rlm_predictor_roles_finds_the_action_and_extract_predictors():
    """Step capture matches calls to these by IDENTITY; a missing role means a thinner trace, so
    the shape of each is asserted here, where a dspy rename would show."""
    roles = _dspy_compat.rlm_predictor_roles(_built_rlm())
    assert set(roles) == {"action", "extract"}
    action, extract = roles["action"].signature, roles["extract"].signature
    assert list(action.input_fields) == ["history", "variables_info", "iteration"]
    assert list(action.output_fields) == ["reasoning", "code"]
    assert list(extract.input_fields) == ["variables_info", "repl_history"]
    assert list(extract.output_fields) == ["answer"]


def test_rlm_user_tools_is_the_documented_set_without_dspys_own():
    tools = _dspy_compat.rlm_user_tools(_built_rlm())
    assert list(tools) == ["lookup"]
    assert "Look a key up." in tools["lookup"].desc


# ---- the LM boundary: dialects, routes, and what dspy's engines carry ---------------------------


#: Each dialect's native provider id on dspy 3.5, the preset whose details (such as the token-cap
#: field) the dialect exists to select.
_DIALECT_PROVIDERS = {"openai": "openai-chat", "vllm": "vllm", "ollama": "ollama",
                      "openrouter": "openrouter", "groq": "groq", "together_ai": "together"}


def test_every_endpoint_dialect_resolves_to_its_native_preset():
    import dspy

    from rlm_harness.config import KNOWN_ENDPOINT_DIALECTS

    assert set(_dspy_compat.ENDPOINT_DIALECT_PREFIXES) == KNOWN_ENDPOINT_DIALECTS == set(
        _DIALECT_PROVIDERS)
    for dialect, provider in _DIALECT_PROVIDERS.items():
        lm = dspy.LM(_dspy_compat.endpoint_model(dialect, "openai/q/x"), base_url="http://h/v1",
                     api_key="k", **_dspy_compat.endpoint_lm_kwargs())
        route = _dspy_compat.lm_route(lm)
        assert (route.engine, route.api_family, route.dialect) == ("lm15", "chat", provider), dialect


@pytest.mark.parametrize("model", ["vllm/m", "sglang/m", "lmstudio/m", "nvidia_nim/meta/m"])
def test_a_model_string_dspys_native_engine_cannot_route_goes_to_litellm(model):
    """Asked of dspy's own offline selection, so the kit holds no list of such prefixes."""
    import dspy

    assert _dspy_compat.lm_route(dspy.LM(model)).engine == "litellm"


def test_lm_route_reports_what_the_native_engine_drops_or_refuses():
    import dspy

    native = {"base_url": "http://h/v1", "api_key": "k", **_dspy_compat.endpoint_lm_kwargs()}
    assert _dspy_compat.lm_route(dspy.LM("openai/x", top_k=4, **native)).dropped == ("top_k",)
    refused = _dspy_compat.lm_route(dspy.LM("openai/x", extra_body={"a": 1}, **native))
    assert refused.engine == "lm15" and "extra_body" in refused.refused
    # dspy's own default engine moves an unmapped option to litellm instead of refusing it.
    assert _dspy_compat.lm_route(dspy.LM("openai/gpt-4o", extra_body={"a": 1})).engine == "litellm"
    clean = _dspy_compat.lm_route(dspy.LM("openai/x", temperature=0.2, **native))
    assert clean.refused is None and clean.dropped == ()


def test_a_custom_engine_is_its_own_route():
    import dspy

    class _Engine:
        def complete(self, request):  # pragma: no cover
            raise AssertionError("never called")

    assert _dspy_compat.lm_route(dspy.LM("custom/x", engine=_Engine())).engine == "custom"


def test_lm_settings_never_records_an_option_the_request_left_out():
    """An injected LM is used as given, so the kit cannot refuse its options; it can still keep the
    trace from claiming the request carried one it did not."""
    import dspy

    lm = dspy.LM("hosted_vllm/x", base_url="http://h/v1", top_k=4, temperature=0.2,
                 **_dspy_compat.endpoint_lm_kwargs())
    got = _dspy_compat.lm_settings(lm)
    assert got["kwargs"] == {"temperature": 0.2}
    assert got["dropped_keys"] == ["top_k"]
    assert (got["engine"], got["api_family"], got["dialect"]) == ("lm15", "chat", "vllm")


def test_the_kits_native_response_types_leave_out_only_reasoning():
    import dspy
    from dspy.adapters import base

    explicit = _dspy_compat.adapter_native_response_types(False)
    assert explicit and dspy.Reasoning not in explicit
    assert set(explicit) == set(base._DEFAULT_NATIVE_RESPONSE_TYPES) - {dspy.Reasoning}
    assert _dspy_compat.adapter_native_response_types(True) == list(base._DEFAULT_NATIVE_RESPONSE_TYPES)
    assert _dspy_compat.adapter_uses_native_reasoning(None) is True


def test_the_default_adapter_is_the_one_dspy_falls_back_to():
    import dspy
    from dspy.adapters.utils import _get_adapter

    with dspy.context(adapter=None):
        assert type(_get_adapter()) is type(_dspy_compat.default_adapter())



# ---- dspy's own executions in the sandbox ---------------------------------------------------------


def test_the_setup_executions_are_the_ones_dspy_runs():
    """The literals `setup_execution` matches are read off dspy's own source, so a change goes red
    here rather than as a script step eaten or a replay that misses one."""
    import inspect

    import dspy
    from dspy.primitives import facade

    inject = inspect.getsource(dspy.RLM._prepare_serializable_vars)
    assert f'f"{_dspy_compat.SETUP_INJECT_PREFIX}{{name}}"' in inject
    install = inspect.getsource(facade.SandboxSession.install)
    assert f'interpreter.execute("{_dspy_compat.SETUP_IMPORT_DSPY}")' in install
    assert "interpreter.execute(BOOTSTRAP" in install

    assert _dspy_compat.setup_execution(facade.BOOTSTRAP, {"__dspy_spec": {}}) == "bootstrap"
    assert _dspy_compat.setup_execution("import dspy", None) == "import"
    assert _dspy_compat.setup_execution("image = x", {"_raw_image": "{}"}) == "inject"
    # A model turn: the task's inputs as variables, and code of its own.
    assert _dspy_compat.setup_execution("import dspy", {"q": "hi"}) is None
    assert _dspy_compat.setup_execution("x = 1", {"_raw_y": 1}) is None


def test_the_rebind_prelude_is_dspys_and_strips_back_to_the_turn():
    from dspy.predict import rlm

    prelude = _dspy_compat.rebind_prelude()
    assert prelude and prelude == rlm._REBIND
    for code in ("print(1)", "from __future__ import annotations\nx: int = 1\nprint(x)"):
        assert _dspy_compat.strip_rebind_prelude(rlm._with_prelude(prelude, code)) == code


def test_every_runtime_option_dspy_takes_is_refused_by_the_kit():
    """`RLMTask.arun(**inputs)` hands its keywords to `dspy.RLM.aforward`, which takes these options
    beside the inputs. Each would change what runs without the trace or the kit's guards seeing it,
    so each needs a reason in `RLM_RUNTIME_OPTIONS_REFUSED`."""
    assert set(_dspy_compat.RLM_RUNTIME_OPTIONS_REFUSED) == _dspy_compat.runtime_option_names()


def test_every_call_time_argument_dspy_reads_is_refused_by_the_kit():
    """dspy also reads some arguments out of the inputs themselves (`history` on 3.5). The kit
    passed `history=` through until 2.5.0: an earlier conversation's events went into every request
    and not into the trace, so no such run's requests verified. Each needs a reason here."""
    assert set(_dspy_compat.RLM_CALL_TIME_ARGS_REFUSED) == _dspy_compat.call_time_arg_names()


def test_a_call_transform_sees_both_call_paths_and_keeps_the_predictor():
    """`install_call_transform` is what a history view rides on. dspy's `Module.__call__` and `acall`
    reach the instance's `forward` and `aforward` AFTER the callbacks fire, so the transform must see
    both paths, the predictor must stay the same object (the trace finds its role by identity), and
    the call must still reach the LM with the transformed inputs."""
    import asyncio
    import json

    import dspy
    from dspy.utils.dummies import DummyLM

    from rlm_harness import _dspy_compat

    predictor = dspy.Predict("question -> answer")
    seen = []

    def transform(kwargs):
        seen.append(kwargs["question"])
        return {**kwargs, "question": kwargs["question"].upper()}

    from dspy.utils.callback import BaseCallback

    class _Sent(BaseCallback):
        def __init__(self) -> None:
            self.requests: list[str] = []

        def on_lm_start(self, call_id, instance, inputs):
            self.requests.append(json.dumps(inputs.get("prompt"), default=str))

    sent = _Sent()
    before = id(predictor)
    _dspy_compat.install_call_transform(predictor, transform)
    lm = DummyLM([{"answer": "a"}, {"answer": "b"}])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter(), callbacks=[sent]):
        assert predictor(question="sync").answer == "a"
        assert asyncio.run(predictor.acall(question="async")).answer == "b"
    assert seen == ["sync", "async"] and id(predictor) == before
    assert len(sent.requests) == 2
    assert "SYNC" in sent.requests[0] and "ASYNC" in sent.requests[1]


def test_dspys_submit_check_is_wrappable_and_its_parser_is_found():
    """`wrap_submit_check` relies on dspy's private `RLM._process_final_output(result,
    output_field_names)`; a rename makes it return False, which records no check rather than a
    false clean one. `tests/test_submit_rejection.py` drives the control flow: dspy must call the
    instance attribute for any rejection to be recorded."""
    import dspy
    import dspy.predict.rlm as rlm_mod
    from dspy.primitives.code_interpreter import FinalOutput

    rlm = dspy.RLM("q: str -> a: int")
    seen = []
    assert _dspy_compat.wrap_submit_check(rlm, lambda *args: seen.append(args)) is True
    assert getattr(rlm_mod.parse_value, "_rlm_harness_shim", False)
    # dspy's check calls the module's `parse_value` once per output field: the shim sees it.
    rlm._process_final_output(FinalOutput({"a": "not an int"}), ["a"])
    [(_, names, parses)] = seen
    assert names == ["a"] and len(parses) == 1 and isinstance(parses[0], Exception)
    assert _dspy_compat.wrap_submit_check(object(), lambda *args: None) is False
