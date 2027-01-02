# Invariants: do not break

Read this before changing anything under `rlm_harness/`.

Every rule below was broken once, in production or in a downstream consumer, and each carries the
failure it came from. They are not style preferences: a rule with a `CHANGELOG` reference beside it
is there because that release had to fix it. When a rule seems to forbid the obvious approach, the
reason is in the rule.

- **The sandbox is the security boundary.** Default interpreter is the sandboxed
  `pyodide`/`deno`. The `local` interpreter is host RCE and must stay **refused**
  unless `allow_insecure_sandbox=True` is explicitly set. Never weaken the guard
  in `sandbox.py`. The opt-in `container` interpreter (`container_interpreter.py`) runs the REPL
  inside an isolated Docker container so model code can spawn subprocesses: a *stronger* boundary
  than pyodide for that case (`--network=none` = no egress, LM creds stay host-side, caps dropped),
  the OPPOSITE of `local`; it is handled BEFORE the `INSECURE_INTERPRETERS` check and never routed
  through it. Keep it that way, and keep the default `pyodide`. The `RLMTask(interpreter=…)` kwarg is a
  TEST/advanced INJECTION seam (mainly `rlm_harness.testing.ScriptedInterpreter`, to drive the forward path
  offline): an explicit interpreter OBJECT overrides `config.interpreter` and bypasses `build_interpreter`:
  NOT a guard hole and NOT a weakening of the `local` refusal, but the exact analogue of an injected
  `sub_lm`/`main_lm` `DummyLM` bypassing the real model (the caller supplies and owns the double). The
  default (string → `build_interpreter`) keeps the guard; don't route the string path around it.
- **The `pyodide`/`deno` interpreter has a watchdog with TWO outcomes, and they must never be conflated.** `sandbox.py`'s `_build_sandboxed_interpreter`'s guarded `execute()` kills a wedged sandbox turn from a separate thread (mirroring `container_interpreter.py`'s own timer-armed-before-blocking-read idiom for the `container` kind) on either of two independent triggers: `RLMConfig.sandbox_turn_timeout_s` (a per-turn safety-net deadline, `None`/disabled by default: NOT matching `ContainerConfig.timeout_s`'s own `120.0` default, because this budget has no hook to exclude host-side tool/sub-LM dispatch time and would misfire more often as a result) or an externally-set `RLMTask(cancel_event=...)`. **A timeout raises dspy's RECOVERABLE interpreter error: `_dspy_compat.recoverable_interpreter_error()`, never a hardcoded class: (dspy's `_execute_code` catches it, the model retries next turn); a cancel raises `SandboxCancelled` (NOT recoverable: deliberately NOT a `CodeInterpreterError` subclass, so it propagates as a genuine run-ending failure).** Never make `SandboxCancelled` a `CodeInterpreterError` subclass, and never let a caller-driven cancel degrade into a retried/recoverable outcome. **Which class is "recoverable" is a dspy fact and must stay resolved, not written down:** the recoverable class is the `CodeExecutionError` subclass and the base `CodeInterpreterError` is TERMINAL, and dspy has inverted that pair before. Hardcoding the base class silently turns the safety-net timeout into a run-ending failure with no test going red (CHANGELOG 1.0.1). The same rule governs `container_interpreter.py`: its execute-path raises that are *meant* to hand the model another turn (execution timeout, an exception raised by the model's own code, a sandbox death mid tool-reply) use the resolved class; its setup/health/protocol failures keep the base class and are terminal by intent. `SandboxCancelled` needs no shim precisely because it stands outside dspy's hierarchy entirely: that is what makes it non-recoverable whatever dspy catches, so keep it there. This distinction is only real end-to-end because `_retry.py`'s `run_with_retry` has a `non_retryable` allowlist and `RLMTask.arun()` passes `non_retryable=(SandboxCancelled,)`, without that wiring, `run_with_retry`'s own blanket `except Exception` would retry a cancel (transparently respawning the sandbox and restarting the whole trajectory from scratch) or wrap it in `RLMTaskError`, defeating the entire mechanism. Both knobs are `None`/unset by default and must stay a true no-op then: `execute()`'s FIRST check (`if self._turn_timeout_s is None and self._cancel_event is None:`) must keep reaching `super().execute(...)` with no watcher thread ever created (since 1.6.0 both branches pass through a `perf_counter()` timing shell that stages the turn's duration for the trace: it creates no thread, and timing wraps the BRANCHES rather than the method precisely so this check stays first). This guard was accidentally dropped once during this feature's own design revision and only caught by a second adversarial review pass; keep it isolated and commented so it cannot be dropped silently again.
- **Every dspy API difference is resolved in `_dspy_compat.py`: one place, by introspection.** The kit supports ONE dspy minor at a time (`>=3.5.0,<3.6.0`; see `pyproject.toml`). The cap exists because "no cap, the newest-deps job is the defence" was tested twice and broke a consumer both times (CHANGELOG 1.0.1, and the release that capped dspy): a detector cannot protect an install that happens before anyone reads it. A cap does not make `dspy-latest.yml` decorative: `uv run --with "dspy==<newer>"` overrides the bound, measured, so that job still tests the newest dspy and still reddens the day the next minor ships, which is when the next move is due. Moving to a new minor deletes the old minor's branches and keeps this module: its value was never "supports two versions", it is that every dspy fact lives at ONE introspected call site. Do NOT collapse a shim into its call site just because it resolves a single answer: that is how the next rename gets to be silent again. A dspy minor has renamed three things at once with only one failing loudly (CHANGELOG 1.0.1). So: NEVER hardcode a dspy kwarg name, attribute, or error class at a call site, and never assert on a dspy internal (`rlm._interpreter`, `rlm.max_iterations`) in a test: add a shim here and a case to `tests/test_dspy_compat.py`, which asserts the shim's contract against the installed dspy so the next rename goes red HERE. When a fact is a literal in dspy's source rather than an attribute (the `_raw_` injection prefix, the `import dspy` setup statement), the test reads that source. The module is `_`-private and dspy-free at module top (every lookup imports dspy lazily, `lru_cache`d because the installed dspy cannot change mid-process).

  **Interpreter CREATION stays the kit's, which keeps `sandbox.build_interpreter`'s guard on every pass; SHUTDOWN is dspy's for an interpreter it was handed, EXCEPT a caller-supplied double.** dspy takes an interpreter only through `RLM(interpreter_factory=…)`, calls it once per forward pass and shuts down its return value. `_build_rlm` hands dspy a real factory (`_dspy_compat.interpreter_kwargs`), and a CALLER-supplied interpreter goes out through `sandbox.caller_owned`, a view whose `shutdown()` is a no-op, so `RLMTask._teardown_interpreter` stays its single shutdown and `RLMTask(interpreter=…)` keeps meaning what it says. A retry gets a FRESH sandbox on the string path. **The handle for re-checking this on the next dspy is `dspy.predict.rlm.resolve_interpreter_factory`**: it prefers the module's own factory over `dspy.settings.interpreter_factory`, which is what makes a settings-level factory unable to substitute the runtime that executes model code while the kit always supplies one. Read that function, not this sentence, when the version moves. `caller_owned` must declare the `CodeInterpreter` protocol members STATICALLY, because from CPython 3.12 `isinstance` against a `@runtime_checkable` Protocol resolves through `inspect.getattr_static` and never consults `__getattr__`: a purely dynamic proxy passes on the 3.11 floor and fails on 3.12/3.13, so the test for it sweeps `getattr_static` rather than asserting `isinstance`.

  The same factory carries `execution_instructions` (without it EVERY run, including a `container` run that can genuinely spawn subprocesses, is described to the model as Pyodide). It is a real factory, never a metadata carrier: an earlier carrier that raised if invoked rested on the premise that dspy never invokes it, nothing asserted that premise, and dspy started invoking it unconditionally, so the guard fired in production rather than in CI. A premise about upstream's CONTROL FLOW needs a test that exercises the control flow: `tests/test_dspy_compat.py::test_dspy_ACTUALLY_INVOKES_the_factory_it_is_given` is that test. And a lossy fallback must be LOUD: `_build_rlm`'s `except TypeError` drops all three budget caps to dspy's defaults, so it `logger.warning`s and the trace says so in `budgets.dropped`.
- **The LMs `configure()` builds go to dspy's native engine, and an option it would not send is refused, never dropped.** A role with a `base_url` is built as the dialect's prefix plus the served id (`_dspy_compat.endpoint_model`), with `model_type="chat"` and `engine="lm15"` (`endpoint_lm_kwargs`), so a recording proxy that handles only `POST …/chat/completions` keeps working and an option the native engine cannot represent raises instead of moving the call to another engine. dspy's native engine also LEAVES OUT some options with only a note (an lm15 `Adaptation`): measured, `top_k` on the Chat wire. So `configure()` works out each built role's route offline with dspy's own pieces (`build_request`, `select_backend`, the engine's `plan`; `_dspy_compat.lm_route`) and refuses a refused or dropped option, naming `rlm-harness[litellm]` with `"engine": "litellm"` as the route that sends it. It holds no list of options or prefixes: a model string that needs litellm is whatever dspy's selection says needs it, and a missing litellm raises the install hint. `rlm_setup.lm` records the engine, API family and dialect actually chosen, and moves an option the request left out to `dropped_keys`, so the trace never claims a setting the call did not carry.
- **The planner keeps an explicit `plan` on every model.** Every adapter the kit builds gets `native_response_types` without `dspy.Reasoning` (`_dspy_compat.adapter_native_response_types`; a non-empty list, because dspy reads `[]` as its defaults), so dspy neither drops the planner's reasoning field nor sends a reasoning effort for a catalog reasoning model. `RLMConfig.native_reasoning` opts into dspy's native mode, and `rlm_setup.native_reasoning` records which, because the two modes send different requests and one dataset should hold one. The JSON adapter always sends a `json_schema` built from the signature the prompt is rendered from, never `json_object`, and the chat and XML adapters keep dspy's JSON fallback off, because a schema-guided server rejects `json_object`.
- **dspy's own executions in the sandbox are not model turns.** Before the first turn dspy bootstraps its sandbox session, may run `import dspy`, and injects each input the interpreter's JSON cannot carry (`_dspy_compat.setup_execution` recognises all three), and it runs every later turn with its rebind prelude in front (`_dspy_compat.rebind_prelude`). Anything that counts or matches executions must account for both: `ScriptedInterpreter` takes no step for a setup execution, `.calls` and `exec_duration_s` matching strip the prelude (the trajectory records the code without it), and a turn-timeout restart replays the whole setup sequence, because the prompt still offers sub-agents and the turns still read the injected inputs. The probe that a restart kept the session is `__dspy_guest_spec` in the sandbox's globals: `import dspy` succeeds after a restart that lost the session, because the sandbox snapshot already imported it. `sandbox_sub_agents=False` refuses the bootstrap and hides `provide_dspy`, so no bundle is built and nothing is granted; the `container` interpreter refuses the bootstrap because its Python cannot import dspy.
- **An LM error dspy itself calls non-retryable fails the task fast, with one carve-out.**
  `_dspy_compat.is_fast_fail_lm_error(exc)` mirrors dspy's own `is_retryable_lm_error`: an
  auth/billing/configuration failure, an invalid request, or an unsupported model/feature is not
  worth burning `run_with_retry`'s budget on, since every attempt re-sends the same doomed call.
  `_retry.py:run_with_retry` gained an `is_fast_fail` predicate hook alongside the existing
  `non_retryable` type allowlist: a predicate because "isinstance(exc, LMError) and NOT
  ContextWindowExceededError and NOT is_retryable_lm_error(exc)" cannot be expressed as a static
  `except (A, B, C):` tuple. A match propagates the ORIGINAL exception verbatim, consumes NO
  attempt, and is never wrapped in `RLMTaskError`: the same contract as `non_retryable`, checked
  second because a type match there is cheaper. `RLMTask.arun()` wires
  `is_fast_fail=_dspy_compat.is_fast_fail_lm_error` in; `_retry.py` itself stays dspy-free, the
  predicate is supplied by the dspy-aware caller. **The one carve-out:**
  `ContextWindowExceededError` is a non-retryable `LMInvalidRequestError` by dspy's classification,
  but that classification assumes a retry re-sends the identical request: `run_with_retry`
  instead re-runs the WHOLE trajectory, which can genuinely produce a shorter prompt that fits on
  a later attempt, so it is excluded and keeps retrying like any other exception. This was the
  contested, previously-unresolved half of the design noted in CHANGELOG 1.2.0; it is resolved
  now and must not be re-litigated by hardcoding `ContextWindowExceededError` back into the
  fast-fail set. Reached through the PUBLIC `dspy.is_retryable_lm_error`, never the private
  `dspy.utils.exceptions._RETRYABLE_LM_ERRORS` tuple it is built from: the same rule as every
  other shim in `_dspy_compat.py`. Degrades to `False` (never fast-fail, i.e. today's pre-1.2.1
  behavior) whenever `dspy.LMError` or `dspy.is_retryable_lm_error` is missing on the installed
  dspy, so a future rename fails safe rather than over-eagerly killing a retryable run.
- **An interpreter's runner path can point into the installed dependency.** Only a copy
  created by the harness belongs to it. Never delete the path the interpreter returns to
  simulate a missing copy. DSPy 3.5.1 changed its exception helper, so a test that assumed
  it always got a temporary copy removed the installed runner. Check the two uses of this
  helper separately. Exception arguments must survive nonfinite values, while a `SUBMIT`
  payload that cannot be encoded as JSON must be refused before a repr can turn it into data.
- **Keep the dspy-free modules dspy-free.** `config.py`, `_retry.py`, `sandbox.py`, `tools/`,
  `trace.py`, `skills.py`, `replay.py`, `dataset.py`, `serving.py`, `harness_serve.py`,
  `_dspy_compat.py`, `metrics.py`, `rubric.py`, `_toolname.py`, `atomic.py`, `isolation.py`,
  `memory.py`, `memory_organise.py`, `memory_vectors.py`, `large_text.py`, `prompt_record.py`, `history_view.py`, `provenance.py`, `community/__init__.py` must NOT import `dspy` at module top:
  that keeps their logic testable without dspy. Only `task.py`, `runtime.py`, `sub_lm.py` (lazily), `mcp.py`,
  `container_interpreter.py`, `testing.py`, `community/claude_agent_lm.py`,
  `community/antigravity_lm.py`, `community/codex_lm.py` and `memory_tasks.py` touch dspy. These live outside the
  dspy-free set and are lazily imported (by `__getattr__` / by `sandbox.build_interpreter`'s
  `"container"` branch / inside `testing.py`'s functions), so `sandbox.py`'s module top and
  `import rlm_harness` stay dspy-free. `community/claude_agent_lm.py` (optional
  `rlm-harness[subscription]`) additionally keeps its `claude-agent-sdk` import out of module top:
  deferred to instance construction, so `rlm_harness.ClaudeAgentLM` is gettable without the extra,
  like `mcp_tools`. `AntigravityLM` and `CodexLM` look for their CLI binaries only at construction.

  **The kit's own LMs are ENGINES.** dspy calls a custom LM only through an engine (`complete(Request) -> Response`, passed as `dspy.LM(engine=...)`) and refuses one that implements `forward()`/`aforward()` instead, on every call. Each community adapter is a `dspy.LM` holding a sync and an async engine. Two things go with that, each with its own pin. The LM is **managed**, so dspy WOULD consult a cache for it: each `__init__` defaults `cache=False` so a subscription call touches none, because an injected LM keeps its own flag and the kit's own default could not reach it. And a **copy must keep its engine**, or `copy_lm`'s `rollout_id` variant silently loses it; `tests/test_dspy_compat.py` pins that.

  The instrument is a TEST, not a habit: `tests/test_dspy_compat.py::test_an_engine_less_LM_is_refused_and_the_kits_own_LMs_are_engines` drives a `forward()`-style subclass first and demands dspy refuse it, THEN drives `ClaudeAgentLM` and `AntigravityLM`. `tests/test_codex_lm.py` drives the same two paths on a copy and through `RLMTask`. **Both DIRECTIONS, because the planner takes the async route and the sub-LM the sync one**: a version of that test that drove only `__call__` once left `aforward` free to come back on `ClaudeAgentLM` with the suite green. Without the control the second half would pass for an LM dspy could not call. `intercept_sub_lm`'s wrapper overrides `__call__` and `acall` and hands each call to its base, and the same test covers it.
- **A community route's `vendor_permission` comes from a quoted vendor statement, never from a reading of one.** `rlm_harness/community/README.md` has one row per route with the vendor's own words, a link and the date they were read, and `explicit` is set only when the vendor allows this use in writing. A route whose vendor has said nothing, or whose terms read against the use, is `not-explicit` and warns once per process when built. A permission inferred from silence, or from a forum reply nobody can attribute, is how a user loses an account on the kit's word. `tests/test_community.py` checks that each row exists, links and is dated; whether the quote still holds is re-checked by hand, and the date moves with it.
- **`ClaudeAgentLM`'s politeness ladder rests on dspy's error CLASSIFICATION, and that dependency
  is a borrowed table.** `dspy/clients/execution.py` computes
  `retries = lm.num_retries if call.managed else 0`. While the class was unmanaged that budget was
  structurally zero and the adapter's own single rate-limit retry was the whole ladder. Since
  1.17.0 it is managed and `num_retries` defaults to 3, so the budget is LIVE; what still keeps a
  personal subscription from paying four CLI spawns per failed call is only that the adapter's
  `RuntimeError`/`TimeoutError` surface as `LMUnexpectedError`, which is absent from dspy's
  `_RETRYABLE_LM_ERRORS` (measured: `is_retryable_lm_error` → `False`, one SDK call for one failed
  call). Nobody chose that; it is upstream's table.
  `tests/test_claude_agent_lm.py::test_dspys_retry_budget_is_live_but_never_multiplies_an_sdk_call`
  makes it visible, with its control inside it (a zero `num_retries` or an unmanaged LM would make
  the test pass for a build where the hazard does not exist). If it goes red, cap `num_retries` on
  the LM; do not relax the assertion. The module docstring's "One retry ladder, smallest at each
  rung" is the promise this holds up, and it is about someone's personal usage window, not a
  performance knob.

  **`n` is the second thing that became dspy's to multiply, and the first sweep missed it.** `execute` runs `count = call.n` engine calls once the request is canonical, so `n=3` is three CLI spawns. The constructor warns above 1 rather than refusing, because a caller asking for k candidates correctly gets k; the warning is for an `n` carried over from a litellm config on the belief this adapter ignores it, which is what the docstrings said. When reading this invariant for a NEW dspy behaviour, enumerate what `managed` turns on rather than checking the one knob that prompted the question: retries and `n` arrived together and only one was noticed. The `AntigravityLM` and `CodexLM` suites pin both behaviours for their own engines.
- **Check the request after the CLI has assembled it.** Empty tool lists alone missed Claude
  account connectors and a slash-prefixed subquery expanding into a skill. Keep strict MCP
  configuration, disabled slash commands, and the init guard for unexpected tools and servers.
  Only the structured response helper belongs on a schema call. An SDK error after startup
  cannot recover usage already spent. Codex CLI 0.179.0 also duplicated a nonempty base prompt
  for one model. Keep the base empty and send the task once in developer instructions.
  [The local CLI probes](VERIFY.md) check what leaves the CLI with no live model.
- **`CodexLM` requires positive acknowledgement before a turn.** An older Codex app-server may
  ignore `isolatedDynamicTools`. Only the acknowledgement on a fresh ephemeral thread with
  `dynamicTools: []` keeps built-in tools and inherited context out. Read-only sandboxing alone
  still offers tools. Check the local CLI's provider, ChatGPT login and `ordinaryUsageAllowed`
  before each thread. A credit balance cannot substitute for the latter. Even explicit acceptance
  of balance risk must leave the included-usage guard in place. The one slot spans the check and
  the turn across both roles. It cannot reserve quota against other clients. See
  [verification](VERIFY.md) and [the billing limits](../rlm_harness/community/README.md#codex-scope-and-costs).
- **`AntigravityLM` gets a pure completion out of an AGENT (rules 1-4), and decides what a bad
  answer, the bill and an abandoned call do (rules 5-7). Each rule is load-bearing.** `agy` has no
  flag that removes its tools, its default prompt or the user's rules, so each call runs a custom
  agent the adapter generates, in a private directory that is the call's working directory. The
  measurements and their controls are in the module docstring of
  `rlm_harness/community/antigravity_lm.py`, not repeated here; `tests/test_antigravity_lm.py`
  pins each rule below. What Google has said about this use is in the `agy/` row of
  `rlm_harness/community/README.md`, not here either.
  1. **`excludeDefaultComponents: true` and `tools: []` stay in the frontmatter**, and
     `--dangerously-skip-permissions` is never passed: together they are what keeps out every
     tool, `agy`'s own prompt and the user's rules.
  2. **A schema call gets `tools: [finish]`, and its answer is `structured_output`, never the
     joined `response`.** Without `finish`, `agy` ignores the schema with a `SUCCESS` status: the
     silent-degradation shape 1.17.0's structured-output regression had.
  3. **The prompt goes on stdin as one stream-json event, never in argv, and from a file, never
     a pipe the adapter feeds.** An awaited call waits for `agy` in slices, and before Python
     3.13 a retried `communicate()` does not go on writing its input: a piped prompt larger than
     the pipe was cut off, and `agy` waited for the rest until the deadline.
  4. **The body of the agent file is the caller's system prompt, verbatim, and nothing else**
     (`docs/PROMPT.md`); the sub-LM seat gets an empty body.
  5. **Bad model output is RETURNED, failures are RAISED.** An empty answer, or a schema call with
     no `structured_output`, comes back as an empty completion, so the adapter's parse fails and
     the task retries it. Raising it instead (the shape it first shipped in) makes dspy wrap it
     as a non-retryable `LMUnexpectedError` and ends the task on one bad answer. A deadline or a
     failed `agy` call stays raised: fatal on the planner seat, like `ClaudeAgentLM`'s, and shown
     to the model on the sub-LM seat, where dspy.RLM catches it.
  6. **`GEMINI_API_KEY` and `AGY_ADC_AUTH` are removed from the environment of every call**, read
     when the call starts. A check in the constructor (also the shape it first shipped in) misses
     a key set after it, and `Popen` inherits whatever is set at the time.
  7. **Every way a call ends kills its `agy`**: the deadline, any exception on the thread waiting
     for it, and an `acall` left any way but its result (cancelled, or its coroutine closed),
     whose worker thread `asyncio.to_thread` cannot stop. **Only the thread running the call
     kills or collects its `agy`**; the awaiting side sets a flag that thread reads every 0.05 s.
     A kill from the awaiting side ran on the event loop's thread, which on Windows waits for
     `taskkill`, and could signal a pid the call's thread had just collected. On POSIX `agy`
     runs in its own session for the group kill, so the terminal's Ctrl-C never reaches it and
     only the adapter can end it, which leaves a sub-LM call deaf to the first Ctrl-C (the class
     docstring says where).

  What it does not control is said in its docstring and the guide rather than worked around:
  every call is saved as an Antigravity conversation (about 400 KB each, prompt included), and
  the adapter does not delete another program's private state.
- **A timed-out `run_in_subprocess` ends what the child started, and the child's own session,
  which is what makes that possible, has to be paid for three times.** A consumer ran every
  request through it with a timeout, and each timeout inside a sandbox cell that did not end
  left a Deno on a whole CPU with nothing to stop it: only the child was signalled, and the
  grace period did nothing for anyone, because Python's default for SIGTERM ends a process where
  it stands. On POSIX:
  1. **The child calls `os.setsid()` before `factory()` runs, and both signals go to its process
     GROUP**, the SIGKILL even when the child has already left on the SIGTERM, because a process
     it started may not have.
  2. **SIGTERM is raised in `factory()` as `SystemExit`.** A process in a session of its own
     (`agy`, by rule 7 above) is outside that group, and only its owner's `except` ends it. Once
     the signal has arrived the child relays nothing: relayed, a `kill` of the child from
     anywhere would raise `SystemExit` in the caller's process.
  3. **The grace period waits on the child's sentinel, never `join()`.** `join()` collects the
     child, a collected pid can be given to another process, and the SIGKILL goes to the group
     of that number.

  The session takes the child out of the caller's process group, and each thing that group gave
  it for free is now a line of code. That was found by review, after the three rules above
  passed every test written for them:
  4. **An exception in the waiting thread stops the child.** The terminal's Ctrl-C no longer
     reaches the child, and without this the interrupt left it running while the interpreter
     waited for it on exit.
  5. **The child watches for its caller's death and then ends its own group**, SIGTERM first.
     A hangup, `timeout(1)`, a supervisor and a few Ctrl-C at a call made off the main thread
     all signal the caller's GROUP. Each used to end the child with its caller and would now end
     the caller alone, and the caller is what enforces `timeout_s`: the same leak, by another
     door. The child sends itself the SIGKILL on its way out, because the watching thread ends
     with it.
  6. **Only the first SIGTERM is raised; a second ends the child where it stands, unless the
     caller is gone.** Dropped, it left a `factory()` that swallows the exception with nothing
     but SIGKILL to end it, where one SIGTERM used to. And rules 5 and 6 were each right alone
     and wrong together: a caller that timed out, sent the first and died in the grace period
     had the child's own watch send the second, which stopped the cleanup half way and took the
     watching thread, and its SIGKILL, with the child.

  The handler of rule 2 has two edges of its own. A second review found them, after rule 6
  passed its test:
  7. **After a SIGTERM the handler stays for the rest of the child's life, and a process forked
     from the child never has it.** Taken down when `factory()` ended, it left the caller of
     rule 6, dying a moment later, to the same end: the child was on its way out, waiting for a
     thread, and the watch's SIGTERM ended it before the SIGKILL had gone. Inherited across a
     fork, it raised in a `multiprocessing` worker that `terminate()` had always ended, and
     once the child was gone the worker took its dead parent for the dead caller and ignored
     SIGTERM for good. A forked process is given back what SIGTERM did by a hook, and SIGTERM
     is blocked across the fork until that hook has run: Python drops a signal a forked process
     was sent before its hooks, when the signal has a Python handler, so a worker terminated
     before it had run was never ended at all. The test written for the hook found that, in
     copies of the code that had nothing wrong with them, and only while the machine was busy.
     It now puts the worker on its parent's core, where it fails every time without the block.

  And the block of rule 7 gave the handler a place it must not raise from. A third review found
  it, with every test of rule 7 passing:
  8. **While the main thread is in a fork, a SIGTERM stops the child without being raised.** A
     fork runs hooks, and Python prints and drops what a hook raises, after skipping the rest of
     that hook. Taken by the watch thread while the main thread had it blocked, the first
     SIGTERM was raised at the top of the hook that takes the block off: the main thread kept
     SIGTERM blocked for good, and so did every process it forked afterwards, which is the
     worker no SIGTERM ends that the block was there to prevent. Raised in the hook of
     `logging` it left the module's lock held instead. Neither needs a fault, only another hook
     that keeps the main thread in the fork long enough for the watch thread to get to the
     signal first; arranged so, both happened every time on Python 3.11 to 3.13. So a fork is
     noted before the block goes on and until it has come off, and a handler that finds its
     thread in one returns. `factory()` is then not unwound, which the docstring names as the
     price of the block, with what is left: a hook registered after `factory()` began, and a
     handler of `factory()`'s own that raises.

  Rule 7 kept the handler after a SIGTERM, and still took it down after a `factory()` that
  returned without one. A fourth review found what that left, on macOS, and it was the same on
  Linux:
  9. **Once `factory()` has returned the handler stays as well, and a child that exits with its
     caller gone sends the SIGKILL itself.** A child that is past `factory()` can still be
     waiting for a thread when its caller dies. With SIGTERM back at its default, the watch's
     SIGTERM ended the child, and the watch, before the SIGKILL had gone, and a process that
     ignores SIGTERM ran on: the failure of rule 7 with no SIGTERM before it. The handler raises
     nothing there. It ends the child where it stands, as the default did, unless the caller is
     gone, and where SIGTERM was ignored or a module's that is put back instead. And the watch
     ends with the child, so a thread that finished inside the grace period took the SIGKILL
     with it: the child now sends it as it exits, from `atexit`, after the handlers `factory()`
     registered and in place of the ones registered before it. Neither is for a process forked
     from the child, which has a copy of both and no watch: for it the caller is never gone.
     Read against the way a child exits, that had two holes of its own. The handlers registered
     before the child's run after it, with the caller still there, and a caller that died
     during those found nothing left to send the SIGKILL: on Python 3.13 one of them is
     `multiprocessing`'s own, which waits there for the processes `factory()` started through
     it. So the child's handler notes that it has run, and the watch, finding the caller gone
     after that, sends the SIGKILL at once. And a child whose watch could not start ignored
     SIGTERM for a caller that was gone with no SIGKILL to follow, as it had since rule 7 after
     a first SIGTERM, and now after every `factory()` that returned: a SIGTERM is ignored only
     where the watch is running.

  `tests/test_isolation.py` pins each, and each test was run against the code with its line
  removed and failed. What this does not do is in the docstring rather than worked around: a call
  waiting on a worker thread in the child (the CLI of a `CodexLM` under `llm_query_batched`,
  which `tests/test_codex_lm.py` pins beside `llm_query`, where it is ended), a child that
  ignores SIGTERM, a child that waits for its threads after a SIGTERM, a SIGTERM that reaches
  the child while it forks, a child that something else killed, a caller that dies in the moment
  after the child's last exit handler, the first Ctrl-C at a call made off the main thread, a
  process the caller forked, the address space the watching thread takes out of `max_memory_mb`,
  and Windows, where a timeout still ends the child alone.
- **`run_in_subprocess` reads the result before it waits for the child, and keeps no sending end
  of the pipe it reads.** A consumer's child returned a report, and the call ran until
  `timeout_s` and raised `TimeoutError` for a `factory()` that had finished in a fraction of a
  second. The result went through a `multiprocessing.Queue`: the child could not exit until all
  of it was written, the caller did not read until the child had exited, and past the 65,536
  bytes a Linux pipe holds each waited for the other. With no `timeout_s` the call never came
  back. It is the case `multiprocessing`'s Programming guidelines describe under "Joining
  processes that use queues". The `Queue` is gone: the child pickles its result and writes it
  to a `Pipe` from its main thread.
  1. **The caller reads, then waits for the exit.**
  2. **The caller closes its copy of the sending end as soon as the child has its own.** Found
     while confirming the first: the child that was stuck on its write was killed, and the call
     did not come back, `timeout_s` or not. The `Queue` in the caller held the sending end as
     well, so the pipe never ended and the read waited for the rest of a message nobody would
     write. The short message a killed child leaves means no result, as an empty pipe does.
  3. **Both waits ask the child itself every half second, not its sentinel alone.** The
     sentinel is one end of a pipe, and a process that inherited the child's descriptors holds
     the other: one it forked, or started with `os.system`. The first version of the fix waited
     on the sentinel and on the result's pipe: a child that had forked a process and died
     without a result kept a call with no `timeout_s` waiting until that process ended, where
     the call used to come back whatever the process did. The wait for the exit had the same
     hole from the start, on the other side: `join(timeout)` waits on the sentinel, so a child
     that had answered kept a call WITH a `timeout_s` waiting until the limit (5 s of 5,
     against 0.6 s now).
  4. **The exit is `join()`'s to report, not the sentinel's.** The same first version asked
     `is_alive()` as soon as the sentinel was readable. A child's descriptors are closed a
     moment before it can be collected, and under a `max_memory_mb` 9 to 11 calls of 48 raised
     `TimeoutError` 0.07 s in, for a child that had answered. `join()` is what the code used
     before, and it waits that moment out. The wait is `join(timeout)` taken apart, the
     sentinel and then a `join()` with no limit, for rule 6.
  5. **The caller asks once whether the child is gone, and acts on that one answer.** Reading
     first means reading before the last moment the child can be found gone. A wait that ended
     at the deadline read nothing, the child then sent its result and exited, and the caller
     called that a child that "exited without delivering a result". So a child found gone with
     nothing read gets a second look at the pipe. A review found that, by holding the caller
     between the two, and a second review found the same hole one line on: the second look and
     the timeout each asked `is_alive()` for themselves, and a child that exited between the
     two askings got neither. Waiting for the exit first, the old code had no such moment.
  6. **A child that something else collected is gone, and is not signalled.** A caller that
     ignores `SIGCHLD`, or an `os.waitpid(-1, ...)` anywhere in its process, collects the child
     first, and `is_alive()` is true of that child for ever. The loop that rule 3 put around
     the wait for the exit asked `is_alive()` and nothing else. It spun a core until
     `timeout_s` (4 s of 4, where the old code came back at once), discarded the result it had
     read, and signalled a pid that had been free for all that time: the reuse that signalling
     before collecting exists to prevent. A `join()` that comes back once the descriptors are
     closed and leaves no exit code is that child, when the kernel says so: rule 9. (The old
     code raised `TimeoutError` for it too, with or without a `timeout_s`. The call now returns
     what the child sent, unless it can see beforehand that `SIGCHLD` is ignored, which it
     refuses: rule 10.) That has a cost, which is `multiprocessing`'s in such a process and
     which nothing public undoes: it never learns that the child exited, and keeps the
     `Process` and two descriptors of every call. Under a limit of 1024 descriptors the 508th
     call of a caller that ignored `SIGCHLD` failed with `Too many open files` (Linux, Python
     3.13), which is what rule 10 came from. Before, no such caller got as far as a second
     call. And the rule stops short of a child that left a process holding
     its descriptors. The sentinel stays quiet, so the call waits for that process (7 s for
     one that slept 7), and with a `timeout_s` it runs to the limit, discards the result and
     signals the pid, as the old code did (4 s of 4, for both). An exception raised in the
     waiting thread during that wait signals it too.
  7. **What crosses is what the `Queue` sent: checked with plain `pickle`, written with
     `ForkingPickler`.** The first version sent plain `pickle`'s bytes, on the reasoning that
     the child had always test-pickled with it. The test-pickle was the check, and never what
     was sent. `ForkingPickler` has reducers of its own for what `multiprocessing` hands
     between processes, and plain `pickle` copies a `Connection` as the number of its
     descriptor: the caller was handed a result that held a descriptor of the caller's own,
     and closed it when the result was dropped, where the call used to raise. `ForkingPickler`
     alone is not the answer either. It accepts a `socket`, which plain `pickle` refuses, and
     an exception that held one came back as the `OSError` of the caller's unpickling in place
     of its own type and text.
  8. **"No result" is what the pipe itself raises, and no other `OSError`.** The read runs on
     the caller's thread, and `except OSError` around it caught what a signal handler of the
     caller's raised there: a watchdog's `TimeoutError` is an `OSError`. The exception was
     lost. The call returned the result as if nothing had been raised, or waited out
     `timeout_s` for a child whose message nobody was reading, and with no `timeout_s` it did
     not come back. That broke rule 4 of the entry above this one: an exception in the waiting
     thread stops the child, and then goes on to the caller.
  9. **Gone is found out, and never read off a wait that came back.** Rule 8 again, one step
     on, and inside the standard library this time: `multiprocessing` collects a child within
     an `except OSError` that answers "no exit code yet". The fix for rule 6 took a `join()`
     that had come back for a child that was gone, and with no `timeout_s` the whole wait was
     one `join()`. A watchdog's `TimeoutError` 2 s into it ended the call with the child's
     result, as if nothing had been raised, and left the child running, where the old code
     had at least stopped it. A `factory()` that closes the descriptors it inherited put a
     call with a `timeout_s` in the same `join()`, and that one was told the child had "exited
     without delivering a result" while it ran on. So the wait for a child that still holds
     its descriptors is on the sentinel, however long, where an exception raised in the waiting
     thread goes on to the caller. The `join()` that follows the sentinel has no limit, and
     `timeout_s` does not reach it: a moment for a child that is exiting, the rest of its life
     for one whose `factory()` closed its descriptors (6 s for one that slept 6, with a
     `timeout_s` of 1). When that `join()` comes back with nothing, the kernel is asked
     (`os.waitpid(pid, os.WNOHANG)`): no longer a child of this process is rule 6, and still
     there is a `join()` that was cut short, which is a `RuntimeError` that says so, with the
     child stopped. The exception that cut it short cannot be had back. Two places are left
     where an exception is lost, both inside that `except OSError`. That `join()`, when the
     child has exited by the time the kernel is asked: the call returns as if nothing had been
     raised. And the instant of each `is_alive()`: of 20000 exceptions raised into a loop of
     nothing else, about 9000 were discarded (Linux, Python 3.11 to 3.13). The call asks once
     every half second, and what lands there is lost.
  10. **A process that ignores `SIGCHLD` is refused before any child is started.** Rule 6 let
     that caller through to its result, at the cost named there, and the cost came due far from
     its cause: the 508th call, `Too many open files`, and nothing in it about `SIGCHLD`.
     Before rule 6 the same caller got a `TimeoutError` from every call, for a `factory()` that
     had finished. Neither says what is wrong, so the call says it, as a `RuntimeError`, on
     `signal.getsignal(signal.SIGCHLD)` read when the call is made. That is Python's record of
     the signal. Measured on Linux with Python 3.11 to 3.13: it knows a `SIGCHLD` that was
     ignored before Python started, and it answered `SIG_DFL` for one that C code had set. The
     other way round too: for an inherited one that C code had set back to the default it went
     on answering `SIG_IGN`, and the call was refused in a process that no longer ignored the
     signal, until `signal.signal` set it. So rule 6 stays, for the one it cannot see and for
     an `os.waitpid(-1, ...)` elsewhere in the caller's process, which nothing shows
     beforehand. With a thread of the caller in one, all six calls of a run returned, and those
     of them that the thread collected before the call did (three to six, in nine runs) left
     two descriptors each. A child that left a process holding its descriptors took the 7 s
     that process slept, or the 4 s of its `timeout_s`.
  11. **The deadline holds through the read: nothing is waited for inside one.** The result was
     read with `recv_bytes()`, which comes back when the whole message has. A sender that had
     begun and then stalled kept the caller in that read past `timeout_s`: 2.69 s for a stall
     of 2.4 s after the length of its message, with `timeout_s=1` (a review, on macOS). So the
     caller reads the pipe as it fills, without waiting, and every wait is the one that has
     the deadline. A `Connection`'s framing is not ours to read part of, so the child writes a
     length and then the pickle itself. With that sender the call now ends after 1.16 s
     (`grace_period_s=0.15`), whether the sender goes on later or never, and the `TimeoutError`
     says that the result had not arrived in full. Two more waits went with the read: a child
     killed part way through its result is "no result" after 0.65 s with a process it had
     forked holding the pipe open, and after 0.12 s with one forked in the caller, where the
     read had lasted the 6 s that process slept. Windows is left as it was: a pipe's handle
     cannot be read that way, the result is one message of the `Connection`, and a sender that
     stalls part way through it holds the call (from the source, not from a run).
  12. **A child with nobody left to read its result exits without a word.** The caller can be
     gone by the time the child sends: killed as `factory()` returned, or part way through
     reading a large result. The write then fails with `BrokenPipeError`. Left to rise, it was
     a traceback of twenty lines on the stderr of a child whose caller had just been killed,
     where the `Queue` had dropped the same error in its feeder thread. The child and what it
     had started ended either way, a process that ignores SIGTERM among them.

  `tests/test_isolation.py` pins all but the fourth, and each test was run against the code with
  its line removed and failed. Nothing pins the fourth as itself: a wait on the sentinel in its
  place fails one test, and fails it for the forked process of rule 3. The Windows half of rule
  8, the `BrokenPipeError` of a pipe whose other end is closed, is from the source of
  `multiprocessing.connection` and has not been run from here: what settles it is the Windows
  job of `ci.yml`, where `test_child_exiting_without_relaying_raises_a_clear_error_not_a_hang`
  reads such a pipe. What this does not do is in the docstring: on Windows a read that has begun
  is not bounded by `timeout_s`. A result is still discarded when the child has not exited by
  `timeout_s`, as it always was, and the `TimeoutError` now says so instead of "factory() did
  not finish". One thing came with all this. The relay needs no thread, so a low `max_memory_mb`
  gets its `MemoryError` back where it got the generic "exited without delivering a result", and
  the pickle, which takes room for more copies of the result under the same cap, is a
  `MemoryError` of its own when there is no room for it.
- **`import rlm_harness` must not import dspy.** `RLMTask` and `configure` are lazy
  re-exports in `__init__.py` (PEP 562). Don't make them eager. Every lazy name is ALSO imported
  under the `if TYPE_CHECKING:` block beside `__getattr__`. Without it, pyright (1.1.414, on the
  installed 2.0.0 wheel) types every lazy name as one union of everything `__getattr__` returns,
  with `Any` as just one member, so a consumer's `class T(RLMTask)` fails with "Argument to class
  must be a base class" (the package ships `py.typed`) and an IDE cannot jump to `RLMTask`. The
  block never runs, so it costs the invariant nothing; `tests/test_dspy_compat.py` pins it to the
  lazy set, and `docs/VERIFY.md` has the command that re-measures the pyright half.
- **Resolve custom output types via `output_model`.** `RLMTask._build_rlm` passes
  the output model through dspy's `custom_types=`. dspy otherwise resolves a type
  *name* by walking the call stack's globals/locals, which works only while a
  caller frame holds the name and raises `Unknown name` for dynamic types or
  runner-driven paths. Do NOT reintroduce reliance on that call-stack resolution.
- **Tools passed to `RLMTask(tools=…)` MUST be sync.** dspy's interpreter invokes a tool with a plain call, and runs the coroutine of an `async def` tool to completion on a separate thread's event loop. The kit's tool seams are written and tested for the plain call: the timing wrapper (`trace._ensure_tool_timing`), the recorder a tool reaches through a context variable, and `run_isolated`, which runs a coroutine on its own bare thread. So `tools/` factories (`make_fetch_tool`, `make_web_search_tool`, …) and their `fetcher`/`searcher` inputs are sync. Don't make a tool `async`; wrap an async client into a sync call yourself.
- **A tool injected into the REPL MUST expose EXPLICIT params: never `*args`/`**kwargs`.** dspy.RLM
  builds the in-sandbox tool proxy from `inspect.signature(tool.func)` (NOT `dspy.Tool.args`), and this
  holds for BOTH backends: dspy's Deno `PythonInterpreter._extract_parameters` AND rlm-harness's
  `ContainerInterpreter._extract_parameters` read the wrapped func's signature. So a `**kwargs`/`*args`
  param is flattened into a single proxy param literally named `kwargs`/`args` (the model can only pass
  the value under that meaningless name: a strict MCP server rejects it, a plain tool mis-binds), and a
  required param placed AFTER a defaulted one makes the generated Deno `def` a SyntaxError that aborts the
  whole registration. When a wrapper must be `def call(**kwargs)` (e.g. `mcp._make_tool`, whose params
  come from a runtime JSON Schema), stamp `call.__signature__` from the schema: required-first,
  KEYWORD_ONLY, so the proxy exposes real names. Enforce it in a test with
  `rlm_harness.testing.assert_repl_safe(tool)` (see `tests/test_repl_safety.py`, which sweeps every shipped
  factory). Register a NEW factory in that file's `_REPL_FACTORIES` table, not only in the new tool's own
  test file: the table is hand-built because every factory takes different arguments, but
  `test_sweep_covers_every_shipped_repl_factory` fails the moment a `make_*` reaches
  `rlm_harness.tools.__all__` without an entry there (or an argued exemption in `_NOT_REPL_FACTORIES`).
  Six factories shipped in 1.3.0 before that guard existed and none reached the sweep. Each was safe,
  but only because its author happened to remember. A consumer exposing its own tools should assert the same.
- **A tool's NAME is derived data too: sanitize it, and keep the raw name for the wire and the
  trace.** dspy validates the name at `RLM(...)` construction (identifier, not a keyword, unique
  across the task) and a failure aborts registration for EVERY tool, so one bad name silently takes
  the rest down. Any name built from data the kit does not control: an MCP server's tool name, a
  model id, a `pydantic` model's `__name__`. Goes through `sanitize_tool_name` /
  `unique_tool_names`; uniqueness is a property of the SET, so resolve a whole tool list in one
  pass. All four such sites shipped broken; CHANGELOG 1.0.2. Both of those are PUBLIC since 1.1.0,
  along with the SHAPE half `signature_from_json_schema`, so a CONSUMER building its own tools
  (e.g. from `McpCatalog`'s raw names) uses the same derivation instead of writing a second one,
  and it needs BOTH halves: fixing only the name leaves a well-named `**kwargs` tool that
  `assert_repl_safe` still rejects. **Keep the three identities separate:**
  the WIRE name (what goes back to the server) and the TRACE name (`record_tool_call`) stay RAW:
  only the REPL-facing name is sanitized, with an optional `repl_name` payload field carrying the
  mapping when it differs. And `sanitize_tool_name` MUST stay a fixpoint on already-valid names,
  *including non-ASCII ones*: `str.isidentifier()` accepts them and so does dspy, so a
  `[^A-Za-z0-9_]` character class would rewrite names that work today (an all-CJK name collapses to
  `_`): test character validity with `str.isidentifier()`, never with a character class. Note dspy
  reads `dspy.Tool(name=…)` when given, NOT `func.__name__`; sanitizing only `__name__` on a tool
  built with an explicit `name=` is a placebo (`assert_repl_safe` resolves it dspy's way and catches
  exactly that).
- **A tool's DOCSTRING is prompt text, not documentation.** dspy takes `dspy.Tool.desc` from a
  tool's `__doc__` with no opt-in, renders one line per tool in `RLM._format_tool_docs`, appends
  the block to `generate_action.signature.instructions`, and the adapter puts that string in the
  SYSTEM message. dspy's own RLM guide says so in one sentence; nobody here had read it, and no
  upstream page states the `__doc__` mechanism. CHANGELOG 1.18.0, and `docs/PROMPT.md` for the
  whole picture.

  Measured on a two-tool kit task, where "instruction string" means
  `generate_action.signature.instructions` and "the tool-doc block" means dspy's
  `Additional tools available` header through the end of it:

  * The block was **about two thirds of the instruction string**, roughly 5000 characters
    of 7800, inside a system message of about 9000 whose user-message counterpart was a few
    hundred.

  * Of the **fourteen** tools the kit shipped then, **three** had no model-facing docstring at all, so
    dspy rendered the literal words `No description`. Of the eleven that had one, **eight**
    carried Sphinx markup and **ten** produced a mid-sentence gap or markup, because dspy flattens
    with `.replace("\n", "  ")` and a docstring's 8-space continuation indent becomes ten spaces.

  * **Two tools were four fifths of everything the kit said to a model**: `verify_quote`
    around 7000 characters and `grep_files` around 3800, out of some 13000 across all
    fourteen, re-sent on every turn of every run.

  Normalising at the seam and moving the developer halves out cut that task's instruction
  string by about a third, and the kit's share of it, the block plus the interpreter's
  `execution_instructions` fragment and NOT the task's own instructions, from roughly two
  thirds to under a half. Correctness cost characters back on the way, roughly a quarter of the
  catalogue, because FIVE descriptions had to be rewritten against the code. **A shorter
  instruction that misstates a return value is worse than a longer one.**

  **The exact per-tool numbers live in `tests/tool_description_baseline.json`, where a test
  compares them to the code on every run, and the figures above are rounded on purpose.** A
  number measuring something a change can edit does not belong in prose: the precise version
  of this paragraph went stale twice in one review, once silently, because a description grew
  by less than its own allowance.

  Four rules follow.

  * **Write the INNER closure's docstring for the model and the FACTORY's for the developer.** Only
    the inner one reaches the prompt, which is why a factory can carry version history and
    measured percentages safely. A bare public function handed over directly, `verify_quote`, has
    no factory to hide behind, so its developer half lives in the MODULE docstring.

  * **Never state a number a factory argument can change.** Build it from the argument, as
    `make_web_search_tool` does, and clamp it where the implementation can exceed it.

  * **Every fact a CALLER acts on survives the cut, and is copied from the code rather than from
    memory.** Shortening `verify_quote` dropped the one thing its old text had flagged as
    caller-critical, that a coordinate-verified MATCH returns neither an offset nor a snippet, and
    replaced it with a sentence saying the opposite. Sentinel strings, refusal conditions and
    model-settable parameters are the cut's blast radius.

  * **When a tool needs more than its baseline to be USED correctly, the surplus is
    developer-facing by definition.** Raising the gate is how the system message grows back.

  The normalisation is applied ONCE, at `RLMTask._build_rlm` via `with_model_facing_description`,
  for the same reason `_ensure_tool_timing` is: a rule every author must remember is missing for
  someone, a consumer whose tools delegate to these factories has no seam of its own, and MCP's
  description belongs to a remote server no docstring convention here can reach. Whitespace
  collapses BEFORE the markup substitutions, which is what lets them see a construct wrapped
  across two source lines. It rewrites only objects the kit owns, a wrapper marked `__rlm_timed__`
  or a pydantic copy of a `dspy.Tool`, never a caller's, and it therefore does not reach a
  `functools.partial`, a callable instance, a coroutine function, a `staticmethod` object or an
  `lru_cache` wrapper.

  `tests/test_tool_descriptions.py` is the pin. What it asserts:

  * A non-empty, markup-free, gap-free description for every tool the kit ships.

  * That every sentinel string a description quotes is one the code really returns, plus that a
    quoted EXAMPLE is a prefix of the real return and that each number in a description comes
    from the constant or factory argument it describes. The sentinels are ENUMERATED out of each
    rendered description rather than listed, so a new one arrives already needing a row, and the
    sweep's coverage is asserted against the catalogue because a hand-written table drifts from it
    in silence and did.

  * **The loop has three sides and two are asserted.** Quoted-in-a-description to
    returned-by-the-code, and in-a-row to named-in-the-description. The third,
    returned-by-the-code to quoted-in-a-description, is NOT asserted, which is why three tools sit
    in `_NO_SENTINEL` returning a sentinel their descriptions never name. Those are **exempted,
    not covered**: each exemption reason names the string it is blind to, and a test keeps that
    naming true, so the gap is recorded rather than invisible.

  * **The enumeration reads QUOTED SPANS, which bounds it twice over.** Three versions of the rule
    each missed the form not yet visible in the repo when it was written, and one could be
    disarmed by the same edit it policed; the forms it now covers are listed as data in
    `test_every_form_the_kit_writes_a_sentinel_in_is_enumerated`. But the larger blindness is not
    the form: a sentinel a description states WITHOUT quoting it is invisible whatever its shape,
    and no widening of the form list reaches that.

    The way out is to enumerate from the CODE, which is a closed set: an `ast` walk over
    `tools/*.py` collecting the literal head of every returned string needs no prose parsing, and
    would have caught the defect that shipped from the other side. Measured, it finds around ten
    returned prefixes that no description names at all, three of them success messages. That is
    the open follow-up and it is a test rather than a design change. The nearest precedent for
    `ast` in this kit is `rlm_harness/testing.py`'s mirror of dspy's own signature parsing, which
    is a shipped helper rather than a verified claim; the scan would be the first of those.

    Its own bound, stated with it: only a return whose head is an inline literal is visible, which
    was 41 of 137 returns under `tools/` when it was measured, before the memory tools added
    more.

  * That the seam reaches the three producers that come from no factory, asserted end to end on a
    built task rather than as a property of their docstrings. The SIZE gate covers every
    catalogue tool and not those three.

  * That the seam is wired in rather than merely correct, and that a caller's own object is never
    rewritten.

  * Size, as a checked-in per-tool BASELINE rather than a cap: an aggregate cap measures a task
    that never ships, and a per-tool cap is a number nobody can guess for a tool that does not
    exist yet.

  Several assertions carry a control that fails when they stop measuring anything. **The TOOL
  table is deliberately exhaustive rather than an exemption list**, because an exemption list is
  what a future contributor adds themselves to; the sentinel sweep's `_NO_SENTINEL` is the one
  place an exemption is allowed, and it is guarded by a control that reds when an exempted tool
  grows a sentinel.

- **A prompt-visible string is a measurement target, not a judgement call.** The reason the
  docstring rule above went unnoticed through every release before this one is that nothing
  printed the system message. Before claiming a prompt change helps, render the actual string the
  model receives and diff it; before claiming an optimizer helped, check that the baseline had
  headroom at all. A GEPA feasibility study on this repo scored its own 10-example trainset at a
  mean of 1.000 on the shipped instructions: no gradient existed, and a slightly noisier metric
  would have produced an improvement number that was pure noise. Cost varied 3.3x in turns and
  13.5x in wall clock across those same perfect-scoring runs, so the headroom was real and the
  metric was pointed at the wrong axis.

  **That diagnosis has since been measured rather than argued.** Re-pointed, with correctness as a
  hard GATE scoring zero and turn count as the gradient, the same ten examples score a mean of
  0.700 with a spread from 0.30 to 1.00, and a held-out set the optimizer never sees scores 0.513.
  So a saturated metric is a property of the metric and not of the task, and the gate that refuses
  to spend a budget at the ceiling is what makes the difference visible.

  **A number says whether to keep a compiled artifact; only reading the artifact says what you
  are keeping.** One GEPA run did two things at once: it raised a held-out set, and it wrote four
  of the ten trainset answers into the instruction. The score shows the first and is blind to the
  second. `docs/PROMPT.md` has the run, the table, and the substring check that called five of
  seven guardrails deleted when only one of them was.
- **A fresh `threading.Thread` starts with an empty `contextvars.Context`: contextvars are NOT
  inherited into it.** `tools/_async.py`'s `run_isolated` (a bridging primitive for a consumer's own
  in-process harness-delegation transport: see `tools/harness.py`'s `pointer_to_invocation` and
  `examples/harness_local_run.py`) always runs its coroutine on a dedicated new thread, which means
  contextvars are not inherited into it. **That is a CONTRAST with
  `dspy.RLM.llm_query_batched`'s `ThreadPoolExecutor` sub-LM workers, not an analogue**: dspy submits
  those with `contextvars.copy_context().run`, so they DO see the caller's context, which is exactly
  why `bind_recorder_to_sub_lm` works there and why nothing equivalent rescues a bare thread here. Concretely: a `TraceRecorder` entered AROUND a
  `run_isolated(...)` call is invisible to `current_recorder()` INSIDE the coroutine it runs, so any
  `record_tool_call`/`intercept_sub_lm` activity a delegated child triggers would go silently
  unrecorded. Any contextvar-scoped state needed inside the isolated call, notably a delegated
  child's OWN `TraceRecorder`, for its own separate rollout. Must be established INSIDE the
  coroutine `run_isolated` runs, never around the call to `run_isolated` itself. Tested directly in
  `tests/test_async.py` (both the single-call isolation and a sequential-calls case, so a future
  "simplification" that reused a thread/pool across calls: leaving a recorder's `_active.set()`
  unmatched by a `reset()` on a persistent `Context`. Would go red here).
- **MCP is CLIENT-ONLY, and its async SDK is bridged to sync (`mcp.py`, optional `rlm-harness[mcp]`).**
  `mcp_tools(server)` connects to an EXTERNAL MCP server (rlm-harness never IS a server, never bundles
  one: you point it at someone else's) and exposes that server's tools to `RLMTask`. The MCP SDK is
  async (`ClientSession.call_tool` is a coroutine) but RLM tools must be sync (above), so the session
  runs in a dedicated background thread + event loop kept alive for the `with` block, and each tool
  bridges one call via `run_coroutine_threadsafe(...).result(timeout)`. Do NOT reuse dspy's
  `dspy.Tool.from_mcp_tool` for this: it yields an ASYNC tool for `ReAct.acall`, unusable on the RLM
  sync path. MCP tools execute HOST-SIDE (outside the sandbox; a stdio server is a spawned
  subprocess): treat the server as a TRUSTED dependency and its output as untrusted LM context (a
  prompt-injection surface, like `fetch_url`). `mcp.py` lives OUTSIDE `tools/` so it may import
  dspy + mcp; `mcp_tools` is a lazy `__getattr__` export so `import rlm_harness` stays dspy/mcp-free.
  Each call records a `tool_call` (an existing event type, no schema change). Keep it client-only + sync-bridged.
- **The sub-LM intercept does deterministic transforms only** (validate / post-process).
  Agentic actions (external tool calls) stay LM-decided via `tools=`, so the
  decision lands in the trajectory: keeping the run an RLM and the RL data honest.
  The split is *structural*, not stylistic: a **sub-LM** (`sub_lm=`, e.g.
  `intercept_sub_lm`) is framework-invoked and is the recursion seat: reached only
  through dspy.RLM's built-in `llm_query`/`llm_query_batched` (the sole callers of
  `sub_lm`). Its output may only be touched by deterministic code, and it is recorded
  as a `sub_call`. A **tool-LM** (`tools=`, e.g. `model_as_tool`) is a leaf the main LM
  *chooses* to call, recorded as a `tool_call`. Do NOT smuggle a model-judgement (asking
  another model to grade the output) into the sub-LM intercept: that is an agentic
  decision and must be a tool. `intercept_sub_lm` is THE sub-LM interception hook (the
  only point dspy exposes); don't try to recompose it from `make_model_tool`, which is
  tool-side. Full consumer-facing explanation: the guide (`rlm_harness/README.md`) "Sub-LM vs. tool".
- **"Recorded as a `sub_call`" is AUTOMATIC since 1.7.0, and it had to become automatic.** Before
  that the event existed only if the consumer remembered `intercept_sub_lm`; a plain `dspy.LM` was
  called by dspy directly and recorded NOTHING. Surveyed across the fleet, four consumers never
  wrapped, and two of those had corpora, 141 traces, in which `sub_call` was identically zero and
  therefore indistinguishable from "measured, and the model never escalated". That ambiguity got
  into a design decision in this repo (the sPTC deferral cited the zero as evidence of no
  escalation; the real rate, re-derived from code content, was 0.15%). **An absent event is not a
  measurement**: before reading a zero count as a zero rate, check that the thing which emits the
  event was wired at all. `RLMTask` now wraps a plain `sub_lm` via `sub_lm._ensure_sub_call_recording`
  at the SAME seam that binds the recorder, with the bind OUTERMOST (it establishes `recorder_scope`;
  the interceptor reads `current_recorder()` at call time, so reversing them makes the record
  silently vanish). Do this at the per-run TASK seam, never in `configure`: consumers call
  `intercept_sub_lm(get_sub_lm(), …)`, so wrapping there would double-record for exactly the
  consumers who did it right. **A consumer with its OWN recording wrapper opts out by declaring
  `records_sub_call = True`** on it; the probe is `is True`, never truthiness, because `getattr` on
  a mock manufactures a truthy attribute for any name and would silently skip it: the same
  absent-event failure one layer up. **An absent FIELD is not a measurement either**:
  `payload_cause` read a payload with no `ok` as a decline until 1.24.0, so three writers that
  omitted the field produced declines rather than unknowns and a consumer's `tool_declines` read 60
  against a real 12. `CAUSE_UNKNOWN` makes that absence loud now, and
  `tests/test_record_tool_call_sites.py` holds every writer to declaring an outcome and every
  shipped factory to recording one, so what still needs this half of the rule is a field neither
  gate covers.
- **Before believing a count, ask what the reader would report if the writer were perfect, and
  whether the thing being counted is still moving.** The `sub_call` bullet above is one instance of
  a failure that has now cost this project and its consumers TEN times, and the general form is
  cheaper to check than any of the specific ones. Two questions, in order:
  1. **What number would this reader return if everything it measures were working?** If the answer
     is "zero either way", the reader is disqualified before any data is collected: no experiment
     needed. Four recorded cases: `sub_call` recorded nothing because nobody wrapped the LM; `ps`
     was absent from a container image so "0 processes" meant "no tool"; `pgrep -f` matched its own
     command so "2 running" meant "none"; a duration-coverage figure read as "83% of calls are
     untimed for an unknown reason" was **entirely** the share of a corpus predating the release
     that added the field: 111 runs at 0%, 55 at 100%, zero partial. **A rate that varies by
     "tool", "task" or "kind" is worth suspecting of being corpus composition first.** The
     signature: a component added AFTER an upgrade reads 100% while everything older reads ~15%.
  2. **Is the population still changing while I describe it?** The fifth case is the one where
     nothing was broken: two readers, both correct, both counts right at their moment, and a
     40-event discrepancy that was a job still writing traces between the two sentences. No check on
     the reader catches it. Quote a count WITH the corpus size and the moment, never a bare rate.

  **A null that is too clean is evidence about the instrument before it is evidence about the
  world**, and the tell is believability: "zero EVENTS" is a different claim from "zero DURATIONS",
  and the first should be disbelieved first. A related trap has no self-check at all: **a rule
  indexed by the SITUATION that triggers it will not fire in a situation that looks different, even
  when the underlying fact is identical.** Two notes already said the corpus is version-mixed and
  named `run_start.rlm_harness` as what separates the cohorts: a consumer's ("don't bucket traces by
  the version field when you mean 'this index'") and this project's own memory ("never average a rate
  across the upgrade boundary"). Both were known, both were correct, and NEITHER was retrieved:
  because "why does duration coverage vary by tool" presents as a question about TOOLS, and both
  rules are filed under "when you are bucketing by version". **Note which one missed harder: the
  memory file whose ENTIRE SUBJECT is the upgrade boundary, held by the reader who then suggested
  querying the wrong axis.** So "write it down more prominently" is not the remedy. It was already
  a whole note about exactly this. The fix cost one query once the right
  field was suggested from outside. **The fact was never missing; the retrieval was.** So when a rate
  varies by some dimension, enumerate what else differs between the groups before treating the
  dimension as the cause.
- **A sub-LM wrapper hands dspy back the SHAPE dspy handed it.** `RLM._query_lm` calls the sub-LM with a string, or with an lm15 `Request` for a prompt that carries media, and accepts an lm15 `Response` or the `list[str | dict]` a string call returns. Both reads and both rebuilds live in `_dspy_compat.sub_lm_response_text` / `sub_lm_response_with_text`: never at a call site. Wrapping a typed response in a list (`[response]`) makes dspy raise. The wrapper intercepts and records both seats, `__call__` and `acall` (a sub-agent built in the sandbox may call the async one), and records a `Request` prompt as its text. Three rules this path encodes: a shape the shim does not recognise is returned UNTOUCHED by its caller (`sub_lm.py`, not the shim, which ends `return [text]`) so dspy raises its own error (rebuilding it as `[""]` converts a loud failure into a silent empty completion that reaches the planner and the RL data); substituting text drops the response's LATER text parts because its `.text` JOINS them (a test must not assert the separator), and a string reply's `{"text", "reasoning_content"}` dict keeps its other keys; and a text part is discriminated on its `type` tag, NEVER on `hasattr(part, "text")`, because a thinking part carries a `.text` field of its own.
- **The JSONL trace is the source of truth** for replay and RL datasets. Langfuse
  is an optional mirror only; never make `dataset.py` depend on Langfuse export.
  `TraceRecorder.record` is **lock-guarded**: dspy.RLM's `llm_query_batched` fans the
  wrapped sub_lm across threads, so concurrent `sub_call`s would otherwise race
  `step_id` or interleave JSONL lines; keep the lock (the Langfuse mirror stays
  outside it). All `tool_call` emission goes through `trace.record_tool_call` so the
  canonical payload shape lives in one place: don't hand-roll `record("tool_call", …)`.
- **Skills are KNOWLEDGE-only, progressive disclosure.** `load_skills_as_tools`
  (`skills.py`) gives the LM `list_skills` (name+description) → `read_skill` (full body),
  over `SKILL.md`/`<name>.md` files with `name`/`description` frontmatter: Agent-Skills
  convention. `read_skill` returns the file's text and nothing else, which
  `tests/test_skills.py::test_read_skill_returns_the_file_and_nothing_else` asserts as an
  equality: no bundled script runs and no linked file is expanded, because the sandbox is the
  only place code runs. What no test can gate: a third-party skill is usable, but its text
  becomes LM context, so treat an untrusted skill as a prompt-injection surface. See the guide
  (`rlm_harness/README.md`) "Skills (progressive disclosure)".
- **Memory is never rewritten, a model writes only `inferred`, and only the host erases.**
  `MemoryStore` (`memory.py`) labels every item with one of `PROVENANCES`: `observed` (taken from a
  source by the host), `said` (written by a person) and `inferred` (written by a model). Eight
  properties hold and must keep holding:
  1. **The model's only write path cannot name a provenance.** `memory_note(text, revises)` has
     no such argument and stores `inferred`, so the guarantee comes from the tool's SHAPE, the way
     `HarnessInvoke`'s single long-text argument enforces its contract. Do not add a `provenance=`
     parameter to that tool, or a second model-facing write tool that takes one. A note written
     after reading untrusted text is replayed into every later run that searches for it, and the
     label is the only thing that lets a reader discount it.
  2. **Nothing written is changed, and an id never names different text.** `revise` adds a new row
     pointing at the old one, and `retire` sets `valid_to` once; that is the module's only UPDATE.
     Triggers on every row table (items, labels, failures, purge records, aliases, seen names)
     refuse a stray
     `UPDATE`, `DELETE` or `INSERT OR REPLACE` (REPLACE deletes without firing a DELETE trigger,
     which is why an INSERT trigger refuses an existing id; it guards on `NEW.id > 0` because an
     auto-assigned id reads as -1 there, and `CHECK (id > 0)` keeps a stray row at -1 from turning
     that guard against every later add), and the UPDATE trigger compares with
     `IS NOT`, because a `!=` guard reads `NULL != 'x'` as false and would let a NULL `revises`
     or `run_id` be filled in later. The FTS5 indexes are contentless with `contentless_delete=1`
     (SQLite 3.43 or newer, checked at construction), so they can forget; an index row deleted by
     other means only makes search miss an item that is still intact. These protect history from a
     host's SQL mistakes, not from someone with the file: `DROP TRIGGER` still works, and the
     docs must not claim otherwise.
  3. **Only `purge` erases, and only the host calls it.** A person may want back out what they put
     in, so erasure exists, but as one deliberate host-side method with no tool and no model-facing
     path. It deletes the item, its labels, failures, index rows and vector and writes a
     content-free `purged` record. A `contentless_delete` index keeps a deleted row's words in its segments
     behind a tombstone, so purge then merges both indexes (FTS5 `'optimize'`). Every store
     connection runs with `secure_delete` on, not only purge's: an ordinary write merges index
     segments too, and without it leaves an old copy of the text as slack in a live page that a
     later purge cannot reach (measured). A test scans the file's bytes for a purged word, because
     a search-only test passed while the words were still on disk. It passes the delete triggers through a
     `purge_flag` row inserted and removed inside its own transaction, which no other connection can
     see. Aliases and seen names are store-wide vocabulary and purge leaves them, so a name only a
     purged item used stays there (stated in the purge docstring). The table is ordinary rather
     than TEMP because a main-schema trigger cannot read the temp
     schema, so every open clears a row a host's stray SQL may have committed there. Do not add another
     way past the triggers, and do not expose `purge` to a model. Ids stay AUTOINCREMENT, so a purged
     id names nothing rather than something else: that, not "nothing is ever deleted", is what keeps
     an old trace or citation honest.
  4. **A person's label outranks a model's.** For each item and kind, the current label is the
     latest `said` row when its value is set, otherwise the latest `inferred` row; a `said` NULL is
     a person clearing their own label. This lives in the `current_labels` view and nowhere else,
     so every reader agrees. A model-backed pass writes `inferred` labels only. A label shown to a
     model carries its own provenance (`memory_search` rows have `title_provenance`): a review found
     a model-written title riding in a row whose only provenance said `observed`, which is the
     mislabelling rule 1 exists to prevent.
  5. **A person's decision about a name stands, an unmerge included.** Aliases are event rows read
     through the `current_aliases` view, and the rule differs from labels on purpose: for a label a
     `said` NULL lets the model's label show through, for an alias a `said` row decides whenever
     one exists, NULL meaning "not an alias". Written the label way, a person's unmerge of a model's
     merge would bring the merge straight back. An `inferred` merge or unmerge is refused for any
     name with a `said` row in ANY role it plays (alias, canonical given, canonical resolved to):
     checking the alias alone let a model rejoin a separated pair the other way round. It also
     needs the name in the batch the model was asked about. A label is never written with a name
     the alias table would give it: grounding keeps an alias as written and readers resolve it, so
     an unmerge undoes the merge in every label written while it was live. A canonical
     that is itself an alias is followed before a merge is recorded, and a name that is already a
     canonical or a live alias is refused, so the table never holds a chain and no later merge
     silently repoints an alias. `entity_seen` has no UNIQUE column: INSERT OR REPLACE against one
     deletes without firing the delete trigger, so "insert if absent" is a `WHERE NOT EXISTS`.
  6. **A person's decision about an item and a topic stands, a removal included.** Topic
     membership is read through `current_members` with the alias rule, not the label rule, for the
     same reason: a person's `unplace` of a model's placement must not let it show through again.
     A topic's name follows the label rule (a person's name outranks a model's). The organising
     pass is one `dspy.Predict` call per round, as in the design it was taken from, and the host
     judges every placement (`plan_from`): only items shown, each once, only live topics, an
     existing topic only with a "subject" or "part" fit, a new topic only for two or more items and
     never into a pair a person dismissed or took apart, and never under the name of a topic a
     PERSON retired (a retirement row carries provenance, so a pass retiring its own underfilled
     topic does not burn the name). Items shown but not placed are recorded against the topic
     set the model was SHOWN (taken before the call, so the next round re-checks them against the
     topics this one opened), and come back only beside a new arrival or after the topics change:
     a lone item gets its topic when a second item on its subject arrives, and an unchanged store
     asks nothing. Dropping the re-gather half left every lone item out for good. Rows that name an
     item go with it on purge; a topic and its names stay.
  7. **Vectors are a derived cache that a purge erases, and similarity stays a weak signal.**
     `memory_vectors.py` keeps plain float32 BLOBs in `<store path>.vectors.db`, compared with
     numpy, with its own migration ladder and no append-only triggers (every row can be rebuilt by
     `sync`, like the FTS indexes). No SQLite extension: with one, only a connection that loaded it
     could delete a vector, and `purge` erases a purged item's vector with the standard library
     alone, open index or not, because an embedding can be partly turned back into its text. `sync`
     re-checks the store AFTER writing a batch, so a purge that commits mid-batch leaves no vector.
     The vector file is a second database, so a crash between the store's commit and that erase
     leaves the vector until the next `sync` drops it, and a reader open on the file keeps freed
     pages in its WAL until the last connection closes (logged). A row keeps the SHA-256 of the
     model key and the exact text embedded, so a changed label, text or model re-embeds and a short
     item is not re-read until it changes. `DEFAULT_MODEL` (multilingual-e5-small int8, pinned
     revision, sizes and SHA-256 values) is the KIT's own choice for multilingual text, not a
     consumer's; `download_model` is never called implicitly and installs nothing that fails its
     checksum. Two items are similar only at or above the pair's threshold AND as mutual near
     neighbours. A pair of mostly CJK texts is held to `cjk_threshold` (0.90 for the default) and
     every other pair to `similar_threshold` (0.86): measured on the default model, unrelated
     Chinese pairs reached 0.892 while unrelated English pairs peaked at 0.819, and in a mixed store
     one 0.86 threshold drew 13 wrong links beside 15 right ones where the pair rule drew 14 right
     and none wrong. Do not fold the two back into one number. `MIN_TEXT` counts a CJK character 3
     times (`text_weight`), so a Chinese note is compared from about 14 characters. A similarity
     suggestion scores at `SUGGEST_THRESHOLD`, below any label match of the same score. numpy is a
     dev dependency so CI runs the real comparison; onnxruntime and tokenizers are faked.
  8. **A run reaches `observed` only through bytes the host holds: the host verifies the bytes,
     the model chose them.** `consolidate_run` stores a model's `fact` as `observed` only when its
     named source is trusted and `_find_span` finds the quote in that source's full text, and it
     stores the source's span, never the model's wording, with `meta.selected_by = "model"`.
     REPL output is never a source. A recorded tool result is trusted only for a tool the host
     names in `trusted_tools`, and a `model:` tool never: `model_as_tool` records another model's
     answer as its `result`, and a consumer's tools may too, so trusting every recorded result
     would let a model's words pass for a source, the mislabelling rule 1 exists to prevent. For
     the same reason a call that recorded `ok=False` is never trusted, and the docs tell the host
     to name only a tool whose result cannot echo the model's arguments; the kit cannot check that.
     Everything else a run proposes is `inferred`, with the reason a fact fell back in its
     `meta`. `compute_memory_use` reads the memory tools' `memory_op` field rather than their
     names, and calls an unreferenced read an upper bound on waste, never a measurement.

  What the kit cannot verify is the host's choice between `observed` and `said`; the host's code
  path assigns it, and the docs say so rather than implying a check. The schema changes only by
  appending to `memory._MIGRATIONS`, counted in `PRAGMA user_version`, and a shipped step is never
  edited: step 5 rebuilds the item index with an `origin` column rather than changing step 2's
  rebuild, which still writes the two columns that step created. A step that needs the opening
  store's settings (step 5 reindexes with its `max_index_chars` and `index_origins`) carries the
  `_REINDEX_ITEMS` marker, matched by identity, because a step's code receives only the connection;
  a version comparison would also fire on a test that cuts the ladder short. A memory call records
  an ordinary `tool_call` with optional `memory_ids` and `memory_op` fields; it does not add an
  event type. Pinned by `tests/test_memory.py`, `tests/test_memory_tools.py`,
  `tests/test_memory_labels.py`, `tests/test_memory_purge.py`, `tests/test_memory_tasks.py`,
  `tests/test_memory_aliases.py`, `tests/test_memory_topics.py`, `tests/test_memory_vectors.py`,
  `tests/test_memory_consolidate.py` and `tests/test_memory_lookups.py`.

  The labelling pass (`memory_tasks.distill_pending`) makes no model call the host did not ask for,
  caps a pass at 500 items, and keeps a short item to ONE `dspy.Predict` call; only a text past
  `SHORT_LIMIT` pays for an RLM run. An entity label is kept only when its name occurs in the item,
  in the span its quote was found at (`tools.grounding._find_span`, which returns the source's own
  bytes and refuses a quote under 20 non-space characters), or among the names in use the call was shown. Do
  not drop that last clause: a summary told to reuse a known name writes it in another script than
  the text uses, and grounding on the text alone would delete exactly the convergence it exists for.
  The labelling rules tell the model to write an entity exactly as the text or a known name writes
  it, even when `language` asks for another one. Do not let entities follow `language`: measured
  on an English text labelled in Chinese, every translated name failed grounding and the item kept
  no entities.
- **The trace is a VERSIONED wire format: additive-only within a version.** `SCHEMA =
  "rlm-harness/trace/v2"` + every `EVENT_*` type string + the `{schema, run_id, step_id, ts, type,
  payload}` envelope + the dataset-exporter record shapes are a CONTRACT that offline readers build
  on (replay, the `export_*` exporters, AND every consumer's report renderer / dataset / re-render).
  Within a version you MAY add an optional payload field; you may NOT remove, rename, or re-type an
  existing event type, envelope key, or established payload field: that silently breaks every
  downstream reader without a test failure here. A breaking change bumps `SCHEMA` to the next
  version with a migration (`v2` since 1.17.0, so `v3` next).
  `tests/test_contract.py` pins all of this: if it goes red you are about to break a consumer, not
  the test.

  **The version has moved exactly twice, and only one of those was a format change.** It read
  `rlm-kit/trace/v1` until the pre-publication rename to `rlm-harness` (CHANGELOG 1.0.0), which
  moved the vendor tag while leaving `v1` and the shape byte-identical: safe only because the
  format had zero external readers at the time. Then **1.17.0 took `v1` to `v2`**, for one key:
  `api_rounds` left the `run_end.payload.usage` call entries, where it had shipped in 1.11.0 as a
  field the kit set itself, so the additive-only rule covered it. The removal was forced, not
  chosen: an engine-backed LM's usage reaches dspy's tracker through `usage_dict`, which rebuilds
  a fixed key set off the typed `lm15.Usage`, and a tracker entry carries no per-call identity to
  re-attach it by (measured both ways). What was a CHOICE is the bump: the same release first
  described the whole thing as a "move" and called it additive, which is true of the new
  `EVENT_API_ROUNDS` and false of the old key, and a removal carried quietly inside a version is
  exactly what this rule exists to stop. Nothing else about v2 differs from v1.

  Two things that make a bump cheap here, and both are properties to KEEP rather than facts to
  assume. The kit writes `schema` and reads it back nowhere, so a v1 corpus still loads through
  `load_events` and every exporter: pinned by
  `tests/test_contract.py::test_a_v1_trace_still_reads_because_nothing_validates_the_schema`, and
  the obvious post-bump "improvement" of validating the string is what that test exists to refuse.
  And every reader here and in all ten consumers keys off `type`, never off `schema`: audited
  before the 1.0.0 rename, and re-audited across every consumer checkout before this bump (the
  only `schema ==` comparison downstream is `diff-sentry` checking its OWN `diff-sentry/` prefix).
  Re-audit it the same way next time rather than inheriting the conclusion; "no consumer validates
  the version" is a measurement with a date on it, and the first release that asserted it without
  measuring got the cost of a bump backwards.
- **An SFT example's input is the request the adapter SENT, and the trace keeps what rebuilds it.** A consumer's converter read `main_step`'s `{reasoning, code, output}` and rendered its own chat, while dspy formats each planner request with the configured adapter (a multi-turn chat for an action call, with one exchange per earlier turn) and, under the default `json` adapter, expects JSON back. The model was trained on a format it is never served, and the trace could not have warned the converter: the prompt was not recorded, and the `extract` fallback call left no record (CHANGELOG 1.25.0). The goal the rules serve: a model fine-tuned on records exported from this version's traces transfers to the planners of agents built with this version, so `render="adapter"` rebuilds exactly the request the planner was sent. The rules:

  * **Record the inputs to `Adapter.format`, not its output.** The signature AS THE ADAPTER RECEIVED IT (after dspy's preprocessing renames the planner's reasoning field to `plan`) and shared values go into `rlm_setup` once per trajectory, each call adds only what varies, and the planner's history is rebuilt from the trajectory's own earlier turns: one `build_repl_event` per turn, with that turn's iteration label (from `max_iterations`) and output cap, and without the task inputs dspy adds to the first event, which no adapter renders. `rlm_setup.history_inputs` names the action inputs each earlier turn carried, and a trace without it is rendered in the layout it was sent in (see "An earlier turn is replayed without its `variables_info`" below). Storing the rendered messages would grow a trace with the square of its turn count. A count taken from an input dspy keeps mutating (its `dspy.History`) is taken when the call is formatted.
  * **Hash what was sent, and check every re-render against it.** `messages_sha256` is taken inside the call over the OpenAI-style messages of the `Prompt` the adapter returned, the render hashes the same writer's output, and `export_sft_turns(render="adapter")` sets `verified` on each record. Parity is a claim about the Prompt: on the Chat Completions route it equals the wire, and `use_developer_role` or the Responses API change the wire, not the hash. `tests/test_parity_wire.py` checks it against the request bodies a local OpenAI-compatible server received, on the routes it covers: the `openai` dialect with the json, chat and xml adapters, the `vllm` dialect with the json and chat adapters, dspy's litellm engine, and native reasoning. The two ways a re-render can drift silently, a type rebuilt from its schema and a dspy that formats differently, are invisible to a test run on today's dspy.
  * **Prefer a missing field to a wrong one.** Per-call fields attach to a turn only when its `reasoning` matches the captured call. Calls are staged per attempt, and only the attempt whose turns reached the trace is written, the same last-writer-wins rule `run_end.usage` documents. A prompt beside another attempt's answer is a training error nobody will notice.
  * **The assistant side is the raw completion, verbatim**, read off the engine's `Response`, with `reasoning_content` as its own field. Formatting the parsed outputs under their wire names is the fallback when the completion is missing or empty, and `assistant_source` says which was used.
  * **An earlier turn is replayed without its `variables_info`.** dspy 3.5 stores each step's `variables_info` on that step's history event and replays it, so every action request carried the variable previews once per finished iteration and grew by them on every step. A history policy could not stop it, because a view replaces an iteration's reasoning, code and output and leaves the event's inputs alone: a downstream run measured 104k tokens at step 84 under `KeepLatest`, where rlm-harness 1.26 on dspy 3.4 sent about 55k. So the kit installs its history transform on every task, policy or not, and each earlier event keeps only its `iteration` label (`_dspy_compat.HISTORY_INPUTS`), which `read_iteration(n)` needs; the current call still carries `variables_info`. This rests on every earlier event being the run's own, shown the same `variables_info` as the current call: dspy builds it once per forward. A caller's `history=` broke that, since its events were shown another conversation's variables and 2.4.0 dropped those too, which is one reason `arun` refuses `history=` from 2.5.0. `compile_task` gives the program it hands GEPA the same layout (`_dspy_compat.replay_without_history_variables`), or every instruction it proposes would be scored on a request production never sends. It swaps the planner's class rather than its instance `forward`, because GEPA rolls out `program.deepcopy()` and a copied instance method still runs the original predictor. `rlm_setup.history_inputs` records that tuple, and a trace without it renders with `LEGACY_HISTORY_INPUTS`, the layout it was sent in, so a pre-2.4.0 trace still verifies. Because each trace names its own tuple, a later change to `HISTORY_INPUTS` leaves every earlier trace rendering as it was sent.
  * **A trace in a layout this version cannot rebuild is skipped by name, never rendered wrong.** One recorded by rlm-harness 1.26 or earlier (its action signature has a `repl_history` input) is counted in a warning naming 1.26.x as the version to export it with; `render=None` still reads it.
  * **Capture can thin a trace and can never fail a run.** It is a dspy callback (dspy logs and swallows one that raises), and the step that composes its payloads is suppressed and logged. The lookups dspy has renamed before, where the predictors live and what the budget attributes are called, go through `_dspy_compat.rlm_predictor_roles` and `rlm_budget_values`, and the tool set through `rlm_user_tools`. `prompt_record.py` reads dspy's adapter and REPL types directly (`get_annotation_name`, `serialize_for_json`, `REPLHistory`) because re-rendering is dspy's formatting; a dspy that changes them shows up as `verified: False` and in `tests/test_sft_render.py`.
  * **`rlm_setup.lm` is an allowlist of `lm.kwargs`, never a dump with secrets removed.** `lm.kwargs` carries `api_key` for every LM the kit builds, and a caller's passthrough can hold a token under any name, so a denylist is one unexpected key away from a credential in every trace. `_dspy_compat._LM_SETTING_KEYS` names what is recorded, and every other key is listed by name in `unrecorded_keys`, so "not recorded" stays distinct from "not set". The allowlist must apply at every depth (`_LM_NESTED_KEYS`): an allowlisted name such as `thinking` or `chat_template_kwargs` says nothing about what a caller nested under it, and copying its whole value once wrote a nested secret into the trace. The test searches the serialised result for the secret value itself, at the top level and nested.
  * **The export never imports a class named in a trace**, because that would execute whatever a trace file says. An adapter outside dspy's json, chat and xml families, or an output type pydantic cannot rebuild from its schema (one with `$defs`), comes from the caller through `adapter=` or `custom_types=`.
  * **One call that cannot be rendered is skipped and counted**, never a reason to fail the rest of a corpus.
  * **Nothing the trace does not record may shape the request.** A `history_processor` passed to `arun` is refused, because it would rewrite the planner's history before each turn and the render rebuilds that history from the recorded turns. The sanctioned way to change what a call is shown is `RLMTask.history_policy` and `RLMTask.turn_note` (`history_view.py`, 2.1.0), because the kit records what they sent. A policy returns a view (keep, replace or add events, leave others out), never an arbitrary history, so the trace stores the view itself (`view`, with each distinct replacement text once in `rlm_setup.history_view.patches`) and the render applies it with the same builder the live call used (`_dspy_compat.view_history`). The render never runs the policy again: a policy that calls an LM cannot be replayed, and a later change to its code would make old traces unrebuildable. A wrapper around `generate_action.acall` or `extract.acall` in a consumer is the same hole as `history_processor`: it changes the request outside the record, and its traces do not verify. So was a caller's `history=`, which `arun` passed to dspy until 2.5.0: dspy put its events before the run's own, the trace did not record them, and every action call of such a run rendered `verified: false`. The kit never meant to accept it. 2.0.0 refused `history_processor` and an input field named `history` and missed this argument, which dspy reads out of the inputs (`_CALL_TIME_ARGS`). It caused two bugs in features that assumed every event was the run's own. `arun` now refuses it (`_dspy_compat.RLM_CALL_TIME_ARGS_REFUSED`, kept equal to dspy's list by a test), and so does `compile_task` for an example's inputs, since GEPA calls the program with them. An earlier conversation goes in as an ordinary input field, which the trace records.
  * **`compile_task` does not apply a history policy or a turn note: a known gap, not a choice.** It builds the program with `_build_rlm()` and never goes through `arun`, where `_install_history_view` installs them, so GEPA scores every instruction on full-history requests the task does not send. `read_iteration` is still in the tool set (`_model_facing_tools` adds it whenever a policy is set) and answers from `task._view_state`, which is the task's last `arun`: a rollout that calls it reads another run's iteration. Installing the task's `_ViewState` on the program is not the fix. GEPA runs rollouts in parallel on `program.deepcopy()` copies, and one `_ViewState` holds a single run's turns and staged view, so each rollout needs its own state, held where a deepcopy keeps it (the same reason `replay_without_history_variables` swaps a class). As of 2.4.0 no consumer compiles a task that has a policy, which is why it is not built; the guide's `read_iteration` section states the gap to users.
  * **`turn_output` is a progress signal, never the record.** A consumer's watchdog tailed the trace for repeated sandbox errors and never fired, because `main_step` is written only after `aforward` returns. `turn_output` (2.5.0) reports each iteration from `_StepCapture.on_module_start`, when the next predictor call of its attempt starts: dspy hands that call its full history, and dspy's callbacks fire before the kit's call transform, so a compacted iteration is read in full. Keep the read before the transform, or the hashes stop matching `main_step` for every compacted iteration (`tests/test_turn_output.py` pins it under `KeepLatest`). It counts every iteration in the history as the run's own, which holds because `arun` refuses a caller's `history=`: a draft that counted a caller's history as the run's shifted every turn by one and dropped the last. It carries hashes and a 200-character head, not the text, because it is on for every recorded run and a full copy would double every trace. Nothing that needs exactness may read it: it keeps a retried attempt's iterations, and a SUBMIT iteration has none. The exports read only the record.
  * **The names around an iteration are a known mess, and the fix waits for a trace/v3.** `step_id` counts events, `main_step` records an iteration, `turn` is its 0-based index, and the `iteration` label is 1-based. Renaming any of them is a wire-format break, which every consumer's converter and every recorded corpus would pay for, so the guide's table under "Live events and the record" explains them instead. If a trace/v3 is ever needed for another reason, take these with it: an event per iteration named for the iteration, one index base, and an event counter that does not say "step".
  * **A failing history policy ends the run, once.** It raises `HistoryViewError` after writing a `view_error` event, and `arun` does not retry it: the same history gives the same failure, and sending the full history instead would send exactly the request the policy exists to prevent. The extract call numbers its steps by position (`=== Step k ===`), so a view there may keep or replace iterations but never drop one or add one, or step `k` would stop being iteration `k`.

  * **A correction's location is decided when it is written, from the kit's own position, and never inferred afterwards.** A consumer could not tell which turn a validator's feedback belonged to: `main_step` events are written in one block after the run, while a tool records live, so order, `step_id` and time all point the wrong way. It excluded every run that had received feedback, and with them every turn in which the model fixed its own draft. `record_correction` reads the attempt and the current call's `call_key` from `trace._position`, which each attempt sets and the step capture updates when a predictor call starts, and the same key goes on that call's `main_step` or `extract`. The export joins the two on that key. A correction the kit cannot place stays at `attempt`, `run` or `artifact` scope, never the nearest call. The attempt's position is reset when the attempt ends: an `arun` override that checks its result after `await super().arun(...)` runs in the same task, and without the reset its corrections landed on the last call (`tests/test_provenance.py` pins it, and an `after` hook outside the task does not).
  * **A SUBMIT dspy rejected is recorded by the kit, on the call that made it.** dspy hands the rejection back as that turn's output and records it nowhere else, so a consumer that did not record it fed the rejected SUBMIT to a trainer as a clean target, and the one consumer that did had to wrap its own output model to do it. `_dspy_compat.wrap_submit_check` wraps dspy's private `_process_final_output` on each run's own `RLM` instance, never the class, so concurrent runs never share it, and the planner gets the message it would get without it. A recording fault is swallowed and never changes the run. The kit never runs the output model's validators again to classify a rejection: 2.3.0 did, and a validator that refuses a SUBMIT a set number of times spent its budget twice per SUBMIT and let through one it should have refused. It reads the exceptions dspy's own parse raised instead, through a shim around the `parse_value` that `dspy.predict.rlm` imported, installed once, which re-raises what it catches and records only while the kit's wrapper holds a context variable. Where the method cannot be wrapped, no `correction_check` with `detail.checker: "submit"` is written, so the trace reads as unchecked rather than clean: the check is written only where the wrapper is in place.
  * **No correction is not a clean run.** A trace written before 2.2.0 has no `run_start.provenance` and is unknown, and a run whose actor never recorded a `correction_check` is unknown for that actor. A record keeps the repairs the kit can derive from its own fields (`parse_wrapped`, `code_raw`) whatever version wrote it, because those are facts in the trace.

  `tests/test_sft_render.py` is the pin. Its reference is its own callback at the LM boundary, never the kit's capture, because a test comparing the export with the kit's own record passes when capture and render are wrong in the same way.
- **rlm-harness produces TRAJECTORIES, never reward.** The kit runs the RLM, records the trace,
  and turns traces into datasets (`export_sft_turns` / `export_rl` / `export_actions`). It does
  NOT score them: `export_rl` and `export_actions` carry a `reward=` HOOK the downstream trainer
  fills and pass `reward=None` themselves, and `export_sft_turns` has no such parameter at all,
  which is the stronger version of the same property rather than a gap in it. Reward composition,
  credit assignment, and GRPO/SFT are a SEPARATE fine-tuning project: rlm-harness + its consumer
  are the ROLLOUT stage only. Emit raw labels/metrics; let the trainer score. (A prompt/policy
  convention that improves rollout QUALITY is in scope, and so is `dspy.GEPA`, which evolves
  instruction TEXT against a caller-supplied metric rather than composing reward from a trace;
  `optimize.py` and `docs/PROMPT.md` cover it: better rollouts ≠ reward.)
- **The public surface is `__all__`; consumers EXTEND, they don't fork.** `__init__.__all__` + the
  trace schema + `RLMTask`'s declaration fields are the API a consumer builds on; a `_`-prefixed name
  or module internal (`trace._active`, `_retry`) is private and may change without notice. A consumer
  extends three ways and only these: subclass `RLMTask` (declaration), add a tool the **base/wrap**
  way (generic base + syntactic guard + factory HERE, provider + tracing in the consumer: as
  `make_model_tool` / `make_fetch_tool` / `make_web_search_tool` / `make_harness_tool` do), and read
  results through the trace + exporters. It must NEVER fork the harness or re-implement tracing. If a consumer needs an
  internal seam the kit doesn't expose, ADD a named, documented hook here (how `recorder_scope` in
  `trace.py` + `bind_recorder_to_sub_lm` in `sub_lm.py` were born: the cross-thread sub-LM recording
  fix; both are importable public functions, though not in the top-level `__all__`). Do not reach
  into a `_private` name. Full walkthrough: the guide (`rlm_harness/README.md`) "Building a consumer".
- **`make_harness_tool` delegates a sub-task to ANOTHER rlm-harness harness. Long text IS the contract.**
  The promoted "wrap a downstream harness as a tool" shape (`tools/harness.py`), a THIN reuse of
  `make_model_tool`'s retry/validate/circuit-break core plus a child-rollout LINK. Its reason to exist is
  the RLM framework's native advantage: an input field holds near-unbounded text that dspy injects as the
  Root LM's REPL ENVIRONMENT. So a `HarnessInvoke` takes ONE long-text arg and nothing else (the contract
  enforced by SHAPE), and `harness_from_endpoint` binds that WHOLE context to the downstream harness's
  long-text input field: the child then runs a FULL RLM loop (REPL + its own MCP / skills / fetch) over
  it, not a one-shot completion. TRAJECTORY SEPARATION is load-bearing: the parent records ONE leaf
  tool_call + a `child_run_id` / `child_trace` link (additive: no new event type), while the child owns its
  OWN trace/rollout, exported separately (both reward-free). The kit ships NO transport and NAMES no
  harness: the consumer injects `call_endpoint` (subprocess / in-process / HTTP) and the harness's
  identity lives only in the consumer's runtime config, exactly as `make_command_tool` takes an injected
  `Runner`. A dead / slow / looping child degrades (`endpoint_error` / `circuit_broken`), never sinking
  the parent run. (The CLIENT side; its SERVER-side mirror is `serve_harness` below. Both sides are the
  consumer guide's "Delegate to another harness, or be one" step, `rlm_harness/README.md`.)
- **`serve_harness` is the SERVER-side mirror of `make_harness_tool`: so connecting a harness needs no
  bespoke glue.** `make_harness_tool` is the CLIENT (the parent wraps a harness as a tool via an injected
  `call_endpoint`); `serving.py`'s `serve_harness(run, to_pointer, …)` + the `python -m
  rlm_harness.harness_serve <module:run>` entry are the SERVER: they turn any RLMTask harness into a process
  that speaks the contract. The kit owns ALL generic plumbing (read stdin → the child's RLM env, run_id,
  CWD isolation, the `HarnessPointer` wire, exit codes: 0=ran / 1=infra, keep the harness's identity +
  tracebacks OFF stdout). The consuming HARNESS supplies only the one thing the kit can't know: mapping
  ITS result object into a `HarnessPointer` (`to_pointer`): in a ~5-line `serve` module in its OWN repo;
  the operator then points the client endpoint straight at `-m <harness>.serve`, no intermediate project.
  `HarnessPointer.to_json_line` flattens `meta` to top level so the wire is what the client's `read_output`
  parses. dspy-free. Anticipatory: written for a FUTURE downstream harness; the kit names none. **Worked
  example to copy: `examples/harness_serve.py`; both sides are step 6 ("Delegate to another harness, or
  be one") of the consumer guide (`rlm_harness/README.md`).**
- **Keep the public surface vendor-neutral.** rlm-harness's package, source, docs, and commit messages
  refer to downstream consumers GENERICALLY ("a consumer", "a downstream UI"): never by a specific
  project name, and never reproducing a consumer's product domain. A consumer's own concrete values
  (model names, schemas, product terms, paths) live in the consumer, not here. This keeps the kit
  decoupled from any one user and the published artifact free of third-party specifics. The ONE
  exception is a single, clearly-delimited **"Built with rlm-harness"** adopters section in the README: it
  MAY list real, PUBLIC downstream projects by name + link + a one-line description. That is an adopters
  list, not design coupling: the kit's mechanics, examples, API docs, and commit messages still describe
  consumers generically, and a consumer's domain specifics still never appear anywhere else. Only list a
  consumer that is public and whose maintainer wants the association; never a private or internal one.

