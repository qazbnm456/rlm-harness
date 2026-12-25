# Verifying a change to rlm-harness

Read this before pushing, and whenever a change leans on stdlib, platform, or dspy behaviour.
The short form lives in `AGENTS.md`; this file is the CI axes and what each one can and
cannot see.

## Verify

- Run what CI gates on, BOTH jobs, before pushing:
  - `uvx ruff check .`: lint (ruff defaults, line-length 110). CI fails the build on any
    violation; it is NOT part of the pytest suite, so a green `pytest` is not enough on its own.
  - `uv run --group dev --extra mcp --extra grep --extra gitignore python -m pytest -q`: the
    full suite (CI runs it on 3.11/3.12/3.13). `--extra mcp` so the MCP-client tests run instead of
    skipping; `--extra grep` so `make_grep_files_tool`'s timeout tests exercise a REAL `regex`
    timeout instead of skipping (the whole point of that suite is verifying an actual timeout
    fires, not that the code merely imports); `--extra gitignore` so `list_candidate_paths`'s
    `.gitignore`-parsing tests exercise the real `pathspec` package instead of skipping. No live
    LLM, network, or Deno needed: the dspy-bearing tests use `DummyLM` or are skipped if dspy is
    absent.
- **That local `pytest` run is ONE interpreter on ONE patch level, and the PATCH level is the axis
  that has actually bitten here.** Two stdlib claims in this repo went stale not across the
  3.11-to-3.12 boundary this file used to reason about, but under a 3.11 PATCH: `ZipInfo.is_dir()`
  indexed `filename[-1]` on 3.11.0 and uses `endswith` by 3.11.13, and the integer-conversion error
  read `(4300)` on 3.11.0 and `(4300 digits)` by 3.11.13. Both were true when written and both stayed
  in shipped files as live 3.11-versus-3.12 differences long after they had stopped being differences
  at all. **So re-measure a 3.11 claim against CURRENT 3.11.x, never against 3.12**:
  `uv run --python 3.11 --no-project python -c ...` settles one in seconds.

  **And `uv run` without `--python` may not be testing a matrix version at all.**
  `requires-python` is `>=3.11` with no `.python-version`, so it takes the NEWEST interpreter present:
  this venv is on 3.14.3 while CI covers 3.11, 3.12 and 3.13. There is no "project default" to name,
  and any "N passed" from a local run is qualified until you have checked `uv run python -V`.

  The minor-level axis is real too, and it is why the floor is worth repeating by hand.
  `make_extract_archive_tool` let a raw `IndexError` escape its own refusal path because the 3.11
  `ZipInfo.is_dir()` of the day indexed `filename[-1]` where 3.12+ used `endswith("/")`, and a green
  local run plus green 3.12/3.13 jobs said nothing about it (CHANGELOG 1.3.0). The live example today
  is one function over: `ZipFile.writestr("", b"x")` still raises `IndexError` on 3.11 and returns
  fine on 3.12+, which `tests/test_archive.py`'s fixture builder works around. Quote THAT one, not
  `is_dir`. So when a change leans on stdlib behavior (`zipfile`/`tarfile`, `resource`,
  `multiprocessing`, `asyncio`), also run the suite with `--python 3.11`, and pin the lesson in a test
  that fails on EVERY version (a stub whose accessor raises the way the old stdlib did), never one
  that only reproduces on 3.11. That last rule is why the protection outlived its own story: the
  `_EmptyNameZipInfo` stub still pins the ordering although no interpreter reproduces the divergence.

- **The OS axis a local run cannot see at all.** CI is Linux except for the two legs named below, a
  Windows one and a macOS one; a local run sees neither. `run_in_subprocess`'s
  `max_memory_mb` (`RLIMIT_AS`) genuinely enforces on Linux and is refused outright by the macOS
  kernel, so its edge cases are Linux-only by nature and the relay-starvation one was found by a
  red CI run, not by local testing or by an independent review (CHANGELOG 1.3.0). (That one is
  history since the relay stopped needing a thread; how it was found is the lesson.) When the
  PLATFORM is what differs, widen the TEST's accepted outcomes and disclose it; don't bend the
  production behavior toward whichever host you happen to be on.
- **`ci.yml`'s `test-windows` job is the THIRD platform, and it exists because
  `pyproject.toml` declares `Operating System :: OS Independent`.** That claim went unchecked from
  1.0.0 until the job landed, and its first run answered the question it was added to ask: 12
  failures, 1045 passes, and every one of the twelve was a POSIX assumption in a TEST rather than a
  defect in the library. **The axis still produced two library fixes**, found while writing the job
  rather than by running it: `atomic_write_text` translated newlines on Windows, and the first
  attempt to fix its descriptor leak was worse than the leak. Windows has no POSIX mode bits; a backslash is a path separator, so a "literal
  `pkg\util.py`" check contradicts its own neighbour; a daemon that answers `docker info` can still
  refuse every Linux image; and `os.kill(pid, 0)` is not an existence probe there. **That last one is
  worth stating by mechanism, because the obvious mechanism is wrong and the wrong one implies the
  opposite behaviour.** `signal.CTRL_C_EVENT` IS 0, and CPython's Windows `os.kill` branches on
  `sig == CTRL_C_EVENT || sig == CTRL_BREAK_EVENT` FIRST (`Modules/posixmodule.c`), calling
  `GenerateConsoleCtrlEvent(sig, pid)` whose second parameter is a process-GROUP id, not a pid, hence
  `ERROR_INVALID_PARAMETER (87)`. `TerminateProcess` is the fallback for a signal OUTSIDE that set, so
  it is never reached here, and `TerminateProcess(handle, 0)` would have SUCCEEDED and killed the
  child, making the old test pass by destroying its subject. The list above is the classes, not all
  twelve failures.
  **Two lessons worth more than the fixes.** A platform difference exposes a test that was weaker
  than its own docstring: `test_non_ascii_still_reaches_the_file_raw` documented a raw-BYTE check
  and asserted on `read_text()`, which decodes with the platform's preferred encoding and therefore
  could never have distinguished the UTF-8 file it pins from a locale-encoded one. And a diagnosis
  built from an error CODE plus nearby source, rather than from the traceback, invented an
  architecture problem that did not exist: `WinError 87` was read as asyncio refusing to spawn a
  subprocess from `mcp.py`'s background-thread loop, concluding stdio MCP could not work on Windows
  at all. The traceback said the child had already spawned and the raise was the test's own probe.
  **Read the frame, not the code around the error.**
- **`.github/workflows/ci.yml` also has a `packaging` job**: builds the wheel, installs it into a
  clean environment with NO lockfile, and runs a task from it. Every other job runs from the source
  tree via `uv run`, so a module missing from the wheel would ship silently. It is the PACKAGING
  axis only: an offline end-to-end run still returns the right answer while a renamed dspy kwarg
  silently drops the caller's budget cap, so it is blind to exactly the failures `_dspy_compat`
  exists for. Never let it stand in for the job below. It PINS dspy to `uv.lock`'s version on
  purpose: it runs on `pull_request`, and a floating dspy would let an upstream release redden
  a contributor's unrelated PR, which is the very reason the job below is kept off that trigger.
- **`.github/workflows/dspy-latest.yml` runs the same suite against the NEWEST published dspy, and it is the ONLY second dspy axis** (`ci.yml` tests the version in `uv.lock`; when the newest published dspy is that same version the workflow says so in a `::notice::`, and it restores real two-version coverage by itself the day a newer dspy ships). **It carries a SECOND job on the same triggers, `mcp-latest`**, for the same reason and for the dependency that had no such defence: the `mcp` extra is uncapped, `uv.lock` held 1.x, and SDK 2.0's camelCase→snake_case field rename made every failed MCP tool call read as a SUCCESS to the model (CHANGELOG 1.5.0). `ci.yml` additionally carries a PINNED 2.x leg, so a major that is already published stays covered on every PR without an upstream release being able to redden one. Both jobs live in that separate workflow, on a weekly cron + `workflow_dispatch` + push-to-main, never on a PR (an upstream break is not a contributor's problem). It exists because the jobs above resolve dspy from `uv.lock`, so they test a version nobody installing from PyPI necessarily gets: a dspy minor once renamed three things at once and the whole suite stayed green while the kit was completely unrunnable on a fresh install: one break loud, two silent (CHANGELOG 1.0.1). It resolves the newest version from PyPI at run time and ASSERTS it actually installed that; a hardcoded floor goes stale, and "fail if resolved == locked" false-alarms right after every lock bump. `--with "dspy==<exact>"` is what overrides the lock: a bare `--with dspy` (and `--isolated --with dspy`) resolve back to the LOCKED version and would make the job decorative. **What a red means depends on the cap, and the cap is the whole point.** With `dspy>=3.5.0,<3.6.0` declared, a fresh install resolves a dspy the kit is tested on, so a red here says one of two things, both urgent and never a flake: **a dspy minor exists that the kit does not support yet** (3.6.0 or later: the signal to move the window), or **a 3.5.x patch broke the kit**, which every fresh install now resolves, so that one IS a release blocker: fix forward, or tighten the cap below the patch AND say in the comment what would lift it. A permanently red detector is a deleted detector, so a tightened cap is a held position that must say how it ends. Read the cap in `pyproject.toml` before reading this job's colour. Do NOT read green as "a fresh install works" either: the overlay upgrades ONLY dspy (plus whatever transitive it forces), so everything else stays locked and a break from, say, the newest `pydantic` is invisible to it. Reproduce locally with `uv run --group dev --extra mcp --extra grep --extra gitignore --with "dspy==<newest>" python -m pytest -q`. It leaves `uv.lock` untouched.
- **`.github/workflows/install-check.yml` is the only job that touches the PUBLISHED artifact, and
  the only one that runs on macOS.** Those two properties are the load-bearing part; the roster of
  every other job is deliberately NOT enumerated here, because an enumeration goes stale the day
  someone adds a legitimate job while the properties survive it. Every job that builds anything else
  builds it from this tree (`release.yml`'s `publish` is the exception that proves it: it has no
  checkout, because it uploads what `build` handed it). So two axes had no reader: what PyPI actually
  serves, and a break that is green on Linux and red on macOS. That second direction is not
  symmetric with the `RLIMIT_AS` case ABOVE: that one is Linux-only behaviour a Linux CI caught,
  while nothing here installs the published wheel on a Mac at all, which is what a consumer on that
  platform actually does. It runs weekly, on demand, and CHAINED off `Release` completing: never on
  `release: [published]` itself, the event `release.yml` keys on, which would race the upload and
  fail against an index that has nothing yet. On that chained path it demands the exact version just
  tagged rather than "latest", and FAILS rather than falling back if the tag is missing: a stale CDN
  would otherwise resolve the PREVIOUS release, pass, and report green on an artifact it never
  installed. It carries NO `actions/checkout` on purpose, with no source on the runner,
  "accidentally installed from the tree" is unavailable rather than merely discouraged. Its smoke
  body is byte-identical to `packaging`'s but for one print; if you change one, change both.
  **It is INFORMATIONAL, and a red is fix-forward, never a rollback**: it runs after the upload,
  and PyPI never lets a version be reused, so there is no undo to go looking for; a red means yank
  and ship `X.Y.Z+1`. A red also does not always mean broken-for-everyone: CDN lag past the retry
  window, a PyPI 5xx or a runner hiccup redden a healthy artifact. And green is narrow: it tests
  the RELEASED artifact on ONE interpreter, so a break on `main`, or one at the 3.11 floor, is
  invisible to it.
- **`.githooks/` refuses a commit carrying a private project name, and the denylist is NOT in this
  repo.** The vendor-neutrality rule (`docs/INVARIANTS.md`, "Keep the public surface
  vendor-neutral") held for every FILE and every published release note and
  failed twice in commit MESSAGES: two prose mentions of a private consumer, 128 and 176 commits
  deep, found only because someone thought to look. Removing them cost a history rewrite and a
  force-push of every tag. So it is a machine check now: `pre-commit` scans ADDED lines and staged
  paths, `commit-msg` scans the message, and `check-private-names all` audits the whole tree, every
  commit message and every tag message on demand. Enable it in a fresh clone with **`git config
  core.hooksPath .githooks`**. Hooks are not versioned state, so a clone does not inherit it.
  **The list lives at `~/.claude/private-names.txt` (override with `PRIVATE_NAMES_FILE`), outside
  every repo on purpose: putting the names into a public repo's own checker would publish exactly
  what the checker exists to keep private.** No file means no check: a contributor without one is
  told once and not blocked. Two limits that follow from that design and are not defects: **CI
  cannot run it** (the runner has no list, so it would skip), and `--no-verify` bypasses it. It
  guards the moment the mistake is actually made, which is local.
- A *live* `dspy.RLM` run needs real model credentials **and** a Deno sandbox (`brew install deno`, or `pip install "dspy[deno]"`). **Two Deno bounds exist and they are not the same number; quote the one that applies.** dspy's RUNTIME gate is `MIN_DENO_VERSION = (2, 0, 0)` in `dspy/primitives/python_interpreter.py`, which raises at startup outside `>=2.0.0,<3.0.0`; the `dspy[deno]` EXTRA pins the pip-installed `deno` package at `>=2.4.5,<3.0.0` (both read off dspy 3.5.0). A Deno 2.1 therefore runs; it is only not what `pip install "dspy[deno]"` would install. This bullet once invented a delta between those two real numbers by putting an extra's pin and a runtime constant in one sentence, and the invented gate reached a consumer's upgrade advice. A version bound is worth nothing without the file it came from. Don't run a live run in CI; it costs money. `examples/` show it.
- **Exercise the examples at both levels.** CI imports every script and
  `tests/test_examples.py` calls the entry points using scripted planner and interpreter turns,
  real task validation, trace export, tool calls and a temporary memory store. The server example
  runs in a subprocess. The suite requires no vendor login and simulates Docker. A release that
  touches the LM, sandbox or trace still benefits from a manual [live example](../examples/README.md)
  with an operator who accepts the usage. A green import alone missed this risk in 1.17.0.
- **Inspect what each CLI puts on the wire after upgrades.** Run
  `uv run --group dev --extra subscription python -m pytest -q tests/probe_community_cli.py`
  with Codex on PATH, or select `-k claude` or `-k codex`. This file is intentionally outside
  automatic collection. It creates a temporary home, local mock providers and marker instructions
  to catch unwanted context. The receiver rejects inference after capturing the request. These
  checks establish the CLI's outgoing payload on the tested configuration. They cannot establish
  what a signed-in service adds, whether usage is included, or which account connectors are active.
  For the Claude floor run `uv run --group dev --with 'claude-agent-sdk==0.1.61' python -m pytest -q tests/probe_community_cli.py -k claude`.
  On 2026-12-21 the floor and 0.2.170 sent no tool definitions on plain calls and only
  `StructuredOutput` on schema calls. With the original options 0.2.170 expanded a slash command
  into a skill and could send a deferred tool placeholder on structured calls. With commands
  disabled, 0.1.61 still answered a leading slash locally as an unknown command. This is why
  the probe uses such an input and requires it to reach the receiver.
- **The release notes and the tag message are human-facing documents, and they are the only ones
  that cannot be quietly corrected later.** Draft the body to a file, run the punctuation gate on
  it the way any doc is gated, and pass it with `gh release create --notes-file`. One line per
  paragraph: a release body is rendered Markdown, so hard-wrapping it at a column adds noise and
  nothing else. No running account of how the change was made, and no figure that measures
  something the release itself can edit, because a character count in a published release goes
  stale the moment someone edits a docstring and nobody re-reads it to fix that. The tag message
  is the bare version; the release title is a sentence.
- **`tests/test_sandbox_real_deno.py` drives a REAL Deno sandbox, as does the file below, and it
  skips without `deno` on PATH, which includes CI.** Every other sandbox test monkeypatches
  `PythonInterpreter.execute`, and a fake `execute` can neither exit nor end a dspy session, which
  is how a model's own exception killing Deno, and a turn timeout that never restarted, both
  shipped with the suite green. Run it locally on any change to `sandbox.py` or the runner shim in
  `_dspy_compat.py`, and on a dspy bump: it asserts the BEHAVIOUR, so it stays the guard after
  upstream fixes `runner.js` and the shim stops applying. The path from `_get_runner_path()`
  can be the installed package file. Simulate a missing copy without unlinking that path.
  DSPy 3.5.1 exposed this when its changed helper retired the old patch. The installed helper
  is also checked without Deno in `tests/test_dspy_compat.py`. Recheck the two affected paths
  with `uv run --group dev --with 'dspy==3.5.1' python -m pytest -q tests/test_dspy_compat.py tests/test_history_view.py tests/test_sandbox_real_deno.py`.
- **`tests/test_large_text_real_deno.py` is the second, and it guards a sentence rather than a
  code path.** It asserts the two premises behind the line a staged input adds to the
  instructions: that dspy's per-step assignment overwrites a model's reuse of an input's name, and
  that a text-mode `seek` breaks inside a multi-byte character. Run it on a dspy bump and on any
  change to `large_text.py`; if either assertion fails, the matching sentence in that line is now
  false and should go.
- **Before writing down a fact about anything OUTSIDE this repo, know which of two kinds it is,
  because only one of them can ever be checked again.** The Deno bound above is the instance this
  rule came from, twice, and it is not the only one: a dspy version a release was verified on, and a
  CPython behaviour, each went into a shipped file and each was false when someone finally ran it.

  An **executable** claim names a version, a symbol, a file path or a behaviour of an installed
  package, so anyone can run it. It is auditable forever, which cuts both ways: it WILL eventually
  be checked, and a reader who checks it and finds it false concludes the rule it justifies is
  obsolete. `ZipInfo.is_dir()` is the worked example: the claim was true when written, CPython
  backported `endswith` into 3.11.x, and the sentence became the only evidence for a CI axis that is
  still entirely justified by a different function. **Re-measure before requoting, and never requote
  from memory when the original text is one command away.**

  An **executable-but-not-from-here** claim sits between them: no `win_arm64` wheel for `deno`, an
  action's SHA-to-tag mapping, a behaviour of `os.kill` on Windows, a module missing from mcp 1.0.0.
  Auditable, but not by a local sweep, since it needs network, another platform or an uncached wheel.
  **Write the command or the page that would settle it next to the claim**, or it lands in the bucket
  below by default and gets treated as permanently on trust when it is one `curl` away. The six
  in this repo today, each with the command that settles it, so nobody has to re-derive it:

  - `@runtime_checkable` on `CodeInterpreter` (CHANGELOG 1.6.0), `True` on 3.5.0:
    `uv run --with "dspy==3.5.0" --no-project python -c "from dspy.primitives.code_interpreter import CodeInterpreter as C; print(getattr(C,'_is_runtime_protocol',False))"`
  - hatchling 1.27's own default metadata version (`pyproject.toml`, `release.yml`):
    `uv run --with "hatchling==1.27.0" --no-project python -c "from hatchling.metadata.spec import DEFAULT_METADATA_VERSION as d; print(d)"`
  - no `win_arm64` wheel for `deno` (`ci.yml`, CHANGELOG 1.14.1):
    `curl -s https://pypi.org/pypi/deno/json | jq -r '.urls[].filename'`
  - stock parse reducing a brace-less body to a FRAGMENT of itself, measured on dspy 3.5.0 (`runtime.py` `_LenientJSONAdapter.parse`, CHANGELOG 1.20.1). Prints `{'payload': {'a': 'b'}}` rather than the whole value the body carries. The kit INHERITS this rather than adding it: stock parse succeeds here, so the brace wrap never runs. Re-run on any newer dspy by swapping the pin: `uv run --with "dspy==3.5.0" --no-project python -c "import dspy; print(dspy.JSONAdapter().parse(dspy.Signature('q: str -> payload: dict'), '\"payload\": {\"payload\": {\"a\": \"b\"}}'))"`
  - what `AntigravityLM` relies on from `agy`, measured on 1.4.12: that a
    custom agent with `excludeDefaultComponents: true` and `tools: []` leaves the model no tool
    and none of the user's rules, that its Markdown body becomes the system prompt, and that
    `--json-schema` needs `tools: [finish]`. CI has no `agy`; it needs a signed-in one, from an
    empty directory holding `.agents/agents/probe.md` with that frontmatter and a body of "Answer
    with the single word BANANA.":
    `agy --output-format json --agent probe --model <id from agy models> -p "Reply with: pong"`
    prints `"response":"BANANA\n"` while those hold (re-checked on 1.5.0). The same command, prefixed
    with a bogus `GOOGLE_API_KEY`, `GOOGLE_GENAI_USE_VERTEXAI=true`,
    `GOOGLE_GENAI_USE_ENTERPRISE=true`, `GOOGLE_GEMINI_BASE_URL` or `GOOGLE_VERTEX_BASE_URL`, still
    prints BANANA on 1.5.0, which is why only `GEMINI_API_KEY` and `AGY_ADC_AUTH` are removed from a
    call's environment; a variable that starts failing that probe belongs in `_BILLING_ENV`. The
    module docstring of `rlm_harness/community/antigravity_lm.py` lists each probe and its control.
  - `CodexLM` relies on the [experimental isolation handshake](https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/app-server/README.md#isolated-dynamic-tools-experimental).
    Checked on `codex-cli 0.179.0` on 2026-12-21. Recheck with
    `codex app-server generate-json-schema --experimental --out <empty-dir>`. In `v2/`, look for
    `isolatedDynamicTools` on both `ThreadStartParams` and `ThreadStartResponse`,
    `ordinaryUsageAllowed` in `GetAccountRateLimitsResponse`, and `serviceTierForTurn` and
    `outputSchema` in `TurnStartParams`. The signed-in check ran `_Session.initialize()`,
    `check_access()` and `start()` on an empty working directory, then closed stdin before
    `turn/start`. That verifies the login, allowance and isolation checks without model usage.
    The CLI's [protocol](https://learn.chatgpt.com/docs/app-server) uses JSON lines over stdio.
    On that version the Codex probe above caught `baseInstructions` appearing twice in
    `gpt-6.3-astra` requests, once on `gpt-5.4`. With an explicit empty base and the text in
    `developerInstructions`, both sent the text once. Plain and structured calls sent no tools,
    no extra instructions and no premium tier. The probe checks the output schema separately.
    The default test suite uses a fake CLI. A live check spends plan usage and stays out of CI
    (`CODEX_MODEL=gpt-6.3-astra uv run python -m examples.codex_lm`).
  - what pyright makes of the lazy re-exports WITHOUT the `if TYPE_CHECKING:` block
    (`docs/INVARIANTS.md`, "`import rlm_harness` must not import dspy"), measured on pyright 1.1.414
    against the installed 2.0.0 wheel: every lazy name is one union of everything `__getattr__`
    returns, with `Any` as just one member, and `class T(RLMTask)` fails with "Argument to class
    must be a base class". The command builds the wheel from the tag, installs it with
    `dspy==3.5.0`, writes the `consumer.py` this was measured with (it subclasses `RLMTask` and calls
    `reveal_type` on five lazy names), and runs pyright from `<dir>`, not the repo root: from the
    root pyright reads the working tree's `rlm_harness/` instead of the wheel (measured, it printed
    `type[RLMTask]` there):
    `mkdir -p <dir>/src && printf 'import rlm_harness\nfrom rlm_harness import RLMTask, configure, distill_pending, mcp_tools\n\n\nclass T(RLMTask):\n    signature = "question -> answer"\n    output_field = "answer"\n\n\nreveal_type(RLMTask)\nreveal_type(configure)\nreveal_type(distill_pending)\nreveal_type(mcp_tools)\nreveal_type(rlm_harness.get_config)\n' > <dir>/consumer.py && git archive v2.0.0 | tar -x -C <dir>/src && uv build --wheel -o <dir>/dist <dir>/src && uv venv --python 3.13 <dir>/venv && VIRTUAL_ENV=<dir>/venv uv pip install <dir>/dist/*.whl "dspy==3.5.0" && cd <dir> && uvx pyright==1.1.414 --pythonpath venv/bin/python consumer.py`
    Where the Node that `uvx pyright` downloads cannot load `libatomic.so.1`,
    `uvx 'pyright[nodejs]==1.1.414'` runs the same pyright on a Node from a wheel.

  A **corpus-attributed** claim ("385 runs", "141 traces", "57% of tool wall-clock") can be audited
  exactly ONCE, at the moment it is written, and never again by anyone. No review of this repo can
  reach the corpus. So its only control is at write time, which is what "Before believing a count"
  in `docs/INVARIANTS.md` already demands: quote the corpus size and the moment, not a bare rate.
  Say this half out loud, or the rule reads as "sweep everything", and half of it cannot be swept.
- **Two things on the LM boundary no local run covers.** The prelude strip on the `container` interpreter's exec-duration matching (`container_interpreter.py`) has no test that can fail for it, because the suite has no Docker: it is covered only by reading, beside the tested Deno path it mirrors. And the token cap's wire field (`max_completion_tokens` on the `openai` dialect, `max_tokens` on `vllm`) is pinned against a fake server, which proves what the kit SENDS and not that a server honours it: before a release, a consumer with vLLM runs one traced task per dialect it uses and confirms from the trace (`completion_tokens` against the cap) that the cap applies on its build, that every exported record verifies, and that its recording proxy saw one chat/completions call per planner step. Measured on vLLM 0.32.0 on 2026-11-18 (Qwen2.5-0.5B-Instruct, no reasoning parser, temperature 0): a request carrying only `max_completion_tokens: 16` came back with `completion_tokens=16` and `finish_reason=length`, the same as `max_tokens: 16`, against 569 tokens uncapped, so both dialects cap on that build. Not measured: how a reasoning parser counts reasoning tokens against the cap.
- Before claiming done, actually run the two commands above and paste the output. (The
  newest-dspy workflow is NOT one of them. It needs network, and CI runs it for you.)

