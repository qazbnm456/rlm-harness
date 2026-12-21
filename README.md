# rlm-harness

A clean, reusable harness for building **any task** on top of
[DSPy](https://dspy.ai)'s Recursive Language Model module (`dspy.RLM`).

RLMs ([Zhang & Khattab, MIT, arXiv:2512.24601](https://arxiv.org/abs/2512.24601))
let a model explore unbounded context by treating it as a variable in a sandboxed
Python REPL and recursively calling sub-LLMs over it. DSPy's `dspy.RLM` is the
first-party implementation (Khattab co-authored both DSPy and the RLM paper): it
works with existing Signatures and is optimizer-compatible (GEPA/MIPRO). This kit
distills the boilerplate around it into one small, opinionated layer.

**rlm-harness is domain-agnostic**: anything `dspy.RLM` can do fits: multi-hop "deep
research", an RSS-digest agent that posts to a webhook, structured extraction,
detection authoring, you name it. Security happens to be the author's own first
use of it, but it isn't the kit's scope.

## Why this exists

Using `dspy.RLM` directly leaves you re-writing the same plumbing for every task:
model/sub-model config, a retry+validation loop, a sandbox choice, observability.
`rlm-harness` makes a task a *declaration*:

```python
from rlm_harness import RLMConfig, RLMTask, configure
from rlm_harness.tools import make_schema_validator
from pydantic import BaseModel

class Article(BaseModel):
    title: str
    summary: str

class Summarize(RLMTask):
    signature = "document: str -> article: Article"
    output_field = "article"
    output_model = Article
    instructions = "Read the document and produce a title and a one-paragraph summary."
    tools = [make_schema_validator(Article)]

configure(RLMConfig.from_env())
article = Summarize().run(document=long_text)   # validated Article
```

The retry loop, pydantic validation, sandbox selection, and budget caps are all
inherited.

## Installation

```bash
pip install rlm-harness
# or with uv:
uv add rlm-harness
```

`rlm-harness` needs Python ≥ 3.11 and pulls in `dspy` 3.5 + `pydantic`. Everything else is an opt-in extra: `[litellm]` (dspy's litellm engine, for a model string dspy's native engine cannot route and for server options it does not send, such as `extra_body`; `configure()` names it when one is needed), `[observe]` (Langfuse/OpenInference tracing), `[mcp]` (the MCP client bridge), `[jsonschema]` (`make_json_schema_validator`), `[grep]` (a real wall-clock timeout on `make_grep_files_tool`'s LM-supplied pattern), `[gitignore]` (`.gitignore`-aware walking in `list_candidate_paths`), and `[subscription]`: run the planner and/or sub-LM on a Claude Pro/Max login instead of an API key (`pip install "rlm-harness[subscription]"` → `rlm_harness.ClaudeAgentLM`, injected via `configure(main_lm=…)`).

Two more [community routes](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/community/README.md) use local CLIs without Python extras.
Set `RLM_MAIN_MODEL` or `RLM_SUB_MODEL` to `agy/<id>` for Google Antigravity or `codex/<id>` for a
personal ChatGPT subscription through Codex. Both warn on first use. Read the terms and
[Codex credit checks](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/community/README.md#codex-scope-and-costs) before using them.

A *live* `dspy.RLM` run additionally needs model credentials (see the guide's [Configuration](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#configuration)) and a Deno sandbox: the logic and tests run without either. dspy's runtime gate is Deno `>=2.0.0,<3.0.0`.

**`pip install "dspy[deno]"` is the portable way to get one** and works on Linux, macOS and
Windows x64 (its own pin is the narrower `>=2.4.5,<3.0.0`; there is no Windows-ARM wheel, so
install Deno yourself there). A system-wide Deno also works: `brew install deno` on macOS, or see
[deno.com/install](https://docs.deno.com/runtime/getting_started/installation/) for every platform.

Deno is started LAZILY, at the top of the first forward pass, so a missing one does not fail at import or at
`configure()`: it surfaces on the first live run. dspy's error names the fix, and the kit
keeps that text in `RLMTaskError`'s own message rather than only on `__cause__`.

## What's in the box

- **Tasks as declarations.** Subclass `RLMTask`: the retry+validation loop, sandbox
  selection, budget caps, and observability are inherited.
- **The whole trajectory, recorded.** `TraceRecorder` writes main steps, every sub-LM
  call, and every tool call into one append-only JSONL stream: replayable and
  exportable as SFT/RL datasets (reward-free: scoring belongs to your trainer). Offline readers
  get the generic half computed for them: run facts, rubric facts, and utilization metrics,
  including which tool calls produced nothing usable, and what they cost.
- **Long runs that still fit, still recorded.** A `history_policy` decides what each planner
  call is shown of its earlier iterations (`KeepLatest`, `TokenBudget`, or your own), and
  `read_iteration` lets the model read back what was hidden. The trace stores the view each call
  was sent, so the SFT export still rebuilds every request byte for byte.
- **The recursion seat, interceptable.** Every sub-LM escalation is traced as a
  `sub_call` automatically: no wrapper needed. `intercept_sub_lm` adds a deterministic
  validate/post-process pipeline on top; `model_as_tool` lets the main LM choose to
  consult another named model, in the trajectory.
- **Tools, the base/wrap way.** Pydantic/JSON-Schema validators, an SSRF-guarded
  `fetch_url`, provider-agnostic web search, the generic model-as-tool core, a
  `run_command` seam over your isolated runner, an MCP client bridge, and
  skills-as-tools progressive disclosure.
- **A multi-megabyte input, without paying for it.** An input field normally reaches the
  sandbox as an inline literal rebuilt every turn, which for a large text costs tens of
  copies' worth of memory. `LargeText` stages it as a file the sandbox reads instead, and a
  consumer measured its worst case dropping from 5.2 GB of process tree to about 0.8 GB.
- **A bounded local directory, no shell.** Read, write, edit, and regex-search files under a
  root you scope, plus safe archive extraction and `git clone`. Every path resolves inside
  that root (no subprocess, no `rg` on `PATH`), and `verify_quote` checks a model's citation
  against the bytes it claims to quote.
- **Memory that outlives a run, built in.** `MemoryStore` keeps short texts in one SQLite file,
  each labelled `observed`, `said` or `inferred`, and three tools let a model search, read and
  annotate it. Nothing written is ever changed, only the host can erase, and a model can only ever
  write `inferred`, so its own notes never pass for a source. A pass you call labels each item with
  a title, summary, tags and entities, one model call per short item; others merge names that
  mean one thing, gather items into topics, and turn a finished run into memory, storing a
  fact as `observed` only when its quote is found in a source the host holds. Search handles
  Chinese, Japanese and Korean without a dictionary. No extra, no service; local similarity
  is the optional `memory-vectors` extra.
- **Delegate to another harness, or be one.** `make_harness_tool` wraps a downstream
  rlm-harness harness as a tool: the parent records one `tool_call` plus a link to the child,
  while the child runs its own full RLM loop over the long text and owns its own trace.
  `serve_harness` is the other end of the same wire. The kit ships no transport and names no
  harness: the identity lives in your runtime config.
- **Sandboxed by default.** The pyodide/deno interpreter; the `local` interpreter is
  refused unless explicitly opted into; an opt-in Docker `container` interpreter for
  when the REPL itself needs real subprocesses.
- **Offline-testable.** `rlm_harness.testing` drives the real `dspy.RLM` forward loop
  with no model, no Deno, no network.

- **Compilable, and measured.** `optimize.compile_task` GEPA-compiles a task against your own
  trainset and your own metric, measures an optional holdout before and after in one process
  because an absolute score from one session does not reproduce and only the paired difference is
  a result, and saves a fingerprinted artifact `RLMTask(compiled_instructions=…)` takes back.
  `trainset_from_traces` builds the trainset out of runs already on disk, and
  `audit_instruction` reads the compiled text for the trainset answers and lost capabilities a
  score cannot see.

## Documentation: the guide

The deep documentation lives in
[**`rlm_harness/README.md`**](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md):

- [Layout](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#layout): what each module owns.
- [RLM as harness engineering](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#rlm-as-harness-engineering-sub-lm-hook--tracing): the sub-LM hook + trajectory tracing.
- [Sub-LM vs. tool](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#sub-lm-vs-tool-which-model-goes-where): which model goes where; the choice decides what your RL data records.
- [Skills](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#skills-progressive-disclosure), [MCP tools](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#mcp-tools-connect-an-external-mcp-server), [running local commands](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#running-local-commands-an-isolated-runner), and [`run_in_subprocess`](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#run_in_subprocess-a-safe-isolated-subprocess-primitive-isolationpy): the tool surfaces and the isolated-subprocess primitive under them.
- [Memory](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#memory-a-provenance-typed-store-that-outlives-a-run-memorypy-toolsmemorypy): a provenance-typed store that outlives a run, and the tools that reach it.
- [Reading and searching local files](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#reading-and-searching-local-files-a-bounded-directory-no-shell), [writing and editing them](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#writing-and-editing-a-bounded-local-directory-toolseditpy), and [extracting archives](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#extracting-archives-safely-toolsarchivepy): a bounded directory, no shell.
- [The container interpreter](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#environment-interpreter-interpretercontainer), [sandbox turn timeout + cancellation](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#sandbox-turn-timeout--cancellation-pyodidedeno), and [what bounds what](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#timeouts-what-bounds-what): the execution environment and its deadlines.
- [Grounded completeness](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#grounded-completeness-the-sufficiency-critic-recipe) and [judgement-only SUBMIT](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#judgement-only-submit-assemble-facts-dont-let-the-policy-report-them): the rollout conventions.
- [Rubric facts](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#rubric-facts-the-kit-computes-the-generic-half-180) and [trace utilization metrics](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#trace-utilization-metrics): the generic half of reading a finished run, computed for you and reward-free.
- [Reading a trace](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#reading-a-trace-the-ordering-rules): the ordering rules: `step_id` is WRITE order, and `step_id` adjacency means nothing.
- [Building a consumer](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#building-a-consumer): the six-step extension contract.
- [Configuration](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#configuration): every env var, adapter selection, model naming.
- [Testing the forward path offline](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#testing-the-forward-path-offline-rlm_harnesstesting): the scripted offline harness.

## Built with rlm-harness

Real projects using rlm-harness as their RLM scaffold:

- **[Penumbra](https://github.com/qazbnm456/penumbra)**: a personal knowledge hub that runs on your own machine. Capture sources of any kind (text, web pages, PDFs including scanned ones, YouTube captions) into one stream, gather them into Orbits, ask questions grounded in them, and get back a citation you can open and check against the original. Ships as a desktop app, with a Trajectory drawer over the run that produced each answer.
- **[ctx-distillery](https://github.com/qazbnm456/ctx-distillery)**: distils an AI coding agent's
  session transcripts and memory store into a judgement-only distillation plan: what to prune,
  cross-reference, or promote into durable memory or a reusable Skill. It proposes; it writes nothing.
- **[cve-reverser](https://github.com/qazbnm456/cve-reverser)**: reverses publicly disclosed CVEs from
  their patches into local-lab PoCs and Nuclei detection templates. A traced, trainable RLM harness.
- **[diff-sentry](https://github.com/qazbnm456/diff-sentry)**: classifies GitHub changes (PRs, issues,
  pushes) for malicious intent. The diff is read as untrusted data in the sandboxed REPL, emitting
  evidence-backed benign / suspicious / malicious verdicts into a SIEM.
- **[toolscout](https://github.com/qazbnm456/toolscout)**: an ATLAS-style rollout harness, a small
  planner progressively discovers a large MCP toolspace and computes over tool results as code, emitting
  reward-free trajectories + per-criterion facts for a downstream trainer.

Built something on rlm-harness? Open a PR to add it here.

## Security note: the sandbox is the boundary

RLM executes model-written code. When that code processes untrusted scraped
content, the interpreter choice is your attack surface. The default
(`pyodide`/`deno`) is the sandboxed DSPy interpreter. The `local` interpreter runs
code on the host and is **refused** unless you set
`allow_insecure_sandbox=True` / `RLM_ALLOW_INSECURE_SANDBOX=1`. Don't.

The default sandbox is built by the kit (not handed straight to dspy) so it can
pre-bind the JSON literals `true`/`false`/`null` to `True`/`False`/`None` in the
REPL namespace: a JSON-trained instruct model otherwise writes `SUBMIT({"ok":
true})` and the REPL raises `NameError: name 'true' is not defined`, which the model
tends to retry verbatim. Isolation is unchanged; `RLMTask` owns the teardown.

## Develop

```bash
uv sync --group dev
uv run pytest          # logic tests (no live LLM needed)
```

The optional extras carry their own tests, which SKIP when the extra is absent. What CI runs is
`uv run --group dev --extra mcp --extra grep --extra gitignore python -m pytest -q`, plus
`uvx ruff check .` as a separate gate.

Tests cover config parsing, the retry/validation engine, the sandbox guard, the
tools, the sub-LM-hook/trace/replay/dataset layer, and a real-`dspy.RLM`
construction check (dspy-bearing tests use `DummyLM` or skip if dspy is absent).
A *live* run additionally needs real credentials and a Deno sandbox
(`pip install "dspy[deno]"` on any platform, whose pin is `>=2.4.5,<3.0.0`, or a system-wide
Deno anywhere in dspy's runtime range, `>=2.0.0,<3.0.0`). The [examples guide](https://github.com/qazbnm456/rlm-harness/blob/main/examples/README.md)
lists the runnable commands, including a small task for each subscription route. To drive the real forward
loop offline (no model, no Deno), see the guide's
[Testing the forward path offline](https://github.com/qazbnm456/rlm-harness/blob/main/rlm_harness/README.md#testing-the-forward-path-offline-rlm_harnesstesting).
See [`docs/INVARIANTS.md`](https://github.com/qazbnm456/rlm-harness/blob/main/docs/INVARIANTS.md) for the invariants that govern changes to the kit,
and [`AGENTS.md`](https://github.com/qazbnm456/rlm-harness/blob/main/AGENTS.md) for the short orientation an agent reads first.

## Status

Released versions, with what changed in each, are on the
[Releases page](https://github.com/qazbnm456/rlm-harness/releases) and in
[`CHANGELOG.md`](https://github.com/qazbnm456/rlm-harness/blob/main/CHANGELOG.md). This section
used to restate the current one and fell five versions behind, so it no longer tries.

What is worth saying here is the part that does not change with a version number.

1.0.0 means the public surface is a contract: `__init__.__all__`, the `rlm-harness/trace/v2` wire format,
and `RLMTask`'s declaration fields are frozen under
[SemVer](https://semver.org/) and pinned by `tests/test_contract.py`. Additions ship in a minor
release; a rename or removal ships with an alias and a `DeprecationWarning` first, and the removal
itself waits for the next major. The trace format carries its own version and evolves
additive-only within it; a break bumps that version instead, which has happened once (`v1` to `v2`
in 1.17.0, for one removed usage key, and a v1 trace still reads). A `_`-prefixed name or module internal is not part of that promise.

## License

MIT © Boik Su ([@boik_su](https://x.com/boik_su)). See [`LICENSE`](https://github.com/qazbnm456/rlm-harness/blob/main/LICENSE).
